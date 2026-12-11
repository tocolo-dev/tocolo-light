//! Pure-Rust Hugging Face Unigram (Viterbi DP) counter for `tokenizer.json`
//! (`BAAI/bge-m3`, `BAAI/bge-reranker-v2-m3`, `intfloat/multilingual-e5-large`).
use crate::Error;
use crate::backends::SP_BYTES;
use crate::backends::hf_bpe::{AddedFlags, AddedMatcher, PieceSet, PieceSetBuilder, RawAddedToken};
use crate::backends::hf_metaspace_bpe::{
    NormStep, PrependScheme, RawNorm, apply_norm_steps, apply_norm_steps_tracked, escape_spaces,
    parse_norm_steps,
};
use serde::Deserialize;
use std::borrow::Cow;

const K_UNK_PENALTY: f64 = 10.0;
const NONE_NODE: u32 = u32::MAX;
const STACK_VITERBI_MAX: usize = 127;
const VERIFIED_SINGLE_MAX_BYTES: usize = 32;

/// Compact flat Structure-of-Arrays byte trie for zero-allocation common-prefix search in Viterbi DP.
/// Splitting `(u8, u32)` edges into parallel `edge_bytes` + `edge_targets` eliminates 3 bytes
/// of alignment padding per edge (-37.5% edge RAM) and packs 64 edge bytes per L1 cache line.
struct ByteTrie {
    /// Direct O(1) first-byte dispatch table from the root node.
    root_children: [u32; 256],
    /// Flattened transition bytes sorted ascending per node.
    edge_bytes: Vec<u8>,
    /// Parallel child node indices aligned with `edge_bytes`.
    edge_targets: Vec<u32>,
    /// Per-node metadata: `(edge_start, edge_len, optional_vocab_id, score)`.
    nodes: Vec<TrieNode>,
}

#[derive(Clone, Copy)]
struct TrieNode {
    edge_start: u32,
    edge_len: u16,
    id: u32,
    score: f64,
}

impl ByteTrie {
    fn build(vocab: &[(String, f64)]) -> Result<Self, Error> {
        // Temporary builder trie using sorted Vec edges (fast & compact for 250k pieces).
        struct BuildNode {
            edges: Vec<(u8, u32)>,
            id: u32,
            score: f64,
        }
        if vocab.len() >= NONE_NODE as usize {
            return Err(Error::Artifact(
                "Unigram vocabulary exceeds 4G piece limit".into(),
            ));
        }
        let mut build = vec![BuildNode {
            edges: Vec::new(),
            id: NONE_NODE,
            score: 0.0,
        }];
        for (id, (piece, score)) in vocab.iter().enumerate() {
            if piece.is_empty() {
                continue;
            }
            let mut cur = 0usize;
            for &b in piece.as_bytes() {
                let next = match build[cur].edges.binary_search_by_key(&b, |&(eb, _)| eb) {
                    Ok(pos) => build[cur].edges[pos].1 as usize,
                    Err(pos) => {
                        let new_idx = u32::try_from(build.len())
                            .ok()
                            .filter(|&n| n < NONE_NODE)
                            .ok_or_else(|| {
                                Error::Artifact("Unigram trie exceeds 4G node limit".into())
                            })?;
                        build[cur].edges.insert(pos, (b, new_idx));
                        build.push(BuildNode {
                            edges: Vec::new(),
                            id: NONE_NODE,
                            score: 0.0,
                        });
                        new_idx as usize
                    }
                };
                cur = next;
            }
            // Match `tokenizers`: last entry in vocab for the same string wins in `token_to_ids`.
            build[cur].id = id as u32;
            build[cur].score = *score;
        }
        let mut root_children = [NONE_NODE; 256];
        for &(b, child) in &build[0].edges {
            root_children[b as usize] = child;
        }
        let total_edges: usize = build
            .iter()
            .fold(0usize, |acc, n| acc.saturating_add(n.edges.len()));
        if total_edges >= NONE_NODE as usize {
            return Err(Error::Artifact("Unigram trie exceeds 4G edge limit".into()));
        }
        let mut edge_bytes = Vec::with_capacity(total_edges);
        let mut edge_targets = Vec::with_capacity(total_edges);
        let mut nodes = Vec::with_capacity(build.len());
        for bn in build {
            let edge_start = edge_bytes.len() as u32;
            let edge_len = bn.edges.len() as u16;
            for (b, child) in bn.edges {
                edge_bytes.push(b);
                edge_targets.push(child);
            }
            nodes.push(TrieNode {
                edge_start,
                edge_len,
                id: bn.id,
                score: bn.score,
            });
        }
        Ok(Self {
            root_children,
            edge_bytes,
            edge_targets,
            nodes,
        })
    }

    #[inline(always)]
    fn common_prefix_search(&self, bytes: &[u8], mut f: impl FnMut(usize, u32, f64)) {
        let Some(&b0) = bytes.first() else {
            return;
        };
        let first = self.root_children[b0 as usize];
        if first == NONE_NODE {
            return;
        }
        let mut cur = first as usize;
        let first_node = self.nodes[cur];
        if first_node.id != NONE_NODE {
            f(1, first_node.id, first_node.score);
        }
        for (i, &b) in bytes.iter().enumerate().skip(1) {
            let node = self.nodes[cur];
            let start = node.edge_start as usize;
            let slice = &self.edge_bytes[start..start + node.edge_len as usize];
            let pos = if slice.len() <= 16 {
                slice
                    .iter()
                    .position(|&eb| eb >= b)
                    .filter(|&p| slice[p] == b)
            } else {
                slice.binary_search(&b).ok()
            };
            let Some(pos) = pos else {
                break;
            };
            cur = self.edge_targets[start + pos] as usize;
            let next_node = self.nodes[cur];
            if next_node.id != NONE_NODE {
                f(i + 1, next_node.id, next_node.score);
            }
        }
    }
}

enum UnigramPreTok {
    Metaspace {
        replacement: char,
        prepend: PrependScheme,
        split: bool,
    },
    WhitespaceThenMetaspace {
        replacement: char,
        prepend: PrependScheme,
        split: bool,
    },
}

pub(crate) struct HfUnigram {
    trie: ByteTrie,
    verified_single: Option<PieceSet>,
    unk_id: u32,
    unk_score: f64,
    added_raw: Option<AddedMatcher>,
    added_normalized: Option<AddedMatcher>,
    norm_steps: Vec<NormStep>,
    pre_tok: UnigramPreTok,
    can_parallel_space_split: bool,
    added_lstrip_ascii: [bool; 128],
}

impl HfUnigram {
    pub(crate) fn try_load(bytes: &[u8]) -> Result<Option<Self>, Error> {
        let parsed: RawTokenizer = match serde_json::from_slice(bytes) {
            Ok(p) => p,
            Err(_) => {
                serde_json::from_slice::<serde::de::IgnoredAny>(bytes)
                    .map_err(|e| Error::Artifact(e.to_string()))?;
                return Ok(None);
            }
        };
        if parsed.model.kind.as_deref() != Some("Unigram") {
            return Ok(None);
        }
        const MAX_UNIGRAM_PIECE_BYTES: usize = 1024;
        if parsed.model.vocab.is_empty() {
            return Err(Error::Artifact("empty Unigram vocabulary".into()));
        }
        if let Some(uid) = parsed.model.unk_id
            && (uid as usize) >= parsed.model.vocab.len()
        {
            return Err(Error::Artifact(
                "Unigram unk_id out of vocabulary bounds".into(),
            ));
        }
        let mut min_score = f64::INFINITY;
        for (piece, s) in &parsed.model.vocab {
            if piece.len() > MAX_UNIGRAM_PIECE_BYTES {
                return Err(Error::Artifact(format!(
                    "Unigram vocab piece exceeds {MAX_UNIGRAM_PIECE_BYTES}-byte safety limit"
                )));
            }
            if !s.is_finite() || s.abs() > 1e100 {
                return Err(Error::Artifact(
                    "non-finite or out-of-range Unigram piece score".into(),
                ));
            }
            if *s < min_score {
                min_score = *s;
            }
        }
        if parsed.model.byte_fallback.unwrap_or(false) {
            return Ok(None);
        }
        let Some(unk_id) = parsed.model.unk_id else {
            return Ok(None);
        };

        let mut norm_steps = Vec::new();
        if let Some(ref norm) = parsed.normalizer
            && !parse_norm_steps(norm, &mut norm_steps)?
        {
            return Ok(None);
        }

        let Some(ref pt) = parsed.pre_tokenizer else {
            return Ok(None);
        };
        let Some(pre_tok) = parse_unigram_pretok(pt) else {
            return Ok(None);
        };

        let mut raw_entries = Vec::new();
        let mut norm_owned: Vec<(Cow<'_, str>, AddedFlags)> = Vec::new();
        for at in &parsed.added_tokens {
            if at.content.is_empty() {
                return Ok(None);
            }
            let fl = AddedFlags {
                single_word: at.single_word,
                lstrip: at.lstrip,
                rstrip: at.rstrip,
            };
            if at.is_normalized() {
                let normed = apply_norm_steps(&norm_steps, &at.content);
                if normed.is_empty() {
                    return Ok(None);
                }
                norm_owned.push((normed, fl));
            } else {
                raw_entries.push((at.content.as_str(), fl));
            }
        }
        let norm_entries: Vec<(&str, AddedFlags)> =
            norm_owned.iter().map(|(s, fl)| (s.as_ref(), *fl)).collect();
        let added_raw = AddedMatcher::build(&raw_entries)?;
        let added_normalized = AddedMatcher::build(&norm_entries)?;
        let unk_score = min_score - K_UNK_PENALTY;
        let trie = ByteTrie::build(&parsed.model.vocab)?;

        let mut added_lstrip_ascii = [false; 128];
        let mut has_non_ascii_lstrip = false;
        for (s, fl) in raw_entries.iter().chain(norm_entries.iter()) {
            if fl.lstrip
                && let Some(&b) = s.as_bytes().first()
            {
                if b < 128 {
                    added_lstrip_ascii[b as usize] = true;
                } else {
                    has_non_ascii_lstrip = true;
                }
            }
        }
        let added_safe = raw_entries
            .iter()
            .chain(norm_entries.iter())
            .all(|(s, fl)| {
                !fl.rstrip
                    && !fl.single_word
                    && !s.contains(' ')
                    && !s.contains('▁')
                    && !s.contains('\n')
            });
        let can_parallel_space_split = added_safe
            && matches!(
                pre_tok,
                UnigramPreTok::Metaspace {
                    replacement: '▁',
                    split: true,
                    ..
                } | UnigramPreTok::WhitespaceThenMetaspace {
                    replacement: '▁',
                    split: true,
                    ..
                }
            )
            && norm_steps.iter().all(|s| match s {
                NormStep::Strip { .. } | NormStep::Prepend(_) => false,
                NormStep::ReplaceString { from, to } => {
                    !from.contains(' ')
                        && !to.is_empty()
                        && !to.contains(' ')
                        && !to.contains('▁')
                        && !to.chars().any(char::is_whitespace)
                        && match to.as_bytes().first().copied() {
                            Some(first) if first < 128 => !added_lstrip_ascii[first as usize],
                            Some(_) => !has_non_ascii_lstrip,
                            None => false,
                        }
                }
                NormStep::ReplaceRegex { regex, to } => regex.as_str() == " {2,}" && to == " ",
                NormStep::Precompiled(map) => {
                    map.printable_ascii_space_split_safe(&added_lstrip_ascii, has_non_ascii_lstrip)
                }
            });

        let mut model = Self {
            trie,
            verified_single: None,
            unk_id,
            unk_score,
            added_raw,
            added_normalized,
            norm_steps,
            pre_tok,
            can_parallel_space_split,
            added_lstrip_ascii,
        };
        let uses_sp_split = matches!(
            model.pre_tok,
            UnigramPreTok::Metaspace {
                replacement: '▁',
                split: true,
                ..
            } | UnigramPreTok::WhitespaceThenMetaspace {
                replacement: '▁',
                split: true,
                ..
            }
        );
        #[cfg(feature = "parallel")]
        let mut single_with_score: Vec<(f64, &str)> = {
            use rayon::prelude::*;
            parsed
                .model
                .vocab
                .par_iter()
                .filter_map(|(piece, score)| {
                    let b = piece.as_bytes();
                    if (2..=VERIFIED_SINGLE_MAX_BYTES).contains(&b.len())
                        && model.viterbi_count_bytes_uncached(b) == 1
                    {
                        Some((*score, piece.as_str()))
                    } else {
                        None
                    }
                })
                .collect()
        };
        #[cfg(not(feature = "parallel"))]
        let mut single_with_score: Vec<(f64, &str)> = parsed
            .model
            .vocab
            .iter()
            .filter_map(|(piece, score)| {
                let b = piece.as_bytes();
                if (2..=VERIFIED_SINGLE_MAX_BYTES).contains(&b.len())
                    && model.viterbi_count_bytes_uncached(b) == 1
                {
                    Some((*score, piece.as_str()))
                } else {
                    None
                }
            })
            .collect();
        // Sort ascending by log-prob score so highest-probability (most frequent) pieces are
        // inserted last into `PieceSet` and win L1 `hot_short` direct-mapped slots.
        single_with_score.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        if !single_with_score.is_empty() {
            let mut builder = PieceSetBuilder::with_capacity(
                single_with_score
                    .len()
                    .saturating_mul(if uses_sp_split { 2 } else { 1 }),
                single_with_score.len().saturating_mul(16),
            )?;
            let mut raw_buf = [0u8; VERIFIED_SINGLE_MAX_BYTES];
            for (_, piece) in single_with_score {
                let b = piece.as_bytes();
                if uses_sp_split {
                    // Exclude pieces containing literal ASCII `' '` so raw pre-escape probes
                    // (`" word"` representing `"▁word"`) can hit L1 `hot_short` directly.
                    if b.contains(&b' ') {
                        continue;
                    }
                    builder.insert(b)?;
                    if b.len() >= 3 && &b[..3] == SP_BYTES && !piece[3..].contains('▁') {
                        let rest = &b[3..];
                        let raw_len = 1 + rest.len();
                        raw_buf[0] = b' ';
                        raw_buf[1..raw_len].copy_from_slice(rest);
                        builder.insert(&raw_buf[..raw_len])?;
                    }
                } else {
                    builder.insert(b)?;
                }
            }
            if !builder.is_empty() {
                model.verified_single = Some(builder.finish());
            }
        }

        Ok(Some(model))
    }

    #[inline]
    pub(crate) fn is_safe_seam_at(&self, bytes: &[u8], pos: usize) -> bool {
        self.can_parallel_space_split
            && pos >= 1
            && pos + 1 < bytes.len()
            && bytes[pos] == b' '
            && (0x21..=0x7e).contains(&bytes[pos - 1])
            && (0x21..=0x7e).contains(&bytes[pos + 1])
            && !self.added_lstrip_ascii[bytes[pos + 1] as usize]
    }

    #[cfg(feature = "parallel")]
    fn find_seam(&self, bytes: &[u8], start: usize, limit: usize) -> Option<usize> {
        if !self.can_parallel_space_split {
            return None;
        }
        let lim = limit.min(bytes.len().saturating_sub(1));
        let mut pos = start.max(1);
        while pos < lim {
            if self.is_safe_seam_at(bytes, pos) {
                return Some(pos);
            }
            pos += 1;
        }
        None
    }

    /// Count an interior slice of a larger document (`base_offset > 0`), suppressing
    /// `PrependScheme::First` synthetic leading `▁` prefixes.
    pub(crate) fn count_interior(&self, text: &str) -> u64 {
        if text.is_empty() {
            return 0;
        }
        self.count_serial(text, 1)
    }

    pub(crate) fn count(&self, text: &str) -> u64 {
        if text.is_empty() {
            return 0;
        }
        #[cfg(feature = "parallel")]
        if self.can_parallel_space_split && text.len() >= 32_768 {
            let splits =
                crate::backends::find_parallel_splits(text, 8_192, |bytes, start, limit| {
                    self.find_seam(bytes, start, limit)
                });
            if splits.len() >= 3 {
                use rayon::prelude::*;
                return (0..splits.len() - 1)
                    .into_par_iter()
                    .map(|i| self.count_serial(&text[splits[i]..splits[i + 1]], splits[i]))
                    .sum();
            }
        }
        self.count_serial(text, 0)
    }

    fn count_serial(&self, text: &str, base_offset: usize) -> u64 {
        AddedMatcher::count_with(self.added_raw.as_ref(), text, |seg, start| {
            self.count_after_raw(seg, base_offset + start)
        })
    }

    /// Count tokens treating all added/special tokens as ordinary literal text.
    pub(crate) fn count_ordinary(&self, text: &str) -> u64 {
        if text.is_empty() {
            return 0;
        }
        let (normalized, stripped_leading) = apply_norm_steps_tracked(&self.norm_steps, text);
        self.count_pretokenized(&normalized, usize::from(stripped_leading))
    }

    fn count_after_raw(&self, segment: &str, orig_start: usize) -> u64 {
        if segment.is_empty() {
            return 0;
        }
        let (normalized, stripped_leading) = apply_norm_steps_tracked(&self.norm_steps, segment);
        if normalized.is_empty() {
            return 0;
        }
        let base = orig_start.max(usize::from(stripped_leading));
        AddedMatcher::count_with(self.added_normalized.as_ref(), &normalized, |seg, start| {
            self.count_pretokenized(seg, base + start)
        })
    }

    fn count_pretokenized(&self, text: &str, orig_start: usize) -> u64 {
        if text.is_empty() {
            return 0;
        }
        match self.pre_tok {
            UnigramPreTok::Metaspace {
                replacement,
                prepend,
                split,
            } => self.count_metaspace_piece(text, orig_start, replacement, prepend, split),
            UnigramPreTok::WhitespaceThenMetaspace {
                replacement,
                prepend,
                split,
            } => {
                let mut total = 0u64;
                let mut pos = 0usize;
                let mut first = true;
                for part in text.split_whitespace() {
                    let offset = if first {
                        first = false;
                        // Check if whitespace preceded the first token.
                        let lead_ws = text.len() - text.trim_start().len();
                        orig_start + lead_ws
                    } else {
                        pos + 1
                    };
                    total += self.count_metaspace_piece(part, offset, replacement, prepend, split);
                    pos = offset + part.len();
                }
                total
            }
        }
    }

    fn count_metaspace_piece(
        &self,
        text: &str,
        orig_start: usize,
        replacement: char,
        prepend: PrependScheme,
        split: bool,
    ) -> u64 {
        if text.is_empty() {
            return 0;
        }
        // Zero-allocation streaming word path for standard `▁` Metaspace with `split = true`.
        if split && replacement == '▁' {
            let bytes = text.as_bytes();
            let n = bytes.len();
            let starts_sp = bytes[0] == b' ' || (n >= 3 && &bytes[..3] == SP_BYTES);
            let should_prepend = match prepend {
                PrependScheme::Always => !starts_sp,
                PrependScheme::First => orig_start == 0 && !starts_sp,
                PrependScheme::Never => false,
            };
            let mut total = 0u64;
            let mut start = 0usize;
            let mut i = if bytes[0] == b' ' {
                1
            } else if n >= 3 && &bytes[..3] == SP_BYTES {
                3
            } else {
                1
            };
            while i < n {
                let b = bytes[i];
                if b == b' ' {
                    total +=
                        self.count_unigram_raw_word(&bytes[start..i], start == 0 && should_prepend);
                    start = i;
                    i += 1;
                } else if b == SP_BYTES[0]
                    && i + 3 <= n
                    && bytes[i + 1] == SP_BYTES[1]
                    && bytes[i + 2] == SP_BYTES[2]
                {
                    total +=
                        self.count_unigram_raw_word(&bytes[start..i], start == 0 && should_prepend);
                    start = i;
                    i += 3;
                } else {
                    i += 1;
                }
            }
            if start < n {
                total +=
                    self.count_unigram_raw_word(&bytes[start..n], start == 0 && should_prepend);
            }
            return total;
        }
        let mut rep_buf = [0u8; 4];
        let rep_str = replacement.encode_utf8(&mut rep_buf);
        let mut s: Cow<'_, str> = if text.contains(' ') {
            if replacement == '▁' {
                Cow::Owned(escape_spaces(text))
            } else {
                Cow::Owned(text.replace(' ', rep_str))
            }
        } else {
            Cow::Borrowed(text)
        };
        let should_prepend = match prepend {
            PrependScheme::Always => !s.starts_with(replacement),
            PrependScheme::First => orig_start == 0 && !s.starts_with(replacement),
            PrependScheme::Never => false,
        };
        if should_prepend {
            let mut owned = String::with_capacity(rep_str.len() + s.len());
            owned.push_str(rep_str);
            owned.push_str(&s);
            s = Cow::Owned(owned);
        }
        if !split {
            return self.viterbi_count(&s);
        }
        let mut total = 0u64;
        let mut start = 0usize;
        for (i, ch) in s.char_indices() {
            if i > start && ch == replacement {
                total += self.viterbi_count(&s[start..i]);
                start = i;
            }
        }
        if start < s.len() {
            total += self.viterbi_count(&s[start..]);
        }
        total
    }

    #[inline(always)]
    fn count_unigram_raw_word(&self, raw: &[u8], prepend_sp: bool) -> u64 {
        if raw.is_empty() {
            return 0;
        }
        if raw[0] == b' ' {
            if raw.len() <= VERIFIED_SINGLE_MAX_BYTES
                && self
                    .verified_single
                    .as_ref()
                    .is_some_and(|vs| vs.contains(raw))
            {
                return 1;
            }
            let rest = &raw[1..];
            let total_len = 3 + rest.len();
            if total_len <= STACK_VITERBI_MAX {
                let mut buf = [0u8; STACK_VITERBI_MAX];
                buf[0..3].copy_from_slice(SP_BYTES);
                buf[3..total_len].copy_from_slice(rest);
                return self.viterbi_count_bytes_uncached(&buf[..total_len]);
            }
            let mut owned = Vec::with_capacity(total_len);
            owned.extend_from_slice(SP_BYTES);
            owned.extend_from_slice(rest);
            return self.viterbi_count_bytes_uncached(&owned);
        }
        if prepend_sp {
            let raw_len = 1 + raw.len();
            if raw_len <= VERIFIED_SINGLE_MAX_BYTES
                && let Some(vs) = &self.verified_single
            {
                let mut probe = [0u8; VERIFIED_SINGLE_MAX_BYTES];
                probe[0] = b' ';
                probe[1..raw_len].copy_from_slice(raw);
                if vs.contains(&probe[..raw_len]) {
                    return 1;
                }
            }
            let total_len = 3 + raw.len();
            if total_len <= STACK_VITERBI_MAX {
                let mut buf = [0u8; STACK_VITERBI_MAX];
                buf[0..3].copy_from_slice(SP_BYTES);
                buf[3..total_len].copy_from_slice(raw);
                return self.viterbi_count_bytes_uncached(&buf[..total_len]);
            }
            let mut owned = Vec::with_capacity(total_len);
            owned.extend_from_slice(SP_BYTES);
            owned.extend_from_slice(raw);
            return self.viterbi_count_bytes_uncached(&owned);
        }
        self.viterbi_count_bytes(raw)
    }

    /// Exact Viterbi dynamic programming matching `tokenizers::models::unigram::Unigram::encode_optimized`.
    #[inline]
    fn viterbi_count(&self, sentence: &str) -> u64 {
        self.viterbi_count_bytes(sentence.as_bytes())
    }

    #[inline(always)]
    fn viterbi_count_bytes(&self, bytes: &[u8]) -> u64 {
        let size = bytes.len();
        if size == 0 {
            return 0;
        }
        if size <= VERIFIED_SINGLE_MAX_BYTES
            && self
                .verified_single
                .as_ref()
                .is_some_and(|vs| vs.contains(bytes))
        {
            return 1;
        }
        self.viterbi_count_bytes_uncached(bytes)
    }

    fn viterbi_count_bytes_uncached(&self, bytes: &[u8]) -> u64 {
        let size = bytes.len();
        if size == 0 {
            return 0;
        }
        #[derive(Clone, Copy)]
        struct Node {
            score: f64,
            /// `EMPTY_START` when unvisited; otherwise `(starts_at as u32) | (if is_unk { UNK_BIT } else { 0 })`.
            starts_at_and_unk: u32,
        }
        const EMPTY_START: u32 = u32::MAX;
        const UNK_BIT: u32 = 1 << 31;
        const START_MASK: u32 = !UNK_BIT;
        const TINY_VITERBI_MAX: usize = 31;
        const EMPTY_NODE: Node = Node {
            score: 0.0,
            starts_at_and_unk: EMPTY_START,
        };
        if size >= START_MASK as usize {
            return self.viterbi_count_bytes_huge(bytes);
        }
        let mut tiny_buf = [EMPTY_NODE; TINY_VITERBI_MAX + 1];
        let mut stack_buf: [Node; STACK_VITERBI_MAX + 1];
        let mut heap_buf: Vec<Node>;
        let best: &mut [Node] = if size <= TINY_VITERBI_MAX {
            &mut tiny_buf[..=size]
        } else if size <= STACK_VITERBI_MAX {
            stack_buf = [EMPTY_NODE; STACK_VITERBI_MAX + 1];
            &mut stack_buf[..=size]
        } else {
            heap_buf = vec![EMPTY_NODE; size + 1];
            &mut heap_buf
        };
        let mut starts_at = 0usize;
        while starts_at < size {
            let base_score = best[starts_at].score;
            let b0 = bytes[starts_at];
            let mblen = if b0 < 0x80 {
                1
            } else if b0 < 0xE0 {
                2
            } else if b0 < 0xF0 {
                3
            } else {
                4
            };
            let mut has_single = false;
            let unk_id = self.unk_id;
            self.trie
                .common_prefix_search(&bytes[starts_at..], |len, id, score| {
                    let key_pos = starts_at + len;
                    let cand = base_score + score;
                    if !cand.is_finite() {
                        return;
                    }
                    let target = &mut best[key_pos];
                    if target.starts_at_and_unk == EMPTY_START || cand > target.score {
                        target.score = cand;
                        target.starts_at_and_unk =
                            (starts_at as u32) | if id == unk_id { UNK_BIT } else { 0 };
                    }
                    if len == mblen {
                        has_single = true;
                    }
                });
            if !has_single {
                let key_pos = starts_at + mblen;
                let cand = base_score + self.unk_score;
                let target = &mut best[key_pos];
                if target.starts_at_and_unk == EMPTY_START
                    || (cand.is_finite() && cand > target.score)
                {
                    target.score = cand;
                    target.starts_at_and_unk = (starts_at as u32) | UNK_BIT;
                }
            }
            starts_at += mblen;
        }

        // Backtrack fusing consecutive `unk_id` nodes into a single token.
        let mut count = 0u64;
        let mut in_unk = false;
        let mut ends_at = size;
        while ends_at > 0 {
            let node = best[ends_at];
            if (node.starts_at_and_unk & UNK_BIT) != 0 {
                if !in_unk {
                    count += 1;
                    in_unk = true;
                }
            } else {
                count += 1;
                in_unk = false;
            }
            ends_at = (node.starts_at_and_unk & START_MASK) as usize;
        }
        count
    }

    #[cold]
    fn viterbi_count_bytes_huge(&self, bytes: &[u8]) -> u64 {
        #[derive(Clone, Copy)]
        struct HugeNode {
            score: f64,
            starts_at: usize,
            is_unk: bool,
        }
        let size = bytes.len();
        let mut best = vec![
            HugeNode {
                score: 0.0,
                starts_at: usize::MAX,
                is_unk: false,
            };
            size + 1
        ];
        let mut starts_at = 0usize;
        while starts_at < size {
            let base_score = best[starts_at].score;
            let b0 = bytes[starts_at];
            let mblen = if b0 < 0x80 {
                1
            } else if b0 < 0xE0 {
                2
            } else if b0 < 0xF0 {
                3
            } else {
                4
            };
            let mut has_single = false;
            let unk_id = self.unk_id;
            self.trie
                .common_prefix_search(&bytes[starts_at..], |len, id, score| {
                    let key_pos = starts_at + len;
                    let cand = base_score + score;
                    if !cand.is_finite() {
                        return;
                    }
                    let target = &mut best[key_pos];
                    if target.starts_at == usize::MAX || cand > target.score {
                        target.score = cand;
                        target.starts_at = starts_at;
                        target.is_unk = id == unk_id;
                    }
                    if len == mblen {
                        has_single = true;
                    }
                });
            if !has_single {
                let key_pos = starts_at + mblen;
                let cand = base_score + self.unk_score;
                let target = &mut best[key_pos];
                if target.starts_at == usize::MAX || (cand.is_finite() && cand > target.score) {
                    target.score = cand;
                    target.starts_at = starts_at;
                    target.is_unk = true;
                }
            }
            starts_at += mblen;
        }
        let mut count = 0u64;
        let mut in_unk = false;
        let mut ends_at = size;
        while ends_at > 0 {
            let node = best[ends_at];
            if node.is_unk {
                if !in_unk {
                    count += 1;
                    in_unk = true;
                }
            } else {
                count += 1;
                in_unk = false;
            }
            ends_at = node.starts_at;
        }
        count
    }
}

fn parse_metaspace_fields(pt: &RawPreTok) -> Option<(char, PrependScheme, bool)> {
    let replacement = pt
        .replacement
        .as_deref()
        .and_then(|s| s.chars().next())
        .unwrap_or('▁');
    let prepend = match pt.prepend_scheme.as_deref() {
        Some("always") => PrependScheme::Always,
        Some("first") => PrependScheme::First,
        Some("never") => PrependScheme::Never,
        None => {
            if pt.add_prefix_space.unwrap_or(true) {
                PrependScheme::Always
            } else {
                PrependScheme::Never
            }
        }
        _ => return None,
    };
    Some((replacement, prepend, pt.split.unwrap_or(true)))
}

fn parse_unigram_pretok(pt: &RawPreTok) -> Option<UnigramPreTok> {
    match pt.kind.as_str() {
        "Metaspace" => {
            let (replacement, prepend, split) = parse_metaspace_fields(pt)?;
            Some(UnigramPreTok::Metaspace {
                replacement,
                prepend,
                split,
            })
        }
        "Sequence" => {
            if pt.pretokenizers.len() == 2
                && pt.pretokenizers[0].kind == "WhitespaceSplit"
                && pt.pretokenizers[1].kind == "Metaspace"
            {
                let (replacement, prepend, split) = parse_metaspace_fields(&pt.pretokenizers[1])?;
                Some(UnigramPreTok::WhitespaceThenMetaspace {
                    replacement,
                    prepend,
                    split,
                })
            } else {
                None
            }
        }
        _ => None,
    }
}

#[derive(Deserialize)]
struct RawTokenizer {
    #[serde(default)]
    added_tokens: Vec<RawAddedToken>,
    normalizer: Option<RawNorm>,
    pre_tokenizer: Option<RawPreTok>,
    model: RawModel,
}

#[derive(Deserialize)]
struct RawPreTok {
    #[serde(rename = "type")]
    kind: String,
    #[serde(default)]
    pretokenizers: Vec<RawPreTok>,
    replacement: Option<String>,
    prepend_scheme: Option<String>,
    add_prefix_space: Option<bool>,
    split: Option<bool>,
}

#[derive(Deserialize)]
struct RawModel {
    #[serde(rename = "type")]
    kind: Option<String>,
    unk_id: Option<u32>,
    byte_fallback: Option<bool>,
    vocab: Vec<(String, f64)>,
}

#[cfg(all(test, feature = "hf-tokenizers"))]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires cached HuggingFace Unigram tokenizer.json files"]
    fn native_unigram_matches_tokenizers_crate_on_all_3_repos() {
        let cache = std::env::var("LEXCOUNT_TEST_CACHE").unwrap();
        let corpus = [
            "",
            " ",
            "   ",
            "hello world",
            "The quick brown fox jumps over the lazy dog. Café 南山 🧪 fn main() { println!(\"ok\"); }",
            "Hey friend!     How are you?!? I'll don't 1234567890 !@#$%^&*()\r\n\n\t",
            "<s>hello world</s> <unk> <pad>",
            "👨‍👩‍👧‍👦 🇺🇸 日本語 한국어 العربية ﬁ Ⅻ ½",
            &"a".repeat(200),
            "   leading and   multiple   spaces   trailing   ",
        ];

        let mut checked = 0usize;
        for (repo, pin) in crate::artifacts() {
            if pin.format.is_some() {
                continue;
            }
            let path = std::path::Path::new(&cache).join(&pin.sha256);
            let Ok(bytes) = std::fs::read(&path) else {
                continue;
            };
            let Some(native) = HfUnigram::try_load(&bytes).unwrap() else {
                continue;
            };
            let mut hf = tokenizers::Tokenizer::from_bytes(&bytes).unwrap();
            hf.with_padding(None);
            hf.with_truncation(None).unwrap();

            for text in &corpus {
                let expected = hf.encode_fast(*text, false).unwrap().len() as u64;
                let actual = native.count(text);
                assert_eq!(actual, expected, "{repo} mismatch on {text:?}");
            }
            checked += 1;
        }
        assert_eq!(
            checked, 3,
            "expected all 3 HF-Unigram repos, checked {checked}"
        );
    }
}
