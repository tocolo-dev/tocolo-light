//! Pure-Rust Hugging Face Unigram (Viterbi DP) counter for `tokenizer.json`
//! (`BAAI/bge-m3`, `BAAI/bge-reranker-v2-m3`, `intfloat/multilingual-e5-large`).
use crate::Error;
use crate::backends::hf_bpe::{AddedFlags, AddedMatcher, PieceSet, PieceSetBuilder, RawAddedToken};
use crate::backends::hf_metaspace_bpe::{
    NormStep, RawNorm, apply_norm_steps, apply_norm_steps_tracked, parse_norm_steps,
};
use crate::backends::metaspace::PrependScheme;
use crate::backends::{SP_BYTES, bpe::MergeCache};
use serde::Deserialize;
use std::borrow::Cow;

const K_UNK_PENALTY: f64 = 10.0;
const MAX_UNIGRAM_PIECE_BYTES: usize = 1024;
const NONE_NODE: u32 = u32::MAX;
const STACK_VITERBI_MAX: usize = 127;
const VERIFIED_SINGLE_MAX_BYTES: usize = 32;

/// Breadth-first byte trie. Children of a node are contiguous, so the
/// matching byte's position is also its node index. Only high-fanout
/// branches need a direct lookup table.
struct ByteTrie {
    labels: Vec<u8>,
    nodes: Vec<TrieNode>,
    dense: Vec<[u32; 256]>,
}

#[derive(Clone, Copy)]
struct TrieNode {
    start: u32,
    len: u16,
    terminal: Option<bool>, // Some(true) for the unknown token.
    score: f64,
}

impl ByteTrie {
    const DENSE: u16 = 24;

    fn build(vocab: &[(String, f64)], unk_id: u32) -> Result<Self, Error> {
        // Sorting by original index within equal strings preserves the last
        // vocabulary entry, including whether it is the unknown token.
        let mut sorted: Vec<_> = vocab
            .iter()
            .enumerate()
            .filter(|(_, (s, _))| !s.is_empty())
            .map(|(id, (s, _))| (s.as_bytes(), id))
            .collect();
        sorted.sort_unstable();
        let mut labels = vec![0]; // root
        let mut nodes = Vec::with_capacity(sorted.len());
        let mut dense = Vec::new();
        let mut queue = std::collections::VecDeque::from([(sorted.as_slice(), 0)]);
        while let Some((mut group, depth)) = queue.pop_front() {
            let mut terminal = None;
            let mut score = 0.0;
            while let Some(&(bytes, id)) = group.first() {
                if bytes.len() != depth {
                    break;
                }
                terminal = Some(id == unk_id as usize);
                score = vocab[id].1;
                group = &group[1..];
            }
            let start = labels.len();
            for children in group.chunk_by(|a, b| a.0[depth] == b.0[depth]) {
                labels.push(children[0].0[depth]);
                queue.push_back((children, depth + 1));
            }
            if labels.len() >= NONE_NODE as usize {
                return Err(Error::Artifact("Unigram trie exceeds 4G node limit".into()));
            }
            let len = (labels.len() - start) as u16;
            let start = if len >= Self::DENSE {
                let mut table = [NONE_NODE; 256];
                for (i, &byte) in labels[start..].iter().enumerate() {
                    table[byte as usize] = (start + i) as u32;
                }
                dense.push(table);
                dense.len() - 1
            } else {
                start
            };
            nodes.push(TrieNode {
                start: start as u32,
                len,
                terminal,
                score,
            });
        }
        Ok(Self {
            labels,
            nodes,
            dense,
        })
    }

    #[inline(always)]
    fn common_prefix_search(&self, bytes: &[u8], mut f: impl FnMut(usize, bool, f64)) {
        let mut node = &self.nodes[0];
        for (i, &byte) in bytes.iter().enumerate() {
            let start = node.start as usize;
            let child = if node.len >= Self::DENSE {
                let idx = self.dense[start][byte as usize];
                if idx == NONE_NODE {
                    break;
                }
                idx as usize
            } else {
                let labels = &self.labels[start..start + node.len as usize];
                let Some(pos) = labels.iter().position(|&edge| edge >= byte) else {
                    break;
                };
                if labels[pos] != byte {
                    break;
                }
                start + pos
            };
            node = &self.nodes[child];
            if let Some(unknown) = node.terminal {
                f(i + 1, unknown, node.score);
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
        let min_score = Self::validate_vocab(&parsed.model.vocab, parsed.model.unk_id)?;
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

        Self::build(
            &parsed.model.vocab,
            unk_id,
            min_score,
            &parsed.added_tokens,
            norm_steps,
            pre_tok,
        )
    }

    // The pinned Microsoft files contain the vocabulary. Transformers 5.23
    // applies its own DebertaV2Tokenizer pipeline, without byte fallback.
    #[cfg(feature = "portable-spm")]
    pub(crate) fn deberta(bytes: &[u8]) -> Result<Self, Error> {
        use sentencepiece_rs::{ModelType, PieceType, SentencePieceModel};
        let sp =
            SentencePieceModel::from_slice(bytes).map_err(|e| Error::Artifact(e.to_string()))?;
        if sp.model_type() != ModelType::Unigram
            || sp.unk_id() != 3
            || !["[PAD]", "[CLS]", "[SEP]", "[UNK]"]
                .iter()
                .enumerate()
                .all(|(i, name)| sp.try_piece_to_id(name) == Some(i))
        {
            return Err(Error::Artifact("unexpected DeBERTa vocabulary".into()));
        }
        let added: Vec<_> = sp
            .pieces()
            .iter()
            .filter_map(|piece| match piece.kind {
                PieceType::Control | PieceType::Unknown => Some((piece.piece.as_str(), true)),
                PieceType::UserDefined => Some((piece.piece.as_str(), false)),
                _ => None,
            })
            .chain([("[MASK]", true)])
            .map(|(s, special)| RawAddedToken {
                content: s.to_owned(),
                normalized: Some(false),
                single_word: false,
                lstrip: false,
                rstrip: false,
                special,
            })
            .collect();
        let vocab: Vec<_> = sp
            .pieces()
            .iter()
            .map(|p| (p.piece.clone(), f64::from(p.score)))
            .collect();
        drop(sp);
        let norm = vec![
            NormStep::ReplaceRegex {
                regex: regex::Regex::new(r"\s{2,}|[\n\r\t]")
                    .map_err(|e| Error::Artifact(e.to_string()))?,
                to: " ".into(),
            },
            NormStep::Nfc,
            NormStep::Strip {
                left: false,
                right: true,
            },
        ];
        let pre = UnigramPreTok::Metaspace {
            replacement: '▁',
            prepend: PrependScheme::Always,
            split: true,
        };
        let min_score = Self::validate_vocab(&vocab, Some(3))?;
        Self::build(&vocab, 3, min_score, &added, norm, pre)?
            .ok_or_else(|| Error::Artifact("unsupported DeBERTa vocabulary".into()))
    }

    fn validate_vocab(vocab: &[(String, f64)], unk_id: Option<u32>) -> Result<f64, Error> {
        if vocab.is_empty() {
            return Err(Error::Artifact("empty Unigram vocabulary".into()));
        }
        if let Some(uid) = unk_id
            && (uid as usize) >= vocab.len()
        {
            return Err(Error::Artifact(
                "Unigram unk_id out of vocabulary bounds".into(),
            ));
        }
        let mut min_score = f64::INFINITY;
        for (piece, s) in vocab {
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
        Ok(min_score)
    }

    fn build(
        vocab: &[(String, f64)],
        unk_id: u32,
        min_score: f64,
        added_tokens: &[RawAddedToken],
        norm_steps: Vec<NormStep>,
        pre_tok: UnigramPreTok,
    ) -> Result<Option<Self>, Error> {
        let mut raw_entries = Vec::new();
        let mut norm_owned: Vec<(Cow<'_, str>, AddedFlags)> = Vec::new();
        for at in added_tokens {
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
        let trie = ByteTrie::build(vocab, unk_id)?;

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
                NormStep::Prepend(_) => false,
                // At `printable_ascii | ' ' | printable_ascii`: `' '` is an ASCII starter (`ccc=0`),
                // so NFC never composes across it, and right-only stripping is a no-op on the left
                // chunk (which ends with printable non-whitespace ASCII) while preserving `' '` on the right.
                NormStep::Nfc => true,
                NormStep::Strip { left, .. } => !left,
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
                NormStep::ReplaceRegex { regex, to } => {
                    matches!(regex.as_str(), " {2,}" | r"\s{2,}|[\n\r\t]") && to == " "
                }
                NormStep::Precompiled(map) => {
                    map.printable_ascii_space_split_safe(&added_lstrip_ascii, has_non_ascii_lstrip)
                }
            });

        let mut model = Self {
            trie,
            verified_single: None,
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
        use rayon::prelude::*;
        #[cfg(feature = "parallel")]
        let pieces = vocab.par_iter();
        #[cfg(not(feature = "parallel"))]
        let pieces = vocab.iter();
        let mut single_with_score: Vec<_> = pieces
            .filter_map(|(piece, score)| {
                let b = piece.as_bytes();
                ((2..=VERIFIED_SINGLE_MAX_BYTES).contains(&b.len())
                    && model.viterbi_count_bytes_uncached(b) == 1)
                    .then_some((*score, piece.as_str()))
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
                let mut words = text.split_whitespace();
                let Some(first) = words.next() else {
                    return 0;
                };
                // Only the first word can receive a synthetic First prefix.
                // All later offsets are positive and have the same behavior.
                let lead_ws = text.len() - text.trim_start().len();
                let mut total = self.count_metaspace_piece(
                    first,
                    orig_start + lead_ws,
                    replacement,
                    prepend,
                    split,
                );
                // WhitespaceSplit already excluded spaces. Only a literal
                // metaspace marker can still split one of these words.
                let plain = split && replacement == '▁' && !text.contains('▁');
                let prefix = matches!(prepend, PrependScheme::Always);
                let mut cache = MergeCache::for_len(text.len());
                for word in words {
                    let count = || {
                        if plain {
                            self.count_unigram_raw_word(word.as_bytes(), prefix)
                        } else {
                            self.count_metaspace_piece(word, 1, replacement, prepend, split)
                        }
                    };
                    total += if let Some(cache) = &mut cache {
                        cache.count(word.as_bytes(), count)
                    } else {
                        count()
                    };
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
        if split && replacement == '▁' {
            prepend.count_raw(text, orig_start, |word, prefix| {
                self.count_unigram_raw_word(word.as_bytes(), prefix)
            })
        } else {
            prepend.count_normalized(text, orig_start, replacement, split, |word| {
                self.viterbi_count(word)
            })
        }
    }

    #[inline(always)]
    fn count_unigram_raw_word(&self, raw: &[u8], prepend_sp: bool) -> u64 {
        if raw.is_empty() {
            return 0;
        }
        let rest = if let Some(rest) = raw.strip_prefix(b" ") {
            if raw.len() <= VERIFIED_SINGLE_MAX_BYTES
                && self
                    .verified_single
                    .as_ref()
                    .is_some_and(|vs| vs.contains(raw))
            {
                return 1;
            }
            rest
        } else if prepend_sp {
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
            raw
        } else {
            return self.viterbi_count_bytes(raw);
        };
        // A real leading space and a synthetic prefix both map to one marker.
        let total_len = SP_BYTES.len() + rest.len();
        let mut buf = [0u8; STACK_VITERBI_MAX];
        let mut owned;
        let bytes = if total_len <= buf.len() {
            &mut buf[..total_len]
        } else {
            owned = vec![0; total_len];
            &mut owned[..]
        };
        bytes[..SP_BYTES.len()].copy_from_slice(SP_BYTES);
        bytes[SP_BYTES.len()..].copy_from_slice(rest);
        self.viterbi_count_bytes_uncached(bytes)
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
        // Each start can reach at most MAX_UNIGRAM_PIECE_BYTES ahead.
        // Retain the winning path's count and final unknown flag in that
        // window instead of storing a backpointer per byte for the whole word.
        #[derive(Clone, Copy)]
        struct Path {
            score: f64,
            tokens: u64,
        }
        const EMPTY: Path = Path {
            score: f64::NEG_INFINITY,
            tokens: 0,
        };
        // A piece consumes at least one byte, so a slice cannot use the
        // high count bit. Keep the previous-token flag beside the count.
        const UNKNOWN: u64 = 1 << 63;
        const TINY: usize = 32;
        const MASK: usize = MAX_UNIGRAM_PIECE_BYTES - 1;
        const {
            assert!(MAX_UNIGRAM_PIECE_BYTES.is_power_of_two() && MASK >= 4);
        }

        let mut small;
        let mut medium;
        let mut large;
        let best: &mut [Path] = if bytes.len() < TINY {
            small = [EMPTY; TINY];
            &mut small
        } else if bytes.len() <= STACK_VITERBI_MAX {
            medium = [EMPTY; STACK_VITERBI_MAX + 1];
            &mut medium
        } else {
            large = vec![EMPTY; (bytes.len() + 1).min(MAX_UNIGRAM_PIECE_BYTES)];
            &mut large
        };
        best[0].score = 0.0;
        let mut start = 0;
        while start < bytes.len() {
            // Consume the current slot before a maximum-length piece can
            // reuse it. All vocabulary entries and inputs are valid UTF-8.
            let previous = best[start & MASK];
            if bytes.len() >= MAX_UNIGRAM_PIECE_BYTES {
                best[start & MASK] = EMPTY;
            }
            let count = previous.tokens & !UNKNOWN;
            let next_unknown = UNKNOWN | (count + u64::from(previous.tokens & UNKNOWN == 0));
            let width = match bytes[start] {
                0..=0x7f => 1,
                0x80..=0xdf => 2,
                0xe0..=0xef => 3,
                _ => 4,
            };
            let mut visit = |len: usize, unknown: bool, score: f64| {
                let slot = &mut best[(start + len) & MASK];
                let score = previous.score + score;
                // Strict comparison keeps the first candidate on ties. Each
                // further unknown in a run contributes no additional token.
                if score > slot.score {
                    *slot = Path {
                        score,
                        tokens: if unknown { next_unknown } else { count + 1 },
                    };
                }
            };
            let mut single = false;
            self.trie
                .common_prefix_search(&bytes[start..], |len, unknown, score| {
                    single |= len == width;
                    visit(len, unknown, score);
                });
            if !single {
                visit(width, true, self.unk_score);
            }
            start += width;
        }
        best[bytes.len() & MASK].tokens & !UNKNOWN
    }
}

fn parse_metaspace_fields(pt: &RawPreTok) -> Option<(char, PrependScheme, bool)> {
    let replacement = pt
        .replacement
        .as_deref()
        .and_then(|s| s.chars().next())
        .unwrap_or('▁');
    let prepend = PrependScheme::parse(pt.prepend_scheme.as_deref(), pt.add_prefix_space)?;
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
            // DeBERTa v2/v3 checkpoints can wrap a single Metaspace stage.
            if let [only] = pt.pretokenizers.as_slice()
                && only.kind == "Metaspace"
            {
                return parse_unigram_pretok(only);
            }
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

#[cfg(test)]
mod window_tests {
    use super::*;

    #[test]
    fn invalid_unigram_vocab_is_rejected_before_unsupported_pipeline_fallback() {
        for model in [
            serde_json::json!({"type":"Unigram","byte_fallback":true,"vocab":[]}),
            serde_json::json!({"type":"Unigram","unk_id":1,"vocab":[["x",0.0]]}),
            serde_json::json!({"type":"Unigram","vocab":[["x",1e101]]}),
            serde_json::json!({"type":"Unigram","vocab":[["x".repeat(1025),0.0]]}),
        ] {
            let spec = serde_json::json!({"model":model});
            assert!(matches!(
                HfUnigram::try_load(&serde_json::to_vec(&spec).unwrap()),
                Err(Error::Artifact(_))
            ));
        }
    }

    #[test]
    fn singleton_sequence_preserves_metaspace_flags() {
        let mut spec = serde_json::json!({
            "model":{"type":"Unigram","unk_id":0,"vocab":[["<unk>",0.0],["▁",-1.0],["a",-2.0]]},
            "pre_tokenizer":{"type":"Sequence","pretokenizers":[
                {"type":"Metaspace","prepend_scheme":"always","replacement":"▁","split":true}
            ]}
        });
        let load = |spec: &serde_json::Value| {
            HfUnigram::try_load(&serde_json::to_vec(spec).unwrap()).unwrap()
        };
        assert_eq!(load(&spec).unwrap().count("a"), 2);
        spec["pre_tokenizer"]["pretokenizers"][0]["prepend_scheme"] = "never".into();
        assert_eq!(load(&spec).unwrap().count("a"), 1);
        spec["pre_tokenizer"]["pretokenizers"][0]["type"] = "Other".into();
        assert!(load(&spec).is_none());
    }

    #[test]
    fn deberta_export_normalizes_after_replacing_whitespace() {
        let spec = serde_json::json!({
            "model":{"type":"Unigram","unk_id":0,"vocab":[
                ["<unk>",0.0],["▁",-1.0],["e",-2.0],["\u{301}",-2.0],["▁é",-1.0]
            ]},
            "normalizer":{"type":"Sequence","normalizers":[
                {"type":"Replace","pattern":{"Regex":r"\s{2,}|[\n\r\t]"},"content":" "},
                {"type":"NFC"},
                {"type":"Strip","strip_left":false,"strip_right":true}
            ]},
            "pre_tokenizer":{"type":"Sequence","pretokenizers":[
                {"type":"Metaspace","prepend_scheme":"always","split":true}
            ]}
        });
        let tok = HfUnigram::try_load(&serde_json::to_vec(&spec).unwrap())
            .unwrap()
            .unwrap();
        assert_eq!(tok.count("e\u{301}\t\té \n"), 2);
        assert_eq!(tok.count("é  e"), 3);
    }

    fn tokenizer(vocab: Vec<(String, f64)>) -> HfUnigram {
        let json = serde_json::json!({
            "model":{"type":"Unigram","unk_id":0,"vocab":vocab},
            "pre_tokenizer":{"type":"Metaspace","prepend_scheme":"never"}
        });
        HfUnigram::try_load(&serde_json::to_vec(&json).unwrap())
            .unwrap()
            .unwrap()
    }

    #[test]
    fn whitespace_cache_keeps_first_prefix_and_literal_markers_distinct() {
        let mut u = tokenizer(vec![
            ("<unk>".into(), 0.),
            ("▁".into(), -1.),
            ("_".into(), -1.),
            ("word".into(), -2.),
        ]);
        let plain = "word word\tword\u{a0}word\u{b}🦀 ".repeat(90);
        let markers = "  word ▁word word▁word _word word_word\n".repeat(80);
        for prepend in [
            PrependScheme::Always,
            PrependScheme::First,
            PrependScheme::Never,
        ] {
            for (replacement, split) in [('▁', true), ('▁', false), ('_', true)] {
                u.pre_tok = UnigramPreTok::WhitespaceThenMetaspace {
                    replacement,
                    prepend,
                    split,
                };
                for (start, text) in [(0, &plain), (1, &plain), (0, &markers)] {
                    // Original word offsets determine whether First may prepend.
                    let expected: u64 = text
                        .split_whitespace()
                        .map(|word| {
                            let offset = word.as_ptr() as usize - text.as_ptr() as usize;
                            u.count_metaspace_piece(
                                word,
                                start + offset,
                                replacement,
                                prepend,
                                split,
                            )
                        })
                        .sum();
                    assert_eq!(u.count_pretokenized(text, start), expected);
                }
            }
        }
    }

    #[test]
    fn maximum_length_piece_can_reuse_the_current_slot() {
        let word = "🚀".repeat(MAX_UNIGRAM_PIECE_BYTES / 4);
        let u = tokenizer(vec![
            ("<unk>".into(), 0.),
            (word.clone(), -1.),
            ("🚀".into(), -2.),
        ]);
        for n in [1, 2, 3, 9] {
            let sentence = format!("é{}界", word.repeat(n));
            assert_eq!(u.viterbi_count(&sentence), n as u64 + 2);
        }
        // The same ring slot will successively hold starts and continuations.
        assert_eq!(u.viterbi_count(&"🚀☁🚀".repeat(2000)), 6000);
        assert_eq!(u.viterbi_count(&"🪐🛸🌔".repeat(800)), 1);
    }

    #[test]
    fn trie_handles_duplicate_terminals_and_equal_score_paths() {
        let mut vocab = vec![
            ("!".into(), 0.),
            ("A".into(), -1.),
            ("AA".into(), -2.),
            ("B".into(), 1.),
            ("B".into(), -10.),
            ("BB".into(), -1.),
        ];
        // Exercise both dense and sparse branches.
        vocab.extend(('a'..='z').flat_map(|ch| [(ch.to_string(), -2.), (format!("A{ch}"), -1.)]));
        let u = tokenizer(vocab);
        assert_eq!(u.viterbi_count("AA"), 1); // Longer match reached the tie first.
        assert_eq!(u.viterbi_count("BB"), 1); // Last B score wins.
        assert_eq!(u.viterbi_count("AqAzb"), 3);
        assert_eq!(u.viterbi_count("!!?BB?!"), 3); // Unknown runs fuse.
    }
}

#[cfg(all(test, feature = "hf-tokenizers"))]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires cached HuggingFace Unigram tokenizer.json files"]
    fn native_unigram_matches_tokenizers_crate_on_all_pins() {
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
            &"first\tword  word\r\nword\nword \u{b}word ".repeat(80),
            &"abç이😀".repeat(975),
            &"😀𐐷α\u{10ffff}와?xyz ▁ repeated pretokenization... ".repeat(900),
            "   leading and   multiple   spaces   trailing   ",
        ];

        let mut checked = 0usize;
        for (repo, bytes) in crate::backends::hf_pins_of_kind("Unigram") {
            let native = HfUnigram::try_load(&bytes)
                .unwrap_or_else(|e| panic!("{repo}: {e}"))
                .unwrap_or_else(|| panic!("native loader rejected {repo}"));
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
        assert!(checked > 0, "no Unigram pins tested");
    }
}
