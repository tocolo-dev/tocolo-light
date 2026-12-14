//! Pure-Rust Hugging Face Unigram (Viterbi DP) counter for `tokenizer.json`
//! (`BAAI/bge-m3`, `BAAI/bge-reranker-v2-m3`, `intfloat/multilingual-e5-large`).
use crate::Error;
use crate::backends::hf_bpe::{
    AddedFlags, AddedMatcher, BorrowedStr, PieceSet, RawAddedToken, deserialize_hf_json,
    json_bytes_hint,
};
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
    /// Pre-resolved node reached after consuming `SP_BYTES` (`▁`) from root, avoiding
    /// 3 trie hops and a stack copy on every leading-space word in Viterbi DP.
    sp_root: Option<usize>,
}

#[derive(Clone, Copy)]
struct TrieNode {
    start: u32,
    len: u16,
    terminal: Option<bool>, // Some(true) for the unknown token.
    /// Minimum child edge byte (stored in the free padding byte; exact edge byte when `len == 1`).
    first_label: u8,
    score: f64,
}

const _: () = assert!(std::mem::size_of::<TrieNode>() == 16);

type SortedPieces<'a> = Vec<(&'a [u8], u32)>;

impl ByteTrie {
    const DENSE: u16 = 24;

    fn build<'a>(
        vocab: &'a [(Cow<'_, str>, f64)],
        unk_id: u32,
    ) -> Result<(Self, SortedPieces<'a>), Error> {
        if vocab.len() >= u32::MAX as usize {
            return Err(Error::Artifact(
                "Unigram vocabulary exceeds u32 limit".into(),
            ));
        }
        // Sorting by original index within equal strings preserves the last
        // vocabulary entry, including whether it is the unknown token.
        let mut sorted: Vec<(&'a [u8], u32)> = vocab
            .iter()
            .enumerate()
            .filter(|(_, (s, _))| !s.is_empty())
            .map(|(id, (s, _))| (s.as_bytes(), id as u32))
            .collect();
        #[cfg(feature = "parallel")]
        if sorted.len() >= 16_384 && rayon::current_num_threads() > 1 {
            use rayon::prelude::*;
            sorted.par_sort_unstable();
        } else {
            sorted.sort_unstable();
        }
        #[cfg(not(feature = "parallel"))]
        sorted.sort_unstable();

        #[derive(Clone, Copy)]
        struct BfsItem {
            start: u32,
            end: u32,
            depth: u16,
        }

        let step_bfs = |item: BfsItem,
                        labels: &mut Vec<u8>,
                        nodes: &mut Vec<TrieNode>,
                        dense: &mut Vec<[u32; 256]>,
                        queue: &mut std::collections::VecDeque<BfsItem>|
         -> Result<(), Error> {
            let mut g_start = item.start as usize;
            let g_end = item.end as usize;
            let depth = item.depth as usize;
            // Fast path for the >60% of trie nodes that belong to a single leaf/unary chain.
            if g_end - g_start == 1 {
                let (bytes, id) = sorted[g_start];
                if bytes.len() == depth {
                    nodes.push(TrieNode {
                        start: labels.len() as u32,
                        len: 0,
                        terminal: Some(id == unk_id),
                        first_label: 0,
                        score: vocab[id as usize].1,
                    });
                } else {
                    let edge = bytes[depth];
                    let start = labels.len();
                    labels.push(edge);
                    if labels.len() >= NONE_NODE as usize {
                        return Err(Error::Artifact("Unigram trie exceeds 4G node limit".into()));
                    }
                    queue.push_back(BfsItem {
                        start: g_start as u32,
                        end: g_end as u32,
                        depth: (depth + 1) as u16,
                    });
                    nodes.push(TrieNode {
                        start: start as u32,
                        len: 1,
                        terminal: None,
                        first_label: edge,
                        score: 0.0,
                    });
                }
                return Ok(());
            }
            let mut terminal = None;
            let mut score = 0.0;
            while g_start < g_end {
                let (bytes, id) = sorted[g_start];
                if bytes.len() != depth {
                    break;
                }
                terminal = Some(id == unk_id);
                score = vocab[id as usize].1;
                g_start += 1;
            }
            let start = labels.len();
            if g_start < g_end {
                if g_end - g_start == 1 {
                    let edge = sorted[g_start].0[depth];
                    labels.push(edge);
                    queue.push_back(BfsItem {
                        start: g_start as u32,
                        end: g_end as u32,
                        depth: (depth + 1) as u16,
                    });
                } else {
                    let mut c_start = g_start;
                    let mut edge = sorted[c_start].0[depth];
                    for (off, &(bytes, _)) in sorted[g_start + 1..g_end].iter().enumerate() {
                        let b = bytes[depth];
                        if b != edge {
                            let i = g_start + 1 + off;
                            labels.push(edge);
                            queue.push_back(BfsItem {
                                start: c_start as u32,
                                end: i as u32,
                                depth: (depth + 1) as u16,
                            });
                            c_start = i;
                            edge = b;
                        }
                    }
                    labels.push(edge);
                    queue.push_back(BfsItem {
                        start: c_start as u32,
                        end: g_end as u32,
                        depth: (depth + 1) as u16,
                    });
                }
            }
            if labels.len() >= NONE_NODE as usize {
                return Err(Error::Artifact("Unigram trie exceeds 4G node limit".into()));
            }
            let len = (labels.len() - start) as u16;
            let first_label = if len > 0 { labels[start] } else { 0 };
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
                first_label,
                score,
            });
            Ok(())
        };

        let mut labels = Vec::with_capacity(sorted.len().saturating_mul(2).max(16));
        labels.push(0); // root
        let mut nodes = Vec::with_capacity(sorted.len().saturating_mul(2).max(16));
        let mut dense = Vec::new();
        let mut queue = std::collections::VecDeque::with_capacity((sorted.len() / 2).max(16));
        queue.push_back(BfsItem {
            start: 0,
            end: sorted.len() as u32,
            depth: 0,
        });

        #[cfg(feature = "parallel")]
        if sorted.len() >= 16_384 && rayon::current_num_threads() > 1 {
            use rayon::prelude::*;
            // Expand the top BFS levels serially (< 0.3 ms) until the large `▁` (`0xE2 0x96 0x81`)
            // subtree splits into balanced depth-4 branches, tracking remaining large items in O(1).
            let is_big = |it: BfsItem| it.depth < 4 && (it.end - it.start) > 4_096;
            let mut big_in_queue = usize::from(is_big(queue[0]));
            while big_in_queue > 0 && nodes.len() < 8_192 {
                let Some(item) = queue.pop_front() else {
                    break;
                };
                if is_big(item) {
                    big_in_queue -= 1;
                }
                let q_before = queue.len();
                step_bfs(item, &mut labels, &mut nodes, &mut dense, &mut queue)?;
                for &it in queue.iter().skip(q_before) {
                    if is_big(it) {
                        big_in_queue += 1;
                    }
                }
            }
            if queue.len() >= 4 {
                let frontier: Vec<BfsItem> = queue.into_iter().collect();
                struct SubTrie {
                    root: TrieNode,
                    tail_nodes: Vec<TrieNode>,
                    tail_labels: Vec<u8>,
                    dense: Vec<[u32; 256]>,
                }
                let subtries: Result<Vec<SubTrie>, Error> = frontier
                    .par_iter()
                    .map(|&root_item| {
                        let span = (root_item.end - root_item.start) as usize;
                        let mut s_labels = Vec::with_capacity(span.saturating_mul(2).max(4));
                        s_labels.push(0);
                        let mut s_nodes = Vec::with_capacity(span.saturating_mul(2).max(4));
                        let mut s_dense = Vec::new();
                        let mut s_queue = std::collections::VecDeque::with_capacity(span.max(4));
                        s_queue.push_back(root_item);
                        while let Some(it) = s_queue.pop_front() {
                            step_bfs(it, &mut s_labels, &mut s_nodes, &mut s_dense, &mut s_queue)?;
                        }
                        let root = s_nodes[0];
                        let tail_nodes = s_nodes.split_off(1);
                        let tail_labels = s_labels.split_off(1);
                        Ok(SubTrie {
                            root,
                            tail_nodes,
                            tail_labels,
                            dense: s_dense,
                        })
                    })
                    .collect();
                let subtries = subtries?;
                let mut total_nodes = labels.len();
                let mut total_dense = dense.len();
                let mut offsets = Vec::with_capacity(subtries.len());
                for sub in &subtries {
                    offsets.push((total_nodes, total_dense));
                    total_nodes = total_nodes.saturating_add(sub.tail_nodes.len());
                    total_dense = total_dense.saturating_add(sub.dense.len());
                }
                if total_nodes >= NONE_NODE as usize {
                    return Err(Error::Artifact("Unigram trie exceeds 4G node limit".into()));
                }
                let shift_node = |mut n: TrieNode, node_off: usize, dense_off: usize| -> TrieNode {
                    if n.len == 0 {
                        n.start = 0;
                    } else if n.len >= Self::DENSE {
                        n.start = (dense_off + n.start as usize) as u32;
                    } else {
                        n.start = (node_off + n.start as usize - 1) as u32;
                    }
                    n
                };
                nodes.reserve(subtries.len() + total_nodes - labels.len());
                labels.reserve(total_nodes - labels.len());
                dense.reserve(total_dense - dense.len());
                for (sub, &(node_off, dense_off)) in subtries.iter().zip(offsets.iter()) {
                    nodes.push(shift_node(sub.root, node_off, dense_off));
                }
                for (sub, &(node_off, dense_off)) in subtries.into_iter().zip(offsets.iter()) {
                    for n in sub.tail_nodes {
                        nodes.push(shift_node(n, node_off, dense_off));
                    }
                    labels.extend_from_slice(&sub.tail_labels);
                    for mut tbl in sub.dense {
                        for slot in &mut tbl {
                            if *slot != NONE_NODE {
                                *slot = (node_off + *slot as usize - 1) as u32;
                            }
                        }
                        dense.push(tbl);
                    }
                }
                let mut trie = Self {
                    labels,
                    nodes,
                    dense,
                    sp_root: None,
                };
                trie.sp_root = trie.walk(0, SP_BYTES);
                return Ok((trie, sorted));
            }
        }

        while let Some(item) = queue.pop_front() {
            step_bfs(item, &mut labels, &mut nodes, &mut dense, &mut queue)?;
        }
        let mut trie = Self {
            labels,
            nodes,
            dense,
            sp_root: None,
        };
        trie.sp_root = trie.walk(0, SP_BYTES);
        Ok((trie, sorted))
    }

    #[inline(always)]
    fn step(&self, node: &TrieNode, byte: u8) -> Option<usize> {
        let nlen = node.len;
        if nlen == 0 {
            return None;
        }
        let start = node.start as usize;
        if nlen == 1 {
            return (node.first_label == byte).then_some(start);
        }
        if nlen >= Self::DENSE {
            let idx = self.dense[start][byte as usize];
            return (idx != NONE_NODE).then_some(idx as usize);
        }
        if byte < node.first_label {
            return None;
        }
        let labels = &self.labels[start..start + nlen as usize];
        let pos = labels.iter().position(|&edge| edge >= byte)?;
        (labels[pos] == byte).then_some(start + pos)
    }

    fn walk(&self, mut node_idx: usize, bytes: &[u8]) -> Option<usize> {
        for &b in bytes {
            node_idx = self.step(&self.nodes[node_idx], b)?;
        }
        Some(node_idx)
    }

    #[inline(always)]
    fn common_prefix_search_from(
        &self,
        start_node: usize,
        bytes: &[u8],
        mut f: impl FnMut(usize, bool, f64),
    ) {
        let mut node = &self.nodes[start_node];
        for (i, &byte) in bytes.iter().enumerate() {
            let Some(child) = self.step(node, byte) else {
                break;
            };
            node = &self.nodes[child];
            if let Some(unknown) = node.terminal {
                f(i + 1, unknown, node.score);
            }
        }
    }

    #[inline(always)]
    fn common_prefix_search(&self, bytes: &[u8], f: impl FnMut(usize, bool, f64)) {
        self.common_prefix_search_from(0, bytes, f);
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
    can_parallel_norm_ok: bool,
    /// Only the subset of added tokens blocking `can_parallel_space_split` (e.g. `▁<extra_id_*>`
    /// on mDeBERTa), so documents containing `[UNK]`/`[CLS]` without those markers still parallelize.
    added_blocking_raw: Option<AddedMatcher>,
    added_blocking_norm: Option<AddedMatcher>,
    blocking_max_len: usize,
    added_lstrip_ascii: [bool; 128],
}

impl HfUnigram {
    pub(crate) fn try_load(bytes: &[u8]) -> Result<Option<Self>, Error> {
        let (meta, vocab): (RawTokenizerMeta, Vec<(Cow<'_, str>, f64)>) = if let Some(sec) =
            crate::backends::hf_json::extract_hf_model_sections(bytes)
            && let Ok(meta) = serde_json::from_slice::<RawTokenizerMeta>(&sec.meta_json)
            && let Some(vocab) = crate::backends::hf_json::parse_unigram_vocab(sec.vocab_raw)
        {
            (meta, vocab)
        } else {
            let parsed: RawTokenizer = match deserialize_hf_json(bytes) {
                Ok(p) => p,
                Err(_) => {
                    serde_json::from_slice::<serde::de::IgnoredAny>(bytes)
                        .map_err(|e| Error::Artifact(e.to_string()))?;
                    return Ok(None);
                }
            };
            (
                RawTokenizerMeta {
                    added_tokens: parsed.added_tokens,
                    normalizer: parsed.normalizer,
                    pre_tokenizer: parsed.pre_tokenizer,
                    model: RawModelMeta {
                        kind: parsed.model.kind,
                        unk_id: parsed.model.unk_id,
                        byte_fallback: parsed.model.byte_fallback,
                    },
                },
                parsed.model.vocab,
            )
        };
        if meta.model.kind.as_deref() != Some("Unigram") {
            return Ok(None);
        }
        let (min_score, max_score) = Self::validate_vocab(&vocab, meta.model.unk_id)?;
        if meta.model.byte_fallback.unwrap_or(false) {
            return Ok(None);
        }
        let Some(unk_id) = meta.model.unk_id else {
            return Ok(None);
        };

        let mut norm_steps = Vec::new();
        if let Some(ref norm) = meta.normalizer
            && !parse_norm_steps(norm, &mut norm_steps)?
        {
            return Ok(None);
        }

        let Some(ref pt) = meta.pre_tokenizer else {
            return Ok(None);
        };
        let Some(pre_tok) = parse_unigram_pretok(pt) else {
            return Ok(None);
        };

        Self::build(
            &vocab,
            unk_id,
            min_score,
            max_score,
            &meta.added_tokens,
            norm_steps,
            pre_tok,
        )
    }

    // The pinned Microsoft files contain the vocabulary. Transformers 5.23
    // applies its own DebertaV2Tokenizer pipeline, without byte fallback.
    #[cfg(feature = "portable-spm")]
    pub(crate) fn deberta(bytes: &[u8]) -> Result<Self, Error> {
        use sentencepiece_rs::{ModelType, PieceType};
        let proto = crate::backends::spm::parse_spm_proto(bytes)?;
        crate::backends::spm::validate_unique_spm_pieces(&proto)?;
        if proto.model_type != ModelType::Unigram
            || proto.unk_id != 3
            || proto.pieces.len() < 4
            || !["[PAD]", "[CLS]", "[SEP]", "[UNK]"]
                .iter()
                .enumerate()
                .all(|(i, &name)| proto.pieces[i].piece == name)
        {
            return Err(Error::Artifact("unexpected DeBERTa vocabulary".into()));
        }
        let added: Vec<_> = proto
            .pieces
            .iter()
            .filter_map(|piece| match piece.kind {
                PieceType::Control | PieceType::Unknown => Some((piece.piece, true)),
                PieceType::UserDefined => Some((piece.piece, false)),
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
        let vocab: Vec<(Cow<'_, str>, f64)> = proto
            .pieces
            .iter()
            .map(|p| (Cow::Borrowed(p.piece), f64::from(p.score)))
            .collect();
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
        let (min_score, max_score) = Self::validate_vocab(&vocab, Some(3))?;
        Self::build(&vocab, 3, min_score, max_score, &added, norm, pre)?
            .ok_or_else(|| Error::Artifact("unsupported DeBERTa vocabulary".into()))
    }

    fn validate_vocab(
        vocab: &[(Cow<'_, str>, f64)],
        unk_id: Option<u32>,
    ) -> Result<(f64, f64), Error> {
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
        let mut max_score = f64::NEG_INFINITY;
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
            if *s > max_score {
                max_score = *s;
            }
        }
        Ok((min_score, max_score))
    }

    fn build(
        vocab: &[(Cow<'_, str>, f64)],
        unk_id: u32,
        min_score: f64,
        max_score: f64,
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
        let (trie, sorted) = ByteTrie::build(vocab, unk_id)?;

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
        let is_blocking = |s: &str, fl: AddedFlags| -> bool {
            fl.rstrip || fl.single_word || s.contains(' ') || s.contains('▁') || s.contains('\n')
        };
        let added_safe = raw_entries
            .iter()
            .chain(norm_entries.iter())
            .all(|&(s, fl)| !is_blocking(s, fl));
        let added_blocking_raw = if !added_safe {
            let blocking: Vec<(&str, AddedFlags)> = raw_entries
                .iter()
                .copied()
                .filter(|&(s, fl)| is_blocking(s, fl))
                .collect();
            AddedMatcher::build(&blocking)?
        } else {
            None
        };
        let added_blocking_norm = if !added_safe {
            let blocking: Vec<(&str, AddedFlags)> = norm_entries
                .iter()
                .copied()
                .filter(|&(s, fl)| is_blocking(s, fl))
                .collect();
            AddedMatcher::build(&blocking)?
        } else {
            None
        };
        let blocking_max_len = if !added_safe {
            raw_entries
                .iter()
                .chain(norm_entries.iter())
                .filter(|&&(s, fl)| is_blocking(s, fl))
                .map(|&(s, _)| s.len())
                .max()
                .unwrap_or(0)
        } else {
            0
        };
        let can_parallel_norm_ok = matches!(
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
        ) && norm_steps.iter().all(|s| match s {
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
                (matches!(regex.as_str(), " {2,}" | r"\s{2,}|[\n\r\t]") && to == " ")
                    || (regex.as_str() == " {2,}" && to == "▁")
            }
            NormStep::Precompiled(map) => {
                map.printable_ascii_space_split_safe(&added_lstrip_ascii, has_non_ascii_lstrip)
            }
        });
        let can_parallel_space_split = added_safe && can_parallel_norm_ok;

        let mut model = Self {
            trie,
            verified_single: None,
            unk_score,
            added_raw,
            added_normalized,
            norm_steps,
            pre_tok,
            can_parallel_space_split,
            can_parallel_norm_ok,
            added_blocking_raw,
            added_blocking_norm,
            blocking_max_len,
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
        let norm_emits_sp = model.norm_steps.iter().any(|s| match s {
            NormStep::Prepend(p) => p.contains('▁'),
            NormStep::ReplaceString { to, .. } | NormStep::ReplaceRegex { to, .. } => {
                to.contains('▁')
            }
            _ => false,
        });
        let raw_only_verified = uses_sp_split && !norm_emits_sp;
        let nonpos_scores = max_score <= 0.0;
        let max_first_byte = if nonpos_scores {
            let mut bounds = [unk_score; 256];
            for &(b, id) in &sorted {
                let s = vocab[id as usize].1;
                let slot = &mut bounds[b[0] as usize];
                if s > *slot {
                    *slot = s;
                }
            }
            bounds
        } else {
            [0.0; 256]
        };
        let verify_entry = |&(b, id): &(&[u8], u32)| -> Option<(f64, &str)> {
            if !(2..=VERIFIED_SINGLE_MAX_BYTES).contains(&b.len()) {
                return None;
            }
            let (piece, score) = &vocab[id as usize];
            // Any single UTF-8 scalar (2..=4 bytes) always encodes as exactly 1 token.
            let is_single = if b.len() <= 4 && piece.chars().nth(1).is_none() {
                true
            } else if nonpos_scores {
                model.viterbi_is_single_nonpos(b, &max_first_byte)
            } else if b.len() > 3 && &b[..3] == SP_BYTES {
                model.viterbi_count_sp_raw(&b[3..]) == 1
            } else {
                model.viterbi_count_bytes_uncached(b) == 1
            };
            is_single.then_some((*score, piece.as_ref()))
        };
        // Iterate lexicographically sorted pieces so prefix lookups stay L1/L2 cache-local.
        #[cfg(feature = "parallel")]
        let single_with_score: Vec<(f64, &str)> =
            if sorted.len() >= 4096 && rayon::current_num_threads() > 1 {
                use rayon::prelude::*;
                sorted
                    .par_chunks(1024)
                    .flat_map_iter(|chunk| chunk.iter().filter_map(verify_entry))
                    .collect()
            } else {
                sorted.iter().filter_map(verify_entry).collect()
            };
        #[cfg(not(feature = "parallel"))]
        let single_with_score: Vec<(f64, &str)> = sorted.iter().filter_map(verify_entry).collect();
        if !single_with_score.is_empty() {
            let expected =
                single_with_score
                    .len()
                    .saturating_mul(if uses_sp_split && !raw_only_verified {
                        2
                    } else {
                        1
                    });
            model.verified_single = PieceSet::build_from_slice(
                &single_with_score,
                expected,
                false,
                |&(score, piece), push| {
                    // Order-preserving IEEE-754 f64 -> u64 key so highest log-prob wins `hot_short`.
                    let bits = score.to_bits();
                    let prio = if (bits as i64) < 0 {
                        !bits
                    } else {
                        bits ^ (1u64 << 63)
                    };
                    let b = piece.as_bytes();
                    if uses_sp_split {
                        // Exclude pieces containing literal ASCII `' '` so raw pre-escape probes
                        // (`" word"` representing `"▁word"`) can hit L1 `hot_short` directly.
                        // When the normalizer never emits `'▁'`, insert only the raw `" word"` form
                        // (halving `verified_single` RAM and load time; literal U+2581 falls back to Viterbi).
                        if b.contains(&b' ') {
                            return;
                        }
                        if b.len() >= 3 && &b[..3] == SP_BYTES && !piece[3..].contains('▁') {
                            if !raw_only_verified {
                                push(b, prio);
                            }
                            let rest = &b[3..];
                            let mut raw_buf = [0u8; VERIFIED_SINGLE_MAX_BYTES];
                            let raw_len = 1 + rest.len();
                            raw_buf[0] = b' ';
                            raw_buf[1..raw_len].copy_from_slice(rest);
                            push(&raw_buf[..raw_len], prio);
                        } else {
                            push(b, prio);
                        }
                    } else {
                        push(b, prio);
                    }
                },
            )?;
        }

        Ok(Some(model))
    }

    #[inline]
    pub(crate) fn can_seam_split_static(&self) -> bool {
        self.can_parallel_space_split
    }

    #[inline]
    pub(crate) fn can_seam_split_in(&self, text: &str) -> bool {
        self.can_parallel_space_split
            || (self.can_parallel_norm_ok
                && self.added_blocking_norm.is_none()
                && self
                    .added_blocking_raw
                    .as_ref()
                    .is_none_or(|m| !m.has_any_match(text)))
    }

    #[inline]
    pub(crate) fn blocking_max_len(&self) -> usize {
        self.blocking_max_len
    }

    #[inline]
    pub(crate) fn is_safe_seam_at(&self, bytes: &[u8], pos: usize) -> bool {
        self.can_parallel_norm_ok
            && pos >= 1
            && pos + 1 < bytes.len()
            && bytes[pos] == b' '
            && (0x21..=0x7e).contains(&bytes[pos - 1])
            && (0x21..=0x7e).contains(&bytes[pos + 1])
            && !self.added_lstrip_ascii[bytes[pos + 1] as usize]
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
        if self.can_parallel_norm_ok
            && let Some(_permit) = crate::backends::split_permit(text.len().saturating_mul(2))
            && self.can_seam_split_in(text)
        {
            let splits = crate::backends::find_parallel_splits(
                text,
                crate::backends::PARALLEL_MIN_CHUNK_BYTES,
                |bytes, start, limit| {
                    let lim = limit.min(bytes.len().saturating_sub(1));
                    let mut pos = start.max(1);
                    while pos < lim {
                        let Some(rel) = memchr::memchr(b' ', &bytes[pos..lim]) else {
                            break;
                        };
                        let idx = pos + rel;
                        let prev = bytes[idx - 1];
                        let next = bytes[idx + 1];
                        if (0x21..=0x7e).contains(&prev)
                            && (0x21..=0x7e).contains(&next)
                            && !self.added_lstrip_ascii[next as usize]
                        {
                            return Some(idx);
                        }
                        pos = idx + 1;
                    }
                    None
                },
            );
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

    /// Count a batch of consecutive seam-delimited segments into `dst`, hoisting one `MergeCache`
    /// across all zero-copy `Cow::Borrowed` segments in the group (used by `chunk_with_seams`).
    pub(crate) fn count_seam_segments_into(
        &self,
        text: &str,
        seams: &[usize],
        base_idx: usize,
        dst: &mut [u64],
    ) {
        let mut cache = MergeCache::<u64>::new();
        for (off, slot) in dst.iter_mut().enumerate() {
            let k = base_idx + off;
            let seg = &text[seams[k]..seams[k + 1]];
            let base_offset = usize::from(k > 0);
            *slot = if seg.is_empty() {
                0
            } else {
                self.count_serial_with_cache(seg, base_offset, Some(&mut cache))
            };
        }
    }

    fn count_serial(&self, text: &str, base_offset: usize) -> u64 {
        self.count_serial_with_cache(text, base_offset, None)
    }

    fn count_serial_with_cache<'a>(
        &self,
        text: &'a str,
        base_offset: usize,
        mut cache: Option<&mut MergeCache<'a, u64>>,
    ) -> u64 {
        AddedMatcher::count_with(self.added_raw.as_ref(), text, |seg, start| {
            self.count_after_raw_cached(seg, base_offset + start, cache.as_deref_mut())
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

    fn count_after_raw_cached<'a>(
        &self,
        segment: &'a str,
        orig_start: usize,
        mut cache: Option<&mut MergeCache<'a, u64>>,
    ) -> u64 {
        if segment.is_empty() {
            return 0;
        }
        let (normalized, stripped_leading) = apply_norm_steps_tracked(&self.norm_steps, segment);
        if normalized.is_empty() {
            return 0;
        }
        let base = orig_start.max(usize::from(stripped_leading));
        match normalized {
            Cow::Borrowed(norm) => {
                AddedMatcher::count_with(self.added_normalized.as_ref(), norm, |seg, start| {
                    self.count_pretokenized_cached(seg, base + start, cache.as_deref_mut())
                })
            }
            Cow::Owned(norm) => {
                AddedMatcher::count_with(self.added_normalized.as_ref(), &norm, |seg, start| {
                    self.count_pretokenized(seg, base + start)
                })
            }
        }
    }

    fn count_pretokenized(&self, text: &str, orig_start: usize) -> u64 {
        self.count_pretokenized_cached(text, orig_start, None)
    }

    fn count_pretokenized_cached<'a>(
        &self,
        text: &'a str,
        orig_start: usize,
        ext_cache: Option<&mut MergeCache<'a, u64>>,
    ) -> u64 {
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
                // WhitespaceSplit already excluded spaces. Only a literal
                // metaspace marker can still split one of these words.
                let plain = split && replacement == '▁' && !text.contains('▁');
                let prefix = matches!(prepend, PrependScheme::Always);
                if plain && text.is_ascii() {
                    let bytes = text.as_bytes();
                    let n = bytes.len();
                    let mut i = 0usize;
                    while i < n && matches!(bytes[i], b' ' | 0x09..=0x0d) {
                        i += 1;
                    }
                    if i == n {
                        return 0;
                    }
                    let first_start = i;
                    while i < n && !matches!(bytes[i], b' ' | 0x09..=0x0d) {
                        i += 1;
                    }
                    let first_prefix = prepend.enabled(orig_start + first_start);
                    let mut run = |mut cache: Option<&mut MergeCache<'a, u64>>| {
                        let mut total = self.count_unigram_raw_word_cached(
                            &bytes[first_start..i],
                            first_prefix,
                            first_prefix == prefix,
                            cache.as_deref_mut(),
                        );
                        while i < n {
                            while i < n && matches!(bytes[i], b' ' | 0x09..=0x0d) {
                                i += 1;
                            }
                            if i == n {
                                break;
                            }
                            let w_start = i;
                            while i < n && !matches!(bytes[i], b' ' | 0x09..=0x0d) {
                                i += 1;
                            }
                            total += self.count_unigram_raw_word_cached(
                                &bytes[w_start..i],
                                prefix,
                                true,
                                cache.as_deref_mut(),
                            );
                        }
                        total
                    };
                    return if ext_cache.is_some() {
                        run(ext_cache)
                    } else {
                        MergeCache::with_for_len(n, run)
                    };
                }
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
                let run_words = |mut cache: Option<&mut MergeCache<'a, u64>>| {
                    for word in words {
                        if plain {
                            total += self.count_unigram_raw_word_cached(
                                word.as_bytes(),
                                prefix,
                                true,
                                cache.as_deref_mut(),
                            );
                        } else {
                            total += if let Some(cache) = cache.as_deref_mut() {
                                cache.count(word.as_bytes(), || {
                                    self.count_metaspace_piece(word, 1, replacement, prepend, split)
                                })
                            } else {
                                self.count_metaspace_piece(word, 1, replacement, prepend, split)
                            };
                        }
                    }
                    total
                };
                if ext_cache.is_some() {
                    run_words(ext_cache)
                } else {
                    MergeCache::with_for_len(text.len(), run_words)
                }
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
            let bytes = text.as_bytes();
            let prepend_first =
                prepend.enabled(orig_start) && bytes[0] != b' ' && !bytes.starts_with(SP_BYTES);
            return MergeCache::with_for_len(bytes.len(), |mut cache| {
                let mut total = 0u64;
                let mut start = 0usize;
                for rel in memchr::memchr2_iter(b' ', SP_BYTES[0], &bytes[1..]) {
                    let i = rel + 1;
                    if bytes[i] == b' ' || bytes[i..].starts_with(SP_BYTES) {
                        let p = start == 0 && prepend_first;
                        total += self.count_unigram_raw_word_cached(
                            &bytes[start..i],
                            p,
                            !p,
                            cache.as_deref_mut(),
                        );
                        start = i;
                    }
                }
                let p = start == 0 && prepend_first;
                total + self.count_unigram_raw_word_cached(&bytes[start..], p, !p, cache)
            });
        }
        prepend.count_normalized(text, orig_start, replacement, split, |word| {
            self.viterbi_count(word)
        })
    }

    /// Count a metaspace-split word, checking L1 `verified_single` BEFORE touching `MergeCache`
    /// so `MergeCache` stays 100% dedicated to multi-token Viterbi DP misses, and running
    /// zero-copy `viterbi_count_sp_raw` on leading-space / prepended-space words.
    #[inline(always)]
    fn count_unigram_raw_word_cached<'a>(
        &self,
        raw: &'a [u8],
        prepend_sp: bool,
        allow_cache: bool,
        cache: Option<&mut MergeCache<'a, u64>>,
    ) -> u64 {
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
            if raw.len() <= VERIFIED_SINGLE_MAX_BYTES
                && self
                    .verified_single
                    .as_ref()
                    .is_some_and(|vs| vs.contains(raw))
            {
                return 1;
            }
            return if allow_cache && let Some(cache) = cache {
                cache.count(raw, || self.viterbi_count_bytes_uncached(raw))
            } else {
                self.viterbi_count_bytes_uncached(raw)
            };
        };
        if allow_cache && let Some(cache) = cache {
            return cache.count(raw, || self.viterbi_count_sp_raw(rest));
        }
        self.viterbi_count_sp_raw(rest)
    }

    /// Zero-copy Viterbi DP for `"▁" + rest`, starting at pre-resolved `trie.sp_root`.
    fn viterbi_count_sp_raw(&self, rest: &[u8]) -> u64 {
        #[derive(Clone, Copy)]
        struct Path {
            score: f64,
            tokens: u64,
        }
        const EMPTY: Path = Path {
            score: f64::NEG_INFINITY,
            tokens: 0,
        };
        const UNKNOWN: u64 = 1 << 63;
        const COMPACT: usize = 16;
        const TINY: usize = 32;
        const MASK: usize = MAX_UNIGRAM_PIECE_BYTES - 1;

        let total = 1 + rest.len();
        let mut compact;
        let mut small;
        let mut medium;
        let mut large;
        let best: &mut [Path] = if total < COMPACT {
            compact = [EMPTY; COMPACT];
            &mut compact
        } else if total < TINY {
            small = [EMPTY; TINY];
            &mut small
        } else if total <= STACK_VITERBI_MAX {
            medium = [EMPTY; STACK_VITERBI_MAX + 1];
            &mut medium
        } else {
            large = vec![EMPTY; (total + 1).min(MAX_UNIGRAM_PIECE_BYTES)];
            &mut large
        };
        let wrapping = total >= MAX_UNIGRAM_PIECE_BYTES;

        // Position 0: consume `▁` (mapped to coordinate 1) and all `▁ + prefix` pieces via `sp_root`.
        // Keep `best[0] == EMPTY` so ring-buffer wraparound at `total >= MAX_UNIGRAM_PIECE_BYTES`
        // never sees a stale `0.0` score from position 0.
        if let Some(sp_node) = self.trie.sp_root {
            let sp = &self.trie.nodes[sp_node];
            if let Some(unknown) = sp.terminal {
                best[1] = Path {
                    score: sp.score,
                    tokens: if unknown { UNKNOWN | 1 } else { 1 },
                };
            } else {
                best[1] = Path {
                    score: self.unk_score,
                    tokens: UNKNOWN | 1,
                };
            }
            self.trie
                .common_prefix_search_from(sp_node, rest, |len, unknown, score| {
                    let slot = &mut best[(1 + len) & MASK];
                    if score > slot.score {
                        *slot = Path {
                            score,
                            tokens: if unknown { UNKNOWN | 1 } else { 1 },
                        };
                    }
                });
        } else {
            best[1] = Path {
                score: self.unk_score,
                tokens: UNKNOWN | 1,
            };
        }

        let mut pos = 0usize;
        while pos < rest.len() {
            let idx = 1 + pos;
            let previous = best[idx & MASK];
            if wrapping {
                best[idx & MASK] = EMPTY;
            }
            let count = previous.tokens & !UNKNOWN;
            let next_unknown = UNKNOWN | (count + u64::from(previous.tokens & UNKNOWN == 0));
            let width = match rest[pos] {
                0..=0x7f => 1,
                0x80..=0xdf => 2,
                0xe0..=0xef => 3,
                _ => 4,
            };
            let mut visit = |len: usize, unknown: bool, score: f64| {
                let slot = &mut best[(idx + len) & MASK];
                let score = previous.score + score;
                if score > slot.score {
                    *slot = Path {
                        score,
                        tokens: if unknown { next_unknown } else { count + 1 },
                    };
                }
            };
            let mut single = false;
            self.trie
                .common_prefix_search_from(0, &rest[pos..], |len, unknown, score| {
                    single |= len == width;
                    visit(len, unknown, score);
                });
            if !single {
                visit(width, true, self.unk_score);
            }
            pos += width;
        }
        best[total & MASK].tokens & !UNKNOWN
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

    /// Branch-and-bound single-token verification for vocab pieces (`2..=VERIFIED_SINGLE_MAX_BYTES`)
    /// when all vocabulary scores are non-positive (`max_score <= 0.0`, i.e. log-probabilities).
    ///
    /// Because every edge weight in the Viterbi DAG is `<= 0.0` and `unk_score < min_score <= target`,
    /// any intermediate prefix with `score <= target` can never reach the end with strictly higher
    /// score than the 1-token path `target`, allowing ~85-95% of trie lookups to be pruned safely.
    fn viterbi_is_single_nonpos(&self, b: &[u8], max_first_byte: &[f64; 256]) -> bool {
        debug_assert!((2..=VERIFIED_SINGLE_MAX_BYTES).contains(&b.len()));
        let mut best = [f64::NEG_INFINITY; VERIFIED_SINGLE_MAX_BYTES + 1];
        let (rest, base, total) = if b.len() > 3
            && &b[..3] == SP_BYTES
            && let Some(sp_node) = self.trie.sp_root
        {
            let rest = &b[3..];
            let sp = &self.trie.nodes[sp_node];
            best[1] = if sp.terminal.is_some() {
                sp.score
            } else {
                self.unk_score
            };
            self.trie
                .common_prefix_search_from(sp_node, rest, |len, _unknown, score| {
                    let slot = &mut best[1 + len];
                    if score > *slot {
                        *slot = score;
                    }
                });
            (rest, 1usize, 1 + rest.len())
        } else {
            self.trie.common_prefix_search(b, |len, _unknown, score| {
                let slot = &mut best[len];
                if score > *slot {
                    *slot = score;
                }
            });
            (b, 0usize, b.len())
        };
        let target = best[total];
        if !target.is_finite() {
            return self.viterbi_count_bytes_uncached(b) == 1;
        }
        let mut pos = if base == 0 {
            match rest[0] {
                0..=0x7f => 1,
                0x80..=0xdf => 2,
                0xe0..=0xef => 3,
                _ => 4,
            }
        } else {
            0
        };
        while pos < rest.len() {
            let idx = base + pos;
            let first = rest[pos];
            let width = match first {
                0..=0x7f => 1,
                0x80..=0xdf => 2,
                0xe0..=0xef => 3,
                _ => 4,
            };
            let prev = best[idx];
            // Because IEEE-754 addition is monotone and all weights are `<= 0.0`, no path
            // starting with `first` can exceed `prev + max_first_byte[first]`.
            if prev + max_first_byte[first as usize] > target {
                let mut beaten = false;
                self.trie
                    .common_prefix_search(&rest[pos..], |len, _unknown, score| {
                        let cand = prev + score;
                        if cand > target {
                            let dest = idx + len;
                            if dest == total {
                                beaten = true;
                            } else if cand > best[dest] {
                                best[dest] = cand;
                            }
                        }
                    });
                if beaten {
                    return false;
                }
            }
            pos += width;
        }
        true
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

fn deserialize_unigram_vocab<'de: 'a, 'a, D>(
    deserializer: D,
) -> Result<Vec<(Cow<'a, str>, f64)>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    struct VocabVisitor;
    impl<'de> serde::de::Visitor<'de> for VocabVisitor {
        type Value = Vec<(Cow<'de, str>, f64)>;
        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("a sequence of [piece, score] pairs")
        }
        fn visit_seq<A: serde::de::SeqAccess<'de>>(
            self,
            mut seq: A,
        ) -> Result<Self::Value, A::Error> {
            let cap = seq
                .size_hint()
                .unwrap_or_else(|| (json_bytes_hint() / 64).min(262_144));
            let mut out = Vec::with_capacity(cap);
            while let Some((BorrowedStr(s), score)) =
                seq.next_element::<(BorrowedStr<'de>, f64)>()?
            {
                out.push((s, score));
            }
            Ok(out)
        }
    }
    deserializer.deserialize_seq(VocabVisitor)
}

#[derive(Deserialize)]
struct RawTokenizerMeta {
    #[serde(default)]
    added_tokens: Vec<RawAddedToken>,
    normalizer: Option<RawNorm>,
    pre_tokenizer: Option<RawPreTok>,
    model: RawModelMeta,
}

#[derive(Deserialize)]
struct RawModelMeta {
    #[serde(rename = "type")]
    kind: Option<String>,
    unk_id: Option<u32>,
    byte_fallback: Option<bool>,
}

#[derive(Deserialize)]
struct RawTokenizer<'a> {
    #[serde(default)]
    added_tokens: Vec<RawAddedToken>,
    normalizer: Option<RawNorm>,
    pre_tokenizer: Option<RawPreTok>,
    #[serde(borrow)]
    model: RawModel<'a>,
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
struct RawModel<'a> {
    #[serde(rename = "type")]
    kind: Option<String>,
    unk_id: Option<u32>,
    byte_fallback: Option<bool>,
    #[serde(borrow, deserialize_with = "deserialize_unigram_vocab")]
    vocab: Vec<(Cow<'a, str>, f64)>,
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

    #[test]
    fn large_unigram_trie_parallel_build_matches_exact_lookup() {
        let mut vocab = Vec::with_capacity(20_000);
        vocab.push((Cow::Borrowed("<unk>"), 0.0));
        vocab.push((Cow::Borrowed("▁"), -1.0));
        for b in b'a'..=b'z' {
            vocab.push((Cow::Owned((b as char).to_string()), -5.0));
        }
        // Populate >16,384 `▁`-prefixed pieces to exercise the depth-4 balanced parallel frontier.
        for i in 0..18_000usize {
            let c0 = (b'a' + (i % 26) as u8) as char;
            let c1 = (b'a' + ((i / 26) % 26) as u8) as char;
            let c2 = (b'a' + ((i / 676) % 26) as u8) as char;
            let suffix = i / 17_576;
            vocab.push((Cow::Owned(format!("▁{c0}{c1}{c2}{suffix}")), -2.5));
        }
        let (trie, _) = ByteTrie::build(&vocab, 0).unwrap();
        assert!(trie.sp_root.is_some());
        for (piece, score) in vocab.iter().skip(2).step_by(97) {
            let node_idx = trie.walk(0, piece.as_bytes()).expect("piece in trie");
            assert_eq!(trie.nodes[node_idx].terminal, Some(false));
            assert!((trie.nodes[node_idx].score - *score).abs() < 1e-12);
        }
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
        // Also exercise ring-buffer wraparound in `viterbi_count_sp_raw` (> 1024-byte leading-space word).
        let sp_u = tokenizer(vec![
            ("<unk>".into(), 0.0),
            ("▁".into(), -1.0),
            ("▁a".into(), -0.5),
            ("ab".into(), -0.5),
            ("a".into(), -2.0),
            ("b".into(), -2.0),
        ]);
        let long_sp = format!(" {}", "ab".repeat(700));
        assert_eq!(
            sp_u.count(&long_sp),
            sp_u.viterbi_count_bytes_uncached(long_sp.replace(' ', "▁").as_bytes())
        );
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

    #[test]
    fn viterbi_is_single_nonpos_matches_exact_viterbi() {
        let vocab = vec![
            ("<unk>".into(), 0.0),
            ("▁".into(), -1.5),
            ("a".into(), -1.0),
            ("b".into(), -1.0),
            ("ab".into(), -2.0),   // exact tie with a+b -> 1 token wins
            ("ba".into(), -2.5),   // worse than b+a (-2.0) -> 2 tokens win
            ("▁a".into(), -2.0),   // beats ▁+a (-2.5) -> 1 token
            ("▁ab".into(), -3.0),  // beats ▁+a+b (-3.5) and ▁a+b (-3.0 tie -> 1 wins!)
            ("▁ba".into(), -4.0),  // worse than ▁+b+a (-3.5) -> 3 tokens win
            ("▁aba".into(), -4.5), // worse than ▁ab+a (-4.0) -> 2 tokens win
            ("▁ababa".into(), -5.0),
        ];
        let u = tokenizer(vocab.clone());
        let mut max_first_byte = [u.unk_score; 256];
        for (piece, score) in &vocab {
            if let Some(&b0) = piece.as_bytes().first() {
                max_first_byte[b0 as usize] = max_first_byte[b0 as usize].max(*score);
            }
        }
        for (piece, _) in &vocab {
            let b = piece.as_bytes();
            if b.len() >= 2 && piece != "<unk>" {
                let exact = u.viterbi_count_bytes_uncached(b) == 1;
                assert_eq!(
                    u.viterbi_is_single_nonpos(b, &max_first_byte),
                    exact,
                    "tight first-byte bound mismatch on piece {piece:?}"
                );
                assert_eq!(
                    u.viterbi_is_single_nonpos(b, &[0.0; 256]),
                    exact,
                    "zero bound mismatch on piece {piece:?}"
                );
            }
        }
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
