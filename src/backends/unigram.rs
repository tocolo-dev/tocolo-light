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

const ASCII_PAIR_KEYS: usize = 128 * 128;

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
    /// L1-resident single-byte ASCII transitions from root (`(score, is_unknown)` with `unk_score`
    /// fallback baked in), eliminating depth-0/1 trie hops on every ASCII byte in Viterbi DP.
    ascii_single: Box<[(f64, bool); 128]>,
    /// L2-resident 2-byte ASCII transition table from root (`NONE_NODE` when absent, else depth-2
    /// node index), short-circuiting ~70-85% of ASCII Viterbi transitions without touching `nodes`.
    ascii_pair_nodes: Box<[u32; ASCII_PAIR_KEYS]>,
    /// L1-resident single-byte ASCII transitions from `sp_root` (`(score, is_unknown, is_terminal)`).
    sp_ascii_single: Box<[(f64, bool, bool); 128]>,
    /// L2-resident 2-byte ASCII transition table from `sp_root`.
    sp_ascii_pair_nodes: Box<[u32; ASCII_PAIR_KEYS]>,
    /// 2 KiB L1 bitset: bit `(a, b)` is 1 iff some vocab piece contains `[a, b]` or `<unk>`
    /// fusion can cross `(a, b)`. When clear, every Viterbi path must break cleanly between `a` and `b`.
    ascii_cross: [u64; 256],
    /// 16-byte bitset: bit `b` is 1 iff `'▁'` can merge with or fuse `<unk>` into ASCII byte `b`.
    sp_ascii_cross: [u64; 2],
    /// L1 128-byte exact token count (`1` or `2`) for `"▁" + [b]` (`b < 128`).
    sp_ascii1_tokens: [u8; 128],
    /// L1 16 KiB exact token count (`1` or `2`) for plain 2-byte ASCII `[b0, b1]`.
    ascii2_tokens: Box<[u8; ASCII_PAIR_KEYS]>,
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

#[derive(Clone, Copy)]
struct SortPiece<'a> {
    /// Big-endian first 8 bytes (zero-padded) so >95% of sort comparisons and all `depth < 8`
    /// trie BFS edge reads execute purely in registers without dereferencing into `vocab`.
    prefix: u64,
    bytes: &'a [u8],
    id: u32,
}

#[inline(always)]
fn pack_be_prefix8(bytes: &[u8]) -> u64 {
    if let Some(chunk) = bytes.first_chunk::<8>() {
        u64::from_be_bytes(*chunk)
    } else {
        let mut buf = [0u8; 8];
        buf[..bytes.len()].copy_from_slice(bytes);
        u64::from_be_bytes(buf)
    }
}

#[inline(always)]
fn piece_byte_at(p: &SortPiece<'_>, depth: usize) -> u8 {
    if depth < 8 {
        (p.prefix >> ((7 - depth) * 8)) as u8
    } else {
        p.bytes[depth]
    }
}

type SortedPieces<'a> = Vec<SortPiece<'a>>;

impl ByteTrie {
    const DENSE: u16 = 16;

    fn build<'a>(
        vocab: &'a [(Cow<'_, str>, f64)],
        unk_id: u32,
        unk_score: f64,
    ) -> Result<(Self, SortedPieces<'a>), Error> {
        if vocab.len() >= u32::MAX as usize {
            return Err(Error::Artifact(
                "Unigram vocabulary exceeds u32 limit".into(),
            ));
        }
        // Sorting by original index within equal strings preserves the last
        // vocabulary entry, including whether it is the unknown token.
        let mut sorted: Vec<SortPiece<'a>> = vocab
            .iter()
            .enumerate()
            .filter(|(_, (s, _))| !s.is_empty())
            .map(|(id, (s, _))| {
                let bytes = s.as_bytes();
                SortPiece {
                    prefix: pack_be_prefix8(bytes),
                    bytes,
                    id: id as u32,
                }
            })
            .collect();
        let cmp_piece = |a: &SortPiece<'_>, b: &SortPiece<'_>| {
            a.prefix
                .cmp(&b.prefix)
                .then_with(|| a.bytes.cmp(b.bytes))
                .then_with(|| a.id.cmp(&b.id))
        };
        #[cfg(feature = "parallel")]
        if sorted.len() >= 16_384 && rayon::current_num_threads() > 1 {
            use rayon::prelude::*;
            sorted.par_sort_unstable_by(cmp_piece);
        } else {
            sorted.sort_unstable_by(cmp_piece);
        }
        #[cfg(not(feature = "parallel"))]
        sorted.sort_unstable_by(cmp_piece);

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
                let p = sorted[g_start];
                if p.bytes.len() == depth {
                    nodes.push(TrieNode {
                        start: labels.len() as u32,
                        len: 0,
                        terminal: Some(p.id == unk_id),
                        first_label: 0,
                        score: vocab[p.id as usize].1,
                    });
                } else {
                    let edge = piece_byte_at(&p, depth);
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
                let p = sorted[g_start];
                if p.bytes.len() != depth {
                    break;
                }
                terminal = Some(p.id == unk_id);
                score = vocab[p.id as usize].1;
                g_start += 1;
            }
            let start = labels.len();
            if g_start < g_end {
                if g_end - g_start == 1 {
                    let edge = piece_byte_at(&sorted[g_start], depth);
                    labels.push(edge);
                    queue.push_back(BfsItem {
                        start: g_start as u32,
                        end: g_end as u32,
                        depth: (depth + 1) as u16,
                    });
                } else {
                    let mut c_start = g_start;
                    let mut edge = piece_byte_at(&sorted[c_start], depth);
                    for (off, p) in sorted[g_start + 1..g_end].iter().enumerate() {
                        let b = piece_byte_at(p, depth);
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
            // Expand the top BFS levels serially (< 0.5 ms) until large `▁` / CJK / Latin
            // subtrees split into balanced <= 1,024-entry branches across all workers.
            let is_big = |it: BfsItem| it.depth < 6 && (it.end - it.start) > 1_024;
            let mut big_in_queue = usize::from(is_big(queue[0]));
            while big_in_queue > 0 && nodes.len() < 16_384 {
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
                let mut subtries = subtries?;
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
                subtries
                    .par_iter_mut()
                    .zip(offsets.par_iter().copied())
                    .for_each(|(sub, (node_off, dense_off))| {
                        sub.root = shift_node(sub.root, node_off, dense_off);
                        for n in &mut sub.tail_nodes {
                            *n = shift_node(*n, node_off, dense_off);
                        }
                        for tbl in &mut sub.dense {
                            for slot in tbl.iter_mut() {
                                if *slot != NONE_NODE {
                                    *slot = (node_off + *slot as usize - 1) as u32;
                                }
                            }
                        }
                    });
                nodes.reserve(subtries.len() + total_nodes - labels.len());
                labels.reserve(total_nodes - labels.len());
                dense.reserve(total_dense - dense.len());
                for sub in &subtries {
                    nodes.push(sub.root);
                }
                for sub in subtries {
                    nodes.extend_from_slice(&sub.tail_nodes);
                    labels.extend_from_slice(&sub.tail_labels);
                    dense.extend(sub.dense);
                }
                let unk_bytes = vocab
                    .get(unk_id as usize)
                    .map(|(s, _)| s.as_bytes())
                    .unwrap_or(&[]);
                return Ok((
                    Self::finish_build(labels, nodes, dense, unk_score, &sorted, unk_bytes),
                    sorted,
                ));
            }
        }

        while let Some(item) = queue.pop_front() {
            step_bfs(item, &mut labels, &mut nodes, &mut dense, &mut queue)?;
        }
        let unk_bytes = vocab
            .get(unk_id as usize)
            .map(|(s, _)| s.as_bytes())
            .unwrap_or(&[]);
        Ok((
            Self::finish_build(labels, nodes, dense, unk_score, &sorted, unk_bytes),
            sorted,
        ))
    }

    fn finish_build(
        labels: Vec<u8>,
        nodes: Vec<TrieNode>,
        dense: Vec<[u32; 256]>,
        unk_score: f64,
        sorted: &[SortPiece<'_>],
        unk_bytes: &[u8],
    ) -> Self {
        let mut ascii_single = Box::new([(unk_score, true); 128]);
        let mut ascii_pair_nodes: Box<[u32; ASCII_PAIR_KEYS]> = vec![NONE_NODE; ASCII_PAIR_KEYS]
            .into_boxed_slice()
            .try_into()
            .expect("fixed ASCII pair table length");
        let mut sp_ascii_single = Box::new([(f64::NEG_INFINITY, false, false); 128]);
        let mut sp_ascii_pair_nodes: Box<[u32; ASCII_PAIR_KEYS]> = vec![NONE_NODE; ASCII_PAIR_KEYS]
            .into_boxed_slice()
            .try_into()
            .expect("fixed ASCII pair table length");

        Self::fill_ascii_pairs(
            &nodes,
            &labels,
            &dense,
            0,
            &mut *ascii_pair_nodes,
            |b0, n1| {
                if let Some(is_unk) = n1.terminal {
                    ascii_single[b0] = (n1.score, is_unk);
                }
            },
        );
        let sp_root = Self::walk_raw(&nodes, &labels, &dense, 0, SP_BYTES);
        if let Some(sp_node) = sp_root {
            Self::fill_ascii_pairs(
                &nodes,
                &labels,
                &dense,
                sp_node,
                &mut *sp_ascii_pair_nodes,
                |b0, n1| {
                    if let Some(is_unk) = n1.terminal {
                        sp_ascii_single[b0] = (n1.score, is_unk, true);
                    }
                },
            );
        }

        // Exact zero-crossing bitset for ASCII byte pairs `(a, b)` in Viterbi DP.
        let mut ascii_cross = [0u64; 256];
        for p in sorted {
            for w in p.bytes.windows(2) {
                if (w[0] | w[1]) < 128 {
                    ascii_cross[((w[0] as usize) << 1) | ((w[1] >> 6) as usize)] |=
                        1u64 << (w[1] & 63);
                }
            }
        }
        let unk_first = unk_bytes.first().copied().filter(|&b| b < 128);
        let unk_last = unk_bytes.last().copied().filter(|&b| b < 128);
        for a in 0usize..128 {
            if ascii_single[a].1 || unk_last == Some(a as u8) {
                ascii_cross[a << 1] = u64::MAX;
                ascii_cross[(a << 1) | 1] = u64::MAX;
            }
        }
        for b in 0usize..128 {
            if ascii_single[b].1 || unk_first == Some(b as u8) {
                let word = b >> 6;
                let bit = 1u64 << (b & 63);
                for a in 0usize..128 {
                    ascii_cross[(a << 1) | word] |= bit;
                }
            }
        }

        // Exact zero-crossing bitset for `'▁' | b` at word start.
        let (sp_score, sp_unk) = match sp_root.and_then(|idx| {
            let n = &nodes[idx];
            n.terminal.map(|u| (n.score, u))
        }) {
            Some(pair) => pair,
            None => (unk_score, true),
        };
        let mut sp_ascii_cross = if sp_unk { [u64::MAX; 2] } else { [0u64; 2] };
        if !sp_unk && let Some(sp_node) = sp_root {
            for b in 0usize..128 {
                if Self::step_raw(&nodes, &labels, &dense, &nodes[sp_node], b as u8).is_some()
                    || ascii_single[b].1
                    || unk_first == Some(b as u8)
                {
                    sp_ascii_cross[b >> 6] |= 1u64 << (b & 63);
                }
            }
        }

        // Exact 1-cycle L1 count for `"▁" + [b]` (`b < 128`).
        let mut sp_ascii1_tokens = [2u8; 128];
        for b in 0usize..128 {
            let (s1, u1) = ascii_single[b];
            let two_score = sp_score + s1;
            let two_tokens = if sp_unk && u1 { 1u8 } else { 2u8 };
            let (s_comb, _, t_comb) = sp_ascii_single[b];
            sp_ascii1_tokens[b] = if t_comb && two_score <= s_comb {
                1
            } else {
                two_tokens
            };
        }

        // Exact 1-cycle L1 count for plain 2-byte ASCII `[b0, b1]`.
        let mut ascii2_tokens: Box<[u8; ASCII_PAIR_KEYS]> = vec![2u8; ASCII_PAIR_KEYS]
            .into_boxed_slice()
            .try_into()
            .expect("fixed ASCII pair table length");
        for b0 in 0usize..128 {
            let (s0, u0) = ascii_single[b0];
            let row = b0 << 7;
            for b1 in 0usize..128 {
                let (s1, u1) = ascii_single[b1];
                let two_score = s0 + s1;
                let two_tokens = if u0 && u1 { 1u8 } else { 2u8 };
                let n2 = ascii_pair_nodes[row | b1];
                let comb_wins = if n2 != NONE_NODE {
                    let node = &nodes[n2 as usize];
                    node.terminal.is_some() && two_score <= node.score
                } else {
                    false
                };
                ascii2_tokens[row | b1] = if comb_wins { 1 } else { two_tokens };
            }
        }

        Self {
            labels,
            nodes,
            dense,
            sp_root,
            ascii_single,
            ascii_pair_nodes,
            sp_ascii_single,
            sp_ascii_pair_nodes,
            ascii_cross,
            sp_ascii_cross,
            sp_ascii1_tokens,
            ascii2_tokens,
        }
    }

    #[inline(always)]
    fn ascii_crosses(&self, a: u8, b: u8) -> bool {
        debug_assert!((a | b) < 128);
        ((self.ascii_cross[((a as usize) << 1) | ((b >> 6) as usize)] >> (b & 63)) & 1) != 0
    }

    #[inline(always)]
    fn sp_ascii_crosses(&self, b: u8) -> bool {
        debug_assert!(b < 128);
        ((self.sp_ascii_cross[(b >> 6) as usize] >> (b & 63)) & 1) != 0
    }

    fn walk_raw(
        nodes: &[TrieNode],
        labels: &[u8],
        dense: &[[u32; 256]],
        mut node_idx: usize,
        bytes: &[u8],
    ) -> Option<usize> {
        for &byte in bytes {
            node_idx = Self::step_raw(nodes, labels, dense, &nodes[node_idx], byte)?;
        }
        Some(node_idx)
    }

    #[inline(always)]
    fn step_raw(
        _nodes: &[TrieNode],
        labels: &[u8],
        dense: &[[u32; 256]],
        node: &TrieNode,
        byte: u8,
    ) -> Option<usize> {
        let len = node.len as usize;
        if len == 0 {
            return None;
        }
        if len == 1 {
            return (node.first_label == byte).then_some(node.start as usize);
        }
        if node.len >= Self::DENSE {
            let next = dense[node.start as usize][byte as usize];
            return (next != NONE_NODE).then_some(next as usize);
        }
        if byte < node.first_label {
            return None;
        }
        let start = node.start as usize;
        let slice = &labels[start..start + len];
        let mut lo = 0usize;
        let mut hi = len;
        while lo < hi {
            let mid = (lo + hi) >> 1;
            let b = slice[mid];
            if b < byte {
                lo = mid + 1;
            } else if b > byte {
                hi = mid;
            } else {
                return Some(start + mid);
            }
        }
        None
    }

    fn fill_ascii_pairs(
        nodes: &[TrieNode],
        labels: &[u8],
        dense: &[[u32; 256]],
        root_idx: usize,
        pair_table: &mut [u32],
        mut on_single: impl FnMut(usize, &TrieNode),
    ) {
        for b0 in 0usize..128 {
            let Some(c1) = Self::step_raw(nodes, labels, dense, &nodes[root_idx], b0 as u8) else {
                continue;
            };
            let n1 = nodes[c1];
            on_single(b0, &n1);
            let nlen = n1.len;
            if nlen == 0 {
                continue;
            }
            let row = b0 << 7;
            let start = n1.start as usize;
            if nlen == 1 {
                let b1 = n1.first_label as usize;
                if b1 < 128 {
                    pair_table[row | b1] = start as u32;
                }
            } else if nlen >= Self::DENSE {
                let d = &dense[start];
                for b1 in 0usize..128 {
                    let c2 = d[b1];
                    if c2 != NONE_NODE {
                        pair_table[row | b1] = c2;
                    }
                }
            } else {
                for (off, &edge) in labels[start..start + nlen as usize].iter().enumerate() {
                    if edge < 128 {
                        pair_table[row | edge as usize] = (start + off) as u32;
                    } else {
                        break;
                    }
                }
            }
        }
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
        if nlen >= 9 {
            return labels.binary_search(&byte).ok().map(|pos| start + pos);
        }
        let pos = labels.iter().position(|&edge| edge >= byte)?;
        (labels[pos] == byte).then_some(start + pos)
    }

    #[cfg(test)]
    fn walk(&self, node_idx: usize, bytes: &[u8]) -> Option<usize> {
        Self::walk_raw(&self.nodes, &self.labels, &self.dense, node_idx, bytes)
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

#[derive(Clone, Copy)]
enum AsciiFastNorm {
    None,
    /// `WhitespaceThenMetaspace('▁', prepend, split=true)` with ASCII-whitespace-only rewrites:
    /// printable ASCII + `\t/\n/\r` need zero normalization before whitespace splitting.
    WhitespaceNoOp {
        prepend: PrependScheme,
    },
    /// `Metaspace('▁', prepend, split=true)` where any run of `' ' | '\t' | '\n' | '\r'`
    /// collapses to a single metaspace boundary, optionally stripping trailing whitespace.
    CollapseMetaspace {
        prepend: PrependScheme,
        strip_right: bool,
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
    ascii_fast_norm: AsciiFastNorm,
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
        let (trie, sorted) = ByteTrie::build(vocab, unk_id, unk_score)?;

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
        let ascii_fast_norm = classify_ascii_fast_norm(&norm_steps, &pre_tok);

        let mut model = Self {
            trie,
            verified_single: None,
            unk_score,
            added_raw,
            added_normalized,
            norm_steps,
            pre_tok,
            ascii_fast_norm,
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
        // `count_unigram_raw_word_cached` strips both `b' '` and `SP_BYTES` (`▁`) before probing
        // `verified_single` with leading `b' '`, so we only ever need the raw `" word"` form.
        let raw_only_verified = uses_sp_split;
        let nonpos_scores = max_score <= 0.0;
        let max_first_byte = if nonpos_scores {
            let mut bounds = [unk_score; 256];
            for p in &sorted {
                let s = vocab[p.id as usize].1;
                let slot = &mut bounds[(p.prefix >> 56) as usize];
                if s > *slot {
                    *slot = s;
                }
            }
            bounds
        } else {
            [0.0; 256]
        };
        let verify_entry = |p: &SortPiece<'_>| -> Option<(f64, &str)> {
            let b = p.bytes;
            if !(2..=VERIFIED_SINGLE_MAX_BYTES).contains(&b.len()) {
                return None;
            }
            let (piece, score) = &vocab[p.id as usize];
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

    /// Count an interior slice reusing a caller-owned `MergeCache` across sampled windows.
    pub(crate) fn count_interior_with_cache<'a>(
        &self,
        text: &'a str,
        cache: &mut MergeCache<'a, u64>,
    ) -> u64 {
        if text.is_empty() {
            return 0;
        }
        self.count_serial_with_cache(text, 1, Some(cache))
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
        if !matches!(self.ascii_fast_norm, AsciiFastNorm::None)
            && is_plain_ascii_ws(text.as_bytes())
        {
            return self.count_ascii_fast_norm(text.as_bytes(), 0, None);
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
        if self.added_normalized.is_none()
            && !matches!(self.ascii_fast_norm, AsciiFastNorm::None)
            && is_plain_ascii_ws(segment.as_bytes())
        {
            return self.count_ascii_fast_norm(segment.as_bytes(), orig_start, cache);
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

    /// Zero-allocation streaming ASCII path for `bge-m3`, `bge-reranker-v2-m3`, `e5-large`, and
    /// `mdeberta-v3-base` when all bytes are printable ASCII or `\t`/`\n`/`\r`.
    fn count_ascii_fast_norm<'a>(
        &self,
        bytes: &'a [u8],
        orig_start: usize,
        ext_cache: Option<&mut MergeCache<'a, u64>>,
    ) -> u64 {
        let using_ext_cache = ext_cache.is_some();
        match self.ascii_fast_norm {
            AsciiFastNorm::None => unreachable!(),
            AsciiFastNorm::WhitespaceNoOp { prepend } => {
                let n = bytes.len();
                let mut i = 0usize;
                while i < n && matches!(bytes[i], b' ' | b'\t' | b'\n' | b'\r') {
                    i += 1;
                }
                if i == n {
                    return 0;
                }
                let first_start = i;
                while i < n && !matches!(bytes[i], b' ' | b'\t' | b'\n' | b'\r') {
                    i += 1;
                }
                let first_prefix = prepend.enabled(orig_start + first_start);
                let prefix = matches!(prepend, PrependScheme::Always);
                let mut run = |mut cache: Option<&mut MergeCache<'a, u64>>| {
                    let mut total = self.count_unigram_raw_word_cached(
                        &bytes[first_start..i],
                        first_prefix,
                        first_prefix == prefix,
                        cache.as_deref_mut(),
                    );
                    while i < n {
                        while i < n && matches!(bytes[i], b' ' | b'\t' | b'\n' | b'\r') {
                            i += 1;
                        }
                        if i == n {
                            break;
                        }
                        let w_start = i;
                        while i < n && !matches!(bytes[i], b' ' | b'\t' | b'\n' | b'\r') {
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
                if using_ext_cache {
                    run(ext_cache)
                } else {
                    MergeCache::with_for_len(n, run)
                }
            }
            AsciiFastNorm::CollapseMetaspace {
                prepend,
                strip_right,
            } => {
                let mut n = bytes.len();
                if strip_right {
                    while n > 0 && matches!(bytes[n - 1], b' ' | b'\t' | b'\n' | b'\r') {
                        n -= 1;
                    }
                    if n == 0 {
                        return 0;
                    }
                }
                let leading_ws = matches!(bytes[0], b' ' | b'\t' | b'\n' | b'\r');
                let mut i = 0usize;
                while i < n && matches!(bytes[i], b' ' | b'\t' | b'\n' | b'\r') {
                    i += 1;
                }
                if i == n {
                    // `!strip_right` and entire segment collapsed to a single `" "` -> `"▁"`.
                    return 1;
                }
                let first_start = i;
                while i < n && !matches!(bytes[i], b' ' | b'\t' | b'\n' | b'\r') {
                    i += 1;
                }
                let first_prefix = leading_ws || prepend.enabled(orig_start);
                let trailing_sp =
                    !strip_right && matches!(bytes[n - 1], b' ' | b'\t' | b'\n' | b'\r');
                let mut run = |mut cache: Option<&mut MergeCache<'a, u64>>| {
                    let mut total = if first_start > 0 && bytes[first_start - 1] == b' ' {
                        self.count_unigram_raw_word_cached(
                            &bytes[first_start - 1..i],
                            false,
                            true,
                            cache.as_deref_mut(),
                        )
                    } else {
                        self.count_unigram_raw_word_cached(
                            &bytes[first_start..i],
                            first_prefix,
                            !using_ext_cache && first_prefix,
                            cache.as_deref_mut(),
                        )
                    };
                    while i < n {
                        while i < n && matches!(bytes[i], b' ' | b'\t' | b'\n' | b'\r') {
                            i += 1;
                        }
                        if i == n {
                            break;
                        }
                        let w_start = i;
                        while i < n && !matches!(bytes[i], b' ' | b'\t' | b'\n' | b'\r') {
                            i += 1;
                        }
                        // Reuse the preceding literal `b' '` byte when available so cache keys
                        // (`b" word"`) are 100% consistent with `count_metaspace_piece`.
                        if bytes[w_start - 1] == b' ' {
                            total += self.count_unigram_raw_word_cached(
                                &bytes[w_start - 1..i],
                                false,
                                true,
                                cache.as_deref_mut(),
                            );
                        } else {
                            total += self.count_unigram_raw_word_cached(
                                &bytes[w_start..i],
                                true,
                                !using_ext_cache,
                                cache.as_deref_mut(),
                            );
                        }
                    }
                    total + u64::from(trailing_sp)
                };
                if using_ext_cache {
                    run(ext_cache)
                } else {
                    MergeCache::with_for_len(n, run)
                }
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
            } => {
                self.count_metaspace_piece(text, orig_start, replacement, prepend, split, ext_cache)
            }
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
                    None,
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
                                    self.count_metaspace_piece(
                                        word,
                                        1,
                                        replacement,
                                        prepend,
                                        split,
                                        None,
                                    )
                                })
                            } else {
                                self.count_metaspace_piece(
                                    word,
                                    1,
                                    replacement,
                                    prepend,
                                    split,
                                    None,
                                )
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

    fn count_metaspace_piece<'a>(
        &self,
        text: &'a str,
        orig_start: usize,
        replacement: char,
        prepend: PrependScheme,
        split: bool,
        ext_cache: Option<&mut MergeCache<'a, u64>>,
    ) -> u64 {
        if text.is_empty() {
            return 0;
        }
        if split && replacement == '▁' {
            let bytes = text.as_bytes();
            let prepend_first =
                prepend.enabled(orig_start) && bytes[0] != b' ' && !bytes.starts_with(SP_BYTES);
            let run = |mut cache: Option<&mut MergeCache<'a, u64>>| {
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
            };
            return if ext_cache.is_some() {
                run(ext_cache)
            } else {
                MergeCache::with_for_len(bytes.len(), run)
            };
        }
        prepend.count_normalized(text, orig_start, replacement, split, |word| {
            self.viterbi_count(word)
        })
    }

    /// Count a plain (no leading `'▁'`) sub-piece produced by an exact zero-crossing ASCII cut.
    #[inline(always)]
    fn count_plain_subpiece_cached<'a>(
        &self,
        sub: &'a [u8],
        cache: Option<&mut MergeCache<'a, u64>>,
    ) -> u64 {
        let n = sub.len();
        if n == 0 {
            return 0;
        }
        if n == 1 {
            return 1;
        }
        if n == 2 && (sub[0] | sub[1]) < 128 {
            return u64::from(
                self.trie.ascii2_tokens[((sub[0] as usize) << 7) | (sub[1] as usize)],
            );
        }
        if n <= VERIFIED_SINGLE_MAX_BYTES
            && self
                .verified_single
                .as_ref()
                .is_some_and(|vs| vs.contains(sub))
        {
            return 1;
        }
        if let Some(cache) = cache {
            return cache.count(sub, || self.viterbi_count_bytes_uncached(sub));
        }
        self.viterbi_count_bytes_uncached(sub)
    }

    /// Count `"▁" + rest` (after whole-word `verified_single` & `MergeCache` miss) by splitting at
    /// exact zero-crossing ASCII boundaries before invoking Viterbi DP on any remaining sub-piece.
    #[inline]
    fn count_sp_raw_split_cached<'a>(
        &self,
        raw: &'a [u8],
        rest: &'a [u8],
        raw_has_leading_space: bool,
        mut cache: Option<&mut MergeCache<'a, u64>>,
    ) -> u64 {
        let rlen = rest.len();
        // Check if `'▁'` itself cannot cross into `rest[0]`.
        let split_sp = rlen > 0 && rest[0] < 128 && !self.trie.sp_ascii_crosses(rest[0]);
        if split_sp {
            return 1 + self.count_plain_split_cached(rest, cache);
        }
        // Scan for the first exact zero-crossing ASCII cut inside `rest`.
        let mut first_cut = 0usize;
        for k in 1..rlen {
            let a = rest[k - 1];
            let b = rest[k];
            if (a | b) < 128 && !self.trie.ascii_crosses(a, b) {
                first_cut = k;
                break;
            }
        }
        if first_cut == 0 {
            return self.viterbi_count_sp_raw(rest);
        }
        // First sub-piece carries the leading `'▁'`.
        let head = &rest[..first_cut];
        let mut total = if head.len() == 1 && head[0] < 128 {
            u64::from(self.trie.sp_ascii1_tokens[head[0] as usize])
        } else if first_cut < VERIFIED_SINGLE_MAX_BYTES
            && self.verified_single.as_ref().is_some_and(|vs| {
                if raw_has_leading_space {
                    vs.contains(&raw[..1 + first_cut])
                } else {
                    vs.contains_with_leading_byte(b' ', head)
                }
            })
        {
            1
        } else if raw_has_leading_space && let Some(c) = cache.as_deref_mut() {
            c.count(&raw[..1 + first_cut], || self.viterbi_count_sp_raw(head))
        } else {
            self.viterbi_count_sp_raw(head)
        };
        let mut seg_start = first_cut;
        for k in first_cut + 1..rlen {
            let a = rest[k - 1];
            let b = rest[k];
            if (a | b) < 128 && !self.trie.ascii_crosses(a, b) {
                total +=
                    self.count_plain_subpiece_cached(&rest[seg_start..k], cache.as_deref_mut());
                seg_start = k;
            }
        }
        total + self.count_plain_subpiece_cached(&rest[seg_start..], cache)
    }

    /// Count plain `bytes` (no leading `'▁'`) by splitting at exact zero-crossing ASCII boundaries.
    #[inline]
    fn count_plain_split_cached<'a>(
        &self,
        bytes: &'a [u8],
        mut cache: Option<&mut MergeCache<'a, u64>>,
    ) -> u64 {
        let n = bytes.len();
        let mut first_cut = 0usize;
        for k in 1..n {
            let a = bytes[k - 1];
            let b = bytes[k];
            if (a | b) < 128 && !self.trie.ascii_crosses(a, b) {
                first_cut = k;
                break;
            }
        }
        if first_cut == 0 {
            return self.count_plain_subpiece_cached(bytes, cache);
        }
        let mut total = self.count_plain_subpiece_cached(&bytes[..first_cut], cache.as_deref_mut());
        let mut seg_start = first_cut;
        for k in first_cut + 1..n {
            let a = bytes[k - 1];
            let b = bytes[k];
            if (a | b) < 128 && !self.trie.ascii_crosses(a, b) {
                total +=
                    self.count_plain_subpiece_cached(&bytes[seg_start..k], cache.as_deref_mut());
                seg_start = k;
            }
        }
        total + self.count_plain_subpiece_cached(&bytes[seg_start..], cache)
    }

    /// Count a metaspace-split word, checking L1 tables & `verified_single` BEFORE touching
    /// `MergeCache` so `MergeCache` stays dedicated to multi-token Viterbi DP misses, and splitting
    /// missed words on exact zero-crossing ASCII boundaries before invoking Viterbi DP.
    #[inline(always)]
    fn count_unigram_raw_word_cached<'a>(
        &self,
        raw: &'a [u8],
        prepend_sp: bool,
        allow_cache: bool,
        mut cache: Option<&mut MergeCache<'a, u64>>,
    ) -> u64 {
        if raw.is_empty() {
            return 0;
        }
        if raw.len() == 1 && !prepend_sp {
            return 1;
        }
        let (rest, raw_has_leading_space) = if let Some(rest) = raw.strip_prefix(b" ") {
            if rest.is_empty() {
                return 1;
            }
            if rest.len() == 1 && rest[0] < 128 {
                return u64::from(self.trie.sp_ascii1_tokens[rest[0] as usize]);
            }
            if raw.len() <= VERIFIED_SINGLE_MAX_BYTES
                && self
                    .verified_single
                    .as_ref()
                    .is_some_and(|vs| vs.contains(raw))
            {
                return 1;
            }
            (rest, true)
        } else if let Some(rest) = raw.strip_prefix(SP_BYTES) {
            if rest.is_empty() {
                return 1;
            }
            if rest.len() == 1 && rest[0] < 128 {
                return u64::from(self.trie.sp_ascii1_tokens[rest[0] as usize]);
            }
            if rest.len() < VERIFIED_SINGLE_MAX_BYTES
                && self
                    .verified_single
                    .as_ref()
                    .is_some_and(|vs| vs.contains_with_leading_byte(b' ', rest))
            {
                return 1;
            }
            (rest, false)
        } else if prepend_sp {
            if raw.len() == 1 && raw[0] < 128 {
                return u64::from(self.trie.sp_ascii1_tokens[raw[0] as usize]);
            }
            let raw_len = 1 + raw.len();
            if raw_len <= VERIFIED_SINGLE_MAX_BYTES
                && self
                    .verified_single
                    .as_ref()
                    .is_some_and(|vs| vs.contains_with_leading_byte(b' ', raw))
            {
                return 1;
            }
            (raw, false)
        } else {
            if raw.len() == 2 && (raw[0] | raw[1]) < 128 {
                return u64::from(
                    self.trie.ascii2_tokens[((raw[0] as usize) << 7) | (raw[1] as usize)],
                );
            }
            if raw.len() <= VERIFIED_SINGLE_MAX_BYTES
                && self
                    .verified_single
                    .as_ref()
                    .is_some_and(|vs| vs.contains(raw))
            {
                return 1;
            }
            if allow_cache
                && let Some(c) = cache.as_deref()
                && let Some(hit) = c.get(raw)
            {
                return hit;
            }
            let total = self.count_plain_split_cached(raw, cache.as_deref_mut());
            if allow_cache && let Some(c) = cache {
                c.insert(raw, total);
            }
            return total;
        };
        if allow_cache
            && let Some(c) = cache.as_deref()
            && let Some(hit) = c.get(raw)
        {
            return hit;
        }
        let total =
            self.count_sp_raw_split_cached(raw, rest, raw_has_leading_space, cache.as_deref_mut());
        if allow_cache && let Some(c) = cache {
            c.insert(raw, total);
        }
        total
    }

    /// Zero-copy Viterbi DP for `"▁" + rest`, starting at pre-resolved `trie.sp_root`.
    #[inline]
    fn viterbi_count_sp_raw(&self, rest: &[u8]) -> u64 {
        let total = 1 + rest.len();
        if rest.is_ascii() {
            if total < 16 {
                return self.viterbi_sp_raw_ascii_n::<16>(rest);
            }
            if total < 32 {
                return self.viterbi_sp_raw_ascii_n::<32>(rest);
            }
            if total < 64 {
                return self.viterbi_sp_raw_ascii_n::<64>(rest);
            }
            if total <= STACK_VITERBI_MAX {
                return self.viterbi_sp_raw_ascii_n::<{ STACK_VITERBI_MAX + 1 }>(rest);
            }
        }
        self.viterbi_count_sp_raw_general(rest)
    }

    #[inline(always)]
    fn viterbi_sp_raw_ascii_n<const N: usize>(&self, rest: &[u8]) -> u64 {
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

        let rlen = rest.len();
        let total = 1 + rlen;
        debug_assert!(total < N);
        let mut best = [EMPTY; N];

        if let Some(sp_node) = self.trie.sp_root {
            let sp = &self.trie.nodes[sp_node];
            best[1] = if let Some(unknown) = sp.terminal {
                Path {
                    score: sp.score,
                    tokens: if unknown { UNKNOWN | 1 } else { 1 },
                }
            } else {
                Path {
                    score: self.unk_score,
                    tokens: UNKNOWN | 1,
                }
            };
            if rlen > 0 {
                let b0 = rest[0] as usize;
                let (s1, u1, t1) = self.trie.sp_ascii_single[b0];
                if t1 {
                    best[2] = Path {
                        score: s1,
                        tokens: if u1 { UNKNOWN | 1 } else { 1 },
                    };
                }
                if rlen > 1 {
                    let b1 = rest[1] as usize;
                    let n2_idx = self.trie.sp_ascii_pair_nodes[(b0 << 7) | b1];
                    if n2_idx != NONE_NODE {
                        let n2 = &self.trie.nodes[n2_idx as usize];
                        if let Some(unknown) = n2.terminal {
                            best[3] = Path {
                                score: n2.score,
                                tokens: if unknown { UNKNOWN | 1 } else { 1 },
                            };
                        }
                        if n2.len > 0 && rlen > 2 {
                            self.trie.common_prefix_search_from(
                                n2_idx as usize,
                                &rest[2..],
                                |extra, unknown, score| {
                                    let slot = &mut best[3 + extra];
                                    if score > slot.score {
                                        *slot = Path {
                                            score,
                                            tokens: if unknown { UNKNOWN | 1 } else { 1 },
                                        };
                                    }
                                },
                            );
                        }
                    }
                }
            }
        } else {
            best[1] = Path {
                score: self.unk_score,
                tokens: UNKNOWN | 1,
            };
        }

        let ascii_single = &*self.trie.ascii_single;
        let ascii_pairs = &*self.trie.ascii_pair_nodes;
        let nodes = &self.trie.nodes;
        for pos in 0..rlen {
            let idx = 1 + pos;
            let previous = best[idx];
            let count = previous.tokens & !UNKNOWN;
            let next_unknown = UNKNOWN | (count + u64::from(previous.tokens & UNKNOWN == 0));
            let b0 = rest[pos] as usize;
            let (s1, u1) = ascii_single[b0];
            let sc1 = previous.score + s1;
            if sc1 > best[idx + 1].score {
                best[idx + 1] = Path {
                    score: sc1,
                    tokens: if u1 { next_unknown } else { count + 1 },
                };
            }
            if pos + 1 < rlen {
                let b1 = rest[pos + 1] as usize;
                let n2_idx = ascii_pairs[(b0 << 7) | b1];
                if n2_idx != NONE_NODE {
                    let n2 = &nodes[n2_idx as usize];
                    if let Some(unknown) = n2.terminal {
                        let sc2 = previous.score + n2.score;
                        if sc2 > best[idx + 2].score {
                            best[idx + 2] = Path {
                                score: sc2,
                                tokens: if unknown { next_unknown } else { count + 1 },
                            };
                        }
                    }
                    if n2.len > 0 && pos + 2 < rlen {
                        self.trie.common_prefix_search_from(
                            n2_idx as usize,
                            &rest[pos + 2..],
                            |extra, unknown, score| {
                                let slot = &mut best[idx + 2 + extra];
                                let sc = previous.score + score;
                                if sc > slot.score {
                                    *slot = Path {
                                        score: sc,
                                        tokens: if unknown { next_unknown } else { count + 1 },
                                    };
                                }
                            },
                        );
                    }
                }
            }
        }
        best[total].tokens & !UNKNOWN
    }

    #[inline(never)]
    fn viterbi_count_sp_raw_general(&self, rest: &[u8]) -> u64 {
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

    #[inline]
    fn viterbi_count_bytes_uncached(&self, bytes: &[u8]) -> u64 {
        let len = bytes.len();
        if bytes.is_ascii() {
            if len < 16 {
                return self.viterbi_bytes_ascii_n::<16>(bytes);
            }
            if len < 32 {
                return self.viterbi_bytes_ascii_n::<32>(bytes);
            }
            if len < 64 {
                return self.viterbi_bytes_ascii_n::<64>(bytes);
            }
            if len <= STACK_VITERBI_MAX {
                return self.viterbi_bytes_ascii_n::<{ STACK_VITERBI_MAX + 1 }>(bytes);
            }
        }
        self.viterbi_count_bytes_general(bytes)
    }

    #[inline(always)]
    fn viterbi_bytes_ascii_n<const N: usize>(&self, bytes: &[u8]) -> u64 {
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

        let n = bytes.len();
        debug_assert!(n < N);
        let mut best = [EMPTY; N];
        best[0].score = 0.0;

        let ascii_single = &*self.trie.ascii_single;
        let ascii_pairs = &*self.trie.ascii_pair_nodes;
        let nodes = &self.trie.nodes;
        for pos in 0..n {
            let previous = best[pos];
            let count = previous.tokens & !UNKNOWN;
            let next_unknown = UNKNOWN | (count + u64::from(previous.tokens & UNKNOWN == 0));
            let b0 = bytes[pos] as usize;
            let (s1, u1) = ascii_single[b0];
            let sc1 = previous.score + s1;
            if sc1 > best[pos + 1].score {
                best[pos + 1] = Path {
                    score: sc1,
                    tokens: if u1 { next_unknown } else { count + 1 },
                };
            }
            if pos + 1 < n {
                let b1 = bytes[pos + 1] as usize;
                let n2_idx = ascii_pairs[(b0 << 7) | b1];
                if n2_idx != NONE_NODE {
                    let n2 = &nodes[n2_idx as usize];
                    if let Some(unknown) = n2.terminal {
                        let sc2 = previous.score + n2.score;
                        if sc2 > best[pos + 2].score {
                            best[pos + 2] = Path {
                                score: sc2,
                                tokens: if unknown { next_unknown } else { count + 1 },
                            };
                        }
                    }
                    if n2.len > 0 && pos + 2 < n {
                        self.trie.common_prefix_search_from(
                            n2_idx as usize,
                            &bytes[pos + 2..],
                            |extra, unknown, score| {
                                let slot = &mut best[pos + 2 + extra];
                                let sc = previous.score + score;
                                if sc > slot.score {
                                    *slot = Path {
                                        score: sc,
                                        tokens: if unknown { next_unknown } else { count + 1 },
                                    };
                                }
                            },
                        );
                    }
                }
            }
        }
        best[n].tokens & !UNKNOWN
    }

    #[inline(never)]
    fn viterbi_count_bytes_general(&self, bytes: &[u8]) -> u64 {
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
        let ascii_single = &*self.trie.ascii_single;
        let ascii_pairs = &*self.trie.ascii_pair_nodes;
        let nodes = &self.trie.nodes;

        // O(1) 2-byte ASCII fast path: sole split is `[b0] + [b1]`.
        if b.len() == 2 && (b[0] | b[1]) < 128 {
            let n2_idx = ascii_pairs[((b[0] as usize) << 7) | (b[1] as usize)];
            if n2_idx != NONE_NODE {
                let n2 = &nodes[n2_idx as usize];
                if n2.terminal.is_some() {
                    return ascii_single[b[0] as usize].0 + ascii_single[b[1] as usize].0
                        <= n2.score;
                }
            }
        }
        // O(1) 4-byte `▁ + ASCII` fast path: sole split is `▁ + [b3]`.
        if b.len() == 4
            && &b[..3] == SP_BYTES
            && b[3] < 128
            && let Some(sp_node) = self.trie.sp_root
        {
            let (target, _, is_term) = self.trie.sp_ascii_single[b[3] as usize];
            if is_term {
                let sp = &nodes[sp_node];
                let sp_score = if sp.terminal.is_some() {
                    sp.score
                } else {
                    self.unk_score
                };
                return sp_score + ascii_single[b[3] as usize].0 <= target;
            }
        }

        let mut best = [f64::NEG_INFINITY; VERIFIED_SINGLE_MAX_BYTES + 1];
        let (rest, base, total) = if b.len() > 3
            && &b[..3] == SP_BYTES
            && let Some(sp_node) = self.trie.sp_root
        {
            let rest = &b[3..];
            let sp = &nodes[sp_node];
            best[1] = if sp.terminal.is_some() {
                sp.score
            } else {
                self.unk_score
            };
            if rest[0] < 128 {
                let b0 = rest[0] as usize;
                let (s1, _, is_term) = self.trie.sp_ascii_single[b0];
                if is_term {
                    best[2] = s1;
                }
                if rest.len() > 1 {
                    if rest[1] < 128 {
                        let n2_idx = self.trie.sp_ascii_pair_nodes[(b0 << 7) | rest[1] as usize];
                        if n2_idx != NONE_NODE {
                            let n2 = &nodes[n2_idx as usize];
                            if n2.terminal.is_some() {
                                best[3] = n2.score;
                            }
                            if n2.len > 0 && rest.len() > 2 {
                                self.trie.common_prefix_search_from(
                                    n2_idx as usize,
                                    &rest[2..],
                                    |extra, _unknown, score| {
                                        let slot = &mut best[3 + extra];
                                        if score > *slot {
                                            *slot = score;
                                        }
                                    },
                                );
                            }
                        }
                    } else {
                        self.trie.common_prefix_search_from(
                            sp_node,
                            rest,
                            |len, _unknown, score| {
                                let slot = &mut best[1 + len];
                                if score > *slot {
                                    *slot = score;
                                }
                            },
                        );
                    }
                }
            } else {
                self.trie
                    .common_prefix_search_from(sp_node, rest, |len, _unknown, score| {
                        let slot = &mut best[1 + len];
                        if score > *slot {
                            *slot = score;
                        }
                    });
            }
            (rest, 1usize, 1 + rest.len())
        } else {
            if b[0] < 128 && b[1] < 128 {
                let b0 = b[0] as usize;
                best[1] = ascii_single[b0].0;
                let n2_idx = ascii_pairs[(b0 << 7) | b[1] as usize];
                if n2_idx != NONE_NODE {
                    let n2 = &nodes[n2_idx as usize];
                    if n2.terminal.is_some() {
                        best[2] = n2.score;
                    }
                    if n2.len > 0 && b.len() > 2 {
                        self.trie.common_prefix_search_from(
                            n2_idx as usize,
                            &b[2..],
                            |extra, _unknown, score| {
                                let slot = &mut best[2 + extra];
                                if score > *slot {
                                    *slot = score;
                                }
                            },
                        );
                    }
                }
            } else {
                self.trie.common_prefix_search(b, |len, _unknown, score| {
                    let slot = &mut best[len];
                    if score > *slot {
                        *slot = score;
                    }
                });
            }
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
                if first < 128 {
                    let b0 = first as usize;
                    let c1 = prev + ascii_single[b0].0;
                    if c1 > target {
                        let dest = idx + 1;
                        if dest == total {
                            return false;
                        }
                        if c1 > best[dest] {
                            best[dest] = c1;
                        }
                    }
                    if pos + 1 < rest.len() {
                        let b1 = rest[pos + 1];
                        if b1 < 128 {
                            let n2_idx = ascii_pairs[(b0 << 7) | b1 as usize];
                            if n2_idx != NONE_NODE {
                                let n2 = &nodes[n2_idx as usize];
                                if n2.terminal.is_some() {
                                    let c2 = prev + n2.score;
                                    if c2 > target {
                                        let dest = idx + 2;
                                        if dest == total {
                                            return false;
                                        }
                                        if c2 > best[dest] {
                                            best[dest] = c2;
                                        }
                                    }
                                }
                                if n2.len > 0 && pos + 2 < rest.len() {
                                    let mut beaten = false;
                                    self.trie.common_prefix_search_from(
                                        n2_idx as usize,
                                        &rest[pos + 2..],
                                        |extra, _unknown, score| {
                                            let cand = prev + score;
                                            if cand > target {
                                                let dest = idx + 2 + extra;
                                                if dest == total {
                                                    beaten = true;
                                                } else if cand > best[dest] {
                                                    best[dest] = cand;
                                                }
                                            }
                                        },
                                    );
                                    if beaten {
                                        return false;
                                    }
                                }
                            }
                        } else {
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
                    }
                } else {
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
            }
            pos += width;
        }
        true
    }
}

fn classify_ascii_fast_norm(norm_steps: &[NormStep], pre_tok: &UnigramPreTok) -> AsciiFastNorm {
    match *pre_tok {
        UnigramPreTok::WhitespaceThenMetaspace {
            replacement: '▁',
            prepend,
            split: true,
        } => {
            let ok = match norm_steps {
                [] | [NormStep::Nfc] => true,
                [NormStep::Precompiled(map)] => map.is_ascii_ws_to_space(),
                _ => false,
            };
            if ok {
                AsciiFastNorm::WhitespaceNoOp { prepend }
            } else {
                AsciiFastNorm::None
            }
        }
        UnigramPreTok::Metaspace {
            replacement: '▁',
            prepend,
            split: true,
        } => match norm_steps {
            [
                NormStep::Precompiled(map),
                NormStep::ReplaceRegex { regex, to },
            ] if map.is_ascii_ws_to_space()
                && regex.as_str() == " {2,}"
                && matches!(to.as_str(), " " | "▁") =>
            {
                AsciiFastNorm::CollapseMetaspace {
                    prepend,
                    strip_right: false,
                }
            }
            [
                NormStep::Precompiled(map),
                NormStep::Strip {
                    left: false,
                    right: true,
                },
                NormStep::ReplaceRegex { regex, to },
            ] if map.is_ascii_ws_to_space()
                && regex.as_str() == " {2,}"
                && matches!(to.as_str(), " " | "▁") =>
            {
                AsciiFastNorm::CollapseMetaspace {
                    prepend,
                    strip_right: true,
                }
            }
            [
                NormStep::ReplaceRegex { regex, to },
                NormStep::Nfc,
                NormStep::Strip {
                    left: false,
                    right: true,
                },
            ] if regex.as_str() == r"\s{2,}|[\n\r\t]" && to == " " => {
                AsciiFastNorm::CollapseMetaspace {
                    prepend,
                    strip_right: true,
                }
            }
            [NormStep::ReplaceRegex { regex, to }]
                if regex.as_str() == r"\s{2,}|[\n\r\t]" && to == " " =>
            {
                AsciiFastNorm::CollapseMetaspace {
                    prepend,
                    strip_right: false,
                }
            }
            _ => AsciiFastNorm::None,
        },
        _ => AsciiFastNorm::None,
    }
}

/// True iff every byte is printable ASCII (`0x20..=0x7E`) or `\t`/`\n`/`\r`, checked 8 bytes at a time.
#[inline]
fn is_plain_ascii_ws(bytes: &[u8]) -> bool {
    let (chunks, tail) = bytes.as_chunks::<8>();
    for &c in chunks {
        let w = u64::from_ne_bytes(c);
        if (w & 0x8080_8080_8080_8080) != 0 {
            return false;
        }
        let low_or_del = (w.wrapping_sub(0x2020_2020_2020_2020)
            | w.wrapping_add(0x0101_0101_0101_0101))
            & 0x8080_8080_8080_8080;
        if low_or_del != 0
            && c.iter()
                .any(|&b| !matches!(b, b'\t' | b'\n' | b'\r' | 0x20..=0x7e))
        {
            return false;
        }
    }
    tail.iter()
        .all(|&b| matches!(b, b'\t' | b'\n' | b'\r' | 0x20..=0x7e))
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
        let (trie, _) = ByteTrie::build(&vocab, 0, -10.0).unwrap();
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
                                None,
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

    #[test]
    fn ascii_fast_norm_viterbi_tables_and_leading_byte_lookup_match_general() {
        for b in 0u8..=255 {
            let expected = matches!(b, b'\t' | b'\n' | b'\r' | 0x20..=0x7e);
            for pos in 0..16 {
                let mut buf = [b'a'; 19];
                buf[pos] = b;
                assert_eq!(
                    is_plain_ascii_ws(&buf),
                    expected,
                    "byte 0x{b:02x} at pos {pos}"
                );
            }
        }

        let vocab = serde_json::json!([
            ["<unk>", 0.0],
            ["▁", -1.2],
            ["a", -2.5],
            ["b", -2.5],
            ["ab", -1.8],
            ["▁a", -1.4],
            ["▁ab", -1.1],
            ["▁hello", -0.8],
            ["▁world", -0.9],
            ["▁abcdefghij", -0.7],
            ["cde", -1.5],
            ["fgh", -1.6],
            ["▁fn", -1.0],
        ]);
        // Exercise CollapseMetaspace (strip_right = false & true) and ASCII Viterbi vs general.
        for (strip_right, prepend) in [
            (false, "always"),
            (true, "always"),
            (false, "first"),
            (true, "never"),
        ] {
            let mut normalizers = vec![serde_json::json!({
                "type": "Replace",
                "pattern": {"Regex": r"\s{2,}|[\n\r\t]"},
                "content": " "
            })];
            if strip_right {
                normalizers.push(serde_json::json!({"type": "NFC"}));
                normalizers.push(serde_json::json!({
                    "type": "Strip",
                    "strip_left": false,
                    "strip_right": true
                }));
            }
            let spec = serde_json::json!({
                "normalizer": {"type": "Sequence", "normalizers": normalizers},
                "pre_tokenizer": {"type": "Metaspace", "replacement": "▁", "prepend_scheme": prepend, "split": true},
                "model": {"type": "Unigram", "unk_id": 0, "vocab": vocab}
            });
            let u = HfUnigram::try_load(&serde_json::to_vec(&spec).unwrap())
                .unwrap()
                .unwrap();
            assert!(matches!(
                u.ascii_fast_norm,
                AsciiFastNorm::CollapseMetaspace { strip_right: sr, .. } if sr == strip_right
            ));

            // Verify PieceSet::contains_with_leading_byte on 0..=16 byte suffixes.
            if let Some(vs) = &u.verified_single {
                for probe in [
                    "",
                    "a",
                    "ab",
                    "hello",
                    "world",
                    "abcdefghij",
                    "fn",
                    "missing",
                    "longmissingword",
                ] {
                    let mut full = Vec::with_capacity(1 + probe.len());
                    full.push(b' ');
                    full.extend_from_slice(probe.as_bytes());
                    assert_eq!(
                        vs.contains_with_leading_byte(b' ', probe.as_bytes()),
                        vs.contains(&full),
                        "leading_byte mismatch on {probe:?}"
                    );
                }
            }

            // Verify ASCII Viterbi fast paths match general Viterbi across lengths 1..=70.
            let samples = [
                "a",
                "ab",
                "z",
                "zz",
                "abcdefghij",
                "hello_world_xyz_1234567890",
                &"abcdezfgh".repeat(7),
            ];
            for s in samples {
                assert_eq!(
                    u.viterbi_count_sp_raw(s.as_bytes()),
                    u.viterbi_count_sp_raw_general(s.as_bytes()),
                    "sp_raw mismatch on {s:?}"
                );
                assert_eq!(
                    u.viterbi_count_bytes_uncached(s.as_bytes()),
                    u.viterbi_count_bytes_general(s.as_bytes()),
                    "bytes mismatch on {s:?}"
                );
            }

            let texts = [
                " ",
                "   \t\r\n  ",
                "hello",
                " hello",
                "   hello",
                "hello   ",
                "  hello   world\t\nfn  abcdefghij  ",
                "a\tb\nc\r\nd   e",
                &"hello   world\n    fn ab cde fgh zzz  ".repeat(200),
            ];
            for orig_start in [0usize, 5] {
                for &text in &texts {
                    let fast = u.count_ascii_fast_norm(text.as_bytes(), orig_start, None);
                    let (norm, stripped) = apply_norm_steps_tracked(&u.norm_steps, text);
                    let reference = if norm.is_empty() {
                        0
                    } else {
                        u.count_pretokenized(&norm, orig_start.max(usize::from(stripped)))
                    };
                    assert_eq!(
                        fast, reference,
                        "strip_right={strip_right} prepend={prepend} orig_start={orig_start} text={text:?}"
                    );
                }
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
