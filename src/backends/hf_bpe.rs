//! Native high-throughput ByteLevel-BPE counter for Hugging Face `tokenizer.json`.
//!
//! Compiles qualifying ByteLevel-BPE tokenizers (single- or multi-stage `Split`/`Digits`/
//! `ByteLevel` pre-tokenizers, identity, NFC, NFKC, OpenEmbed or Nemotron normalization, and full
//! `added_tokens` matching including `lstrip`/`rstrip`/`single_word`/`normalized`) directly
//! into a flat pair-ID merge table with verified zero-backtracking ASCII scanning.
//! Raw counts target the default Hugging Face tokenizer, including Oniguruma
//! line anchors for OpenEmbed. The optional Rust reference uses fancy-regex.
use crate::Error;
use crate::backends::bpe::{
    AsciiFastPath, CoreBPE, DigitMode, GPT2_BYTELEVEL_PAT_STR, GapPattern, HOT_SHORT_SIZE,
    MAX_REGEX_BACKTRACK_ERRORS, MERGE_CACHE_THRESHOLD, MergeCache, SpanCache,
    compile_bounded_fancy_regex, deepseek_digits_ascii_next, exaone45_ascii_next_safe,
    gpt2_bytelevel_ascii_next_safe, hot_short_index, is_uni_number,
    leading_contraction_ascii_next_safe, motif3_ascii_next_safe, o200k_ascii_next_safe,
    pack_short_1_to_7, random_hash_seed, scan_right_group3_cached, scan_utf8_fast_path,
    split_case_ascii_next_safe,
};
use aho_corasick::{AhoCorasick, Anchored, Input, MatchKind, StartKind};
use fancy_regex::Regex;
use rustc_hash::FxHashMap;
use serde::Deserialize;
use std::{borrow::Cow, collections::BinaryHeap, sync::OnceLock};
use unicode_normalization_alignments::{IsNormalized, UnicodeNormalization, is_nfc_quick, is_nfkc};

const SMALL_PIECE_MAX_BYTES: usize = 64;
const MEDIUM_PIECE_MAX_BYTES: usize = 254;
const ASCII_PAIR_KEYS: usize = 128 * 128;
const VERIFIED_SINGLE_MAX_BYTES: usize = 32;
const ERNIE_DIGITS_510_PAT: &str = r"\p{Nd}{1,510}(?=(?>\p{Nd}{510})*(?:\P{Nd}|$))|\G\p{Nd}{510}";
const ERNIE_DIGITS_PREFIX_PAT: &str = r"\A\p{Nd}{1,2}(?=\p{Nd}{3}+\z)";
const ERNIE_DIGITS_3_PAT: &str = r"\A\p{Nd}{3}|\G\p{Nd}{3}";
const COHERE_DIGITS_PAT: &str = r"\d{1,3}(?=(?:\d{3})*\b)";
const DIGITS_SINGLE_PAT: &str = r"\p{N}";
const DIGITS_UP_TO_3_PAT: &str = r"\p{N}{1,3}";
const CJK_KANA_RUN_PAT: &str = "[\u{4e00}-\u{9fa5}\u{3040}-\u{309f}\u{30a0}-\u{30ff}]+";

/// One resolved BPE merge rule: `(left_id, right_id, rank, merged_id)`.
pub(crate) type MergeEntry = (u32, u32, u32, u32);

/// Open-addressed pair-ID merge table mapping `(left_id, right_id)` -> `(rank, merged_id)`.
const MAX_MERGE_BITSET_IDS: usize = 1 << 20;

pub(crate) struct MergeTable {
    slots: Vec<MergeSlot>,
    mask: usize,
    seed: u64,
    has_duplicate_pairs: bool,
    /// L1/L2-resident 2-bit merge participation mask per vocab ID (`bit 0` = appears as `left`,
    /// `bit 1` = appears as `right`). Short-circuits ~55-75% of terminal-token `get()` misses
    /// before touching the 4-16 MiB `slots` table. Disabled if any ID >= `MAX_MERGE_BITSET_IDS`.
    can_merge: Vec<u64>,
    can_merge_enabled: bool,
}

/// Result of exact bottom-up BPE merge-tree verification for dense, unique vocab IDs.
pub(crate) struct VerifiedMergeTree {
    flags: Vec<u8>,
    verified_count: usize,
}

impl VerifiedMergeTree {
    const FLAG_VERIFIED: u8 = 1 << 0;
    const FLAG_MERGE_OUTPUT: u8 = 1 << 1;

    #[inline(always)]
    pub(crate) fn is_verified(&self, id: u32) -> bool {
        (self.flags[id as usize] & Self::FLAG_VERIFIED) != 0
    }

    #[inline(always)]
    pub(crate) fn has_merge_output(&self, id: u32) -> bool {
        (self.flags[id as usize] & Self::FLAG_MERGE_OUTPUT) != 0
    }

    #[inline(always)]
    pub(crate) fn verified_count(&self) -> usize {
        self.verified_count
    }
}

#[derive(Clone, Copy)]
struct MergeOrigin {
    left: u32,
    right: u32,
    rank: u32,
}

#[derive(Clone, Copy)]
struct MergeSlot {
    key: u64,
    /// `0` denotes an empty slot (enabling all-zero `calloc` allocation); occupied slots store `rank + 1`.
    rank_plus_1: u32,
    merged_id: u32,
}

impl MergeSlot {
    const EMPTY: Self = Self {
        key: 0,
        rank_plus_1: 0,
        merged_id: 0,
    };
}

impl MergeTable {
    pub(crate) fn with_capacity(count: usize) -> Result<Self, Error> {
        let cap = count
            .checked_mul(8)
            .map(|n| n / 5)
            .and_then(|n| n.max(16).checked_next_power_of_two())
            .ok_or_else(|| Error::Artifact("BPE merges exceed table capacity".into()))?;
        Ok(Self {
            slots: vec![MergeSlot::EMPTY; cap],
            mask: cap - 1,
            seed: random_hash_seed(),
            has_duplicate_pairs: false,
            can_merge: Vec::new(),
            can_merge_enabled: true,
        })
    }

    #[inline(always)]
    fn record_can_merge(&mut self, left: u32, right: u32) {
        if !self.can_merge_enabled {
            return;
        }
        let max_id = left.max(right) as usize;
        if max_id >= MAX_MERGE_BITSET_IDS {
            self.can_merge.clear();
            self.can_merge_enabled = false;
            return;
        }
        let need = (max_id >> 5) + 1;
        if need > self.can_merge.len() {
            let new_len = need.next_power_of_two().min(MAX_MERGE_BITSET_IDS >> 5);
            self.can_merge.resize(new_len, 0);
        }
        self.can_merge[(left >> 5) as usize] |= 1u64 << ((left & 31) * 2);
        self.can_merge[(right >> 5) as usize] |= 1u64 << ((right & 31) * 2 + 1);
    }

    #[inline(always)]
    pub(crate) fn insert_first(&mut self, left: u32, right: u32, rank: u32, merged_id: u32) {
        self.record_can_merge(left, right);
        self.insert_first_key(pair_key(left, right), rank + 1, merged_id);
    }

    #[inline(always)]
    fn insert_first_key(&mut self, key: u64, rank_plus_1: u32, merged_id: u32) {
        let mut idx = hash_pair(key, self.seed) & self.mask;
        loop {
            let slot = self.slots[idx];
            if slot.rank_plus_1 == 0 {
                self.slots[idx] = MergeSlot {
                    key,
                    rank_plus_1,
                    merged_id,
                };
                return;
            }
            if slot.key == key {
                self.has_duplicate_pairs = true;
                return;
            }
            idx = (idx + 1) & self.mask;
        }
    }

    pub(crate) fn build_iter(
        count: usize,
        entries: impl IntoIterator<Item = (u32, u32, u32, u32)>,
    ) -> Result<Self, Error> {
        // 62.5% max load factor keeps average linear-probe length <= 1.6 (single cache line)
        // while avoiding 2x RAM cliffs on 262k-327k and 524k-655k merge vocabularies (Llama 3, Ergo).
        let mut table = Self::with_capacity(count)?;
        for (left, right, rank, merged_id) in entries {
            table.insert_first(left, right, rank, merged_id);
        }
        Ok(table)
    }

    /// Build a `MergeTable` from rank-ordered `(entries, base_rank)` chunks, partitioning across
    /// 16 disjoint slot buckets in parallel on large vocabularies while preserving exact first-rank
    /// semantics and leaving [`Self::get`] completely unchanged.
    pub(crate) fn build_from_chunks(
        count: usize,
        chunks: &[(&[MergeEntry], u32)],
    ) -> Result<Self, Error> {
        #[cfg(feature = "parallel")]
        if count >= 32_768 && chunks.len() >= 2 && rayon::current_num_threads() > 1 {
            use rayon::prelude::*;
            const BUCKETS: usize = 16;
            const BUCKET_BITS: u32 = 4;
            let mut table = Self::with_capacity(count)?;
            let cap = table.slots.len();
            let mask = table.mask;
            let seed = table.seed;
            let shift = cap.ilog2() - BUCKET_BITS;
            let bucket_cap = cap >> BUCKET_BITS;

            type BucketItem = (u64, u32, u32, usize);
            type OverflowItem = (u64, u32, u32);
            let per_chunk: Vec<(u32, [Vec<BucketItem>; BUCKETS])> = chunks
                .par_iter()
                .map(|&(entries, base)| {
                    let est = (entries.len() / BUCKETS).max(16);
                    let mut buckets: [Vec<BucketItem>; BUCKETS] =
                        std::array::from_fn(|_| Vec::with_capacity(est));
                    let mut max_id = 0u32;
                    for &(left, right, rel, mid) in entries {
                        max_id = max_id.max(left).max(right);
                        let key = pair_key(left, right);
                        let h = hash_pair(key, seed) & mask;
                        let b = h >> shift;
                        buckets[b].push((key, base + rel + 1, mid, h - (b << shift)));
                    }
                    (max_id, buckets)
                })
                .collect();

            let bucket_results: Vec<(bool, Vec<OverflowItem>)> = table
                .slots
                .par_chunks_mut(bucket_cap)
                .enumerate()
                .map(|(b, slice)| {
                    let mut dup = false;
                    let mut overflow = Vec::new();
                    for (_, chunk_buckets) in &per_chunk {
                        for &(key, rank_plus_1, merged_id, mut idx) in &chunk_buckets[b] {
                            loop {
                                if idx == bucket_cap {
                                    overflow.push((key, rank_plus_1, merged_id));
                                    break;
                                }
                                let slot = slice[idx];
                                if slot.rank_plus_1 == 0 {
                                    slice[idx] = MergeSlot {
                                        key,
                                        rank_plus_1,
                                        merged_id,
                                    };
                                    break;
                                }
                                if slot.key == key {
                                    dup = true;
                                    break;
                                }
                                idx += 1;
                            }
                        }
                    }
                    (dup, overflow)
                })
                .collect();

            let mut all_overflow = Vec::new();
            for (dup, ov) in bucket_results {
                table.has_duplicate_pairs |= dup;
                all_overflow.extend(ov);
            }
            all_overflow.sort_unstable_by_key(|&(_, r, _)| r);
            for (key, rank_plus_1, merged_id) in all_overflow {
                table.insert_first_key(key, rank_plus_1, merged_id);
            }
            let global_max_id = per_chunk.iter().map(|&(m, _)| m).max().unwrap_or(0) as usize;
            if global_max_id < MAX_MERGE_BITSET_IDS {
                let mut bits = vec![0u64; (global_max_id >> 5) + 1];
                for &(entries, _) in chunks {
                    for &(left, right, _, _) in entries {
                        bits[(left >> 5) as usize] |= 1u64 << ((left & 31) * 2);
                        bits[(right >> 5) as usize] |= 1u64 << ((right & 31) * 2 + 1);
                    }
                }
                table.can_merge = bits;
            } else {
                table.can_merge_enabled = false;
            }
            return Ok(table);
        }
        Self::build_iter(
            count,
            chunks.iter().flat_map(|&(entries, base)| {
                entries
                    .iter()
                    .map(move |&(l, r, rel, m)| (l, r, base + rel, m))
            }),
        )
    }

    /// Exact bottom-up BPE merge-tree verification across dense, unique vocab IDs.
    ///
    /// Supports both single-origin merge trees (verified level-by-level in parallel) and
    /// multi-origin SentencePiece-exported merge graphs (Gemma 4, Ergo, Nemotron-3.5, Sarvam —
    /// verified chronologically in a single pass with ~99–99.99% coverage).
    ///
    /// A merge `r: (L, R) -> T` with already-verified children `L, R` reduces `atoms(L) ++ atoms(R)`
    /// to `[T]` iff walking `right_spine(L)` and `left_spine(R)` from leaves to roots in chronological
    /// death-rank order finds no active seam pair `(u, v)` whose merge rank beats `L`'s merge (`< dl`)
    /// or beats/ties `R`'s merge (`<= dr`, preserving exact left-to-right tie-breaking).
    /// Returns `None` if vocab IDs are sparse, duplicated, or merge chunks are out of order.
    pub(crate) fn verify_merge_tree(
        &self,
        vocab_len: usize,
        vocab_ids: impl Iterator<Item = u32>,
        atomic_ids: impl IntoIterator<Item = u32>,
        chunks: &[(&[MergeEntry], u32)],
    ) -> Option<VerifiedMergeTree> {
        const MAX_TREE_HEIGHT: u8 = 24;
        const UNSET_HEIGHT: u8 = u8::MAX;
        const FLAG_SEEN: u8 = 1 << 2;
        const FLAG_ATOMIC: u8 = 1 << 3;

        let max_cap = vocab_len.saturating_mul(2).max(4096);
        let mut flags = vec![0u8; max_cap];
        let mut max_id = 0usize;
        let mut any_id = false;
        for id in vocab_ids {
            let u = id as usize;
            if u >= max_cap {
                return None;
            }
            let slot = &mut flags[u];
            if (*slot & FLAG_SEEN) != 0 {
                return None;
            }
            *slot = FLAG_SEEN;
            if u > max_id {
                max_id = u;
            }
            any_id = true;
        }
        if !any_id {
            return None;
        }
        let n = max_id + 1;
        flags.truncate(n);

        let mut height = vec![UNSET_HEIGHT; n];
        let mut verified_count = 0usize;
        for id in atomic_ids {
            let u = id as usize;
            if u < n && (flags[u] & FLAG_SEEN) != 0 && (flags[u] & FLAG_ATOMIC) == 0 {
                flags[u] |= FLAG_ATOMIC | VerifiedMergeTree::FLAG_VERIFIED;
                height[u] = 0;
                verified_count += 1;
            }
        }

        let check_pair =
            |l: u32, r: u32, rank: u32, id: u32, flags: &[u8], origins: &[MergeOrigin]| -> bool {
                let fl = flags[l as usize];
                let fr = flags[r as usize];
                if (fl & VerifiedMergeTree::FLAG_VERIFIED) == 0
                    || (fr & VerifiedMergeTree::FLAG_VERIFIED) == 0
                {
                    return false;
                }
                if self.has_duplicate_pairs && self.get(l, r) != Some((rank, id)) {
                    return false;
                }
                if ((fl & fr) & FLAG_ATOMIC) != 0 {
                    return true;
                }
                let mut rs = [0u32; MAX_TREE_HEIGHT as usize + 1];
                let mut rs_death = [0u32; MAX_TREE_HEIGHT as usize + 1];
                let mut rs_len = 0usize;
                let mut cur = l;
                let mut death = rank;
                loop {
                    rs[rs_len] = cur;
                    rs_death[rs_len] = death;
                    rs_len += 1;
                    if (flags[cur as usize] & FLAG_ATOMIC) != 0 {
                        break;
                    }
                    let co = origins[cur as usize];
                    if co.rank >= death {
                        return false;
                    }
                    death = co.rank;
                    cur = co.right;
                }
                let mut ls = [0u32; MAX_TREE_HEIGHT as usize + 1];
                let mut ls_death = [0u32; MAX_TREE_HEIGHT as usize + 1];
                let mut ls_len = 0usize;
                let mut cur = r;
                let mut death = rank;
                loop {
                    ls[ls_len] = cur;
                    ls_death[ls_len] = death;
                    ls_len += 1;
                    if (flags[cur as usize] & FLAG_ATOMIC) != 0 {
                        break;
                    }
                    let co = origins[cur as usize];
                    if co.rank >= death {
                        return false;
                    }
                    death = co.rank;
                    cur = co.left;
                }
                // Chronological two-pointer sweep along the seam from atomic leaves up to `(l, r)`.
                // Left-to-right tie-breaking: `L`'s merge (`dl`) sits left of the seam so it wins ties
                // (`cross_rank < dl`), while the seam sits left of `R`'s merge (`dr`) so it wins ties
                // against `R` (`cross_rank <= dr`).
                let mut i = rs_len - 1;
                let mut j = ls_len - 1;
                while i > 0 || j > 0 {
                    let dl = rs_death[i];
                    let dr = ls_death[j];
                    if let Some((cross_rank, _)) = self.get(rs[i], ls[j])
                        && cross_rank < dl
                        && cross_rank <= dr
                    {
                        return false;
                    }
                    if dl <= dr {
                        i -= 1;
                    } else {
                        j -= 1;
                    }
                }
                true
            };

        let atomic_verified = verified_count;
        let mut origins = vec![
            MergeOrigin {
                left: u32::MAX,
                right: u32::MAX,
                rank: u32::MAX,
            };
            n
        ];
        let total_merges: usize = chunks.iter().map(|&(e, _)| e.len()).sum();
        let multi_origin_limit = vocab_len / 8;
        let mut use_chronological = total_merges > vocab_len + vocab_len / 4;

        if !use_chronological {
            let mut levels: [Vec<u32>; MAX_TREE_HEIGHT as usize + 1] =
                std::array::from_fn(|_| Vec::new());
            let mut multi_origin_count = 0usize;
            let mut prev_rank: Option<u32> = None;
            'single: for &(entries, base) in chunks {
                for &(left, right, rel, merged_id) in entries {
                    let rank = base + rel;
                    if prev_rank.is_some_and(|p| rank <= p) {
                        return None;
                    }
                    prev_rank = Some(rank);
                    let m = merged_id as usize;
                    let l = left as usize;
                    let r = right as usize;
                    if m >= n || l >= n || r >= n {
                        continue;
                    }
                    if (flags[m] & VerifiedMergeTree::FLAG_MERGE_OUTPUT) != 0 {
                        multi_origin_count += 1;
                        if multi_origin_count > multi_origin_limit {
                            use_chronological = true;
                            break 'single;
                        }
                    }
                    flags[m] |= VerifiedMergeTree::FLAG_MERGE_OUTPUT;
                    if (flags[m] & FLAG_ATOMIC) != 0
                        || origins[m].rank != u32::MAX
                        || left == merged_id
                        || right == merged_id
                    {
                        continue;
                    }
                    let hl = height[l];
                    let hr = height[r];
                    if hl < MAX_TREE_HEIGHT && hr < MAX_TREE_HEIGHT {
                        let h = 1 + hl.max(hr);
                        origins[m] = MergeOrigin { left, right, rank };
                        height[m] = h;
                        if h == 1 && !self.has_duplicate_pairs {
                            // Both children are atomic leaves (`hl == 0 && hr == 0`) with no
                            // duplicate pair ranks: `check_pair` is trivially true.
                            flags[m] |= VerifiedMergeTree::FLAG_VERIFIED;
                            verified_count += 1;
                        } else {
                            levels[h as usize].push(merged_id);
                        }
                    }
                }
            }

            if !use_chronological {
                for level in &levels[1..] {
                    if level.is_empty() {
                        continue;
                    }
                    #[cfg(feature = "parallel")]
                    if level.len() >= 1024 && rayon::current_num_threads() > 1 {
                        use rayon::prelude::*;
                        let passed: Vec<u32> = level
                            .par_iter()
                            .copied()
                            .filter(|&id| {
                                let o = origins[id as usize];
                                check_pair(o.left, o.right, o.rank, id, &flags, &origins)
                            })
                            .collect();
                        verified_count += passed.len();
                        for id in passed {
                            flags[id as usize] |= VerifiedMergeTree::FLAG_VERIFIED;
                        }
                        continue;
                    }
                    for &id in level {
                        let o = origins[id as usize];
                        if check_pair(o.left, o.right, o.rank, id, &flags, &origins) {
                            flags[id as usize] |= VerifiedMergeTree::FLAG_VERIFIED;
                            verified_count += 1;
                        }
                    }
                }
                return Some(VerifiedMergeTree {
                    flags,
                    verified_count,
                });
            }
            // Reset partial single-origin state before chronological multi-origin sweep.
            verified_count = atomic_verified;
            for i in 0..n {
                flags[i] &= FLAG_SEEN | FLAG_ATOMIC;
                if (flags[i] & FLAG_ATOMIC) != 0 {
                    flags[i] |= VerifiedMergeTree::FLAG_VERIFIED;
                    height[i] = 0;
                } else {
                    height[i] = UNSET_HEIGHT;
                }
                origins[i].rank = u32::MAX;
            }
        }

        // Chronological multi-origin verification.
        // Because BPE is deterministic on each unique vocab string and `check_pair` is sound,
        // a token's unique valid final merge can be resolved in parallel wavefronts once both of
        // its children are verified (preserving exact rank order via ordered chunk flattening).
        #[cfg(feature = "parallel")]
        if total_merges >= 16_384 && rayon::current_num_threads() > 1 {
            use rayon::prelude::*;
            let mut pending: Vec<MergeEntry> = Vec::with_capacity(total_merges);
            let mut prev_rank: Option<u32> = None;
            for &(entries, base) in chunks {
                for &(left, right, rel, merged_id) in entries {
                    let rank = base + rel;
                    if prev_rank.is_some_and(|p| rank <= p) {
                        return None;
                    }
                    prev_rank = Some(rank);
                    let m = merged_id as usize;
                    let l = left as usize;
                    let r = right as usize;
                    if m >= n || l >= n || r >= n {
                        continue;
                    }
                    flags[m] |= VerifiedMergeTree::FLAG_MERGE_OUTPUT;
                    if (flags[m] & VerifiedMergeTree::FLAG_VERIFIED) != 0
                        || left == merged_id
                        || right == merged_id
                    {
                        continue;
                    }
                    if ((flags[l] & flags[r]) & FLAG_ATOMIC) != 0 {
                        if !self.has_duplicate_pairs
                            || self.get(left, right) == Some((rank, merged_id))
                        {
                            origins[m] = MergeOrigin { left, right, rank };
                            height[m] = 1;
                            flags[m] |= VerifiedMergeTree::FLAG_VERIFIED;
                            verified_count += 1;
                        }
                    } else {
                        pending.push((left, right, rank, merged_id));
                    }
                }
            }
            let mut next_pending: Vec<MergeEntry> = Vec::new();
            let mut passed: Vec<MergeEntry> = Vec::new();
            while !pending.is_empty() {
                let any_passed = if pending.len() >= 16_384 {
                    let flags_ref = &flags;
                    let height_ref = &height;
                    let origins_ref = &origins;
                    let chunks_out: Vec<(Vec<MergeEntry>, Vec<MergeEntry>)> = pending
                        .par_chunks(8_192)
                        .map(|chunk| {
                            let mut local_passed = Vec::new();
                            let mut local_next = Vec::with_capacity(chunk.len() / 2);
                            for &(left, right, rank, merged_id) in chunk {
                                let m = merged_id as usize;
                                if (flags_ref[m] & VerifiedMergeTree::FLAG_VERIFIED) != 0 {
                                    continue;
                                }
                                let l = left as usize;
                                let r = right as usize;
                                if (flags_ref[l] & flags_ref[r] & VerifiedMergeTree::FLAG_VERIFIED)
                                    != 0
                                {
                                    if height_ref[l] < MAX_TREE_HEIGHT
                                        && height_ref[r] < MAX_TREE_HEIGHT
                                        && check_pair(
                                            left,
                                            right,
                                            rank,
                                            merged_id,
                                            flags_ref,
                                            origins_ref,
                                        )
                                    {
                                        local_passed.push((left, right, rank, merged_id));
                                    }
                                } else {
                                    local_next.push((left, right, rank, merged_id));
                                }
                            }
                            (local_passed, local_next)
                        })
                        .collect();
                    let mut got = false;
                    let next_len: usize = chunks_out.iter().map(|(_, n)| n.len()).sum();
                    next_pending.clear();
                    next_pending.reserve(next_len);
                    for (lp, ln) in chunks_out {
                        if !lp.is_empty() {
                            got = true;
                            for (left, right, rank, merged_id) in lp {
                                let m = merged_id as usize;
                                if (flags[m] & VerifiedMergeTree::FLAG_VERIFIED) == 0 {
                                    origins[m] = MergeOrigin { left, right, rank };
                                    height[m] =
                                        1 + height[left as usize].max(height[right as usize]);
                                    flags[m] |= VerifiedMergeTree::FLAG_VERIFIED;
                                    verified_count += 1;
                                }
                            }
                        }
                        next_pending.extend_from_slice(&ln);
                    }
                    got
                } else {
                    passed.clear();
                    next_pending.clear();
                    for &(left, right, rank, merged_id) in &pending {
                        let m = merged_id as usize;
                        if (flags[m] & VerifiedMergeTree::FLAG_VERIFIED) != 0 {
                            continue;
                        }
                        let l = left as usize;
                        let r = right as usize;
                        if (flags[l] & flags[r] & VerifiedMergeTree::FLAG_VERIFIED) != 0 {
                            if height[l] < MAX_TREE_HEIGHT
                                && height[r] < MAX_TREE_HEIGHT
                                && check_pair(left, right, rank, merged_id, &flags, &origins)
                            {
                                passed.push((left, right, rank, merged_id));
                            }
                        } else {
                            next_pending.push((left, right, rank, merged_id));
                        }
                    }
                    for &(left, right, rank, merged_id) in &passed {
                        let m = merged_id as usize;
                        if (flags[m] & VerifiedMergeTree::FLAG_VERIFIED) == 0 {
                            origins[m] = MergeOrigin { left, right, rank };
                            height[m] = 1 + height[left as usize].max(height[right as usize]);
                            flags[m] |= VerifiedMergeTree::FLAG_VERIFIED;
                            verified_count += 1;
                        }
                    }
                    !passed.is_empty()
                };
                if !any_passed {
                    break;
                }
                std::mem::swap(&mut pending, &mut next_pending);
            }
            return Some(VerifiedMergeTree {
                flags,
                verified_count,
            });
        }

        // Serial chronological multi-origin verification (zero extra buffers on 1-core / small vocabs).
        let mut prev_rank: Option<u32> = None;
        for &(entries, base) in chunks {
            for &(left, right, rel, merged_id) in entries {
                let rank = base + rel;
                if prev_rank.is_some_and(|p| rank <= p) {
                    return None;
                }
                prev_rank = Some(rank);
                let m = merged_id as usize;
                let l = left as usize;
                let r = right as usize;
                if m >= n || l >= n || r >= n {
                    continue;
                }
                flags[m] |= VerifiedMergeTree::FLAG_MERGE_OUTPUT;
                if (flags[m] & VerifiedMergeTree::FLAG_VERIFIED) != 0
                    || left == merged_id
                    || right == merged_id
                {
                    continue;
                }
                let hl = height[l];
                let hr = height[r];
                if hl < MAX_TREE_HEIGHT
                    && hr < MAX_TREE_HEIGHT
                    && check_pair(left, right, rank, merged_id, &flags, &origins)
                {
                    origins[m] = MergeOrigin { left, right, rank };
                    height[m] = 1 + hl.max(hr);
                    flags[m] |= VerifiedMergeTree::FLAG_VERIFIED;
                    verified_count += 1;
                }
            }
        }

        Some(VerifiedMergeTree {
            flags,
            verified_count,
        })
    }

    #[inline(always)]
    pub(crate) fn get(&self, left: u32, right: u32) -> Option<(u32, u32)> {
        if self.can_merge_enabled {
            let &lw = self.can_merge.get((left >> 5) as usize)?;
            if ((lw >> ((left & 31) * 2)) & 1) == 0 {
                return None;
            }
            let &rw = self.can_merge.get((right >> 5) as usize)?;
            if ((rw >> ((right & 31) * 2 + 1)) & 1) == 0 {
                return None;
            }
        }
        let key = pair_key(left, right);
        let mut idx = hash_pair(key, self.seed) & self.mask;
        loop {
            let slot = self.slots[idx];
            if slot.rank_plus_1 == 0 {
                return None;
            }
            if slot.key == key {
                return Some((slot.rank_plus_1 - 1, slot.merged_id));
            }
            idx = (idx + 1) & self.mask;
        }
    }
}

#[inline(always)]
fn pair_key(left: u32, right: u32) -> u64 {
    ((left as u64) << 32) | (right as u64)
}

#[inline(always)]
fn hash_pair(key: u64, seed: u64) -> usize {
    let h = (key ^ seed).wrapping_mul(0x517c_c1b7_2722_0a95);
    (h ^ (h >> 33)) as usize
}

/// Fast 64-bit integer hash for inline `1..=7`-byte packed piece keys.
#[inline(always)]
fn hash_packed_short(packed: u64, seed: u64) -> u64 {
    const K: u64 = 0x517c_c1b7_2722_0a95;
    let mut h = (packed ^ seed).wrapping_mul(K);
    h ^= h >> 33;
    h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
    h ^ (h >> 29)
}

/// Pack low 32 bits of an arena `PieceSet` slot: `[marker=8 (4b) | tag (12b) | len (16b)]`.
/// Disjoint from `0` (empty) and `1..=7` (inline `1..=7`-byte piece).
#[inline(always)]
fn pack_arena_lo(len: usize, hash: u64) -> u32 {
    8u32 | ((((hash >> 52) as u32) & 0x0FFF) << 4) | ((len as u32) << 16)
}

/// Compact membership set for fast verified single-token whole-piece checks.
///
/// Each 8-byte `u64` slot stores:
/// - `0`: empty slot
/// - `(slot & 0x0F) in 1..=7`: inline `1..=7`-byte piece (`pack_short_1_to_7`, zero arena access!)
/// - `(slot & 0x0F) == 8`: arena entry for `len >= 8` (`low 32b = marker|tag12|len16`, `high 32b = arena offset`)
pub(crate) struct PieceSet {
    arena: Vec<u8>,
    slots: Vec<u64>,
    mask: usize,
    seed: u64,
    max_len: usize,
    has_empty: bool,
    /// L1-resident direct-mapped cache for frequent `2..=7` byte pieces.
    hot_short: Box<[u64; HOT_SHORT_SIZE]>,
}

/// Streaming builder for [`PieceSet`] that stores `1..=7`-byte pieces inline in the slot table
/// and appends only `>= 8`-byte pieces to the flat byte arena.
pub(crate) struct PieceSetBuilder {
    arena: Vec<u8>,
    slots: Vec<u64>,
    mask: usize,
    seed: u64,
    count: usize,
    max_len: usize,
    has_empty: bool,
    hot_short: Box<[u64; HOT_SHORT_SIZE]>,
    /// Highest priority currently stored in each `hot_short` slot (dropped in `finish()`).
    hot_short_prio: Box<[u64; HOT_SHORT_SIZE]>,
}

impl PieceSetBuilder {
    pub(crate) fn with_capacity(
        expected_pieces: usize,
        expected_arena_bytes: usize,
    ) -> Result<Self, Error> {
        let cap = expected_pieces
            .checked_mul(2)
            .and_then(|n| n.max(16).checked_next_power_of_two())
            .ok_or_else(|| Error::Artifact("tokenizer vocabulary exceeds table capacity".into()))?;
        Ok(Self {
            arena: Vec::with_capacity((expected_arena_bytes / 3).min(64 * 1024 * 1024)),
            slots: vec![0u64; cap],
            mask: cap - 1,
            seed: random_hash_seed(),
            count: 0,
            max_len: 0,
            has_empty: false,
            hot_short: Box::new([0u64; HOT_SHORT_SIZE]),
            hot_short_prio: Box::new([0u64; HOT_SHORT_SIZE]),
        })
    }

    fn grow(&mut self) -> Result<(), Error> {
        let new_cap =
            self.slots.len().checked_mul(2).ok_or_else(|| {
                Error::Artifact("tokenizer vocabulary exceeds table capacity".into())
            })?;
        let new_mask = new_cap - 1;
        let mut new_slots = vec![0u64; new_cap];
        for &slot in &self.slots {
            if slot == 0 {
                continue;
            }
            let h = if (slot & 0x0F) <= 7 {
                hash_packed_short(slot, self.seed)
            } else {
                let start = (slot >> 32) as usize;
                let len = ((slot >> 16) & 0xFFFF) as usize;
                hash_bytes(&self.arena[start..start + len], self.seed)
            };
            let mut idx = (h as usize) & new_mask;
            while new_slots[idx] != 0 {
                idx = (idx + 1) & new_mask;
            }
            new_slots[idx] = slot;
        }
        self.slots = new_slots;
        self.mask = new_mask;
        Ok(())
    }

    pub(crate) fn insert(&mut self, piece: &[u8]) -> Result<(), Error> {
        self.insert_with_priority(piece, u64::MAX)
    }

    /// Insert `piece` into the set; when `len` is `2..=7`, update the L1 `hot_short` slot
    /// iff `priority >= current_slot_priority` (avoiding an O(V log V) sort of the full vocab).
    pub(crate) fn insert_with_priority(
        &mut self,
        piece: &[u8],
        priority: u64,
    ) -> Result<(), Error> {
        self.insert_inner(piece, priority, false)
    }

    /// Insert a caller-guaranteed unique `piece`, skipping arena byte comparisons on hash collisions.
    pub(crate) fn insert_unique_with_priority(
        &mut self,
        piece: &[u8],
        priority: u64,
    ) -> Result<(), Error> {
        self.insert_inner(piece, priority, true)
    }

    #[inline(always)]
    fn insert_inner(&mut self, piece: &[u8], priority: u64, unique: bool) -> Result<(), Error> {
        let len = piece.len();
        if len == 0 {
            if !self.has_empty {
                self.has_empty = true;
                self.count += 1;
            }
            return Ok(());
        }
        if len > u16::MAX as usize {
            return Err(Error::Artifact(
                "tokenizer piece exceeds 65535-byte table limit".into(),
            ));
        }
        if (self.count + 1).saturating_mul(2) > self.slots.len() {
            self.grow()?;
        }
        self.max_len = self.max_len.max(len);
        if len <= 7 {
            let packed = pack_short_1_to_7(piece);
            if len >= 2 {
                let hs = hot_short_index(packed);
                if priority >= self.hot_short_prio[hs] {
                    self.hot_short[hs] = packed;
                    self.hot_short_prio[hs] = priority;
                }
            }
            let h = hash_packed_short(packed, self.seed);
            let mut idx = (h as usize) & self.mask;
            while self.slots[idx] != 0 {
                if !unique && self.slots[idx] == packed {
                    return Ok(());
                }
                idx = (idx + 1) & self.mask;
            }
            self.slots[idx] = packed;
            self.count += 1;
            return Ok(());
        }
        let h = hash_bytes(piece, self.seed);
        let target_lo = pack_arena_lo(len, h);
        let mut idx = (h as usize) & self.mask;
        while self.slots[idx] != 0 {
            if !unique {
                let slot = self.slots[idx];
                if (slot as u32) == target_lo {
                    let start = (slot >> 32) as usize;
                    if &self.arena[start..start + len] == piece {
                        return Ok(());
                    }
                }
            }
            idx = (idx + 1) & self.mask;
        }
        let offset = u32::try_from(self.arena.len())
            .map_err(|_| Error::Artifact("tokenizer vocab exceeds 4 GiB".into()))?;
        self.arena.extend_from_slice(piece);
        self.slots[idx] = u64::from(target_lo) | (u64::from(offset) << 32);
        self.count += 1;
        Ok(())
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.count == 0
    }

    pub(crate) fn finish(self) -> PieceSet {
        PieceSet {
            arena: self.arena,
            slots: self.slots,
            mask: self.mask,
            seed: self.seed,
            max_len: self.max_len,
            has_empty: self.has_empty,
            hot_short: self.hot_short,
        }
    }
}

impl PieceSet {
    /// Build a [`PieceSet`] from `items`, sharding across 16 L2-resident table partitions via
    /// safe `slots.par_chunks_mut` when large and running on multiple threads.
    ///
    /// `emit(item, &mut push)` emits 0, 1, or more `(piece_bytes, priority)` entries per item.
    /// `expected_pieces` should upper-bound the total number of emitted entries for zero-resize
    /// parallel insertion (falls back safely if exceeded).
    pub(crate) fn build_from_slice<T: Sync, F>(
        items: &[T],
        expected_pieces: usize,
        unique_keys: bool,
        emit: F,
    ) -> Result<Option<Self>, Error>
    where
        F: Fn(&T, &mut dyn FnMut(&[u8], u64)) + Sync,
    {
        if items.is_empty() {
            return Ok(None);
        }
        #[cfg(feature = "parallel")]
        if expected_pieces >= 16_384 && rayon::current_num_threads() > 1 {
            use rayon::prelude::*;
            const SHARDS: usize = 16;
            let cap = expected_pieces
                .checked_mul(2)
                .and_then(|n| n.max(32_768).checked_next_power_of_two())
                .ok_or_else(|| {
                    Error::Artifact("tokenizer vocabulary exceeds table capacity".into())
                })?;
            let mask = cap - 1;
            let shard_size = cap / SHARDS;
            let shard_mask = shard_size - 1;
            let shard_shift = shard_size.trailing_zeros();
            let seed = random_hash_seed();

            struct ShardBuf {
                inlines: Vec<u64>,
                arenas: Vec<(u32, u32, u32)>,
                arena_bytes: Vec<u8>,
            }
            struct ChunkOut {
                shards: [ShardBuf; SHARDS],
                hot_short: Box<[u64; HOT_SHORT_SIZE]>,
                hot_short_prio: Box<[u64; HOT_SHORT_SIZE]>,
                max_len: usize,
                has_empty: bool,
                count: usize,
                piece_too_long: bool,
                arena_overflow: bool,
            }

            let threads = rayon::current_num_threads();
            let chunk_len = (items.len() / (threads * 2).max(1)).max(2048);
            let chunks: Vec<ChunkOut> = items
                .par_chunks(chunk_len)
                .map(|chunk| {
                    let per_shard = (chunk.len() / SHARDS).max(64);
                    let mut shards: [ShardBuf; SHARDS] = std::array::from_fn(|_| ShardBuf {
                        inlines: Vec::with_capacity(per_shard),
                        arenas: Vec::with_capacity(per_shard / 2),
                        arena_bytes: Vec::with_capacity(per_shard * 5),
                    });
                    let mut hot_short = Box::new([0u64; HOT_SHORT_SIZE]);
                    let mut hot_short_prio = Box::new([0u64; HOT_SHORT_SIZE]);
                    let mut max_len = 0usize;
                    let mut has_empty = false;
                    let mut count = 0usize;
                    let mut piece_too_long = false;
                    let mut arena_overflow = false;
                    for item in chunk {
                        emit(item, &mut |piece: &[u8], prio: u64| {
                            let len = piece.len();
                            if len == 0 {
                                has_empty = true;
                                return;
                            }
                            if len > u16::MAX as usize {
                                piece_too_long = true;
                                return;
                            }
                            max_len = max_len.max(len);
                            count += 1;
                            if len <= 7 {
                                let packed = pack_short_1_to_7(piece);
                                if len >= 2 {
                                    let hs = hot_short_index(packed);
                                    if prio >= hot_short_prio[hs] {
                                        hot_short[hs] = packed;
                                        hot_short_prio[hs] = prio;
                                    }
                                }
                                let h = hash_packed_short(packed, seed);
                                let shard = ((h as usize) & mask) >> shard_shift;
                                shards[shard].inlines.push(packed);
                            } else {
                                let h = hash_bytes(piece, seed);
                                let idx = (h as usize) & mask;
                                let shard = idx >> shard_shift;
                                let local_idx = (idx & shard_mask) as u32;
                                let target_lo = pack_arena_lo(len, h);
                                let sb = &mut shards[shard];
                                let Ok(off) = u32::try_from(sb.arena_bytes.len()) else {
                                    arena_overflow = true;
                                    return;
                                };
                                sb.arena_bytes.extend_from_slice(piece);
                                sb.arenas.push((local_idx, target_lo, off));
                            }
                        });
                    }
                    ChunkOut {
                        shards,
                        hot_short,
                        hot_short_prio,
                        max_len,
                        has_empty,
                        count,
                        piece_too_long,
                        arena_overflow,
                    }
                })
                .collect();

            let mut total_count = 0usize;
            let mut max_len = 0usize;
            let mut has_empty = false;
            for c in &chunks {
                if c.piece_too_long {
                    return Err(Error::Artifact(
                        "tokenizer piece exceeds 65535-byte table limit".into(),
                    ));
                }
                if c.arena_overflow {
                    return Err(Error::Artifact("tokenizer vocab exceeds 4 GiB".into()));
                }
                total_count += c.count;
                max_len = max_len.max(c.max_len);
                has_empty |= c.has_empty;
            }
            if total_count == 0 && !has_empty {
                return Ok(None);
            }
            if total_count.saturating_mul(2) <= cap {
                let mut total_arena = 0usize;
                let mut arena_bases = vec![[0u32; SHARDS]; chunks.len()];
                for s in 0..SHARDS {
                    for (ci, chunk) in chunks.iter().enumerate() {
                        arena_bases[ci][s] = u32::try_from(total_arena)
                            .map_err(|_| Error::Artifact("tokenizer vocab exceeds 4 GiB".into()))?;
                        total_arena += chunk.shards[s].arena_bytes.len();
                    }
                }
                let mut arena = Vec::with_capacity(total_arena);
                for s in 0..SHARDS {
                    for chunk in &chunks {
                        arena.extend_from_slice(&chunk.shards[s].arena_bytes);
                    }
                }
                let mut hot_short = Box::new([0u64; HOT_SHORT_SIZE]);
                let mut hot_short_prio = Box::new([0u64; HOT_SHORT_SIZE]);
                for chunk in &chunks {
                    for i in 0..HOT_SHORT_SIZE {
                        let p = chunk.hot_short[i];
                        if p != 0 && chunk.hot_short_prio[i] >= hot_short_prio[i] {
                            hot_short[i] = p;
                            hot_short_prio[i] = chunk.hot_short_prio[i];
                        }
                    }
                }
                let mut slots = vec![0u64; cap];
                let arena_ref: &[u8] = &arena;
                let overflows: Vec<Vec<(usize, u64)>> = slots
                    .par_chunks_mut(shard_size)
                    .enumerate()
                    .map(|(s, shard_slots)| {
                        let mut overflow = Vec::new();
                        let next_start = ((s + 1) * shard_size) & mask;
                        for (ci, chunk) in chunks.iter().enumerate() {
                            for &packed in &chunk.shards[s].inlines {
                                let mut idx =
                                    (hash_packed_short(packed, seed) as usize) & shard_mask;
                                loop {
                                    if idx >= shard_size {
                                        overflow.push((next_start, packed));
                                        break;
                                    }
                                    let cur = shard_slots[idx];
                                    if cur == 0 {
                                        shard_slots[idx] = packed;
                                        break;
                                    }
                                    if !unique_keys && cur == packed {
                                        break;
                                    }
                                    idx += 1;
                                }
                            }
                            let base_off = arena_bases[ci][s];
                            for &(local_idx, target_lo, rel_off) in &chunk.shards[s].arenas {
                                let global_off = base_off + rel_off;
                                let new_slot = u64::from(target_lo) | (u64::from(global_off) << 32);
                                let mut idx = local_idx as usize;
                                loop {
                                    if idx >= shard_size {
                                        overflow.push((next_start, new_slot));
                                        break;
                                    }
                                    let cur = shard_slots[idx];
                                    if cur == 0 {
                                        shard_slots[idx] = new_slot;
                                        break;
                                    }
                                    if !unique_keys && (cur as u32) == target_lo {
                                        let len = ((target_lo >> 16) & 0xFFFF) as usize;
                                        let cur_start = (cur >> 32) as usize;
                                        let new_start = global_off as usize;
                                        if arena_ref[cur_start..cur_start + len]
                                            == arena_ref[new_start..new_start + len]
                                        {
                                            break;
                                        }
                                    }
                                    idx += 1;
                                }
                            }
                        }
                        overflow
                    })
                    .collect();

                for ov in overflows {
                    for (start_pos, slot_val) in ov {
                        let mut idx = start_pos;
                        loop {
                            let cur = slots[idx];
                            if cur == 0 {
                                slots[idx] = slot_val;
                                break;
                            }
                            if !unique_keys {
                                if (slot_val & 0x0F) <= 7 {
                                    if cur == slot_val {
                                        break;
                                    }
                                } else if (cur as u32) == (slot_val as u32) {
                                    let len = ((slot_val >> 16) & 0xFFFF) as usize;
                                    let cur_start = (cur >> 32) as usize;
                                    let new_start = (slot_val >> 32) as usize;
                                    if arena[cur_start..cur_start + len]
                                        == arena[new_start..new_start + len]
                                    {
                                        break;
                                    }
                                }
                            }
                            idx = (idx + 1) & mask;
                        }
                    }
                }
                return Ok(Some(Self {
                    arena,
                    slots,
                    mask,
                    seed,
                    max_len,
                    has_empty,
                    hot_short,
                }));
            }
        }

        let mut builder = PieceSetBuilder::with_capacity(
            expected_pieces.max(16),
            expected_pieces.saturating_mul(8),
        )?;
        let mut err: Option<Error> = None;
        for item in items {
            emit(item, &mut |piece: &[u8], prio: u64| {
                if err.is_none() {
                    let res = if unique_keys {
                        builder.insert_unique_with_priority(piece, prio)
                    } else {
                        builder.insert_with_priority(piece, prio)
                    };
                    if let Err(e) = res {
                        err = Some(e);
                    }
                }
            });
            if let Some(e) = err {
                return Err(e);
            }
        }
        Ok((!builder.is_empty()).then(|| builder.finish()))
    }
    #[inline(always)]
    pub(crate) fn max_len(&self) -> usize {
        self.max_len
    }

    #[inline(always)]
    pub(crate) fn contains(&self, bytes: &[u8]) -> bool {
        let len = bytes.len();
        if len == 0 {
            return self.has_empty;
        }
        if len > self.max_len {
            return false;
        }
        if len <= 7 {
            let packed = pack_short_1_to_7(bytes);
            if len >= 2 && self.hot_short[hot_short_index(packed)] == packed {
                return true;
            }
            let mut idx = (hash_packed_short(packed, self.seed) as usize) & self.mask;
            loop {
                let slot = self.slots[idx];
                if slot == packed {
                    return true;
                }
                if slot == 0 {
                    return false;
                }
                idx = (idx + 1) & self.mask;
            }
        }
        let h = hash_bytes(bytes, self.seed);
        let target_lo = pack_arena_lo(len, h);
        let mut idx = (h as usize) & self.mask;
        loop {
            let slot = self.slots[idx];
            if slot == 0 {
                return false;
            }
            if (slot as u32) == target_lo {
                let start = (slot >> 32) as usize;
                if &self.arena[start..start + len] == bytes {
                    return true;
                }
            }
            idx = (idx + 1) & self.mask;
        }
    }

    /// Zero-copy membership check for `[lead, rest...]` without staging into a stack buffer for
    /// `1..=6`-byte suffixes (packs directly into a `u64` register and probes L1 `hot_short`).
    #[inline(always)]
    pub(crate) fn contains_with_leading_byte(&self, lead: u8, rest: &[u8]) -> bool {
        let len = 1 + rest.len();
        if len > self.max_len {
            return false;
        }
        if len <= 7 {
            let packed = if rest.is_empty() {
                (u64::from(lead) << 8) | 1
            } else {
                ((pack_short_1_to_7(rest) & !0xFF) << 8) | (u64::from(lead) << 8) | len as u64
            };
            if len >= 2 && self.hot_short[hot_short_index(packed)] == packed {
                return true;
            }
            let mut idx = (hash_packed_short(packed, self.seed) as usize) & self.mask;
            loop {
                let slot = self.slots[idx];
                if slot == packed {
                    return true;
                }
                if slot == 0 {
                    return false;
                }
                idx = (idx + 1) & self.mask;
            }
        }
        if len <= 64 {
            let mut buf = [0u8; 64];
            buf[0] = lead;
            buf[1..len].copy_from_slice(rest);
            return self.contains(&buf[..len]);
        }
        let mut buf = Vec::with_capacity(len);
        buf.push(lead);
        buf.extend_from_slice(rest);
        self.contains(&buf)
    }
}

#[inline(always)]
fn hash_bytes(bytes: &[u8], seed: u64) -> u64 {
    const K: u64 = 0x517c_c1b7_2722_0a95;
    let len = bytes.len();
    let mut h = (len as u64 ^ seed).wrapping_mul(K);
    if len >= 8 {
        let (chunks, rem) = bytes.as_chunks::<8>();
        for &c in chunks {
            h = (h.rotate_left(5) ^ u64::from_le_bytes(c)).wrapping_mul(K);
        }
        if !rem.is_empty() {
            let last = u64::from_le_bytes(*bytes.last_chunk::<8>().unwrap());
            h = (h.rotate_left(5) ^ last).wrapping_mul(K);
        }
    } else if len >= 4 {
        let lo = u32::from_le_bytes(*bytes.first_chunk::<4>().unwrap()) as u64;
        let hi = u32::from_le_bytes(*bytes.last_chunk::<4>().unwrap()) as u64;
        h = (h.rotate_left(5) ^ (lo | (hi << 32))).wrapping_mul(K);
    } else if len > 0 {
        let tail = u64::from(bytes[0])
            | (u64::from(bytes[len >> 1]) << 8)
            | (u64::from(bytes[len - 1]) << 16);
        h = (h.rotate_left(5) ^ tail).wrapping_mul(K);
    }
    h ^= h >> 33;
    h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
    h ^ (h >> 29)
}

#[derive(Clone, Copy)]
pub(crate) struct AddedFlags {
    pub(crate) single_word: bool,
    pub(crate) lstrip: bool,
    pub(crate) rstrip: bool,
}

enum AddedPrefilter {
    None,
    /// Used when `literals.len() > 16` and every added token shares a `>= 2`-byte literal prefix
    /// (e.g. `<|` on Llama-3.3's 256 tokens).
    CommonPrefix(memchr::memmem::Finder<'static>),
    /// Used when `literals.len() > 16` and every added token (`len >= 2`) starts with one of 1–3
    /// rare non-alphanumeric, non-space bytes (e.g. `<` on Hy4/HyperCLOVAX, `#`/`<` on Midm-2.0,
    /// `<`/`[`/`]` on MiniMax-M3.1/M4, `<`/`[` on pplx-embed-v2). `second_mask` stores a 256-bit
    /// L1 bitset of valid second bytes for each first byte, rejecting 95%+ of false `memchr` hits
    /// (such as Rust `Vec<T>`, `#[inline]`, `arr[i]`) in 1 cycle before invoking Aho-Corasick.
    FirstByte1(u8, Box<[u64; 4]>),
    FirstByte2(u8, u8, Box<[[u64; 4]; 2]>),
    FirstByte3(u8, u8, u8, Box<[[u64; 4]; 3]>),
    /// Strictly O(N) composite prefilter covering mixed added-token sets that combine rare control
    /// prefixes (`<`, `[`, `PI:`) with either a long shared-prefix bucket (`reserved_special_token_`
    /// on `IFM/K2-Horizon-*`) or a tiny residual word set (`<= 32` literals on `EXAONE-4.5` /
    /// `K-EXAONE-236B`, scanned once by `aho-corasick`'s Teddy prefilter).
    Composite {
        fast: Box<AddedPrefilter>,
        prefix: Option<memchr::memmem::Finder<'static>>,
        small_ac: Option<Box<AhoCorasick>>,
    },
}

impl AddedPrefilter {
    fn build(literals: &[&str]) -> Self {
        if literals.len() <= 16 || !literals.iter().all(|s| s.len() >= 2) {
            return Self::None;
        }
        {
            let first_bytes = literals[0].as_bytes();
            let mut prefix_len = first_bytes.len();
            for lit in &literals[1..] {
                let b = lit.as_bytes();
                let mut k = 0;
                let limit = prefix_len.min(b.len());
                while k < limit && first_bytes[k] == b[k] {
                    k += 1;
                }
                prefix_len = k;
                if prefix_len < 2 {
                    break;
                }
            }
            if prefix_len >= 2 {
                return Self::CommonPrefix(
                    memchr::memmem::Finder::new(&first_bytes[..prefix_len]).into_owned(),
                );
            }
        }
        // Bucket literals by first byte so we can select either a pure FirstByte1/2/3 prefilter
        // or a Composite prefilter (up to 3 largest rare first-byte buckets + 1 long-prefix
        // bucket >= 4B + <= 32 residual literals).
        let mut group_idx = [u16::MAX; 256];
        let mut groups: Vec<(u8, Vec<&str>, [u64; 4])> = Vec::new();
        for &lit in literals {
            let b = lit.as_bytes();
            let b0 = b[0];
            let b1 = b[1];
            let gi = if group_idx[b0 as usize] == u16::MAX {
                let idx = groups.len();
                group_idx[b0 as usize] = idx as u16;
                groups.push((b0, Vec::new(), [0u64; 4]));
                idx
            } else {
                group_idx[b0 as usize] as usize
            };
            groups[gi].1.push(lit);
            groups[gi].2[(b1 >> 6) as usize] |= 1u64 << (b1 & 63);
        }
        let is_rare_group = |b0: u8, mask: &[u64; 4]| -> bool {
            if b0.is_ascii_lowercase() || b0.is_ascii_digit() || b0.is_ascii_whitespace() {
                return false;
            }
            if b0.is_ascii_uppercase() {
                let bits: u32 = mask.iter().map(|w| w.count_ones()).sum();
                if bits > 2 {
                    return false;
                }
            }
            true
        };
        if groups.len() <= 3 && groups.iter().all(|(b0, _, m)| is_rare_group(*b0, m)) {
            return match groups.len() {
                1 => Self::FirstByte1(groups[0].0, Box::new(groups[0].2)),
                2 => Self::FirstByte2(
                    groups[0].0,
                    groups[1].0,
                    Box::new([groups[0].2, groups[1].2]),
                ),
                3 => Self::FirstByte3(
                    groups[0].0,
                    groups[1].0,
                    groups[2].0,
                    Box::new([groups[0].2, groups[1].2, groups[2].2]),
                ),
                _ => Self::None,
            };
        }
        // Sort by descending literal count so the largest rare buckets claim the 3 memchr slots
        // and the largest long-prefix bucket claims the memmem slot.
        groups.sort_unstable_by_key(|a| std::cmp::Reverse(a.1.len()));
        let mut rare_bytes = [0u8; 3];
        let mut rare_masks = [[0u64; 4]; 3];
        let mut rare_count = 0usize;
        let mut prefix: Option<memchr::memmem::Finder<'static>> = None;
        let mut small_tail: Vec<&str> = Vec::new();
        for (b0, lits, mask) in groups {
            if rare_count < 3 && is_rare_group(b0, &mask) {
                rare_bytes[rare_count] = b0;
                rare_masks[rare_count] = mask;
                rare_count += 1;
                continue;
            }
            if prefix.is_none() && lits.len() >= 4 {
                let first = lits[0].as_bytes();
                let mut lcp = first.len();
                for &s in &lits[1..] {
                    let sb = s.as_bytes();
                    let lim = lcp.min(sb.len());
                    let mut k = 0;
                    while k < lim && first[k] == sb[k] {
                        k += 1;
                    }
                    lcp = k;
                    if lcp < 4 {
                        break;
                    }
                }
                if lcp >= 4 {
                    prefix = Some(memchr::memmem::Finder::new(&first[..lcp]).into_owned());
                    continue;
                }
            }
            small_tail.extend_from_slice(&lits);
        }
        if (rare_count == 0 && prefix.is_none()) || small_tail.len() > 32 {
            return Self::None;
        }
        let small_ac = if small_tail.is_empty() {
            None
        } else {
            let Ok(ac) = AhoCorasick::builder()
                .match_kind(MatchKind::LeftmostLongest)
                .build(&small_tail)
            else {
                return Self::None;
            };
            Some(Box::new(ac))
        };
        let fast = match rare_count {
            1 => Self::FirstByte1(rare_bytes[0], Box::new(rare_masks[0])),
            2 => Self::FirstByte2(
                rare_bytes[0],
                rare_bytes[1],
                Box::new([rare_masks[0], rare_masks[1]]),
            ),
            3 => Self::FirstByte3(
                rare_bytes[0],
                rare_bytes[1],
                rare_bytes[2],
                Box::new(rare_masks),
            ),
            _ => Self::None,
        };
        Self::Composite {
            fast: Box::new(fast),
            prefix,
            small_ac,
        }
    }

    #[inline(always)]
    fn is_some(&self) -> bool {
        !matches!(self, Self::None)
    }

    #[inline(always)]
    fn cursor(&self) -> PrefilterCursor<'_> {
        PrefilterCursor {
            prefilter: self,
            next_fast: Some(usize::MAX),
            next_prefix: Some(usize::MAX),
            next_small: Some(usize::MAX),
        }
    }

    #[inline(always)]
    fn find_next(&self, haystack: &[u8]) -> Option<usize> {
        let mut pos = 0usize;
        let len = haystack.len();
        match *self {
            Self::None => Some(0),
            Self::CommonPrefix(ref finder) => finder.find(haystack),
            Self::FirstByte1(a, ref m0) => {
                while pos + 1 < len {
                    let rel = memchr::memchr(a, &haystack[pos..len - 1])?;
                    let hit = pos + rel;
                    let b1 = haystack[hit + 1];
                    if ((m0[(b1 >> 6) as usize] >> (b1 & 63)) & 1) != 0 {
                        return Some(hit);
                    }
                    pos = hit + 1;
                }
                None
            }
            Self::FirstByte2(a, b, ref ms) => {
                while pos + 1 < len {
                    let rel = memchr::memchr2(a, b, &haystack[pos..len - 1])?;
                    let hit = pos + rel;
                    let slot = usize::from(haystack[hit] != a);
                    let b1 = haystack[hit + 1];
                    if ((ms[slot][(b1 >> 6) as usize] >> (b1 & 63)) & 1) != 0 {
                        return Some(hit);
                    }
                    pos = hit + 1;
                }
                None
            }
            Self::FirstByte3(a, b, c, ref ms) => {
                while pos + 1 < len {
                    let rel = memchr::memchr3(a, b, c, &haystack[pos..len - 1])?;
                    let hit = pos + rel;
                    let b0 = haystack[hit];
                    let slot = if b0 == a {
                        0
                    } else if b0 == b {
                        1
                    } else {
                        2
                    };
                    let b1 = haystack[hit + 1];
                    if ((ms[slot][(b1 >> 6) as usize] >> (b1 & 63)) & 1) != 0 {
                        return Some(hit);
                    }
                    pos = hit + 1;
                }
                None
            }
            Self::Composite {
                ref fast,
                ref prefix,
                ref small_ac,
            } => {
                let mut best = if fast.is_some() {
                    fast.find_next(haystack)
                } else {
                    None
                };
                if let Some(ref finder) = *prefix
                    && let Some(p) = finder.find(haystack)
                {
                    best = Some(best.map_or(p, |b| b.min(p)));
                }
                if let Some(ref ac) = *small_ac
                    && let Some(m) = ac.find(haystack)
                {
                    let s = m.start();
                    best = Some(best.map_or(s, |b| b.min(s)));
                }
                best
            }
        }
    }
}

/// Strictly O(N) cursor over an [`AddedPrefilter`] that merges `Composite` sub-streams without
/// rescanning exhausted or far-ahead sub-matchers on false-positive hits.
struct PrefilterCursor<'a> {
    prefilter: &'a AddedPrefilter,
    next_fast: Option<usize>,
    next_prefix: Option<usize>,
    next_small: Option<usize>,
}

impl PrefilterCursor<'_> {
    #[inline(always)]
    fn next_at(&mut self, bytes: &[u8], pos: usize) -> Option<usize> {
        if pos >= bytes.len() {
            return None;
        }
        match self.prefilter {
            AddedPrefilter::Composite {
                fast,
                prefix,
                small_ac,
            } => {
                if fast.is_some() {
                    if matches!(self.next_fast, Some(p) if p == usize::MAX || p < pos) {
                        self.next_fast = fast.find_next(&bytes[pos..]).map(|rel| pos + rel);
                    }
                } else {
                    self.next_fast = None;
                }
                if let Some(finder) = prefix {
                    if matches!(self.next_prefix, Some(p) if p == usize::MAX || p < pos) {
                        self.next_prefix = finder.find(&bytes[pos..]).map(|rel| pos + rel);
                    }
                } else {
                    self.next_prefix = None;
                }
                if let Some(ac) = small_ac {
                    if matches!(self.next_small, Some(p) if p == usize::MAX || p < pos) {
                        self.next_small = ac.find(&bytes[pos..]).map(|m| pos + m.start());
                    }
                } else {
                    self.next_small = None;
                }
                let mut best = self.next_fast;
                if let Some(p) = self.next_prefix {
                    best = Some(best.map_or(p, |b| b.min(p)));
                }
                if let Some(p) = self.next_small {
                    best = Some(best.map_or(p, |b| b.min(p)));
                }
                best
            }
            other => other.find_next(&bytes[pos..]).map(|rel| pos + rel),
        }
    }
}

/// Fast exact matcher for pure single-unit runs (`' '`, `'\n'`, `'\t'`, `'\r'`, `'▁'`) and/or
/// single-byte ASCII literals (`'0'..='9'`) extracted from an `AddedMatcher` whose remaining
/// literals have a fast `AddedPrefilter` and never start with any extracted trigger byte.
/// Supports both flag-free runs and uniform `lstrip`-only whitespace runs (e.g. Motif-3).
struct DisjointRunMatcher {
    space_mask: u64,
    nl_mask: u64,
    tab_mask: u64,
    cr_mask: u64,
    sp_mask: u64,
    single_ascii_mask: [u64; 2],
    /// Trigger lead bytes when `single_ascii_mask == [0, 0]` and at most 3 run classes are active.
    run_triggers: [u8; 3],
    run_trigger_count: u8,
    /// True when every extracted whitespace run has `lstrip = true, rstrip = false, single_word = false`.
    lstrip_runs: bool,
}

impl DisjointRunMatcher {
    #[inline(always)]
    fn try_from_entries<'a>(
        entries: &[(&'a str, AddedFlags)],
    ) -> Option<(Self, Vec<(&'a str, AddedFlags)>)> {
        let mut space_mask = 0u64;
        let mut nl_mask = 0u64;
        let mut tab_mask = 0u64;
        let mut cr_mask = 0u64;
        let mut sp_mask = 0u64;
        let mut single_ascii_mask = [0u64; 2];
        let mut rest = Vec::with_capacity(entries.len());
        let mut extracted_any = false;
        let mut run_lstrip: Option<bool> = None;
        for &(lit, fl) in entries {
            let b = lit.as_bytes();
            let len = b.len();
            if len == 0 {
                return None;
            }
            let flag_free = !fl.lstrip && !fl.rstrip && !fl.single_word;
            let lstrip_only = fl.lstrip && !fl.rstrip && !fl.single_word;
            let is_ws_run = if (2..=63).contains(&len) && b.iter().all(|&c| c == b' ') {
                Some(0u8)
            } else if (1..=63).contains(&len) && b.iter().all(|&c| c == b'\n') {
                Some(1u8)
            } else if (1..=63).contains(&len) && b.iter().all(|&c| c == b'\t') {
                Some(2u8)
            } else if (1..=63).contains(&len) && b.iter().all(|&c| c == b'\r') {
                Some(3u8)
            } else if len >= 6
                && len.is_multiple_of(3)
                && len / 3 <= 63
                && b.as_chunks::<3>()
                    .0
                    .iter()
                    .all(|c| c == crate::backends::SP_BYTES)
            {
                Some(4u8)
            } else {
                None
            };
            if let Some(kind) = is_ws_run
                && (flag_free || lstrip_only)
            {
                let ls = lstrip_only;
                if let Some(prev_ls) = run_lstrip {
                    if prev_ls != ls {
                        return None;
                    }
                } else {
                    run_lstrip = Some(ls);
                }
                match kind {
                    0 => space_mask |= 1u64 << len,
                    1 => nl_mask |= 1u64 << len,
                    2 => tab_mask |= 1u64 << len,
                    3 => cr_mask |= 1u64 << len,
                    _ => sp_mask |= 1u64 << (len / 3),
                }
                extracted_any = true;
            } else if flag_free
                && len == 1
                && b[0] < 128
                && !matches!(b[0], b' ' | b'\n' | b'\t' | b'\r')
                && run_lstrip != Some(true)
            {
                run_lstrip = Some(false);
                let c = b[0];
                single_ascii_mask[(c >> 6) as usize] |= 1u64 << (c & 63);
                extracted_any = true;
            } else {
                rest.push((lit, fl));
            }
        }
        if !extracted_any || rest.is_empty() {
            return None;
        }
        let lstrip_runs = run_lstrip.unwrap_or(false);
        if lstrip_runs && single_ascii_mask != [0, 0] {
            return None;
        }
        // Soundness condition under LeftmostLongest: no literal in `rest` may start with any
        // extracted trigger byte/char.
        let mut rest_lits = Vec::with_capacity(rest.len());
        for &(lit, _) in &rest {
            let b0 = lit.as_bytes()[0];
            if (space_mask != 0 && b0 == b' ')
                || (nl_mask != 0 && b0 == b'\n')
                || (tab_mask != 0 && b0 == b'\t')
                || (cr_mask != 0 && b0 == b'\r')
                || (sp_mask != 0 && lit.starts_with('▁'))
                || (b0 < 128 && ((single_ascii_mask[(b0 >> 6) as usize] >> (b0 & 63)) & 1) != 0)
            {
                return None;
            }
            rest_lits.push(lit);
        }
        if !AddedPrefilter::build(&rest_lits).is_some() {
            return None;
        }
        let mut run_triggers = [0u8; 3];
        let mut run_trigger_count = 0usize;
        if single_ascii_mask == [0, 0] {
            for (active, byte) in [
                (space_mask != 0, b' '),
                (nl_mask != 0, b'\n'),
                (tab_mask != 0, b'\t'),
                (cr_mask != 0, b'\r'),
                (sp_mask != 0, crate::backends::SP_BYTES[0]),
            ] {
                if active {
                    if run_trigger_count < 3 {
                        run_triggers[run_trigger_count] = byte;
                    }
                    run_trigger_count += 1;
                }
            }
        }
        Some((
            Self {
                space_mask,
                nl_mask,
                tab_mask,
                cr_mask,
                sp_mask,
                single_ascii_mask,
                run_triggers,
                run_trigger_count: run_trigger_count.min(4) as u8,
                lstrip_runs,
            },
            rest,
        ))
    }

    #[inline(always)]
    fn next_trigger(&self, bytes: &[u8], pos: usize) -> Option<usize> {
        let slice = &bytes[pos..];
        if self.single_ascii_mask == [0, 0] {
            match self.run_trigger_count {
                1 => memchr::memchr(self.run_triggers[0], slice).map(|r| pos + r),
                2 => memchr::memchr2(self.run_triggers[0], self.run_triggers[1], slice)
                    .map(|r| pos + r),
                3 => memchr::memchr3(
                    self.run_triggers[0],
                    self.run_triggers[1],
                    self.run_triggers[2],
                    slice,
                )
                .map(|r| pos + r),
                _ => slice
                    .iter()
                    .position(|&b| {
                        (self.space_mask != 0 && b == b' ')
                            || (self.nl_mask != 0 && b == b'\n')
                            || (self.tab_mask != 0 && b == b'\t')
                            || (self.cr_mask != 0 && b == b'\r')
                            || (self.sp_mask != 0 && b == crate::backends::SP_BYTES[0])
                    })
                    .map(|r| pos + r),
            }
        } else if self.space_mask == 0
            && self.nl_mask == 0
            && self.tab_mask == 0
            && self.cr_mask == 0
            && self.sp_mask == 0
        {
            let m0 = self.single_ascii_mask[0];
            let m1 = self.single_ascii_mask[1];
            slice
                .iter()
                .position(|&b| b < 128 && (([m0, m1][(b >> 6) as usize] >> (b & 63)) & 1) != 0)
                .map(|r| pos + r)
        } else {
            let m0 = self.single_ascii_mask[0];
            let m1 = self.single_ascii_mask[1];
            slice
                .iter()
                .position(|&b| {
                    (b < 128 && (([m0, m1][(b >> 6) as usize] >> (b & 63)) & 1) != 0)
                        || (self.space_mask != 0 && b == b' ')
                        || (self.nl_mask != 0 && b == b'\n')
                        || (self.tab_mask != 0 && b == b'\t')
                        || (self.cr_mask != 0 && b == b'\r')
                        || (self.sp_mask != 0 && b == crate::backends::SP_BYTES[0])
                })
                .map(|r| pos + r)
        }
    }

    #[inline(always)]
    fn measure_run(&self, bytes: &[u8], hit: usize) -> (u64, usize, usize) {
        let b = bytes[hit];
        if b == b' ' && self.space_mask != 0 {
            let mut end = hit + 1;
            while end < bytes.len() && bytes[end] == b' ' {
                end += 1;
            }
            (self.space_mask, end - hit, 1)
        } else if b == b'\n' && self.nl_mask != 0 {
            let mut end = hit + 1;
            while end < bytes.len() && bytes[end] == b'\n' {
                end += 1;
            }
            (self.nl_mask, end - hit, 1)
        } else if b == b'\t' && self.tab_mask != 0 {
            let mut end = hit + 1;
            while end < bytes.len() && bytes[end] == b'\t' {
                end += 1;
            }
            (self.tab_mask, end - hit, 1)
        } else if b == b'\r' && self.cr_mask != 0 {
            let mut end = hit + 1;
            while end < bytes.len() && bytes[end] == b'\r' {
                end += 1;
            }
            (self.cr_mask, end - hit, 1)
        } else if b == crate::backends::SP_BYTES[0] && self.sp_mask != 0 {
            let mut end = hit;
            while end + 3 <= bytes.len() && &bytes[end..end + 3] == crate::backends::SP_BYTES {
                end += 3;
            }
            (self.sp_mask, (end - hit) / 3, 3)
        } else if b < 128 && ((self.single_ascii_mask[(b >> 6) as usize] >> (b & 63)) & 1) != 0 {
            (1u64 << 1, 1, 1)
        } else {
            (0, 0, 1)
        }
    }

    fn has_any_match(&self, bytes: &[u8]) -> bool {
        let mut pos = 0usize;
        while pos < bytes.len()
            && let Some(hit) = self.next_trigger(bytes, pos)
        {
            let (mask, run_units, unit_bytes) = self.measure_run(bytes, hit);
            if run_units > 0 {
                let avail = mask & (u64::MAX >> (63 - run_units.min(63)));
                if avail != 0 {
                    return true;
                }
                pos = hit + run_units * unit_bytes;
            } else {
                pos = hit + 1;
            }
        }
        false
    }

    #[inline(always)]
    fn emit_run_greedy(
        &self,
        text: &str,
        base: usize,
        cursor: &mut usize,
        hit: usize,
        (mask, run_units, unit_bytes): (u64, usize, usize),
        f: &mut impl FnMut(bool, usize, usize) -> bool,
    ) -> bool {
        let mut cur = hit;
        let mut rem = run_units;
        while rem > 0 {
            let avail = mask & (u64::MAX >> (63 - rem.min(63)));
            if avail == 0 {
                break;
            }
            let k = (63 - avail.leading_zeros()) as usize;
            let emit_start = if self.lstrip_runs && cur > *cursor {
                *cursor + text[*cursor..cur].trim_end().len()
            } else {
                cur
            };
            if emit_start > *cursor && !f(false, base + *cursor, base + emit_start) {
                return false;
            }
            let end = cur + k * unit_bytes;
            if !f(true, base + emit_start, base + end) {
                return false;
            }
            cur = end;
            *cursor = end;
            rem -= k;
        }
        true
    }

    fn for_each_part(
        &self,
        text: &str,
        base: usize,
        f: &mut impl FnMut(bool, usize, usize) -> bool,
    ) -> bool {
        let bytes = text.as_bytes();
        // Fast zero-call scan on short slices (< 64B) when only ASCII whitespace runs are present
        // (avoids memchr3 overhead and false-positive single-space hits during streaming tails).
        if self.single_ascii_mask == [0, 0] && self.sp_mask == 0 && bytes.len() < 64 {
            let need_sp1 = (self.space_mask & 2) != 0;
            let need_sp2 = self.space_mask != 0 && !need_sp1;
            let need_nl = self.nl_mask != 0;
            let need_tab = self.tab_mask != 0;
            let need_cr = self.cr_mask != 0;
            let mut prev_sp = false;
            let mut any = false;
            for &b in bytes {
                if b == b' ' {
                    if need_sp1 || (need_sp2 && prev_sp) {
                        any = true;
                        break;
                    }
                    prev_sp = true;
                } else {
                    prev_sp = false;
                    if (need_nl && b == b'\n')
                        || (need_tab && b == b'\t')
                        || (need_cr && b == b'\r')
                    {
                        any = true;
                        break;
                    }
                }
            }
            if !any {
                return f(false, base, base + bytes.len());
            }
        }
        if self.single_ascii_mask == [0, 0] && bytes.len() >= 64 {
            let has_space = self.space_mask != 0
                && if (self.space_mask & 2) == 0 {
                    memchr::memmem::find(bytes, b"  ").is_some()
                } else {
                    memchr::memchr(b' ', bytes).is_some()
                };
            let has_nl = self.nl_mask != 0
                && if (self.nl_mask & 2) == 0 {
                    memchr::memmem::find(bytes, b"\n\n").is_some()
                } else {
                    memchr::memchr(b'\n', bytes).is_some()
                };
            let has_tab = self.tab_mask != 0
                && if (self.tab_mask & 2) == 0 {
                    memchr::memmem::find(bytes, b"\t\t").is_some()
                } else {
                    memchr::memchr(b'\t', bytes).is_some()
                };
            let has_cr = self.cr_mask != 0
                && if (self.cr_mask & 2) == 0 {
                    memchr::memmem::find(bytes, b"\r\r").is_some()
                } else {
                    memchr::memchr(b'\r', bytes).is_some()
                };
            let has_sp =
                self.sp_mask != 0 && memchr::memchr(crate::backends::SP_BYTES[0], bytes).is_some();
            if !has_space && !has_nl && !has_tab && !has_cr && !has_sp {
                return f(false, base, base + bytes.len());
            }
            // Fast specialized single- and dual-class loops avoiding single-space/single-newline hits:
            // (a) `>= 2` spaces only (indented code without blank lines)
            // (b) newlines only (prose on Sarvam / Harrier / Granite-311M / hs-rerank-1 / Motif-3)
            // (c) `>= 2` spaces + newlines (indented code with `\n`/`\n\n` on EXAONE-4.5 / K-EXAONE / Motif-3)
            if has_space && !has_nl && !has_tab && !has_cr && !has_sp && (self.space_mask & 2) == 0
            {
                let mut pos = 0usize;
                let mut cursor = 0usize;
                let finder = memchr::memmem::Finder::new(b"  ");
                while pos < bytes.len()
                    && let Some(rel) = finder.find(&bytes[pos..])
                {
                    let hit = pos + rel;
                    let mut end = hit + 2;
                    while end < bytes.len() && bytes[end] == b' ' {
                        end += 1;
                    }
                    if !self.emit_run_greedy(
                        text,
                        base,
                        &mut cursor,
                        hit,
                        (self.space_mask, end - hit, 1),
                        f,
                    ) {
                        return false;
                    }
                    pos = end;
                }
                return !(cursor < bytes.len() && !f(false, base + cursor, base + bytes.len()));
            }
            if has_nl && !has_space && !has_tab && !has_cr && !has_sp {
                let mut pos = 0usize;
                let mut cursor = 0usize;
                let need_nl2 = (self.nl_mask & 2) == 0;
                let finder = need_nl2.then(|| memchr::memmem::Finder::new(b"\n\n"));
                while pos < bytes.len() {
                    let hit_rel = if let Some(ref fnd) = finder {
                        fnd.find(&bytes[pos..])
                    } else {
                        memchr::memchr(b'\n', &bytes[pos..])
                    };
                    let Some(rel) = hit_rel else {
                        break;
                    };
                    let hit = pos + rel;
                    let mut end = hit + if need_nl2 { 2 } else { 1 };
                    while end < bytes.len() && bytes[end] == b'\n' {
                        end += 1;
                    }
                    if !self.emit_run_greedy(
                        text,
                        base,
                        &mut cursor,
                        hit,
                        (self.nl_mask, end - hit, 1),
                        f,
                    ) {
                        return false;
                    }
                    pos = end;
                }
                return !(cursor < bytes.len() && !f(false, base + cursor, base + bytes.len()));
            }
            if has_space && has_nl && !has_tab && !has_cr && !has_sp && (self.space_mask & 2) == 0 {
                let sp_finder = memchr::memmem::Finder::new(b"  ");
                let need_nl2 = (self.nl_mask & 2) == 0;
                let nl_finder = need_nl2.then(|| memchr::memmem::Finder::new(b"\n\n"));
                let find_nl = |from: usize| -> Option<usize> {
                    if from >= bytes.len() {
                        return None;
                    }
                    if let Some(ref fnd) = nl_finder {
                        fnd.find(&bytes[from..]).map(|r| from + r)
                    } else {
                        memchr::memchr(b'\n', &bytes[from..]).map(|r| from + r)
                    }
                };
                let mut next_sp = sp_finder.find(bytes);
                let mut next_nl = find_nl(0);
                let mut cursor = 0usize;
                loop {
                    let (is_space, hit) = match (next_sp, next_nl) {
                        (Some(s), Some(n)) => {
                            if s <= n {
                                (true, s)
                            } else {
                                (false, n)
                            }
                        }
                        (Some(s), None) => (true, s),
                        (None, Some(n)) => (false, n),
                        (None, None) => break,
                    };
                    let end = if is_space {
                        let mut e = hit + 2;
                        while e < bytes.len() && bytes[e] == b' ' {
                            e += 1;
                        }
                        if !self.emit_run_greedy(
                            text,
                            base,
                            &mut cursor,
                            hit,
                            (self.space_mask, e - hit, 1),
                            f,
                        ) {
                            return false;
                        }
                        next_sp = sp_finder.find(&bytes[e..]).map(|r| e + r);
                        e
                    } else {
                        let mut e = hit + if need_nl2 { 2 } else { 1 };
                        while e < bytes.len() && bytes[e] == b'\n' {
                            e += 1;
                        }
                        if !self.emit_run_greedy(
                            text,
                            base,
                            &mut cursor,
                            hit,
                            (self.nl_mask, e - hit, 1),
                            f,
                        ) {
                            return false;
                        }
                        next_nl = find_nl(e);
                        e
                    };
                    if let Some(s) = next_sp
                        && s < end
                    {
                        next_sp = sp_finder.find(&bytes[end..]).map(|r| end + r);
                    }
                    if let Some(n) = next_nl
                        && n < end
                    {
                        next_nl = find_nl(end);
                    }
                }
                return !(cursor < bytes.len() && !f(false, base + cursor, base + bytes.len()));
            }
        }
        let mut pos = 0usize;
        let mut cursor = 0usize;
        while pos < bytes.len()
            && let Some(hit) = self.next_trigger(bytes, pos)
        {
            let (mask, run_units, unit_bytes) = self.measure_run(bytes, hit);
            if run_units == 0 {
                pos = hit + 1;
                continue;
            }
            if !self.emit_run_greedy(
                text,
                base,
                &mut cursor,
                hit,
                (mask, run_units, unit_bytes),
                f,
            ) {
                return false;
            }
            pos = hit + run_units * unit_bytes;
        }
        !(cursor < bytes.len() && !f(false, base + cursor, base + bytes.len()))
    }
}

pub(crate) struct AddedMatcher {
    ac: AhoCorasick,
    /// Anchored AC over non-run `rest` literals when `has_any_flags && split_runs.is_some()`:
    /// verifies whether any rare non-run literal appears before dispatching to `split_runs`.
    rest_ac: Option<AhoCorasick>,
    flags: Vec<AddedFlags>,
    has_any_flags: bool,
    prefilter: AddedPrefilter,
    split_runs: Option<DisjointRunMatcher>,
    max_pattern_len: usize,
}

impl AddedMatcher {
    pub(crate) fn build(entries: &[(&str, AddedFlags)]) -> Result<Option<Self>, Error> {
        if entries.is_empty() {
            return Ok(None);
        }
        let mut literals = Vec::with_capacity(entries.len());
        let mut flags = Vec::with_capacity(entries.len());
        let mut has_any_flags = false;
        let mut max_pattern_len = 0usize;
        for &(lit, f) in entries {
            literals.push(lit);
            flags.push(f);
            has_any_flags |= f.single_word || f.lstrip || f.rstrip;
            max_pattern_len = max_pattern_len.max(lit.len());
        }
        let mut split_runs = None;
        let mut rest_ac = None;
        let prefilter = if entries.len() > 16
            && let Some((runs, rest)) = DisjointRunMatcher::try_from_entries(entries)
        {
            let rest_lits: Vec<&str> = rest.iter().map(|&(s, _)| s).collect();
            let pf = AddedPrefilter::build(&rest_lits);
            if !has_any_flags {
                literals = rest_lits;
                flags.clear();
                split_runs = Some(runs);
                pf
            } else {
                // Keep the full flagged AC in `self.ac` as exact fallback if any `rest` token
                // actually occurs in `text`; use anchored `rest_ac` + `pf` to prove absence fast.
                let anchored = AhoCorasick::builder()
                    .match_kind(MatchKind::LeftmostLongest)
                    .start_kind(StartKind::Anchored)
                    .prefilter(false)
                    .build(&rest_lits)
                    .map_err(|e| Error::Artifact(e.to_string()))?;
                rest_ac = Some(anchored);
                split_runs = Some(runs);
                pf
            }
        } else {
            AddedPrefilter::build(&literals)
        };
        let mut builder = AhoCorasick::builder();
        builder.match_kind(MatchKind::LeftmostLongest);
        if prefilter.is_some() && rest_ac.is_none() {
            // Prefiltered matchers without a flagged full-AC fallback only execute anchored probes.
            builder.start_kind(StartKind::Anchored).prefilter(false);
        }
        let ac = builder
            .build(literals)
            .map_err(|e| Error::Artifact(e.to_string()))?;
        Ok(Some(Self {
            ac,
            rest_ac,
            flags,
            has_any_flags,
            prefilter,
            split_runs,
            max_pattern_len,
        }))
    }

    #[inline]
    pub(crate) fn max_pattern_len(&self) -> usize {
        self.max_pattern_len
    }

    #[inline]
    fn has_rest_match(&self, bytes: &[u8]) -> bool {
        let probe_ac = self.rest_ac.as_ref().unwrap_or(&self.ac);
        let mut cursor = self.prefilter.cursor();
        let mut search = 0usize;
        while let Some(hit) = cursor.next_at(bytes, search) {
            if probe_ac
                .find(
                    Input::new(bytes)
                        .span(hit..bytes.len())
                        .anchored(Anchored::Yes),
                )
                .is_some()
            {
                return true;
            }
            search = hit + 1;
        }
        false
    }

    /// Fast conservative check returning `false` only when ZERO added-token literals occur
    /// anywhere in `text` (proving no added token—including `lstrip`/`rstrip`/`single_word`
    /// or newline-bearing markers—can match anywhere inside `text`).
    #[inline]
    pub(crate) fn has_any_match(&self, text: &str) -> bool {
        let bytes = text.as_bytes();
        let rest_hit = if self.prefilter.is_some() {
            self.has_rest_match(bytes)
        } else {
            self.ac.is_match(bytes)
        };
        rest_hit
            || self
                .split_runs
                .as_ref()
                .is_some_and(|r| r.has_any_match(bytes))
    }

    /// Visit `(is_added_token, start_byte, end_byte)` slices covering `text` in order,
    /// matching Hugging Face `AddedVocabulary::find_matches`.
    pub(crate) fn for_each_part(&self, text: &str, mut f: impl FnMut(bool, usize, usize) -> bool) {
        let bytes = text.as_bytes();
        if let Some(runs) = &self.split_runs {
            if self.rest_ac.is_some() {
                if !self.has_rest_match(bytes) {
                    runs.for_each_part(text, 0, &mut f);
                    return;
                }
                // Rare: a non-run token (e.g. `<mask>` or `**NOW STOP THINKING**`) appeared in
                // `text`; fall through to the exact unprefiltered flagged full `self.ac` loop.
            } else {
                let mut pf_cursor = self.prefilter.cursor();
                let mut search = 0usize;
                let mut cursor = 0usize;
                while let Some(hit) = pf_cursor.next_at(bytes, search) {
                    if let Some(m) = self.ac.find(
                        Input::new(bytes)
                            .span(hit..bytes.len())
                            .anchored(Anchored::Yes),
                    ) {
                        let start = m.start();
                        let stop = m.end();
                        if start > cursor
                            && !runs.for_each_part(&text[cursor..start], cursor, &mut f)
                        {
                            return;
                        }
                        if !f(true, start, stop) {
                            return;
                        }
                        cursor = stop;
                        search = stop;
                    } else {
                        search = hit + 1;
                    }
                }
                if cursor < bytes.len() {
                    runs.for_each_part(&text[cursor..], cursor, &mut f);
                }
                return;
            }
        }
        if self.prefilter.is_some() && self.rest_ac.is_none() {
            let mut pf_cursor = self.prefilter.cursor();
            let mut search = 0usize;
            let mut cursor = 0usize;
            if !self.has_any_flags {
                while let Some(hit) = pf_cursor.next_at(bytes, search) {
                    if let Some(m) = self.ac.find(
                        Input::new(bytes)
                            .span(hit..bytes.len())
                            .anchored(Anchored::Yes),
                    ) {
                        let start = m.start();
                        let stop = m.end();
                        if start > cursor && !f(false, cursor, start) {
                            return;
                        }
                        if !f(true, start, stop) {
                            return;
                        }
                        cursor = stop;
                        search = stop;
                    } else {
                        search = hit + 1;
                    }
                }
                if cursor < text.len() {
                    f(false, cursor, text.len());
                }
                return;
            }
            while let Some(hit) = pf_cursor.next_at(bytes, search) {
                let Some(m) = self.ac.find(
                    Input::new(bytes)
                        .span(hit..bytes.len())
                        .anchored(Anchored::Yes),
                ) else {
                    search = hit + 1;
                    continue;
                };
                search = m.end();
                let mut start = m.start();
                let mut stop = m.end();
                if start < cursor {
                    continue;
                }
                let fl = self.flags[m.pattern().as_usize()];
                if fl.single_word {
                    let left_ok = start == 0 || !ends_with_word_char(&text[..start]);
                    let right_ok = stop == text.len() || !starts_with_word_char(&text[stop..]);
                    if !left_ok || !right_ok {
                        continue;
                    }
                }
                if fl.lstrip && start > cursor {
                    start = cursor + text[cursor..start].trim_end().len();
                }
                if fl.rstrip {
                    let ws_len = text[stop..].len() - text[stop..].trim_start().len();
                    stop += ws_len;
                }
                let emit_start = start.max(cursor);
                if emit_start > cursor && !f(false, cursor, emit_start) {
                    return;
                }
                if !f(true, emit_start, stop) {
                    return;
                }
                cursor = stop;
            }
            if cursor < text.len() {
                f(false, cursor, text.len());
            }
            return;
        }
        let mut cursor = 0usize;
        if !self.has_any_flags {
            for m in self.ac.find_iter(bytes) {
                let start = m.start();
                let stop = m.end();
                if start > cursor && !f(false, cursor, start) {
                    return;
                }
                if !f(true, start, stop) {
                    return;
                }
                cursor = stop;
            }
            if cursor < text.len() {
                f(false, cursor, text.len());
            }
            return;
        }
        for m in self.ac.find_iter(bytes) {
            let mut start = m.start();
            let mut stop = m.end();
            if start < cursor {
                continue;
            }
            let fl = self.flags[m.pattern().as_usize()];
            if fl.single_word {
                let left_ok = start == 0 || !ends_with_word_char(&text[..start]);
                let right_ok = stop == text.len() || !starts_with_word_char(&text[stop..]);
                if !left_ok || !right_ok {
                    continue;
                }
            }
            if fl.lstrip && start > cursor {
                start = cursor + text[cursor..start].trim_end().len();
            }
            if fl.rstrip {
                let ws_len = text[stop..].len() - text[stop..].trim_start().len();
                stop += ws_len;
            }
            let emit_start = start.max(cursor);
            if emit_start > cursor && !f(false, cursor, emit_start) {
                return;
            }
            if !f(true, emit_start, stop) {
                return;
            }
            cursor = stop;
        }
        if cursor < text.len() {
            f(false, cursor, text.len());
        }
    }

    /// Count tokens in `text` by counting each added-token match as 1 and delegating
    /// intervening plain segments `(slice, start_offset)` to `count_segment`.
    #[inline]
    pub(crate) fn count_with<'a>(
        matcher: Option<&Self>,
        text: &'a str,
        mut count_segment: impl FnMut(&'a str, usize) -> u64,
    ) -> u64 {
        let Some(m) = matcher else {
            return count_segment(text, 0);
        };
        let mut total = 0u64;
        m.for_each_part(text, |is_added, start, end| {
            if is_added {
                total += 1;
            } else {
                total += count_segment(&text[start..end], start);
            }
            true
        });
        total
    }
}

#[inline]
fn is_already_nfc(text: &str) -> bool {
    match super::sparse_nfc(text, IsNormalized::Yes, IsNormalized::Maybe, |s| {
        is_nfc_quick(s.chars())
    }) {
        IsNormalized::Yes => true,
        IsNormalized::No => false,
        IsNormalized::Maybe => {
            super::all_nfc_segments(text, |span| span.nfc().map(|(ch, _)| ch).eq(span.chars()))
        }
    }
}

// WordPiece and ByteLevel use the same Hugging Face Unicode tables.
pub(super) fn normalize_nfc(text: &str) -> Cow<'_, str> {
    Normalization::Nfc.apply(text)
}

#[inline]
fn is_word_char(c: char) -> bool {
    if c.is_ascii() {
        return c.is_ascii_alphanumeric() || c == '_';
    }
    c.is_alphabetic()
        || matches!(c, '\u{200C}' | '\u{200D}')
        || matches!(
            unicode_general_category::get_general_category(c),
            unicode_general_category::GeneralCategory::NonspacingMark
                | unicode_general_category::GeneralCategory::SpacingMark
                | unicode_general_category::GeneralCategory::EnclosingMark
                | unicode_general_category::GeneralCategory::DecimalNumber
                | unicode_general_category::GeneralCategory::ConnectorPunctuation
        )
}

#[inline]
fn ends_with_word_char(s: &str) -> bool {
    s.chars().next_back().is_some_and(is_word_char)
}

#[inline]
fn starts_with_word_char(s: &str) -> bool {
    s.chars().next().is_some_and(is_word_char)
}

enum PreTokStage {
    // HF "String" patterns are literal even when they look like a regex.
    Literal {
        marker: String,
        removed: bool,
    },
    Split {
        pattern: String,
        regex: OnceLock<Regex>,
        fast_ascii: AsciiFastPath,
        isolated_gaps: bool,
    },
    Digits {
        individual_digits: bool,
    },
    /// Right-aligned decimal-digit (`\p{Nd}`) chunking (replaces Oniguruma `\G` regexes).
    RightGroupDecimal {
        group: usize,
        require_word_boundary: bool,
    },
    /// Matches `\A\p{Nd}{1,2}(?=\p{Nd}{3}+\z)` (splits leading 1–2 digits off a 4+ digit run).
    LeadingDecimalMod3,
    /// Matches `\A\p{Nd}{3}|\G\p{Nd}{3}` (splits consecutive leading 3-digit `\p{Nd}` groups).
    LeadingDecimal3,
    /// Pure-Rust `\p{N}{1,3}` isolated split (DeepSeek / Tencent Hy4 stage 0).
    DigitsUpTo3,
    /// Pure-Rust `[一-龥\u3040-ゟ゠-ヿ]+` isolated split (DeepSeek / Hy4 / ERNIE).
    NonAsciiRun,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Normalization {
    Identity,
    Nfc,
    Nfkc,
    // OpenEmbed removes LF before another LF or the end of a segment, then runs NFC.
    LineEndsThenNfc,
    // Nemotron 3.5 retrieval templates mark user-entered "<" and "[" with
    // a non-joiner. Remove that marker only *after* raw added-token matching.
    RetrievalUnescape,
}

impl Normalization {
    fn parse(spec: Option<&RawNormalizer>) -> Result<Option<Self>, Error> {
        let Some(n) = spec else {
            return Ok(Some(Self::Identity));
        };
        if n.kind == "NFKC" {
            return Ok(Some(Self::Nfkc));
        }
        if n.kind == "Sequence"
            && let [bracket, angle] = n.normalizers.as_slice()
            && bracket.replaces("[\u{200c}", "[")
            && angle.replaces("<\u{200c}", "<")
        {
            return Ok(Some(Self::RetrievalUnescape));
        }
        if n.kind == "Sequence"
            && let [replace, nfc] = n.normalizers.as_slice()
            && replace.kind == "Replace"
            && replace.pattern.as_ref().and_then(|p| p.regex.as_deref()) == Some(r"\n$")
            && replace.content.as_deref() == Some("")
            && nfc.kind == "NFC"
        {
            return Ok(Some(Self::LineEndsThenNfc));
        }
        Ok(extract_normalizer_nfc(n, 0)?.map(|nfc| if nfc { Self::Nfc } else { Self::Identity }))
    }

    fn preserves_unicode(self, text: &str) -> bool {
        match self {
            Self::Identity => true,
            Self::RetrievalUnescape => {
                !text.contains('\u{200c}')
                    || (!text.contains("[\u{200c}") && !text.contains("<\u{200c}"))
            }
            // ASCII and modern Hangul syllables are already composed.
            // Skip pure-ASCII 128-byte blocks in bulk instead of scanning char-by-char.
            Self::Nfkc => {
                text.is_ascii()
                    || super::all_nfc_segments(text, |span| {
                        span.chars()
                            .all(|c| c.is_ascii() || matches!(c, '\u{ac00}'..='\u{d7a3}'))
                            || is_nfkc(span)
                    })
            }
            Self::Nfc | Self::LineEndsThenNfc => text.is_ascii() || is_already_nfc(text),
        }
    }

    fn apply(self, text: &str) -> Cow<'_, str> {
        if self == Self::Identity {
            return Cow::Borrowed(text);
        }
        let mut input = Cow::Borrowed(text);
        if self == Self::LineEndsThenNfc {
            // Oniguruma's `$` is a line anchor. Keep one internal LF per run and
            // no final LF. Never trim CR or other Unicode whitespace.
            let trimmed = text.trim_end_matches('\n');
            input = if trimmed.contains("\n\n") {
                let mut previous_lf = false;
                Cow::Owned(
                    trimmed
                        .chars()
                        .filter(|&ch| {
                            let keep = !previous_lf || ch != '\n';
                            previous_lf = ch == '\n';
                            keep
                        })
                        .collect(),
                )
            } else {
                Cow::Borrowed(trimmed)
            };
        }
        if self.preserves_unicode(&input) {
            input
        } else if self == Self::RetrievalUnescape {
            Cow::Owned(input.replace("[\u{200c}", "[").replace("<\u{200c}", "<"))
        } else if self == Self::Nfkc {
            Cow::Owned(super::collect_nfc(&input, |s| s.nfkc().map(|(ch, _)| ch)))
        } else {
            Cow::Owned(super::collect_nfc(&input, |s| s.nfc().map(|(ch, _)| ch)))
        }
    }
}

/// Native ByteLevel-BPE tokenizer compiled from a qualifying Hugging Face `tokenizer.json`.
pub(crate) struct ByteLevelBpe {
    byte_ids: [u32; 256],
    /// Motif-3 omits certain C0 controls. Granite Embedding 97M also omits
    /// some leading bytes of four-byte UTF-8 sequences.
    sparse_bytes: bool,
    ignore_merges: bool,
    merges: MergeTable,
    /// L2-resident 128 KiB direct lookup for ASCII byte pairs `(b0, b1)` -> `(rank, merged_id)`.
    ascii_pairs: Box<[(u32, u32); ASCII_PAIR_KEYS]>,
    whole_vocab: Option<PieceSet>,
    added_raw: Option<AddedMatcher>,
    added_normalized: Option<AddedMatcher>,
    stages: Vec<PreTokStage>,
    /// Bytes of context for a marker whose suffix may change during normalization.
    marker_lookahead: usize,
    normalization: Normalization,
    /// True when every Split stage has a proven zero-crossing `\n` boundary.
    stages_nl_safe: bool,
    /// True when stages include `Gpt2ByteLevel` and all stages respect isolated `\n` / inline seams.
    stages_gpt2_safe: bool,
    /// True when no raw/normalized added token contains `\n` or whitespace-stripping/word flags.
    added_no_nl_or_flags: bool,
    /// True when `added_no_nl_or_flags` and normalization preserves `\n` seams (`Identity`, `Nfc`, `RetrievalUnescape`).
    added_nl_safe: bool,
    /// True for `NFKC` models whose added tokens contain no `\n` or flags, permitting 4-ASCII-byte
    /// newline parallel and stream cuts where NFKC is guaranteed identity on both sides.
    added_nfkc_nl_safe: bool,
    /// True when `added_nl_safe` and no added token contains `' '` or `'"'` (safe for inline JSON/word seams).
    added_inline_safe: bool,
    /// True when no added token literal contains `' '` or `'"'` (safe for inline seams when runtime
    /// blocking tokens are absent, e.g. Phi-4 / granite-embedding-97m).
    added_no_space_or_quote: bool,
    /// True when no added token contains a single isolated `' '` (only zero-space or pure `>=2`-space runs),
    /// enabling `alpha | ' ' | alpha` seams on `Gpt2ByteLevel` models (e.g. Granite-small, Cohere, Whisper).
    added_single_space_safe: bool,
    /// Subset of raw added tokens that actually block newline parallelism (flags or mixed `\n`),
    /// so documents without those few markers (e.g. `[MASK]`) still parallelize across all cores.
    added_blocking_raw: Option<AddedMatcher>,
    /// Subset of normalized added tokens that actually block newline parallelism.
    added_blocking_norm: Option<AddedMatcher>,
    /// Max raw byte length of blocking added tokens (for runtime streaming tail margin).
    blocking_max_len: usize,
    /// Subset of raw added tokens containing `' '` or `'"'` (e.g. MiniMax's 9 multimodal tags,
    /// pplx's `[Q] `/`[D] `, Midm's `</tfoot>"`), enabling runtime inline space/JSON seams when
    /// none of those rare tokens appear in the input.
    added_blocking_inline_raw: Option<AddedMatcher>,
    blocking_inline_max_len: usize,
    /// Bitmask of ASCII bytes `prev != b' '` immediately preceding `' '` in any flag-free raw
    /// added token (when `norm_entries` have no space/quote tokens), allowing non-crossing single-
    /// space seams to flush with zero lookahead margin and zero Aho-Corasick probes.
    inline_space_cross_prev: [u64; 2],
    /// True when all single-space seams (`alnum/punct | ' ' | non-ws`) are statically zero-crossing
    /// (even if quote-bearing added tokens like `Midm`'s `</tfoot>"` exist).
    inline_space_static_safe: bool,
    /// True when all punct/digit single-space seams are statically zero-crossing (including
    /// space-bridged SuperBPE models like `EXAONE-4.5` / `K-EXAONE` whose space tokens only have
    /// alphabetic prefixes before `' '`).
    punct_space_static_safe: bool,
    /// True when no split stage bridges single ASCII spaces across words (excludes EXAONE-4.5 / Motif-3).
    stages_inline_safe: bool,
    /// True when any `PreTokStage::Literal` is present (disables inline space seams while preserving
    /// newline seams when all literals avoid crossing `\n`).
    has_literal_stage: bool,
    /// True when an explicit `Split(String = "\n", Isolated)` stage isolates every `\n` before `ByteLevel`.
    has_isolated_nl_literal: bool,
    /// True when `"\n"` itself is a raw `lstrip`-only added token (zero `rstrip`/`single_word`/mixed-`\n`
    /// tokens, no normalized added tokens), making every `\n | non-\n` boundary a hard cursor barrier
    /// (e.g. `Motif-3`).
    added_nl_lstrip_barrier: bool,
    /// True when `added_blocking_norm` is the only newline blocker and all its patterns are flag-free
    /// (enabling fast local ASCII window newline seams on NFKC models like `Nemotron-3.5-Parse`).
    added_blocking_norm_flag_free: bool,
    /// Upper bound on raw UTF-8 source bytes that a single emitted token can consume (when input
    /// cannot be arbitrarily erased or stripped), enabling O(1) `exceeds_byte_capacity`.
    max_token_bytes: Option<u64>,
}

impl ByteLevelBpe {
    /// Attempt to compile `bytes` (`tokenizer.json`) into the native ByteLevel-BPE fast path.
    /// Returns `Ok(None)` when the tokenizer uses features outside this fast path (WordPiece,
    /// Unigram, Metaspace/Replace-space BPE, or exotic normalizers), letting the caller fall back.
    pub(crate) fn try_load(
        bytes: &[u8],
        extra_special: Option<&str>,
    ) -> Result<Option<Self>, Error> {
        Self::try_load_configured(bytes, extra_special, None)
    }

    pub(crate) fn try_load_configured(
        bytes: &[u8],
        extra_special: Option<&str>,
        split_pattern: Option<&str>,
    ) -> Result<Option<Self>, Error> {
        if let Some(sec) = crate::backends::hf_json::extract_hf_model_sections(bytes)
            && let Some(merges_raw) = sec.merges_raw
            && let Ok(meta) = serde_json::from_slice::<RawTokenizerMeta>(&sec.meta_json)
            && let Some(vocab) = crate::backends::hf_json::parse_fast_vocab(sec.vocab_raw)
            && let Some(chunks) = crate::backends::hf_json::split_merges_chunks(merges_raw)
            && let Some(res) = Self::build_from_parts(
                meta,
                vocab,
                BpeMergesInput::JsonChunks(chunks),
                extra_special,
                split_pattern,
            )?
        {
            return Ok(res);
        }
        let parsed: RawTokenizer = match deserialize_hf_json(bytes) {
            Ok(p) => p,
            Err(_) => {
                // Distinguish genuinely malformed JSON from valid non-BPE models (WordPiece/Unigram).
                serde_json::from_slice::<serde::de::IgnoredAny>(bytes)
                    .map_err(|e| Error::Artifact(e.to_string()))?;
                return Ok(None);
            }
        };
        let meta = RawTokenizerMeta {
            added_tokens: parsed.added_tokens,
            normalizer: parsed.normalizer,
            pre_tokenizer: parsed.pre_tokenizer,
            model: RawModelMeta {
                kind: parsed.model.kind,
                dropout: parsed.model.dropout,
                continuing_subword_prefix: parsed.model.continuing_subword_prefix,
                end_of_word_suffix: parsed.model.end_of_word_suffix,
                ignore_merges: parsed.model.ignore_merges,
                unk_token: parsed.model.unk_token,
                byte_fallback: parsed.model.byte_fallback,
            },
        };
        Ok(Self::build_from_parts(
            meta,
            crate::backends::hf_json::FastVocab::from_fx_map(parsed.model.vocab),
            BpeMergesInput::Parsed(&parsed.model.merges),
            extra_special,
            split_pattern,
        )?
        .flatten())
    }

    /// Returns `Ok(None)` only when `JsonChunks` encounters unexpected syntax that should fall back
    /// to full `serde_json` deserialization; returns `Ok(Some(res))` with the definitive load result.
    fn build_from_parts<'a>(
        parsed: RawTokenizerMeta,
        vocab: crate::backends::hf_json::FastVocab<'a>,
        merges_input: BpeMergesInput<'a>,
        extra_special: Option<&str>,
        split_pattern: Option<&str>,
    ) -> Result<Option<Option<Self>>, Error> {
        // 1. Model must be plain ByteLevel BPE without unk/byte_fallback/affix/dropout rules.
        if parsed.model.kind.as_deref().is_some_and(|k| k != "BPE") {
            return Ok(Some(None));
        }
        if parsed
            .model
            .continuing_subword_prefix
            .as_deref()
            .is_some_and(|s| !s.is_empty())
            || parsed
                .model
                .end_of_word_suffix
                .as_deref()
                .is_some_and(|s| !s.is_empty())
            || parsed.model.dropout.is_some()
        {
            return Ok(Some(None));
        }

        // 2. Recognize only normalizations with known semantics.
        let Some(normalization) = Normalization::parse(parsed.normalizer.as_ref())? else {
            return Ok(Some(None));
        };

        // 3. Pre-tokenizer must end in ByteLevel (add_prefix_space=false) with Split/Digits stages.
        let Some(mut pt) = parsed.pre_tokenizer else {
            return Ok(Some(None));
        };
        if let Some(pattern) = split_pattern {
            let [split, byte] = pt.pretokenizers.as_mut_slice() else {
                return Ok(Some(None));
            };
            if pt.kind != "Sequence"
                || split.kind != "Split"
                || split.behavior.as_deref() != Some("Isolated")
                || split.invert.unwrap_or(false)
                || byte.kind != "ByteLevel"
                || byte.use_regex != Some(false)
            {
                return Ok(Some(None));
            }
            let Some(raw) = split
                .pattern
                .as_mut()
                .filter(|p| p.literal.is_none())
                .and_then(|p| p.regex.as_mut())
            else {
                return Ok(Some(None));
            };
            pattern.clone_into(raw);
        }
        let Some(stages) = parse_bytelevel_pretokenizer(&pt)? else {
            return Ok(Some(None));
        };

        // 4. Added tokens partitioned into raw (!normalized) and normalized matchers.
        let mut raw_entries: Vec<(&str, AddedFlags)> = Vec::new();
        let mut norm_owned: Vec<(Cow<'_, str>, AddedFlags)> = Vec::new();
        let mut marker_lookahead = stages
            .iter()
            .map(|s| match s {
                PreTokStage::Literal { marker, .. } => marker.len(),
                _ => 0,
            })
            .sum::<usize>();
        // Bound the new matcher inputs before normalization can expand them.
        const MAX_MARKER_BYTES: usize = 1024;
        let bound_markers = normalization == Normalization::Nfkc || marker_lookahead != 0;
        if bound_markers
            && (parsed.added_tokens.len() > 131_072
                || parsed
                    .added_tokens
                    .iter()
                    .any(|at| at.content.len() > MAX_MARKER_BYTES))
        {
            return Err(Error::Artifact(
                "BPE added vocabulary exceeds safety limit".into(),
            ));
        }
        let mut marker_bytes = 0;
        for at in &parsed.added_tokens {
            if at.content.is_empty() {
                return Ok(Some(None));
            }
            let fl = AddedFlags {
                single_word: at.single_word,
                lstrip: at.lstrip,
                rstrip: at.rstrip,
            };
            let len = if at.is_normalized() {
                if normalization == Normalization::RetrievalUnescape {
                    return Ok(Some(None));
                }
                let normed = normalization.apply(&at.content);
                if normed.is_empty() {
                    return Ok(Some(None));
                }
                let len = normed.len().max(at.content.len());
                norm_owned.push((normed, fl));
                len
            } else {
                raw_entries.push((at.content.as_str(), fl));
                at.content.len()
            };
            if bound_markers {
                marker_bytes += len;
                if len > MAX_MARKER_BYTES || marker_bytes > 2 * 1024 * 1024 {
                    return Err(Error::Artifact(
                        "BPE added vocabulary exceeds safety limit".into(),
                    ));
                }
            }
        }
        let norm_entries: Vec<(&str, AddedFlags)> =
            norm_owned.iter().map(|(s, fl)| (s.as_ref(), *fl)).collect();
        if let Some(extra) = extra_special {
            raw_entries.push((
                extra,
                AddedFlags {
                    single_word: false,
                    lstrip: false,
                    rstrip: false,
                },
            ));
        }
        let added_raw = AddedMatcher::build(&raw_entries)?;
        let added_normalized = AddedMatcher::build(&norm_entries)?;

        // An added token can change where a subsequent literal split starts.
        // Look past the combined widths of the stages. Stripping flags can
        // absorb unlimited whitespace, so check the entire input in that case.
        if let Some(m) = &added_normalized {
            marker_lookahead = if m.has_any_flags {
                usize::MAX
            } else {
                marker_lookahead.saturating_add(m.max_pattern_len())
            };
        }

        // 5. Resolve GPT-2 ByteLevel single-byte IDs and merge rules.
        if vocab.iter().any(|(_, id)| id == u32::MAX) {
            return Err(Error::Artifact(
                "tokenizer vocabulary ID u32::MAX is reserved".into(),
            ));
        }
        let (b2u, u2b) = gpt2_byte_maps();
        let mut byte_ids = [0u32; 256];
        let mut sparse_bytes = false;
        let mut char_buf = [0u8; 4];
        for b in 0..256usize {
            let s = b2u[b].encode_utf8(&mut char_buf);
            if let Some(id) = vocab.get(s) {
                byte_ids[b] = id;
            } else if b == 0xC0 || b == 0xC1 || b >= 0xF5 {
                // Bytes 0xC0, 0xC1, and 0xF5..=0xFF can never appear in valid UTF-8 (`&str`).
                byte_ids[b] = u32::MAX;
            } else if matches!(b, 0..=31 | 0xf0..=0xf4)
                && parsed.model.unk_token.is_none()
                && !parsed.model.byte_fallback
            {
                // No unknown-token substitution or fallback. The upstream
                // BPE omits missing symbols inside each pre-tokenized piece.
                sparse_bytes = true;
                byte_ids[b] = u32::MAX;
            } else {
                return Ok(Some(None));
            }
        }

        let ignore_merges = parsed.model.ignore_merges.unwrap_or(false);
        let (merges, merge_tree) = match merges_input {
            BpeMergesInput::JsonChunks(chunks) => {
                type ResolvedChunk = (usize, Vec<MergeEntry>);
                let resolve_chunk =
                    |chunk: &crate::backends::hf_json::MergeChunk<'_>| -> Option<ResolvedChunk> {
                        let mut local = Vec::with_capacity(chunk.estimated_entries());
                        let count = chunk.for_each_pair(|rel_rank, left, right| {
                            let Some(left_id) = vocab.get(left) else {
                                return true;
                            };
                            let Some(right_id) = vocab.get(right) else {
                                return true;
                            };
                            if let Some(merged_id) = vocab.get_concat(left, right) {
                                local.push((left_id, right_id, rel_rank as u32, merged_id));
                            }
                            true
                        })?;
                        Some((count, local))
                    };
                #[cfg(feature = "parallel")]
                let resolved: Option<Vec<ResolvedChunk>> = if chunks.len() >= 2 {
                    use rayon::prelude::*;
                    chunks.par_iter().map(resolve_chunk).collect()
                } else {
                    chunks.iter().map(resolve_chunk).collect()
                };
                #[cfg(not(feature = "parallel"))]
                let resolved: Option<Vec<ResolvedChunk>> =
                    chunks.iter().map(resolve_chunk).collect();
                let Some(resolved) = resolved else {
                    return Ok(None);
                };
                let total_raw: usize = resolved.iter().map(|(n, _)| *n).sum();
                if u32::try_from(total_raw).is_err() {
                    return Err(Error::Artifact("BPE merges exceed u32".into()));
                }
                let mut bases = Vec::with_capacity(resolved.len());
                let mut running = 0u32;
                let mut total_resolved = 0usize;
                for (n, v) in &resolved {
                    bases.push(running);
                    running = running.wrapping_add(*n as u32);
                    total_resolved += v.len();
                }
                let chunk_refs: Vec<(&[MergeEntry], u32)> = resolved
                    .iter()
                    .zip(bases.iter().copied())
                    .map(|((_, entries), base)| (entries.as_slice(), base))
                    .collect();
                let merges = MergeTable::build_from_chunks(total_resolved, &chunk_refs)?;
                let tree = if !ignore_merges {
                    merges.verify_merge_tree(
                        vocab.len(),
                        vocab.iter().map(|(_, id)| id),
                        byte_ids.iter().copied().filter(|&id| id != u32::MAX),
                        &chunk_refs,
                    )
                } else {
                    None
                };
                (merges, tree)
            }
            BpeMergesInput::Parsed(raw_merges) => {
                if u32::try_from(raw_merges.len()).is_err() {
                    return Err(Error::Artifact("BPE merges exceed u32".into()));
                }
                let mut merge_entries = Vec::with_capacity(raw_merges.len());
                for (rank_idx, entry) in raw_merges.iter().enumerate() {
                    let Some((left, right)) = entry.as_pair() else {
                        return Ok(Some(None));
                    };
                    let Some(left_id) = vocab.get(left) else {
                        continue;
                    };
                    let Some(right_id) = vocab.get(right) else {
                        continue;
                    };
                    let Some(merged_id) = vocab.get_concat(left, right) else {
                        continue;
                    };
                    merge_entries.push((left_id, right_id, rank_idx as u32, merged_id));
                }
                let merges =
                    MergeTable::build_iter(merge_entries.len(), merge_entries.iter().copied())?;
                let tree = if !ignore_merges {
                    let slice = [(merge_entries.as_slice(), 0u32)];
                    merges.verify_merge_tree(
                        vocab.len(),
                        vocab.iter().map(|(_, id)| id),
                        byte_ids.iter().copied().filter(|&id| id != u32::MAX),
                        &slice,
                    )
                } else {
                    None
                };
                (merges, tree)
            }
        };
        let mut ascii_pairs: Box<[(u32, u32); ASCII_PAIR_KEYS]> =
            vec![(u32::MAX, 0u32); ASCII_PAIR_KEYS]
                .into_boxed_slice()
                .try_into()
                .expect("fixed ASCII pair table length");
        {
            let pairs_ref: &mut [(u32, u32); ASCII_PAIR_KEYS] = &mut ascii_pairs;
            for b0 in 0..128usize {
                let id0 = byte_ids[b0];
                if id0 == u32::MAX {
                    continue;
                }
                let row = b0 << 7;
                for b1 in 0..128usize {
                    let id1 = byte_ids[b1];
                    if id1 != u32::MAX
                        && let Some(entry) = merges.get(id0, id1)
                    {
                        pairs_ref[row | b1] = entry;
                    }
                }
            }
        }
        let whole_vocab = if ignore_merges {
            #[cfg(feature = "parallel")]
            let use_par = vocab.len() >= 16_384
                && rayon::current_num_threads() > 1
                && vocab.iter().all(|(k, _)| k.len() <= u16::MAX as usize);
            #[cfg(not(feature = "parallel"))]
            let use_par = false;
            if use_par {
                let entries: Vec<(&str, u32)> = vocab.iter().collect();
                PieceSet::build_from_slice(&entries, entries.len(), true, |&(key, id), push| {
                    let mut scratch = [0u8; 64];
                    if key.len() <= 64 {
                        if let Some(n) = decode_gpt2_bytes_stack(key, &u2b, &mut scratch)
                            && n >= 2
                        {
                            push(&scratch[..n], u64::from(u32::MAX - id));
                        }
                    } else {
                        let mut heap = Vec::with_capacity(key.len());
                        if decode_gpt2_bytes_into(key, &u2b, &mut heap) && heap.len() >= 2 {
                            push(&heap, u64::from(u32::MAX - id));
                        }
                    }
                })?
            } else {
                let mut builder =
                    PieceSetBuilder::with_capacity(vocab.len(), vocab.len().saturating_mul(8))?;
                let mut scratch = Vec::with_capacity(64);
                for (key, id) in vocab.iter() {
                    if decode_gpt2_bytes_into(key, &u2b, &mut scratch) && scratch.len() >= 2 {
                        if scratch.len() > u16::MAX as usize {
                            return Ok(Some(None));
                        }
                        builder.insert_unique_with_priority(&scratch, u64::from(u32::MAX - id))?;
                    }
                }
                (!builder.is_empty()).then(|| builder.finish())
            }
        } else if let Some(tree) = merge_tree {
            #[cfg(feature = "parallel")]
            let use_par = tree.verified_count() >= 16_384 && rayon::current_num_threads() > 1;
            #[cfg(not(feature = "parallel"))]
            let use_par = false;
            if use_par {
                let mut verified_keys: Vec<(&str, u32)> = Vec::with_capacity(tree.verified_count());
                let mut uncertain: Vec<(&str, u32)> = Vec::new();
                for (key, id) in vocab.iter() {
                    if tree.is_verified(id) {
                        verified_keys.push((key, id));
                    } else if tree.has_merge_output(id) {
                        uncertain.push((key, id));
                    }
                }
                if !uncertain.is_empty() {
                    #[cfg(feature = "parallel")]
                    if uncertain.len() >= 1024 {
                        use rayon::prelude::*;
                        let extra: Vec<(&str, u32)> = uncertain
                            .par_iter()
                            .copied()
                            .filter(|&(key, _)| {
                                let mut local = [0u8; VERIFIED_SINGLE_MAX_BYTES];
                                decode_gpt2_bytes_stack(key, &u2b, &mut local).is_some_and(|n| {
                                    n >= 3
                                        && (!sparse_bytes
                                            || local[..n]
                                                .iter()
                                                .all(|&b| byte_ids[b as usize] != u32::MAX))
                                        && merge_small_count(
                                            &byte_ids,
                                            &merges,
                                            &ascii_pairs,
                                            &local[..n],
                                        ) == 1
                                })
                            })
                            .collect();
                        verified_keys.extend(extra);
                    } else {
                        let mut buf = [0u8; VERIFIED_SINGLE_MAX_BYTES];
                        for (key, id) in uncertain {
                            if let Some(n) = decode_gpt2_bytes_stack(key, &u2b, &mut buf)
                                && n >= 3
                                && (!sparse_bytes
                                    || buf[..n].iter().all(|&b| byte_ids[b as usize] != u32::MAX))
                                && merge_small_count(&byte_ids, &merges, &ascii_pairs, &buf[..n])
                                    == 1
                            {
                                verified_keys.push((key, id));
                            }
                        }
                    }
                }
                PieceSet::build_from_slice(
                    &verified_keys,
                    verified_keys.len(),
                    true,
                    |&(key, id), push| {
                        let mut buf = [0u8; VERIFIED_SINGLE_MAX_BYTES];
                        if let Some(n) = decode_gpt2_bytes_stack(key, &u2b, &mut buf)
                            && n >= 3
                            && (!sparse_bytes
                                || buf[..n].iter().all(|&b| byte_ids[b as usize] != u32::MAX))
                        {
                            push(&buf[..n], u64::from(u32::MAX - id));
                        }
                    },
                )?
            } else {
                let expected = tree.verified_count().max(16);
                let mut builder =
                    PieceSetBuilder::with_capacity(expected, expected.saturating_mul(8))?;
                let mut uncertain: Vec<(&str, u32)> = Vec::new();
                let mut buf = [0u8; VERIFIED_SINGLE_MAX_BYTES];
                for (key, id) in vocab.iter() {
                    if tree.is_verified(id) {
                        if let Some(n) = decode_gpt2_bytes_stack(key, &u2b, &mut buf)
                            && n >= 3
                            && (!sparse_bytes
                                || buf[..n].iter().all(|&b| byte_ids[b as usize] != u32::MAX))
                        {
                            builder
                                .insert_unique_with_priority(&buf[..n], u64::from(u32::MAX - id))?;
                        }
                    } else if tree.has_merge_output(id) {
                        uncertain.push((key, id));
                    }
                }
                for (key, id) in uncertain {
                    if let Some(n) = decode_gpt2_bytes_stack(key, &u2b, &mut buf)
                        && n >= 3
                        && (!sparse_bytes
                            || buf[..n].iter().all(|&b| byte_ids[b as usize] != u32::MAX))
                        && merge_small_count(&byte_ids, &merges, &ascii_pairs, &buf[..n]) == 1
                    {
                        builder.insert_unique_with_priority(&buf[..n], u64::from(u32::MAX - id))?;
                    }
                }
                (!builder.is_empty()).then(|| builder.finish())
            }
        } else {
            #[cfg(feature = "parallel")]
            let verified_keys: Vec<(u32, [u8; VERIFIED_SINGLE_MAX_BYTES], u8)> = {
                use rayon::prelude::*;
                let check = |key: &str, id: u32| {
                    let mut buf = [0u8; VERIFIED_SINGLE_MAX_BYTES];
                    let n = decode_gpt2_bytes_stack(key, &u2b, &mut buf)?;
                    if n >= 3
                        && buf[..n].iter().all(|&b| byte_ids[b as usize] != u32::MAX)
                        && merge_small_count(&byte_ids, &merges, &ascii_pairs, &buf[..n]) == 1
                    {
                        Some((id, buf, n as u8))
                    } else {
                        None
                    }
                };
                if let Some(slice) = vocab.as_unique_slice() {
                    slice
                        .par_iter()
                        .filter_map(|(k, id)| check(k.as_ref(), *id))
                        .collect()
                } else {
                    let entries: Vec<(&str, u32)> = vocab.iter().collect();
                    entries
                        .par_iter()
                        .filter_map(|&(k, id)| check(k, id))
                        .collect()
                }
            };
            #[cfg(not(feature = "parallel"))]
            let verified_keys: Vec<(u32, [u8; VERIFIED_SINGLE_MAX_BYTES], u8)> = {
                vocab
                    .iter()
                    .filter_map(|(key, id)| {
                        let mut buf = [0u8; VERIFIED_SINGLE_MAX_BYTES];
                        let n = decode_gpt2_bytes_stack(key, &u2b, &mut buf)?;
                        if n >= 3
                            && buf[..n].iter().all(|&b| byte_ids[b as usize] != u32::MAX)
                            && merge_small_count(&byte_ids, &merges, &ascii_pairs, &buf[..n]) == 1
                        {
                            Some((id, buf, n as u8))
                        } else {
                            None
                        }
                    })
                    .collect()
            };
            if verified_keys.is_empty() {
                None
            } else {
                let mut builder = PieceSetBuilder::with_capacity(
                    verified_keys.len(),
                    verified_keys.len().saturating_mul(8),
                )?;
                for (id, buf, n) in verified_keys {
                    builder.insert_with_priority(&buf[..n as usize], u64::from(u32::MAX - id))?;
                }
                Some(builder.finish())
            }
        };

        let mut has_nl_safe_split = false;
        let mut has_gpt2_split = false;
        let mut has_space_bridged = false;
        let mut has_literal_stage = false;
        let mut has_isolated_nl_literal = false;
        let mut digits_isolated = false;
        let mut all_stages_nl_or_gpt2 = !stages.is_empty();
        for s in &stages {
            match s {
                PreTokStage::Split { fast_ascii, .. } => {
                    if fast_ascii.is_nl_safe() {
                        has_nl_safe_split = true;
                        if !fast_ascii.is_inline_safe() {
                            has_space_bridged = true;
                        }
                    } else if *fast_ascii == AsciiFastPath::Gpt2ByteLevel {
                        has_gpt2_split = true;
                    } else {
                        all_stages_nl_or_gpt2 = false;
                    }
                }
                // Cohere leaves digits followed by a word character inside the gap.
                PreTokStage::RightGroupDecimal {
                    require_word_boundary: true,
                    ..
                } => {}
                PreTokStage::Digits { .. }
                | PreTokStage::DigitsUpTo3
                | PreTokStage::RightGroupDecimal { .. } => {
                    digits_isolated = true;
                }
                PreTokStage::LeadingDecimalMod3 | PreTokStage::LeadingDecimal3 => {
                    if !digits_isolated {
                        all_stages_nl_or_gpt2 = false;
                    }
                }
                PreTokStage::NonAsciiRun => {}
                // A literal without `\n` (or an isolated `"\n"` literal) never crosses a `\n` seam,
                // though it disables inline space seams (e.g. Nemotron-Parse-2.0 / 3.5-Parse).
                PreTokStage::Literal { marker, removed } => {
                    if marker == "\n" && !*removed {
                        has_isolated_nl_literal = true;
                        has_literal_stage = true;
                    } else if !marker.contains('\n') {
                        has_literal_stage = true;
                    } else {
                        all_stages_nl_or_gpt2 = false;
                    }
                }
            }
        }
        let stages_nl_safe = all_stages_nl_or_gpt2 && has_nl_safe_split && !has_gpt2_split;
        let stages_inline_safe = stages_nl_safe && !has_space_bridged && !has_literal_stage;
        let stages_gpt2_safe = all_stages_nl_or_gpt2 && has_gpt2_split;
        // Pure flag-free `\n`-runs (`\n`, `\n\n`, ..., e.g. EXAONE-4.5 / K-EXAONE) never cross a
        // `\n | non-\n` cut, so they remain safe for newline-delimited parallelism.
        let is_nl_blocking = |s: &str, fl: AddedFlags| -> bool {
            fl.lstrip
                || fl.rstrip
                || fl.single_word
                || (s.contains('\n') && !s.bytes().all(|b| b == b'\n'))
        };
        let added_no_nl_or_flags = raw_entries
            .iter()
            .chain(norm_entries.iter())
            .all(|&(s, fl)| !is_nl_blocking(s, fl));
        let added_nl_safe = matches!(
            normalization,
            Normalization::Identity | Normalization::Nfc | Normalization::RetrievalUnescape
        ) && added_no_nl_or_flags;
        let added_nfkc_nl_safe = normalization == Normalization::Nfkc && added_no_nl_or_flags;
        let added_nl_lstrip_barrier = !added_nl_safe
            && stages_nl_safe
            && matches!(
                normalization,
                Normalization::Identity | Normalization::Nfc | Normalization::RetrievalUnescape
            )
            && norm_entries.is_empty()
            && raw_entries.iter().any(|&(s, _)| s == "\n")
            && raw_entries.iter().all(|&(s, fl)| {
                !fl.rstrip
                    && !fl.single_word
                    && (!s.contains('\n') || s.bytes().all(|b| b == b'\n'))
            });
        let added_blocking_raw = if !added_no_nl_or_flags {
            let blocking: Vec<(&str, AddedFlags)> = raw_entries
                .iter()
                .copied()
                .filter(|&(s, fl)| is_nl_blocking(s, fl))
                .collect();
            AddedMatcher::build(&blocking)?
        } else {
            None
        };
        let added_blocking_norm = if !added_no_nl_or_flags {
            let blocking: Vec<(&str, AddedFlags)> = norm_entries
                .iter()
                .copied()
                .filter(|&(s, fl)| is_nl_blocking(s, fl))
                .collect();
            AddedMatcher::build(&blocking)?
        } else {
            None
        };
        let added_blocking_norm_flag_free = !added_no_nl_or_flags
            && added_blocking_raw.is_none()
            && added_blocking_norm.is_some()
            && norm_entries
                .iter()
                .filter(|&&(s, fl)| is_nl_blocking(s, fl))
                .all(|&(_, fl)| !fl.lstrip && !fl.rstrip && !fl.single_word);
        let blocking_max_len = raw_entries
            .iter()
            .chain(norm_entries.iter())
            .filter(|&&(s, fl)| is_nl_blocking(s, fl))
            .map(|&(s, _)| s.len())
            .max()
            .unwrap_or(0);
        // Pure >=2-space runs (`"  "`, ..., `" "*31`) can never overlap an isolated single-space
        // seam (`<non-ws> | ' ' <non-ws>`) or a JSON quote seam (`alpha | '"' [,:\}\]]`), so only
        // quote-bearing or mixed/single-space added tokens block inline seams.
        let is_inline_blocking = |s: &str| -> bool {
            s.contains('"') || (s.contains(' ') && !(s.len() >= 2 && s.bytes().all(|b| b == b' ')))
        };
        let norm_no_space_or_quote = norm_entries.iter().all(|(s, _)| !is_inline_blocking(s));
        let added_no_space_or_quote =
            norm_no_space_or_quote && raw_entries.iter().all(|(s, _)| !is_inline_blocking(s));
        let added_inline_safe = added_nl_safe && stages_inline_safe && added_no_space_or_quote;
        let mut inline_space_cross_prev = [0u64; 2];
        if added_nl_safe && norm_no_space_or_quote {
            for &(s, _) in &raw_entries {
                let b = s.as_bytes();
                for i in 1..b.len() {
                    if b[i] == b' ' {
                        let p = b[i - 1];
                        if p < 128 && p != b' ' {
                            inline_space_cross_prev[(p >> 6) as usize] |= 1u64 << (p & 63);
                        }
                    }
                }
            }
        }
        let any_cross_punct_digit = (0u8..128).any(|p| {
            ((p.is_ascii_punctuation() && p != b'\'') || p.is_ascii_digit())
                && ((inline_space_cross_prev[(p >> 6) as usize] >> (p & 63)) & 1) != 0
        });
        let any_cross_alpha = (b'A'..=b'Z')
            .chain(b'a'..=b'z')
            .any(|p| ((inline_space_cross_prev[(p >> 6) as usize] >> (p & 63)) & 1) != 0);
        let inline_space_static_safe = added_nl_safe
            && stages_inline_safe
            && norm_no_space_or_quote
            && !any_cross_alpha
            && !any_cross_punct_digit;
        let punct_space_static_safe = added_nl_safe
            && stages_nl_safe
            && !has_literal_stage
            && norm_no_space_or_quote
            && !any_cross_punct_digit;
        let (added_blocking_inline_raw, blocking_inline_max_len) = if added_nl_safe
            && stages_nl_safe
            && !has_literal_stage
            && !added_no_space_or_quote
            && norm_no_space_or_quote
        {
            let blocking: Vec<(&str, AddedFlags)> = raw_entries
                .iter()
                .copied()
                .filter(|&(s, _)| is_inline_blocking(s))
                .collect();
            let max_len = blocking.iter().map(|&(s, _)| s.len()).max().unwrap_or(0);
            (AddedMatcher::build(&blocking)?, max_len)
        } else {
            (None, 0)
        };
        let added_single_space_safe = raw_entries
            .iter()
            .chain(norm_entries.iter())
            .all(|(s, _)| !s.contains(' ') || (s.len() >= 2 && s.bytes().all(|b| b == b' ')));
        let has_strip_added = raw_entries
            .iter()
            .chain(norm_entries.iter())
            .any(|(_, fl)| fl.lstrip || fl.rstrip);
        let stages_can_erase = sparse_bytes
            || stages.iter().any(|s| {
                matches!(
                    s,
                    PreTokStage::Literal { removed: true, .. }
                        | PreTokStage::Split {
                            isolated_gaps: false,
                            ..
                        }
                )
            });
        let max_token_bytes = if !has_strip_added
            && !stages_can_erase
            && matches!(normalization, Normalization::Identity | Normalization::Nfc)
        {
            // Every char in a GPT-2 ByteLevel vocab key maps 1:1 to a single raw byte.
            let max_vocab = vocab
                .iter()
                .map(|(k, _)| k.chars().count() as u64)
                .max()
                .unwrap_or(1);
            let max_raw = raw_entries
                .iter()
                .map(|(s, _)| s.len() as u64)
                .max()
                .unwrap_or(0);
            let max_norm = norm_entries
                .iter()
                .map(|(s, _)| s.len() as u64)
                .max()
                .unwrap_or(0);
            // NFC canonical composition shrinks UTF-8 byte length by at most 3x across all Unicode.
            let norm_mult = if normalization == Normalization::Nfc {
                3u64
            } else {
                1u64
            };
            Some(
                max_vocab
                    .max(max_norm)
                    .max(1)
                    .saturating_mul(norm_mult)
                    .max(max_raw),
            )
        } else {
            None
        };
        Ok(Some(Some(Self {
            byte_ids,
            sparse_bytes,
            ignore_merges,
            merges,
            ascii_pairs,
            whole_vocab,
            added_raw,
            added_normalized,
            stages,
            marker_lookahead,
            normalization,
            stages_nl_safe,
            stages_gpt2_safe,
            added_no_nl_or_flags,
            added_nl_safe,
            added_nfkc_nl_safe,
            added_inline_safe,
            added_no_space_or_quote,
            added_single_space_safe,
            added_blocking_raw,
            added_blocking_norm,
            blocking_max_len,
            added_blocking_inline_raw,
            blocking_inline_max_len,
            inline_space_cross_prev,
            inline_space_static_safe,
            punct_space_static_safe,
            stages_inline_safe,
            has_literal_stage,
            has_isolated_nl_literal,
            added_nl_lstrip_barrier,
            added_blocking_norm_flag_free,
            max_token_bytes,
        })))
    }

    /// Return contiguous UTF-8 byte ranges for every token when normalization preserves input bytes.
    pub(crate) fn token_spans(&self, text: &str) -> Option<Vec<std::ops::Range<usize>>> {
        let mut out = Vec::with_capacity(text.len() / 3 + 4);
        self.token_spans_into(text, &mut out).then_some(out)
    }

    pub(crate) fn token_spans_into(
        &self,
        text: &str,
        out: &mut Vec<std::ops::Range<usize>>,
    ) -> bool {
        self.token_spans_with_base(text, 0, out)
    }

    #[inline]
    pub(crate) fn supports_token_spans_for(&self, text: &str) -> bool {
        !self.may_drop_bytes(text) && self.normalization.preserves_unicode(text)
    }

    pub(crate) fn token_spans_with_base(
        &self,
        text: &str,
        base: usize,
        out: &mut Vec<std::ops::Range<usize>>,
    ) -> bool {
        out.clear();
        if self.may_drop_bytes(text) || !self.normalization.preserves_unicode(text) {
            return false;
        }
        if text.is_empty() {
            return true;
        }
        let bytes = text.as_bytes();
        SpanCache::with_for_len(bytes.len(), |mut cache| {
            self.visit_raw_and_norm(text, |is_added, start, end| {
                if is_added {
                    out.push(base + start..base + end);
                } else {
                    let seg = &text[start..end];
                    visit_stages(&self.stages, seg, start, &mut |s, e| {
                        self.piece_spans_cached(base + s, &bytes[s..e], cache.as_deref_mut(), out);
                        true
                    });
                }
                true
            });
        });
        true
    }

    #[inline]
    pub(crate) fn is_byte_bounded(&self) -> bool {
        self.normalization == Normalization::Identity
    }

    #[inline]
    pub(crate) fn max_token_bytes(&self) -> Option<u64> {
        self.max_token_bytes
    }

    pub(crate) fn can_erase_input(&self) -> bool {
        self.sparse_bytes
            || self.normalization == Normalization::LineEndsThenNfc
            || self.stages.iter().any(|s| {
                matches!(
                    s,
                    PreTokStage::Split {
                        isolated_gaps: false,
                        ..
                    } | PreTokStage::Literal { removed: true, .. }
                )
            })
    }

    fn may_drop_bytes(&self, text: &str) -> bool {
        (self.normalization == Normalization::LineEndsThenNfc && text.contains('\n'))
            || (self.sparse_bytes && text.bytes().any(|b| self.byte_ids[b as usize] == u32::MAX))
    }

    /// Single-pass prefix hint for `budget` tokens. Checks NFC incrementally only on visited
    /// prefix pieces so non-ASCII NFC models (e.g. Qwen 2.5/3) stay O(budget) instead of O(N).
    pub(crate) fn budget_prefix_hint(&self, text: &str, budget: u64) -> Option<crate::PrefixHint> {
        if self.may_drop_bytes(text) {
            return None;
        }
        if text.is_empty() {
            return Some(crate::PrefixHint::Fits(0));
        }
        // A Removed splitter may omit every input character. Visit the
        // emitted pieces even at zero budget unless the caller ruled this out.
        let bytes = text.as_bytes();
        let mut tokens = 0u64;
        let mut hint = None;
        let mut visited = text.len();
        self.visit_raw_and_norm(text, |is_added, start, end| {
            if is_added {
                if tokens < budget {
                    tokens += 1;
                    true
                } else {
                    visited = end;
                    hint = Some(crate::PrefixHint::Exceeded {
                        cut: start,
                        tokens_at_cut: None,
                    });
                    false
                }
            } else {
                let seg = &text[start..end];
                let mut cont = true;
                visit_stages(&self.stages, seg, start, &mut |s, e| {
                    let piece = &bytes[s..e];
                    let rem = budget - tokens;
                    let max_eager = usize::try_from(rem.saturating_mul(16))
                        .unwrap_or(usize::MAX)
                        .max(4096);
                    if piece.len() > max_eager {
                        visited = s;
                        hint = Some(crate::PrefixHint::Aborted {
                            cut: s,
                            tokens_at_cut: None,
                        });
                        cont = false;
                        return false;
                    }
                    let pt = self.count_piece(piece) as u64;
                    if tokens + pt <= budget {
                        tokens += pt;
                        true
                    } else {
                        visited = e;
                        cont = false;
                        let cut = if rem == 0 {
                            s
                        } else {
                            let mut spans = Vec::with_capacity(pt as usize);
                            self.piece_spans(s, piece, &mut spans);
                            text.floor_char_boundary(spans[rem as usize - 1].end)
                        };
                        hint = Some(crate::PrefixHint::Exceeded {
                            cut,
                            tokens_at_cut: None,
                        });
                        false
                    }
                });
                cont
            }
        });
        // NFC and NFKC can compose across regex pieces. Validate the
        // complete visited prefix once, including the piece proving overflow.
        // A following non-starter or possible composition partner (including
        // Hangul Jamo) makes the boundary uncertain. Use the normalizing path
        // then, without imposing a fixed look-behind limit on combining marks.
        if !self.is_byte_bounded() {
            // Even a later rewrite can complete a marker before the cut.
            let visited = text.ceil_char_boundary(
                visited
                    .saturating_add(self.marker_lookahead)
                    .min(text.len()),
            );
            let prefix = &text[..visited];
            if !self.normalization.preserves_unicode(prefix) {
                return None;
            }
            if self.normalization == Normalization::Nfkc {
                // NFKC can expand spacing scalars (e.g. U+00A8 -> " \u{0308}", U+00B4 -> " \u{0301}")
                // into leading ASCII spaces, altering lookahead splits like `\s+(?!\S)` across
                // trailing ASCII whitespace (and likewise digit/contraction lookaheads).
                let tail = &text[visited..];
                if !tail.is_empty() {
                    let ws_len = tail
                        .bytes()
                        .take(65)
                        .take_while(|b| b.is_ascii_whitespace() || *b == 0x0b)
                        .count();
                    if ws_len > 64 {
                        return None;
                    }
                    let after_ws = &tail[ws_len..];
                    let has_custom_regex = self.stages.iter().any(|s| {
                        matches!(
                            s,
                            PreTokStage::Split {
                                fast_ascii: AsciiFastPath::None,
                                ..
                            }
                        )
                    });
                    if has_custom_regex && !after_ws.is_ascii() {
                        return None;
                    }
                    let has_digit_lookahead = self.stages.iter().any(|s| {
                        matches!(
                            s,
                            PreTokStage::RightGroupDecimal { .. }
                                | PreTokStage::LeadingDecimalMod3
                                | PreTokStage::LeadingDecimal3
                        )
                    });
                    let digit_len = if has_digit_lookahead {
                        after_ws
                            .bytes()
                            .take(65)
                            .take_while(u8::is_ascii_digit)
                            .count()
                    } else {
                        0
                    };
                    if digit_len > 64 {
                        return None;
                    }
                    if after_ws[digit_len..].chars().take(2).any(|c| !c.is_ascii()) {
                        return None;
                    }
                }
            } else if let Some(next) = text[visited..].chars().next()
                && !next.is_ascii()
                && ((self.normalization == Normalization::RetrievalUnescape && next == '\u{200c}')
                    || unicode_normalization_alignments::char::canonical_combining_class(next) != 0
                    || is_nfc_quick(std::iter::once(next)) != IsNormalized::Yes)
            {
                return None;
            }
        }
        Some(hint.unwrap_or(crate::PrefixHint::Fits(tokens)))
    }

    /// Visit added-token and ordinary segments when normalization preserves `text`.
    fn visit_raw_and_norm(&self, text: &str, mut f: impl FnMut(bool, usize, usize) -> bool) {
        match (&self.added_raw, &self.added_normalized) {
            (None, None) => {
                f(false, 0, text.len());
            }
            (Some(raw), None) => raw.for_each_part(text, f),
            (None, Some(norm)) => norm.for_each_part(text, f),
            (Some(raw), Some(norm)) => {
                raw.for_each_part(text, |is_added, s, e| {
                    if is_added {
                        f(true, s, e)
                    } else {
                        let mut cont = true;
                        norm.for_each_part(&text[s..e], |ia2, s2, e2| {
                            cont = f(ia2, s + s2, s + e2);
                            cont
                        });
                        cont
                    }
                });
            }
        }
    }

    // The verified whole-token set excludes pairs unless ignore_merges is enabled.
    #[inline(always)]
    fn has_pair_merge(&self, b0: u8, b1: u8) -> bool {
        if (b0 | b1) < 128 {
            return self.ascii_pairs[((b0 as usize) << 7) | (b1 as usize)].0 != u32::MAX;
        }
        let a = self.byte_ids[b0 as usize];
        let b = self.byte_ids[b1 as usize];
        self.merges.get(a, b).is_some()
    }

    #[inline(always)]
    fn merges_pair(&self, bytes: &[u8]) -> bool {
        debug_assert_eq!(bytes.len(), 2);
        self.has_pair_merge(bytes[0], bytes[1])
            || (self.ignore_merges && self.whole_vocab.as_ref().is_some_and(|w| w.contains(bytes)))
    }

    #[inline(always)]
    fn piece_spans(&self, base: usize, bytes: &[u8], out: &mut Vec<std::ops::Range<usize>>) {
        self.piece_spans_cached(base, bytes, None, out);
    }

    #[inline(always)]
    fn piece_spans_cached<'a>(
        &self,
        base: usize,
        bytes: &'a [u8],
        cache: Option<&mut SpanCache<'a>>,
        out: &mut Vec<std::ops::Range<usize>>,
    ) {
        let n = bytes.len();
        if n == 0 {
            return;
        }
        if n == 1 {
            out.push(base..base + 1);
            return;
        }
        if n == 2 {
            if self.merges_pair(bytes) {
                out.push(base..base + 2);
            } else {
                out.push(base..base + 1);
                out.push(base + 1..base + 2);
            }
            return;
        }
        if self.whole_vocab.as_ref().is_some_and(|w| w.contains(bytes)) {
            out.push(base..base + n);
            return;
        }
        if let Some(cache) = cache {
            cache.emit(base, bytes, out, |b, p, o| {
                self.piece_spans_uncached(b, p, o);
            });
        } else {
            self.piece_spans_uncached(base, bytes, out);
        }
    }

    #[inline]
    fn piece_spans_uncached(
        &self,
        base: usize,
        bytes: &[u8],
        out: &mut Vec<std::ops::Range<usize>>,
    ) {
        if bytes.len() <= SMALL_PIECE_MAX_BYTES {
            piece_spans_small(
                &self.byte_ids,
                &self.merges,
                &self.ascii_pairs,
                base,
                bytes,
                out,
            );
        } else {
            merge_large_bytes_spans(
                &self.byte_ids,
                &self.merges,
                &self.ascii_pairs,
                base,
                bytes,
                out,
            );
        }
    }

    #[inline]
    pub(crate) fn can_nl_split(&self) -> bool {
        self.stages_nl_safe && self.added_nl_safe
    }

    /// True when an `NFKC` model (e.g. EXAONE-3.5) supports 4-ASCII-byte `\n` seams where
    /// NFKC normalization is identity on both sides.
    #[inline]
    pub(crate) fn can_nfkc_nl_split(&self) -> bool {
        (self.stages_nl_safe || self.stages_gpt2_safe) && self.added_nfkc_nl_safe
    }

    #[inline]
    pub(crate) fn can_nfkc_single_space_split(&self) -> bool {
        !self.has_literal_stage
            && (self.stages_gpt2_safe || self.stages_inline_safe)
            && self.added_single_space_safe
    }

    #[inline]
    pub(crate) fn can_nl_lstrip_barrier_split(&self) -> bool {
        self.added_nl_lstrip_barrier
    }

    #[inline]
    pub(crate) fn has_isolated_nl_literal(&self) -> bool {
        self.has_isolated_nl_literal
    }

    /// True when an `NFKC` model (e.g. `Nemotron-3.5-Parse`) has only a small set of flag-free
    /// normalized `\n`-blocking tokens, allowing safe 4-ASCII-byte `\n` cuts whenever a tiny
    /// local pure-ASCII window around the seam contains none of those tokens.
    #[inline]
    pub(crate) fn is_nfkc_nl_local_safe(&self) -> bool {
        self.normalization == Normalization::Nfkc
            && (self.stages_nl_safe || self.stages_gpt2_safe)
            && self.added_blocking_norm_flag_free
            && self.blocking_max_len > 0
            && self.blocking_max_len <= 64
    }

    #[inline]
    pub(crate) fn can_nfkc_nl_split_local(&self, window: &str) -> bool {
        self.is_nfkc_nl_local_safe()
            && window.is_ascii()
            && self
                .added_blocking_norm
                .as_ref()
                .is_none_or(|m| !m.has_any_match(window))
    }

    #[inline]
    pub(crate) fn stages_nl_safe(&self) -> bool {
        self.stages_nl_safe
    }

    #[inline]
    pub(crate) fn can_inline_split_runtime(&self) -> bool {
        self.stages_inline_safe
            && self.added_no_space_or_quote
            && matches!(
                self.normalization,
                Normalization::Identity | Normalization::Nfc | Normalization::RetrievalUnescape
            )
    }

    /// True when `LineEndsThenNfc` can safely cut at inline single-space seams (`non-ws | ' ' | non-ws`):
    /// neither side starts or ends with `\n`, so `trim_end_matches('\n')` and internal `\n\n`
    /// collapsing stay 100% identical across the split.
    #[inline]
    pub(crate) fn can_line_ends_inline_split(&self) -> bool {
        self.normalization == Normalization::LineEndsThenNfc
            && self.stages_inline_safe
            && self.added_no_nl_or_flags
            && self.added_single_space_safe
    }

    #[inline]
    pub(crate) fn is_gpt2_safe(&self) -> bool {
        self.stages_gpt2_safe
            && matches!(
                self.normalization,
                Normalization::Identity | Normalization::Nfc | Normalization::RetrievalUnescape
            )
    }

    #[inline]
    pub(crate) fn can_gpt2_nl_split(&self) -> bool {
        self.is_gpt2_safe() && self.added_nl_safe
    }

    /// True when newline splits (isolated `\n` for `Gpt2ByteLevel`) are safe inside `text`
    /// (either statically, or dynamically because no blocking added token matches anywhere in `text`).
    #[inline]
    pub(crate) fn can_nl_split_in(&self, text: &str) -> bool {
        if self.added_nl_lstrip_barrier || self.is_nfkc_nl_local_safe() {
            return true;
        }
        if self.added_nfkc_nl_safe && (self.stages_nl_safe || self.stages_gpt2_safe) {
            return true;
        }
        if !(self.stages_nl_safe || self.stages_gpt2_safe)
            || !matches!(
                self.normalization,
                Normalization::Identity | Normalization::Nfc | Normalization::RetrievalUnescape
            )
        {
            return false;
        }
        self.added_nl_safe
            || (self
                .added_blocking_raw
                .as_ref()
                .is_none_or(|m| !m.has_any_match(text))
                && self.added_blocking_norm.as_ref().is_none_or(|m| {
                    (self.normalization == Normalization::Identity || text.is_ascii())
                        && !m.has_any_match(text)
                }))
    }

    /// True when no normalized blocking tokens exist and `window` around a `\n | non-ws` seam
    /// contains no raw blocking token literal.
    #[inline]
    pub(crate) fn can_nl_split_local_raw(&self, window: &str) -> bool {
        (self.stages_nl_safe || self.stages_gpt2_safe)
            && matches!(
                self.normalization,
                Normalization::Identity | Normalization::Nfc | Normalization::RetrievalUnescape
            )
            && self.added_blocking_norm.is_none()
            && self
                .added_blocking_raw
                .as_ref()
                .is_none_or(|m| !m.has_any_match(window))
    }

    #[inline]
    pub(crate) fn blocking_max_len(&self) -> usize {
        self.blocking_max_len
    }

    #[inline]
    pub(crate) fn stages_inline_safe(&self) -> bool {
        self.stages_inline_safe
    }

    /// True when all single-space seams (`alnum/punct | ' '`) are statically zero-crossing.
    #[inline]
    pub(crate) fn can_inline_space_split(&self) -> bool {
        self.inline_space_static_safe
    }

    /// True when punct/digit space seams are statically zero-crossing even on space-bridged
    /// SuperBPE models (`EXAONE-4.5`, `K-EXAONE`, `Motif-3`).
    #[inline]
    pub(crate) fn can_punct_space_split(&self) -> bool {
        self.punct_space_static_safe
    }

    /// True when any flag-free raw added token contains `[prev, b' ']` (requiring local window check).
    #[inline]
    pub(crate) fn inline_space_crosses_prev(&self, prev: u8) -> bool {
        prev >= 128
            || ((self.inline_space_cross_prev[(prev >> 6) as usize] >> (prev & 63)) & 1) != 0
    }

    #[cfg(any(test, feature = "parallel"))]
    #[inline]
    pub(crate) fn can_inline_split(&self) -> bool {
        self.stages_inline_safe && self.added_inline_safe
    }

    /// True when inline space/JSON seams are safe inside `text` (either statically, or dynamically
    /// because no space/quote-bearing raw added token appears anywhere in `text`).
    #[inline]
    pub(crate) fn can_inline_split_in(&self, text: &str) -> bool {
        self.stages_inline_safe
            && (self.added_inline_safe
                || self
                    .added_blocking_inline_raw
                    .as_ref()
                    .is_some_and(|m| !m.has_any_match(text)))
    }

    /// True when `window` around an inline space seam contains no space/quote-bearing raw added
    /// token (valid only when `added_blocking_inline_raw` is present, which guarantees all
    /// blocking inline tokens are flag-free raw literals and `norm_entries` have no `' '`/`'"'`).
    #[inline]
    pub(crate) fn can_inline_split_local_raw(&self, window: &str) -> bool {
        self.added_blocking_inline_raw
            .as_ref()
            .is_some_and(|m| !m.has_any_match(window))
    }

    #[inline]
    pub(crate) fn blocking_inline_max_len(&self) -> usize {
        self.blocking_inline_max_len
    }

    #[inline]
    pub(crate) fn can_gpt2_single_space_split(&self) -> bool {
        !self.has_literal_stage && self.added_single_space_safe
    }

    /// Count tokens matching `tokenizers::Tokenizer::encode_fast(text, false).len()`.
    pub(crate) fn count(&self, text: &str) -> u64 {
        if text.is_empty() {
            return 0;
        }
        #[cfg(feature = "parallel")]
        if self.added_nl_lstrip_barrier
            && let Some(_permit) = crate::backends::split_permit(text.len())
        {
            let splits = crate::backends::find_parallel_splits(
                text,
                crate::backends::PARALLEL_MIN_CHUNK_BYTES,
                |bytes, start, limit| {
                    let lim = limit.min(bytes.len().saturating_sub(1));
                    let mut pos = start.max(1);
                    while pos < lim {
                        let Some(rel) = memchr::memchr(b'\n', &bytes[pos - 1..lim - 1]) else {
                            break;
                        };
                        let cut = pos + rel;
                        let next = bytes[cut];
                        if next < 0x80 && !matches!(next, b'\n' | b'\r' | b'/') {
                            return Some(cut);
                        }
                        pos = cut + 1;
                    }
                    None
                },
            );
            if splits.len() >= 3 {
                use rayon::prelude::*;
                return (0..splits.len() - 1)
                    .into_par_iter()
                    .map(|i| self.count_serial(&text[splits[i]..splits[i + 1]], false))
                    .sum();
            }
        }
        #[cfg(feature = "parallel")]
        if (self.stages_nl_safe || self.stages_gpt2_safe)
            && matches!(
                self.normalization,
                Normalization::Identity
                    | Normalization::Nfc
                    | Normalization::Nfkc
                    | Normalization::RetrievalUnescape
            )
            && let Some(_permit) = crate::backends::split_permit(text.len())
        {
            let static_ok = self.added_nl_safe || self.added_nfkc_nl_safe;
            // When only a few flagged/mixed-newline tokens (e.g. `[MASK]` with `lstrip` on
            // ModernBERT / Granite-small) blocked static parallelism, check only those literals.
            let runtime_no_blocking = !static_ok
                && self
                    .added_blocking_raw
                    .as_ref()
                    .is_none_or(|m| !m.has_any_match(text))
                && self.added_blocking_norm.as_ref().is_none_or(|m| {
                    (self.normalization == Normalization::Identity || text.is_ascii())
                        && !m.has_any_match(text)
                });
            if static_ok || runtime_no_blocking {
                use rayon::prelude::*;
                let nfkc = self.normalization == Normalization::Nfkc;
                let allow_inline = !self.has_literal_stage
                    && if self.stages_gpt2_safe {
                        self.added_single_space_safe && (!nfkc || self.added_nfkc_nl_safe)
                    } else {
                        !nfkc && self.can_inline_split_in(text)
                    };
                // Prefer newline splits, falling back to inline ASCII/JSON seams when safe.
                let splits = if nfkc && self.has_isolated_nl_literal {
                    crate::backends::find_parallel_splits(
                        text,
                        crate::backends::PARALLEL_MIN_CHUNK_BYTES,
                        |bytes, start, limit| {
                            let lim = limit.min(bytes.len().saturating_sub(1));
                            let mut pos = start.max(2);
                            while pos < lim {
                                let Some(rel) = memchr::memchr(b'\n', &bytes[pos - 1..lim - 1])
                                else {
                                    break;
                                };
                                let cut = pos + rel;
                                let next = bytes[cut];
                                if bytes[cut - 2] < 0x80
                                    && next < 0x80
                                    && !matches!(next, b'\n' | b'\r' | b'/')
                                    && bytes[cut + 1] < 0x80
                                {
                                    return Some(cut);
                                }
                                pos = cut + 1;
                            }
                            None
                        },
                    )
                } else if self.stages_gpt2_safe || nfkc {
                    crate::backends::bpe::find_constrained_bpe_splits(
                        text,
                        crate::backends::PARALLEL_MIN_CHUNK_BYTES,
                        allow_inline,
                        self.stages_gpt2_safe,
                        nfkc,
                    )
                } else {
                    crate::backends::bpe::find_safe_bpe_splits(
                        text,
                        crate::backends::PARALLEL_MIN_CHUNK_BYTES,
                        allow_inline,
                    )
                };
                if splits.len() >= 3 {
                    return (0..splits.len() - 1)
                        .into_par_iter()
                        .map(|i| self.count_serial(&text[splits[i]..splits[i + 1]], false))
                        .sum();
                }
            } else if self.is_nfkc_nl_local_safe() {
                let margin = self.blocking_max_len.saturating_add(2);
                let isolated_nl = self.has_isolated_nl_literal;
                let splits = crate::backends::find_parallel_splits(
                    text,
                    crate::backends::PARALLEL_MIN_CHUNK_BYTES,
                    |bytes, start, limit| {
                        let lim = limit.min(bytes.len().saturating_sub(1));
                        let mut pos = start.max(2);
                        while pos < lim {
                            let Some(rel) = memchr::memchr(b'\n', &bytes[pos - 1..lim - 1]) else {
                                break;
                            };
                            let cut = pos + rel;
                            let prev2 = bytes[cut - 2];
                            let next = bytes[cut];
                            if prev2 < 0x80
                                && (isolated_nl || !crate::backends::bpe::is_ascii_ws(prev2))
                                && next < 0x80
                                && (isolated_nl || !crate::backends::bpe::is_ascii_ws(next))
                                && !matches!(next, b'\n' | b'\r' | b'/')
                                && bytes[cut + 1] < 0x80
                            {
                                let wlo = text.floor_char_boundary(cut.saturating_sub(margin));
                                let whi = text.ceil_char_boundary(
                                    cut.saturating_add(margin).min(bytes.len()),
                                );
                                if self.can_nfkc_nl_split_local(&text[wlo..whi]) {
                                    return Some(cut);
                                }
                            }
                            pos = cut + 1;
                        }
                        None
                    },
                );
                if splits.len() >= 3 {
                    use rayon::prelude::*;
                    return (0..splits.len() - 1)
                        .into_par_iter()
                        .map(|i| self.count_serial(&text[splits[i]..splits[i + 1]], false))
                        .sum();
                }
            }
        }
        self.count_serial(text, true)
    }

    /// Count `text` reusing a caller-owned `MergeCache` across multiple segments from the same
    /// document (used by `estimate_sampled` so 1 KB windows share one warm L1 cache).
    pub(crate) fn count_with_cache<'a>(&self, text: &'a str, cache: &mut MergeCache<'a>) -> u64 {
        if text.is_empty() {
            return 0;
        }
        if self.may_drop_bytes(text) {
            return self.count_serial(text, false);
        }
        let normalizer = self.normalization;
        AddedMatcher::count_with(self.added_raw.as_ref(), text, |seg, _| {
            if seg.is_empty() {
                return 0;
            }
            match normalizer.apply(seg) {
                Cow::Borrowed(norm) => {
                    if norm.is_empty() {
                        return 0;
                    }
                    AddedMatcher::count_with(self.added_normalized.as_ref(), norm, |part, _| {
                        self.count_pretokenized_serial_with_cache(part, Some(cache))
                    })
                }
                Cow::Owned(norm) => {
                    if norm.is_empty() {
                        return 0;
                    }
                    AddedMatcher::count_with(self.added_normalized.as_ref(), &norm, |part, _| {
                        self.count_pretokenized(part, false)
                    })
                }
            }
        })
    }

    fn count_serial(&self, text: &str, allow_parallel: bool) -> u64 {
        self.count_normalized(text, self.normalization, allow_parallel)
    }

    /// Transformers 5.23 overrides OpenEmbed's line-ending replacement with NFC.
    /// Keep the raw tokenizer and all other callers on the pinned normalizer.
    pub(crate) fn count_open_embed_input(&self, text: &str) -> u64 {
        self.count_normalized(text, Normalization::Nfc, true)
    }

    fn count_normalized(&self, text: &str, normalizer: Normalization, allow_parallel: bool) -> u64 {
        // On large single-threaded NFC inputs, split along proven newline/inline seams into
        // ~64 KiB chunks so pure-ASCII chunks stay zero-copy and non-NFC chunks allocate <= 64 KiB.
        const NFC_SERIAL_CHUNK: usize = 65_536;
        if normalizer == Normalization::Nfc && text.len() > NFC_SERIAL_CHUNK && self.can_nl_split()
        {
            let bytes = text.as_bytes();
            let allow_inline = self.can_inline_split_in(text);
            let mut total = 0u64;
            let mut start = 0usize;
            while start < bytes.len() {
                let target = start + NFC_SERIAL_CHUNK;
                let end = if target < bytes.len() {
                    crate::backends::bpe::find_bpe_cut(
                        bytes,
                        target,
                        (target + NFC_SERIAL_CHUNK).min(bytes.len()),
                        allow_inline,
                    )
                    .unwrap_or(bytes.len())
                } else {
                    bytes.len()
                };
                total += self.count_normalized_chunk(&text[start..end], normalizer, allow_parallel);
                start = end;
            }
            return total;
        }
        self.count_normalized_chunk(text, normalizer, allow_parallel)
    }

    fn count_normalized_chunk(
        &self,
        text: &str,
        normalizer: Normalization,
        allow_parallel: bool,
    ) -> u64 {
        // When `added_raw` splits lines or indented runs into short segments (< 4 KiB),
        // hoist one `MergeCache` across all zero-copy `Cow::Borrowed` normalized segments
        // so repeated words/phrases stay cached on ASCII and already-NFC UTF-8 documents alike.
        // Check length before querying Rayon thread count so short slices (< 4 KiB) pay zero TLS cost.
        if text.len() >= MERGE_CACHE_THRESHOLD
            && self.added_raw.is_some()
            && !self.may_drop_bytes(text)
        {
            #[cfg(feature = "parallel")]
            let hoist_cache = !allow_parallel
                || rayon::current_num_threads() <= 1
                || !(self.stages_nl_safe || self.stages_gpt2_safe);
            #[cfg(not(feature = "parallel"))]
            let hoist_cache = true;
            if hoist_cache {
                if matches!(normalizer, Normalization::Identity)
                    && self.added_normalized.is_none()
                    && !self.sparse_bytes
                    && let [
                        PreTokStage::Split {
                            pattern,
                            regex,
                            fast_ascii,
                            isolated_gaps,
                        },
                    ] = self.stages.as_slice()
                {
                    return self.count_added_raw_single_split(
                        text,
                        (pattern.as_str(), regex),
                        *fast_ascii,
                        *isolated_gaps,
                        allow_parallel,
                    );
                }
                return MergeCache::with_for_len(text.len(), |mut cache| {
                    AddedMatcher::count_with(self.added_raw.as_ref(), text, |seg, _| {
                        if seg.is_empty() {
                            return 0;
                        }
                        match normalizer.apply(seg) {
                            Cow::Borrowed(norm) => {
                                if norm.is_empty() {
                                    return 0;
                                }
                                AddedMatcher::count_with(
                                    self.added_normalized.as_ref(),
                                    norm,
                                    |part, _| {
                                        self.count_pretokenized_cached(
                                            part,
                                            allow_parallel,
                                            cache.as_deref_mut(),
                                        )
                                    },
                                )
                            }
                            Cow::Owned(norm) => {
                                if norm.is_empty() {
                                    return 0;
                                }
                                AddedMatcher::count_with(
                                    self.added_normalized.as_ref(),
                                    &norm,
                                    |part, _| self.count_pretokenized(part, allow_parallel),
                                )
                            }
                        }
                    })
                });
            }
        }
        AddedMatcher::count_with(self.added_raw.as_ref(), text, |seg, _| {
            if seg.is_empty() {
                return 0;
            }
            let normalized = normalizer.apply(seg);
            if normalized.is_empty() {
                return 0;
            }
            AddedMatcher::count_with(self.added_normalized.as_ref(), &normalized, |part, _| {
                self.count_pretokenized(part, allow_parallel)
            })
        })
    }

    /// Count tokens treating all added/special tokens as ordinary literal text.
    pub(crate) fn count_ordinary(&self, text: &str) -> u64 {
        if text.is_empty() {
            return 0;
        }
        #[cfg(feature = "parallel")]
        if (self.stages_nl_safe || self.stages_gpt2_safe)
            && matches!(
                self.normalization,
                Normalization::Identity
                    | Normalization::Nfc
                    | Normalization::Nfkc
                    | Normalization::RetrievalUnescape
            )
            && let Some(_permit) = crate::backends::split_permit(text.len())
        {
            use rayon::prelude::*;
            let nfkc = self.normalization == Normalization::Nfkc;
            let allow_inline = !nfkc
                && !self.has_literal_stage
                && (self.stages_inline_safe || self.stages_gpt2_safe);
            let splits = if self.stages_gpt2_safe || nfkc {
                crate::backends::bpe::find_constrained_bpe_splits(
                    text,
                    crate::backends::PARALLEL_MIN_CHUNK_BYTES,
                    allow_inline,
                    self.stages_gpt2_safe,
                    nfkc,
                )
            } else {
                crate::backends::bpe::find_safe_bpe_splits(
                    text,
                    crate::backends::PARALLEL_MIN_CHUNK_BYTES,
                    allow_inline,
                )
            };
            if splits.len() >= 3 {
                return (0..splits.len() - 1)
                    .into_par_iter()
                    .map(|i| {
                        let normalized = self.normalization.apply(&text[splits[i]..splits[i + 1]]);
                        self.count_pretokenized_serial(&normalized)
                    })
                    .sum();
            }
        }
        let normalized = self.normalization.apply(text);
        self.count_pretokenized(&normalized, true)
    }

    fn count_pretokenized(&self, text: &str, allow_parallel: bool) -> u64 {
        if text.is_empty() {
            return 0;
        }
        #[cfg(feature = "parallel")]
        if allow_parallel
            && (self.stages_nl_safe || self.stages_gpt2_safe)
            && let Some(_permit) = crate::backends::split_permit(text.len())
        {
            use rayon::prelude::*;
            // Fires for single-line/minified-JSON inputs, NFKC models, or when added_nl_safe was false.
            let allow_inline =
                !self.has_literal_stage && (self.stages_inline_safe || self.stages_gpt2_safe);
            let splits = if self.stages_gpt2_safe {
                crate::backends::bpe::find_constrained_bpe_splits(
                    text,
                    crate::backends::PARALLEL_MIN_CHUNK_BYTES,
                    allow_inline,
                    true,
                    false,
                )
            } else {
                crate::backends::bpe::find_safe_bpe_splits(
                    text,
                    crate::backends::PARALLEL_MIN_CHUNK_BYTES,
                    allow_inline,
                )
            };
            if splits.len() >= 3 {
                return (0..splits.len() - 1)
                    .into_par_iter()
                    .map(|i| self.count_pretokenized_serial(&text[splits[i]..splits[i + 1]]))
                    .sum();
            }
        }
        let _ = allow_parallel;
        self.count_pretokenized_serial(text)
    }

    fn count_pretokenized_cached<'a>(
        &self,
        text: &'a str,
        allow_parallel: bool,
        cache: Option<&mut MergeCache<'a>>,
    ) -> u64 {
        if let Some(c) = cache {
            return self.count_pretokenized_serial_with_cache(text, Some(c));
        }
        self.count_pretokenized(text, allow_parallel)
    }

    fn count_pretokenized_serial(&self, text: &str) -> u64 {
        MergeCache::with_for_len(text.len(), |cache| {
            self.count_pretokenized_serial_with_cache(text, cache)
        })
    }

    fn count_pretokenized_serial_with_cache<'a>(
        &self,
        text: &'a str,
        mut cache: Option<&mut MergeCache<'a>>,
    ) -> u64 {
        if text.is_empty() {
            return 0;
        }
        // Filter after splitting. A missing byte can separate two pieces,
        // while surviving bytes in the same piece can merge across it.
        if self.sparse_bytes && self.may_drop_bytes(text) {
            let mut retained = Vec::new();
            let mut total = 0;
            visit_stages(&self.stages, text, 0, &mut |start, end| {
                let piece = &text.as_bytes()[start..end];
                // With ignore_merges, the whole piece can be present even
                // when one of its constituent symbols is missing. Check the
                // original bytes exactly once, before omitting such symbols.
                if self.whole_vocab.as_ref().is_some_and(|v| v.contains(piece)) {
                    total += 1;
                    return true;
                }
                retained.clear();
                retained.extend(
                    piece
                        .iter()
                        .copied()
                        .filter(|&b| self.byte_ids[b as usize] != u32::MAX),
                );
                total += match retained.len() {
                    0 | 1 => retained.len(),
                    2..=SMALL_PIECE_MAX_BYTES => self.merge_small(&retained),
                    _ => self.merge_large(&retained),
                } as u64;
                true
            });
            return total;
        }
        // Fast monomorphized single-Split path (covers Llama 3/4, Qwen 2.5/3, GLM, Phi-4, etc.).
        if let [
            PreTokStage::Split {
                pattern,
                regex,
                fast_ascii,
                isolated_gaps,
            },
        ] = self.stages.as_slice()
        {
            let lazy = (pattern.as_str(), regex);
            let min_simd_len = match *fast_ascii {
                AsciiFastPath::Gpt2ByteLevel => 256,
                AsciiFastPath::SplitCase { .. } | AsciiFastPath::LeadingContraction { .. } => 64,
                _ => usize::MAX,
            };
            if super::simd_scan::SimdLevel::is_compiled() && text.len() >= min_simd_len {
                let level = super::simd_scan::SimdLevel::detect();
                if level.is_active() {
                    return self.count_single_split_simd_cached(
                        level,
                        text,
                        lazy,
                        *fast_ascii,
                        *isolated_gaps,
                        cache,
                    );
                }
            }
            return match *fast_ascii {
                AsciiFastPath::SplitCase {
                    contractions: true,
                    digits: DigitMode::UpTo3,
                    slash_after_punct: true,
                    split_han: false,
                } => self.count_scanned_cached(
                    text,
                    lazy,
                    *fast_ascii,
                    *isolated_gaps,
                    o200k_ascii_next_safe,
                    cache,
                ),
                AsciiFastPath::SplitCase {
                    contractions,
                    digits,
                    slash_after_punct,
                    ..
                } => self.count_scanned_cached(
                    text,
                    lazy,
                    *fast_ascii,
                    *isolated_gaps,
                    |s, p| {
                        split_case_ascii_next_safe(s, p, contractions, digits, slash_after_punct)
                    },
                    cache,
                ),
                AsciiFastPath::LeadingContraction {
                    digits: DigitMode::UpTo3,
                    eof_ws_first: false,
                    ..
                } => self.count_scanned_cached(
                    text,
                    lazy,
                    *fast_ascii,
                    *isolated_gaps,
                    |s, p| leading_contraction_ascii_next_safe(s, p, DigitMode::UpTo3, false),
                    cache,
                ),
                AsciiFastPath::LeadingContraction {
                    digits: DigitMode::Single,
                    eof_ws_first: false,
                    ..
                } => self.count_scanned_cached(
                    text,
                    lazy,
                    *fast_ascii,
                    *isolated_gaps,
                    |s, p| leading_contraction_ascii_next_safe(s, p, DigitMode::Single, false),
                    cache,
                ),
                AsciiFastPath::LeadingContraction {
                    digits,
                    eof_ws_first,
                    ..
                } => self.count_scanned_cached(
                    text,
                    lazy,
                    *fast_ascii,
                    *isolated_gaps,
                    |s, p| leading_contraction_ascii_next_safe(s, p, digits, eof_ws_first),
                    cache,
                ),
                AsciiFastPath::Gapped(pattern) => {
                    let mut total = 0;
                    pattern.visit(text, *isolated_gaps, |start, end| {
                        total += self
                            .count_piece_cached(&text.as_bytes()[start..end], cache.as_deref_mut())
                            as u64;
                        true
                    });
                    total
                }
                AsciiFastPath::Gpt2ByteLevel => self.count_scanned_cached(
                    text,
                    lazy,
                    *fast_ascii,
                    *isolated_gaps,
                    gpt2_bytelevel_ascii_next_safe,
                    cache,
                ),
                AsciiFastPath::Exaone45 => self.count_scanned_cached(
                    text,
                    lazy,
                    *fast_ascii,
                    *isolated_gaps,
                    exaone45_ascii_next_safe,
                    cache,
                ),
                AsciiFastPath::Motif3 => self.count_scanned_cached(
                    text,
                    lazy,
                    *fast_ascii,
                    *isolated_gaps,
                    motif3_ascii_next_safe,
                    cache,
                ),
                AsciiFastPath::None => {
                    let compiled = regex.get_or_init(|| {
                        compile_bounded_fancy_regex(pattern).expect("validated split pattern")
                    });
                    self.count_regex_matches(text, compiled, *isolated_gaps)
                }
            };
        }
        self.count_multistage_with_cache(text, cache)
    }

    /// Outlined multi-stage fused fast paths (Command-A, DeepSeek, ERNIE-5.5, Cohere 2026)
    /// split into per-family helpers so each hot loop keeps its own compact register allocation.
    #[inline(never)]
    fn count_multistage_with_cache<'a>(
        &self,
        text: &'a str,
        mut cache: Option<&mut MergeCache<'a>>,
    ) -> u64 {
        if let [
            PreTokStage::Digits {
                individual_digits: true,
            },
            PreTokStage::Split {
                fast_ascii: AsciiFastPath::Gpt2ByteLevel,
                isolated_gaps: true,
                ..
            },
        ] = self.stages.as_slice()
        {
            return self.count_multistage_command_a(text, cache);
        }
        if let [
            stage0,
            PreTokStage::NonAsciiRun,
            PreTokStage::Split {
                fast_ascii: AsciiFastPath::Gapped(GapPattern::DeepSeek),
                isolated_gaps: true,
                ..
            },
        ] = self.stages.as_slice()
            && let Some(single_digits) = match stage0 {
                PreTokStage::DigitsUpTo3 => Some(false),
                PreTokStage::Digits {
                    individual_digits: true,
                } => Some(true),
                _ => None,
            }
        {
            return self.count_multistage_deepseek(text, single_digits, cache);
        }
        if let [
            PreTokStage::Digits {
                individual_digits: false,
            },
            PreTokStage::RightGroupDecimal {
                group,
                require_word_boundary: false,
            },
            PreTokStage::LeadingDecimalMod3,
            PreTokStage::LeadingDecimal3,
            PreTokStage::NonAsciiRun,
            PreTokStage::Split {
                fast_ascii: AsciiFastPath::Gapped(GapPattern::DeepSeek),
                isolated_gaps: true,
                ..
            },
        ] = self.stages.as_slice()
            && *group >= 3
            && group.is_multiple_of(3)
        {
            return self.count_multistage_ernie(text, cache);
        }
        if let [
            PreTokStage::RightGroupDecimal {
                group: 3,
                require_word_boundary: true,
            },
            PreTokStage::Split {
                fast_ascii:
                    AsciiFastPath::SplitCase {
                        contractions: true,
                        digits: DigitMode::UpTo3,
                        slash_after_punct: true,
                        split_han: false,
                    },
                isolated_gaps: true,
                ..
            },
        ] = self.stages.as_slice()
        {
            return self.count_multistage_cohere2026(text, cache);
        }
        let mut total = 0u64;
        visit_stages(&self.stages, text, 0, &mut |s, e| {
            total += self.count_piece_cached(&text.as_bytes()[s..e], cache.as_deref_mut()) as u64;
            true
        });
        total
    }

    /// Hoisted `AddedMatcher` + single-Split fast path for `Identity` + `!sparse_bytes` +
    /// no normalized added tokens (e.g. EXAONE-4.0 indented lines split by `"    "`): dispatches
    /// `fast_ascii` and `SimdLevel` once per document instead of on every short segment.
    #[inline(never)]
    fn count_added_raw_single_split(
        &self,
        text: &str,
        lazy: (&str, &OnceLock<Regex>),
        fast_ascii: AsciiFastPath,
        isolated_gaps: bool,
        allow_parallel: bool,
    ) -> u64 {
        let level = super::simd_scan::SimdLevel::detect_if(text.len() >= 64);
        let simd_active = level.is_active();
        #[inline(always)]
        fn run_with<'a>(
            bpe: &ByteLevelBpe,
            text: &'a str,
            allow_parallel: bool,
            mut count_seg: impl FnMut(&'a str, Option<&mut MergeCache<'a>>) -> u64,
        ) -> u64 {
            MergeCache::with_for_len(text.len(), |mut cache| {
                AddedMatcher::count_with(bpe.added_raw.as_ref(), text, |seg, _| {
                    if seg.is_empty() {
                        return 0;
                    }
                    #[cfg(feature = "parallel")]
                    if allow_parallel && seg.len() >= crate::backends::PARALLEL_MIN_CHUNK_BYTES {
                        return bpe.count_pretokenized_cached(seg, true, cache.as_deref_mut());
                    }
                    let _ = allow_parallel;
                    count_seg(seg, cache.as_deref_mut())
                })
            })
        }
        const SIMD_SPLIT: u8 = 1;
        const SIMD_LEADING: u8 = 2;
        const SIMD_GPT2: u8 = 3;
        match fast_ascii {
            AsciiFastPath::Gpt2ByteLevel => run_with(self, text, allow_parallel, |seg, cache| {
                if simd_active && seg.len() >= 256 {
                    self.count_scanned_simd_cached::<SIMD_GPT2, _>(
                        level,
                        seg,
                        lazy,
                        fast_ascii,
                        isolated_gaps,
                        gpt2_bytelevel_ascii_next_safe,
                        cache,
                    )
                } else {
                    self.count_scanned_cached(
                        seg,
                        lazy,
                        fast_ascii,
                        isolated_gaps,
                        gpt2_bytelevel_ascii_next_safe,
                        cache,
                    )
                }
            }),
            AsciiFastPath::SplitCase {
                contractions: true,
                digits: DigitMode::UpTo3,
                slash_after_punct: true,
                split_han: false,
            } => run_with(self, text, allow_parallel, |seg, cache| {
                if simd_active && seg.len() >= 64 {
                    self.count_scanned_simd_cached::<SIMD_SPLIT, _>(
                        level,
                        seg,
                        lazy,
                        fast_ascii,
                        isolated_gaps,
                        o200k_ascii_next_safe,
                        cache,
                    )
                } else {
                    self.count_scanned_cached(
                        seg,
                        lazy,
                        fast_ascii,
                        isolated_gaps,
                        o200k_ascii_next_safe,
                        cache,
                    )
                }
            }),
            AsciiFastPath::SplitCase {
                contractions,
                digits,
                slash_after_punct,
                ..
            } => run_with(self, text, allow_parallel, |seg, cache| {
                if simd_active && seg.len() >= 64 {
                    self.count_scanned_simd_cached::<SIMD_SPLIT, _>(
                        level,
                        seg,
                        lazy,
                        fast_ascii,
                        isolated_gaps,
                        |s, p| {
                            split_case_ascii_next_safe(
                                s,
                                p,
                                contractions,
                                digits,
                                slash_after_punct,
                            )
                        },
                        cache,
                    )
                } else {
                    self.count_scanned_cached(
                        seg,
                        lazy,
                        fast_ascii,
                        isolated_gaps,
                        |s, p| {
                            split_case_ascii_next_safe(
                                s,
                                p,
                                contractions,
                                digits,
                                slash_after_punct,
                            )
                        },
                        cache,
                    )
                }
            }),
            AsciiFastPath::LeadingContraction {
                digits: DigitMode::UpTo3,
                eof_ws_first: false,
                ..
            } => run_with(self, text, allow_parallel, |seg, cache| {
                if simd_active && seg.len() >= 64 {
                    self.count_scanned_simd_cached::<SIMD_LEADING, _>(
                        level,
                        seg,
                        lazy,
                        fast_ascii,
                        isolated_gaps,
                        |s, p| leading_contraction_ascii_next_safe(s, p, DigitMode::UpTo3, false),
                        cache,
                    )
                } else {
                    self.count_scanned_cached(
                        seg,
                        lazy,
                        fast_ascii,
                        isolated_gaps,
                        |s, p| leading_contraction_ascii_next_safe(s, p, DigitMode::UpTo3, false),
                        cache,
                    )
                }
            }),
            AsciiFastPath::LeadingContraction {
                digits: DigitMode::Single,
                eof_ws_first: false,
                ..
            } => run_with(self, text, allow_parallel, |seg, cache| {
                if simd_active && seg.len() >= 64 {
                    self.count_scanned_simd_cached::<SIMD_LEADING, _>(
                        level,
                        seg,
                        lazy,
                        fast_ascii,
                        isolated_gaps,
                        |s, p| leading_contraction_ascii_next_safe(s, p, DigitMode::Single, false),
                        cache,
                    )
                } else {
                    self.count_scanned_cached(
                        seg,
                        lazy,
                        fast_ascii,
                        isolated_gaps,
                        |s, p| leading_contraction_ascii_next_safe(s, p, DigitMode::Single, false),
                        cache,
                    )
                }
            }),
            AsciiFastPath::Exaone45 => run_with(self, text, allow_parallel, |seg, cache| {
                self.count_scanned_cached(
                    seg,
                    lazy,
                    fast_ascii,
                    isolated_gaps,
                    exaone45_ascii_next_safe,
                    cache,
                )
            }),
            AsciiFastPath::Motif3 => run_with(self, text, allow_parallel, |seg, cache| {
                self.count_scanned_cached(
                    seg,
                    lazy,
                    fast_ascii,
                    isolated_gaps,
                    motif3_ascii_next_safe,
                    cache,
                )
            }),
            _ => run_with(self, text, allow_parallel, |seg, cache| {
                self.count_pretokenized_serial_with_cache(seg, cache)
            }),
        }
    }

    #[inline(never)]
    fn count_multistage_command_a<'a>(
        &self,
        text: &'a str,
        mut cache: Option<&mut MergeCache<'a>>,
    ) -> u64 {
        let level = super::simd_scan::SimdLevel::detect_if(text.len() >= 64);
        let mut total = 0u64;
        visit_ascii_vs_unicode_spans(text, |seg, is_ascii| {
            if !is_ascii {
                visit_stages(&self.stages, seg, 0, &mut |s, e| {
                    total +=
                        self.count_piece_cached(&seg.as_bytes()[s..e], cache.as_deref_mut()) as u64;
                    true
                });
                return;
            }
            let bytes = seg.as_bytes();
            let n = bytes.len();
            let mut i = 0usize;
            while i < n {
                if level.is_active() && i + 64 <= n {
                    use super::simd_scan::{BlockOutcome, SimdEmit, scan_gpt2_block64};
                    if let BlockOutcome::Consumed(consumed) =
                        scan_gpt2_block64(level, bytes, i, true, |ev| {
                            match ev {
                                SimdEmit::Piece(s, e) => {
                                    total += self
                                        .count_piece_cached(&bytes[s..e], cache.as_deref_mut())
                                        as u64;
                                }
                                SimdEmit::DigitRun(s, e) => total += (e - s) as u64,
                            }
                            true
                        })
                    {
                        i += consumed;
                        continue;
                    }
                }
                if bytes[i].is_ascii_digit() {
                    let d_start = i;
                    i += 1;
                    while i < n && bytes[i].is_ascii_digit() {
                        i += 1;
                    }
                    total += (i - d_start) as u64;
                } else {
                    let s_start = i;
                    i += 1;
                    while i < n && !bytes[i].is_ascii_digit() {
                        i += 1;
                    }
                    let sub = &bytes[s_start..i];
                    let mut p = 0usize;
                    while p < sub.len() {
                        let end = gpt2_bytelevel_ascii_next_safe(sub, p)
                            .expect("ASCII non-digit slice always matches GPT-2 scanner");
                        total += self.count_piece_cached(&sub[p..end], cache.as_deref_mut()) as u64;
                        p = end;
                    }
                }
            }
        });
        total
    }

    #[inline(never)]
    fn count_multistage_deepseek<'a>(
        &self,
        text: &'a str,
        single_digits: bool,
        mut cache: Option<&mut MergeCache<'a>>,
    ) -> u64 {
        let level = super::simd_scan::SimdLevel::detect_if(text.len() >= 64);
        let mut total = 0u64;
        visit_ascii_vs_unicode_spans(text, |seg, is_ascii| {
            if !is_ascii {
                visit_stages(&self.stages, seg, 0, &mut |s, e| {
                    total +=
                        self.count_piece_cached(&seg.as_bytes()[s..e], cache.as_deref_mut()) as u64;
                    true
                });
                return;
            }
            let bytes = seg.as_bytes();
            let mut pos = 0usize;
            let mut gap_start = 0usize;
            while pos < bytes.len() {
                if level.is_active()
                    && gap_start == pos
                    && pos + 64 <= bytes.len()
                    && let Some(consumed) = super::simd_scan::scan_deepseek_ascii_block64(
                        level,
                        bytes,
                        pos,
                        single_digits,
                        |ev| match ev {
                            super::simd_scan::SimdEmit::Piece(s, e) => {
                                total += self.count_piece_cached(&bytes[s..e], cache.as_deref_mut())
                                    as u64;
                            }
                            super::simd_scan::SimdEmit::DigitRun(s, e) => {
                                total += (e - s) as u64;
                            }
                        },
                    )
                    && consumed > 0
                {
                    pos += consumed;
                    gap_start = pos;
                    continue;
                }
                if let Some(end) = deepseek_digits_ascii_next(bytes, pos, single_digits) {
                    if gap_start < pos {
                        total += self
                            .count_piece_cached(&bytes[gap_start..pos], cache.as_deref_mut())
                            as u64;
                    }
                    if single_digits && end == pos + 1 && bytes[pos].is_ascii_digit() {
                        let mut d_end = end;
                        while d_end < bytes.len() && bytes[d_end].is_ascii_digit() {
                            d_end += 1;
                        }
                        total += (d_end - pos) as u64;
                        pos = d_end;
                        gap_start = d_end;
                    } else {
                        total +=
                            self.count_piece_cached(&bytes[pos..end], cache.as_deref_mut()) as u64;
                        pos = end;
                        gap_start = end;
                    }
                } else {
                    pos += 1;
                }
            }
            if gap_start < bytes.len() {
                total += self.count_piece_cached(&bytes[gap_start..], cache.as_deref_mut()) as u64;
            }
        });
        total
    }

    #[inline(never)]
    fn count_multistage_ernie<'a>(
        &self,
        text: &'a str,
        mut cache: Option<&mut MergeCache<'a>>,
    ) -> u64 {
        let level = super::simd_scan::SimdLevel::detect_if(text.len() >= 64);
        let mut total = 0u64;
        visit_ascii_vs_unicode_spans(text, |seg, is_ascii| {
            if !is_ascii {
                visit_stages(&self.stages, seg, 0, &mut |s, e| {
                    total +=
                        self.count_piece_cached(&seg.as_bytes()[s..e], cache.as_deref_mut()) as u64;
                    true
                });
                return;
            }
            let bytes = seg.as_bytes();
            let mut i = 0usize;
            let n = bytes.len();
            while i < n {
                if bytes[i].is_ascii_digit() {
                    let start = i;
                    i += 1;
                    while i < n && bytes[i].is_ascii_digit() {
                        i += 1;
                    }
                    let mut cur = start;
                    let mut rem = (i - start - 1) % 3 + 1;
                    while cur < i {
                        let next = cur + rem;
                        total +=
                            self.count_piece_cached(&bytes[cur..next], cache.as_deref_mut()) as u64;
                        cur = next;
                        rem = 3;
                    }
                } else {
                    let start = i;
                    i += 1;
                    while i < n && !bytes[i].is_ascii_digit() {
                        i += 1;
                    }
                    let sub = &bytes[start..i];
                    let mut pos = 0usize;
                    let mut gap_start = 0usize;
                    while pos < sub.len() {
                        if level.is_active()
                            && gap_start == pos
                            && pos + 64 <= sub.len()
                            && let Some(consumed) = super::simd_scan::scan_deepseek_ascii_block64(
                                level,
                                sub,
                                pos,
                                false,
                                |ev| {
                                    if let super::simd_scan::SimdEmit::Piece(s, e) = ev {
                                        total += self
                                            .count_piece_cached(&sub[s..e], cache.as_deref_mut())
                                            as u64;
                                    }
                                },
                            )
                            && consumed > 0
                        {
                            pos += consumed;
                            gap_start = pos;
                            continue;
                        }
                        if let Some(end) = deepseek_digits_ascii_next(sub, pos, false) {
                            if gap_start < pos {
                                total += self
                                    .count_piece_cached(&sub[gap_start..pos], cache.as_deref_mut())
                                    as u64;
                            }
                            total += self.count_piece_cached(&sub[pos..end], cache.as_deref_mut())
                                as u64;
                            pos = end;
                            gap_start = end;
                        } else {
                            pos += 1;
                        }
                    }
                    if gap_start < sub.len() {
                        total +=
                            self.count_piece_cached(&sub[gap_start..], cache.as_deref_mut()) as u64;
                    }
                }
            }
        });
        total
    }

    #[inline(never)]
    fn count_multistage_cohere2026<'a>(
        &self,
        text: &'a str,
        mut cache: Option<&mut MergeCache<'a>>,
    ) -> u64 {
        let level = super::simd_scan::SimdLevel::detect_if(text.len() >= 64);
        let mut total = 0u64;
        visit_ascii_vs_unicode_spans(text, |seg, is_ascii| {
            if !is_ascii {
                visit_stages(&self.stages, seg, 0, &mut |s, e| {
                    total +=
                        self.count_piece_cached(&seg.as_bytes()[s..e], cache.as_deref_mut()) as u64;
                    true
                });
                return;
            }
            visit_cohere_o200k_ascii_pieces(level, seg.as_bytes(), |s, e| {
                total +=
                    self.count_piece_cached(&seg.as_bytes()[s..e], cache.as_deref_mut()) as u64;
            });
        });
        total
    }
}

/// Single-pass fused ASCII splitter for `[RightGroupDecimal(3, wb=true), o200k SplitCase]`,
/// using 64-byte SIMD when active and matching two-stage `visit_stages` on every ASCII input.
#[inline]
fn visit_cohere_o200k_ascii_pieces(
    level: super::simd_scan::SimdLevel,
    bytes: &[u8],
    mut emit: impl FnMut(usize, usize),
) {
    let n = bytes.len();
    let mut pos = 0usize;
    while pos < n {
        if level.is_active()
            && pos + 64 <= n
            && let Some(consumed) =
                super::simd_scan::scan_cohere_split_case_ascii_block64(level, bytes, pos, &mut emit)
            && consumed > 0
        {
            pos += consumed;
            continue;
        }
        let b = bytes[pos];
        if b.is_ascii_digit() {
            let start = pos;
            let mut d_end = pos + 1;
            while d_end < n && bytes[d_end].is_ascii_digit() {
                d_end += 1;
            }
            let word_after =
                d_end < n && (bytes[d_end].is_ascii_alphabetic() || bytes[d_end] == b'_');
            if word_after {
                let mut cur = start;
                while cur < d_end {
                    let next = (cur + 3).min(d_end);
                    emit(cur, next);
                    cur = next;
                }
            } else {
                let mut cur = start;
                let mut rem = (d_end - start - 1) % 3 + 1;
                while cur < d_end {
                    let next = cur + rem;
                    emit(cur, next);
                    cur = next;
                    rem = 3;
                }
            }
            pos = d_end;
        } else if crate::backends::bpe::is_ascii_ws(b) && b != b' ' {
            // Non-space whitespace run: handle `\s*[\r\n]+` or `\s+(?!\S)` before an isolated digit run.
            let end = o200k_ascii_next_safe(bytes, pos).unwrap_or(pos + 1);
            let mut ws_end = pos;
            let mut has_nl = false;
            while ws_end < n && crate::backends::bpe::is_ascii_ws(bytes[ws_end]) {
                has_nl |= matches!(bytes[ws_end], b'\r' | b'\n');
                ws_end += 1;
            }
            let actual_end = if !has_nl && ws_end < n && bytes[ws_end].is_ascii_digit() {
                let mut d_end = ws_end + 1;
                while d_end < n && bytes[d_end].is_ascii_digit() {
                    d_end += 1;
                }
                let word_after =
                    d_end < n && (bytes[d_end].is_ascii_alphabetic() || bytes[d_end] == b'_');
                if !word_after { ws_end } else { end }
            } else {
                end
            };
            emit(pos, actual_end);
            pos = actual_end;
        } else if b == b' '
            && (pos + 1 == n
                || crate::backends::bpe::is_ascii_ws(bytes[pos + 1])
                || bytes[pos + 1].is_ascii_digit())
        {
            let mut ws_end = pos + 1;
            let mut last_nl = None;
            while ws_end < n && crate::backends::bpe::is_ascii_ws(bytes[ws_end]) {
                if matches!(bytes[ws_end], b'\r' | b'\n') {
                    last_nl = Some(ws_end + 1);
                }
                ws_end += 1;
            }
            let actual_end = if let Some(e) = last_nl {
                e
            } else if ws_end == n {
                ws_end
            } else if bytes[ws_end].is_ascii_digit() {
                let mut d_end = ws_end + 1;
                while d_end < n && bytes[d_end].is_ascii_digit() {
                    d_end += 1;
                }
                let word_after =
                    d_end < n && (bytes[d_end].is_ascii_alphabetic() || bytes[d_end] == b'_');
                if !word_after {
                    ws_end
                } else if ws_end - pos >= 2 {
                    ws_end - 1
                } else {
                    ws_end
                }
            } else if ws_end - pos >= 2 {
                ws_end - 1
            } else {
                ws_end
            };
            emit(pos, actual_end);
            pos = actual_end;
        } else {
            let end = o200k_ascii_next_safe(bytes, pos).unwrap_or(pos + 1);
            emit(pos, end);
            pos = end;
        }
    }
}

/// Partition `text` into pure-ASCII spans and minimal non-ASCII spans at proven zero-crossing
/// boundaries (`<non-ws-ASCII>\n<non-ws-ASCII>` or `<non-ws-ASCII> | ' ' | <ASCII-alpha>`) that
/// decouple `Digits`, `RightGroupDecimal`, `NonAsciiRun`, `DeepSeek`, and `Gpt2ByteLevel` stages.
#[inline]
fn visit_ascii_vs_unicode_spans<'a>(text: &'a str, mut on_span: impl FnMut(&'a str, bool)) {
    let bytes = text.as_bytes();
    let n = bytes.len();
    let is_safe_cut = |cut: usize| -> bool {
        if cut < 2 || cut >= n {
            return false;
        }
        let prev = bytes[cut - 1];
        let cur = bytes[cut];
        if prev == b'\n' {
            bytes[cut - 2] < 0x80
                && !crate::backends::bpe::is_ascii_ws(bytes[cut - 2])
                && cur < 0x80
                && !crate::backends::bpe::is_ascii_ws(cur)
                && cur != b'/'
        } else {
            cur == b' '
                && prev < 0x80
                && !crate::backends::bpe::is_ascii_ws(prev)
                && cut + 1 < n
                && bytes[cut + 1].is_ascii_alphabetic()
        }
    };
    let mut pos = 0usize;
    while pos < n {
        let mut scan = pos;
        while scan + 64 <= n && bytes[scan..scan + 64].is_ascii() {
            scan += 64;
        }
        while scan < n && bytes[scan] < 0x80 {
            scan += 1;
        }
        if scan == n {
            on_span(&text[pos..n], true);
            break;
        }
        let mut uni_start = pos;
        let mut back = scan;
        while back > pos {
            if is_safe_cut(back) {
                uni_start = back;
                break;
            }
            back -= 1;
        }
        if uni_start > pos {
            on_span(&text[pos..uni_start], true);
        }
        let mut uni_end = scan + 1;
        while uni_end < n {
            if bytes[uni_end] < 0x80 && is_safe_cut(uni_end) {
                break;
            }
            uni_end += 1;
        }
        on_span(&text[uni_start..uni_end], false);
        pos = uni_end;
    }
}

impl ByteLevelBpe {
    #[inline(never)]
    fn count_single_split_simd_cached<'a>(
        &self,
        level: super::simd_scan::SimdLevel,
        text: &'a str,
        lazy: (&str, &OnceLock<Regex>),
        fast_ascii: AsciiFastPath,
        isolated_gaps: bool,
        cache: Option<&mut MergeCache<'a>>,
    ) -> u64 {
        const SIMD_SPLIT: u8 = 1;
        const SIMD_LEADING: u8 = 2;
        const SIMD_GPT2: u8 = 3;
        match fast_ascii {
            AsciiFastPath::SplitCase {
                contractions: true,
                digits: DigitMode::UpTo3,
                slash_after_punct: true,
                split_han: false,
            } => self.count_scanned_simd_cached::<SIMD_SPLIT, _>(
                level,
                text,
                lazy,
                fast_ascii,
                isolated_gaps,
                o200k_ascii_next_safe,
                cache,
            ),
            AsciiFastPath::SplitCase {
                contractions,
                digits,
                slash_after_punct,
                ..
            } => self.count_scanned_simd_cached::<SIMD_SPLIT, _>(
                level,
                text,
                lazy,
                fast_ascii,
                isolated_gaps,
                |s, p| split_case_ascii_next_safe(s, p, contractions, digits, slash_after_punct),
                cache,
            ),
            AsciiFastPath::LeadingContraction {
                digits: DigitMode::UpTo3,
                eof_ws_first: false,
                ..
            } => self.count_scanned_simd_cached::<SIMD_LEADING, _>(
                level,
                text,
                lazy,
                fast_ascii,
                isolated_gaps,
                |s, p| leading_contraction_ascii_next_safe(s, p, DigitMode::UpTo3, false),
                cache,
            ),
            AsciiFastPath::LeadingContraction {
                digits: DigitMode::Single,
                eof_ws_first: false,
                ..
            } => self.count_scanned_simd_cached::<SIMD_LEADING, _>(
                level,
                text,
                lazy,
                fast_ascii,
                isolated_gaps,
                |s, p| leading_contraction_ascii_next_safe(s, p, DigitMode::Single, false),
                cache,
            ),
            AsciiFastPath::LeadingContraction {
                digits,
                eof_ws_first,
                ..
            } => self.count_scanned_simd_cached::<SIMD_LEADING, _>(
                level,
                text,
                lazy,
                fast_ascii,
                isolated_gaps,
                |s, p| leading_contraction_ascii_next_safe(s, p, digits, eof_ws_first),
                cache,
            ),
            AsciiFastPath::Gpt2ByteLevel => self.count_scanned_simd_cached::<SIMD_GPT2, _>(
                level,
                text,
                lazy,
                fast_ascii,
                isolated_gaps,
                gpt2_bytelevel_ascii_next_safe,
                cache,
            ),
            _ => unreachable!("SIMD gate only dispatches SplitCase, LeadingContraction, or Gpt2"),
        }
    }

    #[inline(always)]
    fn count_scanned_cached<'a, F: Fn(&[u8], usize) -> Option<usize>>(
        &self,
        text: &'a str,
        lazy_regex: (&str, &OnceLock<Regex>),
        fast_ascii: AsciiFastPath,
        isolated_gaps: bool,
        scan: F,
        mut cache: Option<&mut MergeCache<'a>>,
    ) -> u64 {
        let bytes = text.as_bytes();
        let right_group3 = matches!(
            fast_ascii,
            AsciiFastPath::SplitCase {
                digits: DigitMode::RightGroup3,
                ..
            }
        );
        let single_digits = matches!(
            fast_ascii,
            AsciiFastPath::LeadingContraction {
                digits: DigitMode::Single,
                ..
            } | AsciiFastPath::SplitCase {
                digits: DigitMode::Single,
                ..
            } | AsciiFastPath::Exaone45
        );
        let mut digit_run_end = 0usize;
        let mut pos = 0usize;
        let mut total = 0u64;
        let mut backtrack_errors = 0usize;
        while pos < bytes.len() {
            let scanned = if right_group3 {
                scan_right_group3_cached(text, pos, &mut digit_run_end)
            } else {
                None
            }
            .or_else(|| scan(bytes, pos))
            .or_else(|| scan_utf8_fast_path(fast_ascii, text, pos));
            if let Some(mut end) = scanned {
                // Single-number patterns isolate each ASCII digit as one
                // byte. Added tokens and sparse vocabularies have already
                // been handled before this loop.
                if single_digits && end == pos + 1 && bytes[pos].is_ascii_digit() {
                    while end < bytes.len() && bytes[end].is_ascii_digit() {
                        end += 1;
                    }
                    total += (end - pos) as u64;
                } else {
                    total += self.count_piece_cached(&bytes[pos..end], cache.as_deref_mut()) as u64;
                }
                pos = end;
            } else if backtrack_errors >= MAX_REGEX_BACKTRACK_ERRORS {
                let next = text.ceil_char_boundary(pos + 1);
                total += self.count_piece(&bytes[pos..next]) as u64;
                pos = next;
            } else {
                let regex = lazy_regex.1.get_or_init(|| {
                    compile_bounded_fancy_regex(lazy_regex.0)
                        .expect("validated built-in split pattern")
                });
                match regex.find_from_pos(text, pos) {
                    Ok(Some(m)) => {
                        if m.start() > pos && isolated_gaps {
                            total += self.count_piece(&bytes[pos..m.start()]) as u64;
                        }
                        if m.end() > m.start() {
                            total += self.count_piece(&bytes[m.start()..m.end()]) as u64;
                            pos = m.end();
                        } else {
                            let next = text.ceil_char_boundary(pos + 1);
                            if isolated_gaps {
                                total += self.count_piece(&bytes[pos..next]) as u64;
                            }
                            pos = next;
                        }
                    }
                    Ok(None) => {
                        if isolated_gaps {
                            total += self.count_piece(&bytes[pos..]) as u64;
                        }
                        break;
                    }
                    Err(_) => {
                        // Never silently drop remaining document text or spin O(N * backtrack_limit).
                        backtrack_errors += 1;
                        let next = text.ceil_char_boundary(pos + 1);
                        total += self.count_piece(&bytes[pos..next]) as u64;
                        pos = next;
                    }
                }
            }
        }
        total
    }

    /// Outlined SIMD scanner for segments `>= 64` bytes so short `< 64`-byte segments
    /// (e.g. EXAONE-4.0 indented code split by `"    "` added tokens) keep a tiny scalar frame.
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn count_scanned_simd_cached<'a, const SIMD_KIND: u8, F: Fn(&[u8], usize) -> Option<usize>>(
        &self,
        level: super::simd_scan::SimdLevel,
        text: &'a str,
        lazy_regex: (&str, &OnceLock<Regex>),
        fast_ascii: AsciiFastPath,
        isolated_gaps: bool,
        scan: F,
        mut cache: Option<&mut MergeCache<'a>>,
    ) -> u64 {
        let bytes = text.as_bytes();
        let right_group3 = matches!(
            fast_ascii,
            AsciiFastPath::SplitCase {
                digits: DigitMode::RightGroup3,
                ..
            }
        );
        let single_digits = matches!(
            fast_ascii,
            AsciiFastPath::LeadingContraction {
                digits: DigitMode::Single,
                ..
            } | AsciiFastPath::SplitCase {
                digits: DigitMode::Single,
                ..
            } | AsciiFastPath::Exaone45
        );
        let mut digit_run_end = 0usize;
        let mut pos = 0usize;
        let mut total = 0u64;
        let mut backtrack_errors = 0usize;
        let mut simd_resume = 0usize;
        while pos < bytes.len() {
            if pos >= simd_resume
                && pos >= digit_run_end
                && bytes[pos] < 0x80
                && pos + 64 <= bytes.len()
            {
                use super::simd_scan::{
                    BlockOutcome, SimdEmit, scan_gpt2_block64, scan_leading_contraction_block64,
                    scan_split_case_block64, skip_non_ascii_run,
                };
                let outcome = match SIMD_KIND {
                    1 => match fast_ascii {
                        AsciiFastPath::SplitCase {
                            contractions,
                            digits,
                            slash_after_punct,
                            ..
                        } => scan_split_case_block64(
                            level,
                            bytes,
                            pos,
                            contractions,
                            digits,
                            slash_after_punct,
                            |s, e| {
                                total += self.count_piece_cached(&bytes[s..e], cache.as_deref_mut())
                                    as u64;
                                true
                            },
                        ),
                        _ => BlockOutcome::TooShort,
                    },
                    2 => match fast_ascii {
                        AsciiFastPath::LeadingContraction { digits, .. } => {
                            scan_leading_contraction_block64(
                                level,
                                bytes,
                                pos,
                                digits,
                                single_digits,
                                |ev| {
                                    match ev {
                                        SimdEmit::Piece(s, e) => {
                                            total += self.count_piece_cached(
                                                &bytes[s..e],
                                                cache.as_deref_mut(),
                                            )
                                                as u64;
                                        }
                                        SimdEmit::DigitRun(s, e) => total += (e - s) as u64,
                                    }
                                    true
                                },
                            )
                        }
                        _ => BlockOutcome::TooShort,
                    },
                    3 => scan_gpt2_block64(level, bytes, pos, false, |ev| {
                        if let SimdEmit::Piece(s, e) = ev {
                            total +=
                                self.count_piece_cached(&bytes[s..e], cache.as_deref_mut()) as u64;
                        }
                        true
                    }),
                    _ => BlockOutcome::TooShort,
                };
                match outcome {
                    BlockOutcome::Consumed(n) => {
                        pos += n;
                        continue;
                    }
                    BlockOutcome::PartialNonAscii {
                        consumed,
                        non_ascii_off,
                    } => {
                        simd_resume = skip_non_ascii_run(bytes, pos + non_ascii_off);
                        pos += consumed;
                        continue;
                    }
                    BlockOutcome::NonAscii(off) => {
                        simd_resume = skip_non_ascii_run(bytes, pos + off);
                    }
                    BlockOutcome::Stopped | BlockOutcome::LongPiece | BlockOutcome::TooShort => {}
                }
            }
            let scanned = if right_group3 {
                scan_right_group3_cached(text, pos, &mut digit_run_end)
            } else {
                None
            }
            .or_else(|| scan(bytes, pos))
            .or_else(|| scan_utf8_fast_path(fast_ascii, text, pos));
            if let Some(mut end) = scanned {
                if single_digits && end == pos + 1 && bytes[pos].is_ascii_digit() {
                    while end < bytes.len() && bytes[end].is_ascii_digit() {
                        end += 1;
                    }
                    total += (end - pos) as u64;
                } else {
                    total += self.count_piece_cached(&bytes[pos..end], cache.as_deref_mut()) as u64;
                }
                pos = end;
            } else if backtrack_errors >= MAX_REGEX_BACKTRACK_ERRORS {
                let next = text.ceil_char_boundary(pos + 1);
                total += self.count_piece(&bytes[pos..next]) as u64;
                pos = next;
            } else {
                let regex = lazy_regex.1.get_or_init(|| {
                    compile_bounded_fancy_regex(lazy_regex.0)
                        .expect("validated built-in split pattern")
                });
                match regex.find_from_pos(text, pos) {
                    Ok(Some(m)) => {
                        if m.start() > pos && isolated_gaps {
                            total += self.count_piece(&bytes[pos..m.start()]) as u64;
                        }
                        if m.end() > m.start() {
                            total += self.count_piece(&bytes[m.start()..m.end()]) as u64;
                            pos = m.end();
                        } else {
                            let next = text.ceil_char_boundary(pos + 1);
                            if isolated_gaps {
                                total += self.count_piece(&bytes[pos..next]) as u64;
                            }
                            pos = next;
                        }
                    }
                    Ok(None) => {
                        if isolated_gaps {
                            total += self.count_piece(&bytes[pos..]) as u64;
                        }
                        break;
                    }
                    Err(_) => {
                        backtrack_errors += 1;
                        let next = text.ceil_char_boundary(pos + 1);
                        total += self.count_piece(&bytes[pos..next]) as u64;
                        pos = next;
                    }
                }
            }
        }
        total
    }

    fn count_regex_matches(&self, text: &str, regex: &Regex, isolated_gaps: bool) -> u64 {
        let bytes = text.as_bytes();
        let mut pos = 0usize;
        let mut total = 0u64;
        let mut backtrack_errors = 0usize;
        while pos < bytes.len() {
            if backtrack_errors >= MAX_REGEX_BACKTRACK_ERRORS {
                let end = text.floor_char_boundary((pos + 256).min(bytes.len()));
                let next = if end > pos {
                    end
                } else {
                    text.ceil_char_boundary(pos + 1)
                };
                total += self.count_piece(&bytes[pos..next]) as u64;
                pos = next;
                continue;
            }
            match regex.find_from_pos(text, pos) {
                Ok(Some(m)) => {
                    if m.start() > pos && isolated_gaps {
                        total += self.count_piece(&bytes[pos..m.start()]) as u64;
                    }
                    if m.end() > m.start() {
                        total += self.count_piece(&bytes[m.start()..m.end()]) as u64;
                        pos = m.end();
                    } else {
                        let next = text.ceil_char_boundary(pos + 1);
                        if isolated_gaps {
                            total += self.count_piece(&bytes[pos..next]) as u64;
                        }
                        pos = next;
                    }
                }
                Ok(None) => {
                    if isolated_gaps {
                        total += self.count_piece(&bytes[pos..]) as u64;
                    }
                    break;
                }
                Err(_) => {
                    backtrack_errors += 1;
                    let next = text.ceil_char_boundary(pos + 1);
                    total += self.count_piece(&bytes[pos..next]) as u64;
                    pos = next;
                }
            }
        }
        total
    }

    #[inline(always)]
    fn count_piece(&self, bytes: &[u8]) -> usize {
        self.count_piece_cached(bytes, None)
    }

    #[inline(always)]
    fn count_piece_cached<'a>(&self, bytes: &'a [u8], cache: Option<&mut MergeCache<'a>>) -> usize {
        let n = bytes.len();
        if n <= 1 {
            return n;
        }
        if n == 2 {
            return if self.merges_pair(bytes) { 1 } else { 2 };
        }
        if self.whole_vocab.as_ref().is_some_and(|w| w.contains(bytes)) {
            return 1;
        }
        // After whole_vocab misses on a 3-byte piece (non-sparse vocab), no 3-byte merge to 1
        // token exists, so if either adjacent byte pair merges the final count is 2, else 3.
        if n == 3 && !self.sparse_bytes && self.whole_vocab.is_some() {
            return if self.has_pair_merge(bytes[0], bytes[1])
                || self.has_pair_merge(bytes[1], bytes[2])
            {
                2
            } else {
                3
            };
        }
        let merge = || {
            if n <= SMALL_PIECE_MAX_BYTES {
                self.merge_small(bytes)
            } else {
                self.merge_large(bytes)
            }
        };
        if let Some(cache) = cache {
            cache.count(bytes, merge)
        } else {
            merge()
        }
    }

    /// Exact Hugging Face `Word::merge_all` semantics on stack storage (zero heap allocations).
    #[inline]
    fn merge_small(&self, bytes: &[u8]) -> usize {
        merge_small_count(&self.byte_ids, &self.merges, &self.ascii_pairs, bytes)
    }

    /// Heap-based fallback for pieces > 64 bytes, matching `tokenizers::models::bpe::Word::merge_all`.
    fn merge_large(&self, bytes: &[u8]) -> usize {
        merge_large_bytes(&self.byte_ids, &self.merges, &self.ascii_pairs, bytes)
    }
}

const NONE_U8: u8 = u8::MAX;
const DEAD_VER: u8 = u8::MAX;

/// Compact 8-byte doubly linked symbol node for stack-heap BPE merging (`n <= 254`).
/// Since at most `n - 1 <= 253` merges can occur, `ver` never wraps and `ver == DEAD_VER`
/// unambiguously identifies dead nodes.
#[derive(Clone, Copy)]
struct SmallHeapSym {
    id: u32,
    prev: u8,
    next: u8,
    ver: u8,
    _pad: u8,
}

#[inline(always)]
fn pack_small_cand(rank: u32, pos: u8, rpos: u8, lver: u8, rver: u8) -> u64 {
    (u64::from(rank) << 32)
        | (u64::from(pos) << 24)
        | (u64::from(rpos) << 16)
        | (u64::from(lver) << 8)
        | u64::from(rver)
}

#[inline(always)]
fn stack_heap_push<const H: usize>(
    keys: &mut [u64; H],
    mids: &mut [u32; H],
    heap_len: &mut usize,
    key: u64,
    mid: u32,
) {
    let mut i = *heap_len;
    debug_assert!(i < H);
    *heap_len = i + 1;
    while i > 0 {
        let parent = (i - 1) >> 1;
        let pk = keys[parent];
        if pk <= key {
            break;
        }
        keys[i] = pk;
        mids[i] = mids[parent];
        i = parent;
    }
    keys[i] = key;
    mids[i] = mid;
}

#[inline(always)]
fn stack_heap_pop<const H: usize>(
    keys: &mut [u64; H],
    mids: &mut [u32; H],
    heap_len: &mut usize,
) -> Option<(u64, u32)> {
    let len = *heap_len;
    if len == 0 {
        return None;
    }
    let top_key = keys[0];
    let top_mid = mids[0];
    let new_len = len - 1;
    *heap_len = new_len;
    if new_len > 0 {
        let last_key = keys[new_len];
        let last_mid = mids[new_len];
        let mut i = 0usize;
        loop {
            let left = (i << 1) + 1;
            if left >= new_len {
                break;
            }
            let right = left + 1;
            let child = if right < new_len && keys[right] < keys[left] {
                right
            } else {
                left
            };
            if last_key <= keys[child] {
                break;
            }
            keys[i] = keys[child];
            mids[i] = mids[child];
            i = child;
        }
        keys[i] = last_key;
        mids[i] = last_mid;
    }
    Some((top_key, top_mid))
}

#[inline(always)]
fn finish_small_heap<const N: usize, const H: usize>(
    merges: &MergeTable,
    syms: &mut [SmallHeapSym; N],
    keys: &mut [u64; H],
    mids: &mut [u32; H],
    heap_len: &mut usize,
    mut count: usize,
) -> usize {
    while let Some((key, new_id)) = stack_heap_pop(keys, mids, heap_len) {
        let p = ((key >> 24) & 0xFF) as usize;
        let r = ((key >> 16) & 0xFF) as usize;
        let lver = ((key >> 8) & 0xFF) as u8;
        let rver = (key & 0xFF) as u8;
        if syms[p].ver != lver || syms[r].ver != rver {
            continue;
        }
        debug_assert_eq!(syms[p].next as usize, r);
        let new_ver = lver + 1;
        syms[p].id = new_id;
        syms[p].ver = new_ver;
        syms[r].ver = DEAD_VER;
        let after = syms[r].next;
        syms[p].next = after;
        if after != NONE_U8 {
            syms[after as usize].prev = p as u8;
        }
        count -= 1;
        let prev = syms[p].prev;
        if prev != NONE_U8 {
            let prev_sym = syms[prev as usize];
            if let Some((rank, mid)) = merges.get(prev_sym.id, new_id) {
                stack_heap_push(
                    keys,
                    mids,
                    heap_len,
                    pack_small_cand(rank, prev, p as u8, prev_sym.ver, new_ver),
                    mid,
                );
            }
        }
        if after != NONE_U8 {
            let after_sym = syms[after as usize];
            if let Some((rank, mid)) = merges.get(new_id, after_sym.id) {
                stack_heap_push(
                    keys,
                    mids,
                    heap_len,
                    pack_small_cand(rank, p as u8, after, new_ver, after_sym.ver),
                    mid,
                );
            }
        }
    }
    count
}

#[inline(never)]
fn merge_heap_bytes_u8_count<const N: usize, const H: usize>(
    byte_ids: &[u32; 256],
    merges: &MergeTable,
    ascii_pairs: &[(u32, u32); ASCII_PAIR_KEYS],
    bytes: &[u8],
) -> usize {
    let n = bytes.len();
    debug_assert!(n <= N && n <= MEDIUM_PIECE_MAX_BYTES && H >= 2 * N);
    let mut syms = [SmallHeapSym {
        id: 0,
        prev: NONE_U8,
        next: NONE_U8,
        ver: 0,
        _pad: 0,
    }; N];
    for (i, &b) in bytes.iter().enumerate() {
        syms[i] = SmallHeapSym {
            id: byte_ids[b as usize],
            prev: if i == 0 { NONE_U8 } else { (i - 1) as u8 },
            next: if i + 1 < n { (i + 1) as u8 } else { NONE_U8 },
            ver: 0,
            _pad: 0,
        };
    }
    let mut keys = [0u64; H];
    let mut mids = [0u32; H];
    let mut heap_len = 0usize;
    for i in 0..n - 1 {
        let b0 = bytes[i];
        let b1 = bytes[i + 1];
        if (b0 | b1) < 128 {
            let (rank, mid) = ascii_pairs[((b0 as usize) << 7) | (b1 as usize)];
            if rank != u32::MAX {
                stack_heap_push(
                    &mut keys,
                    &mut mids,
                    &mut heap_len,
                    pack_small_cand(rank, i as u8, (i + 1) as u8, 0, 0),
                    mid,
                );
            }
        } else if let Some((rank, mid)) = merges.get(syms[i].id, syms[i + 1].id) {
            stack_heap_push(
                &mut keys,
                &mut mids,
                &mut heap_len,
                pack_small_cand(rank, i as u8, (i + 1) as u8, 0, 0),
                mid,
            );
        }
    }
    finish_small_heap(merges, &mut syms, &mut keys, &mut mids, &mut heap_len, n)
}

#[inline(never)]
fn merge_heap_bytes_u8_spans<const N: usize, const H: usize>(
    byte_ids: &[u32; 256],
    merges: &MergeTable,
    ascii_pairs: &[(u32, u32); ASCII_PAIR_KEYS],
    base: usize,
    bytes: &[u8],
    out: &mut Vec<std::ops::Range<usize>>,
) {
    let n = bytes.len();
    debug_assert!(n <= N && n <= MEDIUM_PIECE_MAX_BYTES && H >= 2 * N);
    let mut syms = [SmallHeapSym {
        id: 0,
        prev: NONE_U8,
        next: NONE_U8,
        ver: 0,
        _pad: 0,
    }; N];
    for (i, &b) in bytes.iter().enumerate() {
        syms[i] = SmallHeapSym {
            id: byte_ids[b as usize],
            prev: if i == 0 { NONE_U8 } else { (i - 1) as u8 },
            next: if i + 1 < n { (i + 1) as u8 } else { NONE_U8 },
            ver: 0,
            _pad: 0,
        };
    }
    let mut keys = [0u64; H];
    let mut mids = [0u32; H];
    let mut heap_len = 0usize;
    for i in 0..n - 1 {
        let b0 = bytes[i];
        let b1 = bytes[i + 1];
        if (b0 | b1) < 128 {
            let (rank, mid) = ascii_pairs[((b0 as usize) << 7) | (b1 as usize)];
            if rank != u32::MAX {
                stack_heap_push(
                    &mut keys,
                    &mut mids,
                    &mut heap_len,
                    pack_small_cand(rank, i as u8, (i + 1) as u8, 0, 0),
                    mid,
                );
            }
        } else if let Some((rank, mid)) = merges.get(syms[i].id, syms[i + 1].id) {
            stack_heap_push(
                &mut keys,
                &mut mids,
                &mut heap_len,
                pack_small_cand(rank, i as u8, (i + 1) as u8, 0, 0),
                mid,
            );
        }
    }
    finish_small_heap(merges, &mut syms, &mut keys, &mut mids, &mut heap_len, n);
    let mut p = 0u8;
    while p != NONE_U8 {
        let nxt = syms[p as usize].next;
        let end = if nxt == NONE_U8 { n } else { nxt as usize };
        out.push(base + p as usize..base + end);
        p = nxt;
    }
}

/// Zero-alloc stack min-heap BPE merger for ASCII Metaspace pieces (`25..=254` symbols)
/// with optional prepended `'▁'` (`sp_id`) and direct `ascii_sp_pairs` L2 seeding.
#[inline(never)]
pub(crate) fn merge_heap_ascii_sp_u8_count<const N: usize, const H: usize>(
    ascii_sp_ids: &[u32; 128],
    sp_id: u32,
    merges: &MergeTable,
    ascii_sp_pairs: &[(u32, u32); ASCII_PAIR_KEYS],
    bytes: &[u8],
    prepend_sp: bool,
) -> Option<usize> {
    let extra = usize::from(prepend_sp);
    let n = extra + bytes.len();
    debug_assert!(n <= N && n <= MEDIUM_PIECE_MAX_BYTES && H >= 2 * N);
    let mut syms = [SmallHeapSym {
        id: 0,
        prev: NONE_U8,
        next: NONE_U8,
        ver: 0,
        _pad: 0,
    }; N];
    let mut key_bytes = [0u8; N];
    if prepend_sp {
        syms[0] = SmallHeapSym {
            id: sp_id,
            prev: NONE_U8,
            next: if n > 1 { 1 } else { NONE_U8 },
            ver: 0,
            _pad: 0,
        };
        key_bytes[0] = b' ';
    }
    for (j, &b) in bytes.iter().enumerate() {
        let id = ascii_sp_ids[b as usize];
        if id == u32::MAX {
            return None;
        }
        let i = extra + j;
        syms[i] = SmallHeapSym {
            id,
            prev: if i == 0 { NONE_U8 } else { (i - 1) as u8 },
            next: if i + 1 < n { (i + 1) as u8 } else { NONE_U8 },
            ver: 0,
            _pad: 0,
        };
        key_bytes[i] = b;
    }
    if n <= 1 {
        return Some(n);
    }
    let mut keys = [0u64; H];
    let mut mids = [0u32; H];
    let mut heap_len = 0usize;
    for i in 0..n - 1 {
        let (rank, mid) =
            ascii_sp_pairs[((key_bytes[i] as usize) << 7) | (key_bytes[i + 1] as usize)];
        if rank != u32::MAX {
            stack_heap_push(
                &mut keys,
                &mut mids,
                &mut heap_len,
                pack_small_cand(rank, i as u8, (i + 1) as u8, 0, 0),
                mid,
            );
        }
    }
    Some(finish_small_heap(
        merges,
        &mut syms,
        &mut keys,
        &mut mids,
        &mut heap_len,
        n,
    ))
}

#[inline(never)]
fn merge_heap_ids_u8_count<const N: usize, const H: usize>(
    merges: &MergeTable,
    initial: &[u32],
) -> usize {
    let n = initial.len();
    debug_assert!(n <= N && n <= MEDIUM_PIECE_MAX_BYTES && H >= 2 * N);
    let mut syms = [SmallHeapSym {
        id: 0,
        prev: NONE_U8,
        next: NONE_U8,
        ver: 0,
        _pad: 0,
    }; N];
    for (i, &id) in initial.iter().enumerate() {
        syms[i] = SmallHeapSym {
            id,
            prev: if i == 0 { NONE_U8 } else { (i - 1) as u8 },
            next: if i + 1 < n { (i + 1) as u8 } else { NONE_U8 },
            ver: 0,
            _pad: 0,
        };
    }
    let mut keys = [0u64; H];
    let mut mids = [0u32; H];
    let mut heap_len = 0usize;
    for i in 0..n - 1 {
        if let Some((rank, mid)) = merges.get(syms[i].id, syms[i + 1].id) {
            stack_heap_push(
                &mut keys,
                &mut mids,
                &mut heap_len,
                pack_small_cand(rank, i as u8, (i + 1) as u8, 0, 0),
                mid,
            );
        }
    }
    finish_small_heap(merges, &mut syms, &mut keys, &mut mids, &mut heap_len, n)
}

#[inline(never)]
fn merge_heap_ids_u8_spans<const N: usize, const H: usize>(
    merges: &MergeTable,
    initial: &[u32],
    initial_spans: &[(usize, usize)],
    out: &mut Vec<std::ops::Range<usize>>,
) {
    let n = initial.len();
    debug_assert!(n <= N && n <= MEDIUM_PIECE_MAX_BYTES && H >= 2 * N);
    let mut syms = [SmallHeapSym {
        id: 0,
        prev: NONE_U8,
        next: NONE_U8,
        ver: 0,
        _pad: 0,
    }; N];
    for (i, &id) in initial.iter().enumerate() {
        syms[i] = SmallHeapSym {
            id,
            prev: if i == 0 { NONE_U8 } else { (i - 1) as u8 },
            next: if i + 1 < n { (i + 1) as u8 } else { NONE_U8 },
            ver: 0,
            _pad: 0,
        };
    }
    let mut keys = [0u64; H];
    let mut mids = [0u32; H];
    let mut heap_len = 0usize;
    for i in 0..n - 1 {
        if let Some((rank, mid)) = merges.get(syms[i].id, syms[i + 1].id) {
            stack_heap_push(
                &mut keys,
                &mut mids,
                &mut heap_len,
                pack_small_cand(rank, i as u8, (i + 1) as u8, 0, 0),
                mid,
            );
        }
    }
    finish_small_heap(merges, &mut syms, &mut keys, &mut mids, &mut heap_len, n);
    let mut p = 0u8;
    while p != NONE_U8 {
        let nxt = syms[p as usize].next;
        let end_idx = if nxt == NONE_U8 { n } else { nxt as usize };
        out.push(initial_spans[p as usize].0..initial_spans[end_idx - 1].1);
        p = nxt;
    }
}

#[derive(Clone, Copy)]
struct LargeHeapSym {
    id: u32,
    prev: u32,
    next: u32,
    alive: bool,
}

#[derive(Clone, Copy, Eq, PartialEq)]
struct LargeCand {
    rank: u32,
    pos: u32,
    left: u32,
    right: u32,
    mid: u32,
}

impl Ord for LargeCand {
    #[inline(always)]
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        other
            .rank
            .cmp(&self.rank)
            .then_with(|| other.pos.cmp(&self.pos))
    }
}

impl PartialOrd for LargeCand {
    #[inline(always)]
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

#[inline]
fn finish_large_heap(
    merges: &MergeTable,
    syms: &mut [LargeHeapSym],
    mut heap: BinaryHeap<LargeCand>,
) -> usize {
    const NONE_IDX: u32 = u32::MAX;
    let mut count = syms.len();
    while let Some(cand) = heap.pop() {
        let p = cand.pos as usize;
        if !syms[p].alive || syms[p].id != cand.left {
            continue;
        }
        let np_u32 = syms[p].next;
        if np_u32 == NONE_IDX {
            continue;
        }
        let np = np_u32 as usize;
        if !syms[np].alive || syms[np].id != cand.right {
            continue;
        }
        let new_id = cand.mid;
        syms[p].id = new_id;
        syms[np].alive = false;
        let after_u32 = syms[np].next;
        syms[p].next = after_u32;
        if after_u32 != NONE_IDX {
            syms[after_u32 as usize].prev = cand.pos;
        }
        count -= 1;
        let prev_u32 = syms[p].prev;
        if prev_u32 != NONE_IDX {
            let prev_id = syms[prev_u32 as usize].id;
            if let Some((rank, mid)) = merges.get(prev_id, new_id) {
                heap.push(LargeCand {
                    rank,
                    pos: prev_u32,
                    left: prev_id,
                    right: new_id,
                    mid,
                });
            }
        }
        if after_u32 != NONE_IDX {
            let after_id = syms[after_u32 as usize].id;
            if let Some((rank, mid)) = merges.get(new_id, after_id) {
                heap.push(LargeCand {
                    rank,
                    pos: cand.pos,
                    left: new_id,
                    right: after_id,
                    mid,
                });
            }
        }
    }
    count
}

/// Heap-based BPE merge counter for `ByteLevelBpe` pieces > 64 bytes: uses a zero-alloc
/// stack min-heap up to 254 bytes and seeds initial ASCII pairs directly from `ascii_pairs`.
fn merge_large_bytes(
    byte_ids: &[u32; 256],
    merges: &MergeTable,
    ascii_pairs: &[(u32, u32); ASCII_PAIR_KEYS],
    bytes: &[u8],
) -> usize {
    const NONE_IDX: u32 = u32::MAX;
    let n = bytes.len();
    if n <= 1 {
        return n;
    }
    if n <= MEDIUM_PIECE_MAX_BYTES {
        return merge_heap_bytes_u8_count::<MEDIUM_PIECE_MAX_BYTES, 512>(
            byte_ids,
            merges,
            ascii_pairs,
            bytes,
        );
    }
    assert!(n < NONE_IDX as usize, "BPE piece exceeds u32 index limit");
    let mut syms = Vec::with_capacity(n);
    for (i, &b) in bytes.iter().enumerate() {
        syms.push(LargeHeapSym {
            id: byte_ids[b as usize],
            prev: if i == 0 { NONE_IDX } else { (i - 1) as u32 },
            next: if i + 1 < n { (i + 1) as u32 } else { NONE_IDX },
            alive: true,
        });
    }
    let mut heap: BinaryHeap<LargeCand> = BinaryHeap::with_capacity(n);
    for i in 0..n - 1 {
        let b0 = bytes[i];
        let b1 = bytes[i + 1];
        if (b0 | b1) < 128 {
            let (rank, mid) = ascii_pairs[((b0 as usize) << 7) | (b1 as usize)];
            if rank != u32::MAX {
                heap.push(LargeCand {
                    rank,
                    pos: i as u32,
                    left: syms[i].id,
                    right: syms[i + 1].id,
                    mid,
                });
            }
        } else if let Some((rank, mid)) = merges.get(syms[i].id, syms[i + 1].id) {
            heap.push(LargeCand {
                rank,
                pos: i as u32,
                left: syms[i].id,
                right: syms[i + 1].id,
                mid,
            });
        }
    }
    finish_large_heap(merges, &mut syms, heap)
}

/// Heap-based BPE merge counter shared by `ByteLevelBpe` and `MetaspaceBpe` for pieces > 64 symbols.
pub(crate) fn merge_large_ids(merges: &MergeTable, initial: &[u32]) -> usize {
    const NONE_IDX: u32 = u32::MAX;
    let n = initial.len();
    if n <= 1 {
        return n;
    }
    if n <= SMALL_PIECE_MAX_BYTES {
        return merge_heap_ids_u8_count::<SMALL_PIECE_MAX_BYTES, 128>(merges, initial);
    }
    if n <= MEDIUM_PIECE_MAX_BYTES {
        return merge_heap_ids_u8_count::<MEDIUM_PIECE_MAX_BYTES, 512>(merges, initial);
    }
    assert!(n < NONE_IDX as usize, "BPE piece exceeds u32 index limit");
    let mut syms = Vec::with_capacity(n);
    for (i, &id) in initial.iter().enumerate() {
        syms.push(LargeHeapSym {
            id,
            prev: if i == 0 { NONE_IDX } else { (i - 1) as u32 },
            next: if i + 1 < n { (i + 1) as u32 } else { NONE_IDX },
            alive: true,
        });
    }
    let mut heap: BinaryHeap<LargeCand> = BinaryHeap::with_capacity(n);
    for i in 0..n - 1 {
        let left = syms[i].id;
        let right = syms[i + 1].id;
        if let Some((rank, mid)) = merges.get(left, right) {
            heap.push(LargeCand {
                rank,
                pos: i as u32,
                left,
                right,
                mid,
            });
        }
    }
    finish_large_heap(merges, &mut syms, heap)
}

#[derive(Clone, Copy)]
struct SpanHeapSym {
    id: u32,
    prev: u32,
    next: u32,
    alive: bool,
    start: usize,
    end: usize,
}

#[inline]
fn finish_large_span_heap(
    merges: &MergeTable,
    syms: &mut [SpanHeapSym],
    mut heap: BinaryHeap<LargeCand>,
    out: &mut Vec<std::ops::Range<usize>>,
) {
    const NONE_IDX: u32 = u32::MAX;
    while let Some(cand) = heap.pop() {
        let p = cand.pos as usize;
        if !syms[p].alive || syms[p].id != cand.left {
            continue;
        }
        let np_u32 = syms[p].next;
        if np_u32 == NONE_IDX {
            continue;
        }
        let np = np_u32 as usize;
        if !syms[np].alive || syms[np].id != cand.right {
            continue;
        }
        let new_id = cand.mid;
        syms[p].id = new_id;
        syms[p].end = syms[np].end;
        syms[np].alive = false;
        let after_u32 = syms[np].next;
        syms[p].next = after_u32;
        if after_u32 != NONE_IDX {
            syms[after_u32 as usize].prev = cand.pos;
        }
        let prev_u32 = syms[p].prev;
        if prev_u32 != NONE_IDX {
            let prev_id = syms[prev_u32 as usize].id;
            if let Some((rank, mid)) = merges.get(prev_id, new_id) {
                heap.push(LargeCand {
                    rank,
                    pos: prev_u32,
                    left: prev_id,
                    right: new_id,
                    mid,
                });
            }
        }
        if after_u32 != NONE_IDX {
            let after_id = syms[after_u32 as usize].id;
            if let Some((rank, mid)) = merges.get(new_id, after_id) {
                heap.push(LargeCand {
                    rank,
                    pos: cand.pos,
                    left: new_id,
                    right: after_id,
                    mid,
                });
            }
        }
    }
    let mut idx = 0u32;
    while idx != NONE_IDX {
        let s = &syms[idx as usize];
        out.push(s.start..s.end);
        idx = s.next;
    }
}

/// 3-tier stack BPE span merger for `ByteLevelBpe` pieces `<= SMALL_PIECE_MAX_BYTES`:
/// compact linear stack scan up to 24 bytes, zero-alloc stack min-heap for `25..=64` bytes.
#[inline]
fn piece_spans_small(
    byte_ids: &[u32; 256],
    merges: &MergeTable,
    ascii_pairs: &[(u32, u32); ASCII_PAIR_KEYS],
    base: usize,
    bytes: &[u8],
    out: &mut Vec<std::ops::Range<usize>>,
) {
    let n = bytes.len();
    if n <= 16 {
        piece_spans_small_n::<16, 17>(byte_ids, merges, ascii_pairs, base, bytes, out);
    } else if n <= 24 {
        piece_spans_small_n::<24, 25>(byte_ids, merges, ascii_pairs, base, bytes, out);
    } else {
        merge_heap_bytes_u8_spans::<SMALL_PIECE_MAX_BYTES, 128>(
            byte_ids,
            merges,
            ascii_pairs,
            base,
            bytes,
            out,
        );
    }
}

#[inline(always)]
fn piece_spans_small_n<const N: usize, const N1: usize>(
    byte_ids: &[u32; 256],
    merges: &MergeTable,
    ascii_pairs: &[(u32, u32); ASCII_PAIR_KEYS],
    base: usize,
    bytes: &[u8],
    out: &mut Vec<std::ops::Range<usize>>,
) {
    let n = bytes.len();
    debug_assert!(n <= N && N1 == N + 1);
    let mut ids = [0u32; N];
    let mut starts = [0u8; N1];
    let mut ranks = [u32::MAX; N];
    let mut mids = [0u32; N];
    for i in 0..n {
        ids[i] = byte_ids[bytes[i] as usize];
        starts[i] = i as u8;
    }
    starts[n] = n as u8;
    for i in 0..n - 1 {
        let b0 = bytes[i];
        let b1 = bytes[i + 1];
        if (b0 | b1) < 128 {
            let (rank, mid) = ascii_pairs[((b0 as usize) << 7) | (b1 as usize)];
            ranks[i] = rank;
            mids[i] = mid;
        } else if let Some((rank, mid)) = merges.get(ids[i], ids[i + 1]) {
            ranks[i] = rank;
            mids[i] = mid;
        }
    }
    let mut len = n;
    while len > 1 {
        let mut best_rank = u32::MAX;
        let mut best_idx = 0usize;
        for (i, &r) in ranks[..len - 1].iter().enumerate() {
            if r < best_rank {
                best_rank = r;
                best_idx = i;
            }
        }
        if best_rank == u32::MAX {
            break;
        }
        ids[best_idx] = mids[best_idx];
        if best_idx + 2 < len {
            ids.copy_within(best_idx + 2..len, best_idx + 1);
        }
        starts.copy_within(best_idx + 2..=len, best_idx + 1);
        if best_idx + 2 < len - 1 {
            ranks.copy_within(best_idx + 2..len - 1, best_idx + 1);
            mids.copy_within(best_idx + 2..len - 1, best_idx + 1);
        }
        len -= 1;
        if best_idx > 0 {
            if let Some((rank, mid)) = merges.get(ids[best_idx - 1], ids[best_idx]) {
                ranks[best_idx - 1] = rank;
                mids[best_idx - 1] = mid;
            } else {
                ranks[best_idx - 1] = u32::MAX;
            }
        }
        if best_idx + 1 < len {
            if let Some((rank, mid)) = merges.get(ids[best_idx], ids[best_idx + 1]) {
                ranks[best_idx] = rank;
                mids[best_idx] = mid;
            } else {
                ranks[best_idx] = u32::MAX;
            }
        }
    }
    for w in starts[..=len].windows(2) {
        out.push(base + usize::from(w[0])..base + usize::from(w[1]));
    }
}

/// Zero-reprobe heap BPE span merger for `ByteLevelBpe` pieces > 64 bytes, seeded via `ascii_pairs`.
fn merge_large_bytes_spans(
    byte_ids: &[u32; 256],
    merges: &MergeTable,
    ascii_pairs: &[(u32, u32); ASCII_PAIR_KEYS],
    base: usize,
    bytes: &[u8],
    out: &mut Vec<std::ops::Range<usize>>,
) {
    const NONE_IDX: u32 = u32::MAX;
    let n = bytes.len();
    if n == 0 {
        return;
    }
    if n == 1 {
        out.push(base..base + 1);
        return;
    }
    if n <= MEDIUM_PIECE_MAX_BYTES {
        merge_heap_bytes_u8_spans::<MEDIUM_PIECE_MAX_BYTES, 512>(
            byte_ids,
            merges,
            ascii_pairs,
            base,
            bytes,
            out,
        );
        return;
    }
    assert!(n < NONE_IDX as usize, "BPE piece exceeds u32 index limit");
    let mut syms = Vec::with_capacity(n);
    for (i, &b) in bytes.iter().enumerate() {
        syms.push(SpanHeapSym {
            id: byte_ids[b as usize],
            prev: if i == 0 { NONE_IDX } else { (i - 1) as u32 },
            next: if i + 1 < n { (i + 1) as u32 } else { NONE_IDX },
            alive: true,
            start: base + i,
            end: base + i + 1,
        });
    }
    let mut heap: BinaryHeap<LargeCand> = BinaryHeap::with_capacity(n);
    for i in 0..n - 1 {
        let b0 = bytes[i];
        let b1 = bytes[i + 1];
        if (b0 | b1) < 128 {
            let (rank, mid) = ascii_pairs[((b0 as usize) << 7) | (b1 as usize)];
            if rank != u32::MAX {
                heap.push(LargeCand {
                    rank,
                    pos: i as u32,
                    left: syms[i].id,
                    right: syms[i + 1].id,
                    mid,
                });
            }
        } else if let Some((rank, mid)) = merges.get(syms[i].id, syms[i + 1].id) {
            heap.push(LargeCand {
                rank,
                pos: i as u32,
                left: syms[i].id,
                right: syms[i + 1].id,
                mid,
            });
        }
    }
    finish_large_span_heap(merges, &mut syms, heap, out);
}

/// Zero-reprobe heap BPE span merger shared with `MetaspaceBpe` for pieces > 64 symbols.
pub(crate) fn merge_large_ids_spans(
    merges: &MergeTable,
    initial: &[u32],
    initial_spans: &[(usize, usize)],
    out: &mut Vec<std::ops::Range<usize>>,
) {
    const NONE_IDX: u32 = u32::MAX;
    let n = initial.len();
    if n == 0 {
        return;
    }
    if n == 1 {
        out.push(initial_spans[0].0..initial_spans[0].1);
        return;
    }
    if n <= MEDIUM_PIECE_MAX_BYTES {
        merge_heap_ids_u8_spans::<MEDIUM_PIECE_MAX_BYTES, 512>(merges, initial, initial_spans, out);
        return;
    }
    assert!(n < NONE_IDX as usize, "BPE piece exceeds u32 index limit");
    let mut syms = Vec::with_capacity(n);
    for (i, (&id, &(start, end))) in initial.iter().zip(initial_spans).enumerate() {
        syms.push(SpanHeapSym {
            id,
            prev: if i == 0 { NONE_IDX } else { (i - 1) as u32 },
            next: if i + 1 < n { (i + 1) as u32 } else { NONE_IDX },
            alive: true,
            start,
            end,
        });
    }
    let mut heap: BinaryHeap<LargeCand> = BinaryHeap::with_capacity(n);
    for i in 0..n - 1 {
        let left = syms[i].id;
        let right = syms[i + 1].id;
        if let Some((rank, mid)) = merges.get(left, right) {
            heap.push(LargeCand {
                rank,
                pos: i as u32,
                left,
                right,
                mid,
            });
        }
    }
    finish_large_span_heap(merges, &mut syms, heap, out);
}

/// Zero-allocation recursive stage runner for chained `Split` / `Digits` pre-tokenizers.
fn visit_stages(
    stages: &[PreTokStage],
    text: &str,
    base: usize,
    f: &mut impl FnMut(usize, usize) -> bool,
) -> bool {
    if text.is_empty() {
        return true;
    }
    let Some((first, rest)) = stages.split_first() else {
        return f(base, base + text.len());
    };
    let mut emit = |s: usize, e: usize| -> bool {
        if s >= e {
            return true;
        }
        if rest.is_empty() {
            f(base + s, base + e)
        } else {
            visit_stages(rest, &text[s..e], base + s, f)
        }
    };
    match first {
        PreTokStage::Literal { marker, removed } => {
            // Digits can feed thousands of short pieces to a literal stage.
            // Skip substring search when the nonempty marker cannot start.
            if text.len() < marker.len() || !text.as_bytes().contains(&marker.as_bytes()[0]) {
                return emit(0, text.len());
            }
            let mut cursor = 0;
            for (start, _) in text.match_indices(marker.as_str()) {
                let end = start + marker.len();
                if !emit(cursor, start) || (!removed && !emit(start, end)) {
                    return false;
                }
                cursor = end;
            }
            emit(cursor, text.len())
        }
        PreTokStage::DigitsUpTo3 => {
            let bytes = text.as_bytes();
            let mut pos = 0usize;
            let mut gap_start = 0usize;
            while pos < bytes.len() {
                let b = bytes[pos];
                let first_len = if b < 0x80 {
                    b.is_ascii_digit().then_some(1)
                } else {
                    let ch = text[pos..].chars().next().unwrap();
                    is_uni_number(ch).then_some(ch.len_utf8())
                };
                if let Some(clen) = first_len {
                    if pos > gap_start && !emit(gap_start, pos) {
                        return false;
                    }
                    let mut end = pos + clen;
                    let mut count = 1usize;
                    while count < 3 && end < bytes.len() {
                        let nb = bytes[end];
                        let next_len = if nb < 0x80 {
                            nb.is_ascii_digit().then_some(1)
                        } else {
                            let ch = text[end..].chars().next().unwrap();
                            is_uni_number(ch).then_some(ch.len_utf8())
                        };
                        let Some(nlen) = next_len else {
                            break;
                        };
                        end += nlen;
                        count += 1;
                    }
                    if !emit(pos, end) {
                        return false;
                    }
                    pos = end;
                    gap_start = end;
                } else if b < 0x80 {
                    pos += 1;
                } else {
                    pos += text[pos..].chars().next().unwrap().len_utf8();
                }
            }
            !(gap_start < bytes.len() && !emit(gap_start, bytes.len()))
        }
        PreTokStage::NonAsciiRun => {
            // Every scalar in `[\u{4E00}-\u{9FA5}\u{3040}-\u{309F}\u{30A0}-\u{30FF}]` encodes
            // as a 3-byte UTF-8 sequence with lead byte in `0xE3..=0xE9`. Because continuation
            // bytes are `0x80..=0xBF`, scanning raw bytes outside `0xE3..=0xE9` is exact.
            #[inline(always)]
            fn is_cjk_kana_3byte(bytes: &[u8], i: usize) -> bool {
                if i + 3 > bytes.len() {
                    return false;
                }
                let b0 = bytes[i];
                if !(0xE3..=0xE9).contains(&b0) {
                    return false;
                }
                let cp = (u32::from(b0 & 0x0F) << 12)
                    | (u32::from(bytes[i + 1] & 0x3F) << 6)
                    | u32::from(bytes[i + 2] & 0x3F);
                matches!(cp, 0x4E00..=0x9FA5 | 0x3040..=0x309F | 0x30A0..=0x30FF)
            }
            let bytes = text.as_bytes();
            // The CJK split leaves ASCII digit groups intact. Both terminal
            // gapped patterns see the whole group as a single unmatched run.
            if let [
                PreTokStage::Split {
                    fast_ascii: AsciiFastPath::Gapped(_),
                    isolated_gaps,
                    ..
                },
            ] = rest
                && bytes.iter().all(u8::is_ascii_digit)
            {
                return !*isolated_gaps || f(base, base + bytes.len());
            }
            if bytes.is_ascii() {
                return emit(0, bytes.len());
            }
            let mut pos = 0usize;
            let mut gap_start = 0usize;
            while pos < bytes.len() {
                if is_cjk_kana_3byte(bytes, pos) {
                    if pos > gap_start && !emit(gap_start, pos) {
                        return false;
                    }
                    let mut end = pos + 3;
                    while is_cjk_kana_3byte(bytes, end) {
                        end += 3;
                    }
                    if !emit(pos, end) {
                        return false;
                    }
                    pos = end;
                    gap_start = end;
                } else {
                    pos += 1;
                }
            }
            !(gap_start < bytes.len() && !emit(gap_start, bytes.len()))
        }
        PreTokStage::RightGroupDecimal {
            group,
            require_word_boundary,
        } => {
            // Count each decimal run once, then emit right-aligned chunks. Looking
            // ahead with a regex at every candidate exhausts the backtrack limit
            // even on long *non-digit* gaps and invents extra split points.
            let mut chars = text.char_indices();
            let mut gap_start = 0;
            'runs: while let Some((start, _)) = chars.find(|&(_, c)| is_decimal_digit(c)) {
                // Consume the first non-digit for the boundary check. Its
                // bytes stay in the gap emitted before the next valid run.
                let mut count = 1;
                let end = loop {
                    match chars.next() {
                        Some((_, c)) if is_decimal_digit(c) => count += 1,
                        Some((_, c)) if *require_word_boundary && is_onig_word_char(c) => {
                            continue 'runs;
                        }
                        Some((pos, _)) => break pos,
                        None => break text.len(),
                    }
                };
                if !emit(gap_start, start) {
                    return false;
                }
                // Only ASCII decimal runs have one byte per scalar.
                // For them the group boundaries are already byte offsets.
                let ascii = end - start == count;
                let mut digits = text[start..end].chars();
                let mut chunk_start = start;
                let mut remaining = (count - 1) % group + 1;
                while chunk_start < end {
                    let next = if ascii {
                        chunk_start + remaining
                    } else {
                        digits.nth(remaining - 1);
                        end - digits.as_str().len()
                    };
                    if !emit(chunk_start, next) {
                        return false;
                    }
                    chunk_start = next;
                    remaining = *group;
                }
                gap_start = end;
            }
            emit(gap_start, text.len())
        }
        PreTokStage::LeadingDecimalMod3 => {
            let mut count = 0usize;
            let mut split1 = 0usize;
            let mut split2 = 0usize;
            let mut all_nd = true;
            for (i, c) in text.char_indices() {
                if !is_decimal_digit(c) {
                    all_nd = false;
                    break;
                }
                if count == 1 {
                    split1 = i;
                } else if count == 2 {
                    split2 = i;
                }
                count += 1;
            }
            if all_nd && count >= 4 && !count.is_multiple_of(3) {
                let split = if count % 3 == 1 { split1 } else { split2 };
                if !emit(0, split) {
                    return false;
                }
                emit(split, text.len())
            } else {
                emit(0, text.len())
            }
        }
        PreTokStage::LeadingDecimal3 => {
            let mut pos = 0usize;
            loop {
                let mut cur = pos;
                let mut taken = 0usize;
                while taken < 3 && cur < text.len() {
                    let c = text[cur..].chars().next().unwrap();
                    if !is_decimal_digit(c) {
                        break;
                    }
                    cur += c.len_utf8();
                    taken += 1;
                }
                if taken == 3 {
                    if !emit(pos, cur) {
                        return false;
                    }
                    pos = cur;
                } else {
                    break;
                }
            }
            if pos < text.len() {
                emit(pos, text.len())
            } else {
                true
            }
        }
        PreTokStage::Digits { individual_digits } => {
            let bytes = text.as_bytes();
            if *individual_digits {
                let mut start = 0usize;
                let mut i = 0usize;
                while i < bytes.len() {
                    let b = bytes[i];
                    if b < 0x80 {
                        if b.is_ascii_digit() {
                            if i > start && !emit(start, i) {
                                return false;
                            }
                            if !emit(i, i + 1) {
                                return false;
                            }
                            start = i + 1;
                        }
                        i += 1;
                    } else {
                        let ch = text[i..].chars().next().unwrap();
                        let end = i + ch.len_utf8();
                        if ch.is_numeric() {
                            if i > start && !emit(start, i) {
                                return false;
                            }
                            if !emit(i, end) {
                                return false;
                            }
                            start = end;
                        }
                        i = end;
                    }
                }
                if start < bytes.len() && !emit(start, bytes.len()) {
                    return false;
                }
            } else {
                let mut start = 0usize;
                let mut in_num: Option<bool> = None;
                let mut i = 0usize;
                while i < bytes.len() {
                    let b = bytes[i];
                    let (num, end) = if b < 0x80 {
                        (b.is_ascii_digit(), i + 1)
                    } else {
                        let ch = text[i..].chars().next().unwrap();
                        (ch.is_numeric(), i + ch.len_utf8())
                    };
                    if let Some(prev) = in_num
                        && prev != num
                    {
                        if !emit(start, i) {
                            return false;
                        }
                        start = i;
                    }
                    in_num = Some(num);
                    i = end;
                }
                if start < bytes.len() && !emit(start, bytes.len()) {
                    return false;
                }
            }
            true
        }
        PreTokStage::Split {
            pattern,
            regex,
            fast_ascii,
            isolated_gaps,
        } => {
            let get_regex = || {
                regex.get_or_init(|| {
                    compile_bounded_fancy_regex(pattern).expect("validated built-in split pattern")
                })
            };
            let bytes = text.as_bytes();
            let mut pos = 0usize;
            if let AsciiFastPath::Gapped(pattern) = *fast_ascii {
                return pattern.visit(text, *isolated_gaps, emit);
            }
            if *fast_ascii != AsciiFastPath::None {
                let right_group3 = matches!(
                    *fast_ascii,
                    AsciiFastPath::SplitCase {
                        digits: DigitMode::RightGroup3,
                        ..
                    }
                );
                let mut digit_run_end = 0usize;
                let mut backtrack_errors = 0usize;
                let level = super::simd_scan::SimdLevel::detect();
                let mut simd_resume = 0usize;
                while pos < bytes.len() {
                    if level.is_active()
                        && pos >= simd_resume
                        && pos >= digit_run_end
                        && bytes[pos] < 0x80
                        && pos + 64 <= bytes.len()
                    {
                        use super::simd_scan::{
                            BlockOutcome, SimdEmit, scan_gpt2_block64,
                            scan_leading_contraction_block64, scan_split_case_block64,
                            skip_non_ascii_run,
                        };
                        let outcome = match *fast_ascii {
                            AsciiFastPath::SplitCase {
                                contractions,
                                digits,
                                slash_after_punct,
                                ..
                            } => scan_split_case_block64(
                                level,
                                bytes,
                                pos,
                                contractions,
                                digits,
                                slash_after_punct,
                                &mut emit,
                            ),
                            AsciiFastPath::LeadingContraction { digits, .. } => {
                                scan_leading_contraction_block64(
                                    level,
                                    bytes,
                                    pos,
                                    digits,
                                    false,
                                    |ev| match ev {
                                        SimdEmit::Piece(s, e) => emit(s, e),
                                        SimdEmit::DigitRun(s, e) => (s..e).all(|i| emit(i, i + 1)),
                                    },
                                )
                            }
                            AsciiFastPath::Gpt2ByteLevel => {
                                scan_gpt2_block64(level, bytes, pos, false, |ev| match ev {
                                    SimdEmit::Piece(s, e) => emit(s, e),
                                    SimdEmit::DigitRun(s, e) => (s..e).all(|i| emit(i, i + 1)),
                                })
                            }
                            _ => BlockOutcome::TooShort,
                        };
                        match outcome {
                            BlockOutcome::Consumed(n) => {
                                pos += n;
                                continue;
                            }
                            BlockOutcome::PartialNonAscii {
                                consumed,
                                non_ascii_off,
                            } => {
                                simd_resume = skip_non_ascii_run(bytes, pos + non_ascii_off);
                                pos += consumed;
                                continue;
                            }
                            BlockOutcome::Stopped => return false,
                            BlockOutcome::NonAscii(off) => {
                                simd_resume = skip_non_ascii_run(bytes, pos + off);
                            }
                            BlockOutcome::LongPiece | BlockOutcome::TooShort => {}
                        }
                    }
                    let scanned = if right_group3 {
                        scan_right_group3_cached(text, pos, &mut digit_run_end)
                    } else {
                        None
                    }
                    .or_else(|| match *fast_ascii {
                        AsciiFastPath::SplitCase {
                            contractions,
                            digits,
                            slash_after_punct,
                            ..
                        } => split_case_ascii_next_safe(
                            bytes,
                            pos,
                            contractions,
                            digits,
                            slash_after_punct,
                        ),
                        AsciiFastPath::LeadingContraction {
                            digits,
                            eof_ws_first,
                            ..
                        } => leading_contraction_ascii_next_safe(bytes, pos, digits, eof_ws_first),
                        AsciiFastPath::Gpt2ByteLevel => gpt2_bytelevel_ascii_next_safe(bytes, pos),
                        AsciiFastPath::Exaone45 => exaone45_ascii_next_safe(bytes, pos),
                        AsciiFastPath::Motif3 => motif3_ascii_next_safe(bytes, pos),
                        AsciiFastPath::None | AsciiFastPath::Gapped(_) => None,
                    })
                    .or_else(|| scan_utf8_fast_path(*fast_ascii, text, pos));
                    if let Some(end) = scanned {
                        if !emit(pos, end) {
                            return false;
                        }
                        pos = end;
                    } else if backtrack_errors >= MAX_REGEX_BACKTRACK_ERRORS {
                        let next = text.ceil_char_boundary(pos + 1);
                        if !emit(pos, next) {
                            return false;
                        }
                        pos = next;
                    } else {
                        match get_regex().find_from_pos(text, pos) {
                            Ok(Some(m)) => {
                                if m.start() > pos && *isolated_gaps && !emit(pos, m.start()) {
                                    return false;
                                }
                                if m.end() > m.start() {
                                    if !emit(m.start(), m.end()) {
                                        return false;
                                    }
                                    pos = m.end();
                                } else {
                                    let next = text.ceil_char_boundary(pos + 1);
                                    if *isolated_gaps && !emit(pos, next) {
                                        return false;
                                    }
                                    pos = next;
                                }
                            }
                            Ok(None) => {
                                if *isolated_gaps && !emit(pos, bytes.len()) {
                                    return false;
                                }
                                return true;
                            }
                            Err(_) => {
                                backtrack_errors += 1;
                                let next = text.ceil_char_boundary(pos + 1);
                                if !emit(pos, next) {
                                    return false;
                                }
                                pos = next;
                            }
                        }
                    }
                }
                return true;
            }
            let compiled = get_regex();
            let mut backtrack_errors = 0usize;
            while pos < bytes.len() {
                if backtrack_errors >= MAX_REGEX_BACKTRACK_ERRORS {
                    let end = text.floor_char_boundary((pos + 256).min(bytes.len()));
                    let next = if end > pos {
                        end
                    } else {
                        text.ceil_char_boundary(pos + 1)
                    };
                    if !emit(pos, next) {
                        return false;
                    }
                    pos = next;
                    continue;
                }
                match compiled.find_from_pos(text, pos) {
                    Ok(Some(m)) => {
                        if m.start() > pos && *isolated_gaps && !emit(pos, m.start()) {
                            return false;
                        }
                        if m.end() > m.start() {
                            if !emit(m.start(), m.end()) {
                                return false;
                            }
                            pos = m.end();
                        } else {
                            let next = text.ceil_char_boundary(pos + 1);
                            if *isolated_gaps && !emit(pos, next) {
                                return false;
                            }
                            pos = next;
                        }
                    }
                    Ok(None) => {
                        if *isolated_gaps && !emit(pos, bytes.len()) {
                            return false;
                        }
                        return true;
                    }
                    Err(_) => {
                        backtrack_errors += 1;
                        let next = text.ceil_char_boundary(pos + 1);
                        if !emit(pos, next) {
                            return false;
                        }
                        pos = next;
                    }
                }
            }
            true
        }
    }
}

fn extract_normalizer_nfc(n: &RawNormalizer, depth: usize) -> Result<Option<bool>, Error> {
    if depth > 16 {
        return Err(Error::Artifact(
            "normalizer nesting exceeds safety limit".into(),
        ));
    }
    match n.kind.as_str() {
        "NFC" => Ok(Some(true)),
        "Sequence" => {
            if n.normalizers.len() > 32 {
                return Err(Error::Artifact(
                    "normalizer sequence exceeds safety limit".into(),
                ));
            }
            let mut nfc = false;
            for sub in &n.normalizers {
                match extract_normalizer_nfc(sub, depth + 1)? {
                    Some(v) => nfc |= v,
                    None => return Ok(None),
                }
            }
            Ok(Some(nfc))
        }
        _ => Ok(None),
    }
}

fn parse_bytelevel_pretokenizer(pt: &RawPreTokenizer) -> Result<Option<Vec<PreTokStage>>, Error> {
    let mut stages = Vec::new();
    let mut saw_bytelevel = false;
    let mut split_stages = 0usize;
    match pt.kind.as_str() {
        "ByteLevel" => {
            if pt.add_prefix_space.unwrap_or(false) {
                return Ok(None);
            }
            if pt.use_regex.unwrap_or(true) {
                stages.push(PreTokStage::Split {
                    pattern: GPT2_BYTELEVEL_PAT_STR.to_owned(),
                    regex: OnceLock::new(),
                    fast_ascii: AsciiFastPath::Gpt2ByteLevel,
                    isolated_gaps: true,
                });
            }
            saw_bytelevel = true;
        }
        "Sequence" => {
            if pt.pretokenizers.len() > 16 {
                return Err(Error::Artifact(
                    "pre-tokenizer sequence exceeds safety limit".into(),
                ));
            }
            for (idx, sub) in pt.pretokenizers.iter().enumerate() {
                let is_last = idx + 1 == pt.pretokenizers.len();
                match sub.kind.as_str() {
                    "Split" => {
                        split_stages += 1;
                        if split_stages > 8 {
                            return Err(Error::Artifact(
                                "Split pre-tokenizer count exceeds safety limit".into(),
                            ));
                        }
                        let Some(pattern) = &sub.pattern else {
                            return Ok(None);
                        };
                        if let Some(marker) = &pattern.literal {
                            if marker.is_empty() || marker.len() > 8192 {
                                return Err(Error::Artifact(
                                    "Split literal exceeds safety limit".into(),
                                ));
                            }
                            if pattern.regex.is_some() || sub.invert.unwrap_or(false) {
                                return Ok(None);
                            }
                            let removed = match sub.behavior.as_deref() {
                                Some("Removed") => true,
                                Some("Isolated") => false,
                                _ => return Ok(None),
                            };
                            stages.push(PreTokStage::Literal {
                                marker: marker.clone(),
                                removed,
                            });
                            continue;
                        }
                        let isolated_gaps =
                            match (sub.behavior.as_deref(), sub.invert.unwrap_or(false)) {
                                (Some("Isolated"), false) => true,
                                (Some("Removed"), true) => false,
                                _ => return Ok(None),
                            };
                        let Some(pat) = pattern.regex.as_deref() else {
                            return Ok(None);
                        };
                        if pat.is_empty() {
                            return Err(Error::Artifact(
                                "empty regex pattern in Split pre-tokenizer".into(),
                            ));
                        }
                        if isolated_gaps {
                            if pat == ERNIE_DIGITS_510_PAT {
                                stages.push(PreTokStage::RightGroupDecimal {
                                    group: 510,
                                    require_word_boundary: false,
                                });
                                continue;
                            }
                            if pat == COHERE_DIGITS_PAT {
                                stages.push(PreTokStage::RightGroupDecimal {
                                    group: 3,
                                    require_word_boundary: true,
                                });
                                continue;
                            }
                            if pat == ERNIE_DIGITS_PREFIX_PAT {
                                stages.push(PreTokStage::LeadingDecimalMod3);
                                continue;
                            }
                            if pat == ERNIE_DIGITS_3_PAT {
                                stages.push(PreTokStage::LeadingDecimal3);
                                continue;
                            }
                            if pat == DIGITS_SINGLE_PAT {
                                stages.push(PreTokStage::Digits {
                                    individual_digits: true,
                                });
                                continue;
                            }
                            if pat == DIGITS_UP_TO_3_PAT {
                                stages.push(PreTokStage::DigitsUpTo3);
                                continue;
                            }
                            if pat == CJK_KANA_RUN_PAT {
                                stages.push(PreTokStage::NonAsciiRun);
                                continue;
                            }
                        }
                        let fast_ascii = CoreBPE::detect_fast_path(pat);
                        let regex = OnceLock::new();
                        if matches!(fast_ascii, AsciiFastPath::None) {
                            let compiled = compile_bounded_fancy_regex(pat)?;
                            let _ = regex.set(compiled);
                        }
                        stages.push(PreTokStage::Split {
                            pattern: pat.to_owned(),
                            regex,
                            fast_ascii,
                            isolated_gaps,
                        });
                    }
                    "Digits" => {
                        stages.push(PreTokStage::Digits {
                            individual_digits: sub.individual_digits.unwrap_or(false),
                        });
                    }
                    "ByteLevel" if is_last => {
                        if sub.add_prefix_space.unwrap_or(false) {
                            return Ok(None);
                        }
                        if sub.use_regex.unwrap_or(true) {
                            stages.push(PreTokStage::Split {
                                pattern: GPT2_BYTELEVEL_PAT_STR.to_owned(),
                                regex: OnceLock::new(),
                                fast_ascii: AsciiFastPath::Gpt2ByteLevel,
                                isolated_gaps: true,
                            });
                        }
                        saw_bytelevel = true;
                    }
                    _ => return Ok(None),
                }
            }
        }
        _ => return Ok(None),
    }
    Ok(saw_bytelevel.then_some(stages))
}

#[inline]
fn merge_small_count(
    byte_ids: &[u32; 256],
    merges: &MergeTable,
    ascii_pairs: &[(u32, u32); ASCII_PAIR_KEYS],
    bytes: &[u8],
) -> usize {
    if bytes.len() <= 16 {
        merge_small_count_n::<16>(byte_ids, merges, ascii_pairs, bytes)
    } else if bytes.len() <= 24 {
        merge_small_count_n::<24>(byte_ids, merges, ascii_pairs, bytes)
    } else {
        merge_heap_bytes_u8_count::<SMALL_PIECE_MAX_BYTES, 128>(
            byte_ids,
            merges,
            ascii_pairs,
            bytes,
        )
    }
}

#[inline(always)]
fn merge_small_count_n<const N: usize>(
    byte_ids: &[u32; 256],
    merges: &MergeTable,
    ascii_pairs: &[(u32, u32); ASCII_PAIR_KEYS],
    bytes: &[u8],
) -> usize {
    let mut ids = [0u32; N];
    let mut len = bytes.len();
    for i in 0..len {
        ids[i] = byte_ids[bytes[i] as usize];
    }
    let mut ranks = [u32::MAX; N];
    let mut merged_ids = [0u32; N];
    for i in 0..len - 1 {
        let b0 = bytes[i];
        let b1 = bytes[i + 1];
        if (b0 | b1) < 128 {
            let (rank, mid) = ascii_pairs[((b0 as usize) << 7) | (b1 as usize)];
            ranks[i] = rank;
            merged_ids[i] = mid;
        } else if let Some((rank, mid)) = merges.get(ids[i], ids[i + 1]) {
            ranks[i] = rank;
            merged_ids[i] = mid;
        }
    }
    while len > 1 {
        let mut best_rank = u32::MAX;
        let mut best_idx = 0usize;
        for (i, &r) in ranks[..len - 1].iter().enumerate() {
            if r < best_rank {
                best_rank = r;
                best_idx = i;
            }
        }
        if best_rank == u32::MAX {
            break;
        }
        ids[best_idx] = merged_ids[best_idx];
        if best_idx + 2 < len {
            ids.copy_within(best_idx + 2..len, best_idx + 1);
        }
        if best_idx + 2 < len - 1 {
            ranks.copy_within(best_idx + 2..len - 1, best_idx + 1);
            merged_ids.copy_within(best_idx + 2..len - 1, best_idx + 1);
        }
        len -= 1;
        if best_idx > 0 {
            if let Some((rank, mid)) = merges.get(ids[best_idx - 1], ids[best_idx]) {
                ranks[best_idx - 1] = rank;
                merged_ids[best_idx - 1] = mid;
            } else {
                ranks[best_idx - 1] = u32::MAX;
            }
        }
        if best_idx + 1 < len {
            if let Some((rank, mid)) = merges.get(ids[best_idx], ids[best_idx + 1]) {
                ranks[best_idx] = rank;
                merged_ids[best_idx] = mid;
            } else {
                ranks[best_idx] = u32::MAX;
            }
        }
    }
    len
}

#[inline]
fn is_decimal_digit(c: char) -> bool {
    c.is_ascii_digit()
        || (!c.is_ascii()
            && unicode_general_category::get_general_category(c)
                == unicode_general_category::GeneralCategory::DecimalNumber)
}

/// Oniguruma's Unicode word boundary for a Split regex differs from the
/// added-token matcher. Latin-1 uses its own table (e.g. ² is a word
/// character), and the Unicode table excludes join controls.
fn is_onig_word_char(c: char) -> bool {
    use unicode_general_category::{GeneralCategory as C, get_general_category};
    if c <= '\u{ff}' {
        return c.is_alphanumeric() || c == '_';
    }
    match get_general_category(c) {
        C::UppercaseLetter
        | C::LowercaseLetter
        | C::TitlecaseLetter
        | C::ModifierLetter
        | C::OtherLetter
        | C::LetterNumber
        | C::NonspacingMark
        | C::SpacingMark
        | C::EnclosingMark
        | C::DecimalNumber
        | C::ConnectorPunctuation => true,
        C::OtherSymbol => c.is_alphabetic(),
        _ => false,
    }
}

const GPT2_U2B_INVALID: u16 = u16::MAX;

fn gpt2_byte_maps() -> ([char; 256], [u16; 324]) {
    let mut b2u = ['\0'; 256];
    let mut u2b = [GPT2_U2B_INVALID; 324];
    let mut extra = 0u32;
    for b in 0u32..256 {
        let ch = if (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b)
        {
            char::from_u32(b).unwrap()
        } else {
            let c = char::from_u32(256 + extra).unwrap();
            extra += 1;
            c
        };
        b2u[b as usize] = ch;
        u2b[ch as usize] = b as u16;
    }
    (b2u, u2b)
}

#[inline(always)]
fn decode_gpt2_bytes_stack(s: &str, u2b: &[u16; 324], out: &mut [u8]) -> Option<usize> {
    let mut n = 0usize;
    for ch in s.chars() {
        let idx = ch as usize;
        let b = *u2b.get(idx)?;
        if b == GPT2_U2B_INVALID || n >= out.len() {
            return None;
        }
        out[n] = b as u8;
        n += 1;
    }
    Some(n)
}

fn decode_gpt2_bytes_into(s: &str, u2b: &[u16; 324], out: &mut Vec<u8>) -> bool {
    out.clear();
    for ch in s.chars() {
        let Some(&b) = u2b.get(ch as usize) else {
            return false;
        };
        if b == GPT2_U2B_INVALID {
            return false;
        }
        out.push(b as u8);
    }
    true
}

/// Zero-copy `Cow<'de, str>` wrapper that truly borrows unescaped JSON strings
/// (`serde`'s built-in `Deserialize for Cow<str>` always allocates via `deserialize_string`).
pub(crate) struct BorrowedStr<'de>(pub(crate) Cow<'de, str>);

impl<'de: 'a, 'a> Deserialize<'de> for BorrowedStr<'a> {
    #[inline]
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct StrVisitor;
        impl<'de> serde::de::Visitor<'de> for StrVisitor {
            type Value = BorrowedStr<'de>;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a string")
            }
            #[inline]
            fn visit_borrowed_str<E: serde::de::Error>(
                self,
                v: &'de str,
            ) -> Result<Self::Value, E> {
                Ok(BorrowedStr(Cow::Borrowed(v)))
            }
            #[inline]
            fn visit_str<E: serde::de::Error>(self, v: &str) -> Result<Self::Value, E> {
                Ok(BorrowedStr(Cow::Owned(v.to_owned())))
            }
            #[inline]
            fn visit_string<E: serde::de::Error>(self, v: String) -> Result<Self::Value, E> {
                Ok(BorrowedStr(Cow::Owned(v)))
            }
        }
        deserializer.deserialize_str(StrVisitor)
    }
}

std::thread_local! {
    /// Byte length of the `tokenizer.json` currently being deserialized on this thread,
    /// used to pre-size `vocab` maps and `merges` vectors since `serde_json` yields no
    /// `size_hint()`.
    static JSON_BYTES_HINT: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[inline]
pub(crate) fn json_bytes_hint() -> usize {
    JSON_BYTES_HINT.with(std::cell::Cell::get)
}

/// Deserialize a Hugging Face `tokenizer.json` payload while exposing `bytes.len()` as a
/// panic-safe thread-local sizing hint to [`deserialize_vocab_map`] and [`deserialize_merges_vec`].
pub(crate) fn deserialize_hf_json<'a, T: Deserialize<'a>>(
    bytes: &'a [u8],
) -> Result<T, serde_json::Error> {
    struct Reset(usize);
    impl Drop for Reset {
        fn drop(&mut self) {
            JSON_BYTES_HINT.with(|c| c.set(self.0));
        }
    }
    let prev = JSON_BYTES_HINT.with(|c| c.replace(bytes.len()));
    let _reset = Reset(prev);
    serde_json::from_slice(bytes)
}

/// Deserialize a Hugging Face `vocab` JSON map directly into `FxHashMap<Cow<'de, str>, u32>`
/// without SipHash or per-key `String` allocations on unescaped entries.
pub(crate) fn deserialize_vocab_map<'de: 'a, 'a, D>(
    deserializer: D,
) -> Result<FxHashMap<Cow<'a, str>, u32>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    struct VocabVisitor;
    impl<'de> serde::de::Visitor<'de> for VocabVisitor {
        type Value = FxHashMap<Cow<'de, str>, u32>;
        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("a vocabulary map")
        }
        fn visit_map<A: serde::de::MapAccess<'de>>(
            self,
            mut map: A,
        ) -> Result<Self::Value, A::Error> {
            let cap = map
                .size_hint()
                .unwrap_or_else(|| (json_bytes_hint() / 72).min(262_144));
            let mut out = FxHashMap::with_capacity_and_hasher(cap, Default::default());
            while let Some((BorrowedStr(k), v)) = map.next_entry::<BorrowedStr<'de>, u32>()? {
                out.insert(k, v);
            }
            Ok(out)
        }
    }
    deserializer.deserialize_map(VocabVisitor)
}

/// Deserialize a Hugging Face BPE `merges` array with pre-sized capacity from `json_bytes_hint()`.
pub(crate) fn deserialize_merges_vec<'de: 'a, 'a, D>(
    deserializer: D,
) -> Result<Vec<RawMerge<'a>>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    struct MergesVisitor;
    impl<'de> serde::de::Visitor<'de> for MergesVisitor {
        type Value = Vec<RawMerge<'de>>;
        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("a sequence of BPE merge rules")
        }
        fn visit_seq<A: serde::de::SeqAccess<'de>>(
            self,
            mut seq: A,
        ) -> Result<Self::Value, A::Error> {
            let cap = seq
                .size_hint()
                .unwrap_or_else(|| (json_bytes_hint() / 64).min(524_288));
            let mut out = Vec::with_capacity(cap);
            while let Some(entry) = seq.next_element::<RawMerge<'de>>()? {
                out.push(entry);
            }
            Ok(out)
        }
    }
    deserializer.deserialize_seq(MergesVisitor)
}

enum BpeMergesInput<'a> {
    JsonChunks(Vec<crate::backends::hf_json::MergeChunk<'a>>),
    Parsed(&'a [RawMerge<'a>]),
}

#[derive(Deserialize)]
struct RawTokenizerMeta {
    #[serde(default)]
    added_tokens: Vec<RawAddedToken>,
    normalizer: Option<RawNormalizer>,
    pre_tokenizer: Option<RawPreTokenizer>,
    model: RawModelMeta,
}

#[derive(Deserialize)]
struct RawModelMeta {
    #[serde(rename = "type")]
    kind: Option<String>,
    dropout: Option<f32>,
    continuing_subword_prefix: Option<String>,
    end_of_word_suffix: Option<String>,
    ignore_merges: Option<bool>,
    unk_token: Option<String>,
    #[serde(default)]
    byte_fallback: bool,
}

#[derive(Deserialize)]
struct RawTokenizer<'a> {
    #[serde(default)]
    added_tokens: Vec<RawAddedToken>,
    normalizer: Option<RawNormalizer>,
    pre_tokenizer: Option<RawPreTokenizer>,
    #[serde(borrow)]
    model: RawModel<'a>,
}

#[derive(Deserialize)]
pub(crate) struct RawAddedToken {
    pub(crate) content: String,
    #[serde(default)]
    pub(crate) single_word: bool,
    #[serde(default)]
    pub(crate) lstrip: bool,
    #[serde(default)]
    pub(crate) rstrip: bool,
    #[serde(default)]
    pub(crate) normalized: Option<bool>,
    #[serde(default)]
    pub(crate) special: bool,
}

impl RawAddedToken {
    #[inline]
    pub(crate) fn is_normalized(&self) -> bool {
        self.normalized.unwrap_or(!self.special)
    }
}

#[derive(Deserialize)]
struct RawNormalizer {
    #[serde(rename = "type")]
    kind: String,
    #[serde(default)]
    normalizers: Vec<RawNormalizer>,
    pattern: Option<RawPattern>,
    content: Option<String>,
}

impl RawNormalizer {
    fn replaces(&self, input: &str, output: &str) -> bool {
        self.kind == "Replace"
            && self
                .pattern
                .as_ref()
                .is_some_and(|p| p.regex.is_none() && p.literal.as_deref() == Some(input))
            && self.content.as_deref() == Some(output)
    }
}

#[derive(Deserialize)]
struct RawPreTokenizer {
    #[serde(rename = "type")]
    kind: String,
    #[serde(default)]
    pretokenizers: Vec<RawPreTokenizer>,
    pattern: Option<RawPattern>,
    behavior: Option<String>,
    invert: Option<bool>,
    add_prefix_space: Option<bool>,
    use_regex: Option<bool>,
    individual_digits: Option<bool>,
}

#[derive(Deserialize)]
struct RawPattern {
    #[serde(rename = "String")]
    literal: Option<String>,
    #[serde(rename = "Regex")]
    regex: Option<String>,
}

#[derive(Deserialize)]
struct RawModel<'a> {
    #[serde(rename = "type")]
    kind: Option<String>,
    dropout: Option<f32>,
    continuing_subword_prefix: Option<String>,
    end_of_word_suffix: Option<String>,
    ignore_merges: Option<bool>,
    unk_token: Option<String>,
    #[serde(default)]
    byte_fallback: bool,
    #[serde(borrow, deserialize_with = "deserialize_vocab_map")]
    vocab: FxHashMap<Cow<'a, str>, u32>,
    #[serde(borrow, deserialize_with = "deserialize_merges_vec")]
    merges: Vec<RawMerge<'a>>,
}

/// Zero-copy BPE merge entry parsed directly from either `"a b"` or `["a", "b"]` without
/// `#[serde(untagged)]` intermediate `Content` buffering.
pub(crate) enum RawMerge<'de> {
    Str(Cow<'de, str>),
    Pair(Cow<'de, str>, Cow<'de, str>),
}

impl<'de: 'a, 'a> Deserialize<'de> for RawMerge<'a> {
    #[inline]
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct MergeVisitor;
        impl<'de> serde::de::Visitor<'de> for MergeVisitor {
            type Value = RawMerge<'de>;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a merge string or two-element string array")
            }
            #[inline]
            fn visit_borrowed_str<E: serde::de::Error>(
                self,
                v: &'de str,
            ) -> Result<Self::Value, E> {
                Ok(RawMerge::Str(Cow::Borrowed(v)))
            }
            #[inline]
            fn visit_str<E: serde::de::Error>(self, v: &str) -> Result<Self::Value, E> {
                Ok(RawMerge::Str(Cow::Owned(v.to_owned())))
            }
            #[inline]
            fn visit_string<E: serde::de::Error>(self, v: String) -> Result<Self::Value, E> {
                Ok(RawMerge::Str(Cow::Owned(v)))
            }
            #[inline]
            fn visit_seq<A: serde::de::SeqAccess<'de>>(
                self,
                mut seq: A,
            ) -> Result<Self::Value, A::Error> {
                let BorrowedStr(a) = seq
                    .next_element::<BorrowedStr<'de>>()?
                    .ok_or_else(|| serde::de::Error::invalid_length(0, &self))?;
                let BorrowedStr(b) = seq
                    .next_element::<BorrowedStr<'de>>()?
                    .ok_or_else(|| serde::de::Error::invalid_length(1, &self))?;
                if seq.next_element::<serde::de::IgnoredAny>()?.is_some() {
                    return Err(serde::de::Error::invalid_length(3, &self));
                }
                Ok(RawMerge::Pair(a, b))
            }
        }
        deserializer.deserialize_any(MergeVisitor)
    }
}

impl RawMerge<'_> {
    #[inline]
    pub(crate) fn as_pair(&self) -> Option<(&str, &str)> {
        match self {
            Self::Pair(a, b) => Some((a.as_ref(), b.as_ref())),
            Self::Str(s) => s.split_once(' '),
        }
    }
}

#[cfg(all(test, feature = "hf-tokenizers"))]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires cached HuggingFace tokenizer.json files"]
    fn native_hf_bpe_compares_tokenizers_crate_on_all_qualifying_repos() {
        const MULTILINE: &str =
            "I'll don't we've they're 1234567890 !@#$%^&*()\r\n\n\n   trailing   ";
        let cache = std::env::var("TOCOLO_TEST_CACHE").unwrap();
        let corpus = [
            "",
            " ",
            "hello world",
            "The quick brown fox jumps over the lazy dog. Café 南山 🧪 fn main() { println!(\"ok\"); }",
            MULTILINE,
            "e\u{07fd}\u{0301} \u{11935}\u{11930} e\u{08cf}\u{0301}",
            "e\u{301} vs é — NFC normalization check! 👨‍👩‍👧‍👦 🇺🇸 日本語 한국어 العربية",
            "<|im_start|>user\nHello!<|im_end|>\n<|im_start|>assistant\n",
            "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\nHi<|eot_id|>",
            "<think>reasoning 12345</think>  <|0.00|>  <|end|>  ",
            &"a".repeat(200),
            &"abab".repeat(40),
            &" ".repeat(120),
        ];

        let mut checked = 0usize;
        for (repo, pin) in crate::artifacts() {
            if pin.format.is_some() && pin.format.as_deref() != Some("canary_salm") {
                continue;
            }
            let path = std::path::Path::new(&cache).join(&pin.sha256);
            let Ok(bytes) = std::fs::read(&path) else {
                continue;
            };
            let extra =
                (pin.format.as_deref() == Some("canary_salm")).then_some("<|audioplaceholder|>");
            let Some(native) = ByteLevelBpe::try_load(&bytes, extra).unwrap() else {
                continue;
            };
            let mut hf = tokenizers::Tokenizer::from_bytes(&bytes).unwrap();
            if let Some(tok) = extra {
                hf.add_special_tokens([tokenizers::AddedToken::from(tok, true)])
                    .unwrap();
            }
            hf.with_padding(None);
            hf.with_truncation(None).unwrap();

            for text in &corpus {
                let expected = hf.encode_fast(*text, false).unwrap().len() as u64;
                let actual = native.count(text);
                if *text == MULTILINE && native.normalization == Normalization::LineEndsThenNfc {
                    // The same pinned file yields 30 on Python Tokenizers 0.22.2
                    // (Oniguruma's $ matches each line end) and 31 with fancy-regex
                    // (end of input). Keep both observations visible and unmodified.
                    assert_eq!((actual, expected), (30, 31), "{repo} line anchors");
                } else {
                    assert_eq!(actual, expected, "{repo} mismatch on {text:?}");
                }
            }
            checked += 1;
        }
        assert!(
            checked >= 115,
            "expected at least 115 qualifying HF BPE repos, checked {checked}"
        );
    }
}

#[cfg(test)]
mod unit_tests {
    use super::*;

    #[test]
    fn long_gaps_merge_as_one_piece_in_single_and_chained_splits() {
        use crate::backends::bpe::{DEEPSEEK_STAGE2_LITERAL_PAT_STR, FLINT_STAGE2_PAT_STR};
        let (bytes, _) = gpt2_byte_maps();
        let mut vocab: serde_json::Map<_, _> = bytes
            .into_iter()
            .enumerate()
            .map(|(id, c)| (c.to_string(), id.into()))
            .collect();
        // One merge for a pair of NUL bytes. Isolated gaps keep the entire
        // run, even when finding the next match would hit the regex limit.
        let nul = bytes[0].to_string();
        vocab.insert(nul.repeat(2), 256.into());
        let text = "\0".repeat(65_536);
        for pattern in [DEEPSEEK_STAGE2_LITERAL_PAT_STR, FLINT_STAGE2_PAT_STR] {
            let mut spec = serde_json::json!({
                "pre_tokenizer":{"type":"Sequence","pretokenizers":[
                    {"type":"Split","pattern":{"Regex":pattern},"behavior":"Isolated"},
                    {"type":"ByteLevel","add_prefix_space":false,"use_regex":false}
                ]},
                "model":{"type":"BPE","vocab":vocab,"merges":[[nul,nul]]}
            });
            for chained in [false, true] {
                if chained {
                    let digits = serde_json::json!({
                        "type":"Split","pattern":{"Regex":DIGITS_UP_TO_3_PAT},"behavior":"Isolated"
                    });
                    spec["pre_tokenizer"]["pretokenizers"]
                        .as_array_mut()
                        .unwrap()
                        .insert(0, digits);
                }
                let bpe = ByteLevelBpe::try_load(spec.to_string().as_bytes(), None)
                    .unwrap()
                    .unwrap();
                assert_eq!(bpe.count(&text), 32_768);
                let spans = bpe.token_spans(&text).unwrap();
                assert_eq!(spans.len(), 32_768);
                assert!(spans.iter().all(|span| span.len() == 2));
            }
        }
    }

    #[test]
    fn checkpoint_split_does_not_change_the_serialized_tokenizer() {
        let (bytes, _) = gpt2_byte_maps();
        let mut vocab: serde_json::Map<_, _> = bytes
            .into_iter()
            .enumerate()
            .map(|(id, c)| (c.to_string(), id.into()))
            .collect();
        vocab.insert("ab".into(), 256.into());
        let mut spec = serde_json::json!({
            "pre_tokenizer":{"type":"Sequence","pretokenizers":[
                {"type":"Split","pattern":{"Regex":"[a-z]"},"behavior":"Isolated"},
                {"type":"ByteLevel","add_prefix_space":false,"use_regex":false}
            ]},
            "model":{"type":"BPE","vocab":vocab,"merges":[["a","b"]]}
        });
        let load = |spec: &serde_json::Value, pat| {
            ByteLevelBpe::try_load_configured(spec.to_string().as_bytes(), None, pat).unwrap()
        };
        assert_eq!(load(&spec, None).unwrap().count("ab"), 2);
        assert_eq!(load(&spec, Some("[a-z]+")).unwrap().count("ab"), 1);
        spec["pre_tokenizer"]["pretokenizers"][0]["invert"] = true.into();
        assert!(load(&spec, Some("[a-z]+")).is_none());
    }

    #[test]
    fn missing_controls_apply_between_split_and_merge() {
        let (bytes, _) = gpt2_byte_maps();
        let mut vocab: serde_json::Map<_, _> = bytes
            .into_iter()
            .enumerate()
            .filter(|&(id, _)| id != 1)
            .map(|(id, c)| (c.to_string(), id.into()))
            .collect();
        vocab.insert("!!".into(), 256.into());
        vocab.insert("ab".into(), 257.into());
        let mut spec = serde_json::json!({
            "pre_tokenizer":{"type":"Sequence","pretokenizers":[
                {"type":"Split","pattern":{"Regex":"[a-z]+"},"behavior":"Isolated","invert":false},
                {"type":"ByteLevel","add_prefix_space":false,"use_regex":false}
            ]},
            "model":{"type":"BPE","vocab":vocab,"merges":[["!","!"],["a","b"]]}
        });
        let c = crate::Counter::from_tokenizer_bytes(
            "skip-controls",
            crate::CustomFormat::HuggingFaceJson,
            spec.to_string().as_bytes(),
        )
        .unwrap();
        for (s, expected) in [
            ("\x01", 0),
            ("!\x01!", 1),
            ("a\x01b", 2),
            ("ab", 1),
            ("\0", 1),
        ] {
            assert_eq!(c.text_tokens(s).unwrap(), expected);
            assert!(c.fits(s, expected).unwrap());
            assert_eq!(c.truncate(s, expected).unwrap(), s);
        }
        assert!(c.token_spans("!\x01!").is_err());
        assert_eq!(c.token_spans("!!").unwrap(), vec![0..2]);
        for (field, value) in [("unk_token", "a".into()), ("byte_fallback", true.into())] {
            let mut unsupported = spec.clone();
            unsupported["model"][field] = value;
            assert!(
                ByteLevelBpe::try_load(unsupported.to_string().as_bytes(), None)
                    .unwrap()
                    .is_none()
            );
        }
        spec["model"]["vocab"].as_object_mut().unwrap().remove("a");
        assert!(
            ByteLevelBpe::try_load(spec.to_string().as_bytes(), None)
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn sparse_ignore_merges_checks_the_original_piece_before_omitting_symbols() {
        let (map, _) = gpt2_byte_maps();
        let mut vocab: serde_json::Map<_, _> = map
            .iter()
            .enumerate()
            .filter(|&(b, _)| !matches!(b, 1 | 0xf1 | 0xf4))
            .map(|(b, c)| (c.to_string(), b.into()))
            .collect();
        // A whole token can be unreachable from the merge table.
        for (n, text) in ["??", "!\x01?", "\u{40000}", "!!"].into_iter().enumerate() {
            let symbol = text.bytes().map(|b| map[b as usize]).collect::<String>();
            vocab.insert(symbol, (n + 256).into());
        }
        let spec = serde_json::json!({
            "pre_tokenizer":{"type":"Sequence","pretokenizers":[
                {"type":"Split","pattern":{"Regex":"[a-z]+"},"behavior":"Isolated","invert":false},
                {"type":"ByteLevel","add_prefix_space":false,"use_regex":false}
            ]},
            "model":{"type":"BPE","vocab":vocab,"merges":[["!","!"]],"ignore_merges":true}
        });
        let bpe = ByteLevelBpe::try_load(spec.to_string().as_bytes(), None)
            .unwrap()
            .unwrap();
        for (text, count) in [
            ("\x01", 0),
            ("??", 1),
            ("!\x01?", 1), // whole before filtering
            ("?\x01?", 2), // no second lookup for the filtered "??"
            ("!\x01!", 1), // normal merge after filtering
            ("\u{40000}", 1),
            ("\u{40001}", 3),
            ("\u{10ffff}", 3),
            ("\u{fffff}", 4),
        ] {
            assert_eq!(bpe.count(text), count, "{text:?}");
        }
        assert_eq!(bpe.count(&"!\x01".repeat(140)), 70);
        assert!(bpe.token_spans("\u{40001}").is_none());
        assert!(bpe.budget_prefix_hint("a\u{40001}", 1).is_none());
        assert!(bpe.token_spans("safe").is_some());
    }

    #[test]
    fn removed_splitter_can_fit_nonempty_input_in_zero_tokens() {
        let vocab: serde_json::Map<_, _> = gpt2_byte_maps()
            .0
            .into_iter()
            .enumerate()
            .map(|(id, c)| (c.to_string(), id.into()))
            .collect();
        let spec = serde_json::json!({
            "pre_tokenizer":{"type":"Sequence","pretokenizers":[
                {"type":"Split","pattern":{"Regex":"[a-z]+"},"behavior":"Removed","invert":true},
                {"type":"ByteLevel","add_prefix_space":false,"use_regex":false}
            ]},
            "model":{"type":"BPE","vocab":vocab,"merges":[]}
        });
        let c = crate::Counter::from_tokenizer_bytes(
            "lowercase",
            crate::CustomFormat::HuggingFaceJson,
            spec.to_string().as_bytes(),
        )
        .unwrap();
        for text in ["!!", "한", "A\nB"] {
            assert_eq!(c.text_tokens(text).unwrap(), 0);
            assert!(c.fits(text, 0).unwrap());
            assert_eq!(c.truncate(text, 0).unwrap(), text);
        }
        assert!(!c.fits("!a", 0).unwrap());
        assert_eq!(c.truncate("!a", 0).unwrap(), "!");
        assert_eq!(c.token_spans("!a").unwrap(), vec![1..2]);
    }

    #[test]
    fn nfc_matches_hugging_face_unicode_version() {
        // These started combining after Unicode 9. Keep HF's split forms,
        // including when the next combining character can modify a Latin base.
        for text in [
            "e\u{07fd}\u{0301}",
            "\u{11935}\u{11930}",
            "e\u{08cf}\u{0301}",
        ] {
            assert!(is_already_nfc(text));
            assert_eq!(Normalization::Nfc.apply(text), text);
            let source = format!("{}{}{}e\u{301}", "x".repeat(255), text, "z".repeat(512));
            assert_eq!(
                Normalization::Nfc.apply(&source),
                format!("{}{}{}é", "x".repeat(255), text, "z".repeat(512))
            );
        }
    }

    #[test]
    fn retrieval_unescapes_once_after_matching_markers() {
        let vocab: serde_json::Map<_, _> = gpt2_byte_maps()
            .0
            .into_iter()
            .enumerate()
            .map(|(id, c)| (c.to_string(), id.into()))
            .collect();
        let mut spec = serde_json::json!({
            "normalizer":{"type":"Sequence","normalizers":[
                {"type":"Replace","pattern":{"String":"[\u{200c}"},"content":"["},
                {"type":"Replace","pattern":{"String":"<\u{200c}"},"content":"<"}
            ]},
            "added_tokens":[{"id":256,"content":"[IMG]","normalized":false,"special":true}],
            "pre_tokenizer":{"type":"ByteLevel","add_prefix_space":false,"use_regex":true},
            "model":{"type":"BPE","vocab":vocab,"merges":[]}
        });
        let bytes = serde_json::to_vec(&spec).unwrap();
        let native = ByteLevelBpe::try_load(&bytes, None).unwrap().unwrap();
        assert_eq!(native.count("[IMG]"), 1);
        assert_eq!(native.count("[\u{200c}IMG]"), 5);
        assert_eq!(native.count("[IMG]<\u{200c}x>"), 4);
        assert_eq!(native.count("[\u{200c}\u{200c}"), 4);
        assert_eq!(native.count("x\u{200c}"), 4);
        assert!(native.token_spans("[\u{200c}IMG]").is_none());
        assert!(native.token_spans("x\u{200c}").is_some());
        assert!(native.budget_prefix_hint("[\u{200c}IMG]", 0).is_none());
        spec["normalizer"]["normalizers"][1]["content"] = "wrong".into();
        assert!(
            ByteLevelBpe::try_load(&serde_json::to_vec(&spec).unwrap(), None)
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn nfkc_hangul_shortcut_excludes_jamo_and_compatibility_forms() {
        let syllables: String = ('\u{ac00}'..='\u{d7a3}').collect();
        assert!(is_nfkc(&syllables));
        assert!(matches!(
            Normalization::Nfkc.apply(&syllables),
            Cow::Borrowed(_)
        ));
        for (source, expected) in [("각", "각"), ("ㄱㅏ", "가"), ("Ａ가", "A가")] {
            assert_eq!(Normalization::Nfkc.apply(source), expected);
        }
    }

    #[test]
    fn nfkc_runs_after_raw_tokens_and_preserves_source_coordinates() {
        let mut vocab: serde_json::Map<_, _> = gpt2_byte_maps()
            .0
            .into_iter()
            .enumerate()
            .map(|(id, c)| (c.to_string(), id.into()))
            .collect();
        vocab.insert("AB".into(), 256.into());
        let mut spec = serde_json::json!({
            "normalizer":{"type":"NFKC"},
            "added_tokens":[{"id":257,"content":"[BOS]","normalized":false,"special":true}],
            "pre_tokenizer":{"type":"Sequence","pretokenizers":[
                {"type":"Digits","individual_digits":true},
                {"type":"ByteLevel","add_prefix_space":false,"use_regex":true}
            ]},
            "model":{"type":"BPE","vocab":vocab,"merges":[["A","B"]]}
        });
        let bytes = serde_json::to_vec(&spec).unwrap();
        let native = ByteLevelBpe::try_load(&bytes, None).unwrap().unwrap();
        assert!(!native.can_nl_split() && !native.can_inline_split());
        assert_eq!(native.count("[BOS]"), 1);
        assert_eq!(native.count_ordinary("[BOS]"), 5);
        assert!(native.budget_prefix_hint("A１", 0).is_none());
        let c = crate::Counter::from_tokenizer_bytes(
            "nfkc",
            crate::CustomFormat::HuggingFaceJson,
            &bytes,
        )
        .unwrap();
        assert!(!c.bytes_upper_bound_tokens());
        assert_eq!(c.token_spans("AB가").unwrap(), [0..2, 2..3, 3..4, 4..5]);
        // Full-width letters can merge, compatibility Jamo compose, and
        // the corporation sign expands to more tokens than source bytes.
        for (text, expected) in [
            ("ＡＢ", 1),
            ("ㄱㅏ", 3),
            ("각", 3),
            ("㈜", 5),
            ("[ＢＯＳ]", 5),
        ] {
            assert_eq!(c.text_tokens(text).unwrap(), expected);
            assert!(c.token_spans(text).is_err());
            assert!(c.fits(text, expected).unwrap());
            assert!(!c.fits(text, expected - 1).unwrap());
            assert_eq!(c.truncate(text, expected).unwrap(), text);
        }
        spec["added_tokens"][0]["normalized"] = true.into();
        let normalized = ByteLevelBpe::try_load(spec.to_string().as_bytes(), None)
            .unwrap()
            .unwrap();
        assert_eq!(normalized.count("[ＢＯＳ]"), 1);
        assert!(normalized.budget_prefix_hint("[BOＳ]", 1).is_none());
    }

    fn literal_bpe() -> serde_json::Value {
        let mut vocab: serde_json::Map<_, _> = gpt2_byte_maps()
            .0
            .into_iter()
            .enumerate()
            .map(|(id, c)| (c.to_string(), id.into()))
            .collect();
        for (id, token) in ["ab", "a.", "ĊĊ"].into_iter().enumerate() {
            vocab.insert(token.into(), (256 + id).into());
        }
        let marker = |id: u32, content: &str, normalized: bool| {
            serde_json::json!({"id":id,"content":content,"normalized":normalized,"special":!normalized,
                "single_word":false,"lstrip":false,"rstrip":false})
        };
        serde_json::json!({
            "normalizer":{"type":"NFKC"},
            "added_tokens":[marker(259, "[RAW]", false), marker(260, "<ｘ_0>", true), marker(261, " <", true)],
            "pre_tokenizer":{"type":"Sequence","pretokenizers":[
                {"type":"Split","pattern":{"String":"DROP1ME"},"behavior":"Removed","invert":false},
                {"type":"Digits","individual_digits":true},
                {"type":"Split","pattern":{"String":"."},"behavior":"Isolated","invert":false},
                {"type":"Split","pattern":{"String":"\n"},"behavior":"Isolated","invert":false},
                {"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false}
            ]},
            "model":{"type":"BPE","vocab":vocab,"merges":[["a","b"],["a","."],["Ċ","Ċ"]]}
        })
    }

    #[test]
    fn digit_runs_respect_split_rules_and_added_tokens() {
        use crate::backends::bpe::{LLAMA3_PAT_STR, QWEN_4_PAT_STR, TEKKEN_V7_PAT_STR};
        let mut spec = literal_bpe();
        spec["normalizer"] = serde_json::Value::Null;
        spec["added_tokens"][0]["content"] = "234".into();
        spec["model"]["vocab"]["12"] = 262.into();
        spec["model"]["merges"] = serde_json::json!([["1", "2"]]);
        for (pattern, pair_tokens) in [
            (QWEN_4_PAT_STR, 2),
            (TEKKEN_V7_PAT_STR, 2),
            (LLAMA3_PAT_STR, 1),
        ] {
            spec["pre_tokenizer"]["pretokenizers"] = serde_json::json!([
                {"type":"Split","pattern":{"Regex":pattern},"behavior":"Isolated"},
                {"type":"ByteLevel","add_prefix_space":false,"use_regex":false}
            ]);
            let bpe = ByteLevelBpe::try_load(spec.to_string().as_bytes(), None)
                .unwrap()
                .unwrap();
            assert_eq!(bpe.count("12"), pair_tokens);
            assert_eq!(bpe.count("12345"), 3); // "1", "234", "5"
            let text = "12".repeat(4096) + "한234１２";
            assert_eq!(
                bpe.count(&text),
                bpe.token_spans(&text).unwrap().len() as u64
            );
        }
    }

    #[test]
    fn two_byte_pieces_distinguish_vocab_entries_from_merges() {
        let mut spec = literal_bpe();
        spec["model"]["vocab"]["bc"] = 262.into();
        spec["model"]["vocab"]["abc"] = 263.into();
        spec["model"]["merges"] = serde_json::json!([["a", "b"], ["ab", "c"]]);
        for ignore in [false, true] {
            spec["model"]["ignore_merges"] = ignore.into();
            let bytes = serde_json::to_vec(&spec).unwrap();
            let native = ByteLevelBpe::try_load(&bytes, None).unwrap().unwrap();
            #[cfg(feature = "hf-tokenizers")]
            let reference = tokenizers::Tokenizer::from_bytes(&bytes).unwrap();
            for (text, expected) in [
                ("ab", 1),
                ("bc", if ignore { 1 } else { 2 }),
                ("ca", 2),
                ("abc", 1),
            ] {
                #[cfg(feature = "hf-tokenizers")]
                assert_eq!(reference.encode_fast(text, false).unwrap().len(), expected);
                assert_eq!(native.count(text), expected as u64);
                assert_eq!(native.token_spans(text).unwrap().len(), expected);
            }
        }
    }

    #[test]
    fn literal_splits_and_nfkc_markers_respect_source_boundaries() {
        let bytes = serde_json::to_vec(&literal_bpe()).unwrap();
        let native = ByteLevelBpe::try_load(&bytes, None).unwrap().unwrap();
        assert!(!native.can_nl_split() && !native.can_inline_split());
        assert!(native.can_erase_input());
        let c = crate::Counter::from_tokenizer_bytes(
            "literal",
            crate::CustomFormat::HuggingFaceJson,
            &bytes,
        )
        .unwrap();
        #[cfg(feature = "hf-tokenizers")]
        let reference = tokenizers::Tokenizer::from_bytes(&bytes).unwrap();
        for (text, expected) in [
            ("ab", 1),
            ("a.", 2),
            ("\n\n", 2),
            ("[RAW]", 1),
            ("[RAＷ]", 5),
            ("<x_0>", 1),
            ("<x_０>", 1),
            (" <x_0>", 5),
            ("DROP1MEDROP1ME", 0),
            ("DROP1MＥ", 0),
            ("aDROP1MEb", 2),
            ("DROP1MEab", 1),
        ] {
            #[cfg(feature = "hf-tokenizers")]
            assert_eq!(
                reference.encode_fast(text, false).unwrap().len() as u64,
                expected
            );
            assert_eq!(c.text_tokens(text).unwrap(), expected, "{text:?}");
            for cap in 0..=expected + 1 {
                assert_eq!(c.fits(text, cap).unwrap(), expected <= cap, "{text:?}");
                let prefix = c.truncate(text, cap).unwrap();
                assert!(c.text_tokens(prefix).unwrap() <= cap);
                assert_eq!(prefix == text, expected <= cap);
            }
        }
        assert_eq!(native.count_ordinary("<x_0>"), 5);
        assert_eq!(
            c.token_spans("aDROP1MEab<x_0>").unwrap(),
            [0..1, 8..10, 10..15]
        );
        assert!(c.token_spans("DROP1MＥ").is_err());
        // The later compatibility character completes a marker that the
        // first digit-split pieces alone would falsely count as overflow.
        assert!(native.budget_prefix_hint("DROP1MＥ", 0).is_none());
        assert!(native.budget_prefix_hint("<x_0＞", 1).is_none());
        let text = "abDROP1ME<x_0>[RAW]\n".repeat(96);
        let chunks = c
            .chunk_with(
                &text,
                crate::ChunkOptions {
                    max_tokens: 7,
                    ..Default::default()
                },
            )
            .unwrap();
        let mut cursor = 0;
        for chunk in chunks {
            assert_eq!(chunk.start_byte, cursor);
            assert_eq!(chunk.tokens, c.text_tokens(chunk.text).unwrap());
            assert!(chunk.tokens <= 7);
            cursor = chunk.end_byte;
        }
        assert_eq!(cursor, text.len());
    }

    #[test]
    fn stripped_whitespace_can_extend_past_marker_lookahead() {
        let mut spec = literal_bpe();
        spec["added_tokens"][1]["lstrip"] = true.into();
        let native = ByteLevelBpe::try_load(spec.to_string().as_bytes(), None)
            .unwrap()
            .unwrap();
        let text = "\n".repeat(512) + "<x_0＞";
        assert_eq!(native.count(&text), 1);
        assert!(native.budget_prefix_hint(&text, 1).is_none());
    }

    #[test]
    fn literal_splits_keep_partial_utf8_matches_and_original_offsets() {
        let stages = [
            PreTokStage::Literal {
                marker: "한글".into(),
                removed: true,
            },
            PreTokStage::Literal {
                marker: "\n".into(),
                removed: false,
            },
        ];
        let mut spans = Vec::new();
        assert!(visit_stages(
            &stages,
            "한자\n$한글abcdef",
            7,
            &mut |a, b| {
                spans.push(a..b);
                true
            }
        ));
        assert_eq!(spans, [7..13, 13..14, 14..15, 21..27]);
    }

    #[test]
    fn literal_split_and_nfkc_marker_limits() {
        let mut spec = literal_bpe();
        for marker in [String::new(), "a".repeat(8193)] {
            spec["pre_tokenizer"]["pretokenizers"][0]["pattern"]["String"] = marker.into();
            let bytes = serde_json::to_vec(&spec).unwrap();
            assert!(
                crate::Counter::from_tokenizer_bytes(
                    "literal",
                    crate::CustomFormat::HuggingFaceJson,
                    &bytes
                )
                .is_err()
            );
        }
        let mut spec = literal_bpe();
        spec["pre_tokenizer"]["pretokenizers"][0]["invert"] = true.into();
        assert!(
            ByteLevelBpe::try_load(spec.to_string().as_bytes(), None)
                .unwrap()
                .is_none()
        );
        let mut spec = literal_bpe();
        // U+FDFA expands under NFKC even when its input fits the limit.
        for marker in ["a".repeat(1025), "\u{fdfa}".repeat(64)] {
            spec["added_tokens"][1]["content"] = marker.into();
            assert!(ByteLevelBpe::try_load(spec.to_string().as_bytes(), None).is_err());
        }
    }

    #[test]
    fn recognizes_only_the_supported_line_end_sequence() {
        let parse = |spec: &str| {
            let spec = serde_json::from_str(spec).unwrap();
            Normalization::parse(Some(&spec)).unwrap()
        };
        let spec = r#"{"type":"Sequence","normalizers":[
            {"type":"Replace","pattern":{"Regex":"\\n$"},"content":""},{"type":"NFC"}]}"#;
        let normalizer = parse(spec).unwrap();
        assert!(normalizer == Normalization::LineEndsThenNfc);
        for (text, expected) in [
            ("a\n\n\nb\n\n", "a\nb"),
            ("\n\n\r\n\n", "\n\r"),
            (" \n ", " \n "),
            ("\n\n", ""),
            ("e\u{301}\n", "é"),
        ] {
            assert_eq!(normalizer.apply(text), expected);
        }
        assert!(parse(&spec.replace("Regex", "String")).is_none());
        assert!(parse(&spec.replace("NFC", "NFKC")).is_none());
        assert!(parse(&spec.replace("n$", "r$")).is_none());
        assert!(parse(&spec.replace(r#""content":"""#, r#""content":" ""#)).is_none());
    }

    #[test]
    fn cjk_and_gapped_splits_preserve_digit_groups_or_skip_them() {
        use crate::backends::bpe::{DEEPSEEK_STAGE2_LITERAL_PAT_STR, FLINT_STAGE2_PAT_STR};
        for pattern in [DEEPSEEK_STAGE2_LITERAL_PAT_STR, FLINT_STAGE2_PAT_STR] {
            for isolated_gaps in [true, false] {
                let stages = [
                    PreTokStage::DigitsUpTo3,
                    PreTokStage::NonAsciiRun,
                    PreTokStage::Split {
                        fast_ascii: CoreBPE::detect_fast_path(pattern),
                        pattern: pattern.into(),
                        regex: OnceLock::new(),
                        isolated_gaps,
                    },
                ];
                let mut got = Vec::new();
                assert!(visit_stages(&stages, "A1234東56", 7, &mut |s, e| {
                    got.push(s..e);
                    true
                }));
                if isolated_gaps {
                    assert_eq!(got, [7..8, 8..11, 11..12, 12..15, 15..17]);
                } else {
                    assert_eq!(got, [7..8, 12..15]);
                }
                assert_eq!(
                    visit_stages(&stages, "123", 0, &mut |_, _| false),
                    !isolated_gaps
                );
            }
        }
    }

    #[test]
    fn cohere_decimal_split_preserves_long_gaps_and_word_boundaries() {
        let spec = serde_json::from_value(serde_json::json!({
            "type":"Sequence","pretokenizers":[
                {"type":"Split","pattern":{"Regex":COHERE_DIGITS_PAT},"behavior":"Isolated"},
                {"type":"ByteLevel","add_prefix_space":false,"use_regex":false}
            ]
        }))
        .unwrap();
        let stages = parse_bytelevel_pretokenizer(&spec).unwrap().unwrap();
        let check = |s: &str, expected: &[&str]| {
            let mut got = Vec::new();
            assert!(visit_stages(&stages, s, 0, &mut |a, b| {
                got.push(&s[a..b]);
                true
            }));
            assert_eq!(got, expected);
        };
        // Hugging Face tokenizers 0.22.2 and 0.23.3, Oniguruma Split.
        let long = " a".repeat(65_536);
        check(&long, &[&long]);
        check(
            "x1234a 12345!٤𝟝６7",
            &["x1234a ", "12", "345", "!", "٤", "𝟝６7"],
        );
        check("123a456!7890", &["123a", "456", "!", "7", "890"]);
        check("1234!12?3456_", &["1", "234", "!", "12", "?3456_"]);
        for suffix in ["_", "⁀", "²", "Ⅶ", "\u{301}", "한"] {
            let s = format!("x1234{suffix}");
            check(&s, &[&s]);
        }
        for suffix in [" ", "!", "🧻", "\u{200c}", "\u{200d}", "௰"] {
            check(&format!("x1234{suffix}"), &["x", "1", "234", suffix]);
        }
    }

    #[test]
    fn pure_rust_digits_up_to_3_and_cjk_kana_run_match_fancy_regex() {
        let samples = [
            "",
            "plain ascii without numbers",
            "1 12 123 1234 1234567 abc12345def",
            "Arabic ١٢٣٤٥ mixed 1٢3456 ½¾ ①②③④",
            "Hello 日本語ひらがなカタカナ world! 漢字123テスト\u{4DFF}\u{4E00}\u{9FA5}\u{9FA6}🚀",
            "Mixed café \u{303F}\u{3040}\u{309F}\u{30A0}\u{30FF}\u{3100} 한글",
        ];
        let re_digits = compile_bounded_fancy_regex(DIGITS_UP_TO_3_PAT).unwrap();
        let re_cjk = compile_bounded_fancy_regex(CJK_KANA_RUN_PAT).unwrap();
        let regex_collect = |re: &Regex, text: &str| -> Vec<(usize, usize)> {
            let mut out = Vec::new();
            let mut pos = 0usize;
            for mat in re.find_iter(text) {
                let m = mat.unwrap();
                if m.start() > pos {
                    out.push((pos, m.start()));
                }
                if m.end() > m.start() {
                    out.push((m.start(), m.end()));
                }
                pos = m.end();
            }
            if pos < text.len() {
                out.push((pos, text.len()));
            }
            out
        };
        for &s in &samples {
            let mut got_d = Vec::new();
            visit_stages(&[PreTokStage::DigitsUpTo3], s, 0, &mut |a, b| {
                got_d.push((a, b));
                true
            });
            assert_eq!(got_d, regex_collect(&re_digits, s), "DigitsUpTo3 on {s:?}");

            let mut got_c = Vec::new();
            visit_stages(&[PreTokStage::NonAsciiRun], s, 0, &mut |a, b| {
                got_c.push((a, b));
                true
            });
            assert_eq!(got_c, regex_collect(&re_cjk, s), "NonAsciiRun on {s:?}");
        }
    }

    #[test]
    fn nfkc_budget_prefix_hint_does_not_false_reject_before_spacing_diacritics() {
        // Minimal NFKC ByteLevel BPE where 4 spaces merge to 1 token, 2 spaces merge to 1 token
        // (no 3-space merge), and " \u{0308}" / " \u{0301}" each merge to 1 token.
        // Without NFKC, `\s+(?!\S)|\s+` splits "    \u{00A8}" into "   " (2 tokens) + " \u{00A8}"
        // (3 tokens), whereas NFKC expands U+00A8 -> " \u{0308}", so `\s+(?!\S)` splits into
        // "    " (1 token) + " \u{0308}" (1 token) = 2 tokens total.
        let (bytes, _) = gpt2_byte_maps();
        let sym = |raw: &[u8]| -> String { raw.iter().map(|&b| bytes[usize::from(b)]).collect() };
        let mut vocab: serde_json::Map<_, _> = bytes
            .into_iter()
            .enumerate()
            .map(|(id, c)| (c.to_string(), id.into()))
            .collect();
        let mut merges = Vec::new();
        let mut next_id = 256u32;
        let mut add_merge = |left: &[u8], right: &[u8]| {
            let l = sym(left);
            let r = sym(right);
            vocab.insert(format!("{l}{r}"), next_id.into());
            next_id += 1;
            merges.push(serde_json::json!([l, r]));
        };
        add_merge(b" ", b" ");
        add_merge(b"  ", b"  ");
        add_merge(
            "\u{0308}".as_bytes()[..1].as_ref(),
            &"\u{0308}".as_bytes()[1..],
        );
        add_merge(b" ", "\u{0308}".as_bytes());
        add_merge(
            "\u{0301}".as_bytes()[..1].as_ref(),
            &"\u{0301}".as_bytes()[1..],
        );
        add_merge(b" ", "\u{0301}".as_bytes());

        let spec = serde_json::json!({
            "version": "1.0",
            "normalizer": {"type": "NFKC"},
            "pre_tokenizer": {
                "type": "Sequence",
                "pretokenizers": [
                    {
                        "type": "Split",
                        "pattern": {"Regex": GPT2_BYTELEVEL_PAT_STR},
                        "behavior": "Isolated",
                        "invert": false
                    },
                    {
                        "type": "ByteLevel",
                        "add_prefix_space": false,
                        "trim_offsets": true,
                        "use_regex": false
                    }
                ]
            },
            "model": {
                "type": "BPE",
                "vocab": vocab,
                "merges": merges
            }
        });
        let raw_json = spec.to_string();
        let bpe = ByteLevelBpe::try_load(raw_json.as_bytes(), None)
            .unwrap()
            .unwrap();
        for text in ["    \u{00A8}", "    \u{00B4}"] {
            assert_eq!(bpe.count(text), 2, "NFKC count for {text:?}");
            assert!(
                bpe.budget_prefix_hint(text, 2).is_none(),
                "must not return false Exceeded hint before spacing NFKC scalar in {text:?}"
            );
        }
        let counter = crate::Counter::from_tokenizer_bytes(
            "nfkc-spacing-test",
            crate::CustomFormat::HuggingFaceJson,
            raw_json.as_bytes(),
        )
        .unwrap();
        for text in ["    \u{00A8}", "    \u{00B4}"] {
            assert!(counter.fits(text, 2).unwrap(), "fits failed for {text:?}");
            assert_eq!(counter.truncate(text, 2).unwrap(), text);
        }
    }

    #[test]
    fn deepseek_digits_fused_ascii_matches_staged_splitter() {
        let deepseek_stage = PreTokStage::Split {
            pattern: crate::backends::bpe::DEEPSEEK_STAGE2_PAT_STR.to_owned(),
            regex: OnceLock::new(),
            fast_ascii: AsciiFastPath::Gapped(GapPattern::DeepSeek),
            isolated_gaps: true,
        };
        let stages_up_to_3 = [
            PreTokStage::DigitsUpTo3,
            PreTokStage::NonAsciiRun,
            PreTokStage::Split {
                pattern: crate::backends::bpe::DEEPSEEK_STAGE2_PAT_STR.to_owned(),
                regex: OnceLock::new(),
                fast_ascii: AsciiFastPath::Gapped(GapPattern::DeepSeek),
                isolated_gaps: true,
            },
        ];
        let stages_single = [
            PreTokStage::Digits {
                individual_digits: true,
            },
            PreTokStage::NonAsciiRun,
            deepseek_stage,
        ];

        let run_fused = |text: &str, single_digits: bool| -> Vec<(usize, usize)> {
            let bytes = text.as_bytes();
            let mut out = Vec::new();
            let mut pos = 0usize;
            let mut gap_start = 0usize;
            while pos < bytes.len() {
                if let Some(end) =
                    crate::backends::bpe::deepseek_digits_ascii_next(bytes, pos, single_digits)
                {
                    if gap_start < pos {
                        out.push((gap_start, pos));
                    }
                    out.push((pos, end));
                    pos = end;
                    gap_start = end;
                } else {
                    pos += 1;
                }
            }
            if gap_start < bytes.len() {
                out.push((gap_start, bytes.len()));
            }
            out
        };

        let run_staged = |stages: &[PreTokStage], text: &str| -> Vec<(usize, usize)> {
            let mut out = Vec::new();
            visit_stages(stages, text, 0, &mut |s, e| {
                out.push((s, e));
                true
            });
            out
        };

        let tricky = [
            "",
            " ",
            "   ",
            "  3",
            "  12345",
            "  \n  3",
            "  \r\n  3",
            "\x00\x01a",
            "\x00\x013",
            "\x00  3",
            "!abc",
            "3abc",
            "a  1234  b",
            "  !3",
            "   \n   \r\n",
            "fn main() { let x = 123456; }\n  // 42\n",
        ];
        for s in tricky {
            assert_eq!(
                run_fused(s, false),
                run_staged(&stages_up_to_3, s),
                "DigitsUpTo3 mismatch on {s:?}"
            );
            assert_eq!(
                run_fused(s, true),
                run_staged(&stages_single, s),
                "Digits(single) mismatch on {s:?}"
            );
        }

        // Exhaustive all 1..=3 byte combinations over representative ASCII classes.
        let alphabet = b" \t\n\r'!./09AaZz\x00\x7f";
        let mut buf = [0u8; 3];
        for &a in alphabet {
            buf[0] = a;
            let s1 = std::str::from_utf8(&buf[..1]).unwrap();
            assert_eq!(run_fused(s1, false), run_staged(&stages_up_to_3, s1));
            assert_eq!(run_fused(s1, true), run_staged(&stages_single, s1));
            for &b in alphabet {
                buf[1] = b;
                let s2 = std::str::from_utf8(&buf[..2]).unwrap();
                assert_eq!(run_fused(s2, false), run_staged(&stages_up_to_3, s2));
                assert_eq!(run_fused(s2, true), run_staged(&stages_single, s2));
                for &c in alphabet {
                    buf[2] = c;
                    let s3 = std::str::from_utf8(&buf[..3]).unwrap();
                    assert_eq!(
                        run_fused(s3, false),
                        run_staged(&stages_up_to_3, s3),
                        "DigitsUpTo3 mismatch on triple {s3:?}"
                    );
                    assert_eq!(
                        run_fused(s3, true),
                        run_staged(&stages_single, s3),
                        "Digits(single) mismatch on triple {s3:?}"
                    );
                }
            }
        }

        // Pseudo-random multi-byte ASCII sequences covering multi-digit runs, spaces, controls.
        let mut rng = 0x5EED_CAFE_1234_5678u64;
        for _ in 0..1_000 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            let len = ((rng >> 32) as usize) % 28 + 1;
            let mut bytes = Vec::with_capacity(len);
            for _ in 0..len {
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
                bytes.push(alphabet[((rng >> 32) as usize) % alphabet.len()]);
            }
            let s = std::str::from_utf8(&bytes).unwrap();
            assert_eq!(
                run_fused(s, false),
                run_staged(&stages_up_to_3, s),
                "DigitsUpTo3 mismatch on random {s:?}"
            );
            assert_eq!(
                run_fused(s, true),
                run_staged(&stages_single, s),
                "Digits(single) mismatch on random {s:?}"
            );
        }
    }

    #[test]
    fn added_matcher_prefilters_match_unfiltered_aho_corasick() {
        let collect = |m: &AddedMatcher, text: &str| -> Vec<(bool, usize, usize)> {
            let mut out = Vec::new();
            m.for_each_part(text, |is_added, s, e| {
                out.push((is_added, s, e));
                true
            });
            out
        };

        let make_unfiltered = |entries: &[(&str, AddedFlags)]| -> AddedMatcher {
            let mut m = AddedMatcher::build(entries).unwrap().unwrap();
            m.ac = AhoCorasick::builder()
                .match_kind(MatchKind::LeftmostLongest)
                .build(entries.iter().map(|&(lit, _)| lit))
                .unwrap();
            m.prefilter = AddedPrefilter::None;
            m.split_runs = None;
            m
        };

        let common_prefix: Vec<String> = (0..70).map(|i| format!("<|tok_{i}|>")).collect();
        let mut first1: Vec<String> = (0..70)
            .map(|i| {
                if i % 2 == 0 {
                    format!("<tok_{i}>")
                } else {
                    format!("<alt_{i}>")
                }
            })
            .collect();
        first1.push("<tok_2>extra".to_owned());
        let mut first2: Vec<String> = (0..40).map(|i| format!("<t{i}>")).collect();
        first2.extend((0..40).map(|i| format!("[s{i}]")));
        first2.push("[s0]long".to_owned());
        let mut first3: Vec<String> = (0..25).map(|i| format!("<a{i}>")).collect();
        first3.extend((0..25).map(|i| format!("[b{i}]")));
        first3.extend((0..25).map(|i| format!("{{c{i}}}")));

        let haystacks = [
            "plain text with no markers at all",
            "x < y && a[0] < b[1] && {not_a_tok} <<<|tok_1|><<<|tok_999|>",
            "foo<tok_1>bar  <tok_1>extra   baz[s0]long  [s0]  {c12}  ",
            "word<tok_2>word <tok_2>   [s3]   {c4}tail",
            "<|tok_0|><|tok_69|><tok_1>extra[s0]long{c24}",
        ];

        for (name, lits, expect_prefilter) in [
            ("CommonPrefix", &common_prefix, 0u8),
            ("FirstByte1", &first1, 1u8),
            ("FirstByte2", &first2, 2u8),
            ("FirstByte3", &first3, 3u8),
        ] {
            for with_flags in [false, true] {
                let entries: Vec<(&str, AddedFlags)> = lits
                    .iter()
                    .enumerate()
                    .map(|(i, s)| {
                        let f = if with_flags {
                            AddedFlags {
                                single_word: i % 3 == 0,
                                lstrip: i % 5 == 1,
                                rstrip: i % 5 == 2,
                            }
                        } else {
                            AddedFlags {
                                single_word: false,
                                lstrip: false,
                                rstrip: false,
                            }
                        };
                        (s.as_str(), f)
                    })
                    .collect();
                let filtered = AddedMatcher::build(&entries).unwrap().unwrap();
                match expect_prefilter {
                    0 => assert!(matches!(
                        filtered.prefilter,
                        AddedPrefilter::CommonPrefix(_)
                    )),
                    1 => assert!(matches!(
                        filtered.prefilter,
                        AddedPrefilter::FirstByte1(_, _)
                    )),
                    2 => assert!(matches!(
                        filtered.prefilter,
                        AddedPrefilter::FirstByte2(_, _, _)
                    )),
                    3 => assert!(matches!(
                        filtered.prefilter,
                        AddedPrefilter::FirstByte3(_, _, _, _)
                    )),
                    _ => unreachable!(),
                }
                let unfiltered = make_unfiltered(&entries);
                for text in haystacks {
                    assert_eq!(
                        collect(&filtered, text),
                        collect(&unfiltered, text),
                        "{name} (flags={with_flags}) mismatch on {text:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn added_matcher_has_any_match_matches_for_each_part() {
        let no_flags = AddedFlags {
            single_word: false,
            lstrip: false,
            rstrip: false,
        };
        let single_word = AddedFlags {
            single_word: true,
            lstrip: false,
            rstrip: false,
        };
        let small: Vec<String> = vec!["<mask>".into(), "[MASK]".into(), "</s>".into()];
        let common_prefix: Vec<String> = (0..70).map(|i| format!("<|tok_{i}|>")).collect();
        let first1: Vec<String> = (0..70)
            .map(|i| {
                if i % 2 == 0 {
                    format!("<tok_{i}>")
                } else {
                    format!("<alt_{i}>")
                }
            })
            .collect();
        let mut first2: Vec<String> = (0..40).map(|i| format!("<t{i}>")).collect();
        first2.extend((0..40).map(|i| format!("[s{i}]")));
        let mut first3: Vec<String> = (0..25).map(|i| format!("<a{i}>")).collect();
        first3.extend((0..25).map(|i| format!("[b{i}]")));
        first3.extend((0..25).map(|i| format!("{{c{i}}}")));

        let haystacks = [
            "",
            "plain text with no markers at all",
            "x < y && a[0] < b[1] && {not_a_tok} <<<|tok_999|> [nope]",
            "prefix <mask> suffix",
            "word[MASK]word",
            "trailing <|tok_42|>",
            "hit <alt_7> inside",
            "hit [s19] inside",
            "hit {c12} inside",
        ];

        for (name, lits, expect_prefilter) in [
            ("None", &small, 0u8),
            ("CommonPrefix", &common_prefix, 1u8),
            ("FirstByte1", &first1, 2u8),
            ("FirstByte2", &first2, 3u8),
            ("FirstByte3", &first3, 4u8),
        ] {
            for flags in [no_flags, single_word] {
                let entries: Vec<(&str, AddedFlags)> =
                    lits.iter().map(|s| (s.as_str(), flags)).collect();
                let matcher = AddedMatcher::build(&entries).unwrap().unwrap();
                match expect_prefilter {
                    0 => assert!(matches!(matcher.prefilter, AddedPrefilter::None)),
                    1 => assert!(matches!(matcher.prefilter, AddedPrefilter::CommonPrefix(_))),
                    2 => assert!(matches!(
                        matcher.prefilter,
                        AddedPrefilter::FirstByte1(_, _)
                    )),
                    3 => assert!(matches!(
                        matcher.prefilter,
                        AddedPrefilter::FirstByte2(_, _, _)
                    )),
                    4 => assert!(matches!(
                        matcher.prefilter,
                        AddedPrefilter::FirstByte3(_, _, _, _)
                    )),
                    _ => unreachable!(),
                }
                let ref_ac = AhoCorasick::builder()
                    .match_kind(MatchKind::LeftmostLongest)
                    .build(lits)
                    .unwrap();
                for text in haystacks {
                    let has_raw = ref_ac.is_match(text.as_bytes());
                    let got = matcher.has_any_match(text);
                    assert_eq!(got, has_raw, "{name} has_any_match mismatch on {text:?}");
                    let mut saw_added = false;
                    matcher.for_each_part(text, |is_added, _, _| {
                        if is_added {
                            saw_added = true;
                            return false;
                        }
                        true
                    });
                    if !flags.single_word {
                        assert_eq!(got, saw_added, "{name} exact parity mismatch on {text:?}");
                    } else if !got {
                        assert!(
                            !saw_added,
                            "{name} false negative with single_word on {text:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn merge_table_build_from_chunks_matches_build_iter() {
        let mut all = Vec::with_capacity(40_000);
        for i in 0..40_000u32 {
            let left = i / 200;
            let right = i % 200;
            all.push((left, right, i, 200 + i));
        }
        // Inject an explicit duplicate pair in a later chunk (must preserve the earlier rank!).
        all.push((0, 1, 40_000, 999_999));

        let serial = MergeTable::build_iter(all.len(), all.iter().copied()).unwrap();
        let c0: Vec<_> = all[..10_000]
            .iter()
            .map(|&(l, r, rk, m)| (l, r, rk, m))
            .collect();
        let c1: Vec<_> = all[10_000..20_000]
            .iter()
            .map(|&(l, r, rk, m)| (l, r, rk - 10_000, m))
            .collect();
        let c2: Vec<_> = all[20_000..30_000]
            .iter()
            .map(|&(l, r, rk, m)| (l, r, rk - 20_000, m))
            .collect();
        let c3: Vec<_> = all[30_000..]
            .iter()
            .map(|&(l, r, rk, m)| (l, r, rk - 30_000, m))
            .collect();
        let chunks = [
            (c0.as_slice(), 0u32),
            (c1.as_slice(), 10_000u32),
            (c2.as_slice(), 20_000u32),
            (c3.as_slice(), 30_000u32),
        ];
        let parallel = MergeTable::build_from_chunks(all.len(), &chunks).unwrap();
        assert!(serial.has_duplicate_pairs);
        assert!(parallel.has_duplicate_pairs);
        assert_eq!(parallel.get(0, 1), Some((1, 201)));
        for &(l, r, _, _) in &all {
            assert_eq!(parallel.get(l, r), serial.get(l, r), "pair ({l}, {r})");
        }
        assert_eq!(parallel.get(999, 999), None);
    }

    #[test]
    fn verify_merge_tree_matches_exact_bpe_including_adversarial_seams() {
        let mut byte_ids = [u32::MAX; 256];
        for b in 0..256u32 {
            byte_ids[b as usize] = b;
        }
        let mut vocab: Vec<(Vec<u8>, u32)> = (0..256u32).map(|b| (vec![b as u8], b)).collect();
        let mut merges_in: Vec<(u32, u32, u32, u32)> = Vec::new();
        let mut next_id = 256u32;
        let mut next_rank = 0u32;
        let mut add_merge = |l: u32, r: u32, vocab: &mut Vec<(Vec<u8>, u32)>| -> u32 {
            let mut bytes = vocab[l as usize].0.clone();
            bytes.extend_from_slice(&vocab[r as usize].0);
            let id = next_id;
            next_id += 1;
            vocab.push((bytes, id));
            merges_in.push((l, r, next_rank, id));
            next_rank += 1;
            id
        };

        // 1. Dead-pair non-steal: ("i","n")=0, ("t","e")=1, ("n","t")=2, ("in","te")=3.
        //    "n" dies at rank 0 < 2, so ("n","t") at rank 2 CANNOT steal -> "inte" MUST verify!
        let id_in = add_merge(b'i' as u32, b'n' as u32, &mut vocab);
        let id_te = add_merge(b't' as u32, b'e' as u32, &mut vocab);
        let _id_nt = add_merge(b'n' as u32, b't' as u32, &mut vocab);
        let id_inte = add_merge(id_in, id_te, &mut vocab);

        // 2. Live cross-seam steal: ("q","x")=4, ("p","q")=5, ("x","y")=6, ("pq","xy")=7.
        //    ("q","x") at rank 4 < min(5, 6) STEALS across seam -> "pqxy" MUST NOT verify!
        let _id_qx = add_merge(b'q' as u32, b'x' as u32, &mut vocab);
        let id_pq = add_merge(b'p' as u32, b'q' as u32, &mut vocab);
        let id_xy = add_merge(b'x' as u32, b'y' as u32, &mut vocab);
        let id_pqxy = add_merge(id_pq, id_xy, &mut vocab);

        // 3. Same-rank tie ("abab") WITHOUT steal: ("a","b")=8, ("ab","ab")=9.
        let id_ab = add_merge(b'a' as u32, b'b' as u32, &mut vocab);
        let id_abab = add_merge(id_ab, id_ab, &mut vocab);

        // 4. Same-rank tie ("cdcd") WITH steal: ("c","d")=10, ("cd","c")=11... wait:
        //    to steal BEFORE right ("c","d"), ("cd","c") must have rank < ("c","d")!
        //    Here ("e","f")=10, ("f","e")=11 (dead at 10!), ("ef","ef")=12 -> MUST verify!
        let id_ef = add_merge(b'e' as u32, b'f' as u32, &mut vocab);
        let _id_fe = add_merge(b'f' as u32, b'e' as u32, &mut vocab);
        let id_efef = add_merge(id_ef, id_ef, &mut vocab);

        // 5. Deeper tree combining verified tokens: ("inte","abab") and ("pqxy","ef") (unverified child).
        let id_deep_ok = add_merge(id_inte, id_abab, &mut vocab);
        let id_deep_bad = add_merge(id_pqxy, id_ef, &mut vocab);

        // 6. Left-to-right same-rank tie-break ("ggg"):
        //    ("g","g")=15, ("g","gg")=16 (NO ("gg","g") merge!).
        //    In [g, g, g], the leftmost pair (g, g) wins the rank-15 tie -> [(gg), g] = 2 tokens,
        //    NOT 1! `verify_merge_tree` MUST NOT verify `id_ggg`.
        let id_gg = add_merge(b'g' as u32, b'g' as u32, &mut vocab);
        let id_ggg = add_merge(b'g' as u32, id_gg, &mut vocab);

        // 7. Unmerged vocab entry (never a merge output).
        let id_unmerged = next_id;
        vocab.push((b"zzzz".to_vec(), id_unmerged));

        let table = MergeTable::build_iter(merges_in.len(), merges_in.iter().copied()).unwrap();
        let mut ascii_pairs = Box::new([(u32::MAX, 0u32); ASCII_PAIR_KEYS]);
        for b0 in 0..128usize {
            for b1 in 0..128usize {
                if let Some(e) = table.get(b0 as u32, b1 as u32) {
                    ascii_pairs[(b0 << 7) | b1] = e;
                }
            }
        }
        let chunks = [(merges_in.as_slice(), 0u32)];
        let tree = table
            .verify_merge_tree(
                vocab.len(),
                vocab.iter().map(|&(_, id)| id),
                0..256u32,
                &chunks,
            )
            .expect("dense unique vocab must build tree");

        assert!(
            tree.is_verified(id_inte),
            "dead cross-seam pair must verify"
        );
        assert!(
            !tree.is_verified(id_pqxy),
            "live cross-seam steal must fail"
        );
        assert!(
            tree.is_verified(id_abab),
            "same-rank tie without steal must verify"
        );
        assert!(
            tree.is_verified(id_efef),
            "same-rank tie with dead reverse pair must verify"
        );
        assert!(tree.is_verified(id_deep_ok));
        assert!(!tree.is_verified(id_deep_bad));
        assert!(
            !tree.is_verified(id_ggg),
            "left-to-right tie-break on (g, gg) must NOT verify"
        );
        assert!(!tree.is_verified(id_unmerged));
        assert!(!tree.has_merge_output(id_unmerged));

        // Exhaustive parity: every token proven `is_verified` MUST reduce to 1 token under exact BPE.
        for (bytes, id) in &vocab {
            let exact = merge_small_count(&byte_ids, &table, &ascii_pairs, bytes) == 1;
            if tree.is_verified(*id) {
                assert!(exact, "false positive on id={id} bytes={bytes:?}");
            }
            if !tree.has_merge_output(*id) && bytes.len() >= 2 {
                assert!(!exact, "unmerged token unexpectedly reduced on id={id}");
            }
        }

        // Multi-origin chronological verification (SentencePiece-exported BPE pattern):
        // "abcd" has TWO merge origins: earlier ("ab","cd") blocked by ("b","c") steal,
        // and later ("a","bcd") where ("b","c")->"bc" + ("bc","d")->"bcd" IS reachable!
        let mut mv: Vec<(Vec<u8>, u32)> = (0..256u32).map(|b| (vec![b as u8], b)).collect();
        let mut mm: Vec<MergeEntry> = Vec::new();
        let mut mrank = 0u32;
        let mut mid_next = 256u32;
        let mut push_m = |l: u32, r: u32, mid: u32| {
            mm.push((l, r, mrank, mid));
            mrank += 1;
        };
        let mut new_tok = |bytes: &[u8]| -> u32 {
            let id = mid_next;
            mid_next += 1;
            mv.push((bytes.to_vec(), id));
            id
        };
        let id_bc = new_tok(b"bc");
        let id_bcd = new_tok(b"bcd");
        let id_ab = new_tok(b"ab");
        let id_cd = new_tok(b"cd");
        let id_abcd = new_tok(b"abcd");
        push_m(b'b' as u32, b'c' as u32, id_bc); // rank 0
        push_m(id_bc, b'd' as u32, id_bcd); // rank 1
        push_m(b'a' as u32, b'b' as u32, id_ab); // rank 2
        push_m(b'c' as u32, b'd' as u32, id_cd); // rank 3
        // Earlier origin for id_abcd fails seam check because ("b","c") at rank 0 steals from (ab, cd).
        push_m(id_ab, id_cd, id_abcd); // rank 4
        // Later origin ("a","bcd") succeeds cleanly!
        push_m(b'a' as u32, id_bcd, id_abcd); // rank 5
        // Duplicate extra merges so multi-origin path triggers explicitly.
        for _ in 0..80 {
            push_m(id_ab, id_cd, id_abcd);
        }
        let mtable = MergeTable::build_iter(mm.len(), mm.iter().copied()).unwrap();
        let mut mascii = Box::new([(u32::MAX, 0u32); ASCII_PAIR_KEYS]);
        for b0 in 0..128usize {
            for b1 in 0..128usize {
                if let Some(e) = mtable.get(b0 as u32, b1 as u32) {
                    mascii[(b0 << 7) | b1] = e;
                }
            }
        }
        let mchunks = [(mm.as_slice(), 0u32)];
        let mtree = mtable
            .verify_merge_tree(mv.len(), mv.iter().map(|&(_, id)| id), 0..256u32, &mchunks)
            .expect("multi-origin tree");
        assert!(
            mtree.is_verified(id_abcd),
            "chronological multi-origin must verify id_abcd via second valid origin"
        );
        for (bytes, id) in &mv {
            let exact = merge_small_count(&byte_ids, &mtable, &mascii, bytes) == 1;
            if mtree.is_verified(*id) {
                assert!(
                    exact,
                    "multi-origin false positive on id={id} bytes={bytes:?}"
                );
            }
        }

        // Duplicate vocab IDs must safely return `None`.
        let mut dup_ids: Vec<u32> = vocab.iter().map(|&(_, id)| id).collect();
        dup_ids.push(id_in);
        assert!(
            table
                .verify_merge_tree(dup_ids.len(), dup_ids.into_iter(), 0..256u32, &chunks)
                .is_none()
        );
    }

    #[test]
    fn piece_set_parallel_sharded_matches_builder() {
        let mut items: Vec<(Vec<u8>, u64)> = Vec::with_capacity(24_000);
        items.push((Vec::new(), 1)); // empty piece
        for i in 0..22_000u32 {
            let bytes = if i < 12_000 {
                // Short 2..=7 byte inline pieces
                format!("w{i:05}").into_bytes()
            } else {
                // Arena 8..=24 byte pieces
                format!("long_token_piece_{i:06}").into_bytes()
            };
            items.push((bytes, u64::from(u32::MAX - i)));
        }
        // Test unique_keys = true
        let ps_unique = PieceSet::build_from_slice(&items, items.len(), true, |(b, p), push| {
            push(b.as_slice(), *p);
        })
        .unwrap()
        .unwrap();
        for (b, _) in &items {
            assert!(ps_unique.contains(b), "missing unique piece {:?}", b);
        }
        assert!(!ps_unique.contains(b"not_in_set"));
        assert!(!ps_unique.contains(b"w99999"));
        assert!(!ps_unique.contains(b"long_token_piece_999999"));

        // Add intentional duplicates (both short & long) and test unique_keys = false
        let mut with_dups = items.clone();
        for i in (0..2_000).step_by(3) {
            with_dups.push(items[i].clone());
        }
        for i in (12_000..14_000).step_by(3) {
            with_dups.push(items[i].clone());
        }
        let ps_dups =
            PieceSet::build_from_slice(&with_dups, with_dups.len(), false, |(b, p), push| {
                push(b.as_slice(), *p);
            })
            .unwrap()
            .unwrap();
        for (b, _) in &items {
            assert!(ps_dups.contains(b), "missing piece with dups {:?}", b);
        }
        assert!(!ps_dups.contains(b"not_in_set_either"));
    }

    #[test]
    fn disjoint_run_matcher_matches_leftmost_longest_aho_corasick_exhaustively() {
        let plain = AddedFlags {
            single_word: false,
            lstrip: false,
            rstrip: false,
        };
        let check_set = |lits: Vec<String>, samples: &[&str]| {
            let entries: Vec<(&str, AddedFlags)> =
                lits.iter().map(|s| (s.as_str(), plain)).collect();
            let matcher = AddedMatcher::build(&entries).unwrap().unwrap();
            assert!(
                matcher.split_runs.is_some(),
                "expected DisjointRunMatcher to activate for {} literals",
                lits.len()
            );
            let ref_ac = AhoCorasick::builder()
                .match_kind(MatchKind::LeftmostLongest)
                .build(&lits)
                .unwrap();
            for &sample in samples {
                let mut got = Vec::new();
                matcher.for_each_part(sample, |is_added, s, e| {
                    got.push((is_added, s, e));
                    true
                });
                let mut expected = Vec::new();
                let mut cur = 0usize;
                for m in ref_ac.find_iter(sample.as_bytes()) {
                    if m.start() > cur {
                        expected.push((false, cur, m.start()));
                    }
                    expected.push((true, m.start(), m.end()));
                    cur = m.end();
                }
                if cur < sample.len() {
                    expected.push((false, cur, sample.len()));
                }
                assert_eq!(got, expected, "part mismatch on {sample:?}");
                assert_eq!(
                    matcher.has_any_match(sample),
                    ref_ac.is_match(sample.as_bytes()),
                    "has_any_match mismatch on {sample:?}"
                );
            }
        };

        // 1. EXAONE-4.0 / K-EXAONE-2.0 shape: >=2 spaces/tabs/newlines + `<`, `[`, `PI:`
        let mut exaone = vec![
            "<|endoftext|>".to_owned(),
            "[BOS]".to_owned(),
            "[EOS]".to_owned(),
        ];
        for i in 0..10 {
            exaone.push(format!("PI:FIELD_{i}"));
            exaone.push(format!("[TAG_{i}]"));
        }
        for k in [2usize, 4, 8] {
            exaone.push(" ".repeat(k));
        }
        for k in 2..=5 {
            exaone.push("\t".repeat(k));
            exaone.push("\n".repeat(k));
        }
        let long_code =
            "    let x = foo(bar, baz); // plain comment with single spaces\n".repeat(8);
        let long_prose =
            "The quick brown fox jumps over the lazy dog without double spaces.".repeat(8);
        check_set(
            exaone,
            &[
                "",
                "a b c",
                "a   b     c         d",
                "PI:FIELD_0  P[TAG_1]\t\t\t\n\n\n<|endoftext|>  ",
                "P is not PI:FIELD_1 and Vector<T> is not <|endoftext|>",
                &long_code,
                &long_prose,
            ],
        );

        // 2. Sarvam / Harrier / Granite-311M shape: \n, \t, >=2 ▁ runs + `<`, `[`
        let mut sarvam = vec!["[multimodal]".to_owned(), "[@BOS@]".to_owned()];
        for i in 0..20 {
            sarvam.push(format!("<unused{i}>"));
        }
        for k in 1..=6 {
            sarvam.push("\n".repeat(k));
            sarvam.push("\t".repeat(k));
        }
        for k in 2..=6 {
            sarvam.push("▁".repeat(k));
        }
        let long_lines = "alpha beta gamma delta epsilon\n".repeat(12);
        check_set(
            sarvam,
            &[
                "",
                "hello world — em-dash 0xE2 test",
                "line1\nline2\n\n\n\n\n\n\n\t\t▁▁▁▁▁▁▁▁▁<unused3>[multimodal]▁end",
                &long_lines,
                &long_prose,
            ],
        );

        // 3. Parakeet shape: single ASCII digits '0'..'9' + `<|...|>` containing digits
        let mut parakeet: Vec<String> = (b'0'..=b'9').map(|d| (d as char).to_string()).collect();
        for i in 0..20 {
            parakeet.push(format!("<|{i}.00|>"));
        }
        check_set(
            parakeet,
            &[
                "",
                "plain prose without any digits or markers at all",
                "0<|3.00|>9 42 <|12.00|>123",
                &long_code,
                &long_prose,
            ],
        );
    }

    #[test]
    fn ernie_fused_ascii_matches_staged_splitter() {
        let mut vocab = serde_json::Map::new();
        let (b2u, _) = gpt2_byte_maps();
        let mut next_id = 0u32;
        for ch in b2u {
            vocab.insert(ch.to_string(), serde_json::json!(next_id));
            next_id += 1;
        }
        for extra in [
            "12", "123", "45", "456", "Ġthe", "the", "Ġ ", "  ", "   ", "fn", "Ġlet",
        ] {
            vocab.insert(extra.to_owned(), serde_json::json!(next_id));
            next_id += 1;
        }
        let ernie_json = serde_json::json!({
            "normalizer": null,
            "pre_tokenizer": {
                "type": "Sequence",
                "pretokenizers": [
                    {"type": "Digits", "individual_digits": false},
                    {"type": "Split", "pattern": {"Regex": "\\p{Nd}{1,510}(?=(?>\\p{Nd}{510})*(?:\\P{Nd}|$))|\\G\\p{Nd}{510}"}, "behavior": "Isolated", "invert": false},
                    {"type": "Split", "pattern": {"Regex": "\\A\\p{Nd}{1,2}(?=\\p{Nd}{3}+\\z)"}, "behavior": "Isolated", "invert": false},
                    {"type": "Split", "pattern": {"Regex": "\\A\\p{Nd}{3}|\\G\\p{Nd}{3}"}, "behavior": "Isolated", "invert": false},
                    {"type": "Split", "pattern": {"Regex": "[\u{4e00}-\u{9fa5}\u{3040}-\u{309f}\u{30a0}-\u{30ff}]+"}, "behavior": "Isolated", "invert": false},
                    {"type": "Split", "pattern": {"Regex": crate::backends::bpe::DEEPSEEK_STAGE2_LITERAL_PAT_STR}, "behavior": "Isolated", "invert": false},
                    {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false}
                ]
            },
            "added_tokens": [],
            "model": {
                "type": "BPE",
                "vocab": vocab,
                "merges": ["1 2", "12 3", "4 5", "45 6", "Ġ t", "f n"]
            }
        });
        let bpe = ByteLevelBpe::try_load(&serde_json::to_vec(&ernie_json).unwrap(), None)
            .unwrap()
            .unwrap();
        let d509 = "1".repeat(509);
        let d510 = "1".repeat(510);
        let d511 = "1".repeat(511);
        let d512 = "1".repeat(512);
        let d513 = "1".repeat(513);
        let d1024 = "123456".repeat(170) + "1234";
        for sample in [
            "the quick brown fox",
            "   123",
            "foo123456bar!1234",
            "fn let   1 12 123 1234 12345 123456\n  4567890",
            &d509,
            &d510,
            &d511,
            &d512,
            &d513,
            &d1024,
        ] {
            let mut staged = 0u64;
            visit_stages(&bpe.stages, sample, 0, &mut |s, e| {
                staged += bpe.count_piece(&sample.as_bytes()[s..e]) as u64;
                true
            });
            assert_eq!(
                bpe.count_pretokenized_serial(sample),
                staged,
                "ERNIE fused ASCII mismatch on len={}",
                sample.len()
            );
        }
    }

    #[test]
    fn cohere_o200k_fused_ascii_matches_staged_splitter() {
        let mut vocab = serde_json::Map::new();
        let (b2u, _) = gpt2_byte_maps();
        for (next_id, ch) in b2u.into_iter().enumerate() {
            vocab.insert(ch.to_string(), serde_json::json!(next_id));
        }
        let cohere_o200k_pat = "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
        let cohere_json = serde_json::json!({
            "normalizer": null,
            "pre_tokenizer": {
                "type": "Sequence",
                "pretokenizers": [
                    {"type": "Split", "pattern": {"Regex": "\\d{1,3}(?=(?:\\d{3})*\\b)"}, "behavior": "Isolated", "invert": false},
                    {"type": "Split", "pattern": {"Regex": cohere_o200k_pat}, "behavior": "Isolated", "invert": false},
                    {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false}
                ]
            },
            "added_tokens": [],
            "model": {
                "type": "BPE",
                "vocab": vocab,
                "merges": []
            }
        });
        let bpe = ByteLevelBpe::try_load(&serde_json::to_vec(&cohere_json).unwrap(), None)
            .unwrap()
            .unwrap();
        let corpus = [
            "   123",
            "   1234",
            "   1234a",
            "   1234_",
            "\t\t1234",
            "\t\t1234a",
            "\t\n 1234",
            " \r\n 1234",
            " !1234",
            " !1234a",
            "!\n/1234",
            "foo123456bar!12345's",
            " \t123a \t123 ",
            "a\n/é 123456\n/foo",
            "café!\n/1234567   890123_x",
        ];
        for sample in corpus {
            if sample.is_ascii() {
                let mut ref_pieces = Vec::new();
                visit_stages(&bpe.stages, sample, 0, &mut |s, e| {
                    if s < e {
                        ref_pieces.push((s, e));
                    }
                    true
                });
                let mut got_pieces = Vec::new();
                visit_cohere_o200k_ascii_pieces(
                    crate::backends::simd_scan::SimdLevel::detect(),
                    sample.as_bytes(),
                    |s, e| {
                        got_pieces.push((s, e));
                    },
                );
                assert_eq!(got_pieces, ref_pieces, "piece mismatch on {sample:?}");
            }
            let mut staged = 0u64;
            visit_stages(&bpe.stages, sample, 0, &mut |s, e| {
                staged += bpe.count_piece(&sample.as_bytes()[s..e]) as u64;
                true
            });
            assert_eq!(
                bpe.count_pretokenized_serial(sample),
                staged,
                "count mismatch on {sample:?}"
            );
        }
        // Exhaustive pseudo-random fuzzing over tricky ASCII tokens.
        let alphabet = b" \t\r\n/!_'aA019st";
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        for len in 1..=28 {
            for _ in 0..80 {
                let mut s = String::with_capacity(len);
                for _ in 0..len {
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    s.push(alphabet[(seed as usize) % alphabet.len()] as char);
                }
                let mut ref_pieces = Vec::new();
                visit_stages(&bpe.stages, &s, 0, &mut |a, b| {
                    if a < b {
                        ref_pieces.push((a, b));
                    }
                    true
                });
                let mut got_pieces = Vec::new();
                visit_cohere_o200k_ascii_pieces(
                    crate::backends::simd_scan::SimdLevel::detect(),
                    s.as_bytes(),
                    |a, b| {
                        got_pieces.push((a, b));
                    },
                );
                assert_eq!(got_pieces, ref_pieces, "fuzz mismatch on {s:?}");
            }
        }
    }

    #[test]
    fn space_bridged_superbpe_parallel_single_line_matches_serial() {
        let mut vocab = serde_json::Map::new();
        let (b2u, _) = gpt2_byte_maps();
        let mut next_id = 0u32;
        for ch in b2u {
            vocab.insert(ch.to_string(), serde_json::json!(next_id));
            next_id += 1;
        }
        // Cross-space SuperBPE merges ("ab" + "Ġ" + "cd" -> "abĠcd") that break if split on ' '.
        for extra in ["ab", "cd", "abĠ", "abĠcd"] {
            vocab.insert(extra.to_owned(), serde_json::json!(next_id));
            next_id += 1;
        }
        let exaone45_pat = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?(?:\p{L}\p{M}*(?: \p{L}\p{M}*)*)+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]?|\s*[\r\n]|\s+(?!\S)|\s+";
        let spec = serde_json::json!({
            "normalizer": null,
            "pre_tokenizer": {
                "type": "Sequence",
                "pretokenizers": [
                    {"type": "Split", "pattern": {"Regex": exaone45_pat}, "behavior": "Isolated", "invert": false},
                    {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false}
                ]
            },
            "added_tokens": [],
            "model": {
                "type": "BPE",
                "vocab": vocab,
                "merges": ["a b", "c d", "ab Ġ", "abĠ cd"]
            }
        });
        let bpe = ByteLevelBpe::try_load(&serde_json::to_vec(&spec).unwrap(), None)
            .unwrap()
            .unwrap();
        assert!(bpe.stages_nl_safe && !bpe.stages_inline_safe);
        // > 64 KiB single-line text without `\n` triggers `count_pretokenized(..., true)`.
        let single_line = "ab cd ".repeat(14_000);
        assert_eq!(
            bpe.count(&single_line),
            bpe.count_pretokenized_serial(&single_line)
        );
        assert_eq!(
            bpe.count_ordinary(&single_line),
            bpe.count_pretokenized_serial(&single_line)
        );
    }

    #[test]
    fn composite_added_prefilter_matches_leftmost_longest_aho_corasick() {
        let no_flags = AddedFlags {
            single_word: false,
            lstrip: false,
            rstrip: false,
        };
        // Case 1: K2-Horizon style (rare `<...` + long shared-prefix `reserved_special_token_*`).
        let mut k2_lits: Vec<String> = (0..24).map(|i| format!("<|ifm|tok_{i}|>")).collect();
        k2_lits.extend((0..30).map(|i| format!("reserved_special_token_{i}")));
        let k2_entries: Vec<(&str, AddedFlags)> =
            k2_lits.iter().map(|s| (s.as_str(), no_flags)).collect();
        let k2_matcher = AddedMatcher::build(&k2_entries).unwrap().unwrap();
        assert!(matches!(
            k2_matcher.prefilter,
            AddedPrefilter::Composite {
                prefix: Some(_),
                small_ac: None,
                ..
            }
        ));
        assert!(k2_matcher.split_runs.is_none());

        // Case 2: EXAONE-4.5 style (whitespace runs + `<...` + `[...` + `PI:` + small word tail).
        let mut ex_lits: Vec<String> = (2..=12).map(|n| " ".repeat(n)).collect();
        ex_lits.extend((2..=6).map(|n| "\n".repeat(n)));
        ex_lits.extend((2..=6).map(|n| "\t".repeat(n)));
        ex_lits.extend((0..24).map(|i| format!("<|tag_{i}|>")));
        ex_lits.extend(
            ["[PAD]", "[BOS]", "[EOS]", "[UNK]"]
                .into_iter()
                .map(String::from),
        );
        ex_lits.extend(
            ["PI:EMAIL", "PI:PHONE", "PI:NAME"]
                .into_iter()
                .map(String::from),
        );
        ex_lits.extend(
            [
                "Dongkeun Yoon",
                "Hangul",
                "K-",
                "South Korea",
                "hanbok",
                "kimchi",
                "taekwondo",
                "獨島",
                "훈민정음",
            ]
            .into_iter()
            .map(String::from),
        );
        let ex_entries: Vec<(&str, AddedFlags)> =
            ex_lits.iter().map(|s| (s.as_str(), no_flags)).collect();
        let ex_matcher = AddedMatcher::build(&ex_entries).unwrap().unwrap();
        assert!(ex_matcher.split_runs.is_some());
        assert!(matches!(
            ex_matcher.prefilter,
            AddedPrefilter::Composite {
                small_ac: Some(_),
                ..
            }
        ));

        let stress_lt = "<".repeat(256) + "reserved_special_token_7" + &"<".repeat(128) + "kimchi";
        let haystacks = [
            "",
            "plain prose without any markers at all",
            "<<<<< Vec<Option<Result<u32, Error>>> [0] [1] P0 PA PI:EMAIL",
            "hello reserved_special_token_0 and <|ifm|tok_3|> reserved_special_token_29",
            "   South Korea  kimchi\t\t\t[BOS]<|tag_5|>K-pop  hanbok  獨島  훈민정음\n\n\nPI:NAME",
            "    indented code    line 1\n\n    fn foo<T>(x: Vec<T>) -> [T; 2] {}",
            stress_lt.as_str(),
        ];

        for (label, lits, matcher) in [
            ("k2", &k2_lits, &k2_matcher),
            ("exaone45", &ex_lits, &ex_matcher),
        ] {
            let ref_ac = AhoCorasick::builder()
                .match_kind(MatchKind::LeftmostLongest)
                .build(lits)
                .unwrap();
            for text in haystacks {
                assert_eq!(
                    matcher.has_any_match(text),
                    ref_ac.is_match(text.as_bytes()),
                    "{label} has_any_match mismatch on {text:?}"
                );
                let mut got = Vec::new();
                matcher.for_each_part(text, |is_added, s, e| {
                    got.push((is_added, s, e));
                    true
                });
                let mut expected = Vec::new();
                let mut cursor = 0usize;
                for m in ref_ac.find_iter(text.as_bytes()) {
                    if m.start() > cursor {
                        expected.push((false, cursor, m.start()));
                    }
                    expected.push((true, m.start(), m.end()));
                    cursor = m.end();
                }
                if cursor < text.len() {
                    expected.push((false, cursor, text.len()));
                }
                assert_eq!(got, expected, "{label} for_each_part mismatch on {text:?}");
            }
        }
    }

    #[test]
    fn merge_small_3tier_and_large_zero_reprobe_match_naive_bpe() {
        let mut byte_ids = [0u32; 256];
        for (i, slot) in byte_ids.iter_mut().enumerate() {
            *slot = i as u32;
        }
        // Build a synthetic merge hierarchy with overlapping / stale-candidate patterns
        // spanning ASCII + non-ASCII bytes and multi-level merges (`ab`, `bc`, `abc`, `aa`, `aaaa`, `éa`).
        let merge_defs: &[(u32, u32, u32, u32)] = &[
            (u32::from(b'a'), u32::from(b'b'), 0, 256),
            (u32::from(b'b'), u32::from(b'c'), 1, 257),
            (256, u32::from(b'c'), 2, 258),
            (u32::from(b'a'), u32::from(b'a'), 3, 259),
            (259, 259, 4, 260),
            (258, 258, 5, 261),
            (u32::from(b'c'), u32::from(b'a'), 6, 262),
            (0xc3, 0xa9, 7, 263),
            (263, u32::from(b'a'), 8, 264),
            (260, 260, 9, 265),
        ];
        let mut table = MergeTable::with_capacity(merge_defs.len()).unwrap();
        let mut ascii_pairs = [(u32::MAX, 0u32); ASCII_PAIR_KEYS];
        for &(l, r, rank, mid) in merge_defs {
            table.insert_first(l, r, rank, mid);
            if l < 128 && r < 128 {
                ascii_pairs[((l as usize) << 7) | (r as usize)] = (rank, mid);
            }
        }
        let naive = |bytes: &[u8]| -> usize {
            let mut ids: Vec<u32> = bytes.iter().map(|&b| byte_ids[b as usize]).collect();
            loop {
                let mut best: Option<(u32, usize, u32)> = None;
                for i in 0..ids.len().saturating_sub(1) {
                    if let Some((rank, mid)) = table.get(ids[i], ids[i + 1])
                        && best.is_none_or(|(br, _, _)| rank < br)
                    {
                        best = Some((rank, i, mid));
                    }
                }
                let Some((_, idx, mid)) = best else {
                    break;
                };
                ids[idx] = mid;
                ids.remove(idx + 1);
            }
            ids.len()
        };

        let samples: Vec<Vec<u8>> = vec![
            b"abcabcabc".to_vec(),
            b"a".repeat(16),                           // 16B boundary
            b"a".repeat(20),                           // 17..=24 tier
            b"abcabcaaabcbcaaaabcababc".to_vec(),      // 24B boundary
            b"abcabcaaabcbcaaaabcababca".to_vec(),     // 25B stack-heap boundary
            "abcabcéaaabcbcaa".repeat(3).into_bytes(), // 25..=64 stack-heap tier
            b"abcbca".repeat(10).into_iter().chain(*b"abca").collect(), // 64B boundary
            b"abcbca".repeat(10).into_iter().chain(*b"abcab").collect(), // 65B medium stack-heap boundary
            "abcabcéaaabcbcaaaabcbcaa".repeat(8).into_bytes(), // 200B medium stack-heap tier
            b"a".repeat(137),                                  // odd power-of-two cascade
            b"abcbcabcbcaaaabcbc".repeat(10),                  // frequent stale heap entries
            b"a".repeat(254), // 254B exact MEDIUM_PIECE_MAX_BYTES boundary
            b"a".repeat(255), // 255B Vec BinaryHeap boundary
            "abcabcéaaabcbcaa".repeat(18).into_bytes(), // > 254B large Vec heap tier
        ];
        for bytes in &samples {
            let expected = naive(bytes);
            if bytes.len() <= SMALL_PIECE_MAX_BYTES {
                assert_eq!(
                    merge_small_count(&byte_ids, &table, &ascii_pairs, bytes),
                    expected,
                    "merge_small_count mismatch for len={}",
                    bytes.len()
                );
            }
            assert_eq!(
                merge_large_bytes(&byte_ids, &table, &ascii_pairs, bytes),
                expected,
                "merge_large_bytes mismatch for len={}",
                bytes.len()
            );
            let ids: Vec<u32> = bytes.iter().map(|&b| byte_ids[b as usize]).collect();
            assert_eq!(
                merge_large_ids(&table, &ids),
                expected,
                "merge_large_ids mismatch for len={}",
                bytes.len()
            );
            let mut large_byte_spans = Vec::new();
            merge_large_bytes_spans(
                &byte_ids,
                &table,
                &ascii_pairs,
                13,
                bytes,
                &mut large_byte_spans,
            );
            assert_eq!(large_byte_spans.len(), expected);
            assert_eq!(large_byte_spans[0].start, 13);
            assert_eq!(large_byte_spans.last().unwrap().end, 13 + bytes.len());
            assert!(large_byte_spans.windows(2).all(|w| w[0].end == w[1].start));

            let init_spans: Vec<(usize, usize)> =
                (0..bytes.len()).map(|i| (13 + i, 14 + i)).collect();
            let mut large_id_spans = Vec::new();
            merge_large_ids_spans(&table, &ids, &init_spans, &mut large_id_spans);
            assert_eq!(large_id_spans, large_byte_spans);

            if bytes.len() <= SMALL_PIECE_MAX_BYTES {
                let mut small_spans = Vec::new();
                piece_spans_small(&byte_ids, &table, &ascii_pairs, 13, bytes, &mut small_spans);
                assert_eq!(small_spans, large_byte_spans);
            }
        }
    }

    #[test]
    fn merge_table_can_merge_bitset_and_overflow_fallback_match_exact_merges() {
        let mut table = MergeTable::with_capacity(8).unwrap();
        assert_eq!(table.get(1, 2), None);
        table.insert_first(1, 2, 0, 10);
        table.insert_first(10, 3, 1, 11);
        assert!(table.can_merge_enabled);
        assert_eq!(table.get(1, 2), Some((0, 10)));
        assert_eq!(table.get(10, 3), Some((1, 11)));
        // Terminal leaf ID 11 never participates as left or right -> rejected in bitset.
        assert_eq!(table.get(11, 2), None);
        assert_eq!(table.get(1, 11), None);
        assert_eq!(table.get(2, 1), None);

        // An ID >= MAX_MERGE_BITSET_IDS cleanly disables the bitset while preserving lookups.
        let huge = MAX_MERGE_BITSET_IDS as u32 + 7;
        table.insert_first(huge, 4, 2, huge + 1);
        assert!(!table.can_merge_enabled);
        assert_eq!(table.get(1, 2), Some((0, 10)));
        assert_eq!(table.get(10, 3), Some((1, 11)));
        assert_eq!(table.get(huge, 4), Some((2, huge + 1)));
        assert_eq!(table.get(huge, 5), None);

        // Verify build_from_chunks matches on both normal and huge-ID tables.
        let chunks = [(1u32, 2u32, 0u32, 10u32), (10, 3, 1, 11)];
        let built = MergeTable::build_from_chunks(2, &[(&chunks[..], 0)]).unwrap();
        assert!(built.can_merge_enabled);
        assert_eq!(built.get(1, 2), Some((0, 10)));
        assert_eq!(built.get(11, 2), None);

        let huge_chunks = [(1u32, 2u32, 0u32, 10u32), (huge, 4, 1, huge + 1)];
        let built_huge = MergeTable::build_from_chunks(2, &[(&huge_chunks[..], 0)]).unwrap();
        assert!(!built_huge.can_merge_enabled);
        assert_eq!(built_huge.get(huge, 4), Some((1, huge + 1)));
        assert_eq!(built_huge.get(1, 2), Some((0, 10)));
    }

    #[test]
    fn mixed_ascii_unicode_fused_pipelines_and_gpt2_space_seams_match_reference() {
        let (byte_to_char, _) = gpt2_byte_maps();
        let mut vocab = serde_json::Map::new();
        for (b, &ch) in byte_to_char.iter().enumerate() {
            vocab.insert(ch.to_string(), (b as u32).into());
        }
        for (i, tok) in ["Ġt", "Ġth", "Ġthe", "\":", "\",", "::", "->"]
            .into_iter()
            .enumerate()
        {
            vocab.insert(tok.to_owned(), (256u32 + i as u32).into());
        }
        let make = |pre_tokenizer: serde_json::Value| -> ByteLevelBpe {
            let spec = serde_json::json!({
                "normalizer": {"type": "NFC"},
                "pre_tokenizer": pre_tokenizer,
                "model": {
                    "type": "BPE",
                    "vocab": vocab,
                    "merges": [
                        ["Ġ", "t"], ["Ġt", "h"], ["Ġth", "e"],
                        ["\"", ":"], ["\"", ","], [":", ":"], ["-", ">"]
                    ]
                }
            });
            ByteLevelBpe::try_load(&serde_json::to_vec(&spec).unwrap(), None)
                .unwrap()
                .unwrap()
        };

        // 1. Command-A style `[Digits(individual), ByteLevel(use_regex=true)]`
        let cmd_a = make(serde_json::json!({
            "type": "Sequence",
            "pretokenizers": [
                {"type": "Digits", "individual_digits": true},
                {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true}
            ]
        }));
        // 2. DeepSeek-V3.2 style `[DigitsUpTo3, NonAsciiRun, DeepSeek]`
        let deepseek = make(serde_json::json!({
            "type": "Sequence",
            "pretokenizers": [
                {"type": "Split", "pattern": {"Regex": r"\p{N}{1,3}"}, "behavior": "Isolated", "invert": false},
                {"type": "Split", "pattern": {"Regex": "[\u{4e00}-\u{9fa5}\u{3040}-\u{309f}\u{30a0}-\u{30ff}]+"}, "behavior": "Isolated", "invert": false},
                {"type": "Split", "pattern": {"Regex": r##"[!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"##}, "behavior": "Isolated", "invert": false},
                {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false}
            ]
        }));

        let corpus = [
            "{\"id\": \"gpt-6.3\", \"count\": 12345, \"note\": \"Café 東京 🚀\"}",
            "fn foo(x: usize) -> Result<()> {\n    let y = 12345; // — comment ▁ é\n    x + y\n}\n",
            "don't can't 's   12345   the   quick  brown\tfox\r\nCafé naïve résumé e\u{0301} 東京!\n",
            &"{\"key\": \"the value\", \"n\": 987654, \"u\": \"Café 東京\"}\n".repeat(400),
        ];
        for bpe in [&cmd_a, &deepseek] {
            for text in &corpus {
                let mut ref_total = 0u64;
                visit_stages(&bpe.stages, text, 0, &mut |s, e| {
                    ref_total += bpe.count_piece(&text.as_bytes()[s..e]) as u64;
                    true
                });
                assert_eq!(
                    bpe.count_pretokenized_serial(text),
                    ref_total,
                    "fused mixed-ASCII/Unicode mismatch on {text:?}"
                );
            }
        }
        // Verify GPT-2 inline space seams on JSON and indented code match unsplit counts.
        let json_doc =
            "{\"id\": \"the\", \"val\": \"the\", \"n\": 42, \"q\": \"a 's\"}\n".repeat(1200);
        assert_eq!(cmd_a.count(&json_doc), cmd_a.count_serial(&json_doc, false));
    }

    #[test]
    fn wave11_disjoint_run_lstrip_and_dual_class_match_aho_corasick() {
        let fl_none = AddedFlags {
            single_word: false,
            lstrip: false,
            rstrip: false,
        };
        let fl_lstrip = AddedFlags {
            single_word: false,
            lstrip: true,
            rstrip: false,
        };
        // 1. Flag-free dual-class (`>=2` spaces + `>=2` newlines, EXAONE-4.5 style)
        let mut exaone_lits: Vec<(&str, AddedFlags)> = vec![
            ("  ", fl_none),
            ("    ", fl_none),
            ("        ", fl_none),
            ("\n\n", fl_none),
            ("\n\n\n", fl_none),
            ("\t\t", fl_none),
        ];
        let tags: Vec<String> = (0..18).map(|i| format!("<|tok{i}|>")).collect();
        for t in &tags {
            exaone_lits.push((t.as_str(), fl_none));
        }
        // 2. Uniform-`lstrip` whitespace runs + flagged `rest` (Motif-3 style)
        let mut motif_lits: Vec<(&str, AddedFlags)> = vec![
            ("  ", fl_lstrip),
            ("   ", fl_lstrip),
            ("    ", fl_lstrip),
            ("\n", fl_lstrip),
            ("\n\n", fl_lstrip),
            ("\t", fl_lstrip),
            ("\r", fl_lstrip),
            ("**NOW STOP THINKING**", fl_lstrip),
        ];
        for t in &tags {
            motif_lits.push((t.as_str(), fl_none));
        }
        // 3. Flag-free runs + single `lstrip` token in `rest` (hs-rerank-1 / Granite-311M style)
        let mut rerank_lits: Vec<(&str, AddedFlags)> = vec![
            ("\n", fl_none),
            ("\n\n", fl_none),
            ("\t", fl_none),
            ("<mask>", fl_lstrip),
        ];
        for t in &tags {
            rerank_lits.push((t.as_str(), fl_none));
        }

        let corpus = [
            "fn main() {\n    let x = 1;\n\n        println!(\"hi\");\n}\n".repeat(4),
            "word   \n\n  another\u{00a0}  end \n\t\t\r\n   tail".repeat(3),
            "prefix   <mask>  \n\n  **NOW STOP THINKING** <|tok3|>  end\n".repeat(2),
            "plain prose without double spaces or tags\nsecond line here\n".repeat(5),
        ];
        for entries in [&exaone_lits, &motif_lits, &rerank_lits] {
            let matcher = AddedMatcher::build(entries).unwrap().unwrap();
            assert!(matcher.split_runs.is_some());
            let ref_ac = AhoCorasick::builder()
                .match_kind(MatchKind::LeftmostLongest)
                .build(entries.iter().map(|&(s, _)| s))
                .unwrap();
            for text in &corpus {
                let mut got = Vec::new();
                matcher.for_each_part(text, |is_added, s, e| {
                    got.push((is_added, s, e));
                    true
                });
                let mut expected = Vec::new();
                let mut cursor = 0usize;
                for m in ref_ac.find_iter(text.as_bytes()) {
                    let mut start = m.start();
                    let stop = m.end();
                    if start < cursor {
                        continue;
                    }
                    let fl = entries[m.pattern().as_usize()].1;
                    if fl.lstrip && start > cursor {
                        start = cursor + text[cursor..start].trim_end().len();
                    }
                    let emit_start = start.max(cursor);
                    if emit_start > cursor {
                        expected.push((false, cursor, emit_start));
                    }
                    expected.push((true, emit_start, stop));
                    cursor = stop;
                }
                if cursor < text.len() {
                    expected.push((false, cursor, text.len()));
                }
                assert_eq!(got, expected, "AddedMatcher mismatch on {text:?}");
                assert_eq!(
                    matcher.has_any_match(text),
                    expected.iter().any(|&(a, _, _)| a)
                );
            }
        }
    }

    #[test]
    fn wave11_lstrip_nl_barrier_and_nfkc_local_seams_match_serial_and_stream() {
        let (byte_to_char, _) = gpt2_byte_maps();
        let mut vocab = serde_json::Map::new();
        for (b, &ch) in byte_to_char.iter().enumerate() {
            vocab.insert(ch.to_string(), (b as u32).into());
        }
        for (i, tok) in ["ab", "cd", "Ġf", "Ġfo", "Ġfoo"].into_iter().enumerate() {
            vocab.insert(tok.to_owned(), (256u32 + i as u32).into());
        }
        let merges = serde_json::json!([
            ["a", "b"],
            ["c", "d"],
            ["Ġ", "f"],
            ["Ġf", "o"],
            ["Ġfo", "o"]
        ]);

        // 1. Motif-3-like `lstrip`-`\n` barrier model
        let motif_spec = serde_json::json!({
            "normalizer": null,
            "added_tokens": [
                {"id": 300, "content": "\n", "normalized": false, "special": true, "lstrip": true, "rstrip": false, "single_word": false},
                {"id": 301, "content": "\n\n", "normalized": false, "special": true, "lstrip": true, "rstrip": false, "single_word": false},
                {"id": 302, "content": "  ", "normalized": false, "special": true, "lstrip": true, "rstrip": false, "single_word": false},
                {"id": 303, "content": "    ", "normalized": false, "special": true, "lstrip": true, "rstrip": false, "single_word": false},
                {"id": 304, "content": "**STOP**", "normalized": false, "special": true, "lstrip": true, "rstrip": false, "single_word": false}
            ],
            "pre_tokenizer": {
                "type": "Sequence",
                "pretokenizers": [
                    {"type": "Split", "pattern": {"Regex": crate::backends::bpe::MOTIF_3_PAT_STR}, "behavior": "Isolated", "invert": false},
                    {"type": "ByteLevel", "add_prefix_space": false, "use_regex": false}
                ]
            },
            "model": {"type": "BPE", "vocab": vocab, "merges": merges}
        });
        let motif_bytes = serde_json::to_vec(&motif_spec).unwrap();
        let motif_bpe = ByteLevelBpe::try_load(&motif_bytes, None).unwrap().unwrap();
        assert!(motif_bpe.can_nl_lstrip_barrier_split());

        // 2. Nemotron-3.5-Parse-like NFKC + Literal("\n", Isolated) + 3 blocking norm tokens
        let parse_spec = serde_json::json!({
            "normalizer": {"type": "NFKC"},
            "added_tokens": [
                {"id": 300, "content": "\n| ", "normalized": true, "special": false, "lstrip": false, "rstrip": false, "single_word": false},
                {"id": 301, "content": " |\n", "normalized": true, "special": false, "lstrip": false, "rstrip": false, "single_word": false},
                {"id": 302, "content": "\n\n", "normalized": true, "special": false, "lstrip": false, "rstrip": false, "single_word": false}
            ],
            "pre_tokenizer": {
                "type": "Sequence",
                "pretokenizers": [
                    {"type": "Split", "pattern": {"String": "DROPME"}, "behavior": "Removed", "invert": false},
                    {"type": "Digits", "individual_digits": true},
                    {"type": "Split", "pattern": {"String": "\n"}, "behavior": "Isolated", "invert": false},
                    {"type": "ByteLevel", "add_prefix_space": false, "use_regex": true}
                ]
            },
            "model": {"type": "BPE", "vocab": vocab, "merges": merges}
        });
        let parse_bytes = serde_json::to_vec(&parse_spec).unwrap();
        let parse_bpe = ByteLevelBpe::try_load(&parse_bytes, None).unwrap().unwrap();
        assert!(parse_bpe.is_nfkc_nl_local_safe());
        assert!(parse_bpe.has_isolated_nl_literal());

        let doc = "fn ab_cd() {\n    let foo = 123;\n\n    ab | cd |\n| foo DROPME **STOP** \n  ﬁ ＡＢ\n}\n"
            .repeat(600);
        for (name, raw_bytes, bpe) in [
            ("motif_barrier", &motif_bytes, &motif_bpe),
            ("nfkc_parse_local", &parse_bytes, &parse_bpe),
        ] {
            let serial = bpe.count_serial(&doc, false);
            assert_eq!(bpe.count(&doc), serial, "{name} parallel mismatch");
            let counter = crate::Counter::from_tokenizer_bytes(
                name,
                crate::CustomFormat::HuggingFaceJson,
                raw_bytes,
            )
            .unwrap();
            let short = &doc[..doc.floor_char_boundary(8_000)];
            let exact = counter.text_tokens(short).unwrap();
            let mut stream = counter.stream();
            for chunk in short.as_bytes().chunks(13) {
                if let Ok(s) = std::str::from_utf8(chunk) {
                    let _ = stream.push(s).unwrap();
                } else {
                    // Push remaining valid UTF-8 on non-ASCII boundary cleanly below.
                    break;
                }
            }
            // Exact UTF-8 streaming via char-aligned ~17-byte slices
            let mut stream2 = counter.stream();
            let mut pos = 0usize;
            while pos < short.len() {
                let end = short.ceil_char_boundary((pos + 17).min(short.len()));
                let _ = stream2.push(&short[pos..end]).unwrap();
                pos = end;
            }
            assert_eq!(
                stream2.finish().unwrap().tokens,
                exact,
                "{name} stream mismatch"
            );
            let opts = crate::ChunkOptions {
                max_tokens: 64,
                overlap_tokens: 8,
                boundary: crate::ChunkBoundary::Token,
            };
            let chunks = counter.chunk_with(short, opts).unwrap();
            for ch in &chunks {
                assert_eq!(
                    counter.text_tokens(ch.text).unwrap(),
                    ch.tokens,
                    "{name} chunk_with token count mismatch"
                );
            }
        }
    }
}
