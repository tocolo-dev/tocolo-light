//! Count with pinned SentencePiece models. Unigram uses the Rust processor.
//! BPE uses a heap of adjacent merges, with leftmost tie-breaking and frozen
//! user-defined pieces. Normalization runs once before the first merge.
use crate::Error;
use crate::backends::hf_bpe::{AddedFlags, AddedMatcher, PieceSet};
use crate::backends::hf_metaspace_bpe::{PrecompiledCharsmap, visit_special_runs};
use crate::backends::metaspace::{escape_spaces, replace_sp_bytes_stack};
use crate::backends::{
    SP_BYTES,
    bpe::{MergeCache, SpanCache},
};
use aho_corasick::{AhoCorasick, MatchKind};
use rustc_hash::FxHashSet;
use sentencepiece_rs::{ModelType, PieceType, SentencePieceProcessor};
use std::{borrow::Cow, cmp::Reverse, collections::BinaryHeap};

const NONE: u32 = u32::MAX;
const EMPTY_SLOT: u32 = 0;
const NON_NORMAL_KEY: u32 = u32::MAX;
const NO_MERGE_KEY: u32 = 0;
const FLAG_KNOWN: u8 = 1;
const VERIFIED_SINGLE_BIT: u32 = 1 << 31;
const TAG_SHIFT: u32 = 15;
const LEN_MASK: u32 = (1 << TAG_SHIFT) - 1;
const LEN_TAG_MASK: u32 = !VERIFIED_SINGLE_BIT;
const VERIFIED_SINGLE_MAX_BYTES: usize = 32;
const SMALL_CHUNK_MAX_CHARS: usize = 64;
const MEDIUM_CHUNK_MAX_CHARS: usize = 32;
const COMPACT_CHUNK_MAX_CHARS: usize = 16;
const ASCII_PAIR_KEYS: usize = 128 * 128;

pub(crate) struct Processor {
    /// Retained only when needed for non-BPE (Unigram) encoding or non-identity normalization.
    /// Dropped after building `bpe_table` for identity-space BPE models (Gemma/Gemini), saving
    /// ~15-25 MB of duplicate vocabulary heap per loaded counter.
    sp: Option<SentencePieceProcessor>,
    bpe_table: Option<PieceTable>,
    user_pieces: Option<AhoCorasick>,
    user_pieces_known: bool,
    /// Space-free user-defined pieces (matched directly on raw text when `user_pieces_streamable`).
    user_non_space: Option<AddedMatcher>,
    /// Bitmask of pure `▁`-run lengths `2..=63` present as known `UserDefined` pieces.
    user_sp_runs: u64,
    /// Bitmask of pure `\n`-run lengths `1..=63` present as known `UserDefined` pieces.
    user_nl_runs: u64,
    /// True when no remaining Aho-Corasick `user_non_space` piece contains `\n`.
    user_non_space_no_nl: bool,
    /// True when every `UserDefined` piece is either space-free or a known pure `▁`-run (`2..=63`).
    user_pieces_streamable: bool,
    identity_spaces: bool,
    /// True for identity-normalizer BPE models with `add_dummy_prefix=true` and no user pieces
    /// (e.g. Mistral v1 / `mistral-embed`), enabling zero-copy streaming and parallelization.
    identity_dummy_prefix: bool,
    /// Pure-Rust `precompiled_charsmap` + `add_dummy_prefix` for BPE models with
    /// `remove_extra_whitespaces == false`, `escape_whitespaces == true`, and no user pieces
    /// (e.g. `nvidia/parakeet-tdt-0.6b-v2`), bypassing `sentencepiece-rs`'s per-char allocations.
    precompiled_bpe: Option<(PrecompiledCharsmap, bool)>,
    byte_fallback: bool,
    /// Upper bound on raw UTF-8 source bytes per emitted token when `is_byte_bounded() && byte_fallback`.
    max_token_bytes: Option<u64>,
    /// Safe printable-ASCII set for intra-document parallel splitting of SentencePiece Unigram
    /// models (e.g. DeBERTa-v2/v3, phonon-31m) on `safe_ascii + ' ' + safe_ascii` seams.
    #[cfg(feature = "parallel")]
    unigram_parallel_ascii: Option<[bool; 128]>,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct PieceSlot {
    /// Inline little-endian key bytes when `(len_tag & LEN_MASK) <= 8`; otherwise arena byte offset.
    key_or_offset: u64,
    score_key: u32,
    /// `0` (`EMPTY_SLOT`) marks an empty slot; occupied slots always have `(len_tag & LEN_MASK) >= 1`.
    len_tag: u32,
}

#[inline(always)]
fn pack_inline_u64(bytes: &[u8]) -> u64 {
    let mut buf = [0u8; 8];
    buf[..bytes.len()].copy_from_slice(bytes);
    u64::from_le_bytes(buf)
}

#[inline(always)]
fn slot_bytes<'a>(slot: PieceSlot, arena: &'a [u8], inline_buf: &'a mut [u8; 8]) -> &'a [u8] {
    let len = (slot.len_tag & LEN_MASK) as usize;
    if len <= 8 {
        *inline_buf = slot.key_or_offset.to_le_bytes();
        &inline_buf[..len]
    } else {
        let start = slot.key_or_offset as usize;
        &arena[start..start + len]
    }
}

struct PieceTable {
    arena: Vec<u8>,
    slots: Vec<PieceSlot>,
    mask: usize,
    max_normal_len: usize,
    ascii_known: [bool; 128],
    /// Copy of `ascii_known` with `b' '` mapped to whether `'▁'` is a `Normal` piece.
    ascii_sp_known: [bool; 128],
    /// 64 KiB L2 direct lookup of `(b0, b1)` (with `b' '` = `'▁'`) -> `score_key` or `NO_MERGE_KEY`.
    ascii_sp_pair_scores: Box<[u32; ASCII_PAIR_KEYS]>,
    /// 2 KiB L1 bitset: bit `(b0, b1)` is 1 iff some `Normal` piece contains adjacent
    /// `(char(b0), char(b1))` (with `b' '` = `'▁'`) or either byte is not in `ascii_sp_known`.
    ascii_cross: [u64; 256],
    /// Bytes `b` for which some `Normal` piece contains `b` immediately before `▁`
    /// (excluding `▁▁` runs). Any other byte before `▁` is a mathematically proven
    /// zero-crossing BPE boundary.
    sp_cross_prev: [bool; 256],
    /// True when no `Normal` piece mixes `\n` with non-`\n` bytes, so transitions
    /// between `\n` and non-`\n` are also exact zero-crossing boundaries.
    nl_isolated: bool,
    /// L1-accelerated `PieceSet` indexing verified single-token pieces under both `'▁'`
    /// and raw `' '` spellings for zero-copy streaming lookups.
    verified_raw_single: Option<PieceSet>,
    seed: u64,
}

impl PieceTable {
    fn build_from_raw(
        pieces: &[RawSpmPiece<'_>],
        has_byte_fallback: bool,
        check_global_uniqueness: bool,
    ) -> Result<Self, Error> {
        let cap = pieces
            .len()
            .checked_mul(2)
            .and_then(|n| n.max(16).checked_next_power_of_two())
            .ok_or_else(|| {
                Error::Artifact("SentencePiece vocabulary exceeds table capacity".into())
            })?;
        let mask = cap - 1;
        let seed = crate::backends::bpe::random_hash_seed();
        // All-zero empty slots (`len_tag == EMPTY_SLOT`) allocate via OS zero-pages (`calloc`).
        let mut slots = vec![
            PieceSlot {
                key_or_offset: 0,
                score_key: 0,
                len_tag: EMPTY_SLOT,
            };
            cap
        ];

        /// Single-pass UTF-8 byte scan computing `ascii_cross`, `sp_cross_prev`, `nl_isolated`,
        /// single-char ASCII/`▁` flags, and 2-char `(ASCII|▁, ASCII|▁)` pair scores without
        /// `chars()` decoding or post-build hash probes.
        #[inline(always)]
        #[allow(clippy::too_many_arguments)]
        fn scan_normal_meta(
            bytes: &[u8],
            score_key: u32,
            max_normal_len: &mut usize,
            ascii_known: &mut [bool; 128],
            sp_normal: &mut bool,
            sp_cross_prev: &mut [bool; 256],
            ascii_cross: &mut [u64; 256],
            nl_isolated: &mut bool,
            pair_scores: &mut Vec<(u8, u8, u32)>,
        ) {
            let len = bytes.len();
            *max_normal_len = (*max_normal_len).max(len);
            if len == 1 && bytes[0] < 128 {
                ascii_known[bytes[0] as usize] = true;
                return;
            }
            if bytes == SP_BYTES {
                *sp_normal = true;
                return;
            }
            let mut prev_mapped: u8 = 0xFF;
            let mut m0: u8 = 0xFF;
            let mut m1: u8 = 0xFF;
            let mut char_count = 0usize;
            let mut has_nl = false;
            let mut has_non_nl = false;
            let mut pos = 0usize;
            while pos < len {
                let b = bytes[pos];
                let cur = if b < 128 {
                    if b == b'\n' {
                        has_nl = true;
                    } else {
                        has_non_nl = true;
                    }
                    pos += 1;
                    if b == b' ' { 0xFF } else { b }
                } else if b == SP_BYTES[0]
                    && pos + 3 <= len
                    && bytes[pos + 1] == SP_BYTES[1]
                    && bytes[pos + 2] == SP_BYTES[2]
                {
                    has_non_nl = true;
                    if pos > 0 && (pos < 3 || &bytes[pos - 3..pos] != SP_BYTES) {
                        sp_cross_prev[bytes[pos - 1] as usize] = true;
                    }
                    pos += 3;
                    b' '
                } else {
                    has_non_nl = true;
                    pos += match b {
                        0x80..=0xdf => 2,
                        0xe0..=0xef => 3,
                        _ => 4,
                    };
                    0xFF
                };
                if char_count == 0 {
                    m0 = cur;
                } else if char_count == 1 {
                    m1 = cur;
                }
                char_count += 1;
                if prev_mapped != 0xFF && cur != 0xFF {
                    ascii_cross[((prev_mapped as usize) << 1) | ((cur as usize) >> 6)] |=
                        1u64 << (cur & 63);
                }
                prev_mapped = cur;
            }
            if *nl_isolated && has_nl && has_non_nl {
                *nl_isolated = false;
            }
            if char_count == 2 && m0 != 0xFF && m1 != 0xFF {
                pair_scores.push((m0, m1, score_key));
            }
        }

        let mut arena: Vec<u8>;
        let mut max_normal_len = 0usize;
        let mut ascii_known = [false; 128];
        let mut sp_normal = false;
        let mut sp_cross_prev = [false; 256];
        let mut ascii_cross = [0u64; 256];
        let mut nl_isolated = true;
        let mut other_pieces: Vec<&str> = Vec::new();
        let mut ascii_sp_pair_scores: Box<[u32; ASCII_PAIR_KEYS]> =
            vec![NO_MERGE_KEY; ASCII_PAIR_KEYS]
                .into_boxed_slice()
                .try_into()
                .expect("fixed ASCII pair score table length");

        #[cfg(feature = "parallel")]
        let use_par = pieces.len() >= 16_384 && cap >= 32_768 && rayon::current_num_threads() > 1;
        #[cfg(not(feature = "parallel"))]
        let use_par = false;

        if use_par {
            #[cfg(feature = "parallel")]
            {
                use rayon::prelude::*;
                const SHARDS: usize = 16;
                let shard_size = cap / SHARDS;
                let shard_mask = shard_size - 1;
                let shard_shift = shard_size.trailing_zeros();

                struct ShardBuf {
                    /// `(local_idx, key_or_rel_off, score_key, len_tag)`
                    entries: Vec<(u32, u64, u32, u32)>,
                    arena_bytes: Vec<u8>,
                }
                struct ChunkOut<'a> {
                    shards: [ShardBuf; SHARDS],
                    max_normal_len: usize,
                    ascii_known: [bool; 128],
                    sp_normal: bool,
                    sp_cross_prev: [bool; 256],
                    ascii_cross: [u64; 256],
                    nl_isolated: bool,
                    pair_scores: Vec<(u8, u8, u32)>,
                    other_pieces: Vec<&'a str>,
                }

                let threads = rayon::current_num_threads();
                let chunk_len = (pieces.len() / (threads * 2).max(1)).max(2048);
                let chunks: Result<Vec<ChunkOut<'_>>, Error> = pieces
                    .par_chunks(chunk_len)
                    .map(|chunk| {
                        let per_shard = (chunk.len() / SHARDS).max(64);
                        let mut shards: [ShardBuf; SHARDS] = std::array::from_fn(|_| ShardBuf {
                            entries: Vec::with_capacity(per_shard),
                            arena_bytes: Vec::with_capacity(per_shard * 4),
                        });
                        let mut c_max_normal_len = 0usize;
                        let mut c_ascii_known = [false; 128];
                        let mut c_sp_normal = false;
                        let mut c_sp_cross_prev = [false; 256];
                        let mut c_ascii_cross = [0u64; 256];
                        let mut c_nl_isolated = true;
                        let mut c_pair_scores = Vec::with_capacity(256);
                        let mut c_other_pieces = Vec::new();
                        for p in chunk {
                            if !matches!(p.kind, PieceType::Normal | PieceType::UserDefined) {
                                if check_global_uniqueness {
                                    c_other_pieces.push(p.piece);
                                }
                                continue;
                            }
                            let bytes = p.piece.as_bytes();
                            if bytes.is_empty() {
                                continue;
                            }
                            if bytes.len() > LEN_MASK as usize {
                                return Err(Error::Artifact(
                                    "SentencePiece piece exceeds 32767-byte table limit".into(),
                                ));
                            }
                            let score_key = if p.kind == PieceType::Normal {
                                if !p.score.is_finite() {
                                    return Err(Error::Artifact(
                                        "non-finite SentencePiece piece score".into(),
                                    ));
                                }
                                let sk = score_to_key(p.score);
                                scan_normal_meta(
                                    bytes,
                                    sk,
                                    &mut c_max_normal_len,
                                    &mut c_ascii_known,
                                    &mut c_sp_normal,
                                    &mut c_sp_cross_prev,
                                    &mut c_ascii_cross,
                                    &mut c_nl_isolated,
                                    &mut c_pair_scores,
                                );
                                sk
                            } else {
                                NON_NORMAL_KEY
                            };
                            let h = hash_bytes(bytes, seed);
                            let idx = (h as usize) & mask;
                            let shard = idx >> shard_shift;
                            let local_idx = (idx & shard_mask) as u32;
                            let len_tag = pack_len_tag(bytes.len(), h);
                            let sb = &mut shards[shard];
                            let key_or_rel = if bytes.len() <= 8 {
                                pack_inline_u64(bytes)
                            } else {
                                let off = u32::try_from(sb.arena_bytes.len()).map_err(|_| {
                                    Error::Artifact("SentencePiece vocabulary exceeds 4 GiB".into())
                                })?;
                                sb.arena_bytes.extend_from_slice(bytes);
                                u64::from(off)
                            };
                            sb.entries.push((local_idx, key_or_rel, score_key, len_tag));
                        }
                        Ok(ChunkOut {
                            shards,
                            max_normal_len: c_max_normal_len,
                            ascii_known: c_ascii_known,
                            sp_normal: c_sp_normal,
                            sp_cross_prev: c_sp_cross_prev,
                            ascii_cross: c_ascii_cross,
                            nl_isolated: c_nl_isolated,
                            pair_scores: c_pair_scores,
                            other_pieces: c_other_pieces,
                        })
                    })
                    .collect();
                let chunks = chunks?;

                let mut total_arena = 0usize;
                let mut arena_bases = vec![[0u32; SHARDS]; chunks.len()];
                for s in 0..SHARDS {
                    for (ci, ch) in chunks.iter().enumerate() {
                        arena_bases[ci][s] = u32::try_from(total_arena).map_err(|_| {
                            Error::Artifact("SentencePiece vocabulary exceeds 4 GiB".into())
                        })?;
                        total_arena += ch.shards[s].arena_bytes.len();
                    }
                }
                arena = Vec::with_capacity(total_arena);
                for s in 0..SHARDS {
                    for ch in &chunks {
                        arena.extend_from_slice(&ch.shards[s].arena_bytes);
                    }
                }
                for ch in &chunks {
                    max_normal_len = max_normal_len.max(ch.max_normal_len);
                    sp_normal |= ch.sp_normal;
                    nl_isolated &= ch.nl_isolated;
                    for i in 0..128 {
                        ascii_known[i] |= ch.ascii_known[i];
                    }
                    for i in 0..256 {
                        sp_cross_prev[i] |= ch.sp_cross_prev[i];
                        ascii_cross[i] |= ch.ascii_cross[i];
                    }
                    other_pieces.extend_from_slice(&ch.other_pieces);
                }

                let arena_ref: &[u8] = &arena;
                let overflows: Result<Vec<Vec<(usize, PieceSlot)>>, Error> = slots
                    .par_chunks_mut(shard_size)
                    .enumerate()
                    .map(|(s, shard_slots)| {
                        let mut overflow = Vec::new();
                        let next_start = ((s + 1) * shard_size) & mask;
                        for (ci, ch) in chunks.iter().enumerate() {
                            let base_off = u64::from(arena_bases[ci][s]);
                            for &(local_idx, key_or_rel, score_key, len_tag) in
                                &ch.shards[s].entries
                            {
                                let len = (len_tag & LEN_MASK) as usize;
                                let key_or_offset = if len <= 8 {
                                    key_or_rel
                                } else {
                                    base_off + key_or_rel
                                };
                                let new_slot = PieceSlot {
                                    key_or_offset,
                                    score_key,
                                    len_tag,
                                };
                                let mut idx = local_idx as usize;
                                loop {
                                    if idx >= shard_size {
                                        overflow.push((next_start, new_slot));
                                        break;
                                    }
                                    let cur = shard_slots[idx];
                                    if cur.len_tag == EMPTY_SLOT {
                                        shard_slots[idx] = new_slot;
                                        break;
                                    }
                                    if (cur.len_tag & LEN_TAG_MASK) == len_tag {
                                        let matched = if len <= 8 {
                                            cur.key_or_offset == key_or_offset
                                        } else {
                                            let a = cur.key_or_offset as usize;
                                            let b = key_or_offset as usize;
                                            arena_ref[a..a + len] == arena_ref[b..b + len]
                                        };
                                        if matched {
                                            let mut inline_buf = [0u8; 8];
                                            let piece = std::str::from_utf8(slot_bytes(
                                                new_slot,
                                                arena_ref,
                                                &mut inline_buf,
                                            ))
                                            .unwrap_or("");
                                            return Err(Error::Artifact(format!(
                                                "duplicate SentencePiece piece {piece:?}"
                                            )));
                                        }
                                    }
                                    idx += 1;
                                }
                            }
                        }
                        Ok(overflow)
                    })
                    .collect();
                for ov in overflows? {
                    for (start_pos, new_slot) in ov {
                        let len = (new_slot.len_tag & LEN_MASK) as usize;
                        let mut idx = start_pos;
                        loop {
                            let cur = slots[idx];
                            if cur.len_tag == EMPTY_SLOT {
                                slots[idx] = new_slot;
                                break;
                            }
                            if (cur.len_tag & LEN_TAG_MASK) == new_slot.len_tag {
                                let matched = if len <= 8 {
                                    cur.key_or_offset == new_slot.key_or_offset
                                } else {
                                    let a = cur.key_or_offset as usize;
                                    let b = new_slot.key_or_offset as usize;
                                    arena[a..a + len] == arena[b..b + len]
                                };
                                if matched {
                                    let mut inline_buf = [0u8; 8];
                                    let piece = std::str::from_utf8(slot_bytes(
                                        new_slot,
                                        &arena,
                                        &mut inline_buf,
                                    ))
                                    .unwrap_or("");
                                    return Err(Error::Artifact(format!(
                                        "duplicate SentencePiece piece {piece:?}"
                                    )));
                                }
                            }
                            idx = (idx + 1) & mask;
                        }
                    }
                }
                let mut known_sp = ascii_known;
                known_sp[b' ' as usize] = sp_normal;
                for ch in &chunks {
                    for &(m0, m1, sk) in &ch.pair_scores {
                        if known_sp[m0 as usize] && known_sp[m1 as usize] {
                            ascii_sp_pair_scores[((m0 as usize) << 7) | (m1 as usize)] = sk;
                        }
                    }
                }
            }
            #[cfg(not(feature = "parallel"))]
            unreachable!();
        } else {
            let long_bytes: usize = pieces
                .iter()
                .filter(|p| {
                    matches!(p.kind, PieceType::Normal | PieceType::UserDefined)
                        && p.piece.len() > 8
                })
                .fold(0usize, |acc, p| acc.saturating_add(p.piece.len()));
            arena = Vec::with_capacity(long_bytes.min(64 * 1024 * 1024));
            let mut pair_scores: Vec<(u8, u8, u32)> = Vec::with_capacity(2048);

            for p in pieces {
                if !matches!(p.kind, PieceType::Normal | PieceType::UserDefined) {
                    if check_global_uniqueness {
                        other_pieces.push(p.piece);
                    }
                    continue;
                }
                let bytes = p.piece.as_bytes();
                if bytes.is_empty() {
                    continue;
                }
                if bytes.len() > LEN_MASK as usize {
                    return Err(Error::Artifact(
                        "SentencePiece piece exceeds 32767-byte table limit".into(),
                    ));
                }
                let h = hash_bytes(bytes, seed);
                let len_tag = pack_len_tag(bytes.len(), h);
                let inline_key = (bytes.len() <= 8).then(|| pack_inline_u64(bytes));
                let mut idx = (h as usize) & mask;
                while slots[idx].len_tag != EMPTY_SLOT {
                    let slot = slots[idx];
                    if (slot.len_tag & LEN_TAG_MASK) == len_tag {
                        let matched = if let Some(k) = inline_key {
                            slot.key_or_offset == k
                        } else {
                            let start = slot.key_or_offset as usize;
                            &arena[start..start + bytes.len()] == bytes
                        };
                        if matched {
                            return Err(Error::Artifact(format!(
                                "duplicate SentencePiece piece {:?}",
                                p.piece
                            )));
                        }
                    }
                    idx = (idx + 1) & mask;
                }
                let score_key = if p.kind == PieceType::Normal {
                    if !p.score.is_finite() {
                        return Err(Error::Artifact(
                            "non-finite SentencePiece piece score".into(),
                        ));
                    }
                    let sk = score_to_key(p.score);
                    scan_normal_meta(
                        bytes,
                        sk,
                        &mut max_normal_len,
                        &mut ascii_known,
                        &mut sp_normal,
                        &mut sp_cross_prev,
                        &mut ascii_cross,
                        &mut nl_isolated,
                        &mut pair_scores,
                    );
                    sk
                } else {
                    NON_NORMAL_KEY
                };
                let key_or_offset = if let Some(k) = inline_key {
                    k
                } else {
                    let offset = u32::try_from(arena.len()).map_err(|_| {
                        Error::Artifact("SentencePiece vocabulary exceeds 4 GiB".into())
                    })?;
                    arena.extend_from_slice(bytes);
                    u64::from(offset)
                };
                slots[idx] = PieceSlot {
                    key_or_offset,
                    score_key,
                    len_tag,
                };
            }
            let mut known_sp = ascii_known;
            known_sp[b' ' as usize] = sp_normal;
            for &(m0, m1, sk) in &pair_scores {
                if known_sp[m0 as usize] && known_sp[m1 as usize] {
                    ascii_sp_pair_scores[((m0 as usize) << 7) | (m1 as usize)] = sk;
                }
            }
        }

        let mut ascii_sp_known = ascii_known;
        ascii_sp_known[b' ' as usize] = sp_normal;
        for (c, &known) in ascii_sp_known.iter().enumerate() {
            if !known {
                ascii_cross[c << 1] = u64::MAX;
                ascii_cross[(c << 1) | 1] = u64::MAX;
                let hi = c >> 6;
                let bit = 1u64 << (c & 63);
                for prev in 0..128usize {
                    ascii_cross[(prev << 1) | hi] |= bit;
                }
            }
        }
        if nl_isolated && !ascii_known[b'\n' as usize] && has_byte_fallback {
            let nl = b'\n' as usize;
            let nl_hi = nl >> 6;
            let nl_bit = 1u64 << (nl & 63);
            for (c, &known) in ascii_sp_known.iter().enumerate() {
                if c != nl && known {
                    ascii_cross[(c << 1) | nl_hi] &= !nl_bit;
                    ascii_cross[(nl << 1) | (c >> 6)] &= !(1u64 << (c & 63));
                }
            }
        }

        let mut table = Self {
            arena,
            slots,
            mask,
            max_normal_len,
            ascii_known,
            ascii_sp_known,
            ascii_sp_pair_scores,
            ascii_cross,
            sp_cross_prev,
            nl_isolated,
            verified_raw_single: None,
            seed,
        };
        if check_global_uniqueness && !other_pieces.is_empty() {
            let mut seen_other: FxHashSet<&str> =
                FxHashSet::with_capacity_and_hasher(other_pieces.len(), Default::default());
            for piece in other_pieces {
                if !seen_other.insert(piece) || table.contains(piece.as_bytes()) {
                    return Err(Error::Artifact(format!(
                        "duplicate SentencePiece piece {piece:?}"
                    )));
                }
            }
        }
        let qualifies_verified = |slice: &[u8]| -> bool {
            let len = slice.len();
            if len < 2 {
                return false;
            }
            if len <= VERIFIED_SINGLE_MAX_BYTES {
                return true;
            }
            if len > VERIFIED_SINGLE_MAX_BYTES * 3 {
                return false;
            }
            let mut sp_count = 0usize;
            let mut i = 0usize;
            while i + 3 <= len {
                if &slice[i..i + 3] == SP_BYTES {
                    sp_count += 1;
                    i += 3;
                } else {
                    i += 1;
                }
            }
            let raw_len = len - 2 * sp_count;
            (2..=VERIFIED_SINGLE_MAX_BYTES).contains(&raw_len)
        };
        // Fast O(1) verification for 1-, 2-, and 3-scalar `Normal` pieces already in `table`:
        // - 1-scalar: trivially `contains_normal(slice) == true`.
        // - 2-scalar: the sole adjacent pair IS `slice` itself (`Normal`), so it always merges.
        // - 3-scalar `[c0, c1, c2]`: merges to 1 token iff either `(c0, c1)` or `(c1, c2)` is `Normal`
        //   (resolved in L2 `ascii_sp_pair_scores` when both scalars are known ASCII/`▁`).
        let is_verified_normal = |slice: &[u8]| -> bool {
            let mut n_chars = 0usize;
            let mut offsets = [0usize; 4];
            let mut mapped = [0xFFu8; 3];
            let mut p = 0usize;
            while p < slice.len() {
                if n_chars == 3 {
                    return merges_to_single_known_token(&table, slice);
                }
                offsets[n_chars] = p;
                let b = slice[p];
                let step = match b {
                    0..=0x7f => 1,
                    0x80..=0xdf => 2,
                    0xe0..=0xef => 3,
                    _ => 4,
                };
                mapped[n_chars] = if step == 1 && b != b' ' && table.ascii_sp_known[b as usize] {
                    b
                } else if step == 3
                    && p + 3 <= slice.len()
                    && &slice[p..p + 3] == SP_BYTES
                    && table.ascii_sp_known[b' ' as usize]
                {
                    b' '
                } else {
                    0xFF
                };
                n_chars += 1;
                p += step;
            }
            if n_chars <= 2 {
                return true;
            }
            // Exactly 3 scalars: check whether either adjacent 2-scalar prefix/suffix is `Normal`.
            let left_ok = if mapped[0] != 0xFF && mapped[1] != 0xFF {
                table.ascii_sp_pair_scores[((mapped[0] as usize) << 7) | (mapped[1] as usize)]
                    != NO_MERGE_KEY
            } else {
                table.normal_score_key(&slice[..offsets[2]]).is_some()
            };
            if left_ok {
                return true;
            }
            if mapped[1] != 0xFF && mapped[2] != 0xFF {
                table.ascii_sp_pair_scores[((mapped[1] as usize) << 7) | (mapped[2] as usize)]
                    != NO_MERGE_KEY
            } else {
                table.normal_score_key(&slice[offsets[1]..]).is_some()
            }
        };
        #[cfg(feature = "parallel")]
        let verified: Vec<(u32, usize)> = {
            use rayon::prelude::*;
            (0..table.slots.len())
                .into_par_iter()
                .filter_map(|slot_idx| {
                    let slot = table.slots[slot_idx];
                    if slot.len_tag == EMPTY_SLOT || slot.score_key == NON_NORMAL_KEY {
                        return None;
                    }
                    let len = (slot.len_tag & LEN_MASK) as usize;
                    if !(2..=VERIFIED_SINGLE_MAX_BYTES * 3).contains(&len) {
                        return None;
                    }
                    let mut inline_buf = [0u8; 8];
                    let slice = slot_bytes(slot, &table.arena, &mut inline_buf);
                    (qualifies_verified(slice) && is_verified_normal(slice))
                        .then_some((slot.score_key, slot_idx))
                })
                .collect()
        };
        #[cfg(not(feature = "parallel"))]
        let verified: Vec<(u32, usize)> = {
            let mut inline_buf = [0u8; 8];
            (0..table.slots.len())
                .filter_map(|slot_idx| {
                    let slot = table.slots[slot_idx];
                    if slot.len_tag == EMPTY_SLOT || slot.score_key == NON_NORMAL_KEY {
                        return None;
                    }
                    let len = (slot.len_tag & LEN_MASK) as usize;
                    if !(2..=VERIFIED_SINGLE_MAX_BYTES * 3).contains(&len) {
                        return None;
                    }
                    let slice = slot_bytes(slot, &table.arena, &mut inline_buf);
                    (qualifies_verified(slice) && is_verified_normal(slice))
                        .then_some((slot.score_key, slot_idx))
                })
                .collect()
        };
        if !verified.is_empty() {
            for &(_, slot_idx) in &verified {
                table.slots[slot_idx].len_tag |= VERIFIED_SINGLE_BIT;
            }
            // Normalized `▁` lookups already check `VERIFIED_SINGLE_BIT` in `table.slots`;
            // `verified_raw_single` is only probed on raw pre-escape bytes (`" word"`), so store
            // only raw unescaped forms and skip 1-2 byte known ASCII pairs handled by L2 tables.
            let slots_ref = &table.slots;
            let arena_ref = &table.arena;
            let ascii_sp_known = &table.ascii_sp_known;
            table.verified_raw_single = PieceSet::build_from_slice(
                &verified,
                verified.len(),
                true,
                |&(score_key, slot_idx), push| {
                    let slot = slots_ref[slot_idx];
                    let mut inline_buf = [0u8; 8];
                    let slice = slot_bytes(slot, arena_ref, &mut inline_buf);
                    if !slice.contains(&b' ') {
                        let mut scratch = [0u8; VERIFIED_SINGLE_MAX_BYTES];
                        let raw: &[u8] = match replace_sp_bytes_stack(slice, &mut scratch) {
                            Some(Some(n)) => &scratch[..n],
                            Some(None) if slice.len() <= VERIFIED_SINGLE_MAX_BYTES => slice,
                            _ => return,
                        };
                        let skip_l2_ascii =
                            (raw.len() == 1 && raw[0] < 128 && ascii_sp_known[raw[0] as usize])
                                || (raw.len() == 2
                                    && (raw[0] | raw[1]) < 128
                                    && ascii_sp_known[raw[0] as usize]
                                    && ascii_sp_known[raw[1] as usize]);
                        if !skip_l2_ascii {
                            push(raw, u64::from(score_key));
                        }
                    }
                },
            )?;
        }
        Ok(table)
    }

    #[inline(always)]
    fn ascii_pair_crosses(&self, prev: u8, cur: u8) -> bool {
        (self.ascii_cross[((prev as usize) << 1) | ((cur as usize) >> 6)] >> (cur & 63)) & 1 != 0
    }

    #[inline(always)]
    fn lookup_raw_hashed(&self, bytes: &[u8], h: u64) -> Option<u32> {
        let len = bytes.len();
        let target = pack_len_tag(len, h);
        let mut idx = (h as usize) & self.mask;
        if len <= 8 {
            let key = pack_inline_u64(bytes);
            loop {
                let slot = self.slots[idx];
                if slot.len_tag == EMPTY_SLOT {
                    return None;
                }
                if (slot.len_tag & LEN_TAG_MASK) == target && slot.key_or_offset == key {
                    return Some(slot.score_key);
                }
                idx = (idx + 1) & self.mask;
            }
        }
        loop {
            let slot = self.slots[idx];
            if slot.len_tag == EMPTY_SLOT {
                return None;
            }
            if (slot.len_tag & LEN_TAG_MASK) == target {
                let start = slot.key_or_offset as usize;
                if &self.arena[start..start + len] == bytes {
                    return Some(slot.score_key);
                }
            }
            idx = (idx + 1) & self.mask;
        }
    }

    #[inline(always)]
    fn lookup_raw(&self, bytes: &[u8]) -> Option<u32> {
        let len = bytes.len();
        if len == 0 || len > LEN_MASK as usize {
            return None;
        }
        let h = hash_bytes(bytes, self.seed);
        self.lookup_raw_hashed(bytes, h)
    }

    #[inline(always)]
    fn is_verified_single(&self, bytes: &[u8]) -> bool {
        let len = bytes.len();
        if len == 0 || len > VERIFIED_SINGLE_MAX_BYTES {
            return false;
        }
        let h = hash_bytes(bytes, self.seed);
        let target = pack_len_tag(len, h) | VERIFIED_SINGLE_BIT;
        let mut idx = (h as usize) & self.mask;
        if len <= 8 {
            let key = pack_inline_u64(bytes);
            loop {
                let slot = self.slots[idx];
                if slot.len_tag == EMPTY_SLOT {
                    return false;
                }
                if slot.len_tag == target && slot.key_or_offset == key {
                    return true;
                }
                idx = (idx + 1) & self.mask;
            }
        }
        loop {
            let slot = self.slots[idx];
            if slot.len_tag == EMPTY_SLOT {
                return false;
            }
            if slot.len_tag == target {
                let start = slot.key_or_offset as usize;
                if &self.arena[start..start + len] == bytes {
                    return true;
                }
            }
            idx = (idx + 1) & self.mask;
        }
    }

    #[inline(always)]
    fn normal_score_key(&self, bytes: &[u8]) -> Option<u32> {
        if bytes.len() > self.max_normal_len {
            return None;
        }
        match self.lookup_raw(bytes) {
            Some(key) if key != NON_NORMAL_KEY => Some(key),
            _ => None,
        }
    }

    /// Look up `normal_score_key` for an ASCII raw slice where `' '` maps to `▁`,
    /// avoiding any heap allocation or UTF-8 validation.
    #[inline(always)]
    fn normal_score_key_raw_ascii(&self, slice: &[u8]) -> Option<u32> {
        let Some(first_sp) = memchr::memchr(b' ', slice) else {
            return self.normal_score_key(slice);
        };
        if first_sp == 0 && !slice[1..].contains(&b' ') {
            let total = 2 + slice.len();
            if total > self.max_normal_len {
                return None;
            }
            if total <= 8 {
                let mut buf = [0u8; 8];
                buf[..3].copy_from_slice(SP_BYTES);
                buf[3..total].copy_from_slice(&slice[1..]);
                return self.normal_score_key(&buf[..total]);
            }
            let mut buf = [0u8; SMALL_CHUNK_MAX_CHARS + 4];
            buf[..3].copy_from_slice(SP_BYTES);
            buf[3..total].copy_from_slice(&slice[1..]);
            return self.normal_score_key(&buf[..total]);
        }
        let mut buf = [0u8; SMALL_CHUNK_MAX_CHARS * 3];
        let mut out_len = 0usize;
        for &b in slice {
            if b == b' ' {
                buf[out_len..out_len + 3].copy_from_slice(SP_BYTES);
                out_len += 3;
            } else {
                buf[out_len] = b;
                out_len += 1;
            }
        }
        self.normal_score_key(&buf[..out_len])
    }

    #[inline(always)]
    fn contains(&self, bytes: &[u8]) -> bool {
        self.lookup_raw(bytes).is_some()
    }

    #[inline(always)]
    fn contains_normal(&self, bytes: &[u8]) -> bool {
        if bytes.len() == 1 && bytes[0] < 128 {
            return self.ascii_known[bytes[0] as usize];
        }
        self.normal_score_key(bytes).is_some()
    }
}

/// Map a finite `f32` score to a strictly order-preserving `u32` key (`< u32::MAX`),
/// normalizing `-0.0` to `+0.0` so tie-breaking matches `f32::partial_cmp`.
#[inline(always)]
fn score_to_key(score: f32) -> u32 {
    let normalized = if score == 0.0 { 0.0 } else { score };
    let bits = normalized.to_bits();
    if bits & 0x8000_0000 != 0 {
        !bits
    } else {
        bits ^ 0x8000_0000
    }
}

#[inline(always)]
fn pack_len_tag(len: usize, hash: u64) -> u32 {
    (len as u32 & LEN_MASK) | ((((hash >> 32) as u32) & 0xFFFF) << TAG_SHIFT)
}

#[inline(always)]
fn hash_bytes(bytes: &[u8], seed: u64) -> u64 {
    const K: u64 = 0x517cc1b727220a95;
    let len = bytes.len();
    let mut hash = (len as u64 ^ seed).wrapping_mul(K);
    if len >= 8 {
        let (chunks, rem) = bytes.as_chunks::<8>();
        for chunk in chunks {
            hash = (hash.rotate_left(5) ^ u64::from_le_bytes(*chunk)).wrapping_mul(K);
        }
        if !rem.is_empty() {
            let last = u64::from_le_bytes(*bytes.last_chunk::<8>().unwrap());
            hash = (hash.rotate_left(5) ^ last).wrapping_mul(K);
        }
    } else if len >= 4 {
        let lo = u32::from_le_bytes(*bytes.first_chunk::<4>().unwrap()) as u64;
        let hi = u32::from_le_bytes(*bytes.last_chunk::<4>().unwrap()) as u64;
        hash = (hash.rotate_left(5) ^ (lo | (hi << 32))).wrapping_mul(K);
    } else if len > 0 {
        let tail = u64::from(bytes[0])
            | (u64::from(bytes[len >> 1]) << 8)
            | (u64::from(bytes[len - 1]) << 16);
        hash = (hash.rotate_left(5) ^ tail).wrapping_mul(K);
    }
    // Multiplication only carries entropy upward; fold high bits into the low bits
    // the open-addressing mask selects.
    hash ^= hash >> 33;
    hash = hash.wrapping_mul(0xff51afd7ed558ccd);
    hash ^ (hash >> 29)
}

struct Symbol {
    start: u32,
    end: u32,
    prev: u32,
    next: u32,
    flags: u8,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Candidate {
    score_key: u32,
    left: Reverse<u32>,
    right: u32,
    end: u32,
}

impl Processor {
    pub(crate) fn load(bytes: &[u8]) -> Result<Self, Error> {
        let proto = parse_spm_proto(bytes)?;
        let identity_spaces = proto.spec.identity_spaces();
        let identity_dummy_prefix_spec = proto.spec.identity_spaces_with_dummy();
        let has_users = proto
            .pieces
            .iter()
            .any(|p| p.kind == PieceType::UserDefined);
        let identity_dummy_prefix = proto.model_type == ModelType::Bpe
            && identity_dummy_prefix_spec
            && !has_users
            && !proto.has_denormalizer_charsmap;
        let precompiled_bpe = if proto.model_type == ModelType::Bpe
            && !identity_spaces
            && !identity_dummy_prefix
            && !has_users
            && !proto.has_denormalizer_charsmap
            && !proto.spec.remove_extra_whitespaces
            && proto.spec.escape_whitespaces
            && !proto.spec.treat_whitespace_as_suffix
            && !proto.spec.has_rule_tsv
            && let Some(raw_cm) = proto.spec.charsmap
        {
            PrecompiledCharsmap::from_bytes(raw_cm)
                .ok()
                .map(|cm| (cm, proto.spec.add_dummy_prefix))
        } else {
            None
        };
        let fast_identity_bpe = proto.model_type == ModelType::Bpe
            && (identity_spaces || identity_dummy_prefix || precompiled_bpe.is_some())
            && !proto.has_denormalizer_charsmap;

        let sp = if fast_identity_bpe {
            None
        } else {
            Some(
                SentencePieceProcessor::from_serialized_model(bytes)
                    .map_err(|e| Error::Artifact(e.to_string()))?,
            )
        };
        let byte_fallback = proto.pieces.iter().any(|p| p.kind == PieceType::Byte);
        let bpe_table = if proto.model_type == ModelType::Bpe {
            Some(PieceTable::build_from_raw(
                &proto.pieces,
                byte_fallback,
                fast_identity_bpe,
            )?)
        } else {
            None
        };
        let users: Vec<&str> = proto
            .pieces
            .iter()
            .filter(|p| p.kind == PieceType::UserDefined)
            .map(|p| p.piece)
            .collect();
        if users.iter().any(|u| u.is_empty()) {
            return Err(Error::Artifact(
                "SentencePiece model contains empty user-defined piece".into(),
            ));
        }
        let user_pieces_known = bpe_table
            .as_ref()
            .is_some_and(|t| users.iter().all(|u| t.contains(u.as_bytes())));
        let mut user_pieces_streamable = true;
        let mut non_space_users = Vec::new();
        let mut user_sp_runs = 0u64;
        let mut user_nl_runs = 0u64;
        let mut other_user_has_nl = false;
        for &u in &users {
            if u.bytes().all(|b| b == b'\n')
                && (1..=63).contains(&u.len())
                && bpe_table.as_ref().is_some_and(|t| t.contains(u.as_bytes()))
            {
                user_nl_runs |= 1u64 << u.len();
            } else if !u.contains(' ') && !u.contains('▁') {
                if u.contains('\n') {
                    other_user_has_nl = true;
                }
                non_space_users.push(u);
            } else if u.chars().all(|c| c == '▁') {
                let count = u.len() / 3;
                let known = bpe_table.as_ref().is_some_and(|t| t.contains(u.as_bytes()));
                if (2..=63).contains(&count) && known {
                    user_sp_runs |= 1u64 << count;
                } else {
                    user_pieces_streamable = false;
                    break;
                }
            } else {
                user_pieces_streamable = false;
                break;
            }
        }
        if user_pieces_streamable && other_user_has_nl && user_nl_runs != 0 {
            user_nl_runs = 0;
            non_space_users.clear();
            for &u in &users {
                if !u.contains(' ') && !u.contains('▁') {
                    non_space_users.push(u);
                }
            }
        }
        let user_non_space = if user_pieces_streamable && !non_space_users.is_empty() {
            let no_flags = AddedFlags {
                single_word: false,
                lstrip: false,
                rstrip: false,
            };
            let entries: Vec<(&str, AddedFlags)> =
                non_space_users.into_iter().map(|s| (s, no_flags)).collect();
            AddedMatcher::build(&entries)?
        } else {
            None
        };
        let user_non_space_no_nl = !other_user_has_nl;
        // On streaming identity-space BPE models (`Gemma 2/3`, `Gemini 2.0-4`), `count_streaming_plain`
        // handles all user pieces via `user_non_space` + run bitmasks and never reads `user_pieces`.
        let need_user_pieces = !(bpe_table.is_some() && identity_spaces && user_pieces_streamable);
        let user_pieces = if !need_user_pieces || users.is_empty() {
            None
        } else {
            Some(
                AhoCorasick::builder()
                    .match_kind(MatchKind::LeftmostLongest)
                    .build(users)
                    .map_err(|e| Error::Artifact(e.to_string()))?,
            )
        };
        #[cfg(feature = "parallel")]
        let unigram_parallel_ascii = if bpe_table.is_none()
            && proto.model_type == ModelType::Unigram
            && !proto.spec.treat_whitespace_as_suffix
            && proto.spec.add_dummy_prefix
            && proto.spec.escape_whitespaces
            && !proto.spec.has_rule_tsv
        {
            let mut has_sp = false;
            let mut no_interior_sp = true;
            let mut safe_ascii = [false; 128];
            for p in &proto.pieces {
                if p.kind == PieceType::Normal {
                    let b = p.piece.as_bytes();
                    if b == SP_BYTES {
                        has_sp = true;
                    } else if b.len() == 1 && (0x21..=0x7e).contains(&b[0]) {
                        safe_ascii[b[0] as usize] = true;
                    }
                }
                if let Some(first) = p.piece.chars().next()
                    && p.piece[first.len_utf8()..].contains('▁')
                {
                    no_interior_sp = false;
                    break;
                }
            }
            if byte_fallback {
                for slot in &mut safe_ascii[0x21..=0x7e] {
                    *slot = true;
                }
            }
            let charsmap_safe = match proto.spec.charsmap {
                None => true,
                Some(raw) => match PrecompiledCharsmap::from_bytes(raw) {
                    Ok(cm)
                        if cm.can_spm_space_seam()
                            && cm.printable_ascii_space_split_safe(&[false; 128], false) =>
                    {
                        for b in 0x21u8..=0x7eu8 {
                            if !cm.is_spm_space_seam_prev(b) || !cm.is_spm_ascii_standalone(b) {
                                safe_ascii[b as usize] = false;
                            }
                        }
                        true
                    }
                    _ => false,
                },
            };
            (has_sp && no_interior_sp && charsmap_safe).then_some(safe_ascii)
        } else {
            None
        };
        let max_token_bytes = if identity_spaces
            && byte_fallback
            && bpe_table
                .as_ref()
                .is_some_and(|t| t.contains_normal(SP_BYTES))
        {
            let max_piece = proto
                .pieces
                .iter()
                .filter(|p| matches!(p.kind, PieceType::Normal | PieceType::UserDefined))
                .map(|p| p.piece.len() as u64)
                .max()
                .unwrap_or(1);
            Some(max_piece.max(1))
        } else {
            None
        };
        let keep_sp = bpe_table.is_none()
            || (!identity_spaces && !identity_dummy_prefix && precompiled_bpe.is_none());
        Ok(Self {
            sp: if keep_sp { sp } else { None },
            bpe_table,
            user_pieces,
            user_pieces_known,
            user_non_space,
            user_sp_runs: if user_pieces_streamable {
                user_sp_runs
            } else {
                0
            },
            user_nl_runs: if user_pieces_streamable {
                user_nl_runs
            } else {
                0
            },
            user_non_space_no_nl,
            user_pieces_streamable,
            identity_spaces,
            identity_dummy_prefix,
            precompiled_bpe,
            byte_fallback,
            max_token_bytes,
            #[cfg(feature = "parallel")]
            unigram_parallel_ascii,
        })
    }

    #[inline]
    pub(crate) fn is_byte_bounded(&self) -> bool {
        self.identity_spaces
            && self
                .bpe_table
                .as_ref()
                .is_some_and(|t| t.contains_normal(SP_BYTES))
    }

    #[inline]
    pub(crate) fn max_token_bytes(&self) -> Option<u64> {
        self.max_token_bytes
    }

    /// Single-pass prefix hint for `budget` tokens on identity-space BPE SentencePiece models
    /// (Gemma 2/3, Gemini 2.0–3).
    pub(crate) fn budget_prefix_hint(&self, text: &str, budget: u64) -> Option<crate::PrefixHint> {
        let table = self.bpe_table.as_ref()?;
        if !self.identity_spaces || !self.user_pieces_streamable {
            return None;
        }
        if text.is_empty() {
            return Some(crate::PrefixHint::Fits(0));
        }
        if budget == 0 {
            return Some(crate::PrefixHint::Exceeded {
                cut: 0,
                tokens_at_cut: Some(0),
            });
        }
        let mut tokens = 0u64;
        let mut was_unknown = false;
        let mut cut = text.len();
        let mut outcome = 0u8; // 0 = fits, 1 = exceeded, 2 = aborted, 3 = err
        let step_raw_span = |span_start: usize,
                             span_end: usize,
                             tokens: &mut u64,
                             was_unknown: &mut bool,
                             cut: &mut usize,
                             outcome: &mut u8|
         -> bool {
            let mut cont = true;
            visit_special_runs(
                &text[span_start..span_end],
                self.user_sp_runs,
                self.user_nl_runs,
                |is_run, rs, re| {
                    if is_run {
                        *was_unknown = false;
                        if *tokens < budget {
                            *tokens += 1;
                            true
                        } else {
                            *outcome = 1;
                            cont = false;
                            *cut = span_start + rs;
                            false
                        }
                    } else {
                        let base = span_start + rs;
                        for_each_streaming_raw_chunk(
                            table,
                            &text[base..span_start + re],
                            |s, e| {
                                let rem = budget - *tokens;
                                let max_eager = usize::try_from(rem.saturating_mul(16))
                                    .unwrap_or(usize::MAX)
                                    .max(4096);
                                if e - s > max_eager {
                                    *outcome = 2;
                                    cont = false;
                                    *cut = base + s;
                                    return false;
                                }
                                let Ok(ct) = self.count_raw_chunk(
                                    table,
                                    &text[base + s..base + e],
                                    was_unknown,
                                ) else {
                                    *outcome = 3;
                                    cont = false;
                                    return false;
                                };
                                if *tokens + ct <= budget {
                                    *tokens += ct;
                                    true
                                } else {
                                    *outcome = 1;
                                    cont = false;
                                    *cut = base + s;
                                    false
                                }
                            },
                        );
                        cont
                    }
                },
            );
            cont
        };
        if let Some(matcher) = &self.user_non_space {
            matcher.for_each_part(text, |is_added, s, e| {
                if !is_added {
                    step_raw_span(s, e, &mut tokens, &mut was_unknown, &mut cut, &mut outcome)
                } else {
                    let piece = &text.as_bytes()[s..e];
                    let unknown = !(self.user_pieces_known || table.contains(piece));
                    let ct = if !unknown {
                        1
                    } else if self.byte_fallback {
                        piece.len() as u64
                    } else {
                        u64::from(!was_unknown)
                    };
                    was_unknown = unknown;
                    if tokens + ct <= budget {
                        tokens += ct;
                        true
                    } else {
                        outcome = 1;
                        cut = s;
                        false
                    }
                }
            });
        } else {
            step_raw_span(
                0,
                text.len(),
                &mut tokens,
                &mut was_unknown,
                &mut cut,
                &mut outcome,
            );
        }
        match outcome {
            0 => Some(crate::PrefixHint::Fits(tokens)),
            1 => Some(crate::PrefixHint::Exceeded {
                cut,
                tokens_at_cut: None,
            }),
            2 => Some(crate::PrefixHint::Aborted {
                cut,
                tokens_at_cut: None,
            }),
            _ => None,
        }
    }

    /// Count tokens treating user-defined / control pieces as ordinary literal text.
    pub(crate) fn count_ordinary(&self, text: &str) -> Result<u64, Error> {
        let Some(table) = &self.bpe_table else {
            if self.user_pieces.is_some() {
                return Err(Error::Unsupported(
                    "SpecialTokens::OrdinaryOnly is not supported for SentencePiece Unigram models with user-defined pieces"
                        .into(),
                ));
            }
            return self.count(text);
        };
        if text.is_empty() {
            return Ok(0);
        }
        if text.len() >= NONE as usize {
            return Err(Error::Invalid(
                "input exceeds SentencePiece 4 GiB limit".into(),
            ));
        }
        let mut was_unknown = false;
        if self.identity_spaces {
            // Share the bounded per-span cache with the normal scan.
            // Ordinary mode passes both user-defined run masks as zero.
            return self.count_streaming_raw_span_serial(table, text, &mut was_unknown, false);
        }
        if self.identity_dummy_prefix {
            return self.count_streaming_top_serial_ex(table, text, true);
        }
        if let Some((cm, add_dummy_prefix)) = &self.precompiled_bpe {
            return self.count_precompiled_bpe(table, cm, *add_dummy_prefix, text, false);
        }
        let norm = self
            .sp
            .as_ref()
            .expect("non-identity SentencePiece retains processor")
            .normalize(text)
            .map_err(|e| Error::Tokenization(e.to_string()))?;
        if norm.is_empty() {
            return Ok(0);
        }
        if norm.len() >= NONE as usize {
            return Err(Error::Invalid(
                "input exceeds SentencePiece 4 GiB limit".into(),
            ));
        }
        self.count_plain_span(table, &norm, &mut was_unknown)
    }

    pub(crate) fn count(&self, text: &str) -> Result<u64, Error> {
        self.count_with_parallel(text, true)
    }

    pub(crate) fn count_serial(&self, text: &str) -> Result<u64, Error> {
        self.count_with_parallel(text, false)
    }

    /// Count an interior stream/seam segment (`is_first == false`), suppressing `add_dummy_prefix`
    /// on `identity_dummy_prefix` (Mistral v1 / `mistral-embed`) and `precompiled_bpe` (Parakeet v2).
    pub(crate) fn count_interior(&self, text: &str) -> Result<u64, Error> {
        if text.is_empty() {
            return Ok(0);
        }
        if let Some(table) = &self.bpe_table {
            if self.identity_dummy_prefix && self.user_pieces_streamable {
                if text.len() >= NONE as usize {
                    return Err(Error::Invalid(
                        "input exceeds SentencePiece 4 GiB limit".into(),
                    ));
                }
                return self.count_streaming_top_serial_ex(table, text, false);
            }
            if let Some((cm, _)) = &self.precompiled_bpe {
                return self.count_precompiled_bpe(table, cm, false, text, false);
            }
        }
        self.count(text)
    }

    /// Count an interior slice reusing a caller-owned `MergeCache` across sampled windows.
    pub(crate) fn count_interior_with_cache<'a>(
        &self,
        text: &'a str,
        cache: &mut MergeCache<'a, (u64, bool)>,
    ) -> Result<u64, Error> {
        if text.is_empty() {
            return Ok(0);
        }
        if let Some(table) = &self.bpe_table
            && self.user_pieces_streamable
        {
            if self.identity_spaces {
                if text.len() >= NONE as usize {
                    return Err(Error::Invalid(
                        "input exceeds SentencePiece 4 GiB limit".into(),
                    ));
                }
                let skip_user = !self.has_user_non_space_in(text);
                return self.count_streaming_segment_cached(text, false, skip_user, Some(cache));
            }
            if self.identity_dummy_prefix {
                if text.len() >= NONE as usize {
                    return Err(Error::Invalid(
                        "input exceeds SentencePiece 4 GiB limit".into(),
                    ));
                }
                let mut was_unknown = false;
                return self.count_streaming_raw_span_with_cache(
                    table,
                    text,
                    &mut was_unknown,
                    false,
                    Some(cache),
                );
            }
        }
        self.count_interior(text)
    }

    #[inline]
    pub(crate) fn supports_token_spans(&self) -> bool {
        self.bpe_table.as_ref().is_some_and(|table| {
            self.identity_spaces && self.user_pieces_streamable && table.contains_normal(SP_BYTES)
        })
    }

    fn count_with_parallel(&self, text: &str, allow_parallel: bool) -> Result<u64, Error> {
        let Some(table) = &self.bpe_table else {
            #[cfg(feature = "parallel")]
            if allow_parallel
                && let Some(safe_ascii) = &self.unigram_parallel_ascii
                && self
                    .user_pieces
                    .as_ref()
                    .is_none_or(|ac| !ac.is_match(text.as_bytes()))
                && let Some(_permit) = crate::backends::split_permit(text.len())
            {
                let splits = crate::backends::find_parallel_splits(
                    text,
                    crate::backends::PARALLEL_MIN_CHUNK_BYTES,
                    |bytes, start, limit| {
                        let lim = limit.min(bytes.len().saturating_sub(1));
                        let mut scan = start.max(1);
                        while scan < lim {
                            let Some(rel) = memchr::memchr(b' ', &bytes[scan..lim]) else {
                                break;
                            };
                            let pos = scan + rel;
                            let prev = bytes[pos - 1];
                            let next = bytes[pos + 1];
                            if prev < 128
                                && next < 128
                                && safe_ascii[prev as usize]
                                && safe_ascii[next as usize]
                            {
                                return Some(pos);
                            }
                            scan = pos + 1;
                        }
                        None
                    },
                );
                if splits.len() >= 3 {
                    use rayon::prelude::*;
                    let sp = self
                        .sp
                        .as_ref()
                        .expect("non-BPE SentencePiece retains processor");
                    return (0..splits.len() - 1)
                        .into_par_iter()
                        .try_fold(
                            || 0u64,
                            |acc, i| {
                                let s = if i == 0 { splits[i] } else { splits[i] + 1 };
                                let e = splits[i + 1];
                                let n = sp
                                    .encode_to_ids(&text[s..e])
                                    .map(|x| x.len() as u64)
                                    .map_err(|e| Error::Tokenization(e.to_string()))?;
                                Ok(acc + n)
                            },
                        )
                        .try_reduce(|| 0u64, |a, b| Ok(a + b));
                }
            }
            let _ = allow_parallel;
            return self
                .sp
                .as_ref()
                .expect("non-BPE SentencePiece retains processor")
                .encode_to_ids(text)
                .map(|x| x.len() as u64)
                .map_err(|e| Error::Tokenization(e.to_string()));
        };
        if (self.identity_spaces || self.identity_dummy_prefix) && self.user_pieces_streamable {
            if text.is_empty() {
                return Ok(0);
            }
            if text.len() >= NONE as usize {
                return Err(Error::Invalid(
                    "input exceeds SentencePiece 4 GiB limit".into(),
                ));
            }
            #[cfg(feature = "parallel")]
            if allow_parallel
                && table.nl_isolated
                && self.byte_fallback
                && self.user_non_space_no_nl
                && let Some(_permit) = crate::backends::split_permit(text.len())
            {
                use rayon::prelude::*;
                let splits = crate::backends::hf_metaspace_bpe::find_safe_metaspace_splits(
                    text,
                    &table.sp_cross_prev,
                    crate::backends::PARALLEL_MIN_CHUNK_BYTES,
                    true, // Keep each user-defined space run entirely on the right.
                );
                if splits.len() >= 3 {
                    return (0..splits.len() - 1)
                        .into_par_iter()
                        .try_fold(
                            || 0u64,
                            |acc, i| {
                                Ok(acc
                                    + self.count_streaming_top_serial_ex(
                                        table,
                                        &text[splits[i]..splits[i + 1]],
                                        self.identity_dummy_prefix && i == 0,
                                    )?)
                            },
                        )
                        .try_reduce(|| 0u64, |a, b| Ok(a + b));
                }
            }
            let _ = allow_parallel;
            return self.count_streaming_top_serial_ex(table, text, self.identity_dummy_prefix);
        }
        if let Some((cm, add_dummy_prefix)) = &self.precompiled_bpe {
            return self.count_precompiled_bpe(table, cm, *add_dummy_prefix, text, allow_parallel);
        }
        let norm = if self.identity_spaces {
            escape_spaces(text, '▁')
        } else {
            Cow::Owned(
                self.sp
                    .as_ref()
                    .expect("non-identity SentencePiece retains processor")
                    .normalize(text)
                    .map_err(|e| Error::Tokenization(e.to_string()))?,
            )
        };
        if norm.is_empty() {
            return Ok(0);
        }
        if norm.len() >= NONE as usize {
            return Err(Error::Invalid(
                "input exceeds SentencePiece 4 GiB limit".into(),
            ));
        }

        let norm_bytes = norm.as_bytes();
        let mut total = 0u64;
        let mut was_unknown = false;
        let mut cursor = 0usize;
        if let Some(matcher) = &self.user_pieces {
            for m in matcher.find_iter(norm_bytes) {
                if m.start() > cursor {
                    total +=
                        self.count_plain_span(table, &norm[cursor..m.start()], &mut was_unknown)?;
                }
                let piece = &norm_bytes[m.start()..m.end()];
                let unknown = !(self.user_pieces_known || table.contains(piece));
                total += if !unknown {
                    1
                } else if self.byte_fallback {
                    piece.len() as u64
                } else {
                    u64::from(!was_unknown)
                };
                was_unknown = unknown;
                cursor = m.end();
            }
        }
        if cursor < norm.len() {
            #[cfg(feature = "parallel")]
            if allow_parallel
                && cursor == 0
                && table.contains_normal(SP_BYTES)
                && let Some(_permit) = crate::backends::split_permit(norm.len())
            {
                let splits = crate::backends::find_parallel_splits(
                    &norm,
                    crate::backends::PARALLEL_MIN_CHUNK_BYTES,
                    |bytes, start, limit| {
                        let lim = limit.min(bytes.len().saturating_sub(3));
                        let mut scan = start.max(3);
                        while scan < lim {
                            let Some(rel) = memchr::memchr(SP_BYTES[0], &bytes[scan..lim]) else {
                                break;
                            };
                            let i = scan + rel;
                            if bytes[i + 1] == SP_BYTES[1]
                                && bytes[i + 2] == SP_BYTES[2]
                                && !table.sp_cross_prev[bytes[i - 1] as usize]
                                && &bytes[i - 3..i] != SP_BYTES
                                && (self.byte_fallback
                                    || (bytes[i - 1] < 128
                                        && table.ascii_known[bytes[i - 1] as usize]))
                            {
                                return Some(i);
                            }
                            scan = i + 1;
                        }
                        None
                    },
                );
                if splits.len() >= 3 {
                    use rayon::prelude::*;
                    return (0..splits.len() - 1)
                        .into_par_iter()
                        .try_fold(
                            || 0u64,
                            |acc, i| {
                                let mut unk = false;
                                Ok(acc
                                    + self.count_plain_span(
                                        table,
                                        &norm[splits[i]..splits[i + 1]],
                                        &mut unk,
                                    )?)
                            },
                        )
                        .try_reduce(|| 0u64, |a, b| Ok(a + b));
                }
            }
            total += self.count_plain_span(table, &norm[cursor..], &mut was_unknown)?;
        }
        Ok(total)
    }

    /// Split a user-piece-free normalized span only at mathematically proven zero-crossing
    /// `Normal`-piece boundaries (`▁` after a non-crossing byte, and `\n` transitions when
    /// `\n` is isolated in the vocabulary), then count each independent chunk.
    fn count_plain_span<'a>(
        &self,
        table: &PieceTable,
        span: &'a str,
        was_unknown: &mut bool,
    ) -> Result<u64, Error> {
        MergeCache::with_for_len(span.len(), |mut cache| {
            let bytes = span.as_bytes();
            let n = bytes.len();
            let mut total = 0u64;
            let mut chunk_start = 0usize;
            let mut i = 1usize;
            let mut count_piece = |chunk: &'a str, was_unknown: &mut bool| -> Result<u64, Error> {
                if !*was_unknown && let Some(c) = cache.as_deref_mut() {
                    let (n, end_unk) = c.try_count(chunk.as_bytes(), || {
                        let mut unk = false;
                        self.count_plain_chunk(table, chunk, &mut unk)
                            .map(|ct| (ct, unk))
                    })?;
                    *was_unknown = end_unk;
                    return Ok(n);
                }
                self.count_plain_chunk(table, chunk, was_unknown)
            };
            while i < n {
                let b = bytes[i];
                let split_sp = b == SP_BYTES[0]
                    && i + 3 <= n
                    && bytes[i + 1] == SP_BYTES[1]
                    && bytes[i + 2] == SP_BYTES[2]
                    && !table.sp_cross_prev[bytes[i - 1] as usize]
                    && (i < 3 || &bytes[i - 3..i] != SP_BYTES);
                let split_nl = table.nl_isolated && ((b == b'\n') != (bytes[i - 1] == b'\n'));
                if split_sp || split_nl {
                    total += count_piece(&span[chunk_start..i], was_unknown)?;
                    chunk_start = i;
                    i += if split_sp { 3 } else { 1 };
                } else {
                    i += 1;
                }
            }
            if chunk_start < n {
                total += count_piece(&span[chunk_start..], was_unknown)?;
            }
            Ok(total)
        })
    }

    pub(crate) fn is_nl_isolated(&self) -> bool {
        self.identity_spaces
            && self.user_pieces_streamable
            && self.byte_fallback
            && self.user_non_space_no_nl
            && self.bpe_table.as_ref().is_some_and(|t| t.nl_isolated)
    }

    /// True when `SentencePiece` BPE supports zero-crossing metaspace (`\n` / `' '`) stream seams
    /// (including `identity_dummy_prefix` models such as `mistral-embed` via `count_interior`).
    pub(crate) fn can_stream_metaspace(&self) -> bool {
        (self.identity_spaces || self.identity_dummy_prefix)
            && self.user_pieces_streamable
            && self.byte_fallback
            && self.user_non_space_no_nl
            && self.bpe_table.as_ref().is_some_and(|t| t.nl_isolated)
    }

    /// True when `precompiled_bpe` (e.g. `nvidia/parakeet-tdt-0.6b-v2`) supports ASCII space seams
    /// (`prev | ' '` where no charsmap rule consumes `' '` or ends on `prev`).
    pub(crate) fn can_stream_precompiled_bpe(&self) -> bool {
        self.bpe_table.is_some()
            && self
                .precompiled_bpe
                .as_ref()
                .is_some_and(|(cm, _)| cm.can_spm_space_seam())
    }

    pub(crate) fn can_stream_seam(&self) -> bool {
        self.can_stream_metaspace() || self.can_stream_precompiled_bpe()
    }

    #[inline]
    pub(crate) fn is_precompiled_bpe_seam(&self, bytes: &[u8], pos: usize) -> bool {
        let (Some(table), Some((cm, _))) = (&self.bpe_table, &self.precompiled_bpe) else {
            return false;
        };
        if pos == 0 || pos >= bytes.len() || bytes[pos] != b' ' || !cm.can_spm_space_seam() {
            return false;
        }
        let prev = bytes[pos - 1];
        cm.is_spm_space_seam_prev(prev)
            && !table.sp_cross_prev[prev as usize]
            && (self.byte_fallback || table.ascii_known[prev as usize])
    }

    pub(crate) fn stream_space_cross_prev(&self) -> Option<&[bool; 256]> {
        // Streamable user pieces containing spaces are pure ▁ runs. A cut
        // before a run (never inside it) cannot split one of these pieces.
        if self.is_nl_isolated() {
            self.bpe_table.as_ref().map(|t| &t.sp_cross_prev)
        } else {
            None
        }
    }

    pub(crate) fn stream_space_cross_prev_all(&self) -> Option<&[bool; 256]> {
        if self.can_stream_metaspace() {
            self.bpe_table.as_ref().map(|t| &t.sp_cross_prev)
        } else {
            None
        }
    }

    /// Return exact contiguous UTF-8 source byte spans for each token on identity-space
    /// SentencePiece BPE models (Gemma 2/3, Gemini 2.0–4).
    pub(crate) fn token_spans(
        &self,
        text: &str,
    ) -> Result<Option<Vec<std::ops::Range<usize>>>, Error> {
        let mut out = Vec::with_capacity(text.len() / 3 + 4);
        Ok(self.token_spans_into(text, &mut out)?.then_some(out))
    }

    pub(crate) fn token_spans_into(
        &self,
        text: &str,
        out: &mut Vec<std::ops::Range<usize>>,
    ) -> Result<bool, Error> {
        out.clear();
        self.append_token_spans_into(text, 0, out)
    }

    pub(crate) fn append_token_spans_into(
        &self,
        text: &str,
        base: usize,
        out: &mut Vec<std::ops::Range<usize>>,
    ) -> Result<bool, Error> {
        SpanCache::with_for_len(text.len(), |cache| {
            self.append_token_spans_cached(text, base, cache, out)
        })
    }

    /// Append exact contiguous UTF-8 source byte spans for `text` at `base`, reusing a caller-owned
    /// `SpanCache` across pre-splits (used by Gemini 4 so camelCase segments share one cache).
    pub(super) fn append_token_spans_cached<'a>(
        &self,
        text: &'a str,
        base: usize,
        mut cache: Option<&mut SpanCache<'a>>,
        out: &mut Vec<std::ops::Range<usize>>,
    ) -> Result<bool, Error> {
        let Some(table) = &self.bpe_table else {
            return Ok(false);
        };
        if !self.identity_spaces || !self.user_pieces_streamable || !table.contains_normal(SP_BYTES)
        {
            return Ok(false);
        }
        if text.is_empty() {
            return Ok(true);
        }
        if text.len() >= NONE as usize {
            return Err(Error::Invalid(
                "input exceeds SentencePiece 4 GiB limit".into(),
            ));
        }
        let raw_bytes = text.as_bytes();
        let mut was_unknown = false;
        let mut err: Option<Error> = None;
        if let Some(matcher) = &self.user_non_space {
            matcher.for_each_part(text, |is_added, s, e| {
                if !is_added {
                    if let Err(er) = self.push_streaming_raw_spans(
                        table,
                        &text[s..e],
                        base + s,
                        &mut was_unknown,
                        cache.as_deref_mut(),
                        out,
                    ) {
                        err = Some(er);
                        return false;
                    }
                } else {
                    let piece = &raw_bytes[s..e];
                    let unknown = !(self.user_pieces_known || table.contains(piece));
                    push_spm_piece_spans(
                        unknown,
                        self.byte_fallback,
                        piece.len(),
                        base + s,
                        base + e,
                        &mut was_unknown,
                        out,
                    );
                }
                true
            });
        } else if let Err(er) =
            self.push_streaming_raw_spans(table, text, base, &mut was_unknown, cache, out)
        {
            err = Some(er);
        }
        if let Some(er) = err {
            return Err(er);
        }
        Ok(true)
    }

    fn push_streaming_raw_spans<'a>(
        &self,
        table: &PieceTable,
        span: &'a str,
        base: usize,
        was_unknown: &mut bool,
        mut cache: Option<&mut SpanCache<'a>>,
        out: &mut Vec<std::ops::Range<usize>>,
    ) -> Result<(), Error> {
        let mut err: Option<Error> = None;
        visit_special_runs(
            span,
            self.user_sp_runs,
            self.user_nl_runs,
            |is_run, rs, re| {
                if is_run {
                    *was_unknown = false;
                    out.push(base + rs..base + re);
                } else {
                    let sub = &span[rs..re];
                    let sub_base = base + rs;
                    for_each_streaming_raw_chunk(table, sub, |s, e| {
                        let chunk = &sub[s..e];
                        let res = if self.byte_fallback
                            && chunk.len() >= 3
                            && let Some(c) = cache.as_deref_mut()
                        {
                            self.push_raw_chunk_spans_cached(
                                table,
                                chunk,
                                sub_base + s,
                                was_unknown,
                                c,
                                out,
                            )
                        } else {
                            self.push_raw_chunk_spans(table, chunk, sub_base + s, was_unknown, out)
                        };
                        if let Err(e) = res {
                            err = Some(e);
                            return false;
                        }
                        true
                    });
                }
                err.is_none()
            },
        );
        if let Some(e) = err {
            return Err(e);
        }
        Ok(())
    }

    #[inline(always)]
    fn push_raw_chunk_spans_cached<'a>(
        &self,
        table: &PieceTable,
        raw: &'a str,
        base: usize,
        was_unknown: &mut bool,
        cache: &mut SpanCache<'a>,
        out: &mut Vec<std::ops::Range<usize>>,
    ) -> Result<(), Error> {
        let bytes = raw.as_bytes();
        let n = bytes.len();
        if n <= VERIFIED_SINGLE_MAX_BYTES
            && let Some(vs) = &table.verified_raw_single
        {
            if vs.contains(bytes) {
                *was_unknown = false;
                out.push(base..base + n);
                return Ok(());
            }
            if n == 3 {
                let b0 = bytes[0];
                let b1 = bytes[1];
                let b2 = bytes[2];
                if (b0 | b1 | b2) < 128
                    && table.ascii_sp_known[b0 as usize]
                    && table.ascii_sp_known[b1 as usize]
                    && table.ascii_sp_known[b2 as usize]
                {
                    let s0 = table.ascii_sp_pair_scores[((b0 as usize) << 7) | (b1 as usize)];
                    let s1 = table.ascii_sp_pair_scores[((b1 as usize) << 7) | (b2 as usize)];
                    *was_unknown = false;
                    if s0 != NO_MERGE_KEY && s0 >= s1 {
                        out.push(base..base + 2);
                        out.push(base + 2..base + 3);
                    } else if s1 != NO_MERGE_KEY {
                        out.push(base..base + 1);
                        out.push(base + 1..base + 3);
                    } else {
                        out.push(base..base + 1);
                        out.push(base + 1..base + 2);
                        out.push(base + 2..base + 3);
                    }
                    return Ok(());
                }
            }
        }
        cache.try_emit(base, bytes, out, |b, _, o| {
            self.push_raw_chunk_spans_body(table, raw, b, was_unknown, o)
        })
    }

    fn push_raw_chunk_spans(
        &self,
        table: &PieceTable,
        raw: &str,
        base: usize,
        was_unknown: &mut bool,
        out: &mut Vec<std::ops::Range<usize>>,
    ) -> Result<(), Error> {
        let bytes = raw.as_bytes();
        let n = bytes.len();
        if n == 0 {
            return Ok(());
        }
        if n == 1 {
            let b0 = bytes[0];
            if b0 < 128 && table.ascii_sp_known[b0 as usize] {
                *was_unknown = false;
                out.push(base..base + 1);
                return Ok(());
            }
        } else if n == 2 {
            let b0 = bytes[0];
            let b1 = bytes[1];
            if (b0 | b1) < 128
                && table.ascii_sp_known[b0 as usize]
                && table.ascii_sp_known[b1 as usize]
            {
                *was_unknown = false;
                if table.ascii_sp_pair_scores[((b0 as usize) << 7) | (b1 as usize)] != NO_MERGE_KEY
                {
                    out.push(base..base + 2);
                } else {
                    out.push(base..base + 1);
                    out.push(base + 1..base + 2);
                }
                return Ok(());
            }
        } else if n <= VERIFIED_SINGLE_MAX_BYTES
            && let Some(vs) = &table.verified_raw_single
        {
            if vs.contains(bytes) {
                *was_unknown = false;
                out.push(base..base + n);
                return Ok(());
            }
            if n == 3 {
                let b0 = bytes[0];
                let b1 = bytes[1];
                let b2 = bytes[2];
                if (b0 | b1 | b2) < 128
                    && table.ascii_sp_known[b0 as usize]
                    && table.ascii_sp_known[b1 as usize]
                    && table.ascii_sp_known[b2 as usize]
                {
                    let s0 = table.ascii_sp_pair_scores[((b0 as usize) << 7) | (b1 as usize)];
                    let s1 = table.ascii_sp_pair_scores[((b1 as usize) << 7) | (b2 as usize)];
                    *was_unknown = false;
                    if s0 != NO_MERGE_KEY && s0 >= s1 {
                        out.push(base..base + 2);
                        out.push(base + 2..base + 3);
                    } else if s1 != NO_MERGE_KEY {
                        out.push(base..base + 1);
                        out.push(base + 1..base + 3);
                    } else {
                        out.push(base..base + 1);
                        out.push(base + 1..base + 2);
                        out.push(base + 2..base + 3);
                    }
                    return Ok(());
                }
            }
        }
        self.push_raw_chunk_spans_body(table, raw, base, was_unknown, out)
    }

    fn push_raw_chunk_spans_body(
        &self,
        table: &PieceTable,
        raw: &str,
        base: usize,
        was_unknown: &mut bool,
        out: &mut Vec<std::ops::Range<usize>>,
    ) -> Result<(), Error> {
        let bytes = raw.as_bytes();
        let n = bytes.len();
        if n <= SMALL_CHUNK_MAX_CHARS
            && bytes.is_ascii()
            && bytes.iter().all(|&b| table.ascii_sp_known[b as usize])
        {
            *was_unknown = false;
            if n <= COMPACT_CHUNK_MAX_CHARS {
                push_ascii_raw_known_spans_n::<{ COMPACT_CHUNK_MAX_CHARS + 1 }>(
                    table, bytes, base, out,
                );
            } else {
                push_ascii_raw_known_spans_n::<{ SMALL_CHUNK_MAX_CHARS + 1 }>(
                    table, bytes, base, out,
                );
            }
            return Ok(());
        }

        // Build normalized bytes + parallel raw byte boundaries for each character,
        // avoiding heap allocation when no spaces exist or only a single leading space fits on stack.
        let mut stack_buf = [0u8; 128];
        let heap_escaped: Cow<'_, str>;
        let norm_bytes: &[u8] = if bytes[0] == b' ' {
            let rest = &bytes[1..];
            if !rest.contains(&b' ') && 3 + rest.len() <= stack_buf.len() {
                let total_len = 3 + rest.len();
                stack_buf[0..3].copy_from_slice(SP_BYTES);
                stack_buf[3..total_len].copy_from_slice(rest);
                &stack_buf[..total_len]
            } else {
                heap_escaped = escape_spaces(raw, '▁');
                heap_escaped.as_bytes()
            }
        } else if bytes.contains(&b' ') {
            heap_escaped = escape_spaces(raw, '▁');
            heap_escaped.as_bytes()
        } else {
            bytes
        };
        let mut norm_starts = [0u32; SMALL_CHUNK_MAX_CHARS + 1];
        let mut raw_starts = [0usize; SMALL_CHUNK_MAX_CHARS + 1];
        let mut len = 0usize;
        let mut norm_pos = 0usize;
        let mut all_ascii_known = n <= SMALL_CHUNK_MAX_CHARS;
        if all_ascii_known {
            for (i, &b) in bytes.iter().enumerate() {
                if b >= 128 {
                    all_ascii_known = false;
                    break;
                }
                norm_starts[i] = norm_pos as u32;
                raw_starts[i] = base + i;
                norm_pos += if b == b' ' { 3 } else { 1 };
                if !table.ascii_sp_known[b as usize] {
                    all_ascii_known = false;
                }
            }
            if all_ascii_known {
                len = n;
            } else {
                norm_pos = 0;
            }
        }
        if !all_ascii_known {
            for (raw_off, ch) in raw.char_indices() {
                if len == SMALL_CHUNK_MAX_CHARS {
                    return self.push_large_chunk_spans(
                        table,
                        raw,
                        norm_bytes,
                        base,
                        was_unknown,
                        out,
                    );
                }
                norm_starts[len] = norm_pos as u32;
                raw_starts[len] = base + raw_off;
                norm_pos += if ch == ' ' { 3 } else { ch.len_utf8() };
                len += 1;
            }
        }
        if len == 0 {
            return Ok(());
        }
        norm_starts[len] = norm_bytes.len() as u32;
        raw_starts[len] = base + raw.len();

        if len == 1 {
            let unknown = !table.contains_normal(norm_bytes);
            push_spm_piece_spans(
                unknown,
                self.byte_fallback,
                norm_bytes.len(),
                raw_starts[0],
                raw_starts[1],
                was_unknown,
                out,
            );
            return Ok(());
        }

        let mut merged = [false; SMALL_CHUNK_MAX_CHARS];
        let mut scores = [NO_MERGE_KEY; SMALL_CHUNK_MAX_CHARS];
        if all_ascii_known {
            for i in 0..len - 1 {
                scores[i] = table.ascii_sp_pair_scores
                    [((bytes[i] as usize) << 7) | (bytes[i + 1] as usize)];
            }
        } else {
            for i in 0..len - 1 {
                let s = norm_starts[i] as usize;
                let e = norm_starts[i + 2] as usize;
                scores[i] = table
                    .normal_score_key(&norm_bytes[s..e])
                    .unwrap_or(NO_MERGE_KEY);
            }
        }
        while len > 1 {
            let mut best_score = NO_MERGE_KEY;
            let mut best_idx = 0usize;
            for (i, &sc) in scores[..len - 1].iter().enumerate() {
                if sc > best_score {
                    best_score = sc;
                    best_idx = i;
                }
            }
            if best_score == NO_MERGE_KEY {
                break;
            }
            norm_starts.copy_within(best_idx + 2..=len, best_idx + 1);
            raw_starts.copy_within(best_idx + 2..=len, best_idx + 1);
            merged[best_idx] = true;
            merged.copy_within(best_idx + 2..len, best_idx + 1);
            if best_idx + 2 < len - 1 {
                scores.copy_within(best_idx + 2..len - 1, best_idx + 1);
            }
            len -= 1;
            if best_idx > 0 {
                let s = norm_starts[best_idx - 1] as usize;
                let e = norm_starts[best_idx + 1] as usize;
                scores[best_idx - 1] = table
                    .normal_score_key(&norm_bytes[s..e])
                    .unwrap_or(NO_MERGE_KEY);
            }
            if best_idx + 1 < len {
                let s = norm_starts[best_idx] as usize;
                let e = norm_starts[best_idx + 2] as usize;
                scores[best_idx] = table
                    .normal_score_key(&norm_bytes[s..e])
                    .unwrap_or(NO_MERGE_KEY);
            }
        }
        for i in 0..len {
            let piece = &norm_bytes[norm_starts[i] as usize..norm_starts[i + 1] as usize];
            let unknown = if merged[i] {
                false
            } else {
                !table.contains_normal(piece)
            };
            push_spm_piece_spans(
                unknown,
                self.byte_fallback,
                piece.len(),
                raw_starts[i],
                raw_starts[i + 1],
                was_unknown,
                out,
            );
        }
        Ok(())
    }

    fn push_large_chunk_spans(
        &self,
        table: &PieceTable,
        raw: &str,
        norm_bytes: &[u8],
        base: usize,
        was_unknown: &mut bool,
        out: &mut Vec<std::ops::Range<usize>>,
    ) -> Result<(), Error> {
        if norm_bytes.len() >= NONE as usize {
            return Err(Error::Invalid(
                "normalized chunk exceeds SentencePiece 4 GiB limit".into(),
            ));
        }
        struct SpanSym {
            start: u32,
            end: u32,
            raw_start: usize,
            raw_end: usize,
            prev: u32,
            next: u32,
            flags: u8,
        }
        let mut symbols = Vec::with_capacity(raw.len());
        let mut norm_pos = 0u32;
        for (raw_off, ch) in raw.char_indices() {
            let idx = symbols.len() as u32;
            let nlen = if ch == ' ' { 3 } else { ch.len_utf8() as u32 };
            symbols.push(SpanSym {
                start: norm_pos,
                end: norm_pos + nlen,
                raw_start: base + raw_off,
                raw_end: base + raw_off + ch.len_utf8(),
                prev: idx.wrapping_sub(1),
                next: idx + 1,
                flags: 0,
            });
            norm_pos += nlen;
        }
        let Some(last) = symbols.last_mut() else {
            return Ok(());
        };
        last.next = NONE;

        let mut queue = BinaryHeap::with_capacity(symbols.len());
        let offer = |queue: &mut BinaryHeap<Candidate>, s: &[SpanSym], left: u32| {
            let l = &s[left as usize];
            let right = l.next;
            if right == NONE {
                return;
            }
            let r = &s[right as usize];
            if let Some(score_key) =
                table.normal_score_key(&norm_bytes[l.start as usize..r.end as usize])
            {
                queue.push(Candidate {
                    score_key,
                    left: Reverse(left),
                    right,
                    end: r.end,
                });
            }
        };
        for i in 0..symbols.len().saturating_sub(1) {
            offer(&mut queue, &symbols, i as u32);
        }
        while let Some(Candidate {
            left: Reverse(left),
            right,
            end,
            ..
        }) = queue.pop()
        {
            if symbols[left as usize].next != right || symbols[right as usize].end != end {
                continue;
            }
            let next = symbols[right as usize].next;
            symbols[left as usize].next = next;
            symbols[left as usize].end = end;
            symbols[left as usize].raw_end = symbols[right as usize].raw_end;
            symbols[left as usize].flags |= FLAG_KNOWN;
            symbols[right as usize].next = NONE;
            if next != NONE {
                symbols[next as usize].prev = left;
            }
            let prev = symbols[left as usize].prev;
            if prev != NONE {
                offer(&mut queue, &symbols, prev);
            }
            offer(&mut queue, &symbols, left);
        }
        let mut idx = 0u32;
        while idx != NONE {
            let s = &symbols[idx as usize];
            let piece = &norm_bytes[s.start as usize..s.end as usize];
            let unknown = if s.flags & FLAG_KNOWN != 0 {
                false
            } else {
                !table.contains_normal(piece)
            };
            push_spm_piece_spans(
                unknown,
                self.byte_fallback,
                piece.len(),
                s.raw_start,
                s.raw_end,
                was_unknown,
                out,
            );
            idx = s.next;
        }
        Ok(())
    }

    #[inline]
    pub(crate) fn can_stream_fast(&self) -> bool {
        self.bpe_table.is_some() && self.identity_spaces && self.user_pieces_streamable
    }

    #[inline]
    pub(super) fn has_user_non_space_in(&self, text: &str) -> bool {
        self.user_non_space
            .as_ref()
            .is_some_and(|m| m.has_any_match(text))
    }

    /// Count a raw streaming segment reusing a caller-owned `MergeCache` across pre-splits
    /// (used by Gemini 4 so camelCase splits within a chunk share one cache).
    /// When `skip_user_non_space` is true, the caller has already proven no space-free
    /// user-defined pieces match in `text` (or is counting in `ordinary_only` mode).
    pub(super) fn count_streaming_segment_cached<'a>(
        &self,
        text: &'a str,
        ordinary_only: bool,
        skip_user_non_space: bool,
        mut cache: Option<&mut MergeCache<'a, (u64, bool)>>,
    ) -> Result<u64, Error> {
        let Some(table) = &self.bpe_table else {
            return if ordinary_only {
                self.count_ordinary(text)
            } else {
                self.count_serial(text)
            };
        };
        if !self.identity_spaces || !self.user_pieces_streamable {
            return if ordinary_only {
                self.count_ordinary(text)
            } else {
                self.count_serial(text)
            };
        }
        if text.is_empty() {
            return Ok(0);
        }
        if text.len() >= NONE as usize {
            return Err(Error::Invalid(
                "input exceeds SentencePiece 4 GiB limit".into(),
            ));
        }
        let mut was_unknown = false;
        if ordinary_only {
            return self.count_streaming_raw_span_with_cache(
                table,
                text,
                &mut was_unknown,
                false,
                cache,
            );
        }
        if !skip_user_non_space && let Some(matcher) = &self.user_non_space {
            let raw_bytes = text.as_bytes();
            let mut total = 0u64;
            let mut err: Option<Error> = None;
            matcher.for_each_part(text, |is_added, s, e| {
                if !is_added {
                    match self.count_streaming_raw_span_with_cache(
                        table,
                        &text[s..e],
                        &mut was_unknown,
                        true,
                        cache.as_deref_mut(),
                    ) {
                        Ok(c) => total += c,
                        Err(er) => {
                            err = Some(er);
                            return false;
                        }
                    }
                } else {
                    let piece = &raw_bytes[s..e];
                    let unknown = !(self.user_pieces_known || table.contains(piece));
                    total += if !unknown {
                        1
                    } else if self.byte_fallback {
                        piece.len() as u64
                    } else {
                        u64::from(!was_unknown)
                    };
                    was_unknown = unknown;
                }
                true
            });
            if let Some(er) = err {
                return Err(er);
            }
            return Ok(total);
        }
        self.count_streaming_raw_span_with_cache(table, text, &mut was_unknown, true, cache)
    }

    fn count_precompiled_bpe(
        &self,
        table: &PieceTable,
        cm: &PrecompiledCharsmap,
        add_dummy_prefix: bool,
        text: &str,
        allow_parallel: bool,
    ) -> Result<u64, Error> {
        if text.is_empty() {
            return Ok(0);
        }
        let count_chunk = |chunk: &str, dummy_prefix: bool| -> Result<u64, Error> {
            let norm_raw = cm.normalize_spm_raw(chunk);
            if norm_raw.len() >= NONE as usize {
                return Err(Error::Invalid(
                    "input exceeds SentencePiece 4 GiB limit".into(),
                ));
            }
            if norm_raw.is_empty() {
                return if dummy_prefix {
                    self.count_streaming_top_serial_ex(table, "", true)
                } else {
                    Ok(0)
                };
            }
            self.count_streaming_top_serial_ex(table, &norm_raw, dummy_prefix)
        };
        #[cfg(feature = "parallel")]
        if allow_parallel
            && cm.can_spm_space_seam()
            && let Some(_permit) = crate::backends::split_permit(text.len())
        {
            let splits = crate::backends::find_parallel_splits(
                text,
                crate::backends::PARALLEL_MIN_CHUNK_BYTES,
                |bytes, start, limit| {
                    let lim = limit.min(bytes.len());
                    let mut scan = start.max(1);
                    while scan < lim {
                        let Some(rel) = memchr::memchr(b' ', &bytes[scan..lim]) else {
                            break;
                        };
                        let pos = scan + rel;
                        let prev = bytes[pos - 1];
                        if cm.is_spm_space_seam_prev(prev)
                            && !table.sp_cross_prev[prev as usize]
                            && (self.byte_fallback || table.ascii_known[prev as usize])
                        {
                            return Some(pos);
                        }
                        scan = pos + 1;
                    }
                    None
                },
            );
            if splits.len() >= 3 {
                use rayon::prelude::*;
                return (0..splits.len() - 1)
                    .into_par_iter()
                    .try_fold(
                        || 0u64,
                        |acc, i| {
                            Ok(acc
                                + count_chunk(
                                    &text[splits[i]..splits[i + 1]],
                                    add_dummy_prefix && i == 0,
                                )?)
                        },
                    )
                    .try_reduce(|| 0u64, |a, b| Ok(a + b));
            }
        }
        let _ = allow_parallel;
        count_chunk(text, add_dummy_prefix)
    }

    fn count_streaming_top_serial_ex(
        &self,
        table: &PieceTable,
        text: &str,
        dummy_prefix: bool,
    ) -> Result<u64, Error> {
        let mut was_unknown = false;
        if dummy_prefix {
            // `identity_dummy_prefix` has no user pieces: prepend one `' '` (escaped as `'▁'`)
            // onto the first independent streaming chunk, then stream the rest zero-copy.
            let mut first_end = text.len();
            for_each_streaming_raw_chunk(table, text, |_, e| {
                first_end = e;
                false
            });
            let head_tokens = if first_end < 64 {
                let mut buf = [0u8; 64];
                buf[0] = b' ';
                buf[1..1 + first_end].copy_from_slice(&text.as_bytes()[..first_end]);
                let prefixed = std::str::from_utf8(&buf[..1 + first_end])
                    .expect("valid UTF-8 with leading ASCII space");
                self.count_streaming_raw_span_with_cache(
                    table,
                    prefixed,
                    &mut was_unknown,
                    false,
                    None,
                )?
            } else {
                let mut prefixed = String::with_capacity(1 + first_end);
                prefixed.push(' ');
                prefixed.push_str(&text[..first_end]);
                self.count_streaming_raw_span_with_cache(
                    table,
                    &prefixed,
                    &mut was_unknown,
                    false,
                    None,
                )?
            };
            if first_end >= text.len() {
                return Ok(head_tokens);
            }
            let tail_tokens = self.count_streaming_raw_span_serial(
                table,
                &text[first_end..],
                &mut was_unknown,
                false,
            )?;
            return Ok(head_tokens + tail_tokens);
        }
        if let Some(matcher) = &self.user_non_space {
            let raw_bytes = text.as_bytes();
            let mut total = 0u64;
            let mut err: Option<Error> = None;
            MergeCache::with_for_len(text.len(), |mut cache| {
                matcher.for_each_part(text, |is_added, s, e| {
                    if !is_added {
                        match self.count_streaming_raw_span_with_cache(
                            table,
                            &text[s..e],
                            &mut was_unknown,
                            true,
                            cache.as_deref_mut(),
                        ) {
                            Ok(c) => total += c,
                            Err(er) => {
                                err = Some(er);
                                return false;
                            }
                        }
                    } else {
                        let piece = &raw_bytes[s..e];
                        let unknown = !(self.user_pieces_known || table.contains(piece));
                        total += if !unknown {
                            1
                        } else if self.byte_fallback {
                            piece.len() as u64
                        } else {
                            u64::from(!was_unknown)
                        };
                        was_unknown = unknown;
                    }
                    true
                });
            });
            if let Some(er) = err {
                return Err(er);
            }
            return Ok(total);
        }
        self.count_streaming_raw_span_serial(table, text, &mut was_unknown, true)
    }

    fn count_streaming_raw_span_serial(
        &self,
        table: &PieceTable,
        span: &str,
        was_unknown: &mut bool,
        user_runs: bool,
    ) -> Result<u64, Error> {
        MergeCache::with_for_len(span.len(), |cache| {
            self.count_streaming_raw_span_with_cache(table, span, was_unknown, user_runs, cache)
        })
    }

    /// Single-pass fused counter for Gemini 4 (`camelCase` + `\r\n` + literal `'▁'` +
    /// `user_sp_runs`/`user_nl_runs` + `ascii_cross` chunking) collapsing 3 byte-by-byte passes
    /// into 1 with 64-byte verified-ASCII SIMD blocks.
    pub(super) fn count_gemini4_fused_cached<'a>(
        &self,
        text: &'a str,
        ordinary_only: bool,
        skip_user_non_space: bool,
        mut cache: Option<&mut MergeCache<'a, (u64, bool)>>,
    ) -> Option<Result<u64, Error>> {
        if !skip_user_non_space || !self.can_stream_fast() {
            return None;
        }
        let table = self.bpe_table.as_ref()?;
        let sp_mask = if ordinary_only { 0 } else { self.user_sp_runs };
        let nl_mask = if ordinary_only { 0 } else { self.user_nl_runs };
        // Build Gemini-4-specific 2 KiB crossing table on stack: identical to `table.ascii_cross`
        // with all `(a..=z, A..=Z)` camelCase bits cleared so ASCII camelCase splits inline.
        let mut g4_cross = table.ascii_cross;
        let upper_mask: u64 = ((1u64 << 26) - 1) << (b'A' & 63);
        for lower in b'a'..=b'z' {
            g4_cross[((lower as usize) << 1) | 1] &= !upper_mask;
        }
        #[inline(always)]
        fn g4_crosses(cross: &[u64; 256], prev: u8, cur: u8) -> bool {
            ((cross[((prev as usize) << 1) | ((cur as usize) >> 6)] >> (cur & 63)) & 1) != 0
        }

        let bytes = text.as_bytes();
        let n = bytes.len();
        if n == 0 {
            return Some(Ok(0));
        }
        let level = crate::backends::simd_scan::SimdLevel::detect_if(n >= 128);
        let mut simd_resume = if level.is_active() { 1 } else { usize::MAX };
        let nl_min = if (nl_mask & 2) != 0 { 1usize } else { 2usize };

        let mut total = 0u64;
        let mut was_unknown = false;
        let mut chunk_start = 0usize;
        let mut i = 0usize;
        let mut prev_uni_lower = false;

        let flush_chunk = |s: usize,
                           e: usize,
                           total: &mut u64,
                           was_unknown: &mut bool,
                           cache: &mut Option<&mut MergeCache<'a, (u64, bool)>>|
         -> Result<(), Error> {
            if s >= e {
                return Ok(());
            }
            let raw = &text[s..e];
            let rb = raw.as_bytes();
            let rlen = rb.len();
            if rlen == 1 {
                let b0 = rb[0];
                if b0 < 128 && table.ascii_sp_known[b0 as usize] {
                    *was_unknown = false;
                    *total += 1;
                    return Ok(());
                }
            } else if rlen == 2 {
                let b0 = rb[0];
                let b1 = rb[1];
                if (b0 | b1) < 128
                    && table.ascii_sp_known[b0 as usize]
                    && table.ascii_sp_known[b1 as usize]
                {
                    *was_unknown = false;
                    *total += if table.ascii_sp_pair_scores[((b0 as usize) << 7) | (b1 as usize)]
                        != NO_MERGE_KEY
                    {
                        1
                    } else {
                        2
                    };
                    return Ok(());
                }
            } else if rlen <= VERIFIED_SINGLE_MAX_BYTES
                && let Some(vs) = &table.verified_raw_single
            {
                if vs.contains(rb) {
                    *was_unknown = false;
                    *total += 1;
                    return Ok(());
                }
                if rlen == 3 {
                    let b0 = rb[0];
                    let b1 = rb[1];
                    let b2 = rb[2];
                    if (b0 | b1 | b2) < 128
                        && table.ascii_sp_known[b0 as usize]
                        && table.ascii_sp_known[b1 as usize]
                        && table.ascii_sp_known[b2 as usize]
                    {
                        let s0 = table.ascii_sp_pair_scores[((b0 as usize) << 7) | (b1 as usize)];
                        let s1 = table.ascii_sp_pair_scores[((b1 as usize) << 7) | (b2 as usize)];
                        *was_unknown = false;
                        *total += if s0 != NO_MERGE_KEY || s1 != NO_MERGE_KEY {
                            2
                        } else {
                            3
                        };
                        return Ok(());
                    }
                }
            }
            let c = if !*was_unknown && let Some(c) = cache.as_deref_mut() {
                let (cnt, unk) = c.try_count(rb, || {
                    let mut u = false;
                    self.count_raw_chunk_after_verified(table, raw, &mut u)
                        .map(|v| (v, u))
                })?;
                *was_unknown = unk;
                cnt
            } else {
                self.count_raw_chunk_after_verified(table, raw, was_unknown)?
            };
            *total += c;
            Ok(())
        };

        while i < n {
            // 64-byte SIMD verified-ASCII fast block: process all safe ASCII bytes up to the
            // first space-run/newline-run (or full 64 bytes when none), never re-probing SIMD
            // across rejected bytes.
            if i >= simd_resume
                && i > chunk_start
                && i + 64 <= n
                && (bytes[i - 1] | bytes[i]) < 128
                && let Some(chunk) = bytes
                    .get(i..i + 64)
                    .and_then(|s| <&[u8; 64]>::try_from(s).ok())
            {
                if let Some((sp_m, nl_m, has_cr, ascii_len)) =
                    crate::backends::simd_scan::classify_metaspace_ascii_64(level, chunk)
                {
                    if has_cr {
                        simd_resume = i + 64;
                    } else {
                        let mut stop_mask = 0u64;
                        if sp_mask != 0 {
                            stop_mask |= (sp_m & (sp_m >> 1))
                                | u64::from(bytes[i - 1] == b' ' && (sp_m & 1) != 0);
                            if (sp_m >> 63) != 0 {
                                stop_mask |= 1u64 << 63;
                            }
                        }
                        if nl_mask != 0 {
                            if nl_min == 1 {
                                stop_mask |= nl_m;
                            } else {
                                stop_mask |= (nl_m & (nl_m >> 1))
                                    | u64::from(bytes[i - 1] == b'\n' && (nl_m & 1) != 0);
                                if (nl_m >> 63) != 0 {
                                    stop_mask |= 1u64 << 63;
                                }
                            }
                        }
                        let stop_pos = if stop_mask == 0 {
                            64
                        } else {
                            stop_mask.trailing_zeros() as usize
                        };
                        let limit = (ascii_len as usize).min(stop_pos);
                        if limit > 0 {
                            let mut prev = bytes[i - 1];
                            let base = i;
                            for (off, &b) in chunk[..limit].iter().enumerate() {
                                if !g4_crosses(&g4_cross, prev, b) {
                                    let cut = base + off;
                                    if let Err(e) = flush_chunk(
                                        chunk_start,
                                        cut,
                                        &mut total,
                                        &mut was_unknown,
                                        &mut cache,
                                    ) {
                                        return Some(Err(e));
                                    }
                                    chunk_start = cut;
                                }
                                prev = b;
                            }
                            i = base + limit;
                            prev_uni_lower = false;
                            if limit == 64 {
                                continue;
                            }
                        }
                        if limit == stop_pos {
                            simd_resume = i + 1;
                        }
                    }
                } else {
                    simd_resume = i + 8;
                }
            }

            let b = bytes[i];
            if b < 0x80 {
                // 1. `\r\n` run: isolate and charge `ceil(pairs / 31)` tokens.
                if b == b'\r' && i + 1 < n && bytes[i + 1] == b'\n' {
                    if let Err(e) =
                        flush_chunk(chunk_start, i, &mut total, &mut was_unknown, &mut cache)
                    {
                        return Some(Err(e));
                    }
                    let mut end = i + 2;
                    while end + 1 < n && bytes[end] == b'\r' && bytes[end + 1] == b'\n' {
                        end += 2;
                    }
                    total += ((end - i) / 2).div_ceil(31) as u64;
                    was_unknown = false;
                    i = end;
                    chunk_start = end;
                    prev_uni_lower = false;
                    continue;
                }
                // 2. Registered user space-run (`>= 2` consecutive `' '`).
                if sp_mask != 0 && b == b' ' && i + 1 < n && bytes[i + 1] == b' ' {
                    let run_start = i;
                    let mut cur = i + 2;
                    while cur < n && bytes[cur] == b' ' {
                        cur += 1;
                    }
                    let max_check = (cur - run_start).min(63);
                    let avail = sp_mask & ((u64::MAX >> (63 - max_check)) & !3u64);
                    if avail != 0 {
                        if let Err(e) = flush_chunk(
                            chunk_start,
                            run_start,
                            &mut total,
                            &mut was_unknown,
                            &mut cache,
                        ) {
                            return Some(Err(e));
                        }
                        let mut pos = run_start;
                        while cur - pos >= 2 {
                            let rem = (cur - pos).min(63);
                            let m = sp_mask & ((u64::MAX >> (63 - rem)) & !3u64);
                            if m == 0 {
                                break;
                            }
                            let take = 63 - m.leading_zeros() as usize;
                            total += 1;
                            was_unknown = false;
                            pos += take;
                        }
                        chunk_start = pos;
                        i = cur;
                        prev_uni_lower = false;
                        continue;
                    }
                }
                // 3. Registered user newline-run (`nl_min..=63` consecutive `'\n'`).
                if nl_mask != 0
                    && b == b'\n'
                    && (nl_min == 1 || (i + 1 < n && bytes[i + 1] == b'\n'))
                {
                    let run_start = i;
                    let mut cur = i + 1;
                    while cur < n && bytes[cur] == b'\n' {
                        cur += 1;
                    }
                    let max_check = (cur - run_start).min(63);
                    let avail = nl_mask & ((u64::MAX >> (63 - max_check)) & !1u64);
                    if avail != 0 {
                        if let Err(e) = flush_chunk(
                            chunk_start,
                            run_start,
                            &mut total,
                            &mut was_unknown,
                            &mut cache,
                        ) {
                            return Some(Err(e));
                        }
                        let mut pos = run_start;
                        while cur > pos {
                            let rem = (cur - pos).min(63);
                            let m = nl_mask & ((u64::MAX >> (63 - rem)) & !1u64);
                            if m == 0 {
                                break;
                            }
                            let take = 63 - m.leading_zeros() as usize;
                            total += 1;
                            was_unknown = false;
                            pos += take;
                        }
                        chunk_start = pos;
                        i = cur;
                        prev_uni_lower = false;
                        continue;
                    }
                }
                // 4. Normal ASCII boundary check against `prev` when inside an open chunk.
                if i > chunk_start {
                    let prev = bytes[i - 1];
                    let cut = if prev < 128 {
                        !g4_crosses(&g4_cross, prev, b)
                    } else {
                        (prev_uni_lower && b.is_ascii_uppercase())
                            || (b == b' ' && !table.sp_cross_prev[prev as usize])
                            || (table.nl_isolated && b == b'\n')
                    };
                    if cut {
                        if let Err(e) =
                            flush_chunk(chunk_start, i, &mut total, &mut was_unknown, &mut cache)
                        {
                            return Some(Err(e));
                        }
                        chunk_start = i;
                    }
                }
                prev_uni_lower = false;
                i += 1;
            } else {
                let ch = text[i..].chars().next().unwrap();
                let clen = ch.len_utf8();
                if ch == '▁' {
                    if let Err(e) =
                        flush_chunk(chunk_start, i, &mut total, &mut was_unknown, &mut cache)
                    {
                        return Some(Err(e));
                    }
                    total += 3;
                    was_unknown = false;
                    i += clen;
                    chunk_start = i;
                    prev_uni_lower = false;
                    continue;
                }
                let cat = unicode_general_category::get_general_category(ch);
                if i > chunk_start {
                    let prev = bytes[i - 1];
                    let prev_lower = prev_uni_lower || prev.is_ascii_lowercase();
                    let cut = (prev_lower
                        && cat == unicode_general_category::GeneralCategory::UppercaseLetter)
                        || (table.nl_isolated && prev == b'\n');
                    if cut {
                        if let Err(e) =
                            flush_chunk(chunk_start, i, &mut total, &mut was_unknown, &mut cache)
                        {
                            return Some(Err(e));
                        }
                        chunk_start = i;
                    }
                }
                prev_uni_lower = cat == unicode_general_category::GeneralCategory::LowercaseLetter;
                i += clen;
            }
        }
        if let Err(e) = flush_chunk(chunk_start, n, &mut total, &mut was_unknown, &mut cache) {
            return Some(Err(e));
        }
        Some(Ok(total))
    }

    fn count_streaming_raw_span_with_cache<'a>(
        &self,
        table: &PieceTable,
        span: &'a str,
        was_unknown: &mut bool,
        user_runs: bool,
        mut cache: Option<&mut MergeCache<'a, (u64, bool)>>,
    ) -> Result<u64, Error> {
        {
            let mut total = 0u64;
            let mut err: Option<Error> = None;
            visit_special_runs(
                span,
                if user_runs { self.user_sp_runs } else { 0 },
                if user_runs { self.user_nl_runs } else { 0 },
                |is_run, rs, re| {
                    if is_run {
                        *was_unknown = false;
                        total += 1;
                        true
                    } else {
                        let sub = &span[rs..re];
                        let mut ok = true;
                        for_each_streaming_raw_chunk(table, sub, |s, e| {
                            let raw = &sub[s..e];
                            let rb = raw.as_bytes();
                            let rlen = rb.len();
                            if rlen == 1 {
                                let b0 = rb[0];
                                if b0 < 128 && table.ascii_sp_known[b0 as usize] {
                                    *was_unknown = false;
                                    total += 1;
                                    return true;
                                }
                            } else if rlen == 2 {
                                let b0 = rb[0];
                                let b1 = rb[1];
                                if (b0 | b1) < 128
                                    && table.ascii_sp_known[b0 as usize]
                                    && table.ascii_sp_known[b1 as usize]
                                {
                                    *was_unknown = false;
                                    total += if table.ascii_sp_pair_scores
                                        [((b0 as usize) << 7) | (b1 as usize)]
                                        != NO_MERGE_KEY
                                    {
                                        1
                                    } else {
                                        2
                                    };
                                    return true;
                                }
                            } else if rlen <= VERIFIED_SINGLE_MAX_BYTES
                                && let Some(vs) = &table.verified_raw_single
                            {
                                if vs.contains(rb) {
                                    *was_unknown = false;
                                    total += 1;
                                    return true;
                                }
                                if rlen == 3 {
                                    let b0 = rb[0];
                                    let b1 = rb[1];
                                    let b2 = rb[2];
                                    if (b0 | b1 | b2) < 128
                                        && table.ascii_sp_known[b0 as usize]
                                        && table.ascii_sp_known[b1 as usize]
                                        && table.ascii_sp_known[b2 as usize]
                                    {
                                        let s0 = table.ascii_sp_pair_scores
                                            [((b0 as usize) << 7) | (b1 as usize)];
                                        let s1 = table.ascii_sp_pair_scores
                                            [((b1 as usize) << 7) | (b2 as usize)];
                                        *was_unknown = false;
                                        total += if s0 != NO_MERGE_KEY || s1 != NO_MERGE_KEY {
                                            2
                                        } else {
                                            3
                                        };
                                        return true;
                                    }
                                }
                            }
                            // Unknown runs can fuse across a boundary. Only reuse
                            // counts starting outside one and restore the end state.
                            let result = if !*was_unknown && let Some(cache) = cache.as_deref_mut()
                            {
                                cache
                                    .try_count(rb, || {
                                        let mut unknown = false;
                                        self.count_raw_chunk_after_verified(
                                            table,
                                            raw,
                                            &mut unknown,
                                        )
                                        .map(|n| (n, unknown))
                                    })
                                    .map(|(n, unknown)| {
                                        *was_unknown = unknown;
                                        n
                                    })
                            } else {
                                self.count_raw_chunk_after_verified(table, raw, was_unknown)
                            };
                            match result {
                                Ok(c) => {
                                    total += c;
                                    true
                                }
                                Err(e) => {
                                    err = Some(e);
                                    ok = false;
                                    false
                                }
                            }
                        });
                        ok
                    }
                },
            );
            if let Some(e) = err {
                return Err(e);
            }
            Ok(total)
        }
    }

    #[inline(always)]
    fn count_raw_chunk(
        &self,
        table: &PieceTable,
        raw: &str,
        was_unknown: &mut bool,
    ) -> Result<u64, Error> {
        let bytes = raw.as_bytes();
        let n = bytes.len();
        if n == 0 {
            return Ok(0);
        }
        if n == 1 {
            let b = bytes[0];
            if b < 128 && table.ascii_sp_known[b as usize] {
                *was_unknown = false;
                return Ok(1);
            }
        } else if n == 2 {
            let b0 = bytes[0];
            let b1 = bytes[1];
            if (b0 | b1) < 128
                && table.ascii_sp_known[b0 as usize]
                && table.ascii_sp_known[b1 as usize]
            {
                *was_unknown = false;
                return Ok(
                    if table.ascii_sp_pair_scores[((b0 as usize) << 7) | (b1 as usize)]
                        != NO_MERGE_KEY
                    {
                        1
                    } else {
                        2
                    },
                );
            }
        }
        if n <= VERIFIED_SINGLE_MAX_BYTES
            && let Some(vs) = &table.verified_raw_single
        {
            if vs.contains(bytes) {
                *was_unknown = false;
                return Ok(1);
            }
            if n == 3 {
                let b0 = bytes[0];
                let b1 = bytes[1];
                let b2 = bytes[2];
                if (b0 | b1 | b2) < 128
                    && table.ascii_sp_known[b0 as usize]
                    && table.ascii_sp_known[b1 as usize]
                    && table.ascii_sp_known[b2 as usize]
                {
                    let s0 = table.ascii_sp_pair_scores[((b0 as usize) << 7) | (b1 as usize)];
                    let s1 = table.ascii_sp_pair_scores[((b1 as usize) << 7) | (b2 as usize)];
                    *was_unknown = false;
                    return Ok(if s0 != NO_MERGE_KEY || s1 != NO_MERGE_KEY {
                        2
                    } else {
                        3
                    });
                }
            }
        }
        self.count_raw_chunk_after_verified(table, raw, was_unknown)
    }

    #[inline(always)]
    fn count_raw_chunk_after_verified(
        &self,
        table: &PieceTable,
        raw: &str,
        was_unknown: &mut bool,
    ) -> Result<u64, Error> {
        let bytes = raw.as_bytes();
        let n = bytes.len();
        if n <= SMALL_CHUNK_MAX_CHARS
            && bytes.is_ascii()
            && bytes.iter().all(|&b| table.ascii_sp_known[b as usize])
        {
            *was_unknown = false;
            return Ok(if n <= COMPACT_CHUNK_MAX_CHARS {
                count_ascii_raw_known_n::<{ COMPACT_CHUNK_MAX_CHARS + 1 }>(table, bytes)
            } else if n <= MEDIUM_CHUNK_MAX_CHARS {
                count_ascii_raw_known_n::<{ MEDIUM_CHUNK_MAX_CHARS + 1 }>(table, bytes)
            } else {
                count_ascii_raw_known_n::<{ SMALL_CHUNK_MAX_CHARS + 1 }>(table, bytes)
            });
        }
        if bytes[0] == b' ' {
            let rest = &bytes[1..];
            if !rest.contains(&b' ') {
                let total_len = 3 + rest.len();
                if total_len <= 128 {
                    let mut buf = [0u8; 128];
                    buf[0..3].copy_from_slice(SP_BYTES);
                    buf[3..total_len].copy_from_slice(rest);
                    let s = std::str::from_utf8(&buf[..total_len]).expect("valid UTF-8");
                    return self.count_plain_chunk_uncached(table, s, was_unknown);
                }
            }
            let esc = escape_spaces(raw, '▁');
            return self.count_plain_chunk_uncached(table, &esc, was_unknown);
        }
        if bytes.contains(&b' ') {
            let esc = escape_spaces(raw, '▁');
            return self.count_plain_chunk_uncached(table, &esc, was_unknown);
        }
        self.count_plain_chunk_uncached(table, raw, was_unknown)
    }

    #[inline(always)]
    fn count_plain_chunk(
        &self,
        table: &PieceTable,
        chunk: &str,
        was_unknown: &mut bool,
    ) -> Result<u64, Error> {
        let bytes = chunk.as_bytes();
        if bytes.len() == 1 && bytes[0] < 128 && table.ascii_known[bytes[0] as usize] {
            *was_unknown = false;
            return Ok(1);
        }
        if bytes.len() <= VERIFIED_SINGLE_MAX_BYTES && table.is_verified_single(bytes) {
            *was_unknown = false;
            return Ok(1);
        }
        self.count_plain_chunk_uncached(table, chunk, was_unknown)
    }

    fn count_plain_chunk_uncached(
        &self,
        table: &PieceTable,
        chunk: &str,
        was_unknown: &mut bool,
    ) -> Result<u64, Error> {
        let bytes = chunk.as_bytes();
        let mut starts = [0u32; SMALL_CHUNK_MAX_CHARS + 1];
        let mut len = 0usize;
        for (i, &b) in bytes.iter().enumerate() {
            if (b & 0xC0) != 0x80 {
                if len == SMALL_CHUNK_MAX_CHARS {
                    return self.count_large_chunk(table, chunk, was_unknown);
                }
                starts[len] = i as u32;
                len += 1;
            }
        }
        if len == 0 {
            return Ok(0);
        }
        starts[len] = bytes.len() as u32;
        if len == 1 {
            let unknown = !table.contains_normal(bytes);
            let count = if !unknown {
                1
            } else if self.byte_fallback {
                bytes.len() as u64
            } else {
                u64::from(!*was_unknown)
            };
            *was_unknown = unknown;
            return Ok(count);
        }

        let mut merged = [false; SMALL_CHUNK_MAX_CHARS];
        let mut scores = [NO_MERGE_KEY; SMALL_CHUNK_MAX_CHARS];
        for i in 0..len - 1 {
            let s = starts[i] as usize;
            let e = starts[i + 2] as usize;
            scores[i] = table.normal_score_key(&bytes[s..e]).unwrap_or(NO_MERGE_KEY);
        }

        while len > 1 {
            let mut best_score = NO_MERGE_KEY;
            let mut best_idx = 0usize;
            for (i, &sc) in scores[..len - 1].iter().enumerate() {
                if sc > best_score {
                    best_score = sc;
                    best_idx = i;
                }
            }
            if best_score == NO_MERGE_KEY {
                break;
            }
            starts.copy_within(best_idx + 2..=len, best_idx + 1);
            merged[best_idx] = true;
            merged.copy_within(best_idx + 2..len, best_idx + 1);
            if best_idx + 2 < len - 1 {
                scores.copy_within(best_idx + 2..len - 1, best_idx + 1);
            }
            len -= 1;
            if best_idx > 0 {
                let s = starts[best_idx - 1] as usize;
                let e = starts[best_idx + 1] as usize;
                scores[best_idx - 1] = table.normal_score_key(&bytes[s..e]).unwrap_or(NO_MERGE_KEY);
            }
            if best_idx + 1 < len {
                let s = starts[best_idx] as usize;
                let e = starts[best_idx + 2] as usize;
                scores[best_idx] = table.normal_score_key(&bytes[s..e]).unwrap_or(NO_MERGE_KEY);
            }
        }

        let mut count = 0u64;
        for i in 0..len {
            let piece = &bytes[starts[i] as usize..starts[i + 1] as usize];
            let unknown = if merged[i] {
                false
            } else {
                !table.contains_normal(piece)
            };
            count += if !unknown {
                1
            } else if self.byte_fallback {
                piece.len() as u64
            } else {
                u64::from(!*was_unknown)
            };
            *was_unknown = unknown;
        }
        Ok(count)
    }

    fn count_large_chunk(
        &self,
        table: &PieceTable,
        chunk: &str,
        was_unknown: &mut bool,
    ) -> Result<u64, Error> {
        let norm_bytes = chunk.as_bytes();
        if norm_bytes.len() >= NONE as usize {
            return Err(Error::Invalid(
                "normalized chunk exceeds SentencePiece 4 GiB limit".into(),
            ));
        }
        let mut symbols = Vec::with_capacity(chunk.len());
        for (i, ch) in chunk.char_indices() {
            let idx = symbols.len() as u32;
            symbols.push(Symbol {
                start: i as u32,
                end: (i + ch.len_utf8()) as u32,
                prev: idx.wrapping_sub(1),
                next: idx + 1,
                flags: 0,
            });
        }
        let Some(last) = symbols.last_mut() else {
            return Ok(0);
        };
        last.next = NONE;

        let mut queue = BinaryHeap::with_capacity(symbols.len());
        let offer = |queue: &mut BinaryHeap<Candidate>, s: &[Symbol], left: u32| {
            let l = &s[left as usize];
            let right = l.next;
            if right == NONE {
                return;
            }
            let r = &s[right as usize];
            if let Some(score_key) =
                table.normal_score_key(&norm_bytes[l.start as usize..r.end as usize])
            {
                queue.push(Candidate {
                    score_key,
                    left: Reverse(left),
                    right,
                    end: r.end,
                });
            }
        };
        for i in 0..symbols.len().saturating_sub(1) {
            offer(&mut queue, &symbols, i as u32);
        }
        while let Some(Candidate {
            left: Reverse(left),
            right,
            end,
            ..
        }) = queue.pop()
        {
            if symbols[left as usize].next != right || symbols[right as usize].end != end {
                continue;
            }
            let next = symbols[right as usize].next;
            symbols[left as usize].next = next;
            symbols[left as usize].end = end;
            symbols[left as usize].flags |= FLAG_KNOWN;
            symbols[right as usize].next = NONE;
            if next != NONE {
                symbols[next as usize].prev = left;
            }
            let prev = symbols[left as usize].prev;
            if prev != NONE {
                offer(&mut queue, &symbols, prev);
            }
            offer(&mut queue, &symbols, left);
        }
        let mut idx = 0u32;
        let mut count = 0u64;
        while idx != NONE {
            let s = &symbols[idx as usize];
            let piece = &norm_bytes[s.start as usize..s.end as usize];
            let unknown = if s.flags & FLAG_KNOWN != 0 {
                false
            } else {
                !table.contains_normal(piece)
            };
            count += if !unknown {
                1
            } else if self.byte_fallback {
                piece.len() as u64
            } else {
                u64::from(!*was_unknown)
            };
            *was_unknown = unknown;
            idx = s.next;
        }
        Ok(count)
    }
}

fn push_spm_piece_spans(
    unknown: bool,
    byte_fallback: bool,
    piece_len: usize,
    raw_start: usize,
    raw_end: usize,
    was_unknown: &mut bool,
    out: &mut Vec<std::ops::Range<usize>>,
) {
    if !unknown {
        out.push(raw_start..raw_end);
    } else if byte_fallback {
        if piece_len == raw_end - raw_start {
            for b in raw_start..raw_end {
                out.push(b..b + 1);
            }
        } else {
            for _ in 0..piece_len {
                out.push(raw_start..raw_end);
            }
        }
    } else if *was_unknown {
        if let Some(last) = out.last_mut() {
            last.end = raw_end;
        }
    } else {
        out.push(raw_start..raw_end);
    }
    *was_unknown = unknown;
}

/// Verify at load time whether a `Normal` piece `bytes` (`len <= VERIFIED_SINGLE_MAX_BYTES * 3`,
/// already present in `table`) merges down to a single known token under SentencePiece BPE rules.
fn merges_to_single_known_token(table: &PieceTable, bytes: &[u8]) -> bool {
    let n = bytes.len();
    if n == 0 || n > u8::MAX as usize {
        return false;
    }
    let mut starts = [0u8; SMALL_CHUNK_MAX_CHARS + 1];
    let mut mapped = [0xFFu8; SMALL_CHUNK_MAX_CHARS];
    let mut len = 0usize;
    let mut p = 0usize;
    while p < n {
        if len == SMALL_CHUNK_MAX_CHARS {
            return false;
        }
        starts[len] = p as u8;
        let b = bytes[p];
        let step = match b {
            0..=0x7f => 1,
            0x80..=0xdf => 2,
            0xe0..=0xef => 3,
            _ => 4,
        };
        mapped[len] = if step == 1 && b != b' ' && table.ascii_sp_known[b as usize] {
            b
        } else if step == 3
            && p + 3 <= n
            && &bytes[p..p + 3] == SP_BYTES
            && table.ascii_sp_known[b' ' as usize]
        {
            b' '
        } else {
            0xFF
        };
        len += 1;
        p += step;
    }
    if len <= 2 {
        return len >= 1;
    }
    starts[len] = n as u8;
    let mut scores = [NO_MERGE_KEY; SMALL_CHUNK_MAX_CHARS];
    for i in 0..len - 1 {
        let m0 = mapped[i];
        let m1 = mapped[i + 1];
        scores[i] = if m0 != 0xFF && m1 != 0xFF {
            table.ascii_sp_pair_scores[((m0 as usize) << 7) | (m1 as usize)]
        } else {
            let s = starts[i] as usize;
            let e = starts[i + 2] as usize;
            table.normal_score_key(&bytes[s..e]).unwrap_or(NO_MERGE_KEY)
        };
    }
    // `bytes` itself is already known `Normal` in `table`, so once `len` drops to 2 the
    // remaining pair concatenates to `bytes` and is guaranteed to merge into 1 token.
    while len > 2 {
        let mut best_score = NO_MERGE_KEY;
        let mut best_idx = 0usize;
        for (i, &sc) in scores[..len - 1].iter().enumerate() {
            if sc > best_score {
                best_score = sc;
                best_idx = i;
            }
        }
        if best_score == NO_MERGE_KEY {
            return false;
        }
        starts.copy_within(best_idx + 2..=len, best_idx + 1);
        if best_idx + 2 < len - 1 {
            scores.copy_within(best_idx + 2..len - 1, best_idx + 1);
        }
        len -= 1;
        if len == 2 {
            return true;
        }
        // When `len` reaches 3 (`[A, B, C]`, with `A ++ B ++ C == bytes` already known `Normal`),
        // any single mergeable adjacent pair reduces to 2 symbols and guarantees 1 token. Check
        // any surviving unchanged score first (zero hash probes!), then short-circuit on the first
        // newly formed pair that exists in `table`.
        if len == 3 {
            if best_idx == 0 {
                if scores[1] != NO_MERGE_KEY {
                    return true;
                }
                let s = starts[0] as usize;
                let e = starts[2] as usize;
                return table.normal_score_key(&bytes[s..e]).is_some();
            }
            if best_idx == 2 {
                if scores[0] != NO_MERGE_KEY {
                    return true;
                }
                let s = starts[1] as usize;
                let e = starts[3] as usize;
                return table.normal_score_key(&bytes[s..e]).is_some();
            }
            let s0 = starts[0] as usize;
            let e0 = starts[2] as usize;
            if table.normal_score_key(&bytes[s0..e0]).is_some() {
                return true;
            }
            let s1 = starts[1] as usize;
            let e1 = starts[3] as usize;
            return table.normal_score_key(&bytes[s1..e1]).is_some();
        }
        if best_idx > 0 {
            let s = starts[best_idx - 1] as usize;
            let e = starts[best_idx + 1] as usize;
            scores[best_idx - 1] = table.normal_score_key(&bytes[s..e]).unwrap_or(NO_MERGE_KEY);
        }
        if best_idx + 1 < len {
            let s = starts[best_idx] as usize;
            let e = starts[best_idx + 2] as usize;
            scores[best_idx] = table.normal_score_key(&bytes[s..e]).unwrap_or(NO_MERGE_KEY);
        }
    }
    true
}

#[inline(always)]
fn count_ascii_raw_known_n<const N: usize>(table: &PieceTable, bytes: &[u8]) -> u64 {
    merge_ascii_raw_known_n::<N>(table, bytes).1 as u64
}

#[inline(always)]
fn push_ascii_raw_known_spans_n<const N: usize>(
    table: &PieceTable,
    bytes: &[u8],
    base: usize,
    out: &mut Vec<std::ops::Range<usize>>,
) {
    let (starts, len) = merge_ascii_raw_known_n::<N>(table, bytes);
    for i in 0..len {
        out.push(base + starts[i] as usize..base + starts[i + 1] as usize);
    }
}

/// Zero-copy SentencePiece BPE merge for ASCII raw chunks where every byte
/// (with `' '` representing `'▁'`) is a known `Normal` piece. `N` must be `>= bytes.len() + 1`.
#[inline(always)]
fn merge_ascii_raw_known_n<const N: usize>(table: &PieceTable, bytes: &[u8]) -> ([u8; N], usize) {
    let mut len = bytes.len();
    let mut starts = [0u8; N];
    for (i, slot) in starts[..=len].iter_mut().enumerate() {
        *slot = i as u8;
    }
    let mut scores = [NO_MERGE_KEY; N];
    for i in 0..len - 1 {
        scores[i] =
            table.ascii_sp_pair_scores[((bytes[i] as usize) << 7) | (bytes[i + 1] as usize)];
    }
    while len > 1 {
        let mut best_score = NO_MERGE_KEY;
        let mut best_idx = 0usize;
        for (i, &sc) in scores[..len - 1].iter().enumerate() {
            if sc > best_score {
                best_score = sc;
                best_idx = i;
            }
        }
        if best_score == NO_MERGE_KEY {
            break;
        }
        starts.copy_within(best_idx + 2..=len, best_idx + 1);
        if best_idx + 2 < len - 1 {
            scores.copy_within(best_idx + 2..len - 1, best_idx + 1);
        }
        len -= 1;
        if best_idx > 0 {
            let s = starts[best_idx - 1] as usize;
            let e = starts[best_idx + 1] as usize;
            scores[best_idx - 1] = table
                .normal_score_key_raw_ascii(&bytes[s..e])
                .unwrap_or(NO_MERGE_KEY);
        }
        if best_idx + 1 < len {
            let s = starts[best_idx] as usize;
            let e = starts[best_idx + 2] as usize;
            scores[best_idx] = table
                .normal_score_key_raw_ascii(&bytes[s..e])
                .unwrap_or(NO_MERGE_KEY);
        }
    }
    (starts, len)
}

fn for_each_streaming_raw_chunk(
    table: &PieceTable,
    span: &str,
    mut f: impl FnMut(usize, usize) -> bool,
) {
    let bytes = span.as_bytes();
    let n = bytes.len();
    if n == 0 {
        return;
    }
    let mut chunk_start = 0usize;
    let mut i = 1usize;
    while i < n {
        let b = bytes[i];
        let prev = bytes[i - 1];
        if (prev | b) < 128 {
            if !table.ascii_pair_crosses(prev, b) {
                if !f(chunk_start, i) {
                    return;
                }
                chunk_start = i;
            }
            i += 1;
            continue;
        }
        let is_space = b == b' ';
        let is_raw_sp = !is_space
            && b == SP_BYTES[0]
            && i + 3 <= n
            && bytes[i + 1] == SP_BYTES[1]
            && bytes[i + 2] == SP_BYTES[2];
        let split_sp = (is_space || is_raw_sp)
            && prev != b' '
            && !table.sp_cross_prev[prev as usize]
            && (i < 3 || &bytes[i - 3..i] != SP_BYTES);
        let split_nl = table.nl_isolated && ((b == b'\n') != (prev == b'\n'));
        if split_sp || split_nl {
            if !f(chunk_start, i) {
                return;
            }
            chunk_start = i;
            i += if is_raw_sp { 3 } else { 1 };
        } else {
            i += 1;
        }
    }
    if chunk_start < n {
        f(chunk_start, n);
    }
}

#[derive(Clone, Copy)]
pub(crate) struct RawSpmPiece<'a> {
    pub(crate) piece: &'a str,
    pub(crate) score: f32,
    pub(crate) kind: PieceType,
}

pub(crate) struct ParsedSpmProto<'a> {
    pub(crate) pieces: Vec<RawSpmPiece<'a>>,
    pub(crate) model_type: ModelType,
    pub(crate) unk_id: usize,
    spec: SpmSpec<'a>,
    has_denormalizer_charsmap: bool,
}

pub(crate) struct SpmSpec<'a> {
    name: &'a str,
    charsmap: Option<&'a [u8]>,
    has_rule_tsv: bool,
    add_dummy_prefix: bool,
    remove_extra_whitespaces: bool,
    escape_whitespaces: bool,
    treat_whitespace_as_suffix: bool,
}

impl Default for SpmSpec<'_> {
    fn default() -> Self {
        Self {
            name: "",
            charsmap: None,
            has_rule_tsv: false,
            add_dummy_prefix: true,
            remove_extra_whitespaces: true,
            escape_whitespaces: true,
            treat_whitespace_as_suffix: false,
        }
    }
}

impl SpmSpec<'_> {
    fn identity_spaces(&self) -> bool {
        (self.name == "identity" || self.name.is_empty())
            && self.charsmap.is_none()
            && !self.has_rule_tsv
            && !self.add_dummy_prefix
            && !self.remove_extra_whitespaces
            && self.escape_whitespaces
    }

    fn identity_spaces_with_dummy(&self) -> bool {
        (self.name == "identity" || self.name.is_empty())
            && self.charsmap.is_none()
            && !self.has_rule_tsv
            && self.add_dummy_prefix
            && !self.remove_extra_whitespaces
            && self.escape_whitespaces
    }
}

fn parse_byte_piece(piece: &str) -> Option<u8> {
    let hex = piece.strip_prefix("<0x")?.strip_suffix('>')?;
    if hex.len() != 2 {
        return None;
    }
    u8::from_str_radix(hex, 16).ok()
}

/// Zero-copy protobuf parser for SentencePiece `ModelProto` (`pieces`, `trainer_spec`,
/// `normalizer_spec`, and `denormalizer_spec`). Matches `sentencepiece-rs` wire decoding
/// and piece invariants without allocating per-piece `String`s or SipHash maps.
pub(crate) fn parse_spm_proto(bytes: &[u8]) -> Result<ParsedSpmProto<'_>, Error> {
    let mut pieces = Vec::with_capacity((bytes.len() / 20).min(262_144));
    let mut model_type = ModelType::Unigram;
    let mut byte_fallback = false;
    let mut spec = SpmSpec::default();
    let mut has_denormalizer_charsmap = false;
    let mut unk_id: Option<usize> = None;
    let mut saw_byte = false;
    let mut byte_found = [false; 256];

    let mut pos = 0;
    while pos < bytes.len() {
        let key = read_varint(bytes, &mut pos)?;
        let field = key >> 3;
        let wire = key & 7;
        if field == 0 {
            return Err(Error::Artifact(
                "invalid SentencePiece protobuf field 0".into(),
            ));
        }
        match (field, wire) {
            (1, 2) => {
                let sub = read_bytes(bytes, &mut pos)?;
                let mut spos = 0;
                let mut piece: &str = "";
                let mut score = 0.0f32;
                let mut kind = PieceType::Normal;
                while spos < sub.len() {
                    let skey = read_varint(sub, &mut spos)?;
                    let sfield = skey >> 3;
                    let swire = skey & 7;
                    if sfield == 0 {
                        return Err(Error::Artifact(
                            "invalid SentencePiece piece protobuf field 0".into(),
                        ));
                    }
                    match (sfield, swire) {
                        (1, 2) => {
                            let raw = read_bytes(sub, &mut spos)?;
                            piece = std::str::from_utf8(raw)
                                .map_err(|e| Error::Artifact(e.to_string()))?;
                        }
                        (2, 5) => {
                            let end = spos.checked_add(4).filter(|&e| e <= sub.len()).ok_or_else(
                                || Error::Artifact("truncated SentencePiece piece score".into()),
                            )?;
                            score = f32::from_le_bytes(sub[spos..end].try_into().unwrap());
                            spos = end;
                        }
                        (3, 0) => {
                            kind = match read_varint(sub, &mut spos)? as i32 {
                                2 => PieceType::Unknown,
                                3 => PieceType::Control,
                                4 => PieceType::UserDefined,
                                5 => PieceType::Unused,
                                6 => PieceType::Byte,
                                _ => PieceType::Normal,
                            };
                        }
                        _ => skip_wire(sub, &mut spos, swire)?,
                    }
                }
                if piece.is_empty() || piece.as_bytes().contains(&0) {
                    return Err(Error::Artifact(
                        "invalid empty or NUL SentencePiece piece".into(),
                    ));
                }
                if !score.is_finite() {
                    return Err(Error::Artifact(
                        "unsupported SentencePiece vocabulary".into(),
                    ));
                }
                let id = pieces.len();
                match kind {
                    PieceType::Unknown => {
                        if unk_id.replace(id).is_some() {
                            return Err(Error::Artifact(
                                "SentencePiece unk is already defined".into(),
                            ));
                        }
                    }
                    PieceType::Byte => {
                        saw_byte = true;
                        let b = parse_byte_piece(piece).ok_or_else(|| {
                            Error::Artifact(format!("invalid SentencePiece byte piece {piece}"))
                        })?;
                        byte_found[b as usize] = true;
                    }
                    _ => {}
                }
                pieces.push(RawSpmPiece { piece, score, kind });
            }
            (2, 2) => {
                let sub = read_bytes(bytes, &mut pos)?;
                model_type = ModelType::Unigram;
                byte_fallback = false;
                spec.treat_whitespace_as_suffix = false;
                let mut spos = 0;
                while spos < sub.len() {
                    let skey = read_varint(sub, &mut spos)?;
                    let sfield = skey >> 3;
                    let swire = skey & 7;
                    if sfield == 0 {
                        return Err(Error::Artifact(
                            "invalid SentencePiece trainer_spec field 0".into(),
                        ));
                    }
                    match (sfield, swire) {
                        (3, 0) => {
                            model_type = match read_varint(sub, &mut spos)? as i32 {
                                2 => ModelType::Bpe,
                                3 => ModelType::Word,
                                4 => ModelType::Char,
                                _ => ModelType::Unigram,
                            };
                        }
                        (24, 0) => {
                            spec.treat_whitespace_as_suffix = read_varint(sub, &mut spos)? != 0;
                        }
                        (35, 0) => {
                            byte_fallback = read_varint(sub, &mut spos)? != 0;
                        }
                        _ => skip_wire(sub, &mut spos, swire)?,
                    }
                }
            }
            (3, 2) => {
                let sub = read_bytes(bytes, &mut pos)?;
                let saved_suffix = spec.treat_whitespace_as_suffix;
                spec = SpmSpec::default();
                spec.treat_whitespace_as_suffix = saved_suffix;
                let mut spos = 0;
                while spos < sub.len() {
                    let skey = read_varint(sub, &mut spos)?;
                    let sfield = skey >> 3;
                    let swire = skey & 7;
                    if sfield == 0 {
                        return Err(Error::Artifact(
                            "invalid SentencePiece normalizer_spec field 0".into(),
                        ));
                    }
                    match (sfield, swire) {
                        (1, 2) => {
                            let raw = read_bytes(sub, &mut spos)?;
                            spec.name = std::str::from_utf8(raw)
                                .map_err(|e| Error::Artifact(e.to_string()))?;
                        }
                        (2, 2) => {
                            let raw = read_bytes(sub, &mut spos)?;
                            if !raw.is_empty() {
                                spec.charsmap = Some(raw);
                            }
                        }
                        (3, 0) => spec.add_dummy_prefix = read_varint(sub, &mut spos)? != 0,
                        (4, 0) => spec.remove_extra_whitespaces = read_varint(sub, &mut spos)? != 0,
                        (5, 0) => spec.escape_whitespaces = read_varint(sub, &mut spos)? != 0,
                        (6, 2) => {
                            if !read_bytes(sub, &mut spos)?.is_empty() {
                                spec.has_rule_tsv = true;
                            }
                        }
                        _ => skip_wire(sub, &mut spos, swire)?,
                    }
                }
            }
            (5, 2) => {
                let sub = read_bytes(bytes, &mut pos)?;
                has_denormalizer_charsmap = false;
                let mut spos = 0;
                while spos < sub.len() {
                    let skey = read_varint(sub, &mut spos)?;
                    let sfield = skey >> 3;
                    let swire = skey & 7;
                    if sfield == 0 {
                        return Err(Error::Artifact(
                            "invalid SentencePiece denormalizer_spec field 0".into(),
                        ));
                    }
                    if sfield == 2 && swire == 2 {
                        if !read_bytes(sub, &mut spos)?.is_empty() {
                            has_denormalizer_charsmap = true;
                        }
                    } else {
                        skip_wire(sub, &mut spos, swire)?;
                    }
                }
            }
            _ => skip_wire(bytes, &mut pos, wire)?,
        }
    }

    let unk_id =
        unk_id.ok_or_else(|| Error::Artifact("SentencePiece unk is not defined".into()))?;
    if saw_byte && !byte_fallback {
        return Err(Error::Artifact(
            "SentencePiece byte piece present without byte_fallback".into(),
        ));
    }
    if byte_fallback && byte_found.iter().any(|&found| !found) {
        return Err(Error::Artifact(
            "SentencePiece byte_fallback requires all 256 byte pieces".into(),
        ));
    }
    Ok(ParsedSpmProto {
        pieces,
        model_type,
        unk_id,
        spec,
        has_denormalizer_charsmap,
    })
}

/// Validate global piece uniqueness across all pieces in `proto` (used by `HfUnigram::deberta`).
pub(crate) fn validate_unique_spm_pieces(proto: &ParsedSpmProto<'_>) -> Result<(), Error> {
    let mut seen: FxHashSet<&str> =
        FxHashSet::with_capacity_and_hasher(proto.pieces.len(), Default::default());
    for p in &proto.pieces {
        if !seen.insert(p.piece) {
            return Err(Error::Artifact(format!(
                "duplicate SentencePiece piece {:?}",
                p.piece
            )));
        }
    }
    Ok(())
}

fn read_varint(bytes: &[u8], pos: &mut usize) -> Result<u64, Error> {
    let mut value = 0u64;
    let mut shift = 0u32;
    loop {
        let b = *bytes
            .get(*pos)
            .ok_or_else(|| Error::Artifact("truncated SentencePiece protobuf".into()))?;
        *pos += 1;
        if shift >= 64 {
            return Err(Error::Artifact(
                "varint overflow in SentencePiece protobuf".into(),
            ));
        }
        value |= u64::from(b & 0x7f) << shift;
        if b & 0x80 == 0 {
            return Ok(value);
        }
        shift += 7;
    }
}

fn read_bytes<'a>(bytes: &'a [u8], pos: &mut usize) -> Result<&'a [u8], Error> {
    let len = usize::try_from(read_varint(bytes, pos)?)
        .map_err(|_| Error::Artifact("oversized SentencePiece field".into()))?;
    let end = pos
        .checked_add(len)
        .filter(|&end| end <= bytes.len())
        .ok_or_else(|| Error::Artifact("truncated SentencePiece field".into()))?;
    let out = &bytes[*pos..end];
    *pos = end;
    Ok(out)
}

fn skip_wire(bytes: &[u8], pos: &mut usize, wire: u64) -> Result<(), Error> {
    match wire {
        0 => {
            read_varint(bytes, pos)?;
            Ok(())
        }
        1 => {
            *pos = pos
                .checked_add(8)
                .filter(|&e| e <= bytes.len())
                .ok_or_else(|| Error::Artifact("truncated 64-bit SentencePiece field".into()))?;
            Ok(())
        }
        2 => {
            read_bytes(bytes, pos)?;
            Ok(())
        }
        5 => {
            *pos = pos
                .checked_add(4)
                .filter(|&e| e <= bytes.len())
                .ok_or_else(|| Error::Artifact("truncated 32-bit SentencePiece field".into()))?;
            Ok(())
        }
        _ => Err(Error::Artifact(format!(
            "unsupported protobuf wire type {wire}"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn score_keys_preserve_finite_order_and_sentinels() {
        let vals = [
            -f32::MAX,
            -1e6,
            -1.0,
            -f32::MIN_POSITIVE,
            -0.0,
            0.0,
            f32::MIN_POSITIVE,
            1.0,
            1e6,
            f32::MAX,
        ];
        let keys: Vec<u32> = vals.iter().map(|&v| score_to_key(v)).collect();
        for &k in &keys {
            assert_ne!(k, NO_MERGE_KEY);
            assert_ne!(k, NON_NORMAL_KEY);
        }
        assert_eq!(score_to_key(-0.0), score_to_key(0.0));
        for w in vals.windows(2) {
            if w[0] < w[1] {
                assert!(score_to_key(w[0]) < score_to_key(w[1]));
            }
        }
    }

    #[test]
    fn zero_copy_spm_proto_enforces_model_invariants() {
        fn encode_varint(out: &mut Vec<u8>, mut v: u64) {
            loop {
                let mut b = (v & 0x7f) as u8;
                v >>= 7;
                if v != 0 {
                    b |= 0x80;
                }
                out.push(b);
                if v == 0 {
                    break;
                }
            }
        }
        fn encode_len_field(out: &mut Vec<u8>, field: u64, data: &[u8]) {
            encode_varint(out, (field << 3) | 2);
            encode_varint(out, data.len() as u64);
            out.extend_from_slice(data);
        }
        fn encode_piece(out: &mut Vec<u8>, text: &[u8], score: f32, kind: u64) {
            let mut sub = Vec::new();
            encode_len_field(&mut sub, 1, text);
            encode_varint(&mut sub, (2 << 3) | 5);
            sub.extend_from_slice(&score.to_le_bytes());
            encode_varint(&mut sub, 3 << 3);
            encode_varint(&mut sub, kind);
            encode_len_field(out, 1, &sub);
        }
        fn encode_bpe_identity_meta(out: &mut Vec<u8>, byte_fallback: bool) {
            let mut ts = Vec::new();
            encode_varint(&mut ts, 3 << 3);
            encode_varint(&mut ts, 2); // BPE
            if byte_fallback {
                encode_varint(&mut ts, 35 << 3);
                encode_varint(&mut ts, 1);
            }
            encode_len_field(out, 2, &ts);
            let mut ns = Vec::new();
            encode_len_field(&mut ns, 1, b"identity");
            encode_varint(&mut ns, 3 << 3);
            encode_varint(&mut ns, 0); // add_dummy_prefix = false
            encode_varint(&mut ns, 4 << 3);
            encode_varint(&mut ns, 0); // remove_extra_whitespaces = false
            encode_varint(&mut ns, 5 << 3);
            encode_varint(&mut ns, 1); // escape_whitespaces = true
            encode_len_field(out, 3, &ns);
        }

        // Valid minimal identity-space BPE model loads without invoking sentencepiece-rs.
        let mut valid = Vec::new();
        encode_piece(&mut valid, b"<unk>", 0.0, 2);
        encode_piece(&mut valid, b"a", -1.0, 1);
        encode_piece(&mut valid, "▁".as_bytes(), -2.0, 1);
        encode_bpe_identity_meta(&mut valid, false);
        let proc = Processor::load(&valid).unwrap();
        assert!(proc.sp.is_none());
        assert_eq!(proc.count("a a").unwrap(), 3);

        // Missing <unk> is rejected.
        let mut no_unk = Vec::new();
        encode_piece(&mut no_unk, b"a", -1.0, 1);
        encode_bpe_identity_meta(&mut no_unk, false);
        assert!(Processor::load(&no_unk).is_err());

        // Duplicate Normal/Control piece is rejected.
        let mut dup_ctrl = valid.clone();
        encode_piece(&mut dup_ctrl, b"a", 0.0, 3);
        assert!(Processor::load(&dup_ctrl).is_err());

        // Duplicate Normal/Normal piece is rejected.
        let mut dup_norm = valid.clone();
        encode_piece(&mut dup_norm, b"a", -3.0, 1);
        assert!(Processor::load(&dup_norm).is_err());

        // NUL byte and non-finite score are rejected.
        let mut nul_piece = valid.clone();
        encode_piece(&mut nul_piece, b"x\0y", -1.0, 1);
        assert!(Processor::load(&nul_piece).is_err());
        let mut nan_score = valid.clone();
        encode_piece(&mut nan_score, b"z", f32::NAN, 1);
        assert!(Processor::load(&nan_score).is_err());

        // Byte piece without byte_fallback, or byte_fallback without all 256 byte pieces.
        let mut stray_byte = valid.clone();
        encode_piece(&mut stray_byte, b"<0x41>", 0.0, 6);
        assert!(Processor::load(&stray_byte).is_err());
        let mut incomplete_bf = Vec::new();
        encode_piece(&mut incomplete_bf, b"<unk>", 0.0, 2);
        encode_piece(&mut incomplete_bf, b"<0x00>", 0.0, 6);
        encode_bpe_identity_meta(&mut incomplete_bf, true);
        assert!(Processor::load(&incomplete_bf).is_err());
    }

    #[test]
    #[ignore = "requires cached SentencePiece models"]
    fn safe_boundary_chunking_matches_global_heap_bpe() {
        let cache = std::env::var("TOCOLO_TEST_CACHE").unwrap();
        let a63 = "a".repeat(63);
        let a64 = "a".repeat(64);
        let a65 = "a".repeat(65);
        let boundary = format!("{a64} {} {}", "b".repeat(65), "▁".repeat(20));
        let repeated = "🪐\u{10ffff} ▁inside abcde abXde abcde  你好 ".repeat(150);
        let long_parallel =
            "The quick brown fox jumps over the lazy dog. Café naïve 東京 12345!\n".repeat(2_400);
        let cases = [
            "",
            " ",
            "   ",
            "\n\n\n",
            "\u{200b}",
            "\u{200b}\u{200b}",
            "hello world",
            "<div>hello</div> </p> <b>> </b> >▁</ a> </b>",
            "The quick brown fox jumps over the lazy dog.\n\nCafé 南山 🧪 fn main() { println!(\"ok\"); }",
            a63.as_str(),
            a64.as_str(),
            a65.as_str(),
            repeated.as_str(),
            &"abc    xyz\n\n▁x \u{10ffff} hi \u{10ffff} hi ".repeat(100),
            boundary.as_str(),
            "👨‍👩‍👧‍👦 🇺🇸 你好世界 日本語 한국어\nline2\n\nline3   trailing   ",
            "1234567890 !@#$%^&*()_+-=[]{}|;':\",./<>?\r\n\t",
        ];
        for repo in [
            "google/gemma_pytorch",
            "google/gemma_pytorch-gemma2",
            "mistralai/mistral-common-v1",
            "nvidia/parakeet-tdt-0.6b-v2",
        ] {
            let sha = &crate::artifact(repo).unwrap().sha256;
            let bytes = std::fs::read(std::path::Path::new(&cache).join(sha)).unwrap();
            let proc = Processor::load(&bytes).unwrap();
            let table = proc.bpe_table.as_ref().unwrap();
            let sp_ref = SentencePieceProcessor::from_serialized_model(&bytes).unwrap();
            assert_eq!(
                proc.count(&long_parallel).unwrap(),
                proc.count_serial(&long_parallel).unwrap(),
                "{repo} parallel vs serial mismatch on long_parallel"
            );
            for text in cases {
                let norm = if proc.identity_spaces {
                    escape_spaces(text, '▁')
                } else if proc.identity_dummy_prefix {
                    if text.is_empty() {
                        Cow::Borrowed("")
                    } else {
                        let mut s = String::with_capacity(text.len() + 3);
                        s.push('▁');
                        s.push_str(&escape_spaces(text, '▁'));
                        Cow::Owned(s)
                    }
                } else if let Some((cm, add_dummy_prefix)) = &proc.precompiled_bpe {
                    Cow::Owned(cm.normalize_spm_escaped(text, *add_dummy_prefix))
                } else {
                    Cow::Owned(proc.sp.as_ref().unwrap().normalize(text).unwrap())
                };
                let mut u1 = false;
                let mut u2 = false;
                let fast = proc.count_plain_span(table, &norm, &mut u1).unwrap();
                let global = proc.count_large_chunk(table, &norm, &mut u2).unwrap();
                assert_eq!(fast, global, "{repo} mismatch on {text:?}");
                assert_eq!(u1, u2, "{repo} was_unknown mismatch on {text:?}");
                let ordinary = proc.count_ordinary(text).unwrap();
                assert_eq!(
                    ordinary, global,
                    "{repo} ordinary vs global BPE on {text:?}"
                );
                let streamed = proc.count(text).unwrap();
                let sp_expected = sp_ref.encode_to_ids(text).unwrap().len() as u64;
                assert_eq!(
                    streamed, sp_expected,
                    "{repo} streaming vs spm mismatch on {text:?}"
                );
            }
        }
    }

    #[test]
    fn parallel_piece_table_build_matches_serial_and_rejects_duplicates() {
        // Build > 16,384 unique synthetic pieces so the 16-shard parallel builder runs when
        // `parallel` is enabled with > 1 thread, verifying exact score/pair/verified-single parity.
        let mut owned = Vec::with_capacity(20_000);
        for b in 0x21u8..=0x7eu8 {
            owned.push((String::from(b as char), -1.0f32, PieceType::Normal));
        }
        owned.push(("▁".to_owned(), -1.0, PieceType::Normal));
        for a in b'a'..=b'z' {
            owned.push((format!("▁{}", a as char), -2.0, PieceType::Normal));
            for b in b'a'..=b'z' {
                owned.push((
                    format!("{}{}", a as char, b as char),
                    -3.0 - (a as f32) * 0.01 - (b as f32) * 0.0001,
                    PieceType::Normal,
                ));
            }
        }
        for i in 0..19_000usize {
            owned.push((
                format!("▁tok{i:05}longpiece"),
                -100.0 - i as f32,
                PieceType::Normal,
            ));
        }
        owned.push(("<ctrl>".to_owned(), 0.0, PieceType::Control));
        let raw: Vec<RawSpmPiece<'_>> = owned
            .iter()
            .map(|(p, s, k)| RawSpmPiece {
                piece: p.as_str(),
                score: *s,
                kind: *k,
            })
            .collect();
        let table = PieceTable::build_from_raw(&raw, true, true).unwrap();
        assert_eq!(
            table.ascii_sp_pair_scores[((b' ' as usize) << 7) | (b'a' as usize)],
            score_to_key(-2.0)
        );
        assert_eq!(
            table.ascii_sp_pair_scores[((b'a' as usize) << 7) | (b'b' as usize)],
            table.normal_score_key(b"ab").unwrap()
        );
        assert!(table.is_verified_single("▁a".as_bytes()));
        assert!(table.is_verified_single(b"ab"));
        assert_eq!(
            table.normal_score_key("▁tok12345longpiece".as_bytes()),
            Some(score_to_key(-100.0 - 12345.0))
        );

        // Duplicate Normal piece must be rejected cleanly on both parallel and serial paths.
        let mut dup_raw = raw.clone();
        dup_raw.push(RawSpmPiece {
            piece: "▁tok12345longpiece",
            score: -50.0,
            kind: PieceType::Normal,
        });
        assert!(PieceTable::build_from_raw(&dup_raw, true, true).is_err());

        // Duplicate Control piece colliding with Normal piece must also be rejected.
        let mut dup_other = raw;
        dup_other.push(RawSpmPiece {
            piece: "ab",
            score: 0.0,
            kind: PieceType::Control,
        });
        assert!(PieceTable::build_from_raw(&dup_other, true, true).is_err());
    }

    #[test]
    fn spm_ascii_raw_known_spans_and_span_cache_match_count() {
        fn encode_varint(out: &mut Vec<u8>, mut v: u64) {
            loop {
                let mut byte = (v & 0x7f) as u8;
                v >>= 7;
                if v != 0 {
                    byte |= 0x80;
                }
                out.push(byte);
                if v == 0 {
                    break;
                }
            }
        }
        fn encode_len_field(out: &mut Vec<u8>, field: u64, data: &[u8]) {
            encode_varint(out, (field << 3) | 2);
            encode_varint(out, data.len() as u64);
            out.extend_from_slice(data);
        }
        fn encode_piece(out: &mut Vec<u8>, text: &[u8], score: f32, kind: u64) {
            let mut sub = Vec::new();
            encode_len_field(&mut sub, 1, text);
            encode_varint(&mut sub, (2 << 3) | 5);
            sub.extend_from_slice(&score.to_le_bytes());
            encode_varint(&mut sub, 3 << 3);
            encode_varint(&mut sub, kind);
            encode_len_field(out, 1, &sub);
        }
        fn encode_bpe_meta(out: &mut Vec<u8>) {
            let mut ts = Vec::new();
            encode_varint(&mut ts, 3 << 3);
            encode_varint(&mut ts, 2); // BPE
            encode_varint(&mut ts, 35 << 3);
            encode_varint(&mut ts, 1); // byte_fallback = true
            encode_len_field(out, 2, &ts);
            let mut ns = Vec::new();
            encode_len_field(&mut ns, 1, b"identity");
            encode_varint(&mut ns, 3 << 3);
            encode_varint(&mut ns, 0);
            encode_varint(&mut ns, 4 << 3);
            encode_varint(&mut ns, 0);
            encode_varint(&mut ns, 5 << 3);
            encode_varint(&mut ns, 1);
            encode_len_field(out, 3, &ns);
        }
        let mut model = Vec::new();
        encode_piece(&mut model, b"<unk>", 0.0, 2);
        for b in 0u16..=255 {
            let name = format!("<0x{b:02X}>");
            encode_piece(&mut model, name.as_bytes(), 0.0, 6);
        }
        encode_piece(&mut model, "▁".as_bytes(), -1.0, 1);
        for b in b'a'..=b'z' {
            encode_piece(&mut model, &[b], -2.0, 1);
        }
        encode_piece(&mut model, b"\n", -2.0, 1);
        for (i, tok) in [
            "ab", "bc", "abc", "▁a", "▁ab", "▁abc", "de", "def", "abcdef", "▁hello", "▁world",
        ]
        .iter()
        .enumerate()
        {
            encode_piece(&mut model, tok.as_bytes(), -10.0 - i as f32, 1);
        }
        encode_bpe_meta(&mut model);
        let proc = Processor::load(&model).unwrap();

        // Exercise 1B, 2B, 3B (verified & unverified), compact <=16B, small <=64B, large >64B,
        // UTF-8 byte fallback, and SpanCache (>4096B repeated chunks).
        let long_word = "abcdef".repeat(15);
        let text = format!(
            "a ab abc abd acd hello world {long_word} café\n{}",
            "abc abd abcdef hello world a ab xyz\n".repeat(160)
        );
        let expected_count = proc.count(&text).unwrap();
        let spans = proc.token_spans(&text).unwrap().unwrap();
        assert_eq!(spans.len() as u64, expected_count);
        assert_eq!(spans.first().unwrap().start, 0);
        assert_eq!(spans.last().unwrap().end, text.len());
        // Contiguous except multi-byte byte-fallback tokens share their char span.
        for w in spans.windows(2) {
            assert!(w[0].end == w[1].start || (w[0].start == w[1].start && w[0].end == w[1].end));
        }
    }
}
