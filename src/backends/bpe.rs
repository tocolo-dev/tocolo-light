//! High-throughput, compact pure-Rust Byte Pair Encoding (BPE) engine.
//!
//! Replaces `tiktoken-rs` with a single-allocation byte arena, open-addressed rank table,
//! stack-allocated byte-pair merging, and Zstd-compressed bundled OpenAI tables
//! (`o200k_base` and `cl100k_base`, MIT-licensed from OpenAI's tiktoken).
use crate::Error;
use fancy_regex::Regex;
use std::sync::{LazyLock, OnceLock};
use std::{cmp::Reverse, collections::BinaryHeap};
use unicode_general_category::{GeneralCategory, get_general_category};

pub(crate) type Rank = u32;

pub(crate) const O200K_BASE_PAT_STR: &str = concat!(
    r#"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"#,
    "|",
    r#"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"#,
    "|",
    r#"\p{N}{1,3}"#,
    "|",
    r#" ?[^\s\p{L}\p{N}]+[\r\n/]*"#,
    "|",
    r#"\s*[\r\n]+"#,
    "|",
    r#"\s+(?!\S)"#,
    "|",
    r#"\s+"#
);

const CL100K_BASE_PAT_STR: &str = r"'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}++|\p{N}{1,3}+| ?[^\s\p{L}\p{N}]++[\r\n]*+|\s++$|\s*[\r\n]|\s+(?!\S)|\s";
pub(super) const TEKKEN_V7_PAT_STR: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const TEKKEN_LARGE4_PAT_STR: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const KIMI_PAT_STR: &str = r"[\p{Han}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const QWEN_7B_PAT_STR: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
pub(super) const QWEN_4_PAT_STR: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
pub(super) const LLAMA3_PAT_STR: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const LING_PAT_STR: &str = r"'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+";
const K2_HORIZON_PAT_STR: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?(?:\p{L}|\p{M}|\u200C|\u200D)+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const MINICPM5_PAT_STR: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}+| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const EXAONE_4_5_PAT_STR: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?(?:\p{L}\p{M}*(?: \p{L}\p{M}*)*)+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]?|\s*[\r\n]|\s+(?!\S)|\s+";
pub(super) const MOTIF_3_PAT_STR: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?: [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+)*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?: [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*)*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";
pub(crate) const DEEPSEEK_STAGE2_PAT_STR: &str = r##"[!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"##;
/// DeepSeek R1/V3/V4, Tencent Hy4, and ERNIE-5.5 embed literal CR/LF bytes inside their JSON regex.
pub(crate) const DEEPSEEK_STAGE2_LITERAL_PAT_STR: &str = concat!(
    r##"[!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|[^"##,
    "\r\n",
    r##"\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+| ?[\p{P}\p{S}]+["##,
    "\r\n",
    r##"]*|\s*["##,
    "\r\n",
    r##"]+|\s+(?!\S)|\s+"##
);
pub(crate) const FLINT_STAGE2_PAT_STR: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
pub(crate) const GPT2_BYTELEVEL_PAT_STR: &str =
    r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+";

pub(crate) const MAX_REGEX_BACKTRACK_ERRORS: usize = 16;
const MAX_REGEX_PATTERN_BYTES: usize = 8192;

/// Generate a per-table randomized 64-bit seed using stdlib SipHash entropy
/// so untrusted vocabularies cannot trigger deterministic open-addressed collisions.
pub(crate) fn random_hash_seed() -> u64 {
    use std::collections::hash_map::RandomState;
    use std::hash::BuildHasher;
    RandomState::new().hash_one(0x9e37_79b9_7f4a_7c15u64)
}

/// Compile a `fancy_regex::Regex` with bounded pattern length, backtrack budget, and DFA size
/// to defend against catastrophic ReDoS in untrusted custom or `tokenizer.json` patterns.
pub(crate) fn compile_bounded_fancy_regex(pattern: &str) -> Result<Regex, Error> {
    if pattern.len() > MAX_REGEX_PATTERN_BYTES {
        return Err(Error::Artifact(format!(
            "tokenizer regex exceeds maximum length of {MAX_REGEX_PATTERN_BYTES} bytes"
        )));
    }
    fancy_regex::RegexBuilder::new(pattern)
        .backtrack_limit(100_000)
        .delegate_size_limit(2 * 1024 * 1024)
        .build()
        .map_err(|e| Error::Artifact(e.to_string()))
}

/// Fast non-cryptographic 64-bit hash for short BPE byte slices (per-table seeded).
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
    h ^ (h >> 33)
}

/// Fast non-cryptographic 64-bit hash for short inline `1..=8`-byte BPE pieces.
#[inline(always)]
fn hash_inline_8(packed: u64, len: u64, seed: u64) -> u64 {
    const K: u64 = 0x517c_c1b7_2722_0a95;
    let mut h = (packed ^ seed).wrapping_mul(K);
    h = (h ^ len).wrapping_mul(0xff51_afd7_ed55_8ccd);
    h ^ (h >> 33)
}

/// Pack a `1..=8`-byte piece losslessly into a little-endian `u64` (zero-padded in high bytes).
#[inline(always)]
fn pack_inline_8(bytes: &[u8]) -> u64 {
    let len = bytes.len();
    debug_assert!((1..=8).contains(&len));
    if let Some(exact) = bytes.first_chunk::<8>() {
        u64::from_le_bytes(*exact)
    } else if let (Some(first), Some(last)) = (bytes.first_chunk::<4>(), bytes.last_chunk::<4>()) {
        u64::from(u32::from_le_bytes(*first))
            | (u64::from(u32::from_le_bytes(*last)) << (8 * (len - 4)))
    } else if len >= 2 {
        u64::from(bytes[0])
            | (u64::from(bytes[1]) << 8)
            | (u64::from(bytes[len - 1]) << (8 * (len - 1)))
    } else {
        u64::from(bytes[0])
    }
}

/// 16-byte cache-line-aligned slot (4 slots per 64-byte cache line, zero straddling).
/// Tokens of `1..=8` bytes are stored inline in `key_or_offset` to avoid any arena lookup;
/// tokens `> 8` bytes store their byte offset in `RankTable::arena`.
#[derive(Clone, Copy)]
#[repr(C, align(16))]
struct Slot {
    key_or_offset: u64,
    /// `rank + 1` (`0` = empty slot, enabling zero-filled `calloc` allocation).
    rank_plus_1: u32,
    /// Low 16 bits = `len: u16`, high 16 bits = `tag: u16`.
    len_tag: u32,
}

impl Slot {
    const EMPTY: Self = Self {
        key_or_offset: 0,
        rank_plus_1: 0,
        len_tag: 0,
    };
}

#[inline(always)]
fn pack_slot_len_tag(len: usize, hash: u64) -> u32 {
    (len as u32) | (((hash >> 48) as u32) << 16)
}

pub(crate) const HOT_SHORT_SIZE: usize = 8192;

/// Pack a `1..=7` byte piece losslessly into a non-zero `u64` (`len` in low byte, bytes above).
#[inline(always)]
pub(crate) fn pack_short_1_to_7(bytes: &[u8]) -> u64 {
    debug_assert!((1..=7).contains(&bytes.len()));
    let len = bytes.len();
    let word =
        if let (Some(first), Some(last)) = (bytes.first_chunk::<4>(), bytes.last_chunk::<4>()) {
            u64::from(u32::from_le_bytes(*first))
                | (u64::from(u32::from_le_bytes(*last)) << (8 * (len - 4)))
        } else if len >= 2 {
            u64::from(bytes[0])
                | (u64::from(bytes[1]) << 8)
                | (u64::from(bytes[len - 1]) << (8 * (len - 1)))
        } else {
            u64::from(bytes[0])
        };
    (word << 8) | len as u64
}

/// Pack a `2..=7` byte piece losslessly into a non-zero `u64` (`len` in low byte, bytes above).
#[inline(always)]
pub(crate) fn pack_short_7(bytes: &[u8]) -> u64 {
    debug_assert!((2..=7).contains(&bytes.len()));
    pack_short_1_to_7(bytes)
}

#[inline(always)]
pub(crate) fn hot_short_index(packed: u64) -> usize {
    // Multiplication mixes the high bytes of the key into the high bits.
    // Index with those bits so even the final byte participates.
    let h = packed.wrapping_mul(0x517c_c1b7_2722_0a95);
    (h >> (64 - HOT_SHORT_SIZE.ilog2())) as usize
}

const MERGE_CACHE_LEN: usize = 512;
/// Skip allocating/zeroing the 12-16 KiB `MergeCache` below 4 KiB so short prompts
/// (<= 4 KiB) keep tiny probe-free stack frames, while 4 KiB+ prompts and 8 KiB parallel
/// chunks retain full multi-token merge caching.
pub(super) const MERGE_CACHE_THRESHOLD: usize = 4_096;
const PAIR_KEYS: usize = 1 << 16;

#[inline(always)]
fn piece_cache_index(piece: &[u8]) -> usize {
    let len = piece.len();
    debug_assert!(len >= 3);
    let prefix = u16::from_le_bytes([piece[0], piece[1]]) as u32;
    let suffix = u16::from_le_bytes([piece[len - 2], piece[len - 1]]) as u32;
    let mid = u32::from(piece[len >> 1]);
    let hash = (((prefix << 16) | suffix) ^ (mid << 8))
        .wrapping_add(len as u32)
        .wrapping_mul(0x9e37_79b9);
    (hash >> (32 - MERGE_CACHE_LEN.ilog2())) as usize
}

/// Reuse expensive piece counts only within the current scan. Each entry
/// borrows a complete piece, so collisions never change a token count.
pub(crate) struct MergeCache<'a, T = usize> {
    entries: [Option<(&'a [u8], T)>; MERGE_CACHE_LEN],
}

impl<'a, T: Copy> MergeCache<'a, T> {
    #[inline]
    pub(crate) fn new() -> Self {
        Self {
            entries: [None; MERGE_CACHE_LEN],
        }
    }

    #[cfg(test)]
    pub(super) fn for_len(input_len: usize) -> Option<Self> {
        (input_len >= MERGE_CACHE_THRESHOLD).then(Self::new)
    }

    /// Invoke `f` with `None` below `MERGE_CACHE_THRESHOLD` (keeping the caller's stack frame
    /// tiny and probe-free) and with a stack-allocated cache inside an out-of-line trampoline
    /// on larger inputs.
    #[inline(always)]
    pub(super) fn with_for_len<R>(input_len: usize, f: impl FnOnce(Option<&mut Self>) -> R) -> R {
        #[inline(never)]
        fn run_cached<'a, T: Copy, R>(f: impl FnOnce(Option<&mut MergeCache<'a, T>>) -> R) -> R {
            let mut cache = MergeCache::new();
            f(Some(&mut cache))
        }
        if input_len < MERGE_CACHE_THRESHOLD {
            f(None)
        } else {
            run_cached(f)
        }
    }

    #[inline]
    pub(super) fn count(&mut self, piece: &'a [u8], merge: impl FnOnce() -> T) -> T {
        let Ok(value) = self.try_count(piece, || Ok::<_, std::convert::Infallible>(merge()));
        value
    }

    /// Read-only probe accepting any slice lifetime (e.g. owned normalized strings reusing
    /// entries populated by zero-copy borrowed segments).
    #[inline]
    pub(super) fn get(&self, piece: &[u8]) -> Option<T> {
        let len = piece.len();
        if len < 3 {
            return None;
        }
        let slot = self.entries[piece_cache_index(piece)];
        slot.and_then(|(prev, count)| (prev == piece).then_some(count))
    }
}

impl<'a> MergeCache<'a, u64> {
    /// Cache two distinct non-zero `u32` counts (`high == false` in low 32 bits, `high == true`
    /// in high 32 bits) for the same `&'a [u8]` slice in a single `u64` cache slot.
    #[inline]
    pub(super) fn count_dual(
        &mut self,
        piece: &'a [u8],
        high: bool,
        merge: impl FnOnce() -> u64,
    ) -> u64 {
        let len = piece.len();
        if len < 3 {
            return merge();
        }
        let idx = piece_cache_index(piece);
        let shift = if high { 32u32 } else { 0u32 };
        if let Some((prev, packed)) = self.entries[idx]
            && prev == piece
        {
            let cached = (packed >> shift) as u32;
            if cached != 0 {
                return u64::from(cached);
            }
            let count = merge();
            if count > 0 && count <= u64::from(u32::MAX) {
                self.entries[idx] = Some((piece, packed | (count << shift)));
            }
            return count;
        }
        let count = merge();
        if count > 0 && count <= u64::from(u32::MAX) {
            self.entries[idx] = Some((piece, count << shift));
        }
        count
    }

    #[inline]
    pub(super) fn get_dual(&self, piece: &[u8], high: bool) -> Option<u64> {
        let packed = self.get(piece)?;
        let cached = (packed >> if high { 32 } else { 0 }) as u32;
        (cached != 0).then_some(u64::from(cached))
    }
}

impl<'a, T: Copy> MergeCache<'a, T> {
    #[inline]
    pub(super) fn try_count<E>(
        &mut self,
        piece: &'a [u8],
        merge: impl FnOnce() -> Result<T, E>,
    ) -> Result<T, E> {
        if piece.len() < 3 {
            return merge();
        }
        let slot = &mut self.entries[piece_cache_index(piece)];
        if let Some((prev, count)) = *slot
            && prev == piece
        {
            return Ok(count);
        }
        let count = merge()?;
        *slot = Some((piece, count));
        Ok(count)
    }
}

/// Per-scan direct-mapped cache of relative token byte lengths for multi-token pieces in
/// `token_spans` (`text.len() >= MERGE_CACHE_THRESHOLD`), capped at 16,384 stored lengths (64 KiB).
pub(super) struct SpanCache<'a> {
    entries: [Option<(&'a [u8], u32, u32)>; MERGE_CACHE_LEN],
    lens: Vec<u32>,
}

const MAX_SPAN_CACHE_LENS: usize = 16_384;

impl<'a> SpanCache<'a> {
    #[inline]
    pub(super) fn new() -> Self {
        Self {
            entries: [None; MERGE_CACHE_LEN],
            lens: Vec::with_capacity(512),
        }
    }

    #[inline(always)]
    pub(super) fn with_for_len<R>(input_len: usize, f: impl FnOnce(Option<&mut Self>) -> R) -> R {
        #[inline(never)]
        fn run_cached<'a, R>(f: impl FnOnce(Option<&mut SpanCache<'a>>) -> R) -> R {
            let mut cache = SpanCache::new();
            f(Some(&mut cache))
        }
        if input_len < MERGE_CACHE_THRESHOLD {
            f(None)
        } else {
            run_cached(f)
        }
    }

    /// Replay cached relative spans for `piece` at `base`, or compute via `merge` and cache
    /// when the emitted ranges contiguously partition `base..base + piece.len()`.
    #[inline]
    pub(super) fn emit(
        &mut self,
        base: usize,
        piece: &'a [u8],
        out: &mut Vec<std::ops::Range<usize>>,
        merge: impl FnOnce(usize, &[u8], &mut Vec<std::ops::Range<usize>>),
    ) {
        let Ok(()) = self.try_emit(base, piece, out, |b, p, o| {
            merge(b, p, o);
            Ok::<_, std::convert::Infallible>(())
        });
    }

    #[inline]
    pub(super) fn try_emit<E>(
        &mut self,
        base: usize,
        piece: &'a [u8],
        out: &mut Vec<std::ops::Range<usize>>,
        merge: impl FnOnce(usize, &[u8], &mut Vec<std::ops::Range<usize>>) -> Result<(), E>,
    ) -> Result<(), E> {
        let len = piece.len();
        if len < 3 {
            return merge(base, piece, out);
        }
        let idx = piece_cache_index(piece);
        if let Some((prev, start, count)) = self.entries[idx]
            && prev == piece
        {
            let s = start as usize;
            let e = s + count as usize;
            let mut cur = base;
            for &tok_len in &self.lens[s..e] {
                let next = cur + tok_len as usize;
                out.push(cur..next);
                cur = next;
            }
            return Ok(());
        }
        let before = out.len();
        merge(base, piece, out)?;
        let emitted = &out[before..];
        if !emitted.is_empty()
            && self.lens.len() + emitted.len() <= MAX_SPAN_CACHE_LENS
            && emitted[0].start == base
            && emitted[emitted.len() - 1].end == base + len
            && emitted.windows(2).all(|w| w[0].end == w[1].start)
        {
            let start = self.lens.len() as u32;
            for r in emitted {
                self.lens.push((r.end - r.start) as u32);
            }
            self.entries[idx] = Some((piece, start, emitted.len() as u32));
        }
        Ok(())
    }
}

/// Compact open-addressed table mapping byte slices in a single flat arena to BPE ranks.
pub(super) struct RankTable {
    arena: Vec<u8>,
    slots: Vec<Slot>,
    mask: usize,
    seed: u64,
    /// Direct-mapped cache of frequent three- to seven-byte single-token pieces.
    hot_short: Box<[u64; HOT_SHORT_SIZE]>,
    /// True when all 256 single bytes are present as valid 1-token entries.
    all_single_bytes: bool,
    max_token_bytes: u16,
    /// Every initial merge probes an adjacent byte pair. A direct index costs
    /// 256 KiB on large tables, so keep small custom vocabularies sparse.
    pairs: Box<[Rank]>,
}

impl RankTable {
    pub(super) fn from_entries<'a>(
        count: usize,
        entries: impl Iterator<Item = (&'a [u8], Rank)>,
    ) -> Result<Self, Error> {
        Self::from_entries_inner(count, entries, false)
    }

    pub(super) fn from_unique_entries<'a>(
        count: usize,
        entries: impl Iterator<Item = (&'a [u8], Rank)>,
    ) -> Result<Self, Error> {
        Self::from_entries_inner(count, entries, true)
    }

    /// Build a [`RankTable`] directly from a contiguous byte `arena` and `(start, end, rank)`
    /// spans, using 16-bucket parallel open addressing when `spans.len() >= 32_768`.
    pub(super) fn from_arena_spans(
        src_arena: &[u8],
        spans: &[(u32, u32, Rank)],
        reject_duplicates: bool,
    ) -> Result<Self, Error> {
        #[cfg(feature = "parallel")]
        if spans.len() >= 32_768 && rayon::current_num_threads() > 1 {
            return Self::from_arena_spans_parallel(src_arena, spans, reject_duplicates);
        }
        Self::from_entries_inner(
            spans.len(),
            spans
                .iter()
                .map(|&(s, e, rank)| (&src_arena[s as usize..e as usize], rank)),
            reject_duplicates,
        )
    }

    #[cfg(feature = "parallel")]
    fn from_arena_spans_parallel(
        src_arena: &[u8],
        spans: &[(u32, u32, Rank)],
        reject_duplicates: bool,
    ) -> Result<Self, Error> {
        use rayon::prelude::*;
        let count = spans.len();
        let cap = count
            .checked_mul(2)
            .and_then(|n| n.max(16).checked_next_power_of_two())
            .ok_or_else(|| Error::Artifact("BPE vocabulary exceeds table capacity".into()))?;
        let mask = cap - 1;
        let seed = random_hash_seed();
        let pair_count = if count >= PAIR_KEYS { PAIR_KEYS } else { 0 };
        const BUCKETS: usize = 16;
        const BUCKET_BITS: u32 = 4;
        let shift = cap.ilog2() - BUCKET_BITS;
        let bucket_cap = cap >> BUCKET_BITS;
        let bucket_mask = bucket_cap - 1;
        let threads = rayon::current_num_threads();
        let chunk_len = (count / (threads * 2).max(1)).max(4_096);

        struct BucketBuf {
            /// `(local_idx, key_or_rel_off, rank_plus_1, len_tag)`
            entries: Vec<(u32, u64, u32, u32)>,
            long_arena: Vec<u8>,
        }
        struct ChunkOut {
            buckets: [BucketBuf; BUCKETS],
            pairs_list: Vec<(u16, Rank)>,
            seen_single: [bool; 256],
            max_token_bytes: u16,
            hot_short: Box<[u64; HOT_SHORT_SIZE]>,
            hot_short_rank: Box<[Rank; HOT_SHORT_SIZE]>,
        }

        let chunks: Result<Vec<ChunkOut>, Error> = spans
            .par_chunks(chunk_len)
            .map(|chunk| {
                let per_b = (chunk.len() / BUCKETS).max(16);
                let mut buckets: [BucketBuf; BUCKETS] = std::array::from_fn(|_| BucketBuf {
                    entries: Vec::with_capacity(per_b),
                    long_arena: Vec::with_capacity(per_b * 3),
                });
                let mut pairs_list =
                    Vec::with_capacity(if pair_count != 0 { chunk.len() / 6 } else { 0 });
                let mut seen_single = [false; 256];
                let mut max_token_bytes = 1u16;
                let mut hot_short = Box::new([0u64; HOT_SHORT_SIZE]);
                let mut hot_short_rank = Box::new([Rank::MAX; HOT_SHORT_SIZE]);

                for &(s, e, rank) in chunk {
                    let bytes = &src_arena[s as usize..e as usize];
                    let len = bytes.len();
                    if reject_duplicates && len == 0 {
                        return Err(Error::Artifact("empty or duplicate ranked token".into()));
                    }
                    if rank == u32::MAX {
                        return Err(Error::Artifact(
                            "BPE rank u32::MAX is reserved as empty-slot sentinel".into(),
                        ));
                    }
                    if len > u16::MAX as usize {
                        return Err(Error::Artifact(
                            "BPE token exceeds 65535-byte length limit".into(),
                        ));
                    }
                    if pair_count != 0
                        && let [a, b] = bytes
                    {
                        pairs_list.push((u16::from_le_bytes([*a, *b]), rank));
                        max_token_bytes = max_token_bytes.max(2);
                        continue;
                    }
                    if len == 1 {
                        seen_single[bytes[0] as usize] = true;
                    } else if (3..=7).contains(&len) && rank < 16_384 {
                        let packed = pack_short_7(bytes);
                        let hs = hot_short_index(packed);
                        if rank < hot_short_rank[hs] {
                            hot_short_rank[hs] = rank;
                            hot_short[hs] = packed;
                        }
                    }
                    max_token_bytes = max_token_bytes.max(len as u16);

                    let (inline_packed, h) = if (1..=8).contains(&len) {
                        let packed = pack_inline_8(bytes);
                        (Some(packed), hash_inline_8(packed, len as u64, seed))
                    } else {
                        (None, hash_bytes(bytes, seed))
                    };
                    let len_tag = pack_slot_len_tag(len, h);
                    let idx = (h as usize) & mask;
                    let b = idx >> shift;
                    let local_idx = (idx & bucket_mask) as u32;
                    let bb = &mut buckets[b];
                    let key_or_rel = if let Some(packed) = inline_packed {
                        packed
                    } else {
                        let rel = u32::try_from(bb.long_arena.len()).map_err(|_| {
                            Error::Artifact("BPE vocabulary arena exceeds 4 GiB".into())
                        })?;
                        bb.long_arena.extend_from_slice(bytes);
                        u64::from(rel)
                    };
                    bb.entries.push((local_idx, key_or_rel, rank + 1, len_tag));
                }

                Ok(ChunkOut {
                    buckets,
                    pairs_list,
                    seen_single,
                    max_token_bytes,
                    hot_short,
                    hot_short_rank,
                })
            })
            .collect();
        let chunks = chunks?;

        let mut pairs = vec![Rank::MAX; pair_count].into_boxed_slice();
        let mut seen_single = [false; 256];
        let mut max_token_bytes = 1u16;
        let mut hot_short = Box::new([0u64; HOT_SHORT_SIZE]);
        let mut hot_short_rank = Box::new([Rank::MAX; HOT_SHORT_SIZE]);
        let mut total_arena = 0usize;
        let mut arena_bases = vec![[0u32; BUCKETS]; chunks.len()];

        for (ci, ch) in chunks.iter().enumerate() {
            max_token_bytes = max_token_bytes.max(ch.max_token_bytes);
            for (dst, &src) in seen_single.iter_mut().zip(ch.seen_single.iter()) {
                *dst |= src;
            }
            for i in 0..HOT_SHORT_SIZE {
                let r = ch.hot_short_rank[i];
                if r < hot_short_rank[i] {
                    hot_short_rank[i] = r;
                    hot_short[i] = ch.hot_short[i];
                }
            }
            if !pairs.is_empty() {
                for &(pk, rank) in &ch.pairs_list {
                    let slot = &mut pairs[pk as usize];
                    if *slot != Rank::MAX {
                        if reject_duplicates {
                            return Err(Error::Artifact("empty or duplicate ranked token".into()));
                        }
                    } else {
                        *slot = rank;
                    }
                }
            }
            for b in 0..BUCKETS {
                arena_bases[ci][b] = u32::try_from(total_arena)
                    .map_err(|_| Error::Artifact("BPE vocabulary arena exceeds 4 GiB".into()))?;
                total_arena += ch.buckets[b].long_arena.len();
            }
        }
        let mut arena = Vec::with_capacity(total_arena);
        for ch in &chunks {
            for bb in &ch.buckets {
                arena.extend_from_slice(&bb.long_arena);
            }
        }

        let mut slots = vec![Slot::EMPTY; cap];
        let arena_ref: &[u8] = &arena;
        type BucketOverflow = Vec<(usize, Slot)>;
        let overflows: Result<Vec<BucketOverflow>, Error> = slots
            .par_chunks_mut(bucket_cap)
            .enumerate()
            .map(|(b, slice)| {
                let mut overflow = Vec::new();
                let next_start = ((b + 1) * bucket_cap) & mask;
                for (ci, ch) in chunks.iter().enumerate() {
                    let base_off = u64::from(arena_bases[ci][b]);
                    for &(local_idx, key_or_rel, rank_plus_1, len_tag) in &ch.buckets[b].entries {
                        let len = (len_tag & 0xFFFF) as usize;
                        let is_inline = (1..=8).contains(&len);
                        let key_or_offset = if is_inline {
                            key_or_rel
                        } else {
                            base_off + key_or_rel
                        };
                        let new_slot = Slot {
                            key_or_offset,
                            rank_plus_1,
                            len_tag,
                        };
                        let mut pos = local_idx as usize;
                        loop {
                            if pos == bucket_cap {
                                overflow.push((next_start, new_slot));
                                break;
                            }
                            let cur = slice[pos];
                            if cur.rank_plus_1 == 0 {
                                slice[pos] = new_slot;
                                break;
                            }
                            if reject_duplicates && cur.len_tag == len_tag {
                                let matched = if is_inline {
                                    cur.key_or_offset == key_or_offset
                                } else {
                                    let s1 = cur.key_or_offset as usize;
                                    let s2 = key_or_offset as usize;
                                    arena_ref[s1..s1 + len] == arena_ref[s2..s2 + len]
                                };
                                if matched {
                                    return Err(Error::Artifact(
                                        "empty or duplicate ranked token".into(),
                                    ));
                                }
                            }
                            pos += 1;
                        }
                    }
                }
                Ok(overflow)
            })
            .collect();
        let overflows = overflows?;

        for ov in overflows {
            for (start_pos, new_slot) in ov {
                let len = (new_slot.len_tag & 0xFFFF) as usize;
                let is_inline = (1..=8).contains(&len);
                let mut pos = start_pos;
                loop {
                    let cur = slots[pos];
                    if cur.rank_plus_1 == 0 {
                        slots[pos] = new_slot;
                        break;
                    }
                    if reject_duplicates && cur.len_tag == new_slot.len_tag {
                        let matched = if is_inline {
                            cur.key_or_offset == new_slot.key_or_offset
                        } else {
                            let s1 = cur.key_or_offset as usize;
                            let s2 = new_slot.key_or_offset as usize;
                            arena[s1..s1 + len] == arena[s2..s2 + len]
                        };
                        if matched {
                            return Err(Error::Artifact("empty or duplicate ranked token".into()));
                        }
                    }
                    pos = (pos + 1) & mask;
                }
            }
        }

        let all_single_bytes = seen_single.iter().all(|&v| v);
        Ok(Self {
            arena,
            slots,
            mask,
            seed,
            hot_short,
            all_single_bytes,
            max_token_bytes,
            pairs,
        })
    }

    fn from_entries_inner<'a>(
        count: usize,
        entries: impl Iterator<Item = (&'a [u8], Rank)>,
        reject_duplicates: bool,
    ) -> Result<Self, Error> {
        let cap = count
            .checked_mul(2)
            .and_then(|n| n.max(16).checked_next_power_of_two())
            .ok_or_else(|| Error::Artifact("BPE vocabulary exceeds table capacity".into()))?;
        let mask = cap - 1;
        let seed = random_hash_seed();
        let mut slots = vec![Slot::EMPTY; cap];
        let mut arena = Vec::with_capacity(count.saturating_mul(2).min(64 * 1024 * 1024));
        let pair_count = if count >= PAIR_KEYS { PAIR_KEYS } else { 0 };
        let mut pairs = vec![Rank::MAX; pair_count].into_boxed_slice();
        let mut seen_single = [false; 256];
        let mut max_token_bytes = 1;
        let mut hot_short = Box::new([0u64; HOT_SHORT_SIZE]);
        let mut hot_short_rank = Box::new([Rank::MAX; HOT_SHORT_SIZE]);

        for (bytes, rank) in entries {
            if reject_duplicates && bytes.is_empty() {
                return Err(Error::Artifact("empty or duplicate ranked token".into()));
            }
            if rank == u32::MAX {
                return Err(Error::Artifact(
                    "BPE rank u32::MAX is reserved as empty-slot sentinel".into(),
                ));
            }
            if bytes.len() > u16::MAX as usize {
                return Err(Error::Artifact(
                    "BPE token exceeds 65535-byte length limit".into(),
                ));
            }
            if !pairs.is_empty()
                && let [a, b] = bytes
            {
                let rank_slot = &mut pairs[u16::from_le_bytes([*a, *b]) as usize];
                if *rank_slot != Rank::MAX {
                    if reject_duplicates {
                        return Err(Error::Artifact("empty or duplicate ranked token".into()));
                    }
                } else {
                    *rank_slot = rank;
                }
                max_token_bytes = max_token_bytes.max(2);
                continue;
            }
            let len = bytes.len();
            if len == 1 {
                seen_single[bytes[0] as usize] = true;
            } else if (3..=7).contains(&len) && rank < 16_384 {
                let packed = pack_short_7(bytes);
                let hs = hot_short_index(packed);
                if rank < hot_short_rank[hs] {
                    hot_short_rank[hs] = rank;
                    hot_short[hs] = packed;
                }
            }
            max_token_bytes = max_token_bytes.max(len as u16);

            let (inline_packed, h) = if (1..=8).contains(&len) {
                let packed = pack_inline_8(bytes);
                (Some(packed), hash_inline_8(packed, len as u64, seed))
            } else {
                (None, hash_bytes(bytes, seed))
            };
            let len_tag = pack_slot_len_tag(len, h);
            let mut idx = (h as usize) & mask;
            loop {
                let slot = slots[idx];
                if slot.rank_plus_1 == 0 {
                    let key_or_offset = if let Some(packed) = inline_packed {
                        packed
                    } else {
                        let offset = u32::try_from(arena.len()).map_err(|_| {
                            Error::Artifact("BPE vocabulary arena exceeds 4 GiB".into())
                        })?;
                        arena.extend_from_slice(bytes);
                        u64::from(offset)
                    };
                    slots[idx] = Slot {
                        key_or_offset,
                        rank_plus_1: rank + 1,
                        len_tag,
                    };
                    break;
                }
                if reject_duplicates && slot.len_tag == len_tag {
                    let matched = if let Some(packed) = inline_packed {
                        slot.key_or_offset == packed
                    } else {
                        let start = slot.key_or_offset as usize;
                        &arena[start..start + len] == bytes
                    };
                    if matched {
                        return Err(Error::Artifact("empty or duplicate ranked token".into()));
                    }
                }
                idx = (idx + 1) & mask;
            }
        }

        let all_single_bytes = seen_single.iter().all(|&v| v);

        Ok(Self {
            arena,
            slots,
            mask,
            seed,
            hot_short,
            all_single_bytes,
            max_token_bytes,
            pairs,
        })
    }

    #[inline(always)]
    fn get_inline_8(&self, packed: u64, len: usize) -> Option<Rank> {
        let h = hash_inline_8(packed, len as u64, self.seed);
        let len_tag = pack_slot_len_tag(len, h);
        let mut idx = (h as usize) & self.mask;
        loop {
            let slot = self.slots[idx];
            if slot.rank_plus_1 == 0 {
                return None;
            }
            if slot.key_or_offset == packed && slot.len_tag == len_tag {
                return Some(slot.rank_plus_1 - 1);
            }
            idx = (idx + 1) & self.mask;
        }
    }

    #[inline(always)]
    pub(super) fn all_single_bytes(&self) -> bool {
        self.all_single_bytes
    }

    #[inline(always)]
    pub(super) fn is_single_token_fast(&self, bytes: &[u8]) -> bool {
        let len = bytes.len();
        if len == 1 && self.all_single_bytes {
            return true;
        }
        if len == 2 {
            return self.get(bytes).is_some();
        }
        if (3..=8).contains(&len) {
            let packed = pack_inline_8(bytes);
            if len <= 7 {
                let hot_key = (packed << 8) | len as u64;
                if self.hot_short[hot_short_index(hot_key)] == hot_key {
                    return true;
                }
            }
            return self.get_inline_8(packed, len).is_some();
        }
        self.get(bytes).is_some()
    }

    #[inline]
    pub(super) fn get(&self, bytes: &[u8]) -> Option<Rank> {
        if let [a, b] = bytes
            && let Some(&rank) = self.pairs.get(u16::from_le_bytes([*a, *b]) as usize)
        {
            return (rank != Rank::MAX).then_some(rank);
        }
        let len = bytes.len();
        if len > self.max_token_bytes as usize {
            return None;
        }
        if (1..=8).contains(&len) {
            return self.get_inline_8(pack_inline_8(bytes), len);
        }
        let h = hash_bytes(bytes, self.seed);
        let len_tag = pack_slot_len_tag(len, h);
        let mut idx = (h as usize) & self.mask;
        loop {
            let slot = self.slots[idx];
            if slot.rank_plus_1 == 0 {
                return None;
            }
            if slot.len_tag == len_tag {
                let start = slot.key_or_offset as usize;
                if &self.arena[start..start + len] == bytes {
                    return Some(slot.rank_plus_1 - 1);
                }
            }
            idx = (idx + 1) & self.mask;
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DigitMode {
    Single,
    UpTo3,
    RightGroup3,
    Unlimited,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum WordMarkMode {
    /// Words match `\p{L}+` only; punctuation excludes `\p{L}\p{N}`.
    None,
    /// Words match `[\p{L}\p{M}]+`; punctuation excludes `\p{L}\p{M}\p{N}` (Qwen 4).
    MarksBoth,
    /// Words match `(?:\p{L}|\p{M}|\u200C|\u200D)+`; punctuation excludes `\p{L}\p{N}` (K2-Horizon).
    MarksAndJoinersWordOnly,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum AsciiFastPath {
    None,
    /// o200k-style split-case word rules (OpenAI o200k, Inkling H200K, Mistral Tekken, Kimi).
    SplitCase {
        contractions: bool,
        digits: DigitMode,
        slash_after_punct: bool,
        split_han: bool,
    },
    /// cl100k-style leading-contraction word rules (OpenAI cl100k, Qwen, Llama 3/4, Ling, K2, MiniCPM5).
    LeadingContraction {
        digits: DigitMode,
        eof_ws_first: bool,
        marks: WordMarkMode,
    },
    /// These splits can leave unmatched runs between words or symbols.
    Gapped(GapPattern),
    /// Standard GPT-2 ByteLevel `use_regex=true` pattern (Cohere Aya/Command-A, Whisper, Granite).
    Gpt2ByteLevel,
    /// EXAONE-4.5 / K-EXAONE space-bridged word regex (`(?:\p{L}\p{M}*(?: \p{L}\p{M}*)*)+`).
    Exaone45,
    /// Motif-3 space-bridged split-case word regex.
    Motif3,
}

impl AsciiFastPath {
    /// True when the pattern isolates `\n` transitions (`\s*[\r\n]+`), making cuts right after
    /// `\n` (before ASCII non-whitespace non-`/`) mathematically zero-crossing. Excludes
    /// `Gpt2ByteLevel`, whose `\s+(?!\S)|\s+` lookahead splits `\n\n` differently at EOF.
    #[inline]
    pub(crate) fn is_nl_safe(self) -> bool {
        !matches!(self, Self::None | Self::Gpt2ByteLevel)
    }

    /// True when single ASCII spaces never bridge adjacent word tokens (safe for inline space cuts).
    #[inline]
    pub(crate) fn is_inline_safe(self) -> bool {
        matches!(
            self,
            Self::SplitCase { .. } | Self::LeadingContraction { .. } | Self::Gapped(_)
        )
    }
}

/// Core BPE tokenizer with exact OpenAI `tiktoken` merge semantics.
pub(crate) struct CoreBPE {
    table: RankTable,
    pattern: String,
    regex: OnceLock<Regex>,
    special_literals: Vec<String>,
    special_matcher: OnceLock<aho_corasick::AhoCorasick>,
    fast_ascii: AsciiFastPath,
}

impl CoreBPE {
    #[inline]
    fn regex(&self) -> &Regex {
        self.regex
            .get_or_init(|| compile_bounded_fancy_regex(&self.pattern).expect("validated pattern"))
    }

    pub(crate) fn detect_fast_path(pattern: &str) -> AsciiFastPath {
        match pattern {
            O200K_BASE_PAT_STR => AsciiFastPath::SplitCase {
                contractions: true,
                digits: DigitMode::UpTo3,
                slash_after_punct: true,
                split_han: false,
            },
            KIMI_PAT_STR => AsciiFastPath::SplitCase {
                contractions: true,
                digits: DigitMode::UpTo3,
                slash_after_punct: false,
                split_han: true,
            },
            TEKKEN_V7_PAT_STR => AsciiFastPath::SplitCase {
                contractions: false,
                digits: DigitMode::Single,
                slash_after_punct: true,
                split_han: false,
            },
            TEKKEN_LARGE4_PAT_STR => AsciiFastPath::SplitCase {
                contractions: false,
                digits: DigitMode::RightGroup3,
                slash_after_punct: true,
                split_han: false,
            },
            CL100K_BASE_PAT_STR => AsciiFastPath::LeadingContraction {
                digits: DigitMode::UpTo3,
                eof_ws_first: true,
                marks: WordMarkMode::None,
            },
            LLAMA3_PAT_STR => AsciiFastPath::LeadingContraction {
                digits: DigitMode::UpTo3,
                eof_ws_first: false,
                marks: WordMarkMode::None,
            },
            QWEN_7B_PAT_STR | LING_PAT_STR => AsciiFastPath::LeadingContraction {
                digits: DigitMode::Single,
                eof_ws_first: false,
                marks: WordMarkMode::None,
            },
            QWEN_4_PAT_STR => AsciiFastPath::LeadingContraction {
                digits: DigitMode::Single,
                eof_ws_first: false,
                marks: WordMarkMode::MarksBoth,
            },
            K2_HORIZON_PAT_STR => AsciiFastPath::LeadingContraction {
                digits: DigitMode::UpTo3,
                eof_ws_first: false,
                marks: WordMarkMode::MarksAndJoinersWordOnly,
            },
            MINICPM5_PAT_STR => AsciiFastPath::LeadingContraction {
                digits: DigitMode::Unlimited,
                eof_ws_first: false,
                marks: WordMarkMode::None,
            },
            DEEPSEEK_STAGE2_PAT_STR | DEEPSEEK_STAGE2_LITERAL_PAT_STR => {
                AsciiFastPath::Gapped(GapPattern::DeepSeek)
            }
            FLINT_STAGE2_PAT_STR => AsciiFastPath::Gapped(GapPattern::Flint),
            GPT2_BYTELEVEL_PAT_STR => AsciiFastPath::Gpt2ByteLevel,
            EXAONE_4_5_PAT_STR => AsciiFastPath::Exaone45,
            MOTIF_3_PAT_STR => AsciiFastPath::Motif3,
            _ => AsciiFastPath::None,
        }
    }

    pub(crate) fn new(
        ranks: std::collections::HashMap<Vec<u8>, Rank>,
        specials: std::collections::HashMap<String, Rank>,
        pattern: &str,
    ) -> Result<Self, Error> {
        let fast_ascii = Self::detect_fast_path(pattern);
        let regex = OnceLock::new();
        // Custom/unknown patterns must still be validated eagerly at load time; verified built-in
        // fast-path patterns compile `fancy_regex` lazily only if a rare fallback is hit.
        if matches!(fast_ascii, AsciiFastPath::None) {
            let compiled = compile_bounded_fancy_regex(pattern)?;
            let _ = regex.set(compiled);
        }
        let special_literals = collect_special_literals(&specials);
        let table =
            RankTable::from_entries(ranks.len(), ranks.iter().map(|(k, &v)| (k.as_slice(), v)))?;
        Ok(Self {
            table,
            pattern: pattern.to_owned(),
            regex,
            special_literals,
            special_matcher: OnceLock::new(),
            fast_ascii,
        })
    }

    pub(crate) fn from_unique_arena_spans(
        arena: &[u8],
        spans: &[(u32, u32, Rank)],
        specials: std::collections::HashMap<String, Rank>,
        pattern: &str,
    ) -> Result<Self, Error> {
        let fast_ascii = Self::detect_fast_path(pattern);
        let regex = OnceLock::new();
        if matches!(fast_ascii, AsciiFastPath::None) {
            let compiled = compile_bounded_fancy_regex(pattern)?;
            let _ = regex.set(compiled);
        }
        let special_literals = collect_special_literals(&specials);
        let table = RankTable::from_arena_spans(arena, spans, true)?;
        Ok(Self {
            table,
            pattern: pattern.to_owned(),
            regex,
            special_literals,
            special_matcher: OnceLock::new(),
            fast_ascii,
        })
    }

    #[cfg(any(
        feature = "bundled-openai",
        all(
            target_arch = "wasm32",
            feature = "wasm-slim",
            not(feature = "bundled-openai")
        )
    ))]
    fn from_zstd_bin(
        compressed: &[u8],
        specials: &[(&str, Rank)],
        pattern: &str,
    ) -> Result<Self, Error> {
        use std::io::Read;
        let mut raw = Vec::new();
        ruzstd::decoding::StreamingDecoder::new(compressed)
            .map_err(|e| Error::Artifact(e.to_string()))?
            .read_to_end(&mut raw)?;
        if raw.len() < 4 {
            return Err(Error::Artifact("truncated bundled BPE table".into()));
        }
        let count = u32::from_le_bytes(raw[0..4].try_into().unwrap()) as usize;
        let mut spans: Vec<(u32, u32, Rank)> = Vec::with_capacity(count);
        let mut pos = 4usize;
        for rank in 0..count {
            if pos + 2 > raw.len() {
                return Err(Error::Artifact("truncated bundled BPE entry".into()));
            }
            let len = u16::from_le_bytes(raw[pos..pos + 2].try_into().unwrap()) as usize;
            pos += 2;
            if pos + len > raw.len() {
                return Err(Error::Artifact("truncated bundled BPE bytes".into()));
            }
            spans.push((pos as u32, (pos + len) as u32, rank as Rank));
            pos += len;
        }
        let fast_ascii = Self::detect_fast_path(pattern);
        let regex = OnceLock::new();
        if matches!(fast_ascii, AsciiFastPath::None) {
            let compiled = compile_bounded_fancy_regex(pattern)?;
            let _ = regex.set(compiled);
        }
        let special_literals: Vec<String> = specials
            .iter()
            .filter(|&&(k, _)| !k.is_empty())
            .map(|&(k, _)| k.to_owned())
            .collect();
        let table = RankTable::from_arena_spans(&raw, &spans, false)?;
        Ok(Self {
            table,
            pattern: pattern.to_owned(),
            regex,
            special_literals,
            special_matcher: OnceLock::new(),
            fast_ascii,
        })
    }

    #[inline]
    pub(crate) fn is_nl_safe(&self) -> bool {
        self.fast_ascii.is_nl_safe()
    }

    #[inline]
    pub(crate) fn is_inline_safe(&self) -> bool {
        matches!(
            self.fast_ascii,
            AsciiFastPath::SplitCase { .. } | AsciiFastPath::LeadingContraction { .. }
        )
    }

    /// Count ordinary text tokens (ignoring special tokens) with zero heap allocations on hot paths.
    pub(crate) fn count_ordinary(&self, text: &str) -> usize {
        if text.is_empty() {
            return 0;
        }
        #[cfg(feature = "parallel")]
        // Permit two 32 KiB chunks even inside DashScope's 100k scalar windows.
        if (self.fast_ascii.is_nl_safe() || self.fast_ascii == AsciiFastPath::Gpt2ByteLevel)
            && let Some(_permit) = crate::backends::split_permit(text.len())
        {
            use rayon::prelude::*;
            let splits = if self.fast_ascii == AsciiFastPath::Gpt2ByteLevel {
                find_constrained_bpe_splits(
                    text,
                    crate::backends::PARALLEL_MIN_CHUNK_BYTES,
                    true,
                    true,
                    false,
                )
            } else {
                find_safe_bpe_splits(
                    text,
                    crate::backends::PARALLEL_MIN_CHUNK_BYTES,
                    self.is_inline_safe(),
                )
            };
            if splits.len() >= 3 {
                return (0..splits.len() - 1)
                    .into_par_iter()
                    .map(|i| self.count_ordinary_serial(&text[splits[i]..splits[i + 1]]))
                    .sum();
            }
        }
        self.count_ordinary_serial(text)
    }

    pub(crate) fn count_ordinary_serial(&self, text: &str) -> usize {
        if text.is_empty() {
            return 0;
        }
        MergeCache::with_for_len(text.len(), |cache| {
            self.count_ordinary_with_opt_cache(text, cache)
        })
    }

    /// Count ordinary text reusing a caller-owned `MergeCache` across multiple segments
    /// (e.g. `estimate_sampled` windows sharing the same document buffer).
    pub(crate) fn count_ordinary_with_cache<'a>(
        &self,
        text: &'a str,
        cache: &mut MergeCache<'a>,
    ) -> usize {
        if text.is_empty() {
            return 0;
        }
        self.count_ordinary_with_opt_cache(text, Some(cache))
    }

    fn count_ordinary_with_opt_cache<'a>(
        &self,
        text: &'a str,
        mut cache: Option<&mut MergeCache<'a>>,
    ) -> usize {
        // Dispatch once per call; the hottest OpenAI configurations get monomorphized
        // scanners with their pattern flags folded in as compile-time constants.
        const SIMD_NONE: u8 = 0;
        const SIMD_SPLIT: u8 = 1;
        const SIMD_LEADING: u8 = 2;
        const SIMD_GPT2: u8 = 3;
        match self.fast_ascii {
            AsciiFastPath::SplitCase {
                contractions: true,
                digits: DigitMode::UpTo3,
                slash_after_punct: true,
                split_han: false,
            } => {
                return self.count_scanned_with_cache::<SIMD_SPLIT, _>(
                    text,
                    o200k_ascii_next_safe,
                    cache,
                );
            }
            AsciiFastPath::SplitCase {
                contractions,
                digits,
                slash_after_punct,
                ..
            } => {
                return self.count_scanned_with_cache::<SIMD_SPLIT, _>(
                    text,
                    |s, p| {
                        split_case_ascii_next_safe(s, p, contractions, digits, slash_after_punct)
                    },
                    cache,
                );
            }
            AsciiFastPath::LeadingContraction {
                digits: DigitMode::UpTo3,
                eof_ws_first: true,
                ..
            } => {
                return self.count_scanned_with_cache::<SIMD_LEADING, _>(
                    text,
                    |s, p| leading_contraction_ascii_next_safe(s, p, DigitMode::UpTo3, true),
                    cache,
                );
            }
            AsciiFastPath::LeadingContraction {
                digits: DigitMode::Single,
                eof_ws_first: false,
                ..
            } => {
                return self.count_scanned_with_cache::<SIMD_LEADING, _>(
                    text,
                    |s, p| leading_contraction_ascii_next_safe(s, p, DigitMode::Single, false),
                    cache,
                );
            }
            AsciiFastPath::LeadingContraction {
                digits,
                eof_ws_first,
                ..
            } => {
                return self.count_scanned_with_cache::<SIMD_LEADING, _>(
                    text,
                    |s, p| leading_contraction_ascii_next_safe(s, p, digits, eof_ws_first),
                    cache,
                );
            }
            AsciiFastPath::Gapped(pattern) => {
                let mut total = 0;
                pattern.visit(text, false, |start, end| {
                    total +=
                        self.count_piece_cached(&text.as_bytes()[start..end], cache.as_deref_mut());
                    true
                });
                return total;
            }
            AsciiFastPath::Gpt2ByteLevel => {
                return self.count_scanned_with_cache::<SIMD_GPT2, _>(
                    text,
                    gpt2_bytelevel_ascii_next_safe,
                    cache,
                );
            }
            AsciiFastPath::Exaone45 => {
                return self.count_scanned_with_cache::<SIMD_NONE, _>(
                    text,
                    exaone45_ascii_next_safe,
                    cache,
                );
            }
            AsciiFastPath::Motif3 => {
                return self.count_scanned_with_cache::<SIMD_NONE, _>(
                    text,
                    motif3_ascii_next_safe,
                    cache,
                );
            }
            AsciiFastPath::None => {}
        }
        let bytes = text.as_bytes();
        let mut pos = 0usize;
        let mut total = 0usize;
        let mut backtrack_errors = 0usize;
        while pos < bytes.len() {
            if backtrack_errors >= MAX_REGEX_BACKTRACK_ERRORS {
                let end = text.floor_char_boundary((pos + 256).min(bytes.len()));
                let next = if end > pos {
                    end
                } else {
                    text.ceil_char_boundary(pos + 1)
                };
                total += self.count_piece(&bytes[pos..next]);
                pos = next;
                continue;
            }
            match self.regex().find_from_pos(text, pos) {
                Ok(Some(m)) => {
                    let start = m.start();
                    let end = m.end();
                    if end > start {
                        total += self.count_piece(&bytes[start..end]);
                        pos = end;
                    } else {
                        pos = text.ceil_char_boundary(start.max(pos) + 1);
                    }
                }
                Ok(None) => break,
                Err(_) => {
                    // Never silently truncate or spin O(N * backtrack_limit) on pathological regexes.
                    backtrack_errors += 1;
                    let next = text.ceil_char_boundary(pos + 1);
                    total += self.count_piece(&bytes[pos..next]);
                    pos = next;
                }
            }
        }
        total
    }

    /// Count tokens in a single pre-tokenized byte piece without re-running pre-tokenization.
    #[inline(always)]
    pub(crate) fn count_piece(&self, piece: &[u8]) -> usize {
        self.count_piece_cached(piece, None)
    }

    #[inline(always)]
    pub(crate) fn count_piece_cached<'a>(
        &self,
        piece: &'a [u8],
        cache: Option<&mut MergeCache<'a>>,
    ) -> usize {
        if piece.is_empty() {
            0
        } else if self.table.is_single_token_fast(piece) {
            1
        } else if piece.len() <= 2 {
            // The only possible merge for two bytes just missed the rank lookup.
            piece.len()
        } else if piece.len() == 3 {
            // Short-circuit 3-byte misses before touching `MergeCache` (same 2-pair check as `merge_count`).
            if self.table.get(&piece[..2]).is_some() || self.table.get(&piece[1..]).is_some() {
                2
            } else {
                3
            }
        } else if let Some(cache) = cache {
            cache.count(piece, || self.merge_count(piece))
        } else {
            self.merge_count(piece)
        }
    }

    /// Fast-path loop: scan verified ASCII pieces inline, then pure-Rust UTF-8 scanner,
    /// falling back to `fancy_regex` only for specialized patterns (e.g. Kimi Han).
    #[inline(always)]
    fn count_scanned_with_cache<'a, const SIMD_KIND: u8, F: Fn(&[u8], usize) -> Option<usize>>(
        &self,
        text: &'a str,
        scan: F,
        mut cache: Option<&mut MergeCache<'a>>,
    ) -> usize {
        let bytes = text.as_bytes();
        let right_group3 = matches!(
            self.fast_ascii,
            AsciiFastPath::SplitCase {
                digits: DigitMode::RightGroup3,
                ..
            }
        );
        let level = super::simd_scan::SimdLevel::detect_if(bytes.len() >= 64);
        let mut digit_run_end = 0usize;
        let mut pos = 0usize;
        let mut total = 0usize;
        let mut backtrack_errors = 0usize;
        let mut simd_resume = 0usize;
        while pos < bytes.len() {
            if SIMD_KIND != 0
                && level.is_active()
                && pos >= simd_resume
                && pos >= digit_run_end
                && bytes[pos] < 0x80
                && pos + 64 <= bytes.len()
            {
                use super::simd_scan::{
                    BlockOutcome, SimdEmit, scan_gpt2_block64, scan_leading_contraction_block64,
                    scan_split_case_block64, skip_non_ascii_run,
                };
                let outcome = match SIMD_KIND {
                    1 => match self.fast_ascii {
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
                                total +=
                                    self.count_piece_cached(&bytes[s..e], cache.as_deref_mut());
                                true
                            },
                        ),
                        _ => BlockOutcome::TooShort,
                    },
                    2 => match self.fast_ascii {
                        AsciiFastPath::LeadingContraction { digits, .. } => {
                            let batch_single_digits =
                                digits == DigitMode::Single && self.table.all_single_bytes();
                            scan_leading_contraction_block64(
                                level,
                                bytes,
                                pos,
                                digits,
                                batch_single_digits,
                                |ev| {
                                    match ev {
                                        SimdEmit::Piece(s, e) => {
                                            total += self.count_piece_cached(
                                                &bytes[s..e],
                                                cache.as_deref_mut(),
                                            );
                                        }
                                        SimdEmit::DigitRun(s, e) => total += e - s,
                                    }
                                    true
                                },
                            )
                        }
                        _ => BlockOutcome::TooShort,
                    },
                    3 => scan_gpt2_block64(level, bytes, pos, false, |ev| {
                        if let SimdEmit::Piece(s, e) = ev {
                            total += self.count_piece_cached(&bytes[s..e], cache.as_deref_mut());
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
            let end = if right_group3
                && let Some(e) = scan_right_group3_cached(text, pos, &mut digit_run_end)
            {
                e
            } else {
                match scan(bytes, pos).or_else(|| scan_utf8_fast_path(self.fast_ascii, text, pos)) {
                    Some(end) => end,
                    None if backtrack_errors >= MAX_REGEX_BACKTRACK_ERRORS => {
                        text.ceil_char_boundary(pos + 1)
                    }
                    None => match self.regex().find_from_pos(text, pos) {
                        Ok(Some(m)) => {
                            if m.start() > pos {
                                pos = m.start();
                            }
                            m.end()
                        }
                        Ok(None) => break,
                        Err(_) => {
                            backtrack_errors += 1;
                            text.ceil_char_boundary(pos + 1)
                        }
                    },
                }
            };
            if end > pos {
                total += self.count_piece_cached(&bytes[pos..end], cache.as_deref_mut());
                pos = end;
            } else {
                // Empty regex matches must still advance by one scalar.
                pos = text.ceil_char_boundary(pos + 1);
            }
        }
        total
    }

    /// Only these pretokenizers partition the entire string into nonempty
    /// pieces. Custom regexes and gapped splits can skip bytes.
    #[inline]
    pub(crate) fn covers_all_bytes(&self) -> bool {
        matches!(
            self.fast_ascii,
            AsciiFastPath::SplitCase { .. }
                | AsciiFastPath::LeadingContraction { .. }
                | AsciiFastPath::Gpt2ByteLevel
                | AsciiFastPath::Exaone45
                | AsciiFastPath::Motif3
        )
    }

    /// Includes single-byte fallback. Registered markers are handled separately.
    pub(crate) fn max_ordinary_token_bytes(&self) -> u64 {
        self.table.max_token_bytes.into()
    }

    #[inline]
    pub(crate) fn has_special_tokens(&self) -> bool {
        !self.special_literals.is_empty()
    }

    #[inline]
    pub(super) fn special_matcher(&self) -> Option<&aho_corasick::AhoCorasick> {
        if self.special_literals.is_empty() {
            return None;
        }
        Some(self.special_matcher.get_or_init(|| {
            aho_corasick::AhoCorasick::builder()
                .match_kind(aho_corasick::MatchKind::LeftmostLongest)
                .build(&self.special_literals)
                .expect("non-empty special literals")
        }))
    }

    /// Count text tokens while recognizing registered special tokens as single tokens,
    /// delegating non-special segments to `count_ordinary_seg`.
    pub(crate) fn count_with_special_tokens_using(
        &self,
        text: &str,
        mut count_ordinary_seg: impl FnMut(&str) -> Result<u64, Error>,
    ) -> Result<u64, Error> {
        let Some(ac) = self.special_matcher() else {
            return count_ordinary_seg(text);
        };
        let mut total = 0u64;
        let mut last = 0usize;
        for m in ac.find_iter(text) {
            if m.start() > last {
                total += count_ordinary_seg(&text[last..m.start()])?;
            }
            total += 1;
            last = m.end();
        }
        if last < text.len() {
            total += count_ordinary_seg(&text[last..])?;
        }
        Ok(total)
    }

    /// Count text tokens while recognizing registered special tokens as single tokens.
    pub(crate) fn count_with_special_tokens(&self, text: &str) -> usize {
        let Some(ac) = self.special_matcher() else {
            return self.count_ordinary(text);
        };
        self.count_matching(text, ac)
    }

    /// tiktoken 0.14.0, tiktoken_ext/openai_public.py::o200k_harmony.
    /// Both spellings at 200018 are intentional. Build only on explicit AllowAll.
    pub(crate) fn count_with_harmony_tokens(&self, text: &str) -> usize {
        static HARMONY: LazyLock<aho_corasick::AhoCorasick> = LazyLock::new(|| {
            let base = O200K_SPECIALS.iter().map(|&(literal, _)| literal);
            let named = [
                "<|startoftext|>",
                "<|return|>",
                "<|constrain|>",
                "<|channel|>",
                "<|start|>",
                "<|end|>",
                "<|message|>",
                "<|call|>",
            ];
            let reserved = [200_000, 200_001, 200_004, 200_009, 200_010, 200_011]
                .into_iter()
                .chain(200_013..201_088)
                .map(|i| format!("<|reserved_{i}|>"));
            aho_corasick::AhoCorasick::new(base.chain(named).map(str::to_owned).chain(reserved))
                .expect("fixed Harmony special tokens")
        });
        self.count_matching(text, &HARMONY)
    }

    fn count_matching(&self, text: &str, ac: &aho_corasick::AhoCorasick) -> usize {
        let mut total = 0usize;
        let mut last = 0usize;
        for m in ac.find_iter(text) {
            if m.start() > last {
                total += self.count_ordinary(&text[last..m.start()]);
            }
            total += 1;
            last = m.end();
        }
        if last < text.len() {
            total += self.count_ordinary(&text[last..]);
        }
        total
    }

    /// Push exact token byte spans for a single pre-tokenized piece (`base..base+piece.len()`).
    #[inline]
    pub(crate) fn push_piece_spans(
        &self,
        base: usize,
        piece: &[u8],
        out: &mut Vec<std::ops::Range<usize>>,
    ) {
        if piece.is_empty() {
            return;
        }
        if self.table.is_single_token_fast(piece) {
            out.push(base..base + piece.len());
        } else {
            self.merge_spans(base, piece, out);
        }
    }

    /// Return contiguous UTF-8 byte ranges for every ordinary token in `text`.
    /// Note: multi-byte UTF-8 characters split across byte-fallback tokens produce
    /// byte ranges whose endpoints may lie inside a UTF-8 sequence, preserving
    /// `spans.len() == count_ordinary(text)`.
    pub(crate) fn token_spans(&self, text: &str) -> Vec<std::ops::Range<usize>> {
        if text.is_empty() {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(text.len() / 3 + 4);
        self.token_spans_into(text, &mut out);
        out
    }

    pub(crate) fn token_spans_into(&self, text: &str, out: &mut Vec<std::ops::Range<usize>>) {
        self.token_spans_with_base(text, 0, out);
    }

    pub(crate) fn token_spans_with_base(
        &self,
        text: &str,
        base: usize,
        out: &mut Vec<std::ops::Range<usize>>,
    ) {
        out.clear();
        if text.is_empty() {
            return;
        }
        let bytes = text.as_bytes();
        SpanCache::with_for_len(bytes.len(), |mut cache| {
            self.for_each_piece(text, |start, end| {
                let piece = &bytes[start..end];
                if self.table.is_single_token_fast(piece) {
                    out.push(base + start..base + end);
                } else if let Some(c) = cache.as_deref_mut() {
                    c.emit(base + start, piece, out, |b, p, o| {
                        self.merge_spans(b, p, o)
                    });
                } else {
                    self.merge_spans(base + start, piece, out);
                }
                true
            });
        });
    }

    /// Single-pass prefix hint for `budget` tokens: stops scanning as soon as cumulative
    /// tokens exceed `budget`, returning a valid UTF-8 byte boundary near the exact cut.
    pub(crate) fn budget_prefix_hint(&self, text: &str, budget: u64) -> crate::PrefixHint {
        if text.is_empty() {
            return crate::PrefixHint::Fits(0);
        }
        if budget == 0 && self.covers_all_bytes() {
            return crate::PrefixHint::Exceeded {
                cut: 0,
                tokens_at_cut: Some(0),
            };
        }
        let mut tokens = 0u64;
        let mut cut = text.len();
        let mut outcome = 0u8; // 0 = fits, 1 = exceeded, 2 = aborted
        self.for_each_piece(text, |start, end| {
            let piece = &text.as_bytes()[start..end];
            let rem = budget - tokens;
            // A short prefix can cost more than the completed piece. Abort
            // only if even the longest token could not cover these bytes
            // within the remaining budget (e.g. 128 spaces per GPT token).
            let max_eager = rem
                .saturating_mul(self.max_ordinary_token_bytes())
                .max(4096);
            if piece.len() as u64 > max_eager {
                outcome = 2;
                cut = start;
                return false;
            }
            if self.table.is_single_token_fast(piece) {
                if tokens < budget {
                    tokens += 1;
                    return true;
                }
                outcome = 1;
                cut = start;
                return false;
            }
            if piece.len() >= 63 {
                // Merge large pieces at most once instead of calling merge_count + merge_parts_vec.
                let parts = self.merge_parts_vec(piece);
                let piece_tokens = (parts.len() - 1) as u64;
                if tokens + piece_tokens <= budget {
                    tokens += piece_tokens;
                    true
                } else {
                    outcome = 1;
                    let need = rem as usize;
                    cut = if need == 0 {
                        start
                    } else {
                        let byte_off = parts.get(need).map_or(0, |&(off, _)| off);
                        text.floor_char_boundary(start + byte_off)
                    };
                    false
                }
            } else {
                let piece_tokens = self.merge_count(piece) as u64;
                if tokens + piece_tokens <= budget {
                    tokens += piece_tokens;
                    true
                } else {
                    outcome = 1;
                    let need = rem as usize;
                    if need == 0 {
                        cut = start;
                    } else {
                        let parts = self.merge_parts_vec(piece);
                        let byte_off = parts.get(need).map_or(0, |&(off, _)| off);
                        cut = text.floor_char_boundary(start + byte_off);
                    }
                    false
                }
            }
        });
        match outcome {
            0 => crate::PrefixHint::Fits(tokens),
            1 => crate::PrefixHint::Exceeded {
                cut,
                tokens_at_cut: None,
            },
            _ => crate::PrefixHint::Aborted {
                cut,
                tokens_at_cut: None,
            },
        }
    }

    pub(crate) fn for_each_piece(&self, text: &str, mut f: impl FnMut(usize, usize) -> bool) {
        const SIMD_NONE: u8 = 0;
        const SIMD_SPLIT: u8 = 1;
        const SIMD_LEADING: u8 = 2;
        const SIMD_GPT2: u8 = 3;
        match self.fast_ascii {
            AsciiFastPath::SplitCase {
                contractions: true,
                digits: DigitMode::UpTo3,
                slash_after_punct: true,
                split_han: false,
            } => self.for_each_scanned::<SIMD_SPLIT, _>(text, o200k_ascii_next_safe, f),
            AsciiFastPath::SplitCase {
                contractions,
                digits,
                slash_after_punct,
                ..
            } => self.for_each_scanned::<SIMD_SPLIT, _>(
                text,
                |s, p| split_case_ascii_next_safe(s, p, contractions, digits, slash_after_punct),
                f,
            ),
            AsciiFastPath::LeadingContraction {
                digits: DigitMode::UpTo3,
                eof_ws_first: true,
                ..
            } => self.for_each_scanned::<SIMD_LEADING, _>(
                text,
                |s, p| leading_contraction_ascii_next_safe(s, p, DigitMode::UpTo3, true),
                f,
            ),
            AsciiFastPath::LeadingContraction {
                digits,
                eof_ws_first,
                ..
            } => self.for_each_scanned::<SIMD_LEADING, _>(
                text,
                |s, p| leading_contraction_ascii_next_safe(s, p, digits, eof_ws_first),
                f,
            ),
            AsciiFastPath::Gapped(pattern) => {
                pattern.visit(text, false, f);
            }
            AsciiFastPath::Gpt2ByteLevel => {
                self.for_each_scanned::<SIMD_GPT2, _>(text, gpt2_bytelevel_ascii_next_safe, f)
            }
            AsciiFastPath::Exaone45 => {
                self.for_each_scanned::<SIMD_NONE, _>(text, exaone45_ascii_next_safe, f)
            }
            AsciiFastPath::Motif3 => {
                self.for_each_scanned::<SIMD_NONE, _>(text, motif3_ascii_next_safe, f)
            }
            AsciiFastPath::None => {
                let bytes = text.as_bytes();
                let mut pos = 0usize;
                let mut backtrack_errors = 0usize;
                while pos < bytes.len() {
                    if backtrack_errors >= MAX_REGEX_BACKTRACK_ERRORS {
                        let end = text.floor_char_boundary((pos + 256).min(bytes.len()));
                        let next = if end > pos {
                            end
                        } else {
                            text.ceil_char_boundary(pos + 1)
                        };
                        if !f(pos, next) {
                            break;
                        }
                        pos = next;
                        continue;
                    }
                    match self.regex().find_from_pos(text, pos) {
                        Ok(Some(m)) => {
                            let start = m.start();
                            let end = m.end();
                            if end > start {
                                if !f(start, end) {
                                    break;
                                }
                                pos = end;
                            } else {
                                pos = text.ceil_char_boundary(start.max(pos) + 1);
                            }
                        }
                        Ok(None) => break,
                        Err(_) => {
                            backtrack_errors += 1;
                            let next = text.ceil_char_boundary(pos + 1);
                            if !f(pos, next) {
                                break;
                            }
                            pos = next;
                        }
                    }
                }
            }
        }
    }

    #[inline(always)]
    fn for_each_scanned<const SIMD_KIND: u8, F: Fn(&[u8], usize) -> Option<usize>>(
        &self,
        text: &str,
        scan: F,
        mut f: impl FnMut(usize, usize) -> bool,
    ) {
        let bytes = text.as_bytes();
        let right_group3 = matches!(
            self.fast_ascii,
            AsciiFastPath::SplitCase {
                digits: DigitMode::RightGroup3,
                ..
            }
        );
        let level = super::simd_scan::SimdLevel::detect_if(bytes.len() >= 64);
        let mut digit_run_end = 0usize;
        let mut pos = 0usize;
        let mut backtrack_errors = 0usize;
        let mut simd_resume = 0usize;
        while pos < bytes.len() {
            if SIMD_KIND != 0
                && level.is_active()
                && pos >= simd_resume
                && pos >= digit_run_end
                && bytes[pos] < 0x80
                && pos + 64 <= bytes.len()
            {
                use super::simd_scan::{
                    BlockOutcome, SimdEmit, scan_gpt2_block64, scan_leading_contraction_block64,
                    scan_split_case_block64, skip_non_ascii_run,
                };
                let outcome = match SIMD_KIND {
                    1 => match self.fast_ascii {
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
                            &mut f,
                        ),
                        _ => BlockOutcome::TooShort,
                    },
                    2 => match self.fast_ascii {
                        AsciiFastPath::LeadingContraction { digits, .. } => {
                            scan_leading_contraction_block64(
                                level,
                                bytes,
                                pos,
                                digits,
                                false,
                                |ev| match ev {
                                    SimdEmit::Piece(s, e) => f(s, e),
                                    SimdEmit::DigitRun(s, e) => (s..e).all(|i| f(i, i + 1)),
                                },
                            )
                        }
                        _ => BlockOutcome::TooShort,
                    },
                    3 => scan_gpt2_block64(level, bytes, pos, false, |ev| match ev {
                        SimdEmit::Piece(s, e) => f(s, e),
                        SimdEmit::DigitRun(s, e) => (s..e).all(|i| f(i, i + 1)),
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
                    BlockOutcome::Stopped => return,
                    BlockOutcome::NonAscii(off) => {
                        simd_resume = skip_non_ascii_run(bytes, pos + off);
                    }
                    BlockOutcome::LongPiece | BlockOutcome::TooShort => {}
                }
            }
            let end = if right_group3
                && let Some(e) = scan_right_group3_cached(text, pos, &mut digit_run_end)
            {
                e
            } else {
                match scan(bytes, pos).or_else(|| scan_utf8_fast_path(self.fast_ascii, text, pos)) {
                    Some(end) => end,
                    None if backtrack_errors >= MAX_REGEX_BACKTRACK_ERRORS => {
                        text.ceil_char_boundary(pos + 1)
                    }
                    None => match self.regex().find_from_pos(text, pos) {
                        Ok(Some(m)) => {
                            if m.start() > pos {
                                pos = m.start();
                            }
                            m.end()
                        }
                        Ok(None) => break,
                        Err(_) => {
                            backtrack_errors += 1;
                            text.ceil_char_boundary(pos + 1)
                        }
                    },
                }
            };
            if end > pos && !f(pos, end) {
                break;
            }
            pos = end.max(text.ceil_char_boundary(pos + 1));
        }
    }

    fn merge_spans(&self, base: usize, piece: &[u8], out: &mut Vec<std::ops::Range<usize>>) {
        match piece.len() {
            0 => {}
            1 => out.push(base..base + 1),
            2..=15 => self.merge_spans_u8::<16>(base, piece, out),
            16..=24 => self.merge_spans_u8::<25>(base, piece, out),
            25..=64 => self.merge_spans_u8_heap::<64, 192>(base, piece, out),
            65..=128 => self.merge_spans_u8_heap::<128, 384>(base, piece, out),
            _ => self.merge_parts_large_spans(base, piece, out),
        }
    }

    #[inline(always)]
    fn merge_spans_u8<const N: usize>(
        &self,
        base: usize,
        piece: &[u8],
        out: &mut Vec<std::ops::Range<usize>>,
    ) {
        let mut parts = [(0u8, Rank::MAX); N];
        let len = self.merge_parts_u8_into(piece, &mut parts);
        for w in parts[..len].windows(2) {
            out.push(base + usize::from(w[0].0)..base + usize::from(w[1].0));
        }
    }

    /// Zero-allocation O(N log N) stack min-heap BPE merge for medium (`25..=128` byte) pieces.
    /// Encodes `(rank: u32, left: u8, right: u8, end_right: u8)` into a single ascending `u64`
    /// so tie-breaking strictly matches leftmost-minimum merge order.
    #[inline]
    fn run_parts_u8_heap<const N: usize, const CAP: usize>(
        &self,
        piece: &[u8],
    ) -> ([(u8, u8, u8, bool); N], usize) {
        const NONE_U8: u8 = u8::MAX;
        let n = piece.len();
        debug_assert!(n >= 2 && n <= N && n < usize::from(NONE_U8));
        let mut nodes = [(NONE_U8, NONE_U8, 0u8, false); N];
        for (i, slot) in nodes.iter_mut().take(n).enumerate() {
            let prev = if i == 0 { NONE_U8 } else { (i - 1) as u8 };
            let next = if i + 1 < n { (i + 1) as u8 } else { NONE_U8 };
            *slot = (prev, next, (i + 1) as u8, true);
        }
        let mut heap = [0u64; CAP];
        let mut hlen = 0usize;
        #[inline(always)]
        fn pack(rank: Rank, left: u8, right: u8, end_right: u8) -> u64 {
            (u64::from(rank) << 24)
                | (u64::from(left) << 16)
                | (u64::from(right) << 8)
                | u64::from(end_right)
        }
        #[inline(always)]
        fn heap_push<const CAP: usize>(heap: &mut [u64; CAP], hlen: &mut usize, val: u64) {
            let mut idx = *hlen;
            debug_assert!(idx < CAP);
            *hlen = idx + 1;
            while idx > 0 {
                let parent = (idx - 1) >> 1;
                let pv = heap[parent];
                if val >= pv {
                    break;
                }
                heap[idx] = pv;
                idx = parent;
            }
            heap[idx] = val;
        }
        #[inline(always)]
        fn heap_pop<const CAP: usize>(heap: &mut [u64; CAP], hlen: &mut usize) -> u64 {
            let top = heap[0];
            let new_len = *hlen - 1;
            *hlen = new_len;
            if new_len > 0 {
                let last = heap[new_len];
                let mut idx = 0usize;
                loop {
                    let left = (idx << 1) + 1;
                    if left >= new_len {
                        break;
                    }
                    let right = left + 1;
                    let child = if right < new_len && heap[right] < heap[left] {
                        right
                    } else {
                        left
                    };
                    if last <= heap[child] {
                        break;
                    }
                    heap[idx] = heap[child];
                    idx = child;
                }
                heap[idx] = last;
            }
            top
        }

        let pairs = self.table.pairs.first_chunk::<PAIR_KEYS>();
        for i in 0..n - 1 {
            let rank = if let Some(pairs) = pairs {
                let r = pairs[u16::from_le_bytes([piece[i], piece[i + 1]]) as usize];
                (r != Rank::MAX).then_some(r)
            } else {
                self.table.get(&piece[i..i + 2])
            };
            if let Some(rank) = rank {
                heap_push(
                    &mut heap,
                    &mut hlen,
                    pack(rank, i as u8, (i + 1) as u8, (i + 2) as u8),
                );
            }
        }
        let mut count = n;
        while hlen > 0 {
            let entry = heap_pop(&mut heap, &mut hlen);
            let left_u8 = ((entry >> 16) & 0xFF) as u8;
            let right_u8 = ((entry >> 8) & 0xFF) as u8;
            let end_right = (entry & 0xFF) as u8;
            let left = usize::from(left_u8);
            let right = usize::from(right_u8);
            if !nodes[left].3
                || nodes[left].1 != right_u8
                || !nodes[right].3
                || nodes[right].2 != end_right
            {
                continue;
            }
            nodes[left].2 = end_right;
            nodes[right].3 = false;
            let after_u8 = nodes[right].1;
            nodes[left].1 = after_u8;
            if after_u8 != NONE_U8 {
                nodes[usize::from(after_u8)].0 = left_u8;
            }
            count -= 1;

            let before_u8 = nodes[left].0;
            if before_u8 != NONE_U8
                && let Some(rank) = self
                    .table
                    .get(&piece[usize::from(before_u8)..usize::from(end_right)])
            {
                heap_push(
                    &mut heap,
                    &mut hlen,
                    pack(rank, before_u8, left_u8, end_right),
                );
            }
            if after_u8 != NONE_U8 {
                let after_end = nodes[usize::from(after_u8)].2;
                if let Some(rank) = self.table.get(&piece[left..usize::from(after_end)]) {
                    heap_push(
                        &mut heap,
                        &mut hlen,
                        pack(rank, left_u8, after_u8, after_end),
                    );
                }
            }
        }
        (nodes, count)
    }

    fn merge_spans_u8_heap<const N: usize, const CAP: usize>(
        &self,
        base: usize,
        piece: &[u8],
        out: &mut Vec<std::ops::Range<usize>>,
    ) {
        let (nodes, _) = self.run_parts_u8_heap::<N, CAP>(piece);
        let mut cur = 0u8;
        while cur != u8::MAX {
            let end = nodes[usize::from(cur)].2;
            out.push(base + usize::from(cur)..base + usize::from(end));
            cur = nodes[usize::from(cur)].1;
        }
    }

    /// Called only after a whole-piece lookup misses.
    #[inline]
    fn merge_count(&self, piece: &[u8]) -> usize {
        match piece.len() {
            0..=2 => piece.len(),
            // After either pair merges, no further merge is possible.
            3 => {
                if self.table.get(&piece[..2]).is_some() || self.table.get(&piece[1..]).is_some() {
                    2
                } else {
                    3
                }
            }
            4..=15 => self.merge_parts_u8::<16>(piece) - 1,
            16..=24 => self.merge_parts_u8::<25>(piece) - 1,
            25..=64 => self.run_parts_u8_heap::<64, 192>(piece).1,
            65..=128 => self.run_parts_u8_heap::<128, 384>(piece).1,
            _ => self.merge_parts_large_count(piece),
        }
    }

    /// Compact `(u8, Rank)` stack-allocated leftmost BPE merge (8 bytes/entry vs 16).
    #[inline(always)]
    fn merge_parts_u8<const N: usize>(&self, piece: &[u8]) -> usize {
        let mut parts = [(0u8, Rank::MAX); N];
        self.merge_parts_u8_into(piece, &mut parts)
    }

    #[inline(always)]
    fn merge_parts_u8_into(&self, piece: &[u8], parts: &mut [(u8, Rank)]) -> usize {
        debug_assert!(!piece.is_empty() && piece.len() < parts.len());
        let mut len = piece.len() + 1;
        let mut min_rank = (Rank::MAX, usize::MAX);
        let pairs = self.table.pairs.first_chunk::<PAIR_KEYS>();
        for (i, bytes) in piece.windows(2).enumerate() {
            let rank = if let Some(pairs) = pairs {
                pairs[u16::from_le_bytes([bytes[0], bytes[1]]) as usize]
            } else {
                self.table.get(bytes).unwrap_or(Rank::MAX)
            };
            if rank < min_rank.0 {
                min_rank = (rank, i);
            }
            parts[i] = (i as u8, rank);
        }
        parts[piece.len() - 1] = ((piece.len() - 1) as u8, Rank::MAX);
        parts[piece.len()] = (piece.len() as u8, Rank::MAX);

        while min_rank.0 != Rank::MAX {
            let i = min_rank.1;
            if i > 0 {
                parts[i - 1].1 = if i + 2 < len {
                    self.table
                        .get(&piece[parts[i - 1].0 as usize..parts[i + 2].0 as usize])
                        .unwrap_or(Rank::MAX)
                } else {
                    Rank::MAX
                };
            }
            parts[i].1 = if i + 3 < len {
                self.table
                    .get(&piece[parts[i].0 as usize..parts[i + 3].0 as usize])
                    .unwrap_or(Rank::MAX)
            } else {
                Rank::MAX
            };
            parts.copy_within(i + 2..len, i + 1);
            len -= 1;

            min_rank = (Rank::MAX, usize::MAX);
            for (j, &(_, rank)) in parts[..len - 1].iter().enumerate() {
                if rank < min_rank.0 {
                    min_rank = (rank, j);
                }
            }
        }
        len
    }

    /// Inline and heap-backed buffers follow exactly the same leftmost merge order.
    /// Returns the number of entries including the sentinel at the end of the piece.
    #[inline(always)]
    fn merge_parts_into(&self, piece: &[u8], parts: &mut [(usize, Rank)]) -> usize {
        debug_assert!(!piece.is_empty() && piece.len() < parts.len());
        let mut len = piece.len() + 1;
        let mut min_rank = (Rank::MAX, usize::MAX);
        let pairs = self.table.pairs.first_chunk::<PAIR_KEYS>();
        for (i, bytes) in piece.windows(2).enumerate() {
            let rank = if let Some(pairs) = pairs {
                pairs[u16::from_le_bytes([bytes[0], bytes[1]]) as usize]
            } else {
                self.table.get(bytes).unwrap_or(Rank::MAX)
            };
            if rank < min_rank.0 {
                min_rank = (rank, i);
            }
            parts[i] = (i, rank);
        }
        parts[piece.len() - 1] = (piece.len() - 1, Rank::MAX);
        parts[piece.len()] = (piece.len(), Rank::MAX);

        while min_rank.0 != Rank::MAX {
            let i = min_rank.1;
            if i > 0 {
                parts[i - 1].1 = if i + 2 < len {
                    self.table
                        .get(&piece[parts[i - 1].0..parts[i + 2].0])
                        .unwrap_or(Rank::MAX)
                } else {
                    Rank::MAX
                };
            }
            parts[i].1 = if i + 3 < len {
                self.table
                    .get(&piece[parts[i].0..parts[i + 3].0])
                    .unwrap_or(Rank::MAX)
            } else {
                Rank::MAX
            };
            parts.copy_within(i + 2..len, i + 1);
            len -= 1;

            min_rank = (Rank::MAX, usize::MAX);
            for (j, &(_, rank)) in parts[..len - 1].iter().enumerate() {
                if rank < min_rank.0 {
                    min_rank = (rank, j);
                }
            }
        }
        len
    }

    fn merge_parts_vec(&self, piece: &[u8]) -> Vec<(usize, Rank)> {
        if piece.len() > 128 {
            return self.merge_parts_large(piece);
        }
        let mut parts = vec![(0, Rank::MAX); piece.len() + 1];
        let len = self.merge_parts_into(piece, &mut parts);
        parts.truncate(len);
        parts
    }

    /// Run O(N log N) priority-queue + doubly-linked-list BPE merge on a single compact `Vec`
    /// (`16B/node`, `16B/heap entry`, using direct `table.pairs` for initial pairs).
    fn run_parts_large(&self, piece: &[u8]) -> (Vec<(u32, u32, u32, bool)>, usize) {
        const NONE: u32 = u32::MAX;
        let n = piece.len();
        assert!(n < NONE as usize, "BPE piece exceeds u32 index limit");
        let mut nodes: Vec<(u32, u32, u32, bool)> = Vec::with_capacity(n);
        for i in 0..n {
            let prev = if i == 0 { NONE } else { (i - 1) as u32 };
            let next = if i + 1 < n { (i + 1) as u32 } else { NONE };
            nodes.push((prev, next, (i + 1) as u32, true));
        }

        // Heap entries: Reverse((rank, left, right, end_right)).
        // Since `left` is the immutable byte start offset, smallest `rank` then smallest `left`
        // matches the exact leftmost-minimum merge order of `merge_parts_vec`.
        let mut heap: BinaryHeap<Reverse<(Rank, u32, u32, u32)>> = BinaryHeap::with_capacity(n);
        let pairs = self.table.pairs.first_chunk::<PAIR_KEYS>();
        for i in 0..n.saturating_sub(1) {
            let rank = if let Some(pairs) = pairs {
                let r = pairs[u16::from_le_bytes([piece[i], piece[i + 1]]) as usize];
                (r != Rank::MAX).then_some(r)
            } else {
                self.table.get(&piece[i..i + 2])
            };
            if let Some(rank) = rank {
                heap.push(Reverse((rank, i as u32, (i + 1) as u32, (i + 2) as u32)));
            }
        }

        let mut count = n;
        while let Some(Reverse((_, left_u32, right_u32, end_right))) = heap.pop() {
            let left = left_u32 as usize;
            let right = right_u32 as usize;
            if !nodes[left].3
                || nodes[left].1 != right_u32
                || !nodes[right].3
                || nodes[right].2 != end_right
            {
                continue;
            }
            nodes[left].2 = end_right;
            nodes[right].3 = false;
            let after_u32 = nodes[right].1;
            nodes[left].1 = after_u32;
            if after_u32 != NONE {
                nodes[after_u32 as usize].0 = left_u32;
            }
            count -= 1;

            let before_u32 = nodes[left].0;
            if before_u32 != NONE
                && let Some(rank) = self
                    .table
                    .get(&piece[before_u32 as usize..end_right as usize])
            {
                heap.push(Reverse((rank, before_u32, left_u32, end_right)));
            }
            if after_u32 != NONE {
                let after_end = nodes[after_u32 as usize].2;
                if let Some(rank) = self.table.get(&piece[left..after_end as usize]) {
                    heap.push(Reverse((rank, left_u32, after_u32, after_end)));
                }
            }
        }
        (nodes, count)
    }

    fn merge_parts_large_count(&self, piece: &[u8]) -> usize {
        self.run_parts_large(piece).1
    }

    fn merge_parts_large_spans(
        &self,
        base: usize,
        piece: &[u8],
        out: &mut Vec<std::ops::Range<usize>>,
    ) {
        const NONE: u32 = u32::MAX;
        let (nodes, _) = self.run_parts_large(piece);
        let mut cur = 0u32;
        while cur != NONE {
            let end = nodes[cur as usize].2 as usize;
            out.push(base + cur as usize..base + end);
            cur = nodes[cur as usize].1;
        }
    }

    /// O(N log N) priority-queue + doubly-linked-list BPE merge for long pieces (`> 128` bytes),
    /// eliminating quadratic DoS on pathological single-regex matches (e.g., 200 KB whitespace,
    /// base64, or repeated-character runs) while preserving exact leftmost tie-breaking.
    fn merge_parts_large(&self, piece: &[u8]) -> Vec<(usize, Rank)> {
        const NONE: u32 = u32::MAX;
        let (nodes, count) = self.run_parts_large(piece);
        let mut parts = Vec::with_capacity(count + 1);
        let mut cur = 0u32;
        while cur != NONE {
            parts.push((cur as usize, Rank::MAX));
            cur = nodes[cur as usize].1;
        }
        parts.push((piece.len(), Rank::MAX));
        parts
    }
}

fn collect_special_literals(specials: &std::collections::HashMap<String, Rank>) -> Vec<String> {
    specials.keys().filter(|k| !k.is_empty()).cloned().collect()
}

const O200K_SPECIALS: &[(&str, Rank)] = &[("<|endoftext|>", 199_999), ("<|endofprompt|>", 200_018)];

#[cfg(any(
    feature = "bundled-openai",
    all(
        target_arch = "wasm32",
        feature = "wasm-slim",
        not(feature = "bundled-openai")
    )
))]
const CL100K_SPECIALS: &[(&str, Rank)] = &[
    ("<|endoftext|>", 100_257),
    ("<|fim_prefix|>", 100_258),
    ("<|fim_middle|>", 100_259),
    ("<|fim_suffix|>", 100_260),
    ("<|endofprompt|>", 100_276),
];

#[cfg(all(
    target_arch = "wasm32",
    feature = "wasm-slim",
    not(feature = "bundled-openai")
))]
static O200K_PACK: OnceLock<CoreBPE> = OnceLock::new();
#[cfg(all(
    target_arch = "wasm32",
    feature = "wasm-slim",
    not(feature = "bundled-openai")
))]
static CL100K_PACK: OnceLock<CoreBPE> = OnceLock::new();

/// Only the byte-identical copies of our two shipped tables may reach the
/// bundled-data decoder. Never decode arbitrary caller-supplied compressed input.
#[cfg(all(
    target_arch = "wasm32",
    feature = "wasm-slim",
    not(feature = "bundled-openai")
))]
pub(crate) fn install_table(name: &str, bytes: &[u8]) -> Result<(), Error> {
    let (slot, len, digest, specials, pattern) = match name {
        "o200k_base" => (
            &O200K_PACK,
            892834,
            "54ebb3145f4a1ac13dff55719d3c3315e86d771f61dfcdae16c6ac77fc82fb96",
            O200K_SPECIALS,
            O200K_BASE_PAT_STR,
        ),
        "cl100k_base" => (
            &CL100K_PACK,
            417966,
            "232f550077c48ee95367f67edda3682a2448f9dc18594476c586af0d77d78531",
            CL100K_SPECIALS,
            CL100K_BASE_PAT_STR,
        ),
        _ => return Err(Error::Invalid("unknown OpenAI table".into())),
    };
    if bytes.len() != len || crate::sha256_hex(bytes) != digest {
        return Err(Error::Artifact(
            "OpenAI table length or SHA-256 mismatch".into(),
        ));
    }
    if slot.get().is_none() {
        let table = CoreBPE::from_zstd_bin(bytes, specials, pattern)?;
        let _ = slot.set(table);
    }
    Ok(())
}

#[cfg(feature = "bundled-openai")]
pub(crate) fn o200k_base_singleton() -> Result<&'static CoreBPE, Error> {
    static O200K: LazyLock<CoreBPE> = LazyLock::new(|| {
        CoreBPE::from_zstd_bin(
            include_bytes!("bpe_data/o200k_base.bin.zst"),
            O200K_SPECIALS,
            O200K_BASE_PAT_STR,
        )
        .expect("valid bundled o200k_base")
    });
    Ok(&O200K)
}

#[cfg(not(feature = "bundled-openai"))]
pub(crate) fn o200k_base_singleton() -> Result<&'static CoreBPE, Error> {
    #[cfg(all(
        target_arch = "wasm32",
        feature = "wasm-slim",
        not(feature = "bundled-openai")
    ))]
    if let Some(table) = O200K_PACK.get() {
        return Ok(table);
    }
    Err(Error::Unsupported(
        "bundled o200k_base is disabled; enable the `bundled-openai` feature or load via Counter::from_tokenizer_bytes".into(),
    ))
}

#[cfg(feature = "bundled-openai")]
pub(crate) fn cl100k_base_singleton() -> Result<&'static CoreBPE, Error> {
    static CL100K: LazyLock<CoreBPE> = LazyLock::new(|| {
        CoreBPE::from_zstd_bin(
            include_bytes!("bpe_data/cl100k_base.bin.zst"),
            CL100K_SPECIALS,
            CL100K_BASE_PAT_STR,
        )
        .expect("valid bundled cl100k_base")
    });
    Ok(&CL100K)
}

#[cfg(not(feature = "bundled-openai"))]
pub(crate) fn cl100k_base_singleton() -> Result<&'static CoreBPE, Error> {
    #[cfg(all(
        target_arch = "wasm32",
        feature = "wasm-slim",
        not(feature = "bundled-openai")
    ))]
    if let Some(table) = CL100K_PACK.get() {
        return Ok(table);
    }
    Err(Error::Unsupported(
        "bundled cl100k_base is disabled; enable the `bundled-openai` feature or load via Counter::from_tokenizer_bytes".into(),
    ))
}

#[inline]
pub(crate) fn is_ascii_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n' | b'\r' | 0x0b | 0x0c)
}

/// Find mathematically proven zero-crossing split boundaries for intra-document BPE parallelism.
/// Adapts dynamically to `rayon::current_num_threads()` (bailing out in O(1) when `<= 1`).
/// Prefers `\n` boundaries and, when `allow_inline_fallback` is true, falls back to proven
/// ASCII word/JSON boundaries on single-line inputs (minified JSON, transcripts).
#[cfg(feature = "parallel")]
pub(crate) fn find_safe_bpe_splits(
    text: &str,
    min_chunk_bytes: usize,
    allow_inline_fallback: bool,
) -> Vec<usize> {
    crate::backends::find_parallel_splits(text, min_chunk_bytes, |bytes, start, limit| {
        find_bpe_cut_inner(bytes, start, limit, allow_inline_fallback, false, false)
    })
}

/// Find mathematically proven zero-crossing split boundaries for `Gpt2ByteLevel`
/// (`\s+(?!\S)|\s+`) and/or `NFKC` normalizers. When `require_isolated_nl` is true, requires
/// non-whitespace ASCII before `\n` (1-byte `\n` run). When `require_ascii_after_nl` is true,
/// requires an additional ASCII byte after `bytes[pos]` so NFKC cannot rewrite or compose
/// across the seam.
#[cfg(feature = "parallel")]
pub(crate) fn find_constrained_bpe_splits(
    text: &str,
    min_chunk_bytes: usize,
    allow_inline_fallback: bool,
    require_isolated_nl: bool,
    require_ascii_after_nl: bool,
) -> Vec<usize> {
    crate::backends::find_parallel_splits(text, min_chunk_bytes, |bytes, start, limit| {
        find_bpe_cut_inner(
            bytes,
            start,
            limit,
            allow_inline_fallback,
            require_isolated_nl,
            require_ascii_after_nl,
        )
    })
}

/// Find a safe seam in `start..limit` within a known BPE window.
#[inline]
pub(crate) fn find_bpe_cut(
    bytes: &[u8],
    start: usize,
    limit: usize,
    allow_inline_fallback: bool,
) -> Option<usize> {
    find_bpe_cut_inner(bytes, start, limit, allow_inline_fallback, false, false)
}

#[inline]
fn find_bpe_cut_inner(
    bytes: &[u8],
    start: usize,
    limit: usize,
    allow_inline_fallback: bool,
    require_isolated_nl: bool,
    require_ascii_after_nl: bool,
) -> Option<usize> {
    let lim = limit.min(bytes.len());
    let mut scan = start.max(if require_isolated_nl { 2 } else { 1 }) - 1;
    while scan + 1 < lim {
        let Some(rel) = memchr::memchr(b'\n', &bytes[scan..lim - 1]) else {
            break;
        };
        let pos = scan + rel + 1;
        let b = bytes[pos];
        if b < 0x80
            && b != b'/'
            && (!require_isolated_nl
                || (pos >= 2 && bytes[pos - 2] < 0x80 && !is_ascii_ws(bytes[pos - 2])))
            && (!require_ascii_after_nl || (pos + 1 < bytes.len() && bytes[pos + 1] < 0x80))
        {
            if !is_ascii_ws(b) {
                return Some(pos);
            }
            // For `\s*[\r\n]+`-isolated BPEs (non-GPT2), `\n` followed by leading spaces and a
            // non-ws non-`/` ASCII byte (`\n    code`) is a proven zero-crossing boundary,
            // preserving balanced parallel splitting on indented code/JSON even when inline space
            // seams are disabled by space-bearing added tokens (MiniMax, pplx-embed-v2, EXAONE-4.5).
            if !require_isolated_nl && b == b' ' {
                let mut p = pos + 1;
                let max_p = (pos + 64).min(bytes.len());
                while p < max_p && bytes[p] == b' ' {
                    p += 1;
                }
                if p < bytes.len()
                    && bytes[p] < 0x80
                    && !is_ascii_ws(bytes[p])
                    && bytes[p] != b'/'
                    && (!require_ascii_after_nl || (p + 1 < bytes.len() && bytes[p + 1] < 0x80))
                {
                    return Some(pos);
                }
            }
        }
        scan = pos;
    }
    if allow_inline_fallback {
        let mut pos = start.max(if require_ascii_after_nl { 2 } else { 1 });
        let inline_limit = lim.min(bytes.len().saturating_sub(
            if require_isolated_nl || require_ascii_after_nl {
                2
            } else {
                1
            },
        ));
        while pos < inline_limit {
            let prev = bytes[pos - 1];
            let b = bytes[pos];
            let next = bytes[pos + 1];
            if require_isolated_nl {
                // GPT-2 ByteLevel regex (` ?\p{L}+ | ?[^\s\p{L}\p{N}]+`) never crosses a single
                // space between a non-ws ASCII byte and an ASCII letter or non-apostrophe punct
                // (covering JSON `": \""`, code `"= "`, and prose words without touching digits).
                if b == b' '
                    && prev < 0x80
                    && !is_ascii_ws(prev)
                    && (next.is_ascii_alphabetic()
                        || (next.is_ascii_punctuation() && next != b'\''))
                    && bytes[pos + 2] < 0x80
                    && (!require_ascii_after_nl || bytes[pos - 2] < 0x80)
                {
                    return Some(pos);
                }
            } else if prev.is_ascii_alphabetic()
                && ((b == b' '
                    && next.is_ascii_alphabetic()
                    && (!require_ascii_after_nl || bytes[pos + 2] < 0x80))
                    || (!require_ascii_after_nl
                        && b == b'"'
                        && matches!(next, b',' | b':' | b'}' | b']')))
            {
                return Some(pos);
            }
            pos += 1;
        }
    }
    None
}

#[inline]
pub(crate) fn match_contraction(s: &[u8], i: usize) -> usize {
    if i + 1 >= s.len() || s[i] != b'\'' {
        return i;
    }
    let b1 = s[i + 1];
    if b1 == 0xC5 && i + 2 < s.len() && s[i + 2] == 0xBF {
        // Unicode simple case-folding of `(?i:'s)` matches U+017F (`ſ`, UTF-8 `[0xC5, 0xBF]`).
        return i + 3;
    }
    let c1 = b1.to_ascii_lowercase();
    if matches!(c1, b's' | b't' | b'm' | b'd') {
        return i + 2;
    }
    if i + 2 < s.len() {
        let c2 = s[i + 2].to_ascii_lowercase();
        if matches!((c1, c2), (b'r', b'e') | (b'v', b'e') | (b'l', b'l')) {
            return i + 3;
        }
    }
    i
}

/// Scan a digit run according to `DigitMode`, returning `None` if a non-ASCII byte touches the boundary.
#[inline]
fn scan_digits_safe(s: &[u8], pos: usize, mode: DigitMode) -> Option<usize> {
    let n = s.len();
    match mode {
        DigitMode::Single => {
            let end = pos + 1;
            (end == n || s[end] < 0x80).then_some(end)
        }
        DigitMode::UpTo3 => {
            let mut i = pos + 1;
            let limit = (pos + 3).min(n);
            while i < limit && s[i].is_ascii_digit() {
                i += 1;
            }
            (i == n || s[i] < 0x80).then_some(i)
        }
        DigitMode::RightGroup3 => {
            let mut run_end = pos + 1;
            while run_end < n && s[run_end].is_ascii_digit() {
                run_end += 1;
            }
            if run_end < n && s[run_end] >= 0x80 {
                return None;
            }
            let rem = (run_end - pos) % 3;
            Some(pos + if rem == 0 { 3 } else { rem })
        }
        DigitMode::Unlimited => {
            let mut i = pos + 1;
            while i < n && s[i].is_ascii_digit() {
                i += 1;
            }
            (i == n || s[i] < 0x80).then_some(i)
        }
    }
}

/// Dispatch our verified zero-backtracking ASCII scanner across OpenAI, Mistral, Kimi, Qwen, and
/// Inkling patterns (test-only; `count_ordinary` dispatches once per call instead).
#[cfg(test)]
#[inline]
fn scan_ascii_piece(mode: AsciiFastPath, text: &str, pos: usize) -> Option<usize> {
    let s = text.as_bytes();
    let ascii = match mode {
        AsciiFastPath::SplitCase {
            contractions,
            digits,
            slash_after_punct,
            ..
        } => split_case_ascii_next_safe(s, pos, contractions, digits, slash_after_punct),
        AsciiFastPath::LeadingContraction {
            digits,
            eof_ws_first,
            ..
        } => leading_contraction_ascii_next_safe(s, pos, digits, eof_ws_first),
        AsciiFastPath::Gapped(_) => None,
        AsciiFastPath::Gpt2ByteLevel => gpt2_bytelevel_ascii_next_safe(s, pos),
        AsciiFastPath::Exaone45 => exaone45_ascii_next_safe(s, pos),
        AsciiFastPath::Motif3 => motif3_ascii_next_safe(s, pos),
        AsciiFastPath::None => None,
    };
    ascii.or_else(|| scan_utf8_fast_path(mode, text, pos))
}

/// Public crate helper so `inkling::Encoder` shares the exact same verified o200k ASCII scanner.
#[inline]
pub(crate) fn o200k_ascii_next_safe(s: &[u8], pos: usize) -> Option<usize> {
    split_case_ascii_next_safe(s, pos, true, DigitMode::UpTo3, true)
}

#[inline(always)]
pub(crate) fn split_case_ascii_next_safe(
    s: &[u8],
    pos: usize,
    contractions: bool,
    digits: DigitMode,
    slash_after_punct: bool,
) -> Option<usize> {
    let n = s.len();
    let b0 = s[pos];
    if b0 >= 0x80 {
        return None;
    }

    let has_prefix = b0 != b'\r' && b0 != b'\n' && !b0.is_ascii_alphanumeric();
    let alpha_start = pos + usize::from(has_prefix);
    if alpha_start < n {
        if s[alpha_start] >= 0x80 {
            return None;
        }
        let mut i = alpha_start;
        while i < n && s[i].is_ascii_uppercase() {
            i += 1;
        }
        let lower_start = i;
        while i < n && s[i].is_ascii_lowercase() {
            i += 1;
        }
        if i > lower_start {
            if i < n && s[i] >= 0x80 {
                return None;
            }
            let end = if contractions {
                match_contraction(s, i)
            } else {
                i
            };
            return (end == n || s[end] < 0x80).then_some(end);
        }
        if lower_start > alpha_start {
            if lower_start < n && s[lower_start] >= 0x80 {
                return None;
            }
            let end = if contractions {
                match_contraction(s, lower_start)
            } else {
                lower_start
            };
            return (end == n || s[end] < 0x80).then_some(end);
        }
    }

    if b0.is_ascii_digit() {
        return scan_digits_safe(s, pos, digits);
    }

    let punct_start = pos + usize::from(b0 == b' ');
    if punct_start < n {
        let bp = s[punct_start];
        if bp >= 0x80 {
            return None;
        }
        if !is_ascii_ws(bp) && !bp.is_ascii_alphanumeric() {
            let mut i = punct_start + 1;
            while i < n && s[i] < 0x80 && !is_ascii_ws(s[i]) && !s[i].is_ascii_alphanumeric() {
                i += 1;
            }
            if i < n && s[i] >= 0x80 {
                return None;
            }
            while i < n && (matches!(s[i], b'\r' | b'\n') || (slash_after_punct && s[i] == b'/')) {
                i += 1;
            }
            return (i == n || s[i] < 0x80).then_some(i);
        }
    }

    scan_ws_safe(s, pos, false)
}

#[inline(always)]
pub(crate) fn leading_contraction_ascii_next_safe(
    s: &[u8],
    pos: usize,
    digits: DigitMode,
    eof_ws_first: bool,
) -> Option<usize> {
    let n = s.len();
    let b0 = s[pos];
    // A literal space already qualifies as a possible word prefix.
    // Keep pos intact for punctuation and whitespace if no word follows.
    let alpha_start = if b0 == b' ' {
        pos + 1
    } else {
        if b0 >= 0x80 {
            return None;
        }
        if b0.is_ascii_digit() {
            return scan_digits_safe(s, pos, digits);
        }
        let c_end = match_contraction(s, pos);
        if c_end > pos {
            return (c_end == n || s[c_end] < 0x80).then_some(c_end);
        }
        let has_prefix = b0 != b'\r' && b0 != b'\n' && !b0.is_ascii_alphabetic();
        pos + usize::from(has_prefix)
    };
    if alpha_start < n {
        if s[alpha_start] >= 0x80 {
            return None;
        }
        if s[alpha_start].is_ascii_alphabetic() {
            let mut i = alpha_start + 1;
            while i < n && s[i].is_ascii_alphabetic() {
                i += 1;
            }
            return (i == n || s[i] < 0x80).then_some(i);
        }
    }

    let punct_start = pos + usize::from(b0 == b' ');
    if punct_start < n {
        let bp = s[punct_start];
        if bp >= 0x80 {
            return None;
        }
        if !is_ascii_ws(bp) && !bp.is_ascii_alphanumeric() {
            let mut i = punct_start + 1;
            while i < n && s[i] < 0x80 && !is_ascii_ws(s[i]) && !s[i].is_ascii_alphanumeric() {
                i += 1;
            }
            if i < n && s[i] >= 0x80 {
                return None;
            }
            while i < n && matches!(s[i], b'\r' | b'\n') {
                i += 1;
            }
            return (i == n || s[i] < 0x80).then_some(i);
        }
    }

    scan_ws_safe(s, pos, eof_ws_first)
}

/// Pure-Rust ASCII scanner for EXAONE-4.5 / K-EXAONE (`(?:\p{L}\p{M}*(?: \p{L}\p{M}*)*)+`).
#[inline(always)]
pub(crate) fn exaone45_ascii_next_safe(s: &[u8], pos: usize) -> Option<usize> {
    let n = s.len();
    let b0 = s[pos];
    let alpha_start = if b0 == b' ' {
        pos + 1
    } else {
        if b0 >= 0x80 {
            return None;
        }
        if b0.is_ascii_digit() {
            return Some(pos + 1);
        }
        let c_end = match_contraction(s, pos);
        if c_end > pos {
            return (c_end == n || s[c_end] < 0x80).then_some(c_end);
        }
        let has_prefix = b0 != b'\r' && b0 != b'\n' && !b0.is_ascii_alphabetic();
        pos + usize::from(has_prefix)
    };
    if alpha_start < n {
        if s[alpha_start] >= 0x80 {
            return None;
        }
        if s[alpha_start].is_ascii_alphabetic() {
            let mut i = alpha_start + 1;
            loop {
                while i < n && s[i].is_ascii_alphabetic() {
                    i += 1;
                }
                if i < n && s[i] >= 0x80 {
                    return None;
                }
                if i + 1 < n && s[i] == b' ' {
                    if s[i + 1] >= 0x80 {
                        return None;
                    }
                    if s[i + 1].is_ascii_alphabetic() {
                        i += 2;
                        continue;
                    }
                }
                break;
            }
            return Some(i);
        }
    }

    let punct_start = pos + usize::from(b0 == b' ');
    if punct_start < n {
        let bp = s[punct_start];
        if bp >= 0x80 {
            return None;
        }
        if !is_ascii_ws(bp) && !bp.is_ascii_alphanumeric() {
            let mut i = punct_start + 1;
            while i < n && s[i] < 0x80 && !is_ascii_ws(s[i]) && !s[i].is_ascii_alphanumeric() {
                i += 1;
            }
            if i < n && s[i] >= 0x80 {
                return None;
            }
            // `[\r\n/]?` consumes at most one trailing CR/LF (`/` was already consumed above).
            if i < n && matches!(s[i], b'\r' | b'\n') {
                i += 1;
            }
            return (i == n || s[i] < 0x80).then_some(i);
        }
    }

    scan_ws_safe(s, pos, false)
}

/// Pure-Rust ASCII scanner for Motif-3 space-bridged split-case words.
#[inline(always)]
pub(crate) fn motif3_ascii_next_safe(s: &[u8], pos: usize) -> Option<usize> {
    let n = s.len();
    let b0 = s[pos];
    if b0 >= 0x80 {
        return None;
    }

    let has_prefix = b0 != b'\r' && b0 != b'\n' && !b0.is_ascii_alphanumeric();
    let alpha_start = pos + usize::from(has_prefix);
    if alpha_start < n {
        if s[alpha_start] >= 0x80 {
            return None;
        }
        let mut i = alpha_start;
        while i < n && s[i].is_ascii_uppercase() {
            i += 1;
        }
        let lower_start = i;
        while i < n && s[i].is_ascii_lowercase() {
            i += 1;
        }
        if i > lower_start {
            loop {
                if i < n && s[i] >= 0x80 {
                    return None;
                }
                if i + 1 < n && s[i] == b' ' {
                    let mut j = i + 1;
                    if s[j] >= 0x80 {
                        return None;
                    }
                    while j < n && s[j].is_ascii_uppercase() {
                        j += 1;
                    }
                    let jl = j;
                    while j < n && s[j].is_ascii_lowercase() {
                        j += 1;
                    }
                    if j < n && s[j] >= 0x80 {
                        return None;
                    }
                    if j > jl {
                        i = j;
                        continue;
                    }
                }
                break;
            }
            let end = match_contraction(s, i);
            return (end == n || s[end] < 0x80).then_some(end);
        }
        if lower_start > alpha_start {
            if lower_start < n && s[lower_start] >= 0x80 {
                return None;
            }
            let mut i = lower_start;
            loop {
                if i < n && s[i] >= 0x80 {
                    return None;
                }
                if i + 1 < n && s[i] == b' ' {
                    let mut j = i + 1;
                    if s[j] >= 0x80 {
                        return None;
                    }
                    if s[j].is_ascii_uppercase() {
                        while j < n && s[j].is_ascii_uppercase() {
                            j += 1;
                        }
                        while j < n && s[j].is_ascii_lowercase() {
                            j += 1;
                        }
                        if j < n && s[j] >= 0x80 {
                            return None;
                        }
                        i = j;
                        continue;
                    }
                }
                break;
            }
            let end = match_contraction(s, i);
            return (end == n || s[end] < 0x80).then_some(end);
        }
    }

    if b0.is_ascii_digit() {
        return scan_digits_safe(s, pos, DigitMode::UpTo3);
    }

    let punct_start = pos + usize::from(b0 == b' ');
    if punct_start < n {
        let bp = s[punct_start];
        if bp >= 0x80 {
            return None;
        }
        if !is_ascii_ws(bp) && !bp.is_ascii_alphanumeric() {
            let mut i = punct_start + 1;
            while i < n && s[i] < 0x80 && !is_ascii_ws(s[i]) && !s[i].is_ascii_alphanumeric() {
                i += 1;
            }
            if i < n && s[i] >= 0x80 {
                return None;
            }
            while i < n && matches!(s[i], b'\r' | b'\n' | b'/') {
                i += 1;
            }
            return (i == n || s[i] < 0x80).then_some(i);
        }
    }

    scan_ws_safe(s, pos, false)
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum GapPattern {
    DeepSeek,
    Flint,
}

impl GapPattern {
    #[inline]
    fn next(self, text: &str, pos: usize) -> Option<usize> {
        match self {
            Self::DeepSeek => deepseek_stage2_ascii_next_safe(text.as_bytes(), pos)
                .or_else(|| deepseek_stage2_utf8_next(text, pos)),
            Self::Flint => {
                let (c, next) = next_char_at(text, pos)?;
                match_split_case_prefix(text, pos, c, next, true)
                    .or_else(|| punct_or_space(text, pos, c, next))
            }
        }
    }

    /// Hugging Face Isolated splits preserve an unmatched run as one piece.
    /// Match-only patterns skip it. Scan forward once to avoid exhausting
    /// the regex backtracking budget while searching for the next match.
    pub(crate) fn visit(
        self,
        text: &str,
        isolated_gaps: bool,
        mut emit: impl FnMut(usize, usize) -> bool,
    ) -> bool {
        let bytes = text.as_bytes();
        if !bytes.is_empty() && bytes.iter().all(u8::is_ascii_digit) {
            return !isolated_gaps || emit(0, bytes.len());
        }
        let mut pos = 0;
        let mut gap_start = 0;
        while pos < bytes.len() {
            let Some(end) = self.next(text, pos) else {
                pos = text.ceil_char_boundary(pos + 1);
                continue;
            };
            if isolated_gaps && gap_start < pos && !emit(gap_start, pos) {
                return false;
            }
            if !emit(pos, end) {
                return false;
            }
            pos = end;
            gap_start = end;
        }
        !isolated_gaps || gap_start == pos || emit(gap_start, pos)
    }
}

#[inline(always)]
fn deepseek_stage2_ascii_next_safe(s: &[u8], pos: usize) -> Option<usize> {
    let n = s.len();
    let b0 = s[pos];
    if b0 >= 0x80 {
        return None;
    }

    // Branch 1: `[!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+`
    if b0.is_ascii_punctuation() && pos + 1 < n && s[pos + 1].is_ascii_alphabetic() {
        let mut i = pos + 2;
        while i < n && s[i].is_ascii_alphabetic() {
            i += 1;
        }
        return (i == n || s[i] < 0x80).then_some(i);
    }

    // Branch 2: `[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+`
    let has_prefix =
        b0 != b'\r' && b0 != b'\n' && !b0.is_ascii_alphabetic() && !b0.is_ascii_punctuation();
    let alpha_start = pos + usize::from(has_prefix);
    if alpha_start < n {
        if s[alpha_start] >= 0x80 {
            return None;
        }
        if s[alpha_start].is_ascii_alphabetic() {
            let mut i = alpha_start + 1;
            while i < n && s[i].is_ascii_alphabetic() {
                i += 1;
            }
            return (i == n || s[i] < 0x80).then_some(i);
        }
    }

    // Branch 3: ` ?[\p{P}\p{S}]+[\r\n]*`
    let punct_start = pos + usize::from(b0 == b' ');
    if punct_start < n {
        let bp = s[punct_start];
        if bp >= 0x80 {
            return None;
        }
        if bp.is_ascii_punctuation() {
            let mut i = punct_start + 1;
            while i < n && s[i].is_ascii_punctuation() {
                i += 1;
            }
            if i < n && s[i] >= 0x80 {
                return None;
            }
            while i < n && matches!(s[i], b'\r' | b'\n') {
                i += 1;
            }
            return (i == n || s[i] < 0x80).then_some(i);
        }
    }

    // Branch 4: `\s*[\r\n]+|\s+(?!\S)|\s+`
    if is_ascii_ws(b0) {
        return scan_ws_safe(s, pos, false);
    }

    // Unmatched ASCII byte, e.g. a lone digit or a C0 control.
    None
}

/// Fused single-pass ASCII scanner for the 3-stage DeepSeek / Hy4 / Nex-N3 / Step-5 / HyperCLOVAX
/// pipeline (`[DigitsUpTo3 | Digits(individual), NonAsciiRun, Split(DeepSeek, Isolated)]`).
/// Caller guarantees `s.is_ascii()`. Returns `None` only on unmatched C0/DEL control bytes so
/// the caller can emit isolated gaps identically to `GapPattern::DeepSeek::visit`.
#[inline(always)]
pub(crate) fn deepseek_digits_ascii_next(
    s: &[u8],
    pos: usize,
    single_digits: bool,
) -> Option<usize> {
    let n = s.len();
    let b0 = s[pos];
    // Hot path: leading single space followed by ASCII letters or punctuation (~70-80% of prose/code).
    if b0 == b' ' {
        if pos + 1 < n {
            let b1 = s[pos + 1];
            if b1.is_ascii_alphabetic() {
                let mut i = pos + 2;
                while i < n && s[i].is_ascii_alphabetic() {
                    i += 1;
                }
                return Some(i);
            }
            if b1.is_ascii_punctuation() {
                let mut i = pos + 2;
                while i < n && s[i].is_ascii_punctuation() {
                    i += 1;
                }
                while i < n && matches!(s[i], b'\r' | b'\n') {
                    i += 1;
                }
                return Some(i);
            }
        }
    } else if b0.is_ascii_alphabetic() {
        let mut i = pos + 1;
        while i < n && s[i].is_ascii_alphabetic() {
            i += 1;
        }
        return Some(i);
    } else if b0.is_ascii_digit() {
        if single_digits {
            return Some(pos + 1);
        }
        let mut i = pos + 1;
        let limit = (pos + 3).min(n);
        while i < limit && s[i].is_ascii_digit() {
            i += 1;
        }
        return Some(i);
    } else if b0.is_ascii_punctuation() {
        // Branch 1: `[ASCII punct][A-Za-z]+`, else Branch 3: `[\p{P}\p{S}]+[\r\n]*`.
        if pos + 1 < n && s[pos + 1].is_ascii_alphabetic() {
            let mut i = pos + 2;
            while i < n && s[i].is_ascii_alphabetic() {
                i += 1;
            }
            return Some(i);
        }
        let mut i = pos + 1;
        while i < n && s[i].is_ascii_punctuation() {
            i += 1;
        }
        while i < n && matches!(s[i], b'\r' | b'\n') {
            i += 1;
        }
        return Some(i);
    }

    // Remaining Branch 2: non-space, non-CR/LF control/tab prefix before `[A-Za-z]+`.
    if b0 != b'\r' && b0 != b'\n' && pos + 1 < n && s[pos + 1].is_ascii_alphabetic() {
        let mut i = pos + 2;
        while i < n && s[i].is_ascii_alphabetic() {
            i += 1;
        }
        return Some(i);
    }

    // Branch 4: `\s*[\r\n]+|\s+(?!\S)|\s+`.
    // Stage 1 isolates every digit run before Stage 3 runs, so a whitespace run followed
    // immediately by an ASCII digit behaves as end-of-segment for `\s+(?!\S)`.
    if is_ascii_ws(b0) {
        let mut ws_end = pos;
        let mut last_nl = None;
        while ws_end < n && is_ascii_ws(s[ws_end]) {
            if matches!(s[ws_end], b'\r' | b'\n') {
                last_nl = Some(ws_end + 1);
            }
            ws_end += 1;
        }
        if let Some(end) = last_nl {
            return Some(end);
        }
        if ws_end == n || s[ws_end].is_ascii_digit() {
            return Some(ws_end);
        }
        if ws_end - pos >= 2 {
            return Some(ws_end - 1);
        }
        return Some(ws_end.max(pos + 1));
    }

    None
}

#[inline(always)]
pub(crate) fn gpt2_bytelevel_ascii_next_safe(s: &[u8], pos: usize) -> Option<usize> {
    let n = s.len();
    let b0 = s[pos];
    if b0 >= 0x80 {
        return None;
    }

    // Branch 1: case-sensitive `'s|'t|'re|'ve|'m|'ll|'d`
    if b0 == b'\'' && pos + 1 < n {
        let b1 = s[pos + 1];
        if matches!(b1, b's' | b't' | b'm' | b'd') {
            return (pos + 2 == n || s[pos + 2] < 0x80).then_some(pos + 2);
        }
        if pos + 2 < n && matches!((b1, s[pos + 2]), (b'r', b'e') | (b'v', b'e') | (b'l', b'l')) {
            return (pos + 3 == n || s[pos + 3] < 0x80).then_some(pos + 3);
        }
    }

    // Branches 2-4: ` ?\p{L}+ | ?\p{N}+ | ?[^\s\p{L}\p{N}]+`
    let body_start = pos + usize::from(b0 == b' ');
    if body_start < n {
        let bb = s[body_start];
        if bb >= 0x80 {
            return None;
        }
        if bb.is_ascii_alphabetic() {
            let mut i = body_start + 1;
            while i < n && s[i].is_ascii_alphabetic() {
                i += 1;
            }
            return (i == n || s[i] < 0x80).then_some(i);
        }
        if bb.is_ascii_digit() {
            let mut i = body_start + 1;
            while i < n && s[i].is_ascii_digit() {
                i += 1;
            }
            return (i == n || s[i] < 0x80).then_some(i);
        }
        if !is_ascii_ws(bb) {
            let mut i = body_start + 1;
            while i < n && s[i] < 0x80 && !is_ascii_ws(s[i]) && !s[i].is_ascii_alphanumeric() {
                i += 1;
            }
            return (i == n || s[i] < 0x80).then_some(i);
        }
    }

    // Branch 5-6: `\s+(?!\S)|\s+`
    let mut ws_end = pos;
    while ws_end < n && is_ascii_ws(s[ws_end]) {
        ws_end += 1;
    }
    if ws_end < n && s[ws_end] >= 0x80 {
        return None;
    }
    if ws_end == n {
        return Some(ws_end);
    }
    if ws_end - pos >= 2 {
        return Some(ws_end - 1);
    }
    Some(ws_end.max(pos + 1))
}

#[inline]
fn scan_ws_safe(s: &[u8], pos: usize, eof_ws_first: bool) -> Option<usize> {
    let n = s.len();
    let mut ws_end = pos;
    let mut last_nl = None;
    while ws_end < n && is_ascii_ws(s[ws_end]) {
        if matches!(s[ws_end], b'\r' | b'\n') {
            last_nl = Some(ws_end + 1);
        }
        ws_end += 1;
    }
    if ws_end < n && s[ws_end] >= 0x80 {
        return None;
    }
    if eof_ws_first && ws_end == n {
        return Some(ws_end);
    }
    if let Some(end) = last_nl {
        return Some(end);
    }
    if ws_end == n {
        return Some(ws_end);
    }
    if ws_end - pos >= 2 {
        return Some(ws_end - 1);
    }
    Some(ws_end.max(pos + 1))
}

#[inline(always)]
fn is_uni_letter(c: char) -> bool {
    matches!(
        get_general_category(c),
        GeneralCategory::UppercaseLetter
            | GeneralCategory::LowercaseLetter
            | GeneralCategory::TitlecaseLetter
            | GeneralCategory::ModifierLetter
            | GeneralCategory::OtherLetter
    )
}

#[inline(always)]
fn is_uni_mark(c: char) -> bool {
    matches!(
        get_general_category(c),
        GeneralCategory::NonspacingMark
            | GeneralCategory::SpacingMark
            | GeneralCategory::EnclosingMark
    )
}

#[inline(always)]
pub(crate) fn is_uni_number(c: char) -> bool {
    matches!(
        get_general_category(c),
        GeneralCategory::DecimalNumber
            | GeneralCategory::LetterNumber
            | GeneralCategory::OtherNumber
    )
}

#[inline(always)]
fn is_uni_punct_or_sym(c: char) -> bool {
    matches!(
        get_general_category(c),
        GeneralCategory::ConnectorPunctuation
            | GeneralCategory::DashPunctuation
            | GeneralCategory::OpenPunctuation
            | GeneralCategory::ClosePunctuation
            | GeneralCategory::InitialPunctuation
            | GeneralCategory::FinalPunctuation
            | GeneralCategory::OtherPunctuation
            | GeneralCategory::MathSymbol
            | GeneralCategory::CurrencySymbol
            | GeneralCategory::ModifierSymbol
            | GeneralCategory::OtherSymbol
    )
}

#[inline(always)]
fn next_char_at(text: &str, pos: usize) -> Option<(char, usize)> {
    let c = text[pos..].chars().next()?;
    Some((c, pos + c.len_utf8()))
}

#[inline]
fn scan_ws_utf8(text: &str, pos: usize, eof_ws_first: bool, allow_nl_stop: bool) -> Option<usize> {
    let mut ws_end = pos;
    let mut prev_ws_end = pos;
    let mut last_nl = None;
    while let Some((c, next)) = next_char_at(text, ws_end) {
        if !c.is_whitespace() {
            break;
        }
        if allow_nl_stop && matches!(c, '\r' | '\n') {
            last_nl = Some(next);
        }
        prev_ws_end = ws_end;
        ws_end = next;
    }
    if ws_end == pos {
        return None;
    }
    if eof_ws_first && ws_end == text.len() {
        return Some(ws_end);
    }
    if let Some(end) = last_nl {
        return Some(end);
    }
    if ws_end == text.len() {
        return Some(ws_end);
    }
    if prev_ws_end > pos {
        return Some(prev_ws_end);
    }
    Some(ws_end)
}

#[inline]
fn scan_digits_utf8(text: &str, pos: usize, mode: DigitMode) -> Option<usize> {
    let (c0, next0) = next_char_at(text, pos)?;
    if !is_uni_number(c0) {
        return None;
    }
    match mode {
        DigitMode::Single => Some(next0),
        DigitMode::UpTo3 => {
            let mut end = next0;
            for _ in 0..2 {
                if let Some((c, next)) = next_char_at(text, end)
                    && is_uni_number(c)
                {
                    end = next;
                } else {
                    break;
                }
            }
            Some(end)
        }
        DigitMode::RightGroup3 => {
            let mut count = 1usize;
            let mut cur = next0;
            let mut ends = [next0, 0, 0];
            while let Some((c, next)) = next_char_at(text, cur) {
                if !is_uni_number(c) {
                    break;
                }
                if count < 3 {
                    ends[count] = next;
                }
                count += 1;
                cur = next;
            }
            let rem = count % 3;
            let take = if rem == 0 { 3 } else { rem };
            Some(ends[take - 1])
        }
        DigitMode::Unlimited => {
            let mut end = next0;
            while let Some((c, next)) = next_char_at(text, end) {
                if !is_uni_number(c) {
                    break;
                }
                end = next;
            }
            Some(end)
        }
    }
}

/// Pure-Rust UTF-8 scanner matching `fancy_regex` when the fast ASCII scanner touches non-ASCII bytes.
#[inline]
pub(crate) fn scan_utf8_fast_path(mode: AsciiFastPath, text: &str, pos: usize) -> Option<usize> {
    match mode {
        AsciiFastPath::SplitCase {
            contractions,
            digits,
            slash_after_punct,
            split_han: false,
        } => split_case_utf8_next(text, pos, contractions, digits, slash_after_punct),
        AsciiFastPath::SplitCase {
            split_han: true, ..
        } => None,
        AsciiFastPath::LeadingContraction {
            digits,
            eof_ws_first,
            marks,
        } => leading_contraction_utf8_next(text, pos, digits, eof_ws_first, marks),
        AsciiFastPath::Gapped(pattern) => pattern.next(text, pos),
        AsciiFastPath::Gpt2ByteLevel => gpt2_bytelevel_utf8_next(text, pos),
        AsciiFastPath::Exaone45 => exaone45_utf8_next(text, pos),
        AsciiFastPath::Motif3 | AsciiFastPath::None => None,
    }
}

/// O(1)-amortized scanner for `DigitMode::RightGroup3` (Mistral Tekken Large 4):
/// scans each contiguous `\p{N}` run once, caches `run_end`, and steps 3 digits at a time.
#[inline]
pub(crate) fn scan_right_group3_cached(
    text: &str,
    pos: usize,
    run_end: &mut usize,
) -> Option<usize> {
    let bytes = text.as_bytes();
    if pos >= bytes.len() {
        return None;
    }
    if pos < *run_end {
        if bytes[pos].is_ascii_digit()
            && pos + 3 <= *run_end
            && bytes[pos + 1].is_ascii_digit()
            && bytes[pos + 2].is_ascii_digit()
        {
            return Some(pos + 3);
        }
        let mut cur = pos;
        for _ in 0..3 {
            if cur >= *run_end {
                break;
            }
            cur = next_char_at(text, cur)?.1;
        }
        return Some(cur);
    }
    let b0 = bytes[pos];
    if b0 < 0x80 {
        if !b0.is_ascii_digit() {
            return None;
        }
        let mut end = pos + 1;
        while end < bytes.len() && bytes[end].is_ascii_digit() {
            end += 1;
        }
        if end == bytes.len() || bytes[end] < 0x80 {
            *run_end = end;
            let rem = (end - pos) % 3;
            return Some(pos + if rem == 0 { 3 } else { rem });
        }
    } else if !is_uni_number(next_char_at(text, pos)?.0) {
        return None;
    }
    let mut count = 0usize;
    let mut cur = pos;
    let mut ends = [0usize; 3];
    while let Some((c, next)) = next_char_at(text, cur) {
        if !is_uni_number(c) {
            break;
        }
        if count < 3 {
            ends[count] = next;
        }
        count += 1;
        cur = next;
    }
    *run_end = cur;
    let rem = count % 3;
    let take = if rem == 0 { 3 } else { rem };
    Some(ends[take - 1])
}

/// Match Branch 1 (`U* L+`) of `o200k`/`Tekken` starting at `alpha_start`, returning `None` if no `L` exists.
fn match_split_case_branch1(text: &str, alpha_start: usize, contractions: bool) -> Option<usize> {
    let mut u_end = alpha_start;
    let mut last_both_end: Option<usize> = None;
    let mut cur = alpha_start;
    while let Some((c, next)) = next_char_at(text, cur) {
        match get_general_category(c) {
            GeneralCategory::UppercaseLetter | GeneralCategory::TitlecaseLetter => {
                cur = next;
                u_end = next;
            }
            GeneralCategory::ModifierLetter
            | GeneralCategory::OtherLetter
            | GeneralCategory::NonspacingMark
            | GeneralCategory::SpacingMark
            | GeneralCategory::EnclosingMark => {
                cur = next;
                u_end = next;
                last_both_end = Some(next);
            }
            _ => break,
        }
    }
    if let Some((c, next)) = next_char_at(text, u_end)
        && get_general_category(c) == GeneralCategory::LowercaseLetter
    {
        let mut l_end = next;
        while let Some((cl, n2)) = next_char_at(text, l_end) {
            if matches!(
                get_general_category(cl),
                GeneralCategory::LowercaseLetter
                    | GeneralCategory::ModifierLetter
                    | GeneralCategory::OtherLetter
                    | GeneralCategory::NonspacingMark
                    | GeneralCategory::SpacingMark
                    | GeneralCategory::EnclosingMark
            ) {
                l_end = n2;
            } else {
                break;
            }
        }
        return Some(if contractions {
            match_contraction(text.as_bytes(), l_end)
        } else {
            l_end
        });
    }
    if let Some(both_end) = last_both_end {
        return Some(if contractions {
            match_contraction(text.as_bytes(), both_end)
        } else {
            both_end
        });
    }
    None
}

/// Match `U* L+` (Branch 1) or `U+ L*` (Branch 2) starting at `alpha_start` in `o200k`/`Tekken`.
fn match_split_case_word(text: &str, alpha_start: usize, contractions: bool) -> Option<usize> {
    if let Some(end) = match_split_case_branch1(text, alpha_start, contractions) {
        return Some(end);
    }
    // Branch 1 failed (no `L` or `Both` char); Branch 2 (`U+ L*`) matches pure-`U` run if non-empty.
    let mut u_end = alpha_start;
    while let Some((c, next)) = next_char_at(text, u_end) {
        if matches!(
            get_general_category(c),
            GeneralCategory::UppercaseLetter | GeneralCategory::TitlecaseLetter
        ) {
            u_end = next;
        } else {
            break;
        }
    }
    if u_end > alpha_start {
        return Some(if contractions {
            match_contraction(text.as_bytes(), u_end)
        } else {
            u_end
        });
    }
    None
}

#[inline]
fn match_split_case_prefix(
    text: &str,
    pos: usize,
    c0: char,
    next0: usize,
    contractions: bool,
) -> Option<usize> {
    let can_prefix = c0 != '\r' && c0 != '\n' && !is_uni_letter(c0) && !is_uni_number(c0);
    if can_prefix {
        // When `c0` is a combining mark (`\p{M}`), it belongs to both `[^\r\n\p{L}\p{N}]` and `L`.
        // Branch 1 tries with prefix `c0` first; if that fails (e.g. `\u{0301}AAA`), Branch 1
        // without prefix matches `c0` itself (plus any following `U*L+`) before Branch 2 can run.
        if is_uni_mark(c0) {
            return match_split_case_branch1(text, next0, contractions)
                .or_else(|| match_split_case_branch1(text, pos, contractions));
        }
        if let Some(end) = match_split_case_word(text, next0, contractions) {
            return Some(end);
        }
    } else if is_uni_letter(c0)
        && let Some(end) = match_split_case_word(text, pos, contractions)
    {
        return Some(end);
    }

    None
}

fn split_case_utf8_next(
    text: &str,
    pos: usize,
    contractions: bool,
    digits: DigitMode,
    slash_after_punct: bool,
) -> Option<usize> {
    let (c0, next0) = next_char_at(text, pos)?;
    if let Some(end) = match_split_case_prefix(text, pos, c0, next0, contractions) {
        return Some(end);
    }
    if is_uni_number(c0) {
        return scan_digits_utf8(text, pos, digits);
    }

    // Branch 4: ` ?[^\s\p{L}\p{N}]+[\r\n/]*`
    let punct_start = if c0 == ' ' { next0 } else { pos };
    if let Some((cp, mut cur)) = next_char_at(text, punct_start)
        && !cp.is_whitespace()
        && !is_uni_letter(cp)
        && !is_uni_number(cp)
    {
        while let Some((c, next)) = next_char_at(text, cur) {
            if c.is_whitespace() || is_uni_letter(c) || is_uni_number(c) {
                break;
            }
            cur = next;
        }
        while let Some((c, next)) = next_char_at(text, cur) {
            if matches!(c, '\r' | '\n') || (slash_after_punct && c == '/') {
                cur = next;
            } else {
                break;
            }
        }
        return Some(cur);
    }

    scan_ws_utf8(text, pos, false, true)
}

fn leading_contraction_utf8_next(
    text: &str,
    pos: usize,
    digits: DigitMode,
    eof_ws_first: bool,
    marks: WordMarkMode,
) -> Option<usize> {
    let c_end = match_contraction(text.as_bytes(), pos);
    if c_end > pos {
        return Some(c_end);
    }
    let (c0, next0) = next_char_at(text, pos)?;
    let is_extra_word = |c: char| match marks {
        WordMarkMode::None => false,
        WordMarkMode::MarksBoth => is_uni_mark(c),
        WordMarkMode::MarksAndJoinersWordOnly => {
            is_uni_mark(c) || matches!(c, '\u{200C}' | '\u{200D}')
        }
    };
    let is_word = |c: char| is_uni_letter(c) || is_extra_word(c);
    let is_punct_excluded = |c: char| match marks {
        WordMarkMode::MarksBoth => is_uni_letter(c) || is_uni_mark(c),
        WordMarkMode::None | WordMarkMode::MarksAndJoinersWordOnly => is_uni_letter(c),
    };
    let can_prefix = c0 != '\r' && c0 != '\n' && !is_uni_letter(c0) && !is_uni_number(c0);
    if can_prefix {
        if let Some((c1, mut cur)) = next_char_at(text, next0)
            && is_word(c1)
        {
            while let Some((c, next)) = next_char_at(text, cur) {
                if !is_word(c) {
                    break;
                }
                cur = next;
            }
            return Some(cur);
        }
        if is_extra_word(c0) {
            return Some(next0);
        }
    } else if is_word(c0) {
        let mut cur = next0;
        while let Some((c, next)) = next_char_at(text, cur) {
            if !is_word(c) {
                break;
            }
            cur = next;
        }
        return Some(cur);
    }

    if is_uni_number(c0) {
        return scan_digits_utf8(text, pos, digits);
    }

    let punct_start = if c0 == ' ' { next0 } else { pos };
    if let Some((cp, mut cur)) = next_char_at(text, punct_start)
        && !cp.is_whitespace()
        && !is_punct_excluded(cp)
        && !is_uni_number(cp)
    {
        while let Some((c, next)) = next_char_at(text, cur) {
            if c.is_whitespace() || is_punct_excluded(c) || is_uni_number(c) {
                break;
            }
            cur = next;
        }
        while let Some((c, next)) = next_char_at(text, cur) {
            if matches!(c, '\r' | '\n') {
                cur = next;
            } else {
                break;
            }
        }
        return Some(cur);
    }

    scan_ws_utf8(text, pos, eof_ws_first, true)
}

fn exaone45_utf8_next(text: &str, pos: usize) -> Option<usize> {
    let c_end = match_contraction(text.as_bytes(), pos);
    if c_end > pos {
        return Some(c_end);
    }
    let (c0, next0) = next_char_at(text, pos)?;
    let can_prefix = c0 != '\r' && c0 != '\n' && !is_uni_letter(c0) && !is_uni_number(c0);
    let scan_words = |mut cur: usize| -> usize {
        loop {
            while let Some((c, next)) = next_char_at(text, cur) {
                if is_uni_letter(c) || is_uni_mark(c) {
                    cur = next;
                } else {
                    break;
                }
            }
            if let Some((' ', after_sp)) = next_char_at(text, cur)
                && let Some((c2, after_c2)) = next_char_at(text, after_sp)
                && is_uni_letter(c2)
            {
                cur = after_c2;
                continue;
            }
            break;
        }
        cur
    };
    if can_prefix {
        if let Some((c1, after_c1)) = next_char_at(text, next0)
            && is_uni_letter(c1)
        {
            return Some(scan_words(after_c1));
        }
    } else if is_uni_letter(c0) {
        return Some(scan_words(next0));
    }

    if is_uni_number(c0) {
        return Some(next0);
    }

    let punct_start = if c0 == ' ' { next0 } else { pos };
    if let Some((cp, mut cur)) = next_char_at(text, punct_start)
        && !cp.is_whitespace()
        && !is_uni_letter(cp)
        && !is_uni_number(cp)
    {
        while let Some((c, next)) = next_char_at(text, cur) {
            if c.is_whitespace() || is_uni_letter(c) || is_uni_number(c) {
                break;
            }
            cur = next;
        }
        // `[\r\n/]?` consumes at most one trailing CR/LF (`/` was already consumed above).
        if let Some((c, next)) = next_char_at(text, cur)
            && matches!(c, '\r' | '\n')
        {
            cur = next;
        }
        return Some(cur);
    }

    scan_ws_utf8(text, pos, false, true)
}

fn deepseek_stage2_utf8_next(text: &str, pos: usize) -> Option<usize> {
    let bytes = text.as_bytes();
    let b0 = bytes[pos];
    // Branch 1: `[ASCII punct][A-Za-z]+`
    if b0.is_ascii_punctuation() && pos + 1 < bytes.len() && bytes[pos + 1].is_ascii_alphabetic() {
        let mut i = pos + 2;
        while i < bytes.len() && bytes[i].is_ascii_alphabetic() {
            i += 1;
        }
        return Some(i);
    }
    let (c0, next0) = next_char_at(text, pos)?;
    // Branch 2: `[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+`
    let can_prefix = c0 != '\r' && c0 != '\n' && !is_uni_letter(c0) && !is_uni_punct_or_sym(c0);
    if can_prefix {
        if let Some((c1, mut cur)) = next_char_at(text, next0)
            && (is_uni_letter(c1) || is_uni_mark(c1))
        {
            while let Some((c, next)) = next_char_at(text, cur) {
                if !(is_uni_letter(c) || is_uni_mark(c)) {
                    break;
                }
                cur = next;
            }
            return Some(cur);
        }
        if is_uni_mark(c0) {
            return Some(next0);
        }
    } else if is_uni_letter(c0) {
        let mut cur = next0;
        while let Some((c, next)) = next_char_at(text, cur) {
            if !(is_uni_letter(c) || is_uni_mark(c)) {
                break;
            }
            cur = next;
        }
        return Some(cur);
    }
    punct_or_space(text, pos, c0, next0)
}

#[inline]
fn punct_or_space(text: &str, pos: usize, c0: char, next0: usize) -> Option<usize> {
    // Branch 3: ` ?[\p{P}\p{S}]+[\r\n]*`
    let punct_start = if c0 == ' ' { next0 } else { pos };
    if let Some((cp, mut cur)) = next_char_at(text, punct_start)
        && is_uni_punct_or_sym(cp)
    {
        while let Some((c, next)) = next_char_at(text, cur) {
            if !is_uni_punct_or_sym(c) {
                break;
            }
            cur = next;
        }
        while let Some((c, next)) = next_char_at(text, cur) {
            if matches!(c, '\r' | '\n') {
                cur = next;
            } else {
                break;
            }
        }
        return Some(cur);
    }
    // Branch 4: `\s*[\r\n]+|\s+(?!\S)|\s+`
    if c0.is_whitespace() {
        return scan_ws_utf8(text, pos, false, true);
    }
    None
}

fn gpt2_bytelevel_utf8_next(text: &str, pos: usize) -> Option<usize> {
    let bytes = text.as_bytes();
    let n = bytes.len();
    if bytes[pos] == b'\'' && pos + 1 < n {
        let b1 = bytes[pos + 1];
        if matches!(b1, b's' | b't' | b'm' | b'd') {
            return Some(pos + 2);
        }
        if pos + 2 < n
            && matches!(
                (b1, bytes[pos + 2]),
                (b'r', b'e') | (b'v', b'e') | (b'l', b'l')
            )
        {
            return Some(pos + 3);
        }
    }
    let (c0, next0) = next_char_at(text, pos)?;
    let body_start = if c0 == ' ' { next0 } else { pos };
    if let Some((cb, mut cur)) = next_char_at(text, body_start) {
        if is_uni_letter(cb) {
            while let Some((c, next)) = next_char_at(text, cur) {
                if !is_uni_letter(c) {
                    break;
                }
                cur = next;
            }
            return Some(cur);
        }
        if is_uni_number(cb) {
            while let Some((c, next)) = next_char_at(text, cur) {
                if !is_uni_number(c) {
                    break;
                }
                cur = next;
            }
            return Some(cur);
        }
        if !cb.is_whitespace() {
            while let Some((c, next)) = next_char_at(text, cur) {
                if c.is_whitespace() || is_uni_letter(c) || is_uni_number(c) {
                    break;
                }
                cur = next;
            }
            return Some(cur);
        }
    }
    scan_ws_utf8(text, pos, false, false)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn merge_cache_compares_complete_pieces_on_collision() {
        assert!(MergeCache::<usize>::for_len(MERGE_CACHE_THRESHOLD - 1).is_none());
        let mut cache = MergeCache::for_len(MERGE_CACHE_THRESHOLD).unwrap();
        // Same length and two bytes on each end. A partial match is not enough.
        assert_eq!(cache.count(b"abcde", || 2), 2);
        assert_eq!(cache.count(b"abcde", || unreachable!()), 2);
        assert_eq!(cache.count(b"abXde", || 4), 4);
        assert_eq!(cache.count(b"abcde", || 2), 2);
    }

    #[test]
    fn cache_preserves_state_and_does_not_store_failed_counts() {
        let mut cache = MergeCache::new();
        assert_eq!(cache.try_count(b"piece", || Err("invalid")), Err("invalid"));
        assert_eq!(cache.count(b"piece", || (2_u64, true)), (2, true));
        // A failed collision must not overwrite a previous success.
        assert_eq!(cache.try_count(b"piXce", || Err(7)), Err(7));
        assert_eq!(cache.count(b"piece", || unreachable!()), (2, true));
        // Very short fragments always take the direct path.
        assert_eq!(cache.count(b"xy", || (1, false)), (1, false));
        assert_eq!(cache.count(b"xy", || (2, true)), (2, true));
    }

    #[test]
    fn dense_and_sparse_byte_pair_ranks_agree() {
        let all: Vec<_> = (0..=u16::MAX).map(u16::to_le_bytes).collect();
        let entries = all
            .iter()
            .enumerate()
            .filter(|(i, _)| i % 2 == 0)
            .map(|(i, pair)| (pair.as_slice(), i as Rank));
        let sparse = RankTable::from_entries(PAIR_KEYS / 2, entries.clone()).unwrap();
        let dense = RankTable::from_entries(PAIR_KEYS, entries).unwrap();
        assert!(sparse.pairs.is_empty());
        assert_eq!(dense.pairs.len(), PAIR_KEYS);
        assert_eq!(dense.max_token_bytes, 2);
        for (i, pair) in all.iter().enumerate() {
            let expected = (i % 2 == 0).then_some(i as Rank);
            for table in [&sparse, &dense] {
                assert_eq!(table.get(pair), expected);
                assert_eq!(table.is_single_token_fast(pair), expected.is_some());
            }
        }
    }

    #[test]
    fn short_piece_keys_preserve_every_byte_and_the_length() {
        // Every position, including the overlap, must round-trip. Adjacent
        // guard bytes ensure the key depends only on the given slice.
        for len in 2..=7 {
            for pos in 0..len {
                for value in 0..=u8::MAX {
                    let mut src = [0xab; 9];
                    src[1 + pos] = value;
                    let piece = &src[1..=len];
                    let mut expected = [0; 8];
                    expected[0] = len as u8;
                    expected[1..=len].copy_from_slice(piece);
                    let packed = pack_short_7(piece);
                    assert_eq!(packed.to_le_bytes(), expected);
                    assert!(hot_short_index(packed) < HOT_SHORT_SIZE);
                }
            }
        }
    }

    #[test]
    fn split_keeps_long_gaps_intact_and_marks_the_next_prefix() {
        for pattern in [GapPattern::DeepSeek, GapPattern::Flint] {
            let gap = "\u{200b}".repeat(32_768);
            // The last unmatched scalar before a letter or mark belongs to the
            // next word. Punctuation cannot absorb that prefix.
            for suffix in ["한글", "\u{301}x", "!", ""] {
                let text = format!("{gap}{suffix}");
                let gap_end = gap.len() - if matches!(suffix, "!" | "") { 0 } else { 3 };
                for isolated in [true, false] {
                    let mut parts = Vec::new();
                    assert!(pattern.visit(&text, isolated, |a, b| {
                        parts.push(a..b);
                        true
                    }));
                    let mut expected = Vec::new();
                    if isolated {
                        expected.push(0..gap_end);
                    }
                    if !suffix.is_empty() {
                        expected.push(gap_end..text.len());
                    }
                    assert_eq!(parts, expected);
                }
            }
            let mut seen = 0;
            assert!(!pattern.visit("abc\0\0!x", true, |_, _| {
                seen += 1;
                seen < 2
            }));
            assert_eq!(seen, 2);
        }
    }

    #[test]
    fn all_ascii_scanners_match_fancy_regex_exhaustively() {
        let patterns: &[(&str, &str)] = &[
            ("o200k", O200K_BASE_PAT_STR),
            ("cl100k", CL100K_BASE_PAT_STR),
            ("llama3", LLAMA3_PAT_STR),
            ("tekken_v7", TEKKEN_V7_PAT_STR),
            ("tekken_large4", TEKKEN_LARGE4_PAT_STR),
            ("kimi", KIMI_PAT_STR),
            ("qwen_7b", QWEN_7B_PAT_STR),
            ("qwen_4", QWEN_4_PAT_STR),
            ("ling", LING_PAT_STR),
            ("k2_horizon", K2_HORIZON_PAT_STR),
            ("minicpm5", MINICPM5_PAT_STR),
            ("deepseek_stage2", DEEPSEEK_STAGE2_PAT_STR),
            ("flint_stage2", FLINT_STAGE2_PAT_STR),
            ("deepseek_stage2_literal", DEEPSEEK_STAGE2_LITERAL_PAT_STR),
            ("gpt2_bytelevel", GPT2_BYTELEVEL_PAT_STR),
            ("exaone_4_5", EXAONE_4_5_PAT_STR),
            ("motif_3", MOTIF_3_PAT_STR),
        ];
        let compiled: Vec<(&str, Regex, AsciiFastPath)> = patterns
            .iter()
            .map(|&(name, pat)| {
                let fp = CoreBPE::detect_fast_path(pat);
                assert!(fp != AsciiFastPath::None, "missing fast path for {name}");
                (name, Regex::new(pat).unwrap(), fp)
            })
            .collect();

        let check = |s: &str| {
            for (name, re, fp) in &compiled {
                let expected: Vec<&str> = re.find_iter(s).map(|m| m.unwrap().as_str()).collect();
                let mut actual = Vec::new();
                if let AsciiFastPath::Gapped(pattern) = fp {
                    assert!(pattern.visit(s, false, |start, end| {
                        actual.push(&s[start..end]);
                        true
                    }));
                    assert_eq!(actual, expected, "{name} mismatch on {s:?}");
                    continue;
                }
                let mut pos = 0;
                while pos < s.len() {
                    if let Some(end) = scan_ascii_piece(*fp, s, pos) {
                        actual.push(&s[pos..end]);
                        pos = end;
                    } else if let Some(m) = re.find_from_pos(s, pos).unwrap() {
                        actual.push(&s[m.start()..m.end()]);
                        pos = m.end();
                    } else {
                        break;
                    }
                }
                assert_eq!(actual, expected, "{name} mismatch on {s:?}");
            }
        };

        // Targeted tricky cases: contractions, casing, whitespace, newlines, slashes, punctuation, C0 controls.
        for case in [
            "",
            "hello world",
            " aBc",
            " 's 42 !\r\n",
            " 한글 A\u{0301} \u{0301}b",
            " ABc",
            " ABC",
            " A's",
            " a's",
            "'s",
            "''s",
            "I'LL don't we'RE they'VE",
            "   hello   world   ",
            " \n \r\n x",
            "  !\n///",
            "\t! 12345 67",
            "\x0b\x0c\t\r\n   test",
            "fn main() { println!(\"ok\"); }\n",
            "Hello world FOO Bar's a b c  x\r\n한국어 영어 café",
            "!\r\n!\n!",
            "A b C d E F",
            "foo BAR baz",
            "FOO BAR's foo bar's",
            "Hello\u{0301} world\u{0301}",
        ] {
            check(case);
        }

        // All 128 ASCII single bytes and 2-byte pairs of tricky classes.
        let sample_bytes: &[u8] = b" \t\n\r\x0b\x0c'!./09AaZz\x00\x7f";
        for &a in sample_bytes {
            for &b in sample_bytes {
                for &c in sample_bytes {
                    let triple = [a, b, c];
                    check(std::str::from_utf8(&triple).unwrap());
                }
            }
        }

        // 2,000 randomized ASCII strings.
        let mut seed = 0x1234_5678_9abc_def0u64;
        let mut next = || {
            seed = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = seed;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        };
        for _ in 0..2_000 {
            let len = (next() as usize) % 64;
            let bytes: Vec<u8> = (0..len).map(|_| (next() & 0x7f) as u8).collect();
            check(std::str::from_utf8(&bytes).unwrap());
        }

        // 2,000 randomized mixed-Unicode strings (combining marks, NBSP, CJK, Arabic digits, emoji, contractions, whitespace).
        let mixed_pieces = [
            "hello",
            " ",
            "  ",
            "\t",
            "\n",
            "\r\n",
            "'s",
            "'RE",
            "'\u{017F}",
            "!",
            "/",
            "123",
            "a",
            "A",
            "Café",
            "e\u{0301}",
            "\u{200c}",
            "\u{200d}",
            "\u{00a0}",
            "\u{3000}",
            "東京",
            "فارسی",
            "١٢",
            "🧪",
            "👨‍👩‍👧‍👦",
            "—",
        ];
        for _ in 0..2_000 {
            let count = 1 + ((next() as usize) % 16);
            let mut s = String::new();
            for _ in 0..count {
                s.push_str(mixed_pieces[(next() as usize) % mixed_pieces.len()]);
            }
            check(&s);
        }
    }

    #[test]
    fn unicode_categories_match_fancy_regex_all_scalars() {
        let re_l = Regex::new(r"^\p{L}$").unwrap();
        let re_m = Regex::new(r"^\p{M}$").unwrap();
        let re_n = Regex::new(r"^\p{N}$").unwrap();
        let re_ps = Regex::new(r"^[\p{P}\p{S}]$").unwrap();
        let re_ws = Regex::new(r"^\s$").unwrap();
        let mut buf = [0u8; 4];
        for cp in 0u32..=0x10_FFFF {
            let Some(c) = char::from_u32(cp) else {
                continue;
            };
            let s = c.encode_utf8(&mut buf);
            assert_eq!(is_uni_letter(c), re_l.is_match(s).unwrap(), "L U+{cp:04X}");
            assert_eq!(is_uni_mark(c), re_m.is_match(s).unwrap(), "M U+{cp:04X}");
            assert_eq!(is_uni_number(c), re_n.is_match(s).unwrap(), "N U+{cp:04X}");
            assert_eq!(
                is_uni_punct_or_sym(c),
                re_ps.is_match(s).unwrap(),
                "PS U+{cp:04X}"
            );
            assert_eq!(
                c.is_whitespace(),
                re_ws.is_match(s).unwrap(),
                "WS U+{cp:04X}"
            );
        }
    }

    #[cfg(feature = "bundled-openai")]
    #[test]
    fn merge_parts_large_matches_reference_and_handles_pathological_runs() {
        let bpe = o200k_base_singleton().unwrap();
        let naive = |piece: &[u8]| -> Vec<usize> {
            let mut parts: Vec<(usize, Rank)> = Vec::with_capacity(piece.len() + 1);
            let mut min_rank = (Rank::MAX, usize::MAX);
            for i in 0..piece.len() - 1 {
                let rank = bpe.table.get(&piece[i..i + 2]).unwrap_or(Rank::MAX);
                if rank < min_rank.0 {
                    min_rank = (rank, i);
                }
                parts.push((i, rank));
            }
            parts.push((piece.len() - 1, Rank::MAX));
            parts.push((piece.len(), Rank::MAX));
            while min_rank.0 != Rank::MAX {
                let i = min_rank.1;
                if i > 0 {
                    parts[i - 1].1 = if i + 2 < parts.len() {
                        bpe.table
                            .get(&piece[parts[i - 1].0..parts[i + 2].0])
                            .unwrap_or(Rank::MAX)
                    } else {
                        Rank::MAX
                    };
                }
                parts[i].1 = if i + 3 < parts.len() {
                    bpe.table
                        .get(&piece[parts[i].0..parts[i + 3].0])
                        .unwrap_or(Rank::MAX)
                } else {
                    Rank::MAX
                };
                parts.remove(i + 1);
                min_rank = (Rank::MAX, usize::MAX);
                for (j, &(_, r)) in parts[..parts.len() - 1].iter().enumerate() {
                    if r < min_rank.0 {
                        min_rank = (r, j);
                    }
                }
            }
            parts.into_iter().map(|(pos, _)| pos).collect()
        };

        let samples: Vec<Vec<u8>> = vec![
            b" ".repeat(257),
            b"a".repeat(311),
            b"supercalifragilisticexpialidocious".repeat(8),
            b"0123456789abcdefABCDEF+/=".repeat(12),
            "南山東京Café🧪".repeat(20).into_bytes(),
        ];
        for s in &samples {
            let fast: Vec<usize> = bpe
                .merge_parts_large(s)
                .into_iter()
                .map(|(p, _)| p)
                .collect();
            assert_eq!(fast, naive(s), "mismatch on len={}", s.len());
        }

        // Randomized byte sequences (len 2..=320) verifying exact equivalence.
        let mut seed = 0x0b0e_1a46_5eed_2026u64;
        let mut next = || {
            seed = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = seed;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        };
        let alphabet = b" abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789=_/\n\t";
        for len in 2..=320 {
            let piece: Vec<u8> = (0..len)
                .map(|_| alphabet[(next() as usize) % alphabet.len()])
                .collect();
            let fast: Vec<usize> = bpe
                .merge_parts_large(&piece)
                .into_iter()
                .map(|(p, _)| p)
                .collect();
            let expected = naive(&piece);
            assert_eq!(fast, expected);
            let mut spans = Vec::new();
            bpe.merge_spans(0, &piece, &mut spans);
            let offsets: Vec<_> = std::iter::once(0)
                .chain(spans.iter().map(|span| span.end))
                .collect();
            assert_eq!(offsets, expected);
            if bpe.table.get(&piece).is_none() {
                assert_eq!(bpe.merge_count(&piece), spans.len());
            }
        }

        // Pathological 200 KB single-token runs must complete in milliseconds, not seconds/minutes.
        let spaces_200k = " ".repeat(200_000);
        let a_200k = "a".repeat(200_000);
        assert!(bpe.count_ordinary(&spaces_200k) > 0);
        assert!(bpe.count_ordinary(&a_200k) > 0);
    }

    #[test]
    fn rank_table_parallel_from_arena_spans_matches_serial_and_rejects_duplicates() {
        let mut arena = Vec::new();
        let mut spans: Vec<(u32, u32, Rank)> = Vec::with_capacity(40_000);
        let mut rank = 0u32;
        for b in 0..=255u8 {
            let s = arena.len() as u32;
            arena.push(b);
            spans.push((s, s + 1, rank));
            rank += 1;
        }
        // 2-byte pairs
        for i in 0..2_000u32 {
            let s = arena.len() as u32;
            arena.push((i % 251) as u8);
            arena.push(((i / 251) % 251) as u8);
            spans.push((s, s + 2, rank));
            rank += 1;
        }
        // 3..=8-byte inline tokens + >8-byte arena tokens
        for i in 0..38_000u32 {
            let s = arena.len() as u32;
            if i < 24_000 {
                arena.extend_from_slice(format!("t{i:05}").as_bytes());
            } else {
                arena.extend_from_slice(format!("long_ranked_token_{i:06}").as_bytes());
            }
            let e = arena.len() as u32;
            spans.push((s, e, rank));
            rank += 1;
        }
        let serial = RankTable::from_entries_inner(
            spans.len(),
            spans
                .iter()
                .map(|&(s, e, r)| (&arena[s as usize..e as usize], r)),
            true,
        )
        .unwrap();
        let par = RankTable::from_arena_spans(&arena, &spans, true).unwrap();
        assert!(par.all_single_bytes());
        assert_eq!(par.max_token_bytes, serial.max_token_bytes);
        for &(s, e, r) in &spans {
            let k = &arena[s as usize..e as usize];
            assert_eq!(par.get(k), Some(r), "missing key {:?}", k);
            assert_eq!(par.is_single_token_fast(k), serial.is_single_token_fast(k));
        }
        assert_eq!(par.get(b"not_in_rank_table"), None);

        // Duplicate 2-byte, inline <=8-byte, and >8-byte arena tokens must all be rejected.
        for dup_idx in [300usize, 5_000, 30_000] {
            let mut bad = spans.clone();
            let (s, e, _) = spans[dup_idx];
            bad.push((s, e, rank));
            assert!(
                RankTable::from_arena_spans(&arena, &bad, true).is_err(),
                "expected duplicate rejection at index {dup_idx}"
            );
        }
    }

    #[test]
    fn span_cache_replays_exact_spans_handles_collisions_and_skips_non_contiguous() {
        let mut cache = SpanCache::new();
        let mut out = Vec::new();
        let mut calls = 0usize;

        let piece_a = b"hello_world";
        cache.emit(10, piece_a, &mut out, |base, _, o| {
            calls += 1;
            o.push(base..base + 5);
            o.push(base + 5..base + 6);
            o.push(base + 6..base + 11);
        });
        assert_eq!(calls, 1);
        assert_eq!(out, vec![10..15, 15..16, 16..21]);

        out.clear();
        cache.emit(100, piece_a, &mut out, |_, _, _| {
            calls += 1;
        });
        assert_eq!(calls, 1, "expected SpanCache hit");
        assert_eq!(out, vec![100..105, 105..106, 106..111]);

        // Pieces sharing identical prefix/suffix/len hash to the same slot but must never collide.
        let piece_b = b"heXYZ_woXld";
        assert_eq!(piece_a.len(), piece_b.len());
        out.clear();
        cache.emit(200, piece_b, &mut out, |base, _, o| {
            calls += 1;
            o.push(base..base + 2);
            o.push(base + 2..base + 11);
        });
        assert_eq!(calls, 2);
        assert_eq!(out, vec![200..202, 202..211]);

        // Non-contiguous emitted ranges (e.g. byte-fallback on multibyte UTF-8) must not be cached.
        let piece_c = b"non_contig";
        out.clear();
        cache.emit(300, piece_c, &mut out, |base, _, o| {
            calls += 1;
            o.push(base..base + 4);
            o.push(base..base + 4);
            o.push(base + 4..base + 10);
        });
        let before_calls = calls;
        out.clear();
        cache.emit(400, piece_c, &mut out, |base, _, o| {
            calls += 1;
            o.push(base..base + 4);
            o.push(base..base + 4);
            o.push(base + 4..base + 10);
        });
        assert_eq!(
            calls,
            before_calls + 1,
            "non-contiguous spans must not cache"
        );
    }

    #[test]
    fn core_bpe_tiered_merge_spans_and_large_heap_match_reference() {
        let mut entries: Vec<(Vec<u8>, Rank)> =
            (0u8..=255).map(|b| (vec![b], Rank::from(b))).collect();
        for (r, tok) in (256u32..).zip([
            b"ab".as_slice(),
            b"bc",
            b"abc",
            b"aa",
            b"aaaa",
            b"aaaaaaaa",
            b"abcabc",
            b"cd",
            b"abcd",
            b"xy",
            b"xyz",
            "é".as_bytes(),
        ]) {
            entries.push((tok.to_vec(), r));
        }
        let table = RankTable::from_entries(
            entries.len(),
            entries.iter().map(|(k, v)| (k.as_slice(), *v)),
        )
        .unwrap();
        let bpe = CoreBPE {
            table,
            pattern: O200K_BASE_PAT_STR.to_owned(),
            regex: OnceLock::new(),
            special_literals: Vec::new(),
            special_matcher: OnceLock::new(),
            fast_ascii: CoreBPE::detect_fast_path(O200K_BASE_PAT_STR),
        };

        // Cover every stack tier (<=15, 16..=31, 32..=63, 64..=128) and the >128 large heap path.
        let samples: Vec<Vec<u8>> = vec![
            b"a".to_vec(),
            b"ab".to_vec(),
            b"abcabcd".to_vec(),
            b"abcabcabcdabcab".to_vec(),           // 15B
            b"abcabcabcdabcabc".to_vec(),          // 16B
            b"a".repeat(31),                       // 31B
            b"abcabcdxyz".repeat(4),               // 40B
            b"a".repeat(63),                       // 63B
            b"abcabcd".repeat(10),                 // 70B
            b"a".repeat(128),                      // 128B
            b"a".repeat(129),                      // 129B (large heap)
            "abcabcdéxyz".repeat(18).into_bytes(), // >190B mixed UTF-8 (large heap)
        ];
        for bytes in &samples {
            let expected_parts = bpe.merge_parts_vec(bytes);
            let expected_spans: Vec<std::ops::Range<usize>> = expected_parts
                .windows(2)
                .map(|w| (17 + w[0].0)..(17 + w[1].0))
                .collect();
            let count = if bpe.table.is_single_token_fast(bytes) {
                1
            } else {
                bpe.merge_count(bytes)
            };
            assert_eq!(
                count,
                expected_spans.len(),
                "merge_count len={}",
                bytes.len()
            );
            let mut spans = Vec::new();
            bpe.merge_spans(17, bytes, &mut spans);
            assert_eq!(spans, expected_spans, "merge_spans len={}", bytes.len());
            if bytes.len() >= 2 {
                assert_eq!(
                    bpe.merge_parts_large_count(bytes),
                    expected_spans.len(),
                    "merge_parts_large_count len={}",
                    bytes.len()
                );
                let mut large_spans = Vec::new();
                bpe.merge_parts_large_spans(17, bytes, &mut large_spans);
                assert_eq!(
                    large_spans,
                    expected_spans,
                    "merge_parts_large_spans len={}",
                    bytes.len()
                );
            }
        }
    }

    #[test]
    fn punct_and_digit_inline_space_seams_match_unsplit_across_all_nl_safe_scanners() {
        type Scanner = fn(&[u8], usize) -> Option<usize>;
        let scanners: [(&str, Scanner); 6] = [
            ("o200k", o200k_ascii_next_safe),
            ("llama3", |s, p| {
                leading_contraction_ascii_next_safe(s, p, DigitMode::UpTo3, true)
            }),
            ("exaone45", exaone45_ascii_next_safe),
            ("motif3", motif3_ascii_next_safe),
            ("deepseek", deepseek_stage2_ascii_next_safe),
            ("flint", |s, p| {
                let text = std::str::from_utf8(s).unwrap();
                GapPattern::Flint.next(text, p)
            }),
        ];
        let tokenize = |f: fn(&[u8], usize) -> Option<usize>, s: &[u8]| -> Vec<Vec<u8>> {
            let mut out = Vec::new();
            let mut pos = 0;
            while pos < s.len() {
                if let Some(end) = f(s, pos) {
                    out.push(s[pos..end].to_vec());
                    pos = end;
                } else {
                    out.push(vec![s[pos]]);
                    pos += 1;
                }
            }
            out
        };
        for &(name, f) in &scanners {
            for prev in 0x21u8..0x7f {
                if !((prev.is_ascii_punctuation() && prev != b'\'') || prev.is_ascii_digit()) {
                    continue;
                }
                for next in 0x21u8..0x7f {
                    if is_ascii_ws(next) || next == b'/' || next == b'\'' {
                        continue;
                    }
                    let full = [b'a', prev, b' ', next, b'b'];
                    let left = &full[..2];
                    let right = &full[2..];
                    let mut combined = tokenize(f, left);
                    combined.extend(tokenize(f, right));
                    assert_eq!(
                        tokenize(f, &full),
                        combined,
                        "seam mismatch for {name} on prev={:?} next={:?}",
                        prev as char,
                        next as char
                    );
                }
            }
        }
    }
}
