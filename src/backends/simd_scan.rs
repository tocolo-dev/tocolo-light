//! Optional, zero-`unsafe`, portable 64-byte block-SIMD ASCII pretokenizers powered by
//! `fearless_simd` (enabled by the `simd` Cargo feature; compiles to zero-overhead scalar
//! stubs when `simd` is disabled).
//!
//! # Safety & Portability Design
//! - **Zero `unsafe` in `tocolo`**: Enforced by `#[forbid(unsafe_code)]` on this module.
//! - **Single portable kernel**: One `u8x64<S>` / `mask8x64<S>` implementation compiles cleanly
//!   across ARM64 NEON, x86-64 SSE2/SSE4.2/AVX2/Ice Lake AVX-512 (automatically keeping Skylake-SP
//!   / AWS `m5` on light integer AVX2), WebAssembly `simd128` (`-C target-feature=+simd128`), and
//!   returns `TooShort`/`None` immediately when `simd` is disabled or `Level::is_fallback()`.
//! - **Hoisted dispatch level**: Callers construct [`SimdLevel::detect()`] once per slice/document
//!   so x86-64 never repeats `LazyLock` CPU-feature checks inside the 64-byte block loop.
//!
//! # Soundness of the Guard Band
//! Every 64-byte block enforces `end <= limit - 4` (where `limit == 64` for all-ASCII blocks, or
//! `limit == first_non_ascii` for mixed blocks with an ASCII prefix of at least 20 bytes). Keeping
//! at least 4 verified ASCII bytes after `end` guarantees that contractions (`'re`/`'ve`/`'ll`),
//! digit lookaheads (`RightGroup3`, `Unlimited`), whitespace lookaheads (`\s+(?!\S)`), and UTF-8
//! combining-mark boundaries never read across a block edge or into a non-ASCII byte.

use super::bpe::{DigitMode, match_contraction};

/// Cached runtime SIMD dispatch level, hoisted once per slice/document by callers.
#[derive(Clone, Copy)]
pub(crate) struct SimdLevel {
    #[cfg(feature = "simd")]
    level: Option<fearless_simd::Level>,
}

impl SimdLevel {
    /// Compile-time check whether the `simd` Cargo feature is enabled.
    #[inline(always)]
    pub(crate) const fn is_compiled() -> bool {
        cfg!(feature = "simd")
    }

    /// Detect the best SIMD level available on the current CPU (zero-cost no-op without `simd`).
    #[inline(always)]
    pub(crate) fn detect() -> Self {
        Self {
            #[cfg(feature = "simd")]
            level: {
                let lv = fearless_simd::Level::new();
                (!lv.is_fallback()).then_some(lv)
            },
        }
    }

    /// Detect SIMD only when `enable` is true; otherwise return the inactive level
    /// without executing any runtime CPU-feature probe.
    #[inline(always)]
    pub(crate) fn detect_if(enable: bool) -> Self {
        let _ = enable;
        Self {
            #[cfg(feature = "simd")]
            level: if enable {
                let lv = fearless_simd::Level::new();
                (!lv.is_fallback()).then_some(lv)
            } else {
                None
            },
        }
    }

    /// Returns `true` when hardware SIMD is active for this target and feature set.
    #[inline(always)]
    pub(crate) fn is_active(self) -> bool {
        #[cfg(feature = "simd")]
        {
            self.level.is_some()
        }
        #[cfg(not(feature = "simd"))]
        {
            false
        }
    }
}

/// 64-byte ASCII 5-mask layout for `SplitCase` (`o200k_base`, Tekken, Kimi, etc.).
#[derive(Clone, Copy)]
struct SplitMasks5 {
    upper: u64,
    lower: u64,
    digit: u64,
    ws: u64,
    nl: u64,
    /// Number of valid leading ASCII bytes in the 64-byte block (`20..=64`).
    ascii_len: usize,
}

/// 64-byte ASCII 4-mask layout for `LeadingContraction` (`cl100k_base`, Qwen, Llama, GLM, etc.)
/// and `Exaone45`.
#[derive(Clone, Copy)]
struct LeadingMasks4 {
    alpha: u64,
    digit: u64,
    ws: u64,
    nl: u64,
    /// Number of valid leading ASCII bytes in the 64-byte block (`20..=64`).
    ascii_len: usize,
}

/// 64-byte ASCII 3-mask layout for `Gpt2ByteLevel` (Cohere Command-A, EXAONE-4.0, Whisper, Granite).
#[derive(Clone, Copy)]
struct Gpt2Masks3 {
    alpha: u64,
    digit: u64,
    ws: u64,
    /// Number of valid leading ASCII bytes in the 64-byte block (`20..=64`).
    ascii_len: usize,
}

/// 64-byte all-ASCII 5-mask layout for fused DeepSeek (`[Digits, NonAsciiRun, DeepSeek]`).
#[derive(Clone, Copy)]
struct DeepSeekMasks5 {
    alpha: u64,
    digit: u64,
    ws: u64,
    nl: u64,
    punct: u64,
}

/// 64-byte all-ASCII 4-mask layout for `ClaudeModern` `AsciiRuns`.
#[derive(Clone, Copy)]
pub(crate) struct ClaudeAsciiMasks4 {
    pub(crate) wordy: u64,
    pub(crate) digit: u64,
    pub(crate) space: u64,
    pub(crate) punct: u64,
}

/// 64-byte control-free ASCII 3-mask layout for BERT `WordPiece` (`count_ascii_slice`).
#[derive(Clone, Copy)]
pub(crate) struct BertAsciiMasks3 {
    /// Delimiters (`whitespace | punctuation`): word runs are contiguous zero bits.
    pub(crate) delim: u64,
    /// ASCII punctuation (`class == 3`): each set bit contributes exactly 1 token.
    pub(crate) punct: u64,
    /// ASCII uppercase (`A..=Z`, zeroed when `!lowercase`).
    pub(crate) upper: u64,
}

/// Minimum ASCII prefix length in a mixed block worth classifying with SIMD.
#[cfg(feature = "simd")]
const MIN_MIXED_ASCII_PREFIX: usize = 20;

/// Unit emitted by a 64-byte SIMD block scanner.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SimdEmit {
    /// A normal pre-tokenized byte range `bytes[start..end]`.
    Piece(usize, usize),
    /// A contiguous run of single-token ASCII digits `bytes[start..end]` (`end - start` tokens).
    DigitRun(usize, usize),
}

/// Outcome of attempting to scan one 64-byte block at `base`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BlockOutcome {
    /// Consumed `n` bytes (`1..=60`) inside an all-ASCII 64-byte block.
    Consumed(usize),
    /// Consumed `consumed` bytes from an ASCII prefix, with the first non-ASCII byte at
    /// `base + non_ascii_off` (`consumed < non_ascii_off < 64`).
    PartialNonAscii {
        consumed: usize,
        non_ascii_off: usize,
    },
    /// Callback requested early termination (e.g. `truncate` or `fits` hit its budget).
    Stopped,
    /// Block is all-ASCII (or has a long ASCII prefix), but the piece at `base` exceeds the guard.
    LongPiece,
    /// Fewer than 64 bytes remain in the slice (or SIMD is unavailable on this target).
    TooShort,
    /// Block contains a non-ASCII byte within the first `< 20` bytes at `base + offset`.
    NonAscii(usize),
}

/// Advance past a non-ASCII byte at `bytes[idx]` and any contiguous trailing non-ASCII bytes
/// so callers never waste SIMD retries inside a multi-byte UTF-8 or CJK run.
#[inline(always)]
pub(crate) fn skip_non_ascii_run(bytes: &[u8], mut idx: usize) -> usize {
    while idx < bytes.len() && bytes[idx] >= 0x80 {
        idx += 1;
    }
    idx
}

#[cfg(feature = "simd")]
mod arch {
    use super::{
        BertAsciiMasks3, ClaudeAsciiMasks4, DeepSeekMasks5, Gpt2Masks3, LeadingMasks4,
        MIN_MIXED_ASCII_PREFIX, SimdLevel, SplitMasks5,
    };
    use fearless_simd::{Level, Simd, dispatch, i8x16, i8x64, mask8x64, prelude::*, u8x64};

    #[inline(always)]
    fn in_range<S: Simd>(v: u8x64<S>, lo: u8, span: u8) -> mask8x64<S> {
        (v - lo).simd_le(span)
    }

    #[inline(always)]
    fn has_non_ascii<S: Simd>(v: u8x64<S>) -> bool {
        let (lo, hi) = v.split();
        let (a, b) = lo.split();
        let (c, d) = hi.split();
        i8x16::from_bytes((a | b) | (c | d)).simd_lt(0).any_true()
    }

    #[inline(always)]
    fn load_ascii_prefix<S: Simd>(simd: S, chunk: &[u8; 64]) -> Result<(u8x64<S>, usize), usize> {
        let v = u8x64::simd_from(simd, *chunk);
        if !has_non_ascii(v) {
            return Ok((v, 64));
        }
        let first = i8x64::from_bytes(v)
            .simd_lt(0)
            .to_bitmask()
            .trailing_zeros() as usize;
        if first < MIN_MIXED_ASCII_PREFIX {
            Err(first)
        } else {
            Ok((v, first))
        }
    }

    #[inline(always)]
    fn classify_split_vec<S: Simd>(v: u8x64<S>, ascii_len: usize) -> SplitMasks5 {
        let upper = in_range(v, b'A', 25).to_bitmask();
        let lower = in_range(v, b'a', 25).to_bitmask();
        let digit = in_range(v, b'0', 9).to_bitmask();
        let ws = (v.simd_eq(b' ') | in_range(v, 9, 4)).to_bitmask();
        let nl = (v.simd_eq(b'\n') | v.simd_eq(b'\r')).to_bitmask();
        let valid = if ascii_len == 64 {
            u64::MAX
        } else {
            (1u64 << ascii_len) - 1
        };
        SplitMasks5 {
            upper: upper & valid,
            lower: lower & valid,
            digit: digit & valid,
            ws: ws & valid,
            nl: nl & valid,
            ascii_len,
        }
    }

    #[inline(always)]
    fn classify_split_simd<S: Simd>(simd: S, chunk: &[u8; 64]) -> Result<SplitMasks5, usize> {
        let (v, ascii_len) = load_ascii_prefix(simd, chunk)?;
        Ok(classify_split_vec(v, ascii_len))
    }

    #[inline(always)]
    fn classify_split_ascii_simd<S: Simd>(simd: S, chunk: &[u8; 64]) -> SplitMasks5 {
        classify_split_vec(u8x64::simd_from(simd, *chunk), 64)
    }

    #[inline(always)]
    fn classify_leading_simd<S: Simd>(simd: S, chunk: &[u8; 64]) -> Result<LeadingMasks4, usize> {
        let (v, ascii_len) = load_ascii_prefix(simd, chunk)?;
        let alpha = in_range(v | u8x64::splat(simd, 0x20), b'a', 25).to_bitmask();
        let digit = in_range(v, b'0', 9).to_bitmask();
        let ws = (v.simd_eq(b' ') | in_range(v, 9, 4)).to_bitmask();
        let nl = (v.simd_eq(b'\n') | v.simd_eq(b'\r')).to_bitmask();
        let valid = if ascii_len == 64 {
            u64::MAX
        } else {
            (1u64 << ascii_len) - 1
        };
        Ok(LeadingMasks4 {
            alpha: alpha & valid,
            digit: digit & valid,
            ws: ws & valid,
            nl: nl & valid,
            ascii_len,
        })
    }

    #[inline(always)]
    fn classify_gpt2_simd<S: Simd>(simd: S, chunk: &[u8; 64]) -> Result<Gpt2Masks3, usize> {
        let (v, ascii_len) = load_ascii_prefix(simd, chunk)?;
        let alpha = in_range(v | u8x64::splat(simd, 0x20), b'a', 25).to_bitmask();
        let digit = in_range(v, b'0', 9).to_bitmask();
        let ws = (v.simd_eq(b' ') | in_range(v, 9, 4)).to_bitmask();
        let valid = if ascii_len == 64 {
            u64::MAX
        } else {
            (1u64 << ascii_len) - 1
        };
        Ok(Gpt2Masks3 {
            alpha: alpha & valid,
            digit: digit & valid,
            ws: ws & valid,
            ascii_len,
        })
    }

    #[inline(always)]
    fn classify_deepseek_ascii_simd<S: Simd>(simd: S, chunk: &[u8; 64]) -> DeepSeekMasks5 {
        let v = u8x64::simd_from(simd, *chunk);
        let alpha = in_range(v | u8x64::splat(simd, 0x20), b'a', 25).to_bitmask();
        let digit = in_range(v, b'0', 9).to_bitmask();
        let ctrl_ws = in_range(v, 9, 4);
        let ws = (v.simd_eq(b' ') | ctrl_ws).to_bitmask();
        let nl = (v.simd_eq(b'\n') | v.simd_eq(b'\r')).to_bitmask();
        // Predictably 99.99% true on normal text: skips the 5th `to_bitmask()` without mispredicts.
        let clean = in_range(v, 0x20, 0x7e - 0x20) | ctrl_ws;
        let punct = if clean.all_true() {
            !(alpha | digit | ws)
        } else {
            in_range(v, 0x21, 0x7e - 0x21).to_bitmask() & !(alpha | digit)
        };
        DeepSeekMasks5 {
            alpha,
            digit,
            ws,
            nl,
            punct,
        }
    }

    #[inline(always)]
    fn classify_claude_ascii_simd<S: Simd>(simd: S, chunk: &[u8; 64]) -> ClaudeAsciiMasks4 {
        let v = u8x64::simd_from(simd, *chunk);
        let wordy = in_range(v | u8x64::splat(simd, 0x20), b'a', 25).to_bitmask();
        let digit = in_range(v, b'0', 9).to_bitmask();
        let ctrl_ws = in_range(v, 9, 4);
        let space = (v.simd_eq(b' ') | ctrl_ws).to_bitmask();
        let clean = in_range(v, 0x20, 0x7e - 0x20) | ctrl_ws;
        let punct = if clean.all_true() {
            !(wordy | digit | space)
        } else {
            in_range(v, 0x21, 0x7e - 0x21).to_bitmask() & !(wordy | digit)
        };
        ClaudeAsciiMasks4 {
            wordy,
            digit,
            space,
            punct,
        }
    }

    #[inline(always)]
    fn claude_ascii_norm_flags_simd<S: Simd>(simd: S, bytes: &[u8]) -> Option<u8> {
        let (chunks, tail) = bytes.as_chunks::<64>();
        let mut any_hi = u8x64::splat(simd, 0);
        let mut any_cr = mask8x64::splat(simd, false);
        let mut any_other = mask8x64::splat(simd, false);
        for chunk in chunks {
            let v = u8x64::simd_from(simd, *chunk);
            any_hi |= v;
            let clean = in_range(v, 0x20, 0x7e - 0x20) | v.simd_eq(b'\t') | v.simd_eq(b'\n');
            let is_cr = v.simd_eq(b'\r');
            any_cr |= is_cr;
            any_other |= !(clean | is_cr);
        }
        if has_non_ascii(any_hi) {
            return None;
        }
        let mut flags = u8::from(any_cr.any_true()) | (u8::from(any_other.any_true()) << 1);
        for &b in tail {
            if b >= 0x80 {
                return None;
            }
            flags |= u8::from(b == b'\r')
                | (u8::from(matches!(b, 0..=8 | 11..=12 | 14..=31 | 127)) << 1);
        }
        Some(flags)
    }

    #[inline(always)]
    fn find_first_claude_special_simd<S: Simd>(simd: S, bytes: &[u8]) -> usize {
        let (chunks, _) = bytes.as_chunks::<64>();
        let mut offset = 0usize;
        for chunk in chunks {
            let v = u8x64::simd_from(simd, *chunk);
            let clean = in_range(v, 0x20, 0x7e - 0x20) | v.simd_eq(b'\t') | v.simd_eq(b'\n');
            if !clean.all_true() {
                return offset + (!clean.to_bitmask()).trailing_zeros() as usize;
            }
            offset += 64;
        }
        while offset < bytes.len() && matches!(bytes[offset], b'\t' | b'\n' | 0x20..=0x7e) {
            offset += 1;
        }
        offset
    }

    #[inline(always)]
    fn classify_bert_ascii_simd<S: Simd>(
        simd: S,
        chunk: &[u8; 64],
        clean_text: bool,
        lowercase: bool,
    ) -> Option<BertAsciiMasks3> {
        let v = u8x64::simd_from(simd, *chunk);
        let is_vis = in_range(v, 0x21, 0x7e - 0x21);
        let is_sp = v.simd_eq(b' ');
        let is_ctrl_ws = in_range(v, 9, 4);
        if clean_text {
            // Valid clean_text ASCII: `0x20..=0x7e | \t | \n | \r` (rejects \x0b, \x0c, other C0, DEL).
            let ok = is_vis | is_sp | v.simd_eq(b'\t') | v.simd_eq(b'\n') | v.simd_eq(b'\r');
            if !ok.all_true() {
                return None;
            }
        }
        // Compute `punct` and `delim` inside SIMD registers so we extract only 2–3 bitmasks instead of 5.
        let alpha_vec = in_range(v | u8x64::splat(simd, 0x20), b'a', 25);
        let digit_vec = in_range(v, b'0', 9);
        let punct_vec = is_vis & !(alpha_vec | digit_vec);
        let delim_vec = (is_sp | is_ctrl_ws) | punct_vec;
        let punct = punct_vec.to_bitmask();
        let delim = delim_vec.to_bitmask();
        let upper = if lowercase {
            in_range(v, b'A', 25).to_bitmask()
        } else {
            0
        };
        Some(BertAsciiMasks3 {
            delim,
            punct,
            upper,
        })
    }

    #[inline(always)]
    pub(super) fn classify_split_64(
        level: SimdLevel,
        chunk: &[u8; 64],
    ) -> Result<SplitMasks5, usize> {
        let Some(lv) = level.level else {
            return Err(64);
        };
        dispatch!(lv, simd => classify_split_simd(simd, chunk))
    }

    #[inline(always)]
    pub(super) fn classify_split_ascii_64(
        level: SimdLevel,
        chunk: &[u8; 64],
    ) -> Option<SplitMasks5> {
        let lv = level.level?;
        Some(dispatch!(lv, simd => classify_split_ascii_simd(simd, chunk)))
    }

    #[inline(always)]
    pub(super) fn classify_leading_64(
        level: SimdLevel,
        chunk: &[u8; 64],
    ) -> Result<LeadingMasks4, usize> {
        let Some(lv) = level.level else {
            return Err(64);
        };
        dispatch!(lv, simd => classify_leading_simd(simd, chunk))
    }

    #[inline(always)]
    pub(super) fn classify_gpt2_64(
        level: SimdLevel,
        chunk: &[u8; 64],
    ) -> Result<Gpt2Masks3, usize> {
        let Some(lv) = level.level else {
            return Err(64);
        };
        dispatch!(lv, simd => classify_gpt2_simd(simd, chunk))
    }

    #[inline(always)]
    pub(super) fn classify_deepseek_ascii_64(
        level: SimdLevel,
        chunk: &[u8; 64],
    ) -> Option<DeepSeekMasks5> {
        let lv = level.level?;
        Some(dispatch!(lv, simd => classify_deepseek_ascii_simd(simd, chunk)))
    }

    #[inline(always)]
    pub(super) fn classify_claude_ascii_64(
        level: SimdLevel,
        chunk: &[u8; 64],
    ) -> Option<ClaudeAsciiMasks4> {
        let lv = level.level?;
        Some(dispatch!(lv, simd => classify_claude_ascii_simd(simd, chunk)))
    }

    #[inline(always)]
    pub(super) fn claude_ascii_norm_flags(bytes: &[u8]) -> Option<u8> {
        if bytes.len() >= 64 {
            let level = Level::new();
            if !level.is_fallback() {
                return dispatch!(level, simd => claude_ascii_norm_flags_simd(simd, bytes));
            }
        }
        if !bytes.is_ascii() {
            return None;
        }
        Some(bytes.iter().fold(0u8, |flags, &byte| {
            flags
                | u8::from(byte == b'\r')
                | (u8::from(matches!(byte, 0..=8 | 11..=12 | 14..=31 | 127)) << 1)
        }))
    }

    #[inline(always)]
    pub(super) fn find_first_claude_special(bytes: &[u8]) -> usize {
        if bytes.len() >= 64 {
            let level = Level::new();
            if !level.is_fallback() {
                return dispatch!(level, simd => find_first_claude_special_simd(simd, bytes));
            }
        }
        bytes
            .iter()
            .position(|&b| !matches!(b, b'\t' | b'\n' | 0x20..=0x7e))
            .unwrap_or(bytes.len())
    }

    #[inline(always)]
    fn classify_metaspace_ascii_simd<S: Simd>(
        simd: S,
        chunk: &[u8; 64],
    ) -> Option<(u64, u64, bool, u8)> {
        let v = u8x64::simd_from(simd, *chunk);
        let ascii_len = if has_non_ascii(v) {
            let len = v
                .simd_ge(u8x64::splat(simd, 0x80))
                .to_bitmask()
                .trailing_zeros() as usize;
            if len < 8 {
                return None;
            }
            len as u8
        } else {
            64
        };
        Some((
            v.simd_eq(b' ').to_bitmask(),
            v.simd_eq(b'\n').to_bitmask(),
            v.simd_eq(b'\r').any_true(),
            ascii_len,
        ))
    }

    #[inline(always)]
    pub(super) fn classify_bert_ascii_64(
        level: SimdLevel,
        chunk: &[u8; 64],
        clean_text: bool,
        lowercase: bool,
    ) -> Option<BertAsciiMasks3> {
        let lv = level.level?;
        dispatch!(lv, simd => classify_bert_ascii_simd(simd, chunk, clean_text, lowercase))
    }

    #[inline(always)]
    pub(super) fn classify_metaspace_ascii_64(
        level: SimdLevel,
        chunk: &[u8; 64],
    ) -> Option<(u64, u64, bool, u8)> {
        let lv = level.level?;
        dispatch!(lv, simd => classify_metaspace_ascii_simd(simd, chunk))
    }
}

#[cfg(not(feature = "simd"))]
mod arch {
    use super::{
        BertAsciiMasks3, ClaudeAsciiMasks4, DeepSeekMasks5, Gpt2Masks3, LeadingMasks4, SimdLevel,
        SplitMasks5,
    };

    #[inline(always)]
    pub(super) fn classify_split_64(_: SimdLevel, _: &[u8; 64]) -> Result<SplitMasks5, usize> {
        Err(64)
    }

    #[inline(always)]
    pub(super) fn classify_split_ascii_64(_: SimdLevel, _: &[u8; 64]) -> Option<SplitMasks5> {
        None
    }

    #[inline(always)]
    pub(super) fn classify_leading_64(_: SimdLevel, _: &[u8; 64]) -> Result<LeadingMasks4, usize> {
        Err(64)
    }

    #[inline(always)]
    pub(super) fn classify_gpt2_64(_: SimdLevel, _: &[u8; 64]) -> Result<Gpt2Masks3, usize> {
        Err(64)
    }

    #[inline(always)]
    pub(super) fn classify_deepseek_ascii_64(_: SimdLevel, _: &[u8; 64]) -> Option<DeepSeekMasks5> {
        None
    }

    #[inline(always)]
    pub(super) fn classify_claude_ascii_64(
        _: SimdLevel,
        _: &[u8; 64],
    ) -> Option<ClaudeAsciiMasks4> {
        None
    }

    #[inline(always)]
    pub(super) fn claude_ascii_norm_flags(bytes: &[u8]) -> Option<u8> {
        if !bytes.is_ascii() {
            return None;
        }
        Some(bytes.iter().fold(0u8, |flags, &byte| {
            flags
                | u8::from(byte == b'\r')
                | (u8::from(matches!(byte, 0..=8 | 11..=12 | 14..=31 | 127)) << 1)
        }))
    }

    #[inline(always)]
    pub(super) fn find_first_claude_special(bytes: &[u8]) -> usize {
        bytes
            .iter()
            .position(|&b| !matches!(b, b'\t' | b'\n' | 0x20..=0x7e))
            .unwrap_or(bytes.len())
    }

    #[inline(always)]
    pub(super) fn classify_bert_ascii_64(
        _: SimdLevel,
        _: &[u8; 64],
        _: bool,
        _: bool,
    ) -> Option<BertAsciiMasks3> {
        None
    }

    #[inline(always)]
    pub(super) fn classify_metaspace_ascii_64(
        _: SimdLevel,
        _: &[u8; 64],
    ) -> Option<(u64, u64, bool, u8)> {
        None
    }
}

/// Shared whitespace piece resolution (`\s*[\r\n]+|\s+(?!\S)|\s+`) within `guard`.
#[inline(always)]
fn resolve_ws_end(ws_mask_all: u64, nl_mask_all: u64, pos: usize, guard: usize) -> Option<usize> {
    let ws_len = (!(ws_mask_all >> pos)).trailing_zeros() as usize;
    let ws_end = pos + ws_len;
    if ws_end > guard {
        return None;
    }
    let ws_mask = ((1u64 << ws_len) - 1) << pos;
    let nl_in_ws = nl_mask_all & ws_mask;
    Some(if nl_in_ws != 0 {
        64 - nl_in_ws.leading_zeros() as usize
    } else if ws_len >= 2 {
        ws_end - 1
    } else {
        ws_end.max(pos + 1)
    })
}

/// Scan all complete pieces inside a 64-byte block (or leading ASCII prefix `>= 20` bytes)
/// for `SplitCase` (`o200k_base`, Mistral Tekken, Kimi, etc.).
/// `emit` returns `true` to continue or `false` to stop immediately.
#[inline(always)]
pub(crate) fn scan_split_case_block64(
    level: SimdLevel,
    bytes: &[u8],
    base: usize,
    contractions: bool,
    digits: DigitMode,
    slash_after_punct: bool,
    mut emit: impl FnMut(usize, usize) -> bool,
) -> BlockOutcome {
    let Some(chunk) = bytes
        .get(base..base + 64)
        .and_then(|s| <&[u8; 64]>::try_from(s).ok())
    else {
        return BlockOutcome::TooShort;
    };
    let m = match arch::classify_split_64(level, chunk) {
        Ok(m) => m,
        Err(64) => return BlockOutcome::TooShort,
        Err(off) => return BlockOutcome::NonAscii(off),
    };

    let guard = m.ascii_len - 4;
    let alnum = m.upper | m.lower | m.digit;
    let prefix_ok = !(m.nl | alnum);
    let punct = !(m.ws | alnum);

    let mut pos = 0usize;
    while pos < guard {
        let bit = 1u64 << pos;
        let has_prefix = (prefix_ok & bit) != 0;
        let alpha_start = pos + usize::from(has_prefix);
        let upper_len = (!(m.upper >> alpha_start)).trailing_zeros() as usize;
        let lower_start = alpha_start + upper_len;
        let lower_len = if lower_start < 64 {
            (!(m.lower >> lower_start)).trailing_zeros() as usize
        } else {
            0
        };

        let end = if lower_len > 0 || upper_len > 0 {
            let word_end = lower_start + lower_len;
            if word_end > guard {
                break;
            }
            if contractions && chunk[word_end] == b'\'' {
                match_contraction(chunk, word_end)
            } else {
                word_end
            }
        } else if (m.digit & bit) != 0 {
            match digits {
                DigitMode::Single => pos + 1,
                DigitMode::UpTo3 => {
                    let run = (!(m.digit >> pos)).trailing_zeros() as usize;
                    pos + run.min(3)
                }
                DigitMode::RightGroup3 => {
                    let run = (!(m.digit >> pos)).trailing_zeros() as usize;
                    if pos + run > guard {
                        break;
                    }
                    let rem = run % 3;
                    pos + if rem == 0 { 3 } else { rem }
                }
                DigitMode::Unlimited => pos + (!(m.digit >> pos)).trailing_zeros() as usize,
            }
        } else {
            let punct_start = pos + usize::from(chunk[pos] == b' ');
            if ((punct >> punct_start) & 1) != 0 {
                let p_len = (!(punct >> punct_start)).trailing_zeros() as usize;
                let after_p = punct_start + p_len;
                if after_p > guard {
                    break;
                }
                let mut t_end = after_p + (!(m.nl >> after_p)).trailing_zeros() as usize;
                if slash_after_punct && t_end > after_p && t_end <= guard && chunk[t_end] == b'/' {
                    while t_end <= guard && matches!(chunk[t_end], b'\r' | b'\n' | b'/') {
                        t_end += 1;
                    }
                }
                t_end
            } else {
                let Some(e) = resolve_ws_end(m.ws, m.nl, pos, guard) else {
                    break;
                };
                e
            }
        };

        if end > guard {
            break;
        }
        if !emit(base + pos, base + end) {
            return BlockOutcome::Stopped;
        }
        pos = end;
    }

    if pos > 0 {
        if m.ascii_len < 64 {
            BlockOutcome::PartialNonAscii {
                consumed: pos,
                non_ascii_off: m.ascii_len,
            }
        } else {
            BlockOutcome::Consumed(pos)
        }
    } else if m.ascii_len < 64 {
        BlockOutcome::NonAscii(m.ascii_len)
    } else {
        BlockOutcome::LongPiece
    }
}

/// Scan all complete pieces inside a 64-byte block (or leading ASCII prefix `>= 20` bytes)
/// for `LeadingContraction` (`cl100k_base`, Qwen 2.5/3/3.5/3.8/4, Llama 3/4, GLM, Phi-4, etc.).
/// `emit` returns `true` to continue or `false` to stop immediately.
#[inline(always)]
pub(crate) fn scan_leading_contraction_block64(
    level: SimdLevel,
    bytes: &[u8],
    base: usize,
    digits: DigitMode,
    batch_single_digits: bool,
    mut emit: impl FnMut(SimdEmit) -> bool,
) -> BlockOutcome {
    let Some(chunk) = bytes
        .get(base..base + 64)
        .and_then(|s| <&[u8; 64]>::try_from(s).ok())
    else {
        return BlockOutcome::TooShort;
    };
    let m = match arch::classify_leading_64(level, chunk) {
        Ok(m) => m,
        Err(64) => return BlockOutcome::TooShort,
        Err(off) => return BlockOutcome::NonAscii(off),
    };

    let guard = m.ascii_len - 4;
    let alnum = m.alpha | m.digit;
    let prefix_ok = !(m.nl | m.alpha);
    let punct = !(m.ws | alnum);

    let mut pos = 0usize;
    while pos < guard {
        let bit = 1u64 << pos;
        let b0 = chunk[pos];
        let end = if b0 == b' ' {
            let next_pos = pos + 1;
            if ((m.alpha >> next_pos) & 1) != 0 {
                next_pos + (!(m.alpha >> next_pos)).trailing_zeros() as usize
            } else if ((punct >> next_pos) & 1) != 0 {
                let p_len = (!(punct >> next_pos)).trailing_zeros() as usize;
                let after_p = next_pos + p_len;
                if after_p > guard {
                    break;
                }
                after_p + (!(m.nl >> after_p)).trailing_zeros() as usize
            } else {
                let Some(e) = resolve_ws_end(m.ws, m.nl, pos, guard) else {
                    break;
                };
                e
            }
        } else if (m.alpha & bit) != 0 {
            pos + (!(m.alpha >> pos)).trailing_zeros() as usize
        } else if (m.digit & bit) != 0 {
            if batch_single_digits && matches!(digits, DigitMode::Single) {
                let run = ((!(m.digit >> pos)).trailing_zeros() as usize).min(guard - pos);
                if !emit(SimdEmit::DigitRun(base + pos, base + pos + run)) {
                    return BlockOutcome::Stopped;
                }
                pos += run;
                continue;
            }
            match digits {
                DigitMode::Single => pos + 1,
                DigitMode::UpTo3 => {
                    let run = (!(m.digit >> pos)).trailing_zeros() as usize;
                    pos + run.min(3)
                }
                DigitMode::RightGroup3 => {
                    let run = (!(m.digit >> pos)).trailing_zeros() as usize;
                    if pos + run > guard {
                        break;
                    }
                    let rem = run % 3;
                    pos + if rem == 0 { 3 } else { rem }
                }
                DigitMode::Unlimited => pos + (!(m.digit >> pos)).trailing_zeros() as usize,
            }
        } else {
            let c_end = if b0 == b'\'' {
                match_contraction(chunk, pos)
            } else {
                pos
            };
            if c_end > pos {
                c_end
            } else {
                let alpha_start = pos + usize::from((prefix_ok & bit) != 0);
                if ((m.alpha >> alpha_start) & 1) != 0 {
                    alpha_start + (!(m.alpha >> alpha_start)).trailing_zeros() as usize
                } else if (punct & bit) != 0 {
                    let p_len = (!(punct >> pos)).trailing_zeros() as usize;
                    let after_p = pos + p_len;
                    if after_p > guard {
                        break;
                    }
                    after_p + (!(m.nl >> after_p)).trailing_zeros() as usize
                } else {
                    let Some(e) = resolve_ws_end(m.ws, m.nl, pos, guard) else {
                        break;
                    };
                    e
                }
            }
        };

        if end > guard {
            break;
        }
        if !emit(SimdEmit::Piece(base + pos, base + end)) {
            return BlockOutcome::Stopped;
        }
        pos = end;
    }

    if pos > 0 {
        if m.ascii_len < 64 {
            BlockOutcome::PartialNonAscii {
                consumed: pos,
                non_ascii_off: m.ascii_len,
            }
        } else {
            BlockOutcome::Consumed(pos)
        }
    } else if m.ascii_len < 64 {
        BlockOutcome::NonAscii(m.ascii_len)
    } else {
        BlockOutcome::LongPiece
    }
}

/// Scan all complete pieces inside a 64-byte block (or leading ASCII prefix `>= 20` bytes)
/// for `Gpt2ByteLevel` (EXAONE-4.0, Whisper, Granite) and fused `[Digits(individual), Gpt2ByteLevel]`
/// (Cohere Command-A). `emit` returns `true` to continue or `false` to stop immediately.
#[inline(always)]
pub(crate) fn scan_gpt2_block64(
    level: SimdLevel,
    bytes: &[u8],
    base: usize,
    split_individual_digits: bool,
    mut emit: impl FnMut(SimdEmit) -> bool,
) -> BlockOutcome {
    let Some(chunk) = bytes
        .get(base..base + 64)
        .and_then(|s| <&[u8; 64]>::try_from(s).ok())
    else {
        return BlockOutcome::TooShort;
    };
    let m = match arch::classify_gpt2_64(level, chunk) {
        Ok(m) => m,
        Err(64) => return BlockOutcome::TooShort,
        Err(off) => return BlockOutcome::NonAscii(off),
    };

    let guard = m.ascii_len - 4;
    let alnum = m.alpha | m.digit;
    let punct = !(m.ws | alnum);

    let mut pos = 0usize;
    while pos < guard {
        let bit = 1u64 << pos;
        let b0 = chunk[pos];

        if split_individual_digits && (m.digit & bit) != 0 {
            let run = ((!(m.digit >> pos)).trailing_zeros() as usize).min(guard - pos);
            if !emit(SimdEmit::DigitRun(base + pos, base + pos + run)) {
                return BlockOutcome::Stopped;
            }
            pos += run;
            continue;
        }

        let end = if b0 == b' ' {
            let next_pos = pos + 1;
            if ((m.alpha >> next_pos) & 1) != 0 {
                next_pos + (!(m.alpha >> next_pos)).trailing_zeros() as usize
            } else if !split_individual_digits && ((m.digit >> next_pos) & 1) != 0 {
                next_pos + (!(m.digit >> next_pos)).trailing_zeros() as usize
            } else if ((punct >> next_pos) & 1) != 0 {
                next_pos + (!(punct >> next_pos)).trailing_zeros() as usize
            } else {
                // `\s+(?!\S)|\s+`: when `split_individual_digits`, stage 1 splits right before
                // a digit, making that digit act like EOF for the preceding whitespace run.
                let ws_len = (!(m.ws >> pos)).trailing_zeros() as usize;
                let ws_end = pos + ws_len;
                if ws_end > guard {
                    break;
                }
                if split_individual_digits && ((m.digit >> ws_end) & 1) != 0 {
                    ws_end
                } else if ws_len >= 2 {
                    ws_end - 1
                } else {
                    ws_end.max(pos + 1)
                }
            }
        } else if (m.alpha & bit) != 0 {
            pos + (!(m.alpha >> pos)).trailing_zeros() as usize
        } else if (punct & bit) != 0 {
            if b0 == b'\'' {
                let b1 = chunk[pos + 1];
                if matches!(b1, b's' | b't' | b'm' | b'd') {
                    pos + 2
                } else if matches!(
                    (b1, chunk[pos + 2]),
                    (b'r', b'e') | (b'v', b'e') | (b'l', b'l')
                ) {
                    pos + 3
                } else {
                    pos + (!(punct >> pos)).trailing_zeros() as usize
                }
            } else {
                pos + (!(punct >> pos)).trailing_zeros() as usize
            }
        } else if (m.digit & bit) != 0 {
            pos + (!(m.digit >> pos)).trailing_zeros() as usize
        } else {
            let ws_len = (!(m.ws >> pos)).trailing_zeros() as usize;
            let ws_end = pos + ws_len;
            if ws_end > guard {
                break;
            }
            if split_individual_digits && ((m.digit >> ws_end) & 1) != 0 {
                ws_end
            } else if ws_len >= 2 {
                ws_end - 1
            } else {
                ws_end.max(pos + 1)
            }
        };

        if end > guard {
            break;
        }
        if !emit(SimdEmit::Piece(base + pos, base + end)) {
            return BlockOutcome::Stopped;
        }
        pos = end;
    }

    if pos > 0 {
        if m.ascii_len < 64 {
            BlockOutcome::PartialNonAscii {
                consumed: pos,
                non_ascii_off: m.ascii_len,
            }
        } else {
            BlockOutcome::Consumed(pos)
        }
    } else if m.ascii_len < 64 {
        BlockOutcome::NonAscii(m.ascii_len)
    } else {
        BlockOutcome::LongPiece
    }
}

/// Scan all complete pieces inside a 64-byte **proven-ASCII** block for the fused DeepSeek pipeline
/// (`[DigitsUpTo3 | Digits(individual), NonAsciiRun, Split(DeepSeek, Isolated)]`).
/// Returns `Some(consumed)` (`0` if the first piece is a long piece or unmatched C0/DEL control),
/// or `None` when fewer than 64 bytes remain or SIMD is unavailable.
#[inline(always)]
pub(crate) fn scan_deepseek_ascii_block64(
    level: SimdLevel,
    bytes: &[u8],
    base: usize,
    single_digits: bool,
    mut emit: impl FnMut(SimdEmit),
) -> Option<usize> {
    let chunk = bytes
        .get(base..base + 64)
        .and_then(|s| <&[u8; 64]>::try_from(s).ok())?;
    let m = arch::classify_deepseek_ascii_64(level, chunk)?;

    const GUARD: usize = 62;
    let mut pos = 0usize;
    while pos < GUARD {
        let bit = 1u64 << pos;
        let b0 = chunk[pos];
        let end = if b0 == b' ' {
            let next_pos = pos + 1;
            if ((m.alpha >> next_pos) & 1) != 0 {
                next_pos + (!(m.alpha >> next_pos)).trailing_zeros() as usize
            } else if ((m.punct >> next_pos) & 1) != 0 {
                let after_p = next_pos + (!(m.punct >> next_pos)).trailing_zeros() as usize;
                if after_p > GUARD {
                    break;
                }
                after_p + (!(m.nl >> after_p)).trailing_zeros() as usize
            } else {
                let ws_len = (!(m.ws >> pos)).trailing_zeros() as usize;
                let ws_end = pos + ws_len;
                if ws_end > GUARD {
                    break;
                }
                let ws_mask = ((1u64 << ws_len) - 1) << pos;
                let nl_in_ws = m.nl & ws_mask;
                if nl_in_ws != 0 {
                    64 - nl_in_ws.leading_zeros() as usize
                } else if ((m.digit >> ws_end) & 1) != 0 {
                    ws_end
                } else if ws_len >= 2 {
                    ws_end - 1
                } else {
                    ws_end.max(pos + 1)
                }
            }
        } else if (m.alpha & bit) != 0 {
            pos + (!(m.alpha >> pos)).trailing_zeros() as usize
        } else if (m.digit & bit) != 0 {
            let run = (!(m.digit >> pos)).trailing_zeros() as usize;
            if single_digits {
                let take = run.min(GUARD - pos);
                emit(SimdEmit::DigitRun(base + pos, base + pos + take));
                pos += take;
                continue;
            }
            pos + run.min(3)
        } else if (m.punct & bit) != 0 {
            let next_pos = pos + 1;
            if ((m.alpha >> next_pos) & 1) != 0 {
                next_pos + (!(m.alpha >> next_pos)).trailing_zeros() as usize
            } else {
                let after_p = pos + (!(m.punct >> pos)).trailing_zeros() as usize;
                if after_p > GUARD {
                    break;
                }
                after_p + (!(m.nl >> after_p)).trailing_zeros() as usize
            }
        } else if b0 != b'\r' && b0 != b'\n' && ((m.alpha >> (pos + 1)) & 1) != 0 {
            let next_pos = pos + 1;
            next_pos + (!(m.alpha >> next_pos)).trailing_zeros() as usize
        } else if (m.ws & bit) != 0 {
            let ws_len = (!(m.ws >> pos)).trailing_zeros() as usize;
            let ws_end = pos + ws_len;
            if ws_end > GUARD {
                break;
            }
            let ws_mask = ((1u64 << ws_len) - 1) << pos;
            let nl_in_ws = m.nl & ws_mask;
            if nl_in_ws != 0 {
                64 - nl_in_ws.leading_zeros() as usize
            } else if ((m.digit >> ws_end) & 1) != 0 {
                ws_end
            } else if ws_len >= 2 {
                ws_end - 1
            } else {
                ws_end.max(pos + 1)
            }
        } else {
            // Unmatched C0/DEL control byte: exit block so scalar loop isolates the gap exactly.
            break;
        };

        if end > GUARD {
            break;
        }
        emit(SimdEmit::Piece(base + pos, base + end));
        pos = end;
    }

    Some(pos)
}

/// Classify 64 proven-ASCII bytes into Claude `AsciiRuns` masks (`wordy`, `digit`, `space`, `punct`).
#[inline(always)]
pub(crate) fn classify_claude_ascii_64(
    level: SimdLevel,
    chunk: &[u8; 64],
) -> Option<ClaudeAsciiMasks4> {
    arch::classify_claude_ascii_64(level, chunk)
}

/// Single-pass SIMD ASCII + Claude normalization flags check (`None` if non-ASCII, `Some(0)` if
/// clean, `Some(1)` if only `\r`, `Some(2|3)` if other stripped/folded ASCII controls exist).
#[inline(always)]
pub(crate) fn claude_ascii_norm_flags(bytes: &[u8]) -> Option<u8> {
    arch::claude_ascii_norm_flags(bytes)
}

/// Return the offset of the first byte in `bytes` that is NOT clean Claude ASCII (`\t`, `\n`, `0x20..=0x7e`).
#[inline(always)]
pub(crate) fn find_first_claude_special(bytes: &[u8]) -> usize {
    arch::find_first_claude_special(bytes)
}

/// Classify 64 proven-ASCII bytes into BERT WordPiece delimiter/punctuation/uppercase masks.
/// Returns `None` if `clean_text` is enabled and any ignored BERT control byte occurs in the block
/// (or if SIMD is unavailable on this target).
#[inline(always)]
pub(crate) fn classify_bert_ascii_64(
    level: SimdLevel,
    chunk: &[u8; 64],
    clean_text: bool,
    lowercase: bool,
) -> Option<BertAsciiMasks3> {
    arch::classify_bert_ascii_64(level, chunk, clean_text, lowercase)
}

/// Classify the leading ASCII prefix (`>= 8` bytes, up to `64`) of a 64-byte block and return
/// `(sp_mask, nl_mask, has_cr, ascii_len)` for Metaspace BPE / SentencePiece streaming chunk loops
/// (`None` if a non-ASCII byte occurs within the first 8 bytes or SIMD is unavailable).
#[inline(always)]
pub(crate) fn classify_metaspace_ascii_64(
    level: SimdLevel,
    chunk: &[u8; 64],
) -> Option<(u64, u64, bool, u8)> {
    arch::classify_metaspace_ascii_64(level, chunk)
}

/// Scan all complete pieces inside a 64-byte **proven-ASCII** block for the fused Cohere 2026
/// pipeline (`[RightGroupDecimal(3, wb=true), o200k SplitCase]`).
/// Returns `Some(consumed)` (`0` on a long piece) or `None` when `< 64` bytes remain or SIMD is unavailable.
#[inline(always)]
pub(crate) fn scan_cohere_split_case_ascii_block64(
    level: SimdLevel,
    bytes: &[u8],
    base: usize,
    mut emit: impl FnMut(usize, usize),
) -> Option<usize> {
    let chunk = bytes
        .get(base..base + 64)
        .and_then(|s| <&[u8; 64]>::try_from(s).ok())?;
    let m = arch::classify_split_ascii_64(level, chunk)?;

    const GUARD: usize = 60;
    let alpha = m.upper | m.lower;
    let alnum = alpha | m.digit;
    let prefix_ok = !(m.nl | alnum);
    let punct = !(m.ws | alnum);

    let mut pos = 0usize;
    while pos < GUARD {
        let bit = 1u64 << pos;
        let has_prefix = (prefix_ok & bit) != 0;
        let alpha_start = pos + usize::from(has_prefix);
        let upper_len = (!(m.upper >> alpha_start)).trailing_zeros() as usize;
        let lower_start = alpha_start + upper_len;
        let lower_len = if lower_start < 64 {
            (!(m.lower >> lower_start)).trailing_zeros() as usize
        } else {
            0
        };

        let end = if lower_len > 0 || upper_len > 0 {
            let word_end = lower_start + lower_len;
            if word_end > GUARD {
                break;
            }
            if chunk[word_end] == b'\'' {
                match_contraction(chunk, word_end)
            } else {
                word_end
            }
        } else if (m.digit & bit) != 0 {
            let run = (!(m.digit >> pos)).trailing_zeros() as usize;
            let d_end = pos + run;
            if d_end > GUARD {
                break;
            }
            // Stage 0 matches `\d{1,3}(?=(?:\d{3})*\b)` iff `chunk[d_end]` is NOT an ASCII word char.
            let word_after = ((alpha >> d_end) & 1) != 0 || chunk[d_end] == b'_';
            if word_after {
                // Stage 0 leaves this digit run in the gap -> Stage 1 (o200k) emits UpTo3 left-to-right.
                pos + run.min(3)
            } else {
                // Stage 0 splits right-aligned 3-digit groups cleanly.
                let mut cur = pos;
                let mut rem = (run - 1) % 3 + 1;
                while cur < d_end {
                    let next = cur + rem;
                    emit(base + cur, base + next);
                    cur = next;
                    rem = 3;
                }
                pos = d_end;
                continue;
            }
        } else {
            let punct_start = pos + usize::from(chunk[pos] == b' ');
            if ((punct >> punct_start) & 1) != 0 {
                let p_len = (!(punct >> punct_start)).trailing_zeros() as usize;
                let after_p = punct_start + p_len;
                if after_p > GUARD {
                    break;
                }
                let mut t_end = after_p + (!(m.nl >> after_p)).trailing_zeros() as usize;
                if t_end > after_p && t_end <= GUARD && chunk[t_end] == b'/' {
                    while t_end <= GUARD && matches!(chunk[t_end], b'\r' | b'\n' | b'/') {
                        t_end += 1;
                    }
                }
                t_end
            } else {
                let ws_len = (!(m.ws >> pos)).trailing_zeros() as usize;
                let ws_end = pos + ws_len;
                if ws_end > GUARD {
                    break;
                }
                let ws_mask = ((1u64 << ws_len) - 1) << pos;
                let nl_in_ws = m.nl & ws_mask;
                if nl_in_ws != 0 {
                    64 - nl_in_ws.leading_zeros() as usize
                } else if ((m.digit >> ws_end) & 1) != 0 {
                    // If followed by a Stage-0-matched digit run, Stage 0 splits right at `ws_end`,
                    // making `ws_end` behave as EOF for `\s+(?!\S)`.
                    let d_end = ws_end + (!(m.digit >> ws_end)).trailing_zeros() as usize;
                    if d_end > GUARD {
                        break;
                    }
                    let word_after = ((alpha >> d_end) & 1) != 0 || chunk[d_end] == b'_';
                    if !word_after {
                        ws_end
                    } else if ws_len >= 2 {
                        ws_end - 1
                    } else {
                        ws_end.max(pos + 1)
                    }
                } else if ws_len >= 2 {
                    ws_end - 1
                } else {
                    ws_end.max(pos + 1)
                }
            }
        };

        if end > GUARD {
            break;
        }
        emit(base + pos, base + end);
        pos = end;
    }

    Some(pos)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backends::bpe::{
        deepseek_digits_ascii_next, gpt2_bytelevel_ascii_next_safe,
        leading_contraction_ascii_next_safe, split_case_ascii_next_safe,
    };

    fn collect_scalar_split(
        bytes: &[u8],
        contractions: bool,
        digits: DigitMode,
        slash_after_punct: bool,
    ) -> Vec<(usize, usize)> {
        let mut out = Vec::new();
        let mut pos = 0;
        while pos < bytes.len() {
            let end =
                split_case_ascii_next_safe(bytes, pos, contractions, digits, slash_after_punct)
                    .expect("pure ASCII");
            out.push((pos, end));
            pos = end;
        }
        out
    }

    fn collect_simd_split(
        bytes: &[u8],
        contractions: bool,
        digits: DigitMode,
        slash_after_punct: bool,
    ) -> Vec<(usize, usize)> {
        let level = SimdLevel::detect();
        let mut out = Vec::new();
        let mut pos = 0;
        let mut simd_resume = 0;
        while pos < bytes.len() {
            if pos >= simd_resume && bytes[pos] < 0x80 && pos + 64 <= bytes.len() {
                match scan_split_case_block64(
                    level,
                    bytes,
                    pos,
                    contractions,
                    digits,
                    slash_after_punct,
                    |s, e| {
                        out.push((s, e));
                        true
                    },
                ) {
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
            let end =
                split_case_ascii_next_safe(bytes, pos, contractions, digits, slash_after_punct)
                    .expect("pure ASCII");
            out.push((pos, end));
            pos = end;
        }
        out
    }

    fn collect_scalar_leading(bytes: &[u8], digits: DigitMode) -> Vec<(usize, usize)> {
        let mut out = Vec::new();
        let mut pos = 0;
        while pos < bytes.len() {
            let end =
                leading_contraction_ascii_next_safe(bytes, pos, digits, false).expect("pure ASCII");
            out.push((pos, end));
            pos = end;
        }
        out
    }

    fn collect_simd_leading(
        bytes: &[u8],
        digits: DigitMode,
        batch_single_digits: bool,
    ) -> Vec<(usize, usize)> {
        let level = SimdLevel::detect();
        let mut out = Vec::new();
        let mut pos = 0;
        let mut simd_resume = 0;
        while pos < bytes.len() {
            if pos >= simd_resume && bytes[pos] < 0x80 && pos + 64 <= bytes.len() {
                match scan_leading_contraction_block64(
                    level,
                    bytes,
                    pos,
                    digits,
                    batch_single_digits,
                    |ev| {
                        match ev {
                            SimdEmit::Piece(s, e) => out.push((s, e)),
                            SimdEmit::DigitRun(s, e) => {
                                for i in s..e {
                                    out.push((i, i + 1));
                                }
                            }
                        }
                        true
                    },
                ) {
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
            let end =
                leading_contraction_ascii_next_safe(bytes, pos, digits, false).expect("pure ASCII");
            out.push((pos, end));
            pos = end;
        }
        out
    }

    #[test]
    fn split_case_simd_matches_scalar_all_alignments_and_flags() {
        let samples = [
            concat!(
                "fn main() -> Result<(), Box<dyn std::error::Error>> {\n",
                "    let don't = \"It's 1234567890!\\r\\n///path///foo\\n   bar   \\t\\n\";\n",
                "    println!(\"{} {} {} {} {}\", HTTPServer, CamelCase, SCREAMING_SNAKE, 's, 'RE);\n",
                "    // A very long identifier exceeding sixty bytes: ",
                "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\n",
                "    let nums = [0, 1, 12, 123, 1234, 12345, 123456, 12345678901234567890];\n",
                "    let json = {\"key\":\"value\",\"arr\":[1,2,3],\"ws\":\"     \",\"slash\":\"!\\n//\\r/\"};\n",
                "}\n",
            ),
            "   \t\r\n  !@#$%^&*()///\n\r/   's't're've'm'll'd'S'T'RE'VE'M'LL'D 9876543210  \n   ",
            "a b c d e f g h i j k l m n o p q r s t u v w x y z A B C D E F G H I J K L M N O P Q R S T U V W X Y Z 0 1 2 3 4 5 6 7 8 9",
        ];

        for contractions in [true, false] {
            for digits in [
                DigitMode::Single,
                DigitMode::UpTo3,
                DigitMode::RightGroup3,
                DigitMode::Unlimited,
            ] {
                for slash in [true, false] {
                    for s in samples {
                        let b = s.as_bytes();
                        for shift in 0..b.len().min(67) {
                            let sub = &b[shift..];
                            let expected = collect_scalar_split(sub, contractions, digits, slash);
                            let got = collect_simd_split(sub, contractions, digits, slash);
                            assert_eq!(
                                got, expected,
                                "SplitCase mismatch contractions={contractions} digits={digits:?} slash={slash} shift={shift}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn leading_contraction_simd_matches_scalar_all_alignments_and_flags() {
        let samples = [
            concat!(
                "I'm sure it's working: we've tested 1234567890 and 'll 're 'd 'S 'T 'VE!\n",
                "    fn count_tokens(input: &str) -> u64 { // indent + punctuation!!\\r\\n\n",
                "        let x = [1, 22, 333, 4444, 55555, 666666, 77777777777777777777];\n",
                "        \"   trailing   \\t  spaces  \\r\\n   \"\n",
                "    }\n",
                "    longword_bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb\n",
            ),
            " 's 't 're 've 'm 'll 'd ''s 'x '   \n\r\n   !!!\n\r   01234567890123456789   ",
        ];

        for digits in [
            DigitMode::Single,
            DigitMode::UpTo3,
            DigitMode::RightGroup3,
            DigitMode::Unlimited,
        ] {
            for batch in [false, true] {
                for s in samples {
                    let b = s.as_bytes();
                    for shift in 0..b.len().min(67) {
                        let sub = &b[shift..];
                        let expected = collect_scalar_leading(sub, digits);
                        let got = collect_simd_leading(sub, digits, batch);
                        assert_eq!(
                            got, expected,
                            "LeadingContraction mismatch digits={digits:?} batch={batch} shift={shift}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn gpt2_and_deepseek_simd_match_scalar_all_alignments() {
        let sample = concat!(
            "It's a test! We've got 1234567890, 's 't 're 've 'm 'll 'd 'S 'RE,   spaces   \n",
            "fn foo_bar(x: u32) -> [u8; 4] { /* comment */ [1, 22, 333, 4444, 55555] }\r\n",
            "   \t\t   12345   !!!\n\r   \x01\x02control\x7f   trailing   12345678901234567890   \n",
            "superlongpiece_cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc\n",
        );
        let b = sample.as_bytes();
        let level = SimdLevel::detect();

        for shift in 0..67 {
            let sub = &b[shift..];
            // 1. Plain Gpt2ByteLevel
            let mut exp_gpt2 = Vec::new();
            let mut p = 0;
            while p < sub.len() {
                let e = gpt2_bytelevel_ascii_next_safe(sub, p).expect("pure ASCII");
                exp_gpt2.push((p, e));
                p = e;
            }
            let mut got_gpt2 = Vec::new();
            let mut p = 0;
            while p < sub.len() {
                if p + 64 <= sub.len()
                    && let BlockOutcome::Consumed(n) =
                        scan_gpt2_block64(level, sub, p, false, |ev| {
                            if let SimdEmit::Piece(s, e) = ev {
                                got_gpt2.push((s, e));
                            }
                            true
                        })
                {
                    p += n;
                    continue;
                }
                let e = gpt2_bytelevel_ascii_next_safe(sub, p).expect("pure ASCII");
                got_gpt2.push((p, e));
                p = e;
            }
            assert_eq!(got_gpt2, exp_gpt2, "Gpt2 mismatch shift={shift}");

            // 2. Fused `[Digits(individual), Gpt2ByteLevel]`
            let mut exp_cohere = Vec::new();
            let mut i = 0;
            while i < sub.len() {
                if sub[i].is_ascii_digit() {
                    exp_cohere.push((i, i + 1));
                    i += 1;
                } else {
                    let start = i;
                    while i < sub.len() && !sub[i].is_ascii_digit() {
                        i += 1;
                    }
                    let mut k = 0;
                    while k < i - start {
                        let e = gpt2_bytelevel_ascii_next_safe(&sub[start..i], k).unwrap();
                        exp_cohere.push((start + k, start + e));
                        k = e;
                    }
                }
            }
            let mut got_cohere = Vec::new();
            let mut i = 0;
            while i < sub.len() {
                if i + 64 <= sub.len()
                    && let BlockOutcome::Consumed(n) =
                        scan_gpt2_block64(level, sub, i, true, |ev| {
                            match ev {
                                SimdEmit::Piece(s, e) => got_cohere.push((s, e)),
                                SimdEmit::DigitRun(s, e) => {
                                    for d in s..e {
                                        got_cohere.push((d, d + 1));
                                    }
                                }
                            }
                            true
                        })
                {
                    i += n;
                    continue;
                }
                if sub[i].is_ascii_digit() {
                    got_cohere.push((i, i + 1));
                    i += 1;
                } else {
                    let start = i;
                    while i < sub.len() && !sub[i].is_ascii_digit() {
                        i += 1;
                    }
                    let mut k = 0;
                    while k < i - start {
                        let e = gpt2_bytelevel_ascii_next_safe(&sub[start..i], k).unwrap();
                        got_cohere.push((start + k, start + e));
                        k = e;
                    }
                }
            }
            assert_eq!(got_cohere, exp_cohere, "Cohere Gpt2 mismatch shift={shift}");

            // 3. Fused DeepSeek (both DigitsUpTo3 and Digits(individual))
            for single_digits in [false, true] {
                let mut exp_ds = Vec::new();
                let mut pos = 0;
                let mut gap = 0;
                while pos < sub.len() {
                    if let Some(e) = deepseek_digits_ascii_next(sub, pos, single_digits) {
                        if gap < pos {
                            exp_ds.push((gap, pos));
                        }
                        exp_ds.push((pos, e));
                        pos = e;
                        gap = e;
                    } else {
                        pos += 1;
                    }
                }
                if gap < sub.len() {
                    exp_ds.push((gap, sub.len()));
                }

                let mut got_ds = Vec::new();
                let mut pos = 0;
                let mut gap = 0;
                while pos < sub.len() {
                    if gap == pos
                        && pos + 64 <= sub.len()
                        && let Some(n) =
                            scan_deepseek_ascii_block64(level, sub, pos, single_digits, |ev| {
                                match ev {
                                    SimdEmit::Piece(s, e) => got_ds.push((s, e)),
                                    SimdEmit::DigitRun(s, e) => {
                                        for d in s..e {
                                            got_ds.push((d, d + 1));
                                        }
                                    }
                                }
                            })
                        && n > 0
                    {
                        pos += n;
                        gap = pos;
                        continue;
                    }
                    if let Some(e) = deepseek_digits_ascii_next(sub, pos, single_digits) {
                        if gap < pos {
                            got_ds.push((gap, pos));
                        }
                        got_ds.push((pos, e));
                        pos = e;
                        gap = e;
                    } else {
                        pos += 1;
                    }
                }
                if gap < sub.len() {
                    got_ds.push((gap, sub.len()));
                }
                assert_eq!(
                    got_ds, exp_ds,
                    "DeepSeek mismatch single_digits={single_digits} shift={shift}"
                );
            }
        }
    }

    #[test]
    fn claude_simd_norm_and_masks_match_scalar() {
        let level = SimdLevel::detect();
        let cases: &[&[u8]] = &[
            b"",
            b"hello world\t\n!",
            b"line1\r\nline2\r\n",
            b"clean prefix of more than sixty four bytes 0123456789 abcdefghijklmnopqrstuvwxyz!\n",
            b"prefix over 64 bytes aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\r\nstill ascii",
            b"prefix over 64 bytes aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\x07bell",
            b"prefix over 64 bytes aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\x7fdel",
            "prefix over 64 bytes aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa café".as_bytes(),
        ];
        for &c in cases {
            let expected = if c.is_ascii() {
                Some(c.iter().fold(0u8, |flags, &b| {
                    flags
                        | u8::from(b == b'\r')
                        | (u8::from(matches!(b, 0..=8 | 11..=12 | 14..=31 | 127)) << 1)
                }))
            } else {
                None
            };
            assert_eq!(claude_ascii_norm_flags(c), expected);
            let exp_first = c
                .iter()
                .position(|&b| !matches!(b, b'\t' | b'\n' | 0x20..=0x7e))
                .unwrap_or(c.len());
            assert_eq!(find_first_claude_special(c), exp_first);
        }

        // Exhaustively check all 128 ASCII bytes in two 64-byte blocks.
        let mut block = [0u8; 64];
        for half in 0..2 {
            for (i, slot) in block.iter_mut().enumerate() {
                *slot = (half * 64 + i) as u8;
            }
            if let Some(m) = classify_claude_ascii_64(level, &block) {
                for (i, &b) in block.iter().enumerate() {
                    let bit = 1u64 << i;
                    assert_eq!((m.wordy & bit) != 0, b.is_ascii_alphabetic(), "b={b}");
                    assert_eq!((m.digit & bit) != 0, b.is_ascii_digit(), "b={b}");
                    assert_eq!(
                        (m.space & bit) != 0,
                        b == b' ' || matches!(b, 9..=13),
                        "b={b}"
                    );
                    assert_eq!((m.punct & bit) != 0, b.is_ascii_punctuation(), "b={b}");
                }
            }
        }
    }

    #[test]
    fn cohere_split_case_simd_matches_two_stage_reference() {
        let level = SimdLevel::detect();
        let sample = concat!(
            "Total: 1234567890 items, id=987654abc, code_12345_x, plain 1234!   567890\n",
            "   1234567   890123abc   \t\t  42  foo're bar's 99999999///\n\r/   012345678901\n",
            "{\"price\":1234567,\"sku\":\"123456A\",\"spaces\":   12345,\"arr\":[1,12,123,1234,12345]}\n",
            "longpiece_dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd\n",
        );
        let b = sample.as_bytes();
        for shift in 0..67 {
            let sub = &b[shift..];
            // Two-stage reference: Stage 0 RightGroupDecimal(3, wb=true), Stage 1 o200k.
            let mut exp = Vec::new();
            let mut gap = 0usize;
            let mut i = 0usize;
            while i < sub.len() {
                if sub[i].is_ascii_digit() {
                    let start = i;
                    while i < sub.len() && sub[i].is_ascii_digit() {
                        i += 1;
                    }
                    let word_after =
                        i < sub.len() && (sub[i].is_ascii_alphabetic() || sub[i] == b'_');
                    if !word_after {
                        let mut p = gap;
                        while p < start {
                            let e = crate::backends::bpe::o200k_ascii_next_safe(&sub[..start], p)
                                .unwrap();
                            exp.push((p, e));
                            p = e;
                        }
                        let mut cur = start;
                        let mut rem = (i - start - 1) % 3 + 1;
                        while cur < i {
                            exp.push((cur, cur + rem));
                            cur += rem;
                            rem = 3;
                        }
                        gap = i;
                    }
                } else {
                    i += 1;
                }
            }
            let mut p = gap;
            while p < sub.len() {
                let e = crate::backends::bpe::o200k_ascii_next_safe(sub, p).unwrap();
                exp.push((p, e));
                p = e;
            }

            // SIMD + scalar tail.
            let mut got = Vec::new();
            let mut pos = 0usize;
            while pos < sub.len() {
                if pos + 64 <= sub.len()
                    && let Some(n) =
                        scan_cohere_split_case_ascii_block64(level, sub, pos, |s, e| {
                            got.push((s, e));
                        })
                    && n > 0
                {
                    pos += n;
                    continue;
                }
                break;
            }
            // Verify every piece emitted by SIMD matches the exact prefix of `exp`.
            assert_eq!(
                &got[..],
                &exp[..got.len()],
                "Cohere SIMD mismatch shift={shift}"
            );
            #[cfg(feature = "simd")]
            if level.is_active() {
                assert!(pos > 0, "SIMD should consume at least one block");
            }
        }
    }

    #[test]
    fn bert_simd_matches_scalar() {
        let level = SimdLevel::detect();
        // Clean ASCII block with upper, lower, digits, punct, whitespace.
        let clean = b"Hello, World! 12345 {\"key\": \"VALUE_99\", \"arr\": [1, 2, 3]}\t\r\n   .";
        assert_eq!(clean.len(), 64);
        for clean_text in [false, true] {
            for lowercase in [false, true] {
                if let Some(m) = classify_bert_ascii_64(level, clean, clean_text, lowercase) {
                    for (i, &c) in clean.iter().enumerate() {
                        let bit = 1u64 << i;
                        let is_ws = c == b' ' || matches!(c, 9..=13);
                        let is_punct = c.is_ascii_punctuation();
                        assert_eq!((m.punct & bit) != 0, is_punct, "c={c}");
                        assert_eq!((m.delim & bit) != 0, is_ws || is_punct, "c={c}");
                        assert_eq!(
                            (m.upper & bit) != 0,
                            lowercase && c.is_ascii_uppercase(),
                            "c={c}"
                        );
                    }
                }
            }
        }
        // Block containing \x0b (vertical tab) or \x07 (bell): rejected when clean_text == true.
        for bad in [0x00u8, 0x07, 0x0b, 0x0c, 0x7f] {
            let mut dirty = *clean;
            dirty[31] = bad;
            assert!(classify_bert_ascii_64(level, &dirty, true, true).is_none());
        }
    }

    #[test]
    fn early_exit_stops_immediately() {
        let level = SimdLevel::detect();
        let text =
            b"one two three four five six seven eight nine ten eleven twelve thirteen fourteen";
        let mut seen = 0usize;
        let out = scan_split_case_block64(level, text, 0, true, DigitMode::UpTo3, true, |_, _| {
            seen += 1;
            seen < 3
        });
        if level.is_active() {
            assert_eq!(out, BlockOutcome::Stopped);
            assert_eq!(seen, 3);
        } else {
            assert_eq!(out, BlockOutcome::TooShort);
        }
    }
}
