//! Unified all-26 raw-text token estimator using shared-tag full-rank byte
//! contexts (`Pair + Tri + Four`) and a single-load bit-packed Rank-5 shared 6-byte basis.
//!
//! All five modes (`Tiny`, `Fast`, `Selective`, `Balanced`, `Full`), plus
//! zero-allocation append-only [`Stream`] and O(1) associative [`Fragment`]
//! composition, share one compact table set covering all 26 model families
//! (including proxy families such as Claude, Gemini, and Grok).
//!
//! ```
//! use tocolo_light::v3::{Estimator, Mode};
//!
//! let counter = Estimator::new("gpt-4o")?;
//! let result = counter.estimate("hello world");
//! assert_eq!(result.quality, "estimate");
//! assert_eq!(result.method, "tocolo-light-v3");
//! assert!(!result.sampled());
//!
//! let mut stream = counter.stream();
//! stream.push("hello ");
//! stream.push("world");
//! assert_eq!(stream.tokens(), counter.with_mode(Mode::Full).tokens("hello world"));
//! # Ok::<(), tocolo_light::UnknownModel>(())
//! ```
use crate::{Family, UnknownModel, runs, sample::Run};
use core::fmt;

/// Identifier for the third generation of unified raw-text scoring tables.
pub const METHOD: &str = "tocolo-light-v3";

const ROWS: usize = Family::NAMES.len();
const PAIRS: usize = 1 << 16;
const S3: usize = 1 << 17;
const S4: usize = 1 << 17;
const S6: usize = 1 << 20;
const FAM_STRIDE: usize = PAIRS + S3 + S4;
const MULT64: u64 = 0x9e37_79b9_7f4a_7c15;
const MASK48: u64 = 0xffff_ffff_ffff;

static TRI_TAGS: &[u8; S3] = include_bytes!(concat!(env!("OUT_DIR"), "/v3_tri_tags.bin"));
static FOUR_TAGS: &[u8; S4] = include_bytes!(concat!(env!("OUT_DIR"), "/v3_four_tags.bin"));
static SIX: &[u8; S6 * 4] = include_bytes!(concat!(env!("OUT_DIR"), "/v3_six.bin"));
static M6: &[u8; ROWS * 10] = include_bytes!(concat!(env!("OUT_DIR"), "/v3_m6.bin"));
static FAMS: &[u8; ROWS * FAM_STRIDE] = include_bytes!(concat!(env!("OUT_DIR"), "/v3_fams.bin"));

/// Sampling and scoring policy for the unified v3 estimator.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Mode {
    /// Score `Pair + Tri + Four` on up to 512 bytes for ultra-low-latency previews.
    Tiny = 3,
    /// Score `Pair + Tri + Four` on up to 2,048 bytes without 6-byte lookups.
    Fast = 1,
    /// Default sweet spot: full 6-byte context up to 128 bytes, then exact `Pair + Tri + Four`
    /// with phase-rotated 1-in-4 6-byte correction (stratified over 4 / 8 / 16 KiB beyond 4,103 bytes).
    #[default]
    Selective = 4,
    /// Score full 6-byte context across adaptive 4 / 8 / 16 KiB stratified samples.
    Balanced = 0,
    /// Score full 6-byte context across every byte (still an estimate).
    Full = 2,
}

impl Mode {
    /// Lowercase name used in the CLI and metadata.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Tiny => "tiny",
            Self::Fast => "fast",
            Self::Selective => "selective",
            Self::Balanced => "balanced",
            Self::Full => "full",
        }
    }

    /// Number of payload bytes scored for an input of UTF-8 byte length `len`.
    pub const fn payload(self, len: usize) -> usize {
        match self {
            Self::Tiny => {
                if len.saturating_sub(3) / 2 <= 256 {
                    len
                } else {
                    512
                }
            }
            Self::Fast => {
                if len.saturating_sub(3) / 2 <= 1024 {
                    len
                } else {
                    2048
                }
            }
            Self::Selective | Self::Balanced => {
                let cap = budget(len);
                if len.saturating_sub(6) / 2 <= cap / 2 {
                    len
                } else {
                    cap
                }
            }
            Self::Full => len,
        }
    }
}

/// A count with its actual mode, family, and sampling metadata.
pub type Estimate = crate::Estimate<Mode>;

/// Failure when combining two [`Fragment`] summaries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JoinError {
    /// Fragments were prepared for different model families.
    DifferentFamily,
    /// Combined byte length exceeded `usize::MAX`.
    LengthOverflow,
}

impl fmt::Display for JoinError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DifferentFamily => {
                f.write_str("cannot join v3 fragments from different families")
            }
            Self::LengthOverflow => f.write_str("combined v3 fragment length overflows usize"),
        }
    }
}

impl core::error::Error for JoinError {}

/// A reusable, thread-safe v3 counter. Defaults to `o200k` and [`Mode::Selective`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Estimator {
    family: Family,
    mode: Mode,
}

impl Estimator {
    /// Resolve a supported model ID or family.
    pub fn new(model: &str) -> Result<Self, UnknownModel> {
        Family::resolve(model).map(Self::from_family)
    }

    /// Use an already resolved family with [`Mode::Selective`].
    pub const fn from_family(family: Family) -> Self {
        Self {
            family,
            mode: Mode::Selective,
        }
    }

    /// Return a copy using the requested scoring mode.
    #[must_use]
    pub const fn with_mode(self, mode: Mode) -> Self {
        Self { mode, ..self }
    }

    /// Get the resolved model family.
    pub const fn family(self) -> Family {
        self.family
    }

    /// Get the scoring mode.
    pub const fn mode(self) -> Mode {
        self.mode
    }

    /// Estimate raw-text tokens without allocating or constructing token IDs.
    pub fn tokens(self, text: &str) -> u64 {
        let b = text.as_bytes();
        if b.is_empty() {
            return 0;
        }
        let f = FamTables::for_family(self.family);
        match self.mode {
            Mode::Tiny => score_pairs(text, self.family, 512, |x| f.ptf_raw_64(x)),
            Mode::Fast => score_pairs(text, self.family, 2048, |x| f.ptf_raw_64(x)),
            Mode::Selective => score_wide(text, self.family, &f, false, b.len() > 128),
            Mode::Balanced => score_wide(text, self.family, &f, false, false),
            Mode::Full => score_wide(text, self.family, &f, true, false),
        }
    }

    /// Estimate tokens and report sampling metadata.
    pub fn estimate(self, text: &str) -> Estimate {
        Estimate {
            tokens: self.tokens(text),
            quality: "estimate",
            method: METHOD,
            family: self.family,
            mode: self.mode,
            sampled_bytes: self.mode.payload(text.len()),
            total_bytes: text.len(),
        }
    }

    /// Start a zero-allocation append-only streaming estimator for this family.
    /// Its count matches [`Mode::Full`] bit-for-bit across arbitrary UTF-8 chunks.
    pub const fn stream(self) -> Stream {
        Stream::from_family(self.family)
    }

    /// Pre-score a static UTF-8 fragment once for O(1) reuse and splicing.
    pub fn prepare(self, text: &str) -> Fragment {
        Fragment::from_family(self.family, text)
    }

    /// Return `true` when the estimated token count does not exceed `max_tokens`.
    ///
    /// Takes O(1) time without scanning `text` whenever `text.len() <= max_tokens`
    /// because every estimated count is bounded above by the UTF-8 byte length.
    #[inline]
    pub fn fits(self, text: &str, max_tokens: u64) -> bool {
        (text.len() as u64) <= max_tokens || self.tokens(text) <= max_tokens
    }

    /// Find the UTF-8 byte length of the longest prefix whose [`Mode::Full`]
    /// token estimate stays within `max_tokens`, in a single O(result) pass
    /// with zero allocations (never scanning beyond the budget).
    pub fn prefix_within_tokens(self, text: &str, max_tokens: u64) -> usize {
        if max_tokens == 0 || text.is_empty() {
            return 0;
        }
        if (text.len() as u64) <= max_tokens {
            return text.len();
        }
        const MIN_STEP: usize = 64;
        const MAX_STEP: usize = 4096;
        let mut stream = self.stream();
        let mut pos = 0usize;
        let mut cur_tokens = 0u64;
        let mut cap_step = MAX_STEP;
        while pos < text.len() {
            let rem = max_tokens.saturating_sub(cur_tokens);
            let step = (rem.min(cap_step as u64) as usize).max(MIN_STEP);
            let target = (pos + step).min(text.len());
            let mut next = text.floor_char_boundary(target);
            if next == pos {
                next = text.ceil_char_boundary(pos + 1);
            }
            let checkpoint = stream;
            stream.push(&text[pos..next]);
            let after = stream.tokens();
            if after > max_tokens {
                stream = checkpoint;
                if next - pos > MIN_STEP {
                    cap_step = ((next - pos) / 2).max(MIN_STEP);
                    continue;
                }
                let mut best = pos;
                for (rel, ch) in text[pos..next].char_indices() {
                    let end = pos + rel + ch.len_utf8();
                    stream.push(&text[pos + rel..end]);
                    if stream.tokens() > max_tokens {
                        return best;
                    }
                    best = end;
                }
                return best;
            }
            pos = next;
            cur_tokens = after;
            cap_step = MAX_STEP;
        }
        text.len()
    }

    /// Return the longest UTF-8 prefix of `text` whose [`Mode::Full`] token
    /// estimate does not exceed `max_tokens`, in a single O(result) pass.
    #[inline]
    pub fn truncate(self, text: &str, max_tokens: u64) -> &str {
        &text[..self.prefix_within_tokens(text, max_tokens)]
    }

    /// Split `text` into non-overlapping UTF-8 slices each fitting within
    /// `max_tokens` (using [`Mode::Full`]), with zero allocations.
    ///
    /// Returns an empty iterator when `max_tokens == 0`. If a single Unicode
    /// scalar exceeds `max_tokens`, it is yielded on its own to guarantee
    /// forward progress and full coverage (`chunks.concat() == text`).
    #[inline]
    pub const fn chunks<'a>(self, text: &'a str, max_tokens: u64) -> Chunks<'a> {
        Chunks {
            estimator: self,
            rest: text,
            max_tokens,
        }
    }
}

/// Zero-allocation iterator produced by [`Estimator::chunks`].
#[derive(Clone, Debug)]
pub struct Chunks<'a> {
    estimator: Estimator,
    rest: &'a str,
    max_tokens: u64,
}

impl<'a> Iterator for Chunks<'a> {
    type Item = &'a str;

    fn next(&mut self) -> Option<Self::Item> {
        if self.max_tokens == 0 || self.rest.is_empty() {
            return None;
        }
        let mut cut = self
            .estimator
            .prefix_within_tokens(self.rest, self.max_tokens);
        if cut == 0 {
            cut = self.rest.chars().next()?.len_utf8();
        }
        let (head, tail) = self.rest.split_at(cut);
        self.rest = tail;
        Some(head)
    }
}

impl core::iter::FusedIterator for Chunks<'_> {}

/// Convenience entry point using `o200k` and [`Mode::Selective`].
pub fn estimate(text: &str) -> Estimate {
    Estimator::default().estimate(text)
}

// =========================================================================
// Low-level tables & inner scoring kernels (100% safe, branchless)
// =========================================================================

struct FamTables<'a> {
    pair: &'a [u8; PAIRS],
    tri: &'a [u8; S3],
    four: &'a [u8; S4],
    m6: [i32; 5],
}

impl<'a> FamTables<'a> {
    #[inline(always)]
    fn for_family(family: Family) -> Self {
        let idx = usize::from(family.index());
        let row = &FAMS.as_chunks::<FAM_STRIDE>().0[idx];
        let (pair_s, rest) = row.split_at(PAIRS);
        let (tri_s, four_s) = rest.split_at(S3);
        let m_raw = &M6.as_chunks::<10>().0[idx];
        let m6 = [
            i32::from(i16::from_le_bytes([m_raw[0], m_raw[1]])),
            i32::from(i16::from_le_bytes([m_raw[2], m_raw[3]])),
            i32::from(i16::from_le_bytes([m_raw[4], m_raw[5]])),
            i32::from(i16::from_le_bytes([m_raw[6], m_raw[7]])),
            i32::from(i16::from_le_bytes([m_raw[8], m_raw[9]])),
        ];
        Self {
            pair: pair_s.try_into().unwrap(),
            tri: tri_s.try_into().unwrap(),
            four: four_s.try_into().unwrap(),
            m6,
        }
    }

    #[inline(always)]
    fn pair_raw(&self, x: u32) -> i64 {
        i64::from(self.pair[(x & 0xffff) as usize])
            + i64::from(self.pair[((x >> 8) & 0xffff) as usize])
    }

    #[inline(always)]
    fn tri_64(&self, x: u32) -> i64 {
        let h = u64::from(x & 0xff_ffff).wrapping_mul(MULT64);
        let slot = (h >> 47) as usize;
        let mask = -i64::from(TRI_TAGS[slot] == (h >> 39) as u8);
        mask & i64::from(self.tri[slot] as i8)
    }

    #[inline(always)]
    fn four_64(&self, x: u32) -> i64 {
        let h = u64::from(x).wrapping_mul(MULT64);
        let slot = (h >> 47) as usize;
        let mask = -i64::from(FOUR_TAGS[slot] == (h >> 39) as u8);
        mask & i64::from(self.four[slot] as i8)
    }

    #[inline(always)]
    fn six_4096(&self, w: u64) -> i64 {
        let h = (w & MASK48).wrapping_mul(MULT64);
        let word = u32::from_le_bytes(SIX.as_chunks::<4>().0[(h >> 44) as usize]);
        let mask = -i32::from((word as u8) == (h >> 36) as u8);
        let s = word as i32;
        let u1 = (s << 18) >> 26;
        let u2 = (s << 13) >> 27;
        let u3 = (s << 8) >> 27;
        let u4 = (s << 4) >> 28;
        let u5 = s >> 28;
        let a = self.m6[0] * u1 + self.m6[1] * u2;
        let b = self.m6[2] * u3 + self.m6[3] * u4;
        i64::from(mask & ((a + b) + self.m6[4] * u5))
    }

    /// Pair + Tri + Four in 1/64 token units WITHOUT subtracting 128 (bias hoisted by caller).
    #[inline(always)]
    fn ptf_raw_64(&self, x: u32) -> i64 {
        self.pair_raw(x) + self.tri_64(x) + self.four_64(x)
    }

    /// Pair + Tri + Four in 1/64 token units (including -128 pair bias).
    #[inline(always)]
    fn ptf_64(&self, x: u32) -> i64 {
        self.ptf_raw_64(x) - 128
    }

    /// Full Pair + Tri + Four + Shared-Six in 1/4096 token units.
    #[inline(always)]
    fn full_4096(&self, w: u64) -> i64 {
        let center = (w >> 8) as u32;
        (self.ptf_64(center) << 6) + self.six_4096(w)
    }
}

const fn phase(mut x: u32) -> u16 {
    x = x.wrapping_mul(0x9e37_79b9);
    x = (x ^ (x >> 16)).wrapping_mul(0x7feb_352d);
    ((x ^ (x >> 15)).wrapping_mul(0x846c_a68b) >> 16) as u16
}

const PHASES: [u16; 512] = {
    let mut values = [0; 512];
    let mut i = 0;
    while i < values.len() {
        values[i] = phase(i as u32 + 1);
        i += 1;
    }
    values
};

#[inline(always)]
fn offset(slack: usize, i: usize, count: usize) -> usize {
    let position = (i << 16) + usize::from(PHASES[i]);
    ((slack as u128 * position as u128) >> (16 + count.trailing_zeros())) as usize
}

#[inline(always)]
const fn budget(n: usize) -> usize {
    match n {
        0..32768 => 4096,
        32768..131072 => 8192,
        _ => 16384,
    }
}

#[inline(always)]
const fn variable_digits(family: Family) -> bool {
    matches!(family.index(), 16 | 22)
}

#[inline(always)]
fn run_candidate(bytes: &[u8], family: Family) -> Option<Run> {
    match Run::candidate(bytes) {
        Some(Run::Digit) if variable_digits(family) => {
            (bytes[0] == bytes[bytes.len() - 1]).then_some(Run::Byte(bytes[0]))
        }
        other => other,
    }
}

#[inline]
fn unicode_run(text: &str, family: Family, coverage: usize) -> Option<u64> {
    let first = text.chars().next()?;
    let w = first.len_utf8();
    let b = text.as_bytes();
    let n = b.len();
    if n != w {
        let prefix = &b[..w];
        if b.get(w..2 * w) != Some(prefix) || !n.is_multiple_of(w) || &b[n - w..] != prefix {
            return None;
        }
        if n == coverage {
            if b[w..] != b[..n - w] {
                return None;
            }
        } else {
            let count = coverage / 64;
            for i in 0..count {
                let at = 64 * i + 2 * offset((n - coverage) / 2, i, count);
                let start = if i == 0 { at } else { at - 2 };
                let chunk = &b[start..at + 64];
                let pos = start % w;
                if chunk[..w] != b[pos..pos + w] || chunk[w..] != chunk[..chunk.len() - w] {
                    return None;
                }
            }
        }
    }
    let rate = runs::scalar_rate(usize::from(family.index()), first)?;
    Some(runs::scale_rate(rate, n, w))
}

#[inline(always)]
fn finish64(total: i64, n: usize) -> u64 {
    ((total + 32) >> 6).clamp(1, n as i64) as u64
}

#[inline(always)]
fn finish4096(total: i128, n: usize) -> u64 {
    ((total + 2048) >> 12).clamp(1, n as i128) as u64
}

#[inline(always)]
fn score_pairs(text: &str, family: Family, cap: usize, point_raw: impl Fn(u32) -> i64) -> u64 {
    let b = text.as_bytes();
    let n = b.len();
    let body = n.saturating_sub(3) / 2;
    let take = cap / 2;
    let coverage = if body <= take { n } else { cap };
    if !b[0].is_ascii()
        && let Some(v) = unicode_run(text, family, coverage)
    {
        return v;
    }
    let mut run = run_candidate(b, family);
    if body <= take
        && let Some(r) = run.filter(|r| r.matches(b))
    {
        return r.for_family(family, n);
    }

    let at = |i: usize| b.get(i).copied().unwrap_or(255);
    let mut ends = point_raw(u32::from_le_bytes([255, b[0], at(1), at(2)])) - 128;
    if n >= 3 {
        let j = (n - 1) & !1;
        ends += point_raw(u32::from_le_bytes([b[j - 1], b[j], at(j + 1), 255])) - 128;
    }
    let window = |mut chunk: &[u8]| {
        let mut sum = 0i64;
        let mut pairs = 0i64;
        while chunk.len() >= 18 {
            for j in 0..8 {
                let i = 2 * j;
                sum += point_raw(u32::from_le_bytes(chunk[i..i + 4].try_into().unwrap()));
            }
            pairs += 8;
            chunk = &chunk[16..];
        }
        while let Some(w) = chunk.first_chunk::<4>() {
            sum += point_raw(u32::from_le_bytes(*w));
            pairs += 1;
            chunk = &chunk[2..];
        }
        sum - 128 * pairs
    };
    if body <= take {
        return finish64(ends + window(&b[1..]), n);
    }

    let count = cap / 32;
    let mut sum = 0i64;
    run = run.filter(|r| r.matches(&b[..3]) && r.matches(&b[n - 3..]));
    for i in 0..count {
        let start = 1 + 32 * i + 2 * offset(body - take, i, count);
        let part = &b[start..start + 34];
        sum += window(part);
        run = run.filter(|r| r.matches(part));
    }
    if let Some(r) = run {
        return r.for_family(family, n);
    }
    let total = i128::from(ends) * 64 + i128::from(sum) * 64 * body as i128 / take as i128;
    finish4096(total, n)
}

#[inline(always)]
fn section_full_4096<const PAIRS: usize>(mut b: &[u8], f: &FamTables<'_>) -> i64 {
    let mut bsum64 = 0i64;
    let mut ssum4096 = 0i64;
    let mut n_pairs = 0i64;
    while b.len() >= 2 * PAIRS + 6 {
        for i in 0..PAIRS {
            let start = i * 2;
            let w = u64::from_le_bytes(b[start..start + 8].try_into().unwrap());
            bsum64 += f.ptf_raw_64((w >> 8) as u32);
            ssum4096 += f.six_4096(w);
        }
        n_pairs += PAIRS as i64;
        b = &b[2 * PAIRS..];
    }
    while let Some(word) = b.first_chunk::<8>() {
        let w = u64::from_le_bytes(*word);
        bsum64 += f.ptf_raw_64((w >> 8) as u32);
        ssum4096 += f.six_4096(w);
        n_pairs += 1;
        b = &b[2..];
    }
    ((bsum64 - 128 * n_pairs) << 6) + ssum4096
}

/// Score `Pair + Tri + Four` on every pair and phase-rotated 1-in-4 `Six` (`4×` weighted)
/// across each 8-pair (16-byte) block, rotating the `Six` phase `(0, 1, 2, 3)` across
/// consecutive blocks to break any 4/8/16-byte periodicity and overlap L3 latency with L1/L2.
/// Any trailing `< 8` pairs receive exact `1×` `Six` so short remainders stay unbiased.
#[inline(always)]
fn section_selective_4096(mut b: &[u8], f: &FamTables<'_>, mut block: usize) -> i64 {
    let mut bsum64 = 0i64;
    let mut ssum4096_4x = 0i64;
    let mut ssum4096_1x = 0i64;
    let mut n_pairs = 0i64;
    while b.len() >= 22 {
        let p = block & 3;
        let o0 = p * 2;
        let o1 = (p + 4) * 2;
        ssum4096_4x += f.six_4096(u64::from_le_bytes(b[o0..o0 + 8].try_into().unwrap()))
            + f.six_4096(u64::from_le_bytes(b[o1..o1 + 8].try_into().unwrap()));
        for i in 0..8 {
            let start = i * 2;
            bsum64 += f.ptf_raw_64(u32::from_le_bytes(
                b[start + 1..start + 5].try_into().unwrap(),
            ));
        }
        n_pairs += 8;
        block += 1;
        b = &b[16..];
    }
    while let Some(word) = b.first_chunk::<8>() {
        let w = u64::from_le_bytes(*word);
        bsum64 += f.ptf_raw_64((w >> 8) as u32);
        ssum4096_1x += f.six_4096(w);
        n_pairs += 1;
        b = &b[2..];
    }
    ((bsum64 - 128 * n_pairs) << 6) + 4 * ssum4096_4x + ssum4096_1x
}

#[inline(always)]
fn endpoints_wide(b: &[u8], body: usize, f: &FamTables<'_>) -> i64 {
    let n = b.len() - 2 * body;
    let (first, mut last) = if let Some(start) = b.first_chunk::<8>() {
        let end = u64::from_le_bytes(*b.last_chunk::<8>().unwrap());
        (u64::from_le_bytes(*start), !(!end >> (8 * (8 - n))))
    } else {
        let mut pad = [255; 8];
        pad[..n].copy_from_slice(b);
        let word = u64::from_le_bytes(pad);
        (word, word)
    };
    let mut ends = f.full_4096((first << 16) | 65535);
    for _ in 1..n.div_ceil(2) {
        ends += f.full_4096(last);
        last = (last >> 16) | 0xffff_0000_0000_0000;
    }
    ends
}

#[inline]
fn score_wide(
    text: &str,
    family: Family,
    f: &FamTables<'_>,
    force_full: bool,
    selective_six: bool,
) -> u64 {
    const WIDTH: usize = 32;
    let b = text.as_bytes();
    let n = b.len();
    let body = n.saturating_sub(6) / 2;
    let cap = budget(n);
    let take = cap / 2;
    let unsampled = force_full || body <= take;
    let coverage = if unsampled { n } else { cap };
    if !b[0].is_ascii()
        && let Some(v) = unicode_run(text, family, coverage)
    {
        return v;
    }
    let run = run_candidate(b, family);
    if unsampled {
        if let Some(r) = run.filter(|r| r.matches(b)) {
            return r.for_family(family, n);
        }
        let mut total = i128::from(endpoints_wide(b, body, f));
        // Chunk very large inputs to keep inner i64 accumulators overflow-free.
        const BLOCK: usize = 1 << 24;
        let mut pos = 0;
        let interior_end = 2 * body;
        while pos < interior_end {
            let stop = (pos + BLOCK).min(interior_end);
            let slice = &b[pos..stop + 6];
            total += i128::from(if selective_six {
                section_selective_4096(slice, f, 0)
            } else {
                section_full_4096::<8>(slice, f)
            });
            pos = stop;
        }
        return finish4096(total, n);
    }

    let count = cap / WIDTH;
    let chunk = |i| {
        let pos = WIDTH * i + 2 * offset(body - take, i, count);
        &b[pos..pos + WIDTH + 6]
    };
    if let Some(r) = run.filter(|r| {
        r.matches(&b[..6]) && r.matches(&b[n - 7..]) && (0..count).all(|i| r.matches(chunk(i)))
    }) {
        return r.for_family(family, n);
    }
    let sum: i64 = if selective_six {
        (0..count)
            .map(|i| section_selective_4096(chunk(i), f, i * 2))
            .sum()
    } else {
        (0..count)
            .map(|i| section_full_4096::<8>(chunk(i), f))
            .sum()
    };
    let total =
        i128::from(endpoints_wide(b, body, f)) + i128::from(sum) * body as i128 / take as i128;
    finish4096(total, n)
}

// =========================================================================
// Shared run-pattern tracker for Stream and Fragment (GLM-4/5 aware)
// =========================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Pattern {
    Digit,
    Byte(u8),
    Scalar(char),
}

impl Pattern {
    #[inline]
    fn initial(text: &str, family: Family) -> Option<Self> {
        let first = text.chars().next()?;
        Some(if first.is_ascii_digit() {
            if variable_digits(family) {
                Self::Byte(first as u8)
            } else {
                Self::Digit
            }
        } else if first.is_ascii() {
            Self::Byte(first as u8)
        } else {
            Self::Scalar(first)
        })
    }

    #[inline]
    fn matches(self, text: &str) -> bool {
        match self {
            Self::Digit => text.as_bytes().iter().all(u8::is_ascii_digit),
            Self::Byte(b) => text.as_bytes().iter().all(|&c| c == b),
            Self::Scalar(ch) => text.chars().all(|c| c == ch),
        }
    }

    #[inline]
    fn merge(a: Option<Self>, b: Option<Self>) -> Option<Self> {
        match (a?, b?) {
            (Self::Digit, Self::Digit) => Some(Self::Digit),
            (Self::Byte(x), Self::Byte(y)) if x == y => Some(Self::Byte(x)),
            (Self::Scalar(x), Self::Scalar(y)) if x == y => Some(Self::Scalar(x)),
            _ => None,
        }
    }

    #[inline]
    fn count(self, family: Family, len: usize) -> Option<u64> {
        match self {
            Self::Digit => Some(Run::Digit.for_family(family, len)),
            Self::Byte(b) => {
                if len >= 2 || b.is_ascii_digit() {
                    Some(Run::Byte(b).for_family(family, len))
                } else {
                    None
                }
            }
            Self::Scalar(ch) => {
                let rate = runs::scalar_rate(usize::from(family.index()), ch)?;
                Some(runs::scale_rate(rate, len, ch.len_utf8()))
            }
        }
    }
}

#[inline(always)]
fn read6(slice: &[u8]) -> u64 {
    u64::from_le_bytes([
        slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], 0, 0,
    ])
}

// =========================================================================
// Zero-allocation append-only Stream (bit-exact with Mode::Full)
// =========================================================================

/// Append-only streaming token estimator with zero heap allocation.
///
/// Copying a `Stream` creates an instant checkpoint. Its count matches
/// [`Mode::Full`] bit-for-bit regardless of how the UTF-8 input is chunked.
#[derive(Clone, Copy, Debug)]
pub struct Stream {
    family: Family,
    total: i128,
    bytes: usize,
    tail: [u8; 7],
    tail_len: u8,
    pattern: Option<Pattern>,
}

impl Default for Stream {
    fn default() -> Self {
        Self::from_family(Family::default())
    }
}

impl Stream {
    /// Resolve a model or family and start an empty stream.
    pub fn new(model: &str) -> Result<Self, UnknownModel> {
        Family::resolve(model).map(Self::from_family)
    }

    /// Start an empty stream for a resolved family.
    pub const fn from_family(family: Family) -> Self {
        Self {
            family,
            total: 0,
            bytes: 0,
            tail: [255, 255, 0, 0, 0, 0, 0],
            tail_len: 2,
            pattern: None,
        }
    }

    /// Family associated with this stream.
    pub const fn family(&self) -> Family {
        self.family
    }

    /// Total UTF-8 bytes pushed so far.
    pub const fn total_bytes(&self) -> usize {
        self.bytes
    }

    /// Append a UTF-8 chunk and return the updated token estimate.
    /// Returns `None` without mutating state if `total_bytes` would overflow `usize`.
    #[inline]
    pub fn push(&mut self, chunk: &str) -> Option<u64> {
        if chunk.is_empty() {
            return Some(self.tokens());
        }
        let new_bytes = self.bytes.checked_add(chunk.len())?;
        if self.bytes == 0 {
            self.pattern = Pattern::initial(chunk, self.family);
        }
        self.pattern = self.pattern.filter(|p| p.matches(chunk));
        self.bytes = new_bytes;

        let f = FamTables::for_family(self.family);
        let mut b = chunk.as_bytes();
        let mut tlen = usize::from(self.tail_len);

        // Drain into the 6-byte sliding window until aligned at tlen == 4 for bulk scan.
        while !b.is_empty() && !(tlen == 4 && b.len() >= 12) {
            let need = 6 - tlen;
            let take = need.min(b.len());
            self.tail[tlen..tlen + take].copy_from_slice(&b[..take]);
            tlen += take;
            b = &b[take..];
            if tlen == 6 {
                self.total += i128::from(f.full_4096(read6(&self.tail)));
                self.tail.copy_within(2..6, 0);
                tlen = 4;
            }
        }

        // Bulk fast path: tlen == 4 and b.len() >= 12.
        if tlen == 4 && b.len() >= 12 {
            let bridge = [
                self.tail[0],
                self.tail[1],
                self.tail[2],
                self.tail[3],
                b[0],
                b[1],
                b[2],
                b[3],
            ];
            let bw = u64::from_le_bytes(bridge);
            self.total += i128::from(f.full_4096(bw));
            self.total += i128::from(f.full_4096(bw >> 16));

            // Score all complete 6-byte windows starting on even offsets inside `b`.
            const BLOCK: usize = 1 << 24;
            let complete = (b.len() - 4) / 2;
            let fast_pairs = b.len().saturating_sub(6) / 2;
            let mut pos = 0;
            let fast_end = 2 * fast_pairs;
            while pos < fast_end {
                let stop = (pos + BLOCK).min(fast_end);
                self.total += i128::from(section_full_4096::<8>(&b[pos..stop + 6], &f));
                pos = stop;
            }
            // If `b` ended with one final 6-byte window not covered by 8-byte loads:
            if fast_pairs < complete {
                let last_start = 2 * fast_pairs;
                self.total += i128::from(f.full_4096(read6(&b[last_start..last_start + 6])));
            }
            let rem = &b[2 * complete..];
            self.tail[..rem.len()].copy_from_slice(rem);
            tlen = rem.len();
        }

        self.tail_len = tlen as u8;
        Some(self.tokens())
    }

    /// Return the current token estimate in O(1) time without mutating the stream.
    #[inline]
    pub fn tokens(&self) -> u64 {
        if self.bytes == 0 {
            return 0;
        }
        if let Some(v) = self.pattern.and_then(|p| p.count(self.family, self.bytes)) {
            return v;
        }
        let f = FamTables::for_family(self.family);
        let tlen = usize::from(self.tail_len);
        let mut pad = [255u8; 10];
        pad[..tlen].copy_from_slice(&self.tail[..tlen]);
        let mut sum = self.total;
        let rem_windows = (tlen - 1) / 2;
        for j in 0..rem_windows {
            sum += i128::from(f.full_4096(read6(&pad[2 * j..2 * j + 6])));
        }
        finish4096(sum, self.bytes)
    }

    /// Return the current estimate with full metadata (`Mode::Full`, unsampled).
    #[inline]
    pub fn estimate(&self) -> Estimate {
        Estimate {
            tokens: self.tokens(),
            quality: "estimate",
            method: METHOD,
            family: self.family,
            mode: Mode::Full,
            sampled_bytes: self.bytes,
            total_bytes: self.bytes,
        }
    }

    /// Serialize this stream state into a portable 40-byte little-endian layout.
    #[inline]
    pub fn to_raw(&self) -> [u8; 40] {
        let mut out = [0u8; 40];
        out[0..16].copy_from_slice(&self.total.to_le_bytes());
        out[16..24].copy_from_slice(&(self.bytes as u64).to_le_bytes());
        let (pk, pv) = encode_pattern(self.pattern);
        out[24..28].copy_from_slice(&pv.to_le_bytes());
        out[28] = pk;
        out[29] = self.family.index();
        out[30] = self.tail_len;
        out[31..38].copy_from_slice(&self.tail);
        out
    }

    /// Restore a stream from its 40-byte layout, failing closed on any invalid field.
    #[inline]
    pub fn from_raw(raw: [u8; 40]) -> Option<Self> {
        let total = i128::from_le_bytes(raw[0..16].try_into().ok()?);
        let bytes = usize::try_from(u64::from_le_bytes(raw[16..24].try_into().ok()?)).ok()?;
        let pv = u32::from_le_bytes(raw[24..28].try_into().ok()?);
        let pattern = decode_pattern(raw[28], pv)?;
        let family = Family::from_index(raw[29])?;
        let tail_len = raw[30];
        if !(2..=5).contains(&tail_len) {
            return None;
        }
        let mut tail = [0u8; 7];
        tail.copy_from_slice(&raw[31..38]);
        Some(Self {
            family,
            total,
            bytes,
            tail,
            tail_len,
            pattern,
        })
    }
}

#[inline]
const fn encode_pattern(pattern: Option<Pattern>) -> (u8, u32) {
    match pattern {
        None => (0, 0),
        Some(Pattern::Digit) => (1, 0),
        Some(Pattern::Byte(b)) => (2, b as u32),
        Some(Pattern::Scalar(ch)) => (3, ch as u32),
    }
}

#[inline]
fn decode_pattern(kind: u8, val: u32) -> Option<Option<Pattern>> {
    match kind {
        0 => Some(None),
        1 => Some(Some(Pattern::Digit)),
        2 if val <= 127 => Some(Some(Pattern::Byte(val as u8))),
        3 => char::from_u32(val).map(|ch| Some(Pattern::Scalar(ch))),
        _ => None,
    }
}

// =========================================================================
// Zero-allocation associative Fragment monoid (O(1) join & splice!)
// =========================================================================

/// Pre-scored reusable summary of a UTF-8 fragment (zero heap allocation).
///
/// Joining two fragments runs in O(1) time (~20 ns regardless of length), is
/// associative at both even and odd byte alignments, and produces counts
/// bit-for-bit identical to [`Mode::Full`].
#[derive(Clone, Copy, Debug)]
pub struct Fragment {
    family: Family,
    interior: [i128; 2],
    head: [u8; 5],
    tail: [u8; 5],
    bytes: usize,
    pattern: Option<Pattern>,
}

impl Fragment {
    /// Resolve a model or family and prepare a reusable fragment summary.
    pub fn new(model: &str, text: &str) -> Result<Self, UnknownModel> {
        Family::resolve(model).map(|f| Self::from_family(f, text))
    }

    /// Prepare a reusable fragment summary for a resolved family.
    pub fn from_family(family: Family, text: &str) -> Self {
        let b = text.as_bytes();
        let n = b.len();
        let mut head = [0u8; 5];
        let mut tail = [0u8; 5];
        let edge = n.min(5);
        head[..edge].copy_from_slice(&b[..edge]);
        tail[..edge].copy_from_slice(&b[n - edge..]);

        let interior = if n < 6 {
            [0, 0]
        } else {
            let f = FamTables::for_family(family);
            score_both_parities(b, &f)
        };
        let pattern = Pattern::initial(text, family).filter(|p| p.matches(text));
        Self {
            family,
            interior,
            head,
            tail,
            bytes: n,
            pattern,
        }
    }

    /// Family associated with this fragment.
    pub const fn family(&self) -> Family {
        self.family
    }

    /// UTF-8 byte length of the summarized text.
    pub const fn total_bytes(&self) -> usize {
        self.bytes
    }

    /// Associatively concatenate two adjacent fragments in O(1) time.
    /// No separator is inserted.
    pub fn join(self, other: Self) -> Result<Self, JoinError> {
        if self.family != other.family {
            return Err(JoinError::DifferentFamily);
        }
        let bytes = self
            .bytes
            .checked_add(other.bytes)
            .ok_or(JoinError::LengthOverflow)?;
        if self.bytes == 0 {
            return Ok(other);
        }
        if other.bytes == 0 {
            return Ok(self);
        }

        let na = self.bytes;
        let nb = other.bytes;
        let la = na.min(5);
        let lb = nb.min(5);

        // Combine head (first min(na+nb, 5) bytes).
        let mut head = self.head;
        if na < 5 {
            let take = (5 - na).min(lb);
            head[na..na + take].copy_from_slice(&other.head[..take]);
        }

        // Combine tail (last min(na+nb, 5) bytes).
        let mut tail = [0u8; 5];
        if nb >= 5 {
            tail = other.tail;
        } else {
            let need_from_a = (5 - nb).min(la);
            tail[..need_from_a].copy_from_slice(&self.tail[la - need_from_a..la]);
            tail[need_from_a..need_from_a + nb].copy_from_slice(&other.tail[..nb]);
        }

        // Combine interior sums at both global parities plus up to 5 seam windows.
        let shift = na & 1;
        let mut interior = [
            self.interior[0] + other.interior[shift],
            self.interior[1] + other.interior[shift ^ 1],
        ];
        let mid_len = la + lb;
        if mid_len >= 6 {
            let f = FamTables::for_family(self.family);
            let mut mid = [0u8; 10];
            mid[..la].copy_from_slice(&self.tail[..la]);
            mid[la..mid_len].copy_from_slice(&other.head[..lb]);
            let base_parity = (na - la) & 1;
            for s in 0..=mid_len - 6 {
                interior[(base_parity + s) & 1] += i128::from(f.full_4096(read6(&mid[s..s + 6])));
            }
        }

        Ok(Self {
            family: self.family,
            interior,
            head,
            tail,
            bytes,
            pattern: Pattern::merge(self.pattern, other.pattern),
        })
    }

    /// Convenience helper: count `self + insert + suffix` in O(`insert.len()`) time.
    pub fn splice(self, insert: &str, suffix: Self) -> Result<u64, JoinError> {
        let mid = Self::from_family(self.family, insert);
        Ok(self.join(mid)?.join(suffix)?.tokens())
    }

    /// Evaluate the exact [`Mode::Full`] token count of this fragment in O(1) time.
    #[inline]
    pub fn tokens(&self) -> u64 {
        let n = self.bytes;
        if n == 0 {
            return 0;
        }
        if let Some(v) = self.pattern.and_then(|p| p.count(self.family, n)) {
            return v;
        }
        let f = FamTables::for_family(self.family);
        if n < 6 {
            let mut pad = [255u8; 12];
            pad[2..2 + n].copy_from_slice(&self.head[..n]);
            let mut sum = 0i128;
            for k in 0..n.div_ceil(2) {
                sum += i128::from(f.full_4096(read6(&pad[2 * k..2 * k + 6])));
            }
            return finish4096(sum, n);
        }
        let mut sum = self.interior[0];
        // Left boundary window k = 0: [255, 255, head[0..4]]
        let left = [
            255,
            255,
            self.head[0],
            self.head[1],
            self.head[2],
            self.head[3],
        ];
        sum += i128::from(f.full_4096(read6(&left)));
        // Right boundary windows from self.tail[..5]:
        if n.is_multiple_of(2) {
            let r0 = [
                self.tail[1],
                self.tail[2],
                self.tail[3],
                self.tail[4],
                255,
                255,
            ];
            sum += i128::from(f.full_4096(read6(&r0)));
        } else {
            let r0 = [
                self.tail[0],
                self.tail[1],
                self.tail[2],
                self.tail[3],
                self.tail[4],
                255,
            ];
            let r1 = [self.tail[2], self.tail[3], self.tail[4], 255, 255, 255];
            sum += i128::from(f.full_4096(read6(&r0)));
            sum += i128::from(f.full_4096(read6(&r1)));
        }
        finish4096(sum, n)
    }

    /// Return the estimate with full metadata (`Mode::Full`, unsampled).
    #[inline]
    pub fn estimate(&self) -> Estimate {
        Estimate {
            tokens: self.tokens(),
            quality: "estimate",
            method: METHOD,
            family: self.family,
            mode: Mode::Full,
            sampled_bytes: self.bytes,
            total_bytes: self.bytes,
        }
    }

    /// Serialize this fragment into a portable 64-byte little-endian layout.
    #[inline]
    pub fn to_raw(&self) -> [u8; 64] {
        let mut out = [0u8; 64];
        out[0..16].copy_from_slice(&self.interior[0].to_le_bytes());
        out[16..32].copy_from_slice(&self.interior[1].to_le_bytes());
        out[32..40].copy_from_slice(&(self.bytes as u64).to_le_bytes());
        let (pk, pv) = encode_pattern(self.pattern);
        out[40..44].copy_from_slice(&pv.to_le_bytes());
        out[44] = pk;
        out[45] = self.family.index();
        out[46..51].copy_from_slice(&self.head);
        out[51..56].copy_from_slice(&self.tail);
        out
    }

    /// Restore a fragment from its 64-byte layout, failing closed on any invalid field.
    #[inline]
    pub fn from_raw(raw: [u8; 64]) -> Option<Self> {
        let i0 = i128::from_le_bytes(raw[0..16].try_into().ok()?);
        let i1 = i128::from_le_bytes(raw[16..32].try_into().ok()?);
        let bytes = usize::try_from(u64::from_le_bytes(raw[32..40].try_into().ok()?)).ok()?;
        let pv = u32::from_le_bytes(raw[40..44].try_into().ok()?);
        let pattern = decode_pattern(raw[44], pv)?;
        let family = Family::from_index(raw[45])?;
        let mut head = [0u8; 5];
        let mut tail = [0u8; 5];
        head.copy_from_slice(&raw[46..51]);
        tail.copy_from_slice(&raw[51..56]);
        Some(Self {
            family,
            interior: [i0, i1],
            head,
            tail,
            bytes,
            pattern,
        })
    }
}

fn score_both_parities(b: &[u8], f: &FamTables<'_>) -> [i128; 2] {
    const BLOCK: usize = 1 << 24;
    let count = b.len() - 5;
    let mut acc = [0i128; 2];
    let mut start = 0;
    while start < count {
        let stop = (start + BLOCK).min(count);
        let mut sum = [0i64; 2];
        let mut p = start;
        while p + 8 <= stop && p + 15 <= b.len() {
            for j in 0..8 {
                let k = p + j;
                let w = u64::from_le_bytes(b[k..k + 8].try_into().unwrap());
                sum[j & 1] += f.full_4096(w);
            }
            p += 8;
        }
        for j in p..stop {
            sum[j & 1] += f.full_4096(read6(&b[j..j + 6]));
        }
        acc[0] += i128::from(sum[0]);
        acc[1] += i128::from(sum[1]);
        start = stop;
    }
    acc
}
