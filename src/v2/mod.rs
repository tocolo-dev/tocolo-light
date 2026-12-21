//! Opt-in Rust estimator using overlapping byte pairs and four-byte context.
//!
//! Resolve the model once. Counts borrow the input with no allocation or
//! worker threads. These estimates are for raw text and can miss a hard limit.
//!
//! ```
//! use tocolo_light::v2::{Estimator, Mode};
//!
//! let counter = Estimator::new("gpt-4o")?;
//! let result = counter.estimate("hello world");
//! assert_eq!(result.quality, "estimate");
//! assert!(!result.sampled());
//! let quick = counter.with_mode(Mode::Fast);
//! assert_eq!(quick.tokens("123456"), 2);
//! # Ok::<(), tocolo_light::UnknownModel>(())
//! ```
use crate::{Family, UnknownModel, sample::Run};
mod runs;

/// Identifier for the second generation of raw-text scoring tables.
pub const METHOD: &str = "tocolo-light-v2";

/// Sampling and scoring policy for the v2 Rust estimator.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Mode {
    /// Score pairs with a four-byte correction. Increase the sample for large texts.
    #[default]
    Balanced,
    /// Score disjoint byte pairs and their four-byte contexts, with a separate fit.
    Fast,
    /// Use the Fast scorer on at most 512 bytes for low-latency previews.
    Tiny,
    /// Use the balanced rules across every byte. This is still an estimate.
    Full,
}

impl Mode {
    /// Lowercase name used in the CLI.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Balanced => "balanced",
            Self::Fast => "fast",
            Self::Tiny => "tiny",
            Self::Full => "full",
        }
    }

    /// Number of bytes scored for an input of this UTF-8 byte length.
    /// Excludes up to three bytes of left context per window and end checks.
    pub const fn payload(self, len: usize) -> usize {
        let limit = match self {
            Self::Tiny => 512,
            Self::Fast => 2048,
            Self::Balanced if len >= 131072 => 16384,
            Self::Balanced if len >= 32768 => 8192,
            Self::Balanced => 4096,
            Self::Full => return len,
        };
        if len < limit { len } else { limit }
    }
}

/// A count with its actual mode, family and sampling metadata.
pub type Estimate = crate::Estimate<Mode>;

/// A reusable, thread-safe v2 counter. Defaults to o200k and balanced mode.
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

    /// Use an already resolved family.
    pub const fn from_family(family: Family) -> Self {
        Self {
            family,
            mode: Mode::Balanced,
        }
    }

    /// Return a copy with the given work budget.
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

    /// Estimate a raw text without constructing token IDs.
    pub fn tokens(self, text: &str) -> u64 {
        let b = text.as_bytes();
        if b.is_empty() {
            return 0;
        }
        let index = self.family.index() as usize;
        let budget = self.mode.payload(b.len());
        if !b[0].is_ascii()
            && let Some(tokens) = runs::count(text, index, self.mode, budget)
        {
            return tokens;
        }
        if matches!(self.mode, Mode::Fast | Mode::Tiny) {
            let (p, h) = tables(FAST, index);
            score::<2>(b, budget, self.family, p, h)
        } else {
            let (p, h) = tables(CONTEXT, index);
            score::<1>(b, budget, self.family, p, h)
        }
    }

    /// Estimate and describe the work done.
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
}

/// Estimate with v2 balanced mode for o200k.
pub fn estimate(text: &str) -> Estimate {
    Estimator::default().estimate(text)
}

const ROWS: usize = Family::NAMES.len();
const PAIRS: usize = 1 << 16;
const BUCKETS: usize = 1 << 17;
const WIDTH: usize = 64;

// For Tiny, 16 smaller windows give better coverage of mixed sections.
// Called only for partial scans where the budget is the mode's actual cap.
const fn width(budget: usize) -> usize {
    if budget == 512 { 32 } else { WIDTH }
}
const TABLE_BYTES: usize = ROWS * (PAIRS * 2 + BUCKETS);
type Rates = [[u8; 2]; PAIRS];
type Context = [u8; BUCKETS];
static FAST: &[u8; TABLE_BYTES] = include_bytes!(concat!(env!("OUT_DIR"), "/v2_fast.bin"));
static CONTEXT: &[u8; TABLE_BYTES] = include_bytes!(concat!(env!("OUT_DIR"), "/v2_context.bin"));

#[inline]
fn tables(data: &[u8; TABLE_BYTES], index: usize) -> (&Rates, &Context) {
    let (pairs, context) = data.split_at(ROWS * PAIRS * 2);
    let row = &pairs.as_chunks::<2>().0.as_chunks::<PAIRS>().0[index];
    (row, &context.as_chunks::<BUCKETS>().0[index])
}

// The newest byte is most significant. The last pair gives a cost in
// 1/4096 tokens. The signed correction uses 1/32 tokens. Hash collisions
// share a learned rate. Neither lookup needs tokenizer vocabulary data.
#[inline(always)]
fn delta(h: &Context, x: u32) -> i64 {
    let i = x.wrapping_mul(0x9e37_79b9) >> 15;
    i64::from(h[i as usize] as i8) * 128
}

#[inline(always)]
fn pair(p: &Rates, x: u32) -> i64 {
    i64::from(i16::from_le_bytes(p[(x >> 16) as usize]))
}

#[inline(always)]
fn point(p: &Rates, h: &Context, x: u32) -> i64 {
    pair(p, x) + delta(h, x)
}

// windows(4).step_by(STEP), including the real bytes immediately before
// each sample. A byte window can start partway through a UTF-8 character.
#[inline(always)]
fn window<const STEP: usize>(b: &[u8], p: &Rates, h: &Context) -> i64 {
    let mut sum = 0i64;
    let mut pos = 0;
    // Independent unaligned loads expose multiple lookups to the CPU.
    while pos + 15 * STEP + 4 <= b.len() {
        for j in 0..16 {
            let i = pos + j * STEP;
            sum += point(p, h, u32::from_le_bytes(b[i..i + 4].try_into().unwrap()));
        }
        pos += 16 * STEP;
    }
    while pos + 4 <= b.len() {
        sum += point(
            p,
            h,
            u32::from_le_bytes(b[pos..pos + 4].try_into().unwrap()),
        );
        pos += STEP;
    }
    sum
}

// Give each stratum a fixed phase. The monotone offsets keep the windows
// disjoint and avoid repeatedly selecting one column of a table.
const PHASES: [u16; 16384 / WIDTH] = {
    let mut phases = [0u16; 16384 / WIDTH];
    let mut i = 0;
    while i < phases.len() {
        let x = (i as u32 + 1).wrapping_mul(0x9e37_79b9);
        let x = (x ^ (x >> 16)).wrapping_mul(0x7feb_352d);
        phases[i] = ((x ^ (x >> 15)).wrapping_mul(0x846c_a68b) >> 16) as u16;
        i += 1;
    }
    phases
};

fn offset(slack: usize, i: usize, count: usize) -> usize {
    let f = (i << 16) + usize::from(PHASES[i]);
    ((slack as u128 * f as u128) >> (16 + count.trailing_zeros())) as usize
}

#[inline(always)]
fn span(len: usize, budget: usize, step: usize, i: usize) -> core::ops::Range<usize> {
    let w = width(budget);
    let left = w * i + step * offset((len - budget) / step, i, budget / w);
    let start = if i == 0 {
        left
    } else {
        left - (3 / step) * step
    };
    start..left + w
}

// Pad only the two true ends with 0xff, which never occurs in UTF-8.
// Fast keeps odd-indexed windows plus both boundary pairs. Balanced and
// Full keep every pair and every four-byte window. This also handles n < 3.
#[inline(always)]
fn ends<const STEP: usize>(b: &[u8], p: &Rates, h: &Context) -> i64 {
    let n = b.len();
    let mut x = u32::MAX;
    let mut edges = 0;
    for (i, &value) in b[..n.min(3)].iter().enumerate() {
        x = (x >> 8) | (u32::from(value) << 24);
        if STEP == 1 || i == 1 {
            edges += point(p, h, x);
        } else if i == 0 {
            edges += pair(p, x);
        }
    }
    if n >= 3 {
        x = u32::from_le_bytes([255, b[n - 3], b[n - 2], b[n - 1]]);
    }
    let a = (x >> 8) | 0xff00_0000;
    let b = (a >> 8) | 0xff00_0000;
    let c = (b >> 8) | 0xff00_0000;
    edges
        + pair(p, a)
        + if STEP == 1 {
            delta(h, a) + delta(h, b) + delta(h, c)
        } else if n % 2 == 1 {
            delta(h, a) + delta(h, c)
        } else {
            delta(h, b)
        }
}

// GLM-4 and GLM-5 tokenize varied or non-zero digit runs at very different
// rates from repeated zeros. Keep the per-byte shortcut only for identical
// digits in those two families and use the local scorer for mixtures.
#[inline]
fn run_candidate(bytes: &[u8], family: Family) -> Option<Run> {
    match Run::candidate(bytes) {
        Some(Run::Digit) if matches!(family.index(), 16 | 22) => {
            (bytes[0] == bytes[bytes.len() - 1]).then_some(Run::Byte(bytes[0]))
        }
        other => other,
    }
}

#[inline]
fn score<const STEP: usize>(
    b: &[u8],
    budget: usize,
    family: Family,
    p: &Rates,
    h: &Context,
) -> u64 {
    let len = b.len();
    let mut run = run_candidate(b, family);
    if budget == len
        && let Some(r) = run.filter(|r| r.matches(b))
    {
        return r.for_family(family, len);
    }
    let edges = ends::<STEP>(b, p, h);
    if budget == len {
        // Full alone is unbounded. Chunk only when the ordinary sum might overflow.
        if len > u32::MAX as usize {
            return large(b, p, h, edges);
        }
        return round(edges + window::<STEP>(b, p, h), len);
    }

    let count = budget / width(budget);
    let mut sum = 0i64;
    run = run.filter(|r| r.matches(&b[..3]) && r.matches(&b[len - 3..]));
    for i in 0..count {
        let chunk = &b[span(len, budget, STEP, i)];
        run = run.filter(|r| r.matches(chunk));
        sum += window::<STEP>(chunk, p, h);
    }
    if let Some(r) = run {
        return r.for_family(family, len);
    }
    // Extrapolate interior positions only. The first window contributes
    // fewer points as the true prefix costs are already included in edges.
    let available = (len - 4) / STEP + 1;
    let taken = (budget - 4) / STEP + 1;
    if len > u32::MAX as usize {
        let wide = i128::from(sum) * available as i128 / taken as i128;
        return rounded_wide(i128::from(edges) + wide, len);
    }
    round(edges + sum * available as i64 / taken as i64, len)
}

#[inline]
fn round(total: i64, len: usize) -> u64 {
    ((total + 2048) >> 12).clamp(1, len as i64) as u64
}

fn rounded_wide(total: i128, len: usize) -> u64 {
    ((total + 2048) >> 12).clamp(1, len as i128) as u64
}

#[cold]
fn large(b: &[u8], p: &Rates, h: &Context, edges: i64) -> u64 {
    let mut score = i128::from(edges);
    let mut pos = 0;
    while pos < b.len() - 3 {
        let end = (pos + 1_048_576).min(b.len() - 3);
        score += i128::from(window::<1>(&b[pos..end + 3], p, h));
        pos = end;
    }
    rounded_wide(score, b.len())
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    use std::vec;

    #[test]
    fn all_sampled_spans_fit_and_keep_their_phase() {
        for len in [
            513,
            2049,
            4097,
            10_011,
            32767,
            32768,
            131071,
            131072,
            usize::MAX / 2,
            usize::MAX,
        ] {
            for (mode, step) in [(Mode::Tiny, 2), (Mode::Fast, 2), (Mode::Balanced, 1)] {
                let payload = mode.payload(len);
                if payload == len {
                    continue;
                }
                let w = width(payload);
                let count = payload / w;
                assert!(count.is_power_of_two());
                assert!(count <= PHASES.len());
                let mut end = 0;
                let mut points = 0;
                for i in 0..count {
                    let range = span(len, payload, step, i);
                    assert!(range.end <= len && range.end - w >= end);
                    assert_eq!(range.start % step, 0);
                    points += (range.len() - 4) / step + 1;
                    end = range.end;
                }
                assert_eq!(points, (payload - 4) / step + 1);
            }
        }
    }

    #[test]
    fn wide_accumulator_preserves_chunk_boundaries() {
        let (p, h) = tables(CONTEXT, 0);
        let mut data = vec![b' '; 2 * 1_048_576 + 11];
        for (i, b) in data.iter_mut().enumerate() {
            *b = b"token-window!\n"[i % 14];
        }
        let e = ends::<1>(&data, p, h);
        assert_eq!(
            large(&data, p, h, e),
            round(e + window::<1>(&data, p, h), data.len())
        );
    }
}
