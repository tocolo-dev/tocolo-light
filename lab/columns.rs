//! Evaluate one string for several families in one pass.
//! Transpose calibration tables offline so the model dimension is contiguous.
use super::{Mode, Run, offset, runs};
use crate::Family;

const TRI: usize = 1 << 24;
const FOUR: usize = 1 << 20;
const SIX: usize = 1 << 21;

/// Keep family order explicit. Loading, transposing and validation are external.
/// The fingerprint array is identical across all families in this calibration.
pub struct Columns<'a, const N: usize> {
    families: [Family; N],
    tri: &'a [[u8; N]; TRI],
    four: &'a [[u8; N]; FOUR],
    extra: &'a [[u8; N]; SIX],
    tags: &'a [u8; SIX],
}

impl<'a, const N: usize> Columns<'a, N> {
    /// Use only data verified against the matching family manifest.
    pub fn new(families: [Family; N], data: &'a [u8]) -> Self {
        const { assert!(N > 0 && N <= 32) }
        let (tri, raw) = data.split_at(TRI * N);
        let (four, raw) = raw.split_at(FOUR * N);
        let (extra, tags) = raw.split_at(SIX * N);
        Self {
            families,
            tri: tri.as_chunks::<N>().0.try_into().unwrap(),
            four: four.as_chunks::<N>().0.try_into().unwrap(),
            extra: extra.as_chunks::<N>().0.try_into().unwrap(),
            tags: tags.try_into().unwrap(),
        }
    }

    /// A block never accumulates more than 8,196 pair scores, each under
    /// 576 in absolute value. Even the longer sampled budget fits in i32.
    #[inline(always)]
    fn add<const DEEP: bool>(&self, x: u64, acc: &mut [i32; N]) {
        let word = if DEEP { (x >> 8) as u32 } else { x as u32 };
        let base = &self.tri[word as usize & (TRI - 1)];
        let index = word.wrapping_mul(0x9e37_79b9) >> 12;
        let delta = &self.four[index as usize];
        if DEEP {
            let h = (x & 0x0000_ffff_ffff_ffff).wrapping_mul(0x9e37_79b9_7f4a_7c15);
            let slot = (h >> 43) as usize;
            let mask = -i32::from(self.tags[slot] == (h >> 35) as u8);
            let correction = &self.extra[slot];
            for j in 0..N {
                acc[j] += i32::from(base[j]) - 64
                    + i32::from(delta[j] as i8) * 2
                    + (i32::from(correction[j] as i8) & mask);
            }
        } else {
            for j in 0..N {
                acc[j] += i32::from(base[j]) - 64 + i32::from(delta[j] as i8) * 2;
            }
        }
    }

    #[inline(always)]
    fn section<const DEEP: bool, const U: usize>(&self, mut b: &[u8], acc: &mut [i32; N]) {
        let spare = if DEEP { 6 } else { 2 };
        while b.len() >= 2 * U + spare {
            for j in 0..U {
                let i = j * 2;
                let word = if DEEP {
                    u64::from_le_bytes(b[i..i + 8].try_into().unwrap())
                } else {
                    u64::from(u32::from_le_bytes(b[i..i + 4].try_into().unwrap()))
                };
                self.add::<DEEP>(word, acc);
            }
            b = &b[2 * U..];
        }
        while b.len() >= 2 + spare {
            let word = if DEEP {
                u64::from_le_bytes(*b.first_chunk::<8>().unwrap())
            } else {
                u64::from(u32::from_le_bytes(*b.first_chunk::<4>().unwrap()))
            };
            self.add::<DEEP>(word, acc);
            b = &b[2..];
        }
    }

    // Score the first and remaining end pairs with FF outside the text.
    #[inline(always)]
    fn edges<const DEEP: bool>(&self, b: &[u8], body: usize) -> [i32; N] {
        let mut scores = [0; N];
        let left = if DEEP { 2 } else { 1 };
        let (head, mut last) = if let Some(h) = b.first_chunk::<8>() {
            let tail = u64::from_le_bytes(*b.last_chunk::<8>().unwrap());
            let used = b.len() - (2 * (body + 1) - left);
            (u64::from_le_bytes(*h), !(!tail >> (8 * (8 - used))))
        } else {
            let mut tmp = [255; 8];
            tmp[..b.len()].copy_from_slice(b);
            let x = u64::from_le_bytes(tmp);
            (x, !(!x >> (8 * (2 * (body + 1) - left))))
        };
        self.add::<DEEP>(!(!head << (left * 8)), &mut scores);
        for _ in (body + 1)..b.len().div_ceil(2) {
            self.add::<DEEP>(last, &mut scores);
            last = !(!last >> 16);
        }
        scores
    }

    /// Same sample positions, run checks, fixed-point scaling and rounding
    /// as the revised Fast (DEEP=false) and Balanced (DEEP=true) scans.
    pub fn tokens<const DEEP: bool, const U: usize>(&self, text: &str) -> [u64; N] {
        const { assert!(matches!(U, 1 | 2 | 4 | 8)) }
        let n = text.len();
        if n == 0 {
            return [0; N];
        }
        let b = text.as_bytes();
        let cap = if DEEP {
            Mode::Balanced.payload(n).max(4096)
        } else {
            2048
        };
        let spare = if DEEP { 6 } else { 2 };
        let start = usize::from(!DEEP);
        let body = n.saturating_sub(spare + start) / 2;
        let take = cap / 2;
        if !b[0].is_ascii() {
            let budget = if DEEP && body <= take { n } else { cap.min(n) };
            let run = |f: Family| runs::count(text, f.index() as usize, Mode::Fast, budget);
            if let Some(a) = run(self.families[0]) {
                return core::array::from_fn(|j| {
                    if j == 0 {
                        a
                    } else {
                        run(self.families[j]).unwrap()
                    }
                });
            }
        }
        let candidate = Run::candidate(b);
        if body <= take {
            if let Some(r) = candidate.filter(|r| r.matches(b)) {
                return self.families.map(|f| r.for_family(f, n));
            }
            let mut scores = self.edges::<DEEP>(b, body);
            self.section::<DEEP, U>(&b[start..], &mut scores);
            return scores.map(|s| (((s + 32) >> 6) as i64).clamp(1, n as i64) as u64);
        }
        let width = if DEEP { 64 } else { 32 };
        let windows = cap / width;
        let sample = |j| {
            let p = start + j * width + 2 * offset(body - take, j, windows);
            &b[p..p + width + spare]
        };
        let a = if DEEP { 6 } else { 3 };
        let z = if DEEP { 7 } else { 3 };
        if let Some(r) = candidate.filter(|r| {
            r.matches(&b[..a])
                && r.matches(&b[n - z..])
                && (0..windows).all(|j| r.matches(sample(j)))
        }) {
            return self.families.map(|f| r.for_family(f, n));
        }
        let ends = self.edges::<DEEP>(b, body);
        let mut interior = [0; N];
        for j in 0..windows {
            self.section::<DEEP, U>(sample(j), &mut interior);
        }
        // Fast extrapolates before rounding in Q12. Balanced uses Q6.
        // Retain the order to preserve the last bit even for negative sums.
        let scale = if DEEP { 1i128 } else { 64 };
        core::array::from_fn(|j| {
            let total = i128::from(ends[j]) * scale
                + i128::from(interior[j]) * scale * body as i128 / take as i128;
            ((total + 32 * scale) / (64 * scale)).clamp(1, n as i128) as u64
        })
    }
}
