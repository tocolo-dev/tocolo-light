//! Estimate the error introduced by using a short sample.
//! The same small byte prices are evaluated on a narrow and a wide sample.
//! The difference between their means adjusts a Fast estimate.
use super::{Boundary, Mode, offset, round, rounded_wide, runs};

/// One signed score per byte, in 64ths of a token, plus an optional
/// adjustment to repeated bytes. Initialized once per estimator.
#[derive(Clone, Copy)]
pub struct Prices {
    /// Select by the high nibble of a non-repeated byte.
    pub high: [i8; 16],
    /// Add the contribution from the low nibble.
    pub low: [i8; 16],
    /// Use this price alone for consecutive identical bytes.
    pub repeat: [i8; 16],
}

impl Prices {
    /// The two terms on non-repeats must fit together in an i8 lane.
    pub fn new(data: &[u8]) -> Self {
        let [a, b, c] = <&[[u8; 16]; 3]>::try_from(data.as_chunks::<16>().0).unwrap();
        assert_eq!(data.len(), 48);
        let high = a.map(|v| v as i8);
        let low = b.map(|v| v as i8);
        assert!(
            high.iter()
                .all(|x| low.iter().all(|&y| x.checked_add(y).is_some()))
        );
        Self {
            high,
            low,
            repeat: c.map(|v| v as i8),
        }
    }

    #[inline(always)]
    fn point(&self, prev: u8, c: u8) -> i8 {
        let i = (c >> 4) as usize;
        if c == prev {
            self.repeat[i]
        } else {
            self.high[i] + self.low[(c & 15) as usize]
        }
    }
}

/// Source for the small samples. Copying an empty state makes a new
/// accumulator. A pass feeds at most 4,096 bytes plus one neighbor per block.
pub trait Scan: Copy {
    /// The first byte is context for the following 16 bytes.
    fn block(&mut self, bytes: &[u8; 17]);
    /// Sum of the signed prices in 64ths of a token.
    fn sum(self) -> i64;
}

/// Portable specification for the second pass.
#[derive(Clone, Copy)]
pub struct Scalar<'a>(&'a Prices, i64);

impl<'a> Scalar<'a> {
    /// Empty scalar accumulator.
    pub fn new(prices: &'a Prices) -> Self {
        Self(prices, 0)
    }
}

impl Scan for Scalar<'_> {
    #[inline(always)]
    fn block(&mut self, bytes: &[u8; 17]) {
        for j in 0..16 {
            self.1 += i64::from(self.0.point(bytes[j], bytes[j + 1]));
        }
    }
    #[inline]
    fn sum(self) -> i64 {
        self.1
    }
}

/// Score the whole aligned interior or take one 64-byte window per
/// stratum, using exactly the same phase function as the Fast pass.
#[inline(always)]
fn broad<const LIMIT: usize, L: Scan>(b: &[u8], available: usize, mut scan: L) -> (i64, usize) {
    let pairs = (available & !7).min(LIMIT / 2);
    if available <= LIMIT / 2 {
        for j in 0..pairs / 8 {
            let begin = 1 + j * 16;
            scan.block(b[begin..begin + 17].try_into().unwrap());
        }
    } else {
        let count = LIMIT / 64;
        for j in 0..count {
            let begin = 1 + j * 64 + 2 * offset(available - pairs, j, count);
            let window = b[begin..begin + 65].first_chunk::<65>().unwrap();
            for k in 0..4 {
                scan.block(window[k * 16..k * 16 + 17].try_into().unwrap());
            }
        }
    }
    (scan.sum() * 64, pairs)
}

#[inline]
fn finish(
    n: usize,
    ends: i64,
    residual: i64,
    pairs: usize,
    total: usize,
    coarse: i64,
    wide: usize,
) -> u64 {
    // At most 2,048 low-cost pairs and 1,024 Fast pairs. Products for
    // inputs through 4 GiB fit in i64. Signed division truncates toward
    // zero. Add the two independently extrapolated terms before rounding.
    if n <= u32::MAX as usize {
        round(
            ends + residual * total as i64 / pairs as i64 + coarse * total as i64 / wide as i64,
            n,
        )
    } else {
        rounded_wide(
            i128::from(ends)
                + i128::from(residual) * total as i128 / pairs as i128
                + i128::from(coarse) * total as i128 / wide as i128,
            n,
        )
    }
}

impl Boundary<'_, { 1 << 20 }, 1, { 1 << 24 }, 1> {
    /// Keep the exact Fast path on small inputs. On larger inputs
    /// extrapolate only the part of the detailed cost that the cheap
    /// model did not predict. Optionally count that cheap term alone
    /// over the interior as a control.
    #[inline]
    pub fn adjust<const CAP: usize, const LIMIT: usize, const ONLY: bool, L: Scan>(
        &self,
        text: &str,
        start: L,
    ) -> u64 {
        const {
            assert!(matches!(CAP, 512 | 1024 | 2048));
            assert!(matches!(LIMIT, 2048 | 4096) && CAP < LIMIT);
        }
        let b = text.as_bytes();
        let n = b.len();
        let available = n.saturating_sub(3) / 2;
        let taken = CAP / 2;
        if available <= taken {
            return self.tokens::<2, true, 16>(text, CAP);
        }
        let family = self.base.family();
        if !b[0].is_ascii()
            && let Some(k) = runs::count(text, family.index() as usize, Mode::Fast, CAP)
        {
            return k;
        }
        let head = [255, b[0], b[1], b[2]];
        let j = (n - 1) & !1;
        let tail = [b[j - 1], b[j], *b.get(j + 1).unwrap_or(&255), 255];
        let ends = self.point::<true>(u32::from_le_bytes(head))
            + self.point::<true>(u32::from_le_bytes(tail));
        let count = CAP / 16;
        let mut narrow = start;
        let mut detail = 0;
        let mut run = super::super::numbers::candidate(b, family)
            .filter(|r| r.matches(&b[..3]) && r.matches(&b[n - 3..]));
        for j in 0..count {
            let begin = 1 + j * 16 + 2 * offset(available - taken, j, count);
            let chunk = b[begin..begin + 18].first_chunk::<18>().unwrap();
            if !ONLY {
                detail += self.window::<2, true>(chunk);
                narrow.block(chunk.first_chunk::<17>().unwrap());
            }
            run = run.filter(|r| r.matches(chunk));
        }
        if let Some(r) = run {
            return r.for_family(family, n);
        }
        let (coarse, wide) = broad::<LIMIT, L>(b, available, start);
        finish(
            n,
            ends,
            detail - narrow.sum() * 64,
            taken,
            available,
            coarse,
            wide,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn signed_rounding_and_wide_inputs() {
        for n in [516usize, 1024, 4097, 100000, usize::MAX / 2] {
            let available = n.saturating_sub(3) / 2;
            for delta in [-14420, 0, 17938] {
                let broad_price = 786433;
                let expected = rounded_wide(
                    1405 + i128::from(delta) * available as i128 / 256
                        + i128::from(broad_price) * available as i128 / 1024,
                    n,
                );
                assert_eq!(
                    finish(n, 1405, delta, 256, available, broad_price, 1024),
                    expected
                );
            }
        }
    }
    #[test]
    fn real_left_neighbor_and_disjoint_weights() {
        let prices = Prices {
            high: [3; 16],
            low: [-1; 16],
            repeat: [-2; 16],
        };
        let mut s = Scalar::new(&prices);
        let mut bytes = [9; 17];
        bytes[0] = 0;
        s.block(&bytes);
        assert_eq!(s.sum(), 2 - 15 * 2);
        let b = [3; 8000];
        assert_eq!(
            broad::<2048, _>(&b, 513, Scalar::new(&prices)),
            (-2 * 1024 * 64, 512)
        );
        assert_eq!(
            broad::<4096, _>(&b, 3700, Scalar::new(&prices)),
            (-2 * 4096 * 64, 2048)
        );
    }
    #[test]
    #[should_panic]
    fn overflow_is_rejected_at_construction() {
        Prices::new(&[64; 48]);
    }
}
