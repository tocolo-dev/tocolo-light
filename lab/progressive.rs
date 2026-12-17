//! Reuse every local score as the sample expands. Forcing the last stage
//! must reproduce the existing 4 KiB, 32-byte-window estimator bit for bit.
use super::super::{Mode, PHASES, numbers, offset, round, rounded_wide, runs};
use super::Boundary;

const CAP: usize = 4096;
const WIDTH: usize = 32;
const COUNT: usize = CAP / WIDTH;
const PAIRS: usize = CAP / 2;

// Each prefix of 16, 32, 64, 128 windows covers that many disjoint
// strata. Within each group of eight vary the order by a fixed shift.
const ORDER: [usize; COUNT] = {
    let mut order = [0; COUNT];
    let mut i = 0;
    while i < COUNT {
        let stripe = i & 15;
        let phase = (i >> 4).reverse_bits() >> (usize::BITS - 3);
        order[i] = stripe * 8 + (phase ^ (PHASES[stripe] >> 13) as usize);
        i += 1;
    }
    order
};

// Compare the estimated standard error of the window mean with a
// percentage of the mean. This is a stopping heuristic. Windows are
// deterministic, and the model can have systematic error at any budget.
#[inline]
fn stable<const PERCENT: i64>(n: i64, sum: i64, squares: i64) -> bool {
    const {
        assert!(matches!(PERCENT, 0 | 2 | 3 | 4));
    }
    // Q6 window magnitude <= 16 * (191 + 256). The larger side of this
    // comparison is bounded by (128 * 7152)^2 * 10000 < 2^53.
    PERCENT > 0
        && sum > 0
        && (n * squares - sum * sum) * 10000 <= PERCENT * PERCENT * (n - 1) * sum * sum
}

impl Boundary<'_, { 1 << 20 }, 1, { 1 << 24 }, 1> {
    /// Return the count and the chosen interior byte budget. As in Fast,
    /// the budget excludes endpoints, shared neighbors and run checks.
    pub fn progressive<const PERCENT: i64>(&self, text: &str) -> (u64, usize) {
        let b = text.as_bytes();
        let n = b.len();
        let available = n.saturating_sub(3) / 2;
        if available <= PAIRS {
            return (self.tokens::<2, true, WIDTH>(text, CAP), n.min(CAP));
        }
        let family = self.base.family();
        if !b[0].is_ascii()
            && let Some(count) = runs::count(text, family.index() as usize, Mode::Fast, CAP)
        {
            return (count, CAP);
        }
        let first = [255, b[0], b[1], b[2]];
        let last = (n - 1) & !1;
        let tail = [b[last - 1], b[last], *b.get(last + 1).unwrap_or(&255), 255];
        let ends = self.point::<true>(u32::from_le_bytes(first))
            + self.point::<true>(u32::from_le_bytes(tail));
        let mut run =
            numbers::candidate(b, family).filter(|r| r.matches(&b[..3]) && r.matches(&b[n - 3..]));
        let mut sum = 0_i64;
        let mut squares = 0_i64;
        let mut count = 16;
        let mut start = 0;
        loop {
            for &j in &ORDER[start..count] {
                let pos = 1 + j * WIDTH + 2 * offset(available - PAIRS, j, COUNT);
                let chunk = &b[pos..pos + WIDTH + 2];
                // All points of this particular projection are multiples
                // of 64, so this conversion discards no information.
                let q = self.window::<2, true>(chunk) / 64;
                sum += q;
                squares += q * q;
                run = run.filter(|r| r.matches(chunk));
            }
            if count == COUNT || (run.is_none() && stable::<PERCENT>(count as i64, sum, squares)) {
                break;
            }
            start = count;
            count *= 2;
        }
        let budget = count * WIDTH;
        if let Some(r) = run {
            return (r.for_family(family, n), budget);
        }
        let taken = budget / 2;
        let estimate = if n > u32::MAX as usize {
            rounded_wide(
                i128::from(ends) + i128::from(sum * 64) * available as i128 / taken as i128,
                n,
            )
        } else {
            round(ends + sum * 64 * available as i64 / taken as i64, n)
        };
        (estimate, budget)
    }
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    use crate::v2::Estimator;
    use std::{string::String, vec};

    #[test]
    fn nested_strata() {
        for n in [16, 32, 64, 128] {
            let mut seen = [false; COUNT];
            for j in &ORDER[..n] {
                let stratum = j * n / COUNT;
                assert!(!seen[stratum]);
                seen[stratum] = true;
            }
            assert!(seen[..n].iter().all(|&x| x));
        }
    }

    #[test]
    fn integer_stopping() {
        assert!(!stable::<0>(16, 1600, 160000));
        assert!(stable::<2>(16, 1600, 160000));
        assert!(!stable::<4>(16, 0, 0));
        assert!(!stable::<4>(16, 800, 80000));
        assert!(!stable::<2>(64, 6400, 640000 + 30000));
        assert!(stable::<3>(64, 6400, 640000 + 30000));
        assert!(stable::<2>(128, 128 * 7152, 128 * 7152 * 7152));
    }

    #[test]
    fn full_order_and_stopping() {
        let mut data = vec![96u8; (1 << 24) + (1 << 20)];
        data[1 << 24..].fill(0);
        let model = Boundary::new(Estimator::new("gpt-4o").unwrap(), &data);
        let text = "abcde".repeat(4000);
        assert_eq!(model.progressive::<2>(&text).1, 512);
        assert_eq!(model.progressive::<0>(&text).1, 4096);
        for (i, slot) in data.iter_mut().enumerate() {
            *slot = i.wrapping_mul(0x9e37_79b9).rotate_left(7) as u8;
        }
        for family in ["o200k", "glm4"] {
            let model = Boundary::new(Estimator::new(family).unwrap(), &data);
            let mixed: String = "語💡Δ abc\n \0".repeat(4100);
            let cases = [
                "a".repeat(8801),
                "12309".repeat(5000),
                "語".repeat(3000),
                mixed,
            ];
            for text in &cases {
                for n in (4085..4115).chain([0, 1, 2, 3, 8191, 8192, 8193, text.len()]) {
                    let s = &text[..text.floor_char_boundary(n)];
                    let fixed = model.tokens::<2, true, WIDTH>(s, CAP);
                    assert_eq!(model.progressive::<0>(s), (fixed, s.len().min(CAP)));
                    let (mut previous, mut cap) = (fixed, CAP);
                    for (value, k) in [
                        model.progressive::<2>(s),
                        model.progressive::<3>(s),
                        model.progressive::<4>(s),
                    ] {
                        assert!(k <= cap && k <= s.len());
                        if k == cap || s.len() <= CAP {
                            assert_eq!(value, previous);
                        }
                        (previous, cap) = (value, k);
                    }
                }
            }
        }
    }
}
