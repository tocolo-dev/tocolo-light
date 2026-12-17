//! Experimental scoring of true token boundaries learned offline.
//! Only the isolated lab crate includes this module.
use super::{Estimator, Mode, PAIRS, Run, offset, round, rounded_wide, runs};

/// One family and one fit. N is the number of hash buckets. Each bucket
/// stores a signed byte or a signed 16-bit correction with a tag. B selects
/// a two-byte or three-byte direct index, independent of the hash table.
pub struct Boundary<'a, const N: usize, const K: usize, const B: usize = PAIRS, const P: usize = 2>
{
    base: Estimator,
    rates: &'a [[u8; P]; B],
    context: &'a [[u8; K]; N],
}

impl<'a, const N: usize, const K: usize, const B: usize, const P: usize> Boundary<'a, N, K, B, P> {
    /// Read pre-quantized weights. The caller chooses the fitted family.
    pub fn new(base: Estimator, data: &'a [u8]) -> Self {
        let (rates, context) = data.split_at(B * P);
        Self::from_parts(base, rates, context)
    }

    /// Borrow a family-specific rate table and a possibly shared correction.
    pub fn from_parts(base: Estimator, p: &'a [u8], h: &'a [u8]) -> Self {
        const {
            assert!(N == 0 || N.is_power_of_two() && N >= 65536);
            assert!(matches!(K, 1 | 4));
            assert!(B == PAIRS || B == 1 << 24);
            assert!(matches!(P, 1 | 2));
        }
        assert_eq!(p.len(), B * P);
        assert_eq!(h.len(), N * K);
        Self {
            base,
            rates: p.as_chunks::<P>().0.try_into().unwrap(),
            context: h.as_chunks::<K>().0.try_into().unwrap(),
        }
    }

    #[inline(always)]
    fn lookup(&self, index: u32) -> i64 {
        let entry = &self.rates[index as usize & (B - 1)];
        if P == 1 {
            (i64::from(entry[0]) - 64) * 64
        } else {
            i64::from(i16::from_le_bytes(entry[..2].try_into().unwrap()))
        }
    }

    #[inline(always)]
    fn point<const BOTH: bool>(&self, x: u32) -> i64 {
        // A trigram table contains both rates and their joint adjustment.
        // The direct variant needs only this one load per two bytes.
        let left = if BOTH { self.lookup(x) } else { 0 };
        let base = if B == PAIRS {
            left + self.lookup(x >> 8)
        } else {
            left
        };
        if N == 0 {
            return base;
        }
        let hash = x.wrapping_mul(0x9e37_79b9);
        let bucket = &self.context[(hash >> (32 - N.trailing_zeros())) as usize];
        let delta = if K == 1 {
            i64::from(bucket[0] as i8) * 128
        } else {
            // Load the tag and correction together, avoiding a data-dependent
            // branch for each context that collides with the most common one.
            let entry = u32::from_le_bytes(bucket[..4].try_into().unwrap());
            let hit = (entry ^ hash) as u16 == 0;
            i64::from((entry as i32) >> 16) * i64::from(hit)
        };
        base + delta
    }

    #[inline(always)]
    fn window<const STEP: usize, const BOTH: bool>(&self, b: &[u8]) -> i64 {
        let mut sum = 0;
        let mut pos = 0;
        // Eight points kept the paired lookups in registers on the test Mac.
        // A larger unroll slowed the paired and tagged models considerably.
        while pos + STEP * 7 + 4 <= b.len() {
            for j in 0..8 {
                let i = pos + j * STEP;
                sum += self.point::<BOTH>(u32::from_le_bytes(b[i..i + 4].try_into().unwrap()));
            }
            pos += 8 * STEP;
        }
        while pos + 4 <= b.len() {
            sum += self.point::<BOTH>(u32::from_le_bytes(b[pos..pos + 4].try_into().unwrap()));
            pos += STEP;
        }
        sum
    }

    /// A stride-one model starts with one token and sums internal cuts.
    /// A stride-two model predicts the number of token starts in each pair
    /// of bytes, including the initial token. Preserve both document ends.
    pub fn tokens<const STEP: usize, const BOTH: bool, const WIDTH: usize>(
        &self,
        text: &str,
        cap: usize,
    ) -> u64 {
        const {
            assert!(STEP == 2 || (STEP == 1 && !BOTH));
            assert!(B == PAIRS || BOTH);
            assert!(matches!(WIDTH, 16 | 32 | 64 | 128));
        }
        assert!(matches!(cap, 512 | 1024 | 2048 | 4096 | 8192 | 16384));
        assert!(cap / WIDTH <= 256);
        let b = text.as_bytes();
        let n = b.len();
        if n == 0 {
            return 0;
        }
        let family = self.base.family();
        let mode = if STEP == 1 {
            Mode::Balanced
        } else {
            Mode::Fast
        };
        if !b[0].is_ascii()
            && let Some(count) = runs::count(text, family.index() as usize, mode, n.min(cap))
        {
            return count;
        }
        let mut run = Run::candidate(b);
        let available = n.saturating_sub(3) / STEP;
        let taken = cap / STEP;
        if available <= taken
            && let Some(r) = run.filter(|r| r.matches(b))
        {
            return r.for_family(family, n);
        }

        let mut ends = if STEP == 1 { 4096 } else { 0 };
        if STEP == 1 && n == 1 {
            return 1;
        }
        let first = [
            255,
            b[0],
            *b.get(1).unwrap_or(&255),
            *b.get(2).unwrap_or(&255),
        ];
        ends += self.point::<BOTH>(u32::from_le_bytes(first));
        if n >= 3 {
            let last = if STEP == 1 { n - 2 } else { (n - 1) & !1 };
            let word = [b[last - 1], b[last], *b.get(last + 1).unwrap_or(&255), 255];
            ends += self.point::<BOTH>(u32::from_le_bytes(word));
        }
        if available <= taken {
            return round(ends + self.window::<STEP, BOTH>(&b[STEP - 1..]), n);
        }

        // Sample a power of two of disjoint strata, aligned to the trained
        // stride. Only the interior is extrapolated. Real left and right
        // neighbors provide context even for a partial UTF-8 scalar.
        let count = cap / WIDTH;
        let mut sum = 0;
        run = run.filter(|r| r.matches(&b[..3]) && r.matches(&b[n - 3..]));
        for j in 0..count {
            let begin = STEP - 1 + j * WIDTH + STEP * offset(available - taken, j, count);
            let chunk = &b[begin..begin + WIDTH + 4 - STEP];
            sum += self.window::<STEP, BOTH>(chunk);
            run = run.filter(|r| r.matches(chunk));
        }
        if let Some(r) = run {
            return r.for_family(family, n);
        }
        if n > u32::MAX as usize {
            return rounded_wide(
                i128::from(ends) + i128::from(sum) * available as i128 / taken as i128,
                n,
            );
        }
        round(ends + sum * available as i64 / taken as i64, n)
    }
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    use std::{borrow::ToOwned, vec, vec::Vec};

    // Evaluate byte by byte without the optimized edge formulas, windows or
    // unroll. Use the shared deterministic phase for each stratum.
    fn scalar<const N: usize, const K: usize, const B: usize, const P: usize>(
        model: &Boundary<'_, N, K, B, P>,
        text: &str,
        step: usize,
        both: bool,
        cap: usize,
        width: usize,
    ) -> u64 {
        let b = text.as_bytes();
        let n = b.len();
        if n == 0 {
            return 0;
        }
        let points = if step == 1 { n - 1 } else { n.div_ceil(2) };
        let mut sum = if step == 1 { 4096i64 } else { 0 };
        let score = |j: usize| {
            let i = j * step;
            let byte = |k| b.get(k).copied().unwrap_or(255);
            let a = byte(i.wrapping_sub(1));
            let x = [a, byte(i), byte(i + 1), byte(i + 2)];
            let rate = |index: usize| {
                let value = model.rates[index];
                if P == 1 {
                    (i64::from(value[0]) - 64) * 64
                } else {
                    i64::from(i16::from_le_bytes([value[0], value[1]]))
                }
            };
            let mut value = if B == PAIRS {
                let pair = |j: usize| rate(x[j] as usize + 256 * x[j + 1] as usize);
                pair(1) + if both { pair(0) } else { 0 }
            } else {
                rate(x[0] as usize + 256 * x[1] as usize + 65536 * x[2] as usize)
            };
            if N > 0 {
                let hash = u32::from_le_bytes(x).wrapping_mul(0x9e37_79b9);
                let idx = ((u64::from(hash) * N as u64) >> 32) as usize;
                let bucket = &model.context[idx];
                if K == 1 {
                    value += i64::from(bucket[0] as i8) * 128;
                } else if bucket[..2] == hash.to_le_bytes()[..2] {
                    value += i64::from(i16::from_le_bytes([bucket[2], bucket[3]]));
                }
            }
            value
        };
        if points <= 2 + cap / step {
            sum += (0..points).map(score).sum::<i64>();
        } else {
            sum += score(0) + score(points - 1);
            let count = cap / width;
            let slack = points - 2 - cap / step;
            let mut interior = 0;
            for j in 0..count {
                let f = (j << 16) + super::super::PHASES[j] as usize;
                let displacement = (slack as u128 * f as u128 / ((count as u128) << 16)) as usize;
                let first = 1 + j * (width / step) + displacement;
                interior += (first..first + width / step).map(score).sum::<i64>();
            }
            sum += interior * (points - 2) as i64 / (cap / step) as i64;
        }
        ((sum + 2048) >> 12).clamp(1, n as i64) as u64
    }

    fn check<
        const N: usize,
        const K: usize,
        const B: usize,
        const P: usize,
        const STEP: usize,
        const BOTH: bool,
        const W: usize,
    >(
        data: &[u8],
    ) {
        let model = Boundary::<N, K, B, P>::new(Estimator::default(), data);
        let pattern = "¿À字🧮ABCz j(31f) 🐍".repeat(7200);
        for n in (0..137).chain([
            511, 512, 513, 514, 515, 516, 517, 2047, 2048, 2049, 2053, 4095, 4096, 4097, 4101,
            8192, 8193, 8197, 16384, 16385, 16413, 32768, 131071, 131072,
        ]) {
            let mut text = pattern[..pattern.floor_char_boundary(n)].to_owned();
            while text.len() < n {
                text.push('!');
            }
            for cap in [512, 1024, 2048, 4096, 8192, 16384] {
                if cap / W > 256 {
                    continue;
                }
                let got = model.tokens::<STEP, BOTH, W>(&text, cap);
                let want = scalar(&model, &text, STEP, BOTH, cap, W);
                assert_eq!(got, want, "length {n} cap {cap}");
            }
        }
    }

    #[test]
    fn independent_rates_can_share_the_same_correction() {
        type Scorer<'a> = Boundary<'a, { 1 << 18 }, 1, { 1 << 24 }, 1>;
        let rates = vec![87u8; 1 << 24];
        let other = vec![89u8; 1 << 24];
        let context: Vec<u8> = (0..1 << 18).map(|i| (i % 9 - 4) as u8).collect();
        let base = Estimator::default();
        let a = Scorer::from_parts(base, &rates, &context);
        let b = Scorer::from_parts(base, &other, &context);
        assert!(core::ptr::eq(a.context, b.context));
        let text = "The workers share data. 日本語🦊".repeat(1024);
        for m in [&a, &b] {
            for cap in [512, 4096, 16384] {
                assert_eq!(
                    m.tokens::<2, true, 64>(&text, cap),
                    scalar(m, &text, 2, true, cap, 64)
                );
            }
        }
        assert_ne!(
            a.tokens::<2, true, 64>(&text, 4096),
            b.tokens::<2, true, 64>(&text, 4096)
        );
    }

    #[test]
    fn independent_integer_scores() {
        let mut p = Vec::new();
        for i in 0..PAIRS {
            p.extend_from_slice(&((i as u16 % 1109) + 718).to_le_bytes());
        }
        p.extend((0..PAIRS).map(|i| (i as i32 % 7 - 3) as u8));
        check::<PAIRS, 1, PAIRS, 2, 1, false, 64>(&p);
        check::<PAIRS, 1, PAIRS, 2, 2, false, 32>(&p);
        check::<PAIRS, 1, PAIRS, 2, 2, true, 16>(&p);
        p.truncate(PAIRS * 2);
        p.resize(PAIRS * 6, 0);
        // Force a hit for a real interior word among many tag misses.
        let hash = u32::from_le_bytes(*b"ABCz").wrapping_mul(0x9e37_79b9);
        let at = 2 * PAIRS + (hash >> 16) as usize * 4;
        p[at..at + 2].copy_from_slice(&(hash as u16).to_le_bytes());
        p[at + 2..at + 4].copy_from_slice(&(-1025i16).to_le_bytes());
        check::<PAIRS, 4, PAIRS, 2, 1, false, 64>(&p);
        let mut direct = vec![87u8; 1 << 24];
        for (i, cell) in direct.iter_mut().enumerate().step_by(13) {
            *cell += (i % 19) as u8;
        }
        check::<0, 1, { 1 << 24 }, 1, 2, true, 32>(&direct);
        let mut pairs = direct[..PAIRS].to_vec();
        check::<0, 1, PAIRS, 1, 2, true, 64>(&pairs);
        pairs.extend((0..PAIRS).map(|i| (i as i32 % 7 - 3) as u8));
        check::<PAIRS, 1, PAIRS, 1, 2, true, 64>(&pairs);
        direct.extend((0..PAIRS).map(|i| (i as i32 % 9 - 4) as u8));
        check::<PAIRS, 1, { 1 << 24 }, 1, 2, true, 32>(&direct);
        check::<PAIRS, 1, { 1 << 24 }, 1, 2, true, 64>(&direct);
    }
}
