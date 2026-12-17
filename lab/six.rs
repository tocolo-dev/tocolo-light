//! Score each pair or triple with six bytes of context.
use super::{Estimator, Mode, Run, offset, runs};

const SLOTS: usize = 1 << 21;
const KEY: u64 = 0x0000_ffff_ffff_ffff;
const MIX: u64 = 0x9e37_79b9_7f4a_7c15;

/// F is the number of four-byte buckets. T selects a plain correction
/// or a correction gated by one byte of fingerprint. STEP is the
/// number of central bytes whose token starts each point predicts.
pub struct Six<'a, const F: usize, const T: usize, const STEP: usize = 2> {
    base: Estimator,
    tri: &'a [u8; 1 << 24],
    four: &'a [u8; F],
    six: &'a [[u8; T]; SLOTS],
}

impl<'a, const F: usize, const T: usize, const STEP: usize> Six<'a, F, T, STEP> {
    /// Borrow the calibrated tables for this family and layout.
    pub fn new(base: Estimator, weights: &'a [u8]) -> Self {
        let (short, long) = weights.split_at((1 << 24) + F);
        Self::from_parts(base, short, long)
    }

    /// Allow the same immutable table to back a lighter estimator.
    pub fn from_parts(base: Estimator, short: &'a [u8], long: &'a [u8]) -> Self {
        const {
            assert!(F == 0 || F == 1 << 20);
            assert!(T == 1 || T == 2);
            assert!(STEP == 2 || (STEP == 3 && F == 0 && T == 2));
        }
        let (a, c) = short.split_at(1 << 24);
        let (table, left) = long.as_chunks::<T>();
        assert!(left.is_empty());
        Self {
            base,
            tri: a.try_into().unwrap(),
            four: c.try_into().unwrap(),
            six: table.try_into().unwrap(),
        }
    }

    #[inline(always)]
    fn point(&self, x: u64) -> i64 {
        let center = (x >> 8) as u32;
        let mut v = i64::from(self.tri[center as usize & 0x00ff_ffff]) - 64;
        if F != 0 {
            let k = center.wrapping_mul(0x9e37_79b9) >> 12;
            v += 2 * i64::from(self.four[k as usize] as i8);
        }
        let h = (x & KEY).wrapping_mul(MIX);
        let b = self.six[(h >> 43) as usize];
        if T == 1 {
            v + i64::from(b[0] as i8)
        } else {
            // Read the fingerprint and signed adjustment together.
            let entry = u16::from_le_bytes([b[0], b[1]]);
            let hit = entry as u8 == (h >> 35) as u8;
            v + i64::from((entry as i16) >> 8) * i64::from(hit)
        }
    }

    #[inline(always)]
    fn section(&self, b: &[u8]) -> i64 {
        let mut i = 0;
        let mut sum = 0;
        while i + STEP * 7 + 8 <= b.len() {
            for offset in 0..8 {
                let pos = i + STEP * offset;
                sum += self.point(u64::from_le_bytes(b[pos..pos + 8].try_into().unwrap()));
            }
            i += STEP * 8;
        }
        while i + 8 <= b.len() {
            sum += self.point(u64::from_le_bytes(b[i..i + 8].try_into().unwrap()));
            i += STEP;
        }
        sum
    }

    /// Evaluate true edges independently. All interior scores, including
    /// the last full point of each sample, have real neighbors on both sides.
    #[inline(always)]
    fn phase<const ODD: usize>(&self, b: &[u8], cap: usize) -> i128 {
        let n = b.len() - ODD;
        let pad = 4 - STEP - ODD;
        // Shift in 0xff sentinels on the left and right. For the usual
        // case this needs just two fixed, in-bounds loads for the edges.
        let first = if let Some(x) = b.first_chunk::<8>() {
            !(!u64::from_le_bytes(*x) << (pad * 8))
        } else {
            let mut edge = [255; 8];
            let m = b.len().min(6 - pad);
            edge[pad..pad + m].copy_from_slice(&b[..m]);
            u64::from_le_bytes(edge)
        };
        // The three-byte fit moves 40/64 of the obligatory first token
        // into the constant term, just as the original Triples scorer does.
        let mut edges = self.point(first) + if STEP == 3 { 40 } else { 0 };
        let points = n.div_ceil(STEP);
        if points == 1 {
            return i128::from(edges);
        }
        // A native unaligned load reads eight bytes, of which six are
        // significant. The final points need explicit padding.
        let begin = STEP - pad;
        let interior = n.saturating_sub(4 + STEP) / STEP;
        let tail = &b[begin + STEP * interior..];
        let mut word = if let Some(x) = b.last_chunk::<8>() {
            !(!u64::from_le_bytes(*x) >> ((8 - tail.len()) * 8))
        } else {
            let mut end = [255; 8];
            end[..tail.len()].copy_from_slice(tail);
            u64::from_le_bytes(end)
        };
        for _ in 1 + interior..points {
            edges += self.point(word);
            word = (word >> (STEP * 8)) | (u64::MAX << (64 - STEP * 8));
        }
        let taken = cap / STEP;
        if interior <= taken {
            return i128::from(edges + self.section(&b[begin..]));
        }
        let windows = taken / 32;
        let mut sum = 0;
        for j in 0..windows {
            let start = begin + STEP * (32 * j + offset(interior - taken, j, windows));
            sum += self.section(&b[start..start + 31 * STEP + 8]);
        }
        if b.len() > u32::MAX as usize {
            return i128::from(edges) + i128::from(sum) * interior as i128 / taken as i128;
        }
        i128::from(edges + sum * interior as i64 / taken as i64)
    }

    /// Score a pair or triple per step. BOTH averages pair alignments for
    /// texts through the selected payload limit, before rounding once.
    pub fn tokens<const BOTH: bool>(&self, text: &str, cap: usize) -> u64 {
        const { assert!(!BOTH || STEP == 2) }
        assert!(if STEP == 2 {
            matches!(cap, 512 | 1024 | 2048 | 4096 | 8192 | 16384)
        } else {
            matches!(cap, 768 | 1536 | 3072 | 6144 | 12288 | 24576)
        });
        let b = text.as_bytes();
        let n = b.len();
        if n == 0 {
            return 0;
        }
        let family = self.base.family();
        let full = n <= cap + 2 * STEP + 3;
        if !b[0].is_ascii()
            && let Some(count) = runs::count(
                text,
                family.index() as usize,
                Mode::Fast,
                if full { n } else { cap / STEP * 2 },
            )
        {
            return count;
        }
        if let Some(r) = Run::candidate(b) {
            let matching = if full {
                r.matches(b)
            } else {
                let slack = n.saturating_sub(4 + STEP) / STEP - cap / STEP;
                let windows = cap / (32 * STEP);
                r.matches(&b[..6])
                    && r.matches(&b[n - 7..])
                    && (0..windows).all(|j| {
                        let start = 2 * STEP - 4 + STEP * (32 * j + offset(slack, j, windows));
                        r.matches(&b[start..start + 31 * STEP + 8])
                    })
            };
            if matching {
                return r.for_family(family, n);
            }
        }
        let total = self.phase::<0>(b, cap);
        if BOTH && n > 1 && n <= cap {
            let other = self.phase::<1>(b, cap);
            return ((total + other + 64 + 64) >> 7).clamp(1, n as i128) as u64;
        }
        ((total + 32) >> 6).clamp(1, n as i128) as u64
    }
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    use std::{string::String, vec};

    fn scalar<const F: usize, const T: usize, const S: usize>(
        m: &Six<'_, F, T, S>,
        b: &[u8],
        cap: usize,
        odd: usize,
    ) -> i64 {
        let n = b.len() - odd;
        let pad = if S == 2 { 2 } else { 1 };
        let initial = if S == 2 { 0 } else { 40 };
        let inner = (1..n.div_ceil(S))
            .take_while(|j| S * j + 8 <= n + pad)
            .count();
        let at = |j: usize| {
            let i = odd + S * j;
            let mut six = [255; 6];
            for (k, val) in six.iter_mut().enumerate() {
                if let Some(&c) = b.get((i + k).wrapping_sub(pad)) {
                    *val = c;
                }
            }
            let x = six.iter().rev().fold(0u64, |x, &b| x * 256 + u64::from(b));
            let t = u32::from_le_bytes([six[1], six[2], six[3], 0]);
            let word = u32::from_le_bytes(six[1..5].try_into().unwrap());
            let mut rate = i64::from(m.tri[t as usize]) - 64;
            if F > 0 {
                let key = (u64::from(word) * 2654435769) as u32;
                rate += 2 * i64::from(m.four[(key >> 12) as usize] as i8);
            }
            let hash = (u128::from(x) * 11400714819323198485) as u64;
            let raw = m.six[(hash >> 43) as usize];
            if T == 1 || (hash >> 35) as u8 == raw[0] {
                rate += i64::from(raw[T - 1] as i8)
            }
            rate
        };
        if inner <= cap / S {
            return initial + (0..n.div_ceil(S)).map(at).sum::<i64>();
        }
        let mut total = initial + at(0);
        for j in (inner + 1)..n.div_ceil(S) {
            total += at(j)
        }
        let mut interior = 0;
        let windows = cap / (S * 32);
        for j in 0..windows {
            let frac = (j << 16) + usize::from(super::super::PHASES[j]);
            let first = 1 + 32 * j + (inner - cap / S) * frac / (windows * 65536);
            for q in first..first + 32 {
                interior += at(q);
            }
        }
        total + interior * inner as i64 / (cap / S) as i64
    }

    fn check<const F: usize, const T: usize>() {
        let mut weights = vec![0u8; (1 << 24) + F + SLOTS * T];
        for (i, v) in weights.iter_mut().enumerate() {
            let h = (i as u32).wrapping_mul(0x9583_8123);
            *v = if i < 1 << 24 {
                76 + (h >> 26) as u8
            } else {
                ((h % 17) as i8 - 8) as u8
            }
        }
        let m = Six::<F, T>::new(Estimator::default(), &weights);
        let s = "a例&2🌊t ☀️/é-\0".repeat(2200);
        assert_eq!(m.tokens::<false>("", 512), 0);
        for n in (1..111)
            .chain(496..542)
            .chain(1022..1040)
            .chain([2047, 2059, 4095, 4101, 16384, 16393, 30217])
        {
            let mut text = String::from(&s[..s.floor_char_boundary(n)]);
            while text.len() < n {
                text.push('q')
            }
            let cap = if n <= 1024 {
                512
            } else if n <= 2048 {
                1024
            } else if n <= 10000 {
                2048
            } else {
                16384
            };
            let first = scalar(&m, text.as_bytes(), cap, 0);
            assert_eq!(m.phase::<0>(text.as_bytes(), cap), i128::from(first));
            let expected = ((first + 32) >> 6).clamp(1, n as i64) as u64;
            assert_eq!(m.tokens::<false>(&text, cap), expected, "n={n}");
            let both = if n > 1 && n <= cap {
                let next = scalar(&m, text.as_bytes(), cap, 1);
                assert_eq!(m.phase::<1>(text.as_bytes(), cap), i128::from(next));
                ((first + next + 128) >> 7).clamp(1, n as i64) as u64
            } else {
                expected
            };
            assert_eq!(m.tokens::<true>(&text, cap), both, "both n={n}");
        }
        for unit in [" ", "123", "…", "🦉"] {
            let text = unit.repeat(9000);
            assert_eq!(
                m.tokens::<true>(&text, 2048),
                m.base.with_mode(Mode::Fast).tokens(&text)
            );
        }
    }
    #[test]
    fn layouts_agree_with_explicitly_padded_contexts() {
        check::<0, 1>();
        check::<0, 2>();
        check::<{ 1 << 20 }, 2>();
    }

    #[test]
    fn triples_match_padded_contexts() {
        let mut data = vec![0u8; (1 << 24) + 2 * SLOTS];
        for (i, x) in data.iter_mut().enumerate() {
            let h = (i as u32).wrapping_mul(0x247f_71a1);
            *x = if i < 1 << 24 {
                80 + (h >> 26) as u8
            } else {
                (h >> 24) as u8
            };
        }
        let m = Six::<0, 2, 3>::new(Estimator::default(), &data);
        assert_eq!(m.tokens::<false>("", 768), 0);
        let text = "K0日本語~¿🪐x00\n ".repeat(2000);
        for n in (1..72)
            .chain(755..804)
            .chain(3068..3089)
            .chain([871, 1509, 7778, 26032])
        {
            let mut sample = String::from(&text[..text.floor_char_boundary(n)]);
            while sample.len() < n {
                sample.push('w')
            }
            let cap = if n < 2000 {
                768
            } else if n < 8000 {
                3072
            } else {
                24576
            };
            let raw = scalar(&m, sample.as_bytes(), cap, 0);
            assert_eq!(
                m.phase::<0>(sample.as_bytes(), cap),
                i128::from(raw),
                "n={n}"
            );
            assert_eq!(
                m.tokens::<false>(&sample, cap),
                ((raw + 32) >> 6).clamp(1, n as i64) as u64
            );
        }
    }
}
