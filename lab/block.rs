//! Predict starts in b, c, d, e with two overlapping pair words and a
//! single correction for abcdef. A missing final pair contributes zero.
use super::{Estimator, Mode, Run, offset, runs};

const TRI: usize = 1 << 24;
const FOUR: usize = 1 << 20;
const SLOTS: usize = 1 << 21;

/// Four-byte scanner with optional four-byte hashes and a single
/// plain or fingerprinted adjustment per block.
pub struct Block<'a, const SHORT: usize, const LONG: usize> {
    base: Estimator,
    tri: &'a [u8; TRI],
    four: &'a [u8; SHORT],
    extra: &'a [[u8; LONG]; SLOTS],
}

impl<'a, const SHORT: usize, const LONG: usize> Block<'a, SHORT, LONG> {
    /// Borrow tables trained for this layout and family.
    pub fn new(base: Estimator, fixed: &'a [u8], long: &'a [u8]) -> Self {
        const {
            assert!(SHORT == FOUR || SHORT == 0);
            assert!(LONG == 1 || LONG == 2);
        }
        let (tri, four) = fixed.split_at(TRI);
        let (extra, rest) = long.as_chunks::<LONG>();
        assert!(rest.is_empty());
        Self {
            base,
            tri: tri.try_into().unwrap(),
            four: four.try_into().unwrap(),
            extra: extra.try_into().unwrap(),
        }
    }

    #[inline(always)]
    fn pair(&self, x: u32) -> i64 {
        let v = i64::from(self.tri[x as usize & (TRI - 1)]) - 64;
        if SHORT == 0 {
            return v;
        }
        let k = x.wrapping_mul(0x9e37_79b9) >> 12;
        v + i64::from(self.four[k as usize] as i8) * 2
    }

    #[inline(always)]
    fn point(&self, x: u64, both: bool) -> i64 {
        let h = (x & 0x0000_ffff_ffff_ffff).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        let raw = self.extra[(h >> 43) as usize];
        let delta = if LONG == 1 {
            raw[0] as i8
        } else {
            let v = u16::from_le_bytes([raw[0], raw[1]]);
            if v as u8 == (h >> 35) as u8 {
                (v >> 8) as i8
            } else {
                0
            }
        };
        let left = self.pair(x as u32);
        let right = if both { self.pair((x >> 16) as u32) } else { 0 };
        left + right + i64::from(delta)
    }

    #[inline(always)]
    fn section<const U: usize>(&self, mut b: &[u8]) -> i64 {
        let mut v = 0;
        while b.len() >= U * 4 + 4 {
            for j in 0..U {
                let p = j * 4;
                v += self.point(u64::from_le_bytes(b[p..p + 8].try_into().unwrap()), true);
            }
            b = &b[4 * U..];
        }
        while let Some(x) = b.first_chunk::<8>() {
            v += self.point(u64::from_le_bytes(*x), true);
            b = &b[4..];
        }
        v
    }

    #[inline(always)]
    fn edges(&self, b: &[u8], body: usize) -> i64 {
        // Always count the first block and the last one or two. Pad with FF
        // outside the text only. An FF byte cannot occur in valid UTF-8.
        let n = b.len();
        let (start, mut end) = if let Some(x) = b.first_chunk::<8>() {
            let last = u64::from_le_bytes(*b.last_chunk::<8>().unwrap());
            (*x, !(!last >> (8 * (11 + 4 * body - n))))
        } else {
            let mut tmp = [255; 8];
            tmp[..n].copy_from_slice(b);
            (tmp, !(!u64::from_le_bytes(tmp) >> 24))
        };
        let mut v = self.point((u64::from_le_bytes(start) << 8) | 255, n > 2);
        for i in 1 + body..n.div_ceil(4) {
            v += self.point(end, n > 4 * i + 2);
            end = (end >> 32) | 0xffff_ffff_0000_0000;
        }
        v
    }

    /// Count complete four-byte blocks at either end and at most cap
    /// payload bytes in the interior. Extrapolate before rounding.
    pub fn tokens<const U: usize>(&self, s: &str, cap: usize) -> u64 {
        const { assert!(matches!(U, 4 | 8 | 16)) }
        assert!(matches!(cap, 512 | 1024 | 2048 | 4096 | 8192 | 16384));
        let b = s.as_bytes();
        let n = b.len();
        if n == 0 {
            return 0;
        }
        let body = n.saturating_sub(7) / 4;
        let take = cap / 4;
        let family = self.base.family();
        if !b[0].is_ascii()
            && let Some(v) = runs::count(
                s,
                family.index() as usize,
                Mode::Fast,
                if body <= take { n } else { cap },
            )
        {
            return v;
        }
        let r = Run::candidate(b);
        let amount = if body <= take {
            if let Some(v) = r.filter(|v| v.matches(b)) {
                return v.for_family(family, n);
            }
            let interior = if body == 0 {
                0
            } else {
                self.section::<U>(&b[3..])
            };
            i128::from(self.edges(b, body) + interior)
        } else {
            let count = cap / 64;
            let window = |j: usize| {
                let p = 3 + j * 64 + offset(body - take, j, count) * 4;
                &b[p..p + 68]
            };
            if let Some(v) = r.filter(|v| {
                v.matches(&b[..5])
                    && v.matches(&b[n - 7..])
                    && (0..count).all(|j| v.matches(window(j)))
            }) {
                return v.for_family(family, n);
            }
            let mut sum = 0;
            for j in 0..count {
                sum += self.section::<U>(window(j));
            }
            i128::from(self.edges(b, body)) + i128::from(sum) * body as i128 / take as i128
        };
        ((amount + 32) >> 6).clamp(1, n as i128) as u64
    }
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    use std::{string::String, vec::Vec};

    fn reference<const F: usize, const T: usize>(m: &Block<'_, F, T>, b: &[u8], cap: usize) -> u64 {
        let n = b.len();
        if n == 0 {
            return 0;
        }
        let score = |i: usize| {
            let start = i * 4;
            let mut six = [255u8; 6];
            for (k, a) in six.iter_mut().enumerate() {
                if let Some(&value) = b.get((start + k).wrapping_sub(1)) {
                    *a = value;
                }
            }
            let mut v = 0i64;
            for j in [0, 2] {
                if start + j >= n {
                    continue;
                }
                let triple =
                    six[j] as usize + 256 * six[j + 1] as usize + 65536 * six[j + 2] as usize;
                v += i64::from(m.tri[triple]) - 64;
                if F > 0 {
                    let word = triple as u64 + (six[j + 3] as u64) * (1 << 24);
                    let idx = (word * 2654435769) as u32 >> 12;
                    v += i64::from(m.four[idx as usize] as i8) * 2;
                }
            }
            let x = six.iter().rev().fold(0u128, |v, &b| v * 256 + b as u128);
            let product = (x * 11400714819323198485) as u64;
            let entry = m.extra[(product >> 43) as usize];
            if T == 1 || entry[0] == (product >> 35) as u8 {
                v += i64::from(entry[T - 1] as i8)
            }
            v
        };
        let points = n.div_ceil(4);
        let interior = (1..points).take_while(|i| i * 4 + 7 <= n).count();
        let total = if interior <= cap / 4 {
            (0..points).map(score).sum::<i64>()
        } else {
            let ends = score(0) + (interior + 1..points).map(score).sum::<i64>();
            let mut middle = 0;
            for j in 0..cap / 64 {
                let phase = j * 65536 + usize::from(crate::v2::PHASES[j]);
                let begin = 1 + 16 * j + (interior - cap / 4) * phase / (cap / 64 * 65536);
                middle += (begin..begin + 16).map(score).sum::<i64>();
            }
            ends + middle * interior as i64 / (cap / 4) as i64
        };
        ((total + 32) >> 6).clamp(1, n as i64) as u64
    }

    fn check<const F: usize, const T: usize>() {
        let random = |i: usize| ((i as u32).wrapping_mul(0x851e_9147) >> 24) as u8;
        let a: Vec<_> = (0..TRI + F)
            .map(|i| {
                if i < TRI {
                    70 + random(i) % 50
                } else {
                    random(i) % 9
                }
            })
            .collect();
        let mut b: Vec<_> = (0..SLOTS * T).map(|i| random(i) % 37).collect();
        // Force both matching and mismatching fingerprints.
        let text = "qwerty文🍎 z\u{0}!?".repeat(1500);
        if T == 2 {
            for w in text.as_bytes().windows(6).take(24) {
                let key = w.iter().rev().fold(0u128, |v, &c| v * 256 + c as u128);
                let h = (key * 11400714819323198485) as u64;
                b[2 * (h >> 43) as usize] = (h >> 35) as u8;
                b[2 * (h >> 43) as usize + 1] = (-16i8) as u8;
            }
        }
        let model = Block::<F, T>::new(Estimator::default(), &a, &b);
        for n in (0..128)
            .chain(507..556)
            .chain(2031..2072)
            .chain([3101, 4157, 17241])
        {
            let mut s = String::from(&text[..text.floor_char_boundary(n)]);
            while s.len() < n {
                s.push('!')
            }
            for cap in [512, 2048, 16384] {
                let expected = reference(&model, s.as_bytes(), cap);
                assert_eq!(expected, model.tokens::<4>(&s, cap), "n={n}, cap={cap}");
                assert_eq!(expected, model.tokens::<8>(&s, cap), "n={n}, cap={cap}");
            }
        }
    }

    #[test]
    fn compare_to_individual_bytes() {
        check::<FOUR, 1>();
        check::<FOUR, 2>();
        check::<0, 2>();
    }
}
