//! Score non-overlapping four-byte words using compressed edge bytes.
use super::{Estimator, Mode, Run, offset, runs};

/// A 20- or 24-bit direct index with an optional context correction.
pub struct Four<'a, const EDGE: usize, const LOW: bool, const N: usize, const M: usize> {
    base: Estimator,
    table: &'a [u8; N],
    patch: &'a [u8; M],
}

impl<'a, const EDGE: usize, const LOW: bool, const N: usize, const M: usize>
    Four<'a, EDGE, LOW, N, M>
{
    /// Borrow one family's rates and optional correction.
    pub fn new(base: Estimator, data: &'a [u8]) -> Self {
        const {
            assert!(matches!(EDGE, 2 | 4));
            assert!(N == 1 << (16 + EDGE * 2));
            assert!(M == 0 || M == 1 << 20);
        }
        let (table, patch) = data.split_at(N);
        Self {
            base,
            table: table.try_into().unwrap(),
            patch: patch.try_into().unwrap(),
        }
    }

    #[inline(always)]
    fn score(&self, bytes: [u8; 4]) -> i64 {
        let word = u32::from_le_bytes(bytes);
        let key = if LOW {
            (word >> (8 - EDGE)) as usize & (N - 1)
        } else {
            let left = (word >> (8 - EDGE)) & ((1 << (16 + EDGE)) - 1);
            let right = word >> (32 - EDGE);
            (left | (right << (16 + EDGE))) as usize
        };
        let v = i64::from(self.table[key]);
        if M == 0 {
            v
        } else {
            let j = (word.wrapping_mul(0x9e37_79b9) >> 12) as usize;
            v + 2 * i64::from(self.patch[j] as i8)
        }
    }

    #[inline(always)]
    fn section(&self, bytes: &[u8]) -> i64 {
        let (blocks, rest) = bytes.as_chunks::<32>();
        let mut sum = 0;
        for block in blocks {
            for j in 0..8 {
                sum += self.score(block[j * 4..j * 4 + 4].try_into().unwrap());
            }
        }
        for &word in rest.as_chunks::<4>().0 {
            sum += self.score(word);
        }
        sum - 32 * (bytes.len() / 4) as i64
    }

    /// Sample up to S windows of 32 bytes and retain both real document ends.
    pub fn tokens<const S: usize>(&self, text: &str) -> u64 {
        const {
            assert!(matches!(S, 8 | 16 | 32 | 64 | 128 | 256));
        }
        let b = text.as_bytes();
        let n = b.len();
        if n == 0 {
            return 0;
        }
        let family = self.base.family();
        if !b[0].is_ascii()
            && let Some(z) = runs::count(text, family.index() as usize, Mode::Fast, n.min(2048))
        {
            return z;
        }
        let mut run = Run::candidate(b);
        let tail = (n - 1) & !3;
        let mut end = [255; 4];
        end[..n - tail].copy_from_slice(&b[tail..]);
        let mut total = 40 + self.score(end) - 32;
        if tail <= 4 + S * 32 {
            if let Some(r) = run.filter(|r| r.matches(b)) {
                return r.for_family(family, n);
            }
            total += self.section(&b[..tail]);
        } else {
            total += self.score(b[..4].try_into().unwrap()) - 32;
            run = run.filter(|r| r.matches(&b[..4]) && r.matches(&b[tail..]));
            let available = tail / 4 - 1;
            let budget = 8 * S;
            let mut sum = 0;
            for j in 0..S {
                let begin = 4 + j * 32 + 4 * offset(available - budget, j, S);
                let chunk = &b[begin..begin + 32];
                sum += self.section(chunk);
                run = run.filter(|r| r.matches(chunk));
            }
            if let Some(r) = run {
                return r.for_family(family, n);
            }
            if n > u32::MAX as usize {
                let wide = i128::from(total) + i128::from(sum) * available as i128 / budget as i128;
                return ((wide + 32) >> 6).clamp(1, n as i128) as u64;
            }
            total += sum * available as i64 / budget as i64;
        }
        ((total + 32) >> 6).clamp(1, n as i64) as u64
    }
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    use std::{string::String, vec, vec::Vec};

    fn slow<const E: usize, const LOW: bool, const N: usize, const M: usize, const S: usize>(
        model: &Four<E, LOW, N, M>,
        text: &str,
    ) -> u64 {
        if text.is_empty() {
            return 0;
        }
        let costs: Vec<i64> = text
            .as_bytes()
            .chunks(4)
            .map(|chunk| {
                let mut b = [255; 4];
                b[..chunk.len()].copy_from_slice(chunk);
                let a = usize::from(b[0]) >> (8 - E);
                let d = if LOW {
                    usize::from(b[3]) % (1 << E)
                } else {
                    usize::from(b[3]) >> (8 - E)
                };
                let key =
                    a + (usize::from(b[1]) << E) + (usize::from(b[2]) << (8 + E)) + (d << (16 + E));
                let mut v = i64::from(model.table[key]) - 32;
                if M > 0 {
                    let hash = u64::from(u32::from_le_bytes(b)) * 2654435769;
                    v += 2 * i64::from(model.patch[(hash as u32 >> 12) as usize] as i8);
                }
                v
            })
            .collect();
        let k = costs.len();
        let z = if k <= S * 8 + 2 {
            costs.iter().sum::<i64>()
        } else {
            let mut sum = 0;
            for j in 0..S {
                let f = j * 65536 + super::super::PHASES[j] as usize;
                let p = 1 + 8 * j + f * (k - 8 * S - 2) / (65536 * S);
                sum += costs[p..p + 8].iter().sum::<i64>();
            }
            costs[0] + costs[k - 1] + sum * (k - 2) as i64 / (S * 8) as i64
        };
        ((40 + z + 32) / 64).clamp(1, text.len() as i64) as u64
    }

    #[test]
    fn edges_and_window_scaling() {
        let mut bytes = vec![89u8; 1 << 24];
        for (i, v) in bytes.iter_mut().enumerate().step_by(3) {
            *v = (i % 255) as u8;
        }
        let base = Estimator::default();
        let high = Four::<4, false, { 1 << 24 }, 0>::new(base, &bytes);
        let middle = Four::<4, true, { 1 << 24 }, 0>::new(base, &bytes);
        let mini = Four::<2, false, { 1 << 20 }, 0>::new(base, &bytes[..1 << 20]);
        let patched = Four::<2, false, { 1 << 20 }, { 1 << 20 }>::new(base, &bytes[..2 << 20]);
        let raw = "h; <> 😀 中文 Вопрос؟ ,123.X\n".repeat(1700);
        for n in (0..113)
            .chain(253..270)
            .chain(508..532)
            .chain(1014..1039)
            .chain([2055, 2056, 2057, 4095, 8193, 16382, 32673])
        {
            let mut s = String::from(&raw[..raw.floor_char_boundary(n)]);
            while s.len() < n {
                s.push('!');
            }
            assert_eq!(high.tokens::<8>(&s), slow::<_, false, _, _, 8>(&high, &s));
            assert_eq!(
                middle.tokens::<16>(&s),
                slow::<_, true, _, _, 16>(&middle, &s)
            );
            assert_eq!(mini.tokens::<32>(&s), slow::<_, false, _, _, 32>(&mini, &s));
            assert_eq!(
                patched.tokens::<64>(&s),
                slow::<_, false, _, _, 64>(&patched, &s)
            );
        }
        for unit in ["5", " ", "ää", "🥑"] {
            let t = unit.repeat(4000);
            assert_eq!(high.tokens::<16>(&t), base.with_mode(Mode::Fast).tokens(&t));
        }
    }
}
