//! Disjoint three-byte blocks, with optional preceding-byte context.
//! All layouts live in the private lab crate.
use super::{Estimator, Mode, Run, offset, runs};

const TABLE_SIZE: usize = 1 << 24;
const SPLIT: usize = 2 << 16;
const BIAS: i64 = 64;
const FIRST: i64 = 40;
const BLOCKS: usize = 8;

/// Borrow one offline table of 8-bit rates, in units of 1/64 token.
pub struct Triples<'a, const N: usize = 0, const B: usize = TABLE_SIZE> {
    base: Estimator,
    table: &'a [u8; B],
    context: &'a [u8; N],
}

impl<'a> Triples<'a> {
    /// The table must be calibrated for this family.
    pub fn new(base: Estimator, data: &'a [u8]) -> Self {
        Self::from_bytes(base, data)
    }
}

impl<'a, const N: usize, const B: usize> Triples<'a, N, B> {
    /// N selects no correction, the preceding pair, or a four-byte hash.
    pub fn from_bytes(base: Estimator, data: &'a [u8]) -> Self {
        const {
            assert!(B == TABLE_SIZE || B == SPLIT);
            assert!(matches!(N, 0 | 65536 | 262144));
        }
        let (table, context) = data.split_at(B);
        Self {
            base,
            table: table.try_into().unwrap(),
            context: context.try_into().unwrap(),
        }
    }

    #[inline(always)]
    fn lookup(&self, bytes: [u8; 4]) -> i64 {
        let word = u32::from_le_bytes(bytes);
        let key = (word >> 8) as usize;
        let value = if B == SPLIT {
            i64::from(self.table[key & 65535]) + i64::from(self.table[65536 + (key >> 8)]) - BIAS
        } else {
            i64::from(self.table[key])
        };
        if N == 0 {
            return value;
        }
        let index = if N == 65536 {
            word & 65535
        } else {
            word.wrapping_mul(0x9e37_79b9) >> 14
        };
        value + 2 * i64::from(self.context[index as usize] as i8)
    }

    #[inline(always)]
    fn window(&self, bytes: &[u8], blocks: usize) -> i64 {
        let mut offset = 0;
        let mut sum = 0;
        while offset + 3 * BLOCKS < bytes.len() {
            for j in 0..BLOCKS {
                let i = offset + 3 * j;
                sum += self.lookup(bytes[i..i + 4].try_into().unwrap());
            }
            offset += 3 * BLOCKS;
        }
        while offset + 4 <= bytes.len() {
            sum += self.lookup(bytes[offset..offset + 4].try_into().unwrap());
            offset += 3;
        }
        sum - BIAS * blocks as i64
    }

    /// Use up to S windows of eight triples plus both document ends.
    pub fn tokens<const S: usize>(&self, text: &str) -> u64 {
        const {
            assert!(matches!(S, 8 | 16 | 32 | 64 | 128));
        }
        let b = text.as_bytes();
        let n = b.len();
        if n == 0 {
            return 0;
        }
        let family = self.base.family();
        // Keep the established 2 KiB run detector for repeated non-ASCII scalars.
        if !b[0].is_ascii()
            && let Some(z) = runs::count(text, family.index() as usize, Mode::Fast, n.min(2048))
        {
            return z;
        }
        let mut run = Run::candidate(b);
        let full = n.div_ceil(3);
        let interior = full.saturating_sub(2);
        let budget = S * BLOCKS;
        if interior <= budget
            && let Some(r) = run.filter(|r| r.matches(b))
        {
            return r.for_family(family, n);
        }

        let mut total = self.lookup([
            255,
            b[0],
            *b.get(1).unwrap_or(&255),
            *b.get(2).unwrap_or(&255),
        ]) - BIAS
            + FIRST;
        if full > 1 {
            let last = 3 * (full - 1);
            total += self.lookup([
                b[last - 1],
                b[last],
                *b.get(last + 1).unwrap_or(&255),
                *b.get(last + 2).unwrap_or(&255),
            ]) - BIAS;
            if interior <= budget {
                total += self.window(&b[2..last], interior);
            } else {
                let mut sum = 0;
                run = run.filter(|r| r.matches(&b[..3]) && r.matches(&b[last - 1..]));
                for j in 0..S {
                    let begin = 2 + 3 * (BLOCKS * j + offset(interior - budget, j, S));
                    let chunk = &b[begin..begin + BLOCKS * 3 + 1];
                    sum += self.window(chunk, BLOCKS);
                    run = run.filter(|r| r.matches(chunk));
                }
                if let Some(r) = run {
                    return r.for_family(family, n);
                }
                if n > u32::MAX as usize {
                    let scaled =
                        i128::from(total) + i128::from(sum) * interior as i128 / budget as i128;
                    return ((scaled + 32) >> 6).clamp(1, n as i128) as u64;
                }
                total += sum * interior as i64 / budget as i64;
            }
        }
        ((total + 32) >> 6).clamp(1, n as i64) as u64
    }
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    use std::{string::String, vec, vec::Vec};

    fn plain<const N: usize, const B: usize>(
        model: &Triples<N, B>,
        text: &str,
        windows: usize,
    ) -> u64 {
        if text.is_empty() {
            return 0;
        }
        let costs: Vec<i64> = text
            .as_bytes()
            .chunks(3)
            .enumerate()
            .map(|(index, part)| {
                let mut t = [255u8; 3];
                t[..part.len()].copy_from_slice(part);
                let key = t[0] as usize + 256 * t[1] as usize + 65536 * t[2] as usize;
                let base = if B == SPLIT {
                    i64::from(model.table[key % 65536]) + i64::from(model.table[65536 + key / 256])
                        - 128
                } else {
                    i64::from(model.table[key]) - 64
                };
                if N == 0 {
                    return base;
                }
                let prev = if index == 0 {
                    255
                } else {
                    text.as_bytes()[index * 3 - 1] as usize
                };
                let idx = if N == 65536 {
                    prev + 256 * t[0] as usize
                } else {
                    let hash = ((key * 256 + prev) as u64 * 2654435769) as u32;
                    ((u64::from(hash) * N as u64) >> 32) as usize
                };
                base + 2 * i64::from(model.context[idx] as i8)
            })
            .collect();
        let n = costs.len();
        let sum = if n <= windows * 8 + 2 {
            costs.iter().sum::<i64>()
        } else {
            let mut local = 0;
            for j in 0..windows {
                let phase = (j << 16) + super::super::PHASES[j] as usize;
                let gaps = n - 2 - windows * 8;
                let skipped = (phase as u128 * gaps as u128 / ((windows as u128) << 16)) as usize;
                let first = 1 + j * 8 + skipped;
                local += costs[first..first + 8].iter().sum::<i64>();
            }
            costs[0] + costs[n - 1] + local * (n - 2) as i64 / (windows * 8) as i64
        };
        ((sum + 40 + 32) / 64).clamp(1, text.len() as i64) as u64
    }

    #[test]
    fn independent_groups_of_three() {
        let mut table = vec![91u8; TABLE_SIZE];
        for (i, x) in table.iter_mut().enumerate().step_by(11) {
            *x = (i % 83 + 47) as u8;
        }
        let counter = Triples::new(Estimator::default(), &table);
        let mut expanded = table.clone();
        expanded.extend((0..262144).map(|i| (i % 15 - 7) as u8));
        let bridge =
            Triples::<65536>::from_bytes(Estimator::default(), &expanded[..TABLE_SIZE + 65536]);
        let quad = Triples::<262144>::from_bytes(Estimator::default(), &expanded);
        let split = Triples::<262144, SPLIT>::from_bytes(
            Estimator::default(),
            &expanded[TABLE_SIZE - SPLIT..],
        );
        // Start in ASCII so even a two-byte prefix exercises the table.
        let base = "a¿Hasta cuándo? 今日は！🐍 fn main() {} ".repeat(1024);
        for n in (0..130)
            .chain(189..204)
            .chain(381..396)
            .chain(765..780)
            .chain(1532..1550)
            .chain(3068..3087)
            .chain([4097, 16384, 32767])
        {
            let mut text = String::from(&base[..base.floor_char_boundary(n)]);
            while text.len() < n {
                text.push('!');
            }
            assert_eq!(counter.tokens::<8>(&text), plain(&counter, &text, 8));
            assert_eq!(counter.tokens::<16>(&text), plain(&counter, &text, 16));
            assert_eq!(counter.tokens::<32>(&text), plain(&counter, &text, 32));
            assert_eq!(counter.tokens::<64>(&text), plain(&counter, &text, 64));
            assert_eq!(counter.tokens::<128>(&text), plain(&counter, &text, 128));
            assert_eq!(bridge.tokens::<128>(&text), plain(&bridge, &text, 128));
            assert_eq!(quad.tokens::<128>(&text), plain(&quad, &text, 128));
            assert_eq!(split.tokens::<128>(&text), plain(&split, &text, 128));
        }
        let fast = Estimator::default().with_mode(Mode::Fast);
        for text in [
            String::from("¿"),
            "123".repeat(10000),
            " ".repeat(5000),
            "🦀".repeat(12345),
        ] {
            assert_eq!(counter.tokens::<128>(&text), fast.tokens(&text));
            assert_eq!(split.tokens::<128>(&text), fast.tokens(&text));
        }
    }
}
