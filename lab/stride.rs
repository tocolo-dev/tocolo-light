//! One table lookup per three successive bytes, only in the private lab crate.
use super::{Estimator, Mode, Run, offset, runs};

const TABLE_SIZE: usize = 1 << 24;
const BIAS: i64 = 64;
const FIRST: i64 = 40;
const BLOCKS: usize = 8;

/// Borrow one offline table of 8-bit rates, in units of 1/64 token.
pub struct Triples<'a> {
    base: Estimator,
    table: &'a [u8; TABLE_SIZE],
}

impl<'a> Triples<'a> {
    /// The table must be calibrated for this family.
    pub fn new(base: Estimator, data: &'a [u8]) -> Self {
        Self {
            base,
            table: data.try_into().unwrap(),
        }
    }

    #[inline(always)]
    fn lookup(&self, bytes: [u8; 4]) -> i64 {
        // The low byte only lets us express the other three as one load.
        i64::from(self.table[(u32::from_le_bytes(bytes) >> 8) as usize])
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
            assert!(matches!(S, 64 | 128));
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

    fn plain(table: &[u8], text: &str, windows: usize) -> u64 {
        if text.is_empty() {
            return 0;
        }
        let costs: Vec<i64> = text
            .as_bytes()
            .chunks(3)
            .map(|part| {
                let mut t = [255u8; 3];
                t[..part.len()].copy_from_slice(part);
                let key = t[0] as usize + 256 * t[1] as usize + 65536 * t[2] as usize;
                i64::from(table[key]) - 64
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
        let base = "¿Hasta cuándo? 今日は！🐍 fn main() {} ".repeat(1024);
        for n in (0..130)
            .chain(1532..1550)
            .chain(3068..3087)
            .chain([4097, 16384, 32767])
        {
            let mut text = String::from(&base[..base.floor_char_boundary(n)]);
            while text.len() < n {
                text.push('!');
            }
            assert_eq!(counter.tokens::<64>(&text), plain(&table, &text, 64));
            assert_eq!(counter.tokens::<128>(&text), plain(&table, &text, 128));
        }
        let fast = Estimator::default().with_mode(Mode::Fast);
        for text in ["123".repeat(10000), " ".repeat(5000), "🦀".repeat(12345)] {
            assert_eq!(counter.tokens::<128>(&text), fast.tokens(&text));
        }
    }
}
