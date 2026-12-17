//! Can we learn enough from three of every four, six or eight bytes?
//! This private experiment uses the three-byte scorer without retraining.
use super::{BIAS, FIRST, Mode, Run, Triples, offset, runs};

// Vary the selected lanes in a group. A fixed step can lock onto just
// one phase of repetitive data, including the same part of every scalar.
const fn lane(step: usize, j: usize) -> usize {
    match step {
        4 => [0, 1, 1, 0, 1, 0, 0, 1][j],
        6 => [0, 3, 2, 1, 3, 0, 1, 2][j],
        8 => [0, 4, 2, 5, 1, 3, 5, 0][j],
        _ => panic!("unsupported spacing"),
    }
}

impl Triples<'_> {
    #[inline(always)]
    fn strip<const STEP: usize>(&self, b: &[u8]) -> i64 {
        let mut sum = 0;
        for j in 0..8 {
            let start = j * STEP + lane(STEP, j);
            // Each score indexes three consecutive bytes. Read an overlapping
            // fourth byte so the compiler can use one unaligned word load.
            let key = if start + 3 < STEP * 8 {
                u32::from_le_bytes(b[start..start + 4].try_into().unwrap()) & 0xffffff
            } else {
                u32::from_le_bytes(b[start - 1..start + 3].try_into().unwrap()) >> 8
            };
            sum += i64::from(self.table[key as usize]);
        }
        sum - BIAS * 8
    }

    /// Sample at most S groups of eight triples on the thinned path.
    pub fn thin<const STEP: usize, const S: usize>(&self, text: &str) -> u64 {
        const {
            assert!(matches!(STEP, 4 | 6 | 8));
            assert!(matches!(S, 8 | 16 | 32 | 64));
        }
        let b = text.as_bytes();
        let n = b.len();
        // Keep the ordinary edge and run logic for these cases. Above this
        // length the first-token adjustment is small relative to the total.
        if n < 96 || Run::candidate(b).is_some() {
            return self.tokens::<S>(text);
        }
        if !b[0].is_ascii()
            && let Some(count) = runs::count(
                text,
                self.base.family().index() as usize,
                Mode::Fast,
                n.min(2048),
            )
        {
            return count;
        }
        let width = STEP * 8;
        let mut sum = 0;
        let samples;
        if n <= S * width {
            samples = n / STEP;
            let mut pos = 0;
            while pos + width <= n {
                sum += self.strip::<STEP>(&b[pos..pos + width]);
                pos += width;
            }
            while pos + STEP <= n {
                let key = u32::from_le_bytes(b[pos..pos + 4].try_into().unwrap()) & 0xffffff;
                sum += i64::from(self.table[key as usize]) - BIAS;
                pos += STEP;
            }
        } else {
            samples = S * 8;
            for j in 0..S {
                let pos = width * j + offset(n - S * width, j, S);
                sum += self.strip::<STEP>(&b[pos..pos + width]);
            }
        }
        if n > u32::MAX as usize {
            let total = i128::from(FIRST) + i128::from(sum) * n as i128 / (3 * samples) as i128;
            return ((total + 32) >> 6).clamp(1, n as i128) as u64;
        }
        let total = FIRST + sum * n as i64 / (3 * samples) as i64;
        ((total + 32) >> 6).clamp(1, n as i64) as u64
    }
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    use crate::v2::{Estimator, PHASES};
    use std::{string::String, vec};

    fn slow<const STEP: usize, const S: usize>(c: &Triples<'_>, text: &str) -> u64 {
        let b = text.as_bytes();
        let n = b.len();
        if n < 96 || Run::candidate(b).is_some() {
            return c.tokens::<S>(text);
        }
        let slots = (n / STEP).min(S * 8);
        let mut z = 0i64;
        for i in 0..slots {
            let j = i / 8;
            let start = if n > STEP * S * 8 {
                let numerator = (n - STEP * S * 8) * (j * 65536 + usize::from(PHASES[j]));
                numerator / (S * 65536)
            } else {
                0
            };
            let r = if j < slots / 8 { lane(STEP, i % 8) } else { 0 };
            let pos = start + STEP * i + r;
            let key = usize::from(b[pos])
                + usize::from(b[pos + 1]) * 256
                + usize::from(b[pos + 2]) * 65536;
            z += i64::from(c.table[key]) - 64;
        }
        ((40 + z * n as i64 / (3 * slots) as i64 + 32) / 64).clamp(1, n as i64) as u64
    }

    #[test]
    fn disjoint_triples_match_scalar_positions() {
        let mut table = vec![96u8; 1 << 24];
        for (i, v) in table.iter_mut().enumerate().step_by(5) {
            *v = (i % 217) as u8;
        }
        let c = Triples::new(Estimator::default(), &table);
        let raw = "X92meθu! ɳ 日本語 crab🦀\t/ {}.a85-".repeat(1500);
        for n in (0..1100)
            .chain(2038..2056)
            .chain([4095, 8193, 16381, 32786])
        {
            let mut text = String::from(&raw[..raw.floor_char_boundary(n)]);
            while text.len() < n {
                text.push('!');
            }
            assert_eq!(c.thin::<4, 8>(&text), slow::<4, 8>(&c, &text));
            assert_eq!(c.thin::<6, 16>(&text), slow::<6, 16>(&c, &text));
            assert_eq!(c.thin::<8, 32>(&text), slow::<8, 32>(&c, &text));
        }
        for s in ["🐧", " ", "4", "ü"] {
            let s = s.repeat(3072);
            assert_eq!(c.thin::<4, 8>(&s), c.tokens::<8>(&s));
        }
    }
}
