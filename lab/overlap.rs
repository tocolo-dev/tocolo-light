//! Reduce sensitivity to odd/even byte alignment on short inputs.
use super::{Boundary, Mode, Run, runs};

impl<const N: usize> Boundary<'_, N, 1, { 1 << 24 }, 1> {
    /// Each position predicts starts on that byte and the next. Summing
    /// both alignments sees every start twice except the initial one, whose
    /// missing vote is exactly one. Average before the only rounding step.
    pub fn overlap<const LIMIT: usize>(&self, text: &str) -> u64 {
        const {
            assert!(LIMIT <= 16384);
        }
        let b = text.as_bytes();
        let n = b.len();
        if n < 3 || n > LIMIT || Run::candidate(b).is_some() {
            return self.tokens::<2, true, 64>(text, Mode::Balanced.payload(n).max(4096));
        }
        if !b[0].is_ascii()
            && let Some(c) = runs::count(text, self.base.family().index() as usize, Mode::Fast, n)
        {
            return c;
        }
        let front = self.point::<true>(u32::from_le_bytes([255, b[0], b[1], b[2]]));
        let last = self.point::<true>(u32::from_le_bytes([b[n - 2], b[n - 1], 255, 255]));
        let penultimate =
            self.point::<true>(u32::from_le_bytes([b[n - 3], b[n - 2], b[n - 1], 255]));
        let total = front + self.window::<1, true>(b) + penultimate + last + 4096;
        ((total + 4096) >> 13).clamp(1, n as i64) as u64
    }
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    use std::{borrow::ToOwned, vec};

    #[test]
    fn both_phases_are_added_before_rounding() {
        let mut bytes = vec![98u8; 1 << 24];
        for (i, v) in bytes.iter_mut().enumerate().step_by(17) {
            *v = 70 + (i % 25) as u8;
        }
        bytes.extend((0..65536).map(|i| (i % 9 - 4) as u8));
        let c =
            Boundary::<65536, 1, { 1 << 24 }, 1>::new(super::super::Estimator::default(), &bytes);
        let sample = "a≠b. Ülkeler? 字 and 🪁\n".repeat(300);
        for n in (0..71).chain([
            127, 128, 129, 255, 256, 257, 511, 512, 513, 4094, 4095, 4096, 4097, 4500,
        ]) {
            let mut s = sample[..sample.floor_char_boundary(n)].to_owned();
            while s.len() < n {
                s.push('!');
            }
            let reference = if (3..=4096).contains(&n) {
                let mut cost = 4096;
                let b = s.as_bytes();
                for phase in [1, 0] {
                    for i in (phase..n).step_by(2) {
                        let mut word = [255; 4];
                        for (j, v) in word.iter_mut().enumerate() {
                            if let Some(x) = b.get((i + j).wrapping_sub(1)) {
                                *v = *x;
                            }
                        }
                        cost += c.point::<true>(u32::from_le_bytes(word));
                    }
                }
                ((cost + 4096) / 8192).clamp(1, n as i64) as u64
            } else {
                c.tokens::<2, true, 64>(&s, 4096)
            };
            assert_eq!(c.overlap::<4096>(&s), reference);
        }
    }
}
