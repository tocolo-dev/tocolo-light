//! Use a bounded number of greedy dictionary windows on long strings.
//! Count fractional overlap with the left and right boundary pieces.
use super::{Mode, Pieces, Run, runs};
use crate::v2::offset;

const ONE: usize = 1 << 10;
const WIDTH: usize = 64;
const LOOK_BEHIND: usize = 12;

impl Pieces<'_> {
    #[inline(always)]
    fn width_at(&self, b: &[u8], p: usize) -> usize {
        if p + 1 < b.len() {
            self.longest::<false>(&b[p..])
        } else {
            1
        }
    }

    // Counting the last partial token as a whole would systematically
    // overestimate many short windows. Retain the total at 1/1024 precision.
    fn inside(&self, b: &[u8], start: usize) -> usize {
        let mut p = start.saturating_sub(LOOK_BEHIND);
        let end = start + WIDTH;
        let mut amount = 0;
        while p < start {
            let w = self.width_at(b, p);
            p += w;
            if p > start {
                amount = ((p - start) * ONE + w / 2) / w;
            }
        }
        // No piece in the calibration dictionary is longer than WIDTH.
        debug_assert!(p < end);
        while p < end {
            let w = self.width_at(b, p);
            p += w;
            amount += ONE;
            if p > end {
                amount -= ((p - end) * ONE + w / 2) / w;
            }
        }
        amount
    }

    /// Stratified 64-byte windows plus lookaround. Sample boundaries
    /// may split a UTF-8 code point. Never convert that subslice to str.
    pub fn sample<const BYTES: usize>(&self, text: &str) -> u64 {
        const {
            assert!(BYTES.is_power_of_two() && BYTES >= 128 && BYTES <= 16384);
        }
        let b = text.as_bytes();
        let n = b.len();
        if n <= BYTES {
            return self.tokens::<false>(text);
        }
        let family = self.base.family();
        let slots = BYTES / WIDTH;
        let left = |i| WIDTH * i + offset(n - BYTES, i, slots);
        if !b[0].is_ascii()
            && let Some(count) = runs::count(text, family.index() as usize, Mode::Fast, BYTES)
        {
            return count;
        }
        if let Some(run) = Run::candidate(b)
            && run.matches(&b[..8])
            && run.matches(&b[n - 8..])
            && (0..slots).all(|j| {
                let start = left(j);
                run.matches(&b[start.saturating_sub(LOOK_BEHIND)..start + WIDTH])
            })
        {
            return run.for_family(family, n);
        }
        let total = (0..slots).map(|j| self.inside(b, left(j))).sum::<usize>();
        let units = (BYTES * ONE) as u128;
        ((total as u128 * n as u128 + units / 2) / units).clamp(1, n as u128) as u64
    }
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    use std::{vec, vec::Vec};

    #[test]
    fn fractional_edges() {
        let mut raw = vec![0u32; 65536 + 512];
        let root = usize::from(u16::from_le_bytes(*b"ab"));
        raw[root] = 1 << 9;
        raw[65536 + 1 + b'c' as usize] = 256 | u32::from(b'c');
        let bytes: Vec<_> = raw.into_iter().flat_map(u32::to_le_bytes).collect();
        let pieces = Pieces::new(super::super::super::Estimator::default(), &bytes);
        let text = "abc".repeat(500);
        for start in 0..=text.len() - WIDTH {
            let got = pieces.inside(text.as_bytes(), start);
            assert!(got.abs_diff((WIDTH * ONE) / 3) <= 1);
        }
        assert_eq!(pieces.sample::<128>(&text), 500);
        assert_eq!(pieces.sample::<512>(&text), 500);
        assert_eq!(pieces.sample::<2048>(&text), 500);
        assert_eq!(pieces.sample::<256>(""), 0);
        assert_eq!(pieces.sample::<512>("abc"), 1);
        let text = "⚡文🙂?".repeat(81);
        assert_eq!(pieces.sample::<128>(&text), text.len() as u64);
    }
}
