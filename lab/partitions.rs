//! Integer partial sums let multiple workers share one sampled document.
//! This module is a child of boundary only in the private threaded test.
use super::{Boundary, Mode, Run, offset, round, rounded_wide, runs};

impl<const N: usize> Boundary<'_, N, 1, { 1 << 24 }, 1> {
    /// Split the same work as tokens::<2,true,64>. Keep edge decisions and
    /// final rounding local. The caller supplies the execution policy.
    pub fn partitioned(
        &self,
        text: &str,
        lanes: usize,
        reduce: impl FnOnce(&(dyn Fn(usize) -> i64 + Sync)) -> i64,
    ) -> u64 {
        assert!((2..=16).contains(&lanes));
        let b = text.as_bytes();
        let n = b.len();
        let cap = Mode::Balanced.payload(n).max(4096);
        // Leave the existing special-case policies intact.
        if n < 5 || Run::candidate(b).is_some() {
            return self.tokens::<2, true, 64>(text, cap);
        }
        if !b[0].is_ascii()
            && let Some(c) = runs::count(
                text,
                self.base.family().index() as usize,
                Mode::Fast,
                n.min(cap),
            )
        {
            return c;
        }
        let last = (n - 1) & !1;
        let left = [255, b[0], b[1], b[2]];
        let right = [b[last - 1], b[last], *b.get(last + 1).unwrap_or(&255), 255];
        let ends = self.point::<true>(u32::from_le_bytes(left))
            + self.point::<true>(u32::from_le_bytes(right));
        let available = (n - 3) / 2;
        let taken = cap / 2;
        if available <= taken {
            let sum = reduce(&|id| {
                let first = available * id / lanes;
                let end = available * (id + 1) / lanes;
                // Each lane reads its own two context bytes. A boundary can
                // split a UTF-8 code point without creating an invalid &str.
                self.window::<2, true>(&b[2 * first + 1..2 * end + 3])
            });
            return round(ends + sum, n);
        }
        let count = cap / 64;
        let sum = reduce(&|id| {
            let mut subtotal = 0;
            for j in count * id / lanes..count * (id + 1) / lanes {
                let begin = 1 + j * 64 + 2 * offset(available - taken, j, count);
                subtotal += self.window::<2, true>(&b[begin..begin + 66]);
            }
            subtotal
        });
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
    use std::{borrow::ToOwned, vec};

    #[test]
    fn exact_document_seams() {
        let mut bytes = vec![87u8; 1 << 24];
        for (i, z) in bytes.iter_mut().enumerate().step_by(9) {
            *z += (i % 17) as u8;
        }
        bytes.extend((0..65536).map(|i| (i % 7 - 3) as u8));
        let c =
            Boundary::<65536, 1, { 1 << 24 }, 1>::new(super::super::Estimator::default(), &bytes);
        let source = "中文_1Aá🦊¿ (a+b)*7 = $2.00\n".repeat(5000);
        for n in (0..130)
            .chain(4092..4107)
            .chain([8192, 32767, 32768, 32769, 131071, 131072, 131073])
        {
            let mut text = source[..source.floor_char_boundary(n)].to_owned();
            while text.len() < n {
                text.push('!');
            }
            let serial = c.tokens::<2, true, 64>(&text, Mode::Balanced.payload(n).max(4096));
            for lanes in [2, 3, 4, 7, 8, 16] {
                assert_eq!(
                    c.partitioned(&text, lanes, |op| (0..lanes).rev().map(op).sum()),
                    serial
                );
            }
        }
    }
}
