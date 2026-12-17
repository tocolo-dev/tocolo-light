//! Four disjoint bytes, with the two central bytes preserved exactly.
//! One extra lookup conditions on a real neighbor at both ends.
use super::{Estimator, Mode, numbers, offset, runs};

const SIZE: usize = 1 << 20;
const LONG: usize = 1 << 21;
const WIDTH: usize = 32;
const MASK: u64 = (1 << 48) - 1;

/// Score four central bytes with an optional extra four-byte correction.
pub struct Quad<'a, const PATCH: bool> {
    base: Estimator,
    table: &'a [u8; SIZE],
    patch: &'a [u8; SIZE],
    tags: &'a [[u8; 2]; LONG],
}

impl<'a, const PATCH: bool> Quad<'a, PATCH> {
    /// Borrow the parameters for the selected family and table layout.
    pub fn new(base: Estimator, data: &'a [u8]) -> Self {
        let (table, tail) = data.split_at(SIZE);
        let (patch, slots) = if PATCH {
            tail.split_at(SIZE)
        } else {
            (table, tail)
        };
        assert_eq!(slots.len(), LONG * 2);
        Self {
            base,
            table: table.try_into().unwrap(),
            patch: patch.try_into().unwrap(),
            tags: slots.as_chunks::<2>().0.try_into().unwrap(),
        }
    }

    #[inline(always)]
    fn point(&self, context: u64) -> i64 {
        let word = (context >> 8) as u32;
        let addr = ((word >> 6) & 0x3ffff) | ((word >> 30) << 18);
        let base = i64::from(self.table[addr as usize]) - 32;
        let patch = if PATCH {
            let key = word.wrapping_mul(0x9e37_79b9) >> 12;
            2 * i64::from(self.patch[key as usize] as i8)
        } else {
            0
        };
        let h = (context & MASK).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        let entry = u16::from_le_bytes(self.tags[(h >> 43) as usize]);
        let hit = (entry as u8) == ((h >> 35) as u8);
        let delta = (entry as i16 >> 8) * i16::from(hit);
        base + patch + i64::from(delta)
    }

    #[inline(always)]
    fn window(&self, mut b: &[u8]) -> i64 {
        let mut sum = 0;
        while let Some(head) = b.first_chunk::<36>() {
            for j in 0..8 {
                let p = 4 * j;
                sum += self.point(u64::from_le_bytes(head[p..p + 8].try_into().unwrap()));
            }
            b = &b[32..];
        }
        while let Some(head) = b.first_chunk::<8>() {
            sum += self.point(u64::from_le_bytes(*head));
            b = &b[4..];
        }
        sum
    }

    /// Count a four-byte block and up to two trailing blocks explicitly.
    /// The payload only extrapolates blocks that can use an eight-byte load.
    pub fn tokens<const CAP: usize>(&self, text: &str) -> u64 {
        const {
            assert!(matches!(CAP, 1024 | 2048 | 4096 | 8192));
        }
        let b = text.as_bytes();
        let n = b.len();
        if n == 0 {
            return 0;
        }
        let family = self.base.family();
        let interior = n.saturating_sub(7) / 4;
        let blocks = CAP / 4;
        if !b[0].is_ascii()
            && let Some(count) = runs::count(
                text,
                family.index() as usize,
                Mode::Fast,
                if interior <= blocks { n } else { CAP },
            )
        {
            return count;
        }
        let mut run = numbers::candidate(b, family);
        if interior <= blocks
            && let Some(r) = run.filter(|r| r.matches(b))
        {
            return r.for_family(family, n);
        }
        // FF can never occur in a UTF-8 input. The highest two bytes
        // of each load are ignored, even when they contain real data.
        let (first, mut last) = if let Some(front) = b.first_chunk::<8>() {
            let back = u64::from_le_bytes(*b.last_chunk::<8>().unwrap());
            let shift = 8 * (11 + 4 * interior - n);
            (u64::from_le_bytes(*front), !(!back >> shift))
        } else {
            let mut tmp = [255; 8];
            tmp[..n].copy_from_slice(b);
            let word = u64::from_le_bytes(tmp);
            (word, !(!word >> 24))
        };
        let mut ends = 40 + self.point((first << 8) | 255);
        for _ in (1 + interior)..n.div_ceil(4) {
            ends += self.point(last);
            last = (last >> 32) | 0xffff_ffff_0000_0000;
        }
        if interior <= blocks {
            if interior > 0 {
                ends += self.window(&b[3..]);
            }
            return ((ends + 32) >> 6).clamp(1, n as i64) as u64;
        }
        let windows = CAP / WIDTH;
        let mut sum = 0;
        run = run.filter(|r| r.matches(&b[..5]) && r.matches(&b[3 + 4 * interior..]));
        for j in 0..windows {
            let start = 3 + j * WIDTH + 4 * offset(interior - blocks, j, windows);
            let chunk = &b[start..start + WIDTH + 4];
            sum += self.window(chunk);
            run = run.filter(|r| r.matches(chunk));
        }
        if let Some(r) = run {
            return r.for_family(family, n);
        }
        if n > u32::MAX as usize {
            let total = i128::from(ends) + i128::from(sum) * interior as i128 / blocks as i128;
            return ((total + 32) >> 6).clamp(1, n as i128) as u64;
        }
        ((ends + sum * interior as i64 / blocks as i64 + 32) >> 6).clamp(1, n as i64) as u64
    }
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    use std::vec;

    fn slow<const PATCH: bool, const CAP: usize>(counter: &Quad<PATCH>, s: &str) -> u64 {
        let b = s.as_bytes();
        let piece = |j: usize| {
            let mut bytes = [255u8; 8];
            for (k, dst) in bytes[..6].iter_mut().enumerate() {
                if let Some(c) = b.get((4 * j + k).wrapping_sub(1)) {
                    *dst = *c;
                }
            }
            let center = u32::from_le_bytes(bytes[1..5].try_into().unwrap());
            let slot = usize::from(bytes[1] >> 6)
                | (usize::from(bytes[2]) << 2)
                | (usize::from(bytes[3]) << 10)
                | (usize::from(bytes[4] >> 6) << 18);
            let mut v = i64::from(counter.table[slot]) - 32;
            if PATCH {
                let h = center.wrapping_mul(2654435769) >> 12;
                v += 2 * i64::from(counter.patch[h as usize] as i8);
            }
            bytes[6..].fill(0);
            let h = u64::from_le_bytes(bytes).wrapping_mul(0x9e37_79b9_7f4a_7c15);
            let [tag, delta] = counter.tags[(h >> 43) as usize];
            if tag == (h >> 35) as u8 {
                v += i64::from(delta as i8);
            }
            v
        };
        let body = s.len().saturating_sub(7) / 4;
        let mut sum = 40 + piece(0);
        for j in body + 1..s.len().div_ceil(4) {
            sum += piece(j);
        }
        if body <= CAP / 4 {
            for j in 1..=body {
                sum += piece(j);
            }
        } else {
            let mut middle = 0;
            for j in 0..CAP / 32 {
                let first = 1 + 8 * j + offset(body - CAP / 4, j, CAP / 32);
                for k in first..first + 8 {
                    middle += piece(k);
                }
            }
            sum += middle * body as i64 / (CAP / 4) as i64;
        }
        ((sum + 32) >> 6).clamp(1, s.len() as i64) as u64
    }

    #[test]
    fn edges_and_alignment() {
        let mut data = vec![0; 6 * SIZE];
        for (i, k) in data.iter_mut().enumerate() {
            let h = (i as u32).wrapping_mul(0x9e37_79b9) >> 24;
            *k = if i < SIZE {
                32 + (h as u8 & 63)
            } else {
                (h as u8 & 31).wrapping_sub(15)
            };
        }
        let text = "a脚本😀  Test\tZ9\n".repeat(8192);
        let base = Estimator::new("gpt-4o").unwrap();
        let a = Quad::<true>::new(base, &data);
        let b = Quad::<false>::new(base, &data[SIZE..]);
        for n in (1..144)
            .chain(2033..2077)
            .chain(4080..4128)
            .chain([4403, 9372, 18000, 130000])
        {
            let s = &text[..text.floor_char_boundary(n)];
            assert_eq!(a.tokens::<2048>(s), slow::<true, 2048>(&a, s));
            assert_eq!(b.tokens::<4096>(s), slow::<false, 4096>(&b, s));
        }
        assert_eq!(a.tokens::<2048>(""), 0);
    }
}
