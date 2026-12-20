//! Tiny scores. Short texts either skip the word table, use a small direct
//! dictionary or use the original Compact short path as a separate control.
use super::engine::marks;
use super::*;

// The bit count controls only the correction array.
pub struct Small<'a, const SIZE: usize, const KIND: u8, const SHORT: u8> {
    book: Compact<'a>,
    ledge: &'a [[u8; 2]; 16384],
    base: &'a [u8; 65536],
    correction: &'a [u8; SIZE],
}

impl<'a, const N: usize, const K: u8, const S: u8> Small<'a, N, K, S> {
    pub fn new(book: Compact<'a>, words: &'a [u8], raw: &'a [u8]) -> Self {
        let (base, delta) = raw.split_first_chunk().unwrap();
        Self {
            book,
            ledge: words.as_chunks::<2>().0.try_into().unwrap(),
            base,
            correction: delta.try_into().unwrap(),
        }
    }

    pub fn tokens(&self, s: &str) -> u64 {
        if S == 1 && s.len() <= 128 {
            return self.book.tokens(s);
        }
        self.count(s)
    }
}

impl<const N: usize, const K: u8, const S: u8> SegmentScores for Small<'_, N, K, S> {
    #[inline(always)]
    fn family(&self) -> Profile {
        self.book.profile
    }
    #[inline(always)]
    fn known(&self, h: u64) -> Option<u8> {
        if S == 2 {
            return self.book.known(h);
        }
        let v = u16::from_le_bytes(self.ledge[(h >> 50) as usize]);
        if (v & 4095) == ((h >> 20) as u16 & 4095) && v != 0 {
            Some((v >> 12) as u8)
        } else {
            None
        }
    }
    #[inline(always)]
    fn point(&self, w: u64) -> i64 {
        let x = (w >> 8) as u32;
        let slot = match K {
            0 => {
                ((w & 0xff_ffff_ffff).wrapping_mul(0x9e37_79b9_7f4a_7c15)
                    >> (64 - N.trailing_zeros())) as usize
            }
            1 => {
                ((x.wrapping_mul(0x9e37_79b9) >> (35 - N.trailing_zeros())) as usize) << 3
                    | (w as usize & 7)
            }
            2 => (x.wrapping_mul(0x9e37_79b9) >> (32 - N.trailing_zeros())) as usize,
            3 => ((x & 0xff_ffff).wrapping_mul(0x9e37_79b9) >> (32 - N.trailing_zeros())) as usize,
            _ => unreachable!(),
        };
        i64::from(self.base[x as u16 as usize]) + i64::from(self.correction[slot]) - 128
    }
    #[inline(always)]
    fn short(&self, b: &[u8]) -> u64 {
        let n = b.len();
        let mut pad = [255; 144];
        pad[8..n + 8].copy_from_slice(b);
        let value = if S == 0 || S == 1 {
            self.section::<1>(&pad[6..n + 13]) + 64
        } else {
            let mut start = 0;
            let mut sum = 0;
            for offset in (0..n).step_by(64) {
                let mut mask = marks(&pad[8 + offset..]);
                if offset == 0 {
                    mask &= !1;
                }
                while mask != 0 {
                    let end = offset + mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    sum += self.segment(&pad, start, end, n);
                    start = end;
                }
            }
            sum + self.segment(&pad, start, n, n)
        };
        ((value + 64) >> 7).clamp(1, n as i64) as u64
    }
}
