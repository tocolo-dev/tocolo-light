//! Four-byte alternative for long spans. Leave short text and both true ends alone.
use super::*;
use crate::v3::segmented::load;

pub struct Quartet<'a, const SIZE: usize, const KIND: u8> {
    book: Compact<'a>,
    base: &'a [u8; 65536],
    correction: &'a [u8; SIZE],
}

impl<'a, const N: usize, const K: u8> Quartet<'a, N, K> {
    pub fn new(book: Compact<'a>, raw: &'a [u8]) -> Self {
        let (base, delta) = raw.split_first_chunk().unwrap();
        Self {
            book,
            base,
            correction: delta.try_into().unwrap(),
        }
    }

    pub fn tokens(&self, s: &str) -> u64 {
        if s.len() <= 128 {
            return self.book.tokens(s);
        }
        self.count(s)
    }

    #[inline(always)]
    fn four(&self, w: u64) -> i64 {
        let bits = N.trailing_zeros();
        let address = match K {
            0 => (((w >> 8) as u32).wrapping_mul(0x9e37_79b9) >> (32 - bits)) as usize,
            1 => (((w >> 16) as u32).wrapping_mul(0x9e37_79b9) >> (32 - bits)) as usize,
            2 => {
                ((w & 0xffff_ffff_ffff).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> (64 - bits)) as usize
            }
            3 => {
                (((w >> 8) & 0xff_ffff_ffff).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> (64 - bits))
                    as usize
            }
            _ => unreachable!(),
        };
        let a = (w >> 8) as u16;
        let b = (w >> 24) as u16;
        i64::from(self.base[a as usize])
            + i64::from(self.base[b as usize])
            + i64::from(self.correction[address] as i8)
    }
}

impl<const N: usize, const K: u8> SegmentScores for Quartet<'_, N, K> {
    #[inline(always)]
    fn family(&self) -> Profile {
        self.book.profile
    }
    #[inline(always)]
    fn known(&self, h: u64) -> Option<u8> {
        self.book.known(h)
    }
    #[inline(always)]
    fn point(&self, w: u64) -> i64 {
        self.book.point(w)
    }
    #[inline(always)]
    fn section<const STEP: usize>(&self, mut b: &[u8]) -> i64 {
        if STEP != 2 {
            return self.book.section::<STEP>(b);
        }
        let mut sum = 0;
        let n = b.len();
        while b.len() >= 38 {
            for j in 0..8 {
                sum += self.four(load(b, j * 4));
            }
            b = &b[32..];
        }
        while b.len() >= 10 {
            sum += self.four(load(b, 0));
            b = &b[4..];
        }
        sum - (n - b.len()) as i64 * 32 + self.book.section::<2>(b)
    }
}
