//! Optional 128 KiB coefficient set for the long path in the sixth draw.
use super::{
    Profile,
    compact::Compact,
    segmented::{SegmentScores, load},
};

pub struct Stream<'a, const FOUR: bool> {
    small: Compact<'a>,
    base: &'a [u8; 65536],
    correction: &'a [u8; 65536],
}

impl<'a, const FOUR: bool> Stream<'a, FOUR> {
    pub fn new(small: Compact<'a>, raw: &'a [u8]) -> Self {
        let (base, rest) = raw.split_first_chunk().unwrap();
        Self {
            small,
            base,
            correction: rest.try_into().unwrap(),
        }
    }

    pub fn tokens(&self, text: &str) -> u64 {
        if text.len() <= 512 {
            self.small.tokens(text)
        } else {
            self.count(text)
        }
    }

    #[inline(always)]
    fn delta(&self, x: u32) -> i64 {
        let index = x.wrapping_mul(0x9e37_79b9) >> 16;
        i64::from(self.correction[index as usize] as i8)
    }

    #[inline(always)]
    fn score(&self, w: u64) -> i64 {
        let first = i64::from(self.base[(w >> 8) as u16 as usize]);
        if FOUR {
            let second = i64::from(self.base[(w >> 24) as u16 as usize]);
            first + second + self.delta((w >> 16) as u32)
        } else {
            first + self.delta((w >> 8) as u32) + self.point(w >> 16)
        }
    }
}

impl<const FOUR: bool> SegmentScores for Stream<'_, FOUR> {
    #[inline(always)]
    fn family(&self) -> Profile {
        self.small.profile()
    }
    #[inline(always)]
    fn known(&self, h: u64) -> Option<u8> {
        self.small.known(h)
    }
    #[inline(always)]
    fn point(&self, w: u64) -> i64 {
        if FOUR {
            self.small.point(w)
        } else {
            let x = (w >> 8) as u32;
            i64::from(self.base[x as u16 as usize]) + self.delta(x)
        }
    }
    #[inline(always)]
    fn section<const STEP: usize>(&self, mut b: &[u8]) -> i64 {
        if STEP != 2 {
            return self.small.section::<STEP>(b);
        }
        let mut sum = 0;
        let n = b.len();
        while b.len() >= 38 {
            for j in 0..8 {
                sum += self.score(load(b, j * 4));
            }
            b = &b[32..];
        }
        while b.len() >= 10 {
            sum += self.score(load(b, 0));
            b = &b[4..];
        }
        sum -= (n - b.len()) as i64 * 32;
        if b.len() >= 8 {
            sum += self.point(load(b, 0)) - 64;
        }
        sum
    }
}
