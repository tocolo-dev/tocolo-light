//! Skeletal alternatives preserving all of Compact's boundary and sampling rules.
use super::{
    Profile,
    compact::Compact,
    segmented::{SegmentScores, load},
};

pub struct Trial<'a, const SIZE: usize, const SKIP: u8> {
    book: Compact<'a>,
    pair: &'a [u8; 65536],
    correction: &'a [u8; SIZE],
}

impl<'a, const SIZE: usize, const SKIP: u8> Trial<'a, SIZE, SKIP> {
    pub fn new(book: Compact<'a>, data: &'a [u8]) -> Self {
        let (pair, d) = data.split_first_chunk().unwrap();
        Self {
            book,
            pair,
            correction: d.try_into().unwrap(),
        }
    }

    pub fn tokens(&self, text: &str) -> u64 {
        self.count(text)
    }

    #[inline(always)]
    fn base(&self, w: u64) -> i64 {
        i64::from(self.pair[(w >> 8) as u16 as usize])
    }

    #[inline(always)]
    fn delta(&self, w: u64) -> i64 {
        let address = if SKIP == 7 {
            let x = (w >> 8) as u32;
            (((x.wrapping_mul(0x9e37_79b9) >> (35 - SIZE.trailing_zeros())) as usize) << 3)
                | (w as usize & 7)
        } else {
            ((w & 0xff_ffff_ffff).wrapping_mul(0x9e37_79b9_7f4a_7c15)
                >> (64 - SIZE.trailing_zeros())) as usize
        };
        i64::from(self.correction[address]) - 128
    }
}

impl<const SIZE: usize, const SKIP: u8> SegmentScores for Trial<'_, SIZE, SKIP> {
    fn family(&self) -> Profile {
        self.book.profile()
    }
    #[inline(always)]
    fn known(&self, h: u64) -> Option<u8> {
        self.book.known(h)
    }
    #[inline(always)]
    fn point(&self, w: u64) -> i64 {
        self.base(w) + self.delta(w)
    }

    #[inline(always)]
    fn section<const STEP: usize>(&self, mut b: &[u8]) -> i64 {
        let mut sum = 0;
        let mut adjust = 0;
        let mut points = 0;
        while b.len() >= 7 * STEP + 8 {
            for j in 0..8 {
                let w = load(b, j * STEP);
                if STEP == 1 || matches!(SKIP, 0 | 7) {
                    sum += self.point(w);
                } else {
                    let take = (0b0110_1001u8 >> j) & 1 != 0;
                    match SKIP {
                        1 => sum += self.base(w) + if j % 2 == 0 { 2 * self.delta(w) } else { 0 },
                        2 => sum += self.base(w) + if take { 2 * self.delta(w) } else { 0 },
                        3 => sum += if take { 2 * self.point(w) } else { 0 },
                        4 => {
                            sum += self.base(w);
                            if !matches!(j, 1 | 6) {
                                adjust += self.delta(w);
                            }
                        }
                        5 => {
                            if !matches!(j, 1 | 6) {
                                adjust += self.point(w);
                            }
                        }
                        6 => sum += self.base(w),
                        _ => unreachable!(),
                    }
                }
            }
            points += 8;
            b = &b[8 * STEP..];
        }
        while let Some(w) = b.first_chunk::<8>() {
            sum += self.point(u64::from_le_bytes(*w));
            b = &b[STEP..];
            points += 1;
        }
        sum + (adjust * 4) / 3 - points * 64
    }
}

// Test a second, small table just for very short ASCII, without looking at
// the language ID. Other strings keep the primary scorer unchanged.
pub struct Ascii<'a> {
    book: Compact<'a>,
    data: &'a [u8],
}

impl<'a> Ascii<'a> {
    pub fn new(book: Compact<'a>, data: &'a [u8]) -> Self {
        Self { book, data }
    }
    pub fn tokens<const PLAN: u8>(&self, text: &str) -> u64 {
        let n = text.len();
        if !(8..=48).contains(&n) || !text.is_ascii() {
            return self.book.tokens(text);
        }
        let mut pad = [255; 56];
        pad[2..n + 2].copy_from_slice(text.as_bytes());
        let total: i64 = (0..n)
            .map(|j| {
                let w = load(&pad, j);
                let x = (w >> 8) as u32;
                let u = (x & 127) | ((x >> 1) & 0x3f80);
                let v = ((x >> 8) & 127) | ((x >> 9) & 0x3f80);
                let mask = (w & 0xff_ffff_ffff).wrapping_mul(0x9e37_79b9_7f4a_7c15);
                let lookup = |at: u32| i64::from(self.data[at as usize]) - 128;
                match PLAN {
                    0 => lookup(u) + lookup(16384 + (mask >> 48) as u32) + 64,
                    1 => lookup(u) + lookup(16384 + v) + lookup(32768 + (mask >> 48) as u32) + 64,
                    2 => {
                        lookup(u)
                            + lookup(16384 + v)
                            + lookup(32768 + (x.wrapping_mul(0x9e37_79b9) >> 16))
                            + lookup(98304 + (mask >> 47) as u32)
                            + 64
                    }
                    _ => unreachable!(),
                }
            })
            .sum();
        ((total + 128) >> 7).clamp(1, n as i64) as u64
    }
}
