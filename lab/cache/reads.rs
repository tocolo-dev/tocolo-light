//! Study input loads only. The coefficient addresses and arithmetic stay fixed.
use super::{Pair128, Profile, SHORT, SegmentScores};

pub struct Reads<'a, const V: u8>(pub Pair128<'a>);

#[inline(always)]
fn word(bytes: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(bytes[at..at + 8].try_into().unwrap())
}

impl<const V: u8> Reads<'_, V> {
    pub fn tokens(&self, text: &str) -> u64 {
        self.count(text)
    }
}

impl<const V: u8> SegmentScores for Reads<'_, V> {
    fn family(&self) -> Profile {
        self.0.profile()
    }

    #[inline(always)]
    fn point(&self, w: u64) -> i64 {
        self.0.point(w)
    }

    fn short(&self, bytes: &[u8]) -> u64 {
        let n = bytes.len();
        let mut pad = [255; SHORT + 16];
        pad[8..8 + n].copy_from_slice(bytes);
        let both = self.section::<1>(&pad[6..n + 13]);
        ((both + 128) >> 7).clamp(1, n as i64) as u64
    }

    #[inline(always)]
    fn section<const STEP: usize>(&self, mut b: &[u8]) -> i64 {
        // The standard scorer consumes bits 8..40. Feed it exactly
        // those four bytes and let LLVM remove the redundant shifts.
        let score = |x: u64| self.point(x << 8);
        let one = |s: &[u8]| score(u32::from_le_bytes(s.try_into().unwrap()).into());
        let points = (b.len() - 8) / STEP + 1;
        if V == 1 {
            return b[1..b.len() - 3]
                .windows(4)
                .step_by(STEP)
                .map(one)
                .sum::<i64>()
                - (points as i64) * 64;
        }
        let mut total = 0;
        if STEP == 2 {
            while b.len() >= 38 {
                if V == 2 {
                    for i in 0..16 {
                        total += one(&b[1 + 2 * i..5 + 2 * i]);
                    }
                } else if V == 3 {
                    for i in 0..8 {
                        let x = word(b, 1 + 4 * i);
                        total += score(x) + score(x >> 16);
                    }
                } else if V == 4 {
                    for i in 0..5 {
                        let x = word(b, 1 + 6 * i);
                        total += score(x) + score(x >> 16) + score(x >> 32);
                    }
                    total += one(&b[31..35]);
                } else {
                    let mut x = word(b, 1);
                    for i in 1..4 {
                        let y = word(b, 1 + 8 * i);
                        total += score(x)
                            + score(x >> 16)
                            + score(x >> 32)
                            + score((x >> 48) | (y << 16));
                        x = y;
                    }
                    total += score(x) + score(x >> 16) + score(x >> 32) + one(&b[31..35]);
                }
                b = &b[32..];
            }
        }
        while b.len() >= 7 * STEP + 8 {
            for i in 0..8 {
                total += one(&b[1 + i * STEP..5 + i * STEP]);
            }
            b = &b[8 * STEP..];
        }
        while b.len() >= 8 {
            total += one(&b[1..5]);
            b = &b[STEP..];
        }
        total - (points as i64) * 64
    }
}
