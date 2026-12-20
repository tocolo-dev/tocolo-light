//! Scheduling experiments. Every variant must return exactly the original counts.
use super::*;
use crate::v3::segmented::{load, spaces};

pub struct Path<'a, const SHORT: u8, const GROUP: usize, const PACK: bool>(pub Compact<'a>);

#[inline(always)]
pub(super) fn marks(buf: &[u8]) -> u64 {
    let mut bits = 0;
    for j in 0..8 {
        bits |= spaces(load(buf, 8 * j)) << (8 * j);
    }
    bits
}

impl<const S: u8, const G: usize, const P: bool> Path<'_, S, G, P> {
    #[inline(always)]
    fn word(&self, b: &[u8; 144], start: usize, end: usize) -> u8 {
        let len = end - start;
        if S == 1 && len > 16 {
            return 0;
        }
        let shift = 8 * 8usize.saturating_sub(len);
        let head = load(b, start + 8) & (u64::MAX >> shift);
        let tail = load(b, end) >> shift;
        let x = head ^ tail.rotate_left(23) ^ (len as u64).wrapping_mul(0xd6e8_feb8_6659_fd93);
        let h = x.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        let h = h ^ (h >> 31);
        let bucket = u64::from_le_bytes(self.0.words[(h >> 47) as usize]);
        let tag = (h >> 20) & TAG;
        let delta = (bucket ^ (tag * LANES)) & TAGS;
        let hits = !(delta + TAGS) & FLAGS;
        let count = (bucket.wrapping_shr(hits.trailing_zeros()) & 15) as u8;
        if hits != 0 && len <= 16 { count } else { 0 }
    }

    #[inline(always)]
    fn fallback(&self, b: &[u8; 144], start: usize, end: usize, n: usize) -> i64 {
        let raw = &b[start + 6..end + 13];
        let tail = 64 * i64::from(end == n);
        if S == 5 || S == 6 {
            let mut a = raw;
            let mut sum = tail;
            while a.len() >= 11 {
                sum += self.0.point(load(a, 0))
                    + self.0.point(load(a, 1))
                    + self.0.point(load(a, 2))
                    + self.0.point(load(a, 3))
                    - 256;
                a = &a[4..];
            }
            if a.len() >= 9 {
                sum += self.0.point(load(a, 0)) + self.0.point(load(a, 1)) - 128;
                a = &a[2..];
            }
            if a.len() >= 8 {
                sum += self.0.point(load(a, 0)) - 64;
            }
            return sum;
        }
        self.0.section::<1>(raw) + tail
    }

    fn split(&self, bytes: &[u8]) -> u64 {
        let n = bytes.len();
        let mut b = [255; 144];
        b[8..8 + n].copy_from_slice(bytes);
        let mut sum = 0;
        let mut misses = [(0u8, 0u8); 128];
        let mut used = 0;
        let mut bad = 0u128;
        let mut record = |start: usize, end: usize| {
            let k = self.word(&b, start, end);
            sum += i64::from(k) * 128;
            if S == 1 || S == 2 || S == 5 {
                if k == 0 {
                    sum += self.fallback(&b, start, end, n);
                }
            } else if S == 3 || S == 6 {
                misses[used & 127] = (start as u8, end as u8);
                used += usize::from(k == 0);
            } else {
                bad |= u128::from(k == 0) << start;
            }
        };
        let mut start = 0;
        let first = marks(&b[8..]) & !1;
        let second = if n > 64 { marks(&b[72..]) } else { 0 };
        let mut m = first;
        while m != 0 {
            let end = m.trailing_zeros() as usize;
            m &= m - 1;
            record(start, end);
            start = end;
        }
        m = second;
        while m != 0 {
            let end = 64 + m.trailing_zeros() as usize;
            m &= m - 1;
            record(start, end);
            start = end;
        }
        record(start, n);
        if S == 3 || S == 6 {
            for &(lo, hi) in &misses[..used] {
                sum += self.fallback(&b, usize::from(lo), usize::from(hi), n);
            }
        } else if S == 4 {
            let all = (u128::from(second) << 64) | u128::from(first);
            while bad != 0 {
                let start = bad.trailing_zeros() as usize;
                let later = all & ((u128::MAX - 1) << start);
                let end = (later.trailing_zeros() as usize).min(n);
                sum += self.fallback(&b, start, end, n);
                bad &= bad - 1;
            }
        }
        ((sum + 64) >> 7).clamp(1, n as i64) as u64
    }

    pub fn tokens(&self, s: &str) -> u64 {
        self.count(s)
    }
}

impl<const S: u8, const G: usize, const P: bool> SegmentScores for Path<'_, S, G, P> {
    #[inline(always)]
    fn family(&self) -> Profile {
        self.0.profile
    }
    #[inline(always)]
    fn known(&self, h: u64) -> Option<u8> {
        self.0.known(h)
    }
    #[inline(always)]
    fn point(&self, w: u64) -> i64 {
        self.0.point(w)
    }
    #[inline(always)]
    fn short(&self, b: &[u8]) -> u64 {
        if S == 0 {
            self.0.short(b)
        } else {
            self.split(b)
        }
    }
    #[inline(always)]
    fn section<const STEP: usize>(&self, mut b: &[u8]) -> i64 {
        if G == 0 || STEP == 1 {
            return self.0.section::<STEP>(b);
        }
        let mut sum = 0;
        let n = b.len();
        while b.len() >= (G - 1) * STEP + 8 {
            if P {
                for j in 0..G / 2 {
                    let w = load(b, 2 * j * STEP);
                    sum += self.point(w) + self.point(w >> 16);
                }
            } else {
                for j in 0..G {
                    sum += self.point(load(b, j * STEP));
                }
            }
            b = &b[G * STEP..];
        }
        sum += self.0.section::<STEP>(b);
        sum - ((n - b.len()) / STEP) as i64 * 64
    }
}
