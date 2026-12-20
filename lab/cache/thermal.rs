//! Local candidates, sharing the same input and coefficient buffers.
use super::segmented::{load, spaces};
use super::{Profile, budget, finish64, offset, run_candidate, run_for_profile, unicode_run};

const SHORT: usize = 128;
const BLOCK: usize = 32;
const PAIRS: usize = 65536;
const SLOTS: usize = 1 << 20;

pub struct Scores<'a> {
    profile: Profile,
    pair: &'a [u8; PAIRS],
    scores: &'a [u8; SLOTS],
    nibble: &'a [u8; SLOTS / 2],
    levels: &'a [u8; 16],
    table: &'a [[u8; 8]],
    shift: u32,
}

impl<'a> Scores<'a> {
    pub fn new(profile: Profile, raw: &'a [u8], words: &'a [u8], small: &'a [u8]) -> Self {
        assert!(words.len().is_power_of_two());
        let (pair, scores) = raw.split_first_chunk().unwrap();
        let (levels, nibble) = small.split_first_chunk().unwrap();
        let table = words.as_chunks::<8>().0;
        Self {
            profile,
            pair,
            scores: scores.try_into().unwrap(),
            nibble: nibble.try_into().unwrap(),
            levels,
            table,
            shift: 64 - table.len().trailing_zeros(),
        }
    }

    #[inline(always)]
    fn point<const PACKED: bool>(&self, w: u64) -> i64 {
        let key = ((w & 0xff_ffff_ffff).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 44) as usize;
        let adjustment = if PACKED {
            let packed = self.nibble[key >> 1];
            self.levels[usize::from((packed >> (4 * (key & 1))) & 15)]
        } else {
            self.scores[key]
        };
        i64::from(self.pair[(w >> 8) as u16 as usize]) + i64::from(adjustment)
    }

    #[inline(always)]
    fn section<const STEP: usize, const PACKED: bool>(&self, mut b: &[u8]) -> i64 {
        let mut total = 0;
        let n = b.len().saturating_sub(7).div_ceil(STEP);
        while b.len() >= 7 * STEP + 8 {
            for j in 0..8 {
                total += self.point::<PACKED>(load(b, j * STEP));
            }
            b = &b[STEP * 8..];
        }
        while let Some(w) = b.first_chunk::<8>() {
            total += self.point::<PACKED>(u64::from_le_bytes(*w));
            b = &b[STEP..];
        }
        total - n as i64 * 192
    }

    #[inline(always)]
    fn known(&self, b: &[u8], start: usize, end: usize) -> u64 {
        let n = end - start;
        if n > 16 {
            return 0;
        }
        let shift = 8 * 8usize.saturating_sub(n);
        let x = load(b, 8 + start) & (u64::MAX >> shift);
        let y = load(b, end) >> shift;
        let key = x ^ y.rotate_left(23) ^ (n as u64).wrapping_mul(0xd6e8_feb8_6659_fd93);
        let h = key.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        let h = h ^ (h >> 31);
        let v = u64::from_le_bytes(self.table[(h >> self.shift) as usize]);
        const LOW: u64 = 0x0fff_0fff_0fff_0fff;
        let delta = (v ^ (((h >> 20) & 4095) * 0x0001_0001_0001_0001)) & LOW;
        let m = !(delta + LOW) & 0x1000_1000_1000_1000;
        if m == 0 {
            0
        } else {
            (v >> m.trailing_zeros()) & 15
        }
    }

    #[inline(always)]
    fn word<const PACKED: bool>(&self, b: &[u8], start: usize, end: usize, n: usize) -> i64 {
        let k = self.known(b, start, end);
        if k > 0 {
            return k as i64 * 128;
        }
        self.section::<1, PACKED>(&b[start + 6..end + 13]) + 64 * i64::from(end == n)
    }

    #[inline(never)]
    fn short<const PACKED: bool>(&self, b: &[u8]) -> u64 {
        let n = b.len();
        let mut pad = [255; SHORT + 16];
        pad[8..8 + n].copy_from_slice(b);
        let mut sum = 0;
        let mut start = 0;
        for offset in (0..n).step_by(64) {
            let mut mask = 0;
            for j in 0..8 {
                mask |= spaces(load(&pad, 8 + offset + 8 * j)) << (8 * j);
            }
            if offset == 0 {
                mask &= !1;
            }
            while mask != 0 {
                let end = offset + mask.trailing_zeros() as usize;
                mask &= mask - 1;
                sum += self.word::<PACKED>(&pad, start, end, n);
                start = end;
            }
        }
        sum += self.word::<PACKED>(&pad, start, n, n);
        ((sum + 64) >> 7).clamp(1, n as i64) as u64
    }

    #[inline(always)]
    fn two_ends<const PACKED: bool>(&self, b: &[u8], body: usize) -> i64 {
        let rest = b.len() - 2 * body;
        let head = (load(b, 0) << 16) | 0xffff;
        let mut last = !(!load(b, b.len() - 8) >> (8 * (8 - rest)));
        let mut total = self.point::<PACKED>(head) - 192;
        for _ in 1..rest.div_ceil(2) {
            total += self.point::<PACKED>(last) - 192;
            last = (last >> 16) | 0xffff_0000_0000_0000;
        }
        total
    }

    #[inline(always)]
    fn average<const PACKED: bool>(&self, b: &[u8]) -> u64 {
        let n = b.len();
        let sum = if n < 8 {
            let mut pad = [255; 16];
            pad[2..2 + n].copy_from_slice(b);
            self.section::<1, PACKED>(&pad[..n + 7])
        } else {
            let first = load(b, 0);
            let mut total = self.point::<PACKED>((first << 16) | 65535)
                + self.point::<PACKED>((first << 8) | 255)
                - 7 * 192;
            let mut tail = !(!load(b, n - 8) >> 8);
            for _ in 0..5 {
                total += self.point::<PACKED>(tail);
                tail = !(!tail >> 8);
            }
            total + self.section::<1, PACKED>(b)
        };
        ((sum + 128) >> 7).clamp(1, n as i64) as u64
    }

    pub fn tokens<const PLAN: u8, const PACKED: bool, const CAP: usize>(&self, text: &str) -> u64 {
        let b = text.as_bytes();
        let n = b.len();
        if n == 0 {
            return 0;
        }
        let body = n.saturating_sub(6) / 2;
        let cap = if CAP == 0 { budget(n) } else { CAP };
        let take = cap / 2;
        if !b[0].is_ascii()
            && let Some(v) = unicode_run(text, self.profile, if body <= take { n } else { cap })
        {
            return v;
        }
        let run = run_candidate(b, self.profile);
        if body <= take {
            if let Some(r) = run.filter(|r| r.matches(b)) {
                return run_for_profile(r, self.profile, n);
            }
            if n <= SHORT {
                if PLAN == 0
                    || (PLAN == 3 && !b.is_ascii())
                    || (PLAN == 4 && (n > 48 || !b.is_ascii()))
                {
                    return self.short::<PACKED>(b);
                }
                if PLAN != 2 || n < 8 {
                    return self.average::<PACKED>(b);
                }
            }
            return finish64(
                self.two_ends::<PACKED>(b, body) + self.section::<2, PACKED>(b),
                n,
            );
        }
        let count = cap / BLOCK;
        let chunk = |i| {
            let at = BLOCK * i + 2 * offset(body - take, i, count);
            &b[at..at + BLOCK + 6]
        };
        if let Some(r) = run.filter(|r| {
            r.matches(&b[..6]) && r.matches(&b[n - 7..]) && (0..count).all(|i| r.matches(chunk(i)))
        }) {
            return run_for_profile(r, self.profile, n);
        }
        let sample: i64 = (0..count)
            .map(|i| self.section::<2, PACKED>(chunk(i)))
            .sum();
        let total = i128::from(self.two_ends::<PACKED>(b, body))
            + i128::from(sample) * body as i128 / take as i128;
        ((total + 32) >> 6).clamp(1, n as i128) as u64
    }
}
