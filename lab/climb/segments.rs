//! Estimate short inputs by replacing familiar stretches with a table count.
//! Segments include a leading ASCII space when present. A miss uses the
//! original five-byte estimate, keeping context on both sides of the segment.
use super::super::{Estimator, FamTables};
use super::{Indexed, run_candidate, run_for_profile, unicode_run};

const ENTRIES: usize = 1 << 20;

pub struct Segments<'a> {
    scores: &'a Indexed<'a>,
    entries: &'a [[u8; 4]; ENTRIES],
    shared: &'a [[u8; 16]],
    estimator: Estimator,
}

fn load(bytes: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(bytes[at..at + 8].try_into().unwrap())
}

// Little-endian bit i marks an ASCII space at byte i. Test each lane
// independently so a carry cannot mark an adjacent non-space byte.
#[inline(always)]
fn spaces8(word: u64) -> u64 {
    const LOW: u64 = 0x7f7f_7f7f_7f7f_7f7f;
    let x = word ^ 0x2020_2020_2020_2020;
    let matches = !(((x & LOW) + LOW) | x | LOW);
    matches.wrapping_mul(0x0002_0408_1020_4081) >> 56
}

impl<'a> Segments<'a> {
    pub fn new(
        scores: &'a Indexed<'a>,
        entries: &'a [u8],
        shared: &'a [u8],
        estimator: Estimator,
    ) -> Self {
        assert_eq!(entries.len(), ENTRIES * 4);
        assert!(shared.len().is_power_of_two() && shared.len() >= 16);
        assert_eq!(scores.profile, estimator.profile());
        Self {
            scores,
            entries: entries.as_chunks::<4>().0.try_into().unwrap(),
            shared: shared.as_chunks::<16>().0,
            estimator,
        }
    }

    #[inline(always)]
    fn lookup<const BITS: u32>(&self, b: &[u8], lo: usize, hi: usize) -> u8 {
        let len = hi - lo;
        if len > 16 {
            return 0;
        }
        let shift = 8 * 8usize.saturating_sub(len);
        let left = load(b, lo + 8) & (u64::MAX >> shift);
        let right = load(b, hi) >> shift;
        let x = left ^ right.rotate_left(23) ^ (len as u64).wrapping_mul(0xd6e8_feb8_6659_fd93);
        let h = x.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        let h = h ^ (h >> 31);
        let index = (h >> (64 - BITS)) as usize;
        let tag = (h >> 20) as u32;
        if BITS == 20 {
            let v = u32::from_le_bytes(self.entries[index]);
            if (v ^ tag) & 0xffffff == 0 {
                return (v >> 24) as u8;
            }
        } else {
            let entry = &self.shared[index];
            let v = u32::from_le_bytes(*entry.first_chunk().unwrap());
            let i = usize::from(self.scores.profile.index());
            if (v ^ tag) & 0xffffff == 0 && i < 26 {
                return (entry[3 + i / 2] >> ((i % 2) * 4)) & 15;
            }
        }
        0
    }

    #[inline(always)]
    fn score<const STEP: usize, const BITS: u32, const V3: u8>(
        &self,
        b: &[u8],
        lo: usize,
        hi: usize,
        n: usize,
    ) -> i64 {
        let known = self.lookup::<BITS>(b, lo, hi);
        if known != 0 {
            return i64::from(known) * 128;
        }
        let raw = if V3 == 0 {
            self.scores.section::<false, STEP>(&b[lo + 6..hi + 13])
        } else {
            let f = FamTables::for_profile(self.estimator.profile());
            let mut acc = 0;
            for j in (lo..hi).step_by(STEP) {
                let w = load(b, j + 6);
                acc += if V3 == 2 {
                    f.full_4096(w)
                } else {
                    f.ptf_64((w >> 8) as u32) << 6
                };
            }
            (acc + 32) >> 6
        };
        if STEP == 1 {
            // Both alignments together cover every token start twice,
            // except the first. The extra start at the next space cancels
            // the missing start at this space, except on the final segment.
            raw + 64 * i64::from(hi == n)
        } else {
            // Single alignment. An odd segment includes the next start.
            raw * 2 - i64::from(hi != n && (hi - lo) % 2 == 1) * 128
        }
    }

    pub fn count<
        const MAX: usize,
        const STEP: usize,
        const SCAN: bool,
        const BITS: u32,
        const V3: u8,
    >(
        &self,
        text: &str,
    ) -> u64 {
        const {
            assert!(MAX <= 4096 && (STEP == 1 || STEP == 2));
        }
        let n = text.len();
        if n == 0 || n > MAX {
            return if V3 == 0 {
                self.scores.count::<128, false, false, 32>(text)
            } else {
                self.estimator.tokens(text)
            };
        }
        let s = text.as_bytes();
        let profile = self.scores.profile;
        if !s[0].is_ascii()
            && let Some(v) = unicode_run(text, profile, n)
        {
            return v;
        }
        if let Some(r) = run_candidate(s, profile).filter(|r| r.matches(s)) {
            return run_for_profile(r, profile, n);
        }
        if n > 128 {
            return self.run::<4112, STEP, SCAN, BITS, V3>(s);
        }
        self.run::<144, STEP, SCAN, BITS, V3>(s)
    }

    fn run<const BUF: usize, const STEP: usize, const SCAN: bool, const BITS: u32, const V3: u8>(
        &self,
        s: &[u8],
    ) -> u64 {
        let n = s.len();
        let mut pad = [255; BUF];
        pad[8..n + 8].copy_from_slice(s);
        let mut sum = 0;
        let mut lo = 0;
        if SCAN {
            for (i, &byte) in s.iter().enumerate().skip(1) {
                if byte == 32 {
                    sum += self.score::<STEP, BITS, V3>(&pad, lo, i, n);
                    lo = i;
                }
            }
        } else {
            let mut start = 0;
            while start < n {
                let mut positions = 0;
                for j in 0..8 {
                    positions |= spaces8(load(&pad, start + 8 + 8 * j)) << (j * 8);
                }
                if start == 0 {
                    positions &= !1;
                }
                while positions != 0 {
                    let end = start + positions.trailing_zeros() as usize;
                    positions &= positions - 1;
                    sum += self.score::<STEP, BITS, V3>(&pad, lo, end, n);
                    lo = end;
                }
                start += 64;
            }
        }
        sum += self.score::<STEP, BITS, V3>(&pad, lo, n, n);
        ((sum + 64) >> 7).clamp(1, n as i64) as u64
    }
}
