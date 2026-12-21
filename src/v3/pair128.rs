//! Small experimental scorer for bulk estimates of longer raw text.
use super::{
    Estimate, Profile,
    segmented::{HEADER, SHORT, SegmentScores, pack_profile},
};

const SLOTS: usize = 1 << 16;
const FORMAT: [u8; 4] = [b'P', 16, 0, 16];

/// Method identifier for the 128 KiB paired byte estimator.
pub const PAIR128_METHOD: &str = "tocolo-light-pair128";

/// Borrow two 64 KiB score tables for one tokenizer profile.
///
/// Intended for approximate scans of many strings over 512 bytes. The
/// same byte scores handle short strings, with lower accuracy on queries
/// and commands. Use exact counts for hard limits and final prompts.
///
/// No allocation, I/O, locks or threads are needed to count a string.
/// The calibration files are local research artifacts, described in
/// `lab/cache/README.md`. Keep the borrowed bytes alive for reuse.
#[derive(Clone, Copy)]
pub struct Pair128<'a> {
    profile: Profile,
    base: &'a [u8; SLOTS],
    correction: &'a [u8; SLOTS],
}

impl<'a> Pair128<'a> {
    /// One header, unsigned pair scores and signed four-byte adjustments.
    pub const WEIGHT_BYTES: usize = HEADER + 2 * SLOTS;

    /// Check the layout, length and profile. Verify the file digest
    /// separately before use. No score data is copied or decoded here.
    pub fn from_weights(bytes: &'a [u8]) -> Option<Self> {
        let profile = pack_profile(bytes, Self::WEIGHT_BYTES, &FORMAT)?;
        let (base, rest) = bytes[HEADER..].split_first_chunk()?;
        Some(Self {
            profile,
            base,
            correction: rest.try_into().ok()?,
        })
    }

    /// Tokenizer family represented by this pack.
    pub const fn profile(&self) -> Profile {
        self.profile
    }

    /// Estimate a raw UTF-8 count with the shared Selective sampling policy.
    pub fn tokens(&self, text: &str) -> u64 {
        self.count(text)
    }

    /// Include the profile, estimate quality and sampling metadata.
    pub fn estimate(&self, text: &str) -> Estimate {
        self.report(text, PAIR128_METHOD)
    }
}

impl SegmentScores for Pair128<'_> {
    const SHARE_PAIR_LOAD: bool = true;

    fn family(&self) -> Profile {
        self.profile
    }

    #[inline(always)]
    fn point(&self, w: u64) -> i64 {
        // Predict two starts with bytes at offsets -1, 0, +1 and +2.
        // Neither lookup needs to wait for the other to return.
        let x = (w >> 8) as u32;
        let slot = x.wrapping_mul(0x9e37_79b9) >> 16;
        i64::from(self.base[x as u16 as usize]) + i64::from(self.correction[slot as usize] as i8)
    }

    fn short(&self, bytes: &[u8]) -> u64 {
        let n = bytes.len();
        let mut pad = [255; SHORT + 16];
        pad[8..8 + n].copy_from_slice(bytes);
        let both = self.section::<1>(&pad[6..n + 13]);
        // The odd alignment starts after the first token. Add half a
        // token for that missing start and half a token for rounding.
        ((both + 128) >> 7).clamp(1, n as i64) as u64
    }
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    use crate::v3::{Mode, experimental::Compact};
    use std::{string::String, vec, vec::Vec};

    fn weights() -> Vec<u8> {
        let mut raw = vec![0; Pair128::WEIGHT_BYTES];
        raw[..4].copy_from_slice(&FORMAT);
        let mut state = 37_u32;
        for (i, b) in raw[HEADER..].iter_mut().enumerate() {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let score = (state >> 26) as i16 - 32;
            *b = if i < SLOTS {
                (96 + score) as u8
            } else {
                score as u8
            };
        }
        raw
    }

    #[test]
    fn reject_wrong_layout_or_family() {
        let mut raw = weights();
        assert_eq!(raw.len(), 131_080);
        for n in [0, 3, 7, HEADER, HEADER + SLOTS, raw.len() - 1] {
            assert!(Pair128::from_weights(&raw[..n]).is_none());
        }
        for i in 0..HEADER {
            raw[i] ^= 128;
            assert!(Pair128::from_weights(&raw).is_none());
            raw[i] ^= 128;
        }
        // A 64 KiB pair table plus a 64 KiB three-byte table has the
        // right length for this scorer but the wrong key shape.
        raw[..4].copy_from_slice(&[b'P', 16, 16, 0]);
        assert!(Pair128::from_weights(&raw).is_none());
        raw[..4].copy_from_slice(&FORMAT);
        raw[4] = 26;
        assert!(Pair128::from_weights(&raw).is_none());
        raw[4] = 25;
        assert_eq!(Pair128::from_weights(&raw).unwrap().profile().index(), 25);
        raw.push(0);
        assert!(Pair128::from_weights(&raw).is_none());
    }

    // Reference loop has no packed loads, unrolling or special tail.
    fn direct(pack: &[u8], b: &[u8]) -> u64 {
        let n = b.len();
        let step = if n <= 128 { 1 } else { 2 };
        let at = |i| b.get(i).copied().unwrap_or(255);
        let point = |i: usize| {
            let left = at(i.wrapping_sub(1));
            let word = u32::from_le_bytes([left, b[i], at(i + 1), at(i + 2)]);
            let pair = usize::from(left) + 256 * usize::from(b[i]);
            let key = word.wrapping_mul(0x9e37_79b9) >> 16;
            i64::from(pack[HEADER + pair]) - 64
                + i64::from(pack[HEADER + SLOTS + key as usize] as i8)
        };
        let cap = Mode::Selective.payload(n);
        let sum = if cap == n {
            (0..n).step_by(step).map(point).sum::<i64>()
        } else {
            // Score scalar positions directly in the original text. No
            // grouped reads, packed loads or optimized boundary handling.
            let body = (n - 6) / 2;
            let take = cap / 2;
            let mut sample = 0;
            for i in 0..cap / 32 {
                let offset = crate::v3::offset(body - take, i, cap / 32);
                for pair in 0..16 {
                    sample += point(2 * (16 * i + offset + pair + 1));
                }
            }
            let last = (2 * body + 2..n).step_by(2).map(point).sum::<i64>();
            point(0) + last + sample * body as i64 / take as i64
        };
        let rounded = if step == 1 {
            (sum + 128) / 128
        } else {
            (sum + 32) / 64
        };
        rounded.clamp(1, n as i64) as u64
    }

    #[test]
    fn direct_and_shared_loads_match_on_unaligned_packs_and_utf8() {
        let mut raw = vec![3];
        raw.extend(weights());
        let pack = &raw[1..];
        let c = Pair128::from_weights(pack).unwrap();
        assert_eq!(c.tokens(""), 0);
        let pattern = "APi, 42 🙂 漢字 हिंदी Καλημέρα !\n".repeat(128);
        for n in (2..=320).chain(4060..=4103) {
            let mut text = String::from(&pattern[..pattern.floor_char_boundary(n)]);
            while text.len() < n {
                text.push('a');
            }
            let r = c.estimate(&text);
            assert_eq!(r.tokens, direct(pack, text.as_bytes()), "length {n}");
            assert_eq!(r.quality, "estimate");
            assert_eq!(r.method, PAIR128_METHOD);
            assert_eq!(r.family, c.profile());
            assert_eq!(r.mode, Mode::Selective);
            assert_eq!(r.total_bytes, n);
            assert_eq!(r.sampled_bytes, Mode::Selective.payload(n));
        }
    }

    #[test]
    fn sampled_counts_match_scalar_scores_across_budget_changes() {
        let raw = weights();
        let counter = Pair128::from_weights(&raw).unwrap();
        let mut x = 13_u32;
        let mut text = String::new();
        while text.len() < 530_000 {
            x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            text.push(match x >> 28 {
                0 => '🧮',
                1 => '字',
                2 => 'ü',
                _ => char::from(b' ' + (x >> 16) as u8 % 95),
            });
        }
        for boundary in [4104, 32768, 65536, 131072, 262144, 524288] {
            for n in boundary - 3..=boundary + 3 {
                let mut s = String::from(&text[..text.floor_char_boundary(n)]);
                while s.len() < n {
                    s.push('!');
                }
                let result = counter.estimate(&s);
                assert_eq!(result.tokens, direct(&raw, s.as_bytes()), "length {n}");
                assert_eq!(result.tokens, counter.tokens(&s));
                assert_eq!(result.sampled_bytes, Mode::Selective.payload(n));
            }
        }
    }

    #[test]
    fn bounded_sampling_and_run_counts() {
        let raw = weights();
        let c = Pair128::from_weights(&raw).unwrap();
        let mut book = vec![0; Compact::WEIGHT_BYTES];
        book[..4].copy_from_slice(b"TLC2");
        let compact = Compact::from_weights(&book).unwrap();
        for atom in [" ", "7", "x", "\0", "😀", "汉"] {
            for len in [64, 129, 512, 4096, 32_768] {
                let s = atom.repeat(len);
                assert_eq!(c.tokens(&s), compact.tokens(&s));
            }
        }
        let text = "abXYZ 1\t".repeat(16400);
        for n in [4104, 32767, 32768, 131071, 131072] {
            let r = c.estimate(&text[..n]);
            assert_eq!(r.tokens, c.tokens(&text[..n]));
            assert!((1..=n as u64).contains(&r.tokens));
            assert_eq!(r.sampled_bytes, Mode::Selective.payload(n));
            assert!(r.sampled_bytes <= 16_384);
        }
    }
}
