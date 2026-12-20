//! Compact first-pass estimate for one independently calibrated profile.
use super::{
    Estimate, Profile,
    segmented::{HEADER, SegmentScores, pack_profile},
};

const PAIRS: usize = 1 << 16;
const SLOTS: usize = 1 << 20;
const BUCKETS: usize = 1 << 17;
// Three 21-bit entries and one unused bit per bucket.
const LANES: u64 = 1 | (1 << 21) | (1 << 42);
const TAG: u64 = (1 << 17) - 1;
const TAGS: u64 = LANES * TAG;
const FLAGS: u64 = LANES << 17;

/// Identifier for the compact experimental counter.
pub const COMPACT_METHOD: &str = "tocolo-light-compact";

/// A borrowed, allocation-free estimator for repeated counts on one profile.
///
/// Each pack uses 64 KiB of adjacent-pair scores, 1 MiB of signed adjustments
/// and 1 MiB of short-segment counts. The sparse fingerprint checks can
/// collide. Use an exact tokenizer for final prompts and hard limits.
#[derive(Clone, Copy)]
pub struct Compact<'a> {
    profile: Profile,
    pairs: &'a [u8; PAIRS],
    adjustments: &'a [u8; SLOTS],
    words: &'a [[u8; 8]; BUCKETS],
}

impl<'a> Compact<'a> {
    /// Exact pack length, including the eight-byte header.
    pub const WEIGHT_BYTES: usize = HEADER + PAIRS + SLOTS + 8 * BUCKETS;

    /// Borrow the coefficients of one family. This checks the format,
    /// dimensions and profile ID. Verify the lab digest before loading.
    pub fn from_weights(bytes: &'a [u8]) -> Option<Self> {
        let profile = pack_profile(bytes, Self::WEIGHT_BYTES, b"TLC2")?;
        let (pairs, rest) = bytes[HEADER..].split_first_chunk()?;
        let (adjustments, rest) = rest.split_first_chunk()?;
        let words = rest.as_chunks::<8>().0.try_into().ok()?;
        Some(Self {
            profile,
            pairs,
            adjustments,
            words,
        })
    }

    /// Tokenizer family represented by the borrowed pack.
    pub const fn profile(&self) -> Profile {
        self.profile
    }

    /// Estimate a raw UTF-8 count. Large inputs sample at most 16 KiB.
    pub fn tokens(&self, text: &str) -> u64 {
        self.count(text)
    }

    /// Include raw-text quality, family and sampling metadata.
    pub fn estimate(&self, text: &str) -> Estimate {
        self.report(text, COMPACT_METHOD)
    }
}

impl SegmentScores for Compact<'_> {
    fn family(&self) -> Profile {
        self.profile
    }

    #[inline(always)]
    fn point(&self, w: u64) -> i64 {
        // Predict two token starts. The pair spans the first boundary.
        // Both addresses are independent, so the loads can overlap.
        let pair = (w >> 8) as u16;
        let key = (w & 0xff_ffff_ffff).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 44;
        i64::from(self.pairs[pair as usize]) + i64::from(self.adjustments[key as usize] as i8)
    }

    #[inline(always)]
    fn known(&self, h: u64) -> Option<u8> {
        let bucket = u64::from_le_bytes(self.words[(h >> 47) as usize]);
        let tag = (h >> 20) & TAG;
        // Compare the three 17-bit tags at once. Nonzero differences carry
        // into bit 17. No sum is large enough to reach the next lane.
        let delta = (bucket ^ (tag * LANES)) & TAGS;
        let hits = !(delta + TAGS) & FLAGS;
        if hits == 0 {
            return None;
        }
        let count = ((bucket >> hits.trailing_zeros()) & 15) as u8;
        (count != 0).then_some(count)
    }
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    use crate::v3::Mode;
    use std::{string::String, vec, vec::Vec};
    const WORD_OFFSET: usize = HEADER + PAIRS + SLOTS;

    fn pack() -> Vec<u8> {
        let mut v = vec![0; Compact::WEIGHT_BYTES];
        v[..4].copy_from_slice(b"TLC2");
        v[HEADER..HEADER + PAIRS].fill(64);
        v
    }

    #[test]
    fn profile_and_length_are_part_of_the_wire_format() {
        let mut bytes = pack();
        let n = bytes.len();
        assert_eq!(n, 2_162_696);
        for len in [0, 1, 4, 7, 8, n - 1] {
            assert!(Compact::from_weights(&bytes[..len]).is_none());
        }
        for id in 0..=255 {
            bytes[4] = id;
            let counter = Compact::from_weights(&bytes);
            if [
                0, 1, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 18, 19, 20, 21, 22, 25,
            ]
            .contains(&id)
            {
                assert_eq!(counter.unwrap().profile().index(), id);
            } else {
                assert!(counter.is_none());
            }
        }
        bytes[4] = 0;
        for i in [0, 1, 2, 3, 5, 6, 7] {
            bytes[i] ^= 1;
            assert!(Compact::from_weights(&bytes).is_none());
            bytes[i] ^= 1;
        }
        bytes.push(0);
        assert!(Compact::from_weights(&bytes).is_none());
    }

    #[test]
    fn three_way_match_agrees_with_a_scalar_lookup() {
        let mut data = pack();
        let dest = WORD_OFFSET + 8 * (BUCKETS - 1);
        for entries in [
            [0_u64; 3],
            [0x21234, 0x5ffff, 0x1e0345],
            [0x180034, 0xe0034, 0x140033],
            [0x20001, 0x40002, 0x60000],
        ] {
            let word = entries[0] | (entries[1] << 21) | (entries[2] << 42);
            data[dest..dest + 8].copy_from_slice(&word.to_le_bytes());
            let c = Compact::from_weights(&data).unwrap();
            for tag in 0..=TAG {
                let h = ((BUCKETS - 1) as u64) << 47 | tag << 20;
                let expected = entries
                    .iter()
                    .find(|&&e| (e & TAG) == tag)
                    .map(|&v| (v >> 17) as u8)
                    .filter(|&v| v != 0);
                assert_eq!(c.known(h), expected);
            }
        }
    }

    #[test]
    fn byte_order_signed_adjustment_and_misaligned_storage() {
        let mut data = vec![255];
        data.extend_from_slice(&pack());
        let buf = &mut data[1..];
        buf[HEADER + 0x4342] = 103;
        buf[HEADER + PAIRS + 631391] = (-23_i8) as u8;
        let c = Compact::from_weights(buf).unwrap();
        for tail in [0, 0x010203, 0xffffff_u64] {
            assert_eq!(c.point(tail << 40 | 0x65_4443_4261), 80);
        }
        for (slot, tag, lane, count) in [
            (54181, 4154_u64, 0, 4_u64),
            (97866, 78149, 1, 2),
            (56044, 107934, 2, 1),
            (2535, 50923, 2, 7),
            (82835, 67470, 0, 9),
        ] {
            let pos = WORD_OFFSET + 8 * slot;
            let entry = (tag | (count << 17)) << (21 * lane);
            buf[pos..pos + 8].copy_from_slice(&entry.to_le_bytes());
        }
        let c = Compact::from_weights(buf).unwrap();
        assert_eq!(c.tokens("abc xy"), 6);
        // The missed final segment receives its missing half start. With the
        // neutral pair table that rounds to one token.
        assert_eq!(c.tokens("abc xyZ"), 5);
        assert_eq!(c.tokens("xy"), 1);
        assert_eq!(c.tokens("abcdefghijklmnop"), 7);
        assert_eq!(c.tokens("abcdefghijklmnopq"), 1);
    }

    #[test]
    fn verify_rounding_coverage_and_run_handling() {
        let mut bytes = pack();
        bytes[HEADER..HEADER + PAIRS].fill(102);
        let c = Compact::from_weights(&bytes).unwrap();
        let body = "界🙂 hello\txy  ".repeat(10000);
        assert_eq!(c.tokens(""), 0);
        for n in (1..=260).chain([4102, 4103, 4104, 32767, 32768, 131071, 131072]) {
            let mut text = String::from(&body[..body.floor_char_boundary(n)]);
            text.push_str(&"x".repeat(n - text.len()));
            let e = c.estimate(&text);
            assert_eq!(e.method, COMPACT_METHOD);
            assert_eq!(e.quality, "estimate");
            assert_eq!(e.family, c.profile());
            assert_eq!(e.mode, Mode::Selective);
            assert_eq!(e.sampled_bytes, Mode::Selective.payload(n));
            assert_eq!(e.total_bytes, n);
            assert_eq!(e.tokens, c.tokens(&text));
            if n > 128 {
                assert_eq!(e.tokens, ((38 * n.div_ceil(2) + 32) >> 6) as u64);
            } else if n > 4 {
                assert_eq!(e.tokens, ((38 * n + 128) >> 7) as u64);
            }
        }
        for s in ["a".repeat(16385), "13".repeat(2048), "中".repeat(65000)] {
            assert_eq!(
                c.tokens(&s),
                crate::v3::Estimator::new("gpt-5.5").unwrap().tokens(&s)
            );
        }
    }
}
