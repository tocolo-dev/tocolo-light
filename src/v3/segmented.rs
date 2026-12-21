//! A single fixed policy for callers reusing one model-specific counter.
//! See lab/climb/segment_fit.py for calibration and the experiment report
//! for held-out errors. No token IDs, model files or tokenizer are used.
use super::{
    Estimate, Mode, Profile, budget, finish64, offset, run_candidate, run_for_profile, unicode_run,
};

const TABLE: usize = 1 << 24;
const WORDS: usize = 1 << 20;
pub(super) const SHORT: usize = 128;
const BLOCK: usize = 32;
pub(super) const HEADER: usize = 8;

pub(super) fn pack_profile(bytes: &[u8], size: usize, version: &[u8; 4]) -> Option<Profile> {
    if bytes.len() != size || bytes.get(..4)? != version || bytes.get(5..8)? != [0; 3] {
        return None;
    }
    // Only profiles with independent counts were calibrated.
    if !matches!(bytes[4], 0 | 1 | 5 | 7..=16 | 18..=22 | 25) {
        return None;
    }
    Profile::from_index(bytes[4])
}

/// Identifier for the experimental estimator with short segment lookups.
pub const SEGMENTED_METHOD: &str = "tocolo-light-segmented";

/// A borrowed, read-only set of estimation coefficients for one family.
///
/// The experimental weights are produced offline by the Light lab. They
/// contain two 16 MiB byte score tables and 4 MiB of tagged segment counts.
/// No allocation, file I/O or synchronization occurs in the counting path.
/// Use an exact counter to verify a final prompt or enforce a hard limit.
#[derive(Clone, Copy)]
pub struct Segmented<'a> {
    profile: Profile,
    base: &'a [u8; TABLE],
    corrections: &'a [u8; TABLE],
    words: &'a [[u8; 4]; WORDS],
}

#[inline(always)]
fn load(b: &[u8], pos: usize) -> u64 {
    u64::from_le_bytes(b[pos..pos + 8].try_into().unwrap())
}

// Scale the same fraction as offset() into the high end of a u64.
// For i < count <= 512 the numerator has at most 16 + log2(count)
// bits. Taking the upper half of the product gives the exact floor.
#[inline(always)]
fn paired_offset(slack: usize, i: usize, count: usize) -> usize {
    debug_assert!(i < count && count.is_power_of_two() && count <= super::PHASES.len());
    let position = ((i as u64) << 16) + u64::from(super::PHASES[i]);
    let fraction = position << (48 - count.trailing_zeros());
    ((u128::from(fraction) * slack as u128) >> 64) as usize
}

// One bit per ASCII space, in byte order. Mask before adding to prevent
// cross-byte carries. The multiply gathers the eight high bits.
#[inline(always)]
fn spaces(word: u64) -> u64 {
    const LOW: u64 = 0x7f7f_7f7f_7f7f_7f7f;
    let x = word ^ 0x2020_2020_2020_2020;
    let bits = !(((x & LOW) + LOW) | x | LOW);
    bits.wrapping_mul(0x0002_0408_1020_4081) >> 56
}

impl<'a> Segmented<'a> {
    /// Exact byte length of a version-one coefficient pack including its header.
    pub const WEIGHT_BYTES: usize = HEADER + 2 * TABLE + 4 * WORDS;

    /// Borrow a pack produced by the offline experiment. The pack specifies
    /// its profile. This checks the version, profile ID, reserved bytes and
    /// length. Verify the contents against the lab digest before loading.
    pub fn from_weights(bytes: &'a [u8]) -> Option<Self> {
        let profile = pack_profile(bytes, Self::WEIGHT_BYTES, b"TLW1")?;
        let (base, rest) = bytes[HEADER..].split_first_chunk::<TABLE>()?;
        let (corrections, rest) = rest.split_first_chunk::<TABLE>()?;
        let words = rest.as_chunks::<4>().0.try_into().ok()?;
        Some(Self {
            profile,
            base,
            corrections,
            words,
        })
    }

    /// Tokenizer family represented by this set of coefficients.
    pub const fn profile(&self) -> Profile {
        self.profile
    }

    /// Estimate the raw UTF-8 count. Short text uses a table of known
    /// segments. Large inputs use at most 16 KiB of sampled payload.
    pub fn tokens(&self, text: &str) -> u64 {
        self.count(text)
    }

    /// Estimate a count with raw-text quality and sample coverage metadata.
    pub fn estimate(&self, text: &str) -> Estimate {
        self.report(text, SEGMENTED_METHOD)
    }
}

impl SegmentScores for Segmented<'_> {
    fn family(&self) -> Profile {
        self.profile
    }

    #[inline(always)]
    fn point(&self, w: u64) -> i64 {
        let x = (w >> 8) as u32;
        let slot = (x.wrapping_mul(0x9e37_79b9) >> 12) as usize;
        let index = (slot << 4) | (w as usize & 15);
        i64::from(self.base[x as usize & 0xff_ffff]) + i64::from(self.corrections[index] as i8)
    }

    #[inline(always)]
    fn known(&self, h: u64) -> Option<u8> {
        let entry = u32::from_le_bytes(self.words[(h >> 44) as usize]);
        if entry != 0 && (entry ^ (h >> 20) as u32) & 0xff_ffff == 0 {
            Some((entry >> 24) as u8)
        } else {
            None
        }
    }
}

// Share the exact same padding, segmentation, run detection, integer
// arithmetic and coverage rules. The two lookups are statically dispatched.
pub(super) trait SegmentScores {
    const SHARE_PAIR_LOAD: bool = false;

    fn family(&self) -> Profile;
    // Score two adjacent byte positions in 1/64 token units, biased by +64.
    fn point(&self, w: u64) -> i64;
    fn known(&self, _h: u64) -> Option<u8> {
        None
    }

    #[inline(always)]
    fn section<const STEP: usize>(&self, mut b: &[u8]) -> i64 {
        let mut sum = 0;
        let mut points = 0;
        // A pair of overlapping four-byte contexts fits in one load.
        // Only scorers that need at most the low six bytes can opt in.
        if Self::SHARE_PAIR_LOAD && STEP == 2 {
            while b.len() >= 38 {
                for i in 0..8 {
                    let w = load(b, i * 4);
                    sum += self.point(w) + self.point(w >> 16);
                }
                b = &b[32..];
                points += 16;
            }
        }
        while b.len() >= 7 * STEP + 8 {
            for i in 0..8 {
                sum += self.point(load(b, i * STEP));
            }
            b = &b[8 * STEP..];
            points += 8;
        }
        while let Some(w) = b.first_chunk::<8>() {
            sum += self.point(u64::from_le_bytes(*w));
            b = &b[STEP..];
            points += 1;
        }
        sum - points * 64
    }

    // Eight bytes of padding at each end make both loads valid even for
    // a one-byte segment. A zero entry or a tag mismatch uses byte scores.
    #[inline(always)]
    fn segment(&self, b: &[u8; SHORT + 16], start: usize, end: usize, n: usize) -> i64 {
        let len = end - start;
        if len <= 16 {
            let shift = 8 * 8usize.saturating_sub(len);
            let head = load(b, start + 8) & (u64::MAX >> shift);
            let tail = load(b, end) >> shift;
            let x = head ^ tail.rotate_left(23) ^ (len as u64).wrapping_mul(0xd6e8_feb8_6659_fd93);
            let h = x.wrapping_mul(0x9e37_79b9_7f4a_7c15);
            let h = h ^ (h >> 31);
            if let Some(known) = self.known(h) {
                return i64::from(known) * 128;
            }
        }
        // Average both alignments. The start at the next space replaces
        // this one's missing half contribution except at the very end.
        self.section::<1>(&b[start + 6..end + 13]) + 64 * i64::from(end == n)
    }

    fn short(&self, bytes: &[u8]) -> u64 {
        let n = bytes.len();
        let mut pad = [255; SHORT + 16];
        pad[8..8 + n].copy_from_slice(bytes);
        let mut start = 0;
        let mut sum = 0;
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
                sum += self.segment(&pad, start, end, n);
                start = end;
            }
        }
        sum += self.segment(&pad, start, n, n);
        ((sum + 64) >> 7).clamp(1, n as i64) as u64
    }

    // The long path always has at least 129 bytes. Six or seven bytes
    // remain after the paired body, with 0xff standing in for missing bytes.
    #[inline(always)]
    fn ends(&self, b: &[u8], body: usize) -> i64 {
        self.ends_after(b, body, 255)
    }

    // Pair128 can continue an existing prefix. The byte just before
    // this section supplies the left context of its first pair.
    #[inline(always)]
    fn ends_after(&self, b: &[u8], body: usize, left: u8) -> i64 {
        let rest = b.len() - body * 2;
        let first = load(b, 0);
        let mut last = !(!load(b, b.len() - 8) >> (8 * (8 - rest)));
        let mut sum = self.point((first << 16) | (u64::from(left) << 8) | 255) - 64;
        for _ in 1..rest.div_ceil(2) {
            sum += self.point(last) - 64;
            last = (last >> 16) | 0xffff_0000_0000_0000;
        }
        sum
    }

    // Pair128 consumes bits 8..40 of each point. Starting one byte
    // later puts the first key at the bottom of each 8-byte load.
    // Gather independent input blocks before doing the table lookups.
    #[inline(always)]
    fn paired_samples(&self, b: &[u8], slack: usize, count: usize) -> i64 {
        const GROUP: usize = 16;
        debug_assert!(Self::SHARE_PAIR_LOAD && count.is_multiple_of(GROUP));
        let mut sum = 0;
        for start in (0..count).step_by(GROUP) {
            let keys: [[u8; BLOCK + 4]; GROUP] = core::array::from_fn(|j| {
                let i = start + j;
                let at = BLOCK * i + 2 * paired_offset(slack, i, count) + 1;
                *b[at..].first_chunk().unwrap()
            });
            for row in &keys {
                for lane in 0..BLOCK / 4 {
                    let word = load(row, lane * 4);
                    sum += self.point(word << 8) + self.point(word >> 8);
                }
            }
        }
        sum - count as i64 * (BLOCK as i64 / 2) * 64
    }

    fn count(&self, text: &str) -> u64 {
        let n = text.len();
        if n == 0 {
            return 0;
        }
        let b = text.as_bytes();
        let body = n.saturating_sub(6) / 2;
        let cap = budget(n);
        let take = cap / 2;
        if !b[0].is_ascii()
            && let Some(v) = unicode_run(text, self.family(), if body <= take { n } else { cap })
        {
            return v;
        }
        let run = run_candidate(b, self.family());
        if body <= take {
            if let Some(r) = run.filter(|r| r.matches(b)) {
                return run_for_profile(r, self.family(), n);
            }
            if n <= SHORT {
                return self.short(b);
            }
            return finish64(self.ends(b, body) + self.section::<2>(b), n);
        }
        let count = cap / BLOCK;
        let chunk = |i| {
            let at = BLOCK * i + 2 * offset(body - take, i, count);
            &b[at..at + BLOCK + 6]
        };
        if let Some(r) = run.filter(|r| {
            r.matches(&b[..6]) && r.matches(&b[n - 7..]) && (0..count).all(|i| r.matches(chunk(i)))
        }) {
            return run_for_profile(r, self.family(), n);
        }
        let sample: i64 = if Self::SHARE_PAIR_LOAD {
            self.paired_samples(b, body - take, count)
        } else {
            (0..count).map(|i| self.section::<2>(chunk(i))).sum()
        };
        let total =
            i128::from(self.ends(b, body)) + i128::from(sample) * body as i128 / take as i128;
        ((total + 32) >> 6).clamp(1, n as i128) as u64
    }

    fn report(&self, text: &str, method: &'static str) -> Estimate {
        Estimate {
            tokens: self.count(text),
            quality: "estimate",
            family: self.family(),
            method,
            mode: Mode::Selective,
            sampled_bytes: Mode::Selective.payload(text.len()),
            total_bytes: text.len(),
        }
    }
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    use std::{string::String, vec};

    #[test]
    fn left_aligned_fractions_have_the_original_offsets() {
        for count in [128, 256, 512] {
            for i in 0..count {
                for slack in [0, 1, 2, 31, 999, 65535, 65536, usize::MAX / 4, usize::MAX] {
                    assert_eq!(paired_offset(slack, i, count), offset(slack, i, count));
                }
                for shift in 1..usize::BITS {
                    let boundary = 1usize << shift;
                    for slack in [boundary - 1, boundary, boundary + 1] {
                        assert_eq!(paired_offset(slack, i, count), offset(slack, i, count));
                    }
                }
            }
        }
    }

    #[test]
    fn spaces_are_independent_even_in_adjacent_lanes() {
        for layout in 0u64..=255 {
            let mut bytes = [b'!'; 8];
            for (i, b) in bytes.iter_mut().enumerate() {
                if layout >> i & 1 != 0 {
                    *b = b' ';
                }
            }
            assert_eq!(spaces(u64::from_le_bytes(bytes)), layout);
        }
        for b in 0u8..=255 {
            for i in 0..8 {
                let mut bytes = [b' '; 8];
                bytes[i] = b;
                let expected = if b == 32 { 255 } else { 255 ^ (1 << i) };
                assert_eq!(spaces(u64::from_le_bytes(bytes)), expected);
            }
        }
    }

    #[test]
    fn rejects_bad_weight_headers_and_lengths() {
        let mut pack = vec![0; Segmented::WEIGHT_BYTES + 1];
        let valid = Segmented::WEIGHT_BYTES;
        assert!(Segmented::from_weights(&[]).is_none());
        assert!(Segmented::from_weights(&pack[..valid]).is_none());
        pack[..4].copy_from_slice(b"TLW1");
        assert!(Segmented::from_weights(&pack).is_none());
        assert!(Segmented::from_weights(&pack[..valid - 1]).is_none());
        for i in [2, 3, 4, 6, 17, 23, 24, 26, 27, 255] {
            pack[4] = i;
            assert!(Segmented::from_weights(&pack[..valid]).is_none());
        }
        pack[4] = 25;
        pack[5] = 1;
        assert!(Segmented::from_weights(&pack[..valid]).is_none());
        pack[5] = 0;
        let counter = Segmented::from_weights(&pack[..valid]).unwrap();
        assert_eq!(counter.profile().index(), 25);
    }

    #[test]
    fn unaligned_borrow_uses_only_matching_tags_and_leading_spaces() {
        let mut storage = vec![0; Segmented::WEIGHT_BYTES + 1];
        let pack = &mut storage[1..];
        pack[..4].copy_from_slice(b"TLW1");
        // Give every unknown boundary a zero net contribution.
        pack[HEADER..HEADER + TABLE].fill(64);
        // Synthetic independently calculated entries for "abc", " xy",
        // the wrong tag for " xyZ", and one 16-byte segment.
        for (key, value) in [
            (0x69d2f, 0x02f4_103au32),
            (0xbf255, 0x0247_3145),
            (0xd140d, 0x03f7_c7f2),
            (0x468dc, 0x0510_79b7),
        ] {
            let offset = HEADER + 2 * TABLE + 4 * key;
            pack[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
        }
        let c = Segmented::from_weights(pack).unwrap();
        assert_eq!(c.profile().name(), "o200k");
        assert_eq!(c.tokens("abc xy"), 4);
        assert_eq!(c.tokens(" xyZ"), 1);
        assert_eq!(c.tokens("0123456789abcdef"), 5);
        assert_eq!(c.tokens("0123456789abcdefg"), 1);
        for pos in 1..=125 {
            let mut s: String = "a".repeat(pos);
            s.push_str(" xy");
            assert_eq!(c.tokens(&s), 2, "space at {pos}");
            s.replace_range(..1, "b");
            assert_eq!(c.tokens(&s), 2);
        }
        let mut text = String::from("abc");
        for n in 1..=41 {
            text.push_str(" xy");
            assert_eq!(c.tokens(&text), 2 + 2 * n);
        }
    }

    #[test]
    fn deterministic_utf8_counts_and_sample_boundaries() {
        let mut pack = vec![0; Segmented::WEIGHT_BYTES];
        pack[..4].copy_from_slice(b"TLW1");
        pack[4] = 5;
        pack[HEADER..HEADER + TABLE].fill(107);
        let c = Segmented::from_weights(&pack).unwrap();
        assert_eq!(c.tokens(""), 0);
        let unit = "界🙂 abc\txy ";
        let body = unit.repeat(10000);
        for len in (1..=260).chain([4102, 4103, 4104, 32767, 32768, 131071, 131072]) {
            let mut s = String::from(&body[..len / unit.len() * unit.len()]);
            s.push_str(&"x".repeat(len - s.len()));
            let e = c.estimate(&s);
            assert_eq!(e.quality, "estimate");
            assert_eq!(e.method, SEGMENTED_METHOD);
            assert_eq!(e.family, c.profile());
            assert_eq!(e.mode, Mode::Selective);
            assert_eq!(e.total_bytes, len);
            assert_eq!(e.sampled_bytes, Mode::Selective.payload(len));
            assert_eq!(e.tokens, c.tokens(&s));
            assert!((1..=len as u64).contains(&e.tokens));
            if len > 128 {
                assert_eq!(e.tokens, ((43 * len.div_ceil(2) + 32) >> 6) as u64);
            }
        }
    }
}
