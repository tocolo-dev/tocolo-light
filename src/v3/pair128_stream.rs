//! Copyable, allocation-free checkpoints for append-only raw text.
use super::{Estimate, Mode, Profile, pair128::Pair128, segmented::SegmentScores};

/// Identifier for full-coverage Pair128 updates, including seeded updates.
pub const PAIR128_STREAM_METHOD: &str = "tocolo-light-pair128-stream";

/// Estimate a growing request with constant state and work proportional
/// to the newly added text. Copying this value creates a checkpoint.
/// Only three bytes of input are retained. The table stays borrowed.
///
/// For a fixed starting state, splitting valid UTF-8 at different character
/// boundaries produces identical final estimates. This stream scores every
/// pair of bytes. Its result may differ from [`Pair128::tokens`], which
/// can sample large inputs, average both alignments on short inputs and
/// recognize uniform runs. Counts are estimates even after an exact seed.
///
/// Resume only on an append to the same raw text. Start over after an edit,
/// truncation, change of tokenizer or reformatting of the history.
#[derive(Clone, Copy)]
pub struct Pair128Stream<'a> {
    table: Pair128<'a>,
    units: i128,
    bytes: usize,
    prefix: usize,
    tail: [u8; 3],
}

fn suffix(previous: [u8; 3], input: &[u8]) -> [u8; 3] {
    match input {
        [.., a, b, c] => [*a, *b, *c],
        [a, b] => [previous[2], *a, *b],
        [a] => [previous[1], previous[2], *a],
        [] => previous,
    }
}

impl<'a> Pair128<'a> {
    /// Start an empty stream. Each appended byte contributes to the estimate.
    pub const fn stream(&self) -> Pair128Stream<'a> {
        Pair128Stream {
            table: *self,
            units: 0,
            bytes: 0,
            prefix: 0,
            tail: [255; 3],
        }
    }

    /// Resume from an externally supplied count of this exact raw prefix.
    /// Reads the length and at most three final bytes in constant time.
    ///
    /// Prefer a known count for this tokenizer profile. An estimated seed
    /// carries its error forward. Exclude unrelated chat framing and media.
    /// The caller is responsible for matching the profile, count and bytes.
    ///
    /// Returns `None` if zero and empty disagree or the count exceeds
    /// the byte length. The prefix itself is never borrowed by the result.
    pub fn resume(&self, prefix: &str, tokens: u64) -> Option<Pair128Stream<'a>> {
        if prefix.is_empty() != (tokens == 0) || tokens > prefix.len() as u64 {
            return None;
        }
        Some(Pair128Stream {
            table: *self,
            units: i128::from(tokens) * 64,
            bytes: prefix.len(),
            prefix: prefix.len(),
            tail: suffix([255; 3], prefix.as_bytes()),
        })
    }
}

impl Pair128Stream<'_> {
    /// Tokenizer profile of the borrowed table.
    pub const fn profile(&self) -> Profile {
        self.table.profile()
    }

    /// Length including any supplied prefix, in UTF-8 bytes.
    pub const fn total_bytes(&self) -> usize {
        self.bytes
    }

    /// Return the current estimate without rounding the stored state.
    pub fn tokens(&self) -> u64 {
        if self.bytes == 0 {
            return 0;
        }
        ((self.units + 32) >> 6).clamp(1, self.bytes as i128) as u64
    }

    /// Include the coverage of the stream itself. The total includes any
    /// supplied prefix. Only bytes pushed here count as `sampled_bytes`.
    /// The full work budget applies to those new bytes.
    pub fn estimate(&self) -> Estimate {
        Estimate {
            tokens: self.tokens(),
            family: self.profile(),
            quality: "estimate",
            method: PAIR128_STREAM_METHOD,
            mode: Mode::Full,
            total_bytes: self.bytes,
            sampled_bytes: self.bytes - self.prefix,
        }
    }

    /// Append a valid UTF-8 piece, returning the new total. An empty
    /// piece has no effect. A byte length overflow leaves the state
    /// unchanged and returns `None`.
    pub fn push(&mut self, chunk: &str) -> Option<u64> {
        let len = self.bytes.checked_add(chunk.len())?;
        if !chunk.is_empty() {
            let b = chunk.as_bytes();
            self.units += self.delta(b);
            self.tail = suffix(self.tail, b);
            self.bytes = len;
        }
        Some(self.tokens())
    }

    #[inline(always)]
    fn score(&self, context: [u8; 4]) -> i64 {
        self.table
            .point(u64::from(u32::from_le_bytes(context)) << 8)
            - 64
    }

    fn delta(&self, added: &[u8]) -> i128 {
        // A pair looks one byte left and two bytes right. Only the
        // final old pair saw padding at the previous end of the text.
        let [a, b, c] = self.tail;
        let (repair, left, data) = if self.bytes % 2 == 1 {
            let second = added.get(1).copied().unwrap_or(255);
            let change = self.score([b, c, added[0], second]) - self.score([b, c, 255, 255]);
            (change, added[0], &added[1..])
        } else {
            let change = if self.bytes == 0 {
                0
            } else {
                self.score([a, b, c, added[0]]) - self.score([a, b, c, 255])
            };
            (change, c, added)
        };
        let mut sum = i128::from(repair);
        if data.len() < 8 {
            let mut pad = [255; 10];
            pad[0] = left;
            pad[1..1 + data.len()].copy_from_slice(data);
            for i in (0..data.len()).step_by(2) {
                sum += i128::from(self.score(pad[i..i + 4].try_into().unwrap()));
            }
            return sum;
        }
        // The two ends and contiguous inner loop are the same as in the
        // one-shot scan. Split huge inputs to keep i64 subtotals bounded.
        let body = (data.len() - 6) / 2;
        sum += i128::from(self.table.ends_after(data, body, left));
        const BLOCK: usize = 1 << 28;
        let mut rest = data;
        while rest.len() >= BLOCK + 6 {
            sum += i128::from(self.table.section::<2>(&rest[..BLOCK + 6]));
            rest = &rest[BLOCK..];
        }
        sum + i128::from(self.table.section::<2>(rest))
    }
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    use std::{string::String, vec, vec::Vec};

    fn weights() -> Vec<u8> {
        let mut raw = vec![0; Pair128::WEIGHT_BYTES];
        raw[..4].copy_from_slice(b"P\x10\0\x10");
        let mut x = 712_u32;
        for (i, b) in raw[8..].iter_mut().enumerate() {
            x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let noise = (x >> 26) as i16 - 32;
            *b = if i < 65536 {
                (96 + noise) as u8
            } else {
                noise as u8
            };
        }
        raw
    }

    // Independent padded scalar calculation. Do not reuse the tail logic,
    // shared inner loop, table accessor, saturation or rounding here.
    fn score(pack: &[u8], text: &str) -> i128 {
        let b = text.as_bytes();
        let at = |i| b.get(i).copied().unwrap_or(255);
        let mut sum = 0;
        for i in (0..b.len()).step_by(2) {
            let left = at(i.wrapping_sub(1));
            let word = u32::from_le_bytes([left, b[i], at(i + 1), at(i + 2)]);
            let pair = usize::from(left) + usize::from(b[i]) * 256;
            let slot = word.wrapping_mul(0x9e37_79b9) >> 16;
            sum += i128::from(pack[8 + pair]) - 64;
            sum += i128::from(pack[8 + 65536 + slot as usize] as i8);
        }
        sum
    }

    fn check_splits(pack: &[u8], text: &str) {
        let table = Pair128::from_weights(pack).unwrap();
        let mut chars = table.stream();
        let whole = score(pack, text);
        for i in (0..=text.len()).filter(|&i| text.is_char_boundary(i)) {
            let (start, rest) = text.split_at(i);
            let first = score(pack, start);
            assert_eq!(chars.units, first);
            let mut copy = chars;
            assert_eq!(copy.push(""), Some(chars.tokens()));
            assert_eq!(copy.units, first);
            let total = copy.push(rest).unwrap();
            assert_eq!(copy.units, whole);
            let expected = if text.is_empty() {
                0
            } else {
                ((whole + 32) / 64).clamp(1, text.len() as i128) as u64
            };
            assert_eq!(total, expected);
            assert_eq!(copy.estimate().sampled_bytes, text.len());
            // The caller may discard the prefix immediately.
            let seed = i.div_ceil(4) as u64;
            let mut seeded = table.resume(&String::from(start), seed).unwrap();
            assert_eq!(seeded.tokens(), seed);
            assert_eq!(seeded.estimate().sampled_bytes, 0);
            seeded.push(rest).unwrap();
            assert_eq!(seeded.units, i128::from(seed) * 64 + whole - first);
            let e = seeded.estimate();
            assert_eq!(e.method, PAIR128_STREAM_METHOD);
            assert_eq!(e.family, table.profile());
            assert_eq!(e.quality, "estimate");
            assert_eq!(e.mode, Mode::Full);
            assert_eq!(e.total_bytes, text.len());
            assert_eq!(e.sampled_bytes, rest.len());
            assert_eq!(chars.total_bytes(), i);
            if let Some(ch) = rest.chars().next() {
                chars.push(&rest[..ch.len_utf8()]).unwrap();
            }
        }
    }

    #[test]
    fn every_utf8_split_with_and_without_a_seed() {
        let mut bytes = vec![1u8];
        bytes.extend(weights());
        for text in [
            String::new(),
            "x".repeat(215),
            " 7🙂, a\nB,世界! e\u{301}\tहिंदी \0".repeat(11),
            " abc|".repeat(25),
        ] {
            check_splits(&bytes[1..], &text);
        }
    }

    #[test]
    fn all_new_bytes_are_scored_even_on_long_or_uniform_input() {
        let raw = weights();
        let table = Pair128::from_weights(&raw).unwrap();
        for text in ["🪵".repeat(36_000), "Ω hello🦕{} 编程".repeat(13_000)] {
            let expected = score(&raw, &text);
            for size in [
                1,
                3,
                7,
                8,
                9,
                15,
                16,
                33,
                38,
                1023,
                4096,
                8199,
                96_011,
                text.len(),
            ] {
                let mut stream = table.stream();
                let mut i = 0;
                while i < text.len() {
                    let j = text.ceil_char_boundary((i + size).min(text.len()));
                    stream.push(&text[i..j]).unwrap();
                    i = j;
                }
                assert_eq!(stream.units, expected);
                assert_eq!(stream.estimate().sampled_bytes, text.len());
            }
        }
    }

    #[test]
    fn clamp_only_on_output_and_never_mutate_on_overflow() {
        for (base, correction, expected) in [(0, 128, 1), (255, 127, 100)] {
            let mut raw = weights();
            raw[8..8 + 65536].fill(base);
            raw[8 + 65536..].fill(correction);
            let c = Pair128::from_weights(&raw).unwrap();
            let mut s = c.stream();
            assert_eq!(s.push(&"a".repeat(99)), Some(expected.min(99)));
            assert_eq!(s.push("b"), Some(expected));
            assert_eq!(s.units, score(&raw, &("a".repeat(99) + "b")));
            s.bytes = usize::MAX;
            let before = s;
            assert!(s.push("c").is_none());
            assert_eq!(s.bytes, before.bytes);
            assert_eq!(s.tail, before.tail);
            assert_eq!(s.units, before.units);
        }
    }

    #[test]
    fn reject_inconsistent_seeds() {
        let raw = weights();
        let c = Pair128::from_weights(&raw).unwrap();
        for (s, n) in [("", 1), ("a", 0), ("xyz", 4), ("é", u64::MAX)] {
            assert!(c.resume(s, n).is_none());
        }
    }
}
