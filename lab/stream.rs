//! Append-only counting with exactly the scoring rule of an unsampled scan.
//! The last pair is provisional until its right neighbor arrives.
use super::{Boundary, Run, rounded_wide};
use crate::Family;

#[derive(Clone, Copy)]
enum Pattern {
    Plain(Run),
    Scalar(char),
}

impl Pattern {
    fn initial(s: &str) -> Option<Self> {
        let first = s.chars().next()?;
        Some(if first.is_ascii_digit() {
            Self::Plain(Run::Digit)
        } else if first.is_ascii() {
            Self::Plain(Run::Byte(first as u8))
        } else {
            Self::Scalar(first)
        })
    }

    fn matches(self, s: &str) -> bool {
        match self {
            Self::Plain(r) => r.matches(s.as_bytes()),
            Self::Scalar(c) => s.chars().all(|ch| ch == c),
        }
    }
    fn count(self, family: Family, n: usize) -> Option<u64> {
        match self {
            Self::Plain(r) => Some(r.for_family(family, n)),
            Self::Scalar(c) => scalar(c, family, n),
        }
    }
}

// Same 48-scalar probes and supported ranges as v2/runs.rs. The stream
// has no contiguous copy of the original input to pass to runs::count.
#[cold]
fn scalar(c: char, family: Family, n: usize) -> Option<u64> {
    const SIZE: usize = 0x10000 - 0x800 - 128 + 0xc00;
    let rates: &[u8] = include_bytes!("../runs.bin");
    let key = match c as usize {
        v @ 128..0xd800 => v - 128,
        v @ 0xe000..0x10000 => v - 128 - 0x800,
        v @ 0x1f000..0x1fc00 => v - 128 - 0x800 - 0xf000,
        _ => return None,
    };
    let rate = u128::from(rates[family.index() as usize * SIZE + key]);
    Some(
        (rate * (n / c.len_utf8()) as u128)
            .div_ceil(48)
            .clamp(1, n as u128) as u64,
    )
}

type Counter<'a, const N: usize> = Boundary<'a, N, 1, { 1 << 24 }, 1>;

/// A copy is a checkpoint. Restoring it drops all subsequently appended bytes.
#[derive(Clone, Copy)]
pub struct Stream<'a, const N: usize> {
    model: &'a Counter<'a, N>,
    total: i128,
    bytes: usize,
    tail: [u8; 4],
    pattern: Option<Pattern>,
}

impl<const N: usize> Counter<'_, N> {
    /// Borrow the fitted tables once. No input bytes have arrived yet.
    pub fn stream(&self) -> Stream<'_, N> {
        Stream {
            model: self,
            total: 0,
            bytes: 0,
            tail: [255; 4],
            pattern: None,
        }
    }

    /// Read the whole string for a control independent of the streaming loop.
    pub fn whole(&self, text: &str) -> u64 {
        let b = text.as_bytes();
        let n = b.len();
        if n == 0 {
            return 0;
        }
        if !b[0].is_ascii()
            && let Some(z) = super::runs::count(
                text,
                self.base.family().index() as usize,
                super::Mode::Fast,
                n,
            )
        {
            return z;
        }
        if let Some(run) = Run::candidate(b).filter(|v| v.matches(b)) {
            return run.for_family(self.base.family(), n);
        }
        let mut sum = 0i128;
        for i in (0..b.len()).step_by(2) {
            let byte = |j: usize| b.get(j).copied().unwrap_or(255);
            let x = [byte(i.wrapping_sub(1)), b[i], byte(i + 1), byte(i + 2)];
            sum += i128::from(self.point::<true>(u32::from_le_bytes(x)));
        }
        rounded_wide(sum, n)
    }
}

impl<const N: usize> Stream<'_, N> {
    /// Append immutable, well-formed UTF-8. Overflow leaves the checkpoint unchanged.
    #[inline]
    pub fn push(&mut self, text: &str) -> Option<u64> {
        if text.is_empty() {
            return Some(self.tokens());
        }
        let old = self.bytes;
        let n = old.checked_add(text.len())?;
        if old == 0 {
            self.pattern = Pattern::initial(text);
        }
        self.pattern = self.pattern.filter(|p| p.matches(text));
        let mut b = text.as_bytes();
        self.bytes = n;
        let model = self.model;
        let point = |x: [u8; 4]| i128::from(model.point::<true>(u32::from_le_bytes(x)));
        // For an even-length prefix the pair is complete, and the next
        // byte replaces its 0xff right pad. For the first byte there is no
        // previous pair and the left neighbor is the 0xff document sentinel.
        if old.is_multiple_of(2) {
            if old != 0 {
                self.tail[3] = b[0];
                self.total += point(self.tail);
            }
            self.tail = [self.tail[2], b[0], 255, 255];
            b = &b[1..];
        }
        // At this point the open pair has one byte and its left context.
        if b.len() < 2 {
            self.tail[2] = b.first().copied().unwrap_or(255);
        } else {
            self.tail[2] = b[0];
            self.tail[3] = b[1];
            self.total += point(self.tail);
            // The remaining complete windows start on b[0], every two
            // bytes. Bound each inner i64 sum even for a very large slice.
            const BLOCK: usize = 1 << 28;
            while b.len() >= BLOCK + 2 {
                self.total += i128::from(model.window::<2, true>(&b[..BLOCK + 2]));
                b = &b[BLOCK..];
            }
            if b.len() >= 4 {
                self.total += i128::from(model.window::<2, true>(b));
            }
            let t = &b[(b.len() - 2) & !1..];
            self.tail = [t[0], t[1], t.get(2).copied().unwrap_or(255), 255];
        }
        Some(self.tokens())
    }

    /// Include the provisional pair exactly once without committing it.
    #[inline]
    pub fn tokens(&self) -> u64 {
        if self.bytes == 0 {
            return 0;
        }
        if let Some(tokens) = self
            .pattern
            .and_then(|p| p.count(self.model.base.family(), self.bytes))
        {
            return tokens;
        }
        let pending = self.model.point::<true>(u32::from_le_bytes(self.tail));
        rounded_wide(self.total + i128::from(pending), self.bytes)
    }

    /// Total UTF-8 bytes in this prefix, across all successful appends.
    pub fn total_bytes(&self) -> usize {
        self.bytes
    }
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    use std::{string::String, vec, vec::Vec};

    #[test]
    fn arbitrary_chunks_match_the_full_scan() {
        let mut table = vec![102u8; (1 << 24) + (1 << 20)];
        for (i, item) in table.iter_mut().enumerate() {
            *item = if i < 1 << 24 {
                66 + (((i * 13) ^ (i >> 8) ^ (i >> 16)) % 50) as u8
            } else {
                ((i % 15) as i8 - 7) as u8
            }
        }
        let base = super::super::Estimator::default();
        let counter = Counter::<{ 1 << 20 }>::new(base, &table);
        for s in [
            "a你😀0?e\u{301}αbcdélmn\n\t",
            "\0\0\0hello",
            "1237890.42",
            "✳✳✳🍋",
            "🇪🇸🏴 \r\n",
        ] {
            let mut boundaries: Vec<_> = s.char_indices().map(|(i, _)| i).collect();
            boundaries.push(s.len());
            for &a in &boundaries {
                let mut state = counter.stream();
                assert_eq!(state.tokens(), 0);
                assert_eq!(state.push(&s[..a]), Some(counter.whole(&s[..a])));
                let snapshot = state;
                for &b in boundaries.iter().filter(|&&b| b >= a) {
                    state = snapshot;
                    let expected = counter.tokens::<2, true, 64>(&s[..b], 4096);
                    assert_eq!(state.push(&s[a..b]), Some(expected));
                    assert_eq!(state.push(""), Some(expected));
                    assert_eq!(state.total_bytes(), b);
                    assert_eq!(state.push(&s[b..]), Some(counter.whole(s)));
                }
            }
        }
        let mut state = counter.stream();
        let mut full = String::new();
        for j in 1..=96 {
            let part = "🌱Aą\x00".repeat(j);
            full.push_str(&part);
            assert_eq!(state.push(&part), Some(counter.whole(&full)));
            assert_eq!(state.tokens(), counter.whole(&full));
        }
        state.bytes = usize::MAX;
        let before = state.tokens();
        assert_eq!(state.push("!"), None);
        assert_eq!(state.tokens(), before);
    }

    #[test]
    fn runs_can_break_after_any_chunk() {
        let table = vec![89; 1 << 24];
        let direct = Counter::<0>::new(super::super::Estimator::default(), &table);
        for unit in ["a", "123", "?", "\t", "é", "々", "𐐀", "🚀", "\u{fffd}"] {
            let mut state = direct.stream();
            let mut text = String::new();
            for _ in 0..35 {
                text.push_str(unit);
                assert_eq!(
                    state.push(unit),
                    Some(direct.tokens::<2, true, 64>(&text, 4096))
                );
            }
            text.push('x');
            assert_eq!(
                state.push("x"),
                Some(direct.tokens::<2, true, 64>(&text, 4096))
            );
        }
    }
}
