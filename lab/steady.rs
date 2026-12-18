//! A local score for both byte alignments, with a borrowed edit preview.
//! Its full scan has no sampling, whole-string detection or input limits.
//! Inserting a byte cannot change the alignment of an unchanged region.

use super::{Delta, Lookup, TRI};
use core::ops::Range;

/// One fixed reference text. An edit preview borrows the unmodified base
/// and never copies the document. No past result is needed for another edit.
#[derive(Clone, Copy)]
pub struct Draft<'m, 's, const W: usize> {
    model: &'m Delta<'m>,
    text: &'s str,
    score: i128,
}

/// A reusable edit site. Contains up to W-1 bytes of private text per
/// side, with the rest reduced to the combined unrounded score.
#[derive(Clone, Copy)]
pub struct Slot<'m, const W: usize> {
    model: &'m Delta<'m>,
    edges: Edges,
    bytes: usize,
    score: i128,
}

#[inline]
fn rounded(score: i128, len: usize) -> u64 {
    if len == 0 {
        return 0;
    }
    // In the fit, odd starts predict the count minus one. Restore the
    // missing start (64 units) before rounding (+64) the average once.
    ((score + 128) >> 7).clamp(1, len as i128) as u64
}

impl Delta<'_> {
    #[inline(always)]
    fn rate<const W: usize>(&self, x: u64) -> i64 {
        if W == 6 {
            return self.point(x);
        }
        let center = x as u32;
        let base = i64::from(self.tri[center as usize & (TRI - 1)]) - 64;
        if W == 3 {
            return base;
        }
        let index = (center.wrapping_mul(0x9e37_79b9) >> 12) as usize;
        base + 2 * i64::from(self.four[index] as i8)
    }

    /// All windows that lie completely within the slice, one per byte.
    /// Leave the edges to the caller. Split very large sums into chunks
    /// so arithmetic stays narrow in the hot loop on 32 and 64 bit hosts.
    #[inline]
    fn inside_all<const W: usize>(&self, b: &[u8]) -> i128 {
        let count = b.len().saturating_sub(W - 1);
        let mut start = 0;
        let mut total = 0;
        while start < count {
            let end = (start + (1 << 24)).min(count);
            let mut sum = 0i64;
            let mut i = start;
            while i + 8 <= end && i + 15 <= b.len() {
                for j in 0..8 {
                    let k = i + j;
                    sum += self.rate::<W>(u64::from_le_bytes(b[k..k + 8].try_into().unwrap()));
                }
                i += 8;
            }
            for k in i..end {
                let mut x = [0; 8];
                x[..W].copy_from_slice(&b[k..k + W]);
                sum += self.rate::<W>(u64::from_le_bytes(x));
            }
            total += i128::from(sum);
            start = end;
        }
        total
    }

    /// The low W-1 bytes hold the end of the old prefix or the beginning
    /// of the old suffix, padded with FF when a true endpoint is nearby.
    #[inline(always)]
    fn flank<const W: usize, const LEFT: bool>(b: &[u8]) -> u64 {
        let mask = (1u64 << ((W - 1) * 8)) - 1;
        if let Some(bytes) = b.first_chunk::<8>() {
            if LEFT {
                return u64::from_le_bytes(*b.last_chunk::<8>().unwrap()) >> ((9 - W) * 8);
            }
            return u64::from_le_bytes(*bytes) & mask;
        }
        let mut pad = [255; 8];
        let n = b.len().min(W - 1);
        if LEFT {
            pad[W - 1 - n..W - 1].copy_from_slice(&b[b.len() - n..]);
        } else {
            pad[..n].copy_from_slice(&b[..n]);
        }
        u64::from_le_bytes(pad) & mask
    }

    #[inline(always)]
    fn span<const W: usize>(&self, word: u128, start: usize, end: usize) -> i64 {
        let mut sum = 0;
        for j in start..end {
            sum += self.rate::<W>((word >> (8 * j)) as u64);
        }
        sum
    }

    // Sum just the centers whose context touches the replacement or its
    // seams. For an empty replacement that is still up to W-1 windows.
    #[inline]
    fn affected<const W: usize>(&self, edges: Edges, b: &[u8]) -> i128 {
        let Edges {
            head,
            tail,
            skip,
            stop,
        } = edges;
        const { assert!(W == 3 || W == 4 || W == 6) }
        let end = W - 1;
        if b.len() < end {
            // At most 5 + 4 + 5 bytes. A window can cross BOTH seams.
            let mut buf = [0u8; 8];
            buf[..b.len()].copy_from_slice(b);
            let word = u128::from(head)
                | (u128::from(u64::from_le_bytes(buf)) << (8 * end))
                | (u128::from(tail) << (8 * (end + b.len())));
            return i128::from(self.span::<W>(word, skip, b.len() + stop));
        }
        let first = Self::flank::<W, false>(b);
        let last = Self::flank::<W, true>(b);
        let a = u128::from(head) | (u128::from(first) << (8 * end));
        let z = u128::from(last) | (u128::from(tail) << (8 * end));
        self.inside_all::<W>(b)
            + i128::from(self.span::<W>(a, skip, end) + self.span::<W>(z, 0, stop))
    }

    /// Prepare a base once, using every start on both alignments.
    #[inline]
    pub fn draft<'m, 's, const W: usize>(&'m self, text: &'s str) -> Draft<'m, 's, W> {
        Draft {
            model: self,
            text,
            score: self.affected::<W>(Edges::around::<W>(&[], &[]), text.as_bytes()),
        }
    }
}

#[derive(Clone, Copy)]
struct Edges {
    head: u64,
    tail: u64,
    skip: usize,
    stop: usize,
}

impl Edges {
    #[inline(always)]
    fn around<const W: usize>(prefix: &[u8], suffix: &[u8]) -> Self {
        let left = if W == 6 { 2 } else { 1 };
        let right = W - 1 - left;
        Self {
            head: Delta::flank::<W, true>(prefix),
            tail: Delta::flank::<W, false>(suffix),
            skip: right.saturating_sub(prefix.len()),
            stop: right + left.min(suffix.len()),
        }
    }
}

impl<'m, const W: usize> Draft<'m, '_, W> {
    /// Count the original, unmodified input.
    #[inline]
    pub fn tokens(&self) -> u64 {
        rounded(self.score, self.text.len())
    }

    /// Prepare a replacement site for repeated suggestions. Reject bad
    /// UTF-8 boundaries and reversed ranges. No bytes are removed.
    #[inline]
    pub fn slot(&self, range: Range<usize>) -> Option<Slot<'m, W>> {
        let removed = self.text.get(range.clone())?;
        let bytes = self.text.len() - removed.len();
        let b = self.text.as_bytes();
        let edges = Edges::around::<W>(&b[..range.start], &b[range.end..]);
        let old = self.model.affected::<W>(edges, removed.as_bytes());
        Some(Slot {
            model: self.model,
            edges,
            bytes,
            score: self.score - old,
        })
    }

    /// Price one proposed edit without changing the source. Only the
    /// removed and added parts and their immediate neighbors contribute
    /// to the difference, even for an odd-length edit at the beginning.
    #[inline]
    pub fn preview(&self, range: Range<usize>, replacement: &str) -> Option<u64> {
        self.slot(range)?.tokens(replacement)
    }
}

impl<const W: usize> Slot<'_, W> {
    /// Price a candidate using only the retained context and insertion.
    #[inline]
    pub fn tokens(&self, replacement: &str) -> Option<u64> {
        let len = self.bytes.checked_add(replacement.len())?;
        let new = self.model.affected::<W>(self.edges, replacement.as_bytes());
        Some(rounded(self.score + new, len))
    }
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::super::{FOUR, SIX};
    use super::*;
    use std::{format, vec};

    fn literal<const W: usize>(m: &Delta<'_>, s: &str) -> i128 {
        let left = if W == 6 { 2 } else { 1 };
        let mut total = 0;
        for i in 0..s.len() {
            let mut x = [255; 8];
            for (j, v) in x.iter_mut().take(W).enumerate() {
                if let Some(b) = s.as_bytes().get((i + j).wrapping_sub(left)) {
                    *v = *b;
                }
            }
            total += i128::from(m.rate::<W>(u64::from_le_bytes(x)));
        }
        total
    }

    fn replacements<const W: usize>(m: &Delta<'_>) {
        for text in [
            "",
            "x",
            "ab",
            "abc",
            "aπ",
            "😀",
            "🤔換字🪴",
            "ab 🇱🇹es語xyz漢字0123456",
            "a test string that has enough room on each side",
        ] {
            let d = m.draft::<W>(text);
            assert_eq!(d.score, literal::<W>(m, text));
            assert_eq!(d.preview(0..text.len(), ""), Some(0));
            assert_eq!(d.preview(0..text.len() + 1, "a"), None);
            for a in 0..=text.len() {
                for b in 0..=text.len() {
                    if text.get(a..b).is_none() {
                        assert_eq!(d.preview(a..b, "x"), None);
                        continue;
                    }
                    let slot = d.slot(a..b).unwrap();
                    for v in [
                        "",
                        "y",
                        "ö",
                        "字",
                        "🧫",
                        "z0zzz",
                        "hello!",
                        "a longer insert with a 🚲 in it",
                    ] {
                        let joined = format!("{}{}{}", &text[..a], v, &text[b..]);
                        let full = m.draft::<W>(&joined);
                        assert_eq!(full.score, literal::<W>(m, &joined));
                        let edges =
                            Edges::around::<W>(&text.as_bytes()[..a], &text.as_bytes()[b..]);
                        let change = m.affected::<W>(edges, v.as_bytes())
                            - m.affected::<W>(edges, &text.as_bytes()[a..b]);
                        assert_eq!(d.score + change, full.score, "width {W}, {a}..{b}, {v}");
                        assert_eq!(d.preview(a..b, v), Some(full.tokens()));
                        assert_eq!(slot.tokens(v), Some(full.tokens()));
                    }
                }
            }
        }
    }

    #[test]
    fn every_center_changes_at_most_once() {
        let mut bytes = vec![0; TRI + FOUR];
        for (j, b) in bytes.iter_mut().enumerate() {
            *b = ((j as u32).wrapping_mul(0x9e3779b9) >> 24) as u8;
        }
        let other = vec![53; SIX * 2];
        let model = Delta::new(&bytes, &other);
        replacements::<3>(&model);
        replacements::<4>(&model);
        replacements::<6>(&model);
    }

    #[test]
    fn round_once_including_the_missing_start() {
        assert_eq!(rounded(0, 0), 0);
        assert_eq!(rounded(64, 1), 1);
        assert_eq!(rounded(127, 6), 1);
        assert_eq!(rounded(128, 6), 2);
        assert_eq!(rounded(-500, 3), 1);
        assert_eq!(rounded(1400, 9), 9);
    }
}
