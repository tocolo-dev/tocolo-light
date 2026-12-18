//! One sparse row per ending character. A matching pair can have
//! multiple longer forms. Check the entire prefix before applying a saving.

/// Number of scalar positions in the table of BMP characters.
pub const SIZE: usize = 1 << 16;
const CODE: u64 = 0x7fff;
const SCRIPT: u64 = 1 << 15;
const SPACE: u64 = 1 << 16;

#[inline]
fn script(c: char) -> bool {
    matches!(c, '\u{4e00}'..='\u{9fff}' | '\u{3040}'..='\u{30ff}' | '\u{31f0}'..='\u{31ff}'
        | '\u{ff65}'..='\u{ff9f}' | '\u{ac00}'..='\u{d7a3}')
}

#[inline]
fn probe(s: &str) -> bool {
    let n = s.len();
    if n < 6 {
        return false;
    }
    let b = s.as_bytes();
    if (b[0] | b[n / 2] | b[n - 1]).is_ascii() {
        return false;
    }
    [0, n / 2, n - 1]
        .into_iter()
        .any(|j| script(s[s.floor_char_boundary(j)..].chars().next().unwrap()))
}

/// Read-only tables. Each code selects one precomputed row displacement.
/// Valid characters have 15-bit codes starting at 1. Zero breaks a run.
pub struct Lexicon<'a> {
    chars: &'a [u64; SIZE],
    pairs: &'a [[u8; 8]],
    extra: &'a [[u8; 16]],
    initial: i32,
}

struct History {
    prev: u64,
    older: u128,
    best: [i32; 16],
    last: i32,
    penultimate: i32,
    pos: usize,
}

impl History {
    const fn new() -> Self {
        Self {
            prev: 0,
            older: 0,
            best: [0; 16],
            last: 0,
            penultimate: 0,
            pos: 16,
        }
    }

    #[inline(always)]
    fn gap(&mut self) {
        self.prev = 0;
        self.older = 0;
    }
}

impl<'a> Lexicon<'a> {
    /// Expand the scalar information into caller-owned memory once.
    /// The tables are local build products checked before measurement.
    pub fn new(codes: &[u8], costs: &[u8], packed: &'a [u8], chars: &'a mut [u64; SIZE]) -> Self {
        let (&initial, prices) = costs.split_first().unwrap();
        assert_eq!(codes.len(), prices.len() * 2);
        assert!(prices.len() <= CODE as usize && initial <= 1);
        let (length, packed) = packed.split_at(4);
        let count = u32::from_le_bytes(length.try_into().unwrap()) as usize;
        assert!(count.is_power_of_two() && (32768..=1 << 22).contains(&count));
        let (shifts, packed) = packed.split_at(4 * prices.len());
        let (main, extra) = packed.split_at(8 * count);
        assert!(extra.len().is_multiple_of(16));
        chars.fill(0);
        for (j, ((raw, shift), cost)) in codes
            .as_chunks::<2>()
            .0
            .iter()
            .zip(shifts.as_chunks::<4>().0)
            .zip(prices)
            .enumerate()
        {
            let pos = usize::from(u16::from_le_bytes(*raw));
            let c = char::from_u32(pos as u32).unwrap();
            assert_eq!(chars[pos], 0);
            let start = u32::from_le_bytes(*shift);
            assert!((start as usize) < count && *cost <= 8);
            chars[pos] = (j as u64 + 1)
                | (u64::from(script(c)) * SCRIPT)
                | (u64::from(c == ' ') * SPACE)
                | (u64::from(*cost) << 24)
                | (u64::from(start) << 32);
        }
        Self {
            chars,
            pairs: main.as_chunks::<8>().0,
            extra: extra.as_chunks::<16>().0,
            initial: i32::from(initial),
        }
    }

    #[inline(always)]
    fn pair(&self, row: u64, prev: u64) -> u64 {
        // Positions for the valid preceding IDs of this row are
        // collision-free by construction. A hit on another row is a miss.
        let i = ((row >> 32) as usize + prev as usize) & (self.pairs.len() - 1);
        let slot = u64::from_le_bytes(self.pairs[i]);
        if slot & 0xffff == row & CODE { slot } else { 0 }
    }

    #[inline(always)]
    fn extend<const WIDTH: usize>(
        &self,
        slot: u64,
        older: u128,
        pos: usize,
        best: &[i32; 16],
        mut value: i32,
    ) -> i32 {
        let first = ((slot >> 32) & 65535) as usize;
        let count = ((slot >> 20) & 4095) as usize;
        // Prefixes are sorted by length. Three through ten scalars
        // leave one to eight codes preceding the common final pair.
        for &raw in &self.extra[first..first + count] {
            let item = u128::from_le_bytes(raw);
            let n = ((item >> 120) & 7) as usize + 3;
            if n > WIDTH {
                break;
            }
            let mask = (1u128 << (15 * (n - 2))) - 1;
            if (item ^ older) & mask == 0 {
                value = value.max(best[(pos - n) & 15] + (item >> 123) as i32);
            }
        }
        value
    }

    #[inline(always)]
    fn step<const WIDTH: usize, const FILTER: bool>(&self, h: &mut History, row: u64) {
        h.pos += 1;
        let slot = self.pair(row, h.prev);
        let mut value = h.last.max(h.penultimate + ((slot >> 16) & 15) as i32);
        if WIDTH > 2 {
            let look = if FILTER {
                slot & (1u64 << (48 + (h.older as u32 & 15))) != 0
            } else {
                (slot >> 20) & 4095 != 0
            };
            if look {
                value = self.extend::<WIDTH>(slot, h.older, h.pos, &h.best, value);
            }
            h.best[h.pos & 15] = value;
            h.older = (h.older << 15) | u128::from(h.prev);
        }
        h.prev = row & CODE;
        h.penultimate = h.last;
        h.last = value;
    }

    #[inline]
    fn triples(&self, s: &str) -> Option<u64> {
        let (items, rest) = s.as_bytes().as_chunks::<3>();
        if !rest.is_empty() || !probe(s) {
            return None;
        }
        let mut history = History::new();
        let mut price = self.initial;
        let mut chars = 0;
        let mut run = 0;
        for &[a, b, c] in items {
            // s is valid UTF-8. Each successful check therefore advances
            // from one character boundary to the next.
            if a >> 4 != 14 {
                return None;
            }
            let code = ((a as usize & 15) << 12) | ((b as usize & 63) << 6) | (c as usize & 63);
            let row = self.chars[code];
            if row == 0 {
                return None;
            }
            run = if row & CODE == history.prev {
                run + 1
            } else {
                1
            };
            if run >= 4 {
                return None;
            }
            chars += usize::from(row & SCRIPT != 0);
            price += ((row >> 24) & 255) as i32;
            self.step::<10, true>(&mut history, row);
        }
        (chars >= 2).then(|| (price - history.last).clamp(1, s.len() as i32) as u64)
    }

    /// Try a fixed-width pass when every character occupies three
    /// bytes. The normal route decides any input the pass rejects.
    #[inline]
    pub fn specialized(&self, s: &str, ordinary: impl Fn(&str) -> u64) -> Option<u64> {
        if (6..=4096).contains(&s.len())
            && let Some(v) = self.triples(s)
        {
            return Some(v);
        }
        self.estimate::<10, true, true, 4096>(s, ordinary)
    }

    /// Return None for inputs better left to the ordinary byte scorer.
    /// WIDTH selects maximum phrase length. FILTER checks the preceding
    /// code's low four bits before walking a list. ANCHOR charges a
    /// tokenizer's initial prefix once across all fragments.
    #[inline]
    pub fn estimate<
        const WIDTH: usize,
        const FILTER: bool,
        const ANCHOR: bool,
        const CAP: usize,
    >(
        &self,
        s: &str,
        ordinary: impl Fn(&str) -> u64,
    ) -> Option<u64> {
        self.scan::<WIDTH, FILTER, ANCHOR, CAP, false, false>(s, ordinary)
    }

    /// Join a space to the following byte-scored fragment when there
    /// is one. WIDE also permits more uncovered text and checks two
    /// more positions. The optional three-byte shortcut is exact.
    #[inline]
    pub fn mixed<const WIDE: bool, const TRIPLES: bool>(
        &self,
        s: &str,
        ordinary: impl Fn(&str) -> u64,
    ) -> Option<u64> {
        if TRIPLES
            && (6..=4096).contains(&s.len())
            && let Some(v) = self.triples(s)
        {
            return Some(v);
        }
        self.scan::<10, true, true, 4096, true, WIDE>(s, ordinary)
    }

    #[inline]
    fn scan<
        const WIDTH: usize,
        const FILTER: bool,
        const ANCHOR: bool,
        const CAP: usize,
        const JOIN: bool,
        const WIDE: bool,
    >(
        &self,
        s: &str,
        ordinary: impl Fn(&str) -> u64,
    ) -> Option<u64> {
        const {
            assert!(matches!(WIDTH, 2 | 4 | 10) && matches!(CAP, 512 | 4096));
        }
        if s.len() > CAP || s.len() < 6 {
            return None;
        }
        let extra = || {
            WIDE && [s.len() / 4, 3 * s.len() / 4].into_iter().any(|j| {
                !s.as_bytes()[j].is_ascii()
                    && script(s[s.floor_char_boundary(j)..].chars().next().unwrap())
            })
        };
        if !probe(s) && !extra() {
            return None;
        }
        let initial = if ANCHOR { self.initial } else { 0 };
        let gap = |t: &str| {
            if JOIN {
                ordinary(t) as i32
            } else {
                (ordinary(t) as i32 - initial).max(0)
            }
        };
        let mut price = initial;
        let mut history = History::new();
        let mut chars = 0;
        let mut covered = 0;
        let mut spaces = 0;
        let mut end = 0;
        let mut prior = None;
        let mut count = 0;
        for (offset, c) in s.char_indices() {
            count = if prior == Some(c) { count + 1 } else { 1 };
            prior = Some(c);
            if count >= 4 {
                return None;
            }
            let row = self.chars.get(c as usize).copied().unwrap_or(0);
            let space = usize::from(row & SPACE != 0);
            spaces += space;
            if row == 0
                || (JOIN
                    && space != 0
                    && s[offset + 1..]
                        .chars()
                        .next()
                        .is_some_and(|d| self.chars.get(d as usize).copied().unwrap_or(0) == 0))
            {
                history.gap();
                continue;
            }
            if offset > end {
                price += gap(&s[end..offset]);
            }
            end = offset + c.len_utf8();
            chars += usize::from(row & SCRIPT != 0);
            covered += c.len_utf8() - space;
            price += ((row >> 24) & 255) as i32;

            self.step::<WIDTH, FILTER>(&mut history, row);
        }
        let need = if WIDE { 2 } else { 3 };
        if chars < 2 || 4 * covered < need * (s.len() - spaces) || spaces * 2 > s.len() {
            return None;
        }
        if end < s.len() {
            price += gap(&s[end..]);
        }
        Some((price - history.last).clamp(1, s.len() as i32) as u64)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    extern crate std;
    use std::{vec, vec::Vec};

    #[test]
    fn suffix_filter_exact_prefix_disjoint_spans_and_initial_price() {
        // A single table stores two discounts with the same ending.
        let alphabet = "一二三四五六七八九十한국";
        let symbols = alphabet
            .encode_utf16()
            .flat_map(u16::to_le_bytes)
            .collect::<Vec<_>>();
        let mut shifts = [0u32; 12];
        shifts[9] = 32766;
        let mut slots = vec![0u64; 32768];
        let mut packed = 32768u32.to_le_bytes().to_vec();
        for d in shifts {
            packed.extend(d.to_le_bytes());
        }
        slots[7] = 10 | (1 << 16) | (2 << 20) | (1 << 56);
        slots[11] = 12 | (1 << 16);
        packed.extend(slots.into_iter().flat_map(u64::to_le_bytes));
        let prefix = (1u128..=8).fold(0, |k, x| (k << 15) | x);
        let triple = 8u128 | (2 << 123);
        let whole = prefix | (7 << 120) | (9 << 123);
        packed.extend(triple.to_le_bytes());
        packed.extend(whole.to_le_bytes());
        let mut buf = vec![0; SIZE];
        let table = Lexicon::new(
            &symbols,
            &[1; 13],
            &packed,
            buf.as_mut_slice().try_into().unwrap(),
        );
        let price = |s: &str| (s.chars().count() + 1) as u64;
        let score = |s: &str| {
            let v = table.estimate::<10, true, true, 4096>(s, price);
            assert_eq!(v, table.specialized(s, price));
            assert_eq!(
                table.mixed::<true, true>(s, price),
                table.mixed::<true, false>(s, price)
            );
            assert_eq!(v, table.estimate::<10, false, true, 4096>(s, price));
            v
        };
        assert_eq!(score("九十"), Some(2));
        assert_eq!(score("一八九十"), Some(3));
        assert_eq!(score("一二三四五六七八九十"), Some(2));
        assert_eq!(score("一二三四五六七八九十한국"), Some(3));
        assert_eq!(
            score("一二三四五六七八九十한국一二三四五六七八九十"),
            Some(4)
        );
        assert_eq!(score("一二三四五六七八a九十"), Some(11));
        assert_eq!(score("一二三四五六七八九a十"), Some(12));
        assert_eq!(score("一二三四五六七八十九"), Some(11));
        // Pair slots of another row and the zero predecessor never match.
        assert_eq!(score("七一"), Some(3));
        assert_eq!(score("한十"), Some(3));
        assert_eq!(score("한국"), Some(2));
        assert_eq!(score("一一一一"), None);
        assert_eq!(score("三四overlap"), None);
        assert_eq!(score("🎐一二"), None);
        assert_eq!(score(""), None);
        assert_eq!(
            table.estimate::<2, true, false, 512>("八九十", price),
            Some(2)
        );
        assert_eq!(
            table.estimate::<4, true, false, 512>("一二三四五六七八九十", price),
            Some(8)
        );
    }
}
