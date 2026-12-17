//! Evaluate the same linear predictor after folding category costs into
//! per-character entries. The builder borrows caller-provided storage.
use super::{BITS, FIELDS, FIRST, Linear, Rates, SCALE, WIDTH, han, kana, likely, offset};

/// One entry for each possible BMP scalar. Other planes share a fallback.
pub const ENTRIES: usize = 1 << 16;
const OTHER: usize = 0xfffd;
const HAN: u32 = 1 << 12;
const KANA: u32 = 1 << 13;
const ID: u32 = HAN - 1;

/// Precomputed character costs and the original table of pair discounts.
pub struct Cached<'a> {
    chars: &'a [u64; ENTRIES],
    pairs: &'a [u8; BITS],
    joint: Linear,
}

#[derive(Default)]
struct Score {
    cost: i64,
    seen: u32,
    han: u32,
    hits: u32,
    disjoint: u32,
    overlaps: u32,
    starts: u32,
    bytes: usize,
}

#[derive(Default)]
struct History {
    prev: u32,
    edge: u32,
    occupied: u32,
}

#[inline(always)]
fn three(a: u8, b: u8, c: u8) -> usize {
    (((a & 15) as usize) << 12) | (((b & 63) as usize) << 6) | ((c & 63) as usize)
}

impl<'a> Cached<'a> {
    /// The upper word stores the signed contribution to the linear sum.
    /// The low half contains a pair index, a Han bit and a rejection bit.
    pub fn new(rates: Rates<'a>, joint: Linear, table: &'a mut [u64; ENTRIES]) -> Self {
        let w = joint.0;
        for (i, entry) in table.iter_mut().enumerate() {
            let c = char::from_u32(i as u32).unwrap_or(char::REPLACEMENT_CHARACTER);
            let (flags, cost) = if han(c) {
                let raw = u16::from_le_bytes(rates.singles[i - FIRST]);
                (
                    HAN | (u32::from(raw) & ID),
                    i32::from(w[0]) + i32::from(w[1]) * i32::from(raw >> 12),
                )
            } else {
                let slot = match c {
                    'a'..='z' | 'A'..='Z' => 6,
                    '0'..='9' => 7,
                    ' ' | '\n' | '\r' | '\t' => 8,
                    '\0'..='\x7f' => 9,
                    '\u{3000}'..='\u{303f}' | '\u{ff01}'..='\u{ff60}' => 10,
                    _ => 11,
                };
                (KANA * u32::from(kana(c)), i32::from(w[slot]))
            };
            *entry = ((cost as u64) << 32) | u64::from(flags);
        }
        Self {
            chars: table,
            pairs: rates.pairs,
            joint,
        }
    }

    #[inline(always)]
    fn add(&self, word: u64, state: &mut History, score: &mut Score) {
        score.cost += (word as i64) >> 32;
        let flags = word as u32;
        let is_han = (flags & HAN) >> 12;
        let index = (((state.prev & ID) << 12) | (flags & ID)) as usize;
        let bit = u32::from(self.pairs[index >> 3] >> (index & 7)) & is_han;
        score.seen |= flags;
        score.han += is_han;
        score.starts += is_han & !(state.prev >> 12);
        score.hits += bit;
        state.occupied = bit & !state.occupied;
        score.disjoint += state.occupied;
        score.overlaps += state.edge & bit;
        state.edge = bit;
        state.prev = flags;
    }

    fn collect<const BLOCKS: bool>(&self, text: &str, score: &mut Score) {
        score.bytes += text.len();
        let mut state = History::default();
        if !BLOCKS {
            for c in text.chars() {
                let word = self.chars.get(c as usize).unwrap_or(&self.chars[OTHER]);
                self.add(*word, &mut state, score);
            }
            return;
        }
        // The slice starts at a valid scalar boundary. If each of the
        // four lead bytes has the form 1110xxxx, advance by 12 bytes.
        // Otherwise process exactly one scalar. Non-ASCII two-byte and
        // four-byte scalars are all in the same "other" category here.
        let mut b = text.as_bytes();
        while !b.is_empty() {
            if b.len() >= 12
                && (b[0] & b[3] & b[6] & b[9]) & 0xe0 == 0xe0
                && (b[0] | b[3] | b[6] | b[9]) & 0x10 == 0
            {
                for i in [0, 3, 6, 9] {
                    let index = three(b[i], b[i + 1], b[i + 2]);
                    self.add(self.chars[index], &mut state, score);
                }
                b = &b[12..];
            } else {
                let (index, n) = match b[0] {
                    x @ 0..=0x7f => (x as usize, 1),
                    0xc2..=0xdf => (OTHER, 2),
                    x @ 0xe0..=0xef => (three(x, b[1], b[2]), 3),
                    _ => (OTHER, 4),
                };
                self.add(self.chars[index], &mut state, score);
                b = &b[n..];
            }
        }
    }

    /// Same selection, sample boundaries and rounding as the scalar control.
    #[inline]
    pub fn tokens<const CAP: usize, const BLOCKS: bool>(&self, text: &str) -> Option<u64> {
        const {
            assert!(matches!(CAP, 512 | 1024 | 2048 | 4096));
        }
        if !likely(text) {
            return None;
        }
        let mut chars = text.chars();
        let first = chars.next().unwrap();
        if han(first) && chars.next() == Some(first) && chars.next() == Some(first) {
            return None;
        }
        let n = text.len();
        let mut score = Score::default();
        if n <= CAP {
            self.collect::<BLOCKS>(text, &mut score);
        } else {
            let count = CAP / WIDTH;
            for i in 0..count {
                let p = WIDTH * i + offset(n - CAP, i, count);
                let start = text.floor_char_boundary(p);
                let stop = text.floor_char_boundary(p + WIDTH);
                self.collect::<BLOCKS>(&text[start..stop], &mut score);
            }
        }
        if score.seen & KANA != 0 || 6 * (score.han as usize) < score.bytes {
            return None;
        }
        let w = self.joint.0;
        let raw = score.cost
            + i64::from(score.hits) * i64::from(w[2])
            + i64::from(score.disjoint) * i64::from(w[3])
            + i64::from(score.overlaps) * i64::from(w[4])
            + i64::from(score.starts) * i64::from(w[5]);
        let scaled = if n == score.bytes {
            i128::from(raw)
        } else {
            i128::from(raw) * n as i128 / score.bytes as i128
        };
        Some(
            ((scaled + i128::from(w[FIELDS]) + i128::from(SCALE / 2)) >> 12).clamp(1, n as i128)
                as u64,
        )
    }
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::super::{SYMBOLS, Sample};
    use super::*;
    use std::{string::String, vec};

    #[test]
    fn fused_costs_match_integer_features() {
        let data: std::vec::Vec<_> = (0..SYMBOLS * 2 + BITS)
            .map(|i| (i as u32).wrapping_mul(0x9e37_79b9).rotate_left(7) as u8)
            .collect();
        let rates = Rates::new(&data);
        // Nonzero costs for every category and both signs. Include
        // unranked characters and nonzero padding rows in this fixture.
        let joint = Linear([
            3400, 30, -80, -1143, 117, -151, 721, 1942, 49, 1632, 3888, 3004, -19,
        ]);
        let mut buffer = vec![0; ENTRIES];
        let cache = Cached::new(rates, joint, buffer.as_mut_slice().try_into().unwrap());
        let mut text = String::new();
        for c in (0..=0xffff)
            .filter_map(char::from_u32)
            .chain(['🍋', '\u{10ffff}'])
        {
            if !kana(c) {
                text.push(c);
            }
        }
        let mut rest = text.as_str();
        while !rest.is_empty() {
            let (s, tail) = rest.split_at(rest.floor_char_boundary(129));
            rest = tail;
            let mut control = Sample::default();
            rates.collect::<true>(s, &mut control).unwrap();
            let f = control.features;
            for grouped in [false, true] {
                let mut t = Score::default();
                if grouped {
                    cache.collect::<true>(s, &mut t);
                } else {
                    cache.collect::<false>(s, &mut t);
                }
                assert_eq!(t.seen & KANA, 0);
                assert_eq!(t.bytes, s.len());
                assert_eq!(t.han, f[0] as u32);
                assert_eq!(t.hits, f[2] as u32);
                assert_eq!(t.disjoint, f[3] as u32);
                assert_eq!(t.overlaps, f[4] as u32);
                assert_eq!(t.starts, f[5] as u32);
                let expected: i64 = (0..2)
                    .chain(6..FIELDS)
                    .map(|i| i64::from(f[i]) * i64::from(joint.0[i]))
                    .sum();
                assert_eq!(t.cost, expected);
            }
        }
        for seed in [
            "一二三四五六七八九十，。？",
            "你好，世界这里有123🎵abcdefgh汉字",
            "繁體中文測試，這是一段文字。另有é、👩🏽、\n、數字123",
            "三三三汉字汉字日本語",
            "春夏秋冬金木水火土天地玄黄日月星辰かな",
            "一二三!四五六七八九十。十一十二十三十四十五",
        ] {
            let t = seed.repeat(700);
            for n in (0..600)
                .chain(2040..2064)
                .chain(4090..4112)
                .chain([t.len()])
            {
                let s = &t[..t.floor_char_boundary(n)];
                let a = rates
                    .sample::<true, 2048>(s)
                    .map(|x| joint.count(x, s.len()));
                let b = rates
                    .sample::<true, 4096>(s)
                    .map(|x| joint.count(x, s.len()));
                assert_eq!(a, cache.tokens::<2048, false>(s));
                assert_eq!(a, cache.tokens::<2048, true>(s));
                assert_eq!(b, cache.tokens::<4096, false>(s));
                assert_eq!(b, cache.tokens::<4096, true>(s));
            }
        }
    }
}
