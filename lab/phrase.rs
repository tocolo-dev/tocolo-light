//! Estimate savings from disjoint phrases in short, Han-rich text.
//! A missing or displaced entry has no influence on a lookup.
use super::super::guard::Guard;
use super::{FIRST, Rates, han, kana};

/// 15 bits per Han code point, reserving zero for a gap.
pub const MASK: u64 = (1 << 60) - 1;
/// One 64-bit entry per slot with a full verification key.
pub const SIZE: usize = 1 << 17;
/// Contextual costs for three punctuation ranges.
pub const MARKS: usize = 112 + 64 + 96;
/// The previous twelve features plus three savings and a punctuation adjustment.
pub const DIM: usize = 16;
const Q: i64 = 4096;

#[inline]
fn mark(c: char) -> Option<usize> {
    match c as usize {
        x @ 0x2000..=0x206f => Some(x - 0x2000),
        x @ 0x3000..=0x303f => Some(112 + x - 0x3000),
        x @ 0xff01..=0xff60 => Some(176 + x - 0xff01),
        _ => None,
    }
}

/// The dictionary is distilled from word fragments in calibration only.
pub struct Book<'a> {
    rates: Rates<'a>,
    marks: &'a [u8; MARKS],
    words: &'a [[u8; 8]; SIZE],
}

/// The input to one quantized regression. Kept on the stack.
#[derive(Clone, Copy, Default, Debug, PartialEq)]
pub struct Features {
    /// Additive counts and discounts for this string.
    pub x: [i32; DIM],
    /// A repeated scalar run long enough to price separately.
    pub repeated: bool,
}

impl Features {
    /// Require at least two Han characters and 75 percent byte coverage.
    pub fn eligible(&self, n: usize) -> bool {
        self.x[0] >= 2 && 4 * (self.x[0] as usize) >= n
    }
}

impl<'a> Book<'a> {
    /// Attach fixed-size calibrated byte tables for one family.
    pub fn new(rates: Rates<'a>, data: &'a [u8]) -> Self {
        assert_eq!(data.len(), MARKS + SIZE * 8);
        let (marks, words) = data.split_at(MARKS);
        Self {
            rates,
            marks: marks.try_into().unwrap(),
            words: words.as_chunks::<8>().0.try_into().unwrap(),
        }
    }

    #[inline(always)]
    fn reward<const N: usize>(&self, suffix: u64) -> i32 {
        let key = suffix & ((1u64 << (15 * N)) - 1);
        if key >> (15 * (N - 1)) == 0 {
            return 0;
        }
        let index = (key.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 47) as usize;
        let word = u64::from_le_bytes(self.words[index]);
        i32::from(word & MASK == key) * (word >> 60) as i32
    }

    /// Find the largest saving using disjoint intervals of at most N
    /// characters. A match can displace an earlier, weaker match. Only
    /// the best totals at the last four positions need to stay live.
    pub fn features<const N: usize>(&self, s: &str) -> Option<Features> {
        const {
            assert!(matches!(N, 2..=4));
        }
        assert!(s.len() <= 4096);
        let mut f = Features::default();
        let x = &mut f.x;
        let (mut prev, mut edge, mut occupied, mut start) = (0, 0, 0, 1);
        let mut suffix = 0u64;
        let mut history = [[0i32; 4]; 3];
        let mut last = None;
        let mut count = 0;
        for c in s.chars() {
            count = if last == Some(c) { count + 1 } else { 1 };
            last = Some(c);
            f.repeated |= count >= 4;
            if han(c) {
                let cp = c as usize - FIRST;
                let price = u16::from_le_bytes(self.rates.singles[cp]);
                let index = (prev << 12) | (price as usize & 4095);
                let bit = i32::from(self.rates.pairs[index >> 3] >> (index & 7) & 1);
                x[0] += 1;
                x[1] += i32::from(price >> 12);
                x[2] += bit;
                occupied = bit & (1 - occupied);
                x[3] += occupied;
                x[4] += edge & bit;
                x[5] += start;
                start = 0;
                edge = bit;
                prev = index & 4095;
                suffix = ((suffix << 15) | (cp as u64 + 1)) & MASK;
                let two = bit.max(self.reward::<2>(suffix));
                let three = if N >= 3 { self.reward::<3>(suffix) } else { 0 };
                let four = if N == 4 { self.reward::<4>(suffix) } else { 0 };
                for (i, h) in history[..N - 1].iter_mut().enumerate() {
                    let mut best = h[0].max(h[1] + two);
                    if i >= 1 {
                        best = best.max(h[2] + three);
                    }
                    if i >= 2 {
                        best = best.max(h[3] + four);
                    }
                    *h = [best, h[0], h[1], h[2]];
                }
            } else {
                if kana(c) {
                    return None;
                }
                prev = 0;
                edge = 0;
                occupied = 0;
                start = 1;
                suffix = 0;
                for h in &mut history[..N - 1] {
                    *h = [h[0]; 4];
                }
                let slot = match c {
                    'a'..='z' | 'A'..='Z' => 6,
                    '0'..='9' => 7,
                    ' ' | '\n' | '\r' | '\t' => 8,
                    '\0'..='\x7f' => 9,
                    '\u{3000}'..='\u{303f}' | '\u{ff01}'..='\u{ff60}' => 10,
                    _ => 11,
                };
                x[slot] += 1;
                if let Some(j) = mark(c) {
                    x[15] += i32::from(self.marks[j] as i8);
                }
            }
        }
        let mut smaller = x[3];
        for (i, h) in history[..N - 1].iter().enumerate() {
            x[12 + i] = h[0] - smaller;
            smaller = h[0];
        }
        Some(f)
    }
}

/// Reuse the existing mixed-script fallbacks with optional short word discounts.
pub struct Trial<'a> {
    old: Guard<'a>,
    book: Book<'a>,
    line: [[i16; DIM + 1]; 3],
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
        .any(|i| han(s[s.floor_char_boundary(i)..].chars().next().unwrap()))
}

fn split(s: &str, plain: impl Fn(&str) -> u64, run: impl Fn(&str) -> u64) -> u64 {
    let mut tail = 0;
    let mut begin = 0;
    let mut previous = None;
    let mut repeats = 0;
    let mut total = 0;
    for (i, c) in s
        .char_indices()
        .map(|(i, c)| (i, Some(c)))
        .chain(core::iter::once((s.len(), None)))
    {
        if previous == c {
            repeats += 1;
            continue;
        }
        if repeats >= 4 {
            if tail < begin {
                total += plain(&s[tail..begin]);
            }
            total += run(&s[begin..i]);
            tail = i;
        }
        begin = i;
        previous = c;
        repeats = 1;
    }
    if tail < s.len() {
        total += plain(&s[tail..]);
    }
    total
}

impl<'a> Trial<'a> {
    /// All configurations share the original character and byte scores.
    pub fn new(old: Guard<'a>, data: &'a [u8], weights: &[u8]) -> Self {
        assert_eq!(weights.len(), 3 * (DIM + 1) * 2);
        let mut line = [[0; DIM + 1]; 3];
        for (v, raw) in line.iter_mut().flatten().zip(weights.as_chunks::<2>().0) {
            *v = i16::from_le_bytes(*raw);
        }
        Self {
            book: Book::new(old.rates, data),
            old,
            line,
        }
    }

    /// Original Selective and script-specific controls.
    pub fn prior(&self) -> &Guard<'a> {
        &self.old
    }

    #[inline]
    fn price<const N: usize>(&self, f: &Features, n: usize) -> u64 {
        let theta = &self.line[N - 2];
        let mut sum = i64::from(theta[DIM]);
        for (&x, &w) in f.x.iter().zip(theta) {
            sum += i64::from(x) * i64::from(w);
        }
        ((sum + Q / 2) >> 12).clamp(1, n as i64) as u64
    }

    #[inline]
    fn piece<const N: usize>(&self, s: &str) -> u64 {
        if s.len() >= 6
            && let Some(f) = self.book.features::<N>(s)
            && f.eligible(s.len())
        {
            self.price::<N>(&f, s.len())
        } else {
            self.old.policy.dense(s)
        }
    }

    /// Return a bounded raw text estimate. Beyond CAP the earlier
    /// adaptive method is unchanged. No recursion through the dispatcher.
    pub fn tokens<const N: usize, const CAP: usize, const SPLIT: bool>(&self, s: &str) -> u64 {
        const {
            assert!(matches!(CAP, 128 | 512 | 4096));
        }
        let n = s.len();
        if n <= CAP
            && probe(s)
            && let Some(f) = self.book.features::<N>(s)
        {
            if SPLIT && f.repeated && f.x[0] >= 2 {
                return split(s, |p| self.piece::<N>(p), |p| self.old.policy.dense(p));
            }
            if f.eligible(n) {
                return self.price::<N>(&f, n);
            }
        }
        self.old.adaptive(s)
    }
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::super::{BITS, SYMBOLS};
    use super::*;
    use std::{vec, vec::Vec};

    fn add(bytes: &mut [u8], s: &str, cost: u64) {
        let key = s
            .chars()
            .fold(0_u64, |a, c| (a << 15) | (c as u64 - FIRST as u64 + 1));
        let p = MARKS + 8 * (key.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 47) as usize;
        assert_eq!(&bytes[p..p + 8], &[0u8; 8]);
        bytes[p..p + 8].copy_from_slice(&((cost << 60) | key).to_le_bytes());
    }

    #[test]
    fn discounts_must_be_disjoint() {
        let chars = vec![0; SYMBOLS * 2 + BITS];
        let mut data = vec![0; MARKS + SIZE * 8];
        add(&mut data, "故事", 1);
        add(&mut data, "事物", 1);
        add(&mut data, "物体", 1);
        add(&mut data, "故事物", 2);
        add(&mut data, "故事物体", 3);
        let book = Book::new(Rates::new(&chars), &data);
        let x = |s| book.features::<4>(s).unwrap().x;
        assert_eq!(&x("故事物")[12..15], &[1, 1, 0]);
        assert_eq!(&x("故事物体")[12..15], &[2, 0, 1]);
        assert_eq!(&x("故事。物体")[12..15], &[2, 0, 0]);
        assert_eq!(&x("故事物体。故事物")[12..15], &[3, 1, 1]);
        assert_eq!(&x("事故")[12..15], &[0, 0, 0]);
        assert!(book.features::<4>("物語です").is_none());
        assert!(!book.features::<2>("物物物").unwrap().repeated);
        assert!(book.features::<3>("物物物物").unwrap().repeated);
    }

    #[test]
    fn displace_the_smaller_discount() {
        let chars = vec![0; SYMBOLS * 2 + BITS];
        let mut data = vec![0; MARKS + SIZE * 8];
        add(&mut data, "世界", 1);
        add(&mut data, "界面", 2);
        let b = Book::new(Rates::new(&chars), &data);
        assert_eq!(b.features::<2>("世界面").unwrap().x[12], 2);
        assert_eq!(b.features::<2>("世界界面").unwrap().x[12], 3);
        // An unrelated key in the same slot must be ignored.
        let key = "界面"
            .chars()
            .fold(0_u64, |a, c| (a << 15) | (c as u64 - FIRST as u64 + 1));
        let p = MARKS + 8 * (key.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 47) as usize;
        data[p] ^= 1;
        let b = Book::new(Rates::new(&chars), &data);
        assert_eq!(b.features::<2>("世界面").unwrap().x[12], 1);
    }

    #[test]
    fn runs_are_whole_and_without_overlap() {
        use core::cell::RefCell;
        let s = "一二----三四🌱🌱🌱🌱五六一一一一";
        let seen = RefCell::new(Vec::new());
        let count = split(
            s,
            |p| {
                seen.borrow_mut().push((p.len(), false));
                1
            },
            |p| {
                seen.borrow_mut().push((p.len(), true));
                2
            },
        );
        assert_eq!(count, 9);
        assert_eq!(
            *seen.borrow(),
            vec![
                (6, false),
                (4, true),
                (6, false),
                (16, true),
                (6, false),
                (12, true)
            ]
        );
        assert_eq!(split("", |_| panic!(), |_| panic!()), 0);
        assert!(!probe(""));
        assert!(probe("你好"));
        assert!(!probe("hi there"));
        assert!(probe("🦉你好🌱"));
        assert_eq!(mark('。'), Some(114));
        assert_eq!(mark('\u{ff60}'), Some(MARKS - 1));
    }
}
