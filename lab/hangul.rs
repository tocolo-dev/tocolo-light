//! Fast loop for script characters and internal spaces.
//! Any inconclusive case returns to the full, mixed-script scorer.
use super::{CODE, History, Lexicon, SCRIPT, SPACE, decode_three};

impl Lexicon<'_, true> {
    /// A successful path begins with a three-byte script character.
    /// No adjacent symbols are identical, so no repeated run can fire.
    /// Spaces can never exceed half of the input bytes. Six or more
    /// bytes imply at least two three-byte characters. With full
    /// coverage the script probe, price and all gap rules are unchanged.
    #[inline]
    pub fn spaced<const K: usize>(&self, s: &str) -> Option<u64> {
        const { assert!(K <= 3) }
        let mut raw = s.as_bytes();
        // Hangul syllables begin with EA through ED. The full row test
        // below still rejects other characters with those lead bytes.
        if !(6..=4096).contains(&raw.len()) || raw[0].wrapping_sub(0xea) > 3 {
            return None;
        }
        let mut h = History::new();
        let mut price = self.initial;
        let space = self.chars[32];
        if K == 2 || K == 3 {
            while let Some(&[a, b, c]) = raw.first_chunk::<3>() {
                if a >> 4 != 14 {
                    return None;
                }
                let row = self.chars[decode_three(a, b, c)];
                if row & SCRIPT == 0 || (row & CODE) == h.prev {
                    return None;
                }
                price += ((row >> 24) & 255) as i32;
                self.step::<10, true>(&mut h, row);
                raw = &raw[3..];
                if raw.first() == Some(&b' ') {
                    if space & SPACE == 0 {
                        return None;
                    }
                    price += ((space >> 24) & 255) as i32;
                    self.step::<10, true>(&mut h, space);
                    raw = &raw[1..];
                } else if K == 3
                    && let Some(&[d, e, f]) = raw.first_chunk::<3>()
                {
                    // Issue another syllable lookup without another outer
                    // loop iteration. A space can still follow it.
                    if d >> 4 != 14 {
                        return None;
                    }
                    let second = self.chars[decode_three(d, e, f)];
                    if second & SCRIPT == 0 || (second & CODE) == h.prev {
                        return None;
                    }
                    price += ((second >> 24) & 255) as i32;
                    self.step::<10, true>(&mut h, second);
                    raw = &raw[3..];
                    if raw.first() == Some(&b' ') {
                        if space & SPACE == 0 {
                            return None;
                        }
                        price += ((space >> 24) & 255) as i32;
                        self.step::<10, true>(&mut h, space);
                        raw = &raw[1..];
                    }
                }
            }
        } else {
            while let Some(&[a, b, c]) = raw.first_chunk::<3>() {
                let row = if K == 0 {
                    if a == b' ' {
                        raw = &raw[1..];
                        space
                    } else {
                        if a >> 4 != 14 {
                            return None;
                        }
                        raw = &raw[3..];
                        self.chars[decode_three(a, b, c)]
                    }
                } else {
                    let gap = a == b' ';
                    if !(gap | (a >> 4 == 14)) {
                        return None;
                    }
                    let skip = if gap { 1 } else { 3 };
                    let pos = if gap { 32 } else { decode_three(a, b, c) };
                    raw = &raw[skip..];
                    self.chars[pos]
                };
                if row & (SCRIPT | SPACE) == 0 || (row & CODE) == h.prev {
                    return None;
                }
                price += ((row >> 24) & 255) as i32;
                self.step::<10, true>(&mut h, row);
            }
        }
        raw.is_empty()
            .then(|| (price - h.last).clamp(1, s.len() as i32) as u64)
    }

    /// Accept ordinary ASCII fragments, including punctuation after a word.
    /// The sole ASCII entry in this alphabet is the ordinary space. If it
    /// immediately precedes an uncovered character it belongs to that gap.
    /// Reject adjacent spaces so one ASCII span contains at most one
    /// trailing covered symbol. Keep all earlier charges in one accumulator.
    #[inline]
    pub fn with_ascii(&self, s: &str, ordinary: impl Fn(&str) -> u64) -> Option<u64> {
        let bytes = s.as_bytes();
        if !(6..=4096).contains(&bytes.len()) || bytes[0].wrapping_sub(0xea) > 3 {
            return None;
        }
        let space = self.chars[32];
        if space & SPACE == 0 {
            return None;
        }
        let mut price = self.initial;
        let mut h = History::new();
        let mut i = 0;
        let mut count = 0;
        let mut spaces = 0;
        while i < bytes.len() {
            if !bytes[i].is_ascii() {
                let &[a, b, c] = bytes[i..].first_chunk::<3>()?;
                if a >> 4 != 14 {
                    return None;
                }
                let row = self.chars[decode_three(a, b, c)];
                if row & SCRIPT == 0 || row & CODE == h.prev {
                    return None;
                }
                self.step::<10, true>(&mut h, row);
                price += ((row >> 24) & 255) as i32;
                count += 1;
                i += 3;
                continue;
            }
            let begin = i;
            let mut last = None;
            let mut run = 0;
            while i < bytes.len() && bytes[i].is_ascii() {
                let b = bytes[i];
                run = if Some(b) == last { run + 1 } else { 1 };
                if run >= 4 || (run >= 2 && b == b' ') {
                    return None;
                }
                spaces += usize::from(b == b' ');
                last = Some(b);
                i += 1;
            }
            let trailing = last == Some(b' ');
            let end = i - usize::from(trailing);
            if begin < end {
                price += ordinary(&s[begin..end]) as i32;
                h.gap();
            }
            if trailing {
                self.step::<10, true>(&mut h, space);
                price += ((space >> 24) & 255) as i32;
            }
        }
        (count >= 2 && 6 * count >= s.len() - spaces && 2 * spaces <= s.len())
            .then(|| (price - h.last).clamp(1, s.len() as i32) as u64)
    }
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::super::SIZE;
    use super::*;
    use std::{format, vec, vec::Vec};

    #[test]
    fn mixed_width_path_preserves_every_successful_price() {
        let codes = "가나둥知あ "
            .encode_utf16()
            .flat_map(u16::to_le_bytes)
            .collect::<Vec<_>>();
        let mut data = 32768u32.to_le_bytes().to_vec();
        data.resize(4 + codes.len() * 2 + 8 * 32768, 0);
        let mut chars = vec![0; SIZE];
        let v = Lexicon::<true>::new(
            &codes,
            &[1, 2, 3, 2, 1, 2, 0],
            &data,
            chars.as_mut_slice().try_into().unwrap(),
        );
        let ordinary = |t: &str| t.len() as u64;
        let pieces = [
            "가",
            "나",
            "둥",
            "知",
            "あ",
            " ",
            " ",
            "z",
            "π",
            "🚗",
            "0",
            "aaaa",
            "가가가가",
            "나  나",
        ];
        for a in pieces {
            for b in pieces {
                for c in pieces {
                    let s = format!("가{a}{b}{c}");
                    let old = v.separated(&s, ordinary);
                    for answer in [
                        v.spaced::<0>(&s),
                        v.spaced::<1>(&s),
                        v.spaced::<2>(&s),
                        v.spaced::<3>(&s),
                        v.with_ascii(&s, ordinary),
                    ] {
                        if answer.is_some() {
                            assert_eq!(answer, old, "{s}")
                        }
                    }
                }
            }
        }
        assert_eq!(v.spaced::<1>("가나 둥"), Some(8));
        assert_eq!(v.spaced::<2>("가나 둥"), Some(8));
        assert_eq!(v.spaced::<3>("가나 둥"), Some(8));
        assert_eq!(v.spaced::<0>("가나"), Some(6));
        assert!(v.spaced::<1>("가나다").is_none());
        assert!(v.spaced::<2>("가 나      ").is_none());
        assert!(v.spaced::<2>(&"가나".repeat(700)).is_none());
        for t in [
            "가나 둥.",
            "가나 A B 둥",
            "가3나 a ",
            "가 나 zzz 둥",
            "가나      둥",
            "가나 xxxx 둥",
            "가나xxxxxxxxxxxxxxx",
        ] {
            let short = v.with_ascii(t, ordinary);
            if short.is_some() {
                assert_eq!(short, v.separated(t, ordinary));
            }
        }
        assert!(v.with_ascii("가나 A B 둥", ordinary).is_some());
        assert!(v.with_ascii("가나 xxxx 둥", ordinary).is_none());
    }
}
