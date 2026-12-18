//! A single character and phrase score for Han and kana. Count whole
//! characters, then keep only the largest non-overlapping discounts.
//! There is no fitted linear combination and no dense pair matrix.
const KEY: u64 = (1 << 60) - 1;
const ID: u64 = (1 << 15) - 1;
const SCRIPT: u32 = 1 << 15;
const KANA: u32 = 1 << 16;
/// The cache is shared by all table sizes for an initialized estimator.
pub const CACHE: usize = 65536;

#[inline]
fn script(c: char) -> bool {
    matches!(c,'\u{4e00}'..='\u{9fff}'|'\u{3040}'..='\u{30ff}'|'\u{31f0}'..='\u{31ff}'|'\u{ff65}'..='\u{ff9f}')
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

/// Expand compact, fixed single prices outside the counting path.
pub fn prepare(codes: &[u8], prices: &[u8], out: &mut [u32; CACHE]) {
    assert_eq!(codes.len(), prices.len() * 2);
    assert!(prices.len() < 32768);
    out.fill(0);
    for (i, (&code, &cost)) in codes.as_chunks::<2>().0.iter().zip(prices).enumerate() {
        let pos = usize::from(u16::from_le_bytes(code));
        let c = char::from_u32(pos as u32).unwrap();
        let is_script = script(c);
        let kana = is_script && !matches!(c, '\u{4e00}'..='\u{9fff}');
        assert_eq!(out[pos], 0);
        out[pos] = (i as u32 + 1)
            | (u32::from(is_script) * SCRIPT)
            | (u32::from(kana) * KANA)
            | (u32::from(cost) << 24);
    }
}

/// One exact-key dictionary and the active family's character costs.
pub struct Phrases<'a, const BITS: usize> {
    chars: &'a [u32; CACHE],
    grams: &'a [[u8; 8]],
}

impl<'a, const BITS: usize> Phrases<'a, BITS> {
    /// Borrow immutable tables, with no lifetime or ownership transfer.
    pub fn new(chars: &'a [u32; CACHE], data: &'a [u8]) -> Self {
        const {
            assert!(matches!(BITS, 15 | 17));
        }
        assert_eq!(data.len(), 8 << BITS);
        Self {
            chars,
            grams: data.as_chunks::<8>().0,
        }
    }

    #[inline(always)]
    fn price<const WIDTH: usize>(&self, k: u64) -> i32 {
        let key = k & ((1u64 << (15 * WIDTH)) - 1);
        if key >> (15 * (WIDTH - 1)) == 0 {
            return 0;
        }
        let idx = (key.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> (64 - BITS)) as usize;
        let row = u64::from_le_bytes(self.grams[idx]);
        i32::from(row & KEY == key) * (row >> 60) as i32
    }

    /// Return a count only on short inputs with at least two Han or
    /// kana scalars. The optional mixed form prices uncovered spans
    /// separately with the supplied byte scorer.
    #[inline]
    pub fn estimate<
        const WIDTH: usize,
        const CAP: usize,
        const MIXED: bool,
        const REQUIRE_KANA: bool,
    >(
        &self,
        s: &str,
        ordinary: impl Fn(&str) -> u64,
    ) -> Option<u64> {
        const {
            assert!(matches!(WIDTH, 1..=4) && matches!(CAP, 512 | 4096));
        }
        if s.len() > CAP || !probe(s) {
            return None;
        }
        let mut price = 0i32;
        let mut key = 0u64;
        let mut history = [0i32; 4];
        let mut covered = 0;
        let mut chars = 0;
        let mut flags = 0;
        let mut count = 0;
        let mut last = 0;
        let mut last_end = 0;
        for (pos, c) in s.char_indices() {
            let cp = c as u32;
            count = if last == cp { count + 1 } else { 1 };
            last = cp;
            if count >= 4 {
                return None;
            }
            let row = self.chars.get(cp as usize).copied().unwrap_or(0);
            if row == 0 {
                if !MIXED {
                    return None;
                }
                key = 0;
                continue;
            }
            if MIXED && pos > last_end {
                price += ordinary(&s[last_end..pos]) as i32;
            }
            let len = c.len_utf8();
            last_end = pos + len;
            covered += len;
            chars += usize::from(row & SCRIPT != 0);
            flags |= row;
            price += (row >> 24) as i32;
            if WIDTH > 1 {
                key = ((key << 15) | (u64::from(row) & ID)) & KEY;
                let mut best = history[0].max(history[1] + self.price::<2>(key));
                if WIDTH > 2 {
                    best = best.max(history[2] + self.price::<3>(key));
                }
                if WIDTH > 3 {
                    best = best.max(history[3] + self.price::<4>(key));
                }
                history = [best, history[0], history[1], history[2]];
            }
        }
        if chars < 2 || 4 * covered < 3 * s.len() || (REQUIRE_KANA && flags & KANA == 0) {
            return None;
        }
        if MIXED && last_end < s.len() {
            price += ordinary(&s[last_end..]) as i32;
        }
        Some((price - history[0]).clamp(1, s.len() as i32) as u64)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    extern crate std;
    use std::{vec, vec::Vec};
    #[test]
    fn no_crossing_boundaries_or_overlapping_discounts() {
        let mut chars = vec![0; CACHE];
        let letters = "生年月はい。";
        let codes = letters
            .encode_utf16()
            .flat_map(u16::to_le_bytes)
            .collect::<Vec<_>>();
        prepare(
            &codes,
            &[2, 1, 1, 1, 1, 1],
            chars.as_mut_slice().try_into().unwrap(),
        );
        let mut data = vec![0u8; 8 << 15];
        for (word, amount) in [
            ("生年", 1),
            ("年月", 1),
            ("生年月", 2),
            ("月は", 1),
            ("はい", 1),
        ] {
            let k = word.chars().fold(0, |key, c| {
                (key << 15) | (u64::from(chars[c as usize]) & ID)
            });
            let p = (k.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 49) as usize * 8;
            assert_eq!(data[p..p + 8], [0; 8]);
            data[p..p + 8].copy_from_slice(&(k | (amount << 60)).to_le_bytes());
        }
        let score = Phrases::<15>::new(chars.as_slice().try_into().unwrap(), &data);
        let value = |s: &str| score.estimate::<4, 4096, true, false>(s, |t| t.len() as u64);
        assert_eq!(value("生年月"), Some(2));
        assert_eq!(value("生年月はい。"), Some(4));
        assert_eq!(value("生年x月"), Some(4));
        assert_eq!(value("生年x月はい。"), Some(6));
        assert_eq!(value("生年🌲"), None);
        assert_eq!(value("ああああ"), None);
        assert_eq!(value("？"), None);
        assert_eq!(
            score.estimate::<1, 512, false, false>("生年月", |_| 0),
            Some(4)
        );
        assert_eq!(score.estimate::<4, 512, false, true>("生年月", |_| 0), None);
        assert_eq!(
            score.estimate::<4, 512, false, true>("生年月は", |_| 0),
            Some(3)
        );
    }
}
