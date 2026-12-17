//! A private character-based estimate for inputs dominated by Han.
//! Nothing here loads a tokenizer or allocates on the counting path.
use super::offset;

/// First Unicode scalar included in the contiguous price table.
pub const FIRST: usize = 0x4e00;
/// Number of code points in the basic CJK unified ideographs block.
pub const SYMBOLS: usize = 0xa000 - FIRST;
/// Side of the pair matrix, including one row for unranked characters.
pub const SLOTS: usize = 4096;
/// Size of the packed pair matrix in bytes.
pub const BITS: usize = SLOTS * SLOTS / 8;
/// Number of additive observations per sample.
pub const FIELDS: usize = 12;
/// Number of quantization units in a token.
pub const SCALE: i64 = 4096;
const WIDTH: usize = 128;

#[inline]
fn han(c: char) -> bool {
    (c as usize).wrapping_sub(FIRST) < SYMBOLS
}

#[inline]
fn kana(c: char) -> bool {
    matches!(c as u32, 0x3040..=0x30ff | 0x31f0..=0x31ff | 0xff65..=0xff9f)
}

/// Quickly reject ASCII and avoid routing Japanese text by its kanji alone.
/// The scan itself checks for kana and script coverage a second time.
#[inline]
pub fn likely(text: &str) -> bool {
    let b = text.as_bytes();
    let stride = b.len() / 8;
    if stride < 3 || (b[4 * stride] | b[2 * stride] | b[6 * stride]).is_ascii() {
        return false;
    }
    let mut hits = 0;
    for i in 0..8 {
        let pos = text.floor_char_boundary(stride * i + stride / 2);
        let c = text[pos..].chars().next().unwrap();
        hits += usize::from(han(c));
        if kana(c) {
            return false;
        }
    }
    hits >= 5
}

/// Character prices and a Boolean saving for each ordered pair.
#[derive(Clone, Copy)]
pub struct Rates<'a> {
    // Each u16 stores a frequency index (zero for unknown) and a small
    // standalone cost above one. Row and column zero have no discounts.
    singles: &'a [[u8; 2]; SYMBOLS],
    pairs: &'a [u8; BITS],
}

/// Observations from the selected windows of a single string.
#[derive(Default, Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sample {
    /// Additive feature counts for this sample.
    pub features: [i32; FIELDS],
    /// UTF-8 bytes represented by the feature counts.
    pub bytes: usize,
}

/// Quantized token contributions and an intercept.
#[derive(Clone, Copy)]
pub struct Linear([i16; FIELDS + 1]);

impl Linear {
    /// Decode a complete coefficient row in little-endian order.
    pub fn new(bytes: &[u8]) -> Self {
        let raw: &[[u8; 2]; FIELDS + 1] = bytes.as_chunks::<2>().0.try_into().unwrap();
        assert_eq!(bytes.len(), 2 * (FIELDS + 1));
        Self(raw.map(i16::from_le_bytes))
    }

    /// Extrapolate a nonempty sample to the full UTF-8 byte length.
    #[inline]
    pub fn count(&self, sample: Sample, len: usize) -> u64 {
        debug_assert!(sample.bytes > 0 && sample.bytes <= len);
        let mut sum = 0_i64;
        for (x, w) in sample.features.iter().zip(self.0) {
            sum += i64::from(*x) * i64::from(w);
        }
        let add = i64::from(self.0[FIELDS]) + SCALE / 2;
        // All feature counts are bounded by the sampled bytes, which
        // never exceed cap + 3 * (cap / WIDTH). For larger inputs use a
        // wide product before scaling back from sample to document.
        if len > i32::MAX as usize {
            let value = i128::from(sum) * len as i128 / sample.bytes as i128;
            return ((value + i128::from(add)) >> 12).clamp(1, len as i128) as u64;
        }
        if sample.bytes != len {
            sum = sum * len as i64 / sample.bytes as i64;
        }
        ((sum + add) >> 12).clamp(1, len as i64) as u64
    }
}

impl<'a> Rates<'a> {
    /// Borrow the linked table for a single tokenizer family.
    pub fn new(data: &'a [u8]) -> Self {
        let (prices, bits) = data.split_at(SYMBOLS * 2);
        Self {
            singles: prices.as_chunks::<2>().0.try_into().unwrap(),
            pairs: bits.try_into().unwrap(),
        }
    }

    #[inline(always)]
    fn collect<const PAIRS: bool>(&self, s: &str, out: &mut Sample) -> Option<()> {
        let f = &mut out.features;
        let mut prev = 0;
        let mut edge = 0;
        let mut occupied = 0;
        let mut start = 1;
        for c in s.chars() {
            if han(c) {
                let value = u16::from_le_bytes(self.singles[c as usize - FIRST]);
                f[0] += 1;
                f[1] += i32::from(value >> 12);
                if PAIRS {
                    let index = (prev << 12) | (value as usize & 4095);
                    let bit = i32::from(self.pairs[index >> 3] >> (index & 7) & 1);
                    f[2] += bit;
                    // Disjoint pairs from the left and all overlapping
                    // hits convey different information about longer words.
                    occupied = bit & (1 - occupied);
                    f[3] += occupied;
                    f[4] += edge & bit;
                    edge = bit;
                    prev = index & 4095;
                }
                f[5] += start;
                start = 0;
            } else {
                prev = 0;
                edge = 0;
                occupied = 0;
                start = 1;
                let slot = match c {
                    'a'..='z' | 'A'..='Z' => 6,
                    '0'..='9' => 7,
                    ' ' | '\n' | '\r' | '\t' => 8,
                    '\0'..='\x7f' => 9,
                    '\u{3000}'..='\u{303f}' | '\u{ff01}'..='\u{ff60}' => 10,
                    _ if kana(c) => return None,
                    _ => 11,
                };
                f[slot] += 1;
            }
        }
        out.bytes += s.len();
        Some(())
    }

    /// Sample complete scalar values without allocating a character array.
    /// The gap between consecutive sampled windows never includes a
    /// synthetic adjacency. Each window resets pair matching.
    pub fn sample<const PAIRS: bool, const CAP: usize>(&self, s: &str) -> Option<Sample> {
        const {
            assert!(matches!(CAP, 512 | 1024 | 2048 | 4096));
        }
        if !likely(s) {
            return None;
        }
        let n = s.len();
        let mut out = Sample::default();
        let mut chars = s.chars();
        let first = chars.next().unwrap();
        if han(first) && chars.next() == Some(first) && chars.next() == Some(first) {
            // Retain the existing run shortcut, even for long repeats.
            return None;
        }
        if n <= CAP {
            self.collect::<PAIRS>(s, &mut out)?;
        } else {
            let count = CAP / WIDTH;
            for i in 0..count {
                let p = WIDTH * i + offset(n - CAP, i, count);
                let start = s.floor_char_boundary(p);
                let stop = s.floor_char_boundary(p + WIDTH);
                self.collect::<PAIRS>(&s[start..stop], &mut out)?;
            }
        }
        if 6 * (out.features[0] as usize) < out.bytes {
            return None;
        }
        Some(out)
    }
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    use std::vec;

    #[test]
    fn selector() {
        for s in ["", "二", "123456789123456789123456789", "😀😀😀😀😀😀😀😀"] {
            assert!(!likely(s));
        }
        assert!(likely("春去秋来山河依旧"));
        assert!(!likely(&"書の山を歩いて行く".repeat(30)));
    }

    #[test]
    fn scalar_windows_and_breaks() {
        let mut data = vec![0; SYMBOLS * 2 + BITS];
        for (ch, index) in [('春', 1_u16), ('夏', 2), ('秋', 3), ('冬', 4), ('雪', 4096)] {
            let k = (ch as usize - FIRST) * 2;
            data[k..k + 2].copy_from_slice(&index.to_le_bytes());
        }
        for (a, b) in [(1, 2), (2, 3), (3, 4), (4, 1)] {
            let i = a * SLOTS + b;
            data[2 * SYMBOLS + i / 8] |= 1 << (i & 7);
        }
        let model = Rates::new(&data);
        let text = "春夏秋冬春夏秋冬";
        let x = model.sample::<true, 512>(text).unwrap();
        assert_eq!(x.features[..6], [8, 0, 7, 4, 6, 1]);
        let no = model.sample::<false, 512>(text).unwrap();
        assert_eq!(no.features[..6], [8, 0, 0, 0, 0, 1]);
        let mut a = Sample::default();
        model.collect::<true>("春夏A秋冬!雪 4。🌱", &mut a).unwrap();
        assert_eq!(a.features, [5, 1, 2, 2, 0, 3, 1, 1, 1, 1, 1, 1]);
        assert!(model.sample::<true, 512>(&"山".repeat(900)).is_none());
        for n in [24_usize, 511, 512, 513, 520, 527, 1025, 20000] {
            let text = text.repeat(n.div_ceil(24));
            let t = &text[..text.floor_char_boundary(n)];
            let a = model.sample::<true, 512>(t).unwrap();
            assert_eq!(a.features[0] as usize * 3, a.bytes);
            let windows = if n <= 512 { 1 } else { 4 };
            assert_eq!(a.features[5], windows);
            assert_eq!(a.features[2], a.features[0] - windows);
            assert!(a.bytes <= n.min(512) + 12);
            assert_eq!(a.features[2] - a.features[4], windows);
        }
    }

    #[test]
    fn count_rounding_and_bounds() {
        let mut data = [0; 2 * (FIELDS + 1)];
        data[..2].copy_from_slice(&2048i16.to_le_bytes());
        let mut sample = Sample {
            bytes: 15,
            ..Sample::default()
        };
        sample.features[0] = 5;
        assert_eq!(Linear::new(&data).count(sample, 15), 3);
        assert_eq!(Linear::new(&data).count(sample, 60), 10);
        assert_eq!(Linear::new(&data).count(sample, 3_000_000_000), 500_000_000);
        for c in [i16::MIN, -4096, i16::MAX] {
            data[..2].copy_from_slice(&c.to_le_bytes());
            let z = Linear::new(&data);
            let expected = if c > 0 { 60 } else { 1 };
            assert_eq!(z.count(sample, 60), expected);
        }
    }
}
