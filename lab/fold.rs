//! Compare several two-byte scorers using the same six-byte windows.
use super::{Estimator, Mode, Run, offset, runs};

const TRI: usize = 1 << 24;
const FOUR: usize = 1 << 20;
const SIX: usize = 1 << 21;

/// Input is the low six bytes of a little-endian load, with FF at text edges.
/// The score is 64 times the token contribution for bytes two and three.
pub trait Lookup {
    /// Estimate the contribution of one central pair in units of 1/64 token.
    fn point(&self, x: u64) -> i64;
}

/// One address per three bytes. The fourth selects an alternative score.
pub struct Suffix<'a>(&'a [[u8; 4]; TRI]);

impl<'a> Suffix<'a> {
    /// Borrow the packed suffix table for one family.
    pub fn new(blob: &'a [u8]) -> Self {
        let (entries, rest) = blob.as_chunks::<4>();
        assert!(rest.is_empty());
        Self(entries.try_into().unwrap())
    }
}

impl Lookup for Suffix<'_> {
    #[inline(always)]
    fn point(&self, x: u64) -> i64 {
        let key = (x >> 8) as u32;
        let entry = u32::from_le_bytes(self.0[key as usize & (TRI - 1)]);
        let score = if entry as u8 == (key >> 24) as u8 {
            entry >> 24
        } else {
            entry >> 16
        };
        i64::from(score as u8) - 64
    }
}

/// One three-byte rate and a choice of two four-byte corrections.
pub struct Fold<'a> {
    tri: &'a [u8; TRI],
    table: &'a [[u8; 4]; FOUR],
}

impl<'a> Fold<'a> {
    /// Borrow the original Corrected rates and the packed four-byte table.
    pub fn new(fixed: &'a [u8], blob: &'a [u8]) -> Self {
        assert_eq!(fixed.len(), TRI + FOUR);
        let (entries, rest) = blob.as_chunks::<4>();
        assert!(rest.is_empty());
        Self {
            tri: fixed[..TRI].try_into().unwrap(),
            table: entries.try_into().unwrap(),
        }
    }
}

impl Lookup for Fold<'_> {
    #[inline(always)]
    fn point(&self, x: u64) -> i64 {
        let center = (x >> 8) as u32;
        let h = (center.wrapping_mul(0x9e37_79b9) >> 12) as usize;
        let base = self.tri[center as usize & (TRI - 1)];
        let entry = u32::from_le_bytes(self.table[h]);
        let edges = u16::from_le_bytes([x as u8, (x >> 40) as u8]);
        let delta = if edges == entry as u16 {
            entry >> 24
        } else {
            entry >> 16
        };
        i64::from(base) - 64 + i64::from(delta as i8)
    }
}

/// Same three tables and answers as the preview, with explicit conditional selection.
pub struct Delta<'a> {
    tri: &'a [u8; TRI],
    four: &'a [u8; FOUR],
    extra: &'a [[u8; 2]; SIX],
}

impl<'a> Delta<'a> {
    /// Borrow both unmodified preview tables for one family.
    pub fn new(fixed: &'a [u8], blob: &'a [u8]) -> Self {
        let (tri, four) = fixed.split_at(TRI);
        let (entries, rest) = blob.as_chunks::<2>();
        assert!(rest.is_empty());
        Self {
            tri: tri.try_into().unwrap(),
            four: four.try_into().unwrap(),
            extra: entries.try_into().unwrap(),
        }
    }
}

impl Lookup for Delta<'_> {
    #[inline(always)]
    fn point(&self, x: u64) -> i64 {
        let center = (x >> 8) as u32;
        let key = center.wrapping_mul(0x9e37_79b9) >> 12;
        let mixed = (x & 0x0000_ffff_ffff_ffff).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        let a = self.tri[center as usize & (TRI - 1)];
        let b = self.four[key as usize] as i8;
        let entry = u16::from_le_bytes(self.extra[(mixed >> 43) as usize]);
        let add = if (mixed >> 35) as u8 == entry as u8 {
            (entry >> 8) as i8
        } else {
            0
        };
        i64::from(a) - 64 + 2 * i64::from(b) + i64::from(add)
    }
}

/// Pair scanner using a selectable implementation for the local score.
pub struct Scan<T> {
    base: Estimator,
    lookup: T,
}

impl<T: Lookup> Scan<T> {
    /// Attach a table to the estimator with the same family.
    pub fn new(base: Estimator, lookup: T) -> Self {
        Self { base, lookup }
    }

    #[inline(always)]
    fn section<const U: usize>(&self, mut b: &[u8]) -> i64 {
        let mut s = 0;
        while b.len() >= 2 * U + 6 {
            for j in 0..U {
                let p = j * 2;
                s += self
                    .lookup
                    .point(u64::from_le_bytes(b[p..p + 8].try_into().unwrap()));
            }
            b = &b[2 * U..];
        }
        while let Some(x) = b.first_chunk::<8>() {
            s += self.lookup.point(u64::from_le_bytes(*x));
            b = &b[2..];
        }
        s
    }

    #[inline(always)]
    fn ends(&self, b: &[u8], body: usize) -> i64 {
        let n = b.len() - 2 * body;
        let (first, mut last) = if let Some(x) = b.first_chunk::<8>() {
            let first = (u64::from_le_bytes(*x) << 16) | 65535;
            let end = u64::from_le_bytes(*b.last_chunk::<8>().unwrap());
            (first, !(!end >> (8 * (8 - n))))
        } else {
            let mut rest = [255; 8];
            rest[..b.len()].copy_from_slice(b);
            let end = u64::from_le_bytes(rest);
            ((end << 16) | 65535, end)
        };
        let mut result = self.lookup.point(first);
        for _ in 1..n.div_ceil(2) {
            result += self.lookup.point(last);
            last = (last >> 16) | 0xffff_0000_0000_0000;
        }
        result
    }

    /// Count with at most a fixed interior payload and U points per inner loop.
    pub fn tokens<const U: usize>(&self, text: &str, cap: usize) -> u64 {
        const { assert!(matches!(U, 4 | 8 | 16 | 32)) };
        assert!(matches!(cap, 512 | 1024 | 2048 | 4096 | 8192 | 16384));
        let b = text.as_bytes();
        let n = b.len();
        if n == 0 {
            return 0;
        }
        let body = n.saturating_sub(6) / 2;
        let take = cap / 2;
        let family = self.base.family();
        if !b[0].is_ascii()
            && let Some(v) = runs::count(
                text,
                family.index() as usize,
                Mode::Fast,
                if body <= take { n } else { cap },
            )
        {
            return v;
        }
        let r = Run::candidate(b);
        let total = if body <= take {
            if let Some(v) = r.filter(|v| v.matches(b)) {
                return v.for_family(family, n);
            }
            i128::from(self.ends(b, body) + self.section::<U>(b))
        } else {
            let windows = take / 32;
            let window = |j: usize| {
                let pos = 64 * j + 2 * offset(body - take, j, windows);
                &b[pos..pos + 70]
            };
            if let Some(v) = r.filter(|v| {
                v.matches(&b[..6])
                    && v.matches(&b[n - 7..])
                    && (0..windows).all(|j| v.matches(window(j)))
            }) {
                return v.for_family(family, n);
            }
            let mut sum = 0;
            for j in 0..windows {
                sum += self.section::<U>(window(j));
            }
            i128::from(self.ends(b, body)) + i128::from(sum) * body as i128 / take as i128
        };
        ((total + 32) >> 6).clamp(1, n as i128) as u64
    }
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    use crate::v2::six::Six;
    use std::{string::String, vec};

    #[test]
    fn both_outcomes_and_signed_bytes() {
        let bytes = *b"abcdefgh";
        let x = u64::from_le_bytes(bytes);
        let center = u32::from_le_bytes(*b"bcde");
        let pos = center as usize & (TRI - 1);
        let mut entries = vec![0; TRI * 4];
        entries[4 * pos..4 * pos + 4].copy_from_slice(&[b'e', 0, 34, 200]);
        let m = Suffix::new(&entries);
        assert_eq!(m.point(x), 136);
        assert_eq!(m.point(x ^ (1 << 32)), -30);
        assert_eq!(m.point(x ^ 1), 136);
        let mut fixed = vec![0; TRI + FOUR];
        fixed[pos] = 84;
        let mut extra = vec![0; FOUR * 4];
        let slot = (center.wrapping_mul(0x9e37_79b9) >> 12) as usize;
        extra[slot * 4..slot * 4 + 4].copy_from_slice(&[b'a', b'f', 27, 252]);
        let table = Fold::new(&fixed, &extra);
        assert_eq!(table.point(x), 16);
        assert_eq!(table.point(x ^ 1), 47);
        assert_eq!(table.point(x ^ (1 << 40)), 47);
        assert_eq!(table.point(x ^ (1 << 48)), 16);
    }

    #[test]
    fn equivalent_to_six_byte_scan() {
        let mut fixed = vec![0u8; TRI + FOUR];
        let mut extra = vec![0u8; SIX * 2];
        for (i, b) in fixed.iter_mut().chain(extra.iter_mut()).enumerate() {
            let z = (i as u32).wrapping_mul(0x5764_89ab);
            *b = if i < TRI {
                60 + (z >> 26) as u8
            } else {
                (z >> 24) as u8
            };
        }
        let model = Estimator::default();
        let frozen = Six::<FOUR, 2>::from_parts(model, &fixed, &extra);
        let fast = Scan::new(model, Delta::new(&fixed, &extra));
        let corpus = "Hello 世界!! 🌊\n🎟é?1\0".repeat(2000);
        for cap in [512, 1024, 2048, 4096, 8192, 16384] {
            for n in (0..111).chain(cap - 12..cap + 41).chain([333, 2112, 28091]) {
                let mut s = String::from(&corpus[..corpus.floor_char_boundary(n)]);
                while s.len() < n {
                    s.push('?');
                }
                let y = frozen.tokens::<false>(&s, cap);
                assert_eq!(fast.tokens::<4>(&s, cap), y);
                assert_eq!(fast.tokens::<8>(&s, cap), y);
                assert_eq!(fast.tokens::<16>(&s, cap), y);
                assert_eq!(fast.tokens::<32>(&s, cap), y);
            }
        }
        for word in [" ", "0", ".", "🦊"] {
            let text = word.repeat(9000);
            assert_eq!(
                fast.tokens::<8>(&text, 512),
                frozen.tokens::<false>(&text, 512)
            );
        }
    }
}
