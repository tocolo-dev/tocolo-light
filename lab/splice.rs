//! Reusable summaries of UTF-8 fragments. Merging them must be associative,
//! including at odd byte offsets. No input allocation or retained string.
use super::{Counter, Pattern, Run};
use crate::v2::{
    Estimator,
    fold::{Delta, Lookup},
};

const N: usize = 1 << 20;
type Pair<'a> = Counter<'a, N>;

/// Width 4 selects the Fast rule. Width 6 adds the Balanced correction.
/// Both rules here inspect every position when preparing a fragment.
pub struct Composer<'a, const W: usize> {
    pair: Pair<'a>,
    delta: Delta<'a>,
}

/// Summary of one string, tied to the exact composer that prepared it.
/// Stores up to W-1 raw bytes at each end. Treat these as private input.
#[derive(Clone, Copy)]
pub struct Fragment<'a, const W: usize> {
    model: &'a Composer<'a, W>,
    interior: [i128; 2],
    head: u64,
    tail: u64,
    bytes: usize,
    pattern: Option<Pattern>,
}

/// Incompatible composers and length overflow must never yield plausible counts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JoinError {
    /// Create both summaries with the same composer.
    DifferentModel,
    /// The resulting byte count cannot be represented on this platform.
    LengthOverflow,
}

#[inline(always)]
fn mask(n: usize) -> u64 {
    (1u64 << (n * 8)) - 1
}

#[inline(always)]
fn short(b: &[u8]) -> u64 {
    let mut buf = [0; 8];
    buf[..b.len()].copy_from_slice(b);
    u64::from_le_bytes(buf)
}

#[inline(always)]
fn same(a: Option<Pattern>, b: Option<Pattern>) -> Option<Pattern> {
    match (a?, b?) {
        (Pattern::Scalar(x), Pattern::Scalar(y)) if x == y => a,
        (Pattern::Plain(Run::Digit), Pattern::Plain(Run::Digit)) => a,
        (Pattern::Plain(Run::Byte(x)), Pattern::Plain(Run::Byte(y))) if x == y => a,
        _ => None,
    }
}

impl<'a, const W: usize> Composer<'a, W> {
    /// Use verified calibration tables for the same family.
    pub fn new(base: Estimator, fixed: &'a [u8], extra: &'a [u8]) -> Self {
        const { assert!(W == 4 || W == 6) }
        Self {
            pair: Pair::new(base, fixed),
            delta: Delta::new(fixed, extra),
        }
    }

    #[inline(always)]
    fn point(&self, x: u64) -> i64 {
        if W == 4 {
            self.pair.point::<true>(x as u32) >> 6
        } else {
            self.delta.point(x)
        }
    }

    /// Include only complete W-byte contexts, so future neighbors can
    /// determine all boundary scores. Track even and odd pair starts.
    fn inside(&self, b: &[u8]) -> [i128; 2] {
        const BLOCK: usize = 1 << 24;
        let count = b.len().saturating_sub(W - 1);
        let mut acc = [0i128; 2];
        let mut start = 0;
        while start < count {
            let mut sum = [0i64; 2];
            let stop = (start + BLOCK).min(count);
            // BLOCK is even, so the two lanes keep their meaning.
            let mut p = start;
            while p + 8 <= stop && p + 15 <= b.len() {
                for j in 0..8 {
                    let k = p + j;
                    let x = u64::from_le_bytes(b[k..k + 8].try_into().unwrap());
                    sum[j % 2] += self.point(x);
                }
                p += 8;
            }
            for j in p..stop {
                sum[j % 2] += self.point(short(&b[j..j + W]));
            }
            // Pair index equals the context start plus its left padding.
            let left = (W / 2 - 1) & 1;
            acc[0] += i128::from(sum[left]);
            acc[1] += i128::from(sum[left ^ 1]);
            start = stop;
        }
        acc
    }

    #[inline(always)]
    fn ends(b: &[u8]) -> (u64, u64) {
        let n = b.len();
        if let Some(x) = b.first_chunk::<8>() {
            let y = b.last_chunk::<8>().unwrap();
            (
                u64::from_le_bytes(*x) & mask(W - 1),
                u64::from_le_bytes(*y) >> (8 * (9 - W)),
            )
        } else {
            let k = n.min(W - 1);
            (short(&b[..k]), short(&b[n - k..]))
        }
    }

    #[inline(always)]
    fn boundary(&self, tail: u64, head: u64, split: usize) -> i64 {
        // Only the alignment used in this document is needed.
        let skip = (split ^ (W - 1) ^ (W / 2 - 1)) & 1;
        let x = (u128::from(tail) | (u128::from(head) << (8 * (W - 1)))) >> (8 * skip);
        let mut s = 0;
        for j in 0..W / 2 - 1 {
            s += self.point((x >> (j * 16)) as u64);
        }
        if skip == 0 {
            s += self.point((x >> ((W - 2) * 8)) as u64);
        }
        s
    }

    #[inline]
    fn middle(&self, b: &[u8], start: usize) -> i64 {
        let mut i = (start ^ (W / 2 - 1)) & 1;
        let mut v = 0;
        while i + 22 <= b.len() {
            for j in 0..8 {
                let k = i + j * 2;
                v += self.point(u64::from_le_bytes(b[k..k + 8].try_into().unwrap()));
            }
            i += 16;
        }
        while i + W <= b.len() {
            v += self.point(short(&b[i..i + W]));
            i += 2;
        }
        v
    }

    /// Scan a UTF-8 fragment once for reuse at either byte alignment.
    pub fn prepare(&self, text: &str) -> Fragment<'_, W> {
        let b = text.as_bytes();
        let (head, tail) = Self::ends(b);
        Fragment {
            model: self,
            interior: self.inside(b),
            head,
            tail,
            bytes: b.len(),
            pattern: Pattern::initial(text).filter(|p| p.matches(text)),
        }
    }
}

impl<'a, const W: usize> Fragment<'a, W> {
    /// Join two adjacent pieces. No separator is inserted. The result
    /// can be joined again from either side, in any parenthesization.
    pub fn join(&self, other: &Self) -> Result<Self, JoinError> {
        if !core::ptr::eq(self.model, other.model) {
            return Err(JoinError::DifferentModel);
        }
        if self.bytes == 0 {
            return Ok(*other);
        }
        if other.bytes == 0 {
            return Ok(*self);
        }
        let bytes = self
            .bytes
            .checked_add(other.bytes)
            .ok_or(JoinError::LengthOverflow)?;
        let odd = self.bytes & 1;
        let mut interior = [
            self.interior[0] + other.interior[odd],
            self.interior[1] + other.interior[odd ^ 1],
        ];
        let a = self.bytes.min(W - 1);
        let b = other.bytes.min(W - 1);
        let both = u128::from(self.tail) | (u128::from(other.head) << (8 * a));
        // All W-byte windows in the overlap straddle the join. The two
        // operands excluded these windows, so each is added exactly once.
        let lane = ((self.bytes - a) & 1) ^ ((W / 2 - 1) & 1);
        let count = (a + b).saturating_sub(W - 1);
        for j in 0..W - 1 {
            if count <= j {
                break;
            }
            let point = self.model.point((both >> (8 * j)) as u64);
            interior[lane ^ (j & 1)] += i128::from(point);
        }
        let head = if a == W - 1 {
            self.head
        } else {
            (self.head | (other.head << (8 * a))) & mask(W - 1)
        };
        let tail = if b == W - 1 {
            other.tail
        } else {
            (both >> (8 * count)) as u64
        };
        Ok(Self {
            model: self.model,
            interior,
            head,
            tail,
            bytes,
            pattern: same(self.pattern, other.pattern),
        })
    }

    /// Number of UTF-8 bytes represented, even after many joins.
    pub const fn total_bytes(&self) -> usize {
        self.bytes
    }

    /// Apply the true document sentinels once at the ends, then round.
    /// The result agrees with the unsampled local rule for the concatenation.
    pub fn tokens(&self) -> u64 {
        let n = self.bytes;
        if n == 0 {
            return 0;
        }
        if let Some(v) = self
            .pattern
            .and_then(|p| p.count(self.model.pair.base.family(), n))
        {
            return v;
        }
        self.finish(self.interior[0], self.tail, n)
    }

    /// Count a fresh string between two reused fragments. When all three
    /// are long enough, compute only the selected alignment. The general
    /// join also works when one context crosses both boundaries.
    pub fn with_insert(&self, insert: &str, right: &Self) -> Result<u64, JoinError> {
        if !core::ptr::eq(self.model, right.model) {
            return Err(JoinError::DifferentModel);
        }
        let split = self
            .bytes
            .checked_add(insert.len())
            .ok_or(JoinError::LengthOverflow)?;
        let n = split
            .checked_add(right.bytes)
            .ok_or(JoinError::LengthOverflow)?;
        if self.bytes < W - 1
            || right.bytes < W - 1
            || insert.len() < W - 1
            || insert.len() > (1 << 24)
        {
            return Ok(self
                .join(&self.model.prepare(insert))?
                .join(right)?
                .tokens());
        }
        if let Some(v) = same(self.pattern, right.pattern)
            .filter(|p| p.matches(insert))
            .and_then(|p| p.count(self.model.pair.base.family(), n))
        {
            return Ok(v);
        }
        let b = insert.as_bytes();
        let (head, tail) = Composer::<W>::ends(b);
        let score = self.model.middle(b, self.bytes)
            + self.model.boundary(self.tail, head, self.bytes)
            + self.model.boundary(tail, right.head, split);
        let value = self.interior[0] + right.interior[split & 1] + i128::from(score);
        Ok(self.finish(value, right.tail, n))
    }

    #[inline(always)]
    fn finish(&self, interior: i128, tail: u64, n: usize) -> u64 {
        let left = W / 2 - 1;
        let kept = n.min(W - 1);
        let fill = !mask(kept);
        let head = self.head | fill;
        let tail = tail | fill;
        let first = !(!head << (8 * left));
        let mut total = interior + i128::from(self.model.point(first));
        // index zero already covers the entire left edge, even on a very
        // short string. Only visit further pairs missing right neighbors.
        let start = n.saturating_sub(left + 1).max(2).next_multiple_of(2);
        for p in (start..n).step_by(2) {
            let begin = kept - (n - p) - left;
            total += i128::from(self.model.point(tail >> (8 * begin)));
        }
        ((total + 32) >> 6).clamp(1, n as i128) as u64
    }

    /// Report total logical bytes. Preparation saw every byte in the
    /// fragments, although a join itself reads only the stored boundaries.
    pub fn estimate(&self) -> crate::Estimate<&'static str> {
        crate::Estimate {
            family: self.model.pair.base.family(),
            method: if W == 4 {
                "light-composed-corrected"
            } else {
                "light-composed-six"
            },
            tokens: self.tokens(),
            quality: "estimate",
            mode: if W == 4 { "fast" } else { "balanced" },
            sampled_bytes: self.bytes,
            total_bytes: self.bytes,
        }
    }
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    use crate::v2::fold::Scan;
    use std::{string::String, vec, vec::Vec};

    fn tables() -> (Vec<u8>, Vec<u8>) {
        let mut base = vec![0; (1 << 24) + N];
        let mut delta = vec![0; 1 << 22];
        for (i, b) in base.iter_mut().enumerate() {
            let v = (i as u32).wrapping_mul(0x9725_ff9d);
            *b = if i < 1 << 24 {
                68 + (v >> 26) as u8
            } else {
                ((v >> 28) as i8 - 7) as u8
            };
        }
        for x in ["abcdEF", "zyxyzw", "Wxyz89", "112233", "a.._.z", "xg₿!"] {
            let mut raw = [0u8; 8];
            raw[..6].copy_from_slice(x.as_bytes());
            let h = u64::from_le_bytes(raw).wrapping_mul(0x9e37_79b9_7f4a_7c15);
            let slot = (h >> 43) as usize;
            delta[slot * 2] = (h >> 35) as u8;
            delta[slot * 2 + 1] = (-33i8) as u8;
        }
        (base, delta)
    }

    fn check<const W: usize>(fixed: &[u8], extra: &[u8]) {
        let base = Estimator::default();
        let model = Composer::<W>::new(base, fixed, extra);
        let other = Composer::<W>::new(base, fixed, extra);
        let empty = model.prepare("");
        assert_eq!(empty.tokens(), 0);
        assert_eq!(
            empty.join(&other.prepare("a")).err(),
            Some(JoinError::DifferentModel)
        );
        let deep = Scan::new(base, Delta::new(fixed, extra));
        let truth = |s: &str| {
            if W == 4 {
                model.pair.whole(s)
            } else {
                deep.tokens::<8>(s, 16384)
            }
        };
        let texts = [
            "",
            "a",
            "aabbccc",
            "1",
            "11223344",
            "\n\n\n",
            "abcdefWxyz89!",
            "abcdEF!a.._.z",
            "xyzyxyzw",
            "xg₿!1111",
            "\u{0}你好a漢🙂sz",
            "🍎🍎🍎🍎",
            "えええ",
            "😅😅2",
            "𠀀𠀀",
        ];
        for text in texts {
            let n = text.len();
            for right in (0..=n).filter(|&p| text.is_char_boundary(p)) {
                let s = &text[..right];
                let full = model.prepare(s);
                assert_eq!(full.tokens(), truth(s), "{W} {s:?}");
                for j in (0..=s.len()).filter(|&p| s.is_char_boundary(p)) {
                    for k in (0..=j).filter(|&p| s.is_char_boundary(p)) {
                        let a = model.prepare(&s[..k]);
                        let b = model.prepare(&s[k..j]);
                        let c = model.prepare(&s[j..]);
                        let first = a.join(&b).unwrap().join(&c).unwrap();
                        let second = a.join(&b.join(&c).unwrap()).unwrap();
                        assert_eq!(a.with_insert(&s[k..j], &c).unwrap(), full.tokens());
                        for v in [first, second] {
                            assert_eq!(v.total_bytes(), s.len());
                            assert_eq!(v.head, full.head);
                            assert_eq!(v.tail, full.tail);
                            assert_eq!(v.interior, full.interior, "{W} {s:?} {k} {j}");
                            assert_eq!(v.tokens(), full.tokens());
                            assert!(!v.estimate().sampled());
                        }
                    }
                }
            }
        }
        let mut all = String::new();
        let mut left = empty;
        for i in 0..700 {
            let part = texts[i * 7 % texts.len()];
            all.push_str(part);
            left = left.join(&model.prepare(part)).unwrap();
            if i % 40 == 0 {
                assert_eq!(left.tokens(), truth(&all));
                assert_eq!(left.interior, model.prepare(&all).interior);
            }
        }
        assert_eq!(left.tokens(), truth(&all));
        for n in 0..128 {
            let s = "zB7_".repeat(44);
            for a in [5, 6, 7] {
                let left = model.prepare(&s[..a]);
                for z in [5, 6, 7] {
                    let right = model.prepare(&s[a + n..a + n + z]);
                    assert_eq!(
                        left.with_insert(&s[a..a + n], &right).unwrap(),
                        truth(&s[..a + n + z])
                    );
                }
            }
        }
        // Repeated doubling tests arithmetic at lengths larger than any
        // single addressable string, without allocating those strings.
        let mut a = model.prepare("a");
        let mut b = model.prepare("b");
        for _ in 1..usize::BITS {
            a = a.join(&a).unwrap();
            b = b.join(&b).unwrap();
        }
        let n = a.total_bytes();
        assert_eq!(a.join(&b).err(), Some(JoinError::LengthOverflow));
        assert_eq!(
            a.with_insert("test", &b).err(),
            Some(JoinError::LengthOverflow)
        );
        assert!(a.tokens() > 0);
        let joined = a.join(&model.prepare("b!")).unwrap();
        assert_eq!(joined.total_bytes(), n + 2);
        assert!((1..=joined.total_bytes() as u64).contains(&joined.tokens()));
    }

    #[test]
    fn both_alignments_and_every_split() {
        let (fixed, extra) = tables();
        check::<4>(&fixed, &extra);
        check::<6>(&fixed, &extra);
    }
}
