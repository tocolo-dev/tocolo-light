//! Match calibrated pieces by probing several prefix lengths in parallel.
//! A slow path handles long prefixes and address collisions.
use super::{Mode, Pieces, Run, runs};

const SHIFT: u32 = 44;
const MIX: u64 = 0x9e37_79b9_7f4a_7c15;
/// Number of entries in a prefix index. The tables are built outside counting.
pub const SLOTS: usize = 1 << (64 - SHIFT);

#[inline(always)]
fn code(word: u64, n: usize) -> u64 {
    (word & ((1u64 << (8 * n)) - 1)) | ((n as u64) << 56)
}

#[inline(always)]
fn locate(key: u64) -> usize {
    (key.wrapping_mul(MIX) >> SHIFT) as usize
}

#[inline(always)]
fn signature(mixed: u64) -> u16 {
    // Zero is vacant. The high bit forces the exact fallback.
    ((mixed >> 29) as u16 & 0x7ffe) | 1
}

/// Store every three- through seven-byte terminal. A seven-byte prefix
/// of a longer piece must fall back even if it is itself a terminal.
fn visit(nodes: &[[u8; 4]], node: u32, word: u64, n: usize, out: &mut [u64; SLOTS]) {
    let children = (node >> 9) as usize;
    if n > 2 && (node & 256 != 0 || n == 7) {
        let key = code(word, n);
        let cell = &mut out[locate(key)];
        *cell = if (n == 7 && children != 0) || (*cell != 0 && *cell != key) {
            u64::MAX
        } else {
            key
        };
    }
    if children != 0 && n < 7 {
        for (ch, bytes) in nodes[children..children + 256].iter().enumerate() {
            let child = u32::from_le_bytes(*bytes);
            if child != 0 && child as u8 == ch as u8 {
                visit(nodes, child, word | ((ch as u64) << (8 * n)), n + 1, out);
            }
        }
    }
}

/// Prepare deterministic tables in caller-owned storage, with no fitting.
pub fn prepare(pieces: &Pieces<'_>, raw: &mut [u64; SLOTS], tags: &mut [u16; SLOTS]) {
    raw.fill(0);
    for (pair, entry) in pieces.root.iter().enumerate() {
        visit(
            pieces.nodes,
            u32::from_le_bytes(*entry),
            pair as u64,
            2,
            raw,
        );
    }
    for (&key, tag) in raw.iter().zip(tags.iter_mut()) {
        *tag = match key {
            0 => 0,
            u64::MAX => u16::MAX,
            _ => signature(key.wrapping_mul(MIX)),
        };
    }
}

/// Borrow an exact index and a smaller fingerprint variant of the same layout.
pub struct Jump<'a> {
    pieces: &'a Pieces<'a>,
    raw: &'a [u64; SLOTS],
    tags: &'a [u16; SLOTS],
}

impl<'a> Jump<'a> {
    /// Both arrays must have been produced from this dictionary.
    pub fn new(pieces: &'a Pieces<'a>, raw: &'a [u64; SLOTS], tags: &'a [u16; SLOTS]) -> Self {
        Self { pieces, raw, tags }
    }

    #[inline(always)]
    fn step<const TAGS: bool>(&self, b: &[u8], x: u64) -> usize {
        let first = u32::from_le_bytes(self.pieces.root[x as u16 as usize]);
        let mut best = 1 + (first as usize >> 8 & 1);
        let mut overflow = 0;
        // All addresses depend only on the original load.
        for n in 3..=7 {
            let key = code(x, n);
            let k = locate(key);
            let found = if TAGS {
                let tag = self.tags[k];
                overflow |= (tag as u64) << 48;
                tag == signature(key.wrapping_mul(MIX))
            } else {
                let stored = self.raw[k];
                overflow |= stored;
                key == stored
            };
            if found {
                best = n;
            }
        }
        if overflow >> 63 != 0 {
            self.pieces.longest::<false>(b)
        } else {
            best
        }
    }

    /// Return the greedy count. The full-key variant is exact relative to Pieces.
    /// The short signature is a separately measured approximation.
    pub fn tokens<const TAGS: bool>(&self, text: &str) -> u64 {
        let mut b = text.as_bytes();
        let n = b.len();
        if n == 0 {
            return 0;
        }
        let family = self.pieces.base.family();
        if !b[0].is_ascii()
            && let Some(v) = runs::count(text, family.index() as usize, Mode::Fast, n.min(2048))
        {
            return v;
        }
        if let Some(run) = Run::candidate(b).filter(|r| r.matches(b)) {
            return run.for_family(family, n);
        }
        let mut count = 0usize;
        while let Some(x) = b.first_chunk::<8>() {
            let step = self.step::<TAGS>(b, u64::from_le_bytes(*x));
            b = &b[step..];
            count += 1;
        }
        while b.len() >= 2 {
            b = &b[self.pieces.longest::<false>(b)..];
            count += 1;
        }
        (count + b.len()) as u64
    }
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    use std::{boxed::Box, vec, vec::Vec};

    fn tables() -> (Box<[u64; SLOTS]>, Box<[u16; SLOTS]>) {
        let big = vec![0; SLOTS].into_boxed_slice().try_into().unwrap();
        let small = vec![0; SLOTS].into_boxed_slice().try_into().unwrap();
        (big, small)
    }

    #[test]
    fn all_lengths_and_long_fallback() {
        let mut raw = vec![0u32; 65536 + 9 * 256];
        let word = b"ab\0defghij";
        raw[usize::from(u16::from_le_bytes(*b"ab"))] = (1 << 9) | 256;
        for (j, &ch) in word[2..].iter().enumerate() {
            let k = 65536 + 1 + 256 * j + ch as usize;
            let next = if j + 3 == word.len() {
                0
            } else {
                1 + (j + 1) * 256
            };
            raw[k] = (next as u32) << 9 | 256 | u32::from(ch);
        }
        let bytes: Vec<_> = raw.into_iter().flat_map(u32::to_le_bytes).collect();
        let pieces = Pieces::new(super::super::super::Estimator::default(), &bytes);
        let (mut full, mut tags) = tables();
        prepare(&pieces, &mut full, &mut tags);
        let jump = Jump::new(&pieces, &full, &tags);
        for n in 0..=word.len() {
            let mut b = word[..n].to_vec();
            b.extend_from_slice(b" abcdef 0123");
            let s = core::str::from_utf8(&b).unwrap();
            assert_eq!(jump.tokens::<false>(s), pieces.tokens::<false>(s));
            assert_eq!(jump.tokens::<true>(s), pieces.tokens::<false>(s));
        }
    }

    #[test]
    fn collisions_force_a_walk() {
        let mut index = vec![0u64; SLOTS].into_boxed_slice();
        let n = 4;
        let w = 3123;
        let k = locate(code(w, n));
        index[k] = 7;
        visit(&[], 256, w, n, (&mut *index).try_into().unwrap());
        assert_eq!(index[k], u64::MAX);
    }
}
