//! Greedy matching against pieces observed in calibration, without vocabulary ranks.
//! Arbitrary byte boundaries are meaningful, even inside UTF-8 code points.
use super::{Estimator, Mode, Run, runs};

const ROOTS: usize = 1 << 16;

/// Two adjacent bytes select the first state. Each subsequent state
/// encodes an incoming edge, a terminal flag and a next-state offset.
pub struct Pieces<'a> {
    root: &'a [[u8; 4]; ROOTS],
    nodes: &'a [[u8; 4]],
    base: Estimator,
}

impl<'a> Pieces<'a> {
    /// Borrow the compact state array produced by the private builder.
    pub fn new(base: Estimator, table: &'a [u8]) -> Self {
        let (words, rest) = table.as_chunks::<4>();
        assert!(rest.is_empty() && words.len() >= ROOTS + 256);
        let (root, nodes) = words.split_at(ROOTS);
        Self {
            root: root.try_into().unwrap(),
            nodes,
            base,
        }
    }

    #[inline(always)]
    fn longest<const BACK: bool>(&self, b: &[u8]) -> usize {
        let n = b.len();
        let byte = |i: usize| if BACK { b[n - 1 - i] } else { b[i] };
        let pair = u16::from_le_bytes([byte(0), byte(1)]);
        let mut node = u32::from_le_bytes(self.root[pair as usize]);
        // A single unmatched byte always costs one. Missing prefixes never
        // force the scanner to skip the beginning of a later known piece.
        let mut length = 1 + ((node as usize >> 8) & 1);
        let mut i = 2;
        while i < n && node >= 512 {
            let ch = byte(i);
            node = u32::from_le_bytes(self.nodes[(node as usize >> 9) + ch as usize]);
            if node as u8 != ch {
                break;
            }
            i += 1;
            if node & 256 != 0 {
                length = i;
            }
        }
        length
    }

    /// Greedily advance in the direction used to build this table.
    pub fn tokens<const BACK: bool>(&self, text: &str) -> u64 {
        let mut b = text.as_bytes();
        let n = b.len();
        if n == 0 {
            return 0;
        }
        let family = self.base.family();
        if !b[0].is_ascii()
            && let Some(v) = runs::count(text, family.index() as usize, Mode::Fast, n.min(2048))
        {
            return v;
        }
        if let Some(run) = Run::candidate(b).filter(|r| r.matches(b)) {
            return run.for_family(family, n);
        }
        let mut count = 0usize;
        while b.len() >= 2 {
            let size = self.longest::<BACK>(b);
            count += 1;
            b = if BACK {
                &b[..b.len() - size]
            } else {
                &b[size..]
            };
        }
        (count + b.len()) as u64
    }
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    use std::{vec, vec::Vec};

    fn table() -> Vec<u8> {
        let mut entries = vec![0u32; ROOTS + 512];
        entries[usize::from(u16::from_le_bytes(*b"ab"))] = (1 << 9) | 256;
        entries[ROOTS + 1 + usize::from(b'c')] = (20 << 9) + u32::from(b'c');
        entries[ROOTS + 20 + usize::from(b'd')] = 256 + u32::from(b'd');
        entries.into_iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    #[test]
    fn revert_to_last_terminal() {
        let blob = table();
        let p = Pieces::new(Estimator::default(), &blob);
        for (s, expected) in [
            ("", 0),
            ("a", 1),
            ("ab", 1),
            ("abc", 2),
            ("ab\0", 2),
            ("abc!", 3),
            ("abcd", 1),
            ("xabcdab", 3),
            ("a😀abcd", 6),
        ] {
            assert_eq!(p.tokens::<false>(s), expected);
        }
        for (s, expected) in [("ba", 1), ("cba", 2), ("dcba", 1), ("dcbaqba", 3)] {
            assert_eq!(p.tokens::<true>(s), expected);
        }
    }
}
