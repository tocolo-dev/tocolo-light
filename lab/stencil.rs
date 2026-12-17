//! One learned rate plus one hashed correction from selected bits.
use super::fold::Lookup;

/// The low 48 bits are the bytes abcdef, starting with a at the low end.
pub struct Stencil<'a, const MASK: u64> {
    direct: &'a [u8; 1 << 24],
    delta: &'a [u8; 1 << 21],
}

impl<'a, const MASK: u64> Stencil<'a, MASK> {
    /// Both tables must have been fitted for this family and projection.
    pub fn new(direct: &'a [u8], delta: &'a [u8]) -> Self {
        const { assert!(MASK < 1 << 48) }
        Self {
            direct: direct.try_into().unwrap(),
            delta: delta.try_into().unwrap(),
        }
    }
}

impl<const MASK: u64> Lookup for Stencil<'_, MASK> {
    #[inline(always)]
    fn point(&self, x: u64) -> i64 {
        let key = (x >> 8) as usize & 0x00ff_ffff;
        let h = (x & MASK).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        let fix = self.delta[(h >> 43) as usize] as i8;
        i64::from(self.direct[key]) - 64 + i64::from(fix)
    }
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    use crate::v2::{Estimator, fold::Scan, six::Six};
    use std::vec;

    #[test]
    fn case_mask_changes_only_the_adjustment() {
        let data = u64::from_le_bytes(*b"xAbcde12");
        let other = u64::from_le_bytes(*b"XABCDE34");
        let mut base = vec![64; 1 << 24];
        let mut delta = vec![0; 1 << 21];
        base[usize::from(b'A') + 256 * usize::from(b'b') + 65536 * usize::from(b'c')] = 121;
        let folded = u64::from_le_bytes(*b"XABCDE\0\0");
        let key = (u128::from(folded) * 11400714819323198485) as u64 >> 43;
        delta[key as usize] = (-11i8) as u8;
        let s = Stencil::<0xdfdf_dfdf_dfdf>::new(&base, &delta);
        assert_eq!(s.point(data), 46);
        assert_eq!(s.point(other), -11);
    }

    #[test]
    fn full_mask_matches_original_plain_scanner() {
        let direct = vec![73; 1 << 24];
        let delta: std::vec::Vec<_> = (0u32..1 << 21)
            .map(|n| (n.wrapping_mul(682031341) >> 26) as u8)
            .collect();
        let base = Estimator::default();
        let original = Six::<0, 1>::from_parts(base, &direct, &delta);
        let scan = Scan::new(base, Stencil::<0xffff_ffff_ffff>::new(&direct, &delta));
        let text = "Wolke! a test, 文🐈. ".repeat(1420);
        for n in (0..100).chain(510..544).chain([728, 8255, 27621]) {
            let s = &text[..text.floor_char_boundary(n)];
            assert_eq!(original.tokens::<false>(s, 512), scan.tokens::<8>(s, 512));
        }
    }
}
