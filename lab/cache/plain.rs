//! No segment dictionary or larger fallback. One byte of coefficients per slot.
//! The host supplies a checked pack. The general traversal retains run handling.
use super::{
    Estimate, Profile,
    segmented::{HEADER, SegmentScores, pack_profile},
};

pub struct Plain<'a, const BASE: usize, const TRI: usize, const FOUR: usize> {
    family: Profile,
    base: &'a [u8; BASE],
    tri: &'a [u8; TRI],
    four: &'a [u8; FOUR],
}

impl<'a, const B: usize, const T: usize, const F: usize> Plain<'a, B, T, F> {
    pub fn new(pack: &'a [u8]) -> Option<Self> {
        const {
            assert!(matches!(B, 16384 | 32768 | 65536));
            assert!(T == 0 || (T > 1 && T.is_power_of_two()));
            assert!(F == 0 || (F > 1 && F.is_power_of_two()));
        }
        let bits = |n: usize| n.checked_ilog2().unwrap_or(0) as u8;
        let format = [b'P', bits(B), bits(T), bits(F)];
        let profile = pack_profile(pack, HEADER + B + T + F, &format)?;
        let (base, rest) = pack[HEADER..].split_first_chunk()?;
        let (tri, rest) = rest.split_first_chunk()?;
        Some(Self {
            family: profile,
            base,
            tri,
            four: rest.try_into().ok()?,
        })
    }

    pub fn profile(&self) -> Profile {
        self.family
    }

    #[inline]
    pub fn tokens(&self, text: &str) -> u64 {
        self.count(text)
    }

    pub fn estimate(&self, text: &str) -> Estimate {
        self.report(text, "tocolo-light-plain")
    }
}

#[inline(always)]
fn correction<const N: usize>(table: &[u8; N], key: u32) -> i64 {
    if N == 0 {
        return 0;
    }
    let slot = key.wrapping_mul(0x9e37_79b9) >> (32 - N.trailing_zeros());
    i64::from(table[slot as usize] as i8)
}

impl<const B: usize, const T: usize, const F: usize> SegmentScores for Plain<'_, B, T, F> {
    const SHARED: bool = true;

    #[inline(always)]
    fn family(&self) -> Profile {
        self.family
    }

    // The short override never calls the word dictionary.
    fn known(&self, _: u64) -> Option<u8> {
        None
    }

    #[inline(always)]
    fn point(&self, w: u64) -> i64 {
        let x = (w >> 8) as u32;
        let i = if B == 16384 {
            (x as usize & 127) | ((x as usize >> 1) & 0x3f80)
        } else {
            x as usize & (B - 1)
        };
        i64::from(self.base[i]) + correction(self.tri, x & 0xffffff) + correction(self.four, x)
    }

    fn short(&self, input: &[u8]) -> u64 {
        let mut padded = [255; 144];
        let n = input.len();
        padded[8..8 + n].copy_from_slice(input);
        let both = self.section::<1>(&padded[6..n + 13]) + 64;
        ((both + 64) >> 7).clamp(1, n as i64) as u64
    }
}
