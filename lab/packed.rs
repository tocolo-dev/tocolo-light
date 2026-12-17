//! Try the block experiment's two-byte load on every pair in Balanced.
//! Input and output values, table layout and sampling must remain unchanged.
use tocolo_light::v2::fold::Lookup;

pub struct Packed<'a, const MASK: bool> {
    tri: &'a [u8; 1 << 24],
    four: &'a [u8; 1 << 20],
    slots: &'a [[u8; 2]; 1 << 21],
}

impl<'a, const MASK: bool> Packed<'a, MASK> {
    pub fn new(primary: &'a [u8], extra: &'a [u8]) -> Self {
        let (tri, four) = primary.split_at(1 << 24);
        let (slots, tail) = extra.as_chunks::<2>();
        assert!(tail.is_empty());
        Self {
            tri: tri.try_into().unwrap(),
            four: four.try_into().unwrap(),
            slots: slots.try_into().unwrap(),
        }
    }
}

impl<const MASK: bool> Lookup for Packed<'_, MASK> {
    #[inline(always)]
    fn point(&self, x: u64) -> i64 {
        let center = (x >> 8) as u32;
        let key = center.wrapping_mul(0x9e37_79b9) >> 12;
        let mixed = (x & 0x0000_ffff_ffff_ffff).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        let pair = self.tri[center as usize & 0x00ff_ffff];
        let short = self.four[key as usize] as i8;
        let slot = &self.slots[(mixed >> 43) as usize];
        let entry = u16::from_le_bytes(*slot.first_chunk::<2>().unwrap());
        let tag = (mixed >> 35) as u8;
        let add = if MASK {
            let diff = u16::from(entry as u8 ^ tag);
            ((entry & diff.wrapping_sub(1)) as i16) >> 8
        } else {
            ((entry as i16) >> 8) * i16::from(entry as u8 == tag)
        };
        i64::from(pair) - 64 + 2 * i64::from(short) + i64::from(add)
    }
}
