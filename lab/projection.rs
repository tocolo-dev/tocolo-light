//! Experimental addresses for the one-read estimator. The caller masks
//! the result to the width of its table, exactly as for Direct.

#[inline(always)]
pub(super) const fn index<const VIEW: u8>(word: u32) -> u32 {
    match VIEW {
        0 | 4 => word, // Direct or two additional low bits of the next byte.
        1 => word >> 2,
        2 => word >> 3,
        3 => (word & 0x00ff_fffc) | (word >> 30),
        5 => word.rotate_left(2),
        _ => panic!("unknown view"),
    }
}

#[cfg(test)]
mod tests {
    use super::index;

    #[test]
    fn address_uses_only_the_requested_bits() {
        let mask = (1 << 24) - 1;
        let wide = (1 << 26) - 1;
        for pair in [0_u16, 0xff00, 0xff, 0x8031, 0xffff] {
            let [b, c] = pair.to_le_bytes();
            for left in 0..=255_u8 {
                for right in 0..=255_u8 {
                    let w = u32::from_le_bytes([left, b, c, right]);
                    let triple = u32::from_le_bytes([left, b, c, 0]);
                    let d = u32::from(right);
                    assert_eq!(index::<0>(w) & mask, triple);
                    assert_eq!(index::<1>(w) & mask, (triple >> 2) + ((d % 4) << 22));
                    assert_eq!(index::<2>(w) & mask, (triple >> 3) + ((d % 8) << 21));
                    assert_eq!(index::<3>(w) & mask, (triple / 4) * 4 + d / 64);
                    assert_eq!(index::<4>(w) & wide, triple + ((d % 4) << 24));
                    assert_eq!(index::<5>(w) & wide, 4 * triple + d / 64);
                }
            }
        }
    }
}
