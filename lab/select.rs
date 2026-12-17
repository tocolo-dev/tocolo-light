//! Alternative representations of the exact same tag and signed correction.
//! PICK=0 is the frozen control in the parent module.
#[inline(always)]
pub(super) fn signed<const PICK: usize>(entry: u16, tag: u8) -> i64 {
    const { assert!(PICK <= 5) }
    match PICK {
        // Signed high byte. Encourage a full halfword load and a conditional select.
        1 => i64::from((entry as i16) >> 8) * i64::from(entry as u8 == tag),
        // Subtracting one from an 8-bit difference in a 16-bit register
        // yields FF in the high byte only when the tags agree.
        2 => {
            let diff = u16::from(entry as u8 ^ tag);
            let selected = diff.wrapping_sub(1) & entry;
            i64::from((selected as i16) >> 8)
        }
        // Transpose the two bytes once when building the table. All
        // other implementations consume the original little-endian layout.
        3 => {
            let ok = entry >> 8 == u16::from(tag);
            if ok { i64::from(entry as i8) } else { 0 }
        }
        _ => unreachable!("control handled by caller"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn all_corrections_and_fingerprints() {
        for value in 0..=u16::MAX {
            for tag in 0..=u8::MAX {
                let expected = if value as u8 == tag {
                    i64::from((value >> 8) as i8)
                } else {
                    0
                };
                assert_eq!(signed::<1>(value, tag), expected);
                assert_eq!(signed::<2>(value, tag), expected);
                assert_eq!(signed::<3>(value.swap_bytes(), tag), expected);
            }
        }
    }
}
