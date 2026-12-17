//! Compare adjacent scores with a single packed read. Each row contains
//! every possible low-bit selection for one fixed three-byte prefix.

#[inline(always)]
pub(super) fn read<const P: usize, const PACKED: bool>(row: &[u8; P], word: u32) -> u8 {
    let suffix = (word >> 24) as usize & (P - 1);
    if !PACKED {
        return row[suffix];
    }
    let shift = 8 * suffix;
    match P {
        4 => (u32::from_le_bytes(row[..4].try_into().unwrap()) >> shift) as u8,
        8 => (u64::from_le_bytes(row[..8].try_into().unwrap()) >> shift) as u8,
        // Select one half of the 16-byte group, retaining one u64 load.
        16 => {
            let bytes = row.as_chunks::<8>().0[suffix >> 3];
            (u64::from_le_bytes(bytes) >> (shift & 63)) as u8
        }
        _ => unreachable!(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packed_selects_the_same_byte_on_every_suffix() {
        let a = [0x80, 1, 254, 0];
        let b = [2, 1, 0, 255, 128, 67, 88, 120];
        let c = [
            2, 1, 0, 255, 128, 67, 88, 120, 225, 14, 90, 22, 34, 75, 8, 112,
        ];
        for prefix in [0, 10, 0xeffffe, 0xffffff] {
            for last in 0..256 {
                let word = prefix | (last << 24);
                for f in [read::<4, false>, read::<4, true>] {
                    assert_eq!(f(&a, word), a[(last % 4) as usize]);
                }
                for f in [read::<8, false>, read::<8, true>] {
                    assert_eq!(f(&b, word), b[(last % 8) as usize]);
                }
                for f in [read::<16, false>, read::<16, true>] {
                    assert_eq!(f(&c, word), c[(last % 16) as usize]);
                }
            }
        }
    }
}
