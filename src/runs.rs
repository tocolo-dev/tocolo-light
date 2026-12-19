//! Compact, O(1) deduplicated lookup for repeated non-ASCII Unicode scalars.
//! Built once in `build.rs` from `src/v2/runs.bin` (4.3x smaller in RAM/binary).
use crate::Family;

pub(crate) const SCALARS: usize = 0x10000 - 0x800 - 128 + 0xc00;
const PAGE: usize = 16;
const PAGES_PER_FAMILY: usize = SCALARS / PAGE;
const ROWS: usize = Family::NAMES.len() + if cfg!(feature = "v3") { 1 } else { 0 };

static PAGES: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/runs_pages.bin"));
static INDEX: &[u8; ROWS * PAGES_PER_FAMILY * 2] =
    include_bytes!(concat!(env!("OUT_DIR"), "/runs_index.bin"));

/// Look up the 48-scalar probe rate for a single repeated non-ASCII scalar.
#[inline]
pub(crate) fn scalar_rate(family_index: usize, ch: char) -> Option<u8> {
    // Basic multilingual plane excluding ASCII and surrogates, then the
    // supplementary symbols from U+1F000 up to (excluding) U+1FC00.
    let key = match ch as usize {
        c @ 128..0xd800 => c - 128,
        c @ 0xe000..0x10000 => c - 128 - 0x800,
        c @ 0x1f000..0x1fc00 => c - 128 - 0x800 - 0xf000,
        _ => return None,
    };
    let slot = family_index * PAGES_PER_FAMILY + (key >> 4);
    let page = usize::from(u16::from_le_bytes(INDEX.as_chunks::<2>().0[slot]));
    Some(PAGES[page * PAGE + (key & 15)])
}

/// Convert a 48-scalar probe rate into a clamped token count for `count`
/// repetitions of a scalar whose UTF-8 width is `width` bytes.
#[inline]
pub(crate) fn scale_rate(rate: u8, len: usize, width: usize) -> u64 {
    (u128::from(rate) * (len / width) as u128)
        .div_ceil(48)
        .clamp(1, len as u128) as u64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paged_runs_matches_raw_table_bit_for_bit() {
        let raw: &[u8] = include_bytes!("v2/runs.bin");
        assert_eq!(raw.len(), Family::NAMES.len() * SCALARS);
        for fam in 0..Family::NAMES.len() {
            let row = &raw[fam * SCALARS..(fam + 1) * SCALARS];
            let mut key = 0usize;
            for range in [128..0xd800usize, 0xe000..0x10000, 0x1f000..0x1fc00] {
                for cp in range {
                    let ch = char::from_u32(cp as u32).unwrap();
                    assert_eq!(scalar_rate(fam, ch), Some(row[key]), "fam={fam} U+{cp:04X}");
                    key += 1;
                }
            }
            assert_eq!(key, SCALARS);
            assert_eq!(scalar_rate(fam, 'a'), None);
            assert_eq!(scalar_rate(fam, '\u{1fc00}'), None);
        }
        #[cfg(feature = "v3")]
        {
            const FRONTIER: [usize; 10] = [0, 3, 5, 6, 8, 11, 12, 15, 17, 21];
            let univ = Family::NAMES.len();
            let mut key = 0usize;
            for range in [128..0xd800usize, 0xe000..0x10000, 0x1f000..0x1fc00] {
                for cp in range {
                    let ch = char::from_u32(cp as u32).unwrap();
                    let mut vals = [0i32; 10];
                    for (k, &fi) in FRONTIER.iter().enumerate() {
                        vals[k] = i32::from(raw[fi * SCALARS + key]);
                    }
                    vals.sort_unstable();
                    let sum = vals[4] + vals[5];
                    let half = sum.div_euclid(2);
                    let med = if (sum & 1) != 0 && (half & 1) != 0 {
                        half + 1
                    } else {
                        half
                    } as u8;
                    assert_eq!(scalar_rate(univ, ch), Some(med), "universal U+{cp:04X}");
                    key += 1;
                }
            }
            assert_eq!(scalar_rate(univ, 'a'), None);
        }
    }
}
