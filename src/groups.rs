//! Calibration and build-time grouping of the larger direct lookup table.
use crate::{
    pairs::{PAIRS, UPPER_PAIRS},
    scan::{self, LOWER, UPPER, class},
};

// The first 196 bins (14 × 14) encode transitions between ASCII classes.
// Letter pairs with similar frequencies share one cost per case pattern.
const fn ascii_cost(a: u8, b: u8) -> u8 {
    let p = class(a) as usize;
    let c = class(b) as usize;
    if p == LOWER && c == LOWER {
        196 + PAIRS[(a - b'a') as usize * 26 + (b - b'a') as usize]
    } else if p == UPPER && c == LOWER {
        232 + UPPER_PAIRS[(a - b'A') as usize * 26 + (b - b'a') as usize]
    } else if p == UPPER && c == UPPER {
        244 + UPPER_PAIRS[(a - b'A') as usize * 26 + (b - b'A') as usize]
    } else {
        (p * 14 + c) as u8
    }
}

pub fn coarse(id: usize) -> usize {
    if id < scan::FEATURES {
        id
    } else if id < scan::SCALARS {
        let key = id - scan::FEATURES;
        ascii_cost((key >> 7) as u8, (key & 127) as u8) as usize
    } else {
        assert!(id < scan::EXPANDED);
        scan::script_group(char::from_u32((id - scan::SCALARS + 128) as u32).unwrap())
    }
}
