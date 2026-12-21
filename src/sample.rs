//! A window uses the preceding two bytes to distinguish continuation
//! from a new word. The real start and end are charged just once.
use crate::{Family, Mode, scan};

#[cfg(not(target_arch = "wasm32"))]
type Table = &'static [[u8; 2]; scan::EXPANDED];
#[cfg(not(target_arch = "wasm32"))]
const RATES: &[u8; Family::NAMES.len() * scan::EXPANDED * 2] =
    include_bytes!(concat!(env!("OUT_DIR"), "/rates.bin"));

#[cfg(target_arch = "wasm32")]
type Table = usize;
#[cfg(target_arch = "wasm32")]
const CORRECTIONS: &[u8] = include_bytes!("corrections.bin");

#[inline(always)]
fn table_for(family: Family) -> Table {
    #[cfg(not(target_arch = "wasm32"))]
    {
        &RATES.as_chunks::<2>().0.as_chunks::<{ scan::EXPANDED }>().0[family.index() as usize]
    }
    #[cfg(target_arch = "wasm32")]
    {
        family.index() as usize
    }
}

#[inline(always)]
fn weight(row: Table, id: usize) -> i16 {
    #[cfg(not(target_arch = "wasm32"))]
    {
        i16::from_le_bytes(row[id])
    }
    #[cfg(target_arch = "wasm32")]
    {
        let base = crate::weights::WEIGHTS[row][crate::groups::coarse(id)];
        if id < scan::FEATURES {
            return base;
        }
        const STRIDE: usize = 2 + Family::NAMES.len() * 2;
        let mut lo = 0usize;
        let mut hi = CORRECTIONS.len() / STRIDE;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let off = mid * STRIDE;
            let key = u16::from_le_bytes([CORRECTIONS[off], CORRECTIONS[off + 1]]) as usize;
            if key < id {
                lo = mid + 1;
            } else if key > id {
                hi = mid;
            } else {
                let cell = off + 2 + row * 2;
                let delta = i16::from_le_bytes([CORRECTIONS[cell], CORRECTIONS[cell + 1]]);
                return base.wrapping_add(delta);
            }
        }
        base
    }
}
const SCALE: i64 = 4096;

pub(crate) fn count(text: &str, family: Family, mode: Mode) -> (u64, usize) {
    if text.is_empty() {
        return (0, 0);
    }
    let w = table_for(family);
    let len = text.len();
    let run = Run::candidate(text.as_bytes());
    if mode == Mode::Tiny && len > TINY_BYTES {
        return (tiny(text.as_bytes(), family, w, run), TINY_BYTES);
    }
    if let Some(budget) = mode.budget()
        && len > budget
    {
        let windows = if mode == Mode::Fast { 8 } else { 16 };
        return sampled(text, w, budget, windows, run);
    }
    if let Some(run) = run.filter(|r| r.matches(text.as_bytes())) {
        return (run.tokens(w, len), len);
    }
    // For very large full scans use a wide accumulator. Any input up to
    // 4 GiB fits comfortably in i64, even at three i16 terms per byte.
    let tokens = if len <= u32::MAX as usize {
        let mut score = 0i64;
        scan::scan(text, |id| score += i64::from(weight(w, id)));
        rounded(score, len)
    } else {
        let mut score = 0i128;
        scan::scan(text, |id| score += i128::from(weight(w, id)));
        rounded_wide(score, len)
    };
    (tokens, len)
}

fn rounded(score: i64, len: usize) -> u64 {
    ((score + SCALE / 2) / SCALE).clamp(1, len as i64) as u64
}

fn rounded_wide(score: i128, len: usize) -> u64 {
    let unit = i128::from(SCALE);
    ((score + unit / 2) / unit).clamp(1, len as i128) as u64
}

// A single ASCII run has no ordinary start/end transition. For pure
// numbers, use the family digit rate even when adjacent digits differ.
#[derive(Clone, Copy)]
pub(crate) enum Run {
    Digit,
    Byte(u8),
}
impl Run {
    pub(crate) fn candidate(bytes: &[u8]) -> Option<Self> {
        let first = bytes[0];
        let last = bytes[bytes.len() - 1];
        if first.is_ascii_digit() && last.is_ascii_digit() {
            Some(Self::Digit)
        } else if first.is_ascii() && last == first && bytes.get(1) == Some(&first) {
            Some(Self::Byte(first))
        } else {
            None
        }
    }
    pub(crate) fn matches(self, bytes: &[u8]) -> bool {
        match self {
            Self::Digit => bytes.iter().all(u8::is_ascii_digit),
            Self::Byte(b) => bytes.iter().all(|&c| c == b),
        }
    }
    #[cfg(feature = "v2")]
    pub(crate) fn for_family(self, family: Family, len: usize) -> u64 {
        self.tokens(table_for(family), len)
    }

    #[cfg(feature = "v3")]
    pub(crate) fn for_rate(rate: i16, len: usize) -> u64 {
        let numerator = (i64::from(rate) * 768 + SCALE / 2) / SCALE;
        (numerator as u128 * len as u128)
            .div_ceil(768)
            .clamp(1, len as u128) as u64
    }

    fn tokens(self, w: Table, len: usize) -> u64 {
        let b = match self {
            Self::Digit => b'0',
            Self::Byte(b) => b,
        };
        // Rates were probed on 768-byte runs. Recover the integral numerator
        // before extrapolating to avoid amplifying fixed-point quantization.
        let numerator = (i64::from(weight(w, scan::REPEAT + b as usize)) * 768 + SCALE / 2) / SCALE;
        (numerator as u128 * len as u128)
            .div_ceil(768)
            .clamp(1, len as u128) as u64
    }
}

// Vary the phase to avoid always looking at the same column in a table.
fn position(stratum: usize, slack: usize) -> usize {
    let x = (stratum as u32 + 1).wrapping_mul(0x9e37_79b9);
    let x = (x ^ (x >> 16)).wrapping_mul(0x7feb_352d);
    let jitter = (x ^ (x >> 15)).wrapping_mul(0x846c_a68b);
    ((u128::from(jitter) * (slack as u128 + 1)) >> 32) as usize
}

fn sampled(
    text: &str,
    w: Table,
    budget: usize,
    windows: usize,
    mut run: Option<Run>,
) -> (u64, usize) {
    let mut boundary = 0i64;
    let first = scan::ends(text, |i| boundary += i64::from(weight(w, i)));
    let n = text.len() - first;
    let payload = budget - first;
    let mut cursor = first;
    let mut seen = 0;
    let mut score = 0i64;
    let bytes = text.as_bytes();
    for i in 0..windows {
        let stratum = n / windows + usize::from(i < n % windows);
        let width = payload / windows + usize::from(i < payload % windows);
        let start = cursor + position(i, stratum - width);
        cursor += stratum;
        let lo = text.ceil_char_boundary(start);
        let hi = text.floor_char_boundary(start + width);
        let prior = if lo >= 2 { bytes[lo - 2] } else { 128 };
        run = run.filter(|r| r.matches(&bytes[lo - 1..hi]));
        scan::interior(&text[lo..hi], prior, bytes[lo - 1], |id| {
            score += i64::from(weight(w, id))
        });
        seen += hi - lo;
    }
    let tokens = if let Some(r) = run {
        r.tokens(w, text.len())
    } else if n <= u32::MAX as usize {
        rounded(boundary + score * n as i64 / seen as i64, text.len())
    } else {
        let scaled = i128::from(boundary) + i128::from(score) * n as i128 / seen as i128;
        rounded_wide(scaled, text.len())
    };
    (tokens, first + seen)
}

// For very cheap estimates, four short windows supply 28 byte-pair
// observations. These are opaque byte values. Splitting a UTF-8 code point
// between windows is safe and is part of the training distribution.
pub(crate) const TINY_BYTES: usize = crate::density::POSITIONS.len() * crate::density::WIDTH;
#[cfg(not(target_arch = "wasm32"))]
const DENSITY: &[u8; Family::NAMES.len() * 65536] =
    include_bytes!(concat!(env!("OUT_DIR"), "/density.bin"));
#[cfg(target_arch = "wasm32")]
const RAW_DENSITY: &[u8] = include_bytes!("density.bin");

#[inline]
fn tiny(bytes: &[u8], family: Family, w: Table, run: Option<Run>) -> u64 {
    use crate::density::{OFFSETS, POSITIONS, WIDTH};
    let len = bytes.len();
    let i = family.index() as usize;
    let locations = core::array::from_fn::<_, { POSITIONS.len() }, _>(|j| {
        // Multiplying in u128 also handles strings near the address limit.
        let offset = (((len - TINY_BYTES) as u128 * POSITIONS[j] as u128) >> 8) as usize;
        j * WIDTH + offset
    });
    let windows = locations.map(|start| &bytes[start..start + WIDTH]);
    if let Some(run) = run.filter(|r| windows.iter().all(|b| r.matches(b))) {
        return run.tokens(w, len);
    }
    let mut sum = 0u32;
    #[cfg(not(target_arch = "wasm32"))]
    {
        let rates = &DENSITY.as_chunks::<65536>().0[i];
        for window in windows {
            for k in 0..WIDTH - 1 {
                let key = u16::from_le_bytes([window[k], window[k + 1]]);
                sum += u32::from(rates[key as usize]);
            }
        }
    }
    #[cfg(target_arch = "wasm32")]
    {
        let (keys, table) = RAW_DENSITY.split_at(65536 * 2);
        let stride = table.len() / Family::NAMES.len();
        let row = &table[i * stride..(i + 1) * stride];
        for window in windows {
            for k in 0..WIDTH - 1 {
                let key = usize::from(u16::from_le_bytes([window[k], window[k + 1]]));
                let idx = usize::from(u16::from_le_bytes([keys[key * 2], keys[key * 2 + 1]]));
                sum += u32::from(row[idx]);
            }
        }
    }
    let score = (sum as u128 * len as u128 + u128::from(OFFSETS[i]) + 2048) >> 12;
    (score as u64).clamp(1, len as u64)
}
