//! One family-specific rate for a repeated scalar, including a single
//! occurrence. Keep this special case off the ordinary ASCII path.
use super::{Mode, ROWS, span, width};

const SCALARS: usize = 0x10000 - 0x800 - 128 + 0xc00;
static RATES: &[u8; ROWS * SCALARS] = include_bytes!("runs.bin");

pub(super) fn count(text: &str, index: usize, mode: Mode, budget: usize) -> Option<u64> {
    let first = text.chars().next()?;
    let w = first.len_utf8();
    let b = text.as_bytes();
    let len = b.len();
    if len != w {
        let prefix = &b[..w];
        if b.get(w..2 * w) != Some(prefix) || !len.is_multiple_of(w) || &b[len - w..] != prefix {
            return None;
        }
        if budget == len {
            if b[w..] != b[..len - w] {
                return None;
            }
        } else {
            // Check exactly the stratified windows of the underlying scorer.
            // Compare against the initial pattern at the correct UTF-8 phase.
            let step = if matches!(mode, Mode::Fast | Mode::Tiny) {
                2
            } else {
                1
            };
            for i in 0..budget / width(budget) {
                let range = span(len, budget, step, i);
                let phase = range.start % w;
                let part = &b[range];
                if part[..w] != b[phase..phase + w] || part[w..] != part[..part.len() - w] {
                    return None;
                }
            }
        }
    }
    // Basic multilingual plane excluding ASCII and surrogates, then the
    // supplementary symbols from U+1F000 up to (excluding) U+1FC00.
    let key = match first as usize {
        c @ 128..0xd800 => c - 128,
        c @ 0xe000..0x10000 => c - 128 - 0x800,
        c @ 0x1f000..0x1fc00 => c - 128 - 0x800 - 0xf000,
        _ => return None,
    };
    let rate = u128::from(RATES[index * SCALARS + key]);
    // The probe length is 48 scalars. Respect Light's non-empty count range
    // even when a reference normalizes part or all of a repeated input.
    Some(
        (rate * (len / w) as u128)
            .div_ceil(48)
            .clamp(1, len as u128) as u64,
    )
}
