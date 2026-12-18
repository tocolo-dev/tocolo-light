//! One family-specific rate for a repeated scalar, including a single
//! occurrence. Keep this special case off the ordinary ASCII path.
use super::{Mode, span, width};
use crate::runs;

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
    let rate = runs::scalar_rate(index, first)?;
    // The probe length is 48 scalars. Respect Light's non-empty count range
    // even when a reference normalizes part or all of a repeated input.
    Some(runs::scale_rate(rate, len, w))
}
