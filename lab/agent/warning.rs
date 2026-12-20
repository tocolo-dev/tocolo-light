//! Diagnostic for complete messages only. A flag is never an exactness bound.
use super::{Counter, Pair128, Replay};

const LIMIT: usize = 16 * 1024;

pub fn repetitive(text: &str) -> bool {
    let b = text.as_bytes();
    if b.len() < LIMIT {
        return false;
    }
    let mut seen = [0_u64; 4];
    let last = (b.len() - 3) as u128;
    for j in 0..512_u32 {
        let phase = (j + 1).wrapping_mul(0x9e37_79b9) >> 16;
        let pos = ((((u128::from(j) << 16) + u128::from(phase)) * last) >> 25) as usize;
        let w = u32::from_le_bytes(b[pos..pos + 4].try_into().unwrap());
        let slot = (u64::from(w).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 56) as usize;
        seen[slot >> 6] |= 1 << (slot & 63);
    }
    seen.iter().map(|w| w.count_ones()).sum::<u32>() <= 170
}

pub fn replay(run: &Replay, c: Pair128<'_>, mode: &str, exact: Option<&Counter>) {
    let estimate = mode == "auto_restart";
    let size = mode == "length";
    let reset = estimate || mode == "restart";
    let warn = mode == "warn";
    run.serve(
        || c.stream(),
        |s, whole, added, known| {
            if let Some(count) = known {
                let seed = if estimate { c.tokens(added) } else { count };
                *s = c.resume(added, seed).unwrap();
                return seed;
            }
            let signal = if size {
                added.len() >= LIMIT
            } else {
                repetitive(added)
            };
            if warn {
                std::hint::black_box(signal);
                return s.push(added).unwrap();
            }
            if !signal {
                return s.push(added).unwrap();
            }
            let counter = exact.unwrap();
            let count = if reset {
                counter.text_tokens(whole).unwrap()
            } else {
                s.tokens() + counter.text_tokens(added).unwrap()
            };
            *s = c.resume(whole, count).unwrap();
            count
        },
    )
}

#[test]
fn warnings_are_for_long_repetitions() {
    assert!(!repetitive(&"a".repeat(LIMIT - 1)));
    assert!(repetitive(&"a".repeat(LIMIT)));
    assert!(repetitive(&"🙂Ω3".repeat(8800)));
    let mut x = 47u32;
    let s: String = (0..LIMIT)
        .map(|_| {
            x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            char::from(33 + (x >> 26) as u8)
        })
        .collect();
    assert!(!repetitive(&s));
}
