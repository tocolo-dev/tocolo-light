//! Independent reference calculation over a full, unpadded byte string.
use super::{Pair128, Rolling};

fn weights() -> Vec<u8> {
    let mut data = vec![0; Pair128::WEIGHT_BYTES];
    data[..4].copy_from_slice(b"P\x10\0\x10");
    let mut state = 1309_u32;
    for (i, b) in data[8..].iter_mut().enumerate() {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let value = (state >> 26) as i16 - 32;
        *b = if i < 65536 {
            (96 + value) as u8
        } else {
            value as u8
        };
    }
    data
}

fn score<const STEP: usize>(pack: &[u8], text: &str) -> i128 {
    let b = text.as_bytes();
    let at = |i| b.get(i).copied().unwrap_or(255);
    let mut sum = if STEP == 1 && !b.is_empty() { 64 } else { 0 };
    for i in (0..b.len()).step_by(STEP) {
        let w = u32::from_le_bytes([at(i.wrapping_sub(1)), b[i], at(i + 1), at(i + 2)]);
        let pair = w as u16 as usize;
        let index = w.wrapping_mul(0x9e37_79b9) >> 16;
        sum += i128::from(pack[8 + pair]) - 64 + i128::from(pack[8 + 65536 + index as usize] as i8);
    }
    sum
}

fn split_check<const STEP: usize>(data: &[u8], text: &str) {
    let table = Pair128::from_weights(data).unwrap();
    let unit = 128 / STEP as i128;
    let expected = score::<STEP>(data, text);
    let mut incremental = Rolling::<'_, STEP>::resume(table, "", 0).unwrap();
    for k in (0..=text.len()).filter(|&k| text.is_char_boundary(k)) {
        let (before, after) = text.split_at(k);
        let first = score::<STEP>(data, before);
        let rounded = |s: i128, n: usize| {
            if n == 0 {
                0
            } else {
                ((s + unit / 2) / unit).clamp(1, n as i128) as u64
            }
        };
        // Recover the unrounded result even when each char was pushed independently.
        assert_eq!(incremental.tokens(), rounded(first, k));
        let mut copy = incremental;
        assert_eq!(copy.push(""), Some(incremental.tokens()));
        assert_eq!(copy.push(after), Some(rounded(expected, text.len())));
        let seed = k.div_ceil(3) as u64;
        let mut res = Rolling::<'_, STEP>::resume(table, before, seed).unwrap();
        assert_eq!(res.tokens(), seed);
        assert_eq!(
            res.push(after),
            Some(rounded(
                i128::from(seed) * unit + expected - first,
                text.len()
            ))
        );
        if let Some(ch) = after.chars().next() {
            incremental.push(&after[..ch.len_utf8()]).unwrap();
        }
    }
}

#[test]
fn arbitrary_cuts_agree_with_whole_string() {
    let data = weights();
    for text in [
        String::new(),
        "a".repeat(287),
        "a\nB, 世界 ! 3 🔎 e\u{0301} \\n\t{} हिंदी \0 ₽".repeat(13),
        " Q ! ☘ ".repeat(6),
    ] {
        split_check::<1>(&data, &text);
        split_check::<2>(&data, &text);
    }
}

#[test]
fn varying_offsets_and_large_chunks() {
    let data = weights();
    let table = Pair128::from_weights(&data).unwrap();
    let text = "Ω hello🦕{} 编程".repeat(32000);
    for size in [
        1, 2, 3, 7, 8, 9, 15, 16, 33, 38, 128, 1023, 4096, 23332, 96011,
    ] {
        let mut s = Rolling::<'_, 2>::resume(table, "", 0).unwrap();
        let mut i = 0;
        while i < text.len() {
            let j = text.ceil_char_boundary((i + size).min(text.len()));
            s.push(&text[i..j]).unwrap();
            i = j;
        }
        assert_eq!(s.tokens(), ((score::<2>(&data, &text) + 32) / 64) as u64);
    }
}

#[test]
fn invalid_seeds() {
    let data = weights();
    let c = Pair128::from_weights(&data).unwrap();
    for (x, tokens) in [("", 1), ("x", 0), ("xyz", 4), ("a", u64::MAX)] {
        assert!(Rolling::<'_, 2>::resume(c, x, tokens).is_none());
    }
}
