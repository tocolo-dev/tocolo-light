//! Emit small integer feature IDs. The same routine drives offline calibration
//! (increment a histogram) and inference (add the corresponding weight).

pub(crate) const FEATURES: usize = 528;
pub(crate) const SCALARS: usize = FEATURES + 128 * 128;
pub(crate) const EXPANDED: usize = SCALARS + (0x3000 - 128);
pub(crate) const REPEAT: usize = 316;
pub(crate) const LOWER: usize = 0;
pub(crate) const UPPER: usize = 1;
const DIGIT: usize = 2;
const SPACE: usize = 3;
const LF: usize = 4;
const TAB: usize = 5;
const OTHER: usize = 14;

pub(crate) const fn class(b: u8) -> u8 {
    match b {
        b'a'..=b'z' => LOWER as u8,
        b'A'..=b'Z' => UPPER as u8,
        b'0'..=b'9' => DIGIT as u8,
        b' ' => SPACE as u8,
        b'\n' => LF as u8,
        b'\t' => TAB as u8,
        b'_' => 6,
        b'"' | b'\'' | b'`' => 7,
        b'-' | b'/' | b'\\' => 8,
        b'.' => 9,
        b'{' | b'}' | b'(' | b')' | b'[' | b']' => 10,
        b'!'..=b'~' => match b {
            b',' | b':' | b';' => 12,
            _ => 11,
        },
        0..=127 => 13,
        _ => OTHER as u8,
    }
}
const CLASS: [u8; 256] = {
    let mut a = [0; 256];
    let mut i = 0;
    while i < 256 {
        a[i] = class(i as u8);
        i += 1;
    }
    a
};

// Two bits per Han, Hangul or pictographic scalar. Higher tiers are more
// likely to split across token boundaries (see lab/tiers.py).
const TIERS: &[u8; 8553] = include_bytes!("tiers.bin");

fn tier(index: usize) -> usize {
    ((TIERS[index >> 2] >> ((index & 3) * 2)) & 3) as usize
}

#[inline]
fn script(c: char) -> usize {
    if (c as u32) < 0x3000 {
        SCALARS + (c as usize - 128)
    } else {
        script_group(c)
    }
}

pub(crate) fn script_group(c: char) -> usize {
    444 + match c as u32 {
        0x80..=0xbf => 0,
        0xc0..=0xff => 1,
        0x100..=0x2ff => 2,
        0x300..=0x36f | 0x1ab0..=0x1aff => 3,
        0x370..=0x3ff | 0x1f00..=0x1fff => 4,
        0x430..=0x44f => 5,
        0x410..=0x42f => 48,
        0x400..=0x52f => 49,
        0x590..=0x5ff => 6,
        0x600..=0x8ff => 7,
        0x900..=0x97f => 8,
        0x980..=0x9ff => 9,
        0xb80..=0xbff => 10,
        0xa00..=0xa7f => 11,
        0xa80..=0xaff => 50,
        0xb00..=0xb7f => 51,
        0xc00..=0xc7f => 52,
        0xc80..=0xcff => 53,
        0xd00..=0xd7f => 54,
        0xd80..=0xdff => 55,
        0xe00..=0xe7f => 12,
        0x10a0..=0x10ff => 13,
        0x1100..=0x11ff | 0x3130..=0x318f => 14,
        0x1e00..=0x1eff => 15,
        0x200d => 16,
        0x2000..=0x206f => 17,
        0x2070..=0x24ff => 18,
        0x2500..=0x25ff => 19,
        0x2600..=0x27ff => 20,
        0x3000..=0x303f | 0xff00..=0xffef => 21,
        0x3040..=0x309f => 22,
        0x30a0..=0x30ff => 23,
        0x4e00..=0x9fff => 36 + tier(c as usize - 0x4e00),
        0xf900..=0xfaff => 24,
        0xac00..=0xd7a3 => 40 + tier(0x5200 + (c as usize - 0xac00)),
        0xfe00..=0xfe0f => 26,
        0x1f1e6..=0x1f1ff => 27,
        0x1f3fb..=0x1f3ff => 28,
        0x1f300..=0x1faff => 44 + tier(0x7da4 + (c as usize - 0x1f300)),
        0x1f000..=0x1f2ff => 30,
        0x3400..=0x4dbf | 0x20000..=0x323af => 31,
        0x10000.. => 32,
        _ => 33,
    }
}

#[inline(always)]
fn edge(a: u8, b: u8, c: u8) -> usize {
    if (a == b) & (b == c) {
        REPEAT + c as usize
    } else {
        FEATURES + ((((b as usize) << 7) | c as usize) & 16383)
    }
}

#[inline(always)]
fn ascii(text: &[u8], mut x: u8, mut y: u8, mut emit: impl FnMut(usize)) {
    let (chunks, rest) = text.as_chunks::<8>();
    for &[a, b, c, d, e, f, g, h] in chunks {
        let word = u64::from_le_bytes([a, b, c, d, e, f, g, h]);
        // ASCII lanes cannot carry. The high bit of b+31 is set for
        // b>=97 and that of b+5 for b>=123. Discount uniform runs.
        let mask = 0x8080_8080_8080_8080;
        let letters = (word + 0x1f1f_1f1f_1f1f_1f1f) & !(word + 0x0505_0505_0505_0505);
        if letters & mask == mask && word != u64::from_le_bytes([a; 8]) {
            emit(478);
        }
        emit(edge(x, y, a));
        emit(edge(y, a, b));
        emit(edge(a, b, c));
        emit(edge(b, c, d));
        emit(edge(c, d, e));
        emit(edge(d, e, f));
        emit(edge(e, f, g));
        emit(edge(f, g, h));
        x = g;
        y = h;
    }
    for &b in rest {
        emit(edge(x, y, b));
        x = y;
        y = b;
    }
}

// The sample includes only transitions ending inside the selected range.
// A previous Unicode scalar is represented by its last UTF-8 byte (>= 128).
pub(crate) fn interior(text: &str, mut prior: u8, mut last: u8, mut emit: impl FnMut(usize)) {
    if last.is_ascii() && text.is_ascii() {
        return ascii(text.as_bytes(), prior, last, emit);
    }
    for ch in text.chars() {
        if !ch.is_ascii() {
            if last.is_ascii() {
                emit(286 + CLASS[last as usize] as usize);
                let start = match ch as u32 {
                    0x370..=0x3ff => 0,
                    0x400..=0x52f => 1,
                    0x590..=0x5ff => 2,
                    0x600..=0x8ff => 3,
                    0x900..=0xdff => 4,
                    0xe00..=0xe7f => 5,
                    0x3040..=0x30ff => 6,
                    0x4e00..=0x9fff => 7,
                    0xac00..=0xd7af => 8,
                    0x1f000..=0x1faff => 9,
                    _ => 10,
                };
                emit(500 + start);
            }
            emit(script(ch));
            last = 128;
            continue;
        }
        let b = ch as u8;
        if last.is_ascii() {
            emit(edge(prior, last, b));
        } else {
            emit(301 + CLASS[b as usize] as usize);
        }
        prior = last;
        last = b;
    }
}

// For a short sequence of ordinary words, account for the higher chance
// each fits a single piece. Keep code, acronyms and irregular spacing on
// the general path. The loop never examines more than 32 bytes.
fn phrase(bytes: &[u8], mut emit: impl FnMut(usize)) {
    let (words, punctuation) = match bytes.split_last() {
        Some((b'.' | b'!' | b'?', rest)) => (rest, true),
        _ => (bytes, false),
    };
    let mut count = 0;
    let mut long = 0;
    for word in words.split(|&b| b == b' ') {
        if word.is_empty()
            || !word[0].is_ascii_alphabetic()
            || !word[1..].iter().all(u8::is_ascii_lowercase)
        {
            return;
        }
        count += 1;
        long += usize::from(word.len() >= 8);
    }
    emit(511 + count.min(7));
    if punctuation {
        emit(519);
    }
    for _ in 0..long {
        emit(520);
    }
}

pub(crate) fn ends(text: &str, mut emit: impl FnMut(usize)) -> usize {
    if text.is_empty() {
        return 0;
    }
    let data = text.as_bytes();
    if data.len() <= 32 && data[0].is_ascii_alphabetic() {
        phrase(data, &mut emit);
    }
    emit(256 + CLASS[data[0] as usize] as usize);
    emit(271 + CLASS[data[data.len() - 1] as usize] as usize);
    if data[0].is_ascii() {
        return 1;
    }
    let ch = text.chars().next().unwrap();
    emit(script(ch));
    ch.len_utf8()
}

pub(crate) fn scan(text: &str, mut emit: impl FnMut(usize)) {
    let start = ends(text, &mut emit);
    if start < text.len() {
        interior(&text[start..], 128, text.as_bytes()[start - 1], emit);
    }
}
