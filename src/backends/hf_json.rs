//! Fast zero-copy and parallel RFC-8259 scanner for Hugging Face `tokenizer.json` payloads.
//!
//! Splits out the large `"model"."vocab"` and `"model"."merges"` sections without full
//! single-threaded `serde_json` deserialization, delegating all small metadata fields
//! (`added_tokens`, `normalizer`, `pre_tokenizer`, `model` options) and every escaped string
//! (`\uXXXX`, surrogates, escapes) directly to `serde_json` for 100% RFC-8259 fidelity.
//! Any unexpected, duplicate, or malformed syntax returns `None` so callers fall back to
//! `serde_json::from_slice` with identical error semantics.

use rustc_hash::FxHashMap;
use std::borrow::Cow;

pub(crate) struct HfModelSections<'a> {
    /// Complete JSON payload with `"model"."vocab"` and `"model"."merges"` replaced by empty
    /// containers (`{}` / `[]`), preserving every other byte verbatim for `serde_json`.
    pub(crate) meta_json: Vec<u8>,
    /// Raw byte slice of `"model"."vocab"` (`{...}` or `[...]`).
    pub(crate) vocab_raw: &'a [u8],
    /// Raw byte slice of `"model"."merges"` (`[...]`), if present.
    pub(crate) merges_raw: Option<&'a [u8]>,
}

/// One independent slice of a `"merges"` JSON array ready for serial or parallel resolution.
pub(crate) struct MergeChunk<'a> {
    bytes: &'a [u8],
    pair_mode: bool,
    expect_trailing_comma: bool,
}

#[inline(always)]
fn skip_ws(b: &[u8], mut i: usize) -> usize {
    while i < b.len() && matches!(b[i], b' ' | b'\t' | b'\r' | b'\n') {
        i += 1;
    }
    i
}

#[inline(always)]
fn trim_ws(mut b: &[u8]) -> &[u8] {
    while let Some(&first) = b.first() {
        if matches!(first, b' ' | b'\t' | b'\r' | b'\n') {
            b = &b[1..];
        } else {
            break;
        }
    }
    while let Some(&last) = b.last() {
        if matches!(last, b' ' | b'\t' | b'\r' | b'\n') {
            b = &b[..b.len() - 1];
        } else {
            break;
        }
    }
    b
}

#[inline(always)]
fn skip_string(b: &[u8], mut i: usize) -> Option<usize> {
    if b.get(i) != Some(&b'"') {
        return None;
    }
    i += 1;
    while i < b.len() {
        let rel = memchr::memchr2(b'"', b'\\', &b[i..])?;
        i += rel;
        if b[i] == b'"' {
            return Some(i + 1);
        }
        i += 2;
    }
    None
}

fn skip_value(b: &[u8], start: usize) -> Option<usize> {
    let mut i = skip_ws(b, start);
    let first = *b.get(i)?;
    match first {
        b'"' => skip_string(b, i),
        b'{' | b'[' => {
            let (open, close) = if first == b'{' {
                (b'{', b'}')
            } else {
                (b'[', b']')
            };
            let mut depth = 1usize;
            i += 1;
            while i < b.len() && depth > 0 {
                let rel = memchr::memchr3(b'"', open, close, &b[i..])?;
                i += rel;
                let c = b[i];
                if c == b'"' {
                    i = skip_string(b, i)?;
                } else if c == open {
                    depth += 1;
                    if depth > 256 {
                        return None;
                    }
                    i += 1;
                } else {
                    depth -= 1;
                    i += 1;
                }
            }
            (depth == 0).then_some(i)
        }
        _ => {
            while i < b.len() && !matches!(b[i], b' ' | b'\t' | b'\r' | b'\n' | b',' | b'}' | b']')
            {
                i += 1;
            }
            (i > start).then_some(i)
        }
    }
}

#[inline(always)]
fn read_unescaped_key(b: &[u8], i: usize) -> Option<(&[u8], usize)> {
    if b.get(i) != Some(&b'"') {
        return None;
    }
    let k_end = skip_string(b, i)?;
    let key = &b[i + 1..k_end - 1];
    if memchr::memchr(b'\\', key).is_some() {
        return None;
    }
    let colon = skip_ws(b, k_end);
    if b.get(colon) != Some(&b':') {
        return None;
    }
    Some((key, skip_ws(b, colon + 1)))
}

/// Fast-skip a pretty-printed `"vocab"` or `"merges"` container by locating `\n<indent><close>`
/// via `memchr::memmem`. Validated later when the container bytes are parsed and `meta_json`
/// is deserialized by `serde_json` (a false match cleanly triggers fallback).
fn find_indented_close(bytes: &[u8], key_pos: usize, val_start: usize, close: u8) -> Option<usize> {
    if !matches!(bytes.get(val_start + 1), Some(b'\n' | b'\r')) {
        return None;
    }
    let mut p = key_pos;
    while p > 0 && bytes[p - 1] == b' ' {
        p -= 1;
    }
    if p == 0 || bytes[p - 1] != b'\n' {
        return None;
    }
    let indent = key_pos - p;
    if indent > 16 {
        return None;
    }
    let mut needle = [b' '; 18];
    needle[0] = b'\n';
    needle[indent + 1] = close;
    let needle_len = indent + 2;
    let rel = memchr::memmem::find(&bytes[val_start + 1..], &needle[..needle_len])?;
    Some(val_start + 1 + rel + needle_len)
}

fn find_section_end(bytes: &[u8], key_pos: usize, val_start: usize, close: u8) -> Option<usize> {
    let first_inner = skip_ws(bytes, val_start + 1);
    if bytes.get(first_inner) == Some(&close) {
        return Some(first_inner + 1);
    }
    find_indented_close(bytes, key_pos, val_start, close).or_else(|| skip_value(bytes, val_start))
}

/// Extract raw `"model"."vocab"` and optional `"model"."merges"` byte ranges and build a small
/// `meta_json` document for `serde_json` metadata parsing.
pub(crate) fn extract_hf_model_sections(bytes: &[u8]) -> Option<HfModelSections<'_>> {
    let mut i = skip_ws(bytes, 0);
    if bytes.get(i) != Some(&b'{') {
        return None;
    }
    i = skip_ws(bytes, i + 1);
    if bytes.get(i) == Some(&b'}') {
        return None;
    }

    let mut seen_model = false;
    let mut vocab_span: Option<(usize, usize, u8)> = None;
    let mut merges_span: Option<(usize, usize)> = None;

    loop {
        let (key, v_start) = read_unescaped_key(bytes, i)?;
        if key == b"model" {
            if seen_model || bytes.get(v_start) != Some(&b'{') {
                return None;
            }
            seen_model = true;
            let mut mi = skip_ws(bytes, v_start + 1);
            if bytes.get(mi) == Some(&b'}') {
                return None;
            }
            loop {
                let mkey_pos = mi;
                let (mkey, mv_start) = read_unescaped_key(bytes, mi)?;
                let mv_end = if mkey == b"vocab" {
                    if vocab_span.is_some() {
                        return None;
                    }
                    let open = *bytes.get(mv_start)?;
                    let close = match open {
                        b'{' => b'}',
                        b'[' => b']',
                        _ => return None,
                    };
                    let end = find_section_end(bytes, mkey_pos, mv_start, close)?;
                    vocab_span = Some((mv_start, end, open));
                    end
                } else if mkey == b"merges" {
                    if merges_span.is_some() || bytes.get(mv_start) != Some(&b'[') {
                        return None;
                    }
                    let end = find_section_end(bytes, mkey_pos, mv_start, b']')?;
                    merges_span = Some((mv_start, end));
                    end
                } else {
                    skip_value(bytes, mv_start)?
                };
                mi = skip_ws(bytes, mv_end);
                match *bytes.get(mi)? {
                    b',' => mi = skip_ws(bytes, mi + 1),
                    b'}' => {
                        i = skip_ws(bytes, mi + 1);
                        break;
                    }
                    _ => return None,
                }
            }
        } else {
            let v_end = skip_value(bytes, v_start)?;
            i = skip_ws(bytes, v_end);
        }
        match *bytes.get(i)? {
            b',' => i = skip_ws(bytes, i + 1),
            b'}' => {
                if skip_ws(bytes, i + 1) != bytes.len() {
                    return None;
                }
                break;
            }
            _ => return None,
        }
    }

    let (vs, ve, v_open) = vocab_span?;
    let v_placeholder: &[u8] = if v_open == b'{' { b"{}" } else { b"[]" };
    let mut holes: [(usize, usize, &[u8]); 2] = [(vs, ve, v_placeholder), (0, 0, b"")];
    let hole_count = if let Some((ms, me)) = merges_span {
        holes[1] = (ms, me, b"[]");
        if holes[1].0 < holes[0].0 {
            holes.swap(0, 1);
        }
        2
    } else {
        1
    };

    let removed: usize = holes[..hole_count].iter().map(|(s, e, _)| e - s).sum();
    let mut meta_json = Vec::with_capacity(bytes.len().saturating_sub(removed) + 8);
    let mut cursor = 0usize;
    for &(s, e, placeholder) in &holes[..hole_count] {
        meta_json.extend_from_slice(&bytes[cursor..s]);
        meta_json.extend_from_slice(placeholder);
        cursor = e;
    }
    meta_json.extend_from_slice(&bytes[cursor..]);

    Some(HfModelSections {
        meta_json,
        vocab_raw: &bytes[vs..ve],
        merges_raw: merges_span.map(|(ms, me)| &bytes[ms..me]),
    })
}

#[inline(always)]
fn hex_nibble(b: u8) -> Option<u16> {
    match b {
        b'0'..=b'9' => Some(u16::from(b - b'0')),
        b'a'..=b'f' => Some(u16::from(b - b'a' + 10)),
        b'A'..=b'F' => Some(u16::from(b - b'A' + 10)),
        _ => None,
    }
}

#[inline(always)]
fn parse_hex4(bytes: &[u8], pos: usize) -> Option<u16> {
    let chunk = bytes.get(pos..pos + 4)?;
    let d0 = hex_nibble(chunk[0])?;
    let d1 = hex_nibble(chunk[1])?;
    let d2 = hex_nibble(chunk[2])?;
    let d3 = hex_nibble(chunk[3])?;
    Some((d0 << 12) | (d1 << 8) | (d2 << 4) | d3)
}

/// Single-pass exact RFC-8259 JSON string unescaper starting from the first `\` at `first_slash`
/// inside a validated UTF-8 slice `s` whose string interior begins at `start`. Appends the
/// decoded string into `dst` and returns the byte offset immediately after the closing `"`.
fn unescape_json_str_from(
    s: &str,
    start: usize,
    first_slash: usize,
    dst: &mut String,
) -> Option<usize> {
    let bytes = s.as_bytes();
    if first_slash > start {
        if bytes[start..first_slash].iter().any(|&b| b < 0x20) {
            return None;
        }
        dst.push_str(&s[start..first_slash]);
    }
    let mut i = first_slash;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'"' {
            return Some(i + 1);
        }
        if b == b'\\' {
            let esc = *bytes.get(i + 1)?;
            match esc {
                b'"' => {
                    dst.push('"');
                    i += 2;
                }
                b'\\' => {
                    dst.push('\\');
                    i += 2;
                }
                b'/' => {
                    dst.push('/');
                    i += 2;
                }
                b'b' => {
                    dst.push('\x08');
                    i += 2;
                }
                b'f' => {
                    dst.push('\x0c');
                    i += 2;
                }
                b'n' => {
                    dst.push('\n');
                    i += 2;
                }
                b'r' => {
                    dst.push('\r');
                    i += 2;
                }
                b't' => {
                    dst.push('\t');
                    i += 2;
                }
                b'u' => {
                    let u1 = parse_hex4(bytes, i + 2)?;
                    if (0xD800..=0xDBFF).contains(&u1) {
                        if bytes.get(i + 6) != Some(&b'\\') || bytes.get(i + 7) != Some(&b'u') {
                            return None;
                        }
                        let u2 = parse_hex4(bytes, i + 8)?;
                        if !(0xDC00..=0xDFFF).contains(&u2) {
                            return None;
                        }
                        let cp =
                            0x10000 + ((u32::from(u1 - 0xD800) << 10) | u32::from(u2 - 0xDC00));
                        dst.push(char::from_u32(cp)?);
                        i += 12;
                    } else if (0xDC00..=0xDFFF).contains(&u1) {
                        return None;
                    } else {
                        dst.push(char::from_u32(u32::from(u1))?);
                        i += 6;
                    }
                }
                _ => return None,
            }
        } else {
            let run_start = i;
            while i < bytes.len() {
                let c = bytes[i];
                if c == b'"' || c == b'\\' {
                    break;
                }
                if c < 0x20 {
                    return None;
                }
                i += 1;
            }
            if !s.is_char_boundary(i) {
                return None;
            }
            dst.push_str(&s[run_start..i]);
        }
    }
    None
}

#[inline(always)]
fn parse_json_str(s: &str, pos: usize) -> Option<(Cow<'_, str>, usize)> {
    let bytes = s.as_bytes();
    if bytes.get(pos) != Some(&b'"') {
        return None;
    }
    let start = pos + 1;
    let rel = memchr::memchr2(b'"', b'\\', &bytes[start..])?;
    let hit = start + rel;
    if bytes[hit] == b'"' {
        let raw = &s[start..hit];
        if raw.bytes().any(|b| b < 0x20) {
            return None;
        }
        return Some((Cow::Borrowed(raw), hit + 1));
    }
    let mut owned = String::with_capacity(16);
    let next = unescape_json_str_from(s, start, hit, &mut owned)?;
    Some((Cow::Owned(owned), next))
}

#[inline(always)]
fn parse_json_str_into<'a>(
    s: &'a str,
    pos: usize,
    scratch: &'a mut String,
) -> Option<(&'a str, usize)> {
    let bytes = s.as_bytes();
    if bytes.get(pos) != Some(&b'"') {
        return None;
    }
    let start = pos + 1;
    let rel = memchr::memchr2(b'"', b'\\', &bytes[start..])?;
    let hit = start + rel;
    if bytes[hit] == b'"' {
        let raw = &s[start..hit];
        if raw.bytes().any(|b| b < 0x20) {
            return None;
        }
        return Some((raw, hit + 1));
    }
    scratch.clear();
    let next = unescape_json_str_from(s, start, hit, scratch)?;
    Some((scratch.as_str(), next))
}

#[inline(always)]
fn parse_u32(bytes: &[u8], pos: usize) -> Option<(u32, usize)> {
    let first = *bytes.get(pos)?;
    if !first.is_ascii_digit() {
        return None;
    }
    if first == b'0' {
        if let Some(&next) = bytes.get(pos + 1)
            && (next.is_ascii_digit() || matches!(next, b'.' | b'e' | b'E'))
        {
            return None;
        }
        return Some((0, pos + 1));
    }
    let mut val = (first - b'0') as u32;
    let mut i = pos + 1;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        val = val.checked_mul(10)?.checked_add((bytes[i] - b'0') as u32)?;
        i += 1;
    }
    if let Some(&next) = bytes.get(i)
        && matches!(next, b'.' | b'e' | b'E')
    {
        return None;
    }
    Some((val, i))
}

#[inline(always)]
fn parse_f64(s: &str, pos: usize) -> Option<(f64, usize)> {
    const POW10: [f64; 23] = [
        1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15, 1e16,
        1e17, 1e18, 1e19, 1e20, 1e21, 1e22,
    ];
    let bytes = s.as_bytes();
    let mut i = pos;
    let neg = if bytes.get(i) == Some(&b'-') {
        i += 1;
        true
    } else {
        false
    };
    let mut mantissa = 0u64;
    let mut sig_digits = 0u32;
    match *bytes.get(i)? {
        b'0' => i += 1,
        b @ b'1'..=b'9' => {
            mantissa = u64::from(b - b'0');
            sig_digits = 1;
            i += 1;
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                if sig_digits < 16 {
                    mantissa = mantissa * 10 + u64::from(bytes[i] - b'0');
                }
                sig_digits += 1;
                i += 1;
            }
        }
        _ => return None,
    }
    let mut frac_digits = 0u32;
    if bytes.get(i) == Some(&b'.') {
        i += 1;
        if !bytes.get(i).is_some_and(u8::is_ascii_digit) {
            return None;
        }
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            let d = bytes[i] - b'0';
            if sig_digits > 0 || d != 0 {
                if sig_digits < 16 {
                    mantissa = mantissa * 10 + u64::from(d);
                }
                sig_digits += 1;
            }
            frac_digits += 1;
            i += 1;
        }
    }
    let mut has_exp = false;
    if matches!(bytes.get(i), Some(b'e' | b'E')) {
        has_exp = true;
        i += 1;
        if matches!(bytes.get(i), Some(b'+' | b'-')) {
            i += 1;
        }
        if !bytes.get(i).is_some_and(u8::is_ascii_digit) {
            return None;
        }
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            i += 1;
        }
    }
    // Exact Clinger fast path: `mantissa < 10^15 < 2^53` and `10^frac_digits <= 10^22` are both
    // exactly representable in IEEE-754 `f64`, so a single division yields bit-identical rounding.
    if !has_exp && sig_digits <= 15 && frac_digits <= 22 {
        let mut val = (mantissa as f64) / POW10[frac_digits as usize];
        if neg {
            val = -val;
        }
        return Some((val, i));
    }
    let val = s[pos..i].parse::<f64>().ok()?;
    val.is_finite().then_some((val, i))
}

/// Find pretty-printed `\n` split positions where the last non-whitespace byte before `\n`
/// is `,` (and when `preceding` is `Some(ch)`, preceded by `ch`). In RFC-8259 JSON, `\n` never
/// appears inside a string literal, so every returned byte offset is an exact entry boundary
/// and a guaranteed UTF-8 char boundary.
#[cfg(feature = "parallel")]
fn find_pretty_entry_splits(
    inner: &[u8],
    min_chunk_bytes: usize,
    preceding: Option<u8>,
) -> Vec<usize> {
    let n = inner.len();
    let threads = rayon::current_num_threads();
    if threads <= 1 || n < min_chunk_bytes.saturating_mul(2) {
        return Vec::new();
    }
    let max_chunks = (n / min_chunk_bytes).min(threads.saturating_mul(2)).min(64);
    if max_chunks < 2 {
        return Vec::new();
    }
    let target = n / max_chunks;
    let window = (target / 2).clamp(4_096, 131_072);
    let mut splits = Vec::with_capacity(max_chunks + 1);
    splits.push(0);
    let mut next_target = target;
    while next_target + (min_chunk_bytes / 2) < n {
        let lim = (next_target + window).min(n.saturating_sub(1));
        let mut scan = next_target;
        let mut found = None;
        while scan < lim {
            let Some(rel) = memchr::memchr(b'\n', &inner[scan..lim]) else {
                break;
            };
            let nl = scan + rel;
            let mut p = nl;
            while p > 0 && matches!(inner[p - 1], b' ' | b'\t' | b'\r') {
                p -= 1;
            }
            if p > 0 && inner[p - 1] == b',' {
                let mut ok = true;
                if let Some(req) = preceding {
                    let mut q = p - 1;
                    while q > 0 && matches!(inner[q - 1], b' ' | b'\t' | b'\r') {
                        q -= 1;
                    }
                    ok = q > 0 && inner[q - 1] == req;
                }
                if ok {
                    found = Some(nl + 1);
                    break;
                }
            }
            scan = nl + 1;
        }
        if let Some(cut) = found {
            splits.push(cut);
            next_target = cut + target;
        } else {
            next_target += target;
        }
    }
    splits.push(n);
    splits
}

#[inline(always)]
fn pack_inline_8(bytes: &[u8]) -> u64 {
    let len = bytes.len();
    debug_assert!((1..=8).contains(&len));
    if let Some(exact) = bytes.first_chunk::<8>() {
        u64::from_le_bytes(*exact)
    } else if let (Some(first), Some(last)) = (bytes.first_chunk::<4>(), bytes.last_chunk::<4>()) {
        u64::from(u32::from_le_bytes(*first))
            | (u64::from(u32::from_le_bytes(*last)) << (8 * (len - 4)))
    } else if len >= 2 {
        u64::from(bytes[0])
            | (u64::from(bytes[1]) << 8)
            | (u64::from(bytes[len - 1]) << (8 * (len - 1)))
    } else {
        u64::from(bytes[0])
    }
}

#[inline(always)]
fn hash_inline_8(packed: u64, len: u64, seed: u64) -> u64 {
    const K: u64 = 0x517c_c1b7_2722_0a95;
    let mut h = (packed ^ seed).wrapping_mul(K);
    h = (h ^ len).wrapping_mul(0xff51_afd7_ed55_8ccd);
    h ^ (h >> 33)
}

#[inline(always)]
fn hash_vocab_key(bytes: &[u8], seed: u64) -> u64 {
    const K: u64 = 0x517c_c1b7_2722_0a95;
    let len = bytes.len();
    let mut h = seed ^ (len as u64).wrapping_mul(K);
    if len >= 8 {
        let (chunks, rem) = bytes.as_chunks::<8>();
        for &c in chunks {
            h = (h ^ u64::from_le_bytes(c)).wrapping_mul(K);
            h ^= h >> 33;
        }
        if !rem.is_empty() {
            let last = u64::from_le_bytes(*bytes.last_chunk::<8>().unwrap());
            h = (h ^ last).wrapping_mul(K);
            h ^= h >> 33;
        }
    } else if len >= 4 {
        let lo = u32::from_le_bytes(*bytes.first_chunk::<4>().unwrap()) as u64;
        let hi = u32::from_le_bytes(*bytes.last_chunk::<4>().unwrap()) as u64;
        h = (h ^ (lo | (hi << 32))).wrapping_mul(K);
        h ^= h >> 33;
    } else if len > 0 {
        let tail = u64::from(bytes[0])
            | (u64::from(bytes[len >> 1]) << 8)
            | (u64::from(bytes[len - 1]) << 16);
        h = (h ^ tail).wrapping_mul(K);
        h ^= h >> 33;
    }
    h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
    h ^ (h >> 33)
}

const VOCAB_KIND_EMPTY: u32 = 0;
const VOCAB_KIND_LONG: u32 = 9;

/// 16-byte cache-line-aligned all-zero slot (`calloc`-friendly):
/// - `kind == 0`: empty slot
/// - `kind in 1..=8`: inline `1..=8`-byte UTF-8 key in `key_or_tag_idx` + direct `id` (1 cache hit!)
/// - `kind == 9`: out-of-line key (`key_or_tag_idx = (hash_tag32 << 32) | entry_idx`)
#[derive(Clone, Copy)]
#[repr(C, align(16))]
struct VocabSlot {
    key_or_tag_idx: u64,
    id: u32,
    kind: u32,
}

impl VocabSlot {
    const EMPTY: Self = Self {
        key_or_tag_idx: 0,
        id: 0,
        kind: VOCAB_KIND_EMPTY,
    };
}

#[inline(always)]
fn make_vocab_slot(bytes: &[u8], idx: usize, id: u32, seed: u64) -> (u64, VocabSlot) {
    let len = bytes.len();
    if (1..=8).contains(&len) {
        let packed = pack_inline_8(bytes);
        let h = hash_inline_8(packed, len as u64, seed);
        (
            h,
            VocabSlot {
                key_or_tag_idx: packed,
                id,
                kind: len as u32,
            },
        )
    } else {
        let h = hash_vocab_key(bytes, seed);
        let tag_idx = (h & 0xffff_ffff_0000_0000) | (idx as u64);
        (
            h,
            VocabSlot {
                key_or_tag_idx: tag_idx,
                id,
                kind: VOCAB_KIND_LONG,
            },
        )
    }
}

fn dedup_entries_last_wins<'a>(entries: Vec<(Cow<'a, str>, u32)>) -> Vec<(Cow<'a, str>, u32)> {
    let mut seen: rustc_hash::FxHashSet<Cow<'a, str>> =
        rustc_hash::FxHashSet::with_capacity_and_hasher(entries.len(), Default::default());
    let mut kept_rev = Vec::with_capacity(entries.len());
    for (k, id) in entries.into_iter().rev() {
        if seen.insert(k.clone()) {
            kept_rev.push((k, id));
        }
    }
    kept_rev.reverse();
    kept_rev
}

/// Compact read-only vocabulary lookup (`&str -> u32`) built from parallel JSON chunks via
/// 16-bucket open addressing, all-zero `calloc` storage, and inline `<= 8`-byte keys (turning
/// ~80–90% of BPE merge lookups into a single cache-line read), preserving exact last-key-wins
/// semantics on duplicate keys.
pub(crate) struct FastVocab<'a> {
    entries: Vec<(Cow<'a, str>, u32)>,
    slots: Vec<VocabSlot>,
    mask: usize,
    seed: u64,
}

impl<'a> FastVocab<'a> {
    pub(crate) fn empty() -> Self {
        Self {
            entries: Vec::new(),
            slots: vec![VocabSlot::EMPTY; 16],
            mask: 15,
            seed: crate::backends::bpe::random_hash_seed(),
        }
    }

    pub(crate) fn from_fx_map(map: FxHashMap<Cow<'a, str>, u32>) -> Self {
        let entries: Vec<(Cow<'a, str>, u32)> = map.into_iter().collect();
        Self::from_entries_serial(entries)
    }

    fn from_entries_serial(entries: Vec<(Cow<'a, str>, u32)>) -> Self {
        if entries.is_empty() {
            return Self::empty();
        }
        let cap = entries
            .len()
            .saturating_mul(8)
            .checked_div(5)
            .unwrap_or(16)
            .max(16)
            .next_power_of_two();
        let mask = cap - 1;
        let seed = crate::backends::bpe::random_hash_seed();
        let mut slots = vec![VocabSlot::EMPTY; cap];
        let mut has_duplicates = false;
        for (idx, (key, id)) in entries.iter().enumerate() {
            let kb = key.as_bytes();
            let (h, new_slot) = make_vocab_slot(kb, idx, *id, seed);
            let mut pos = (h as usize) & mask;
            loop {
                let s = slots[pos];
                if s.kind == VOCAB_KIND_EMPTY {
                    slots[pos] = new_slot;
                    break;
                }
                if s.kind == new_slot.kind {
                    let matched = if new_slot.kind != VOCAB_KIND_LONG {
                        s.key_or_tag_idx == new_slot.key_or_tag_idx
                    } else if (s.key_or_tag_idx & 0xffff_ffff_0000_0000)
                        == (new_slot.key_or_tag_idx & 0xffff_ffff_0000_0000)
                    {
                        let prev_idx = (s.key_or_tag_idx as u32) as usize;
                        entries[prev_idx].0.as_bytes() == kb
                    } else {
                        false
                    };
                    if matched {
                        slots[pos] = new_slot;
                        has_duplicates = true;
                        break;
                    }
                }
                pos = (pos + 1) & mask;
            }
        }
        if has_duplicates {
            return Self::from_entries_serial(dedup_entries_last_wins(entries));
        }
        Self {
            entries,
            slots,
            mask,
            seed,
        }
    }

    #[cfg(feature = "parallel")]
    fn from_chunks_parallel(chunks: Vec<Vec<(Cow<'a, str>, u32)>>) -> Self {
        use rayon::prelude::*;
        let total: usize = chunks.iter().map(Vec::len).sum();
        if total == 0 {
            return Self::empty();
        }
        if total < 32_768 || chunks.len() < 2 || rayon::current_num_threads() <= 1 {
            let mut entries = Vec::with_capacity(total);
            for chunk in chunks {
                entries.extend(chunk);
            }
            return Self::from_entries_serial(entries);
        }
        let cap = total
            .saturating_mul(8)
            .checked_div(5)
            .unwrap_or(16)
            .max(16)
            .next_power_of_two();
        let mask = cap - 1;
        let seed = crate::backends::bpe::random_hash_seed();
        const BUCKETS: usize = 16;
        const BUCKET_BITS: u32 = 4;
        let shift = cap.ilog2() - BUCKET_BITS;
        let bucket_cap = cap >> BUCKET_BITS;

        let mut bases = Vec::with_capacity(chunks.len());
        let mut running = 0usize;
        for chunk in &chunks {
            bases.push(running);
            running += chunk.len();
        }

        type BucketEntry = (VocabSlot, u32, u32);
        let per_chunk: Vec<[Vec<BucketEntry>; BUCKETS]> = chunks
            .par_iter()
            .zip(bases.par_iter().copied())
            .map(|(chunk, base)| {
                let est = (chunk.len() / BUCKETS).max(16);
                let mut buckets: [Vec<BucketEntry>; BUCKETS] =
                    std::array::from_fn(|_| Vec::with_capacity(est));
                for (i, (key, id)) in chunk.iter().enumerate() {
                    let (h, slot) = make_vocab_slot(key.as_bytes(), base + i, *id, seed);
                    let pos = (h as usize) & mask;
                    let b = pos >> shift;
                    buckets[b].push((slot, (base + i) as u32, (pos - (b << shift)) as u32));
                }
                buckets
            })
            .collect();

        let mut entries = Vec::with_capacity(total);
        for chunk in chunks {
            entries.extend(chunk);
        }

        let mut slots = vec![VocabSlot::EMPTY; cap];
        let entries_ref = &entries;
        type OverflowItem = (VocabSlot, u32, usize);
        type BucketOut = (bool, Vec<OverflowItem>);
        let bucket_results: Vec<BucketOut> = slots
            .par_chunks_mut(bucket_cap)
            .enumerate()
            .map(|(b, slice)| {
                let mut dup = false;
                let mut overflow = Vec::new();
                let next_bucket_start = ((b + 1) * bucket_cap) & mask;
                for chunk_buckets in &per_chunk {
                    for &(new_slot, idx_u32, local_pos) in &chunk_buckets[b] {
                        let mut pos = local_pos as usize;
                        loop {
                            if pos == bucket_cap {
                                overflow.push((new_slot, idx_u32, next_bucket_start));
                                break;
                            }
                            let s = slice[pos];
                            if s.kind == VOCAB_KIND_EMPTY {
                                slice[pos] = new_slot;
                                break;
                            }
                            if s.kind == new_slot.kind {
                                let matched = if new_slot.kind != VOCAB_KIND_LONG {
                                    s.key_or_tag_idx == new_slot.key_or_tag_idx
                                } else if (s.key_or_tag_idx & 0xffff_ffff_0000_0000)
                                    == (new_slot.key_or_tag_idx & 0xffff_ffff_0000_0000)
                                {
                                    let prev_idx = (s.key_or_tag_idx as u32) as usize;
                                    entries_ref[prev_idx].0.as_bytes()
                                        == entries_ref[idx_u32 as usize].0.as_bytes()
                                } else {
                                    false
                                };
                                if matched {
                                    slice[pos] = new_slot;
                                    dup = true;
                                    break;
                                }
                            }
                            pos += 1;
                        }
                    }
                }
                (dup, overflow)
            })
            .collect();

        let mut has_duplicates = false;
        let mut all_overflow = Vec::new();
        for (dup, ov) in bucket_results {
            has_duplicates |= dup;
            all_overflow.extend(ov);
        }
        if !all_overflow.is_empty() {
            all_overflow.sort_unstable_by_key(|&(_, idx, _)| idx);
            for (new_slot, idx_u32, start_pos) in all_overflow {
                let mut pos = start_pos;
                loop {
                    let s = slots[pos];
                    if s.kind == VOCAB_KIND_EMPTY {
                        slots[pos] = new_slot;
                        break;
                    }
                    if s.kind == new_slot.kind {
                        let matched = if new_slot.kind != VOCAB_KIND_LONG {
                            s.key_or_tag_idx == new_slot.key_or_tag_idx
                        } else if (s.key_or_tag_idx & 0xffff_ffff_0000_0000)
                            == (new_slot.key_or_tag_idx & 0xffff_ffff_0000_0000)
                        {
                            let prev_idx = (s.key_or_tag_idx as u32) as usize;
                            entries[prev_idx].0.as_bytes() == entries[idx_u32 as usize].0.as_bytes()
                        } else {
                            false
                        };
                        if matched {
                            slots[pos] = new_slot;
                            has_duplicates = true;
                            break;
                        }
                    }
                    pos = (pos + 1) & mask;
                }
            }
        }
        if has_duplicates {
            return Self::from_entries_serial(dedup_entries_last_wins(entries));
        }
        Self {
            entries,
            slots,
            mask,
            seed,
        }
    }

    #[inline(always)]
    pub(crate) fn len(&self) -> usize {
        self.entries.len()
    }

    #[inline(always)]
    fn get_inline_8(&self, packed: u64, len: usize) -> Option<u32> {
        let h = hash_inline_8(packed, len as u64, self.seed);
        let kind = len as u32;
        let mut pos = (h as usize) & self.mask;
        loop {
            let s = self.slots[pos];
            if s.kind == kind && s.key_or_tag_idx == packed {
                return Some(s.id);
            }
            if s.kind == VOCAB_KIND_EMPTY {
                return None;
            }
            pos = (pos + 1) & self.mask;
        }
    }

    #[inline(always)]
    fn get_bytes(&self, bytes: &[u8]) -> Option<u32> {
        if self.entries.is_empty() {
            return None;
        }
        let len = bytes.len();
        if (1..=8).contains(&len) {
            return self.get_inline_8(pack_inline_8(bytes), len);
        }
        let h = hash_vocab_key(bytes, self.seed);
        let tag = h & 0xffff_ffff_0000_0000;
        let mut pos = (h as usize) & self.mask;
        loop {
            let s = self.slots[pos];
            if s.kind == VOCAB_KIND_EMPTY {
                return None;
            }
            if s.kind == VOCAB_KIND_LONG && (s.key_or_tag_idx & 0xffff_ffff_0000_0000) == tag {
                let idx = (s.key_or_tag_idx as u32) as usize;
                if self.entries[idx].0.as_bytes() == bytes {
                    return Some(s.id);
                }
            }
            pos = (pos + 1) & self.mask;
        }
    }

    #[inline(always)]
    pub(crate) fn get(&self, key: &str) -> Option<u32> {
        self.get_bytes(key.as_bytes())
    }

    /// Look up `left + right` directly in registers (`<= 8` bytes) or stack (`<= 64` bytes),
    /// avoiding `String` buffer copies during BPE merge resolution.
    #[inline(always)]
    pub(crate) fn get_concat(&self, left: &str, right: &str) -> Option<u32> {
        if self.entries.is_empty() {
            return None;
        }
        let lb = left.as_bytes();
        let rb = right.as_bytes();
        let total = lb.len() + rb.len();
        if (1..=8).contains(&total) {
            let l_word = if lb.is_empty() { 0 } else { pack_inline_8(lb) };
            let packed = if rb.is_empty() {
                l_word
            } else {
                l_word | (pack_inline_8(rb) << (lb.len() * 8))
            };
            return self.get_inline_8(packed, total);
        }
        if total <= 64 {
            let mut buf = [0u8; 64];
            buf[..lb.len()].copy_from_slice(lb);
            buf[lb.len()..total].copy_from_slice(rb);
            return self.get_bytes(&buf[..total]);
        }
        let mut s = String::with_capacity(total);
        s.push_str(left);
        s.push_str(right);
        self.get_bytes(s.as_bytes())
    }

    /// Returns the deduplicated flat backing slice (enabling zero-copy `par_iter`).
    #[cfg(feature = "parallel")]
    #[inline]
    pub(crate) fn as_unique_slice(&self) -> Option<&[(Cow<'a, str>, u32)]> {
        Some(&self.entries)
    }

    pub(crate) fn iter(&self) -> FastVocabIter<'_, 'a> {
        FastVocabIter {
            entries: &self.entries,
            pos: 0,
        }
    }

    pub(crate) fn into_vec(self) -> Vec<(Cow<'a, str>, u32)> {
        self.entries
    }
}

pub(crate) struct FastVocabIter<'v, 'a> {
    entries: &'v [(Cow<'a, str>, u32)],
    pos: usize,
}

impl<'v, 'a> Iterator for FastVocabIter<'v, 'a> {
    type Item = (&'v str, u32);

    #[inline(always)]
    fn next(&mut self) -> Option<Self::Item> {
        let (k, id) = self.entries.get(self.pos)?;
        self.pos += 1;
        Some((k.as_ref(), *id))
    }
}

fn parse_vocab_chunk(
    chunk: &[u8],
    expect_trailing_comma: bool,
) -> Option<Vec<(Cow<'_, str>, u32)>> {
    let s = std::str::from_utf8(chunk).ok()?;
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity((bytes.len() / 22).max(16));
    let mut i = skip_ws(bytes, 0);
    while i < bytes.len() {
        let (key, next) = parse_json_str(s, i)?;
        i = skip_ws(bytes, next);
        if bytes.get(i) != Some(&b':') {
            return None;
        }
        i = skip_ws(bytes, i + 1);
        let (val, next) = parse_u32(bytes, i)?;
        out.push((key, val));
        i = skip_ws(bytes, next);
        if i == bytes.len() {
            return (!expect_trailing_comma).then_some(out);
        }
        if bytes[i] != b',' {
            return None;
        }
        i = skip_ws(bytes, i + 1);
        if i == bytes.len() {
            return expect_trailing_comma.then_some(out);
        }
    }
    None
}

/// Parse a `"vocab": { "token": id, ... }` JSON object directly into a compact [`FastVocab`].
/// Validates UTF-8, parses entries, and populates hash buckets in parallel on large vocabularies.
pub(crate) fn parse_fast_vocab(vocab_raw: &[u8]) -> Option<FastVocab<'_>> {
    if vocab_raw.len() < 2 || vocab_raw[0] != b'{' || vocab_raw[vocab_raw.len() - 1] != b'}' {
        return None;
    }
    let inner = trim_ws(&vocab_raw[1..vocab_raw.len() - 1]);
    if inner.is_empty() {
        return Some(FastVocab::empty());
    }
    #[cfg(feature = "parallel")]
    {
        let splits = find_pretty_entry_splits(inner, 65_536, None);
        if splits.len() >= 3 {
            use rayon::prelude::*;
            type VocabEntry<'a> = (Cow<'a, str>, u32);
            let num_chunks = splits.len() - 1;
            let parsed_chunks: Option<Vec<Vec<VocabEntry<'_>>>> = (0..num_chunks)
                .into_par_iter()
                .map(|c| parse_vocab_chunk(&inner[splits[c]..splits[c + 1]], c + 1 < num_chunks))
                .collect();
            let chunks = parsed_chunks?;
            return Some(FastVocab::from_chunks_parallel(chunks));
        }
    }
    let entries = parse_vocab_chunk(inner, false)?;
    Some(FastVocab::from_entries_serial(entries))
}

/// Partition a `"merges": [...]` JSON array into independent chunks for fused zero-copy
/// serial or parallel resolution (no intermediate `Vec<RawMerge>` allocation).
pub(crate) fn split_merges_chunks(merges_raw: &[u8]) -> Option<Vec<MergeChunk<'_>>> {
    if merges_raw.len() < 2 || merges_raw[0] != b'[' || merges_raw[merges_raw.len() - 1] != b']' {
        return None;
    }
    let inner = trim_ws(&merges_raw[1..merges_raw.len() - 1]);
    if inner.is_empty() {
        return Some(Vec::new());
    }
    let pair_mode = match inner[0] {
        b'[' => true,
        b'"' => false,
        _ => return None,
    };
    #[cfg(feature = "parallel")]
    {
        let splits = find_pretty_entry_splits(inner, 65_536, pair_mode.then_some(b']'));
        if splits.len() >= 3 {
            let num_chunks = splits.len() - 1;
            let chunks = (0..num_chunks)
                .map(|c| MergeChunk {
                    bytes: &inner[splits[c]..splits[c + 1]],
                    pair_mode,
                    expect_trailing_comma: c + 1 < num_chunks,
                })
                .collect();
            return Some(chunks);
        }
    }
    Some(vec![MergeChunk {
        bytes: inner,
        pair_mode,
        expect_trailing_comma: false,
    }])
}

impl MergeChunk<'_> {
    /// Estimate the number of merge entries in this chunk for vector pre-sizing.
    #[inline]
    pub(crate) fn estimated_entries(&self) -> usize {
        let div = if self.pair_mode { 40 } else { 14 };
        (self.bytes.len() / div).max(16)
    }

    /// Validate UTF-8 and stream every `(local_index, left, right)` merge pair to `visit`.
    /// Returns `Some(count)` when the entire chunk is valid JSON and `visit` kept returning `true`.
    pub(crate) fn for_each_pair(
        &self,
        mut visit: impl FnMut(usize, &str, &str) -> bool,
    ) -> Option<usize> {
        let s = std::str::from_utf8(self.bytes).ok()?;
        let bytes = s.as_bytes();
        let mut i = skip_ws(bytes, 0);
        let mut count = 0usize;
        let mut left_buf = String::new();
        let mut right_buf = String::new();
        while i < bytes.len() {
            if self.pair_mode {
                if bytes[i] != b'[' {
                    return None;
                }
                i = skip_ws(bytes, i + 1);
                let (left, next) = parse_json_str_into(s, i, &mut left_buf)?;
                i = skip_ws(bytes, next);
                if bytes.get(i) != Some(&b',') {
                    return None;
                }
                i = skip_ws(bytes, i + 1);
                let (right, next) = parse_json_str_into(s, i, &mut right_buf)?;
                i = skip_ws(bytes, next);
                if bytes.get(i) != Some(&b']') {
                    return None;
                }
                i = skip_ws(bytes, i + 1);
                if !visit(count, left, right) {
                    return None;
                }
            } else {
                let (entry, next) = parse_json_str_into(s, i, &mut left_buf)?;
                let (left, right) = entry.split_once(' ')?;
                i = skip_ws(bytes, next);
                if !visit(count, left, right) {
                    return None;
                }
            }
            count += 1;
            if i == bytes.len() {
                return (!self.expect_trailing_comma).then_some(count);
            }
            if bytes[i] != b',' {
                return None;
            }
            i = skip_ws(bytes, i + 1);
            if i == bytes.len() {
                return self.expect_trailing_comma.then_some(count);
            }
        }
        None
    }
}

fn parse_unigram_chunk(
    chunk: &[u8],
    expect_trailing_comma: bool,
) -> Option<Vec<(Cow<'_, str>, f64)>> {
    let s = std::str::from_utf8(chunk).ok()?;
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity((bytes.len() / 40).max(16));
    let mut i = skip_ws(bytes, 0);
    while i < bytes.len() {
        if bytes[i] != b'[' {
            return None;
        }
        i = skip_ws(bytes, i + 1);
        let (piece, next) = parse_json_str(s, i)?;
        i = skip_ws(bytes, next);
        if bytes.get(i) != Some(&b',') {
            return None;
        }
        i = skip_ws(bytes, i + 1);
        let (score, next) = parse_f64(s, i)?;
        i = skip_ws(bytes, next);
        if bytes.get(i) != Some(&b']') {
            return None;
        }
        out.push((piece, score));
        i = skip_ws(bytes, i + 1);
        if i == bytes.len() {
            return (!expect_trailing_comma).then_some(out);
        }
        if bytes[i] != b',' {
            return None;
        }
        i = skip_ws(bytes, i + 1);
        if i == bytes.len() {
            return expect_trailing_comma.then_some(out);
        }
    }
    None
}

/// Parse a Unigram `"vocab": [["piece", -3.14], ...]` JSON array in parallel when pretty-printed.
pub(crate) fn parse_unigram_vocab(vocab_raw: &[u8]) -> Option<Vec<(Cow<'_, str>, f64)>> {
    if vocab_raw.len() < 2 || vocab_raw[0] != b'[' || vocab_raw[vocab_raw.len() - 1] != b']' {
        return None;
    }
    let inner = trim_ws(&vocab_raw[1..vocab_raw.len() - 1]);
    if inner.is_empty() {
        return Some(Vec::new());
    }
    #[cfg(feature = "parallel")]
    {
        let splits = find_pretty_entry_splits(inner, 65_536, Some(b']'));
        if splits.len() >= 3 {
            use rayon::prelude::*;
            type UniEntry<'a> = (Cow<'a, str>, f64);
            let num_chunks = splits.len() - 1;
            let parsed_chunks: Option<Vec<Vec<UniEntry<'_>>>> = (0..num_chunks)
                .into_par_iter()
                .map(|c| parse_unigram_chunk(&inner[splits[c]..splits[c + 1]], c + 1 < num_chunks))
                .collect();
            let chunks = parsed_chunks?;
            let total: usize = chunks.iter().map(Vec::len).sum();
            let mut out = Vec::with_capacity(total);
            for chunk in chunks {
                out.extend(chunk);
            }
            return Some(out);
        }
    }
    parse_unigram_chunk(inner, false)
}

/// Extract top-level `"vocab"` array from a Mistral Tekken JSON payload, replacing `"vocab"` with
/// `[]` in `meta_json` so `serde_json` parses `config` and `special_tokens` with full fidelity.
pub(crate) fn extract_tekken_sections(bytes: &[u8]) -> Option<(Vec<u8>, &[u8])> {
    let mut i = skip_ws(bytes, 0);
    if bytes.get(i) != Some(&b'{') {
        return None;
    }
    i = skip_ws(bytes, i + 1);
    if bytes.get(i) == Some(&b'}') {
        return None;
    }
    let mut vocab_span: Option<(usize, usize)> = None;
    loop {
        let key_pos = i;
        let (key, v_start) = read_unescaped_key(bytes, i)?;
        let v_end = if key == b"vocab" {
            if vocab_span.is_some() || bytes.get(v_start) != Some(&b'[') {
                return None;
            }
            let end = find_section_end(bytes, key_pos, v_start, b']')?;
            vocab_span = Some((v_start, end));
            end
        } else {
            skip_value(bytes, v_start)?
        };
        i = skip_ws(bytes, v_end);
        match *bytes.get(i)? {
            b',' => i = skip_ws(bytes, i + 1),
            b'}' => {
                if skip_ws(bytes, i + 1) != bytes.len() {
                    return None;
                }
                break;
            }
            _ => return None,
        }
    }
    let (vs, ve) = vocab_span?;
    let mut meta_json = Vec::with_capacity(bytes.len().saturating_sub(ve - vs) + 4);
    meta_json.extend_from_slice(&bytes[..vs]);
    meta_json.extend_from_slice(b"[]");
    meta_json.extend_from_slice(&bytes[ve..]);
    Some((meta_json, &bytes[vs..ve]))
}

struct TekkenChunkOut {
    entries_seen: usize,
    first_rank: Option<u32>,
    arena: Vec<u8>,
    spans: Vec<(u32, u32, u32)>,
}

fn parse_tekken_chunk(
    chunk: &[u8],
    count: usize,
    expect_trailing_comma: bool,
) -> Option<TekkenChunkOut> {
    use base64::{Engine as _, engine::general_purpose::STANDARD};
    let s = std::str::from_utf8(chunk).ok()?;
    let bytes = s.as_bytes();
    let mut i = skip_ws(bytes, 0);
    let mut entries_seen = 0usize;
    let mut first_rank: Option<u32> = None;
    let mut expected_rank: Option<u32> = None;
    let mut arena = Vec::with_capacity((bytes.len() / 16).max(64));
    let mut spans = Vec::with_capacity((bytes.len() / 90).max(16));
    while i < bytes.len() {
        if bytes[i] != b'{' {
            return None;
        }
        i = skip_ws(bytes, i + 1);
        let mut rank: Option<u32> = None;
        let mut token_bytes: Option<Cow<'_, str>> = None;
        if bytes.get(i) == Some(&b'}') {
            return None;
        }
        loop {
            let (k, v_start) = read_unescaped_key(bytes, i)?;
            let v_end = if k == b"rank" {
                if rank.is_some() {
                    return None;
                }
                let (r, end) = parse_u32(bytes, v_start)?;
                rank = Some(r);
                end
            } else if k == b"token_bytes" {
                if token_bytes.is_some() {
                    return None;
                }
                let (tb, end) = parse_json_str(s, v_start)?;
                token_bytes = Some(tb);
                end
            } else {
                skip_value(bytes, v_start)?
            };
            i = skip_ws(bytes, v_end);
            match *bytes.get(i)? {
                b',' => i = skip_ws(bytes, i + 1),
                b'}' => {
                    i = skip_ws(bytes, i + 1);
                    break;
                }
                _ => return None,
            }
        }
        let r = rank?;
        let tb = token_bytes?;
        if first_rank.is_none() {
            first_rank = Some(r);
        }
        if (r as usize) < count {
            if let Some(exp) = expected_rank
                && r != exp
            {
                return None;
            }
            expected_rank = r.checked_add(1);
            let start = arena.len();
            STANDARD.decode_vec(tb.as_bytes(), &mut arena).ok()?;
            let end = arena.len();
            if end == start {
                return None;
            }
            spans.push((u32::try_from(start).ok()?, u32::try_from(end).ok()?, r));
        }
        entries_seen += 1;
        if i == bytes.len() {
            return (!expect_trailing_comma).then_some(TekkenChunkOut {
                entries_seen,
                first_rank,
                arena,
                spans,
            });
        }
        if bytes[i] != b',' {
            return None;
        }
        i = skip_ws(bytes, i + 1);
        if i == bytes.len() {
            return expect_trailing_comma.then_some(TekkenChunkOut {
                entries_seen,
                first_rank,
                arena,
                spans,
            });
        }
    }
    None
}

pub(crate) type RankedArenaSpans = (Vec<u8>, Vec<(u32, u32, u32)>);

/// Parse and base64-decode the active `0..count` prefix of a Tekken `"vocab"` JSON array in parallel.
/// Returns `None` on any unexpected syntax, empty token, or out-of-order rank so the caller falls
/// back cleanly to `serde_json` for exact error diagnostics.
pub(crate) fn parse_tekken_vocab(vocab_raw: &[u8], count: usize) -> Option<RankedArenaSpans> {
    if vocab_raw.len() < 2 || vocab_raw[0] != b'[' || vocab_raw[vocab_raw.len() - 1] != b']' {
        return None;
    }
    let inner = trim_ws(&vocab_raw[1..vocab_raw.len() - 1]);
    if inner.is_empty() {
        return (count == 0).then(|| (Vec::new(), Vec::new()));
    }
    #[cfg(feature = "parallel")]
    {
        let splits = find_pretty_entry_splits(inner, 65_536, Some(b'}'));
        if splits.len() >= 3 {
            use rayon::prelude::*;
            let num_chunks = splits.len() - 1;
            let chunks: Option<Vec<TekkenChunkOut>> = (0..num_chunks)
                .into_par_iter()
                .map(|c| {
                    parse_tekken_chunk(&inner[splits[c]..splits[c + 1]], count, c + 1 < num_chunks)
                })
                .collect();
            let chunks = chunks?;
            let mut seen_before = 0usize;
            let mut total_arena = 0usize;
            let mut total_spans = 0usize;
            for ch in &chunks {
                if seen_before < count {
                    let first_r = ch.first_rank?;
                    if first_r as usize != seen_before {
                        return None;
                    }
                }
                seen_before += ch.entries_seen;
                total_arena += ch.arena.len();
                total_spans += ch.spans.len();
            }
            if seen_before < count || total_spans != count {
                return None;
            }
            let mut arena = Vec::with_capacity(total_arena);
            let mut spans = Vec::with_capacity(total_spans);
            for ch in chunks {
                let off = u32::try_from(arena.len()).ok()?;
                arena.extend_from_slice(&ch.arena);
                for (s, e, r) in ch.spans {
                    spans.push((s.checked_add(off)?, e.checked_add(off)?, r));
                }
            }
            return Some((arena, spans));
        }
    }
    let ch = parse_tekken_chunk(inner, count, false)?;
    if ch.entries_seen < count || ch.spans.len() != count || (count > 0 && ch.first_rank != Some(0))
    {
        return None;
    }
    Some((ch.arena, ch.spans))
}

struct GrokChunkOut {
    arena: Vec<u8>,
    spans: Vec<(u32, u32, u32)>,
}

fn parse_grok_chunk(chunk: &[u8], expect_trailing_comma: bool) -> Option<GrokChunkOut> {
    let mut i = skip_ws(chunk, 0);
    let mut arena = Vec::with_capacity((chunk.len() / 8).max(64));
    let mut spans = Vec::with_capacity((chunk.len() / 64).max(16));
    let mut tmp = Vec::with_capacity(64);
    while i < chunk.len() {
        if chunk[i] != b'{' {
            return None;
        }
        i = skip_ws(chunk, i + 1);
        if chunk.get(i) == Some(&b'}') {
            return None;
        }
        let mut token: Option<u32> = None;
        let mut saw_bytes = false;
        let mut all_ascii_word = true;
        tmp.clear();
        loop {
            let (k, v_start) = read_unescaped_key(chunk, i)?;
            let v_end = if k == b"bytes" {
                if saw_bytes || chunk.get(v_start) != Some(&b'[') {
                    return None;
                }
                saw_bytes = true;
                let mut bi = skip_ws(chunk, v_start + 1);
                if chunk.get(bi) == Some(&b']') {
                    // Empty token falls back to serde_json/HashMap path.
                    return None;
                }
                loop {
                    let (v, next) = parse_u32(chunk, bi)?;
                    if v > 255 {
                        return None;
                    }
                    let b = v as u8;
                    if all_ascii_word {
                        if b.is_ascii_alphabetic() || b == b' ' {
                            tmp.push(b);
                        } else {
                            all_ascii_word = false;
                        }
                    }
                    bi = skip_ws(chunk, next);
                    match *chunk.get(bi)? {
                        b',' => bi = skip_ws(chunk, bi + 1),
                        b']' => break bi + 1,
                        _ => return None,
                    }
                }
            } else if k == b"token" {
                if token.is_some() {
                    return None;
                }
                let (t, next) = parse_u32(chunk, v_start)?;
                token = Some(t);
                next
            } else {
                skip_value(chunk, v_start)?
            };
            i = skip_ws(chunk, v_end);
            match *chunk.get(i)? {
                b',' => i = skip_ws(chunk, i + 1),
                b'}' => {
                    i = skip_ws(chunk, i + 1);
                    break;
                }
                _ => return None,
            }
        }
        let tok = token?;
        if !saw_bytes {
            return None;
        }
        if all_ascii_word && !tmp.is_empty() {
            let start = u32::try_from(arena.len()).ok()?;
            arena.extend_from_slice(&tmp);
            let end = u32::try_from(arena.len()).ok()?;
            spans.push((start, end, tok));
        }
        if i == chunk.len() {
            return (!expect_trailing_comma).then_some(GrokChunkOut { arena, spans });
        }
        if chunk[i] != b',' {
            return None;
        }
        i = skip_ws(chunk, i + 1);
        if i == chunk.len() {
            return expect_trailing_comma.then_some(GrokChunkOut { arena, spans });
        }
    }
    None
}

/// Fast zero-HashMap parser for xAI Grok `tokenizer.tok.json` `"regular_tokens"`, filtering
/// ASCII alphabetic/space word-rank entries directly into a flat arena + spans (in parallel on
/// large payloads). Returns `None` on any unexpected syntax so caller falls back to `serde_json`.
pub(crate) fn parse_grok_word_ranks(bytes: &[u8]) -> Option<RankedArenaSpans> {
    let mut i = skip_ws(bytes, 0);
    if bytes.get(i) != Some(&b'{') {
        return None;
    }
    i = skip_ws(bytes, i + 1);
    if bytes.get(i) == Some(&b'}') {
        return None;
    }
    let mut reg_span: Option<(usize, usize)> = None;
    loop {
        let key_pos = i;
        let (key, v_start) = read_unescaped_key(bytes, i)?;
        let v_end = if key == b"regular_tokens" {
            if reg_span.is_some() || bytes.get(v_start) != Some(&b'[') {
                return None;
            }
            let first_inner = skip_ws(bytes, v_start + 1);
            let end = if bytes.get(first_inner) == Some(&b']') {
                first_inner + 1
            } else if let Some(rel) = memchr::memmem::find(&bytes[v_start + 1..], b"}]") {
                v_start + 1 + rel + 2
            } else {
                find_section_end(bytes, key_pos, v_start, b']')?
            };
            reg_span = Some((v_start, end));
            end
        } else {
            skip_value(bytes, v_start)?
        };
        i = skip_ws(bytes, v_end);
        match *bytes.get(i)? {
            b',' => i = skip_ws(bytes, i + 1),
            b'}' => {
                if skip_ws(bytes, i + 1) != bytes.len() {
                    return None;
                }
                break;
            }
            _ => return None,
        }
    }
    let (rs, re) = reg_span?;
    // Validate all JSON outside `"regular_tokens"` via `serde_json` (typically < 10 KiB).
    let mut meta_json = Vec::with_capacity(bytes.len().saturating_sub(re - rs) + 4);
    meta_json.extend_from_slice(&bytes[..rs]);
    meta_json.extend_from_slice(b"[]");
    meta_json.extend_from_slice(&bytes[re..]);
    serde_json::from_slice::<serde::de::IgnoredAny>(&meta_json).ok()?;

    let reg_raw = &bytes[rs..re];
    if reg_raw.len() < 2 || reg_raw[0] != b'[' || reg_raw[reg_raw.len() - 1] != b']' {
        return None;
    }
    let inner = trim_ws(&reg_raw[1..reg_raw.len() - 1]);
    if inner.is_empty() {
        return Some((Vec::new(), Vec::new()));
    }
    #[cfg(feature = "parallel")]
    if inner.len() >= 262_144 && rayon::current_num_threads() > 1 {
        use rayon::prelude::*;
        let threads = rayon::current_num_threads().min(16);
        let chunk_target = (inner.len() / threads).max(131_072);
        let mut splits = Vec::with_capacity(threads + 1);
        splits.push(0usize);
        let mut cursor = chunk_target;
        while cursor + 64 < inner.len() {
            let Some(rel) = memchr::memmem::find(&inner[cursor..], b"},") else {
                break;
            };
            let cut = cursor + rel + 2;
            let next = skip_ws(inner, cut);
            if inner.get(next) == Some(&b'{') {
                splits.push(cut);
                cursor = cut + chunk_target;
            } else {
                cursor = cut;
            }
        }
        splits.push(inner.len());
        if splits.len() >= 3 {
            let num_chunks = splits.len() - 1;
            let chunks: Option<Vec<GrokChunkOut>> = (0..num_chunks)
                .into_par_iter()
                .map(|c| parse_grok_chunk(&inner[splits[c]..splits[c + 1]], c + 1 < num_chunks))
                .collect();
            let chunks = chunks?;
            let total_arena: usize = chunks.iter().map(|c| c.arena.len()).sum();
            let total_spans: usize = chunks.iter().map(|c| c.spans.len()).sum();
            let mut arena = Vec::with_capacity(total_arena);
            let mut spans = Vec::with_capacity(total_spans);
            for ch in chunks {
                let off = u32::try_from(arena.len()).ok()?;
                arena.extend_from_slice(&ch.arena);
                for (s, e, r) in ch.spans {
                    spans.push((s.checked_add(off)?, e.checked_add(off)?, r));
                }
            }
            return Some((arena, spans));
        }
    }
    let ch = parse_grok_chunk(inner, false)?;
    Some((ch.arena, ch.spans))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_and_parses_pretty_and_compact_vocab_merges_and_escapes() {
        let pretty = br#"{
  "version": "1.0",
  "added_tokens": [{"id": 99, "content": "<|end|>", "special": true}],
  "normalizer": null,
  "pre_tokenizer": null,
  "model": {
    "type": "BPE",
    "vocab": {
      "a": 0,
      "b": 1,
      "a\"b\\c\n\u001f\uD83D\uDE00": 2
    },
    "merges": [
      [
        "a",
        "b"
      ],
      [
        "a\"b\\c\n\u001f\uD83D\uDE00",
        "a"
      ]
    ]
  }
}"#;
        let sec = extract_hf_model_sections(pretty).expect("extract pretty");
        let meta: serde_json::Value = serde_json::from_slice(&sec.meta_json).expect("valid meta");
        assert_eq!(meta["model"]["type"], "BPE");
        assert_eq!(meta["model"]["vocab"], serde_json::json!({}));
        assert_eq!(meta["model"]["merges"], serde_json::json!([]));

        let vocab = parse_fast_vocab(sec.vocab_raw).expect("vocab map");
        assert_eq!(vocab.len(), 3);
        assert_eq!(vocab.get("a"), Some(0));
        assert_eq!(vocab.get("b"), Some(1));
        assert_eq!(vocab.get("a\"b\\c\n\x1f😀"), Some(2));

        let chunks = split_merges_chunks(sec.merges_raw.unwrap()).expect("merge chunks");
        let mut pairs = Vec::new();
        for ch in &chunks {
            ch.for_each_pair(|_, l, r| {
                pairs.push((l.to_owned(), r.to_owned()));
                true
            })
            .expect("valid merge chunk");
        }
        assert_eq!(
            pairs,
            vec![
                ("a".to_owned(), "b".to_owned()),
                ("a\"b\\c\n\x1f😀".to_owned(), "a".to_owned()),
            ]
        );

        // Compact string merges + Unigram vocab.
        let compact = br#"{"model":{"type":"BPE","vocab":{"x":10,"y":20},"merges":["x y"]}}"#;
        let sec2 = extract_hf_model_sections(compact).expect("extract compact");
        let v2 = parse_fast_vocab(sec2.vocab_raw).expect("compact vocab");
        assert_eq!(v2.get("x"), Some(10));
        assert_eq!(v2.get("y"), Some(20));
        let ch2 = split_merges_chunks(sec2.merges_raw.unwrap()).expect("compact merges");
        let mut p2 = Vec::new();
        ch2[0]
            .for_each_pair(|_, l, r| {
                p2.push((l.to_owned(), r.to_owned()));
                true
            })
            .expect("valid compact merges");
        assert_eq!(p2, vec![("x".to_owned(), "y".to_owned())]);

        let uni = br#"{
  "model": {
    "type": "Unigram",
    "unk_id": 0,
    "vocab": [
      [
        "<unk>",
        0.0
      ],
      [
        "\u2581hello",
        -3.25e-1
      ]
    ]
  }
}"#;
        let sec3 = extract_hf_model_sections(uni).expect("extract unigram");
        let uvocab = parse_unigram_vocab(sec3.vocab_raw).expect("unigram vocab");
        assert_eq!(uvocab.len(), 2);
        assert_eq!(uvocab[0], (Cow::Borrowed("<unk>"), 0.0));
        assert_eq!(uvocab[1].0.as_ref(), "▁hello");
        assert!((uvocab[1].1 - (-0.325)).abs() < 1e-12);
    }

    #[test]
    fn rejects_malformed_json_controls_trailing_commas_and_duplicates() {
        // Unescaped control byte inside string must fail fast parser (triggering serde_json error).
        assert!(parse_fast_vocab(b"{\"a\x01b\": 0}").is_none());
        // Trailing comma must be rejected.
        assert!(parse_fast_vocab(b"{\"a\": 0,}").is_none());
        // Leading zero integer must be rejected.
        assert!(parse_fast_vocab(b"{\"a\": 01}").is_none());
        // Duplicate vocab key inside model triggers fallback.
        assert!(
            extract_hf_model_sections(br#"{"model":{"vocab":{"a":0},"vocab":{"b":1}}}"#).is_none()
        );
        // Trailing comma in merges / unigram must be rejected.
        let ch = split_merges_chunks(br#"["a b",]"#).unwrap();
        assert!(ch[0].for_each_pair(|_, _, _| true).is_none());
        assert!(parse_unigram_vocab(br#"[["a", -1.0],]"#).is_none());
    }

    #[test]
    fn parallel_chunk_splitting_matches_serde_json_on_large_pretty_payloads() {
        let mut vocab_buf = String::from("{\n");
        let mut merges_buf = String::from("[\n");
        let mut uni_buf = String::from("[\n");
        for i in 0..8_000u32 {
            let comma = if i + 1 < 8_000 { "," } else { "" };
            vocab_buf.push_str(&format!("      \"tok_{i:05}\": {i}{comma}\n"));
            merges_buf.push_str(&format!(
                "      [\n        \"tok_{i:05}\",\n        \"tok_{j:05}\"\n      ]{comma}\n",
                j = (i + 1) % 8_000
            ));
            uni_buf.push_str(&format!(
                "      [\n        \"▁tok_{i:05}\",\n        -{}.{}\n      ]{comma}\n",
                i % 17,
                i % 997
            ));
        }
        vocab_buf.push_str("    }");
        merges_buf.push_str("    ]");
        uni_buf.push_str("    ]");

        let vocab = parse_fast_vocab(vocab_buf.as_bytes()).expect("large vocab");
        assert_eq!(vocab.len(), 8_000);
        assert_eq!(vocab.get("tok_07999"), Some(7_999));

        // Duplicate keys across chunks must preserve last-key-wins semantics and exact iter() count,
        // covering both inline <=8-byte keys, >8-byte keys, and u32::MAX IDs.
        let dup_vocab = parse_fast_vocab(
            br#"{"dup": 1, "keep": 2, "dup": 99, "long_duplicate_key": 3, "long_duplicate_key": 4294967295}"#,
        )
        .unwrap();
        assert_eq!(dup_vocab.len(), 3);
        assert_eq!(dup_vocab.get("dup"), Some(99));
        assert_eq!(dup_vocab.get("keep"), Some(2));
        assert_eq!(dup_vocab.get("long_duplicate_key"), Some(u32::MAX));
        assert_eq!(dup_vocab.get_concat("d", "up"), Some(99));
        assert_eq!(
            dup_vocab.get_concat("long_", "duplicate_key"),
            Some(u32::MAX)
        );
        assert_eq!(dup_vocab.get_concat("dup", ""), Some(99));
        assert_eq!(dup_vocab.get_concat("", "keep"), Some(2));
        assert_eq!(dup_vocab.iter().count(), 3);

        let chunks = split_merges_chunks(merges_buf.as_bytes()).expect("large merges");
        let mut total = 0usize;
        for ch in &chunks {
            total += ch.for_each_pair(|_, _, _| true).expect("valid chunk");
        }
        assert_eq!(total, 8_000);

        let uvocab = parse_unigram_vocab(uni_buf.as_bytes()).expect("large unigram");
        assert_eq!(uvocab.len(), 8_000);
        assert_eq!(uvocab[7_999].0.as_ref(), "▁tok_07999");
    }

    #[test]
    fn extracts_and_parses_tekken_and_grok_payloads() {
        use base64::{Engine as _, engine::general_purpose::STANDARD};
        let mut tekken = String::from(
            "{\n  \"config\": {\"default_vocab_size\": 4002, \"default_num_special_tokens\": 2, \"pattern\": \"(?s).+\"},\n  \"vocab\": [\n",
        );
        for i in 0..4_005u32 {
            let b64 = STANDARD.encode(format!("tok_{i:04}").as_bytes());
            let comma = if i + 1 < 4_005 { "," } else { "" };
            tekken.push_str(&format!(
                "    {{\"rank\": {i}, \"token_bytes\": \"{b64}\", \"token_str\": \"ignored\\\"{i}\"}}{comma}\n"
            ));
        }
        tekken.push_str("  ],\n  \"special_tokens\": [{\"rank\": 0, \"token_str\": \"<unk>\"}]\n}");
        let (meta_json, vocab_raw) =
            extract_tekken_sections(tekken.as_bytes()).expect("extract tekken");
        let meta: serde_json::Value = serde_json::from_slice(&meta_json).expect("tekken meta");
        assert_eq!(meta["vocab"], serde_json::json!([]));
        assert_eq!(meta["config"]["default_vocab_size"], 4002);
        let (arena, spans) = parse_tekken_vocab(vocab_raw, 4000).expect("parse tekken");
        assert_eq!(spans.len(), 4000);
        assert_eq!(
            &arena[spans[0].0 as usize..spans[0].1 as usize],
            b"tok_0000"
        );
        assert_eq!(spans[3999].2, 3999);
        assert_eq!(
            &arena[spans[3999].0 as usize..spans[3999].1 as usize],
            b"tok_3999"
        );
        // Out-of-order rank must return None (triggering serde_json fallback error).
        assert!(
            parse_tekken_vocab(
                br#"[{"rank": 0, "token_bytes": "YQ=="}, {"rank": 2, "token_bytes": "Yg=="}]"#,
                2
            )
            .is_none()
        );

        let grok = br#"{"reserved_tokens": 2, "regular_tokens": [{"bytes": [0], "token": 10}, {"bytes": [32, 72, 105], "token": 11}, {"bytes": [97, 98, 99], "token": 12}, {"bytes": [49, 50], "token": 13}], "vocab_size": 4}"#;
        let (g_arena, g_spans) = parse_grok_word_ranks(grok).expect("parse grok");
        assert_eq!(g_spans.len(), 2);
        assert_eq!(
            &g_arena[g_spans[0].0 as usize..g_spans[0].1 as usize],
            b" Hi"
        );
        assert_eq!(g_spans[0].2, 11);
        assert_eq!(
            &g_arena[g_spans[1].0 as usize..g_spans[1].1 as usize],
            b"abc"
        );
        assert_eq!(g_spans[1].2, 12);
        // Invalid trailing JSON must fail fast path.
        assert!(parse_grok_word_ranks(br#"{"regular_tokens": [], "bad": }"#).is_none());
    }

    #[test]
    fn fast_json_unescape_and_clinger_f64_match_serde_and_std() {
        let valid_strings = [
            r#""plain""#,
            r#""\u0120\u0120 t""#,
            r#""\"\\\/\b\f\n\r\t""#,
            r#""prefix\uD83D\uDE80middle\u00e9suffix""#,
            r#""\u0000\u001f\uFFFF""#,
            r#""caf\u00E9\uD83C\uDDE8\uD83C\uDDFA""#,
        ];
        let mut scratch = String::new();
        for lit in valid_strings {
            let expected: String = serde_json::from_str(lit).unwrap();
            let (cow, next) = parse_json_str(lit, 0).expect(lit);
            assert_eq!(next, lit.len());
            assert_eq!(cow.as_ref(), expected);
            let (borrowed, next2) = parse_json_str_into(lit, 0, &mut scratch).expect(lit);
            assert_eq!(next2, lit.len());
            assert_eq!(borrowed, expected);
        }
        let invalid_strings = [
            r#""\uD83D""#,        // lone high surrogate
            r#""\uDE00""#,        // lone low surrogate
            r#""\uD83D\u0041""#,  // high surrogate + non-low
            r#""\u123G""#,        // invalid hex
            r#""\x20""#,          // invalid escape
            "\"raw\nnewline\"",   // unescaped control byte
            "\"\\u0120\x01bad\"", // control byte after escape
            r#""unterminated"#,   // missing closing quote
        ];
        for bad in invalid_strings {
            assert!(
                parse_json_str(bad, 0).is_none(),
                "expected None for {bad:?}"
            );
            assert!(
                parse_json_str_into(bad, 0, &mut scratch).is_none(),
                "expected None for {bad:?}"
            );
        }

        let floats = [
            "0.0",
            "-0.0",
            "0",
            "-12.3456789",
            "-0.000000123456789",
            "-9.99999999999999",
            "-1234567890123456789.5",
            "1.23456789012345678901234",
            "-3.25e-1",
            "1e+20",
        ];
        for f in floats {
            let expected: f64 = f.parse().unwrap();
            let (got, next) = parse_f64(f, 0).expect(f);
            assert_eq!(next, f.len(), "{f}");
            assert_eq!(got.to_bits(), expected.to_bits(), "bit mismatch on {f}");
        }
    }
}
