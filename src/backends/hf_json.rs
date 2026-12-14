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
    // Escaped string (~2% of tokens): delegate to serde_json for exact RFC-8259 decoding.
    let mut p = hit;
    loop {
        p += 2;
        if p >= bytes.len() {
            return None;
        }
        let next = memchr::memchr2(b'"', b'\\', &bytes[p..])?;
        p += next;
        if bytes[p] == b'"' {
            break;
        }
    }
    if !s.is_char_boundary(p + 1) {
        return None;
    }
    let owned: String = serde_json::from_str(&s[pos..=p]).ok()?;
    Some((Cow::Owned(owned), p + 1))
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
    let bytes = s.as_bytes();
    let mut i = pos;
    if bytes.get(i) == Some(&b'-') {
        i += 1;
    }
    match *bytes.get(i)? {
        b'0' => i += 1,
        b'1'..=b'9' => {
            i += 1;
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
            }
        }
        _ => return None,
    }
    if bytes.get(i) == Some(&b'.') {
        i += 1;
        if !bytes.get(i).is_some_and(u8::is_ascii_digit) {
            return None;
        }
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            i += 1;
        }
    }
    if matches!(bytes.get(i), Some(b'e' | b'E')) {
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
    let val = s[pos..i].parse::<f64>().ok()?;
    val.is_finite().then_some((val, i))
}

/// Find pretty-printed `\n` split positions where the last non-whitespace byte before `\n`
/// is `,` (and when `require_bracket` is true, preceded by `]`). In RFC-8259 JSON, `\n` never
/// appears inside a string literal, so every returned byte offset is an exact entry boundary
/// and a guaranteed UTF-8 char boundary.
#[cfg(feature = "parallel")]
fn find_pretty_entry_splits(
    inner: &[u8],
    min_chunk_bytes: usize,
    require_bracket: bool,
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
                if require_bracket {
                    let mut q = p - 1;
                    while q > 0 && matches!(inner[q - 1], b' ' | b'\t' | b'\r') {
                        q -= 1;
                    }
                    ok = q > 0 && inner[q - 1] == b']';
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

#[cfg(feature = "parallel")]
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

/// Parse a `"vocab": { "token": id, ... }` JSON object into `FxHashMap<Cow<'_, str>, u32>`.
/// Validates UTF-8 and every JSON token in parallel on pretty-printed multi-MB vocabularies.
pub(crate) fn parse_vocab_map(vocab_raw: &[u8]) -> Option<FxHashMap<Cow<'_, str>, u32>> {
    if vocab_raw.len() < 2 || vocab_raw[0] != b'{' || vocab_raw[vocab_raw.len() - 1] != b'}' {
        return None;
    }
    let inner = trim_ws(&vocab_raw[1..vocab_raw.len() - 1]);
    if inner.is_empty() {
        return Some(FxHashMap::default());
    }
    #[cfg(feature = "parallel")]
    {
        let splits = find_pretty_entry_splits(inner, 65_536, false);
        if splits.len() >= 3 {
            use rayon::prelude::*;
            type VocabEntry<'a> = (Cow<'a, str>, u32);
            let num_chunks = splits.len() - 1;
            let parsed_chunks: Option<Vec<Vec<VocabEntry<'_>>>> = (0..num_chunks)
                .into_par_iter()
                .map(|c| parse_vocab_chunk(&inner[splits[c]..splits[c + 1]], c + 1 < num_chunks))
                .collect();
            let chunks = parsed_chunks?;
            let total: usize = chunks.iter().map(Vec::len).sum();
            let mut map = FxHashMap::with_capacity_and_hasher(total, Default::default());
            for chunk in chunks {
                for (k, v) in chunk {
                    map.insert(k, v);
                }
            }
            return Some(map);
        }
    }
    let s = std::str::from_utf8(inner).ok()?;
    let bytes = s.as_bytes();
    let mut map = FxHashMap::with_capacity_and_hasher(
        (bytes.len() / 20).clamp(16, 262_144),
        Default::default(),
    );
    let mut i = 0usize;
    loop {
        let (key, next) = parse_json_str(s, i)?;
        i = skip_ws(bytes, next);
        if bytes.get(i) != Some(&b':') {
            return None;
        }
        i = skip_ws(bytes, i + 1);
        let (val, next) = parse_u32(bytes, i)?;
        map.insert(key, val);
        i = skip_ws(bytes, next);
        if i == bytes.len() {
            return Some(map);
        }
        if bytes[i] != b',' {
            return None;
        }
        i = skip_ws(bytes, i + 1);
        if i == bytes.len() {
            return None;
        }
    }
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
        let splits = find_pretty_entry_splits(inner, 65_536, pair_mode);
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
        while i < bytes.len() {
            if self.pair_mode {
                if bytes[i] != b'[' {
                    return None;
                }
                i = skip_ws(bytes, i + 1);
                let (left, next) = parse_json_str(s, i)?;
                i = skip_ws(bytes, next);
                if bytes.get(i) != Some(&b',') {
                    return None;
                }
                i = skip_ws(bytes, i + 1);
                let (right, next) = parse_json_str(s, i)?;
                i = skip_ws(bytes, next);
                if bytes.get(i) != Some(&b']') {
                    return None;
                }
                i = skip_ws(bytes, i + 1);
                if !visit(count, left.as_ref(), right.as_ref()) {
                    return None;
                }
            } else {
                let (entry, next) = parse_json_str(s, i)?;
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
        let splits = find_pretty_entry_splits(inner, 65_536, true);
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

        let vocab = parse_vocab_map(sec.vocab_raw).expect("vocab map");
        assert_eq!(vocab.len(), 3);
        assert_eq!(vocab.get("a"), Some(&0));
        assert_eq!(vocab.get("b"), Some(&1));
        assert_eq!(vocab.get("a\"b\\c\n\x1f😀"), Some(&2));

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
        let v2 = parse_vocab_map(sec2.vocab_raw).expect("compact vocab");
        assert_eq!(v2.get("x"), Some(&10));
        assert_eq!(v2.get("y"), Some(&20));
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
        assert!(parse_vocab_map(b"{\"a\x01b\": 0}").is_none());
        // Trailing comma must be rejected.
        assert!(parse_vocab_map(b"{\"a\": 0,}").is_none());
        // Leading zero integer must be rejected.
        assert!(parse_vocab_map(b"{\"a\": 01}").is_none());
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

        let vocab = parse_vocab_map(vocab_buf.as_bytes()).expect("large vocab");
        assert_eq!(vocab.len(), 8_000);
        assert_eq!(vocab.get("tok_07999"), Some(&7_999));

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
}
