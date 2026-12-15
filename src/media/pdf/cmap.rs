//! Bounded, decode-only `/ToUnicode` CMap parser and UTF-8 decoder.
//!
//! `lopdf`'s built-in `ToUnicodeCMap::parse` eagerly builds a reverse map
//! expanding `bfrange` intervals (amplifying memory up to tens of megabytes per
//! small CMap), and `Encoding::write_to_string` decodes an entire PDF string
//! operand into temporary buffers before returning. For token counting we only
//! need forward decoding with strict memory and output bounds.
use crate::Error;
use std::collections::BTreeMap;

/// Maximum UTF-16 code units per ToUnicode target string (ISO 32000-1, 9.10.3: 512 bytes).
const MAX_TARGET_UTF16_UNITS: usize = 256;
/// Cap retained multi-byte codespace ranges per length so per-byte lookup stays bounded
/// even on adversarial CMaps (1-byte ranges are stored in a 256-bit bitset).
const MAX_MULTI_CODESPACE_RANGES: usize = 64;
/// Maximum extracted UTF-8 text budget shared with `pdf.rs`.
pub(super) const MAX_PDF_EXTRACTED_BYTES: usize = 64 * 1024 * 1024;

pub(super) fn extracted_limit_error() -> Error {
    Error::Invalid(format!(
        "extracted PDF text exceeds maximum supported size of {} MiB",
        MAX_PDF_EXTRACTED_BYTES / (1024 * 1024)
    ))
}

#[derive(Clone, Copy)]
enum TargetRef {
    Single { offset: u32, len: u16 },
    Array { offset: u32, len: u32 },
}

#[derive(Clone, Copy)]
struct RangeEntry {
    end: u32,
    orig_start: u32,
    target: TargetRef,
}

/// Arena-backed, decode-only `/ToUnicode` CMap.
///
/// Storage is strictly linear in the decompressed CMap byte size: `bfrange`
/// entries are never expanded per code point, and overlapping entries split
/// into disjoint intervals in O(N log N) time with O(log N) forward lookup.
pub(super) struct ToUnicodeCMap {
    bf_ranges: [BTreeMap<u32, RangeEntry>; 4],
    has_codespace: bool,
    codespace_1byte: [u64; 4],
    codespace_multi: [Vec<(u32, u32)>; 3],
    pool: Vec<u16>,
    array_entries: Vec<(u32, u16)>,
}

// Only built-in data enters this cache. The PDF selects a registered
// character collection, never a filename or a stream to decompress here.
pub(super) fn adobe_collection(ordering: &[u8]) -> Option<&'static ToUnicodeCMap> {
    use std::{io::Read, sync::OnceLock};
    const TABLES: &[(&[u8], &[u8])] = &[
        (b"CNS1", include_bytes!("collections/Adobe-CNS1-UCS2.zst")),
        (b"GB1", include_bytes!("collections/Adobe-GB1-UCS2.zst")),
        (
            b"Japan1",
            include_bytes!("collections/Adobe-Japan1-UCS2.zst"),
        ),
        (b"KR", include_bytes!("collections/Adobe-KR-UCS2.zst")),
        (
            b"Korea1",
            include_bytes!("collections/Adobe-Korea1-UCS2.zst"),
        ),
    ];
    static MAPS: [OnceLock<Option<ToUnicodeCMap>>; TABLES.len()] =
        [const { OnceLock::new() }; TABLES.len()];
    let i = TABLES.iter().position(|(name, _)| *name == ordering)?;
    MAPS[i]
        .get_or_init(|| {
            let mut data = Vec::new();
            ruzstd::decoding::StreamingDecoder::new(TABLES[i].1)
                .ok()?
                .read_to_end(&mut data)
                .ok()?;
            ToUnicodeCMap::parse(&data)
        })
        .as_ref()
}

impl ToUnicodeCMap {
    fn new() -> Self {
        Self {
            bf_ranges: [(); 4].map(|_| BTreeMap::new()),
            has_codespace: false,
            codespace_1byte: [0; 4],
            codespace_multi: [(); 3].map(|_| Vec::new()),
            pool: Vec::new(),
            array_entries: Vec::new(),
        }
    }

    /// Parse a decompressed `/ToUnicode` CMap stream. Returns `None` if the
    /// stream is malformed so the caller can fall back to `/Encoding`.
    pub(super) fn parse(input: &[u8]) -> Option<Self> {
        let mut cmap = Self::new();
        let mut lex = Lexer::new(input);
        let mut saw_section = false;

        while let Some(tok) = lex.next_token()? {
            match tok {
                Token::Word(b"begincodespacerange") => {
                    saw_section = true;
                    loop {
                        match lex.next_token()? {
                            Some(Token::Word(b"endcodespacerange")) => break,
                            Some(Token::Hex(lo_hex)) => {
                                let Some(Token::Hex(hi_hex)) = lex.next_token()? else {
                                    return None;
                                };
                                let (lo, lo_len) = parse_source_code(lo_hex)?;
                                let (hi, hi_len) = parse_source_code(hi_hex)?;
                                if lo_len != hi_len || hi < lo {
                                    return None;
                                }
                                cmap.has_codespace = true;
                                if lo_len == 1 {
                                    for b in (lo as u8)..=(hi as u8) {
                                        cmap.codespace_1byte[usize::from(b >> 6)] |=
                                            1u64 << (b & 63);
                                    }
                                } else {
                                    let bucket = &mut cmap.codespace_multi[usize::from(lo_len - 2)];
                                    let entry = (lo, hi);
                                    if bucket.len() < MAX_MULTI_CODESPACE_RANGES
                                        && !bucket.contains(&entry)
                                    {
                                        bucket.push(entry);
                                    }
                                }
                            }
                            _ => return None,
                        }
                    }
                }
                Token::Word(b"beginbfchar") => {
                    saw_section = true;
                    loop {
                        match lex.next_token()? {
                            Some(Token::Word(b"endbfchar")) => break,
                            Some(Token::Hex(code_hex)) => {
                                let Some(Token::Hex(dst_hex)) = lex.next_token()? else {
                                    return None;
                                };
                                let (code, code_len) = parse_source_code(code_hex)?;
                                let target = cmap.push_single_target(dst_hex)?;
                                insert_range(
                                    &mut cmap.bf_ranges[usize::from(code_len - 1)],
                                    code,
                                    code,
                                    target,
                                );
                            }
                            _ => return None,
                        }
                    }
                }
                Token::Word(b"beginbfrange") => {
                    saw_section = true;
                    loop {
                        match lex.next_token()? {
                            Some(Token::Word(b"endbfrange")) => break,
                            Some(Token::Hex(lo_hex)) => {
                                let Some(Token::Hex(hi_hex)) = lex.next_token()? else {
                                    return None;
                                };
                                let (lo, lo_len) = parse_source_code(lo_hex)?;
                                let (hi, hi_len) = parse_source_code(hi_hex)?;
                                if lo_len != hi_len || hi < lo {
                                    return None;
                                }
                                let target = match lex.next_token()? {
                                    Some(Token::Hex(dst_hex)) => {
                                        cmap.push_single_target(dst_hex)?
                                    }
                                    Some(Token::ArrayOpen) => {
                                        let arr_start =
                                            u32::try_from(cmap.array_entries.len()).ok()?;
                                        let mut count = 0u32;
                                        loop {
                                            match lex.next_token()? {
                                                Some(Token::ArrayClose) => break,
                                                Some(Token::Hex(dst_hex)) => {
                                                    let (off, len) =
                                                        cmap.push_utf16_slice(dst_hex)?;
                                                    cmap.array_entries.push((off, len));
                                                    count = count.checked_add(1)?;
                                                }
                                                _ => return None,
                                            }
                                        }
                                        if count == 0 {
                                            return None;
                                        }
                                        TargetRef::Array {
                                            offset: arr_start,
                                            len: count,
                                        }
                                    }
                                    _ => return None,
                                };
                                insert_range(
                                    &mut cmap.bf_ranges[usize::from(lo_len - 1)],
                                    lo,
                                    hi,
                                    target,
                                );
                            }
                            _ => return None,
                        }
                    }
                }
                _ => {}
            }
        }

        saw_section.then_some(cmap)
    }

    fn push_utf16_slice(&mut self, hex: &[u8]) -> Option<(u32, u16)> {
        let start = u32::try_from(self.pool.len()).ok()?;
        let mut nibbles = hex.iter().copied().filter(|b| !is_pdf_ws(*b));
        let mut units = 0usize;
        while let Some(n0) = nibbles.next() {
            let n1 = nibbles.next()?;
            let n2 = nibbles.next()?;
            let n3 = nibbles.next()?;
            units += 1;
            if units > MAX_TARGET_UTF16_UNITS {
                return None;
            }
            let u = (u16::from(hex_val(n0)?) << 12)
                | (u16::from(hex_val(n1)?) << 8)
                | (u16::from(hex_val(n2)?) << 4)
                | u16::from(hex_val(n3)?);
            self.pool.push(u);
        }
        if units == 0 {
            return None;
        }
        Some((start, units as u16))
    }

    fn push_single_target(&mut self, hex: &[u8]) -> Option<TargetRef> {
        let (offset, len) = self.push_utf16_slice(hex)?;
        Some(TargetRef::Single { offset, len })
    }

    #[inline]
    fn lookup(&self, code: u32, code_len: u8) -> Option<RangeEntry> {
        if !(1..=4).contains(&code_len) {
            return None;
        }
        self.bf_ranges[usize::from(code_len - 1)]
            .range(..=code)
            .next_back()
            .filter(|(_, entry)| code <= entry.end)
            .map(|(_, &entry)| entry)
    }

    #[inline]
    fn in_codespace(&self, code: u32, code_len: u8) -> bool {
        match code_len {
            1 => {
                let b = code as u8;
                (self.codespace_1byte[usize::from(b >> 6)] & (1u64 << (b & 63))) != 0
            }
            2..=4 => self.codespace_multi[usize::from(code_len - 2)]
                .iter()
                .any(|&(low, high)| {
                    (0..code_len).all(|i| {
                        let shift = 8 * i;
                        let byte = (code >> shift) as u8;
                        (low >> shift) as u8 <= byte && byte <= (high >> shift) as u8
                    })
                }),
            _ => false,
        }
    }

    fn emit_entry(
        &self,
        code: u32,
        entry: RangeEntry,
        out: &mut String,
        max_len: usize,
    ) -> Result<(), Error> {
        match entry.target {
            TargetRef::Single { offset, len } => {
                let start = offset as usize;
                let slice = &self.pool[start..start + usize::from(len)];
                let delta = code.wrapping_sub(entry.orig_start) as u16;
                if delta == 0 || slice.is_empty() {
                    push_utf16_bounded(slice.iter().copied(), out, max_len)
                } else {
                    let last_idx = slice.len() - 1;
                    let last = slice[last_idx].wrapping_add(delta);
                    push_utf16_bounded(
                        slice[..last_idx]
                            .iter()
                            .copied()
                            .chain(std::iter::once(last)),
                        out,
                        max_len,
                    )
                }
            }
            TargetRef::Array { offset, len } => {
                let idx = (code - entry.orig_start) as usize;
                if idx < len as usize {
                    let (s_off, s_len) = self.array_entries[offset as usize + idx];
                    let start = s_off as usize;
                    let slice = &self.pool[start..start + usize::from(s_len)];
                    push_utf16_bounded(slice.iter().copied(), out, max_len)
                } else {
                    push_char_bounded(char::REPLACEMENT_CHARACTER, out, max_len)
                }
            }
        }
    }

    pub(super) fn decode_composite(
        &self,
        bytes: &[u8],
        out: &mut String,
        max_len: usize,
    ) -> Result<(), Error> {
        let mut bytes_in_code = 0u8;
        let mut code = 0u32;
        for &byte in bytes {
            if bytes_in_code == 4 {
                if let Some(entry) = self.lookup(code, 4) {
                    self.emit_entry(code, entry, out, max_len)?;
                } else {
                    push_char_bounded(char::REPLACEMENT_CHARACTER, out, max_len)?;
                }
                code = 0;
                bytes_in_code = 0;
            }
            bytes_in_code += 1;
            code = (code << 8) | u32::from(byte);
            if !self.has_codespace {
                if let Some(entry) = self.lookup(code, bytes_in_code) {
                    self.emit_entry(code, entry, out, max_len)?;
                    code = 0;
                    bytes_in_code = 0;
                }
            } else if self.in_codespace(code, bytes_in_code) {
                if let Some(entry) = self.lookup(code, bytes_in_code) {
                    self.emit_entry(code, entry, out, max_len)?;
                } else {
                    push_char_bounded(char::REPLACEMENT_CHARACTER, out, max_len)?;
                }
                code = 0;
                bytes_in_code = 0;
            }
        }
        if bytes_in_code > 0 {
            if let Some(entry) = self.lookup(code, bytes_in_code) {
                self.emit_entry(code, entry, out, max_len)?;
            } else {
                push_char_bounded(char::REPLACEMENT_CHARACTER, out, max_len)?;
            }
        }
        Ok(())
    }

    pub(super) fn decode_two_byte(
        &self,
        bytes: &[u8],
        out: &mut String,
        max_len: usize,
    ) -> Result<(), Error> {
        let (chunks, remainder) = bytes.as_chunks::<2>();
        for &[hi, lo] in chunks {
            let code = u32::from(u16::from_be_bytes([hi, lo]));
            if let Some(entry) = self.lookup(code, 2) {
                self.emit_entry(code, entry, out, max_len)?;
            } else {
                push_char_bounded(char::REPLACEMENT_CHARACTER, out, max_len)?;
            }
        }
        if let [last] = remainder {
            let code = u32::from(*last);
            if let Some(entry) = self.lookup(code, 1) {
                self.emit_entry(code, entry, out, max_len)?;
            } else {
                push_char_bounded(char::REPLACEMENT_CHARACTER, out, max_len)?;
            }
        }
        Ok(())
    }

    pub(super) fn decode_simple(
        &self,
        bytes: &[u8],
        fallback: Option<&[String; 256]>,
        out: &mut String,
        max_len: usize,
    ) -> Result<(), Error> {
        for &byte in bytes {
            let code = u32::from(byte);
            if let Some(entry) = self.lookup(code, 1).or_else(|| self.lookup(code, 2)) {
                self.emit_entry(code, entry, out, max_len)?;
            } else if let Some(fb) = fallback {
                let s = &fb[usize::from(byte)];
                if !s.is_empty() {
                    if out.len().saturating_add(s.len()) > max_len {
                        return Err(extracted_limit_error());
                    }
                    out.push_str(s);
                }
            } else {
                push_char_bounded(char::REPLACEMENT_CHARACTER, out, max_len)?;
            }
        }
        Ok(())
    }
}

#[inline]
fn push_char_bounded(ch: char, out: &mut String, max_len: usize) -> Result<(), Error> {
    if out.len().saturating_add(ch.len_utf8()) > max_len {
        return Err(extracted_limit_error());
    }
    out.push(ch);
    Ok(())
}

fn push_utf16_bounded(
    units: impl Iterator<Item = u16>,
    out: &mut String,
    max_len: usize,
) -> Result<(), Error> {
    for decoded in char::decode_utf16(units) {
        let ch = decoded.unwrap_or(char::REPLACEMENT_CHARACTER);
        push_char_bounded(ch, out, max_len)?;
    }
    Ok(())
}

fn insert_range(map: &mut BTreeMap<u32, RangeEntry>, start: u32, end: u32, target: TargetRef) {
    if let Some((&prev_start, &prev)) = map.range(..=start).next_back()
        && prev.end >= start
    {
        map.remove(&prev_start);
        if prev_start < start {
            map.insert(
                prev_start,
                RangeEntry {
                    end: start - 1,
                    orig_start: prev.orig_start,
                    target: prev.target,
                },
            );
        }
        if prev.end > end {
            map.insert(
                end + 1,
                RangeEntry {
                    end: prev.end,
                    orig_start: prev.orig_start,
                    target: prev.target,
                },
            );
        }
    }
    while let Some(&k) = map.range(start..=end).next().map(|(k, _)| k) {
        let entry = map.remove(&k).expect("present key");
        if entry.end > end {
            map.insert(
                end + 1,
                RangeEntry {
                    end: entry.end,
                    orig_start: entry.orig_start,
                    target: entry.target,
                },
            );
            break;
        }
    }
    map.insert(
        start,
        RangeEntry {
            end,
            orig_start: start,
            target,
        },
    );
}

#[inline]
fn is_pdf_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\r' | b'\n' | b'\x0C' | 0)
}

#[inline]
fn is_pdf_delim(b: u8) -> bool {
    matches!(
        b,
        b'(' | b')' | b'<' | b'>' | b'[' | b']' | b'{' | b'}' | b'/' | b'%'
    )
}

#[inline]
fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn parse_source_code(hex: &[u8]) -> Option<(u32, u8)> {
    let mut nibbles = hex.iter().copied().filter(|b| !is_pdf_ws(*b));
    let mut value = 0u32;
    let mut len = 0u8;
    while let Some(hi) = nibbles.next() {
        let lo = nibbles.next()?;
        len += 1;
        if len > 4 {
            return None;
        }
        let byte = (hex_val(hi)? << 4) | hex_val(lo)?;
        value = (value << 8) | u32::from(byte);
    }
    (len > 0).then_some((value, len))
}

enum Token<'a> {
    Word(&'a [u8]),
    Hex(&'a [u8]),
    ArrayOpen,
    ArrayClose,
    Other,
}

struct Lexer<'a> {
    input: &'a [u8],
    pos: usize,
}

impl<'a> Lexer<'a> {
    fn new(input: &'a [u8]) -> Self {
        Self { input, pos: 0 }
    }

    fn skip_ws_and_comments(&mut self) {
        while self.pos < self.input.len() {
            let b = self.input[self.pos];
            if is_pdf_ws(b) {
                self.pos += 1;
            } else if b == b'%' {
                self.pos += 1;
                while self.pos < self.input.len() && !matches!(self.input[self.pos], b'\r' | b'\n')
                {
                    self.pos += 1;
                }
            } else {
                break;
            }
        }
    }

    /// Returns `Ok(Some(tok))` -> `Some(Some(tok))`, EOF -> `Some(None)`, syntax error -> `None`.
    fn next_token(&mut self) -> Option<Option<Token<'a>>> {
        self.skip_ws_and_comments();
        if self.pos >= self.input.len() {
            return Some(None);
        }
        match self.input[self.pos] {
            b'[' => {
                self.pos += 1;
                Some(Some(Token::ArrayOpen))
            }
            b']' => {
                self.pos += 1;
                Some(Some(Token::ArrayClose))
            }
            b'<' => {
                if self.input.get(self.pos + 1) == Some(&b'<') {
                    self.pos += 2;
                    return Some(Some(Token::Other));
                }
                self.pos += 1;
                let start = self.pos;
                while self.pos < self.input.len() && self.input[self.pos] != b'>' {
                    self.pos += 1;
                }
                if self.pos >= self.input.len() {
                    return None;
                }
                let slice = &self.input[start..self.pos];
                self.pos += 1;
                Some(Some(Token::Hex(slice)))
            }
            b'>' => {
                self.pos += 1;
                if self.input.get(self.pos) == Some(&b'>') {
                    self.pos += 1;
                }
                Some(Some(Token::Other))
            }
            b'(' => {
                self.pos += 1;
                let mut depth = 1usize;
                while self.pos < self.input.len() && depth > 0 {
                    match self.input[self.pos] {
                        b'\\' => self.pos = (self.pos + 2).min(self.input.len()),
                        b'(' => {
                            depth += 1;
                            self.pos += 1;
                        }
                        b')' => {
                            depth -= 1;
                            self.pos += 1;
                        }
                        _ => self.pos += 1,
                    }
                }
                (depth == 0).then_some(Some(Token::Other))
            }
            b'/' => {
                self.pos += 1;
                while self.pos < self.input.len()
                    && !is_pdf_ws(self.input[self.pos])
                    && !is_pdf_delim(self.input[self.pos])
                {
                    self.pos += 1;
                }
                Some(Some(Token::Other))
            }
            b'{' | b'}' | b')' => {
                self.pos += 1;
                Some(Some(Token::Other))
            }
            _ => {
                let start = self.pos;
                while self.pos < self.input.len()
                    && !is_pdf_ws(self.input[self.pos])
                    && !is_pdf_delim(self.input[self.pos])
                {
                    self.pos += 1;
                }
                Some(Some(Token::Word(&self.input[start..self.pos])))
            }
        }
    }
}
