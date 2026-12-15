//! Bounded page inspection for standalone documents and native requests.
use super::{Detail, PdfCount, claude_grid, gemini_grid};
use crate::{Counter, Error, Quality};
#[cfg(feature = "fs")]
use std::path::Path;
use std::rc::Rc;

// Page tree entries inherit from the nearest ancestor, even when the
// value is itself an indirect object. Never walk an unbounded parent chain.
fn inherited<'a>(
    pdf: &'a lopdf::Document,
    id: lopdf::ObjectId,
    key: &[u8],
) -> Option<&'a lopdf::Object> {
    let mut page = pdf.get_dictionary(id).ok()?;
    for _ in 0..32 {
        if let Ok(value) = page.get(key) {
            return Some(pdf.dereference(value).ok()?.1);
        }
        page = page.get_deref(b"Parent", pdf).ok()?.as_dict().ok()?;
    }
    None
}

/// Axis-aligned bounds in thousandths of a point.
#[derive(Clone, Copy)]
struct Rect {
    left: i64,
    bottom: i64,
    right: i64,
    top: i64,
}

fn points(value: &lopdf::Object) -> Option<i64> {
    thousandths(value.as_float_f64().ok()?)
}

fn thousandths(value: f64) -> Option<i64> {
    let n = (value * 1000.).round();
    (n.abs() <= f64::from(u32::MAX)).then_some(n as i64)
}

impl Rect {
    fn from_box(pdf: &lopdf::Document, rect: &lopdf::Object) -> Option<Self> {
        let [x0, y0, x1, y1] = rect.as_array().ok()?.as_slice() else {
            return None;
        };
        let coordinate = |v| points(pdf.dereference(v).ok()?.1);
        let (x0, y0, x1, y1) = (
            coordinate(x0)?,
            coordinate(y0)?,
            coordinate(x1)?,
            coordinate(y1)?,
        );
        Some(Self {
            left: x0.min(x1),
            bottom: y0.min(y1),
            right: x0.max(x1),
            top: y0.max(y1),
        })
    }

    fn visible(pdf: &lopdf::Document, id: lopdf::ObjectId) -> Option<Self> {
        let mut page = Self::from_box(pdf, inherited(pdf, id, b"MediaBox")?)?;
        if let Some(rect) = inherited(pdf, id, b"CropBox") {
            let crop = Self::from_box(pdf, rect)?;
            page.left = page.left.max(crop.left);
            page.bottom = page.bottom.max(crop.bottom);
            page.right = page.right.min(crop.right);
            page.top = page.top.min(crop.top);
        }
        Some(page)
    }

    fn size(self) -> Option<(u64, u64)> {
        let (w, h) = (self.right - self.left, self.top - self.bottom);
        let valid = 1..=i64::from(u32::MAX);
        (valid.contains(&w) && valid.contains(&h)).then_some((w as u64, h as u64))
    }
}

fn page_size(pdf: &lopdf::Document, id: lopdf::ObjectId) -> Option<(u64, u64)> {
    Rect::visible(pdf, id)?.size()
}

// A PDF page is rendered at the standard patch budget, even on models
// accepting high-resolution images. Unlike an uploaded bitmap, the page
// can be enlarged and its short side is truncated to an integer pixel.
fn claude_page(w: u64, h: u64) -> u64 {
    let (long, short) = (w.max(h), w.min(h));
    claude_grid(1568, false, |n| (n * short / long).max(1))
}

pub(crate) const OPENAI_FALLBACK: u64 = 1105;

mod cmap;
mod layout;
mod text;
pub(crate) use layout::Drawing;

const MAX_PDF_FILE_BYTES: usize = 100 * 1024 * 1024;
const MAX_PDF_PAGES: usize = 10_000;
const MAX_PDF_EXTRACTED_BYTES: usize = cmap::MAX_PDF_EXTRACTED_BYTES;
const MAX_PDF_DECOMPRESSED_BYTES: usize = 64 * 1024 * 1024;
const MAX_PDF_CONTENT_REFS: usize = 100_000;
const MAX_SHARED_STREAM_CACHE_BYTES: usize = 16 * 1024 * 1024;
const MAX_DEREF_DEPTH: usize = 128;
const MAX_PAGE_TREE_DEPTH: usize = 64;

const UNICODE_PREDEFINED_CMAPS: &[&[u8]] = &[
    b"UniGB-UCS2-H",
    b"UniGB-UCS2-V",
    b"UniGB-UTF16-H",
    b"UniGB-UTF16-V",
    b"UniCNS-UCS2-H",
    b"UniCNS-UCS2-V",
    b"UniCNS-UTF16-H",
    b"UniCNS-UTF16-V",
    b"UniJIS-UCS2-H",
    b"UniJIS-UCS2-V",
    b"UniJIS-UCS2-HW-H",
    b"UniJIS-UCS2-HW-V",
    b"UniJIS-UTF16-H",
    b"UniJIS-UTF16-V",
    b"UniKS-UCS2-H",
    b"UniKS-UCS2-V",
    b"UniKS-UTF16-H",
    b"UniKS-UTF16-V",
];

fn decompressed_limit_error() -> Error {
    Error::Invalid(format!(
        "PDF decompressed content exceeds maximum supported size of {} MiB",
        MAX_PDF_DECOMPRESSED_BYTES / (1024 * 1024)
    ))
}

fn map_lopdf_error(err: lopdf::Error) -> Error {
    match err {
        lopdf::Error::Decompress(lopdf::DecompressError::MemoryLimitExceeded { .. }) => {
            decompressed_limit_error()
        }
        other => Error::Invalid(other.to_string()),
    }
}

enum PageContents<'a> {
    Empty,
    Single(lopdf::ObjectId),
    Array(&'a [lopdf::Object]),
}

/// Borrow a page's `/Contents` stream reference or array without copying `Vec<ObjectId>` per page.
fn page_contents<'a>(pdf: &'a lopdf::Document, page_id: lopdf::ObjectId) -> PageContents<'a> {
    let Ok(page) = pdf.get_dictionary(page_id) else {
        return PageContents::Empty;
    };
    let Ok(mut contents) = page.get(b"Contents") else {
        return PageContents::Empty;
    };
    for _ in 0..MAX_DEREF_DEPTH {
        match contents {
            lopdf::Object::Reference(id) => match pdf.objects.get(id) {
                None | Some(lopdf::Object::Stream(_)) => return PageContents::Single(*id),
                Some(other) => contents = other,
            },
            lopdf::Object::Array(arr) => {
                if let [item @ lopdf::Object::Reference(_)] = arr.as_slice() {
                    contents = item;
                    continue;
                }
                return PageContents::Array(arr.as_slice());
            }
            _ => return PageContents::Empty,
        }
    }
    PageContents::Empty
}

/// Resolve the ordered list of `/Font` dictionaries visible to a page or `/Pages` node,
/// caching by `ObjectId` so thousands of pages inheriting a shared `/Resources` dictionary
/// share one `Rc<Vec>` instead of cloning all font names on every page.
fn resolve_node_font_dicts<'a>(
    pdf: &'a lopdf::Document,
    node_id: lopdf::ObjectId,
    cache: &mut rustc_hash::FxHashMap<lopdf::ObjectId, Rc<Vec<&'a lopdf::Dictionary>>>,
    visiting: &mut rustc_hash::FxHashSet<lopdf::ObjectId>,
) -> Result<Rc<Vec<&'a lopdf::Dictionary>>, Error> {
    if let Some(cached) = cache.get(&node_id) {
        return Ok(Rc::clone(cached));
    }
    if !visiting.insert(node_id) {
        return Err(Error::Invalid("cyclic PDF page parent reference".into()));
    }
    if visiting.len() > MAX_PAGE_TREE_DEPTH {
        visiting.remove(&node_id);
        return Err(Error::Invalid(
            "PDF page tree nesting exceeds maximum depth".into(),
        ));
    }
    let result = (|| {
        let Ok(node) = pdf.get_dictionary(node_id) else {
            return Ok(Rc::new(Vec::new()));
        };
        let own_fonts = node
            .get_deref(b"Resources", pdf)
            .ok()
            .and_then(|o| o.as_dict().ok())
            .and_then(|res| res.get_deref(b"Font", pdf).ok())
            .and_then(|o| o.as_dict().ok());
        let parent_list = match node.get(b"Parent").and_then(lopdf::Object::as_reference) {
            Ok(parent_id) => Some(resolve_node_font_dicts(pdf, parent_id, cache, visiting)?),
            Err(_) => None,
        };
        let list = match (own_fonts, parent_list) {
            (None, Some(parent)) => parent,
            (None, None) => Rc::new(Vec::new()),
            (Some(own), None) => Rc::new(vec![own]),
            (Some(own), Some(parent)) => {
                let mut combined = Vec::with_capacity(1 + parent.len());
                combined.push(own);
                for &dict in parent.iter() {
                    if !std::ptr::eq(dict, own) {
                        combined.push(dict);
                    }
                }
                Rc::new(combined)
            }
        };
        Ok(list)
    })();
    visiting.remove(&node_id);
    if let Ok(ref list) = result {
        cache.insert(node_id, Rc::clone(list));
    }
    result
}

enum FontEncoding<'a> {
    Lopdf(lopdf::Encoding<'a>),
    Collection(&'static cmap::ToUnicodeCMap),
    Unmapped,
    ToUnicode {
        cmap: Rc<cmap::ToUnicodeCMap>,
        identity_2byte: bool,
    },
    SimpleToUnicode {
        cmap: Rc<cmap::ToUnicodeCMap>,
        fallback: Option<Box<[String; 256]>>,
    },
    SingleByteTable(Box<[String; 256]>),
    Utf16Be,
}

fn is_simple_font(font_dict: &lopdf::Dictionary) -> bool {
    matches!(
        font_dict.get(b"Subtype").and_then(lopdf::Object::as_name),
        Ok(b"Type1" | b"MMType1" | b"TrueType" | b"Type3")
    )
}

fn has_identity_encoding(pdf: &lopdf::Document, font_dict: &lopdf::Dictionary) -> bool {
    font_dict
        .get(b"Subtype")
        .and_then(lopdf::Object::as_name)
        .ok()
        == Some(b"Type0".as_slice())
        && matches!(
            font_dict
                .get_deref(b"Encoding", pdf)
                .and_then(lopdf::Object::as_name),
            Ok(b"Identity-H" | b"Identity-V")
        )
}

fn build_single_byte_table(enc: &lopdf::Encoding<'_>) -> Box<[String; 256]> {
    Box::new(std::array::from_fn(|i| {
        let mut buf = String::new();
        if enc.write_to_string(&[i as u8], &mut buf).is_ok() {
            buf
        } else {
            String::new()
        }
    }))
}

/// Resolve a font's `/Encoding` entry without touching `/ToUnicode` (so we never
/// re-decompress or re-parse `/ToUnicode` when building a simple-font or syntax-error fallback).
fn resolve_encoding_without_tounicode(
    pdf: &lopdf::Document,
    font_dict: &lopdf::Dictionary,
) -> Option<FontEncoding<'static>> {
    let mut temp = lopdf::Dictionary::new();
    temp.set("Type", lopdf::Object::Name(b"Font".to_vec()));
    if let Ok(enc_obj) = font_dict.get(b"Encoding") {
        // Skip Identity-H / Identity-V, which would ask lopdf to re-read /ToUnicode.
        if let Ok(lopdf::Object::Name(name)) = pdf.dereference(enc_obj).map(|(_, o)| o) {
            if matches!(name.as_slice(), b"Identity-H" | b"Identity-V") {
                return None;
            }
            if UNICODE_PREDEFINED_CMAPS.contains(&name.as_slice()) {
                return Some(FontEncoding::Utf16Be);
            }
        }
        temp.set("Encoding", enc_obj.clone());
    }
    let enc = temp.get_font_encoding_with_limit(pdf, 0).ok()?;
    Some(FontEncoding::SingleByteTable(build_single_byte_table(&enc)))
}

fn resolve_content_stream_id<'a>(
    pdf: &'a lopdf::Document,
    mut obj: &'a lopdf::Object,
) -> Option<lopdf::ObjectId> {
    for _ in 0..MAX_DEREF_DEPTH {
        let lopdf::Object::Reference(id) = obj else {
            return None;
        };
        match pdf.objects.get(id) {
            Some(lopdf::Object::Stream(_)) => return Some(*id),
            Some(next @ lopdf::Object::Reference(_)) => obj = next,
            _ => return None,
        }
    }
    None
}

fn standard_single_byte_encoding(pdf: &lopdf::Document) -> FontEncoding<'static> {
    let mut std_dict = lopdf::Dictionary::new();
    std_dict.set("Type", lopdf::Object::Name(b"Font".to_vec()));
    let table = std_dict
        .get_font_encoding_with_limit(pdf, 0)
        .map(|enc| build_single_byte_table(&enc))
        .unwrap_or_else(|_| Box::new(std::array::from_fn(|_| String::new())));
    FontEncoding::SingleByteTable(table)
}

// Identity maps two-byte codes to CIDs. The descendant font's registered
// collection can supply the Unicode mapping when the PDF omits ToUnicode.
fn identity_collection(
    pdf: &lopdf::Document,
    font: &lopdf::Dictionary,
) -> Option<&'static cmap::ToUnicodeCMap> {
    let cid_font = font
        .get_deref(b"DescendantFonts", pdf)
        .ok()?
        .as_array()
        .ok()?
        .first()?;
    let cid = pdf.dereference(cid_font).ok()?.1.as_dict().ok()?;
    let info = cid.get_deref(b"CIDSystemInfo", pdf).ok()?.as_dict().ok()?;
    if info.get_deref(b"Registry", pdf).ok()?.as_str().ok()? != b"Adobe" {
        return None;
    }
    cmap::adobe_collection(info.get_deref(b"Ordering", pdf).ok()?.as_str().ok()?)
}

fn resolve_font_encoding<'a>(
    pdf: &'a lopdf::Document,
    font_dict: &'a lopdf::Dictionary,
    remaining_decompressed: &mut usize,
    cmap_cache: &mut rustc_hash::FxHashMap<usize, Option<Rc<cmap::ToUnicodeCMap>>>,
) -> Result<FontEncoding<'a>, Error> {
    if !font_dict.has_type(b"Font") {
        let found = String::from_utf8_lossy(font_dict.get_type().unwrap_or(b"None"));
        return Err(Error::Invalid(format!(
            "invalid font dictionary type: {found}"
        )));
    }
    let identity_2byte = has_identity_encoding(pdf, font_dict);
    let fallback = || {
        if identity_2byte {
            identity_collection(pdf, font_dict)
                .map_or(FontEncoding::Unmapped, FontEncoding::Collection)
        } else {
            resolve_encoding_without_tounicode(pdf, font_dict)
                .unwrap_or_else(|| standard_single_byte_encoding(pdf))
        }
    };
    // Dereference `/ToUnicode` through arbitrary indirect reference chains (1-hop, 2-hop, ...)
    // and decompress each unique CMap stream at most once against `remaining_decompressed`.
    if let Ok(cmap_stream) = font_dict
        .get_deref(b"ToUnicode", pdf)
        .and_then(lopdf::Object::as_stream)
    {
        let stream_ptr = cmap_stream as *const lopdf::Stream as usize;
        let parsed = if let Some(cached) = cmap_cache.get(&stream_ptr) {
            cached.as_ref().map(Rc::clone)
        } else {
            let plain = match cmap_stream.get_plain_content_with_limit(*remaining_decompressed) {
                Ok(plain) => plain,
                Err(lopdf::Error::Decompress(lopdf::DecompressError::MemoryLimitExceeded {
                    ..
                })) => return Err(decompressed_limit_error()),
                Err(_) => {
                    // Non-limit decompression errors (e.g. corrupt/unsupported filter) fall back
                    // to `/Encoding` (matching lopdf) without retrying decompression.
                    cmap_cache.insert(stream_ptr, None);
                    return Ok(fallback());
                }
            };
            if plain.len() > *remaining_decompressed {
                return Err(decompressed_limit_error());
            }
            *remaining_decompressed = remaining_decompressed.saturating_sub(plain.len());
            let parsed = cmap::ToUnicodeCMap::parse(&plain).map(Rc::new);
            cmap_cache.insert(stream_ptr, parsed.as_ref().map(Rc::clone));
            parsed
        };
        if let Some(cmap_rc) = parsed {
            if is_simple_font(font_dict) {
                let fallback = if font_dict.has(b"Encoding") {
                    match resolve_encoding_without_tounicode(pdf, font_dict) {
                        Some(FontEncoding::SingleByteTable(table)) => Some(table),
                        _ => {
                            let mut std_dict = lopdf::Dictionary::new();
                            std_dict.set("Type", lopdf::Object::Name(b"Font".to_vec()));
                            std_dict
                                .get_font_encoding_with_limit(pdf, 0)
                                .ok()
                                .map(|enc| build_single_byte_table(&enc))
                        }
                    }
                } else {
                    None
                };
                return Ok(FontEncoding::SimpleToUnicode {
                    cmap: cmap_rc,
                    fallback,
                });
            }
            return Ok(FontEncoding::ToUnicode {
                cmap: cmap_rc,
                identity_2byte,
            });
        }
        // Malformed `/ToUnicode` CMap syntax: fall back to `/Encoding` without re-decompressing.
        return Ok(fallback());
    }
    if identity_2byte {
        return Ok(fallback());
    }
    // No `/ToUnicode` stream: `get_font_encoding_with_limit(pdf, 0)` performs zero decompression.
    let enc = font_dict
        .get_font_encoding_with_limit(pdf, 0)
        .map_err(|e| Error::Invalid(e.to_string()))?;
    Ok(FontEncoding::Lopdf(enc))
}

fn decode_utf16be_bounded(bytes: &[u8], out: &mut String, max_len: usize) -> Result<(), Error> {
    let (chunks, remainder) = bytes.as_chunks::<2>();
    let units = chunks.iter().map(|&pair| u16::from_be_bytes(pair));
    for decoded in char::decode_utf16(units) {
        let ch = decoded.unwrap_or(char::REPLACEMENT_CHARACTER);
        if out.len().saturating_add(ch.len_utf8()) > max_len {
            return Err(cmap::extracted_limit_error());
        }
        out.push(ch);
    }
    if !remainder.is_empty() {
        let ch = char::REPLACEMENT_CHARACTER;
        if out.len().saturating_add(ch.len_utf8()) > max_len {
            return Err(cmap::extracted_limit_error());
        }
        out.push(ch);
    }
    Ok(())
}

impl FontEncoding<'_> {
    fn write_to_string_bounded(
        &self,
        bytes: &[u8],
        out: &mut String,
        max_len: usize,
    ) -> Result<(), Error> {
        match self {
            Self::Collection(map) => map.decode_two_byte(bytes, out, max_len),
            Self::Unmapped => Ok(()),
            Self::ToUnicode {
                cmap,
                identity_2byte,
            } => {
                if *identity_2byte {
                    cmap.decode_two_byte(bytes, out, max_len)
                } else {
                    cmap.decode_composite(bytes, out, max_len)
                }
            }
            Self::SimpleToUnicode { cmap, fallback } => {
                cmap.decode_simple(bytes, fallback.as_deref(), out, max_len)
            }
            Self::SingleByteTable(table) => {
                for &b in bytes {
                    let s = &table[usize::from(b)];
                    if !s.is_empty() {
                        if out.len().saturating_add(s.len()) > max_len {
                            return Err(cmap::extracted_limit_error());
                        }
                        out.push_str(s);
                    }
                }
                Ok(())
            }
            Self::Utf16Be => decode_utf16be_bounded(bytes, out, max_len),
            Self::Lopdf(enc) => {
                if matches!(
                    enc,
                    lopdf::Encoding::SimpleEncoding(name)
                        if UNICODE_PREDEFINED_CMAPS.contains(name)
                ) {
                    return decode_utf16be_bounded(bytes, out, max_len);
                }
                // One-byte encodings expand at most 3 UTF-8 bytes per input byte.
                if bytes.len().saturating_mul(3) <= max_len.saturating_sub(out.len()) {
                    return enc
                        .write_to_string(bytes, out)
                        .map_err(|e| Error::Invalid(e.to_string()));
                }
                for chunk in bytes.chunks(4096) {
                    enc.write_to_string(chunk, out)
                        .map_err(|e| Error::Invalid(e.to_string()))?;
                    if out.len() > max_len {
                        return Err(cmap::extracted_limit_error());
                    }
                }
                Ok(())
            }
        }
    }
}

// Text and illustration bounds share the same axis-aligned matrix reader.
#[derive(Clone, Copy)]
struct AxisAligned {
    x: f64,
    y: f64,
    sx: f64,
    sy: f64,
}

impl AxisAligned {
    fn matrix(args: &[lopdf::Object]) -> Option<Self> {
        let [a, b, c, d, x, y] = args else {
            return None;
        };
        if b.as_float_f64().ok()? != 0.0 || c.as_float_f64().ok()? != 0.0 {
            return None;
        }
        Some(Self {
            x: x.as_float_f64().ok()?,
            y: y.as_float_f64().ok()?,
            sx: a.as_float_f64().ok()?,
            sy: d.as_float_f64().ok()?,
        })
    }
}

impl Counter {
    /// Native PDF contribution under default provider processing from a local file path.
    #[cfg(feature = "fs")]
    pub fn pdf_file(&self, path: impl AsRef<Path>) -> Result<PdfCount, Error> {
        use std::io::Read;
        const MAX_FILE_U64: u64 = MAX_PDF_FILE_BYTES as u64;
        self.model
            .pdf
            .ok_or_else(|| Error::Unsupported(format!("native PDF for {}", self.model.id)))?;
        let file = crate::file_input::input(path.as_ref())?;
        let len = file.metadata()?.len();
        if len > MAX_FILE_U64 {
            return Err(Error::Invalid(format!(
                "PDF exceeds maximum supported size of {} MiB",
                MAX_PDF_FILE_BYTES / (1024 * 1024)
            )));
        }
        let mut bytes = Vec::with_capacity(usize::try_from(len).unwrap_or(0));
        file.take(MAX_FILE_U64 + 1).read_to_end(&mut bytes)?;
        if bytes.len() as u64 > MAX_FILE_U64 {
            return Err(Error::Invalid(format!(
                "PDF exceeds maximum supported size of {} MiB",
                MAX_PDF_FILE_BYTES / (1024 * 1024)
            )));
        }
        self.pdf_bytes(&bytes)
    }

    /// Native PDF contribution under default provider processing from encoded bytes.
    pub fn pdf_bytes(&self, bytes: &[u8]) -> Result<PdfCount, Error> {
        self.inspect_pdf(bytes, Detail::Auto, false, |_, _| {})
    }

    // Visit each extracted page before reusing its text buffer. A native
    // request can count citation chunks or normalize extracted whitespace
    // without decoding the PDF twice. Visitors must not expand the buffer.
    pub(crate) fn inspect_pdf(
        &self,
        bytes: &[u8],
        detail: Detail,
        inspect_layout: bool,
        mut visit: impl FnMut(&mut String, Drawing),
    ) -> Result<PdfCount, Error> {
        let rule = self
            .model
            .pdf
            .ok_or_else(|| Error::Unsupported(format!("native PDF for {}", self.model.id)))?;
        if detail != Detail::Auto
            && (rule != crate::PdfRule::GeminiResolution || detail == Detail::Original)
        {
            return Err(Error::Unsupported(
                "unsupported PDF media resolution".into(),
            ));
        }
        if bytes.len() > MAX_PDF_FILE_BYTES {
            return Err(Error::Invalid(format!(
                "PDF exceeds maximum supported size of {} MiB",
                MAX_PDF_FILE_BYTES / (1024 * 1024)
            )));
        }
        let pdf = lopdf::Document::load_mem_with_options(
            bytes,
            lopdf::LoadOptions::with_max_decompressed_size(MAX_PDF_DECOMPRESSED_BYTES),
        )
        .map_err(map_lopdf_error)?;
        if pdf.is_encrypted() {
            return Err(Error::Invalid("encrypted PDF".into()));
        }
        let page_map = pdf.get_pages();
        if page_map.is_empty() {
            return Err(Error::Invalid("empty PDF page tree".into()));
        }
        if page_map.len() > MAX_PDF_PAGES {
            return Err(Error::Invalid(format!(
                "PDF exceeds maximum supported page count ({MAX_PDF_PAGES})"
            )));
        }
        let mut seen_ids = std::collections::HashSet::with_capacity(page_map.len());
        let mut pages = Vec::with_capacity(page_map.len());
        for (&page_num, &obj_id) in &page_map {
            if !seen_ids.insert(obj_id) {
                return Err(Error::Invalid(
                    "duplicate or cyclic PDF page object reference".into(),
                ));
            }
            pages.push((page_num, obj_id));
        }
        if rule == crate::PdfRule::GeminiEmbedding && pages.len() > 6 {
            return Err(Error::Invalid(
                "Gemini Embedding 2 accepts up to six PDF pages".into(),
            ));
        }
        use crate::PdfRule;
        // With an explicit Gemini 3/4 resolution the native text also
        // contributes. At the default, only visit page geometry.
        let visual = match rule {
            PdfRule::GeminiResolution => {
                let budget = match detail {
                    Detail::Low => 280,
                    Detail::High => 1120,
                    _ => 560,
                };
                pages
                    .iter()
                    .map(|&(_, id)| {
                        page_size(&pdf, id).map_or(budget, |(w, h)| gemini_grid(w, h, budget))
                    })
                    .sum()
            }
            PdfRule::Gemini25 | PdfRule::GeminiEmbedding => 258 * pages.len() as u64,
            PdfRule::OpenAi => OPENAI_FALLBACK * pages.len() as u64,
            PdfRule::Claude => pages
                .iter()
                .map(|&(_, id)| page_size(&pdf, id).map_or(1568, |(w, h)| claude_page(w, h)))
                .sum(),
        };
        if matches!(rule, PdfRule::Gemini25 | PdfRule::GeminiEmbedding)
            || (rule == PdfRule::GeminiResolution && detail == Detail::Auto)
        {
            return Ok(PdfCount {
                tokens: visual,
                pages: pages.len() as u64,
                extracted_text: None,
                visual_allowance: visual,
                quality: if rule == PdfRule::GeminiResolution {
                    Quality::Estimate
                } else {
                    Quality::Formula
                },
                scanned_warning: false,
            });
        }

        let mut extracted = String::new();
        let mut remaining_decompressed = MAX_PDF_DECOMPRESSED_BYTES;
        let mut total_content_refs = 0usize;
        let mut shared_streams: rustc_hash::FxHashMap<lopdf::ObjectId, Vec<u8>> =
            rustc_hash::FxHashMap::default();
        let mut shared_cache_bytes = 0usize;
        let mut stream_decoded_len: rustc_hash::FxHashMap<lopdf::ObjectId, usize> =
            rustc_hash::FxHashMap::default();
        let mut page_font_dicts_cache: rustc_hash::FxHashMap<
            lopdf::ObjectId,
            Rc<Vec<&lopdf::Dictionary>>,
        > = rustc_hash::FxHashMap::default();
        let mut tree_visiting: rustc_hash::FxHashSet<lopdf::ObjectId> =
            rustc_hash::FxHashSet::default();
        let mut cmap_cache: rustc_hash::FxHashMap<usize, Option<Rc<cmap::ToUnicodeCMap>>> =
            rustc_hash::FxHashMap::default();
        let mut font_cache: rustc_hash::FxHashMap<usize, FontEncoding<'_>> =
            rustc_hash::FxHashMap::default();
        let mut joined_buf: Vec<u8> = Vec::new();
        let mut page_text = String::new();
        let mut missing_text = false;

        for &(_, page_id) in &pages {
            let mut single_owned: Option<Vec<u8>> = None;
            let mut single_cached_id: Option<lopdf::ObjectId> = None;
            joined_buf.clear();
            let mut page_content_bytes = 0usize;

            match page_contents(&pdf, page_id) {
                PageContents::Empty => {}
                PageContents::Single(content_id) => {
                    total_content_refs += 1;
                    if total_content_refs > MAX_PDF_CONTENT_REFS {
                        return Err(Error::Invalid(
                            "PDF content stream references exceed maximum supported count".into(),
                        ));
                    }
                    if let Some(cached) = shared_streams.get(&content_id) {
                        page_content_bytes = cached.len();
                        if page_content_bytes > remaining_decompressed {
                            return Err(decompressed_limit_error());
                        }
                        single_cached_id = Some(content_id);
                    } else if let Some(&known_len) = stream_decoded_len.get(&content_id)
                        && known_len > remaining_decompressed
                    {
                        return Err(decompressed_limit_error());
                    } else if let Ok(lopdf::Object::Stream(stream)) = pdf.get_object(content_id) {
                        let decoded = stream
                            .decompressed_content_with_limit(remaining_decompressed)
                            .map_err(map_lopdf_error)?;
                        page_content_bytes = decoded.len();
                        if page_content_bytes > remaining_decompressed {
                            return Err(decompressed_limit_error());
                        }
                        stream_decoded_len.insert(content_id, decoded.len());
                        if shared_cache_bytes.saturating_add(decoded.len())
                            <= MAX_SHARED_STREAM_CACHE_BYTES
                        {
                            shared_cache_bytes += decoded.len();
                            shared_streams.insert(content_id, decoded);
                            single_cached_id = Some(content_id);
                        } else {
                            single_owned = Some(decoded);
                        }
                    }
                }
                PageContents::Array(arr) => {
                    let mut appended_any = false;
                    for item in arr {
                        total_content_refs += 1;
                        if total_content_refs > MAX_PDF_CONTENT_REFS {
                            return Err(Error::Invalid(
                                "PDF content stream references exceed maximum supported count"
                                    .into(),
                            ));
                        }
                        let Some(content_id) = resolve_content_stream_id(&pdf, item) else {
                            continue;
                        };
                        let sep = usize::from(appended_any);
                        if let Some(cached) = shared_streams.get(&content_id) {
                            let add = cached.len().saturating_add(sep);
                            page_content_bytes = page_content_bytes.saturating_add(add);
                            if page_content_bytes > remaining_decompressed {
                                return Err(decompressed_limit_error());
                            }
                            if appended_any {
                                joined_buf.push(b'\n');
                            }
                            joined_buf.extend_from_slice(cached);
                            appended_any = true;
                        } else {
                            if let Some(&known_len) = stream_decoded_len.get(&content_id)
                                && page_content_bytes
                                    .saturating_add(known_len)
                                    .saturating_add(sep)
                                    > remaining_decompressed
                            {
                                return Err(decompressed_limit_error());
                            }
                            if let Ok(lopdf::Object::Stream(stream)) = pdf.get_object(content_id) {
                                let budget = remaining_decompressed
                                    .saturating_sub(page_content_bytes)
                                    .saturating_sub(sep);
                                let decoded = stream
                                    .decompressed_content_with_limit(budget)
                                    .map_err(map_lopdf_error)?;
                                let add = decoded.len().saturating_add(sep);
                                page_content_bytes = page_content_bytes.saturating_add(add);
                                if page_content_bytes > remaining_decompressed {
                                    return Err(decompressed_limit_error());
                                }
                                stream_decoded_len.insert(content_id, decoded.len());
                                if appended_any {
                                    joined_buf.push(b'\n');
                                }
                                joined_buf.extend_from_slice(&decoded);
                                appended_any = true;
                                if shared_cache_bytes.saturating_add(decoded.len())
                                    <= MAX_SHARED_STREAM_CACHE_BYTES
                                {
                                    shared_cache_bytes += decoded.len();
                                    shared_streams.insert(content_id, decoded);
                                }
                            }
                        }
                    }
                }
            }
            remaining_decompressed = remaining_decompressed.saturating_sub(page_content_bytes);

            let content_slice: &[u8] = if let Some(ref owned) = single_owned {
                owned.as_slice()
            } else if let Some(cid) = single_cached_id {
                shared_streams.get(&cid).map_or(&[][..], Vec::as_slice)
            } else {
                joined_buf.as_slice()
            };

            page_text.clear();
            let mut layout = inspect_layout.then(layout::Layout::default);
            let mut page_font_dicts: Option<Rc<Vec<&lopdf::Dictionary>>> = None;
            let mut current_font_ptr: Option<usize> = None;
            let max_page_len = MAX_PDF_EXTRACTED_BYTES
                .saturating_sub(extracted.len())
                .saturating_sub(usize::from(!extracted.is_empty()));

            if !content_slice.is_empty() {
                let mut spacing = text::TextSpacing::default();
                for op_res in lopdf::content::Content::decode_iter(content_slice) {
                    let operation = op_res.map_err(|e| Error::Invalid(e.to_string()))?;
                    if let Some(layout) = layout.as_mut() {
                        layout.observe(&pdf, page_id, &operation);
                    }
                    let op = operation.operator.as_str();
                    let operands = operation.operands.as_slice();
                    spacing.observe(op, operands, &mut page_text, max_page_len)?;
                    match op {
                        "Tf" => {
                            let font_name = operands
                                .first()
                                .ok_or_else(|| Error::Invalid("missing font operand".into()))?
                                .as_name()
                                .map_err(|e| Error::Invalid(e.to_string()))?;
                            let font_dicts = match &page_font_dicts {
                                Some(dicts) => dicts,
                                None => {
                                    let resolved = resolve_node_font_dicts(
                                        &pdf,
                                        page_id,
                                        &mut page_font_dicts_cache,
                                        &mut tree_visiting,
                                    )?;
                                    page_font_dicts.insert(resolved)
                                }
                            };
                            let found_dict = font_dicts.iter().find_map(|dict| {
                                dict.get(font_name)
                                    .ok()
                                    .and_then(|val| pdf.dereference(val).ok())
                                    .and_then(|(_, obj)| obj.as_dict().ok())
                            });
                            current_font_ptr = match found_dict {
                                Some(font_dict) => {
                                    let ptr = font_dict as *const lopdf::Dictionary as usize;
                                    if let std::collections::hash_map::Entry::Vacant(slot) =
                                        font_cache.entry(ptr)
                                    {
                                        let enc = resolve_font_encoding(
                                            &pdf,
                                            font_dict,
                                            &mut remaining_decompressed,
                                            &mut cmap_cache,
                                        )?;
                                        slot.insert(enc);
                                    }
                                    Some(ptr)
                                }
                                None => None,
                            };
                        }
                        "Tj" | "TJ" | "'" | "\"" => {
                            let encoding = current_font_ptr
                                .and_then(|ptr| font_cache.get(&ptr))
                                .unwrap_or(&FontEncoding::Unmapped);
                            // The first two operands of " set word and character spacing.
                            let text = if op == "\"" {
                                operands.get(2..3).unwrap_or_default()
                            } else {
                                operands
                            };
                            spacing.collect(&mut page_text, encoding, text, max_page_len, 0)?;
                        }
                        _ => {}
                    }
                    if extracted.len().saturating_add(page_text.len()) > MAX_PDF_EXTRACTED_BYTES {
                        return Err(cmap::extracted_limit_error());
                    }
                }
                missing_text |= spacing.missing_text;
            }

            let drawing = layout.map_or(Drawing::None, |page| {
                page.drawing(&pdf, page_id, &page_text)
            });
            visit(&mut page_text, drawing);
            // A PDF producer may set a font and close the text object
            // without drawing anything. Don't charge a separator for it.
            if page_text.trim().is_empty() {
                missing_text = true;
                continue;
            }
            if !extracted.is_empty() {
                extracted.push('\n');
            }
            if extracted.len().saturating_add(page_text.len()) > MAX_PDF_EXTRACTED_BYTES {
                return Err(cmap::extracted_limit_error());
            }
            extracted.push_str(&page_text);
        }
        let text = self.text(&extracted)?;
        let scanned_warning = missing_text || text.tokens == 0;
        Ok(PdfCount {
            tokens: text.tokens + visual,
            quality: Quality::Estimate,
            pages: pages.len() as u64,
            extracted_text: Some(text),
            visual_allowance: visual,
            scanned_warning,
        })
    }
}

#[cfg(all(test, feature = "bundled-openai"))]
#[test]
fn pdf_identity_fonts_use_declared_collection_and_prefer_explicit_text() {
    use lopdf::{Document, Object, Stream, dictionary};
    let counter = Counter::new("gpt-4o", crate::Options::default()).unwrap();
    let check = |registry: &str,
                 ordering: &str,
                 ops: &str,
                 override_map: bool,
                 expected: &str,
                 warning: bool| {
        let mut doc =
            Document::load_mem(include_bytes!("../../tests/fixtures/two-pages.pdf")).unwrap();
        let page = doc.get_pages()[&1];
        let descendant = doc.add_object(dictionary! {
            "Type"=>"Font","Subtype"=>"CIDFontType0",
            "CIDSystemInfo"=>dictionary!{
                "Registry"=>Object::string_literal(registry),
                "Ordering"=>Object::string_literal(ordering),
                "Supplement"=>0,
            },
        });
        let mut font = dictionary! {
            "Type"=>"Font","Subtype"=>"Type0","Encoding"=>"Identity-H",
            "DescendantFonts"=>vec![Object::Reference(descendant)],
        };
        if override_map {
            let map = b"begincmap\n1 beginbfchar\n<03e8> <0058>\nendbfchar\nendcmap";
            font.set(
                "ToUnicode",
                doc.add_object(Stream::new(dictionary! {}, map.to_vec())),
            );
        }
        let font = doc.add_object(font);
        doc.get_object_mut(page).unwrap().as_dict_mut().unwrap().set("Resources",
            dictionary!{"Font"=>dictionary!{"F"=>font,"A"=>dictionary!{
                "Type"=>"Font","Subtype"=>"Type1","BaseFont"=>"Helvetica","Encoding"=>"WinAnsiEncoding"
            }}});
        doc.change_page_content(
            page,
            format!("BT /F 12 Tf {ops} /A 12 Tf (ok) Tj ET").into_bytes(),
        )
        .unwrap();
        let mut bytes = Vec::new();
        doc.save_to(&mut bytes).unwrap();
        let mut pages = Vec::new();
        let count = counter
            .inspect_pdf(&bytes, Detail::Auto, false, |s, _| pages.push(s.clone()))
            .unwrap();
        assert_eq!(pages[0], format!("{expected}ok\n"), "{registry}-{ordering}");
        assert_eq!(count.scanned_warning, warning, "{registry}-{ordering}");
    };
    // CID 1000 differs across all five published Adobe pdf2unicode files.
    for (order, expected) in [
        ("CNS1", "汗"),
        ("GB1", "拜"),
        ("Japan1", "レ"),
        ("KR", "래"),
        ("Korea1", "ャ"),
    ] {
        check("Adobe", order, "<03e8> Tj", false, expected, false);
    }
    check("Adobe", "Korea1", "<0989059e> Tj", false, "안녕", false);
    check("Adobe", "Korea1", "<03e8> Tj", true, "X", false);
    check("Adobe", "Identity", "<03e8> Tj", false, "", true);
    check("Other", "Korea1", "<03e8> Tj", false, "", true);
    check(
        "Adobe",
        "Identity",
        "/Span << /ActualText (Y) >> BDC <03e8> Tj EMC",
        false,
        "Y",
        false,
    );
}
