//! Bounded page inspection for standalone documents and native requests.
use super::{Detail, PdfCount, claude_grid, gemini_grid};
use crate::{Counter, Error, Quality};
#[cfg(feature = "fs")]
use std::path::Path;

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
    let n = (value.as_float_f64().ok()? * 1000.).round();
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

/// Only a single unambiguous page-sized image is treated as a scan.
/// Form objects, inline images and compound layouts retain the fallback.
#[derive(Default)]
pub(crate) enum Drawing {
    #[default]
    None,
    FullImage(u64, u64),
    MixedPaths,
    Other,
}

fn full_image(
    pdf: &lopdf::Document,
    id: lopdf::ObjectId,
    operands: &[lopdf::Object],
    image: Option<Rect>,
) -> Option<Drawing> {
    let image = image?;
    let page = Rect::visible(pdf, id)?;
    if image.left > page.left
        || image.bottom > page.bottom
        || image.right < page.right
        || image.top < page.top
    {
        return None;
    }
    let (w, h) = page.size()?;
    let [name] = operands else {
        return None;
    };
    // Inspect the resource dictionary only. Never expand image streams.
    let resources = inherited(pdf, id, b"Resources")?.as_dict().ok()?;
    let objects = resources.get_deref(b"XObject", pdf).ok()?.as_dict().ok()?;
    let image = objects
        .get_deref(name.as_name().ok()?, pdf)
        .ok()?
        .as_stream()
        .ok()?;
    (image.dict.get(b"Subtype").ok()?.as_name().ok()? == b"Image")
        .then_some(Drawing::FullImage(w, h))
}

fn image_transform(operands: &[lopdf::Object]) -> Option<Rect> {
    let [a, b, c, d, e, f] = operands else {
        return None;
    };
    if b.as_float_f64().ok()? != 0. || c.as_float_f64().ok()? != 0. {
        return None;
    }
    let (left, bottom) = (points(e)?, points(f)?);
    Some(Rect {
        left,
        bottom,
        right: left + points(a)?,
        top: bottom + points(d)?,
    })
}

impl Counter {
    /// Native PDF contribution under default provider processing from a local file path.
    #[cfg(feature = "fs")]
    pub fn pdf_file(&self, path: impl AsRef<Path>) -> Result<PdfCount, Error> {
        use std::io::Read;
        const MAX_PDF_FILE_BYTES: u64 = 100 * 1024 * 1024;
        self.model
            .pdf
            .ok_or_else(|| Error::Unsupported(format!("native PDF for {}", self.model.id)))?;
        let file = crate::file_input::input(path.as_ref())?;
        let len = file.metadata()?.len();
        if len > MAX_PDF_FILE_BYTES {
            return Err(Error::Invalid(format!(
                "PDF exceeds maximum supported size of {} MiB",
                MAX_PDF_FILE_BYTES / (1024 * 1024)
            )));
        }
        let mut bytes = Vec::with_capacity(usize::try_from(len).unwrap_or(0));
        file.take(MAX_PDF_FILE_BYTES + 1).read_to_end(&mut bytes)?;
        if bytes.len() as u64 > MAX_PDF_FILE_BYTES {
            return Err(Error::Invalid(format!(
                "PDF exceeds maximum supported size of {} MiB",
                MAX_PDF_FILE_BYTES / (1024 * 1024)
            )));
        }
        self.pdf_bytes(&bytes)
    }

    /// Native PDF contribution under default provider processing from encoded bytes.
    pub fn pdf_bytes(&self, bytes: &[u8]) -> Result<PdfCount, Error> {
        self.inspect_pdf(bytes, Detail::Auto, |_, _| {})
    }

    // Visit each extracted page before reusing its text buffer. A native
    // request can count citation chunks or normalize extracted whitespace
    // without decoding the PDF twice. Visitors must not expand the buffer.
    pub(crate) fn inspect_pdf(
        &self,
        bytes: &[u8],
        detail: Detail,
        mut visit: impl FnMut(&mut String, Drawing),
    ) -> Result<PdfCount, Error> {
        const MAX_PDF_FILE_BYTES: usize = 100 * 1024 * 1024;
        const MAX_PDF_PAGES: usize = 10_000;
        const MAX_PDF_EXTRACTED_BYTES: usize = 64 * 1024 * 1024;
        const MAX_PDF_DECOMPRESSED_BYTES: usize = 64 * 1024 * 1024;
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
        .map_err(|e| Error::Invalid(e.to_string()))?;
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
        let mut stream_ref_counts: rustc_hash::FxHashMap<lopdf::ObjectId, u32> =
            rustc_hash::FxHashMap::default();
        let mut page_content_ids: Vec<Vec<lopdf::ObjectId>> = Vec::with_capacity(pages.len());
        for &(_, page_id) in &pages {
            let cids = pdf.get_page_contents(page_id);
            for &cid in &cids {
                *stream_ref_counts.entry(cid).or_insert(0) += 1;
            }
            page_content_ids.push(cids);
        }
        let mut shared_streams: rustc_hash::FxHashMap<lopdf::ObjectId, Vec<u8>> =
            rustc_hash::FxHashMap::default();
        let mut font_cache: rustc_hash::FxHashMap<usize, lopdf::Encoding<'_>> =
            rustc_hash::FxHashMap::default();
        let mut page_text = String::new();

        fn collect_pdf_text(
            out: &mut String,
            encoding: &lopdf::Encoding<'_>,
            operands: &[lopdf::Object],
        ) -> Result<(), Error> {
            // TJ can advance the cursor next to an already encoded space.
            // Inspect the next nonempty *decoded* run before adding a gap.
            let mut gap = false;
            for operand in operands {
                match operand {
                    lopdf::Object::String(bytes, _) => {
                        let start = out.len();
                        encoding
                            .write_to_string(bytes, out)
                            .map_err(|e| Error::Invalid(e.to_string()))?;
                        if gap && out.len() > start {
                            if !out[start..].starts_with(char::is_whitespace) {
                                out.insert(start, ' ');
                            }
                            gap = false;
                        }
                    }
                    lopdf::Object::Array(arr) => {
                        collect_pdf_text(out, encoding, arr)?;
                        out.push(' ');
                        gap = false;
                    }
                    // TJ adjustments use the same units for integer and real
                    // operands. Apply the word-gap heuristic to both forms.
                    value if value.as_float_f64().is_ok_and(|offset| offset < -100.0) => {
                        gap = !out.is_empty() && !out.ends_with(char::is_whitespace);
                    }
                    _ => {}
                }
            }
            Ok(())
        }

        let mut missing_text = false;
        for (&(_, page_id), cids) in pages.iter().zip(&page_content_ids) {
            // Decompress each page's content stream once and charge every page reference against
            // `remaining_decompressed` so thousands of pages sharing one huge non-text stream
            // cannot amplify CPU/RAM 10,000× while avoiding `lopdf`'s O(P² log P) per-page
            // `get_pages()` rebuild and 2× zlib decompression.
            let mut single_owned: Option<Vec<u8>> = None;
            let mut joined_buf: Vec<u8> = Vec::new();
            let mut page_content_bytes = 0usize;
            for (ci, &content_id) in cids.iter().enumerate() {
                let rem_refs = stream_ref_counts.get_mut(&content_id).copied().unwrap_or(1);
                let decoded_slice: Option<&[u8]> = if let Some(cached) =
                    shared_streams.get(&content_id)
                {
                    let len = cached.len();
                    page_content_bytes = page_content_bytes.saturating_add(len);
                    if page_content_bytes > remaining_decompressed {
                        return Err(Error::Invalid(format!(
                            "PDF decompressed content exceeds maximum supported size of {} MiB",
                            MAX_PDF_DECOMPRESSED_BYTES / (1024 * 1024)
                        )));
                    }
                    Some(cached.as_slice())
                } else {
                    match pdf.get_object(content_id) {
                        Ok(lopdf::Object::Stream(stream)) => {
                            let budget = remaining_decompressed.saturating_sub(page_content_bytes);
                            let decoded = stream
                                .decompressed_content_with_limit(budget)
                                .map_err(|e| Error::Invalid(e.to_string()))?;
                            page_content_bytes = page_content_bytes.saturating_add(decoded.len());
                            if page_content_bytes > remaining_decompressed {
                                return Err(Error::Invalid(format!(
                                    "PDF decompressed content exceeds maximum supported size of {} MiB",
                                    MAX_PDF_DECOMPRESSED_BYTES / (1024 * 1024)
                                )));
                            }
                            if rem_refs > 1 {
                                shared_streams.insert(content_id, decoded);
                                shared_streams.get(&content_id).map(Vec::as_slice)
                            } else if cids.len() == 1 {
                                single_owned = Some(decoded);
                                None
                            } else {
                                if ci > 0 {
                                    joined_buf.push(b'\n');
                                }
                                joined_buf.extend_from_slice(&decoded);
                                None
                            }
                        }
                        _ => None,
                    }
                };
                if let Some(slice) = decoded_slice
                    && cids.len() > 1
                {
                    if ci > 0 {
                        joined_buf.push(b'\n');
                    }
                    joined_buf.extend_from_slice(slice);
                }
            }
            remaining_decompressed = remaining_decompressed.saturating_sub(page_content_bytes);

            let content_slice: &[u8] = if cids.len() == 1 {
                if let Some(ref owned) = single_owned {
                    owned.as_slice()
                } else {
                    shared_streams.get(&cids[0]).map_or(&[][..], Vec::as_slice)
                }
            } else {
                joined_buf.as_slice()
            };

            let fonts = pdf
                .get_page_fonts(page_id)
                .map_err(|e| Error::Invalid(e.to_string()))?;
            let mut page_encodings: rustc_hash::FxHashMap<&[u8], usize> =
                rustc_hash::FxHashMap::default();
            page_encodings.reserve(fonts.len());
            for (name, font_dict) in &fonts {
                let ptr = (*font_dict) as *const lopdf::Dictionary as usize;
                if let std::collections::hash_map::Entry::Vacant(slot) = font_cache.entry(ptr) {
                    // Charge unique `/ToUnicode` CMap stream bytes against `remaining_decompressed`.
                    if let Ok(to_uni_ref) = font_dict.get(b"ToUnicode")
                        && let Ok(lopdf::Object::Stream(cmap_stream)) = match to_uni_ref {
                            lopdf::Object::Reference(id) => pdf.get_object(*id),
                            other => Ok(other),
                        }
                    {
                        let cmap_bytes = cmap_stream
                            .decompressed_content_with_limit(remaining_decompressed.max(1))
                            .map_err(|e| Error::Invalid(e.to_string()))?
                            .len();
                        if cmap_bytes > remaining_decompressed {
                            return Err(Error::Invalid(format!(
                                "PDF decompressed content exceeds maximum supported size of {} MiB",
                                MAX_PDF_DECOMPRESSED_BYTES / (1024 * 1024)
                            )));
                        }
                        remaining_decompressed = remaining_decompressed.saturating_sub(cmap_bytes);
                    }
                    let enc = font_dict
                        .get_font_encoding_with_limit(&pdf, remaining_decompressed.max(1))
                        .map_err(|e| Error::Invalid(e.to_string()))?;
                    slot.insert(enc);
                }
                page_encodings.insert(name.as_slice(), ptr);
            }

            page_text.clear();
            let mut drawing = Drawing::None;
            let (mut fill, mut stroke) = (false, false);
            let mut transform = None;
            let mut transforms = 0usize;
            let mut current_encoding: Option<&lopdf::Encoding<'_>> = None;
            if !content_slice.is_empty() {
                for op_res in lopdf::content::Content::decode_iter(content_slice) {
                    let operation = op_res.map_err(|e| Error::Invalid(e.to_string()))?;
                    match operation.operator.as_ref() {
                        "cm" if rule == PdfRule::OpenAi => {
                            transforms += 1;
                            transform = image_transform(&operation.operands);
                        }
                        "Q" => transform = None,
                        "Do" if rule == PdfRule::OpenAi => {
                            drawing = if matches!(drawing, Drawing::None) && transforms == 1 {
                                full_image(&pdf, page_id, &operation.operands, transform)
                                    .unwrap_or(Drawing::Other)
                            } else {
                                Drawing::Other
                            };
                        }
                        "BI" => drawing = Drawing::Other,
                        // Mixed fills and strokes can be rendered as a
                        // figure even without a bitmap XObject.
                        "f" | "f*" | "F" => fill = true,
                        "S" | "s" => stroke = true,
                        "B" | "B*" | "b" | "b*" => {
                            fill = true;
                            stroke = true;
                        }
                        "Tf" => {
                            let current_font = operation
                                .operands
                                .first()
                                .ok_or_else(|| Error::Invalid("missing font operand".into()))?
                                .as_name()
                                .map_err(|e| Error::Invalid(e.to_string()))?;
                            current_encoding = page_encodings
                                .get(current_font)
                                .and_then(|ptr| font_cache.get(ptr));
                        }
                        "Tj" | "TJ" => {
                            if let Some(encoding) = current_encoding {
                                collect_pdf_text(&mut page_text, encoding, &operation.operands)?;
                            }
                        }
                        "'" => {
                            if let Some(encoding) = current_encoding {
                                if !page_text.is_empty() && !page_text.ends_with('\n') {
                                    page_text.push('\n');
                                }
                                collect_pdf_text(&mut page_text, encoding, &operation.operands)?;
                            }
                        }
                        "\"" => {
                            if let Some(encoding) = current_encoding {
                                if !page_text.is_empty() && !page_text.ends_with('\n') {
                                    page_text.push('\n');
                                }
                                if let Some(string_operand) = operation.operands.get(2) {
                                    collect_pdf_text(
                                        &mut page_text,
                                        encoding,
                                        std::slice::from_ref(string_operand),
                                    )?;
                                }
                            }
                        }
                        "T*" | "ET" if !page_text.is_empty() && !page_text.ends_with('\n') => {
                            page_text.push('\n');
                        }
                        _ => {}
                    }
                    if extracted.len().saturating_add(page_text.len()) > MAX_PDF_EXTRACTED_BYTES {
                        return Err(Error::Invalid(format!(
                            "extracted PDF text exceeds maximum supported size of {} MiB",
                            MAX_PDF_EXTRACTED_BYTES / (1024 * 1024)
                        )));
                    }
                }
            }

            // Release shared content streams once their final page reference has been consumed.
            for &content_id in cids {
                if let Some(cnt) = stream_ref_counts.get_mut(&content_id) {
                    *cnt = cnt.saturating_sub(1);
                    if *cnt == 0 {
                        shared_streams.remove(&content_id);
                    }
                }
            }

            if fill && stroke && matches!(drawing, Drawing::None) {
                drawing = Drawing::MixedPaths;
            }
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
                return Err(Error::Invalid(format!(
                    "extracted PDF text exceeds maximum supported size of {} MiB",
                    MAX_PDF_EXTRACTED_BYTES / (1024 * 1024)
                )));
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
