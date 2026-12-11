use crate::{Count, Counter, Error, Quality, Vision};
use serde::{Deserialize, Serialize};
#[cfg(all(feature = "fs", any(feature = "image", feature = "pdf")))]
use std::path::Path;

/// Image detail / resolution setting for multimodal vision sizing formulas.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Detail {
    /// Model-default detail setting.
    #[default]
    Auto,
    /// Low-resolution / reduced-token mode.
    Low,
    /// High-resolution tiled or high-budget patch mode.
    High,
    /// Native / original-resolution detail tier (supported on select OpenAI & Gemma 4 models).
    Original,
}

fn patches(w: u64, h: u64, side: u64) -> u64 {
    w.div_ceil(side) * h.div_ceil(side)
}

fn claude(w: u64, h: u64, high: bool) -> u64 {
    let (edge, budget) = if high { (2576, 4784) } else { (1568, 1568) };
    let (long, short) = (w.max(h), w.min(h));
    let short_at =
        |n: u64| ((short as f64 * n as f64 / long as f64).round_ties_even() as u64).max(1);
    let mut lo = 1;
    let mut hi = long.min(edge) + 1;
    while lo + 1 < hi {
        let mid = (lo + hi) / 2;
        if patches(mid, short_at(mid), 28) <= budget {
            lo = mid
        } else {
            hi = mid
        }
    }
    patches(lo, short_at(lo), 28)
}

fn tiled(w: u64, h: u64, detail: Detail, base: u64, tile: u64) -> Result<u64, Error> {
    match detail {
        Detail::Low => Ok(base),
        Detail::Original => Err(Error::Unsupported(
            "original detail on a tiled model".into(),
        )),
        _ => {
            let scale = (2048.0 / w.max(h) as f64)
                .min(768.0 / w.min(h) as f64)
                .min(1.0);
            let resized = |n: u64| ((n as f64 * scale).floor() as u64).max(1);
            Ok(base + tile * patches(resized(w), resized(h), 512))
        }
    }
}

fn openai_patches(w: u64, h: u64, kind: Vision, detail: Detail) -> Result<u64, Error> {
    use Detail::*;
    use Vision::*;
    let (edge, budget) = match (kind, detail) {
        (Patch41mini | Patch52, Original) => {
            return Err(Error::Unsupported("original detail on this model".into()));
        }
        (Patch41mini | Patch52, _) | (Patch54, Low) => (2048, 6144),
        (Patch54, Original) | (Patch55, Original | Auto) => (6000, 10000),
        (Patch6 | Patch56, Original | Auto) => (65535, 0),
        (_, Low) => (512, 0),
        (Patch6, High) => (65535, 2500),
        _ => (2048, 2500),
    };
    let scale = (edge as f64 / w.max(h) as f64).min(1.);
    let fit = |n: u64| ((n as f64 * scale).round() as u64).max(1);
    let (w, h) = (fit(w), fit(h));
    let mut count = patches(w, h, 32);
    if budget > 0 && count > budget {
        let shrink = (1024. * budget as f64 / (w * h) as f64).sqrt();
        let adjust = |n: u64| {
            let p = n as f64 * shrink / 32.;
            p.floor() / p
        };
        let factor = shrink * adjust(w).min(adjust(h));
        let resized = |n: u64| ((n as f64 * factor).floor() as u64).max(1);
        count = patches(resized(w), resized(h), 32);
    }
    if count > 30000 {
        return Err(Error::Invalid(
            "image exceeds 30,000 patches at selected detail".into(),
        ));
    }
    let hundredths = if kind == Patch41mini { 162 } else { 120 };
    Ok((count * hundredths).div_ceil(100))
}

/// Native PDF token breakdown returned by [`Counter::pdf_bytes`] and [`Counter::pdf_file`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PdfCount {
    /// Total estimated or formula tokens (selectable text plus visual page allowance).
    pub tokens: u64,
    /// Fidelity tier (`Formula` for page-only rules, `Estimate` for text+vision rules).
    pub quality: Quality,
    /// Number of pages in the PDF.
    pub pages: u64,
    /// Count of locally extracted selectable text, or `None` for page-only PDF rules.
    pub extracted_text: Option<Count>,
    /// Per-page visual token allowance summed across all pages.
    pub visual_allowance: u64,
    /// True when a text+vision PDF rule extracted zero selectable text tokens on a nonempty document.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub scanned_warning: bool,
}

impl Counter {
    /// Calculate the image contribution for the provider's native vision input.
    pub fn image(&self, width: u32, height: u32, detail: Detail) -> Result<Count, Error> {
        if width == 0 || height == 0 {
            return Err(Error::Invalid("image dimensions must be positive".into()));
        }
        let (w, h) = (u64::from(width), u64::from(height));
        let rule = self
            .model
            .vision
            .ok_or_else(|| Error::Unsupported(format!("image sizing for {}", self.model.id)))?;
        use Vision::*;
        let tokens = match rule {
            ClaudeHigh | ClaudeStandard => {
                if detail != Detail::Auto {
                    return Err(Error::Unsupported(
                        "Claude uses automatic resolution".into(),
                    ));
                }
                claude(w, h, rule == ClaudeHigh)
            }
            KimiK2 | KimiK3 => {
                if detail != Detail::Auto {
                    return Err(Error::Unsupported(
                        "Kimi uses automatic image resolution".into(),
                    ));
                }
                // MoonViT limits unmerged 14px patches before padding to the 2x2 merge grid.
                let budget = if rule == KimiK2 { 16384.0 } else { 65536.0 };
                let area = (w / 14).max(1) * (h / 14).max(1);
                let scale = (budget / area as f64)
                    .sqrt()
                    .min(7168.0 / w as f64)
                    .min(7168.0 / h as f64)
                    .min(1.);
                let fitted = |side: u64| ((side as f64 * scale) as u64).clamp(1, 7168);
                patches(fitted(w), fitted(h), 28)
            }
            Mistral1540 => {
                if self.model.backend != crate::Backend::Artifact && w.max(h) > 10_000 {
                    return Err(Error::Invalid(
                        "Mistral API image exceeds 10000 pixels per side".into(),
                    ));
                }
                if detail != Detail::Auto {
                    return Err(Error::Unsupported(
                        "Mistral uses automatic image resolution".into(),
                    ));
                }
                let ratio = (w.max(h) as f64 / 1540.).max(1.);
                let grid = |side: u64| {
                    ((side as f64 / ratio).round_ties_even() as u64)
                        .max(1)
                        .div_ceil(28)
                };
                // Each patch row ends with IMG_BREAK; the final break is replaced by IMG_END.
                (grid(w) + 1) * grid(h)
            }
            GeminiEmbedding => {
                if w > 16_384 || h > 16_384 {
                    return Err(Error::Invalid(
                        "Gemini Embedding 2 supports images up to 16384 pixels per side".into(),
                    ));
                }
                if detail != Detail::Auto {
                    return Err(Error::Unsupported(
                        "Gemini Embedding 2 uses fixed image resolution".into(),
                    ));
                }
                258
            }
            GeminiTiled => {
                if detail == Detail::Low || (w <= 384 && h <= 384) {
                    258
                } else {
                    patches(w, h, 768) * 258
                }
            }
            QwenVl28 => {
                // Qwen2.5/3-VL resizes to a 28px grid clamped to [4, 16384] visual tokens + 2 markers.
                let raw = patches(w, h, 28);
                raw.clamp(4, 16_384) + 2
            }
            QwenVl32 => {
                // Qwen3.5/3.8/4 Qwen2VLImageProcessorFast: patch_size=16, merge_size=2 (32px grid),
                // shortest_edge=65536 (64 tokens), longest_edge=16777216 (16384 tokens) + 2 markers.
                const FACTOR: f64 = 32.0;
                const MIN_PIXELS: f64 = 65_536.0;
                const MAX_PIXELS: f64 = 16_777_216.0;
                let mut h_bar = ((h as f64 / FACTOR).round() as u64).max(1) * 32;
                let mut w_bar = ((w as f64 / FACTOR).round() as u64).max(1) * 32;
                let area = (h_bar as f64) * (w_bar as f64);
                let raw_area = (h as f64) * (w as f64);
                if area > MAX_PIXELS {
                    let beta = (if raw_area > MAX_PIXELS {
                        raw_area
                    } else {
                        area
                    } / MAX_PIXELS)
                        .sqrt();
                    h_bar = ((h as f64 / beta / FACTOR).floor() as u64).max(1) * 32;
                    w_bar = ((w as f64 / beta / FACTOR).floor() as u64).max(1) * 32;
                    // Re-bound the wider edge if clamping the thin edge to 32px exceeded MAX_PIXELS.
                    if (h_bar as f64) * (w_bar as f64) > MAX_PIXELS {
                        let max_patches = (MAX_PIXELS / (FACTOR * FACTOR)) as u64;
                        if h_bar <= w_bar {
                            w_bar = (max_patches / (h_bar / 32)).max(1) * 32;
                        } else {
                            h_bar = (max_patches / (w_bar / 32)).max(1) * 32;
                        }
                    }
                } else if area < MIN_PIXELS {
                    let beta = (MIN_PIXELS / raw_area).sqrt();
                    h_bar = ((h as f64 * beta / FACTOR).ceil() as u64).max(1) * 32;
                    w_bar = ((w as f64 * beta / FACTOR).ceil() as u64).max(1) * 32;
                }
                (h_bar / 32).saturating_mul(w_bar / 32).saturating_add(2)
            }
            Llama4Vision => {
                // Llama 4 splits into 336px tiles (up to 16) plus 1 global overview tile (144 tokens each).
                let tiles = patches(w, h, 336).clamp(1, 16);
                (tiles + 1) * 144
            }
            Gemma4 => {
                // Gemma 4 UnifiedImageProcessor: patch_size=16, pooling_kernel_size=3 (48px merged stride),
                // aspect-ratio preserving resize bounded by max_soft_tokens (70/280/560/1120) + 2 (<|image>, <image|>).
                let max_soft: u64 = match detail {
                    Detail::Low => 70,
                    Detail::Auto => 280,
                    Detail::High => 560,
                    Detail::Original => 1120,
                };
                let target_px = (max_soft * 48 * 48) as f64;
                let src_px = (w as f64) * (h as f64);
                let scale = if src_px > target_px {
                    (target_px / src_px).sqrt()
                } else {
                    1.0
                };
                let mut gw = ((w as f64 * scale / 48.0).floor() as u64).max(1);
                let mut gh = ((h as f64 * scale / 48.0).floor() as u64).max(1);
                if gw.saturating_mul(gh) > max_soft {
                    if gw >= gh {
                        gw = (max_soft / gh).max(1);
                        if gw.saturating_mul(gh) > max_soft {
                            gh = (max_soft / gw).max(1);
                        }
                    } else {
                        gh = (max_soft / gw).max(1);
                        if gw.saturating_mul(gh) > max_soft {
                            gw = (max_soft / gh).max(1);
                        }
                    }
                }
                gw * gh + 2
            }
            Tile85 => tiled(w, h, detail, 85, 170)?,
            Tile70 => tiled(w, h, detail, 70, 140)?,
            Tile75 => tiled(w, h, detail, 75, 150)?,
            Tile2833 => tiled(w, h, detail, 2833, 5667)?,
            _ => openai_patches(w, h, rule, detail)?,
        };
        Ok(Count {
            tokens,
            quality: Quality::Formula,
            method: format!("{rule:?}/{detail:?}"),
        })
    }
    /// Inspect the file header without decoding pixels.
    #[cfg(all(feature = "image", feature = "fs"))]
    pub fn image_file(&self, path: impl AsRef<Path>, detail: Detail) -> Result<Count, Error> {
        let size = imagesize::size(path).map_err(|e| match e {
            imagesize::ImageError::IoError(io_err) => Error::Io(io_err),
            other => Error::Invalid(other.to_string()),
        })?;
        self.image_size(size, detail)
    }

    /// Read dimensions directly from an encoded image in memory.
    #[cfg(feature = "image")]
    pub fn image_bytes(&self, bytes: &[u8], detail: Detail) -> Result<Count, Error> {
        let size = imagesize::blob_size(bytes).map_err(|e| Error::Invalid(e.to_string()))?;
        self.image_size(size, detail)
    }

    #[cfg(feature = "image")]
    fn image_size(&self, size: imagesize::ImageSize, detail: Detail) -> Result<Count, Error> {
        let dimension = |n: usize| {
            u32::try_from(n).map_err(|_| Error::Invalid("oversized image dimension".into()))
        };
        self.image(dimension(size.width)?, dimension(size.height)?, detail)
    }
    /// Native PDF contribution under default provider processing from a local file path.
    #[cfg(all(feature = "pdf", feature = "fs"))]
    pub fn pdf_file(&self, path: impl AsRef<Path>) -> Result<PdfCount, Error> {
        use std::io::Read;
        const MAX_PDF_FILE_BYTES: u64 = 100 * 1024 * 1024;
        self.model
            .pdf
            .ok_or_else(|| Error::Unsupported(format!("native PDF for {}", self.model.id)))?;
        let file = std::fs::File::open(path)?;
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
    #[cfg(feature = "pdf")]
    pub fn pdf_bytes(&self, bytes: &[u8]) -> Result<PdfCount, Error> {
        const MAX_PDF_FILE_BYTES: usize = 100 * 1024 * 1024;
        const MAX_PDF_PAGES: usize = 10_000;
        const MAX_PDF_EXTRACTED_BYTES: usize = 64 * 1024 * 1024;
        const MAX_PDF_DECOMPRESSED_BYTES: usize = 64 * 1024 * 1024;
        let rule = self
            .model
            .pdf
            .ok_or_else(|| Error::Unsupported(format!("native PDF for {}", self.model.id)))?;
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
        if matches!(
            rule,
            crate::PdfRule::Gemini25 | crate::PdfRule::GeminiEmbedding
        ) {
            let visual = 258 * pages.len() as u64;
            return Ok(PdfCount {
                tokens: visual,
                pages: pages.len() as u64,
                extracted_text: None,
                visual_allowance: visual,
                quality: Quality::Formula,
                scanned_warning: false,
            });
        }
        let mut extracted = String::new();
        let mut remaining_decompressed = MAX_PDF_DECOMPRESSED_BYTES;
        let mut content_stream_sizes: std::collections::HashMap<lopdf::ObjectId, usize> =
            std::collections::HashMap::new();
        for (idx, &(page_num, page_id)) in pages.iter().enumerate() {
            // Account for each page's decompressed content streams against a cumulative budget
            // before invoking `extract_text_with_limit` so thousands of pages sharing one huge
            // non-text `/Contents` stream cannot amplify CPU/RAM 10,000×.
            let mut page_content_bytes = 0usize;
            for content_id in pdf.get_page_contents(page_id) {
                let stream_len = if let Some(&cached) = content_stream_sizes.get(&content_id) {
                    cached
                } else {
                    let len = match pdf.get_object(content_id) {
                        Ok(lopdf::Object::Stream(stream)) => {
                            let budget = remaining_decompressed.saturating_sub(page_content_bytes);
                            let decoded = stream
                                .decompressed_content_with_limit(budget)
                                .map_err(|e| Error::Invalid(e.to_string()))?;
                            decoded.len()
                        }
                        _ => 0,
                    };
                    content_stream_sizes.insert(content_id, len);
                    len
                };
                page_content_bytes = page_content_bytes.saturating_add(stream_len);
                if page_content_bytes > remaining_decompressed {
                    return Err(Error::Invalid(format!(
                        "PDF decompressed content exceeds maximum supported size of {} MiB",
                        MAX_PDF_DECOMPRESSED_BYTES / (1024 * 1024)
                    )));
                }
            }
            let page_text = pdf
                .extract_text_with_limit(&[page_num], remaining_decompressed.max(1))
                .map_err(|e| Error::Invalid(e.to_string()))?;
            remaining_decompressed = remaining_decompressed.saturating_sub(page_content_bytes);
            if idx > 0 && !extracted.is_empty() && !page_text.is_empty() {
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
        let per_page_visual = match rule {
            crate::PdfRule::OpenAi => 1105,
            _ => 1568,
        };
        let visual = per_page_visual * pages.len() as u64;
        let scanned_warning = extracted.trim().is_empty() || text.tokens == 0;
        Ok(PdfCount {
            tokens: text.tokens + visual,
            quality: Quality::Estimate,
            pages: pages.len() as u64,
            extracted_text: Some(text),
            visual_allowance: visual,
            scanned_warning,
        })
    }

    /// Estimate video input tokens from clip duration, sampling FPS (default 1.0), and optional frame dimensions.
    pub fn video(
        &self,
        duration_ms: u64,
        fps: Option<f64>,
        width: Option<u32>,
        height: Option<u32>,
        detail: Detail,
    ) -> Result<Count, Error> {
        let fps = fps.unwrap_or(1.0);
        if !fps.is_finite() || fps <= 0.0 {
            return Err(Error::Invalid("video fps must be positive".into()));
        }
        if width.is_some() != height.is_some() {
            return Err(Error::Invalid(
                "video width and height must both be provided or both omitted".into(),
            ));
        }
        let scaled_milli = fps * 1000.0;
        let is_exact_milli = scaled_milli.is_finite()
            && (1.0..=1e15).contains(&scaled_milli)
            && (scaled_milli - scaled_milli.round()).abs() <= 1e-12 * scaled_milli;
        let frames = if duration_ms == 0 {
            0u64
        } else if fps.fract() == 0.0 && fps <= u64::MAX as f64 {
            let exact = u128::from(duration_ms)
                .checked_mul(fps as u128)
                .map(|p| p.div_ceil(1000))
                .ok_or_else(|| Error::Invalid("video frame count overflows u64".into()))?;
            u64::try_from(exact)
                .map_err(|_| Error::Invalid("video frame count overflows u64".into()))?
        } else if is_exact_milli {
            let fps_milli = scaled_milli.round() as u128;
            let exact = u128::from(duration_ms)
                .checked_mul(fps_milli)
                .map(|p| p.div_ceil(1_000_000))
                .ok_or_else(|| Error::Invalid("video frame count overflows u64".into()))?;
            u64::try_from(exact)
                .map_err(|_| Error::Invalid("video frame count overflows u64".into()))?
        } else {
            let raw = (duration_ms as f64) * fps / 1000.0;
            if !raw.is_finite() || raw < 0.0 {
                return Err(Error::Invalid("video frame count overflows u64".into()));
            }
            let nearest = raw.round();
            let c = if raw >= nearest && (raw - nearest) <= 1e-12 * nearest.max(1.0) {
                nearest
            } else {
                raw.ceil()
            }
            .max(1.0);
            // Note: `u64::MAX as f64` rounds up to `2^64`, so `>=` rejects exact `2^64`.
            if c >= u64::MAX as f64 {
                return Err(Error::Invalid("video frame count overflows u64".into()));
            }
            c as u64
        };
        let (per_frame, method) = match (width, height) {
            (Some(w), Some(h)) if self.model.vision.is_some() => {
                let img = self.image(w, h, detail)?;
                (img.tokens, format!("video:{}@{fps}fps", img.method))
            }
            (None, None) if self.model.vision == Some(Vision::GeminiTiled) => {
                let tok = if detail == Detail::Low { 66 } else { 258 };
                (tok, format!("video:gemini_{tok}tok@{fps}fps"))
            }
            _ => {
                return Err(Error::Unsupported(format!(
                    "video sizing for {} (provide frame dimensions on a vision-capable model)",
                    self.model.id
                )));
            }
        };
        let tokens = frames
            .checked_mul(per_frame)
            .ok_or_else(|| Error::Invalid("video token count overflows u64".into()))?;
        Ok(Count {
            tokens,
            quality: Quality::Estimate,
            method,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn claude_patch_boundaries() {
        for (w, h, cost) in [
            (1, 1, 1),
            (28, 28, 1),
            (29, 28, 2),
            (u32::MAX as u64, 1, 56),
        ] {
            assert_eq!(claude(w, h, false), cost);
            assert_eq!(claude(h, w, false), cost);
        }
    }
}
