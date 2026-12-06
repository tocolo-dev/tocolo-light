use crate::{Count, Counter, Error, Quality, Vision};
use serde::{Deserialize, Serialize};
#[cfg(any(feature = "image", feature = "pdf"))]
use std::path::Path;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "cli", derive(clap::ValueEnum))]
#[serde(rename_all = "lowercase")]
pub enum Detail {
    #[default]
    Auto,
    Low,
    High,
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

#[derive(Debug, Serialize)]
pub struct PdfCount {
    pub tokens: u64,
    pub quality: Quality,
    pub pages: usize,
    pub extracted_text: Option<Count>,
    pub visual_allowance: u64,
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
    #[cfg(feature = "image")]
    pub fn image_file(&self, path: impl AsRef<Path>, detail: Detail) -> Result<Count, Error> {
        let size = imagesize::size(path).map_err(|e| Error::Invalid(e.to_string()))?;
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
    #[cfg(feature = "pdf")]
    pub fn pdf_file(&self, path: impl AsRef<Path>) -> Result<PdfCount, Error> {
        self.pdf(&std::fs::read(path)?)
    }

    /// Native PDF contribution under default provider processing.
    #[cfg(feature = "pdf")]
    pub fn pdf(&self, bytes: &[u8]) -> Result<PdfCount, Error> {
        let rule = self
            .model
            .pdf
            .ok_or_else(|| Error::Unsupported(format!("native PDF for {}", self.model.id)))?;
        let pdf = lopdf::Document::load_mem(bytes).map_err(|e| Error::Invalid(e.to_string()))?;
        if pdf.is_encrypted() {
            return Err(Error::Invalid("encrypted PDF".into()));
        }
        let pages: Vec<_> = pdf.get_pages().into_keys().collect();
        if pages.is_empty() {
            return Err(Error::Invalid("empty PDF page tree".into()));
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
                pages: pages.len(),
                extracted_text: None,
                visual_allowance: visual,
                quality: Quality::Formula,
            });
        }
        let extracted = pdf
            .extract_text(&pages)
            .map_err(|e| Error::Invalid(e.to_string()))?;
        let text = self.text(&extracted)?;
        let visual = 1568 * pages.len() as u64;
        Ok(PdfCount {
            tokens: text.tokens + visual,
            quality: Quality::Estimate,
            pages: pages.len(),
            extracted_text: Some(text),
            visual_allowance: visual,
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
