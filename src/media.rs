use crate::{Count, CountUnit, Counter, Error, Quality, VideoRule, Vision};
use serde::{Deserialize, Serialize};
#[cfg(all(feature = "fs", feature = "image"))]
use std::path::Path;
use std::time::Duration;

#[cfg(feature = "pdf")]
pub(crate) mod pdf;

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
    /// Gemini 3 and 4 medium resolution.
    Medium,
    /// High-resolution tiled or high-budget patch mode.
    High,
    /// Highest image tier (original resolution or Gemini per-part ultra high).
    Original,
}

fn patches(w: u64, h: u64, side: u64) -> u64 {
    w.div_ceil(side) * h.div_ceil(side)
}

fn cohere_command_a(w: u64, h: u64, detail: Detail) -> Result<u64, Error> {
    if detail == Detail::Original {
        return Err(Error::Unsupported(
            "Command A Vision supports low, high or auto detail".into(),
        ));
    }
    let (long, short) = (w.max(h), w.min(h));
    if detail == Detail::Low || (detail == Detail::Auto && long <= 768) {
        return Ok(256);
    }
    // High detail fits a 4 × 3 tile box, then adds a preview. Round up
    // in tile units to avoid rounding twice at a resized pixel boundary.
    let tiles = if long <= 2048 && short <= 1536 {
        patches(w, h, 512)
    } else if 3 * long >= 4 * short {
        4 * (4 * short).div_ceil(long)
    } else {
        3 * (3 * long).div_ceil(short)
    };
    Ok(256 * (tiles + 1))
}

fn claude(w: u64, h: u64, high: bool) -> u64 {
    let (long, short) = (w.max(h), w.min(h));
    // Match Anthropic's ratio-first arithmetic. Reordering the division can
    // round a half-pixel onto a different 28px patch row.
    let aspect_ratio = long as f64 / short as f64;
    let short_at = |n: u64| ((n as f64 / aspect_ratio).round_ties_even() as u64).max(1);
    claude_grid(long, high, short_at)
}

fn claude_grid(long: u64, high: bool, short_at: impl Fn(u64) -> u64) -> u64 {
    let (edge, budget) = if high { (2576, 4784) } else { (1568, 1568) };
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

pub(crate) fn openai_tiles(w: u64, h: u64) -> u64 {
    // Floor the scaled pixels exactly. Rounding a ratio first can
    // lose a full tile row at a 512k + 1 pixel boundary.
    let (long, short) = (w.max(h), w.min(h));
    if long <= 2048 && short <= 768 {
        patches(long, short, 512)
    } else if 768 * long >= 2048 * short {
        patches(2048, (2048 * short / long).max(1), 512)
    } else {
        patches(768 * long / short, 768, 512)
    }
}

fn tiled(w: u64, h: u64, detail: Detail, base: u64, tile: u64) -> Result<u64, Error> {
    match detail {
        Detail::Low => Ok(base),
        Detail::Original => Err(Error::Unsupported(
            "original detail on a tiled model".into(),
        )),
        _ => {
            let tiles = openai_tiles(w, h);
            Ok(base + tile * tiles)
        }
    }
}

// The current guide still lists these multipliers, but no longer specifies
// resizing. Accept only dimensions within the published historical limits.
// See docs/multimodal.md for the guide and archived sizing table.
fn legacy_openai_patches(w: u64, h: u64, detail: Detail, hundredths: u64) -> Result<u64, Error> {
    let edge = match detail {
        Detail::Low => 512,
        Detail::High | Detail::Auto => 2048,
        Detail::Original | Detail::Medium => {
            return Err(Error::Unsupported(
                "unsupported image detail on this model".into(),
            ));
        }
    };
    let count = patches(w, h, 32);
    if w.max(h) > edge || count > 1536 {
        return Err(Error::Unsupported(
            "resizing on this legacy model is undocumented".into(),
        ));
    }
    Ok((count * hundredths).div_ceil(100))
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
    // The edge fit rounds a half pixel up. Inputs are u32 and the
    // largest edge is 65,535, so the numerator fits comfortably in u64.
    let long = w.max(h);
    let (w, h) = if long > edge {
        let fit = |n: u64| ((n * edge + long / 2) / long).max(1);
        (fit(w), fit(h))
    } else {
        (w, h)
    };
    let mut count = patches(w, h, 32);
    if budget > 0 && count > budget {
        // At the target area the width in patches is sqrt(budget * w/h).
        // Snap both axes down to whole patches, then use the tighter scale
        // on both. Integer square roots preserve exact 50×50 and 100×100 grids.
        let cols = (budget * w / h).isqrt();
        let rows = (budget * h / w).isqrt();
        let resized = |n: u64| (n * 32 * cols / w).min(n * 32 * rows / h).max(1);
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

/// Qwen2-VL / Qwen3-VL / Qwen3.5 `smart_resize` visual token calculation (+ 2 vision markers).
/// Matches Hugging Face `transformers` `Qwen2VLImageProcessor.smart_resize`:
/// rejects aspect ratios > 200:1, rounds to `factor` with ties-to-even (matching Python `round`),
/// and rescales when outside `[min_pixels, max_pixels]`.
fn qwen_smart_resize(
    w: u64,
    h: u64,
    factor: u64,
    min_pixels: u64,
    max_pixels: u64,
) -> Result<u64, Error> {
    let hi = w.max(h);
    let lo = w.min(h);
    if hi > lo.saturating_mul(200) {
        return Err(Error::Invalid(format!(
            "vision processor requires image aspect ratio <= 200:1, got {w}x{h}"
        )));
    }
    let f = factor as f64;
    let min_px = min_pixels as f64;
    let max_px = max_pixels as f64;
    let mut h_bar = ((h as f64 / f).round_ties_even() as u64).saturating_mul(factor);
    let mut w_bar = ((w as f64 / f).round_ties_even() as u64).saturating_mul(factor);
    let area = (h_bar as f64) * (w_bar as f64);
    let raw_area = h.saturating_mul(w);
    if area > max_px {
        // Match Python true division of integers. For metadata above 2^53
        // pixels, rounding the product to f64 first can drop an entire row.
        let ratio = if raw_area <= 1 << f64::MANTISSA_DIGITS {
            raw_area as f64 / max_px
        } else {
            (raw_area / max_pixels) as f64 + (raw_area % max_pixels) as f64 / max_px
        };
        let beta = ratio.sqrt();
        h_bar = ((h as f64 / beta / f).floor() as u64).max(1) * factor;
        w_bar = ((w as f64 / beta / f).floor() as u64).max(1) * factor;
        if (h_bar as f64) * (w_bar as f64) > max_px {
            let max_patches = max_pixels / (factor * factor);
            if h_bar <= w_bar {
                w_bar = (max_patches / (h_bar / factor)).max(1) * factor;
            } else {
                h_bar = (max_patches / (w_bar / factor)).max(1) * factor;
            }
        }
    } else if area < min_px {
        let beta = (min_px / raw_area as f64).sqrt();
        h_bar = ((h as f64 * beta / f).ceil() as u64).max(1) * factor;
        w_bar = ((w as f64 * beta / f).ceil() as u64).max(1) * factor;
    }
    Ok((h_bar / factor)
        .saturating_mul(w_bar / factor)
        .saturating_add(2))
}

// Both Gemma 4 processors resize to the selected target area, including
// upscaling small images. Pool 3×3 groups of 16px patches, then wrap the grid.
fn gemma4_image(w: u64, h: u64, detail: Detail) -> u64 {
    let budget = match detail {
        Detail::Low => 70,
        Detail::Auto => 280,
        Detail::High | Detail::Medium => 560,
        Detail::Original => 1120,
    };
    let scale = ((budget * 48 * 48) as f64 / (w * h) as f64).sqrt();
    let cells = |side: u64| (side as f64 * scale / 48.) as u64;
    let (cols, rows) = (cells(w), cells(h));
    // A sub-cell short side forces one row/column and caps the longer
    // side at the budget. This only occurs for aspect ratios >= budget.
    let grid = if cols == 0 || rows == 0 {
        budget
    } else {
        cols * rows
    };
    grid + 2
}

// The published media-resolution values are budgets. Public recordings
// fit a whole-cell grid with no extra boundary tokens. See the Gemini study.
// Dimensions are positive u32 pixel sizes or thousandths of a PDF point.
fn gemini_grid(w: u64, h: u64, budget: u64) -> u64 {
    let cols = (budget * w / h).isqrt();
    let rows = (budget * h / w).isqrt();
    if cols == 0 || rows == 0 {
        budget
    } else {
        cols * rows
    }
}

// Phi-3 and 3.5 resize in landscape orientation, then restore the original
// orientation before inserting row separators. A tile covers 12×12 positions.
fn phi3_image(w: u64, h: u64, budget: u64) -> Result<u64, Error> {
    let ratio = w.max(h) as f64 / w.min(h) as f64;
    let mut long = 1;
    for tiles in 2..=budget {
        if tiles * (tiles as f64 / ratio).ceil() as u64 > budget {
            break;
        }
        long = tiles;
    }
    // The processor truncates to pixels *before* padding to a whole tile.
    let short_px = ((long * 336) as f64 / ratio) as u64;
    if short_px == 0 {
        return Err(Error::Invalid(
            "Phi-3 resize would produce an empty image".into(),
        ));
    }
    let short = short_px.div_ceil(336);
    let rows = if w < h { long } else { short };
    Ok((long * short + 1) * 144 + (rows + 1) * 12 + 1)
}

// Processors test tile layouts in increasing order of area. Keeping the
// order matters when a larger grid has the same aspect ratio.
fn tile_grids(limit: u64) -> impl Iterator<Item = (u64, u64)> {
    (1..=limit).flat_map(|n| {
        (1..=n)
            .filter(move |&x| n.is_multiple_of(x))
            .map(move |x| (x, n / x))
    })
}

fn nearest_grid(w: u64, h: u64, side: u64, limit: u64) -> (u64, u64) {
    let ratio = w as f64 / h as f64;
    let mut best = f64::INFINITY;
    let mut grid = (1, 1);
    for (x, y) in tile_grids(limit) {
        let distance = (ratio - x as f64 / y as f64).abs();
        if distance < best || (distance == best && w * h > x * y * side * side / 2) {
            grid = (x, y);
            best = distance;
        }
    }
    grid
}

// A 512px tile produces 256 visual positions. Both checkpoints insert
// one global thumbnail only on multi-tile layouts and one pair of markers.
fn nemotron_tiles(w: u64, h: u64, rule: Vision) -> u64 {
    let tiles = if rule == Vision::NemotronNanoVlV2 {
        let (x, y) = nearest_grid(w, h, 512, 12);
        x * y
    } else {
        let ratio = w as f64 / h as f64;
        let mut best = 0.0;
        let mut tiles = 1;
        for (x, y) in tile_grids(12) {
            let target = x as f64 / y as f64;
            let scale = ((x * y * 512 * 512) as f64 / (w * h) as f64).min(0.6);
            let score = scale * (target / ratio).min(ratio / target);
            if score > best {
                best = score;
                tiles = x * y;
            }
        }
        tiles
    };
    (tiles + u64::from(tiles > 1)) * 256 + 2
}

// Phi-4 first tries a whole-crop canvas. Oversized inputs use the closest
// aspect ratio, including the processor's half-area tie rule.
fn phi4_image(w: u64, h: u64) -> Result<u64, Error> {
    const SIDE: u64 = 448;
    const LIMIT: u64 = 36;
    let (mut cols, mut rows) = (w.div_ceil(SIDE), h.div_ceil(SIDE));
    if cols * rows > LIMIT {
        (cols, rows) = nearest_grid(w, h, SIDE, LIMIT);
    }
    let (width, height) = (cols * SIDE, rows * SIDE);
    let sx = width as f64 / w as f64;
    let sy = height as f64 / h as f64;
    let (width, height) = if sx < sy {
        (width, (h as f64 * sx) as u64)
    } else {
        ((w as f64 * sy) as u64, height)
    };
    if width.min(height) < 10 {
        return Err(Error::Invalid(
            "Phi-4 needs at least 10 pixels on each resized side".into(),
        ));
    }
    // Right/bottom padding masks complete 14px patches. Sampling every
    // second patch leaves one position per started 28px cell. Both the global
    // 16×16 view and the local view end each row with a token.
    Ok(16 * 17 + 1 + height.div_ceil(28) * (width.div_ceil(28) + 1))
}

// Llama4ImageProcessor defaults to the smallest canvas that fits. Oversized
// images instead use the least downscaling, then the smallest area on ties.
fn llama4_image(w: u64, h: u64) -> u64 {
    let mut tiles = patches(w, h, 336);
    if tiles > 16 {
        // Match the processor's float32 canvas scores. Only 50 candidates
        // exist, independent of the source dimensions.
        let mut best = 0.0;
        for rows in 1..=16 {
            let sy = (rows * 336) as f32 / h as f32;
            for cols in 1..=16 / rows {
                let scale = sy.min((cols * 336) as f32 / w as f32);
                if scale > best || (scale == best && cols * rows < tiles) {
                    best = scale;
                    tiles = cols * rows;
                }
            }
        }
    }
    // One overview, image start/global/end markers and, only on multi-tile
    // inputs, one separator per local tile (horizontal or end-of-row).
    let local = if tiles > 1 { tiles } else { 0 };
    144 + 3 + local * (144 + 1)
}

// Both document parsers shrink before padding. The pinned processors reuse
// the original binary64 aspect ratio when they cap the second dimension.
fn nemotron_page(w: u64, h: u64, rule: Vision) -> Result<u64, Error> {
    let ratio = w as f64 / h as f64;
    let (mut w, mut h) = (w, h);
    if h > 2048 {
        h = 2048;
        w = (h as f64 * ratio) as u64;
    }
    if w > 1664 {
        w = 1664;
        h = (w as f64 / ratio) as u64;
    }
    if w == 0 || h == 0 {
        return Err(Error::Invalid(
            "Nemotron Parse would resize a page dimension to zero".into(),
        ));
    }
    // A horizontal group of four 16px patches yields a single position.
    // The old encoder always pads out to the full canvas. The newer model
    // pads to the group boundary. Both include one summary position.
    if rule == Vision::NemotronParse2 {
        (w, h) = (1664, 2048);
    }
    Ok(w.div_ceil(64) * h.div_ceil(16) + 1)
}

// Nano Omni's image processor snaps height first, then width. Moving the
// rounding before scale selection changes odd 16px multiples.
fn nemotron_image(w: u64, h: u64) -> Result<u64, Error> {
    const MAX: u64 = 13_312;
    let patches = |n| (n as f64 / 16. + 0.5).round_ties_even() as u64;
    let (w, h) = (patches(w), patches(h));
    let scale = (MAX as f64 / (w * h) as f64).sqrt().min(1.);
    let mut w = (w as f64 * scale) as u64;
    let mut h = (h as f64 * scale) as u64;
    if h == 0 || w == 0 {
        return Err(Error::Invalid(
            "image aspect ratio collapses the Nano Omni grid".into(),
        ));
    }
    if w * h < 1024 {
        let scale = (1024. / (w * h) as f64).sqrt();
        w = (w as f64 * scale).ceil() as u64;
        h = (h as f64 * scale).ceil() as u64;
    }
    let even = |n: u64, other: u64| {
        if n.is_multiple_of(2) {
            n
        } else if (n + 1) * other <= MAX {
            n + 1
        } else {
            (n - 1).max(2)
        }
    };
    let h = even(h, w);
    let w = even(w, h);
    if w * h > MAX {
        return Err(Error::Invalid(
            "Nano Omni image grid exceeds patch budget".into(),
        ));
    }
    Ok(w * h / 4 + 2)
}

fn nemotron_frame(w: u64, h: u64) -> Result<u64, Error> {
    let aspect = w as f64 / h as f64;
    let h = (1024. / aspect).sqrt().round_ties_even().max(1.) as u64;
    let w = (1024. * aspect).sqrt().round_ties_even().max(1.) as u64;
    let up = w.div_ceil(2) * h.div_ceil(2);
    let grid = if up <= 256 {
        up
    } else {
        (w / 2).max(1) * (h / 2).max(1)
    };
    if grid > 256 {
        return Err(Error::Invalid(
            "Nano Omni frame exceeds patch budget".into(),
        ));
    }
    Ok(grid + 2)
}

// Processors disagree on whether a final partial frame is included.
// Use exact integer arithmetic for common decimal FPS, including 29.97.
fn sampled_frames(duration: Duration, fps: f64, whole_only: bool) -> Result<u64, Error> {
    let overflow = || Error::Invalid("video frame count overflows u64".into());
    if duration.is_zero() {
        return Ok(0);
    }
    let scaled = fps * 1000.;
    let rate = if fps.fract() == 0. && fps <= u64::MAX as f64 {
        Some((fps as u128, 1_000_000_000))
    } else if (1.0..=1e15).contains(&scaled) && (scaled - scaled.round()).abs() <= 1e-12 * scaled {
        Some((scaled.round() as u128, 1_000_000_000_000))
    } else {
        None
    };
    if let Some((numerator, divisor)) = rate {
        let value = duration
            .as_nanos()
            .checked_mul(numerator)
            .ok_or_else(overflow)?;
        let rounded = if whole_only {
            value / divisor
        } else {
            value.div_ceil(divisor)
        };
        return u64::try_from(rounded).map_err(|_| overflow());
    }
    let raw = duration.as_secs_f64() * fps;
    let nearest = raw.round();
    let frames = if (raw - nearest).abs() <= 1e-12 * nearest.max(1.) {
        nearest
    } else if whole_only {
        raw.floor()
    } else {
        raw.ceil()
    };
    // u64::MAX as f64 rounds up to 2^64.
    if !frames.is_finite() || frames >= u64::MAX as f64 {
        return Err(overflow());
    }
    Ok((frames as u64).max(u64::from(!whole_only)))
}

// Paired visual patches have one spatial grid per two sampled frames.
// Duration and sample rate alone cannot recover source frame availability,
// presentation timestamps, or provider-specific prompt wrapping.
fn paired_video_tokens(rule: VideoRule, w: u64, h: u64, frames: u64) -> Result<u64, Error> {
    let (stride, max_frames, min_cells) = match rule {
        VideoRule::QwenHosted => (32, 8000, 4),
        VideoRule::QwenVlEmbedding => (32, 64, 128),
        VideoRule::MiniMaxM3 => (28, 768, 4),
        _ => unreachable!(),
    };
    let sampled = frames.clamp(4, max_frames);
    // Qwen3-VL embedding passes file inputs to qwen-vl-utils, whose
    // smart_nframes rounds down to whole pairs before resizing the frames.
    let pairs = if rule == VideoRule::QwenVlEmbedding {
        sampled / 2
    } else {
        sampled.div_ceil(2)
    };
    let cell = stride * stride;
    let cap = if rule == VideoRule::QwenHosted {
        (65_536 * cell / pairs).min(768 * cell)
    } else {
        768 * cell
    };
    // A sub-cell side can round to zero. Restoring the minimum area can
    // then exceed the pair's share of a long clip's pixel budget.
    let grid = (qwen_smart_resize(w, h, stride, min_cells * cell, cap)? - 2).min(cap / cell);
    // DashScope wraps the clip once. The checkpoint processors wrap each pair.
    let markers = if rule == VideoRule::QwenHosted {
        2
    } else {
        2 * pairs
    };
    Ok(pairs * grid + markers)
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
    /// True if a text+vision rule found a page without extractable text or
    /// could not map an entire font. Readable portions still contribute tokens.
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
        if detail == Detail::Medium
            && !matches!(rule, GeminiResolution | GeminiImage | GeminiProImage)
        {
            return Err(Error::Unsupported(
                "medium detail requires Gemini 3 or 4".into(),
            ));
        }
        let tokens = match rule {
            CohereCommandA => cohere_command_a(w, h, detail)?,
            Glm4v | Glm5Flash | NemotronOmni => {
                if detail != Detail::Auto {
                    return Err(Error::Unsupported("automatic image detail required".into()));
                }
                if rule == NemotronOmni {
                    nemotron_image(w, h)?
                } else if rule == Glm4v {
                    // GLM upscales both sides before evaluating the aspect ratio
                    // and area. Match the processor's truncation to whole pixels.
                    let (w, h) = if w.min(h) < 28 {
                        let scale = 28. / w.min(h) as f64;
                        ((w as f64 * scale) as u64, (h as f64 * scale) as u64)
                    } else {
                        (w, h)
                    };
                    // A still occupies two temporal positions before merging.
                    qwen_smart_resize(w, h, 28, 12_544 / 2, 9_633_792 / 2)?
                } else {
                    qwen_smart_resize(w, h, 28, 16 * 784, 8000 * 784)?
                }
            }
            Nova2Flat => {
                if detail != Detail::Auto {
                    return Err(Error::Unsupported(
                        "Nova 2 Lite uses automatic resolution".into(),
                    ));
                }
                // AWS reports a fixed billed input count even though internal
                // processing varies with the image size and aspect ratio.
                230
            }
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
            NemotronRetrieval => {
                if detail != Detail::Auto {
                    return Err(Error::Unsupported(
                        "Nemotron retrieval uses automatic image resolution".into(),
                    ));
                }
                // Transformers 5.23 Pixtral floors the downscaled sides before
                // padding to merged 28px patches. Each row ends in BREAK or END.
                let ratio = (w.max(h) as f64 / 1120.).max(1.);
                let grid = |side: u64| ((side as f64 / ratio) as u64).div_ceil(28);
                let (cols, rows) = (grid(w), grid(h));
                if cols == 0 || rows == 0 {
                    return Err(Error::Invalid(
                        "Nemotron retrieval would resize an image side to zero".into(),
                    ));
                }
                (cols + 1) * rows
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
            GeminiProImage => 560,
            GeminiResolution | GeminiImage => {
                let budget = match detail {
                    Detail::Low => 280,
                    Detail::Medium => 560,
                    Detail::Auto | Detail::High => 1120,
                    Detail::Original => 2240,
                };
                if rule == GeminiImage {
                    budget
                } else {
                    gemini_grid(w, h, budget)
                }
            }
            GeminiTiled => {
                if detail == Detail::Low || (w <= 384 && h <= 384) {
                    258
                } else {
                    patches(w, h, 768) * 258
                }
            }
            QwenHosted32 | Qwen4Max => {
                let high = match detail {
                    Detail::High => true,
                    Detail::Auto => rule == Qwen4Max,
                    Detail::Low if rule == Qwen4Max => false,
                    _ => return Err(Error::Unsupported("unsupported Qwen detail".into())),
                };
                let minimum = if rule == Qwen4Max { 65_536 } else { 4096 };
                qwen_smart_resize(w, h, 32, minimum, if high { 16_777_216 } else { 2_621_440 })?
            }
            OpenEmbed | JinaV4 | QwenVlEmbedding | MiniMaxM3 | VoyageMultimodal
            | MistralEmbedding | MimoV26 | CohereEmbed | KananaOmni | Fara15 | Florence2
            | Phi3Vision | Phi35Vision | Phi4Multimodal | NemotronNanoVl | NemotronNanoVlV2
            | NemotronParse2 | NemotronParse35 => {
                if detail != Detail::Auto {
                    return Err(Error::Unsupported(
                        "image processor requires automatic resolution".into(),
                    ));
                }
                match rule {
                    // AWS publishes approximate Embed 4 usage as 4 * pixels / 784.
                    CohereEmbed => (w * h).clamp(3136, 2_458_624).div_ceil(196),
                    MistralEmbedding => {
                        let scale = 448. / w.max(h) as f64;
                        let grid = |n: u64| {
                            ((n as f64 * scale).round_ties_even() as u64)
                                .max(1)
                                .div_ceil(28)
                        };
                        grid(w) * grid(h)
                    }
                    Fara15 => qwen_smart_resize(w, h, 32, 3136, 12_845_056)?,
                    // A pooled position plus a 24×24 grid on the 768px canvas.
                    Florence2 => 577,
                    Phi3Vision => phi3_image(w, h, 16)?,
                    Phi35Vision => phi3_image(w, h, 4)?,
                    Phi4Multimodal => phi4_image(w, h)?,
                    NemotronNanoVl | NemotronNanoVlV2 => nemotron_tiles(w, h, rule),
                    NemotronParse2 | NemotronParse35 => nemotron_page(w, h, rule)?,
                    KananaOmni => qwen_smart_resize(w, h, 32, 102_400, 1_638_400)?,
                    MimoV26 => qwen_smart_resize(w, h, 32, 8192, 8_388_608)?,
                    OpenEmbed => qwen_smart_resize(w, h, 32, 65_536, 8_388_608)?,
                    JinaV4 => qwen_smart_resize(w, h, 28, 3136, 602_112)?,
                    QwenVlEmbedding => qwen_smart_resize(w, h, 32, 4096, 1_310_720)?,
                    MiniMaxM3 => qwen_smart_resize(w, h, 28, 3136, 451_584)?,
                    _ => {
                        if w * h > 16_000_000 {
                            return Err(Error::Invalid(
                                "Voyage images are limited to 16 million pixels".into(),
                            ));
                        }
                        (w * h).clamp(50_000, 2_000_000) / 560
                    }
                }
            }
            QwenVl28 => qwen_smart_resize(w, h, 28, 56 * 56, 16_384 * 28 * 28)?,
            QwenVl32 => qwen_smart_resize(w, h, 32, 65_536, 16_777_216)?,
            Llama4Vision => llama4_image(w, h),
            Gemma4 => gemma4_image(w, h, detail),
            PatchO4Mini => legacy_openai_patches(w, h, detail, 172)?,
            Patch5Mini => legacy_openai_patches(w, h, detail, 120)?,
            Patch5Nano => legacy_openai_patches(w, h, detail, 150)?,
            Tile85 => tiled(w, h, detail, 85, 170)?,
            Tile70 => tiled(w, h, detail, 70, 140)?,
            Tile75 => tiled(w, h, detail, 75, 150)?,
            Tile2833 => tiled(w, h, detail, 2833, 5667)?,
            Patch41mini | Patch52 | Patch54 | Patch55 | Patch56 | Patch6 => {
                openai_patches(w, h, rule, detail)?
            }
        };
        // An implementation shared by sibling models is only a formula on
        // the documented routes. Hosted defaults can differ from checkpoints.
        let quality = match rule {
            GeminiResolution | GeminiImage | GeminiProImage => Quality::Estimate,
            NemotronOmni if self.model.backend == crate::Backend::Artifact => Quality::Formula,
            Glm4v | Glm5Flash | NemotronOmni | KananaOmni | CohereEmbed | CohereCommandA
            | QwenHosted32 | Qwen4Max | MiniMaxM3 | MimoV26 | PatchO4Mini | Patch5Mini
            | Patch5Nano => Quality::Estimate,
            Llama4Vision if self.model.backend != crate::Backend::Artifact => Quality::Estimate,
            Patch6 | Patch56 | Patch52 | Patch54 | Patch55 | Tile70 | Tile75 => {
                match self.model.id.as_str() {
                    "gpt-6-astra" | "gpt-5.6-sol" | "gpt-5.6-terra" | "gpt-5.6-luna"
                    | "gpt-5.5" | "gpt-5.4" | "gpt-5.4-mini" | "gpt-5.4-nano" | "gpt-5.2"
                    | "gpt-5.1" | "gpt-5" | "o1" | "o3" => Quality::Formula,
                    _ => Quality::Estimate,
                }
            }
            _ => Quality::Formula,
        };
        Ok(Count {
            tokens,
            quality,
            unit: rule.unit(),
            method: format!("{rule:?}/{detail:?}"),
        })
    }
    /// Inspect the file header without decoding pixels.
    #[cfg(all(feature = "image", feature = "fs"))]
    pub fn image_file(&self, path: impl AsRef<Path>, detail: Detail) -> Result<Count, Error> {
        let file = crate::file_input::input(path.as_ref())?;
        let size = imagesize::reader_size(std::io::BufReader::new(file)).map_err(|e| match e {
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
    /// Estimate visual tokens from duration and frame metadata. The default
    /// sampling rate is 2 FPS for hosted Qwen and 1 FPS otherwise. For Voyage,
    /// supply the submitted frame rate and dimensions after client preprocessing.
    /// Gemini Embedding 2 counts up to 120 frames without soundtrack extraction.
    /// For Nemotron supply the sampled rate. Only visual positions and their
    /// delimiters are included. Add any textual frame labels separately.
    /// For GPT-6.3 Astra, supply a single read's duration, requested FPS and
    /// resized dimensions. Count audio separately. Repeat for each additional read.
    /// For Amazon Nova, omit FPS and detail. The provider controls sampling.
    /// Nova Lite and Pro v1 cap at 960 frames. Nova 2 Lite returns an error
    /// beyond 16 minutes because AWS publishes conflicting long-video rules.
    pub fn video(
        &self,
        duration_ms: u64,
        fps: Option<f64>,
        width: Option<u32>,
        height: Option<u32>,
        detail: Detail,
    ) -> Result<Count, Error> {
        self.video_duration(
            Duration::from_millis(duration_ms),
            fps,
            width,
            height,
            detail,
        )
    }

    pub(crate) fn video_duration(
        &self,
        duration: Duration,
        fps: Option<f64>,
        width: Option<u32>,
        height: Option<u32>,
        detail: Detail,
    ) -> Result<Count, Error> {
        let fps = fps.unwrap_or(if self.model.video == Some(VideoRule::QwenHosted) {
            2.0
        } else {
            1.0
        });
        if !fps.is_finite() || fps <= 0.0 {
            return Err(Error::Invalid("video fps must be positive".into()));
        }
        if width.is_some() != height.is_some() {
            return Err(Error::Invalid(
                "video width and height must both be provided or both omitted".into(),
            ));
        }
        if width == Some(0) || height == Some(0) {
            return Err(Error::Invalid("video dimensions must be positive".into()));
        }
        if self.model.video == Some(VideoRule::GeminiResolution) {
            let budget = match detail {
                Detail::High => 280,
                Detail::Auto | Detail::Low | Detail::Medium => 70,
                Detail::Original => {
                    return Err(Error::Unsupported(
                        "Gemini ultra high resolution is image-only".into(),
                    ));
                }
            };
            let per_frame = match (width, height) {
                (Some(w), Some(h)) => gemini_grid(w.into(), h.into(), budget),
                _ => budget,
            };
            // Clips just over a second long in the recorded sample used
            // one frame. Do not infer a soundtrack from the duration.
            let frames = sampled_frames(duration, fps, true)?.max(u64::from(!duration.is_zero()));
            let tokens = per_frame
                .checked_mul(frames)
                .ok_or_else(|| Error::Invalid("video token count overflows u64".into()))?;
            return Ok(Count {
                tokens,
                quality: Quality::Estimate,
                unit: CountUnit::Tokens,
                method: format!("video:gemini_static_{per_frame}tok@{fps}fps"),
            });
        }
        if detail == Detail::Medium {
            return Err(Error::Unsupported(
                "medium detail requires Gemini 3 or 4".into(),
            ));
        }
        // These still-image routes have no sampled video operation.
        if self.model.vision == Some(Vision::CohereCommandA) {
            return Err(Error::Unsupported(
                "Command A Vision does not accept video".into(),
            ));
        }
        if self.model.vision == Some(Vision::KananaOmni) {
            return Err(Error::Unsupported(
                "Kanana-2-O does not accept video".into(),
            ));
        }
        // A sampled still-image sequence cannot stand in for these specialized inputs.
        if matches!(
            self.model.task.as_str(),
            "embedding" | "reranking" | "image_to_text"
        ) && self.model.video.is_none()
        {
            return Err(Error::Unsupported(format!(
                "video {} for {}",
                self.model.task, self.model.id
            )));
        }
        // AWS resizes video to 672x672 and sets its own sampling rate.
        // The video frame budget is independent of standalone image pricing.
        if let Some(rule @ (VideoRule::NovaLitePro | VideoRule::Nova2Lite)) = self.model.video {
            if fps != 1.0 || detail != Detail::Auto {
                return Err(Error::Unsupported(
                    "Nova controls video sampling. Omit FPS and use auto detail".into(),
                ));
            }
            let seconds = duration.as_secs() + u64::from(duration.subsec_nanos() != 0);
            if rule == VideoRule::Nova2Lite && seconds > 960 {
                return Err(Error::Unsupported(
                    "AWS publishes conflicting Nova 2 Lite sampling rules beyond 16 minutes".into(),
                ));
            }
            return Ok(Count {
                tokens: seconds.min(960) * 288,
                quality: Quality::Estimate,
                unit: CountUnit::Tokens,
                method: format!("video:{rule:?}/288_per_frame"),
            });
        }
        let whole_frames = matches!(
            self.model.video,
            Some(
                VideoRule::VoyageMultimodal
                    | VideoRule::QwenHosted
                    | VideoRule::QwenVlEmbedding
                    | VideoRule::MiniMaxM3
            )
        );
        let frames = sampled_frames(duration, fps, whole_frames)?;
        if let Some(
            rule @ (VideoRule::GeminiEmbedding
            | VideoRule::NemotronOmni
            | VideoRule::NemotronNanoVlV2
            | VideoRule::QwenHosted
            | VideoRule::QwenVlEmbedding
            | VideoRule::MiniMaxM3
            | VideoRule::VoyageMultimodal),
        ) = self.model.video
        {
            if detail != Detail::Auto {
                return Err(Error::Unsupported(
                    "this video processor requires auto detail".into(),
                ));
            }
            let dimensions = || {
                width
                    .zip(height)
                    .map(|(w, h)| (u64::from(w), u64::from(h)))
                    .ok_or_else(|| Error::Invalid("sampled frame dimensions required".into()))
            };
            let tokens = match rule {
                VideoRule::GeminiEmbedding => {
                    if frames > 120 {
                        return Err(Error::Invalid(
                            "Gemini Embedding 2 accepts up to 120 sampled video frames".into(),
                        ));
                    }
                    frames * 66
                }
                VideoRule::NemotronOmni => {
                    let (w, h) = dimensions()?;
                    frames
                        .div_ceil(2)
                        .checked_mul(nemotron_frame(w, h)?)
                        .ok_or_else(|| Error::Invalid("video token count overflows u64".into()))?
                }
                VideoRule::NemotronNanoVlV2 => frames
                    .checked_mul(258)
                    .ok_or_else(|| Error::Invalid("video token count overflows u64".into()))?,
                VideoRule::VoyageMultimodal => {
                    let (w, h) = dimensions()?;
                    // Voyage SDK 0.6.1 discards the last unpaired frame before
                    // multiplying by the clamped pixel count and rounding once.
                    let sampled = frames - frames % 2;
                    if sampled == 0 {
                        return Err(Error::Invalid(
                            "Voyage video requires at least two whole frames".into(),
                        ));
                    }
                    let pixels = u128::from((w * h).clamp(50_000, 2_000_000)) * u128::from(sampled);
                    u64::try_from(pixels / 1120)
                        .map_err(|_| Error::Invalid("video token count overflows u64".into()))?
                }
                _ => {
                    let (w, h) = dimensions()?;
                    if duration.is_zero() {
                        0
                    } else {
                        paired_video_tokens(rule, w, h, frames)?
                    }
                }
            };
            return Ok(Count {
                tokens,
                quality: Quality::Estimate,
                unit: CountUnit::Tokens,
                method: format!("video:{rule:?}@{fps}fps"),
            });
        }
        let (per_frame, method) = match (width, height) {
            (Some(w), Some(h)) if self.model.vision.is_some() => {
                let img = self.image(w, h, detail)?;
                if img.unit != CountUnit::Tokens {
                    return Err(Error::Unsupported(
                        "video cannot combine independent image encoder positions".into(),
                    ));
                }
                let prefix = if self.model.video == Some(VideoRule::AstraRead) {
                    "video:astra_precompression"
                } else {
                    "video"
                };
                (img.tokens, format!("{prefix}:{}@{fps}fps", img.method))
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
            unit: CountUnit::Tokens,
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
            (3136, 953, 1008),
            (u32::MAX as u64, 1, 56),
        ] {
            assert_eq!(claude(w, h, false), cost);
            assert_eq!(claude(h, w, false), cost);
        }
        // https://platform.claude.com/docs/en/build-with-claude/vision-coordinates
        for (w, h, cost) in [(5152, 1009, 1748), (3864, 3809, 4761)] {
            assert_eq!(claude(w, h, true), cost);
            assert_eq!(claude(h, w, true), cost);
        }
    }
}
