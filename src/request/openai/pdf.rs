//! Page allowances specific to direct OpenAI Responses input files.
//! These are preflight estimates. The separate media counter has no API
//! context, and Chat Completions processes the same files differently.
use super::{CountBreakdown, Counter, Detail, Error};

pub(super) fn measured(model: &str) -> bool {
    matches!(model, "gpt-4o" | "gpt-4.1") || patch_model(model)
}

pub(super) fn patch_model(model: &str) -> bool {
    matches!(
        model,
        "gpt-5-mini"
            | "gpt-5-nano"
            | "gpt-5.2"
            | "gpt-5.4"
            | "gpt-5.4-nano"
            | "gpt-5.4-mini"
            | "gpt-5.5"
            | "gpt-5.6-luna"
            | "gpt-6.1-terra"
            | "gpt-6.3-astra"
    )
}

#[cfg(feature = "pdf")]
pub(super) fn count(
    counter: &Counter,
    bytes: &[u8],
    detail: Detail,
    breakdown: &mut CountBreakdown,
    warnings: &mut Vec<String>,
) -> Result<(), Error> {
    use crate::media::pdf::Drawing;
    let model = counter.model.id.as_str();
    let high = match detail {
        Detail::Auto => matches!(model, "gpt-5.6-luna" | "gpt-6.1-terra" | "gpt-6.3-astra"),
        Detail::High => true,
        Detail::Low => false,
        _ => {
            return Err(Error::Unsupported(
                "Responses PDF detail must be auto, low or high".into(),
            ));
        }
    };
    let mut allowance = 0;
    let patch_grid = patch_model(model);
    let mut render = false;
    let mut has_text = false;
    let mut fallback = 0;
    let mut pdf = counter.inspect_pdf(bytes, Detail::Auto, true, |text, drawing| {
        // Extraction includes text from uncertain pages too. It can
        // suppress the file-level empty-text charge on other pages.
        let page_has_text = !text.trim().is_empty();
        has_text |= page_has_text;
        match drawing {
            Drawing::None => {}
            Drawing::MixedPaths(_) | Drawing::Decoration if !high => {}
            Drawing::Decoration if patch_grid => {}
            Drawing::PartialImage(w, h) | Drawing::MixedPaths(Some((w, h)))
                if patch_grid && w.max(h) <= 1_800_000 =>
            {
                render = true;
                allowance += scan(w, h, high, model);
            }
            Drawing::FullImage(w, h) if w.max(h) <= 1_800_000 => {
                render = true;
                allowance += scan(w, h, high, model);
            }
            _ => {
                // An unrelated diagram cannot invalidate the estimates
                // for every other page in the document.
                fallback += 1;
                allowance += crate::media::pdf::OPENAI_FALLBACK;
                return;
            }
        }
        if page_has_text {
            allowance += 13;
            normalize_gaps(text);
        }
    })?;
    if fallback == pdf.pages {
        return crate::request::record_pdf(counter, pdf, breakdown, warnings);
    }
    allowance += if high { 9 } else { 4 };
    // The empty-text allowance is per file. Text on a separate page
    // has the same effect as a selectable layer on top of a scan.
    if !has_text {
        allowance += if render { 17 } else { 16 };
    }
    pdf.tokens = pdf.tokens - pdf.visual_allowance + allowance;
    pdf.visual_allowance = allowance;
    let note = if fallback == 0 {
        "Responses PDF estimate uses local text and page layout. Hosted rendering, OCR and final usage may differ."
    } else {
        "Responses PDF estimate uses local text and a fixed visual allowance of 1,105 tokens on pages with uncertain layouts. Hosted rendering, OCR and final usage may differ."
    };
    if !warnings.iter().any(|w| w == note) {
        warnings.push(note.into());
    }
    crate::request::add_pdf(pdf, breakdown, warnings)
}

// In the Responses preflights short horizontal gaps behaved like a
// single space. Preserve wider indentation, tabs and line boundaries.
// Restrict this to measured layouts. Standalone PDFs retain the raw text.
#[cfg(feature = "pdf")]
fn normalize_gaps(text: &mut String) {
    let Some(start) = text.find("  ") else {
        return;
    };
    let mut out = String::with_capacity(text.len());
    let mut rest = text.as_str();
    let mut at = start;
    loop {
        let (prefix, gap) = rest.split_at(at);
        out.push_str(prefix);
        rest = gap.trim_start_matches(' ');
        let spaces = gap.len() - rest.len();
        out.push_str(if spaces < 4 { " " } else { &gap[..spaces] });
        let Some(next) = rest.find("  ") else {
            break;
        };
        at = next;
    }
    out.push_str(rest);
    *text = out;
}

// Sides are in thousandths of a PDF point. The measured high-detail
// rasterization is consistent with 160 dpi. Keep exact grid boundaries.
#[cfg(feature = "pdf")]
fn scan(w: u64, h: u64, high: bool, model: &str) -> u64 {
    if matches!(model, "gpt-4o" | "gpt-4.1") {
        let pixels = |side: u64| {
            if high {
                (side * 5).div_ceil(2250)
            } else {
                side.div_ceil(1000)
            }
        };
        let tiles = crate::media::openai_tiles(pixels(w), pixels(h));
        return 11 + 85 + 170 * if high { tiles } else { tiles.min(4) };
    }
    let (num, den) = if model == "gpt-5-nano" {
        (3, 2)
    } else {
        (6, 5)
    };
    if high {
        // 32-pixel patches. The short dimension has a minimum of one
        // 16-patch band, then two above 1024 pt and three above 1536 pt.
        let minimum = 16 * ((w.max(h) - 1) / 512_000).max(1);
        let cells = |side: u64| (side * 5).div_ceil(72_000).max(minimum);
        12 + (num * cells(w) * cells(h)) / den
    } else {
        let tiles = (w.div_ceil(512_000) * h.div_ceil(512_000)).min(3);
        11 + (num * 256 * tiles).div_ceil(den)
    }
}

#[cfg(not(feature = "pdf"))]
pub(super) fn count(
    _: &Counter,
    _: &[u8],
    _: Detail,
    _: &mut CountBreakdown,
    _: &mut Vec<String>,
) -> Result<(), Error> {
    Err(Error::Unsupported(
        "PDF inspection requires the `pdf` feature".into(),
    ))
}
