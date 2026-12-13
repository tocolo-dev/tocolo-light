//! Estimates for the native Messages document envelope. The canonical
//! request has already flattened titles, document boundaries and citations.
use super::{Cow, Error, MediaSource, ToolResultContent, decode_base64_relaxed, strip_mime_params};
use serde::Deserialize;
use unicode_segmentation::UnicodeSegmentation;

// During replay the visible answer and the provider's citation markers
// count separately. Discard quoted excerpts, titles and offsets here.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub(super) struct Location {
    #[serde(rename = "type")]
    kind: LocationKind,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
enum LocationKind {
    CharLocation,
    ContentBlockLocation,
    #[serde(other)]
    Other,
}

pub(super) fn supported_locations(locations: &[Location]) -> usize {
    locations
        .iter()
        .filter(|l| l.kind != LocationKind::Other)
        .count()
}

pub(super) enum Document<'a> {
    Text(Cow<'a, str>),
    Pdf(Vec<u8>),
    Custom(&'a ToolResultContent),
}

impl MediaSource {
    pub(super) fn document(&self) -> Result<Document<'_>, Error> {
        match self.kind.as_str() {
            "text" => {
                return self
                    .data
                    .as_deref()
                    .map(|s| Document::Text(Cow::Borrowed(s)))
                    .ok_or_else(|| Error::Invalid("missing Anthropic text document data".into()));
            }
            "content" => {
                return self.content.as_ref().map(Document::Custom).ok_or_else(|| {
                    Error::Invalid("missing Anthropic content document blocks".into())
                });
            }
            "base64" => {}
            _ => return Err(Error::Unsupported(
                "only base64, text, and content Anthropic document sources are supported offline"
                    .into(),
            )),
        }
        let data = self
            .data
            .as_deref()
            .ok_or_else(|| Error::Invalid("missing Anthropic document data".into()))?;
        let bytes = decode_base64_relaxed(data)?;
        let mime = strip_mime_params(self.media_type.as_deref().unwrap_or("application/pdf"));
        if mime == "application/pdf" {
            Ok(Document::Pdf(bytes))
        } else if mime.starts_with("text/") || mime == "application/json" {
            let text = String::from_utf8(bytes)
                .map_err(|e| Error::Invalid(format!("non-UTF-8 text document: {e}")))?;
            Ok(Document::Text(Cow::Owned(text)))
        } else {
            Err(Error::Unsupported(format!(
                "unsupported Anthropic base64 document media_type {mime}"
            )))
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct DocumentRates {
    pub file: u64,
    pub custom: u64,
    pub context: u64,
    pub cited_page: u64,
    pub citation_instructions: u64,
}

impl DocumentRates {
    // See docs/studies/claude-messages.md for the changes measured by
    // toggling citations and varying the number of files, pages and chunks.
    pub(super) fn for_model(model: &str) -> Option<Self> {
        let (file, custom, context, cited_page, citation_instructions) = match model {
            "claude-haiku-4-5"
            | "claude-haiku-4-5-20251001"
            | "claude-sonnet-4-5"
            | "claude-sonnet-4-5-20250929" => (23, 29, 14, 0, 482),
            "claude-sonnet-4-6" | "claude-opus-4-6" => (24, 29, 14, 0, 483),
            "claude-opus-4-7" | "claude-opus-4-8" | "claude-opus-5" | "claude-sonnet-5"
            | "claude-haiku-5-5" | "claude-opus-5-5" => (27, 31, 15, 2, 722),
            "claude-sonnet-5-5" => (27, 31, 15, 2, 805),
            _ => return None,
        };
        Some(Self {
            file,
            custom,
            context,
            cited_page,
            citation_instructions,
        })
    }
}

// Text and PDF citations use sentence chunks. Approximate the hosted
// splitter with Unicode boundaries, joining unpunctuated headings and
// soft line wraps. A custom content block is one chunk regardless of text.
pub(super) fn sentence_chunks(text: &str) -> u64 {
    let mut complete = 0;
    let mut unfinished = false;
    for piece in text.split_sentence_bounds() {
        let piece = piece.trim_end();
        if piece.is_empty() {
            continue;
        }
        let end = piece.trim_end_matches(['"', '\'', '’', '”', ')', ']', '»', '」', '』', '）']);
        unfinished = !end.ends_with(['.', '!', '?', '。', '！', '？', '…', '؟', '।']);
        if !unfinished {
            complete += 1;
        }
    }
    complete + u64::from(unfinished)
}
