//! Inline parts shared by generateContent, functionResponse and embedContent.
use super::{Generation, UncountedSettings};
use crate::request::inline::{check_audio, check_image, decode_proto_bytes, strip_mime_params};
use crate::request::{ContentPart, CountBreakdown, add_tokens, count_part, count_pdf};
use crate::{Counter, Detail, Error};
use serde::Deserialize;
use serde_json::Value;
use std::time::Duration;

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct Blob {
    #[serde(alias = "mime_type")]
    mime_type: String,
    data: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
// FunctionResponse.parts contains media only. The enclosing generateContent
// Part handles its own text, calls and thought metadata before flattening.
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(super) struct MediaPart {
    #[serde(default, alias = "inline_data")]
    inline_data: Option<Blob>,
    #[serde(default, alias = "file_data")]
    file_data: Option<Value>,
    #[serde(default, alias = "document_metadata")]
    document_metadata: Option<UncountedSettings>,
    #[serde(default, alias = "spreadsheet_metadata")]
    spreadsheet_metadata: Option<UncountedSettings>,
    #[serde(default, alias = "audio_metadata")]
    audio_metadata: Option<UncountedSettings>,
    #[serde(default, alias = "video_metadata")]
    video_metadata: Option<Value>,
    #[serde(default, alias = "media_resolution")]
    media_resolution: Option<Value>,
    #[serde(default, alias = "media_processing")]
    media_processing: Option<String>,
}

pub(super) enum Decoded {
    Part(ContentPart),
    Clip(Duration, Option<f64>, Detail),
    // The canonical PDF variant represents the default page treatment only.
    ResolvedPdf(Vec<u8>, Detail),
}

impl Decoded {
    pub(super) fn canonical(self) -> Result<ContentPart, Error> {
        match self {
            Self::Part(part) => Ok(part),
            Self::Clip(duration, fps, detail) => Ok(ContentPart::Video {
                // Only the canonical API requires whole milliseconds. All
                // valid Protobuf durations fit in u64 at that precision.
                duration_ms: duration.as_nanos().div_ceil(1_000_000) as u64,
                fps,
                width: None,
                height: None,
                detail,
            }),
            Self::ResolvedPdf(..) => Err(Error::Unsupported(
                "use gemini_request_detailed to retain PDF mediaResolution".into(),
            )),
        }
    }

    pub(super) fn count(
        self,
        c: &Counter,
        tally: &mut CountBreakdown,
        warnings: &mut Vec<String>,
        tool: bool,
    ) -> Result<(), Error> {
        match self {
            Self::Part(ContentPart::Text { text }) if tool => {
                add_tokens(&mut tally.tools, c.text_tokens(&text)?)
            }
            Self::Part(part) => {
                const TOOL_PDF: &str = "Gemini PDF tool results use the default page estimate. Hosted resolution can be higher.";
                if tool
                    && matches!(part, ContentPart::PdfBytes { .. })
                    && c.model().pdf == Some(crate::PdfRule::GeminiResolution)
                    && !warnings.iter().any(|w| w == TOOL_PDF)
                {
                    warnings.push(TOOL_PDF.into());
                }
                count_part(c, &part, tally, warnings)
            }
            Self::Clip(duration, fps, detail) => add_tokens(
                &mut tally.video,
                c.video_duration(duration, fps, None, None, detail)?.tokens,
            ),
            Self::ResolvedPdf(data, detail) => count_pdf(c, &data, detail, tally, warnings),
        }
    }
}

impl Blob {
    pub(super) fn embedding(&self) -> Result<ContentPart, Error> {
        let mime = strip_mime_params(&self.mime_type);
        if !(mime.starts_with("image/") || mime.starts_with("audio/")) {
            return Err(Error::Unsupported(
                "embedContent inlineData requires image or audio bytes".into(),
            ));
        }
        self.attachment(&mime, Detail::Auto)
    }

    fn attachment(&self, mime: &str, detail: Detail) -> Result<ContentPart, Error> {
        let data = decode_proto_bytes(&self.data)?;
        if mime.starts_with("image/") {
            check_image(mime, &data)?;
            Ok(ContentPart::ImageBytes { data, detail })
        } else if let Some(format) = mime.strip_prefix("audio/") {
            check_audio(format, &data)?;
            Ok(ContentPart::AudioBytes { data })
        } else if mime.starts_with("text/") {
            let text = String::from_utf8(data)
                .map_err(|e| Error::Invalid(format!("non-UTF-8 text inlineData: {e}")))?;
            Ok(ContentPart::Text { text })
        } else {
            Err(Error::Unsupported(
                "unsupported Gemini inlineData mimeType".into(),
            ))
        }
    }
}

impl MediaPart {
    pub(super) fn has_data(&self) -> bool {
        self.inline_data.is_some() || self.file_data.is_some()
    }

    fn detail(&self, config: Option<&Generation>) -> Result<Detail, Error> {
        // PartMediaResolution is an object on the wire. GenerationConfig
        // uses the enum directly. A custom token allowance has no local rule.
        let level = match self.media_resolution.as_ref() {
            Some(Value::Object(item)) => {
                if item
                    .keys()
                    .any(|k| !matches!(k.as_str(), "level" | "numTokens" | "num_tokens"))
                {
                    return Err(Error::Invalid(
                        "invalid Gemini media resolution field".into(),
                    ));
                }
                if ["numTokens", "num_tokens"]
                    .iter()
                    .any(|k| item.get(*k).is_some_and(|v| !v.is_null()))
                {
                    return Err(Error::Unsupported(
                        "custom Gemini media token budget".into(),
                    ));
                }
                item.get("level").filter(|v| !v.is_null())
            }
            other => other,
        };
        let level = level
            .map(|v| {
                v.as_str()
                    .ok_or_else(|| Error::Invalid("invalid Gemini media resolution".into()))
            })
            .transpose()?;
        let active = level.filter(|s| *s != "MEDIA_RESOLUTION_UNSPECIFIED");
        let resolution = active.or_else(|| config?.media_resolution.as_deref());
        match resolution {
            None | Some("MEDIA_RESOLUTION_UNSPECIFIED") => Ok(Detail::Auto),
            Some("MEDIA_RESOLUTION_LOW") => Ok(Detail::Low),
            Some("MEDIA_RESOLUTION_MEDIUM") => Ok(Detail::Medium),
            Some("MEDIA_RESOLUTION_HIGH") => Ok(Detail::High),
            Some("MEDIA_RESOLUTION_ULTRA_HIGH") if active.is_some() => Ok(Detail::Original),
            _ => Err(Error::Unsupported(
                "unknown or misplaced Gemini media resolution".into(),
            )),
        }
    }

    pub(super) fn decode(
        &self,
        config: Option<&Generation>,
        warnings: &mut Vec<String>,
    ) -> Result<Option<Decoded>, Error> {
        if self.file_data.is_some() {
            if self.inline_data.is_some() {
                return Err(Error::Invalid(
                    "Gemini part cannot supply both inlineData and fileData".into(),
                ));
            }
            return Err(Error::Unsupported(
                "Gemini fileData URIs cannot be fetched offline; pass inlineData bytes".into(),
            ));
        }
        // An empty documentMetadata object also changes the default layers.
        // Do not count an entire file when the caller selected a slice.
        if self.document_metadata.is_some() {
            return Err(Error::Unsupported(
                "Gemini documentMetadata page selection and content layers".into(),
            ));
        }
        if self.spreadsheet_metadata.is_some() {
            return Err(Error::Unsupported(
                "Gemini spreadsheetMetadata slicing and content layers".into(),
            ));
        }
        if self.audio_metadata.is_some() {
            return Err(Error::Unsupported("Gemini audioMetadata clipping".into()));
        }
        let Some(blob) = &self.inline_data else {
            if self.video_metadata.is_some() {
                warnings.push(UNUSED_VIDEO_METADATA.into());
            }
            return Ok(None);
        };
        let mime = strip_mime_params(&blob.mime_type);
        if self.video_metadata.is_some() && !mime.starts_with("video/") {
            warnings.push(UNUSED_VIDEO_METADATA.into());
        }
        let detail = self.detail(config)?;
        if detail == Detail::Original && !mime.starts_with("image/") {
            return Err(Error::Unsupported(
                "Gemini ultra high resolution is image-only".into(),
            ));
        }
        let part = if mime == "application/pdf" {
            let data = decode_proto_bytes(&blob.data)?;
            if detail != Detail::Auto {
                return Ok(Some(Decoded::ResolvedPdf(data, detail)));
            }
            ContentPart::PdfBytes { data }
        } else if matches!(mime.as_str(), "audio/aiff" | "audio/x-aiff") {
            // Generation only. Keep the embedding and Chat formats separate.
            let data = decode_proto_bytes(&blob.data)?;
            if !data.starts_with(b"FORM") || data.get(8..12) != Some(b"AIFF") {
                return Err(Error::Invalid(
                    "inline audio format does not match uncompressed AIFF".into(),
                ));
            }
            ContentPart::AudioBytes { data }
        } else if mime.starts_with("video/") {
            if !matches!(
                self.media_processing.as_deref(),
                None | Some("MEDIA_PROCESSING_UNSPECIFIED" | "STATIC")
            ) {
                return Err(Error::Unsupported(
                    "dynamic Gemini video reads cannot be predicted offline".into(),
                ));
            }
            let meta = self.video_metadata.as_ref().unwrap_or(&Value::Null);
            validate_video_layers(meta)?;
            let duration = clip_duration(meta)?;
            let fps = match meta.get("fps") {
                None | Some(Value::Null) => None,
                Some(v) => Some(
                    v.as_f64()
                        .filter(|n| *n > 0.0 && n.is_finite())
                        .ok_or_else(|| {
                            Error::Invalid(
                                "Gemini videoMetadata fps must be a positive number".into(),
                            )
                        })?,
                ),
            };
            if decode_proto_bytes(&blob.data)?.is_empty() {
                return Err(Error::Invalid("empty Gemini video".into()));
            }
            warnings.push("Gemini video uses static visual samples from the supplied interval. Audio and dynamic reads are excluded.".into());
            return Ok(Some(Decoded::Clip(duration, fps, detail)));
        } else {
            blob.attachment(&mime, detail)?
        };
        Ok(Some(Decoded::Part(part)))
    }

    pub(super) fn result(
        &self,
        config: Option<&Generation>,
        warnings: &mut Vec<String>,
    ) -> Result<Decoded, Error> {
        self.decode(config, warnings)?
            .ok_or_else(|| Error::Invalid("expected inline Gemini functionResponse media".into()))
    }
}

// The static estimator covers frames. The default pair of frames and audio
// carries the same audio omission warning as an unspecified selection.
fn validate_video_layers(meta: &Value) -> Result<(), Error> {
    let layers = match (meta.get("contentLayers"), meta.get("content_layers")) {
        (Some(_), Some(_)) => {
            return Err(Error::Invalid(
                "duplicate Gemini video content layers".into(),
            ));
        }
        (Some(v), _) | (_, Some(v)) if !v.is_null() => v,
        _ => return Ok(()),
    };
    let invalid = || Error::Invalid("invalid Gemini videoMetadata contentLayers".into());
    let values = layers.as_array().ok_or_else(invalid)?;
    if values.iter().any(|v| !v.is_string()) {
        return Err(invalid());
    }
    match values.as_slice() {
        [] => Ok(()),
        [one] if one == "FRAMES" => Ok(()),
        [a, b] if (a == "FRAMES" && b == "AUDIO") || (a == "AUDIO" && b == "FRAMES") => Ok(()),
        _ => Err(Error::Unsupported(
            "Gemini videoMetadata contentLayers requires FRAMES with optional AUDIO".into(),
        )),
    }
}

// Protobuf Duration uses decimal seconds, to nanosecond precision. Clip
// offsets must be nonnegative. A rounded interval can gain a whole frame.
fn parse_offset(v: &Value) -> Result<Duration, Error> {
    let invalid = || Error::Invalid("invalid Gemini videoMetadata duration".into());
    let raw = v
        .as_str()
        .and_then(|s| s.trim().strip_suffix('s'))
        .ok_or_else(invalid)?;
    let (seconds, nanos) = match raw.split_once('.') {
        Some((s, f)) if (1..=9).contains(&f.len()) && f.bytes().all(|b| b.is_ascii_digit()) => (
            s,
            f.parse::<u32>().map_err(|_| invalid())? * 10u32.pow(9 - f.len() as u32),
        ),
        Some(_) => return Err(invalid()),
        None => (raw, 0),
    };
    if !seconds.bytes().all(|b| b.is_ascii_digit()) {
        return Err(invalid());
    }
    let seconds = seconds.parse::<u64>().map_err(|_| invalid())?;
    if seconds > 315_576_000_000 {
        return Err(invalid());
    }
    Ok(Duration::new(seconds, nanos))
}

fn clip_duration(meta: &Value) -> Result<Duration, Error> {
    let offset = |camel: &str, snake: &str| match (meta.get(camel), meta.get(snake)) {
        (Some(_), Some(_)) => Err(Error::Invalid("duplicate Gemini video offset".into())),
        (Some(v), _) | (_, Some(v)) if !v.is_null() => parse_offset(v).map(Some),
        _ => Ok(None),
    };
    let start = offset("startOffset", "start_offset")?.unwrap_or_default();
    let end = offset("endOffset", "end_offset")?.ok_or_else(|| {
        Error::Unsupported("Gemini video inlineData requires videoMetadata endOffset".into())
    })?;
    end.checked_sub(start).ok_or_else(|| {
        Error::Invalid("Gemini videoMetadata endOffset must be >= startOffset".into())
    })
}

const UNUSED_VIDEO_METADATA: &str =
    "Gemini videoMetadata was provided without video inlineData and was ignored";
