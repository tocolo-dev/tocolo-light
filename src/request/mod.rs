//! Unified structured request accounting and provider payload adapters.
pub(crate) mod anthropic;
pub(crate) mod gemini;
pub mod openai;
pub(crate) mod profile;
pub(crate) mod templates;
pub(crate) mod trim;

pub use anthropic::AnthropicMessages;
pub use gemini::GeminiRequest;
pub use openai::{ChatMessage, ChatRequest, FunctionDefinition, FunctionTool, ResponsesRequest};
pub use profile::{RequestProfile, SectionProfile};
pub use templates::{TemplateStyle, UserTemplate};
pub use trim::{TrimOptions, TrimResult, TrimStrategy};

use crate::{AudioDirection, Backend, Counter, Detail, Error, Quality};
use base64::Engine as _;
use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::sync::{LazyLock, RwLock};

struct DigestWriter<'a>(&'a mut Sha256);

impl std::io::Write for DigestWriter<'_> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0.update(buf);
        Ok(buf.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// Bounded, 16-shard SHA-256-keyed memoization for repeated tool definitions & schemas
/// across concurrent multi-turn `count_request` and `trim_request` calls.
/// Serializes directly into the SHA-256 stream without allocating an intermediate JSON buffer.
pub(crate) fn memoized_count_serde<T: Serialize + ?Sized>(
    counter: &Counter,
    kind: &str,
    payload: &T,
    compute: impl FnOnce() -> Result<u64, Error>,
) -> Result<u64, Error> {
    const SHARDS: usize = 16;
    const MAX_PER_SHARD: usize = 64;
    static CACHE: LazyLock<[RwLock<FxHashMap<u128, u64>>; SHARDS]> =
        LazyLock::new(|| std::array::from_fn(|_| RwLock::new(FxHashMap::default())));

    let mut hasher = Sha256::new();
    hasher.update(counter.text_method().as_bytes());
    hasher.update(b"\0");
    hasher.update(kind.as_bytes());
    hasher.update(b"\0");
    let _ = serde_json::to_writer(DigestWriter(&mut hasher), payload);
    let digest = hasher.finalize();
    let key = u128::from_le_bytes(digest[..16].try_into().unwrap());
    let shard = &CACHE[(key as usize) & (SHARDS - 1)];

    if let Ok(guard) = shard.read()
        && let Some(&cached) = guard.get(&key)
    {
        return Ok(cached);
    }
    let value = compute()?;
    if let Ok(mut guard) = shard.write() {
        if guard.len() >= MAX_PER_SHARD {
            // Bounded half-eviction preserves hot entries instead of wiping the whole cache.
            let mut drop_next = false;
            guard.retain(|_, _| {
                drop_next = !drop_next;
                drop_next
            });
        }
        guard.insert(key, value);
    }
    Ok(value)
}

/// Conversation role in a canonical [`Message`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Role {
    /// System prompt instructions.
    System,
    /// OpenAI developer instructions role.
    Developer,
    /// End-user turn.
    User,
    /// Model assistant turn.
    Assistant,
    /// Tool execution result turn.
    Tool,
}

impl Role {
    /// Lowercase canonical string name of this role.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::System => "system",
            Self::Developer => "developer",
            Self::User => "user",
            Self::Assistant => "assistant",
            Self::Tool => "tool",
        }
    }
}

impl std::fmt::Display for Role {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// One typed content part inside a [`Message`] or [`Request::system`] block.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ContentPart {
    /// Plain UTF-8 text segment.
    Text {
        /// Text content.
        text: String,
    },
    /// Image specified by pixel dimensions.
    ImageDimensions {
        /// Width in pixels.
        width: u32,
        /// Height in pixels.
        height: u32,
        /// Detail tier.
        #[serde(default)]
        detail: Detail,
    },
    /// Encoded image bytes (PNG, JPEG, WebP, GIF, etc.).
    ImageBytes {
        /// Raw encoded image bytes.
        data: Vec<u8>,
        /// Detail tier.
        #[serde(default)]
        detail: Detail,
    },
    /// Raw PCM audio clip specified by sample frames and sample rate.
    AudioFrames {
        /// Number of PCM sample frames.
        frames: u64,
        /// Sample rate in Hz.
        sample_rate: u32,
    },
    /// Encoded WAV audio bytes.
    WavBytes {
        /// Raw WAV file bytes.
        data: Vec<u8>,
    },
    /// Encoded audio container bytes (WAV, FLAC, OGG/Opus, or MP3; resampled when needed).
    AudioBytes {
        /// Raw encoded audio container bytes.
        data: Vec<u8>,
    },
    /// Encoded PDF document bytes.
    PdfBytes {
        /// Raw PDF document bytes.
        data: Vec<u8>,
    },
    /// Video clip specified by duration, sampling FPS, and optional frame dimensions.
    Video {
        /// Clip duration in milliseconds.
        duration_ms: u64,
        /// Sampling frame rate (defaults to 1.0 FPS).
        fps: Option<f64>,
        /// Optional frame width in pixels.
        width: Option<u32>,
        /// Optional frame height in pixels.
        height: Option<u32>,
        /// Detail tier for frame sizing.
        #[serde(default)]
        detail: Detail,
    },
}

/// One assistant-emitted tool/function invocation inside a [`Message`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ToolCall {
    /// Optional provider call identifier.
    pub id: Option<String>,
    /// Function/tool name.
    pub name: String,
    /// Serialized JSON arguments string.
    pub arguments: String,
}

/// Tool/function declaration supplied to the model.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolDefinition {
    /// Tool/function name.
    pub name: String,
    /// Optional human-readable description.
    pub description: Option<String>,
    /// Optional JSON Schema parameters object.
    pub parameters: Option<Value>,
}

/// One turn in a canonical multi-turn [`Request`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Message {
    /// Speaker role.
    pub role: Role,
    /// Optional participant or tool name.
    pub name: Option<String>,
    /// Ordered text and multimodal content parts.
    #[serde(default)]
    pub content: Vec<ContentPart>,
    /// Tool calls invoked by an assistant turn.
    #[serde(default)]
    pub tool_calls: Vec<ToolCall>,
    /// Corresponding tool call ID on a [`Role::Tool`] reply.
    pub tool_call_id: Option<String>,
    /// Optional assistant reasoning / thinking trace included in the prompt.
    pub reasoning_content: Option<String>,
}

impl Default for Message {
    fn default() -> Self {
        Self {
            role: Role::User,
            name: None,
            content: Vec::new(),
            tool_calls: Vec::new(),
            tool_call_id: None,
            reasoning_content: None,
        }
    }
}

impl Message {
    /// Construct a plain-text message for the given `role`.
    #[must_use]
    pub fn text(role: Role, text: impl Into<String>) -> Self {
        Self {
            role,
            name: None,
            content: vec![ContentPart::Text { text: text.into() }],
            tool_calls: Vec::new(),
            tool_call_id: None,
            reasoning_content: None,
        }
    }
}

/// Canonical, provider-agnostic structured LLM request for [`Counter::count_request`].
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Request {
    /// Optional top-level system prompt content parts.
    pub system: Option<Vec<ContentPart>>,
    /// Ordered conversation turns.
    pub messages: Vec<Message>,
    /// Tool/function definitions available to the model.
    #[serde(default)]
    pub tools: Vec<ToolDefinition>,
    /// Optional structured output / JSON Schema response format.
    pub response_format: Option<Value>,
}

/// Per-category token breakdown of a structured request.
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CountBreakdown {
    /// Tokens from plain text content.
    pub text: u64,
    /// Tokens from chat template markers, role headers, and generation prompts.
    pub framing: u64,
    /// Tokens from tool definitions and serialized tool calls.
    pub tools: u64,
    /// Tokens from structured output / response schema constraints.
    pub response_format: u64,
    /// Tokens from image inputs.
    pub images: u64,
    /// Tokens from audio inputs.
    pub audio: u64,
    /// Tokens from native PDF inputs.
    pub pdf: u64,
    /// Tokens from video inputs.
    pub video: u64,
}

impl CountBreakdown {
    /// Sum of all breakdown categories (saturating at `u64::MAX`).
    #[must_use]
    pub fn total(&self) -> u64 {
        self.text
            .saturating_add(self.framing)
            .saturating_add(self.tools)
            .saturating_add(self.response_format)
            .saturating_add(self.images)
            .saturating_add(self.audio)
            .saturating_add(self.pdf)
            .saturating_add(self.video)
    }

    /// Checked sum of all breakdown categories, returning `Error::Invalid` on `u64` overflow.
    pub fn checked_total(&self) -> Result<u64, Error> {
        self.text
            .checked_add(self.framing)
            .and_then(|n| n.checked_add(self.tools))
            .and_then(|n| n.checked_add(self.response_format))
            .and_then(|n| n.checked_add(self.images))
            .and_then(|n| n.checked_add(self.audio))
            .and_then(|n| n.checked_add(self.pdf))
            .and_then(|n| n.checked_add(self.video))
            .ok_or_else(|| Error::Invalid("request token count exceeds u64".into()))
    }
}

pub(crate) fn add_tokens(acc: &mut u64, delta: u64) -> Result<(), Error> {
    *acc = acc
        .checked_add(delta)
        .ok_or_else(|| Error::Invalid("request token count exceeds u64".into()))?;
    Ok(())
}

/// Detailed result returned by [`Counter::count_request`] and provider `*_detailed` adapters.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RequestCount {
    /// Total tokens across all categories.
    pub total: u64,
    /// Fidelity [`Quality`] tier of the count.
    pub quality: Quality,
    /// Adapter and tokenizer method label.
    pub method: String,
    /// Itemized token counts by category.
    pub breakdown: CountBreakdown,
    /// Estimated cacheable prefix tokens when the provider request specifies explicit
    /// prompt-caching breakpoints (for example, Anthropic `cache_control` markers).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cached_input_tokens: Option<u64>,
    /// Non-fatal diagnostic warnings (for example, scanned PDFs with zero selectable text).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<String>,
}

impl RequestCount {
    /// Collapse this detailed breakdown into a flat [`crate::Count`].
    #[must_use]
    pub fn to_count(&self) -> crate::Count {
        crate::Count {
            tokens: self.total,
            quality: self.quality,
            unit: crate::CountUnit::Tokens,
            method: self.method.clone(),
        }
    }
}

pub(crate) fn de_null_default<'de, D, T>(deserializer: D) -> Result<T, D::Error>
where
    T: Default + Deserialize<'de>,
    D: serde::Deserializer<'de>,
{
    Ok(Option::<T>::deserialize(deserializer)?.unwrap_or_default())
}

pub(crate) fn strip_mime_params(mime: &str) -> String {
    mime.split(';')
        .next()
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase()
}

pub(crate) fn decode_base64_relaxed(raw: &str) -> Result<Vec<u8>, Error> {
    const MAX_BASE64_INPUT_BYTES: usize = 140 * 1024 * 1024;
    let trimmed = raw.trim();
    if trimmed.len() > MAX_BASE64_INPUT_BYTES {
        return Err(Error::Invalid(format!(
            "base64 payload exceeds maximum supported size of {} MiB",
            MAX_BASE64_INPUT_BYTES / (1024 * 1024)
        )));
    }
    if trimmed.bytes().any(|b| b.is_ascii_whitespace()) {
        let compact: Vec<u8> = trimmed
            .bytes()
            .filter(|b| !b.is_ascii_whitespace())
            .collect();
        base64::engine::general_purpose::STANDARD
            .decode(&compact)
            .map_err(|e| Error::Invalid(format!("invalid base64: {e}")))
    } else {
        base64::engine::general_purpose::STANDARD
            .decode(trimmed)
            .map_err(|e| Error::Invalid(format!("invalid base64: {e}")))
    }
}

pub(crate) fn decode_data_uri(uri: &str) -> Result<Option<(String, Vec<u8>)>, Error> {
    if uri.len() < 5 || !uri.as_bytes()[..5].eq_ignore_ascii_case(b"data:") {
        return Ok(None);
    }
    let rest = &uri[5..];
    let Some((header, payload)) = rest.split_once(',') else {
        return Err(Error::Invalid("malformed data URI".into()));
    };
    if header.len() < 7 || !header.as_bytes()[header.len() - 7..].eq_ignore_ascii_case(b";base64") {
        return Err(Error::Unsupported(
            "only base64-encoded data URIs are supported offline".into(),
        ));
    }
    let mime = strip_mime_params(&header[..header.len() - 7]);
    let bytes = decode_base64_relaxed(payload)?;
    Ok(Some((mime, bytes)))
}

pub(crate) fn count_part(
    counter: &Counter,
    part: &ContentPart,
    breakdown: &mut CountBreakdown,
    warnings: &mut Vec<String>,
) -> Result<(), Error> {
    let _ = &warnings;
    match part {
        ContentPart::Text { text } => {
            add_tokens(&mut breakdown.text, counter.text_tokens(text)?)?;
        }
        ContentPart::ImageDimensions {
            width,
            height,
            detail,
        } => {
            add_tokens(
                &mut breakdown.images,
                counter.image(*width, *height, *detail)?.tokens,
            )?;
        }
        ContentPart::ImageBytes { data, detail } => {
            #[cfg(feature = "image")]
            {
                add_tokens(
                    &mut breakdown.images,
                    counter.image_bytes(data, *detail)?.tokens,
                )?;
            }
            #[cfg(not(feature = "image"))]
            {
                let _ = (data, detail);
                return Err(Error::Unsupported(
                    "image byte inspection requires the `image` feature".into(),
                ));
            }
        }
        ContentPart::AudioFrames {
            frames,
            sample_rate,
        } => {
            add_tokens(
                &mut breakdown.audio,
                counter
                    .audio(*frames, *sample_rate, AudioDirection::Input)?
                    .tokens,
            )?;
        }
        ContentPart::WavBytes { data } => {
            #[cfg(feature = "wav")]
            {
                add_tokens(
                    &mut breakdown.audio,
                    counter.wav_bytes(data, AudioDirection::Input)?.tokens,
                )?;
            }
            #[cfg(not(feature = "wav"))]
            {
                let _ = data;
                return Err(Error::Unsupported(
                    "WAV byte inspection requires the `wav` feature".into(),
                ));
            }
        }
        ContentPart::AudioBytes { data } => {
            add_tokens(
                &mut breakdown.audio,
                counter
                    .audio_bytes(data, AudioDirection::Input, true)?
                    .tokens,
            )?;
        }
        ContentPart::PdfBytes { data } => {
            #[cfg(feature = "pdf")]
            {
                let pdf = counter.pdf_bytes(data)?;
                if pdf.scanned_warning {
                    warnings.push(
                        "scanned PDF detected: no selectable text extracted (visual allowance only)"
                            .into(),
                    );
                }
                add_tokens(&mut breakdown.pdf, pdf.tokens)?;
            }
            #[cfg(not(feature = "pdf"))]
            {
                let _ = data;
                return Err(Error::Unsupported(
                    "PDF inspection requires the `pdf` feature".into(),
                ));
            }
        }
        ContentPart::Video {
            duration_ms,
            fps,
            width,
            height,
            detail,
        } => {
            add_tokens(
                &mut breakdown.video,
                counter
                    .video(*duration_ms, *fps, *width, *height, *detail)?
                    .tokens,
            )?;
        }
    }
    Ok(())
}

/// Convert a verified single-user `Counter::user_message` count into a `RequestCount`.
pub(crate) fn single_user_request_count(
    counter: &Counter,
    text: &str,
) -> Result<RequestCount, Error> {
    let single = counter.user_message(text)?;
    let raw = counter.text_tokens(text)?;
    let breakdown = CountBreakdown {
        text: raw.min(single.tokens),
        framing: single.tokens.saturating_sub(raw),
        ..Default::default()
    };
    Ok(RequestCount {
        total: single.tokens,
        quality: single.quality,
        method: single.method,
        breakdown,
        cached_input_tokens: None,
        warnings: Vec::new(),
    })
}

impl Counter {
    /// Count a canonical structured request (system prompt, multi-turn messages,
    /// tool definitions, tool calls/results, structured output schemas, and media parts).
    pub fn count_request(&self, request: &Request) -> Result<RequestCount, Error> {
        self.count_request_inner(request, true)
    }

    /// Count a batch of structured requests, parallelizing across cores when the `parallel`
    /// feature is enabled and the batch is large enough to amortize rayon scheduling.
    pub fn count_requests_batch(&self, requests: &[Request]) -> Result<Vec<RequestCount>, Error> {
        #[cfg(feature = "parallel")]
        {
            use rayon::prelude::*;
            if requests.len() >= 16 {
                return requests
                    .par_iter()
                    .map(|req| self.count_request(req))
                    .collect();
            }
        }
        requests.iter().map(|req| self.count_request(req)).collect()
    }

    /// Trim a batch of structured requests under shared [`TrimOptions`], parallelizing across
    /// cores when the `parallel` feature is enabled.
    pub fn trim_requests_batch(
        &self,
        requests: &[Request],
        options: TrimOptions,
    ) -> Result<Vec<TrimResult>, Error> {
        #[cfg(feature = "parallel")]
        {
            use rayon::prelude::*;
            if requests.len() >= 8 {
                return requests
                    .par_iter()
                    .map(|req| self.trim_request(req, options))
                    .collect();
            }
        }
        requests
            .iter()
            .map(|req| self.trim_request(req, options))
            .collect()
    }

    pub(crate) fn count_request_inner(
        &self,
        request: &Request,
        need_text_split: bool,
    ) -> Result<RequestCount, Error> {
        if request.messages.is_empty() && request.system.is_none() {
            return Err(Error::Invalid(
                "request requires at least one message or system prompt".into(),
            ));
        }
        if self.model().backend == Backend::Claude {
            return anthropic::count_canonical(self, request);
        }
        if let Some(result) = templates::count_open_weight_canonical(self, request, need_text_split)
        {
            return result;
        }
        if self.model().provider == "google" {
            return gemini::count_canonical(self, request);
        }
        if self.model().provider == "openai"
            || matches!(
                self.model().backend,
                Backend::O200kBase | Backend::Cl100kBase | Backend::MeasuredO200k
            )
        {
            return openai::count_canonical(self, request);
        }
        // Generic ChatML-style fallback for models without a custom multi-turn template.
        let mut breakdown = CountBreakdown::default();
        let mut warnings = vec!["generic_chat_framing".into()];
        if let Some(system) = &request.system {
            add_tokens(&mut breakdown.framing, 4)?;
            for part in system {
                count_part(self, part, &mut breakdown, &mut warnings)?;
            }
        }
        for msg in &request.messages {
            add_tokens(&mut breakdown.framing, 4)?;
            if let Some(name) = &msg.name {
                add_tokens(&mut breakdown.framing, 1)?;
                add_tokens(&mut breakdown.framing, self.text_tokens(name)?)?;
            }
            if let Some(id) = &msg.tool_call_id {
                add_tokens(&mut breakdown.framing, 1)?;
                add_tokens(&mut breakdown.framing, self.text_tokens(id)?)?;
            }
            for part in &msg.content {
                count_part(self, part, &mut breakdown, &mut warnings)?;
            }
            for call in &msg.tool_calls {
                add_tokens(&mut breakdown.tools, 4)?;
                add_tokens(&mut breakdown.tools, self.text_tokens(&call.name)?)?;
                add_tokens(&mut breakdown.tools, self.text_tokens(&call.arguments)?)?;
            }
            if let Some(reasoning) = &msg.reasoning_content {
                add_tokens(&mut breakdown.text, self.text_tokens(reasoning)?)?;
            }
        }
        add_tokens(&mut breakdown.framing, 3)?; // assistant reply primer
        if !request.tools.is_empty() {
            add_tokens(
                &mut breakdown.tools,
                openai::count_tool_definitions(self, &request.tools)?,
            )?;
        }
        if let Some(schema) = &request.response_format {
            add_tokens(
                &mut breakdown.response_format,
                self.text_tokens(&schema.to_string())?,
            )?;
        }
        Ok(RequestCount {
            total: breakdown.checked_total()?,
            quality: Quality::Estimate,
            method: format!("request:generic_chat/{}", self.text_method()),
            breakdown,
            cached_input_tokens: None,
            warnings,
        })
    }
}
