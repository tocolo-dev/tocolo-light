//! Unified structured request accounting and provider payload adapters.
pub(crate) mod anthropic;
mod embedding;
pub(crate) mod gemini;
mod inline;
pub mod openai;
pub(crate) mod profile;
mod rerank;
pub(crate) mod templates;
pub(crate) mod trim;

pub use anthropic::AnthropicMessages;
pub use gemini::GeminiRequest;
pub use openai::{ChatMessage, ChatRequest, FunctionDefinition, FunctionTool, ResponsesRequest};
pub use profile::{RequestProfile, SectionProfile};
pub use templates::{TemplateStyle, UserTemplate};
pub use trim::{TrimOptions, TrimResult, TrimStrategy};

use crate::{AudioDirection, Backend, Counter, Detail, Error, Quality};
use inline::{decode_base64_relaxed, decode_data_uri, strip_mime_params};
use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::sync::{LazyLock, RwLock};

struct DigestWriter<'a> {
    hasher: &'a mut Sha256,
    buf: [u8; 4096],
    len: usize,
}

impl<'a> DigestWriter<'a> {
    fn new(hasher: &'a mut Sha256) -> Self {
        Self {
            hasher,
            buf: [0u8; 4096],
            len: 0,
        }
    }

    #[inline]
    fn flush_buf(&mut self) {
        if self.len > 0 {
            self.hasher.update(&self.buf[..self.len]);
            self.len = 0;
        }
    }
}

impl Drop for DigestWriter<'_> {
    fn drop(&mut self) {
        self.flush_buf();
    }
}

impl std::io::Write for DigestWriter<'_> {
    fn write(&mut self, data: &[u8]) -> std::io::Result<usize> {
        if data.len() >= self.buf.len() - self.len {
            self.flush_buf();
            if data.len() >= self.buf.len() {
                self.hasher.update(data);
                return Ok(data.len());
            }
        }
        self.buf[self.len..self.len + data.len()].copy_from_slice(data);
        self.len += data.len();
        Ok(data.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        self.flush_buf();
        Ok(())
    }
}

fn memo_cache_key<T: Serialize + ?Sized>(counter: &Counter, kind: &str, payload: &T) -> u128 {
    let mut hasher = Sha256::new();
    hasher.update(counter.text_method().as_bytes());
    hasher.update(b"\0");
    hasher.update(kind.as_bytes());
    hasher.update(b"\0");
    {
        let mut writer = DigestWriter::new(&mut hasher);
        let _ = serde_json::to_writer(&mut writer, payload);
    }
    let digest = hasher.finalize();
    u128::from_le_bytes(digest[..16].try_into().unwrap())
}

/// Bounded, 16-shard SHA-256-keyed memoization for repeated tool definitions & schemas
/// across concurrent multi-turn `count_request`, `profile_request`, and `trim_request` calls.
/// Serializes directly into a 4 KiB stack-buffered SHA-256 stream without heap JSON buffers.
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

    let key = memo_cache_key(counter, kind, payload);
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

/// Memoize a tool-list total alongside per-tool raw weights (`Vec<u64>`) so both
/// `count_request` and `profile_request` share a single warm cache with zero re-tokenization.
pub(crate) fn memoized_count_with_weights<T: Serialize + ?Sized>(
    counter: &Counter,
    kind: &str,
    payload: &T,
    compute: impl FnOnce() -> Result<(u64, Vec<u64>), Error>,
) -> Result<(u64, Vec<u64>), Error> {
    const SHARDS: usize = 16;
    const MAX_PER_SHARD: usize = 64;
    type WeightedCacheShard = RwLock<FxHashMap<u128, (u64, Vec<u64>)>>;
    static CACHE: LazyLock<[WeightedCacheShard; SHARDS]> =
        LazyLock::new(|| std::array::from_fn(|_| RwLock::new(FxHashMap::default())));

    let key = memo_cache_key(counter, kind, payload);
    let shard = &CACHE[(key as usize) & (SHARDS - 1)];

    if let Ok(guard) = shard.read()
        && let Some(cached) = guard.get(&key)
    {
        return Ok(cached.clone());
    }
    let value = compute()?;
    if let Ok(mut guard) = shard.write() {
        if guard.len() >= MAX_PER_SHARD {
            let mut drop_next = false;
            guard.retain(|_, _| {
                drop_next = !drop_next;
                drop_next
            });
        }
        guard.insert(key, value.clone());
    }
    Ok(value)
}

pub(crate) fn memoized_schema_tokens(counter: &Counter, schema: &Value) -> Result<u64, Error> {
    memoized_count_serde(counter, "response_format_json", schema, || {
        counter.text_tokens(&schema.to_string())
    })
}

/// Optional single-pass capture recorded during `count_request_with_capture` to serve both
/// `profile_request` (zero 2nd pass) and `trim_request` (O(T) additive prefix-sum trimming).
#[derive(Default)]
pub(crate) struct SectionCapture {
    pub system: Option<CountBreakdown>,
    /// Per-message content/tool-call/name breakdown (matching `SectionProfile` attribution).
    pub messages: Vec<CountBreakdown>,
    /// Per-message framing overhead removed when that message is dropped by `trim_request`.
    pub message_extra_framing: Vec<u64>,
    /// Per-tool raw weights captured from memoized tool counting.
    pub tool_weights: Option<Vec<u64>>,
    /// True when each message's exact marginal cost in `total` is
    /// `messages[i].total() + message_extra_framing[i]`.
    pub additive_messages: bool,
    /// Whole paired tool turns can be dropped from the start of the history
    /// even when removing individual messages would change the count.
    pub additive_tool_prefix: bool,
}

pub(crate) fn estimate_request_bytes(req: &Request) -> usize {
    let mut bytes = 0usize;
    let sum_parts = |parts: &[ContentPart], acc: &mut usize| {
        for p in parts {
            match p {
                ContentPart::Text { text } => *acc = acc.saturating_add(text.len()),
                ContentPart::PdfBytes { data }
                | ContentPart::AudioBytes { data }
                | ContentPart::WavBytes { data }
                | ContentPart::ImageBytes { data, .. } => *acc = acc.saturating_add(data.len()),
                _ => *acc = acc.saturating_add(64),
            }
        }
    };
    if let Some(sys) = &req.system {
        sum_parts(sys, &mut bytes);
    }
    for m in &req.messages {
        sum_parts(&m.content, &mut bytes);
        if let Some(r) = &m.reasoning_content {
            bytes = bytes.saturating_add(r.len());
        }
        for c in &m.tool_calls {
            bytes = bytes
                .saturating_add(c.name.len())
                .saturating_add(c.arguments.len());
        }
    }
    bytes = bytes.saturating_add(req.tools.len().saturating_mul(256));
    bytes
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
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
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
#[serde(deny_unknown_fields)]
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
#[serde(deny_unknown_fields)]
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
#[serde(deny_unknown_fields)]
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
/// Unknown fields in canonical JSON are errors. Use the corresponding provider
/// adapter for transport options or provider-specific tool and message fields.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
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
    // Omitting provider settings invalidates exact template counts even if
    // every retained token was measured with the right local tokenizer.
    fn include_omissions(&mut self, warnings: Vec<String>) {
        if !warnings.is_empty() {
            self.quality = Quality::Estimate;
            self.warnings.extend(warnings);
        }
    }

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

// Every typed request consumes its own fields before Serde flattens extras.
// If an input from another adapter remains, ignoring it loses context. Keep
// unrelated transport options forward compatible.
fn input_field(key: &str) -> bool {
    matches!(
        key,
        "messages"
            | "input"
            | "content"
            | "contents"
            | "text"
            | "system"
            | "thread"
            | "instructions"
            | "previous_response_id"
            | "conversation"
            | "prompt"
            | "response_format"
            | "functions"
            | "tools"
            | "systemInstruction"
            | "system_instruction"
            | "cachedContent"
            | "cached_content"
            | "generationConfig"
            | "generation_config"
            | "toolConfig"
            | "tool_config"
            | "output_config"
            | "output_format"
            | "mcp_servers"
    )
}

fn check_wire_field<E: serde::de::Error>(key: &str) -> Result<(), E> {
    if input_field(key) || matches!(key, "body" | "request" | "params") {
        return Err(E::custom(format!(
            "input field {key:?} belongs to a different request format"
        )));
    }
    Ok(())
}

fn extra_request_fields<'de, D: serde::Deserializer<'de>>(d: D) -> Result<bool, D::Error> {
    use std::collections::BTreeMap;
    let extras = BTreeMap::<String, Option<serde::de::IgnoredAny>>::deserialize(d)?;
    for (key, value) in &extras {
        if value.is_some() {
            check_wire_field(key)?;
        }
    }
    Ok(!extras.is_empty())
}

#[cfg(feature = "cli")]
#[doc(hidden)]
pub fn has_batch_context(fields: &serde_json::Map<String, Value>) -> bool {
    fields.iter().any(|(key, value)| {
        !value.is_null()
            && (input_field(key)
                || matches!(
                    key.as_str(),
                    "tool_choice"
                        | "context_management"
                        | "cache_control"
                        | "thinking"
                        | "reasoning"
                        | "documents"
                        | "function_call"
                        | "parallel_tool_calls"
                        | "chat_template"
                        | "chat_template_kwargs"
                ))
    })
}

pub(crate) fn de_null_default<'de, D, T>(deserializer: D) -> Result<T, D::Error>
where
    T: Default + Deserialize<'de>,
    D: serde::Deserializer<'de>,
{
    Ok(Option::<T>::deserialize(deserializer)?.unwrap_or_default())
}

fn add_image_tokens(breakdown: &mut CountBreakdown, image: crate::Count) -> Result<(), Error> {
    if image.unit != crate::CountUnit::Tokens {
        return Err(Error::Unsupported(format!(
            "cannot add {} to request tokens; use Counter::image() separately",
            image.unit
        )));
    }
    add_tokens(&mut breakdown.images, image.tokens)
}

fn add_audio_tokens(
    counter: &Counter,
    breakdown: &mut CountBreakdown,
    audio: crate::Count,
) -> Result<(), Error> {
    use crate::{AudioMethod::*, CountUnit};
    let in_context = match audio.unit {
        CountUnit::Tokens | CountUnit::AudioTokens | CountUnit::Placeholders => true,
        CountUnit::CodecFrames => false,
        // These processors represent a prompt span with one position per
        // audio embedding. Other encoders have an independent time axis.
        CountUnit::EncoderPositions => matches!(
            counter.model().audio.as_ref().and_then(|rules| rules.input),
            Some(
                Qwen3Asr
                    | QwenAsrFlash
                    | MimoAudioPatches
                    | MuseSparkOpen
                    | SovTranscribe
                    | CanarySalm
                    | VoxtralChunked
                    | VoxtralTranscribe
                    | VoxtralTtsReference
                    | MingLatents
            )
        ),
    };
    if !in_context {
        return Err(Error::Unsupported(format!(
            "cannot add {} to request tokens. Use Counter::audio() separately",
            audio.unit
        )));
    }
    add_tokens(&mut breakdown.audio, audio.tokens)
}

fn count_pdf(
    counter: &Counter,
    data: &[u8],
    detail: Detail,
    breakdown: &mut CountBreakdown,
    warnings: &mut Vec<String>,
) -> Result<(), Error> {
    #[cfg(feature = "pdf")]
    {
        let pdf = counter.inspect_pdf(data, detail, false, |_, _| {})?;
        record_pdf(counter, pdf, breakdown, warnings)
    }
    #[cfg(not(feature = "pdf"))]
    {
        let _ = (data, counter, detail, breakdown, warnings);
        Err(Error::Unsupported(
            "PDF inspection requires the `pdf` feature".into(),
        ))
    }
}

#[cfg(feature = "pdf")]
fn record_pdf(
    counter: &Counter,
    pdf: crate::PdfCount,
    breakdown: &mut CountBreakdown,
    warnings: &mut Vec<String>,
) -> Result<(), Error> {
    // The serving endpoint and file detail can change page processing.
    // Keep the existing planning allowance visible, including on digital
    // documents where all text was successfully extracted.
    let allowance = match counter.model().pdf {
        Some(crate::PdfRule::OpenAi) => Some(
            "OpenAI PDF pages use a fixed visual allowance of 1,105 tokens per page. This estimate ignores file detail. Hosted rendering and text extraction can differ.",
        ),
        Some(crate::PdfRule::Gemini25) => Some(
            "Gemini PDF pages use a fixed allowance of 258 tokens per page. Hosted counts can be higher.",
        ),
        _ => None,
    };
    if let Some(note) = allowance
        && !warnings.iter().any(|w| w == note)
    {
        warnings.push(note.into());
    }
    add_pdf(pdf, breakdown, warnings)
}

#[cfg(feature = "pdf")]
fn add_pdf(
    pdf: crate::PdfCount,
    breakdown: &mut CountBreakdown,
    warnings: &mut Vec<String>,
) -> Result<(), Error> {
    if pdf.scanned_warning {
        warnings.push(
            "Part or all of a PDF page had no extractable text. Counts include readable text and page allowances."
                .into(),
        );
    }
    add_tokens(&mut breakdown.pdf, pdf.tokens)
}

pub(crate) fn count_part(
    counter: &Counter,
    part: &ContentPart,
    breakdown: &mut CountBreakdown,
    warnings: &mut Vec<String>,
) -> Result<(), Error> {
    match part {
        ContentPart::Text { text } => {
            add_tokens(&mut breakdown.text, counter.text_tokens(text)?)?;
        }
        ContentPart::ImageDimensions {
            width,
            height,
            detail,
        } => {
            add_image_tokens(breakdown, counter.image(*width, *height, *detail)?)?;
        }
        ContentPart::ImageBytes { data, detail } => {
            #[cfg(feature = "image")]
            {
                add_image_tokens(breakdown, counter.image_bytes(data, *detail)?)?;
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
            add_audio_tokens(
                counter,
                breakdown,
                counter.audio(*frames, *sample_rate, AudioDirection::Input)?,
            )?;
        }
        ContentPart::WavBytes { data } => {
            #[cfg(feature = "wav")]
            {
                add_audio_tokens(
                    counter,
                    breakdown,
                    counter.wav_bytes(data, AudioDirection::Input)?,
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
            add_audio_tokens(
                counter,
                breakdown,
                counter.audio_bytes(data, AudioDirection::Input, true)?,
            )?;
        }
        ContentPart::PdfBytes { data } => {
            count_pdf(counter, data, Detail::Auto, breakdown, warnings)?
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
    need_text_split: bool,
) -> Result<RequestCount, Error> {
    let single = counter.user_message(text)?;
    let breakdown = if need_text_split {
        // Claude adds a fixed frame to exactly the same raw count. Other
        // templates can retokenize across the boundary and need both counts.
        let raw = if counter.model().backend == Backend::Claude {
            single
                .tokens
                .saturating_sub(anthropic::claude_base_overhead(counter))
        } else {
            counter.text_tokens(text)?
        };
        CountBreakdown {
            text: raw.min(single.tokens),
            framing: single.tokens.saturating_sub(raw),
            ..Default::default()
        }
    } else {
        CountBreakdown {
            text: single.tokens,
            ..Default::default()
        }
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
    /// For embedding models, pass one user message per input, with no chat
    /// instructions or tools. Text-only models require one text part. Voyage
    /// counts all text parts in one input as a single string, without separators.
    /// OpenEmbed includes the checkpoint's single-user wrapper and pooling marker.
    /// Gemini Embedding 2 follows Google Cloud defaults (PDF OCR and video audio off).
    pub fn count_request(&self, request: &Request) -> Result<RequestCount, Error> {
        self.count_request_inner(request, true)
    }

    /// Count a batch of structured requests, parallelizing across cores when the `parallel`
    /// feature is enabled and the batch is large enough to amortize rayon scheduling.
    pub fn count_requests_batch(&self, requests: &[Request]) -> Result<Vec<RequestCount>, Error> {
        #[cfg(feature = "parallel")]
        {
            use rayon::prelude::*;
            let total_bytes: usize = requests.iter().fold(0usize, |acc, r| {
                acc.saturating_add(estimate_request_bytes(r))
            });
            if requests.len() >= 16 || (requests.len() >= 2 && total_bytes >= 65_536) {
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
            let total_bytes: usize = requests.iter().fold(0usize, |acc, r| {
                acc.saturating_add(estimate_request_bytes(r))
            });
            if requests.len() >= 8 || (requests.len() >= 2 && total_bytes >= 32_768) {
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
        self.count_request_with_capture(request, need_text_split, None)
    }

    pub(crate) fn count_request_with_capture(
        &self,
        request: &Request,
        need_text_split: bool,
        capture: Option<&mut SectionCapture>,
    ) -> Result<RequestCount, Error> {
        self.count_structured(
            request,
            need_text_split,
            capture,
            templates::SystemForm::Canonical,
        )
    }

    fn count_structured(
        &self,
        request: &Request,
        need_text_split: bool,
        mut capture: Option<&mut SectionCapture>,
        system_form: templates::SystemForm,
    ) -> Result<RequestCount, Error> {
        if request.messages.is_empty() && request.system.is_none() {
            return Err(Error::Invalid(
                "request requires at least one message or system prompt".into(),
            ));
        }
        if self.model().task == "embedding" {
            return embedding::count(self, request, capture);
        }
        if self.model().task == "reranking" {
            return Err(Error::Unsupported(
                "use rerank_pair(query, document) for a reranking checkpoint".into(),
            ));
        }
        if self.model().task == "decision" {
            return Err(Error::Unsupported(
                "decision checkpoints require the serialized scoring input as raw text".into(),
            ));
        }
        if self.model().task == "image_to_text" {
            return Err(Error::Unsupported(
                "count the document image and the serialized task prompt separately".into(),
            ));
        }
        if self.model().backend == Backend::Claude {
            return anthropic::count_canonical(self, request, need_text_split, capture);
        }
        if let Some(result) = templates::count_open_weight_canonical(
            self,
            request,
            need_text_split,
            system_form,
            capture.as_deref_mut(),
        ) {
            return result;
        }
        if self.model().provider == "google" {
            return gemini::count_canonical(self, request, capture);
        }
        if self.model().provider == "openai"
            || matches!(
                self.model().backend,
                Backend::O200kBase | Backend::Cl100kBase | Backend::MeasuredO200k
            )
        {
            return openai::count_canonical(self, request, capture);
        }
        // Generic ChatML-style fallback for models without a custom multi-turn template.
        let mut breakdown = CountBreakdown::default();
        let mut warnings = vec!["generic_chat_framing".into()];
        if let Some(cap) = capture.as_deref_mut() {
            cap.messages.reserve(request.messages.len());
            cap.message_extra_framing.reserve(request.messages.len());
            cap.additive_messages = true;
        }
        if let Some(system) = &request.system {
            add_tokens(&mut breakdown.framing, 4)?;
            let mut sys_bd = CountBreakdown::default();
            for part in system {
                count_part(self, part, &mut sys_bd, &mut warnings)?;
            }
            add_breakdown(&mut breakdown, &sys_bd)?;
            if let Some(cap) = capture.as_deref_mut() {
                cap.system = Some(sys_bd);
            }
        }
        for msg in &request.messages {
            add_tokens(&mut breakdown.framing, 4)?;
            let mut msg_bd = CountBreakdown::default();
            if let Some(name) = &msg.name {
                add_tokens(&mut msg_bd.framing, 1)?;
                add_tokens(&mut msg_bd.framing, self.text_tokens(name)?)?;
            }
            if let Some(id) = &msg.tool_call_id {
                add_tokens(&mut msg_bd.framing, 1)?;
                add_tokens(&mut msg_bd.framing, self.text_tokens(id)?)?;
            }
            for part in &msg.content {
                count_part(self, part, &mut msg_bd, &mut warnings)?;
            }
            for call in &msg.tool_calls {
                add_tokens(&mut msg_bd.tools, 4)?;
                add_tokens(&mut msg_bd.tools, self.text_tokens(&call.name)?)?;
                add_tokens(&mut msg_bd.tools, self.text_tokens(&call.arguments)?)?;
            }
            if let Some(reasoning) = &msg.reasoning_content {
                add_tokens(&mut msg_bd.text, self.text_tokens(reasoning)?)?;
            }
            add_breakdown(&mut breakdown, &msg_bd)?;
            if let Some(cap) = capture.as_deref_mut() {
                cap.messages.push(msg_bd);
                cap.message_extra_framing.push(4);
            }
        }
        add_tokens(&mut breakdown.framing, 3)?; // assistant reply primer
        if !request.tools.is_empty() {
            let (tool_tok, weights) =
                openai::count_tool_definitions_with_weights(self, &request.tools)?;
            add_tokens(&mut breakdown.tools, tool_tok)?;
            if let Some(cap) = capture {
                cap.tool_weights = Some(weights);
            }
        }
        if let Some(schema) = &request.response_format {
            add_tokens(
                &mut breakdown.response_format,
                memoized_schema_tokens(self, schema)?,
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

pub(crate) fn add_breakdown(dst: &mut CountBreakdown, src: &CountBreakdown) -> Result<(), Error> {
    add_tokens(&mut dst.text, src.text)?;
    add_tokens(&mut dst.framing, src.framing)?;
    add_tokens(&mut dst.tools, src.tools)?;
    add_tokens(&mut dst.images, src.images)?;
    add_tokens(&mut dst.audio, src.audio)?;
    add_tokens(&mut dst.pdf, src.pdf)?;
    add_tokens(&mut dst.video, src.video)?;
    add_tokens(&mut dst.response_format, src.response_format)?;
    Ok(())
}
