//! Unified structured request accounting and provider payload adapters.
pub mod anthropic;
pub mod gemini;
pub mod openai;
pub mod profile;
pub mod templates;
pub mod trim;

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
use std::sync::{LazyLock, Mutex};

/// Bounded SHA-256-keyed memoization for expensive repeated tool definitions & schemas
/// across multi-turn `count_request` and `trim_request` calls.
pub(crate) fn memoized_count(
    counter: &Counter,
    kind: &str,
    payload: &[u8],
    compute: impl FnOnce() -> Result<u64, Error>,
) -> Result<u64, Error> {
    const MAX_ENTRIES: usize = 512;
    static CACHE: LazyLock<Mutex<FxHashMap<u128, u64>>> =
        LazyLock::new(|| Mutex::new(FxHashMap::default()));

    let mut hasher = Sha256::new();
    hasher.update(counter.text_method().as_bytes());
    hasher.update(b"\0");
    hasher.update(kind.as_bytes());
    hasher.update(b"\0");
    hasher.update(payload);
    let digest = hasher.finalize();
    let key = u128::from_le_bytes(digest[..16].try_into().unwrap());

    if let Ok(guard) = CACHE.lock()
        && let Some(&cached) = guard.get(&key)
    {
        return Ok(cached);
    }
    let value = compute()?;
    if let Ok(mut guard) = CACHE.lock() {
        if guard.len() >= MAX_ENTRIES {
            guard.clear();
        }
        guard.insert(key, value);
    }
    Ok(value)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Role {
    System,
    Developer,
    User,
    Assistant,
    Tool,
}

impl Role {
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

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ContentPart {
    Text {
        text: String,
    },
    ImageDimensions {
        width: u32,
        height: u32,
        #[serde(default)]
        detail: Detail,
    },
    ImageBytes {
        data: Vec<u8>,
        #[serde(default)]
        detail: Detail,
    },
    AudioFrames {
        frames: u64,
        sample_rate: u32,
    },
    WavBytes {
        data: Vec<u8>,
    },
    PdfBytes {
        data: Vec<u8>,
    },
    Video {
        duration_ms: u64,
        fps: Option<f64>,
        width: Option<u32>,
        height: Option<u32>,
        #[serde(default)]
        detail: Detail,
    },
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ToolCall {
    pub id: Option<String>,
    pub name: String,
    pub arguments: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ToolDefinition {
    pub name: String,
    pub description: Option<String>,
    pub parameters: Option<Value>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Message {
    pub role: Role,
    pub name: Option<String>,
    #[serde(default)]
    pub content: Vec<ContentPart>,
    #[serde(default)]
    pub tool_calls: Vec<ToolCall>,
    pub tool_call_id: Option<String>,
    pub reasoning_content: Option<String>,
}

impl Message {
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

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Request {
    pub system: Option<Vec<ContentPart>>,
    pub messages: Vec<Message>,
    #[serde(default)]
    pub tools: Vec<ToolDefinition>,
    pub response_format: Option<Value>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CountBreakdown {
    pub text: u64,
    pub framing: u64,
    pub tools: u64,
    pub response_format: u64,
    pub images: u64,
    pub audio: u64,
    pub pdf: u64,
    pub video: u64,
}

impl CountBreakdown {
    pub fn total(&self) -> u64 {
        self.text
            + self.framing
            + self.tools
            + self.response_format
            + self.images
            + self.audio
            + self.pdf
            + self.video
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RequestCount {
    pub total: u64,
    pub quality: Quality,
    pub method: String,
    pub breakdown: CountBreakdown,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<String>,
}

impl RequestCount {
    pub fn to_count(&self) -> crate::Count {
        crate::Count {
            tokens: self.total,
            quality: self.quality,
            method: self.method.clone(),
        }
    }
}

pub(crate) fn decode_data_uri(uri: &str) -> Result<Option<(&str, Vec<u8>)>, Error> {
    let Some(rest) = uri.strip_prefix("data:") else {
        return Ok(None);
    };
    let Some((header, payload)) = rest.split_once(',') else {
        return Err(Error::Invalid("malformed data URI".into()));
    };
    let Some(mime) = header.strip_suffix(";base64") else {
        return Err(Error::Unsupported(
            "only base64-encoded data URIs are supported offline".into(),
        ));
    };
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(payload.trim())
        .map_err(|e| Error::Invalid(format!("invalid base64 data URI: {e}")))?;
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
            breakdown.text += counter.text_tokens(text)?;
        }
        ContentPart::ImageDimensions {
            width,
            height,
            detail,
        } => {
            breakdown.images += counter.image(*width, *height, *detail)?.tokens;
        }
        ContentPart::ImageBytes { data, detail } => {
            #[cfg(feature = "image")]
            {
                breakdown.images += counter.image_bytes(data, *detail)?.tokens;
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
            breakdown.audio += counter
                .audio(*frames, *sample_rate, AudioDirection::Input)?
                .tokens;
        }
        ContentPart::WavBytes { data } => {
            #[cfg(feature = "wav")]
            {
                breakdown.audio += counter.wav_bytes(data, AudioDirection::Input)?.tokens;
            }
            #[cfg(not(feature = "wav"))]
            {
                let _ = data;
                return Err(Error::Unsupported(
                    "WAV byte inspection requires the `wav` feature".into(),
                ));
            }
        }
        ContentPart::PdfBytes { data } => {
            #[cfg(feature = "pdf")]
            {
                let pdf = counter.pdf_bytes(data)?;
                if let Some(ref extracted) = pdf.extracted_text
                    && extracted.tokens == 0
                    && pdf.pages > 0
                {
                    warnings.push(
                        "scanned PDF detected: no selectable text extracted (visual allowance only)"
                            .into(),
                    );
                }
                breakdown.pdf += pdf.tokens;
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
            breakdown.video += counter
                .video(*duration_ms, *fps, *width, *height, *detail)?
                .tokens;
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
            breakdown.framing += 4;
            for part in system {
                count_part(self, part, &mut breakdown, &mut warnings)?;
            }
        }
        for msg in &request.messages {
            breakdown.framing += 4;
            if let Some(name) = &msg.name {
                breakdown.framing += 1 + self.text_tokens(name)?;
            }
            for part in &msg.content {
                count_part(self, part, &mut breakdown, &mut warnings)?;
            }
            for call in &msg.tool_calls {
                breakdown.tools +=
                    4 + self.text_tokens(&call.name)? + self.text_tokens(&call.arguments)?;
            }
            if let Some(reasoning) = &msg.reasoning_content {
                breakdown.text += self.text_tokens(reasoning)?;
            }
        }
        breakdown.framing += 3; // assistant reply primer
        if !request.tools.is_empty() {
            breakdown.tools += openai::count_tool_definitions(self, &request.tools)?;
        }
        if let Some(schema) = &request.response_format {
            breakdown.response_format += self.text_tokens(&schema.to_string())?;
        }
        Ok(RequestCount {
            total: breakdown.total(),
            quality: Quality::Estimate,
            method: format!("request:generic_chat/{}", self.text_method()),
            breakdown,
            warnings,
        })
    }
}
