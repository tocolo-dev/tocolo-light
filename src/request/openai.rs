//! OpenAI Chat Completions and Responses API payload adapters.
mod direct;
mod pdf;

use crate::request::inline::{audio_format, check_audio, check_image, image_mime};
use crate::request::templates::SystemForm;
use crate::request::{
    ContentPart, CountBreakdown, Message, Request, RequestCount, Role, ToolCall, ToolDefinition,
    add_tokens, count_part, de_null_default, decode_base64_relaxed, decode_data_uri,
};
use crate::{Backend, Count, Counter, Detail, Error, Quality};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;

// Keep explicit switches that may change the rendered *input* (including false).
// Ignore unrelated sampling and transport parameters as before.
fn template_options<'de, D: serde::Deserializer<'de>>(
    d: D,
) -> Result<BTreeMap<String, Value>, D::Error> {
    let mut options = BTreeMap::<String, Value>::deserialize(d)?;
    for (key, value) in &options {
        if !value.is_null() {
            super::check_wire_field(key)?;
        }
    }
    options.retain(|key, value| is_template_option(key, value));
    Ok(options)
}

fn is_template_option(key: &str, value: &Value) -> bool {
    match key {
        "chat_template_kwargs" => {
            !value.is_null() && !value.as_object().is_some_and(|map| map.is_empty())
        }
        "documents" => !value.is_null() && !value.as_array().is_some_and(Vec::is_empty),
        "chat_template" | "thinking" | "reasoning" | "context_management" => !value.is_null(),
        "tool_choice" | "function_call" => !value.is_null() && value != "auto",
        "parallel_tool_calls" => value == false,
        // Jinja's default filter distinguishes explicit null from undefined.
        "add_generation_prompt"
        | "continue_final_message"
        | "enable_thinking"
        | "preserve_thinking"
        | "skip_think"
        | "skip_reasoning"
        | "force_reasoning"
        | "think_render_option"
        | "date_string"
        | "current_date"
        | "knowledge_cutoff"
        | "model_identity"
        | "platform_instruction_override"
        | "developer_instruction"
        | "convert_first_system_msg"
        | "skip_thinking"
        | "grounding"
        | "provider_system_prompt"
        | "default_system_prompt"
        | "thinking_mode"
        | "conversational_mode"
        | "reasoning_effort"
        | "add_vision_id"
        | "add_audio_id" => true,
        _ => false,
    }
}

fn account_for_options(mut count: RequestCount, options: &BTreeMap<String, Value>) -> RequestCount {
    if !options.is_empty() {
        count.quality = Quality::Estimate;
        count
            .warnings
            .push("chat_template_options_not_modeled".into());
    }
    count
}

/// OpenAI Chat Completions JSON request payload.
#[derive(Debug, Clone, Default, PartialEq, Eq, Deserialize, Serialize)]
pub struct ChatRequest {
    /// Optional model identifier echoed from the API payload.
    pub model: Option<String>,
    /// Ordered chat messages.
    pub messages: Vec<ChatMessage>,
    /// Optional function tool declarations.
    #[serde(default, deserialize_with = "de_null_default")]
    pub tools: Vec<FunctionTool>,
    /// Legacy OpenAI Chat Completions `functions` declarations.
    #[serde(default, deserialize_with = "de_null_default")]
    pub functions: Vec<FunctionDefinition>,
    /// Optional structured output / `response_format` schema.
    pub response_format: Option<Value>,
    /// Explicit template and reasoning controls. Counts use the default template and
    /// report an estimate with a warning when controls are present.
    #[serde(flatten, deserialize_with = "template_options")]
    pub template_options: BTreeMap<String, Value>,
}

/// One message in an OpenAI [`ChatRequest`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(try_from = "WireChatMessage")]
pub struct ChatMessage {
    /// Message role (`system`, `developer`, `user`, `assistant`, `tool`, or legacy `function`).
    pub role: String,
    /// Optional string or multimodal content array.
    pub content: Option<ChatContent>,
    /// Optional participant or tool name.
    pub name: Option<String>,
    /// Tool calls invoked by an assistant message.
    pub tool_calls: Vec<OpenAiToolCall>,
    /// Legacy OpenAI Chat Completions `function_call` invocation.
    pub function_call: Option<OpenAiFunctionCall>,
    /// Matching call ID for a `tool` role reply.
    pub tool_call_id: Option<String>,
    /// Optional assistant trace. Accept the `reasoning` spelling used by
    /// some Chat APIs. Supplying both keys is ambiguous and is rejected.
    pub reasoning_content: Option<String>,
}

// Validate provider-only fields in the original parse. This avoids a second
// JSON tree (including any large inline attachments) or a new required field
// on the public Rust struct.
#[derive(Deserialize)]
struct WireChatMessage {
    role: String,
    content: Option<ChatContent>,
    name: Option<String>,
    #[serde(default, deserialize_with = "de_null_default")]
    tool_calls: Vec<OpenAiToolCall>,
    function_call: Option<OpenAiFunctionCall>,
    tool_call_id: Option<String>,
    #[serde(alias = "reasoning")]
    reasoning_content: Option<String>,
    thinking: Option<serde::de::IgnoredAny>,
    audio: Option<serde::de::IgnoredAny>,
    refusal: Option<String>,
}

impl TryFrom<WireChatMessage> for ChatMessage {
    type Error = &'static str;

    fn try_from(mut wire: WireChatMessage) -> Result<Self, Self::Error> {
        // LiquidAI can render this as a trace but other checkpoints ignore
        // it. Silently dropping it or treating it as a global alias can both
        // change a prompt that would otherwise have exact quality.
        if wire.thinking.is_some() {
            return Err(
                "message-level thinking is ambiguous in Chat. Use reasoning_content for an assistant trace or count the rendered prompt",
            );
        }
        if wire.audio.is_some() {
            return Err("prior Chat audio is stored remotely and cannot be counted offline");
        }
        if let Some(refusal) = wire.refusal {
            if wire.role != "assistant" {
                return Err("only an assistant message can carry a refusal");
            }
            let mut parts = match wire.content {
                Some(ChatContent::Text(text)) => vec![ChatPart::Text { text }],
                Some(ChatContent::Parts(parts)) => parts,
                None => Vec::new(),
            };
            parts.push(ChatPart::Refusal { refusal });
            wire.content = Some(ChatContent::Parts(parts));
        }
        Ok(Self {
            role: wire.role,
            content: wire.content,
            name: wire.name,
            tool_calls: wire.tool_calls,
            function_call: wire.function_call,
            tool_call_id: wire.tool_call_id,
            reasoning_content: wire.reasoning_content,
        })
    }
}

/// Content field of a [`ChatMessage`] (plain text or multimodal parts).
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
#[serde(untagged)]
pub enum ChatContent {
    /// Plain text content.
    Text(String),
    /// Sequence of typed content parts.
    Parts(Vec<ChatPart>),
}

/// One typed multimodal content part in an OpenAI [`ChatMessage`].
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ChatPart {
    /// Plain text block.
    Text {
        /// Text content.
        text: String,
    },
    /// Base64 data-URI image block.
    ImageUrl {
        /// Image URL payload.
        image_url: ImageUrl,
    },
    /// Inline base64 audio block.
    InputAudio {
        /// Audio payload.
        input_audio: InputAudio,
    },
    /// Inline file attachment block (`{"type": "file", "file": {...}}`).
    File {
        /// Inline file payload.
        file: ChatFile,
    },
    /// Model refusal text block (`{"type": "refusal", "refusal": "..."}`).
    Refusal {
        /// Refusal text content.
        refusal: String,
    },
}

/// OpenAI Chat Completions inline file payload.
#[derive(Debug, Clone, Default, PartialEq, Eq, Deserialize, Serialize)]
pub struct ChatFile {
    /// Base64 data URI or raw base64 document payload.
    #[serde(default)]
    pub file_data: Option<String>,
    /// Optional server-side file identifier (not fetchable offline).
    #[serde(default)]
    pub file_id: Option<String>,
    /// Optional original filename.
    #[serde(default)]
    pub filename: Option<String>,
}

/// OpenAI `image_url` payload (offline counting requires a base64 `data:` URI).
#[derive(Debug, Clone, Default, PartialEq, Eq, Deserialize, Serialize)]
pub struct ImageUrl {
    /// Base64 `data:` URI containing the encoded image.
    pub url: String,
    /// Detail tier (`auto`, `low`, `high`, or `original`).
    #[serde(default)]
    pub detail: Detail,
}

/// OpenAI `input_audio` payload.
#[derive(Debug, Clone, Default, PartialEq, Eq, Deserialize, Serialize)]
pub struct InputAudio {
    /// Base64-encoded audio data.
    pub data: String,
    /// Audio container format (e.g. `"wav"`, `"mp3"`, `"flac"`).
    pub format: String,
}

/// OpenAI assistant tool-call entry.
#[derive(Debug, Clone, Default, PartialEq, Eq, Deserialize, Serialize)]
pub struct OpenAiToolCall {
    /// Optional call identifier.
    pub id: Option<String>,
    /// Tool type (typically `"function"`).
    #[serde(rename = "type")]
    pub kind: Option<String>,
    /// Function call name and JSON arguments.
    pub function: OpenAiFunctionCall,
}

/// Function name and JSON arguments inside an [`OpenAiToolCall`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Deserialize, Serialize)]
pub struct OpenAiFunctionCall {
    /// Invoked function name.
    pub name: String,
    /// Serialized JSON arguments string.
    pub arguments: String,
}

/// OpenAI function tool wrapper (`{"type": "function", "function": ...}`).
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum FunctionTool {
    /// Function declaration tool.
    Function {
        /// Function schema definition.
        function: FunctionDefinition,
    },
}

/// OpenAI function tool declaration.
#[derive(Debug, Clone, Default, PartialEq, Eq, Deserialize, Serialize)]
pub struct FunctionDefinition {
    /// Function name.
    pub name: String,
    /// Optional description.
    #[serde(default)]
    pub description: Option<String>,
    /// Optional JSON Schema parameters object.
    #[serde(default)]
    pub parameters: Option<Value>,
}

/// OpenAI Responses API JSON request payload.
#[derive(Debug, Clone, Default, PartialEq, Eq, Deserialize, Serialize)]
pub struct ResponsesRequest {
    /// Optional model identifier echoed from the API payload.
    pub model: Option<String>,
    /// Optional top-level system/developer instructions.
    pub instructions: Option<String>,
    /// Plain string or structured item list input.
    pub input: ResponsesInput,
    /// Optional tool declarations.
    #[serde(default, deserialize_with = "de_null_default")]
    pub tools: Vec<Value>,
    /// Optional structured text output configuration.
    pub text: Option<ResponsesTextConfig>,
    /// Optional server-side previous response ID (unsupported offline).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub previous_response_id: Option<String>,
    /// Optional server-side conversation ID or reference object (unsupported offline).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub conversation: Option<Value>,
    /// Optional server-side stored prompt template reference (unsupported offline).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt: Option<Value>,
    /// Explicit template and reasoning controls, as in [`ChatRequest::template_options`].
    #[serde(flatten, deserialize_with = "template_options")]
    pub template_options: BTreeMap<String, Value>,
}

/// Input field of an OpenAI [`ResponsesRequest`].
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
#[serde(untagged)]
pub enum ResponsesInput {
    /// Plain text input string.
    Text(String),
    /// Structured list of messages and tool call/output items.
    Items(Vec<ResponsesItem>),
}

impl Default for ResponsesInput {
    fn default() -> Self {
        Self::Text(String::new())
    }
}

/// Output payload of a [`ResponsesItem::FunctionCallOutput`].
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(untagged)]
pub enum ResponsesToolOutput {
    /// Serialized tool output text.
    Text(String),
    /// Structured multimodal content parts returned by a tool.
    Parts(Vec<ResponsesPart>),
    /// Arbitrary structured JSON output value.
    Json(Value),
}

impl<'de> Deserialize<'de> for ResponsesToolOutput {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let value = Value::deserialize(deserializer)?;
        match value {
            Value::String(s) => Ok(Self::Text(s)),
            Value::Array(arr) => {
                // If any element carries a known `ResponsesPart` tag, deserialize strictly as
                // typed parts so malformed multimodal payloads error instead of falling through
                // to raw JSON/base64 text tokenization.
                let looks_like_parts = !arr.is_empty()
                    && arr.iter().any(|el| {
                        el.as_object()
                            .and_then(|o| o.get("type"))
                            .and_then(Value::as_str)
                            .is_some_and(|t| {
                                matches!(
                                    t,
                                    "input_text"
                                        | "output_text"
                                        | "refusal"
                                        | "input_image"
                                        | "input_audio"
                                        | "input_video_reference"
                                        | "input_file"
                                )
                            })
                    });
                if arr.is_empty() {
                    Ok(Self::Parts(Vec::new()))
                } else if looks_like_parts {
                    serde_json::from_value::<Vec<ResponsesPart>>(Value::Array(arr))
                        .map(Self::Parts)
                        .map_err(serde::de::Error::custom)
                } else {
                    Ok(Self::Json(Value::Array(arr)))
                }
            }
            other => Ok(Self::Json(other)),
        }
    }
}

/// One item in [`ResponsesInput::Items`].
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
#[serde(untagged)]
pub enum ResponsesItem {
    /// Message item with `role` and `content`.
    Message {
        /// Message role.
        role: String,
        /// String or typed parts content.
        content: ResponsesContent,
    },
    /// Model function-call item.
    FunctionCall {
        /// Item type (`"function_call"`).
        #[serde(rename = "type")]
        kind: String,
        /// Function name.
        name: String,
        /// Serialized JSON arguments string.
        arguments: String,
        /// Optional call identifier.
        call_id: Option<String>,
    },
    /// Function-call output item.
    FunctionCallOutput {
        /// Item type (`"function_call_output"`).
        #[serde(rename = "type")]
        kind: String,
        /// Serialized tool output text or structured parts.
        output: ResponsesToolOutput,
        /// Optional call identifier.
        call_id: Option<String>,
    },
}

/// Content field of a [`ResponsesItem::Message`].
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
#[serde(untagged)]
pub enum ResponsesContent {
    /// Plain text content.
    Text(String),
    /// Sequence of typed response content parts.
    Parts(Vec<ResponsesPart>),
}

/// One typed content part in a Responses API message.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ResponsesPart {
    /// User/system input text part.
    InputText {
        /// Text content.
        text: String,
    },
    /// Assistant output text part.
    OutputText {
        /// Text content.
        text: String,
    },
    /// Model refusal text part.
    Refusal {
        /// Refusal text content.
        refusal: String,
    },
    /// Inline base64 image part.
    #[serde(deserialize_with = "input_image_fields")]
    InputImage {
        /// Base64 `data:` URI.
        image_url: Option<String>,
        /// Image detail tier.
        #[serde(default)]
        detail: Detail,
    },
    /// Inline recording. Remote audio references require provider access.
    InputAudio {
        /// Base64 audio data URL.
        audio_url: Option<String>,
        /// Remote audio cannot be counted offline.
        #[serde(skip_serializing_if = "Option::is_none")]
        file_id: Option<String>,
    },
    /// A video reference leaves the actual reads up to the model.
    InputVideoReference {
        /// Provider or client side execution.
        execution: Option<String>,
        /// Provider file for server execution.
        #[serde(skip_serializing_if = "Option::is_none")]
        file_id: Option<String>,
        /// Client-side video identifier.
        #[serde(skip_serializing_if = "Option::is_none")]
        video_id: Option<String>,
    },
    /// Inline base64 file part (PDF, text, image, or audio).
    #[serde(deserialize_with = "input_file_fields")]
    InputFile {
        /// Base64 `data:` URI or raw base64 document payload.
        file_data: Option<String>,
        /// Optional remote file URL (unsupported offline).
        #[serde(default)]
        file_url: Option<String>,
        /// Optional original filename used as a format hint for raw base64 payloads.
        #[serde(default)]
        filename: Option<String>,
        /// Responses PDF detail. Omitted on the wire for model-default processing.
        #[serde(default, skip_serializing_if = "default_file_detail")]
        detail: Detail,
    },
}

fn default_file_detail(detail: &Detail) -> bool {
    *detail == Detail::Auto
}

// The public variants predate file_id. Check it before deserialization
// discards unknown fields, so an inline payload cannot hide a remote input.
fn input_image_fields<'de, D: serde::Deserializer<'de>>(
    d: D,
) -> Result<(Option<String>, Detail), D::Error> {
    #[derive(Deserialize)]
    struct Fields {
        image_url: Option<String>,
        #[serde(default)]
        detail: Detail,
        file_id: Option<serde::de::IgnoredAny>,
    }
    let fields = Fields::deserialize(d)?;
    if fields.file_id.is_some() && fields.image_url.is_some() {
        return Err(serde::de::Error::custom("ambiguous input_image source"));
    }
    Ok((fields.image_url, fields.detail))
}

type FileFields = (Option<String>, Option<String>, Option<String>, Detail);

fn input_file_fields<'de, D: serde::Deserializer<'de>>(d: D) -> Result<FileFields, D::Error> {
    #[derive(Deserialize)]
    struct Fields {
        file_data: Option<String>,
        file_url: Option<String>,
        filename: Option<String>,
        file_id: Option<serde::de::IgnoredAny>,
        #[serde(default)]
        detail: Detail,
    }
    let f = Fields::deserialize(d)?;
    if f.file_id.is_some() && (f.file_data.is_some() || f.file_url.is_some()) {
        return Err(serde::de::Error::custom("ambiguous input_file source"));
    }
    if !matches!(f.detail, Detail::Auto | Detail::Low | Detail::High) {
        return Err(serde::de::Error::custom("invalid input_file detail"));
    }
    Ok((f.file_data, f.file_url, f.filename, f.detail))
}

/// Structured text output configuration inside [`ResponsesRequest`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Deserialize, Serialize)]
pub struct ResponsesTextConfig {
    /// Optional structured output format schema.
    pub format: Option<Value>,
}

fn parse_role(role: &str) -> Result<Role, Error> {
    match role {
        "system" => Ok(Role::System),
        "developer" => Ok(Role::Developer),
        "user" => Ok(Role::User),
        "assistant" => Ok(Role::Assistant),
        "tool" | "function" => Ok(Role::Tool),
        other => Err(Error::Invalid(format!("unknown chat role {other}"))),
    }
}

fn decode_inline_file(
    file_data: Option<&str>,
    filename: Option<&str>,
    label: &str,
) -> Result<ContentPart, Error> {
    let raw = file_data
        .ok_or_else(|| Error::Unsupported(format!("{label} requires inline file_data offline")))?;
    let trimmed = raw.trim();
    if trimmed.len() >= 7
        && (trimmed.as_bytes()[..7].eq_ignore_ascii_case(b"http://")
            || (trimmed.len() >= 8 && trimmed.as_bytes()[..8].eq_ignore_ascii_case(b"https://")))
    {
        return Err(Error::Unsupported(
            "remote file URLs cannot be fetched offline; supply a base64 data URI".into(),
        ));
    }
    match decode_data_uri(trimmed)? {
        Some((mime, b)) if mime.starts_with("text/") || mime == "application/json" => {
            let text = String::from_utf8(b)
                .map_err(|e| Error::Invalid(format!("non-UTF-8 text file_data: {e}")))?;
            Ok(ContentPart::Text { text })
        }
        Some((mime, data)) if mime.starts_with("image/") => {
            check_image(&mime, &data)?;
            Ok(ContentPart::ImageBytes {
                data,
                detail: Detail::Auto,
            })
        }
        Some((mime, data)) if mime.starts_with("audio/") => {
            check_audio(&mime[6..], &data)?;
            Ok(ContentPart::AudioBytes { data })
        }
        Some((mime, b)) if mime == "application/pdf" || mime.is_empty() => {
            Ok(ContentPart::PdfBytes { data: b })
        }
        Some((mime, _)) => Err(Error::Unsupported(format!(
            "unsupported inline file MIME type {mime}"
        ))),
        None => {
            let b = decode_base64_relaxed(trimmed)?;
            let ext = filename
                .and_then(|name| name.rsplit_once('.'))
                .map(|(_, e)| e.to_ascii_lowercase());
            if b.starts_with(b"%PDF-") || ext.as_deref() == Some("pdf") {
                return Ok(ContentPart::PdfBytes { data: b });
            }
            if image_mime(&b).is_some()
                || matches!(
                    ext.as_deref(),
                    Some("png" | "jpg" | "jpeg" | "gif" | "webp")
                )
            {
                return Ok(ContentPart::ImageBytes {
                    data: b,
                    detail: Detail::Auto,
                });
            }
            if audio_format(&b).is_some()
                || matches!(
                    ext.as_deref(),
                    Some("wav" | "mp3" | "flac" | "ogg" | "opus")
                )
            {
                return Ok(ContentPart::AudioBytes { data: b });
            }
            if matches!(
                ext.as_deref(),
                Some(
                    "txt"
                        | "md"
                        | "csv"
                        | "json"
                        | "xml"
                        | "html"
                        | "htm"
                        | "yaml"
                        | "yml"
                        | "toml"
                        | "py"
                        | "rs"
                        | "js"
                        | "ts"
                )
            ) {
                let text = String::from_utf8(b)
                    .map_err(|e| Error::Invalid(format!("non-UTF-8 text file_data: {e}")))?;
                return Ok(ContentPart::Text { text });
            }
            if let Some(other_ext) = ext {
                return Err(Error::Unsupported(format!(
                    "unsupported inline file extension .{other_ext}"
                )));
            }
            Ok(ContentPart::PdfBytes { data: b })
        }
    }
}

impl ChatRequest {
    #[cfg(feature = "cli")]
    #[doc(hidden)]
    pub fn has_chat_only_template_options(payload: &Value) -> bool {
        // Anthropic Messages also accepts thinking, context management and
        // an object-valued tool choice.
        payload.as_object().is_some_and(|fields| {
            fields.iter().any(|(key, value)| {
                !matches!(key.as_str(), "thinking" | "context_management")
                    && !(key == "tool_choice" && value.is_object())
                    && is_template_option(key, value)
            })
        })
    }

    fn system_form(&self) -> SystemForm {
        if matches!(
            self.messages.first().and_then(|m| m.content.as_ref()),
            Some(ChatContent::Parts(_))
        ) {
            SystemForm::Parts
        } else {
            SystemForm::Canonical
        }
    }

    /// Convert this OpenAI Chat Completions payload into a canonical [`Request`].
    /// This drops template options and the original text shape. Use [`Counter::chat_detailed`]
    /// to retain the corresponding fidelity warnings.
    pub fn to_canonical(&self) -> Result<Request, Error> {
        chat_to_canonical(self)
    }
}

fn chat_to_canonical(request: &ChatRequest) -> Result<Request, Error> {
    let mut messages = Vec::with_capacity(request.messages.len());
    for m in &request.messages {
        let role = parse_role(&m.role)?;
        let mut content = Vec::new();
        match &m.content {
            Some(ChatContent::Text(s)) => content.push(ContentPart::Text { text: s.clone() }),
            Some(ChatContent::Parts(parts)) => {
                for p in parts {
                    match p {
                        ChatPart::Text { text } => {
                            content.push(ContentPart::Text { text: text.clone() });
                        }
                        ChatPart::Refusal { refusal } => {
                            content.push(ContentPart::Text {
                                text: refusal.clone(),
                            });
                        }
                        ChatPart::ImageUrl { image_url } => {
                            content.push(ContentPart::ImageBytes {
                                data: inline_media(Some(&image_url.url), "image/")?,
                                detail: image_url.detail,
                            });
                        }
                        ChatPart::InputAudio { input_audio } => {
                            let bytes = decode_base64_relaxed(&input_audio.data)?;
                            let fmt = input_audio.format.trim().to_ascii_lowercase();
                            check_audio(&fmt, &bytes)?;
                            content.push(ContentPart::AudioBytes { data: bytes });
                        }
                        ChatPart::File { file } => {
                            if file.file_id.is_some() {
                                return Err(Error::Unsupported(
                                    "remote chat files cannot be counted offline".into(),
                                ));
                            }
                            content.push(decode_inline_file(
                                file.file_data.as_deref(),
                                file.filename.as_deref(),
                                "chat file part",
                            )?);
                        }
                    }
                }
            }
            None if role == Role::Assistant
                && (!m.tool_calls.is_empty()
                    || m.function_call.is_some()
                    || m.reasoning_content.is_some()) => {}
            None => {
                return Err(Error::Invalid(format!(
                    "missing content for {role} message"
                )));
            }
        }
        let mut tool_calls: Vec<ToolCall> = m
            .tool_calls
            .iter()
            .map(|c| ToolCall {
                id: c.id.clone(),
                name: c.function.name.clone(),
                arguments: c.function.arguments.clone(),
            })
            .collect();
        if let Some(fc) = &m.function_call {
            tool_calls.push(ToolCall {
                id: None,
                name: fc.name.clone(),
                arguments: fc.arguments.clone(),
            });
        }
        messages.push(Message {
            role,
            name: m.name.clone(),
            content,
            tool_calls,
            tool_call_id: m.tool_call_id.clone(),
            reasoning_content: m.reasoning_content.clone(),
        });
    }
    let mut tools: Vec<ToolDefinition> = request
        .tools
        .iter()
        .map(|FunctionTool::Function { function }| ToolDefinition {
            name: function.name.clone(),
            description: function.description.clone(),
            parameters: function.parameters.clone(),
        })
        .collect();
    for function in &request.functions {
        tools.push(ToolDefinition {
            name: function.name.clone(),
            description: function.description.clone(),
            parameters: function.parameters.clone(),
        });
    }
    Ok(Request {
        system: None,
        messages,
        tools,
        response_format: request.response_format.clone(),
    })
}

/// Count function/tool definitions using OpenAI Cookbook TypeScript-style schema rules
/// for flat object schemas, extended recursively to nested objects/arrays/unions.
/// Count the marginal body tokens of a single OpenAI tool definition (excluding the shared
/// 12-token tools-namespace header counted once per request).
pub(crate) fn count_single_tool_body(
    counter: &Counter,
    tool: &ToolDefinition,
) -> Result<u64, Error> {
    let desc = tool
        .description
        .as_deref()
        .unwrap_or("")
        .strip_suffix('.')
        .unwrap_or_else(|| tool.description.as_deref().unwrap_or(""));
    let mut n = 7u64;
    add_tokens(
        &mut n,
        counter.text_tokens(&format!("{}:{desc}", tool.name))?,
    )?;
    if let Some(params) = &tool.parameters {
        add_tokens(&mut n, count_schema_object(counter, params, true)?)?;
    }
    Ok(n)
}

pub(crate) fn count_tool_definitions_with_weights(
    counter: &Counter,
    tools: &[ToolDefinition],
) -> Result<(u64, Vec<u64>), Error> {
    if tools.is_empty() {
        return Ok((0, Vec::new()));
    }
    crate::request::memoized_count_with_weights(counter, "openai_tools_w", tools, || {
        let mut n = 12u64;
        let mut weights = Vec::with_capacity(tools.len());
        for tool in tools {
            let w = count_single_tool_body(counter, tool)?;
            add_tokens(&mut n, w)?;
            weights.push(w);
        }
        Ok((n, weights))
    })
}

pub(crate) fn count_tool_definitions(
    counter: &Counter,
    tools: &[ToolDefinition],
) -> Result<u64, Error> {
    Ok(count_tool_definitions_with_weights(counter, tools)?.0)
}

fn schema_primary_type(obj: &serde_json::Map<String, Value>) -> &str {
    match obj.get("type") {
        Some(Value::String(s)) => s.as_str(),
        Some(Value::Array(arr)) => arr
            .iter()
            .filter_map(Value::as_str)
            .find(|&t| t != "null")
            .unwrap_or("null"),
        _ => "any",
    }
}

fn count_schema_object(counter: &Counter, schema: &Value, top_level: bool) -> Result<u64, Error> {
    let Some(obj) = schema.as_object() else {
        return counter.text_tokens(&schema.to_string());
    };
    if top_level && schema_primary_type(obj) != "object" {
        if let Some(kind_val) = obj.get("type")
            && !kind_val.is_null()
        {
            return Err(Error::Invalid(format!(
                "expected an object tool parameter schema, got {kind_val}"
            )));
        }
        return counter.text_tokens(&schema.to_string());
    }
    let props = obj.get("properties").and_then(Value::as_object);
    if let Some(req) = obj.get("required").and_then(Value::as_array) {
        let has_undeclared = match props {
            Some(props_map) => req
                .iter()
                .filter_map(Value::as_str)
                .any(|k| !props_map.contains_key(k)),
            None => req.iter().any(|v| v.as_str().is_some()),
        };
        if has_undeclared {
            return Err(Error::Invalid(
                "expected an object schema with declared required properties".into(),
            ));
        }
    }
    let mut n = 0u64;
    if let Some(props_map) = props
        && !props_map.is_empty()
    {
        add_tokens(&mut n, 3)?;
        for (name, prop) in props_map {
            add_tokens(&mut n, count_schema_property(counter, name, prop)?)?;
        }
    }
    if let Some(ap) = obj.get("additionalProperties").filter(|v| v.is_object()) {
        add_tokens(&mut n, 3)?;
        add_tokens(
            &mut n,
            count_schema_property(counter, "additionalProperties", ap)?,
        )?;
    }
    for defs_key in ["$defs", "definitions"] {
        if let Some(defs) = obj.get(defs_key).and_then(Value::as_object) {
            for (def_name, def_schema) in defs {
                add_tokens(&mut n, 3)?;
                add_tokens(
                    &mut n,
                    count_schema_property(counter, def_name, def_schema)?,
                )?;
            }
        }
    }
    for key in ["anyOf", "oneOf", "allOf"] {
        if let Some(variants) = obj.get(key).and_then(Value::as_array) {
            add_tokens(&mut n, 3)?;
            for v in variants {
                add_tokens(&mut n, counter.text_tokens(&v.to_string())?)?;
            }
        }
    }
    Ok(n)
}

fn count_schema_property(counter: &Counter, name: &str, prop: &Value) -> Result<u64, Error> {
    let Some(obj) = prop.as_object() else {
        return counter.text_tokens(&format!("{name}:{prop}"));
    };
    let kind = schema_primary_type(obj);
    let desc = obj
        .get("description")
        .and_then(Value::as_str)
        .unwrap_or("")
        .strip_suffix('.')
        .unwrap_or_else(|| obj.get("description").and_then(Value::as_str).unwrap_or(""));

    let mut n = counter.text_tokens(&format!("{name}:{kind}:{desc}"))?;
    if let Some(values) = obj.get("enum").and_then(Value::as_array) {
        if values.is_empty() {
            return Err(Error::Invalid("expected a nonempty enum".into()));
        }
        for v in values {
            let s = match v.as_str() {
                Some(s) => s.to_owned(),
                None => v.to_string(),
            };
            add_tokens(&mut n, 3)?;
            add_tokens(&mut n, counter.text_tokens(&s)?)?;
        }
    } else if kind == "object" {
        add_tokens(&mut n, 3)?;
        add_tokens(&mut n, count_schema_object(counter, prop, false)?)?;
    } else if kind == "array" {
        add_tokens(&mut n, 3)?;
        if let Some(items) = obj.get("items") {
            add_tokens(&mut n, count_schema_property(counter, "item", items)?)?;
        }
    } else {
        let mut had_combinator = false;
        for key in ["anyOf", "oneOf", "allOf"] {
            if let Some(variants) = obj.get(key).and_then(Value::as_array) {
                had_combinator = true;
                add_tokens(&mut n, 3)?;
                for v in variants {
                    add_tokens(&mut n, counter.text_tokens(&v.to_string())?)?;
                }
            }
        }
        if !had_combinator {
            add_tokens(&mut n, 3)?;
        }
    }
    Ok(n)
}

pub(crate) fn count_canonical(
    counter: &Counter,
    request: &Request,
    capture: Option<&mut crate::request::SectionCapture>,
) -> Result<RequestCount, Error> {
    count_with_frame(counter, request, capture, None, &[])
}

fn count_with_frame(
    counter: &Counter,
    request: &Request,
    mut capture: Option<&mut crate::request::SectionCapture>,
    frame: Option<direct::Frame>,
    file_details: &[Detail],
) -> Result<RequestCount, Error> {
    let mut file_details = file_details.iter();
    let mut breakdown = CountBreakdown::default();
    let mut warnings = Vec::new();
    if counter.model.uses_harmony() {
        warnings.push("harmony_framing_not_modeled".into());
    }
    // The direct estimates use a two-token primer and six tokens for
    // assistant text. Keep the Cookbook framing for all other shapes.
    let tool_frame = frame.as_ref().and_then(|f| f.tool.as_ref());
    add_tokens(&mut breakdown.framing, if frame.is_some() { 2 } else { 3 })?;
    let mut role_cache = [None::<u64>; 5];
    let mut role_tokens = |role: Role| -> Result<u64, Error> {
        let idx = match role {
            Role::System => 0,
            Role::Developer => 1,
            Role::User => 2,
            Role::Assistant => 3,
            Role::Tool => 4,
        };
        if let Some(t) = role_cache[idx] {
            return Ok(t);
        }
        let t = counter.text_tokens(role.as_str())?;
        role_cache[idx] = Some(t);
        Ok(t)
    };
    if let Some(cap) = capture.as_deref_mut() {
        cap.messages.reserve(request.messages.len());
        cap.message_extra_framing.reserve(request.messages.len());
        cap.additive_messages = true;
    }

    if let Some(system) = &request.system {
        add_tokens(&mut breakdown.framing, 3)?;
        add_tokens(&mut breakdown.framing, role_tokens(Role::System)?)?;
        let mut sys_bd = CountBreakdown::default();
        for part in system {
            count_part(counter, part, &mut sys_bd, &mut warnings)?;
        }
        crate::request::add_breakdown(&mut breakdown, &sys_bd)?;
        if let Some(cap) = capture.as_deref_mut() {
            cap.system = Some(sys_bd);
        }
    }
    for msg in &request.messages {
        let mut msg_frame = 3u64.saturating_add(role_tokens(msg.role)?);
        if frame.is_some() && msg.role == Role::Assistant && msg.tool_calls.is_empty() {
            add_tokens(&mut msg_frame, 2)?;
        }
        add_tokens(&mut breakdown.framing, msg_frame)?;
        let mut msg_bd = CountBreakdown::default();
        if let Some(name) = &msg.name {
            add_tokens(&mut msg_bd.framing, 1)?;
            add_tokens(&mut msg_bd.framing, counter.text_tokens(name)?)?;
        }
        if let Some(id) = &msg.tool_call_id
            && frame.is_none()
        {
            add_tokens(&mut msg_bd.framing, 1)?;
            add_tokens(&mut msg_bd.framing, counter.text_tokens(id)?)?;
        }
        if frame.is_some()
            && msg.content.len() > 1
            && let Some(text) = msg
                .content
                .iter()
                .map(|p| match p {
                    ContentPart::Text { text } => Some(text.as_str()),
                    _ => None,
                })
                .collect::<Option<String>>()
        {
            msg_bd.text = counter.text_tokens(&text)?;
        } else {
            for part in &msg.content {
                if let ContentPart::PdfBytes { data } = part
                    && let Some(&detail) = file_details.next()
                {
                    pdf::count(counter, data, detail, &mut msg_bd, &mut warnings)?;
                } else {
                    count_part(counter, part, &mut msg_bd, &mut warnings)?;
                }
            }
        }
        for call in &msg.tool_calls {
            if let Some(direct::ToolFrame::Function { chat, .. }) = tool_frame {
                // Each adjacent call/result pair already has two four-token
                // message frames. Both ends carry the qualified function name.
                let qualified = counter.text_tokens(&format!("functions.{}", call.name))?;
                add_tokens(&mut msg_bd.tools, if *chat { 9 } else { 10 })?;
                add_tokens(&mut msg_bd.tools, qualified)?;
                add_tokens(&mut msg_bd.tools, qualified)?;
            } else {
                add_tokens(&mut msg_bd.tools, 4)?;
                add_tokens(&mut msg_bd.tools, counter.text_tokens(&call.name)?)?;
                if let Some(id) = &call.id {
                    add_tokens(&mut msg_bd.tools, counter.text_tokens(id)?)?;
                }
            }
            add_tokens(&mut msg_bd.tools, counter.text_tokens(&call.arguments)?)?;
        }
        if let Some(reasoning) = &msg.reasoning_content {
            add_tokens(&mut msg_bd.text, counter.text_tokens(reasoning)?)?;
        }
        crate::request::add_breakdown(&mut breakdown, &msg_bd)?;
        if let Some(cap) = capture.as_deref_mut() {
            cap.messages.push(msg_bd);
            cap.message_extra_framing.push(msg_frame);
        }
    }
    if !request.tools.is_empty() {
        let (tool_tok, weights) = match tool_frame {
            Some(direct::ToolFrame::Function {
                declaration: Some(declaration),
                chat,
            }) => {
                let body = counter.text_tokens(declaration)?;
                let mut tokens = body;
                add_tokens(&mut tokens, if *chat { 91 } else { 9 })?;
                (tokens, vec![body])
            }
            Some(direct::ToolFrame::Computer) => {
                // The computer section is appended after all client functions.
                let (_, functions) = request.tools.split_last().expect("nonempty tools");
                let (mut tokens, mut weights) =
                    count_tool_definitions_with_weights(counter, functions)?;
                add_tokens(&mut tokens, 811)?;
                weights.push(811);
                (tokens, weights)
            }
            _ => count_tool_definitions_with_weights(counter, &request.tools)?,
        };
        add_tokens(&mut breakdown.tools, tool_tok)?;
        if let Some(cap) = capture {
            cap.tool_weights = Some(weights);
        }
    }
    if let Some(schema) = &request.response_format {
        if let Some((name, body)) = frame.as_ref().and_then(|f| f.schema.as_ref()) {
            breakdown.response_format = 6;
            add_tokens(&mut breakdown.response_format, counter.text_tokens(name)?)?;
            add_tokens(&mut breakdown.response_format, counter.text_tokens(body)?)?;
        } else {
            breakdown.response_format = crate::request::memoized_schema_tokens(counter, schema)?;
        }
    }
    let method = match counter.model().id.as_str() {
        "gpt-4o" | "gpt-4o-mini" | "gpt-4o-2024-08-06" => {
            "openai_chat_completions/cookbook_gpt4o".into()
        }
        _ => format!("openai_chat_completions/{}", counter.text_method()),
    };
    Ok(RequestCount {
        total: breakdown.checked_total()?,
        quality: Quality::Estimate,
        method,
        breakdown,
        cached_input_tokens: None,
        warnings,
    })
}

fn inline_media(url: Option<&str>, family: &str) -> Result<Vec<u8>, Error> {
    let (mime, bytes) = decode_data_uri(url.unwrap_or_default())?.ok_or_else(|| {
        Error::Unsupported(format!(
            "supply an inline {family} data URL for offline counting"
        ))
    })?;
    if family == "image/" {
        check_image(&mime, &bytes)?;
    } else {
        let format = mime
            .strip_prefix("audio/")
            .ok_or_else(|| Error::Invalid("expected an inline audio media type".into()))?;
        check_audio(format, &bytes)?;
    }
    Ok(bytes)
}

// The Responses protocol wraps a completed client read in an object with
// image frames and an optional recording. Charge only returned media.
// https://developers.openai.com/api/docs/guides/tools-video-understanding
fn video_read_parts(output: &ResponsesToolOutput) -> Result<Vec<ContentPart>, Error> {
    // The client can return an explanation if the media is unavailable.
    if let ResponsesToolOutput::Text(text) = output
        && !text.is_empty()
    {
        return Ok(vec![ContentPart::Text { text: text.clone() }]);
    }
    let ResponsesToolOutput::Json(Value::Object(data)) = output else {
        return Err(Error::Invalid("expected a video read output object".into()));
    };
    let mut parts = Vec::new();
    if let Some(frames) = data.get("frames") {
        let frames = frames
            .as_array()
            .ok_or_else(|| Error::Invalid("expected a video frame list".into()))?;
        let mut previous = -1.0;
        for frame in frames {
            let timestamp = frame["timestamp_seconds"]
                .as_f64()
                .filter(|t| *t >= 0.0 && *t > previous)
                .ok_or_else(|| Error::Invalid("expected increasing video timestamps".into()))?;
            previous = timestamp;
            parts.push(ContentPart::ImageBytes {
                data: inline_media(frame["image_url"].as_str(), "image/")?,
                detail: Detail::Original,
            });
        }
    }
    if let Some(audio) = data.get("audio").filter(|a| !a.is_null()) {
        if !audio["start_seconds"]
            .as_f64()
            .is_some_and(|start| start >= 0.0)
        {
            return Err(Error::Invalid(
                "expected a nonnegative video audio start time".into(),
            ));
        }
        parts.push(ContentPart::AudioBytes {
            data: inline_media(audio["audio_url"].as_str(), "audio/")?,
        });
    }
    if parts.is_empty() {
        return Err(Error::Invalid("video read contains no media".into()));
    }
    Ok(parts)
}

fn convert_responses_parts(
    ps: &[ResponsesPart],
    mut files: Option<&mut Vec<Detail>>,
) -> Result<Vec<ContentPart>, Error> {
    let mut parts = Vec::with_capacity(ps.len());
    for p in ps {
        match p {
            ResponsesPart::InputText { text } | ResponsesPart::OutputText { text } => {
                parts.push(ContentPart::Text { text: text.clone() });
            }
            ResponsesPart::Refusal { refusal } => {
                parts.push(ContentPart::Text {
                    text: refusal.clone(),
                });
            }
            ResponsesPart::InputImage { image_url, detail } => {
                parts.push(ContentPart::ImageBytes {
                    data: inline_media(image_url.as_deref(), "image/")?,
                    detail: *detail,
                });
            }
            ResponsesPart::InputAudio { audio_url, file_id } => {
                if file_id.is_some() {
                    return Err(Error::Unsupported(
                        "remote audio cannot be counted offline".into(),
                    ));
                }
                parts.push(ContentPart::AudioBytes {
                    data: inline_media(audio_url.as_deref(), "audio/")?,
                });
            }
            ResponsesPart::InputVideoReference { .. } => {
                return Err(Error::Unsupported(
                    "video references have unknown future reads offline; supply a video_read_call_output or estimate each segment with video()".into(),
                ));
            }
            ResponsesPart::InputFile {
                file_data,
                file_url,
                filename,
                detail,
            } => {
                if file_url.is_some() {
                    return Err(Error::Unsupported(
                        "remote file URLs cannot be fetched offline; supply inline file_data"
                            .into(),
                    ));
                }
                let part =
                    decode_inline_file(file_data.as_deref(), filename.as_deref(), "input_file")?;
                // Keep one detail per PDF in canonical traversal order,
                // including file parts returned by a function.
                if matches!(&part, ContentPart::PdfBytes { .. })
                    && let Some(details) = files.as_deref_mut()
                {
                    details.push(*detail);
                } else if *detail != Detail::Auto {
                    return Err(Error::Unsupported(
                        "explicit file detail requires a supported native Responses PDF".into(),
                    ));
                }
                parts.push(part);
            }
        }
    }
    Ok(parts)
}

fn has_remote_value(v: Option<&Value>) -> bool {
    match v {
        None | Some(Value::Null) => false,
        Some(Value::String(s)) => !s.trim().is_empty(),
        Some(_) => true,
    }
}

impl ResponsesRequest {
    fn system_form(&self) -> SystemForm {
        if self.instructions.is_none()
            && let ResponsesInput::Items(items) = &self.input
            && matches!(
                items.first(),
                Some(ResponsesItem::Message {
                    content: ResponsesContent::Parts(_),
                    ..
                })
            )
        {
            SystemForm::Parts
        } else {
            SystemForm::Canonical
        }
    }

    fn reject_remote_context(&self) -> Result<(), Error> {
        if self
            .previous_response_id
            .as_deref()
            .is_some_and(|s| !s.trim().is_empty())
        {
            return Err(Error::Unsupported(
                "OpenAI Responses `previous_response_id` references server-side conversation history that cannot be counted offline"
                    .into(),
            ));
        }
        if has_remote_value(self.conversation.as_ref()) {
            return Err(Error::Unsupported(
                "OpenAI Responses `conversation` references server-side conversation state that cannot be counted offline"
                    .into(),
            ));
        }
        if has_remote_value(self.prompt.as_ref()) {
            return Err(Error::Unsupported(
                "OpenAI Responses `prompt` references a server-side prompt template that cannot be counted offline"
                    .into(),
            ));
        }
        Ok(())
    }

    /// Convert this OpenAI Responses API payload into a canonical [`Request`].
    /// This drops template options and the original text shape. Use [`Counter::openai_responses`]
    /// to retain the corresponding fidelity warnings.
    pub fn to_canonical(&self) -> Result<Request, Error> {
        Ok(self
            .to_canonical_with_warnings_inner(true, self.model.as_deref(), None)?
            .0)
    }

    fn to_canonical_with_warnings_inner(
        &self,
        reject_remote: bool,
        model: Option<&str>,
        mut files: Option<&mut Vec<Detail>>,
    ) -> Result<(Request, Vec<String>), Error> {
        if reject_remote {
            self.reject_remote_context()?;
        }
        let mut extra_warnings = Vec::new();
        let mut canonical = Request::default();
        if let Some(instructions) = &self.instructions {
            canonical.system = Some(vec![ContentPart::Text {
                text: instructions.clone(),
            }]);
        }
        match &self.input {
            ResponsesInput::Text(s) => canonical.messages.push(Message::text(Role::User, s)),
            ResponsesInput::Items(items) => {
                for item in items {
                    match item {
                        ResponsesItem::Message { role, content } => {
                            let role = parse_role(role)?;
                            let parts = match content {
                                ResponsesContent::Text(s) => {
                                    vec![ContentPart::Text { text: s.clone() }]
                                }
                                ResponsesContent::Parts(ps) => {
                                    convert_responses_parts(ps, files.as_deref_mut())?
                                }
                            };
                            canonical.messages.push(Message {
                                role,
                                name: None,
                                content: parts,
                                tool_calls: Vec::new(),
                                tool_call_id: None,
                                reasoning_content: None,
                            });
                        }
                        ResponsesItem::FunctionCall {
                            kind,
                            name,
                            arguments,
                            call_id,
                        } => {
                            if kind != "function_call" {
                                return Err(Error::Invalid(format!(
                                    "unexpected Responses item type {kind}"
                                )));
                            }
                            canonical.messages.push(Message {
                                role: Role::Assistant,
                                name: None,
                                content: Vec::new(),
                                tool_calls: vec![ToolCall {
                                    id: call_id.clone(),
                                    name: name.clone(),
                                    arguments: arguments.clone(),
                                }],
                                tool_call_id: None,
                                reasoning_content: None,
                            });
                        }
                        ResponsesItem::FunctionCallOutput {
                            kind,
                            output,
                            call_id,
                        } => {
                            let parts = match kind.as_str() {
                                "video_read_call_output" => {
                                    if model.is_some_and(|id| id != "gpt-6.3-astra") {
                                        return Err(Error::Unsupported(
                                            "video reads require gpt-6.3-astra".into(),
                                        ));
                                    }
                                    let parts = video_read_parts(output)?;
                                    if !matches!(output, ResponsesToolOutput::Text(_)) {
                                        extra_warnings.push("Video frames counted as images before compression. Audio counts are context tokens. Future reads are unknown.".into());
                                    }
                                    parts
                                }
                                "function_call_output" => match output {
                                    ResponsesToolOutput::Text(s) => {
                                        vec![ContentPart::Text { text: s.clone() }]
                                    }
                                    ResponsesToolOutput::Parts(ps) => {
                                        convert_responses_parts(ps, files.as_deref_mut())?
                                    }
                                    ResponsesToolOutput::Json(v) => {
                                        vec![ContentPart::Text {
                                            text: v.to_string(),
                                        }]
                                    }
                                },
                                _ => {
                                    return Err(Error::Invalid(format!(
                                        "unexpected Responses item type {kind}"
                                    )));
                                }
                            };
                            canonical.messages.push(Message {
                                role: Role::Tool,
                                name: None,
                                content: parts,
                                tool_calls: Vec::new(),
                                tool_call_id: call_id.clone(),
                                reasoning_content: None,
                            });
                        }
                    }
                }
            }
        }
        if canonical.messages.is_empty() && canonical.system.is_none() {
            return Err(Error::Invalid(
                "Responses API request requires non-empty input or instructions".into(),
            ));
        }
        for tool in &self.tools {
            let kind = tool
                .get("type")
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
                .ok_or_else(|| Error::Invalid("Responses tool requires a nonempty type".into()))?;
            if kind != "function" {
                extra_warnings.push(format!(
                    "Responses tool {kind:?} was omitted from the offline count"
                ));
                continue;
            }
            if tool.get("async") == Some(&Value::Bool(true)) {
                extra_warnings.push("responses_async_tool_not_modeled".into());
            }
            // Provider tools carry extra fields such as `type` and `strict`.
            // Keep the canonical tool decoder strict without rejecting these.
            let function = FunctionDefinition::deserialize(tool)
                .map_err(|e| Error::Invalid(format!("invalid Responses function tool: {e}")))?;
            if function.name.trim().is_empty()
                || function.parameters.as_ref().is_some_and(|p| !p.is_object())
            {
                return Err(Error::Invalid(
                    "Responses function requires a nonempty name and object parameters when supplied".into(),
                ));
            }
            canonical.tools.push(ToolDefinition {
                name: function.name,
                description: function.description,
                parameters: function.parameters,
            });
        }
        canonical.response_format = self.text.as_ref().and_then(|t| t.format.clone());
        Ok((canonical, extra_warnings))
    }
}

impl Counter {
    fn validate_openai_target(&self, model: Option<&str>) -> Result<(), Error> {
        if self.model.task == "embedding" {
            return Err(Error::Unsupported(
                "use a canonical embedding input instead of a generation request".into(),
            ));
        }
        if model.is_some_and(|id| !self.matches_model(id)) {
            return Err(Error::Invalid("request model differs from counter".into()));
        }
        Ok(())
    }

    #[cfg(feature = "cli")]
    #[doc(hidden)]
    pub fn profile_chat(
        &self,
        request: &ChatRequest,
        prices: Option<&crate::PriceSheet>,
    ) -> Result<crate::RequestProfile, Error> {
        self.validate_openai_target(request.model.as_deref())?;
        let canonical = request.to_canonical()?;
        let form = request.system_form();
        let mut cap = crate::request::SectionCapture::default();
        let count = self.count_chat_adapter(request, &canonical, Some(&mut cap))?;
        self.profile_from_count(&canonical, prices, count, cap, form)
    }

    #[cfg(feature = "cli")]
    #[doc(hidden)]
    pub fn profile_responses(
        &self,
        request: &ResponsesRequest,
        prices: Option<&crate::PriceSheet>,
    ) -> Result<crate::RequestProfile, Error> {
        let mut cap = crate::request::SectionCapture::default();
        let (count, canonical) = self.openai_responses_inner(request, None, Some(&mut cap))?;
        // The measured single-user path bypasses canonicalization.
        let canonical = match canonical {
            Some(req) => req,
            None => request.to_canonical()?,
        };
        self.profile_from_count(&canonical, prices, count, cap, request.system_form())
    }

    /// Count an OpenAI-compatible Chat Completions request with full breakdown.
    /// Supports OpenAI models and open-weight chat templates (Ergo, Qwen, DeepSeek, GLM, Mistral, Kimi).
    pub fn chat_detailed(&self, request: &ChatRequest) -> Result<RequestCount, Error> {
        self.validate_openai_target(request.model.as_deref())?;
        if request.messages.is_empty() {
            return Err(Error::Invalid("chat requires at least one message".into()));
        }
        self.count_chat_adapter(request, &request.to_canonical()?, None)
    }

    fn count_chat_adapter(
        &self,
        wire: &ChatRequest,
        canonical: &Request,
        capture: Option<&mut crate::request::SectionCapture>,
    ) -> Result<RequestCount, Error> {
        let count = if let Some(frame) = direct::chat(self, wire, canonical) {
            count_with_frame(self, canonical, capture, Some(frame), &[])?
        } else {
            self.count_structured(canonical, true, capture, wire.system_form())?
        };
        Ok(account_for_options(count, &wire.template_options))
    }

    /// Count an OpenAI-compatible Chat Completions request.
    pub fn chat(&self, request: &ChatRequest) -> Result<Count, Error> {
        Ok(self.chat_detailed(request)?.to_count())
    }

    /// Count an OpenAI Responses API payload (`instructions`, `input`, `tools`, `text.format`).
    ///
    /// Rejects payloads referencing server-side conversation state (`previous_response_id`,
    /// `conversation`, or `prompt`) offline; use [`Counter::openai_responses_with_prior`]
    /// when you already know the prior server-side token count.
    pub fn openai_responses(&self, request: &ResponsesRequest) -> Result<RequestCount, Error> {
        self.openai_responses_inner(request, None, None)
            .map(|(count, _)| count)
    }

    /// Count an OpenAI Responses API payload while adding a caller-supplied `prior_tokens`
    /// count for server-side history (`previous_response_id`, `conversation`, or `prompt`).
    pub fn openai_responses_with_prior(
        &self,
        request: &ResponsesRequest,
        prior_tokens: u64,
    ) -> Result<RequestCount, Error> {
        self.openai_responses_inner(request, Some(prior_tokens), None)
            .map(|(count, _)| count)
    }

    fn openai_responses_inner(
        &self,
        request: &ResponsesRequest,
        prior_tokens: Option<u64>,
        capture: Option<&mut crate::request::SectionCapture>,
    ) -> Result<(RequestCount, Option<Request>), Error> {
        self.validate_openai_target(request.model.as_deref())?;
        let reject_remote = prior_tokens.is_none();
        if reject_remote {
            request.reject_remote_context()?;
        }
        let is_openai_family = self.model.provider == "openai"
            || matches!(
                self.model.backend,
                Backend::O200kBase | Backend::Cl100kBase | Backend::MeasuredO200k
            );
        // Single plain-user input (either `Text` or a single-user `Items` turn) with no
        // instructions/tools/schema delegates to measured user_message when available.
        let single_user_text = match &request.input {
            ResponsesInput::Text(text) => Some(text.as_str()),
            ResponsesInput::Items(items) => match items.as_slice() {
                [ResponsesItem::Message { role, content }] if role == "user" => match content {
                    ResponsesContent::Text(text) => Some(text.as_str()),
                    ResponsesContent::Parts(parts) => match parts.as_slice() {
                        [ResponsesPart::InputText { text }] => Some(text.as_str()),
                        _ => None,
                    },
                },
                _ => None,
            },
        };
        let plain_input = prior_tokens.is_none()
            && is_openai_family
            && request.instructions.is_none()
            && request.tools.is_empty()
            && request
                .text
                .as_ref()
                .and_then(|t| t.format.as_ref())
                .is_none();
        if plain_input
            && let Some(text) = single_user_text
            && self.model.single_user
            && let Ok(single) = crate::request::single_user_request_count(self, text, true)
        {
            return Ok((account_for_options(single, &request.template_options), None));
        }
        let mut files = Vec::new();
        let measured = direct::target(self, request.model.as_deref()).is_some_and(pdf::measured);
        let (mut canonical, mut extra_warnings) = request.to_canonical_with_warnings_inner(
            reject_remote,
            Some(&self.model.id),
            is_openai_family.then_some(&mut files),
        )?;
        let mut res = if is_openai_family {
            let frame = if prior_tokens.is_none() {
                direct::responses(self, request, &canonical)
            } else {
                None
            };
            if matches!(
                frame.as_ref().and_then(|f| f.tool.as_ref()),
                Some(direct::ToolFrame::Computer)
            ) {
                // Keep a section for the sole built-in tool in the profile.
                // The public canonical adapter still exposes only functions.
                canonical.tools.push(ToolDefinition {
                    name: "computer".into(),
                    ..ToolDefinition::default()
                });
                extra_warnings = vec![
                    "Estimated the computer tool declaration. Future actions and screenshots are unknown."
                        .into(),
                ];
            }
            let details: &[Detail] = if measured { &files } else { &[] };
            let mut r = count_with_frame(self, &canonical, capture, frame, details)?;
            r.method = format!("openai_responses/{}", self.text_method());
            r
        } else {
            self.count_structured(&canonical, true, capture, request.system_form())?
        };
        res.include_omissions(extra_warnings);
        if let Some(prior) = prior_tokens {
            add_tokens(&mut res.breakdown.text, prior)?;
            res.total = res.breakdown.checked_total()?;
        }
        Ok((
            account_for_options(res, &request.template_options),
            Some(canonical),
        ))
    }
}
