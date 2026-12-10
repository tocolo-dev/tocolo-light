//! OpenAI Chat Completions and Responses API payload adapters.
use crate::request::{
    ContentPart, CountBreakdown, Message, Request, RequestCount, Role, ToolCall, ToolDefinition,
    count_part, decode_base64_relaxed, decode_data_uri,
};
use crate::{Backend, Count, Counter, Detail, Error, Quality};
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// OpenAI Chat Completions JSON request payload.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ChatRequest {
    /// Optional model identifier echoed from the API payload.
    pub model: Option<String>,
    /// Ordered chat messages.
    pub messages: Vec<ChatMessage>,
    /// Optional function tool declarations.
    #[serde(default)]
    pub tools: Vec<FunctionTool>,
    /// Optional structured output / `response_format` schema.
    pub response_format: Option<Value>,
}

/// One message in an OpenAI [`ChatRequest`].
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ChatMessage {
    /// Message role (`system`, `developer`, `user`, `assistant`, or `tool`).
    pub role: String,
    /// Optional string or multimodal content array.
    #[serde(default)]
    pub content: Option<ChatContent>,
    /// Optional participant or tool name.
    pub name: Option<String>,
    /// Tool calls invoked by an assistant message.
    #[serde(default)]
    pub tool_calls: Vec<OpenAiToolCall>,
    /// Matching call ID for a `tool` role reply.
    pub tool_call_id: Option<String>,
    /// Optional reasoning/thinking trace on an assistant message.
    pub reasoning_content: Option<String>,
}

/// Content field of a [`ChatMessage`] (plain text or multimodal parts).
#[non_exhaustive]
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(untagged)]
pub enum ChatContent {
    /// Plain text content.
    Text(String),
    /// Sequence of typed content parts.
    Parts(Vec<ChatPart>),
}

/// One typed multimodal content part in an OpenAI [`ChatMessage`].
#[non_exhaustive]
#[derive(Debug, Clone, Deserialize, Serialize)]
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
}

/// OpenAI `image_url` payload (offline counting requires a base64 `data:` URI).
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ImageUrl {
    /// Base64 `data:` URI containing the encoded image.
    pub url: String,
    /// Detail tier (`auto`, `low`, `high`, or `original`).
    #[serde(default)]
    pub detail: Detail,
}

/// OpenAI `input_audio` payload.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct InputAudio {
    /// Base64-encoded audio data.
    pub data: String,
    /// Audio container format (e.g. `"wav"`, `"mp3"`, `"flac"`).
    pub format: String,
}

/// OpenAI assistant tool-call entry.
#[derive(Debug, Clone, Deserialize, Serialize)]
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
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct OpenAiFunctionCall {
    /// Invoked function name.
    pub name: String,
    /// Serialized JSON arguments string.
    pub arguments: String,
}

/// OpenAI function tool wrapper (`{"type": "function", "function": ...}`).
#[non_exhaustive]
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum FunctionTool {
    /// Function declaration tool.
    Function {
        /// Function schema definition.
        function: FunctionDefinition,
    },
}

/// OpenAI function tool declaration.
#[derive(Debug, Clone, Deserialize, Serialize)]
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
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ResponsesRequest {
    /// Optional model identifier echoed from the API payload.
    pub model: Option<String>,
    /// Optional top-level system/developer instructions.
    pub instructions: Option<String>,
    /// Plain string or structured item list input.
    pub input: ResponsesInput,
    /// Optional tool declarations.
    #[serde(default)]
    pub tools: Vec<Value>,
    /// Optional structured text output configuration.
    pub text: Option<ResponsesTextConfig>,
}

/// Input field of an OpenAI [`ResponsesRequest`].
#[non_exhaustive]
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(untagged)]
pub enum ResponsesInput {
    /// Plain text input string.
    Text(String),
    /// Structured list of messages and tool call/output items.
    Items(Vec<ResponsesItem>),
}

/// One item in [`ResponsesInput::Items`].
#[non_exhaustive]
#[derive(Debug, Clone, Deserialize, Serialize)]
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
        /// Serialized tool output text.
        output: String,
        /// Optional call identifier.
        call_id: Option<String>,
    },
}

/// Content field of a [`ResponsesItem::Message`].
#[non_exhaustive]
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(untagged)]
pub enum ResponsesContent {
    /// Plain text content.
    Text(String),
    /// Sequence of typed response content parts.
    Parts(Vec<ResponsesPart>),
}

/// One typed content part in a Responses API message.
#[non_exhaustive]
#[derive(Debug, Clone, Deserialize, Serialize)]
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
    /// Inline base64 image part.
    InputImage {
        /// Base64 `data:` URI.
        image_url: Option<String>,
        /// Image detail tier.
        #[serde(default)]
        detail: Detail,
    },
    /// Inline base64 PDF file part.
    InputFile {
        /// Base64 `data:` URI for a PDF document.
        file_data: Option<String>,
    },
}

/// Structured text output configuration inside [`ResponsesRequest`].
#[derive(Debug, Clone, Deserialize, Serialize)]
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
        "tool" => Ok(Role::Tool),
        other => Err(Error::Invalid(format!("unknown chat role {other}"))),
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
                        ChatPart::ImageUrl { image_url } => {
                            let Some((_mime, bytes)) = decode_data_uri(&image_url.url)? else {
                                return Err(Error::Unsupported(
                                    "remote image URLs cannot be fetched offline; supply a base64 data URI".into(),
                                ));
                            };
                            content.push(ContentPart::ImageBytes {
                                data: bytes,
                                detail: image_url.detail,
                            });
                        }
                        ChatPart::InputAudio { input_audio } => {
                            let bytes = decode_base64_relaxed(&input_audio.data)?;
                            let fmt = input_audio.format.trim().to_ascii_lowercase();
                            if fmt == "wav" {
                                content.push(ContentPart::WavBytes { data: bytes });
                            } else if matches!(
                                fmt.as_str(),
                                "mp3" | "mpeg" | "flac" | "ogg" | "opus"
                            ) {
                                content.push(ContentPart::AudioBytes { data: bytes });
                            } else {
                                return Err(Error::Unsupported(format!(
                                    "unsupported inline audio format {}",
                                    input_audio.format
                                )));
                            }
                        }
                    }
                }
            }
            None => {}
        }
        let tool_calls = m
            .tool_calls
            .iter()
            .map(|c| ToolCall {
                id: c.id.clone(),
                name: c.function.name.clone(),
                arguments: c.function.arguments.clone(),
            })
            .collect();
        messages.push(Message {
            role,
            name: m.name.clone(),
            content,
            tool_calls,
            tool_call_id: m.tool_call_id.clone(),
            reasoning_content: m.reasoning_content.clone(),
        });
    }
    let tools = request
        .tools
        .iter()
        .map(|FunctionTool::Function { function }| ToolDefinition {
            name: function.name.clone(),
            description: function.description.clone(),
            parameters: function.parameters.clone(),
        })
        .collect();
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
    let mut n = 7 + counter.text_tokens(&format!("{}:{desc}", tool.name))?;
    if let Some(params) = &tool.parameters {
        n += count_schema_object(counter, params, true)?;
    }
    Ok(n)
}

pub(crate) fn count_tool_definitions(
    counter: &Counter,
    tools: &[ToolDefinition],
) -> Result<u64, Error> {
    if tools.is_empty() {
        return Ok(0);
    }
    let key_bytes = serde_json::to_vec(tools).unwrap_or_default();
    crate::request::memoized_count(counter, "openai_tools", &key_bytes, || {
        let mut n = 12u64;
        for tool in tools {
            n += count_single_tool_body(counter, tool)?;
        }
        Ok(n)
    })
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
        if let Some(kind) = obj.get("type").and_then(Value::as_str) {
            return Err(Error::Invalid(format!(
                "expected an object tool parameter schema, got {kind}"
            )));
        }
        return counter.text_tokens(&schema.to_string());
    }
    let props = obj.get("properties").and_then(Value::as_object);
    if let (Some(req), Some(props_map)) = (obj.get("required").and_then(Value::as_array), props)
        && req
            .iter()
            .filter_map(Value::as_str)
            .any(|k| !props_map.contains_key(k))
    {
        return Err(Error::Invalid(
            "expected an object schema with declared required properties".into(),
        ));
    }
    let mut n = 0u64;
    if let Some(props_map) = props
        && !props_map.is_empty()
    {
        n += 3;
        for (name, prop) in props_map {
            n += count_schema_property(counter, name, prop)?;
        }
    }
    if let Some(ap) = obj.get("additionalProperties").filter(|v| v.is_object()) {
        n += 3 + count_schema_property(counter, "additionalProperties", ap)?;
    }
    if let Some(variants) = obj
        .get("anyOf")
        .or_else(|| obj.get("oneOf"))
        .or_else(|| obj.get("allOf"))
        .and_then(Value::as_array)
    {
        n += 3;
        for v in variants {
            n += counter.text_tokens(&v.to_string())?;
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
            n += 3 + counter.text_tokens(&s)?;
        }
    } else if kind == "object" {
        n += 3 + count_schema_object(counter, prop, false)?;
    } else if kind == "array" {
        n += 3;
        if let Some(items) = obj.get("items") {
            n += count_schema_property(counter, "item", items)?;
        }
    } else if let Some(variants) = obj
        .get("anyOf")
        .or_else(|| obj.get("oneOf"))
        .or_else(|| obj.get("allOf"))
        .and_then(Value::as_array)
    {
        n += 3;
        for v in variants {
            n += counter.text_tokens(&v.to_string())?;
        }
    } else {
        n += 3;
    }
    Ok(n)
}

pub(crate) fn count_canonical(counter: &Counter, request: &Request) -> Result<RequestCount, Error> {
    let mut breakdown = CountBreakdown::default();
    let mut warnings = Vec::new();
    // Assistant reply primer (OpenAI Cookbook Chat Completions framing).
    breakdown.framing += 3;

    if let Some(system) = &request.system {
        breakdown.framing += 3 + counter.text_tokens("system")?;
        for part in system {
            count_part(counter, part, &mut breakdown, &mut warnings)?;
        }
    }
    for msg in &request.messages {
        breakdown.framing += 3 + counter.text_tokens(msg.role.as_str())?;
        if let Some(name) = &msg.name {
            breakdown.framing += 1 + counter.text_tokens(name)?;
        }
        if let Some(id) = &msg.tool_call_id {
            breakdown.framing += 1 + counter.text_tokens(id)?;
        }
        for part in &msg.content {
            count_part(counter, part, &mut breakdown, &mut warnings)?;
        }
        for call in &msg.tool_calls {
            breakdown.tools +=
                4 + counter.text_tokens(&call.name)? + counter.text_tokens(&call.arguments)?;
            if let Some(id) = &call.id {
                breakdown.tools += counter.text_tokens(id)?;
            }
        }
        if let Some(reasoning) = &msg.reasoning_content {
            breakdown.text += counter.text_tokens(reasoning)?;
        }
    }
    breakdown.tools += count_tool_definitions(counter, &request.tools)?;
    if let Some(schema) = &request.response_format {
        breakdown.response_format += counter.text_tokens(&schema.to_string())?;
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

impl Counter {
    /// Count an OpenAI-compatible Chat Completions request with full breakdown.
    /// Supports OpenAI models and open-weight chat templates (Ergo, Qwen, DeepSeek, GLM, Mistral, Kimi).
    pub fn chat_detailed(&self, request: &ChatRequest) -> Result<RequestCount, Error> {
        if request.model.as_ref().is_some_and(|id| {
            id != &self.model.id && crate::model(id).is_none_or(|m| m.id != self.model.id)
        }) {
            return Err(Error::Invalid("request model differs from counter".into()));
        }
        if request.messages.is_empty() {
            return Err(Error::Invalid("chat requires at least one message".into()));
        }
        let canonical = chat_to_canonical(request)?;
        if let Some(res) =
            crate::request::templates::count_open_weight_canonical(self, &canonical, true)
        {
            return res;
        }
        if self.model.provider == "openai"
            || matches!(
                self.model.backend,
                Backend::O200kBase | Backend::Cl100kBase | Backend::MeasuredO200k
            )
        {
            return count_canonical(self, &canonical);
        }
        self.count_request(&canonical)
    }

    /// Count an OpenAI-compatible Chat Completions request.
    pub fn chat(&self, request: &ChatRequest) -> Result<Count, Error> {
        Ok(self.chat_detailed(request)?.to_count())
    }

    /// Count an OpenAI Responses API payload (`instructions`, `input`, `tools`, `text.format`).
    pub fn openai_responses(&self, request: &ResponsesRequest) -> Result<RequestCount, Error> {
        if request.model.as_ref().is_some_and(|id| {
            id != &self.model.id && crate::model(id).is_none_or(|m| m.id != self.model.id)
        }) {
            return Err(Error::Invalid("request model differs from counter".into()));
        }
        // Single plain-string input with no instructions/tools/schema delegates to measured user_message when available.
        if request.instructions.is_none()
            && request.tools.is_empty()
            && request
                .text
                .as_ref()
                .and_then(|t| t.format.as_ref())
                .is_none()
            && let ResponsesInput::Text(text) = &request.input
            && self.model.single_user
            && let Ok(single) = crate::request::single_user_request_count(self, text)
        {
            return Ok(single);
        }

        let mut canonical = Request::default();
        if let Some(instructions) = &request.instructions {
            canonical.system = Some(vec![ContentPart::Text {
                text: instructions.clone(),
            }]);
        }
        match &request.input {
            ResponsesInput::Text(s) => canonical.messages.push(Message::text(Role::User, s)),
            ResponsesInput::Items(items) => {
                for item in items {
                    match item {
                        ResponsesItem::Message { role, content } => {
                            let role = parse_role(role)?;
                            let mut parts = Vec::new();
                            match content {
                                ResponsesContent::Text(s) => {
                                    parts.push(ContentPart::Text { text: s.clone() });
                                }
                                ResponsesContent::Parts(ps) => {
                                    for p in ps {
                                        match p {
                                            ResponsesPart::InputText { text }
                                            | ResponsesPart::OutputText { text } => {
                                                parts
                                                    .push(ContentPart::Text { text: text.clone() });
                                            }
                                            ResponsesPart::InputImage { image_url, detail } => {
                                                let url = image_url.as_deref().ok_or_else(|| {
                                                    Error::Unsupported(
                                                        "input_image requires an inline data URI offline".into(),
                                                    )
                                                })?;
                                                let Some((_mime, bytes)) = decode_data_uri(url)?
                                                else {
                                                    return Err(Error::Unsupported(
                                                        "remote image URLs cannot be fetched offline".into(),
                                                    ));
                                                };
                                                parts.push(ContentPart::ImageBytes {
                                                    data: bytes,
                                                    detail: *detail,
                                                });
                                            }
                                            ResponsesPart::InputFile { file_data } => {
                                                let raw = file_data.as_deref().ok_or_else(|| {
                                                    Error::Unsupported(
                                                        "input_file requires inline file_data offline".into(),
                                                    )
                                                })?;
                                                match decode_data_uri(raw)? {
                                                    Some((mime, b))
                                                        if mime.starts_with("text/") =>
                                                    {
                                                        let text =
                                                            String::from_utf8(b).map_err(|e| {
                                                                Error::Invalid(format!(
                                                                    "non-UTF-8 text file_data: {e}"
                                                                ))
                                                            })?;
                                                        parts.push(ContentPart::Text { text });
                                                    }
                                                    Some((_mime, b)) => {
                                                        parts.push(ContentPart::PdfBytes {
                                                            data: b,
                                                        });
                                                    }
                                                    None => {
                                                        let b = decode_base64_relaxed(raw)?;
                                                        parts.push(ContentPart::PdfBytes {
                                                            data: b,
                                                        });
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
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
                            name,
                            arguments,
                            call_id,
                            ..
                        } => {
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
                            output, call_id, ..
                        } => {
                            canonical.messages.push(Message {
                                role: Role::Tool,
                                name: None,
                                content: vec![ContentPart::Text {
                                    text: output.clone(),
                                }],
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
        let mut extra_warnings = Vec::new();
        for tool in &request.tools {
            if let Some(obj) = tool.as_object() {
                if obj.get("type").and_then(Value::as_str) == Some("function")
                    && let Some(name) = obj.get("name").and_then(Value::as_str)
                {
                    canonical.tools.push(ToolDefinition {
                        name: name.to_owned(),
                        description: obj
                            .get("description")
                            .and_then(Value::as_str)
                            .map(str::to_owned),
                        parameters: obj.get("parameters").cloned(),
                    });
                } else if let Some(kind) = obj.get("type").and_then(Value::as_str) {
                    extra_warnings.push(format!(
                        "built-in Responses tool `{kind}` server prompt overhead is not publicly documented; omitted from offline count"
                    ));
                }
            }
        }
        canonical.response_format = request.text.as_ref().and_then(|t| t.format.clone());
        let mut res = count_canonical(self, &canonical)?;
        res.warnings.extend(extra_warnings);
        res.method = format!("openai_responses/{}", self.text_method());
        Ok(res)
    }
}
