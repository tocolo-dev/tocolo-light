//! Anthropic Messages API request accounting (single-user, multi-turn, tools, images, PDFs).
use crate::request::{
    ContentPart, CountBreakdown, Message, Request, RequestCount, Role, ToolCall, ToolDefinition,
    count_part, decode_base64_relaxed,
};
use crate::{Backend, Count, Counter, Detail, Error, Quality};
use serde::Deserialize;
use serde_json::Value;

/// Anthropic Messages API JSON request payload.
#[derive(Debug, Deserialize)]
pub struct AnthropicMessages {
    model: Option<String>,
    system: Option<Content>,
    messages: Vec<AnthropicMessage>,
    #[serde(default)]
    tools: Vec<AnthropicTool>,
}

#[derive(Debug, Deserialize)]
struct AnthropicMessage {
    role: String,
    content: Content,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum Content {
    String(String),
    Blocks(Vec<Block>),
}

#[derive(Debug, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum Block {
    Text {
        text: String,
        #[serde(default)]
        cache_control: Option<Value>,
    },
    Thinking {
        thinking: String,
        #[serde(default)]
        cache_control: Option<Value>,
    },
    RedactedThinking {
        data: String,
        #[serde(default)]
        cache_control: Option<Value>,
    },
    ToolUse {
        id: Option<String>,
        name: String,
        #[serde(default)]
        input: Value,
        #[serde(default)]
        cache_control: Option<Value>,
    },
    ToolResult {
        #[serde(default)]
        tool_use_id: Option<String>,
        #[serde(default)]
        content: Option<ToolResultContent>,
        #[serde(default)]
        cache_control: Option<Value>,
    },
    Image {
        source: MediaSource,
        #[serde(default)]
        cache_control: Option<Value>,
    },
    Document {
        source: MediaSource,
        #[serde(default)]
        cache_control: Option<Value>,
    },
}

impl Block {
    fn has_cache_control(&self) -> bool {
        match self {
            Self::Text { cache_control, .. }
            | Self::Thinking { cache_control, .. }
            | Self::RedactedThinking { cache_control, .. }
            | Self::ToolUse { cache_control, .. }
            | Self::Image { cache_control, .. } => cache_control.is_some(),
            Self::ToolResult {
                content,
                cache_control,
                ..
            } => {
                cache_control.is_some()
                    || matches!(
                        content,
                        Some(ToolResultContent::Blocks(bs)) if bs.iter().any(Block::has_cache_control)
                    )
            }
            Self::Document {
                source,
                cache_control,
                ..
            } => {
                cache_control.is_some()
                    || matches!(
                        &source.content,
                        Some(ToolResultContent::Blocks(bs)) if bs.iter().any(Block::has_cache_control)
                    )
            }
        }
    }
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum ToolResultContent {
    String(String),
    Blocks(Vec<Block>),
}

#[derive(Debug, Deserialize)]
struct MediaSource {
    #[serde(rename = "type")]
    kind: String,
    media_type: Option<String>,
    data: Option<String>,
    #[serde(default)]
    content: Option<ToolResultContent>,
}

#[derive(Debug, Deserialize)]
struct AnthropicTool {
    name: String,
    #[serde(default)]
    description: Option<String>,
    #[serde(default)]
    input_schema: Option<Value>,
    #[serde(default)]
    cache_control: Option<Value>,
}

impl Content {
    fn plain(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s),
            Self::Blocks(blocks) => match blocks.as_slice() {
                [
                    Block::Text {
                        text,
                        cache_control: None,
                    },
                ] => Some(text),
                _ => None,
            },
        }
    }
}

fn push_block(
    block: &Block,
    parts: &mut Vec<ContentPart>,
    tool_calls: &mut Vec<ToolCall>,
    reasoning: &mut Option<String>,
    tool_call_id: &mut Option<String>,
) -> Result<(), Error> {
    match block {
        Block::Text { text, .. } => parts.push(ContentPart::Text { text: text.clone() }),
        Block::Thinking { thinking, .. } => {
            reasoning.get_or_insert_with(String::new).push_str(thinking);
        }
        Block::RedactedThinking { data, .. } => {
            reasoning.get_or_insert_with(String::new).push_str(data);
        }
        Block::ToolUse {
            id, name, input, ..
        } => {
            tool_calls.push(ToolCall {
                id: id.clone(),
                name: name.clone(),
                arguments: input.to_string(),
            });
        }
        Block::ToolResult {
            tool_use_id,
            content,
            ..
        } => {
            if tool_call_id.is_none() {
                *tool_call_id = Some(tool_use_id.clone().unwrap_or_default());
            }
            match content {
                Some(ToolResultContent::String(s)) => {
                    parts.push(ContentPart::Text { text: s.clone() });
                }
                Some(ToolResultContent::Blocks(blocks)) => {
                    for b in blocks {
                        push_block(b, parts, tool_calls, reasoning, tool_call_id)?;
                    }
                }
                None => {}
            }
        }
        Block::Image { source, .. } => {
            if source.kind != "base64" {
                return Err(Error::Unsupported(
                    "only base64 Anthropic image sources are supported offline".into(),
                ));
            }
            let data = source
                .data
                .as_deref()
                .ok_or_else(|| Error::Invalid("missing Anthropic image data".into()))?;
            let bytes = decode_base64_relaxed(data)?;
            parts.push(ContentPart::ImageBytes {
                data: bytes,
                detail: Detail::Auto,
            });
        }
        Block::Document { source, .. } => match source.kind.as_str() {
            "text" => {
                let text = source
                    .data
                    .as_deref()
                    .ok_or_else(|| Error::Invalid("missing Anthropic text document data".into()))?;
                parts.push(ContentPart::Text {
                    text: text.to_owned(),
                });
            }
            "content" => match &source.content {
                Some(ToolResultContent::String(s)) => {
                    parts.push(ContentPart::Text { text: s.clone() });
                }
                Some(ToolResultContent::Blocks(blocks)) => {
                    for b in blocks {
                        push_block(b, parts, tool_calls, reasoning, tool_call_id)?;
                    }
                }
                None => {
                    return Err(Error::Invalid(
                        "missing Anthropic content document blocks".into(),
                    ));
                }
            },
            "base64" => {
                let data = source
                    .data
                    .as_deref()
                    .ok_or_else(|| Error::Invalid("missing Anthropic document data".into()))?;
                let bytes = decode_base64_relaxed(data)?;
                let mime = source
                    .media_type
                    .as_deref()
                    .unwrap_or("application/pdf")
                    .to_ascii_lowercase();
                if mime == "application/pdf" {
                    parts.push(ContentPart::PdfBytes { data: bytes });
                } else {
                    let text = String::from_utf8(bytes)
                        .map_err(|e| Error::Invalid(format!("non-UTF-8 text document: {e}")))?;
                    parts.push(ContentPart::Text { text });
                }
            }
            _ => {
                return Err(Error::Unsupported(
                    "only base64, text, and content Anthropic document sources are supported offline"
                        .into(),
                ));
            }
        },
    }
    Ok(())
}

struct ParsedContent {
    parts: Vec<ContentPart>,
    calls: Vec<ToolCall>,
    reasoning: Option<String>,
    tool_call_id: Option<String>,
}

fn content_to_parts(content: &Content) -> Result<ParsedContent, Error> {
    let mut parts = Vec::new();
    let mut calls = Vec::new();
    let mut reasoning = None;
    let mut tool_call_id = None;
    match content {
        Content::String(s) => parts.push(ContentPart::Text { text: s.clone() }),
        Content::Blocks(blocks) => {
            for b in blocks {
                push_block(b, &mut parts, &mut calls, &mut reasoning, &mut tool_call_id)?;
            }
        }
    }
    Ok(ParsedContent {
        parts,
        calls,
        reasoning,
        tool_call_id,
    })
}

/// Measured base frame overhead for a Claude model family.
fn claude_base_overhead(counter: &Counter) -> u64 {
    let base_method = counter
        .text_method()
        .strip_prefix("snapshot_alias:")
        .unwrap_or(counter.text_method());
    match base_method {
        "claude_v4_7_r2" => 11,
        "claude_v4_8_r2" | "claude_v5_r2" => 6,
        "claude_fable_v5_1_r2" | "claude_v5_5_r2" => 8,
        _ => 7, // ctok_v3_r2 (Claude 4.5 Haiku/Sonnet/Opus)
    }
}

pub(crate) fn count_canonical(counter: &Counter, request: &Request) -> Result<RequestCount, Error> {
    if request.messages.is_empty() {
        return Err(Error::Invalid(
            "Anthropic Messages requires at least one message".into(),
        ));
    }
    // Single plain user turn with no system/tools delegates to the calibrated single-user path.
    if request.system.is_none()
        && request.tools.is_empty()
        && request.response_format.is_none()
        && let [msg] = request.messages.as_slice()
        && msg.role == Role::User
        && msg.tool_calls.is_empty()
        && msg.tool_call_id.is_none()
        && msg.reasoning_content.is_none()
        && let [ContentPart::Text { text }] = msg.content.as_slice()
        && counter.model().single_user
    {
        return crate::request::single_user_request_count(counter, text);
    }

    let mut breakdown = CountBreakdown::default();
    let mut warnings = Vec::new();

    // Base frame + 3 tokens per additional non-system turn matches Haiku 4.5 measured receipts
    // (1 turn + system => 7; 3 turns without system => 7 + 2*3 = 13).
    let base = claude_base_overhead(counter);
    let non_system_turns = request
        .messages
        .iter()
        .filter(|m| !matches!(m.role, Role::System | Role::Developer))
        .count();
    let extra_turns = non_system_turns.saturating_sub(1) as u64;
    breakdown.framing += base + extra_turns * 3;

    if let Some(system) = &request.system {
        for part in system {
            count_part(counter, part, &mut breakdown, &mut warnings)?;
        }
    }
    for msg in &request.messages {
        let has_reasoning = msg
            .reasoning_content
            .as_deref()
            .is_some_and(|s| !s.is_empty());
        let is_tool_result = msg.role == Role::Tool || msg.tool_call_id.is_some();
        let has_nonempty_part = msg
            .content
            .iter()
            .any(|p| !matches!(p, ContentPart::Text { text } if text.is_empty()));
        if !has_nonempty_part && msg.tool_calls.is_empty() && !has_reasoning && !is_tool_result {
            return Err(Error::Invalid("empty Claude message".into()));
        }
        for part in &msg.content {
            count_part(counter, part, &mut breakdown, &mut warnings)?;
        }
        for call in &msg.tool_calls {
            breakdown.tools +=
                12 + counter.text_tokens(&call.name)? + counter.text_tokens(&call.arguments)?;
        }
        if let Some(reasoning) = &msg.reasoning_content {
            breakdown.text += counter.text_tokens(reasoning)?;
        }
    }

    if !request.tools.is_empty() {
        // Anthropic injects a system tool-use preamble plus JSON schema serialization per tool.
        let key_bytes = serde_json::to_vec(&request.tools).unwrap_or_default();
        breakdown.tools +=
            crate::request::memoized_count(counter, "anthropic_tools", &key_bytes, || {
                let mut total = 313u64;
                for tool in &request.tools {
                    total += 16 + counter.text_tokens(&tool.name)?;
                    if let Some(desc) = &tool.description {
                        total += counter.text_tokens(desc)?;
                    }
                    if let Some(schema) = &tool.parameters {
                        total += counter.text_tokens(&schema.to_string())?;
                    }
                }
                Ok(total)
            })?;
    }
    if let Some(schema) = &request.response_format {
        breakdown.response_format += counter.text_tokens(&schema.to_string())?;
    }

    let method = if matches!(
        counter.model().id.as_str(),
        "claude-haiku-4-5" | "claude-haiku-4-5-20251001"
    ) && request.tools.is_empty()
    {
        format!("anthropic_messages/haiku45_plain/{}", counter.text_method())
    } else {
        format!("anthropic_messages/multi_turn/{}", counter.text_method())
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

fn block_tokens(counter: &Counter, block: &Block) -> Result<u64, Error> {
    let mut parts = Vec::new();
    let mut calls = Vec::new();
    let mut reasoning = None;
    let mut tool_call_id = None;
    push_block(
        block,
        &mut parts,
        &mut calls,
        &mut reasoning,
        &mut tool_call_id,
    )?;
    let mut breakdown = CountBreakdown::default();
    let mut warnings = Vec::new();
    for part in &parts {
        count_part(counter, part, &mut breakdown, &mut warnings)?;
    }
    for call in &calls {
        breakdown.tools +=
            12 + counter.text_tokens(&call.name)? + counter.text_tokens(&call.arguments)?;
    }
    if let Some(r) = reasoning {
        breakdown.text += counter.text_tokens(&r)?;
    }
    breakdown.checked_total()
}

/// Compute cumulative cacheable prefix tokens up to the final `cache_control` breakpoint
/// in Anthropic's prefix order (`tools` -> `system` -> `messages`).
fn compute_cached_prefix(
    counter: &Counter,
    request: &AnthropicMessages,
    total: u64,
) -> Result<Option<u64>, Error> {
    let has_any = request.tools.iter().any(|t| t.cache_control.is_some())
        || matches!(&request.system, Some(Content::Blocks(bs)) if bs.iter().any(Block::has_cache_control))
        || request
            .messages
            .iter()
            .any(|m| matches!(&m.content, Content::Blocks(bs) if bs.iter().any(Block::has_cache_control)));
    if !has_any {
        return Ok(None);
    }

    let mut running = 0u64;
    let mut last_breakpoint = 0u64;

    if !request.tools.is_empty() {
        running += 313;
        for tool in &request.tools {
            running += 16 + counter.text_tokens(&tool.name)?;
            if let Some(desc) = &tool.description {
                running += counter.text_tokens(desc)?;
            }
            if let Some(schema) = &tool.input_schema {
                running += counter.text_tokens(&schema.to_string())?;
            }
            if tool.cache_control.is_some() {
                last_breakpoint = running;
            }
        }
    }

    if let Some(sys) = &request.system {
        match sys {
            Content::String(s) => running += counter.text_tokens(s)?,
            Content::Blocks(blocks) => {
                for b in blocks {
                    running += block_tokens(counter, b)?;
                    if b.has_cache_control() {
                        last_breakpoint = running;
                    }
                }
            }
        }
    }

    let base = claude_base_overhead(counter);
    for (idx, msg) in request.messages.iter().enumerate() {
        running += if idx == 0 { base } else { 3 };
        match &msg.content {
            Content::String(s) => running += counter.text_tokens(s)?,
            Content::Blocks(blocks) => {
                for b in blocks {
                    running += block_tokens(counter, b)?;
                    if b.has_cache_control() {
                        last_breakpoint = running;
                    }
                }
            }
        }
    }

    Ok(Some(last_breakpoint.min(total)))
}

impl Counter {
    /// Count an Anthropic Messages API payload with itemized modality & tool breakdown.
    pub fn anthropic_messages_detailed(
        &self,
        request: &AnthropicMessages,
    ) -> Result<RequestCount, Error> {
        if self.model.backend != Backend::Claude {
            return Err(Error::Unsupported(format!(
                "Anthropic Messages for {}",
                self.model.id
            )));
        }
        if request.model.as_ref().is_some_and(|id| {
            id != &self.model.id && crate::model(id).is_none_or(|m| m.id != self.model.id)
        }) {
            return Err(Error::Invalid("request model differs from counter".into()));
        }
        if request.messages.is_empty() {
            return Err(Error::Invalid(
                "Anthropic Messages requires at least one message".into(),
            ));
        }
        // Preserve exact single-user path when applicable.
        if let [message] = request.messages.as_slice()
            && message.role == "user"
            && request.system.is_none()
            && request.tools.is_empty()
            && self.model.single_user
            && let Some(text) = message.content.plain()
        {
            return crate::request::single_user_request_count(self, text);
        }

        let system = match &request.system {
            Some(sys) => Some(content_to_parts(sys)?.parts),
            None => None,
        };
        let mut messages = Vec::with_capacity(request.messages.len());
        for m in &request.messages {
            let role = match m.role.as_str() {
                "user" => Role::User,
                "assistant" => Role::Assistant,
                other => {
                    return Err(Error::Invalid(format!(
                        "unsupported Anthropic role {other}"
                    )));
                }
            };
            let parsed = content_to_parts(&m.content)?;
            messages.push(Message {
                role,
                name: None,
                content: parsed.parts,
                tool_calls: parsed.calls,
                tool_call_id: parsed.tool_call_id,
                reasoning_content: parsed.reasoning,
            });
        }
        let tools = request
            .tools
            .iter()
            .map(|t| ToolDefinition {
                name: t.name.clone(),
                description: t.description.clone(),
                parameters: t.input_schema.clone(),
            })
            .collect();
        let canonical = Request {
            system,
            messages,
            tools,
            response_format: None,
        };
        let mut count = count_canonical(self, &canonical)?;
        count.cached_input_tokens = compute_cached_prefix(self, request, count.total)?;
        Ok(count)
    }

    /// Count an Anthropic Messages API payload.
    pub fn anthropic_messages(&self, request: &AnthropicMessages) -> Result<Count, Error> {
        Ok(self.anthropic_messages_detailed(request)?.to_count())
    }
}
