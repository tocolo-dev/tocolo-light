//! Anthropic Messages API request accounting (single-user, multi-turn, tools, images, PDFs).
use crate::request::{
    ContentPart, CountBreakdown, Message, Request, RequestCount, Role, ToolCall, ToolDefinition,
    add_tokens, count_part, de_null_default, decode_base64_relaxed, strip_mime_params,
};
use crate::{Backend, Count, Counter, Detail, Error, Quality};
use serde::Deserialize;
use serde_json::Value;

fn is_cache_control(v: &Option<Value>) -> bool {
    v.as_ref().is_some_and(Value::is_object)
}

/// Anthropic Messages API JSON request payload.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct AnthropicMessages {
    model: Option<String>,
    system: Option<Content>,
    messages: Vec<AnthropicMessage>,
    #[serde(default, deserialize_with = "de_null_default")]
    tools: Vec<AnthropicTool>,
    #[serde(default)]
    output_config: Option<Value>,
    #[serde(default)]
    cache_control: Option<Value>,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
struct AnthropicMessage {
    role: String,
    content: Content,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(untagged)]
enum Content {
    String(String),
    Blocks(Vec<Block>),
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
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
        title: Option<String>,
        #[serde(default)]
        context: Option<String>,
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
            | Self::Image { cache_control, .. } => is_cache_control(cache_control),
            Self::ToolResult {
                content,
                cache_control,
                ..
            } => {
                is_cache_control(cache_control)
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
                is_cache_control(cache_control)
                    || (source.kind == "content"
                        && matches!(
                            &source.content,
                            Some(ToolResultContent::Blocks(bs)) if bs.iter().any(Block::has_cache_control)
                        ))
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(untagged)]
enum ToolResultContent {
    String(String),
    Blocks(Vec<Block>),
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
struct MediaSource {
    #[serde(rename = "type")]
    kind: String,
    media_type: Option<String>,
    data: Option<String>,
    #[serde(default)]
    content: Option<ToolResultContent>,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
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
                        cache_control,
                    },
                ] if !is_cache_control(cache_control) => Some(text),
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
            if reasoning.is_none() {
                *reasoning = Some(thinking.clone());
            } else {
                parts.push(ContentPart::Text {
                    text: thinking.clone(),
                });
            }
        }
        Block::RedactedThinking { data, .. } => {
            if reasoning.is_none() {
                *reasoning = Some(data.clone());
            } else {
                parts.push(ContentPart::Text { text: data.clone() });
            }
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
        Block::Document {
            source,
            title,
            context,
            ..
        } => {
            if let Some(t) = title.as_deref().filter(|s| !s.is_empty()) {
                parts.push(ContentPart::Text { text: t.to_owned() });
            }
            if let Some(c) = context.as_deref().filter(|s| !s.is_empty()) {
                parts.push(ContentPart::Text { text: c.to_owned() });
            }
            match source.kind.as_str() {
                "text" => {
                    let text = source.data.as_deref().ok_or_else(|| {
                        Error::Invalid("missing Anthropic text document data".into())
                    })?;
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
                    let mime = strip_mime_params(
                        source.media_type.as_deref().unwrap_or("application/pdf"),
                    );
                    if mime == "application/pdf" {
                        parts.push(ContentPart::PdfBytes { data: bytes });
                    } else if mime.starts_with("text/") || mime == "application/json" {
                        let text = String::from_utf8(bytes)
                            .map_err(|e| Error::Invalid(format!("non-UTF-8 text document: {e}")))?;
                        parts.push(ContentPart::Text { text });
                    } else {
                        return Err(Error::Unsupported(format!(
                            "unsupported Anthropic base64 document media_type {mime}"
                        )));
                    }
                }
                _ => {
                    return Err(Error::Unsupported(
                        "only base64, text, and content Anthropic document sources are supported offline"
                            .into(),
                    ));
                }
            }
        }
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
    let method = counter.text_method();
    let base_method = method.strip_prefix("snapshot_alias:").unwrap_or(method);
    match base_method {
        "claude_v4_7_r2" => 11,
        "claude_v4_8_r2" | "claude_v5_r2" => 6,
        "claude_fable_v5_1_r2" | "claude_v5_5_r2" => 8,
        _ => 7, // ctok_v3_r2 (Claude 4.5 Haiku/Sonnet/Opus)
    }
}

// A final assistant text continues the response already opened by the
// base frame. Restrict this inference to the Haiku 4.5 profile with public
// turn measurements. It does not imply that newer models accept prefill.
fn continues_reply(counter: &Counter, previous_user: bool, assistant_text: bool) -> bool {
    previous_user
        && assistant_text
        && matches!(
            counter.model().id.as_str(),
            "claude-haiku-4-5" | "claude-haiku-4-5-20251001"
        )
}

pub(crate) fn count_canonical(
    counter: &Counter,
    request: &Request,
    need_text_split: bool,
    mut capture: Option<&mut crate::request::SectionCapture>,
) -> Result<RequestCount, Error> {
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
        let rc = crate::request::single_user_request_count(counter, text, need_text_split)?;
        if let Some(cap) = capture.as_deref_mut() {
            cap.messages.push(CountBreakdown {
                text: rc.breakdown.text,
                ..Default::default()
            });
            cap.message_extra_framing.push(rc.breakdown.framing);
            cap.additive_messages = true;
        }
        return Ok(rc);
    }

    let mut breakdown = CountBreakdown::default();
    let mut warnings = Vec::new();
    let prefill = match request.messages.as_slice() {
        [.., previous, last] => continues_reply(
            counter,
            previous.role == Role::User,
            last.role == Role::Assistant
                && last.tool_calls.is_empty()
                && last.tool_call_id.is_none()
                && last.reasoning_content.is_none()
                && matches!(last.content.as_slice(), [ContentPart::Text { .. }]),
        ),
        _ => false,
    };
    if let Some(cap) = capture.as_deref_mut() {
        cap.messages.reserve(request.messages.len());
        cap.message_extra_framing.reserve(request.messages.len());
        // Trimming can turn a continuation into a standalone turn.
        cap.additive_messages = !prefill;
    }

    // Base frame + 3 tokens per additional non-system turn matches Haiku 4.5 measured receipts
    // (1 turn + system => 7; 3 turns without system => 7 + 2*3 = 13).
    let base = claude_base_overhead(counter);
    let non_system_turns = request
        .messages
        .iter()
        .filter(|m| !matches!(m.role, Role::System | Role::Developer))
        .count();
    let last_non_system_idx = request
        .messages
        .iter()
        .rposition(|m| !matches!(m.role, Role::System | Role::Developer));
    let extra_turns = non_system_turns.saturating_sub(1 + usize::from(prefill)) as u64;
    add_tokens(
        &mut breakdown.framing,
        base.saturating_add(extra_turns.saturating_mul(3)),
    )?;

    if let Some(system) = &request.system {
        let mut sys_bd = CountBreakdown::default();
        for part in system {
            count_part(counter, part, &mut sys_bd, &mut warnings)?;
        }
        crate::request::add_breakdown(&mut breakdown, &sys_bd)?;
        if let Some(cap) = capture.as_deref_mut() {
            cap.system = Some(sys_bd);
        }
    }
    for (idx, msg) in request.messages.iter().enumerate() {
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
        let mut msg_bd = CountBreakdown::default();
        for part in &msg.content {
            count_part(counter, part, &mut msg_bd, &mut warnings)?;
        }
        for call in &msg.tool_calls {
            add_tokens(&mut msg_bd.tools, 12)?;
            add_tokens(&mut msg_bd.tools, counter.text_tokens(&call.name)?)?;
            add_tokens(&mut msg_bd.tools, counter.text_tokens(&call.arguments)?)?;
        }
        if let Some(reasoning) = &msg.reasoning_content {
            add_tokens(&mut msg_bd.text, counter.text_tokens(reasoning)?)?;
        }
        crate::request::add_breakdown(&mut breakdown, &msg_bd)?;
        if let Some(cap) = capture.as_deref_mut() {
            let extra_frame = if !matches!(msg.role, Role::System | Role::Developer)
                && Some(idx) != last_non_system_idx
            {
                3
            } else {
                0
            };
            cap.messages.push(msg_bd);
            cap.message_extra_framing.push(extra_frame);
        }
    }

    if !request.tools.is_empty() {
        // Anthropic injects a system tool-use preamble plus JSON schema serialization per tool.
        let (tool_tok, weights) = crate::request::memoized_count_with_weights(
            counter,
            "anthropic_tools_w",
            &request.tools,
            || {
                let mut total = 313u64;
                let mut weights = Vec::with_capacity(request.tools.len());
                for tool in &request.tools {
                    let mut w = 16u64;
                    add_tokens(&mut w, counter.text_tokens(&tool.name)?)?;
                    if let Some(desc) = &tool.description {
                        add_tokens(&mut w, counter.text_tokens(desc)?)?;
                    }
                    if let Some(schema) = &tool.parameters {
                        add_tokens(&mut w, counter.text_tokens(&schema.to_string())?)?;
                    }
                    add_tokens(&mut total, w)?;
                    weights.push(w);
                }
                Ok((total, weights))
            },
        )?;
        add_tokens(&mut breakdown.tools, tool_tok)?;
        if let Some(cap) = capture {
            cap.tool_weights = Some(weights);
        }
    }
    if let Some(schema) = &request.response_format {
        add_tokens(
            &mut breakdown.response_format,
            crate::request::memoized_schema_tokens(counter, schema)?,
        )?;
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

struct BlockAcc<'a> {
    breakdown: &'a mut CountBreakdown,
    warnings: &'a mut Vec<String>,
    running: &'a mut u64,
    last_breakpoint: &'a mut u64,
    has_content: &'a mut bool,
    in_system: bool,
}

fn count_block_single_pass(
    counter: &Counter,
    block: &Block,
    acc: &mut BlockAcc<'_>,
) -> Result<(), Error> {
    match block {
        Block::Text {
            text,
            cache_control,
        } => {
            if !text.is_empty() {
                *acc.has_content = true;
            }
            let t = counter.text_tokens(text)?;
            add_tokens(&mut acc.breakdown.text, t)?;
            add_tokens(acc.running, t)?;
            if is_cache_control(cache_control) {
                *acc.last_breakpoint = *acc.running;
            }
        }
        Block::Thinking {
            thinking,
            cache_control,
        } => {
            if acc.in_system {
                return Err(Error::Invalid(
                    "Anthropic system prompt does not support tool_use or thinking blocks".into(),
                ));
            }
            if !thinking.is_empty() {
                *acc.has_content = true;
            }
            let t = counter.text_tokens(thinking)?;
            add_tokens(&mut acc.breakdown.text, t)?;
            add_tokens(acc.running, t)?;
            if is_cache_control(cache_control) {
                *acc.last_breakpoint = *acc.running;
            }
        }
        Block::RedactedThinking {
            data,
            cache_control,
        } => {
            if acc.in_system {
                return Err(Error::Invalid(
                    "Anthropic system prompt does not support tool_use or thinking blocks".into(),
                ));
            }
            if !data.is_empty() {
                *acc.has_content = true;
            }
            let t = counter.text_tokens(data)?;
            add_tokens(&mut acc.breakdown.text, t)?;
            add_tokens(acc.running, t)?;
            if is_cache_control(cache_control) {
                *acc.last_breakpoint = *acc.running;
            }
        }
        Block::ToolUse {
            name,
            input,
            cache_control,
            ..
        } => {
            if acc.in_system {
                return Err(Error::Invalid(
                    "Anthropic system prompt does not support tool_use or thinking blocks".into(),
                ));
            }
            *acc.has_content = true;
            let mut t = 12u64;
            add_tokens(&mut t, counter.text_tokens(name)?)?;
            add_tokens(&mut t, counter.text_tokens(&input.to_string())?)?;
            add_tokens(&mut acc.breakdown.tools, t)?;
            add_tokens(acc.running, t)?;
            if is_cache_control(cache_control) {
                *acc.last_breakpoint = *acc.running;
            }
        }
        Block::ToolResult {
            content,
            cache_control,
            ..
        } => {
            *acc.has_content = true;
            match content {
                Some(ToolResultContent::String(s)) => {
                    let t = counter.text_tokens(s)?;
                    add_tokens(&mut acc.breakdown.text, t)?;
                    add_tokens(acc.running, t)?;
                }
                Some(ToolResultContent::Blocks(bs)) => {
                    for b in bs {
                        count_block_single_pass(counter, b, acc)?;
                    }
                }
                None => {}
            }
            if is_cache_control(cache_control) {
                *acc.last_breakpoint = *acc.running;
            }
        }
        Block::Image {
            source,
            cache_control,
        } => {
            *acc.has_content = true;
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
            let before = acc.breakdown.checked_total()?;
            count_part(
                counter,
                &ContentPart::ImageBytes {
                    data: bytes,
                    detail: Detail::Auto,
                },
                acc.breakdown,
                acc.warnings,
            )?;
            let delta = acc.breakdown.checked_total()?.saturating_sub(before);
            add_tokens(acc.running, delta)?;
            if is_cache_control(cache_control) {
                *acc.last_breakpoint = *acc.running;
            }
        }
        Block::Document {
            source,
            title,
            context,
            cache_control,
        } => {
            if let Some(t) = title.as_deref().filter(|s| !s.is_empty()) {
                *acc.has_content = true;
                let n = counter.text_tokens(t)?;
                add_tokens(&mut acc.breakdown.text, n)?;
                add_tokens(acc.running, n)?;
            }
            if let Some(c) = context.as_deref().filter(|s| !s.is_empty()) {
                *acc.has_content = true;
                let n = counter.text_tokens(c)?;
                add_tokens(&mut acc.breakdown.text, n)?;
                add_tokens(acc.running, n)?;
            }
            match source.kind.as_str() {
                "text" => {
                    let text = source.data.as_deref().ok_or_else(|| {
                        Error::Invalid("missing Anthropic text document data".into())
                    })?;
                    if !text.is_empty() {
                        *acc.has_content = true;
                    }
                    let n = counter.text_tokens(text)?;
                    add_tokens(&mut acc.breakdown.text, n)?;
                    add_tokens(acc.running, n)?;
                }
                "content" => match &source.content {
                    Some(ToolResultContent::String(s)) => {
                        if !s.is_empty() {
                            *acc.has_content = true;
                        }
                        let n = counter.text_tokens(s)?;
                        add_tokens(&mut acc.breakdown.text, n)?;
                        add_tokens(acc.running, n)?;
                    }
                    Some(ToolResultContent::Blocks(blocks)) => {
                        for b in blocks {
                            count_block_single_pass(counter, b, acc)?;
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
                    let mime = strip_mime_params(
                        source.media_type.as_deref().unwrap_or("application/pdf"),
                    );
                    if mime == "application/pdf" {
                        *acc.has_content = true;
                        let before = acc.breakdown.checked_total()?;
                        count_part(
                            counter,
                            &ContentPart::PdfBytes { data: bytes },
                            acc.breakdown,
                            acc.warnings,
                        )?;
                        let delta = acc.breakdown.checked_total()?.saturating_sub(before);
                        add_tokens(acc.running, delta)?;
                    } else if mime.starts_with("text/") || mime == "application/json" {
                        let text = String::from_utf8(bytes)
                            .map_err(|e| Error::Invalid(format!("non-UTF-8 text document: {e}")))?;
                        if !text.is_empty() {
                            *acc.has_content = true;
                        }
                        let n = counter.text_tokens(&text)?;
                        add_tokens(&mut acc.breakdown.text, n)?;
                        add_tokens(acc.running, n)?;
                    } else {
                        return Err(Error::Unsupported(format!(
                            "unsupported Anthropic base64 document media_type {mime}"
                        )));
                    }
                }
                _ => {
                    return Err(Error::Unsupported(
                        "only base64, text, and content Anthropic document sources are supported offline"
                            .into(),
                    ));
                }
            }
            if is_cache_control(cache_control) {
                *acc.last_breakpoint = *acc.running;
            }
        }
    }
    Ok(())
}

/// Count an Anthropic Messages API request and optional `cache_control` prefix in a single pass
/// in Anthropic's prefix order (`tools` -> `system` -> `messages`), avoiding duplicate base64/PDF
/// decoding and tool schema re-tokenization.
fn count_anthropic_single_pass(
    counter: &Counter,
    request: &AnthropicMessages,
) -> Result<RequestCount, Error> {
    let mut breakdown = CountBreakdown::default();
    let mut warnings = Vec::new();
    let mut running = 0u64;
    let mut last_breakpoint = 0u64;

    let any_tool_cc = request
        .tools
        .iter()
        .any(|t| is_cache_control(&t.cache_control));
    let any_block_cc = any_tool_cc
        || matches!(&request.system, Some(Content::Blocks(bs)) if bs.iter().any(Block::has_cache_control))
        || request
            .messages
            .iter()
            .any(|m| matches!(&m.content, Content::Blocks(bs) if bs.iter().any(Block::has_cache_control)));

    if !request.tools.is_empty() {
        #[derive(serde::Serialize)]
        struct ToolDefRef<'a> {
            name: &'a str,
            description: Option<&'a str>,
            parameters: Option<&'a Value>,
        }
        let memoize_slice =
            |slice: &[AnthropicTool], base: u64, kind: &str| -> Result<u64, Error> {
                let refs: Vec<ToolDefRef<'_>> = slice
                    .iter()
                    .map(|t| ToolDefRef {
                        name: t.name.as_str(),
                        description: t.description.as_deref(),
                        parameters: t.input_schema.as_ref(),
                    })
                    .collect();
                crate::request::memoized_count_serde(counter, kind, &refs, || {
                    let mut total = base;
                    for tool in slice {
                        add_tokens(&mut total, 16)?;
                        add_tokens(&mut total, counter.text_tokens(&tool.name)?)?;
                        if let Some(desc) = &tool.description {
                            add_tokens(&mut total, counter.text_tokens(desc)?)?;
                        }
                        if let Some(schema) = &tool.input_schema {
                            add_tokens(&mut total, counter.text_tokens(&schema.to_string())?)?;
                        }
                    }
                    Ok(total)
                })
            };
        if let Some(last_cc_idx) = request
            .tools
            .iter()
            .rposition(|t| is_cache_control(&t.cache_control))
        {
            // Memoize prefix up to the last tool `cache_control` breakpoint (and any suffix)
            // so the common pattern of caching the full tool block hits ~100% cache rate.
            let prefix_tokens =
                memoize_slice(&request.tools[..=last_cc_idx], 313, "anthropic_tools")?;
            add_tokens(&mut breakdown.tools, prefix_tokens)?;
            add_tokens(&mut running, prefix_tokens)?;
            last_breakpoint = running;
            if last_cc_idx + 1 < request.tools.len() {
                let suffix_tokens =
                    memoize_slice(&request.tools[last_cc_idx + 1..], 0, "anthropic_tools_suf")?;
                add_tokens(&mut breakdown.tools, suffix_tokens)?;
                add_tokens(&mut running, suffix_tokens)?;
            }
        } else {
            let tool_tokens = memoize_slice(&request.tools, 313, "anthropic_tools")?;
            add_tokens(&mut breakdown.tools, tool_tokens)?;
            add_tokens(&mut running, tool_tokens)?;
        }
    }

    if let Some(sys) = &request.system {
        let mut ignored = false;
        match sys {
            Content::String(s) => {
                let n = counter.text_tokens(s)?;
                add_tokens(&mut breakdown.text, n)?;
                add_tokens(&mut running, n)?;
            }
            Content::Blocks(blocks) => {
                let mut acc = BlockAcc {
                    breakdown: &mut breakdown,
                    warnings: &mut warnings,
                    running: &mut running,
                    last_breakpoint: &mut last_breakpoint,
                    has_content: &mut ignored,
                    in_system: true,
                };
                for b in blocks {
                    count_block_single_pass(counter, b, &mut acc)?;
                }
            }
        }
    }

    let base = claude_base_overhead(counter);
    for (idx, msg) in request.messages.iter().enumerate() {
        if !matches!(msg.role.as_str(), "user" | "assistant") {
            return Err(Error::Invalid(format!(
                "unsupported Anthropic role {}",
                msg.role
            )));
        }
        let frame = if idx == 0 {
            base
        } else if idx + 1 == request.messages.len()
            && continues_reply(
                counter,
                request.messages[idx - 1].role == "user",
                msg.role == "assistant"
                    && match &msg.content {
                        Content::String(_) => true,
                        Content::Blocks(blocks) => {
                            matches!(blocks.as_slice(), [Block::Text { .. }])
                        }
                    },
            )
        {
            0
        } else {
            3
        };
        add_tokens(&mut breakdown.framing, frame)?;
        add_tokens(&mut running, frame)?;
        let mut has_content = false;
        match &msg.content {
            Content::String(s) => {
                if !s.is_empty() {
                    has_content = true;
                }
                let n = counter.text_tokens(s)?;
                add_tokens(&mut breakdown.text, n)?;
                add_tokens(&mut running, n)?;
            }
            Content::Blocks(blocks) => {
                let mut acc = BlockAcc {
                    breakdown: &mut breakdown,
                    warnings: &mut warnings,
                    running: &mut running,
                    last_breakpoint: &mut last_breakpoint,
                    has_content: &mut has_content,
                    in_system: false,
                };
                for b in blocks {
                    count_block_single_pass(counter, b, &mut acc)?;
                }
            }
        }
        if !has_content {
            return Err(Error::Invalid("empty Claude message".into()));
        }
    }

    if let Some(schema) = request.response_format_schema() {
        add_tokens(
            &mut breakdown.response_format,
            counter.text_tokens(&schema.to_string())?,
        )?;
    }

    let total = breakdown.checked_total()?;
    let cached_input_tokens = if is_cache_control(&request.cache_control) {
        Some(total)
    } else if any_block_cc {
        Some(last_breakpoint.min(total))
    } else {
        None
    };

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
        total,
        quality: Quality::Estimate,
        method,
        breakdown,
        cached_input_tokens,
        warnings,
    })
}

impl AnthropicMessages {
    fn response_format_schema_ref(&self) -> Option<&Value> {
        self.output_config
            .as_ref()
            .and_then(|cfg| cfg.get("format"))
            .filter(|v| !v.is_null())
    }

    fn response_format_schema(&self) -> Option<Value> {
        self.response_format_schema_ref().cloned()
    }

    /// Convert this Anthropic Messages API payload into a canonical [`Request`].
    pub fn to_canonical(&self) -> Result<Request, Error> {
        if self.messages.is_empty() {
            return Err(Error::Invalid(
                "Anthropic Messages requires at least one message".into(),
            ));
        }
        let system = match &self.system {
            Some(sys) => {
                let parsed = content_to_parts(sys)?;
                if !parsed.calls.is_empty() || parsed.reasoning.is_some() {
                    return Err(Error::Invalid(
                        "Anthropic system prompt does not support tool_use or thinking blocks"
                            .into(),
                    ));
                }
                Some(parsed.parts)
            }
            None => None,
        };
        let mut messages = Vec::with_capacity(self.messages.len());
        for m in &self.messages {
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
        let tools = self
            .tools
            .iter()
            .map(|t| ToolDefinition {
                name: t.name.clone(),
                description: t.description.clone(),
                parameters: t.input_schema.clone(),
            })
            .collect();
        Ok(Request {
            system,
            messages,
            tools,
            response_format: self.response_format_schema(),
        })
    }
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
            && request.response_format_schema_ref().is_none()
            && !is_cache_control(&request.cache_control)
            && self.model.single_user
            && let Some(text) = message.content.plain()
        {
            return crate::request::single_user_request_count(self, text, true);
        }

        count_anthropic_single_pass(self, request)
    }

    /// Count an Anthropic Messages API payload.
    pub fn anthropic_messages(&self, request: &AnthropicMessages) -> Result<Count, Error> {
        Ok(self.anthropic_messages_detailed(request)?.to_count())
    }
}
