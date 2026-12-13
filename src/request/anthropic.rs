//! Anthropic Messages API request accounting (single-user, multi-turn, tools, images, PDFs).
use crate::request::{
    ContentPart, CountBreakdown, Message, Request, RequestCount, Role, ToolCall, ToolDefinition,
    add_tokens, de_null_default, decode_base64_relaxed, strip_mime_params,
};
use crate::{Backend, Count, Counter, Detail, Error, Quality};
use serde::Deserialize;
use serde_json::Value;
use std::borrow::Cow;

mod accounting;
mod documents;
mod framing;
mod history;
use documents::Document;

use accounting::count_anthropic_single_pass;
pub(super) use accounting::count_canonical;
pub(super) use framing::{claude_base_overhead, serialized_tool_call, tool_body_tokens};
pub(super) use history::pinned_history;

fn is_claude_45_or_46(model: &str) -> bool {
    matches!(
        model,
        "claude-haiku-4-5"
            | "claude-haiku-4-5-20251001"
            | "claude-sonnet-4-5"
            | "claude-sonnet-4-5-20250929"
            | "claude-opus-4-5"
            | "claude-opus-4-5-20251101"
            | "claude-sonnet-4-6"
            | "claude-opus-4-6"
    )
}

fn is_cache_control(v: &Option<Value>) -> bool {
    v.as_ref()
        .and_then(|v| v.get("type"))
        .and_then(Value::as_str)
        == Some("ephemeral")
}

/// Anthropic Messages API JSON request payload.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct AnthropicMessages {
    model: Option<String>,
    #[serde(default, deserialize_with = "read_thread")]
    thread: Option<MessageThread>,
    system: Option<Content>,
    messages: Vec<AnthropicMessage>,
    #[serde(default, deserialize_with = "de_null_default")]
    tools: Vec<AnthropicTool>,
    tool_choice: Option<ToolChoice>,
    #[serde(default, deserialize_with = "de_null_default")]
    mcp_servers: Vec<McpServer>,
    #[serde(default)]
    output_config: Option<Value>,
    // Deprecated beta requests carried output_config.format at the top level.
    output_format: Option<Value>,
    thinking: Option<Value>,
    // Local SDK metadata. The direct HTTP API carries these names in the
    // anthropic-beta header, not in the JSON body.
    #[serde(
        default,
        alias = "anthropic_beta",
        deserialize_with = "de_null_default"
    )]
    betas: Vec<String>,
    context_management: Option<ContextManagement>,
    #[serde(default)]
    cache_control: Option<Value>,
    #[serde(flatten, deserialize_with = "check_extra_fields")]
    _extras: (),
}

fn check_extra_fields<'de, D: serde::Deserializer<'de>>(d: D) -> Result<(), D::Error> {
    super::extra_request_fields(d).map(drop)
}

// Context edits are applied by the service. Only retain that the caller
// requested them, never the edit payload or provider-specific metadata.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
struct ContextManagement {}

// Discard server identifiers during deserialization. Only a create request
// carries all of the history needed for an offline count.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum MessageThread {
    Create,
    #[serde(other)]
    NeedsHistory,
}

fn read_thread<'de, D: serde::Deserializer<'de>>(
    input: D,
) -> Result<Option<MessageThread>, D::Error> {
    Option::<MessageThread>::deserialize(input)
        .map_err(|_| serde::de::Error::custom("invalid Anthropic thread configuration"))
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum ToolChoice {
    Auto {
        disable_parallel_tool_use: Option<bool>,
    },
    None,
    Any {
        disable_parallel_tool_use: Option<bool>,
    },
    Tool {
        name: String,
        disable_parallel_tool_use: Option<bool>,
    },
}

impl ToolChoice {
    fn forced(&self) -> bool {
        matches!(self, Self::Any { .. } | Self::Tool { .. })
    }

    fn disables_parallel(&self) -> bool {
        match self {
            Self::Auto {
                disable_parallel_tool_use,
            }
            | Self::Any {
                disable_parallel_tool_use,
            }
            | Self::Tool {
                disable_parallel_tool_use,
                ..
            } => *disable_parallel_tool_use == Some(true),
            Self::None => false,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
struct AnthropicMessage {
    role: String,
    content: Content,
}

impl AnthropicMessage {
    fn role(&self) -> Result<Role, Error> {
        match self.role.as_str() {
            "user" => Ok(Role::User),
            "assistant" => Ok(Role::Assistant),
            other => Err(Error::Invalid(format!(
                "unsupported Anthropic role {other}"
            ))),
        }
    }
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
        #[serde(default, deserialize_with = "de_null_default")]
        citations: Vec<documents::Location>,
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
        is_error: Option<bool>,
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
        citations: Option<DocumentCitations>,
        #[serde(default)]
        cache_control: Option<Value>,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
struct DocumentCitations {
    #[serde(default)]
    enabled: bool,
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

impl MediaSource {
    fn image_part(&self) -> Result<ContentPart, Error> {
        if self.kind != "base64" {
            return Err(Error::Unsupported(
                "only base64 Anthropic image sources are supported offline".into(),
            ));
        }
        let encoded = self
            .data
            .as_deref()
            .ok_or_else(|| Error::Invalid("missing Anthropic image data".into()))?;
        let data = decode_base64_relaxed(encoded)?;
        // The generic dimension reader recognizes more formats than Messages.
        #[cfg(feature = "image")]
        {
            use imagesize::ImageType;
            let mime = match imagesize::image_type(&data) {
                Ok(ImageType::Gif) => "image/gif",
                Ok(ImageType::Jpeg) => "image/jpeg",
                Ok(ImageType::Png) => "image/png",
                Ok(ImageType::Webp) => "image/webp",
                Ok(_) => return Err(Error::Unsupported("Anthropic image format".into())),
                Err(_) => return Err(Error::Invalid("invalid Anthropic image header".into())),
            };
            if let Some(declared) = &self.media_type
                && strip_mime_params(declared) != mime
            {
                return Err(Error::Invalid(
                    "Anthropic image media_type does not match image header".into(),
                ));
            }
        }
        Ok(ContentPart::ImageBytes {
            data,
            detail: Detail::Auto,
        })
    }
}

// Only presence matters. Skip connection fields, including any credentials.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
struct McpServer {}

// Serialize only for the tool-body memoization key. Keep the previous
// field order and names when examples are absent. Cache markers affect
// the eligible prefix, never the number of tokens in a definition.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, serde::Serialize)]
struct AnthropicTool {
    #[serde(default, skip_serializing)]
    defer_loading: Option<bool>,
    #[serde(rename = "type", skip_serializing)]
    kind: Option<String>,
    #[serde(default)]
    name: String,
    #[serde(default)]
    description: Option<String>,
    #[serde(default, rename(serialize = "parameters"))]
    input_schema: Option<Value>,
    #[serde(
        default,
        deserialize_with = "de_null_default",
        skip_serializing_if = "Vec::is_empty"
    )]
    input_examples: Vec<serde_json::Map<String, Value>>,
    #[serde(default, skip_serializing)]
    cache_control: Option<Value>,
}

impl AnthropicTool {
    fn body_tokens(&self, counter: &Counter) -> Result<u64, Error> {
        let mut total = tool_body_tokens(
            counter,
            &self.name,
            self.description.as_deref(),
            self.input_schema.as_ref(),
        )?;
        if !self.input_examples.is_empty() {
            // Anthropic includes examples alongside the schema. Its internal
            // rendering is private, so count the supplied array as compact JSON.
            let examples = serde_json::to_string(&self.input_examples)
                .map_err(|e| Error::Invalid(e.to_string()))?;
            add_tokens(&mut total, counter.text_tokens(&examples)?)?;
        }
        Ok(total)
    }
}

impl Content {
    fn single_text(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s),
            Self::Blocks(blocks) => match blocks.as_slice() {
                [Block::Text { text, .. }] => Some(text),
                _ => None,
            },
        }
    }
}

// Inside one plain user turn, whitespace between text blocks is interior
// text. Cache markers select a prefix without changing the tokenization.
fn join_text<'a>(
    mut parts: impl ExactSizeIterator<Item = Option<&'a str>> + Clone,
) -> Option<Cow<'a, str>> {
    let first = parts.next()??;
    if parts.len() == 0 {
        return Some(Cow::Borrowed(first));
    }
    // Check every block before copying a potentially large mixed-media prefix.
    let len = parts
        .clone()
        .try_fold(first.len(), |n, s| n.checked_add(s?.len()))?;
    let mut joined = String::with_capacity(len);
    joined.push_str(first);
    for part in parts {
        joined.push_str(part?);
    }
    Some(Cow::Owned(joined))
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
        Block::Thinking { thinking, .. } | Block::RedactedThinking { data: thinking, .. } => {
            // Canonical messages have one reasoning field. Additional private
            // blocks must not become visible text when prior reasoning is stripped.
            reasoning.get_or_insert_with(String::new).push_str(thinking);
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
        Block::Image { source, .. } => parts.push(source.image_part()?),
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
            match source.document()? {
                Document::Text(text) => parts.push(ContentPart::Text {
                    text: text.into_owned(),
                }),
                Document::Pdf(data) => parts.push(ContentPart::PdfBytes { data }),
                Document::Custom(ToolResultContent::String(s)) => {
                    parts.push(ContentPart::Text { text: s.clone() })
                }
                Document::Custom(ToolResultContent::Blocks(blocks)) => {
                    for b in blocks {
                        push_block(b, parts, tool_calls, reasoning, tool_call_id)?;
                    }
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

impl AnthropicMessages {
    fn single_user_text(
        &self,
        counter: &Counter,
        response_format: Option<&Value>,
    ) -> Option<Cow<'_, str>> {
        let [msg] = self.messages.as_slice() else {
            return None;
        };
        if !counter.model().single_user
            || msg.role != "user"
            || !self.tools.is_empty()
            || response_format.is_some()
        {
            return None;
        }
        if let Some(text) = msg.content.single_text() {
            return self.system.is_none().then_some(Cow::Borrowed(text));
        }
        if self
            .system
            .as_ref()
            .is_some_and(|s| s.single_text().is_none())
            || self.has_thinking_controls()
            || self.has_context_controls()
            || self.tool_choice.is_some()
        {
            return None;
        }
        let Content::Blocks(blocks) = &msg.content else {
            return None;
        };
        join_text(blocks.iter().map(|block| match block {
            Block::Text { text, .. } => Some(text.as_str()),
            _ => None,
        }))
    }

    // Called only for a single user message made exclusively of text blocks.
    // Tokenize the joined text once, then at most one distinct marked prefix.
    fn text_breakpoint<'a>(&self, text: &'a str) -> Option<&'a str> {
        if is_cache_control(&self.cache_control) {
            return Some(text);
        }
        if let Content::Blocks(blocks) = &self.messages[0].content {
            let mut end = text.len();
            for block in blocks.iter().rev() {
                if let Block::Text {
                    text: part,
                    cache_control,
                    ..
                } = block
                {
                    if is_cache_control(cache_control) {
                        return text.get(..end);
                    }
                    end = end.checked_sub(part.len())?;
                }
            }
        }
        None
    }

    fn validate_context(&self, estimate_citations: bool) -> Result<Vec<String>, Error> {
        if self.thread == Some(MessageThread::NeedsHistory) {
            return Err(Error::Unsupported(
                "Anthropic thread history is stored remotely. Supply the full conversation, system and tools without thread".into(),
            ));
        }
        if self.tools.iter().any(|t| t.defer_loading == Some(true)) {
            return Err(Error::Unsupported(
                "Anthropic deferred tool definitions require discovery state that is unavailable offline".into(),
            ));
        }
        // The local framing model covers only client-provided schemas.
        // Converting server tools to ToolDefinition would discard their type
        // and charge the same fixed overhead as a client-side function.
        if !self.mcp_servers.is_empty()
            || self
                .tools
                .iter()
                .any(|t| t.kind.as_deref().is_some_and(|kind| kind != "custom"))
        {
            return Err(Error::Unsupported(
                "Anthropic Messages supports client-defined tools only. Server tools, built-in tools and MCP servers need provider accounting".into()
            ));
        }
        if self.tools.iter().any(|t| t.name.trim().is_empty()) {
            return Err(Error::Invalid(
                "Anthropic client tool requires a name".into(),
            ));
        }
        if let Some(choice) = &self.tool_choice {
            if choice.forced() && (self.tools.is_empty() || self.thinking_type() == Some("enabled"))
            {
                return Err(Error::Invalid(
                    "forced Anthropic tool choice requires tools and is incompatible with manual thinking".into(),
                ));
            }
            if let ToolChoice::Tool { name, .. } = choice
                && !self.tools.iter().any(|t| t.name == *name)
            {
                return Err(Error::Invalid(
                    "Anthropic tool_choice names an undeclared tool".into(),
                ));
            }
        }
        self.check_controls(estimate_citations)
    }

    fn response_format(&self) -> Result<Option<&Value>, Error> {
        let current = self
            .output_config
            .as_ref()
            .and_then(|cfg| cfg.get("format"))
            .filter(|v| !v.is_null());
        if current.is_some() && self.output_format.is_some() {
            return Err(Error::Invalid(
                "use either output_config.format or output_format in Anthropic Messages".into(),
            ));
        }
        Ok(current.or(self.output_format.as_ref()))
    }

    fn thinking_type(&self) -> Option<&str> {
        self.thinking.as_ref()?.get("type")?.as_str()
    }

    fn has_output_setting(&self, field: &str) -> bool {
        self.output_config
            .as_ref()
            .and_then(|cfg| cfg.get(field))
            .is_some_and(|effort| !effort.is_null())
    }

    fn has_thinking_controls(&self) -> bool {
        (self.thinking.is_some() && self.thinking_type() != Some("disabled"))
            || self.has_output_setting("effort")
    }

    fn has_context_controls(&self) -> bool {
        self.has_output_setting("task_budget") || self.context_management.is_some()
    }

    // A controlled Sonnet 4.5 pair differed by 29 input tokens. The same
    // difference recurs across budgets. For the additional 4.5 cases see
    // docs/studies/claude-tool-history.md.
    fn measured_manual_thinking(
        &self,
        model: &str,
        plain_user: bool,
        response_format: Option<&Value>,
    ) -> bool {
        if !is_claude_45_or_46(model)
            || self.thinking_type() != Some("enabled")
            || self
                .thinking
                .as_ref()
                .and_then(|t| t.get("budget_tokens"))
                .and_then(Value::as_u64)
                .is_none_or(|budget| budget < 1024)
            || self.has_output_setting("effort")
            || self.has_context_controls()
        {
            return false;
        }
        if plain_user {
            return self.tool_choice.is_none();
        }
        let single_text = matches!(self.messages.as_slice(), [m]
            if m.role == "user" && m.content.single_text().is_some());
        if let Some(format) = response_format {
            return self.tools.is_empty()
                && self.tool_choice.is_none()
                && single_text
                && framing::measured_schema(format).is_some();
        }
        if self.tools.is_empty() {
            return history::strips_prior_thinking(model)
                && self.tool_choice.is_none()
                && self.plain_thinking_history();
        }
        single_text
            && !self.has_tool_examples()
            && matches!(
                self.tool_choice,
                None | Some(ToolChoice::Auto {
                    disable_parallel_tool_use: None | Some(false)
                })
            )
    }

    // Paired count_tokens controls changed only the beta header. The
    // difference appears once and only with manual thinking and tools.
    fn interleaved_overhead(&self, model: &str, manual: bool) -> Option<u64> {
        if !is_claude_45_or_46(model) || (self.has_thinking_controls() && !manual) {
            return None;
        }
        Some(if !manual || self.tools.is_empty() {
            0
        } else {
            match model {
                "claude-sonnet-4-6" => 18,
                "claude-opus-4-6" => 0,
                _ => 148,
            }
        })
    }

    fn has_tool_examples(&self) -> bool {
        self.tools.iter().any(|t| !t.input_examples.is_empty())
    }

    // Keep provider-only controls visible both on the direct route and
    // when the CLI translates an Anthropic payload for another model.
    fn check_controls(&self, estimate_citations: bool) -> Result<Vec<String>, Error> {
        let mut warnings = Vec::new();
        if self
            .tool_choice
            .as_ref()
            .is_some_and(ToolChoice::disables_parallel)
        {
            warnings.push("anthropic_parallel_tool_use_configuration_not_counted".into());
        }
        if self.has_output_setting("task_budget") {
            warnings.push("anthropic_task_budget_not_counted".into());
        }
        if self.context_management.is_some() {
            warnings.push("anthropic_context_management_not_counted".into());
        }

        #[derive(Default)]
        struct Controls {
            citations: bool,
            thinking: bool,
            references: bool,
            unmeasured: bool,
        }

        fn inspect(
            blocks: &[Block],
            system: bool,
            assistant: bool,
            controls: &mut Controls,
        ) -> Result<(), Error> {
            for block in blocks {
                let nested = match block {
                    Block::Thinking { .. }
                    | Block::RedactedThinking { .. }
                    | Block::ToolUse { .. }
                    | Block::ToolResult { .. }
                        if system =>
                    {
                        return Err(Error::Invalid(
                            "Anthropic system prompts cannot contain tool or thinking blocks"
                                .into(),
                        ));
                    }
                    // https://platform.claude.com/docs/en/build-with-claude/prompt-caching#what-cannot-be-cached
                    Block::Text {
                        text,
                        cache_control,
                        citations,
                    } => {
                        if text.is_empty() && is_cache_control(cache_control) {
                            return Err(Error::Invalid(
                                "cache_control on empty Anthropic text".into(),
                            ));
                        }
                        if !citations.is_empty() {
                            controls.references = true;
                            controls.unmeasured |= !assistant
                                || !controls.citations
                                || documents::supported_locations(citations) != citations.len();
                        }
                        continue;
                    }
                    Block::Thinking { cache_control, .. }
                    | Block::RedactedThinking { cache_control, .. }
                        if is_cache_control(cache_control) =>
                    {
                        return Err(Error::Invalid("cache_control on Anthropic thinking".into()));
                    }
                    Block::Thinking { .. } | Block::RedactedThinking { .. } => {
                        controls.thinking = true;
                        continue;
                    }
                    Block::Document {
                        source,
                        citations: config,
                        ..
                    } => {
                        controls.citations |= config.as_ref().is_some_and(|c| c.enabled);
                        &source.content
                    }
                    Block::ToolResult { content, .. } => content,
                    _ => continue,
                };
                if let Some(ToolResultContent::Blocks(children)) = nested {
                    inspect(children, system, false, controls)?;
                }
            }
            Ok(())
        }
        let mut controls = Controls::default();
        if let Some(Content::Blocks(blocks)) = &self.system {
            inspect(blocks, true, false, &mut controls)?;
        }
        for message in &self.messages {
            if let Content::Blocks(blocks) = &message.content {
                inspect(blocks, false, message.role == "assistant", &mut controls)?;
            }
        }
        // https://platform.claude.com/docs/en/build-with-claude/citations#token-costs
        if controls.citations {
            warnings.push(
                if estimate_citations {
                    "anthropic_citation_overhead_estimated"
                } else {
                    "anthropic_citation_overhead_not_counted"
                }
                .into(),
            );
        }
        if controls.references {
            warnings.push(
                if estimate_citations && !controls.unmeasured {
                    "anthropic_citation_history_estimated"
                } else {
                    "anthropic_citation_history_not_fully_counted"
                }
                .into(),
            );
        }
        if controls.thinking {
            warnings.push("anthropic_thinking_history_estimated".into());
        }
        Ok(warnings)
    }

    /// Convert this Anthropic Messages API payload into a canonical [`Request`].
    /// The canonical form assumes automatic tool choice and omits tool input examples.
    /// To count these fields, call [`Counter::anthropic_messages_detailed`] directly.
    pub fn to_canonical(&self) -> Result<Request, Error> {
        self.prepare_canonical().map(|(request, _)| request)
    }

    fn prepare_canonical(&self) -> Result<(Request, Vec<String>), Error> {
        let warnings = self.validate_context(false)?;
        if self.messages.is_empty() {
            return Err(Error::Invalid(
                "Anthropic Messages requires at least one message".into(),
            ));
        }
        let system = match &self.system {
            Some(sys) => Some(content_to_parts(sys)?.parts),
            None => None,
        };
        let mut messages = Vec::with_capacity(self.messages.len());
        for m in &self.messages {
            let role = m.role()?;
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
        Ok((
            Request {
                system,
                messages,
                tools,
                response_format: self.response_format()?.cloned(),
            },
            warnings,
        ))
    }
}

impl Counter {
    #[cfg(feature = "cli")]
    fn anthropic_as_canonical(
        &self,
        request: &AnthropicMessages,
        canonical: &Request,
        controls: Vec<String>,
        capture: Option<&mut crate::request::SectionCapture>,
    ) -> Result<RequestCount, Error> {
        let mut count = self.count_request_with_capture(canonical, true, capture)?;
        let mut omitted = Vec::new();
        if !request.betas.is_empty() {
            omitted.push("anthropic_beta_configuration_not_counted".into());
        }
        if request.has_thinking_controls() {
            omitted.push("anthropic_thinking_configuration_not_counted".into());
        }
        if !matches!(request.tool_choice, None | Some(ToolChoice::Auto { .. })) {
            omitted.push("anthropic_tool_choice_not_counted".into());
        }
        if request.has_tool_examples() {
            omitted.push("anthropic_tool_examples_not_counted".into());
        }
        omitted.extend(controls);
        count.include_omissions(omitted);
        Ok(count)
    }

    #[cfg(feature = "cli")]
    #[doc(hidden)]
    pub fn count_anthropic_for_target(
        &self,
        request: &AnthropicMessages,
    ) -> Result<RequestCount, Error> {
        if self.model.backend == Backend::Claude {
            return self.anthropic_messages_detailed(request);
        }
        let (canonical, controls) = request.prepare_canonical()?;
        self.anthropic_as_canonical(request, &canonical, controls, None)
    }

    // Native counting captures each section. Keep only the labels it needs,
    // so a profile never decodes and retains a second copy of each attachment.
    #[cfg(feature = "cli")]
    #[doc(hidden)]
    pub fn profile_anthropic(
        &self,
        request: &AnthropicMessages,
        prices: Option<&crate::PriceSheet>,
    ) -> Result<crate::RequestProfile, Error> {
        let mut cap = crate::request::SectionCapture::default();
        let (labels, mut count) = if self.model.backend == Backend::Claude {
            let count = self.anthropic_with_capture(request, Some(&mut cap))?;
            let mut labels = Request {
                system: request.system.as_ref().map(|_| Vec::new()),
                messages: Vec::with_capacity(request.messages.len()),
                tools: request
                    .tools
                    .iter()
                    .map(|tool| ToolDefinition {
                        name: tool.name.clone(),
                        ..Default::default()
                    })
                    .collect(),
                response_format: request.response_format()?.map(|_| Value::Null),
            };
            for m in &request.messages {
                labels.messages.push(Message {
                    role: m.role()?,
                    ..Default::default()
                });
            }
            (labels, count)
        } else {
            let (canonical, controls) = request.prepare_canonical()?;
            let count =
                self.anthropic_as_canonical(request, &canonical, controls, Some(&mut cap))?;
            (canonical, count)
        };
        if count.cached_input_tokens.is_some() {
            count.warnings.push(
                "Cache markers indicate eligible input. Pricing assumes ordinary input rates because actual cache reads or writes are unknown.".into(),
            );
        }
        self.profile_from_count(
            &labels,
            prices,
            count,
            cap,
            crate::request::templates::SystemForm::Canonical,
        )
    }

    /// Count an Anthropic Messages API payload with itemized modality & tool breakdown.
    pub fn anthropic_messages_detailed(
        &self,
        request: &AnthropicMessages,
    ) -> Result<RequestCount, Error> {
        self.anthropic_with_capture(request, None)
    }

    fn anthropic_with_capture(
        &self,
        request: &AnthropicMessages,
        mut capture: Option<&mut crate::request::SectionCapture>,
    ) -> Result<RequestCount, Error> {
        let document_rates = documents::DocumentRates::for_model(&self.model.id);
        let controls = request.validate_context(document_rates.is_some())?;
        if self.model.backend != Backend::Claude {
            return Err(Error::Unsupported(format!(
                "Anthropic Messages for {}",
                self.model.id
            )));
        }
        if request
            .model
            .as_deref()
            .is_some_and(|id| !self.matches_model(id))
        {
            return Err(Error::Invalid("request model differs from counter".into()));
        }
        if request.messages.is_empty() {
            return Err(Error::Invalid(
                "Anthropic Messages requires at least one message".into(),
            ));
        }
        let response_format = request.response_format()?;
        // Preserve the calibrated single-user path when applicable.
        let plain_user = request.single_user_text(self, response_format);
        let mut result = if request.system.is_none()
            && let Some(text) = plain_user.as_deref()
        {
            let mut count = crate::request::single_user_request_count(self, text, true)?;
            if let Some(prefix) = request.text_breakpoint(text) {
                count.cached_input_tokens = Some(if prefix.len() == text.len() {
                    count.total
                } else {
                    self.user_message(prefix)?.tokens.min(count.total)
                });
            }
            if let Some(cap) = capture.as_deref_mut() {
                cap.messages.push(CountBreakdown {
                    text: count.breakdown.text,
                    ..Default::default()
                });
                cap.additive_messages = true;
            }
            count
        } else {
            count_anthropic_single_pass(
                self,
                request,
                response_format,
                plain_user.as_deref(),
                document_rates,
                capture,
            )?
        };
        // Budget and effort can change the rendered prompt. Do not charge
        // the requested output budget as input tokens.
        let mut manual = false;
        if request.has_thinking_controls() {
            result.quality = Quality::Estimate;
            manual = request.system.is_none()
                && result.cached_input_tokens.is_none()
                && request.measured_manual_thinking(
                    &self.model.id,
                    plain_user.is_some(),
                    response_format,
                );
            if manual {
                add_tokens(&mut result.breakdown.framing, 29)?;
                result.total = result.breakdown.checked_total()?;
                result
                    .warnings
                    .push("anthropic_manual_thinking_overhead_estimated".into());
            } else {
                result
                    .warnings
                    .push("anthropic_thinking_configuration_not_counted".into());
            }
        }
        if !request.betas.is_empty() {
            result.quality = Quality::Estimate;
            const INTERLEAVED: &str = "interleaved-thinking-2025-05-14";
            let mut uncounted = request.betas.iter().any(|s| s != INTERLEAVED);
            if request.betas.iter().any(|s| s == INTERLEAVED) {
                match request.interleaved_overhead(&self.model.id, manual) {
                    Some(0) => {}
                    Some(tokens) => {
                        add_tokens(&mut result.breakdown.framing, tokens)?;
                        result.total = result.breakdown.checked_total()?;
                        result
                            .warnings
                            .push("anthropic_interleaved_thinking_overhead_estimated".into());
                    }
                    None => uncounted = true,
                }
            }
            if uncounted {
                result
                    .warnings
                    .push("anthropic_beta_configuration_not_counted".into());
            }
        }
        result.warnings.extend(controls);
        Ok(result)
    }

    /// Count an Anthropic Messages API payload.
    pub fn anthropic_messages(&self, request: &AnthropicMessages) -> Result<Count, Error> {
        Ok(self.anthropic_messages_detailed(request)?.to_count())
    }
}
