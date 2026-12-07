//! Single-user and multi-turn checkpoint prompt templates.
use crate::request::{CountBreakdown, Request, RequestCount, Role, count_part};
use crate::{Count, Counter, Engine, Error, Quality, artifact};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TemplateStyle {
    KimiK2,
    KimiK3,
    MistralTekken,
    Qwen,
    NemotronContentSafety,
    Ergo,
    Gemini4Vertex,
    DeepseekV4_1,
    Glm5Flash,
    Gemma4,
    LfmChat,
}

#[derive(Debug, Clone, Copy, Deserialize)]
pub(crate) struct ObservedFrame<'a> {
    pub protocol: &'a str,
    pub overhead: u64,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct UserTemplate {
    pub style: TemplateStyle,
    /// Count of the fixed tokens outside the isolated message segment.
    pub fixed_tokens: u64,
    /// Digest of the checkpoint template or public framing measurements.
    pub sha256: String,
}

fn plain_text_only(parts: &[crate::request::ContentPart]) -> Option<String> {
    let mut buf = String::new();
    for p in parts {
        match p {
            crate::request::ContentPart::Text { text } => buf.push_str(text),
            _ => return None,
        }
    }
    Some(buf)
}

pub(crate) fn has_concatenated_template(counter: &Counter) -> bool {
    let Some(repo) = counter.model().artifact.as_deref() else {
        return false;
    };
    let Some(template) = artifact(repo).and_then(|pin| pin.user_template.as_ref()) else {
        return false;
    };
    matches!(
        template.style,
        TemplateStyle::Ergo
            | TemplateStyle::Qwen
            | TemplateStyle::DeepseekV4_1
            | TemplateStyle::Glm5Flash
            | TemplateStyle::KimiK2
            | TemplateStyle::KimiK3
            | TemplateStyle::LfmChat
    ) || (matches!(template.style, TemplateStyle::Gemma4) && counter.model().single_user)
}

pub(crate) fn count_open_weight_canonical(
    counter: &Counter,
    request: &Request,
    need_text_split: bool,
) -> Option<Result<RequestCount, Error>> {
    let repo = counter.model().artifact.as_deref()?;
    let pin = artifact(repo)?;
    let template = pin.user_template.as_ref()?;
    match template.style {
        TemplateStyle::Ergo => Some(count_ergo(counter, request, need_text_split)),
        TemplateStyle::Qwen => Some(count_chatml_family(
            counter,
            request,
            "qwen_chatml",
            true,
            need_text_split,
        )),
        TemplateStyle::DeepseekV4_1 => Some(count_deepseek(counter, request, need_text_split)),
        TemplateStyle::Glm5Flash => Some(count_glm(counter, request, need_text_split)),
        TemplateStyle::MistralTekken => Some(count_mistral(counter, request)),
        TemplateStyle::KimiK2 | TemplateStyle::KimiK3 => Some(count_chatml_family(
            counter,
            request,
            "kimi_chat",
            false,
            need_text_split,
        )),
        TemplateStyle::Gemma4 if counter.model().single_user => Some(count_gemma4(
            counter,
            request,
            template.fixed_tokens,
            need_text_split,
        )),
        TemplateStyle::LfmChat => Some(count_lfm_chat(counter, request, need_text_split)),
        _ => None,
    }
}

fn count_ergo(
    counter: &Counter,
    request: &Request,
    need_text_split: bool,
) -> Result<RequestCount, Error> {
    if !counter.has_hf_engine() {
        return Err(Error::Artifact(
            "install the Amazon-FMR/Ergo tokenizer to count chat".into(),
        ));
    }
    let has_system = request.system.is_some()
        || request
            .messages
            .iter()
            .any(|m| matches!(m.role, Role::System | Role::Developer));
    let mut breakdown = CountBreakdown::default();
    let mut warnings = Vec::new();
    let mut rendered = String::new();

    if let Some(sys) = &request.system {
        let mut sys_text = String::new();
        for p in sys {
            match p {
                crate::request::ContentPart::Text { text } => sys_text.push_str(text),
                other => count_part(counter, other, &mut breakdown, &mut warnings)?,
            }
        }
        rendered.push_str("System<ctrl0>");
        rendered.push_str(&sys_text);
        rendered.push_str("<ctrl100>");
    }

    for msg in &request.messages {
        let role = match msg.role {
            Role::System | Role::Developer => "System",
            Role::User => "User",
            Role::Assistant => "Assistant",
            Role::Tool => "Tool",
        };
        if !has_system || !rendered.is_empty() {
            rendered.push('\n');
        }
        rendered.push_str(role);
        rendered.push_str("<ctrl0>");
        if msg.role == Role::Assistant {
            rendered.push_str("<ctrl1>");
            rendered.push_str(msg.reasoning_content.as_deref().unwrap_or(""));
            rendered.push_str("<ctrl2>");
        }
        for p in &msg.content {
            match p {
                crate::request::ContentPart::Text { text } => rendered.push_str(text),
                other => count_part(counter, other, &mut breakdown, &mut warnings)?,
            }
        }
        for call in &msg.tool_calls {
            rendered.push_str(&call.name);
            rendered.push(':');
            rendered.push_str(&call.arguments);
        }
        rendered.push_str("<ctrl100>");
    }
    rendered.push_str("\nAssistant<ctrl0><ctrl1>");

    let raw_text_only: u64 = if need_text_split {
        request
            .system
            .iter()
            .flatten()
            .chain(request.messages.iter().flat_map(|m| &m.content))
            .filter_map(|p| match p {
                crate::request::ContentPart::Text { text } => Some(text.as_str()),
                _ => None,
            })
            .try_fold(0u64, |acc, t| Ok::<_, Error>(acc + counter.text_tokens(t)?))?
    } else {
        0
    };

    let rendered_tokens = counter.text_tokens(&rendered)? + if !has_system { 40 } else { 0 };
    breakdown.text = raw_text_only.min(rendered_tokens);
    breakdown.framing = rendered_tokens.saturating_sub(breakdown.text);
    if !request.tools.is_empty() {
        breakdown.tools = crate::request::openai::count_tool_definitions(counter, &request.tools)?;
    }
    if let Some(schema) = &request.response_format {
        breakdown.response_format = counter.text_tokens(&schema.to_string())?;
    }
    let exact_template = request.tools.is_empty()
        && request.response_format.is_none()
        && request
            .messages
            .iter()
            .all(|m| m.tool_calls.is_empty() && m.role != Role::Tool)
        && breakdown.images == 0
        && breakdown.audio == 0
        && breakdown.pdf == 0
        && breakdown.video == 0;
    Ok(RequestCount {
        total: breakdown.total(),
        quality: if exact_template && counter.model().backend == crate::Backend::Artifact {
            Quality::Exact
        } else {
            Quality::Estimate
        },
        method: "ergo_chat/generation_prompt_e97f1384".into(),
        breakdown,
        warnings,
    })
}

fn count_chatml_family(
    counter: &Counter,
    request: &Request,
    label: &str,
    require_hf: bool,
    need_text_split: bool,
) -> Result<RequestCount, Error> {
    if require_hf && !counter.has_hf_engine() {
        return Err(Error::Artifact(format!(
            "install the tokenizer for {} to count multi-turn chat",
            counter.model().id
        )));
    }
    let mut breakdown = CountBreakdown::default();
    let mut warnings = Vec::new();
    let mut rendered = String::new();
    let mut raw_text = 0u64;

    if let Some(sys) = &request.system {
        rendered.push_str("<|im_start|>system\n");
        for p in sys {
            match p {
                crate::request::ContentPart::Text { text } => {
                    if need_text_split {
                        raw_text += counter.text_tokens(text)?;
                    }
                    rendered.push_str(text);
                }
                other => count_part(counter, other, &mut breakdown, &mut warnings)?,
            }
        }
        rendered.push_str("<|im_end|>\n");
    }
    for msg in &request.messages {
        let role = match msg.role {
            Role::Developer => "system",
            other => other.as_str(),
        };
        rendered.push_str("<|im_start|>");
        rendered.push_str(role);
        rendered.push('\n');
        for p in &msg.content {
            match p {
                crate::request::ContentPart::Text { text } => {
                    if need_text_split {
                        raw_text += counter.text_tokens(text)?;
                    }
                    rendered.push_str(text);
                }
                other => count_part(counter, other, &mut breakdown, &mut warnings)?,
            }
        }
        for call in &msg.tool_calls {
            let chunk = format!(
                "<tool_call>\n{{\"name\":\"{}\",\"arguments\":{}}}\n</tool_call>",
                call.name, call.arguments
            );
            breakdown.tools += counter.text_tokens(&chunk)?;
        }
        rendered.push_str("<|im_end|>\n");
    }
    rendered.push_str("<|im_start|>assistant\n");
    let rendered_tokens = counter.text_tokens(&rendered)?;
    breakdown.text = raw_text.min(rendered_tokens);
    breakdown.framing = rendered_tokens.saturating_sub(breakdown.text);
    if !request.tools.is_empty() {
        breakdown.tools += crate::request::openai::count_tool_definitions(counter, &request.tools)?;
    }
    if let Some(schema) = &request.response_format {
        breakdown.response_format = counter.text_tokens(&schema.to_string())?;
    }
    Ok(RequestCount {
        total: breakdown.total(),
        quality: Quality::Estimate,
        method: format!("request:{label}/{}", counter.text_method()),
        breakdown,
        warnings,
    })
}

fn count_tagged_template(
    counter: &Counter,
    request: &Request,
    label: &str,
    prefix_tokens: u64,
    role_marker: fn(Role) -> &'static str,
    generation_prompt: &str,
    need_text_split: bool,
) -> Result<RequestCount, Error> {
    if !counter.has_hf_engine() {
        return Err(Error::Artifact(format!(
            "install the tokenizer for {} to count multi-turn chat",
            counter.model().id
        )));
    }
    let mut breakdown = CountBreakdown::default();
    let mut warnings = Vec::new();
    let mut rendered = String::new();
    let mut raw_text = 0u64;
    if let Some(sys) = &request.system {
        rendered.push_str(role_marker(Role::System));
        for p in sys {
            match p {
                crate::request::ContentPart::Text { text } => {
                    if need_text_split {
                        raw_text += counter.text_tokens(text)?;
                    }
                    rendered.push_str(text);
                }
                other => count_part(counter, other, &mut breakdown, &mut warnings)?,
            }
        }
    }
    for msg in &request.messages {
        rendered.push_str(role_marker(msg.role));
        for p in &msg.content {
            match p {
                crate::request::ContentPart::Text { text } => {
                    if need_text_split {
                        raw_text += counter.text_tokens(text)?;
                    }
                    rendered.push_str(text);
                }
                other => count_part(counter, other, &mut breakdown, &mut warnings)?,
            }
        }
        for call in &msg.tool_calls {
            breakdown.tools +=
                4 + counter.text_tokens(&call.name)? + counter.text_tokens(&call.arguments)?;
        }
    }
    rendered.push_str(generation_prompt);
    let rendered_tokens = counter.text_tokens(&rendered)? + prefix_tokens;
    breakdown.text = raw_text.min(rendered_tokens);
    breakdown.framing = rendered_tokens.saturating_sub(breakdown.text);
    if !request.tools.is_empty() {
        breakdown.tools += crate::request::openai::count_tool_definitions(counter, &request.tools)?;
    }
    if let Some(schema) = &request.response_format {
        breakdown.response_format = counter.text_tokens(&schema.to_string())?;
    }
    Ok(RequestCount {
        total: breakdown.total(),
        quality: Quality::Estimate,
        method: format!("request:{label}/{}", counter.text_method()),
        breakdown,
        warnings,
    })
}

fn count_deepseek(
    counter: &Counter,
    request: &Request,
    need_text_split: bool,
) -> Result<RequestCount, Error> {
    count_tagged_template(
        counter,
        request,
        "deepseek_chat",
        1,
        |role| match role {
            Role::System | Role::Developer => "",
            Role::User | Role::Tool => "<｜User｜>",
            Role::Assistant => "<｜Assistant｜>",
        },
        "<｜Assistant｜>",
        need_text_split,
    )
}

fn count_glm(
    counter: &Counter,
    request: &Request,
    need_text_split: bool,
) -> Result<RequestCount, Error> {
    count_tagged_template(
        counter,
        request,
        "glm_chat",
        2,
        |role| match role {
            Role::System | Role::Developer => "<|system|>",
            Role::User => "<|user|>",
            Role::Assistant => "<|assistant|>",
            Role::Tool => "<|observation|>",
        },
        "<|assistant|>",
        need_text_split,
    )
}

fn count_mistral(counter: &Counter, request: &Request) -> Result<RequestCount, Error> {
    if !matches!(counter.engine.as_ref(), Engine::Ranked(_)) {
        return Err(Error::Artifact(format!(
            "install the Tekken tokenizer for {} to count multi-turn chat",
            counter.model().id
        )));
    }
    // Single-user plain text delegates to the verified mistral-common profile.
    if request.system.is_none()
        && request.tools.is_empty()
        && request.response_format.is_none()
        && let [msg] = request.messages.as_slice()
        && msg.role == Role::User
        && msg.tool_calls.is_empty()
        && let Some(text) = plain_text_only(&msg.content)
    {
        return crate::request::single_user_request_count(counter, &text);
    }
    let mut breakdown = CountBreakdown::default();
    let mut warnings = Vec::new();
    breakdown.framing += 1; // BOS
    if let Some(sys) = &request.system {
        breakdown.framing += 2; // [SYSTEM_PROMPT] ... [/SYSTEM_PROMPT]
        for p in sys {
            count_part(counter, p, &mut breakdown, &mut warnings)?;
        }
    }
    for msg in &request.messages {
        breakdown.framing += match msg.role {
            Role::System | Role::Developer => 2,
            Role::User => 2,      // [INST] ... [/INST]
            Role::Assistant => 1, // EOS
            Role::Tool => 2,      // [TOOL_RESULTS] ... [/TOOL_RESULTS]
        };
        for p in &msg.content {
            count_part(counter, p, &mut breakdown, &mut warnings)?;
        }
        for call in &msg.tool_calls {
            breakdown.tools +=
                3 + counter.text_tokens(&call.name)? + counter.text_tokens(&call.arguments)?;
        }
    }
    if !request.tools.is_empty() {
        let serialized =
            serde_json::to_string(&request.tools).map_err(|e| Error::Invalid(e.to_string()))?;
        breakdown.tools += crate::request::memoized_count(
            counter,
            "mistral_tools",
            serialized.as_bytes(),
            || Ok(2 + counter.text_tokens(&serialized)?),
        )?;
    }
    if let Some(schema) = &request.response_format {
        breakdown.response_format = counter.text_tokens(&schema.to_string())?;
    }
    Ok(RequestCount {
        total: breakdown.total(),
        quality: Quality::Estimate,
        method: format!("request:mistral_tekken/{}", counter.text_method()),
        breakdown,
        warnings,
    })
}

fn count_gemma4(
    counter: &Counter,
    request: &Request,
    fixed_tokens: u64,
    need_text_split: bool,
) -> Result<RequestCount, Error> {
    if !counter.has_hf_engine() {
        return Err(Error::Artifact(format!(
            "install the tokenizer for {} to count multi-turn chat",
            counter.model().id
        )));
    }
    let trim = |c: char| c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c);
    let mut breakdown = CountBreakdown::default();
    let mut warnings = Vec::new();
    let mut rendered = String::from("<bos>");
    let mut raw_text = 0u64;

    let mut msg_start = 0usize;
    if let Some(sys) = &request.system {
        let mut sys_text = String::new();
        for p in sys {
            match p {
                crate::request::ContentPart::Text { text } => {
                    if need_text_split {
                        raw_text += counter.text_tokens(text)?;
                    }
                    sys_text.push_str(text);
                }
                other => count_part(counter, other, &mut breakdown, &mut warnings)?,
            }
        }
        rendered.push_str("<|turn>system\n");
        rendered.push_str(sys_text.trim_matches(trim));
        rendered.push_str("<turn|>\n");
    } else if let Some(first) = request.messages.first()
        && matches!(first.role, Role::System | Role::Developer)
    {
        let mut sys_text = String::new();
        for p in &first.content {
            match p {
                crate::request::ContentPart::Text { text } => {
                    if need_text_split {
                        raw_text += counter.text_tokens(text)?;
                    }
                    sys_text.push_str(text);
                }
                other => count_part(counter, other, &mut breakdown, &mut warnings)?,
            }
        }
        rendered.push_str("<|turn>system\n");
        rendered.push_str(sys_text.trim_matches(trim));
        rendered.push_str("<turn|>\n");
        msg_start = 1;
    }

    for msg in &request.messages[msg_start..] {
        let role = match msg.role {
            Role::Assistant => "model",
            Role::System | Role::Developer => "system",
            Role::User | Role::Tool => "user",
        };
        rendered.push_str("<|turn>");
        rendered.push_str(role);
        rendered.push('\n');
        if msg.role == Role::Assistant
            && let Some(reasoning) = &msg.reasoning_content
        {
            rendered.push_str("<|channel>thought\n");
            rendered.push_str(reasoning);
            rendered.push_str("<channel|>");
        }
        let mut msg_text = String::new();
        for p in &msg.content {
            match p {
                crate::request::ContentPart::Text { text } => {
                    if need_text_split {
                        raw_text += counter.text_tokens(text)?;
                    }
                    msg_text.push_str(text);
                }
                other => count_part(counter, other, &mut breakdown, &mut warnings)?,
            }
        }
        if msg.role == Role::Tool {
            rendered.push_str("<|tool_response>");
            rendered.push_str(&msg_text);
            rendered.push_str("<tool_response|>");
        } else if msg.role == Role::Assistant {
            rendered.push_str(&msg_text);
        } else {
            rendered.push_str(msg_text.trim_matches(trim));
        }
        for call in &msg.tool_calls {
            let chunk = format!("<|call>call:{}{{{}}}<call|>", call.name, call.arguments);
            breakdown.tools += counter.text_tokens(&chunk)?;
        }
        rendered.push_str("<turn|>\n");
    }

    rendered.push_str("<|turn>model\n");
    // Larger Gemma 4 checkpoints (12B/26B/31B) append empty thought tags when enable_thinking=false.
    if fixed_tokens == 9 {
        rendered.push_str("<|channel>thought\n<channel|>");
    }

    let rendered_tokens = counter.text_tokens(&rendered)?;
    breakdown.text = raw_text.min(rendered_tokens);
    breakdown.framing = rendered_tokens.saturating_sub(breakdown.text);
    if !request.tools.is_empty() {
        breakdown.tools += crate::request::openai::count_tool_definitions(counter, &request.tools)?;
    }
    if let Some(schema) = &request.response_format {
        breakdown.response_format = counter.text_tokens(&schema.to_string())?;
    }
    let repo = counter.model().artifact.as_deref();
    let exact_template = repo == Some(counter.model().id.as_str())
        && request.tools.is_empty()
        && request.response_format.is_none()
        && request
            .messages
            .iter()
            .all(|m| m.tool_calls.is_empty() && m.role != Role::Tool)
        && breakdown.images == 0
        && breakdown.audio == 0
        && breakdown.pdf == 0
        && breakdown.video == 0;
    Ok(RequestCount {
        total: breakdown.total(),
        quality: if exact_template {
            Quality::Exact
        } else {
            Quality::Estimate
        },
        method: format!("request:gemma4_chat/{}", counter.text_method()),
        breakdown,
        warnings,
    })
}

fn count_lfm_chat(
    counter: &Counter,
    request: &Request,
    need_text_split: bool,
) -> Result<RequestCount, Error> {
    if !counter.has_hf_engine() {
        return Err(Error::Artifact(format!(
            "install the tokenizer for {} to count multi-turn chat",
            counter.model().id
        )));
    }
    let mut breakdown = CountBreakdown::default();
    let mut warnings = Vec::new();
    let mut rendered = String::from("<|startoftext|>");
    let mut raw_text = 0u64;

    if let Some(sys) = &request.system {
        rendered.push_str("<|im_start|>system\n");
        for p in sys {
            match p {
                crate::request::ContentPart::Text { text } => {
                    if need_text_split {
                        raw_text += counter.text_tokens(text)?;
                    }
                    rendered.push_str(text);
                }
                other => count_part(counter, other, &mut breakdown, &mut warnings)?,
            }
        }
        rendered.push_str("<|im_end|>\n");
    }
    for msg in &request.messages {
        let role = match msg.role {
            Role::Developer => "system",
            other => other.as_str(),
        };
        rendered.push_str("<|im_start|>");
        rendered.push_str(role);
        rendered.push('\n');
        if msg.role == Role::Assistant
            && let Some(reasoning) = &msg.reasoning_content
        {
            rendered.push_str("<think>");
            rendered.push_str(reasoning);
            rendered.push_str("</think>");
        }
        for p in &msg.content {
            match p {
                crate::request::ContentPart::Text { text } => {
                    if need_text_split {
                        raw_text += counter.text_tokens(text)?;
                    }
                    rendered.push_str(text);
                }
                other => count_part(counter, other, &mut breakdown, &mut warnings)?,
            }
        }
        for call in &msg.tool_calls {
            let chunk = format!(
                "<|tool_call_start|>[{}({})]<|tool_call_end|>",
                call.name, call.arguments
            );
            breakdown.tools += counter.text_tokens(&chunk)?;
        }
        rendered.push_str("<|im_end|>\n");
    }
    rendered.push_str("<|im_start|>assistant\n<think>");

    let rendered_tokens = counter.text_tokens(&rendered)?;
    breakdown.text = raw_text.min(rendered_tokens);
    breakdown.framing = rendered_tokens.saturating_sub(breakdown.text);
    if !request.tools.is_empty() {
        breakdown.tools += crate::request::openai::count_tool_definitions(counter, &request.tools)?;
    }
    if let Some(schema) = &request.response_format {
        breakdown.response_format = counter.text_tokens(&schema.to_string())?;
    }
    let repo = counter.model().artifact.as_deref();
    let exact_template = repo == Some(counter.model().id.as_str())
        && request.tools.is_empty()
        && request.response_format.is_none()
        && request
            .messages
            .iter()
            .all(|m| m.tool_calls.is_empty() && m.role != Role::Tool)
        && breakdown.images == 0
        && breakdown.audio == 0
        && breakdown.pdf == 0
        && breakdown.video == 0;
    Ok(RequestCount {
        total: breakdown.total(),
        quality: if exact_template {
            Quality::Exact
        } else {
            Quality::Estimate
        },
        method: format!("request:lfm_chat/{}", counter.text_method()),
        breakdown,
        warnings,
    })
}

impl Counter {
    /// Count a complete speech synthesis input with a checkpoint-defined preset voice.
    pub fn speech_request(&self, text: &str, voice: &str) -> Result<Count, Error> {
        let pin = self.model.artifact.as_deref().and_then(artifact);
        let voices = pin.and_then(|p| p.speech_voices.as_ref()).ok_or_else(|| {
            Error::Unsupported(format!("preset speech voices for {}", self.model.id))
        })?;
        let positions = voices
            .get(voice)
            .ok_or_else(|| Error::Invalid(format!("unknown preset voice {voice}")))?;
        if !matches!(self.engine.as_ref(), Engine::Ranked(_)) {
            return Err(Error::Artifact(format!(
                "install the speech tokenizer for {}",
                self.model.id
            )));
        }
        let content = self.text(text)?;
        // BOS, reference BEGIN_AUDIO, TEXT_TO_AUDIO, AUDIO_TO_TEXT, output BEGIN_AUDIO.
        Ok(Count {
            tokens: content.tokens + positions + 5,
            quality: content.quality,
            method: format!("speech_request:mistral_common:{voice}:{}", content.method),
        })
    }

    /// Count a text-only single-user request on the route’s measured API or checkpoint.
    /// Checkpoint templates include the generation prompt. External vocabulary profiles require the pinned tokenizer.
    pub fn user_message(&self, text: &str) -> Result<Count, Error> {
        if self.model.single_user {
            let claude_tokens = match self.engine.as_ref() {
                Engine::ClaudeModern(tokenizer) => Some(tokenizer.token_count(text) as u64),
                Engine::ClaudeLegacy => Some(crate::backends::claude_legacy::message_count(text)),
                _ => None,
            };
            if let Some(tokens) = claude_tokens {
                if text.is_empty() {
                    return Err(Error::Invalid("empty Claude user message".into()));
                }
                return Ok(Count {
                    tokens,
                    method: format!("single_user:anthropic_messages:{}", self.method),
                    quality: Quality::Estimate,
                });
            }
        }
        if let Some(frame) = crate::catalog::observed_user_frame(&self.model) {
            if self.model.artifact.is_some() && matches!(self.engine.as_ref(), Engine::Bpe(_)) {
                return Err(Error::Artifact(format!(
                    "install the tokenizer for {}",
                    self.model.id
                )));
            }
            return Ok(Count {
                tokens: self.text_tokens(text)? + frame.overhead,
                method: format!("single_user:{}:{}", frame.protocol, self.method),
                quality: Quality::Estimate,
            });
        }
        let (repo, profile) = self
            .model
            .artifact
            .as_deref()
            .filter(|_| self.model.single_user)
            .and_then(|repo| Some((repo, artifact(repo)?.user_template.as_ref()?)))
            .ok_or_else(|| {
                Error::Unsupported(format!("single-user template for {}", self.model.id))
            })?;
        let trim = |c: char| c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c);
        let (content, prefix) = match (self.engine.as_ref(), profile.style) {
            (Engine::Kimi(bpe), TemplateStyle::KimiK2) => (
                crate::backends::ranked::kimi_k2_message_content(bpe, text) as u64,
                "single_user:kimi_k2",
            ),
            (Engine::Kimi(bpe), TemplateStyle::KimiK3) => (
                crate::backends::ranked::kimi_count(bpe, text) as u64,
                "single_user:kimi_k3_default_max",
            ),
            (Engine::Ranked(_), TemplateStyle::MistralTekken) => {
                (self.text_tokens(text)?, "single_user:mistral_common")
            }
            #[cfg(any(feature = "native-spm", feature = "portable-spm"))]
            (Engine::Gemini4(sp), TemplateStyle::Gemini4Vertex) => {
                if text.is_empty() {
                    return Err(Error::Invalid("empty Gemini user message".into()));
                }
                (
                    crate::backends::gemini4::count(
                        sp,
                        crate::backends::gemini4::message_content(text),
                    )?,
                    "single_user:vertex",
                )
            }
            (_, TemplateStyle::DeepseekV4_1) if self.has_hf_engine() => {
                if text.contains("<｜deepseek_image｜>") {
                    return Err(Error::Invalid(
                        "DeepSeek requires an image content block for its image placeholder".into(),
                    ));
                }
                let segment = format!("<｜User｜>{text}<｜Assistant｜>");
                (self.text_tokens(&segment)?, "single_user")
            }
            (_, TemplateStyle::Glm5Flash) if self.has_hf_engine() => {
                let segment = format!("<|user|>{text}<|assistant|>");
                (self.text_tokens(&segment)?, "single_user")
            }
            (_, TemplateStyle::Ergo) if self.has_hf_engine() => {
                let segment = format!("<ctrl0>{text}<ctrl100>");
                (self.text_tokens(&segment)?, "single_user")
            }
            (_, TemplateStyle::Qwen) if self.has_hf_engine() => {
                let text = text.trim_matches(trim);
                if text.starts_with("<tool_response>") && text.ends_with("</tool_response>") {
                    return Err(Error::Invalid(
                        "Qwen's template requires a user query".into(),
                    ));
                }
                let segment = format!("<|im_start|>user\n{text}<|im_end|>");
                (self.text_tokens(&segment)?, "single_user")
            }
            (_, TemplateStyle::NemotronContentSafety) if self.has_hf_engine() => {
                let text = text.trim_matches(trim);
                let segment = format!("\nuser: {text}\n<END CONVERSATION>\n");
                (self.text_tokens(&segment)?, "single_user")
            }
            (_, TemplateStyle::Gemma4) if self.has_hf_engine() => {
                let text = text.trim_matches(trim);
                let segment = format!("<|turn>user\n{text}<turn|>");
                (self.text_tokens(&segment)?, "single_user")
            }
            (_, TemplateStyle::LfmChat) if self.has_hf_engine() => {
                let segment = format!("<|im_start|>user\n{text}<|im_end|>");
                (self.text_tokens(&segment)?, "single_user")
            }
            _ => {
                return Err(Error::Artifact(format!(
                    "install {repo} to count this prompt"
                )));
            }
        };
        let tokens = content + profile.fixed_tokens;
        Ok(Count {
            tokens,
            quality: if self.model.id == repo {
                Quality::Exact
            } else {
                Quality::Estimate
            },
            method: format!("{prefix}:{}:{}", profile.sha256, self.method),
        })
    }
}
