//! Single-user and multi-turn checkpoint prompt templates.
use crate::request::{
    ContentPart, CountBreakdown, Request, RequestCount, Role, add_tokens, count_part,
};
use crate::{Count, Counter, Engine, Error, Quality, artifact};
use serde::{Deserialize, Serialize};

const KANANA_OMNI: &str = "kakaocorp/kanana-2-o-1.3b";
const AION: &str = "microsoft/Aion-1.0-Instruct-2.3B";
// The template rejects these even inside a larger string. They are
// nevertheless valid input to the raw checkpoint tokenizer.
const AION_CONTROLS: [&str; 10] = [
    "<|system|>",
    "<|user|>",
    "<|assistant|>",
    "<|end|>",
    "<|endofprompt|>",
    "<|tool|>",
    "<|/tool|>",
    "<|tool_call|>",
    "<|/tool_call|>",
    "<|tool_response|>",
];

// Kakao's processor consumes these placeholders before tokenization.
// Raw text APIs still accept their literal spellings.
fn check_kanana_text(text: &str) -> Result<(), Error> {
    if text.contains("<|")
        && [
            "<|vision_start|>",
            "<|vision_end|>",
            "<|image_pad|>",
            "<|video_pad|>",
            "<|audio_start|>",
            "<|audio_end|>",
            "<|audio_pad|>",
        ]
        .iter()
        .any(|m| text.contains(m))
    {
        return Err(Error::Invalid(
            "the Kanana template reserves media markers for content blocks".into(),
        ));
    }
    Ok(())
}

/// Checkpoint chat-template rendering family.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TemplateStyle {
    /// Moonshot Kimi K2 chat template.
    KimiK2,
    /// Moonshot Kimi K3 chat template.
    KimiK3,
    /// Mistral Tekken `mistral-common` chat template.
    MistralTekken,
    /// Qwen ChatML (`<|im_start|>...<|im_end|>`) template.
    Qwen,
    /// Qwen4 checkpoint protocol, default high effort with one ordinary-text user segment.
    Qwen4,
    /// SK Telecom A.X-4.0 default user turn.
    Ax4,
    /// SK Telecom A.X-K1 and A.X-K2 default user turn with thinking disabled.
    AxK,
    /// NVIDIA Nemotron Content Safety template.
    NemotronContentSafety,
    /// Amazon Ergo (`<ctrl0>...<ctrl100>`) chat template.
    Ergo,
    /// Google Vertex Gemini 4 single-user framing.
    Gemini4Vertex,
    /// DeepSeek V4.1 (`<｜User｜>` / `<｜Assistant｜>`) chat template.
    DeepseekV4_1,
    /// Z.ai GLM-5 Flash (`<|user|>` / `<|assistant|>`) chat template.
    Glm5Flash,
    /// Google Gemma 4 (`<|turn>...<turn|>`) chat template.
    Gemma4,
    /// LiquidAI LFM3 / LFM2.5 ChatML + `<think>` template.
    LfmChat,
    /// One text segment with checkpoint-specific boundaries and whitespace handling.
    Delimited,
    /// Kanana 2 single-user template with trimmed content.
    Kanana,
}

#[derive(Debug, Clone, Copy, Deserialize)]
pub(crate) struct ObservedFrame<'a> {
    pub protocol: &'a str,
    pub overhead: u64,
}

/// Verified single-user prompt template metadata stored on a pinned [`crate::Artifact`].
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UserTemplate {
    /// Template rendering family.
    pub style: TemplateStyle,
    /// Count of the fixed tokens outside the isolated message segment.
    pub fixed_tokens: u64,
    /// Digest of the checkpoint template or public framing measurements.
    pub sha256: String,
    /// Text immediately surrounding the input in a delimited prompt. Encode
    /// these strings with the body so that whitespace and merges are preserved.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delimiters: Option<[String; 2]>,
    /// Apply the template's Python-style strip to the delimited input.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub trim: bool,
    /// The checkpoint only accepts strings or renders a list of parts differently.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub scalar_only: bool,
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

pub(crate) fn uses_open_weight_template(counter: &Counter) -> bool {
    if !counter.model().single_user {
        return false;
    }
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
            | TemplateStyle::MistralTekken
            | TemplateStyle::KimiK2
            | TemplateStyle::KimiK3
            | TemplateStyle::Gemma4
            | TemplateStyle::LfmChat
    )
}

pub(crate) fn count_open_weight_tool_call(
    counter: &Counter,
    style: TemplateStyle,
    call: &crate::request::ToolCall,
) -> Result<u64, Error> {
    match style {
        TemplateStyle::Ergo => {
            let chunk = format!("{}:{}", call.name, call.arguments);
            counter.text_tokens(&chunk)
        }
        TemplateStyle::Qwen => {
            let chunk = format!(
                "<tool_call>\n{{\"name\":\"{}\",\"arguments\":{}}}\n</tool_call>",
                call.name, call.arguments
            );
            counter.text_tokens(&chunk)
        }
        TemplateStyle::MistralTekken => {
            let mut n = 3u64;
            add_tokens(&mut n, counter.text_tokens(&call.name)?)?;
            add_tokens(&mut n, counter.text_tokens(&call.arguments)?)?;
            Ok(n)
        }
        TemplateStyle::DeepseekV4_1
        | TemplateStyle::Glm5Flash
        | TemplateStyle::KimiK2
        | TemplateStyle::KimiK3 => {
            let mut n = 4u64;
            add_tokens(&mut n, counter.text_tokens(&call.name)?)?;
            add_tokens(&mut n, counter.text_tokens(&call.arguments)?)?;
            Ok(n)
        }
        TemplateStyle::Gemma4 => {
            let trimmed_args = call.arguments.trim();
            let args_inner = trimmed_args
                .strip_prefix('{')
                .and_then(|s| s.strip_suffix('}'))
                .unwrap_or(trimmed_args);
            let chunk = format!("<|call>call:{}{{{}}}<call|>", call.name, args_inner);
            counter.text_tokens(&chunk)
        }
        TemplateStyle::LfmChat => {
            let chunk = format!(
                "<|tool_call_start|>[{}({})]<|tool_call_end|>",
                call.name, call.arguments
            );
            counter.text_tokens(&chunk)
        }
        _ => {
            let mut n = counter.text_tokens(&call.name)?;
            add_tokens(&mut n, counter.text_tokens(&call.arguments)?)?;
            Ok(n)
        }
    }
}

// Canonical requests use one text part for a scalar string. Chat and
// Responses can also supply a one-element array with different framing.
#[derive(Clone, Copy)]
pub(super) enum SystemForm {
    Canonical,
    Parts,
    // Only the initial system/developer block inserts spaces between text parts.
    Body,
}

pub(super) fn count_open_weight_canonical(
    counter: &Counter,
    request: &Request,
    need_text_split: bool,
    system_form: SystemForm,
) -> Option<Result<RequestCount, Error>> {
    if !counter.model().single_user {
        return None;
    }
    let repo = counter.model().artifact.as_deref()?;
    let pin = artifact(repo)?;
    let template = pin.user_template.as_ref()?;
    if repo == KANANA_OMNI
        && counter.has_hf_engine()
        && let Some(parts) = single_user_parts(request)
        && !matches!(parts, [] | [ContentPart::Text { .. }])
    {
        return Some(count_kanana_media(
            counter,
            parts,
            template,
            need_text_split,
        ));
    }
    // A hosted route can share the Qwen4 ranks and use a different frame.
    let ranked_scalar = template.style == TemplateStyle::Qwen4
        && counter.model().id == repo
        && matches!(counter.engine.as_ref(), Engine::Ranked(_));
    match template.style {
        // Only a single text input is eligible for an exact template count.
        TemplateStyle::Delimited
        | TemplateStyle::Kanana
        | TemplateStyle::Ax4
        | TemplateStyle::AxK
        | TemplateStyle::Qwen4
            if counter.has_hf_engine() || ranked_scalar =>
        {
            let [ContentPart::Text { text }] = single_user_parts(request)? else {
                return None;
            };
            let mut count = crate::request::single_user_request_count(
                counter,
                text,
                need_text_split && !ranked_scalar,
            );
            // Qwen4 leaves user text untouched. Recover its contribution
            // without running the same ranked BPE a second time.
            if ranked_scalar
                && need_text_split
                && let Ok(result) = &mut count
            {
                result.breakdown.text = result.total - template.fixed_tokens;
                result.breakdown.framing = template.fixed_tokens;
            }
            // Some templates stringify lists, reject them or render an empty
            // body. A server may instead unwrap the text before calling Jinja.
            if matches!(system_form, SystemForm::Parts)
                && template.scalar_only
                && let Ok(result) = &mut count
            {
                result.quality = Quality::Estimate;
                result
                    .warnings
                    .push("chat_template_content_shape_unverified".into());
            }
            Some(count)
        }
        TemplateStyle::Ergo => Some(count_ergo(counter, request, need_text_split)),
        TemplateStyle::Qwen => Some(count_chatml_family(
            counter,
            request,
            "qwen_chatml",
            true,
            template.fixed_tokens,
            need_text_split,
        )),
        TemplateStyle::DeepseekV4_1 => Some(count_deepseek(
            counter,
            request,
            template.fixed_tokens,
            need_text_split,
        )),
        TemplateStyle::Glm5Flash => Some(count_glm(
            counter,
            request,
            template.fixed_tokens,
            need_text_split,
        )),
        TemplateStyle::MistralTekken => Some(count_mistral(
            counter,
            request,
            template.fixed_tokens,
            need_text_split,
        )),
        TemplateStyle::KimiK2 | TemplateStyle::KimiK3 => Some(count_kimi(
            counter,
            request,
            template.fixed_tokens,
            need_text_split,
        )),
        TemplateStyle::Gemma4 => Some(count_gemma4(
            counter,
            request,
            template.fixed_tokens,
            need_text_split,
            system_form,
        )),
        TemplateStyle::LfmChat => Some(count_lfm_chat(counter, request, need_text_split)),
        _ => None,
    }
}

fn append_parts(
    counter: &Counter,
    parts: &[crate::request::ContentPart],
    out: &mut String,
    raw_text: &mut u64,
    need_text_split: bool,
    breakdown: &mut CountBreakdown,
    warnings: &mut Vec<String>,
) -> Result<(), Error> {
    let mut prev_was_non_text = false;
    for p in parts {
        match p {
            crate::request::ContentPart::Text { text } => {
                if prev_was_non_text && !out.is_empty() && !text.is_empty() {
                    out.push(' ');
                }
                if need_text_split {
                    add_tokens(raw_text, counter.text_tokens(text)?)?;
                }
                out.push_str(text);
                prev_was_non_text = false;
            }
            other => {
                count_part(counter, other, breakdown, warnings)?;
                prev_was_non_text = true;
            }
        }
    }
    Ok(())
}

fn is_plain_text_template(request: &Request, breakdown: &CountBreakdown) -> bool {
    let system_count = usize::from(request.system.is_some())
        + request
            .messages
            .iter()
            .filter(|m| matches!(m.role, Role::System | Role::Developer))
            .count();
    system_count <= 1
        && request.tools.is_empty()
        && request.response_format.is_none()
        && request.messages.iter().all(|m| {
            m.tool_calls.is_empty()
                && m.role != Role::Tool
                && m.name.is_none()
                && m.tool_call_id.is_none()
        })
        && breakdown.images == 0
        && breakdown.audio == 0
        && breakdown.pdf == 0
        && breakdown.video == 0
}

pub(super) fn single_user_parts(request: &Request) -> Option<&[ContentPart]> {
    if request.system.is_none()
        && request.tools.is_empty()
        && request.response_format.is_none()
        && let [msg] = request.messages.as_slice()
        && msg.role == Role::User
        && msg.tool_calls.is_empty()
        && msg.tool_call_id.is_none()
        && msg.name.is_none()
        && msg.reasoning_content.is_none()
    {
        return Some(&msg.content);
    }
    None
}

fn try_single_user_plain(
    counter: &Counter,
    request: &Request,
    need_text_split: bool,
) -> Option<Result<RequestCount, Error>> {
    if !counter.model().single_user {
        return None;
    }
    let text = plain_text_only(single_user_parts(request)?)?;
    Some(crate::request::single_user_request_count(
        counter,
        &text,
        need_text_split,
    ))
}

fn template_whitespace(c: char) -> bool {
    // Match Python str.strip(), which Jinja also applies to U+001C..U+001F.
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

fn delimited_user_segment(profile: &UserTemplate, repo: &str, text: &str) -> Result<String, Error> {
    // The pinned PixtralProcessor expands [IMG] only with a matching image.
    // Its text tokenizer still accepts the marker in isolation.
    if repo == "mistralai/Devstral-Small-2-24B-Instruct-2512" && text.contains("[IMG]") {
        return Err(Error::Invalid(
            "Devstral requires an image content block for [IMG]".into(),
        ));
    }
    // AudioFlamingo3Processor and MusicFlamingoProcessor require a
    // corresponding clip for every <sound> in a rendered prompt.
    if matches!(
        repo,
        "nvidia/audio-flamingo-3-hf" | "nvidia/audio-flamingo-next-hf"
    ) && text.contains("<sound>")
    {
        return Err(Error::Invalid(
            "Audio Flamingo reserves <sound> for audio inputs".into(),
        ));
    }
    if repo == AION && AION_CONTROLS.iter().any(|marker| text.contains(marker)) {
        return Err(Error::Invalid(
            "Aion reserves control tokens in user content".into(),
        ));
    }
    let [left, right] = profile
        .delimiters
        .as_ref()
        .ok_or_else(|| Error::Artifact(format!("missing prompt delimiters for {repo}")))?;
    // Nemotron treats thinking directives anywhere in user content as
    // controls. Apply the pinned replacement order before trimming.
    let cleaned;
    let mut right = right.as_str();
    let text = match repo {
        "nvidia/NVIDIA-Nemotron-Nano-9B-v2"
            if text.contains("/think") || text.contains("/no_think") =>
        {
            // /think takes priority, even inside a literal </think>.
            if !text.contains("/think") {
                right = "\n<SPECIAL_11>Assistant\n<think></think>";
            }
            cleaned = text.replace("/think", "").replace("/no_think", "");
            &cleaned
        }
        "nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16"
            if text.contains("/think")
                || text.contains("/no_think")
                || text.contains("<_end_think>") =>
        {
            // Omni protects closing tags. Its two generation suffixes
            // have equal token counts under this pinned tokenizer.
            cleaned = text
                .replace("</think>", "<_end_think>")
                .replace("/think", "")
                .replace("/no_think", "")
                .replace("<_end_think>", "</think>");
            &cleaned
        }
        _ => text,
    };
    let text = if profile.trim {
        text.trim_matches(template_whitespace)
    } else {
        text
    };
    Ok(format!("{left}{text}{right}"))
}

fn chatml_user_segment(text: &str) -> Result<String, Error> {
    let text = text.trim_matches(|c: char| c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c));
    if text.starts_with("<tool_response>") && text.ends_with("</tool_response>") {
        return Err(Error::Invalid("the template requires a user query".into()));
    }
    Ok(format!("<|im_start|>user\n{text}<|im_end|>"))
}

// Render each placeholder once. The media rules already count the fully
// expanded sequences including both delimiters. Keep those counts separate
// and trim the whole user body, preserving whitespace between attachments.
fn count_kanana_media(
    counter: &Counter,
    parts: &[ContentPart],
    template: &UserTemplate,
    need_text_split: bool,
) -> Result<RequestCount, Error> {
    let mut body = String::new();
    let mut start = 0;
    let mut placeholders = 0;
    let mut breakdown = CountBreakdown::default();
    let mut warnings = Vec::new();
    let mut raw_text = 0;
    let mut account_text = |text: &str| {
        check_kanana_text(text)?;
        if need_text_split && !text.is_empty() {
            add_tokens(&mut raw_text, counter.text_tokens(text)?)?;
        }
        Ok::<(), Error>(())
    };
    for part in parts {
        let marker = match part {
            ContentPart::Text { text } => {
                body.push_str(text);
                continue;
            }
            ContentPart::ImageBytes { .. } | ContentPart::ImageDimensions { .. } => {
                "<|vision_start|><|image_pad|><|vision_end|>"
            }
            ContentPart::AudioFrames { .. }
            | ContentPart::AudioBytes { .. }
            | ContentPart::WavBytes { .. } => "<|audio_start|><|audio_pad|><|audio_end|>",
            _ => {
                return Err(Error::Unsupported(
                    "Kanana O supports text, image and audio parts".into(),
                ));
            }
        };
        account_text(&body[start..])?;
        count_part(counter, part, &mut breakdown, &mut warnings)?;
        body.push_str(marker);
        start = body.len();
        add_tokens(&mut placeholders, 3)?;
    }
    account_text(&body[start..])?;
    let segment = chatml_user_segment(&body)?;
    let mut framed = counter
        .text_tokens(&segment)?
        .checked_sub(placeholders)
        .ok_or_else(|| Error::Invalid("invalid Kanana media expansion".into()))?;
    add_tokens(&mut framed, template.fixed_tokens)?;
    breakdown.text = raw_text.min(framed);
    breakdown.framing = framed - breakdown.text;
    Ok(RequestCount {
        total: breakdown.checked_total()?,
        quality: Quality::Estimate,
        method: format!("kanana_omni/{}/{}", template.sha256, counter.text_method()),
        breakdown,
        cached_input_tokens: None,
        warnings,
    })
}

#[allow(clippy::too_many_arguments)]
fn finalize_rendered(
    counter: &Counter,
    request: &Request,
    rendered: &str,
    extra_framing: u64,
    raw_text: u64,
    mut breakdown: CountBreakdown,
    warnings: Vec<String>,
    quality: Quality,
    method: String,
) -> Result<RequestCount, Error> {
    let mut rendered_tokens = counter.text_tokens(rendered)?;
    add_tokens(&mut rendered_tokens, extra_framing)?;
    breakdown.text = raw_text.min(rendered_tokens);
    breakdown.framing = rendered_tokens.saturating_sub(breakdown.text);
    if !request.tools.is_empty() {
        add_tokens(
            &mut breakdown.tools,
            crate::request::openai::count_tool_definitions(counter, &request.tools)?,
        )?;
    }
    if let Some(schema) = &request.response_format {
        breakdown.response_format = crate::request::memoized_schema_tokens(counter, schema)?;
    }
    Ok(RequestCount {
        total: breakdown.checked_total()?,
        quality,
        method,
        breakdown,
        cached_input_tokens: None,
        warnings,
    })
}

fn require_hf_engine(counter: &Counter) -> Result<(), Error> {
    if !counter.has_hf_engine() {
        return Err(Error::Artifact(format!(
            "install the tokenizer for {} to count multi-turn chat",
            counter.model().id
        )));
    }
    Ok(())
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
    let has_leading_system = request.system.is_some()
        || request
            .messages
            .first()
            .is_some_and(|m| matches!(m.role, Role::System | Role::Developer));
    if crate::catalog::observed_user_frame(&counter.model).is_some()
        && let Some(res) = try_single_user_plain(counter, request, need_text_split)
    {
        return res;
    }
    let mut breakdown = CountBreakdown::default();
    let mut warnings = Vec::new();
    let mut rendered = String::new();
    let mut raw_text = 0u64;

    if let Some(sys) = &request.system {
        rendered.push_str("System<ctrl0>");
        append_parts(
            counter,
            sys,
            &mut rendered,
            &mut raw_text,
            need_text_split,
            &mut breakdown,
            &mut warnings,
        )?;
        rendered.push_str("<ctrl100>");
    }

    for msg in &request.messages {
        let role = match msg.role {
            Role::System | Role::Developer => "System",
            Role::User => "User",
            Role::Assistant => "Assistant",
            Role::Tool => "Tool",
        };
        if !has_leading_system || !rendered.is_empty() {
            rendered.push('\n');
        }
        rendered.push_str(role);
        rendered.push_str("<ctrl0>");
        if msg.role == Role::Assistant {
            rendered.push_str("<ctrl1>");
            if let Some(reasoning) = &msg.reasoning_content {
                if need_text_split {
                    add_tokens(&mut raw_text, counter.text_tokens(reasoning)?)?;
                }
                rendered.push_str(reasoning);
            }
            rendered.push_str("<ctrl2>");
        }
        append_parts(
            counter,
            &msg.content,
            &mut rendered,
            &mut raw_text,
            need_text_split,
            &mut breakdown,
            &mut warnings,
        )?;
        for call in &msg.tool_calls {
            add_tokens(
                &mut breakdown.tools,
                count_open_weight_tool_call(counter, TemplateStyle::Ergo, call)?,
            )?;
        }
        rendered.push_str("<ctrl100>");
    }
    rendered.push_str("\nAssistant<ctrl0><ctrl1>");

    let default_system_overhead = if has_system {
        0
    } else if let Some(frame) = crate::catalog::observed_user_frame(&counter.model) {
        frame.overhead.saturating_sub(8)
    } else {
        40
    };
    let quality = if is_plain_text_template(request, &breakdown)
        && counter.text_quality() == Quality::Exact
        && counter.model().backend == crate::Backend::Artifact
    {
        Quality::Exact
    } else {
        Quality::Estimate
    };
    finalize_rendered(
        counter,
        request,
        &rendered,
        default_system_overhead,
        raw_text,
        breakdown,
        warnings,
        quality,
        "ergo_chat/generation_prompt_e97f1384".into(),
    )
}

fn count_chatml_family(
    counter: &Counter,
    request: &Request,
    label: &str,
    require_hf: bool,
    fixed_tokens: u64,
    need_text_split: bool,
) -> Result<RequestCount, Error> {
    if require_hf {
        require_hf_engine(counter)?;
    }
    if let Some(res) = try_single_user_plain(counter, request, need_text_split) {
        return res;
    }
    let has_system = request.system.is_some()
        || request
            .messages
            .iter()
            .any(|m| matches!(m.role, Role::System | Role::Developer));
    let mut breakdown = CountBreakdown::default();
    let mut warnings = Vec::new();
    let mut rendered = String::new();
    let mut raw_text = 0u64;

    if let Some(sys) = &request.system {
        rendered.push_str("<|im_start|>system\n");
        append_parts(
            counter,
            sys,
            &mut rendered,
            &mut raw_text,
            need_text_split,
            &mut breakdown,
            &mut warnings,
        )?;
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
        if let Some(reasoning) = &msg.reasoning_content
            && !reasoning.is_empty()
        {
            if need_text_split {
                add_tokens(&mut raw_text, counter.text_tokens(reasoning)?)?;
            }
            rendered.push_str("<think>\n");
            rendered.push_str(reasoning);
            rendered.push_str("\n</think>\n");
        }
        append_parts(
            counter,
            &msg.content,
            &mut rendered,
            &mut raw_text,
            need_text_split,
            &mut breakdown,
            &mut warnings,
        )?;
        for call in &msg.tool_calls {
            add_tokens(
                &mut breakdown.tools,
                count_open_weight_tool_call(counter, TemplateStyle::Qwen, call)?,
            )?;
        }
        rendered.push_str("<|im_end|>\n");
    }
    rendered.push_str("<|im_start|>assistant\n");
    // Rendered trailing `\n<|im_start|>assistant\n` accounts for 4 tokens of `fixed_tokens`;
    // the remainder is `<think>\n` (2-4 tokens) plus any default system preamble when `!has_system`.
    let extra_preamble = if has_system {
        if fixed_tokens >= 6 {
            fixed_tokens.min(8).saturating_sub(4)
        } else {
            0
        }
    } else {
        fixed_tokens.saturating_sub(4)
    };
    finalize_rendered(
        counter,
        request,
        &rendered,
        extra_preamble,
        raw_text,
        breakdown,
        warnings,
        Quality::Estimate,
        format!("request:{label}/{}", counter.text_method()),
    )
}

fn count_kimi(
    counter: &Counter,
    request: &Request,
    fixed_tokens: u64,
    need_text_split: bool,
) -> Result<RequestCount, Error> {
    if !matches!(counter.engine.as_ref(), Engine::Kimi(_)) {
        return Err(Error::Artifact(format!(
            "install the Kimi tokenizer for {} to count multi-turn chat",
            counter.model().id
        )));
    }
    // Delegate plain single-user requests to the verified Kimi single-user profile.
    if let Some(res) = try_single_user_plain(counter, request, need_text_split) {
        return res;
    }
    let mut breakdown = CountBreakdown::default();
    let mut warnings = Vec::new();
    let base_overhead = crate::catalog::observed_user_frame(&counter.model)
        .map(|f| f.overhead)
        .unwrap_or(fixed_tokens);
    // Kimi special control tokens (`<|im_user|>`, `<|im_middle|>`, `<|im_end|>`) are counted as
    // single control tokens rather than ordinary BPE text strings.
    add_tokens(
        &mut breakdown.framing,
        base_overhead.saturating_sub(3).max(1),
    )?;
    if let Some(sys) = &request.system {
        add_tokens(&mut breakdown.framing, 3)?;
        for p in sys {
            crate::request::count_part(counter, p, &mut breakdown, &mut warnings)?;
        }
    }
    for msg in &request.messages {
        add_tokens(&mut breakdown.framing, 3)?;
        for p in &msg.content {
            crate::request::count_part(counter, p, &mut breakdown, &mut warnings)?;
        }
        if let Some(reasoning) = &msg.reasoning_content
            && !reasoning.is_empty()
        {
            add_tokens(&mut breakdown.text, counter.text_tokens(reasoning)?)?;
            add_tokens(&mut breakdown.framing, 2)?;
        }
        for call in &msg.tool_calls {
            add_tokens(&mut breakdown.tools, 4)?;
            add_tokens(&mut breakdown.tools, counter.text_tokens(&call.name)?)?;
            add_tokens(&mut breakdown.tools, counter.text_tokens(&call.arguments)?)?;
        }
    }
    if !request.tools.is_empty() {
        add_tokens(
            &mut breakdown.tools,
            crate::request::openai::count_tool_definitions(counter, &request.tools)?,
        )?;
    }
    if let Some(schema) = &request.response_format {
        breakdown.response_format = crate::request::memoized_schema_tokens(counter, schema)?;
    }
    Ok(RequestCount {
        total: breakdown.checked_total()?,
        quality: Quality::Estimate,
        method: format!("request:kimi_chat/{}", counter.text_method()),
        breakdown,
        cached_input_tokens: None,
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
    require_hf_engine(counter)?;
    let mut breakdown = CountBreakdown::default();
    let mut warnings = Vec::new();
    let mut rendered = String::new();
    let mut raw_text = 0u64;
    if let Some(sys) = &request.system {
        rendered.push_str(role_marker(Role::System));
        append_parts(
            counter,
            sys,
            &mut rendered,
            &mut raw_text,
            need_text_split,
            &mut breakdown,
            &mut warnings,
        )?;
    }
    for msg in &request.messages {
        rendered.push_str(role_marker(msg.role));
        if let Some(reasoning) = &msg.reasoning_content
            && !reasoning.is_empty()
        {
            if need_text_split {
                add_tokens(&mut raw_text, counter.text_tokens(reasoning)?)?;
            }
            rendered.push_str("<think>");
            rendered.push_str(reasoning);
            rendered.push_str("</think>");
        }
        append_parts(
            counter,
            &msg.content,
            &mut rendered,
            &mut raw_text,
            need_text_split,
            &mut breakdown,
            &mut warnings,
        )?;
        for call in &msg.tool_calls {
            add_tokens(&mut breakdown.tools, 4)?;
            add_tokens(&mut breakdown.tools, counter.text_tokens(&call.name)?)?;
            add_tokens(&mut breakdown.tools, counter.text_tokens(&call.arguments)?)?;
        }
    }
    rendered.push_str(generation_prompt);
    finalize_rendered(
        counter,
        request,
        &rendered,
        prefix_tokens,
        raw_text,
        breakdown,
        warnings,
        Quality::Estimate,
        format!("request:{label}/{}", counter.text_method()),
    )
}

fn count_deepseek(
    counter: &Counter,
    request: &Request,
    fixed_tokens: u64,
    need_text_split: bool,
) -> Result<RequestCount, Error> {
    require_hf_engine(counter)?;
    if let Some(res) = try_single_user_plain(counter, request, need_text_split) {
        return res;
    }
    let has_system = request.system.is_some()
        || request
            .messages
            .iter()
            .any(|m| matches!(m.role, Role::System | Role::Developer));
    count_tagged_template(
        counter,
        request,
        "deepseek_chat",
        if has_system { 1 } else { fixed_tokens },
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
    fixed_tokens: u64,
    need_text_split: bool,
) -> Result<RequestCount, Error> {
    require_hf_engine(counter)?;
    if let Some(res) = try_single_user_plain(counter, request, need_text_split) {
        return res;
    }
    let has_system = request.system.is_some()
        || request
            .messages
            .iter()
            .any(|m| matches!(m.role, Role::System | Role::Developer));
    count_tagged_template(
        counter,
        request,
        "glm_chat",
        if has_system { 2 } else { fixed_tokens },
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

fn count_mistral(
    counter: &Counter,
    request: &Request,
    fixed_tokens: u64,
    need_text_split: bool,
) -> Result<RequestCount, Error> {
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
        && msg.reasoning_content.is_none()
        && counter.model().single_user
        && let Some(text) = plain_text_only(&msg.content)
    {
        return crate::request::single_user_request_count(counter, &text, need_text_split);
    }
    let mut breakdown = CountBreakdown::default();
    let mut warnings = Vec::new();
    // Base framing matches the model's observed single-user preamble (or checkpoint fixed_tokens)
    // so multi-turn conversations remain strictly monotonic with single-user counts.
    let single_overhead = crate::catalog::observed_user_frame(&counter.model)
        .map(|f| f.overhead)
        .unwrap_or(fixed_tokens);
    add_tokens(
        &mut breakdown.framing,
        single_overhead.saturating_sub(2).max(1),
    )?;
    if let Some(sys) = &request.system {
        add_tokens(&mut breakdown.framing, 2)?; // [SYSTEM_PROMPT] ... [/SYSTEM_PROMPT]
        for p in sys {
            count_part(counter, p, &mut breakdown, &mut warnings)?;
        }
    }
    for msg in &request.messages {
        add_tokens(
            &mut breakdown.framing,
            match msg.role {
                Role::System | Role::Developer => 2,
                Role::User => 2,      // [INST] ... [/INST]
                Role::Assistant => 1, // EOS
                Role::Tool => 2,      // [TOOL_RESULTS] ... [/TOOL_RESULTS]
            },
        )?;
        for p in &msg.content {
            count_part(counter, p, &mut breakdown, &mut warnings)?;
        }
        if let Some(reasoning) = &msg.reasoning_content {
            add_tokens(&mut breakdown.text, counter.text_tokens(reasoning)?)?;
        }
        for call in &msg.tool_calls {
            add_tokens(&mut breakdown.tools, 3)?;
            add_tokens(&mut breakdown.tools, counter.text_tokens(&call.name)?)?;
            add_tokens(&mut breakdown.tools, counter.text_tokens(&call.arguments)?)?;
        }
    }
    if !request.tools.is_empty() {
        let tool_tokens =
            crate::request::memoized_count_serde(counter, "mistral_tools", &request.tools, || {
                let serialized = serde_json::to_string(&request.tools)
                    .map_err(|e| Error::Invalid(e.to_string()))?;
                let mut total = 2u64;
                add_tokens(&mut total, counter.text_tokens(&serialized)?)?;
                Ok(total)
            })?;
        add_tokens(&mut breakdown.tools, tool_tokens)?;
    }
    if let Some(schema) = &request.response_format {
        breakdown.response_format = crate::request::memoized_schema_tokens(counter, schema)?;
    }
    Ok(RequestCount {
        total: breakdown.checked_total()?,
        quality: Quality::Estimate,
        method: format!("request:mistral_tekken/{}", counter.text_method()),
        breakdown,
        cached_input_tokens: None,
        warnings,
    })
}

// The default Gemma 4 templates (ae53464b and 0a2c8073) preserve separate
// reasoning only after the final user turn. No lookahead per assistant turn.
pub(super) fn gemma_reasoning_start(request: &Request) -> usize {
    let preamble = request.system.is_none()
        && request
            .messages
            .first()
            .is_some_and(|m| matches!(m.role, Role::System | Role::Developer));
    request
        .messages
        .iter()
        .rposition(|m| m.role == Role::User)
        .map_or(usize::from(preamble), |i| i + 1)
}

// Render text once per part, just as the checkpoint does. Normalizing the
// joined string would retain interior whitespace and strip across boundaries.
pub(super) fn gemma_content(
    counter: &Counter,
    role: Role,
    system_form: SystemForm,
    parts: &[crate::request::ContentPart],
    breakdown: &mut CountBreakdown,
    warnings: &mut Vec<String>,
) -> Result<String, Error> {
    let system_list = matches!(role, Role::System | Role::Developer)
        && match system_form {
            SystemForm::Canonical => parts.len() > 1,
            SystemForm::Parts => true,
            SystemForm::Body => false,
        };
    let mut out = String::new();
    for part in parts {
        let crate::request::ContentPart::Text { text } = part else {
            count_part(counter, part, breakdown, warnings)?;
            continue;
        };
        if role == Role::Assistant && (text.contains("<|channel>") || text.contains("<channel|>")) {
            // Each closing marker ends a segment. Discard the opening marker
            // and everything after it in that segment, even for an unclosed one.
            let mut visible = String::new();
            for segment in text.split("<channel|>") {
                visible.push_str(
                    segment
                        .split_once("<|channel>")
                        .map_or(segment, |(prefix, _)| prefix),
                );
            }
            out.push_str(visible.trim_matches(template_whitespace));
        } else if role == Role::Tool {
            out.push_str(text);
        } else {
            out.push_str(text.trim_matches(template_whitespace));
            if system_list {
                out.push(' ');
            }
        }
    }
    Ok(out)
}

fn count_gemma4(
    counter: &Counter,
    request: &Request,
    fixed_tokens: u64,
    need_text_split: bool,
    system_form: SystemForm,
) -> Result<RequestCount, Error> {
    require_hf_engine(counter)?;
    let mut breakdown = CountBreakdown::default();
    let mut warnings = Vec::new();
    let mut rendered = String::from("<bos>");
    let mut raw_text = 0u64;

    let (sys_parts, msg_start) = if let Some(sys) = &request.system {
        (Some(sys.as_slice()), 0)
    } else if let Some(first) = request.messages.first()
        && matches!(first.role, Role::System | Role::Developer)
    {
        (Some(first.content.as_slice()), 1)
    } else {
        (None, 0)
    };
    if let Some(sys) = sys_parts {
        let trimmed = gemma_content(
            counter,
            Role::System,
            system_form,
            sys,
            &mut breakdown,
            &mut warnings,
        )?;
        if need_text_split && !trimmed.is_empty() {
            add_tokens(&mut raw_text, counter.text_tokens(&trimmed)?)?;
        }
        rendered.push_str("<|turn>system\n");
        rendered.push_str(&trimmed);
        rendered.push_str("<turn|>\n");
    }

    let reasoning_start = gemma_reasoning_start(request);
    let mut previous = None;
    for (idx, msg) in request.messages.iter().enumerate().skip(msg_start) {
        if msg.role != Role::Assistant || previous != Some(Role::Assistant) {
            if previous.is_some() {
                rendered.push_str("<turn|>\n");
            }
            rendered.push_str("<|turn>");
            rendered.push_str(match msg.role {
                Role::Assistant => "model",
                Role::Tool => "user",
                role => role.as_str(),
            });
            rendered.push('\n');
        }
        previous = Some(msg.role);
        if msg.role != Role::Tool
            && idx >= reasoning_start
            && let Some(reasoning) = &msg.reasoning_content
            && !reasoning.is_empty()
        {
            if need_text_split {
                add_tokens(&mut raw_text, counter.text_tokens(reasoning)?)?;
            }
            rendered.push_str("<|channel>thought\n");
            rendered.push_str(reasoning);
            rendered.push_str("\n<channel|>");
        }
        let text = gemma_content(
            counter,
            msg.role,
            SystemForm::Body,
            &msg.content,
            &mut breakdown,
            &mut warnings,
        )?;
        if msg.role == Role::Tool {
            rendered.push_str("<|tool_response>");
            rendered.push_str(&text);
            rendered.push_str("<tool_response|>");
        } else {
            rendered.push_str(&text);
        }
        if need_text_split && !text.is_empty() {
            add_tokens(&mut raw_text, counter.text_tokens(&text)?)?;
        }
        for call in &msg.tool_calls {
            add_tokens(
                &mut breakdown.tools,
                count_open_weight_tool_call(counter, TemplateStyle::Gemma4, call)?,
            )?;
        }
    }
    if previous.is_some() {
        rendered.push_str("<turn|>\n");
    }

    rendered.push_str("<|turn>model\n");
    // Larger Gemma 4 checkpoints (12B/26B/31B) append empty thought tags when enable_thinking=false.
    if fixed_tokens == 9 {
        rendered.push_str("<|channel>thought\n<channel|>");
    }

    let exact_template = counter.text_quality() == Quality::Exact
        && counter.model().artifact.as_deref() == Some(counter.model().id.as_str())
        && is_plain_text_template(request, &breakdown);
    finalize_rendered(
        counter,
        request,
        &rendered,
        0,
        raw_text,
        breakdown,
        warnings,
        if exact_template {
            Quality::Exact
        } else {
            Quality::Estimate
        },
        format!("request:gemma4_chat/{}", counter.text_method()),
    )
}

fn count_lfm_chat(
    counter: &Counter,
    request: &Request,
    need_text_split: bool,
) -> Result<RequestCount, Error> {
    require_hf_engine(counter)?;
    let mut breakdown = CountBreakdown::default();
    let mut warnings = Vec::new();
    let mut rendered = String::from("<|startoftext|>");
    let mut raw_text = 0u64;

    if let Some(sys) = &request.system {
        rendered.push_str("<|im_start|>system\n");
        append_parts(
            counter,
            sys,
            &mut rendered,
            &mut raw_text,
            need_text_split,
            &mut breakdown,
            &mut warnings,
        )?;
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
            && !reasoning.is_empty()
        {
            if need_text_split {
                add_tokens(&mut raw_text, counter.text_tokens(reasoning)?)?;
            }
            rendered.push_str("<think>");
            rendered.push_str(reasoning);
            rendered.push_str("</think>");
        }
        append_parts(
            counter,
            &msg.content,
            &mut rendered,
            &mut raw_text,
            need_text_split,
            &mut breakdown,
            &mut warnings,
        )?;
        for call in &msg.tool_calls {
            add_tokens(
                &mut breakdown.tools,
                count_open_weight_tool_call(counter, TemplateStyle::LfmChat, call)?,
            )?;
        }
        rendered.push_str("<|im_end|>\n");
    }
    rendered.push_str("<|im_start|>assistant\n<think>");

    let exact_template = counter.text_quality() == Quality::Exact
        && counter.model().artifact.as_deref() == Some(counter.model().id.as_str())
        && is_plain_text_template(request, &breakdown);
    finalize_rendered(
        counter,
        request,
        &rendered,
        0,
        raw_text,
        breakdown,
        warnings,
        if exact_template {
            Quality::Exact
        } else {
            Quality::Estimate
        },
        format!("request:lfm_chat/{}", counter.text_method()),
    )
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
            unit: crate::CountUnit::Tokens,
            method: format!("speech_request:mistral_common:{voice}:{}", content.method),
        })
    }

    /// Count a text-only single-user request on the route’s measured API or checkpoint.
    /// Checkpoint templates include the generation prompt. External vocabulary profiles require the pinned tokenizer.
    pub fn user_message(&self, text: &str) -> Result<Count, Error> {
        if self.model.single_user {
            let claude_tokens = match self.engine.as_ref() {
                Engine::ClaudeModern(tokenizer) => Some(tokenizer.token_count(text)),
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
                    unit: crate::CountUnit::Tokens,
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
                unit: crate::CountUnit::Tokens,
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
        let (content, prefix) = match (self.engine.as_ref(), profile.style) {
            (Engine::Kimi(bpe), TemplateStyle::KimiK2) => (
                crate::backends::ranked::kimi_k2_message_content(bpe, text) as u64,
                "single_user:kimi_k2",
            ),
            (Engine::Kimi(bpe), TemplateStyle::KimiK3) => (
                crate::backends::ranked::kimi_count(bpe, text) as u64,
                "single_user:kimi_k3_default_max",
            ),
            (Engine::Ranked(_), TemplateStyle::Qwen4) if self.model.id == repo => {
                // The protocol encodes user data separately, even when it
                // starts with a newline or spells a literal control token.
                (self.text_tokens(text)?, "single_user:qwen4_default_high")
            }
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
            (_, TemplateStyle::Ax4) if self.has_hf_engine() => {
                let prompt =
                    format!("<|im_start|><|user|>{text}<|im_end|><|im_start|><|assistant|>");
                (self.text_tokens(&prompt)?, "single_user")
            }
            (_, TemplateStyle::AxK) if self.has_hf_engine() => {
                // Both default templates preserve whitespace and end in </think>.
                let prompt =
                    format!("<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n</think>");
                (self.text_tokens(&prompt)?, "single_user")
            }
            (_, TemplateStyle::Qwen | TemplateStyle::Kanana) if self.has_hf_engine() => {
                if repo == KANANA_OMNI {
                    check_kanana_text(text)?;
                }
                let segment = chatml_user_segment(text)?;
                (self.text_tokens(&segment)?, "single_user")
            }
            (_, TemplateStyle::NemotronContentSafety) if self.has_hf_engine() => {
                let text = text.trim_matches(template_whitespace);
                let segment = format!("\nuser: {text}\n<END CONVERSATION>\n");
                (self.text_tokens(&segment)?, "single_user")
            }
            (_, TemplateStyle::Delimited) if self.has_hf_engine() => {
                let segment = delimited_user_segment(profile, repo, text)?;
                // The HF template and mistral-common can differ by an entire
                // system message (Devstral) and by how they treat literal markers.
                let method = if repo.starts_with("mistralai/") {
                    "single_user:huggingface"
                } else {
                    "single_user"
                };
                (self.text_tokens(&segment)?, method)
            }
            (_, TemplateStyle::Gemma4) if self.has_hf_engine() => {
                let text = text.trim_matches(template_whitespace);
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
            quality: if self.text_quality() == Quality::Exact && self.model.id == repo {
                Quality::Exact
            } else {
                Quality::Estimate
            },
            unit: crate::CountUnit::Tokens,
            method: format!("{prefix}:{}:{}", profile.sha256, self.method),
        })
    }
}
