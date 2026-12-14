//! Single-user and multi-turn checkpoint prompt templates.
mod dialogue;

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
    capture: Option<&mut super::SectionCapture>,
) -> Option<Result<RequestCount, Error>> {
    if !counter.model().single_user {
        return None;
    }
    let repo = counter.model().artifact.as_deref()?;
    let pin = artifact(repo)?;
    let template = pin.user_template.as_ref()?;
    // Hosted routes can reuse the checkpoint vocabulary with a different
    // processor. Only these local templates include both vision delimiters.
    let qwen = template.style == TemplateStyle::Qwen
        && counter.model().id == repo
        && counter.model().vision == Some(crate::Vision::QwenVl32);
    if (repo == KANANA_OMNI || qwen)
        && counter.has_hf_engine()
        && let Some(parts) = single_user_parts(request)
        && !matches!(parts, [] | [ContentPart::Text { .. }])
        && (!qwen || still_image_turn(parts))
    {
        return Some(count_chatml_media(
            counter,
            parts,
            template,
            need_text_split,
        ));
    }
    if let Some(layout) = dialogue::Layout::select(counter, repo, template, request) {
        return Some(layout.count(counter, request, need_text_split, capture));
    }
    // A hosted route can share the Qwen4 ranks and use a different frame.
    let ranked_scalar = template.style == TemplateStyle::Qwen4
        && counter.model().id == repo
        && matches!(counter.engine.as_ref(), Engine::Ranked(_));
    let render = |capture| Rendered {
        counter,
        style: template.style,
        split: need_text_split,
        capture,
        text: String::new(),
        total: CountBreakdown::default(),
        warnings: Vec::new(),
    };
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
        TemplateStyle::Ergo => Some(count_ergo(render(capture), request)),
        TemplateStyle::Qwen | TemplateStyle::LfmChat => Some(count_chatml_family(
            render(capture),
            request,
            template.fixed_tokens,
        )),
        TemplateStyle::DeepseekV4_1 | TemplateStyle::Glm5Flash => Some(count_tagged_template(
            render(capture),
            request,
            template.fixed_tokens,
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
            capture,
        )),
        _ => None,
    }
}

// These templates render adjacent text parts as one string. Capture each
// section during that pass so the profiler sees the same joins, and never
// has to decode the media a second time.
struct Rendered<'a> {
    counter: &'a Counter,
    style: TemplateStyle,
    split: bool,
    capture: Option<&'a mut super::SectionCapture>,
    text: String,
    total: CountBreakdown,
    warnings: Vec<String>,
}

impl Rendered<'_> {
    fn parts(&mut self, parts: &[ContentPart], section: &mut CountBreakdown) -> Result<(), Error> {
        let mut after_media = false;
        let mut start = self.text.len();
        for part in parts {
            if let ContentPart::Text { text } = part {
                if text.is_empty() {
                    continue;
                }
                if after_media {
                    if !self.text.is_empty() {
                        self.text.push(' ');
                    }
                    start = self.text.len();
                    after_media = false;
                }
                self.text.push_str(text);
            } else {
                if self.split && self.text.len() > start {
                    add_tokens(
                        &mut section.text,
                        self.counter.text_tokens(&self.text[start..])?,
                    )?;
                }
                count_part(self.counter, part, section, &mut self.warnings)?;
                start = self.text.len();
                after_media = true;
            }
        }
        if self.split && self.text.len() > start {
            add_tokens(
                &mut section.text,
                self.counter.text_tokens(&self.text[start..])?,
            )?;
        }
        Ok(())
    }

    fn system(&mut self, parts: &[ContentPart]) -> Result<(), Error> {
        let mut section = CountBreakdown::default();
        self.parts(parts, &mut section)?;
        super::add_breakdown(&mut self.total, &section)?;
        if let Some(capture) = &mut self.capture {
            capture.system = Some(section);
        }
        Ok(())
    }

    fn message(&mut self, msg: &super::Message) -> Result<(), Error> {
        let mut section = CountBreakdown::default();
        let thought = msg.reasoning_content.as_deref().unwrap_or_default();
        if self.style == TemplateStyle::Ergo && msg.role == Role::Assistant {
            self.text.push_str("<ctrl1>");
            self.text.push_str(thought);
            self.text.push_str("<ctrl2>");
            if self.split && !thought.is_empty() {
                section.text = self.counter.text_tokens(thought)?;
            }
        } else if !thought.is_empty()
            && self.style != TemplateStyle::Ergo
            && (self.style != TemplateStyle::LfmChat || msg.role == Role::Assistant)
        {
            let (begin, end) = if self.style == TemplateStyle::Qwen {
                ("<think>\n", "\n</think>\n")
            } else {
                ("<think>", "</think>")
            };
            self.text.push_str(begin);
            self.text.push_str(thought);
            self.text.push_str(end);
            if self.split {
                section.text = self.counter.text_tokens(thought)?;
            }
        } else if !thought.is_empty()
            && matches!(self.style, TemplateStyle::Ergo | TemplateStyle::LfmChat)
            && msg.role != Role::Assistant
            && !self
                .warnings
                .iter()
                .any(|w| w == "non_assistant_reasoning_ignored")
        {
            self.warnings.push("non_assistant_reasoning_ignored".into());
        }
        self.parts(&msg.content, &mut section)?;
        for call in &msg.tool_calls {
            add_tokens(
                &mut section.tools,
                count_open_weight_tool_call(self.counter, self.style, call)?,
            )?;
        }
        self.record_message(section)
    }

    fn record_message(&mut self, section: CountBreakdown) -> Result<(), Error> {
        super::add_breakdown(&mut self.total, &section)?;
        if let Some(capture) = &mut self.capture {
            capture.messages.push(section);
        }
        Ok(())
    }

    // The default Liquid templates discard traces before the last user. LFM3
    // replaces each discarded trace with an empty block, LFM2.5 omits it.
    fn lfm_assistant(
        &mut self,
        msg: &super::Message,
        historical: bool,
        lfm3: bool,
    ) -> Result<(), Error> {
        let joined;
        let mut body = match msg.content.as_slice() {
            [ContentPart::Text { text }] => text.as_str(),
            parts => {
                // parse_content concatenates before looking for a closing tag.
                joined = plain_text_only(parts)
                    .ok_or_else(|| Error::Invalid("expected text-only LFM history".into()))?;
                &joined
            }
        };
        let thought = if historical {
            if let Some((_, answer)) = body.rsplit_once("</think>") {
                body = answer.trim_matches(template_whitespace);
            }
            None
        } else {
            msg.reasoning_content.as_deref()
        };
        // LFM3 checks the original *scalar* content for an embedded closing
        // tag. A singleton array is indistinguishable after canonicalization.
        let inline = lfm3
            && !historical
            && thought.is_none()
            && msg.content.len() == 1
            && body.contains("</think>");
        if inline && self.warnings.is_empty() {
            self.warnings
                .push("chat_template_content_shape_unverified".into());
        }
        let thought = thought.unwrap_or_default();
        if !thought.is_empty() || (lfm3 && !inline) {
            self.text.push_str("<think>");
            self.text.push_str(thought);
            self.text.push_str("</think>");
        }
        self.text.push_str(body);
        let mut section = CountBreakdown::default();
        if self.split {
            if !thought.is_empty() {
                section.text = self.counter.text_tokens(thought)?;
            }
            if !body.is_empty() {
                add_tokens(&mut section.text, self.counter.text_tokens(body)?)?;
            }
        }
        self.record_message(section)
    }

    fn finish(
        self,
        request: &Request,
        extra_framing: u64,
        quality: Quality,
        method: String,
    ) -> Result<RequestCount, Error> {
        let raw_text = self.total.text;
        let result = finalize_rendered(
            self.counter,
            request,
            &self.text,
            extra_framing,
            raw_text,
            self.total,
            self.warnings,
            quality,
            method,
        )?;
        // Merges at template boundaries can still lower the text total.
        // Apply that limit to text alone, preserving every media charge.
        if raw_text > result.breakdown.text
            && let Some(cap) = self.capture
        {
            let mut remaining = result.breakdown.text;
            for section in cap.system.iter_mut().chain(&mut cap.messages) {
                section.text = section.text.min(remaining);
                remaining -= section.text;
            }
        }
        Ok(result)
    }
}

pub(in crate::request) fn history_drop_sets(
    counter: &Counter,
    request: &Request,
    groups: &[Vec<usize>],
    order: &[usize],
) -> Option<Vec<Vec<usize>>> {
    if let Some(sets) = dialogue::history_drop_sets(counter, request, groups, order) {
        return Some(sets);
    }
    if !counter.model().single_user || !counter.has_hf_engine() {
        return None;
    }
    let repo = counter.model().artifact.as_deref()?;
    let style = artifact(repo)?.user_template.as_ref()?.style;
    if !matches!(style, TemplateStyle::Gemma4 | TemplateStyle::LfmChat) {
        return None;
    }
    // Under KeepFirstAndLast, dropping the last surviving User turn restores
    // reasoning on an earlier Assistant turn (increasing total tokens). On
    // LfmChat, dropping the last non-plain turn can also switch into the exact
    // assistant renderer (adding `<think></think>` on LFM3).
    let last_group = groups.last()?;
    let kept_has_user = last_group
        .iter()
        .any(|&i| request.messages[i].role == Role::User);
    let may_restore_reasoning = match style {
        TemplateStyle::Gemma4 => request.messages.iter().any(|m| {
            m.reasoning_content
                .as_deref()
                .is_some_and(|r| !r.is_empty())
        }),
        TemplateStyle::LfmChat => true,
        _ => false,
    };
    let mut cuts = vec![1usize, order.len()];
    if !kept_has_user && may_restore_reasoning {
        let mut last_user_drop = 0usize;
        for (k, &g) in order.iter().enumerate() {
            if k + 1 == order.len() {
                break;
            }
            if groups[g]
                .iter()
                .any(|&i| request.messages[i].role == Role::User)
            {
                last_user_drop = k + 1;
            }
        }
        if last_user_drop > 1 {
            cuts.push(last_user_drop);
        }
    }
    if style == TemplateStyle::LfmChat && !is_plain_text_template(request) {
        let mut unblocked = 0usize;
        for (k, &g) in order.iter().enumerate() {
            if k + 1 == order.len() {
                break;
            }
            if groups[g]
                .iter()
                .any(|&i| !plain_message(&request.messages[i]))
            {
                unblocked = k + 1;
            }
        }
        if unblocked > 1 {
            cuts.push(unblocked);
        }
    }
    if cuts.len() == 2 {
        return None;
    }
    cuts.sort_unstable();
    cuts.dedup();
    Some(
        cuts.windows(2)
            .filter(|p| p[0] < p[1])
            .map(|p| (p[0]..p[1]).collect())
            .collect(),
    )
}

fn is_plain_text_template(request: &Request) -> bool {
    let system_count = usize::from(request.system.is_some())
        + request
            .messages
            .iter()
            .filter(|m| matches!(m.role, Role::System | Role::Developer))
            .count();
    system_count <= 1 && plain_header(request) && request.messages.iter().all(plain_message)
}

fn text_only(parts: &[ContentPart]) -> bool {
    parts.iter().all(|p| matches!(p, ContentPart::Text { .. }))
}

fn plain_header(request: &Request) -> bool {
    request.system.as_deref().is_none_or(text_only)
        && request.tools.is_empty()
        && request.response_format.is_none()
}

fn plain_message(m: &crate::request::Message) -> bool {
    m.tool_calls.is_empty()
        && m.role != Role::Tool
        && m.name.is_none()
        && m.tool_call_id.is_none()
        && text_only(&m.content)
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
    let text = text.trim_matches(template_whitespace);
    if text.starts_with("<tool_response>") && text.ends_with("</tool_response>") {
        return Err(Error::Invalid("the template requires a user query".into()));
    }
    Ok(format!("<|im_start|>user\n{text}<|im_end|>"))
}

fn still_image_turn(parts: &[ContentPart]) -> bool {
    let mut has_image = false;
    for part in parts {
        match part {
            ContentPart::ImageBytes { .. } | ContentPart::ImageDimensions { .. } => {
                has_image = true
            }
            ContentPart::Text { .. } => {}
            _ => return false,
        }
    }
    has_image
}

// Render each placeholder once. The media rules already count the fully
// expanded sequences including both delimiters. Keep those counts separate
// and trim the whole user body, preserving whitespace between attachments.
fn count_chatml_media(
    counter: &Counter,
    parts: &[ContentPart],
    template: &UserTemplate,
    need_text_split: bool,
) -> Result<RequestCount, Error> {
    let kanana = template.style == TemplateStyle::Kanana;
    let mut body = String::new();
    let mut start = 0;
    let mut placeholders = 0;
    let mut breakdown = CountBreakdown::default();
    let mut warnings = Vec::new();
    let mut raw_text = 0;
    let mut account_text = |text: &str| {
        if kanana {
            check_kanana_text(text)?;
        }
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
            | ContentPart::WavBytes { .. }
                if kanana =>
            {
                "<|audio_start|><|audio_pad|><|audio_end|>"
            }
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
        .ok_or_else(|| Error::Invalid("invalid ChatML media expansion".into()))?;
    add_tokens(&mut framed, template.fixed_tokens)?;
    breakdown.text = raw_text.min(framed);
    breakdown.framing = framed - breakdown.text;
    let method = if kanana {
        "kanana_omni"
    } else {
        "qwen_chatml_images"
    };
    Ok(RequestCount {
        total: breakdown.checked_total()?,
        quality: Quality::Estimate,
        method: format!("{method}/{}/{}", template.sha256, counter.text_method()),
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

fn count_ergo(mut prompt: Rendered<'_>, request: &Request) -> Result<RequestCount, Error> {
    let counter = prompt.counter;
    if !counter.has_hf_engine() {
        return Err(Error::Artifact(
            "install the Amazon-FMR/Ergo tokenizer to count chat".into(),
        ));
    }
    let frame = crate::catalog::observed_user_frame(&counter.model);
    if frame.is_some()
        && let Some(res) = try_single_user_plain(counter, request, prompt.split)
    {
        return res;
    }
    // Ergo inserts a default system turn only if the entire history lacks one.
    let has_system = request.system.is_some()
        || request
            .messages
            .iter()
            .any(|m| matches!(m.role, Role::System | Role::Developer));
    if let Some(sys) = &request.system {
        prompt.text.push_str("System<ctrl0>");
        prompt.system(sys)?;
        prompt.text.push_str("<ctrl100>");
    }
    for msg in &request.messages {
        let role = match msg.role {
            Role::System | Role::Developer => "System",
            Role::User => "User",
            Role::Assistant => "Assistant",
            Role::Tool => "Tool",
        };
        if !has_system || !prompt.text.is_empty() {
            prompt.text.push('\n');
        }
        prompt.text.push_str(role);
        prompt.text.push_str("<ctrl0>");
        prompt.message(msg)?;
        prompt.text.push_str("<ctrl100>");
    }
    prompt.text.push_str("\nAssistant<ctrl0><ctrl1>");
    let extra = if has_system {
        0
    } else {
        frame.map_or(40, |frame| frame.overhead.saturating_sub(8))
    };
    let quality = if is_plain_text_template(request)
        && counter.text_quality() == Quality::Exact
        && counter.model().backend == crate::Backend::Artifact
        && prompt.warnings.is_empty()
    {
        Quality::Exact
    } else {
        Quality::Estimate
    };
    prompt.finish(
        request,
        extra,
        quality,
        "ergo_chat/generation_prompt_e97f1384".into(),
    )
}

fn count_chatml_family(
    mut prompt: Rendered<'_>,
    request: &Request,
    fixed_tokens: u64,
) -> Result<RequestCount, Error> {
    let counter = prompt.counter;
    require_hf_engine(counter)?;
    let lfm = prompt.style == TemplateStyle::LfmChat;
    if lfm {
        prompt.text.push_str("<|startoftext|>");
    } else if let Some(res) = try_single_user_plain(counter, request, prompt.split) {
        return res;
    }
    let lfm_text = lfm && is_plain_text_template(request);
    let lfm3 = counter.model().artifact.as_deref() == Some("LiquidAI/LFM3-1.7B");
    let last_user = if lfm_text {
        request.messages.iter().rposition(|m| m.role == Role::User)
    } else {
        None
    };
    let empty_system = |parts: &[ContentPart]| {
        lfm_text
            && parts
                .iter()
                .all(|part| matches!(part, ContentPart::Text { text } if text.is_empty()))
    };
    if let Some(sys) = &request.system
        && !empty_system(sys)
    {
        prompt.text.push_str("<|im_start|>system\n");
        prompt.system(sys)?;
        prompt.text.push_str("<|im_end|>\n");
    }
    for (i, msg) in request.messages.iter().enumerate() {
        if i == 0 && msg.role == Role::System && empty_system(&msg.content) {
            if msg
                .reasoning_content
                .as_deref()
                .is_some_and(|r| !r.is_empty())
                && !prompt
                    .warnings
                    .iter()
                    .any(|w| w == "non_assistant_reasoning_ignored")
            {
                prompt
                    .warnings
                    .push("non_assistant_reasoning_ignored".into());
            }
            prompt.record_message(CountBreakdown::default())?;
            continue;
        }
        let role = match msg.role {
            Role::Developer if !lfm => "system",
            other => other.as_str(),
        };
        prompt.text.push_str("<|im_start|>");
        prompt.text.push_str(role);
        prompt.text.push('\n');
        if lfm_text && msg.role == Role::Assistant {
            prompt.lfm_assistant(msg, last_user.is_some_and(|last| i < last), lfm3)?;
        } else {
            prompt.message(msg)?;
        }
        prompt.text.push_str("<|im_end|>\n");
    }
    prompt.text.push_str("<|im_start|>assistant\n");
    if lfm {
        prompt.text.push_str("<think>");
        let exact = counter.text_quality() == Quality::Exact
            && counter.model().artifact.as_deref() == Some(counter.model().id.as_str())
            && lfm_text
            && prompt.warnings.is_empty();
        return prompt.finish(
            request,
            0,
            if exact {
                Quality::Exact
            } else {
                Quality::Estimate
            },
            format!("request:lfm_chat/{}", counter.text_method()),
        );
    }
    // The rendered Qwen assistant prefix accounts for four fixed tokens.
    let has_system = request.system.is_some()
        || request
            .messages
            .iter()
            .any(|m| matches!(m.role, Role::System | Role::Developer));
    let extra = if !has_system {
        fixed_tokens.saturating_sub(4)
    } else if fixed_tokens >= 6 {
        fixed_tokens.min(8) - 4
    } else {
        0
    };
    prompt.finish(
        request,
        extra,
        Quality::Estimate,
        format!("request:qwen_chatml/{}", counter.text_method()),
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
    mut prompt: Rendered<'_>,
    request: &Request,
    fixed_tokens: u64,
) -> Result<RequestCount, Error> {
    let counter = prompt.counter;
    require_hf_engine(counter)?;
    if let Some(res) = try_single_user_plain(counter, request, prompt.split) {
        return res;
    }
    let glm = prompt.style == TemplateStyle::Glm5Flash;
    let role_marker = |role| match role {
        Role::System | Role::Developer => {
            if glm {
                "<|system|>"
            } else {
                ""
            }
        }
        Role::User | Role::Tool if !glm => "<｜User｜>",
        Role::User => "<|user|>",
        Role::Tool => "<|observation|>",
        Role::Assistant => {
            if glm {
                "<|assistant|>"
            } else {
                "<｜Assistant｜>"
            }
        }
    };
    let mut has_system = request.system.is_some();
    if let Some(sys) = &request.system {
        prompt.text.push_str(role_marker(Role::System));
        prompt.system(sys)?;
    }
    for msg in &request.messages {
        has_system |= matches!(msg.role, Role::System | Role::Developer);
        prompt.text.push_str(role_marker(msg.role));
        prompt.message(msg)?;
    }
    prompt.text.push_str(role_marker(Role::Assistant));
    let label = if glm { "glm_chat" } else { "deepseek_chat" };
    let prefix = if !has_system {
        fixed_tokens
    } else if glm {
        2
    } else {
        1
    };
    prompt.finish(
        request,
        prefix,
        Quality::Estimate,
        format!("request:{label}/{}", counter.text_method()),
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
    mut capture: Option<&mut super::SectionCapture>,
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
    let mut sys_section = CountBreakdown::default();
    if let Some(sys) = sys_parts {
        let trimmed = gemma_content(
            counter,
            Role::System,
            system_form,
            sys,
            &mut sys_section,
            &mut warnings,
        )?;
        if need_text_split && !trimmed.is_empty() {
            let t = counter.text_tokens(&trimmed)?;
            add_tokens(&mut raw_text, t)?;
            add_tokens(&mut sys_section.text, t)?;
        }
        rendered.push_str("<|turn>system\n");
        rendered.push_str(&trimmed);
        rendered.push_str("<turn|>\n");
    }
    let mut ignored_non_assistant_reasoning = false;
    if msg_start == 1 {
        let first = &request.messages[0];
        if first
            .reasoning_content
            .as_deref()
            .is_some_and(|r| !r.is_empty())
        {
            ignored_non_assistant_reasoning = true;
        }
        for call in &first.tool_calls {
            add_tokens(
                &mut sys_section.tools,
                count_open_weight_tool_call(counter, TemplateStyle::Gemma4, call)?,
            )?;
        }
    }
    if sys_parts.is_some() {
        let mut media_tools = sys_section.clone();
        media_tools.text = 0;
        super::add_breakdown(&mut breakdown, &media_tools)?;
    }

    // Gemma 4 turns are strictly additive across `<|turn>...<turn|>\n` boundaries when:
    // - the engine isolates `\n` and splits on raw added `<|turn>` / `<turn|>` tokens,
    // - no reasoning content can become newly visible when dropping earlier user turns,
    // - no consecutive `Assistant` turns exist and the first non-system turn is not `Assistant`
    //   (so neither `DropOldest` nor `KeepFirstAndLast` can merge two `Assistant` turns).
    let mut can_additive = capture.is_some()
        && (is_plain_text_template(request) || !plain_header(request))
        && matches!(
            counter.engine.as_ref(),
            Engine::HfMetaspaceBpe(bpe) if bpe.is_nl_safe_split()
        )
        && request
            .messages
            .iter()
            .all(|m| m.reasoning_content.as_deref().is_none_or(str::is_empty));
    if can_additive {
        let mut saw_non_sys = false;
        let mut prev_role = None;
        for msg in &request.messages[msg_start..] {
            if matches!(msg.role, Role::System | Role::Developer) && request.system.is_none() {
                can_additive = false;
                break;
            }
            if !saw_non_sys && !matches!(msg.role, Role::System | Role::Developer) {
                saw_non_sys = true;
                if msg.role == Role::Assistant {
                    can_additive = false;
                    break;
                }
            }
            if msg.role == Role::Assistant && prev_role == Some(Role::Assistant) {
                can_additive = false;
                break;
            }
            prev_role = Some(msg.role);
        }
    }
    let turn_close_tok = if can_additive {
        counter.text_tokens("<turn|>\n")?
    } else {
        0
    };
    let user_open_tok = if can_additive {
        counter.text_tokens("<|turn>user\n")?
    } else {
        0
    };
    let model_open_tok = if can_additive {
        counter.text_tokens("<|turn>model\n")?
    } else {
        0
    };
    if let Some(cap) = capture.as_deref_mut() {
        if request.system.is_some() {
            cap.system = Some(sys_section.clone());
        }
        cap.messages.reserve(request.messages.len());
        cap.message_extra_framing.reserve(request.messages.len());
        if msg_start == 1 {
            cap.messages.push(sys_section);
            cap.message_extra_framing.push(0);
        }
    }

    let reasoning_start = gemma_reasoning_start(request);
    let mut previous = None;
    for (idx, msg) in request.messages.iter().enumerate().skip(msg_start) {
        let mut msg_bd = CountBreakdown::default();
        let turn_start = rendered.len();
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
        let body_turn_start =
            if previous.is_some() && turn_start + "<turn|>\n".len() <= rendered.len() {
                turn_start + "<turn|>\n".len()
            } else {
                turn_start
            };
        previous = Some(msg.role);
        if let Some(reasoning) = &msg.reasoning_content
            && !reasoning.is_empty()
        {
            if msg.role != Role::Tool && idx >= reasoning_start {
                if need_text_split {
                    let rt = counter.text_tokens(reasoning)?;
                    add_tokens(&mut raw_text, rt)?;
                    add_tokens(&mut msg_bd.text, rt)?;
                }
                rendered.push_str("<|channel>thought\n");
                rendered.push_str(reasoning);
                rendered.push_str("\n<channel|>");
            } else if msg.role != Role::Assistant {
                ignored_non_assistant_reasoning = true;
            }
        }
        let text = gemma_content(
            counter,
            msg.role,
            SystemForm::Body,
            &msg.content,
            &mut msg_bd,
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
            let tt = counter.text_tokens(&text)?;
            add_tokens(&mut raw_text, tt)?;
            add_tokens(&mut msg_bd.text, tt)?;
        }
        for call in &msg.tool_calls {
            add_tokens(
                &mut msg_bd.tools,
                count_open_weight_tool_call(counter, TemplateStyle::Gemma4, call)?,
            )?;
        }
        let mut media_tools = msg_bd.clone();
        media_tools.text = 0;
        super::add_breakdown(&mut breakdown, &media_tools)?;
        if let Some(cap) = capture.as_deref_mut() {
            if can_additive {
                // `<|turn>{role}\n` ends with isolated `\n` and `text` is trimmed, so for plain
                // User/Assistant turns `tokens(turn)` equals `open + text + close` without recounting.
                let turn_total_tok = if need_text_split
                    && matches!(msg.role, Role::User | Role::Assistant)
                    && !text.starts_with('\n')
                    && !text.ends_with('\n')
                {
                    let open = if msg.role == Role::Assistant {
                        model_open_tok
                    } else {
                        user_open_tok
                    };
                    open.saturating_add(msg_bd.text)
                        .saturating_add(turn_close_tok)
                } else {
                    counter
                        .text_tokens(&rendered[body_turn_start..])?
                        .saturating_add(turn_close_tok)
                };
                if msg_bd.text > turn_total_tok {
                    msg_bd.text = turn_total_tok;
                }
                let extra_framing = turn_total_tok.saturating_sub(msg_bd.text);
                cap.messages.push(msg_bd);
                cap.message_extra_framing.push(extra_framing);
            } else {
                cap.messages.push(msg_bd);
                cap.message_extra_framing.push(0);
            }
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

    if ignored_non_assistant_reasoning {
        warnings.push("non_assistant_reasoning_ignored".into());
    }
    let exact_template = counter.text_quality() == Quality::Exact
        && counter.model().artifact.as_deref() == Some(counter.model().id.as_str())
        && is_plain_text_template(request)
        && !ignored_non_assistant_reasoning
        && warnings.is_empty();
    let result = finalize_rendered(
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
    )?;
    if let Some(cap) = capture
        && can_additive
        && result.warnings.is_empty()
        && raw_text <= result.breakdown.text
    {
        cap.additive_messages = true;
    }
    Ok(result)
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
