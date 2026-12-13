//! Text history overhead measured from pinned default generation templates.
use super::{
    ContentPart, CountBreakdown, Counter, Error, Quality, Request, RequestCount, Role,
    TemplateStyle, UserTemplate, add_tokens, plain_header, plain_message, plain_text_only,
    template_whitespace,
};
use crate::request::{Message, SectionCapture};
use serde::Deserialize;
use std::{collections::BTreeMap, sync::LazyLock};

#[derive(Deserialize)]
struct Frame {
    // Caller instructions can replace a long default prompt.
    base: u64,
    system: Option<u64>,
    user: u64,
    assistant: u64,
    developer: Option<Field>,
    prior_reasoning: Option<Field>,
    late_system: Option<Field>,
    #[serde(default)]
    edges: Edges,
}

// A template can drop text and still insert an end-of-turn marker.
#[derive(Deserialize)]
struct Field {
    text: bool,
    extra: u64,
}

#[derive(Default, Deserialize)]
struct Edges {
    system: Option<[String; 2]>,
    user: Option<[String; 2]>,
    assistant: Option<[String; 2]>,
}

#[derive(Deserialize)]
struct Profiles {
    frames: BTreeMap<String, Frame>,
}

static PROFILES: LazyLock<Profiles> = LazyLock::new(|| {
    serde_json::from_str(include_str!("../../../data/chat_frames.json"))
        .expect("validated checkpoint framing measurements")
});

// Removing a named/tool turn can enable measured framing. A late system
// message can then become the initial instruction, replacing a different
// default. Search each interval separately, with the final scalar on its own.
pub(in crate::request) fn history_drop_sets(
    counter: &Counter,
    request: &Request,
    groups: &[Vec<usize>],
    order: &[usize],
) -> Option<Vec<Vec<usize>>> {
    if !counter.model().single_user
        || !counter.has_hf_engine()
        || counter.text_quality() != Quality::Exact
        || !plain_header(request)
    {
        return None;
    }
    let frame = PROFILES.frames.get(&counter.model().id)?;
    let end = request.messages.last()?.role == Role::User;
    let system = request
        .messages
        .iter()
        .position(|m| m.role == Role::System)
        .unwrap_or(0);
    let mut unblocked = 0;
    let mut promoted = 0;
    for (k, &g) in order.iter().enumerate() {
        for &i in &groups[g] {
            if i < system {
                promoted = k + 1;
            }
            if !frame.accepts(&request.messages[i], end) {
                unblocked = k + 1;
            }
        }
    }
    if unblocked == 0 && promoted == 0 {
        return None;
    }
    let mut cuts = [1, unblocked.max(1), promoted.max(1), order.len()];
    cuts.sort_unstable();
    Some(
        cuts.windows(2)
            .filter(|p| p[0] < p[1])
            .map(|p| (p[0]..p[1]).collect())
            .collect(),
    )
}

impl Frame {
    fn accepts(&self, message: &Message, ends_in_query: bool) -> bool {
        plain_message(message)
            && (message.reasoning_content.is_none()
                || (message.role == Role::Assistant
                    && ends_in_query
                    && self.prior_reasoning.is_some()))
    }
}

pub(super) struct Layout {
    frame: &'static Frame,
    supplied: bool,
    late: bool,
    trim: bool,
}

impl Layout {
    pub(super) fn select(
        counter: &Counter,
        repo: &str,
        template: &UserTemplate,
        request: &Request,
    ) -> Option<Self> {
        let first = request.messages.first()?;
        // Preserve the single-user renderers and Qwen's joined user path,
        // while keeping single non-User turns on the measured checkpoint frame.
        if request.messages.len() == 1
            && request.system.is_none()
            && first.role == Role::User
            && (first.content.len() <= 1 || template.style == TemplateStyle::Qwen)
        {
            return None;
        }
        if counter.model().id != repo
            || !counter.has_hf_engine()
            || counter.text_quality() != Quality::Exact
            || !matches!(
                template.style,
                TemplateStyle::Ax4
                    | TemplateStyle::AxK
                    | TemplateStyle::Delimited
                    | TemplateStyle::Kanana
                    | TemplateStyle::Qwen
            )
        {
            return None;
        }
        let frame = PROFILES.frames.get(repo)?;
        if !plain_header(request) {
            return None;
        }
        let ends_in_query = request.messages.last()?.role == Role::User;
        let supplied = request.system.is_some() || first.role == Role::System;
        let mut late = false;
        let mut developer = false;
        for (i, message) in request.messages.iter().enumerate() {
            if !frame.accepts(message, ends_in_query) {
                return None;
            }
            match message.role {
                Role::System if request.system.is_some() => return None,
                Role::System if i > 0 => {
                    if supplied || late || developer || frame.late_system.is_none() {
                        return None;
                    }
                    late = true;
                }
                Role::Developer => {
                    if late || developer || frame.developer.is_none() {
                        return None;
                    }
                    developer = true;
                }
                _ => {}
            }
        }
        Some(Self {
            frame,
            supplied,
            late,
            trim: template.trim
                || matches!(template.style, TemplateStyle::Qwen | TemplateStyle::Kanana),
        })
    }

    fn body(
        &self,
        counter: &Counter,
        parts: &[ContentPart],
        edges: Option<&[String; 2]>,
        split: bool,
    ) -> Result<(u64, u64), Error> {
        let joined;
        let text = match parts {
            [ContentPart::Text { text }] => text.as_str(),
            _ => {
                joined = plain_text_only(parts).expect("checked plain history");
                &joined
            }
        };
        let text = if self.trim {
            text.trim_matches(template_whitespace)
        } else {
            text
        };
        // Punctuation can share a token with a trailing newline. Only
        // a detailed breakdown needs the additional isolated count.
        if let Some([left, right]) = edges {
            let total = counter.text_tokens(&format!("{left}{text}{right}"))?;
            let body = if split {
                counter.text_tokens(text)?.min(total)
            } else {
                total
            };
            Ok((body, total - body))
        } else {
            Ok((counter.text_tokens(text)?, 0))
        }
    }

    pub(super) fn count(
        self,
        counter: &Counter,
        request: &Request,
        split: bool,
        mut capture: Option<&mut SectionCapture>,
    ) -> Result<RequestCount, Error> {
        let frame = self.frame;
        let mut warnings = vec!["checkpoint_chat_framing_estimated".into()];
        let mut breakdown = CountBreakdown {
            framing: if self.supplied {
                frame.system.unwrap_or(frame.base)
            } else {
                frame.base
            },
            ..Default::default()
        };
        if let Some(cap) = capture.as_deref_mut() {
            cap.messages.reserve(request.messages.len());
            cap.message_extra_framing.reserve(request.messages.len());
            // Dropping the first turn can turn a late instruction into
            // the initial prompt, changing the fixed charge.
            cap.additive_messages = !self.late;
        }
        let system = request.system.as_deref().map(|s| (Role::System, s, None));
        let messages = request
            .messages
            .iter()
            .map(|m| (m.role, m.content.as_slice(), m.reasoning_content.as_deref()));
        let mut ignored_trace = false;
        let mut joined_parts = false;
        for (i, (role, content, trace)) in system.into_iter().chain(messages).enumerate() {
            let (mut extra, include, edges) = match role {
                Role::User => (frame.user, true, frame.edges.user.as_ref()),
                Role::Assistant => (frame.assistant, true, frame.edges.assistant.as_ref()),
                Role::System if self.late => {
                    let field = frame
                        .late_system
                        .as_ref()
                        .expect("checked late instruction");
                    (field.extra, field.text, None)
                }
                Role::System => (0, frame.system.is_some(), frame.edges.system.as_ref()),
                Role::Developer => {
                    let field = frame.developer.as_ref().expect("checked developer frame");
                    (field.extra, field.text, None)
                }
                Role::Tool => unreachable!("checked plain history"),
            };
            let mut section = CountBreakdown::default();
            if include {
                joined_parts |= content.len() > 1;
                let (text, joined) = self.body(counter, content, edges, split)?;
                section.text = text;
                add_tokens(&mut extra, joined)?;
            } else {
                warnings.push(format!("checkpoint_{}_ignored", role.as_str()));
            }
            if let Some(trace) = trace {
                let field = frame
                    .prior_reasoning
                    .as_ref()
                    .expect("checked prior reasoning");
                add_tokens(&mut extra, field.extra)?;
                if field.text {
                    add_tokens(&mut section.text, counter.text_tokens(trace)?)?;
                } else {
                    ignored_trace = true;
                }
            }
            add_tokens(&mut breakdown.framing, extra)?;
            add_tokens(&mut breakdown.text, section.text)?;
            if let Some(cap) = capture.as_deref_mut() {
                if request.system.is_some() && i == 0 {
                    cap.system = Some(section);
                } else {
                    cap.messages.push(section);
                    cap.message_extra_framing.push(extra);
                }
            }
        }
        if ignored_trace {
            warnings.push("checkpoint_prior_reasoning_ignored".into());
        }
        if joined_parts {
            warnings.push("chat_template_content_shape_unverified".into());
        }
        Ok(RequestCount {
            total: breakdown.checked_total()?,
            quality: Quality::Estimate,
            method: format!("request:checkpoint_chat/{}", counter.text_method()),
            breakdown,
            cached_input_tokens: None,
            warnings,
        })
    }
}
