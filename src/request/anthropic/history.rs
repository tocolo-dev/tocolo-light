//! Measured Messages history shapes. See docs/studies/claude-tool-history.md.
use super::{AnthropicMessage, AnthropicMessages, Block, Content, ToolResultContent};
use crate::request::{ContentPart, Message, Request, Role, add_tokens};
use crate::{Counter, Error};
use serde_json::Value;
use std::borrow::Cow;

// These model families discard earlier reasoning when a fresh user turn
// starts. A tool result continues the interrupted turn instead.
// https://platform.claude.com/docs/en/build-with-claude/context-windows
pub(super) fn strips_prior_thinking(model: &str) -> bool {
    matches!(
        model,
        "claude-opus-4-1"
            | "claude-sonnet-4-20250514"
            | "claude-haiku-4-5"
            | "claude-haiku-4-5-20251001"
            | "claude-sonnet-4-5"
            | "claude-sonnet-4-5-20250929"
    )
}

// A fresh user turn closes the preceding answer and every uninterrupted
// call/result pair leading to it. Work backwards once so long tool loops
// do not rescan the remainder of the conversation for each thought.
fn completed_turns<T>(
    messages: &[T],
    answer: impl Fn(&T, &T) -> bool,
    pair: impl Fn(&T, &T) -> bool,
) -> Vec<bool> {
    let mut done = vec![false; messages.len()];
    for (i, adjacent) in messages.windows(2).enumerate().rev() {
        let (msg, next) = (&adjacent[0], &adjacent[1]);
        done[i] = answer(msg, next) || (done.get(i + 2) == Some(&true) && pair(msg, next));
    }
    done
}

fn has_thought(msg: &AnthropicMessage) -> bool {
    matches!(&msg.content, Content::Blocks(bs) if bs.iter().any(|b|
        matches!(b, Block::Thinking { .. } | Block::RedactedThinking { .. })))
}

fn ends_turn(msg: &AnthropicMessage, next: &AnthropicMessage) -> bool {
    msg.role == "assistant"
        && next.role == "user"
        && match &next.content {
            Content::String(text) => !text.is_empty(),
            Content::Blocks(parts) => {
                parts.iter().all(|p| {
                    matches!(
                        p,
                        Block::Text { .. } | Block::Image { .. } | Block::Document { .. }
                    )
                }) && parts
                    .iter()
                    .any(|p| !matches!(p, Block::Text { text, .. } if text.is_empty()))
            }
        }
        && match &msg.content {
            Content::String(s) => !s.is_empty(),
            Content::Blocks(bs) => {
                bs.iter().all(|b| {
                    matches!(
                        b,
                        Block::Text { .. }
                            | Block::Thinking { .. }
                            | Block::RedactedThinking { .. }
                    )
                }) && bs
                    .iter()
                    .any(|b| matches!(b,Block::Text { text,.. } if !text.is_empty()))
            }
        }
}

fn simple_exchange(msg: &AnthropicMessage, next: &AnthropicMessage) -> bool {
    if msg.role != "assistant" || next.role != "user" {
        return false;
    }
    let (Content::Blocks(call), Content::Blocks(reply)) = (&msg.content, &next.content) else {
        return false;
    };
    let [before @ .., Block::ToolUse { id: Some(id), .. }] = call.as_slice() else {
        return false;
    };
    let [
        Block::ToolResult {
            tool_use_id: Some(result_id),
            content: Some(result),
            ..
        },
    ] = reply.as_slice()
    else {
        return false;
    };
    // Ambiguous mixed turns, multiple replies and unmatched IDs stay visible.
    !id.trim().is_empty()
        && id == result_id
        && before.iter().all(|b| {
            matches!(
                b,
                Block::Text { .. } | Block::Thinking { .. } | Block::RedactedThinking { .. }
            )
        })
        && result.single_text()
}

impl AnthropicMessages {
    pub(super) fn completed_turns(&self) -> Vec<bool> {
        if self.messages.len() < 2 || !self.messages.iter().any(has_thought) {
            return Vec::new();
        }
        completed_turns(&self.messages, ends_turn, simple_exchange)
    }

    // A settings estimate is narrower than stripping historical context.
    // Only ordinary alternating dialogue has a measured manual-mode delta.
    pub(super) fn plain_thinking_history(&self) -> bool {
        let mut seen = false;
        for (i, msg) in self.messages.iter().enumerate() {
            if i % 2 == 0 {
                if msg.role != "user" || msg.content.single_text().is_none() {
                    return false;
                }
            } else if has_thought(msg)
                && self
                    .messages
                    .get(i + 1)
                    .is_some_and(|next| ends_turn(msg, next))
            {
                seen = true;
            } else if msg.role != "assistant" || msg.content.single_text().is_none() {
                return false;
            }
        }
        seen && self.messages.len() % 2 == 1
    }
}

fn text_only(msg: &Message) -> bool {
    msg.content
        .iter()
        .all(|x| matches!(x, ContentPart::Text { .. }))
}

fn has_text(msg: &Message) -> bool {
    msg.content
        .iter()
        .any(|x| matches!(x, ContentPart::Text { text } if !text.is_empty()))
}

fn new_user_turn(next: &Message) -> bool {
    next.role == Role::User
        && next.tool_call_id.is_none()
        && next.tool_calls.is_empty()
        && next.reasoning_content.is_none()
        && next
            .content
            .iter()
            .any(|p| !matches!(p, ContentPart::Text { text } if text.is_empty()))
}

fn simple_call(msg: &Message) -> Option<&str> {
    let [call] = msg.tool_calls.as_slice() else {
        return None;
    };
    if msg.role != Role::Assistant || msg.tool_call_id.is_some() || !text_only(msg) {
        return None;
    }
    call.id.as_deref().filter(|id| !id.trim().is_empty())
}

fn simple_reply(id: &str, next: &Message) -> bool {
    matches!(next.role, Role::User | Role::Tool)
        && next.tool_calls.is_empty()
        && next.reasoning_content.is_none()
        && next.tool_call_id.as_deref() == Some(id)
        && matches!(next.content.as_slice(), [ContentPart::Text { text }] if !text.is_empty())
}

pub(super) fn completed_canonical(messages: &[Message]) -> Vec<bool> {
    if messages.len() < 2 || !messages.iter().any(|m| m.reasoning_content.is_some()) {
        return Vec::new();
    }
    completed_turns(
        messages,
        |msg, next| {
            msg.role == Role::Assistant
                && msg.tool_calls.is_empty()
                && msg.tool_call_id.is_none()
                && text_only(msg)
                && has_text(msg)
                && new_user_turn(next)
        },
        |msg, next| simple_call(msg).is_some_and(|id| simple_reply(id, next)),
    )
}

// One inline attachment, optionally with a text block on each side.
// The canonical form flattens the return and any accompanying user text.
fn single_attachment<T>(
    mut parts: &[T],
    is_text: impl Fn(&T) -> bool,
    is_attachment: impl Fn(&T) -> bool,
) -> bool {
    if let [first, rest @ ..] = parts
        && is_text(first)
    {
        parts = rest;
    }
    if let [rest @ .., last] = parts
        && is_text(last)
    {
        parts = rest;
    }
    matches!(parts, [part] if is_attachment(part))
}

// The only ways a new neighbor can change the cost of a retained assistant
// turn. Keep the trim search and the paired call accounting in sync.
#[derive(Clone, Copy, Eq, PartialEq, Ord, PartialOrd)]
pub(in crate::request) enum Link {
    Ordinary,
    NewUser,
    TextResult,
    MediaResult,
}

fn link(msg: &Message, next: &Message) -> Link {
    if msg.reasoning_content.is_some() && new_user_turn(next) {
        return Link::NewUser;
    }
    let [call] = msg.tool_calls.as_slice() else {
        return Link::Ordinary;
    };
    if !matches!(next.role, Role::User | Role::Tool)
        || !next.tool_calls.is_empty()
        || next.reasoning_content.is_some()
        || call.id.is_none()
        || call.id != next.tool_call_id
    {
        return Link::Ordinary;
    }
    if has_text(next) && text_only(next) {
        Link::TextResult
    } else if single_attachment(
        &next.content,
        |p| matches!(p, ContentPart::Text { .. }),
        |p| {
            matches!(
                p,
                ContentPart::ImageBytes { .. }
                    | ContentPart::ImageDimensions { .. }
                    | ContentPart::PdfBytes { .. }
            )
        },
    ) {
        Link::MediaResult
    } else {
        Link::Ordinary
    }
}

// A pinned group may end with either a call or its reply. The adjacent
// suffix determines whether its thought belongs to a completed tool loop.
// Compute that suffix information once for all candidate drop positions.
pub(in crate::request) fn pinned_history(
    messages: &[Message],
    end: usize,
) -> Option<impl Fn(usize) -> (Link, bool) + '_> {
    let pinned = &messages[end];
    let after_reply = end > 0
        && messages[end - 1].reasoning_content.is_some()
        && simple_call(&messages[end - 1]).is_some_and(|id| simple_reply(id, pinned));
    if !after_reply
        && (pinned.role != Role::Assistant
            || (pinned.reasoning_content.is_none() && pinned.tool_calls.is_empty()))
    {
        return None;
    }
    let after_call = pinned
        .reasoning_content
        .as_ref()
        .and_then(|_| simple_call(pinned));
    let done = if after_reply || after_call.is_some() {
        completed_canonical(messages)
    } else {
        Vec::new()
    };
    Some(move |i| {
        let next = &messages[i];
        let completed = if after_reply {
            done[i]
        } else {
            after_call.is_some_and(|id| simple_reply(id, next) && done.get(i + 1) == Some(&true))
        };
        (link(pinned, next), completed)
    })
}

impl ToolResultContent {
    fn single_text(&self) -> bool {
        match self {
            Self::String(s) => !s.is_empty(),
            Self::Blocks(bs) => {
                matches!(bs.as_slice(), [Block::Text { text, .. }] if !text.is_empty())
            }
        }
    }

    fn is_text_response(&self) -> bool {
        match self {
            Self::String(s) => !s.is_empty(),
            Self::Blocks(bs) => {
                bs.iter()
                    .any(|b| matches!(b, Block::Text { text, .. } if !text.is_empty()))
                    && bs.iter().all(|b| matches!(b, Block::Text { .. }))
            }
        }
    }

    fn is_media_response(&self) -> bool {
        let Self::Blocks(blocks) = self else {
            return false;
        };
        single_attachment(
            blocks,
            |b| matches!(b, Block::Text { .. }),
            |b| match b {
                Block::Image { .. } => true,
                Block::Document {
                    source,
                    title,
                    context,
                    ..
                } => {
                    // Canonical conversion puts each nonempty title and context
                    // before the PDF as a separate text part.
                    let preceding = usize::from(matches!(blocks.first(), Some(Block::Text { .. })))
                        + usize::from(title.as_deref().is_some_and(|s| !s.is_empty()))
                        + usize::from(context.as_deref().is_some_and(|s| !s.is_empty()));
                    if preceding > 1
                        && source.kind == "base64"
                        && source
                            .media_type
                            .as_deref()
                            .is_none_or(|mime| super::strip_mime_params(mime) == "application/pdf")
                    {
                        return false;
                    }
                    matches!(source.kind.as_str(), "text" | "base64")
                        && source.data.as_deref().is_some_and(|s| !s.is_empty())
                }
                _ => false,
            },
        )
    }
}

pub(super) struct ToolPair {
    pub call: u64,
    pub result: u64,
}

// A long history must not rescan the full declaration list for every
// invocation. Small lists and a single lookup need no allocation.
pub(super) fn tool_lookup<'a>(
    names: impl ExactSizeIterator<Item = &'a str> + Clone,
) -> impl FnMut(&str) -> bool {
    let mut first = true;
    let mut index = None;
    move |name| {
        if names.len() <= 16 || std::mem::take(&mut first) {
            return names.clone().any(|item| item == name);
        }
        index
            .get_or_insert_with(|| names.clone().collect::<std::collections::HashSet<_>>())
            .contains(name)
    }
}

// The observed increments include each side's three-token message frame.
// Split them at the call so a cache breakpoint never includes a future reply.
#[derive(Clone, Copy)]
pub(super) struct ToolFrames {
    invocation: u64,
    parameter: u64,
    reply: u64,
    media: bool,
}

impl ToolFrames {
    const SONNET_5: Self = Self {
        invocation: 23,
        parameter: 19,
        reply: 5,
        media: false,
    };

    pub(super) fn for_model(model: &str) -> Option<Self> {
        if super::is_claude_45_or_46(model) {
            return Some(Self {
                invocation: 34,
                parameter: 15,
                reply: 11,
                media: matches!(
                    model,
                    "claude-haiku-4-5"
                        | "claude-haiku-4-5-20251001"
                        | "claude-sonnet-4-5"
                        | "claude-sonnet-4-5-20250929"
                ),
            });
        }
        match model {
            // Compared with Opus 4.8, one complete group has an extra
            // 24 tokens across empty, one- and two-argument controls.
            "claude-opus-4-7" => Some(Self {
                reply: 29,
                ..Self::SONNET_5
            }),
            "claude-opus-4-8" | "claude-sonnet-5" | "claude-opus-5" | "claude-haiku-5-5"
            | "claude-opus-5-5" => Some(Self::SONNET_5),
            "claude-sonnet-5-5" => Some(Self {
                media: true,
                ..Self::SONNET_5
            }),
            _ => None,
        }
    }

    fn accepts_media(self, input: &Value) -> bool {
        self.media && input.as_object().is_some_and(|args| args.is_empty())
    }

    fn pair_cost(
        self,
        counter: &Counter,
        name: &str,
        input: &Value,
    ) -> Result<Option<ToolPair>, Error> {
        Ok(self
            .call_cost(counter, counter.text_tokens(name)?, input)?
            .map(|call| ToolPair {
                call,
                result: self.reply - 3,
            }))
    }

    fn call_cost(
        self,
        counter: &Counter,
        name_tokens: u64,
        input: &Value,
    ) -> Result<Option<u64>, Error> {
        // Paired preflights vary object width through twelve keys.
        // Larger and non-object inputs retain the serialized estimate.
        let Some(args) = input.as_object().filter(|args| args.len() <= 12) else {
            return Ok(None);
        };
        let mut call = self.invocation - 3;
        add_tokens(&mut call, name_tokens)?;
        for (key, value) in args {
            // Each parameter is inside the invocation. Treating a number
            // or a Korean word as a new prompt can insert a leading token
            // per argument. Strings are already decoded on the wire.
            let rendered;
            let text = match value {
                Value::String(s) => s.as_str(),
                Value::Bool(true) => "true",
                Value::Bool(false) => "false",
                Value::Null => "null",
                _ => {
                    rendered = super::framing::spaced_json(value)?;
                    &rendered
                }
            };
            let n = counter.count_interior_slice(text)?;
            add_tokens(&mut call, self.parameter)?;
            add_tokens(&mut call, counter.text_tokens(key)?)?;
            add_tokens(&mut call, n)?;
        }
        Ok(Some(call))
    }

    // Match adjacent invocations and text or single-media returns. Parallel,
    // unmatched and incomplete histories retain the ordinary serialized estimate.
    pub(super) fn native_pair(
        self,
        counter: &Counter,
        request: &AnthropicMessages,
        index: usize,
        media_allowed: bool,
        declared: &mut impl FnMut(&str) -> bool,
    ) -> Result<Option<ToolPair>, Error> {
        let [msg, next, ..] = &request.messages[index..] else {
            return Ok(None);
        };
        if msg.role != "assistant"
            || next.role != "user"
            || request.tools.is_empty()
            || matches!(request.tool_choice, Some(super::ToolChoice::None))
            || request
                .tool_choice
                .as_ref()
                .is_some_and(super::ToolChoice::disables_parallel)
            || request.has_thinking_controls()
            || request.has_context_controls()
        {
            return Ok(None);
        }
        let (Content::Blocks(use_blocks), Content::Blocks(result_blocks)) =
            (&msg.content, &next.content)
        else {
            return Ok(None);
        };
        let [
            before @ ..,
            Block::ToolUse {
                id: Some(id),
                name,
                input,
                ..
            },
        ] = use_blocks.as_slice()
        else {
            return Ok(None);
        };
        let [
            Block::ToolResult {
                tool_use_id: Some(return_id),
                content: Some(result),
                is_error,
                ..
            },
            trailing @ ..,
        ] = result_blocks.as_slice()
        else {
            return Ok(None);
        };
        if id.trim().is_empty()
            || id != return_id
            || !before.iter().all(|b| matches!(b, Block::Text { .. }))
            || !declared(name)
        {
            return Ok(None);
        }
        // Text after one ordinary result is counted separately. It cannot
        // change a cache breakpoint in the preceding assistant message.
        let text =
            result.is_text_response() && trailing.iter().all(|b| matches!(b, Block::Text { .. }));
        let media = media_allowed
            && trailing.is_empty()
            && (self.accepts_media(input)
                || matches!(result,ToolResultContent::Blocks(bs) if matches!(bs.as_slice(),[Block::Document{..}])
                && input.as_object().is_some_and(|args|args.len()==1 && args.values().all(Value::is_string))))
            && *is_error != Some(true)
            && result.is_media_response();
        if !text && !media {
            return Ok(None);
        }
        self.pair_cost(counter, name, input)
    }

    pub(super) fn canonical_pair(
        self,
        counter: &Counter,
        request: &Request,
        index: usize,
        declared: &mut impl FnMut(&str) -> bool,
    ) -> Result<Option<ToolPair>, Error> {
        let [msg, next, ..] = &request.messages[index..] else {
            return Ok(None);
        };
        let [call] = msg.tool_calls.as_slice() else {
            return Ok(None);
        };
        if msg.role != Role::Assistant
            || msg.tool_call_id.is_some()
            || msg.reasoning_content.is_some()
            || !text_only(msg)
            || call.id.as_ref().is_none_or(|id| id.trim().is_empty())
            || !declared(&call.name)
        {
            return Ok(None);
        }
        let Ok(input) = serde_json::from_str(&call.arguments) else {
            return Ok(None);
        };
        match link(msg, next) {
            Link::TextResult => {}
            Link::MediaResult
                if self.accepts_media(&input) && request.response_format.is_none() => {}
            _ => return Ok(None),
        }
        self.pair_cost(counter, &call.name, &input)
    }
}

// Multiple calls share one assistant message. The measured contribution is
// the Sonnet 5 call frame on these families. Results have their own frame.
// Count each call separately so a cache breakpoint can land between them.
type Invocation<'a> = (&'a str, &'a str, Cow<'a, Value>);

fn parallel_costs<'a>(
    counter: &Counter,
    declared: &mut impl FnMut(&str) -> bool,
    calls: impl ExactSizeIterator<Item = Option<Invocation<'a>>>,
) -> Result<Vec<ToolPair>, Error> {
    if !(2..=4).contains(&calls.len()) {
        return Ok(Vec::new());
    }
    let mut ids = [""; 4];
    let mut costs = Vec::with_capacity(calls.len());
    for (i, call) in calls.enumerate() {
        let Some((id, name, input)) = call else {
            return Ok(Vec::new());
        };
        if id.trim().is_empty() || ids[..i].contains(&id) || !declared(name) {
            return Ok(Vec::new());
        }
        ids[i] = id;
        let name_tokens = counter.text_tokens(name)?;
        let Some(mut call) = ToolFrames::SONNET_5.call_cost(counter, name_tokens, &input)? else {
            return Ok(Vec::new());
        };
        // The reply repeats the function name. Across a complete
        // 4.5/4.6 batch each argument contributes 15 frame tokens instead of
        // the 19 already charged on the assistant side. Preserve the
        // short-call prefix split until the 17-token reply frame is
        // exhausted. Assign the rest of the correction to the call
        // itself, which includes at least 19 tokens per key. This split
        // is independent of which, if any, replies have arrived.
        let result = if super::is_claude_45_or_46(&counter.model().id) {
            let keys = input.as_object().map_or(0, |args| args.len() as u64);
            let correction = 4 * keys;
            call -= correction.saturating_sub(17);
            17u64.saturating_sub(correction) + name_tokens
        } else {
            22 + name_tokens
        };
        costs.push(ToolPair { call, result });
    }
    Ok(costs)
}

pub(super) fn canonical_parallel(
    counter: &Counter,
    declared: &mut impl FnMut(&str) -> bool,
    msg: &Message,
) -> Result<Vec<ToolPair>, Error> {
    if msg.tool_calls.len() < 2
        || msg.role != Role::Assistant
        || msg.tool_call_id.is_some()
        || msg.reasoning_content.is_some()
        || !text_only(msg)
    {
        return Ok(Vec::new());
    }
    parallel_costs(
        counter,
        declared,
        msg.tool_calls.iter().map(|call| {
            Some((
                call.id.as_deref()?,
                call.name.as_str(),
                Cow::Owned(serde_json::from_str(&call.arguments).ok()?),
            ))
        }),
    )
}

pub(super) fn native_parallel(
    counter: &Counter,
    declared: &mut impl FnMut(&str) -> bool,
    blocks: &[Block],
) -> Result<Vec<ToolPair>, Error> {
    if !matches!(blocks, [.., Block::ToolUse { .. }, Block::ToolUse { .. }]) {
        return Ok(Vec::new());
    }
    let first = blocks
        .iter()
        .take_while(|b| matches!(b, Block::Text { .. }))
        .count();
    parallel_costs(
        counter,
        declared,
        blocks[first..].iter().map(|block| match block {
            Block::ToolUse {
                id: Some(id),
                name,
                input,
                ..
            } => Some((id.as_str(), name.as_str(), Cow::Borrowed(input))),
            _ => None,
        }),
    )
}

// Native parallel calls have already passed the name, argument and ID guards.
// A canonical message keeps only the first result ID. It cannot establish
// that the whole batch arrived, so this estimate is native-only.
pub(super) fn parallel_result_frames(
    model: &str,
    assistant: &[Block],
    costs: &[ToolPair],
    next: Option<&AnthropicMessage>,
) -> Option<[u64; 4]> {
    let calls = costs.len();
    if calls == 0 {
        return None;
    }
    let AnthropicMessage {
        role,
        content: Content::Blocks(blocks),
    } = next?
    else {
        return None;
    };
    let (results, trailing) = blocks.split_at_checked(calls)?;
    if role != "user" || !trailing.iter().all(|b| matches!(b, Block::Text { .. })) {
        return None;
    }
    let mut frames = [0; 4];
    let mut seen = [false; 4];
    let uses = &assistant[assistant.len() - calls..];
    for (slot, result) in frames.iter_mut().zip(results) {
        let Block::ToolResult {
            tool_use_id: Some(reply),
            content: Some(text),
            is_error: None | Some(false),
            ..
        } = result
        else {
            return None;
        };
        let i = uses
            .iter()
            .position(|b| matches!(b,Block::ToolUse{id:Some(id),..} if id==reply))?;
        if seen[i] || !text.single_text() {
            return None;
        }
        seen[i] = true;
        *slot = costs[i].result;
    }
    // One batch header, charged before the first actual reply.
    frames[0] += if super::is_claude_45_or_46(model) {
        25
    } else if model == "claude-opus-4-7" {
        27
    } else {
        3
    };
    Some(frames)
}
