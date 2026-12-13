//! Count canonical requests or native Messages with cache breakpoints.
use super::documents::{Document, DocumentRates, sentence_chunks};
use super::framing::{
    continues_reply, count_response_format, single_image_frame, text_frames, tool_body_tokens,
    tool_prompt_tokens, weighted_tools,
};
use super::{
    AnthropicMessages, AnthropicTool, Block, Content, ToolResultContent, history, is_cache_control,
    join_text, serialized_tool_call,
};
use crate::request::{
    ContentPart, CountBreakdown, Request, RequestCount, Role, add_tokens, count_part,
};
use crate::{Counter, Error, Quality};
use serde_json::Value;

fn method_name(counter: &Counter, no_tools: bool) -> String {
    if matches!(
        counter.model().id.as_str(),
        "claude-haiku-4-5" | "claude-haiku-4-5-20251001"
    ) && no_tools
    {
        format!("anthropic_messages/haiku45_plain/{}", counter.text_method())
    } else {
        format!("anthropic_messages/multi_turn/{}", counter.text_method())
    }
}

pub(in crate::request) fn count_canonical(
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
    let system = match request.system.as_deref() {
        Some([ContentPart::Text { text }]) => Some(text.as_str()),
        _ => None,
    };
    let simple = request.tools.is_empty() && request.response_format.is_none();
    let single_user = if simple
        && (request.system.is_none() || system.is_some())
        && let [msg] = request.messages.as_slice()
        && msg.role == Role::User
        && msg.tool_calls.is_empty()
        && msg.tool_call_id.is_none()
        && msg.reasoning_content.is_none()
    {
        Some(msg.content.as_slice())
    } else {
        None
    };
    let plain_user = single_user
        .filter(|_| counter.model().single_user)
        .and_then(|parts| {
            join_text(parts.iter().map(|part| match part {
                ContentPart::Text { text } => Some(text.as_str()),
                _ => None,
            }))
        });
    if request.system.is_none()
        && let Some(text) = plain_user.as_deref()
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
    if request.system.is_none()
        && let Some(parts) = single_user
    {
        breakdown.framing = single_image_frame(
            parts,
            |p| {
                matches!(
                    p,
                    ContentPart::ImageBytes { .. } | ContentPart::ImageDimensions { .. }
                )
            },
            |p| matches!(p, ContentPart::Text { .. }),
        );
    }
    // Removing the middle of a conversation can expose a new prefill.
    let may_prefill = request.messages.last().is_some_and(|last| {
        continues_reply(
            counter,
            true,
            last.role == Role::Assistant
                && last.tool_calls.is_empty()
                && last.tool_call_id.is_none()
                && last.reasoning_content.is_none()
                && matches!(last.content.as_slice(), [ContentPart::Text { .. }]),
        )
    });
    let prefill = may_prefill
        && matches!(request.messages.as_slice(),
        [.., previous, _] if previous.role == Role::User);
    let (base, per_turn) = text_frames(
        counter,
        &request.messages,
        simple,
        request.system.is_none(),
        system,
        |m, role| {
            m.role == role
                && m.tool_calls.is_empty()
                && m.tool_call_id.is_none()
                && m.reasoning_content.is_none()
                && (plain_user.is_some()
                    || matches!(m.content.as_slice(), [ContentPart::Text { .. }]))
        },
    );
    if let Some(cap) = capture.as_deref_mut() {
        cap.messages.reserve(request.messages.len());
        cap.message_extra_framing.reserve(request.messages.len());
        // Trimming can turn a continuation into a standalone turn.
        cap.additive_messages = !may_prefill && per_turn == 3;
        // A retained suffix keeps the same call/result links and completed
        // thoughts. Tool declarations also rule out short dialogue frames.
        cap.additive_tool_prefix = cap.additive_messages && !request.tools.is_empty();
    }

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
        base.saturating_add(extra_turns.saturating_mul(per_turn)),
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
    let strip_prior = history::strips_prior_thinking(&counter.model().id);
    let closed = if strip_prior {
        history::completed_canonical(&request.messages)
    } else {
        Vec::new()
    };
    let frames = history::ToolFrames::for_model(&counter.model().id);
    let parallel = frames.is_some() && !request.tools.is_empty();
    let mut declared = history::tool_lookup(request.tools.iter().map(|tool| tool.name.as_str()));
    let mut result_tokens = 0;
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
        if let Some(text) = plain_user.as_deref() {
            msg_bd.text = counter.text_tokens(text)?;
        } else {
            for part in &msg.content {
                count_part(counter, part, &mut msg_bd, &mut warnings)?;
            }
        }
        msg_bd.tools = std::mem::take(&mut result_tokens);
        if let Some(frames) = frames
            && let Some(pair) = frames.canonical_pair(counter, request, idx, &mut declared)?
        {
            add_tokens(&mut msg_bd.tools, pair.call)?;
            result_tokens = pair.result;
        } else {
            let mut costs = if parallel {
                history::canonical_parallel(counter, &mut declared, msg)?.into_iter()
            } else {
                Vec::new().into_iter()
            };
            for call in &msg.tool_calls {
                let tokens = match costs.next() {
                    Some(cost) => cost.call,
                    None => serialized_tool_call(counter, &call.name, &call.arguments)?,
                };
                add_tokens(&mut msg_bd.tools, tokens)?;
            }
        }
        if let Some(reasoning) = &msg.reasoning_content
            && closed.get(idx) != Some(&true)
        {
            add_tokens(&mut msg_bd.text, counter.text_tokens(reasoning)?)?;
        }
        crate::request::add_breakdown(&mut breakdown, &msg_bd)?;
        if let Some(cap) = capture.as_deref_mut() {
            let extra_frame = if !matches!(msg.role, Role::System | Role::Developer)
                && Some(idx) != last_non_system_idx
            {
                per_turn
            } else {
                0
            };
            // Removing an intervening message can create or break a pair,
            // or change whether the previous assistant turn has completed.
            if (frames.is_some() && !request.tools.is_empty() && !msg.tool_calls.is_empty())
                || (strip_prior && has_reasoning)
            {
                cap.additive_messages = false;
            }
            cap.messages.push(msg_bd);
            cap.message_extra_framing.push(extra_frame);
        }
    }

    if !request.tools.is_empty() {
        // Anthropic injects a system tool-use preamble plus JSON schema serialization per tool.
        let (tool_tok, weights) = weighted_tools(counter, &request.tools, |tool| {
            tool_body_tokens(
                counter,
                &tool.name,
                tool.description.as_deref(),
                tool.parameters.as_ref(),
            )
        })?;
        add_tokens(
            &mut breakdown.tools,
            tool_prompt_tokens(counter, None, &mut warnings)?.0,
        )?;
        add_tokens(&mut breakdown.tools, tool_tok)?;
        if let Some(cap) = capture {
            cap.tool_weights = Some(weights);
        }
    }
    breakdown.response_format =
        count_response_format(counter, request.response_format.as_ref(), &mut warnings)?;

    let method = method_name(counter, request.tools.is_empty());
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
    last_breakpoint: &'a mut Option<u64>,
    has_content: &'a mut bool,
    documents: &'a mut Option<DocumentRates>,
}

impl BlockAcc<'_> {
    fn add_frame(&mut self, n: u64) -> Result<(), Error> {
        add_tokens(&mut self.breakdown.framing, n)?;
        add_tokens(self.running, n)
    }

    fn add_text(&mut self, counter: &Counter, text: &str) -> Result<(), Error> {
        self.record_text(text, counter.text_tokens(text)?)
    }

    fn record_text(&mut self, text: &str, n: u64) -> Result<(), Error> {
        *self.has_content |= !text.is_empty();
        add_tokens(&mut self.breakdown.text, n)?;
        add_tokens(self.running, n)
    }

    fn add_document_pdf(
        &mut self,
        counter: &Counter,
        data: &[u8],
        cited_page: u64,
        per_chunk: u64,
    ) -> Result<(), Error> {
        #[cfg(feature = "pdf")]
        {
            let mut chunks = 0;
            let pdf = counter.inspect_pdf(data, crate::Detail::Auto, false, |text, _| {
                if per_chunk != 0 {
                    chunks += sentence_chunks(text);
                }
            })?;
            if self.documents.is_some() {
                self.add_frame((21 + cited_page) * pdf.pages + per_chunk * chunks)?;
            }
            *self.has_content = true;
            add_tokens(self.running, pdf.tokens)?;
            crate::request::record_pdf(counter, pdf, self.breakdown, self.warnings)
        }
        #[cfg(not(feature = "pdf"))]
        {
            let _ = (counter, data, cited_page, per_chunk);
            Err(Error::Unsupported(
                "PDF inspection requires the pdf feature".into(),
            ))
        }
    }

    fn add_part(&mut self, counter: &Counter, part: &ContentPart) -> Result<(), Error> {
        *self.has_content |= !matches!(part, ContentPart::Text {text} if text.is_empty());
        let before = self.breakdown.checked_total()?;
        count_part(counter, part, self.breakdown, self.warnings)?;
        add_tokens(
            self.running,
            self.breakdown.checked_total()?.saturating_sub(before),
        )
    }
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
            ..
        } => {
            acc.add_text(counter, text)?;
            if is_cache_control(cache_control) {
                *acc.last_breakpoint = Some(*acc.running);
            }
        }
        Block::Thinking { thinking, .. } | Block::RedactedThinking { data: thinking, .. } => {
            acc.add_text(counter, thinking)?;
        }
        Block::ToolUse {
            name,
            input,
            cache_control,
            ..
        } => {
            *acc.has_content = true;
            let t = serialized_tool_call(counter, name, &input.to_string())?;
            add_tokens(&mut acc.breakdown.tools, t)?;
            add_tokens(acc.running, t)?;
            if is_cache_control(cache_control) {
                *acc.last_breakpoint = Some(*acc.running);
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
                    acc.add_text(counter, s)?;
                }
                Some(ToolResultContent::Blocks(bs)) => {
                    for b in bs {
                        count_block_single_pass(counter, b, acc)?;
                    }
                }
                None => {}
            }
            if is_cache_control(cache_control) {
                *acc.last_breakpoint = Some(*acc.running);
            }
        }
        Block::Image {
            source,
            cache_control,
        } => {
            acc.add_part(counter, &source.image_part()?)?;
            if is_cache_control(cache_control) {
                *acc.last_breakpoint = Some(*acc.running);
            }
        }
        Block::Document {
            source,
            title,
            context,
            cache_control,
            citations,
        } => {
            let title = title.as_deref().filter(|s| !s.is_empty());
            let context = context.as_deref().filter(|s| !s.is_empty());
            let document = source.document()?;
            let cited = citations.as_ref().is_some_and(|c| c.enabled);
            let mut per_chunk = 0;
            let mut per_page = 0;
            if let Some(rates) = acc.documents {
                // Apply the instruction block at the first cited document.
                // Breakpoints before it must not include future documents.
                let mut frame = if matches!(document, Document::Custom(_)) {
                    rates.custom
                } else {
                    rates.file
                };
                if title.is_some() {
                    frame += 11;
                }
                if context.is_some() {
                    frame += rates.context;
                }
                if cited {
                    frame += std::mem::take(&mut rates.citation_instructions);
                    per_chunk = 16;
                    per_page = rates.cited_page;
                }
                acc.add_frame(frame)?;
            }
            for label in [title, context].into_iter().flatten() {
                acc.add_text(counter, label)?;
            }
            match document {
                Document::Text(text) => {
                    if acc.documents.is_some() {
                        acc.add_frame(13)?;
                    }
                    if per_chunk != 0 {
                        acc.add_frame(per_chunk * sentence_chunks(&text))?;
                    }
                    acc.add_text(counter, &text)?;
                }
                Document::Custom(ToolResultContent::String(s)) => {
                    acc.add_frame(per_chunk)?;
                    acc.add_text(counter, s)?;
                }
                Document::Custom(ToolResultContent::Blocks(blocks)) => {
                    // In 4.5/4.6 text-only custom documents each block is
                    // inside the same document, even with citations. Adding
                    // a fresh prompt prefix per chunk compounds on Korean
                    // and numeric text. Additional cited chunks measured
                    // about 15 framing tokens, with a one-token variation.
                    let interior = acc.documents.is_some()
                        && super::is_claude_45_or_46(&counter.model().id)
                        && blocks.iter().all(|b| matches!(b, Block::Text { .. }));
                    for b in blocks {
                        acc.add_frame(per_chunk)?;
                        if interior
                            && let Block::Text {
                                text,
                                cache_control,
                                ..
                            } = b
                        {
                            acc.record_text(text, counter.count_interior_slice(text)?)?;
                            if is_cache_control(cache_control) {
                                *acc.last_breakpoint = Some(*acc.running);
                            }
                            if cited {
                                per_chunk = 15;
                            }
                        } else {
                            count_block_single_pass(counter, b, acc)?;
                        }
                    }
                }
                Document::Pdf(data) => acc.add_document_pdf(counter, &data, per_page, per_chunk)?,
            }
            if is_cache_control(cache_control) {
                *acc.last_breakpoint = Some(*acc.running);
            }
        }
    }
    Ok(())
}

/// Count an Anthropic Messages API request and optional `cache_control` prefix in a single pass
/// in Anthropic's prefix order (`tools` -> `system` -> `messages`), avoiding duplicate base64/PDF
/// decoding and tool schema re-tokenization.
pub(super) fn count_anthropic_single_pass(
    counter: &Counter,
    request: &AnthropicMessages,
    response_format: Option<&Value>,
    joined: Option<&str>,
    mut documents: Option<DocumentRates>,
    mut capture: Option<&mut crate::request::SectionCapture>,
) -> Result<RequestCount, Error> {
    let mut breakdown = CountBreakdown::default();
    let mut warnings = Vec::new();
    let mut running = 0u64;
    // A marked prefix can legitimately have zero tokens.
    let mut last_breakpoint = None;
    let mut selection = 0;
    let has_examples = request.has_tool_examples();
    if !request.tools.is_empty() {
        if has_examples {
            warnings.push("anthropic_tool_examples_format_estimated".into());
        }
        let (prompt, extra) =
            tool_prompt_tokens(counter, request.tool_choice.as_ref(), &mut warnings)?;
        selection = extra;
        add_tokens(&mut breakdown.tools, prompt)?;
        add_tokens(&mut running, prompt)?;
        let mut memoize_slice = |slice: &[AnthropicTool]| -> Result<u64, Error> {
            if let Some(cap) = capture.as_deref_mut() {
                let (total, weights) =
                    weighted_tools(counter, slice, |tool| tool.body_tokens(counter))?;
                if let Some(prefix) = &mut cap.tool_weights {
                    prefix.extend(weights);
                } else {
                    cap.tool_weights = Some(weights);
                }
                return Ok(total);
            }
            crate::request::memoized_count_serde(counter, "anthropic_tools", slice, || {
                let mut total = 0;
                for tool in slice {
                    add_tokens(&mut total, tool.body_tokens(counter)?)?;
                }
                Ok(total)
            })
        };
        // Memoize the prefix and suffix separately. The injected tool prompt
        // precedes both, and is included in any cacheable tool prefix.
        let mut rest = request.tools.as_slice();
        if let Some(last) = rest
            .iter()
            .rposition(|t| is_cache_control(&t.cache_control))
        {
            let prefix = memoize_slice(&rest[..=last])?;
            add_tokens(&mut breakdown.tools, prefix)?;
            add_tokens(&mut running, prefix)?;
            last_breakpoint = Some(running);
            rest = &rest[last + 1..];
        }
        if !rest.is_empty() {
            let tokens = memoize_slice(rest)?;
            add_tokens(&mut breakdown.tools, tokens)?;
            add_tokens(&mut running, tokens)?;
        }
    }

    if let Some(sys) = &request.system {
        let mut ignored = false;
        let mut system = CountBreakdown::default();
        match sys {
            Content::String(s) => {
                let n = counter.text_tokens(s)?;
                system.text = n;
                add_tokens(&mut running, n)?;
            }
            Content::Blocks(blocks) => {
                let mut acc = BlockAcc {
                    breakdown: &mut system,
                    warnings: &mut warnings,
                    running: &mut running,
                    last_breakpoint: &mut last_breakpoint,
                    has_content: &mut ignored,
                    documents: &mut documents,
                };
                for b in blocks {
                    count_block_single_pass(counter, b, &mut acc)?;
                }
            }
        }
        crate::request::add_breakdown(&mut breakdown, &system)?;
        if let Some(cap) = capture.as_deref_mut() {
            cap.system = Some(system);
        }
    }

    // Structured output adds system instructions. Place the estimated schema
    // before messages so a message breakpoint includes it. Its exact order
    // relative to caller-supplied system blocks is private.
    breakdown.response_format = count_response_format(counter, response_format, &mut warnings)?;
    add_tokens(&mut running, breakdown.response_format)?;
    add_tokens(&mut breakdown.tools, selection)?;
    add_tokens(&mut running, selection)?;
    let system = request.system.as_ref().and_then(Content::single_text);
    let simple = request.tools.is_empty() && response_format.is_none();
    let (base, per_turn) = text_frames(
        counter,
        &request.messages,
        simple,
        request.system.is_none(),
        system,
        |m, role| {
            m.role == role.as_str() && (joined.is_some() || m.content.single_text().is_some())
        },
    );
    let closed = if history::strips_prior_thinking(&counter.model().id)
        && request.context_management.is_none()
    {
        request.completed_turns()
    } else {
        Vec::new()
    };
    let frames = history::ToolFrames::for_model(&counter.model().id);
    let automatic = !has_examples
        && matches!(
            request.tool_choice,
            None | Some(super::ToolChoice::Auto {
                disable_parallel_tool_use: None | Some(false)
            })
        );
    let parallel = frames.is_some()
        && !request.tools.is_empty()
        && automatic
        && !request.has_thinking_controls()
        && !request.has_context_controls();
    let mut declared = history::tool_lookup(request.tools.iter().map(|tool| tool.name.as_str()));
    let mut result_tokens = 0;
    let mut parallel_frames = None;
    for (idx, msg) in request.messages.iter().enumerate() {
        msg.role()?;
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
            per_turn
        };
        add_tokens(&mut breakdown.framing, frame)?;
        add_tokens(&mut running, frame)?;
        let mut has_content = false;
        if let Some(text) = joined.filter(|s| !s.is_empty()) {
            let n = counter.text_tokens(text)?;
            if let Some(prefix) = request.text_breakpoint(text) {
                add_tokens(
                    last_breakpoint.insert(running),
                    if prefix.len() == text.len() {
                        n
                    } else {
                        counter.text_tokens(prefix)?
                    },
                )?;
            }
            add_tokens(&mut breakdown.text, n)?;
            add_tokens(&mut running, n)?;
            if let Some(cap) = capture.as_deref_mut() {
                cap.messages.push(CountBreakdown {
                    text: n,
                    ..Default::default()
                });
                cap.additive_messages = true;
            }
            continue;
        }
        let mut message = CountBreakdown::default();
        match &msg.content {
            Content::String(s) => {
                if !s.is_empty() {
                    has_content = true;
                }
                let n = counter.text_tokens(s)?;
                message.text = n;
                add_tokens(&mut running, n)?;
            }
            Content::Blocks(blocks) => {
                let strip_thinking = closed.get(idx) == Some(&true);
                let pair = match frames {
                    Some(frames) => frames.native_pair(
                        counter,
                        request,
                        idx,
                        automatic && response_format.is_none(),
                        &mut declared,
                    )?,
                    None => None,
                };
                let mut costs = if parallel && msg.role == "assistant" {
                    history::native_parallel(counter, &mut declared, blocks)?.into_iter()
                } else {
                    Vec::new().into_iter()
                };
                let mut reply_frames = std::mem::replace(
                    &mut parallel_frames,
                    history::parallel_result_frames(
                        &counter.model.id,
                        blocks,
                        costs.as_slice(),
                        request.messages.get(idx + 1),
                    ),
                )
                .into_iter()
                .flatten();
                message.tools = std::mem::take(&mut result_tokens);
                add_tokens(&mut running, message.tools)?;
                let image_frame = if simple
                    && request.system.is_none()
                    && request.messages.len() == 1
                    && msg.role == "user"
                    && request.tool_choice.is_none()
                    && !request.has_thinking_controls()
                    && !request.has_context_controls()
                {
                    single_image_frame(
                        blocks,
                        |b| matches!(b, Block::Image { .. }),
                        |b| matches!(b, Block::Text { .. }),
                    )
                } else {
                    0
                };
                let mut acc = BlockAcc {
                    breakdown: &mut message,
                    warnings: &mut warnings,
                    running: &mut running,
                    last_breakpoint: &mut last_breakpoint,
                    has_content: &mut has_content,
                    documents: &mut documents,
                };
                for b in blocks {
                    if strip_thinking
                        && matches!(b, Block::Thinking { .. } | Block::RedactedThinking { .. })
                    {
                        continue;
                    }
                    if let Block::ToolUse { cache_control, .. } = b
                        && let Some(cost) = pair
                            .as_ref()
                            .map(|p| p.call)
                            .or_else(|| costs.next().map(|p| p.call))
                    {
                        *acc.has_content = true;
                        add_tokens(&mut acc.breakdown.tools, cost)?;
                        add_tokens(acc.running, cost)?;
                        if is_cache_control(cache_control) {
                            *acc.last_breakpoint = Some(*acc.running);
                        }
                        result_tokens = pair.as_ref().map_or(0, |p| p.result);
                        continue;
                    }
                    // Charge each result when reached. A cache marker may be
                    // inside its text or between two replies.
                    if matches!(b, Block::ToolResult { .. })
                        && let Some(reply_frame) = reply_frames.next()
                    {
                        add_tokens(&mut acc.breakdown.tools, reply_frame)?;
                        add_tokens(acc.running, reply_frame)?;
                    }
                    // Apply the reference marker to this assistant block,
                    // before its cache breakpoint. A cited document must
                    // already have consumed the instruction frame.
                    if msg.role == "assistant"
                        && let Block::Text { citations, .. } = b
                        && !citations.is_empty()
                        && acc
                            .documents
                            .as_ref()
                            .is_some_and(|r| r.citation_instructions == 0)
                    {
                        let first = if super::is_claude_45_or_46(&counter.model.id) {
                            16
                        } else {
                            18
                        };
                        let locations = super::documents::supported_locations(citations);
                        if locations > 0 {
                            acc.add_frame(first + 4 * (locations as u64 - 1))?;
                        }
                    }
                    // A marker on text preceding the image must exclude its frame.
                    if image_frame != 0 && matches!(b, Block::Image { .. }) {
                        add_tokens(&mut breakdown.framing, image_frame)?;
                        add_tokens(acc.running, image_frame)?;
                    }
                    count_block_single_pass(counter, b, &mut acc)?;
                }
            }
        }
        if !has_content {
            return Err(Error::Invalid("empty Claude message".into()));
        }
        crate::request::add_breakdown(&mut breakdown, &message)?;
        if let Some(cap) = capture.as_deref_mut() {
            cap.messages.push(message);
        }
    }

    let total = breakdown.checked_total()?;
    let cached_input_tokens = if is_cache_control(&request.cache_control) {
        Some(total)
    } else {
        last_breakpoint.map(|prefix| prefix.min(total))
    };

    let method = method_name(counter, request.tools.is_empty());
    Ok(RequestCount {
        total,
        quality: Quality::Estimate,
        method,
        breakdown,
        cached_input_tokens,
        warnings,
    })
}
