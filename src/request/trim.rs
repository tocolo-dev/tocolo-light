//! Context-window conversation trimming that preserves system prompts, tools, and tool-call pairs.
use crate::{
    Counter, Error,
    request::{ContentPart, CountBreakdown, Message, Request, RequestCount, Role, count_part},
};
use serde::{Deserialize, Serialize};

fn default_true() -> bool {
    true
}

/// Strategy for selecting which conversation turns to drop when trimming a [`Request`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TrimStrategy {
    /// Drop the oldest non-system turns first, keeping the newest turns intact.
    #[default]
    DropOldest,
    /// Preserve the first non-system turn and the newest turns, dropping middle turns first.
    KeepFirstAndLast,
}

/// Budget and preservation options for [`Counter::trim_request`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TrimOptions {
    /// Total token budget (input + reserved output).
    pub max_tokens: u64,
    /// Tokens reserved for model output; input must fit within `max_tokens - reserved_output`.
    #[serde(default)]
    pub reserved_output: u64,
    /// Turn-dropping strategy (`drop_oldest` or `keep_first_and_last`).
    #[serde(default)]
    pub strategy: TrimStrategy,
    /// Keep an assistant message with `tool_calls` grouped with its following `tool` responses
    /// so provider APIs do not reject orphaned tool turns. Defaults to `true`.
    #[serde(default = "default_true")]
    pub preserve_tool_pairs: bool,
    /// When dropping all droppable history is still over budget, truncate the newest message's
    /// text to fit the remaining budget rather than failing.
    #[serde(default)]
    pub truncate_last: bool,
}

impl Default for TrimOptions {
    fn default() -> Self {
        Self {
            max_tokens: 0,
            reserved_output: 0,
            strategy: TrimStrategy::DropOldest,
            preserve_tool_pairs: true,
            truncate_last: false,
        }
    }
}

/// Result of trimming a [`Request`] to fit within a token budget.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TrimResult {
    /// Trimmed request that fits within the input budget.
    pub request: Request,
    /// Token count and breakdown of the trimmed request.
    pub count: RequestCount,
    /// Number of messages dropped during trimming.
    pub dropped_messages: usize,
    /// True if the final remaining message's text was truncated to fit.
    pub truncated_last: bool,
}

impl Counter {
    /// Trim a multi-turn [`Request`] to fit within `options.max_tokens - options.reserved_output`.
    ///
    /// System/developer messages, tools, and `response_format` are always preserved. When
    /// `options.preserve_tool_pairs` is enabled (the default), an assistant turn with `tool_calls`
    /// (including consecutive parallel calls) and its replies are dropped atomically.
    pub fn trim_request(
        &self,
        request: &Request,
        options: TrimOptions,
    ) -> Result<TrimResult, Error> {
        let input_budget = options
            .max_tokens
            .checked_sub(options.reserved_output)
            .filter(|&b| b > 0)
            .ok_or_else(|| Error::Invalid("max_tokens must exceed reserved_output".into()))?;

        let mut cap = crate::request::SectionCapture::default();
        let initial = self.count_request_with_capture(request, true, Some(&mut cap))?;
        if initial.total <= input_budget {
            return Ok(TrimResult {
                request: request.clone(),
                count: initial,
                dropped_messages: 0,
                truncated_last: false,
            });
        }

        // Partition non-system messages into atomic turn groups.
        let mut groups: Vec<Vec<usize>> = Vec::new();
        let mut i = 0;
        while i < request.messages.len() {
            let msg = &request.messages[i];
            if matches!(msg.role, Role::System | Role::Developer) {
                i += 1;
                continue;
            }
            if options.preserve_tool_pairs
                && msg.role == Role::Assistant
                && !msg.tool_calls.is_empty()
            {
                let mut group = vec![i];
                let mut saw_result = false;
                i += 1;
                while i < request.messages.len() {
                    let next = &request.messages[i];
                    if matches!(next.role, Role::System | Role::Developer) {
                        // Retain pinned messages even when they occur inside a tool turn.
                        i += 1;
                        continue;
                    }
                    // Responses supplies one assistant item per parallel function call.
                    // Once results start, another call begins a separate turn.
                    let parallel_call =
                        !saw_result && next.role == Role::Assistant && !next.tool_calls.is_empty();
                    let result = next.role == Role::Tool
                        || (next.role == Role::User && next.tool_call_id.is_some());
                    if !parallel_call && !result {
                        break;
                    }
                    saw_result |= result;
                    group.push(i);
                    i += 1;
                }
                groups.push(group);
            } else {
                groups.push(vec![i]);
                i += 1;
            }
        }

        // Build ordered drop priority list (never dropping the final non-system group).
        let drop_order: Vec<usize> = if groups.len() <= 1 {
            Vec::new()
        } else {
            let last = groups.len() - 1;
            match options.strategy {
                TrimStrategy::DropOldest => (0..last).collect(),
                TrimStrategy::KeepFirstAndLast => {
                    let mut order: Vec<usize> = (1..last).collect();
                    order.push(0);
                    order
                }
            }
        };

        let build_candidate = |drop_count: usize| -> (Request, usize) {
            let mut dropped = vec![false; request.messages.len()];
            let mut dropped_messages = 0;
            for &g in &drop_order[..drop_count] {
                for &idx in &groups[g] {
                    dropped[idx] = true;
                    dropped_messages += 1;
                }
            }
            let messages = request
                .messages
                .iter()
                .enumerate()
                .filter(|(idx, _)| !dropped[*idx])
                .map(|(_, m)| m.clone())
                .collect();
            (
                Request {
                    system: request.system.clone(),
                    messages,
                    tools: request.tools.clone(),
                    response_format: request.response_format.clone(),
                },
                dropped_messages,
            )
        };

        // Fast O(T) additive path (OpenAI, Anthropic, Gemini, generic): we already captured exact
        // per-message breakdowns + framing during the initial count, so selecting the minimum
        // prefix of `drop_order` takes O(M) integer prefix sums with zero intermediate clones or
        // recounts, building the final trimmed `Request` once.
        let n = drop_order.len();
        let mut min_candidate = None;
        if n > 0 && cap.additive_messages {
            let claude_dialogue = self.model().backend == crate::Backend::Claude
                && request.tools.is_empty()
                && request.response_format.is_none();
            let subtract_dropped = |drop_count: usize,
                                    cand: &Request|
             -> Result<RequestCount, Error> {
                // Removing history can switch to a measured single turn,
                // system prompt or three-turn Claude frame.
                let claude_frame_edge = claude_dialogue && matches!(cand.messages.len(), 1 | 3);
                if claude_frame_edge || !initial.warnings.is_empty() {
                    return self.count_request(cand);
                }
                let mut bd = initial.breakdown.clone();
                for &g in &drop_order[..drop_count] {
                    for &idx in &groups[g] {
                        let mb = &cap.messages[idx];
                        bd.text = bd.text.saturating_sub(mb.text);
                        bd.framing = bd
                            .framing
                            .saturating_sub(mb.framing)
                            .saturating_sub(cap.message_extra_framing[idx]);
                        bd.tools = bd.tools.saturating_sub(mb.tools);
                        bd.images = bd.images.saturating_sub(mb.images);
                        bd.audio = bd.audio.saturating_sub(mb.audio);
                        bd.pdf = bd.pdf.saturating_sub(mb.pdf);
                        bd.video = bd.video.saturating_sub(mb.video);
                        bd.response_format = bd.response_format.saturating_sub(mb.response_format);
                    }
                }
                let total = bd.checked_total()?;
                let rc = RequestCount {
                    total,
                    quality: initial.quality,
                    method: initial.method.clone(),
                    breakdown: bd,
                    cached_input_tokens: initial.cached_input_tokens,
                    warnings: Vec::new(),
                };
                debug_assert_eq!(
                    self.count_request(cand).ok().map(|c| c.total),
                    Some(rc.total)
                );
                Ok(rc)
            };
            let mut removed = 0u64;
            let mut found_drop = None;
            let mut remaining = request.messages.len();
            for (k, &g) in drop_order.iter().enumerate() {
                remaining -= groups[g].len();
                for &idx in &groups[g] {
                    removed = removed
                        .saturating_add(cap.messages[idx].total())
                        .saturating_add(cap.message_extra_framing[idx]);
                }
                // Three plain Claude turns can save one token on each of
                // two boundaries. Let the full recount decide before we
                // discard a turn that might still fit.
                let projected = initial.total.saturating_sub(removed);
                if projected <= input_budget
                    || (claude_dialogue
                        && request.system.is_none()
                        && remaining == 3
                        && projected.saturating_sub(2) <= input_budget)
                {
                    found_drop = Some(k + 1);
                    break;
                }
            }
            if let Some(drop_count) = found_drop {
                let (cand, dropped_messages) = build_candidate(drop_count);
                let final_count = subtract_dropped(drop_count, &cand)?;
                if final_count.total <= input_budget {
                    return Ok(TrimResult {
                        request: cand,
                        count: final_count,
                        dropped_messages,
                        truncated_last: false,
                    });
                }
            } else {
                let (cand, dropped_messages) = build_candidate(n);
                let min_count = subtract_dropped(n, &cand)?;
                if min_count.total <= input_budget {
                    return Ok(TrimResult {
                        request: cand,
                        count: min_count,
                        dropped_messages,
                        truncated_last: false,
                    });
                }
                min_candidate = Some((cand, min_count, dropped_messages));
            }
        }
        if n > 0 && min_candidate.is_none() {
            let start = if n <= 4 {
                n.div_ceil(2)
            } else {
                let mut removed = 0u64;
                let mut start = n;
                for (k, &g) in drop_order.iter().enumerate() {
                    for &idx in &groups[g] {
                        removed = removed
                            .saturating_add(self.message_cost_estimate(&request.messages[idx])?);
                    }
                    if initial.total.saturating_sub(removed) <= input_budget {
                        start = k + 1;
                        break;
                    }
                }
                start
            };
            let needs_final_split = crate::request::templates::uses_open_weight_template(self);
            let probe = |k: usize| -> Result<(Request, RequestCount, usize), Error> {
                let (cand, dropped) = build_candidate(k);
                let count = self.count_request_inner(&cand, !needs_final_split)?;
                Ok((cand, count, dropped))
            };
            // Invariant: `lo` is known over budget (0 = the untrimmed request), and `hi`
            // (when present) is the smallest known fitting drop count with its result.
            let mut lo = 0usize;
            let mut hi: Option<(usize, (Request, RequestCount, usize))> = None;
            let first = probe(start)?;
            let mut step = 1usize;
            if first.1.total <= input_budget {
                hi = Some((start, first));
                while let Some((h, _)) = hi.as_ref()
                    && h - lo > 1
                {
                    let k = h.saturating_sub(step).max(lo + 1);
                    let result = probe(k)?;
                    if result.1.total <= input_budget {
                        hi = Some((k, result));
                        step = step.saturating_mul(2);
                    } else {
                        lo = k;
                        break;
                    }
                }
            } else {
                lo = start;
                if start == n {
                    min_candidate = Some(first);
                }
                while lo < n {
                    let k = lo.saturating_add(step).min(n);
                    let result = probe(k)?;
                    if result.1.total <= input_budget {
                        hi = Some((k, result));
                        break;
                    }
                    lo = k;
                    step = step.saturating_mul(2);
                    if k == n {
                        min_candidate = Some(result);
                    }
                }
            }
            if let Some((mut h, mut best)) = hi {
                while h - lo > 1 {
                    let mid = lo + (h - lo) / 2;
                    let result = probe(mid)?;
                    if result.1.total <= input_budget {
                        (h, best) = (mid, result);
                    } else {
                        lo = mid;
                    }
                }
                let final_count = if needs_final_split {
                    self.count_request(&best.0)?
                } else {
                    best.1
                };
                return Ok(TrimResult {
                    request: best.0,
                    count: final_count,
                    dropped_messages: best.2,
                    truncated_last: false,
                });
            }
        }

        // All droppable history removed, still over budget.
        let (mut cand, mut count, dropped_messages) = match min_candidate {
            Some(found) => found,
            None => {
                let (cand, dropped) = build_candidate(n);
                let count = self.count_request(&cand)?;
                (cand, count, dropped)
            }
        };
        let pre_trunc_total = count.total;
        if options.truncate_last {
            // Walk backwards across all non-system messages in the final preserved atomic group
            // (e.g. an Assistant tool_call plus its multiple Tool replies).
            let target_msgs: Vec<usize> = cand
                .messages
                .iter()
                .enumerate()
                .rev()
                .filter_map(|(mi, m)| {
                    (!matches!(m.role, Role::System | Role::Developer)).then_some(mi)
                })
                .collect();
            let cleanup_emptied_parts =
                |cand: &mut Request, mut count: RequestCount| -> RequestCount {
                    // Remove all emptied text parts from messages with other content in a single
                    // verification pass instead of recounting the whole request once per message.
                    let mut saved: Vec<(usize, Vec<ContentPart>)> = Vec::new();
                    for &mi in &target_msgs {
                        let msg = &cand.messages[mi];
                        let has_empty = msg
                            .content
                            .iter()
                            .any(|p| matches!(p, ContentPart::Text { text } if text.is_empty()));
                        let has_other =
                            msg.content.iter().any(
                                |p| !matches!(p, ContentPart::Text { text } if text.is_empty()),
                            ) || !msg.tool_calls.is_empty()
                                || msg
                                    .reasoning_content
                                    .as_deref()
                                    .is_some_and(|r| !r.is_empty())
                                || msg.role == Role::Tool
                                || msg.tool_call_id.is_some();
                        if has_empty && has_other {
                            saved.push((mi, cand.messages[mi].content.clone()));
                            cand.messages[mi].content.retain(
                                |p| !matches!(p, ContentPart::Text { text } if text.is_empty()),
                            );
                        }
                    }
                    if saved.is_empty() {
                        return count;
                    }
                    if let Ok(recounted) = self.count_request(cand)
                        && recounted.total <= input_budget
                    {
                        return recounted;
                    }
                    // Rare template-merge rollback: restore and try per-message fallback.
                    for (mi, prev) in &saved {
                        cand.messages[*mi].content = prev.clone();
                    }
                    for (mi, prev) in saved {
                        cand.messages[mi].content.retain(
                            |p| !matches!(p, ContentPart::Text { text } if text.is_empty()),
                        );
                        match self.count_request(cand) {
                            Ok(recounted) if recounted.total <= input_budget => {
                                count = recounted;
                            }
                            _ => {
                                cand.messages[mi].content = prev;
                            }
                        }
                    }
                    count
                };
            // O(T) additive fast path for `truncate_last`: avoid O(P · T) full `count_request`
            // calls when emptying multiple trailing text parts in a tool-result or multi-part group.
            if cap.additive_messages && count.total > input_budget {
                let is_claude = self.model().backend == crate::Backend::Claude;
                let mut fast_cand = cand.clone();
                let mut excess = count.total - input_budget;
                let mut touched = false;
                'fast_outer: for &msg_idx in &target_msgs {
                    let mut part_idx = fast_cand.messages[msg_idx].content.len();
                    while part_idx > 0 {
                        part_idx -= 1;
                        let orig_len = match &fast_cand.messages[msg_idx].content[part_idx] {
                            ContentPart::Text { text } if !text.is_empty() => text.len(),
                            _ => continue,
                        };
                        let _ = orig_len;
                        let orig_tokens = match &fast_cand.messages[msg_idx].content[part_idx] {
                            ContentPart::Text { text } => self.text_tokens(text)?,
                            _ => 0,
                        };
                        if orig_tokens == 0 {
                            continue;
                        }
                        let msg = &fast_cand.messages[msg_idx];
                        let other_keeps_nonempty = msg.content.iter().enumerate().any(|(pi, p)| {
                            pi != part_idx
                                && !matches!(p, ContentPart::Text { text } if text.is_empty())
                        }) || !msg.tool_calls.is_empty()
                            || msg
                                .reasoning_content
                                .as_deref()
                                .is_some_and(|r| !r.is_empty())
                            || msg.role == Role::Tool
                            || msg.tool_call_id.is_some();
                        if excess < orig_tokens {
                            let target = orig_tokens - excess;
                            if let ContentPart::Text { text } =
                                &mut fast_cand.messages[msg_idx].content[part_idx]
                            {
                                *text = self.truncate(text, target)?.to_owned();
                            }
                            touched = true;
                            excess = 0;
                            break 'fast_outer;
                        } else if !is_claude || other_keeps_nonempty {
                            if let ContentPart::Text { text } =
                                &mut fast_cand.messages[msg_idx].content[part_idx]
                            {
                                text.clear();
                            }
                            touched = true;
                            excess = excess.saturating_sub(orig_tokens);
                            if excess == 0 {
                                break 'fast_outer;
                            }
                        } else if orig_tokens > 1 {
                            if let ContentPart::Text { text } =
                                &mut fast_cand.messages[msg_idx].content[part_idx]
                            {
                                *text = self.truncate(text, 1)?.to_owned();
                            }
                            touched = true;
                            excess = excess.saturating_sub(orig_tokens - 1);
                            if excess == 0 {
                                break 'fast_outer;
                            }
                        }
                    }
                    if let Some(ref reasoning) = fast_cand.messages[msg_idx].reasoning_content
                        && !reasoning.is_empty()
                    {
                        let orig_tokens = self.text_tokens(reasoning)?;
                        if orig_tokens > 0 {
                            let msg = &fast_cand.messages[msg_idx];
                            let other_keeps_nonempty = msg.content.iter().any(
                                |p| !matches!(p, ContentPart::Text { text } if text.is_empty()),
                            ) || !msg.tool_calls.is_empty()
                                || msg.role == Role::Tool
                                || msg.tool_call_id.is_some();
                            if excess < orig_tokens {
                                let target = orig_tokens - excess;
                                let truncated = self.truncate(reasoning, target)?.to_owned();
                                fast_cand.messages[msg_idx].reasoning_content =
                                    (!truncated.is_empty()).then_some(truncated);
                                touched = true;
                                excess = 0;
                                break 'fast_outer;
                            } else if !is_claude || other_keeps_nonempty {
                                fast_cand.messages[msg_idx].reasoning_content = None;
                                touched = true;
                                excess = excess.saturating_sub(orig_tokens);
                                if excess == 0 {
                                    break 'fast_outer;
                                }
                            } else if orig_tokens > 1 {
                                let truncated = self.truncate(reasoning, 1)?.to_owned();
                                fast_cand.messages[msg_idx].reasoning_content =
                                    (!truncated.is_empty()).then_some(truncated);
                                touched = true;
                                excess = excess.saturating_sub(orig_tokens - 1);
                                if excess == 0 {
                                    break 'fast_outer;
                                }
                            }
                        }
                    }
                }
                if touched
                    && excess == 0
                    && let Ok(next_count) = self.count_request(&fast_cand)
                    && next_count.total <= input_budget
                {
                    let final_count = cleanup_emptied_parts(&mut fast_cand, next_count);
                    return Ok(TrimResult {
                        request: fast_cand,
                        count: final_count,
                        dropped_messages,
                        truncated_last: true,
                    });
                }
            }
            for &msg_idx in &target_msgs {
                let mut part_idx = cand.messages[msg_idx].content.len();
                while part_idx > 0 {
                    part_idx -= 1;
                    let original = match &cand.messages[msg_idx].content[part_idx] {
                        ContentPart::Text { text } if !text.is_empty() => text.clone(),
                        _ => continue,
                    };
                    let prev_count = count.clone();
                    let orig_tokens = self.text_tokens(&original)?;
                    let excess = count.total.saturating_sub(input_budget);
                    let mut target = orig_tokens.saturating_sub(excess);
                    let mut tried_one_after_zero_err = false;
                    loop {
                        if let ContentPart::Text { text } =
                            &mut cand.messages[msg_idx].content[part_idx]
                        {
                            *text = self.truncate(&original, target)?.to_owned();
                        }
                        match self.count_request(&cand) {
                            Ok(next_count) => {
                                count = next_count;
                                if count.total <= input_budget {
                                    let final_count = cleanup_emptied_parts(&mut cand, count);
                                    return Ok(TrimResult {
                                        request: cand,
                                        count: final_count,
                                        dropped_messages,
                                        truncated_last: true,
                                    });
                                }
                                if target == 0 || tried_one_after_zero_err {
                                    break;
                                }
                                let overshoot = count.total - input_budget;
                                target = target.saturating_sub(overshoot.max(1));
                            }
                            Err(_) => {
                                // E.g. Claude rejects an empty text message when `target == 0`;
                                // try keeping 1 token once before giving up on this part.
                                if target == 0 && !tried_one_after_zero_err && orig_tokens > 0 {
                                    tried_one_after_zero_err = true;
                                    target = 1;
                                    continue;
                                }
                                if let ContentPart::Text { text } =
                                    &mut cand.messages[msg_idx].content[part_idx]
                                {
                                    *text = original;
                                }
                                count = prev_count;
                                break;
                            }
                        }
                    }
                }
                if let Some(original_reasoning) = cand.messages[msg_idx].reasoning_content.clone()
                    && !original_reasoning.is_empty()
                {
                    let prev_count = count.clone();
                    let orig_tokens = self.text_tokens(&original_reasoning)?;
                    let excess = count.total.saturating_sub(input_budget);
                    let mut target = orig_tokens.saturating_sub(excess);
                    let mut tried_one_after_zero_err = false;
                    loop {
                        let truncated = self.truncate(&original_reasoning, target)?;
                        cand.messages[msg_idx].reasoning_content = if truncated.is_empty() {
                            None
                        } else {
                            Some(truncated.to_owned())
                        };
                        match self.count_request(&cand) {
                            Ok(next_count) => {
                                count = next_count;
                                if count.total <= input_budget {
                                    let final_count = cleanup_emptied_parts(&mut cand, count);
                                    return Ok(TrimResult {
                                        request: cand,
                                        count: final_count,
                                        dropped_messages,
                                        truncated_last: true,
                                    });
                                }
                                if target == 0 || tried_one_after_zero_err {
                                    break;
                                }
                                let overshoot = count.total - input_budget;
                                target = target.saturating_sub(overshoot.max(1));
                            }
                            Err(_) => {
                                if target == 0 && !tried_one_after_zero_err && orig_tokens > 0 {
                                    tried_one_after_zero_err = true;
                                    target = 1;
                                    continue;
                                }
                                cand.messages[msg_idx].reasoning_content = Some(original_reasoning);
                                count = prev_count;
                                break;
                            }
                        }
                    }
                }
            }
        }

        Err(Error::Invalid(format!(
            "request overhead ({} tokens) exceeds input budget ({} tokens)",
            pre_trunc_total, input_budget
        )))
    }

    /// Approximate standalone cost of one message (content, tool calls, reasoning, and a
    /// ChatML-sized frame). Used only to choose where the exact search starts.
    fn message_cost_estimate(&self, msg: &Message) -> Result<u64, Error> {
        let mut breakdown = CountBreakdown::default();
        let mut warnings = Vec::new();
        for part in &msg.content {
            count_part(self, part, &mut breakdown, &mut warnings)?;
        }
        let mut cost = breakdown.total().saturating_add(4);
        if let Some(name) = &msg.name {
            cost = cost
                .saturating_add(1)
                .saturating_add(self.text_tokens(name)?);
        }
        for call in &msg.tool_calls {
            cost = cost
                .saturating_add(4)
                .saturating_add(self.text_tokens(&call.name)?)
                .saturating_add(self.text_tokens(&call.arguments)?);
        }
        if let Some(reasoning) = &msg.reasoning_content {
            cost = cost.saturating_add(self.text_tokens(reasoning)?);
        }
        Ok(cost)
    }
}
