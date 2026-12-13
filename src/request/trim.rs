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

// With KeepFirstAndLast, dropping k middle groups makes group k + 1
// the next neighbor unless a pinned system/developer message comes first.
// With the same link and tool-loop completion, the pinned cost is constant.
fn claude_drop_sets(
    request: &Request,
    groups: &[Vec<usize>],
) -> Option<impl Iterator<Item = Vec<usize>>> {
    let end = *groups.first()?.last()?;
    let key = super::anthropic::pinned_history(&request.messages, end)?;
    let fixed = (end + 1..request.messages.len())
        .find(|&i| matches!(request.messages[i].role, Role::System | Role::Developer))
        .unwrap_or(request.messages.len());
    let mut choices = std::collections::BTreeMap::new();
    for (i, group) in groups.iter().enumerate().skip(2) {
        let link = key(fixed.min(group[0]));
        choices.entry(link).or_insert_with(Vec::new).push(i - 1);
    }
    Some(choices.into_values())
}

fn empty_text(part: &ContentPart) -> bool {
    matches!(part, ContentPart::Text { text } if text.is_empty())
}

fn tool_message(msg: &Message) -> bool {
    !msg.tool_calls.is_empty() || msg.role == Role::Tool || msg.tool_call_id.is_some()
}

// Only the positions of empty text blocks need saving. Copying the entire
// message here can duplicate a large image, document or audio attachment.
fn restore_empty_text(msg: &mut Message, positions: &[bool]) {
    let mut kept = std::mem::take(&mut msg.content).into_iter();
    msg.content = positions
        .iter()
        .map(|empty| {
            if *empty {
                ContentPart::Text {
                    text: String::new(),
                }
            } else {
                kept.next().expect("one retained part per occupied slot")
            }
        })
        .collect();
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

        let n = drop_order.len();
        // A pinned first user cannot start a call or a thought that depends
        // on the first surviving message. Keep truncation checks separate
        // because editing a result can still change the cost of its call.
        let additive_drops = cap.additive_messages
            || (cap.additive_tool_prefix
                && options.preserve_tool_pairs
                && (options.strategy == TrimStrategy::DropOldest
                    || groups
                        .first()
                        .is_some_and(|g| request.messages[g[0]].role == Role::User)));
        let mut min_candidate = None;
        let mut invalid_min_candidate: Option<(Request, usize, Error)> = None;
        // A hidden Claude/Gemma4/LFM thought can reappear. Removing an early turn on
        // a checkpoint can also enable a new template with larger overhead.
        // Use a linear scan and logarithmic recounts in each stable group.
        let choices = if n < 2 {
            None
        } else if !additive_drops
            && options.strategy == TrimStrategy::KeepFirstAndLast
            && self.model().backend == crate::Backend::Claude
        {
            claude_drop_sets(request, &groups).map(Iterator::collect)
        } else {
            super::templates::history_drop_sets(self, request, &groups, &drop_order)
        };
        if let Some(choices) = choices {
            let probe = |k| -> Result<TrimResult, Error> {
                let (request, dropped_messages) = build_candidate(k);
                let count = self.count_request(&request)?;
                Ok(TrimResult {
                    request,
                    count,
                    dropped_messages,
                    truncated_last: false,
                })
            };
            let mut best = None;
            let mut limit = n;
            for drops in choices {
                let mut lo = 0;
                let mut hi = drops.partition_point(|&k| k < limit);
                while lo < hi {
                    let mid = lo + (hi - lo) / 2;
                    let result = probe(drops[mid])?;
                    if result.count.total <= input_budget {
                        best = Some(result);
                        limit = drops[mid];
                        hi = mid;
                    } else {
                        lo = mid + 1;
                    }
                }
            }
            if let Some(result) = best {
                return Ok(result);
            }
            // The final drop can also switch to a single-user renderer, which may
            // reject reserved checkpoint markers (e.g. Devstral `[IMG]`, Aion controls).
            match probe(n) {
                Ok(last) => {
                    if last.count.total <= input_budget {
                        return Ok(last);
                    }
                    min_candidate = Some((last.request, last.count, last.dropped_messages));
                }
                Err(err) => {
                    if !options.truncate_last {
                        return Err(err);
                    }
                    let (cand, dropped) = build_candidate(n);
                    invalid_min_candidate = Some((cand, dropped, err));
                }
            }
        }

        // Fast O(T) additive path (OpenAI, Anthropic, Gemini, generic): we already captured exact
        // per-message breakdowns + framing during the initial count, so selecting the minimum
        // prefix of `drop_order` takes O(M) integer prefix sums with zero intermediate clones or
        // recounts, building the final trimmed `Request` once.
        if n > 0 && additive_drops && min_candidate.is_none() && invalid_min_candidate.is_none() {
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
                match subtract_dropped(drop_count, &cand) {
                    Ok(final_count) => {
                        if final_count.total <= input_budget {
                            return Ok(TrimResult {
                                request: cand,
                                count: final_count,
                                dropped_messages,
                                truncated_last: false,
                            });
                        }
                    }
                    Err(err) if drop_count == n => {
                        if !options.truncate_last {
                            return Err(err);
                        }
                        invalid_min_candidate = Some((cand, dropped_messages, err));
                    }
                    Err(err) => return Err(err),
                }
            } else {
                let (cand, dropped_messages) = build_candidate(n);
                match subtract_dropped(n, &cand) {
                    Ok(min_count) => {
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
                    Err(err) => {
                        if !options.truncate_last {
                            return Err(err);
                        }
                        invalid_min_candidate = Some((cand, dropped_messages, err));
                    }
                }
            }
        }
        if n > 0 && min_candidate.is_none() && invalid_min_candidate.is_none() {
            let needs_final_split = crate::request::templates::uses_open_weight_template(self);
            let probe = |k: usize| -> Result<(Request, RequestCount, usize), Error> {
                let (cand, dropped) = build_candidate(k);
                let count = self.count_request_inner(&cand, !needs_final_split)?;
                Ok((cand, count, dropped))
            };
            // Search multi-turn candidates `1..n` before probing `k = n`, because the final
            // single-user drop can trigger checkpoint reserved-marker rejections (Devstral, Aion).
            let search_max = n.saturating_sub(1);
            if search_max > 0 {
                let start = if search_max <= 4 {
                    search_max.div_ceil(2)
                } else {
                    let mut removed = 0u64;
                    let mut start = search_max;
                    for (k, &g) in drop_order[..search_max].iter().enumerate() {
                        for &idx in &groups[g] {
                            removed = removed.saturating_add(
                                self.message_cost_estimate(&request.messages[idx])?,
                            );
                        }
                        if initial.total.saturating_sub(removed) <= input_budget {
                            start = k + 1;
                            break;
                        }
                    }
                    start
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
                    while lo < search_max {
                        let k = lo.saturating_add(step).min(search_max);
                        let result = probe(k)?;
                        if result.1.total <= input_budget {
                            hi = Some((k, result));
                            break;
                        }
                        lo = k;
                        step = step.saturating_mul(2);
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
            match probe(n) {
                Ok(last) => {
                    if last.1.total <= input_budget {
                        let final_count = if needs_final_split {
                            self.count_request(&last.0)?
                        } else {
                            last.1
                        };
                        return Ok(TrimResult {
                            request: last.0,
                            count: final_count,
                            dropped_messages: last.2,
                            truncated_last: false,
                        });
                    }
                    min_candidate = Some(last);
                }
                Err(err) => {
                    if !options.truncate_last {
                        return Err(err);
                    }
                    let (cand, dropped) = build_candidate(n);
                    invalid_min_candidate = Some((cand, dropped, err));
                }
            }
        }

        // If dropping all history produced a single-user candidate rejected by a checkpoint's
        // reserved-marker guard (e.g. Devstral `[IMG]`, Aion control tokens), try recovering via
        // `truncate_last` by finding the longest valid fitting prefix of the remaining text.
        if let Some((mut cand, dropped_messages, orig_err)) = invalid_min_candidate {
            let target_msgs: Vec<usize> = cand
                .messages
                .iter()
                .enumerate()
                .rev()
                .filter_map(|(mi, m)| {
                    (!matches!(m.role, Role::System | Role::Developer)).then_some(mi)
                })
                .collect();
            let mut recovered: Option<RequestCount> = None;
            for &msg_idx in &target_msgs {
                let mut part_idx = cand.messages[msg_idx].content.len();
                while part_idx > 0 {
                    part_idx -= 1;
                    let original = match &cand.messages[msg_idx].content[part_idx] {
                        ContentPart::Text { text } if !text.is_empty() => text.clone(),
                        _ => continue,
                    };
                    let orig_tokens = self.text_tokens(&original)?;
                    // Test whether clearing this part yields a valid request.
                    if let ContentPart::Text { text } =
                        &mut cand.messages[msg_idx].content[part_idx]
                    {
                        text.clear();
                    }
                    match self.count_request(&cand) {
                        Ok(zero_count) => {
                            if zero_count.total <= input_budget {
                                // Binary-search the longest valid fitting prefix.
                                let mut lo = 0u64;
                                let mut hi = orig_tokens;
                                let mut best = (String::new(), zero_count);
                                while hi.saturating_sub(lo) > 1 {
                                    let mid = lo + (hi - lo) / 2;
                                    let prefix = self.truncate(&original, mid)?.to_owned();
                                    if let ContentPart::Text { text } =
                                        &mut cand.messages[msg_idx].content[part_idx]
                                    {
                                        *text = prefix.clone();
                                    }
                                    match self.count_request(&cand) {
                                        Ok(c) if c.total <= input_budget => {
                                            lo = mid;
                                            best = (prefix, c);
                                        }
                                        _ => hi = mid,
                                    }
                                }
                                if let ContentPart::Text { text } =
                                    &mut cand.messages[msg_idx].content[part_idx]
                                {
                                    *text = best.0;
                                }
                                return Ok(TrimResult {
                                    request: cand,
                                    count: best.1,
                                    dropped_messages,
                                    truncated_last: true,
                                });
                            }
                            recovered = Some(zero_count);
                            break;
                        }
                        Err(_) => {
                            if let ContentPart::Text { text } =
                                &mut cand.messages[msg_idx].content[part_idx]
                            {
                                *text = original;
                            }
                        }
                    }
                }
                if recovered.is_some() {
                    break;
                }
            }
            if let Some(count) = recovered {
                min_candidate = Some((cand, count, dropped_messages));
            } else {
                return Err(orig_err);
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
                    let mut saved = Vec::new();
                    for &mi in &target_msgs {
                        let msg = &mut cand.messages[mi];
                        if !msg.content.iter().any(empty_text) {
                            continue;
                        }
                        if msg.content.iter().any(|part| !empty_text(part))
                            || tool_message(msg)
                            || msg
                                .reasoning_content
                                .as_deref()
                                .is_some_and(|r| !r.is_empty())
                        {
                            let positions: Vec<_> = msg.content.iter().map(empty_text).collect();
                            saved.push((mi, positions));
                            msg.content.retain(|part| !empty_text(part));
                        }
                    }
                    if saved.is_empty() {
                        return count;
                    }
                    let recounted = self.count_request(cand);
                    if count.total > input_budget {
                        // The last attempt may still leave us over budget.
                        // Report the size after trimming and skip rollback.
                        return recounted.unwrap_or(count);
                    }
                    if let Ok(fit) = recounted
                        && fit.total <= input_budget
                    {
                        return fit;
                    }
                    // Removing a separator can change template merges.
                    // Restore the known fit before trying one message at a time.
                    for (mi, positions) in &saved {
                        restore_empty_text(&mut cand.messages[*mi], positions);
                    }
                    for (mi, positions) in saved {
                        cand.messages[mi].content.retain(|part| !empty_text(part));
                        match self.count_request(cand) {
                            Ok(fit) if fit.total <= input_budget => count = fit,
                            _ => restore_empty_text(&mut cand.messages[mi], &positions),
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
                    let msg = &mut fast_cand.messages[msg_idx];
                    let preserve_content = is_claude && !tool_message(msg);
                    let mut remaining = if preserve_content {
                        msg.content.iter().filter(|p| !empty_text(p)).count()
                    } else {
                        0
                    };
                    let reasoning = msg
                        .reasoning_content
                        .as_deref()
                        .is_some_and(|s| !s.is_empty());
                    for part in msg.content.iter_mut().rev() {
                        let ContentPart::Text { text } = part else {
                            continue;
                        };
                        if text.is_empty() {
                            continue;
                        }
                        let orig_tokens = self.text_tokens(text)?;
                        if orig_tokens == 0 {
                            continue;
                        }
                        if excess < orig_tokens {
                            *text = self.truncate(text, orig_tokens - excess)?.to_owned();
                            touched = true;
                            excess = 0;
                            break 'fast_outer;
                        } else if !preserve_content || remaining > 1 || reasoning {
                            text.clear();
                            remaining = remaining.saturating_sub(1);
                            touched = true;
                            excess -= orig_tokens;
                        } else if orig_tokens > 1 {
                            *text = self.truncate(text, 1)?.to_owned();
                            touched = true;
                            excess -= orig_tokens - 1;
                        }
                        if excess == 0 {
                            break 'fast_outer;
                        }
                    }
                    if let Some(ref reasoning) = msg.reasoning_content
                        && !reasoning.is_empty()
                    {
                        let orig_tokens = self.text_tokens(reasoning)?;
                        if orig_tokens > 0 {
                            if excess < orig_tokens {
                                let target = orig_tokens - excess;
                                let truncated = self.truncate(reasoning, target)?.to_owned();
                                msg.reasoning_content =
                                    (!truncated.is_empty()).then_some(truncated);
                                touched = true;
                                excess = 0;
                                break 'fast_outer;
                            } else if !preserve_content || remaining > 0 {
                                msg.reasoning_content = None;
                                touched = true;
                                excess = excess.saturating_sub(orig_tokens);
                                if excess == 0 {
                                    break 'fast_outer;
                                }
                            } else if orig_tokens > 1 {
                                let truncated = self.truncate(reasoning, 1)?.to_owned();
                                msg.reasoning_content =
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
            // Some templates keep a separator for an empty text part next
            // to an image. A final recount without that part may fit.
            count = cleanup_emptied_parts(&mut cand, count);
            if count.total <= input_budget {
                return Ok(TrimResult {
                    request: cand,
                    count,
                    dropped_messages,
                    truncated_last: true,
                });
            }
        }

        Err(Error::Invalid(format!(
            "remaining request ({} tokens) exceeds input budget ({} tokens)",
            count.total, input_budget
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
