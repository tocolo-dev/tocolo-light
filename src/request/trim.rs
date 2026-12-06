//! Context-window conversation trimming that preserves system prompts, tools, and tool-call pairs.
use crate::{
    Counter, Error,
    request::{ContentPart, Request, RequestCount, Role},
};
use serde::{Deserialize, Serialize};

fn default_true() -> bool {
    true
}

/// Strategy for selecting which conversation turns to drop when trimming a [`Request`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "cli", derive(clap::ValueEnum))]
#[serde(rename_all = "snake_case")]
pub enum TrimStrategy {
    /// Drop the oldest non-system turns first, keeping the newest turns intact.
    #[default]
    DropOldest,
    /// Preserve the first non-system turn and the newest turns, dropping middle turns first.
    KeepFirstAndLast,
}

/// Budget and preservation options for [`Counter::trim_request`].
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TrimOptions {
    /// Total token budget (input + reserved output).
    pub max_tokens: u64,
    /// Tokens reserved for model output; input must fit within `max_tokens - reserved_output`.
    #[serde(default)]
    pub reserved_output: u64,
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

/// Result of trimming a [`Request`] to fit within a token budget.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TrimResult {
    pub request: Request,
    pub count: RequestCount,
    pub dropped_messages: usize,
    pub truncated_last: bool,
}

impl Counter {
    /// Trim a multi-turn [`Request`] to fit within `options.max_tokens - options.reserved_output`.
    ///
    /// System/developer messages, tools, and `response_format` are always preserved. When
    /// `options.preserve_tool_pairs` is enabled (the default), an assistant turn with `tool_calls`
    /// and its immediately following `Role::Tool` replies are dropped atomically.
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

        let initial = self.count_request(request)?;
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
                i += 1;
                while i < request.messages.len() && request.messages[i].role == Role::Tool {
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

        // Binary-search the minimum prefix of `drop_order` whose removal fits `input_budget`.
        if !drop_order.is_empty() {
            let (min_req, min_dropped) = build_candidate(drop_order.len());
            let min_count = self.count_request(&min_req)?;
            if min_count.total <= input_budget {
                let mut lo = 1usize;
                let mut hi = drop_order.len();
                let mut best = (min_req, min_count, min_dropped);
                while lo < hi {
                    let mid = lo + (hi - lo) / 2;
                    let (cand, n_dropped) = build_candidate(mid);
                    let cnt = self.count_request(&cand)?;
                    if cnt.total <= input_budget {
                        best = (cand, cnt, n_dropped);
                        hi = mid;
                    } else {
                        lo = mid + 1;
                    }
                }
                return Ok(TrimResult {
                    request: best.0,
                    count: best.1,
                    dropped_messages: best.2,
                    truncated_last: false,
                });
            }
        }

        // All droppable history removed, still over budget.
        let (mut cand, dropped_messages) = build_candidate(drop_order.len());
        let mut count = self.count_request(&cand)?;
        if options.truncate_last
            && let Some((msg_idx, part_idx)) = cand
                .messages
                .iter()
                .enumerate()
                .rev()
                .find(|(_, m)| !matches!(m.role, Role::System | Role::Developer))
                .and_then(|(mi, m)| {
                    m.content
                        .iter()
                        .enumerate()
                        .rev()
                        .find(|(_, p)| matches!(p, ContentPart::Text { .. }))
                        .map(|(pi, _)| (mi, pi))
                })
        {
            let original = match &cand.messages[msg_idx].content[part_idx] {
                ContentPart::Text { text } => text.clone(),
                _ => unreachable!(),
            };
            let orig_tokens = self.text_tokens(&original)?;
            let excess = count.total.saturating_sub(input_budget);
            let mut target = orig_tokens.saturating_sub(excess);
            loop {
                if let ContentPart::Text { text } = &mut cand.messages[msg_idx].content[part_idx] {
                    *text = self.truncate(&original, target)?.to_owned();
                }
                count = self.count_request(&cand)?;
                if count.total <= input_budget {
                    return Ok(TrimResult {
                        request: cand,
                        count,
                        dropped_messages,
                        truncated_last: true,
                    });
                }
                if target == 0 {
                    break;
                }
                let overshoot = count.total - input_budget;
                target = target.saturating_sub(overshoot.max(1));
            }
        }

        Err(Error::Invalid(format!(
            "request overhead ({} tokens) exceeds input budget ({} tokens)",
            count.total, input_budget
        )))
    }
}
