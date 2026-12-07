//! Offline request limits and deterministic batch planning.
use crate::{Counter, Error};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ModelLimits {
    pub context_window: Option<u64>,
    pub max_input_tokens: Option<u64>,
    pub max_output_tokens: Option<u64>,
}

#[derive(Debug, Serialize)]
pub struct ContextCheck {
    /// None when no combined window is known and no known individual bound failed.
    pub fits: Option<bool>,
    pub remaining_context: Option<u64>,
    pub input_overflow: u64,
    pub output_overflow: u64,
    pub context_overflow: Option<u64>,
}

impl ModelLimits {
    pub fn check(&self, input: u64, reserved_output: u64) -> Result<ContextCheck, Error> {
        let total = input
            .checked_add(reserved_output)
            .ok_or_else(|| Error::Invalid("input plus output reservation exceeds u64".into()))?;
        let input_overflow = self.max_input_tokens.map_or(0, |m| input.saturating_sub(m));
        let output_overflow = self
            .max_output_tokens
            .map_or(0, |m| reserved_output.saturating_sub(m));
        let context_overflow = self.context_window.map(|m| total.saturating_sub(m));
        let fits = if input_overflow > 0 || output_overflow > 0 {
            Some(false)
        } else {
            context_overflow.map(|n| n == 0)
        };
        Ok(ContextCheck {
            fits,
            remaining_context: self.context_window.map(|m| m.saturating_sub(total)),
            input_overflow,
            output_overflow,
            context_overflow,
        })
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ChunkBoundary {
    /// Split at the exact UTF-8 character boundary fitting the token budget.
    #[default]
    Token,
    /// Prefer breaking on newline boundaries when present in the second half of the window.
    Line,
    /// Prefer breaking on blank-line paragraph boundaries, falling back to lines.
    Paragraph,
    /// Prefer breaking on sentence-ending punctuation followed by whitespace, falling back to lines.
    Sentence,
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ChunkOptions {
    pub max_tokens: u64,
    #[serde(default)]
    pub overlap_tokens: u64,
    #[serde(default)]
    pub boundary: ChunkBoundary,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Chunk<'a> {
    pub text: &'a str,
    pub start_byte: usize,
    pub end_byte: usize,
    pub tokens: u64,
}

impl Counter {
    pub fn check_context(
        &self,
        input_tokens: u64,
        reserved_output: u64,
    ) -> Result<ContextCheck, Error> {
        self.model()
            .limits
            .unwrap_or_default()
            .check(input_tokens, reserved_output)
    }

    /// Fast budget check. Byte-level BPE backends short-circuit in O(1) when
    /// the UTF-8 byte length already guarantees `tokens <= budget`.
    pub fn fits(&self, text: &str, budget: u64) -> Result<bool, Error> {
        if text.is_empty() {
            return Ok(true);
        }
        if self.bytes_upper_bound_tokens() && (text.len() as u64) <= budget {
            return Ok(true);
        }
        Ok(self.text_tokens(text)? <= budget)
    }

    /// Return a UTF-8 prefix whose independently counted cost fits the budget.
    /// Probes incrementally from the expected prefix length instead of tokenizing
    /// the entire input first.
    pub fn truncate<'a>(&self, text: &'a str, budget: u64) -> Result<&'a str, Error> {
        if text.is_empty() || budget == 0 {
            return Ok(if !text.is_empty() && self.fits(text, 0)? {
                text
            } else {
                ""
            });
        }
        if self.bytes_upper_bound_tokens() && (text.len() as u64) <= budget {
            return Ok(text);
        }
        self.fitting_prefix(text, budget)
    }

    fn fitting_prefix<'a>(&self, text: &'a str, budget: u64) -> Result<&'a str, Error> {
        Ok(self.fitting_prefix_counted(text, budget)?.0)
    }

    /// Find a UTF-8 prefix that fits `budget` and whose next character boundary does
    /// not, returning the prefix with its exact independently counted token cost.
    ///
    /// The search extrapolates the observed bytes-per-token ratio until it brackets the
    /// boundary, then interpolates on token counts. Bisection is interleaved whenever an
    /// interpolated probe fails to halve the bracket, so worst-case probes stay
    /// logarithmic while typical text needs a handful of counts instead of ~15.
    fn fitting_prefix_counted<'a>(
        &self,
        text: &'a str,
        budget: u64,
    ) -> Result<(&'a str, u64), Error> {
        if text.is_empty() {
            return Ok((text, 0));
        }
        let len = text.len();
        let (mut low, mut low_tokens) = (0usize, 0u64);
        // Start near the expected capacity so chunking a large document never counts the tail.
        let guess = usize::try_from(budget.saturating_mul(3)).unwrap_or(usize::MAX);
        let mut probe = text.ceil_char_boundary(guess.clamp(1, len));
        let mut extrapolations = 0u32;
        let (mut high, mut high_tokens) = loop {
            let tokens = self.text_tokens(&text[..probe])?;
            if tokens > budget {
                break (probe, tokens);
            }
            (low, low_tokens) = (probe, tokens);
            if low == len {
                return Ok((text, tokens));
            }
            extrapolations += 1;
            let next = if tokens == 0 || extrapolations > 3 {
                low.saturating_mul(2)
            } else {
                // Overshoot the extrapolated boundary slightly so the next probe brackets it.
                let remaining = u128::from(budget - tokens);
                let est = low as u128 * remaining / u128::from(tokens);
                low.saturating_add(usize::try_from(est + est / 16 + 16).unwrap_or(usize::MAX))
            };
            probe = text.ceil_char_boundary(next.clamp(low + 1, len));
        };
        let mut bisect_next = false;
        loop {
            let next_char = text.ceil_char_boundary(low + 1);
            if next_char >= high {
                break;
            }
            let width = high - low;
            let target = if bisect_next {
                low + width / 2
            } else {
                // Interpolate where the token count crosses `budget + 0.5`.
                let num = 2 * u128::from(budget - low_tokens) + 1;
                let den = 2 * u128::from(high_tokens - low_tokens);
                low + usize::try_from(width as u128 * num / den).unwrap_or(width)
            };
            let mut mid = text.floor_char_boundary(target.clamp(low + 1, high - 1));
            if mid <= low {
                mid = next_char;
            }
            let tokens = self.text_tokens(&text[..mid])?;
            if tokens <= budget {
                (low, low_tokens) = (mid, tokens);
            } else {
                (high, high_tokens) = (mid, tokens);
            }
            bisect_next = !bisect_next && (high - low) * 2 > width;
        }
        Ok((&text[..low], low_tokens))
    }

    /// Non-overlapping slices in source order. Concatenation recovers every
    /// original byte. If no probed nonempty prefix fits, the caller must increase the budget.
    pub fn chunks<'a>(&self, mut text: &'a str, budget: u64) -> Result<Vec<&'a str>, Error> {
        let mut result = Vec::new();
        while !text.is_empty() {
            let prefix = self.fitting_prefix(text, budget)?;
            if prefix.is_empty() {
                return Err(Error::Invalid(
                    "could not fit a nonempty prefix within the chunk budget".into(),
                ));
            }
            result.push(prefix);
            text = &text[prefix.len()..];
        }
        Ok(result)
    }

    /// Split text into budgeted chunks with optional token overlap and semantic boundary preference.
    pub fn chunk_with<'a>(
        &self,
        text: &'a str,
        options: ChunkOptions,
    ) -> Result<Vec<Chunk<'a>>, Error> {
        if options.max_tokens == 0 {
            if text.is_empty() {
                return Ok(Vec::new());
            }
            return Err(Error::Invalid("chunk max_tokens must be positive".into()));
        }
        if options.overlap_tokens >= options.max_tokens {
            return Err(Error::Invalid(
                "chunk overlap_tokens must be smaller than max_tokens".into(),
            ));
        }
        let mut chunks = Vec::new();
        let mut start = 0;
        while start < text.len() {
            let remaining = &text[start..];
            let (max_prefix, max_tokens) =
                self.fitting_prefix_counted(remaining, options.max_tokens)?;
            if max_prefix.is_empty() {
                return Err(Error::Invalid(
                    "could not fit a nonempty prefix within the chunk budget".into(),
                ));
            }
            let slice = if start + max_prefix.len() == text.len() {
                max_prefix
            } else {
                snap_boundary(max_prefix, options.boundary)
            };
            let end = start + slice.len();
            // The search already counted `max_prefix`; recount only when a boundary snapped it.
            let tokens = if slice.len() == max_prefix.len() {
                max_tokens
            } else {
                self.text_tokens(slice)?
            };
            chunks.push(Chunk {
                text: slice,
                start_byte: start,
                end_byte: end,
                tokens,
            });
            if end == text.len() {
                break;
            }
            if options.overlap_tokens == 0 {
                start = end;
            } else {
                let target_step = tokens.saturating_sub(options.overlap_tokens);
                let step = if target_step == 0 {
                    slice.ceil_char_boundary(1)
                } else {
                    self.fitting_prefix(slice, target_step)?
                        .len()
                        .max(slice.ceil_char_boundary(1))
                };
                start += step.min(slice.len());
            }
        }
        Ok(chunks)
    }
}

fn snap_boundary(prefix: &str, boundary: ChunkBoundary) -> &str {
    if matches!(boundary, ChunkBoundary::Token) {
        return prefix;
    }
    let min_keep = prefix.len() / 2;
    let find_paragraph = || {
        prefix
            .rfind("\n\n")
            .map(|i| i + 2)
            .filter(|&i| i >= min_keep)
    };
    let find_line = || prefix.rfind('\n').map(|i| i + 1).filter(|&i| i >= min_keep);
    let find_sentence = || {
        let bytes = prefix.as_bytes();
        let mut best = None;
        for (i, ch) in prefix.char_indices() {
            if matches!(ch, '.' | '!' | '?') {
                let after = i + ch.len_utf8();
                if after >= min_keep && after < bytes.len() && bytes[after].is_ascii_whitespace() {
                    best = Some(after + 1);
                }
            }
        }
        best
    };
    let cut = match boundary {
        ChunkBoundary::Token => None,
        ChunkBoundary::Paragraph => find_paragraph().or_else(find_line),
        ChunkBoundary::Sentence => find_sentence().or_else(find_line),
        ChunkBoundary::Line => find_line(),
    };
    match cut {
        Some(i) if i > 0 && i <= prefix.len() && prefix.is_char_boundary(i) => &prefix[..i],
        _ => prefix,
    }
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum BatchOrder {
    Input,
    FirstFitDecreasing,
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct BatchPlanner {
    pub max_tokens: u64,
    pub max_items: usize,
    #[serde(default)]
    pub overhead_tokens: u64,
}

#[derive(Debug, Serialize)]
pub struct Batch {
    /// Original indices, including when the planner reorders requests.
    pub items: Vec<usize>,
    pub tokens: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cost_trillionths_usd: Option<String>,
}

impl BatchPlanner {
    pub fn plan(&self, tokens: &[u64], order: BatchOrder) -> Result<Vec<Batch>, Error> {
        self.plan_internal(tokens, None, None, order)
    }

    /// Pack items subject to token, item count, and per-batch cost caps (in trillionths of a dollar).
    pub fn plan_with_costs(
        &self,
        tokens: &[u64],
        costs_trillionths: &[u128],
        max_cost_trillionths: u128,
        order: BatchOrder,
    ) -> Result<Vec<Batch>, Error> {
        if tokens.len() != costs_trillionths.len() {
            return Err(Error::Invalid("tokens and costs lengths must match".into()));
        }
        self.plan_internal(
            tokens,
            Some(costs_trillionths),
            Some(max_cost_trillionths),
            order,
        )
    }

    fn plan_internal(
        &self,
        tokens: &[u64],
        costs: Option<&[u128]>,
        max_cost: Option<u128>,
        order: BatchOrder,
    ) -> Result<Vec<Batch>, Error> {
        if self.max_items == 0 || self.overhead_tokens > self.max_tokens {
            return Err(Error::Invalid("invalid batch capacity".into()));
        }
        let mut indices: Vec<_> = (0..tokens.len()).collect();
        if matches!(order, BatchOrder::FirstFitDecreasing) {
            indices.sort_by_key(|&i| std::cmp::Reverse(tokens[i]));
        }
        let mut batches: Vec<(Batch, u128)> = Vec::new();
        for index in indices {
            let n = tokens[index];
            let c = costs.map_or(0, |arr| arr[index]);
            if n > self.max_tokens - self.overhead_tokens {
                return Err(Error::Invalid(format!(
                    "item {index} exceeds batch token capacity"
                )));
            }
            if let Some(cap) = max_cost
                && c > cap
            {
                return Err(Error::Invalid(format!(
                    "item {index} exceeds batch cost capacity"
                )));
            }
            let accepts = |entry: &&mut (Batch, u128)| {
                let (b, b_cost) = entry;
                b.items.len() < self.max_items
                    && n <= self.max_tokens - b.tokens
                    && max_cost.is_none_or(|cap| c <= cap - *b_cost)
            };
            let target = match order {
                BatchOrder::Input => batches.last_mut().filter(accepts),
                BatchOrder::FirstFitDecreasing => batches.iter_mut().find(accepts),
            };
            if let Some((batch, b_cost)) = target {
                batch.items.push(index);
                batch.tokens += n;
                *b_cost += c;
            } else {
                batches.push((
                    Batch {
                        items: vec![index],
                        tokens: self.overhead_tokens + n,
                        cost_trillionths_usd: None,
                    },
                    c,
                ));
            }
        }
        Ok(batches
            .into_iter()
            .map(|(mut b, cost)| {
                if costs.is_some() {
                    b.cost_trillionths_usd = Some(cost.to_string());
                }
                b
            })
            .collect())
    }
}
