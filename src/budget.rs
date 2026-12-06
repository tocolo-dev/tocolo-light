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
    pub fn fits(&self, text: &str, budget: u64) -> Result<bool, Error> {
        Ok(self.text_tokens(text)? <= budget)
    }

    /// Return a UTF-8 prefix whose independently counted cost fits the budget.
    /// The prefix can underfill the budget because token counts can decrease
    /// across a merge. The returned boundary is always checked.
    pub fn truncate<'a>(&self, text: &'a str, budget: u64) -> Result<&'a str, Error> {
        if self.fits(text, budget)? {
            return Ok(text);
        }
        self.fitting_prefix(text, budget)
    }

    fn fitting_prefix<'a>(&self, text: &'a str, budget: u64) -> Result<&'a str, Error> {
        if text.is_empty() {
            return Ok(text);
        }
        // Start near the expected capacity and expand only as needed. When
        // chunking a large document this avoids counting the entire tail.
        let guess = usize::try_from(budget.saturating_mul(3)).unwrap_or(usize::MAX);
        let mut probe = text.ceil_char_boundary(guess.clamp(1, text.len()));
        let mut low = 0;
        while self.fits(&text[..probe], budget)? {
            low = probe;
            if low == text.len() {
                return Ok(text);
            }
            probe = text.ceil_char_boundary(low.saturating_mul(2).min(text.len()));
        }
        let mut high = probe;
        while low < high {
            let mid = text.floor_char_boundary(low + (high - low) / 2);
            if mid == low {
                break;
            }
            if self.fits(&text[..mid], budget)? {
                low = mid;
            } else {
                high = mid;
            }
        }
        if low == 0 {
            let first = text.ceil_char_boundary(1);
            if self.fits(&text[..first], budget)? {
                return Ok(&text[..first]);
            }
        }
        Ok(&text[..low])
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
}

impl BatchPlanner {
    pub fn plan(&self, tokens: &[u64], order: BatchOrder) -> Result<Vec<Batch>, Error> {
        if self.max_items == 0 || self.overhead_tokens > self.max_tokens {
            return Err(Error::Invalid("invalid batch capacity".into()));
        }
        let mut indices: Vec<_> = (0..tokens.len()).collect();
        if matches!(order, BatchOrder::FirstFitDecreasing) {
            indices.sort_by_key(|&i| std::cmp::Reverse(tokens[i]));
        }
        let mut batches: Vec<Batch> = Vec::new();
        for index in indices {
            let n = tokens[index];
            if n > self.max_tokens - self.overhead_tokens {
                return Err(Error::Invalid(format!(
                    "item {index} exceeds batch token capacity"
                )));
            }
            let accepts =
                |b: &&mut Batch| b.items.len() < self.max_items && n <= self.max_tokens - b.tokens;
            let batch = match order {
                BatchOrder::Input => batches.last_mut().filter(accepts),
                BatchOrder::FirstFitDecreasing => batches.iter_mut().find(accepts),
            };
            if let Some(batch) = batch {
                batch.items.push(index);
                batch.tokens += n;
            } else {
                batches.push(Batch {
                    items: vec![index],
                    tokens: self.overhead_tokens + n,
                });
            }
        }
        Ok(batches)
    }
}
