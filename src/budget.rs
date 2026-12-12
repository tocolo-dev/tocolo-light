//! Offline request limits and deterministic batch planning.
use crate::{Counter, Error};
use serde::{Deserialize, Serialize};

/// Token limits recorded for a model's context window, input, and output.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ModelLimits {
    /// Maximum combined input + output tokens, when known.
    pub context_window: Option<u64>,
    /// Maximum input tokens, when specified separately from `context_window`.
    pub max_input_tokens: Option<u64>,
    /// Maximum output tokens per request, when known.
    pub max_output_tokens: Option<u64>,
}

/// Result of checking `(input_tokens, reserved_output)` against [`ModelLimits`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContextCheck {
    /// `None` when no combined window is known and no known individual bound failed.
    pub fits: Option<bool>,
    /// Remaining combined tokens before hitting `context_window`, if known.
    pub remaining_context: Option<u64>,
    /// Tokens exceeding `max_input_tokens` (0 if within bounds or unknown).
    pub input_overflow: u64,
    /// Tokens exceeding `max_output_tokens` (0 if within bounds or unknown).
    pub output_overflow: u64,
    /// Tokens exceeding `context_window` (0 if within bounds), or `None` if unknown.
    pub context_overflow: Option<u64>,
}

impl ModelLimits {
    /// Evaluate whether `input + reserved_output` fits within these limits.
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

/// Boundary preference used when splitting text with [`Counter::chunk_with`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Deserialize, Serialize)]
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

/// Configuration for [`Counter::chunk_with`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ChunkOptions {
    /// Maximum token budget per emitted chunk.
    pub max_tokens: u64,
    /// Number of trailing tokens repeated at the start of the next chunk (must be `< max_tokens`).
    #[serde(default)]
    pub overlap_tokens: u64,
    /// Preferred split boundary within the token window.
    #[serde(default)]
    pub boundary: ChunkBoundary,
}

impl Default for ChunkOptions {
    fn default() -> Self {
        Self {
            max_tokens: 512,
            overlap_tokens: 0,
            boundary: ChunkBoundary::Token,
        }
    }
}

/// One chunk slice emitted by [`Counter::chunk_with`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Chunk<'a> {
    /// UTF-8 text slice from the original input.
    pub text: &'a str,
    /// Inclusive UTF-8 start byte offset in the original input.
    pub start_byte: usize,
    /// Exclusive UTF-8 end byte offset in the original input.
    pub end_byte: usize,
    /// Independently counted tokens for `text`.
    pub tokens: u64,
}

impl Counter {
    /// Check `(input_tokens, reserved_output)` against this model's catalog [`ModelLimits`].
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

    pub(crate) fn request_limits(&self) -> ModelLimits {
        let mut limits = self.model().limits.unwrap_or_default();
        if self.model().vision == Some(crate::Vision::OpenEmbed) {
            // The raw cap reserves one pooling marker. The processor count
            // already includes it, so compare that total to the full window.
            limits.max_input_tokens = limits.context_window;
        }
        limits
    }

    /// Fast budget check. Byte-level/byte-bounded backends short-circuit in O(1) when
    /// `text.len() <= budget`, and hint-capable backends short-circuit in O(budget) once
    /// independent prefix pieces prove `tokens > budget` without scanning the remaining tail.
    pub fn fits(&self, text: &str, budget: u64) -> Result<bool, Error> {
        if text.is_empty() {
            return Ok(true);
        }
        if budget == 0 && self.nonempty_produces_at_least_one_token() {
            return Ok(false);
        }
        if self.bytes_upper_bound_tokens() && (text.len() as u64) <= budget {
            return Ok(true);
        }
        match self.budget_prefix_hint(text, budget) {
            Some(crate::PrefixHint::Fits(_)) => Ok(true),
            Some(crate::PrefixHint::Exceeded { .. }) => Ok(false),
            Some(crate::PrefixHint::Aborted { .. }) | None => Ok(self.text_tokens(text)? <= budget),
        }
    }

    /// Return a UTF-8 prefix whose independently counted cost fits the budget.
    /// Probes incrementally from the expected prefix length instead of tokenizing
    /// the entire input first.
    pub fn truncate<'a>(&self, text: &'a str, budget: u64) -> Result<&'a str, Error> {
        if text.is_empty() {
            return Ok("");
        }
        if budget == 0 {
            if self.nonempty_produces_at_least_one_token() {
                return Ok("");
            }
            return self.fitting_prefix(text, 0);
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
    /// Preserves the invariant `fits(text, budget) ==> truncate(text, budget) == text`
    /// even on tokenizers whose prefix counts can drop as a word grows (WordPiece,
    /// Unigram, normalization, or multi-byte UTF-8 sequences).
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
        let mut high_bound: Option<(usize, u64)> = None;

        // Extend a mid-word byte offset to the next ASCII whitespace boundary (within 128 B)
        // so non-monotonic mid-word splits (e.g. `"hel"` -> 2 tokens vs `"hello"` -> 1 token)
        // do not prematurely cut inside a fitting word.
        let word_end_after = |pos: usize, limit: usize| -> Option<usize> {
            let bytes = text.as_bytes();
            if pos == 0 || pos >= limit || bytes[pos - 1].is_ascii_whitespace() {
                return None;
            }
            let cap = pos.saturating_add(128).min(limit);
            let mut end = pos;
            while end < cap && !bytes[end].is_ascii_whitespace() {
                end += 1;
            }
            let end = text.ceil_char_boundary(end.min(limit));
            (end > pos && end < limit).then_some(end)
        };

        if budget == 0 && self.nonempty_produces_at_least_one_token() {
            return Ok(("", 0));
        }

        // On hint-capable engines, scan independent prefix pieces/seams once until the budget is
        // crossed, avoiding O(N) tail scans (and O(N² / B) chunking blowups).
        let hint_res = self.budget_prefix_hint(text, budget);
        let mut proven_over_budget = false;
        if let Some(hint_val) = hint_res {
            let (hint, known_tokens) = match hint_val {
                crate::PrefixHint::Fits(whole_tokens) => return Ok((text, whole_tokens)),
                crate::PrefixHint::Exceeded { cut, tokens_at_cut } => {
                    proven_over_budget = true;
                    (cut, tokens_at_cut)
                }
                crate::PrefixHint::Aborted { cut, tokens_at_cut } => (cut, tokens_at_cut),
            };
            let h = text.floor_char_boundary(hint.min(len));
            if h > 0 {
                let ht = if let Some(t) = known_tokens.filter(|_| h == hint) {
                    debug_assert_eq!(self.text_tokens(&text[..h]).ok(), Some(t));
                    t
                } else {
                    self.text_tokens(&text[..h])?
                };
                if ht <= budget {
                    if h == len {
                        return Ok((text, ht));
                    }
                    let next_char = text.ceil_char_boundary(h + 1);
                    let nt = self.text_tokens(&text[..next_char])?;
                    if nt > budget {
                        // Before accepting `h`, check whether completing the word after `h` drops
                        // back within budget (non-monotonic subword merge).
                        if let Some(we) = word_end_after(next_char, len) {
                            let wt = self.text_tokens(&text[..we])?;
                            if wt <= budget {
                                (low, low_tokens) = (we, wt);
                            } else {
                                return Ok((&text[..h], ht));
                            }
                        } else {
                            return Ok((&text[..h], ht));
                        }
                    } else if next_char == len {
                        return Ok((text, nt));
                    } else {
                        (low, low_tokens) = (next_char, nt);
                    }
                } else {
                    high_bound = Some((h, ht));
                }
            } else {
                // First piece crossed `budget` (or hint could not advance); verify whole-input
                // invariant only if not already mathematically proven over budget.
                if !proven_over_budget
                    && len
                        <= usize::try_from(budget.saturating_mul(32))
                            .unwrap_or(usize::MAX)
                            .max(4096)
                {
                    let whole = self.text_tokens(text)?;
                    if whole <= budget {
                        return Ok((text, whole));
                    }
                }
                let first = text.ceil_char_boundary(1);
                let ft = self.text_tokens(&text[..first])?;
                if ft <= budget {
                    if first == len {
                        return Ok((text, ft));
                    }
                    (low, low_tokens) = (first, ft);
                } else if let Some(we) = word_end_after(first, len) {
                    let wt = self.text_tokens(&text[..we])?;
                    if wt <= budget {
                        (low, low_tokens) = (we, wt);
                    } else {
                        return Ok(("", 0));
                    }
                } else {
                    return Ok(("", 0));
                }
            }
        } else {
            // General fallback (non-streamable custom models, HF fallback, or non-NFC pieces):
            // verify the whole-input invariant first so `fits(s, b) => truncate(s, b) == s`.
            let whole = self.text_tokens(text)?;
            if whole <= budget {
                return Ok((text, whole));
            }
            high_bound = None;
        }

        // Anchor subsequent prefix probes at the rightmost proven zero-crossing seam inside
        // `&text[..low]` so binary-search probes only tokenize `O(mid - anchor)` bytes instead
        // of re-tokenizing all `0..mid` bytes from scratch.
        let mut anchor: Option<(usize, u64)> = if low >= 512 {
            self.find_stream_flush_cut(&text[..low], 1, low - 1)
                .and_then(|seam| {
                    self.count_stream_segment(&text[..seam], true, false)
                        .ok()
                        .map(|t| (seam, t))
                })
        } else {
            None
        };
        let count_prefix = |pos: usize, anchor: Option<(usize, u64)>| -> Result<u64, Error> {
            if let Some((a, a_tok)) = anchor
                && pos >= a
            {
                let tail_tok = self.count_stream_segment(&text[a..pos], false, true)?;
                let total = a_tok.saturating_add(tail_tok);
                debug_assert_eq!(self.text_tokens(&text[..pos]).ok(), Some(total));
                return Ok(total);
            }
            self.text_tokens(&text[..pos])
        };

        let (mut high, mut high_tokens) = if let Some(hb) = high_bound {
            hb
        } else {
            // Start near the expected capacity so chunking a large document never counts the tail.
            let guess = if low > 0 {
                low.saturating_add(32)
            } else {
                usize::try_from(budget.saturating_mul(3)).unwrap_or(usize::MAX)
            };
            let mut probe = text.ceil_char_boundary(guess.clamp(low + 1, len));
            let mut extrapolations = 0u32;
            loop {
                let tokens = count_prefix(probe, anchor)?;
                if tokens > budget {
                    if let Some(we) = word_end_after(probe, len) {
                        let wt = count_prefix(we, anchor)?;
                        if wt <= budget {
                            (low, low_tokens) = (we, wt);
                            probe =
                                text.ceil_char_boundary(we.saturating_add(32).clamp(low + 1, len));
                            continue;
                        }
                    }
                    break (probe, tokens);
                }
                (low, low_tokens) = (probe, tokens);
                if low == len {
                    return Ok((text, tokens));
                }
                if low >= anchor.map_or(512, |(a, _)| a.saturating_add(512))
                    && let Some(seam) = self.find_stream_flush_cut(
                        &text[..low],
                        anchor.map_or(1, |(a, _)| a + 1),
                        low - 1,
                    )
                {
                    let seg_tok = if let Some((a, a_tok)) = anchor {
                        self.count_stream_segment(&text[a..seam], false, false)
                            .ok()
                            .map(|dt| a_tok.saturating_add(dt))
                    } else {
                        self.count_stream_segment(&text[..seam], true, false).ok()
                    };
                    if let Some(st) = seg_tok {
                        anchor = Some((seam, st));
                    }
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
            }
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
            let tokens = count_prefix(mid, anchor)?;
            if tokens <= budget {
                (low, low_tokens) = (mid, tokens);
            } else {
                let mut extended = false;
                if let Some(we) = word_end_after(mid, high) {
                    let wt = count_prefix(we, anchor)?;
                    if wt <= budget {
                        (low, low_tokens) = (we, wt);
                        extended = true;
                    }
                }
                if !extended {
                    (high, high_tokens) = (mid, tokens);
                }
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
        if text.is_empty() {
            return Ok(Vec::new());
        }
        // Single-pass O(N) fast path when the backend provides exact token byte spans and
        // subsequent chunks can actually reuse clean newline boundaries (or text is moderate).
        let span_fast_worthwhile = text.len() >= 1024
            && (text.len() <= 65_536
                || (options.overlap_tokens == 0
                    && self.is_span_newline_isolated()
                    && matches!(
                        options.boundary,
                        ChunkBoundary::Line | ChunkBoundary::Paragraph
                    )));
        if span_fast_worthwhile && let Ok(spans) = self.token_spans(text) {
            return self.chunk_with_spans(text, options, &spans);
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
            let min_snap_tokens = if options.overlap_tokens > 0 {
                let min_progress = max_tokens
                    .saturating_sub(options.overlap_tokens)
                    .div_ceil(2);
                options.overlap_tokens.saturating_add(min_progress)
            } else {
                0
            };
            let snapped = if start + max_prefix.len() == text.len() {
                max_prefix
            } else {
                snap_boundary(
                    max_prefix,
                    options.boundary,
                    remaining[max_prefix.len()..].chars().next(),
                    min_snap_bytes(max_prefix.len(), max_tokens, min_snap_tokens),
                )
            };
            // The search already counted `max_prefix`; recount only when a boundary snapped it.
            // If shortening un-merges a boundary token and pushes the snapped slice over budget,
            // or collapses forward progress when overlapping, fall back to `max_prefix`.
            let (slice, tokens) = if snapped.len() == max_prefix.len() {
                (max_prefix, max_tokens)
            } else {
                let t = self.text_tokens(snapped)?;
                if t <= options.max_tokens && (options.overlap_tokens == 0 || t >= min_snap_tokens)
                {
                    (snapped, t)
                } else {
                    (max_prefix, max_tokens)
                }
            };
            let end = start + slice.len();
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

    /// Single-pass `chunk_with` using precomputed token byte spans. Verifies boundary
    /// exactness and falls back to `fitting_prefix_counted` on any non-isolated boundary.
    fn chunk_with_spans<'a>(
        &self,
        text: &'a str,
        options: ChunkOptions,
        spans: &[std::ops::Range<usize>],
    ) -> Result<Vec<Chunk<'a>>, Error> {
        let bytes = text.as_bytes();
        let max_tok = usize::try_from(options.max_tokens).unwrap_or(usize::MAX);
        let nl_isolated = self.is_span_newline_isolated();
        let mut chunks = Vec::new();
        let mut start = 0usize;
        let mut span_cursor = 0usize;

        while start < text.len() {
            while span_cursor < spans.len() && spans[span_cursor].start < start {
                span_cursor += 1;
            }
            let start_clean = start == 0
                || (nl_isolated
                    && span_cursor < spans.len()
                    && spans[span_cursor].start == start
                    && bytes[start - 1] == b'\n'
                    && !matches!(bytes[start], b'\r' | b'\n' | b'/'));

            let cand_tok = span_cursor.saturating_add(max_tok).min(spans.len());
            let cand_end = if cand_tok == spans.len() {
                text.len()
            } else if cand_tok > span_cursor {
                text.floor_char_boundary(spans[cand_tok - 1].end)
            } else {
                start
            };

            // Step 1: Obtain the verified maximal prefix `(max_prefix, max_tokens)` identical to
            // `fitting_prefix_counted(&text[start..], options.max_tokens)`.
            let (max_prefix, max_tokens, max_exact_tok) = if cand_end == text.len() && start_clean {
                let t = (spans.len() - span_cursor) as u64;
                if t <= options.max_tokens {
                    (&text[start..], t, Some(spans.len()))
                } else {
                    let (mp, mt) =
                        self.fitting_prefix_counted(&text[start..], options.max_tokens)?;
                    (mp, mt, None)
                }
            } else if cand_end > start && start_clean && cand_end < text.len() {
                let cand_clean = nl_isolated
                    && cand_end == spans[cand_tok - 1].end
                    && bytes[cand_end - 1] == b'\n'
                    && !matches!(bytes[cand_end], b'\r' | b'\n' | b'/');
                if cand_clean {
                    (
                        &text[start..cand_end],
                        (cand_tok - span_cursor) as u64,
                        Some(cand_tok),
                    )
                } else {
                    let tok = self.text_tokens(&text[start..cand_end])?;
                    let next_end = text.ceil_char_boundary(cand_end + 1);
                    let mid_word = cand_end > start
                        && !bytes[cand_end - 1].is_ascii_whitespace()
                        && next_end < text.len()
                        && !bytes[next_end].is_ascii_whitespace();
                    if tok <= options.max_tokens
                        && !mid_word
                        && self.text_tokens(&text[start..next_end])? > options.max_tokens
                    {
                        (
                            &text[start..cand_end],
                            tok,
                            ((cand_tok - span_cursor) as u64 == tok).then_some(cand_tok),
                        )
                    } else {
                        let (mp, mt) =
                            self.fitting_prefix_counted(&text[start..], options.max_tokens)?;
                        (mp, mt, None)
                    }
                }
            } else {
                let (mp, mt) = self.fitting_prefix_counted(&text[start..], options.max_tokens)?;
                (mp, mt, None)
            };

            if max_prefix.is_empty() {
                return Err(Error::Invalid(
                    "could not fit a nonempty prefix within the chunk budget".into(),
                ));
            }

            // Step 2: Apply boundary snapping on the verified maximal prefix, matching `chunk_with`.
            let min_snap_tokens = if options.overlap_tokens > 0 {
                let min_progress = max_tokens
                    .saturating_sub(options.overlap_tokens)
                    .div_ceil(2);
                options.overlap_tokens.saturating_add(min_progress)
            } else {
                0
            };
            let snapped = if start + max_prefix.len() == text.len() {
                max_prefix
            } else {
                snap_boundary(
                    max_prefix,
                    options.boundary,
                    text[start + max_prefix.len()..].chars().next(),
                    min_snap_bytes(max_prefix.len(), max_tokens, min_snap_tokens),
                )
            };
            let (slice, tokens, exact_end_tok) = if snapped.len() == max_prefix.len() {
                (max_prefix, max_tokens, max_exact_tok)
            } else {
                let end = start + snapped.len();
                let search_hi = max_exact_tok.unwrap_or(spans.len());
                let end_tok = if start_clean && search_hi >= span_cursor {
                    let rel = spans[span_cursor..search_hi].partition_point(|r| r.end <= end);
                    (rel > 0 && spans[span_cursor + rel - 1].end == end)
                        .then_some(span_cursor + rel)
                } else {
                    None
                };
                let end_clean = nl_isolated
                    && end_tok.is_some()
                    && end > start
                    && bytes[end - 1] == b'\n'
                    && !matches!(bytes[end], b'\r' | b'\n' | b'/');
                if end_clean {
                    let et = end_tok.unwrap();
                    let tok = (et - span_cursor) as u64;
                    if tok <= options.max_tokens
                        && (options.overlap_tokens == 0 || tok >= min_snap_tokens)
                    {
                        (snapped, tok, Some(et))
                    } else {
                        (max_prefix, max_tokens, max_exact_tok)
                    }
                } else {
                    let tok = self.text_tokens(snapped)?;
                    if tok <= options.max_tokens
                        && (options.overlap_tokens == 0 || tok >= min_snap_tokens)
                    {
                        (
                            snapped,
                            tok,
                            end_tok.filter(|&et| (et - span_cursor) as u64 == tok),
                        )
                    } else {
                        (max_prefix, max_tokens, max_exact_tok)
                    }
                }
            };

            let end = start + slice.len();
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
                } else if let Some(et) = exact_end_tok
                    && start_clean
                    && let Some(step_tok) = usize::try_from(target_step).ok()
                    && span_cursor + step_tok < et
                {
                    let cand_start = text.floor_char_boundary(spans[span_cursor + step_tok].start);
                    let cand_len = cand_start.saturating_sub(start);
                    let step_clean = nl_isolated
                        && cand_len > 0
                        && cand_start <= end
                        && spans[span_cursor + step_tok - 1].end == cand_start
                        && bytes[cand_start - 1] == b'\n'
                        && !matches!(bytes[cand_start], b'\r' | b'\n' | b'/');
                    if step_clean {
                        cand_len
                    } else if cand_len > 0 && cand_len <= slice.len() {
                        let tok = self.text_tokens(&slice[..cand_len])?;
                        let next_ok = cand_len == slice.len()
                            || self
                                .text_tokens(&slice[..slice.ceil_char_boundary(cand_len + 1)])?
                                > target_step;
                        if tok <= target_step && next_ok {
                            cand_len
                        } else {
                            self.fitting_prefix(slice, target_step)?
                                .len()
                                .max(slice.ceil_char_boundary(1))
                        }
                    } else {
                        self.fitting_prefix(slice, target_step)?
                            .len()
                            .max(slice.ceil_char_boundary(1))
                    }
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

fn min_snap_bytes(prefix_len: usize, max_tokens: u64, min_snap_tokens: u64) -> usize {
    let half = prefix_len / 2;
    if min_snap_tokens == 0 || max_tokens == 0 {
        return half;
    }
    let scaled = ((prefix_len as u128).saturating_mul(u128::from(min_snap_tokens))
        / u128::from(max_tokens)) as usize;
    scaled.clamp(half, prefix_len)
}

fn snap_boundary(
    prefix: &str,
    boundary: ChunkBoundary,
    next_char: Option<char>,
    min_keep: usize,
) -> &str {
    if matches!(boundary, ChunkBoundary::Token) {
        return prefix;
    }
    let find_paragraph = || {
        let lf = prefix.rfind("\n\n").map(|i| i + 2);
        let crlf = prefix.rfind("\r\n\r\n").map(|i| i + 4);
        lf.into_iter().chain(crlf).filter(|&i| i >= min_keep).max()
    };
    let find_line = || prefix.rfind('\n').map(|i| i + 1).filter(|&i| i >= min_keep);
    let find_sentence = || {
        for (i, ch) in prefix.char_indices().rev() {
            let is_cjk = matches!(ch, '。' | '！' | '？');
            if !is_cjk && !matches!(ch, '.' | '!' | '?') {
                continue;
            }
            let after = i + ch.len_utf8();
            let cand =
                if let Some(ws) = prefix[after..].chars().next().filter(|c| c.is_whitespace()) {
                    if ws == '\r' {
                        if prefix[after + 1..].starts_with('\n') {
                            Some(after + 2)
                        } else if after + 1 == prefix.len() && next_char == Some('\n') {
                            // Never split a `\r\n` sequence across chunks; cut before `\r`.
                            Some(after)
                        } else {
                            Some(after + 1)
                        }
                    } else {
                        Some(after + ws.len_utf8())
                    }
                } else if is_cjk
                    || (after == prefix.len() && next_char.is_some_and(char::is_whitespace))
                {
                    Some(after)
                } else {
                    None
                };
            if let Some(end) = cand {
                if end >= min_keep {
                    return Some(end);
                }
                break;
            }
            if after + 4 < min_keep {
                break;
            }
        }
        None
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

/// Ordering strategy used by [`BatchPlanner`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum BatchOrder {
    /// Pack items sequentially in input order.
    #[default]
    Input,
    /// Sort items by descending token count and place each into the first fitting batch.
    FirstFitDecreasing,
}

/// Deterministic bin-packer for grouping tokenized requests under token, item, and cost caps.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct BatchPlanner {
    /// Maximum total tokens allowed per batch (including `overhead_tokens`).
    pub max_tokens: u64,
    /// Maximum number of items allowed per batch.
    pub max_items: usize,
    /// Fixed per-batch token overhead added once to every non-empty batch.
    #[serde(default)]
    pub overhead_tokens: u64,
}

/// One packed batch returned by [`BatchPlanner::plan`] or [`BatchPlanner::plan_with_costs`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Batch {
    /// Original indices, including when the planner reorders requests.
    pub items: Vec<usize>,
    /// Total tokens in this batch (items plus `overhead_tokens`).
    pub tokens: u64,
    /// Optional total batch cost in trillionths of a dollar when planned with cost caps.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cost_trillionths_usd: Option<String>,
}

impl BatchPlanner {
    /// Pack items subject to token and item-count caps.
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
        let is_ffd = matches!(order, BatchOrder::FirstFitDecreasing);
        if is_ffd {
            indices.sort_by_key(|&i| std::cmp::Reverse(tokens[i]));
        }
        let mut batches: Vec<(Batch, u128)> = Vec::new();
        // O(N log N) max-segment-tree over open FFD bins (omitted when `max_items == 1`, and
        // omitting 2D cost arrays when `max_cost.is_none()`): leaf `i` stores `Some(rem_tokens)`
        // when bin `i` is open or `None` when full/unopened.
        let mut ffd_tree = (is_ffd && self.max_items > 1)
            .then(|| FfdSegTree::new(tokens.len(), max_cost.is_some()));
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
            let fits_in = |entry: &(Batch, u128)| {
                let (b, b_cost) = entry;
                b.items.len() < self.max_items
                    && n <= self.max_tokens - b.tokens
                    && max_cost.is_none_or(|cap| c <= cap - *b_cost)
            };
            let target_idx = match order {
                BatchOrder::Input => batches
                    .len()
                    .checked_sub(1)
                    .filter(|&bi| fits_in(&batches[bi])),
                BatchOrder::FirstFitDecreasing => ffd_tree
                    .as_mut()
                    .and_then(|t| t.find_first(n, max_cost.map(|_| c))),
            };
            if let Some(bi) = target_idx {
                let (batch, b_cost) = &mut batches[bi];
                batch.items.push(index);
                batch.tokens += n;
                *b_cost += c;
                if let Some(tree) = ffd_tree.as_mut() {
                    if batch.items.len() >= self.max_items {
                        tree.update(bi, None, 0);
                    } else {
                        tree.update(
                            bi,
                            Some(self.max_tokens - batch.tokens),
                            max_cost.map_or(0, |cap| cap - *b_cost),
                        );
                    }
                }
            } else {
                let bi = batches.len();
                let init_tokens = self.overhead_tokens + n;
                batches.push((
                    Batch {
                        items: vec![index],
                        tokens: init_tokens,
                        cost_trillionths_usd: None,
                    },
                    c,
                ));
                if let Some(tree) = ffd_tree.as_mut()
                    && self.max_items > 1
                {
                    tree.update(
                        bi,
                        Some(self.max_tokens - init_tokens),
                        max_cost.map_or(0, |cap| cap - c),
                    );
                }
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

/// Deterministic split-merge treap augmented with subtree `max(cost)` keyed by `(rem_tok, bin_idx)`.
/// Lazily activated per segment-tree internal node only if 2D FFD search encounters pathological
/// anti-correlated `(rem_tok, rem_cost)` bins, guaranteeing `O(N log² N)` worst-case runtime.
struct CostTreapNode {
    key: (u64, usize),
    cost: u128,
    max_cost: u128,
    prio: u64,
    left: Option<Box<CostTreapNode>>,
    right: Option<Box<CostTreapNode>>,
}

impl CostTreapNode {
    #[inline]
    fn prio_for(tok: u64, idx: usize) -> u64 {
        let mut x = tok ^ (idx as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        x ^= x >> 30;
        x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x ^= x >> 27;
        x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
        x ^ (x >> 31)
    }

    #[inline]
    fn refresh(&mut self) {
        let mut m = self.cost;
        if let Some(l) = &self.left {
            m = m.max(l.max_cost);
        }
        if let Some(r) = &self.right {
            m = m.max(r.max_cost);
        }
        self.max_cost = m;
    }
}

fn treap_split(
    node: Option<Box<CostTreapNode>>,
    pivot: (u64, usize),
) -> (Option<Box<CostTreapNode>>, Option<Box<CostTreapNode>>) {
    let Some(mut n) = node else {
        return (None, None);
    };
    if n.key < pivot {
        let (rl, rr) = treap_split(n.right.take(), pivot);
        n.right = rl;
        n.refresh();
        (Some(n), rr)
    } else {
        let (ll, lr) = treap_split(n.left.take(), pivot);
        n.left = lr;
        n.refresh();
        (ll, Some(n))
    }
}

fn treap_merge(
    left: Option<Box<CostTreapNode>>,
    right: Option<Box<CostTreapNode>>,
) -> Option<Box<CostTreapNode>> {
    match (left, right) {
        (None, r) => r,
        (l, None) => l,
        (Some(mut l), Some(mut r)) => {
            if l.prio > r.prio {
                l.right = treap_merge(l.right.take(), Some(r));
                l.refresh();
                Some(l)
            } else {
                r.left = treap_merge(Some(l), r.left.take());
                r.refresh();
                Some(r)
            }
        }
    }
}

fn treap_insert(root: &mut Option<Box<CostTreapNode>>, key: (u64, usize), cost: u128) {
    let (l, r) = treap_split(root.take(), key);
    let fresh = Box::new(CostTreapNode {
        key,
        cost,
        max_cost: cost,
        prio: CostTreapNode::prio_for(key.0, key.1),
        left: None,
        right: None,
    });
    *root = treap_merge(treap_merge(l, Some(fresh)), r);
}

fn treap_remove(root: &mut Option<Box<CostTreapNode>>, key: (u64, usize)) {
    let (l, mid_r) = treap_split(root.take(), key);
    let next_key = (key.0, key.1.saturating_add(1));
    let (_removed, r) = treap_split(mid_r, next_key);
    *root = treap_merge(l, r);
}

fn treap_max_cost_ge(mut cur: Option<&CostTreapNode>, need_tokens: u64) -> u128 {
    let mut best = 0u128;
    while let Some(n) = cur {
        if n.key.0 >= need_tokens {
            best = best.max(n.cost);
            if let Some(r) = &n.right {
                best = best.max(r.max_cost);
            }
            cur = n.left.as_deref();
        } else {
            cur = n.right.as_deref();
        }
    }
    best
}

/// Iterative max-segment tree for O(N log N) First-Fit-Decreasing bin packing (with lazy
/// O(N log² N) 2D treap escalation when anti-correlated `(rem_tok, rem_cost)` bins defeat 1D bounds).
struct FfdSegTree {
    size: usize,
    tok: Vec<Option<u64>>,
    cost: Vec<u128>,
    /// Lazily populated augmented treaps on internal nodes (`1..size`) if 2D recursion
    /// ever exceeds its fast-path visit budget.
    treaps: Option<Vec<Option<Box<CostTreapNode>>>>,
    visit_budget_exceeded: usize,
}

impl FfdSegTree {
    fn new(max_bins: usize, track_cost: bool) -> Self {
        let size = max_bins.max(1).next_power_of_two();
        Self {
            size,
            tok: vec![None; size * 2],
            cost: if track_cost {
                vec![0; size * 2]
            } else {
                Vec::new()
            },
            treaps: None,
            visit_budget_exceeded: 0,
        }
    }

    fn ensure_treaps(&mut self) {
        if self.treaps.is_some() {
            return;
        }
        let mut treaps: Vec<Option<Box<CostTreapNode>>> = (0..self.size).map(|_| None).collect();
        for idx in 0..self.size {
            if let Some(t) = self.tok[self.size + idx] {
                let c = self.cost[self.size + idx];
                let mut p = (self.size + idx) >> 1;
                while p >= 1 {
                    treap_insert(&mut treaps[p], (t, idx), c);
                    p >>= 1;
                }
            }
        }
        self.treaps = Some(treaps);
    }

    fn update(&mut self, idx: usize, rem_tokens: Option<u64>, rem_cost: u128) {
        let leaf = self.size + idx;
        let old_tok = self.tok[leaf];
        self.tok[leaf] = rem_tokens;
        let track_cost = !self.cost.is_empty();
        if track_cost {
            self.cost[leaf] = if rem_tokens.is_some() { rem_cost } else { 0 };
        }
        let mut p = leaf >> 1;
        while p >= 1 {
            let l = p << 1;
            let r = l | 1;
            self.tok[p] = self.tok[l].max(self.tok[r]);
            if track_cost {
                self.cost[p] = self.cost[l].max(self.cost[r]);
            }
            if let Some(treaps) = self.treaps.as_mut() {
                if let Some(ot) = old_tok {
                    treap_remove(&mut treaps[p], (ot, idx));
                }
                if let Some(nt) = rem_tokens {
                    treap_insert(&mut treaps[p], (nt, idx), rem_cost);
                }
            }
            p >>= 1;
        }
    }

    fn find_first(&mut self, need_tokens: u64, need_cost: Option<u128>) -> Option<usize> {
        if self.tok[1] < Some(need_tokens) {
            return None;
        }
        if let Some(c) = need_cost {
            if self.cost[1] < c {
                return None;
            }
            if self.treaps.is_some() {
                return self.find_first_2d_treap(need_tokens, c);
            }
            let max_fast_visits = (self.size.trailing_zeros() as usize + 1) * 16;
            let mut visits = 0usize;
            if let Some(found) =
                self.find_first_2d_fast(1, need_tokens, c, &mut visits, max_fast_visits)
            {
                return found;
            }
            // Fast 1D-pruned DFS hit an adversarial unpruned subtree: switch to O(log² N) treaps.
            self.visit_budget_exceeded += 1;
            self.ensure_treaps();
            return self.find_first_2d_treap(need_tokens, c);
        }
        let mut p = 1usize;
        while p < self.size {
            let l = p << 1;
            p = if self.tok[l] >= Some(need_tokens) {
                l
            } else {
                l | 1
            };
        }
        Some(p - self.size)
    }

    /// Returns `Some(result)` when completed within `max_visits`, or `None` if budget exceeded.
    fn find_first_2d_fast(
        &self,
        node: usize,
        need_tokens: u64,
        need_cost: u128,
        visits: &mut usize,
        max_visits: usize,
    ) -> Option<Option<usize>> {
        if self.tok[node] < Some(need_tokens) || self.cost[node] < need_cost {
            return Some(None);
        }
        if node >= self.size {
            return Some(Some(node - self.size));
        }
        *visits += 1;
        if *visits > max_visits {
            return None;
        }
        let l = node << 1;
        match self.find_first_2d_fast(l, need_tokens, need_cost, visits, max_visits)? {
            Some(found) => Some(Some(found)),
            None => self.find_first_2d_fast(l | 1, need_tokens, need_cost, visits, max_visits),
        }
    }

    fn find_first_2d_treap(&self, need_tokens: u64, need_cost: u128) -> Option<usize> {
        let treaps = self.treaps.as_ref()?;
        let node_has_fit = |node: usize| -> bool {
            if self.tok[node] < Some(need_tokens) || self.cost[node] < need_cost {
                return false;
            }
            if node >= self.size {
                return true;
            }
            treap_max_cost_ge(treaps[node].as_deref(), need_tokens) >= need_cost
        };
        if !node_has_fit(1) {
            return None;
        }
        let mut p = 1usize;
        while p < self.size {
            let l = p << 1;
            p = if node_has_fit(l) { l } else { l | 1 };
        }
        Some(p - self.size)
    }
}

/// Options for multi-model comparison and offline cost-routing ([`compare_text`], [`compare_request`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CompareOptions<'a> {
    /// Expected output tokens for both context-window fit and total cost estimation.
    pub output_tokens: u64,
    /// Optional cached prompt tokens billed at cache-read rates rather than base input rates.
    pub cache_read_tokens: u64,
    /// Apply batch-API pricing when available.
    pub batch_pricing: bool,
    /// Optional custom price sheet; defaults to [`crate::PriceSheet::bundled`].
    pub price_sheet: Option<&'a crate::PriceSheet>,
    /// Exclude models whose known context window cannot fit `input_tokens + output_tokens`.
    pub only_fitting: bool,
    /// Rank results by ascending estimated cost (fitting models first, unpriced models last).
    pub sort_by_cost: bool,
}

/// Comparison row for one candidate model produced by [`compare_text`] or [`compare_request`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelComparison {
    /// Canonical model ID.
    pub model: String,
    /// Provider name.
    pub provider: String,
    /// Input tokens counted for this model.
    pub tokens: u64,
    /// Expected output tokens used for context and cost checks.
    pub output_tokens: u64,
    /// Counting fidelity [`crate::Quality`].
    pub quality: crate::Quality,
    /// Counting backend or template method label.
    pub method: String,
    /// Whether `tokens + output_tokens` fits the known context window (`None` if unknown).
    pub fits_context: Option<bool>,
    /// Remaining context capacity after input + output, if known.
    pub remaining_context: Option<u64>,
    /// Model's catalog context window, if known.
    pub context_window: Option<u64>,
    /// Estimated total USD cost formatted to 12 decimal places, if priced.
    pub estimated_cost_usd: Option<String>,
    /// Estimated total cost in exact integer trillionths of a dollar, if priced.
    pub cost_trillionths_usd: Option<String>,
}

fn build_comparison(
    counter: &Counter,
    limits: ModelLimits,
    tokens: u64,
    audio_tokens: u64,
    quality: crate::Quality,
    method: String,
    options: CompareOptions<'_>,
) -> Result<(ModelComparison, Option<u128>), Error> {
    let ctx = limits.check(tokens, options.output_tokens)?;
    let non_audio = tokens.saturating_sub(audio_tokens);
    let audio_tokens = counter.billable_audio_input(audio_tokens)?;
    let billed_cache = non_audio.min(options.cache_read_tokens);
    let billed_input = non_audio.saturating_sub(billed_cache);
    // Try exact modality + cache_read split first; gracefully fall back ONLY on `Unsupported`
    // when a candidate model lacks dedicated `input_audio` or `cache_read` rates, while
    // propagating `Error::Invalid` (e.g. malformed caller PriceSheet or cost overflow).
    enum CostOutcome {
        Ok(crate::CostEstimate),
        MissingModel,
        MissingField,
    }
    let try_cost = |usage: &crate::Usage| -> Result<CostOutcome, Error> {
        match counter.estimate_cost(usage, options.price_sheet) {
            Ok(est) => Ok(CostOutcome::Ok(est)),
            Err(Error::Unsupported(msg)) if msg.starts_with("no pricing for ") => {
                Ok(CostOutcome::MissingModel)
            }
            Err(Error::Unsupported(_)) => Ok(CostOutcome::MissingField),
            Err(e) => Err(e),
        }
    };
    let mut missing_model = false;
    let mut est = match try_cost(&crate::Usage {
        input: billed_input,
        input_audio: audio_tokens,
        output: options.output_tokens,
        cache_read: billed_cache,
        batch: options.batch_pricing,
        ..Default::default()
    })? {
        CostOutcome::Ok(e) => Some(e),
        CostOutcome::MissingModel => {
            missing_model = true;
            None
        }
        CostOutcome::MissingField => None,
    };
    if !missing_model
        && est.is_none()
        && audio_tokens > 0
        && let CostOutcome::Ok(e) = try_cost(&crate::Usage {
            input: billed_input.saturating_add(audio_tokens),
            output: options.output_tokens,
            cache_read: billed_cache,
            batch: options.batch_pricing,
            ..Default::default()
        })?
    {
        est = Some(e);
    }
    if !missing_model
        && est.is_none()
        && billed_cache > 0
        && let CostOutcome::Ok(e) = try_cost(&crate::Usage {
            input: non_audio,
            input_audio: audio_tokens,
            output: options.output_tokens,
            batch: options.batch_pricing,
            ..Default::default()
        })?
    {
        est = Some(e);
    }
    if !missing_model
        && est.is_none()
        && (audio_tokens > 0 || billed_cache > 0)
        && let CostOutcome::Ok(e) = try_cost(&crate::Usage {
            input: tokens,
            output: options.output_tokens,
            batch: options.batch_pricing,
            ..Default::default()
        })?
    {
        est = Some(e);
    }
    let numeric_cost = est
        .as_ref()
        .and_then(|c| c.total_trillionths_usd.parse::<u128>().ok());
    let (estimated_cost_usd, cost_trillionths_usd) = match est {
        Some(c) => (Some(c.total_usd), Some(c.total_trillionths_usd)),
        None => (None, None),
    };
    Ok((
        ModelComparison {
            model: counter.model().id.clone(),
            provider: counter.model().provider.clone(),
            tokens,
            output_tokens: options.output_tokens,
            quality,
            method,
            fits_context: ctx.fits,
            remaining_context: ctx.remaining_context,
            context_window: limits.context_window,
            estimated_cost_usd,
            cost_trillionths_usd,
        },
        numeric_cost,
    ))
}

fn finalize_comparisons(
    mut rows: Vec<(ModelComparison, Option<u128>)>,
    options: CompareOptions<'_>,
) -> Vec<ModelComparison> {
    if options.only_fitting {
        rows.retain(|(r, _)| r.fits_context != Some(false));
    }
    if options.sort_by_cost {
        rows.sort_by_key(|(r, cost)| {
            let fit_rank = match r.fits_context {
                Some(true) => 0u8,
                None => 1u8,
                Some(false) => 2u8,
            };
            (fit_rank, cost.is_none(), cost.unwrap_or(u128::MAX))
        });
    }
    rows.into_iter().map(|(r, _)| r).collect()
}

fn compare_with(
    counters: &[Counter],
    options: CompareOptions<'_>,
    allow_small_parallel: bool,
    eval: impl Fn(&Counter) -> Result<(ModelComparison, Option<u128>), Error> + Send + Sync,
) -> Result<Vec<ModelComparison>, Error> {
    if counters.is_empty() {
        return Ok(Vec::new());
    }
    #[cfg(feature = "parallel")]
    let rows: Vec<_> = if counters.len() >= 4 || (allow_small_parallel && counters.len() >= 2) {
        use rayon::prelude::*;
        counters
            .par_iter()
            .map(eval)
            .collect::<Result<Vec<_>, _>>()?
    } else {
        counters.iter().map(eval).collect::<Result<Vec<_>, _>>()?
    };
    #[cfg(not(feature = "parallel"))]
    let rows: Vec<_> = {
        let _ = allow_small_parallel;
        counters.iter().map(eval).collect::<Result<Vec<_>, _>>()?
    };
    Ok(finalize_comparisons(rows, options))
}

/// Compare raw text across multiple candidate models for token count, context fit, and cost.
/// Deduplicates tokenization across models sharing an identical tokenizer engine and runs
/// across rayon workers when compiled with `--features parallel`.
pub fn compare_text(
    counters: &[Counter],
    text: &str,
    options: CompareOptions<'_>,
) -> Result<Vec<ModelComparison>, Error> {
    if counters.is_empty() {
        return Ok(Vec::new());
    }
    if counters.len() == 1 {
        let c = &counters[0];
        let count = c.text(text)?;
        let row = build_comparison(
            c,
            c.model().limits.unwrap_or_default(),
            count.tokens,
            0,
            count.quality,
            count.method,
            options,
        )?;
        return Ok(finalize_comparisons(vec![row], options));
    }
    // Deduplicate identical engines (e.g., 15 OpenAI o200k models or pooled shared-artifact
    // models) so `text` is tokenized once per unique engine rather than once per model.
    let mut key_to_slot: rustc_hash::FxHashMap<(u8, usize), usize> =
        rustc_hash::FxHashMap::default();
    let mut unique_rep: Vec<usize> = Vec::with_capacity(counters.len());
    let mut counter_slot: Vec<usize> = Vec::with_capacity(counters.len());
    for (idx, c) in counters.iter().enumerate() {
        let key = c.engine_dedup_key();
        let slot = *key_to_slot.entry(key).or_insert_with(|| {
            let s = unique_rep.len();
            unique_rep.push(idx);
            s
        });
        counter_slot.push(slot);
    }
    #[cfg(feature = "parallel")]
    let unique_tokens: Vec<u64> =
        if unique_rep.len() >= 4 || (unique_rep.len() >= 2 && text.len() >= 16_384) {
            use rayon::prelude::*;
            unique_rep
                .par_iter()
                .map(|&idx| counters[idx].text_tokens(text))
                .collect::<Result<Vec<_>, _>>()?
        } else {
            unique_rep
                .iter()
                .map(|&idx| counters[idx].text_tokens(text))
                .collect::<Result<Vec<_>, _>>()?
        };
    #[cfg(not(feature = "parallel"))]
    let unique_tokens: Vec<u64> = unique_rep
        .iter()
        .map(|&idx| counters[idx].text_tokens(text))
        .collect::<Result<Vec<_>, _>>()?;
    let mut rows = Vec::with_capacity(counters.len());
    for (c, &slot) in counters.iter().zip(&counter_slot) {
        rows.push(build_comparison(
            c,
            c.model().limits.unwrap_or_default(),
            unique_tokens[slot],
            0,
            c.text_quality(),
            c.text_method().to_owned(),
            options,
        )?);
    }
    Ok(finalize_comparisons(rows, options))
}

/// Compare a structured multi-turn [`crate::Request`] (system, messages, tools, schemas, media)
/// across multiple candidate models for token count, context fit, and cost routing.
pub fn compare_request(
    counters: &[Counter],
    request: &crate::Request,
    options: CompareOptions<'_>,
) -> Result<Vec<ModelComparison>, Error> {
    let est_bytes = crate::request::estimate_request_bytes(request);
    compare_with(counters, options, est_bytes >= 16_384, |c| {
        let count = c.count_request_inner(request, false)?;
        build_comparison(
            c,
            c.request_limits(),
            count.total,
            count.breakdown.audio,
            count.quality,
            count.method,
            options,
        )
    })
}
