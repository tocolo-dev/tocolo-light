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
    /// Prefer terminal punctuation with any closing quotes or brackets. Require whitespace
    /// after ASCII punctuation. Allow 。！？ without a space. Fall back to line breaks.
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

    /// Limits for processed totals from [`Counter::count_request`].
    /// Some checkpoints include reserved positions in that total. For a raw
    /// text count use [`Counter::check_context`] with the catalog limits.
    pub fn request_limits(&self) -> ModelLimits {
        let mut limits = self.model().limits.unwrap_or_default();
        // Processor totals already include the reserved template positions.
        limits.max_input_tokens = match self.model().vision {
            Some(crate::Vision::OpenEmbed) => limits.context_window,
            Some(crate::Vision::QwenVlEmbedding) => Some(8_192),
            None | Some(crate::Vision::Gemma4) if self.model().task == "embedding" => {
                // Raw limits may already reserve BOS, EOS or CLS/SEP. Only
                // restore the verified markers, never a service's policy gap.
                let markers = self.model().embedding_special_tokens();
                limits.max_input_tokens.map(|n| n.saturating_add(markers))
            }
            _ => limits.max_input_tokens,
        };
        limits
    }

    /// Fast budget check. Byte-bounded backends accept `text.len() <= budget` in O(1).
    /// Ordinary BPEs that cover every input byte can also reject a document in O(1)
    /// when even `budget` copies of their longest token cannot cover it. Otherwise,
    /// hint-capable backends stop once independent prefix pieces prove overflow.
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
        if self.exceeds_byte_capacity(text.len() as u64, budget) {
            return Ok(false);
        }
        match self.budget_prefix_hint(text, budget) {
            Some(crate::PrefixHint::Fits(_)) => Ok(true),
            Some(crate::PrefixHint::Exceeded { .. } | crate::PrefixHint::ExceededSeam { .. }) => {
                Ok(false)
            }
            Some(crate::PrefixHint::Aborted { .. }) | None => Ok(self.text_tokens(text)? <= budget),
        }
    }

    /// Return a UTF-8 prefix whose independently counted cost fits the budget.
    /// Preserves the full input if it fits. Adding a character can reduce the
    /// token count, so the prefix found by probing may be shorter than another
    /// fitting prefix.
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

        let has_claude_frame_tail = matches!(
            self.engine.as_ref(),
            crate::Engine::ClaudeModern(_) | crate::Engine::ClaudeLegacy
        );
        // On Kimi models > 400k scalars / 25k-run boundaries, bare BPE seams reset window state;
        // disable seam anchoring unless the entire input fits in a single Kimi chunk.
        let allow_seam_anchor = !matches!(self.engine.as_ref(), crate::Engine::Kimi(_))
            || crate::backends::ranked::kimi_single_chunk(text);
        let count_prefix = |pos: usize, anchor: Option<(usize, u64)>| -> Result<u64, Error> {
            if let Some((a, a_tok)) = anchor
                && pos > a
                && (!has_claude_frame_tail
                    || text[a..pos]
                        .bytes()
                        .any(|b| !matches!(b, b' ' | b'\t' | b'\n' | b'\r' | 0x0b | 0x0c)))
            {
                let tail_tok = self.count_stream_segment(&text[a..pos], false, true)?;
                let total = a_tok.saturating_add(tail_tok);
                debug_assert_eq!(self.text_tokens(&text[..pos]).ok(), Some(total));
                return Ok(total);
            }
            self.text_tokens(&text[..pos])
        };

        // On hint-capable engines, scan independent prefix pieces/seams once until the budget is
        // crossed, avoiding O(N) tail scans (and O(N² / B) chunking blowups).
        let hint_res = self.budget_prefix_hint(text, budget);
        let mut anchor: Option<(usize, u64)> = None;
        let mut low_is_unverified_claude_seam = false;
        if let Some(hint_val) = hint_res {
            if let crate::PrefixHint::ExceededSeam {
                cut,
                seam_tokens,
                over_cut,
            } = hint_val
            {
                let h = text.floor_char_boundary(cut.min(len));
                if h > 0 && h == cut {
                    anchor = Some((h, seam_tokens));
                    (low, low_tokens) = (h, seam_tokens);
                    low_is_unverified_claude_seam = has_claude_frame_tail;
                    if let Some(oc) = over_cut.filter(|&o| o > h && o <= len) {
                        let ot = count_prefix(oc, anchor)?;
                        if ot > budget {
                            if let Some(we) = word_end_after(oc, len) {
                                let wt = count_prefix(we, anchor)?;
                                if wt <= budget {
                                    (low, low_tokens) = (we, wt);
                                    low_is_unverified_claude_seam = false;
                                } else {
                                    high_bound = Some((oc, ot));
                                }
                            } else {
                                high_bound = Some((oc, ot));
                            }
                        } else if oc == len {
                            return Ok((text, ot));
                        } else {
                            (low, low_tokens) = (oc, ot);
                            low_is_unverified_claude_seam = false;
                        }
                    }
                }
            } else {
                let mut proven_over_budget = false;
                let (hint, known_tokens) = match hint_val {
                    crate::PrefixHint::Fits(whole_tokens) => return Ok((text, whole_tokens)),
                    crate::PrefixHint::Exceeded { cut, tokens_at_cut } => {
                        proven_over_budget = true;
                        (cut, tokens_at_cut)
                    }
                    crate::PrefixHint::Aborted { cut, tokens_at_cut } => (cut, tokens_at_cut),
                    crate::PrefixHint::ExceededSeam { .. } => unreachable!(),
                };
                let h = text.floor_char_boundary(hint.min(len));
                if h > 0 {
                    // Build a flush-seam anchor inside `&text[..h]` once so `next_char`,
                    // `word_end_after`, and subsequent binary-search probes only tokenize the
                    // short tail after the seam instead of re-counting all `0..h` bytes.
                    if allow_seam_anchor
                        && h >= 512
                        && known_tokens.is_none()
                        && let Some(seam) = self.find_stream_flush_cut(text, 1, h - 1)
                        && let Ok(t) = self.count_stream_segment(&text[..seam], true, false)
                    {
                        anchor = Some((seam, t));
                    }
                    let ht = if let Some(t) = known_tokens.filter(|_| h == hint) {
                        debug_assert_eq!(self.text_tokens(&text[..h]).ok(), Some(t));
                        t
                    } else {
                        count_prefix(h, anchor)?
                    };
                    if ht <= budget {
                        if h == len {
                            return Ok((text, ht));
                        }
                        let next_char = text.ceil_char_boundary(h + 1);
                        let nt = count_prefix(next_char, anchor)?;
                        if nt > budget {
                            // Before accepting `h`, check whether completing the word after `h` drops
                            // back within budget (non-monotonic subword merge).
                            if let Some(we) = word_end_after(next_char, len) {
                                let wt = count_prefix(we, anchor)?;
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
            }
        } else {
            // General fallback (non-streamable custom models, HF fallback, or non-NFC pieces):
            // verify the whole-input invariant first so `fits(s, b) => truncate(s, b) == s`,
            // skipping the O(N) tail scan whenever byte capacity already proves `tokens > budget`.
            if !self.exceeds_byte_capacity(len as u64, budget) {
                let whole = self.text_tokens(text)?;
                if whole <= budget {
                    return Ok((text, whole));
                }
            }
            high_bound = None;
        }

        // Anchor subsequent prefix probes at the rightmost proven zero-crossing seam inside
        // `&text[..low]` when not already anchored above.
        if allow_seam_anchor
            && anchor.is_none()
            && low >= 512
            && let Some(seam) = self.find_stream_flush_cut(text, 1, low - 1)
            && let Ok(t) = self.count_stream_segment(&text[..seam], true, false)
        {
            anchor = Some((seam, t));
        }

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
                            low_is_unverified_claude_seam = false;
                            probe =
                                text.ceil_char_boundary(we.saturating_add(32).clamp(low + 1, len));
                            continue;
                        }
                    }
                    break (probe, tokens);
                }
                (low, low_tokens) = (probe, tokens);
                low_is_unverified_claude_seam = false;
                if low == len {
                    return Ok((text, tokens));
                }
                if allow_seam_anchor
                    && low >= anchor.map_or(512, |(a, _)| a.saturating_add(512))
                    && let Some(seam) =
                        self.find_stream_flush_cut(text, anchor.map_or(1, |(a, _)| a + 1), low - 1)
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
                low_is_unverified_claude_seam = false;
            } else {
                let mut extended = false;
                if let Some(we) = word_end_after(mid, high) {
                    let wt = count_prefix(we, anchor)?;
                    if wt <= budget {
                        (low, low_tokens) = (we, wt);
                        low_is_unverified_claude_seam = false;
                        extended = true;
                    }
                }
                if !extended {
                    (high, high_tokens) = (mid, tokens);
                }
            }
            bisect_next = !bisect_next && (high - low) * 2 > width;
        }
        if low_is_unverified_claude_seam {
            low_tokens = self.text_tokens(&text[..low])?;
        }
        Ok((&text[..low], low_tokens))
    }

    /// Non-overlapping slices in source order. Concatenation recovers every
    /// original byte. If no probed nonempty prefix fits, the caller must increase the budget.
    pub fn chunks<'a>(&self, mut text: &'a str, budget: u64) -> Result<Vec<&'a str>, Error> {
        if text.is_empty() {
            return Ok(Vec::new());
        }
        if budget > 0 {
            if self.bytes_upper_bound_tokens() && (text.len() as u64) <= budget {
                return Ok(vec![text]);
            }
            if text.len() >= 1024 {
                let opts = ChunkOptions {
                    max_tokens: budget,
                    overlap_tokens: 0,
                    boundary: ChunkBoundary::Token,
                };
                return Ok(self
                    .chunk_with(text, opts)?
                    .into_iter()
                    .map(|c| c.text)
                    .collect());
            }
        }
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
        // newline seams let interior span sums replace full-chunk re-tokenizations.
        let bytes = text.as_bytes();
        let has_early_nl = memchr::memchr(b'\n', &bytes[..bytes.len().min(4096)]).is_some();
        let has_span_seams = (self.is_span_newline_isolated_for(text) && has_early_nl)
            || (self.stream_seams_ready(text) && !self.stream_is_last_sensitive());
        let span_fast_worthwhile = text.len() >= 1024
            && self.supports_token_spans()
            && (has_span_seams || text.len() <= 65_536);
        if span_fast_worthwhile && let Ok(spans) = self.token_spans_chunked(text) {
            return self.chunk_with_spans(text, options, &spans);
        }
        // For non-span stream-seam engines (Claude 4.5-5.5, Unigram/bge-m3, WordPiece, Grok,
        // Inkling, Nova) on substantial inputs, build a parallel seam prefix-sum table once so
        // each chunk probes only its ~150-byte edge instead of re-counting full windows.
        if text.len() >= 4096
            && let Some(chunks) = self.chunk_with_seams(text, options)?
        {
            return Ok(chunks);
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

    /// Single-pass `chunk_with` using precomputed token byte spans plus an interior newline-seam
    /// oracle so each chunk counts only its short non-seam head/tail (~40 B) instead of
    /// re-tokenizing the entire window multiple times.
    fn chunk_with_spans<'a>(
        &self,
        text: &'a str,
        options: ChunkOptions,
        spans: &crate::TokenSpans,
    ) -> Result<Vec<Chunk<'a>>, Error> {
        let bytes = text.as_bytes();
        let nl_isolated = self.is_span_newline_isolated_for(text);
        let inline_seams_ok = self.stream_seams_ready(text) && !self.stream_is_last_sensitive();
        let byte_bounded = self.bytes_upper_bound_tokens();
        let nonempty_positive = self.nonempty_produces_at_least_one_token();
        let spans_len = spans.len();
        let is_clean_nl_seam = |pos: usize| -> bool {
            if !nl_isolated || pos == 0 || pos >= bytes.len() || bytes[pos - 1] != b'\n' {
                return false;
            }
            // Allow indented lines (`\n    code`) as long as a non-whitespace non-`/` ASCII
            // byte follows the leading spaces (blank lines `\n   \n` stay excluded so `\s*[\r\n]+`
            // never crosses the seam).
            let mut p = pos;
            let lim = (pos + 64).min(bytes.len());
            while p < lim && bytes[p] == b' ' {
                p += 1;
            }
            p < bytes.len()
                && bytes[p] < 0x80
                && !matches!(bytes[p], b' ' | b'\t' | b'\n' | b'\r' | 0x0b | 0x0c | b'/')
        };
        let span_idx_at_exact = |pos: usize, lo_idx: usize, base_byte: usize| -> Option<usize> {
            if pos == 0 {
                return Some(0);
            }
            if pos == text.len() {
                return Some(spans_len);
            }
            if lo_idx > spans_len {
                return None;
            }
            // Narrow binary search to L1-resident neighborhood when each byte yields <= 1 token.
            let hi_idx = if byte_bounded {
                lo_idx
                    .saturating_add(pos.saturating_sub(base_byte))
                    .saturating_add(16)
                    .min(spans_len)
            } else {
                spans_len
            };
            spans.exact_boundary_at(lo_idx, hi_idx, pos)
        };
        let span_idx_at_clean = |pos: usize, lo_idx: usize, base_byte: usize| -> Option<usize> {
            if pos == 0 {
                return Some(0);
            }
            if pos == text.len() {
                return Some(spans_len);
            }
            if !is_clean_nl_seam(pos) {
                return None;
            }
            span_idx_at_exact(pos, lo_idx, base_byte)
        };
        let word_end_after = |pos: usize, limit: usize| -> Option<usize> {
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

        let mut chunks = Vec::new();
        let mut start = 0usize;
        let mut span_cursor = 0usize;

        while start < text.len() {
            span_cursor = spans.advance_start_cursor(span_cursor, start);
            // Anchor this chunk at the first clean whole-doc seam `>= start` (0 bytes counted when
            // `start == 0` or already at a clean seam; ~10-40 bytes when `start` is mid-line).
            let left_anchor: Option<(usize, usize, u64)> = if start == 0 {
                Some((0, 0, 0))
            } else if (is_clean_nl_seam(start)
                || (inline_seams_ok
                    && self.find_stream_flush_cut_checked(text, start, start) == Some(start)))
                && span_cursor > 0
                && span_cursor < spans_len
                && spans.get(span_cursor - 1).is_some_and(|r| r.end == start)
                && spans.get(span_cursor).is_some_and(|r| r.start == start)
            {
                Some((start, span_cursor, 0))
            } else if inline_seams_ok {
                let mut found = None;
                let mut prev_hi = start;
                for step in [32usize, 128, 512, 1024] {
                    let hi = start
                        .saturating_add(step)
                        .min(bytes.len().saturating_sub(1));
                    if hi > prev_hi {
                        if let Some(pos) = self.find_stream_flush_cut_checked(text, prev_hi + 1, hi)
                            && let Some(s_tok) = span_idx_at_exact(pos, span_cursor, start)
                        {
                            let head_tok = self.text_tokens(&text[start..pos])?;
                            found = Some((pos, s_tok, head_tok));
                            break;
                        }
                        prev_hi = hi;
                    }
                    if hi == bytes.len().saturating_sub(1) {
                        break;
                    }
                }
                found
            } else if nl_isolated {
                let mut found = None;
                let scan_lim = start.saturating_add(1024).min(bytes.len());
                let mut scan = start;
                while scan + 1 < scan_lim {
                    let Some(rel) = memchr::memchr(b'\n', &bytes[scan..scan_lim - 1]) else {
                        break;
                    };
                    let pos = scan + rel + 1;
                    if let Some(s_tok) = span_idx_at_clean(pos, span_cursor, start) {
                        let head_tok = self.text_tokens(&text[start..pos])?;
                        found = Some((pos, s_tok, head_tok));
                        break;
                    }
                    scan = pos;
                }
                found
            } else {
                None
            };

            // Exact `self.text_tokens(&text[start..pos])` in O(1) interior spans + ~6B edge tail,
            // also reporting when `pos` sits directly on a proven zero-crossing seam.
            let count_from_start_seam = |pos: usize| -> Result<(u64, bool), Error> {
                if pos <= start {
                    return Ok((0, false));
                }
                if let Some((s_clean, s_tok, head_tok)) = left_anchor
                    && pos >= s_clean
                {
                    if pos == s_clean {
                        debug_assert_eq!(self.text_tokens(&text[start..pos]).ok(), Some(head_tok));
                        return Ok((head_tok, s_clean > start));
                    }
                    if pos == text.len() {
                        let total = head_tok + (spans_len - s_tok) as u64;
                        debug_assert_eq!(self.text_tokens(&text[start..pos]).ok(), Some(total));
                        return Ok((total, false));
                    }
                    if let Some(e_tok) = span_idx_at_clean(pos, s_tok, s_clean) {
                        let total = head_tok + (e_tok - s_tok) as u64;
                        debug_assert_eq!(self.text_tokens(&text[start..pos]).ok(), Some(total));
                        return Ok((total, true));
                    }
                    if inline_seams_ok {
                        let seam_hi = pos.min(bytes.len().saturating_sub(1));
                        let seam_lo = pos.saturating_sub(256).max(s_clean + 1);
                        if seam_lo <= seam_hi
                            && let Some(e_seam) =
                                self.find_stream_flush_cut_checked(text, seam_lo, seam_hi)
                            && let Some(e_tok) = span_idx_at_exact(e_seam, s_tok, s_clean)
                        {
                            let exact_seam = e_seam == pos;
                            let tail = if exact_seam {
                                0
                            } else {
                                self.text_tokens(&text[e_seam..pos])?
                            };
                            let total = head_tok + (e_tok - s_tok) as u64 + tail;
                            debug_assert_eq!(self.text_tokens(&text[start..pos]).ok(), Some(total));
                            return Ok((total, exact_seam));
                        }
                    }
                    // Scan backward for the rightmost clean newline seam in `(s_clean, pos)`.
                    let mut search_end = pos;
                    while search_end > s_clean + 1 {
                        let Some(rel) = memchr::memrchr(b'\n', &bytes[s_clean..search_end - 1])
                        else {
                            break;
                        };
                        let e_clean = s_clean + rel + 1;
                        if let Some(e_tok) = span_idx_at_clean(e_clean, s_tok, s_clean) {
                            let total = head_tok
                                + (e_tok - s_tok) as u64
                                + self.text_tokens(&text[e_clean..pos])?;
                            debug_assert_eq!(self.text_tokens(&text[start..pos]).ok(), Some(total));
                            return Ok((total, false));
                        }
                        search_end = s_clean + rel;
                    }
                    let total = head_tok + self.text_tokens(&text[s_clean..pos])?;
                    debug_assert_eq!(self.text_tokens(&text[start..pos]).ok(), Some(total));
                    return Ok((total, false));
                }
                Ok((self.text_tokens(&text[start..pos])?, false))
            };
            let count_from_start =
                |pos: usize| -> Result<u64, Error> { Ok(count_from_start_seam(pos)?.0) };

            // Find the exact maximal prefix end in `start..=upper_end` fitting `budget`, using
            // the span index as a direct O(1) jump and `count_from_start` for ~6 B edge checks.
            let find_fitting_end = |budget: u64, upper_end: usize| -> Result<(usize, u64), Error> {
                let Some((s_clean, s_tok, head_tok)) = left_anchor else {
                    let (mp, mt) = self.fitting_prefix_counted(&text[start..upper_end], budget)?;
                    return Ok((start + mp.len(), mt));
                };
                if head_tok > budget || s_clean > upper_end {
                    let (mp, mt) = self.fitting_prefix_counted(&text[start..upper_end], budget)?;
                    return Ok((start + mp.len(), mt));
                }
                let rem = usize::try_from(budget - head_tok).unwrap_or(usize::MAX);
                let upper_tok = if upper_end == text.len() {
                    spans_len
                } else {
                    let hi_bound = if byte_bounded {
                        s_tok
                            .saturating_add(upper_end.saturating_sub(s_clean))
                            .saturating_add(16)
                            .min(spans_len)
                    } else {
                        spans_len
                    };
                    spans.partition_point_end(s_tok, hi_bound, upper_end)
                };
                let cand_tok = s_tok.saturating_add(rem).min(upper_tok);
                let cand_end = if cand_tok == upper_tok {
                    upper_end
                } else if cand_tok > s_tok {
                    text.floor_char_boundary(spans.get(cand_tok - 1).map_or(s_clean, |r| r.end))
                        .min(upper_end)
                } else {
                    s_clean.min(upper_end)
                };

                let mut low = start;
                let mut low_tokens = 0u64;
                let mut high_bound: Option<(usize, u64)> = None;

                if cand_end == upper_end {
                    let tok = count_from_start(upper_end)?;
                    if tok <= budget {
                        return Ok((upper_end, tok));
                    }
                    high_bound = Some((upper_end, tok));
                } else if cand_end > start {
                    let (tok, exact_seam) = count_from_start_seam(cand_end)?;
                    if tok <= budget {
                        // At an exact zero-crossing seam with `tok == budget`, no token can merge
                        // across `cand_end` and any non-empty suffix adds >= 1 token.
                        if tok == budget && exact_seam && nonempty_positive {
                            #[cfg(debug_assertions)]
                            {
                                let next_char = text.ceil_char_boundary(cand_end + 1);
                                if next_char <= upper_end {
                                    debug_assert!(
                                        count_from_start(next_char).is_ok_and(|nt| nt > budget)
                                    );
                                    if let Some(we) = word_end_after(next_char, upper_end) {
                                        debug_assert!(
                                            count_from_start(we).is_ok_and(|wt| wt > budget)
                                        );
                                    }
                                }
                            }
                            return Ok((cand_end, tok));
                        }
                        let next_char = text.ceil_char_boundary(cand_end + 1);
                        if next_char > upper_end {
                            return Ok((cand_end, tok));
                        }
                        let nt = count_from_start(next_char)?;
                        if nt > budget {
                            if let Some(we) = word_end_after(next_char, upper_end) {
                                let wt = count_from_start(we)?;
                                if wt <= budget {
                                    (low, low_tokens) = (we, wt);
                                } else {
                                    return Ok((cand_end, tok));
                                }
                            } else {
                                return Ok((cand_end, tok));
                            }
                        } else if next_char == upper_end {
                            return Ok((upper_end, nt));
                        } else {
                            (low, low_tokens) = (next_char, nt);
                        }
                    } else {
                        high_bound = Some((cand_end, tok));
                    }
                }

                // Bracket and binary-search only the narrow neighborhood around `cand_end`.
                let (mut high, mut high_tokens) = if let Some(hb) = high_bound {
                    hb
                } else {
                    let mut step = 32usize;
                    let mut probe =
                        text.ceil_char_boundary(low.saturating_add(step).min(upper_end));
                    loop {
                        let tok = count_from_start(probe)?;
                        if tok > budget {
                            if let Some(we) = word_end_after(probe, upper_end) {
                                let wt = count_from_start(we)?;
                                if wt <= budget {
                                    (low, low_tokens) = (we, wt);
                                    probe = text
                                        .ceil_char_boundary(we.saturating_add(32).min(upper_end));
                                    continue;
                                }
                            }
                            break (probe, tok);
                        }
                        (low, low_tokens) = (probe, tok);
                        if low == upper_end {
                            return Ok((upper_end, tok));
                        }
                        step = step.saturating_mul(2);
                        probe = text.ceil_char_boundary(low.saturating_add(step).min(upper_end));
                    }
                };
                if low == start && s_clean < high && head_tok <= budget {
                    (low, low_tokens) = (s_clean, head_tok);
                }
                let mut bisect_next = false;
                loop {
                    let next_char = text.ceil_char_boundary(low + 1);
                    if next_char >= high {
                        break;
                    }
                    let width = high - low;
                    let target = if bisect_next || high_tokens <= low_tokens {
                        low + width / 2
                    } else {
                        let num = 2 * u128::from(budget - low_tokens) + 1;
                        let den = 2 * u128::from(high_tokens - low_tokens);
                        low + usize::try_from(width as u128 * num / den).unwrap_or(width)
                    };
                    let mut mid = text.floor_char_boundary(target.clamp(low + 1, high - 1));
                    if mid <= low {
                        mid = next_char;
                    }
                    let tok = count_from_start(mid)?;
                    if tok <= budget {
                        (low, low_tokens) = (mid, tok);
                    } else {
                        let mut extended = false;
                        if let Some(we) = word_end_after(mid, high) {
                            let wt = count_from_start(we)?;
                            if wt <= budget {
                                (low, low_tokens) = (we, wt);
                                extended = true;
                            }
                        }
                        if !extended {
                            (high, high_tokens) = (mid, tok);
                        }
                    }
                    bisect_next = !bisect_next && (high - low) * 2 > width;
                }
                if low == start {
                    // Fallback if no prefix >= start could fit inside `find_fitting_end`.
                    let (mp, mt) = self.fitting_prefix_counted(&text[start..upper_end], budget)?;
                    return Ok((start + mp.len(), mt));
                }
                Ok((low, low_tokens))
            };

            // Step 1: Obtain the verified maximal prefix `(max_prefix, max_tokens)`.
            let (max_end, max_tokens) = find_fitting_end(options.max_tokens, text.len())?;
            let max_prefix = &text[start..max_end];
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
            let snapped = if max_end == text.len() {
                max_prefix
            } else {
                snap_boundary(
                    max_prefix,
                    options.boundary,
                    text[max_end..].chars().next(),
                    min_snap_bytes(max_prefix.len(), max_tokens, min_snap_tokens),
                )
            };
            let (slice, tokens) = if snapped.len() == max_prefix.len() {
                (max_prefix, max_tokens)
            } else {
                let tok = count_from_start(start + snapped.len())?;
                if tok <= options.max_tokens
                    && (options.overlap_tokens == 0 || tok >= min_snap_tokens)
                {
                    (snapped, tok)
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
                    let (step_end, _) = find_fitting_end(target_step, end)?;
                    step_end
                        .saturating_sub(start)
                        .max(slice.ceil_char_boundary(1))
                };
                start += step.min(slice.len());
            }
        }
        Ok(chunks)
    }

    /// Single-pass `chunk_with` for stream-seam engines without token byte spans (Claude 4.5–5.5,
    /// Unigram/bge-m3, WordPiece, Grok, Inkling, Nova). Precomputes token prefix sums at proven
    /// zero-crossing seams (in parallel when enabled) so each chunk counts only its narrow edge.
    fn chunk_with_seams<'a>(
        &self,
        text: &'a str,
        options: ChunkOptions,
    ) -> Result<Option<Vec<Chunk<'a>>>, Error> {
        let len = text.len();
        if !self.stream_seams_ready(text) {
            return Ok(None);
        }
        let bytes = text.as_bytes();
        // Collect proven flush seams spaced dynamically (64..=256 B) so segments are wide enough
        // for 64-byte SIMD blocks while serial chunk-edge probes stay small.
        let seam_step = usize::try_from(options.max_tokens / 2)
            .unwrap_or(256)
            .clamp(64, 256);
        const MAX_SEAM_GAP: usize = 4096;
        let next_seam_after = |from: usize| -> Option<usize> {
            let lo = from + 2;
            if lo >= len {
                return None;
            }
            let mut prev_hi = lo - 1;
            for step in [
                seam_step,
                seam_step * 2,
                seam_step * 4,
                1024,
                2048,
                MAX_SEAM_GAP,
            ] {
                let hi = (from + step).min(len - 1);
                if hi > prev_hi {
                    if let Some(cut) = self.find_stream_flush_cut_checked(text, prev_hi + 1, hi) {
                        return Some(cut);
                    }
                    prev_hi = hi;
                }
                if hi == len - 1 {
                    break;
                }
            }
            None
        };
        let Some(first) = next_seam_after(0) else {
            return Ok(None);
        };
        let mut seams = Vec::with_capacity(len / seam_step + 4);
        seams.push(0usize);
        seams.push(first);
        let mut cur = first;
        while let Some(cut) = next_seam_after(cur) {
            seams.push(cut);
            cur = cut;
        }
        if seams.len() < 4 {
            return Ok(None);
        }

        // Count each inter-seam segment `seams[k]..seams[k+1]` once (parallel on >= 32 KiB,
        // hoisting per-worker caches via `count_seam_segments_into`).
        let seg_count = seams.len() - 1;
        let seg_tokens: Vec<u64> = {
            #[cfg(feature = "parallel")]
            if len >= 32_768 && seg_count >= 16 && rayon::current_num_threads() > 1 {
                use rayon::prelude::*;
                let group_size = (seg_count / rayon::current_num_threads().max(1)).clamp(8, 256);
                let mut out = vec![0u64; seg_count];
                out.par_chunks_mut(group_size).enumerate().try_for_each(
                    |(g, dst)| -> Result<(), Error> {
                        self.count_seam_segments_into(text, &seams, g * group_size, dst)
                    },
                )?;
                out
            } else {
                let mut out = vec![0u64; seg_count];
                self.count_seam_segments_into(text, &seams, 0, &mut out)?;
                out
            }
            #[cfg(not(feature = "parallel"))]
            {
                let mut out = vec![0u64; seg_count];
                self.count_seam_segments_into(text, &seams, 0, &mut out)?;
                out
            }
        };
        let mut prefix = Vec::with_capacity(seams.len());
        prefix.push(0u64);
        let mut acc = 0u64;
        for t in seg_tokens {
            acc = acc.saturating_add(t);
            prefix.push(acc);
        }

        let has_claude_frame_tail = matches!(
            self.engine.as_ref(),
            crate::Engine::ClaudeModern(_) | crate::Engine::ClaudeLegacy
        );
        let word_end_after = |pos: usize, limit: usize| -> Option<usize> {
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

        let mut chunks = Vec::new();
        let mut start = 0usize;
        let mut seam_cursor = 0usize;

        while start < len {
            while seam_cursor < seams.len() && seams[seam_cursor] < start {
                seam_cursor += 1;
            }
            // Anchor at `seams[0] = 0` when `start == 0`, else the first seam `>= start + 2`
            // (so Claude's 2-byte left context `<printable>\n` lies strictly inside `start..s`).
            let left_anchor: Option<(usize, u64)> = if start == 0 {
                Some((0, 0))
            } else {
                let mut s_idx = seam_cursor;
                while s_idx < seams.len() && seams[s_idx] < start + 2 {
                    s_idx += 1;
                }
                if s_idx < seams.len() && seams[s_idx] - start <= MAX_SEAM_GAP {
                    let head_tok =
                        self.count_stream_segment(&text[start..seams[s_idx]], true, false)?;
                    Some((s_idx, head_tok))
                } else {
                    None
                }
            };

            let count_from_start = |pos: usize| -> Result<u64, Error> {
                if pos <= start {
                    return Ok(0);
                }
                if let Some((s_idx, head_tok)) = left_anchor
                    && pos >= seams[s_idx]
                {
                    // Find largest `e_idx >= s_idx` with `seams[e_idx] <= pos` (exact O(1) hit
                    // when `pos == seams[e_idx]` on `!has_claude_frame_tail` engines).
                    let rel = seams[s_idx..].partition_point(|&p| p <= pos);
                    if rel > 0 {
                        let mut e_idx = s_idx + rel - 1;
                        if !has_claude_frame_tail && seams[e_idx] == pos {
                            let total = head_tok.saturating_add(prefix[e_idx] - prefix[s_idx]);
                            debug_assert_eq!(self.text_tokens(&text[start..pos]).ok(), Some(total));
                            return Ok(total);
                        }
                        if seams[e_idx] == pos && e_idx > s_idx {
                            e_idx -= 1;
                        }
                        if has_claude_frame_tail
                            && e_idx > s_idx
                            && !bytes[seams[e_idx]..pos]
                                .iter()
                                .any(|b| !matches!(b, b' ' | b'\t' | b'\n' | b'\r' | 0x0b | 0x0c))
                        {
                            e_idx -= 1;
                        }
                        let e_byte = seams[e_idx];
                        if e_byte > start
                            && e_byte < pos
                            && (!has_claude_frame_tail
                                || bytes[e_byte..pos].iter().any(|b| {
                                    !matches!(b, b' ' | b'\t' | b'\n' | b'\r' | 0x0b | 0x0c)
                                }))
                        {
                            let mid_tok = prefix[e_idx] - prefix[s_idx];
                            let tail_tok =
                                self.count_stream_segment(&text[e_byte..pos], false, true)?;
                            let total = head_tok.saturating_add(mid_tok).saturating_add(tail_tok);
                            debug_assert_eq!(self.text_tokens(&text[start..pos]).ok(), Some(total));
                            return Ok(total);
                        }
                    }
                }
                self.text_tokens(&text[start..pos])
            };

            let find_fitting_end = |budget: u64, upper_end: usize| -> Result<(usize, u64), Error> {
                let Some((s_idx, head_tok)) = left_anchor else {
                    let (mp, mt) = self.fitting_prefix_counted(&text[start..upper_end], budget)?;
                    return Ok((start + mp.len(), mt));
                };
                if head_tok > budget || seams[s_idx] >= upper_end {
                    let (mp, mt) = self.fitting_prefix_counted(&text[start..upper_end], budget)?;
                    return Ok((start + mp.len(), mt));
                }
                // Binary-search `prefix[s_idx..upper_idx]` in O(log M) to bracket the exact
                // inter-seam interval `[low_seam, hi_seam]` where tokens cross `budget`.
                let upper_idx = s_idx + seams[s_idx..].partition_point(|&p| p < upper_end);
                let target_prefix = prefix[s_idx].saturating_add(budget - head_tok);
                // First index in `s_idx..upper_idx` whose `prefix > target_prefix`.
                let over_rel = prefix[s_idx..upper_idx].partition_point(|&p| p <= target_prefix);
                let low_idx = s_idx + over_rel.saturating_sub(1);
                let hi_byte = if s_idx + over_rel < upper_idx {
                    seams[s_idx + over_rel]
                } else {
                    upper_end
                };

                let mut low = seams[low_idx];
                let mut low_tokens = head_tok + (prefix[low_idx] - prefix[s_idx]);
                let mut low_needs_exact = has_claude_frame_tail && low > start;
                if low == start {
                    low_tokens = 0;
                    low_needs_exact = false;
                }

                let hi_tok = count_from_start(hi_byte)?;
                if hi_tok <= budget {
                    if hi_byte == upper_end {
                        return Ok((upper_end, hi_tok));
                    }
                    // Rare Claude frame-tail edge where `is_last=true` dropped 1 token at `hi_byte`:
                    // advance into `hi_byte..upper_end` via a tiny probing loop.
                    (low, low_tokens) = (hi_byte, hi_tok);
                    low_needs_exact = false;
                }

                let (mut high, mut high_tokens) = if hi_tok > budget {
                    if let Some(we) = word_end_after(hi_byte, upper_end) {
                        let wt = count_from_start(we)?;
                        if wt <= budget {
                            (low, low_tokens) = (we, wt);
                            low_needs_exact = false;
                            let mut step = 32usize;
                            let mut probe =
                                text.ceil_char_boundary(low.saturating_add(step).min(upper_end));
                            loop {
                                let t = count_from_start(probe)?;
                                if t > budget {
                                    break (probe, t);
                                }
                                (low, low_tokens) = (probe, t);
                                if low == upper_end {
                                    return Ok((upper_end, t));
                                }
                                step = step.saturating_mul(2);
                                probe = text
                                    .ceil_char_boundary(low.saturating_add(step).min(upper_end));
                            }
                        } else {
                            (hi_byte, hi_tok)
                        }
                    } else {
                        (hi_byte, hi_tok)
                    }
                } else {
                    let mut step = 64usize;
                    let mut probe =
                        text.ceil_char_boundary(low.saturating_add(step).min(upper_end));
                    loop {
                        let t = count_from_start(probe)?;
                        if t > budget {
                            if let Some(we) = word_end_after(probe, upper_end) {
                                let wt = count_from_start(we)?;
                                if wt <= budget {
                                    (low, low_tokens) = (we, wt);
                                    probe = text
                                        .ceil_char_boundary(we.saturating_add(32).min(upper_end));
                                    continue;
                                }
                            }
                            break (probe, t);
                        }
                        (low, low_tokens) = (probe, t);
                        if low == upper_end {
                            return Ok((upper_end, t));
                        }
                        step = step.saturating_mul(2);
                        probe = text.ceil_char_boundary(low.saturating_add(step).min(upper_end));
                    }
                };

                let mut bisect_next = false;
                loop {
                    let next_char = text.ceil_char_boundary(low + 1);
                    if next_char >= high {
                        break;
                    }
                    let width = high - low;
                    let target = if bisect_next || high_tokens <= low_tokens {
                        low + width / 2
                    } else {
                        let num = 2 * u128::from(budget - low_tokens) + 1;
                        let den = 2 * u128::from(high_tokens - low_tokens);
                        low + usize::try_from(width as u128 * num / den).unwrap_or(width)
                    };
                    let mut mid = text.floor_char_boundary(target.clamp(low + 1, high - 1));
                    if mid <= low {
                        mid = next_char;
                    }
                    let tok = count_from_start(mid)?;
                    if tok <= budget {
                        (low, low_tokens) = (mid, tok);
                        low_needs_exact = false;
                    } else {
                        let mut extended = false;
                        if let Some(we) = word_end_after(mid, high) {
                            let wt = count_from_start(we)?;
                            if wt <= budget {
                                (low, low_tokens) = (we, wt);
                                low_needs_exact = false;
                                extended = true;
                            }
                        }
                        if !extended {
                            (high, high_tokens) = (mid, tok);
                        }
                    }
                    bisect_next = !bisect_next && (high - low) * 2 > width;
                }
                if low == start {
                    let (mp, mt) = self.fitting_prefix_counted(&text[start..upper_end], budget)?;
                    return Ok((start + mp.len(), mt));
                }
                if low_needs_exact {
                    low_tokens = count_from_start(low)?;
                }
                Ok((low, low_tokens))
            };

            let (max_end, max_tokens) = find_fitting_end(options.max_tokens, len)?;
            let max_prefix = &text[start..max_end];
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
            let snapped = if max_end == len {
                max_prefix
            } else {
                snap_boundary(
                    max_prefix,
                    options.boundary,
                    text[max_end..].chars().next(),
                    min_snap_bytes(max_prefix.len(), max_tokens, min_snap_tokens),
                )
            };
            let (slice, tokens) = if snapped.len() == max_prefix.len() {
                (max_prefix, max_tokens)
            } else {
                let tok = count_from_start(start + snapped.len())?;
                if tok <= options.max_tokens
                    && (options.overlap_tokens == 0 || tok >= min_snap_tokens)
                {
                    (snapped, tok)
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
            if end == len {
                break;
            }
            if options.overlap_tokens == 0 {
                start = end;
            } else {
                let target_step = tokens.saturating_sub(options.overlap_tokens);
                let step = if target_step == 0 {
                    slice.ceil_char_boundary(1)
                } else {
                    let (step_end, _) = find_fitting_end(target_step, end)?;
                    step_end
                        .saturating_sub(start)
                        .max(slice.ceil_char_boundary(1))
                };
                start += step.min(slice.len());
            }
        }
        Ok(Some(chunks))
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
            // Dotted initials such as U.S. and e.g. often precede another word.
            if ch == '.'
                && let [.., a, b'.', b] = &prefix.as_bytes()[..i]
                && a.is_ascii_alphabetic()
                && b.is_ascii_alphabetic()
            {
                continue;
            }
            // Keep closing marks with their sentence, including nested quotes.
            let mark_end = i + ch.len_utf8();
            let tail = prefix[mark_end..].trim_start_matches([
                '"', '\'', '’', '”', '»', '」', '』', '〉', '》', '】', ')', '）', ']',
            ]);
            let after = prefix.len() - tail.len();
            if is_cjk {
                // A Korean particle attaches directly to a closing quote, as in
                // “설치할까요？”라고. Preserve unspaced Chinese and Japanese sentences.
                let following = tail.chars().next().or(next_char);
                if matches!(following, Some('。' | '！' | '？' | '.' | '!' | '?'))
                    || (after > mark_end
                        && matches!(
                            following,
                            Some('가'..='힣' | '\u{1100}'..='\u{11ff}' | 'ㄱ'..='ㆎ')
                        ))
                {
                    continue;
                }
            }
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
/// Activated when 2D search encounters anti-correlated `(rem_tok, rem_cost)` bins.
/// A balanced treap gives `O(N log² N)` packing. Deterministic priorities do not
/// guarantee balance for every possible input.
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
/// 2D treap escalation when anti-correlated `(rem_tok, rem_cost)` bins defeat 1D bounds).
struct FfdSegTree {
    size: usize,
    tok: Vec<Option<u64>>,
    cost: Vec<u128>,
    /// Lazily populated augmented treaps on internal nodes (`1..size`) if 2D recursion
    /// ever exceeds its fast-path visit budget.
    treaps: Option<Vec<Option<Box<CostTreapNode>>>>,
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
            // Fast 1D-pruned DFS hit an adversarial unpruned subtree: switch to the joint cost index.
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
    /// Original ID when an alias or dated snapshot was requested. A price
    /// sheet can distinguish several routes to the same canonical model.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub requested_model: Option<String>,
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
    let est = match options.estimate_cost(counter, tokens, audio_tokens) {
        Ok(cost) => Some(cost),
        Err(Error::Unsupported(_)) => None,
        Err(e) => return Err(e),
    };
    let numeric_cost = est
        .as_ref()
        .and_then(crate::CostEstimate::checked_total_trillionths);
    let (estimated_cost_usd, cost_trillionths_usd) = match est {
        Some(c) => (Some(c.total_usd), Some(c.total_trillionths_usd)),
        None => (None, None),
    };
    Ok((
        ModelComparison {
            model: counter.model().id.clone(),
            requested_model: counter.requested_alias.as_deref().map(str::to_owned),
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

#[cfg(test)]
mod tests {
    use super::*;

    fn reference_chunk_with<'a>(
        counter: &Counter,
        text: &'a str,
        options: ChunkOptions,
    ) -> Result<Vec<Chunk<'a>>, Error> {
        let mut chunks = Vec::new();
        let mut start = 0usize;
        while start < text.len() {
            let remaining = &text[start..];
            let (max_prefix, max_tokens) =
                counter.fitting_prefix_counted(remaining, options.max_tokens)?;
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
            let (slice, tokens) = if snapped.len() == max_prefix.len() {
                (max_prefix, max_tokens)
            } else {
                let t = counter.text_tokens(snapped)?;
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
                    counter
                        .fitting_prefix(slice, target_step)?
                        .len()
                        .max(slice.ceil_char_boundary(1))
                };
                start += step.min(slice.len());
            }
        }
        Ok(chunks)
    }

    #[test]
    fn chunk_with_spans_and_seams_match_reference_on_indented_and_unicode_text() {
        let mut sample = String::new();
        for i in 0..45 {
            sample.push_str(&format!(
                "fn process_item_{i}(val: usize) -> usize {{\n    // /path/to/item_{i}\n    let x = val.wrapping_mul({i} + 3);\n   \n    if x > 10 {{\n        return x + {i};\n    }}\n    x\n}}\n\nThe quick brown fox #{i} jumps over the lazy dog. Café résumé naïve — 東京.\n\n"
            ));
        }

        let models: &[&str] = &[
            #[cfg(feature = "bundled-openai")]
            "gpt-4o",
            "claude-fable-5-2",
            "claude-sonnet-4-20250514",
        ];
        for &model in models {
            let counter = Counter::new(model, crate::Options::default()).unwrap();
            for boundary in [
                ChunkBoundary::Token,
                ChunkBoundary::Line,
                ChunkBoundary::Paragraph,
                ChunkBoundary::Sentence,
            ] {
                for overlap in [0, 16, 64] {
                    let opts = ChunkOptions {
                        max_tokens: 256,
                        overlap_tokens: overlap,
                        boundary,
                    };
                    let got = counter.chunk_with(&sample, opts).unwrap();
                    assert!(!got.is_empty());
                    assert_eq!(got.first().unwrap().start_byte, 0);
                    assert_eq!(got.last().unwrap().end_byte, sample.len());
                    for (idx, g) in got.iter().enumerate() {
                        assert_eq!(
                            g.text,
                            &sample[g.start_byte..g.end_byte],
                            "chunk #{idx} slice mismatch for {model} {boundary:?} overlap={overlap}"
                        );
                        assert_eq!(
                            g.tokens,
                            counter.text_tokens(g.text).unwrap(),
                            "chunk #{idx} self-count mismatch for {model} {boundary:?} overlap={overlap}"
                        );
                        assert!(
                            g.tokens > 0 && g.tokens <= opts.max_tokens,
                            "chunk #{idx} budget violated for {model}: {}",
                            g.tokens
                        );
                        if boundary == ChunkBoundary::Token && g.end_byte < sample.len() {
                            let next_end = sample.ceil_char_boundary(g.end_byte + 1);
                            assert!(
                                counter
                                    .text_tokens(&sample[g.start_byte..next_end])
                                    .unwrap()
                                    > opts.max_tokens,
                                "chunk #{idx} not locally maximal for {model} overlap={overlap}"
                            );
                        }
                        if idx > 0 {
                            let prev = &got[idx - 1];
                            if overlap == 0 {
                                assert_eq!(
                                    g.start_byte, prev.end_byte,
                                    "gap/overlap with overlap=0 at #{idx} for {model}"
                                );
                            } else {
                                assert!(
                                    g.start_byte > prev.start_byte && g.start_byte <= prev.end_byte,
                                    "bad overlap step at #{idx} for {model}"
                                );
                            }
                        }
                    }
                    // On non-overlapping monotonic inputs, reference chunk count must stay within
                    // 0..=1 chunk even when non-monotonic subword merges differ by 1–2 bytes.
                    let expected = reference_chunk_with(&counter, &sample, opts).unwrap();
                    assert!(
                        got.len().abs_diff(expected.len()) <= 1,
                        "chunk count diverged for {model} {boundary:?} overlap={overlap}: got {} vs ref {}",
                        got.len(),
                        expected.len()
                    );
                }
            }
        }
    }

    #[test]
    fn parallel_token_spans_match_serial_and_claude_indented_truncate_exact() {
        #[cfg(feature = "bundled-openai")]
        {
            let gpt = Counter::new("gpt-4o", crate::Options::default()).unwrap();
            let line = "    let value = compute_something(alpha, beta, 12345); // café 東京\n";
            let big = line.repeat(1_300); // > 80 KiB (triggers parallel token_spans)
            let parallel_spans = gpt.token_spans(&big).unwrap();
            let mut serial_spans = Vec::new();
            gpt.token_spans_into(&big, &mut serial_spans).unwrap();
            assert_eq!(parallel_spans, serial_spans);
            assert_eq!(parallel_spans.len() as u64, gpt.text_tokens(&big).unwrap());
        }

        // Indented Claude truncation where cuts land inside leading whitespace runs.
        for model in ["claude-fable-5-2", "claude-sonnet-4-20250514"] {
            let claude = Counter::new(model, crate::Options::default()).unwrap();
            let indented =
                "fn a() {\n        let x = 1;\n        \n        let y = 2;\n}\n".repeat(40);
            for budget in [1, 5, 17, 64, 200, 500] {
                let (prefix, tok) = claude.fitting_prefix_counted(&indented, budget).unwrap();
                assert_eq!(
                    tok,
                    claude.text_tokens(prefix).unwrap(),
                    "{model} budget={budget} token count mismatch"
                );
                assert!(tok <= budget, "{model} budget={budget} exceeded");
                assert_eq!(claude.truncate(&indented, budget).unwrap(), prefix);
            }
        }
    }

    #[test]
    fn exceeds_byte_capacity_soundness_and_fast_fits() {
        use crate::CustomFormat;

        // 1. CoreBPE (o200k_base): boundary soundness at max_ordinary_token_bytes.
        #[cfg(feature = "bundled-openai")]
        {
            let gpt = Counter::new("gpt-4o", crate::Options::default()).unwrap();
            let big = "a".repeat(20_000);
            assert!(gpt.exceeds_byte_capacity(big.len() as u64, 4));
            assert!(!gpt.fits(&big, 4).unwrap());
            assert!(!gpt.exceeds_byte_capacity(10, 4));
        }

        // Helper: 256-entry GPT-2 ByteLevel vocabulary (single bytes only => max_token_bytes == 1).
        let mut byte_vocab = serde_json::Map::new();
        let mut extra = 0u32;
        for b in 0..=255u8 {
            let ch = match b {
                b'!'..=b'~' | 0xA1..=0xAC | 0xAE..=0xFF => char::from(b),
                _ => {
                    let c = char::from_u32(256 + extra).unwrap();
                    extra += 1;
                    c
                }
            };
            byte_vocab.insert(ch.to_string(), serde_json::json!(b));
        }
        let make_hf_bpe =
            |normalizer: serde_json::Value, added_tokens: serde_json::Value| -> Counter {
                let spec = serde_json::json!({
                    "version": "1.0",
                    "added_tokens": added_tokens,
                    "normalizer": normalizer,
                    "pre_tokenizer": {
                        "type": "ByteLevel",
                        "add_prefix_space": false,
                        "trim_offsets": true,
                        "use_regex": false
                    },
                    "model": {
                        "type": "BPE",
                        "vocab": byte_vocab,
                        "merges": []
                    }
                });
                let bytes = serde_json::to_vec(&spec).unwrap();
                Counter::from_tokenizer_bytes("test-bpe", CustomFormat::HuggingFaceJson, &bytes)
                    .unwrap()
            };

        // 2. ByteLevelBpe with Identity normalizer: max_token_bytes == 1.
        let bpe_id = make_hf_bpe(serde_json::Value::Null, serde_json::json!([]));
        assert!(bpe_id.exceeds_byte_capacity(5, 4));
        assert!(!bpe_id.exceeds_byte_capacity(4, 4));
        assert!(!bpe_id.fits("hello", 4).unwrap());
        assert!(bpe_id.fits("hell", 4).unwrap());

        // 3. ByteLevelBpe with NFC normalizer: 3x safety factor protects maximum NFD->NFC shrinkage
        //    (U+0390 decomposes to 6 UTF-8 bytes in NFD and composes to 2 UTF-8 bytes in NFC).
        let bpe_nfc = make_hf_bpe(serde_json::json!({"type": "NFC"}), serde_json::json!([]));
        let nfd_max_shrink = "\u{03B9}\u{0308}\u{0301}".repeat(4); // 24 UTF-8 bytes -> 8 bytes NFC (8 tokens)
        assert_eq!(nfd_max_shrink.len(), 24);
        assert_eq!(bpe_nfc.text_tokens(&nfd_max_shrink).unwrap(), 8);
        assert!(!bpe_nfc.exceeds_byte_capacity(nfd_max_shrink.len() as u64, 8));
        assert!(bpe_nfc.fits(&nfd_max_shrink, 8).unwrap());
        assert!(bpe_nfc.exceeds_byte_capacity(25, 8));

        // 4. ByteLevelBpe with lstrip added token: disables exceeds_byte_capacity so unlimited
        //    absorbed whitespace cannot be false-rejected.
        let bpe_lstrip = make_hf_bpe(
            serde_json::Value::Null,
            serde_json::json!([{
                "id": 256,
                "content": "<MASK>",
                "single_word": false,
                "lstrip": true,
                "rstrip": false,
                "normalized": false,
                "special": true
            }]),
        );
        let ws_absorbed = format!("{}<MASK>", " ".repeat(500));
        assert!(!bpe_lstrip.exceeds_byte_capacity(ws_absorbed.len() as u64, 1));
        assert_eq!(bpe_lstrip.text_tokens(&ws_absorbed).unwrap(), 1);
        assert!(bpe_lstrip.fits(&ws_absorbed, 1).unwrap());

        // 5. HfMetaspaceBpe with fuse_unk=true and no byte fallback: disables exceeds_byte_capacity
        //    so a long run of unknown scalars fused into 1 <unk> token is never false-rejected.
        let metaspace_spec = serde_json::json!({
            "version": "1.0",
            "added_tokens": [],
            "normalizer": null,
            "pre_tokenizer": {
                "type": "Metaspace",
                "replacement": "▁",
                "prepend_scheme": "always",
                "split": true
            },
            "model": {
                "type": "BPE",
                "unk_token": "<unk>",
                "fuse_unk": true,
                "byte_fallback": false,
                "vocab": { "<unk>": 0, "▁": 1, "a": 2 },
                "merges": []
            }
        });
        let ms_bytes = serde_json::to_vec(&metaspace_spec).unwrap();
        let ms_fuse =
            Counter::from_tokenizer_bytes("test-ms-fuse", CustomFormat::HuggingFaceJson, &ms_bytes)
                .unwrap();
        let unknown_run = "z".repeat(500);
        assert!(!ms_fuse.exceeds_byte_capacity(unknown_run.len() as u64, 2));
        assert_eq!(ms_fuse.text_tokens(&unknown_run).unwrap(), 2); // "▁" + single fused "<unk>"
        assert!(ms_fuse.fits(&unknown_run, 2).unwrap());

        // 6. HfMetaspaceBpe with unk_token=null and byte_fallback=false: unknown scalars drop to
        //    0 tokens, so exceeds_byte_capacity is disabled and budget=0 fits unknown-only input.
        let ms_null_unk_spec = serde_json::json!({
            "version": "1.0",
            "added_tokens": [],
            "normalizer": {"type": "Replace", "pattern": {"String": " "}, "content": "▁"},
            "pre_tokenizer": null,
            "model": {
                "type": "BPE",
                "unk_token": null,
                "fuse_unk": false,
                "byte_fallback": false,
                "vocab": { "▁": 0, "a": 1 },
                "merges": []
            }
        });
        let ms_null_unk = Counter::from_tokenizer_bytes(
            "test-ms-null-unk",
            CustomFormat::HuggingFaceJson,
            &serde_json::to_vec(&ms_null_unk_spec).unwrap(),
        )
        .unwrap();
        assert_eq!(ms_null_unk.text_tokens("🚀").unwrap(), 0);
        assert!(ms_null_unk.fits("🚀", 0).unwrap());
        assert_eq!(ms_null_unk.truncate("🚀", 0).unwrap(), "🚀");
        let many_dropped = format!("a{}", "🚀".repeat(20));
        assert_eq!(ms_null_unk.text_tokens(&many_dropped).unwrap(), 1);
        assert!(!ms_null_unk.exceeds_byte_capacity(many_dropped.len() as u64, 5));
        assert!(ms_null_unk.fits(&many_dropped, 5).unwrap());

        // 7. HfMetaspaceBpe with unk_token="?", fuse_unk=false, byte_fallback=false: a 4-byte
        //    unknown scalar produces 1 <unk> token even though max vocab entry is 3 bytes ("▁").
        let ms_short_unk_spec = serde_json::json!({
            "version": "1.0",
            "added_tokens": [],
            "normalizer": {"type": "Replace", "pattern": {"String": " "}, "content": "▁"},
            "pre_tokenizer": null,
            "model": {
                "type": "BPE",
                "unk_token": "?",
                "fuse_unk": false,
                "byte_fallback": false,
                "vocab": { "▁": 0, "a": 1, "?": 2 },
                "merges": []
            }
        });
        let ms_short_unk = Counter::from_tokenizer_bytes(
            "test-ms-short-unk",
            CustomFormat::HuggingFaceJson,
            &serde_json::to_vec(&ms_short_unk_spec).unwrap(),
        )
        .unwrap();
        let emojis = "🚀".repeat(10); // 40 UTF-8 bytes -> 10 <unk> tokens
        assert_eq!(ms_short_unk.text_tokens(&emojis).unwrap(), 10);
        assert!(!ms_short_unk.exceeds_byte_capacity(emojis.len() as u64, 10));
        assert!(ms_short_unk.fits(&emojis, 10).unwrap());
        assert_eq!(ms_short_unk.truncate(&emojis, 10).unwrap(), emojis);
    }
}
