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
        if text.is_empty() {
            return Ok("");
        }
        if budget == 0 {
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

        // On hint-capable engines (BPE, HfBpe, MetaspaceBpe, WordPiece, SentencePiece), scan
        // complete independent pieces once until the budget is crossed (avoiding tail scans).
        let hint_res = if budget > 0 {
            self.budget_prefix_hint(text, budget)
        } else {
            None
        };
        if let Some((hint, exact_whole)) = hint_res {
            if let Some(whole_tokens) = exact_whole {
                return Ok((&text[..hint], whole_tokens));
            }
            let h = text.floor_char_boundary(hint.min(len));
            if h > 0 {
                let ht = self.text_tokens(&text[..h])?;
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
                // invariant before narrowing inside the first piece.
                if len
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
            // General fallback (WordPiece with ws-added tokens, Unigram, Claude, HF fallback, or
            // budget == 0): always verify the whole-input invariant first so `fits(s, b)` implies
            // `truncate(s, b) == s` regardless of non-monotonic word/UNK merges.
            let whole = self.text_tokens(text)?;
            if whole <= budget {
                return Ok((text, whole));
            }
            high_bound = None;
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
                let tokens = self.text_tokens(&text[..probe])?;
                if tokens > budget {
                    if let Some(we) = word_end_after(probe, len) {
                        let wt = self.text_tokens(&text[..we])?;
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
            let tokens = self.text_tokens(&text[..mid])?;
            if tokens <= budget {
                (low, low_tokens) = (mid, tokens);
            } else {
                let mut extended = false;
                if let Some(we) = word_end_after(mid, high) {
                    let wt = self.text_tokens(&text[..we])?;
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
                || (self.is_span_newline_isolated()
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
                    if tok <= options.max_tokens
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
        // O(N log N) max-segment-tree over open FFD bins: leaf `i` stores `Some(rem_tokens)` when
        // bin `i` is open (`items.len() < max_items`) or `None` when full/unopened, plus remaining
        // cost capacity for 2D cost-capped pruning.
        let mut ffd_tree = is_ffd.then(|| FfdSegTree::new(tokens.len()));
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
                    .as_ref()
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

/// Iterative max-segment tree for O(N log N) First-Fit-Decreasing bin packing.
struct FfdSegTree {
    size: usize,
    tok: Vec<Option<u64>>,
    cost: Vec<u128>,
}

impl FfdSegTree {
    fn new(max_bins: usize) -> Self {
        let size = max_bins.max(1).next_power_of_two();
        Self {
            size,
            tok: vec![None; size * 2],
            cost: vec![0; size * 2],
        }
    }

    fn update(&mut self, idx: usize, rem_tokens: Option<u64>, rem_cost: u128) {
        let mut p = self.size + idx;
        self.tok[p] = rem_tokens;
        self.cost[p] = if rem_tokens.is_some() { rem_cost } else { 0 };
        p >>= 1;
        while p >= 1 {
            let l = p << 1;
            let r = l | 1;
            self.tok[p] = self.tok[l].max(self.tok[r]);
            self.cost[p] = self.cost[l].max(self.cost[r]);
            p >>= 1;
        }
    }

    fn find_first(&self, need_tokens: u64, need_cost: Option<u128>) -> Option<usize> {
        if self.tok[1] < Some(need_tokens) {
            return None;
        }
        if let Some(c) = need_cost {
            if self.cost[1] < c {
                return None;
            }
            return self.find_first_2d(1, need_tokens, c);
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

    fn find_first_2d(&self, node: usize, need_tokens: u64, need_cost: u128) -> Option<usize> {
        if self.tok[node] < Some(need_tokens) || self.cost[node] < need_cost {
            return None;
        }
        if node >= self.size {
            return Some(node - self.size);
        }
        let l = node << 1;
        self.find_first_2d(l, need_tokens, need_cost)
            .or_else(|| self.find_first_2d(l | 1, need_tokens, need_cost))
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
    tokens: u64,
    audio_tokens: u64,
    quality: crate::Quality,
    method: String,
    options: CompareOptions<'_>,
) -> Result<(ModelComparison, Option<u128>), Error> {
    let ctx = counter.check_context(tokens, options.output_tokens)?;
    let non_audio = tokens.saturating_sub(audio_tokens);
    let billed_cache = non_audio.min(options.cache_read_tokens);
    let billed_input = non_audio.saturating_sub(billed_cache);
    // Try exact modality + cache_read split first; gracefully fall back ONLY on `Unsupported`
    // when a candidate model lacks dedicated `input_audio` or `cache_read` rates, while
    // propagating `Error::Invalid` (e.g. malformed caller PriceSheet or cost overflow).
    let try_cost = |usage: &crate::Usage| -> Result<Option<crate::CostEstimate>, Error> {
        match counter.estimate_cost(usage, options.price_sheet) {
            Ok(est) => Ok(Some(est)),
            Err(Error::Unsupported(_)) => Ok(None),
            Err(e) => Err(e),
        }
    };
    let mut est = try_cost(&crate::Usage {
        input: billed_input,
        input_audio: audio_tokens,
        output: options.output_tokens,
        cache_read: billed_cache,
        batch: options.batch_pricing,
        ..Default::default()
    })?;
    if est.is_none() && audio_tokens > 0 {
        est = try_cost(&crate::Usage {
            input: billed_input.saturating_add(audio_tokens),
            output: options.output_tokens,
            cache_read: billed_cache,
            batch: options.batch_pricing,
            ..Default::default()
        })?;
    }
    if est.is_none() && billed_cache > 0 {
        est = try_cost(&crate::Usage {
            input: non_audio,
            input_audio: audio_tokens,
            output: options.output_tokens,
            batch: options.batch_pricing,
            ..Default::default()
        })?;
    }
    if est.is_none() && (audio_tokens > 0 || billed_cache > 0) {
        est = try_cost(&crate::Usage {
            input: tokens,
            output: options.output_tokens,
            batch: options.batch_pricing,
            ..Default::default()
        })?;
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
            context_window: counter.model().limits.and_then(|l| l.context_window),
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
    eval: impl Fn(&Counter) -> Result<(ModelComparison, Option<u128>), Error> + Send + Sync,
) -> Result<Vec<ModelComparison>, Error> {
    if counters.is_empty() {
        return Ok(Vec::new());
    }
    #[cfg(feature = "parallel")]
    let rows: Vec<_> = if counters.len() >= 4 {
        use rayon::prelude::*;
        counters
            .par_iter()
            .map(eval)
            .collect::<Result<Vec<_>, _>>()?
    } else {
        counters.iter().map(eval).collect::<Result<Vec<_>, _>>()?
    };
    #[cfg(not(feature = "parallel"))]
    let rows: Vec<_> = counters.iter().map(eval).collect::<Result<Vec<_>, _>>()?;
    Ok(finalize_comparisons(rows, options))
}

/// Compare raw text across multiple candidate models for token count, context fit, and cost.
/// Runs across rayon workers when compiled with `--features parallel` and given `>= 4` models.
pub fn compare_text(
    counters: &[Counter],
    text: &str,
    options: CompareOptions<'_>,
) -> Result<Vec<ModelComparison>, Error> {
    compare_with(counters, options, |c| {
        let count = c.text(text)?;
        build_comparison(c, count.tokens, 0, count.quality, count.method, options)
    })
}

/// Compare a structured multi-turn [`crate::Request`] (system, messages, tools, schemas, media)
/// across multiple candidate models for token count, context fit, and cost routing.
pub fn compare_request(
    counters: &[Counter],
    request: &crate::Request,
    options: CompareOptions<'_>,
) -> Result<Vec<ModelComparison>, Error> {
    compare_with(counters, options, |c| {
        let count = c.count_request(request)?;
        build_comparison(
            c,
            count.total,
            count.breakdown.audio,
            count.quality,
            count.method,
            options,
        )
    })
}
