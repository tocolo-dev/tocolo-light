//! Incremental counts across live output deltas.
//!
//! With frequent safe token boundaries, each byte requires amortized constant
//! work. On engines without safe boundaries and on unbroken text such as Base64,
//! [`StreamCounter::push`] can recount the full prefix on each update, leading
//! to quadratic work and linear memory. Use [`StreamCounter::feed`] or
//! [`StreamCounter::feed_bytes`] to defer counting the active tail until
//! [`StreamCounter::tokens`], [`StreamCounter::snapshot`] or [`StreamCounter::finish`].
//! Results preserve the full counter's quality, including estimates.
use crate::{CostEstimate, Count, CountUnit, Counter, Error, PriceSheet, Usage};
use std::sync::atomic::{AtomicU64, Ordering};

/// Flush thresholds for the boundary-preserving tail buffer.
const EAGER_FLUSH_THRESHOLD_BYTES: usize = 128;
const LAZY_FLUSH_THRESHOLD_BYTES: usize = 512;
const KEEP_TAIL_BYTES: usize = 64;
const SHRINK_TAIL_CAPACITY_BYTES: usize = 65_536;
const UNCACHED: u64 = u64::MAX;

struct StreamState {
    confirmed_tokens: u64,
    tail: String,
    cached_total: AtomicU64,
    total_bytes: u64,
    chunk_count: u64,
    has_flushed: bool,
    last_seam_scan_pos: usize,
    pending_utf8: [u8; 4],
    pending_utf8_len: u8,
    finished: bool,
}

impl Default for StreamState {
    fn default() -> Self {
        Self {
            confirmed_tokens: 0,
            tail: String::new(),
            cached_total: AtomicU64::new(0),
            total_bytes: 0,
            chunk_count: 0,
            has_flushed: false,
            last_seam_scan_pos: 0,
            pending_utf8: [0u8; 4],
            pending_utf8_len: 0,
            finished: false,
        }
    }
}

impl StreamState {
    fn reset(&mut self) {
        self.confirmed_tokens = 0;
        if self.tail.capacity() > 4096 {
            self.tail = String::new();
        } else {
            self.tail.clear();
        }
        self.cached_total.store(0, Ordering::Relaxed);
        self.total_bytes = 0;
        self.chunk_count = 0;
        self.has_flushed = false;
        self.last_seam_scan_pos = 0;
        self.pending_utf8_len = 0;
        self.finished = false;
    }

    fn push(&mut self, counter: &Counter, delta: &str) -> Result<u64, Error> {
        if self.finished {
            return Err(Error::Invalid("stream already finished".into()));
        }
        if self.pending_utf8_len > 0 {
            return Err(Error::Invalid(
                "incomplete UTF-8 sequence pending from push_bytes".into(),
            ));
        }
        self.push_parts_inner(counter, delta, "", true, true)
            .map(|t| t.expect("eager push returns token count"))
    }

    fn feed(&mut self, counter: &Counter, delta: &str) -> Result<(), Error> {
        if self.finished {
            return Err(Error::Invalid("stream already finished".into()));
        }
        if self.pending_utf8_len > 0 {
            return Err(Error::Invalid(
                "incomplete UTF-8 sequence pending from push_bytes".into(),
            ));
        }
        self.push_parts_inner(counter, delta, "", true, false)
            .map(|_| ())
    }

    fn push_bytes(&mut self, counter: &Counter, bytes: &[u8]) -> Result<u64, Error> {
        self.push_bytes_inner(counter, bytes, true)
            .map(|t| t.expect("eager push_bytes returns token count"))
    }

    fn feed_bytes(&mut self, counter: &Counter, bytes: &[u8]) -> Result<(), Error> {
        self.push_bytes_inner(counter, bytes, false).map(|_| ())
    }

    fn push_bytes_inner(
        &mut self,
        counter: &Counter,
        bytes: &[u8],
        eager_count: bool,
    ) -> Result<Option<u64>, Error> {
        if self.finished {
            return Err(Error::Invalid("stream already finished".into()));
        }
        if bytes.is_empty() {
            return if eager_count {
                self.tokens(counter).map(Some)
            } else {
                Ok(None)
            };
        }
        // Snapshot pending UTF-8 state so an invalid byte sequence leaves state untouched.
        let saved_pending = self.pending_utf8;
        let saved_len = self.pending_utf8_len;
        let mut rest = bytes;
        let mut completed_char_buf = [0u8; 4];
        let mut completed_len = 0usize;

        if self.pending_utf8_len > 0 {
            let mut plen = self.pending_utf8_len as usize;
            let mut scratch = self.pending_utf8;
            while !rest.is_empty() && plen < 4 {
                scratch[plen] = rest[0];
                plen += 1;
                rest = &rest[1..];
                match std::str::from_utf8(&scratch[..plen]) {
                    Ok(_) => {
                        completed_char_buf[..plen].copy_from_slice(&scratch[..plen]);
                        completed_len = plen;
                        plen = 0;
                        break;
                    }
                    Err(e) if e.error_len().is_none() => continue,
                    Err(e) => {
                        return Err(Error::Invalid(format!("invalid UTF-8 in stream: {e}")));
                    }
                }
            }
            if completed_len == 0 {
                // Still an incomplete valid prefix (e.g. byte-by-byte multi-byte scalar).
                // Validate/compute current token count before mutating state so errors stay atomic.
                let total = if eager_count {
                    Some(self.tokens(counter)?)
                } else {
                    None
                };
                self.pending_utf8 = scratch;
                self.pending_utf8_len = plen as u8;
                self.total_bytes = self.total_bytes.saturating_add(bytes.len() as u64);
                self.chunk_count = self.chunk_count.saturating_add(1);
                return Ok(total);
            }
        }

        let (valid_str, trailing_incomplete): (&str, &[u8]) = match std::str::from_utf8(rest) {
            Ok(s) => (s, &[]),
            Err(e) if e.error_len().is_none() => {
                let valid = std::str::from_utf8(&rest[..e.valid_up_to()])
                    .map_err(|err| Error::Invalid(format!("invalid UTF-8 in stream: {err}")))?;
                (valid, &rest[e.valid_up_to()..])
            }
            Err(e) => return Err(Error::Invalid(format!("invalid UTF-8 in stream: {e}"))),
        };

        let lead = if completed_len > 0 {
            std::str::from_utf8(&completed_char_buf[..completed_len])
                .expect("validated UTF-8 scalar")
        } else {
            ""
        };

        let total = if lead.is_empty() && valid_str.is_empty() {
            if eager_count {
                Some(self.tokens(counter)?)
            } else {
                None
            }
        } else {
            match self.push_parts_inner(counter, lead, valid_str, false, eager_count) {
                Ok(t) => t,
                Err(e) => {
                    self.pending_utf8 = saved_pending;
                    self.pending_utf8_len = saved_len;
                    return Err(e);
                }
            }
        };

        self.pending_utf8_len = trailing_incomplete.len() as u8;
        self.pending_utf8[..trailing_incomplete.len()].copy_from_slice(trailing_incomplete);
        self.total_bytes = self.total_bytes.saturating_add(bytes.len() as u64);
        self.chunk_count = self.chunk_count.saturating_add(1);
        Ok(total)
    }

    fn push_parts_inner(
        &mut self,
        counter: &Counter,
        first: &str,
        second: &str,
        account_stats: bool,
        eager_count: bool,
    ) -> Result<Option<u64>, Error> {
        if first.is_empty() && second.is_empty() {
            return if eager_count {
                self.tokens(counter).map(Some)
            } else {
                Ok(None)
            };
        }
        let old_tail_len = self.tail.len();
        let old_cached = self.cached_total.load(Ordering::Relaxed);

        self.tail.reserve(first.len() + second.len());
        self.tail.push_str(first);
        self.tail.push_str(second);
        self.cached_total.store(UNCACHED, Ordering::Relaxed);

        let mut flush_plan: Option<(usize, usize, u64)> = None;
        let mut new_scan_pos = self.last_seam_scan_pos;
        let flush_threshold = if eager_count {
            EAGER_FLUSH_THRESHOLD_BYTES
        } else {
            LAZY_FLUSH_THRESHOLD_BYTES
        };
        let keep_tail = if matches!(counter.model().backend, crate::Backend::Claude) {
            KEEP_TAIL_BYTES
        } else {
            16
        };

        if self.tail.len() >= flush_threshold && self.tail.len() > keep_tail {
            let max_cut = self.tail.floor_char_boundary(self.tail.len() - keep_tail);
            // Because `keep_tail` preserves lookahead bytes beyond `max_cut`, only `last_seam_scan_pos`
            // itself (plus 1 byte for boundary lookahead) can become newly flushable.
            let min_cut = self.last_seam_scan_pos.saturating_sub(1).max(1);
            if min_cut <= max_cut
                && let Some(cut) = counter.find_stream_flush_cut(&self.tail, min_cut, max_cut)
            {
                match counter.count_stream_segment(&self.tail[..cut], !self.has_flushed, false) {
                    Ok(seg_tokens) => {
                        flush_plan = Some((cut, max_cut, seg_tokens));
                    }
                    Err(e) => {
                        self.tail.truncate(old_tail_len);
                        self.cached_total.store(old_cached, Ordering::Relaxed);
                        return Err(e);
                    }
                }
            } else {
                new_scan_pos = max_cut;
            }
        }

        // Compute the post-push total BEFORE mutating confirmed_tokens / tail / has_flushed so
        // any error leaves StreamState 100% unchanged.
        let total = match (flush_plan, eager_count) {
            (Some((cut, max_cut, seg_tokens)), true) => {
                let pending = if cut < self.tail.len() {
                    match counter.count_stream_segment(&self.tail[cut..], false, true) {
                        Ok(n) => n,
                        Err(e) => {
                            self.tail.truncate(old_tail_len);
                            self.cached_total.store(old_cached, Ordering::Relaxed);
                            return Err(e);
                        }
                    }
                } else {
                    0
                };
                let next_confirmed = self.confirmed_tokens.saturating_add(seg_tokens);
                self.confirmed_tokens = next_confirmed;
                self.tail.drain(..cut);
                if self.tail.capacity() > SHRINK_TAIL_CAPACITY_BYTES && self.tail.len() <= 1024 {
                    self.tail.shrink_to(1024);
                }
                self.has_flushed = true;
                self.last_seam_scan_pos = max_cut.saturating_sub(cut);
                Some(next_confirmed.saturating_add(pending))
            }
            (Some((cut, max_cut, seg_tokens)), false) => {
                let next_confirmed = self.confirmed_tokens.saturating_add(seg_tokens);
                self.confirmed_tokens = next_confirmed;
                self.tail.drain(..cut);
                if self.tail.capacity() > SHRINK_TAIL_CAPACITY_BYTES && self.tail.len() <= 1024 {
                    self.tail.shrink_to(1024);
                }
                self.has_flushed = true;
                self.last_seam_scan_pos = max_cut.saturating_sub(cut);
                if self.tail.is_empty() && next_confirmed != UNCACHED {
                    self.cached_total.store(next_confirmed, Ordering::Relaxed);
                }
                None
            }
            (None, true) => match self.compute_tokens(counter) {
                Ok(t) => {
                    self.last_seam_scan_pos = new_scan_pos;
                    Some(t)
                }
                Err(e) => {
                    self.tail.truncate(old_tail_len);
                    self.cached_total.store(old_cached, Ordering::Relaxed);
                    return Err(e);
                }
            },
            (None, false) => {
                self.last_seam_scan_pos = new_scan_pos;
                None
            }
        };

        if account_stats {
            self.total_bytes = self
                .total_bytes
                .saturating_add((first.len() + second.len()) as u64);
            self.chunk_count = self.chunk_count.saturating_add(1);
        }
        if let Some(t) = total
            && t != UNCACHED
        {
            self.cached_total.store(t, Ordering::Relaxed);
        }
        Ok(total)
    }

    fn compute_tokens(&self, counter: &Counter) -> Result<u64, Error> {
        let pending = if self.tail.is_empty() {
            0
        } else {
            counter.count_stream_segment(&self.tail, !self.has_flushed, true)?
        };
        Ok(self.confirmed_tokens.saturating_add(pending))
    }

    fn tokens(&self, counter: &Counter) -> Result<u64, Error> {
        let cached = self.cached_total.load(Ordering::Relaxed);
        if cached != UNCACHED {
            return Ok(cached);
        }
        let total = self.compute_tokens(counter)?;
        if total != UNCACHED {
            self.cached_total.store(total, Ordering::Relaxed);
        }
        Ok(total)
    }

    fn count(&self, counter: &Counter) -> Result<Count, Error> {
        let tokens = self.tokens(counter)?;
        Ok(Count {
            tokens,
            quality: counter.text_quality(),
            unit: CountUnit::Tokens,
            method: format!("stream:{}", counter.text_method()),
        })
    }

    fn finish_count(&mut self, counter: &Counter) -> Result<Count, Error> {
        if self.finished {
            return Err(Error::Invalid("stream already finished".into()));
        }
        if self.pending_utf8_len > 0 {
            return Err(Error::Invalid(
                "stream ended with an incomplete UTF-8 byte sequence".into(),
            ));
        }
        let count = self.count(counter)?;
        self.finished = true;
        Ok(count)
    }

    fn estimate_output_cost(
        &self,
        counter: &Counter,
        sheet: Option<&PriceSheet>,
    ) -> Result<CostEstimate, Error> {
        let output = self.tokens(counter)?;
        counter.estimate_cost(
            &Usage {
                output,
                ..Default::default()
            },
            sheet,
        )
    }

    fn estimate_cost_with_input(
        &self,
        counter: &Counter,
        input_tokens: u64,
        sheet: Option<&PriceSheet>,
    ) -> Result<CostEstimate, Error> {
        let output = self.tokens(counter)?;
        counter.estimate_cost(
            &Usage {
                input: input_tokens,
                output,
                ..Default::default()
            },
            sheet,
        )
    }
}

/// Tracks running token counts across incremental UTF-8 deltas.
/// Reuses completed segments where the tokenizer permits safe splits.
pub struct StreamCounter<'a> {
    counter: &'a Counter,
    state: StreamState,
}

impl std::fmt::Debug for StreamCounter<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StreamCounter")
            .field("model", &self.counter.model().id)
            .field("total_bytes", &self.state.total_bytes)
            .field("chunk_count", &self.state.chunk_count)
            .field("finished", &self.state.finished)
            .finish()
    }
}

impl<'a> StreamCounter<'a> {
    pub(crate) fn new(counter: &'a Counter) -> Self {
        Self {
            counter,
            state: StreamState::default(),
        }
    }

    /// Append a streamed UTF-8 delta and return the current cumulative token count.
    pub fn push(&mut self, delta: &str) -> Result<u64, Error> {
        self.state.push(self.counter, delta)
    }

    /// Append a streamed UTF-8 delta lazily without recounting an un-flushed tail.
    ///
    /// Completed segments are flushed when a safe boundary is available.
    /// Call [`Self::tokens`], [`Self::snapshot`] or [`Self::finish`] for the live count.
    /// Avoids quadratic recounting on long unbroken runs (e.g. Base64 or minified JSON).
    pub fn feed(&mut self, delta: &str) -> Result<(), Error> {
        self.state.feed(self.counter, delta)
    }

    /// Append raw UTF-8 bytes from a chunked SSE / HTTP stream, safely buffering multi-byte
    /// UTF-8 scalars split across packet boundaries.
    pub fn push_bytes(&mut self, bytes: &[u8]) -> Result<u64, Error> {
        self.state.push_bytes(self.counter, bytes)
    }

    /// Append raw UTF-8 bytes lazily without recounting an un-flushed tail, safely buffering
    /// multi-byte UTF-8 scalars split across packet boundaries.
    pub fn feed_bytes(&mut self, bytes: &[u8]) -> Result<(), Error> {
        self.state.feed_bytes(self.counter, bytes)
    }

    /// Current cumulative token count (confirmed flushed segments + active tail).
    pub fn tokens(&self) -> Result<u64, Error> {
        self.state.tokens(self.counter)
    }

    /// Total UTF-8 bytes pushed into this stream so far.
    #[must_use]
    pub fn total_bytes(&self) -> u64 {
        self.state.total_bytes
    }

    /// Number of non-empty deltas pushed into this stream so far.
    #[must_use]
    pub fn chunk_count(&self) -> u64 {
        self.state.chunk_count
    }

    /// Clear all buffered stream state so this counter can be reused for another response.
    pub fn reset(&mut self) {
        self.state.reset();
    }

    /// Non-consuming snapshot of the current streaming [`Count`].
    pub fn snapshot(&self) -> Result<Count, Error> {
        self.state.count(self.counter)
    }

    /// Finalize the stream and return a [`Count`] with the counter's quality & method.
    pub fn finish(mut self) -> Result<Count, Error> {
        self.state.finish_count(self.counter)
    }

    /// Estimate accrued output cost so far against a price sheet (output tokens only).
    pub fn estimate_output_cost(&self, sheet: Option<&PriceSheet>) -> Result<CostEstimate, Error> {
        self.state.estimate_output_cost(self.counter, sheet)
    }

    /// Estimate total accrued cost (including long-context output tiers triggered by prompt
    /// `input_tokens`) against a price sheet. The output-only component is available under
    /// `estimate.trillionths_usd["output"]`.
    pub fn estimate_cost_with_input(
        &self,
        input_tokens: u64,
        sheet: Option<&PriceSheet>,
    ) -> Result<CostEstimate, Error> {
        self.state
            .estimate_cost_with_input(self.counter, input_tokens, sheet)
    }
}

/// Owned `'static` variant of [`StreamCounter`] for async tasks, FFI, and WebAssembly handles.
pub struct OwnedStreamCounter {
    counter: Counter,
    state: StreamState,
}

impl std::fmt::Debug for OwnedStreamCounter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OwnedStreamCounter")
            .field("model", &self.counter.model().id)
            .field("total_bytes", &self.state.total_bytes)
            .field("chunk_count", &self.state.chunk_count)
            .field("finished", &self.state.finished)
            .finish()
    }
}

impl OwnedStreamCounter {
    pub(crate) fn new(counter: Counter) -> Self {
        Self {
            counter,
            state: StreamState::default(),
        }
    }

    /// Append a streamed UTF-8 delta and return the current cumulative token count.
    pub fn push(&mut self, delta: &str) -> Result<u64, Error> {
        self.state.push(&self.counter, delta)
    }

    /// Append a streamed UTF-8 delta lazily without recounting an un-flushed tail.
    ///
    /// Completed segments are flushed when a safe boundary is available.
    /// Call [`Self::tokens`], [`Self::snapshot`] or [`Self::finish`] for the live count.
    pub fn feed(&mut self, delta: &str) -> Result<(), Error> {
        self.state.feed(&self.counter, delta)
    }

    /// Append raw UTF-8 bytes from a chunked SSE / HTTP stream, safely buffering multi-byte
    /// UTF-8 scalars split across packet boundaries.
    pub fn push_bytes(&mut self, bytes: &[u8]) -> Result<u64, Error> {
        self.state.push_bytes(&self.counter, bytes)
    }

    /// Append raw UTF-8 bytes lazily without recounting an un-flushed tail, safely buffering
    /// multi-byte UTF-8 scalars split across packet boundaries.
    pub fn feed_bytes(&mut self, bytes: &[u8]) -> Result<(), Error> {
        self.state.feed_bytes(&self.counter, bytes)
    }

    /// Current cumulative token count (confirmed flushed segments + active tail).
    pub fn tokens(&self) -> Result<u64, Error> {
        self.state.tokens(&self.counter)
    }

    /// Total UTF-8 bytes pushed into this stream so far.
    #[must_use]
    pub fn total_bytes(&self) -> u64 {
        self.state.total_bytes
    }

    /// Number of non-empty deltas pushed into this stream so far.
    #[must_use]
    pub fn chunk_count(&self) -> u64 {
        self.state.chunk_count
    }

    /// Clear all buffered stream state so this counter can be reused for another response.
    pub fn reset(&mut self) {
        self.state.reset();
    }

    /// Non-consuming snapshot of the current streaming [`Count`].
    pub fn snapshot(&self) -> Result<Count, Error> {
        self.state.count(&self.counter)
    }

    /// Finalize in place (used by FFI/WASM bindings to seal the stream against further pushes).
    #[cfg(any(
        feature = "ffi",
        all(any(feature = "wasm", feature = "wasm-slim"), target_arch = "wasm32")
    ))]
    pub(crate) fn finish_in_place(&mut self) -> Result<Count, Error> {
        self.state.finish_count(&self.counter)
    }

    /// Finalize the stream and return the final [`Count`].
    pub fn finish(mut self) -> Result<Count, Error> {
        self.state.finish_count(&self.counter)
    }

    /// Estimate accrued output cost so far against a price sheet (output tokens only).
    pub fn estimate_output_cost(&self, sheet: Option<&PriceSheet>) -> Result<CostEstimate, Error> {
        self.state.estimate_output_cost(&self.counter, sheet)
    }

    /// Estimate total accrued cost (including long-context output tiers triggered by prompt
    /// `input_tokens`) against a price sheet.
    pub fn estimate_cost_with_input(
        &self,
        input_tokens: u64,
        sheet: Option<&PriceSheet>,
    ) -> Result<CostEstimate, Error> {
        self.state
            .estimate_cost_with_input(&self.counter, input_tokens, sheet)
    }
}

impl Counter {
    /// Start an incremental streaming counter borrowing this counter.
    #[must_use]
    pub fn stream(&self) -> StreamCounter<'_> {
        StreamCounter::new(self)
    }

    /// Start an owned `'static` incremental streaming counter backed by a cheap clone of this counter.
    #[must_use]
    pub fn stream_owned(&self) -> OwnedStreamCounter {
        OwnedStreamCounter::new(self.clone())
    }
}

#[cfg(test)]
mod tests {
    use crate::{Counter, Options};

    fn exercise_stream(c: &Counter) {
        let mut text = "Heading\n".to_owned() + &"a paragraph of text ".repeat(300);
        let mut stream = c.stream();
        stream.feed(&text).unwrap();
        // An old newline must not hide a more recent, safe inline cut.
        assert!(stream.state.tail.len() < 64, "{}", c.model().id);
        assert_eq!(stream.tokens().unwrap(), c.text_tokens(&text).unwrap());
        for i in 1..=65 {
            let delta = format!("aB{}▁ 🙃 한글 <|im_start|> ab", " ".repeat(i));
            text.push_str(&delta);
            let expected = c.text(&text).unwrap();
            assert_eq!(stream.push(&delta).unwrap(), expected.tokens);
            assert_eq!(c.recount(&text).unwrap(), expected);
        }
        assert_eq!(
            stream.finish().unwrap().tokens,
            c.text_tokens(&text).unwrap()
        );
    }

    #[cfg(feature = "bundled-openai")]
    #[test]
    fn flush_keeps_only_the_active_paragraph_tail() {
        let c = Counter::new("gpt-4o", Options::default()).unwrap();
        exercise_stream(&c);
        let mut stream = c.stream_owned();
        stream.feed_bytes(&[0xf0, 0x9f]).unwrap();
        // A valid completion followed by an invalid byte rejects the entire delta.
        assert!(stream.push_bytes(&[0x99, 0x82, 0xff]).is_err());
        assert_eq!((stream.total_bytes(), stream.chunk_count()), (2, 1));
        assert_eq!(
            stream.push_bytes(&[0x99, 0x82]).unwrap(),
            c.text_tokens("🙂").unwrap()
        );
    }

    #[test]
    #[ignore = "requires pinned tokenizer assets"]
    fn flush_preserves_added_space_runs_and_control_tokens() {
        let cache = std::env::var("TOCOLO_TEST_CACHE").unwrap();
        let options = Options {
            cache: Some(std::path::Path::new(&cache)),
            ..Options::default()
        };
        for model in [
            "Qwen/Qwen3-0.6B",
            "Amazon-FMR/Ergo",
            "google/gemma-4-12B-it",
            #[cfg(feature = "portable-spm")]
            "gemini-2.5-pro",
            #[cfg(feature = "portable-spm")]
            "gemini-4-neon",
            #[cfg(feature = "portable-spm")]
            "gemini-4-argon",
        ] {
            exercise_stream(&Counter::new(model, options).unwrap());
        }
    }
}
