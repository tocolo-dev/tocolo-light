//! Incremental streaming token counter for live assistant output chunks (SSE deltas).
//!
//! Runs in amortized `O(N)` total work on engines with proven zero-crossing flush seams
//! (`o200k`/`cl100k`, HF ByteLevel/Metaspace BPE, WordPiece, SentencePiece BPE, Claude,
//! HF Unigram). Engines without flush seams (or long seam-free runs) retain the tail
//! buffer and recount it on each push (`O(N²)` worst case).
use crate::{CostEstimate, Count, Counter, Error, PriceSheet, Usage};

/// Flush threshold for the boundary-preserving tail buffer.
const FLUSH_THRESHOLD_BYTES: usize = 512;
const KEEP_TAIL_BYTES: usize = 64;

#[derive(Default)]
struct StreamState {
    confirmed_tokens: u64,
    tail: String,
    cached_total: Option<u64>,
    total_bytes: u64,
    chunk_count: u64,
    has_flushed: bool,
    last_seam_scan_pos: usize,
    pending_utf8: [u8; 4],
    pending_utf8_len: u8,
    finished: bool,
}

impl StreamState {
    fn reset(&mut self) {
        self.confirmed_tokens = 0;
        if self.tail.capacity() > 4096 {
            self.tail = String::new();
        } else {
            self.tail.clear();
        }
        self.cached_total = Some(0);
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
        self.push_parts_inner(counter, delta, "", true)
    }

    fn push_bytes(&mut self, counter: &Counter, bytes: &[u8]) -> Result<u64, Error> {
        if self.finished {
            return Err(Error::Invalid("stream already finished".into()));
        }
        if bytes.is_empty() {
            return self.tokens(counter);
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
                let total = self.tokens(counter)?;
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
            self.tokens(counter)?
        } else {
            match self.push_parts_inner(counter, lead, valid_str, false) {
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
    ) -> Result<u64, Error> {
        if first.is_empty() && second.is_empty() {
            return self.tokens(counter);
        }
        let old_tail_len = self.tail.len();
        let old_cached = self.cached_total;

        self.tail.reserve(first.len() + second.len());
        self.tail.push_str(first);
        self.tail.push_str(second);
        self.cached_total = None;

        let mut flush_plan: Option<(usize, u64)> = None;
        let mut new_scan_pos = self.last_seam_scan_pos;

        if self.tail.len() >= FLUSH_THRESHOLD_BYTES && self.tail.len() > KEEP_TAIL_BYTES {
            let max_cut = self
                .tail
                .floor_char_boundary(self.tail.len() - KEEP_TAIL_BYTES);
            let min_cut = self.last_seam_scan_pos.saturating_sub(64).max(1);
            if let Some(cut) = counter.find_stream_flush_cut(&self.tail, min_cut, max_cut) {
                match counter.count_stream_segment(&self.tail[..cut], !self.has_flushed, false) {
                    Ok(seg_tokens) => {
                        flush_plan = Some((cut, seg_tokens));
                    }
                    Err(e) => {
                        self.tail.truncate(old_tail_len);
                        self.cached_total = old_cached;
                        return Err(e);
                    }
                }
            } else {
                new_scan_pos = max_cut;
            }
        }

        // Compute the post-push total BEFORE mutating confirmed_tokens / tail / has_flushed so
        // any error leaves StreamState 100% unchanged.
        let total = match flush_plan {
            Some((cut, seg_tokens)) => {
                let pending = if cut < self.tail.len() {
                    match counter.count_stream_segment(&self.tail[cut..], false, true) {
                        Ok(n) => n,
                        Err(e) => {
                            self.tail.truncate(old_tail_len);
                            self.cached_total = old_cached;
                            return Err(e);
                        }
                    }
                } else {
                    0
                };
                let next_confirmed = self.confirmed_tokens.saturating_add(seg_tokens);
                self.confirmed_tokens = next_confirmed;
                self.tail.drain(..cut);
                self.has_flushed = true;
                self.last_seam_scan_pos = 0;
                next_confirmed.saturating_add(pending)
            }
            None => match self.compute_tokens(counter) {
                Ok(t) => {
                    self.last_seam_scan_pos = new_scan_pos;
                    t
                }
                Err(e) => {
                    self.tail.truncate(old_tail_len);
                    self.cached_total = old_cached;
                    return Err(e);
                }
            },
        };

        if account_stats {
            self.total_bytes = self
                .total_bytes
                .saturating_add((first.len() + second.len()) as u64);
            self.chunk_count = self.chunk_count.saturating_add(1);
        }
        self.cached_total = Some(total);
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
        if let Some(total) = self.cached_total {
            return Ok(total);
        }
        self.compute_tokens(counter)
    }

    fn count(&self, counter: &Counter) -> Result<Count, Error> {
        let tokens = self.tokens(counter)?;
        Ok(Count {
            tokens,
            quality: counter.text_quality(),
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

/// Tracks running token counts across incremental UTF-8 deltas without
/// re-tokenizing the entire prefix on every chunk.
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

    /// Append raw UTF-8 bytes from a chunked SSE / HTTP stream, safely buffering multi-byte
    /// UTF-8 scalars split across packet boundaries.
    pub fn push_bytes(&mut self, bytes: &[u8]) -> Result<u64, Error> {
        self.state.push_bytes(self.counter, bytes)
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

    /// Append raw UTF-8 bytes from a chunked SSE / HTTP stream, safely buffering multi-byte
    /// UTF-8 scalars split across packet boundaries.
    pub fn push_bytes(&mut self, bytes: &[u8]) -> Result<u64, Error> {
        self.state.push_bytes(&self.counter, bytes)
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
