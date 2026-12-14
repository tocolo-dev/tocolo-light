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
const EAGER_FLUSH_THRESHOLD_BYTES: usize = 10;
const LAZY_FLUSH_THRESHOLD_BYTES: usize = 2_048;
const KEEP_TAIL_BYTES: usize = 64;
const SHRINK_TAIL_CAPACITY_BYTES: usize = 65_536;
const UNCACHED: u64 = u64::MAX;

/// True when `count_stream_segment(tail, is_first, true)` is guaranteed equal to
/// `count_stream_segment(tail, is_first, false)` (either engine is `is_last`-insensitive, or
/// Claude's tail ends on printable non-whitespace ASCII where no frame tail/newline applies).
#[inline]
fn stream_tail_last_insensitive(counter: &Counter, tail: &str) -> bool {
    !counter.stream_is_last_sensitive()
        || tail
            .as_bytes()
            .last()
            .is_some_and(|&b| (0x21..=0x7e).contains(&b))
}

struct StreamState {
    confirmed_tokens: u64,
    tail: String,
    /// Read cursor into `tail`: `&tail[tail_start..]` is the active unflushed suffix,
    /// avoiding per-flush `String::drain` memmoves until compaction is amortized.
    tail_start: usize,
    cached_total: AtomicU64,
    total_bytes: u64,
    chunk_count: u64,
    has_flushed: bool,
    last_seam_scan_pos: usize,
    /// Exact count of `&active_tail()[..last_counted_len]` from the previous eager `push()`,
    /// reused in O(1) when a flush cuts directly at `last_counted_len` on `!is_last`-sensitive engines.
    last_counted_len: usize,
    last_counted_tokens: u64,
    kimi: crate::backends::ranked::KimiStreamState,
    pending_utf8: [u8; 4],
    pending_utf8_len: u8,
    finished: bool,
}

impl Default for StreamState {
    fn default() -> Self {
        Self {
            confirmed_tokens: 0,
            tail: String::new(),
            tail_start: 0,
            cached_total: AtomicU64::new(0),
            total_bytes: 0,
            chunk_count: 0,
            has_flushed: false,
            last_seam_scan_pos: 0,
            last_counted_len: 0,
            last_counted_tokens: 0,
            kimi: crate::backends::ranked::KimiStreamState::default(),
            pending_utf8: [0u8; 4],
            pending_utf8_len: 0,
            finished: false,
        }
    }
}

/// Clamp `max_cut` so `last_seam_scan_pos` never advances past a pending `\n + spaces`
/// suffix whose indented-newline seam requires a future non-space byte to confirm.
#[inline]
fn clamp_pending_indent_scan(active: &[u8], max_cut: usize) -> usize {
    if active.ends_with(b" ") {
        let mut s = active.len();
        while s > 0 && active[s - 1] == b' ' {
            s -= 1;
        }
        if s > 0 && active[s - 1] == b'\n' && s < max_cut {
            return s;
        }
    }
    max_cut
}

impl StreamState {
    #[inline]
    fn active_tail(&self) -> &str {
        &self.tail[self.tail_start..]
    }

    #[inline]
    fn active_tail_len(&self) -> usize {
        self.tail.len() - self.tail_start
    }

    #[inline]
    fn advance_tail(&mut self, n: usize) {
        self.tail_start += n;
        if self.tail_start == self.tail.len() {
            self.tail.clear();
            self.tail_start = 0;
        } else if self.tail_start >= 1024 && self.tail_start * 2 >= self.tail.len() {
            self.tail.drain(..self.tail_start);
            self.tail_start = 0;
        }
        if self.tail.capacity() > SHRINK_TAIL_CAPACITY_BYTES && self.active_tail_len() <= 1024 {
            if self.tail_start > 0 {
                self.tail.drain(..self.tail_start);
                self.tail_start = 0;
            }
            self.tail.shrink_to(1024);
        }
    }

    fn reset(&mut self) {
        self.confirmed_tokens = 0;
        if self.tail.capacity() > 4096 {
            self.tail = String::new();
        } else {
            self.tail.clear();
        }
        self.tail_start = 0;
        self.cached_total.store(0, Ordering::Relaxed);
        self.total_bytes = 0;
        self.chunk_count = 0;
        self.has_flushed = false;
        self.last_seam_scan_pos = 0;
        self.last_counted_len = 0;
        self.last_counted_tokens = 0;
        self.kimi = crate::backends::ranked::KimiStreamState::default();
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
        let old_cached = if eager_count {
            UNCACHED
        } else {
            self.cached_total.swap(UNCACHED, Ordering::Relaxed)
        };

        self.tail.reserve(first.len() + second.len());
        if !first.is_empty() {
            self.tail.push_str(first);
        }
        if !second.is_empty() {
            self.tail.push_str(second);
        }

        let mut flush_plan: Option<(usize, usize, usize, u64)> = None;
        let mut new_scan_pos = self.last_seam_scan_pos;
        let is_kimi = counter.is_kimi();
        let mut kimi_next = self.kimi;

        // For Kimi, flush any completed 400k-scalar window or 25k-scalar run hard resets first
        // (CoreBPE ordinary counting is infallible so state stays exact across arbitrary lengths).
        if is_kimi && self.kimi.may_hard_split(self.active_tail_len()) {
            while self.kimi.may_hard_split(self.active_tail_len())
                && let (Some(cut), next_state) = self.kimi.step_chunk(self.active_tail())
            {
                let seg_tokens = counter.count_kimi_ordinary(&self.active_tail()[..cut]);
                self.confirmed_tokens = self.confirmed_tokens.saturating_add(seg_tokens);
                self.advance_tail(cut);
                self.has_flushed = true;
                self.kimi = next_state;
                self.last_seam_scan_pos = 0;
                self.last_counted_len = 0;
                new_scan_pos = 0;
            }
            kimi_next = self.kimi;
        }

        let flush_threshold = if eager_count {
            EAGER_FLUSH_THRESHOLD_BYTES
        } else {
            LAZY_FLUSH_THRESHOLD_BYTES
        };

        // On Kimi, only seam-flush when well clear (>= 64 B) of a 400k window or 25k run reset.
        let active_len = self.active_tail_len();
        let seam_allowed = !is_kimi || self.kimi.safe_for_seam(active_len, 64);

        if seam_allowed && active_len >= flush_threshold {
            let active = self.active_tail();
            let base_keep_tail = if matches!(counter.model().backend, crate::Backend::Claude) {
                // Claude only needs 16B lookahead when `<antml:` could start in the active tail;
                // on lazy `feed` (`512B` threshold), keep 64B unconditionally to avoid per-chunk scans.
                if eager_count {
                    if memchr::memchr(b'<', active.as_bytes()).is_some() {
                        16
                    } else {
                        3
                    }
                } else {
                    KEEP_TAIL_BYTES
                }
            } else if eager_count {
                3
            } else {
                16
            };
            let keep_tail = base_keep_tail.max(counter.stream_blocking_tail_margin());
            if active_len > keep_tail {
                let max_cut = active.floor_char_boundary(active_len - keep_tail);
                let scan_floor = clamp_pending_indent_scan(active.as_bytes(), max_cut);
                // Because `keep_tail` preserves lookahead bytes beyond `max_cut`, only `last_seam_scan_pos`
                // itself (plus 1 byte for boundary lookahead) can become newly flushable.
                let min_cut = self.last_seam_scan_pos.saturating_sub(1).max(1);
                if min_cut <= max_cut
                    && let Some((cut, skip)) =
                        counter.find_stream_flush_cut_with_skip(active, min_cut, max_cut)
                {
                    let res = if is_kimi {
                        let (hard, next_state) = self.kimi.step_chunk(&active[..cut]);
                        debug_assert!(hard.is_none());
                        kimi_next = next_state;
                        Ok(counter.count_kimi_ordinary(&active[..cut]))
                    } else if cut == self.last_counted_len && cut > 0 {
                        debug_assert_eq!(
                            counter
                                .count_stream_segment(&active[..cut], !self.has_flushed, false)
                                .ok(),
                            Some(self.last_counted_tokens)
                        );
                        Ok(self.last_counted_tokens)
                    } else {
                        counter.count_stream_segment(&active[..cut], !self.has_flushed, false)
                    };
                    match res {
                        Ok(seg_tokens) => {
                            flush_plan = Some((cut, skip, scan_floor, seg_tokens));
                        }
                        Err(e) => {
                            self.tail.truncate(old_tail_len);
                            if !eager_count {
                                self.cached_total.store(old_cached, Ordering::Relaxed);
                            }
                            return Err(e);
                        }
                    }
                } else {
                    new_scan_pos = scan_floor;
                }
            }
        }

        // Compute the post-push total BEFORE mutating confirmed_tokens / tail / has_flushed so
        // any error leaves StreamState 100% unchanged.
        let total = match (flush_plan, eager_count) {
            (Some((cut, skip, scan_floor, seg_tokens)), true) => {
                let drain_end = cut + skip;
                let active = self.active_tail();
                let pending = if drain_end < active.len() {
                    let res = if is_kimi {
                        Ok(counter.count_kimi_tail(&active[drain_end..], kimi_next))
                    } else {
                        counter.count_stream_segment(&active[drain_end..], false, true)
                    };
                    match res {
                        Ok(n) => n,
                        Err(e) => {
                            self.tail.truncate(old_tail_len);
                            return Err(e);
                        }
                    }
                } else {
                    0
                };
                let next_confirmed = self.confirmed_tokens.saturating_add(seg_tokens);
                self.confirmed_tokens = next_confirmed;
                self.advance_tail(drain_end);
                self.has_flushed = true;
                self.kimi = kimi_next;
                self.last_seam_scan_pos = scan_floor.saturating_sub(drain_end);
                if !is_kimi && stream_tail_last_insensitive(counter, self.active_tail()) {
                    self.last_counted_len = self.active_tail_len();
                    self.last_counted_tokens = pending;
                } else {
                    self.last_counted_len = 0;
                }
                Some(next_confirmed.saturating_add(pending))
            }
            (Some((cut, skip, scan_floor, seg_tokens)), false) => {
                let drain_end = cut + skip;
                let next_confirmed = self.confirmed_tokens.saturating_add(seg_tokens);
                self.confirmed_tokens = next_confirmed;
                self.advance_tail(drain_end);
                self.has_flushed = true;
                self.kimi = kimi_next;
                self.last_seam_scan_pos = scan_floor.saturating_sub(drain_end);
                self.last_counted_len = 0;
                if self.active_tail_len() == 0 && next_confirmed != UNCACHED {
                    self.cached_total.store(next_confirmed, Ordering::Relaxed);
                }
                None
            }
            (None, true) => match self.compute_tokens(counter) {
                Ok(t) => {
                    self.last_seam_scan_pos = new_scan_pos;
                    if !is_kimi && stream_tail_last_insensitive(counter, self.active_tail()) {
                        self.last_counted_len = self.active_tail_len();
                        self.last_counted_tokens = t.saturating_sub(self.confirmed_tokens);
                    } else {
                        self.last_counted_len = 0;
                    }
                    Some(t)
                }
                Err(e) => {
                    self.tail.truncate(old_tail_len);
                    return Err(e);
                }
            },
            (None, false) => {
                self.last_seam_scan_pos = new_scan_pos;
                self.last_counted_len = 0;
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
        let active = self.active_tail();
        let pending = if active.is_empty() {
            0
        } else if counter.is_kimi() {
            counter.count_kimi_tail(active, self.kimi)
        } else {
            counter.count_stream_segment(active, !self.has_flushed, true)?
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
        assert!(stream.state.active_tail_len() < 64, "{}", c.model().id);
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

    fn exercise_multiline_stream(c: &Counter) {
        let mut text = "Heading\n".to_owned() + &"    a paragraph of text\n".repeat(150);
        let mut stream = c.stream();
        stream.feed(&text).unwrap();
        assert!(stream.state.active_tail_len() < 128, "{}", c.model().id);
        assert_eq!(stream.tokens().unwrap(), c.text_tokens(&text).unwrap());
        for i in 1..=40 {
            let delta = format!("aB{}▁ 🙃 한글\n    next line {i}\n", " ".repeat(i % 8));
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

    fn assert_stream_exact_and_bounded(c: &Counter, text: &str, max_tail: usize) {
        let exact = c.text_tokens(text).unwrap();
        for step in [1usize, 3, 7, 19] {
            let mut sc_push = c.stream();
            let mut sc_feed = c.stream();
            let mut peak_tail = 0usize;
            let mut pos = 0usize;
            while pos < text.len() {
                let end = text.ceil_char_boundary((pos + step).min(text.len()));
                let delta = &text[pos..end];
                let running = sc_push.push(delta).unwrap();
                assert_eq!(
                    running,
                    c.text_tokens(&text[..end]).unwrap(),
                    "running push mismatch at step={step} end={end} ({})",
                    c.model().id
                );
                peak_tail = peak_tail.max(sc_push.state.active_tail_len());
                sc_feed.feed(delta).unwrap();
                pos = end;
            }
            assert_eq!(
                sc_push.finish().unwrap().tokens,
                exact,
                "push finish mismatch at step={step} ({})",
                c.model().id
            );
            assert_eq!(
                sc_feed.finish().unwrap().tokens,
                exact,
                "feed finish mismatch at step={step} ({})",
                c.model().id
            );
            if step == 19 {
                assert!(
                    peak_tail <= max_tail,
                    "tail failed to flush (peak={peak_tail} > {max_tail}) for {}",
                    c.model().id
                );
            }
        }
    }

    #[test]
    fn runtime_blocking_and_indented_stream_seams_stay_exact_and_bounded() {
        use crate::CustomFormat;

        // 1. WordPiece with raw lstrip `<mask>` + normalized `<unk>` (MPNet-style).
        let wp_json = serde_json::json!({
            "normalizer": {"type": "BertNormalizer", "clean_text": true, "handle_chinese_chars": true, "lowercase": true},
            "pre_tokenizer": {"type": "BertPreTokenizer"},
            "added_tokens": [
                {"id": 10, "content": "<mask>", "lstrip": true, "rstrip": false, "single_word": false, "normalized": false, "special": true},
                {"id": 11, "content": "<unk>", "lstrip": false, "rstrip": false, "single_word": false, "normalized": true, "special": true}
            ],
            "model": {"type": "WordPiece", "vocab": {"[UNK]": 0, "hello": 1, "world": 2, "foo": 3, "##bar": 4, "cafe": 5}}
        });
        let wp = Counter::from_tokenizer_bytes(
            "mpnet-test",
            CustomFormat::HuggingFaceJson,
            &serde_json::to_vec(&wp_json).unwrap(),
        )
        .unwrap();
        let wp_text = format!(
            "hello   <mask>   world <UNK> Café {}",
            "hello world foobar ".repeat(40)
        );
        assert_stream_exact_and_bounded(&wp, &wp_text, 128);

        // Helper building a complete 256-byte GPT-2 ByteLevel vocab plus extra merged tokens.
        fn gpt2_byte_vocab(extra: &[&str]) -> serde_json::Map<String, serde_json::Value> {
            let mut map = serde_json::Map::new();
            let mut extra_cp = 0u32;
            let mut next_id = 0u32;
            for b in 0u32..256 {
                let ch = if (33..=126).contains(&b)
                    || (161..=172).contains(&b)
                    || (174..=255).contains(&b)
                {
                    char::from_u32(b).unwrap()
                } else {
                    let c = char::from_u32(256 + extra_cp).unwrap();
                    extra_cp += 1;
                    c
                };
                map.insert(ch.to_string(), serde_json::json!(next_id));
                next_id += 1;
            }
            for tok in extra {
                map.insert((*tok).to_owned(), serde_json::json!(next_id));
                next_id += 1;
            }
            map
        }

        // 2. Gpt2ByteLevel BPE with `[MASK]` (lstrip) + pure multi-space runs (Granite-small-style).
        let gpt2_json = serde_json::json!({
            "normalizer": {"type": "NFC"},
            "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true},
            "added_tokens": [
                {"id": 300, "content": "[MASK]", "lstrip": true, "rstrip": false, "single_word": false, "normalized": false, "special": true},
                {"id": 301, "content": "    ", "lstrip": false, "rstrip": false, "single_word": false, "normalized": true, "special": false}
            ],
            "model": {
                "type": "BPE",
                "vocab": gpt2_byte_vocab(&["le", "let", "Ġlet", "fo", "foo", "Ġfoo"]),
                "merges": ["l e", "le t", "Ġ let", "f o", "fo o", "Ġ foo"]
            }
        });
        let gpt2 = Counter::from_tokenizer_bytes(
            "gpt2-mask-test",
            CustomFormat::HuggingFaceJson,
            &serde_json::to_vec(&gpt2_json).unwrap(),
        )
        .unwrap();
        let gpt2_text = format!(
            "    let foo [MASK]\n{}",
            "    let foo = bar;\n    let bar = foo;\n".repeat(20)
        );
        assert_stream_exact_and_bounded(&gpt2, &gpt2_text, 128);

        // 2b. LineEndsThenNfc (OpenEmbed-4B-style) + RetrievalUnescape (Nemotron-3.5-Embed-style).
        let o200k_pretok = serde_json::json!({
            "type": "Sequence",
            "pretokenizers": [
                {
                    "type": "Split",
                    "pattern": {"Regex": "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"},
                    "behavior": "Isolated",
                    "invert": false
                },
                {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false}
            ]
        });
        let open_embed_json = serde_json::json!({
            "normalizer": {
                "type": "Sequence",
                "normalizers": [
                    {"type": "Replace", "pattern": {"Regex": "\\n$"}, "content": ""},
                    {"type": "NFC"}
                ]
            },
            "pre_tokenizer": o200k_pretok,
            "added_tokens": [],
            "model": {
                "type": "BPE",
                "vocab": gpt2_byte_vocab(&["le", "let", "Ġlet", "fo", "foo", "Ġfoo"]),
                "merges": ["l e", "le t", "Ġ let", "f o", "fo o", "Ġ foo"]
            }
        });
        let open_embed = Counter::from_tokenizer_bytes(
            "open-embed-test",
            CustomFormat::HuggingFaceJson,
            &serde_json::to_vec(&open_embed_json).unwrap(),
        )
        .unwrap();
        let open_embed_text = format!(
            "let foo\n\n{}\n\n\n",
            "  let foo = bar, foo;\n\n".repeat(20)
        );
        assert_stream_exact_and_bounded(&open_embed, &open_embed_text, 128);

        let retrieval_json = serde_json::json!({
            "normalizer": {
                "type": "Sequence",
                "normalizers": [
                    {"type": "Replace", "pattern": {"String": "[\u{200c}"}, "content": "["},
                    {"type": "Replace", "pattern": {"String": "<\u{200c}"}, "content": "<"}
                ]
            },
            "pre_tokenizer": o200k_pretok,
            "added_tokens": [],
            "model": {
                "type": "BPE",
                "vocab": gpt2_byte_vocab(&["le", "let", "Ġlet", "fo", "foo", "Ġfoo"]),
                "merges": ["l e", "le t", "Ġ let", "f o", "fo o", "Ġ foo"]
            }
        });
        let retrieval = Counter::from_tokenizer_bytes(
            "retrieval-unescape-test",
            CustomFormat::HuggingFaceJson,
            &serde_json::to_vec(&retrieval_json).unwrap(),
        )
        .unwrap();
        let retrieval_text = format!(
            "[\u{200c}let <\u{200c}foo\n{}",
            "  let foo = [\u{200c}bar];\n".repeat(20)
        );
        assert_stream_exact_and_bounded(&retrieval, &retrieval_text, 128);

        // Synthetic HfBpe with space/quote-bearing raw added tokens (MiniMax/pplx/Midm pattern):
        // single-line prose must flush via local-window inline seams without ever splitting markers.
        let inline_raw_json = serde_json::json!({
            "normalizer": null,
            "pre_tokenizer": o200k_pretok,
            "added_tokens": [
                {"id": 900, "content": "]<]start of speech[>[", "lstrip": false, "rstrip": false, "single_word": false, "normalized": false, "special": true},
                {"id": 901, "content": "[Q] ", "lstrip": false, "rstrip": false, "single_word": false, "normalized": false, "special": true},
                {"id": 902, "content": "</tfoot>\"", "lstrip": false, "rstrip": false, "single_word": false, "normalized": false, "special": true}
            ],
            "model": {
                "type": "BPE",
                "vocab": gpt2_byte_vocab(&["le", "let", "Ġlet", "fo", "foo", "Ġfoo"]),
                "merges": ["l e", "le t", "Ġ let", "f o", "fo o", "Ġ foo"]
            }
        });
        let inline_raw = Counter::from_tokenizer_bytes(
            "inline-raw-test",
            CustomFormat::HuggingFaceJson,
            &serde_json::to_vec(&inline_raw_json).unwrap(),
        )
        .unwrap();
        let inline_raw_text = format!(
            "{} ]<]start of speech[>[ {} [Q] {} </tfoot>\" {}",
            "let foo bar, let foo; ".repeat(6),
            "let foo bar, let foo; ".repeat(6),
            "let foo bar, let foo; ".repeat(6),
            "let foo bar, let foo; ".repeat(6),
        );
        assert_stream_exact_and_bounded(&inline_raw, &inline_raw_text, 96);

        // 3. MetaspaceBpe with Prepend("▁") + Replace(" ", "▁") + rstrip `</s>` (Phi-3.5-style).
        let phi_json = serde_json::json!({
            "normalizer": {
                "type": "Sequence",
                "normalizers": [
                    {"type": "Prepend", "prepend": "▁"},
                    {"type": "Replace", "pattern": {"String": " "}, "content": "▁"}
                ]
            },
            "pre_tokenizer": null,
            "added_tokens": [
                {"id": 2, "content": "</s>", "lstrip": false, "rstrip": true, "single_word": false, "normalized": false, "special": true}
            ],
            "model": {
                "type": "BPE",
                "unk_token": "<unk>",
                "byte_fallback": false,
                "vocab": {
                    "<unk>": 0, "▁": 1, "</s>": 2, "\n": 3, "a": 4, "b": 5, "e": 6, "f": 7, "l": 8, "o": 9, "r": 10, "t": 11,
                    "▁let": 12, "le": 13, "let": 14, "▁foo": 15, "fo": 16, "foo": 17, "▁▁": 18
                },
                "merges": ["l e", "le t", "▁ let", "f o", "fo o", "▁ foo", "▁ ▁"]
            }
        });
        let phi = Counter::from_tokenizer_bytes(
            "phi-rstrip-test",
            CustomFormat::HuggingFaceJson,
            &serde_json::to_vec(&phi_json).unwrap(),
        )
        .unwrap();
        let phi_text = format!(
            "let foo</s>   \n{}",
            "  let foo bar\n  foo let bar\n".repeat(25)
        );
        assert_stream_exact_and_bounded(&phi, &phi_text, 128);

        // 4. Claude (modern + legacy), GrokUnicode, and NovaDigits with indented JSON,
        // `<antml:` tags, emoji/keycaps/box-drawing, and embedded digits.
        for (id, sample) in [
            (
                "claude-fable-5-2",
                format!(
                    "{{\n  \"tag\": \"<antml:item>\",\n  \"split\": \"<antml:\nnext\",\n{}\n}}   \n\n",
                    "  \"key\": \"hello world, foo bar\",\n".repeat(25)
                ),
            ),
            (
                "claude-haiku-4-5",
                format!(
                    "{{\n  \"tag\": \"<antml:item>\",\n  \"code\": \"fn main() {{ let x = 1; }}\",\n{}\n}}   \n\n",
                    "    let val = foo(bar, 123);\n".repeat(30)
                ),
            ),
            #[cfg(feature = "bundled-openai")]
            (
                "grok-4.5",
                format!(
                    "Header 1️⃣ 𝐀𝐁 ┌─┐\n{}\nTail 👨‍👩‍👧‍👦\n",
                    "    let x = \"hello world, 12345\"; // ok\n".repeat(30)
                ),
            ),
            #[cfg(feature = "bundled-openai")]
            (
                "amazon.nova-pro-v1:0",
                format!(
                    "count=42;\n{}\nend=99\n",
                    "    let item_12 = \"alpha, beta\";\n".repeat(30)
                ),
            ),
        ] {
            let counter = Counter::new(id, Options::default()).unwrap();
            assert_stream_exact_and_bounded(&counter, &sample, 128);
        }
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
            "moonshotai/Kimi-K3.1-Pro",
            "zai-org/GLM-5.3",
            "tinker/thinkingmachines/Inkling-2-Mini",
            "grok-4.3",
            "grok-4.5",
            "amazon.nova-pro-v1:0",
            "CohereLabs/cohere-transcribe-03-2026",
            "hindsight-ai/hs-rerank-1",
            "microsoft/Phi-4-mini-instruct",
            "LGAI-EXAONE/EXAONE-3.5-2.4B-Instruct",
            "sentence-transformers/all-mpnet-base-v2",
            "microsoft/Phi-3.5-mini-instruct",
            "ibm-granite/granite-embedding-small-english-r2",
            "nvidia/Nemotron-3.5-Embed-8B-BF16",
            "UCSC-VLAA/OpenEmbed-4B",
            "nvidia/parakeet-tdt-0.6b-v3",
            "BAAI/bge-m3",
            "perplexity-ai/pplx-embed-v2-context-9b",
            "MiniMax-M3.1-Flash",
            "K-intelligence/Midm-2.0-Base-Instruct",
            #[cfg(feature = "portable-spm")]
            "gemini-2.5-pro",
            #[cfg(feature = "portable-spm")]
            "gemini-4-neon",
            #[cfg(feature = "portable-spm")]
            "gemini-4-argon",
            #[cfg(feature = "portable-spm")]
            "mistral-embed",
            #[cfg(feature = "portable-spm")]
            "nvidia/parakeet-tdt-0.6b-v2",
        ] {
            exercise_stream(&Counter::new(model, options).unwrap());
        }
        // Verify newly unlocked `token_spans` on Inkling, GrokWords, GrokUnicode, and NovaDigits.
        let span_sample = format!(
            "Header 1️⃣ 𝐀𝐁 ┌─┐ 12345\n{}\nTail café 日本語\n",
            "    fn run(x: usize) -> usize { x + 42 }\n".repeat(400)
        );
        for model in [
            "tinker/thinkingmachines/Inkling-2-Mini",
            "grok-4.3",
            "grok-4.5",
            "amazon.nova-pro-v1:0",
        ] {
            let counter = Counter::new(model, options).unwrap();
            let expected = counter.text_tokens(&span_sample).unwrap();
            let spans = counter.token_spans(&span_sample).unwrap();
            assert_eq!(spans.len() as u64, expected, "{model} span count");
            assert_eq!(spans.first().map(|r| r.start), Some(0), "{model} start");
            assert_eq!(
                spans.last().map(|r| r.end),
                Some(span_sample.len()),
                "{model} end"
            );
            assert!(
                spans.windows(2).all(|w| w[0].end == w[1].start),
                "{model} contiguous"
            );
        }
        // Exercise Kimi hard boundaries (>400k window + >25k unbroken run) in StreamCounter & spans.
        let kimi = Counter::new("moonshotai/Kimi-K3.1-Pro", options).unwrap();
        let mut kimi_long = "hello world, token count check!\n".repeat(12_800); // > 400k scalars
        kimi_long.push_str("한글é ");
        kimi_long.push_str(&"a".repeat(26_000));
        kimi_long.push_str(&" ".repeat(26_000));
        kimi_long.push_str("tail words\n");
        let expected_kimi = kimi.text_tokens(&kimi_long).unwrap();
        let spans = kimi.token_spans(&kimi_long).unwrap();
        assert_eq!(spans.len() as u64, expected_kimi);
        assert_eq!(spans.first().map(|r| r.start), Some(0));
        assert_eq!(spans.last().map(|r| r.end), Some(kimi_long.len()));
        assert!(spans.windows(2).all(|w| w[0].end == w[1].start));
        let mut s_push = kimi.stream();
        let mut s_feed = kimi.stream();
        let mut pos = 0usize;
        while pos < kimi_long.len() {
            let end = kimi_long.floor_char_boundary((pos + 16_384).min(kimi_long.len()));
            let end = if end == pos {
                kimi_long.ceil_char_boundary(pos + 1)
            } else {
                end
            };
            s_push.push(&kimi_long[pos..end]).unwrap();
            s_feed.feed(&kimi_long[pos..end]).unwrap();
            pos = end;
        }
        assert_eq!(s_push.finish().unwrap().tokens, expected_kimi);
        assert_eq!(s_feed.finish().unwrap().tokens, expected_kimi);
        for model in [
            "claude-fable-5-2",
            "claude-haiku-4-5",
            "LGAI-EXAONE/EXAONE-4.5-33B",
        ] {
            exercise_multiline_stream(&Counter::new(model, options).unwrap());
        }
        // Verify runtime inline space seams never split across rare space/quote-bearing raw added
        // tokens even when those tokens arrive piecemeal in tiny single-line streaming deltas.
        for (model, marker) in [
            ("MiniMax-M3.1-Flash", "]<]start of speech[>["),
            ("perplexity-ai/pplx-embed-v2-context-9b", "[Q] "),
            ("K-intelligence/Midm-2.0-Base-Instruct", "</tfoot>\""),
            ("LGAI-EXAONE/EXAONE-4.5-33B", "South Korea"),
            ("LGAI-EXAONE/EXAONE-4.5-33B", "Sunkyoung Kim"),
        ] {
            let counter = Counter::new(model, options).unwrap();
            let sample = format!(
                "{} {} {} {} {}",
                "alpha beta gamma delta epsilon, zeta; ".repeat(6),
                marker,
                "lorem ipsum dolor sit amet, consectetur adipiscing elit; ".repeat(6),
                marker,
                "trailing prose without newlines"
            );
            assert_stream_exact_and_bounded(&counter, &sample, 128);
        }
    }

    #[test]
    fn indented_4b_streaming_keeps_tail_bounded_and_matches_exact_count() {
        use crate::CustomFormat;

        // Synthetic EXAONE-4.5-style SuperBPE tokenizer with pure >=2-space added tokens and
        // a mixed-space added token ("South Korea").
        let mut vocab = serde_json::Map::new();
        let mut extra = 0u32;
        for b in 0u32..256 {
            let cp = if (33..=126).contains(&b)
                || (161..=172).contains(&b)
                || (174..=255).contains(&b)
            {
                b
            } else {
                let c = 256 + extra;
                extra += 1;
                c
            };
            let ch = char::from_u32(cp).unwrap();
            vocab.insert(ch.to_string(), serde_json::json!(b));
        }
        let mut next_id = 256u32;
        let mut added = Vec::new();
        for n in 2..=16 {
            added.push(serde_json::json!({
                "id": next_id,
                "content": " ".repeat(n),
                "lstrip": false, "rstrip": false, "single_word": false,
                "normalized": false, "special": false
            }));
            next_id += 1;
        }
        added.push(serde_json::json!({
            "id": next_id,
            "content": "South Korea",
            "lstrip": false, "rstrip": false, "single_word": false,
            "normalized": false, "special": false
        }));
        let tok_json = serde_json::json!({
            "normalizer": {"type": "NFC"},
            "pre_tokenizer": {
                "type": "Sequence",
                "pretokenizers": [
                    {
                        "type": "Split",
                        "pattern": {"Regex": "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?(?:\\p{L}\\p{M}*(?: \\p{L}\\p{M}*)*)+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]?|\\s*[\\r\\n]|\\s+(?!\\S)|\\s+"},
                        "behavior": "Isolated",
                        "invert": false
                    },
                    {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false}
                ]
            },
            "added_tokens": added,
            "model": {"type": "BPE", "vocab": vocab, "merges": []}
        });
        let counter = Counter::from_tokenizer_bytes(
            "exaone45-indent-test",
            CustomFormat::HuggingFaceJson,
            tok_json.to_string().as_bytes(),
        )
        .unwrap();

        let code = format!(
            "fn main() {{\n{}\n    let country = \"South Korea\";\n}}\n",
            "                let value_item = compute_step(123, 456);\n".repeat(40)
        );
        let expected = counter.text_tokens(&code).unwrap();
        let mut sc = counter.stream();
        let mut peak_tail = 0usize;
        let mut pos = 0usize;
        while pos < code.len() {
            let end = (pos + 4).min(code.len());
            let running = sc.push(&code[pos..end]).unwrap();
            assert_eq!(running, counter.text_tokens(&code[..end]).unwrap());
            peak_tail = peak_tail.max(sc.state.active_tail_len());
            pos = end;
        }
        assert_eq!(sc.finish().unwrap().tokens, expected);
        assert!(
            peak_tail < 128,
            "4B indented streaming tail failed to flush (peak_tail={peak_tail})"
        );
    }

    #[test]
    fn claude_legacy_inline_and_absorbed_space_streaming_stays_exact_and_bounded() {
        let counter = Counter::new("claude-haiku-4-5", crate::Options::default()).unwrap();
        let samples = [
            "{\"id\":123456,\"model\":\"claude-haiku-4-5\",\"msg\":\"it's fine, really! HTML CSS API <antml:fn>call</antml:fn>\",\"tags\":[\"a\",\"b\"]}".repeat(24),
            "The quick brown fox jumps over the lazy dog's fence! ‘curly’ “quotes”  two spaces 1234567890 <antml:tag>inner</antml:tag> end. ".repeat(24),
            "fn main() {\n    let x = \"<antml:x>a\";\n    println!(\"it's {}\", x);\n}\n\n".repeat(16),
        ];
        for sample in &samples {
            let expected = counter.text_tokens(sample).unwrap();
            for chunk_bytes in [1usize, 3, 4, 7, 20] {
                let mut stream = counter.stream();
                let mut pos = 0usize;
                while pos < sample.len() {
                    let end = sample.ceil_char_boundary((pos + chunk_bytes).min(sample.len()));
                    let running = stream.push(&sample[pos..end]).unwrap();
                    if end == sample.len() {
                        assert_eq!(running, expected);
                    }
                    pos = end;
                }
                assert_eq!(
                    stream.finish().unwrap().tokens,
                    expected,
                    "claude-haiku-4-5 stream mismatch at chunk_bytes={chunk_bytes}"
                );
            }
            assert_stream_exact_and_bounded(&counter, sample, 96);
        }
    }

    #[test]
    fn stream_matches_direct_for_literal_stages_partial_lstrip_and_rstrip_prepend() {
        let mut bpe_vocab = serde_json::Map::new();
        let byte_chars: Vec<char> = {
            let mut bs: Vec<u8> = (b'!'..=b'~')
                .chain(0xa1..=0xac)
                .chain(0xae..=0xff)
                .collect();
            let mut cs: Vec<u32> = bs.iter().map(|&b| u32::from(b)).collect();
            let mut n = 0u32;
            for b in 0u8..=255 {
                if !bs.contains(&b) {
                    bs.push(b);
                    cs.push(256 + n);
                    n += 1;
                }
            }
            let mut table = ['\0'; 256];
            for (b, c) in bs.into_iter().zip(cs) {
                table[b as usize] = char::from_u32(c).unwrap();
            }
            table.into_iter().collect()
        };
        for (id, ch) in byte_chars.iter().enumerate() {
            bpe_vocab.insert(ch.to_string(), serde_json::json!(id));
        }
        bpe_vocab.insert("<mask>".into(), serde_json::json!(256));

        // 1. HfBpe with `PreTokStage::Literal(": ", Removed)` must not cut inside `": "`.
        let o200k_pat = "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
        let lit_json = serde_json::json!({
            "normalizer": null,
            "pre_tokenizer": {
                "type": "Sequence",
                "pretokenizers": [
                    {"type": "Split", "pattern": {"String": ": "}, "behavior": "Removed", "invert": false},
                    {"type": "Split", "pattern": {"Regex": o200k_pat}, "behavior": "Isolated", "invert": false},
                    {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false}
                ]
            },
            "added_tokens": [],
            "model": {"type": "BPE", "vocab": bpe_vocab, "merges": []}
        });
        let lit_counter = Counter::from_tokenizer_bytes(
            "lit-test",
            crate::CustomFormat::HuggingFaceJson,
            &serde_json::to_vec(&lit_json).unwrap(),
        )
        .unwrap();
        let lit_sample = "x: a".repeat(600);
        let mut sc = lit_counter.stream();
        for ch in lit_sample.as_bytes().chunks(37) {
            sc.push(std::str::from_utf8(ch).unwrap()).unwrap();
        }
        assert_eq!(
            sc.finish().unwrap().tokens,
            lit_counter.text_tokens(&lit_sample).unwrap()
        );

        // 2. HfBpe with `lstrip: true` `<mask>`: partial `"<ma"` in trailing margin must not flush `\n`.
        let lstrip_json = serde_json::json!({
            "normalizer": null,
            "pre_tokenizer": {
                "type": "Sequence",
                "pretokenizers": [
                    {"type": "Split", "pattern": {"Regex": o200k_pat}, "behavior": "Isolated", "invert": false},
                    {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false}
                ]
            },
            "added_tokens": [
                {"id": 256, "content": "<mask>", "lstrip": true, "rstrip": false, "single_word": false, "normalized": false, "special": true}
            ],
            "model": {"type": "BPE", "vocab": bpe_vocab, "merges": []}
        });
        let lstrip_counter = Counter::from_tokenizer_bytes(
            "lstrip-test",
            crate::CustomFormat::HuggingFaceJson,
            &serde_json::to_vec(&lstrip_json).unwrap(),
        )
        .unwrap();
        let p1 = format!("hello\n{}<ma", " ".repeat(20));
        let p2 = "sk>";
        let full = format!("{p1}{p2}");
        let mut sc = lstrip_counter.stream();
        sc.push(&p1).unwrap();
        sc.push(p2).unwrap();
        assert_eq!(
            sc.finish().unwrap().tokens,
            lstrip_counter.text_tokens(&full).unwrap()
        );

        // 3. HfMetaspaceBpe with `rstrip: true` `</s>` + `Prepend("▁")` + `Replace(" ", "▁")`.
        let rstrip_meta = serde_json::json!({
            "normalizer": {
                "type": "Sequence",
                "normalizers": [
                    {"type": "Prepend", "prepend": "▁"},
                    {"type": "Replace", "pattern": {"String": " "}, "content": "▁"}
                ]
            },
            "pre_tokenizer": null,
            "added_tokens": [
                {"id": 9, "content": "</s>", "lstrip": false, "rstrip": true, "single_word": false, "normalized": false, "special": true}
            ],
            "model": {
                "type": "BPE",
                "byte_fallback": false,
                "vocab": {
                    "<unk>": 0, "▁": 1, "h": 2, "i": 3, "▁hi": 4, "hi": 5, "\n": 6, "a": 7, "b": 8, "</s>": 9
                },
                "merges": ["▁ h", "▁h i", "h i"]
            }
        });
        let meta_counter = Counter::from_tokenizer_bytes(
            "rstrip-meta",
            crate::CustomFormat::HuggingFaceJson,
            &serde_json::to_vec(&rstrip_meta).unwrap(),
        )
        .unwrap();
        let m_full = format!("</s>{}hi{}", "\n".repeat(12), " ab".repeat(40));
        let mut sc = meta_counter.stream();
        for ch in m_full.as_bytes().chunks(24) {
            sc.push(std::str::from_utf8(ch).unwrap()).unwrap();
        }
        assert_eq!(
            sc.finish().unwrap().tokens,
            meta_counter.text_tokens(&m_full).unwrap()
        );
    }
}
