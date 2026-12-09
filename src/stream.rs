//! Incremental O(N) streaming token counter for live assistant output chunks (SSE deltas).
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
}

impl StreamState {
    fn push(&mut self, counter: &Counter, delta: &str) -> Result<u64, Error> {
        if delta.is_empty() {
            return self.tokens(counter);
        }
        self.total_bytes = self.total_bytes.saturating_add(delta.len() as u64);
        self.chunk_count = self.chunk_count.saturating_add(1);
        self.tail.push_str(delta);
        self.cached_total = None;

        if self.tail.len() >= FLUSH_THRESHOLD_BYTES && self.tail.len() > KEEP_TAIL_BYTES {
            let max_cut = self
                .tail
                .floor_char_boundary(self.tail.len() - KEEP_TAIL_BYTES);
            if let Some(cut) = counter.find_stream_flush_cut(&self.tail, max_cut) {
                self.confirmed_tokens +=
                    counter.count_stream_segment(&self.tail[..cut], !self.has_flushed, false)?;
                self.tail.drain(..cut);
                self.has_flushed = true;
            }
        }
        let total = self.compute_tokens(counter)?;
        self.cached_total = Some(total);
        Ok(total)
    }

    fn compute_tokens(&self, counter: &Counter) -> Result<u64, Error> {
        let pending = if self.tail.is_empty() {
            0
        } else {
            counter.count_stream_segment(&self.tail, !self.has_flushed, true)?
        };
        Ok(self.confirmed_tokens + pending)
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
}

/// Tracks running token counts across incremental UTF-8 deltas without
/// re-tokenizing the entire prefix on every chunk.
pub struct StreamCounter<'a> {
    counter: &'a Counter,
    state: StreamState,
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

    /// Current cumulative token count (confirmed flushed segments + active tail).
    pub fn tokens(&self) -> Result<u64, Error> {
        self.state.tokens(self.counter)
    }

    /// Total UTF-8 bytes pushed into this stream so far.
    #[must_use]
    pub fn total_bytes(&self) -> usize {
        usize::try_from(self.state.total_bytes).unwrap_or(usize::MAX)
    }

    /// Number of non-empty deltas pushed into this stream so far.
    #[must_use]
    pub fn chunk_count(&self) -> usize {
        usize::try_from(self.state.chunk_count).unwrap_or(usize::MAX)
    }

    /// Finalize the stream and return a [`Count`] with the counter's quality & method.
    pub fn finish(self) -> Result<Count, Error> {
        self.state.count(self.counter)
    }

    /// Estimate accrued output cost so far against a price sheet.
    pub fn estimate_output_cost(&self, sheet: Option<&PriceSheet>) -> Result<CostEstimate, Error> {
        self.state.estimate_output_cost(self.counter, sheet)
    }
}

/// Owned `'static` variant of [`StreamCounter`] for async tasks, FFI, and WebAssembly handles.
pub struct OwnedStreamCounter {
    counter: Counter,
    state: StreamState,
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

    /// Current cumulative token count (confirmed flushed segments + active tail).
    pub fn tokens(&self) -> Result<u64, Error> {
        self.state.tokens(&self.counter)
    }

    /// Total UTF-8 bytes pushed into this stream so far.
    #[must_use]
    pub fn total_bytes(&self) -> usize {
        usize::try_from(self.state.total_bytes).unwrap_or(usize::MAX)
    }

    /// Number of non-empty deltas pushed into this stream so far.
    #[must_use]
    pub fn chunk_count(&self) -> usize {
        usize::try_from(self.state.chunk_count).unwrap_or(usize::MAX)
    }

    /// Total UTF-8 bytes pushed into this stream so far as `u64` (avoids 4 GiB saturation on `wasm32`).
    #[cfg(any(feature = "wasm", feature = "wasm-slim"))]
    #[must_use]
    pub(crate) fn total_bytes_u64(&self) -> u64 {
        self.state.total_bytes
    }

    /// Number of non-empty deltas pushed into this stream so far as `u64`.
    #[cfg(any(feature = "wasm", feature = "wasm-slim"))]
    #[must_use]
    pub(crate) fn chunk_count_u64(&self) -> u64 {
        self.state.chunk_count
    }

    /// Non-consuming snapshot of the current streaming [`Count`].
    pub fn snapshot(&self) -> Result<Count, Error> {
        self.state.count(&self.counter)
    }

    /// Finalize the stream and return the final [`Count`].
    pub fn finish(self) -> Result<Count, Error> {
        self.state.count(&self.counter)
    }

    /// Estimate accrued output cost so far against a price sheet.
    pub fn estimate_output_cost(&self, sheet: Option<&PriceSheet>) -> Result<CostEstimate, Error> {
        self.state.estimate_output_cost(&self.counter, sheet)
    }
}

impl Counter {
    /// Start an incremental streaming counter borrowing this counter.
    pub fn stream(&self) -> StreamCounter<'_> {
        StreamCounter::new(self)
    }

    /// Start an owned `'static` incremental streaming counter backed by a cheap clone of this counter.
    pub fn stream_owned(&self) -> OwnedStreamCounter {
        OwnedStreamCounter::new(self.clone())
    }
}
