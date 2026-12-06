//! Incremental O(N) streaming token counter for live assistant output chunks (SSE deltas).
use crate::{CostEstimate, Count, Counter, Error, PriceSheet, Usage};

/// Flush threshold for the boundary-preserving tail buffer.
const FLUSH_THRESHOLD_BYTES: usize = 512;
const KEEP_TAIL_BYTES: usize = 64;

/// Tracks running token counts across incremental UTF-8 deltas without
/// re-tokenizing the entire prefix on every chunk.
pub struct StreamCounter<'a> {
    counter: &'a Counter,
    confirmed_tokens: u64,
    tail: String,
    total_bytes: usize,
    chunk_count: usize,
}

impl<'a> StreamCounter<'a> {
    pub(crate) fn new(counter: &'a Counter) -> Self {
        Self {
            counter,
            confirmed_tokens: 0,
            tail: String::new(),
            total_bytes: 0,
            chunk_count: 0,
        }
    }

    /// Append a streamed UTF-8 delta and return the current cumulative token count.
    pub fn push(&mut self, delta: &str) -> Result<u64, Error> {
        if delta.is_empty() {
            return self.tokens();
        }
        self.total_bytes += delta.len();
        self.chunk_count += 1;
        self.tail.push_str(delta);

        if self.tail.len() >= FLUSH_THRESHOLD_BYTES
            && let Some(cut) = find_safe_flush_cut(&self.tail)
        {
            self.confirmed_tokens += self.counter.text_tokens(&self.tail[..cut])?;
            self.tail.drain(..cut);
        }
        self.tokens()
    }

    /// Current cumulative token count (confirmed flushed segments + active tail).
    pub fn tokens(&self) -> Result<u64, Error> {
        let pending = if self.tail.is_empty() {
            0
        } else {
            self.counter.text_tokens(&self.tail)?
        };
        Ok(self.confirmed_tokens + pending)
    }

    pub fn total_bytes(&self) -> usize {
        self.total_bytes
    }

    pub fn chunk_count(&self) -> usize {
        self.chunk_count
    }

    /// Finalize the stream and return a [`Count`] with the counter's quality & method.
    pub fn finish(self) -> Result<Count, Error> {
        let tokens = self.tokens()?;
        Ok(Count {
            tokens,
            quality: self.counter.text_quality(),
            method: format!("stream:{}", self.counter.text_method()),
        })
    }

    /// Estimate accrued output cost so far against a price sheet.
    pub fn estimate_output_cost(&self, sheet: Option<&PriceSheet>) -> Result<CostEstimate, Error> {
        let output = self.tokens()?;
        self.counter.estimate_cost(
            &Usage {
                output,
                ..Default::default()
            },
            sheet,
        )
    }
}

/// Prefer flushing on a newline or ASCII space boundary leaving at least `KEEP_TAIL_BYTES`
/// of trailing context so multi-byte / BPE merges across adjacent deltas remain accurate.
fn find_safe_flush_cut(buf: &str) -> Option<usize> {
    if buf.len() <= KEEP_TAIL_BYTES {
        return None;
    }
    let search_end = buf.floor_char_boundary(buf.len() - KEEP_TAIL_BYTES);
    let prefix = &buf[..search_end];
    prefix
        .rfind('\n')
        .map(|i| i + 1)
        .or_else(|| prefix.rfind(' ').map(|i| i + 1))
        .filter(|&cut| cut > 0 && buf.is_char_boundary(cut))
}

impl Counter {
    /// Start an incremental streaming counter for live token & cost tracking.
    pub fn stream(&self) -> StreamCounter<'_> {
        StreamCounter::new(self)
    }
}
