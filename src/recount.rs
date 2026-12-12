//! Incremental raw text counts. Only the explicit recount path keeps source bytes.
use crate::{Count, CountUnit, Counter, Engine, Error};
use std::sync::Mutex;

const BLOCK: usize = 2048;
const MAX_BYTES: usize = 4 * 1024 * 1024;

#[derive(Default)]
pub(crate) struct Cache(Mutex<Option<Box<Snapshot>>>);

// Cloning a handle must never share or copy the caller's document.
impl Clone for Cache {
    fn clone(&self) -> Self {
        Self::default()
    }
}

#[derive(Clone, Copy)]
struct Part {
    len: usize,
    tokens: u64,
}

#[derive(Default)]
struct Snapshot {
    source: String,
    parts: Vec<Part>,
    tokens: u64,
}

impl Counter {
    /// Count a new revision of one raw document. Returns the same result as
    /// [`Counter::text`], including its quality. Supply the complete current UTF-8 text.
    ///
    /// Opts this handle into retaining the last eligible input (at most 4 MiB).
    /// Pass an empty string to discard it. Clones start empty. Ordinary counting
    /// and streaming do not populate or consult the cache. Use a separate handle
    /// for each document for the best reuse. Concurrent recounts are serialized.
    ///
    /// Only whole, unchanged regions separated by verified tokenizer boundaries
    /// are reused. Other inputs fall back to full counting. The byte comparison
    /// still scans unchanged content. No hashes or caller-supplied deltas are trusted.
    pub fn recount(&self, text: &str) -> Result<Count, Error> {
        let mut guard = self.revisions.0.lock().unwrap_or_else(|e| e.into_inner());
        let eligible = match self.engine.as_ref() {
            Engine::Bpe(bpe) => bpe.is_nl_safe(),
            Engine::Ranked(bpe) => bpe.is_nl_safe(),
            Engine::HfBpe(bpe) => bpe.can_nl_split(),
            Engine::WordPiece(wp) => wp.can_ws_split(),
            Engine::HfMetaspaceBpe(bpe) => bpe.is_nl_safe_split(),
            Engine::ClaudeModern(_) | Engine::ClaudeLegacy | Engine::HfUnigram(_) => true,
            #[cfg(any(feature = "native-spm", feature = "portable-spm"))]
            Engine::SentencePiece(sp) | Engine::Gemini4(sp) => sp.is_nl_isolated(),
            _ => false,
        };
        if !eligible || !(BLOCK * 2..=MAX_BYTES).contains(&text.len()) {
            *guard = None;
            drop(guard);
            return self.text(text);
        }
        // Taking the entry first also discards incomplete work on error or panic.
        let mut snapshot = guard.take().unwrap_or_default();
        let tokens = snapshot.update(self, text)?;
        if snapshot.parts.len() > 1 {
            *guard = Some(snapshot);
        }
        Ok(Count {
            tokens,
            quality: self.quality,
            unit: CountUnit::Tokens,
            method: self.method.clone(),
        })
    }
}

impl Snapshot {
    fn update(&mut self, counter: &Counter, text: &str) -> Result<u64, Error> {
        if self.source == text {
            return Ok(self.tokens);
        }
        // Reuse only whole parts whose outer seam survives the edit. In particular,
        // a suffix that starts with a space may lose its seam if punctuation is
        // inserted before it. Never assume an arbitrary UTF-8 or token cut is safe.
        let valid = |at| counter.find_stream_flush_cut(text, at, at) == Some(at);
        let bytes = text.as_bytes();
        let old = self.source.as_bytes();
        let mut left = 0;
        let mut first = 0;
        for part in &self.parts {
            let end = left + part.len;
            // A former tail cannot become an interior piece. Claude changes
            // framing at both ends and Unigram may synthesize a leading space.
            if end == old.len() || bytes.get(left..end) != Some(&old[left..end]) || !valid(end) {
                break;
            }
            first += 1;
            left = end;
        }
        let mut right = bytes.len();
        let mut old_right = old.len();
        let mut last = self.parts.len();
        for part in self.parts[first..].iter().rev() {
            if part.len > right - left {
                break;
            }
            let start = right - part.len;
            let old_start = old_right - part.len;
            if old_start == 0 || bytes[start..right] != old[old_start..old_right] || !valid(start) {
                break;
            }
            right = start;
            old_right = old_start;
            last -= 1;
        }
        // Rebuild one adjacent part for a tiny edit to avoid accumulating
        // arbitrarily many small pieces over the lifetime of the document.
        if right - left < BLOCK && last < self.parts.len() {
            right += self.parts[last].len;
            old_right += self.parts[last].len;
            last += 1;
        } else if right - left < BLOCK && first > 0 {
            first -= 1;
            left -= self.parts[first].len;
        }
        let mut middle = Vec::new();
        let mut pos = left;
        while pos < right {
            // Search disjoint windows. Long runs with no safe seams stay intact.
            let mut end = right;
            let mut lo = pos + BLOCK;
            while lo + BLOCK <= right {
                let hi = (lo + BLOCK - 1).min(right - BLOCK);
                if let Some(cut) = counter.find_stream_flush_cut(text, lo, hi) {
                    end = cut;
                    break;
                }
                lo = hi + 1;
            }
            let tokens =
                counter.count_stream_segment(&text[pos..end], pos == 0, end == text.len())?;
            middle.push(Part {
                len: end - pos,
                tokens,
            });
            pos = end;
        }
        self.parts.splice(first..last, middle);
        self.tokens = self.parts.iter().map(|p| p.tokens).sum();
        if self.parts.len() > 1 {
            let growth = text.len().saturating_sub(old.len());
            if text.len() > self.source.capacity() {
                let target = (self.source.capacity() * 2).min(MAX_BYTES);
                self.source
                    .reserve_exact(growth.max(target.saturating_sub(old.len())));
            }
            self.source
                .replace_range(left..old_right, &text[left..right]);
        }
        Ok(self.tokens)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Options;

    #[test]
    fn document_retention_is_local_bounded_and_explicit() {
        let counter = Counter::new("gpt-4o", Options::default()).unwrap();
        let doc = "word and sentence\n".repeat(2000);
        let empty = |c: &Counter| c.revisions.0.lock().unwrap().is_none();
        counter.text(&doc).unwrap();
        assert!(empty(&counter));
        let mut edited = doc.clone();
        counter.recount(&edited).unwrap();
        assert!(!empty(&counter));
        assert!(empty(&counter.clone()));
        for i in 0..120 {
            edited.push_str(if i % 2 == 0 { " X" } else { "Y\n" });
            assert_eq!(
                counter.recount(&edited).unwrap(),
                counter.text(&edited).unwrap()
            );
            let guard = counter.revisions.0.lock().unwrap();
            let snap = guard.as_ref().unwrap();
            assert_eq!(snap.source, edited);
            assert!(snap.parts.len() <= edited.len() / BLOCK + 1);
        }
        counter.recount("").unwrap();
        assert!(empty(&counter));
        counter.recount(&doc).unwrap();
        counter.recount(&"abc ".repeat(MAX_BYTES / 4 + 1)).unwrap();
        assert!(empty(&counter));
    }

    #[test]
    fn recheck_every_join_when_context_changes() {
        let counter = Counter::new("gpt-4o", Options::default()).unwrap();
        for doc in [
            "One two three four ".repeat(650),
            "foo\nbar\r\n".repeat(1650),
        ] {
            counter.recount(&doc).unwrap();
            let cut = counter.revisions.0.lock().unwrap().as_ref().unwrap().parts[0].len;
            for replacement in [" ", "/", "\r", "\n", "\u{301}", "\u{a0}", "🚲", "123", ""] {
                for pos in cut - 2..=cut + 2 {
                    let mut edit = doc.clone();
                    edit.replace_range(pos..pos + 1, replacement);
                    for revision in [&edit, &doc] {
                        assert_eq!(
                            counter.recount(revision).unwrap(),
                            counter.text(revision).unwrap()
                        );
                    }
                }
            }
        }
    }
}
