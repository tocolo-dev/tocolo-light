//! Incremental raw text counts. Only the explicit recount path keeps source bytes.
use crate::backends::{bpe, ranked};
use crate::{Count, CountUnit, Counter, Engine, Error};
use std::sync::Mutex;

const BLOCK: usize = 2048;
const MAX_BYTES: usize = 4 * 1024 * 1024;

#[derive(Default)]
pub(crate) struct Cache(Mutex<Revision>);

#[derive(Default)]
struct Revision {
    generation: u64,
    snapshot: Option<Box<Snapshot>>,
}

impl Cache {
    fn lock(&self) -> std::sync::MutexGuard<'_, Revision> {
        self.0.lock().unwrap_or_else(|e| e.into_inner())
    }

    // Start every call here, including clears and inputs that cannot be indexed.
    // Never hold the lock while running tokenizers or waiting for a Rayon worker.
    fn begin(&self) -> (u64, Option<Box<Snapshot>>) {
        let mut state = self.lock();
        state.generation = state.generation.wrapping_add(1);
        (state.generation, state.snapshot.take())
    }

    fn publish(&self, generation: u64, snapshot: Box<Snapshot>) {
        let mut state = self.lock();
        if state.generation == generation {
            state.snapshot = Some(snapshot);
        }
    }
}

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
    /// for each document for the best reuse. Calls may compute concurrently.
    /// Only the latest call to begin a revision may retain it. Clearing the
    /// cache prevents earlier calls from restoring their document.
    ///
    /// Only whole, unchanged regions separated by verified tokenizer boundaries
    /// are reused. Other inputs fall back to full counting. The byte comparison
    /// still scans unchanged content. No hashes or caller-supplied deltas are trusted.
    pub fn recount(&self, text: &str) -> Result<Count, Error> {
        let (generation, previous) = self.revisions.begin();
        let eligible = match self.engine.as_ref() {
            Engine::Bpe(bpe) => bpe.is_nl_safe(),
            Engine::Ranked(bpe) | Engine::DashScope(bpe) => bpe.is_nl_safe(),
            Engine::HfBpe(bpe) => bpe.can_nl_split(),
            Engine::WordPiece(wp) => wp.can_ws_split(),
            Engine::HfMetaspaceBpe(bpe) => bpe.is_nl_safe_split(),
            Engine::ClaudeModern(_) | Engine::ClaudeLegacy | Engine::HfUnigram(_) => true,
            #[cfg(any(feature = "native-spm", feature = "portable-spm"))]
            Engine::SentencePiece(sp) | Engine::Gemini4(sp) => sp.is_nl_isolated(),
            _ => false,
        };
        if !eligible || !(BLOCK * 2..=MAX_BYTES).contains(&text.len()) {
            drop(previous);
            return self.text(text);
        }
        let mut snapshot = previous.unwrap_or_default();
        let tokens = if matches!(self.engine.as_ref(), Engine::DashScope(_)) {
            let (normalized, windows) = ranked::dashscope_layout(text);
            if !(BLOCK * 2..=MAX_BYTES).contains(&normalized.len()) {
                return self.text(&normalized);
            }
            snapshot.update(self, &normalized, Some(&windows))?
        } else {
            snapshot.update(self, text, None)?
        };
        if snapshot.parts.len() > 1 {
            self.revisions.publish(generation, snapshot);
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
    fn update(
        &mut self,
        counter: &Counter,
        text: &str,
        dashscope: Option<&[std::ops::Range<usize>]>,
    ) -> Result<u64, Error> {
        // Reuse only whole parts whose outer seam survives the edit. In particular,
        // a suffix that starts with a space may lose its seam if punctuation is
        // inserted before it. Never assume an arbitrary UTF-8 or token cut is safe.
        let bytes = text.as_bytes();
        let seams_ready = dashscope.is_none() && counter.stream_seams_ready(text);
        let find_cut = |lo, hi| match dashscope {
            Some(_) => bpe::find_bpe_cut(bytes, lo, hi + 1, true),
            None if seams_ready => counter.find_stream_flush_cut_checked(text, lo, hi),
            None => counter.find_stream_flush_cut(text, lo, hi),
        };
        // Revalidate whole parts, not just their endpoints. A moved DashScope
        // window could split a formerly indivisible span inside an unchanged part.
        let windows = dashscope.unwrap_or_default();
        let window_end = |start| {
            windows
                .get(windows.partition_point(|w| w.end <= start))
                .map_or(text.len(), |w| w.end)
        };
        let valid = |start, end, at| {
            at > 0
                && at < text.len()
                && end <= window_end(start)
                && (windows.binary_search_by_key(&at, |w| w.end).is_ok()
                    || find_cut(at, at) == Some(at))
        };
        let old = self.source.as_bytes();
        let mut left = 0;
        let mut first = 0;
        for part in &self.parts {
            let end = left + part.len;
            if bytes.get(left..end) != Some(&old[left..end]) {
                break;
            }
            // A former tail cannot become an interior piece. Claude changes
            // framing at both ends and Unigram may synthesize a leading space.
            // Detect exact whole-document equality in this single prefix scan.
            if end == old.len() {
                if bytes.len() == old.len() {
                    return Ok(self.tokens);
                }
                break;
            }
            if !valid(left, end, end) {
                if bytes.len() == old.len() && bytes[end..] == old[end..] {
                    return Ok(self.tokens);
                }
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
            if old_start == 0
                || bytes[start..right] != old[old_start..old_right]
                || !valid(start, right, start)
            {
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
        let mut seams = Vec::with_capacity((right - left) / BLOCK + 2);
        seams.push(left);
        let mut pos = left;
        while pos < right {
            // Search disjoint windows. Long runs with no safe seams stay intact.
            let mut end = right.min(window_end(pos));
            let mut lo = pos + BLOCK;
            while lo + BLOCK <= end {
                let hi = (lo + BLOCK - 1).min(end - BLOCK);
                if let Some(cut) = find_cut(lo, hi) {
                    end = cut;
                    break;
                }
                lo = hi + 1;
            }
            seams.push(end);
            pos = end;
        }
        let seg_count = seams.len().saturating_sub(1);
        let mut middle = Vec::with_capacity(seg_count);
        if seg_count == 1 {
            let tokens =
                counter.count_stream_segment(&text[left..right], left == 0, right == text.len())?;
            middle.push(Part {
                len: right - left,
                tokens,
            });
        } else if seg_count > 1 {
            let has_doc_tail = right == text.len();
            let interior_count = if has_doc_tail {
                seg_count - 1
            } else {
                seg_count
            };
            let mut counts = vec![0u64; seg_count];
            #[cfg(feature = "parallel")]
            if right - left >= 32_768 && interior_count >= 8 && rayon::current_num_threads() > 1 {
                use rayon::prelude::*;
                let group_size =
                    (interior_count / rayon::current_num_threads().max(1)).clamp(4, 64);
                counts[..interior_count]
                    .par_chunks_mut(group_size)
                    .enumerate()
                    .try_for_each(|(g, dst)| {
                        counter.count_seam_segments_into(text, &seams, g * group_size, dst)
                    })?;
            } else {
                counter.count_seam_segments_into(text, &seams, 0, &mut counts[..interior_count])?;
            }
            #[cfg(not(feature = "parallel"))]
            counter.count_seam_segments_into(text, &seams, 0, &mut counts[..interior_count])?;
            if has_doc_tail {
                let last_start = seams[seg_count - 1];
                counts[seg_count - 1] = counter.count_stream_segment(
                    &text[last_start..right],
                    last_start == 0,
                    true,
                )?;
            }
            for k in 0..seg_count {
                middle.push(Part {
                    len: seams[k + 1] - seams[k],
                    tokens: counts[k],
                });
            }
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
    #[cfg(feature = "bundled-openai")]
    fn document_retention_is_local_bounded_and_explicit() {
        let counter = Counter::new("gpt-4o", Options::default()).unwrap();
        let doc = "word and sentence\n".repeat(2000);
        let empty = |c: &Counter| c.revisions.lock().snapshot.is_none();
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
            let guard = counter.revisions.lock();
            let snap = guard.snapshot.as_ref().unwrap();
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
    #[cfg(feature = "bundled-openai")]
    fn a_late_recount_cannot_undo_a_clear_or_replace_a_newer_revision() {
        let counter = Counter::new("gpt-4o", Options::default()).unwrap();
        let first = "old draft\n".repeat(2000);
        let second = "new draft\n".repeat(2000);
        for latest in ["", "short", &second] {
            counter.recount(&first).unwrap();
            // Pause the older call between taking its input and publishing the result.
            let (generation, pending) = counter.revisions.begin();
            let pending = pending.unwrap();
            std::thread::scope(|scope| {
                scope
                    .spawn(|| counter.recount(latest).unwrap())
                    .join()
                    .unwrap();
            });
            counter.revisions.publish(generation, pending);
            let guard = counter.revisions.lock();
            assert_eq!(
                guard.snapshot.as_ref().map(|s| s.source.as_str()),
                (latest == second).then_some(second.as_str())
            );
        }
    }

    #[test]
    #[ignore = "requires provisioned Qwen-7B-Chat ranks"]
    fn dashscope_rechecks_window_edges_after_normalization_and_edits() {
        let cache = std::env::var("TOCOLO_TEST_CACHE").unwrap();
        let counter = Counter::new(
            "qwen-max",
            Options {
                cache: Some(std::path::Path::new(&cache)),
                ..Options::default()
            },
        )
        .unwrap();
        // Counts and byte boundaries from the pinned DashScope SDK (see
        // scripts/verification/check_dashscope.py). Initially the 100k-scalar
        // boundary cuts through the marker. A prefix can move it to either side.
        let base = "a ".repeat(49_998) + "<|im_start|>" + &" word".repeat(1_000);
        let mut newline = base.clone();
        newline.insert(90_042, '\n');
        for (doc, expected, cuts) in [
            (base.clone(), 51_003, &[100_000][..]),
            (format!("aaaa{base}"), 51_001, &[100_000]),
            ("e\u{301}".repeat(4) + &base, 51_004, &[100_004]),
            ("\u{344}".repeat(2) + &base, 51_006, &[100_004]),
            (format!("A\r\n{base}"), 51_007, &[2, 100_002]),
            (newline, 51_002, &[90_042]),
            ("x y\n".repeat(50_003), 150_009, &[99_999, 199_999]),
            (base, 51_003, &[100_000]),
        ] {
            let actual = counter.recount(&doc).unwrap();
            assert_eq!(actual.tokens, expected);
            assert_eq!(actual, counter.text(&doc).unwrap());
            let guard = counter.revisions.lock();
            let snapshot = guard
                .snapshot
                .as_ref()
                .expect("expected an indexed revision");
            let mut end = 0;
            let edges = snapshot
                .parts
                .iter()
                .map(|part| {
                    end += part.len;
                    end
                })
                .collect::<Vec<_>>();
            assert!(cuts.iter().all(|cut| edges.contains(cut)));
        }
    }

    #[test]
    #[ignore = "requires pinned tokenizer assets"]
    fn cached_tokenizers_recheck_edited_joins() {
        let cache = std::env::var("TOCOLO_TEST_CACHE").unwrap();
        let options = Options {
            cache: Some(std::path::Path::new(&cache)),
            ..Options::default()
        };
        let doc = "hello world [MASK] <|im_start|> e\u{301} 한글 漢字 🚲\r\n".repeat(250);
        for model in [
            "BAAI/bge-large-en-v1.5",
            "BAAI/bge-m3",
            "Qwen/Qwen3-8B",
            "google/gemma-4-12B-it",
            #[cfg(feature = "portable-spm")]
            "gemini-2.5-pro",
            #[cfg(feature = "portable-spm")]
            "gemini-4-neon",
        ] {
            let c = Counter::new(model, options).unwrap();
            assert_eq!(c.recount(&doc).unwrap(), c.text(&doc).unwrap(), "{model}");
            // Exercise an actual cached join even if tokenizers pick different
            // byte boundaries. A silent fallback to full counting would also
            // produce correct totals but leave this path untested.
            let cut = {
                let guard = c.revisions.lock();
                guard
                    .snapshot
                    .as_ref()
                    .unwrap_or_else(|| panic!("no snapshot for {model}"))
                    .parts[0]
                    .len
            };
            let left = doc.floor_char_boundary(cut - 1);
            let right = doc.ceil_char_boundary(cut + 1);
            for replacement in ["", " ", "\r\n/", "▁\u{301}", "🧊\t[MASK]"] {
                let mut edited = doc.clone();
                edited.replace_range(left..right, replacement);
                for revision in [&edited, &doc] {
                    assert_eq!(
                        c.recount(revision).unwrap(),
                        c.text(revision).unwrap(),
                        "{model}"
                    );
                }
            }
        }
    }

    #[test]
    #[cfg(feature = "bundled-openai")]
    fn recheck_every_join_when_context_changes() {
        let counter = Counter::new("gpt-4o", Options::default()).unwrap();
        for doc in [
            "One two three four ".repeat(650),
            "foo\nbar\r\n".repeat(1650),
        ] {
            counter.recount(&doc).unwrap();
            let cut = counter.revisions.lock().snapshot.as_ref().unwrap().parts[0].len;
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
