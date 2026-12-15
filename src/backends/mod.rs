//! Model-specific tokenizer backends (reconstructed Claude, pure-Rust SentencePiece,
//! ranked BPE / Tekken / Kimi / DashScope, Inkling H200K, Grok, Gemini 4, Nova).
pub(crate) mod bpe;
pub(crate) mod claude;
pub(crate) mod claude_legacy;
#[cfg(any(feature = "native-spm", feature = "portable-spm"))]
pub(crate) mod gemini4;
pub(crate) mod grok;
pub(crate) mod hf_bpe;
pub(crate) mod hf_json;
pub(crate) mod hf_metaspace_bpe;
pub(crate) mod inkling;
pub(crate) mod metaspace;
pub(crate) mod nova;
pub(crate) mod ranked;
#[forbid(unsafe_code)]
pub(crate) mod simd_scan;
#[cfg(feature = "portable-spm")]
pub(crate) mod spm;
mod unicode16;
pub(crate) mod unigram;
pub(crate) mod wordpiece;

fn quick_nfc(text: &str) -> unicode_normalization::IsNormalized {
    use unicode_normalization::IsNormalized;
    sparse_nfc(text, IsNormalized::Yes, IsNormalized::Maybe, |s| {
        unicode16::quick(s.chars())
    })
}

// Common contiguous runs of starters with NFC_Quick_Check=Yes in
// both pinned Unicode versions. Ranges are conservative. Anything else
// goes to the backend's full checker, starting at a class-zero boundary.
#[inline]
fn nfc_starter(c: char) -> bool {
    matches!(c as u32,
        0..=0x2ff | 0x388..=0x482 | 0x488..=0x590 | 0x1e00..=0x1f70
        | 0x2002..=0x20cf | 0x212c..=0x2328 | 0x232b..=0x2adb
        | 0x2e00..=0x3029 | 0x3041..=0x3098 | 0x309b..=0xa66e
        | 0xabee..=0xd7ff | 0xfe30..=0xffef | 0x1f000..=0x2f7ff)
}

const NFC_BLOCK: usize = 128;

/// A complete ASCII block is bounded by UTF-8 character boundaries and
/// resets the combining class. Check each intervening run independently,
/// even when a dense multilingual header has a long ASCII body.
fn sparse_nfc<T: PartialEq>(text: &str, yes: T, maybe: T, quick: impl Fn(&str) -> T) -> T {
    let check = |s: &str| quick(s.trim_start_matches(nfc_starter));
    let mut start = 0;
    let mut saw_maybe = false;
    let (blocks, _) = text.as_bytes().as_chunks::<NFC_BLOCK>();
    for (index, block) in blocks.iter().enumerate() {
        if !block.is_ascii() {
            continue;
        }
        let offset = index * NFC_BLOCK;
        if start != offset {
            let result = check(&text[start..offset]);
            if result == maybe {
                // A later No takes precedence over an earlier Maybe.
                saw_maybe = true;
            } else if result != yes {
                return result;
            }
        }
        start = offset + NFC_BLOCK;
    }
    let tail = check(&text[start..]);
    if saw_maybe && tail == yes {
        maybe
    } else {
        tail
    }
}

// Rewriting or verifying an entire prompt for isolated decomposed accents is
// expensive. Complete 128-byte ASCII blocks end at UTF-8 boundaries and reset
// the combining class. Emit interior ASCII runs verbatim, keeping only the
// final ASCII byte before a non-ASCII block because it can compose with a
// combining mark at the next byte.
fn visit_nfc_segments<'a>(text: &'a str, mut visit: impl FnMut(bool, &'a str) -> bool) -> bool {
    let (blocks, tail_bytes) = text.as_bytes().as_chunks::<NFC_BLOCK>();
    let mut non_ascii_start: Option<usize> = None;
    let mut ascii_run_start: Option<usize> = None;

    for (index, block) in blocks.iter().enumerate() {
        let offset = index * NFC_BLOCK;
        if block.is_ascii() {
            if let Some(start) = non_ascii_start.take()
                && !visit(false, &text[start..offset])
            {
                return false;
            }
            if ascii_run_start.is_none() {
                ascii_run_start = Some(offset);
            }
        } else if let Some(a_start) = ascii_run_start.take() {
            let copy_end = offset - 1;
            if copy_end > a_start && !visit(true, &text[a_start..copy_end]) {
                return false;
            }
            non_ascii_start = Some(copy_end);
        } else if non_ascii_start.is_none() {
            non_ascii_start = Some(offset);
        }
    }

    let tail_offset = blocks.len() * NFC_BLOCK;
    if tail_bytes.is_ascii() {
        // Every byte in `tail_bytes` is `< 0x80`, so `tail_offset` is a valid UTF-8 char boundary.
        let tail = &text[tail_offset..];
        if let Some(start) = non_ascii_start {
            visit(false, &text[start..tail_offset]) && (tail.is_empty() || visit(true, tail))
        } else if let Some(a_start) = ascii_run_start {
            visit(true, &text[a_start..])
        } else {
            tail.is_empty() || visit(true, tail)
        }
    } else {
        let start = if let Some(a_start) = ascii_run_start {
            let copy_end = tail_offset - 1;
            if copy_end > a_start && !visit(true, &text[a_start..copy_end]) {
                return false;
            }
            copy_end
        } else {
            non_ascii_start.unwrap_or(tail_offset)
        };
        visit(false, &text[start..])
    }
}

fn all_nfc_segments<'a>(text: &'a str, mut check: impl FnMut(&'a str) -> bool) -> bool {
    visit_nfc_segments(text, |is_ascii, span| is_ascii || check(span))
}

fn collect_nfc<'a, I: Iterator<Item = char>>(
    text: &'a str,
    mut normalize: impl FnMut(&'a str) -> I,
) -> String {
    let mut out = String::with_capacity(text.len());
    visit_nfc_segments(text, |is_ascii, span| {
        if is_ascii {
            out.push_str(span);
        } else {
            out.extend(normalize(span));
        }
        true
    });
    out
}

#[test]
fn skipped_nfc_prefix_is_safe_in_both_unicode_versions() {
    use unicode_normalization as u;
    use unicode_normalization_alignments as hf;
    for ch in (char::MIN..=char::MAX).filter(|&c| nfc_starter(c)) {
        assert_eq!(unicode16::combining_class(ch), 0, "{ch:?}");
        assert_eq!(hf::char::canonical_combining_class(ch), 0, "{ch:?}");
        assert_eq!(
            unicode16::quick([ch].into_iter()),
            u::IsNormalized::Yes,
            "{ch:?}"
        );
        assert_eq!(
            hf::is_nfc_quick([ch].into_iter()),
            hf::IsNormalized::Yes,
            "{ch:?}"
        );
    }
}

#[test]
fn sparse_nfc_matches_whole_text_with_utf8_and_combining_boundaries() {
    use unicode_normalization_alignments as hf;

    let check = |s: &str| {
        assert_eq!(quick_nfc(s), unicode16::quick(s.chars()));
        let hf_result = sparse_nfc(s, hf::IsNormalized::Yes, hf::IsNormalized::Maybe, |t| {
            hf::is_nfc_quick(t.chars())
        });
        assert_eq!(hf_result, hf::is_nfc_quick(s.chars()));
    };
    for n in 0..=520 {
        for mark in [
            "🤝",
            "é",
            "é\u{301}",
            "가",
            "\u{301}\u{327}",
            "\u{0340}",
            // These two tables assign different properties to newer scalars.
            "\u{11935}\u{11930}",
            "\u{315}\u{07fd}",
        ] {
            check(&format!("{}{mark}{}{mark}", "a".repeat(n), "z".repeat(512)));
        }
    }
    // A Yes suffix cannot erase a Maybe after a dense header.
    check(&format!(
        "{}e\u{301}{}文",
        "한".repeat(512),
        "x".repeat(800)
    ));
    // A Maybe block cannot hide a later No block.
    check(&format!("a\u{301}{}\u{340}", "x".repeat(800)));
}

#[test]
fn nfc_window_rewrites_match_whole_text() {
    use unicode_normalization::UnicodeNormalization;
    fn hf(s: &str) -> impl Iterator<Item = char> {
        unicode_normalization_alignments::UnicodeNormalization::nfc(s).map(|(ch, _)| ch)
    }
    for n in 0..=2 * NFC_BLOCK {
        for mark in [
            "\u{301}",
            "\u{340}",
            "\u{315}\u{316}",
            "\u{7fd}\u{301}",
            "가",
            "🍵",
        ] {
            let text = format!("{}e{mark}{}", "a".repeat(n), "z".repeat(4 * NFC_BLOCK - n));
            assert_eq!(
                collect_nfc(&text, |s| s.nfc()),
                text.nfc().collect::<String>()
            );
            assert_eq!(collect_nfc(&text, hf), hf(&text).collect::<String>());
            // Also test multiple interior ASCII runs separating decomposed marks.
            let multi = format!(
                "{}e{mark}{}a{mark}{}e{mark}{}",
                "x".repeat(n),
                "y".repeat(3 * NFC_BLOCK + (n % 17)),
                "z".repeat(2 * NFC_BLOCK),
                "w".repeat(n % 64)
            );
            assert_eq!(
                collect_nfc(&multi, |s| s.nfc()),
                multi.nfc().collect::<String>()
            );
            assert_eq!(collect_nfc(&multi, hf), hf(&multi).collect::<String>());
        }
    }
}

// Select differential fixtures by the file's declaration, independently of
// native loader acceptance. A missing pin or a newly rejected model must fail.
#[cfg(all(test, feature = "hf-tokenizers"))]
fn hf_pins_of_kind(kind: &str) -> impl Iterator<Item = (&'static str, Vec<u8>)> {
    #[derive(serde::Deserialize)]
    struct File {
        model: Model,
    }
    #[derive(serde::Deserialize)]
    struct Model {
        r#type: Option<String>,
    }

    let cache = std::path::PathBuf::from(std::env::var_os("TOCOLO_TEST_CACHE").unwrap());
    crate::artifacts().iter().filter_map(move |(repo, pin)| {
        if pin.format.is_some() {
            return None;
        }
        let bytes = std::fs::read(cache.join(&pin.sha256))
            .unwrap_or_else(|e| panic!("missing {repo}: {e}"));
        let file: File =
            serde_json::from_slice(&bytes).unwrap_or_else(|e| panic!("invalid {repo}: {e}"));
        // Older exports such as Florence-2 omit model.type. Let the
        // reference library classify those files instead of silently
        // dropping them or depending on native loader acceptance.
        let declared = file.model.r#type.as_deref().unwrap_or_else(|| {
            use tokenizers::models::ModelWrapper;
            let tokenizer = tokenizers::Tokenizer::from_bytes(&bytes)
                .unwrap_or_else(|e| panic!("invalid untagged {repo}: {e}"));
            match tokenizer.get_model() {
                ModelWrapper::BPE(_) => "BPE",
                ModelWrapper::WordPiece(_) => "WordPiece",
                ModelWrapper::WordLevel(_) => "WordLevel",
                ModelWrapper::Unigram(_) => "Unigram",
            }
        });
        (declared == kind).then_some((repo.as_str(), bytes))
    })
}

/// UTF-8 bytes of SentencePiece's U+2581 LOWER ONE EIGHTH BLOCK (`▁`) space marker.
pub(crate) const SP_BYTES: &[u8; 3] = b"\xe2\x96\x81";

// Every split input needs at least two workers. Under concurrent load, keep
// excess callers on their own threads instead of queueing for a smaller pool.
// This counter only controls scheduling and never blocks or protects data.
#[cfg(feature = "parallel")]
static SPLIT_JOBS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

#[cfg(feature = "parallel")]
pub(crate) struct SplitPermit;

#[cfg(feature = "parallel")]
impl Drop for SplitPermit {
    fn drop(&mut self) {
        SPLIT_JOBS.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Minimum target size once a document qualifies for parallel counting.
#[cfg(feature = "parallel")]
pub(crate) const PARALLEL_MIN_CHUNK_BYTES: usize = 8_192;

#[cfg(feature = "parallel")]
#[inline]
pub(crate) fn split_permit(len: usize) -> Option<SplitPermit> {
    use std::sync::atomic::Ordering::Relaxed;
    if len < 65_536 {
        return None;
    }
    let capacity = rayon::current_num_threads() / 2;
    let active = SPLIT_JOBS.load(Relaxed);
    if active >= capacity {
        return None;
    }
    // A racing caller can start serial work immediately instead of retrying.
    SPLIT_JOBS
        .compare_exchange(active, active + 1, Relaxed, Relaxed)
        .ok()?;
    Some(SplitPermit)
}

/// Choose a target before searching for safe cuts. For example, ten equal
/// chunks on four workers leave two workers idle in the last round. Round
/// the target up to whole groups, keeping the minimum size and hard cap.
#[cfg(feature = "parallel")]
fn parallel_chunk_target(bytes: usize, min_bytes: usize, workers: usize) -> usize {
    if workers <= 1 || min_bytes == 0 || bytes < min_bytes.saturating_mul(2) {
        return 1;
    }
    let capacity = bytes / min_bytes;
    let groups = (capacity / 4).div_ceil(workers).clamp(1, 4);
    // Allow more groups for large inputs to keep chunks near 2 MiB.
    (groups * workers)
        .max(bytes / (2 * 1024 * 1024))
        .min(capacity)
        .min(1024)
}

#[cfg(feature = "parallel")]
#[test]
fn parallel_target_respects_pool_and_document_limits() {
    let min = PARALLEL_MIN_CHUNK_BYTES;
    assert_eq!(parallel_chunk_target(343_457, min, 1), 1);
    assert_eq!(parallel_chunk_target(343_457, min, 4), 12);
    assert_eq!(parallel_chunk_target(343_457, min, 6), 12);
    assert_eq!(parallel_chunk_target(343_457, min, 18), 18);
    assert_eq!(parallel_chunk_target(65_536, min, 18), 8);
    assert_eq!(parallel_chunk_target(1 << 26, min, 4), 32);
    assert_eq!(parallel_chunk_target(usize::MAX, min, 4), 1024);
    for workers in 2..=32 {
        for n in workers..=workers * 24 {
            let target = parallel_chunk_target(n * min, min, workers);
            assert!((workers..=n.min(4 * workers)).contains(&target));
            assert_eq!(target % workers, 0);
        }
    }
}

/// Return potential chunk boundaries, including 0 and the end of the input.
/// Missing safe cuts can reduce the number of chunks. An empty result asks
/// the caller to skip parallel processing altogether.
#[cfg(feature = "parallel")]
pub(crate) fn find_parallel_splits(
    text: &str,
    min_chunk_bytes: usize,
    find_cut: impl Fn(&[u8], usize, usize) -> Option<usize>,
) -> Vec<usize> {
    let n = text.len();
    let chunks = parallel_chunk_target(n, min_chunk_bytes, rayon::current_num_threads());
    if chunks < 2 {
        return Vec::new();
    }
    let target_chunk = n / chunks;
    // Allow scanning up to 256 KiB (bounded by half a target chunk) so long lines such as
    // 40-100 KiB JSON records do not silently drop a split and create a 2x straggler chunk.
    let window = (target_chunk / 2).clamp(4_096, 262_144);
    let bytes = text.as_bytes();
    let mut splits = Vec::with_capacity(chunks + 1);
    splits.push(0);
    let mut next_target = target_chunk;
    while next_target + (min_chunk_bytes / 2) < n {
        let limit = (next_target + window).min(n.saturating_sub(1));
        if let Some(cut) = find_cut(bytes, next_target.max(1), limit) {
            splits.push(cut);
            next_target = cut + target_chunk;
        } else {
            next_target += target_chunk;
        }
    }
    splits.push(n);
    splits
}
