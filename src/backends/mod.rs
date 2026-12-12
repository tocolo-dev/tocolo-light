//! Model-specific tokenizer backends (reconstructed Claude, pure-Rust SentencePiece,
//! ranked BPE / Tekken / Kimi / DashScope, Inkling H200K, Grok, Gemini 4, Nova).
pub(crate) mod bpe;
pub(crate) mod claude;
pub(crate) mod claude_legacy;
#[cfg(any(feature = "native-spm", feature = "portable-spm"))]
pub(crate) mod gemini4;
pub(crate) mod grok;
pub(crate) mod hf_bpe;
pub(crate) mod hf_metaspace_bpe;
pub(crate) mod inkling;
mod metaspace;
pub(crate) mod nova;
pub(crate) mod ranked;
#[cfg(feature = "portable-spm")]
pub(crate) mod spm;
pub(crate) mod unigram;
pub(crate) mod wordpiece;

/// Check sparse Unicode in source files without decoding entire ASCII runs.
/// An ASCII scalar is always NFC and resets the canonical combining class.
/// A complete ASCII block starts and ends at UTF-8 boundaries even when
/// adjacent non-ASCII blocks split a character.
fn quick_nfc(text: &str) -> unicode_normalization::IsNormalized {
    use unicode_normalization::{IsNormalized, is_nfc_quick};

    const BLOCK: usize = 256;
    let mut start = 0;
    for (index, block) in text.as_bytes().as_chunks::<BLOCK>().0.iter().enumerate() {
        let offset = index * BLOCK;
        if block.is_ascii() {
            if offset != start && is_nfc_quick(text[start..offset].chars()) != IsNormalized::Yes {
                // A later scalar could turn Maybe into No. Check the whole suffix.
                break;
            }
            start = offset + BLOCK;
        } else if offset != start {
            // Two adjacent blocks with non-ASCII text. Prefer the normal scalar loop.
            break;
        }
    }
    is_nfc_quick(text[start..].chars())
}

#[test]
fn sparse_nfc_matches_whole_text_with_utf8_and_combining_boundaries() {
    use unicode_normalization::is_nfc_quick;
    for n in 0..=520 {
        for mark in ["🤝", "é", "é\u{301}", "가", "\u{301}\u{327}", "\u{0340}"] {
            let input = format!("{}{mark}{}{mark}", "a".repeat(n), "z".repeat(512));
            assert_eq!(quick_nfc(&input), is_nfc_quick(input.chars()));
        }
    }
    // A Maybe block cannot hide a later No block.
    let mixed = format!("a\u{301}{}\u{340}", "x".repeat(800));
    assert_eq!(quick_nfc(&mixed), is_nfc_quick(mixed.chars()));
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
        r#type: String,
    }

    let cache = std::path::PathBuf::from(std::env::var_os("LEXCOUNT_TEST_CACHE").unwrap());
    crate::artifacts().iter().filter_map(move |(repo, pin)| {
        if pin.format.is_some() {
            return None;
        }
        let bytes = std::fs::read(cache.join(&pin.sha256))
            .unwrap_or_else(|e| panic!("missing {repo}: {e}"));
        let file: File =
            serde_json::from_slice(&bytes).unwrap_or_else(|e| panic!("invalid {repo}: {e}"));
        (file.model.r#type == kind).then_some((repo.as_str(), bytes))
    })
}

/// UTF-8 bytes of SentencePiece's U+2581 LOWER ONE EIGHTH BLOCK (`▁`) space marker.
pub(crate) const SP_BYTES: &[u8; 3] = b"\xe2\x96\x81";

// A medium input uses at least two Rayon workers. Under concurrent load,
// keep excess callers on their own threads instead of queueing behind a
// smaller pool. The counter protects no data and never blocks a caller.
#[cfg(feature = "parallel")]
static MEDIUM_JOBS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

#[cfg(feature = "parallel")]
struct SplitPermit {
    medium: bool,
}

#[cfg(feature = "parallel")]
impl Drop for SplitPermit {
    fn drop(&mut self) {
        if self.medium {
            MEDIUM_JOBS.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
        }
    }
}

#[cfg(feature = "parallel")]
#[inline]
fn split_permit(len: usize) -> Option<SplitPermit> {
    use std::sync::atomic::Ordering::Relaxed;
    if len < 65_536 {
        return None;
    }
    let medium = len < 131_072;
    if medium {
        let capacity = rayon::current_num_threads() / 2;
        let active = MEDIUM_JOBS.load(Relaxed);
        if active >= capacity {
            return None;
        }
        // On contention, start serial work immediately instead of retrying.
        MEDIUM_JOBS
            .compare_exchange(active, active + 1, Relaxed, Relaxed)
            .ok()?;
    }
    Some(SplitPermit { medium })
}

/// Partition `text` into core-adaptive zero-crossing chunks for intra-document parallelism.
/// Returns an empty vector in O(1) when running single-threaded (`threads <= 1`) or when
/// `text` is shorter than `2 * min_chunk_bytes`.
#[cfg(feature = "parallel")]
pub(crate) fn find_parallel_splits(
    text: &str,
    min_chunk_bytes: usize,
    find_cut: impl Fn(&[u8], usize, usize) -> Option<usize>,
) -> Vec<usize> {
    let n = text.len();
    let threads = rayon::current_num_threads();
    if threads <= 1 || n < min_chunk_bytes.saturating_mul(2) {
        return Vec::new();
    }
    // Oversubscribe 4x threads (and cap chunk size near 2 MiB on huge documents) so faster
    // cores dynamically steal work from slower cores/regions and per-chunk scratch stays L2-warm,
    // without over-splitting medium inputs (<= 4 * min_chunk_bytes per chunk).
    let max_chunks = (n / min_chunk_bytes).min(1024);
    let desired = threads.saturating_mul(4).max(n / (2 * 1024 * 1024));
    let oversub_cap = (n / min_chunk_bytes.saturating_mul(4)).max(threads);
    let chunks = desired.min(oversub_cap).min(max_chunks);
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
