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
pub(crate) mod nova;
pub(crate) mod ranked;
#[cfg(all(feature = "portable-spm", not(feature = "native-spm")))]
pub(crate) mod spm;
pub(crate) mod unigram;
pub(crate) mod wordpiece;

/// UTF-8 bytes of SentencePiece's U+2581 LOWER ONE EIGHTH BLOCK (`▁`) space marker.
pub(crate) const SP_BYTES: &[u8; 3] = b"\xe2\x96\x81";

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
    let chunks = threads.min(n / min_chunk_bytes).min(64);
    if chunks < 2 {
        return Vec::new();
    }
    let target_chunk = n / chunks;
    let window = (target_chunk / 2).clamp(4_096, 32_768);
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
