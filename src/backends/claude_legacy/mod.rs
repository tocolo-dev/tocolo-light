//! UTF-8 content counting with the ctok v3 vocabulary. Adapted from the
//! CortexKit 0.2.0 port of Oh My Pi; see docs/licenses.
mod constants;
mod engine;
mod normalize;
mod ucd;

use engine::VocabCore;
use std::sync::LazyLock;

static VOCAB: LazyLock<VocabCore> = LazyLock::new(|| {
    use std::io::Read;
    let mut decoder =
        ruzstd::decoding::StreamingDecoder::new(&include_bytes!("ctok_v3.bin.zst")[..])
            .expect("embedded ctok header");
    let mut bytes = Vec::new();
    decoder
        .read_to_end(&mut bytes)
        .expect("embedded ctok vocabulary");
    VocabCore::parse(&bytes)
});

pub(crate) fn count(text: &str) -> u64 {
    if text.is_empty() {
        return 0;
    }
    #[cfg(feature = "parallel")]
    if !VOCAB.nl_crosses_word()
        && let Some(_permit) = crate::backends::split_permit(text.len())
    {
        use rayon::prelude::*;
        let splits = crate::backends::find_parallel_splits(
            text,
            crate::backends::PARALLEL_MIN_CHUNK_BYTES,
            |bytes, start, limit| {
                let lim = limit.min(bytes.len());
                let mut scan = start.max(2) - 1;
                while scan + 1 < lim {
                    let Some(rel) = memchr::memchr(b'\n', &bytes[scan..lim - 1]) else {
                        break;
                    };
                    let pos = scan + rel + 1;
                    if is_safe_seam(bytes, pos) {
                        return Some(pos);
                    }
                    scan = pos;
                }
                None
            },
        );
        if splits.len() >= 3 {
            let last_idx = splits.len() - 2;
            return (0..=last_idx)
                .into_par_iter()
                .map(|i| count_stream_chunk(&text[splits[i]..splits[i + 1]], i == 0, i == last_idx))
                .sum();
        }
    }
    count_serial(text)
}

fn count_serial(text: &str) -> u64 {
    let params = VOCAB.frame_params();
    debug_assert_eq!(params.message_overhead, 7);
    let text = crate::backends::claude::strip_namespace(text);
    let norm = normalize::nfc(&text, params.fold_quotes);
    let tail = norm.bytes().rev().take_while(|&b| b == b'\n').count();
    let mut tiler = VOCAB.tiler();
    normalize::stream_norm(&norm, &params, text.starts_with(' '), |chunk| {
        tiler.push(chunk)
    });
    tiler.finish() + VOCAB.ladder_tail_cost(tail, 2)
}

/// Count an interior slice of a larger document without prompt-start `frame_bow` absorption
/// or EOF trailing-newline ladder framing.
pub(crate) fn count_interior(text: &str) -> u64 {
    if text.is_empty() {
        return 0;
    }
    let mut params = VOCAB.frame_params();
    params.frame_bow = false;
    params.ladder = false;
    let text = crate::backends::claude::strip_namespace(text);
    let norm = normalize::nfc(&text, params.fold_quotes);
    let mut tiler = VOCAB.tiler();
    normalize::stream_norm(&norm, &params, false, |chunk| tiler.push(chunk));
    tiler.finish()
}

/// True when `pos` sits at a proven zero-crossing `<ascii-alnum>\n<ascii-letter>` boundary
/// where `ctok_v3` normalization, run classification, namespace stripping, and min-cost tiling
/// decouple cleanly across the seam.
#[inline]
pub(crate) fn is_safe_seam(bytes: &[u8], pos: usize) -> bool {
    if VOCAB.nl_crosses_word() || pos < 2 || pos >= bytes.len() {
        return false;
    }
    bytes[pos - 1] == b'\n'
        && bytes[pos - 2].is_ascii_alphanumeric()
        && bytes[pos].is_ascii_alphabetic()
}

/// Count one segment of a seam-split stream with exact head/tail framing semantics.
pub(crate) fn count_stream_chunk(text: &str, is_first: bool, is_last: bool) -> u64 {
    if text.is_empty() {
        return 0;
    }
    if is_first && is_last {
        return count_serial(text);
    }
    if !is_first && !is_last {
        return count_interior(text);
    }
    let mut params = VOCAB.frame_params();
    params.frame_bow = is_first;
    params.ladder = is_last;
    let text = crate::backends::claude::strip_namespace(text);
    let norm = normalize::nfc(&text, params.fold_quotes);
    let tail = if is_last {
        norm.bytes().rev().take_while(|&b| b == b'\n').count()
    } else {
        0
    };
    let mut tiler = VOCAB.tiler();
    normalize::stream_norm(&norm, &params, is_first && text.starts_with(' '), |chunk| {
        tiler.push(chunk)
    });
    tiler.finish() + VOCAB.ladder_tail_cost(tail, 2)
}

pub(crate) fn message_count(text: &str) -> u64 {
    count(text) + u64::from(VOCAB.frame_params().message_overhead)
}
