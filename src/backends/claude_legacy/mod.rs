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
    let params = VOCAB.frame_params();
    debug_assert_eq!(params.message_overhead, 7);
    let text = crate::backends::claude::strip_namespace(text);
    let norm = normalize::nfc(&text, params.fold_quotes);
    let tail = norm.bytes().rev().take_while(|&b| b == b'\n').count();
    let mut tiler = VOCAB.tiler();
    normalize::stream_norm(&norm, &params, text.starts_with(' '), |chunk| {
        tiler.push(chunk)
    });
    u64::from(tiler.finish()) + u64::from(VOCAB.ladder_tail_cost(tail, 2))
}

pub(crate) fn message_count(text: &str) -> u64 {
    count(text) + u64::from(VOCAB.frame_params().message_overhead)
}
