use unicode_segmentation::UnicodeSegmentation;

/// Six published emoji probes and two independent prefixed probes support a
/// single token per fully qualified emoji for these Grok versions. Surrounding
/// ordinary text still uses an approximate encoding.
pub(crate) fn count(text: &str) -> u64 {
    let bpe = tiktoken_rs::o200k_base_singleton();
    if text.is_ascii() {
        return bpe.count_ordinary(text) as u64;
    }
    let mut end_of_last_emoji = 0;
    let mut tokens = 0;
    for (start, cluster) in text.grapheme_indices(true) {
        if !cluster.is_ascii() && emojis::get(cluster).is_some_and(|e| e.as_str() == cluster) {
            if start > end_of_last_emoji {
                tokens += bpe.count_ordinary(&text[end_of_last_emoji..start]);
            }
            tokens += 1;
            end_of_last_emoji = start + cluster.len();
        }
    }
    (tokens + bpe.count_ordinary(&text[end_of_last_emoji..])) as u64
}

#[derive(serde::Deserialize)]
struct GrokFile {
    regular_tokens: Vec<GrokEntry>,
}

#[derive(serde::Deserialize)]
struct GrokEntry {
    bytes: Vec<u8>,
    token: u32,
}

pub(super) fn word_ranks(bytes: &[u8]) -> Result<tiktoken_rs::CoreBPE, crate::Error> {
    let file: GrokFile =
        serde_json::from_slice(bytes).map_err(|e| crate::Error::Artifact(e.to_string()))?;
    // Only these byte sequences can participate in a merge inside an ASCII word.
    let ranks = file
        .regular_tokens
        .into_iter()
        .filter(|e| {
            e.bytes
                .iter()
                .all(|b| b.is_ascii_alphabetic() || *b == b' ')
        })
        .map(|e| (e.bytes, e.token))
        .collect();
    tiktoken_rs::CoreBPE::new(ranks, Default::default(), "(?s).+")
        .map_err(|e| crate::Error::Artifact(e.to_string()))
}

/// Public Grok 4.20 and 4.3 streams support Grok 2 ranks within ASCII words.
/// The o200k pattern provides piece boundaries, including contractions and
/// adjacent whitespace, and the baseline counts all other pieces.
pub(super) fn count_with_word_ranks(
    words: &tiktoken_rs::CoreBPE,
    text: &str,
) -> Result<u64, crate::Error> {
    use std::sync::LazyLock;
    static PIECES: LazyLock<fancy_regex::Regex> = LazyLock::new(|| {
        fancy_regex::Regex::new(tiktoken_rs::O200K_BASE_PAT_STR).expect("valid o200k pattern")
    });
    let generic = tiktoken_rs::o200k_base_singleton();
    let mut tokens = 0;
    for piece in PIECES.find_iter(text) {
        let piece = piece
            .map_err(|e| crate::Error::Tokenization(e.to_string()))?
            .as_str();
        let word = piece.strip_prefix(' ').unwrap_or(piece);
        let encoder = if !word.is_empty() && word.bytes().all(|b| b.is_ascii_alphabetic()) {
            words
        } else {
            generic
        };
        tokens += encoder.count_ordinary(piece) as u64;
    }
    Ok(tokens)
}
