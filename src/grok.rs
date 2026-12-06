use unicode_segmentation::UnicodeSegmentation;

fn atomic_symbol(ch: char) -> bool {
    matches!(ch, '\u{2500}'..='\u{257f}')
        || (matches!(ch, '\u{1d400}'..='\u{1d7ff}') && ch.is_alphanumeric())
}

fn ordinary_count(text: &str) -> usize {
    let bpe = tiktoken_rs::o200k_base_singleton();
    if !text.chars().any(atomic_symbol) {
        return bpe.count_ordinary(text);
    }

    // Drop only token boundaries inside the selected UTF-8 scalars. This
    // preserves existing merges across glyphs, e.g. repeated horizontal rules.
    let tokens = bpe.encode_ordinary(text);
    let mut count = tokens.len();
    let mut end = 0;
    for bytes in bpe._decode_native_and_split(tokens) {
        end += bytes.len();
        if !text.is_char_boundary(end) {
            let start = text.floor_char_boundary(end);
            if text[start..].chars().next().is_some_and(atomic_symbol) {
                count -= 1;
            }
        }
    }
    count
}

/// Count supported emoji clusters and preserve the surrounding text's BPE
/// boundaries except inside mathematical alphanumerics and box-drawing glyphs.
pub(crate) fn count(text: &str) -> u64 {
    if text.is_ascii() {
        return tiktoken_rs::o200k_base_singleton().count_ordinary(text) as u64;
    }
    let mut end_of_last_emoji = 0;
    let mut tokens = 0;
    for (start, cluster) in text.grapheme_indices(true) {
        if !cluster.is_ascii() && emojis::get(cluster).is_some_and(|e| e.as_str() == cluster) {
            if start > end_of_last_emoji {
                tokens += ordinary_count(&text[end_of_last_emoji..start]);
            }
            tokens += 1;
            end_of_last_emoji = start + cluster.len();
        }
    }
    (tokens + ordinary_count(&text[end_of_last_emoji..])) as u64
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
