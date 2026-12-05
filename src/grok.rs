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
