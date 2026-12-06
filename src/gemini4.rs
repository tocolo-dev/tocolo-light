use crate::Error;
use sentencepiece::SentencePieceProcessor;
use unicode_general_category::{GeneralCategory, get_general_category};

/// Count raw text using the reconstructed vocabulary, keeping edge whitespace.
pub(super) fn count(sp: &SentencePieceProcessor, text: &str) -> Result<u64, Error> {
    let encode = |s: &str| -> Result<u64, Error> {
        if s.is_empty() {
            return Ok(0);
        }
        sp.encode(s)
            .map(|pieces| pieces.len() as u64)
            .map_err(|err| Error::Tokenization(err.to_string()))
    };
    let mut count = 0;
    let mut start = 0;
    let mut chars = text.char_indices().peekable();
    let mut previous_lower = false;
    while let Some((offset, ch)) = chars.next() {
        if ch == '\r' && chars.next_if(|&(_, c)| c == '\n').is_some() {
            let mut end = offset + 2;
            while text.as_bytes()[end..].starts_with(b"\r\n") {
                end += 2;
                chars.next();
                chars.next();
            }
            count += encode(&text[start..offset])? + ((end - offset) / 2).div_ceil(31) as u64;
            start = end;
            previous_lower = false;
        } else if ch == '▁' {
            count += encode(&text[start..offset])? + 3;
            start = offset + ch.len_utf8();
            previous_lower = false;
        } else {
            let category = get_general_category(ch);
            if previous_lower && category == GeneralCategory::UppercaseLetter {
                count += encode(&text[start..offset])?;
                start = offset;
            }
            previous_lower = category == GeneralCategory::LowercaseLetter;
        }
    }
    Ok(count + encode(&text[start..])?)
}

/// Observed normalization of a single user message on the Google Vertex route.
pub(super) fn message_content(text: &str) -> &str {
    let text =
        text.trim_end_matches(|c: char| (c.is_whitespace() && c != '\u{85}') || c == '\u{feff}');
    let leading = text.bytes().take(30).take_while(|&b| b == b'\n').count();
    &text[leading..]
}
