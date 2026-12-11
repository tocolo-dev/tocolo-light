//! Partial raw-text reconstruction for the three original Nova models.
use crate::backends::bpe;

pub(crate) fn count(text: &str) -> Result<u64, crate::Error> {
    let bpe = bpe::o200k_base_singleton()?;
    let mut start = 0;
    let mut total = 0;
    for (pos, byte) in text.bytes().enumerate() {
        if byte.is_ascii_digit() {
            if start < pos {
                total += bpe.count_ordinary(&text[start..pos]);
            }
            total += 1;
            start = pos + 1;
        }
    }
    if start < text.len() {
        total += bpe.count_ordinary(&text[start..]);
    }
    Ok(total as u64)
}

/// Count with `o200k_base` special tokens recognized as single tokens around Nova segments.
pub(crate) fn count_with_special_tokens(text: &str) -> Result<u64, crate::Error> {
    bpe::o200k_base_singleton()?.count_with_special_tokens_using(text, count)
}

#[cfg(all(test, feature = "bundled-openai"))]
mod tests {
    use super::count;
    use crate::backends::bpe;

    #[test]
    fn only_ascii_decimal_digits_are_split() {
        let bpe = bpe::o200k_base_singleton().unwrap();
        assert_eq!(count("").unwrap(), 0);
        assert_eq!(count(&"123".repeat(20_000)).unwrap(), 60_000);
        let (left, right) = ("漢١٢", "🙂४५");
        let text = format!("{left}045789{right}");
        assert_eq!(
            count(&text).unwrap(),
            (bpe.count_ordinary(left) + 6 + bpe.count_ordinary(right)) as u64
        );
    }
}
