//! Partial raw-text reconstruction for the three original Nova models.
pub(crate) fn count(text: &str) -> u64 {
    let bpe = tiktoken_rs::o200k_base_singleton();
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
    total as u64
}

#[cfg(test)]
mod tests {
    use super::count;

    #[test]
    fn only_ascii_decimal_digits_are_split() {
        let bpe = tiktoken_rs::o200k_base_singleton();
        assert_eq!(count(""), 0);
        assert_eq!(count(&"123".repeat(20_000)), 60_000);
        let (left, right) = ("漢١٢", "🙂४५");
        let text = format!("{left}045789{right}");
        assert_eq!(
            count(&text),
            (bpe.count_ordinary(left) + 6 + bpe.count_ordinary(right)) as u64
        );
    }
}
