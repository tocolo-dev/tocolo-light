//! Partial raw-text reconstruction for the three original Nova models.
use crate::backends::bpe;

pub(crate) fn count(text: &str) -> Result<u64, crate::Error> {
    let bpe = bpe::o200k_base_singleton()?;
    #[cfg(feature = "parallel")]
    if let Some(_permit) = crate::backends::split_permit(text.len()) {
        // Every safe BPE split seam (non-ws ASCII after `\n`, or inline `alpha | ' ' + alpha` /
        // `alpha | '"' + punct`) is non-digit on at least the cut byte, so Nova's single-digit
        // split never crosses it.
        let splits =
            bpe::find_safe_bpe_splits(text, crate::backends::PARALLEL_MIN_CHUNK_BYTES, true);
        if splits.len() >= 3 {
            use rayon::prelude::*;
            return Ok((0..splits.len() - 1)
                .into_par_iter()
                .map(|i| count_serial(bpe, &text[splits[i]..splits[i + 1]], false))
                .sum());
        }
    }
    Ok(count_serial(bpe, text, true))
}

fn count_serial(bpe: &bpe::CoreBPE, text: &str, allow_parallel: bool) -> u64 {
    let mut start = 0;
    let mut total = 0usize;
    for (pos, byte) in text.bytes().enumerate() {
        if byte.is_ascii_digit() {
            if start < pos {
                total += if allow_parallel {
                    bpe.count_ordinary(&text[start..pos])
                } else {
                    bpe.count_ordinary_serial(&text[start..pos])
                };
            }
            total += 1;
            start = pos + 1;
        }
    }
    if start < text.len() {
        total += if allow_parallel {
            bpe.count_ordinary(&text[start..])
        } else {
            bpe.count_ordinary_serial(&text[start..])
        };
    }
    total as u64
}

/// Count with `o200k_base` special tokens recognized as single tokens around Nova segments.
pub(crate) fn count_with_special_tokens(text: &str) -> Result<u64, crate::Error> {
    bpe::o200k_base_singleton()?.count_with_special_tokens_using(text, count)
}

/// Exact UTF-8 byte spans for Nova (`o200k_base` with isolated ASCII digits).
pub(crate) fn token_spans_into(
    text: &str,
    out: &mut Vec<std::ops::Range<usize>>,
) -> Result<(), crate::Error> {
    out.clear();
    if text.is_empty() {
        return Ok(());
    }
    let bpe = bpe::o200k_base_singleton()?;
    let bytes = text.as_bytes();
    let mut start = 0usize;
    for (pos, &byte) in bytes.iter().enumerate() {
        if byte.is_ascii_digit() {
            if start < pos {
                bpe.for_each_piece(&text[start..pos], |p_start, p_end| {
                    let abs = start + p_start;
                    bpe.push_piece_spans(abs, &bytes[abs..start + p_end], out);
                    true
                });
            }
            out.push(pos..pos + 1);
            start = pos + 1;
        }
    }
    if start < text.len() {
        bpe.for_each_piece(&text[start..], |p_start, p_end| {
            let abs = start + p_start;
            bpe.push_piece_spans(abs, &bytes[abs..start + p_end], out);
            true
        });
    }
    Ok(())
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
        let mut spans = Vec::new();
        super::token_spans_into(&text, &mut spans).unwrap();
        assert_eq!(spans.len() as u64, count(&text).unwrap());
        assert_eq!(spans.first().map(|r| r.start), Some(0));
        assert_eq!(spans.last().map(|r| r.end), Some(text.len()));
        assert!(spans.windows(2).all(|w| w[0].end == w[1].start));
    }
}
