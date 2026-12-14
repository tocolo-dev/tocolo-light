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
                if VOCAB.inline_seams_safe() {
                    return (start.max(2)..lim).find(|&pos| is_safe_seam(bytes, pos));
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
    normalize::count_fast(&VOCAB, &norm, &params, text.starts_with(' '))
        + VOCAB.ladder_tail_cost(tail, 2)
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
    normalize::count_fast(&VOCAB, &norm, &params, false)
}

/// ASCII bytes guaranteed never to be stripped or folded by `normalize::nfc`.
#[inline(always)]
const fn is_clean_ascii(b: u8) -> bool {
    matches!(b, b'\t' | b'\n' | 0x20..=0x7e)
}

/// True when `pos` sits at a vocabulary-proven zero-crossing boundary where `ctok_v3`
/// normalization, run classification, namespace stripping, and min-cost tiling decouple
/// cleanly across the seam:
/// - `<printable-ascii>\n[ ]*<printable-ascii>` (newline seam)
/// - `<ascii-alpha> | <ascii-punct except '\'' and '<'>` followed by clean ASCII
/// - `<pure-ascii-digit-run> | <ascii-alpha or ascii-punct except '\'' and '<'>` followed by clean ASCII
/// - `<space><space> | <ascii-alpha>` followed by clean ASCII
#[inline]
pub(crate) fn is_safe_seam(bytes: &[u8], pos: usize) -> bool {
    if pos < 2 || pos >= bytes.len() {
        return false;
    }
    let prev = bytes[pos - 1];
    if prev == b'\n' {
        let before = bytes[pos - 2];
        if !(0x21..=0x7e).contains(&before) || crate::backends::claude::may_cross_antml(bytes, pos)
        {
            return false;
        }
        let next = bytes[pos];
        if next.is_ascii_alphabetic() {
            return !VOCAB.nl_crosses_word();
        }
        if next == b' ' {
            if VOCAB.nl_after_cross(b' ') {
                return false;
            }
            let mut p = pos + 1;
            let max_scan = (pos + 64).min(bytes.len());
            while p < max_scan && bytes[p] == b' ' {
                p += 1;
            }
            return p < bytes.len() && (0x21..=0x7e).contains(&bytes[p]);
        }
        return (0x21..=0x7e).contains(&next) && !VOCAB.nl_after_cross(next);
    }
    if !VOCAB.inline_seams_safe() || pos + 1 >= bytes.len() || !is_clean_ascii(bytes[pos + 1]) {
        return false;
    }
    let cur = bytes[pos];
    if prev.is_ascii_alphabetic() {
        return cur.is_ascii_punctuation()
            && cur != b'\''
            && cur != b'<'
            && !crate::backends::claude::may_cross_antml(bytes, pos);
    }
    if prev.is_ascii_digit() {
        if !(cur.is_ascii_alphabetic()
            || (cur.is_ascii_punctuation() && cur != b'\'' && cur != b'<'))
        {
            return false;
        }
        let mut p = pos - 1;
        while p > 0 && bytes[p - 1].is_ascii_digit() {
            p -= 1;
        }
        return (p == 0 || is_clean_ascii(bytes[p - 1]))
            && !crate::backends::claude::may_cross_antml(bytes, pos);
    }
    prev == b' ' && bytes[pos - 2] == b' ' && cur.is_ascii_alphabetic()
}

/// True when `pos` sits at an `<ascii-alpha> | ' ' | <ascii-alpha>` boundary (followed by
/// clean ASCII at `pos + 2` and clear of `<antml:`). The word ending at `pos` closes with
/// `EOW` and the word starting at `pos + 1` opens with `BOW` and absorbs the single space
/// at `pos`, so `count(A + " " + B) == count_first(A) + count_last(B)`.
#[inline]
pub(crate) fn is_absorbed_space_seam(bytes: &[u8], pos: usize) -> bool {
    VOCAB.inline_seams_safe()
        && pos >= 2
        && pos + 2 < bytes.len()
        && bytes[pos] == b' '
        && bytes[pos - 1].is_ascii_alphabetic()
        && bytes[pos + 1].is_ascii_alphabetic()
        && is_clean_ascii(bytes[pos + 2])
        && !crate::backends::claude::may_cross_antml(bytes, pos)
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
    normalize::count_fast(&VOCAB, &norm, &params, is_first && text.starts_with(' '))
        + VOCAB.ladder_tail_cost(tail, 2)
}

pub(crate) fn message_count(text: &str) -> u64 {
    count(text) + u64::from(VOCAB.frame_params().message_overhead)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn indented_and_punct_seams_match_serial_count() {
        let mut doc = String::from("fn main() {\n");
        for i in 0..2_500usize {
            doc.push_str(&format!(
                "    let item_{i} = \"<antml:tag> value, 'quoted', 12345\";\n"
            ));
            if i % 5 == 0 {
                doc.push_str("};\n'contraction\n123\n");
            }
        }
        doc.push_str("}\n\n");
        let serial = count_serial(&doc);
        assert_eq!(count(&doc), serial);

        // Split at every proven seam position across the first 4 KiB to test chunk boundary fidelity.
        let bytes = doc.as_bytes();
        let mut seams = Vec::new();
        for pos in 2..bytes.len().min(4096) {
            if is_safe_seam(bytes, pos) {
                seams.push(pos);
            }
        }
        assert!(
            seams.len() >= 20,
            "expected frequent seams on indented code"
        );
        for &cut in seams.iter().take(40) {
            let split_sum = count_stream_chunk(&doc[..cut], true, false)
                + count_stream_chunk(&doc[cut..], false, true);
            assert_eq!(split_sum, serial, "seam mismatch at byte {cut}");
        }
    }

    #[test]
    fn fast_path_matches_reference_stream_norm_exactly() {
        assert!(VOCAB.word_fast_path_safe());
        assert!(VOCAB.inline_seams_safe());

        fn reference_count(text: &str, is_first: bool, is_last: bool) -> u64 {
            if text.is_empty() {
                return 0;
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

        let long_word = "a".repeat(80);
        let long_caps = "Z".repeat(80);
        let long_punct = "!".repeat(72);
        let repeated_prose = "The quick brown fox jumps over the lazy dog's fence! ".repeat(200);
        let mini_json = r#"{"id":123456789,"name":"Alice","role":"ADMIN","tags":["a","b","c"],"ok":true,"empty":""}"#.repeat(100);
        let samples: Vec<&str> = vec![
            "",
            " ",
            "  ",
            "   ",
            "\t",
            "\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t",
            "\n",
            "\n\n\n",
            " a",
            "  a",
            "'hello",
            " 'hello",
            "'s",
            " 's",
            "it's don't we'll you've I'm he'd they're",
            "a's b't c'd d'm e'll f're g've",
            "a!'s a 's foo 'bar baz 'ALLCAPS",
            "A AA AAA AAAA Abc aBc AbC GaN WiFi QQ iPhone",
            "foo bar  baz   qux\nquux\n bar\n  baz \nqux\t\tbar",
            "a! b a!  b a! \nb a!\n b",
            "0 12 123 1234 12345678901234567890 foo123bar 123:456",
            "‘curly’ “quotes” — … «» 123٤٥٦ ½ 漢語 한글 ⚖️ e\u{0301} \u{0301}abc İSTANBUL ẞ",
            "a\x00b\x01c\x02d\x7fe\u{0e4d}\u{0e32} \u{3000} \u{3000}a",
            "<antml:tag>hello</antml:tag> <//antml:antml:x>a",
            &long_word,
            &long_caps,
            &long_punct,
            &repeated_prose,
            &mini_json,
        ];
        for sample in samples {
            for (is_first, is_last) in [(true, true), (true, false), (false, true), (false, false)]
            {
                let got = count_stream_chunk(sample, is_first, is_last);
                let expected = reference_count(sample, is_first, is_last);
                assert_eq!(
                    got,
                    expected,
                    "fast/ref mismatch (first={is_first}, last={is_last}) on {:?}",
                    &sample[..sample.len().min(64)]
                );
            }
        }
    }

    #[test]
    fn inline_and_absorbed_space_seams_match_serial_exactly() {
        let docs = [
            "{\"id\":12345,\"name\":\"Alice\",\"role\":\"ADMIN\",\"msg\":\"it's fine, really!\",\"tags\":[\"x\",\"y\"]}".repeat(400),
            "The quick brown fox jumps over the lazy dog. HTML CSS API v2.1 it's don't 'quoted' <antml:fn>call</antml:fn>  two spaces 1234567890 end. ".repeat(300),
            "alpha beta 's 'hello foo,\x01bar foo 123\u{0661}456 café naïve a\u{0301} b  c! d; e: f\n    let x = 42;\n\n".to_string(),
        ];
        for doc in &docs {
            let serial = count_serial(doc);
            assert_eq!(count(doc), serial);
            let bytes = doc.as_bytes();
            let mut inline_hits = 0usize;
            let mut space_hits = 0usize;
            for pos in 2..bytes.len().min(2048) {
                if is_safe_seam(bytes, pos) {
                    inline_hits += 1;
                    let split = count_stream_chunk(&doc[..pos], true, false)
                        + count_stream_chunk(&doc[pos..], false, true);
                    assert_eq!(
                        split,
                        serial,
                        "inline seam mismatch at pos={pos} context={:?}",
                        &doc[doc.floor_char_boundary(pos.saturating_sub(12))
                            ..doc.ceil_char_boundary((pos + 12).min(doc.len()))]
                    );
                }
                if is_absorbed_space_seam(bytes, pos) {
                    space_hits += 1;
                    let split = count_stream_chunk(&doc[..pos], true, false)
                        + count_stream_chunk(&doc[pos + 1..], false, true);
                    assert_eq!(
                        split,
                        serial,
                        "absorbed-space seam mismatch at pos={pos} context={:?}",
                        &doc[doc.floor_char_boundary(pos.saturating_sub(12))
                            ..doc.ceil_char_boundary((pos + 12).min(doc.len()))]
                    );
                }
            }
            assert!(
                inline_hits + space_hits >= 10,
                "expected frequent inline/space seams"
            );
        }
    }
}
