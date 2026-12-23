use tocolo_light::v1::{Estimator, Mode};

fn input(cols: &[&str]) -> String {
    let hex = if cols[2] == "-" { "" } else { cols[2] };
    let (pairs, extra) = hex.as_bytes().as_chunks::<2>();
    assert!(extra.is_empty());
    let bytes = pairs
        .iter()
        .map(|pair| u8::from_str_radix(std::str::from_utf8(pair).unwrap(), 16).unwrap())
        .collect();
    String::from_utf8(bytes)
        .unwrap()
        .repeat(cols[3].parse().unwrap())
}

#[test]
fn stable_binding_results() {
    for line in include_str!("contract.tsv").lines() {
        let cols: Vec<_> = line.split('\t').collect();
        let mode = match cols[1] {
            "tiny" => Mode::Tiny,
            "fast" => Mode::Fast,
            "balanced" => Mode::Balanced,
            "full" => Mode::Full,
            _ => panic!(),
        };
        let text = input(&cols);
        let c = Estimator::new(cols[0]).unwrap().with_mode(mode);
        let r = c.estimate(&text);
        assert_eq!(r.tokens.to_string(), cols[5], "{line}");
        assert_eq!(r.family.name(), cols[4]);
        assert_eq!(r.sampled_bytes.to_string(), cols[6]);
        assert_eq!(r.total_bytes.to_string(), cols[7]);
    }
}

#[cfg(any(feature = "v3", feature = "universal-only"))]
#[test]
fn stable_v3_results() {
    use tocolo_light::{Estimator, Message, Mode, Stream, tokens_range_with_mode};
    let modes = [
        Mode::Selective,
        Mode::Balanced,
        Mode::Full,
        Mode::Fast,
        Mode::Tiny,
    ];
    let mut checked = 0;
    for line in include_str!("contract-v3.tsv").lines() {
        let cols: Vec<_> = line.split('\t').collect();
        assert_eq!(cols.len(), 15);
        if !cfg!(feature = "v3") && cols[0] != "universal" {
            continue;
        }
        let text = input(&cols);
        let mode = *modes.iter().find(|m| m.name() == cols[1]).unwrap();
        let est = Estimator::new(cols[0]).unwrap().with_mode(mode);
        let expected = |i: usize| cols[i].parse::<u64>().unwrap();
        let result = est.estimate(&text);
        assert_eq!((result.family.name(), result.mode), (cols[4], mode));
        assert_eq!(
            (result.method, result.quality),
            ("tocolo-light-v3", "estimate")
        );
        assert_eq!(result.tokens, expected(5), "{line}");
        assert_eq!(result.sampled_bytes as u64, expected(6));
        assert_eq!(result.total_bytes as u64, expected(7));
        assert_eq!(result.sampled(), expected(6) < expected(7));
        let mut batch = [0; 2];
        assert_eq!(est.tokens_batch_into(&[text.as_str(), ""], &mut batch), 2);
        assert_eq!(batch, [result.tokens, 0]);

        let (left, right) = text.split_at(text.floor_char_boundary(text.len() / 2));
        let mut stream = est.stream();
        stream.push(left).unwrap();
        let mut restored = Stream::from_raw(stream.to_raw()).unwrap();
        assert_eq!(restored.push(right), Some(expected(8)));
        assert_eq!(est.prepare(&text).tokens(), expected(8));
        let range = tokens_range_with_mode(&text, mode);
        let spread = if cfg!(feature = "v3") {
            [expected(9), expected(10), expected(11)]
        } else {
            [expected(5); 3]
        };
        assert_eq!([range.low, range.median, range.high], spread);
        assert_eq!(
            est.prefix_within_tokens(&text, expected(12)) as u64,
            expected(13)
        );
        assert_eq!(est.chat_tokens([Message::new("user", &text)]), expected(14));
        checked += 1;
    }
    assert_eq!(checked, if cfg!(feature = "v3") { 100 } else { 6 });
}
