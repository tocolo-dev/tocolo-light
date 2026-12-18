use light_text::{Estimator, FAMILY};

#[test]
fn metadata_and_bounds() {
    let model = Estimator::new(FAMILY).unwrap();
    assert!(Estimator::new(&FAMILY.to_ascii_uppercase()).is_some());
    assert!(Estimator::new("unknown-family").is_none());
    for seed in ["a", "🚲", "한글", "30", "\0a!", "π=3.14 "] {
        let input = seed.repeat(140_000_usize.div_ceil(seed.len()));
        for cap in [0usize, 4, 128, 2048, 4096, 32768, 131072] {
            for n in cap.saturating_sub(4)..=cap + 8 {
                let text = &input[..input.floor_char_boundary(n)];
                let record = model.estimate(text);
                assert_eq!(record.quality, "estimate");
                assert_eq!(record.family, FAMILY);
                assert_eq!(record.total_bytes, text.len());
                assert_eq!(record.tokens, model.tokens(text));
                assert_eq!(record.tokens == 0, text.is_empty());
                assert!(record.tokens <= text.len() as u64);
                assert!(record.sampled_bytes <= text.len().min(16384));
                assert_eq!(record.sampled(), record.sampled_bytes < text.len());
            }
        }
    }
}
