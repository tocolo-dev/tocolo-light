// This is compiled as a downstream crate, outside the Tocolo workspace.
#![cfg(test)]

use tocolo::{Counter, Options, Quality};

fn check_count_and_budget(model: &str, cases: &[(&str, u64)]) {
    let path = std::path::PathBuf::from(std::env::var_os("TOCOLO_TEST_CACHE").unwrap());
    let counter = Counter::new(
        model,
        Options {
            cache: Some(&path),
            exact_text: true,
        },
    )
    .unwrap();
    for &(text, expected) in cases {
        let result = counter.text(text).unwrap();
        assert_eq!(result.quality, Quality::Exact);
        assert_eq!(result.tokens, expected, "{model} {text:?}");
        assert!(!counter.fits(text, expected - 1).unwrap());
        assert!(counter.fits(text, expected).unwrap());
        assert_eq!(counter.truncate(text, expected).unwrap(), text);
    }
}

#[test]
fn downstream_qwen_keeps_checkpoint_normalization() {
    // Pinned HF tokenizers 0.22.2 and 0.23.2 without special tokens.
    // U+05C8 acquired a nonzero combining class after Unicode 16.
    check_count_and_budget(
        "Qwen/Qwen3-8B",
        &[
            ("e\u{05c8}\u{0301}", 4), // IDs [68, 147, 230, 53839]
            ("e\u{07fd}\u{0301}", 4), // IDs [68, 155, 121, 53839]
            ("\u{11935}\u{11930}", 6),
            ("e\u{301}", 1),
        ],
    );
}

#[test]
fn downstream_wordpiece_keeps_bert_categories() {
    check_count_and_budget(
        "BAAI/bge-large-en-v1.5",
        &[
            ("a\u{061d}b", 1),  // [UNK]
            ("a\u{111c9}b", 3), // a [UNK] b
            ("\u{0378}", 1),
        ],
    );
}

#[test]
fn downstream_claude_preserves_reference_boundaries() {
    // Local regression witnesses for the two Claude tokenizers.
    for model in ["claude-sonnet-4-6", "claude-sonnet-5-5"] {
        let c = Counter::new(model, Options::default()).unwrap();
        assert_eq!(c.text_tokens("e\u{05c8}\u{0301}").unwrap(), 4);
        assert_eq!(c.text_tokens("가").unwrap(), c.text_tokens("가").unwrap());
    }
}
