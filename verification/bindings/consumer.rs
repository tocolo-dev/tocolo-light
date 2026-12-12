// This is compiled as a downstream crate, outside the Lexcount workspace.
#[test]
fn downstream_qwen_keeps_checkpoint_normalization() {
    use lexcount::{Counter, Options, Quality};
    let path = std::path::PathBuf::from(std::env::var_os("LEXCOUNT_TEST_CACHE").unwrap());
    let counter = Counter::new(
        "Qwen/Qwen3-8B",
        Options {
            cache: Some(&path),
            exact_text: true,
        },
    )
    .unwrap();
    // Pinned Tokenizers 0.22.2 yields [68, 147, 230, 53839] without special tokens.
    // U+05C8 acquired a nonzero combining class after Unicode 16.
    let text = "e\u{05c8}\u{0301}";
    let result = counter.text(text).unwrap();
    assert_eq!(result.quality, Quality::Exact);
    assert_eq!(result.tokens, 4);
    assert!(!counter.fits(text, 3).unwrap());
    assert!(counter.fits(text, 4).unwrap());
}
