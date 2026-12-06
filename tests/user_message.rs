use lexcount::{Counter, Error, Options, Quality, models};
use serde_json::Value;
use std::path::Path;

#[test]
fn prompt_requires_supported_model_and_tokenizer() {
    let generic = Counter::new("gpt-4o", Options::default()).unwrap();
    assert!(matches!(
        generic.user_message("x"),
        Err(Error::Unsupported(_))
    ));
    let missing = Counter::new("qwen3.8-max", Options::default()).unwrap();
    assert!(matches!(missing.user_message("x"), Err(Error::Artifact(_))));
    assert!(missing.text("x").is_ok());
}

#[test]
#[ignore = "requires the pinned Qwen and NVIDIA tokenizers"]
fn single_user_counts_match_complete_checkpoint_templates() {
    let cache = std::env::var("LEXCOUNT_TEST_CACHE").unwrap();
    let report: Value =
        serde_json::from_str(include_str!("../docs/user-message-results.json")).unwrap();
    let routes = report["models"].as_object().unwrap();
    assert_eq!(
        models().iter().filter(|m| m.single_user).count(),
        routes.len() + 3 // The Gemini Vertex profiles are checked against public usage below.
    );
    for (id, row) in routes {
        let c = Counter::new(
            id,
            Options {
                cache: Some(Path::new(&cache)),
                exact_text: false,
            },
        )
        .unwrap();
        assert!(c.model().single_user);
        let checkpoint = &report["checkpoints"][row["checkpoint"].as_str().unwrap()];
        for (text, expected) in checkpoint["known_answers"].as_object().unwrap() {
            let count = c.user_message(text);
            if let Some(n) = expected.as_u64() {
                let value = count.unwrap();
                assert_eq!(value.tokens, n, "{id} {text:?}");
                assert_eq!(
                    value.quality,
                    if row["quality"] == "exact" {
                        Quality::Exact
                    } else {
                        Quality::Estimate
                    }
                );
                assert!(
                    value
                        .method
                        .contains(checkpoint["sha256"].as_str().unwrap())
                );
            } else {
                assert!(matches!(count, Err(Error::Invalid(_))));
            }
        }
    }
}

#[test]
#[ignore = "requires the pinned reconstructed Gemini 4 vocabulary"]
fn gemini_vertex_single_user_and_raw_counts() {
    let cache = std::env::var("LEXCOUNT_TEST_CACHE").unwrap();
    let cache = Path::new(&cache);
    for model in ["gemini-4-argon", "gemini-4-carbon", "gemini-4-hydrogen"] {
        let counter = Counter::new(
            model,
            Options {
                cache: Some(cache),
                exact_text: false,
            },
        )
        .unwrap();
        assert!(counter.model().single_user);
        assert_eq!(counter.text("").unwrap().tokens, 0);
        assert!(matches!(counter.user_message(""), Err(Error::Invalid(_))));
        for text in ["7", "7 \r\n\t\u{feff}", "\n\n7"] {
            let count = counter.user_message(text).unwrap();
            assert_eq!(count.tokens, 32);
            assert_eq!(count.quality, Quality::Estimate);
        }
        assert_eq!(
            counter
                .user_message(&format!("{}7", "\n".repeat(31)))
                .unwrap()
                .tokens,
            33
        );
        assert!(counter.text("7\n").unwrap().tokens > counter.text("7").unwrap().tokens);
        assert_eq!(counter.text("a▁b").unwrap().tokens, 5);
        assert_eq!(counter.text("aB").unwrap().tokens, 2);
        assert_eq!(counter.text(&"\r\n".repeat(32)).unwrap().tokens, 2);
        assert!(matches!(
            Counter::new(
                model,
                Options {
                    cache: Some(cache),
                    exact_text: true
                }
            ),
            Err(Error::ExactUnavailable(_))
        ));
    }
}

#[test]
#[ignore = "requires the old pinned Gemma 3 vocabulary"]
fn gemini4_prior_cache_keeps_previous_raw_estimate() {
    let old = lexcount::artifact("google/gemma_pytorch").unwrap();
    let dir = std::env::temp_dir().join(format!("lexcount-previous-gemma-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::copy(
        Path::new(&std::env::var("LEXCOUNT_TEST_CACHE").unwrap()).join(&old.sha256),
        dir.join(&old.sha256),
    )
    .unwrap();
    let counter = Counter::new(
        "gemini-4-argon",
        Options {
            cache: Some(&dir),
            exact_text: false,
        },
    )
    .unwrap();
    assert_eq!(
        counter.text("hi").unwrap().method,
        format!("partial:sentencepiece:{}", old.sha256)
    );
    assert!(matches!(
        counter.user_message("hi"),
        Err(Error::Artifact(_))
    ));
    std::fs::remove_dir_all(dir).unwrap();
}
