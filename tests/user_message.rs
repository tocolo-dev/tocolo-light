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
        routes.len()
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
