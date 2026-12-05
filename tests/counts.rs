use lexcount::{Counter, Detail, Error, Options, Quality, artifact, models};
use serde_json::Value;
use std::{collections::HashSet, path::Path};
fn prepare(id: &str) -> Counter {
    Counter::new(id, Options::default()).unwrap()
}

fn vectors(counter: &Counter, key: &str) {
    let data: Value = serde_json::from_str(include_str!("fixtures/vectors.json")).unwrap();
    for (i, text) in data["texts"].as_array().unwrap().iter().enumerate() {
        let result = counter.text(text.as_str().unwrap()).unwrap();
        assert_eq!(
            result.tokens,
            data["counts"][key][i].as_u64().unwrap(),
            "{key} index {i}"
        );
        assert_eq!(result.quality, Quality::Exact);
    }
}
#[test]
fn official_tiktoken_counts() {
    vectors(&prepare("gpt-4o"), "o200k_base");
    vectors(&prepare("text-embedding-3-small"), "cl100k_base");
}

#[test]
fn catalog_integrity() {
    assert!(models().windows(2).all(|w| w[0].id < w[1].id));
    for m in models() {
        assert_eq!(lexcount::model(&m.id).unwrap().id, m.id);
        if let Some(repo) = &m.artifact {
            let p = artifact(repo).unwrap();
            assert_eq!(p.revision.len(), 40);
            assert_eq!(p.sha256.len(), 64);
        }
        assert_eq!(
            m.artifact.is_some(),
            matches!(
                m.backend,
                lexcount::Backend::Artifact | lexcount::Backend::Reference
            )
        );
    }
}
#[test]
fn estimates_are_explicit() {
    for id in [
        "gpt-6.2-astra",
        "claude-opus-5-5",
        "MiniMax-M4",
        "Qwen/Qwen3-8B",
    ] {
        assert_eq!(
            prepare(id).text("こんにちは").unwrap().quality,
            Quality::Estimate
        );
        assert!(matches!(
            Counter::new(
                id,
                Options {
                    cache: None,
                    exact_text: true
                }
            ),
            Err(Error::ExactUnavailable(_))
        ));
    }
    assert!(matches!(
        Counter::new("gpt-4o-invented", Options::default()),
        Err(Error::UnknownModel(_))
    ));
}
#[test]
fn invalid_artifact_never_becomes_estimate() {
    let dir = std::env::temp_dir().join(format!("lexcount-corrupt-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join(&artifact("Qwen/Qwen3-8B").unwrap().sha256);
    std::fs::write(file, b"damaged").unwrap();
    assert!(matches!(
        Counter::new(
            "Qwen/Qwen3-8B",
            Options {
                cache: Some(&dir),
                exact_text: false
            }
        ),
        Err(Error::Artifact(_))
    ));
    std::fs::remove_dir_all(dir).unwrap();
}
#[test]
fn image_reference_examples() {
    for (id, w, h, detail, expected) in [
        ("gpt-4o", 1024, 1024, Detail::High, 765),
        ("gpt-4o", 1024, 1024, Detail::Low, 85),
        ("gpt-4o-mini", 512, 512, Detail::High, 8500),
        ("claude-opus-4-6", 1920, 1080, Detail::Auto, 1560),
        ("claude-opus-4-6", 1075, 1520, Detail::Auto, 1551),
        ("claude-opus-5-5", 1920, 1080, Detail::Auto, 2691),
        ("gpt-6-astra", 1024, 1024, Detail::High, 1229),
        ("gpt-6-astra", 2048, 2048, Detail::High, 3000),
        ("gpt-6-astra", 4096, 512, Detail::High, 2458),
        ("gpt-5.4", 2048, 2048, Detail::Low, 4916),
    ] {
        let result = prepare(id).image(w, h, detail).unwrap();
        assert_eq!(result.tokens, expected, "{id} {w}x{h}");
        assert_eq!(result.quality, Quality::Formula);
    }
}
#[test]
fn media_limits() {
    assert!(prepare("gpt-4o").image(0, 10, Detail::Low).is_err());
    assert!(
        prepare("gpt-6-astra")
            .image(6000, 6000, Detail::Original)
            .is_err()
    );
    assert!(
        prepare("gpt-6-astra")
            .image(6000, 6000, Detail::High)
            .is_ok()
    );
    assert!(prepare("gpt-4o").image(10, 10, Detail::Original).is_err());
    assert!(
        prepare("text-embedding-3-small")
            .image(16, 16, Detail::Auto)
            .is_err()
    );
    assert!(prepare("claude-opus-5-5").pdf(b"broken").is_err());
}
#[test]
#[ignore = "set LEXCOUNT_TEST_CACHE to the fully provisioned artifact directory"]
fn all_pinned_tokenizers_match_reference() {
    let dir = std::env::var("LEXCOUNT_TEST_CACHE").unwrap();
    let mut seen = HashSet::new();
    for model in models() {
        if model.backend == lexcount::Backend::Reference {
            continue;
        }
        let Some(repo) = &model.artifact else {
            continue;
        };
        let hash = &artifact(repo).unwrap().sha256;
        if seen.insert(hash) {
            let c = Counter::new(
                &model.id,
                Options {
                    cache: Some(Path::new(&dir)),
                    exact_text: true,
                },
            )
            .unwrap();
            vectors(&c, hash);
            // Embedding tokenizers often ship caps. Long raw counts must survive them.
            assert!(c.text(&" hello".repeat(2048)).unwrap().tokens > 1000);
        }
    }
}

#[test]
fn files_use_native_media_semantics() {
    let pdf = include_bytes!("fixtures/two-pages.pdf");
    let c = prepare("claude-opus-5-5").pdf(pdf).unwrap();
    assert_eq!((c.pages, c.visual_allowance), (2, 3136));
    assert!(c.extracted_text.as_ref().unwrap().tokens >= 4);
    assert_eq!(
        c.tokens,
        c.visual_allowance + c.extracted_text.unwrap().tokens
    );
    let g = prepare("gemini-2.5-pro").pdf(pdf).unwrap();
    assert_eq!(g.tokens, 516);
    assert!(g.extracted_text.is_none());
    let image = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/square.png");
    assert_eq!(
        prepare("claude-opus-5-5")
            .image_file(image, Detail::Auto)
            .unwrap()
            .tokens,
        4
    );
}

#[test]
#[ignore = "requires a provisioned Qwen/Qwen3-8B tokenizer"]
fn one_provisioned_tokenizer() {
    let dir = std::env::var("LEXCOUNT_TEST_CACHE").unwrap();
    let repo = "Qwen/Qwen3-8B";
    let c = Counter::new(
        repo,
        Options {
            cache: Some(Path::new(&dir)),
            exact_text: true,
        },
    )
    .unwrap();
    vectors(&c, &artifact(repo).unwrap().sha256);
}

#[test]
fn claude_profiles_preserve_boundaries_and_exclude_frame() {
    for (id, text, expected) in [
        ("claude-opus-4-7", " hello", 2),
        ("claude-opus-4-8", " hello", 3),
        ("claude-sonnet-5", "a ", 2),
        ("claude-opus-5", "a ", 1),
        ("claude-opus-5-5", " hello", 3),
        ("claude-opus-4-5", "hello, world", 3),
        ("claude-opus-4-7", "", 0),
    ] {
        let c = prepare(id).text(text).unwrap();
        assert_eq!(c.tokens, expected, "{id}");
        assert_eq!(c.quality, Quality::Estimate);
    }
}

#[test]
#[ignore = "requires the pinned Google SentencePiece cache"]
fn gemini_reference_counts() {
    let dir = std::env::var("LEXCOUNT_TEST_CACHE").unwrap();
    let c = Counter::new(
        "gemini-2.5-pro",
        Options {
            cache: Some(Path::new(&dir)),
            exact_text: false,
        },
    )
    .unwrap();
    let vectors: Value = serde_json::from_str(include_str!("fixtures/vectors.json")).unwrap();
    let key = &artifact("google/gemma_pytorch").unwrap().sha256;
    for (i, t) in vectors["texts"].as_array().unwrap().iter().enumerate() {
        let result = c.text(t.as_str().unwrap()).unwrap();
        assert_eq!(result.tokens, vectors["counts"][key][i].as_u64().unwrap());
        assert_eq!(result.quality, Quality::Estimate);
    }
}
