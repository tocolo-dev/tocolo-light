use lexcount::{Counter, Quality, model_info};

#[test]
fn only_unknown_snapshots_downgrade_catalog_capabilities() {
    assert!(model_info("anthropic/gpt-4o").is_none());
    for id in [
        "openrouter/openai/GPT-4O",
        "gpt-4o-2024-08-06",
        "alibaba/Qwen3-8B",
    ] {
        let (base, caps) = model_info(id).unwrap();
        assert_eq!(caps, base.capabilities(), "{id}");
        assert_eq!(caps.raw_text.quality_with_cache, Quality::Exact, "{id}");
    }

    for (id, expected_base) in [
        ("gpt-4o-2099-01-01", "gpt-4o"),
        ("openai/gpt-4o-20990101", "gpt-4o"),
        ("Qwen/Qwen3-8B-2099-01-01", "Qwen/Qwen3-8B"),
    ] {
        let (base, caps) = model_info(id).unwrap();
        assert_eq!(base.id, expected_base);
        let mut expected = base.capabilities();
        expected.raw_text.quality_with_cache = Quality::Estimate;
        expected.raw_text.quality_without_cache = Quality::Estimate;
        assert_eq!(caps, expected, "{id}");

        #[cfg(feature = "bundled-openai")]
        {
            let counter = Counter::new(id, lexcount::Options::default()).unwrap();
            assert_eq!(counter.capabilities(), caps, "{id}");
            assert_eq!(counter.text_quality(), Quality::Estimate, "{id}");
        }
    }
}

#[test]
#[ignore = "requires the pinned Qwen3-8B tokenizer"]
fn cached_artifact_cannot_upgrade_an_unknown_snapshot() {
    let cache = std::path::PathBuf::from(std::env::var_os("LEXCOUNT_TEST_CACHE").unwrap());
    let id = "Qwen/Qwen3-8B-2099-01-01";
    let (_, caps) = model_info(id).unwrap();
    let digest = caps.raw_text.artifact_sha256.as_deref().unwrap();
    let bytes = std::fs::read(cache.join(digest)).unwrap();
    let check = |counter: Counter| {
        assert_eq!(counter.text("hello").unwrap().quality, Quality::Estimate);
        assert!(counter.text_method().starts_with("snapshot_alias:"));
        assert!(counter.text_method().ends_with(digest));
        assert_eq!(counter.capabilities(), caps);
    };
    check(Counter::from_artifact_bytes(id, &bytes, false).unwrap());
    #[cfg(feature = "fs")]
    {
        let options = lexcount::Options {
            cache: Some(&cache),
            exact_text: false,
        };
        check(Counter::new(id, options).unwrap());
    }
}

#[cfg(feature = "cli")]
#[test]
fn cli_info_preserves_base_id_and_reports_requested_quality() {
    let output = std::process::Command::new(env!("CARGO_BIN_EXE_lexcount"))
        .args(["info", "openai/gpt-4o-20990101"])
        .output()
        .unwrap();
    assert!(output.status.success());
    let info: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(info["id"], "gpt-4o");
    let raw = &info["capabilities"]["raw_text"];
    assert_eq!(raw["quality_with_cache"], "estimate");
    assert_eq!(raw["quality_without_cache"], "estimate");
}
