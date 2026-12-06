use lexcount::{
    BatchOrder, BatchPlanner, ChatRequest, Counter, ModelLimits, Options, PriceSheet, Usage,
};
use serde::Deserialize;

#[derive(Deserialize)]
struct Example {
    request: ChatRequest,
    tokens: u64,
}

#[test]
fn archived_gpt4o_conversations() {
    let cases: Vec<Example> =
        serde_json::from_str(include_str!("fixtures/openai_chat.json")).unwrap();
    for id in ["gpt-4o-2024-08-06", "gpt-4o", "gpt-4o-mini"] {
        let c = Counter::new(id, Options::default()).unwrap();
        for case in &cases {
            let count = c.chat(&case.request).unwrap();
            assert_eq!(count.tokens, case.tokens);
            assert_eq!(count.quality, lexcount::Quality::Estimate);
        }
    }
}

#[test]
#[ignore = "requires the pinned Ergo tokenizer"]
fn checkpoint_and_gateway_chat() {
    let cache = std::path::PathBuf::from(std::env::var_os("LEXCOUNT_TEST_CACHE").unwrap());
    let pool = lexcount::CounterPool::new(&cache);
    let cases: Vec<Example> =
        serde_json::from_str(include_str!("fixtures/ergo_chat.json")).unwrap();
    for id in [
        "Amazon-FMR/Ergo",
        "Amazon-FMR/Ergo-bf16",
        "Amazon-FMR/Ergo-mxfp8",
        "amazon.ergo-1.0",
        "us.amazon.ergo-1.0",
        "global.amazon.ergo-1.0",
    ] {
        let c = pool.open(id, false).unwrap();
        for case in &cases {
            let count = c.chat(&case.request).unwrap();
            assert_eq!(count.tokens, case.tokens);
            assert_eq!(
                count.quality,
                if id.starts_with("Amazon-") {
                    lexcount::Quality::Exact
                } else {
                    lexcount::Quality::Estimate
                }
            );
        }
    }
}

#[test]
fn rejects_unmodeled_request_fields() {
    let c = Counter::new("gpt-4o", Options::default()).unwrap();
    for req in [
        r#"{"messages":[{"role":"assistant","content":"","tool_calls":[]}]}"#,
        r#"{"messages":[{"role":"user","content":[{"type":"text","text":"foo"}]}]}"#,
        r#"{"messages":[],"response_format":{}}"#,
    ] {
        assert!(serde_json::from_str::<ChatRequest>(req).is_err());
    }
    for req in [
        r#"{"messages":[]}"#,
        r#"{"model":"other","messages":[{"role":"user","content":"x"}]}"#,
    ] {
        assert!(c.chat(&serde_json::from_str(req).unwrap()).is_err());
    }
}

#[test]
fn bounds_are_independent_and_unknown_is_preserved() {
    let limits = ModelLimits {
        context_window: Some(12),
        max_output_tokens: Some(5),
        max_input_tokens: Some(10),
    };
    assert_eq!(limits.check(10, 2).unwrap().fits, Some(true));
    let r = limits.check(10, 5).unwrap();
    assert_eq!(
        (r.fits, r.context_overflow, r.remaining_context),
        (Some(false), Some(3), Some(0))
    );
    assert_eq!(limits.check(1, 6).unwrap().output_overflow, 1);
    let partial = ModelLimits {
        max_input_tokens: Some(5),
        ..Default::default()
    };
    assert_eq!(partial.check(6, 0).unwrap().fits, Some(false));
    assert_eq!(partial.check(5, 0).unwrap().fits, None);
    assert!(limits.check(u64::MAX, 1).is_err());
}

#[test]
fn plan_stably_preserves_indices_and_capacity() {
    let planner = BatchPlanner {
        max_tokens: 10,
        max_items: 2,
        overhead_tokens: 1,
    };
    let items = [3, 6, 5, 4, 9];
    let plan = planner
        .plan(&items, BatchOrder::FirstFitDecreasing)
        .unwrap();
    assert_eq!(
        plan.iter().map(|b| b.items.as_slice()).collect::<Vec<_>>(),
        [&[4][..], &[1, 0], &[2, 3]]
    );
    let plan = planner.plan(&items, BatchOrder::Input).unwrap();
    assert_eq!(
        plan.iter()
            .flat_map(|b| &b.items)
            .copied()
            .collect::<Vec<_>>(),
        [0, 1, 2, 3, 4]
    );
    assert!(
        plan.iter().all(
            |b| b.tokens == 1 + b.items.iter().map(|&j| items[j]).sum::<u64>() && b.tokens <= 10
        )
    );
    assert!(planner.plan(&[10], BatchOrder::Input).is_err());
    assert!(planner.plan(&[], BatchOrder::Input).unwrap().is_empty());
}

#[test]
fn prices_keep_precision_and_refuse_unspecified_rates() {
    let sheet: PriceSheet = serde_json::from_str(
        r#"{"source":"contract","models":{"test":{"cache_read":1,"output":2000000}}}"#,
    )
    .unwrap();
    let usage = Usage {
        cache_read: 1,
        output: 1_000_000,
        ..Default::default()
    };
    assert_eq!(
        sheet.estimate("test", &usage).unwrap().total_usd,
        "2.000000000001"
    );
    assert!(
        sheet
            .estimate(
                "test",
                &Usage {
                    reasoning: 1,
                    ..Default::default()
                }
            )
            .is_err()
    );
    assert!(sheet.estimate("missing", &Usage::default()).is_err());
    let huge = serde_json::from_value::<PriceSheet>(
        serde_json::json!({"source":"test","models":{"x":{"input":u64::MAX,"output":u64::MAX}}}),
    )
    .unwrap();
    assert!(
        huge.estimate(
            "x",
            &Usage {
                input: u64::MAX,
                output: u64::MAX,
                ..Default::default()
            }
        )
        .is_err()
    );
}

#[test]
fn scalar_batch_and_memory_artifact_checks() {
    let c = Counter::new("gpt-4o", Options::default()).unwrap();
    assert_eq!(
        c.text_batch(&["", "hello world", "a\0b"]).unwrap(),
        [0, 2, 3]
    );
    assert!(c.fits("", 0).unwrap());
    assert!(!c.fits("a", 0).unwrap());
    assert!(matches!(
        Counter::from_artifact_bytes("Qwen/Qwen3-8B", b"wrong", true),
        Err(lexcount::Error::Artifact(_))
    ));
}

#[test]
fn text_shaping_preserves_bytes_and_budgets() {
    let counter = Counter::new("openai/gpt-4o", Options::default()).unwrap();
    assert_eq!(counter.model().id, "gpt-4o");
    assert!(lexcount::model("anthropic/gpt-4o").is_none());
    let text = "中文🧪\n\0 cafe\u{301}longlong e e".repeat(20);
    let chunks = counter.chunks(&text, 7).unwrap();
    assert!(
        chunks
            .iter()
            .all(|s| !s.is_empty() && counter.fits(s, 7).unwrap())
    );
    assert_eq!(chunks.concat(), text);
    assert_eq!(counter.truncate("x", 0).unwrap(), "");
    assert!(counter.chunks("x", 0).is_err());
    assert!(counter.chunks("", 0).unwrap().is_empty());
    assert_eq!(counter.truncate(&text, u64::MAX).unwrap(), text);
}

#[cfg(feature = "cli")]
#[test]
#[ignore = "requires the pinned Ergo tokenizer"]
fn pool_retains_verified_snapshot_and_retries_missing_files() {
    use lexcount::{CounterPool, Error, artifact};
    let source = std::path::PathBuf::from(std::env::var_os("LEXCOUNT_TEST_CACHE").unwrap());
    let dir = tempfile::tempdir().unwrap();
    let pool = CounterPool::new(dir.path());
    assert!(pool.open("Amazon-FMR/Ergo", true).is_err());
    let sha = &artifact("Amazon-FMR/Ergo").unwrap().sha256;
    let path = dir.path().join(sha);
    std::fs::copy(source.join(sha), &path).unwrap();
    let first = pool.open("Amazon-FMR/Ergo", true).unwrap();
    let from_bytes =
        Counter::from_artifact_bytes("Amazon-FMR/Ergo", &std::fs::read(&path).unwrap(), true)
            .unwrap();
    std::fs::write(path, b"changed").unwrap();
    assert_eq!(
        first.text_tokens("Hi").unwrap(),
        from_bytes.text_tokens("Hi").unwrap()
    );
    assert_eq!(
        pool.open("Amazon-FMR/Ergo-bf16", true)
            .unwrap()
            .text_tokens("Hi")
            .unwrap(),
        first.text_tokens("Hi").unwrap()
    );
    assert!(matches!(
        CounterPool::new(dir.path()).open("Amazon-FMR/Ergo", true),
        Err(Error::Artifact(_))
    ));
}

#[test]
#[ignore = "requires the pinned Google SDK tokenizer"]
fn gemini_sdk_complete_requests() {
    #[derive(Deserialize)]
    struct Row {
        request: lexcount::GeminiRequest,
        tokens: u64,
    }
    let examples: Vec<Row> =
        serde_json::from_str(include_str!("fixtures/gemini_chat.json")).unwrap();
    let dir = std::env::var_os("LEXCOUNT_TEST_CACHE").unwrap();
    let pool = lexcount::CounterPool::new(dir);
    let mut routes = 0;
    for model in lexcount::models().iter().filter(|m| {
        m.artifact.as_deref() == Some("google/gemma_pytorch")
            && m.backend == lexcount::Backend::Reference
    }) {
        let c = pool.open(&model.id, false).unwrap();
        for row in &examples {
            let v = c.gemini_request(&row.request).unwrap();
            assert_eq!(v.tokens, row.tokens);
            assert_eq!(v.quality, lexcount::Quality::Estimate);
        }
        routes += 1;
    }
    assert_eq!(routes, 16);
}

#[test]
fn anthropic_messages_replays_archived_haiku_usage() {
    #[derive(Deserialize)]
    struct Row {
        request: lexcount::AnthropicMessages,
        tokens: u64,
    }
    let rows: Vec<Row> =
        serde_json::from_str(include_str!("fixtures/anthropic_chat.json")).unwrap();
    let haiku = Counter::new("claude-haiku-4-5-20251001", Options::default()).unwrap();
    for r in rows {
        assert_eq!(
            haiku.anthropic_messages(&r.request).unwrap().tokens,
            r.tokens
        );
    }
    let req=serde_json::from_str(r#"{"messages":[{"role":"user","content":[{"type":"text","text":"hello"}]}],"max_tokens":100}"#).unwrap();
    let fable = Counter::new("claude-fable-5-2", Options::default()).unwrap();
    assert_eq!(
        fable.anthropic_messages(&req).unwrap().tokens,
        fable.user_message("hello").unwrap().tokens
    );
    let long=serde_json::from_str(r#"{"messages":[{"role":"user","content":"hello"},{"role":"assistant","content":"hello"},{"role":"user","content":"next?"}]}"#).unwrap();
    assert!(fable.anthropic_messages(&long).is_err());
    assert!(
        serde_json::from_str::<lexcount::AnthropicMessages>(r#"{"messages":[],"tools":[]}"#)
            .is_err()
    );
}
