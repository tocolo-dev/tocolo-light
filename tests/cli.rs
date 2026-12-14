#![cfg(feature = "cli")]
use serde_json::Value;
use std::{
    io::Write,
    process::{Command, Stdio},
};
fn cmd() -> Command {
    Command::new(env!("CARGO_BIN_EXE_tocolo"))
}
#[test]
fn reads_stdin_without_trimming() {
    let mut child = cmd()
        .args(["text", "gpt-4o"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(b"hello world\n")
        .unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(out.status.success());
    let v: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(v["tokens"], 3);
}
#[test]
#[ignore = "requires cached reranker tokenizer"]
fn rerank_counts_formatted_input_without_truncating() {
    let cache = std::env::var("TOCOLO_TEST_CACHE").unwrap();
    let mut child = cmd()
        .args([
            "--cache",
            &cache,
            "rerank-pair",
            "nlpai-lab/KURE-Reranker-nano",
            "한글[SEP]",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(b"<s>\t</s>\0<mask>")
        .unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(out.status.success());
    let value: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(value["tokens"], 15);
    assert_eq!(value["quality"], "exact");
}

#[test]
fn strict_proxy_returns_failure() {
    let out = cmd()
        .args(["--exact-text", "text", "claude-opus-5-5", "hello"])
        .output()
        .unwrap();
    assert!(!out.status.success());
    assert!(out.stdout.is_empty());
    assert!(!out.stderr.is_empty());
}

#[test]
fn audio_command_counts_samples_with_direction() {
    let out = cmd()
        .args(["audio", "gpt-realtime-2", "24000", "24000", "output"])
        .output()
        .unwrap();
    assert!(out.status.success());
    let v: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(v["tokens"], 20);
    assert_eq!(v["quality"], "estimate");
}

#[test]
fn cache_prune_preview_matches_execution_and_protects_unrelated_data() {
    let dir = tempfile::tempdir().unwrap();
    let cache = dir.path();
    let blocked = cache.join(&tocolo::artifact("Qwen/Qwen3-8B").unwrap().sha256);
    std::fs::create_dir(&blocked).unwrap();
    std::fs::write(blocked.join("keep"), "retained").unwrap();
    let obsolete = "a".repeat(64);
    std::fs::write(cache.join(&obsolete), "obsolete").unwrap();
    let protected = [
        "notes.txt",
        "backup.lxcb",
        &"x".repeat(64),
        ".tocolo-tmp-fresh",
    ];
    for file in protected {
        std::fs::write(cache.join(file), "important").unwrap();
    }
    let prune = |args: &[&str]| {
        let result = cmd()
            .arg("--cache")
            .arg(cache)
            .args(["cache", "prune"])
            .args(args)
            .output()
            .unwrap();
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        serde_json::from_slice::<Value>(&result.stdout).unwrap()
    };
    let preview = prune(&["--dry-run"]);
    assert_eq!(preview["would_remove"], serde_json::json!([obsolete]));
    assert_eq!(preview["removed_count"], 0);
    assert_eq!(preview["reclaimed_bytes"], 0);
    assert!(cache.join(&obsolete).exists());
    let result = prune(&[]);
    assert_eq!(preview["would_remove"], result["removed"]);
    assert_eq!(result["reclaimed_bytes"], 8);
    assert!(!cache.join(&obsolete).exists());
    assert_eq!(std::fs::read(blocked.join("keep")).unwrap(), b"retained");
    for file in protected {
        assert_eq!(std::fs::read(cache.join(file)).unwrap(), b"important");
    }
}

#[test]
fn cache_rejects_bad_import_without_replacing_previous_bytes() {
    let dir = tempfile::tempdir().unwrap();
    let pin = tocolo::artifact("Qwen/Qwen3-8B").unwrap();
    let dest = dir.path().join(&pin.sha256);
    std::fs::write(&dest, b"existing").unwrap();
    let bad = dir.path().join("wrong.json");
    std::fs::write(&bad, b"new bad bytes").unwrap();
    let result = cmd()
        .arg("--cache")
        .arg(dir.path())
        .args(["cache", "install", "Qwen/Qwen3-8B", "--file"])
        .arg(bad)
        .output()
        .unwrap();
    assert!(!result.status.success());
    assert_eq!(std::fs::read(&dest).unwrap(), b"existing");
    let status = cmd()
        .arg("--cache")
        .arg(dir.path())
        .args(["cache", "status", "Qwen/Qwen3-8B"])
        .output()
        .unwrap();
    assert!(status.status.success());
    assert_eq!(
        serde_json::from_slice::<Value>(&status.stdout).unwrap()["verified"],
        false
    );

    // Verify exits non-zero when corrupt artifacts are present while still emitting JSON,
    // and prune preserves unrelated files even when verify lists them as orphans.
    std::fs::write(dir.path().join("stray.tmp"), b"junk").unwrap();
    let verify = cmd()
        .arg("--cache")
        .arg(dir.path())
        .args(["cache", "verify"])
        .output()
        .unwrap();
    assert!(!verify.status.success());
    let v: Value = serde_json::from_slice(&verify.stdout).unwrap();
    assert_eq!(v["corrupt_count"], 1);
    assert_eq!(v["orphaned_count"], 2);

    let prune = cmd()
        .arg("--cache")
        .arg(dir.path())
        .args(["cache", "prune"])
        .output()
        .unwrap();
    assert!(prune.status.success());
    let p: Value = serde_json::from_slice(&prune.stdout).unwrap();
    assert_eq!(p["removed_count"], 1);
    assert!(!dest.exists());
    assert_eq!(
        std::fs::read(dir.path().join("wrong.json")).unwrap(),
        b"new bad bytes"
    );
    assert_eq!(
        std::fs::read(dir.path().join("stray.tmp")).unwrap(),
        b"junk"
    );

    let verify_clean = cmd()
        .arg("--cache")
        .arg(dir.path())
        .args(["cache", "verify"])
        .output()
        .unwrap();
    assert!(verify_clean.status.success());
    let vc: Value = serde_json::from_slice(&verify_clean.stdout).unwrap();
    assert_eq!(vc["corrupt_count"], 0);
}

#[test]
#[ignore = "requires TOCOLO_TEST_CACHE with Qwen/Qwen3-8B"]
fn cache_bundle_and_import_airgapped_roundtrip() {
    let cache = std::env::var("TOCOLO_TEST_CACHE").unwrap();
    let stage = tempfile::tempdir().unwrap();
    let bundle = stage.path().join("airgap.lxc");
    let target_cache = stage.path().join("offline_cache");

    let packed = cmd()
        .args(["--cache", &cache, "cache", "bundle", "-o"])
        .arg(&bundle)
        .arg("Qwen/Qwen3-8B")
        .output()
        .unwrap();
    assert!(
        packed.status.success(),
        "{}",
        String::from_utf8_lossy(&packed.stderr)
    );
    let pv: Value = serde_json::from_slice(&packed.stdout).unwrap();
    assert_eq!(pv["artifact_count"], 1);

    let imported = cmd()
        .arg("--cache")
        .arg(&target_cache)
        .args(["cache", "import"])
        .arg(&bundle)
        .output()
        .unwrap();
    assert!(
        imported.status.success(),
        "{}",
        String::from_utf8_lossy(&imported.stderr)
    );
    let iv: Value = serde_json::from_slice(&imported.stdout).unwrap();
    assert_eq!(iv["imported_count"], 1);

    let counted = cmd()
        .arg("--cache")
        .arg(&target_cache)
        .args(["--exact-text", "text", "Qwen/Qwen3-8B", "hello world"])
        .output()
        .unwrap();
    assert!(counted.status.success());
    let cv: Value = serde_json::from_slice(&counted.stdout).unwrap();
    assert_eq!(cv["tokens"], 2);
    assert_eq!(cv["quality"], "exact");
}

#[test]
fn compare_json_and_table() {
    let cmp = cmd()
        .args([
            "compare",
            "gpt-4o,claude-sonnet-4-6",
            "Hello world, compare token counts!",
            "--output-tokens",
            "100",
        ])
        .output()
        .unwrap();
    assert!(
        cmp.status.success(),
        "{}",
        String::from_utf8_lossy(&cmp.stderr)
    );
    let rows: Vec<Value> = serde_json::from_slice(&cmp.stdout).unwrap();
    assert_eq!(rows.len(), 2);
    assert_eq!(rows[0]["model"], "gpt-4o");
    assert_eq!(rows[1]["model"], "claude-sonnet-4-6");
    assert!(rows[0]["estimated_cost_usd"].is_string());

    let tbl = cmd()
        .args(["compare", "gpt-4o", "hello", "--table"])
        .output()
        .unwrap();
    assert!(tbl.status.success());
    let tbl_str = String::from_utf8(tbl.stdout).unwrap();
    assert!(tbl_str.contains("| Model | Tokens |"));
    assert!(tbl_str.contains("| gpt-4o | 1 |"));
}

#[test]
fn batch_jsonl_accepts_openai_raw_and_text_inputs() {
    let dir = tempfile::tempdir().unwrap();
    let jsonl = dir.path().join("batch.jsonl");
    std::fs::write(
        &jsonl,
        concat!(
            "{\"custom_id\":\"r1\",\"method\":\"POST\",\"url\":\"/v1/chat/completions\",\"body\":{\"messages\":[{\"role\":\"user\",\"content\":\"hello world\"}]}}\n",
            "{\"messages\":[{\"role\":\"user\",\"content\":\"second prompt here\"}]}\n",
            "{\"text\":\"raw text row\"}\n",
        ),
    )
    .unwrap();
    let batch = cmd()
        .args(["batch-jsonl", "gpt-4o"])
        .arg(&jsonl)
        .args(["--output-tokens-per-item", "50"])
        .output()
        .unwrap();
    assert!(
        batch.status.success(),
        "{}",
        String::from_utf8_lossy(&batch.stderr)
    );
    let bv: Value = serde_json::from_slice(&batch.stdout).unwrap();
    assert_eq!(bv["items"], 3);
    assert!(bv["total_input_tokens"].as_u64().unwrap() > 10);
    assert_eq!(bv["total_output_tokens"], 150);
    assert!(bv["estimated_cost"]["total_usd"].is_string());
}

#[test]
fn trim_request_reads_stdin() {
    let mut child = cmd()
        .args([
            "trim-request",
            "gpt-4o",
            "--max-tokens",
            "35",
            "--reserved-output",
            "5",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let req = serde_json::json!({
        "system": [{"type": "text", "text": "Be terse."}],
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": "Old turn one with extra words to force trimming."}]},
            {"role": "assistant", "content": [{"type": "text", "text": "Old reply one with extra words too."}]},
            {"role": "user", "content": [{"type": "text", "text": "Latest?"}]}
        ]
    });
    child
        .stdin
        .take()
        .unwrap()
        .write_all(req.to_string().as_bytes())
        .unwrap();
    let trimmed = child.wait_with_output().unwrap();
    assert!(
        trimmed.status.success(),
        "{}",
        String::from_utf8_lossy(&trimmed.stderr)
    );
    let tv: Value = serde_json::from_slice(&trimmed.stdout).unwrap();
    assert!(tv["count"]["total"].as_u64().unwrap() <= 30);
    assert!(tv["dropped_messages"].as_u64().unwrap() >= 1);
}

#[test]
fn profile_json_and_table() {
    let req = serde_json::json!({
        "system": [{"type": "text", "text": "You are a careful code reviewer."}],
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": "Review this small function."}]},
            {"role": "assistant", "content": [{"type": "text", "text": "Looks clean and well structured."}]}
        ],
        "tools": [
            {
                "name": "run_tests",
                "description": "Execute the workspace test suite and return failing cases.",
                "parameters": {"type": "object", "properties": {"filter": {"type": "string"}}}
            }
        ]
    });
    let mut child = cmd()
        .args(["profile", "gpt-4o"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(req.to_string().as_bytes())
        .unwrap();
    let prof_out = child.wait_with_output().unwrap();
    assert!(
        prof_out.status.success(),
        "{}",
        String::from_utf8_lossy(&prof_out.stderr)
    );
    let pv: Value = serde_json::from_slice(&prof_out.stdout).unwrap();
    assert_eq!(pv["model"], "gpt-4o");
    assert!(pv["total"].as_u64().unwrap() > 20);
    assert!(pv["sections"].as_array().unwrap().len() >= 4);
    assert!(pv["estimated_cost"]["total_usd"].is_string());

    let mut tbl_child = cmd()
        .args(["profile", "gpt-4o", "--table"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    tbl_child
        .stdin
        .take()
        .unwrap()
        .write_all(req.to_string().as_bytes())
        .unwrap();
    let tbl_out = tbl_child.wait_with_output().unwrap();
    assert!(tbl_out.status.success());
    let tbl_str = String::from_utf8(tbl_out.stdout).unwrap();
    assert!(tbl_str.contains("| Section | Kind | Tokens |"));
    assert!(tbl_str.contains("tool:run_tests"));
}

#[test]
fn count_dir_respects_filters_budgets_and_sampling() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(
        dir.path().join(".gitignore"),
        "*.log\nignored_dir/\n!keep.log\n",
    )
    .unwrap();
    std::fs::create_dir_all(dir.path().join("src")).unwrap();
    std::fs::create_dir_all(dir.path().join("ignored_dir")).unwrap();
    std::fs::write(
        dir.path().join("src/main.rs"),
        "fn main() { println!(\"hello world\"); }\n",
    )
    .unwrap();
    std::fs::write(
        dir.path().join("README.md"),
        "# Demo\n\nSome documentation words.\n",
    )
    .unwrap();
    std::fs::write(
        dir.path().join("skip.log"),
        "should be ignored by gitignore",
    )
    .unwrap();
    std::fs::write(dir.path().join("keep.log"), "negated rule keeps this file").unwrap();
    std::fs::write(dir.path().join("ignored_dir/secret.rs"), "fn nope() {}").unwrap();
    std::fs::write(dir.path().join("blob.bin"), [0u8, 1, 2, 3, 255]).unwrap();

    let out = cmd()
        .args(["count-dir", "gpt-4o"])
        .arg(dir.path())
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let dv: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(dv["files_counted"], 3); // src/main.rs, README.md, keep.log
    assert_eq!(dv["skipped_binary"], 1);
    let paths: Vec<&str> = dv["files"]
        .as_array()
        .unwrap()
        .iter()
        .map(|f| f["path"].as_str().unwrap())
        .collect();
    assert!(paths.contains(&"src/main.rs"));
    assert!(paths.contains(&"README.md"));
    assert!(paths.contains(&"keep.log"));
    assert!(!paths.contains(&"skip.log"));
    assert!(!paths.contains(&"ignored_dir/secret.rs"));

    // --ext rs filters to Rust files only
    let ext_out = cmd()
        .args(["count-dir", "gpt-4o"])
        .arg(dir.path())
        .args(["--ext", "rs"])
        .output()
        .unwrap();
    assert!(ext_out.status.success());
    let ev: Value = serde_json::from_slice(&ext_out.stdout).unwrap();
    assert_eq!(ev["files_counted"], 1);
    assert_eq!(ev["files"][0]["path"], "src/main.rs");

    // --budget 1 exits non-zero when exceeded
    let over = cmd()
        .args(["count-dir", "gpt-4o"])
        .arg(dir.path())
        .args(["--budget", "1"])
        .output()
        .unwrap();
    assert!(!over.status.success());
    let ov: Value = serde_json::from_slice(&over.stdout).unwrap();
    assert_eq!(ov["budget_fits"], false);

    let dir_samp = cmd()
        .args(["count-dir", "gpt-4o"])
        .arg(dir.path())
        .args(["--sampled", "--max-error", "0.01"])
        .output()
        .unwrap();
    assert!(dir_samp.status.success());
    let dsv: Value = serde_json::from_slice(&dir_samp.stdout).unwrap();
    assert_eq!(dsv["total_tokens"], dv["total_tokens"]);
}

#[test]
fn token_spans_exposes_offsets() {
    let spans = cmd()
        .args(["token-spans", "gpt-4o", "hello world"])
        .output()
        .unwrap();
    assert!(spans.status.success());
    let sv: Value = serde_json::from_slice(&spans.stdout).unwrap();
    assert_eq!(sv, serde_json::json!([[0, 5], [5, 11]]));
}

#[test]
fn text_allows_registered_special_tokens() {
    let sp_out = cmd()
        .args([
            "text",
            "gpt-4o",
            "hello <|endoftext|> world",
            "--special",
            "allow-all",
        ])
        .output()
        .unwrap();
    assert!(sp_out.status.success());
    let spv: Value = serde_json::from_slice(&sp_out.stdout).unwrap();
    assert_eq!(spv["tokens"], 4);
}

#[test]
fn estimate_falls_back_for_short_text() {
    let est_samp = cmd()
        .args(["estimate", "gpt-4o", "hello world"])
        .output()
        .unwrap();
    assert!(est_samp.status.success());
    let esv: Value = serde_json::from_slice(&est_samp.stdout).unwrap();
    assert_eq!(esv["tokens"], 2);
    assert_eq!(esv["lower_bound_95"], 2);
    assert_eq!(esv["upper_bound_95"], 2);
    assert_eq!(esv["exact_fallback"], true);
}

#[test]
fn file_and_directory_sampling_read_large_utf8_text() {
    let dir = tempfile::tempdir().unwrap();
    let big_file = dir.path().join("large_corpus.txt");
    let big_text = "fn tokenize_line(s: &str) -> usize { s.split_whitespace().count() }\nThe quick brown fox jumps over the lazy dog. 日本語テスト\n".repeat(4_000);
    std::fs::write(&big_file, &big_text).unwrap();
    let est_file = cmd()
        .args(["estimate", "gpt-4o", "--file"])
        .arg(&big_file)
        .output()
        .unwrap();
    assert!(
        est_file.status.success(),
        "{}",
        String::from_utf8_lossy(&est_file.stderr)
    );
    let efv: Value = serde_json::from_slice(&est_file.stdout).unwrap();
    assert_eq!(efv["exact_fallback"], false);
    assert_eq!(efv["total_bytes"].as_u64().unwrap(), big_text.len() as u64);
    assert!(efv["tokens"].as_u64().unwrap() > 10_000);

    let dir_big_samp = cmd()
        .args(["count-dir", "gpt-4o"])
        .arg(dir.path())
        .args(["--sampled", "--max-error", "0.02"])
        .output()
        .unwrap();
    assert!(dir_big_samp.status.success());
    let dbsv: Value = serde_json::from_slice(&dir_big_samp.stdout).unwrap();
    assert!(dbsv["total_tokens"].as_u64().unwrap() > 10_000);
}

#[test]
fn count_dir_handles_unicode_escapes_and_rejects_invalid_error_limits() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join(".tocoloignore"), "\\é\n").unwrap();
    let ign_ok = cmd()
        .args(["count-dir", "gpt-4o"])
        .arg(dir.path())
        .output()
        .unwrap();
    assert!(ign_ok.status.success());

    let bad_err = cmd()
        .args(["count-dir", "gpt-4o"])
        .arg(dir.path())
        .args(["--sampled", "--max-error", "2.0"])
        .output()
        .unwrap();
    assert!(!bad_err.status.success());
}

#[test]
fn batch_jsonl_counts_tools_and_embeddings() {
    let dir = tempfile::tempdir().unwrap();
    let anth_jsonl = dir.path().join("anthropic_batch.jsonl");
    std::fs::write(
        &anth_jsonl,
        "{\"params\":{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"tools\":[{\"name\":\"search\",\"description\":\"Find docs\",\"input_schema\":{\"type\":\"object\",\"properties\":{\"query\":{\"type\":\"string\",\"description\":\"search query text\"}}}}]}}\n",
    )
    .unwrap();
    let anth_out = cmd()
        .args(["batch-jsonl", "claude-sonnet-4-6"])
        .arg(&anth_jsonl)
        .output()
        .unwrap();
    assert!(anth_out.status.success());
    let av: Value = serde_json::from_slice(&anth_out.stdout).unwrap();
    assert!(
        av["total_input_tokens"].as_u64().unwrap() > 350,
        "Anthropic input_schema should be counted, got {av}"
    );

    let emb_jsonl = dir.path().join("embeddings_batch.jsonl");
    std::fs::write(
        &emb_jsonl,
        "{\"custom_id\":\"e1\",\"url\":\"/v1/embeddings\",\"body\":{\"input\":\"hello world\"}}\n",
    )
    .unwrap();
    let emb_out = cmd()
        .args(["batch-jsonl", "text-embedding-3-small"])
        .arg(&emb_jsonl)
        .output()
        .unwrap();
    assert!(emb_out.status.success());
    let ev: Value = serde_json::from_slice(&emb_out.stdout).unwrap();
    assert_eq!(ev["total_input_tokens"], 2);

    std::fs::write(
        &emb_jsonl,
        r#"{"request":{"content":{"parts":[{"text":"hello"}]}}}"#,
    )
    .unwrap();
    let gemini = cmd()
        .args(["batch-jsonl", "gemini-embedding-2"])
        .arg(&emb_jsonl)
        .output()
        .unwrap();
    assert!(gemini.status.success(), "{:?}", gemini.stderr);
    let counts: Value = serde_json::from_slice(&gemini.stdout).unwrap();
    assert_eq!(counts["total_input_tokens"], 1);
}

#[test]
fn count_dir_respects_parent_ignore_escapes_and_validates_flags() {
    let repo_dir = tempfile::tempdir().unwrap();
    std::fs::create_dir(repo_dir.path().join(".git")).unwrap();
    std::fs::write(
        repo_dir.path().join(".gitignore"),
        "\\#hash.txt\nignored_from_parent.txt\n[!a].txt\n[[...slug]]\n",
    )
    .unwrap();
    let sub = repo_dir.path().join("sub");
    std::fs::create_dir(&sub).unwrap();
    std::fs::write(sub.join("#hash.txt"), "should be ignored").unwrap();
    std::fs::write(sub.join("ignored_from_parent.txt"), "should be ignored too").unwrap();
    std::fs::write(sub.join("a.txt"), "kept").unwrap();
    std::fs::write(sub.join("b.txt"), "ignored by [!a].txt").unwrap();
    let sub_out = cmd()
        .args(["count-dir", "gpt-4o"])
        .arg(&sub)
        .output()
        .unwrap();
    assert!(sub_out.status.success());
    let sv: Value = serde_json::from_slice(&sub_out.stdout).unwrap();
    assert_eq!(
        sv["files_counted"], 1,
        "expected only a.txt counted, got {sv}"
    );

    let empty_ext = cmd()
        .args(["count-dir", "gpt-4o"])
        .arg(&sub)
        .args(["--ext", ""])
        .output()
        .unwrap();
    assert!(!empty_ext.status.success());

    let conflict_cmp = cmd()
        .args(["compare", "gpt-4o", "inline text", "--file"])
        .arg(sub.join("a.txt"))
        .output()
        .unwrap();
    assert!(!conflict_cmp.status.success());
}

#[test]
fn cost_applies_batch_prices_to_file_and_stdin() {
    let dir = tempfile::tempdir().unwrap();
    let batch_sheet = dir.path().join("batch_prices.json");
    std::fs::write(
        &batch_sheet,
        r#"{"source":"test","models":{"gpt-4o":{"input":2500000,"output":10000000,"batch_discount_bps":5000}}}"#,
    )
    .unwrap();
    let usage_file = dir.path().join("usage.json");
    std::fs::write(&usage_file, r#"{"input":1000}"#).unwrap();
    let cost_batch = cmd()
        .args(["cost", "gpt-4o", "--file"])
        .arg(&usage_file)
        .args(["--batch", "--price-sheet"])
        .arg(&batch_sheet)
        .output()
        .unwrap();
    assert!(
        cost_batch.status.success(),
        "{}",
        String::from_utf8_lossy(&cost_batch.stderr)
    );
    let cbv: Value = serde_json::from_slice(&cost_batch.stdout).unwrap();
    assert_eq!(cbv["tier"], "batch");
    assert_eq!(cbv["total_trillionths_usd"], "1250000000");
}

#[test]
fn estimate_validates_stratum_limits() {
    let est_small_strata = cmd()
        .args(["estimate", "gpt-4o", "hello world", "--max-strata", "16"])
        .output()
        .unwrap();
    assert!(
        est_small_strata.status.success(),
        "{}",
        String::from_utf8_lossy(&est_small_strata.stderr)
    );
}

#[test]
fn malformed_anthropic_fields_are_not_silently_retried_as_chat() {
    use serde_json::json;
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("row.jsonl");
    for mut row in [
        json!({"system":false}),
        json!({"system":[{}]}),
        json!({"mcp_servers":"bad"}),
        json!({"thread":{"type":"continue","previous_message_id":"msg_private"}}),
    ] {
        row["messages"] = json!([{"role":"user","content":"hello"}]);
        std::fs::write(&path, row.to_string()).unwrap();
        for command in ["profile", "batch-jsonl", "anthropic-messages"] {
            let mut c = cmd();
            c.args([command, "claude-sonnet-4-6"]);
            if command != "batch-jsonl" {
                c.arg("--file");
            }
            assert!(
                !c.arg(&path).output().unwrap().status.success(),
                "{command} accepted {row}"
            );
        }
    }
}

#[test]
fn cache_breakpoints_alone_do_not_discount_quoted_input() {
    use serde_json::json;
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("messages.jsonl");
    let sheet = dir.path().join("rates.json");
    let model = "claude-sonnet-4-6";
    std::fs::write(
        &sheet,
        json!({"source":"example","models":{(model):{
            "input":10,"cache_read":1,"long_context_threshold":7,"long_input":20,"long_cache_read":2
        }}})
        .to_string(),
    )
    .unwrap();
    let run = |command: &str, model: &str| {
        let mut c = cmd();
        c.args([command, model]);
        if command != "anthropic-messages" && model == "claude-sonnet-4-6" {
            c.arg("--price-sheet").arg(&sheet);
        }
        if command == "batch-jsonl" {
            c.arg("--standard-pricing");
        } else {
            c.arg("--file");
        }
        let output = c.arg(&path).output().unwrap();
        assert!(output.status.success(), "{command} {output:?}");
        serde_json::from_slice::<Value>(&output.stdout).unwrap()
    };
    for marker in [json!({"type":"ephemeral"}), json!({})] {
        let row = json!({"messages":[{"role":"user","content":"hi"}],"cache_control": marker});
        std::fs::write(&path, row.to_string()).unwrap();
        let count = run("anthropic-messages", model);
        let profile = run("profile", model);
        let batch = run("batch-jsonl", model);
        let total = count["total"].as_u64().unwrap();
        assert!(total > 7);
        assert_eq!(
            batch["cacheable_input_tokens"],
            count["cached_input_tokens"]
        );
        assert_eq!(
            count["cached_input_tokens"].is_number(),
            marker.get("type").is_some()
        );
        assert_eq!(batch["estimated_cost"], profile["estimated_cost"]);
        assert_eq!(batch["estimated_cost"]["tier"], "long_context");
        assert_eq!(
            batch["estimated_cost"]["total_trillionths_usd"],
            (total * 20).to_string()
        );
        if marker.get("type").is_some() {
            assert!(
                profile["warnings"][0]
                    .as_str()
                    .unwrap()
                    .contains("cache reads")
            );
            assert!(
                batch["warnings"][0]
                    .as_str()
                    .unwrap()
                    .contains("cache reads")
            );
        }
    }
    let zero = json!({
        "system":[{"type":"text","text":" ","cache_control":{"type":"ephemeral"}}],
        "messages":[{"role":"user","content":"hello"}]
    });
    std::fs::write(&path, zero.to_string()).unwrap();
    let batch = run("batch-jsonl", "claude-sonnet-5-5");
    assert_eq!(batch["cacheable_input_tokens"], 0);
    assert!(
        batch["warnings"][0]
            .as_str()
            .unwrap()
            .contains("cache reads")
    );
}

#[test]
fn claude_profiles_preserve_forced_tool_choice_and_thinking_warnings() {
    use serde_json::json;
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("messages.json");
    let messages = json!([{"role":"user","content":[{"type":"text","text":"hi"}]}]);
    let probe = |payload: Value| {
        std::fs::write(&path, payload.to_string()).unwrap();
        let run = |command: &str| {
            let mut c = cmd();
            c.args([command, "claude-sonnet-4-6"]);
            if command != "batch-jsonl" {
                c.arg("--file");
            }
            let output = c.arg(&path).output().unwrap();
            assert!(output.status.success(), "{command} {output:?}");
            serde_json::from_slice::<Value>(&output.stdout).unwrap()
        };
        let native = run("anthropic-messages");
        let profile = run("profile");
        assert_eq!(profile["breakdown"], native["breakdown"]);
        assert_eq!(profile["warnings"], native["warnings"]);
        assert_eq!(run("batch-jsonl")["total_input_tokens"], native["total"]);
        profile
    };
    let edits = probe(json!({
        "messages":messages,
        "context_management":{"edits":[{"type":"clear_tool_uses_20250919"}]}
    }));
    assert_eq!(
        edits["warnings"],
        json!(["anthropic_context_management_not_counted"])
    );
    let forced = probe(json!({
        "messages":messages,
        "tools":[{"name":"x","input_schema":{"type":"object"}}],
        "tool_choice":{"type":"tool","name":"x"}
    }));
    let overhead = forced["sections"]
        .as_array()
        .unwrap()
        .iter()
        .find(|s| s["label"] == "tools_overhead")
        .unwrap();
    // Forced selection renders the one-token tool name once outside the body.
    assert_eq!(overhead["tokens"], 589 + 2 + 1);
    let thinking =
        probe(json!({"messages":messages,"thinking":{"type":"enabled","budget_tokens":1024}}));
    assert_eq!(
        thinking["warnings"][0],
        "anthropic_manual_thinking_overhead_estimated"
    );
    let serial = probe(json!({
        "messages":messages,
        "tools":[{"name":"x","input_schema":{"type":"object"}}],
        "tool_choice":{"type":"auto","disable_parallel_tool_use":true}
    }));
    assert_eq!(
        serial["warnings"][0],
        "anthropic_parallel_tool_use_configuration_not_counted"
    );
}

#[test]
fn legacy_and_current_anthropic_formats_survive_autodetection() {
    use serde_json::json;
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("message.json");
    let format = json!({"type":"json_schema","schema":{"type":"object","properties":{}}});
    let input = json!({"messages":[{"role":"user","content":"hi"}]});
    let mut current = input.clone();
    current["output_config"] = json!({"format":format});
    let mut legacy = input;
    legacy["output_format"] = format;
    let run = |command: &str, request: &Value| {
        std::fs::write(&path, request.to_string()).unwrap();
        let mut c = cmd();
        c.args([command, "claude-sonnet-4-6"]);
        if command != "batch-jsonl" {
            c.arg("--file");
        }
        c.arg(&path).output().unwrap()
    };
    let expected = run("anthropic-messages", &current);
    assert!(expected.status.success(), "{expected:?}");
    let expected: Value = serde_json::from_slice(&expected.stdout).unwrap();
    assert!(expected["breakdown"]["response_format"].as_u64().unwrap() > 0);
    for payload in [&current, &legacy] {
        let profile = run("profile", payload);
        let batch = run("batch-jsonl", payload);
        assert_eq!(
            serde_json::from_slice::<Value>(&profile.stdout).unwrap()["breakdown"],
            expected["breakdown"]
        );
        assert_eq!(
            serde_json::from_slice::<Value>(&batch.stdout).unwrap()["total_input_tokens"],
            expected["total"]
        );
    }
    legacy["output_config"] = current["output_config"].clone();
    for command in ["profile", "batch-jsonl"] {
        assert!(!run(command, &legacy).status.success());
    }
}

#[test]
fn profile_preserves_tools_and_output_schema() {
    let dir = tempfile::tempdir().unwrap();
    let anth_prof = dir.path().join("anth_prof.json");
    std::fs::write(
        &anth_prof,
        r#"{"messages":[{"role":"user","content":"hi"}],"tools":[{"name":"search","description":"Find docs","input_schema":{"type":"object","properties":{"query":{"type":"string"}}}}]}"#,
    )
    .unwrap();
    let prof_out = cmd()
        .args(["profile", "claude-sonnet-4-6", "--file"])
        .arg(&anth_prof)
        .output()
        .unwrap();
    assert!(
        prof_out.status.success(),
        "{}",
        String::from_utf8_lossy(&prof_out.stderr)
    );
    let pv: Value = serde_json::from_slice(&prof_out.stdout).unwrap();
    assert!(pv["breakdown"]["tools"].as_u64().unwrap() > 0);
}

#[test]
fn chat_fields_survive_profile_and_batch_autodetection() {
    use base64::{Engine as _, engine::general_purpose::STANDARD};
    use serde_json::json;
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("requests.jsonl");
    let run = |command: &str, model: &str, request: &Value| {
        std::fs::write(&path, request.to_string()).unwrap();
        let mut c = cmd();
        c.args([command, model]);
        if command == "batch-jsonl" {
            c.arg("--standard-pricing");
        } else {
            c.arg("--file");
        }
        c.arg(&path).output().unwrap()
    };
    let user = json!({"role":"user","content":[{"type":"text","text":"hello"}]});
    let canonical = json!({
        "model":"gpt-4o", "custom_id":"row-1", "messages":[user],
        "system":[{"type":"text","text":"Be concise."}],
        "tools":[{"name":"find","parameters":{"type":"object"}}]
    });
    for operation in ["profile", "batch-jsonl"] {
        let out = run(operation, "gpt-4o", &canonical);
        assert!(out.status.success(), "{operation} {out:?}");
    }
    // Anthropic examples identify the source even without an input schema.
    // Preserve the warning when estimating for a different provider.
    let examples = json!({
        "messages":[user],
        "tools":[{"name":"find","input_examples":[{"city":"서울"}]}]
    });
    for (target, warning) in [
        (
            "claude-sonnet-4-6",
            "anthropic_tool_examples_format_estimated",
        ),
        ("gpt-4o", "anthropic_tool_examples_not_counted"),
    ] {
        let output = |operation| {
            let out = run(operation, target, &examples);
            assert!(out.status.success(), "{operation} {target} {out:?}");
            serde_json::from_slice::<Value>(&out.stdout).unwrap()
        };
        let profile = output("profile");
        let batch = output("batch-jsonl");
        assert!(
            profile["warnings"]
                .as_array()
                .unwrap()
                .iter()
                .any(|w| w == warning)
        );
        assert_eq!(batch["warning_lines"], json!([1]));
        assert_eq!(batch["total_input_tokens"], profile["total"]);
    }
    let assistant = json!({"role":"assistant","content":[{"type":"text","text":"ok"}]});
    let mut reasoning = assistant.clone();
    reasoning["reasoning_content"] = json!("one two three four five six seven");
    let mut call = assistant.clone();
    call["function_call"] = json!({"name":"lookup","arguments":"{}"});
    let split = json!({"role":"user","content":[
        {"type":"text","text":"hel"}, {"type":"text","text":"lo"}
    ]});
    let photo = STANDARD.encode(include_bytes!("fixtures/square.png"));
    let pdf = STANDARD.encode(include_bytes!("fixtures/two-pages.pdf"));
    for (model, request) in [
        (
            "claude-sonnet-4-6",
            json!({"messages":[user,{"role":"assistant","content":"ok","refusal":"I cannot help with this request."},user]}),
        ),
        (
            "claude-sonnet-4-6",
            json!({"messages":[user,{"role":"assistant","content":[{"type":"refusal","refusal":"No."}]},user]}),
        ),
        (
            "claude-sonnet-4-6",
            json!({"messages":[{"role":"user","content":[
                {"type":"image_url","image_url":{"url":format!("data:image/png;base64,{photo}")}},
                {"type":"text","text":"hello"}
            ]}]}),
        ),
        (
            "claude-sonnet-4-6",
            json!({"messages":[{"role":"user","content":[
                {"type":"file","file":{"filename":"two-pages.pdf","file_data":format!("data:application/pdf;base64,{pdf}")}},
                {"type":"text","text":"hello"}
            ]}]}),
        ),
        (
            "gpt-6.1-terra",
            json!({"model":"gpt-6.1-terra","messages":[split]}),
        ),
        (
            "gpt-5.6-luna",
            json!({"model":"gpt-5.6-luna","messages":[user,assistant,user]}),
        ),
        (
            "gpt-4o",
            json!({"messages":[user],"functions":[{"name":"lookup","description":"Find a city"}]}),
        ),
        ("gpt-4o", json!({"messages":[user,call]})),
        (
            "claude-opus-5-5",
            json!({"messages":[{"role":"user","content":"hello"}],"reasoning_effort":"high"}),
        ),
        (
            "claude-sonnet-4-6",
            json!({"messages":[user],"chat_template_kwargs":{"enable_thinking":false}}),
        ),
        (
            "claude-sonnet-4-6",
            json!({"messages":[{"role":"user","content":"hello"}],"tool_choice":"none"}),
        ),
        (
            "claude-sonnet-4-6",
            json!({"messages":[user,reasoning,user]}),
        ),
    ] {
        let count = |command: &str| {
            let out = run(command, model, &request);
            assert!(out.status.success(), "{command} {out:?}");
            serde_json::from_slice::<Value>(&out.stdout).unwrap()
        };
        let chat = count("chat");
        let profile = count("profile");
        let batch = count("batch-jsonl");
        assert_eq!(profile["breakdown"], chat["breakdown"]);
        assert_eq!(profile["warnings"], chat["warnings"]);
        if chat.get("warnings").is_some() {
            assert_eq!(batch["warning_lines"], json!([1]));
        }
        assert_eq!(batch["total_input_tokens"], chat["total"]);
        assert_eq!(batch["estimated_cost"], profile["estimated_cost"]);
        let envelope = json!({"url":"/v1/chat/completions","body":request});
        let out = run("batch-jsonl", model, &envelope);
        assert!(out.status.success(), "{model} {out:?}");
        let nested: Value = serde_json::from_slice(&out.stdout).unwrap();
        assert_eq!(nested["total_input_tokens"], chat["total"]);
    }
    let prior_audio =
        json!({"messages":[user,{"role":"assistant","content":"ok","audio":{"id":"remote"}},user]});
    for command in ["chat", "profile", "batch-jsonl"] {
        assert!(
            !run(command, "claude-sonnet-4-6", &prior_audio)
                .status
                .success()
        );
    }
    // The batch endpoint can identify Chat even if the only model ID is
    // the CLI argument. A bare list without either cue stays canonical.
    let body = json!({"messages":[split]});
    let envelope = json!({"url":"/v1/chat/completions","body":body});
    let result = |operation: &str, input: &Value| {
        let out = run(operation, "gpt-6.1-terra", input);
        assert!(out.status.success(), "{operation} {out:?}");
        serde_json::from_slice::<Value>(&out.stdout).unwrap()
    };
    assert_eq!(
        result("batch-jsonl", &envelope)["total_input_tokens"],
        result("chat", &body)["total"]
    );
    assert_eq!(result("profile", &body)["breakdown"]["text"], 2);
    for (explicit, request) in [
        (
            "responses",
            json!({"input":"Hi","response_format":{"type":"json_object"}}),
        ),
        (
            "responses",
            json!({"input":"Hi","functions":[{"name":"ping"}]}),
        ),
        (
            "chat",
            json!({"messages":[user],"text":{"format":{"type":"json_object"}}}),
        ),
        (
            "chat",
            json!({"messages":[user],"previous_response_id":"remote"}),
        ),
    ] {
        for command in [explicit, "profile", "batch-jsonl"] {
            assert!(
                !run(command, "gpt-5.4", &request).status.success(),
                "{command} accepted {request}"
            );
        }
    }
    for request in [
        json!({"messages":[user],"input":"extra input"}),
        json!({"messages":[user],"previous_response_id":"remote"}),
        json!({"contents":[{"parts":[{"text":"hi"}]}],"messages":[user]}),
        json!({"contents":[{"parts":[{"text":"hi"}]}],"input":"extra input"}),
        json!({"contents":[{"parts":[{"text":"hi"}]}],"instructions":"lost"}),
        json!({"messages":[user],"system_instruction":{"parts":[{"text":"lost"}]}}),
        json!({"input":"hello","system":"lost"}),
        json!({"messages":[user],"text":"lost"}),
    ] {
        for command in ["profile", "batch-jsonl"] {
            assert!(
                !run(command, "gpt-4o", &request).status.success(),
                "{command} accepted {request}"
            );
        }
    }
    for request in [
        json!({"params":{"messages":[user]},"body":{"input":"lost"}}),
        json!({"request":{"messages":[user]},"input":"lost"}),
        json!({"body":{"input":"Hi"},"previous_response_id":"remote"}),
        json!({"body":{"input":"Hi"},"conversation":{"id":"remote"}}),
        json!({"params":{"messages":[user]},"tools":[{"name":"ping"}]}),
        json!({"request":{"contents":[{"parts":[{"text":"hi"}]}]},"generationConfig":{"responseSchema":{}}}),
        json!({"body":false,"input":"lost"}),
        json!({"text":"hi","system":"lost"}),
    ] {
        assert!(!run("batch-jsonl", "gpt-4o", &request).status.success());
    }
    for request in [
        json!({"messages":[{"role":"user","contents":[{"type":"text","text":"lost"}]}]}),
        json!({"messages":[user],"functions":["malformed"]}),
        json!({"messages":[user,{"role":"assistant","content":[],"function_call":{"name":1}}]}),
        json!({"messages":[user,{"role":"assistant","content":"ok","tool_calls":[{}]}]}),
        json!({"messages":[user,{"role":"assistant","content":"ok","reasoning":{}}]}),
        json!({"messages":[user,{"role":"assistant","content":"ok","reasoning_content":{}}]}),
    ] {
        for command in ["chat", "profile", "batch-jsonl"] {
            assert!(
                !run(command, "claude-sonnet-4-6", &request).status.success(),
                "{command} accepted {request}"
            );
        }
    }
}

#[test]
fn batch_preserves_route_when_model_is_outside_the_body() {
    use serde_json::json;
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("gateway.jsonl");
    let run = |request: Value, override_model: bool| {
        std::fs::write(&path, request.to_string()).unwrap();
        let mut c = cmd();
        c.args(["batch-jsonl", "gpt-5.4"]);
        if override_model {
            c.arg("--override-model");
        }
        let out = c.arg(&path).output().unwrap();
        out.status.success().then(|| {
            serde_json::from_slice::<Value>(&out.stdout).unwrap()["total_input_tokens"]
                .as_u64()
                .unwrap()
        })
    };
    let body = json!({"messages":[{"role":"user","content":"Hi"}],
        "tools":[{"type":"function","function":{"name":"ping","description":"Ping the server.",
        "parameters":{"type":"object","properties":{},"required":[],"additionalProperties":false}}}]});
    let alias = "openrouter/openai/gpt-5.4";
    let path = "/v1/chat/completions";
    let mut row = json!({"custom_id":"row","url":path,"body":body});
    assert_eq!(run(row.clone(), false), Some(116));
    row["model"] = json!(alias);
    assert_eq!(run(row.clone(), false), Some(32));
    assert_eq!(run(row.clone(), true), Some(116));
    row["body"]["model"] = json!(alias);
    assert_eq!(run(row.clone(), false), Some(32));
    row["model"] = json!("gpt-5.4");
    assert_eq!(run(row.clone(), false), None);
    row["model"] = Value::Null;
    assert_eq!(run(row, false), Some(32));
    for url in [
        "https://openrouter.ai/api/v1/chat/completions",
        "//proxy.example/v1/chat/completions",
    ] {
        assert_eq!(run(json!({"url":url,"body":body}), false), None);
    }
    assert_eq!(
        run(
            json!({"url":format!("https://api.openai.com{path}"),"body":body}),
            false
        ),
        Some(116)
    );
}

#[test]
fn gemini_profile_discloses_unmodeled_fields_and_missing_tokenizer() {
    use serde_json::json;
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("gemini.json");
    let payload = json!({
        "contents":[{"parts":[{"text":"hello","videoMetadata":{"endOffset":"2s"}}]}],
        "tools":[{"googleSearch":{}}]
    });
    std::fs::write(&path, payload.to_string()).unwrap();
    let output = cmd()
        .arg("--cache")
        .arg(dir.path())
        .args(["profile", "gemini-2.5-pro", "--file"])
        .arg(&path)
        .output()
        .unwrap();
    assert!(output.status.success(), "{output:?}");
    let profile: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(profile["quality"], "estimate");
    let warnings = profile["warnings"].as_array().unwrap();
    for marker in ["functionDeclarations", "videoMetadata", "proxy tokenizer"] {
        assert!(
            warnings
                .iter()
                .any(|w| w.as_str().unwrap().contains(marker)),
            "{profile}"
        );
    }
}

#[test]
fn responses_profiles_preserve_single_user_framing_and_omission_warnings() {
    use serde_json::json;
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("profile.json");
    let read = |command: &str, model: &str| {
        let out = cmd()
            .args([command, model, "--file"])
            .arg(&path)
            .output()
            .unwrap();
        assert!(out.status.success(), "{out:?}");
        serde_json::from_slice::<Value>(&out.stdout).unwrap()
    };
    for (model, payload) in [
        ("gpt-6-astra", json!({"input":"hello"})),
        (
            "gpt-4o",
            json!({"input":"hello","tools":[{"type":"web_search_preview"}]}),
        ),
    ] {
        std::fs::write(&path, payload.to_string()).unwrap();
        let count = read("responses", model);
        let profile = read("profile", model);
        for key in ["total", "breakdown", "method", "warnings"] {
            assert_eq!(profile[key], count[key], "{model} {key}");
        }
    }
}

#[test]
#[ignore = "requires the pinned Gemma 4 tokenizer"]
fn gemma_generate_content_profile_uses_sdk_framing() {
    use serde_json::json;
    let cache = std::env::var_os("TOCOLO_TEST_CACHE").unwrap();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("gemma-sdk.json");
    let body = json!({"contents":[{"role":"user","parts":[{"text":"Hello"}]}]});
    std::fs::write(&path, body.to_string()).unwrap();
    let run = |command: &str| {
        let out = cmd()
            .arg("--cache")
            .arg(&cache)
            .args([command, "google/gemma-4-31B-it", "--file"])
            .arg(&path)
            .output()
            .unwrap();
        assert!(out.status.success(), "{out:?}");
        serde_json::from_slice::<Value>(&out.stdout).unwrap()
    };
    let sdk = run("gemini-request");
    let profile = run("profile");
    for field in ["total", "method", "quality", "breakdown"] {
        assert_eq!(profile[field], sdk[field], "{field}");
    }
    assert_eq!(profile["quality"], "estimate");
    assert_eq!(profile["total"], 1);
    assert_eq!(profile["sections"][0]["tokens"], 1);
}

#[test]
#[ignore = "requires the pinned Gemma 4 tokenizer"]
fn profiles_preserve_gemma_system_array_framing() {
    use serde_json::json;
    let cache = std::env::var_os("TOCOLO_TEST_CACHE").unwrap();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("gemma.json");
    let model = "google/gemma-4-31B-it";
    for (key, kind) in [("messages", "text"), ("input", "input_text")] {
        for (system, total) in [(json!("Hi"), 20), (json!([{"type":kind,"text":"Hi"}]), 21)] {
            let request = json!({(key):[{"role":"system","content":system},{"role":"user","content":"Hello"}]});
            std::fs::write(&path, request.to_string()).unwrap();
            let output = cmd()
                .arg("--cache")
                .arg(&cache)
                .args(["profile", model, "--file"])
                .arg(&path)
                .output()
                .unwrap();
            assert!(output.status.success(), "{output:?}");
            let p: Value = serde_json::from_slice(&output.stdout).unwrap();
            assert_eq!(p["total"], total, "{request}");
            assert_eq!(p["sections"][0]["breakdown"]["text"], total - 19);
        }
    }
}

#[test]
#[ignore = "requires the pinned Granite 4.2 tokenizer"]
fn profiles_preserve_single_user_content_shape_and_rendering_options() {
    use serde_json::json;
    let cache = std::env::var_os("TOCOLO_TEST_CACHE").unwrap();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("granite.json");
    let model = "ibm-granite/granite-4.2-3b";
    for request in [
        json!({"input":"hello","tools":[{"type":"web_search_preview"}]}),
        json!({"contents":[{"role":"user","parts":[{"text":"Hello"}]}],"tools":[{"googleSearch":{}}]}),
        json!({"messages":[{"role":"user","content":"Hi"}],"output_config":{"effort":"high"}}),
    ] {
        std::fs::write(&path, request.to_string()).unwrap();
        let read = |name, extra: &[&str]| {
            let out = cmd()
                .arg("--cache")
                .arg(&cache)
                .args([name, model])
                .args(extra)
                .arg(&path)
                .output()
                .unwrap();
            assert!(out.status.success(), "{out:?}");
            serde_json::from_slice::<Value>(&out.stdout).unwrap()
        };
        let profile = read("profile", &["--file"]);
        let batch = read("batch-jsonl", &[]);
        assert_eq!(profile["quality"], "estimate", "{request}");
        assert!(
            !profile["warnings"].as_array().unwrap().is_empty(),
            "{request}"
        );
        assert_eq!(batch["warning_lines"], json!([1]), "{request}");
        assert_eq!(batch["total_input_tokens"], profile["total"], "{request}");
    }
    for (key, kind) in [("messages", "text"), ("input", "input_text")] {
        for (request, warning) in [
            (
                json!({"model": model, (key):[{"role":"user","content":[{"type":kind,"text":"Hi"}]}]}),
                "chat_template_content_shape_unverified",
            ),
            (
                json!({"model": model, "tools": [], (key):[{"role":"user","content":[{"type":kind,"text":"Hi"}]}]}),
                "chat_template_content_shape_unverified",
            ),
            (
                json!({"model":model, (key):[{"role":"user","content":"Hi"}],
                    "chat_template_kwargs":{"enable_thinking":false}}),
                "chat_template_options_not_modeled",
            ),
        ] {
            std::fs::write(&path, request.to_string()).unwrap();
            let out = cmd()
                .arg("--cache")
                .arg(&cache)
                .args(["profile", model, "--file"])
                .arg(&path)
                .output()
                .unwrap();
            assert!(out.status.success(), "{out:?}");
            let profile: Value = serde_json::from_slice(&out.stdout).unwrap();
            assert_eq!(profile["quality"], "estimate", "{request}");
            assert_eq!(profile["warnings"], json!([warning]), "{request}");
            let out = cmd()
                .arg("--cache")
                .arg(&cache)
                .args(["batch-jsonl", model, "--override-model"])
                .arg(&path)
                .output()
                .unwrap();
            assert!(out.status.success(), "{out:?}");
            let batch: Value = serde_json::from_slice(&out.stdout).unwrap();
            assert_eq!(batch["warning_lines"], json!([1]), "{request}");
            assert_eq!(batch["total_input_tokens"], profile["total"], "{request}");
        }
    }
}

#[test]
#[ignore = "requires the pinned Gemma 4 tokenizer"]
fn batch_model_override_preserves_chat_system_list_framing() {
    use serde_json::json;
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("gemma.jsonl");
    let body = json!({"model": "gpt-4o", "messages": [
        {"role":"system","content":[{"type":"text","text":"Hi"}]},
        {"role":"user","content":[{"type":"text","text":"Hello"}]}]});
    std::fs::write(&path, body.to_string()).unwrap();
    let out = cmd()
        .arg("--cache")
        .arg(std::env::var_os("TOCOLO_TEST_CACHE").unwrap())
        .args(["batch-jsonl", "google/gemma-4-31B-it", "--override-model"])
        .arg(&path)
        .output()
        .unwrap();
    assert!(out.status.success(), "{out:?}");
    let batch: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(batch["total_input_tokens"], 21);
}

#[test]
fn batch_reports_warning_rows_without_echoing_provider_fields() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("warning-inputs.jsonl");
    let mut rows = String::from("\n{\"text\":\"ordinary\"}\n");
    for _ in 0..53 {
        rows.push_str(r#"{"input":"hi","tools":[{"type":"private_tool_kind"}]}"#);
        rows.push('\n');
    }
    std::fs::write(&path, rows).unwrap();
    let out = cmd()
        .args(["batch-jsonl", "gpt-4o"])
        .arg(path)
        .output()
        .unwrap();
    assert!(out.status.success(), "{out:?}");
    let report: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(report["warning_items"], 53);
    assert_eq!(
        report["warning_lines"],
        serde_json::json!((3..=52).collect::<Vec<_>>())
    );
    assert!(!report.to_string().contains("private_tool_kind"));
}

#[test]
fn batch_jsonl_fails_when_all_inputs_fail() {
    let dir = tempfile::tempdir().unwrap();
    let bad_jsonl = dir.path().join("all_bad.jsonl");
    std::fs::write(&bad_jsonl, "{not json}\n{still bad}\n").unwrap();
    let bad_jsonl_out = cmd()
        .args(["batch-jsonl", "gpt-4o"])
        .arg(&bad_jsonl)
        .output()
        .unwrap();
    assert!(!bad_jsonl_out.status.success());
}

#[test]
fn table_and_raw_are_exclusive() {
    let tbl_raw = cmd()
        .args(["compare", "gpt-4o", "hi", "--table", "--raw"])
        .output()
        .unwrap();
    assert!(!tbl_raw.status.success());
}

#[test]
fn batch_jsonl_overrides_cross_provider_models() {
    let dir = tempfile::tempdir().unwrap();

    let cross_jsonl = dir.path().join("cross.jsonl");
    std::fs::write(
        &cross_jsonl,
        concat!(
            "{\"params\":{\"model\":\"claude-sonnet-4-6\",\"system\":\"Be brief.\",\"messages\":[{\"role\":\"user\",\"content\":\"hello from anthropic\"}]}}\n",
            "{\"request\":{\"contents\":[{\"role\":\"user\",\"parts\":[{\"text\":\"hello from gemini\"}]}]}}\n",
        ),
    )
    .unwrap();
    let cross_out = cmd()
        .args(["batch-jsonl", "gpt-4o"])
        .arg(&cross_jsonl)
        .arg("--override-model")
        .output()
        .unwrap();
    assert!(
        cross_out.status.success(),
        "{}",
        String::from_utf8_lossy(&cross_out.stderr)
    );
    let cv: Value = serde_json::from_slice(&cross_out.stdout).unwrap();
    assert_eq!(cv["items"], 2);
    assert!(cv["total_input_tokens"].as_u64().unwrap() > 15);
}

#[test]
fn profile_preserves_images_and_provider_schemas() {
    let dir = tempfile::tempdir().unwrap();
    // 1x1 PNG base64
    let png_1x1 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=";
    let chat_img = dir.path().join("chat_img.json");
    std::fs::write(
        &chat_img,
        format!(
            r#"{{"messages":[{{"role":"user","content":[{{"type":"text","text":"Describe"}},{{"type":"image_url","image_url":{{"url":"data:image/png;base64,{png_1x1}"}}}}]}}]}}"#
        ),
    )
    .unwrap();
    let prof_img = cmd()
        .args(["profile", "gpt-4o", "--file"])
        .arg(&chat_img)
        .output()
        .unwrap();
    assert!(
        prof_img.status.success(),
        "{}",
        String::from_utf8_lossy(&prof_img.stderr)
    );
    let piv: Value = serde_json::from_slice(&prof_img.stdout).unwrap();
    assert!(
        piv["breakdown"]["images"].as_u64().unwrap() > 0,
        "profile must preserve multimodal image_url tokens: {piv}"
    );

    let resp_json = dir.path().join("responses.json");
    std::fs::write(
        &resp_json,
        r#"{"instructions":"Be brief.","input":"Explain Rust ownership."}"#,
    )
    .unwrap();
    let prof_resp = cmd()
        .args(["profile", "gpt-4o", "--file"])
        .arg(&resp_json)
        .output()
        .unwrap();
    assert!(
        prof_resp.status.success(),
        "{}",
        String::from_utf8_lossy(&prof_resp.stderr)
    );
    let prv: Value = serde_json::from_slice(&prof_resp.stdout).unwrap();
    assert!(prv["total"].as_u64().unwrap() > 10);
}

#[test]
fn provider_commands_support_detailed_and_raw_output() {
    let dir = tempfile::tempdir().unwrap();
    let anth_file = dir.path().join("anth.json");
    std::fs::write(
        &anth_file,
        r#"{"messages":[{"role":"user","content":[{"type":"text","text":"hello world","cache_control":{"type":"ephemeral"}}]}]}"#,
    )
    .unwrap();
    let anth_det = cmd()
        .args(["anthropic-messages", "claude-sonnet-4-6", "--file"])
        .arg(&anth_file)
        .output()
        .unwrap();
    assert!(anth_det.status.success());
    let adv: Value = serde_json::from_slice(&anth_det.stdout).unwrap();
    assert!(adv["total"].as_u64().unwrap() > 0);
    assert!(adv["breakdown"].is_object());
    assert!(adv["cached_input_tokens"].as_u64().unwrap() > 0);

    let anth_raw = cmd()
        .args(["--raw", "anthropic-messages", "claude-sonnet-4-6", "--file"])
        .arg(&anth_file)
        .output()
        .unwrap();
    assert!(anth_raw.status.success());
    assert_eq!(
        String::from_utf8(anth_raw.stdout).unwrap().trim(),
        adv["total"].as_u64().unwrap().to_string()
    );
}

#[test]
fn text_batch_and_embedding_ids_support_raw_input() {
    let dir = tempfile::tempdir().unwrap();
    let batch_txt = dir.path().join("texts.json");
    std::fs::write(&batch_txt, r#"["hello","hello world"]"#).unwrap();
    let tb_raw = cmd()
        .args(["--raw", "text-batch", "gpt-4o", "--file"])
        .arg(&batch_txt)
        .output()
        .unwrap();
    assert!(tb_raw.status.success());
    assert_eq!(String::from_utf8(tb_raw.stdout).unwrap(), "1\n2\n");

    let revised = cmd()
        .args(["--raw", "text-batch", "gpt-4o", "--recount", "--file"])
        .arg(&batch_txt)
        .output()
        .unwrap();
    assert!(revised.status.success());
    assert_eq!(revised.stdout, b"1\n2\n");

    let emb_ids = dir.path().join("emb_ids.jsonl");
    std::fs::write(
        &emb_ids,
        "{\"url\":\"/v1/embeddings\",\"body\":{\"input\":[15496,995,42]}}\n",
    )
    .unwrap();
    let emb_out = cmd()
        .args(["batch-jsonl", "text-embedding-3-small"])
        .arg(&emb_ids)
        .output()
        .unwrap();
    assert!(emb_out.status.success());
    let eiv: Value = serde_json::from_slice(&emb_out.stdout).unwrap();
    assert_eq!(eiv["total_input_tokens"], 3);
}

#[test]
fn count_dir_evaluates_character_classes_and_validates_sampling_options() {
    let ign_dir = tempfile::tempdir().unwrap();
    std::fs::write(ign_dir.path().join(".gitignore"), "[--0]*.log\n[/]*.txt\n").unwrap();
    std::fs::write(ign_dir.path().join("-skip.log"), "ignored").unwrap();
    std::fs::write(ign_dir.path().join("0skip.log"), "ignored").unwrap();
    std::fs::write(ign_dir.path().join("keep.txt"), "kept").unwrap();
    let ign_out = cmd()
        .args(["count-dir", "gpt-4o"])
        .arg(ign_dir.path())
        .output()
        .unwrap();
    assert!(ign_out.status.success());
    let igv: Value = serde_json::from_slice(&ign_out.stdout).unwrap();
    assert_eq!(igv["files_counted"], 1);
    assert_eq!(igv["files"][0]["path"], "keep.txt");

    let bad_me = cmd()
        .args(["count-dir", "gpt-4o"])
        .arg(ign_dir.path())
        .args(["--max-error", "-0.5"])
        .output()
        .unwrap();
    assert!(!bad_me.status.success());

    let bad_strata = cmd()
        .args(["estimate", "gpt-4o", "hello", "--max-strata", "0"])
        .output()
        .unwrap();
    assert!(!bad_strata.status.success());
}

#[test]
fn count_dir_checks_budget_on_sparse_files() {
    let sparse_dir = tempfile::tempdir().unwrap();
    let mut sparse = " ".repeat(220_000);
    sparse.push_str(&"alpha beta gamma delta epsilon zeta ".repeat(1_200));
    sparse.push_str(&" ".repeat(220_000));
    std::fs::write(sparse_dir.path().join("sparse.txt"), sparse).unwrap();
    let sparse_out = cmd()
        .args(["count-dir", "gpt-4o"])
        .arg(sparse_dir.path())
        .args(["--sampled", "--budget", "5000"])
        .output()
        .unwrap();
    assert!(
        !sparse_out.status.success(),
        "sparse file with >5000 real tokens must escalate and fail --budget"
    );
    let spv: Value = serde_json::from_slice(&sparse_out.stdout).unwrap();
    assert_eq!(spv["budget_fits"], false);
}

#[test]
fn cache_prune_removes_empty_corrupt_digest_directory() {
    let cache_dir = tempfile::tempdir().unwrap();
    let pin = tocolo::artifact("Qwen/Qwen3-8B").unwrap();
    let bogus_dir = cache_dir.path().join(&pin.sha256);
    std::fs::create_dir(&bogus_dir).unwrap();
    let ver = cmd()
        .arg("--cache")
        .arg(cache_dir.path())
        .args(["cache", "verify"])
        .output()
        .unwrap();
    assert!(!ver.status.success());
    let vv: Value = serde_json::from_slice(&ver.stdout).unwrap();
    assert_eq!(vv["corrupt_count"], 1);
    let pru = cmd()
        .arg("--cache")
        .arg(cache_dir.path())
        .args(["cache", "prune"])
        .output()
        .unwrap();
    assert!(pru.status.success());
    assert!(!bogus_dir.exists());
}

#[test]
fn models_and_info() {
    let models_out = cmd().arg("models").output().unwrap();
    assert!(models_out.status.success());
    let models_val: Value = serde_json::from_slice(&models_out.stdout).unwrap();
    assert!(models_val.as_array().unwrap().len() >= 400);

    let info_out = cmd().args(["info", "gpt-4o"]).output().unwrap();
    assert!(info_out.status.success());
    let info_val: Value = serde_json::from_slice(&info_out.stdout).unwrap();
    assert_eq!(info_val["id"], "gpt-4o");
    assert!(info_val["pricing"].is_object());
}

#[test]
fn request_commands_accept_provider_files() {
    let dir = tempfile::tempdir().unwrap();
    let chat_file = dir.path().join("chat.json");
    std::fs::write(
        &chat_file,
        r#"{"messages":[{"role":"user","content":"hello world"}]}"#,
    )
    .unwrap();
    let chat_out = cmd()
        .args(["chat", "gpt-4o", "--file"])
        .arg(&chat_file)
        .output()
        .unwrap();
    assert!(chat_out.status.success());
    assert!(
        serde_json::from_slice::<Value>(&chat_out.stdout).unwrap()["total"]
            .as_u64()
            .unwrap()
            > 2
    );

    let resp_file = dir.path().join("resp.json");
    std::fs::write(
        &resp_file,
        r#"{"instructions":"Be terse.","input":"hello"}"#,
    )
    .unwrap();
    let resp_out = cmd()
        .args(["responses", "gpt-4o", "--file"])
        .arg(&resp_file)
        .output()
        .unwrap();
    assert!(resp_out.status.success());
    assert!(
        serde_json::from_slice::<Value>(&resp_out.stdout).unwrap()["total"]
            .as_u64()
            .unwrap()
            > 2
    );

    let req_file = dir.path().join("req.json");
    std::fs::write(
        &req_file,
        r#"{"messages":[{"role":"user","content":[{"type":"text","text":"hello"}]}]}"#,
    )
    .unwrap();
    let req_out = cmd()
        .args(["request", "gpt-4o", "--file"])
        .arg(&req_file)
        .output()
        .unwrap();
    assert!(req_out.status.success());
    assert!(
        serde_json::from_slice::<Value>(&req_out.stdout).unwrap()["total"]
            .as_u64()
            .unwrap()
            > 1
    );

    let gem_file = dir.path().join("gem.json");
    std::fs::write(
        &gem_file,
        r#"{"contents":[{"role":"user","parts":[{"text":"hello world"}]}]}"#,
    )
    .unwrap();
    let gem_out = cmd()
        .args(["gemini-request", "gemini-4-argon", "--file"])
        .arg(&gem_file)
        .output()
        .unwrap();
    assert!(gem_out.status.success());
    let gv: Value = serde_json::from_slice(&gem_out.stdout).unwrap();
    assert!(gv["total"].as_u64().unwrap() > 0 && gv["breakdown"].is_object());
}

#[test]
fn budget_and_context_subcommands() {
    let fits_raw = cmd()
        .args(["--raw", "fits", "gpt-4o", "hello world", "--budget", "5"])
        .output()
        .unwrap();
    assert!(fits_raw.status.success());
    assert_eq!(String::from_utf8(fits_raw.stdout).unwrap().trim(), "true");

    let trunc_raw = cmd()
        .args([
            "--raw",
            "truncate",
            "gpt-4o",
            "one two three four",
            "--budget",
            "2",
        ])
        .output()
        .unwrap();
    assert!(trunc_raw.status.success());
    assert_eq!(String::from_utf8(trunc_raw.stdout).unwrap(), "one two");

    let chunk_out = cmd()
        .args([
            "chunk",
            "gpt-4o",
            "one two three four five six",
            "--max-tokens",
            "2",
        ])
        .output()
        .unwrap();
    assert!(chunk_out.status.success());
    assert!(
        serde_json::from_slice::<Value>(&chunk_out.stdout)
            .unwrap()
            .as_array()
            .unwrap()
            .len()
            >= 3
    );

    let ctx_out = cmd()
        .args(["context", "gpt-4o", "1000", "500"])
        .output()
        .unwrap();
    assert!(ctx_out.status.success());
    assert_eq!(
        serde_json::from_slice::<Value>(&ctx_out.stdout).unwrap()["fits"],
        true
    );

    let um_out = cmd()
        .args(["user-message", "claude-sonnet-4-6", "hello world"])
        .output()
        .unwrap();
    assert!(um_out.status.success());
    assert!(
        serde_json::from_slice::<Value>(&um_out.stdout).unwrap()["tokens"]
            .as_u64()
            .unwrap()
            > 2
    );
}

#[test]
fn media_subcommands_count_local_files_and_dimensions() {
    let dim_out = cmd()
        .args(["dimensions", "gpt-4o", "512", "512", "--detail", "low"])
        .output()
        .unwrap();
    assert!(dim_out.status.success());
    assert_eq!(
        serde_json::from_slice::<Value>(&dim_out.stdout).unwrap()["tokens"],
        85
    );

    let img_out = cmd()
        .args([
            "image",
            "gpt-4o",
            "tests/fixtures/square.png",
            "--detail",
            "low",
        ])
        .output()
        .unwrap();
    assert!(img_out.status.success());
    assert_eq!(
        serde_json::from_slice::<Value>(&img_out.stdout).unwrap()["tokens"],
        85
    );

    let vid_out = cmd()
        .args([
            "video", "gpt-4o", "10000", "--fps", "1", "--width", "512", "--height", "512",
            "--detail", "low",
        ])
        .output()
        .unwrap();
    assert!(vid_out.status.success());
    assert_eq!(
        serde_json::from_slice::<Value>(&vid_out.stdout).unwrap()["tokens"],
        850
    );

    let wav_out = cmd()
        .args([
            "wav",
            "gpt-realtime-2",
            "tests/fixtures/silence.wav",
            "input",
        ])
        .output()
        .unwrap();
    assert!(wav_out.status.success());
    assert!(
        serde_json::from_slice::<Value>(&wav_out.stdout).unwrap()["tokens"]
            .as_u64()
            .unwrap()
            > 0
    );

    let af_out = cmd()
        .args([
            "audio-file",
            "gpt-realtime-2",
            "tests/fixtures/silence.wav",
            "input",
        ])
        .output()
        .unwrap();
    assert!(af_out.status.success());
    assert!(
        serde_json::from_slice::<Value>(&af_out.stdout).unwrap()["tokens"]
            .as_u64()
            .unwrap()
            > 0
    );

    let pdf_out = cmd()
        .args(["pdf", "gpt-4o", "tests/fixtures/two-pages.pdf"])
        .output()
        .unwrap();
    assert!(pdf_out.status.success());
    assert_eq!(
        serde_json::from_slice::<Value>(&pdf_out.stdout).unwrap()["pages"],
        2
    );
}

#[test]
fn count_dir_handles_hidden_files_and_explicit_ignore_flags() {
    let sub = tempfile::tempdir().unwrap();
    std::fs::write(sub.path().join(".gitignore"), "ignored.txt\n").unwrap();
    std::fs::write(sub.path().join("ignored.txt"), "hello world").unwrap();
    std::fs::write(sub.path().join(".hidden.txt"), "secret text").unwrap();
    let cd_all = cmd()
        .args(["count-dir", "gpt-4o"])
        .arg(sub.path())
        .args(["--no-ignore", "--hidden"])
        .output()
        .unwrap();
    assert!(cd_all.status.success());
    let cdv: Value = serde_json::from_slice(&cd_all.stdout).unwrap();
    assert!(cdv["files_counted"].as_u64().unwrap() >= 2);
    let cd_tbl = cmd()
        .args(["count-dir", "gpt-4o"])
        .arg(sub.path())
        .arg("--table")
        .output()
        .unwrap();
    assert!(cd_tbl.status.success());
    assert!(String::from_utf8(cd_tbl.stdout).unwrap().contains("Total"));
}

#[test]
fn batch_jsonl_can_continue_on_error_with_standard_pricing() {
    let dir = tempfile::tempdir().unwrap();
    let mixed_jsonl = dir.path().join("mixed.jsonl");
    std::fs::write(
        &mixed_jsonl,
        "{\"text\":\"good row\"}\n{bad json\n{\"text\":\"second good row\"}\n",
    )
    .unwrap();
    let bj_out = cmd()
        .args(["batch-jsonl", "gpt-4o"])
        .arg(&mixed_jsonl)
        .args(["--continue-on-error", "--standard-pricing"])
        .output()
        .unwrap();
    assert!(bj_out.status.success());
    let bjv: Value = serde_json::from_slice(&bj_out.stdout).unwrap();
    assert_eq!(bjv["items"], 2);
    assert_eq!(bjv["failed_items"], 1);
    assert_eq!(bjv["estimated_cost"]["tier"], "standard");
}

#[test]
fn cache_import_rejects_bad_magic_and_truncation() {
    let dir = tempfile::tempdir().unwrap();
    let bad_bundle = dir.path().join("bad.lxc");
    std::fs::write(&bad_bundle, b"NOT_A_BUNDLE").unwrap();
    let imp_bad = cmd()
        .arg("--cache")
        .arg(dir.path())
        .args(["cache", "import"])
        .arg(&bad_bundle)
        .output()
        .unwrap();
    assert!(!imp_bad.status.success());
    let trunc_bundle = dir.path().join("trunc.lxc");
    std::fs::write(&trunc_bundle, b"LXCB0001\x01\x00\x00\x00short").unwrap();
    let imp_trunc = cmd()
        .arg("--cache")
        .arg(dir.path())
        .args(["cache", "import"])
        .arg(&trunc_bundle)
        .output()
        .unwrap();
    assert!(!imp_trunc.status.success());
}

#[test]
fn cache_verify_and_prune_report_paths_in_order() {
    let dir = tempfile::tempdir().unwrap();

    let cache_dir = dir.path().join("cache");
    std::fs::create_dir(&cache_dir).unwrap();
    for name in ["f".repeat(64), "a".repeat(64), "c".repeat(64)] {
        std::fs::write(cache_dir.join(name), b"junk").unwrap();
    }
    let verify_out = cmd()
        .arg("--cache")
        .arg(&cache_dir)
        .args(["cache", "verify"])
        .output()
        .unwrap();
    assert!(verify_out.status.success());
    let vv: Value = serde_json::from_slice(&verify_out.stdout).unwrap();
    let orphaned: Vec<&str> = vv["orphaned"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap())
        .collect();
    let mut sorted = orphaned.clone();
    sorted.sort();
    assert_eq!(orphaned, sorted);
    assert_eq!(orphaned.len(), 3);

    let prune_out = cmd()
        .arg("--cache")
        .arg(&cache_dir)
        .args(["cache", "prune"])
        .output()
        .unwrap();
    assert!(prune_out.status.success());
    let pv: Value = serde_json::from_slice(&prune_out.stdout).unwrap();
    let removed: Vec<&str> = pv["removed"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap())
        .collect();
    let mut sorted_rm = removed.clone();
    sorted_rm.sort();
    assert_eq!(removed, sorted_rm);
    assert_eq!(removed.len(), 3);
}

#[test]
fn count_dir_bounds_ignore_rules_and_escapes_ansi() {
    let dir = tempfile::tempdir().unwrap();
    let repo = dir.path().join("repo");
    std::fs::create_dir(&repo).unwrap();
    let mut big_ignore = String::new();
    for i in 0..2_500 {
        big_ignore.push_str(&format!("ignored_{i}.tmp\n"));
    }
    std::fs::write(repo.join(".gitignore"), big_ignore).unwrap();
    std::fs::write(repo.join("normal.txt"), "hello world").unwrap();
    #[cfg(unix)]
    std::fs::write(repo.join("evil\x1b[31m.txt"), "ansi escape test").unwrap();

    let cd_out = cmd()
        .args(["count-dir", "gpt-4o"])
        .arg(&repo)
        .arg("--table")
        .output()
        .unwrap();
    assert!(
        cd_out.status.success(),
        "{}",
        String::from_utf8_lossy(&cd_out.stderr)
    );
    let table = String::from_utf8(cd_out.stdout).unwrap();
    assert!(
        !table.contains('\x1b'),
        "raw ANSI ESC leaked into --table output: {table:?}"
    );
    #[cfg(unix)]
    assert!(
        table.contains("\\u{001B}"),
        "expected escaped ESC marker in --table output: {table:?}"
    );
}

#[test]
fn count_dir_sampled_budget_escalates_localized_attachment_and_supports_provisional_flag() {
    let dir = tempfile::tempdir().unwrap();
    let base = " classification".repeat(80_000);
    let mut text = base[..1_000_000].to_string();
    let alphabet = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut state = 41u64;
    let mut blob = String::with_capacity(10_924);
    for _ in 0..10_924 {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        blob.push(alphabet[((state >> 58) & 63) as usize] as char);
    }
    text.replace_range(10_000..10_000 + blob.len(), &blob);
    std::fs::write(dir.path().join("doc.txt"), &text).unwrap();

    // Hard budget gate under `--sampled --budget 70000` must escalate and reject (>70,000 exact tokens).
    let hard = cmd()
        .args(["count-dir", "gpt-4o"])
        .arg(dir.path())
        .args(["--sampled", "--budget", "70000"])
        .output()
        .unwrap();
    assert!(
        !hard.status.success(),
        "hard --sampled --budget must fail on >70,000 exact tokens"
    );
    let hv: Value = serde_json::from_slice(&hard.stdout).unwrap();
    assert_eq!(hv["budget_fits"], false);
    assert!(!hv["budget_provisional"].as_bool().unwrap_or(false));
    assert!(!hv["sampled"].as_bool().unwrap_or(false));
    assert!(hv["total_tokens"].as_u64().unwrap() > 70_000);

    // Opting in still escalates when the budget falls inside the guard band.
    let preview = |budget: &str| {
        cmd()
            .args(["count-dir", "gpt-4o"])
            .arg(dir.path())
            .args(["--sampled", "--budget", budget, "--provisional-budget"])
            .output()
            .unwrap()
    };
    let near = preview("70000");
    let nv: Value = serde_json::from_slice(&near.stdout).unwrap();
    assert!(!near.status.success());
    assert_eq!(nv["budget_fits"], false);
    assert!(!nv["budget_provisional"].as_bool().unwrap_or(false));
    assert_eq!(nv["total_tokens"], hv["total_tokens"]);

    let far = preview("110000");
    let fv: Value = serde_json::from_slice(&far.stdout).unwrap();
    assert!(far.status.success());
    assert_eq!(fv["budget_fits"], true);
    assert_eq!(fv["budget_provisional"], true);
}

#[test]
fn cli_info_exposes_capabilities_and_responses_accepts_prior_tokens() {
    let info_out = cmd()
        .args(["info", "openai/whisper-large-v2"])
        .output()
        .unwrap();
    assert!(info_out.status.success());
    let iv: Value = serde_json::from_slice(&info_out.stdout).unwrap();
    assert_eq!(
        iv["capabilities"]["audio"]["input"]["unit"],
        "encoder_positions"
    );

    let dir = tempfile::tempdir().unwrap();
    let req_file = dir.path().join("chained.json");
    std::fs::write(
        &req_file,
        r#"{"input":"Continue.","previous_response_id":"resp_cli_1"}"#,
    )
    .unwrap();
    let fail = cmd()
        .args(["responses", "gpt-4o", "--file"])
        .arg(&req_file)
        .output()
        .unwrap();
    assert!(!fail.status.success());

    let ok = cmd()
        .args(["responses", "gpt-4o", "--prior-tokens", "750", "--file"])
        .arg(&req_file)
        .output()
        .unwrap();
    assert!(
        ok.status.success(),
        "{}",
        String::from_utf8_lossy(&ok.stderr)
    );
    let ov: Value = serde_json::from_slice(&ok.stdout).unwrap();
    assert!(ov["total"].as_u64().unwrap() > 750);
}

#[test]
fn count_dir_ignore_negations_use_last_matching_rule() {
    let dir = tempfile::tempdir().unwrap();

    std::fs::write(
        dir.path().join(".gitignore"),
        "*.log\n!keep.log\n!reignored.log\nreignored.log\n",
    )
    .unwrap();
    std::fs::write(dir.path().join("drop.log"), "dropped log content").unwrap();
    std::fs::write(dir.path().join("keep.log"), "kept log content").unwrap();
    std::fs::write(dir.path().join("reignored.log"), "reignored log content").unwrap();
    std::fs::write(dir.path().join("code.rs"), "fn main() {}\n").unwrap();

    let out = cmd()
        .args(["count-dir", "gpt-4o"])
        .arg(dir.path())
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let v: Value = serde_json::from_slice(&out.stdout).unwrap();
    let paths: Vec<&str> = v["files"]
        .as_array()
        .unwrap()
        .iter()
        .map(|f| f["path"].as_str().unwrap())
        .collect();
    assert!(
        paths.iter().any(|p| p.ends_with("keep.log")),
        "keep.log missing: {paths:?}"
    );
    assert!(
        paths.iter().any(|p| p.ends_with("code.rs")),
        "code.rs missing: {paths:?}"
    );
    assert!(
        !paths.iter().any(|p| p.ends_with("drop.log")),
        "drop.log should be ignored: {paths:?}"
    );
    assert!(
        !paths.iter().any(|p| p.ends_with("reignored.log")),
        "reignored.log should be ignored by later rule: {paths:?}"
    );
}

#[test]
fn batch_jsonl_rejects_model_mismatch() {
    let dir = tempfile::tempdir().unwrap();
    let bad_jsonl = dir.path().join("mismatch.jsonl");
    std::fs::write(
        &bad_jsonl,
        "{\"custom_id\":\"r1\",\"body\":{\"model\":\"claude-sonnet-4-6\",\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"hello\"}]}]}}\n",
    )
    .unwrap();
    let bad_out = cmd()
        .args(["batch-jsonl", "gpt-4o"])
        .arg(&bad_jsonl)
        .output()
        .unwrap();
    assert!(
        !bad_out.status.success(),
        "expected batch-jsonl model mismatch failure"
    );
}

#[test]
fn embedding_batches_apply_the_processor_once_per_string() {
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("input.json");
    let run = |args: &[&str], data: &str| {
        std::fs::write(&file, data).unwrap();
        let out = cmd()
            .arg("--cache")
            .arg(dir.path())
            .args(args)
            .arg(&file)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        serde_json::from_slice::<Value>(&out.stdout).unwrap()
    };
    for model in [
        "BAAI/bge-large-en-v1.5",
        "Qwen/Qwen3-VL-Embedding-2B",
        "UCSC-VLAA/OpenEmbed-0.8B",
        "text-embedding-3-small",
    ] {
        let profile = run(&["profile", model, "--file"], r#"{"input":"x"}"#);
        let report = run(
            &["batch-jsonl", model],
            r#"{"input":"x"}
{"input":["x","x"]}
{"input":[3,4]}
{"input":[[5],[6,7]]}
{"text":"x"}"#,
        );
        // Three processed strings, five explicit IDs and one raw text token.
        assert_eq!(
            report["total_input_tokens"],
            profile["total"].as_u64().unwrap() * 3 + 6
        );
    }
}

#[test]
fn embedding_profiles_and_batches_validate_models_before_counting() {
    use base64::{Engine as _, engine::general_purpose::STANDARD};
    use serde_json::json;

    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("input.json");
    let run = |args: &[&str], input: Value| {
        std::fs::write(&file, input.to_string()).unwrap();
        cmd().args(args).arg(&file).output().unwrap()
    };
    let gemini = "gemini-embedding-2";
    let payload = json!({
        "model": "models/gemini-embedding-2",
        "content": {"parts":[
            {"text":"hello"},
            {"inlineData":{"mimeType":"image/png","data":STANDARD.encode(include_bytes!("fixtures/square.png"))}}
        ]}
    });
    for operation in ["profile", "gemini-request"] {
        let output = run(&[operation, gemini, "--file"], payload.clone());
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let value: Value = serde_json::from_slice(&output.stdout).unwrap();
        assert_eq!(value["total"], 259);
        assert_eq!(value["breakdown"]["images"], 258);
        assert_eq!(value["breakdown"]["framing"], 0);
    }
    let openai = "text-embedding-3-small";
    let unknown = json!({"model":"text-embedding-3-small-2099-01-01","input":"test"});
    for args in [
        &["--exact-text", "profile", openai, "--file"][..],
        &["--exact-text", "batch-jsonl", openai][..],
    ] {
        let out = run(args, unknown.clone());
        assert!(!out.status.success(), "{out:?}");
        assert!(
            String::from_utf8_lossy(&out.stderr).contains("model differs"),
            "{out:?}"
        );
    }
    let output = run(
        &["profile", openai, "--file"],
        json!({"model":openai,"input":"hello world"}),
    );
    assert!(output.status.success());
    let profile: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(profile["total"], 2);

    for input in [json!(""), json!([]), json!([[1], []]), json!([1, "text"])] {
        assert!(
            !run(&["batch-jsonl", openai], json!({"input":input}))
                .status
                .success()
        );
    }
    for input in [json!(["hello", "world"]), json!([[123], [456]])] {
        let out = run(&["batch-jsonl", openai], json!({"input":input}));
        assert!(out.status.success());
        assert_eq!(
            serde_json::from_slice::<Value>(&out.stdout).unwrap()["total_input_tokens"],
            2
        );
    }
    let mut wrong_model = payload.clone();
    wrong_model["model"] = json!("models/gemini-embedding-001");
    let mut tagged = payload.clone();
    tagged["custom_id"] = json!("embedding-1");
    for (args, key) in [
        (&["profile", gemini, "--file"][..], "total"),
        (&["batch-jsonl", gemini][..], "total_input_tokens"),
    ] {
        let out = run(args, tagged.clone());
        assert!(out.status.success(), "{out:?}");
        assert_eq!(
            serde_json::from_slice::<Value>(&out.stdout).unwrap()[key],
            259
        );
    }
    let mut wrong_option = payload;
    wrong_option["title"] = json!("extra instructions");
    for (model, value) in [
        (gemini, wrong_model.clone()),
        (gemini, wrong_option),
        (gemini, json!({"contents":[{"parts":[{"text":"hi"}]}]})),
        (openai, json!({"model":"gpt-4o","input":"hi"})),
        (openai, json!({"input":"hi","instructions":"ignored"})),
    ] {
        assert!(
            !run(&["profile", model, "--file"], value.clone())
                .status
                .success()
        );
        assert!(
            !run(&["batch-jsonl", model], json!({"body":value}))
                .status
                .success()
        );
    }
    let row = json!({"request":wrong_model});
    assert!(
        run(&["batch-jsonl", gemini, "--override-model"], row)
            .status
            .success()
    );
    let mismatched_ids = json!({"model":"gpt-4o","body":{"input":[123,456]}});
    assert!(
        !run(&["batch-jsonl", openai], mismatched_ids)
            .status
            .success()
    );
}

#[test]
fn cost_accepts_explicit_local_currency_without_a_catalog_price() {
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("local.json");
    std::fs::write(&file, r#"{"kind":"local","currency":"KRW","prices":{"source":"fixture","models":{"private":{"input":1250000000}}}}"#).unwrap();
    let run = |extra: &[&str]| {
        cmd()
            .args(["cost", "private", "--input", "1000", "--currency-pricing"])
            .arg(&file)
            .args(extra)
            .output()
            .unwrap()
    };
    let result = run(&[]);
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let amount: serde_json::Value = serde_json::from_slice(&result.stdout).unwrap();
    assert_eq!(amount["total"], "1.250000000000");
    assert_eq!(amount["currency"], "KRW");
    assert!(!run(&["--price-sheet", "unused.json"]).status.success());
}

#[test]
fn renamed_ignore_files_preserve_existing_rules_for_nested_scans() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path();
    let sub = root.join("inputs");
    std::fs::create_dir(root.join(".git")).unwrap();
    std::fs::create_dir(&sub).unwrap();
    std::fs::write(root.join(".lexcountignore"), "private.txt\nkeep.txt\n").unwrap();
    std::fs::write(root.join(".tocoloignore"), "!keep.txt\nnew.txt\n").unwrap();
    std::fs::write(sub.join(".lexcountignore"), "local.txt\n").unwrap();
    for name in ["private.txt", "local.txt", "new.txt", "keep.txt"] {
        std::fs::write(sub.join(name), "hello").unwrap();
    }
    for (path, expected) in [(root, "inputs/keep.txt"), (sub.as_path(), "keep.txt")] {
        let run = cmd()
            .args(["count-dir", "gpt-4o"])
            .arg(path)
            .output()
            .unwrap();
        assert!(
            run.status.success(),
            "{}",
            String::from_utf8_lossy(&run.stderr)
        );
        let data: Value = serde_json::from_slice(&run.stdout).unwrap();
        assert_eq!(data["files_counted"], 1, "{data}");
        assert_eq!(data["files"][0]["path"], expected);
    }
}

#[test]
fn cache_migration_respects_precedence_and_leaves_old_default_untouched() {
    let temp = tempfile::tempdir().unwrap();
    let base = temp.path();
    let old = base.join("lexcount");
    let new = base.join("tocolo");
    std::fs::create_dir(&old).unwrap();
    let orphan = old.join("a".repeat(64));
    std::fs::write(&orphan, "old").unwrap();
    // A corrupt pin makes the selected directory observable without a download.
    std::fs::write(
        old.join(&tocolo::artifact("Qwen/Qwen3-8B").unwrap().sha256),
        "bad",
    )
    .unwrap();
    let command = || {
        let mut c = cmd();
        c.env_remove("TOCOLO_CACHE")
            .env_remove("LEXCOUNT_CACHE")
            .env("XDG_CACHE_HOME", base);
        c
    };
    let count = |c: &mut Command| c.args(["text", "Qwen/Qwen3-8B", "hello"]).output().unwrap();
    assert!(!count(&mut command()).status.success());
    assert!(
        command()
            .args(["cache", "prune"])
            .output()
            .unwrap()
            .status
            .success()
    );
    assert!(orphan.is_file());
    std::fs::create_dir_all(&new).unwrap();
    assert!(count(&mut command()).status.success());
    assert!(
        !count(command().env("LEXCOUNT_CACHE", &old))
            .status
            .success()
    );
    assert!(
        count(
            command()
                .env("LEXCOUNT_CACHE", &old)
                .env("TOCOLO_CACHE", &new)
        )
        .status
        .success()
    );
    assert!(
        count(command().env("TOCOLO_CACHE", &old).arg("--cache").arg(&new))
            .status
            .success()
    );
}

#[cfg(unix)]
#[test]
fn explicit_cli_files_reject_nonregular_sources_but_stdin_is_supported() {
    for args in [
        &["text", "gpt-4o", "--file", "/dev/null"][..],
        &["request", "gpt-4o", "--file", "/dev/null"][..],
    ] {
        let out = cmd().args(args).output().unwrap();
        assert!(!out.status.success());
        let err = String::from_utf8_lossy(&out.stderr);
        assert!(err.contains("regular file"), "{err}");
    }
    let out = cmd()
        .args(["text", "gpt-4o"])
        .stdin(Stdio::null())
        .output()
        .unwrap();
    assert!(out.status.success());
}

#[test]
fn hosted_anthropic_tools_cannot_fall_through_to_client_pricing() {
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("tools.json");
    for body in [
        r#"{"messages":[{"role":"user","content":"hi"}],"tools":[{"type":"web_search_20250305","name":"web_search"}]}"#,
        r#"{"messages":[{"role":"user","content":[{"type":"text","text":"hi"}]}],"mcp_servers":[{"name":"example"}]}"#,
    ] {
        std::fs::write(&file, body).unwrap();
        for command in ["profile", "anthropic-messages", "batch-jsonl"] {
            let mut process = cmd();
            process.args([command, "claude-sonnet-4-6"]);
            if command != "batch-jsonl" {
                process.arg("--file");
            }
            let out = process.arg(&file).output().unwrap();
            assert!(!out.status.success(), "{command} accepted {body}");
            assert!(
                String::from_utf8_lossy(&out.stderr).contains("client-defined tools"),
                "{out:?}"
            );
        }
    }
}

#[test]
fn batch_jsonl_pricing_preserves_astra_billable_audio_and_tier() {
    let dir = tempfile::tempdir().unwrap();
    let requests = dir.path().join("requests.jsonl");
    std::fs::write(&requests,r#"{"messages":[{"role":"user","content":[{"type":"text","text":"Describe this recording."},{"type":"audio_frames","frames":1440000,"sample_rate":24000}]}]}"#).unwrap();
    let sheet = dir.path().join("rates.json");
    std::fs::write(&sheet,r#"{"source":"example","models":{"gpt-6.3-astra":{"input":2,"long_context_threshold":900,"long_input":3}}}"#).unwrap();
    let out = cmd()
        .args(["batch-jsonl", "gpt-6.3-astra"])
        .arg(requests)
        .args(["--standard-pricing", "--price-sheet"])
        .arg(sheet)
        .output()
        .unwrap();
    assert!(out.status.success(), "{:?}", out);
    let v: Value = serde_json::from_slice(&out.stdout).unwrap();
    let context = v["total_input_tokens"].as_u64().unwrap();
    assert!((600..900).contains(&context));
    // 600 context units count for 1,200 billed tokens in this recording.
    assert_eq!(v["estimated_cost"]["tier"], "long_context");
    assert_eq!(
        v["estimated_cost"]["total_trillionths_usd"],
        ((context + 600) * 3).to_string()
    );
}

#[test]
fn batch_jsonl_never_reports_saturated_totals() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("rows.jsonl");
    std::fs::write(&path, "{\"text\":\"abc\"}\n{\"text\":\"def\"}\n").unwrap();
    let run = |output: u64| {
        let sheet = dir.path().join("rates.json");
        std::fs::write(&sheet,r#"{"source":"example","models":{"gpt-4o":{"input":18446744073709551615,"output":18446744073709551615}}}"#).unwrap();
        cmd()
            .args(["batch-jsonl", "gpt-4o"])
            .arg(&path)
            .arg("--price-sheet")
            .arg(sheet)
            .arg("--output-tokens-per-item")
            .arg(output.to_string())
            .output()
            .unwrap()
    };
    let overflow = run(u64::MAX);
    assert!(!overflow.status.success());
    assert!(String::from_utf8_lossy(&overflow.stderr).contains("total output tokens overflow"));
    // Each individual quote fits, while the sum can exceed u128 even for
    // a representable output count.
    std::fs::write(
        &path,
        "{\"text\":\"abc def ghi\"}\n{\"text\":\"abc def ghi\"}\n",
    )
    .unwrap();
    let out = run(u64::MAX / 2);
    assert!(out.status.success(), "{out:?}");
    let v: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(v["total_output_tokens"], u64::MAX - 1);
    assert!(v["estimated_cost"].is_null());
    assert_eq!(v["pricing_error"], "total batch cost overflow");
}

#[test]
fn raw_cost_with_currency_pricing_prints_bare_scalar_total() {
    let dir = tempfile::tempdir().unwrap();
    let pricing = dir.path().join("currency.json");
    std::fs::write(
        &pricing,
        r#"{"kind":"local","currency":"EUR","prices":{"source":"test-tariff","models":{"gpt-4o":{"input":2000000,"output":8000000}}}}"#,
    )
    .unwrap();
    let out = cmd()
        .args([
            "--raw",
            "cost",
            "gpt-4o",
            "--input",
            "1000000",
            "--output",
            "500000",
            "--currency-pricing",
        ])
        .arg(&pricing)
        .output()
        .unwrap();
    assert!(out.status.success(), "{out:?}");
    let stdout = String::from_utf8(out.stdout).unwrap();
    assert_eq!(stdout.trim(), "6.000000000000");
}

#[test]
fn anthropic_betas_and_citations_are_not_silently_dropped_by_profile_autodetect() {
    let dir = tempfile::tempdir().unwrap();
    let beta_file = dir.path().join("beta.json");
    std::fs::write(
        &beta_file,
        r#"{"betas":["context-1m-2025-08-07"],"messages":[{"role":"user","content":"hello world"}]}"#,
    )
    .unwrap();
    let out = cmd()
        .args(["profile", "gpt-4o", "--file"])
        .arg(&beta_file)
        .output()
        .unwrap();
    assert!(out.status.success(), "{out:?}");
    let v: Value = serde_json::from_slice(&out.stdout).unwrap();
    let warnings: Vec<&str> = v["warnings"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|w| w.as_str())
        .collect();
    assert!(
        warnings
            .iter()
            .any(|w| w.contains("anthropic_beta_configuration_not_counted")),
        "expected beta warning, got {warnings:?}"
    );

    let cit_file = dir.path().join("citations.json");
    std::fs::write(
        &cit_file,
        r#"{"messages":[{"role":"assistant","content":[{"type":"text","text":"hi","citations":[{"type":"char_location","cited_text":"source","document_index":0,"start_char_index":0,"end_char_index":6}]}]}]}"#,
    )
    .unwrap();
    let out = cmd()
        .args(["profile", "gpt-4o", "--file"])
        .arg(&cit_file)
        .output()
        .unwrap();
    assert!(out.status.success(), "{out:?}");
    let v: Value = serde_json::from_slice(&out.stdout).unwrap();
    let warnings: Vec<&str> = v["warnings"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|w| w.as_str())
        .collect();
    assert!(
        warnings.iter().any(|w| w.contains("citation")),
        "expected citation warning, got {warnings:?}"
    );

    // Mixed Anthropic (`betas`) + Chat (`response_format`) must be rejected, not silently routed to Chat.
    let mixed_file = dir.path().join("mixed.json");
    std::fs::write(
        &mixed_file,
        r#"{"betas":["context-1m-2025-08-07"],"response_format":{"type":"json_object"},"messages":[{"role":"user","content":"hi"}]}"#,
    )
    .unwrap();
    let out = cmd()
        .args(["profile", "claude-sonnet-4-6", "--file"])
        .arg(&mixed_file)
        .output()
        .unwrap();
    assert!(!out.status.success(), "expected mixed payload rejection");
}
