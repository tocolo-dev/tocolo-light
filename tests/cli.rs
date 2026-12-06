#![cfg(feature = "cli")]
use serde_json::Value;
use std::{
    io::Write,
    process::{Command, Stdio},
};
fn cmd() -> Command {
    Command::new(env!("CARGO_BIN_EXE_lexcount"))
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
fn cache_rejects_bad_import_without_replacing_previous_bytes() {
    let dir = tempfile::tempdir().unwrap();
    let pin = lexcount::artifact("Qwen/Qwen3-8B").unwrap();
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

    // Verify & prune clean up corrupt/orphaned cache files.
    std::fs::write(dir.path().join("stray.tmp"), b"junk").unwrap();
    let verify = cmd()
        .arg("--cache")
        .arg(dir.path())
        .args(["cache", "verify"])
        .output()
        .unwrap();
    assert!(verify.status.success());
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
    assert_eq!(p["removed_count"], 3);
    assert!(!dest.exists());
}

#[test]
#[ignore = "requires LEXCOUNT_TEST_CACHE with Qwen/Qwen3-8B"]
fn cache_bundle_and_import_airgapped_roundtrip() {
    let cache = std::env::var("LEXCOUNT_TEST_CACHE").unwrap();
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
fn compare_batch_jsonl_and_trim_request_commands() {
    // 1. compare (JSON + --table)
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

    // 2. batch-jsonl (supports OpenAI Batch API envelopes + raw chat + text)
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

    // 3. trim-request on stdin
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
