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
}
