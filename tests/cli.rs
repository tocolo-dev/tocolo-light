use std::{
    io::Write,
    process::{Command, Output, Stdio},
};

fn run(args: &[&str], input: &[u8]) -> Output {
    let mut child = Command::new(env!("CARGO_BIN_EXE_tocolo-light"))
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child.stdin.take().unwrap().write_all(input).unwrap();
    child.wait_with_output().unwrap()
}

#[test]
fn text_stdin_and_flags_v1() {
    assert_eq!(
        run(&["--v1", "--model", "gpt-4o", "hello world"], b"").stdout,
        b"2\n"
    );
    assert_eq!(run(&["--v1", "-m", "Qwen3"], b"123456").stdout, b"6\n");
    assert_eq!(run(&["--v1", "--", ""], b"unused").stdout, b"0\n");
    assert!(run(&["--v1", "--", "--help"], b"").status.success());
    let out = run(&["--v1", "--json", "--mode", "fast"], "é\0🌈".as_bytes());
    assert!(out.status.success());
    let s = String::from_utf8(out.stdout).unwrap();
    assert!(s.contains(r#""method":"tocolo-light-v1""#));
    assert!(s.contains(r#""quality":"estimate""#));
    assert!(s.contains(r#""sampled_bytes":7,"total_bytes":7,"sampled":false"#));
    let out = run(&["--families"], b"");
    assert_eq!(
        String::from_utf8(out.stdout)
            .unwrap()
            .lines()
            .collect::<Vec<_>>(),
        tocolo_light::Family::NAMES
    );
}

#[test]
fn files_match_byte_for_byte_input() {
    let contents = include_bytes!("../README.md");
    let from_file = run(&["--json", "--mode", "tiny", "--file", "README.md"], b"");
    let from_stdin = run(&["--json", "--mode", "tiny"], contents);
    assert!(from_file.status.success() && from_stdin.status.success());
    assert_eq!(from_file.stdout, from_stdin.stdout);
    assert!(
        String::from_utf8(from_file.stdout)
            .unwrap()
            .contains(r#""sampled":true"#)
    );
}

#[test]
fn rejects_ambiguous_inputs() {
    for args in [
        vec!["--model", "misspelled"],
        vec!["--mode", "exact"],
        vec!["-m"],
        vec!["--strange"],
        vec!["--v2"],
        vec!["--v1", "--v3", "hi"],
        vec!["--v1", "--mode", "selective", "hi"],
        vec!["--v1", "--loose", "hi"],
        vec!["--v1", "--fits", "4", "hi"],
        vec!["--v1", "--truncate", "4", "hi"],
        vec!["--file", "LICENSE", "more"],
        vec!["two", "args"],
    ] {
        let out = run(&args, b"");
        assert_eq!(out.status.code(), Some(2), "{args:?}");
        assert!(out.stdout.is_empty());
    }
    assert_eq!(run(&[], b"\xff").status.code(), Some(2));
}

#[cfg(feature = "v3")]
#[test]
fn default_unified_cli_modes_and_metadata() {
    assert_eq!(
        run(&["--model", "gpt-4o", "hello world"], b"").stdout,
        b"2\n"
    );
    assert_eq!(run(&["-m", "Qwen3"], b"123456").stdout, b"6\n");
    assert_eq!(run(&["--", ""], b"unused").stdout, b"0\n");

    let body = "δ€w".repeat(2000);
    for (mode, scored) in [
        ("tiny", 512),
        ("fast", 2048),
        ("selective", 4096),
        ("balanced", 8192),
        ("full", body.len()),
    ] {
        let out = run(&["--json", "--mode", mode], body.as_bytes());
        assert!(out.status.success());
        let s = String::from_utf8(out.stdout).unwrap();
        assert!(s.contains(r#""method":"tocolo-light-v3""#));
        assert!(s.contains(r#""quality":"estimate""#));
        assert!(s.contains(&format!(
            r#""mode":"{mode}","sampled_bytes":{scored},"total_bytes":{},"sampled":{}"#,
            body.len(),
            scored < body.len()
        )));
    }
    // Default mode is selective; --v3 alias is accepted cleanly.
    let def = run(&["--json", "-m", "claude-modern", "hello world"], b"");
    assert!(def.status.success());
    let s = String::from_utf8(def.stdout).unwrap();
    assert!(s.contains(r#""family":"claude-modern""#));
    assert!(s.contains(r#""mode":"selective""#));
    assert_eq!(
        run(
            &["--json", "--v3", "-m", "claude-modern", "hello world"],
            b""
        )
        .stdout,
        s.as_bytes()
    );

    let tr = run(
        &["-m", "gpt-4o", "--truncate", "4"],
        b"The quick brown fox jumps over the lazy dog.",
    );
    assert!(tr.status.success());
    let prefix = String::from_utf8(tr.stdout).unwrap();
    assert!(!prefix.is_empty() && prefix.len() < 44);
    assert!(
        tocolo_light::Estimator::new("gpt-4o")
            .unwrap()
            .with_mode(tocolo_light::Mode::Full)
            .tokens(&prefix)
            <= 4
    );
    assert_eq!(
        run(&["--fits", "4", "--truncate", "4", "hi"], b"")
            .status
            .code(),
        Some(2)
    );
    let ok_fits = run(&["-m", "gpt-4o", "--fits", "2", "hello world"], b"");
    assert_eq!(ok_fits.status.code(), Some(0));
    let over_fits = run(&["-m", "gpt-4o", "--fits", "1", "hello world"], b"");
    assert_eq!(over_fits.status.code(), Some(1));
    assert_eq!(
        run(&["--json", "--truncate", "4", "hi"], b"").status.code(),
        Some(2)
    );
    // Default profile without -m is universal; shorthands and --loose work cleanly.
    let univ_def = run(&["--json", "hello world"], b"");
    assert!(univ_def.status.success());
    let us = String::from_utf8(univ_def.stdout).unwrap();
    assert!(us.contains(r#""family":"universal""#));
    assert!(us.contains(r#""mode":"selective""#));
    let short_gpt = run(&["--json", "-m", "gpt", "hello world"], b"");
    assert!(
        String::from_utf8(short_gpt.stdout)
            .unwrap()
            .contains(r#""family":"o200k""#)
    );
    let short_gem = run(&["--json", "-m", "gemini", "hello world"], b"");
    assert!(
        String::from_utf8(short_gem.stdout)
            .unwrap()
            .contains(r#""family":"gemini4""#)
    );
    let loose_gpt = run(
        &["--json", "--loose", "-m", "gpt-6-2027", "hello world"],
        b"",
    );
    assert!(
        String::from_utf8(loose_gpt.stdout)
            .unwrap()
            .contains(r#""family":"o200k""#)
    );
    let loose_unk = run(
        &["--json", "--loose", "-m", "unknown-2027", "hello world"],
        b"",
    );
    assert!(
        String::from_utf8(loose_unk.stdout)
            .unwrap()
            .contains(r#""family":"universal""#)
    );
}
