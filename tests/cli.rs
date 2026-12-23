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
    if let Err(err) = child.stdin.take().unwrap().write_all(input) {
        assert_eq!(
            err.kind(),
            std::io::ErrorKind::BrokenPipe,
            "unexpected stdin write error: {err}"
        );
    }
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
        vec!["--version", "--fits", "0"],
        vec!["--fits", "0", "--help"],
        vec!["--families", "--fits", "0", "hello"],
        vec!["--fits", "0", "--fits", "2000", "hello"],
        vec!["-m", "typo", "--model", "gpt-4o", "hello"],
        vec!["--mode", "tiny", "--mode", "fast", "hello"],
        vec![
            "--media",
            "image:1024x1024:high",
            "--media",
            "image:20x20:low",
            "-m",
            "gpt-4o",
            "--fits",
            "100",
        ],
        vec!["--file", "LICENSE", "more"],
        vec!["two", "args"],
    ] {
        let out = run(&args, b"");
        assert_eq!(out.status.code(), Some(2), "{args:?}");
        assert!(out.stdout.is_empty());
    }
    assert_eq!(run(&[], b"\xff").status.code(), Some(2));
    for option in ["--help", "-V", "--version", "-h", "--families"] {
        assert!(run(&[option], b"").status.success());
    }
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
    // --range and --compare
    let range_out = run(&["--range", "--json", "hello world 中文🚀"], b"");
    assert!(range_out.status.success());
    let rs = String::from_utf8(range_out.stdout).unwrap();
    assert!(rs.contains(r#""low":"#) && rs.contains(r#""median":"#) && rs.contains(r#""high":"#));
    let cmp_out = run(&["--compare", "--json", "hello world 中文🚀"], b"");
    assert!(cmp_out.status.success());
    let cs = String::from_utf8(cmp_out.stdout).unwrap();
    assert!(
        cs.contains(r#""profiles":{"#)
            && cs.contains(r#""o200k":"#)
            && cs.contains(r#""claude-modern":"#)
    );
    let cmp_plain = run(&["--compare", "hello world"], b"");
    assert!(cmp_plain.status.success());
    assert!(
        String::from_utf8(cmp_plain.stdout)
            .unwrap()
            .contains("Frontier spread:")
    );
    // --chat with array, wrapper object, null content, and JSON escapes/surrogate pairs
    let chat_payload = br#"{"model":"gpt-4o","messages":[{"role":"system","content":"Be concise.\n\uD83D\uDE80"},{"role":"user","name":"alice","content":"hello \"world\""},{"role":"assistant","content":null}]}"#;
    let chat_out = run(&["--chat", "-m", "gpt-4o", "--json"], chat_payload);
    assert!(chat_out.status.success());
    let chs = String::from_utf8(chat_out.stdout).unwrap();
    assert!(chs.contains(r#""message_count":3"#));
    assert!(chs.contains(r#""framing_tokens":13"#));
    assert!(chs.contains(r#""method":"tocolo-light-chat-v1""#));
    let chat_arr = run(
        &[
            "--chat",
            "-m",
            "claude",
            r#"[{"role":"user","content":"hi"}]"#,
        ],
        b"",
    );
    assert!(chat_arr.status.success());
    assert!(
        String::from_utf8(chat_arr.stdout)
            .unwrap()
            .trim()
            .parse::<u64>()
            .unwrap()
            >= 8
    );
    // --media image, audio (with seconds shorthand), video, and strict rejection of text families
    let img_out = run(
        &[
            "-m",
            "gpt-6-astra",
            "--media",
            "image:2048x2048:high",
            "--json",
        ],
        b"",
    );
    assert!(img_out.status.success());
    let ims = String::from_utf8(img_out.stdout).unwrap();
    assert!(ims.contains(r#""total":3000"#) && ims.contains(r#""profile":"gpt-6""#));
    let aud_out = run(&["-m", "gemma-4-e2b-it", "--media", "audio:30s:16000"], b"");
    assert!(aud_out.status.success());
    assert_eq!(String::from_utf8(aud_out.stdout).unwrap().trim(), "750");
    let vid_out = run(
        &[
            "-m",
            "google/gemini-3-flash-preview",
            "--media",
            "video:320x176:10000:auto:sound",
            "--json",
        ],
        b"",
    );
    assert!(vid_out.status.success());
    let vs = String::from_utf8(vid_out.stdout).unwrap();
    assert!(
        vs.contains(r#""video":660"#)
            && vs.contains(r#""audio":250"#)
            && vs.contains(r#""total":910"#)
    );
    assert_eq!(
        run(&["-m", "o200k", "--media", "image:512x512"], b"")
            .status
            .code(),
        Some(2)
    );
    // --chat with OpenAI/Anthropic tools array and null tools / null function fields
    let chat_tools = br#"{"messages":[{"role":"user","content":"weather in Paris?"}],"tools":[{"type":"function","function":{"name":"get_weather","description":"Get weather","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}}]}"#;
    let ct_out = run(&["--chat", "-m", "gpt-4o", "--json"], chat_tools);
    assert!(ct_out.status.success());
    let cts = String::from_utf8(ct_out.stdout).unwrap();
    assert!(cts.contains(r#""tool_count":1"#) && cts.contains(r#""tool_tokens":"#));
    let chat_null_tools = br#"{"messages":[{"role":"user","content":"hello"}],"tools":null}"#;
    let cnt_out = run(&["--chat", "-m", "gpt-4o", "--json"], chat_null_tools);
    assert!(cnt_out.status.success());
    let cnts = String::from_utf8(cnt_out.stdout).unwrap();
    assert!(cnts.contains(r#""message_count":1"#) && !cnts.contains("tool_count"));
    // --chunks with --overlap and --split
    let ch_out = run(
        &[
            "-m",
            "gpt-4o",
            "--chunks",
            "8",
            "--overlap",
            "2",
            "--split",
            "word",
            "--json",
            "First sentence here has plenty of words to split cleanly across multiple chunks.",
        ],
        b"",
    );
    assert!(ch_out.status.success());
    let chs_out = String::from_utf8(ch_out.stdout).unwrap();
    assert!(chs_out.contains(r#""boundary":"word""#) && chs_out.contains(r#""chunks":["#));
    // --lines / --jsonl with positional TEXT must not hang on stdin, and --chunks + --fits rejects cleanly
    let inline_ln = run(&["--lines", "--json", "hello world\nsecond line"], b"");
    assert!(inline_ln.status.success());
    assert!(
        String::from_utf8(inline_ln.stdout)
            .unwrap()
            .contains(r#""lines":2"#)
    );
    let inline_jl = run(&["--jsonl", "--json", "{\"text\":\"hello\"}\n"], b"");
    assert!(inline_jl.status.success());
    assert!(
        String::from_utf8(inline_jl.stdout)
            .unwrap()
            .contains(r#""records":1"#)
    );
    assert_eq!(
        run(&["--chunks", "8", "--fits", "10", "hello world"], b"")
            .status
            .code(),
        Some(2)
    );
    // --lines and --jsonl streaming modes (including multi-tile >512, CRLF, escapes, bare strings)
    let ln_out = run(
        &["--lines", "--json"],
        b"hello world\r\nsecond line here\n\nlast no newline",
    );
    assert!(ln_out.status.success());
    let lns = String::from_utf8(ln_out.stdout).unwrap();
    assert!(lns.contains(r#""lines":4"#) && lns.contains(r#""min":0"#));
    let mut big_lines = String::new();
    for i in 0..600 {
        big_lines.push_str(&format!("line {i} hello world\n"));
    }
    let big_ln = run(&["--lines", "-m", "gpt-4o"], big_lines.as_bytes());
    assert!(big_ln.status.success());
    assert_eq!(
        String::from_utf8(big_ln.stdout).unwrap().lines().count(),
        600
    );
    let jl_out = run(
        &["--jsonl", "-m", "claude", "--json"],
        b"{\"text\":\"hello \\\"world\\\"\\n\\u0041\"}\n\"bare string\"\n\n{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}\n",
    );
    assert!(jl_out.status.success());
    let jls = String::from_utf8(jl_out.stdout).unwrap();
    assert!(jls.contains(r#""records":3"#));
    let mut big_jsonl = String::new();
    for i in 0..600 {
        if i % 3 == 0 {
            big_jsonl.push_str(&format!(r#"{{"text":"escaped \"quote\" #{i}\n"}}"#));
        } else if i % 3 == 1 {
            big_jsonl.push_str(&format!(r#"{{"content":"plain record #{i}"}}"#));
        } else {
            big_jsonl.push_str(&format!(
                r#"{{"messages":[{{"role":"user","content":"msg #{i}"}}]}}"#
            ));
        }
        big_jsonl.push('\n');
    }
    let big_jl = run(&["--jsonl", "-m", "gpt-4o"], big_jsonl.as_bytes());
    assert!(big_jl.status.success());
    assert_eq!(
        String::from_utf8(big_jl.stdout).unwrap().lines().count(),
        600
    );
    // --range --lines and --range --jsonl
    let rln_out = run(
        &["--range", "--lines", "--json"],
        "hello world\r\nsecond line 中文🚀\n\n".as_bytes(),
    );
    assert!(rln_out.status.success());
    let rlns = String::from_utf8(rln_out.stdout).unwrap();
    assert!(
        rlns.contains(r#""lines":3"#)
            && rlns.contains(r#""total_low":"#)
            && rlns.contains(r#""total_median":"#)
            && rlns.contains(r#""total_high":"#)
            && rlns.contains(r#""min_median":0"#)
    );
    let rln_plain = run(&["--range", "--lines"], b"hello world\n");
    assert!(rln_plain.status.success());
    let r_exp = tocolo_light::tokens_range("hello world");
    assert_eq!(
        String::from_utf8(rln_plain.stdout).unwrap().trim(),
        format!("{} {} {}", r_exp.low, r_exp.median, r_exp.high)
    );
    let rjl_out = run(
        &["--range", "--jsonl", "--json"],
        "{\"text\":\"hello world\"}\n\"bare 中文🚀\"\n{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}\n".as_bytes(),
    );
    assert!(rjl_out.status.success());
    let rjls = String::from_utf8(rjl_out.stdout).unwrap();
    assert!(rjls.contains(r#""records":3"#) && rjls.contains(r#""total_high":"#));
    assert_eq!(
        run(&["--range", "--lines", "--jsonl"], b"hi").status.code(),
        Some(2)
    );
    // --dir and --top codebase profiler mode (also exercises >=32-file parallel worker path)
    let dir_out = run(
        &["--dir", "docs", "--top", "3", "--json", "-m", "gpt-4o"],
        b"",
    );
    assert!(dir_out.status.success());
    let ds = String::from_utf8(dir_out.stdout).unwrap();
    assert!(ds.contains(r#""files_counted":"#) && ds.contains(r#""files":["#));
    let par1 = run(
        &[
            "--dir", "src", "--dir", "docs", "--dir", "tests", "--dir", "bindings", "--json",
        ],
        b"",
    );
    let par2 = run(
        &[
            "--dir", "src", "--dir", "docs", "--dir", "tests", "--dir", "bindings", "--json",
        ],
        b"",
    );
    assert!(par1.status.success() && par2.status.success());
    assert_eq!(par1.stdout, par2.stdout);
    // Deeply nested JSON fails cleanly with exit code 2 (no stack overflow).
    let deep = format!(
        "{{\"messages\":[{{\"role\":\"user\",\"content\":\"hi\",\"meta\":{0}{1}}}]}}",
        "[".repeat(200),
        "]".repeat(200)
    );
    let deep_out = run(&["--chat", "-m", "gpt-4o"], deep.as_bytes());
    assert_eq!(deep_out.status.code(), Some(2));
    // Multimodal OpenAI/Anthropic content array in --chat extracts text blocks & skips images.
    let mm_json = br#"[{"role":"user","content":[{"type":"text","text":"hello "},{"type":"image_url","image_url":{"url":"https://example.com/a.png"}},{"type":"input_text","text":"world"}]}]"#;
    let mm_out = run(&["--chat", "-m", "gpt-4o"], mm_json);
    let est = tocolo_light::Estimator::new("gpt-4o").unwrap();
    let expected =
        est.chat_tokens([tocolo_light::Message::new("user", "hello ")]) + est.tokens("world");
    assert!(mm_out.status.success());
    assert_eq!(mm_out.stdout, format!("{expected}\n").as_bytes());

    // Wave 5 regressions:
    // 1. --chat tool with parameters:null matches parameters:"" and string parameters unquote cleanly.
    let tool_null = run(
        &["--chat", "--json"],
        br#"{"messages":[{"role":"user","content":"hi"}],"tools":[{"name":"ping","description":"","parameters":null}]}"#,
    );
    let tool_empty = run(
        &["--chat", "--json"],
        br#"{"messages":[{"role":"user","content":"hi"}],"tools":[{"name":"ping","description":"","parameters":""}]}"#,
    );
    assert!(tool_null.status.success() && tool_empty.status.success());
    assert_eq!(tool_null.stdout, tool_empty.stdout);
    let tool_str = run(
        &["--chat", "--json"],
        br#"{"messages":[{"role":"user","content":"hi"}],"tools":[{"name":"ping","description":"","parameters":"{\"type\":\"object\"}"}]}"#,
    );
    let tool_obj = run(
        &["--chat", "--json"],
        br#"{"messages":[{"role":"user","content":"hi"}],"tools":[{"name":"ping","description":"","parameters":{"type":"object"}}]}"#,
    );
    assert!(tool_str.status.success() && tool_obj.status.success());
    assert_eq!(tool_str.stdout, tool_obj.stdout);

    // 2. --jsonl accepts {"text": null}, {"content": null}, and multimodal content arrays.
    let jl_edge = run(
        &["--jsonl"],
        b"{\"text\":null}\n{\"content\":null}\n{\"content\":[{\"type\":\"text\",\"text\":\"hello world\"}]}\n",
    );
    assert!(jl_edge.status.success());
    let jl_lines: Vec<&str> = std::str::from_utf8(&jl_edge.stdout)
        .unwrap()
        .lines()
        .collect();
    assert_eq!(jl_lines.len(), 3);
    assert_eq!(jl_lines[0], "0");
    assert_eq!(jl_lines[1], "0");
    assert_eq!(jl_lines[2], tocolo_light::tokens("hello world").to_string());

    // 3. --range --jsonl handles null text & multimodal content arrays.
    let rjl_edge = run(
        &["--range", "--jsonl"],
        b"{\"text\":null}\n{\"content\":[{\"type\":\"input_text\",\"text\":\"hello world\"}]}\n",
    );
    assert!(rjl_edge.status.success());
    let rjl_lines: Vec<&str> = std::str::from_utf8(&rjl_edge.stdout)
        .unwrap()
        .lines()
        .collect();
    assert_eq!(rjl_lines[0], "0 0 0");

    // 4. Reject invalid flag combinations & malformed JSON numbers.
    for bad_args in [
        &["--top", "5"][..],
        &["--overlap", "5", "hello world"][..],
        &["--split", "word", "hello world"][..],
        &["--v1", "-m", "gpt-4o", "--media", "image:512x512"][..],
        &["--loose", "-m", "gpt-4o", "--media", "image:512x512"][..],
        &["--mode", "fast", "-m", "gpt-4o", "--media", "image:512x512"][..],
    ] {
        assert_eq!(run(bad_args, b"").status.code(), Some(2), "{bad_args:?}");
    }
    assert_eq!(
        run(&["--jsonl"], b"{\"text\":\"hi\",\"n\":1..2}\n")
            .status
            .code(),
        Some(2)
    );
    // 5. Case-insensitive audio seconds suffix (30S == 30s).
    let a_lo = run(&["-m", "gemma-4-e2b-it", "--media", "audio:30s:16000"], b"");
    let a_hi = run(&["-m", "gemma-4-e2b-it", "--media", "audio:30S:16000"], b"");
    assert!(a_lo.status.success() && a_hi.status.success());
    assert_eq!(a_lo.stdout, a_hi.stdout);

    // Wave 17 regressions:
    // 1. Reject signed hex unicode escape (\u+041) per RFC 8259.
    assert_eq!(
        run(&["--jsonl"], br#"{"text":"\u+041"}"#).status.code(),
        Some(2)
    );
    // 2. Accept UTF-8 BOM on --chat and --jsonl payloads.
    let bom_chat = run(
        &["--chat", "-m", "gpt-4o"],
        b"\xEF\xBB\xBF[{\"role\":\"user\",\"content\":\"hello world\"}]",
    );
    let no_bom_chat = run(
        &["--chat", "-m", "gpt-4o"],
        b"[{\"role\":\"user\",\"content\":\"hello world\"}]",
    );
    assert!(bom_chat.status.success() && bom_chat.stdout == no_bom_chat.stdout);
    let bom_jl = run(
        &["--jsonl", "-m", "gpt-4o"],
        b"\xEF\xBB\xBF{\"text\":\"hello world\"}\n",
    );
    assert!(bom_jl.status.success() && bom_jl.stdout == b"2\n");
    // 3. Explicit missing --file fails with exit code 2 even in multi-file mode.
    assert_eq!(
        run(
            &[
                "--file",
                "README.md",
                "--file",
                "definitely_missing_wave17_file.txt"
            ],
            b""
        )
        .status
        .code(),
        Some(2)
    );
    // 4. --chunks --json reports effective clamped overlap_tokens.
    let ov_clamped = run(
        &[
            "-m",
            "gpt-4o",
            "--chunks",
            "4",
            "--overlap",
            "99",
            "--json",
            "one two three four five six seven eight nine ten",
        ],
        b"",
    );
    assert!(ov_clamped.status.success());
    assert!(
        String::from_utf8(ov_clamped.stdout)
            .unwrap()
            .contains(r#""overlap_tokens":3"#)
    );

    // Wave 26 regressions:
    // 1. Directory passed directly to --file fails cleanly even in multi-file mode.
    assert_eq!(
        run(&["--file", "README.md", "--file", "src"], b"")
            .status
            .code(),
        Some(2)
    );
    // 2. BOM-only blank lines in --jsonl and --range --jsonl are skipped cleanly.
    let bom_blank_jl = run(
        &["--jsonl", "-m", "gpt-4o"],
        b"\xEF\xBB\xBF\n\xEF\xBB\xBF{\"text\":\"hello world\"}\n\xEF\xBB\xBF  \n",
    );
    assert!(bom_blank_jl.status.success() && bom_blank_jl.stdout == b"2\n");
    let bom_blank_rng = run(
        &["--range", "--jsonl"],
        b"\xEF\xBB\xBF\n{\"text\":\"hello world\"}\n",
    );
    assert!(bom_blank_rng.status.success());
    // 3. Tool with input_schema followed by parameters:null keeps input_schema.
    let tool_keep = run(
        &["--chat", "-m", "gpt-4o"],
        br#"{"messages":[{"role":"user","content":"hi"}],"tools":[{"name":"search","description":"find","input_schema":{"type":"object","properties":{"q":{"type":"string"}}},"parameters":null}]}"#,
    );
    let tool_ref = run(
        &["--chat", "-m", "gpt-4o"],
        br#"{"messages":[{"role":"user","content":"hi"}],"tools":[{"name":"search","description":"find","parameters":{"type":"object","properties":{"q":{"type":"string"}}}}]}"#,
    );
    assert!(tool_keep.status.success() && tool_keep.stdout == tool_ref.stdout);
    // 4. Multimodal content array with non-string type or object text field is skipped safely,
    // and duplicate "type" / "text" keys obey last-key-wins semantics.
    let mm_weird = run(
        &["--chat", "-m", "gpt-4o"],
        br#"[{"role":"user","content":[{"type":123,"text":"skip"},{"type":"custom","text":{"nested":true}},{"type":"text","text":"hello world"}]}]"#,
    );
    let mm_ref = run(
        &["--chat", "-m", "gpt-4o"],
        br#"[{"role":"user","content":"hello world"}]"#,
    );
    assert!(mm_weird.status.success() && mm_weird.stdout == mm_ref.stdout);
    let mm_dup_type = run(
        &["--chat", "-m", "gpt-4o"],
        br#"[{"role":"user","content":[{"type":123,"type":"text","text":"hello world"}]}]"#,
    );
    assert!(mm_dup_type.status.success() && mm_dup_type.stdout == mm_ref.stdout);
    let mm_dup_text = run(
        &["--chat", "-m", "gpt-4o"],
        br#"[{"role":"user","content":[{"type":"text","text":"hello world","text":{"nested":true}}]}]"#,
    );
    // A malformed text block must not be counted as an empty string.
    assert_eq!(mm_dup_text.status.code(), Some(2));
    // 5. Non-object "function" field in tool is skipped cleanly (matching Python/JS/Ruby),
    // and whitespace-before-BOM blank JSONL lines are skipped in both --jsonl and --range --jsonl.
    let tool_non_obj_fn = run(
        &["--chat", "-m", "gpt-4o"],
        br#"{"messages":[{"role":"user","content":"hi"}],"tools":[{"function":false,"name":"search","description":"find","parameters":{"type":"object","properties":{"q":{"type":"string"}}}}]}"#,
    );
    assert!(tool_non_obj_fn.status.success() && tool_non_obj_fn.stdout == tool_ref.stdout);
    let ws_bom_jl = run(
        &["--jsonl", "-m", "gpt-4o"],
        b"  \xEF\xBB\xBF  \n{\"text\":\"hello world\"}\n",
    );
    assert!(ws_bom_jl.status.success() && ws_bom_jl.stdout == b"2\n");
    let ws_bom_rng = run(
        &["--range", "--jsonl"],
        b"  \xEF\xBB\xBF  \n{\"text\":\"hello world\"}\n",
    );
    assert!(ws_bom_rng.status.success());
}

#[cfg(feature = "v3")]
#[test]
fn compare_uses_the_same_profiles_as_range() {
    use tocolo_light::v3::{Estimator, FRONTIER_INDICES, Profile, tokens_range};
    for text in ["total v0.1.0", "你你测", "hello world 中文🚀"] {
        let result = run(&["--compare", "--json", text], b"");
        assert!(result.status.success());
        let output = String::from_utf8(result.stdout).unwrap();
        let range = tokens_range(text);
        assert!(output.contains(&format!(
            "\"low\":{},\"median\":{},\"high\":{}",
            range.low, range.median, range.high
        )));
        for i in FRONTIER_INDICES {
            let p = Profile::from_index(i).unwrap();
            let n = Estimator::from_profile(p).tokens(text);
            let label = format!("\"{}\":{}", p.name(), n);
            assert!(output.contains(&(label.clone() + ",")) || output.contains(&(label + "}")));
        }
    }
}

#[cfg(all(unix, any(feature = "v3", feature = "universal-only")))]
#[test]
fn closed_stdout_does_not_turn_a_failed_budget_check_into_success() {
    fn closed(args: &[&str], input: &[u8]) -> Output {
        let mut child = Command::new(env!("CARGO_BIN_EXE_tocolo-light"))
            .args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        drop(child.stdout.take());
        if let Err(err) = child.stdin.take().unwrap().write_all(input) {
            assert_eq!(
                err.kind(),
                std::io::ErrorKind::BrokenPipe,
                "unexpected stdin write error: {err}"
            );
        }
        child.wait_with_output().unwrap()
    }
    for (budget, expected) in [("100", 0), ("0", 1)] {
        let o = closed(&["--fits", budget], b"hello world");
        assert_eq!(o.status.code(), Some(expected));
    }
    let mut lines = b"\"a\"\n".repeat(10_000);
    assert_eq!(
        closed(&["--jsonl", "--fits", "0"], &lines).status.code(),
        Some(1)
    );
    lines.extend_from_slice(b"bad\n");
    let out = closed(&["--jsonl", "--fits", "100"], &lines);
    assert_eq!(out.status.code(), Some(2));
    assert!(!out.stderr.is_empty());
}

#[cfg(any(feature = "v3", feature = "universal-only"))]
#[test]
fn directory_budget_checks_require_complete_input() {
    use std::fs;
    let dir = std::env::temp_dir().join(format!("tocolo-scan-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let name = dir.to_str().unwrap();
    let mut deep = dir.clone();
    for _ in 0..32 {
        deep.push("d");
        fs::create_dir(&deep).unwrap();
    }
    let file = if cfg!(unix) {
        "multi\nline.txt"
    } else {
        "deep.txt"
    };
    fs::write(deep.join(file), "hello world").unwrap();
    for i in 0..32 {
        fs::write(dir.join(i.to_string()), "x").unwrap();
    }
    fs::create_dir(dir.join("target")).unwrap();
    fs::write(dir.join("target/ignored"), [0xff]).unwrap();
    let budget = ["--dir", name, "--fits", "10000", "--top", "1", "--json"];
    let complete = run(&budget, b"");
    assert!(complete.status.success());
    let summary = String::from_utf8(complete.stdout).unwrap();
    assert!(summary.contains(r#""files_counted":33,"files_skipped":0"#));
    assert_eq!(
        run(&["--dir", name, "--fits", "0"], b"").status.code(),
        Some(1)
    );
    fs::write(dir.join("invalid"), [0xff]).unwrap();
    let report = run(&["--dir", name], b"");
    let incomplete = run(&budget, b"");
    fs::remove_dir_all(dir).unwrap();
    assert!(report.status.success());
    let text = String::from_utf8(report.stdout).unwrap();
    assert!(text.contains("33 files, 1 skipped"));
    if cfg!(unix) {
        assert!(text.contains(r"multi\nline.txt"));
        assert!(!text.contains(file));
    }
    assert_eq!(incomplete.status.code(), Some(2));
    assert!(incomplete.stdout.is_empty());
    assert!(
        String::from_utf8(incomplete.stderr)
            .unwrap()
            .contains("skipping 1")
    );
}

#[cfg(any(feature = "v3", feature = "universal-only"))]
#[test]
fn streamed_chunk_output_reports_the_final_count() {
    for (input, tail) in [
        ("", r#""chunks":[],"count":0}"#),
        ("a\"b", r#""chunks":["a\"b"],"count":1}"#),
    ] {
        let o = run(&["--chunks", "12", "--json", "--", input], b"");
        assert!(o.status.success());
        let json = String::from_utf8(o.stdout).unwrap();
        assert!(json.trim_end().ends_with(tail), "{json}");
    }
}

#[cfg(feature = "v3")]
#[test]
fn multipart_chat_agrees_with_installed_bindings() {
    for row in include_str!("chat.tsv").lines() {
        let mut fields = row.splitn(5, '\t');
        let model = fields.next().unwrap();
        let mode = fields.next().unwrap();
        let chat: u64 = fields.next().unwrap().parse().unwrap();
        let tools: u64 = fields.next().unwrap().parse().unwrap();
        let payload = fields.next().unwrap().as_bytes();
        let total = chat + tools;
        for flag in ["--chat", "--jsonl"] {
            let out = run(&[flag, "-m", model, "--mode", mode], payload);
            assert!(out.status.success(), "{row} {:?}", out.stderr);
            assert_eq!(out.stdout, format!("{total}\n").as_bytes(), "{row}");
        }
        let out = run(&["--chat", "--json", "-m", model, "--mode", mode], payload);
        let json = String::from_utf8(out.stdout).unwrap();
        assert!(
            json.starts_with(&format!(r#"{{"tokens":{total},"#)),
            "{row}"
        );
        if tools > 0 {
            assert!(json.contains(&format!(r#""chat_tokens":{chat},"tool_tokens":{tools},"#)));
        }
        if model == "universal" {
            let out = run(&["--jsonl", "--range", "--json", "--mode", mode], payload);
            let range = String::from_utf8(out.stdout).unwrap();
            assert!(
                range.contains(&format!(r#""total_median":{total},"#)),
                "{row}"
            );
        }
    }

    let invalid = br#"[{"role":"user","content":[{"type":"input_text","text":23}]}]"#;
    assert_eq!(
        run(&["--chat", "--fits", "100"], invalid).status.code(),
        Some(2)
    );
}
