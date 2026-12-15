//! Changing the scan, cache, or partition must preserve the tokenizer's answer.
use tocolo::{Counter, CustomFormat};

fn tokenizer(json: serde_json::Value) -> Counter {
    Counter::from_tokenizer_bytes(
        "fixture",
        CustomFormat::HuggingFaceJson,
        &serde_json::to_vec(&json).unwrap(),
    )
    .unwrap()
}

fn check_count(c: &Counter, text: &str, expected: u64) {
    assert_eq!(c.text_tokens(text).unwrap(), expected);
    assert_eq!(c.text_batch(&[text]).unwrap(), [expected]);
    assert!(c.fits(text, expected).unwrap());
    assert!(!c.fits(text, expected - 1).unwrap());
    assert_eq!(c.recount(text).unwrap().tokens, expected);
    let mut stream = c.stream();
    stream.push(text).unwrap();
    assert_eq!(stream.finish().unwrap().tokens, expected);
    let mut stream = c.stream();
    for bytes in text.as_bytes().chunks(37) {
        stream.feed_bytes(bytes).unwrap();
    }
    assert_eq!(stream.finish().unwrap().tokens, expected);
}

#[test]
fn unigram_distinguishes_whole_words_from_identical_suffixes() {
    let c = tokenizer(serde_json::json!({
        "pre_tokenizer": {"type":"Sequence", "pretokenizers":[
            {"type":"WhitespaceSplit"},
            {"type":"Metaspace","replacement":"▁","prepend_scheme":"always","split":true}
        ]},
        "model":{"type":"Unigram","unk_id":0,
            "vocab":[["<unk>",0.0],["▁",-1.0],["/",-1.0],["ab",-1.0],["c",-1.0],
                     ["a",-5.0],["b",-5.0],["bc",-5.0]]}
    }));
    // ▁ ab c (3) and ▁ / ab c (4). Fill the cache in both orders.
    for unit in ["abc /abc ", "/abc abc "] {
        let text = unit.repeat(455);
        assert_eq!(text.len(), 4095);
        for padding in ["", " ", "  "] {
            check_count(&c, &format!("{text}{padding}"), 455 * 7);
        }
    }
}

#[test]
fn raw_marker_restarts_the_normalizer_even_before_a_space() {
    let c = tokenizer(serde_json::json!({
        "added_tokens":[{"id":0,"content":"<s>","normalized":false,"special":true,
                          "lstrip":false,"rstrip":false,"single_word":false}],
        "normalizer":{"type":"Sequence","normalizers":[
            {"type":"Prepend","prepend":"▁"},
            {"type":"Replace","pattern":{"String":" "},"content":"▁"}
        ]},
        "model":{"type":"BPE","vocab":{"<s>":0,"▁":1,"a":2,"<":3,"s":4,">":5,"▁a":6,"\n":7},
                 "merges":["▁ a"]}
    }));
    // The marker is followed by an inserted ▁ and the literal space merges with a.
    check_count(&c, "<s> a", 3);
    check_count(&c, "<s> aaaaaaa", 9);
    check_count(&c, &"<s> a ".repeat(1000), 4000);
}

#[test]
fn a_raw_newline_can_restart_the_prefix_too() {
    let mut config = serde_json::json!({
        "added_tokens":[{"id":0,"content":"\n","normalized":false,"special":true,
                         "lstrip":false,"rstrip":false,"single_word":false}],
        "normalizer":{"type":"Sequence","normalizers":[
            {"type":"Prepend","prepend":"▁"},
            {"type":"Replace","pattern":{"String":" "},"content":"▁"}
        ]},
        "model":{"type":"BPE","vocab":{"\n":0,"▁":1,"b":2,"a":3,"▁a":4},"merges":["▁ a"]}
    });
    // 30 letters, six raw newlines and seven segment prefixes.
    check_count(&tokenizer(config.clone()), &"b\nbbbb".repeat(6), 43);
    config["normalizer"] = serde_json::Value::Null;
    config["pre_tokenizer"] = serde_json::json!({
        "type":"Metaspace","prepend_scheme":"always","replacement":"▁","split":false
    });
    check_count(&tokenizer(config), &"b\nbbbb".repeat(6), 43);
}

#[test]
fn right_stripping_does_not_hide_later_added_tokens() {
    // tokenizers 0.22.2 and 0.23.3 both emit two added tokens for "\n\n".
    // The first consumes both bytes and the second covers just the last one.
    let mut config: serde_json::Value =
        serde_json::from_str(include_str!("../fixtures/rstrip-newline.json")).unwrap();
    let c = tokenizer(config.clone());
    check_count(&c, "\n\n", 2);
    check_count(&c, "\n \na", 3);
    check_count(&c, "a\n\u{2003}\na", 4);
    assert_eq!(c.truncate("\n\n", 1).unwrap(), "\n");
    let long = "\n".repeat(8193);
    check_count(&c, &long, 8193);
    assert_eq!(c.chunks(&long, 127).unwrap().concat(), long);

    // With lstrip too, the second match is empty and does not emit a token.
    config["added_tokens"][0]["lstrip"] = true.into();
    check_count(&tokenizer(config), "\n\n", 1);
}

#[test]
fn overlapping_byte_spans_are_not_chunk_boundaries() {
    let c = tokenizer(serde_json::json!({
        "added_tokens":[{"id":256,"content":"\n","normalized":false,"special":true,
                         "lstrip":false,"rstrip":true,"single_word":false}],
        "pre_tokenizer":{"type":"ByteLevel","add_prefix_space":false,"use_regex":false,"trim_offsets":false},
        "model":{"type":"BPE","vocab":super::bytelevel_vocab(),"merges":[]}
    }));
    let text = "a\n \na";
    assert_eq!(c.token_spans(text).unwrap(), [0..1, 1..4, 3..4, 4..5]);
    check_count(&c, text, 4);
    let long = text.repeat(250);
    let slices = c.chunks(&long, 7).unwrap();
    assert_eq!(slices.concat(), long);
    for s in slices {
        assert!(c.text_tokens(s).unwrap() <= 7);
    }
}

// Raw counts below were independently encoded from the pinned tokenizer.json
// with automatic special tokens, truncation and padding disabled.
#[cfg(feature = "fs")]
fn pinned(id: &str) -> Counter {
    let dir = std::env::var_os("TOCOLO_TEST_CACHE").unwrap();
    Counter::new(
        id,
        tocolo::Options {
            cache: Some(std::path::Path::new(&dir)),
            exact_text: true,
        },
    )
    .unwrap()
}

#[cfg(feature = "fs")]
#[test]
#[ignore = "requires pinned multilingual E5 and KoE5"]
fn multilingual_unigram_cache_threshold_and_edits() {
    let lines: std::collections::BTreeMap<String, String> =
        serde_json::from_str(include_str!("../fixtures/segmentation.json")).unwrap();
    let doc = lines["word_first"].repeat(90);
    let log = lines["suffix_first"].repeat(82);
    for id in ["intfloat/multilingual-e5-large", "nlpai-lab/KoE5"] {
        let c = pinned(id);
        for n in 4095..=4097 {
            check_count(&c, &doc[..n], 1247);
        }
        check_count(&c, &doc, 1260);
        check_count(&c, &log, 1230);
        check_count(&c, &doc, 1260);
    }
}

#[cfg(feature = "fs")]
#[test]
#[ignore = "requires pinned Cohere Transcribe and Phi-3"]
fn control_tokens_preserve_stream_and_piece_budgets() {
    let c = pinned("CohereLabs/cohere-transcribe-03-2026");
    check_count(&c, "<|en|> you", 3);
    for (c, unit) in [
        (c, "<|nospeech|> you "),
        (pinned("microsoft/Phi-3-mini-4k-instruct"), "<s> you "),
    ] {
        let text = unit.repeat(500);
        check_count(&c, &text, 2000);
        let part = c.truncate(&text, 1999).unwrap();
        assert!(c.text_tokens(part).unwrap() <= 1999);
        for chunk in c
            .chunk_with(
                &text,
                tocolo::ChunkOptions {
                    max_tokens: 32,
                    ..Default::default()
                },
            )
            .unwrap()
        {
            assert_eq!(chunk.tokens, c.text_tokens(chunk.text).unwrap());
            assert!(chunk.tokens <= 32);
        }
    }
}

#[cfg(feature = "fs")]
#[test]
#[ignore = "requires pinned Phi-3 and NV-Embed"]
fn marker_counts_across_the_parallel_threshold() {
    let text = "<s> you ".repeat(8192) + "\n";
    for id in ["microsoft/Phi-3-mini-128k-instruct", "nvidia/NV-Embed-v2"] {
        let c = pinned(id);
        let verify = || {
            for (len, expected) in [(65535, 32767), (65536, 32768), (65537, 32769)] {
                assert_eq!(
                    c.text_tokens(&text[..len]).unwrap(),
                    expected,
                    "{id}, {len} bytes"
                );
            }
        };
        #[cfg(feature = "parallel")]
        for workers in [1, 4, 18] {
            rayon::ThreadPoolBuilder::new()
                .num_threads(workers)
                .build()
                .unwrap()
                .install(verify);
        }
        #[cfg(not(feature = "parallel"))]
        verify();
    }
}

#[test]
fn overlap_cannot_repeat_an_already_covered_slice() {
    use tocolo::{ChunkBoundary, ChunkOptions, Options};
    let check = |id, text: &str, max_tokens, overlap_tokens, boundary| {
        let c = Counter::new(id, Options::default()).unwrap();
        let options = ChunkOptions {
            max_tokens,
            overlap_tokens,
            boundary,
        };
        let mut end = 0;
        for part in c.chunk_with(text, options).unwrap() {
            assert!(
                part.start_byte <= end && end < part.end_byte,
                "{id} chunk {}..{} after {end}",
                part.start_byte,
                part.end_byte
            );
            assert_eq!(part.text, &text[part.start_byte..part.end_byte]);
            assert_eq!(part.tokens, c.text_tokens(part.text).unwrap());
            assert!(part.tokens <= max_tokens);
            end = part.end_byte;
        }
        assert_eq!(end, text.len());
    };
    // A zero-token prefix in both the ordinary and indexed search.
    for n in [30, 360] {
        let text = " \n".repeat(10) + &"Hello there. ".repeat(n);
        check("claude-opus-5-5", &text, 8, 2, ChunkBoundary::Paragraph);
    }
    // Retokenizing a suffix can spend the entire budget on the overlap.
    // Cross the byte-span threshold as well as exercising the ordinary search.
    #[cfg(feature = "bundled-openai")]
    for n in [3, 100] {
        check("gpt-4o", &"🫶🏽\n \n\n".repeat(n), 9, 7, ChunkBoundary::Line);
    }
}
