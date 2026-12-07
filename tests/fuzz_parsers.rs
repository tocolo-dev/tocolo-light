//! Deterministic adversarial mutation & property-based tests for binary parsers,
//! UTF-8 token slicers, streaming counters, and conversation trimming.
#![cfg(feature = "media")]
use lexcount::{
    AudioDirection, ChunkBoundary, ChunkOptions, ContentPart, Counter, CustomFormat, Detail,
    Message, Options, Request, Role, ToolCall, TrimOptions, TrimStrategy,
};

/// Fast deterministic PRNG (SplitMix64) so fuzz/property runs need zero extra crates.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    fn next_usize(&mut self, bound: usize) -> usize {
        if bound == 0 {
            0
        } else {
            (self.next_u64() as usize) % bound
        }
    }
    fn bytes(&mut self, len: usize) -> Vec<u8> {
        (0..len).map(|_| (self.next_u64() & 0xff) as u8).collect()
    }
    fn mutate(&mut self, seed: &[u8]) -> Vec<u8> {
        if seed.is_empty() {
            return self.bytes(16);
        }
        let mut out = seed.to_vec();
        match self.next_usize(4) {
            0 => {
                // Truncate at a random byte offset.
                let cut = self.next_usize(out.len());
                out.truncate(cut);
            }
            1 => {
                // Flip 1..=8 random bytes.
                for _ in 0..=self.next_usize(8) {
                    let idx = self.next_usize(out.len());
                    out[idx] ^= (self.next_u64() & 0xff) as u8;
                }
            }
            2 => {
                // Splice 0xFF length-bomb bytes inside the header.
                let idx = self.next_usize(out.len());
                let n = (out.len() - idx).min(8);
                out[idx..idx + n].fill(0xff);
            }
            _ => {
                // Append trailing garbage.
                let extra_len = 1 + self.next_usize(32);
                let extra = self.bytes(extra_len);
                out.extend_from_slice(&extra);
            }
        }
        out
    }
}

#[test]
fn fuzz_custom_tokenizer_parsers_never_panic() {
    let mut rng = Rng::new(0x5eed_cafe_1234_5678);
    let spm_seeds: &[&[u8]] = &[
        b"",
        &[
            0x0a, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x01,
        ],
        &[0x1a, 0x02, 0x08, 0x01, 0x12, 0x80, 0x80, 0x80, 0x80, 0x08],
        &[0x08, 0x00, 0x10, 0x01, 0x18, 0x02, 0x20, 0x03],
    ];
    for seed in spm_seeds {
        let _ = Counter::from_tokenizer_bytes("fuzz-spm", CustomFormat::SentencePiece, seed);
    }
    for _ in 0..150 {
        let len = rng.next_usize(128);
        let blob = rng.bytes(len);
        let _ = Counter::from_tokenizer_bytes("fuzz-spm", CustomFormat::SentencePiece, &blob);
        let _ = Counter::from_tokenizer_bytes("fuzz-hf", CustomFormat::HuggingFaceJson, &blob);
        let _ = Counter::from_tokenizer_bytes("fuzz-tekken", CustomFormat::Tekken, &blob);
        let _ = Counter::from_tokenizer_bytes(
            "fuzz-tiktoken",
            CustomFormat::Tiktoken {
                pattern: r"\s*\S+".into(),
            },
            &blob,
        );
    }
}

#[test]
fn fuzz_media_header_parsers_never_panic() {
    let mut rng = Rng::new(0xdead_beef_0001_0002);
    let gpt = Counter::new("gpt-4o", Options::default()).unwrap();
    let audio = Counter::new("gpt-realtime-2.1", Options::default()).unwrap();

    let png = include_bytes!("fixtures/square.png");
    let wav = include_bytes!("fixtures/silence.wav");
    let pdf = include_bytes!("fixtures/two-pages.pdf");

    // Minimal valid FLAC, OGG/Opus, and MP3 frames as mutation seeds.
    let mut flac = Vec::new();
    flac.extend_from_slice(b"fLaC");
    flac.push(0x80);
    flac.extend_from_slice(&[0, 0, 34]);
    flac.extend_from_slice(&[0; 10]);
    flac.extend_from_slice(&[0x05, 0xdc, 0x00, 0x00, 0x00, 0x00, 0x5d, 0xc0]);
    flac.extend_from_slice(&[0; 16]);

    let mut ogg = Vec::new();
    ogg.extend_from_slice(b"OggS");
    ogg.extend_from_slice(&[0, 2]);
    ogg.extend_from_slice(&0u64.to_le_bytes());
    ogg.extend_from_slice(&[0; 12]);
    ogg.push(1);
    ogg.push(19);
    ogg.extend_from_slice(b"OpusHead");
    ogg.extend_from_slice(&[1, 1, 0, 0, 0x80, 0xbb, 0, 0, 0, 0, 0]);

    let mp3: Vec<u8> = vec![0xff, 0xfb, 0x90, 0x64, 0x00, 0x00, 0x00, 0x00];

    // Exhaustive truncation + random mutations on every container type.
    for seed in [
        png.as_slice(),
        wav.as_slice(),
        pdf.as_slice(),
        &flac,
        &ogg,
        &mp3,
    ] {
        for cut in (0..seed.len().min(64)).step_by(2) {
            let slice = &seed[..cut];
            let _ = gpt.image_bytes(slice, Detail::Auto);
            let _ = gpt.pdf_bytes(slice);
            let _ = audio.wav_bytes(slice, AudioDirection::Input);
            let _ = audio.audio_bytes(slice, AudioDirection::Input, true);
        }
        for _ in 0..40 {
            let m = rng.mutate(seed);
            let _ = gpt.image_bytes(&m, Detail::High);
            let _ = gpt.pdf_bytes(&m);
            let _ = audio.wav_bytes(&m, AudioDirection::Input);
            let _ = audio.audio_bytes(&m, AudioDirection::Input, true);
        }
    }

    // Pure random blobs.
    for _ in 0..100 {
        let len = rng.next_usize(128);
        let blob = rng.bytes(len);
        let _ = gpt.image_bytes(&blob, Detail::Auto);
        let _ = gpt.pdf_bytes(&blob);
        let _ = audio.wav_bytes(&blob, AudioDirection::Output);
        let _ = audio.audio_bytes(&blob, AudioDirection::Output, true);
    }
}

#[test]
fn property_unicode_slicers_and_streaming_invariants() {
    let mut rng = Rng::new(0x1337_babe_9876_5432);
    let alphabet = [
        "hello",
        " ",
        "\n",
        "\n\n",
        ".",
        "!",
        "?",
        "Café",
        "e\u{301}",
        "東京",
        "فارسی",
        "🧪",
        "👨‍👩‍👧‍👦",
        "\0",
        "fn()",
        "12345",
    ];
    let gpt = Counter::new("gpt-4o", Options::default()).unwrap();
    let claude = Counter::new("claude-sonnet-4-6", Options::default()).unwrap();

    for _ in 0..60 {
        let pieces = 1 + rng.next_usize(30);
        let mut s = String::new();
        for _ in 0..pieces {
            s.push_str(alphabet[rng.next_usize(alphabet.len())]);
        }

        for counter in [&gpt, &claude] {
            let budget = 1 + (rng.next_u64() % 16);
            let t = counter.truncate(&s, budget).unwrap();
            assert!(s.starts_with(t));
            assert!(counter.fits(t, budget).unwrap());
            // Maximal at character granularity: one more character no longer fits.
            if t.len() < s.len() {
                let next = s.ceil_char_boundary(t.len() + 1);
                assert!(!counter.fits(&s[..next], budget).unwrap());
            }

            let chunks = counter.chunk_with(
                &s,
                ChunkOptions {
                    max_tokens: budget.max(6),
                    overlap_tokens: 2,
                    boundary: match rng.next_usize(4) {
                        0 => ChunkBoundary::Token,
                        1 => ChunkBoundary::Line,
                        2 => ChunkBoundary::Paragraph,
                        _ => ChunkBoundary::Sentence,
                    },
                },
            );
            if let Ok(list) = chunks {
                assert_eq!(list.first().unwrap().start_byte, 0);
                assert_eq!(list.last().unwrap().end_byte, s.len());
                for ch in list {
                    assert!(ch.tokens <= budget.max(6));
                    assert_eq!(&s[ch.start_byte..ch.end_byte], ch.text);
                }
            }
        }

        // Verify token_spans exact count & contiguous coverage on gpt-4o, and clean Unsupported on Claude.
        let spans = gpt.token_spans(&s).unwrap();
        assert_eq!(spans.len() as u64, gpt.text_tokens(&s).unwrap());
        if !s.is_empty() {
            assert_eq!(spans.first().unwrap().start, 0);
            assert_eq!(spans.last().unwrap().end, s.len());
            assert!(
                spans
                    .windows(2)
                    .all(|w| w[0].end == w[1].start && w[0].start < w[0].end)
            );
        }
        assert!(claude.token_spans(&s).is_err());

        // StreamCounter split on arbitrary UTF-8 char boundaries matches exact GPT-4o count.
        let mut stream = gpt.stream();
        let mut pos = 0;
        while pos < s.len() {
            let step = 1 + rng.next_usize(9);
            let next = s.ceil_char_boundary((pos + step).min(s.len()));
            stream.push(&s[pos..next]).unwrap();
            pos = next;
        }
        assert_eq!(stream.tokens().unwrap(), gpt.text_tokens(&s).unwrap());
    }

    // Long ASCII prose (> 512 B flush threshold) streamed across flushes preserves leading-space
    // BPE tokens and matches full-document count exactly.
    let long_prose =
        "The quick brown fox jumps over the lazy dog and writes clean Rust code. ".repeat(30);
    let mut stream = gpt.stream();
    for chunk in long_prose.as_bytes().chunks(37) {
        let delta = std::str::from_utf8(chunk).unwrap();
        stream.push(delta).unwrap();
    }
    let expected = gpt.text_tokens(&long_prose).unwrap();
    assert_eq!(stream.tokens().unwrap(), expected);
    assert_eq!(stream.finish().unwrap().tokens, expected);

    // Intra-document parallel splitting (>= 256 KB) matches single-pass token_spans count exactly.
    let line = "fn main() { println!(\"Café 南山 🧪 2026\"); } // line\n";
    let huge = line.repeat(6_500); // ~350 KB
    for id in ["gpt-4o", "text-embedding-3-small"] {
        let c = Counter::new(id, Options::default()).unwrap();
        let count = c.text_tokens(&huge).unwrap();
        let spans = c.token_spans(&huge).unwrap();
        assert_eq!(
            count as usize,
            spans.len(),
            "intra-doc parallel mismatch for {id}"
        );
    }
}

#[test]
fn batch_request_counting_and_trimming_match_serial() {
    let gpt = Counter::new("gpt-4o", Options::default()).unwrap();
    let requests: Vec<Request> = (0..24)
        .map(|i| Request {
            system: Some(vec![ContentPart::Text {
                text: "You are concise.".into(),
            }]),
            messages: (0..8)
                .map(|t| {
                    Message::text(
                        if t % 2 == 0 {
                            Role::User
                        } else {
                            Role::Assistant
                        },
                        format!(
                            "Batch item {i}, turn {t}: {}",
                            "token ".repeat(4 + (i + t) % 7)
                        ),
                    )
                })
                .collect(),
            tools: Vec::new(),
            response_format: None,
        })
        .collect();

    let batch_counts = gpt.count_requests_batch(&requests).unwrap();
    assert_eq!(batch_counts.len(), requests.len());
    for (req, cnt) in requests.iter().zip(&batch_counts) {
        assert_eq!(cnt.total, gpt.count_request(req).unwrap().total);
    }

    let opts = TrimOptions {
        max_tokens: 60,
        reserved_output: 10,
        strategy: TrimStrategy::DropOldest,
        preserve_tool_pairs: true,
        truncate_last: false,
    };
    let batch_trims = gpt.trim_requests_batch(&requests, opts).unwrap();
    assert_eq!(batch_trims.len(), requests.len());
    for (req, trimmed) in requests.iter().zip(&batch_trims) {
        let serial = gpt.trim_request(req, opts).unwrap();
        assert_eq!(trimmed.count.total, serial.count.total);
        assert_eq!(trimmed.dropped_messages, serial.dropped_messages);
        assert!(trimmed.count.total <= 50);
    }

    // Multi-model compare & cost-routing across 4 models (exercises rayon parallel path).
    let counters: Vec<Counter> = [
        "gpt-4o",
        "gpt-4o-mini",
        "claude-sonnet-4-6",
        "claude-haiku-4-5",
    ]
    .into_iter()
    .map(|id| Counter::new(id, Options::default()).unwrap())
    .collect();
    let ranked = lexcount::compare_request(
        &counters,
        &requests[0],
        lexcount::CompareOptions {
            output_tokens: 200,
            sort_by_cost: true,
            only_fitting: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(ranked.len(), 4);
    let costs: Vec<u128> = ranked
        .iter()
        .map(|r| {
            r.cost_trillionths_usd
                .as_deref()
                .unwrap()
                .parse::<u128>()
                .unwrap()
        })
        .collect();
    assert!(costs.windows(2).all(|w| w[0] <= w[1]));
    assert_eq!(ranked[0].model, "gpt-4o-mini");
}

#[test]
fn trim_request_drops_the_minimum_number_of_turns() {
    let mut rng = Rng::new(0x7e57_7a1e_0000_0001);
    let words = [
        "alpha ",
        "beta ",
        "Café ",
        "東京 ",
        "fn main() ",
        "12345 ",
        "\n",
    ];
    let counters = [
        Counter::new("gpt-4o", Options::default()).unwrap(),
        Counter::new("claude-sonnet-4-6", Options::default()).unwrap(),
    ];
    for counter in &counters {
        for turns in [2usize, 3, 5, 9, 33, 120] {
            let messages: Vec<Message> = (0..turns)
                .map(|i| {
                    let role = if i % 2 == 0 {
                        Role::User
                    } else {
                        Role::Assistant
                    };
                    let mut text = String::new();
                    for _ in 0..1 + rng.next_usize(60) {
                        text.push_str(words[rng.next_usize(words.len())]);
                    }
                    Message::text(role, text)
                })
                .collect();
            let req = Request {
                system: Some(vec![ContentPart::Text {
                    text: "Be concise.".into(),
                }]),
                messages,
                tools: Vec::new(),
                response_format: None,
            };
            let with = |kept: Vec<Message>| Request {
                messages: kept,
                ..req.clone()
            };
            let full = counter.count_request(&req).unwrap().total;
            let last_only = counter
                .count_request(&with(vec![req.messages[turns - 1].clone()]))
                .unwrap()
                .total;
            for _ in 0..6 {
                let budget = last_only + rng.next_u64() % (full - last_only).max(1);
                for strategy in [TrimStrategy::DropOldest, TrimStrategy::KeepFirstAndLast] {
                    let result = counter.trim_request(
                        &req,
                        TrimOptions {
                            max_tokens: budget,
                            reserved_output: 0,
                            strategy,
                            preserve_tool_pairs: true,
                            truncate_last: false,
                        },
                    );
                    let Ok(result) = result else {
                        continue;
                    };
                    assert!(result.count.total <= budget);
                    let k = result.dropped_messages;
                    assert_eq!(
                        result.count.total,
                        counter.count_request(&result.request).unwrap().total
                    );
                    if k == 0 {
                        continue;
                    }
                    // Restoring the most recently dropped turn must exceed the budget.
                    let fewer: Vec<Message> = match strategy {
                        TrimStrategy::DropOldest => req.messages[k - 1..].to_vec(),
                        TrimStrategy::KeepFirstAndLast => {
                            let mut kept = vec![req.messages[0].clone()];
                            kept.extend_from_slice(&req.messages[k..]);
                            kept
                        }
                    };
                    assert!(
                        counter.count_request(&with(fewer)).unwrap().total > budget,
                        "{} turns={turns} budget={budget} {strategy:?} dropped {k} but fewer fit",
                        counter.model().id
                    );
                }
            }
        }
    }
}

#[test]
fn trim_request_preserves_tool_pairs_strategies_and_truncation() {
    let gpt = Counter::new("gpt-4o", Options::default()).unwrap();
    let req = Request {
        system: Some(vec![ContentPart::Text {
            text: "You are a helpful coding assistant.".into(),
        }]),
        messages: vec![
            Message::text(
                Role::User,
                "First anchor question about Rust ownership and lifetimes.",
            ),
            Message {
                role: Role::Assistant,
                name: None,
                content: Vec::new(),
                tool_calls: vec![ToolCall {
                    id: Some("call_1".into()),
                    name: "search_docs".into(),
                    arguments: "{\"query\":\"ownership borrow checker\"}".into(),
                }],
                tool_call_id: None,
                reasoning_content: None,
            },
            Message {
                role: Role::Tool,
                name: None,
                content: vec![ContentPart::Text {
                    text: "Rust enforces ownership at compile time with zero runtime overhead."
                        .into(),
                }],
                tool_calls: Vec::new(),
                tool_call_id: Some("call_1".into()),
                reasoning_content: None,
            },
            Message::text(
                Role::Assistant,
                "Here is a summary of ownership rules in Rust.",
            ),
            Message::text(Role::User, "What about Pin and Unpin?"),
        ],
        tools: Vec::new(),
        response_format: None,
    };

    let full = gpt.count_request(&req).unwrap();
    assert!(full.total > 60);

    // 1. KeepFirstAndLast drops the middle tool-call + tool-result pair atomically.
    let mid_budget = full.total - 10;
    let keep_ends = gpt
        .trim_request(
            &req,
            TrimOptions {
                max_tokens: mid_budget,
                reserved_output: 0,
                strategy: TrimStrategy::KeepFirstAndLast,
                preserve_tool_pairs: true,
                truncate_last: false,
            },
        )
        .unwrap();
    assert!(keep_ends.count.total <= mid_budget);
    assert!(keep_ends.dropped_messages >= 2);
    // Anchor first user message and final user message are both preserved!
    assert_eq!(keep_ends.request.messages.first().unwrap().role, Role::User);
    assert_eq!(keep_ends.request.messages.last().unwrap().role, Role::User);
    // Never leave an orphaned Role::Tool message without a preceding tool_calls assistant turn.
    for (idx, msg) in keep_ends.request.messages.iter().enumerate() {
        if msg.role == Role::Tool {
            assert!(idx > 0);
            let prev = &keep_ends.request.messages[idx - 1];
            assert!(prev.role == Role::Tool || !prev.tool_calls.is_empty());
        }
    }

    // 2. DropOldest + truncate_last handles tight budgets where even the last prompt must shrink.
    let long_last = Request {
        system: Some(vec![ContentPart::Text {
            text: "Short sys.".into(),
        }]),
        messages: vec![
            Message::text(Role::User, "Old message to drop completely."),
            Message::text(
                Role::User,
                "Newest message with many repeated words to force truncation ".repeat(15),
            ),
        ],
        tools: Vec::new(),
        response_format: None,
    };
    let tight = gpt
        .trim_request(
            &long_last,
            TrimOptions {
                max_tokens: 45,
                reserved_output: 10,
                strategy: TrimStrategy::DropOldest,
                preserve_tool_pairs: true,
                truncate_last: true,
            },
        )
        .unwrap();
    assert!(tight.count.total <= 35);
    assert_eq!(tight.dropped_messages, 1);
    assert!(tight.truncated_last);

    // 3. Impossible budget (fixed system overhead > budget) fails cleanly.
    assert!(
        gpt.trim_request(
            &long_last,
            TrimOptions {
                max_tokens: 5,
                reserved_output: 0,
                strategy: TrimStrategy::DropOldest,
                preserve_tool_pairs: true,
                truncate_last: true,
            },
        )
        .is_err()
    );
}
