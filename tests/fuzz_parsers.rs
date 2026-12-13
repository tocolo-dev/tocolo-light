//! Deterministic adversarial mutation & property-based tests for binary parsers,
//! UTF-8 token slicers, streaming counters, and conversation trimming.
#![cfg(feature = "media")]
use tocolo::{
    AudioDirection, ChunkBoundary, ChunkOptions, ContentPart, Counter, CustomFormat, Detail,
    Message, ModelLimits, Options, Request, Role, SampleOptions, ToolCall, TrimOptions,
    TrimStrategy,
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
    let ranked = tocolo::compare_request(
        &counters,
        &requests[0],
        tocolo::CompareOptions {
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
                        _ => unreachable!(),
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

#[test]
fn fuzz_adversarial_audio_containers_never_panic_and_enforce_invariants() {
    let mut rng = Rng::new(0x0a0d_1000_f022_2026);
    let audio = Counter::new("gpt-realtime-2.1", Options::default()).unwrap();

    // 1. Pure-Rust WAV adversarial seeds:
    // (a) WAVE_FORMAT_EXTENSIBLE (0xFFFE, 40-byte fmt) + odd-sized JUNK chunk + LIST-smuggled "data".
    let mut wav_ext = Vec::new();
    wav_ext.extend_from_slice(b"RIFF");
    wav_ext.extend_from_slice(&0u32.to_le_bytes()); // patched below
    wav_ext.extend_from_slice(b"WAVE");
    // Odd-sized JUNK chunk (5 bytes + 1 pad byte)
    wav_ext.extend_from_slice(b"JUNK");
    wav_ext.extend_from_slice(&5u32.to_le_bytes());
    wav_ext.extend_from_slice(b"hello\0");
    // LIST chunk smuggling a fake "data" header inside its body
    wav_ext.extend_from_slice(b"LIST");
    wav_ext.extend_from_slice(&16u32.to_le_bytes());
    wav_ext.extend_from_slice(b"INFOdata");
    wav_ext.extend_from_slice(&0x00ff_ffffu32.to_le_bytes());
    wav_ext.extend_from_slice(b"xxxx");
    // WAVE_FORMAT_EXTENSIBLE fmt chunk (40 bytes): 24 kHz, mono, 16-bit PCM (block_align = 2)
    wav_ext.extend_from_slice(b"fmt ");
    wav_ext.extend_from_slice(&40u32.to_le_bytes());
    wav_ext.extend_from_slice(&0xFFFEu16.to_le_bytes());
    wav_ext.extend_from_slice(&1u16.to_le_bytes()); // channels
    wav_ext.extend_from_slice(&24_000u32.to_le_bytes()); // sample rate
    wav_ext.extend_from_slice(&48_000u32.to_le_bytes()); // byte rate
    wav_ext.extend_from_slice(&2u16.to_le_bytes()); // block align
    wav_ext.extend_from_slice(&16u16.to_le_bytes()); // bits per sample
    wav_ext.extend_from_slice(&22u16.to_le_bytes()); // cbSize
    wav_ext.extend_from_slice(&16u16.to_le_bytes()); // valid bits
    wav_ext.extend_from_slice(&4u32.to_le_bytes()); // channel mask
    wav_ext.extend_from_slice(&[
        0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b,
        0x71,
    ]);
    // Real data chunk: 48,000 bytes = 24,000 frames = 1.0 s -> 10 input tokens on gpt-realtime-2.1
    wav_ext.extend_from_slice(b"data");
    wav_ext.extend_from_slice(&48_000u32.to_le_bytes());
    wav_ext.resize(wav_ext.len() + 48_000, 0);
    let riff_size = (wav_ext.len() - 8) as u32;
    wav_ext[4..8].copy_from_slice(&riff_size.to_le_bytes());
    assert_eq!(
        audio
            .wav_bytes(&wav_ext, AudioDirection::Input)
            .unwrap()
            .tokens,
        10
    );

    // (b) Streamed WAV (0xFFFFFFFF data size) with 24,000 bytes actually present = 0.5 s = 5 tokens.
    let mut wav_streamed = Vec::new();
    wav_streamed.extend_from_slice(b"RIFF");
    wav_streamed.extend_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
    wav_streamed.extend_from_slice(b"WAVEfmt ");
    wav_streamed.extend_from_slice(&16u32.to_le_bytes());
    wav_streamed.extend_from_slice(&1u16.to_le_bytes());
    wav_streamed.extend_from_slice(&1u16.to_le_bytes());
    wav_streamed.extend_from_slice(&24_000u32.to_le_bytes());
    wav_streamed.extend_from_slice(&48_000u32.to_le_bytes());
    wav_streamed.extend_from_slice(&2u16.to_le_bytes());
    wav_streamed.extend_from_slice(&16u16.to_le_bytes());
    wav_streamed.extend_from_slice(b"data");
    wav_streamed.extend_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
    wav_streamed.resize(wav_streamed.len() + 24_000, 0);
    assert_eq!(
        audio
            .wav_bytes(&wav_streamed, AudioDirection::Input)
            .unwrap()
            .tokens,
        5
    );

    // (c) Malformed WAV headers (channels = 0, block_align = 0) must fail cleanly.
    let mut wav_bad_ch = wav_streamed[..64].to_vec();
    wav_bad_ch[22..24].copy_from_slice(&0u16.to_le_bytes());
    assert!(audio.wav_bytes(&wav_bad_ch, AudioDirection::Input).is_err());
    let mut wav_bad_align = wav_streamed[..64].to_vec();
    wav_bad_align[32..34].copy_from_slice(&0u16.to_le_bytes());
    assert!(
        audio
            .wav_bytes(&wav_bad_align, AudioDirection::Input)
            .is_err()
    );

    // 2. MP3 adversarial seeds: CRC-16 + Xing, VBRI, ID3v2.4 with footer, and JPEG APP2 trap.
    // MPEG-1 Layer III, 128 kbps, 44.1 kHz, mono, CRC protected (0xFF 0xFA, frame len = 417 B).
    let mut mp3_crc_xing = vec![0u8; 417];
    mp3_crc_xing[0..4].copy_from_slice(&[0xff, 0xfa, 0x90, 0xc4]);
    // Side info for MPEG-1 mono is 17 bytes + 2 bytes CRC => Xing starts at 4 + 2 + 17 = 23.
    mp3_crc_xing[23..27].copy_from_slice(b"Xing");
    mp3_crc_xing[27..31].copy_from_slice(&1u32.to_be_bytes()); // frames flag
    mp3_crc_xing[31..35].copy_from_slice(&39u32.to_be_bytes()); // 39 * 1152 / 44100 ≈ 1.02 s
    assert!(
        audio
            .audio_bytes(&mp3_crc_xing, AudioDirection::Input, true)
            .is_ok()
    );

    // VBRI header at offset 36 inside MPEG-1 Layer III stereo (no CRC).
    let mut mp3_vbri = vec![0u8; 417];
    mp3_vbri[0..4].copy_from_slice(&[0xff, 0xfb, 0x90, 0x00]);
    mp3_vbri[36..40].copy_from_slice(b"VBRI");
    mp3_vbri[50..54].copy_from_slice(&38u32.to_be_bytes());
    assert!(
        audio
            .audio_bytes(&mp3_vbri, AudioDirection::Input, true)
            .is_ok()
    );

    // ID3v2.4 tag with footer flag (0x10) prepended before mp3_vbri.
    let mut mp3_id3_footer = Vec::new();
    mp3_id3_footer.extend_from_slice(b"ID3");
    mp3_id3_footer.extend_from_slice(&[4, 0, 0x10, 0, 0, 0, 10]); // 10-byte body + 10-byte footer
    mp3_id3_footer.extend_from_slice(&[0; 20]);
    mp3_id3_footer.extend_from_slice(&mp3_vbri);
    assert!(
        audio
            .audio_bytes(&mp3_id3_footer, AudioDirection::Input, true)
            .is_ok()
    );

    // JPEG APP2 (FF D8 FF E2 ...) mutated buffers MUST NEVER be misidentified as MP3!
    let mut jpeg_seed = vec![0xff, 0xd8, 0xff, 0xe2, 0x00, 0x18];
    jpeg_seed.extend_from_slice(b"ICC_PROFILE\0\x01\x01");
    jpeg_seed.extend_from_slice(&[0xff, 0xfb, 0x90, 0x64, 0x00, 0x00, 0x00, 0x00]);
    for _ in 0..80 {
        let mut m = rng.mutate(&jpeg_seed);
        if m.len() >= 2 {
            m[0] = 0xff;
            m[1] = 0xd8;
        }
        assert!(
            audio.audio_bytes(&m, AudioDirection::Input, true).is_err(),
            "JPEG SOI buffer was mistakenly accepted as MP3"
        );
    }

    // 3. Empty 0-sample FLAC (no trailing audio frames) vs streamed FLAC (total_samples == 0 + audio frames).
    let mut flac_empty = Vec::new();
    flac_empty.extend_from_slice(b"fLaC");
    flac_empty.push(0x80);
    flac_empty.extend_from_slice(&[0, 0, 34]);
    flac_empty.extend_from_slice(&[0; 10]);
    // 24 kHz sample rate (0x05DC0), 1 channel, 16 bps, 0 total samples
    flac_empty.extend_from_slice(&[0x05, 0xdc, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00]);
    flac_empty.extend_from_slice(&[0; 16]);
    assert_eq!(
        audio
            .audio_bytes(&flac_empty, AudioDirection::Input, true)
            .unwrap()
            .tokens,
        0
    );
    let mut flac_stream = flac_empty.clone();
    flac_stream.extend_from_slice(&[0xff, 0xf8, 0x69, 0x02, 0x00, 0x00, 0x00, 0x00]);
    assert!(
        audio
            .audio_bytes(&flac_stream, AudioDirection::Input, true)
            .is_err()
    );

    // 4. Multi-page OGG/Opus with spoofed "OggS\0" inside payload + mismatched serial + channels == 0.
    let make_ogg_page = |flags: u8, granule: u64, serial: u32, seq: u32, payload: &[u8]| {
        let mut p = Vec::new();
        p.extend_from_slice(b"OggS");
        p.push(0);
        p.push(flags);
        p.extend_from_slice(&granule.to_le_bytes());
        p.extend_from_slice(&serial.to_le_bytes());
        p.extend_from_slice(&seq.to_le_bytes());
        p.extend_from_slice(&0u32.to_le_bytes()); // crc
        p.push(1);
        p.push(payload.len() as u8);
        p.extend_from_slice(payload);
        p
    };
    let mut opus_head = Vec::new();
    opus_head.extend_from_slice(b"OpusHead");
    opus_head.extend_from_slice(&[1, 1, 0, 0, 0x80, 0xbb, 0, 0, 0, 0, 0]); // 1 ch, preskip 0
    let mut ogg_multi = make_ogg_page(0x02, 0, 42, 0, &opus_head);
    // Page with embedded "OggS\0" payload bytes on the right serial (48,000 samples = 1.0 s)
    ogg_multi.extend_from_slice(&make_ogg_page(0x04, 48_000, 42, 1, b"OggS\0fake_header"));
    // Unrelated serial page with huge granule should be ignored.
    ogg_multi.extend_from_slice(&make_ogg_page(0x04, 48_000_000, 99, 1, b"other"));
    assert_eq!(
        audio
            .audio_bytes(&ogg_multi, AudioDirection::Input, true)
            .unwrap()
            .tokens,
        10
    );

    let mut opus_zero_ch = opus_head.clone();
    opus_zero_ch[9] = 0; // channels == 0
    let ogg_bad_ch = make_ogg_page(0x02, 48_000, 7, 0, &opus_zero_ch);
    assert!(
        audio
            .audio_bytes(&ogg_bad_ch, AudioDirection::Input, true)
            .is_err()
    );

    // Mutate all adversarial seeds heavily to guarantee zero panics / OOB / overflow.
    for seed in [
        &wav_ext[..wav_ext.len().min(256)],
        &wav_streamed[..wav_streamed.len().min(256)],
        &mp3_crc_xing,
        &mp3_vbri,
        &mp3_id3_footer,
        &flac_stream,
        &ogg_multi,
        &ogg_bad_ch,
    ] {
        for _ in 0..60 {
            let m = rng.mutate(seed);
            let _ = audio.wav_bytes(&m, AudioDirection::Input);
            let _ = audio.audio_bytes(&m, AudioDirection::Input, true);
            let _ = audio.audio_bytes(&m, AudioDirection::Output, false);
        }
    }
}

#[test]
fn property_stream_counter_matches_exact_across_flushes_and_adversarial_utf8() {
    let mut rng = Rng::new(0x57ea_11ed_c0de_2026);
    let fragments = [
        "hello",
        " world",
        "\n",
        "\n\n",
        "\r\n",
        "   \n  ",
        "'s",
        "'ſ",
        "don't",
        "{\"a\":1,\"b\":\"x\"}",
        "!@#\n/api",
        "   ",
        "\t\t",
        "Café",
        "e\u{301}",
        "東京",
        "🧪",
        "👨‍👩‍👧‍👦",
        "\0",
        "1234567890",
    ];
    let counters = [
        Counter::new("gpt-4o", Options::default()).unwrap(),
        Counter::new("text-embedding-3-small", Options::default()).unwrap(),
        Counter::new("claude-opus-5-5", Options::default()).unwrap(),
    ];

    for case in 0..30 {
        // Ensure each doc is 1.2–2.5 KB so StreamCounter crosses multiple 512 B flush boundaries.
        let mut s = String::with_capacity(2048);
        while s.len() < 1_400 + rng.next_usize(900) {
            s.push_str(fragments[rng.next_usize(fragments.len())]);
        }
        for counter in &counters {
            let exact = counter.text_tokens(&s).unwrap();
            let mut stream = counter.stream();
            let mut pos = 0;
            let mut pushes = 0u64;
            while pos < s.len() {
                let step = if rng.next_usize(10) == 0 {
                    300 + rng.next_usize(350)
                } else {
                    1 + rng.next_usize(95)
                };
                let next = s.ceil_char_boundary((pos + step).min(s.len()));
                stream.push(&s[pos..next]).unwrap();
                pushes += 1;
                pos = next;
            }
            assert_eq!(stream.total_bytes(), s.len() as u64);
            assert_eq!(stream.chunk_count(), pushes);
            assert_eq!(
                stream.tokens().unwrap(),
                exact,
                "stream mismatch for {} case {case}",
                counter.model().id
            );
            assert_eq!(stream.finish().unwrap().tokens, exact);
        }
    }
}

#[test]
fn property_parallel_matches_serial_on_adversarial_large_docs() {
    let mut rng = Rng::new(0x9a1a_11e1_5ea1_2026);
    let lines = [
        "  \"key\": \"Café 南山 🧪 'ſ don't\",\n",
        "!@#\n/api/v2/items?a=1&b=2\r\n",
        "\n\n    fn add(x: u64) -> u64 { x + 1 } // 123456\n",
        "{\"nested\":{\"arr\":[1,2,3],\"ok\":true}}\n",
        "    \t   leading spaces and tabs\n\n",
    ];
    let mut doc = String::with_capacity(320 * 1024);
    while doc.len() < 300 * 1024 {
        doc.push_str(lines[rng.next_usize(lines.len())]);
    }

    // 1. Span-capable BPE engines: text_tokens (parallel >= 256 KB) == token_spans (serial).
    for id in ["gpt-4o", "text-embedding-3-small"] {
        let c = Counter::new(id, Options::default()).unwrap();
        let par = c.text_tokens(&doc).unwrap();
        let ser = c.token_spans(&doc).unwrap().len() as u64;
        assert_eq!(par, ser, "parallel vs serial mismatch on {id}");
    }

    // 2. Claude DFA engines: text_tokens (parallel >= 256 KB) == StreamCounter fed in 4 KB pieces
    //    (each flush stays well below the parallel threshold, exercising serial counting).
    for id in ["claude-opus-5-5", "claude-haiku-4-5-20251001"] {
        let c = Counter::new(id, Options::default()).unwrap();
        let par = c.text_tokens(&doc).unwrap();
        let mut stream = c.stream();
        let mut pos = 0;
        while pos < doc.len() {
            let next = doc.ceil_char_boundary((pos + 4096).min(doc.len()));
            stream.push(&doc[pos..next]).unwrap();
            pos = next;
        }
        let ser = stream.finish().unwrap().tokens;
        assert_eq!(par, ser, "parallel vs serial mismatch on {id}");
    }
}

#[test]
fn property_estimate_sampled_and_check_context_invariants() {
    let mut rng = Rng::new(0xe571_a7e0_5a11_2026);
    let gpt = Counter::new("gpt-4o", Options::default()).unwrap();
    let claude = Counter::new("claude-opus-5-5", Options::default()).unwrap();

    let docs = [
        String::new(),
        "hello world Café 🧪".to_string(),
        "fn main() { println!(\"hello 2026 南山\"); }\n".repeat(120),
        "The quick brown fox jumps over the lazy dog. {\"k\":123}\n".repeat(600),
    ];

    let special_floats = [
        -1.0,
        0.0,
        0.01,
        0.05,
        0.25,
        0.99,
        1.5,
        f64::NAN,
        f64::INFINITY,
    ];
    for counter in [&gpt, &claude] {
        for doc in &docs {
            let exact = counter.text_tokens(doc).unwrap();
            for _ in 0..10 {
                let min_strata = match rng.next_usize(5) {
                    0 => 0,
                    1 => 1,
                    2 => 4 + rng.next_usize(12),
                    3 => 16,
                    _ => usize::MAX / 2,
                };
                let max_strata = match rng.next_usize(5) {
                    0 => 0,
                    1 => 2,
                    2 => 8 + rng.next_usize(24),
                    3 => min_strata.saturating_sub(4),
                    _ => usize::MAX,
                };
                let window_bytes = match rng.next_usize(5) {
                    0 => 0,
                    1 => 1,
                    2 => 64 + rng.next_usize(256),
                    3 => 1_000_000,
                    _ => usize::MAX,
                };
                let opts = SampleOptions {
                    max_relative_error: special_floats[rng.next_usize(special_floats.len())],
                    window_bytes,
                    min_strata,
                    max_strata,
                    max_sample_fraction: special_floats[rng.next_usize(special_floats.len())],
                };
                let expected_valid = opts.max_relative_error.is_finite()
                    && opts.max_relative_error > 0.0
                    && opts.max_relative_error < 1.0
                    && (64..=(1 << 20)).contains(&opts.window_bytes)
                    && opts.max_sample_fraction.is_finite()
                    && opts.max_sample_fraction > 0.0
                    && opts.max_sample_fraction <= 1.0
                    && opts.max_strata >= 4
                    && opts.max_strata >= opts.min_strata
                    && opts.min_strata <= (1 << 20)
                    && opts.max_strata <= (1 << 20);
                match counter.estimate_sampled(doc, opts) {
                    Ok(est) => {
                        assert!(
                            expected_valid,
                            "estimate_sampled accepted invalid options: {:?}",
                            opts
                        );
                        assert_eq!(est.total_bytes, doc.len() as u64);
                        assert!(
                            est.lower_bound_95 <= est.tokens && est.tokens <= est.upper_bound_95,
                            "inverted CI on {}: {:?}",
                            counter.model().id,
                            est
                        );
                        if est.exact_fallback {
                            assert_eq!(est.tokens, exact);
                            assert_eq!(est.lower_bound_95, exact);
                            assert_eq!(est.upper_bound_95, exact);
                        }
                    }
                    Err(_) => {
                        assert!(
                            !expected_valid,
                            "unexpected estimate_sampled error for valid options: {:?}",
                            opts
                        );
                    }
                }
            }
        }
    }

    // Sparse-burst adversarial document: mostly whitespace with a dense high-token core.
    // check_context_sampled must escalate rather than falsely reporting fits == true.
    let mut sparse_burst = " ".repeat(200_000);
    sparse_burst.push_str(&"a,b,c,d,e,f,g,h,i,j,k,l,m,n,o,p;".repeat(400));
    sparse_burst.push_str(&" ".repeat(200_000));
    let exact = gpt.text_tokens(&sparse_burst).unwrap();
    let tight_limits = ModelLimits {
        context_window: Some(exact - 1),
        max_input_tokens: None,
        max_output_tokens: None,
    };
    let checked = gpt
        .check_context_sampled(
            &sparse_burst,
            0,
            Some(tight_limits),
            SampleOptions::default(),
        )
        .unwrap();
    assert_eq!(checked.context.fits, Some(false));
}

#[test]
#[ignore = "requires pinned tokenizers in TOCOLO_TEST_CACHE"]
fn property_stream_and_parallel_invariants_across_cached_engines() {
    let cache = std::env::var_os("TOCOLO_TEST_CACHE")
        .expect("set TOCOLO_TEST_CACHE to run cached engine property tests");
    let cache_path = std::path::PathBuf::from(&cache);
    let mut rng = Rng::new(0xcac4_e000_1234_9999);
    let lines = [
        "  \"msg\": \"Hello world Café 南山 🧪 'ſ\",\n",
        "!@#\n/v1/chat\r\n",
        "\n\nfn main() { let x = 42; }\n",
        "   leading spaces   \n",
    ];
    let mut small = String::new();
    while small.len() < 1_800 {
        small.push_str(lines[rng.next_usize(lines.len())]);
    }
    let mut large = String::with_capacity(300 * 1024);
    while large.len() < 280 * 1024 {
        large.push_str(lines[rng.next_usize(lines.len())]);
    }

    for id in [
        "Qwen/Qwen3-8B",
        "google/gemma-4-12B-it",
        "command-a-03-2025",
        "BAAI/bge-m3",
        "gemini-2.5-pro",
    ] {
        let c = Counter::new(
            id,
            Options {
                cache: Some(cache_path.as_path()),
                exact_text: false,
            },
        )
        .unwrap();
        // Multi-flush streaming == exact.
        let exact_small = c.text_tokens(&small).unwrap();
        let mut s = c.stream();
        let mut pos = 0;
        while pos < small.len() {
            let next = small.ceil_char_boundary((pos + 73).min(small.len()));
            s.push(&small[pos..next]).unwrap();
            pos = next;
        }
        assert_eq!(
            s.finish().unwrap().tokens,
            exact_small,
            "stream mismatch on {id}"
        );

        // Large parallel == serial stream.
        let par = c.text_tokens(&large).unwrap();
        let mut ls = c.stream();
        let mut lpos = 0;
        while lpos < large.len() {
            let next = large.ceil_char_boundary((lpos + 4096).min(large.len()));
            ls.push(&large[lpos..next]).unwrap();
            lpos = next;
        }
        assert_eq!(
            par,
            ls.finish().unwrap().tokens,
            "parallel mismatch on {id}"
        );
    }
}

#[test]
fn wave_a1_adversarial_complexity_overflow_and_tokenizer_bombs() {
    // 1. C1: Leading combining mark + 500k uppercase letters must NEVER hit fancy_regex backtrack limit
    //    or silently truncate gpt-4o to 0 tokens.
    let gpt = Counter::new("gpt-4o", Options::default()).unwrap();
    let mut combining_bomb = String::with_capacity(500_020);
    combining_bomb.push('\u{0301}');
    for _ in 0..500_005 {
        combining_bomb.push('A');
    }
    combining_bomb.push_str(" hello world");
    let c_comb = gpt.text_tokens(&combining_bomb).unwrap();
    assert!(c_comb > 10_000, "combining bomb truncated to {c_comb}");
    assert_eq!(
        c_comb as usize,
        gpt.token_spans(&combining_bomb).unwrap().len()
    );

    // 2. C2: CountBreakdown u64 overflow on extreme Video part must return Err, never wrap/panic.
    let claude = Counter::new("claude-opus-5-5", Options::default()).unwrap();
    let overflow_req = Request {
        system: None,
        messages: vec![Message {
            role: Role::User,
            name: None,
            content: vec![ContentPart::Video {
                duration_ms: u64::MAX,
                fps: Some(1000.0),
                width: Some(1),
                height: Some(1),
                detail: Detail::Auto,
            }],
            tool_calls: Vec::new(),
            tool_call_id: None,
            reasoning_content: None,
        }],
        tools: Vec::new(),
        response_format: None,
    };
    assert!(claude.count_request(&overflow_req).is_err());

    // 3. C3: Custom tokenizer.json stack-overflow bomb (200 flat Sequence stages) and
    //    exponential OOM bomb (35 Replace "a" -> "aa" normalizer steps) must fail cleanly.
    let stages: String = std::iter::repeat_n(r#"{"type":"Digits","individual_digits":true}"#, 200)
        .collect::<Vec<_>>()
        .join(",");
    let seq_bomb = format!(
        r#"{{"version":"1.0","pre_tokenizer":{{"type":"Sequence","pretokenizers":[{stages},{{"type":"ByteLevel"}}]}},"model":{{"type":"BPE","vocab":{{"a":0}},"merges":[]}}}}"#
    );
    assert!(
        Counter::from_tokenizer_bytes(
            "seq-bomb",
            CustomFormat::HuggingFaceJson,
            seq_bomb.as_bytes()
        )
        .is_err()
    );
    let reps: String = std::iter::repeat_n(
        r#"{"type":"Replace","pattern":{"String":"a"},"content":"aa"}"#,
        35,
    )
    .collect::<Vec<_>>()
    .join(",");
    let oom_bomb = format!(
        r#"{{"version":"1.0","normalizer":{{"type":"Sequence","normalizers":[{reps}]}},"pre_tokenizer":{{"type":"Metaspace","replacement":"▁"}},"model":{{"type":"Unigram","unk_id":0,"vocab":[["<unk>",0.0],["a",-1.0]]}}}}"#
    );
    assert!(
        Counter::from_tokenizer_bytes(
            "oom-bomb",
            CustomFormat::HuggingFaceJson,
            oom_bomb.as_bytes()
        )
        .is_err()
    );

    // 4. H2: chunk_with / chunks on long single-piece whitespace runs finishes fast and respects max_tokens.
    let long_spaces = " ".repeat(50_000);
    let chunks = gpt
        .chunk_with(
            &long_spaces,
            ChunkOptions {
                max_tokens: 16,
                overlap_tokens: 2,
                boundary: ChunkBoundary::Token,
            },
        )
        .unwrap();
    assert!(!chunks.is_empty());
    assert!(chunks.iter().all(|c| c.tokens <= 16));

    // 5. H4: Vision::Gemma4 extreme aspect ratio (u32::MAX, 1) completes in O(1).
    let gemma4 = Counter::new("google/gemma-4-12B-it", Options::default()).unwrap();
    assert!(gemma4.image(u32::MAX, 1, Detail::Original).unwrap().tokens <= 1122);
    assert!(
        gemma4
            .video(1000, Some(1.0), None, None, Detail::Auto)
            .is_err()
    );

    // 6. H13: Truncated OGG/Opus page must return Err instead of silently returning 0 tokens.
    let audio = Counter::new("gpt-realtime-2.1", Options::default()).unwrap();
    let mut ogg_trunc = Vec::new();
    ogg_trunc.extend_from_slice(b"OggS");
    ogg_trunc.extend_from_slice(&[0, 2]);
    ogg_trunc.extend_from_slice(&0u64.to_le_bytes());
    ogg_trunc.extend_from_slice(&1u32.to_le_bytes());
    ogg_trunc.extend_from_slice(&0u32.to_le_bytes());
    ogg_trunc.extend_from_slice(&0u32.to_le_bytes());
    ogg_trunc.push(1);
    ogg_trunc.push(19);
    ogg_trunc.extend_from_slice(b"OpusHead");
    ogg_trunc.extend_from_slice(&[1, 1, 0, 0, 0x80, 0xbb, 0, 0, 0, 0, 0]);
    ogg_trunc.extend_from_slice(b"OggS\x00\x04\x00\x00");
    assert!(
        audio
            .audio_bytes(&ogg_trunc, AudioDirection::Input, true)
            .is_err()
    );
}

fn zlib_repeated_byte(byte: u8, count: usize) -> Vec<u8> {
    // Minimal RFC 1950 + RFC 1951 fixed-Huffman stream encoding `byte` followed by
    // (length=258, distance=1) back-references.
    struct BitWriter {
        out: Vec<u8>,
        cur: u32,
        bits: u32,
    }
    impl BitWriter {
        fn push_lsb(&mut self, val: u32, n: u32) {
            self.cur |= val << self.bits;
            self.bits += n;
            while self.bits >= 8 {
                self.out.push((self.cur & 0xff) as u8);
                self.cur >>= 8;
                self.bits -= 8;
            }
        }
        fn push_msb(&mut self, val: u32, n: u32) {
            for i in (0..n).rev() {
                self.push_lsb((val >> i) & 1, 1);
            }
        }
        fn emit_lit(&mut self, b: u8) {
            if b <= 143 {
                self.push_msb(0x30 + u32::from(b), 8);
            } else {
                self.push_msb(0x190 + u32::from(b - 144), 9);
            }
        }
        fn finish(mut self) -> Vec<u8> {
            if self.bits > 0 {
                self.out.push((self.cur & 0xff) as u8);
            }
            self.out
        }
    }
    let mut bw = BitWriter {
        out: vec![0x78, 0x9c], // zlib header (DEFLATE, 32K window)
        cur: 0,
        bits: 0,
    };
    bw.push_lsb(1, 1); // BFINAL = 1
    bw.push_lsb(1, 2); // BTYPE = 01 (fixed Huffman)
    if count > 0 {
        bw.emit_lit(byte);
        let mut rem = count - 1;
        while rem >= 258 {
            bw.push_msb(0b1100_0101, 8); // symbol 285 (len 258): 197 = 0xC5 (8 bits)
            bw.push_msb(0, 5); // distance code 0 (dist 1)
            rem -= 258;
        }
        for _ in 0..rem {
            bw.emit_lit(byte);
        }
    }
    bw.push_msb(0, 7); // symbol 256 (end of block)
    let mut out = bw.finish();
    // Adler-32 checksum of `count` copies of `byte`.
    let mut s1 = 1u64;
    let mut s2 = 0u64;
    for _ in 0..count {
        s1 = (s1 + u64::from(byte)) % 65521;
        s2 = (s2 + s1) % 65521;
    }
    let adler = ((s2 as u32) << 16) | (s1 as u32);
    out.extend_from_slice(&adler.to_be_bytes());
    out
}

#[test]
fn security_audit_wave1_to_wave3_dos_and_parser_regressions() {
    use std::time::Instant;

    // 1. Hostile Replace bomb attached to a ByteLevel BPE model must be rejected both with
    //    and without `--features hf-tokenizers`.
    let reps: String = std::iter::repeat_n(
        r#"{"type":"Replace","pattern":{"String":"a"},"content":"aa"}"#,
        20,
    )
    .collect::<Vec<_>>()
    .join(",");
    let bpe_bomb = format!(
        r#"{{"version":"1.0","normalizer":{{"type":"Sequence","normalizers":[{reps}]}},"pre_tokenizer":{{"type":"ByteLevel","add_prefix_space":false}},"model":{{"type":"BPE","vocab":{{"a":0}},"merges":[]}}}}"#
    );
    assert!(
        Counter::from_tokenizer_bytes(
            "bpe-replace-bomb",
            CustomFormat::HuggingFaceJson,
            bpe_bomb.as_bytes()
        )
        .is_err()
    );

    // 2. Oversized PrecompiledCharsmap (>6 MiB base64) rejected cleanly.
    let huge_b64 = "A".repeat(7 * 1024 * 1024);
    let precomp_bomb = format!(
        r#"{{"version":"1.0","normalizer":{{"type":"Precompiled","precompiled_charsmap":"{huge_b64}"}},"pre_tokenizer":{{"type":"Metaspace","replacement":"▁"}},"model":{{"type":"Unigram","unk_id":0,"vocab":[["<unk>",0.0],["a",-1.0]]}}}}"#
    );
    assert!(
        Counter::from_tokenizer_bytes(
            "precomp-bomb",
            CustomFormat::HuggingFaceJson,
            precomp_bomb.as_bytes()
        )
        .is_err()
    );

    // 3. Catastrophic ReDoS pattern via CustomFormat::Tiktoken finishes fast due to bounded
    //    backtrack limit and MAX_REGEX_BACKTRACK_ERRORS cap.
    let redos_tok = Counter::from_tokenizer_bytes(
        "redos-tiktoken",
        CustomFormat::Tiktoken {
            pattern: "(a+)+$".into(),
        },
        b"YQ== 0\n",
    )
    .unwrap();
    let redos_input = format!("{}!", "a".repeat(30)).repeat(200);
    let t0 = Instant::now();
    let _ = redos_tok.text_tokens(&redos_input);
    assert!(
        t0.elapsed().as_secs() < 5,
        "ReDoS input stalled for {:?}",
        t0.elapsed()
    );

    // 4. AddedMatcher lstrip/rstrip whitespace O(N^2) stress completes in milliseconds.
    let added_json = r#"{"version":"1.0","added_tokens":[{"id":1,"content":"<tok>","lstrip":true,"rstrip":true,"single_word":false,"normalized":false,"special":true}],"pre_tokenizer":{"type":"Metaspace","replacement":"▁","prepend_scheme":"always"},"model":{"type":"BPE","vocab":{"▁":0,"<tok>":1,"x":2},"merges":[]}}"#;
    let added_c = Counter::from_tokenizer_bytes(
        "added-lstrip-stress",
        CustomFormat::HuggingFaceJson,
        added_json.as_bytes(),
    )
    .unwrap();
    let ws_stress = format!("{}<tok>{}x", " ".repeat(20_000), " ".repeat(20_000));
    let t1 = Instant::now();
    assert!(added_c.text_tokens(&ws_stress).unwrap() >= 2);
    assert!(
        t1.elapsed().as_secs() < 2,
        "AddedMatcher lstrip/rstrip took {:?}",
        t1.elapsed()
    );

    // 5. Hostile WordPiece and HfUnigram parameters are rejected cleanly.
    let wp_huge_chars = r###"{"version":"1.0","model":{"type":"WordPiece","unk_token":"[UNK]","continuing_subword_prefix":"##","max_input_chars_per_word":1000000,"vocab":{"[UNK]":0,"a":1}}}"###;
    assert!(
        Counter::from_tokenizer_bytes(
            "wp-huge-chars",
            CustomFormat::HuggingFaceJson,
            wp_huge_chars.as_bytes()
        )
        .is_err()
    );
    let huge_piece = "a".repeat(2048);
    let wp_huge_piece = format!(
        r###"{{"version":"1.0","model":{{"type":"WordPiece","unk_token":"[UNK]","continuing_subword_prefix":"##","max_input_chars_per_word":100,"vocab":{{"[UNK]":0,"{huge_piece}":1}}}}}}"###
    );
    assert!(
        Counter::from_tokenizer_bytes(
            "wp-huge-piece",
            CustomFormat::HuggingFaceJson,
            wp_huge_piece.as_bytes()
        )
        .is_err()
    );
    let uni_empty = r#"{"version":"1.0","model":{"type":"Unigram","unk_id":0,"vocab":[]}}"#;
    assert!(
        Counter::from_tokenizer_bytes(
            "uni-empty",
            CustomFormat::HuggingFaceJson,
            uni_empty.as_bytes()
        )
        .is_err()
    );
    let uni_oob =
        r#"{"version":"1.0","model":{"type":"Unigram","unk_id":5,"vocab":[["<unk>",0.0]]}}"#;
    assert!(
        Counter::from_tokenizer_bytes("uni-oob", CustomFormat::HuggingFaceJson, uni_oob.as_bytes())
            .is_err()
    );
    let uni_huge_score = r#"{"version":"1.0","model":{"type":"Unigram","unk_id":0,"vocab":[["<unk>",0.0],["a",1e200]]}}"#;
    assert!(
        Counter::from_tokenizer_bytes(
            "uni-huge-score",
            CustomFormat::HuggingFaceJson,
            uni_huge_score.as_bytes()
        )
        .is_err()
    );

    // 6. PDF shared /Contents FlateDecode decompression bomb (>64 MiB cumulative) is rejected
    //    cleanly without OOM.
    let stream_z = zlib_repeated_byte(b' ', 1024 * 1024); // 1 MiB decompressed, ~5 KB compressed
    let refs = std::iter::repeat_n("4 0 R", 70)
        .collect::<Vec<_>>()
        .join(" ");
    let mut pdf = Vec::new();
    pdf.extend_from_slice(b"%PDF-1.4\n");
    let o1 = pdf.len();
    pdf.extend_from_slice(b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n");
    let o2 = pdf.len();
    pdf.extend_from_slice(b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n");
    let o3 = pdf.len();
    pdf.extend_from_slice(
        format!("3 0 obj << /Type /Page /Parent 2 0 R /Contents [{refs}] >> endobj\n").as_bytes(),
    );
    let o4 = pdf.len();
    pdf.extend_from_slice(
        format!(
            "4 0 obj << /Filter /FlateDecode /Length {} >>\nstream\n",
            stream_z.len()
        )
        .as_bytes(),
    );
    pdf.extend_from_slice(&stream_z);
    pdf.extend_from_slice(b"\nendstream\nendobj\n");
    let xref = pdf.len();
    pdf.extend_from_slice(
        format!(
            "xref\n0 5\n0000000000 65535 f \n{o1:010} 00000 n \n{o2:010} 00000 n \n{o3:010} 00000 n \n{o4:010} 00000 n \ntrailer << /Size 5 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n"
        )
        .as_bytes(),
    );
    let gpt = Counter::new("gpt-4o", Options::default()).unwrap();
    let pdf_err = gpt.pdf_bytes(&pdf).unwrap_err();
    assert!(
        pdf_err.to_string().contains("decompressed") || pdf_err.to_string().contains("64 MiB"),
        "expected PDF decompression budget error, got: {pdf_err}"
    );
}

/// Produce a valid zlib stream containing `prefix + [pad; pad_len] + suffix` in O(prefix + suffix + pad_len/258).
fn zlib_with_padded_middle(prefix: &[u8], pad: u8, pad_len: usize, suffix: &[u8]) -> Vec<u8> {
    struct BitWriter {
        out: Vec<u8>,
        cur: u32,
        bits: u32,
    }
    impl BitWriter {
        fn push_lsb(&mut self, val: u32, n: u32) {
            self.cur |= val << self.bits;
            self.bits += n;
            while self.bits >= 8 {
                self.out.push((self.cur & 0xff) as u8);
                self.cur >>= 8;
                self.bits -= 8;
            }
        }
        fn push_msb(&mut self, val: u32, n: u32) {
            for i in (0..n).rev() {
                self.push_lsb((val >> i) & 1, 1);
            }
        }
        fn emit_lit(&mut self, b: u8) {
            if b <= 143 {
                self.push_msb(0x30 + u32::from(b), 8);
            } else {
                self.push_msb(0x190 + u32::from(b - 144), 9);
            }
        }
        fn finish(mut self) -> Vec<u8> {
            if self.bits > 0 {
                self.out.push((self.cur & 0xff) as u8);
            }
            self.out
        }
    }
    let mut bw = BitWriter {
        out: vec![0x78, 0x9c],
        cur: 0,
        bits: 0,
    };
    bw.push_lsb(1, 1); // BFINAL = 1
    bw.push_lsb(1, 2); // BTYPE = 01 (fixed Huffman)
    for &b in prefix {
        bw.emit_lit(b);
    }
    if pad_len > 0 {
        bw.emit_lit(pad);
        let mut rem = pad_len - 1;
        while rem >= 258 {
            bw.push_msb(0b1100_0101, 8); // len 258
            bw.push_msb(0, 5); // dist 1
            rem -= 258;
        }
        for _ in 0..rem {
            bw.emit_lit(pad);
        }
    }
    for &b in suffix {
        bw.emit_lit(b);
    }
    bw.push_msb(0, 7); // end of block
    let mut out = bw.finish();

    const MOD: u128 = 65521;
    let mut s1 = 1u128;
    let mut s2 = 0u128;
    for &b in prefix {
        s1 = (s1 + u128::from(b)) % MOD;
        s2 = (s2 + s1) % MOD;
    }
    if pad_len > 0 {
        let n = pad_len as u128;
        let pb = u128::from(pad);
        let tri = (n * (n + 1) / 2) % MOD;
        s2 = (s2 + (n % MOD) * s1 + tri * pb) % MOD;
        s1 = (s1 + (n % MOD) * pb) % MOD;
    }
    for &b in suffix {
        s1 = (s1 + u128::from(b)) % MOD;
        s2 = (s2 + s1) % MOD;
    }
    let adler = ((s2 as u32) << 16) | (s1 as u32);
    out.extend_from_slice(&adler.to_be_bytes());
    out
}

#[test]
fn pdf_tounicode_budget_two_hop_and_valid_large_cmap() {
    use lopdf::{Document, Object, Stream, dictionary};

    let gpt = Counter::new("gpt-4o", Options::default()).unwrap();

    // 1. 2-hop indirect `/ToUnicode` bomb (>64 MiB decompressed) must be charged & rejected.
    {
        let mut doc = Document::with_version("1.5");
        let pages = doc.new_object_id();
        let bomb_z = zlib_repeated_byte(b' ', 65 * 1024 * 1024);
        let cmap_stream = doc.add_object(Stream::new(
            dictionary! { "Filter" => "FlateDecode" },
            bomb_z,
        ));
        let hop = doc.add_object(Object::Reference(cmap_stream));
        let font = doc.add_object(dictionary! {
            "Type" => "Font",
            "Subtype" => "Type1",
            "BaseFont" => "Helvetica",
            "ToUnicode" => hop,
        });
        let content = doc.add_object(Stream::new(
            dictionary! {},
            b"BT /F1 12 Tf (A) Tj ET".to_vec(),
        ));
        let page = doc.add_object(dictionary! {
            "Type" => "Page",
            "Parent" => pages,
            "MediaBox" => vec![0.into(), 0.into(), 612.into(), 792.into()],
            "Resources" => dictionary! { "Font" => dictionary! { "F1" => font } },
            "Contents" => content,
        });
        doc.objects.insert(
            pages,
            dictionary! { "Type" => "Pages", "Kids" => vec![page.into()], "Count" => 1 }.into(),
        );
        let root = doc.add_object(dictionary! { "Type" => "Catalog", "Pages" => pages });
        doc.trailer.set("Root", root);
        let mut bytes = Vec::new();
        doc.save_to(&mut bytes).unwrap();
        let err = gpt.pdf_bytes(&bytes).unwrap_err();
        assert!(
            err.to_string().contains("decompressed") || err.to_string().contains("64 MiB"),
            "expected decompressed budget error for 2-hop ToUnicode bomb, got: {err}"
        );
    }

    // 2. Valid 35 MiB `/ToUnicode` CMap (>32 MiB = half of 64 MiB budget) must NOT be falsely
    //    rejected by double-decompression post-subtraction.
    {
        let mut doc = Document::with_version("1.5");
        let pages = doc.new_object_id();
        let prefix = b"/CIDInit /ProcSet findresource begin\n12 dict begin\nbegincmap\n1 begincodespacerange\n<00> <FF>\nendcodespacerange\n1 beginbfchar\n<41> <00480065006C006C006F>\nendbfchar\n";
        let suffix = b"endcmap\nCMapName currentdict /CMap defineresource pop\nend\nend\n";
        let big_cmap = zlib_with_padded_middle(prefix, b' ', 35 * 1024 * 1024, suffix);
        let cmap_stream = doc.add_object(Stream::new(
            dictionary! { "Filter" => "FlateDecode" },
            big_cmap,
        ));
        let font = doc.add_object(dictionary! {
            "Type" => "Font",
            "Subtype" => "Type1",
            "BaseFont" => "Helvetica",
            "ToUnicode" => cmap_stream,
        });
        let content = doc.add_object(Stream::new(
            dictionary! {},
            b"BT /F1 12 Tf (A) Tj ET".to_vec(),
        ));
        let page = doc.add_object(dictionary! {
            "Type" => "Page",
            "Parent" => pages,
            "MediaBox" => vec![0.into(), 0.into(), 612.into(), 792.into()],
            "Resources" => dictionary! { "Font" => dictionary! { "F1" => font } },
            "Contents" => content,
        });
        doc.objects.insert(
            pages,
            dictionary! { "Type" => "Pages", "Kids" => vec![page.into()], "Count" => 1 }.into(),
        );
        let root = doc.add_object(dictionary! { "Type" => "Catalog", "Pages" => pages });
        doc.trailer.set("Root", root);
        let mut bytes = Vec::new();
        doc.save_to(&mut bytes).unwrap();
        let count = gpt.pdf_bytes(&bytes).unwrap();
        assert_eq!(
            count.extracted_text.unwrap().tokens,
            gpt.text_tokens("Hello\n").unwrap()
        );
    }
}

#[test]
fn pdf_tounicode_bfrange_amplification_and_per_operator_oom_bounds() {
    use lopdf::{Document, Stream, dictionary};
    use std::time::Instant;

    let gpt = Counter::new("gpt-4o", Options::default()).unwrap();

    // 1. 20 fonts each with a 65536-entry `bfrange` mapping to 256 UTF-16 code units would
    //    allocate >700 MiB in a reverse-map-building parser; decode-only interval map stays tiny.
    {
        let mut doc = Document::with_version("1.5");
        let pages = doc.new_object_id();
        let wide_target = "4E00".repeat(256);
        let cmap_body = format!(
            "/CIDInit /ProcSet findresource begin\n12 dict begin\nbegincmap\n1 begincodespacerange\n<0000> <FFFF>\nendcodespacerange\n1 beginbfrange\n<0000> <FFFF> <{wide_target}>\nendbfrange\nendcmap\nCMapName currentdict /CMap defineresource pop\nend\nend\n"
        );
        let mut fonts = dictionary! {};
        let mut ops = String::from("BT ");
        for i in 0..20 {
            let cmap = doc.add_object(Stream::new(dictionary! {}, cmap_body.as_bytes().to_vec()));
            let font = doc.add_object(dictionary! {
                "Type" => "Font",
                "Subtype" => "Type0",
                "Encoding" => "Identity-H",
                "ToUnicode" => cmap,
            });
            let name = format!("F{i}");
            fonts.set(name.as_str(), font);
            ops.push_str(&format!("/{name} 12 Tf <0000> Tj "));
        }
        ops.push_str("ET");
        let content = doc.add_object(Stream::new(dictionary! {}, ops.into_bytes()));
        let page = doc.add_object(dictionary! {
            "Type" => "Page",
            "Parent" => pages,
            "MediaBox" => vec![0.into(), 0.into(), 612.into(), 792.into()],
            "Resources" => dictionary! { "Font" => fonts },
            "Contents" => content,
        });
        doc.objects.insert(
            pages,
            dictionary! { "Type" => "Pages", "Kids" => vec![page.into()], "Count" => 1 }.into(),
        );
        let root = doc.add_object(dictionary! { "Type" => "Catalog", "Pages" => pages });
        doc.trailer.set("Root", root);
        let mut bytes = Vec::new();
        doc.save_to(&mut bytes).unwrap();
        let t0 = Instant::now();
        let count = gpt.pdf_bytes(&bytes).unwrap();
        assert!(
            t0.elapsed().as_secs() < 5,
            "bfrange parse stalled: {:?}",
            t0.elapsed()
        );
        assert!(count.extracted_text.unwrap().tokens > 0);
    }

    // 2. Single-operator Tj expansion bomb: 1 byte -> 256 * 3-byte UTF-8 chars (768 B/byte),
    //    repeated 90,000 times (~69 MiB > 64 MiB MAX_PDF_EXTRACTED_BYTES) rejected cleanly.
    {
        let mut doc = Document::with_version("1.5");
        let pages = doc.new_object_id();
        let wide_target = "4E00".repeat(256);
        let cmap_body = format!(
            "/CIDInit /ProcSet findresource begin\n12 dict begin\nbegincmap\n1 begincodespacerange\n<00> <FF>\nendcodespacerange\n1 beginbfchar\n<41> <{wide_target}>\nendbfchar\nendcmap\nCMapName currentdict /CMap defineresource pop\nend\nend\n"
        );
        let cmap = doc.add_object(Stream::new(dictionary! {}, cmap_body.into_bytes()));
        let font = doc.add_object(dictionary! {
            "Type" => "Font",
            "Subtype" => "Type1",
            "BaseFont" => "Helvetica",
            "ToUnicode" => cmap,
        });
        let content_z = zlib_with_padded_middle(b"BT /F1 12 Tf (", b'A', 90_000, b") Tj ET");
        let content = doc.add_object(Stream::new(
            dictionary! { "Filter" => "FlateDecode" },
            content_z,
        ));
        let page = doc.add_object(dictionary! {
            "Type" => "Page",
            "Parent" => pages,
            "MediaBox" => vec![0.into(), 0.into(), 612.into(), 792.into()],
            "Resources" => dictionary! { "Font" => dictionary! { "F1" => font } },
            "Contents" => content,
        });
        doc.objects.insert(
            pages,
            dictionary! { "Type" => "Pages", "Kids" => vec![page.into()], "Count" => 1 }.into(),
        );
        let root = doc.add_object(dictionary! { "Type" => "Catalog", "Pages" => pages });
        doc.trailer.set("Root", root);
        let mut bytes = Vec::new();
        doc.save_to(&mut bytes).unwrap();
        let t0 = Instant::now();
        let err = gpt.pdf_bytes(&bytes).unwrap_err();
        assert!(
            t0.elapsed().as_secs() < 5,
            "single-op Tj bomb stalled: {:?}",
            t0.elapsed()
        );
        assert!(
            err.to_string().contains("extracted PDF text exceeds"),
            "expected extracted text size error, got: {err}"
        );
    }
}

#[test]
fn pdf_shared_contents_array_and_inherited_resources_dos_bounds() {
    use lopdf::{Document, Object, Stream, dictionary};
    use std::time::Instant;

    let gpt = Counter::new("gpt-4o", Options::default()).unwrap();

    // 1. 500 pages sharing one indirect `/Contents` array of 1,000 refs to a 0-byte stream
    //    (= 500,000 total content refs > MAX_PDF_CONTENT_REFS) rejected fast.
    {
        let mut doc = Document::with_version("1.5");
        let pages = doc.new_object_id();
        let empty = doc.add_object(Stream::new(dictionary! {}, Vec::new()));
        let shared_arr = doc.add_object(Object::Array(vec![Object::Reference(empty); 1_000]));
        let mut kids = Vec::with_capacity(500);
        for _ in 0..500 {
            let page = doc.add_object(dictionary! {
                "Type" => "Page",
                "Parent" => pages,
                "MediaBox" => vec![0.into(), 0.into(), 612.into(), 792.into()],
                "Contents" => shared_arr,
            });
            kids.push(Object::Reference(page));
        }
        doc.objects.insert(
            pages,
            dictionary! { "Type" => "Pages", "Kids" => kids, "Count" => 500 }.into(),
        );
        let root = doc.add_object(dictionary! { "Type" => "Catalog", "Pages" => pages });
        doc.trailer.set("Root", root);
        let mut bytes = Vec::new();
        doc.save_to(&mut bytes).unwrap();
        let t0 = Instant::now();
        let err = gpt.pdf_bytes(&bytes).unwrap_err();
        assert!(
            t0.elapsed().as_secs() < 3,
            "shared /Contents DoS stalled: {:?}",
            t0.elapsed()
        );
        assert!(
            err.to_string().contains("content stream references"),
            "expected content reference cap error, got: {err}"
        );
    }

    // 2. 1,000 pages inheriting one root `/Resources` dict with 1,000 `/Font` entries, each
    //    page only referencing `/F0`, completes in linear time.
    {
        let mut doc = Document::with_version("1.5");
        let pages = doc.new_object_id();
        let mut fonts = dictionary! {};
        for i in 0..1_000 {
            let f = doc.add_object(dictionary! {
                "Type" => "Font",
                "Subtype" => "Type1",
                "BaseFont" => "Helvetica",
            });
            fonts.set(format!("F{i}"), f);
        }
        let shared_res = doc.add_object(dictionary! { "Font" => fonts });
        let content = doc.add_object(Stream::new(
            dictionary! {},
            b"BT /F0 12 Tf (hi) Tj ET".to_vec(),
        ));
        let mut kids = Vec::with_capacity(1_000);
        for _ in 0..1_000 {
            let page = doc.add_object(dictionary! {
                "Type" => "Page",
                "Parent" => pages,
                "MediaBox" => vec![0.into(), 0.into(), 612.into(), 792.into()],
                "Contents" => content,
            });
            kids.push(Object::Reference(page));
        }
        doc.objects.insert(
            pages,
            dictionary! {
                "Type" => "Pages",
                "Resources" => shared_res,
                "Kids" => kids,
                "Count" => 1_000,
            }
            .into(),
        );
        let root = doc.add_object(dictionary! { "Type" => "Catalog", "Pages" => pages });
        doc.trailer.set("Root", root);
        let mut bytes = Vec::new();
        doc.save_to(&mut bytes).unwrap();
        let t0 = Instant::now();
        let count = gpt.pdf_bytes(&bytes).unwrap();
        assert!(
            t0.elapsed().as_secs() < 5,
            "inherited /Resources stalled: {:?}",
            t0.elapsed()
        );
        assert_eq!(count.pages, 1_000);
        assert!(!count.scanned_warning);
    }
}

#[test]
fn pdf_tounicode_decoding_parity_composite_simple_and_fallback() {
    use lopdf::{Document, Object, Stream, dictionary};

    let gpt = Counter::new("gpt-4o", Options::default()).unwrap();
    let mut doc = Document::with_version("1.5");
    let pages = doc.new_object_id();

    // Composite Type0 /Identity-H font with bfchar (including UTF-16 surrogate pair 😀),
    // single-target bfrange (<0010>..<0012> -> A..C), and array bfrange (<0020>..<0021> -> [X, YZ]).
    let cmap0 = doc.add_object(Stream::new(
        dictionary! {},
        b"/CIDInit /ProcSet findresource begin
12 dict begin
begincmap
1 begincodespacerange
<0000> <FFFF>
endcodespacerange
1 beginbfchar
<0001> <D83DDE00>
endbfchar
2 beginbfrange
<0010> <0012> <0041>
<0020> <0021> [<0058> <0059005A>]
endbfrange
endcmap
CMapName currentdict /CMap defineresource pop
end
end
"
        .to_vec(),
    ));
    let font0 = doc.add_object(dictionary! {
        "Type" => "Font",
        "Subtype" => "Type0",
        "Encoding" => "Identity-H",
        "ToUnicode" => cmap0,
    });

    // Simple Type1 font with partial /ToUnicode (maps 0x41 -> 'Q') and /Encoding /Differences
    // mapping 0x42 -> /fi ligature ("fi") as fallback.
    let cmap1 = doc.add_object(Stream::new(
        dictionary! {},
        b"/CIDInit /ProcSet findresource begin
12 dict begin
begincmap
1 begincodespacerange
<00> <FF>
endcodespacerange
1 beginbfchar
<41> <0051>
endbfchar
endcmap
CMapName currentdict /CMap defineresource pop
end
end
"
        .to_vec(),
    ));
    let font1 = doc.add_object(dictionary! {
        "Type" => "Font",
        "Subtype" => "Type1",
        "BaseFont" => "Helvetica",
        "Encoding" => dictionary! {
            "Type" => "Encoding",
            "BaseEncoding" => "WinAnsiEncoding",
            "Differences" => vec![Object::Integer(0x42), Object::Name(b"fi".to_vec())],
        },
        "ToUnicode" => cmap1,
    });

    // Malformed /ToUnicode falls back cleanly to /Encoding (WinAnsiEncoding).
    let bad_cmap = doc.add_object(Stream::new(dictionary! {}, b"not a valid cmap".to_vec()));
    let font2 = doc.add_object(dictionary! {
        "Type" => "Font",
        "Subtype" => "Type1",
        "BaseFont" => "Helvetica",
        "Encoding" => "WinAnsiEncoding",
        "ToUnicode" => bad_cmap,
    });

    let content = doc.add_object(Stream::new(
        dictionary! {},
        b"BT /F0 12 Tf <00010010001200200021> Tj /F1 12 Tf (ABC) Tj /F2 12 Tf (ok) Tj ET".to_vec(),
    ));
    let page = doc.add_object(dictionary! {
        "Type" => "Page",
        "Parent" => pages,
        "MediaBox" => vec![0.into(), 0.into(), 612.into(), 792.into()],
        "Resources" => dictionary! {
            "Font" => dictionary! { "F0" => font0, "F1" => font1, "F2" => font2 }
        },
        "Contents" => content,
    });
    doc.objects.insert(
        pages,
        dictionary! { "Type" => "Pages", "Kids" => vec![page.into()], "Count" => 1 }.into(),
    );
    let root = doc.add_object(dictionary! { "Type" => "Catalog", "Pages" => pages });
    doc.trailer.set("Root", root);
    let mut bytes = Vec::new();
    doc.save_to(&mut bytes).unwrap();
    let count = gpt.pdf_bytes(&bytes).unwrap();
    // Decoded string: "😀ACXYZ" + "Q\u{FB01}C" + "ok" + "\n" from ET
    assert_eq!(
        count.extracted_text.unwrap().tokens,
        gpt.text_tokens("😀ACXYZQ\u{FB01}Cok\n").unwrap()
    );

    // Corrupt FlateDecode `/ToUnicode` falls back to `/Encoding` instead of hard-failing,
    // and a 2-hop indirect single-element `/Contents` array resolves cleanly.
    {
        let mut doc2 = Document::with_version("1.5");
        let pages2 = doc2.new_object_id();
        let corrupt_cmap = doc2.add_object(Stream::new(
            dictionary! { "Filter" => "FlateDecode" },
            vec![0xde, 0xad, 0xbe, 0xef],
        ));
        let font = doc2.add_object(dictionary! {
            "Type" => "Font",
            "Subtype" => "Type1",
            "BaseFont" => "Helvetica",
            "Encoding" => "WinAnsiEncoding",
            "ToUnicode" => corrupt_cmap,
        });
        let stream = doc2.add_object(Stream::new(
            dictionary! {},
            b"BT /F1 12 Tf (fallback ok) Tj ET".to_vec(),
        ));
        let hop = doc2.add_object(Object::Reference(stream));
        let page = doc2.add_object(dictionary! {
            "Type" => "Page",
            "Parent" => pages2,
            "MediaBox" => vec![0.into(), 0.into(), 612.into(), 792.into()],
            "Resources" => dictionary! { "Font" => dictionary! { "F1" => font } },
            "Contents" => vec![Object::Reference(hop)],
        });
        doc2.objects.insert(
            pages2,
            dictionary! { "Type" => "Pages", "Kids" => vec![page.into()], "Count" => 1 }.into(),
        );
        let root = doc2.add_object(dictionary! { "Type" => "Catalog", "Pages" => pages2 });
        doc2.trailer.set("Root", root);
        let mut bytes2 = Vec::new();
        doc2.save_to(&mut bytes2).unwrap();
        let count2 = gpt.pdf_bytes(&bytes2).unwrap();
        assert_eq!(
            count2.extracted_text.unwrap().tokens,
            gpt.text_tokens("fallback ok\n").unwrap()
        );
    }

    // Adversarial 1,024-entry codespace range CMap on a 1 MiB text stream decodes quickly.
    {
        use std::time::Instant;
        let mut doc3 = Document::with_version("1.5");
        let pages3 = doc3.new_object_id();
        let mut cmap_s = String::from(
            "/CIDInit /ProcSet findresource begin\n12 dict begin\nbegincmap\n1024 begincodespacerange\n",
        );
        for i in 0..1024u16 {
            cmap_s.push_str(&format!("<{i:04X}> <{i:04X}>\n"));
        }
        cmap_s.push_str(
            "endcodespacerange\n1 beginbfchar\n<0001> <0041>\nendbfchar\nendcmap\nCMapName currentdict /CMap defineresource pop\nend\nend\n",
        );
        let cmap3 = doc3.add_object(Stream::new(dictionary! {}, cmap_s.into_bytes()));
        let font3 = doc3.add_object(dictionary! {
            "Type" => "Font",
            "Subtype" => "Type0",
            "ToUnicode" => cmap3,
        });
        let content_z = zlib_with_padded_middle(b"BT /F1 12 Tf (", b'A', 1_000_000, b") Tj ET");
        let content3 = doc3.add_object(Stream::new(
            dictionary! { "Filter" => "FlateDecode" },
            content_z,
        ));
        let page3 = doc3.add_object(dictionary! {
            "Type" => "Page",
            "Parent" => pages3,
            "MediaBox" => vec![0.into(), 0.into(), 612.into(), 792.into()],
            "Resources" => dictionary! { "Font" => dictionary! { "F1" => font3 } },
            "Contents" => content3,
        });
        doc3.objects.insert(
            pages3,
            dictionary! { "Type" => "Pages", "Kids" => vec![page3.into()], "Count" => 1 }.into(),
        );
        let root3 = doc3.add_object(dictionary! { "Type" => "Catalog", "Pages" => pages3 });
        doc3.trailer.set("Root", root3);
        let mut bytes3 = Vec::new();
        doc3.save_to(&mut bytes3).unwrap();
        let t0 = Instant::now();
        let _ = gpt.pdf_bytes(&bytes3).unwrap();
        assert!(
            t0.elapsed().as_secs() < 5,
            "adversarial codespace range CMap stalled: {:?}",
            t0.elapsed()
        );
    }
}
