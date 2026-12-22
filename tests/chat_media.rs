//! Integration tests for zero-alloc chat message estimation and metadata-only media helpers.

use tocolo_light::media::{Counts, Detail, Error, Part, Profile as MediaProfile};
#[cfg(feature = "v3")]
use tocolo_light::{CHAT_METHOD, ChatOverhead, Estimator, Message, Mode, Profile};

#[test]
fn media_metadata_rules_and_strict_resolution() {
    let gpt6 = MediaProfile::new("gpt-6-astra").unwrap();
    assert_eq!(gpt6.name(), "gpt-6");
    let img = gpt6
        .count(Part::Image {
            width: 2048,
            height: 2048,
            detail: Detail::High,
        })
        .unwrap();
    assert_eq!(img.image, 3000);
    assert_eq!(img.total().unwrap(), 3000);

    let gemini = MediaProfile::new("google/gemini-3-flash-preview").unwrap();
    let vid = gemini
        .count(Part::Video {
            width: 320,
            height: 176,
            detail: Detail::Auto,
            millis: 10_000,
            soundtrack: true,
        })
        .unwrap();
    assert_eq!(
        (vid.video, vid.audio, vid.total().unwrap()),
        (660, 250, 910)
    );

    let gemma = MediaProfile::new("gemma-4-e2b-it").unwrap();
    let aud = gemma
        .count(Part::Audio {
            frames: 480_001,
            rate: 16_000,
        })
        .unwrap();
    assert_eq!(aud.audio, 750);
    assert!(aud.clipped_audio);

    let sum = img.plus(vid).unwrap().plus(aud).unwrap();
    assert_eq!(sum.total().unwrap(), 3000 + 910 + 750);
    assert!(sum.clipped_audio);

    // Verify newly expanded OpenAI tiled / patch & expanded frontier model coverage.
    let gpt4o = MediaProfile::new("gpt-4o").unwrap();
    assert_eq!(gpt4o.name(), "gpt-4o");
    assert_eq!(
        gpt4o
            .count(Part::Image {
                width: 1024,
                height: 1024,
                detail: Detail::High,
            })
            .unwrap()
            .image,
        765
    );
    assert_eq!(MediaProfile::new("gpt-5").unwrap().name(), "gpt-5");
    assert_eq!(MediaProfile::new("o3").unwrap().name(), "o3");
    assert_eq!(MediaProfile::new("gpt-5.2").unwrap().name(), "gpt-5.2");
    assert_eq!(MediaProfile::new("gpt-5.6-luna").unwrap().name(), "gpt-5.6");
    assert_eq!(
        MediaProfile::new("claude-sonnet-4-5-20250929")
            .unwrap()
            .name(),
        "claude"
    );
    assert_eq!(
        MediaProfile::new("google/gemini-4-neon").unwrap().name(),
        "gemini"
    );

    // Text tokenizer family names must NEVER silently resolve to a media profile.
    for bad in [
        "o200k",
        "universal",
        "claude-modern",
        "gemma4",
        "unknown",
        "anthropic/gpt-4o",
        "qwen3.5-27b",
    ] {
        assert_eq!(MediaProfile::new(bad), Err(Error::Unsupported), "{bad}");
    }
    assert_eq!(
        Counts::default().plus(Counts {
            image: 1,
            ..Counts::default()
        }),
        Ok(Counts {
            image: 1,
            ..Counts::default()
        })
    );
}

#[cfg(feature = "v3")]
#[test]
fn chat_messages_framing_and_zero_empty() {
    let gpt = Estimator::new("gpt-4o").unwrap();
    assert_eq!(
        gpt.chat_overhead(),
        ChatOverhead {
            per_message: 3,
            per_name: 1,
            reply_primer: 3,
        }
    );
    let empty: [Message<'_>; 0] = [];
    let e0 = gpt.chat_estimate(empty);
    assert_eq!(
        (
            e0.tokens,
            e0.framing_tokens,
            e0.message_count,
            e0.total_bytes
        ),
        (0, 0, 0, 0)
    );
    assert_eq!(e0.method, CHAT_METHOD);
    assert_eq!(e0.quality, "estimate");

    let msgs = [
        Message::new("system", "You are concise."),
        Message::with_name("user", "Hello world!", "alice"),
    ];
    let est = gpt.chat_estimate(msgs);
    let expected_framing = 3 + 3 + 1 + 3; // 2 msgs * 3 + 1 name * 1 + 3 primer = 10
    let expected_text = gpt.tokens("system")
        + gpt.tokens("You are concise.")
        + gpt.tokens("user")
        + gpt.tokens("Hello world!")
        + gpt.tokens("alice");
    assert_eq!(est.framing_tokens, expected_framing);
    assert_eq!(est.tokens, expected_text + expected_framing);
    assert_eq!(est.tokens, gpt.chat_tokens(msgs));
    assert_eq!(est.message_count, 2);
    assert_eq!(est.family, Profile::resolve("gpt-4o").unwrap());
    assert_eq!(est.mode, Mode::Selective);

    // Verify family-specific framing differences (Claude/Llama=4, Mistral=2, Gemma=3+2).
    assert_eq!(
        Estimator::new("claude")
            .unwrap()
            .chat_overhead()
            .per_message,
        4
    );
    assert_eq!(
        Estimator::new("llama4")
            .unwrap()
            .chat_overhead()
            .per_message,
        4
    );
    assert_eq!(
        Estimator::new("mistral")
            .unwrap()
            .chat_overhead()
            .per_message,
        2
    );
    assert_eq!(
        Estimator::new("gemini")
            .unwrap()
            .chat_overhead()
            .reply_primer,
        2
    );
    assert_eq!(Estimator::universal().chat_overhead().per_message, 3);
}
