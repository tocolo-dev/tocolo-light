use lexcount::{Backend, Quality, artifact, model, model_info};
use serde_json::Value;

// Windows are checkpoint-specific, even when two repositories publish identical bytes.
const GENERATION: &[(&str, u64)] = &[
    ("LGAI-EXAONE/EXAONE-4.5-33B", 262_144),
    ("LGAI-EXAONE/EXAONE-4.0-32B", 131_072),
    ("skt/A.X-4.0", 131_072),
    ("naver-hyperclovax/HyperCLOVAX-SEED-Think-32B", 131_072),
    ("naver-hyperclovax/HyperCLOVAX-SEED-Omni-8B", 8_192),
    ("trillionlabs/TxGravity-30B-A5B-Open", 8_192),
    ("K-intelligence/Midm-2.0-Base-Instruct", 32_768),
    ("skt/A.X-K1", 131_072),
    ("skt/A.X-K2", 262_144),
    ("LGAI-EXAONE/K-EXAONE-236B-A23B", 262_144),
    ("LGAI-EXAONE/K-EXAONE-2.0-750B-A37B", 262_144),
    ("upstage/Solar-Open-100B", 131_072),
    ("upstage/Solar-Open2-250B", 1_048_576),
    ("kakaocorp/kanana-2-30b-a3b-instruct-2601", 32_768),
    ("kakaocorp/kanana-2-3b-instruct", 32_768),
];
const EMBEDDINGS: &[(&str, Option<u64>)] = &[
    ("nlpai-lab/KURE-v1", Some(8_190)),
    ("nlpai-lab/KURE-v2", None),
    ("nlpai-lab/KURE-v3", Some(8_192)),
    ("dragonkue/BGE-m3-ko", Some(8_190)),
];

fn study() -> Value {
    serde_json::from_str(include_str!("../docs/evidence/korean-tokenizers.json")).unwrap()
}

fn checkpoint<'a>(study: &'a Value, id: &str) -> &'a Value {
    study["checkpoints"]
        .as_array()
        .unwrap()
        .iter()
        .find(|p| p["model"] == id)
        .unwrap()
}

fn ids() -> impl Iterator<Item = &'static str> {
    GENERATION
        .iter()
        .map(|x| x.0)
        .chain(EMBEDDINGS.iter().map(|x| x.0))
}

#[test]
fn catalog_pins_match_the_independent_korean_study() {
    let study = study();
    for id in ids() {
        let row = model(id).unwrap();
        assert_eq!(row.id, id);
        assert_eq!(row.provider, id.split_once('/').unwrap().0);
        assert_eq!(model(&id.to_ascii_lowercase()), Some(row));
        assert_eq!(model(&format!("openrouter/{id}")), Some(row));
        let (_, fallback) = model_info(&format!("{id}-2099-01-01")).unwrap();
        assert_eq!(fallback.raw_text.quality_with_cache, Quality::Estimate);
        assert_eq!(row.backend, Backend::Artifact);
        assert_eq!(row.artifact.as_deref(), Some(id));
        let pin = artifact(id).unwrap();
        let evidence = checkpoint(&study, id);
        assert_eq!(evidence["revision"], pin.revision, "{id}");
        assert_eq!(evidence["sha256"], pin.sha256, "{id}");
        assert_eq!(evidence["size"], pin.bytes, "{id}");
    }
}

#[test]
fn generation_windows_include_reserved_output() {
    assert_eq!(
        artifact("skt/A.X-K1").unwrap().sha256,
        artifact("skt/A.X-K2").unwrap().sha256
    );
    for &(id, window) in GENERATION {
        let row = model(id).unwrap();
        assert_eq!(row.task, "generation");
        let limits = row.limits.unwrap();
        assert_eq!(
            limits.check(window - 1, 1).unwrap().fits,
            Some(true),
            "{id}"
        );
        let over = limits.check(window, 1).unwrap();
        assert_eq!(over.context_overflow, Some(1), "{id}");
        assert_eq!(over.fits, Some(false), "{id}");
    }
}

#[test]
fn embedding_budgets_reserve_only_verified_special_positions() {
    for &(id, input) in EMBEDDINGS {
        let row = model(id).unwrap();
        assert_eq!(row.task, "embedding");
        let Some(max) = input else {
            // KURE-v2 has different query expansion and document paths.
            assert_eq!(row.limits, None, "{id}");
            continue;
        };
        let limits = row.limits.unwrap();
        assert_eq!(limits.context_window, Some(8_192));
        assert_eq!(limits.check(max, 0).unwrap().fits, Some(true), "{id}");
        assert_eq!(limits.check(max + 1, 0).unwrap().input_overflow, 1, "{id}");
    }
}

#[cfg(feature = "fs")]
#[test]
#[ignore = "set LEXCOUNT_TEST_CACHE to the full artifact cache"]
fn strict_catalog_counts_match_all_korean_vectors_and_normalization_boundaries() {
    use lexcount::CounterPool;
    use sha2::{Digest, Sha256};
    use std::fmt::Write;

    let cache = std::env::var_os("LEXCOUNT_TEST_CACHE").unwrap();
    let pool = CounterPool::new(cache);
    let study = study();
    let texts: Vec<_> = study["cases"]
        .as_array()
        .unwrap()
        .iter()
        .map(|s| s.as_str().unwrap())
        .collect();
    assert_eq!(texts.len(), 128);
    for id in ids() {
        let c = pool.open(id, true).unwrap();
        assert_eq!(c.text_quality(), Quality::Exact);
        let counts = c.text_batch(&texts).unwrap();
        let evidence = checkpoint(&study, id);
        let digest = Sha256::digest(serde_json::to_vec(&counts).unwrap());
        let mut hex = String::with_capacity(64);
        for byte in digest {
            write!(hex, "{byte:02x}").unwrap();
        }
        assert_eq!(evidence["reference_counts_sha256"], hex, "{id}");
        // The same greeting in NFC and NFD can need different budgets.
        for i in [1, 16] {
            let n = counts[i];
            assert_eq!(c.text_tokens(texts[i]).unwrap(), n, "{id}");
            assert!(c.fits(texts[i], n).unwrap());
            assert!(!c.fits(texts[i], n - 1).unwrap());
            assert_eq!(c.truncate(texts[i], n).unwrap(), texts[i]);
        }
        pool.clear();
    }
}

#[cfg(feature = "fs")]
#[test]
#[ignore = "set LEXCOUNT_TEST_CACHE to the full artifact cache"]
fn korean_embedding_profiles_preserve_raw_limits_and_unknowns() {
    use lexcount::{CounterPool, Message, Request, Role};
    let pool = CounterPool::new(std::env::var_os("LEXCOUNT_TEST_CACHE").unwrap());
    for &(id, limit) in EMBEDDINGS {
        let c = pool.open(id, true).unwrap();
        let n = limit.unwrap_or(8_192);
        // Each repetition is one raw token in all four pinned tokenizers.
        for tokens in [n, n + 1] {
            let request = Request {
                messages: vec![Message::text(Role::User, " 서울".repeat(tokens as usize))],
                ..Default::default()
            };
            let profile = c.profile_request(&request, None).unwrap();
            assert_eq!(profile.total, tokens, "{id}");
            assert_eq!(profile.breakdown.framing, 0);
            assert_eq!(profile.quality, Quality::Estimate);
            assert_eq!(profile.context.fits, limit.map(|max| tokens <= max), "{id}");
        }
        pool.clear();
    }
}

#[cfg(feature = "fs")]
#[test]
#[ignore = "set LEXCOUNT_TEST_CACHE to the full artifact cache"]
fn korean_checkpoint_prompts_match_transformers() {
    use lexcount::{CounterPool, Message, Request, Role};

    let corpus = study();
    let texts = corpus["cases"].as_array().unwrap();
    let prompts: Value =
        serde_json::from_str(include_str!("../docs/evidence/korean-prompts.json")).unwrap();
    assert_eq!(prompts["cases_sha256"], corpus["cases_sha256"]);
    let pool = CounterPool::new(std::env::var_os("LEXCOUNT_TEST_CACHE").unwrap());
    let chat = prompts["single_user"].as_object().unwrap();
    assert_eq!(chat.len(), 3);
    for (id, rows) in chat {
        let c = pool.open(id, true).unwrap();
        let expected = rows.as_array().unwrap();
        assert_eq!(expected.len(), texts.len());
        for (s, n) in texts.iter().zip(expected) {
            let text = s.as_str().unwrap();
            let n = n.as_u64().unwrap();
            let count = c.user_message(text).unwrap();
            assert_eq!(count.quality, Quality::Exact);
            assert_eq!(count.tokens, n, "{id} {text:?}");
            let req = Request {
                messages: vec![Message::text(Role::User, text)],
                ..Default::default()
            };
            let request = c.count_request(&req).unwrap();
            assert_eq!(request.total, n, "{id} {text:?}");
            assert_eq!(request.quality, Quality::Exact);
        }
        pool.clear();
    }
    let c = pool.open("nlpai-lab/KURE-v3", true).unwrap();
    for prefix in ["query: ", "passage: "] {
        let rows = prompts["nlpai-lab/KURE-v3"][prefix].as_array().unwrap();
        assert_eq!(rows.len(), texts.len());
        for (s, n) in texts.iter().zip(rows) {
            let text = format!("{prefix}{}", s.as_str().unwrap());
            assert_eq!(
                c.text_tokens(&text).unwrap(),
                n.as_u64().unwrap(),
                "{text:?}"
            );
        }
    }
}
