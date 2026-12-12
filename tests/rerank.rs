use serde::Deserialize;
use tocolo::{Counter, CustomFormat, Error, artifact, model};

#[derive(Deserialize)]
struct Reference {
    pairs: Vec<(String, String)>,
    groups: Vec<Group>,
}

#[derive(Deserialize)]
struct Group {
    recipe: String,
    models: Vec<(String, String)>,
    sha256: String,
    counts: Vec<u64>,
    boundary: Boundary,
}

#[derive(Deserialize)]
struct Boundary {
    query: String,
    fragment: String,
    repeats: usize,
    window: u64,
}

fn reference() -> Reference {
    serde_json::from_str(include_str!("fixtures/rerank_pairs.json")).unwrap()
}

fn assert_unsupported(counter: &Counter) {
    assert!(!counter.capabilities().rerank_pair);
    assert!(matches!(
        counter.rerank_pair("서울", "한강"),
        Err(Error::Unsupported(msg)) if msg.contains("rerank")
    ));
}

#[test]
fn pair_references_pin_each_checkpoint_and_context_limit() {
    let reference = reference();
    let mut ids = std::collections::BTreeSet::new();
    for group in &reference.groups {
        assert_eq!(reference.pairs.len(), group.counts.len());
        assert!(!group.recipe.is_empty());
        let edge = &group.boundary;
        assert!(!edge.query.is_empty() && !edge.fragment.is_empty() && edge.repeats > 0);
        for (id, revision) in &group.models {
            assert!(ids.insert(id));
            let row = model(id).unwrap();
            assert_eq!(row.task, "reranking");
            assert!(row.capabilities().rerank_pair);
            let (_, dated) = tocolo::model_info(&format!("{id}-2099-01-01")).unwrap();
            assert!(!dated.rerank_pair);
            let repo = row.artifact.as_deref().unwrap();
            if group.recipe == "voyage_sum" {
                assert_eq!(repo, format!("MongoDB/{id}"));
            } else {
                assert_eq!(repo, id);
            }
            assert_eq!(
                row.limits.unwrap().context_window,
                Some(edge.window),
                "{id}"
            );
            let pin = artifact(repo).unwrap();
            assert_eq!(&pin.revision, revision, "{id}");
            assert_eq!(pin.sha256, group.sha256, "{id}");
        }
    }
    let rerankers: std::collections::BTreeSet<_> = tocolo::models()
        .iter()
        .filter(|model| model.task == "reranking")
        .map(|model| &model.id)
        .collect();
    assert_eq!(ids, rerankers);
}

#[test]
fn custom_engine_cannot_claim_a_recipe_by_name() {
    let custom = Counter::from_tokenizer_bytes(
        "nlpai-lab/KURE-Reranker-nano",
        CustomFormat::Tiktoken {
            pattern: r"\S+".into(),
        },
        b"aGVsbG8= 0\n",
    )
    .unwrap();
    assert_unsupported(&custom);
}

#[cfg(feature = "bundled-openai")]
#[test]
fn reranking_requires_the_pinned_tokenizer_and_the_right_task() {
    for group in reference().groups {
        for (id, _) in group.models {
            let counter = Counter::new(&id, Default::default()).unwrap();
            assert!(
                matches!(counter.rerank_pair("", ""), Err(Error::Artifact(_))),
                "{id}"
            );
            let dated = Counter::new(&format!("{id}-2099-01-01"), Default::default()).unwrap();
            assert_unsupported(&dated);
        }
    }
    for id in ["gpt-4o", "Qwen/Qwen3-Embedding-4B", "nlpai-lab/KURE-v1"] {
        assert_unsupported(&Counter::new(id, Default::default()).unwrap());
    }
}

#[cfg(feature = "fs")]
#[test]
#[ignore = "set TOCOLO_TEST_CACHE to the pinned reranker artifacts"]
fn rerank_pairs_match_full_reference_inputs_even_over_budget() {
    use tocolo::{CountUnit, CounterPool, Quality};

    let pool = CounterPool::new(std::env::var_os("TOCOLO_TEST_CACHE").unwrap());
    let reference = reference();
    for group in reference.groups {
        for (id, _) in &group.models {
            let counter = pool.open(id, true).unwrap();
            if group.recipe == "voyage_sum" {
                let qualified = pool
                    .open(&format!("openrouter/mongodb/{id}"), true)
                    .unwrap();
                assert_eq!(qualified.model().id, *id);
                // Each field is a separate sequence. A single encoding of the
                // joined fields would turn both pairs into one token.
                for (q, d, total) in [("A", "B", 2), ("<|im_", "end|>", 7)] {
                    assert_eq!(counter.text_tokens(&format!("{q}{d}")).unwrap(), 1);
                    assert_eq!(qualified.rerank_pair(q, d).unwrap().tokens, total);
                }
            }
            let method = format!("rerank_pair:{}:{}", group.recipe, counter.text_method());
            for ((query, document), &tokens) in reference.pairs.iter().zip(&group.counts) {
                let count = counter.rerank_pair(query, document).unwrap();
                assert_eq!(count.tokens, tokens, "{id} {query:?} {document:?}");
                assert_eq!(count.quality, Quality::Exact);
                assert_eq!(count.unit, CountUnit::Tokens);
                assert_eq!(count.method, method);
            }

            // Each fragment adds exactly one token. KURE Nano's saved processor
            // would silently truncate this input at 4,096 if left enabled.
            let edge = &group.boundary;
            for (n, expected) in [
                (edge.repeats - 1, edge.window - 1),
                (edge.repeats, edge.window),
                (edge.repeats + 1, edge.window + 1),
            ] {
                let doc = edge.fragment.repeat(n);
                let count = counter.rerank_pair(&edge.query, &doc).unwrap();
                assert_eq!(count.tokens, expected, "{id}");
                let check = counter.check_context(count.tokens, 0).unwrap();
                assert_eq!(check.fits, Some(expected <= edge.window), "{id}");
            }

            let alias = pool
                .open(&format!("openrouter/{}", id.to_ascii_lowercase()), true)
                .unwrap();
            assert_eq!(
                alias.rerank_pair("", "").unwrap(),
                counter.rerank_pair("", "").unwrap()
            );
            let dated = pool.open(&format!("{id}-2099-01-01"), false).unwrap();
            assert!(dated.text_method().ends_with(&group.sha256));
            assert_unsupported(&dated);
        }
        pool.clear();
    }
}
