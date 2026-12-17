//! Benchmark independent reuse of left and right fragments around variable text.
#![forbid(unsafe_code)]
#[expect(dead_code, reason = "this worker only needs the generic request loop")]
mod metered;
mod revised;

use metered::Method;
use revised::{Estimator, Mode, Session};
use std::{fs, path::Path};
use tocolo::{Counter, Options};
use tocolo_light::v2::{
    Estimator as Base,
    boundary::{
        Boundary,
        stream::splice::{Composer, Fragment},
    },
    fold::{Delta, Scan},
};

struct Part<'a> {
    raw: &'a str,
    fast: Fragment<'a, 4>,
    deep: Fragment<'a, 6>,
    rounded: [u64; 2],
}

struct Request<'a> {
    left: &'a Part<'a>,
    key: &'a Part<'a>,
    right: &'a Part<'a>,
    state: Session<'a>,
    assembled: String,
}

#[inline(always)]
fn join<const W: usize>(a: &Fragment<'_, W>, b: &Fragment<'_, W>, c: &Fragment<'_, W>) -> u64 {
    a.join(b).unwrap().join(c).unwrap().tokens()
}

fn main() {
    let mut args = std::env::args().skip(1);
    let spec = args.next().unwrap();
    let (kind, model) = spec.split_once(':').unwrap();
    let base = Base::new(model).unwrap();
    let family = base.family().name();
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let read = |k| fs::read(dir.join(format!("{k}-{family}.bin"))).unwrap();
    let fixed = read("technical-corrected");
    let extra = read("technical-delta");
    let revision = Estimator::calibrated(base.family(), &fixed, &extra);
    let pair = Boundary::<{ 1 << 20 }, 1, { 1 << 24 }, 1>::new(base, &fixed);
    let full = Scan::new(base, Delta::new(&fixed, &extra));
    let quick = Composer::<4>::new(base, &fixed, &extra);
    let deep = Composer::<6>::new(base, &fixed, &extra);
    let file = args.next().unwrap();
    assert!(args.next().is_none());
    let data: [Vec<String>; 3] = serde_json::from_slice(&fs::read(file).unwrap()).unwrap();
    let [left, keys, right] = data.each_ref().map(|items| {
        items
            .iter()
            .map(|s| {
                let fast = quick.prepare(s);
                let balanced = deep.prepare(s);
                Part {
                    raw: s,
                    fast,
                    deep: balanced,
                    rounded: [fast.tokens(), balanced.tokens()],
                }
            })
            .collect::<Vec<_>>()
    });
    assert_eq!((left.len(), right.len()), (64, 64));
    let requests: Vec<_> = keys
        .iter()
        .enumerate()
        .map(|(j, key)| {
            let a = &left[j % 64];
            let b = &right[(j * 13 + j / 64 * 17) % 64];
            let mut state = revision.session();
            state.push(a.raw).unwrap();
            Request {
                left: a,
                key,
                right: b,
                state,
                assembled: [a.raw, key.raw, b.raw].concat(),
            }
        })
        .collect();
    let reference = (kind == "exact").then(|| {
        let cache = dir.ancestors().nth(2).unwrap().join("assets");
        let c = Counter::new(
            model,
            Options {
                cache: Some(&cache),
                exact_text: true,
            },
        )
        .unwrap();
        assert_eq!(c.text_quality().to_string(), "exact");
        c
    });
    let reuse_fast = |r: &Request<'_>| join(&r.left.fast, &r.key.fast, &r.right.fast);
    let reuse_deep = |r: &Request<'_>| join(&r.left.deep, &r.key.deep, &r.right.deep);
    let insert_fast = |r: &Request<'_>| r.left.fast.with_insert(r.key.raw, &r.right.fast).unwrap();
    let insert_deep = |r: &Request<'_>| r.left.deep.with_insert(r.key.raw, &r.right.deep).unwrap();
    let stream = |r: &Request<'_>| {
        let mut state = r.state;
        state.push(r.key.raw).unwrap();
        state.push(r.right.raw).unwrap()
    };
    let summed =
        |r: &Request<'_>, k: usize| r.left.rounded[k] + r.key.rounded[k] + r.right.rounded[k];
    let ops: &[Method<'_, Request<'_>>] = &[
        ("bytes4", &|r| r.assembled.len().div_ceil(4) as u64),
        ("sum_fast", &|r| summed(r, 0)),
        ("sum_balanced", &|r| summed(r, 1)),
        ("sum_live", &|r| {
            r.left.rounded[0] + revision.tokens(r.key.raw, Mode::Fast) + r.right.rounded[0]
        }),
        ("fast", &|r| revision.tokens(&r.assembled, Mode::Fast)),
        ("balanced", &|r| {
            revision.tokens(&r.assembled, Mode::Balanced)
        }),
        ("stream", &stream),
        ("reuse_fast", &reuse_fast),
        ("reuse_balanced", &reuse_deep),
        ("live_fast", &|r| {
            join(&r.left.fast, &quick.prepare(r.key.raw), &r.right.fast)
        }),
        ("live_balanced", &|r| {
            join(&r.left.deep, &deep.prepare(r.key.raw), &r.right.deep)
        }),
        ("insert_fast", &insert_fast),
        ("insert_balanced", &insert_deep),
        ("build_insert_fast", &|r| {
            quick
                .prepare(r.left.raw)
                .with_insert(r.key.raw, &quick.prepare(r.right.raw))
                .unwrap()
        }),
        ("build_insert_balanced", &|r| {
            deep.prepare(r.left.raw)
                .with_insert(r.key.raw, &deep.prepare(r.right.raw))
                .unwrap()
        }),
        ("build_fast", &|r| {
            join(
                &quick.prepare(r.left.raw),
                &quick.prepare(r.key.raw),
                &quick.prepare(r.right.raw),
            )
        }),
        ("build_balanced", &|r| {
            join(
                &deep.prepare(r.left.raw),
                &deep.prepare(r.key.raw),
                &deep.prepare(r.right.raw),
            )
        }),
        ("regular", &|r| {
            reference
                .as_ref()
                .unwrap()
                .text_tokens(&r.assembled)
                .unwrap()
        }),
    ];
    metered::serve_inputs(
        &requests,
        |r| r,
        ops,
        |rows| {
            assert_eq!(revision.family(), base.family());
            for r in rows {
                let s = &r.assembled;
                assert!(s.len() <= 16384);
                let a = pair.whole(s);
                let b = full.tokens::<8>(s, 16384);
                assert_eq!(reuse_fast(r), a);
                assert_eq!(reuse_deep(r), b);
                assert_eq!(insert_fast(r), a);
                assert_eq!(insert_deep(r), b);
                assert_eq!(
                    r.left
                        .fast
                        .join(&r.key.fast.join(&r.right.fast).unwrap())
                        .unwrap()
                        .tokens(),
                    a
                );
                let nested = r
                    .left
                    .deep
                    .join(&r.key.deep.join(&r.right.deep).unwrap())
                    .unwrap();
                assert_eq!(nested.tokens(), b);
                assert_eq!(nested.total_bytes(), s.len());
                assert_eq!(stream(r), a);
                assert_eq!(quick.prepare(s).tokens(), a);
                assert_eq!(deep.prepare(s).tokens(), b);
                let fast = revision.estimate(s, Mode::Fast);
                let balanced = revision.estimate(s, Mode::Balanced);
                if !fast.sampled() {
                    assert_eq!(fast.tokens, a)
                }
                if !balanced.sampled() {
                    assert_eq!(balanced.tokens, b)
                }
                let mut state = r.state;
                state.push(r.key.raw).unwrap();
                state.push(r.right.raw).unwrap();
                assert_eq!(state.estimate().tokens, a);
                assert_eq!(
                    summed(r, 0),
                    r.left.rounded[0] + revision.tokens(r.key.raw, Mode::Fast) + r.right.rounded[0]
                );
            }
        },
    );
}
