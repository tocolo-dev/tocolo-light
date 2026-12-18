//! The whole estimate, a new edit position, and repeated alternatives
//! at the same position have different setup costs. Time them separately.
#![forbid(unsafe_code)]

mod metered;
mod revised;
use metered::{Method, Operation};
use revised::{Estimator, Mode};
use std::{fs, path::Path};
use tocolo::{Counter, Options};
use tocolo_light::v2::{
    Estimator as Base,
    fold::{
        Delta, Scan,
        steady::{Draft, Slot},
    },
    han::{FIELDS, Linear, Rates},
    policy::Policy,
};

struct Edit<'a> {
    original: &'a str,
    start: usize,
    insert: &'a str,
    target: String,
    direct: Draft<'a, 'a, 3>,
    fast: Draft<'a, 'a, 4>,
    full: Draft<'a, 'a, 6>,
    slot3: Slot<'a, 3>,
    slot4: Slot<'a, 4>,
    slot6: Slot<'a, 6>,
}

impl<'a> Edit<'a> {
    fn new(m: &'a Delta<'a>, quick: &'a Delta<'a>, row: &'a (String, usize, String)) -> Self {
        let (original, start, insert) = row;
        let start = *start;
        assert_eq!(insert.chars().count(), 1);
        let mut target = original.clone();
        target.insert_str(start, insert);
        let direct = quick.draft::<3>(original);
        let fast = m.draft::<4>(original);
        let full = m.draft::<6>(original);
        Self {
            original,
            start,
            insert,
            target,
            direct,
            fast,
            full,
            slot3: direct.slot(start..start).unwrap(),
            slot4: fast.slot(start..start).unwrap(),
            slot6: full.slot(start..start).unwrap(),
        }
    }
}

fn check_edits<const W: usize>(m: &Delta<'_>, texts: &[String]) {
    let rows = texts.as_chunks::<6>();
    assert!(rows.1.is_empty());
    for [before, prefix, append, after, front, middle] in rows.0 {
        let n = prefix.len();
        let base = m.draft::<W>(prefix);
        let c = &append[n..];
        let pos = prefix
            .char_indices()
            .nth(prefix.chars().count() / 2)
            .unwrap()
            .0;
        let end = base.slot(n..n).unwrap();
        for (k, v) in [(n, append), (0, front), (pos, middle)] {
            assert_eq!(&v[k..k + c.len()], c);
            assert_eq!(&v[..k], &prefix[..k]);
            assert_eq!(&v[k + c.len()..], &prefix[k..]);
            let edited = m.draft::<W>(v);
            assert_eq!(base.preview(k..k, c), Some(edited.tokens()));
            assert_eq!(edited.preview(k..k + c.len(), ""), Some(base.tokens()));
        }
        assert_eq!(end.tokens(&after[n..]), Some(m.draft::<W>(after).tokens()));
        assert_eq!(
            base.preview(before.len()..n, ""),
            Some(m.draft::<W>(before).tokens())
        );
        assert_eq!(
            m.draft::<W>(after).preview(n..after.len(), ""),
            Some(base.tokens())
        );
        assert_eq!(
            base.slot(0..n).unwrap().tokens(append),
            Some(m.draft::<W>(append).tokens())
        );
    }
}

fn main() {
    let mut args = std::env::args().skip(1);
    let spec = args.next().unwrap();
    let (kind, model) = spec.split_once(':').unwrap();
    assert!(matches!(kind, "exact" | "light"));
    let base = Base::new(model).unwrap();
    let family = base.family().name();
    let folder = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let read = |name| fs::read(folder.join(format!("{name}-{family}.bin"))).unwrap();
    let counter = (kind == "exact").then(|| {
        let cache = folder.ancestors().nth(2).unwrap().join("assets");
        let counter = Counter::new(
            model,
            Options {
                cache: Some(&cache),
                exact_text: true,
            },
        )
        .unwrap();
        assert_eq!(counter.text_quality().to_string(), "exact");
        counter
    });
    let regular = |s: &str| counter.as_ref().unwrap().text_tokens(s).unwrap();
    let fixed = read("machine-corrected");
    let extra = read("machine-delta");
    let blocks = read("machine-block");
    let bits = read("han/pairs");
    let params = read("han/linear");
    let joint = Linear::new(&params[2 * (FIELDS + 1)..]);
    let policy = Policy::new(base, &fixed, &extra, &blocks, Rates::new(&bits), joint);
    let candidate = Estimator::calibrated(base.family(), &fixed, &extra);
    let scan = Scan::new(base, Delta::new(&fixed, &extra));
    let m = Delta::new(&fixed, &extra);
    // Direct was fitted separately. Only the first 16 MiB are accessed
    // at width three. Pad the unused section of the worker's table view.
    let mut raw = read("quick-direct");
    assert_eq!(raw.len(), 1 << 24);
    raw.resize(fixed.len(), 0);
    let quick = Delta::new(&raw, &extra);
    let paths: Vec<_> = args.collect();
    if paths.len() == 1
        && Path::new(&paths[0])
            .file_name()
            .unwrap()
            .to_str()
            .unwrap()
            .starts_with("live-")
    {
        let file = fs::read(&paths[0]).unwrap();
        let data: Vec<(String, usize, String)> = serde_json::from_slice(&file).unwrap();
        let rows: Vec<_> = data.iter().map(|r| Edit::new(&m, &quick, r)).collect();
        let ops: &[Method<'_, Edit<'_>>] = &[
            ("bytes4", &|r| r.target.len().div_ceil(4) as u64),
            ("chars4", &|r| r.target.chars().count().div_ceil(4) as u64),
            ("next_fast", &|r| candidate.tokens(&r.target, Mode::Fast)),
            ("next_balanced", &|r| {
                candidate.tokens(&r.target, Mode::Balanced)
            }),
            ("selective", &|r| policy.selective(&r.target)),
            ("grid_four", &|r| scan.grid::<false, 0>(&r.target)),
            ("full6", &|r| scan.complete(&r.target)),
            ("steady3", &|r| quick.draft::<3>(&r.target).tokens()),
            ("steady4", &|r| m.draft::<4>(&r.target).tokens()),
            ("steady6", &|r| m.draft::<6>(&r.target).tokens()),
            ("preview3", &|r| {
                r.direct.preview(r.start..r.start, r.insert).unwrap()
            }),
            ("preview4", &|r| {
                r.fast.preview(r.start..r.start, r.insert).unwrap()
            }),
            ("preview6", &|r| {
                r.full.preview(r.start..r.start, r.insert).unwrap()
            }),
            ("slot4", &|r| r.slot4.tokens(r.insert).unwrap()),
            ("slot6", &|r| r.slot6.tokens(r.insert).unwrap()),
            ("build4", &|r| {
                m.draft::<4>(r.original)
                    .preview(r.start..r.start, r.insert)
                    .unwrap()
            }),
            ("build6", &|r| {
                m.draft::<6>(r.original)
                    .preview(r.start..r.start, r.insert)
                    .unwrap()
            }),
            ("slot3", &|r| r.slot3.tokens(r.insert).unwrap()),
            ("build3", &|r| {
                quick
                    .draft::<3>(r.original)
                    .preview(r.start..r.start, r.insert)
                    .unwrap()
            }),
            ("raw3", &|r| m.draft::<3>(&r.target).tokens()),
            ("regular", &|r| regular(&r.target)),
        ];
        metered::serve_inputs(
            &rows,
            |r| r,
            ops,
            |xs| {
                for r in xs {
                    for (key, operation) in ops {
                        if key.starts_with("preview")
                            || key.starts_with("slot")
                            || key.starts_with("build")
                        {
                            let width = key.as_bytes().last().unwrap();
                            let full = ops
                                .iter()
                                .find(|(k, _)| {
                                    k.starts_with("steady") && k.as_bytes().last() == Some(width)
                                })
                                .unwrap();
                            assert_eq!(full.1(r), operation(r));
                        }
                    }
                }
            },
        );
        return;
    }
    let changes = paths.len() == 1 && Path::new(&paths[0]).ends_with("edits.json");
    let ops: &[Operation] = &[
        ("bytes4", &|s| s.len().div_ceil(4) as u64),
        ("chars4", &|s| s.chars().count().div_ceil(4) as u64),
        ("next_fast", &|s| candidate.tokens(s, Mode::Fast)),
        ("next_balanced", &|s| candidate.tokens(s, Mode::Balanced)),
        ("selective", &|s| policy.selective(s)),
        ("grid_four", &|s| scan.grid::<false, 0>(s)),
        ("full6", &|s| scan.complete(s)),
        ("steady3", &|s| quick.draft::<3>(s).tokens()),
        ("steady4", &|s| m.draft::<4>(s).tokens()),
        ("steady6", &|s| m.draft::<6>(s).tokens()),
        ("raw3", &|s| m.draft::<3>(s).tokens()),
        ("regular", &regular),
    ];
    metered::serve(paths.into_iter(), ops, |texts| {
        if changes {
            check_edits::<3>(&quick, texts);
            check_edits::<4>(&m, texts);
            check_edits::<6>(&m, texts);
        }
        for s in texts {
            let mut stream = candidate.session();
            assert_eq!(stream.push(s).unwrap(), stream.estimate().tokens);
            for mode in [Mode::Fast, Mode::Balanced] {
                assert_eq!(
                    candidate.estimate(s, mode).tokens,
                    candidate.tokens(s, mode)
                );
            }
            for (_, operation) in &ops[7..11] {
                let count = operation(s);
                assert_eq!(count == 0, s.is_empty());
                assert!(count <= s.len() as u64);
            }
        }
    });
}
