//! Incremental counting and screening. No input construction inside a
//! measured operation except when explicitly rebuilding a short local seam.
#![forbid(unsafe_code)]
#[allow(dead_code)]
mod metered;
use light::v3::{
    Estimator, Fragment,
    experimental::{Anchor, EditSite, Editable},
};
use metered::{Method, Operation};
use std::{fs, hint::black_box, path::PathBuf};
use tocolo::{Counter, Options};

struct Revision<'a> {
    left: &'a str,
    past: &'a str,
    right: &'a str,
    new: &'a str,
    whole: String,
    left_summary: Editable,
    right_summary: Editable,
    change: Editable,
    anchor: Anchor,
    before: Fragment,
    after: Fragment,
    site: EditSite,
    original: u64,
    removed: u64,
    near_left: &'a str,
    near_right: &'a str,
    near_old: u64,
}
type Template = (String, String, String, Vec<String>);

fn revisions(e: Estimator, c: &Counter, files: impl Iterator<Item = String>) {
    let mut groups = Vec::new();
    for path in files {
        groups.extend(serde_json::from_slice::<Vec<Template>>(&fs::read(path).unwrap()).unwrap());
    }
    let count = |s: &str| c.text_tokens(s).unwrap();
    let mut cases = Vec::new();
    for (a, b, z, choices) in &groups {
        let whole = [a.as_str(), b, z].concat();
        let base = count(&whole);
        let removed = count(b);
        let left = e.editable(a);
        let right = e.editable(z);
        let anchor = left.splice(b, right).unwrap().anchor(base).unwrap();
        let site = e.edit_site(a, b, z, base).unwrap();
        let before = e.prepare(a);
        let after = e.prepare(z);
        let near_left = &a[a.floor_char_boundary(a.len().saturating_sub(16))..];
        let near_right = &z[..z.ceil_char_boundary(16.min(z.len()))];
        let near_old = count(&[near_left, b, near_right].concat());
        for x in choices {
            let whole = [a.as_str(), x, z].concat();
            cases.push(Revision {
                left: a,
                past: b,
                right: z,
                new: x,
                whole,
                left_summary: left,
                right_summary: right,
                change: e.editable(x),
                anchor,
                before,
                after,
                site,
                original: base,
                removed,
                near_left,
                near_right,
                near_old,
            })
        }
    }
    let add = |base: u64, take: u64, new: u64| (base + new).saturating_sub(take);
    let ops: &[Method<Revision>] = &[
        ("regular", &|r| count(&r.whole)),
        ("recount", &|r| c.recount(&r.whole).unwrap().tokens),
        ("exact_delta", &|r| add(r.original, r.removed, count(r.new))),
        ("exact_seam", &|r| {
            let s = [r.near_left, r.new, r.near_right].concat();
            add(r.original, r.near_old, count(&s))
        }),
        // These local differences are approximate even when count() is
        // exact. Tokenizer boundaries can shift beyond either cutoff.
        ("seam_cold", &|r| {
            let old = [r.near_left, r.past, r.near_right].concat();
            let new = [r.near_left, r.new, r.near_right].concat();
            add(r.original, count(&old), count(&new))
        }),
        ("site", &|r| r.site.replace(r.new).unwrap().tokens),
        ("site_cold", &|r| {
            e.edit_site(r.left, r.past, r.right, r.original)
                .unwrap()
                .replace(r.new)
                .unwrap()
                .tokens
        }),
        ("prepare_site", &|r| {
            black_box(e.edit_site(r.left, r.past, r.right, r.original).unwrap());
            r.original
        }),
        ("bytes_delta", &|r| {
            add(
                r.original,
                r.past.len().div_ceil(4) as u64,
                r.new.len().div_ceil(4) as u64,
            )
        }),
        ("base", &|r| r.original),
        ("sel", &|r| e.tokens(&r.whole)),
        ("whole_edit", &|r| e.editable(&r.whole).tokens()),
        ("old_splice", &|r| r.before.splice(r.new, r.after).unwrap()),
        ("dual_splice", &|r| {
            r.before
                .join(e.prepare(r.new))
                .unwrap()
                .join(r.after)
                .unwrap()
                .averaged_tokens()
        }),
        ("edit", &|r| {
            r.left_summary
                .splice(r.new, r.right_summary)
                .unwrap()
                .tokens()
        }),
        ("anchor", &|r| {
            let edited = r.left_summary.splice(r.new, r.right_summary).unwrap();
            r.anchor.estimate(&edited).unwrap().tokens
        }),
        ("ready", &|r| {
            let edited = r
                .left_summary
                .join(r.change)
                .unwrap()
                .join(r.right_summary)
                .unwrap();
            r.anchor.estimate(&edited).unwrap().tokens
        }),
        ("prepare", &|r| {
            let a = black_box(e.editable(r.left));
            let z = black_box(e.editable(r.right));
            black_box(a.splice(r.past, z).unwrap().anchor(r.original).unwrap());
            r.original
        }),
    ];
    metered::serve_inputs(&cases, |x| x, ops, |_| {});
}

fn stream(e: Estimator, c: &Counter, files: impl Iterator<Item = String>) {
    let mut rows = vec![];
    for path in files {
        rows.extend(serde_json::from_slice::<Vec<Vec<String>>>(&fs::read(path).unwrap()).unwrap());
    }
    let ops: &[Method<[String]>] = &[
        ("regular", &|r| c.text_tokens(&r.concat()).unwrap()),
        ("tocolo_push", &|r| {
            let mut s = c.stream();
            for x in r {
                black_box(s.push(x).unwrap());
            }
            s.finish().unwrap().tokens
        }),
        ("tocolo_feed", &|r| {
            let mut s = c.stream();
            for x in r {
                s.feed(x).unwrap();
            }
            s.finish().unwrap().tokens
        }),
        ("light_push", &|r| {
            let mut s = e.stream();
            for x in r {
                black_box(s.push(x).unwrap());
            }
            s.tokens()
        }),
        ("edit_push", &|r| {
            let mut s = e.editable("");
            for x in r {
                s = s.join(e.editable(x)).unwrap();
                black_box(s.tokens());
            }
            s.tokens()
        }),
        ("chunks", &|r| r.len() as u64),
    ];
    metered::serve_inputs(&rows, Vec::as_slice, ops, |_| {});
}

fn screen(e: Estimator, c: &Counter, files: impl Iterator<Item = String>, budget: u64) {
    let fits = |s: &str| c.fits(s, budget).unwrap();
    let verify = |s: &str, z: u64| u64::from(z * 10 <= 11 * budget && fits(s));
    let both =
        |s: &str, z: u64| u64::from(z * 10 <= 9 * budget || (z * 10 <= 11 * budget && fits(s)));
    let ops: &[Operation] = &[
        ("regular", &|s| {
            u64::from(c.text_tokens(s).unwrap() <= budget)
        }),
        ("fits", &|s| u64::from(fits(s))),
        ("sel", &|s| u64::from(e.fits(s, budget))),
        ("light_verify", &|s| {
            if s.len() as u64 <= budget {
                u64::from(fits(s))
            } else {
                verify(s, e.tokens(s))
            }
        }),
        ("bytes_verify", &|s| verify(s, s.len().div_ceil(4) as u64)),
        ("light_near", &|s| both(s, e.tokens(s))),
        ("bytes_near", &|s| both(s, s.len().div_ceil(4) as u64)),
    ];
    metered::serve(files, ops, |_| {})
}
fn main() {
    let mut args = std::env::args().skip(1);
    let spec = args.next().unwrap();
    let (task, model) = spec.split_once(':').unwrap();
    let e = Estimator::new(model).unwrap();
    let cache = PathBuf::from(std::env::var_os("TOCOLO_LIGHT_DATA").unwrap()).join("target/assets");
    let c = Counter::new(
        model,
        Options {
            cache: Some(&cache),
            exact_text: true,
        },
    )
    .unwrap();
    assert_eq!(c.text_quality().to_string(), "exact");
    match task {
        "edit" => revisions(e, &c, args),
        "stream" => stream(e, &c, args),
        q => screen(e, &c, args, q.parse().unwrap()),
    }
}
