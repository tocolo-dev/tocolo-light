//! Compare the number of lookups and equivalent implementations of the block rule.
#![forbid(unsafe_code)]
mod metered;
mod revised;

use metered::Operation;
use revised::{Estimator, Mode};
use std::{fs, path::Path};
use tocolo::{Counter, Options};
use tocolo_light::v2::{
    Estimator as Base, Mode as Budget, block::Block, boundary::Boundary, stride::Triples,
};

const M: usize = 1 << 20;
const TRI: usize = 1 << 24;
type Direct<'a> = Boundary<'a, 0, 1, TRI, 1>;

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
    let stride_data = read("technical-stride");
    let stride = Triples::new(base, &stride_data);
    let old_data = read("command-direct");
    let old = Direct::new(base, &old_data);
    let direct_data = read("technical-direct");
    let direct = Direct::new(base, &direct_data);
    let tag = read("block-tag");
    let prior = read("block-direct");
    let plain = read("block-plain");
    let three_data = read("joint-three");
    let five_data = read("joint-five");
    let swap = |b: &[u8]| {
        b.as_chunks::<2>()
            .0
            .iter()
            .flat_map(|x| [x[1], x[0]])
            .collect::<Vec<_>>()
    };
    let swapped = swap(&tag);
    let control = Block::<M, 2>::new(base, &fixed, &tag);
    let select = Block::<M, 2, 1>::new(base, &fixed, &tag);
    let mask = Block::<M, 2, 2>::new(base, &fixed, &tag);
    let reverse = Block::<M, 2, 3>::new(base, &fixed, &swapped);
    let word = Block::<M, 2, 4>::new(base, &fixed, &tag);
    let word_mask = Block::<M, 2, 5>::new(base, &fixed, &tag);
    let mask3 = Block::<0, 2, 4>::new(base, &old_data, &prior);
    let control3 = Block::<0, 2>::new(base, &old_data, &prior);
    let untagged = Block::<M, 1>::new(base, &fixed, &plain);
    let (t, tags) = three_data.split_at(TRI);
    let three = Block::<0, 2, 4>::new(base, t, tags);
    let three_select = Block::<0, 2, 1>::new(base, t, tags);
    let (f, tags) = five_data.split_at(TRI + M);
    let five = Block::<M, 2, 4>::new(base, f, tags);
    let five_select = Block::<M, 2, 1>::new(base, f, tags);
    let cap = |s: &str| Budget::Balanced.payload(s.len()).max(4096);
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
    let ops: &[Operation] = &[
        ("direct", &|s| old.tokens::<2, true, 64>(s, cap(s))),
        ("tech_direct", &|s| direct.tokens::<2, true, 64>(s, cap(s))),
        ("tech_stride", &|s| stride.tokens::<128>(s)),
        ("new_fast", &|s| revision.tokens(s, Mode::Fast)),
        ("new_balanced", &|s| revision.tokens(s, Mode::Balanced)),
        ("block_plain", &|s| untagged.tokens::<4>(s, cap(s))),
        ("block_tag", &|s| control.tokens::<4>(s, cap(s))),
        ("select", &|s| select.tokens::<4>(s, cap(s))),
        ("mask", &|s| mask.tokens::<4>(s, cap(s))),
        ("reverse", &|s| reverse.tokens::<4>(s, cap(s))),
        ("word", &|s| word.tokens::<4>(s, cap(s))),
        ("word_mask", &|s| word_mask.tokens::<4>(s, cap(s))),
        ("block_direct", &|s| control3.tokens::<4>(s, cap(s))),
        ("mask3", &|s| mask3.tokens::<4>(s, cap(s))),
        ("joint_three", &|s| three.tokens::<4>(s, cap(s))),
        ("joint_five", &|s| five.tokens::<4>(s, cap(s))),
        ("select_three", &|s| three_select.tokens::<4>(s, cap(s))),
        ("select_five", &|s| five_select.tokens::<4>(s, cap(s))),
        ("regular", &|s| {
            reference.as_ref().unwrap().text_tokens(s).unwrap()
        }),
    ];
    metered::serve(args, ops, |rows| {
        assert_eq!(revision.family(), base.family());
        let test = "simple test";
        let mut p = revision.session();
        assert_eq!(
            p.push(test).unwrap(),
            revision.estimate(test, Mode::Fast).tokens
        );
        assert_eq!(p.estimate().total_bytes, test.len());
        for s in rows {
            let k = cap(s);
            let a = control.tokens::<4>(s, k);
            assert_eq!(a, select.tokens::<4>(s, k));
            assert_eq!(a, mask.tokens::<4>(s, k));
            assert_eq!(a, reverse.tokens::<4>(s, k));
            assert_eq!(a, word.tokens::<4>(s, k));
            assert_eq!(a, word_mask.tokens::<4>(s, k));
            assert_eq!(control3.tokens::<4>(s, k), mask3.tokens::<4>(s, k));
            assert_eq!(three.tokens::<4>(s, k), three_select.tokens::<4>(s, k));
            assert_eq!(five.tokens::<4>(s, k), five_select.tokens::<4>(s, k));
        }
    });
}
