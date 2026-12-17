//! Test bit projection, simultaneous correction of two pairs, and length policies.
#![forbid(unsafe_code)]
mod metered;
mod preview;

use metered::Operation;
use preview::{Estimator, Mode};
use std::{fs, path::Path};
use tocolo::{Counter, Options};
use tocolo_light::v2::{
    Estimator as Base, Mode as Budget,
    block::Block,
    boundary::Boundary,
    fold::{Delta, Scan},
    stencil::Stencil,
};

const FOUR: usize = 1 << 20;
type Fast<'a> = Boundary<'a, FOUR, 1, { 1 << 24 }, 1>;

fn main() {
    let mut args = std::env::args().skip(1);
    let spec = args.next().unwrap();
    let (kind, model) = spec.split_once(':').unwrap();
    let base = Base::new(model).unwrap();
    let family = base.family().name();
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let read = |k| fs::read(dir.join(format!("{k}-{family}.bin"))).unwrap();
    let old = read("command-corrected");
    let old_extra = read("six-delta");
    let preview = Estimator::calibrated(base.family(), &old, &old_extra);
    let plain = read("command-direct");
    let fixed = read("technical-corrected");
    let extra = read("technical-delta");
    let only = read("technical-only-delta");
    let gain = Scan::new(base, Delta::new(&old, &only));
    let pair = Fast::new(base, &fixed);
    let deep = Scan::new(base, Delta::new(&fixed, &extra));
    let revised = Estimator::calibrated(base.family(), &fixed, &extra);
    let direct = Boundary::<0, 1, { 1 << 24 }, 1>::new(base, &plain);
    let cap = |s: &str| Budget::Balanced.payload(s.len()).max(4096);
    let pair_full = |s: &str| pair.tokens::<2, true, 64>(s, cap(s));
    let delta = |s: &str| deep.tokens::<8>(s, cap(s));
    let smart = |s: &str, limit: usize| {
        if s.len() <= limit || s.len() >= 8192 {
            delta(s)
        } else {
            pair_full(s)
        }
    };
    macro_rules! stencil {
        ($name:ident,$mask:literal) => {
            let $name = read(concat!("stencil-", stringify!($name)));
            let $name = Scan::new(base, Stencil::<$mask>::new(&plain, &$name));
        };
    }
    stencil!(ahead, 0xffff_ffff_ff00);
    stencil!(behind, 0x00ff_ffff_ffff);
    stencil!(case, 0xdfdf_dfdf_dfdf);
    stencil!(outer, 0xe0df_ffff_dfe0);
    stencil!(rim, 0xe0ff_ffff_ffe0);
    stencil!(every, 0xffff_ffff_ffff);
    let block_a = read("block-direct");
    let block_b = read("block-plain");
    let block_c = read("block-tag");
    let block_direct = Block::<0, 2>::new(base, &plain, &block_a);
    let block_plain = Block::<FOUR, 1>::new(base, &fixed, &block_b);
    let block_tag = Block::<FOUR, 2>::new(base, &fixed, &block_c);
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
        ("fast", &|s| preview.tokens(s, Mode::Fast)),
        ("balanced", &|s| preview.tokens(s, Mode::Balanced)),
        ("new_fast", &|s| revised.tokens(s, Mode::Fast)),
        ("full_pair", &pair_full),
        ("new_balanced", &delta),
        ("residual", &|s| gain.tokens::<8>(s, cap(s))),
        ("direct", &|s| direct.tokens::<2, true, 64>(s, cap(s))),
        ("ahead", &|s| ahead.tokens::<8>(s, cap(s))),
        ("behind", &|s| behind.tokens::<8>(s, cap(s))),
        ("case", &|s| case.tokens::<8>(s, cap(s))),
        ("rim", &|s| rim.tokens::<8>(s, cap(s))),
        ("outer", &|s| outer.tokens::<8>(s, cap(s))),
        ("every", &|s| every.tokens::<8>(s, cap(s))),
        ("block_direct", &|s| block_direct.tokens::<4>(s, cap(s))),
        ("block_plain", &|s| block_plain.tokens::<4>(s, cap(s))),
        ("block_tag", &|s| block_tag.tokens::<4>(s, cap(s))),
        ("unroll8", &|s| block_tag.tokens::<8>(s, cap(s))),
        ("limit64", &|s| smart(s, 64)),
        ("limit128", &|s| smart(s, 128)),
        ("limit256", &|s| smart(s, 256)),
        ("limit512", &|s| smart(s, 512)),
        ("regular", &|s| {
            reference.as_ref().unwrap().text_tokens(s).unwrap()
        }),
    ];
    metered::serve(args, ops, |texts| {
        assert_eq!(revised.family(), base.family());
        for s in texts {
            let x = revised.estimate(s, Mode::Fast);
            let mut state = revised.session();
            let v = state.push(s).unwrap();
            assert_eq!(state.estimate().tokens, v);
            if !x.sampled() {
                assert_eq!(x.tokens, v);
                assert_eq!(x.tokens, pair_full(s));
            }
            assert_eq!(revised.tokens(s, Mode::Balanced), delta(s));
            assert_eq!(
                block_tag.tokens::<4>(s, cap(s)),
                block_tag.tokens::<8>(s, cap(s))
            );
        }
    });
}
