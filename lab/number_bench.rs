//! Regression worker for single, streaming and composable numeric estimates.
#![forbid(unsafe_code)]
mod metered;
mod revised;

use metered::Operation;
use revised::{Estimator, Mode};
use std::{fs, path::Path};
use tocolo::{Counter, Options};
use tocolo_light::v2::{
    Estimator as Base,
    boundary::{Boundary, stream::splice::Composer},
    fold::{Delta, Scan},
};

fn main() {
    let mut args = std::env::args().skip(1);
    let model = args.next().unwrap();
    let base = Base::new(&model).unwrap();
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let cache = dir.ancestors().nth(2).unwrap().join("assets");
    let target = Counter::new(
        &model,
        Options {
            cache: Some(&cache),
            exact_text: true,
        },
    )
    .unwrap();
    assert_eq!(target.text_quality().to_string(), "exact");
    let read =
        |k| fs::read(dir.join(format!("technical-{k}-{}.bin", base.family().name()))).unwrap();
    let fixed = read("corrected");
    let extra = read("delta");
    let counter = Estimator::calibrated(base.family(), &fixed, &extra);
    let pair = Boundary::<{ 1 << 20 }, 1, { 1 << 24 }, 1>::new(base, &fixed);
    let all = Scan::new(base, Delta::new(&fixed, &extra));
    let a = Composer::<4>::new(base, &fixed, &extra);
    let b = Composer::<6>::new(base, &fixed, &extra);
    let ops: &[Operation] = &[
        ("fast", &|s| counter.tokens(s, Mode::Fast)),
        ("balanced", &|s| counter.tokens(s, Mode::Balanced)),
        ("whole_fast", &|s| pair.whole(s)),
        ("whole_balanced", &|s| all.tokens::<8>(s, 16384)),
        ("regular", &|s| target.text_tokens(s).unwrap()),
    ];
    metered::serve(args, ops, |rows| {
        assert_eq!(counter.family(), base.family());
        for s in rows {
            let len = s.len();
            assert!(len <= 16384);
            let first = pair.whole(s);
            let second = all.tokens::<8>(s, 16384);
            for (mode, value) in [(Mode::Fast, first), (Mode::Balanced, second)] {
                let e = counter.estimate(s, mode);
                assert_eq!(e.tokens, counter.tokens(s, mode));
                if !e.sampled() {
                    assert_eq!(value, e.tokens);
                }
            }
            for (j, k) in [
                (0, len),
                (1, len - 1),
                (len / 2, len / 2),
                (len / 3, len * 2 / 3),
            ] {
                let j = s.floor_char_boundary(j.min(k));
                let k = s.floor_char_boundary(k);
                let (left, middle, right) = (&s[..j], &s[j..k], &s[k..]);
                let mut session = counter.session();
                for item in [left, middle, right] {
                    session.push(item).unwrap();
                }
                assert_eq!(session.estimate().tokens, first);
                check(&a, left, middle, right, first);
                check(&b, left, middle, right, second);
            }
        }
    });
}

fn check<const W: usize>(composer: &Composer<'_, W>, x: &str, y: &str, z: &str, n: u64) {
    let a = composer.prepare(x);
    let b = composer.prepare(y);
    let c = composer.prepare(z);
    assert_eq!(a.with_insert(y, &c).unwrap(), n);
    let left = a.join(&b).unwrap().join(&c).unwrap();
    let right = a.join(&b.join(&c).unwrap()).unwrap();
    assert_eq!(left.tokens(), n);
    assert_eq!(right.tokens(), n);
    assert_eq!(left.total_bytes(), x.len() + y.len() + z.len());
}
