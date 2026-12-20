//! Compare previously frozen counters on long inputs. No policy fitting.
#![forbid(unsafe_code)]
#[path = "../metered.rs"]
mod metered;
use light::v3::{Estimator, Mode, experimental::Segmented};
use std::{env, fs, path::Path};
use tocolo::{Counter, Options, SampleOptions};

// Sample the existing short estimator on complete UTF-8 windows. The second
// variant subtracts the extra count introduced by splitting each window.
// If an artificial cut has the same expected cost at both scales, this
// removes its mean bias. The correction can also increase score variance.
fn windows<const CORRECT: bool>(est: &Segmented<'_>, s: &str) -> u64 {
    const WIDTH: usize = 128;
    let n = s.len();
    if n <= 4096 {
        return est.tokens(s);
    }
    let count = Mode::Selective.payload(n) / WIDTH;
    let mut seen = 0;
    let mut sum = 0i128;
    for i in 0..count {
        let (start, end) = (n * i / count, n * (i + 1) / count);
        let phase = ((i as u32).wrapping_mul(0x9e37_79b9) ^ 0x7f4a_7c15) >> 16;
        let at = start + (((end - start - WIDTH) * phase as usize) >> 16);
        let t = &s[s.ceil_char_boundary(at)..s.floor_char_boundary(at + WIDTH)];
        let whole = i128::from(est.tokens(t));
        sum += whole;
        if CORRECT {
            let (left, right) = t.split_at(t.floor_char_boundary(WIDTH / 2));
            sum += whole - i128::from(est.tokens(left)) - i128::from(est.tokens(right));
        }
        seen += t.len() as i128;
    }
    ((sum * n as i128 + seen / 2) / seen).clamp(1, n as i128) as u64
}

fn main() {
    let mut args = env::args().skip(1);
    let model = args.next().unwrap();
    let data = Path::new(&env::var_os("TOCOLO_LIGHT_DATA").unwrap()).join("target/assets");
    let full = Counter::new(
        &model,
        Options {
            cache: Some(&data),
            exact_text: true,
        },
    )
    .unwrap();
    assert_eq!(full.text_quality().to_string(), "exact");
    let e = Estimator::new(&model).unwrap();
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let bytes = fs::read(dir.join(format!("packs/{}.tlw", e.profile().name()))).unwrap();
    let segmented = Segmented::from_weights(&bytes).unwrap();
    assert_eq!(segmented.profile(), e.profile());
    let sample = |s: &str, options| full.estimate_sampled(s, options).unwrap();
    let small = SampleOptions {
        window_bytes: 128,
        min_strata: 8,
        max_strata: 8,
        ..SampleOptions::default()
    };
    let ops: &[metered::Operation] = &[
        ("regular", &|s| full.text_tokens(s).unwrap()),
        ("sampled", &|s| sample(s, SampleOptions::default()).tokens),
        ("fallback", &|s| {
            u64::from(sample(s, SampleOptions::default()).exact_fallback)
        }),
        ("sample1024", &|s| sample(s, small).tokens),
        ("fallback1024", &|s| {
            u64::from(sample(s, small).exact_fallback)
        }),
        ("segmented", &|s| segmented.tokens(s)),
        ("windows", &|s| windows::<false>(&segmented, s)),
        ("corrected", &|s| windows::<true>(&segmented, s)),
        ("sel", &|s| e.tokens(s)),
        ("balanced", &|s| e.with_mode(Mode::Balanced).tokens(s)),
        ("v3_scan", &|s| e.with_mode(Mode::Full).tokens(s)),
        ("universal", &|s| Estimator::universal().tokens(s)),
        ("chars4", &|s| s.chars().count().div_ceil(4) as u64),
        ("bytes4", &|s| s.len().div_ceil(4) as u64),
    ];
    metered::serve(args, ops, |_| {});
}
