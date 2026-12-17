//! Count after every update, including stream initialization in the timing.
#![forbid(unsafe_code)]
#[allow(dead_code)] // Streaming uses only the generic batch interface.
mod metered;
use metered::Method;
use std::{fs, hint::black_box, path::Path};
use tocolo::{Counter, Options, SampleOptions};
use tocolo_light::v2::{Estimator, Mode, boundary::Boundary};

struct Message {
    text: String,
    ends: Vec<usize>,
}

impl Message {
    fn new(parts: Vec<String>) -> Self {
        assert!(!parts.is_empty());
        let mut text = String::new();
        let mut ends = Vec::with_capacity(parts.len());
        for s in parts {
            assert!(!s.is_empty());
            text.push_str(&s);
            ends.push(text.len());
        }
        Self { text, ends }
    }
    fn chunks(&self) -> impl Iterator<Item = (&str, &str)> {
        let mut begin = 0;
        self.ends.iter().map(move |&end| {
            let s = &self.text[begin..end];
            begin = end;
            (s, &self.text[..end])
        })
    }
    // Cumulative counts make every update observable, including the cases
    // where two successive prefixes happen to have the same total.
    #[inline(always)]
    fn observe(&self, mut count: impl FnMut(&str, &str) -> u64) -> u64 {
        let mut sum = 0;
        for (chunk, all) in self.chunks() {
            sum += black_box(count(black_box(chunk), black_box(all)));
        }
        sum
    }
}

fn main() {
    let mut args = std::env::args().skip(1).peekable();
    let route = args.next().unwrap();
    let model = route.strip_prefix("exact:").unwrap();
    let base = Estimator::new(model).unwrap();
    let family = base.family().name();
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let tab = |k| fs::read(dir.join(format!("command-{k}-{family}.bin"))).unwrap();
    let d = tab("direct");
    let c = tab("corrected");
    let direct = Boundary::<0, 1, { 1 << 24 }, 1>::new(base, &d);
    let fixed = Boundary::<{ 1 << 20 }, 1, { 1 << 24 }, 1>::new(base, &c);
    let cache = dir.ancestors().nth(2).unwrap().join("assets");
    let reference = Counter::new(
        model,
        Options {
            cache: Some(&cache),
            exact_text: true,
        },
    )
    .unwrap();
    assert_eq!(reference.text_quality().to_string(), "exact");
    let audit = args.next_if(|k| k == "--audit").is_some();
    let mut messages = Vec::new();
    for p in args {
        let t: Vec<Vec<String>> = serde_json::from_slice(&fs::read(p).unwrap()).unwrap();
        messages.extend(t.into_iter().map(Message::new));
    }
    let cap = |s: &str| Mode::Balanced.payload(s.len()).max(4096);
    let basic = |s: &str| direct.tokens::<2, true, 64>(s, cap(s));
    let corrected = |s: &str| fixed.tokens::<2, true, 64>(s, cap(s));
    let regular = |s: &str| reference.text_tokens(s).unwrap();
    let sampled = |s: &str| {
        reference
            .estimate_sampled(s, SampleOptions::default())
            .unwrap()
            .tokens
    };
    if audit {
        let mut rows = Vec::new();
        for m in &messages {
            let mut a = direct.stream();
            let mut b = fixed.stream();
            let mut exact = reference.stream();
            let mut naive = 0u64;
            let mut updates = Vec::new();
            for (delta, prefix) in m.chunks() {
                let x = a.push(delta).unwrap();
                let y = b.push(delta).unwrap();
                let z = exact.push(delta).unwrap();
                naive += corrected(delta);
                assert_eq!(a.total_bytes(), prefix.len());
                assert_eq!(b.total_bytes(), prefix.len());
                assert_eq!(x, direct.whole(prefix));
                assert_eq!(y, fixed.whole(prefix));
                assert_eq!(z, regular(prefix));
                let u = basic(prefix);
                let v = corrected(prefix);
                if prefix.len() <= cap(prefix) {
                    assert_eq!((x, y), (u, v));
                }
                updates.push([
                    prefix.len().div_ceil(4) as u64,
                    naive,
                    x,
                    y,
                    u,
                    v,
                    z,
                    z,
                    sampled(prefix),
                ]);
            }
            rows.push(updates);
        }
        let result = serde_json::json!({"state_bytes":std::mem::size_of_val(&fixed.stream()),"updates":rows});
        println!("{result}");
        return;
    }
    let ops: &[Method<Message>] = &[
        ("bytes4", &|m| m.observe(|_, s| s.len().div_ceil(4) as u64)),
        ("sum", &|m| {
            let mut total = 0;
            m.observe(|delta, _| {
                total += corrected(delta);
                total
            })
        }),
        ("stream_direct", &|m| {
            let mut state = direct.stream();
            m.observe(|delta, _| state.push(delta).unwrap())
        }),
        ("stream_corrected", &|m| {
            let mut state = fixed.stream();
            m.observe(|delta, _| state.push(delta).unwrap())
        }),
        ("direct", &|m| m.observe(|_, s| basic(s))),
        ("corrected", &|m| m.observe(|_, s| corrected(s))),
        ("tocolo_stream", &|m| {
            let mut state = reference.stream();
            m.observe(|delta, _| state.push(delta).unwrap())
        }),
        ("regular", &|m| m.observe(|_, s| regular(s))),
        ("sampled", &|m| m.observe(|_, s| sampled(s))),
    ];
    metered::serve_inputs(
        &messages,
        |m| m,
        ops,
        |rows| {
            for m in rows {
                let mut state = fixed.stream();
                for (chunk, _) in m.chunks() {
                    state.push(chunk).unwrap();
                }
                assert_eq!(state.tokens(), fixed.whole(&m.text));
            }
        },
    );
}
