//! Copied into the isolated Tocolo export by lab/speed.py.
mod bench_input;
use bench_input::{bench, inputs};
use tocolo::{Counter, Options};

fn main() {
    let counter = Counter::new(
        "gpt-4o",
        Options {
            exact_text: true,
            ..Options::default()
        },
    )
    .unwrap();
    for (kind, docs) in inputs() {
        bench(kind, "tocolo", &docs, |s| counter.text_tokens(s).unwrap());
    }
}
