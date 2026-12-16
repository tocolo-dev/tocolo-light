//! Copied into an isolated export of the pinned Tocolo tree by reference.py.
//! Never a dependency of the Light runtime.
use std::{
    env,
    error::Error,
    io::{self, BufRead, Write},
    path::PathBuf,
};
use tocolo::{Counter, Options};

fn main() -> Result<(), Box<dyn Error>> {
    let cache = env::var_os("LIGHT_ASSETS").map(PathBuf::from);
    let mut counters = Vec::new();
    for route in env::args().skip(1) {
        let (quality, id) = route.split_once('=').ok_or("expected quality=model")?;
        let c = Counter::new(
            id,
            Options {
                cache: cache.as_deref(),
                exact_text: quality == "exact",
            },
        )?;
        let method = c.text_method();
        if c.text_quality().to_string() != quality
            || method.contains("proxy")
            || c.model().artifact.as_deref().is_some_and(|name| {
                !method.ends_with(&tocolo::artifact(name).expect("known artifact").sha256)
            })
        {
            return Err(format!("unexpected reference {id}: {method}").into());
        }
        eprintln!("{id}\t{}\t{method}", c.text_quality());
        counters.push(c);
    }
    assert!(!counters.is_empty());
    let mut out = io::BufWriter::new(io::stdout().lock());
    for line in io::stdin().lock().lines() {
        let s: String = serde_json::from_str(&line?)?;
        for (i, c) in counters.iter().enumerate() {
            if i != 0 {
                write!(out, "\t")?;
            }
            write!(out, "{}", c.text_tokens(&s)?)?;
        }
        writeln!(out)?;
    }
    out.flush()?;
    Ok(())
}
