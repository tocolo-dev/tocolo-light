//! Reuse one rolling v3 stream. Read UTF-8 lines, including their terminators.
//! Usage: append [MODEL [PREFIX_FILE [RAW_TOKENS]]] < additions.jsonl
//!
//! When PREFIX_FILE is given, `Estimator::resume` seeds the stream in O(1) time
//! by inspecting only the prefix length and its final three UTF-8 bytes.
#![forbid(unsafe_code)]

use std::{
    env,
    error::Error,
    fs,
    io::{self, BufRead, Write},
};
use tocolo_light::{Estimator, Mode};

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = env::args_os().skip(1);
    let estimator = match args.next() {
        Some(model) => {
            let name = model.to_str().ok_or("Model name must be valid UTF-8")?;
            Estimator::new(name)?
        }
        None => Estimator::universal(),
    };
    let mut state = if let Some(path) = args.next() {
        let prefix = fs::read_to_string(path)?;
        let initial = match args.next() {
            // The supplied count must cover exactly these raw bytes and profile.
            Some(n) => n.to_str().ok_or("Expected an integer")?.parse::<u64>()?,
            None => estimator.with_mode(Mode::Full).tokens(&prefix),
        };
        estimator
            .resume(&prefix, initial)
            .ok_or("Invalid prefix count")?
    } else {
        estimator.stream()
    };
    if args.next().is_some() {
        return Err("Expected [MODEL [PREFIX_FILE [RAW_TOKENS]]]".into());
    }

    let mut input = io::stdin().lock();
    let mut out = io::stdout().lock();
    let mut line = String::new();
    writeln!(out, "total_bytes\testimated_tokens\tchange")?;
    writeln!(out, "{}\t{}\t0", state.total_bytes(), state.tokens())?;
    while input.read_line(&mut line)? != 0 {
        let previous = state.tokens();
        let total = state.push(&line).ok_or("Request length overflow")?;
        // A boundary correction can reduce a count. Keep the difference signed.
        let change = i128::from(total) - i128::from(previous);
        writeln!(out, "{}\t{total}\t{change}", state.total_bytes())?;
        line.clear();
    }
    Ok(())
}
