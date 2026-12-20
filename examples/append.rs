//! Reuse one rolling counter. Read UTF-8 lines, including their terminators.
//! Usage: append PACK [PREFIX_FILE [RAW_TOKENS]] < additions.jsonl
//! Verify the chosen research pack against its manifest before loading.
#![forbid(unsafe_code)]

use std::{
    env,
    error::Error,
    fs,
    io::{self, BufRead, Write},
};
use tocolo_light::v3::experimental::Pair128;

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = env::args_os().skip(1);
    let bytes = fs::read(args.next().ok_or("Pass a Pair128 pack")?)?;
    let counter = Pair128::from_weights(&bytes).ok_or("Invalid Pair128 pack")?;
    let mut state = if let Some(path) = args.next() {
        let prefix = fs::read_to_string(path)?;
        let initial = match args.next() {
            // The supplied count must cover exactly these raw bytes and family.
            Some(n) => n.to_str().ok_or("Expected an integer")?.parse::<u64>()?,
            None => counter.tokens(&prefix),
        };
        counter
            .resume(&prefix, initial)
            .ok_or("Invalid prefix count")?
    } else {
        counter.stream()
    };
    if args.next().is_some() {
        return Err("Expected PACK [PREFIX_FILE [RAW_TOKENS]]".into());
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
