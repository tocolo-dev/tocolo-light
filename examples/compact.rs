//! Estimate all UTF-8 text on stdin, including the final newline if present.
//! Check the pack against lab/cache/compact_packs.json before running.
#![forbid(unsafe_code)]

use std::{env, error::Error, fs, io};
use tocolo_light::v3::experimental::Compact;

fn main() -> Result<(), Box<dyn Error>> {
    let path = env::args_os()
        .nth(1)
        .ok_or("Pass a pack such as target/climb/cache/packs/o200k.tlc")?;
    let weights = fs::read(path)?;
    let counter = Compact::from_weights(&weights).ok_or("Invalid Compact pack")?;

    // Keep the pack and borrowed counter alive across requests.
    let text = io::read_to_string(io::stdin().lock())?;
    let result = counter.estimate(&text);
    println!(
        "{} estimated raw tokens under {}, {} of {} payload bytes scored",
        result.tokens,
        result.family.name(),
        result.sampled_bytes,
        result.total_bytes
    );
    Ok(())
}
