//! Read one UTF-8 text, including any trailing newline, from standard input.
//! Load a local experimental Light coefficient pack once and reuse the
//! borrowed counter for as many texts as desired in a persistent process.
#![forbid(unsafe_code)]
use std::{env, error::Error, fs, io};
use tocolo_light::v3::experimental::Segmented;

fn main() -> Result<(), Box<dyn Error>> {
    let path = env::args_os()
        .nth(1)
        .ok_or("Pass a Light coefficient pack such as target/climb/packs/o200k.tlw")?;
    let weights = fs::read(path)?;
    let counter = Segmented::from_weights(&weights).ok_or("Invalid Light coefficient pack")?;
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
