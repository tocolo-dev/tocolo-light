//! Count all standard input, retaining newlines. Pack contents must be trusted.
#![forbid(unsafe_code)]
use light::v3::plain::Plain;
use std::{env, error::Error, fs, io};

fn main() -> Result<(), Box<dyn Error>> {
    let path = env::args_os().nth(1).ok_or("Expected a .tlp file")?;
    let raw = fs::read(path)?;
    let text = io::read_to_string(io::stdin().lock())?;
    let estimate = match raw.get(..4) {
        Some([b'P', 14, 14, 0]) => Plain::<16384, 16384, 0>::new(&raw).map(|c| c.estimate(&text)),
        Some([b'P', 14, 14, 14]) => {
            Plain::<16384, 16384, 16384>::new(&raw).map(|c| c.estimate(&text))
        }
        Some([b'P', 16, 14, 0]) => Plain::<65536, 16384, 0>::new(&raw).map(|c| c.estimate(&text)),
        Some([b'P', 16, 14, 14]) => {
            Plain::<65536, 16384, 16384>::new(&raw).map(|c| c.estimate(&text))
        }
        Some([b'P', 16, 0, 16]) => Plain::<65536, 0, 65536>::new(&raw).map(|c| c.estimate(&text)),
        _ => None,
    }
    .ok_or("Invalid or unsupported Plain pack")?;
    println!(
        "{} estimated raw tokens under {}, {} of {} payload bytes scored",
        estimate.tokens,
        estimate.family.name(),
        estimate.sampled_bytes,
        estimate.total_bytes
    );
    Ok(())
}
