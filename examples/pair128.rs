//! Reuse one 128 KiB estimator across UTF-8 files or read stdin as one text.
//! Verify the pack in lab/cache/plain_packs.json or lab/agent/family_fit.json.
#![forbid(unsafe_code)]

use std::{env, error::Error, fs, io, path::Path};
use tocolo_light::v3::experimental::Pair128;

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = env::args_os().skip(1).peekable();
    let pack = args
        .next()
        .ok_or("Pass a Pair128 pack and optional UTF-8 files")?;
    let bytes = fs::read(pack)?;
    let counter = Pair128::from_weights(&bytes).ok_or("Invalid Pair128 pack")?;
    let report = |text: &str, name: &Path| {
        let estimate = counter.estimate(text);
        println!(
            "{} estimated raw tokens under {} ({} of {} payload bytes)  {}",
            estimate.tokens,
            estimate.family.name(),
            estimate.sampled_bytes,
            estimate.total_bytes,
            name.display()
        );
    };
    if args.peek().is_none() {
        report(&io::read_to_string(io::stdin().lock())?, Path::new("-"));
    }
    for file in args {
        report(&fs::read_to_string(&file)?, Path::new(&file));
    }
    Ok(())
}
