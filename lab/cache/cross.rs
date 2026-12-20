//! Run the four combinations on the same texts. This worker is never timed.
#![forbid(unsafe_code)]

use light::v3::experimental::Pair128;
use std::{env, error::Error, fs};

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = env::args_os().skip(1);
    let a = fs::read(args.next().ok_or("Missing original pack")?)?;
    let b = fs::read(args.next().ok_or("Missing calibrated pack")?)?;
    let x = Pair128::from_weights(&a).ok_or("Invalid original pack")?;
    let y = Pair128::from_weights(&b).ok_or("Invalid calibrated pack")?;
    assert_eq!(x.profile(), y.profile());
    assert_eq!(a[8 + 65536..], b[8 + 65536..]);
    let mut rows = Vec::new();
    for path in args {
        let strings: Vec<String> = serde_json::from_slice(&fs::read(path)?)?;
        for t in strings {
            rows.push([x.tokens(&t), y.tokens(&t), x.half(&t), y.half(&t)]);
        }
    }
    println!("{}", serde_json::to_string(&rows)?);
    Ok(())
}
