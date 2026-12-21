//! Emit a dense matrix from the released Rust path, not a reimplementation.
use std::io::{self, Read, Write};
use tocolo_light::{
    Family,
    v1::{Estimator, Mode},
};

fn main() -> io::Result<()> {
    let mut input = io::stdin().lock();
    let mut out = io::BufWriter::new(io::stdout().lock());
    let mut bytes = vec![];
    let mut size = [0; 4];
    let profiles: Vec<_> = Family::NAMES
        .iter()
        .map(|s| Estimator::new(s).unwrap())
        .collect();
    while input.read(&mut size[..1])? != 0 {
        input.read_exact(&mut size[1..])?;
        bytes.resize(u32::from_le_bytes(size) as usize, 0);
        input.read_exact(&mut bytes)?;
        let text = std::str::from_utf8(&bytes).unwrap();
        for mode in [Mode::Balanced, Mode::Fast, Mode::Full, Mode::Tiny] {
            for &estimator in &profiles {
                let count = estimator.with_mode(mode).estimate(text);
                out.write_all(&count.tokens.to_le_bytes())?;
            }
        }
    }
    out.flush()
}
