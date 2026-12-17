//! Compare both public Rust paths on exactly the same raw UTF-8 bytes.
//! Output order for each record is mode, then family, as little-endian u64.
use std::io::{self, Read, Write};
use tocolo_light::{Estimator, Family, v2};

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
        for &v1 in &profiles {
            out.write_all(&v1.tokens(text).to_le_bytes())?;
        }
        for mode in [
            v2::Mode::Tiny,
            v2::Mode::Fast,
            v2::Mode::Balanced,
            v2::Mode::Full,
        ] {
            for &estimator in &profiles {
                let c = v2::Estimator::from_family(estimator.family()).with_mode(mode);
                out.write_all(&c.tokens(text).to_le_bytes())?;
            }
        }
    }
    out.flush()
}
