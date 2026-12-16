//! The compact feature histogram and optional ungrouped events both come
//! directly from the production scanner, before family-specific scoring.
#[path = "../src/groups.rs"]
mod groups;
#[path = "../src/pairs.rs"]
mod pairs;
#[path = "../src/scan.rs"]
mod scan;
use std::io::{self, Read, Write};

fn main() -> io::Result<()> {
    let emit_ids = std::env::args().nth(1).as_deref() == Some("--events");
    let mut reader = io::BufReader::new(io::stdin().lock());
    let mut out = io::BufWriter::new(io::stdout().lock());
    let mut size = [0u8; 4];
    let mut buffer = Vec::new();
    let mut ids = Vec::new();
    while reader.read(&mut size[..1])? != 0 {
        reader.read_exact(&mut size[1..])?;
        buffer.resize(u32::from_le_bytes(size) as usize, 0);
        reader.read_exact(&mut buffer)?;
        let text = std::str::from_utf8(&buffer).unwrap();
        if emit_ids {
            ids.clear();
            scan::scan(text, |id| {
                if id >= scan::FEATURES {
                    ids.push(u16::try_from(id).unwrap().to_le_bytes());
                }
            });
            out.write_all(&u32::try_from(ids.len()).unwrap().to_le_bytes())?;
            out.write_all(ids.as_flattened())?;
        } else {
            let mut histogram = [0u32; scan::FEATURES];
            scan::scan(text, |id| histogram[groups::coarse(id)] += 1);
            for value in histogram {
                out.write_all(&value.to_le_bytes())?;
            }
        }
    }
    out.flush()
}
