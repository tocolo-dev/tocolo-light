//! Use only the API in an extracted Selective archive.
#![forbid(unsafe_code)]
use std::io::{self, Read};
use tocolo_light_preview::{Estimator, FAMILY, Mode};

fn number(source: &mut impl Read) -> u32 {
    let mut field = [0; 4];
    source.read_exact(&mut field).unwrap();
    u32::from_le_bytes(field)
}

fn main() {
    let name = std::env::args().nth(1).unwrap();
    let c = Estimator::new(&name).unwrap();
    assert_eq!(c.family().name(), FAMILY);
    let mut r = io::stdin().lock();
    let n = number(&mut r);
    let mut buffer = Vec::new();
    for row in 0..n {
        buffer.resize(number(&mut r) as usize, 0);
        r.read_exact(&mut buffer).unwrap();
        let text = std::str::from_utf8(&buffer).unwrap();
        for mode in [Mode::Fast, Mode::Balanced] {
            assert_eq!(c.tokens(text, mode), u64::from(number(&mut r)), "row {row}");
        }
        let want = u64::from(number(&mut r));
        let estimate = c.estimate_selective(text);
        assert_eq!(c.selective_tokens(text), want, "row {row}");
        assert_eq!(estimate.tokens, want);
        assert_eq!(estimate.family.name(), FAMILY);
        assert_eq!(estimate.quality, "estimate");
        assert_eq!(estimate.method, "light-revised-machine-selective");
        assert_eq!(estimate.mode, "selective");
        assert_eq!(estimate.total_bytes, text.len());
        let budget = match text.len() {
            0..=4103 => text.len(),
            4104..=32767 => 4096,
            32768..=131071 => 8192,
            _ => 16384,
        };
        assert_eq!(estimate.sampled_bytes, budget);
        assert_eq!(estimate.sampled(), budget < text.len());
    }
    assert_eq!(r.read(&mut [0]).unwrap(), 0);
    println!("{FAMILY} {n}");
}
