//! Import a candidate through its public Rust types, as a downstream crate.
#![forbid(unsafe_code)]
use std::io::{self, Read};
use tocolo_light_preview::{Estimator, FAMILY, Mode, splice::Composer};

fn integer(r: &mut impl Read) -> u32 {
    let mut data = [0; 4];
    r.read_exact(&mut data).unwrap();
    u32::from_le_bytes(data)
}

fn compose<const W: usize>(c: &Composer<'_, W>, text: &str, p: usize, q: usize) -> u64 {
    let left = c.prepare(&text[..p]);
    let center = c.prepare(&text[p..q]);
    let right = c.prepare(&text[q..]);
    let together = left.join(&center).unwrap().join(&right).unwrap();
    let count = c.prepare(text).tokens();
    assert_eq!(together.total_bytes(), text.len());
    assert_eq!(together.tokens(), count);
    assert_eq!(
        left.join(&center.join(&right).unwrap()).unwrap().tokens(),
        count
    );
    assert_eq!(left.with_insert(&text[p..q], &right).unwrap(), count);
    assert!(!together.estimate().sampled());
    count
}

fn main() {
    let model = std::env::args().nth(1).unwrap();
    let counter = Estimator::new(&model).unwrap();
    assert_eq!(counter.family().name(), FAMILY);
    let fast = counter.fast_composer();
    let balanced = counter.balanced_composer();
    let mut r = io::stdin().lock();
    let n = integer(&mut r);
    let mut input = Vec::new();
    for i in 0..n {
        input.resize(integer(&mut r) as usize, 0);
        r.read_exact(&mut input).unwrap();
        let s = std::str::from_utf8(&input).unwrap();
        let a = u64::from(integer(&mut r));
        let b = u64::from(integer(&mut r));
        for (mode, want, suffix) in [(Mode::Fast, a, "corrected"), (Mode::Balanced, b, "six")] {
            let result = counter.estimate(s, mode);
            assert_eq!(result.tokens, want, "row {i}");
            assert_eq!(counter.tokens(s, mode), want);
            assert_eq!(result.quality, "estimate");
            assert_eq!(
                result.method.strip_prefix("light-revised-machine-"),
                Some(suffix)
            );
            assert_eq!(result.family.name(), FAMILY);
            assert_eq!(result.mode, mode.name());
            assert_eq!(result.total_bytes, s.len());
            let budget = match mode {
                Mode::Fast => 2048,
                Mode::Balanced if s.len() >= 131072 => 16384,
                Mode::Balanced if s.len() >= 32768 => 8192,
                Mode::Balanced => 4096,
            };
            assert_eq!(result.sampled_bytes, s.len().min(budget));
            assert_eq!(result.sampled(), s.len() > budget);
        }
        let mut p = s.floor_char_boundary(i as usize % (s.len() + 1));
        let mut q = s.floor_char_boundary((i as usize * 53 + 7) % (s.len() + 1));
        if p > q {
            std::mem::swap(&mut p, &mut q);
        }
        let mut stream = counter.session();
        for part in [&s[..p], &s[p..q], &s[q..]] {
            stream.push(part).unwrap();
        }
        let whole = stream.estimate();
        assert_eq!(whole.total_bytes, s.len());
        assert!(!whole.sampled());
        assert_eq!(whole.tokens, counter.session().push(s).unwrap());
        assert_eq!(whole.tokens, compose(&fast, s, p, q));
        let all = compose(&balanced, s, p, q);
        if s.len() <= 2048 {
            assert_eq!(whole.tokens, a);
        }
        if s.len() <= 4096 {
            assert_eq!(all, b);
        }
    }
    assert_eq!(r.read(&mut [0]).unwrap(), 0);
    println!("{FAMILY} {n}");
}
