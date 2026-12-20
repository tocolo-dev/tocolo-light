//! Change only the physical layout of the correction table. Every layout
//! uses the same dynamically shifted machine code and returns the same scores.
#![forbid(unsafe_code)]
use light::v3::{Profile, thermal::Scores};
use std::{env, fs, hint::black_box, path::PathBuf, time::Instant};

const WIDTHS: [usize; 7] = [1, 2, 4, 8, 16, 32, 0];

#[inline(never)]
fn run(table: &Scores<'_>, texts: &[String]) -> u128 {
    let start = Instant::now();
    for s in texts {
        black_box(table.tokens::<0, false, 0>(black_box(s)));
    }
    start.elapsed().as_nanos()
}

fn main() {
    let mut args = env::args().skip(1);
    let lab = PathBuf::from(args.next().unwrap());
    let id: u8 = args.next().unwrap().parse().unwrap();
    let rotation: usize = args.next().unwrap().parse().unwrap();
    let p = Profile::from_index(id).unwrap();
    let pair = fs::read(lab.join(format!("scores/ranked/p16+d20-{id}.bin"))).unwrap();
    let words = fs::read(lab.join(format!("books/{id}-19-4.bin"))).unwrap();
    let small = fs::read(lab.join(format!("scores/ranked/nibble-{id}.bin"))).unwrap();
    let texts: Vec<String> =
        serde_json::from_slice(&fs::read(args.next().unwrap()).unwrap()).unwrap();
    let raw = &pair[65536..];
    assert_eq!(raw.len(), 1 << 20);
    let expanded = WIDTHS.map(|width| {
        if width == 0 {
            // An additional control. Allocate and touch all 32 MiB but index
            // only the original first 1 MiB when counting.
            let mut x = vec![107; 32 << 20];
            x[..raw.len()].copy_from_slice(raw);
            return x;
        }
        let mut x = Vec::with_capacity(raw.len() * width);
        for &v in raw {
            x.extend(std::iter::repeat_n(v, width));
        }
        x
    });
    let tables: Vec<_> = expanded
        .iter()
        .zip(WIDTHS)
        .map(|(v, width)| {
            let mut t = Scores::new(p, &pair, &words, &small);
            t.layout(
                black_box(v.as_slice()),
                black_box(44 - width.max(1).trailing_zeros()),
            );
            t
        })
        .collect();
    let pressure = vec![197_u8; 64 << 20];
    let n = WIDTHS.len();
    let mut times = Vec::new();
    for r in 0..2 * n {
        for j in 0..n {
            let idx = (rotation + r + if r < n { j } else { n - j - 1 }) % n;
            let t = black_box(&tables[idx]);
            black_box(
                black_box(&pressure)
                    .iter()
                    .step_by(128)
                    .map(|&x| u64::from(x))
                    .sum::<u64>(),
            );
            let first = run(t, &texts);
            let second = run(t, &texts);
            let third = run(t, &texts);
            times.push([r as u128, WIDTHS[idx] as u128, first, second, third]);
        }
    }
    let answer = tables[0].tokens::<0, false, 0>("");
    assert_eq!(answer, 0);
    let counts: Vec<_> = texts
        .iter()
        .map(|s| tables[0].tokens::<0, false, 0>(s))
        .collect();
    for table in &tables {
        for (s, &k) in texts.iter().zip(&counts) {
            assert_eq!(k, table.tokens::<0, false, 0>(s));
        }
    }
    println!("{}", serde_json::to_string(&(times, counts)).unwrap());
}
