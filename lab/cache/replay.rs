//! Replay only the byte reads. No text, feature computation or cache misses
//! from a real address translator are included. Each layout reads the exact
//! same values in the exact same order, even for four-byte word entries.
#![forbid(unsafe_code)]
use std::{env, fs, hint::black_box, time::Instant};
const MIB: usize = 1 << 20;
const SPAN: usize = 36 * MIB;

struct Layout {
    name: &'static str,
    buffer: Vec<u8>,
    offset: usize,
    addresses: Vec<u32>,
}

impl Layout {
    fn build(
        name: &'static str,
        slots: &[usize],
        pack: &[u8],
        unique: &[usize],
        ranks: &[usize],
        dest: impl Fn(usize, usize) -> usize,
    ) -> Self {
        let mut buffer = vec![0; SPAN + 128];
        let offset = (buffer.as_ptr() as usize).wrapping_neg() & 127;
        let data = &mut buffer[offset..][..SPAN];
        let positions: Vec<_> = unique
            .iter()
            .enumerate()
            .map(|(rank, &src)| {
                let pos = dest(rank, src);
                data[pos] = pack[src];
                pos as u32
            })
            .collect();
        let addresses: Vec<_> = ranks.iter().map(|&i| positions[i]).collect();
        for (&orig, &pos) in slots.iter().zip(&addresses) {
            assert_eq!(pack[orig], data[pos as usize]);
        }
        Self {
            name,
            buffer,
            offset,
            addresses,
        }
    }
}

#[inline(never)]
fn gather(table: &[u8], addresses: &[u32]) -> u64 {
    addresses
        .iter()
        .map(|&a| u64::from(table[a as usize]))
        .sum()
}

fn main() {
    let args: Vec<_> = env::args().collect();
    let bytes = fs::read(&args[1]).unwrap();
    let pack = &bytes[8..];
    assert_eq!(pack.len(), SPAN);
    let visits = fs::read(&args[2]).unwrap();
    let mut slots = Vec::new();
    for addr in visits.as_chunks::<4>().0 {
        let x = u32::from_le_bytes(*addr) as usize;
        slots.push(x);
        if x >= 32 * MIB {
            slots.extend(x + 1..x + 4);
        }
    }
    let mut unique = slots.clone();
    unique.sort_unstable();
    unique.dedup();
    assert!(unique.len() <= 128 * 1024);
    let ranks: Vec<_> = slots
        .iter()
        .map(|x| unique.binary_search(x).unwrap())
        .collect();
    let make =
        |name, f: fn(usize, usize) -> usize| Layout::build(name, &slots, pack, &unique, &ranks, f);
    let mut layouts = vec![
        make("native", |_, x| x),
        make("dense", |i, _| i),
        make("pages", |i, _| (i >> 7) * 16384 + (i & 127)),
    ];
    for (name, bits) in [("256k", 18), ("1m", 20), ("4m", 22), ("16m", 24)] {
        layouts.push(Layout::build(
            name,
            &slots,
            pack,
            &unique,
            &ranks,
            |i, _| i.wrapping_mul(0x79b9) & ((1 << bits) - 1),
        ));
    }
    let mut pressure = vec![0_u8; 64 * MIB];
    for (i, b) in pressure.iter_mut().step_by(128).enumerate() {
        *b = (i + 1) as u8;
    }
    let expected = gather(pack, &slots.iter().map(|&s| s as u32).collect::<Vec<_>>());
    let n = layouts.len();
    let mut output = Vec::new();
    for cycle in 0..2 * n {
        for j in 0..n {
            let k = (cycle + if cycle < n { j } else { n - j - 1 }) % n;
            let r = &layouts[k];
            let table = &r.buffer[r.offset..][..SPAN];
            black_box(
                black_box(&pressure)
                    .iter()
                    .step_by(128)
                    .map(|&x| u64::from(x))
                    .sum::<u64>(),
            );
            black_box(
                black_box(&r.addresses)
                    .iter()
                    .map(|&x| u64::from(x))
                    .sum::<u64>(),
            );
            for pass in 1..=2 {
                let start = Instant::now();
                let result = black_box(gather(black_box(table), black_box(&r.addresses)));
                let ns = start.elapsed().as_nanos();
                assert_eq!(result, expected);
                output.push((cycle, r.name, pass, slots.len(), ns));
            }
        }
    }
    for (cycle, name, pass, reads, ns) in output {
        println!("{cycle},{name},{pass},{reads},{ns}");
    }
}
