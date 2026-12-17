//! Exercise several equivalent Balanced layouts against the transposed control.
#![forbid(unsafe_code)]
mod metered;

use metered::Operation;
use std::{fs, hint::black_box, path::Path};
use tocolo_light::{
    Family,
    v2::{columns::Columns, rows::Rows},
};

fn main() {
    let mut args = std::env::args().skip(1);
    let names = args.next().unwrap();
    let families: Vec<_> = names
        .split(',')
        .map(|s| Family::resolve(s).unwrap())
        .collect();
    match families.len() {
        4 => run::<4, 5, 8, 8>(families, args),
        8 => run::<8, 9, 16, 16>(families, args),
        16 => run::<16, 17, 32, 32>(families, args),
        19 => run::<19, 20, 32, 38>(families, args),
        _ => panic!("unexpected width"),
    }
}

fn transposed<const N: usize, const W: usize>(raw: &[u8]) -> Vec<u8> {
    let (coeffs, tags) = raw.split_at(N << 21);
    let mut output = vec![0; W << 21];
    assert_eq!(tags.len(), 1 << 21);
    for (i, row) in output.as_chunks_mut::<W>().0.iter_mut().enumerate() {
        row[..N].copy_from_slice(&coeffs[i * N..(i + 1) * N]);
        row[N..].fill(tags[i]);
    }
    output
}

fn run<const N: usize, const W: usize, const P: usize, const D: usize>(
    families: Vec<Family>,
    args: impl Iterator<Item = String>,
) {
    const { assert!(N + 1 == W && N * 2 == D && P.is_power_of_two()) }
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .join(format!("columns/tables-{N}.bin"));
    let family: [Family; N] = families.try_into().unwrap();
    let raw = fs::read(path).unwrap();
    let base = Columns::new(family, &raw);
    let (primary, source) = raw.split_at(N * (17 << 20));
    let entries = transposed::<N, W>(source);
    let padded = transposed::<N, P>(source);
    let copies = transposed::<N, D>(source);

    let packed = Rows::<N, W, false, false>::new(family, primary, &entries);
    let narrow = Rows::<N, W, false, true>::new(family, primary, &entries);
    let rounded = Rows::<N, P, false, false>::new(family, primary, &padded);
    let rounded_narrow = Rows::<N, P, false, true>::new(family, primary, &padded);
    let duplicate = Rows::<N, D, true, false>::new(family, primary, &copies);
    let duplicate_narrow = Rows::<N, D, true, true>::new(family, primary, &copies);
    let ops: &[Operation] = &[
        ("separate", &|s| black_box(base.tokens::<true, 1>(s))[0]),
        ("adjacent", &|s| black_box(packed.tokens::<true, 1>(s))[0]),
        ("four", &|s| black_box(packed.tokens::<true, 4>(s))[0]),
        ("short", &|s| black_box(narrow.tokens::<true, 1>(s))[0]),
        ("padded", &|s| black_box(rounded.tokens::<true, 1>(s))[0]),
        ("padded_short", &|s| {
            black_box(rounded_narrow.tokens::<true, 1>(s))[0]
        }),
        ("copies", &|s| black_box(duplicate.tokens::<true, 1>(s))[0]),
        ("copies_short", &|s| {
            black_box(duplicate_narrow.tokens::<true, 1>(s))[0]
        }),
    ];
    metered::serve(args, ops, |texts| {
        let check = |s: &str| {
            let baseline = base.tokens::<true, 1>(s);
            assert_eq!(baseline, packed.tokens::<true, 1>(s));
            assert_eq!(baseline, packed.tokens::<true, 4>(s));
            assert_eq!(baseline, narrow.tokens::<true, 1>(s));
            assert_eq!(baseline, rounded.tokens::<true, 1>(s));
            assert_eq!(baseline, rounded_narrow.tokens::<true, 1>(s));
            assert_eq!(baseline, duplicate.tokens::<true, 1>(s));
            assert_eq!(baseline, duplicate_narrow.tokens::<true, 1>(s));
        };
        for s in texts {
            check(s);
        }
        for n in (0..=140usize).chain([
            4095, 4096, 4097, 4103, 4104, 32767, 32768, 131071, 131072, 300001,
        ]) {
            for pattern in [
                "\0",
                "1",
                "578912",
                "🌊",
                "<∫x=y/>字",
                "👩🏾‍🚀🪐",
                "a1b2c3",
                " = ",
            ] {
                let mut t = pattern.repeat(n.div_ceil(pattern.len()));
                t.truncate(t.floor_char_boundary(n));
                check(&t);
                if n > 140 {
                    t.insert(t.floor_char_boundary(t.len() / 2), '!');
                    check(&t);
                }
            }
        }
    });
}
