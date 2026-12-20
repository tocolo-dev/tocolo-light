#![forbid(unsafe_code)]
use light::v3::{Profile, experimental::Segmented, thermal::Scores};
use std::{
    collections::HashMap,
    env, fs,
    hint::black_box,
    io::{self, BufRead, Write},
    path::PathBuf,
    time::Instant,
};

fn main() {
    let mut args = env::args().skip(1);
    let id: u8 = args.next().unwrap().parse().unwrap();
    let p = Profile::from_index(id).unwrap();
    let lab = PathBuf::from(args.next().unwrap());
    let scores = lab.join("scores").join(args.next().unwrap());
    let v = fs::read(scores.join(format!("p16+d20-{id}.bin"))).unwrap();
    let q = fs::read(scores.join(format!("nibble-{id}.bin"))).unwrap();
    let word = |bits: usize| {
        let path = if id == 13 {
            lab.join(format!("totals/ranked-{bits}-50-2.bin"))
        } else {
            lab.join(format!("books/{id}-{bits}-4.bin"))
        };
        fs::read(path).unwrap()
    };
    let a = word(18);
    let b = word(19);
    let c = word(20);
    let small = Scores::new(p, &v, &a, &q);
    let main = Scores::new(p, &v, &b, &q);
    let big = Scores::new(p, &v, &c, &q);
    let pack = fs::read(
        lab.parent()
            .unwrap()
            .join(format!("packs/{}.tlw", p.name())),
    )
    .unwrap();
    let old = Segmented::from_weights(&pack).unwrap();
    let mut texts = Vec::new();
    for f in args {
        texts.extend(serde_json::from_slice::<Vec<String>>(&fs::read(f).unwrap()).unwrap());
    }
    type Op<'a> = &'a dyn Fn(&str) -> u64;
    let ops: &[(&str, Op<'_>)] = &[
        ("old", &|s| old.tokens(s)),
        ("small", &|s| small.tokens::<0, false, 0>(s)),
        ("main", &|s| main.tokens::<0, false, 0>(s)),
        ("big", &|s| big.tokens::<0, false, 0>(s)),
        ("avg", &|s| main.tokens::<1, false, 0>(s)),
        ("step", &|s| main.tokens::<2, false, 0>(s)),
        ("ascii", &|s| main.tokens::<3, false, 0>(s)),
        ("short", &|s| main.tokens::<4, false, 0>(s)),
        ("nibble", &|s| main.tokens::<0, true, 0>(s)),
        ("nibbleavg", &|s| main.tokens::<1, true, 0>(s)),
        ("k05", &|s| main.tokens::<0, false, 512>(s)),
        ("k1", &|s| main.tokens::<0, false, 1024>(s)),
        ("k2", &|s| main.tokens::<0, false, 2048>(s)),
        ("k4", &|s| main.tokens::<0, false, 4096>(s)),
        ("bytes4", &|s| s.len().div_ceil(4) as u64),
    ];
    let lookup: HashMap<_, _> = ops.iter().copied().collect();
    let mut other = Vec::<u8>::new();
    println!("{}", texts.len());
    io::stdout().flush().unwrap();
    for line in io::stdin().lock().lines() {
        let line = line.unwrap();
        let (kind, k) = line.split_once(' ').unwrap();
        let op = lookup[k];
        if kind == "counts" {
            let counts = texts.iter().map(|s| op(s)).collect::<Vec<_>>();
            println!("{}", serde_json::to_string(&counts).unwrap());
        } else {
            let bytes = kind.parse::<usize>().unwrap() << 20;
            if bytes != 0 {
                if other.len() != bytes {
                    other = vec![61; bytes];
                }
                black_box(
                    black_box(&other)
                        .iter()
                        .step_by(128)
                        .map(|&v| u64::from(v))
                        .sum::<u64>(),
                );
            }
            let mut ns = [0_u128; 3];
            for n in &mut ns {
                let t = Instant::now();
                for s in &texts {
                    black_box(op(black_box(s)));
                }
                *n = t.elapsed().as_nanos();
            }
            println!("{ns:?}");
        }
        io::stdout().flush().unwrap();
    }
}
