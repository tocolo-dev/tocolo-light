// Make one independent table. BITS and KEY are compile-time constants.
fn index(w: u32) -> usize {
    let x = w >> 16;
    let ctx = match KEY {
        0 => 0,
        1 => x & 3,
        2 => (x >> 6) & 3,
        3 => x & 7,
        4 => (x >> 5) & 7,
        5 => (x ^ (x >> 3)) & 3,
        _ => unreachable!(),
    };
    (w as usize & 65535) | ((ctx as usize) << 16)
}

fn main() {
    let mut args = env::args_os().skip(1);
    let file = PathBuf::from(args.next().unwrap());
    let old = PathBuf::from(args.next().unwrap());
    let root = PathBuf::from(args.next().unwrap());
    let web = PathBuf::from(args.next().unwrap());
    let tiles = PathBuf::from(args.next().unwrap());
    let passage = PathBuf::from(args.next().unwrap());
    let jobs: usize = args.next().unwrap().to_str().unwrap().parse().unwrap();
    let profiles: Vec<u8> = args.map(|s| s.to_str().unwrap().parse().unwrap()).collect();
    assert!(jobs > 0 && !profiles.is_empty());
    let mut x = prepare(file);
    for (path, scale) in [
        (web.join("risk.bin"), 4.),
        (web.join("du.bin"), 4.),
        (web.join("groups.bin"), 4.),
        (tiles.join("tiles.bin"), 1. / 16.),
        (passage.join("context.bin"), 1.),
        (passage.join("documents.bin"), 0.),
    ] {
        let start = x.scale.len();
        x = extend(x, &path);
        for s in &mut x.scale[start..] {
            *s *= scale;
        }
    }
    each(profiles.len(), jobs, |job| {
        let i = profiles[job];
        let pack = fs::read(passage.join(format!("t16p10-{i}.tlp"))).unwrap();
        assert_eq!(&pack[..8], &[b'P', 16, 0, 16, i, 0, 0, 0]);
        let mut target = Vec::with_capacity(x.scale.len());
        for file in [
            old.join(format!("counts-{i}.bin")),
            passage.join(format!("train/reference-{i}.bin")),
        ] {
            let raw = fs::read(file).unwrap();
            assert!(raw.len().is_multiple_of(4));
            for b in raw.chunks_exact(4) {
                let y = u32::from_le_bytes(b.try_into().unwrap());
                assert!((1..=65536).contains(&y));
                target.extend([[64 * y as i32]; 2]);
            }
        }
        assert_eq!(target.len(), x.scale.len());
        let design = Design {
            columns: x.columns.clone(),
            coefficients: (0..COLS)
                .map(|j| [i32::from(pack[8 + (j & 65535)]) - 64])
                .collect(),
            target,
            scale: x.scale.clone(),
        };
        let result = design.fit(&design.initial(), "all", 1.);
        let mut out = vec![b'O', BITS, KEY, 0, i, 0, 0, 0];
        for [v] in result {
            out.push(u8::try_from(v + 64).unwrap());
        }
        fs::write(root.join(format!("one{KEY}-{i}.bin")), out).unwrap();
        println!("trained {i} {KEY}");
    });
}
