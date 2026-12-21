// An auxiliary row is a difference of scores. It needs no tokenizer labels.
struct Draw(u64);

impl Draw {
    fn index(&mut self, choices: usize) -> usize {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut x = self.0;
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        x ^= x >> 31;
        ((u128::from(x) * choices as u128) >> 64) as usize
    }
}

impl Design {
    fn differences(&mut self, files: &[PathBuf], end: usize) {
        let mut rng = Draw(0xf37a_9e40_15be_7735);
        let mut counts = vec![0i32; COLS];
        let mut active = vec![];
        let mut base = 0;
        for (j, path) in files.iter().enumerate() {
            let mut data = Cursor::new(fs::read(path).unwrap());
            for _ in 0..u32le(&mut data) {
                let n = u32le(&mut data) as usize;
                if j == 0 {
                    // First file also stores the five original counts.
                    for _ in 0..5 {
                        u32le(&mut data);
                    }
                }
                assert!((128..=65536).contains(&n));
                let mut text = vec![0; n];
                data.read_exact(&mut text).unwrap();
                for parity in 0..2 {
                    let a = self.scale[base];
                    base += 1;
                    // Keep homogeneous artificial punctuation out of the variance term.
                    if j == 4 || a == 0. {
                        continue;
                    }
                    for w in [16, 32] {
                        let choices = (n - w - 2 - parity) / 2 + 1;
                        for sign in [1, -1] {
                            let start = rng.index(choices) * 2 + parity;
                            for k in (start..start + w).step_by(2) {
                                let b = u32::from_le_bytes(text[k..k + 4].try_into().unwrap());
                                let hash = b.wrapping_mul(0x9e37_79b9) >> 16;
                                for col in [(b & 65535) as usize, SIDE + hash as usize] {
                                    if counts[col] == 0 {
                                        active.push(col);
                                    }
                                    counts[col] += sign;
                                }
                            }
                        }
                        let row = u32::try_from(self.target.len()).unwrap();
                        let cols = Arc::get_mut(&mut self.columns).unwrap();
                        for col in active.drain(..) {
                            let v = std::mem::take(&mut counts[col]);
                            if v != 0 {
                                cols[col].push((row, v));
                            }
                        }
                        self.target.push([0]);
                        // Two independent differences, one of each width.
                        self.scale.push(a * n as f64 / (4 * w) as f64);
                    }
                }
            }
            assert_eq!(data.position(), data.get_ref().len() as u64);
        }
        assert_eq!(base, end);
        assert!(counts.iter().all(|&v| v == 0));
    }
}

fn main() {
    let mut args = env::args_os().skip(1);
    let file = PathBuf::from(args.next().unwrap());
    let old = PathBuf::from(args.next().unwrap());
    let root = PathBuf::from(args.next().unwrap());
    let web = PathBuf::from(args.next().unwrap());
    let tiles = PathBuf::from(args.next().unwrap());
    let passage = PathBuf::from(args.next().unwrap());
    let sep: i32 = args.next().unwrap().to_str().unwrap().parse().unwrap();
    let ctx: i32 = args.next().unwrap().to_str().unwrap().parse().unwrap();
    let doc: i32 = args.next().unwrap().to_str().unwrap().parse().unwrap();
    let jobs: usize = args.next().unwrap().to_str().unwrap().parse().unwrap();
    let profiles: Vec<u8> = args.map(|s| s.to_str().unwrap().parse().unwrap()).collect();
    assert!(jobs > 0 && !profiles.is_empty());
    let mut x = prepare(file.clone());
    let mut paths = vec![file];
    for (path, scale) in [
        (web.join("risk.bin"), 4.),
        (web.join("du.bin"), 4.),
        (web.join("groups.bin"), 4.),
        (tiles.join("tiles.bin"), f64::from(sep) / 256.),
        (passage.join("context.bin"), f64::from(ctx)),
        (passage.join("documents.bin"), f64::from(doc)),
    ] {
        let start = x.scale.len();
        x = extend(x, &path);
        for s in &mut x.scale[start..] {
            *s *= scale;
        }
        paths.push(path);
    }
    let boundary = x.scale.len();
    x.differences(&paths, boundary);
    println!(
        "{} supervised and {} variance rows",
        boundary,
        x.scale.len() - boundary
    );
    let data = each(profiles.len(), jobs, |j| {
        response(&x, &old, &passage, profiles[j], boundary)
    });
    let strengths = [0, 1, 4, 16, 64, 256];
    each(data.len() * strengths.len(), jobs, |task| {
        let entry = &data[task % data.len()];
        let i = entry.profile;
        let s = strengths[task / data.len()];
        let base = &entry.model;
        let mut scale = base.scale.clone();
        assert_eq!(scale.len(), entry.short.len());
        for z in &mut scale[boundary..] {
            *z *= f64::from(s) / 16.;
        }
        let design = Design {
            columns: base.columns.clone(),
            coefficients: base.coefficients.clone(),
            target: base.target.clone(),
            scale,
        };
        let result = design.fit(&entry.residuals, "all", 1.);
        let mut out = vec![b'P', 16, 0, 16, i, 0, 0, 0];
        for (j, [v]) in result.into_iter().enumerate() {
            out.push(if j < SIDE {
                u8::try_from(v + 64).unwrap()
            } else {
                i8::try_from(v).unwrap() as u8
            });
        }
        if s == 0 {
            let control = passage.join(format!("t{sep}p{ctx}{doc}-{i}.tlp"));
            assert_eq!(out, fs::read(control).unwrap());
        }
        fs::write(root.join(format!("var{s}-{i}.tlp")), out).unwrap();
        println!("trained {i} {s}");
    });
}
