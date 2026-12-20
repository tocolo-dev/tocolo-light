// Appended to the unchanged solver and family design builder by tail_fit.py.
fn extend(mut x: Design, extra: &Path) -> Design {
    let mut input = Cursor::new(fs::read(extra).unwrap());
    let mut counts = vec![0; COLS];
    let mut active = vec![];
    for _ in 0..u32le(&mut input) {
        let n = u32le(&mut input);
        assert!((513..=65536).contains(&n));
        let mut text = vec![0; n as usize];
        input.read_exact(&mut text).unwrap();
        x.observe(&text, [0], &mut counts, &mut active);
    }
    assert_eq!(input.position(), input.get_ref().len() as u64);
    assert!(counts.iter().all(|v| *v == 0));
    x
}

fn decode(data: &[u8], i: u8) -> Vec<Scores> {
    assert_eq!(data.len(), 8 + COLS);
    assert_eq!(&data[..8], &[b'P', 16, 0, 16, i, 0, 0, 0]);
    data[8..]
        .iter()
        .enumerate()
        .map(|(j, &b)| {
            [if j < SIDE {
                i32::from(b) - 64
            } else {
                i32::from(b as i8)
            }]
        })
        .collect()
}

struct Response {
    profile: u8,
    model: Design,
    residuals: Vec<Work>,
    short: Vec<bool>,
}

fn response(x: &Design, old: &Path, root: &Path, i: u8, original_rows: usize) -> Response {
    let mut target = Vec::with_capacity(x.target.len());
    for file in [
        old.join(format!("counts-{i}.bin")),
        root.join(format!("train/reference-{i}.bin")),
    ] {
        let labels = fs::read(file).unwrap();
        assert_eq!(labels.len() % 4, 0);
        for b in labels.chunks_exact(4) {
            let n = u32::from_le_bytes(b.try_into().unwrap());
            assert!((1..=65536).contains(&n));
            target.extend([[64 * n as i32]; 2]);
        }
    }
    assert_eq!(target.len(), x.target.len());
    let mut model = Design {
        columns: x.columns.clone(),
        target,
        scale: x.scale.clone(),
        coefficients: decode(&fs::read(old.join(format!("all4-1-{i}.tlp"))).unwrap(), i),
    };
    let short: Vec<_> = model
        .initial()
        .iter()
        .zip(&model.target)
        .map(|([e], [y])| *e > 4. * 64. && *e * 20. > f64::from(*y))
        .collect();
    let hits = |b: &[bool]| b.iter().filter(|&&v| v).count();
    println!(
        "profile {i} flagged {} original and {} extra",
        hits(&short[..original_rows]),
        hits(&short[original_rows..])
    );
    // Use the candidate only for selecting training rows. The original
    // scores are the initial point and the prior in every optimization.
    model.coefficients = decode(&fs::read(old.join(format!("original-{i}.tlp"))).unwrap(), i);
    let residuals = model.initial();
    Response {
        profile: i,
        model,
        residuals,
        short,
    }
}

fn each<T: Send>(count: usize, jobs: usize, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let next = AtomicUsize::new(0);
    let mut results = thread::scope(|scope| {
        let mut threads = vec![];
        for _ in 0..jobs.min(count) {
            threads.push(scope.spawn(|| {
                let mut local = vec![];
                loop {
                    let j = next.fetch_add(1, Ordering::Relaxed);
                    if j >= count {
                        break;
                    }
                    local.push((j, f(j)));
                }
                local
            }));
        }
        threads
            .into_iter()
            .flat_map(|t| t.join().unwrap())
            .collect::<Vec<_>>()
    });
    results.sort_unstable_by_key(|v| v.0);
    results.into_iter().map(|v| v.1).collect()
}

fn main() {
    let mut args = env::args_os().skip(1);
    let file = PathBuf::from(args.next().unwrap());
    let old = PathBuf::from(args.next().unwrap());
    let root = PathBuf::from(args.next().unwrap());
    let jobs: usize = args.next().unwrap().to_str().unwrap().parse().unwrap();
    let profiles: Vec<u8> = args.map(|s| s.to_str().unwrap().parse().unwrap()).collect();
    assert!(jobs > 0 && !profiles.is_empty());
    let base = prepare(file);
    let boundary = base.target.len();
    let x = extend(base, &root.join("extra.bin"));
    let data = each(profiles.len(), jobs, |k| {
        response(&x, &old, &root, profiles[k], boundary)
    });
    let schedule: Vec<_> = [0, 1, 4]
        .into_iter()
        .flat_map(|extra| [1, 4, 16].map(|boost| (extra, boost)))
        .collect();
    each(data.len() * schedule.len(), jobs, |task| {
        let entry = &data[task % data.len()];
        let i = entry.profile;
        let (extra, boost) = schedule[task / data.len()];
        let original = &entry.model;
        let mut scale = original.scale.clone();
        for (j, w) in scale.iter_mut().enumerate() {
            if j >= boundary {
                *w *= f64::from(extra);
            }
            if entry.short[j] {
                *w *= f64::from(boost);
            }
        }
        let d = Design {
            columns: original.columns.clone(),
            coefficients: original.coefficients.clone(),
            target: original.target.clone(),
            scale,
        };
        let result = d.fit(&entry.residuals, "all", 1.);
        let mut out = vec![b'P', 16, 0, 16, i, 0, 0, 0];
        for (j, [v]) in result.into_iter().enumerate() {
            out.push(if j < SIDE {
                u8::try_from(v + 64).unwrap()
            } else {
                i8::try_from(v).unwrap() as u8
            });
        }
        if (extra, boost) == (0, 1) {
            assert_eq!(out, fs::read(old.join(format!("all4-1-{i}.tlp"))).unwrap());
        }
        fs::write(root.join(format!("w{extra}-b{boost}-{i}.tlp")), out).unwrap();
        println!("trained {i} {extra} {boost}");
    });
}
