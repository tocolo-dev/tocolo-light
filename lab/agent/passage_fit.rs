// Reuse the fixed design, original starting coefficients, and solver from
// tail_fit. Build every passage ablation on exactly the same training rows.
fn main() {
    let mut args = env::args_os().skip(1);
    let file = PathBuf::from(args.next().unwrap());
    let old = PathBuf::from(args.next().unwrap());
    let root = PathBuf::from(args.next().unwrap());
    let web = PathBuf::from(args.next().unwrap());
    let tiles = PathBuf::from(args.next().unwrap());
    let jobs: usize = args.next().unwrap().to_str().unwrap().parse().unwrap();
    let profiles: Vec<u8> = args.map(|s| s.to_str().unwrap().parse().unwrap()).collect();
    assert!(jobs > 0 && !profiles.is_empty());
    let mut x = prepare(file);
    let first = x.scale.len();
    for name in ["risk", "du", "groups"] {
        x = extend(x, &web.join(format!("{name}.bin")));
    }
    let web_end = x.scale.len();
    x = extend(x, &tiles.join("tiles.bin"));
    let synthetic_end = x.scale.len();
    x = extend(x, &root.join("context.bin"));
    let context_end = x.scale.len();
    x = extend(x, &root.join("documents.bin"));
    let data = each(profiles.len(), jobs, |j| {
        response(&x, &old, &root, profiles[j], first)
    });
    let schedule = [(0, 0), (1, 0), (4, 0), (0, 1), (1, 1), (4, 4)];
    each(data.len() * schedule.len() * 2, jobs, |task| {
        let entry = &data[task % data.len()];
        let i = entry.profile;
        let s = task / data.len();
        let (ctx, doc) = schedule[s % schedule.len()];
        let sep = [16, 256][s / schedule.len()];
        let old = &entry.model;
        let mut scale = old.scale.clone();
        assert_eq!(scale.len(), entry.short.len());
        for (range, weight) in [
            (first..web_end, 4.),
            (web_end..synthetic_end, f64::from(sep) / 256.),
            (synthetic_end..context_end, f64::from(ctx)),
            (context_end..scale.len(), f64::from(doc)),
        ] {
            for z in &mut scale[range] {
                *z *= weight;
            }
        }
        let design = Design {
            columns: old.columns.clone(),
            coefficients: old.coefficients.clone(),
            target: old.target.clone(),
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
        if ctx == 0 && doc == 0 {
            assert_eq!(
                out,
                fs::read(tiles.join(format!("tiles{sep}-{i}.tlp"))).unwrap()
            );
        }
        fs::write(root.join(format!("t{sep}p{ctx}{doc}-{i}.tlp")), out).unwrap();
        println!("trained {i} {sep} {ctx}{doc}");
    });
}
