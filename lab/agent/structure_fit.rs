// Appended to the original integer solver. Only the training rows and their
// weights change. Reproduce the web444 pack with the zero-weight control.
fn main() {
    let mut args = env::args_os().skip(1);
    let file = PathBuf::from(args.next().unwrap());
    let old = PathBuf::from(args.next().unwrap());
    let root = PathBuf::from(args.next().unwrap());
    let web = PathBuf::from(args.next().unwrap());
    let jobs: usize = args.next().unwrap().to_str().unwrap().parse().unwrap();
    let profiles: Vec<u8> = args.map(|s| s.to_str().unwrap().parse().unwrap()).collect();
    assert!(jobs > 0 && !profiles.is_empty());
    let mut x = prepare(file);
    let first = x.scale.len();
    for name in ["risk", "du", "groups"] {
        x = extend(x, &web.join(format!("{name}.bin")));
    }
    let synthetic = x.scale.len();
    x = extend(x, &root.join("tiles.bin"));
    let data = each(profiles.len(), jobs, |j| {
        response(&x, &old, &root, profiles[j], first)
    });
    let units = [0, 1, 4, 16, 64, 256];
    each(data.len() * units.len(), jobs, |task| {
        let entry = &data[task % data.len()];
        let i = entry.profile;
        let w = units[task / data.len()];
        let old = &entry.model;
        let mut scale = old.scale.clone();
        assert_eq!(scale.len(), entry.short.len());
        for z in &mut scale[first..synthetic] {
            *z *= 4.;
        }
        for z in &mut scale[synthetic..] {
            *z *= f64::from(w) / 256.;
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
        if w == 0 {
            assert_eq!(out, fs::read(web.join(format!("web444-{i}.tlp"))).unwrap());
        }
        fs::write(root.join(format!("tiles{w}-{i}.tlp")), out).unwrap();
        println!("trained {i} {w}");
    });
}
