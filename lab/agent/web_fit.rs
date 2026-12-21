// Linked into the existing family solver and the extra-row reader in the lab.
// Sizes count both alignments. All schedules share one sparse training design.
fn main() {
    let mut args = env::args_os().skip(1);
    let file = PathBuf::from(args.next().unwrap());
    let old = PathBuf::from(args.next().unwrap());
    let root = PathBuf::from(args.next().unwrap());
    let risk = PathBuf::from(args.next().unwrap());
    let jobs: usize = args.next().unwrap().to_str().unwrap().parse().unwrap();
    let profiles: Vec<u8> = args.map(|s| s.to_str().unwrap().parse().unwrap()).collect();
    assert!(jobs > 0 && !profiles.is_empty());
    let mut x = prepare(file);
    let mut edges = vec![x.scale.len()];
    for name in ["risk", "du", "groups"] {
        x = extend(x, &root.join(format!("{name}.bin")));
        edges.push(x.scale.len());
    }
    let data = each(profiles.len(), jobs, |j| {
        response(&x, &old, &root, profiles[j], edges[0])
    });
    let schedule = [
        [0, 0, 0],
        [4, 0, 0],
        [1, 1, 0],
        [4, 1, 0],
        [4, 4, 0],
        [1, 1, 1],
        [4, 1, 4],
        [4, 4, 4],
    ];
    each(data.len() * schedule.len(), jobs, |task| {
        let entry = &data[task % data.len()];
        let i = entry.profile;
        let weights = schedule[task / data.len()];
        let old = &entry.model;
        let mut scale = old.scale.clone();
        assert_eq!(scale.len(), entry.short.len());
        for (&w, bounds) in weights.iter().zip(edges.windows(2)) {
            for z in &mut scale[bounds[0]..bounds[1]] {
                *z *= f64::from(w);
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
        let [base, docs, groups] = weights;
        if docs == 0 {
            assert_eq!(
                out,
                fs::read(risk.join(format!("w{base}-b1-{i}.tlp"))).unwrap()
            );
        }
        fs::write(root.join(format!("web{base}{docs}{groups}-{i}.tlp")), out).unwrap();
        println!("trained {i} {base}{docs}{groups}");
    });
}
