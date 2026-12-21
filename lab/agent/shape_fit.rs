// Extra supervision only. The solver and initial tables are the earlier ones.
fn main() {
    let mut args = env::args_os().skip(1);
    let file = PathBuf::from(args.next().unwrap());
    let old = PathBuf::from(args.next().unwrap());
    let root = PathBuf::from(args.next().unwrap());
    let jobs: usize = args.next().unwrap().to_str().unwrap().parse().unwrap();
    let profiles: Vec<u8> = args.map(|s| s.to_str().unwrap().parse().unwrap()).collect();
    assert!(jobs > 0 && !profiles.is_empty());
    let parent = root.parent().unwrap();
    let mut x = prepare(file);
    let mut edges = vec![x.scale.len()];
    for name in [
        "web_fit/risk",
        "web_fit/du",
        "web_fit/groups",
        "structure/tiles",
        "passages/context",
        "passages/documents",
        "shapes/symbol",
        "shapes/keyword",
        "shapes/format",
    ] {
        x = extend(x, &parent.join(format!("{name}.bin")));
        edges.push(x.scale.len());
    }
    let data = each(profiles.len(), jobs, |j| {
        response(&x, &old, &root, profiles[j], edges[0])
    });
    let mut schedule = Vec::new();
    for units in [0, 1, 4, 16, 64, 256, 1024, 4096] {
        schedule.push((format!("all{units}"), [units; 3]));
    }
    for (j, name) in ["symbol", "keyword", "format"].into_iter().enumerate() {
        for units in [64, 1024] {
            let mut v = [0; 3];
            v[j] = units;
            schedule.push((format!("{name}{units}"), v));
        }
    }
    each(data.len() * schedule.len(), jobs, |task| {
        let entry = &data[task % data.len()];
        let i = entry.profile;
        let (name, weights) = &schedule[task / data.len()];
        let old = &entry.model;
        let mut scale = old.scale.clone();
        assert_eq!(scale.len(), entry.short.len());
        let mut factors = vec![4., 4., 4., 1. / 16., 1., 0.];
        factors.extend(weights.iter().map(|w| f64::from(*w) / 4096.));
        assert_eq!(factors.len() + 1, edges.len());
        for (ab, w) in edges.windows(2).zip(factors) {
            for v in &mut scale[ab[0]..ab[1]] {
                *v *= w;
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
        if name == "all0" {
            assert_eq!(
                out,
                fs::read(parent.join(format!("passages/t16p10-{i}.tlp"))).unwrap()
            );
        }
        fs::write(root.join(format!("{name}-{i}.tlp")), out).unwrap();
        println!("trained {i} {name}");
    });
}
