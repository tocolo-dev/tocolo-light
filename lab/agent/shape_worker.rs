// Shared worker main resolves the profile before calling this function.
fn run(args: impl Iterator<Item = String>, root: &Path, i: u8, method: &str) {
    const METHODS: &[&str] = &[/* methods */];
    let load = |name: &str| fs::read(root.join(format!("agentlab/shapes/{name}-{i}.tlp"))).unwrap();
    if method == "all" {
        let packs: Vec<_> = METHODS.iter().map(|k| load(k)).collect();
        let fits: Vec<_> = packs.iter().map(|p| Table::parse(p)).collect();
        assert!(fits.iter().all(|fit| fit.counter.profile().index() == i));
        let mut out = io::BufWriter::new(io::stdout().lock());
        for path in args {
            let texts: Vec<String> = serde_json::from_slice(&fs::read(path).unwrap()).unwrap();
            for s in texts {
                for fit in &fits {
                    out.write_all(&fit.count(&s).to_le_bytes()).unwrap();
                }
            }
        }
        out.flush().unwrap();
        return;
    }
    let &name = METHODS.iter().find(|&&k| k == method).unwrap();
    let start = Instant::now();
    let data = load(name);
    let table = Table::parse(&data);
    assert_eq!(table.counter.profile().index(), i);
    serve(args, &[(name, &|s| table.count(s))], start);
}

struct Table<'a> {
    counter: light::v3::experimental::Pair128<'a>,
    pairs: &'a [u8; 65536],
    adjustments: &'a [u8; 65536],
}

impl<'a> Table<'a> {
    fn parse(data: &'a [u8]) -> Self {
        Self {
            counter: light::v3::experimental::Pair128::from_weights(data).unwrap(),
            pairs: data[8..65544].try_into().unwrap(),
            adjustments: data[65544..].try_into().unwrap(),
        }
    }

    fn count(&self, s: &str) -> u64 {
        light::v3::packet::medium::estimate::<256, 16, 4, 1, 0, 64>(
            &self.counter,
            self.pairs,
            self.adjustments,
            s,
        )
    }
}
