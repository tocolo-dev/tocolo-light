use tocolo_light::v1::{Estimator, Mode};

#[test]
fn stable_binding_results() {
    for line in include_str!("contract.tsv").lines() {
        let cols: Vec<_> = line.split('\t').collect();
        let mode = match cols[1] {
            "tiny" => Mode::Tiny,
            "fast" => Mode::Fast,
            "balanced" => Mode::Balanced,
            "full" => Mode::Full,
            _ => panic!(),
        };
        let bytes: Vec<u8> = cols[2]
            .as_bytes()
            .as_chunks::<2>()
            .0
            .iter()
            .map(|s| u8::from_str_radix(std::str::from_utf8(s).unwrap(), 16).unwrap())
            .collect();
        let text = String::from_utf8(bytes)
            .unwrap()
            .repeat(cols[3].parse().unwrap());
        let c = Estimator::new(cols[0]).unwrap().with_mode(mode);
        let r = c.estimate(&text);
        assert_eq!(r.tokens.to_string(), cols[5], "{line}");
        assert_eq!(r.family.name(), cols[4]);
        assert_eq!(r.sampled_bytes.to_string(), cols[6]);
        assert_eq!(r.total_bytes.to_string(), cols[7]);
    }
}
