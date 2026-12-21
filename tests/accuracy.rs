//! Separate from contract.tsv, which freezes Light's own outputs. These
//! references are exact counts from the pinned, isolated Tocolo counters.
use tocolo_light::v1::{Estimator, Mode};

#[test]
fn regression_set_beats_characters_divided_by_four() {
    let mut lines = include_str!("accuracy.tsv").lines();
    let header = lines.next().unwrap().split('\t').collect::<Vec<_>>();
    let (label, families) = header.split_last().unwrap();
    assert_eq!(*label, "text");
    assert_eq!(families.len(), 19);
    let data = lines
        .map(|line| line.split('\t').collect::<Vec<_>>())
        .collect::<Vec<_>>();
    assert_eq!(data.len(), 80);
    for (col, &name) in families.iter().enumerate() {
        let counter = Estimator::new(name).unwrap();
        let mut truth = 0;
        let mut rule = 0;
        let mut error = [0u64; 4];
        for row in &data {
            assert_eq!(row.len(), header.len());
            let text = row[families.len()];
            let reference = row[col].parse::<u64>().unwrap();
            truth += reference;
            rule += reference.abs_diff(text.chars().count().div_ceil(4) as u64);
            for (total, mode) in
                error
                    .iter_mut()
                    .zip([Mode::Balanced, Mode::Fast, Mode::Full, Mode::Tiny])
            {
                *total += reference.abs_diff(counter.with_mode(mode).tokens(text));
            }
        }
        // A coarse smoke test. The independent evaluation contains longer,
        // mixed-format inputs and reports individual outliers separately.
        println!("{name}: reference {truth}, absolute errors {error:?}, baseline {rule}");
        assert!(
            error[0] * 100 < truth * 16,
            "large short-text error on {name}"
        );
        assert!(error[0] * 10 < rule * 7, "weak baseline gain on {name}");
        assert!(error.iter().all(|&e| e < rule), "mode regressed on {name}");
    }
}
