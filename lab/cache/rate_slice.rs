// Derive a small run-only row for every family during constant evaluation.
// A binary that calls only the new estimator can drop the full legacy table.
static ONLY_RUNS: [i16; Family::NAMES.len() * 256] = {
    let mut table = [0; Family::NAMES.len() * 256];
    let mut i = 0;
    while i < table.len() {
        let cell = 2 * ((i >> 8) * scan::EXPANDED + scan::REPEAT + (i & 255));
        table[i] = i16::from_le_bytes([RATES[cell], RATES[cell + 1]]);
        i += 1;
    }
    table
};

impl Run {
    pub(crate) fn for_family(self, family: Family, len: usize) -> u64 {
        let b = match self {
            Self::Digit => b'0',
            Self::Byte(b) => b,
        };
        let index = 256 * family.index() as usize + usize::from(b);
        Self::for_rate(ONLY_RUNS[index], len)
    }
}

#[test]
fn all_family_rates_agree() {
    for i in 0..Family::NAMES.len() {
        let family = Family::from_index(i as u8).unwrap();
        let table = &RATES.as_chunks::<2>().0.as_chunks::<{ scan::EXPANDED }>().0[i];
        for b in 0..=255 {
            let run = Run::Byte(b);
            assert_eq!(
                ONLY_RUNS[256 * i + usize::from(b)],
                weight(table, scan::REPEAT + usize::from(b))
            );
            for n in [
                1,
                2,
                127,
                128,
                129,
                512,
                768,
                4_097,
                32_768,
                131_072,
                usize::MAX,
            ] {
                assert_eq!(run.for_family(family, n), run.tokens(table, n));
            }
        }
        for n in 1..=2_048 {
            assert_eq!(
                Run::Digit.for_family(family, n),
                Run::Digit.tokens(table, n)
            );
        }
    }
}
