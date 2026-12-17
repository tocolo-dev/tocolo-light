//! Optional local comparison in the isolated benchmark worker. Consume one
//! JSON string per line and return aggregates without retaining the texts.
use super::metered::Operation;
use serde_json::{Value, json};
use std::io::{self, BufRead};

const METHODS: &[&str] = &[
    "bytes4",
    "chars4",
    "direct4",
    "through128",
    "next_fast",
    "blocks",
    "next_balanced",
    "policy_fast",
    "policy_shared",
    "policy_detailed",
    "selective",
    "sampled",
];

#[derive(Default)]
struct Error {
    absolute: u128,
    signed: i128,
    within_one: u64,
    within_five: u64,
    under_ten: u64,
    worst: u64,
}

impl Error {
    fn add(&mut self, actual: u64, predicted: u64) {
        let miss = actual.abs_diff(predicted);
        self.absolute += u128::from(miss);
        self.signed += i128::from(predicted) - i128::from(actual);
        self.worst = self.worst.max(miss);
        if actual < 20 {
            self.within_one += u64::from(miss <= 1);
        } else {
            self.within_five += u64::from(miss <= actual / 20);
            self.under_ten += u64::from(actual.saturating_sub(predicted) > actual / 10);
        }
    }
}

fn percentage(num: f64, den: u128) -> Option<f64> {
    (den > 0).then(|| 100.0 * num / den as f64)
}

fn summarize(input: impl BufRead, ops: &[Operation]) -> Result<Value, String> {
    let get = |name| ops.iter().find(|op| op.0 == name).unwrap().1;
    let regular = get("regular");
    let mut rows: Vec<_> = METHODS
        .iter()
        .map(|&k| (k, get(k), Error::default()))
        .collect();
    let mut texts = 0_u64;
    let mut long = 0_u64;
    let mut tokens = 0_u128;
    let mut bytes = 0_u128;
    for line in input.lines() {
        let message = || format!("Expected one UTF-8 JSON string on line {}", texts + 1);
        let line = line.map_err(|_| message())?;
        let s: String = serde_json::from_str(&line).map_err(|_| message())?;
        let actual = regular(&s);
        bytes += s.len() as u128;
        texts += 1;
        long += u64::from(actual >= 20);
        tokens += u128::from(actual);
        for (_, count, error) in &mut rows {
            error.add(actual, count(&s));
        }
    }
    if texts == 0 {
        return Err("Expected one or more JSON strings on standard input".into());
    }
    let mut methods = serde_json::Map::new();
    for (name, _, e) in rows {
        methods.insert(
            name.to_owned(),
            json!({
                "wape": percentage(e.absolute as f64, tokens),
                "bias_pct": percentage(e.signed as f64, tokens),
                "worst_abs_tokens": e.worst,
                "within_1_under_20": percentage(e.within_one as f64, u128::from(texts - long)),
                "within_5_pct_20_plus": percentage(e.within_five as f64, u128::from(long)),
                "under_by_over_10_pct_20_plus": e.under_ten,
            }),
        );
    }
    Ok(json!({
        "texts": texts,
        "reference_tokens": u64::try_from(tokens).map_err(|_| "Too many tokens")?,
        "utf8_bytes": u64::try_from(bytes).map_err(|_| "Too many bytes")?,
        "counts_20_plus": long,
        "methods": methods,
    }))
}

pub fn run(ops: &[Operation]) {
    match summarize(io::stdin().lock(), ops) {
        Ok(totals) => println!("{totals}"),
        Err(message) => {
            eprintln!("{message}");
            std::process::exit(2);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_cutoffs_and_large_values() {
        let mut e = Error::default();
        for (y, z) in [(19, 18), (20, 19), (20, 18), (20, 17), (21, 18), (21, 22)] {
            e.add(y, z);
        }
        assert_eq!(e.within_one, 1);
        assert_eq!(e.within_five, 2);
        assert_eq!(e.under_ten, 2);
        assert_eq!(e.absolute, 11);
        assert_eq!(e.signed, -9);
        assert_eq!(e.worst, 3);
        e.add(u64::MAX, 0);
        assert_eq!(e.under_ten, 3);
        assert_eq!(e.worst, u64::MAX);
    }

    #[test]
    fn input_errors_are_private_and_zero_denominators_are_absent() {
        let size = |s: &str| s.len() as u64;
        let ops = METHODS
            .iter()
            .copied()
            .chain(["regular"])
            .map(|key| (key, &size as &dyn Fn(&str) -> u64))
            .collect::<Vec<_>>();
        let check = |raw: &[u8]| summarize(raw, &ops);
        let result = check(b"\"\"\n").unwrap();
        assert!(result["methods"]["bytes4"]["wape"].is_null());
        assert!(result["methods"]["chars4"]["within_5_pct_20_plus"].is_null());
        let result = check(b"\"a\\nb\"\r\n\"\\u0000\"\n").unwrap();
        assert_eq!(result["texts"], 2);
        assert_eq!(result["reference_tokens"], 4);
        assert!(check(b"").is_err());
        for message in [
            b"\"first\"\nprivate".as_slice(),
            b"\"ok\"\n\xff",
            b"\"\"\n{}",
        ] {
            assert_eq!(
                check(message).unwrap_err(),
                "Expected one UTF-8 JSON string on line 2"
            );
        }
    }
}
