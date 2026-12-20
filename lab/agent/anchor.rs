// Private extension to the replay worker. No public model or table identifier.
use light::v3::experimental::Pair128Stream;

const ONE: i128 = 1 << 24;

#[derive(Clone, Copy)]
struct Anchored<'a> {
    stream: Pair128Stream<'a>,
    known: u64,
    estimate: u64,
    ratio: i64,
}

impl<'a> Anchored<'a> {
    fn new(stream: Pair128Stream<'a>, known: u64) -> Option<Self> {
        let estimate = stream.tokens();
        if known == 0 || known > stream.total_bytes() as u64 || estimate == 0 {
            return None;
        }
        let base = i128::from(estimate);
        let ratio = ((i128::from(known) * ONE + base / 2) / base).min(2 * ONE) as i64;
        Some(Self {
            stream,
            known,
            estimate,
            ratio,
        })
    }

    fn push(&mut self, chunk: &str) -> Option<u64> {
        // Keep the original scale and the unscaled rolling state. The new
        // count depends only on cumulative growth, even for one-byte writes.
        let raw = self.stream.push(chunk)?;
        let change = i128::from(raw) - i128::from(self.estimate);
        let growth = (change * i128::from(self.ratio) + ONE / 2) >> 24;
        Some((i128::from(self.known) + growth).clamp(1, self.stream.total_bytes() as i128) as u64)
    }
}

// Keep first in case of ties. The supplied count is the only information
// about the target tokenizer. Discard all but the winning stream.
fn nearest<'a>(tables: &[Pair128<'a>], prefix: &str, count: u64) -> (Pair128<'a>, u64) {
    tables
        .iter()
        .copied()
        .map(|t| (t, t.tokens(prefix)))
        .min_by_key(|(_, estimate)| estimate.abs_diff(count))
        .unwrap()
}

impl Replay {
    fn select(&self, tables: &[Pair128<'_>]) {
        self.serve(
            || None,
            |state: &mut Option<Pair128Stream<'_>>, _, chunk, known| {
                if let Some(count) = known {
                    let (table, _) = nearest(tables, chunk, count);
                    *state = Some(table.resume(chunk, count).unwrap());
                    count
                } else {
                    state.as_mut().unwrap().push(chunk).unwrap()
                }
            },
        )
    }

    fn scale(&self, tables: &[Pair128<'_>], scan: bool) {
        self.serve(
            || None,
            |state: &mut Option<Anchored<'_>>, _, chunk, known| {
                if let Some(count) = known {
                    let s = if scan {
                        let mut s = tables[0].stream();
                        s.push(chunk).unwrap();
                        s
                    } else {
                        let (t, e) = nearest(tables, chunk, count);
                        t.resume(chunk, e).unwrap()
                    };
                    *state = Some(Anchored::new(s, count).unwrap());
                    count
                } else {
                    state.as_mut().unwrap().push(chunk).unwrap()
                }
            },
        )
    }

    fn ratio(&self) {
        self.serve(
            || (0u64, 0u64),
            |state, full, _, known| {
                if let Some(k) = known {
                    *state = (k, full.len() as u64);
                    k
                } else {
                    let (k, n) = *state;
                    let numerator = u128::from(k) * full.len() as u128 + u128::from(n / 2);
                    (numerator / u128::from(n)) as u64
                }
            },
        )
    }
}

#[cfg(test)]
mod anchor_tests {
    use super::*;

    #[test]
    fn scaling_is_stable_across_splits() {
        let mut bytes = vec![0; Pair128::WEIGHT_BYTES];
        bytes[..8].copy_from_slice(&[b'P', 16, 0, 16, 0, 0, 0, 0]);
        for (j, b) in bytes[8..].iter_mut().enumerate() {
            *b = if j < 65536 {
                64 + (j % 9) as u8
            } else {
                (j as i8 % 13) as u8
            };
        }
        let t = Pair128::from_weights(&bytes).unwrap();
        let mut s = t.stream();
        assert!(Anchored::new(s, 0).is_none());
        s.push("history").unwrap();
        assert!(Anchored::new(s, 0).is_none());
        assert!(Anchored::new(s, 8).is_none());
        let added = "A日ß\n🙂".repeat(800);
        for k in [1, 4, 7] {
            let mut direct = Anchored::new(s, k).unwrap();
            assert_eq!(direct.push(""), Some(k));
            let mut pieces = direct;
            for (i, ch) in added.char_indices() {
                pieces.push(&added[i..i + ch.len_utf8()]).unwrap();
            }
            assert_eq!(direct.push(&added), pieces.push(""));
        }
    }
}
