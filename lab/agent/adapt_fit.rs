//! Offline integer coordinate descent for a fixed Pair128 loop.
//! No runtime code generation or changes to the pack layout.
#![forbid(unsafe_code)]
use std::{
    env, fs,
    io::{Cursor, Read},
    thread,
};

const SIDE: usize = 1 << 16;
const COLS: usize = SIDE * 2;
const MODELS: usize = 5;
const SWEEPS: usize = 12;
type Scores = [i32; MODELS];
type Work = [f64; MODELS];

fn u32le(input: &mut impl Read) -> u32 {
    let mut bytes = [0; 4];
    input.read_exact(&mut bytes).unwrap();
    u32::from_le_bytes(bytes)
}

struct Design {
    columns: Vec<Vec<(u32, i32)>>,
    coefficients: Vec<Scores>,
    target: Vec<Scores>,
    scale: Vec<f64>,
}

impl Design {
    fn new(coefficients: Vec<Scores>) -> Self {
        assert_eq!(coefficients.len(), COLS);
        Self {
            columns: vec![Vec::new(); COLS],
            coefficients,
            target: vec![],
            scale: vec![],
        }
    }

    // The old final pair is replaced once. The last three bytes of
    // the synthetic prefix are the same for either starting alignment.
    fn observe(
        &mut self,
        text: &[u8],
        target: Scores,
        counts: &mut [i32],
        active: &mut Vec<usize>,
    ) {
        let mut padded = b"\"}\n".to_vec();
        padded.extend_from_slice(text);
        padded.extend_from_slice(&[255; 2]);
        for start in [0, 1] {
            let mut add = |bytes: &[u8], sign: i32| {
                let w = u32::from_le_bytes(bytes.try_into().unwrap());
                let p = (w & 65535) as usize;
                let h = SIDE + (w.wrapping_mul(0x9e37_79b9) >> 16) as usize;
                for j in [p, h] {
                    if counts[j] == 0 {
                        active.push(j);
                    }
                    counts[j] += sign;
                }
            };
            add(&[b'"', b'}', b'\n', 255, 255][start..start + 4], -1);
            for bytes in padded[start..].windows(4).step_by(2) {
                add(bytes, 1);
            }
            let row = self.target.len().try_into().unwrap();
            for j in active.drain(..) {
                let n = std::mem::take(&mut counts[j]);
                // If an entry was cancelled and reused, it can occur
                // twice in the scratch list. Only the first is nonzero.
                if n != 0 {
                    self.columns[j].push((row, n));
                }
            }
            self.target.push(target);
            self.scale.push(1.0 / (text.len().max(512) as f64));
        }
    }

    fn initial(&self) -> Vec<Work> {
        let mut errors: Vec<_> = self.target.iter().map(|a| a.map(f64::from)).collect();
        for (col, weights) in self.columns.iter().zip(&self.coefficients) {
            for &(row, count) in col {
                let e = &mut errors[row as usize];
                for (v, &c) in e.iter_mut().zip(weights) {
                    *v -= f64::from(count * c);
                }
            }
        }
        errors
    }

    fn fit(&self, errors: &[Work], mode: &str, penalty: f64) -> Vec<Scores> {
        let mut r = errors.to_vec();
        let mut output = self.coefficients.clone();
        let mut indices = Vec::new();
        for (j, column) in self.columns.iter().enumerate() {
            if column.is_empty() || (mode == "pair" && j >= SIDE) || (mode == "hash" && j < SIDE) {
                continue;
            }
            let diag = column
                .iter()
                .map(|&(row, count)| f64::from(count).powi(2) * self.scale[row as usize])
                .sum::<f64>();
            indices.push((j, diag));
        }
        // Try the highest-leverage cells first. Sweep in both directions
        // to let a later correction give mass back to a common pair.
        indices.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        for _ in 0..SWEEPS {
            let mut changed = false;
            for &(j, diag) in &indices {
                let column = &self.columns[j];
                let mut moment = [0.; MODELS];
                for &(row, count) in column {
                    let k = row as usize;
                    let factor = self.scale[k] * f64::from(count);
                    for (m, e) in moment.iter_mut().zip(r[k]) {
                        *m += factor * e;
                    }
                }
                let prior = self.coefficients[j];
                let w = &mut output[j];
                let (lo, hi) = if j < SIDE { (-64, 191) } else { (-128, 127) };
                let delta = std::array::from_fn::<_, MODELS, _>(|i| {
                    let old = w[i] - prior[i];
                    let x = (moment[i] + diag * f64::from(old)) / (diag + penalty);
                    let next = (prior[i] + (x.round() as i32).clamp(-16, 16)).clamp(lo, hi);
                    next - w[i]
                });
                if delta != [0; MODELS] {
                    for (c, d) in w.iter_mut().zip(delta) {
                        *c += d;
                    }
                    changed = true;
                    for &(row, count) in column {
                        let e = &mut r[row as usize];
                        for (v, d) in e.iter_mut().zip(delta) {
                            *v -= f64::from(count * d);
                        }
                    }
                }
            }
            if !changed {
                break;
            }
            indices.reverse();
        }
        for i in 0..MODELS {
            let cost = |e: &[Work]| {
                e.iter()
                    .zip(&self.scale)
                    .map(|(r, s)| r[i] * r[i] * s)
                    .sum::<f64>()
            };
            let distance = output
                .iter()
                .zip(&self.coefficients)
                .map(|(a, b)| f64::from(a[i] - b[i]).powi(2))
                .sum::<f64>();
            assert!(cost(&r) + penalty * distance <= cost(errors) + 1e-6);
        }
        output
    }
}

fn main() {
    let mut args = env::args().skip(1);
    let mut input = Cursor::new(fs::read(args.next().unwrap()).unwrap());
    let profiles = fs::read(args.next().unwrap()).unwrap();
    let folder = args.next().unwrap();
    let jobs = args.next().unwrap().parse::<usize>().unwrap();
    assert_eq!(profiles.len(), MODELS * COLS);
    let coefficients = (0..COLS)
        .map(|j| {
            std::array::from_fn(|i| {
                let byte = profiles[i * COLS + j];
                if j < SIDE {
                    i32::from(byte) - 64
                } else {
                    i32::from(byte as i8)
                }
            })
        })
        .collect();
    let mut x = Design::new(coefficients);
    let mut counts = vec![0; COLS];
    let mut active = vec![];
    let rows = u32le(&mut input);
    for _ in 0..rows {
        let n = u32le(&mut input);
        assert!((128..=65536).contains(&n));
        let target = std::array::from_fn(|_| {
            let tokens = u32le(&mut input);
            assert!((1..=n).contains(&tokens));
            i32::try_from(tokens * 64).unwrap()
        });
        let mut text = vec![0; n as usize];
        input.read_exact(&mut text).unwrap();
        x.observe(&text, target, &mut counts, &mut active);
    }
    assert_eq!(input.position(), input.get_ref().len() as u64);
    assert_eq!(counts.iter().filter(|&&v| v != 0).count(), 0);
    eprintln!(
        "{} rows, {} nonzero entries",
        x.target.len(),
        x.columns.iter().map(Vec::len).sum::<usize>()
    );
    let residuals = x.initial();
    let raw: Vec<_> = residuals
        .iter()
        .flatten()
        .flat_map(|v| (*v as i32).to_le_bytes())
        .collect();
    fs::write(format!("{folder}/errors.bin"), raw).unwrap();
    let train = |name: &String| {
        let (mode, strength) = name.split_once('-').unwrap();
        assert!(["pair", "hash", "all"].contains(&mode));
        let w = x.fit(&residuals, mode, strength.parse::<f64>().unwrap());
        let mut bytes = Vec::with_capacity(profiles.len());
        for i in 0..MODELS {
            for (j, scores) in w.iter().enumerate() {
                let byte = if j < SIDE {
                    (scores[i] + 64) as u8
                } else {
                    (scores[i] as i8) as u8
                };
                bytes.push(byte);
            }
        }
        fs::write(format!("{folder}/{name}.bin"), bytes).unwrap();
        eprintln!("fit {name}");
    };
    for batch in args.collect::<Vec<_>>().chunks(jobs) {
        thread::scope(|s| {
            for name in batch {
                s.spawn(|| train(name));
            }
        });
    }
}
