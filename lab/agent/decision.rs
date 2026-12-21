//! A yes/no preview after a previously counted raw request.
#![forbid(unsafe_code)]
use light::v3::{Estimator, experimental::Pair128};
use std::{
    env, fs,
    hint::black_box,
    io::{self, BufRead, Write},
    path::Path,
    time::Instant,
};
use tocolo::{Counter, Options};

type Session = (Vec<String>, Vec<u64>);

#[derive(Clone, Copy)]
struct Turn<'a> {
    history: usize,
    prefix: &'a str,
    added: &'a str,
    full: &'a str,
    previous: u64,
    cap: u64,
}

// Keep the low bit for the decision. Each extra bit records work done.
const LIGHT: u8 = 2;
const FULL: u8 = 4;
const ADD: u8 = 8;

impl Turn<'_> {
    fn room(self) -> u64 {
        self.cap - self.previous
    }
    fn bytes_fit(self, scale: u64) -> bool {
        self.added.len() as u64 <= self.room() * scale
    }
    fn fits(self, exact: &Counter) -> u8 {
        FULL | u8::from(exact.fits(self.full, self.cap).unwrap())
    }
    fn additive(self, exact: &Counter) -> u8 {
        ADD | u8::from(exact.fits(self.added, self.room()).unwrap())
    }
    fn preview(self, table: Pair128<'_>, reserve: bool) -> bool {
        let mut state = table.resume(self.prefix, self.previous).unwrap();
        let predicted = state.push(self.added).unwrap();
        if reserve {
            10 * predicted <= 10 * self.previous + 9 * self.room()
        } else {
            predicted <= self.cap
        }
    }
    fn screen(self, c: &Counter, table: Pair128<'_>, reserve: bool, additive: bool) -> u8 {
        LIGHT
            | if self.preview(table, reserve) {
                1
            } else if additive {
                self.additive(c)
            } else {
                self.fits(c)
            }
    }
}

struct Input<'a> {
    prefixes: Vec<&'a str>,
    turns: Vec<Turn<'a>>,
    setup: u128,
}

impl Input<'_> {
    fn serve<T>(&self, init: impl Fn(&str) -> (T, u64), check: impl Fn(&mut T, Turn<'_>) -> u8) {
        let mut states = Vec::with_capacity(self.prefixes.len());
        let mut initial = vec![0; self.prefixes.len()];
        let mut output = vec![0; self.turns.len()];
        println!("{}", self.turns.len());
        io::stdout().flush().unwrap();
        for command in io::stdin().lock().lines() {
            match command.unwrap().as_str() {
                "seed 1" => {
                    assert!(states.is_empty());
                    let start = Instant::now();
                    for (history, answer) in self.prefixes.iter().zip(&mut initial) {
                        let (state, count) = init(black_box(history));
                        states.push(state);
                        *answer = black_box(count);
                    }
                    black_box(&states);
                    println!("{}", start.elapsed().as_nanos());
                }
                "advance 1" => {
                    assert_eq!(states.len(), self.prefixes.len());
                    let start = Instant::now();
                    for (&turn, answer) in self.turns.iter().zip(&mut output) {
                        *answer = black_box(check(&mut states[turn.history], black_box(turn)));
                    }
                    black_box(&states);
                    println!("{}", start.elapsed().as_nanos());
                }
                "initial 0" => println!("{}", serde_json::to_string(&initial).unwrap()),
                "values 0" => println!("{}", serde_json::to_string(&output).unwrap()),
                "noop 0" => println!("0"),
                "setup 0" => println!("{}", self.setup),
                _ => panic!("unknown measurement"),
            }
            io::stdout().flush().unwrap();
        }
    }

    fn independent(&self, test: impl Fn(Turn<'_>) -> u8) {
        self.serve(|_| ((), 0), |_, x| test(x))
    }
}

fn main() {
    let mut args = env::args().skip(1);
    let key = args.next().unwrap();
    let (name, model) = key.split_once(':').unwrap();
    let source = args.next().unwrap();
    let assets = Path::new(&env::var_os("TOCOLO_LIGHT_DATA").unwrap()).join("target/assets");
    rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build_global()
        .unwrap();
    assert_eq!(rayon::broadcast(|ctx| ctx.index()).len(), 4);
    let start = Instant::now();
    let c = Counter::new(
        model,
        Options {
            cache: Some(&assets),
            exact_text: true,
        },
    )
    .unwrap();
    assert_eq!(c.text_quality().to_string(), "exact");
    let raw = args.next().map(|path| fs::read(path).unwrap());
    let pack = raw.as_deref().map(|bytes| {
        let table = Pair128::from_weights(bytes).unwrap();
        assert_eq!(table.profile(), Estimator::new(model).unwrap().profile());
        table
    });
    let setup = start.elapsed().as_nanos();
    let (cap, sessions): (u64, Vec<Session>) =
        serde_json::from_slice(&fs::read(source).unwrap()).unwrap();
    assert!((1..=131072).contains(&cap));
    let texts: Vec<_> = sessions.iter().map(|(row, _)| row.concat()).collect();
    let prefixes: Vec<_> = sessions.iter().map(|(row, _)| row[0].as_str()).collect();
    let mut ends: Vec<usize> = prefixes.iter().map(|s| s.len()).collect();
    let mut turns = Vec::new();
    for step in 0..sessions.iter().map(|(_, v)| v.len()).max().unwrap() {
        for (history, (row, counts)) in sessions.iter().enumerate() {
            assert_eq!(counts.len() + 1, row.len());
            if step >= counts.len() {
                continue;
            }
            let previous = counts[step];
            assert!(previous <= cap);
            let begin = ends[history];
            let end = begin + row[step + 1].len();
            ends[history] = end;
            let full = &texts[history][..end];
            let (prefix, added) = full.split_at(begin);
            turns.push(Turn {
                history,
                prefix,
                added,
                full,
                previous,
                cap,
            });
        }
    }
    let data = Input {
        prefixes,
        turns,
        setup,
    };
    match name {
        "fits" => data.independent(|t| t.fits(&c)),
        "stream" => data.serve(
            |text| {
                let mut s = c.stream();
                let count = s.push(text).unwrap();
                (s, count)
            },
            |s, t| u8::from(s.push(t.added).unwrap() <= t.cap),
        ),
        "bytes" => data.independent(|t| if t.bytes_fit(1) { 1 } else { t.fits(&c) }),
        "half" => data.independent(|t| if t.bytes_fit(2) { 1 } else { t.fits(&c) }),
        "quarter" => data.independent(|t| if t.bytes_fit(4) { 1 } else { t.fits(&c) }),
        "fresh" => data.independent(|t| t.screen(&c, pack.unwrap(), false, false)),
        "reserve10" => data.independent(|t| t.screen(&c, pack.unwrap(), true, false)),
        "combined" => data.independent(|t| {
            if t.bytes_fit(1) {
                1
            } else {
                t.screen(&c, pack.unwrap(), true, false)
            }
        }),
        "add" => data.independent(|t| t.additive(&c)),
        "bytes_add" => data.independent(|t| if t.bytes_fit(1) { 1 } else { t.additive(&c) }),
        "combined_add" => data.independent(|t| {
            if t.bytes_fit(1) {
                1
            } else {
                t.screen(&c, pack.unwrap(), true, true)
            }
        }),
        _ => panic!("unknown policy"),
    }
}
