//! Identical in-memory inputs and timing loop in both executable builds.
use std::{
    hint::black_box,
    time::{Duration, Instant},
};

const BLOCK: &str = "Please compare the two approaches, including failure cases and examples.\n\
The summer timetable covers the morning departure, evening return and two extra services.\n\
fn lookup(id: u32) -> Option<&'static str> { items.get(id as usize).copied() }\n\
{\"id\":873223,\"flags\":[true,false],\"path\":\"/mnt/input/response-8.txt\"}\n\
The gateway reported a duplicate record. Retry the task once and report its status.\n\
2025-08-09T04:09:21Z INFO duration_ms=123 GET /v3/records/90219?format=json\n";

const MULTILINGUAL: &str = "The train leaves at 8:45. 次の駅で乗り換えてください。\n\
分析这个文件里的错误，然后提出两个可行的方案。\n\
请勿重复处理已经完成的项目。 문화 예술 축제는 금요일에 시작됩니다.\n\
Expliquez le problème. ما هي خطوات إعداد هذا التقرير؟ ✨\n\
Разбейте текст на короткие абзацы. कृपया संक्षेप में उत्तर दें।\n";

pub fn inputs() -> impl Iterator<Item = (&'static str, Vec<String>)> {
    [("ascii", BLOCK), ("mixed", MULTILINGUAL)]
        .into_iter()
        .flat_map(|(kind, block)| {
            [64, 256, 1024, 4096, 16384, 65536, 1048576]
                .into_iter()
                .map(move |size| {
                    let copies = (2usize.pow(21) / size).clamp(2, 64);
                    let mut docs = Vec::new();
                    let base = block.repeat(size / block.len() + 2);
                    for i in 0..copies {
                        let start = base.ceil_char_boundary((i * 97) % block.len());
                        let end = base.floor_char_boundary(start + size);
                        let mut doc = base[start..end].to_string();
                        while doc.len() < size {
                            doc.push(' ');
                        }
                        docs.push(doc);
                    }
                    (kind, docs)
                })
        })
        .chain(std::env::args_os().nth(1).map(|path| {
            // Optional private corpus of length-prefixed raw UTF-8 strings.
            let buffer = std::fs::read(path).expect("benchmark corpus");
            let mut remaining = buffer.as_slice();
            let mut docs = Vec::new();
            while !remaining.is_empty() {
                let (header, rest) = remaining.split_first_chunk::<4>().expect("record length");
                let (text, next) = rest.split_at(u32::from_le_bytes(*header) as usize);
                docs.push(std::str::from_utf8(text).expect("valid UTF-8").to_owned());
                remaining = next;
            }
            assert!(!docs.is_empty());
            ("english", docs)
        }))
}

fn time(docs: &[String], iterations: u64, f: &mut impl FnMut(&str) -> u64) -> Duration {
    let start = Instant::now();
    let mut i = 0;
    for _ in 0..iterations {
        black_box(f(black_box(docs[i].as_str())));
        i = (i + 1) & (docs.len() - 1);
    }
    start.elapsed()
}

pub fn bench(kind: &str, label: &str, docs: &[String], mut f: impl FnMut(&str) -> u64) {
    if kind == "english" {
        // The Node benchmark uses the same texts in the same order.
        let mut pass = || {
            let start = Instant::now();
            for text in docs {
                black_box(f(black_box(text.as_str())));
            }
            start.elapsed().as_secs_f64() * 1e9 / docs.len() as f64
        };
        for _ in 0..3 {
            pass();
        }
        let mut ns = [0.0; 11];
        for sample in &mut ns {
            *sample = pass();
        }
        ns.sort_by(f64::total_cmp);
        println!("{kind}\tvariable\t{label}\t{:.2}\t{:.2}", ns[5], ns[9]);
        return;
    }
    assert!(docs.len().is_power_of_two());
    let mut iters = 1;
    loop {
        let elapsed = time(docs, iters, &mut f);
        if elapsed >= Duration::from_millis(3) {
            break;
        }
        iters *= 2;
    }
    let mut ns: Vec<_> = (0..11)
        .map(|_| time(docs, iters, &mut f).as_secs_f64() * 1e9 / iters as f64)
        .collect();
    ns.sort_by(f64::total_cmp);
    println!(
        "{kind}\t{}\t{}\t{:.2}\t{:.2}",
        docs[0].len(),
        label,
        ns[5],
        ns[9]
    );
}
