// Appended to the original design builder and integer optimizer by family_fit.py.
// The column lists are immutable after construction and shared by every worker.
use std::{
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};

fn prepare(file: PathBuf) -> Design {
    let mut input = Cursor::new(fs::read(file).unwrap());
    let mut x = Design::new(vec![[0]; COLS]);
    let mut counts = vec![0; COLS];
    let mut active = vec![];
    let rows = u32le(&mut input);
    assert_eq!(rows, 130_706);
    for _ in 0..rows {
        let n = u32le(&mut input);
        assert!((128..=65536).contains(&n));
        // Never change a weight when a sixth (or later) encoder is added.
        let mean = (0..5).map(|_| u32le(&mut input)).sum::<u32>() as f64 / 5.0;
        let mut text = vec![0; n as usize];
        input.read_exact(&mut text).unwrap();
        x.observe(&text, [0], &mut counts, &mut active);
        let j = x.scale.len() - 2;
        let w = x.scale[j];
        let relative = (0.25 / (w * mean.max(128.0))).clamp(0.25, 4.0);
        x.scale[j..].fill(w * relative.powi(4).clamp(0.0625, 12.0));
    }
    assert_eq!(input.position(), input.get_ref().len() as u64);
    assert!(counts.iter().all(|v| *v == 0));
    x
}

fn fit_one(shared: &Design, dir: &Path, i: u8) {
    let mut data = fs::read(dir.join(format!("original-{i}.tlp"))).unwrap();
    assert_eq!(data.len(), 8 + COLS);
    assert_eq!(&data[..8], &[b'P', 16, 0, 16, i, 0, 0, 0]);
    let coefficients = data[8..]
        .iter()
        .enumerate()
        .map(|(j, &x)| {
            [if j < SIDE {
                i32::from(x) - 64
            } else {
                i32::from(x as i8)
            }]
        })
        .collect();
    let labels = fs::read(dir.join(format!("counts-{i}.bin"))).unwrap();
    assert_eq!(labels.len(), 2 * shared.target.len());
    let mut target = Vec::with_capacity(shared.target.len());
    for word in labels.chunks_exact(4) {
        let n = u32::from_le_bytes(word.try_into().unwrap());
        assert!((1..=65536).contains(&n));
        target.extend([[64 * n as i32]; 2]);
    }
    let x = Design {
        columns: shared.columns.clone(),
        coefficients,
        target,
        scale: shared.scale.clone(),
    };
    let result = x.fit(&x.initial(), "all", 1.);
    for (j, [v]) in result.into_iter().enumerate() {
        data[j + 8] = if j < SIDE {
            u8::try_from(v + 64).unwrap()
        } else {
            i8::try_from(v).unwrap() as u8
        };
    }
    fs::write(dir.join(format!("all4-1-{i}.tlp")), data).unwrap();
}

fn main() {
    let mut args = env::args_os().skip(1);
    let file = PathBuf::from(args.next().unwrap());
    let root = PathBuf::from(args.next().unwrap());
    let jobs: usize = args.next().unwrap().to_str().unwrap().parse().unwrap();
    let profiles: Vec<u8> = args.map(|s| s.to_str().unwrap().parse().unwrap()).collect();
    assert!(jobs > 0 && !profiles.is_empty());
    let shared = prepare(file);
    let next = AtomicUsize::new(0);
    thread::scope(|scope| {
        for _ in 0..jobs.min(profiles.len()) {
            scope.spawn(|| {
                while let Some(&i) = profiles.get(next.fetch_add(1, Ordering::Relaxed)) {
                    fit_one(&shared, &root, i);
                }
            });
        }
    });
}
