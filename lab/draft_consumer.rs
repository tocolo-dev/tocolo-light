//! Regression check against the frozen worker, using only the private crate API.
#![forbid(unsafe_code)]
use std::io::{self, Read};
use tocolo_light_preview::{Draft, Estimator, FAMILY, Mode, Slot};

fn number(source: &mut impl Read) -> usize {
    let mut word = [0; 4];
    source.read_exact(&mut word).unwrap();
    u32::from_le_bytes(word) as usize
}

fn verify<'m, const W: usize>(
    row: &[String; 6],
    want: &[u64; 6],
    prepare: impl for<'s> Fn(&'s str) -> Draft<'m, 's, W>,
) {
    let [before, base, append, after, front, middle] = row;
    let draft = prepare(base);
    let end = base.len();
    let mid = base.char_indices().nth(base.chars().count() / 2).unwrap().0;
    let c = &append[end..];
    assert_eq!(c.chars().count(), 1);
    assert_eq!(draft.tokens(), want[1]);
    for (i, at, text) in [(2, end, append), (4, 0, front), (5, mid, middle)] {
        assert_eq!(draft.preview(at..at, c), Some(want[i]));
        let slot: Slot<'_, W> = draft.slot(at..at).unwrap();
        assert_eq!(slot.tokens(c), Some(want[i]));
        assert_eq!(prepare(text).preview(at..at + c.len(), ""), Some(want[1]));
    }
    assert_eq!(draft.preview(before.len()..end, ""), Some(want[0]));
    assert_eq!(draft.preview(end..end, &after[end..]), Some(want[3]));
    assert_eq!(draft.preview(0..end, after), Some(want[3]));
}

fn main() {
    let model = std::env::args().nth(1).unwrap();
    let counter = Estimator::new(&model).unwrap();
    assert_eq!(counter.family().name(), FAMILY);
    assert!(Estimator::new("unknown-placeholder").is_err());
    let mut source = io::BufReader::new(io::stdin().lock());
    let count = number(&mut source);
    assert!(count > 0);
    for _ in 0..count {
        let mut want = [[0; 6]; 2];
        let mut row: [String; 6] = std::array::from_fn(|_| String::new());
        for (k, t) in row.iter_mut().enumerate() {
            let mut b = vec![0; number(&mut source)];
            source.read_exact(&mut b).unwrap();
            *t = String::from_utf8(b).unwrap();
            for mode in [Mode::Fast, Mode::Balanced] {
                assert_eq!(counter.tokens(t, mode), number(&mut source) as u64);
            }
            assert_eq!(counter.selective_tokens(t), number(&mut source) as u64);
            for (i, (estimate, mode)) in [
                (counter.estimate_steady(t), "steady"),
                (counter.estimate_steady_fast(t), "steady-fast"),
            ]
            .into_iter()
            .enumerate()
            {
                want[i][k] = number(&mut source) as u64;
                assert_eq!(estimate.tokens, want[i][k]);
                assert_eq!(estimate.family.name(), FAMILY);
                assert_eq!(estimate.quality, "estimate");
                assert_eq!(estimate.method, format!("light-revised-machine-{mode}"));
                assert_eq!(estimate.mode, mode);
                assert_eq!(estimate.total_bytes, t.len());
                assert_eq!(estimate.sampled_bytes, t.len());
                assert!(!estimate.sampled());
            }
        }
        verify(&row, &want[0], |t| counter.draft(t));
        verify(&row, &want[1], |t| counter.draft_fast(t));
    }
    assert_eq!(source.read(&mut [0]).unwrap(), 0);
    println!("{FAMILY} {count}");
}
