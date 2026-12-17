//! Synthetic probes and calibration features. Only the lab links to Tocolo.
use std::{
    fs,
    io::{self, Write},
    path::Path,
};
use tocolo::Counter;
use tocolo_light::v2::han::{BITS, FIRST, Rates, SLOTS, SYMBOLS};

// Hold the same two numeric neighbors around each codepoint or pair.
// This gives any leading space or sentence boundary a consistent cost.
fn price(c: &Counter, bytes: &[u8], right: Option<&[u8]>) -> usize {
    let mut buf = *b"3......7";
    buf[1..4].copy_from_slice(bytes);
    let n = if let Some(next) = right {
        buf[4..7].copy_from_slice(next);
        8
    } else {
        buf[4] = b'7';
        5
    };
    c.text_tokens(std::str::from_utf8(&buf[..n]).unwrap())
        .unwrap() as usize
}

pub fn probe(dir: &Path, c: &Counter) {
    let common = fs::read(dir.join("ranks.bin")).unwrap();
    assert_eq!(common.len(), (SLOTS - 1) * 2);
    let mut ranks = [0u16; SYMBOLS];
    let mut keys = Vec::with_capacity(SLOTS - 1);
    for (k, &row) in common.as_chunks::<2>().0.iter().enumerate() {
        let cp = u16::from_le_bytes(row) as usize;
        let slot = &mut ranks[cp - FIRST];
        assert_eq!(*slot, 0);
        *slot = (k + 1) as u16;
        keys.push(cp - FIRST);
    }
    let points: Vec<[u8; 3]> = (FIRST..FIRST + SYMBOLS)
        .map(|cp| {
            let mut bytes = [0; 3];
            char::from_u32(cp as u32).unwrap().encode_utf8(&mut bytes);
            bytes
        })
        .collect();
    let singles: Vec<usize> = points.iter().map(|bytes| price(c, bytes, None)).collect();
    let low = *singles.iter().min().unwrap();
    let guard = low.checked_sub(1).unwrap();
    let mut data = Vec::with_capacity(SYMBOLS * 2 + BITS);
    for (&single, r) in singles.iter().zip(ranks) {
        assert!(single - low <= 15);
        data.extend_from_slice(&(((single - low) as u16) << 12 | r).to_le_bytes());
    }
    data.resize(SYMBOLS * 2 + BITS, 0);
    let mut count = [0usize; 4];
    for &a in &keys {
        let first = usize::from(ranks[a]) * SLOTS;
        for &b in &keys {
            let joint = price(c, &points[a], Some(&points[b]));
            let total = singles[a] + singles[b] - guard;
            if joint < total {
                let p = first + usize::from(ranks[b]);
                data[SYMBOLS * 2 + p / 8] |= 1 << (p & 7);
            }
            let level = if joint > total {
                3
            } else {
                (total - joint).min(2)
            };
            count[level] += 1;
        }
    }
    assert_eq!(count.iter().sum::<usize>(), (SLOTS - 1).pow(2));
    eprintln!(
        "neighbors={guard} equal={} save_one={} save_more={} cost_more={}",
        count[0], count[1], count[2], count[3]
    );
    io::stdout().lock().write_all(&data).unwrap();
}

pub fn features(dir: &Path, rates: Rates<'_>) {
    let texts: Vec<String> =
        serde_json::from_slice(&fs::read(dir.join("training.json")).unwrap()).unwrap();
    let mut result = io::BufWriter::new(io::stdout().lock());
    for (j, s) in texts.iter().enumerate() {
        assert!(s.len() <= 4096);
        if let Some(sample) = rates.sample::<true, 4096>(s) {
            let plain = rates.sample::<false, 4096>(s).unwrap();
            let mut expected = sample;
            expected.features[2..5].fill(0);
            assert_eq!(plain, expected);
            assert_eq!(sample.bytes, s.len());
            result.write_all(&(j as u32).to_le_bytes()).unwrap();
            for x in sample.features {
                result.write_all(&x.to_le_bytes()).unwrap();
            }
        }
    }
    result.flush().unwrap();
}
