//! Experimental streaming worker. Every base pair is scored. Each set bit
//! in the eight-pair mask also reads a correction. Phase is absolute.
use std::path::Path;

const SLOTS: usize = 65536;

#[derive(Clone, Copy)]
pub struct Tables<'a> {
    other: &'a [u8; SLOTS],
    selected: &'a [u8; SLOTS],
    extra: &'a [u8; SLOTS],
}

impl<'a> Tables<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        let (other, rest) = bytes.split_first_chunk().unwrap();
        let (selected, extra) = if rest.len() == SLOTS {
            (other, rest)
        } else {
            rest.split_first_chunk().unwrap()
        };
        Self {
            other,
            selected,
            extra: extra.try_into().unwrap(),
        }
    }

    #[inline(always)]
    fn correction(&self, w: u32) -> i64 {
        let h = w.wrapping_mul(0x9e37_79b9) >> 16;
        i64::from(self.extra[h as usize] as i8)
    }

    #[inline(always)]
    fn skip(&self, w: u64) -> i64 {
        i64::from(self.other[w as u16 as usize])
    }

    #[inline(always)]
    fn take(&self, w: u64) -> i64 {
        i64::from(self.selected[w as u16 as usize])
    }
}

#[derive(Clone, Copy)]
struct State<'a, const MASK: usize, const GAIN2: i64> {
    t: Tables<'a>,
    len: usize,
    units: i128,
    tail: [u8; 3],
}

fn suffix(prev: [u8; 3], b: &[u8]) -> [u8; 3] {
    match b {
        [.., a, b, c] => [*a, *b, *c],
        [a, b] => [prev[2], *a, *b],
        [a] => [prev[1], prev[2], *a],
        [] => prev,
    }
}

impl<'a, const P: usize, const G: i64> State<'a, P, G> {
    fn resume(t: Tables<'a>, text: &str, count: u64) -> Self {
        const { assert!(matches!(P, 0x77 | 0x55 | 0x11 | 0x01) && G >= 0 && G <= 16) }
        assert_eq!(text.is_empty(), count == 0);
        assert!(count <= text.len() as u64);
        Self {
            t,
            len: text.len(),
            units: i128::from(count) * 128,
            tail: suffix([255; 3], text.as_bytes()),
        }
    }

    #[inline(always)]
    fn point(&self, pair: usize, window: [u8; 4]) -> i64 {
        let w = u32::from_le_bytes(window);
        if P & (1 << (pair & 7)) != 0 {
            (self.t.take(w.into()) - 64) * 2 + self.t.correction(w) * G
        } else {
            (self.t.skip(w.into()) - 64) * 2
        }
    }

    // The first byte of this word is the left context of the selected
    // pair. It contains all four base addresses. Up to three possible
    // corrections fit at offsets 0, 2 and 4. The last pair is always bare.
    #[inline(always)]
    fn group(&self, word: u64, first: bool) -> (i64, i64) {
        let t = self.t;
        let mut base = t.skip(word >> 48);
        let mut delta = 0;
        if P != 1 || first {
            base += t.take(word);
            delta += t.correction(word as u32);
        } else {
            base += t.skip(word);
        }
        if P & 2 != 0 {
            base += t.take(word >> 16);
            delta += t.correction((word >> 16) as u32);
        } else {
            base += t.skip(word >> 16);
        }
        if P & 4 != 0 {
            base += t.take(word >> 32);
            delta += t.correction((word >> 32) as u32);
        } else {
            base += t.skip(word >> 32);
        }
        (base, delta)
    }

    #[inline(always)]
    fn block<const N: usize>(&self, b: &[u8]) -> i64 {
        let mut base = 0;
        let mut delta = 0;
        for j in 0..N {
            let word = u64::from_le_bytes(b[j * 8..j * 8 + 8].try_into().unwrap());
            let (p, d) = self.group(word, j % 2 == 0);
            base += p;
            delta += d;
        }
        (base - (N as i64) * 256) * 2 + G * delta
    }

    fn change(&self, added: &[u8]) -> i64 {
        // This private binary accepts only bounded benchmark cases.
        assert!(!added.is_empty() && added.len() <= (1 << 30));
        let [a, b, c] = self.tail;
        let mut total = 0;
        let mut at = self.len % 2;
        if self.len != 0 {
            let pair = (self.len - 1) / 2;
            total = if at == 0 {
                self.point(pair, [a, b, c, added[0]]) - self.point(pair, [a, b, c, 255])
            } else {
                let next = added.get(1).copied().unwrap_or(255);
                self.point(pair, [b, c, added[0], next]) - self.point(pair, [b, c, 255, 255])
            };
        }
        let one = |j: usize| {
            let left = if j == 0 { c } else { added[j - 1] };
            let next = |k| added.get(j + k).copied().unwrap_or(255);
            self.point((self.len + j) / 2, [left, added[j], next(1), next(2)])
        };
        // Reach a selected site whose complete four-pair group is in
        // the new bytes. Keep absolute phase across arbitrary writes.
        let align = match P {
            0x55 => 2,
            0x01 => 8,
            _ => 4,
        };
        while at < added.len() && (at == 0 || !((self.len + at) / 2).is_multiple_of(align)) {
            total += one(at);
            at += 2;
        }
        if at < added.len() {
            let mut rest = &added[at - 1..];
            while rest.len() >= 64 {
                total += self.block::<8>(&rest[..64]);
                rest = &rest[64..];
            }
            while rest.len() >= 16 {
                total += self.block::<2>(&rest[..16]);
                rest = &rest[16..];
            }
            at = added.len() - rest.len() + 1;
            while at < added.len() {
                total += one(at);
                at += 2;
            }
        }
        total
    }

    fn push(&mut self, text: &str) -> u64 {
        if !text.is_empty() {
            let end = self.len.checked_add(text.len()).unwrap();
            self.units += i128::from(self.change(text.as_bytes()));
            self.tail = suffix(self.tail, text.as_bytes());
            self.len = end;
        }
        if self.len == 0 {
            0
        } else {
            ((self.units + 64) >> 7).clamp(1, self.len as i128) as u64
        }
    }
}

pub fn replay<const P: usize, const G: i64>(run: &super::Replay, pack: &Path, known_prefix: bool) {
    let raw = std::fs::read(pack).unwrap();
    let tables = Tables::new(&raw);
    run.serve(
        || State::<P, G>::resume(tables, "", 0),
        |s, _, chunk, known| {
            if known_prefix && let Some(seed) = known {
                *s = State::resume(tables, chunk, seed);
                seed
            } else {
                s.push(chunk)
            }
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    fn reference<const P: usize, const G: i64>(t: Tables<'_>, b: &[u8]) -> i128 {
        let byte = |i| b.get(i).copied().unwrap_or(255);
        let mut sum = 0;
        for center in (0..b.len()).step_by(2) {
            let w = u32::from_le_bytes([
                byte(center.wrapping_sub(1)),
                b[center],
                byte(center + 1),
                byte(center + 2),
            ]);
            let slot = w as u16 as usize;
            let selected = P >> ((center / 2) % 8) & 1 == 1;
            let base = if selected {
                t.selected[slot]
            } else {
                t.other[slot]
            };
            sum += 2 * (i128::from(base) - 64);
            if selected {
                let h = w.wrapping_mul(0x9e37_79b9) >> 16;
                sum += i128::from(G) * i128::from(t.extra[h as usize] as i8);
            }
        }
        sum
    }
    fn check<const P: usize, const G: i64>(t: Tables<'_>, text: &str) {
        let score = |b| reference::<P, G>(t, b);
        let expected = score(text.as_bytes());
        let mut s = State::<P, G>::resume(t, "", 0);
        for (i, _) in text.char_indices().chain([(text.len(), '\0')]) {
            let (first, last) = text.split_at(i);
            assert_eq!(s.units, score(first.as_bytes()));
            let mut copy = s;
            let n = copy.push(last);
            assert_eq!(n, copy.push(""));
            assert_eq!(copy.units, expected);
            let seed = i.div_ceil(3) as u64;
            let mut anchored = State::<P, G>::resume(t, first, seed);
            anchored.push(last);
            assert_eq!(anchored.units, i128::from(seed) * 128 + expected - s.units);
            if let Some(c) = last.chars().next() {
                s.push(&last[..c.len_utf8()]);
            }
        }
    }
    #[test]
    fn every_cut_and_phase() {
        let mut x = 53u32;
        let raw: Vec<_> = (0..(3 * SLOTS))
            .map(|_| {
                x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (x >> 24) as u8
            })
            .collect();
        for b in [&raw[..2 * SLOTS], &raw[..]] {
            let t = Tables::new(b);
            for text in ["xyzABTQ".repeat(41), "a⚙️ 你好.हिंदी\n !\0😂".repeat(13)]
            {
                check::<0x77, 2>(t, &text);
                check::<0x55, 3>(t, &text);
                check::<0x55, 4>(t, &text);
                check::<0x11, 6>(t, &text);
                check::<0x11, 8>(t, &text);
                check::<0x01, 12>(t, &text);
            }
        }
    }
}
