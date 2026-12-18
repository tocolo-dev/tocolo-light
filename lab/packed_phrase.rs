//! Compute only the maximum saving for four-scalar matches. Compare a
//! direct recurrence to an equivalent shortcut indexed by the last pair.
use super::{DIM, FIRST, MASK, Q, Trial, han, kana, mark, probe, split};

/// Number of character prices, set up by the caller before timing.
pub const CHARS: usize = 1 << 16;
const SLOTS: usize = 1 << 17;
const TAG: u64 = 32767;
const SUFFIX: u64 = (1 << 30) - 1;
const MULTIPLE: u64 = 1 << 54;
const COLLISION: u64 = 1 << 55;
const KANA: u64 = 1 << 16;
const OTHER: usize = 0xfffd;

/// Shared character data and one precomputed entry per hash slot.
pub struct Packed<'a> {
    original: &'a Trial<'a>,
    slots: &'a [[u8; 8]; SLOTS],
    chars: &'a [u64; CHARS],
    savings: i64,
    start: i64,
    bias: i64,
}

#[inline]
fn category(c: char) -> usize {
    match c {
        'a'..='z' | 'A'..='Z' => 6,
        '0'..='9' => 7,
        ' ' | '\n' | '\r' | '\t' => 8,
        '\0'..='\x7f' => 9,
        '\u{3000}'..='\u{303f}' | '\u{ff01}'..='\u{ff60}' => 10,
        _ => 11,
    }
}

impl<'a> Packed<'a> {
    /// Fold the single-character terms. The low bits identify a Han
    /// character, its rank for pair scoring, or a kana rejection.
    pub fn new(
        original: &'a Trial<'a>,
        slots: &'a [u8],
        coeff: &[u8],
        chars: &'a mut [u64; CHARS],
    ) -> Self {
        assert_eq!(slots.len(), SLOTS * 8);
        assert_eq!(coeff.len(), (DIM + 1) * 2);
        let mut w = [0i32; DIM + 1];
        for (price, raw) in w.iter_mut().zip(coeff.as_chunks::<2>().0) {
            *price = i32::from(i16::from_le_bytes(*raw));
        }
        for (index, entry) in chars.iter_mut().enumerate() {
            let c = char::from_u32(index as u32).unwrap_or(char::REPLACEMENT_CHARACTER);
            let (flags, cost) = if han(c) {
                let p = u16::from_le_bytes(original.book.rates.singles[index - FIRST]);
                (
                    (index - FIRST + 1) as u64 | (1 << 15) | (u64::from(p & 4095) << 17),
                    w[0] + w[1] * i32::from(p >> 12),
                )
            } else {
                let adjustment = mark(c).map_or(0, |p| i32::from(original.book.marks[p] as i8));
                (
                    u64::from(kana(c)) * KANA,
                    w[category(c)] + w[15] * adjustment,
                )
            };
            *entry = ((cost as u64) << 32) | flags;
        }
        Self {
            original,
            slots: slots.as_chunks::<8>().0.try_into().unwrap(),
            chars,
            savings: w[3].into(),
            start: w[5].into(),
            bias: w[DIM].into(),
        }
    }

    #[inline(always)]
    fn full(&self, key: u64, pair: usize, h: &[i32; 4]) -> i32 {
        let b = &self.original.book;
        let hit = i32::from(b.rates.pairs[pair >> 3] >> (pair & 7) & 1);
        h[0].max(h[1] + hit.max(b.reward::<2>(key)))
            .max(h[2] + b.reward::<3>(key))
            .max(h[3] + b.reward::<4>(key))
    }

    #[inline(always)]
    fn indexed(&self, key: u64, pair: usize, h: &[i32; 4]) -> i32 {
        // The odd multiplier permutes all 32-bit values. Slot and tag
        // supply every bit of the result, so an alias cannot pass.
        let hash = ((key & SUFFIX) as u32).wrapping_mul(0x9e37_79b9);
        let slot = u64::from_le_bytes(self.slots[(hash >> 15) as usize]);
        if (slot ^ u64::from(hash)) & TAG != 0 {
            if slot & COLLISION != 0 {
                return self.full(key, pair, h);
            }
            return h[0];
        }
        if slot & MULTIPLE != 0 {
            return self.full(key, pair, h);
        }
        let best = h[0].max(h[1] + ((slot >> 15) & 15) as i32);
        let amount = ((slot >> 49) & 15) as i32;
        if amount == 0 {
            return best;
        }
        let long = (slot >> 53) & 1;
        let mask = if long == 0 { TAG } else { SUFFIX };
        if (slot >> 19) & SUFFIX == (key >> 30) & mask {
            best.max(h[2 + long as usize] + amount)
        } else {
            best
        }
    }

    fn run<const INDEX: bool, const WHOLE: bool>(&self, s: &str) -> Option<u64> {
        let mut cost = self.bias;
        let mut history = [0; 4];
        let mut last = 0u64;
        let mut key = 0;
        let mut han_count = 0usize;
        let mut starts = 0usize;
        let mut prior = 0xffff_ffff;
        let mut run = 0;
        let mut chars = s.chars();
        while let Some(c) = chars.next() {
            let code = c as u32;
            let item = *self.chars.get(code as usize).unwrap_or(&self.chars[OTHER]);
            if item & KANA != 0 {
                return None;
            }
            let flag = (item >> 15) as usize & 1;
            han_count += flag;
            if WHOLE {
                run = if code == prior { run + 1 } else { 1 };
                prior = code;
                if run == 4 {
                    // No reason to finish the expensive pass when the text
                    // needs separate pieces. Preserve kana and count rules.
                    for x in chars {
                        if kana(x) {
                            return None;
                        }
                        han_count += usize::from(han(x));
                    }
                    if han_count < 2 {
                        return None;
                    }
                    let fallback = |p: &str| self.original.old.policy.dense(p);
                    return Some(split(
                        s,
                        |p| {
                            if p.len() < 6 {
                                return fallback(p);
                            }
                            self.run::<INDEX, false>(p).unwrap_or_else(|| fallback(p))
                        },
                        fallback,
                    ));
                }
            }
            cost += (item as i64) >> 32;
            starts += flag & !((last >> 15) as usize);
            key = ((key << 15) | (item & TAG)) & MASK;
            let pair = (((last >> 17) & 4095) << 12) | ((item >> 17) & 4095);
            last = item;
            let best = if INDEX {
                self.indexed(key, pair as usize, &history)
            } else {
                self.full(key, pair as usize, &history)
            };
            history = [best, history[0], history[1], history[2]];
        }
        if han_count < 2 || 4 * han_count < s.len() {
            return None;
        }
        cost += self.start * starts as i64 + self.savings * i64::from(history[0]);
        Some(((cost + Q / 2) >> 12).clamp(1, s.len() as i64) as u64)
    }

    /// The index and direct forms must agree on every input.
    pub fn tokens<const INDEX: bool, const CAP: usize>(&self, s: &str) -> u64 {
        const {
            assert!(matches!(CAP, 128 | 512 | 4096));
        }
        if s.len() <= CAP
            && probe(s)
            && let Some(value) = self.run::<INDEX, true>(s)
        {
            return value;
        }
        self.original.old.adaptive(s)
    }

    /// Spend extra work only on short candidates. Keep plain Selective
    /// on a rejected probe, on a rejected scan and above the limit.
    pub fn brief<const CAP: usize>(&self, s: &str) -> u64 {
        const {
            assert!(matches!(CAP, 128 | 512));
        }
        if s.len() <= CAP
            && probe(s)
            && let Some(value) = self.run::<false, true>(s)
        {
            return value;
        }
        self.original.old.policy.selective(s)
    }
}
