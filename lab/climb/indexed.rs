//! Internal experiment. Included only in the ignored benchmark crate as
//! a child of v3. The normal library never includes the calibration files.
use super::{
    MASK48, MULT64, Profile, budget, finish64, offset, run_candidate, run_for_profile, unicode_run,
};

const TRIPLES: usize = 1 << 24;
const FOUR: usize = 1 << 20;
const SIX: usize = 1 << 21;

/// Borrow two competing sets of parameters for a single profile. Only
/// the first two slices are accessed by the two-lookup policy.
pub struct Indexed<'a> {
    profile: Profile,
    triples: &'a [u8; TRIPLES],
    conditioned: &'a [u8; TRIPLES],
    four: &'a [u8; FOUR],
    six: Option<&'a [[u8; 2]; SIX]>,
}

impl<'a> Indexed<'a> {
    pub fn new(
        profile: Profile,
        base: &'a [u8],
        residual: Option<&'a [u8]>,
        conditioned: &'a [u8],
    ) -> Self {
        let (triple, four) = base.split_at(TRIPLES);
        Self {
            profile,
            triples: triple.try_into().unwrap(),
            conditioned: conditioned.try_into().unwrap(),
            four: four.try_into().unwrap(),
            six: residual.map(|s| {
                assert_eq!(s.len(), 2 * SIX);
                s.as_chunks::<2>().0.try_into().unwrap()
            }),
        }
    }

    #[inline(always)]
    fn point<const DETAIL: bool>(&self, word: u64) -> i64 {
        let x = (word >> 8) as u32;
        let base = i64::from(self.triples[(x & 0xff_ffff) as usize]);
        let bucket = (x.wrapping_mul(0x9e37_79b9) >> 12) as usize;
        if DETAIL {
            let a = i64::from(self.four[bucket] as i8) * 2;
            let h = (word & MASK48).wrapping_mul(MULT64);
            let [tag, score] = self.six.unwrap()[(h >> 43) as usize];
            return base
                + a
                + if tag == (h >> 35) as u8 {
                    i64::from(score as i8)
                } else {
                    0
                };
        }
        // The low nibble of the preceding byte chooses a sub-bucket.
        // No second hash, tag test or dependent load on this path.
        base + i64::from(self.conditioned[(bucket << 4) | (word as usize & 15)] as i8)
    }

    #[inline(always)]
    fn section<const DETAIL: bool, const STEP: usize>(&self, mut b: &[u8]) -> i64 {
        let mut sum = 0;
        let mut points = 0;
        while b.len() >= 7 * STEP + 8 {
            for j in 0..8 {
                let i = STEP * j;
                sum += self.point::<DETAIL>(u64::from_le_bytes(b[i..i + 8].try_into().unwrap()));
            }
            points += 8;
            b = &b[8 * STEP..];
        }
        while let Some(a) = b.first_chunk::<8>() {
            sum += self.point::<DETAIL>(u64::from_le_bytes(*a));
            points += 1;
            b = &b[STEP..];
        }
        sum - 64 * points
    }

    #[inline(always)]
    fn edges<const DETAIL: bool>(&self, b: &[u8], body: usize) -> i64 {
        let rest = b.len() - body * 2;
        let (first, mut last) = if let Some(w) = b.first_chunk::<8>() {
            let tail = u64::from_le_bytes(*b.last_chunk::<8>().unwrap());
            (u64::from_le_bytes(*w), !(!tail >> (8 * (8 - rest))))
        } else {
            let mut pad = [255; 8];
            pad[..rest].copy_from_slice(b);
            let w = u64::from_le_bytes(pad);
            (w, w)
        };
        let mut sum = self.point::<DETAIL>((first << 16) | 65535) - 64;
        for _ in 1..rest.div_ceil(2) {
            sum += self.point::<DETAIL>(last) - 64;
            last = (last >> 16) | 0xffff_0000_0000_0000;
        }
        sum
    }

    // Run both alignments up to SHORT bytes. STRONG and DETAIL choose
    // which correction to use on short and longer inputs independently.
    // WIDTH and the budget are powers of two. Blocks include six bytes
    // of lookahead for the overlapping eight-byte loads.
    pub fn count<const SHORT: usize, const STRONG: bool, const DETAIL: bool, const WIDTH: usize>(
        &self,
        text: &str,
    ) -> u64 {
        const {
            assert!(SHORT <= 256 && matches!(WIDTH, 32 | 64));
        }
        let b = text.as_bytes();
        let n = b.len();
        if n == 0 {
            return 0;
        }
        let body = n.saturating_sub(6) / 2;
        let cap = budget(n);
        let take = cap / 2;
        if !b[0].is_ascii()
            && let Some(v) = unicode_run(text, self.profile, if body <= take { n } else { cap })
        {
            return v;
        }
        let run = run_candidate(b, self.profile);
        if body <= take {
            if let Some(r) = run.filter(|r| r.matches(b)) {
                return run_for_profile(r, self.profile, n);
            }
            if n <= SHORT {
                let mut pad = [255u8; 263];
                pad[2..n + 2].copy_from_slice(b);
                let sum = self.section::<STRONG, 1>(&pad[..n + 7]);
                return ((sum + 128) >> 7).clamp(1, n as i64) as u64;
            }
            return finish64(
                self.edges::<DETAIL>(b, body) + self.section::<DETAIL, 2>(b),
                n,
            );
        }
        let count = cap / WIDTH;
        let block = |j| {
            let pos = j * WIDTH + 2 * offset(body - take, j, count);
            &b[pos..pos + WIDTH + 6]
        };
        if let Some(r) = run.filter(|r| {
            r.matches(&b[..6]) && r.matches(&b[n - 7..]) && (0..count).all(|j| r.matches(block(j)))
        }) {
            return run_for_profile(r, self.profile, n);
        }
        let sum: i64 = (0..count)
            .map(|j| self.section::<DETAIL, 2>(block(j)))
            .sum();
        let total = i128::from(self.edges::<DETAIL>(b, body))
            + i128::from(sum) * body as i128 / take as i128;
        ((total + 32) >> 6).clamp(1, n as i128) as u64
    }
}
