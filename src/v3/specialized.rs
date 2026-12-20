//! Precompute the contribution of a single profile for hot one-shot counting.
//! The expanded data lives in caller-owned memory. No serialized format or
//! additional profile weights are needed.
use super::{
    FOUR_TAGS, FamTables, MASK48, MULT64, Mode, Profile, S4, S6, SIX, budget, finish64, offset,
    phase, run_candidate, run_for_profile, unicode_run,
};

const TRIPLES: usize = 1 << 24;
const WIDTH: usize = 64;
const SHORT: usize = 128;
const CHOICE: [usize; 128] = {
    let mut out = [0; 128];
    let mut j = 0;
    while j < out.len() {
        out[j] = phase(0x10_0000 + j as u32) as usize & 1;
        j += 1;
    }
    out
};

/// Scoring method for a specialized per-profile table.
pub const SPECIALIZED_METHOD: &str = "tocolo-light-v3-specialized";

/// Expand one profile once, then reuse it across many in-memory strings.
///
/// This trades 18.25 MiB of temporary storage and startup work for fewer
/// instructions per lookup. Construction takes much longer than one ordinary
/// count. Use the standard estimator for occasional calls. The two may return
/// different estimates because of quantization, alignment and sampling.
///
/// The backing slice stays borrowed. It can be shared immutably across
/// threads after preparation. This type has no dependency on a tokenizer.
#[derive(Clone, Copy)]
pub struct Specialized<'a> {
    profile: Profile,
    base: &'a [u8; TRIPLES],
    four: &'a [[u8; 2]; S4],
    six: &'a [[u8; 2]; S6],
}

impl<'a> Specialized<'a> {
    /// Required scratch space for one profile. No alignment requirement.
    pub const STORAGE_BYTES: usize = TRIPLES + 2 * (S4 + S6);

    /// Return None without writing if the slice is too small. The caller
    /// should usually allocate this large buffer outside the stack.
    pub fn new(profile: Profile, storage: &'a mut [u8]) -> Option<Self> {
        let storage = storage.get_mut(..Self::STORAGE_BYTES)?;
        let f = FamTables::for_profile(profile);
        let (base, rest) = storage.split_at_mut(TRIPLES);
        let (four, six) = rest.split_at_mut(S4 * 2);
        let four = four.as_chunks_mut::<2>().0;
        let six = six.as_chunks_mut::<2>().0;
        for (key, slot) in base.iter_mut().enumerate() {
            let x = key as u32;
            *slot = (f.pair_raw(x) + f.tri_64(x) - 64).clamp(0, 255) as u8;
        }
        for (i, pair) in four.iter_mut().enumerate() {
            *pair = [FOUR_TAGS.0[i], f.four[i]];
        }
        for (pair, packed) in six.iter_mut().zip(SIX.0.as_chunks::<4>().0) {
            let s = i32::from_le_bytes(*packed);
            let components = [
                (s << 18) >> 26,
                (s << 13) >> 27,
                (s << 8) >> 27,
                (s << 4) >> 28,
                s >> 28,
            ];
            let v = ((f.dot_m6(components) + 32) >> 6).clamp(-128, 127);
            *pair = [s as u8, v as u8];
        }
        Some(Self {
            profile,
            base: (&*base).try_into().unwrap(),
            four: (&*four).try_into().unwrap(),
            six: (&*six).try_into().unwrap(),
        })
    }

    /// Selected family, including the model-agnostic profile.
    pub const fn profile(&self) -> Profile {
        self.profile
    }

    #[inline(always)]
    fn point<const SCALE: i64>(&self, w: u64) -> i64 {
        let x = (w >> 8) as u32;
        let base = i64::from(self.base[(x & 0xff_ffff) as usize]);
        if SCALE == 0 {
            return base;
        }
        let a = u64::from(x).wrapping_mul(MULT64);
        let b = (w & MASK48).wrapping_mul(MULT64);
        // Read the tag and signed correction together. An arithmetic
        // shift sign-extends the upper byte. Mismatched tags contribute zero.
        let u = i16::from_le_bytes(self.four[(a >> 47) as usize]);
        let v = i16::from_le_bytes(self.six[(b >> 44) as usize]);
        let four = i64::from((u >> 8) & -i16::from(u as u8 == (a >> 39) as u8));
        let six = i64::from((v >> 8) & -i16::from(v as u8 == (b >> 36) as u8));
        base + SCALE * (four + six)
    }

    #[inline(always)]
    fn section<const STRIDE: usize, const SCALE: i64>(&self, mut b: &[u8]) -> i64 {
        let mut sum = 0;
        let mut n = 0;
        while b.len() >= 7 * STRIDE + 8 {
            for j in 0..8 {
                let i = j * STRIDE;
                sum += self.point::<SCALE>(u64::from_le_bytes(b[i..i + 8].try_into().unwrap()));
            }
            b = &b[8 * STRIDE..];
            n += 8;
        }
        while let Some(w) = b.first_chunk::<8>() {
            sum += self.point::<SCALE>(u64::from_le_bytes(*w));
            b = &b[STRIDE..];
            n += 1;
        }
        sum - 64 * n
    }

    #[inline(always)]
    fn ends(&self, b: &[u8], body: usize) -> i64 {
        let rest = b.len() - body * 2;
        let first = u64::from_le_bytes(*b.first_chunk::<8>().unwrap());
        let last = u64::from_le_bytes(*b.last_chunk::<8>().unwrap());
        let mut sum = self.point::<1>((first << 16) | 65535) - 64;
        let mut tail = !(!last >> (8 * (8 - rest)));
        for _ in 1..rest.div_ceil(2) {
            sum += self.point::<1>(tail) - 64;
            tail = (tail >> 16) | 0xffff_0000_0000_0000;
        }
        sum
    }

    /// Estimate raw tokens with a fixed policy. Short strings use both
    /// alignments, medium strings use one. On long strings the base score
    /// uses all selected bytes and the longer contexts use half the blocks.
    pub fn tokens(&self, text: &str) -> u64 {
        let b = text.as_bytes();
        let n = b.len();
        if n == 0 {
            return 0;
        }
        let cap = budget(n);
        let take = cap / 2;
        let body = n.saturating_sub(6) / 2;
        if !b[0].is_ascii()
            && let Some(t) = unicode_run(text, self.profile, if body <= take { n } else { cap })
        {
            return t;
        }
        let run = run_candidate(b, self.profile);
        if body <= take {
            if let Some(r) = run.filter(|x| x.matches(b)) {
                return run_for_profile(r, self.profile, n);
            }
            if n <= SHORT {
                let mut pad = [255; SHORT + 7];
                pad[2..2 + n].copy_from_slice(b);
                let dual = self.section::<1, 1>(&pad[..n + 7]);
                // The second alignment learned the total minus one token.
                // Restore it and round the average with one shift.
                return ((dual + 128) >> 7).clamp(1, n as i64) as u64;
            }
            return finish64(self.ends(b, body) + self.section::<2, 1>(b), n);
        }
        let count = cap / WIDTH;
        let chunk = |j| {
            let at = WIDTH * j + 2 * offset(body - take, j, count);
            &b[at..at + WIDTH + 6]
        };
        if let Some(r) = run.filter(|x| {
            x.matches(&b[..6]) && x.matches(&b[n - 7..]) && (0..count).all(|j| x.matches(chunk(j)))
        }) {
            return run_for_profile(r, self.profile, n);
        }
        let mut sum = 0;
        for (j, &side) in CHOICE[..count / 2].iter().enumerate() {
            // One pseudo-randomly selected block per pair gets twice the
            // corrections. Both blocks always contribute their base score.
            sum += self.section::<2, 2>(chunk(2 * j + side));
            sum += self.section::<2, 0>(chunk(2 * j + 1 - side));
        }
        let score = i128::from(self.ends(b, body)) + i128::from(sum) * body as i128 / take as i128;
        ((score + 32) >> 6).clamp(1, n as i128) as u64
    }

    /// Return the per-profile count and sampling coverage.
    pub fn estimate(&self, text: &str) -> super::Estimate {
        super::Estimate {
            tokens: self.tokens(text),
            quality: "estimate",
            family: self.profile,
            mode: Mode::Selective,
            method: SPECIALIZED_METHOD,
            sampled_bytes: Mode::Selective.payload(text.len()),
            total_bytes: text.len(),
        }
    }
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    use crate::v3::{Estimator, UNIVERSAL_INDEX};
    use std::{string::String, vec};

    // Slow reference from the original profile data, with explicit padding
    // and byte offsets. No packed arrays, unrolled loops or edge fast paths.
    fn plain(profile: Profile, text: &str) -> u64 {
        let n = text.len();
        if n == 0 {
            return 0;
        }
        let f = FamTables::for_profile(profile);
        let mut b = vec![255; n + 7];
        b[2..n + 2].copy_from_slice(text.as_bytes());
        let at = |start: usize, scale: i64| {
            let word = u64::from_le_bytes(b[start..start + 8].try_into().unwrap());
            let x = (word >> 8) as u32;
            let base = (f.pair_raw(x) + f.tri_64(x) - 64).clamp(0, 255);
            let six = ((f.six_4096(word) + 32) >> 6).clamp(-128, 127);
            base - 64 + scale * (f.four_64(x) + six)
        };
        if n <= 128 {
            let sum = (0..n).map(|i| at(i, 1)).sum::<i64>();
            return ((sum + 128) >> 7).clamp(1, n as i64) as u64;
        }
        let pairs = (n - 6) / 2;
        let take = budget(n) / 2;
        if pairs <= take {
            return finish64((0..n).step_by(2).map(|i| at(i, 1)).sum(), n);
        }
        let count = take / 32;
        let mut sample = 0;
        for j in 0..count {
            let pos = 32 * j + offset(pairs - take, j, count);
            let scale = if (j ^ usize::from(phase(0x10_0000 + (j / 2) as u32))) & 1 == 0 {
                2
            } else {
                0
            };
            for p in pos..pos + 32 {
                sample += at(2 + 2 * p, scale)
            }
        }
        let tail = (2 + 2 * pairs..n).step_by(2).map(|i| at(i, 1)).sum::<i64>();
        finish64(at(0, 1) + tail + sample * pairs as i64 / take as i64, n)
    }

    #[test]
    fn specialized_matches_independent_windows_and_reports_coverage() {
        let mut mem = vec![17; Specialized::STORAGE_BYTES + 2];
        assert!(Specialized::new(Profile::Universal, &mut mem[3..]).is_none());
        assert!(mem.iter().all(|&x| x == 17));
        // In unoptimized builds check representative profiles. The release
        // suite covers all profiles, including those without span labels.
        for i in 0..=UNIVERSAL_INDEX {
            if cfg!(debug_assertions) && ![0, 16, UNIVERSAL_INDEX].contains(&i) {
                continue;
            }
            let p = Profile::from_index(i).unwrap();
            let q = Specialized::new(p, &mut mem[1..]).unwrap();
            assert_eq!(q.profile(), p);
            let mut text = String::new();
            for n in (0..=260).chain([
                512, 4096, 4102, 4103, 4104, 4105, 8247, 32767, 32768, 65535, 131071, 131072,
                205077,
            ]) {
                while text.len() + 12 <= n {
                    text.push_str(" Δ 文✨.");
                }
                while text.len() < n {
                    text.push('!');
                }
                assert_eq!(text.len(), n);
                if n >= 2 {
                    text.replace_range(..2, "Ab");
                    let got = q.estimate(&text);
                    assert_eq!(got.tokens, plain(p, &text), "{i} {n}");
                    assert_eq!(got.total_bytes, n);
                    assert_eq!(got.method, SPECIALIZED_METHOD);
                    assert_eq!(got.quality, "estimate");
                    assert_eq!(got.family, p);
                    assert_eq!(got.mode, Mode::Selective);
                    assert_eq!(got.sampled_bytes, Mode::Selective.payload(n));
                }
            }
            let standard = Estimator::from_profile(p);
            for s in ["", "a", "æ", "名", "0", "\\", " "] {
                for copies in [1, 16, 5000] {
                    let t = s.repeat(copies);
                    assert_eq!(q.tokens(&t), standard.tokens(&t), "{i} {s:?} {copies}");
                }
            }
            assert_eq!(mem[0], 17);
            assert_eq!(mem[Specialized::STORAGE_BYTES + 1], 17);
        }
    }
}
