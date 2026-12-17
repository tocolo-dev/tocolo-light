//! Keep a character-based estimate away from misleading repeated formatting.
//! These checks only affect inputs within the existing unsampled budget.

use super::{
    han::{Linear, Rates, Sample, scan::Cached},
    policy::Policy,
};

const MIN_RUN: usize = 12;

#[inline]
fn room(s: &str, cap: usize) -> bool {
    (MIN_RUN..=cap).contains(&s.len())
}

/// In 12 consecutive identical bytes or bytes of a repeated scalar,
/// one complete eight-byte word starts at a multiple of four. All UTF-8
/// scalars have period 1, 2, 3 or 4. Periods 1 and 2 also satisfy 4.
/// A match is only a hint. Ordinary text can satisfy the same test.
#[inline]
fn possible(bytes: &[u8]) -> bool {
    let mut i = 0;
    while i + 8 <= bytes.len() {
        let x = u64::from_le_bytes(bytes[i..i + 8].try_into().unwrap());
        if (x as u32) == (x >> 32) as u32 || ((x ^ (x >> 24)) << 24) == 0 {
            return true;
        }
        i += 4;
    }
    false
}

/// Skip pure ASCII in constant time. The three probes are a heuristic
/// and can miss a mixed-script input. No input outside the cap is read.
#[inline]
pub fn suspect(s: &str, cap: usize) -> bool {
    if !room(s, cap) {
        return false;
    }
    let b = s.as_bytes();
    !(b[0] | b[b.len() / 2] | b[b.len() - 1]).is_ascii() && possible(b)
}

#[inline]
fn segments(s: &str, price: impl Fn(&str) -> u64) -> u64 {
    // Find full scalar runs only after the cheaper periodic-byte screen.
    // Charge each nonempty piece separately. No copied text, overlapping
    // pieces or recursively applied routing at the new boundaries.
    let mut total = 0;
    let mut rest = 0;
    let mut begin = 0;
    let mut previous = None;
    for (end, next) in s
        .char_indices()
        .map(|(i, c)| (i, Some(c)))
        .chain(core::iter::once((s.len(), None)))
    {
        if previous == next {
            continue;
        }
        if end - begin >= MIN_RUN {
            if rest < begin {
                total += price(&s[rest..begin]);
            }
            total += price(&s[begin..end]);
            rest = end;
        }
        begin = end;
        previous = next;
    }
    if rest < s.len() {
        total += price(&s[rest..]);
    }
    total
}

#[inline]
fn accept(sample: &Sample, len: usize, cap: usize) -> bool {
    len > cap || 4 * (sample.features[0] as usize) >= sample.bytes
}

/// Compare independent checks against the two unmodified routes.
pub struct Guard<'a> {
    /// Original byte-pair and character-based scoring paths.
    pub policy: Policy<'a>,
    /// The same standalone and pair costs used by the original path.
    pub rates: Rates<'a>,
    /// Weights for summing the features of a character sample.
    pub joint: Linear,
    /// Equivalent precomputed character costs for the faster variant.
    pub cached: Cached<'a>,
}

impl Guard<'_> {
    /// Raise the required Han coverage of the byte string from 50% to 75%.
    #[inline]
    pub fn coverage<const FAST: bool>(&self, s: &str) -> u64 {
        if FAST {
            let value = self
                .rates
                .sample::<true, 2048>(s)
                .filter(|x| accept(x, s.len(), 2048));
            value.map_or_else(|| self.policy.sparse(s), |x| self.joint.count(x, s.len()))
        } else {
            let value = self
                .rates
                .sample::<true, 4096>(s)
                .filter(|x| accept(x, s.len(), 4096));
            self.policy
                .combine::<false>(s, value.map(|x| self.joint.count(x, s.len())))
        }
    }

    /// Cross-check a short eligible text against a byte-pair estimate.
    /// If the estimates disagree substantially, use the six-byte result.
    #[inline]
    pub fn compare(&self, s: &str) -> u64 {
        let value = self
            .rates
            .sample::<true, 4096>(s)
            .map(|x| self.joint.count(x, s.len()));
        let estimate = value.filter(|p| {
            if s.len() > 4096 {
                return true;
            }
            let other = self.policy.sparse(s);
            p.abs_diff(other) <= 2 + other / 8
        });
        self.policy.combine::<false>(s, estimate)
    }

    /// Spend the full cost only on suspected formatting and selected
    /// Han text. All other requests use the cheaper Selective policy.
    #[inline]
    pub fn adaptive(&self, s: &str) -> u64 {
        if suspect(s, 4096) {
            return segments(s, |part| self.policy.dense(part));
        }
        match self.cached.checked::<4096, true, true>(s) {
            Some(value) => self.policy.combine::<false>(s, Some(value)),
            None => self.policy.selective(s),
        }
    }

    /// Require higher coverage and optionally price runs in isolation.
    /// The cached control applies the same coverage test at the end of
    /// its character scan. Its output must match the feature-based route.
    #[inline]
    pub fn protected<const FAST: bool, const SPLIT: bool, const CACHE: bool>(
        &self,
        s: &str,
    ) -> u64 {
        let cap = if FAST { 2048 } else { 4096 };
        if suspect(s, cap) {
            let price = |p: &str| {
                if FAST {
                    self.policy.sparse(p)
                } else {
                    self.policy.dense(p)
                }
            };
            return if SPLIT { segments(s, price) } else { price(s) };
        }
        if !CACHE {
            return self.coverage::<FAST>(s);
        }
        if FAST {
            self.cached
                .checked::<2048, true, true>(s)
                .unwrap_or_else(|| self.policy.sparse(s))
        } else {
            self.policy
                .combine::<false>(s, self.cached.checked::<4096, true, true>(s))
        }
    }
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    use std::{cell::RefCell, string::String, vec, vec::Vec};

    #[test]
    fn periodic_screen_handles_all_scalar_widths_and_alignments() {
        for part in ["\0", "-", "é", "語", "🦀"] {
            for pad in 0..12 {
                for suffix in 0..8 {
                    for count in 12_usize.div_ceil(part.len())..=17 {
                        let s = "x".repeat(pad) + &part.repeat(count) + &"y".repeat(suffix);
                        assert!(possible(s.as_bytes()));
                    }
                }
            }
        }
        assert!(!possible("abcdefghijkl".as_bytes()));
        assert!(possible(b"abcabcabcabc"));
        assert!(possible(b"abcdabcdabcd"));
    }

    #[test]
    fn fast_probes_do_not_force_any_long_scan() {
        assert!(!suspect("", 4096));
        assert!(!suspect("------------", 4096));
        assert!(!suspect("文--------", 4096));
        assert!(suspect("文------------文", 2048));
        assert!(!suspect(&"文".repeat(683), 2048));
        assert!(suspect(&"文".repeat(683), 4096));
        assert!(!suspect(&"文".repeat(1366), 4096));
        // An intentionally missed mixed string with all three probes ASCII.
        assert!(!suspect("x文--------------------y", 4096));
    }

    #[test]
    fn splitting_preserves_scalars_and_returns_disjoint_bounded_counts() {
        let rows = [
            ("", vec![]),
            (
                "語----------------文字",
                vec!["語", "----------------", "文字"],
            ),
            ("一一一一！！🦀🦀🦀", vec!["一一一一", "！！", "🦀🦀🦀"]),
            ("a🦀🦀bc", vec!["a🦀🦀bc"]),
            (
                "------------            ",
                vec!["------------", "            "],
            ),
            ("--- -- -- -- ---", vec!["--- -- -- -- ---"]),
        ];
        for (s, expected) in rows {
            let pieces = RefCell::new(Vec::<String>::new());
            let n = segments(s, |part| {
                assert!(!part.is_empty());
                pieces.borrow_mut().push(String::from(part));
                part.len() as u64
            });
            let parts = pieces.into_inner();
            assert_eq!(n, s.len() as u64);
            assert_eq!(parts.concat(), s);
            assert_eq!(parts, expected);
        }
    }

    #[test]
    fn coverage_edge_and_long_behavior() {
        let mut x = Sample {
            bytes: 100,
            ..Sample::default()
        };
        for h in 15..=33 {
            x.features[0] = h;
            assert_eq!(accept(&x, 100, 2048), h >= 25);
            assert!(accept(&x, 2049, 2048));
        }
    }
}
