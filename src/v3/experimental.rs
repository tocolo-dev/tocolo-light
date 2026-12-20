//! Rust-only research counters. The opt-in feature leaves the existing
//! modes, serialized summaries and language bindings unchanged.
pub use super::compact::{COMPACT_METHOD, Compact};
pub use super::editable::{ANCHOR_METHOD, Anchor, EDIT_METHOD, EditSite, Editable, SITE_METHOD};
pub use super::pair128::{PAIR128_METHOD, Pair128};
pub use super::pair128_stream::{PAIR128_STREAM_METHOD, Pair128Stream};
pub use super::segmented::{SEGMENTED_METHOD, Segmented};
pub use super::specialized::{SPECIALIZED_METHOD, Specialized};
use super::{Estimate, FamTables, Fragment, Mode, read6};

/// Scoring method for a fragment averaged across both byte alignments.
pub const AVERAGED_METHOD: &str = "tocolo-light-v3-averaged";

impl Fragment {
    /// Estimate the total from both byte alignments already stored in this summary.
    ///
    /// An odd-byte insertion flips which half of the suffix contributes to
    /// [`Self::tokens`]. Here every six-byte window contributes exactly once,
    /// so only windows touching the edit change. The special uniform-run
    /// handling can still switch on edits to repeated text.
    ///
    /// O(1) work, no allocation. Does not change the fragment, its wire format,
    /// or the result of [`Self::tokens`]. Still an estimate.
    pub fn averaged_tokens(&self) -> u64 {
        if self.bytes == 0 {
            return 0;
        }
        ((self.averaged_raw().saturating_add(4096)) >> 13).clamp(1, self.bytes as i128) as u64
    }

    // Keep fractional token contributions until after any baseline correction.
    pub(super) fn averaged_raw(&self) -> i128 {
        let n = self.bytes;
        if n == 0 {
            return 0;
        }
        if let Some(v) = self.pattern.and_then(|p| p.count(self.profile, n)) {
            return i128::from(v) << 13;
        }
        let f = FamTables::for_profile(self.profile);
        let score = |w: &[u8]| f.full_4096(read6(w));
        let (interior, edges) = if n < 6 {
            // The two ends overlap. The head contains the whole string.
            let mut pad = [255; 10];
            pad[2..2 + n].copy_from_slice(&self.head[..n]);
            (0, pad[..n + 5].windows(6).map(score).sum::<i64>())
        } else {
            // The n-5 interior scores exclude exactly two windows at the
            // beginning and three at the end, irrespective of length parity.
            let mut left = [255; 7];
            left[2..].copy_from_slice(&self.head);
            let mut right = [255; 8];
            right[..5].copy_from_slice(&self.tail);
            let edges = left.windows(6).chain(right.windows(6)).map(score).sum();
            // Genuine summaries fit easily. Guard against extreme raw scores
            // restored by the existing v3 wire reader as well.
            (self.interior[0].saturating_add(self.interior[1]), edges)
        };
        // Calibration targets are y and y-1, in 1/4096 token units.
        // Restore the missing initial boundary. The sum now represents
        // the mean in 1/8192 token units.
        interior.saturating_add(i128::from(edges) + 4096)
    }

    /// Return a full-coverage raw-text estimate with a distinct method name.
    pub fn averaged_estimate(&self) -> Estimate {
        Estimate {
            tokens: self.averaged_tokens(),
            quality: "estimate",
            method: AVERAGED_METHOD,
            family: self.profile,
            mode: Mode::Full,
            sampled_bytes: self.bytes,
            total_bytes: self.bytes,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::v3::{Estimator, Pattern, Profile, UNIVERSAL_INDEX};
    /// Slow direct oracle that scores all n starts independently, with padding.
    fn reference(profile: Profile, text: &str) -> u64 {
        let n = text.len();
        if n == 0 {
            return 0;
        }
        if let Some(v) = Pattern::initial(text, profile)
            .filter(|p| p.matches(text))
            .and_then(|p| p.count(profile, n))
        {
            return v;
        }
        let f = FamTables::for_profile(profile);
        let mut sum = 0;
        for i in 0..n {
            let mut w = [255u8; 6];
            for (k, b) in w.iter_mut().enumerate() {
                if let Some(j) = (i + k).checked_sub(2) {
                    *b = text.as_bytes().get(j).copied().unwrap_or(255);
                }
            }
            sum += i128::from(f.full_4096(read6(&w)));
        }
        ((sum + 8192) / 8192).clamp(1, n as i128) as u64
    }

    #[test]
    fn averaged_agrees_with_padded_scan_for_all_profiles_and_seams() {
        for i in 0..=UNIVERSAL_INDEX {
            let profile = Profile::from_index(i).unwrap();
            let e = Estimator::from_profile(profile);
            for text in [
                "",
                "abc 123\n🦀é雪",
                "12345976123",
                "   ",
                "🌍🌍🌍",
                "a\u{0301}\0b",
                "0123456789abcdefghijklmnop",
            ] {
                for n in (0..=text.len()).filter(|&n| text.is_char_boundary(n)) {
                    let s = &text[..n];
                    let direct = e.prepare(s);
                    let expected = reference(profile, s);
                    let r = direct.averaged_estimate();
                    assert_eq!(r.tokens, expected);
                    assert_eq!(r.family, profile);
                    assert_eq!(r.mode, Mode::Full);
                    assert_eq!(r.quality, "estimate");
                    assert_eq!(r.method, AVERAGED_METHOD);
                    assert_eq!((r.total_bytes, r.sampled_bytes), (n, n));
                    assert_eq!(direct.tokens(), e.with_mode(Mode::Full).tokens(s));
                    for a in (0..=n).filter(|&a| s.is_char_boundary(a)) {
                        let b = s.ceil_char_boundary(a + (n - a) / 2);
                        let x = e.prepare(&s[..a]);
                        let y = e.prepare(&s[a..b]);
                        let z = e.prepare(&s[b..]);
                        let left = x.join(y).unwrap().join(z).unwrap();
                        let right = x.join(y.join(z).unwrap()).unwrap();
                        for f in [left, right] {
                            assert_eq!(f.averaged_tokens(), expected);
                            assert_eq!(
                                Fragment::from_raw(f.to_raw()).unwrap().averaged_tokens(),
                                expected
                            );
                        }
                    }
                }
            }
        }
    }
}
