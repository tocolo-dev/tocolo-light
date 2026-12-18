//! Additional methods in the draft preview only.
//! Full coverage and local edits use the same calibrated bytes as Balanced.
use super::{Estimate, Estimator};
use tocolo_light::v2::fold::steady;

/// A base text and the unrounded result of an unsampled scan.
/// Each preview is a proposal against the original borrowed text.
pub type Draft<'model, 'text, const W: usize = 6> = steady::Draft<'model, 'text, W>;

/// One site for repeated replacements. Retains up to five private bytes
/// on each side of the range and no borrow of the original text.
pub type Slot<'model, const W: usize = 6> = steady::Slot<'model, W>;

impl Estimator<'_> {
    /// Visit every start once, then allow edits at arbitrary UTF-8 boundaries.
    /// A preview does not modify the underlying string or the base estimate.
    #[inline]
    pub fn draft<'model, 'text>(&'model self, text: &'text str) -> Draft<'model, 'text> {
        self.balanced.draft_both::<6>(text)
    }

    /// Prepare using the four-byte prices, leaving both alignments active.
    #[inline]
    pub fn draft_fast<'model, 'text>(&'model self, text: &'text str) -> Draft<'model, 'text, 4> {
        self.balanced.draft_both::<4>(text)
    }

    /// Report a four-byte estimate with both starting alignments.
    #[inline]
    pub fn estimate_steady_fast(&self, text: &str) -> Estimate {
        self.describe_draft(text, self.draft_fast(text).tokens(), true)
    }

    /// Estimate raw text with both byte alignments and no sampling.
    /// The full scan is linear in the byte length.
    #[inline]
    pub fn estimate_steady(&self, text: &str) -> Estimate {
        self.describe_draft(text, self.draft(text).tokens(), false)
    }

    #[inline]
    fn describe_draft(&self, text: &str, tokens: u64, fast: bool) -> Estimate {
        Estimate {
            tokens,
            family: self.family(),
            method: if fast {
                "light-revised-machine-steady-fast"
            } else {
                "light-revised-machine-steady"
            },
            mode: if fast { "steady-fast" } else { "steady" },
            quality: "estimate",
            total_bytes: text.len(),
            sampled_bytes: text.len(),
        }
    }
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    use crate::FAMILY;
    use std::{format, string::String};

    #[test]
    fn an_edit_site_can_outlive_its_original_text() {
        let c = Estimator::new(FAMILY).unwrap();
        let site: Slot<'_> = {
            let text = String::from("A 🍒 day");
            let draft = c.draft(&text);
            assert!(draft.preview(3..6, "invalid").is_none());
            assert_eq!(draft.preview(0..text.len(), ""), Some(0));
            draft.slot(2..6).unwrap()
        };
        for x in ["", "🌲", "有趣", "very long week and a good"] {
            let t = format!("A {x} day");
            let answer = c.estimate_steady(&t);
            assert_eq!(site.tokens(x), Some(answer.tokens));
            assert_eq!(answer.family.name(), FAMILY);
            assert_eq!(answer.quality, "estimate");
            assert_eq!(answer.mode, "steady");
            assert!(!answer.sampled());
            assert_eq!(answer.total_bytes, t.len());
            let quick = c.draft_fast("A 🍒 day").slot(2..6).unwrap();
            assert_eq!(quick.tokens(x), Some(c.estimate_steady_fast(&t).tokens));
        }
    }
}
