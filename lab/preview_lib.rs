//! Private, single-family Tocolo Light prototype. Built by lab/preview.py.
//! Rust text counters borrow valid UTF-8. Media inputs are parsed metadata.
#![no_std]
#![forbid(unsafe_code)]

pub mod media;
mod preview;

pub use preview::{Estimate, Estimator, Mode, Session};
pub use tocolo_light::{Family, UnknownModel};

/// Exactly one text family is embedded in the local build.
pub const FAMILY: &str = include_str!("family.txt");

impl Estimator<'static> {
    /// Resolve once and share across calls. Reject unlisted models and other families.
    pub fn new(name: &str) -> Result<Self, UnknownModel> {
        let family = Family::resolve(name)?;
        if family.name() != FAMILY {
            return Err(UnknownModel);
        }
        Ok(Self::calibrated(
            family,
            include_bytes!("corrected.bin"),
            include_bytes!("extra.bin"),
        ))
    }
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    use std::string::String;

    #[test]
    fn routing_and_budgets() {
        fn share<T: Send + Sync>() {}
        share::<Estimator<'_>>();
        let model = Estimator::new(FAMILY).unwrap();
        assert_eq!(model.family().name(), FAMILY);
        assert!(Estimator::new("unlisted-family").is_err());
        for id in Family::NAMES {
            assert_eq!(Estimator::new(id).is_ok(), *id == FAMILY);
        }
        for mode in [Mode::Fast, Mode::Balanced] {
            let empty = model.estimate("", mode);
            assert_eq!(empty.tokens, 0);
            assert!(!empty.sampled());
            for n in [
                1usize, 17, 31, 32, 33, 47, 48, 49, 64, 1024, 2048, 2049, 4096, 4112, 32768, 131072,
            ] {
                let text = "abcd?".repeat(n.div_ceil(5usize));
                let s = &text[..n];
                let count = model.estimate(s, mode);
                assert_eq!(count.mode, mode.name());
                assert_eq!(count.quality, "estimate");
                assert_eq!(count.total_bytes, n);
                assert_eq!(count.tokens, model.tokens(s, mode));
                assert!((1..=n as u64).contains(&count.tokens));
                assert_eq!(
                    count.sampled_bytes,
                    if mode == Mode::Fast {
                        2048.min(n)
                    } else {
                        tocolo_light::v2::Mode::Balanced.payload(n)
                    }
                );
            }
        }
    }

    #[test]
    fn checkpoint_and_replay() {
        let model = Estimator::new(FAMILY).unwrap();
        let mut a = model.session();
        assert_eq!(a.estimate().tokens, 0);
        a.push("🦆 6").unwrap();
        let mut b = a;
        let mut current = String::from("🦆 6");
        for piece in ["", "1", "9", "ab例\u{0}", "⚙️", "\n", "", "end"] {
            current.push_str(piece);
            let n = a.push(piece).unwrap();
            let stats = a.estimate();
            assert_eq!(stats.tokens, n);
            assert!(!stats.sampled());
            assert_eq!(stats.total_bytes, current.len());
            assert_eq!(stats.mode, "incremental");
            assert_eq!(n, model.tokens(&current, Mode::Fast));
        }
        assert_eq!(b.push(&current["🦆 6".len()..]), Some(a.estimate().tokens));
        let large = current.repeat(1200);
        let mut x = model.session();
        let mut y = x;
        for _ in 0..1200 {
            x.push(&current).unwrap();
        }
        y.push(&large).unwrap();
        assert_eq!(x.estimate(), y.estimate());
    }
}
