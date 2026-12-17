//! Additional methods in the private Selective build only.
//! Sampling budgets match the routed benchmark and use the same tables.

use super::{Budget, Estimate, Estimator};

impl Estimator<'_> {
    /// Estimate a single raw string. No allocation or model lookup.
    /// Use `estimate_selective` for the method and sampling metadata.
    #[inline]
    pub fn selective_tokens(&self, s: &str) -> u64 {
        match s.len() {
            0..=128 => self.balanced.tokens::<8>(s, 4096),
            129..=4096 => self.prior.fixed.tokens::<2, true, 64>(s, 4096),
            n => self
                .balanced
                .multirate::<32, 4, false>(s, Budget::Balanced.payload(n)),
        }
    }

    /// Selective uses the complete short input and a sparse correction
    /// over longer samples. The payload excludes extra context at edges.
    #[inline]
    pub fn estimate_selective(&self, s: &str) -> Estimate {
        let n = s.len();
        let cap = Budget::Balanced.payload(n);
        // multirate() counts the entire input when the interior fits.
        // Just over 4 KiB the true endpoints cover the remaining bytes.
        let sampled_bytes = if n.saturating_sub(6) / 2 <= cap / 2 {
            n
        } else {
            cap
        };
        Estimate {
            tokens: self.selective_tokens(s),
            family: self.family(),
            method: "light-revised-machine-selective",
            mode: "selective",
            quality: "estimate",
            sampled_bytes,
            total_bytes: n,
        }
    }
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    use crate::{FAMILY, Mode};
    use std::string::String;

    #[test]
    fn switches_at_utf8_byte_lengths_and_keeps_metadata() {
        let model = Estimator::new(FAMILY).unwrap();
        for base in ["a", "\0\n", "09", "日", "🌿", "Ж[ab]012-"] {
            for edge in [0usize, 128, 2048, 4096, 4104, 32768, 131072] {
                for n in edge.saturating_sub(2)..=edge + 2 {
                    let mut text = base.repeat(n / base.len());
                    text.push_str(&"x".repeat(n - text.len()));
                    let result = model.estimate_selective(&text);
                    assert_eq!(result.method, "light-revised-machine-selective");
                    assert_eq!(result.mode, "selective");
                    assert_eq!(result.quality, "estimate");
                    assert_eq!(result.family.name(), FAMILY);
                    assert_eq!(result.total_bytes, n);
                    assert_eq!(result.sampled(), n >= 4104);
                    assert_eq!(
                        result.sampled_bytes,
                        match n {
                            0..=4103 => n,
                            4104..=32767 => 4096,
                            32768..=131071 => 8192,
                            _ => 16384,
                        }
                    );
                    assert_eq!(result.tokens, model.selective_tokens(&text));
                    assert_eq!(result.tokens == 0, n == 0);
                    assert!(result.tokens <= n as u64);
                    if n <= 128 {
                        assert_eq!(result.tokens, model.tokens(&text, Mode::Balanced));
                    } else if n <= 2048 {
                        assert_eq!(result.tokens, model.tokens(&text, Mode::Fast));
                    } else if n <= 4096 {
                        assert_eq!(result.tokens, model.session().push(&text).unwrap());
                    } else if n <= 4103 {
                        assert_eq!(result.tokens, model.tokens(&text, Mode::Balanced));
                    }
                }
            }
        }
        let mut appended = String::new();
        let mut session = model.session();
        for piece in ["hello", "📃", "東京", "0", "\0"] {
            appended.push_str(piece);
            let value = session.push(piece).unwrap();
            assert_eq!(model.tokens(&appended, Mode::Fast), value);
        }
    }
}
