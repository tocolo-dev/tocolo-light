//! Optional workload-specific scaling for text proxies.
use crate::{Count, Counter, Error, Quality};
use serde::{Deserialize, Serialize};

/// Totals from representative, paired raw-text or complete-message measurements. Keep training and
/// evaluation prompts separate. A profile binds to both the model and proxy.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Calibration {
    /// Canonical model ID this calibration profile applies to.
    pub model: String,
    /// Exact proxy `method` string this calibration profile was fitted against.
    pub method: String,
    /// Total provider-observed tokens across the training corpus.
    pub observed_tokens: u64,
    /// Total local proxy tokens across the same training corpus.
    pub proxy_tokens: u64,
}
impl Counter {
    /// Count raw text and apply a model- and method-bound workload [`Calibration`] profile.
    pub fn calibrated_text(&self, text: &str, profile: &Calibration) -> Result<Count, Error> {
        self.validate_calibration_profile(profile, true)?;
        self.calibrate(self.text(text)?, profile)
    }

    /// Scale a complete one-user request with a profile fitted to complete request totals.
    pub fn calibrated_user_message(
        &self,
        text: &str,
        profile: &Calibration,
    ) -> Result<Count, Error> {
        self.validate_calibration_profile(profile, false)?;
        self.calibrate(self.user_message(text)?, profile)
    }

    fn validate_calibration_profile(
        &self,
        profile: &Calibration,
        check_raw_method: bool,
    ) -> Result<(), Error> {
        if self.model.id != profile.model
            || (check_raw_method
                && (self.quality != Quality::Estimate || self.method != profile.method))
        {
            return Err(Error::Invalid(
                "calibration requires a matching model and proxy method".into(),
            ));
        }
        if profile.observed_tokens == 0 || profile.proxy_tokens == 0 {
            return Err(Error::Invalid("calibration totals must be positive".into()));
        }
        Ok(())
    }

    fn calibrate(&self, mut count: Count, profile: &Calibration) -> Result<Count, Error> {
        if count.quality != Quality::Estimate
            || self.model.id != profile.model
            || count.method != profile.method
        {
            return Err(Error::Invalid(
                "calibration requires a matching model and proxy method".into(),
            ));
        }
        if profile.observed_tokens == 0 || profile.proxy_tokens == 0 {
            return Err(Error::Invalid("calibration totals must be positive".into()));
        }
        let scaled = (u128::from(count.tokens) * u128::from(profile.observed_tokens))
            .div_ceil(u128::from(profile.proxy_tokens));
        count.tokens =
            u64::try_from(scaled).map_err(|_| Error::Invalid("calibration exceeds u64".into()))?;
        count.method.push_str("+workload_calibration");
        Ok(count)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Options;
    #[test]
    fn calibration_is_scoped_and_rounded_up() {
        let c = Counter::new("claude-opus-5-5", Options::default()).unwrap();
        let mut p = Calibration {
            model: c.model().id.clone(),
            method: c.text("").unwrap().method,
            observed_tokens: 3,
            proxy_tokens: 2,
        };
        assert_eq!(c.calibrated_text("a", &p).unwrap().tokens, 2);
        assert_eq!(c.calibrated_text("", &p).unwrap().tokens, 0);
        p.proxy_tokens = 0;
        assert!(c.calibrated_text("test", &p).is_err());
        p.proxy_tokens = 2;
        p.model = "claude-opus-4-6".into();
        assert!(c.calibrated_text("test", &p).is_err());
    }
}
