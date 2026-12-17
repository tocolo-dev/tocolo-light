//! Build reusable summaries for joining pieces of a prompt.
//! The sum uses all bytes regardless of the normal one-shot sample budget.
//! A summary includes raw end bytes. Keep it private like the source text.
pub use tocolo_light::v2::boundary::stream::splice::{Composer, Fragment, JoinError};

use crate::Estimator;
use tocolo_light::v2::Estimator as Base;

impl Estimator<'static> {
    fn composer<const W: usize>(&self) -> Composer<'static, W> {
        Composer::new(
            Base::from_family(self.family()),
            include_bytes!("corrected.bin"),
            include_bytes!("extra.bin"),
        )
    }

    /// Use the four-byte scoring rule for all fragments and their joins.
    pub fn fast_composer(&self) -> Composer<'static, 4> {
        self.composer()
    }

    /// Use the six-byte scoring rule for all fragments and their joins.
    pub fn balanced_composer(&self) -> Composer<'static, 6> {
        self.composer()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{FAMILY, Mode};

    #[test]
    fn changing_infix() {
        let estimator = Estimator::new(FAMILY).unwrap();
        let model = estimator.balanced_composer();
        let a = model.prepare("foo");
        let b = model.prepare("bar.");
        let inserted = model.prepare("🍎");
        let result = a.join(&inserted).unwrap().join(&b).unwrap();
        assert_eq!(a.with_insert("🍎", &b).unwrap(), result.tokens());
        assert_eq!(
            result.tokens(),
            estimator.tokens("foo🍎bar.", Mode::Balanced)
        );
        assert_eq!(
            a.join(&b).unwrap().tokens(),
            estimator.tokens("foobar.", Mode::Balanced)
        );
        let other = estimator.balanced_composer();
        assert_eq!(
            a.join(&other.prepare("")).err(),
            Some(JoinError::DifferentModel)
        );
        let quick = estimator.fast_composer();
        let memo = quick.prepare("abc");
        assert_eq!(
            memo.join(&quick.prepare("def")).unwrap().tokens(),
            estimator.tokens("abcdef", Mode::Fast)
        );
    }
}
