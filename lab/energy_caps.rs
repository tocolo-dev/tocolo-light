// Compiled inside a private copy of v2, solely for budget experiments.
// Keep the same sampler, endpoints, table selection and pure-run handling.
use super::{CONTEXT, Estimator, FAST, Mode, runs, score, tables};

impl Estimator {
    /// Score with a lab-only cap, using the active mode's stride and tables.
    pub fn capped(self, text: &str, cap: usize) -> u64 {
        assert!(matches!(cap, 512 | 1024 | 2048 | 4096 | 8192 | 16384));
        let b = text.as_bytes();
        if b.is_empty() {
            return 0;
        }
        let index = self.family.index() as usize;
        let budget = cap.min(b.len());
        if !b[0].is_ascii()
            && let Some(n) = runs::count(text, index, self.mode, budget)
        {
            return n;
        }
        if self.mode == Mode::Fast {
            let (p, h) = tables(FAST, index);
            score::<2>(b, budget, self.family, p, h)
        } else {
            let (p, h) = tables(CONTEXT, index);
            score::<1>(b, budget, self.family, p, h)
        }
    }
}
