// Weights for the offline calibration solver. Each text has two alignments.

impl Design {
    fn weights(&self, errors: &[Work], scheme: &str) -> Vec<f64> {
        // The input manifest fixes the order of examples in the parent design.
        const JOINED: std::ops::Range<usize> = (14_173 + 59_373)..(14_173 + 59_373 + 17_814);
        assert!(self.target.len() >= JOINED.end * 2);
        self.target
            .iter()
            .enumerate()
            .map(|(j, raw)| {
                // Use the mean across the five references as a common scale.
                // Individual counts, residuals and coefficients stay separate.
                let y = raw.iter().map(|&v| f64::from(v)).sum::<f64>() / (64 * MODELS) as f64;
                let w = self.scale[j];
                let relative = (0.25 / (w * y.max(128.0))).clamp(0.25, 4.0);
                let scale = match scheme {
                    "base" => 1.0,
                    "token" => relative,
                    "relative" => relative * relative,
                    "short" => 1024.0 * w * relative * relative,
                    "robust" => {
                        let e =
                            errors[j].iter().map(|v| v.abs()).sum::<f64>() / (64 * MODELS) as f64;
                        relative * (0.05 * y.max(128.0) / e.max(1.0)).clamp(0.05, 1.0)
                    }
                    "joined" => {
                        if JOINED.contains(&(j / 2)) {
                            relative * 4.0
                        } else {
                            relative
                        }
                    }
                    _ => panic!("unknown weighting"),
                };
                w * scale
            })
            .collect()
    }
}
