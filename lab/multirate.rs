//! Use every sampled pair for a coarse score and a subset for corrections.
//! All tables and true endpoint contributions match the Balanced estimator.
use super::super::{Mode, PHASES, numbers, runs};
use super::{Delta, Lookup, Scan, TRI};

const fn scatter(mut x: u32) -> u16 {
    x = x.wrapping_mul(0x9e37_79b9);
    x = (x ^ (x >> 16)).wrapping_mul(0x7feb_352d);
    ((x ^ (x >> 15)).wrapping_mul(0x846c_a68b) >> 16) as u16
}

// Extend the existing phases to allow 1,024 short windows. A separate
// sequence selects exactly one correction window per group of R windows.
const ORDER: [(u16, u16); 1024] = {
    let mut a = [(0, 0); 1024];
    let mut i = 0;
    while i < a.len() {
        a[i] = (scatter(i as u32 + 1), scatter(0x10_0000 + i as u32));
        if i < PHASES.len() {
            assert!(a[i].0 == PHASES[i]);
        }
        i += 1;
    }
    a
};

impl Delta<'_> {
    /// K is the inverse coverage of the expensive lookup. When DENSE4 is
    /// true, apply the four-byte term to every pair. Otherwise sample it
    /// at the same rate as the six-byte term.
    #[inline(always)]
    fn local<const K: i64, const DENSE4: bool>(&self, x: u64) -> i64 {
        if K == 1 {
            return self.point(x);
        }
        let center = (x >> 8) as u32;
        let a = i64::from(self.tri[center as usize & (TRI - 1)]) - 64;
        let four = if K != 0 || DENSE4 {
            let key = (center.wrapping_mul(0x9e37_79b9) >> 12) as usize;
            2 * i64::from(self.four[key] as i8)
        } else {
            0
        };
        let six = if K == 0 {
            0
        } else {
            let h = (x & 0x0000_ffff_ffff_ffff).wrapping_mul(0x9e37_79b9_7f4a_7c15);
            let entry = u16::from_le_bytes(self.extra[(h >> 43) as usize]);
            let hit = (entry as u8) == (h >> 35) as u8;
            i64::from((entry as i16 >> 8) * i16::from(hit))
        };
        a + if DENSE4 {
            four + K * six
        } else {
            K * (four + six)
        }
    }

    #[inline(always)]
    fn segment<const WIDTH: usize, const K: i64, const DENSE4: bool>(&self, b: &[u8]) -> i64 {
        debug_assert_eq!(b.len(), WIDTH + 6);
        let mut result = 0;
        for row in 0..WIDTH / 16 {
            for j in 0..8 {
                let p = row * 16 + 2 * j;
                let point = u64::from_le_bytes(b[p..p + 8].try_into().unwrap());
                result += self.local::<K, DENSE4>(point);
            }
        }
        result
    }
}

#[inline]
fn finish(total: i128, n: usize) -> u64 {
    ((total + 32) >> 6).clamp(1, n as i128) as u64
}

impl Scan<Delta<'_>> {
    /// A diagnostic that evaluates every pair. Keep the regular shortcuts.
    pub fn complete(&self, text: &str) -> u64 {
        let b = text.as_bytes();
        let n = b.len();
        if n == 0 {
            return 0;
        }
        let family = self.base.family();
        if !b[0].is_ascii()
            && let Some(x) = runs::count(text, family.index() as usize, Mode::Fast, n)
        {
            return x;
        }
        if let Some(v) = numbers::candidate(b, family).filter(|v| v.matches(b)) {
            return v.for_family(family, n);
        }
        let body = n.saturating_sub(6) / 2;
        let mut sum = i128::from(self.ends(b, body));
        // Limit the i64 subtotal even for hypothetical multi-petabyte inputs.
        let mut bytes = b;
        const CHUNK: usize = 1 << 30;
        while bytes.len() > CHUNK + 6 {
            sum += i128::from(self.section::<8>(&bytes[..CHUNK + 6]));
            bytes = &bytes[CHUNK..];
        }
        finish(sum + i128::from(self.section::<8>(bytes)), n)
    }

    /// K = 1 is a plain fixed budget. K = 2 or 4 applies corrections in
    /// half or a quarter of sampled windows. Read full text below the cap.
    pub fn multirate<const WIDTH: usize, const K: i64, const DENSE4: bool>(
        &self,
        text: &str,
        cap: usize,
    ) -> u64 {
        const {
            assert!(matches!(WIDTH, 16 | 32 | 64 | 128));
            assert!(matches!(K, 1 | 2 | 4));
        }
        assert!(matches!(cap, 2048 | 4096 | 8192 | 16384));
        let n = text.len();
        let body = n.saturating_sub(6) / 2;
        let take = cap / 2;
        if body <= take {
            return self.complete(text);
        }
        let b = text.as_bytes();
        let family = self.base.family();
        if !b[0].is_ascii()
            && let Some(x) = runs::count(text, family.index() as usize, Mode::Fast, cap)
        {
            return x;
        }
        let windows = cap / WIDTH;
        let slack = (body - take) as u128;
        let shift = 16 + windows.trailing_zeros();
        let chunk = |i: usize| {
            let stratum = (i << 16) + usize::from(ORDER[i].0);
            let delta = (slack * stratum as u128) >> shift;
            let start = i * WIDTH + 2 * delta as usize;
            &b[start..start + WIDTH + 6]
        };
        if let Some(v) = numbers::candidate(b, family).filter(|v| {
            v.matches(&b[..6])
                && v.matches(&b[n - 7..])
                && (0..windows).all(|i| v.matches(chunk(i)))
        }) {
            return v.for_family(family, n);
        }
        let mut sum = 0_i64;
        for i in 0..windows {
            let group = i / K as usize;
            let selected = (i ^ usize::from(ORDER[group].1)) & (K as usize - 1) == 0;
            sum += if selected {
                self.lookup.segment::<WIDTH, K, DENSE4>(chunk(i))
            } else {
                self.lookup.segment::<WIDTH, 0, DENSE4>(chunk(i))
            };
        }
        let ends = i128::from(self.ends(b, body));
        finish(ends + i128::from(sum) * body as i128 / take as i128, n)
    }
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::super::super::Estimator;
    use super::super::{FOUR, SIX};
    use super::*;
    use std::vec;

    #[test]
    fn fixed_sampling_matches_existing_implementation() {
        let mut main = vec![0; TRI + FOUR];
        let mut extra = vec![0; 2 * SIX];
        for (i, x) in main.iter_mut().chain(&mut extra).enumerate() {
            let v = scatter(i as u32) as u8;
            *x = if i < TRI {
                66 + (v & 31)
            } else {
                (v & 15).wrapping_sub(7)
            };
        }
        let base = Estimator::new("o200k").unwrap();
        let scan = Scan::new(base, Delta::new(&main, &extra));
        let text = "A中文 글 123⛄️ There is a new line.\n".repeat(2048);
        for cap in [2048, 4096, 8192, 16384] {
            for i in (0..18).chain(cap - 9..cap + 23).chain([text.len()]) {
                let s = &text[..text.floor_char_boundary(i)];
                let count = scan.tokens::<8>(s, cap);
                assert_eq!(count, scan.multirate::<64, 1, true>(s, cap));
                if s.len() <= cap + 6 {
                    assert_eq!(count, scan.complete(s));
                    assert_eq!(count, scan.multirate::<16, 4, false>(s, cap));
                }
            }
        }
    }

    #[test]
    fn constant_adjustments_have_identical_totals() {
        let mut data = vec![80; TRI + FOUR];
        data[TRI..].fill(3);
        let extra = vec![0; 2 * SIX];
        let s = "cat: café! мова ".repeat(8000);
        let base = Estimator::new("o200k").unwrap();
        let scan = Scan::new(base, Delta::new(&data, &extra));
        let count = scan.complete(&s);
        for cap in [2048, 4096, 8192, 16384] {
            assert_eq!(scan.multirate::<16, 2, false>(&s, cap), count);
            assert_eq!(scan.multirate::<32, 4, false>(&s, cap), count);
            assert_eq!(scan.multirate::<64, 2, true>(&s, cap), count);
            assert_eq!(scan.multirate::<128, 4, true>(&s, cap), count);
        }
    }
}
