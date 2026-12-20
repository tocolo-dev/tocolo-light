//! Editing experiment. Each maximal repeated scalar has one local correction.
//! Only the two runs touching a join can change. No input bytes are retained
//! beyond the five needed at either end to rescore a join.
use super::{
    Estimate, Estimator, FamTables, Fragment, JoinError, Mode, Pattern, Profile, read6, runs,
    variable_digits,
};

const START: usize = 24;
const END: usize = 64;

/// Method identifier for the edit experiment.
pub const EDIT_METHOD: &str = "tocolo-light-v3-editable";

/// A composable, full-coverage estimate for an editor or a prompt template.
///
/// The summary stores a single sum over all byte alignments and the lengths
/// of the two outer runs of equal scalars. Arbitrary UTF-8 concatenation
/// requires no access to the original text. Preparation is linear, joining
/// two prepared summaries and reading the result both take constant work.
/// This does not compute exact tokens. Local errors can accumulate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Editable {
    sum: i128,
    bytes: usize,
    prefix: usize,
    suffix: usize,
    first: char,
    last: char,
    head: [u8; 5],
    tail: [u8; 5],
    profile: Profile,
    digits: bool,
}

impl Estimator {
    /// Summarize a whole string for subsequent editing. Ignores the sampling mode.
    pub fn editable(self, text: &str) -> Editable {
        let fragment = self.prepare(text);
        let first = text.chars().next().unwrap_or('\0');
        let last = text.chars().next_back().unwrap_or('\0');
        let prefix = text.len() - text.trim_start_matches(first).len();
        let suffix = if prefix == text.len() {
            prefix
        } else {
            text.len() - text.trim_end_matches(last).len()
        };
        let f = FamTables::for_profile(self.profile);
        let extra = if prefix == text.len() {
            correction(self.profile, &f, first, prefix)
        } else {
            corrections(text, self.profile, &f)
        };
        Editable {
            sum: fragment.interior[0] + fragment.interior[1] + extra,
            bytes: text.len(),
            prefix,
            suffix,
            first,
            last,
            head: fragment.head,
            tail: fragment.tail,
            profile: self.profile,
            digits: fragment.pattern == Some(Pattern::Digit),
        }
    }
}

impl Editable {
    fn pattern(&self) -> Option<Pattern> {
        if self.bytes == 0 {
            return None;
        }
        if self.digits {
            return Some(Pattern::Digit);
        }
        if self.prefix != self.bytes {
            return None;
        }
        Some(if self.first.is_ascii() {
            Pattern::Byte(self.first as u8)
        } else {
            Pattern::Scalar(self.first)
        })
    }

    // Reuse v3's handling of boundary windows. The two slots are added before
    // reading an averaged count, so their individual parities do not matter.
    fn as_fragment(&self) -> Fragment {
        Fragment {
            profile: self.profile,
            bytes: self.bytes,
            head: self.head,
            tail: self.tail,
            interior: [self.sum, 0],
            pattern: self.pattern(),
        }
    }

    /// The resolved tokenizer family or Universal profile.
    pub const fn profile(&self) -> Profile {
        self.profile
    }

    /// Number of original UTF-8 bytes summarized.
    pub const fn total_bytes(&self) -> usize {
        self.bytes
    }

    /// The estimated raw-text count, with the same reading cost at any length.
    pub fn tokens(&self) -> u64 {
        self.as_fragment().averaged_tokens()
    }

    /// Return the count with the experimental method and coverage.
    pub fn estimate(&self) -> Estimate {
        Estimate {
            tokens: self.tokens(),
            quality: "estimate",
            method: EDIT_METHOD,
            family: self.profile,
            mode: Mode::Full,
            total_bytes: self.bytes,
            sampled_bytes: self.bytes,
        }
    }

    /// Join adjacent UTF-8 pieces with no inserted delimiter. The result
    /// agrees with preparing their concatenation, including runs across seams.
    pub fn join(self, right: Self) -> Result<Self, JoinError> {
        let joined = self.as_fragment().join(right.as_fragment())?;
        if self.bytes == 0 {
            return Ok(right);
        }
        if right.bytes == 0 {
            return Ok(self);
        }
        let mut out = Self {
            sum: joined.interior[0] + joined.interior[1],
            bytes: joined.bytes,
            prefix: self.prefix,
            suffix: right.suffix,
            first: self.first,
            last: right.last,
            head: joined.head,
            tail: joined.tail,
            profile: self.profile,
            digits: self.digits && right.digits,
        };
        if self.last == right.first {
            let total = self.suffix + right.prefix;
            if self.prefix == self.bytes {
                out.prefix = total
            }
            if right.suffix == right.bytes {
                out.suffix = total
            }
            if total > START {
                let f = FamTables::for_profile(self.profile);
                let cost = |n| correction(self.profile, &f, self.last, n);
                out.sum += cost(total) - cost(self.suffix) - cost(right.prefix);
            }
        }
        Ok(out)
    }

    /// Replace the gap between two summaries with a new string.
    pub fn splice(self, insert: &str, suffix: Self) -> Result<Self, JoinError> {
        if self.profile != suffix.profile {
            return Err(JoinError::DifferentFamily);
        }
        self.join(Estimator::from_profile(self.profile).editable(insert))?
            .join(suffix)
    }
}

// A run of one UTF-8 scalar is periodic with width 1..=4. At most four
// interior scores and five padded boundary scores determine the standalone
// estimate even for a run spanning millions of bytes.
fn correction(profile: Profile, f: &FamTables<'_>, ch: char, n: usize) -> i128 {
    if n <= START {
        return 0;
    }
    let w = ch.len_utf8();
    let target = if ch.is_ascii() {
        let pattern = if ch.is_ascii_digit() && !variable_digits(profile) {
            Pattern::Digit
        } else {
            Pattern::Byte(ch as u8)
        };
        i128::from(pattern.count(profile, 768).unwrap()) * 8192 * n as i128 / 768
    } else if let Some(rate) = runs::scalar_rate(profile.index() as usize, ch) {
        i128::from(rate) * 8192 * (n / w) as i128 / 48
    } else {
        return 0;
    };
    let mut raw = [0; 4];
    let mut repeated = [0; 12];
    let unit = ch.encode_utf8(&mut raw).as_bytes();
    for block in repeated.chunks_exact_mut(w) {
        block.copy_from_slice(unit)
    }
    let mut sum = 4096_i128;
    for j in 0..w {
        let count = (n - 5 - j).div_ceil(w);
        sum += i128::from(f.full_4096(read6(&repeated[j..]))) * count as i128;
    }
    let mut l = [255; 7];
    l[2..].copy_from_slice(&repeated[..5]);
    let mut r = [255; 8];
    r[..5].copy_from_slice(&repeated[7..]);
    for window in l.windows(6).chain(r.windows(6)) {
        sum += i128::from(f.full_4096(read6(window)));
    }
    // Replace just the isolated run's raw contribution. Surrounding windows
    // stay in the original sum. Fade in smoothly, without switching modes.
    (target - sum) * (n.min(END) - START) as i128 / (END - START) as i128
}

fn corrections(text: &str, profile: Profile, f: &FamTables<'_>) -> i128 {
    let bytes = text.as_bytes();
    let mut pos = 0;
    let mut sum = 0;
    while pos + 8 <= bytes.len() {
        let word = u64::from_le_bytes(bytes[pos..pos + 8].try_into().unwrap());
        if word as u32 != (word >> 32) as u32 && (word ^ (word >> 24)) & 0xff_ffff_ffff != 0 {
            // No 1-, 2-, 3- or 4-byte period. Any run long enough to
            // qualify must contain the next probe or start after it.
            pos += START - 7;
            continue;
        }
        let at = text.floor_char_boundary(pos);
        let ch = text[at..].chars().next().unwrap();
        let left = text[..at].trim_end_matches(ch).len();
        let right = bytes.len() - text[at..].trim_start_matches(ch).len();
        sum += correction(profile, f, ch, right - left);
        pos = right;
    }
    sum
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    use crate::v3::UNIVERSAL_INDEX;
    use std::{format, string::String};

    #[test]
    fn fits_in_one_cache_line() {
        assert!(core::mem::size_of::<Editable>() <= 64);
    }
    #[test]
    fn matches_fresh_at_every_seam() {
        for i in 0..=UNIVERSAL_INDEX {
            let e = Estimator::from_profile(Profile::from_index(i).unwrap());
            for token in [" ", "\t", "0", "1", "a", "ß", "文", "🙂", "\u{10ffff}"] {
                let s = format!(
                    "x{}{} {}a{}!?{}",
                    token.repeat(9),
                    token.repeat(14),
                    token.repeat(32),
                    token.repeat(97),
                    token.repeat(48)
                );
                let full = e.editable(&s);
                assert_eq!(full.profile(), e.profile());
                assert_eq!(full.total_bytes(), s.len());
                assert_eq!(full.tokens(), full.estimate().tokens);
                assert!(!full.estimate().sampled());
                assert_eq!(full.estimate().method, EDIT_METHOD);
                for (n, _) in s.char_indices().step_by(5).chain([(s.len(), '\0')]) {
                    let a = e.editable(&s[..n]);
                    let b = e.editable(&s[n..]);
                    assert_eq!(a.join(b).unwrap(), full);
                    let k = s.ceil_char_boundary(n + (s.len() - n) / 2);
                    assert_eq!(a.splice(&s[n..k], e.editable(&s[k..])).unwrap(), full);
                }
                for len in [1, 5, 8, 20, 23, 24, 25, 30, 63, 64, 65, 100] {
                    let run = token.repeat(len);
                    let expected = e.editable(&run);
                    assert_eq!(expected.tokens(), e.prepare(&run).averaged_tokens());
                    let bit = e.editable(token);
                    let mut result = e.editable("");
                    for _ in 0..len {
                        result = result.join(bit).unwrap()
                    }
                    assert_eq!(result, expected);
                }
            }
        }
    }

    #[test]
    fn probes_find_the_same_runs_as_a_scalar_scan() {
        let profile = Profile::Universal;
        let f = FamTables::for_profile(profile);
        let mut input = String::new();
        let mut state = 0xdecafbad_u32;
        let mut expected = 0;
        let mut previous = None;
        for _ in 0..1000 {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            let ch = ['a', ' ', '7', 'ß', '🌲', '文', '\t', '\u{200d}'][(state >> 29) as usize];
            if Some(ch) == previous {
                continue;
            }
            previous = Some(ch);
            let n = (state % 73 + 1) as usize;
            for _ in 0..n {
                input.push(ch)
            }
            expected += correction(profile, &f, ch, n * ch.len_utf8());
        }
        assert_eq!(corrections(&input, profile, &f), expected);
    }

    #[test]
    fn incompatible_profiles_and_length_overflow_are_rejected() {
        let a = Estimator::universal().editable("");
        let b = Estimator::new("gpt-4o").unwrap().editable("0");
        assert_eq!(a.join(b), Err(JoinError::DifferentFamily));
        assert_eq!(a.splice("a", b), Err(JoinError::DifferentFamily));
        let mut wide = b;
        for _ in 1..usize::BITS {
            wide = wide.join(wide).unwrap();
        }
        assert_eq!(wide.join(wide), Err(JoinError::LengthOverflow));
        assert!(wide.tokens() > 0);
    }
}
