//! Distinguish uniform runs from arbitrary ASCII digits when a single
//! per-length rate does not describe the tokenizer.
use super::Run;
use crate::Family;

#[inline]
pub(super) fn variable(family: Family) -> bool {
    // Both indices are pinned by the stable model catalog. Verify below.
    matches!(family.index(), 16 | 22)
}

#[inline]
pub(super) fn candidate(bytes: &[u8], family: Family) -> Option<Run> {
    match Run::candidate(bytes) {
        // Preserve the per-byte rate when all digits are identical.
        // A mixture fails the ordinary Byte match and uses local scores.
        Some(Run::Digit) if variable(family) => Some(Run::Byte(bytes[0])),
        other => other,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn only_variable_grouping_changes() {
        for &name in Family::NAMES {
            let f = Family::resolve(name).unwrap();
            let expected = matches!(name, "glm4" | "glm5");
            assert_eq!(variable(f), expected);
            for digit in b'0'..=b'9' {
                let same = [digit; 17];
                let v = candidate(&same, f).unwrap();
                assert!(v.matches(&same));
                assert_eq!(v.matches(b"0123456789"), !expected);
                if expected {
                    assert!(matches!(v,Run::Byte(d) if d==digit));
                }
            }
            for input in [b"A5".as_slice(), b"7 1", b"7a1", b"x", b"====", b"123!"] {
                let old = Run::candidate(input)
                    .filter(|r| r.matches(input))
                    .map(|r| r.for_family(f, input.len()));
                let new = candidate(input, f)
                    .filter(|r| r.matches(input))
                    .map(|r| r.for_family(f, input.len()));
                assert_eq!(new, old);
            }
        }
    }
}
