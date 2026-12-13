//! Claude and DashScope use Unicode 16 normalization. Cargo can select newer
//! NFC tables for a downstream application. An unassigned scalar in the
//! reference alphabet separates normalization runs and passes through verbatim.
//! <https://www.unicode.org/policies/stability_policy.html#Normalization>
use unicode_general_category::{GeneralCategory, get_general_category};
use unicode_normalization::{self as u, UnicodeNormalization};

const _: () = assert!(
    unicode_general_category::UNICODE_VERSION.0 == 16,
    "unicode16 requires unicode-general-category tables pinned to Unicode 16"
);

#[inline]
fn opaque(ch: char) -> bool {
    u::UNICODE_VERSION.0 > 16 && get_general_category(ch) == GeneralCategory::Unassigned
}

pub(super) fn combining_class(ch: char) -> u8 {
    if opaque(ch) {
        0
    } else {
        u::char::canonical_combining_class(ch)
    }
}

// NUL is a starter with no compositions. It is only used in the quick
// check, never in the normalized output.
pub(super) fn quick(chars: impl Iterator<Item = char>) -> u::IsNormalized {
    u::is_nfc_quick(chars.map(|ch| if opaque(ch) { '\0' } else { ch }))
}

pub(super) fn nfc(text: &str) -> impl Iterator<Item = char> + '_ {
    text.split_inclusive(opaque).flat_map(|part| {
        let boundary = part.chars().next_back().filter(|&ch| opaque(ch));
        let end = part.len() - boundary.map_or(0, char::len_utf8);
        part[..end].nfc().chain(boundary)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalization_stops_at_unassigned_scalars() {
        // U+05C8 is a combining character in Unicode 18 and inert in 16.
        // Retain adjacent decomposed accents, Hangul composition and NULs.
        assert_eq!(combining_class('\u{5c8}'), 0);
        let s = "e\u{5c8}\u{301}e\u{301}\0\u{5c8}\u{5c8}가";
        assert_eq!(
            nfc(s).collect::<String>(),
            "e\u{5c8}\u{301}é\0\u{5c8}\u{5c8}가"
        );
        assert_eq!(quick("x\u{5c8}".chars()), u::IsNormalized::Yes);
    }
}
