#[inline]
pub(super) fn fast(text: &str) -> u64 {
    pairs(text, 2048, |x| base(x) + correction(x))
}
