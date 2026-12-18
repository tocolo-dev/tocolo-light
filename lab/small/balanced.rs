#[inline]
pub(super) fn balanced(text: &str) -> u64 {
    wide(text, 64, |_, b| section::<16>(b, |x| detail(x, 1)))
}
