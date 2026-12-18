// One offline prediction for both token starts. Fitted independently of Fast.
#[inline]
pub(super) fn direct(text: &str) -> u64 {
    pairs(text, 4096, |x| {
        i64::from(DIRECT[x as usize & 0xff_ffff]) - 64
    })
}
