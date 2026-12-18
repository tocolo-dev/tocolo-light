// Use the full detailed rule for short texts. On a long sample,
// one window pays four times the correction for every four windows.
#[inline]
pub(super) fn selective(text: &str) -> u64 {
    if (129..=4096).contains(&text.len()) {
        return pairs(text, 4096, |x| base(x) + correction(x));
    }
    wide(text, 32, |i, b| {
        let selected = phase(0x10_0000 + (i / 4) as u32) as usize;
        if (i ^ selected) & 3 == 0 {
            section::<16>(b, |x| detail(x, 4))
        } else {
            section::<16>(b, |x| base((x >> 8) as u32))
        }
    })
}
