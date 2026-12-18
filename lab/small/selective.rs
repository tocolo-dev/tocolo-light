// Use the full detailed rule for short texts. On medium unsampled inputs
// (129..=4103, matching wide's body <= take cutoff), score base + four
// without an unintended full-six island at 4097..=4103. On a long sample,
// one window pays four times the correction for every four windows.
#[inline]
pub(super) fn selective(text: &str) -> u64 {
    if (129..=4103).contains(&text.len()) {
        return pairs(text, 4104, |x| base(x) + correction(x));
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
