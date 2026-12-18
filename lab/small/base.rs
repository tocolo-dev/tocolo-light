#[inline(always)]
fn base(x: u32) -> i64 {
    i64::from(BASE[x as usize & 0xff_ffff]) - 64
}

#[inline(always)]
fn correction(x: u32) -> i64 {
    static TABLE: &[u8; 1 << 20] = include_bytes!("four.bin");
    let index = x.wrapping_mul(0x9e37_79b9) >> 12;
    2 * i64::from(TABLE[index as usize] as i8)
}
