//! Restore the original table on the build host, once per family.
//! The high bit marks a repeated byte. Other packets hold literal bytes.
#![forbid(unsafe_code)]

use std::{env, fs, path::PathBuf};

fn main() {
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    for name in ["base", "direct"] {
        let source = format!("src/{name}.pack");
        if !std::path::Path::new(&source).exists() {
            continue;
        }
        println!("cargo:rerun-if-changed={source}");
        let packed = fs::read(source).unwrap();
        let mut bytes = packed.as_slice();
        let mut table = Vec::with_capacity(1 << 24);
        while let Some((&tag, rest)) = bytes.split_first() {
            let n = usize::from(tag & 127);
            if tag < 128 {
                table.extend_from_slice(&rest[..n + 1]);
                bytes = &rest[n + 1..];
            } else {
                table.resize(table.len() + n + 3, rest[0]);
                bytes = &rest[1..];
            }
            assert!(table.len() <= 1 << 24);
        }
        assert_eq!(table.len(), 1 << 24);
        // Consecutive third-byte values often differ by a constant.
        for i in 65536..table.len() {
            table[i] = table[i].wrapping_add(table[i - 65536]);
        }
        fs::write(out.join(format!("{name}.bin")), table).unwrap();
    }
}
