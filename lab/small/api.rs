//! One tokenizer family, raw UTF-8 text, no allocation or network.
#![no_std]
#![forbid(unsafe_code)]

mod score;

/// Tokenizer family embedded by this build.
pub const FAMILY: &str = include_str!("family.txt");

/// A raw-text estimate. The payload excludes neighboring bytes and end checks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Estimate {
    pub tokens: u64,
    pub family: &'static str,
    pub quality: &'static str,
    pub mode: &'static str,
    pub method: &'static str,
    pub sampled_bytes: usize,
    pub total_bytes: usize,
}

impl Estimate {
    pub fn sampled(&self) -> bool {
        self.sampled_bytes < self.total_bytes
    }
}
