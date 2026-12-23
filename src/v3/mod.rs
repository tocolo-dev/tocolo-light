//! Unified all-26 (+ model-agnostic [`Profile::Universal`]) raw-text token estimator
//! with a 192 KiB L2-resident long-text core (`Pair2 + Tagged Four64`), compact
//! short-text precision (`Words128K` + `ShortTri32`), single-buffer grouped reads,
//! and embedded uniform-run protection.
//!
//! All five modes (`Tiny`, `Fast`, `Selective`, `Balanced`, `Full`), plus
//! zero-allocation append-only [`Stream`] (with O(1) [`Stream::resume`]) and O(1)
//! associative [`Fragment`] composition (with parity-invariant [`Fragment::averaged_tokens`]),
//! share one compact table set covering all 26 model families (including all 7
//! closed-source frontier proxy families) plus a zero-disk-cost [`Profile::Universal`]
//! frontier median.
//!
//! ```
//! use tocolo_light::v3::{self, Estimator, Mode};
//!
//! // No-arg model-agnostic drop-in replacement for chars / 4:
//! let quick = v3::tokens("hello world");
//! assert!(quick >= 2);
//!
//! // Model-aware estimation (resolves full IDs or shorthands, falling back to Universal):
//! let counter = Estimator::for_model("gpt-4o");
//! let result = counter.estimate("hello world");
//! assert_eq!(result.quality, "estimate");
//! assert_eq!(result.method, "tocolo-light-v3");
//! assert!(!result.sampled());
//!
//! let mut stream = counter.stream();
//! stream.push("hello ");
//! stream.push("world");
//! assert_eq!(stream.tokens(), counter.with_mode(Mode::Full).tokens("hello world"));
//!
//! // Resume in O(1) from a known raw-prefix token count (reads only final 3 bytes):
//! let mut resumed = counter.resume("hello ", 2).unwrap();
//! resumed.push("world");
//! assert!(resumed.tokens() >= 2);
//! ```
use crate::{Family, UnknownModel, runs, sample::Run};
use core::fmt;

/// Identifier for the third generation of unified raw-text scoring tables.
pub const METHOD: &str = "tocolo-light-v3";

/// Scoring method for a [`Fragment`] averaged across both byte alignments.
pub const AVERAGED_METHOD: &str = "tocolo-light-v3-averaged";

/// Stable profile index reserved for [`Profile::Universal`] in the v3 C ABI (`26`).
pub const UNIVERSAL_INDEX: u8 = Family::NAMES.len() as u8;

#[cfg(feature = "v3")]
const ROWS: usize = Family::NAMES.len() + 1;
#[cfg(not(feature = "v3"))]
const ROWS: usize = 1;
/// Stable profile indices for the 10 frontier families used by [`tokens_range`]
/// and [`Profile::Universal`] (`o200k`, `claude-modern`, `gemma4`, `gemini4`,
/// `llama4`, `qwen4`, `deepseek`, `kimi`, `grok`, `mistral-large`).
#[cfg(feature = "v3")]
pub const FRONTIER_INDICES: [u8; 10] = [0, 3, 5, 6, 8, 11, 12, 15, 17, 21];
const PAIRS: usize = 1 << 16;
const S4: usize = 1 << 16;
#[cfg(feature = "v3")]
const S3: usize = 1 << 15;
#[cfg(feature = "v3")]
const SW: usize = 1 << 17;
#[cfg(feature = "v3")]
const WORD_BUCKETS: usize = SW / 4;
#[cfg(feature = "v3")]
const WORD_BUCKET_SHIFT: u32 = 49;
#[cfg(feature = "v3")]
const WORD_STRIDE: usize = SW / 2;
const FAM_STRIDE: usize = PAIRS + S4;
#[cfg(feature = "v3")]
const MULT64: u64 = 0x9e37_79b9_7f4a_7c15;
const MULT32: u32 = 0x9e37_79b9;
#[cfg(feature = "v3")]
const SHORT: usize = 128;
#[cfg(feature = "v3")]
const SHORT_SELECTIVE: usize = 192;
#[cfg(feature = "v3")]
const SHORT_BALANCED: usize = 256;
#[cfg(feature = "v3")]
const MEDIUM_TRI: usize = 512;
const MIX24_WINDOWS: usize = 1536;
const MIX24_WIDTH: usize = 16;
const MIX24_BYTES: usize = MIX24_WINDOWS * MIX24_WIDTH;
const BAL32_WINDOWS: usize = 2048;
const BAL32_WIDTH: usize = 16;
const BAL32_BYTES: usize = BAL32_WINDOWS * BAL32_WIDTH;

#[repr(C, align(64))]
struct Aligned<const N: usize>([u8; N]);

static FOUR_TAGS: Aligned<S4> = Aligned(*include_bytes!(concat!(
    env!("OUT_DIR"),
    "/v3_four_tags.bin"
)));
#[cfg(feature = "v3")]
static TRI_TAGS: Aligned<S3> = Aligned(*include_bytes!(concat!(
    env!("OUT_DIR"),
    "/v3_tri_tags.bin"
)));
#[cfg(feature = "v3")]
static WORD_QUADS: Aligned<{ WORD_BUCKETS * 8 }> = Aligned(*include_bytes!(concat!(
    env!("OUT_DIR"),
    "/v3_word_quads.bin"
)));
static FAMS: Aligned<{ ROWS * FAM_STRIDE }> =
    Aligned(*include_bytes!(concat!(env!("OUT_DIR"), "/v3_fams.bin")));
#[cfg(feature = "v3")]
static TRIS: Aligned<{ Family::NAMES.len() * S3 }> =
    Aligned(*include_bytes!(concat!(env!("OUT_DIR"), "/v3_tris.bin")));
#[cfg(feature = "v3")]
static WORDS: Aligned<{ Family::NAMES.len() * WORD_STRIDE }> =
    Aligned(*include_bytes!(concat!(env!("OUT_DIR"), "/v3_words.bin")));
static REPEAT: Aligned<{ ROWS * 256 * 2 }> =
    Aligned(*include_bytes!(concat!(env!("OUT_DIR"), "/v3_repeat.bin")));

/// Sampling and scoring policy for the unified v3 estimator.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Mode {
    /// Score `Pair2 + Four64` on up to 512 bytes for ultra-low-latency previews.
    Tiny = 3,
    /// Score `Pair2 + Four64` on up to 2,048 bytes.
    Fast = 1,
    /// Default sweet spot: `Words128K` + `ShortTri32` on short prompts (`<=512 B`),
    /// exact `Pair2 + Four64` up to 4,103 bytes, then L2-resident grouped sampling
    /// (`4 KiB` / `16 KiB` / `24 KiB` above 128 KiB) with embedded-run protection.
    #[default]
    Selective = 4,
    /// Higher-coverage mode: extends `Words128K` precision to `<=256 B` and raises
    /// stratified sampling (`8 KiB` / `24 KiB` / `32 KiB` above 128 KiB) for extra
    /// accuracy on medium prompts and heterogeneous mega-documents.
    Balanced = 0,
    /// Score `Pair2 + Four64` across every byte (still an estimate; matches [`Stream`]
    /// and [`Fragment`] bit-for-bit).
    Full = 2,
}

impl Mode {
    /// Lowercase name used in the CLI and metadata.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Tiny => "tiny",
            Self::Fast => "fast",
            Self::Selective => "selective",
            Self::Balanced => "balanced",
            Self::Full => "full",
        }
    }

    /// Number of payload bytes scored for an input of UTF-8 byte length `len`.
    pub const fn payload(self, len: usize) -> usize {
        match self {
            Self::Tiny => {
                if len.saturating_sub(3) / 2 <= 256 {
                    len
                } else {
                    512
                }
            }
            Self::Fast => {
                if len.saturating_sub(3) / 2 <= 1024 {
                    len
                } else {
                    2048
                }
            }
            Self::Selective => {
                if len >= 131_072 {
                    MIX24_BYTES
                } else {
                    let cap = if len < 32_768 { 4096 } else { 16_384 };
                    if len.saturating_sub(6) / 2 <= cap / 2 {
                        len
                    } else {
                        cap
                    }
                }
            }
            Self::Balanced => {
                if len >= 131_072 {
                    BAL32_BYTES
                } else if len >= 32_768 {
                    MIX24_BYTES
                } else if len.saturating_sub(6) / 2 <= 4096 {
                    len
                } else {
                    8192
                }
            }
            Self::Full => len,
        }
    }
}

/// Target profile for v3 estimation: either the model-agnostic
/// [`Profile::Universal`] frontier median or a specific calibrated [`Family`].
///
/// With only `universal-only` enabled, strict resolution rejects named families.
/// Infallible constructors taking a family or profile use and report
/// [`Profile::Universal`] because it is the only v3 table in that build.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Profile {
    /// Model-agnostic frontier median derived across ten modern frontier
    /// families. Optimal when the target model is unknown or varies.
    #[default]
    Universal,
    /// A specific calibrated model family.
    Family(Family),
}

impl Profile {
    // Family values remain constructible through the v1 catalog in slim builds.
    // Store the profile we can actually score and restore from a snapshot.
    const fn scoring_profile(self) -> Self {
        if cfg!(feature = "v3") {
            self
        } else {
            Self::Universal
        }
    }

    /// Canonical lowercase name (`"universal"` or the family name).
    pub const fn name(self) -> &'static str {
        match self {
            Self::Universal => "universal",
            Self::Family(family) => family.name(),
        }
    }

    /// Underlying specific [`Family`], or `None` for [`Profile::Universal`].
    pub const fn family(self) -> Option<Family> {
        match self {
            Self::Universal => None,
            Self::Family(family) => Some(family),
        }
    }

    /// Stable zero-based profile index (`0..26` for families, `26` for [`Profile::Universal`]).
    pub const fn index(self) -> u8 {
        match self {
            Self::Universal => UNIVERSAL_INDEX,
            Self::Family(family) => family.index(),
        }
    }

    /// Look up a profile index (`0..=26`), rejecting unknown values.
    pub const fn from_index(index: u8) -> Option<Self> {
        if index == UNIVERSAL_INDEX {
            Some(Self::Universal)
        } else {
            #[cfg(feature = "v3")]
            {
                if let Some(family) = Family::from_index(index) {
                    Some(Self::Family(family))
                } else {
                    None
                }
            }
            #[cfg(not(feature = "v3"))]
            {
                None
            }
        }
    }

    /// Strictly resolve a model ID, family shorthand, `"universal"`, or `"auto"`.
    pub fn resolve(name: &str) -> Result<Self, UnknownModel> {
        if name.eq_ignore_ascii_case("universal") || name.eq_ignore_ascii_case("auto") {
            Ok(Self::Universal)
        } else {
            #[cfg(feature = "v3")]
            {
                Family::resolve(name).map(Self::Family)
            }
            #[cfg(not(feature = "v3"))]
            {
                Err(UnknownModel)
            }
        }
    }

    /// Flexibly resolve any model name without failing: trims whitespace, tries
    /// exact lookup and provider/family prefix heuristics, and falls back to
    /// [`Profile::Universal`] when unrecognized or empty.
    pub fn resolve_loose(name: &str) -> Self {
        let s = name.trim_ascii();
        if s.is_empty() || s.eq_ignore_ascii_case("universal") || s.eq_ignore_ascii_case("auto") {
            return Self::Universal;
        }
        #[cfg(feature = "v3")]
        {
            Family::resolve_loose(s).map_or(Self::Universal, Self::Family)
        }
        #[cfg(not(feature = "v3"))]
        {
            Self::Universal
        }
    }
}

impl From<Family> for Profile {
    fn from(family: Family) -> Self {
        Self::Family(family)
    }
}

/// A count with its actual mode, profile, and sampling metadata.
pub type Estimate = crate::Estimate<Mode, Profile>;

/// Failure when combining two [`Fragment`] summaries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JoinError {
    /// Fragments were prepared for different model profiles.
    DifferentFamily,
    /// Combined byte length exceeded `usize::MAX`.
    LengthOverflow,
}

impl fmt::Display for JoinError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DifferentFamily => {
                f.write_str("cannot join v3 fragments from different profiles")
            }
            Self::LengthOverflow => f.write_str("combined v3 fragment length overflows usize"),
        }
    }
}

impl core::error::Error for JoinError {}

/// A reusable, thread-safe v3 counter. Defaults to [`Profile::Universal`] and [`Mode::Selective`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Estimator {
    profile: Profile,
    mode: Mode,
}

// Resolve a user's AsRef once, before classifying lengths. The trait
// allows different borrows on successive calls. Every scoring pass must see
// the same text as the classifier, even for interior-mutable inputs.
#[cfg(feature = "v3")]
#[inline(never)]
fn for_each_tile<'a, const TILE: usize, S: AsRef<str>, T>(
    texts: &'a [S],
    out: &mut [T],
    mut score: impl FnMut(&[&'a str], &mut [T]),
) {
    // Keep the scratch frame out of the scalar and Universal paths.
    let scratch: &mut [&str] = if texts.len() <= 32 {
        &mut [""; 32]
    } else {
        &mut [""; TILE]
    };
    for (items, dest) in texts.chunks(TILE).zip(out.chunks_mut(TILE)) {
        let tile = &mut scratch[..items.len()];
        for (slot, text) in tile.iter_mut().zip(items) {
            *slot = text.as_ref();
        }
        score(tile, dest);
    }
}

impl Estimator {
    /// Construct a model-agnostic estimator using [`Profile::Universal`] and [`Mode::Selective`].
    pub const fn universal() -> Self {
        Self {
            profile: Profile::Universal,
            mode: Mode::Selective,
        }
    }

    /// Strictly resolve a supported model ID, family shorthand, `"universal"`, or `"auto"`.
    pub fn new(model: &str) -> Result<Self, UnknownModel> {
        Profile::resolve(model).map(Self::from_profile)
    }

    /// Flexibly resolve a model name using exact lookup, provider/family prefix
    /// rules, and fallback to [`Profile::Universal`]. Never fails.
    pub fn for_model(model: &str) -> Self {
        Self::from_profile(Profile::resolve_loose(model))
    }

    /// Use an already resolved family with [`Mode::Selective`].
    pub const fn from_family(family: Family) -> Self {
        Self::from_profile(Profile::Family(family))
    }

    /// Use an already resolved [`Profile`] with [`Mode::Selective`].
    pub const fn from_profile(profile: Profile) -> Self {
        Self {
            profile: profile.scoring_profile(),
            mode: Mode::Selective,
        }
    }

    /// Return a copy using the requested scoring mode.
    #[must_use]
    pub const fn with_mode(self, mode: Mode) -> Self {
        Self { mode, ..self }
    }

    /// Get the resolved scoring [`Profile`].
    pub const fn profile(self) -> Profile {
        self.profile
    }

    /// Get the resolved specific [`Family`], or `None` when using [`Profile::Universal`].
    pub const fn family(self) -> Option<Family> {
        self.profile.family()
    }

    /// Get the scoring mode.
    pub const fn mode(self) -> Mode {
        self.mode
    }

    /// Estimate raw-text tokens without allocating or constructing token IDs.
    pub fn tokens(self, text: &str) -> u64 {
        let n = text.len();
        if n == 0 {
            return 0;
        }
        match self.mode {
            Mode::Selective => {
                #[cfg(feature = "v3")]
                {
                    if self.profile == Profile::Universal {
                        score_universal_main(text, false)
                    } else if n <= SHORT {
                        score_main_short(text, self.profile)
                    } else if n <= SHORT_SELECTIVE {
                        score_main_short_256(text, self.profile)
                    } else if n <= MEDIUM_TRI {
                        score_main_medium(text, self.profile)
                    } else {
                        score_main_long(text, self.profile, false)
                    }
                }
                #[cfg(not(feature = "v3"))]
                {
                    score_universal_main(text, false)
                }
            }
            Mode::Balanced => {
                #[cfg(feature = "v3")]
                {
                    if self.profile == Profile::Universal {
                        score_universal_main(text, true)
                    } else if n <= SHORT {
                        score_main_short(text, self.profile)
                    } else if n <= SHORT_BALANCED {
                        score_main_short_256(text, self.profile)
                    } else if n <= MEDIUM_TRI {
                        score_main_medium(text, self.profile)
                    } else {
                        score_main_long(text, self.profile, true)
                    }
                }
                #[cfg(not(feature = "v3"))]
                {
                    score_universal_main(text, true)
                }
            }
            Mode::Tiny => score_fast(text, self.profile, 512),
            Mode::Fast => score_fast(text, self.profile, 2048),
            Mode::Full => score_full(text, self.profile),
        }
    }

    /// Estimate raw-text tokens for a slice of strings into `out` with zero heap
    /// allocation, returning the number of items written (`texts.len().min(out.len())`).
    ///
    /// Each written item borrows its text once, including in multi-pass modes.
    /// In [`Mode::Selective`] and [`Mode::Balanced`], named batches of 128 or more items
    /// use 3-pass L2-tiled scheduling (in 128-item tiles: short `Words128K` pass,
    /// medium `ShortTri32` pass, long `192 KiB` core pass) to maximize L1/L2 cache
    /// residency and branch predictability while staying 100% bit-exact with
    /// [`Self::tokens`].
    pub fn tokens_batch_into<S: AsRef<str>>(self, texts: &[S], out: &mut [u64]) -> usize {
        let count = texts.len().min(out.len());
        if count == 0 {
            return 0;
        }
        let texts = &texts[..count];
        let out = &mut out[..count];
        match self.mode {
            Mode::Selective | Mode::Balanced if self.profile == Profile::Universal => {
                let balanced = self.mode == Mode::Balanced;
                for (dst, item) in out.iter_mut().zip(texts.iter()) {
                    let s = item.as_ref();
                    *dst = if s.is_empty() {
                        0
                    } else {
                        score_universal_main(s, balanced)
                    };
                }
            }
            #[cfg(feature = "v3")]
            Mode::Selective | Mode::Balanced if count >= 128 => {
                const TILE: usize = 128;
                let balanced = self.mode == Mode::Balanced;
                let short_cap = if balanced {
                    SHORT_BALANCED
                } else {
                    SHORT_SELECTIVE
                };
                for_each_tile::<TILE, _, _>(texts, out, |t_tile, o_tile| {
                    // Pass 1: empty & short (`<= short_cap`), keeping WORD_QUADS + WORDS hot.
                    for (dst, &s) in o_tile.iter_mut().zip(t_tile) {
                        let n = s.len();
                        if n == 0 {
                            *dst = 0;
                        } else if n <= SHORT {
                            *dst = score_main_short(s, self.profile);
                        } else if n <= short_cap {
                            *dst = score_main_short_256(s, self.profile);
                        }
                    }
                    // Pass 2: medium (`short_cap < n <= 512`), keeping TRIS + Pair2 + Four64 hot.
                    for (dst, &s) in o_tile.iter_mut().zip(t_tile) {
                        let n = s.len();
                        if n > short_cap && n <= MEDIUM_TRI {
                            *dst = score_main_medium(s, self.profile);
                        }
                    }
                    // Pass 3: long (`n > 512`), keeping only the 192 KiB core hot in L1D/L2.
                    for (dst, &s) in o_tile.iter_mut().zip(t_tile) {
                        if s.len() > MEDIUM_TRI {
                            *dst = score_main_long(s, self.profile, balanced);
                        }
                    }
                });
            }
            Mode::Tiny => {
                for (dst, item) in out.iter_mut().zip(texts.iter()) {
                    let s = item.as_ref();
                    *dst = if s.is_empty() {
                        0
                    } else {
                        score_fast(s, self.profile, 512)
                    };
                }
            }
            Mode::Fast => {
                for (dst, item) in out.iter_mut().zip(texts.iter()) {
                    let s = item.as_ref();
                    *dst = if s.is_empty() {
                        0
                    } else {
                        score_fast(s, self.profile, 2048)
                    };
                }
            }
            Mode::Selective => {
                for (dst, item) in out.iter_mut().zip(texts.iter()) {
                    let s = item.as_ref();
                    *dst = if s.is_empty() {
                        0
                    } else {
                        score_main(s, self.profile, false)
                    };
                }
            }
            Mode::Balanced => {
                for (dst, item) in out.iter_mut().zip(texts.iter()) {
                    let s = item.as_ref();
                    *dst = if s.is_empty() {
                        0
                    } else {
                        score_main(s, self.profile, true)
                    };
                }
            }
            Mode::Full => {
                for (dst, item) in out.iter_mut().zip(texts.iter()) {
                    let s = item.as_ref();
                    *dst = if s.is_empty() {
                        0
                    } else {
                        score_full(s, self.profile)
                    };
                }
            }
        }
        count
    }

    /// Estimate tokens and report sampling metadata.
    pub fn estimate(self, text: &str) -> Estimate {
        Estimate {
            tokens: self.tokens(text),
            quality: "estimate",
            method: METHOD,
            family: self.profile,
            mode: self.mode,
            sampled_bytes: self.mode.payload(text.len()),
            total_bytes: text.len(),
        }
    }

    /// Start a zero-allocation append-only streaming estimator for this profile.
    /// Its count matches [`Mode::Full`] bit-for-bit across arbitrary UTF-8 chunks.
    pub const fn stream(self) -> Stream {
        Stream::from_profile(self.profile)
    }

    /// Start a zero-allocation incremental [`ByteStream`] that accepts raw UTF-8
    /// byte chunks split across multi-byte codepoint boundaries.
    pub const fn byte_stream(self) -> ByteStream {
        ByteStream::from_profile(self.profile)
    }

    /// Resume a zero-allocation append-only stream in O(1) time from an externally
    /// known raw-text token count of `prefix` (reads only `prefix.len()` and its
    /// final 3 bytes).
    ///
    /// Returns `None` if emptiness disagrees with `known_tokens == 0` or if
    /// `known_tokens > prefix.len() as u64`.
    pub fn resume(self, prefix: &str, known_tokens: u64) -> Option<Stream> {
        Stream::resume_from_profile(self.profile, prefix, known_tokens)
    }

    /// Pre-score a static UTF-8 fragment once for O(1) reuse and splicing.
    pub fn prepare(self, text: &str) -> Fragment {
        Fragment::from_profile(self.profile, text)
    }

    /// Return `true` when the estimated token count does not exceed `max_tokens`.
    ///
    /// Takes O(1) time without scanning `text` whenever `text.len() <= max_tokens`
    /// because every estimated count is bounded above by the UTF-8 byte length.
    #[inline]
    pub fn fits(self, text: &str, max_tokens: u64) -> bool {
        (text.len() as u64) <= max_tokens || self.tokens(text) <= max_tokens
    }

    /// Find the UTF-8 byte length of a prefix whose [`Mode::Full`] token estimate
    /// stays within `max_tokens`, in a single O(result) pass with zero allocations
    /// (never scanning beyond the budget plus a 16-byte non-monotone lookahead).
    ///
    /// Always satisfies `self.with_mode(Mode::Full).tokens(&text[..cut]) <= max_tokens`
    /// and resolves brief right-edge sentinel dips (where adding 1–2 characters lowers
    /// the rounded count back within budget).
    /// Because estimates can also decrease farther ahead, a longer prefix may fit.
    pub fn prefix_within_tokens(self, text: &str, max_tokens: u64) -> usize {
        self.prefix_within_tokens_inner(text, max_tokens).0
    }

    fn prefix_within_tokens_inner(self, text: &str, max_tokens: u64) -> (usize, i128, bool) {
        if max_tokens == 0 || text.is_empty() {
            return (0, 0, false);
        }
        if (text.len() as u64) <= max_tokens {
            return (text.len(), 0, true);
        }
        let b = text.as_bytes();
        let n = b.len();
        let mut stream = self.stream();
        let mut pos = 0usize;
        let mut cur_tokens = 0u64;

        // Direct stride-16 forward scan for non-run inputs with `max_tokens >= 32`:
        // runs adaptive `score_contiguous_pf` blocks at full ILP2 throughput, then
        // hands off exact `Stream` state ~16 tokens before the budget boundary.
        let starts_run = if b[0] < 128 {
            if !variable_digits(self.profile) && b[0].is_ascii_digit() {
                b[1].is_ascii_digit()
            } else {
                b[1] == b[0]
            }
        } else {
            let w = text.chars().next().map_or(1, char::len_utf8);
            n >= 2 * w && b[w..2 * w] == b[..w]
        };
        if max_tokens >= 32 && !starts_run && n >= 24 {
            let f = FamTables::for_profile(self.profile);
            let limit = (max_tokens.min((i64::MAX / 64) as u64) as i64) * 64 - 1024;
            let mut sum = f.pf_64(u32::from_le_bytes([255, b[0], b[1], b[2]]));
            let mut p = 2usize;
            while p + 34 <= n && sum < limit {
                let rem_u = (limit - sum) as u64;
                let rem_tok = rem_u >> 6;
                let est = if sum >= 512 {
                    let rt = rem_tok.min(1 << 24);
                    let pu = (p as u64).min(1 << 24);
                    ((rt * pu * 7) / (((sum as u64) >> 6) * 8)).max(rem_tok)
                } else {
                    rem_tok
                };
                let max_blk = (n - p - 1) & !1;
                let blk = (est.min(16_384) as usize & !1).min(max_blk);
                if blk < 32 {
                    break;
                }
                let delta = score_contiguous_pf(&b[p - 1..p + blk + 1], &f);
                if sum + delta >= limit {
                    // Halve once on rare sudden density cliff, then hand off cleanly to Stream.
                    let half = (blk >> 1) & !1;
                    if half >= 32 {
                        let d2 = score_contiguous_pf(&b[p - 1..p + half + 1], &f);
                        if sum + d2 < limit {
                            sum += d2;
                            p += half;
                        }
                    }
                    break;
                }
                sum += delta;
                p += blk;
            }
            if p >= 6 {
                let safe = text.floor_char_boundary(p);
                if safe >= 4 {
                    if safe <= p - 2 {
                        sum -= f.pf_64(u32::from_le_bytes([b[p - 3], b[p - 2], b[p - 1], b[p]]));
                        p -= 2;
                    }
                    let units = if safe == p {
                        let [a, p1, p2] = [b[p - 3], b[p - 2], b[p - 1]];
                        sum - f.four_res_64(u32::from_le_bytes([a, p1, p2, b[p]]))
                            + f.four_res_64(u32::from_le_bytes([a, p1, p2, 255]))
                    } else {
                        // safe == p - 1 (odd): drop the [p-3..p] window and close with [p-3, p-2, 255, 255].
                        sum - f.pf_64(u32::from_le_bytes([b[p - 3], b[p - 2], b[p - 1], b[p]]))
                            + f.pf_64(u32::from_le_bytes([b[p - 3], b[p - 2], 255, 255]))
                    };
                    let tok = finish64(units, safe);
                    if tok <= max_tokens {
                        stream = Stream {
                            profile: self.profile,
                            units: i128::from(units),
                            bytes: safe,
                            prefix: 0,
                            tail: [b[safe - 3], b[safe - 2], b[safe - 1]],
                            pattern: None,
                            seeded: false,
                        };
                        pos = safe;
                        cur_tokens = tok;
                    }
                }
            }
        }

        const MIN_STEP: usize = 16;
        const MAX_STEP: usize = 16_384;
        let mut cap_step = MAX_STEP;
        let mut upper = n;
        while pos < n {
            let rem = max_tokens.saturating_sub(cur_tokens);
            let est_bytes: u64 = if cur_tokens >= 4 && pos > 0 {
                let r = rem.min(1 << 24);
                let p = (pos as u64).min(1 << 24);
                let pred = (r * p * 7) / cur_tokens.saturating_mul(8);
                pred.max(rem)
            } else {
                rem
            };
            let max_room = upper.saturating_sub(pos).max(1);
            let step = (est_bytes.min(cap_step as u64) as usize)
                .max(MIN_STEP)
                .min(max_room);
            let target = (pos + step).min(n);
            let mut next = text.floor_char_boundary(target);
            if next == pos {
                next = text.ceil_char_boundary(pos + 1);
            }
            let checkpoint = stream;
            let after = stream.push(&text[pos..next]).unwrap_or(u64::MAX);
            if after > max_tokens {
                stream = checkpoint;
                upper = upper.min(next);
                if next - pos > MIN_STEP {
                    cap_step = ((next - pos) / 2).max(MIN_STEP);
                    continue;
                }
                // Bounded fine scan with a 16-byte non-monotone lookahead: brief
                // right-edge sentinel/4-gram dips can bump `tokens` by +1..+2 before
                // a slightly longer prefix fits again.
                const LOOKAHEAD: usize = 16;
                let mut best = pos;
                let mut best_units = stream.units;
                let mut best_stream = stream;
                let mut best_tok = cur_tokens;
                let max_probe = max_tokens.saturating_add(2);
                let scan_end = text.ceil_char_boundary(next.saturating_add(LOOKAHEAD).min(n));
                for (rel, ch) in text[pos..scan_end].char_indices() {
                    let end = pos + rel + ch.len_utf8();
                    let cur = stream.push(&text[pos + rel..end]).unwrap_or(u64::MAX);
                    if cur <= max_tokens {
                        best = end;
                        best_units = stream.units;
                        best_stream = stream;
                        best_tok = cur;
                    } else if cur > max_probe || end.saturating_sub(best) >= LOOKAHEAD {
                        break;
                    }
                }
                if best >= next {
                    // Passed through a transient non-monotone spike at `next`; resume
                    // outer scan from `best`.
                    stream = best_stream;
                    pos = best;
                    cur_tokens = best_tok;
                    upper = n;
                    cap_step = MAX_STEP;
                    continue;
                }
                return (best, best_units, starts_run);
            }
            pos = next;
            cur_tokens = after;
            cap_step = if upper < n {
                (upper.saturating_sub(pos) / 2).max(MIN_STEP)
            } else {
                MAX_STEP
            };
        }
        (n, stream.units, starts_run)
    }

    /// Find the UTF-8 byte length of a prefix whose [`Mode::Full`] token estimate
    /// stays within `max_tokens` (see [`Estimator::prefix_within_tokens`]),
    /// optionally snapping backwards to a clean [`SplitBoundary`] (`Char`, `Word`,
    /// `Line`, or `Paragraph`).
    #[inline]
    pub fn prefix_within_tokens_at(
        self,
        text: &str,
        max_tokens: u64,
        boundary: SplitBoundary,
    ) -> usize {
        let (raw, mut units, starts_run) = self.prefix_within_tokens_inner(text, max_tokens);
        if raw == 0 || raw >= text.len() || boundary == SplitBoundary::Char {
            return raw;
        }
        let Some(mut snapped) = find_snap_boundary(text, raw, boundary) else {
            return raw;
        };
        if snapped == raw {
            return raw;
        }
        let b = text.as_bytes();
        let f = FamTables::for_profile(self.profile);
        let mut cur = raw;
        while snapped < cur {
            let (snap_tok, snap_units) = if !starts_run && snapped > 4 {
                let start_i = snapped.saturating_sub(2) & !1;
                let u = units - full_tail_units(b, start_i, cur, &f)
                    + full_tail_units(b, start_i, snapped, &f);
                (finish64_wide(u, snapped), u)
            } else {
                (self.with_mode(Mode::Full).tokens(&text[..snapped]), units)
            };
            if snap_tok <= max_tokens {
                return snapped;
            }
            // Rare +1 boundary-sentinel bump (e.g. snapping onto a trailing space):
            // step back to the previous genuine boundary, or fall back to `raw` if none fits.
            let prev = text.floor_char_boundary(snapped - 1);
            if prev == 0 {
                return raw;
            }
            let Some(next_snap) = find_snap_boundary(text, prev, boundary) else {
                return raw;
            };
            cur = snapped;
            units = snap_units;
            snapped = next_snap;
        }
        raw
    }

    /// Compute the UTF-8 byte advance within `chunk` (`[first_char_len, chunk.len()]`)
    /// so the trailing overlap `&chunk[advance..]` fits within `overlap_tokens`
    /// ([`Mode::Full`]), snapping forward to a clean word start when `boundary != Char`.
    ///
    /// Runs in a single O(overlap_bytes) reverse parity-split pass with zero allocations.
    pub fn chunk_overlap_advance(
        self,
        chunk: &str,
        overlap_tokens: u64,
        boundary: SplitBoundary,
    ) -> usize {
        let cut = chunk.len();
        if cut == 0 || overlap_tokens == 0 {
            return cut;
        }
        let min_step = chunk.chars().next().map_or(1, char::len_utf8);
        if min_step >= cut {
            return cut;
        }
        let raw_start = overlap_start(chunk, self.profile, min_step, overlap_tokens);
        let mut next_start = raw_start;
        if next_start < cut && boundary != SplitBoundary::Char {
            let b = chunk.as_bytes();
            let prev_ws = if b[next_start - 1] < 0x80 {
                b[next_start - 1].is_ascii_whitespace()
            } else {
                chunk[..next_start]
                    .chars()
                    .next_back()
                    .is_some_and(char::is_whitespace)
            };
            if !prev_ws {
                let mut ws = next_start;
                while ws < cut {
                    let c = b[ws];
                    if c < 0x80 {
                        if c.is_ascii_whitespace() {
                            while ws < cut && b[ws] < 0x80 && b[ws].is_ascii_whitespace() {
                                ws += 1;
                            }
                            if ws < cut {
                                if b[ws] >= 0x80 {
                                    if let Some((off, _)) = chunk[ws..]
                                        .char_indices()
                                        .find(|(_, ch)| !ch.is_whitespace())
                                    {
                                        next_start = ws + off;
                                    }
                                } else {
                                    next_start = ws;
                                }
                            }
                            break;
                        }
                        ws += 1;
                    } else {
                        if let Some((off, ch)) =
                            chunk[ws..].char_indices().find(|(_, c)| c.is_whitespace())
                        {
                            let after_ws = ws + off + ch.len_utf8();
                            if let Some((off2, _)) = chunk[after_ws..]
                                .char_indices()
                                .find(|(_, c)| !c.is_whitespace())
                            {
                                next_start = after_ws + off2;
                            }
                        }
                        break;
                    }
                }
            }
            // Rare +1 left-edge sentinel bump when snapping forward onto a new word start:
            // fall back to `raw_start` (which `overlap_start` guarantees <= overlap_tokens).
            if next_start > raw_start
                && next_start < cut
                && self.with_mode(Mode::Full).tokens(&chunk[next_start..]) > overlap_tokens
            {
                next_start = raw_start;
            }
        }
        next_start.max(min_step)
    }

    /// Return a UTF-8 prefix of `text` whose [`Mode::Full`] token
    /// estimate does not exceed `max_tokens`, in a single O(result) pass.
    #[inline]
    pub fn truncate(self, text: &str, max_tokens: u64) -> &str {
        &text[..self.prefix_within_tokens(text, max_tokens)]
    }

    /// Return a UTF-8 prefix of `text` within `max_tokens`, snapped
    /// backwards to a clean [`SplitBoundary`] when possible.
    #[inline]
    pub fn truncate_at(self, text: &str, max_tokens: u64, boundary: SplitBoundary) -> &str {
        &text[..self.prefix_within_tokens_at(text, max_tokens, boundary)]
    }

    /// Split `text` into non-overlapping UTF-8 slices each fitting within
    /// `max_tokens` (using [`Mode::Full`]), with zero allocations.
    ///
    /// Returns an empty iterator when `max_tokens == 0`. If a single Unicode
    /// scalar exceeds `max_tokens`, it is yielded on its own to guarantee
    /// forward progress and full coverage (`chunks.concat() == text`).
    #[inline]
    pub const fn chunks<'a>(self, text: &'a str, max_tokens: u64) -> Chunks<'a> {
        Chunks {
            estimator: self,
            rest: text,
            max_tokens,
        }
    }

    /// Split `text` into UTF-8 slices honoring [`ChunkOptions`] (clean word,
    /// line, or paragraph boundaries and optional token overlap) with zero heap
    /// allocations.
    #[inline]
    pub const fn chunks_with<'a>(self, text: &'a str, options: ChunkOptions) -> ChunksWith<'a> {
        ChunksWith {
            estimator: self,
            rest: text,
            options,
        }
    }
}

/// Zero-allocation iterator produced by [`Estimator::chunks`].
#[derive(Clone, Debug)]
pub struct Chunks<'a> {
    estimator: Estimator,
    rest: &'a str,
    max_tokens: u64,
}

impl<'a> Iterator for Chunks<'a> {
    type Item = &'a str;

    fn next(&mut self) -> Option<Self::Item> {
        if self.max_tokens == 0 || self.rest.is_empty() {
            return None;
        }
        let mut cut = self
            .estimator
            .prefix_within_tokens(self.rest, self.max_tokens);
        if cut == 0 {
            cut = self.rest.chars().next()?.len_utf8();
        }
        let (head, tail) = self.rest.split_at(cut);
        self.rest = tail;
        Some(head)
    }
}

impl core::iter::FusedIterator for Chunks<'_> {}

/// Preferred split boundary when truncating or chunking text.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum SplitBoundary {
    /// Split at any valid UTF-8 character boundary (maximum budget fill).
    #[default]
    Char = 0,
    /// Prefer splitting after whitespace (falls back to `Char`).
    Word = 1,
    /// Prefer splitting after a newline `'\n'` (falls back to `Word`, then `Char`).
    Line = 2,
    /// Prefer splitting after a blank line `"\n\n"` (falls back to `Line`, `Word`, `Char`).
    Paragraph = 3,
}

impl SplitBoundary {
    /// Convert a stable C ABI integer code (`0..=3`) into a [`SplitBoundary`].
    pub const fn from_code(code: i32) -> Option<Self> {
        match code {
            0 => Some(Self::Char),
            1 => Some(Self::Word),
            2 => Some(Self::Line),
            3 => Some(Self::Paragraph),
            _ => None,
        }
    }

    /// Canonical lowercase name.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Char => "char",
            Self::Word => "word",
            Self::Line => "line",
            Self::Paragraph => "paragraph",
        }
    }
}

/// Configuration for boundary-aware, overlapping token chunking via [`Estimator::chunks_with`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChunkOptions {
    /// Maximum target tokens per yielded chunk (0 yields an empty iterator).
    pub max_tokens: u64,
    /// Optional trailing token overlap carried into the start of the next chunk.
    /// Automatically clamped to `< max_tokens` so iteration always advances.
    pub overlap_tokens: u64,
    /// Preferred split boundary when ending a non-final chunk.
    pub boundary: SplitBoundary,
}

impl ChunkOptions {
    /// Create chunk options with `max_tokens`, zero overlap, and [`SplitBoundary::Char`].
    pub const fn new(max_tokens: u64) -> Self {
        Self {
            max_tokens,
            overlap_tokens: 0,
            boundary: SplitBoundary::Char,
        }
    }

    /// Set trailing token overlap between adjacent chunks.
    pub const fn with_overlap(mut self, overlap_tokens: u64) -> Self {
        self.overlap_tokens = overlap_tokens;
        self
    }

    /// Set the preferred split boundary (`Char`, `Word`, `Line`, or `Paragraph`).
    pub const fn with_boundary(mut self, boundary: SplitBoundary) -> Self {
        self.boundary = boundary;
        self
    }
}

#[inline(never)]
fn full_tail_units(b: &[u8], start_i: usize, end: usize, f: &FamTables<'_>) -> i128 {
    debug_assert!((start_i & 1) == 0 && start_i <= end && end <= b.len());
    let at = |j: usize| if j < end { b[j] } else { 255 };
    let mut sum = 0i128;
    let mut i = start_i;
    while i < end {
        let left = if i == 0 { 255 } else { b[i - 1] };
        sum += i128::from(f.pf_64(u32::from_le_bytes([left, b[i], at(i + 1), at(i + 2)])));
        i += 2;
    }
    sum
}

fn find_snap_boundary(text: &str, raw_cut: usize, boundary: SplitBoundary) -> Option<usize> {
    if raw_cut == 0 || raw_cut >= text.len() || boundary == SplitBoundary::Char {
        return None;
    }
    let prefix = &text[..raw_cut];
    let find_paragraph = || -> Option<usize> {
        let b = prefix.as_bytes();
        if b.len() < 2 {
            return None;
        }
        let mut i = b.len() - 2;
        loop {
            if b[i] == b'\n' && b[i + 1] == b'\n' {
                return Some(i + 2);
            }
            if i + 3 < b.len()
                && b[i] == b'\r'
                && b[i + 1] == b'\n'
                && b[i + 2] == b'\r'
                && b[i + 3] == b'\n'
            {
                return Some(i + 4);
            }
            if i == 0 {
                return None;
            }
            i -= 1;
        }
    };
    let find_line = || -> Option<usize> { prefix.rfind('\n').map(|i| i + 1) };
    let find_word = || -> Option<usize> {
        let b = prefix.as_bytes();
        let mut i = b.len();
        while i > 0 {
            i -= 1;
            let c = b[i];
            if c < 0x80 {
                if c.is_ascii_whitespace() {
                    return Some(i + 1);
                }
            } else {
                return prefix[..i + 1]
                    .char_indices()
                    .rev()
                    .find(|(_, ch)| ch.is_whitespace())
                    .map(|(idx, ch)| idx + ch.len_utf8());
            }
        }
        None
    };
    let snapped = match boundary {
        SplitBoundary::Char => None,
        SplitBoundary::Word => find_word(),
        SplitBoundary::Line => find_line().or_else(find_word),
        SplitBoundary::Paragraph => find_paragraph().or_else(find_line).or_else(find_word),
    };
    snapped.filter(|&pos| pos > 0 && pos <= raw_cut)
}

/// Zero-allocation iterator produced by [`Estimator::chunks_with`].
#[derive(Clone, Debug)]
pub struct ChunksWith<'a> {
    estimator: Estimator,
    rest: &'a str,
    options: ChunkOptions,
}

impl<'a> Iterator for ChunksWith<'a> {
    type Item = &'a str;

    fn next(&mut self) -> Option<Self::Item> {
        if self.options.max_tokens == 0 || self.rest.is_empty() {
            return None;
        }
        let rem = self.rest;
        let mut cut = self.estimator.prefix_within_tokens_at(
            rem,
            self.options.max_tokens,
            self.options.boundary,
        );
        if cut == 0 {
            cut = rem.chars().next()?.len_utf8();
        }
        let chunk = &rem[..cut];
        if cut >= rem.len() {
            self.rest = "";
            return Some(chunk);
        }
        let eff_overlap = self
            .options
            .overlap_tokens
            .min(self.options.max_tokens.saturating_sub(1));
        if eff_overlap == 0 {
            self.rest = &rem[cut..];
            return Some(chunk);
        }
        let advance =
            self.estimator
                .chunk_overlap_advance(chunk, eff_overlap, self.options.boundary);
        self.rest = &rem[advance..];
        Some(chunk)
    }
}

/// Fallback bracketed binary search for chunks ending in a long (`> 32 B`) uniform run.
#[inline(never)]
fn overlap_start_bracketed(
    chunk: &str,
    est_full: Estimator,
    min_step: usize,
    eff_overlap: u64,
) -> usize {
    let cut = chunk.len();
    let mut lo = min_step;
    let ov_usize = usize::try_from(eff_overlap).unwrap_or(usize::MAX);
    let mut hi = chunk
        .ceil_char_boundary(cut.saturating_sub(ov_usize))
        .max(min_step);
    let mut step = ov_usize.saturating_mul(3).max(32);
    while hi > lo {
        let cand = chunk.floor_char_boundary(hi.saturating_sub(step)).max(lo);
        if cand >= hi {
            break;
        }
        if est_full.tokens(&chunk[cand..]) <= eff_overlap {
            hi = cand;
            if hi == lo {
                break;
            }
            step = step.saturating_mul(2);
        } else {
            lo = chunk.ceil_char_boundary(cand + 1);
            break;
        }
    }
    while lo < hi {
        let raw_mid = lo + (hi - lo) / 2;
        let mut mid = chunk.floor_char_boundary(raw_mid);
        if mid < lo {
            mid = chunk.ceil_char_boundary(raw_mid);
        }
        if mid >= hi {
            break;
        }
        if est_full.tokens(&chunk[mid..]) <= eff_overlap {
            hi = mid;
        } else {
            lo = chunk.ceil_char_boundary(mid + 1);
        }
    }
    hi
}

/// Find the earliest UTF-8 byte offset in `[min_step, chunk.len()]` whose trailing
/// slice fits within `eff_overlap` [`Mode::Full`] tokens, in a single O(overlap_bytes)
/// reverse parity-split pass (avoiding ~11 redundant binary-search re-scans).
#[inline(never)]
fn overlap_start(chunk: &str, profile: Profile, min_step: usize, eff_overlap: u64) -> usize {
    let b = chunk.as_bytes();
    let cut = b.len();
    if min_step >= cut || eff_overlap == 0 {
        return cut;
    }
    let est_full = Estimator::from_profile(profile).with_mode(Mode::Full);
    let last_ch = chunk.chars().next_back().unwrap();
    let mut run_start = cut - last_ch.len_utf8();
    let mut run_bytes = last_ch.len_utf8();
    let var_dig = variable_digits(profile);
    while run_start > min_step && run_bytes <= 32 {
        let prev = chunk[..run_start].chars().next_back().unwrap();
        let same =
            prev == last_ch || (!var_dig && prev.is_ascii_digit() && last_ch.is_ascii_digit());
        if !same {
            break;
        }
        let w = prev.len_utf8();
        run_start -= w;
        run_bytes += w;
    }
    if run_bytes > 32 {
        return overlap_start_bracketed(chunk, est_full, min_step, eff_overlap);
    }

    let f = FamTables::for_profile(profile);
    let at = |i: usize| if i < cut { b[i] } else { 255 };
    let mut even_sum = 0i64;
    let mut odd_sum = 0i64;
    let mut best = cut;
    let mut mid = cut;

    // Exact run-aware peel across the short trailing run (`<= 32 B`) and at least
    // 3 tail bytes so `mid + 3 <= cut` for unrolled 8-byte reverse loads.
    let peel_to = run_start.min(cut.saturating_sub(3)).max(min_step);
    while mid > peel_to {
        mid -= 1;
        if (b[mid] & 0xc0) != 0x80 {
            if est_full.tokens(&chunk[mid..]) <= eff_overlap {
                best = mid;
            } else {
                return best;
            }
        }
        if mid > min_step {
            let x = u32::from_le_bytes([b[mid - 1], b[mid], at(mid + 1), at(mid + 2)]);
            let v = f.pf_64(x);
            if (mid & 1) == 0 {
                even_sum += v;
            } else {
                odd_sum += v;
            }
        }
    }

    // Unrolled 4-byte ILP2 backward stride while strictly below the overlap threshold.
    // Saving `(even_sum, odd_sum)` lets us tighten the margin from 25 tokens to 12 tokens
    // (`768` units covers `head <= 509` + worst-case negative dip `256`).
    let eff_i64 = eff_overlap.min((i64::MAX / 64) as u64) as i64;
    let fast_limit = eff_i64 * 64 - 768;
    let mut did_fast = false;
    while mid >= min_step + 4 && mid >= 5 && even_sum < fast_limit && odd_sum < fast_limit {
        let w = load_u64(b, mid - 5);
        let v0 = f.pf_raw_64((w >> 24) as u32);
        let v1 = f.pf_raw_64((w >> 16) as u32);
        let v2 = f.pf_raw_64((w >> 8) as u32);
        let v3 = f.pf_raw_64(w as u32);
        let (ne, no) = if (mid & 1) == 0 {
            (even_sum + v1 + v3 - 256, odd_sum + v0 + v2 - 256)
        } else {
            (even_sum + v0 + v2 - 256, odd_sum + v1 + v3 - 256)
        };
        if ne >= fast_limit || no >= fast_limit {
            break;
        }
        even_sum = ne;
        odd_sum = no;
        mid -= 4;
        did_fast = true;
    }
    if did_fast {
        best = chunk.ceil_char_boundary(mid).min(best);
    }

    // Exact 1-byte finish across the final ~12-token margin; skip `head` lookup while
    // `tail < eff_overlap * 64 - 477` since `head <= 509` cannot push it over budget.
    let head_check_limit = eff_i64 * 64 - 477;
    while mid > min_step {
        mid -= 1;
        if (b[mid] & 0xc0) != 0x80 {
            let tail = if (mid & 1) == 0 { even_sum } else { odd_sum };
            if tail < head_check_limit {
                best = mid;
            } else {
                let head = f.pf_64(u32::from_le_bytes([255, b[mid], at(mid + 1), at(mid + 2)]));
                if finish64(head + tail, cut - mid) <= eff_overlap {
                    best = mid;
                } else {
                    return best;
                }
            }
        }
        if mid > min_step {
            let x = u32::from_le_bytes([b[mid - 1], b[mid], at(mid + 1), at(mid + 2)]);
            let v = f.pf_64(x);
            if (mid & 1) == 0 {
                even_sum += v;
            } else {
                odd_sum += v;
            }
        }
    }
    best
}

impl core::iter::FusedIterator for ChunksWith<'_> {}

/// Convenience no-arg token count using [`Profile::Universal`] and [`Mode::Selective`].
pub fn tokens(text: &str) -> u64 {
    Estimator::universal().tokens(text)
}

/// Convenience no-arg L2-tiled batch token count using [`Profile::Universal`] and
/// [`Mode::Selective`], writing `texts.len().min(out.len())` counts into `out`.
pub fn tokens_batch_into<S: AsRef<str>>(texts: &[S], out: &mut [u64]) -> usize {
    Estimator::universal().tokens_batch_into(texts, out)
}

/// Convenience no-arg estimate using [`Profile::Universal`] and [`Mode::Selective`].
pub fn estimate(text: &str) -> Estimate {
    Estimator::universal().estimate(text)
}

/// Cross-model token estimate spread across [`Profile::Universal`] and the 10
/// frontier families.
///
/// Useful for model-agnostic rate limiters, routers, and budget guards that want
/// both the `Universal` central estimate (`median`, identical to [`tokens`]) and
/// the spread (`low..=high`) across modern frontier tokenizers without hardcoding
/// a downstream provider.
///
/// Note: `median` is the [`Profile::Universal`] estimate (built from the
/// elementwise median tables of the 10 frontier families, rather than the literal
/// median of the 10 individual output counts), and `high` is the largest model
/// estimate in the panel rather than a hard mathematical upper bound.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TokenRange {
    /// Minimum estimate across `Universal` and the 10 frontier families (always `<= median`).
    pub low: u64,
    /// Central [`Profile::Universal`] token estimate (identical to [`tokens`]).
    pub median: u64,
    /// Maximum estimate across `Universal` and the 10 frontier families (always `>= median`).
    pub high: u64,
}

/// Estimate the `(low, median, high)` spread across [`Profile::Universal`] and
/// the 10 frontier families using [`Mode::Selective`].
pub fn tokens_range(text: &str) -> TokenRange {
    tokens_range_with_mode(text, Mode::Selective)
}

/// Estimate the `(low, median, high)` spread across [`Profile::Universal`] and
/// the 10 frontier families under an explicit scoring [`Mode`] using a
/// single-pass shared-hash kernel (bit-exact with scoring all 11 profiles
/// individually).
pub fn tokens_range_with_mode(text: &str, mode: Mode) -> TokenRange {
    if text.is_empty() {
        return TokenRange {
            low: 0,
            median: 0,
            high: 0,
        };
    }
    #[cfg(feature = "v3")]
    {
        let counts = range_kernel::score_range_all11(text, mode);
        let median = counts[0];
        let mut low = median;
        let mut high = median;
        for &c in &counts[1..] {
            if c < low {
                low = c;
            }
            if c > high {
                high = c;
            }
        }
        TokenRange { low, median, high }
    }
    #[cfg(not(feature = "v3"))]
    {
        let median = Estimator::universal().with_mode(mode).tokens(text);
        TokenRange {
            low: median,
            median,
            high: median,
        }
    }
}

/// Zero-allocation L2-tiled batch version of [`tokens_range_with_mode`].
///
/// Writes `texts.len().min(out.len())` `(low, median, high)` frontier token ranges
/// into `out` and returns the number of written elements. For [`Mode::Selective`]
/// and [`Mode::Balanced`], processes 64-item tiles in three cache-localized passes
/// (short word tier, medium `ShortTri32` tier, long `192 KiB` core) while staying
/// 100% bit-exact with calling [`tokens_range_with_mode`] on each item individually.
pub fn tokens_range_batch_into<S: AsRef<str>>(
    texts: &[S],
    mode: Mode,
    out: &mut [TokenRange],
) -> usize {
    let count = texts.len().min(out.len());
    if count == 0 {
        return 0;
    }
    let texts = &texts[..count];
    let out = &mut out[..count];
    #[cfg(feature = "v3")]
    {
        range_kernel::score_range_batch_into(texts, mode, out);
    }
    #[cfg(not(feature = "v3"))]
    {
        let est = Estimator::universal().with_mode(mode);
        const TILE: usize = 256;
        let mut buf = [0u64; TILE];
        let mut off = 0usize;
        while off < count {
            let take = (count - off).min(TILE);
            est.tokens_batch_into(&texts[off..off + take], &mut buf[..take]);
            for (dst, &m) in out[off..off + take].iter_mut().zip(&buf[..take]) {
                *dst = TokenRange {
                    low: m,
                    median: m,
                    high: m,
                };
            }
            off += take;
        }
    }
    count
}

// =========================================================================
// Low-level tables & inner scoring kernels (100% safe, branchless)
// =========================================================================

#[inline(always)]
const fn four_slot_tag(x: u32) -> (usize, u8) {
    let h = x.wrapping_mul(MULT32);
    ((h >> 16) as usize, (h >> 8) as u8)
}

#[cfg(feature = "v3")]
#[inline(always)]
const fn tri_slot_tag(x: u32) -> (usize, u8) {
    let h = (x & 0xff_ffff).wrapping_mul(MULT32);
    ((h >> 17) as usize, (h >> 9) as u8)
}

#[cfg(feature = "v3")]
type TriTable<'a> = &'a [u8; S3];

struct FamTables<'a> {
    pair: &'a [u8; PAIRS],
    four: &'a [u8; S4],
    #[cfg(feature = "v3")]
    profile: Profile,
}

impl<'a> FamTables<'a> {
    #[inline(always)]
    fn for_profile(profile: Profile) -> Self {
        #[cfg(feature = "v3")]
        {
            let idx = usize::from(profile.index());
            let row = &FAMS.0.as_chunks::<FAM_STRIDE>().0[idx];
            let (pair_s, four_s) = row.split_at(PAIRS);
            Self {
                pair: pair_s.try_into().unwrap(),
                four: four_s.try_into().unwrap(),
                profile,
            }
        }
        #[cfg(not(feature = "v3"))]
        {
            let _ = profile;
            let (pair_s, four_s) = FAMS.0.split_at(PAIRS);
            Self {
                pair: pair_s.try_into().unwrap(),
                four: four_s.try_into().unwrap(),
            }
        }
    }

    #[cfg(feature = "v3")]
    #[inline(always)]
    fn tri(&self) -> TriTable<'static> {
        &TRIS.0.as_chunks::<S3>().0[usize::from(self.profile.index())]
    }

    #[inline(always)]
    fn repeat_rate(&self, b: u8) -> i16 {
        #[cfg(feature = "v3")]
        let row = &REPEAT.0.as_chunks::<512>().0[usize::from(self.profile.index())];
        #[cfg(not(feature = "v3"))]
        let row = &REPEAT.0;
        let o = usize::from(b) * 2;
        i16::from_le_bytes([row[o], row[o + 1]])
    }

    /// Tagged `Four64` residual only (without `Pair2`), for deduplicated kernels.
    /// Hoists the table load unconditionally so LLVM emits branchless `csel`/`cmove`.
    #[inline(always)]
    fn four_res_64(&self, x: u32) -> i64 {
        let (slot, tag) = four_slot_tag(x);
        let val = i64::from(self.four[slot] as i8);
        if FOUR_TAGS.0[slot] == tag { val } else { 0 }
    }

    /// Stage-1 `Pair2 + Four64` in 1/64 token units WITHOUT subtracting 128.
    #[inline(always)]
    fn pf_raw_64(&self, x: u32) -> i64 {
        i64::from(self.pair[(x & 0xffff) as usize])
            + i64::from(self.pair[((x >> 8) & 0xffff) as usize])
            + self.four_res_64(x)
    }

    /// Stage-1 `Pair2 + Four64` in 1/64 token units (including -128 pair bias).
    #[inline(always)]
    fn pf_64(&self, x: u32) -> i64 {
        self.pf_raw_64(x) - 128
    }

    /// Stage-1 + Stage-2 `ShortTri32` residual in 1/64 token units WITHOUT `-128` pair bias.
    #[cfg(feature = "v3")]
    #[inline(always)]
    fn pft_raw_64(&self, x: u32, tri: TriTable<'_>) -> i64 {
        let (s3, t3) = tri_slot_tag(x);
        let v3 = i64::from(tri[s3] as i8);
        let r3 = if TRI_TAGS.0[s3] == t3 { v3 } else { 0 };
        self.pf_raw_64(x) + r3
    }

    /// Four64 + ShortTri32 residuals only (without `Pair2` or `-128`), for deduplicated stride-1 fallback.
    #[cfg(feature = "v3")]
    #[inline(always)]
    fn ft_res_64(&self, x: u32, tri: TriTable<'_>) -> i64 {
        let (s3, t3) = tri_slot_tag(x);
        let v3 = i64::from(tri[s3] as i8);
        let r3 = if TRI_TAGS.0[s3] == t3 { v3 } else { 0 };
        self.four_res_64(x) + r3
    }

    /// Hash a `<=16`-byte space-delimited segment for 4-way SWAR lookup.
    #[cfg(feature = "v3")]
    #[inline(always)]
    fn word_hash(pad: &[u8], s: usize, e: usize) -> u64 {
        let len = e - s;
        let shift = 8 * 8usize.saturating_sub(len);
        let head = load_u64(pad, s + 8) & (u64::MAX >> shift);
        let tail = load_u64(pad, e) >> shift;
        let x = head ^ tail.rotate_left(23) ^ (len as u64).wrapping_mul(0xd6e8_feb8_6659_fd93);
        let h = x.wrapping_mul(MULT64);
        h ^ (h >> 31)
    }

    /// Probe the 4-way SWAR single-`u64` tag table (`tag13 << 3`).
    /// Returns `(bucket, lane)` on tag match.
    #[cfg(feature = "v3")]
    #[inline(always)]
    fn probe_word_quad(h: u64) -> Option<(usize, usize)> {
        const ONES: u64 = 0x0001_0001_0001_0001;
        let bucket = (h >> WORD_BUCKET_SHIFT) as usize;
        let t = ((h >> 17) & 0xfff8).max(8);
        let q = u64::from_le_bytes(WORD_QUADS.0.as_chunks::<8>().0[bucket]);
        let diff = (q & 0xfff8_fff8_fff8_fff8) ^ t.wrapping_mul(ONES);
        // Every 16-bit lane of `diff` is a multiple of 8 (0 or >= 8), so subtracting
        // 1 per lane (plus at most 1 borrow from the prior lane) sets bit 15 in `!diff`
        // if and only if that lane is zero.
        let z = diff.wrapping_sub(ONES) & !diff & 0x8000_8000_8000_8000;
        if z != 0 {
            let tz = z.trailing_zeros() as usize;
            Some((bucket, tz >> 4))
        } else {
            None
        }
    }
}

const fn phase(mut x: u32) -> u16 {
    x = x.wrapping_mul(0x9e37_79b9);
    x = (x ^ (x >> 16)).wrapping_mul(0x7feb_352d);
    ((x ^ (x >> 15)).wrapping_mul(0x846c_a68b) >> 16) as u16
}

const PHASES: [u16; 512] = {
    let mut values = [0; 512];
    let mut i = 0;
    while i < values.len() {
        values[i] = phase(i as u32 + 1);
        i += 1;
    }
    values
};

const MIX24_FRACTIONS: [u64; MIX24_WINDOWS] = {
    let mut out = [0u64; MIX24_WINDOWS];
    let mut i = 0;
    while i < MIX24_WINDOWS {
        let num = ((i as u64) << 16) + phase(i as u32 + 1) as u64;
        out[i] = (((num as u128) << 64) / ((MIX24_WINDOWS as u128) << 16)) as u64;
        i += 1;
    }
    out
};

const BAL32_FRACTIONS: [u64; BAL32_WINDOWS] = {
    let mut out = [0u64; BAL32_WINDOWS];
    let mut i = 0;
    while i < BAL32_WINDOWS {
        let num = ((i as u64) << 16) + phase(i as u32 + 1) as u64;
        out[i] = (((num as u128) << 64) / ((BAL32_WINDOWS as u128) << 16)) as u64;
        i += 1;
    }
    out
};

#[inline(always)]
fn paired_offset(slack: usize, i: usize, count: usize) -> usize {
    debug_assert!(i < count && count.is_power_of_two() && count <= PHASES.len());
    let position = ((i as u64) << 16) + u64::from(PHASES[i & (PHASES.len() - 1)]);
    let fraction = position << (48 - count.trailing_zeros());
    ((u128::from(fraction) * u128::from(slack as u64)) >> 64) as usize
}

#[inline(always)]
fn frac_even_byte(fraction: u64, slack: usize) -> usize {
    ((u128::from(fraction) * u128::from((slack * 2) as u64)) >> 64) as usize & !1
}

#[inline(always)]
const fn variable_digits(profile: Profile) -> bool {
    matches!(profile.index(), 16 | 22)
}

#[inline(always)]
fn run_for_profile(run: Run, profile: Profile, f: &FamTables<'_>, len: usize) -> u64 {
    let b = match run {
        Run::Digit => b'0',
        Run::Byte(b) => b,
    };
    let _ = profile;
    Run::for_rate(f.repeat_rate(b), len)
}

#[inline(always)]
fn run_candidate(bytes: &[u8], profile: Profile) -> Option<Run> {
    match Run::candidate(bytes) {
        Some(Run::Digit) if variable_digits(profile) => {
            (bytes[0] == bytes[bytes.len() - 1]).then_some(Run::Byte(bytes[0]))
        }
        other => other,
    }
}

#[cold]
#[inline(never)]
fn unicode_run(text: &str, profile: Profile, full_check: bool) -> Option<u64> {
    let first = text.chars().next()?;
    let w = first.len_utf8();
    let b = text.as_bytes();
    let n = b.len();
    if n != w {
        let prefix = &b[..w];
        if b.get(w..2 * w) != Some(prefix) || !n.is_multiple_of(w) || &b[n - w..] != prefix {
            return None;
        }
        if full_check {
            if b[w..] != b[..n - w] {
                return None;
            }
        } else {
            let probes = if n >= 4096 {
                64
            } else if n >= 2048 {
                32
            } else if n >= 1024 {
                16
            } else if n >= 512 {
                8
            } else {
                1
            };
            let slack = n.saturating_sub(probes * 64) / 2;
            for i in 0..probes {
                let at = 64 * i + (paired_offset(2 * slack, i, probes) & !1);
                let start = if i == 0 { at } else { at - 2 };
                if at + 64 <= n {
                    let chunk = &b[start..at + 64];
                    let pos = start % w;
                    if chunk[..w] != b[pos..pos + w] || chunk[w..] != chunk[..chunk.len() - w] {
                        return None;
                    }
                }
            }
        }
    }
    let rate = runs::scalar_rate(usize::from(profile.index()), first)?;
    Some(runs::scale_rate(rate, n, w))
}

#[inline(always)]
fn finish64(total: i64, n: usize) -> u64 {
    ((total + 32) >> 6).clamp(1, n as i64) as u64
}

#[inline(always)]
fn finish64_wide(total: i128, n: usize) -> u64 {
    ((total.saturating_add(32)) >> 6).clamp(1, n as i128) as u64
}

#[inline(always)]
fn finish4096(total: i128, n: usize) -> u64 {
    ((total + 2048) >> 12).clamp(1, n as i128) as u64
}

#[inline(always)]
fn load_u64(b: &[u8], pos: usize) -> u64 {
    u64::from_le_bytes(b[pos..pos + 8].try_into().unwrap())
}

// One bit per ASCII space, in byte order.
#[cfg(feature = "v3")]
#[inline(always)]
fn spaces(word: u64) -> u64 {
    const LOW: u64 = 0x7f7f_7f7f_7f7f_7f7f;
    let x = word ^ 0x2020_2020_2020_2020;
    let bits = !(((x & LOW) + LOW) | x | LOW);
    bits.wrapping_mul(0x0002_0408_1020_4081) >> 56
}

/// Score `Pair2 + Four64` across a contiguous slice starting with 1 left-context byte
/// and ending with at least 2 right-context bytes (scores `pairs = (chunk.len() - 2) / 2` pairs).
#[inline]
fn score_contiguous_pf(mut b: &[u8], f: &FamTables<'_>) -> i64 {
    let mut s0 = 0i64;
    let mut s1 = 0i64;
    let mut pairs = 0i64;
    // x86_64 has 15 GPRs; a 4x-u64 (16 B) unroll spills heavily to the red zone,
    // whereas an 8 B step cuts stack refs by ~70%. Wide-register targets (ARM64)
    // keep the 16 B unroll to hide table-load latency without spilling.
    #[cfg(target_arch = "x86_64")]
    while b.len() >= 12 {
        let w0 = load_u64(b, 0);
        let w1 = load_u64(b, 4);
        s0 += f.pf_raw_64(w0 as u32) + f.pf_raw_64(w1 as u32);
        s1 += f.pf_raw_64((w0 >> 16) as u32) + f.pf_raw_64((w1 >> 16) as u32);
        pairs += 4;
        b = &b[8..];
    }
    #[cfg(not(target_arch = "x86_64"))]
    while b.len() >= 20 {
        let w0 = load_u64(b, 0);
        let w1 = load_u64(b, 4);
        let w2 = load_u64(b, 8);
        let w3 = load_u64(b, 12);
        s0 += f.pf_raw_64(w0 as u32) + f.pf_raw_64(w1 as u32);
        s1 += f.pf_raw_64((w0 >> 16) as u32) + f.pf_raw_64((w1 >> 16) as u32);
        s0 += f.pf_raw_64(w2 as u32) + f.pf_raw_64(w3 as u32);
        s1 += f.pf_raw_64((w2 >> 16) as u32) + f.pf_raw_64((w3 >> 16) as u32);
        pairs += 8;
        b = &b[16..];
    }
    while let Some(w) = b.first_chunk::<4>() {
        s0 += f.pf_raw_64(u32::from_le_bytes(*w));
        pairs += 1;
        b = &b[2..];
    }
    s0 + s1 - 128 * pairs
}

#[cfg(feature = "v3")]
#[cold]
#[inline(never)]
fn score_short_fallback(win: &[u8], at_end: bool, profile: Profile) -> i64 {
    if win.len() < 4 {
        return 0;
    }
    let len = win.len() - 3;
    let f = FamTables::for_profile(profile);
    let tri = f.tri();
    // Deduplicate overlapping Pair2 lookups across stride-1 positions with ILP2 unrolling:
    // pair[0..2] once, each interior pair[1..len] twice, pair[len..len+2] once.
    let mut a0 = i64::from(f.pair[u16::from_le_bytes([win[0], win[1]]) as usize])
        + i64::from(f.pair[u16::from_le_bytes([win[len], win[len + 1]]) as usize])
        - 128 * (len as i64)
        + 64 * i64::from(at_end);
    let mut a1 = 0i64;
    let mut ip0 = 0i64;
    let mut ip1 = 0i64;
    let mut slice = &win[..len + 2];
    while slice.len() >= 8 {
        let w = load_u64(slice, 0);
        let x0 = w as u32;
        let x1 = (w >> 8) as u32;
        a0 += f.ft_res_64(x0, tri);
        ip0 += i64::from(f.pair[((x0 >> 8) & 0xffff) as usize]);
        a1 += f.ft_res_64(x1, tri);
        ip1 += i64::from(f.pair[((x1 >> 8) & 0xffff) as usize]);
        slice = &slice[2..];
    }
    for w in slice.windows(4) {
        let x = u32::from_le_bytes([w[0], w[1], w[2], w[3]]);
        a0 += f.ft_res_64(x, tri);
        ip0 += i64::from(f.pair[((x >> 8) & 0xffff) as usize]);
    }
    let x_last = u32::from_le_bytes(*win.last_chunk::<4>().unwrap());
    a0 += f.ft_res_64(x_last, tri);
    a0 + a1 + ((ip0 + ip1) << 1)
}

/// Branchless check for the 11 ASCII trailing punctuation bytes safely peelable
/// after an alphanumeric/UTF-8 byte on `Words128K` misses (`. , ; : ! ? ) ] } " '`).
#[cfg(feature = "v3")]
#[inline(always)]
const fn is_trail_punct(b: u8) -> bool {
    const LO: u64 = (1u64 << b'!')
        | (1u64 << b'"')
        | (1u64 << b'\'')
        | (1u64 << b')')
        | (1u64 << b',')
        | (1u64 << b'.')
        | (1u64 << b':')
        | (1u64 << b';')
        | (1u64 << b'?');
    (b < 64 && ((LO >> b) & 1) != 0) || (b & !0x20) == b']'
}

#[cfg(feature = "v3")]
#[inline(always)]
const fn is_peel_prev(b: u8) -> bool {
    b >= 0x80 || b.is_ascii_alphanumeric()
}

#[cfg(feature = "v3")]
#[derive(Clone, Copy)]
struct FamLookup(&'static [u8; WORD_STRIDE]);

#[cfg(feature = "v3")]
impl FamLookup {
    #[inline(always)]
    fn score_seg(self, pad: &[u8], s: usize, e: usize, n: usize, profile: Profile) -> i64 {
        let len = e - s;
        if len <= 16
            && let Some((bucket, lane)) =
                FamTables::probe_word_quad(FamTables::word_hash(pad, s, e))
        {
            let packed = u16::from_le_bytes(self.0.as_chunks::<2>().0[bucket]);
            let nib = ((packed >> (lane * 4)) & 0xf) as u8;
            if nib != 0 {
                return i64::from(nib) * 128;
            }
            return score_short_fallback(&pad[s + 7..e + 10], e == n, profile);
        }
        if (2..=17).contains(&len)
            && is_trail_punct(pad[8 + e - 1])
            && is_peel_prev(pad[8 + e - 2])
            && let Some((bucket, lane)) =
                FamTables::probe_word_quad(FamTables::word_hash(pad, s, e - 1))
        {
            let packed = u16::from_le_bytes(self.0.as_chunks::<2>().0[bucket]);
            let nib = ((packed >> (lane * 4)) & 0xf) as u8;
            if nib != 0 {
                return i64::from(nib + 1) * 128;
            }
        }
        score_short_fallback(&pad[s + 7..e + 10], e == n, profile)
    }
}

/// Fast `<= 128 B` word scanner: unrolled 64-byte mask blocks with end-bit folded into
/// the mask on `n < 64` (zero outer-loop overhead on the hottest `<= 64 B` strings).
#[cfg(feature = "v3")]
#[inline(always)]
fn score_words_128(b: &[u8], profile: Profile, lookup: FamLookup) -> u64 {
    let n = b.len().min(SHORT);
    let mut pad = [255u8; SHORT + 16];
    pad[8..8 + n].copy_from_slice(&b[..n]);
    let mut start = 0usize;
    let mut sum = 0i64;
    let mut mask0 = spaces(load_u64(&pad, 8))
        | (spaces(load_u64(&pad, 16)) << 8)
        | (spaces(load_u64(&pad, 24)) << 16)
        | (spaces(load_u64(&pad, 32)) << 24);
    if n > 32 {
        mask0 |= (spaces(load_u64(&pad, 40)) << 32)
            | (spaces(load_u64(&pad, 48)) << 40)
            | (spaces(load_u64(&pad, 56)) << 48)
            | (spaces(load_u64(&pad, 64)) << 56);
    }
    mask0 &= !1;
    if n < 64 {
        mask0 |= 1u64 << n;
    }
    while mask0 != 0 {
        let end = mask0.trailing_zeros() as usize;
        mask0 &= mask0 - 1;
        sum += lookup.score_seg(&pad, start, end, n, profile);
        start = end;
    }
    if n >= 64 {
        if n > 64 {
            let mut mask1 = spaces(load_u64(&pad, 72))
                | (spaces(load_u64(&pad, 80)) << 8)
                | (spaces(load_u64(&pad, 88)) << 16)
                | (spaces(load_u64(&pad, 96)) << 24);
            if n > 96 {
                mask1 |= (spaces(load_u64(&pad, 104)) << 32)
                    | (spaces(load_u64(&pad, 112)) << 40)
                    | (spaces(load_u64(&pad, 120)) << 48)
                    | (spaces(load_u64(&pad, 128)) << 56);
            }
            if n < 128 {
                mask1 |= 1u64 << (n - 64);
            }
            while mask1 != 0 {
                let end = 64 + mask1.trailing_zeros() as usize;
                mask1 &= mask1 - 1;
                sum += lookup.score_seg(&pad, start, end, n, profile);
                start = end;
            }
        }
        if start < n {
            sum += lookup.score_seg(&pad, start, n, n, profile);
        }
    }
    ((sum + 64) >> 7).clamp(1, n as i64) as u64
}

/// Compact single-loop word scanner for `129..=256 B` (`score_main_short_256`).
#[cfg(feature = "v3")]
#[inline(always)]
fn score_words_loop_256(b: &[u8], profile: Profile, lookup: FamLookup) -> u64 {
    let n = b.len().min(SHORT_BALANCED);
    let mut pad = [255u8; SHORT_BALANCED + 16];
    pad[8..8 + n].copy_from_slice(&b[..n]);
    let mut start = 0usize;
    let mut sum = 0i64;
    let mut off = 0usize;
    while off < n {
        let base = off & 192;
        let mut mask = spaces(load_u64(&pad, 8 + base))
            | (spaces(load_u64(&pad, 16 + base)) << 8)
            | (spaces(load_u64(&pad, 24 + base)) << 16)
            | (spaces(load_u64(&pad, 32 + base)) << 24);
        if n > off + 32 {
            mask |= (spaces(load_u64(&pad, 40 + base)) << 32)
                | (spaces(load_u64(&pad, 48 + base)) << 40)
                | (spaces(load_u64(&pad, 56 + base)) << 48)
                | (spaces(load_u64(&pad, 64 + base)) << 56);
        }
        if off == 0 {
            mask &= !1;
        }
        if n - off < 64 {
            mask |= 1u64 << (n - off);
        }
        while mask != 0 {
            let end = off + mask.trailing_zeros() as usize;
            mask &= mask - 1;
            sum += lookup.score_seg(&pad, start, end, n, profile);
            start = end;
        }
        off += 64;
    }
    if start < n {
        sum += lookup.score_seg(&pad, start, n, n, profile);
    }
    ((sum + 64) >> 7).clamp(1, n as i64) as u64
}

/// Score `129..=512`-byte (or `257..=512`-byte in `Mode::Balanced`) strings unsampled
/// with `Pair2 + Four64 + ShortTri32`.
#[cfg(feature = "v3")]
#[inline]
fn score_medium_pft(b: &[u8], f: &FamTables<'_>) -> u64 {
    let n = b.len();
    let tri = f.tri();
    let at = |i: usize| b.get(i).copied().unwrap_or(255);
    let pft = |x: u32| f.pft_raw_64(x, tri);
    let mut s0 = pft(u32::from_le_bytes([255, b[0], at(1), at(2)]));
    let mut s1 = 0i64;
    let mut count = 1i64;
    let mut s = &b[1..];
    while s.len() >= 12 {
        let w0 = load_u64(s, 0);
        let w1 = load_u64(s, 4);
        s0 += pft(w0 as u32) + pft(w1 as u32);
        s1 += pft((w0 >> 16) as u32) + pft((w1 >> 16) as u32);
        count += 4;
        s = &s[8..];
    }
    while let Some(w) = s.first_chunk::<4>() {
        s0 += pft(u32::from_le_bytes(*w));
        count += 1;
        s = &s[2..];
    }
    let mut i = (count as usize) * 2;
    while i < n {
        let x = u32::from_le_bytes([b[i - 1], b[i], at(i + 1), at(i + 2)]);
        s0 += pft(x);
        count += 1;
        i += 2;
    }
    finish64(s0 + s1 - 128 * count, n)
}

#[inline(always)]
fn ends_pf(b: &[u8], body: usize, f: &FamTables<'_>) -> i64 {
    let at = |i: usize| b.get(i).copied().unwrap_or(255);
    let mut sum = f.pf_64(u32::from_le_bytes([255, b[0], at(1), at(2)]));
    let mut idx = 2 * body + 2;
    while idx < b.len() {
        sum += f.pf_64(u32::from_le_bytes([
            b[idx - 1],
            b[idx],
            at(idx + 1),
            at(idx + 2),
        ]));
        idx += 2;
    }
    sum
}

/// Exact unsampled Stage-1 `Pair2 + Four64` across every byte (matches `Stream` & `Fragment`).
#[inline]
fn score_full_core(b: &[u8], f: &FamTables<'_>) -> u64 {
    let n = b.len();
    if n < 8 {
        let at = |i: usize| b.get(i).copied().unwrap_or(255);
        let mut sum = 0i64;
        let mut i = 0;
        while i < n {
            let left = if i == 0 { 255 } else { b[i - 1] };
            sum += f.pf_64(u32::from_le_bytes([left, b[i], at(i + 1), at(i + 2)]));
            i += 2;
        }
        return finish64(sum, n);
    }
    let body = (n - 6) / 2;
    if n <= 65_536 {
        let total = ends_pf(b, body, f) + score_contiguous_pf(&b[1..2 * body + 3], f);
        return finish64(total, n);
    }
    let mut total = i128::from(ends_pf(b, body, f));
    // Chunk interior so i64 subtotals never overflow even on multi-GiB slices.
    const CHUNK: usize = 1 << 24;
    let mut pos = 0;
    let end = 2 * body;
    while pos < end {
        let stop = (pos + CHUNK).min(end);
        total += i128::from(score_contiguous_pf(&b[pos + 1..stop + 3], f));
        pos = stop;
    }
    finish64_wide(total, n)
}

#[inline(never)]
fn score_full(text: &str, profile: Profile) -> u64 {
    let f = &FamTables::for_profile(profile);
    let b = text.as_bytes();
    let n = b.len();
    if !b[0].is_ascii()
        && let Some(v) = unicode_run(text, profile, true)
    {
        return v;
    }
    if let Some(r) = run_candidate(b, profile).filter(|r| r.matches(b)) {
        return run_for_profile(r, profile, f, n);
    }
    score_full_core(b, f)
}

/// Fast/Tiny mode (`512 B` or `2,048 B` cap) using grouped single-buffer reads + block runs.
#[inline(never)]
fn score_fast(text: &str, profile: Profile, cap: usize) -> u64 {
    let b = text.as_bytes();
    let n = b.len();
    let body = n.saturating_sub(3) / 2;
    let take = cap / 2;
    if body <= take {
        return score_full(text, profile);
    }
    let f = &FamTables::for_profile(profile);
    if !b[0].is_ascii()
        && let Some(v) = unicode_run(text, profile, false)
    {
        return v;
    }
    let count = cap / 32;
    let slack = body - take;
    if let Some(r) = run_candidate(b, profile).filter(|r| {
        r.matches(&b[..3])
            && r.matches(&b[n - 3..])
            && (0..count).all(|i| {
                let start = 1 + 32 * i + (paired_offset(2 * slack, i, count) & !1);
                r.matches(&b[start..start + 34])
            })
    }) {
        return run_for_profile(r, profile, f, n);
    }
    const GROUP: usize = 16;
    let var_dig = variable_digits(profile);
    let mut sum64 = 0i64;
    let mut sum4096 = 0i64;
    let mut rows = [[0u8; 36]; GROUP];
    let at = |i: usize| b.get(i).copied().unwrap_or(255);
    let mut ends = f.pf_64(u32::from_le_bytes([255, b[0], at(1), at(2)]));
    let j = (n - 1) & !1;
    ends += f.pf_64(u32::from_le_bytes([b[j - 1], b[j], at(j + 1), 255]));
    for base in (0..count).step_by(GROUP) {
        for (lane, row) in rows.iter_mut().enumerate() {
            let i = base + lane;
            let start = 1 + 32 * i + (paired_offset(2 * slack, i, count) & !1);
            if start + 36 <= n {
                *row = *b[start..].first_chunk().unwrap();
            } else {
                row[..34].copy_from_slice(&b[start..start + 34]);
                row[34] = 255;
                row[35] = 255;
            }
        }
        for row in &rows {
            let b0 = row[0];
            if b0 < 128
                && !(var_dig && b0.is_ascii_digit())
                && row[16] == b0
                && row[32] == b0
                && row[..34].iter().all(|&c| c == b0)
            {
                sum4096 += 32 * i64::from(f.repeat_rate(b0));
            } else {
                let mut s0 = 0i64;
                let mut s1 = 0i64;
                for k in (0..8).step_by(2) {
                    let w0 = load_u64(row, k * 4);
                    let w1 = load_u64(row, k * 4 + 4);
                    s0 += f.pf_raw_64(w0 as u32) + f.pf_raw_64(w1 as u32);
                    s1 += f.pf_raw_64((w0 >> 16) as u32) + f.pf_raw_64((w1 >> 16) as u32);
                }
                sum64 += s0 + s1 - 16 * 128;
            }
        }
    }
    let sample4096 = (sum64 << 6) + sum4096;
    let total = i128::from(ends) * 64 + i128::from(sample4096) * body as i128 / take as i128;
    finish4096(total, n)
}

/// Grouped 64-block staged sampling for 32-byte strata (`4 KiB`, `8 KiB`, `16 KiB`).
#[inline(never)]
fn sample_blocks32(
    b: &[u8],
    slack: usize,
    count: usize,
    profile: Profile,
    f: &FamTables<'_>,
) -> i64 {
    const BLOCK: usize = 32;
    const GROUP: usize = 64;
    debug_assert!(count.is_multiple_of(GROUP));
    debug_assert!(BLOCK * count + 2 * slack + 6 <= b.len());
    let var_dig = variable_digits(profile);
    let mut s0 = 0i64;
    let mut s1 = 0i64;
    let mut scored_rows = 0i64;
    let mut sum4096 = 0i64;
    let mut keys = [[0u8; BLOCK + 4]; GROUP];
    for start in (0..count).step_by(GROUP) {
        for (j, row) in keys.iter_mut().enumerate() {
            let i = start + j;
            let at = BLOCK * i + (paired_offset(2 * slack, i, count) & !1) + 1;
            *row = *b[at..].first_chunk::<36>().unwrap();
        }
        for row in &keys {
            let w0 = load_u64(row, 0);
            let w4 = load_u64(row, 16);
            if w0 == w4 {
                let b0 = w0 as u8;
                let splat = u64::from(b0).wrapping_mul(0x0101_0101_0101_0101);
                if b0 < 128
                    && !(var_dig && b0.is_ascii_digit())
                    && w0 == splat
                    && load_u64(row, 8) == splat
                    && load_u64(row, 24) == splat
                    && u16::from_le_bytes([row[32], row[33]]) == splat as u16
                {
                    sum4096 += (BLOCK as i64) * i64::from(f.repeat_rate(b0));
                    continue;
                }
            }
            for off in [0usize, 8, 16, 24] {
                let wa = load_u64(row, off);
                let wb = load_u64(row, off + 4);
                s0 += f.pf_raw_64(wa as u32) + f.pf_raw_64(wb as u32);
                s1 += f.pf_raw_64((wa >> 16) as u32) + f.pf_raw_64((wb >> 16) as u32);
            }
            scored_rows += 1;
        }
    }
    let sum64 = s0 + s1 - scored_rows * ((BLOCK as i64 / 2) * 128);
    (sum64 << 6) + sum4096
}

/// Grouped 64-block staged sampling for 16-byte strata (`mix24` 24 KiB or `Balanced` 32 KiB).
#[inline(never)]
fn sample_blocks16<const WINDOWS: usize>(
    b: &[u8],
    slack: usize,
    fractions: &[u64; WINDOWS],
    profile: Profile,
    f: &FamTables<'_>,
) -> i64 {
    const WIDTH: usize = 16;
    const GROUP: usize = 64;
    const {
        assert!(WINDOWS.is_multiple_of(GROUP));
    }
    debug_assert!(WIDTH * WINDOWS + 2 * slack + 6 <= b.len());
    let var_dig = variable_digits(profile);
    let mut s0 = 0i64;
    let mut s1 = 0i64;
    let mut scored_rows = 0i64;
    let mut sum4096 = 0i64;
    let mut rows = [[0u8; WIDTH + 4]; GROUP];
    let (groups, _) = fractions.as_chunks::<GROUP>();
    for (block, fracs) in groups.iter().enumerate() {
        let base_off = 1 + block * (GROUP * WIDTH);
        for (j, row) in rows.iter_mut().enumerate() {
            let at = base_off + WIDTH * j + frac_even_byte(fracs[j], slack);
            *row = *b[at..].first_chunk::<20>().unwrap();
        }
        for row in &rows {
            let w0 = load_u64(row, 0);
            let w2 = load_u64(row, 8);
            if w0 == w2 {
                let b0 = w0 as u8;
                let splat = u64::from(b0).wrapping_mul(0x0101_0101_0101_0101);
                if b0 < 128
                    && !(var_dig && b0.is_ascii_digit())
                    && w0 == splat
                    && u16::from_le_bytes([row[16], row[17]]) == (splat as u16)
                {
                    sum4096 += (WIDTH as i64) * i64::from(f.repeat_rate(b0));
                    continue;
                }
            }
            for off in [0usize, 8] {
                let wa = load_u64(row, off);
                let wb = load_u64(row, off + 4);
                s0 += f.pf_raw_64(wa as u32) + f.pf_raw_64(wb as u32);
                s1 += f.pf_raw_64((wa >> 16) as u32) + f.pf_raw_64((wb >> 16) as u32);
            }
            scored_rows += 1;
        }
    }
    let sum64 = s0 + s1 - scored_rows * ((WIDTH as i64 / 2) * 128);
    (sum64 << 6) + sum4096
}

/// Unified `192 KiB` L2-resident `Mode::Selective` / `Mode::Balanced` scorer for
/// `Profile::Universal` (uses `Pair2 + Four64` directly without `Words128K` or
/// `ShortTri32`, matching `Stream`/`Fragment` bit-exact up to 4/8 KiB and running
/// 1.5x–3.2x faster on short prompts).
#[inline]
fn score_universal_main(text: &str, balanced: bool) -> u64 {
    let limit = if balanced { 8199 } else { 4103 };
    if text.len() <= limit {
        score_full(text, Profile::Universal)
    } else {
        score_main_long(text, Profile::Universal, balanced)
    }
}

/// Main `Mode::Selective` and `Mode::Balanced` scorer (thin tail-call dispatcher
/// to the cache-tier helpers so `Estimator::tokens` keeps a zero-spill frame).
#[inline]
fn score_main(text: &str, profile: Profile, balanced: bool) -> u64 {
    #[cfg(feature = "v3")]
    {
        if profile == Profile::Universal {
            return score_universal_main(text, balanced);
        }
        let n = text.len();
        let short_cap = if balanced {
            SHORT_BALANCED
        } else {
            SHORT_SELECTIVE
        };
        if n <= SHORT {
            score_main_short(text, profile)
        } else if n <= short_cap {
            score_main_short_256(text, profile)
        } else if n <= MEDIUM_TRI {
            score_main_medium(text, profile)
        } else {
            score_main_long(text, profile, balanced)
        }
    }
    #[cfg(not(feature = "v3"))]
    {
        let _ = profile;
        score_universal_main(text, balanced)
    }
}

/// Specialized `score_main` path for short strings (`1..=128 B`), used by
/// `Estimator::tokens` and L2-tiled `tokens_batch_into` Pass 1.
#[cfg(feature = "v3")]
#[inline(never)]
fn score_main_short(text: &str, profile: Profile) -> u64 {
    let b = text.as_bytes();
    let n = b.len();
    if !b[0].is_ascii()
        && let Some(v) = unicode_run(text, profile, true)
    {
        return v;
    }
    if let Some(r) = run_candidate(b, profile).filter(|r| r.matches(b)) {
        let f = FamTables::for_profile(profile);
        return run_for_profile(r, profile, &f, n);
    }
    let w = &WORDS.0.as_chunks::<WORD_STRIDE>().0[usize::from(profile.index())];
    score_words_128(b, profile, FamLookup(w))
}

/// Specialized `score_main` path for extended word-tier strings (`129..=short_cap`).
#[cfg(feature = "v3")]
#[inline(never)]
fn score_main_short_256(text: &str, profile: Profile) -> u64 {
    let b = text.as_bytes();
    let n = b.len();
    if !b[0].is_ascii()
        && let Some(v) = unicode_run(text, profile, true)
    {
        return v;
    }
    if let Some(r) = run_candidate(b, profile).filter(|r| r.matches(b)) {
        let f = FamTables::for_profile(profile);
        return run_for_profile(r, profile, &f, n);
    }
    let w = &WORDS.0.as_chunks::<WORD_STRIDE>().0[usize::from(profile.index())];
    score_words_loop_256(b, profile, FamLookup(w))
}

/// Specialized `score_main` path for medium strings (`short_cap < n <= 512`), used by
/// `Estimator::tokens` and L2-tiled `tokens_batch_into` Pass 2.
#[cfg(feature = "v3")]
#[inline(never)]
fn score_main_medium(text: &str, profile: Profile) -> u64 {
    let f = &FamTables::for_profile(profile);
    let b = text.as_bytes();
    let n = b.len();
    if !b[0].is_ascii()
        && let Some(v) = unicode_run(text, profile, true)
    {
        return v;
    }
    if let Some(r) = run_candidate(b, profile).filter(|r| r.matches(b)) {
        return run_for_profile(r, profile, f, n);
    }
    score_medium_pft(b, f)
}

/// Specialized `score_main` path for long strings (`n > 512`), used by
/// `Estimator::tokens` and L2-tiled `tokens_batch_into` Pass 3.
#[inline(never)]
fn score_main_long(text: &str, profile: Profile, balanced: bool) -> u64 {
    let f = &FamTables::for_profile(profile);
    let b = text.as_bytes();
    let n = b.len();
    let body = n.saturating_sub(6) / 2;
    if n >= 131_072 || (balanced && n >= 32_768) {
        if !b[0].is_ascii()
            && let Some(v) = unicode_run(text, profile, false)
        {
            return v;
        }
        let use_bal32 = balanced && n >= 131_072;
        let pairs = if use_bal32 {
            BAL32_BYTES / 2
        } else {
            MIX24_BYTES / 2
        };
        let slack = body - pairs;
        if let Some(r) = run_candidate(b, profile).filter(|r| {
            r.matches(&b[..6])
                && r.matches(&b[n - 7..])
                && (0..64).all(|k| {
                    let at = if use_bal32 {
                        let idx = k * 32;
                        1 + 16 * idx + frac_even_byte(BAL32_FRACTIONS[idx], slack)
                    } else {
                        let idx = k * 24;
                        1 + 16 * idx + frac_even_byte(MIX24_FRACTIONS[idx], slack)
                    };
                    r.matches(&b[at..at + 18])
                })
        }) {
            return run_for_profile(r, profile, f, n);
        }
        let sample4096 = if use_bal32 {
            sample_blocks16::<BAL32_WINDOWS>(b, slack, &BAL32_FRACTIONS, profile, f)
        } else {
            sample_blocks16::<MIX24_WINDOWS>(b, slack, &MIX24_FRACTIONS, profile, f)
        };
        let total = i128::from(ends_pf(b, body, f)) * 64
            + i128::from(sample4096) * body as i128 / pairs as i128;
        return finish4096(total, n);
    }
    let cap = if balanced {
        8192
    } else if n < 32_768 {
        4096
    } else {
        16_384
    };
    let take = cap / 2;
    if body <= take {
        if !b[0].is_ascii()
            && let Some(v) = unicode_run(text, profile, true)
        {
            return v;
        }
        if let Some(r) = run_candidate(b, profile).filter(|r| r.matches(b)) {
            return run_for_profile(r, profile, f, n);
        }
        let total = i128::from(ends_pf(b, body, f))
            + i128::from(score_contiguous_pf(&b[1..2 * body + 3], f));
        return finish64_wide(total, n);
    }
    if !b[0].is_ascii()
        && let Some(v) = unicode_run(text, profile, false)
    {
        return v;
    }
    let count = cap / 32;
    let slack = body - take;
    if let Some(r) = run_candidate(b, profile).filter(|r| {
        r.matches(&b[..6])
            && r.matches(&b[n - 7..])
            && (0..count).all(|i| {
                let at = 32 * i + (paired_offset(2 * slack, i, count) & !1);
                r.matches(&b[at..at + 38])
            })
    }) {
        return run_for_profile(r, profile, f, n);
    }
    let sample4096 = sample_blocks32(b, slack, count, profile, f);
    let total =
        i128::from(ends_pf(b, body, f)) * 64 + i128::from(sample4096) * body as i128 / take as i128;
    finish4096(total, n)
}

// =========================================================================
// Single-pass shared-hash 11-profile kernel for tokens_range (bit-exact)
// =========================================================================

// Lane 0 is Universal (row 26), lanes 1..=10 are FRONTIER_INDICES.
// None of these 11 profiles use GLM variable_digits (16 | 22).
#[cfg(feature = "v3")]
mod range_kernel {
    use super::*;

    const RANGE_LANES: usize = 11;
    const RANGE_IDX: [usize; RANGE_LANES] = [
        UNIVERSAL_INDEX as usize,
        FRONTIER_INDICES[0] as usize,
        FRONTIER_INDICES[1] as usize,
        FRONTIER_INDICES[2] as usize,
        FRONTIER_INDICES[3] as usize,
        FRONTIER_INDICES[4] as usize,
        FRONTIER_INDICES[5] as usize,
        FRONTIER_INDICES[6] as usize,
        FRONTIER_INDICES[7] as usize,
        FRONTIER_INDICES[8] as usize,
        FRONTIER_INDICES[9] as usize,
    ];

    struct RangeTables<'a> {
        pairs: [&'a [u8; PAIRS]; RANGE_LANES],
        fours: [&'a [u8; S4]; RANGE_LANES],
    }

    impl<'a> RangeTables<'a> {
        #[inline]
        fn load() -> Self {
            let rows = FAMS.0.as_chunks::<FAM_STRIDE>().0;
            let pair_at = |k: usize| -> &'static [u8; PAIRS] {
                rows[RANGE_IDX[k]][..PAIRS].try_into().unwrap()
            };
            let four_at =
                |k: usize| -> &'static [u8; S4] { rows[RANGE_IDX[k]][PAIRS..].try_into().unwrap() };
            Self {
                pairs: core::array::from_fn(pair_at),
                fours: core::array::from_fn(four_at),
            }
        }

        #[inline(always)]
        fn repeat_rate(lane: usize, b: u8) -> i16 {
            let row = &REPEAT.0.as_chunks::<512>().0[RANGE_IDX[lane]];
            let o = usize::from(b) * 2;
            i16::from_le_bytes([row[o], row[o + 1]])
        }

        #[inline(always)]
        fn add_pf_raw(&self, x: u32, sums: &mut [i64; RANGE_LANES]) {
            let p0 = (x & 0xffff) as usize;
            let p1 = ((x >> 8) & 0xffff) as usize;
            let (slot, tag) = four_slot_tag(x);
            let hit = FOUR_TAGS.0[slot] == tag;
            if hit {
                for k in 0..RANGE_LANES {
                    sums[k] += i64::from(self.pairs[k][p0])
                        + i64::from(self.pairs[k][p1])
                        + i64::from(self.fours[k][slot] as i8);
                }
            } else {
                for k in 0..RANGE_LANES {
                    sums[k] += i64::from(self.pairs[k][p0]) + i64::from(self.pairs[k][p1]);
                }
            }
        }
    }

    /// 8-way unrolled sum over two independent 4-gram hit streams (`f_even` and `f_odd`).
    #[inline(always)]
    fn sum_fours_8(ftab: &[u8; S4], f_even: &[u16], f_odd: &[u16]) -> i64 {
        let mut f0 = 0i32;
        let mut f1 = 0i32;
        let mut f2 = 0i32;
        let mut f3 = 0i32;
        let (fec, fer) = f_even.as_chunks::<8>();
        for &[s0, s1, s2, s3, s4, s5, s6, s7] in fec {
            f0 += i32::from(ftab[s0 as usize] as i8) + i32::from(ftab[s4 as usize] as i8);
            f1 += i32::from(ftab[s1 as usize] as i8) + i32::from(ftab[s5 as usize] as i8);
            f2 += i32::from(ftab[s2 as usize] as i8) + i32::from(ftab[s6 as usize] as i8);
            f3 += i32::from(ftab[s3 as usize] as i8) + i32::from(ftab[s7 as usize] as i8);
        }
        for &slot in fer {
            f0 += i32::from(ftab[slot as usize] as i8);
        }
        let (foc, for_) = f_odd.as_chunks::<8>();
        for &[s0, s1, s2, s3, s4, s5, s6, s7] in foc {
            f0 += i32::from(ftab[s0 as usize] as i8) + i32::from(ftab[s4 as usize] as i8);
            f1 += i32::from(ftab[s1 as usize] as i8) + i32::from(ftab[s5 as usize] as i8);
            f2 += i32::from(ftab[s2 as usize] as i8) + i32::from(ftab[s6 as usize] as i8);
            f3 += i32::from(ftab[s3 as usize] as i8) + i32::from(ftab[s7 as usize] as i8);
        }
        for &slot in for_ {
            f0 += i32::from(ftab[slot as usize] as i8);
        }
        i64::from(f0 + f1 + f2 + f3)
    }

    #[inline]
    fn range_ends_pf(b: &[u8], body: usize, rt: &RangeTables<'_>) -> [i64; RANGE_LANES] {
        let at = |i: usize| b.get(i).copied().unwrap_or(255);
        let mut sums = [0i64; RANGE_LANES];
        rt.add_pf_raw(u32::from_le_bytes([255, b[0], at(1), at(2)]), &mut sums);
        let mut pairs = 1i64;
        let mut idx = 2 * body + 2;
        while idx < b.len() {
            rt.add_pf_raw(
                u32::from_le_bytes([b[idx - 1], b[idx], at(idx + 1), at(idx + 2)]),
                &mut sums,
            );
            pairs += 1;
            idx += 2;
        }
        let bias = 128 * pairs;
        for s in &mut sums {
            *s -= bias;
        }
        sums
    }

    #[inline]
    fn range_contiguous_pf(mut b: &[u8], rt: &RangeTables<'_>) -> [i64; RANGE_LANES] {
        const CHUNK_BLKS: usize = 512; // 512 * 16 B = 8,192 B (4,096 steps per sweep)
        let mut sums = [0i64; RANGE_LANES];
        let mut f_even = [0u16; CHUNK_BLKS * 4 + 1];
        let mut f_odd = [0u16; CHUNK_BLKS * 4 + 1];
        while b.len() >= 20 {
            let n16 = ((b.len() - 4) / 16).min(CHUNK_BLKS);
            let mut nfe = 0usize;
            let mut nfo = 0usize;
            for blk in 0..n16 {
                let off = blk * 16;
                for sub in [0usize, 4, 8, 12] {
                    let w = load_u64(b, off + sub);
                    let (s0, t0) = four_slot_tag(w as u32);
                    let h0 = usize::from(FOUR_TAGS.0[s0] == t0);
                    f_even[nfe] = s0 as u16;
                    nfe += h0;
                    let (s1, t1) = four_slot_tag((w >> 16) as u32);
                    let h1 = usize::from(FOUR_TAGS.0[s1] == t1);
                    f_odd[nfo] = s1 as u16;
                    nfo += h1;
                }
            }
            let fe = &f_even[..nfe];
            let fo = &f_odd[..nfo];
            let bias = 128 * 8 * (n16 as i64);
            for k in 0..RANGE_LANES {
                let ptab = rt.pairs[k];
                let mut p0 = 0u32;
                let mut p1 = 0u32;
                let mut p2 = 0u32;
                let mut p3 = 0u32;
                for blk in 0..n16 {
                    let off = blk * 16;
                    let w0 = load_u64(b, off);
                    let w1 = load_u64(b, off + 4);
                    let w2 = load_u64(b, off + 8);
                    let w3 = load_u64(b, off + 12);
                    p0 += u32::from(ptab[(w0 & 0xffff) as usize])
                        + u32::from(ptab[(w1 & 0xffff) as usize])
                        + u32::from(ptab[(w2 & 0xffff) as usize])
                        + u32::from(ptab[(w3 & 0xffff) as usize]);
                    p1 += u32::from(ptab[((w0 >> 8) & 0xffff) as usize])
                        + u32::from(ptab[((w1 >> 8) & 0xffff) as usize])
                        + u32::from(ptab[((w2 >> 8) & 0xffff) as usize])
                        + u32::from(ptab[((w3 >> 8) & 0xffff) as usize]);
                    p2 += u32::from(ptab[((w0 >> 16) & 0xffff) as usize])
                        + u32::from(ptab[((w1 >> 16) & 0xffff) as usize])
                        + u32::from(ptab[((w2 >> 16) & 0xffff) as usize])
                        + u32::from(ptab[((w3 >> 16) & 0xffff) as usize]);
                    p3 += u32::from(ptab[((w0 >> 24) & 0xffff) as usize])
                        + u32::from(ptab[((w1 >> 24) & 0xffff) as usize])
                        + u32::from(ptab[((w2 >> 24) & 0xffff) as usize])
                        + u32::from(ptab[((w3 >> 24) & 0xffff) as usize]);
                }
                sums[k] += i64::from(p0 + p1 + p2 + p3) + sum_fours_8(rt.fours[k], fe, fo) - bias;
            }
            b = &b[n16 * 16..];
        }
        let mut tail_steps = 0i64;
        while let Some(w) = b.first_chunk::<4>() {
            rt.add_pf_raw(u32::from_le_bytes(*w), &mut sums);
            tail_steps += 1;
            b = &b[2..];
        }
        if tail_steps != 0 {
            let bias = 128 * tail_steps;
            for s in &mut sums {
                *s -= bias;
            }
        }
        sums
    }

    /// Cold fallback for the rare `< 2%` case where a `WORD_QUADS` tag matches
    /// globally but one specific frontier lane has `nib == 0` (omitted word).
    #[inline(never)]
    fn score_hit_miss_lane(
        b: &[u8],
        s: usize,
        len: usize,
        ptab: &[u8; PAIRS],
        ftab: &[u8; S4],
        ttab: &[u8; S3],
    ) -> i64 {
        let e = s + len;
        let n = b.len();
        let mut win = [255u8; 21];
        if s > 0 {
            win[0] = b[s - 1];
        }
        win[1..1 + len].copy_from_slice(&b[s..e]);
        if e < n {
            win[1 + len] = b[e];
            if e + 1 < n {
                win[2 + len] = b[e + 1];
            }
        }
        let p_first = u16::from_le_bytes([win[0], win[1]]) as usize;
        let p_last = u16::from_le_bytes([win[len], win[len + 1]]) as usize;
        let mut acc = i64::from(ptab[p_first]) + i64::from(ptab[p_last]) - 128 * (len as i64)
            + 64 * i64::from(e == n);
        let mut interior = 0i64;
        for w in win[..len + 2].windows(4) {
            let x = u32::from_le_bytes([w[0], w[1], w[2], w[3]]);
            let (s4, t4) = four_slot_tag(x);
            let v4 = i64::from(ftab[s4] as i8);
            let r4 = if FOUR_TAGS.0[s4] == t4 { v4 } else { 0 };
            let (s3, t3) = tri_slot_tag(x);
            let v3 = i64::from(ttab[s3] as i8);
            let r3 = if TRI_TAGS.0[s3] == t3 { v3 } else { 0 };
            acc += r4 + r3;
            interior += i64::from(ptab[((x >> 8) & 0xffff) as usize]);
        }
        let last = &win[len - 1..len + 3];
        let x_last = u32::from_le_bytes([last[0], last[1], last[2], last[3]]);
        let (s4, t4) = four_slot_tag(x_last);
        let v4 = i64::from(ftab[s4] as i8);
        let r4 = if FOUR_TAGS.0[s4] == t4 { v4 } else { 0 };
        let (s3, t3) = tri_slot_tag(x_last);
        let v3 = i64::from(ttab[s3] as i8);
        let r3 = if TRI_TAGS.0[s3] == t3 { v3 } else { 0 };
        acc += r4 + r3;
        acc + (interior << 1)
    }

    #[inline(always)]
    fn sum_fb_hits(
        edge: &[u16],
        intp: &[u16],
        fours: &[u16],
        tris: &[u16],
        ptab: &[u8; PAIRS],
        ftab: &[u8; S4],
        ttab: &[u8; S3],
    ) -> i64 {
        let mut a0 = 0i64;
        let mut a1 = 0i64;
        let mut a2 = 0i64;
        let mut a3 = 0i64;
        let (ec, er) = edge.as_chunks::<4>();
        for &[p0, p1, p2, p3] in ec {
            a0 += i64::from(ptab[p0 as usize]);
            a1 += i64::from(ptab[p1 as usize]);
            a2 += i64::from(ptab[p2 as usize]);
            a3 += i64::from(ptab[p3 as usize]);
        }
        for &p in er {
            a0 += i64::from(ptab[p as usize]);
        }
        let mut ip0 = 0i64;
        let mut ip1 = 0i64;
        let mut ip2 = 0i64;
        let mut ip3 = 0i64;
        let (ic, ir) = intp.as_chunks::<4>();
        for &[p0, p1, p2, p3] in ic {
            ip0 += i64::from(ptab[p0 as usize]);
            ip1 += i64::from(ptab[p1 as usize]);
            ip2 += i64::from(ptab[p2 as usize]);
            ip3 += i64::from(ptab[p3 as usize]);
        }
        for &p in ir {
            ip0 += i64::from(ptab[p as usize]);
        }
        let (fc, fr) = fours.as_chunks::<4>();
        for &[f0, f1, f2, f3] in fc {
            a0 += i64::from(ftab[f0 as usize] as i8);
            a1 += i64::from(ftab[f1 as usize] as i8);
            a2 += i64::from(ftab[f2 as usize] as i8);
            a3 += i64::from(ftab[f3 as usize] as i8);
        }
        for &slot in fr {
            a0 += i64::from(ftab[slot as usize] as i8);
        }
        let (tc, tr) = tris.as_chunks::<4>();
        for &[t0, t1, t2, t3] in tc {
            a0 += i64::from(ttab[t0 as usize] as i8);
            a1 += i64::from(ttab[t1 as usize] as i8);
            a2 += i64::from(ttab[t2 as usize] as i8);
            a3 += i64::from(ttab[t3 as usize] as i8);
        }
        for &slot in tr {
            a0 += i64::from(ttab[slot as usize] as i8);
        }
        a0 + a1 + a2 + a3 + ((ip0 + ip1 + ip2 + ip3) << 1)
    }

    #[inline]
    fn range_short_words(b: &[u8], rt: &RangeTables<'_>) -> [u64; RANGE_LANES] {
        let n = b.len();
        let mut pad = [255u8; SHORT_BALANCED + 16];
        pad[8..8 + n].copy_from_slice(b);
        let tri_rows = TRIS.0.as_chunks::<S3>().0;
        let tris: [&[u8; S3]; RANGE_LANES - 1] =
            core::array::from_fn(|k| &tri_rows[RANGE_IDX[k + 1]]);
        let word_rows = WORDS.0.as_chunks::<WORD_STRIDE>().0;
        let words: [&[u8; WORD_STRIDE]; RANGE_LANES - 1] =
            core::array::from_fn(|k| &word_rows[RANGE_IDX[k + 1]]);

        // Pass 1: hash & probe shared WORD_QUADS / FOUR_TAGS / TRI_TAGS once into compact
        // stack hit-lists, then Pass 2 sweeps each of the 10 frontier profiles sequentially.
        let mut hits = [0u32; 258];
        let mut nh = 0usize;
        let mut edge_pairs = [0u16; 516];
        let mut ne = 0usize;
        let mut int_pairs = [0u16; 260];
        let mut ni = 0usize;
        let mut fb_fours = [0u16; 260];
        let mut nf = 0usize;
        let mut fb_tris = [0u16; 260];
        let mut nt = 0usize;
        let mut fb_bias = 0i64;

        let mut seg = |s: usize, e: usize| {
            let len = e - s;
            if len <= 16
                && let Some((bucket, lane)) =
                    FamTables::probe_word_quad(FamTables::word_hash(&pad, s, e))
            {
                hits[nh] = (bucket as u32)
                    | ((lane as u32) << 15)
                    | ((s as u32) << 17)
                    | ((len as u32) << 25);
                nh += 1;
                return;
            }
            if (2..=17).contains(&len)
                && is_trail_punct(pad[8 + e - 1])
                && is_peel_prev(pad[8 + e - 2])
                && let Some((bucket, lane)) =
                    FamTables::probe_word_quad(FamTables::word_hash(&pad, s, e - 1))
            {
                hits[nh] = (bucket as u32)
                    | ((lane as u32) << 15)
                    | ((s as u32) << 17)
                    | ((len as u32) << 25)
                    | (1u32 << 30);
                nh += 1;
                return;
            }
            let win = &pad[s + 7..e + 10];
            edge_pairs[ne] = u16::from_le_bytes([win[0], win[1]]);
            edge_pairs[ne + 1] = u16::from_le_bytes([win[len], win[len + 1]]);
            ne += 2;
            fb_bias += -128 * (len as i64) + 64 * i64::from(e == n);
            for w in win[..len + 2].windows(4) {
                let x = u32::from_le_bytes([w[0], w[1], w[2], w[3]]);
                int_pairs[ni] = ((x >> 8) & 0xffff) as u16;
                ni += 1;
                let (s4, t4) = four_slot_tag(x);
                let hit4 = usize::from(FOUR_TAGS.0[s4] == t4);
                fb_fours[nf] = s4 as u16;
                nf += hit4;
                let (s3, t3) = tri_slot_tag(x);
                let hit3 = usize::from(TRI_TAGS.0[s3] == t3);
                fb_tris[nt] = s3 as u16;
                nt += hit3;
            }
            let last = &win[len - 1..len + 3];
            let x_last = u32::from_le_bytes([last[0], last[1], last[2], last[3]]);
            let (s4, t4) = four_slot_tag(x_last);
            let hit4 = usize::from(FOUR_TAGS.0[s4] == t4);
            fb_fours[nf] = s4 as u16;
            nf += hit4;
            let (s3, t3) = tri_slot_tag(x_last);
            let hit3 = usize::from(TRI_TAGS.0[s3] == t3);
            fb_tris[nt] = s3 as u16;
            nt += hit3;
        };

        let mut start = 0usize;
        let mut off = 0usize;
        while off < n {
            let mut mask = spaces(load_u64(&pad, 8 + off))
                | (spaces(load_u64(&pad, 16 + off)) << 8)
                | (spaces(load_u64(&pad, 24 + off)) << 16)
                | (spaces(load_u64(&pad, 32 + off)) << 24);
            if n > off + 32 {
                mask |= (spaces(load_u64(&pad, 40 + off)) << 32)
                    | (spaces(load_u64(&pad, 48 + off)) << 40)
                    | (spaces(load_u64(&pad, 56 + off)) << 48)
                    | (spaces(load_u64(&pad, 64 + off)) << 56);
            }
            if off == 0 {
                mask &= !1;
            }
            while mask != 0 {
                let end = off + mask.trailing_zeros() as usize;
                mask &= mask - 1;
                seg(start, end);
                start = end;
            }
            off += 64;
        }
        seg(start, n);

        let hit_slice = &hits[..nh];
        let e_slice = &edge_pairs[..ne];
        let i_slice = &int_pairs[..ni];
        let f_slice = &fb_fours[..nf];
        let t_slice = &fb_tris[..nt];
        let has_fb = ne != 0;

        let mut out = [0u64; RANGE_LANES];
        out[0] = score_full_core(b, &FamTables::for_profile(Profile::Universal));

        for k in 1..RANGE_LANES {
            let wchunks = words[k - 1].as_chunks::<2>().0;
            let ptab = rt.pairs[k];
            let ftab = rt.fours[k];
            let ttab = tris[k - 1];
            let mut sum = 0i64;
            for &h in hit_slice {
                let bucket = (h & 0x7fff) as usize;
                let nib_shift = ((h >> 15) & 3) * 4;
                let nib = (u16::from_le_bytes(wchunks[bucket]) >> nib_shift) & 0xf;
                if nib != 0 {
                    let peel = ((h >> 30) & 1) as u16;
                    sum += i64::from(nib + peel) * 128;
                } else {
                    let s = ((h >> 17) & 0xff) as usize;
                    let len = ((h >> 25) & 0x1f) as usize;
                    sum += score_hit_miss_lane(b, s, len, ptab, ftab, ttab);
                }
            }
            if has_fb {
                sum += fb_bias + sum_fb_hits(e_slice, i_slice, f_slice, t_slice, ptab, ftab, ttab);
            }
            out[k] = ((sum + 64) >> 7).clamp(1, n as i64) as u64;
        }
        out
    }

    #[inline]
    fn range_medium_pft(b: &[u8], rt: &RangeTables<'_>) -> [u64; RANGE_LANES] {
        let n = b.len();
        let tri_rows = TRIS.0.as_chunks::<S3>().0;
        let tris: [&[u8; S3]; RANGE_LANES - 1] =
            core::array::from_fn(|k| &tri_rows[RANGE_IDX[k + 1]]);
        let at = |i: usize| b.get(i).copied().unwrap_or(255);
        // n <= 512 => at most 256 steps (512 pairs, 256 fours, 256 tris).
        let mut pairs = [0u16; 520];
        let mut fours = [0u16; 260];
        let mut tri_hits = [0u16; 260];
        let mut np = 0usize;
        let mut nf = 0usize;
        let mut nt = 0usize;
        let mut push = |x: u32| {
            pairs[np] = (x & 0xffff) as u16;
            pairs[np + 1] = ((x >> 8) & 0xffff) as u16;
            np += 2;
            let (s4, t4) = four_slot_tag(x);
            let hit4 = usize::from(FOUR_TAGS.0[s4] == t4);
            fours[nf] = s4 as u16;
            nf += hit4;
            let (s3, t3) = tri_slot_tag(x);
            let hit3 = usize::from(TRI_TAGS.0[s3] == t3);
            tri_hits[nt] = s3 as u16;
            nt += hit3;
        };
        push(u32::from_le_bytes([255, b[0], at(1), at(2)]));
        let mut steps = 1usize;
        let mut s = &b[1..];
        while s.len() >= 12 {
            let w0 = load_u64(s, 0);
            let w1 = load_u64(s, 4);
            push(w0 as u32);
            push((w0 >> 16) as u32);
            push(w1 as u32);
            push((w1 >> 16) as u32);
            steps += 4;
            s = &s[8..];
        }
        while let Some(w) = s.first_chunk::<4>() {
            push(u32::from_le_bytes(*w));
            steps += 1;
            s = &s[2..];
        }
        let mut i = steps * 2;
        while i < n {
            push(u32::from_le_bytes([b[i - 1], b[i], at(i + 1), at(i + 2)]));
            steps += 1;
            i += 2;
        }
        let p_slice = &pairs[..np];
        let f_slice = &fours[..nf];
        let t_slice = &tri_hits[..nt];
        let bias = 128 * (steps as i64);
        let (pc, pr) = p_slice.as_chunks::<4>();
        let (fc, fr) = f_slice.as_chunks::<4>();
        let (tc, tr) = t_slice.as_chunks::<4>();
        core::array::from_fn(|k| {
            let ptab = rt.pairs[k];
            let ftab = rt.fours[k];
            let mut a0 = -bias;
            let mut a1 = 0i64;
            let mut a2 = 0i64;
            let mut a3 = 0i64;
            for &[p0, p1, p2, p3] in pc {
                a0 += i64::from(ptab[p0 as usize]);
                a1 += i64::from(ptab[p1 as usize]);
                a2 += i64::from(ptab[p2 as usize]);
                a3 += i64::from(ptab[p3 as usize]);
            }
            for &p in pr {
                a0 += i64::from(ptab[p as usize]);
            }
            for &[f0, f1, f2, f3] in fc {
                a0 += i64::from(ftab[f0 as usize] as i8);
                a1 += i64::from(ftab[f1 as usize] as i8);
                a2 += i64::from(ftab[f2 as usize] as i8);
                a3 += i64::from(ftab[f3 as usize] as i8);
            }
            for &slot in fr {
                a0 += i64::from(ftab[slot as usize] as i8);
            }
            if k > 0 {
                let ttab = tris[k - 1];
                for &[t0, t1, t2, t3] in tc {
                    a0 += i64::from(ttab[t0 as usize] as i8);
                    a1 += i64::from(ttab[t1 as usize] as i8);
                    a2 += i64::from(ttab[t2 as usize] as i8);
                    a3 += i64::from(ttab[t3 as usize] as i8);
                }
                for &slot in tr {
                    a0 += i64::from(ttab[slot as usize] as i8);
                }
            }
            finish64(a0 + a1 + a2 + a3, n)
        })
    }

    #[inline]
    fn range_run_all(run: Run, n: usize) -> [u64; RANGE_LANES] {
        let b = match run {
            Run::Digit => b'0',
            Run::Byte(b) => b,
        };
        core::array::from_fn(|k| Run::for_rate(RangeTables::repeat_rate(k, b), n))
    }

    #[inline]
    fn range_unicode_run(text: &str, full_check: bool) -> Option<[u64; RANGE_LANES]> {
        let first = text.chars().next()?;
        let w = first.len_utf8();
        let b = text.as_bytes();
        let n = b.len();
        if n != w {
            let prefix = &b[..w];
            if b.get(w..2 * w) != Some(prefix) || !n.is_multiple_of(w) || &b[n - w..] != prefix {
                return None;
            }
            if full_check {
                if b[w..] != b[..n - w] {
                    return None;
                }
            } else {
                let probes = if n >= 4096 {
                    64
                } else if n >= 2048 {
                    32
                } else if n >= 1024 {
                    16
                } else if n >= 512 {
                    8
                } else {
                    1
                };
                let slack = n.saturating_sub(probes * 64) / 2;
                for i in 0..probes {
                    let at = 64 * i + (paired_offset(2 * slack, i, probes) & !1);
                    let start = if i == 0 { at } else { at - 2 };
                    if at + 64 <= n {
                        let chunk = &b[start..at + 64];
                        let pos = start % w;
                        if chunk[..w] != b[pos..pos + w] || chunk[w..] != chunk[..chunk.len() - w] {
                            return None;
                        }
                    }
                }
            }
        }
        let mut out = [0u64; RANGE_LANES];
        for (k, slot) in out.iter_mut().enumerate() {
            let rate = runs::scalar_rate(RANGE_IDX[k], first)?;
            *slot = runs::scale_rate(rate, n, w);
        }
        Some(out)
    }

    #[inline]
    fn range_full(text: &str, rt: &RangeTables<'_>) -> [u64; RANGE_LANES] {
        let b = text.as_bytes();
        let n = b.len();
        if !b[0].is_ascii()
            && let Some(v) = range_unicode_run(text, true)
        {
            return v;
        }
        if let Some(r) = Run::candidate(b).filter(|r| r.matches(b)) {
            return range_run_all(r, n);
        }
        if n < 8 {
            let at = |i: usize| b.get(i).copied().unwrap_or(255);
            let mut sums = [0i64; RANGE_LANES];
            let mut pairs = 0i64;
            let mut i = 0;
            while i < n {
                let left = if i == 0 { 255 } else { b[i - 1] };
                rt.add_pf_raw(
                    u32::from_le_bytes([left, b[i], at(i + 1), at(i + 2)]),
                    &mut sums,
                );
                pairs += 1;
                i += 2;
            }
            let bias = 128 * pairs;
            return core::array::from_fn(|k| finish64(sums[k] - bias, n));
        }
        let body = (n - 6) / 2;
        let ends = range_ends_pf(b, body, rt);
        let mut totals: [i128; RANGE_LANES] = core::array::from_fn(|k| i128::from(ends[k]));
        const CHUNK: usize = 1 << 24;
        let mut pos = 0;
        let end = 2 * body;
        while pos < end {
            let stop = (pos + CHUNK).min(end);
            let part = range_contiguous_pf(&b[pos + 1..stop + 3], rt);
            for k in 0..RANGE_LANES {
                totals[k] += i128::from(part[k]);
            }
            pos = stop;
        }
        core::array::from_fn(|k| finish64_wide(totals[k], n))
    }

    #[inline]
    fn range_fast(text: &str, rt: &RangeTables<'_>, cap: usize) -> [u64; RANGE_LANES] {
        let b = text.as_bytes();
        let n = b.len();
        let body = n.saturating_sub(3) / 2;
        let take = cap / 2;
        if body <= take {
            return range_full(text, rt);
        }
        if !b[0].is_ascii()
            && let Some(v) = range_unicode_run(text, false)
        {
            return v;
        }
        let count = cap / 32;
        let slack = body - take;
        if let Some(r) = Run::candidate(b).filter(|r| {
            r.matches(&b[..3])
                && r.matches(&b[n - 3..])
                && (0..count).all(|i| {
                    let start = 1 + 32 * i + (paired_offset(2 * slack, i, count) & !1);
                    r.matches(&b[start..start + 34])
                })
        }) {
            return range_run_all(r, n);
        }
        const MAX_ROWS: usize = 64;
        debug_assert!(count <= MAX_ROWS);
        let mut sum64 = [0i64; RANGE_LANES];
        let mut sum4096 = [0i64; RANGE_LANES];
        let mut rows = [[0u8; 36]; MAX_ROWS];
        let mut f_even = [0u16; MAX_ROWS * 8 + 1];
        let mut f_odd = [0u16; MAX_ROWS * 8 + 1];
        let at = |i: usize| b.get(i).copied().unwrap_or(255);
        let mut ends = [0i64; RANGE_LANES];
        rt.add_pf_raw(u32::from_le_bytes([255, b[0], at(1), at(2)]), &mut ends);
        let j = (n - 1) & !1;
        rt.add_pf_raw(
            u32::from_le_bytes([b[j - 1], b[j], at(j + 1), 255]),
            &mut ends,
        );
        for e in &mut ends {
            *e -= 256;
        }
        let mut nr = 0usize;
        let mut nfe = 0usize;
        let mut nfo = 0usize;
        for i in 0..count {
            let start = 1 + 32 * i + (paired_offset(2 * slack, i, count) & !1);
            let mut row = [0u8; 36];
            if start + 36 <= n {
                row = *b[start..].first_chunk().unwrap();
            } else {
                row[..34].copy_from_slice(&b[start..start + 34]);
                row[34] = 255;
                row[35] = 255;
            }
            let b0 = row[0];
            if b0 < 128 && row[16] == b0 && row[32] == b0 && row[..34].iter().all(|&c| c == b0) {
                for (k, s) in sum4096.iter_mut().enumerate() {
                    *s += 32 * i64::from(RangeTables::repeat_rate(k, b0));
                }
                continue;
            }
            rows[nr] = row;
            nr += 1;
            for off in [0usize, 4, 8, 12, 16, 20, 24, 28] {
                let w = load_u64(&row, off);
                let (s0, t0) = four_slot_tag(w as u32);
                let h0 = usize::from(FOUR_TAGS.0[s0] == t0);
                f_even[nfe] = s0 as u16;
                nfe += h0;
                let (s1, t1) = four_slot_tag((w >> 16) as u32);
                let h1 = usize::from(FOUR_TAGS.0[s1] == t1);
                f_odd[nfo] = s1 as u16;
                nfo += h1;
            }
        }
        let active_rows = &rows[..nr];
        let fe = &f_even[..nfe];
        let fo = &f_odd[..nfo];
        let bias = 128 * 16 * (nr as i64);
        for k in 0..RANGE_LANES {
            let ptab = rt.pairs[k];
            let mut p0 = 0u32;
            let mut p1 = 0u32;
            let mut p2 = 0u32;
            let mut p3 = 0u32;
            for row in active_rows {
                for half in [0usize, 16] {
                    let w0 = load_u64(row, half);
                    let w1 = load_u64(row, half + 4);
                    let w2 = load_u64(row, half + 8);
                    let w3 = load_u64(row, half + 12);
                    p0 += u32::from(ptab[(w0 & 0xffff) as usize])
                        + u32::from(ptab[(w1 & 0xffff) as usize])
                        + u32::from(ptab[(w2 & 0xffff) as usize])
                        + u32::from(ptab[(w3 & 0xffff) as usize]);
                    p1 += u32::from(ptab[((w0 >> 8) & 0xffff) as usize])
                        + u32::from(ptab[((w1 >> 8) & 0xffff) as usize])
                        + u32::from(ptab[((w2 >> 8) & 0xffff) as usize])
                        + u32::from(ptab[((w3 >> 8) & 0xffff) as usize]);
                    p2 += u32::from(ptab[((w0 >> 16) & 0xffff) as usize])
                        + u32::from(ptab[((w1 >> 16) & 0xffff) as usize])
                        + u32::from(ptab[((w2 >> 16) & 0xffff) as usize])
                        + u32::from(ptab[((w3 >> 16) & 0xffff) as usize]);
                    p3 += u32::from(ptab[((w0 >> 24) & 0xffff) as usize])
                        + u32::from(ptab[((w1 >> 24) & 0xffff) as usize])
                        + u32::from(ptab[((w2 >> 24) & 0xffff) as usize])
                        + u32::from(ptab[((w3 >> 24) & 0xffff) as usize]);
                }
            }
            sum64[k] = i64::from(p0 + p1 + p2 + p3) + sum_fours_8(rt.fours[k], fe, fo) - bias;
        }
        core::array::from_fn(|k| {
            let sample4096 = (sum64[k] << 6) + sum4096[k];
            let total =
                i128::from(ends[k]) * 64 + i128::from(sample4096) * body as i128 / take as i128;
            finish4096(total, n)
        })
    }

    #[inline(never)]
    fn range_sample_blocks32(
        b: &[u8],
        slack: usize,
        count: usize,
        rt: &RangeTables<'_>,
    ) -> [i64; RANGE_LANES] {
        const BLOCK: usize = 32;
        const CHUNK_WIN: usize = 128; // 4.5 KiB rows + ~4 KiB hit lists
        debug_assert!(BLOCK * count + 2 * slack + 6 <= b.len());
        let mut sum64 = [0i64; RANGE_LANES];
        let mut sum4096 = [0i64; RANGE_LANES];
        let mut rows = [[0u8; BLOCK + 4]; CHUNK_WIN];
        let mut f_even = [0u16; CHUNK_WIN * 8 + 1];
        let mut f_odd = [0u16; CHUNK_WIN * 8 + 1];
        for chunk_start in (0..count).step_by(CHUNK_WIN) {
            let chunk_len = (count - chunk_start).min(CHUNK_WIN);
            let mut nr = 0usize;
            let mut nfe = 0usize;
            let mut nfo = 0usize;
            for j in 0..chunk_len {
                let i = chunk_start + j;
                let at = BLOCK * i + (paired_offset(2 * slack, i, count) & !1) + 1;
                let row = *b[at..].first_chunk::<36>().unwrap();
                let w0 = load_u64(&row, 0);
                let w4 = load_u64(&row, 16);
                if w0 == w4 {
                    let b0 = w0 as u8;
                    let splat = u64::from(b0).wrapping_mul(0x0101_0101_0101_0101);
                    if b0 < 128
                        && w0 == splat
                        && load_u64(&row, 8) == splat
                        && load_u64(&row, 24) == splat
                        && u16::from_le_bytes([row[32], row[33]]) == splat as u16
                    {
                        for (k, s) in sum4096.iter_mut().enumerate() {
                            *s += (BLOCK as i64) * i64::from(RangeTables::repeat_rate(k, b0));
                        }
                        continue;
                    }
                }
                rows[nr] = row;
                nr += 1;
                for off in [0usize, 4, 8, 12, 16, 20, 24, 28] {
                    let w = load_u64(&row, off);
                    let (s0, t0) = four_slot_tag(w as u32);
                    let h0 = usize::from(FOUR_TAGS.0[s0] == t0);
                    f_even[nfe] = s0 as u16;
                    nfe += h0;
                    let (s1, t1) = four_slot_tag((w >> 16) as u32);
                    let h1 = usize::from(FOUR_TAGS.0[s1] == t1);
                    f_odd[nfo] = s1 as u16;
                    nfo += h1;
                }
            }
            let active_rows = &rows[..nr];
            let fe = &f_even[..nfe];
            let fo = &f_odd[..nfo];
            let bias = 128 * (BLOCK as i64 / 2) * (nr as i64);
            for k in 0..RANGE_LANES {
                let ptab = rt.pairs[k];
                let mut p0 = 0u32;
                let mut p1 = 0u32;
                let mut p2 = 0u32;
                let mut p3 = 0u32;
                for row in active_rows {
                    for half in [0usize, 16] {
                        let w0 = load_u64(row, half);
                        let w1 = load_u64(row, half + 4);
                        let w2 = load_u64(row, half + 8);
                        let w3 = load_u64(row, half + 12);
                        p0 += u32::from(ptab[(w0 & 0xffff) as usize])
                            + u32::from(ptab[(w1 & 0xffff) as usize])
                            + u32::from(ptab[(w2 & 0xffff) as usize])
                            + u32::from(ptab[(w3 & 0xffff) as usize]);
                        p1 += u32::from(ptab[((w0 >> 8) & 0xffff) as usize])
                            + u32::from(ptab[((w1 >> 8) & 0xffff) as usize])
                            + u32::from(ptab[((w2 >> 8) & 0xffff) as usize])
                            + u32::from(ptab[((w3 >> 8) & 0xffff) as usize]);
                        p2 += u32::from(ptab[((w0 >> 16) & 0xffff) as usize])
                            + u32::from(ptab[((w1 >> 16) & 0xffff) as usize])
                            + u32::from(ptab[((w2 >> 16) & 0xffff) as usize])
                            + u32::from(ptab[((w3 >> 16) & 0xffff) as usize]);
                        p3 += u32::from(ptab[((w0 >> 24) & 0xffff) as usize])
                            + u32::from(ptab[((w1 >> 24) & 0xffff) as usize])
                            + u32::from(ptab[((w2 >> 24) & 0xffff) as usize])
                            + u32::from(ptab[((w3 >> 24) & 0xffff) as usize]);
                    }
                }
                sum64[k] += i64::from(p0 + p1 + p2 + p3) + sum_fours_8(rt.fours[k], fe, fo) - bias;
            }
        }
        core::array::from_fn(|k| (sum64[k] << 6) + sum4096[k])
    }

    #[inline(never)]
    fn range_sample_blocks16<const WINDOWS: usize>(
        b: &[u8],
        slack: usize,
        fractions: &[u64; WINDOWS],
        rt: &RangeTables<'_>,
    ) -> [i64; RANGE_LANES] {
        const WIDTH: usize = 16;
        const CHUNK_WIN: usize = 256; // 5 KiB rows + ~4 KiB hit lists
        const {
            assert!(WINDOWS.is_multiple_of(CHUNK_WIN));
        }
        debug_assert!(WIDTH * WINDOWS + 2 * slack + 6 <= b.len());
        let mut sum64 = [0i64; RANGE_LANES];
        let mut sum4096 = [0i64; RANGE_LANES];
        let mut rows = [[0u8; WIDTH + 4]; CHUNK_WIN];
        let mut f_even = [0u16; CHUNK_WIN * 4 + 1];
        let mut f_odd = [0u16; CHUNK_WIN * 4 + 1];
        let (chunks, _) = fractions.as_chunks::<CHUNK_WIN>();
        for (chunk_idx, fracs) in chunks.iter().enumerate() {
            let base_off = 1 + chunk_idx * (CHUNK_WIN * WIDTH);
            let mut nr = 0usize;
            let mut nfe = 0usize;
            let mut nfo = 0usize;
            for (j, &frac) in fracs.iter().enumerate() {
                let at = base_off + WIDTH * j + frac_even_byte(frac, slack);
                let row = *b[at..].first_chunk::<20>().unwrap();
                let w0 = load_u64(&row, 0);
                let w2 = load_u64(&row, 8);
                let w3 = load_u64(&row, 12);
                if w0 == w2 {
                    let b0 = w0 as u8;
                    let splat = u64::from(b0).wrapping_mul(0x0101_0101_0101_0101);
                    if b0 < 128 && w0 == splat && ((w3 >> 32) as u16) == (splat as u16) {
                        for (k, s) in sum4096.iter_mut().enumerate() {
                            *s += (WIDTH as i64) * i64::from(RangeTables::repeat_rate(k, b0));
                        }
                        continue;
                    }
                }
                rows[nr] = row;
                nr += 1;
                let w1 = load_u64(&row, 4);
                for w in [w0, w1, w2, w3] {
                    let (s0, t0) = four_slot_tag(w as u32);
                    let h0 = usize::from(FOUR_TAGS.0[s0] == t0);
                    f_even[nfe] = s0 as u16;
                    nfe += h0;
                    let (s1, t1) = four_slot_tag((w >> 16) as u32);
                    let h1 = usize::from(FOUR_TAGS.0[s1] == t1);
                    f_odd[nfo] = s1 as u16;
                    nfo += h1;
                }
            }
            let active_rows = &rows[..nr];
            let fe = &f_even[..nfe];
            let fo = &f_odd[..nfo];
            let bias = 128 * (WIDTH as i64 / 2) * (nr as i64);
            for k in 0..RANGE_LANES {
                let ptab = rt.pairs[k];
                let mut p0 = 0u32;
                let mut p1 = 0u32;
                let mut p2 = 0u32;
                let mut p3 = 0u32;
                for row in active_rows {
                    let w0 = load_u64(row, 0);
                    let w1 = load_u64(row, 4);
                    let w2 = load_u64(row, 8);
                    let w3 = load_u64(row, 12);
                    p0 += u32::from(ptab[(w0 & 0xffff) as usize])
                        + u32::from(ptab[(w1 & 0xffff) as usize])
                        + u32::from(ptab[(w2 & 0xffff) as usize])
                        + u32::from(ptab[(w3 & 0xffff) as usize]);
                    p1 += u32::from(ptab[((w0 >> 8) & 0xffff) as usize])
                        + u32::from(ptab[((w1 >> 8) & 0xffff) as usize])
                        + u32::from(ptab[((w2 >> 8) & 0xffff) as usize])
                        + u32::from(ptab[((w3 >> 8) & 0xffff) as usize]);
                    p2 += u32::from(ptab[((w0 >> 16) & 0xffff) as usize])
                        + u32::from(ptab[((w1 >> 16) & 0xffff) as usize])
                        + u32::from(ptab[((w2 >> 16) & 0xffff) as usize])
                        + u32::from(ptab[((w3 >> 16) & 0xffff) as usize]);
                    p3 += u32::from(ptab[((w0 >> 24) & 0xffff) as usize])
                        + u32::from(ptab[((w1 >> 24) & 0xffff) as usize])
                        + u32::from(ptab[((w2 >> 24) & 0xffff) as usize])
                        + u32::from(ptab[((w3 >> 24) & 0xffff) as usize]);
                }
                sum64[k] += i64::from(p0 + p1 + p2 + p3) + sum_fours_8(rt.fours[k], fe, fo) - bias;
            }
        }
        core::array::from_fn(|k| (sum64[k] << 6) + sum4096[k])
    }

    #[inline(always)]
    fn fold_range(counts: [u64; RANGE_LANES]) -> TokenRange {
        let median = counts[0];
        let mut low = median;
        let mut high = median;
        for &c in &counts[1..] {
            if c < low {
                low = c;
            }
            if c > high {
                high = c;
            }
        }
        TokenRange { low, median, high }
    }

    #[inline]
    fn score_range_with_tables(text: &str, mode: Mode, rt: &RangeTables<'_>) -> [u64; RANGE_LANES] {
        match mode {
            Mode::Full => return range_full(text, rt),
            Mode::Tiny => return range_fast(text, rt, 512),
            Mode::Fast => return range_fast(text, rt, 2048),
            Mode::Selective | Mode::Balanced => {}
        }
        let balanced = mode == Mode::Balanced;
        let b = text.as_bytes();
        let n = b.len();
        let body = n.saturating_sub(6) / 2;
        if n >= 131_072 || (balanced && n >= 32_768) {
            if !b[0].is_ascii()
                && let Some(v) = range_unicode_run(text, false)
            {
                return v;
            }
            let use_bal32 = balanced && n >= 131_072;
            let pairs = if use_bal32 {
                BAL32_BYTES / 2
            } else {
                MIX24_BYTES / 2
            };
            let slack = body - pairs;
            if let Some(r) = Run::candidate(b).filter(|r| {
                r.matches(&b[..6])
                    && r.matches(&b[n - 7..])
                    && (0..64).all(|k| {
                        let at = if use_bal32 {
                            let idx = k * 32;
                            1 + 16 * idx + frac_even_byte(BAL32_FRACTIONS[idx], slack)
                        } else {
                            let idx = k * 24;
                            1 + 16 * idx + frac_even_byte(MIX24_FRACTIONS[idx], slack)
                        };
                        r.matches(&b[at..at + 18])
                    })
            }) {
                return range_run_all(r, n);
            }
            let sample4096 = if use_bal32 {
                range_sample_blocks16::<BAL32_WINDOWS>(b, slack, &BAL32_FRACTIONS, rt)
            } else {
                range_sample_blocks16::<MIX24_WINDOWS>(b, slack, &MIX24_FRACTIONS, rt)
            };
            let ends = range_ends_pf(b, body, rt);
            return core::array::from_fn(|k| {
                let total = i128::from(ends[k]) * 64
                    + i128::from(sample4096[k]) * body as i128 / pairs as i128;
                finish4096(total, n)
            });
        }
        let cap = if balanced {
            8192
        } else if n < 32_768 {
            4096
        } else {
            16_384
        };
        let take = cap / 2;
        if body <= take {
            if !b[0].is_ascii()
                && let Some(v) = range_unicode_run(text, true)
            {
                return v;
            }
            if let Some(r) = Run::candidate(b).filter(|r| r.matches(b)) {
                return range_run_all(r, n);
            }
            let short_cap = if balanced {
                SHORT_BALANCED
            } else {
                SHORT_SELECTIVE
            };
            if n <= short_cap {
                return range_short_words(b, rt);
            }
            if n <= MEDIUM_TRI {
                return range_medium_pft(b, rt);
            }
            let ends = range_ends_pf(b, body, rt);
            let cont = range_contiguous_pf(&b[1..2 * body + 3], rt);
            return core::array::from_fn(|k| {
                finish64_wide(i128::from(ends[k]) + i128::from(cont[k]), n)
            });
        }
        if !b[0].is_ascii()
            && let Some(v) = range_unicode_run(text, false)
        {
            return v;
        }
        let count = cap / 32;
        let slack = body - take;
        if let Some(r) = Run::candidate(b).filter(|r| {
            r.matches(&b[..6])
                && r.matches(&b[n - 7..])
                && (0..count).all(|i| {
                    let at = 32 * i + (paired_offset(2 * slack, i, count) & !1);
                    r.matches(&b[at..at + 38])
                })
        }) {
            return range_run_all(r, n);
        }
        let sample4096 = range_sample_blocks32(b, slack, count, rt);
        let ends = range_ends_pf(b, body, rt);
        core::array::from_fn(|k| {
            let total =
                i128::from(ends[k]) * 64 + i128::from(sample4096[k]) * body as i128 / take as i128;
            finish4096(total, n)
        })
    }

    #[inline]
    pub(super) fn score_range_all11(text: &str, mode: Mode) -> [u64; RANGE_LANES] {
        let rt = RangeTables::load();
        score_range_with_tables(text, mode, &rt)
    }

    // Micro-batched profile-major stack buffers for `tokens_range_batch_into`:
    // hash shared tags once across up to 32 short / 16 medium prompts, then sweep
    // each of the 11 profiles linearly so one profile stays hot in L1D/L2.
    const SB_MAX_ITEMS: usize = 32;
    const SB_MAX_HITS: usize = 512;
    const SB_MAX_EDGE: usize = 1024;
    const SB_MAX_INT: usize = 1024;
    const SB_MAX_FOUR: usize = 1032;
    const SB_MAX_TRI: usize = 1032;

    // A flush must leave room for the largest allowed single item, even
    // with a segment at every byte. Keep these in sync with needs_flush.
    const _: () = {
        assert!(SHORT_SELECTIVE <= SHORT_BALANCED);
        assert!(SB_MAX_HITS >= SHORT_BALANCED);
        assert!(SB_MAX_EDGE >= 2 * SHORT_BALANCED);
        assert!(SB_MAX_INT >= SHORT_BALANCED);
        assert!(SB_MAX_FOUR > SHORT_BALANCED && SB_MAX_TRI > SHORT_BALANCED);
    };

    struct ShortRangeBatch<'a> {
        items: [&'a [u8]; SB_MAX_ITEMS],
        out_idx: [u16; SB_MAX_ITEMS],
        hit_end: [u16; SB_MAX_ITEMS],
        edge_end: [u16; SB_MAX_ITEMS],
        int_end: [u16; SB_MAX_ITEMS],
        four_end: [u16; SB_MAX_ITEMS],
        tri_end: [u16; SB_MAX_ITEMS],
        fb_bias: [i64; SB_MAX_ITEMS],
        hits: [u32; SB_MAX_HITS],
        edge_pairs: [u16; SB_MAX_EDGE],
        int_pairs: [u16; SB_MAX_INT],
        fb_fours: [u16; SB_MAX_FOUR],
        fb_tris: [u16; SB_MAX_TRI],
        n_items: usize,
        nh: usize,
        ne: usize,
        ni: usize,
        nf: usize,
        nt: usize,
    }

    impl<'a> ShortRangeBatch<'a> {
        #[inline]
        fn new() -> Self {
            Self {
                items: [&[]; SB_MAX_ITEMS],
                out_idx: [0; SB_MAX_ITEMS],
                hit_end: [0; SB_MAX_ITEMS],
                edge_end: [0; SB_MAX_ITEMS],
                int_end: [0; SB_MAX_ITEMS],
                four_end: [0; SB_MAX_ITEMS],
                tri_end: [0; SB_MAX_ITEMS],
                fb_bias: [0; SB_MAX_ITEMS],
                hits: [0; SB_MAX_HITS],
                edge_pairs: [0; SB_MAX_EDGE],
                int_pairs: [0; SB_MAX_INT],
                fb_fours: [0; SB_MAX_FOUR],
                fb_tris: [0; SB_MAX_TRI],
                n_items: 0,
                nh: 0,
                ne: 0,
                ni: 0,
                nf: 0,
                nt: 0,
            }
        }

        #[inline(always)]
        fn needs_flush(&self, n: usize) -> bool {
            self.n_items >= SB_MAX_ITEMS
                || self.nh + n > SB_MAX_HITS
                || self.ne + (n << 1) > SB_MAX_EDGE
                || self.ni + n > SB_MAX_INT
                || self.nf + n + 1 > SB_MAX_FOUR
                || self.nt + n + 1 > SB_MAX_TRI
        }

        #[inline]
        fn push_short(&mut self, b: &'a [u8], out_slot: usize) {
            let n = b.len();
            let mut pad = [255u8; SHORT_BALANCED + 16];
            pad[8..8 + n].copy_from_slice(b);
            let mut fb_bias = 0i64;

            let mut seg = |s: usize, e: usize| {
                let len = e - s;
                if len <= 16
                    && let Some((bucket, lane)) =
                        FamTables::probe_word_quad(FamTables::word_hash(&pad, s, e))
                {
                    self.hits[self.nh] = (bucket as u32)
                        | ((lane as u32) << 15)
                        | ((s as u32) << 17)
                        | ((len as u32) << 25);
                    self.nh += 1;
                    return;
                }
                if (2..=17).contains(&len)
                    && is_trail_punct(pad[8 + e - 1])
                    && is_peel_prev(pad[8 + e - 2])
                    && let Some((bucket, lane)) =
                        FamTables::probe_word_quad(FamTables::word_hash(&pad, s, e - 1))
                {
                    self.hits[self.nh] = (bucket as u32)
                        | ((lane as u32) << 15)
                        | ((s as u32) << 17)
                        | ((len as u32) << 25)
                        | (1u32 << 30);
                    self.nh += 1;
                    return;
                }
                let win = &pad[s + 7..e + 10];
                self.edge_pairs[self.ne] = u16::from_le_bytes([win[0], win[1]]);
                self.edge_pairs[self.ne + 1] = u16::from_le_bytes([win[len], win[len + 1]]);
                self.ne += 2;
                fb_bias += -128 * (len as i64) + 64 * i64::from(e == n);
                for w in win[..len + 2].windows(4) {
                    let x = u32::from_le_bytes([w[0], w[1], w[2], w[3]]);
                    self.int_pairs[self.ni] = ((x >> 8) & 0xffff) as u16;
                    self.ni += 1;
                    let (s4, t4) = four_slot_tag(x);
                    let hit4 = usize::from(FOUR_TAGS.0[s4] == t4);
                    self.fb_fours[self.nf] = s4 as u16;
                    self.nf += hit4;
                    let (s3, t3) = tri_slot_tag(x);
                    let hit3 = usize::from(TRI_TAGS.0[s3] == t3);
                    self.fb_tris[self.nt] = s3 as u16;
                    self.nt += hit3;
                }
                let last = &win[len - 1..len + 3];
                let x_last = u32::from_le_bytes([last[0], last[1], last[2], last[3]]);
                let (s4, t4) = four_slot_tag(x_last);
                let hit4 = usize::from(FOUR_TAGS.0[s4] == t4);
                self.fb_fours[self.nf] = s4 as u16;
                self.nf += hit4;
                let (s3, t3) = tri_slot_tag(x_last);
                let hit3 = usize::from(TRI_TAGS.0[s3] == t3);
                self.fb_tris[self.nt] = s3 as u16;
                self.nt += hit3;
            };

            let mut start = 0usize;
            let mut off = 0usize;
            while off < n {
                let mut mask = spaces(load_u64(&pad, 8 + off))
                    | (spaces(load_u64(&pad, 16 + off)) << 8)
                    | (spaces(load_u64(&pad, 24 + off)) << 16)
                    | (spaces(load_u64(&pad, 32 + off)) << 24);
                if n > off + 32 {
                    mask |= (spaces(load_u64(&pad, 40 + off)) << 32)
                        | (spaces(load_u64(&pad, 48 + off)) << 40)
                        | (spaces(load_u64(&pad, 56 + off)) << 48)
                        | (spaces(load_u64(&pad, 64 + off)) << 56);
                }
                if off == 0 {
                    mask &= !1;
                }
                while mask != 0 {
                    let end = off + mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    seg(start, end);
                    start = end;
                }
                off += 64;
            }
            seg(start, n);

            let m = self.n_items;
            self.items[m] = b;
            self.out_idx[m] = out_slot as u16;
            self.hit_end[m] = self.nh as u16;
            self.edge_end[m] = self.ne as u16;
            self.int_end[m] = self.ni as u16;
            self.four_end[m] = self.nf as u16;
            self.tri_end[m] = self.nt as u16;
            self.fb_bias[m] = fb_bias;
            self.n_items = m + 1;
        }

        #[inline(never)]
        fn flush(
            &mut self,
            rt: &RangeTables<'_>,
            tris: &[&[u8; S3]; RANGE_LANES - 1],
            words: &[&[u8; WORD_STRIDE]; RANGE_LANES - 1],
            out: &mut [TokenRange],
        ) {
            let count = self.n_items;
            if count == 0 {
                return;
            }
            let mut lows = [0u64; SB_MAX_ITEMS];
            let mut meds = [0u64; SB_MAX_ITEMS];
            let mut highs = [0u64; SB_MAX_ITEMS];

            // Lane 0 (Universal): `192 KiB` Core-64K (`Pair2 + Four64`).
            let u_fam = FamTables::for_profile(Profile::Universal);
            for m in 0..count {
                let v = score_full_core(self.items[m], &u_fam);
                lows[m] = v;
                meds[m] = v;
                highs[m] = v;
            }

            // Lanes 1..11: sweep one profile at a time across all items in the micro-batch.
            for k in 1..RANGE_LANES {
                let wchunks = words[k - 1].as_chunks::<2>().0;
                let ptab = rt.pairs[k];
                let ftab = rt.fours[k];
                let ttab = tris[k - 1];
                let (mut h0, mut e0, mut i0, mut f0, mut t0) = (0, 0, 0, 0, 0);
                for m in 0..count {
                    let h1 = self.hit_end[m] as usize;
                    let e1 = self.edge_end[m] as usize;
                    let i1 = self.int_end[m] as usize;
                    let f1 = self.four_end[m] as usize;
                    let t1 = self.tri_end[m] as usize;
                    let b = self.items[m];
                    let mut sum = 0i64;
                    for &h in &self.hits[h0..h1] {
                        let bucket = (h & 0x7fff) as usize;
                        let nib_shift = ((h >> 15) & 3) * 4;
                        let nib = (u16::from_le_bytes(wchunks[bucket]) >> nib_shift) & 0xf;
                        if nib != 0 {
                            let peel = ((h >> 30) & 1) as u16;
                            sum += i64::from(nib + peel) * 128;
                        } else {
                            let s = ((h >> 17) & 0xff) as usize;
                            let len = ((h >> 25) & 0x1f) as usize;
                            sum += score_hit_miss_lane(b, s, len, ptab, ftab, ttab);
                        }
                    }
                    if e1 != e0 {
                        sum += self.fb_bias[m]
                            + sum_fb_hits(
                                &self.edge_pairs[e0..e1],
                                &self.int_pairs[i0..i1],
                                &self.fb_fours[f0..f1],
                                &self.fb_tris[t0..t1],
                                ptab,
                                ftab,
                                ttab,
                            );
                    }
                    let v = ((sum + 64) >> 7).clamp(1, b.len() as i64) as u64;
                    if v < lows[m] {
                        lows[m] = v;
                    }
                    if v > highs[m] {
                        highs[m] = v;
                    }
                    h0 = h1;
                    e0 = e1;
                    i0 = i1;
                    f0 = f1;
                    t0 = t1;
                }
            }

            for m in 0..count {
                out[self.out_idx[m] as usize] = TokenRange {
                    low: lows[m],
                    median: meds[m],
                    high: highs[m],
                };
            }
            self.n_items = 0;
            self.nh = 0;
            self.ne = 0;
            self.ni = 0;
            self.nf = 0;
            self.nt = 0;
        }
    }

    const MB_MAX_ITEMS: usize = 16;
    const MB_MAX_PAIRS: usize = 2048;
    const MB_MAX_HITS: usize = 1032;
    const _: () = {
        let steps = (MEDIUM_TRI >> 1) + 2;
        assert!(MB_MAX_PAIRS >= 2 * steps && MB_MAX_HITS > steps);
    };

    struct MedRangeBatch {
        out_idx: [u16; MB_MAX_ITEMS],
        lens: [u16; MB_MAX_ITEMS],
        steps: [u16; MB_MAX_ITEMS],
        p_end: [u16; MB_MAX_ITEMS],
        f_end: [u16; MB_MAX_ITEMS],
        t_end: [u16; MB_MAX_ITEMS],
        pairs: [u16; MB_MAX_PAIRS],
        fours: [u16; MB_MAX_HITS],
        tris: [u16; MB_MAX_HITS],
        n_items: usize,
        np: usize,
        nf: usize,
        nt: usize,
    }

    impl MedRangeBatch {
        #[inline]
        fn new() -> Self {
            Self {
                out_idx: [0; MB_MAX_ITEMS],
                lens: [0; MB_MAX_ITEMS],
                steps: [0; MB_MAX_ITEMS],
                p_end: [0; MB_MAX_ITEMS],
                f_end: [0; MB_MAX_ITEMS],
                t_end: [0; MB_MAX_ITEMS],
                pairs: [0; MB_MAX_PAIRS],
                fours: [0; MB_MAX_HITS],
                tris: [0; MB_MAX_HITS],
                n_items: 0,
                np: 0,
                nf: 0,
                nt: 0,
            }
        }

        #[inline(always)]
        fn needs_flush(&self, n: usize) -> bool {
            let max_steps = (n >> 1) + 2;
            self.n_items >= MB_MAX_ITEMS
                || self.np + (max_steps << 1) > MB_MAX_PAIRS
                || self.nf + max_steps + 1 > MB_MAX_HITS
                || self.nt + max_steps + 1 > MB_MAX_HITS
        }

        #[inline]
        fn push_med(&mut self, b: &[u8], out_slot: usize) {
            let n = b.len();
            let at = |i: usize| b.get(i).copied().unwrap_or(255);
            let mut push = |x: u32| {
                self.pairs[self.np] = (x & 0xffff) as u16;
                self.pairs[self.np + 1] = ((x >> 8) & 0xffff) as u16;
                self.np += 2;
                let (s4, t4) = four_slot_tag(x);
                let hit4 = usize::from(FOUR_TAGS.0[s4] == t4);
                self.fours[self.nf] = s4 as u16;
                self.nf += hit4;
                let (s3, t3) = tri_slot_tag(x);
                let hit3 = usize::from(TRI_TAGS.0[s3] == t3);
                self.tris[self.nt] = s3 as u16;
                self.nt += hit3;
            };
            push(u32::from_le_bytes([255, b[0], at(1), at(2)]));
            let mut steps = 1usize;
            let mut s = &b[1..];
            while s.len() >= 12 {
                let w0 = load_u64(s, 0);
                let w1 = load_u64(s, 4);
                push(w0 as u32);
                push((w0 >> 16) as u32);
                push(w1 as u32);
                push((w1 >> 16) as u32);
                steps += 4;
                s = &s[8..];
            }
            while let Some(w) = s.first_chunk::<4>() {
                push(u32::from_le_bytes(*w));
                steps += 1;
                s = &s[2..];
            }
            let mut i = steps * 2;
            while i < n {
                push(u32::from_le_bytes([b[i - 1], b[i], at(i + 1), at(i + 2)]));
                steps += 1;
                i += 2;
            }
            let m = self.n_items;
            self.out_idx[m] = out_slot as u16;
            self.lens[m] = n as u16;
            self.steps[m] = steps as u16;
            self.p_end[m] = self.np as u16;
            self.f_end[m] = self.nf as u16;
            self.t_end[m] = self.nt as u16;
            self.n_items = m + 1;
        }

        #[inline(never)]
        fn flush(
            &mut self,
            rt: &RangeTables<'_>,
            tris: &[&[u8; S3]; RANGE_LANES - 1],
            out: &mut [TokenRange],
        ) {
            let count = self.n_items;
            if count == 0 {
                return;
            }
            let mut lows = [0u64; MB_MAX_ITEMS];
            let mut meds = [0u64; MB_MAX_ITEMS];
            let mut highs = [0u64; MB_MAX_ITEMS];

            for k in 0..RANGE_LANES {
                let ptab = rt.pairs[k];
                let ftab = rt.fours[k];
                let (mut p0, mut f0, mut t0) = (0usize, 0usize, 0usize);
                for m in 0..count {
                    let p1 = self.p_end[m] as usize;
                    let f1 = self.f_end[m] as usize;
                    let t1 = self.t_end[m] as usize;
                    let mut a0 = -128 * i64::from(self.steps[m]);
                    let mut a1 = 0i64;
                    let mut a2 = 0i64;
                    let mut a3 = 0i64;
                    let (pc, pr) = self.pairs[p0..p1].as_chunks::<4>();
                    for &[x0, x1, x2, x3] in pc {
                        a0 += i64::from(ptab[x0 as usize]);
                        a1 += i64::from(ptab[x1 as usize]);
                        a2 += i64::from(ptab[x2 as usize]);
                        a3 += i64::from(ptab[x3 as usize]);
                    }
                    for &x in pr {
                        a0 += i64::from(ptab[x as usize]);
                    }
                    let (fc, fr) = self.fours[f0..f1].as_chunks::<4>();
                    for &[x0, x1, x2, x3] in fc {
                        a0 += i64::from(ftab[x0 as usize] as i8);
                        a1 += i64::from(ftab[x1 as usize] as i8);
                        a2 += i64::from(ftab[x2 as usize] as i8);
                        a3 += i64::from(ftab[x3 as usize] as i8);
                    }
                    for &slot in fr {
                        a0 += i64::from(ftab[slot as usize] as i8);
                    }
                    if k > 0 {
                        let ttab = tris[k - 1];
                        let (tc, tr) = self.tris[t0..t1].as_chunks::<4>();
                        for &[x0, x1, x2, x3] in tc {
                            a0 += i64::from(ttab[x0 as usize] as i8);
                            a1 += i64::from(ttab[x1 as usize] as i8);
                            a2 += i64::from(ttab[x2 as usize] as i8);
                            a3 += i64::from(ttab[x3 as usize] as i8);
                        }
                        for &slot in tr {
                            a0 += i64::from(ttab[slot as usize] as i8);
                        }
                    }
                    let v = finish64(a0 + a1 + a2 + a3, self.lens[m] as usize);
                    if k == 0 {
                        lows[m] = v;
                        meds[m] = v;
                        highs[m] = v;
                    } else {
                        if v < lows[m] {
                            lows[m] = v;
                        }
                        if v > highs[m] {
                            highs[m] = v;
                        }
                    }
                    p0 = p1;
                    f0 = f1;
                    t0 = t1;
                }
            }

            for m in 0..count {
                out[self.out_idx[m] as usize] = TokenRange {
                    low: lows[m],
                    median: meds[m],
                    high: highs[m],
                };
            }
            self.n_items = 0;
            self.np = 0;
            self.nf = 0;
            self.nt = 0;
        }
    }

    #[inline(never)]
    fn range_batch_short_pass(
        t_tile: &[&str],
        o_tile: &mut [TokenRange],
        short_cap: usize,
        rt: &RangeTables<'_>,
        tris: &[&[u8; S3]; RANGE_LANES - 1],
        words: &[&[u8; WORD_STRIDE]; RANGE_LANES - 1],
    ) {
        let mut sb = ShortRangeBatch::new();
        for (j, &s) in t_tile.iter().enumerate() {
            let b = s.as_bytes();
            let n = b.len();
            if n > 0 && n <= short_cap {
                if !b[0].is_ascii()
                    && let Some(v) = range_unicode_run(s, true)
                {
                    o_tile[j] = fold_range(v);
                } else if let Some(r) = Run::candidate(b).filter(|r| r.matches(b)) {
                    o_tile[j] = fold_range(range_run_all(r, n));
                } else {
                    if sb.needs_flush(n) {
                        sb.flush(rt, tris, words, o_tile);
                    }
                    sb.push_short(b, j);
                }
            }
        }
        sb.flush(rt, tris, words, o_tile);
    }

    #[inline(never)]
    fn range_batch_med_pass(
        t_tile: &[&str],
        o_tile: &mut [TokenRange],
        short_cap: usize,
        rt: &RangeTables<'_>,
        tris: &[&[u8; S3]; RANGE_LANES - 1],
    ) {
        let mut mb = MedRangeBatch::new();
        for (j, &s) in t_tile.iter().enumerate() {
            let b = s.as_bytes();
            let n = b.len();
            if n > short_cap && n <= MEDIUM_TRI {
                if !b[0].is_ascii()
                    && let Some(v) = range_unicode_run(s, true)
                {
                    o_tile[j] = fold_range(v);
                } else if let Some(r) = Run::candidate(b).filter(|r| r.matches(b)) {
                    o_tile[j] = fold_range(range_run_all(r, n));
                } else {
                    if mb.needs_flush(n) {
                        mb.flush(rt, tris, o_tile);
                    }
                    mb.push_med(b, j);
                }
            }
        }
        mb.flush(rt, tris, o_tile);
    }

    #[cfg(target_arch = "wasm32")]
    const CB_MAX_ITEMS: usize = 16;
    #[cfg(target_arch = "wasm32")]
    const CB_MAX_PAIRS: usize = 4128;
    #[cfg(target_arch = "wasm32")]
    const CB_MAX_HITS: usize = 2064;

    #[cfg(target_arch = "wasm32")]
    struct ContRangeBatch {
        out_idx: [u16; CB_MAX_ITEMS],
        lens: [u16; CB_MAX_ITEMS],
        steps: [u16; CB_MAX_ITEMS],
        p_end: [u16; CB_MAX_ITEMS],
        f_end: [u16; CB_MAX_ITEMS],
        pairs: [u16; CB_MAX_PAIRS],
        fours: [u16; CB_MAX_HITS],
        n_items: usize,
        np: usize,
        nf: usize,
    }

    #[cfg(target_arch = "wasm32")]
    impl ContRangeBatch {
        #[inline]
        fn new() -> Self {
            Self {
                out_idx: [0; CB_MAX_ITEMS],
                lens: [0; CB_MAX_ITEMS],
                steps: [0; CB_MAX_ITEMS],
                p_end: [0; CB_MAX_ITEMS],
                f_end: [0; CB_MAX_ITEMS],
                pairs: [0; CB_MAX_PAIRS],
                fours: [0; CB_MAX_HITS],
                n_items: 0,
                np: 0,
                nf: 0,
            }
        }

        #[inline(always)]
        fn needs_flush(&self, n: usize) -> bool {
            let max_steps = (n >> 1) + 2;
            self.n_items >= CB_MAX_ITEMS
                || self.np + (max_steps << 1) > CB_MAX_PAIRS
                || self.nf + max_steps + 1 > CB_MAX_HITS
        }

        #[inline]
        fn push_cont(&mut self, b: &[u8], out_slot: usize) {
            let n = b.len();
            let at = |i: usize| b.get(i).copied().unwrap_or(255);
            let mut push = |x: u32| {
                self.pairs[self.np] = (x & 0xffff) as u16;
                self.pairs[self.np + 1] = ((x >> 8) & 0xffff) as u16;
                self.np += 2;
                let (s4, t4) = four_slot_tag(x);
                let hit4 = usize::from(FOUR_TAGS.0[s4] == t4);
                self.fours[self.nf] = s4 as u16;
                self.nf += hit4;
            };
            push(u32::from_le_bytes([255, b[0], at(1), at(2)]));
            let mut steps = 1usize;
            let mut s = &b[1..];
            while s.len() >= 12 {
                let w0 = load_u64(s, 0);
                let w1 = load_u64(s, 4);
                push(w0 as u32);
                push((w0 >> 16) as u32);
                push(w1 as u32);
                push((w1 >> 16) as u32);
                steps += 4;
                s = &s[8..];
            }
            while let Some(w) = s.first_chunk::<4>() {
                push(u32::from_le_bytes(*w));
                steps += 1;
                s = &s[2..];
            }
            let mut i = steps * 2;
            while i < n {
                push(u32::from_le_bytes([b[i - 1], b[i], at(i + 1), at(i + 2)]));
                steps += 1;
                i += 2;
            }
            let m = self.n_items;
            self.out_idx[m] = out_slot as u16;
            self.lens[m] = n as u16;
            self.steps[m] = steps as u16;
            self.p_end[m] = self.np as u16;
            self.f_end[m] = self.nf as u16;
            self.n_items = m + 1;
        }

        #[inline(never)]
        fn flush(&mut self, rt: &RangeTables<'_>, out: &mut [TokenRange]) {
            let count = self.n_items;
            if count == 0 {
                return;
            }
            let mut lows = [0u64; CB_MAX_ITEMS];
            let mut meds = [0u64; CB_MAX_ITEMS];
            let mut highs = [0u64; CB_MAX_ITEMS];

            for k in 0..RANGE_LANES {
                let ptab = rt.pairs[k];
                let ftab = rt.fours[k];
                let (mut p0, mut f0) = (0usize, 0usize);
                for m in 0..count {
                    let p1 = self.p_end[m] as usize;
                    let f1 = self.f_end[m] as usize;
                    let mut a0 = -128 * i64::from(self.steps[m]);
                    let mut a1 = 0i64;
                    let mut a2 = 0i64;
                    let mut a3 = 0i64;
                    let (pc, pr) = self.pairs[p0..p1].as_chunks::<4>();
                    for &[x0, x1, x2, x3] in pc {
                        a0 += i64::from(ptab[x0 as usize]);
                        a1 += i64::from(ptab[x1 as usize]);
                        a2 += i64::from(ptab[x2 as usize]);
                        a3 += i64::from(ptab[x3 as usize]);
                    }
                    for &x in pr {
                        a0 += i64::from(ptab[x as usize]);
                    }
                    let (fc, fr) = self.fours[f0..f1].as_chunks::<4>();
                    for &[x0, x1, x2, x3] in fc {
                        a0 += i64::from(ftab[x0 as usize] as i8);
                        a1 += i64::from(ftab[x1 as usize] as i8);
                        a2 += i64::from(ftab[x2 as usize] as i8);
                        a3 += i64::from(ftab[x3 as usize] as i8);
                    }
                    for &slot in fr {
                        a0 += i64::from(ftab[slot as usize] as i8);
                    }
                    let v = finish64(a0 + a1 + a2 + a3, self.lens[m] as usize);
                    if k == 0 {
                        lows[m] = v;
                        meds[m] = v;
                        highs[m] = v;
                    } else {
                        if v < lows[m] {
                            lows[m] = v;
                        }
                        if v > highs[m] {
                            highs[m] = v;
                        }
                    }
                    p0 = p1;
                    f0 = f1;
                }
            }

            for m in 0..count {
                out[self.out_idx[m] as usize] = TokenRange {
                    low: lows[m],
                    median: meds[m],
                    high: highs[m],
                };
            }
            self.n_items = 0;
            self.np = 0;
            self.nf = 0;
        }
    }

    #[cfg(target_arch = "wasm32")]
    #[inline(never)]
    fn range_batch_cont_pass(
        t_tile: &[&str],
        o_tile: &mut [TokenRange],
        long_idx: &[u16],
        mode: Mode,
        rt: &RangeTables<'_>,
    ) {
        let mut cb = ContRangeBatch::new();
        for &idx in long_idx {
            let j = idx as usize;
            let s = t_tile[j];
            let b = s.as_bytes();
            let n = b.len();
            if n <= 4096 {
                if !b[0].is_ascii()
                    && let Some(v) = range_unicode_run(s, true)
                {
                    o_tile[j] = fold_range(v);
                } else if let Some(r) = Run::candidate(b).filter(|r| r.matches(b)) {
                    o_tile[j] = fold_range(range_run_all(r, n));
                } else {
                    if cb.needs_flush(n) {
                        cb.flush(rt, o_tile);
                    }
                    cb.push_cont(b, j);
                }
            } else {
                // Sampled / >=4 KiB items already fill >=1 full PfBatch flush with 1x tag hashing.
                o_tile[j] = fold_range(score_range_with_tables(s, mode, rt));
            }
        }
        cb.flush(rt, o_tile);
    }

    pub(super) fn score_range_batch_into<S: AsRef<str>>(
        texts: &[S],
        mode: Mode,
        out: &mut [TokenRange],
    ) {
        // This tile is live alongside the scoring scratch space and, for C
        // callers, buffers for validating and writing unaligned results.
        const TILE: usize = 64;
        let rt = RangeTables::load();
        let count = texts.len();
        let zero = TokenRange {
            low: 0,
            median: 0,
            high: 0,
        };
        if matches!(mode, Mode::Selective | Mode::Balanced) && count >= 4 {
            let balanced = mode == Mode::Balanced;
            let short_cap = if balanced {
                SHORT_BALANCED
            } else {
                SHORT_SELECTIVE
            };
            let tri_rows = TRIS.0.as_chunks::<S3>().0;
            let tris: [&[u8; S3]; RANGE_LANES - 1] =
                core::array::from_fn(|k| &tri_rows[RANGE_IDX[k + 1]]);
            let word_rows = WORDS.0.as_chunks::<WORD_STRIDE>().0;
            let words: [&[u8; WORD_STRIDE]; RANGE_LANES - 1] =
                core::array::from_fn(|k| &word_rows[RANGE_IDX[k + 1]]);
            let mut long_idx = [0u16; TILE];
            for_each_tile::<TILE, _, _>(texts, out, |t_tile, o_tile| {
                let mut has_short = false;
                let mut has_med = false;
                let mut nl = 0usize;
                for (j, item) in t_tile.iter().enumerate() {
                    let n = item.len();
                    if n == 0 {
                        o_tile[j] = zero;
                    } else if n <= short_cap {
                        has_short = true;
                    } else if n <= MEDIUM_TRI {
                        has_med = true;
                    } else {
                        long_idx[nl] = j as u16;
                        nl += 1;
                    }
                }
                if has_short {
                    range_batch_short_pass(t_tile, o_tile, short_cap, &rt, &tris, &words);
                }
                if has_med {
                    range_batch_med_pass(t_tile, o_tile, short_cap, &rt, &tris);
                }
                if nl == 1 {
                    let j = long_idx[0] as usize;
                    o_tile[j] = fold_range(score_range_with_tables(t_tile[j], mode, &rt));
                } else if nl > 1 {
                    #[cfg(target_arch = "wasm32")]
                    {
                        range_batch_cont_pass(t_tile, o_tile, &long_idx[..nl], mode, &rt);
                    }
                    #[cfg(not(target_arch = "wasm32"))]
                    {
                        // On native CPUs, sweeping `< 32 KiB` items profile-major keeps one
                        // 192 KiB core hot across the whole tile; `>= 32 KiB` items already
                        // amortize `PfBatch` with 1x tag hashing and avoid re-evicting large inputs.
                        let mut mid_long = [0u16; TILE];
                        let mut nm = 0usize;
                        for &idx in &long_idx[..nl] {
                            let j = idx as usize;
                            if t_tile[j].len() < 32_768 {
                                mid_long[nm] = idx;
                                nm += 1;
                            } else {
                                o_tile[j] =
                                    fold_range(score_range_with_tables(t_tile[j], mode, &rt));
                            }
                        }
                        if nm == 1 {
                            let j = mid_long[0] as usize;
                            o_tile[j] = fold_range(score_range_with_tables(t_tile[j], mode, &rt));
                        } else if nm > 1 {
                            let p0 = Profile::from_index(RANGE_IDX[0] as u8).unwrap();
                            for &idx in &mid_long[..nm] {
                                let j = idx as usize;
                                let v = score_main_long(t_tile[j], p0, balanced);
                                o_tile[j] = TokenRange {
                                    low: v,
                                    median: v,
                                    high: v,
                                };
                            }
                            for &pidx in &RANGE_IDX[1..] {
                                let pk = Profile::from_index(pidx as u8).unwrap();
                                for &idx in &mid_long[..nm] {
                                    let j = idx as usize;
                                    let v = score_main_long(t_tile[j], pk, balanced);
                                    if v < o_tile[j].low {
                                        o_tile[j].low = v;
                                    }
                                    if v > o_tile[j].high {
                                        o_tile[j].high = v;
                                    }
                                }
                            }
                        }
                    }
                }
            });
            return;
        }
        if count >= 4 {
            for_each_tile::<TILE, _, _>(texts, out, |t_tile, o_tile| {
                let p0 = Profile::from_index(RANGE_IDX[0] as u8).unwrap();
                let e0 = Estimator::from_profile(p0).with_mode(mode);
                for (dst, &s) in o_tile.iter_mut().zip(t_tile) {
                    let v = if s.is_empty() { 0 } else { e0.tokens(s) };
                    *dst = TokenRange {
                        low: v,
                        median: v,
                        high: v,
                    };
                }
                for &pidx in &RANGE_IDX[1..] {
                    let ek = Estimator::from_profile(Profile::from_index(pidx as u8).unwrap())
                        .with_mode(mode);
                    for (dst, &s) in o_tile.iter_mut().zip(t_tile) {
                        if !s.is_empty() {
                            let v = ek.tokens(s);
                            if v < dst.low {
                                dst.low = v;
                            }
                            if v > dst.high {
                                dst.high = v;
                            }
                        }
                    }
                }
            });
            return;
        }
        for (dst, item) in out.iter_mut().zip(texts.iter()) {
            let s = item.as_ref();
            *dst = if s.is_empty() {
                zero
            } else {
                fold_range(score_range_with_tables(s, mode, &rt))
            };
        }
    }
}

// =========================================================================
// Shared run-pattern tracker for Stream and Fragment (GLM-4/5 aware)
// =========================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Pattern {
    Digit,
    Byte(u8),
    Scalar(char),
}

impl Pattern {
    #[inline]
    fn initial(text: &str, profile: Profile) -> Option<Self> {
        let first = text.chars().next()?;
        Some(if first.is_ascii_digit() {
            if variable_digits(profile) {
                Self::Byte(first as u8)
            } else {
                Self::Digit
            }
        } else if first.is_ascii() {
            Self::Byte(first as u8)
        } else {
            Self::Scalar(first)
        })
    }

    #[inline]
    fn matches(self, text: &str) -> bool {
        match self {
            Self::Digit => text.as_bytes().iter().all(u8::is_ascii_digit),
            Self::Byte(b) => text.as_bytes().iter().all(|&c| c == b),
            Self::Scalar(ch) => text.chars().all(|c| c == ch),
        }
    }

    // A serialized run override must agree with the profile and every visible
    // edge byte. A three-byte edge can cut through a multi-byte scalar.
    fn matches_edges(self, profile: Profile, bytes: usize, head: &[u8], tail: &[u8]) -> bool {
        match self {
            Self::Digit => {
                !variable_digits(profile)
                    && head.iter().all(u8::is_ascii_digit)
                    && tail.iter().all(u8::is_ascii_digit)
            }
            Self::Byte(b) => {
                (!b.is_ascii_digit() || variable_digits(profile))
                    && head.iter().all(|&c| c == b)
                    && tail.iter().all(|&c| c == b)
            }
            Self::Scalar(ch) => {
                let width = ch.len_utf8();
                if !bytes.is_multiple_of(width) {
                    return false;
                }
                // Non-ASCII scalars are at least two bytes wide.
                let mut repeated = [0; 8];
                ch.encode_utf8(&mut repeated);
                repeated.copy_within(..width, width);
                let run = &repeated[..width * 2];
                run.starts_with(head) && run.ends_with(tail)
            }
        }
    }

    #[inline]
    fn merge(a: Option<Self>, b: Option<Self>) -> Option<Self> {
        match (a?, b?) {
            (Self::Digit, Self::Digit) => Some(Self::Digit),
            (Self::Byte(x), Self::Byte(y)) if x == y => Some(Self::Byte(x)),
            (Self::Scalar(x), Self::Scalar(y)) if x == y => Some(Self::Scalar(x)),
            _ => None,
        }
    }

    #[inline]
    fn count(self, profile: Profile, len: usize) -> Option<u64> {
        let f = FamTables::for_profile(profile);
        match self {
            Self::Digit => Some(run_for_profile(Run::Digit, profile, &f, len)),
            Self::Byte(b) => {
                if len >= 2 || b.is_ascii_digit() {
                    Some(run_for_profile(Run::Byte(b), profile, &f, len))
                } else {
                    None
                }
            }
            Self::Scalar(ch) => {
                let rate = runs::scalar_rate(usize::from(profile.index()), ch)?;
                Some(runs::scale_rate(rate, len, ch.len_utf8()))
            }
        }
    }
}

// Only the first scalar may be clipped at the left edge of a stored suffix.
#[inline]
fn valid_suffix(bytes: usize, mut tail: &[u8]) -> bool {
    if tail.is_ascii() {
        return true;
    }
    if bytes > tail.len() {
        while let [0x80..=0xbf, rest @ ..] = tail {
            tail = rest;
        }
    }
    core::str::from_utf8(tail).is_ok()
}

#[inline(always)]
fn suffix3(previous: [u8; 3], input: &[u8]) -> [u8; 3] {
    match input {
        [.., a, b, c] => [*a, *b, *c],
        [a, b] => [previous[2], *a, *b],
        [a] => [previous[1], previous[2], *a],
        [] => previous,
    }
}

// =========================================================================
// Zero-allocation append-only Stream (bit-exact with Mode::Full + O(1) resume)
// =========================================================================

/// Append-only streaming token estimator with zero heap allocation.
///
/// Copying a `Stream` creates an instant checkpoint. When started empty, its count
/// matches [`Mode::Full`] bit-for-bit regardless of how the UTF-8 input is chunked.
/// Use [`Stream::resume`] (or [`Estimator::resume`]) to seed a stream in O(1) time
/// from an externally known prefix count by reading only the final three bytes.
#[derive(Clone, Copy, Debug)]
pub struct Stream {
    profile: Profile,
    units: i128,
    bytes: usize,
    prefix: usize,
    tail: [u8; 3],
    pattern: Option<Pattern>,
    seeded: bool,
}

impl Default for Stream {
    fn default() -> Self {
        Self::universal()
    }
}

impl Stream {
    /// Start an empty model-agnostic stream using [`Profile::Universal`].
    pub const fn universal() -> Self {
        Self::from_profile(Profile::Universal)
    }

    /// Strictly resolve a model, shorthand, `"universal"`, or `"auto"` and start an empty stream.
    pub fn new(model: &str) -> Result<Self, UnknownModel> {
        Profile::resolve(model).map(Self::from_profile)
    }

    /// Flexibly resolve a model name (falling back to [`Profile::Universal`]) and start a stream.
    pub fn for_model(model: &str) -> Self {
        Self::from_profile(Profile::resolve_loose(model))
    }

    /// Start an empty stream for a resolved family.
    pub const fn from_family(family: Family) -> Self {
        Self::from_profile(Profile::Family(family))
    }

    /// Start an empty stream for a resolved [`Profile`].
    pub const fn from_profile(profile: Profile) -> Self {
        Self {
            profile: profile.scoring_profile(),
            units: 0,
            bytes: 0,
            prefix: 0,
            tail: [255; 3],
            pattern: None,
            seeded: false,
        }
    }

    /// Resume a model-agnostic stream in O(1) time from a known raw-prefix token count.
    pub fn resume_universal(prefix: &str, known_tokens: u64) -> Option<Self> {
        Self::resume_from_profile(Profile::Universal, prefix, known_tokens)
    }

    /// Strictly resolve a model/family and resume a stream in O(1) time from a known count.
    pub fn resume(
        model: &str,
        prefix: &str,
        known_tokens: u64,
    ) -> Result<Option<Self>, UnknownModel> {
        Profile::resolve(model).map(|p| Self::resume_from_profile(p, prefix, known_tokens))
    }

    /// Flexibly resolve a model name (falling back to [`Profile::Universal`]) and resume in O(1).
    pub fn resume_for_model(model: &str, prefix: &str, known_tokens: u64) -> Option<Self> {
        Self::resume_from_profile(Profile::resolve_loose(model), prefix, known_tokens)
    }

    /// Resume a stream for a resolved family in O(1) time from a known count.
    pub fn resume_from_family(family: Family, prefix: &str, known_tokens: u64) -> Option<Self> {
        Self::resume_from_profile(Profile::Family(family), prefix, known_tokens)
    }

    /// Resume a stream for a resolved [`Profile`] in O(1) time from a known count.
    ///
    /// Reads only `prefix.len()` and at most its final three UTF-8 bytes. Returns
    /// `None` if `prefix.is_empty()` disagrees with `known_tokens == 0` or if
    /// `known_tokens > prefix.len() as u64`.
    pub fn resume_from_profile(profile: Profile, prefix: &str, known_tokens: u64) -> Option<Self> {
        if prefix.is_empty() != (known_tokens == 0) || known_tokens > prefix.len() as u64 {
            return None;
        }
        if prefix.is_empty() {
            return Some(Self::from_profile(profile));
        }
        Some(Self {
            profile: profile.scoring_profile(),
            units: i128::from(known_tokens) * 64,
            bytes: prefix.len(),
            prefix: prefix.len(),
            tail: suffix3([255; 3], prefix.as_bytes()),
            pattern: None,
            seeded: true,
        })
    }

    /// Profile associated with this stream.
    pub const fn profile(&self) -> Profile {
        self.profile
    }

    /// Specific family associated with this stream, or `None` for [`Profile::Universal`].
    pub const fn family(&self) -> Option<Family> {
        self.profile.family()
    }

    /// Total UTF-8 bytes accumulated so far (including any resumed prefix).
    pub const fn total_bytes(&self) -> usize {
        self.bytes
    }

    /// Append a UTF-8 chunk and return the updated token estimate.
    /// Returns `None` without mutating state if `total_bytes` would overflow `usize`.
    #[inline]
    pub fn push(&mut self, chunk: &str) -> Option<u64> {
        if chunk.is_empty() {
            return Some(self.tokens());
        }
        let new_bytes = self.bytes.checked_add(chunk.len())?;
        if self.pattern.is_some() {
            self.pattern = self.pattern.filter(|p| p.matches(chunk));
        } else if self.bytes == 0 && !self.seeded {
            self.pattern = Pattern::initial(chunk, self.profile).filter(|p| p.matches(chunk));
        }
        Some(self.push_bytes_unchecked_len(chunk.as_bytes(), new_bytes))
    }

    /// Fast path for verified pure-ASCII byte slices (used by [`ByteStream::push_bytes`]):
    /// skips `core::str::from_utf8` and scalar decoding while preserving exact run tracking.
    #[inline]
    fn push_ascii(&mut self, b: &[u8]) -> Option<u64> {
        debug_assert!(!b.is_empty() && b.is_ascii());
        let new_bytes = self.bytes.checked_add(b.len())?;
        if let Some(p) = self.pattern {
            let ok = match p {
                Pattern::Digit => b.iter().all(u8::is_ascii_digit),
                Pattern::Byte(c) => b.iter().all(|&x| x == c),
                Pattern::Scalar(_) => false,
            };
            if !ok {
                self.pattern = None;
            }
        } else if self.bytes == 0 && !self.seeded {
            let first = b[0];
            let pat = if first.is_ascii_digit() && !variable_digits(self.profile) {
                Pattern::Digit
            } else {
                Pattern::Byte(first)
            };
            let ok = match pat {
                Pattern::Digit => b.iter().all(u8::is_ascii_digit),
                Pattern::Byte(c) => b.iter().all(|&x| x == c),
                Pattern::Scalar(_) => false,
            };
            if ok {
                self.pattern = Some(pat);
            }
        }
        Some(self.push_bytes_unchecked_len(b, new_bytes))
    }

    #[inline(always)]
    fn push_bytes_unchecked_len(&mut self, b: &[u8], new_bytes: usize) -> u64 {
        let f = FamTables::for_profile(self.profile);
        let [a, p1, p2] = self.tail;
        // Boundary repair cancels identical Pair2 terms and -128 bias algebraically:
        // even bytes cancel both Pair2 lookups (4 loads saved); odd bytes cancel [p1, p2] (2 loads saved).
        let (repair, left, data) = if (self.bytes & 1) != 0 {
            let b0 = b[0];
            let second = b.get(1).copied().unwrap_or(255);
            let change = i64::from(f.pair[usize::from(p2) | (usize::from(b0) << 8)])
                - i64::from(f.pair[usize::from(p2) | (255usize << 8)])
                + f.four_res_64(u32::from_le_bytes([p1, p2, b0, second]))
                - f.four_res_64(u32::from_le_bytes([p1, p2, 255, 255]));
            (change, b0, &b[1..])
        } else if self.bytes == 0 {
            (0, 255, b)
        } else {
            let change = f.four_res_64(u32::from_le_bytes([a, p1, p2, b[0]]))
                - f.four_res_64(u32::from_le_bytes([a, p1, p2, 255]));
            (change, p2, b)
        };

        let delta: i128 = match *data {
            [] => i128::from(repair),
            [d0] => i128::from(repair + f.pf_64(u32::from_le_bytes([left, d0, 255, 255]))),
            [d0, d1] => i128::from(repair + f.pf_64(u32::from_le_bytes([left, d0, d1, 255]))),
            [d0, d1, d2] => i128::from(
                repair
                    + f.pf_64(u32::from_le_bytes([left, d0, d1, d2]))
                    + f.pf_64(u32::from_le_bytes([d1, d2, 255, 255])),
            ),
            [d0, d1, d2, d3] => i128::from(
                repair
                    + f.pf_64(u32::from_le_bytes([left, d0, d1, d2]))
                    + f.pf_64(u32::from_le_bytes([d1, d2, d3, 255])),
            ),
            _ if data.len() < 8 => {
                let mut d64 = repair;
                let mut pad = [255u8; 10];
                pad[0] = left;
                pad[1..1 + data.len()].copy_from_slice(data);
                for i in (0..data.len()).step_by(2) {
                    d64 += f.pf_64(u32::from_le_bytes(pad[i..i + 4].try_into().unwrap()));
                }
                i128::from(d64)
            }
            _ => {
                let mut d = i128::from(repair);
                let body = (data.len() - 6) / 2;
                let at = |j: usize| data.get(j).copied().unwrap_or(255);
                d += i128::from(f.pf_64(u32::from_le_bytes([left, data[0], data[1], data[2]])));
                let mut idx = 2 * body + 2;
                while idx < data.len() {
                    d += i128::from(f.pf_64(u32::from_le_bytes([
                        data[idx - 1],
                        data[idx],
                        at(idx + 1),
                        at(idx + 2),
                    ])));
                    idx += 2;
                }
                const CHUNK: usize = 1 << 24;
                let mut pos = 0;
                let end = 2 * body;
                while pos < end {
                    let stop = (pos + CHUNK).min(end);
                    d += i128::from(score_contiguous_pf(&data[pos + 1..stop + 3], &f));
                    pos = stop;
                }
                d
            }
        };

        self.units = self.units.saturating_add(delta);
        self.tail = suffix3(self.tail, b);
        self.bytes = new_bytes;
        if let Some(p) = self.pattern
            && let Some(v) = p.count(self.profile, new_bytes)
        {
            return v;
        }
        finish64_wide(self.units, new_bytes)
    }

    /// Return the current token estimate in O(1) time without mutating the stream.
    #[inline]
    pub fn tokens(&self) -> u64 {
        if self.bytes == 0 {
            return 0;
        }
        if !self.seeded
            && let Some(v) = self.pattern.and_then(|p| p.count(self.profile, self.bytes))
        {
            return v;
        }
        finish64_wide(self.units, self.bytes)
    }

    /// Return the current estimate with full metadata (`Mode::Full`, unsampled for new bytes).
    #[inline]
    pub fn estimate(&self) -> Estimate {
        Estimate {
            tokens: self.tokens(),
            quality: "estimate",
            method: METHOD,
            family: self.profile,
            mode: Mode::Full,
            sampled_bytes: self.bytes - self.prefix,
            total_bytes: self.bytes,
        }
    }

    /// Serialize this stream state into a portable 40-byte little-endian layout.
    #[inline]
    pub fn to_raw(&self) -> [u8; 40] {
        let mut out = [0u8; 40];
        out[0..16].copy_from_slice(&self.units.to_le_bytes());
        out[16..24].copy_from_slice(&(self.bytes as u64).to_le_bytes());
        out[24..32].copy_from_slice(&(self.prefix as u64).to_le_bytes());
        let (pk, pv) = encode_pattern(self.pattern);
        let packed = (pv & 0x001f_ffff) | (u32::from(pk) << 28) | (u32::from(self.seeded) << 30);
        out[32..36].copy_from_slice(&packed.to_le_bytes());
        out[36] = self.profile.index();
        out[37..40].copy_from_slice(&self.tail);
        out
    }

    /// Restore a stream from its 40-byte layout, checking structural invariants.
    /// The summary cannot verify its accumulated score or recover the source text.
    /// Only reuse snapshots from a trusted source and matching scorer version.
    #[inline]
    pub fn from_raw(raw: [u8; 40]) -> Option<Self> {
        let units = i128::from_le_bytes(raw[0..16].try_into().ok()?);
        let bytes = usize::try_from(u64::from_le_bytes(raw[16..24].try_into().ok()?)).ok()?;
        let prefix = usize::try_from(u64::from_le_bytes(raw[24..32].try_into().ok()?)).ok()?;
        if prefix > bytes {
            return None;
        }
        let packed = u32::from_le_bytes(raw[32..36].try_into().ok()?);
        if (packed & 0x8fe0_0000) != 0 {
            return None;
        }
        let pk = ((packed >> 28) & 3) as u8;
        let seeded = ((packed >> 30) & 1) != 0;
        let pv = packed & 0x001f_ffff;
        let pattern = decode_pattern(pk, pv)?;
        let profile = Profile::from_index(raw[36])?;
        let mut tail = [0u8; 3];
        tail.copy_from_slice(&raw[37..40]);
        if seeded != (prefix != 0) || (seeded && pattern.is_some()) {
            return None;
        }
        // Before the first append, a resumed count must still be an integer
        // in the exact range accepted by resume_from_profile.
        if seeded
            && prefix == bytes
            && (units < 64 || units > bytes as i128 * 64 || units % 64 != 0)
        {
            return None;
        }
        if bytes == 0 && (units != 0 || pattern.is_some()) {
            return None;
        }
        let start = 3usize.saturating_sub(bytes);
        if tail[..start] != [255; 3][..start]
            || !valid_suffix(bytes, &tail[start..])
            || pattern.is_some_and(|p| !p.matches_edges(profile, bytes, &[], &tail[start..]))
        {
            return None;
        }
        Some(Self {
            profile,
            units,
            bytes,
            prefix,
            tail,
            pattern,
            seeded,
        })
    }
}

/// Error returned by [`ByteStream`] when pushing invalid UTF-8 bytes,
/// finishing with a truncated trailing UTF-8 sequence, or overflowing length.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Utf8StreamError {
    /// An invalid UTF-8 byte sequence was encountered.
    InvalidUtf8,
    /// Stream finished while a multi-byte UTF-8 sequence was still incomplete.
    IncompleteUtf8,
    /// Stream total byte length overflowed `usize`.
    Overflow,
}

impl fmt::Display for Utf8StreamError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidUtf8 => f.write_str("invalid UTF-8 byte sequence in stream"),
            Self::IncompleteUtf8 => {
                f.write_str("incomplete trailing UTF-8 sequence at end of stream")
            }
            Self::Overflow => f.write_str("stream byte length overflow"),
        }
    }
}

impl core::error::Error for Utf8StreamError {}

/// Zero-allocation incremental estimator for arbitrary UTF-8 byte streams.
///
/// Wraps [`Stream`] with a 3-byte carry buffer so network, SSE, WebSocket, or
/// `io::Read` byte slices split in the middle of a multi-byte UTF-8 codepoint
/// can be pushed directly via [`ByteStream::push_bytes`]. On error, the stream
/// state rolls back atomically to before the rejected chunk.
#[derive(Clone, Copy, Debug)]
pub struct ByteStream {
    inner: Stream,
    pending: [u8; 3],
    pending_len: u8,
}

impl Default for ByteStream {
    fn default() -> Self {
        Self::universal()
    }
}

impl ByteStream {
    /// Start an empty model-agnostic byte stream using [`Profile::Universal`].
    pub const fn universal() -> Self {
        Self::from_profile(Profile::Universal)
    }

    /// Strictly resolve a model, shorthand, `"universal"`, or `"auto"` and start an empty byte stream.
    pub fn new(model: &str) -> Result<Self, UnknownModel> {
        Profile::resolve(model).map(Self::from_profile)
    }

    /// Flexibly resolve a model name (falling back to [`Profile::Universal`]) and start a byte stream.
    pub fn for_model(model: &str) -> Self {
        Self::from_profile(Profile::resolve_loose(model))
    }

    /// Start an empty byte stream for a resolved family.
    pub const fn from_family(family: Family) -> Self {
        Self::from_profile(Profile::Family(family))
    }

    /// Start an empty byte stream for a resolved [`Profile`].
    pub const fn from_profile(profile: Profile) -> Self {
        Self::from_stream(Stream::from_profile(profile))
    }

    /// Wrap an existing [`Stream`] (including one created via [`Stream::resume`]).
    pub const fn from_stream(inner: Stream) -> Self {
        Self {
            inner,
            pending: [0; 3],
            pending_len: 0,
        }
    }

    /// Resume a byte stream in O(1) time from a known raw-prefix token count.
    pub fn resume(
        model: &str,
        prefix: &str,
        known_tokens: u64,
    ) -> Result<Option<Self>, UnknownModel> {
        Stream::resume(model, prefix, known_tokens).map(|opt| opt.map(Self::from_stream))
    }

    /// Resume a model-agnostic byte stream in O(1) time from a known prefix token count.
    pub fn resume_universal(prefix: &str, known_tokens: u64) -> Option<Self> {
        Stream::resume_universal(prefix, known_tokens).map(Self::from_stream)
    }

    /// Flexibly resolve a model name and resume a byte stream in O(1) time.
    pub fn resume_for_model(model: &str, prefix: &str, known_tokens: u64) -> Option<Self> {
        Stream::resume_for_model(model, prefix, known_tokens).map(Self::from_stream)
    }

    /// Return the resolved target profile.
    #[inline]
    pub const fn profile(&self) -> Profile {
        self.inner.profile
    }

    /// Return whether a partial multi-byte UTF-8 sequence is buffered awaiting more bytes.
    #[inline]
    pub const fn has_pending(&self) -> bool {
        self.pending_len != 0
    }

    /// Return the number of buffered trailing UTF-8 bytes (`0..=3`).
    #[inline]
    pub const fn pending_bytes(&self) -> usize {
        self.pending_len as usize
    }

    /// Append a raw UTF-8 byte slice (which may split multi-byte characters across chunks).
    ///
    /// Returns the token count of all complete UTF-8 bytes processed so far.
    /// If an invalid UTF-8 sequence or length overflow occurs, the stream rolls back
    /// atomically to its state prior to this call.
    pub fn push_bytes(&mut self, chunk: &[u8]) -> Result<u64, Utf8StreamError> {
        if chunk.is_empty() {
            return Ok(self.inner.tokens());
        }
        if self.pending_len != 0 {
            return self.push_bytes_with_pending(chunk);
        }
        if chunk.is_ascii() {
            // Fast path: no pending multi-byte carry and pure ASCII cannot fail UTF-8;
            // `push_ascii` checks overflow before mutating, preserving atomic rollback with zero copy.
            return self
                .inner
                .push_ascii(chunk)
                .ok_or(Utf8StreamError::Overflow);
        }
        // Lazy rollback: with `pending_len == 0`, validation runs before any state mutation,
        // so the 48-byte stream snapshot is never copied on valid or rejected chunks.
        match core::str::from_utf8(chunk) {
            Ok(s) => self.inner.push(s).ok_or(Utf8StreamError::Overflow),
            Err(e) => {
                if e.error_len().is_some() {
                    return Err(Utf8StreamError::InvalidUtf8);
                }
                let valid = e.valid_up_to();
                let tok = if valid > 0 {
                    let s = core::str::from_utf8(&chunk[..valid]).unwrap();
                    self.inner.push(s).ok_or(Utf8StreamError::Overflow)?
                } else {
                    self.inner.tokens()
                };
                let rem = &chunk[valid..];
                self.pending[..rem.len()].copy_from_slice(rem);
                self.pending_len = rem.len() as u8;
                Ok(tok)
            }
        }
    }

    #[inline(never)]
    fn push_bytes_with_pending(&mut self, mut chunk: &[u8]) -> Result<u64, Utf8StreamError> {
        let saved = *self;
        let plen = self.pending_len as usize;
        let take = (4 - plen).min(chunk.len());
        let mut buf = [0u8; 4];
        buf[..plen].copy_from_slice(&self.pending[..plen]);
        buf[plen..plen + take].copy_from_slice(&chunk[..take]);
        let total = plen + take;
        let last_tok = match core::str::from_utf8(&buf[..total]) {
            Ok(s) => {
                let Some(tok) = self.inner.push(s) else {
                    *self = saved;
                    return Err(Utf8StreamError::Overflow);
                };
                self.pending_len = 0;
                chunk = &chunk[take..];
                tok
            }
            Err(e) => {
                let valid = e.valid_up_to();
                if valid > 0 {
                    let s = core::str::from_utf8(&buf[..valid]).unwrap();
                    let Some(tok) = self.inner.push(s) else {
                        *self = saved;
                        return Err(Utf8StreamError::Overflow);
                    };
                    self.pending_len = 0;
                    chunk = &chunk[valid - plen..];
                    tok
                } else if e.error_len().is_some() {
                    *self = saved;
                    return Err(Utf8StreamError::InvalidUtf8);
                } else {
                    self.pending[..total].copy_from_slice(&buf[..total]);
                    self.pending_len = total as u8;
                    return Ok(self.inner.tokens());
                }
            }
        };
        if !chunk.is_empty() {
            return match self.push_bytes(chunk) {
                Ok(tok) => Ok(tok),
                Err(err) => {
                    *self = saved;
                    Err(err)
                }
            };
        }
        Ok(last_tok)
    }

    /// Append a valid UTF-8 string slice (fails with [`Utf8StreamError::InvalidUtf8`]
    /// if a partial multi-byte sequence is currently pending).
    #[inline]
    pub fn push(&mut self, chunk: &str) -> Result<u64, Utf8StreamError> {
        if chunk.is_empty() {
            return Ok(self.inner.tokens());
        }
        if self.pending_len != 0 {
            return Err(Utf8StreamError::InvalidUtf8);
        }
        self.inner.push(chunk).ok_or(Utf8StreamError::Overflow)
    }

    /// Return the current token count for all completed UTF-8 bytes pushed so far.
    #[inline]
    pub fn tokens(&self) -> u64 {
        self.inner.tokens()
    }

    /// Return the current full [`Estimate`] for all completed UTF-8 bytes pushed so far.
    #[inline]
    pub fn estimate(&self) -> Estimate {
        self.inner.estimate()
    }

    /// Verify that no incomplete multi-byte UTF-8 sequence remains and return the final token count.
    #[inline]
    pub fn finish(self) -> Result<u64, Utf8StreamError> {
        if self.pending_len != 0 {
            return Err(Utf8StreamError::IncompleteUtf8);
        }
        Ok(self.inner.tokens())
    }

    /// Unwrap the underlying [`Stream`] after verifying no incomplete UTF-8 bytes remain.
    #[inline]
    pub fn into_stream(self) -> Result<Stream, Utf8StreamError> {
        if self.pending_len != 0 {
            return Err(Utf8StreamError::IncompleteUtf8);
        }
        Ok(self.inner)
    }
}

impl fmt::Write for Stream {
    #[inline]
    fn write_str(&mut self, s: &str) -> fmt::Result {
        self.push(s).map(|_| ()).ok_or(fmt::Error)
    }
}

impl fmt::Write for ByteStream {
    #[inline]
    fn write_str(&mut self, s: &str) -> fmt::Result {
        self.push(s).map(|_| ()).map_err(|_| fmt::Error)
    }
}

#[inline]
const fn encode_pattern(pattern: Option<Pattern>) -> (u8, u32) {
    match pattern {
        None => (0, 0),
        Some(Pattern::Digit) => (1, 0),
        Some(Pattern::Byte(b)) => (2, b as u32),
        Some(Pattern::Scalar(ch)) => (3, ch as u32),
    }
}

#[inline]
fn decode_pattern(kind: u8, val: u32) -> Option<Option<Pattern>> {
    match kind {
        0 if val == 0 => Some(None),
        1 if val == 0 => Some(Some(Pattern::Digit)),
        2 if val <= 127 => Some(Some(Pattern::Byte(val as u8))),
        3 if val >= 128 => char::from_u32(val).map(|ch| Some(Pattern::Scalar(ch))),
        _ => None,
    }
}

// =========================================================================
// Zero-allocation associative Fragment monoid (O(1) join, splice & averaged!)
// =========================================================================

/// Pre-scored reusable summary of a UTF-8 fragment (zero heap allocation).
///
/// Joining two fragments runs in O(1) time (~15 ns regardless of length), is
/// associative at both even and odd byte alignments, and produces [`Self::tokens`]
/// bit-for-bit identical to [`Mode::Full`]. Call [`Self::averaged_tokens`] for an
/// O(1) parity-invariant count that eliminates odd-byte edit flicker.
#[derive(Clone, Copy, Debug)]
pub struct Fragment {
    profile: Profile,
    interior: [i128; 2],
    head: [u8; 3],
    tail: [u8; 3],
    bytes: usize,
    pattern: Option<Pattern>,
}

impl Fragment {
    /// Prepare a model-agnostic fragment summary using [`Profile::Universal`].
    pub fn universal(text: &str) -> Self {
        Self::from_profile(Profile::Universal, text)
    }

    /// Strictly resolve a model, shorthand, `"universal"`, or `"auto"` and prepare a fragment.
    pub fn new(model: &str, text: &str) -> Result<Self, UnknownModel> {
        Profile::resolve(model).map(|p| Self::from_profile(p, text))
    }

    /// Flexibly resolve a model name (falling back to [`Profile::Universal`]) and prepare a fragment.
    pub fn for_model(model: &str, text: &str) -> Self {
        Self::from_profile(Profile::resolve_loose(model), text)
    }

    /// Prepare a reusable fragment summary for a resolved family.
    pub fn from_family(family: Family, text: &str) -> Self {
        Self::from_profile(Profile::Family(family), text)
    }

    /// Prepare a reusable fragment summary for a resolved [`Profile`].
    pub fn from_profile(profile: Profile, text: &str) -> Self {
        let profile = profile.scoring_profile();
        let b = text.as_bytes();
        let n = b.len();
        let mut head = [0u8; 3];
        let mut tail = [0u8; 3];
        let edge = n.min(3);
        head[..edge].copy_from_slice(&b[..edge]);
        tail[..edge].copy_from_slice(&b[n - edge..]);

        let interior = if n < 4 {
            [0, 0]
        } else {
            let f = FamTables::for_profile(profile);
            score_both_parities(b, &f)
        };
        let pattern = Pattern::initial(text, profile).filter(|p| p.matches(text));
        Self {
            profile,
            interior,
            head,
            tail,
            bytes: n,
            pattern,
        }
    }

    /// Profile associated with this fragment.
    pub const fn profile(&self) -> Profile {
        self.profile
    }

    /// Specific family associated with this fragment, or `None` for [`Profile::Universal`].
    pub const fn family(&self) -> Option<Family> {
        self.profile.family()
    }

    /// UTF-8 byte length of the summarized text.
    pub const fn total_bytes(&self) -> usize {
        self.bytes
    }

    /// Associatively concatenate two adjacent fragments in O(1) time.
    /// No separator is inserted.
    pub fn join(self, other: Self) -> Result<Self, JoinError> {
        if self.profile != other.profile {
            return Err(JoinError::DifferentFamily);
        }
        let bytes = self
            .bytes
            .checked_add(other.bytes)
            .ok_or(JoinError::LengthOverflow)?;
        if self.bytes == 0 {
            return Ok(other);
        }
        if other.bytes == 0 {
            return Ok(self);
        }

        let na = self.bytes;
        let nb = other.bytes;
        let la = na.min(3);
        let lb = nb.min(3);

        // Combine head (first min(na+nb, 3) bytes).
        let mut head = self.head;
        if na < 3 {
            let take = (3 - na).min(lb);
            head[na..na + take].copy_from_slice(&other.head[..take]);
        }

        // Combine tail (last min(na+nb, 3) bytes).
        let mut tail = [0u8; 3];
        if nb >= 3 {
            tail = other.tail;
        } else {
            let need_from_a = (3 - nb).min(la);
            tail[..need_from_a].copy_from_slice(&self.tail[la - need_from_a..la]);
            tail[need_from_a..need_from_a + nb].copy_from_slice(&other.tail[..nb]);
        }

        // Combine interior sums at both global parities plus up to 3 seam windows.
        let shift = na & 1;
        let mut interior = [
            self.interior[0].saturating_add(other.interior[shift]),
            self.interior[1].saturating_add(other.interior[shift ^ 1]),
        ];
        let mid_len = la + lb;
        if mid_len >= 4 {
            let f = FamTables::for_profile(self.profile);
            let mut mid = [0u8; 6];
            mid[..la].copy_from_slice(&self.tail[..la]);
            mid[la..mid_len].copy_from_slice(&other.head[..lb]);
            let base_center_parity = (na - la + 1) & 1;
            for s in 0..=mid_len - 4 {
                let x = u32::from_le_bytes(mid[s..s + 4].try_into().unwrap());
                let slot = &mut interior[(base_center_parity + s) & 1];
                *slot = slot.saturating_add(i128::from(f.pf_64(x)));
            }
        }

        Ok(Self {
            profile: self.profile,
            interior,
            head,
            tail,
            bytes,
            pattern: Pattern::merge(self.pattern, other.pattern),
        })
    }

    /// Convenience helper: count `self + insert + suffix` in O(`insert.len()`) time.
    pub fn splice(self, insert: &str, suffix: Self) -> Result<u64, JoinError> {
        let mid = Self::from_profile(self.profile, insert);
        Ok(self.join(mid)?.join(suffix)?.tokens())
    }

    /// Evaluate the exact [`Mode::Full`] token count of this fragment in O(1) time.
    #[inline]
    pub fn tokens(&self) -> u64 {
        let n = self.bytes;
        if n == 0 {
            return 0;
        }
        if let Some(v) = self.pattern.and_then(|p| p.count(self.profile, n)) {
            return v;
        }
        let f = FamTables::for_profile(self.profile);
        if n < 4 {
            let mut pad = [255u8; 6];
            pad[1..1 + n].copy_from_slice(&self.head[..n]);
            let mut sum = 0i128;
            for k in 0..n.div_ceil(2) {
                let x = u32::from_le_bytes(pad[2 * k..2 * k + 4].try_into().unwrap());
                sum += i128::from(f.pf_64(x));
            }
            return finish64_wide(sum, n);
        }
        let mut sum = self.interior[0];
        let left = u32::from_le_bytes([255, self.head[0], self.head[1], self.head[2]]);
        sum = sum.saturating_add(i128::from(f.pf_64(left)));
        let right = if n.is_multiple_of(2) {
            u32::from_le_bytes([self.tail[0], self.tail[1], self.tail[2], 255])
        } else {
            u32::from_le_bytes([self.tail[1], self.tail[2], 255, 255])
        };
        sum = sum.saturating_add(i128::from(f.pf_64(right)));
        finish64_wide(sum, n)
    }

    /// Return the estimate with full metadata (`Mode::Full`, unsampled).
    #[inline]
    pub fn estimate(&self) -> Estimate {
        Estimate {
            tokens: self.tokens(),
            quality: "estimate",
            method: METHOD,
            family: self.profile,
            mode: Mode::Full,
            sampled_bytes: self.bytes,
            total_bytes: self.bytes,
        }
    }

    /// Estimate the total by averaging both byte alignments already stored in this
    /// summary in O(1) time with zero allocations.
    ///
    /// Unlike [`Self::tokens`] (which uses even alignment and can jitter slightly
    /// when an odd-length edit shifts suffix parity), every four-byte window
    /// contributes exactly once, so only windows touching an edit change.
    #[inline]
    pub fn averaged_tokens(&self) -> u64 {
        let n = self.bytes;
        if n == 0 {
            return 0;
        }
        if let Some(v) = self.pattern.and_then(|p| p.count(self.profile, n)) {
            return v;
        }
        let f = FamTables::for_profile(self.profile);
        let sum: i128 = if n < 4 {
            let mut pad = [255u8; 6];
            pad[1..1 + n].copy_from_slice(&self.head[..n]);
            let mut s = 0i128;
            for i in 0..n {
                let x = u32::from_le_bytes(pad[i..i + 4].try_into().unwrap());
                s += i128::from(f.pf_64(x));
            }
            s
        } else {
            let l0 = f.pf_64(u32::from_le_bytes([
                255,
                self.head[0],
                self.head[1],
                self.head[2],
            ]));
            let r0 = f.pf_64(u32::from_le_bytes([
                self.tail[0],
                self.tail[1],
                self.tail[2],
                255,
            ]));
            let r1 = f.pf_64(u32::from_le_bytes([self.tail[1], self.tail[2], 255, 255]));
            self.interior[0]
                .saturating_add(self.interior[1])
                .saturating_add(i128::from(l0 + r0 + r1))
        };
        // Even alignment targets y and odd alignment targets y - 1 (in 1/64 units).
        // Add +64 for the missing initial start and +64 for rounding => +128, then >> 7.
        ((sum.saturating_add(128)) >> 7).clamp(1, n as i128) as u64
    }

    /// Return the alignment-averaged estimate with full metadata (`AVERAGED_METHOD`).
    #[inline]
    pub fn averaged_estimate(&self) -> Estimate {
        Estimate {
            tokens: self.averaged_tokens(),
            quality: "estimate",
            method: AVERAGED_METHOD,
            family: self.profile,
            mode: Mode::Full,
            sampled_bytes: self.bytes,
            total_bytes: self.bytes,
        }
    }

    /// Serialize this fragment into a portable 64-byte little-endian layout.
    #[inline]
    pub fn to_raw(&self) -> [u8; 64] {
        let mut out = [0u8; 64];
        out[0..16].copy_from_slice(&self.interior[0].to_le_bytes());
        out[16..32].copy_from_slice(&self.interior[1].to_le_bytes());
        out[32..40].copy_from_slice(&(self.bytes as u64).to_le_bytes());
        let (pk, pv) = encode_pattern(self.pattern);
        out[40..44].copy_from_slice(&pv.to_le_bytes());
        out[44] = pk;
        out[45] = self.profile.index();
        out[46..49].copy_from_slice(&self.head);
        out[49..52].copy_from_slice(&self.tail);
        out
    }

    /// Restore a fragment from its 64-byte layout, checking structural invariants.
    /// The summary cannot verify its interior scores or recover the source text.
    /// Only reuse snapshots from a trusted source and matching scorer version.
    #[inline]
    pub fn from_raw(raw: [u8; 64]) -> Option<Self> {
        if raw[52..64] != [0; 12] {
            return None;
        }
        let i0 = i128::from_le_bytes(raw[0..16].try_into().ok()?);
        let i1 = i128::from_le_bytes(raw[16..32].try_into().ok()?);
        let bytes = usize::try_from(u64::from_le_bytes(raw[32..40].try_into().ok()?)).ok()?;
        let pv = u32::from_le_bytes(raw[40..44].try_into().ok()?);
        let pattern = decode_pattern(raw[44], pv)?;
        let profile = Profile::from_index(raw[45])?;
        let mut head = [0u8; 3];
        let mut tail = [0u8; 3];
        head.copy_from_slice(&raw[46..49]);
        tail.copy_from_slice(&raw[49..52]);
        if (bytes < 4 && (i0 != 0 || i1 != 0)) || (bytes == 4 && i0 != 0) {
            return None;
        }
        let edge = bytes.min(3);
        if bytes <= 6 {
            // Both edges together cover the whole fragment, including any
            // partial UTF-8 scalars. Validate overlap and unused padding too.
            let overlap = 2 * edge - bytes;
            if head[edge..] != [0; 3][edge..]
                || tail[edge..] != [0; 3][edge..]
                || head[edge - overlap..edge] != tail[..overlap]
            {
                return None;
            }
            let mut buf = [0; 6];
            buf[..edge].copy_from_slice(&head[..edge]);
            buf[bytes - edge..bytes].copy_from_slice(&tail[..edge]);
            let text = core::str::from_utf8(&buf[..bytes]).ok()?;
            if Pattern::initial(text, profile).filter(|p| p.matches(text)) != pattern {
                return None;
            }
        } else if core::str::from_utf8(&head).is_err_and(|e| e.error_len().is_some())
            || !valid_suffix(bytes, &tail)
            || pattern.is_some_and(|p| !p.matches_edges(profile, bytes, &head, &tail))
        {
            return None;
        }
        Some(Self {
            profile,
            interior: [i0, i1],
            head,
            tail,
            bytes,
            pattern,
        })
    }
}

/// Score all `b.len() - 3` complete interior 4-byte windows `b[j..j+4]`
/// grouped by center-byte parity `((j + 1) & 1)`:
/// `acc[0]` holds even-centered windows (`i = 2, 4, ... <= n - 3`),
/// `acc[1]` holds odd-centered windows (`i = 1, 3, ... <= n - 3`).
///
/// Deduplicates overlapping `Pair2` lookups across adjacent parities (cutting
/// `Pair2` loads in half: 8 instead of 16 per 8 bytes, 100% bit-exact).
fn score_both_parities(b: &[u8], f: &FamTables<'_>) -> [i128; 2] {
    const BLOCK: usize = 1 << 20;
    let count = b.len() - 3;
    let mut acc = [0i128; 2];
    let mut start = 0;
    while start < count {
        let stop = (start + BLOCK).min(count);
        let mut s0 = 0i64;
        let mut s1 = 0i64;
        let mut n0 = 0i64;
        let mut n1 = 0i64;
        let mut j = start;
        if j + 8 <= stop {
            let mut p0 = i64::from(f.pair[u16::from_le_bytes([b[j], b[j + 1]]) as usize]);
            while j + 8 <= stop {
                let w0 = load_u64(b, j);
                let w1 = load_u64(b, j + 3);
                let x0 = w0 as u32;
                let x1 = (w0 >> 8) as u32;
                let x2 = (w0 >> 16) as u32;
                let x3 = (w0 >> 24) as u32;
                let x4 = (w0 >> 32) as u32;
                let x5 = (w1 >> 16) as u32;
                let x6 = (w1 >> 24) as u32;
                let x7 = (w1 >> 32) as u32;
                let p1 = i64::from(f.pair[(x1 & 0xffff) as usize]);
                let p2 = i64::from(f.pair[(x2 & 0xffff) as usize]);
                let p3 = i64::from(f.pair[(x3 & 0xffff) as usize]);
                let p4 = i64::from(f.pair[(x4 & 0xffff) as usize]);
                let p5 = i64::from(f.pair[(x5 & 0xffff) as usize]);
                let p6 = i64::from(f.pair[(x6 & 0xffff) as usize]);
                let p7 = i64::from(f.pair[(x7 & 0xffff) as usize]);
                let p8 = i64::from(f.pair[((x7 >> 8) & 0xffff) as usize]);
                let mid = (p1 + p2) + (p3 + p4) + (p5 + p6) + p7;
                s1 += p0
                    + mid
                    + f.four_res_64(x0)
                    + f.four_res_64(x2)
                    + f.four_res_64(x4)
                    + f.four_res_64(x6);
                s0 += p8
                    + mid
                    + f.four_res_64(x1)
                    + f.four_res_64(x3)
                    + f.four_res_64(x5)
                    + f.four_res_64(x7);
                p0 = p8;
                n0 += 4;
                n1 += 4;
                j += 8;
            }
        }
        for p in j..stop {
            let x = u32::from_le_bytes(b[p..p + 4].try_into().unwrap());
            if ((p + 1) & 1) == 0 {
                s0 += f.pf_raw_64(x);
                n0 += 1;
            } else {
                s1 += f.pf_raw_64(x);
                n1 += 1;
            }
        }
        acc[0] += i128::from(s0 - 128 * n0);
        acc[1] += i128::from(s1 - 128 * n1);
        start = stop;
    }
    acc
}
