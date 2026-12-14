mod cache_cli;
mod dir_cli;
mod file_input;
use clap::{Parser, Subcommand, ValueEnum};
use serde_json::Value;
use std::{
    io::{self, Read},
    path::{Path, PathBuf},
};
use tocolo::{
    AudioDirection, ChunkBoundary, ChunkOptions, Counter, Detail, Options, PriceSheet, Request,
    TrimOptions, TrimStrategy, Usage, models,
};

#[derive(Clone, Copy, Debug, Default, ValueEnum)]
enum CliChunkBoundary {
    #[default]
    Token,
    Line,
    Paragraph,
    Sentence,
}

impl From<CliChunkBoundary> for ChunkBoundary {
    fn from(value: CliChunkBoundary) -> Self {
        match value {
            CliChunkBoundary::Token => Self::Token,
            CliChunkBoundary::Line => Self::Line,
            CliChunkBoundary::Paragraph => Self::Paragraph,
            CliChunkBoundary::Sentence => Self::Sentence,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, ValueEnum)]
enum CliSpecialTokens {
    #[default]
    Default,
    OrdinaryOnly,
    AllowAll,
}

impl From<CliSpecialTokens> for tocolo::SpecialTokens {
    fn from(value: CliSpecialTokens) -> Self {
        match value {
            CliSpecialTokens::Default => Self::Default,
            CliSpecialTokens::OrdinaryOnly => Self::OrdinaryOnly,
            CliSpecialTokens::AllowAll => Self::AllowAll,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, ValueEnum)]
enum CliTrimStrategy {
    #[default]
    DropOldest,
    KeepFirstAndLast,
}

impl From<CliTrimStrategy> for TrimStrategy {
    fn from(value: CliTrimStrategy) -> Self {
        match value {
            CliTrimStrategy::DropOldest => Self::DropOldest,
            CliTrimStrategy::KeepFirstAndLast => Self::KeepFirstAndLast,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, ValueEnum)]
enum CliDetail {
    #[default]
    Auto,
    Low,
    Medium,
    High,
    Original,
}

impl From<CliDetail> for Detail {
    fn from(value: CliDetail) -> Self {
        match value {
            CliDetail::Auto => Self::Auto,
            CliDetail::Low => Self::Low,
            CliDetail::Medium => Self::Medium,
            CliDetail::High => Self::High,
            CliDetail::Original => Self::Original,
        }
    }
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum CliAudioDirection {
    Input,
    Output,
}

impl From<CliAudioDirection> for AudioDirection {
    fn from(value: CliAudioDirection) -> Self {
        match value {
            CliAudioDirection::Input => Self::Input,
            CliAudioDirection::Output => Self::Output,
        }
    }
}

#[derive(Parser)]
#[command(version, about)]
struct Cli {
    /// Directory containing verified SHA-256 tokenizer artifacts (or set TOCOLO_CACHE; defaults to OS cache dir).
    #[arg(long, global = true)]
    cache: Option<PathBuf>,
    /// Require an exact tokenizer rather than falling back to an estimate.
    #[arg(long, global = true)]
    exact_text: bool,
    /// Print bare scalar output (token count, USD string, boolean, or text) for shell pipelines.
    #[arg(short = 'q', long, global = true)]
    raw: bool,
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// List model IDs, tokenizer capabilities, and media rules as JSON.
    Models,
    /// Show resolved catalog metadata, limits, artifact info, and bundled pricing for one model.
    Info { model: String },
    /// Inspect or provision an artifact in the cache directory (--cache, TOCOLO_CACHE, or OS default).
    Cache {
        #[command(subcommand)]
        action: cache_cli::CacheCommand,
    },
    /// Count an OpenAI Chat Completions request supplied as JSON on stdin or --file.
    Chat {
        model: String,
        #[arg(long)]
        file: Option<PathBuf>,
    },
    /// Count an OpenAI Responses API payload supplied as JSON on stdin or --file.
    Responses {
        model: String,
        #[arg(long)]
        file: Option<PathBuf>,
        /// Caller-supplied prior server-side token count when payload uses previous_response_id, conversation, or prompt.
        #[arg(long)]
        prior_tokens: Option<u64>,
    },
    /// Count a canonical Tocolo structured request supplied as JSON on stdin or --file.
    Request {
        model: String,
        #[arg(long)]
        file: Option<PathBuf>,
    },
    /// Profile tokens and cost by section for canonical, OpenAI Chat or Responses, Anthropic Messages, Gemini, or single-string embedding JSON.
    Profile {
        model: String,
        #[arg(long)]
        file: Option<PathBuf>,
        #[arg(long)]
        price_sheet: Option<PathBuf>,
        /// Print a formatted Markdown breakdown table instead of JSON.
        #[arg(long, conflicts_with = "raw")]
        table: bool,
    },
    /// Count tokens across a directory recursively while respecting `.gitignore`, `.lexcountignore` and `.tocoloignore`.
    CountDir {
        model: String,
        /// Directory to scan (defaults to current working directory).
        #[arg(default_value = ".")]
        dir: PathBuf,
        /// Skip all directory ignore rules.
        #[arg(long)]
        no_ignore: bool,
        /// Include hidden files and directories (except `.git`).
        #[arg(long)]
        hidden: bool,
        /// Comma-separated file extensions to include (e.g., rs,py,ts,md).
        #[arg(long)]
        ext: Option<String>,
        /// Additional gitignore-style glob patterns to exclude (repeatable).
        #[arg(long = "exclude")]
        excludes: Vec<String>,
        /// Skip files larger than this byte size (default 16 MiB exact, unlimited with `--sampled`).
        #[arg(long)]
        max_file_bytes: Option<u64>,
        /// Number of top files to include in the report (0 = all).
        #[arg(long, default_value_t = 20)]
        top: usize,
        /// Optional token budget; exits non-zero when total tokens exceed budget.
        #[arg(long)]
        budget: Option<u64>,
        #[arg(long)]
        price_sheet: Option<PathBuf>,
        /// Print a formatted Markdown summary and file table instead of JSON.
        #[arg(long, conflicts_with = "raw")]
        table: bool,
        /// Sample windows of large files to reduce the amount of text counted.
        #[arg(long)]
        sampled: bool,
        /// Target relative half-width of the nominal 95% sampling interval (0.01 = 1%).
        #[arg(long, default_value_t = 0.01)]
        max_error: f64,
        /// Allow statistical `--budget` evaluation when `--sampled` is active instead of escalating to full counts.
        #[arg(long)]
        provisional_budget: bool,
    },
    /// Trim a canonical Tocolo structured request on stdin or --file to fit within a token budget.
    TrimRequest {
        model: String,
        #[arg(long)]
        file: Option<PathBuf>,
        /// Total token budget. The default observes both context and processed input limits.
        #[arg(long)]
        max_tokens: Option<u64>,
        /// Tokens reserved for model output.
        #[arg(long, default_value_t = 0)]
        reserved_output: u64,
        #[arg(long, value_enum, default_value = "drop-oldest")]
        strategy: CliTrimStrategy,
        /// Allow splitting assistant tool_calls from their following tool replies.
        #[arg(long)]
        allow_split_tool_pairs: bool,
        /// Truncate the final message if dropping older history is still over budget.
        #[arg(long)]
        truncate_last: bool,
    },
    /// Estimate total tokens and Batch API cost for a JSONL file of requests offline.
    BatchJsonl {
        model: String,
        file: PathBuf,
        #[arg(long)]
        price_sheet: Option<PathBuf>,
        /// Use standard pricing instead of Batch API rates/discounts.
        #[arg(long)]
        standard_pricing: bool,
        /// Estimated output tokens per item to include in cost projection.
        #[arg(long, default_value_t = 0)]
        output_tokens_per_item: u64,
        /// Strip per-row `"model"` fields when simulating migration to a different target model.
        #[arg(long)]
        override_model: bool,
        /// Record malformed or unsupported rows in `errors` and continue processing remaining lines.
        #[arg(long)]
        continue_on_error: bool,
    },
    /// Compare token counts, context fit, and estimated cost across comma-separated models.
    Compare {
        /// Comma-separated model IDs (e.g., gpt-4o,claude-sonnet-4-6,gemini-2.5-pro).
        models: String,
        /// Optional inline text; omit to read from --file or stdin.
        #[arg(conflicts_with = "file")]
        text: Option<String>,
        #[arg(long, conflicts_with = "text")]
        file: Option<PathBuf>,
        #[arg(long, default_value_t = 0)]
        output_tokens: u64,
        #[arg(long)]
        price_sheet: Option<PathBuf>,
        /// Print a formatted Markdown comparison table instead of JSON.
        #[arg(long, conflicts_with = "raw")]
        table: bool,
        /// Sort results by ascending estimated cost (fitting models first).
        #[arg(long)]
        sort_cost: bool,
        /// Filter out models whose context window cannot fit input + output tokens.
        #[arg(long)]
        only_fitting: bool,
    },
    /// Estimate a measured Anthropic Messages payload supplied as JSON on stdin or --file.
    AnthropicMessages {
        model: String,
        #[arg(long)]
        file: Option<PathBuf>,
    },
    /// Count a Gemini generateContent request or a single embedContent input.
    GeminiRequest {
        model: String,
        #[arg(long)]
        file: Option<PathBuf>,
        /// Caller-supplied cached context token count when payload references cachedContent.
        #[arg(long)]
        cached_tokens: Option<u64>,
    },
    /// Count a JSON array of strings on stdin or --file.
    TextBatch {
        model: String,
        /// Treat the array as successive revisions of one raw document.
        #[arg(long)]
        recount: bool,
        #[arg(long)]
        file: Option<PathBuf>,
    },
    /// Check whether UTF-8 text fits within a token budget. Omit text to read --file or stdin.
    Fits {
        model: String,
        #[arg(conflicts_with = "file")]
        text: Option<String>,
        #[arg(long, conflicts_with = "text")]
        file: Option<PathBuf>,
        #[arg(long)]
        budget: u64,
    },
    /// Return a UTF-8 prefix that fits the token budget.
    Truncate {
        model: String,
        #[arg(conflicts_with = "file")]
        text: Option<String>,
        #[arg(long, conflicts_with = "text")]
        file: Option<PathBuf>,
        #[arg(long)]
        budget: u64,
    },
    /// Split UTF-8 text into budget-bounded chunks with optional overlap and semantic boundaries.
    Chunk {
        model: String,
        #[arg(conflicts_with = "file")]
        text: Option<String>,
        #[arg(long, conflicts_with = "text")]
        file: Option<PathBuf>,
        #[arg(long)]
        max_tokens: u64,
        #[arg(long, default_value_t = 0)]
        overlap: u64,
        #[arg(long, value_enum, default_value = "token")]
        boundary: CliChunkBoundary,
    },
    /// Check a known context window and output reservation.
    Context {
        model: String,
        input_tokens: u64,
        reserved_output: u64,
    },
    /// Price disjoint token usage from flags (--input/--output/...) or JSON on stdin / --file.
    Cost {
        model: String,
        #[arg(long)]
        file: Option<PathBuf>,
        #[arg(long)]
        price_sheet: Option<PathBuf>,
        /// JSON local tariff or explicit USD exchange quote.
        #[arg(long, conflicts_with = "price_sheet")]
        currency_pricing: Option<PathBuf>,
        #[arg(long)]
        input: Option<u64>,
        #[arg(long)]
        output: Option<u64>,
        #[arg(long)]
        cache_read: Option<u64>,
        #[arg(long)]
        cache_write: Option<u64>,
        #[arg(long)]
        input_audio: Option<u64>,
        #[arg(long)]
        output_audio: Option<u64>,
        #[arg(long)]
        reasoning: Option<u64>,
        #[arg(long)]
        batch: bool,
    },
    /// Count raw UTF-8. Omit text to read --file or stdin exactly, including newlines.
    Text {
        model: String,
        #[arg(conflicts_with = "file")]
        text: Option<String>,
        #[arg(long, conflicts_with = "text")]
        file: Option<PathBuf>,
        /// Special-token handling (`default`, `ordinary-only`, or `allow-all`).
        #[arg(long, value_enum, default_value = "default")]
        special: CliSpecialTokens,
    },
    /// Estimate tokens from sampled windows. Small inputs are counted in full.
    Estimate {
        model: String,
        #[arg(conflicts_with = "file")]
        text: Option<String>,
        /// Read UTF-8 text from a file instead of inline text or stdin.
        #[arg(long, conflicts_with = "text")]
        file: Option<PathBuf>,
        /// Target relative half-width of the nominal 95% sampling interval (0.01 = 1%).
        #[arg(long, default_value_t = 0.01)]
        max_error: f64,
        /// Sample window size in UTF-8 bytes (default `1024`).
        #[arg(long, default_value_t = 1024)]
        window_bytes: usize,
        /// Minimum strata to evaluate before early stopping (default `32`, clamped to `--max-strata`).
        #[arg(long)]
        min_strata: Option<usize>,
        /// Maximum strata to evaluate before stopping (default `1024`).
        #[arg(long, default_value_t = 1024)]
        max_strata: usize,
        /// Maximum fraction of document bytes to sample before counting the full input.
        #[arg(long, default_value_t = 0.25)]
        max_sample_fraction: f64,
    },
    /// Return UTF-8 `[start, end]` byte spans for every token. Omit text to read --file or stdin.
    TokenSpans {
        model: String,
        #[arg(conflicts_with = "file")]
        text: Option<String>,
        #[arg(long, conflicts_with = "text")]
        file: Option<PathBuf>,
    },
    /// Count a complete default single-user text prompt. Omit text to read --file or stdin.
    UserMessage {
        model: String,
        #[arg(conflicts_with = "file")]
        text: Option<String>,
        #[arg(long, conflicts_with = "text")]
        file: Option<PathBuf>,
    },
    /// Count a query and one document with a reranker's default formatting.
    /// Omit the document to read --file or stdin. No scoring or truncation.
    RerankPair {
        model: String,
        query: String,
        #[arg(conflicts_with = "file")]
        document: Option<String>,
        #[arg(long)]
        file: Option<PathBuf>,
    },
    /// Count a speech synthesis request with a preset voice. Omit text to read --file or stdin.
    SpeechRequest {
        model: String,
        voice: String,
        #[arg(conflicts_with = "file")]
        text: Option<String>,
        #[arg(long, conflicts_with = "text")]
        file: Option<PathBuf>,
    },
    /// Read dimensions from an image header.
    Image {
        model: String,
        file: PathBuf,
        #[arg(long, value_enum, default_value = "auto")]
        detail: CliDetail,
    },
    /// Calculate image tokens from dimensions directly.
    Dimensions {
        model: String,
        width: u32,
        height: u32,
        #[arg(long, value_enum, default_value = "auto")]
        detail: CliDetail,
    },
    /// Count audio from PCM sample frames and sample rate.
    Audio {
        model: String,
        frames: u64,
        sample_rate: u32,
        #[arg(value_enum)]
        direction: CliAudioDirection,
        #[arg(long)]
        allow_resample: bool,
    },
    /// Count audio from a WAV, FLAC, OGG/Opus, or MP3 file header.
    AudioFile {
        model: String,
        file: PathBuf,
        #[arg(value_enum)]
        direction: CliAudioDirection,
        #[arg(long)]
        allow_resample: bool,
    },
    /// Estimate video input tokens from duration, optional FPS, and optional frame dimensions.
    Video {
        model: String,
        duration_ms: u64,
        #[arg(long)]
        fps: Option<f64>,
        #[arg(long)]
        width: Option<u32>,
        #[arg(long)]
        height: Option<u32>,
        #[arg(long, value_enum, default_value = "auto")]
        detail: CliDetail,
    },
    /// Count audio from a WAV file.
    Wav {
        model: String,
        file: PathBuf,
        #[arg(value_enum)]
        direction: CliAudioDirection,
    },
    /// Estimate a native PDF input using the model’s default processing rule.
    Pdf { model: String, file: PathBuf },
}

fn default_cache_dir() -> Option<PathBuf> {
    cache_root().map(|path| path.join("tocolo"))
}

// Reading a previously provisioned cache should still work after an upgrade.
// Mutating cache commands always use Tocolo's directory unless explicitly set.
fn existing_cache_dir() -> Option<PathBuf> {
    let root = cache_root()?;
    let current = root.join("tocolo");
    if current.try_exists().ok()? {
        return current.is_dir().then_some(current);
    }
    let legacy = root.join("lexcount");
    legacy.is_dir().then_some(legacy)
}

fn cache_root() -> Option<PathBuf> {
    if let Some(xdg) = std::env::var_os("XDG_CACHE_HOME")
        && !xdg.is_empty()
    {
        return Some(PathBuf::from(xdg));
    }
    #[cfg(target_os = "macos")]
    if let Some(home) = std::env::var_os("HOME")
        && !home.is_empty()
    {
        return Some(PathBuf::from(home).join("Library").join("Caches"));
    }
    #[cfg(windows)]
    {
        if let Some(local) = std::env::var_os("LOCALAPPDATA")
            && !local.is_empty()
        {
            return Some(PathBuf::from(local));
        }
        if let Some(profile) = std::env::var_os("USERPROFILE")
            && !profile.is_empty()
        {
            return Some(PathBuf::from(profile).join("AppData").join("Local"));
        }
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    if let Some(home) = std::env::var_os("HOME")
        && !home.is_empty()
    {
        return Some(PathBuf::from(home).join(".cache"));
    }
    None
}

/// Escape ASCII C0, DEL, 8-bit C1, and Unicode BiDi override controls to prevent terminal
/// escape-sequence injection (CSI/OSC/spoofing) from untrusted filenames, labels, or error text.
pub(crate) fn sanitize_terminal_text(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        let code = ch as u32;
        let unsafe_ctrl = (code < 0x20 && ch != '\t')
            || code == 0x7f
            || (0x80..=0x9f).contains(&code)
            || matches!(
                code,
                0x061C | 0x200E | 0x200F | 0x202A..=0x202E | 0x2066..=0x2069
            );
        if unsafe_ctrl {
            out.push_str(&format!("\\u{{{:04X}}}", code));
        } else {
            out.push(ch);
        }
    }
    out
}

fn read_json_input<T: serde::de::DeserializeOwned>(
    file: Option<PathBuf>,
) -> Result<T, Box<dyn std::error::Error>> {
    match file {
        Some(path) => Ok(serde_json::from_reader(io::BufReader::new(
            file_input::input(&path)?,
        ))?),
        None => Ok(serde_json::from_reader(io::stdin().lock())?),
    }
}

fn input_text_or_file(text: Option<String>, file: Option<PathBuf>) -> io::Result<String> {
    match (text, file) {
        (Some(t), _) => Ok(t),
        (None, Some(path)) => io::read_to_string(file_input::input(&path)?),
        (None, None) => {
            let mut buf = String::new();
            io::stdin().read_to_string(&mut buf)?;
            Ok(buf)
        }
    }
}

fn print_raw_or_json(value: &Value, raw: bool) -> Result<(), Box<dyn std::error::Error>> {
    if raw {
        if let Some(n) = value
            .get("tokens")
            .or_else(|| value.get("total"))
            .or_else(|| value.get("total_tokens"))
            .or_else(|| value.get("total_input_tokens"))
            .or_else(|| value.get("count").and_then(|c| c.get("total")))
            .and_then(|v| v.as_u64())
        {
            println!("{n}");
            return Ok(());
        }
        if let Some(s) = value
            .get("total_usd")
            .or_else(|| value.get("total"))
            .and_then(|v| v.as_str())
        {
            println!("{s}");
            return Ok(());
        }
        if let Some(fits) = value.get("fits") {
            if let Some(b) = fits.as_bool() {
                println!("{b}");
                return Ok(());
            }
            if fits.is_null() {
                println!("unknown");
                return Ok(());
            }
        }
        if let Some(b) = value.get("verified").and_then(|v| v.as_bool()) {
            println!("{b}");
            return Ok(());
        }
        if let Some(s) = value.get("text").and_then(|v| v.as_str()) {
            print!("{s}");
            return Ok(());
        }
        if let Some(s) = value.as_str() {
            print!("{s}");
            return Ok(());
        }
        if let Some(b) = value.as_bool() {
            println!("{b}");
            return Ok(());
        }
    }
    println!("{}", serde_json::to_string(value)?);
    Ok(())
}

fn main() -> std::process::ExitCode {
    use std::io::IsTerminal;
    match run() {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(e) => {
            let msg = e.to_string();
            if io::stderr().is_terminal() {
                eprintln!("{}", sanitize_terminal_text(&msg));
            } else {
                eprintln!("{msg}");
            }
            std::process::ExitCode::FAILURE
        }
    }
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let cli = Cli::parse();
    let explicit_cache = cli
        .cache
        .clone()
        .filter(|p| !p.as_os_str().is_empty())
        .or_else(|| {
            ["TOCOLO_CACHE", "LEXCOUNT_CACHE"]
                .into_iter()
                .filter_map(std::env::var_os)
                .find(|v| !v.is_empty())
                .map(PathBuf::from)
        });
    let count_cache = explicit_cache.clone().or_else(existing_cache_dir);
    let prepare = |id: &str| {
        Counter::new(
            id,
            Options {
                cache: count_cache.as_deref(),
                exact_text: cli.exact_text,
            },
        )
    };
    let result = match cli.command {
        Command::Info { model } => {
            let (m, capabilities) =
                tocolo::model_info(&model).ok_or(tocolo::Error::UnknownModel(model))?;
            let mut val = serde_json::to_value(m)?;
            if let Some(obj) = val.as_object_mut() {
                obj.insert("capabilities".into(), serde_json::to_value(capabilities)?);
                if let Some(repo) = m.artifact.as_deref()
                    && let Some(pin) = tocolo::artifact(repo)
                {
                    obj.insert("artifact_info".into(), serde_json::to_value(pin)?);
                }
                if let Some(rates) = tocolo::PriceSheet::bundled().models.get(&m.id) {
                    obj.insert("pricing".into(), serde_json::to_value(rates)?);
                }
            }
            val
        }
        Command::GeminiRequest {
            model,
            file,
            cached_tokens,
        } => {
            let counter = prepare(&model)?;
            let req = read_json_input(file)?;
            let count = match cached_tokens {
                Some(cached) => counter.gemini_request_detailed_with_cached(&req, cached)?,
                None => counter.gemini_request_detailed(&req)?,
            };
            serde_json::to_value(count)?
        }
        Command::AnthropicMessages { model, file } => serde_json::to_value(
            prepare(&model)?.anthropic_messages_detailed(&read_json_input(file)?)?,
        )?,
        Command::Chat { model, file } => {
            serde_json::to_value(prepare(&model)?.chat_detailed(&read_json_input(file)?)?)?
        }
        Command::Responses {
            model,
            file,
            prior_tokens,
        } => {
            let counter = prepare(&model)?;
            let req = read_json_input(file)?;
            let count = match prior_tokens {
                Some(prior) => counter.openai_responses_with_prior(&req, prior)?,
                None => counter.openai_responses(&req)?,
            };
            serde_json::to_value(count)?
        }
        Command::Request { model, file } => {
            serde_json::to_value(prepare(&model)?.count_request(&read_json_input(file)?)?)?
        }
        Command::Profile {
            model,
            file,
            price_sheet,
            table,
        } => {
            let counter = prepare(&model)?;
            let custom_sheet = price_sheet.map(PriceSheet::from_file).transpose()?;
            let raw_val: Value = read_json_input(file)?;
            let profile = profile_payload(&counter, raw_val, custom_sheet.as_ref())?;
            if table {
                print_profile_table(&profile);
                return Ok(());
            }
            serde_json::to_value(profile)?
        }
        Command::CountDir {
            model,
            dir,
            no_ignore,
            hidden,
            ext,
            excludes,
            max_file_bytes,
            top,
            budget,
            price_sheet,
            table,
            sampled,
            max_error,
            provisional_budget,
        } => {
            let counter = prepare(&model)?;
            if !max_error.is_finite() || max_error <= 0.0 || max_error >= 1.0 {
                return Err(
                    "--max-error must be a finite fraction strictly between 0.0 and 1.0".into(),
                );
            }
            let custom_sheet = price_sheet.map(PriceSheet::from_file).transpose()?;
            let extensions: Option<Vec<String>> = match ext {
                Some(csv) => {
                    let parsed: Vec<String> = csv
                        .split(',')
                        .map(|s| s.trim().trim_start_matches('.').to_ascii_lowercase())
                        .filter(|s| !s.is_empty())
                        .collect();
                    if parsed.is_empty() {
                        return Err(
                            "invalid --ext filter: expected at least one file extension".into()
                        );
                    }
                    Some(parsed)
                }
                None => None,
            };
            let effective_max_file_bytes =
                max_file_bytes.unwrap_or(if sampled { u64::MAX } else { 16 * 1024 * 1024 });
            let report = dir_cli::run_count_dir(
                &counter,
                &dir_cli::CountDirOptions {
                    root: &dir,
                    respect_ignore: !no_ignore,
                    include_hidden: hidden,
                    extensions: extensions.as_deref(),
                    excludes: &excludes,
                    max_file_bytes: effective_max_file_bytes,
                    top,
                    budget,
                    provisional_budget,
                    price_sheet: custom_sheet.as_ref(),
                    sampled: sampled.then_some(tocolo::SampleOptions {
                        max_relative_error: max_error,
                        ..Default::default()
                    }),
                },
            )?;
            let exceeded = report.budget_fits == Some(false);
            let unproven = budget.is_some() && report.budget_fits.is_none();
            if table {
                dir_cli::print_count_dir_table(&report);
            } else if cli.raw {
                println!("{}", report.total_tokens);
            } else {
                println!("{}", serde_json::to_string(&report)?);
            }
            if exceeded {
                return Err(format!(
                    "directory token count {} exceeds budget {}",
                    report.total_tokens,
                    budget.unwrap_or(0)
                )
                .into());
            }
            if unproven {
                return Err(format!(
                    "directory token budget {} could not be proven from sampled files (estimated {}); pass --provisional-budget to allow a statistical verdict",
                    budget.unwrap_or(0),
                    report.total_tokens
                )
                .into());
            }
            return Ok(());
        }
        Command::TrimRequest {
            model,
            file,
            max_tokens,
            reserved_output,
            strategy,
            allow_split_tool_pairs,
            truncate_last,
        } => {
            let counter = prepare(&model)?;
            let budget = max_tokens
                .or_else(|| default_trim_budget(counter.request_limits(), reserved_output))
                .ok_or_else(|| {
                    tocolo::Error::Invalid(
                        "--max-tokens is required when model context_window is unknown".into(),
                    )
                })?;
            let req: tocolo::Request = read_json_input(file)?;
            serde_json::to_value(counter.trim_request(
                &req,
                TrimOptions {
                    max_tokens: budget,
                    reserved_output,
                    strategy: strategy.into(),
                    preserve_tool_pairs: !allow_split_tool_pairs,
                    truncate_last,
                },
            )?)?
        }
        Command::BatchJsonl {
            model,
            file,
            price_sheet,
            standard_pricing,
            output_tokens_per_item,
            override_model,
            continue_on_error,
        } => {
            let counter = prepare(&model)?;
            let custom_sheet = price_sheet.map(PriceSheet::from_file).transpose()?;
            run_batch_jsonl(
                &counter,
                &file,
                custom_sheet.as_ref(),
                !standard_pricing,
                output_tokens_per_item,
                override_model,
                continue_on_error,
            )?
        }
        Command::Compare {
            models: model_csv,
            text,
            file,
            output_tokens,
            price_sheet,
            table,
            sort_cost,
            only_fitting,
        } => {
            let custom_sheet = price_sheet.map(PriceSheet::from_file).transpose()?;
            let counters: Vec<Counter> = model_csv
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(&prepare)
                .collect::<Result<_, _>>()?;
            if counters.is_empty() {
                return Err("at least one model ID is required".into());
            }
            let content = input_text_or_file(text, file)?;
            let rows = tocolo::compare_text(
                &counters,
                &content,
                tocolo::CompareOptions {
                    output_tokens,
                    price_sheet: custom_sheet.as_ref(),
                    only_fitting,
                    sort_by_cost: sort_cost,
                    ..Default::default()
                },
            )?;
            if table {
                print_compare_table(&rows);
                return Ok(());
            }
            serde_json::to_value(rows)?
        }
        Command::TextBatch {
            model,
            file,
            recount,
        } => {
            let counter = prepare(&model)?;
            let values: Vec<String> = read_json_input(file)?;
            let counts = if recount {
                values
                    .iter()
                    .map(|s| counter.recount(s).map(|c| c.tokens))
                    .collect::<Result<Vec<_>, _>>()?
            } else {
                counter.text_batch(&values)?
            };
            if cli.raw {
                for count in &counts {
                    println!("{count}");
                }
                return Ok(());
            }
            serde_json::to_value(counts)?
        }
        Command::Fits {
            model,
            text,
            file,
            budget,
        } => {
            let counter = prepare(&model)?;
            let content = input_text_or_file(text, file)?;
            let fits = counter.fits(&content, budget)?;
            serde_json::json!({
                "model": counter.model().id,
                "budget": budget,
                "fits": fits,
            })
        }
        Command::Truncate {
            model,
            text,
            file,
            budget,
        } => {
            let counter = prepare(&model)?;
            let content = input_text_or_file(text, file)?;
            let truncated = counter.truncate(&content, budget)?;
            serde_json::json!({
                "model": counter.model().id,
                "budget": budget,
                "text": truncated,
            })
        }
        Command::Chunk {
            model,
            text,
            file,
            max_tokens,
            overlap,
            boundary,
        } => {
            let counter = prepare(&model)?;
            let content = input_text_or_file(text, file)?;
            let chunks = counter.chunk_with(
                &content,
                ChunkOptions {
                    max_tokens,
                    overlap_tokens: overlap,
                    boundary: boundary.into(),
                },
            )?;
            serde_json::to_value(chunks)?
        }
        Command::Context {
            model,
            input_tokens,
            reserved_output,
        } => {
            let info = tocolo::model(&model).ok_or(tocolo::Error::UnknownModel(model))?;
            serde_json::to_value(
                info.limits
                    .unwrap_or_default()
                    .check(input_tokens, reserved_output)?,
            )?
        }
        Command::Cost {
            model,
            file,
            price_sheet,
            currency_pricing,
            input,
            output,
            cache_read,
            cache_write,
            input_audio,
            output_audio,
            reasoning,
            batch,
        } => {
            let sheet = price_sheet.map(PriceSheet::from_file).transpose()?;
            let has_flags = input.is_some()
                || output.is_some()
                || cache_read.is_some()
                || cache_write.is_some()
                || input_audio.is_some()
                || output_audio.is_some()
                || reasoning.is_some();
            let mut usage: Usage = if has_flags {
                if file.is_some() {
                    return Err(
                        "cannot combine --file with scalar usage flags (--input/--output/...)"
                            .into(),
                    );
                }
                Usage {
                    input: input.unwrap_or(0),
                    output: output.unwrap_or(0),
                    cache_read: cache_read.unwrap_or(0),
                    cache_write: cache_write.unwrap_or(0),
                    input_audio: input_audio.unwrap_or(0),
                    output_audio: output_audio.unwrap_or(0),
                    reasoning: reasoning.unwrap_or(0),
                    batch,
                }
            } else {
                read_json_input(file)?
            };
            if batch {
                usage.batch = true;
            }
            if let Some(path) = currency_pricing {
                let pricing: tocolo::CurrencyPricing = read_json_input(Some(path))?;
                serde_json::to_value(pricing.estimate(&model, &usage)?)?
            } else {
                serde_json::to_value(
                    sheet
                        .as_ref()
                        .unwrap_or_else(|| tocolo::PriceSheet::bundled())
                        .estimate(&model, &usage)?,
                )?
            }
        }
        Command::Cache { action } => {
            let cache_dir = explicit_cache
                .or_else(default_cache_dir)
                .ok_or("--cache DIRECTORY or TOCOLO_CACHE is required")?;
            let is_verify = matches!(action, cache_cli::CacheCommand::Verify);
            let val = cache_cli::run(action, &cache_dir)?;
            if is_verify {
                let corrupt_count = val["corrupt_count"].as_u64().unwrap_or(0);
                print_raw_or_json(&val, cli.raw)?;
                if corrupt_count > 0 {
                    return Err(format!(
                        "cache verification failed: {corrupt_count} corrupt artifact(s) in {}",
                        cache_dir.display()
                    )
                    .into());
                }
                return Ok(());
            }
            val
        }
        Command::Models => serde_json::to_value(models())?,
        Command::Text {
            model,
            text,
            file,
            special,
        } => {
            let counter = prepare(&model)?;
            let input = input_text_or_file(text, file)?;
            let special: tocolo::SpecialTokens = special.into();
            let res = if special == tocolo::SpecialTokens::Default {
                counter.text(&input)?
            } else {
                counter.text_with_special(&input, special)?
            };
            serde_json::to_value(res)?
        }
        Command::Estimate {
            model,
            text,
            file,
            max_error,
            window_bytes,
            min_strata,
            max_strata,
            max_sample_fraction,
        } => {
            let counter = prepare(&model)?;
            if max_strata == 0 {
                return Err("--max-strata must be at least 1".into());
            }
            let default_opts = tocolo::SampleOptions::default();
            let effective_min = match min_strata {
                Some(m) if m > max_strata => {
                    return Err(format!(
                        "--min-strata ({m}) cannot exceed --max-strata ({max_strata})"
                    )
                    .into());
                }
                Some(m) => m,
                None => default_opts.min_strata.min(max_strata),
            };
            let opts = tocolo::SampleOptions {
                max_relative_error: max_error,
                window_bytes,
                min_strata: effective_min,
                max_strata,
                max_sample_fraction,
            };
            let res = match file {
                Some(path) => counter.estimate_file_sampled(&path, opts)?,
                None => counter.estimate_sampled(&input_text_or_file(text, None)?, opts)?,
            };
            serde_json::to_value(res)?
        }
        Command::TokenSpans { model, text, file } => {
            let spans: Vec<[usize; 2]> = prepare(&model)?
                .token_spans(&input_text_or_file(text, file)?)?
                .into_iter()
                .map(|r| [r.start, r.end])
                .collect();
            println!("{}", serde_json::to_string(&spans)?);
            return Ok(());
        }
        Command::RerankPair {
            model,
            query,
            document,
            file,
        } => serde_json::to_value(
            prepare(&model)?.rerank_pair(&query, &input_text_or_file(document, file)?)?,
        )?,
        Command::SpeechRequest {
            model,
            voice,
            text,
            file,
        } => serde_json::to_value(
            prepare(&model)?.speech_request(&input_text_or_file(text, file)?, &voice)?,
        )?,
        Command::UserMessage { model, text, file } => {
            serde_json::to_value(prepare(&model)?.user_message(&input_text_or_file(text, file)?)?)?
        }
        Command::Image {
            model,
            file,
            detail,
        } => serde_json::to_value(prepare(&model)?.image_file(file, detail.into())?)?,
        Command::Dimensions {
            model,
            width,
            height,
            detail,
        } => serde_json::to_value(prepare(&model)?.image(width, height, detail.into())?)?,
        Command::Audio {
            model,
            frames,
            sample_rate,
            direction,
            allow_resample,
        } => serde_json::to_value(prepare(&model)?.audio_resampled(
            frames,
            sample_rate,
            direction.into(),
            allow_resample,
        )?)?,
        Command::AudioFile {
            model,
            file,
            direction,
            allow_resample,
        } => serde_json::to_value(prepare(&model)?.audio_file(
            file,
            direction.into(),
            allow_resample,
        )?)?,
        Command::Video {
            model,
            duration_ms,
            fps,
            width,
            height,
            detail,
        } => serde_json::to_value(prepare(&model)?.video(
            duration_ms,
            fps,
            width,
            height,
            detail.into(),
        )?)?,
        Command::Wav {
            model,
            file,
            direction,
        } => serde_json::to_value(prepare(&model)?.wav_file(file, direction.into())?)?,
        Command::Pdf { model, file } => serde_json::to_value(prepare(&model)?.pdf_file(file)?)?,
    };
    print_raw_or_json(&result, cli.raw)
}

fn has_anthropic_specific_markers(value: &Value) -> bool {
    if value
        .get("tools")
        .and_then(|v| v.as_array())
        .is_some_and(|arr| {
            arr.iter().any(|t| {
                t.get("input_schema").is_some()
                    || t.get("defer_loading").is_some()
                    || t.get("input_examples").is_some()
                    || (t.get("type").is_some() && t.get("function").is_none())
            })
        })
    {
        return true;
    }
    if value.get("system").is_some_and(|s| s.is_string())
        || !value["thread"].is_null()
        || !value["context_management"].is_null()
        || !value["mcp_servers"].is_null()
        || !value["output_config"].is_null()
        || !value["output_format"].is_null()
        || !value["cache_control"].is_null()
        || !value["betas"].is_null()
        || !value["anthropic_beta"].is_null()
    {
        return true;
    }
    let has_anthropic_block = |parts: &[Value]| {
        parts.iter().any(|p| {
            p.get("cache_control").is_some_and(|v| v.is_object())
                || p.get("citations").is_some_and(|v| !v.is_null())
                || matches!(
                    p.get("type").and_then(|t| t.as_str()),
                    Some(
                        "tool_use"
                            | "tool_result"
                            | "thinking"
                            | "redacted_thinking"
                            | "image"
                            | "document"
                    )
                )
        })
    };
    if value
        .get("system")
        .and_then(|s| s.as_array())
        .is_some_and(|parts| has_anthropic_block(parts))
    {
        return true;
    }
    if value
        .get("messages")
        .and_then(|v| v.as_array())
        .is_some_and(|msgs| {
            msgs.iter().any(|m| {
                m.get("content")
                    .and_then(|c| c.as_array())
                    .is_some_and(|parts| has_anthropic_block(parts))
            })
        })
    {
        return true;
    }
    false
}

// Validate before converting to a canonical Request, which has no model
// field. This also covers direct text/token-ID embedding rows in batch files.
fn validate_payload_model(counter: &Counter, value: &Value) -> Result<(), tocolo::Error> {
    let Some(model) = value.get("model").filter(|model| !model.is_null()) else {
        return Ok(());
    };
    let mut id = model
        .as_str()
        .ok_or_else(|| tocolo::Error::Invalid("request model must be a string".into()))?;
    if counter.model().provider == "google" {
        id = id.strip_prefix("models/").unwrap_or(id);
    }
    if !counter.matches_model(id) {
        return Err(tocolo::Error::Invalid(
            "request model differs from counter".into(),
        ));
    }
    Ok(())
}

// Auto-detect a single request family before a permissive provider decoder
// can silently discard the other family's input or system instructions.
fn prepare_auto_payload(counter: &Counter, value: &mut Value) -> Result<bool, tocolo::Error> {
    if let Some(fields) = value.as_object_mut() {
        fields.remove("custom_id");
    }
    let singular = value.get("content").is_some();
    let gemini = singular || value.get("contents").is_some();
    let responses = value.get("input").is_some();
    // Responses also accepts a "text" *object* for output formatting.
    let raw = value["text"].is_string();
    let multiple_inputs = ["messages", "input", "content", "contents"]
        .iter()
        .filter(|key| value.get(**key).is_some())
        .count()
        + usize::from(raw)
        > 1;
    let has = |keys: &[&str]| keys.iter().any(|key| !value[*key].is_null());
    if multiple_inputs
        || (raw || gemini || responses) && has(&["system", "thread"])
        || raw && has(&["tools", "tool_choice"])
        || (raw || gemini || responses) && has(&["response_format", "functions"])
        || !responses && !raw && !value["text"].is_null()
        || !gemini
            && has(&[
                "systemInstruction",
                "system_instruction",
                "cachedContent",
                "cached_content",
                "generationConfig",
                "generation_config",
                "toolConfig",
                "tool_config",
            ])
        || !responses
            && has(&[
                "instructions",
                "previous_response_id",
                "conversation",
                "prompt",
            ])
    {
        return Err(tocolo::Error::Invalid(
            "cannot mix input or context fields from different request formats".into(),
        ));
    }
    if singular && (counter.model().task != "embedding" || counter.model().provider != "google") {
        return Err(tocolo::Error::Invalid(
            "embedContent requires a Google embedding model".into(),
        ));
    }
    if counter.model().task == "embedding" && value.get("contents").is_some() {
        return Err(tocolo::Error::Invalid(
            "use singular content for Gemini embedding inputs".into(),
        ));
    }
    Ok(gemini)
}

// Profile and JSONL validate the model before decoding. Exclude only transport
// metadata when trying the strict canonical decoder. Keep the original value
// intact for provider adapters, including their model-specific framing.
fn parse_canonical(value: &Value) -> Result<Request, serde_json::Error> {
    use serde::Deserialize as _;
    let Some(object) = value.as_object() else {
        return Request::deserialize(value);
    };
    let fields = object
        .iter()
        .filter(|(key, _)| key.as_str() != "model")
        .map(|(key, v)| (key.as_str(), v));
    Request::deserialize(serde::de::value::MapDeserializer::new(fields))
}

// Profile provider inputs before canonicalization can discard framing or warnings.
fn profile_payload(
    counter: &Counter,
    mut value: Value,
    prices: Option<&PriceSheet>,
) -> Result<tocolo::RequestProfile, tocolo::Error> {
    use serde::Deserialize as _;
    validate_payload_model(counter, &value)?;
    if prepare_auto_payload(counter, &mut value)? {
        let req = tocolo::GeminiRequest::deserialize(&value)
            .map_err(|e| tocolo::Error::Invalid(e.to_string()))?;
        return counter.profile_gemini(&req, prices);
    }
    if counter.model().task == "embedding" {
        if let Some(input) = value.get("input") {
            validate_embedding_fields(&value)?;
            let text = input.as_str().ok_or_else(|| {
                tocolo::Error::Invalid(
                    "profile accepts one embedding string; use batch-jsonl for arrays or token IDs"
                        .into(),
                )
            })?;
            return counter.profile_request(&embedding_request(text), prices);
        }
        let req = parse_canonical(&value).map_err(|e| tocolo::Error::Invalid(e.to_string()))?;
        return counter.profile_request(&req, prices);
    }
    if value.get("input").is_some() {
        let req = tocolo::ResponsesRequest::deserialize(&value)
            .map_err(|e| tocolo::Error::Invalid(e.to_string()))?;
        return counter.profile_responses(&req, prices);
    }
    match parse_messages(counter, value, false)? {
        MessagePayload::Canonical(req) => counter.profile_request(&req, prices),
        MessagePayload::Chat(req) => counter.profile_chat(&req, prices),
        MessagePayload::Anthropic(req) => counter.profile_anthropic(&req, prices),
    }
}

enum MessagePayload {
    Canonical(Request),
    Chat(tocolo::ChatRequest),
    Anthropic(tocolo::AnthropicMessages),
}

// A list of text parts can be valid in both formats. OpenAI Chat may join
// adjacent text or frame a prior assistant differently. Keep the previous
// single-user list cue for other providers and leave canonical tools alone.
fn chat_text_lists(counter: &Counter, value: &Value) -> bool {
    if !value["tools"].is_null() && !value["tools"].as_array().is_some_and(Vec::is_empty) {
        return false;
    }
    let Some(messages) = value["messages"].as_array() else {
        return false;
    };
    if matches!(messages.as_slice(), [m] if m["role"] == "user"
        && matches!(m["content"].as_array().map(Vec::as_slice), Some([p]) if p["type"] == "text"))
    {
        return true;
    }
    counter.model().provider == "openai"
        && !messages.is_empty()
        && messages.iter().all(|m| {
            matches!(m["role"].as_str(), Some("user" | "assistant"))
                && m["tool_calls"].as_array().is_none_or(Vec::is_empty)
                && m["content"].as_array().is_some_and(|parts| {
                    !parts.is_empty() && parts.iter().all(|p| p["type"] == "text")
                })
        })
}

// Profile and JSONL must choose the same adapter. Once a provider-specific
// field is present, retrying a permissive parser can silently drop it.
fn parse_messages(
    counter: &Counter,
    value: Value,
    chat_endpoint: bool,
) -> Result<MessagePayload, tocolo::Error> {
    let chat = has_chat_or_canonical_fields(&value);
    let anthropic = has_anthropic_specific_markers(&value)
        || (counter.model().backend == tocolo::Backend::Claude
            && (!value["thinking"].is_null() || !value["tool_choice"].is_null())
            && !chat);
    let explicit_chat = (chat_endpoint || !value["model"].is_null())
        && value["system"].is_null()
        && (chat_text_lists(counter, &value)
            || matches!(
                value["messages"][0]["role"].as_str(),
                Some("system" | "developer")
            ));
    if !anthropic
        && !explicit_chat
        && let Ok(req) = parse_canonical(&value)
        && (!req.messages.is_empty() || req.system.is_some())
    {
        return Ok(MessagePayload::Canonical(req));
    }
    let has_system = !value["system"].is_null();
    if (anthropic || has_system) && chat {
        return Err(tocolo::Error::Invalid(
            "mixed Anthropic and OpenAI message fields".into(),
        ));
    }
    if anthropic || has_system || (counter.model().provider == "anthropic" && !chat) {
        serde_json::from_value(value).map(MessagePayload::Anthropic)
    } else {
        serde_json::from_value(value).map(MessagePayload::Chat)
    }
    .map_err(|e| tocolo::Error::Invalid(e.to_string()))
}

fn validate_embedding_fields(value: &Value) -> Result<(), tocolo::Error> {
    if let Some(key) = value.as_object().and_then(|object| {
        object.keys().find(|key| {
            !matches!(
                key.as_str(),
                "model" | "input" | "encoding_format" | "dimensions" | "user" | "custom_id"
            )
        })
    }) {
        return Err(tocolo::Error::Unsupported(format!(
            "unsupported embedding input field {key:?}"
        )));
    }
    Ok(())
}

fn default_trim_budget(limits: tocolo::ModelLimits, reserved_output: u64) -> Option<u64> {
    let window = limits.context_window?;
    // TrimOptions subtracts the output reservation from this combined budget.
    Some(limits.max_input_tokens.map_or(window, |cap| {
        window.min(cap.saturating_add(reserved_output))
    }))
}

fn embedding_request(text: &str) -> Request {
    Request {
        messages: vec![tocolo::Message::text(tocolo::Role::User, text)],
        ..Default::default()
    }
}

fn count_embedding_input(counter: &Counter, input: &Value) -> Result<u64, tocolo::Error> {
    let invalid = || {
        tocolo::Error::Invalid(
            "expected nonempty embedding text, token IDs, or a homogeneous batch of either".into(),
        )
    };
    // Apply the same processor as profile once per string. Token IDs are final.
    let count_text = |text: &str| {
        if counter.model().task == "embedding" {
            counter
                .count_request(&embedding_request(text))
                .map(|count| count.total)
        } else {
            // An explicit /embeddings envelope can select a raw tokenizer.
            counter.text_tokens(text)
        }
    };
    let token_id = |v: &Value| v.as_u64().is_some_and(|id| u32::try_from(id).is_ok());
    if let Some(text) = input.as_str().filter(|s| !s.is_empty()) {
        return count_text(text);
    }
    let items = input
        .as_array()
        .filter(|a| !a.is_empty())
        .ok_or_else(invalid)?;
    if items.iter().all(token_id) {
        return Ok(items.len() as u64);
    }
    let strings = items[0].is_string();
    items.iter().try_fold(0u64, |total, item| {
        let tokens = if strings {
            let text = item
                .as_str()
                .filter(|s| !s.is_empty())
                .ok_or_else(invalid)?;
            count_text(text)?
        } else {
            let ids = item
                .as_array()
                .filter(|a| !a.is_empty() && a.iter().all(token_id))
                .ok_or_else(invalid)?;
            ids.len() as u64
        };
        total
            .checked_add(tokens)
            .ok_or_else(|| tocolo::Error::Invalid("embedding count exceeds u64".into()))
    })
}

// The target model need not be the source format. In particular, a
// Chat-compatible API can serve a Claude model. Strict canonical parsing
// rejects Chat-only fields, but a permissive Messages parser can lose them.
fn has_chat_or_canonical_fields(payload: &Value) -> bool {
    if !payload["functions"].is_null()
        || !payload["response_format"].is_null()
        || payload["tools"].as_array().is_some_and(|tools| {
            tools
                .iter()
                .any(|t| t.get("function").is_some() || t.get("parameters").is_some())
        })
        || tocolo::ChatRequest::has_chat_only_template_options(payload)
        || matches!(
            payload["tool_choice"].as_str(),
            Some("none" | "auto" | "required")
        )
    {
        return true;
    }
    payload
        .get("messages")
        .and_then(|v| v.as_array())
        .is_some_and(|arr| {
            arr.iter().any(|m| {
                matches!(
                    m.get("role").and_then(|r| r.as_str()),
                    Some("developer" | "tool" | "system" | "function")
                ) || !m["function_call"].is_null()
                    || !m["tool_calls"].is_null()
                    || !m["tool_call_id"].is_null()
                    || !m["name"].is_null()
                    || !m["reasoning_content"].is_null()
                    || !m["reasoning"].is_null()
                    || !m["refusal"].is_null()
                    || !m["audio"].is_null()
                    || m["content"].as_array().is_some_and(|parts| {
                        parts.iter().any(|p| {
                            matches!(
                                p["type"].as_str(),
                                Some("image_url" | "input_audio" | "file" | "refusal")
                            )
                        })
                    })
            })
        })
}

#[derive(Clone, Copy)]
struct JsonlRowCount {
    total: u64,
    audio: u64,
    cached: Option<u64>,
    warned: bool,
}

impl JsonlRowCount {
    fn from_request_count(rc: &tocolo::RequestCount) -> Self {
        Self {
            total: rc.total,
            audio: rc.breakdown.audio,
            cached: rc.cached_input_tokens,
            warned: !rc.warnings.is_empty(),
        }
    }

    fn plain(total: u64) -> Self {
        Self {
            total,
            audio: 0,
            cached: None,
            warned: false,
        }
    }
}

fn count_jsonl_payload(
    counter: &Counter,
    mut value: Value,
    override_model: bool,
) -> Result<JsonlRowCount, tocolo::Error> {
    // Preserve the endpoint before moving the nested body out.
    let url = value["url"].as_str().unwrap_or_default().trim();
    // A full gateway URL is not interchangeable with a direct Batch API
    // endpoint. Require a relative path plus an explicit model alias for
    // gateways instead of inferring routing from an arbitrary hostname.
    if !override_model
        && counter.model().provider == "openai"
        && (url.contains("://") || url.starts_with("//"))
        && !url.starts_with("https://api.openai.com/")
    {
        return Err(tocolo::Error::Unsupported(
            "use a relative batch endpoint path and an explicit gateway model ID".into(),
        ));
    }
    let url = url.split(['?', '#']).next().unwrap_or_default();
    let is_embeddings_row = url.ends_with("/embeddings") || counter.model().task == "embedding";
    let chat_endpoint = url.ends_with("/chat/completions");

    // Support OpenAI (`body`), Anthropic (`params`), and Gemini (`request`) Batch API envelopes
    // by moving the nested object out without deep-cloning large payloads.
    let mut payload = if let Some(obj) = value.as_object_mut() {
        let mut envelopes = ["body", "params", "request"]
            .into_iter()
            .filter(|&k| obj.get(k).is_some_and(|v| !v.is_null()));
        let key = envelopes.next();
        if key.is_some() && (envelopes.next().is_some() || tocolo::request::has_batch_context(obj))
        {
            return Err(tocolo::Error::Invalid(
                "expected one JSONL request body per row".into(),
            ));
        }
        match key.and_then(|k| obj.remove(k)) {
            Some(mut inner) => {
                if !inner.is_object() {
                    return Err(tocolo::Error::Invalid(
                        "expected a JSON object inside the batch envelope".into(),
                    ));
                }
                if !override_model {
                    validate_payload_model(counter, &value)?;
                }
                // Alias resolution checks model identity. The original ID
                // also determines which request framing has direct evidence.
                if let Some(outer) = value.get_mut("model").filter(|v| !v.is_null()) {
                    if inner["model"].is_null() {
                        inner["model"] = outer.take();
                    } else if !override_model
                        && counter.model().provider == "openai"
                        && &inner["model"] != outer
                    {
                        return Err(tocolo::Error::Invalid(
                            "conflicting inner and outer batch model IDs".into(),
                        ));
                    }
                }
                inner
            }
            None => value,
        }
    } else {
        value
    };
    if override_model {
        // A model-bearing Chat body can have the same fields as a canonical
        // request. Preserve that cue when replacing the requested model.
        if let Some(model) = payload.get_mut("model").filter(|v| !v.is_null()) {
            *model = Value::String(counter.model().id.clone());
        }
    } else {
        validate_payload_model(counter, &payload)?;
    }

    let gemini = prepare_auto_payload(counter, &mut payload)?;
    if is_embeddings_row && let Some(input) = payload.get("input") {
        validate_embedding_fields(&payload)?;
        return Ok(JsonlRowCount::plain(count_embedding_input(counter, input)?));
    }

    if let Some(text) = payload.get("text").and_then(|v| v.as_str()) {
        return Ok(JsonlRowCount::plain(counter.text_tokens(text)?));
    }
    if gemini {
        let req: tocolo::GeminiRequest =
            serde_json::from_value(payload).map_err(|e| tocolo::Error::Invalid(e.to_string()))?;
        let rc = counter.count_gemini_for_target(&req)?;
        return Ok(JsonlRowCount::from_request_count(&rc));
    }
    if payload.get("input").is_some() {
        let req: tocolo::ResponsesRequest =
            serde_json::from_value(payload).map_err(|e| tocolo::Error::Invalid(e.to_string()))?;
        return Ok(JsonlRowCount::from_request_count(
            &counter.openai_responses(&req)?,
        ));
    }
    let rc = match parse_messages(counter, payload, chat_endpoint)? {
        MessagePayload::Canonical(req) => counter.count_request(&req)?,
        MessagePayload::Chat(req) => counter.chat_detailed(&req)?,
        MessagePayload::Anthropic(req) => counter.count_anthropic_for_target(&req)?,
    };
    Ok(JsonlRowCount::from_request_count(&rc))
}

fn process_jsonl_line(
    counter: &Counter,
    line_no: u64,
    trimmed: &str,
    override_model: bool,
) -> Result<JsonlRowCount, String> {
    let value: Value =
        serde_json::from_str(trimmed).map_err(|e| format!("line {line_no}: invalid JSON: {e}"))?;
    count_jsonl_payload(counter, value, override_model).map_err(|e| format!("line {line_no}: {e}"))
}

fn read_bounded_line(
    reader: &mut impl io::BufRead,
    buf: &mut Vec<u8>,
    max_bytes: usize,
) -> io::Result<Option<String>> {
    buf.clear();
    let mut total = 0usize;
    loop {
        let avail = reader.fill_buf()?;
        if avail.is_empty() {
            if buf.is_empty() {
                return Ok(None);
            }
            break;
        }
        if let Some(nl) = memchr::memchr(b'\n', avail) {
            let take = nl + 1;
            total = total.saturating_add(take);
            if total > max_bytes {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("JSONL line exceeds maximum supported length of {max_bytes} bytes"),
                ));
            }
            buf.extend_from_slice(&avail[..take]);
            reader.consume(take);
            break;
        }
        let n = avail.len();
        total = total.saturating_add(n);
        if total > max_bytes {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("JSONL line exceeds maximum supported length of {max_bytes} bytes"),
            ));
        }
        buf.extend_from_slice(avail);
        reader.consume(n);
    }
    // Validate UTF-8 in place and copy the trimmed string once so `buf` retains its allocation.
    let line = std::str::from_utf8(buf)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?
        .trim()
        .to_owned();
    Ok(Some(line))
}

fn run_batch_jsonl(
    counter: &Counter,
    path: &Path,
    sheet: Option<&PriceSheet>,
    batch_pricing: bool,
    output_tokens_per_item: u64,
    override_model: bool,
    continue_on_error: bool,
) -> Result<Value, Box<dyn std::error::Error>> {
    use std::collections::BTreeMap;

    const MAX_ERRORS: usize = 50;
    const CHUNK_LINES: usize = 4096;
    const CHUNK_MAX_BYTES: usize = 16 * 1024 * 1024;
    const MAX_JSONL_LINE_BYTES: usize = 64 * 1024 * 1024;

    let mut reader = io::BufReader::new(file_input::input(path)?);
    let mut items = 0u64;
    let mut failed_items = 0u64;
    let mut errors: Vec<String> = Vec::new();
    let mut total_input = 0u64;
    let mut cacheable_input = None;
    let mut warning_items = 0u64;
    let mut warning_lines = Vec::new();
    let mut min_tokens = u64::MAX;
    let mut max_tokens = 0u64;
    // Price each row individually so long-context thresholds apply per request rather than to the batch sum.
    let mut pricing_error: Option<String> = None;
    let mut cost_source = String::new();
    let mut cost_tier: Option<std::borrow::Cow<'static, str>> = None;
    let mut total_trillionths = 0u128;
    let mut line_trillionths: BTreeMap<String, u128> = BTreeMap::new();

    let mut chunk: Vec<(u64, String)> = Vec::with_capacity(CHUNK_LINES);
    let mut chunk_bytes = 0usize;
    let mut process_chunk = |chunk: &mut Vec<(u64, String)>,
                             chunk_bytes: &mut usize|
     -> Result<(), String> {
        if chunk.is_empty() {
            return Ok(());
        }
        let results: Vec<Result<JsonlRowCount, String>> = {
            #[cfg(feature = "parallel")]
            if chunk.len() >= 16 || (chunk.len() >= 2 && *chunk_bytes >= 131_072) {
                use rayon::prelude::*;
                chunk
                    .par_iter()
                    .map(|(line_no, s)| process_jsonl_line(counter, *line_no, s, override_model))
                    .collect()
            } else {
                chunk
                    .iter()
                    .map(|(line_no, s)| process_jsonl_line(counter, *line_no, s, override_model))
                    .collect()
            }
            #[cfg(not(feature = "parallel"))]
            chunk
                .iter()
                .map(|(line_no, s)| process_jsonl_line(counter, *line_no, s, override_model))
                .collect()
        };
        *chunk_bytes = 0;

        // Keep a bounded list of source line numbers, without retaining
        // request bodies or provider-specific warning text across batches.
        for ((line_no, _), res) in chunk.drain(..).zip(results) {
            let row = match res {
                Ok(r) => r,
                Err(msg) => {
                    if !continue_on_error {
                        return Err(msg);
                    }
                    failed_items += 1;
                    if errors.len() < MAX_ERRORS {
                        errors.push(msg);
                    }
                    continue;
                }
            };
            if row.warned {
                warning_items += 1;
                if warning_lines.len() < MAX_ERRORS {
                    warning_lines.push(line_no);
                }
            }
            let tokens = row.total;
            items += 1;
            total_input = total_input
                .checked_add(tokens)
                .ok_or("total input tokens overflow")?;
            min_tokens = min_tokens.min(tokens);
            max_tokens = max_tokens.max(tokens);

            // A provider breakpoint is eligible for caching, but cannot
            // establish a hit or a write. Only explicit usage can do that.
            let cache_read_tokens = if counter.model().backend == tocolo::Backend::Claude {
                if let Some(tokens) = row.cached {
                    let total = cacheable_input.get_or_insert(0u64);
                    *total = total
                        .checked_add(tokens)
                        .ok_or("cacheable input tokens overflow")?;
                }
                0
            } else {
                row.cached.unwrap_or(0)
            };
            if pricing_error.is_none() {
                let options = tocolo::CompareOptions {
                    cache_read_tokens,
                    output_tokens: output_tokens_per_item,
                    batch_pricing,
                    price_sheet: sheet,
                    ..Default::default()
                };
                match options.estimate_cost(counter, tokens, row.audio) {
                    Ok(est) => {
                        let Some(total) = total_trillionths.checked_add(est.total_trillionths())
                        else {
                            pricing_error = Some("total batch cost overflow".into());
                            continue;
                        };
                        total_trillionths = total;
                        if cost_source.is_empty() {
                            cost_source = est.source;
                        }
                        match &cost_tier {
                            None => cost_tier = Some(est.tier),
                            Some(prev) if *prev == est.tier => {}
                            Some(_) => cost_tier = Some(std::borrow::Cow::Borrowed("mixed")),
                        }
                        for (k, v) in est.trillionths_usd {
                            // Each category is bounded by the checked grand total.
                            let amount = v.parse::<u128>().map_err(|_| "invalid cost line")?;
                            *line_trillionths.entry(k.into_owned()).or_insert(0) += amount;
                        }
                    }
                    Err(e) => pricing_error = Some(e.to_string()),
                }
            }
        }
        Ok(())
    };

    let mut line_buf = Vec::new();
    let mut line_no = 0u64;
    while let Some(line) = read_bounded_line(&mut reader, &mut line_buf, MAX_JSONL_LINE_BYTES)? {
        line_no = line_no.saturating_add(1);
        if line.is_empty() {
            continue;
        }
        chunk_bytes = chunk_bytes.saturating_add(line.len());
        chunk.push((line_no, line));
        if chunk.len() >= CHUNK_LINES || chunk_bytes >= CHUNK_MAX_BYTES {
            process_chunk(&mut chunk, &mut chunk_bytes).map_err(io::Error::other)?;
        }
    }
    process_chunk(&mut chunk, &mut chunk_bytes).map_err(io::Error::other)?;

    let total_output = items
        .checked_mul(output_tokens_per_item)
        .ok_or("total output tokens overflow")?;
    let estimated_cost = if items == 0 {
        match counter.estimate_cost(
            &Usage {
                batch: batch_pricing,
                ..Default::default()
            },
            sheet,
        ) {
            Ok(c) => serde_json::to_value(c).ok(),
            Err(e) => {
                pricing_error = Some(e.to_string());
                None
            }
        }
    } else if pricing_error.is_none() {
        const SCALE: u128 = 1_000_000_000_000;
        let items_map: BTreeMap<String, String> = line_trillionths
            .into_iter()
            .map(|(k, v)| (k, v.to_string()))
            .collect();
        Some(serde_json::json!({
            "source": cost_source,
            "tier": cost_tier.as_deref().unwrap_or("standard"),
            "trillionths_usd": items_map,
            "total_trillionths_usd": total_trillionths.to_string(),
            "total_usd": format!("{}.{:012}", total_trillionths / SCALE, total_trillionths % SCALE),
        }))
    } else {
        None
    };

    let mut report = serde_json::json!({
        "model": counter.model().id,
        "items": items,
        "total_input_tokens": total_input,
        "total_output_tokens": total_output,
        "min_tokens": if items == 0 { 0 } else { min_tokens },
        "max_tokens": max_tokens,
        "mean_tokens": if items == 0 { 0.0 } else { total_input as f64 / items as f64 },
        "estimated_cost": estimated_cost,
    });
    if let Some(obj) = report.as_object_mut() {
        if warning_items > 0 {
            obj.insert("warning_items".into(), Value::from(warning_items));
            obj.insert("warning_lines".into(), serde_json::to_value(warning_lines)?);
        }
        if let Some(cacheable_input) = cacheable_input {
            obj.insert(
                "cacheable_input_tokens".into(),
                Value::from(cacheable_input),
            );
            obj.insert("warnings".into(), serde_json::json!([
                "Cache markers indicate eligible input. Pricing assumes ordinary input rates because actual cache reads or writes are unknown."
            ]));
        }
        if let Some(err) = pricing_error {
            obj.insert("pricing_error".into(), Value::String(err));
        }
        if failed_items > 0 {
            obj.insert("failed_items".into(), Value::from(failed_items));
            obj.insert("errors".into(), serde_json::to_value(&errors)?);
        }
    }
    if items == 0 && failed_items > 0 {
        return Err(format!(
            "all {failed_items} JSONL rows failed (first error: {})",
            errors
                .first()
                .map(String::as_str)
                .unwrap_or("unknown error")
        )
        .into());
    }
    Ok(report)
}

fn escape_md_cell(s: &str) -> String {
    sanitize_terminal_text(&s.replace('|', "\\|").replace(['\r', '\n'], " "))
}

fn print_compare_table(rows: &[tocolo::ModelComparison]) {
    println!("| Model | Tokens | Quality | Context | Est. USD | Method |");
    println!("| --- | ---: | --- | ---: | ---: | --- |");
    for r in rows {
        let ctx = r
            .context_window
            .map(|w| w.to_string())
            .unwrap_or_else(|| "—".into());
        let usd = r
            .estimated_cost_usd
            .as_deref()
            .map(|s| format!("${s}"))
            .unwrap_or_else(|| "—".into());
        println!(
            "| {} | {} | {:?} | {} | {} | {} |",
            escape_md_cell(r.requested_model.as_deref().unwrap_or(&r.model)),
            r.tokens,
            r.quality,
            ctx,
            usd,
            escape_md_cell(&r.method)
        );
    }
}

fn print_profile_table(profile: &tocolo::RequestProfile) {
    println!(
        "Model: {} | Total tokens: {} ({:?}) | Method: {}",
        sanitize_terminal_text(&profile.model),
        profile.total,
        profile.quality,
        sanitize_terminal_text(&profile.method)
    );
    if let Some(cost) = &profile.estimated_cost {
        println!("Estimated input cost: ${} ({})", cost.total_usd, cost.tier);
    }
    for warning in &profile.warnings {
        println!("Warning: {}", sanitize_terminal_text(warning));
    }
    println!();
    println!("| Section | Kind | Tokens | Share | Est. USD |");
    println!("| --- | --- | ---: | ---: | ---: |");
    for s in &profile.top_contributors {
        let usd = s
            .estimated_usd
            .as_deref()
            .map(|v| format!("${v}"))
            .unwrap_or_else(|| "—".into());
        println!(
            "| {} | {} | {} | {:.2}% | {} |",
            escape_md_cell(&s.label),
            escape_md_cell(&s.kind),
            s.tokens,
            s.share_pct,
            usd
        );
    }
}

#[cfg(test)]
mod tests {
    use super::Cli;
    use clap::CommandFactory;
    use std::collections::BTreeSet;

    #[test]
    fn default_trim_budget_reserves_output_once_before_applying_the_input_cap() {
        let mut limits = tocolo::ModelLimits {
            context_window: Some(100),
            max_input_tokens: Some(80),
            ..Default::default()
        };
        assert_eq!(super::default_trim_budget(limits, 0), Some(80));
        assert_eq!(super::default_trim_budget(limits, 5), Some(85));
        assert_eq!(super::default_trim_budget(limits, 25), Some(100));
        assert_eq!(super::default_trim_budget(limits, u64::MAX), Some(100));
        limits.max_input_tokens = None;
        assert_eq!(super::default_trim_budget(limits, 5), Some(100));
    }

    #[test]
    fn llms_txt_cli_commands_match_clap_exactly() {
        let llms = include_str!("../llms.txt");
        let section = llms
            .split("## CLI Commands")
            .nth(1)
            .and_then(|rest| rest.split("\n## ").next())
            .expect("missing ## CLI Commands section in llms.txt");

        let mut doc_top = BTreeSet::new();
        let mut doc_cache = BTreeSet::new();
        for line in section.lines() {
            let trimmed = line.trim();
            if !trimmed.starts_with("- ") {
                continue;
            }
            let is_cache = trimmed.contains("Offline cache:");
            let mut rest = trimmed;
            let mut first_in_cache = true;
            while let Some((_, after)) = rest.split_once('`') {
                let Some((token, tail)) = after.split_once('`') else {
                    break;
                };
                if is_cache {
                    if first_in_cache {
                        doc_top.insert(token.to_owned());
                        first_in_cache = false;
                    } else {
                        doc_cache.insert(token.to_owned());
                    }
                } else {
                    doc_top.insert(token.to_owned());
                }
                rest = tail;
            }
        }

        let cmd = Cli::command();
        let clap_top: BTreeSet<String> = cmd
            .get_subcommands()
            .filter(|s| s.get_name() != "help")
            .map(|s| s.get_name().to_owned())
            .collect();
        assert_eq!(
            doc_top, clap_top,
            "llms.txt CLI subcommands drifted from clap Command"
        );

        let clap_cache: BTreeSet<String> = cmd
            .find_subcommand("cache")
            .expect("cache subcommand")
            .get_subcommands()
            .filter(|s| s.get_name() != "help")
            .map(|s| s.get_name().to_owned())
            .collect();
        assert_eq!(
            doc_cache, clap_cache,
            "llms.txt cache subcommands drifted from clap CacheCommand"
        );
    }
}
