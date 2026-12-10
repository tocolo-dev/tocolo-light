mod cache_cli;
mod dir_cli;
use clap::{Parser, Subcommand, ValueEnum};
use lexcount::{
    AudioDirection, ChunkBoundary, ChunkOptions, ContentPart, Counter, Detail, Message, Options,
    PriceSheet, Request, Role, ToolCall, ToolDefinition, TrimOptions, TrimStrategy, Usage, models,
};
use serde_json::Value;
use std::{
    io::{self, BufRead, Read},
    path::{Path, PathBuf},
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

impl From<CliSpecialTokens> for lexcount::SpecialTokens {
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
    High,
    Original,
}

impl From<CliDetail> for Detail {
    fn from(value: CliDetail) -> Self {
        match value {
            CliDetail::Auto => Self::Auto,
            CliDetail::Low => Self::Low,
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
    /// Directory containing verified SHA-256 tokenizer artifacts (or set LEXCOUNT_CACHE; defaults to OS cache dir).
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
    /// Inspect or provision an artifact in the cache directory (--cache, LEXCOUNT_CACHE, or OS default).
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
    },
    /// Count a canonical LexCount structured request supplied as JSON on stdin or --file.
    Request {
        model: String,
        #[arg(long)]
        file: Option<PathBuf>,
    },
    /// Profile a canonical, OpenAI Chat, Anthropic Messages, or Gemini JSON request with per-section token and cost attribution.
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
    /// Count tokens across a directory recursively while respecting `.gitignore` and `.lexcountignore`.
    CountDir {
        model: String,
        /// Directory to scan (defaults to current working directory).
        #[arg(default_value = ".")]
        dir: PathBuf,
        /// Do not apply `.gitignore` or `.lexcountignore` rules.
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
        /// Use adaptive stratified sampling (`estimate_sampled`) on large files for high-bandwidth, low-energy counting.
        #[arg(long)]
        sampled: bool,
        /// Target 95% confidence relative error when `--sampled` is enabled (default `0.01` = 1%).
        #[arg(long, default_value_t = 0.01)]
        max_error: f64,
    },
    /// Trim a canonical LexCount structured request on stdin or --file to fit within a token budget.
    TrimRequest {
        model: String,
        #[arg(long)]
        file: Option<PathBuf>,
        /// Total token budget (defaults to the model's known context_window).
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
    /// Count text, tool and schema contributions with the Google SDK profile.
    GeminiRequest {
        model: String,
        #[arg(long)]
        file: Option<PathBuf>,
    },
    /// Count a JSON array of strings on stdin or --file.
    TextBatch {
        model: String,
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
    /// Truncate UTF-8 text to the longest prefix fitting within a token budget.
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
    /// High-bandwidth, low-energy adaptive stratified token estimation (<1% empirical 95% CI, exact fallback on small inputs).
    Estimate {
        model: String,
        #[arg(conflicts_with = "file")]
        text: Option<String>,
        /// Read UTF-8 text from a file instead of inline text or stdin.
        #[arg(long, conflicts_with = "text")]
        file: Option<PathBuf>,
        /// Target 95% confidence relative error (default `0.01` = 1%).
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
        /// Maximum fraction of document bytes to sample before exact fallback (default `0.25`).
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
    if let Ok(xdg) = std::env::var("XDG_CACHE_HOME")
        && !xdg.is_empty()
    {
        return Some(PathBuf::from(xdg).join("lexcount"));
    }
    #[cfg(target_os = "macos")]
    if let Ok(home) = std::env::var("HOME")
        && !home.is_empty()
    {
        return Some(
            PathBuf::from(home)
                .join("Library")
                .join("Caches")
                .join("lexcount"),
        );
    }
    #[cfg(windows)]
    if let Ok(local) = std::env::var("LOCALAPPDATA")
        && !local.is_empty()
    {
        return Some(PathBuf::from(local).join("lexcount"));
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    if let Ok(home) = std::env::var("HOME")
        && !home.is_empty()
    {
        return Some(PathBuf::from(home).join(".cache").join("lexcount"));
    }
    None
}

fn read_json_input<T: serde::de::DeserializeOwned>(
    file: Option<PathBuf>,
) -> Result<T, Box<dyn std::error::Error>> {
    match file {
        Some(path) => Ok(serde_json::from_reader(io::BufReader::new(
            std::fs::File::open(path)?,
        ))?),
        None => Ok(serde_json::from_reader(io::stdin().lock())?),
    }
}

fn input_text_or_file(text: Option<String>, file: Option<PathBuf>) -> io::Result<String> {
    match (text, file) {
        (Some(t), _) => Ok(t),
        (None, Some(path)) => std::fs::read_to_string(path),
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
        if let Some(s) = value.get("total_usd").and_then(|v| v.as_str()) {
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
    match run() {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("{e}");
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
            std::env::var_os("LEXCOUNT_CACHE")
                .filter(|v| !v.is_empty())
                .map(PathBuf::from)
        });
    let count_cache = explicit_cache
        .clone()
        .or_else(|| default_cache_dir().filter(|p| p.is_dir()));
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
            let m = lexcount::model(&model).ok_or(lexcount::Error::UnknownModel(model))?;
            let mut val = serde_json::to_value(m)?;
            if let Some(obj) = val.as_object_mut() {
                if let Some(repo) = m.artifact.as_deref()
                    && let Some(pin) = lexcount::artifact(repo)
                {
                    obj.insert("artifact_info".into(), serde_json::to_value(pin)?);
                }
                if let Some(rates) = lexcount::PriceSheet::bundled().models.get(&m.id) {
                    obj.insert("pricing".into(), serde_json::to_value(rates)?);
                }
            }
            val
        }
        Command::GeminiRequest { model, file } => {
            serde_json::to_value(prepare(&model)?.gemini_request(&read_json_input(file)?)?)?
        }
        Command::AnthropicMessages { model, file } => {
            serde_json::to_value(prepare(&model)?.anthropic_messages(&read_json_input(file)?)?)?
        }
        Command::Chat { model, file } => {
            serde_json::to_value(prepare(&model)?.chat_detailed(&read_json_input(file)?)?)?
        }
        Command::Responses { model, file } => {
            serde_json::to_value(prepare(&model)?.openai_responses(&read_json_input(file)?)?)?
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
            let req = parse_profile_request(&raw_val)?;
            let profile = counter.profile_request(&req, custom_sheet.as_ref())?;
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
        } => {
            let counter = prepare(&model)?;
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
                    price_sheet: custom_sheet.as_ref(),
                    sampled: sampled.then_some(lexcount::SampleOptions {
                        max_relative_error: max_error,
                        ..Default::default()
                    }),
                },
            )?;
            let exceeded = report.budget_fits == Some(false);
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
                .or_else(|| counter.model().limits.and_then(|l| l.context_window))
                .ok_or_else(|| {
                    lexcount::Error::Invalid(
                        "--max-tokens is required when model context_window is unknown".into(),
                    )
                })?;
            let req: lexcount::Request = read_json_input(file)?;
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
            let rows = lexcount::compare_text(
                &counters,
                &content,
                lexcount::CompareOptions {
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
        Command::TextBatch { model, file } => {
            let counter = prepare(&model)?;
            let values: Vec<String> = read_json_input(file)?;
            serde_json::to_value(counter.text_batch(&values)?)?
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
            let info = lexcount::model(&model).ok_or(lexcount::Error::UnknownModel(model))?;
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
            serde_json::to_value(
                sheet
                    .as_ref()
                    .unwrap_or_else(|| lexcount::PriceSheet::bundled())
                    .estimate(&model, &usage)?,
            )?
        }
        Command::Cache { action } => {
            let cache_dir = explicit_cache
                .or_else(default_cache_dir)
                .ok_or("--cache DIRECTORY or LEXCOUNT_CACHE is required")?;
            cache_cli::run(action, &cache_dir)?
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
            let special: lexcount::SpecialTokens = special.into();
            let res = if special == lexcount::SpecialTokens::Default {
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
            let default_opts = lexcount::SampleOptions::default();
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
            let opts = lexcount::SampleOptions {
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
            serde_json::to_value(spans)?
        }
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
        .is_some_and(|arr| arr.iter().any(|t| t.get("input_schema").is_some()))
    {
        return true;
    }
    if value.get("system").is_some_and(|s| s.is_string()) {
        return true;
    }
    if value
        .get("messages")
        .and_then(|v| v.as_array())
        .is_some_and(|msgs| {
            msgs.iter().any(|m| {
                m.get("content")
                    .and_then(|c| c.as_array())
                    .is_some_and(|parts| {
                        parts.iter().any(|p| {
                            matches!(
                                p.get("type").and_then(|t| t.as_str()),
                                Some("tool_use" | "tool_result" | "thinking")
                            )
                        })
                    })
            })
        })
    {
        return true;
    }
    false
}

/// Convert canonical, OpenAI Chat, Anthropic Messages, or Gemini JSON into a canonical [`Request`]
/// so `lexcount profile` works directly on real provider API payloads.
fn parse_profile_request(value: &Value) -> Result<Request, lexcount::Error> {
    if !has_anthropic_specific_markers(value)
        && let Ok(req) = serde_json::from_value::<Request>(value.clone())
        && (!req.messages.is_empty() || req.system.is_some())
    {
        return Ok(req);
    }
    // Gemini `contents` payload
    if let Some(contents) = value.get("contents").and_then(|v| v.as_array()) {
        let mut system = Vec::new();
        if let Some(parts) = value
            .get("systemInstruction")
            .or_else(|| value.get("system_instruction"))
            .and_then(|s| s.get("parts"))
            .and_then(|p| p.as_array())
        {
            for p in parts {
                if let Some(t) = p.get("text").and_then(|v| v.as_str()) {
                    system.push(ContentPart::Text { text: t.to_owned() });
                }
            }
        }
        let mut messages = Vec::new();
        for c in contents {
            let role = match c.get("role").and_then(|r| r.as_str()) {
                Some("model") => Role::Assistant,
                Some("function") => Role::Tool,
                _ => Role::User,
            };
            let mut parts = Vec::new();
            let mut tool_calls = Vec::new();
            if let Some(arr) = c.get("parts").and_then(|p| p.as_array()) {
                for p in arr {
                    if let Some(t) = p.get("text").and_then(|v| v.as_str()) {
                        parts.push(ContentPart::Text { text: t.to_owned() });
                    }
                    if let Some(fc) = p.get("functionCall") {
                        tool_calls.push(ToolCall {
                            id: None,
                            name: fc
                                .get("name")
                                .and_then(|v| v.as_str())
                                .unwrap_or_default()
                                .to_owned(),
                            arguments: fc.get("args").map(|a| a.to_string()).unwrap_or_default(),
                        });
                    }
                    if let Some(fr) = p.get("functionResponse") {
                        parts.push(ContentPart::Text {
                            text: fr.to_string(),
                        });
                    }
                }
            }
            messages.push(Message {
                role,
                name: None,
                content: parts,
                tool_calls,
                tool_call_id: None,
                reasoning_content: None,
            });
        }
        let mut tools = Vec::new();
        if let Some(tool_groups) = value.get("tools").and_then(|v| v.as_array()) {
            for grp in tool_groups {
                if let Some(decls) = grp.get("functionDeclarations").and_then(|d| d.as_array()) {
                    for d in decls {
                        tools.push(ToolDefinition {
                            name: d
                                .get("name")
                                .and_then(|v| v.as_str())
                                .unwrap_or_default()
                                .to_owned(),
                            description: d
                                .get("description")
                                .and_then(|v| v.as_str())
                                .map(str::to_owned),
                            parameters: d.get("parameters").cloned(),
                        });
                    }
                }
            }
        }
        return Ok(Request {
            system: (!system.is_empty()).then_some(system),
            messages,
            tools,
            response_format: value.get("response_format").cloned(),
        });
    }
    // OpenAI Chat or Anthropic Messages payload
    if let Some(raw_msgs) = value.get("messages").and_then(|v| v.as_array()) {
        let mut system = Vec::new();
        if let Some(sys) = value.get("system") {
            match sys {
                Value::String(s) => system.push(ContentPart::Text { text: s.clone() }),
                Value::Array(blocks) => {
                    for b in blocks {
                        if let Some(t) = b.get("text").and_then(|v| v.as_str()) {
                            system.push(ContentPart::Text { text: t.to_owned() });
                        }
                    }
                }
                _ => {}
            }
        }
        let mut messages = Vec::new();
        for m in raw_msgs {
            let role = match m.get("role").and_then(|r| r.as_str()) {
                Some("system") => Role::System,
                Some("developer") => Role::Developer,
                Some("assistant") => Role::Assistant,
                Some("tool") => Role::Tool,
                _ => Role::User,
            };
            let mut parts = Vec::new();
            let mut tool_calls = Vec::new();
            let mut tool_call_id = m
                .get("tool_call_id")
                .and_then(|v| v.as_str())
                .map(str::to_owned);
            let mut reasoning = m
                .get("reasoning_content")
                .or_else(|| m.get("reasoning"))
                .and_then(|v| v.as_str())
                .map(str::to_owned);
            if let Some(content) = m.get("content") {
                match content {
                    Value::String(s) => parts.push(ContentPart::Text { text: s.clone() }),
                    Value::Array(blocks) => {
                        for b in blocks {
                            match b.get("type").and_then(|v| v.as_str()) {
                                Some("text") => {
                                    if let Some(t) = b.get("text").and_then(|v| v.as_str()) {
                                        parts.push(ContentPart::Text { text: t.to_owned() });
                                    }
                                }
                                Some("thinking") => {
                                    if let Some(t) = b.get("thinking").and_then(|v| v.as_str()) {
                                        reasoning.get_or_insert_with(String::new).push_str(t);
                                    }
                                }
                                Some("tool_use") => {
                                    tool_calls.push(ToolCall {
                                        id: b.get("id").and_then(|v| v.as_str()).map(str::to_owned),
                                        name: b
                                            .get("name")
                                            .and_then(|v| v.as_str())
                                            .unwrap_or_default()
                                            .to_owned(),
                                        arguments: b
                                            .get("input")
                                            .map(|v| v.to_string())
                                            .unwrap_or_default(),
                                    });
                                }
                                Some("tool_result") => {
                                    if tool_call_id.is_none() {
                                        tool_call_id = b
                                            .get("tool_use_id")
                                            .and_then(|v| v.as_str())
                                            .map(str::to_owned);
                                    }
                                    if let Some(rc) = b.get("content") {
                                        match rc {
                                            Value::String(s) => {
                                                parts.push(ContentPart::Text { text: s.clone() });
                                            }
                                            Value::Array(sub) => {
                                                for sb in sub {
                                                    if let Some(t) =
                                                        sb.get("text").and_then(|v| v.as_str())
                                                    {
                                                        parts.push(ContentPart::Text {
                                                            text: t.to_owned(),
                                                        });
                                                    }
                                                }
                                            }
                                            _ => {}
                                        }
                                    }
                                }
                                _ => {
                                    if let Some(t) = b.get("text").and_then(|v| v.as_str()) {
                                        parts.push(ContentPart::Text { text: t.to_owned() });
                                    }
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
            if let Some(calls) = m.get("tool_calls").and_then(|v| v.as_array()) {
                for tc in calls {
                    let func = tc.get("function").unwrap_or(tc);
                    tool_calls.push(ToolCall {
                        id: tc.get("id").and_then(|v| v.as_str()).map(str::to_owned),
                        name: func
                            .get("name")
                            .and_then(|v| v.as_str())
                            .unwrap_or_default()
                            .to_owned(),
                        arguments: func
                            .get("arguments")
                            .and_then(|v| v.as_str())
                            .unwrap_or_default()
                            .to_owned(),
                    });
                }
            }
            messages.push(Message {
                role,
                name: m.get("name").and_then(|v| v.as_str()).map(str::to_owned),
                content: parts,
                tool_calls,
                tool_call_id,
                reasoning_content: reasoning,
            });
        }
        let mut tools = Vec::new();
        if let Some(raw_tools) = value.get("tools").and_then(|v| v.as_array()) {
            for t in raw_tools {
                let func = t.get("function").unwrap_or(t);
                if let Some(name) = func.get("name").and_then(|v| v.as_str()) {
                    tools.push(ToolDefinition {
                        name: name.to_owned(),
                        description: func
                            .get("description")
                            .and_then(|v| v.as_str())
                            .map(str::to_owned),
                        parameters: func
                            .get("parameters")
                            .or_else(|| func.get("input_schema"))
                            .cloned(),
                    });
                }
            }
        }
        return Ok(Request {
            system: (!system.is_empty()).then_some(system),
            messages,
            tools,
            response_format: value.get("response_format").cloned(),
        });
    }
    Err(lexcount::Error::Invalid(
        "unrecognized request payload for profile (expected canonical Request, OpenAI Chat, Anthropic Messages, or Gemini JSON)".into(),
    ))
}

fn count_embedding_input(counter: &Counter, input: &Value) -> Result<Option<u64>, lexcount::Error> {
    match input {
        Value::String(s) => Ok(Some(counter.text_tokens(s)?)),
        Value::Array(items) if items.iter().all(|v| v.is_string()) => {
            let mut total = 0u64;
            for item in items {
                if let Some(s) = item.as_str() {
                    total = total.saturating_add(counter.text_tokens(s)?);
                }
            }
            Ok(Some(total))
        }
        _ => Ok(None),
    }
}

fn has_openai_chat_markers(payload: &Value) -> bool {
    if payload
        .get("tools")
        .and_then(|v| v.as_array())
        .is_some_and(|arr| arr.iter().any(|t| t.get("function").is_some()))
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
                    Some("developer" | "tool" | "system")
                )
            })
        })
}

fn is_canonical_request_shape(payload: &Value) -> bool {
    if payload.get("response_format").is_some() {
        return true;
    }
    if payload
        .get("tools")
        .and_then(|v| v.as_array())
        .is_some_and(|arr| arr.iter().any(|t| t.get("parameters").is_some()))
    {
        return true;
    }
    has_openai_chat_markers(payload)
}

fn count_jsonl_payload(
    counter: &Counter,
    value: &Value,
    override_model: bool,
) -> Result<u64, lexcount::Error> {
    // Support OpenAI (`body`), Anthropic (`params`), and Gemini (`request`) Batch API envelopes.
    let raw_payload = value
        .get("body")
        .filter(|v| v.is_object())
        .or_else(|| value.get("params").filter(|v| v.is_object()))
        .or_else(|| value.get("request").filter(|v| v.is_object()))
        .unwrap_or(value);
    let owned_payload;
    let payload = if override_model && raw_payload.get("model").is_some() {
        let mut cloned = raw_payload.clone();
        if let Some(obj) = cloned.as_object_mut() {
            obj.remove("model");
        }
        owned_payload = cloned;
        &owned_payload
    } else {
        raw_payload
    };

    // Handle `/v1/embeddings` batch envelopes or embedding models without adding Responses framing.
    let is_embeddings_row = value
        .get("url")
        .and_then(|v| v.as_str())
        .is_some_and(|u| u.ends_with("/embeddings"))
        || counter.model().task == "embedding";
    if is_embeddings_row
        && payload.get("messages").is_none()
        && payload.get("contents").is_none()
        && let Some(input) = payload.get("input")
        && let Some(tokens) = count_embedding_input(counter, input)?
    {
        return Ok(tokens);
    }

    if let Some(text) = payload.get("text").and_then(|v| v.as_str())
        && payload.get("messages").is_none()
        && payload.get("contents").is_none()
        && payload.get("input").is_none()
    {
        return counter.text_tokens(text);
    }
    if payload.get("contents").is_some() {
        let req: lexcount::GeminiRequest = serde_json::from_value(payload.clone())
            .map_err(|e| lexcount::Error::Invalid(e.to_string()))?;
        return Ok(counter.gemini_request(&req)?.tokens);
    }
    if payload.get("input").is_some() && payload.get("messages").is_none() {
        let req: lexcount::ResponsesRequest = serde_json::from_value(payload.clone())
            .map_err(|e| lexcount::Error::Invalid(e.to_string()))?;
        return Ok(counter.openai_responses(&req)?.total);
    }
    // Check Anthropic Messages before canonical `Request` so Anthropic `tools[*].input_schema` is preserved,
    // including cross-provider `--override-model` migration runs.
    if (counter.model().provider == "anthropic" || has_anthropic_specific_markers(payload))
        && !is_canonical_request_shape(payload)
        && let Ok(req) = serde_json::from_value::<lexcount::AnthropicMessages>(payload.clone())
    {
        return Ok(counter.anthropic_messages(&req)?.tokens);
    }
    if !has_anthropic_specific_markers(payload)
        && let Ok(req) = serde_json::from_value::<lexcount::Request>(payload.clone())
        && (!req.messages.is_empty() || req.system.is_some())
    {
        return Ok(counter.count_request(&req)?.total);
    }
    // If OpenAI Chat roles/tools are present (e.g., `role: "system"` on a Claude model), route to
    // ChatRequest before AnthropicMessages so standard OpenAI JSONL files work across providers.
    if has_openai_chat_markers(payload)
        && let Ok(req) = serde_json::from_value::<lexcount::ChatRequest>(payload.clone())
    {
        return Ok(counter.chat(&req)?.tokens);
    }
    if counter.model().provider == "anthropic"
        && let Ok(req) = serde_json::from_value::<lexcount::AnthropicMessages>(payload.clone())
    {
        return Ok(counter.anthropic_messages(&req)?.tokens);
    }
    if let Ok(req) = serde_json::from_value::<lexcount::ChatRequest>(payload.clone()) {
        return Ok(counter.chat(&req)?.tokens);
    }
    Err(lexcount::Error::Invalid(
        "unrecognized JSONL row shape (expected chat, responses, anthropic, gemini, embeddings, canonical request, or {\"text\": ...})".into(),
    ))
}

fn process_jsonl_line(
    counter: &Counter,
    line_no: usize,
    trimmed: &str,
    override_model: bool,
) -> Result<u64, String> {
    let value: Value =
        serde_json::from_str(trimmed).map_err(|e| format!("line {line_no}: invalid JSON: {e}"))?;
    count_jsonl_payload(counter, &value, override_model).map_err(|e| format!("line {line_no}: {e}"))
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

    let reader = io::BufReader::new(std::fs::File::open(path)?);
    let mut items = 0u64;
    let mut failed_items = 0u64;
    let mut errors: Vec<String> = Vec::new();
    let mut total_input = 0u64;
    let mut min_tokens = u64::MAX;
    let mut max_tokens = 0u64;
    // Price each row individually so long-context thresholds apply per request rather than to the batch sum.
    let mut pricing_error: Option<String> = None;
    let mut cost_source = String::new();
    let mut cost_tier: Option<&'static str> = None;
    let mut total_trillionths = 0u128;
    let mut line_trillionths: BTreeMap<String, u128> = BTreeMap::new();

    let mut chunk: Vec<(usize, String)> = Vec::with_capacity(CHUNK_LINES);
    let mut process_chunk = |chunk: &mut Vec<(usize, String)>| -> Result<(), String> {
        if chunk.is_empty() {
            return Ok(());
        }
        let results: Vec<Result<u64, String>> = {
            #[cfg(feature = "parallel")]
            if chunk.len() >= 16 {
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
        chunk.clear();

        for res in results {
            let tokens = match res {
                Ok(t) => t,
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
            items += 1;
            total_input = total_input.saturating_add(tokens);
            min_tokens = min_tokens.min(tokens);
            max_tokens = max_tokens.max(tokens);

            if pricing_error.is_none() {
                match counter.estimate_cost(
                    &Usage {
                        input: tokens,
                        output: output_tokens_per_item,
                        batch: batch_pricing,
                        ..Default::default()
                    },
                    sheet,
                ) {
                    Ok(est) => {
                        if cost_source.is_empty() {
                            cost_source = est.source;
                        }
                        cost_tier = match cost_tier {
                            None => Some(est.tier),
                            Some(prev) if prev == est.tier => Some(prev),
                            Some(_) => Some("mixed"),
                        };
                        if let Ok(t) = est.total_trillionths_usd.parse::<u128>() {
                            total_trillionths = total_trillionths.saturating_add(t);
                        }
                        for (k, v) in est.trillionths_usd {
                            if let Ok(n) = v.parse::<u128>() {
                                let entry = line_trillionths.entry(k.to_owned()).or_insert(0);
                                *entry = entry.saturating_add(n);
                            }
                        }
                    }
                    Err(e) => pricing_error = Some(e.to_string()),
                }
            }
        }
        Ok(())
    };

    for (idx, line) in reader.lines().enumerate() {
        let line = line?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        chunk.push((idx + 1, trimmed.to_owned()));
        if chunk.len() >= CHUNK_LINES {
            process_chunk(&mut chunk).map_err(io::Error::other)?;
        }
    }
    process_chunk(&mut chunk).map_err(io::Error::other)?;

    let total_output = items.saturating_mul(output_tokens_per_item);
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
            "tier": cost_tier.unwrap_or("standard"),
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
    s.replace('|', "\\|").replace(['\r', '\n'], " ")
}

fn print_compare_table(rows: &[lexcount::ModelComparison]) {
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
            escape_md_cell(&r.model),
            r.tokens,
            r.quality,
            ctx,
            usd,
            escape_md_cell(&r.method)
        );
    }
}

fn print_profile_table(profile: &lexcount::RequestProfile) {
    println!(
        "Model: {} | Total tokens: {} ({:?}) | Method: {}",
        profile.model, profile.total, profile.quality, profile.method
    );
    if let Some(cost) = &profile.estimated_cost {
        println!("Estimated input cost: ${} ({})", cost.total_usd, cost.tier);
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
            escape_md_cell(s.kind),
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
