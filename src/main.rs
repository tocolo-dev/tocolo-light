mod cache_cli;
mod dir_cli;
use clap::{Parser, Subcommand};
use lexcount::{
    AudioDirection, Counter, Detail, Options, PriceSheet, TrimOptions, TrimStrategy, Usage, models,
};
use std::{
    io::{self, BufRead, Read},
    path::PathBuf,
};
#[derive(Parser)]
#[command(version, about)]
struct Cli {
    #[arg(long, global = true)]
    cache: Option<PathBuf>,
    #[arg(long, global = true)]
    exact_text: bool,
    #[command(subcommand)]
    command: Command,
}
#[derive(Subcommand)]
enum Command {
    /// List model IDs, tokenizer capabilities, and media rules as JSON.
    Models,
    /// Inspect or provision an artifact in the directory selected by --cache.
    Cache {
        #[command(subcommand)]
        action: cache_cli::CacheCommand,
    },
    /// Count an OpenAI Chat Completions request supplied as JSON on stdin.
    Chat { model: String },
    /// Count an OpenAI Responses API payload supplied as JSON on stdin.
    Responses { model: String },
    /// Count a canonical LexCount structured request supplied as JSON on stdin.
    Request { model: String },
    /// Profile a canonical LexCount structured request on stdin with per-section token and cost attribution.
    Profile {
        model: String,
        #[arg(long)]
        price_sheet: Option<PathBuf>,
        /// Print a formatted Markdown breakdown table instead of JSON.
        #[arg(long)]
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
        #[arg(long)]
        table: bool,
        /// Use adaptive stratified sampling (`estimate_sampled`) on large files for high-bandwidth, low-energy counting.
        #[arg(long)]
        sampled: bool,
        /// Target 95% confidence relative error when `--sampled` is enabled (default `0.01` = 1%).
        #[arg(long, default_value_t = 0.01)]
        max_error: f64,
    },
    /// Trim a canonical LexCount structured request on stdin to fit within a token budget.
    TrimRequest {
        model: String,
        /// Total token budget (defaults to the model's known context_window).
        #[arg(long)]
        max_tokens: Option<u64>,
        /// Tokens reserved for model output.
        #[arg(long, default_value_t = 0)]
        reserved_output: u64,
        #[arg(long, value_enum, default_value = "drop-oldest")]
        strategy: TrimStrategy,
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
        #[arg(long)]
        table: bool,
        /// Sort results by ascending estimated cost (fitting models first).
        #[arg(long)]
        sort_cost: bool,
        /// Filter out models whose context window cannot fit input + output tokens.
        #[arg(long)]
        only_fitting: bool,
    },
    /// Estimate a measured Anthropic Messages payload supplied as JSON on stdin.
    AnthropicMessages { model: String },
    /// Count text, tool and schema contributions with the Google SDK profile.
    GeminiRequest { model: String },
    /// Count a JSON array of strings on stdin.
    TextBatch { model: String },
    /// Check a known context window and output reservation.
    Context {
        model: String,
        input_tokens: u64,
        reserved_output: u64,
    },
    /// Price disjoint token usage supplied as JSON on stdin.
    Cost {
        model: String,
        #[arg(long)]
        price_sheet: Option<PathBuf>,
    },
    /// Count raw UTF-8. Omit the argument to read stdin exactly, including newlines.
    Text {
        model: String,
        text: Option<String>,
        /// Special-token handling (`default`, `ordinary-only`, or `allow-all`).
        #[arg(long, value_enum, default_value = "default")]
        special: lexcount::SpecialTokens,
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
        /// Maximum strata to evaluate before stopping (default `1024`).
        #[arg(long, default_value_t = 1024)]
        max_strata: usize,
    },
    /// Return UTF-8 `[start, end]` byte spans for every token. Omit text to read stdin.
    TokenSpans { model: String, text: Option<String> },
    /// Count a complete default single-user text prompt. Omit text to read stdin.
    UserMessage { model: String, text: Option<String> },
    /// Count a speech synthesis request with a preset voice. Omit text to read stdin.
    SpeechRequest {
        model: String,
        voice: String,
        text: Option<String>,
    },
    /// Read dimensions from an image header.
    Image {
        model: String,
        file: PathBuf,
        #[arg(long, value_enum, default_value = "auto")]
        detail: Detail,
    },
    /// Calculate image tokens from dimensions directly.
    Dimensions {
        model: String,
        width: u32,
        height: u32,
        #[arg(long, value_enum, default_value = "auto")]
        detail: Detail,
    },
    /// Count audio from PCM sample frames and sample rate.
    Audio {
        model: String,
        frames: u64,
        sample_rate: u32,
        #[arg(value_enum)]
        direction: AudioDirection,
        #[arg(long)]
        allow_resample: bool,
    },
    /// Count audio from a WAV, FLAC, OGG/Opus, or MP3 file header.
    AudioFile {
        model: String,
        file: PathBuf,
        #[arg(value_enum)]
        direction: AudioDirection,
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
        detail: Detail,
    },
    /// Count audio from a WAV file.
    Wav {
        model: String,
        file: PathBuf,
        #[arg(value_enum)]
        direction: AudioDirection,
    },
    /// Estimate a native PDF input using the model’s default processing rule.
    Pdf { model: String, file: PathBuf },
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
    let prepare = |id: &str| {
        Counter::new(
            id,
            Options {
                cache: cli.cache.as_deref(),
                exact_text: cli.exact_text,
            },
        )
    };
    let result = match cli.command {
        Command::GeminiRequest { model } => serde_json::to_value(
            prepare(&model)?.gemini_request(&serde_json::from_reader(io::stdin().lock())?)?,
        )?,
        Command::AnthropicMessages { model } => serde_json::to_value(
            prepare(&model)?.anthropic_messages(&serde_json::from_reader(io::stdin().lock())?)?,
        )?,
        Command::Chat { model } => serde_json::to_value(
            prepare(&model)?.chat_detailed(&serde_json::from_reader(io::stdin().lock())?)?,
        )?,
        Command::Responses { model } => serde_json::to_value(
            prepare(&model)?.openai_responses(&serde_json::from_reader(io::stdin().lock())?)?,
        )?,
        Command::Request { model } => serde_json::to_value(
            prepare(&model)?.count_request(&serde_json::from_reader(io::stdin().lock())?)?,
        )?,
        Command::Profile {
            model,
            price_sheet,
            table,
        } => {
            let counter = prepare(&model)?;
            let custom_sheet = price_sheet.map(PriceSheet::from_file).transpose()?;
            let req: lexcount::Request = serde_json::from_reader(io::stdin().lock())?;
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
            let req: lexcount::Request = serde_json::from_reader(io::stdin().lock())?;
            serde_json::to_value(counter.trim_request(
                &req,
                TrimOptions {
                    max_tokens: budget,
                    reserved_output,
                    strategy,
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
        } => {
            let counter = prepare(&model)?;
            let custom_sheet = price_sheet.map(PriceSheet::from_file).transpose()?;
            run_batch_jsonl(
                &counter,
                &file,
                custom_sheet.as_ref(),
                !standard_pricing,
                output_tokens_per_item,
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
            let content = match (text, file) {
                (Some(t), _) => t,
                (None, Some(path)) => std::fs::read_to_string(path)?,
                (None, None) => input_text(None)?,
            };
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
        Command::TextBatch { model } => {
            let values: Vec<String> = serde_json::from_reader(io::stdin().lock())?;
            serde_json::to_value(prepare(&model)?.text_batch(&values)?)?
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
        Command::Cost { model, price_sheet } => {
            let sheet = price_sheet
                .map(
                    |path| -> Result<lexcount::PriceSheet, Box<dyn std::error::Error>> {
                        Ok(serde_json::from_reader(std::fs::File::open(path)?)?)
                    },
                )
                .transpose()?;
            serde_json::to_value(
                sheet
                    .as_ref()
                    .unwrap_or_else(|| lexcount::PriceSheet::bundled())
                    .estimate(&model, &serde_json::from_reader(io::stdin().lock())?)?,
            )?
        }
        Command::Cache { action } => cache_cli::run(
            action,
            cli.cache
                .as_deref()
                .ok_or("--cache DIRECTORY is required")?,
        )?,
        Command::Models => serde_json::to_value(models())?,
        Command::Text {
            model,
            text,
            special,
        } => {
            let input = input_text(text)?;
            let counter = prepare(&model)?;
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
            max_strata,
        } => {
            let counter = prepare(&model)?;
            let opts = lexcount::SampleOptions {
                max_relative_error: max_error,
                window_bytes,
                max_strata,
                ..Default::default()
            };
            let res = match file {
                Some(path) => counter.estimate_file_sampled(&path, opts)?,
                None => counter.estimate_sampled(&input_text(text)?, opts)?,
            };
            serde_json::to_value(res)?
        }
        Command::TokenSpans { model, text } => {
            let spans: Vec<[usize; 2]> = prepare(&model)?
                .token_spans(&input_text(text)?)?
                .into_iter()
                .map(|r| [r.start, r.end])
                .collect();
            serde_json::to_value(spans)?
        }
        Command::SpeechRequest { model, text, voice } => {
            serde_json::to_value(prepare(&model)?.speech_request(&input_text(text)?, &voice)?)?
        }
        Command::UserMessage { model, text } => {
            serde_json::to_value(prepare(&model)?.user_message(&input_text(text)?)?)?
        }
        Command::Image {
            model,
            file,
            detail,
        } => serde_json::to_value(prepare(&model)?.image_file(file, detail)?)?,
        Command::Dimensions {
            model,
            width,
            height,
            detail,
        } => serde_json::to_value(prepare(&model)?.image(width, height, detail)?)?,
        Command::Audio {
            model,
            frames,
            sample_rate,
            direction,
            allow_resample,
        } => serde_json::to_value(prepare(&model)?.audio_resampled(
            frames,
            sample_rate,
            direction,
            allow_resample,
        )?)?,
        Command::AudioFile {
            model,
            file,
            direction,
            allow_resample,
        } => serde_json::to_value(prepare(&model)?.audio_file(file, direction, allow_resample)?)?,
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
            detail,
        )?)?,
        Command::Wav {
            model,
            file,
            direction,
        } => serde_json::to_value(prepare(&model)?.wav_file(file, direction)?)?,
        Command::Pdf { model, file } => serde_json::to_value(prepare(&model)?.pdf_file(file)?)?,
    };
    println!("{}", serde_json::to_string(&result)?);
    Ok(())
}

fn input_text(argument: Option<String>) -> io::Result<String> {
    if let Some(text) = argument {
        return Ok(text);
    }
    let mut text = String::new();
    io::stdin().read_to_string(&mut text)?;
    Ok(text)
}

fn count_embedding_input(
    counter: &Counter,
    input: &serde_json::Value,
) -> Result<Option<u64>, lexcount::Error> {
    match input {
        serde_json::Value::String(s) => Ok(Some(counter.text_tokens(s)?)),
        serde_json::Value::Array(items) if items.iter().all(|v| v.is_string()) => {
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

fn is_canonical_request_shape(payload: &serde_json::Value) -> bool {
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

fn count_jsonl_payload(
    counter: &Counter,
    value: &serde_json::Value,
) -> Result<u64, lexcount::Error> {
    // Support OpenAI/Anthropic Batch API envelopes (`body` or `params` JSON objects) as well as raw objects.
    let payload = value
        .get("body")
        .filter(|v| v.is_object())
        .or_else(|| value.get("params").filter(|v| v.is_object()))
        .unwrap_or(value);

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
    // Check Anthropic Messages before canonical `Request` so Anthropic `tools[*].input_schema` is preserved.
    if counter.model().provider == "anthropic"
        && !is_canonical_request_shape(payload)
        && let Ok(req) = serde_json::from_value::<lexcount::AnthropicMessages>(payload.clone())
    {
        return Ok(counter.anthropic_messages(&req)?.tokens);
    }
    if let Ok(req) = serde_json::from_value::<lexcount::Request>(payload.clone())
        && (!req.messages.is_empty() || req.system.is_some())
    {
        return Ok(counter.count_request(&req)?.total);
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

fn run_batch_jsonl(
    counter: &Counter,
    path: &std::path::Path,
    sheet: Option<&PriceSheet>,
    batch_pricing: bool,
    output_tokens_per_item: u64,
) -> Result<serde_json::Value, Box<dyn std::error::Error>> {
    use std::collections::BTreeMap;

    let reader = io::BufReader::new(std::fs::File::open(path)?);
    let mut items = 0u64;
    let mut total_input = 0u64;
    let mut min_tokens = u64::MAX;
    let mut max_tokens = 0u64;
    // Price each row individually so long-context thresholds apply per request rather than to the batch sum.
    let mut pricing_ok = true;
    let mut cost_source = String::new();
    let mut cost_tier: Option<&'static str> = None;
    let mut total_trillionths = 0u128;
    let mut line_trillionths: BTreeMap<String, u128> = BTreeMap::new();

    for (idx, line) in reader.lines().enumerate() {
        let line = line?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let value: serde_json::Value = serde_json::from_str(trimmed)
            .map_err(|e| format!("line {}: invalid JSON: {e}", idx + 1))?;
        let tokens =
            count_jsonl_payload(counter, &value).map_err(|e| format!("line {}: {e}", idx + 1))?;
        items += 1;
        total_input = total_input.saturating_add(tokens);
        min_tokens = min_tokens.min(tokens);
        max_tokens = max_tokens.max(tokens);

        if pricing_ok {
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
                            *line_trillionths.entry(k.to_owned()).or_insert(0) += n;
                        }
                    }
                }
                Err(_) => pricing_ok = false,
            }
        }
    }

    let total_output = items.saturating_mul(output_tokens_per_item);
    let estimated_cost = if items == 0 {
        counter
            .estimate_cost(
                &Usage {
                    batch: batch_pricing,
                    ..Default::default()
                },
                sheet,
            )
            .ok()
            .and_then(|c| serde_json::to_value(c).ok())
    } else if pricing_ok {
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

    Ok(serde_json::json!({
        "model": counter.model().id,
        "items": items,
        "total_input_tokens": total_input,
        "total_output_tokens": total_output,
        "min_tokens": if items == 0 { 0 } else { min_tokens },
        "max_tokens": max_tokens,
        "mean_tokens": if items == 0 { 0.0 } else { total_input as f64 / items as f64 },
        "estimated_cost": estimated_cost,
    }))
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
            r.model, r.tokens, r.quality, ctx, usd, r.method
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
            s.label, s.kind, s.tokens, s.share_pct, usd
        );
    }
}
