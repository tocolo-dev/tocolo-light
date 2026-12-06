mod cache_cli;
use clap::{Parser, Subcommand};
use lexcount::{AudioDirection, Counter, Detail, Options, models};
use std::{
    io::{self, Read},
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
    Text { model: String, text: Option<String> },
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
        Command::Text { model, text } => {
            serde_json::to_value(prepare(&model)?.text(&input_text(text)?)?)?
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
