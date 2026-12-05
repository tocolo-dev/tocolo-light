use clap::{Parser, Subcommand};
use lexcount::{Counter, Detail, Options, models};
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
    /// Count raw UTF-8. Omit the argument to read stdin exactly, including newlines.
    Text { model: String, text: Option<String> },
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
        Command::Models => serde_json::to_value(models())?,
        Command::Text { model, text } => {
            let text = match text {
                Some(s) => s,
                None => {
                    let mut s = String::new();
                    io::stdin().read_to_string(&mut s)?;
                    s
                }
            };
            serde_json::to_value(prepare(&model)?.text(&text)?)?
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
        Command::Pdf { model, file } => {
            serde_json::to_value(prepare(&model)?.pdf(&std::fs::read(file)?)?)?
        }
    };
    println!("{}", serde_json::to_string(&result)?);
    Ok(())
}
