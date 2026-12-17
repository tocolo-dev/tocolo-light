//! Minimal dependency-free command line for a single UTF-8 text.
use std::{
    env, fs,
    io::{self, Read, Write},
    process::ExitCode,
};
use tocolo_light::{Estimator, Family, Mode, v2};

const HELP: &str = "Estimate raw text tokens locally.

Usage: tocolo-light [--v2] [--model ID] [--mode tiny|fast|balanced|full] [--json] [TEXT]
       tocolo-light [OPTIONS] --file PATH
       tocolo-light --families

Without TEXT or --file, reads all stdin including any trailing newline.
Use -- before a literal beginning with '-'. Defaults to o200k and balanced.
Use --v2 for the experimental Rust scorer with larger sample budgets.
All modes estimate. Full scans every byte. Chat framing and media are excluded.";

fn run(mut out: impl Write) -> Result<(), Box<dyn std::error::Error>> {
    let mut model = "o200k".to_owned();
    let mut mode = Mode::Balanced;
    let mut json = false;
    let mut use_v2 = false;
    let mut text = None;
    let mut file = None;
    let mut args = env::args_os().skip(1);
    while let Some(arg) = args.next() {
        let arg = arg.into_string().map_err(|_| "arguments must be UTF-8")?;
        match arg.as_str() {
            "-h" | "--help" => return Ok(writeln!(out, "{HELP}")?),
            "-V" | "--version" => {
                return Ok(writeln!(out, "tocolo-light {}", env!("CARGO_PKG_VERSION"))?);
            }
            "--families" => return Ok(writeln!(out, "{}", Family::NAMES.join("\n"))?),
            "--json" => json = true,
            "--v2" => use_v2 = true,
            "-m" | "--model" => {
                model = args
                    .next()
                    .ok_or("missing model")?
                    .into_string()
                    .map_err(|_| "invalid model name")?;
            }
            "--mode" => {
                mode = match args.next().and_then(|v| v.into_string().ok()).as_deref() {
                    Some("tiny") => Mode::Tiny,
                    Some("fast") => Mode::Fast,
                    Some("balanced") => Mode::Balanced,
                    Some("full") => Mode::Full,
                    _ => return Err("expected --mode tiny, fast, balanced or full".into()),
                }
            }
            "--file" if file.is_none() => file = Some(args.next().ok_or("missing file path")?),
            "--" if text.is_none() => {
                text = Some(
                    args.next()
                        .ok_or("missing literal after --")?
                        .into_string()
                        .map_err(|_| "text must be UTF-8")?,
                );
                if args.next().is_some() {
                    return Err("expected one quoted text argument".into());
                }
                break;
            }
            opt if opt.starts_with('-') => return Err(format!("unexpected option {opt}").into()),
            _ if text.is_none() => text = Some(arg),
            _ => return Err("expected one quoted text argument".into()),
        }
    }
    let counter = Estimator::new(&model)?.with_mode(mode);
    let experimental = if use_v2 {
        let selected = match mode {
            Mode::Balanced => v2::Mode::Balanced,
            Mode::Fast => v2::Mode::Fast,
            Mode::Full => v2::Mode::Full,
            Mode::Tiny => v2::Mode::Tiny,
        };
        Some(v2::Estimator::from_family(counter.family()).with_mode(selected))
    } else {
        None
    };
    let input = match (text, file) {
        (Some(text), None) => text,
        (None, Some(path)) => fs::read_to_string(path)?,
        (None, None) => {
            let mut input = String::new();
            io::stdin().read_to_string(&mut input)?;
            input
        }
        _ => return Err("supply either TEXT or --file".into()),
    };
    match experimental {
        Some(c) => print_count(out, json, c.estimate(&input), c.mode().name()),
        None => print_count(out, json, counter.estimate(&input), mode.name()),
    }
}

fn print_count<M: Copy>(
    mut out: impl Write,
    json: bool,
    result: tocolo_light::Estimate<M>,
    mode: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    if json {
        // All string fields come from the fixed ASCII registry.
        writeln!(
            out,
            r#"{{"tokens":{},"quality":"{}","method":"{}","family":"{}","mode":"{}","sampled_bytes":{},"total_bytes":{},"sampled":{}}}"#,
            result.tokens,
            result.quality,
            result.method,
            result.family.name(),
            mode,
            result.sampled_bytes,
            result.total_bytes,
            result.sampled()
        )?;
    } else {
        writeln!(out, "{}", result.tokens)?;
    }
    Ok(())
}

fn main() -> ExitCode {
    match run(io::stdout().lock()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e)
            if e.downcast_ref::<io::Error>()
                .is_some_and(|e| e.kind() == io::ErrorKind::BrokenPipe) =>
        {
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("tocolo-light: {e}");
            ExitCode::from(2)
        }
    }
}
