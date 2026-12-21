//! Minimal dependency-free command line for a single UTF-8 text.
use std::{
    env, fs,
    io::{self, Read, Write},
    process::ExitCode,
};
#[cfg(feature = "v2")]
use tocolo_light::v2;
#[cfg(feature = "v3")]
use tocolo_light::v3;
use tocolo_light::{Estimator, Family, Mode};

const HELP: &str = "Estimate raw text tokens locally.

Usage: tocolo-light [--v2|--v3] [--model ID] [--mode tiny|fast|selective|balanced|full] [--loose] [--json] [TEXT]
       tocolo-light --v3 [--model ID] [--mode MODE] [--loose] [--json] --fits TOKENS [TEXT | --file PATH]
       tocolo-light --v3 [--model ID] [--loose] --truncate TOKENS [TEXT | --file PATH]
       tocolo-light [OPTIONS] --file PATH
       tocolo-light --families

Without TEXT or --file, reads all stdin including any trailing newline.
Use -- before a literal beginning with '-'. Defaults to o200k and balanced
(or universal and selective with --v3).
Use --v3 for the unified all-26 (+ universal) scorer with L2-resident context and selective mode.
Use --loose with --v3 to match future model snapshots by prefix and fall back to universal.
Use --v2 for the legacy second-generation Rust scorer.
--fits exits 0 when the estimate is within TOKENS, 1 when over budget, 2 on error.
All modes estimate. Full scans every byte. Chat framing and media are excluded.";

#[derive(Clone, Copy, PartialEq, Eq)]
enum Engine {
    V1,
    V2,
    V3,
}

#[derive(Clone, Copy)]
enum CliMode {
    Tiny,
    Fast,
    Selective,
    Balanced,
    Full,
}

fn run(mut out: impl Write) -> Result<bool, Box<dyn std::error::Error>> {
    let mut model: Option<String> = None;
    let mut loose = false;
    let mut cli_mode: Option<CliMode> = None;
    let mut json = false;
    let mut fits_budget: Option<u64> = None;
    let mut truncate_budget: Option<u64> = None;
    let mut engine = Engine::V1;
    let mut text = None;
    let mut file = None;
    let mut args = env::args_os().skip(1);
    while let Some(arg) = args.next() {
        let arg = arg.into_string().map_err(|_| "arguments must be UTF-8")?;
        match arg.as_str() {
            "-h" | "--help" => {
                writeln!(out, "{HELP}")?;
                return Ok(true);
            }
            "-V" | "--version" => {
                writeln!(out, "tocolo-light {}", env!("CARGO_PKG_VERSION"))?;
                return Ok(true);
            }
            "--families" => {
                writeln!(out, "{}", Family::NAMES.join("\n"))?;
                return Ok(true);
            }
            "--json" => json = true,
            "--loose" => loose = true,
            "--fits" => {
                let raw = args
                    .next()
                    .ok_or("missing token budget after --fits")?
                    .into_string()
                    .map_err(|_| "invalid token budget")?;
                fits_budget = Some(
                    raw.parse::<u64>()
                        .map_err(|_| "expected non-negative integer after --fits")?,
                );
            }
            "--truncate" => {
                let raw = args
                    .next()
                    .ok_or("missing token budget after --truncate")?
                    .into_string()
                    .map_err(|_| "invalid token budget")?;
                truncate_budget = Some(
                    raw.parse::<u64>()
                        .map_err(|_| "expected non-negative integer after --truncate")?,
                );
            }
            "--v2" => {
                if engine == Engine::V3 {
                    return Err("cannot combine --v2 and --v3".into());
                }
                engine = Engine::V2;
            }
            "--v3" => {
                if engine == Engine::V2 {
                    return Err("cannot combine --v2 and --v3".into());
                }
                engine = Engine::V3;
            }
            "-m" | "--model" => {
                model = Some(
                    args.next()
                        .ok_or("missing model")?
                        .into_string()
                        .map_err(|_| "invalid model name")?,
                );
            }
            "--mode" => {
                cli_mode = Some(
                    match args.next().and_then(|v| v.into_string().ok()).as_deref() {
                        Some("tiny") => CliMode::Tiny,
                        Some("fast") => CliMode::Fast,
                        Some("selective") => CliMode::Selective,
                        Some("balanced") => CliMode::Balanced,
                        Some("full") => CliMode::Full,
                        _ => {
                            return Err(
                                "expected --mode tiny, fast, selective, balanced or full".into()
                            );
                        }
                    },
                );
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
    // Validate option compatibility before reading stdin/file.
    if engine != Engine::V3 && matches!(cli_mode, Some(CliMode::Selective)) {
        return Err("--mode selective requires --v3".into());
    }
    if loose && engine != Engine::V3 {
        return Err("--loose requires --v3".into());
    }
    if fits_budget.is_some() && engine != Engine::V3 {
        return Err("--fits requires --v3".into());
    }
    if truncate_budget.is_some() {
        if engine != Engine::V3 {
            return Err("--truncate requires --v3".into());
        }
        if fits_budget.is_some() {
            return Err("cannot combine --truncate and --fits".into());
        }
        if json {
            return Err("cannot combine --truncate and --json".into());
        }
    }
    #[cfg(not(feature = "v2"))]
    if engine == Engine::V2 {
        return Err("binary was built without the v2 feature".into());
    }
    #[cfg(not(feature = "v3"))]
    if engine == Engine::V3 {
        return Err("binary was built without the v3 feature".into());
    }

    // Resolve model/profile before reading stdin/file.
    let v1_family = if engine != Engine::V3 {
        Some(match model.as_deref() {
            Some(m) => Family::resolve(m)?,
            None => Family::default(),
        })
    } else {
        None
    };
    #[cfg(feature = "v3")]
    let v3_profile = if engine == Engine::V3 {
        Some(match model.as_deref() {
            Some(m) if loose => v3::Profile::resolve_loose(m),
            Some(m) => v3::Profile::resolve(m)?,
            None => v3::Profile::Universal,
        })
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

    match engine {
        Engine::V1 => {
            let mode = match cli_mode.unwrap_or(CliMode::Balanced) {
                CliMode::Tiny => Mode::Tiny,
                CliMode::Fast => Mode::Fast,
                CliMode::Balanced => Mode::Balanced,
                CliMode::Full => Mode::Full,
                CliMode::Selective => unreachable!(),
            };
            let c = Estimator::from_family(v1_family.unwrap()).with_mode(mode);
            let r = c.estimate(&input);
            print_count(out, json, r, r.family.name(), mode.name())?;
            Ok(true)
        }
        #[cfg(feature = "v2")]
        Engine::V2 => {
            let mode = match cli_mode.unwrap_or(CliMode::Balanced) {
                CliMode::Tiny => v2::Mode::Tiny,
                CliMode::Fast => v2::Mode::Fast,
                CliMode::Balanced => v2::Mode::Balanced,
                CliMode::Full => v2::Mode::Full,
                CliMode::Selective => unreachable!(),
            };
            let c = v2::Estimator::from_family(v1_family.unwrap()).with_mode(mode);
            let r = c.estimate(&input);
            print_count(out, json, r, r.family.name(), mode.name())?;
            Ok(true)
        }
        #[cfg(not(feature = "v2"))]
        Engine::V2 => unreachable!(),
        #[cfg(feature = "v3")]
        Engine::V3 => {
            let mode = match cli_mode.unwrap_or(CliMode::Selective) {
                CliMode::Tiny => v3::Mode::Tiny,
                CliMode::Fast => v3::Mode::Fast,
                CliMode::Selective => v3::Mode::Selective,
                CliMode::Balanced => v3::Mode::Balanced,
                CliMode::Full => v3::Mode::Full,
            };
            let c = v3::Estimator::from_profile(v3_profile.unwrap()).with_mode(mode);
            if let Some(budget) = truncate_budget {
                let prefix = c.truncate(&input, budget);
                out.write_all(prefix.as_bytes())?;
                Ok(true)
            } else {
                let result = c.estimate(&input);
                print_count(out, json, result, result.family.name(), mode.name())?;
                Ok(fits_budget.is_none_or(|budget| result.tokens <= budget))
            }
        }
        #[cfg(not(feature = "v3"))]
        Engine::V3 => unreachable!(),
    }
}

fn print_count<M: Copy, F: Copy>(
    mut out: impl Write,
    json: bool,
    result: tocolo_light::Estimate<M, F>,
    family: &str,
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
            family,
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
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::from(1),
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
