//! Local smoke-test CLI. Read only stdin so a prompt never enters the command line.
#![forbid(unsafe_code)]
use std::io::{self, BufRead, Read, Write};
use tocolo_light_preview::{
    Estimate, Estimator, FAMILY, Mode,
    media::{Counts, Detail, Part, Profile},
};

const GUIDE: &str = "Usage: light-preview [--model ID] [--fast | --stream]
                     [--image WIDTH HEIGHT DETAIL] [--audio FRAMES HZ]
                     [--video WIDTH HEIGHT DETAIL MS sound|silent]
Read UTF-8 from stdin. --stream appends each line including its line ending.
Media profiles require an explicit model ID. Detail is auto, low, medium, high or original.";

fn take(args: &mut impl Iterator<Item = String>) -> Result<String, &'static str> {
    args.next().ok_or("Missing option value")
}

fn number<T: std::str::FromStr>(
    args: &mut impl Iterator<Item = String>,
) -> Result<T, &'static str> {
    take(args)?
        .parse()
        .map_err(|_| "Expected an unsigned integer")
}

fn detail(args: &mut impl Iterator<Item = String>) -> Result<Detail, &'static str> {
    match take(args)?.as_str() {
        "auto" => Ok(Detail::Auto),
        "low" => Ok(Detail::Low),
        "medium" => Ok(Detail::Medium),
        "high" => Ok(Detail::High),
        "original" => Ok(Detail::Original),
        _ => Err("Unknown detail"),
    }
}

fn emit(w: &mut impl Write, e: Estimate, m: Counts) -> Result<(), &'static str> {
    let total = m
        .total()
        .ok()
        .and_then(|media| media.checked_add(e.tokens))
        .ok_or("Count overflow")?;
    writeln!(w, r#"{{"tokens":{total},"quality":"{}","method":"{}","family":"{}","mode":"{}","text_tokens":{},"sampled":{},"sampled_bytes":{},"total_bytes":{},"image_tokens":{},"audio_tokens":{},"video_tokens":{},"clipped_audio":{}}}"#,
        e.quality,e.method,e.family.name(),e.mode,e.tokens,e.sampled(),e.sampled_bytes,e.total_bytes,
        m.image,m.audio,m.video,m.clipped_audio).and_then(|_|w.flush()).map_err(|_|"Could not write estimate")
}

fn run() -> Result<(), &'static str> {
    let mut args = std::env::args().skip(1);
    let mut name = None;
    let mut parts = Vec::new();
    let mut mode = Mode::Balanced;
    let mut stream = false;
    while let Some(flag) = args.next() {
        match flag.as_str() {
            "--help" | "-h" => {
                println!("{GUIDE}\nBuilt-in family: {FAMILY}");
                return Ok(());
            }
            "--model" if name.is_none() => name = Some(take(&mut args)?),
            "--fast" if !stream && mode == Mode::Balanced => mode = Mode::Fast,
            "--stream" if mode == Mode::Balanced && !stream => stream = true,
            "--image" => parts.push(Part::Image {
                width: number(&mut args)?,
                height: number(&mut args)?,
                detail: detail(&mut args)?,
            }),
            "--audio" => parts.push(Part::Audio {
                frames: number(&mut args)?,
                rate: number(&mut args)?,
            }),
            "--video" => parts.push(Part::Video {
                width: number(&mut args)?,
                height: number(&mut args)?,
                detail: detail(&mut args)?,
                millis: number(&mut args)?,
                soundtrack: match take(&mut args)?.as_str() {
                    "sound" => true,
                    "silent" => false,
                    _ => return Err("Expected sound or silent"),
                },
            }),
            _ => return Err(GUIDE),
        }
    }
    let model = name.as_deref().unwrap_or(FAMILY);
    let estimator =
        Estimator::new(model).map_err(|_| "Unknown model or different tokenizer family")?;
    let mut media = Counts::default();
    if !parts.is_empty() {
        let profile = Profile::new(model).map_err(|_| "Media requires a supported model ID")?;
        for part in parts {
            let contribution = profile
                .count(part)
                .map_err(|_| "Invalid or unsupported metadata")?;
            media = media
                .plus(contribution)
                .map_err(|_| "Media count overflow")?;
        }
    }
    let mut input = io::stdin().lock();
    let mut output = io::stdout().lock();
    let mut s = String::new();
    if stream {
        let mut session = estimator.session();
        loop {
            s.clear();
            if input
                .read_line(&mut s)
                .map_err(|_| "Expected UTF-8 input")?
                == 0
            {
                break;
            }
            session.push(&s).ok_or("Byte count overflow")?;
            emit(&mut output, session.estimate(), media)?;
        }
    } else {
        input
            .read_to_string(&mut s)
            .map_err(|_| "Expected UTF-8 input")?;
        emit(&mut output, estimator.estimate(&s, mode), media)?;
    }
    Ok(())
}

fn main() {
    if let Err(message) = run() {
        eprintln!("{message}");
        std::process::exit(2)
    }
}
