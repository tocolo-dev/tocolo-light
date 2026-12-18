//! Use a private preview from a shell. The source text comes from standard input.
//! The command line is visible to other local processes. Keep examples public.
#![forbid(unsafe_code)]
use std::{
    env,
    io::{self, Read},
    process::ExitCode,
};
use tocolo_light_preview::{Estimator, FAMILY};

fn run() -> Result<(), &'static str> {
    let usage = "Usage: light-edit [--fast] START_BYTE END_BYTE REPLACEMENT < original.txt";
    let mut args = env::args_os().skip(1).peekable();
    let fast = args.peek().is_some_and(|v| v == "--fast");
    if fast {
        args.next();
    }
    let mut arg = || {
        args.next()
            .ok_or(usage)?
            .into_string()
            .map_err(|_| "Arguments must be valid UTF-8")
    };
    let start = arg()?.parse::<usize>().map_err(|_| usage)?;
    let end = arg()?.parse::<usize>().map_err(|_| usage)?;
    let replacement = arg()?;
    if args.next().is_some() {
        return Err(usage);
    }
    let mut input = String::new();
    io::stdin()
        .read_to_string(&mut input)
        .map_err(|_| "Input must be readable UTF-8")?;
    let model = Estimator::new(FAMILY).map_err(|_| "Unknown tokenizer family")?;
    let (before, answer, mode) = if fast {
        let original = model.draft_fast(&input);
        (
            original.tokens(),
            original.preview(start..end, &replacement),
            "steady-fast",
        )
    } else {
        let original = model.draft(&input);
        (
            original.tokens(),
            original.preview(start..end, &replacement),
            "steady",
        )
    };
    let tokens = answer.ok_or("Expected a valid byte range on UTF-8 character boundaries")?;
    let change = i128::from(tokens) - i128::from(before);
    let bytes = input.len() - (end - start) + replacement.len();
    println!(
        r#"{{"family":"{FAMILY}","quality":"estimate","method":"light-revised-machine-{mode}","mode":"{mode}","sampled":false,"sampled_bytes":{bytes},"total_bytes":{bytes},"original_tokens":{before},"tokens":{tokens},"change":{change}}}"#
    );
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("{message}");
            ExitCode::from(2)
        }
    }
}
