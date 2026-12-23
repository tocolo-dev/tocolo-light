//! Minimal dependency-free command line for UTF-8 text, codebases, JSONL, chat/tools, and media.
#[cfg(any(feature = "v3", feature = "universal-only"))]
use std::{
    borrow::Cow,
    io::{BufRead, BufReader},
    path::Path,
};
use std::{
    env, fs,
    io::{self, Read, Write},
    path::PathBuf,
    process::ExitCode,
};
#[cfg(any(feature = "v3", feature = "universal-only"))]
use tocolo_light::{ChunkOptions, Message, SplitBoundary, Tool, v3};
use tocolo_light::{Family, media, v1};

const HELP: &str = "Estimate text, codebase, JSONL, chat/tool, and media tokens locally.

Usage: tocolo-light [--model ID] [--mode tiny|fast|selective|balanced|full] [--loose] [--json] [TEXT]
       tocolo-light [--model ID] [--mode MODE] [--loose] [--json] --fits TOKENS [TEXT | --file PATH]
       tocolo-light [--model ID] [--loose] --truncate TOKENS [--split BOUNDARY] [TEXT | --file PATH]
       tocolo-light [--model ID] [--loose] --chunks TOKENS [--overlap N] [--split BOUNDARY] [--json] [TEXT | --file PATH]
       tocolo-light [--model ID] [--mode MODE] [--loose] [--json] [--top N] --dir PATH [--dir PATH ...]
       tocolo-light [--model ID] [--mode MODE] [--loose] [--json] [--top N] --file PATH [--file PATH ...]
       tocolo-light [--model ID] [--mode MODE] [--loose] [--json] --lines [--file PATH]
       tocolo-light [--model ID] [--mode MODE] [--loose] [--json] --jsonl [--file PATH]
       tocolo-light [--mode MODE] [--json] --compare [TEXT | --file PATH]
       tocolo-light [--mode MODE] [--json] --range [--lines | --jsonl] [TEXT | --file PATH]
       tocolo-light [--model ID] [--mode MODE] [--loose] [--json] --chat [JSON | --file PATH]
       tocolo-light --model ID [--json] --media SPEC
       tocolo-light --v1 [--model ID] [--mode tiny|fast|balanced|full] [--json] [TEXT | --file PATH]
       tocolo-light --families

Split boundaries (--split): char (default), word, line, paragraph.
Media SPEC formats:
  image:WxH[:auto|low|medium|high|original]
  audio:FRAMES:RATE  or  audio:SECs:RATE   (e.g. audio:30s:16000)
  video:WxH:MILLIS[:auto|low|medium|high|original][:sound|nosound]

Chat JSON accepts [{\"role\":\"user\",\"content\":\"...\"}] or {\"messages\":[...],\"tools\":[...]}.
--dir recursively walks UTF-8 files (skipping .git, target, node_modules, dist, build, .venv, __pycache__).
Without TEXT, --file, or --dir, reads all stdin including any trailing newline.
Use -- before a literal beginning with '-'. Defaults to profile universal and mode selective.
--fits exits 0 when the estimate is within TOKENS, 1 when over budget, 2 on error.
With --fits, unreadable or invalid UTF-8 files make a scan incomplete (exit 2).";

#[derive(Clone, Copy, PartialEq, Eq)]
enum Engine {
    V1,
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

#[cfg(feature = "v3")]
const COMPARE_PROFILES: [(&str, &str); 11] = [
    ("universal", "10-frontier median"),
    ("o200k", "GPT-4o / 5 / 6"),
    ("claude-modern", "Claude 4.7 / 5.5"),
    ("gemini4", "Gemini 4"),
    ("gemma4", "Gemma 4 / Gemini 3.1+"),
    ("llama4", "Llama 4"),
    ("qwen4", "Qwen 4"),
    ("deepseek", "DeepSeek V3 / R1 / V4"),
    ("kimi", "Kimi K2.6"),
    ("grok", "Grok 4.5 / 4.7"),
    ("mistral-large", "Mistral Large 4"),
];

#[cfg(any(feature = "v3", feature = "universal-only"))]
const SKIP_DIRS: [&str; 7] = [
    ".git",
    "target",
    "node_modules",
    "dist",
    "build",
    ".venv",
    "__pycache__",
];

// A command such as `--lines --fits N | head` must finish counting, even
// after the reader closes stdout. Ordinary reports may still stop early.
struct CliOutput<W> {
    sink: W,
    checking_budget: bool,
    closed: bool,
}

impl<W: Write> Write for CliOutput<W> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        if !self.closed {
            match self.sink.write(buf) {
                Err(e) if e.kind() == io::ErrorKind::BrokenPipe => {
                    self.closed = true;
                    if !self.checking_budget {
                        return Err(e);
                    }
                }
                other => return other,
            }
        }
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        if self.closed {
            return Ok(());
        }
        match self.sink.flush() {
            Err(e) if e.kind() == io::ErrorKind::BrokenPipe => Ok(()),
            other => other,
        }
    }
}

fn run(out: &mut io::BufWriter<CliOutput<impl Write>>) -> Result<bool, Box<dyn std::error::Error>> {
    let mut model: Option<String> = None;
    let mut loose = false;
    let mut cli_mode: Option<CliMode> = None;
    let mut json = false;
    let mut compare = false;
    let mut range = false;
    let mut chat = false;
    let mut lines_mode = false;
    let mut jsonl_mode = false;
    let mut top_n: Option<usize> = None;
    let mut chunks_budget: Option<u64> = None;
    let mut overlap_tokens: Option<u64> = None;
    let mut split_raw: Option<String> = None;
    let mut media_spec: Option<String> = None;
    let mut fits_budget: Option<u64> = None;
    let mut truncate_budget: Option<u64> = None;
    let mut explicit_engine: Option<Engine> = None;
    let mut text = None;
    let mut files: Vec<PathBuf> = Vec::new();
    let mut dirs: Vec<PathBuf> = Vec::new();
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
            "--compare" => compare = true,
            "--range" => range = true,
            "--chat" => chat = true,
            "--lines" => lines_mode = true,
            "--jsonl" => jsonl_mode = true,
            "--top" => {
                let raw = args
                    .next()
                    .ok_or("missing count after --top")?
                    .into_string()
                    .map_err(|_| "invalid --top count")?;
                top_n = Some(
                    raw.parse::<usize>()
                        .map_err(|_| "expected non-negative integer after --top")?,
                );
            }
            "--chunks" => {
                let raw = args
                    .next()
                    .ok_or("missing token budget after --chunks")?
                    .into_string()
                    .map_err(|_| "invalid --chunks budget")?;
                chunks_budget = Some(
                    raw.parse::<u64>()
                        .map_err(|_| "expected non-negative integer after --chunks")?,
                );
            }
            "--overlap" => {
                let raw = args
                    .next()
                    .ok_or("missing token count after --overlap")?
                    .into_string()
                    .map_err(|_| "invalid --overlap count")?;
                overlap_tokens = Some(
                    raw.parse::<u64>()
                        .map_err(|_| "expected non-negative integer after --overlap")?,
                );
            }
            "--split" => {
                split_raw = Some(
                    args.next()
                        .ok_or("missing boundary after --split")?
                        .into_string()
                        .map_err(|_| "invalid --split boundary")?,
                );
            }
            "--media" => {
                media_spec = Some(
                    args.next()
                        .ok_or("missing spec after --media")?
                        .into_string()
                        .map_err(|_| "invalid --media spec")?,
                );
            }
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
            "--v1" => {
                if explicit_engine == Some(Engine::V3) {
                    return Err("cannot combine --v1 and --v3".into());
                }
                explicit_engine = Some(Engine::V1);
            }
            "--v3" => {
                if explicit_engine == Some(Engine::V1) {
                    return Err("cannot combine --v1 and --v3".into());
                }
                explicit_engine = Some(Engine::V3);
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
            "--file" => {
                files.push(PathBuf::from(
                    args.next().ok_or("missing file path after --file")?,
                ));
            }
            "--dir" => {
                dirs.push(PathBuf::from(
                    args.next().ok_or("missing directory path after --dir")?,
                ));
            }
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

    out.get_mut().checking_budget = fits_budget.is_some();
    if let Some(spec) = media_spec {
        if compare
            || range
            || chat
            || lines_mode
            || jsonl_mode
            || chunks_budget.is_some()
            || truncate_budget.is_some()
            || text.is_some()
            || !files.is_empty()
            || !dirs.is_empty()
            || explicit_engine == Some(Engine::V1)
            || cli_mode.is_some()
            || loose
            || top_n.is_some()
            || split_raw.is_some()
            || overlap_tokens.is_some()
        {
            return Err("--media cannot be combined with text, files, dirs, --v1, --mode, --loose, --top, --split, --overlap, chat, compare, range, lines, jsonl, chunks, or truncate".into());
        }
        let model_id = model
            .as_deref()
            .ok_or("--media requires --model with a specific multimodal model ID")?;
        let profile = media::Profile::new(model_id)?;
        let part = parse_media_spec(&spec)?;
        let counts = profile.count(part)?;
        let total = counts.total()?;
        if json {
            writeln!(
                out,
                r#"{{"total":{},"image":{},"audio":{},"video":{},"clipped_audio":{},"profile":"{}","method":"{}"}}"#,
                total,
                counts.image,
                counts.audio,
                counts.video,
                counts.clipped_audio,
                profile.name(),
                media::METHOD
            )?;
        } else {
            writeln!(out, "{total}")?;
        }
        return Ok(fits_budget.is_none_or(|budget| total <= budget));
    }

    if top_n.is_some() && dirs.is_empty() && files.is_empty() {
        return Err("--top requires --dir or --file".into());
    }
    if overlap_tokens.is_some() && chunks_budget.is_none() {
        return Err("--overlap requires --chunks".into());
    }
    if split_raw.is_some() && chunks_budget.is_none() && truncate_budget.is_none() {
        return Err("--split requires --chunks or --truncate".into());
    }

    let multi_file = !dirs.is_empty() || files.len() > 1 || top_n.is_some();
    if text.is_some() && (!files.is_empty() || !dirs.is_empty()) {
        return Err("supply either TEXT or --file/--dir".into());
    }

    let default_engine = if cfg!(any(feature = "v3", feature = "universal-only")) {
        Engine::V3
    } else {
        Engine::V1
    };
    let engine = explicit_engine.unwrap_or(default_engine);

    let range_batch = range && (lines_mode || jsonl_mode);
    let special_count = usize::from(compare)
        + usize::from(range && !range_batch)
        + usize::from(chat)
        + usize::from(lines_mode)
        + usize::from(jsonl_mode)
        + usize::from(chunks_budget.is_some())
        + usize::from(truncate_budget.is_some());
    if special_count > 1 {
        return Err(
            "cannot combine --compare, --range, --chat, --lines, --jsonl, --chunks, and --truncate"
                .into(),
        );
    }
    if multi_file && special_count > 0 {
        return Err(
            "cannot combine --dir / multiple --file / --top with single-input modes".into(),
        );
    }

    if engine == Engine::V1 {
        if matches!(cli_mode, Some(CliMode::Selective)) {
            return Err("--mode selective is not supported with --v1".into());
        }
        if loose
            || fits_budget.is_some()
            || truncate_budget.is_some()
            || chunks_budget.is_some()
            || compare
            || range
            || chat
            || lines_mode
            || jsonl_mode
            || multi_file
        {
            return Err("requested flag is not supported with --v1".into());
        }
    } else if truncate_budget.is_some() {
        if fits_budget.is_some() {
            return Err("cannot combine --truncate and --fits".into());
        }
        if json {
            return Err("cannot combine --truncate and --json".into());
        }
    } else if chunks_budget.is_some() && fits_budget.is_some() {
        return Err("cannot combine --chunks and --fits".into());
    } else if (compare || range) && (model.is_some() || loose || fits_budget.is_some()) {
        return Err(
            "--compare and --range cannot be combined with --model, --loose, or --fits".into(),
        );
    }

    #[cfg(not(any(feature = "v3", feature = "universal-only")))]
    if engine == Engine::V3 {
        return Err("binary was built without v3 or universal-only feature".into());
    }

    let v1_family = if engine == Engine::V1 {
        Some(match model.as_deref() {
            Some(m) => Family::resolve(m)?,
            None => Family::default(),
        })
    } else {
        None
    };

    #[cfg(any(feature = "v3", feature = "universal-only"))]
    let v3_profile = if engine == Engine::V3 {
        Some(match model.as_deref() {
            Some(m) if loose => v3::Profile::resolve_loose(m),
            Some(m) => v3::Profile::resolve(m)?,
            None => v3::Profile::Universal,
        })
    } else {
        None
    };

    #[cfg(any(feature = "v3", feature = "universal-only"))]
    let boundary = match split_raw.as_deref() {
        None | Some("char") => SplitBoundary::Char,
        Some("word") => SplitBoundary::Word,
        Some("line") => SplitBoundary::Line,
        Some("paragraph") => SplitBoundary::Paragraph,
        Some(other) => {
            return Err(format!(
                "invalid --split {other:?} (expected char, word, line, or paragraph)"
            )
            .into());
        }
    };
    #[cfg(not(any(feature = "v3", feature = "universal-only")))]
    let _ = (split_raw, overlap_tokens);

    // Multi-file / directory profiler mode
    #[cfg(any(feature = "v3", feature = "universal-only"))]
    if multi_file {
        let mode = cli_mode_to_v3(cli_mode.unwrap_or(CliMode::Selective));
        let c = v3::Estimator::from_profile(v3_profile.unwrap()).with_mode(mode);
        for f in &files {
            if fs::metadata(f)?.is_dir() {
                return Err(
                    format!("--file path is a directory (use --dir): {}", f.display()).into(),
                );
            }
        }
        let mut all_paths = files;
        let mut skipped_dirs = 0usize;
        for d in &dirs {
            collect_dir_files(d, &mut all_paths, &mut skipped_dirs)?;
        }
        all_paths.sort();
        all_paths.dedup();
        let (mut rows, skipped_files, total_tokens) = score_paths(c, &all_paths);
        let skipped = skipped_files.saturating_add(skipped_dirs);
        if skipped > 0 && fits_budget.is_some() {
            return Err(format!(
                "cannot check budget after skipping {skipped} unreadable or invalid UTF-8 entries"
            )
            .into());
        }
        if top_n.is_some() {
            rows.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        }
        let counted = rows.len();
        if let Some(limit) = top_n {
            rows.truncate(limit);
        }
        if json {
            write!(
                out,
                r#"{{"total":{},"files_counted":{},"files_skipped":{},"family":"{}","mode":"{}","files":["#,
                total_tokens,
                counted,
                skipped,
                c.profile().name(),
                mode.name()
            )?;
            for (i, (path, tok, bytes)) in rows.iter().enumerate() {
                if i > 0 {
                    write!(out, ",")?;
                }
                write!(
                    out,
                    r#"{{"path":{},"tokens":{},"bytes":{}}}"#,
                    json_escape(path),
                    tok,
                    bytes
                )?;
            }
            writeln!(out, "]}}")?;
        } else {
            writeln!(out, "{:>10}  {:>6}  Path", "Tokens", "Share")?;
            let denom = total_tokens.max(1) as f64;
            for (path, tok, _) in &rows {
                let pct = (*tok as f64) * 100.0 / denom;
                writeln!(out, "{tok:>10}  {pct:>5.1}%  {}", display_line(path))?;
            }
            writeln!(
                out,
                "{total_tokens:>10}  100.0%  total ({counted} files, {skipped} skipped)"
            )?;
        }
        return Ok(fits_budget.is_none_or(|budget| total_tokens <= budget));
    }

    // Streaming --lines and --jsonl modes (zero per-line heap allocation + L2-tiled batching,
    // including --range --lines and --range --jsonl via micro-batched tokens_range_batch_into)
    #[cfg(any(feature = "v3", feature = "universal-only"))]
    if lines_mode || jsonl_mode {
        let mode = cli_mode_to_v3(cli_mode.unwrap_or(CliMode::Selective));
        let mut reader: Box<dyn BufRead> = match (text, files.first()) {
            (Some(inline), None) => Box::new(io::Cursor::new(inline.into_bytes())),
            (None, Some(path)) => {
                Box::new(BufReader::with_capacity(64 * 1024, fs::File::open(path)?))
            }
            (None, None) => Box::new(BufReader::with_capacity(64 * 1024, io::stdin().lock())),
            _ => return Err("supply either TEXT or --file".into()),
        };
        const LINE_BATCH: usize = 512;
        const SLAB_LIMIT: usize = 1 << 20;
        let mut slab = String::with_capacity(64 * 1024);
        let mut ranges = [(0usize, 0usize); LINE_BATCH];

        if range {
            let zero_r = v3::TokenRange {
                low: 0,
                median: 0,
                high: 0,
            };
            let mut r_counts = [zero_r; LINE_BATCH];
            let mut count = 0usize;
            let mut total_low = 0u64;
            let mut total_med = 0u64;
            let mut total_high = 0u64;
            let mut min_med = u64::MAX;
            let mut max_med = 0u64;
            if jsonl_mode {
                #[derive(Clone, Copy)]
                enum RangeSlot {
                    Slab(usize, usize),
                    Escaped(usize, usize),
                    Direct(v3::TokenRange),
                }
                let mut escaped_slab = String::new();
                let mut slots = [RangeSlot::Direct(zero_r); LINE_BATCH];
                let mut batch_indices = [0usize; LINE_BATCH];
                loop {
                    slab.clear();
                    escaped_slab.clear();
                    let mut rec_len = 0usize;
                    let mut text_len = 0usize;
                    while rec_len < LINE_BATCH {
                        let start = slab.len();
                        let read = reader.read_line(&mut slab)?;
                        if read == 0 {
                            break;
                        }
                        let line = &slab[start..];
                        if line.trim().trim_start_matches('\u{FEFF}').trim().is_empty() {
                            slab.truncate(start);
                            continue;
                        }
                        match parse_jsonl_range_record(mode, line)? {
                            JsonlRangeRecord::Span(rs, re) => {
                                slots[rec_len] = RangeSlot::Slab(start + rs, start + re);
                                batch_indices[text_len] = rec_len;
                                text_len += 1;
                            }
                            JsonlRangeRecord::Owned(s) => {
                                let es = escaped_slab.len();
                                escaped_slab.push_str(&s);
                                let ee = escaped_slab.len();
                                slots[rec_len] = RangeSlot::Escaped(es, ee);
                                batch_indices[text_len] = rec_len;
                                text_len += 1;
                            }
                            JsonlRangeRecord::Counted(tr) => {
                                slots[rec_len] = RangeSlot::Direct(tr);
                            }
                        }
                        rec_len += 1;
                        if slab.len() + escaped_slab.len() >= SLAB_LIMIT {
                            break;
                        }
                    }
                    if rec_len == 0 {
                        break;
                    }
                    if text_len > 0 {
                        let mut slices = [""; LINE_BATCH];
                        for (j, &idx) in batch_indices[..text_len].iter().enumerate() {
                            slices[j] = match slots[idx] {
                                RangeSlot::Slab(s, e) => &slab[s..e],
                                RangeSlot::Escaped(s, e) => &escaped_slab[s..e],
                                RangeSlot::Direct(_) => unreachable!(),
                            };
                        }
                        let n = v3::tokens_range_batch_into(
                            &slices[..text_len],
                            mode,
                            &mut r_counts[..text_len],
                        );
                        for j in 0..n {
                            slots[batch_indices[j]] = RangeSlot::Direct(r_counts[j]);
                        }
                    }
                    for &slot in &slots[..rec_len] {
                        let RangeSlot::Direct(tr) = slot else {
                            unreachable!();
                        };
                        count += 1;
                        total_low = total_low.saturating_add(tr.low);
                        total_med = total_med.saturating_add(tr.median);
                        total_high = total_high.saturating_add(tr.high);
                        min_med = min_med.min(tr.median);
                        max_med = max_med.max(tr.median);
                        if !json {
                            writeln!(out, "{} {} {}", tr.low, tr.median, tr.high)?;
                        }
                    }
                }
            } else {
                loop {
                    slab.clear();
                    let mut batch_len = 0usize;
                    while batch_len < LINE_BATCH {
                        let start = slab.len();
                        let read = reader.read_line(&mut slab)?;
                        if read == 0 {
                            break;
                        }
                        let mut end = slab.len();
                        if end > start && slab.as_bytes()[end - 1] == b'\n' {
                            end -= 1;
                            if end > start && slab.as_bytes()[end - 1] == b'\r' {
                                end -= 1;
                            }
                        }
                        ranges[batch_len] = (start, end);
                        batch_len += 1;
                        if slab.len() >= SLAB_LIMIT {
                            break;
                        }
                    }
                    if batch_len == 0 {
                        break;
                    }
                    let mut slices = [""; LINE_BATCH];
                    for (slot, &(s, e)) in slices.iter_mut().zip(&ranges[..batch_len]) {
                        *slot = &slab[s..e];
                    }
                    let n = v3::tokens_range_batch_into(
                        &slices[..batch_len],
                        mode,
                        &mut r_counts[..batch_len],
                    );
                    for &tr in &r_counts[..n] {
                        count += 1;
                        total_low = total_low.saturating_add(tr.low);
                        total_med = total_med.saturating_add(tr.median);
                        total_high = total_high.saturating_add(tr.high);
                        min_med = min_med.min(tr.median);
                        max_med = max_med.max(tr.median);
                        if !json {
                            writeln!(out, "{} {} {}", tr.low, tr.median, tr.high)?;
                        }
                    }
                }
            }
            if json {
                let min_out = if count == 0 { 0 } else { min_med };
                let key = if jsonl_mode { "records" } else { "lines" };
                writeln!(
                    out,
                    r#"{{"{}":{},"total_low":{},"total_median":{},"total_high":{},"min_median":{},"max_median":{},"mode":"{}","method":"{}"}}"#,
                    key,
                    count,
                    total_low,
                    total_med,
                    total_high,
                    min_out,
                    max_med,
                    mode.name(),
                    v3::METHOD
                )?;
            }
            return Ok(true);
        }

        let c = v3::Estimator::from_profile(v3_profile.unwrap()).with_mode(mode);
        let mut count = 0usize;
        let mut total = 0u64;
        let mut min_v = u64::MAX;
        let mut max_v = 0u64;
        let mut counts = [0u64; LINE_BATCH];
        if jsonl_mode {
            #[derive(Clone, Copy)]
            enum JsonlSlot {
                Slab(usize, usize),
                Escaped(usize, usize),
                Direct(u64),
            }
            let mut escaped_slab = String::new();
            let mut slots = [JsonlSlot::Direct(0); LINE_BATCH];
            let mut batch_indices = [0usize; LINE_BATCH];
            loop {
                slab.clear();
                escaped_slab.clear();
                let mut rec_len = 0usize;
                let mut text_len = 0usize;
                while rec_len < LINE_BATCH {
                    let start = slab.len();
                    let read = reader.read_line(&mut slab)?;
                    if read == 0 {
                        break;
                    }
                    let line = &slab[start..];
                    if line.trim().trim_start_matches('\u{FEFF}').trim().is_empty() {
                        slab.truncate(start);
                        continue;
                    }
                    match parse_jsonl_record(c, line)? {
                        JsonlRecord::Span(rs, re) => {
                            slots[rec_len] = JsonlSlot::Slab(start + rs, start + re);
                            batch_indices[text_len] = rec_len;
                            text_len += 1;
                        }
                        JsonlRecord::Owned(s) => {
                            let es = escaped_slab.len();
                            escaped_slab.push_str(&s);
                            let ee = escaped_slab.len();
                            slots[rec_len] = JsonlSlot::Escaped(es, ee);
                            batch_indices[text_len] = rec_len;
                            text_len += 1;
                        }
                        JsonlRecord::Counted(tok) => {
                            slots[rec_len] = JsonlSlot::Direct(tok);
                        }
                    }
                    rec_len += 1;
                    if slab.len() + escaped_slab.len() >= SLAB_LIMIT {
                        break;
                    }
                }
                if rec_len == 0 {
                    break;
                }
                if text_len > 0 {
                    let mut slices = [""; LINE_BATCH];
                    for (j, &idx) in batch_indices[..text_len].iter().enumerate() {
                        slices[j] = match slots[idx] {
                            JsonlSlot::Slab(s, e) => &slab[s..e],
                            JsonlSlot::Escaped(s, e) => &escaped_slab[s..e],
                            JsonlSlot::Direct(_) => unreachable!(),
                        };
                    }
                    let n = c.tokens_batch_into(&slices[..text_len], &mut counts[..text_len]);
                    for j in 0..n {
                        slots[batch_indices[j]] = JsonlSlot::Direct(counts[j]);
                    }
                }
                for &slot in &slots[..rec_len] {
                    let JsonlSlot::Direct(tok) = slot else {
                        unreachable!();
                    };
                    count += 1;
                    total = total.saturating_add(tok);
                    min_v = min_v.min(tok);
                    max_v = max_v.max(tok);
                    if !json {
                        writeln!(out, "{tok}")?;
                    }
                }
            }
        } else {
            loop {
                slab.clear();
                let mut batch_len = 0usize;
                while batch_len < LINE_BATCH {
                    let start = slab.len();
                    let read = reader.read_line(&mut slab)?;
                    if read == 0 {
                        break;
                    }
                    let mut end = slab.len();
                    if end > start && slab.as_bytes()[end - 1] == b'\n' {
                        end -= 1;
                        if end > start && slab.as_bytes()[end - 1] == b'\r' {
                            end -= 1;
                        }
                    }
                    ranges[batch_len] = (start, end);
                    batch_len += 1;
                    if slab.len() >= SLAB_LIMIT {
                        break;
                    }
                }
                if batch_len == 0 {
                    break;
                }
                let mut slices = [""; LINE_BATCH];
                for (slot, &(s, e)) in slices.iter_mut().zip(&ranges[..batch_len]) {
                    *slot = &slab[s..e];
                }
                let n = c.tokens_batch_into(&slices[..batch_len], &mut counts[..batch_len]);
                for &tok in &counts[..n] {
                    count += 1;
                    total = total.saturating_add(tok);
                    min_v = min_v.min(tok);
                    max_v = max_v.max(tok);
                    if !json {
                        writeln!(out, "{tok}")?;
                    }
                }
            }
        }
        if json {
            let min_out = if count == 0 { 0 } else { min_v };
            let key = if jsonl_mode { "records" } else { "lines" };
            writeln!(
                out,
                r#"{{"{}":{},"total":{},"min":{},"max":{},"family":"{}","mode":"{}"}}"#,
                key,
                count,
                total,
                min_out,
                max_v,
                c.profile().name(),
                mode.name()
            )?;
        }
        return Ok(fits_budget.is_none_or(|budget| total <= budget));
    }

    let input = match (text, files.into_iter().next()) {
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
                CliMode::Tiny => v1::Mode::Tiny,
                CliMode::Fast => v1::Mode::Fast,
                CliMode::Balanced => v1::Mode::Balanced,
                CliMode::Full => v1::Mode::Full,
                CliMode::Selective => unreachable!(),
            };
            let c = v1::Estimator::from_family(v1_family.unwrap()).with_mode(mode);
            let r = c.estimate(&input);
            print_count(out, json, r, r.family.name(), mode.name())?;
            Ok(true)
        }
        #[cfg(any(feature = "v3", feature = "universal-only"))]
        Engine::V3 => {
            let mode = cli_mode_to_v3(cli_mode.unwrap_or(CliMode::Selective));
            if range {
                let r = v3::tokens_range_with_mode(&input, mode);
                if json {
                    writeln!(
                        out,
                        r#"{{"low":{},"median":{},"high":{},"mode":"{}","method":"{}"}}"#,
                        r.low,
                        r.median,
                        r.high,
                        mode.name(),
                        v3::METHOD
                    )?;
                } else {
                    writeln!(out, "{} {} {}", r.low, r.median, r.high)?;
                }
                return Ok(true);
            }
            if compare {
                #[cfg(not(feature = "v3"))]
                return Err("--compare requires the full v3 feature".into());
                #[cfg(feature = "v3")]
                {
                    let r = v3::tokens_range_with_mode(&input, mode);
                    let chars_div_4 = (input.chars().count() as u64).div_ceil(4);
                    if json {
                        write!(
                            out,
                            r#"{{"mode":"{}","method":"{}","low":{},"median":{},"high":{},"chars_div_4":{},"profiles":{{"#,
                            mode.name(),
                            v3::METHOD,
                            r.low,
                            r.median,
                            r.high,
                            chars_div_4
                        )?;
                        for (i, (name, _)) in COMPARE_PROFILES.iter().enumerate() {
                            let p = v3::Profile::resolve(name).unwrap();
                            let n = v3::Estimator::from_profile(p)
                                .with_mode(mode)
                                .tokens(&input);
                            if i > 0 {
                                write!(out, ",")?;
                            }
                            write!(out, r#""{name}":{n}"#)?;
                        }
                        writeln!(out, "}}}}")?;
                    } else {
                        writeln!(out, "{:<15} {:>10}  Notes", "Profile", "Tokens")?;
                        for (name, note) in COMPARE_PROFILES {
                            let p = v3::Profile::resolve(name).unwrap();
                            let n = v3::Estimator::from_profile(p)
                                .with_mode(mode)
                                .tokens(&input);
                            writeln!(out, "{name:<15} {n:>10}  {note}")?;
                        }
                        writeln!(out, "{:<15} {:>10}  Naive baseline", "chars/4", chars_div_4)?;
                        writeln!(
                            out,
                            "\nFrontier spread: {} - {} (median {})",
                            r.low, r.high, r.median
                        )?;
                    }
                    return Ok(true);
                }
            }
            let c = v3::Estimator::from_profile(v3_profile.unwrap()).with_mode(mode);
            if chat {
                let parsed = parse_chat_payload(&input)?;
                let borrowed_msgs: Vec<Message<'_>> = parsed
                    .messages
                    .iter()
                    .map(|m| Message {
                        role: &m.role,
                        content: &m.content,
                        name: m.name.as_deref(),
                    })
                    .collect();
                let borrowed_tools: Vec<Tool<'_>> = parsed
                    .tools
                    .iter()
                    .map(|t| Tool {
                        name: &t.name,
                        description: &t.description,
                        parameters_json: &t.parameters_json,
                    })
                    .collect();
                let est = c.chat_estimate(borrowed_msgs);
                let tool_tokens = c.tools_tokens(borrowed_tools);
                let grand_total = est.tokens.saturating_add(tool_tokens);
                if json {
                    if parsed.tools.is_empty() {
                        writeln!(
                            out,
                            r#"{{"tokens":{},"message_count":{},"framing_tokens":{},"total_bytes":{},"family":"{}","mode":"{}","quality":"{}","method":"{}"}}"#,
                            est.tokens,
                            est.message_count,
                            est.framing_tokens,
                            est.total_bytes,
                            est.family.name(),
                            mode.name(),
                            est.quality,
                            est.method
                        )?;
                    } else {
                        writeln!(
                            out,
                            r#"{{"tokens":{},"chat_tokens":{},"tool_tokens":{},"tool_count":{},"message_count":{},"framing_tokens":{},"total_bytes":{},"family":"{}","mode":"{}","quality":"{}","method":"{}"}}"#,
                            grand_total,
                            est.tokens,
                            tool_tokens,
                            parsed.tools.len(),
                            est.message_count,
                            est.framing_tokens,
                            est.total_bytes,
                            est.family.name(),
                            mode.name(),
                            est.quality,
                            est.method
                        )?;
                    }
                } else {
                    writeln!(out, "{grand_total}")?;
                }
                return Ok(fits_budget.is_none_or(|budget| grand_total <= budget));
            }
            if let Some(max_tok) = chunks_budget {
                let ov = overlap_tokens.unwrap_or(0);
                let eff_ov = if max_tok == 0 { 0 } else { ov.min(max_tok - 1) };
                let opts = ChunkOptions::new(max_tok)
                    .with_overlap(ov)
                    .with_boundary(boundary);
                let parts = c.chunks_with(&input, opts);
                if json {
                    write!(
                        out,
                        r#"{{"max_tokens":{},"overlap_tokens":{},"boundary":"{}","family":"{}","chunks":["#,
                        max_tok,
                        eff_ov,
                        boundary.name(),
                        c.profile().name()
                    )?;
                    let mut count = 0usize;
                    for ch in parts {
                        if count > 0 {
                            write!(out, ",")?;
                        }
                        write!(out, "{}", json_escape(ch))?;
                        count += 1;
                    }
                    writeln!(out, r#"],"count":{count}}}"#)?;
                } else {
                    let full = c.with_mode(v3::Mode::Full);
                    for (i, ch) in parts.enumerate() {
                        writeln!(out, "--- chunk {} ({} tokens) ---", i + 1, full.tokens(ch))?;
                        out.write_all(ch.as_bytes())?;
                        if !ch.ends_with('\n') {
                            writeln!(out)?;
                        }
                    }
                }
                return Ok(true);
            }
            if let Some(budget) = truncate_budget {
                let prefix = c.truncate_at(&input, budget, boundary);
                out.write_all(prefix.as_bytes())?;
                Ok(true)
            } else {
                let result = c.estimate(&input);
                print_count(out, json, result, result.family.name(), mode.name())?;
                Ok(fits_budget.is_none_or(|budget| result.tokens <= budget))
            }
        }
        #[cfg(not(any(feature = "v3", feature = "universal-only")))]
        Engine::V3 => unreachable!(),
    }
}

#[cfg(any(feature = "v3", feature = "universal-only"))]
fn cli_mode_to_v3(m: CliMode) -> v3::Mode {
    match m {
        CliMode::Tiny => v3::Mode::Tiny,
        CliMode::Fast => v3::Mode::Fast,
        CliMode::Selective => v3::Mode::Selective,
        CliMode::Balanced => v3::Mode::Balanced,
        CliMode::Full => v3::Mode::Full,
    }
}

#[cfg(any(feature = "v3", feature = "universal-only"))]
fn read_utf8_file(path: &Path) -> io::Result<String> {
    let mut f = fs::File::open(path)?;
    let meta_len = f.metadata().map(|m| m.len()).unwrap_or(0);
    if meta_len > 65_536 {
        let mut head = [0u8; 8192];
        let n = f.read(&mut head)?;
        if let Err(err) = std::str::from_utf8(&head[..n])
            && err.error_len().is_some()
        {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "invalid UTF-8"));
        }
        let mut buf = Vec::with_capacity((meta_len as usize).min(16 * 1024 * 1024));
        buf.extend_from_slice(&head[..n]);
        f.read_to_end(&mut buf)?;
        return String::from_utf8(buf)
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "invalid UTF-8"));
    }
    let mut s = String::new();
    f.read_to_string(&mut s)?;
    Ok(s)
}

#[cfg(any(feature = "v3", feature = "universal-only"))]
fn score_paths(c: v3::Estimator, paths: &[PathBuf]) -> (Vec<(String, u64, usize)>, usize, u64) {
    let score_slice = |slice: &[PathBuf]| -> (Vec<(String, u64, usize)>, usize, u64) {
        let mut rows = Vec::with_capacity(slice.len());
        let mut skipped = 0usize;
        let mut total = 0u64;
        for path in slice {
            match read_utf8_file(path) {
                Ok(content) => {
                    let tok = c.tokens(&content);
                    total = total.saturating_add(tok);
                    rows.push((path.to_string_lossy().into_owned(), tok, content.len()));
                }
                Err(_) => skipped += 1,
            }
        }
        (rows, skipped, total)
    };
    let workers = if paths.len() >= 32 {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .min(paths.len() / 16)
            .max(1)
    } else {
        1
    };
    if workers <= 1 {
        return score_slice(paths);
    }
    let chunk_len = paths.len().div_ceil(workers);
    let parts: Vec<_> = std::thread::scope(|scope| {
        // A host may allow fewer threads than its CPU count suggests.
        // Keep the remaining slices on the caller when spawning fails.
        let mut handles = Vec::with_capacity(workers);
        let mut rest = paths;
        while rest.len() > chunk_len {
            let (chunk, tail) = rest.split_at(chunk_len);
            match std::thread::Builder::new().spawn_scoped(scope, move || score_slice(chunk)) {
                Ok(handle) => handles.push(handle),
                Err(_) => break,
            }
            rest = tail;
        }
        let last = score_slice(rest);
        let mut parts: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();
        parts.push(last);
        parts
    });
    let mut rows = Vec::with_capacity(paths.len());
    let mut skipped = 0usize;
    let mut total = 0u64;
    for (part_rows, part_skipped, part_total) in parts {
        rows.extend(part_rows);
        skipped += part_skipped;
        total = total.saturating_add(part_total);
    }
    (rows, skipped, total)
}

#[cfg(any(feature = "v3", feature = "universal-only"))]
fn collect_dir_files(dir: &Path, out: &mut Vec<PathBuf>, skipped: &mut usize) -> io::Result<()> {
    // Drain one directory at a time. A deep hierarchy must not consume a
    // stack frame and an open directory descriptor for every ancestor.
    let mut pending = vec![dir.to_path_buf()];
    while let Some(next) = pending.pop() {
        let entries = match fs::read_dir(&next) {
            Ok(it) => it,
            Err(err) if next == dir => return Err(err),
            Err(_) => {
                *skipped += 1;
                continue;
            }
        };
        for entry in entries {
            let Ok(entry) = entry else {
                *skipped += 1;
                continue;
            };
            let Ok(file_type) = entry.file_type() else {
                *skipped += 1;
                continue;
            };
            if file_type.is_dir() {
                if entry
                    .file_name()
                    .to_str()
                    .is_some_and(|name| SKIP_DIRS.contains(&name))
                {
                    continue;
                }
                pending.push(entry.path());
            } else if file_type.is_file() {
                out.push(entry.path());
            }
        }
    }
    Ok(())
}

#[cfg(any(feature = "v3", feature = "universal-only"))]
fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                use std::fmt::Write as _;
                let _ = write!(&mut out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn parse_detail(raw: &str) -> Result<media::Detail, Box<dyn std::error::Error>> {
    match raw.to_ascii_lowercase().as_str() {
        "auto" => Ok(media::Detail::Auto),
        "low" => Ok(media::Detail::Low),
        "medium" => Ok(media::Detail::Medium),
        "high" => Ok(media::Detail::High),
        "original" => Ok(media::Detail::Original),
        _ => Err(
            format!("invalid detail {raw:?} (expected auto, low, medium, high, original)").into(),
        ),
    }
}

fn parse_dims(raw: &str) -> Result<(u32, u32), Box<dyn std::error::Error>> {
    let (w, h) = raw
        .split_once('x')
        .or_else(|| raw.split_once('X'))
        .ok_or("expected WxH dimensions (e.g. 2048x2048)")?;
    Ok((
        w.parse::<u32>().map_err(|_| "invalid width")?,
        h.parse::<u32>().map_err(|_| "invalid height")?,
    ))
}

fn parse_media_spec(spec: &str) -> Result<media::Part, Box<dyn std::error::Error>> {
    let parts: Vec<&str> = spec.split(':').collect();
    match parts.first().map(|s| s.to_ascii_lowercase()).as_deref() {
        Some("image") if parts.len() == 2 || parts.len() == 3 => {
            let (width, height) = parse_dims(parts[1])?;
            let detail = match parts.get(2) {
                Some(d) => parse_detail(d)?,
                None => media::Detail::Auto,
            };
            Ok(media::Part::Image {
                width,
                height,
                detail,
            })
        }
        Some("audio") if parts.len() == 3 => {
            let rate = parts[2]
                .parse::<u32>()
                .map_err(|_| "invalid audio sample rate")?;
            let frames = if let Some(sec_str) = parts[1].strip_suffix(['s', 'S']) {
                let secs = sec_str
                    .parse::<u64>()
                    .map_err(|_| "invalid audio duration in seconds")?;
                secs.checked_mul(u64::from(rate))
                    .ok_or("audio frame count overflow")?
            } else {
                parts[1]
                    .parse::<u64>()
                    .map_err(|_| "invalid audio frame count")?
            };
            Ok(media::Part::Audio { frames, rate })
        }
        Some("video") if (3..=5).contains(&parts.len()) => {
            let (width, height) = parse_dims(parts[1])?;
            let millis = parts[2]
                .parse::<u64>()
                .map_err(|_| "invalid video duration in milliseconds")?;
            let detail = match parts.get(3) {
                Some(d) => parse_detail(d)?,
                None => media::Detail::Auto,
            };
            let soundtrack = match parts.get(4).map(|s| s.to_ascii_lowercase()).as_deref() {
                None | Some("nosound") | Some("false") | Some("0") => false,
                Some("sound") | Some("soundtrack") | Some("true") | Some("1") => true,
                Some(other) => {
                    return Err(
                        format!("invalid soundtrack flag {other:?} (use sound/nosound)").into(),
                    );
                }
            };
            Ok(media::Part::Video {
                width,
                height,
                detail,
                millis,
                soundtrack,
            })
        }
        _ => Err(
            "expected --media image:WxH[:detail], audio:FRAMES|SECs:RATE, or video:WxH:MS[:detail][:sound|nosound]"
                .into(),
        ),
    }
}

#[cfg(any(feature = "v3", feature = "universal-only"))]
struct ParsedMessage<'a> {
    role: Cow<'a, str>,
    content: Cow<'a, str>,
    name: Option<Cow<'a, str>>,
}

#[cfg(any(feature = "v3", feature = "universal-only"))]
struct ParsedTool<'a> {
    name: Cow<'a, str>,
    description: Cow<'a, str>,
    parameters_json: Cow<'a, str>,
}

#[cfg(any(feature = "v3", feature = "universal-only"))]
struct ChatPayload<'a> {
    messages: Vec<ParsedMessage<'a>>,
    tools: Vec<ParsedTool<'a>>,
}

#[cfg(any(feature = "v3", feature = "universal-only"))]
enum JsonStringSpan {
    Span(usize, usize),
    Owned(String),
}

#[cfg(any(feature = "v3", feature = "universal-only"))]
const MAX_JSON_DEPTH: usize = 128;

#[cfg(any(feature = "v3", feature = "universal-only"))]
struct JsonParser<'a> {
    src: &'a str,
    bytes: &'a [u8],
    pos: usize,
    depth: usize,
}

#[cfg(any(feature = "v3", feature = "universal-only"))]
impl<'a> JsonParser<'a> {
    fn new(src: &'a str) -> Self {
        let bytes = src.as_bytes();
        let pos = if bytes.starts_with(b"\xEF\xBB\xBF") {
            3
        } else {
            0
        };
        Self {
            src,
            bytes,
            pos,
            depth: 0,
        }
    }

    fn enter_nested(&mut self) -> Result<(), &'static str> {
        if self.depth >= MAX_JSON_DEPTH {
            return Err("JSON nesting exceeds maximum depth");
        }
        self.depth += 1;
        Ok(())
    }

    fn leave_nested(&mut self) {
        self.depth = self.depth.saturating_sub(1);
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len()
            && matches!(self.bytes[self.pos], b' ' | b'\t' | b'\n' | b'\r')
        {
            self.pos += 1;
        }
    }

    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.bytes.get(self.pos).copied()
    }

    fn expect(&mut self, expected: u8) -> Result<(), &'static str> {
        if self.peek() == Some(expected) {
            self.pos += 1;
            Ok(())
        } else {
            Err("invalid JSON syntax")
        }
    }

    fn parse_hex4(&mut self) -> Result<u16, &'static str> {
        if self.pos + 4 > self.bytes.len() {
            return Err("truncated JSON unicode escape");
        }
        let hex = &self.bytes[self.pos..self.pos + 4];
        if !hex.iter().all(u8::is_ascii_hexdigit) {
            return Err("invalid JSON unicode escape");
        }
        let s = std::str::from_utf8(hex).map_err(|_| "invalid JSON unicode escape")?;
        self.pos += 4;
        u16::from_str_radix(s, 16).map_err(|_| "invalid JSON unicode escape")
    }

    fn finish_escaped_string(&mut self, mut out: String) -> Result<String, &'static str> {
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                self.pos += 1;
                return Ok(out);
            }
            if b == b'\\' {
                self.pos += 1;
                let esc = *self.bytes.get(self.pos).ok_or("truncated JSON escape")?;
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\u{0008}'),
                    b'f' => out.push('\u{000C}'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let code = self.parse_hex4()?;
                        if (0xD800..=0xDBFF).contains(&code) {
                            if self.pos + 2 > self.bytes.len()
                                || &self.bytes[self.pos..self.pos + 2] != b"\\u"
                            {
                                return Err("unpaired JSON UTF-16 surrogate");
                            }
                            self.pos += 2;
                            let low = self.parse_hex4()?;
                            if !(0xDC00..=0xDFFF).contains(&low) {
                                return Err("invalid JSON UTF-16 surrogate pair");
                            }
                            let cp = 0x10000
                                + ((u32::from(code) - 0xD800) << 10)
                                + (u32::from(low) - 0xDC00);
                            out.push(char::from_u32(cp).ok_or("invalid JSON unicode scalar")?);
                        } else if (0xDC00..=0xDFFF).contains(&code) {
                            return Err("unpaired JSON low surrogate");
                        } else {
                            out.push(char::from_u32(u32::from(code)).ok_or("invalid JSON scalar")?);
                        }
                    }
                    _ => return Err("unsupported JSON escape sequence"),
                }
            } else if b < 0x20 {
                return Err("unescaped control character in JSON string");
            } else {
                let start = self.pos;
                while self.pos < self.bytes.len()
                    && self.bytes[self.pos] != b'"'
                    && self.bytes[self.pos] != b'\\'
                    && self.bytes[self.pos] >= 0x20
                {
                    self.pos += 1;
                }
                out.push_str(&self.src[start..self.pos]);
            }
        }
        Err("unterminated JSON string")
    }

    fn parse_string_span(&mut self) -> Result<JsonStringSpan, &'static str> {
        self.expect(b'"')?;
        let start = self.pos;
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                let end = self.pos;
                self.pos += 1;
                return Ok(JsonStringSpan::Span(start, end));
            }
            if b == b'\\' {
                let out = String::from(&self.src[start..self.pos]);
                return self.finish_escaped_string(out).map(JsonStringSpan::Owned);
            }
            if b < 0x20 {
                return Err("unescaped control character in JSON string");
            }
            self.pos += 1;
        }
        Err("unterminated JSON string")
    }

    fn parse_string_cow(&mut self) -> Result<Cow<'a, str>, &'static str> {
        match self.parse_string_span()? {
            JsonStringSpan::Span(s, e) => Ok(Cow::Borrowed(&self.src[s..e])),
            JsonStringSpan::Owned(s) => Ok(Cow::Owned(s)),
        }
    }

    fn parse_opt_string_span(&mut self) -> Result<Option<JsonStringSpan>, &'static str> {
        if self.peek() == Some(b'n') {
            self.consume_literal(b"null")?;
            Ok(None)
        } else {
            self.parse_string_span().map(Some)
        }
    }

    fn capture_raw_value(&mut self) -> Result<&'a str, &'static str> {
        self.skip_ws();
        let start = self.pos;
        self.skip_value()?;
        Ok(&self.src[start..self.pos])
    }

    fn skip_value(&mut self) -> Result<(), &'static str> {
        match self.peek().ok_or("unexpected end of JSON")? {
            b'"' => {
                let _ = self.parse_string_span()?;
                Ok(())
            }
            b'{' => {
                self.enter_nested()?;
                self.pos += 1;
                if self.peek() == Some(b'}') {
                    self.pos += 1;
                    self.leave_nested();
                    return Ok(());
                }
                loop {
                    let _ = self.parse_string_span()?;
                    self.expect(b':')?;
                    self.skip_value()?;
                    match self.peek() {
                        Some(b',') => self.pos += 1,
                        Some(b'}') => {
                            self.pos += 1;
                            self.leave_nested();
                            return Ok(());
                        }
                        _ => return Err("expected ',' or '}' in JSON object"),
                    }
                }
            }
            b'[' => {
                self.enter_nested()?;
                self.pos += 1;
                if self.peek() == Some(b']') {
                    self.pos += 1;
                    self.leave_nested();
                    return Ok(());
                }
                loop {
                    self.skip_value()?;
                    match self.peek() {
                        Some(b',') => self.pos += 1,
                        Some(b']') => {
                            self.pos += 1;
                            self.leave_nested();
                            return Ok(());
                        }
                        _ => return Err("expected ',' or ']' in JSON array"),
                    }
                }
            }
            b't' => self.consume_literal(b"true"),
            b'f' => self.consume_literal(b"false"),
            b'n' => self.consume_literal(b"null"),
            b'-' | b'0'..=b'9' => {
                if self.bytes[self.pos] == b'-' {
                    self.pos += 1;
                }
                match self.bytes.get(self.pos).copied() {
                    Some(b'0') => self.pos += 1,
                    Some(b'1'..=b'9') => {
                        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
                            self.pos += 1;
                        }
                    }
                    _ => return Err("invalid JSON number"),
                }
                if self.bytes.get(self.pos) == Some(&b'.') {
                    self.pos += 1;
                    let frac_start = self.pos;
                    while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
                        self.pos += 1;
                    }
                    if self.pos == frac_start {
                        return Err("invalid JSON number fraction");
                    }
                }
                if matches!(self.bytes.get(self.pos), Some(b'e' | b'E')) {
                    self.pos += 1;
                    if matches!(self.bytes.get(self.pos), Some(b'+' | b'-')) {
                        self.pos += 1;
                    }
                    let exp_start = self.pos;
                    while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
                        self.pos += 1;
                    }
                    if self.pos == exp_start {
                        return Err("invalid JSON number exponent");
                    }
                }
                Ok(())
            }
            _ => Err("unexpected JSON token"),
        }
    }

    fn consume_literal(&mut self, lit: &[u8]) -> Result<(), &'static str> {
        if self.bytes.get(self.pos..self.pos + lit.len()) == Some(lit) {
            self.pos += lit.len();
            Ok(())
        } else {
            Err("invalid JSON literal")
        }
    }

    fn parse_opt_string_cow(&mut self) -> Result<Option<Cow<'a, str>>, &'static str> {
        if self.peek() == Some(b'n') {
            self.consume_literal(b"null")?;
            Ok(None)
        } else {
            self.parse_string_cow().map(Some)
        }
    }

    fn parse_content_parts(&mut self) -> Result<Cow<'a, str>, &'static str> {
        self.enter_nested()?;
        self.expect(b'[')?;
        let mut combined = String::new();
        let mut single: Option<Cow<'a, str>> = None;
        let mut multi = false;
        if self.peek() == Some(b']') {
            self.pos += 1;
            self.leave_nested();
            return Ok(Cow::Borrowed(""));
        }
        loop {
            self.enter_nested()?;
            self.expect(b'{')?;
            let mut kind: Option<Cow<'a, str>> = None;
            let mut non_string_kind = false;
            let mut text: Option<Cow<'a, str>> = None;
            if self.peek() != Some(b'}') {
                loop {
                    let key = self.parse_string_cow()?;
                    self.expect(b':')?;
                    match key.as_ref() {
                        "type" => match self.peek() {
                            Some(b'"') => {
                                kind = Some(self.parse_string_cow()?);
                                non_string_kind = false;
                            }
                            Some(b'n') => {
                                self.consume_literal(b"null")?;
                                kind = None;
                                non_string_kind = false;
                            }
                            _ => {
                                self.skip_value()?;
                                kind = None;
                                non_string_kind = true;
                            }
                        },
                        "text" => match self.peek() {
                            Some(b'"') => text = Some(self.parse_string_cow()?),
                            Some(b'n') => {
                                self.consume_literal(b"null")?;
                                text = None;
                            }
                            _ => {
                                self.skip_value()?;
                                text = None;
                            }
                        },
                        _ => self.skip_value()?,
                    }
                    match self.peek() {
                        Some(b',') => self.pos += 1,
                        Some(b'}') => {
                            self.pos += 1;
                            break;
                        }
                        _ => return Err("expected ',' or '}' in content part object"),
                    }
                }
            } else {
                self.pos += 1;
            }
            self.leave_nested();
            let is_text = !non_string_kind
                && match kind.as_deref() {
                    None | Some("text" | "input_text" | "output_text") => true,
                    Some(_) => false,
                };
            if is_text && let Some(part) = text {
                if multi {
                    combined.push_str(part.as_ref());
                } else if let Some(prev) = single.take() {
                    combined.push_str(prev.as_ref());
                    combined.push_str(part.as_ref());
                    multi = true;
                } else {
                    single = Some(part);
                }
            }
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    self.leave_nested();
                    return Ok(if multi {
                        Cow::Owned(combined)
                    } else {
                        single.unwrap_or(Cow::Borrowed(""))
                    });
                }
                _ => return Err("expected ',' or ']' in content parts array"),
            }
        }
    }

    fn parse_message(&mut self) -> Result<ParsedMessage<'a>, &'static str> {
        self.expect(b'{')?;
        let mut role = Cow::Borrowed("");
        let mut content = Cow::Borrowed("");
        let mut name = None;
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(ParsedMessage {
                role,
                content,
                name,
            });
        }
        loop {
            let key = self.parse_string_cow()?;
            self.expect(b':')?;
            match key.as_ref() {
                "role" => role = self.parse_opt_string_cow()?.unwrap_or(Cow::Borrowed("")),
                "content" => {
                    if self.peek() == Some(b'[') {
                        content = self.parse_content_parts()?;
                    } else {
                        content = self.parse_opt_string_cow()?.unwrap_or(Cow::Borrowed(""));
                    }
                }
                "name" => name = self.parse_opt_string_cow()?,
                _ => self.skip_value()?,
            }
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(ParsedMessage {
                        role,
                        content,
                        name,
                    });
                }
                _ => return Err("expected ',' or '}' in chat message object"),
            }
        }
    }

    fn parse_messages_array(&mut self) -> Result<Vec<ParsedMessage<'a>>, &'static str> {
        self.expect(b'[')?;
        let mut out = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(out);
        }
        loop {
            out.push(self.parse_message()?);
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(out);
                }
                _ => return Err("expected ',' or ']' in chat messages array"),
            }
        }
    }

    fn parse_tool_object(&mut self) -> Result<ParsedTool<'a>, &'static str> {
        self.enter_nested()?;
        self.expect(b'{')?;
        let mut name = Cow::Borrowed("");
        let mut description = Cow::Borrowed("");
        let mut parameters_json = Cow::Borrowed("");
        if self.peek() == Some(b'}') {
            self.pos += 1;
            self.leave_nested();
            return Ok(ParsedTool {
                name,
                description,
                parameters_json,
            });
        }
        loop {
            let key = self.parse_string_cow()?;
            self.expect(b':')?;
            match key.as_ref() {
                "function" => {
                    if self.peek() == Some(b'{') {
                        let inner = self.parse_tool_object()?;
                        if !inner.name.is_empty() {
                            name = inner.name;
                        }
                        if !inner.description.is_empty() {
                            description = inner.description;
                        }
                        if !inner.parameters_json.is_empty() {
                            parameters_json = inner.parameters_json;
                        }
                    } else {
                        self.skip_value()?;
                    }
                }
                "name" => {
                    if let Some(v) = self.parse_opt_string_cow()? {
                        name = v;
                    }
                }
                "description" => {
                    if let Some(v) = self.parse_opt_string_cow()? {
                        description = v;
                    }
                }
                "parameters" | "input_schema" => match self.peek() {
                    Some(b'n') => {
                        self.consume_literal(b"null")?;
                    }
                    Some(b'"') => parameters_json = self.parse_string_cow()?,
                    _ => parameters_json = Cow::Borrowed(self.capture_raw_value()?),
                },
                _ => self.skip_value()?,
            }
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    self.leave_nested();
                    return Ok(ParsedTool {
                        name,
                        description,
                        parameters_json,
                    });
                }
                _ => return Err("expected ',' or '}' in tool object"),
            }
        }
    }

    fn parse_tools_array(&mut self) -> Result<Vec<ParsedTool<'a>>, &'static str> {
        self.expect(b'[')?;
        let mut out = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(out);
        }
        loop {
            out.push(self.parse_tool_object()?);
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(out);
                }
                _ => return Err("expected ',' or ']' in tools array"),
            }
        }
    }
}

#[cfg(any(feature = "v3", feature = "universal-only"))]
fn parse_chat_payload(src: &str) -> Result<ChatPayload<'_>, Box<dyn std::error::Error>> {
    let mut p = JsonParser::new(src);
    let mut tools = Vec::new();
    let messages = match p.peek() {
        Some(b'[') => p.parse_messages_array()?,
        Some(b'{') => {
            p.expect(b'{')?;
            let mut found = None;
            if p.peek() != Some(b'}') {
                loop {
                    let key = p.parse_string_cow()?;
                    p.expect(b':')?;
                    if key.as_ref() == "messages" {
                        found = Some(p.parse_messages_array()?);
                    } else if key.as_ref() == "tools" {
                        if p.peek() == Some(b'n') {
                            p.consume_literal(b"null")?;
                        } else {
                            tools = p.parse_tools_array()?;
                        }
                    } else {
                        p.skip_value()?;
                    }
                    match p.peek() {
                        Some(b',') => p.pos += 1,
                        Some(b'}') => {
                            p.pos += 1;
                            break;
                        }
                        _ => return Err("expected ',' or '}' in chat request object".into()),
                    }
                }
            } else {
                p.pos += 1;
            }
            found.ok_or("expected 'messages' array in JSON object")?
        }
        _ => return Err("expected JSON array of messages or object with 'messages' array".into()),
    };
    if p.peek().is_some() {
        return Err("trailing tokens after chat JSON".into());
    }
    Ok(ChatPayload { messages, tools })
}

#[cfg(any(feature = "v3", feature = "universal-only"))]
enum JsonlRecord {
    Span(usize, usize),
    Owned(String),
    Counted(u64),
}

#[cfg(any(feature = "v3", feature = "universal-only"))]
fn parse_jsonl_record(
    c: v3::Estimator,
    line: &str,
) -> Result<JsonlRecord, Box<dyn std::error::Error>> {
    let mut p = JsonParser::new(line);
    if p.peek() == Some(b'"') {
        let span = p.parse_string_span()?;
        if p.peek().is_some() {
            return Err("trailing tokens in JSONL line".into());
        }
        return Ok(match span {
            JsonStringSpan::Span(s, e) => JsonlRecord::Span(s, e),
            JsonStringSpan::Owned(s) => JsonlRecord::Owned(s),
        });
    }
    p.expect(b'{')?;
    let mut text_field: Option<JsonStringSpan> = None;
    let mut content_field: Option<JsonStringSpan> = None;
    let mut saw_text = false;
    let mut saw_content = false;
    let mut messages: Option<Vec<ParsedMessage<'_>>> = None;
    let mut tools: Vec<ParsedTool<'_>> = Vec::new();
    if p.peek() != Some(b'}') {
        loop {
            let key = p.parse_string_cow()?;
            p.expect(b':')?;
            match key.as_ref() {
                "text" => {
                    saw_text = true;
                    text_field = p.parse_opt_string_span()?;
                }
                "content" => {
                    saw_content = true;
                    if p.peek() == Some(b'[') {
                        content_field =
                            Some(JsonStringSpan::Owned(p.parse_content_parts()?.into_owned()));
                    } else {
                        content_field = p.parse_opt_string_span()?;
                    }
                }
                "messages" => messages = Some(p.parse_messages_array()?),
                "tools" => {
                    if p.peek() == Some(b'n') {
                        p.consume_literal(b"null")?;
                    } else {
                        tools = p.parse_tools_array()?;
                    }
                }
                _ => p.skip_value()?,
            }
            match p.peek() {
                Some(b',') => p.pos += 1,
                Some(b'}') => {
                    p.pos += 1;
                    break;
                }
                _ => return Err("expected ',' or '}' in JSONL object".into()),
            }
        }
    } else {
        p.pos += 1;
    }
    if p.peek().is_some() {
        return Err("trailing tokens in JSONL line".into());
    }
    if let Some(msgs) = messages {
        let bm: Vec<Message<'_>> = msgs
            .iter()
            .map(|m| Message {
                role: m.role.as_ref(),
                content: m.content.as_ref(),
                name: m.name.as_deref(),
            })
            .collect();
        let bt: Vec<Tool<'_>> = tools
            .iter()
            .map(|t| Tool {
                name: t.name.as_ref(),
                description: t.description.as_ref(),
                parameters_json: t.parameters_json.as_ref(),
            })
            .collect();
        return Ok(JsonlRecord::Counted(
            c.chat_tokens(bm).saturating_add(c.tools_tokens(bt)),
        ));
    }
    if let Some(span) = text_field.or(content_field) {
        return Ok(match span {
            JsonStringSpan::Span(s, e) => JsonlRecord::Span(s, e),
            JsonStringSpan::Owned(s) => JsonlRecord::Owned(s),
        });
    }
    if saw_text || saw_content {
        return Ok(JsonlRecord::Counted(0));
    }
    Err("JSONL record must contain 'text', 'content', or 'messages'".into())
}

#[cfg(any(feature = "v3", feature = "universal-only"))]
enum JsonlRangeRecord {
    Span(usize, usize),
    Owned(String),
    Counted(v3::TokenRange),
}

#[cfg(any(feature = "v3", feature = "universal-only"))]
fn parse_jsonl_range_record(
    mode: v3::Mode,
    line: &str,
) -> Result<JsonlRangeRecord, Box<dyn std::error::Error>> {
    let mut p = JsonParser::new(line);
    if p.peek() == Some(b'"') {
        let span = p.parse_string_span()?;
        if p.peek().is_some() {
            return Err("trailing tokens in JSONL line".into());
        }
        return Ok(match span {
            JsonStringSpan::Span(s, e) => JsonlRangeRecord::Span(s, e),
            JsonStringSpan::Owned(s) => JsonlRangeRecord::Owned(s),
        });
    }
    p.expect(b'{')?;
    let mut text_field: Option<JsonStringSpan> = None;
    let mut content_field: Option<JsonStringSpan> = None;
    let mut saw_text = false;
    let mut saw_content = false;
    let mut messages: Option<Vec<ParsedMessage<'_>>> = None;
    let mut tools: Vec<ParsedTool<'_>> = Vec::new();
    if p.peek() != Some(b'}') {
        loop {
            let key = p.parse_string_cow()?;
            p.expect(b':')?;
            match key.as_ref() {
                "text" => {
                    saw_text = true;
                    text_field = p.parse_opt_string_span()?;
                }
                "content" => {
                    saw_content = true;
                    if p.peek() == Some(b'[') {
                        content_field =
                            Some(JsonStringSpan::Owned(p.parse_content_parts()?.into_owned()));
                    } else {
                        content_field = p.parse_opt_string_span()?;
                    }
                }
                "messages" => messages = Some(p.parse_messages_array()?),
                "tools" => {
                    if p.peek() == Some(b'n') {
                        p.consume_literal(b"null")?;
                    } else {
                        tools = p.parse_tools_array()?;
                    }
                }
                _ => p.skip_value()?,
            }
            match p.peek() {
                Some(b',') => p.pos += 1,
                Some(b'}') => {
                    p.pos += 1;
                    break;
                }
                _ => return Err("expected ',' or '}' in JSONL object".into()),
            }
        }
    } else {
        p.pos += 1;
    }
    if p.peek().is_some() {
        return Err("trailing tokens in JSONL line".into());
    }
    if let Some(msgs) = messages {
        let bm: Vec<Message<'_>> = msgs
            .iter()
            .map(|m| Message {
                role: m.role.as_ref(),
                content: m.content.as_ref(),
                name: m.name.as_deref(),
            })
            .collect();
        let bt: Vec<Tool<'_>> = tools
            .iter()
            .map(|t| Tool {
                name: t.name.as_ref(),
                description: t.description.as_ref(),
                parameters_json: t.parameters_json.as_ref(),
            })
            .collect();
        let score_prof = |prof: v3::Profile| {
            let c = v3::Estimator::from_profile(prof).with_mode(mode);
            c.chat_tokens(bm.iter().copied())
                .saturating_add(c.tools_tokens(bt.iter().copied()))
        };
        let median = score_prof(v3::Profile::Universal);
        #[cfg(feature = "v3")]
        let (low, high) = {
            let mut lo = median;
            let mut hi = median;
            for idx in v3::FRONTIER_INDICES {
                let v = score_prof(v3::Profile::from_index(idx).unwrap());
                lo = lo.min(v);
                hi = hi.max(v);
            }
            (lo, hi)
        };
        #[cfg(not(feature = "v3"))]
        let (low, high) = (median, median);
        return Ok(JsonlRangeRecord::Counted(v3::TokenRange {
            low,
            median,
            high,
        }));
    }
    if let Some(span) = text_field.or(content_field) {
        return Ok(match span {
            JsonStringSpan::Span(s, e) => JsonlRangeRecord::Span(s, e),
            JsonStringSpan::Owned(s) => JsonlRangeRecord::Owned(s),
        });
    }
    if saw_text || saw_content {
        return Ok(JsonlRangeRecord::Counted(v3::TokenRange {
            low: 0,
            median: 0,
            high: 0,
        }));
    }
    Err("JSONL record must contain 'text', 'content', or 'messages'".into())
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

// Keep a single path or diagnostic on one line even for unusual filenames.
fn display_line(s: &str) -> std::borrow::Cow<'_, str> {
    if !s.chars().any(char::is_control) {
        return s.into();
    }
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        if ch.is_control() {
            out.extend(ch.escape_debug());
        } else {
            out.push(ch);
        }
    }
    out.into()
}

fn main() -> ExitCode {
    let stdout = io::stdout();
    let mut out = io::BufWriter::new(CliOutput {
        sink: stdout.lock(),
        checking_budget: false,
        closed: false,
    });
    let res = run(&mut out).and_then(|ok| {
        out.flush()?;
        Ok(ok)
    });
    match res {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::from(1),
        Err(e)
            if out.get_ref().closed
                && !out.get_ref().checking_budget
                && e.downcast_ref::<io::Error>()
                    .is_some_and(|e| e.kind() == io::ErrorKind::BrokenPipe) =>
        {
            ExitCode::SUCCESS
        }
        Err(e) => {
            let _ = writeln!(
                io::stderr().lock(),
                "tocolo-light: {}",
                display_line(&e.to_string())
            );
            ExitCode::from(2)
        }
    }
}
