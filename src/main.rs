//! Minimal dependency-free command line for UTF-8 text, chat JSON, and media metadata.
use std::{
    env, fs,
    io::{self, Read, Write},
    process::ExitCode,
};
use tocolo_light::{Family, media, v1};
#[cfg(feature = "v3")]
use tocolo_light::{Message, v3};

const HELP: &str = "Estimate text, chat message, and media tokens locally.

Usage: tocolo-light [--model ID] [--mode tiny|fast|selective|balanced|full] [--loose] [--json] [TEXT]
       tocolo-light [--model ID] [--mode MODE] [--loose] [--json] --fits TOKENS [TEXT | --file PATH]
       tocolo-light [--model ID] [--loose] --truncate TOKENS [TEXT | --file PATH]
       tocolo-light [--mode MODE] [--json] --compare [TEXT | --file PATH]
       tocolo-light [--mode MODE] [--json] --range [TEXT | --file PATH]
       tocolo-light [--model ID] [--mode MODE] [--loose] [--json] --chat [JSON | --file PATH]
       tocolo-light --model ID [--json] --media SPEC
       tocolo-light --v1 [--model ID] [--mode tiny|fast|balanced|full] [--json] [TEXT | --file PATH]
       tocolo-light [OPTIONS] --file PATH
       tocolo-light --families

Media SPEC formats:
  image:WxH[:auto|low|medium|high|original]
  audio:FRAMES:RATE  or  audio:SECs:RATE   (e.g. audio:30s:16000)
  video:WxH:MILLIS[:auto|low|medium|high|original][:sound|nosound]

Chat JSON accepts either [{\"role\":\"user\",\"content\":\"...\"}] or {\"messages\":[...]}.
Without TEXT or --file, reads all stdin including any trailing newline.
Use -- before a literal beginning with '-'. Defaults to profile universal and mode selective.
Use --loose to match future model snapshots by prefix and fall back to universal.
Use --v1 for the legacy first-generation scorer (defaults to o200k and balanced).
--fits exits 0 when the estimate is within TOKENS, 1 when over budget, 2 on error.";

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
    ("mistral", "Mistral Small 4 / Medium"),
    ("grok", "Grok 4.5 / 4.7"),
    ("glm5", "GLM-5"),
];

fn run(mut out: impl Write) -> Result<bool, Box<dyn std::error::Error>> {
    let mut model: Option<String> = None;
    let mut loose = false;
    let mut cli_mode: Option<CliMode> = None;
    let mut json = false;
    let mut compare = false;
    let mut range = false;
    let mut chat = false;
    let mut media_spec: Option<String> = None;
    let mut fits_budget: Option<u64> = None;
    let mut truncate_budget: Option<u64> = None;
    let mut explicit_engine: Option<Engine> = None;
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
            "--compare" => compare = true,
            "--range" => range = true,
            "--chat" => chat = true,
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

    if let Some(spec) = media_spec {
        if compare || range || chat || truncate_budget.is_some() || text.is_some() || file.is_some()
        {
            return Err(
                "--media cannot be combined with text, --file, --chat, --compare, --range, or --truncate"
                    .into(),
            );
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

    let default_engine = if cfg!(feature = "v3") {
        Engine::V3
    } else {
        Engine::V1
    };
    let engine = explicit_engine.unwrap_or(default_engine);

    let special_count = usize::from(compare)
        + usize::from(range)
        + usize::from(chat)
        + usize::from(truncate_budget.is_some());
    if special_count > 1 {
        return Err(
            "cannot combine --compare, --range, --chat, and --truncate with each other".into(),
        );
    }

    // Validate option compatibility before reading stdin/file.
    if engine == Engine::V1 {
        if matches!(cli_mode, Some(CliMode::Selective)) {
            return Err("--mode selective is not supported with --v1".into());
        }
        if loose {
            return Err("--loose is not supported with --v1".into());
        }
        if fits_budget.is_some() {
            return Err("--fits is not supported with --v1".into());
        }
        if truncate_budget.is_some() {
            return Err("--truncate is not supported with --v1".into());
        }
        if compare || range || chat {
            return Err("--compare, --range, and --chat are not supported with --v1".into());
        }
    } else if truncate_budget.is_some() {
        if fits_budget.is_some() {
            return Err("cannot combine --truncate and --fits".into());
        }
        if json {
            return Err("cannot combine --truncate and --json".into());
        }
    } else if (compare || range) && (model.is_some() || loose || fits_budget.is_some()) {
        return Err(
            "--compare and --range cannot be combined with --model, --loose, or --fits".into(),
        );
    }
    #[cfg(not(feature = "v3"))]
    if engine == Engine::V3 {
        return Err("binary was built without the v3 feature".into());
    }

    // Resolve model/profile before reading stdin/file.
    let v1_family = if engine == Engine::V1 {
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
        #[cfg(feature = "v3")]
        Engine::V3 => {
            let mode = match cli_mode.unwrap_or(CliMode::Selective) {
                CliMode::Tiny => v3::Mode::Tiny,
                CliMode::Fast => v3::Mode::Fast,
                CliMode::Selective => v3::Mode::Selective,
                CliMode::Balanced => v3::Mode::Balanced,
                CliMode::Full => v3::Mode::Full,
            };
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
            let c = v3::Estimator::from_profile(v3_profile.unwrap()).with_mode(mode);
            if chat {
                let owned = parse_chat_json(&input)?;
                let borrowed: Vec<Message<'_>> = owned
                    .iter()
                    .map(|m| Message {
                        role: &m.role,
                        content: &m.content,
                        name: m.name.as_deref(),
                    })
                    .collect();
                let est = c.chat_estimate(borrowed);
                if json {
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
                    writeln!(out, "{}", est.tokens)?;
                }
                return Ok(fits_budget.is_none_or(|budget| est.tokens <= budget));
            }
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
            let frames = if let Some(sec_str) = parts[1].strip_suffix('s') {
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
                    return Err(format!("invalid soundtrack flag {other:?} (use sound/nosound)").into());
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

#[cfg(feature = "v3")]
struct OwnedMessage {
    role: String,
    content: String,
    name: Option<String>,
}

#[cfg(feature = "v3")]
struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

#[cfg(feature = "v3")]
impl<'a> JsonParser<'a> {
    fn new(src: &'a str) -> Self {
        Self {
            bytes: src.as_bytes(),
            pos: 0,
        }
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
        let s = std::str::from_utf8(&self.bytes[self.pos..self.pos + 4])
            .map_err(|_| "invalid JSON unicode escape")?;
        self.pos += 4;
        u16::from_str_radix(s, 16).map_err(|_| "invalid JSON unicode escape")
    }

    fn parse_string(&mut self) -> Result<String, &'static str> {
        self.expect(b'"')?;
        let mut out = String::new();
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
                let slice = std::str::from_utf8(&self.bytes[start..self.pos])
                    .map_err(|_| "invalid UTF-8 in JSON string")?;
                out.push_str(slice);
            }
        }
        Err("unterminated JSON string")
    }

    fn skip_value(&mut self) -> Result<(), &'static str> {
        match self.peek().ok_or("unexpected end of JSON")? {
            b'"' => {
                let _ = self.parse_string()?;
                Ok(())
            }
            b'{' => {
                self.pos += 1;
                if self.peek() == Some(b'}') {
                    self.pos += 1;
                    return Ok(());
                }
                loop {
                    let _ = self.parse_string()?;
                    self.expect(b':')?;
                    self.skip_value()?;
                    match self.peek() {
                        Some(b',') => self.pos += 1,
                        Some(b'}') => {
                            self.pos += 1;
                            return Ok(());
                        }
                        _ => return Err("expected ',' or '}' in JSON object"),
                    }
                }
            }
            b'[' => {
                self.pos += 1;
                if self.peek() == Some(b']') {
                    self.pos += 1;
                    return Ok(());
                }
                loop {
                    self.skip_value()?;
                    match self.peek() {
                        Some(b',') => self.pos += 1,
                        Some(b']') => {
                            self.pos += 1;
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
                let start = self.pos;
                while self.pos < self.bytes.len()
                    && matches!(
                        self.bytes[self.pos],
                        b'0'..=b'9' | b'.' | b'e' | b'E' | b'+' | b'-'
                    )
                {
                    self.pos += 1;
                }
                if self.pos == start {
                    return Err("invalid JSON number");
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

    fn parse_opt_string(&mut self) -> Result<Option<String>, &'static str> {
        if self.peek() == Some(b'n') {
            self.consume_literal(b"null")?;
            Ok(None)
        } else {
            self.parse_string().map(Some)
        }
    }

    fn parse_message(&mut self) -> Result<OwnedMessage, &'static str> {
        self.expect(b'{')?;
        let mut role = String::new();
        let mut content = String::new();
        let mut name = None;
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(OwnedMessage {
                role,
                content,
                name,
            });
        }
        loop {
            let key = self.parse_string()?;
            self.expect(b':')?;
            match key.as_str() {
                "role" => role = self.parse_opt_string()?.unwrap_or_default(),
                "content" => content = self.parse_opt_string()?.unwrap_or_default(),
                "name" => name = self.parse_opt_string()?,
                _ => self.skip_value()?,
            }
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(OwnedMessage {
                        role,
                        content,
                        name,
                    });
                }
                _ => return Err("expected ',' or '}' in chat message object"),
            }
        }
    }

    fn parse_messages_array(&mut self) -> Result<Vec<OwnedMessage>, &'static str> {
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
}

#[cfg(feature = "v3")]
fn parse_chat_json(src: &str) -> Result<Vec<OwnedMessage>, Box<dyn std::error::Error>> {
    let mut p = JsonParser::new(src);
    let msgs = match p.peek() {
        Some(b'[') => p.parse_messages_array()?,
        Some(b'{') => {
            p.expect(b'{')?;
            let mut found = None;
            if p.peek() != Some(b'}') {
                loop {
                    let key = p.parse_string()?;
                    p.expect(b':')?;
                    if key == "messages" {
                        found = Some(p.parse_messages_array()?);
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
    Ok(msgs)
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
