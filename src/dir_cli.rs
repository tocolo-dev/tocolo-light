//! `.gitignore`-aware parallel directory token counting for `lexcount count-dir`.
use lexcount::{Counter, PriceSheet, Usage};
use regex::Regex;
use serde::Serialize;
use std::{
    fs,
    path::{Path, PathBuf},
};

#[derive(Clone, Debug, Serialize)]
pub struct FileTokenRow {
    pub path: String,
    pub bytes: u64,
    pub tokens: u64,
    pub share_pct: f64,
}

#[derive(Debug, Serialize)]
pub struct DirCountReport {
    pub model: String,
    pub root: String,
    pub files_counted: usize,
    pub skipped_binary: usize,
    pub skipped_large: usize,
    pub total_bytes: u64,
    pub total_tokens: u64,
    pub context: lexcount::ContextCheck,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub estimated_cost: Option<lexcount::CostEstimate>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub budget: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub budget_fits: Option<bool>,
    pub files: Vec<FileTokenRow>,
}

pub struct CountDirOptions<'a> {
    pub root: &'a Path,
    pub respect_ignore: bool,
    pub include_hidden: bool,
    pub extensions: Option<&'a [String]>,
    pub max_file_bytes: u64,
    pub top: usize,
    pub budget: Option<u64>,
    pub price_sheet: Option<&'a PriceSheet>,
    pub sampled: Option<lexcount::SampleOptions>,
}

#[derive(Clone)]
struct IgnoreRule {
    base: PathBuf,
    negated: bool,
    dir_only: bool,
    basename_only: bool,
    regex: Regex,
}

impl IgnoreRule {
    fn parse(base: &Path, raw_line: &str) -> Option<Self> {
        let line = raw_line.trim_end_matches(['\r', '\n']);
        if line.is_empty() || line.starts_with('#') {
            return None;
        }
        // Strip only unescaped trailing spaces (`\ ` preserves a literal trailing space).
        let lb = line.as_bytes();
        let mut end = lb.len();
        while end > 0 && lb[end - 1] == b' ' {
            let mut bs = 0usize;
            while bs < end - 1 && lb[end - 2 - bs] == b'\\' {
                bs += 1;
            }
            if bs % 2 == 1 {
                break;
            }
            end -= 1;
        }
        let mut pat = &line[..end];
        if pat.is_empty() {
            return None;
        }
        let negated = if let Some(rest) = pat.strip_prefix('!') {
            pat = rest;
            true
        } else {
            false
        };
        if pat.starts_with("\\#") || pat.starts_with("\\!") {
            pat = &pat[1..];
        }
        let dir_only = if let Some(rest) = pat.strip_suffix('/') {
            pat = rest;
            true
        } else {
            false
        };
        let anchored = if let Some(rest) = pat.strip_prefix('/') {
            pat = rest;
            true
        } else {
            false
        };
        if pat.is_empty() {
            return None;
        }
        let has_slash = pat.contains('/');
        let basename_only = !anchored && !has_slash;
        let regex = glob_to_regex(pat)?;
        Some(Self {
            base: base.to_path_buf(),
            negated,
            dir_only,
            basename_only,
            regex,
        })
    }

    fn matches(&self, path: &Path, is_dir: bool) -> bool {
        if self.dir_only && !is_dir {
            return false;
        }
        let Ok(rel) = path.strip_prefix(&self.base) else {
            return false;
        };
        if self.basename_only {
            let Some(name) = rel.file_name() else {
                return false;
            };
            let name_str = name.to_string_lossy();
            return self.regex.is_match(&name_str);
        }
        let rel_str = rel.to_string_lossy().replace('\\', "/");
        self.regex.is_match(&rel_str)
    }
}

fn glob_to_regex(pat: &str) -> Option<Regex> {
    let bytes = pat.as_bytes();
    let mut re = String::with_capacity(pat.len() * 2 + 8);
    re.push('^');
    let mut i = 0usize;
    while i < bytes.len() {
        match bytes[i] {
            b'*' => {
                if i + 1 < bytes.len() && bytes[i + 1] == b'*' {
                    if i + 2 < bytes.len() && bytes[i + 2] == b'/' {
                        re.push_str("(?:.*/)?");
                        i += 3;
                    } else {
                        re.push_str(".*");
                        i += 2;
                    }
                } else {
                    re.push_str("[^/]*");
                    i += 1;
                }
            }
            b'?' => {
                re.push_str("[^/]");
                i += 1;
            }
            b'[' => {
                if let Some(close) = pat[i + 1..].find(']')
                    && close > 0
                {
                    let inner = &pat[i + 1..i + 1 + close];
                    let (neg, body) =
                        match inner.strip_prefix('!').or_else(|| inner.strip_prefix('^')) {
                            Some(rest) => (true, rest),
                            None => (false, inner),
                        };
                    if body.is_empty() {
                        re.push_str("\\[");
                        i += 1;
                    } else {
                        re.push('[');
                        if neg {
                            re.push_str("^/");
                        }
                        let mut chars = body.chars();
                        while let Some(c) = chars.next() {
                            match c {
                                '\\' => {
                                    if let Some(esc) = chars.next() {
                                        re.push_str(&regex::escape(&esc.to_string()));
                                    } else {
                                        re.push_str("\\\\");
                                    }
                                }
                                '[' | ']' | '^' | '&' | '~' => {
                                    re.push('\\');
                                    re.push(c);
                                }
                                _ => re.push(c),
                            }
                        }
                        re.push(']');
                        i += close + 2;
                    }
                } else {
                    re.push_str("\\[");
                    i += 1;
                }
            }
            b'\\' if i + 1 < bytes.len() => {
                let ch = pat[i + 1..].chars().next()?;
                re.push_str(&regex::escape(&ch.to_string()));
                i += 1 + ch.len_utf8();
            }
            _ => {
                let ch = pat[i..].chars().next()?;
                re.push_str(&regex::escape(&ch.to_string()));
                i += ch.len_utf8();
            }
        }
    }
    re.push('$');
    Regex::new(&re).ok()
}

fn load_ignore_file(base: &Path, file: &Path, rules: &mut Vec<IgnoreRule>) {
    if let Ok(text) = fs::read_to_string(file) {
        for line in text.lines() {
            if let Some(rule) = IgnoreRule::parse(base, line) {
                rules.push(rule);
            }
        }
    }
}

fn is_ignored(rules: &[IgnoreRule], path: &Path, is_dir: bool) -> bool {
    let mut ignored = false;
    for rule in rules {
        if rule.matches(path, is_dir) {
            ignored = !rule.negated;
        }
    }
    ignored
}

fn collect_files(
    dir: &Path,
    opts: &CountDirOptions<'_>,
    rules: &mut Vec<IgnoreRule>,
    out: &mut Vec<(PathBuf, u64)>,
    skipped_large: &mut usize,
) -> std::io::Result<()> {
    let prev_len = rules.len();
    if opts.respect_ignore {
        load_ignore_file(dir, &dir.join(".gitignore"), rules);
        load_ignore_file(dir, &dir.join(".lexcountignore"), rules);
    }

    let mut entries: Vec<_> = fs::read_dir(dir)?.collect::<Result<_, _>>()?;
    entries.sort_by_key(|e| e.file_name());

    for entry in entries {
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        if name_str == ".git" {
            continue;
        }
        if !opts.include_hidden && name_str.starts_with('.') {
            continue;
        }
        let path = entry.path();
        let ft = entry.file_type()?;
        if ft.is_symlink() {
            continue;
        }
        let is_dir = ft.is_dir();
        if opts.respect_ignore && is_ignored(rules, &path, is_dir) {
            continue;
        }
        if is_dir {
            collect_files(&path, opts, rules, out, skipped_large)?;
        } else if ft.is_file() {
            if let Some(exts) = opts.extensions {
                let ext = path
                    .extension()
                    .and_then(|e| e.to_str())
                    .map(|s| s.to_ascii_lowercase());
                if !ext.is_some_and(|e| exts.iter().any(|want| want == &e)) {
                    continue;
                }
            }
            let size = entry.metadata()?.len();
            if size > opts.max_file_bytes {
                *skipped_large += 1;
                continue;
            }
            out.push((path, size));
        }
    }

    rules.truncate(prev_len);
    Ok(())
}

enum FileOutcome {
    Counted {
        rel: String,
        bytes: u64,
        tokens: u64,
    },
    Binary,
}

fn count_one_file(
    counter: &Counter,
    root: &Path,
    path: &Path,
    size: u64,
    sampled: Option<lexcount::SampleOptions>,
) -> Result<FileOutcome, Box<dyn std::error::Error + Send + Sync>> {
    let tokens = if let Some(so) = sampled
        && size >= 131_072
    {
        // Fast 8 KiB binary probe + random-access pread sampling without reading huge files into RAM.
        use std::io::Read;
        let mut f = fs::File::open(path)?;
        let mut probe = [0u8; 8192];
        let n = f.read(&mut probe)?;
        if probe[..n].contains(&0) {
            return Ok(FileOutcome::Binary);
        }
        match counter.estimate_file_sampled(path, so) {
            Ok(est) => est.tokens,
            Err(lexcount::Error::Invalid(_)) => return Ok(FileOutcome::Binary),
            Err(lexcount::Error::Io(e)) if e.kind() == std::io::ErrorKind::InvalidData => {
                return Ok(FileOutcome::Binary);
            }
            Err(e) => return Err(e.into()),
        }
    } else {
        let raw = fs::read(path)?;
        let probe_len = raw.len().min(8192);
        if raw[..probe_len].contains(&0) {
            return Ok(FileOutcome::Binary);
        }
        let Ok(text) = String::from_utf8(raw) else {
            return Ok(FileOutcome::Binary);
        };
        match sampled {
            Some(so) => counter.estimate_sampled(&text, so)?.tokens,
            None => counter.text_tokens(&text)?,
        }
    };
    let rel = path
        .strip_prefix(root)
        .unwrap_or(path)
        .to_string_lossy()
        .replace('\\', "/");
    Ok(FileOutcome::Counted {
        rel,
        bytes: size,
        tokens,
    })
}

pub fn run_count_dir(
    counter: &Counter,
    opts: &CountDirOptions<'_>,
) -> Result<DirCountReport, Box<dyn std::error::Error>> {
    if let Some(so) = opts.sampled {
        // Validate sampling options upfront so invalid `--max-error` never gets misclassified as binary files.
        counter.estimate_sampled("", so)?;
    }
    let root = opts
        .root
        .canonicalize()
        .unwrap_or_else(|_| opts.root.to_path_buf());
    let mut rules = Vec::new();
    if opts.respect_ignore {
        let mut ancestors = Vec::new();
        let mut cur = Some(root.as_path());
        let mut git_root = None;
        while let Some(dir) = cur {
            if dir.join(".git").exists() {
                git_root = Some(dir.to_path_buf());
                break;
            }
            ancestors.push(dir.to_path_buf());
            cur = dir.parent();
        }
        if let Some(groot) = git_root {
            let exclude = groot.join(".git").join("info").join("exclude");
            if exclude.is_file() {
                load_ignore_file(&groot, &exclude, &mut rules);
            }
            if groot != root {
                load_ignore_file(&groot, &groot.join(".gitignore"), &mut rules);
                load_ignore_file(&groot, &groot.join(".lexcountignore"), &mut rules);
                for anc in ancestors.iter().rev() {
                    if anc != &root {
                        load_ignore_file(anc, &anc.join(".gitignore"), &mut rules);
                        load_ignore_file(anc, &anc.join(".lexcountignore"), &mut rules);
                    }
                }
            }
        }
    }
    let mut discovered = Vec::new();
    let mut skipped_large = 0usize;
    collect_files(&root, opts, &mut rules, &mut discovered, &mut skipped_large)?;

    let outcomes: Vec<FileOutcome> = {
        #[cfg(feature = "parallel")]
        {
            use rayon::prelude::*;
            discovered
                .par_iter()
                .map(|(path, size)| count_one_file(counter, &root, path, *size, opts.sampled))
                .collect::<Result<Vec<_>, _>>()
                .map_err(|e| -> Box<dyn std::error::Error> { e })?
        }
        #[cfg(not(feature = "parallel"))]
        {
            discovered
                .iter()
                .map(|(path, size)| count_one_file(counter, &root, path, *size, opts.sampled))
                .collect::<Result<Vec<_>, _>>()
                .map_err(|e| -> Box<dyn std::error::Error> { e })?
        }
    };

    let mut skipped_binary = 0usize;
    let mut total_bytes = 0u64;
    let mut total_tokens = 0u64;
    let mut rows = Vec::with_capacity(outcomes.len());
    for item in outcomes {
        match item {
            FileOutcome::Binary => skipped_binary += 1,
            FileOutcome::Counted { rel, bytes, tokens } => {
                total_bytes = total_bytes.saturating_add(bytes);
                total_tokens = total_tokens.saturating_add(tokens);
                rows.push((rel, bytes, tokens));
            }
        }
    }
    rows.sort_by(|a, b| b.2.cmp(&a.2).then_with(|| a.0.cmp(&b.0)));

    let files_counted = rows.len();
    let limit = if opts.top == 0 {
        rows.len()
    } else {
        opts.top.min(rows.len())
    };
    let files: Vec<FileTokenRow> = rows
        .into_iter()
        .take(limit)
        .map(|(path, bytes, tokens)| {
            let share_pct = if total_tokens == 0 {
                0.0
            } else {
                ((tokens as f64 / total_tokens as f64) * 10_000.0).round() / 100.0
            };
            FileTokenRow {
                path,
                bytes,
                tokens,
                share_pct,
            }
        })
        .collect();

    let context = counter.check_context(total_tokens, 0)?;
    let estimated_cost = counter
        .estimate_cost(
            &Usage {
                input: total_tokens,
                ..Default::default()
            },
            opts.price_sheet,
        )
        .ok();
    let budget_fits = opts.budget.map(|b| total_tokens <= b);

    Ok(DirCountReport {
        model: counter.model().id.clone(),
        root: opts.root.to_string_lossy().into_owned(),
        files_counted,
        skipped_binary,
        skipped_large,
        total_bytes,
        total_tokens,
        context,
        estimated_cost,
        budget: opts.budget,
        budget_fits,
        files,
    })
}

pub fn print_count_dir_table(report: &DirCountReport) {
    println!(
        "Model: {} | Files: {} | Total tokens: {} | Bytes: {}",
        report.model, report.files_counted, report.total_tokens, report.total_bytes
    );
    if let Some(cost) = &report.estimated_cost {
        println!("Estimated input cost: ${} ({})", cost.total_usd, cost.tier);
    }
    println!();
    println!("| File | Tokens | Share | Bytes |");
    println!("| --- | ---: | ---: | ---: |");
    for f in &report.files {
        println!(
            "| {} | {} | {:.2}% | {} |",
            f.path, f.tokens, f.share_pct, f.bytes
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fuzz_gitignore_glob_parser_never_panics_and_handles_edge_cases() {
        let base = Path::new("/repo");
        // Verify concrete edge cases fixed during audit.
        let hash = IgnoreRule::parse(base, r"\#notes.txt").unwrap();
        assert!(hash.matches(Path::new("/repo/#notes.txt"), false));
        let bang = IgnoreRule::parse(base, r"\!important.md").unwrap();
        assert!(!bang.negated && bang.matches(Path::new("/repo/!important.md"), false));
        let trail = IgnoreRule::parse(base, r"foo\   ").unwrap();
        assert!(trail.matches(Path::new("/repo/foo "), false));
        let non_ascii = IgnoreRule::parse(base, r"\é.rs").unwrap();
        assert!(non_ascii.matches(Path::new("/repo/é.rs"), false));
        let neg_cls = IgnoreRule::parse(base, "[!a-z].txt").unwrap();
        assert!(neg_cls.matches(Path::new("/repo/1.txt"), false));
        assert!(!neg_cls.matches(Path::new("/repo/a.txt"), false));
        let dir_only = IgnoreRule::parse(base, "build/").unwrap();
        assert!(dir_only.matches(Path::new("/repo/build"), true));
        assert!(!dir_only.matches(Path::new("/repo/build"), false));

        // Deterministic fuzz sweep over 500 adversarial patterns (never panics).
        let tokens = [
            "*", "**", "**/", "?", "/", "\\", "[", "]", "!", "^", "#", " ", "a", "z", "-", "é",
            "南", "🧪", "\\ ", "\\!", "\\#", "[!]", "[]", "[a-z]", "\r\n",
        ];
        let mut state: u64 = 0x6171_606e_f022_0001;
        let mut next = || {
            state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            (z ^ (z >> 31)) as usize
        };
        let probes = [
            Path::new("/repo/a.rs"),
            Path::new("/repo/sub/dir/é.txt"),
            Path::new("/repo/#weird "),
            Path::new("/repo/!bang/南/🧪"),
        ];
        for _ in 0..500 {
            let n = 1 + next() % 12;
            let mut pat = String::new();
            for _ in 0..n {
                pat.push_str(tokens[next() % tokens.len()]);
            }
            if let Some(rule) = IgnoreRule::parse(base, &pat) {
                for p in probes {
                    let _ = rule.matches(p, false);
                    let _ = rule.matches(p, true);
                }
            }
        }
    }
}
