//! `.gitignore`-aware parallel directory token counting for `tocolo count-dir`.
use regex::{Regex, RegexBuilder, RegexSet, RegexSetBuilder};
use serde::Serialize;
use std::{
    fs,
    path::{Component, Path, PathBuf},
};
use tocolo::{Counter, PriceSheet, Usage};

// Later rules override earlier ones in a directory. Keep legacy exclusions
// active during migration, even when walking from a nested directory.
const IGNORE_NAMES: [&str; 3] = [".gitignore", ".lexcountignore", ".tocoloignore"];
const MAX_WARNINGS: usize = 50;
const MAX_DIR_DEPTH: usize = 128;
const MAX_IGNORE_RULES_PER_FILE: usize = 2_000;
const MAX_TOTAL_IGNORE_RULES: usize = 10_000;
const MAX_IGNORE_PATTERN_BYTES: usize = 512;
const MAX_REGEX_SIZE_BYTES: usize = 2 * 1024 * 1024;
const MAX_SAMPLED_FALLBACK_BYTES: u64 = 64 * 1024 * 1024;

#[cfg(windows)]
fn normalize_rel_separators(s: std::borrow::Cow<'_, str>) -> String {
    s.replace('\\', "/")
}

#[cfg(not(windows))]
fn normalize_rel_separators(s: std::borrow::Cow<'_, str>) -> String {
    s.into_owned()
}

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
    #[serde(skip_serializing_if = "is_zero")]
    pub skipped_symlinks: usize,
    #[serde(skip_serializing_if = "is_zero")]
    pub skipped_unreadable: usize,
    pub total_bytes: u64,
    pub total_tokens: u64,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub sampled: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lower_bound_95: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub upper_bound_95: Option<u64>,
    pub context: tocolo::ContextCheck,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub estimated_cost: Option<tocolo::CostEstimate>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub budget: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub budget_fits: Option<bool>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub budget_provisional: bool,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<String>,
    pub files: Vec<FileTokenRow>,
}

fn is_zero(n: &usize) -> bool {
    *n == 0
}

pub struct CountDirOptions<'a> {
    pub root: &'a Path,
    pub respect_ignore: bool,
    pub include_hidden: bool,
    pub extensions: Option<&'a [String]>,
    pub excludes: &'a [String],
    pub max_file_bytes: u64,
    pub top: usize,
    pub budget: Option<u64>,
    pub provisional_budget: bool,
    pub price_sheet: Option<&'a PriceSheet>,
    pub sampled: Option<tocolo::SampleOptions>,
}

struct ParsedIgnoreRule {
    negated: bool,
    dir_only: bool,
    basename_only: bool,
    pattern: String,
}

#[derive(Clone)]
struct IgnoreRule {
    negated: bool,
    dir_only: bool,
    basename_only: bool,
    regex: Regex,
}

struct RuleBucket {
    set: RegexSet,
    /// `(original_rule_idx, negated)` for each pattern in `set`.
    meta: Vec<(usize, bool)>,
}

impl RuleBucket {
    fn best_match(&self, haystack: &str, best: &mut Option<(usize, bool)>) {
        for pat_idx in self.set.matches(haystack) {
            let cand = self.meta[pat_idx];
            if best.is_none_or(|(prev_idx, _)| cand.0 > prev_idx) {
                *best = Some(cand);
            }
        }
    }
}

/// A compiled directory scope of `.gitignore` / `.tocoloignore` rules.
/// Uses [`RegexSet`] buckets even when negated (`!`) rules are present, tracking each pattern's
/// original rule index to preserve exact Git last-match-wins semantics in O(F · S) time.
struct IgnoreScope {
    base: PathBuf,
    rule_count: usize,
    has_negated: bool,
    basename_any: Option<RuleBucket>,
    basename_dir: Option<RuleBucket>,
    rel_any: Option<RuleBucket>,
    rel_dir: Option<RuleBucket>,
    rules: Vec<IgnoreRule>,
}

impl IgnoreScope {
    fn from_lines<'a>(
        base: &Path,
        lines: impl Iterator<Item = &'a str>,
        remaining_budget: usize,
    ) -> Option<Self> {
        let limit = remaining_budget.min(MAX_IGNORE_RULES_PER_FILE);
        if limit == 0 {
            return None;
        }
        let mut parsed = Vec::new();
        let mut has_negated = false;
        for line in lines {
            if parsed.len() >= limit {
                break;
            }
            if let Some(rule) = parse_ignore_rule(line) {
                if rule.negated {
                    has_negated = true;
                }
                parsed.push(rule);
            }
        }
        if parsed.is_empty() {
            return None;
        }
        let rule_count = parsed.len();
        let mut b_any: Vec<(&str, usize, bool)> = Vec::new();
        let mut b_dir: Vec<(&str, usize, bool)> = Vec::new();
        let mut r_any: Vec<(&str, usize, bool)> = Vec::new();
        let mut r_dir: Vec<(&str, usize, bool)> = Vec::new();
        for (rule_idx, rule) in parsed.iter().enumerate() {
            let entry = (rule.pattern.as_str(), rule_idx, rule.negated);
            match (rule.basename_only, rule.dir_only) {
                (true, false) => b_any.push(entry),
                (true, true) => b_dir.push(entry),
                (false, false) => r_any.push(entry),
                (false, true) => r_dir.push(entry),
            }
        }
        let mut compiled_ok = true;
        let mut compile = |items: Vec<(&str, usize, bool)>| -> Option<RuleBucket> {
            if items.is_empty() {
                return None;
            }
            let meta: Vec<(usize, bool)> = items.iter().map(|&(_, idx, neg)| (idx, neg)).collect();
            match RegexSetBuilder::new(items.iter().map(|&(p, _, _)| p))
                .size_limit(MAX_REGEX_SIZE_BYTES)
                .build()
            {
                Ok(set) => Some(RuleBucket { set, meta }),
                Err(_) => {
                    compiled_ok = false;
                    None
                }
            }
        };
        let basename_any = compile(b_any);
        let basename_dir = compile(b_dir);
        let rel_any = compile(r_any);
        let rel_dir = compile(r_dir);
        if compiled_ok {
            return Some(Self {
                base: base.to_path_buf(),
                rule_count,
                has_negated,
                basename_any,
                basename_dir,
                rel_any,
                rel_dir,
                rules: Vec::new(),
            });
        }
        let rules: Vec<IgnoreRule> = parsed
            .into_iter()
            .filter_map(|r| {
                let regex = RegexBuilder::new(&r.pattern)
                    .size_limit(MAX_REGEX_SIZE_BYTES)
                    .build()
                    .ok()?;
                Some(IgnoreRule {
                    negated: r.negated,
                    dir_only: r.dir_only,
                    basename_only: r.basename_only,
                    regex,
                })
            })
            .collect();
        if rules.is_empty() {
            return None;
        }
        Some(Self {
            base: base.to_path_buf(),
            rule_count: rules.len(),
            has_negated,
            basename_any: None,
            basename_dir: None,
            rel_any: None,
            rel_dir: None,
            rules,
        })
    }

    fn apply(&self, path: &Path, name_str: &str, is_dir: bool, ignored: &mut bool) {
        let Ok(rel) = path.strip_prefix(&self.base) else {
            return;
        };
        if self.rules.is_empty() {
            if !self.has_negated {
                if *ignored {
                    return;
                }
                if self
                    .basename_any
                    .as_ref()
                    .is_some_and(|b| b.set.is_match(name_str))
                    || (is_dir
                        && self
                            .basename_dir
                            .as_ref()
                            .is_some_and(|b| b.set.is_match(name_str)))
                {
                    *ignored = true;
                    return;
                }
                if self.rel_any.is_some() || (is_dir && self.rel_dir.is_some()) {
                    let rel_str = normalize_rel_separators(rel.to_string_lossy());
                    if self
                        .rel_any
                        .as_ref()
                        .is_some_and(|b| b.set.is_match(&rel_str))
                        || (is_dir
                            && self
                                .rel_dir
                                .as_ref()
                                .is_some_and(|b| b.set.is_match(&rel_str)))
                    {
                        *ignored = true;
                    }
                }
                return;
            }
            let mut best: Option<(usize, bool)> = None;
            if let Some(b) = &self.basename_any {
                b.best_match(name_str, &mut best);
            }
            if is_dir && let Some(b) = &self.basename_dir {
                b.best_match(name_str, &mut best);
            }
            if self.rel_any.is_some() || (is_dir && self.rel_dir.is_some()) {
                let rel_str = normalize_rel_separators(rel.to_string_lossy());
                if let Some(b) = &self.rel_any {
                    b.best_match(&rel_str, &mut best);
                }
                if is_dir && let Some(b) = &self.rel_dir {
                    b.best_match(&rel_str, &mut best);
                }
            }
            if let Some((_, negated)) = best {
                *ignored = !negated;
            }
            return;
        }
        // Fallback when `RegexSet` exceeded `MAX_REGEX_SIZE_BYTES`: walk in reverse so the
        // first matching rule is guaranteed to be the last-match-wins rule.
        let mut rel_str: Option<String> = None;
        for rule in self.rules.iter().rev() {
            if rule.dir_only && !is_dir {
                continue;
            }
            let matched = if rule.basename_only {
                rule.regex.is_match(name_str)
            } else {
                let s =
                    rel_str.get_or_insert_with(|| normalize_rel_separators(rel.to_string_lossy()));
                rule.regex.is_match(s)
            };
            if matched {
                *ignored = !rule.negated;
                break;
            }
        }
    }
}

fn parse_ignore_rule(raw_line: &str) -> Option<ParsedIgnoreRule> {
    let line = raw_line.trim_end_matches(['\r', '\n']);
    if line.is_empty() || line.starts_with('#') || line.len() > MAX_IGNORE_PATTERN_BYTES {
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
    let pattern = glob_to_regex_str(pat)?;
    Some(ParsedIgnoreRule {
        negated,
        dir_only,
        basename_only,
        pattern,
    })
}

fn find_char_class_close(s: &str) -> Option<usize> {
    let bytes = s.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'\\' && i + 1 < bytes.len() {
            i += 2;
            continue;
        }
        if bytes[i] == b']' && i > 0 {
            return Some(i);
        }
        i += 1;
    }
    None
}

fn glob_to_regex_str(pat: &str) -> Option<String> {
    let bytes = pat.as_bytes();
    let mut re = String::with_capacity(pat.len() * 2 + 8);
    re.push('^');
    let mut i = 0usize;
    while i < bytes.len() {
        match bytes[i] {
            b'*' => {
                if i + 1 < bytes.len() && bytes[i + 1] == b'*' {
                    let at_segment_start = i == 0 || bytes[i - 1] == b'/';
                    if at_segment_start && i + 2 < bytes.len() && bytes[i + 2] == b'/' {
                        re.push_str("(?:.*/)?");
                        i += 3;
                    } else if at_segment_start && i + 2 == bytes.len() {
                        re.push_str(".*");
                        i += 2;
                    } else {
                        // Mid-segment `foo**bar`: treat as wildcard within path segments.
                        re.push_str("[^/]*");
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
                if let Some(close) = find_char_class_close(&pat[i + 1..]) {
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
                        let mut class_body = String::new();
                        let mut chars = body.chars().peekable();
                        let mut can_start_range = false;
                        while let Some(c) = chars.next() {
                            match c {
                                '\\' => {
                                    if let Some(esc) = chars.next() {
                                        if esc == '/' && !neg {
                                            can_start_range = false;
                                        } else {
                                            class_body.push_str(&regex::escape(&esc.to_string()));
                                            can_start_range = true;
                                        }
                                    } else {
                                        class_body.push_str("\\\\");
                                        can_start_range = true;
                                    }
                                }
                                '[' | ']' | '^' | '&' | '~' => {
                                    class_body.push('\\');
                                    class_body.push(c);
                                    can_start_range = true;
                                }
                                '-' => {
                                    let next_ok =
                                        chars.peek().is_some_and(|&nc| !(nc == '/' && !neg));
                                    if can_start_range && next_ok {
                                        class_body.push('-');
                                        can_start_range = false;
                                    } else {
                                        class_body.push_str("\\-");
                                        can_start_range = true;
                                    }
                                }
                                '/' if !neg => {
                                    can_start_range = false;
                                }
                                _ => {
                                    class_body.push(c);
                                    can_start_range = true;
                                }
                            }
                        }
                        if !neg && class_body.is_empty() {
                            // Positive class containing only `/` (e.g. `[/]`) matches nothing in a segment.
                            re.push_str("[^\\s\\S]");
                        } else {
                            re.push('[');
                            if neg {
                                re.push_str("^/");
                            }
                            re.push_str(&class_body);
                            if !neg {
                                // Never let a positive character range (e.g. `[.-0]`) cross `/`.
                                re.push_str("&&[^/]");
                            }
                            re.push(']');
                        }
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
    Some(re)
}

const MAX_IGNORE_FILE_BYTES: u64 = 1024 * 1024;
const MAX_ESCALATION_FILE_BYTES: u64 = 256 * 1024 * 1024;

fn read_small_text(path: &Path, limit: u64) -> Option<String> {
    use std::io::Read;
    let file = crate::file_input::nofollow(path).ok()?;
    let mut buf = Vec::new();
    file.take(limit.saturating_add(1))
        .read_to_end(&mut buf)
        .ok()?;
    if buf.len() as u64 > limit {
        return None;
    }
    String::from_utf8(buf).ok()
}

fn load_ignore_scope(base: &Path, files: &[PathBuf], scopes: &mut Vec<IgnoreScope>) {
    let active_rules: usize = scopes.iter().map(|s| s.rule_count).sum();
    let mut remaining = MAX_TOTAL_IGNORE_RULES.saturating_sub(active_rules);
    // Each file has its own cap. A large .gitignore must not consume the
    // allowance for later overrides from .lexcountignore or .tocoloignore.
    for file in files {
        if remaining == 0 {
            break;
        }
        if let Some(text) = read_small_text(file, MAX_IGNORE_FILE_BYTES)
            && let Some(scope) = IgnoreScope::from_lines(base, text.lines(), remaining)
        {
            remaining -= scope.rule_count;
            scopes.push(scope);
        }
    }
}

fn is_ignored(scopes: &[IgnoreScope], path: &Path, name_str: &str, is_dir: bool) -> bool {
    let mut ignored = false;
    for scope in scopes {
        scope.apply(path, name_str, is_dir, &mut ignored);
    }
    ignored
}

fn push_warning(warnings: &mut Vec<String>, msg: String) {
    if warnings.len() < MAX_WARNINGS {
        warnings.push(msg);
    }
}

struct WalkStats {
    skipped_large: usize,
    skipped_symlinks: usize,
    skipped_unreadable: usize,
    warnings: Vec<String>,
}

fn collect_files(
    dir: &Path,
    depth: usize,
    opts: &CountDirOptions<'_>,
    scopes: &mut Vec<IgnoreScope>,
    exclude_scope: Option<&IgnoreScope>,
    out: &mut Vec<(PathBuf, u64)>,
    stats: &mut WalkStats,
) {
    if depth >= MAX_DIR_DEPTH {
        stats.skipped_unreadable += 1;
        push_warning(
            &mut stats.warnings,
            format!(
                "skipped directory exceeding max depth ({MAX_DIR_DEPTH}): {}",
                dir.display()
            ),
        );
        return;
    }
    let read_dir = match fs::read_dir(dir) {
        Ok(rd) => rd,
        Err(err) => {
            stats.skipped_unreadable += 1;
            push_warning(
                &mut stats.warnings,
                format!("skipped unreadable directory {}: {err}", dir.display()),
            );
            return;
        }
    };

    let mut entries = Vec::new();
    let mut present = [false; IGNORE_NAMES.len()];
    for entry in read_dir {
        match entry {
            Ok(e) => {
                if opts.respect_ignore {
                    let name = e.file_name();
                    if let Some(index) = IGNORE_NAMES.iter().position(|item| name == *item) {
                        present[index] = true;
                    }
                }
                entries.push(e);
            }
            Err(err) => {
                stats.skipped_unreadable += 1;
                push_warning(
                    &mut stats.warnings,
                    format!("skipped unreadable entry in {}: {err}", dir.display()),
                );
            }
        }
    }
    let prev_len = scopes.len();
    if present.contains(&true) {
        let ignore_files: Vec<_> = IGNORE_NAMES
            .iter()
            .zip(present)
            .filter(|(_, found)| *found)
            .map(|(name, _)| dir.join(name))
            .collect();
        load_ignore_scope(dir, &ignore_files, scopes);
    }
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
        let ft = match entry.file_type() {
            Ok(ft) => ft,
            Err(err) => {
                stats.skipped_unreadable += 1;
                push_warning(
                    &mut stats.warnings,
                    format!("skipped {}: {err}", path.display()),
                );
                continue;
            }
        };
        if ft.is_symlink() {
            stats.skipped_symlinks += 1;
            continue;
        }
        let is_dir = ft.is_dir();
        if opts.respect_ignore && is_ignored(scopes, &path, &name_str, is_dir) {
            continue;
        }
        if let Some(ex) = exclude_scope {
            let mut excluded = false;
            ex.apply(&path, &name_str, is_dir, &mut excluded);
            if excluded {
                continue;
            }
        }
        if is_dir {
            collect_files(&path, depth + 1, opts, scopes, exclude_scope, out, stats);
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
            let size = match entry.metadata() {
                Ok(m) => m.len(),
                Err(err) => {
                    stats.skipped_unreadable += 1;
                    push_warning(
                        &mut stats.warnings,
                        format!("skipped {}: {err}", path.display()),
                    );
                    continue;
                }
            };
            if size > opts.max_file_bytes {
                stats.skipped_large += 1;
                continue;
            }
            out.push((path, size));
        }
    }

    scopes.truncate(prev_len);
}

enum FileOutcome {
    Counted {
        path: PathBuf,
        rel: String,
        bytes: u64,
        tokens: u64,
        half_width_95: f64,
        was_sampled: bool,
    },
    Binary,
    Unreadable(String),
}

fn count_one_file(
    counter: &Counter,
    root: &Path,
    path: &Path,
    size: u64,
    max_file_bytes: u64,
    sampled: Option<tocolo::SampleOptions>,
) -> Result<FileOutcome, Box<dyn std::error::Error + Send + Sync>> {
    let rel = normalize_rel_separators(path.strip_prefix(root).unwrap_or(path).to_string_lossy());

    if let Some(so) = sampled
        && size >= 131_072
    {
        use std::io::Read;
        let mut f = match crate::file_input::nofollow(path) {
            Ok(f) => f,
            Err(err) => return Ok(FileOutcome::Unreadable(format!("{rel}: {err}"))),
        };
        if let Ok(meta) = f.metadata()
            && meta.len() > max_file_bytes
        {
            return Ok(FileOutcome::Unreadable(format!(
                "{rel}: file grew past max_file_bytes ({max_file_bytes})"
            )));
        }
        let mut probe = [0u8; 8192];
        let n = match f.read(&mut probe) {
            Ok(n) => n,
            Err(err) => return Ok(FileOutcome::Unreadable(format!("{rel}: {err}"))),
        };
        if probe[..n].contains(&0) {
            return Ok(FileOutcome::Binary);
        }
        match counter.estimate_open_file_sampled(f, so) {
            Ok(est) => {
                let half_width_95 = if est.exact_fallback {
                    0.0
                } else {
                    est.upper_bound_95.saturating_sub(est.tokens) as f64
                };
                return Ok(FileOutcome::Counted {
                    path: path.to_path_buf(),
                    rel,
                    bytes: est.total_bytes,
                    tokens: est.tokens,
                    half_width_95,
                    was_sampled: !est.exact_fallback,
                });
            }
            Err(tocolo::Error::Invalid(ref msg)) if msg.contains("UTF-8") => {
                return Ok(FileOutcome::Binary);
            }
            Err(tocolo::Error::Io(ref e)) if e.kind() == std::io::ErrorKind::InvalidData => {
                return Ok(FileOutcome::Binary);
            }
            Err(tocolo::Error::Io(e)) => {
                return Ok(FileOutcome::Unreadable(format!("{rel}: {e}")));
            }
            Err(e) => return Err(e.into()),
        }
    }

    let read_limit = if sampled.is_some() {
        max_file_bytes.min(MAX_SAMPLED_FALLBACK_BYTES)
    } else {
        max_file_bytes
    };
    let raw = {
        use std::io::Read;
        let mut file = match crate::file_input::nofollow(path) {
            Ok(f) => f,
            Err(err) => return Ok(FileOutcome::Unreadable(format!("{rel}: {err}"))),
        };
        // Probe up to 8 KiB on the stack first so large binary files are rejected immediately
        // without allocating or reading up to `max_file_bytes` (16 MiB default) into RAM.
        let mut probe = [0u8; 8192];
        let mut probe_len = 0usize;
        let probe_cap = usize::try_from(read_limit.saturating_add(1))
            .unwrap_or(usize::MAX)
            .min(probe.len());
        while probe_len < probe_cap {
            match file.read(&mut probe[probe_len..probe_cap]) {
                Ok(0) => break,
                Ok(n) => probe_len += n,
                Err(ref e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(err) => return Ok(FileOutcome::Unreadable(format!("{rel}: {err}"))),
            }
        }
        if probe[..probe_len].contains(&0) {
            return Ok(FileOutcome::Binary);
        }
        if probe_len as u64 > read_limit {
            return Ok(FileOutcome::Unreadable(format!(
                "{rel}: file grew past max_file_bytes ({read_limit})"
            )));
        }
        let mut buf = Vec::with_capacity(
            usize::try_from(size.min(read_limit))
                .unwrap_or(probe_len)
                .max(probe_len),
        );
        buf.extend_from_slice(&probe[..probe_len]);
        if probe_len == probe_cap {
            let rem_limit = read_limit.saturating_sub(probe_len as u64);
            if let Err(err) = file.take(rem_limit.saturating_add(1)).read_to_end(&mut buf) {
                return Ok(FileOutcome::Unreadable(format!("{rel}: {err}")));
            }
            if buf.len() as u64 > read_limit {
                return Ok(FileOutcome::Unreadable(format!(
                    "{rel}: file grew past max_file_bytes ({read_limit})"
                )));
            }
        }
        buf
    };
    let actual_bytes = raw.len() as u64;
    let Ok(text) = String::from_utf8(raw) else {
        return Ok(FileOutcome::Binary);
    };
    let (tokens, half_width_95, was_sampled) = match sampled {
        Some(so) => {
            let est = counter.estimate_sampled(&text, so)?;
            let hw = if est.exact_fallback {
                0.0
            } else {
                est.upper_bound_95.saturating_sub(est.tokens) as f64
            };
            (est.tokens, hw, !est.exact_fallback)
        }
        None => (counter.text_tokens(&text)?, 0.0, false),
    };
    Ok(FileOutcome::Counted {
        path: path.to_path_buf(),
        rel,
        bytes: actual_bytes,
        tokens,
        half_width_95,
        was_sampled,
    })
}

/// Lexically normalize `.` and `..` when joining relative gitdir/commondir paths onto a
/// canonicalized path (needed on Windows where `\\?\` verbatim paths disable Win32 normalization).
fn normalize_join(base: &Path, rel: &str) -> PathBuf {
    let rel_path = Path::new(rel);
    if rel_path.is_absolute() {
        return rel_path.to_path_buf();
    }
    let mut out = base.to_path_buf();
    for comp in rel_path.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            Component::Normal(part) => out.push(part),
            Component::RootDir | Component::Prefix(_) => out.push(comp.as_os_str()),
        }
    }
    out
}

fn resolve_git_exclude(git_root: &Path) -> Option<PathBuf> {
    let dot_git = git_root.join(".git");
    if dot_git.is_dir() {
        let p = dot_git.join("info").join("exclude");
        return p.is_file().then_some(p);
    }
    // Support git worktrees / submodules where `.git` is a regular file containing `gitdir: <path>`.
    if dot_git.is_file()
        && let Some(text) = read_small_text(&dot_git, MAX_IGNORE_FILE_BYTES)
        && let Some(raw_dir) = text.lines().next().and_then(|l| l.strip_prefix("gitdir:"))
    {
        let raw_dir = raw_dir.trim();
        let git_dir = normalize_join(git_root, raw_dir);
        let p = git_dir.join("info").join("exclude");
        if p.is_file() {
            return Some(p);
        }
        // Linked worktrees point at `<common>/worktrees/<name>`; also check `<commondir>/info/exclude`.
        if let Some(common) = read_small_text(&git_dir.join("commondir"), MAX_IGNORE_FILE_BYTES) {
            let common = common.trim();
            let common_dir = normalize_join(&git_dir, common);
            let cp = common_dir.join("info").join("exclude");
            if cp.is_file() {
                return Some(cp);
            }
        }
    }
    None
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
    if !root.is_dir() {
        return Err(format!("directory not found: {}", opts.root.display()).into());
    }
    let mut scopes = Vec::new();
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
            if let Some(exclude) = resolve_git_exclude(&groot) {
                load_ignore_scope(&groot, &[exclude], &mut scopes);
            }
            if groot != root {
                load_ignore_scope(
                    &groot,
                    &IGNORE_NAMES.map(|name| groot.join(name)),
                    &mut scopes,
                );
                for anc in ancestors.iter().rev() {
                    if anc != &root {
                        load_ignore_scope(
                            anc,
                            &IGNORE_NAMES.map(|name| anc.join(name)),
                            &mut scopes,
                        );
                    }
                }
            }
        }
    }
    let exclude_scope = if opts.excludes.is_empty() {
        None
    } else {
        IgnoreScope::from_lines(
            &root,
            opts.excludes.iter().map(String::as_str),
            MAX_IGNORE_RULES_PER_FILE,
        )
    };

    let mut discovered = Vec::new();
    let mut walk_stats = WalkStats {
        skipped_large: 0,
        skipped_symlinks: 0,
        skipped_unreadable: 0,
        warnings: Vec::new(),
    };
    collect_files(
        &root,
        0,
        opts,
        &mut scopes,
        exclude_scope.as_ref(),
        &mut discovered,
        &mut walk_stats,
    );

    // Sort descending by file size so large files start early across Rayon workers,
    // minimizing tail latency without changing final deterministic report ordering.
    discovered.sort_unstable_by_key(|(_, sz)| std::cmp::Reverse(*sz));

    let outcomes: Vec<FileOutcome> = {
        #[cfg(feature = "parallel")]
        {
            use rayon::prelude::*;
            discovered
                .par_iter()
                .with_max_len(1)
                .map(|(path, size)| {
                    count_one_file(
                        counter,
                        &root,
                        path,
                        *size,
                        opts.max_file_bytes,
                        opts.sampled,
                    )
                })
                .collect::<Result<Vec<_>, _>>()
                .map_err(|e| -> Box<dyn std::error::Error> { e })?
        }
        #[cfg(not(feature = "parallel"))]
        {
            discovered
                .iter()
                .map(|(path, size)| {
                    count_one_file(
                        counter,
                        &root,
                        path,
                        *size,
                        opts.max_file_bytes,
                        opts.sampled,
                    )
                })
                .collect::<Result<Vec<_>, _>>()
                .map_err(|e| -> Box<dyn std::error::Error> { e })?
        }
    };

    let mut skipped_binary = 0usize;
    let mut total_bytes = 0u64;
    let mut total_tokens = 0u64;
    let mut sum_hw_sq = 0.0f64;
    let mut any_sampled = false;
    let mut rows: Vec<(PathBuf, String, u64, u64, bool, f64)> = Vec::with_capacity(outcomes.len());
    for item in outcomes {
        match item {
            FileOutcome::Binary => skipped_binary += 1,
            FileOutcome::Unreadable(msg) => {
                walk_stats.skipped_unreadable += 1;
                push_warning(&mut walk_stats.warnings, format!("skipped {msg}"));
            }
            FileOutcome::Counted {
                path,
                rel,
                bytes,
                tokens,
                half_width_95,
                was_sampled,
            } => {
                total_bytes = total_bytes.saturating_add(bytes);
                total_tokens = total_tokens.saturating_add(tokens);
                if was_sampled {
                    any_sampled = true;
                    sum_hw_sq += half_width_95 * half_width_95;
                }
                rows.push((path, rel, bytes, tokens, was_sampled, half_width_95));
            }
        }
    }

    let mut agg_hw = sum_hw_sq.sqrt().ceil() as u64;
    let exact_only_tokens: u64 = rows
        .iter()
        .filter(|r| !r.4)
        .fold(0u64, |acc, r| acc.saturating_add(r.3));
    let guard_band = agg_hw
        .saturating_mul(2)
        .max(((total_tokens as f64) * 0.01).ceil() as u64);
    let has_sparse_sampled = rows
        .iter()
        .any(|row| row.4 && (row.3 == 0 || row.3.saturating_mul(20) < row.2));
    // Hard `--budget` gate: only trust a sampled verdict without escalating when mathematically
    // proven (`bytes_upper_bound_tokens() && total_bytes <= b` or exact files alone exceed `b`),
    // unless the caller explicitly opted into `--provisional-budget`.
    let needs_escalation = if let Some(b) = opts.budget
        && any_sampled
    {
        if opts.provisional_budget {
            (total_tokens.saturating_sub(guard_band) <= b
                && total_tokens.saturating_add(guard_band) >= b)
                || (has_sparse_sampled && total_bytes > b)
        } else {
            let proven_fit = counter.bytes_upper_bound_tokens() && total_bytes <= b;
            let proven_over = exact_only_tokens > b;
            !proven_fit && !proven_over
        }
    } else {
        false
    };
    if needs_escalation {
        let escalate_one = |row: &mut (PathBuf, String, u64, u64, bool, f64)| -> Result<Option<String>, tocolo::Error> {
            if !row.4 {
                return Ok(None);
            }
            if row.2 <= MAX_ESCALATION_FILE_BYTES
                && let Some(text) = read_small_text(&row.0, MAX_ESCALATION_FILE_BYTES)
            {
                let tok = counter.text_tokens(&text)?;
                row.2 = text.len() as u64;
                row.3 = tok;
                row.4 = false;
                row.5 = 0.0;
                Ok(None)
            } else {
                Ok(Some(format!(
                    "retained sampled estimate for {} during budget escalation",
                    row.1
                )))
            }
        };
        #[cfg(feature = "parallel")]
        let esc_warnings: Vec<Option<String>> = {
            use rayon::prelude::*;
            rows.par_iter_mut()
                .with_max_len(1)
                .map(escalate_one)
                .collect::<Result<Vec<_>, _>>()?
        };
        #[cfg(not(feature = "parallel"))]
        let esc_warnings: Vec<Option<String>> = rows
            .iter_mut()
            .map(escalate_one)
            .collect::<Result<Vec<_>, _>>()?;
        let mut exact_total = 0u64;
        let mut exact_bytes = 0u64;
        let mut residual_hw_sq = 0.0f64;
        let mut remaining_sampled = false;
        for (row, warn) in rows.iter().zip(esc_warnings) {
            if let Some(msg) = warn {
                push_warning(&mut walk_stats.warnings, msg);
            }
            if row.4 {
                remaining_sampled = true;
                residual_hw_sq += row.5 * row.5;
            }
            exact_bytes = exact_bytes.saturating_add(row.2);
            exact_total = exact_total.saturating_add(row.3);
        }
        total_bytes = exact_bytes;
        total_tokens = exact_total;
        any_sampled = remaining_sampled;
        agg_hw = if remaining_sampled {
            residual_hw_sq.sqrt().ceil() as u64
        } else {
            0
        };
    }

    rows.sort_by(|a, b| b.3.cmp(&a.3).then_with(|| a.1.cmp(&b.1)));

    let files_counted = rows.len();
    let post_exact_only_tokens: u64 = rows
        .iter()
        .filter(|r| !r.4)
        .fold(0u64, |acc, r| acc.saturating_add(r.3));
    let limit = if opts.top == 0 {
        rows.len()
    } else {
        opts.top.min(rows.len())
    };
    let files: Vec<FileTokenRow> = rows
        .into_iter()
        .take(limit)
        .map(|(_, path, bytes, tokens, _, _)| {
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

    let (lower_bound_95, upper_bound_95) = if any_sampled {
        (
            Some(total_tokens.saturating_sub(agg_hw)),
            Some(total_tokens.saturating_add(agg_hw)),
        )
    } else {
        (None, None)
    };

    let context = counter.check_context(total_tokens, 0)?;
    let estimated_cost = match counter.estimate_cost(
        &Usage {
            input: total_tokens,
            ..Default::default()
        },
        opts.price_sheet,
    ) {
        Ok(cost) => Some(cost),
        Err(tocolo::Error::Unsupported(_)) => None,
        Err(err) => return Err(err.into()),
    };
    let (budget_fits, budget_provisional) = match opts.budget {
        None => (None, false),
        Some(b) if !any_sampled => (
            Some(total_tokens <= b),
            counter.text_quality() != tocolo::Quality::Exact,
        ),
        Some(b) if opts.provisional_budget => (Some(total_tokens <= b), true),
        Some(b) => {
            if counter.bytes_upper_bound_tokens() && total_bytes <= b {
                (Some(true), counter.text_quality() != tocolo::Quality::Exact)
            } else if post_exact_only_tokens > b {
                (
                    Some(false),
                    counter.text_quality() != tocolo::Quality::Exact,
                )
            } else {
                // Sampled files exceeded MAX_ESCALATION_FILE_BYTES and could not prove the budget.
                (None, true)
            }
        }
    };

    Ok(DirCountReport {
        model: counter.model().id.clone(),
        root: opts.root.to_string_lossy().into_owned(),
        files_counted,
        skipped_binary,
        skipped_large: walk_stats.skipped_large,
        skipped_symlinks: walk_stats.skipped_symlinks,
        skipped_unreadable: walk_stats.skipped_unreadable,
        total_bytes,
        total_tokens,
        sampled: any_sampled,
        lower_bound_95,
        upper_bound_95,
        context,
        estimated_cost,
        budget: opts.budget,
        budget_fits,
        budget_provisional,
        warnings: walk_stats.warnings,
        files,
    })
}

fn escape_md_cell(s: &str) -> String {
    crate::sanitize_terminal_text(&s.replace('|', "\\|").replace(['\r', '\n'], " "))
}

pub fn print_count_dir_table(report: &DirCountReport) {
    let ci_note = match (report.lower_bound_95, report.upper_bound_95) {
        (Some(lo), Some(hi)) => format!(" (nominal 95% sampling interval {lo}..={hi})"),
        _ => String::new(),
    };
    println!(
        "Model: {} | Files: {} | Total tokens: {}{} | Bytes: {}",
        crate::sanitize_terminal_text(&report.model),
        report.files_counted,
        report.total_tokens,
        ci_note,
        report.total_bytes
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
            escape_md_cell(&f.path),
            f.tokens,
            f.share_pct,
            f.bytes
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rule_matches(pat: &str, path: &str, is_dir: bool) -> bool {
        let scope = IgnoreScope::from_lines(
            Path::new("/repo"),
            std::iter::once(pat),
            MAX_IGNORE_RULES_PER_FILE,
        )
        .expect("valid pattern");
        let p = Path::new(path);
        let name = p
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        let mut ignored = false;
        scope.apply(p, &name, is_dir, &mut ignored);
        ignored
    }

    #[test]
    fn full_gitignore_does_not_suppress_later_tocolo_rules() {
        let dir = tempfile::tempdir().unwrap();
        let base = dir.path();
        fs::write(
            base.join(".gitignore"),
            "keep.txt\n".repeat(MAX_IGNORE_RULES_PER_FILE),
        )
        .unwrap();
        fs::write(base.join(".lexcountignore"), "legacy.txt\n").unwrap();
        fs::write(base.join(".tocoloignore"), "!keep.txt\nlocal.txt\n").unwrap();
        let mut scopes = Vec::new();
        load_ignore_scope(base, &IGNORE_NAMES.map(|name| base.join(name)), &mut scopes);
        let ignored = |name: &str| is_ignored(&scopes, &base.join(name), name, false);
        assert!(!ignored("keep.txt"));
        assert!(ignored("legacy.txt"));
        assert!(ignored("local.txt"));
    }

    #[test]
    fn directory_cost_distinguishes_missing_and_invalid_rates() {
        let dir = tempfile::tempdir().unwrap();
        fs::write(dir.path().join("text"), "one file").unwrap();
        let c = Counter::new("claude-opus-5-5", Default::default()).unwrap();
        let count = |sheet: &PriceSheet| {
            run_count_dir(
                &c,
                &CountDirOptions {
                    root: dir.path(),
                    respect_ignore: false,
                    include_hidden: false,
                    extensions: None,
                    excludes: &[],
                    max_file_bytes: 1024,
                    top: 0,
                    budget: None,
                    provisional_budget: false,
                    price_sheet: Some(sheet),
                    sampled: None,
                },
            )
        };
        let missing = PriceSheet::empty("contract");
        assert!(count(&missing).unwrap().estimated_cost.is_none());
        let invalid = missing.with_model(
            "claude-opus-5-5",
            tocolo::Rates {
                input: Some(1),
                batch_discount_bps: Some(10_001),
                ..Default::default()
            },
        );
        assert!(
            count(&invalid)
                .unwrap_err()
                .to_string()
                .contains("batch_discount_bps")
        );
    }

    #[test]
    fn fuzz_gitignore_glob_parser_never_panics_and_handles_edge_cases() {
        assert!(rule_matches(r"\#notes.txt", "/repo/#notes.txt", false));
        assert!(rule_matches(
            r"\!important.md",
            "/repo/!important.md",
            false
        ));
        assert!(rule_matches(r"foo\   ", "/repo/foo ", false));
        assert!(rule_matches(r"\é.rs", "/repo/é.rs", false));
        assert!(rule_matches("[!a-z].txt", "/repo/1.txt", false));
        assert!(!rule_matches("[!a-z].txt", "/repo/a.txt", false));
        assert!(rule_matches("build/", "/repo/build", true));
        assert!(!rule_matches("build/", "/repo/build", false));
        // Wave B2 edge cases: escaped `]`, mid-segment `**`, positive range never crosses `/`.
        assert!(rule_matches(r"[a\]b].txt", "/repo/].txt", false));
        assert!(!rule_matches("foo**bar", "/repo/foo/x/bar", false));
        assert!(rule_matches("foo**bar", "/repo/fooxbar", false));
        assert!(!rule_matches("a[.-0]b", "/repo/a/b", false));
        assert!(rule_matches("a[.-0]b", "/repo/a.b", false));

        // Deterministic fuzz sweep over 500 adversarial patterns (never panics).
        let tokens = [
            "*", "**", "**/", "?", "/", "\\", "[", "]", "!", "^", "#", " ", "a", "z", "-", "é",
            "南", "🧪", "\\ ", "\\!", "\\#", "[!]", "[]", "[a-z]", r"\]", "\r\n",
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
            if let Some(scope) =
                IgnoreScope::from_lines(Path::new("/repo"), std::iter::once(pat.as_str()), 64)
            {
                for p in probes {
                    let name = p
                        .file_name()
                        .map(|n| n.to_string_lossy().into_owned())
                        .unwrap_or_default();
                    let mut ignored = false;
                    scope.apply(p, &name, false, &mut ignored);
                    scope.apply(p, &name, true, &mut ignored);
                }
            }
        }
    }
}
