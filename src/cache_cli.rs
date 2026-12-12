//! Explicit artifact provisioning, verification, pruning, and air-gapped bundling (CLI only).
use clap::Subcommand;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    io::{self, Read, Write},
    path::{Path, PathBuf},
    process::Command,
};
use tempfile::{Builder as TempBuilder, TempPath};
use tocolo::{Artifact, Error};

const BUNDLE_MAGIC: &[u8; 8] = b"LXCB0001";
const TEMP_PREFIX: &str = ".tocolo-tmp-";

#[derive(Subcommand)]
pub enum CacheCommand {
    /// Show the selected revision, digest, URL, license and verified cache status.
    Status { model: String },
    /// Verify and atomically install a local file, or fetch the reviewed URL with curl (supports HF_TOKEN).
    Install {
        model: String,
        #[arg(long)]
        file: Option<PathBuf>,
    },
    /// Install all unique pinned artifacts for a catalog provider (e.g. `Qwen`, `google`, `mistral`).
    InstallProvider { provider: String },
    /// Verify every file currently in the cache directory against pinned digests.
    Verify,
    /// Remove corrupt or obsolete digest entries and stale staging files. Preserve other files.
    Prune {
        /// List candidates in would_remove without changing the cache.
        #[arg(long)]
        dry_run: bool,
    },
    /// Pack verified artifacts for one or more models into a portable air-gapped bundle file.
    Bundle {
        #[arg(long, short)]
        output: PathBuf,
        #[arg(required = true)]
        models: Vec<String>,
    },
    /// Verify the entire bundle, then atomically replace each artifact in --cache.
    Import { file: PathBuf },
}

#[cfg(unix)]
fn is_symlink_open_errno(errno: Option<i32>) -> bool {
    #[cfg(target_os = "freebsd")]
    if errno == Some(libc::EMLINK) {
        return true;
    }
    #[cfg(target_os = "netbsd")]
    if errno == Some(libc::EFTYPE) {
        return true;
    }
    errno == Some(libc::ELOOP)
}

fn digest_hex(digest: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(digest.len() * 2);
    for &b in digest {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

fn open_if_pinned_length(file: &Path, pin: &Artifact) -> Result<Option<fs::File>, Error> {
    let input = match crate::file_input::nofollow(file) {
        Ok(f) => f,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(e) if e.kind() == io::ErrorKind::InvalidInput => return Ok(None),
        Err(e) => {
            #[cfg(unix)]
            if is_symlink_open_errno(e.raw_os_error()) {
                return Ok(None);
            }
            return Err(e.into());
        }
    };
    let meta = input.metadata()?;
    if !meta.is_file() || meta.len() != pin.bytes {
        return Ok(None);
    }
    Ok(Some(input))
}

fn verified(file: &Path, pin: &Artifact) -> Result<bool, Error> {
    let Some(input) = open_if_pinned_length(file, pin)? else {
        return Ok(false);
    };
    let mut digest = Sha256::new();
    let mut buf = [0u8; 65_536];
    let mut copied = 0u64;
    let mut limited = input.take(pin.bytes.saturating_add(1));
    loop {
        let n = limited.read(&mut buf)?;
        if n == 0 {
            break;
        }
        copied = copied.saturating_add(n as u64);
        digest.update(&buf[..n]);
    }
    Ok(copied == pin.bytes && digest_hex(digest.finalize().as_slice()) == pin.sha256)
}

fn pin_by_sha256() -> BTreeMap<&'static str, (&'static str, &'static Artifact)> {
    let mut map = BTreeMap::new();
    for (repo, pin) in tocolo::artifacts() {
        map.entry(pin.sha256.as_str())
            .or_insert((repo.as_str(), pin));
    }
    map
}

fn copy_and_hash_bounded(
    reader: &mut impl Read,
    writer: &mut impl Write,
    pin: &Artifact,
    repo: &str,
) -> Result<(), Error> {
    let mut buf = [0u8; 65_536];
    let mut digest = Sha256::new();
    let mut total = 0u64;
    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        total = total.saturating_add(n as u64);
        if total > pin.bytes {
            return Err(Error::Artifact(format!(
                "download or file size exceeded pinned {} bytes for {repo}",
                pin.bytes
            )));
        }
        digest.update(&buf[..n]);
        writer.write_all(&buf[..n])?;
    }
    writer.flush()?;
    if total != pin.bytes || digest_hex(digest.finalize().as_slice()) != pin.sha256 {
        return Err(Error::Artifact(format!(
            "checksum or length mismatch for {repo}"
        )));
    }
    Ok(())
}

fn download_via_curl_bounded(
    url: &str,
    directory: &Path,
    pin: &Artifact,
    repo: &str,
) -> Result<TempPath, Error> {
    const MAX_HF_TOKEN_BYTES: usize = 8192;
    if !url.starts_with("https://") {
        return Err(Error::Invalid(format!(
            "refusing non-HTTPS artifact URL for {repo}"
        )));
    }
    let mut auth_header: Option<String> = None;
    if url.starts_with("https://huggingface.co/")
        && let Ok(token) = std::env::var("HF_TOKEN")
        && !token.is_empty()
    {
        if token.len() > MAX_HF_TOKEN_BYTES {
            return Err(Error::Invalid("HF_TOKEN exceeds 8192-byte limit".into()));
        }
        if token.bytes().any(|b| b < 0x20 || b == 0x7f) {
            return Err(Error::Invalid(
                "HF_TOKEN must not contain control characters".into(),
            ));
        }
        let escaped = token.replace('\\', "\\\\").replace('"', "\\\"");
        auth_header = Some(format!("header = \"Authorization: Bearer {escaped}\"\n"));
    }
    let max_bytes = pin.bytes.to_string();
    let mut last_err: Option<Error> = None;
    for attempt in 0..3 {
        let mut temp = TempBuilder::new()
            .prefix(TEMP_PREFIX)
            .tempfile_in(directory)?;
        let mut cmd = Command::new("curl");
        // Send credentials only through the scoped stdin configuration below.
        cmd.env_remove("HF_TOKEN");
        // `--disable` MUST come first so `~/.curlrc` cannot inject `--insecure` or `--location-trusted`.
        // Streaming stdout directly into an already-open 0600 temp file avoids both `--output`
        // symlink TOCTOU races and chunked `--max-filesize` disk-fill bypasses.
        cmd.args([
            "--disable",
            "--proto",
            "=https",
            "--proto-redir",
            "=https",
            "--fail",
            "--location",
            "--max-redirs",
            "5",
            "--connect-timeout",
            "15",
            "--max-time",
            "120",
            "--max-filesize",
            &max_bytes,
            "--silent",
            "--show-error",
        ])
        .stdout(std::process::Stdio::piped());
        if auth_header.is_some() {
            cmd.arg("--config").arg("-");
            cmd.stdin(std::process::Stdio::piped());
        }
        let mut child = cmd.arg("--").arg(url).spawn()?;
        let write_res = if let Some(ref cfg) = auth_header {
            if let Some(mut stdin) = child.stdin.take() {
                stdin.write_all(cfg.as_bytes())
            } else {
                Ok(())
            }
        } else {
            Ok(())
        };
        let copy_res = if let Some(mut stdout) = child.stdout.take() {
            copy_and_hash_bounded(&mut stdout, temp.as_file_mut(), pin, repo)
        } else {
            Err(Error::Artifact(format!(
                "missing curl stdout pipe for {repo}"
            )))
        };
        if copy_res.is_err() {
            let _ = child.kill();
        }
        let status = child.wait()?;
        if let Err(e) = write_res {
            last_err = Some(e.into());
        } else if !status.success() {
            last_err = Some(Error::Artifact(format!("curl failed for {repo}: {status}")));
        } else {
            match copy_res {
                Ok(()) => return Ok(temp.into_temp_path()),
                Err(e) => last_err = Some(e),
            }
        }
        if attempt < 2 {
            std::thread::sleep(std::time::Duration::from_millis(250 * (attempt + 1) as u64));
        }
    }
    Err(last_err.unwrap_or_else(|| Error::Artifact(format!("curl failed for {repo}"))))
}

// The final rename replaces a symlink itself, never its target. A directory
// or special file in the destination slot requires explicit cleanup.
fn check_destination(dest: &Path) -> Result<(), Error> {
    match fs::symlink_metadata(dest) {
        Ok(meta) if meta.is_file() || meta.is_symlink() => Ok(()),
        Ok(_) => Err(Error::Artifact(format!(
            "expected a file at cache destination {}",
            dest.display()
        ))),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(e.into()),
    }
}

fn persist_verified(temp: tempfile::TempPath, dest: &Path, pin: &Artifact) -> Result<(), Error> {
    match temp.persist(dest) {
        Ok(()) => Ok(()),
        Err(e)
            if e.error.kind() == io::ErrorKind::PermissionDenied
                || (cfg!(windows) && e.error.raw_os_error() == Some(32)) =>
        {
            if verified(dest, pin)? {
                Ok(())
            } else {
                Err(e.error.into())
            }
        }
        Err(e) => Err(e.error.into()),
    }
}

fn install_one(
    id: &str,
    directory: &Path,
    file: Option<&Path>,
) -> Result<
    (
        String,
        &'static str,
        &'static Artifact,
        String,
        PathBuf,
        bool,
    ),
    Error,
> {
    let m = tocolo::model(id).ok_or_else(|| Error::UnknownModel(id.to_owned()))?;
    let repo = m
        .artifact
        .as_deref()
        .ok_or_else(|| Error::Unsupported(format!("{id} has no external tokenizer")))?;
    let pin = tocolo::artifact(repo).expect("reviewed registry");
    let url = pin.url.clone().unwrap_or_else(|| {
        format!(
            "https://huggingface.co/{repo}/resolve/{}/tokenizer.json",
            pin.revision
        )
    });
    let path = directory.join(&pin.sha256);
    let mut ready = verified(&path, pin)?;
    if !ready {
        check_destination(&path)?;
        fs::create_dir_all(directory)?;
        let temp_path = match file {
            Some(file) => {
                let mut temp = TempBuilder::new()
                    .prefix(TEMP_PREFIX)
                    .tempfile_in(directory)?;
                let mut src = crate::file_input::input(file)?;
                let meta = src.metadata()?;
                if meta.len() != pin.bytes {
                    return Err(Error::Artifact(format!(
                        "length mismatch for {repo}: expected {} bytes, got {}",
                        pin.bytes,
                        meta.len()
                    )));
                }
                copy_and_hash_bounded(&mut src, temp.as_file_mut(), pin, repo)?;
                temp.into_temp_path()
            }
            None => download_via_curl_bounded(&url, directory, pin, repo)?,
        };
        persist_verified(temp_path, &path, pin)?;
        ready = true;
    }
    Ok((m.id.clone(), repo, pin, url, path, ready))
}

pub fn run(command: CacheCommand, directory: &Path) -> Result<Value, Error> {
    match command {
        CacheCommand::Status { model } => {
            let m = tocolo::model(&model).ok_or(Error::UnknownModel(model))?;
            let repo = m
                .artifact
                .as_deref()
                .ok_or_else(|| Error::Unsupported(format!("{} has no external tokenizer", m.id)))?;
            let pin = tocolo::artifact(repo).expect("reviewed registry");
            let url = pin.url.clone().unwrap_or_else(|| {
                format!(
                    "https://huggingface.co/{repo}/resolve/{}/tokenizer.json",
                    pin.revision
                )
            });
            let path = directory.join(&pin.sha256);
            let ready = verified(&path, pin)?;
            Ok(json!({
                "model": m.id,
                "artifact": repo,
                "revision": pin.revision,
                "sha256": pin.sha256,
                "bytes": pin.bytes,
                "license": pin.license,
                "url": url,
                "path": path.to_string_lossy(),
                "verified": ready,
            }))
        }
        CacheCommand::Install { model, file } => {
            let (id, repo, pin, url, path, ready) =
                install_one(&model, directory, file.as_deref())?;
            Ok(json!({
                "model": id,
                "artifact": repo,
                "revision": pin.revision,
                "sha256": pin.sha256,
                "bytes": pin.bytes,
                "license": pin.license,
                "url": url,
                "path": path.to_string_lossy(),
                "verified": ready,
            }))
        }
        CacheCommand::InstallProvider { provider } => {
            let provider_matches = |catalog_provider: &str, model_id: &str| {
                if catalog_provider.eq_ignore_ascii_case(&provider) {
                    return true;
                }
                if model_id
                    .split_once('/')
                    .is_some_and(|(ns, _)| ns.eq_ignore_ascii_case(&provider))
                {
                    return true;
                }
                let norm = |s: &str| {
                    let low = s.to_ascii_lowercase();
                    match low.as_str() {
                        "qwen" | "alibaba" | "dashscope" => "alibaba".to_owned(),
                        "mistral" | "mistralai" => "mistral".to_owned(),
                        "zai" | "zai-org" | "z-ai" | "zhipu" => "zai".to_owned(),
                        "deepseek" | "deepseek-ai" => "deepseek".to_owned(),
                        "moonshot" | "moonshotai" => "moonshotai".to_owned(),
                        "meta" | "meta-llama" | "meta-models" => "meta".to_owned(),
                        "google" | "gemini" | "vertex" => "google".to_owned(),
                        "xai" | "x-ai" => "xai".to_owned(),
                        "minimax" | "minimaxai" => "minimax".to_owned(),
                        "cohere" | "coherelabs" => "cohere".to_owned(),
                        "xiaomi" | "xiaomimimo" => "xiaomi".to_owned(),
                        "amazon" | "amazon-bedrock" | "amazon-fmr" => "amazon".to_owned(),
                        "liquid" | "liquidai" => "liquidai".to_owned(),
                        "ibm" | "ibm-granite" => "ibm-granite".to_owned(),
                        "stepfun" | "stepfun-ai" => "stepfun".to_owned(),
                        _ => low,
                    }
                };
                norm(&provider) == norm(catalog_provider)
            };
            let mut seen = BTreeSet::new();
            let mut installed = Vec::new();
            let mut failed = Vec::new();
            for m in tocolo::models() {
                if !provider_matches(&m.provider, &m.id) {
                    continue;
                }
                let Some(repo) = m.artifact.as_deref() else {
                    continue;
                };
                let Some(pin) = tocolo::artifact(repo) else {
                    continue;
                };
                if !seen.insert(pin.sha256.as_str()) {
                    continue;
                }
                match install_one(&m.id, directory, None) {
                    Ok((id, repo, pin, _, path, _)) => {
                        installed.push(json!({
                            "model": id,
                            "artifact": repo,
                            "sha256": pin.sha256,
                            "bytes": pin.bytes,
                            "path": path.to_string_lossy(),
                        }));
                    }
                    Err(err) => {
                        failed.push(json!({
                            "model": m.id,
                            "artifact": repo,
                            "error": err.to_string(),
                        }));
                    }
                }
            }
            if installed.is_empty() && failed.is_empty() {
                return Err(Error::Invalid(format!(
                    "no external artifacts found for provider {provider}"
                )));
            }
            if !failed.is_empty() {
                let details: Vec<String> = failed
                    .iter()
                    .take(3)
                    .map(|f| {
                        format!(
                            "{} ({}): {}",
                            f["artifact"].as_str().unwrap_or("unknown"),
                            f["model"].as_str().unwrap_or("unknown"),
                            f["error"].as_str().unwrap_or("unknown error")
                        )
                    })
                    .collect();
                return Err(Error::Artifact(format!(
                    "{} of {} artifacts failed to install for provider {provider} ({} installed): {}",
                    failed.len(),
                    installed.len() + failed.len(),
                    installed.len(),
                    details.join("; ")
                )));
            }
            Ok(json!({
                "provider": provider,
                "installed_count": installed.len(),
                "failed_count": failed.len(),
                "installed": installed,
                "failed": failed,
            }))
        }
        CacheCommand::Verify => {
            let known = pin_by_sha256();
            let mut valid = Vec::new();
            let mut corrupt = Vec::new();
            let mut orphaned = Vec::new();
            if directory.try_exists()? {
                let mut entries: Vec<_> =
                    fs::read_dir(directory)?.collect::<Result<Vec<_>, _>>()?;
                entries.sort_by_key(|e| e.file_name());
                for entry in entries {
                    let path = entry.path();
                    let meta = match fs::symlink_metadata(&path) {
                        Ok(m) => m,
                        Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
                        Err(e) => return Err(e.into()),
                    };
                    let name = entry.file_name().to_string_lossy().into_owned();
                    if name.starts_with(TEMP_PREFIX) {
                        continue;
                    }
                    if !meta.file_type().is_file() && !meta.file_type().is_symlink() {
                        if let Some((repo, _)) = known.get(name.as_str()) {
                            corrupt.push(json!({
                                "sha256": name,
                                "artifact": repo,
                                "reason": "expected regular file"
                            }));
                        }
                        continue;
                    }
                    match known.get(name.as_str()) {
                        Some((repo, pin)) => {
                            if !meta.file_type().is_symlink() && verified(&path, pin)? {
                                valid.push(
                                    json!({"sha256": name, "artifact": repo, "bytes": pin.bytes}),
                                );
                            } else {
                                corrupt.push(json!({"sha256": name, "artifact": repo}));
                            }
                        }
                        None => orphaned.push(name),
                    }
                }
            }
            Ok(json!({
                "directory": directory.to_string_lossy(),
                "valid_count": valid.len(),
                "corrupt_count": corrupt.len(),
                "orphaned_count": orphaned.len(),
                "valid": valid,
                "corrupt": corrupt,
                "orphaned": orphaned,
            }))
        }
        CacheCommand::Prune { dry_run } => {
            let known = pin_by_sha256();
            let mut removed = Vec::new();
            let mut would_remove = Vec::new();
            let mut reclaimed_bytes = 0u64;
            if directory.try_exists()? {
                let mut entries: Vec<_> =
                    fs::read_dir(directory)?.collect::<Result<Vec<_>, _>>()?;
                entries.sort_by_key(|e| e.file_name());
                for entry in entries {
                    let path = entry.path();
                    let name = entry.file_name().to_string_lossy().into_owned();
                    let staging = name.starts_with(TEMP_PREFIX);
                    // Verification lists all unknown files. Only Tocolo's own
                    // staging and lowercase digest names are cleanup candidates.
                    if !staging
                        && !(name.len() == 64
                            && name
                                .bytes()
                                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)))
                    {
                        continue;
                    }
                    let meta = match fs::symlink_metadata(&path) {
                        Ok(m) => m,
                        Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
                        Err(e) => return Err(e.into()),
                    };
                    let pin = known.get(name.as_str());
                    if meta.is_dir() {
                        // A nonempty directory is never a tokenizer artifact.
                        if pin.is_none() || fs::read_dir(&path)?.next().is_some() {
                            continue;
                        }
                    } else if !(meta.is_file() || meta.is_symlink()) {
                        continue;
                    } else if staging {
                        if !meta
                            .modified()
                            .ok()
                            .and_then(|t| t.elapsed().ok())
                            .is_some_and(|age| age.as_secs() >= 3600)
                        {
                            continue;
                        }
                    } else if let Some((_, pin)) = pin
                        && meta.is_file()
                        && verified(&path, pin)?
                    {
                        continue;
                    }
                    if dry_run {
                        would_remove.push(name);
                        continue;
                    }
                    // Use a nonrecursive removal even if another writer added
                    // contents between inspection and deletion.
                    let result = if meta.is_dir() {
                        fs::remove_dir(&path)
                    } else {
                        fs::remove_file(&path)
                    };
                    match result {
                        Ok(()) => {
                            if meta.is_file() {
                                reclaimed_bytes = reclaimed_bytes.saturating_add(meta.len());
                            }
                            removed.push(name);
                        }
                        Err(e)
                            if matches!(
                                e.kind(),
                                io::ErrorKind::NotFound | io::ErrorKind::DirectoryNotEmpty
                            ) => {}
                        Err(e) => return Err(e.into()),
                    }
                }
            }
            Ok(json!({
                "directory": directory.to_string_lossy(),
                "dry_run": dry_run,
                "would_remove": would_remove,
                "removed_count": removed.len(),
                "reclaimed_bytes": reclaimed_bytes,
                "removed": removed,
            }))
        }
        CacheCommand::Bundle { output, models } => {
            let mut entries: Vec<(&'static str, &'static Artifact, PathBuf)> = Vec::new();
            let mut seen = BTreeSet::new();
            for id in &models {
                let m = tocolo::model(id).ok_or_else(|| Error::UnknownModel(id.clone()))?;
                let repo = m.artifact.as_deref().ok_or_else(|| {
                    Error::Unsupported(format!("{} has no external tokenizer", m.id))
                })?;
                let pin = tocolo::artifact(repo).expect("reviewed registry");
                if !seen.insert(pin.sha256.as_str()) {
                    continue;
                }
                let path = directory.join(&pin.sha256);
                entries.push((repo, pin, path));
            }
            let parent_dir = output
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .unwrap_or_else(|| Path::new("."));
            fs::create_dir_all(parent_dir)?;
            // A bundle stored alongside the artifacts must not overwrite a
            // digest or be mistaken for a pruning candidate. Compare directory
            // identities after resolving aliases such as symlinks and "..".
            if let Some(name) = output.file_name().and_then(|s| s.to_str())
                && (name.starts_with(TEMP_PREFIX)
                    || (name.len() == 64 && name.bytes().all(|b| b.is_ascii_hexdigit())))
                && parent_dir.canonicalize()? == directory.canonicalize()?
            {
                return Err(Error::Invalid(
                    "bundle output uses a reserved cache filename".into(),
                ));
            }
            let mut temp = TempBuilder::new()
                .prefix(TEMP_PREFIX)
                .tempfile_in(parent_dir)?;
            let mut total_bytes = 0u64;
            {
                let mut out = io::BufWriter::new(temp.as_file_mut());
                out.write_all(BUNDLE_MAGIC)?;
                out.write_all(&(entries.len() as u32).to_le_bytes())?;
                for (repo, pin, path) in &entries {
                    let Some(mut src) = open_if_pinned_length(path, pin)? else {
                        return Err(Error::Artifact(format!(
                            "cache artifact missing or corrupt for {repo} ({})",
                            pin.sha256
                        )));
                    };
                    out.write_all(pin.sha256.as_bytes())?;
                    out.write_all(&pin.bytes.to_le_bytes())?;
                    // Hash exactly the bytes written to the temporary bundle.
                    // Nothing is published unless every digest matches.
                    copy_and_hash_bounded(&mut src, &mut out, pin, repo)?;
                    total_bytes += pin.bytes;
                }
                out.flush()?;
            }
            temp.persist(&output).map_err(|e| e.error)?;
            Ok(json!({
                "output": output.to_string_lossy(),
                "artifact_count": entries.len(),
                "payload_bytes": total_bytes,
            }))
        }
        CacheCommand::Import { file } => {
            let known = pin_by_sha256();
            let mut reader = io::BufReader::new(crate::file_input::input(&file)?);
            let mut magic = [0u8; 8];
            reader
                .read_exact(&mut magic)
                .map_err(|_| Error::Artifact("invalid bundle header".into()))?;
            if &magic != BUNDLE_MAGIC {
                return Err(Error::Artifact("unrecognized bundle format".into()));
            }
            let mut count_buf = [0u8; 4];
            reader
                .read_exact(&mut count_buf)
                .map_err(|_| Error::Artifact("truncated bundle count".into()))?;
            let count = u32::from_le_bytes(count_buf) as usize;
            if count > known.len() {
                return Err(Error::Artifact(format!(
                    "bundle entry count {count} exceeds registry size"
                )));
            }
            fs::create_dir_all(directory)?;
            let mut seen = BTreeSet::new();
            let mut staged: Vec<(TempPath, PathBuf, &'static Artifact, Value)> =
                Vec::with_capacity(count);
            let mut copy_buf = [0u8; 65_536];
            for _ in 0..count {
                let mut sha_buf = [0u8; 64];
                reader
                    .read_exact(&mut sha_buf)
                    .map_err(|_| Error::Artifact("truncated bundle digest".into()))?;
                let sha = std::str::from_utf8(&sha_buf)
                    .map_err(|_| Error::Artifact("non-UTF-8 bundle digest".into()))?;
                let mut len_buf = [0u8; 8];
                reader
                    .read_exact(&mut len_buf)
                    .map_err(|_| Error::Artifact("truncated bundle entry length".into()))?;
                let len = u64::from_le_bytes(len_buf);
                let (repo, pin) = known.get(sha).ok_or_else(|| {
                    Error::Artifact(format!("bundle contains unknown artifact {sha}"))
                })?;
                if !seen.insert(pin.sha256.as_str()) {
                    return Err(Error::Artifact(format!(
                        "bundle contains duplicate artifact {repo}"
                    )));
                }
                if len != pin.bytes {
                    return Err(Error::Artifact(format!(
                        "bundle length mismatch for {repo}"
                    )));
                }
                let mut temp = TempBuilder::new()
                    .prefix(TEMP_PREFIX)
                    .tempfile_in(directory)?;
                let mut remaining = len;
                let mut hasher = Sha256::new();
                while remaining > 0 {
                    let want = usize::try_from(remaining.min(copy_buf.len() as u64)).unwrap();
                    let n = reader.read(&mut copy_buf[..want])?;
                    if n == 0 {
                        return Err(Error::Artifact(format!(
                            "truncated bundle payload for {repo}"
                        )));
                    }
                    hasher.update(&copy_buf[..n]);
                    temp.as_file_mut().write_all(&copy_buf[..n])?;
                    remaining -= n as u64;
                }
                if digest_hex(hasher.finalize().as_slice()) != pin.sha256 {
                    return Err(Error::Artifact(format!(
                        "bundle checksum verification failed for {repo}"
                    )));
                }
                // Close the staging file descriptor immediately so importing many artifacts
                // never exhausts process FD limits while still auto-removing on error.
                let temp_path = temp.into_temp_path();
                let dest = directory.join(&pin.sha256);
                staged.push((
                    temp_path,
                    dest,
                    pin,
                    json!({"artifact": repo, "sha256": pin.sha256, "bytes": len}),
                ));
            }
            let mut trailing = [0u8; 1];
            if reader.read(&mut trailing)? != 0 {
                return Err(Error::Artifact(
                    "unexpected trailing bytes in bundle".into(),
                ));
            }
            // Catch known blocked destinations before promoting even the
            // first artifact. Concurrent changes can still affect later renames.
            for (_, dest, _, _) in &staged {
                check_destination(dest)?;
            }
            let mut imported = Vec::with_capacity(staged.len());
            for (temp_path, dest, pin, meta) in staged {
                persist_verified(temp_path, &dest, pin)?;
                imported.push(meta);
            }
            Ok(json!({
                "directory": directory.to_string_lossy(),
                "imported_count": imported.len(),
                "imported": imported,
            }))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FIRST: &str = "sentence-transformers/all-MiniLM-L6-v2";
    const SECOND: &str = "BAAI/bge-base-en-v1.5";

    #[test]
    fn bad_digest_preserves_a_previous_bundle() {
        let dir = tempfile::tempdir().unwrap();
        let output = dir.path().join("offline.lxc");
        let pin = tocolo::artifact(FIRST).unwrap();
        fs::File::create(dir.path().join(&pin.sha256))
            .unwrap()
            .set_len(pin.bytes)
            .unwrap();
        fs::write(&output, b"previous bundle").unwrap();
        let result = run(
            CacheCommand::Bundle {
                output: output.clone(),
                models: vec![FIRST.into()],
            },
            dir.path(),
        );
        assert!(matches!(result, Err(Error::Artifact(_))));
        assert_eq!(fs::read(output).unwrap(), b"previous bundle");
        assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 2);
    }

    #[cfg(unix)]
    #[test]
    fn inaccessible_cache_is_not_an_empty_cache() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("file");
        fs::write(&file, b"ordinary file").unwrap();
        let cache = file.join("cache");
        for command in [CacheCommand::Verify, CacheCommand::Prune { dry_run: true }] {
            assert!(matches!(run(command, &cache), Err(Error::Io(_))));
        }
    }

    #[test]
    #[ignore = "requires pinned MiniLM tokenizer"]
    fn bundle_cannot_replace_cache_entries() {
        let source = PathBuf::from(std::env::var_os("TOCOLO_TEST_CACHE").unwrap());
        let cache = tempfile::tempdir().unwrap();
        let pin = tocolo::artifact(FIRST).unwrap();
        let entry = cache.path().join(&pin.sha256);
        fs::copy(source.join(&pin.sha256), &entry).unwrap();
        fs::create_dir(cache.path().join("nested")).unwrap();
        let result = run(
            CacheCommand::Bundle {
                output: cache.path().join("nested/..").join(&pin.sha256),
                models: vec![FIRST.into()],
            },
            cache.path(),
        );
        assert!(result.is_err(), "replaced an active digest with a bundle");
        assert!(verified(&entry, pin).unwrap());
    }

    #[test]
    #[ignore = "requires pinned MiniLM and BGE tokenizers"]
    fn import_checks_all_destinations_before_replacing_any() {
        let source = PathBuf::from(std::env::var_os("TOCOLO_TEST_CACHE").unwrap());
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("models.lxc");
        run(
            CacheCommand::Bundle {
                output: file.clone(),
                models: vec![FIRST.into(), SECOND.into()],
            },
            &source,
        )
        .unwrap();
        let cache = dir.path().join("new-cache");
        let first = cache.join(&tocolo::artifact(FIRST).unwrap().sha256);
        let blocked = cache.join(&tocolo::artifact(SECOND).unwrap().sha256);
        fs::create_dir_all(&blocked).unwrap();
        fs::write(&first, b"keep").unwrap();
        assert!(run(CacheCommand::Import { file }, &cache).is_err());
        assert!(fs::read(&first).unwrap() == b"keep");
        assert_eq!(fs::read_dir(cache).unwrap().count(), 2);
    }
}
