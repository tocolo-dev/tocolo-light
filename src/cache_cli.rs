//! Explicit artifact provisioning, verification, pruning, and air-gapped bundling (CLI only).
use clap::Subcommand;
use lexcount::{Artifact, Error};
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

const BUNDLE_MAGIC: &[u8; 8] = b"LXCB0001";
const TEMP_PREFIX: &str = ".lexcount-tmp-";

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
    /// Remove unrecognized or corrupt files from the cache directory.
    Prune,
    /// Pack verified artifacts for one or more models into a portable air-gapped bundle file.
    Bundle {
        #[arg(long, short)]
        output: PathBuf,
        #[arg(required = true)]
        models: Vec<String>,
    },
    /// Verify and atomically import all artifacts from an air-gapped bundle into --cache.
    Import { file: PathBuf },
}

fn open_cache_regular_nofollow(path: &Path) -> io::Result<fs::File> {
    let lmeta = fs::symlink_metadata(path)?;
    if !lmeta.file_type().is_file() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "path is not a regular file",
        ));
    }
    let mut opts = fs::OpenOptions::new();
    opts.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        #[cfg(any(
            target_os = "macos",
            target_os = "ios",
            target_os = "freebsd",
            target_os = "netbsd",
            target_os = "openbsd",
            target_os = "dragonfly"
        ))]
        const O_NOFOLLOW: i32 = 0x0100;
        #[cfg(all(
            target_os = "linux",
            any(
                target_arch = "aarch64",
                target_arch = "arm",
                target_arch = "powerpc",
                target_arch = "powerpc64"
            )
        ))]
        const O_NOFOLLOW: i32 = 0o100000;
        #[cfg(all(
            target_os = "linux",
            any(
                target_arch = "mips",
                target_arch = "mips64",
                target_arch = "sparc",
                target_arch = "sparc64"
            )
        ))]
        const O_NOFOLLOW: i32 = 0x20000;
        #[cfg(all(
            target_os = "linux",
            not(any(
                target_arch = "aarch64",
                target_arch = "arm",
                target_arch = "powerpc",
                target_arch = "powerpc64",
                target_arch = "mips",
                target_arch = "mips64",
                target_arch = "sparc",
                target_arch = "sparc64"
            ))
        ))]
        const O_NOFOLLOW: i32 = 0o400000;
        #[cfg(not(any(
            target_os = "macos",
            target_os = "ios",
            target_os = "freebsd",
            target_os = "netbsd",
            target_os = "openbsd",
            target_os = "dragonfly",
            target_os = "linux"
        )))]
        const O_NOFOLLOW: i32 = 0;
        opts.custom_flags(O_NOFOLLOW);
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::{MetadataExt, OpenOptionsExt};
        const FILE_FLAG_OPEN_REPARSE_POINT: u32 = 0x0020_0000;
        const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0400;
        opts.custom_flags(FILE_FLAG_OPEN_REPARSE_POINT);
        let file = opts.open(path)?;
        let meta = file.metadata()?;
        if !meta.is_file() || (meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT) != 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "path is not a regular file",
            ));
        }
        return Ok(file);
    }
    #[cfg(not(windows))]
    opts.open(path)
}

fn verified(file: &Path, pin: &Artifact) -> Result<bool, Error> {
    let input = match open_cache_regular_nofollow(file) {
        Ok(f) => f,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(false),
        Err(e) if e.kind() == io::ErrorKind::InvalidInput => return Ok(false),
        Err(e) => {
            #[cfg(unix)]
            if matches!(e.raw_os_error(), Some(31 | 40 | 62 | 79)) {
                // ELOOP (Linux=40, macOS/BSD=62), EMLINK (FreeBSD=31), EFTYPE (NetBSD=79):
                // symlink inside cache directory is not valid.
                return Ok(false);
            }
            return Err(e.into());
        }
    };
    let meta = input.metadata()?;
    if !meta.is_file() || meta.len() != pin.bytes {
        return Ok(false);
    }
    let mut digest = Sha256::new();
    let copied = io::copy(&mut input.take(pin.bytes.saturating_add(1)), &mut digest)?;
    Ok(copied == pin.bytes && format!("{:x}", digest.finalize()) == pin.sha256)
}

fn pin_by_sha256() -> BTreeMap<&'static str, (&'static str, &'static Artifact)> {
    let mut map = BTreeMap::new();
    for (repo, pin) in lexcount::artifacts() {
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
    if total != pin.bytes || format!("{:x}", digest.finalize()) != pin.sha256 {
        return Err(Error::Artifact(format!(
            "checksum or length mismatch for {repo}"
        )));
    }
    Ok(())
}

fn verify_file_bounded(path: &Path, pin: &Artifact, repo: &str) -> Result<(), Error> {
    let mut input = open_cache_regular_nofollow(path)?;
    let mut buf = [0u8; 65_536];
    let mut digest = Sha256::new();
    let mut total = 0u64;
    loop {
        let n = input.read(&mut buf)?;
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
    }
    if total != pin.bytes || format!("{:x}", digest.finalize()) != pin.sha256 {
        return Err(Error::Artifact(format!(
            "checksum or length mismatch for {repo}"
        )));
    }
    Ok(())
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
    let m = lexcount::model(id).ok_or_else(|| Error::UnknownModel(id.to_owned()))?;
    let repo = m
        .artifact
        .as_deref()
        .ok_or_else(|| Error::Unsupported(format!("{id} has no external tokenizer")))?;
    let pin = lexcount::artifact(repo).expect("reviewed registry");
    let url = pin.url.clone().unwrap_or_else(|| {
        format!(
            "https://huggingface.co/{repo}/resolve/{}/tokenizer.json",
            pin.revision
        )
    });
    let path = directory.join(&pin.sha256);
    let mut ready = verified(&path, pin)?;
    if !ready {
        fs::create_dir_all(directory)?;
        let temp_path = match file {
            Some(file) => {
                let mut temp = TempBuilder::new()
                    .prefix(TEMP_PREFIX)
                    .tempfile_in(directory)?;
                let mut src = fs::File::open(file)?;
                let meta = src.metadata()?;
                if !meta.is_file() {
                    return Err(Error::Invalid(format!(
                        "artifact source is not a regular file: {}",
                        file.display()
                    )));
                }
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
            None => {
                // Download directly to a closed temp path so `curl --retry 2` cleanly overwrites
                // the temp file on transient failures instead of corrupting streamed stdout.
                let dl_path = TempBuilder::new()
                    .prefix(TEMP_PREFIX)
                    .tempfile_in(directory)?
                    .into_temp_path();
                let max_bytes = pin.bytes.to_string();
                let mut cmd = Command::new("curl");
                cmd.args([
                    "--proto",
                    "=https",
                    "--proto-redir",
                    "=https",
                    "--fail",
                    "--location",
                    "--max-redirs",
                    "5",
                    "--retry",
                    "2",
                    "--connect-timeout",
                    "15",
                    "--max-time",
                    "120",
                    "--max-filesize",
                    &max_bytes,
                    "--silent",
                    "--show-error",
                ])
                .arg("--output")
                .arg(&*dl_path);
                let mut auth_header: Option<String> = None;
                if url.starts_with("https://huggingface.co/")
                    && let Ok(token) = std::env::var("HF_TOKEN")
                    && !token.is_empty()
                {
                    if token.bytes().any(|b| b < 0x20 || b == 0x7f) {
                        return Err(Error::Invalid(
                            "HF_TOKEN must not contain control characters".into(),
                        ));
                    }
                    let escaped = token.replace('\\', "\\\\").replace('"', "\\\"");
                    auth_header = Some(format!("header = \"Authorization: Bearer {escaped}\"\n"));
                    cmd.arg("--config").arg("-");
                    cmd.stdin(std::process::Stdio::piped());
                }
                let mut child = cmd.arg("--").arg(&url).spawn()?;
                let write_res = if let Some(cfg) = auth_header {
                    if let Some(mut stdin) = child.stdin.take() {
                        stdin.write_all(cfg.as_bytes())
                    } else {
                        Ok(())
                    }
                } else {
                    Ok(())
                };
                let status = child.wait()?;
                write_res?;
                if !status.success() {
                    return Err(Error::Artifact(format!("curl failed for {repo}: {status}")));
                }
                verify_file_bounded(&dl_path, pin, repo)?;
                dl_path
            }
        };
        persist_verified(temp_path, &path, pin)?;
        ready = true;
    }
    Ok((m.id.clone(), repo, pin, url, path, ready))
}

pub fn run(command: CacheCommand, directory: &Path) -> Result<Value, Error> {
    match command {
        CacheCommand::Status { model } => {
            let m = lexcount::model(&model).ok_or(Error::UnknownModel(model))?;
            let repo = m
                .artifact
                .as_deref()
                .ok_or_else(|| Error::Unsupported(format!("{} has no external tokenizer", m.id)))?;
            let pin = lexcount::artifact(repo).expect("reviewed registry");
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
                "path": path,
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
                "path": path,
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
                        "moonshot" | "moonshotai" => "moonshot".to_owned(),
                        "meta" | "meta-llama" | "meta-models" => "meta".to_owned(),
                        "google" | "gemini" | "vertex" => "google".to_owned(),
                        "xai" | "x-ai" => "xai".to_owned(),
                        "minimax" | "minimaxai" => "minimax".to_owned(),
                        "cohere" | "coherelabs" => "cohere".to_owned(),
                        "xiaomi" | "xiaomimimo" => "xiaomi".to_owned(),
                        "amazon" | "amazon-bedrock" | "amazon-fmr" => "amazon".to_owned(),
                        "liquid" | "liquidai" => "liquid".to_owned(),
                        "ibm" | "ibm-granite" => "ibm".to_owned(),
                        "stepfun" | "stepfun-ai" => "stepfun".to_owned(),
                        _ => low,
                    }
                };
                norm(&provider) == norm(catalog_provider)
            };
            let mut seen = BTreeSet::new();
            let mut installed = Vec::new();
            let mut failed = Vec::new();
            for m in lexcount::models() {
                if !provider_matches(&m.provider, &m.id) {
                    continue;
                }
                let Some(repo) = m.artifact.as_deref() else {
                    continue;
                };
                let Some(pin) = lexcount::artifact(repo) else {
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
                            "path": path,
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
            if directory.exists() {
                for entry in fs::read_dir(directory)? {
                    let entry = entry?;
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
                "directory": directory,
                "valid_count": valid.len(),
                "corrupt_count": corrupt.len(),
                "orphaned_count": orphaned.len(),
                "valid": valid,
                "corrupt": corrupt,
                "orphaned": orphaned,
            }))
        }
        CacheCommand::Prune => {
            const STALE_TEMP_AGE: std::time::Duration = std::time::Duration::from_secs(3600);
            let known = pin_by_sha256();
            let mut removed = Vec::new();
            let mut reclaimed_bytes = 0u64;
            if directory.exists() {
                for entry in fs::read_dir(directory)? {
                    let entry = entry?;
                    let path = entry.path();
                    let meta = match fs::symlink_metadata(&path) {
                        Ok(m) => m,
                        Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
                        Err(e) => return Err(e.into()),
                    };
                    let name = entry.file_name().to_string_lossy().into_owned();
                    if name.starts_with(TEMP_PREFIX) {
                        let is_stale = meta
                            .modified()
                            .ok()
                            .and_then(|t| t.elapsed().ok())
                            .is_some_and(|age| age >= STALE_TEMP_AGE);
                        if is_stale && (meta.file_type().is_file() || meta.file_type().is_symlink())
                        {
                            match fs::remove_file(&path) {
                                Ok(()) => {
                                    reclaimed_bytes = reclaimed_bytes.saturating_add(meta.len());
                                    removed.push(name);
                                }
                                Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                                Err(e) => return Err(e.into()),
                            }
                        }
                        continue;
                    }
                    if meta.file_type().is_dir() {
                        if known.contains_key(name.as_str()) {
                            match fs::remove_dir_all(&path) {
                                Ok(()) => removed.push(name),
                                Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                                Err(e) => return Err(e.into()),
                            }
                        }
                        continue;
                    }
                    if !meta.file_type().is_file() && !meta.file_type().is_symlink() {
                        continue;
                    }
                    let keep = if meta.file_type().is_symlink() {
                        false
                    } else {
                        match known.get(name.as_str()) {
                            Some((_, pin)) => verified(&path, pin)?,
                            None => false,
                        }
                    };
                    if !keep {
                        match fs::remove_file(&path) {
                            Ok(()) => {
                                reclaimed_bytes = reclaimed_bytes.saturating_add(meta.len());
                                removed.push(name);
                            }
                            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                            Err(e) => return Err(e.into()),
                        }
                    }
                }
            }
            Ok(json!({
                "directory": directory,
                "removed_count": removed.len(),
                "reclaimed_bytes": reclaimed_bytes,
                "removed": removed,
            }))
        }
        CacheCommand::Bundle { output, models } => {
            let mut entries: Vec<(&'static str, &'static Artifact, PathBuf)> = Vec::new();
            let mut seen = BTreeSet::new();
            for id in &models {
                let m = lexcount::model(id).ok_or_else(|| Error::UnknownModel(id.clone()))?;
                let repo = m.artifact.as_deref().ok_or_else(|| {
                    Error::Unsupported(format!("{} has no external tokenizer", m.id))
                })?;
                let pin = lexcount::artifact(repo).expect("reviewed registry");
                if !seen.insert(pin.sha256.as_str()) {
                    continue;
                }
                let path = directory.join(&pin.sha256);
                if !verified(&path, pin)? {
                    return Err(Error::Artifact(format!(
                        "cache artifact missing or corrupt for {id} ({})",
                        pin.sha256
                    )));
                }
                entries.push((repo, pin, path));
            }
            let parent_dir = output
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .unwrap_or_else(|| Path::new("."));
            fs::create_dir_all(parent_dir)?;
            let mut temp = TempBuilder::new()
                .prefix(TEMP_PREFIX)
                .tempfile_in(parent_dir)?;
            let mut total_bytes = 0u64;
            {
                let mut out = io::BufWriter::new(temp.as_file_mut());
                out.write_all(BUNDLE_MAGIC)?;
                out.write_all(&(entries.len() as u32).to_le_bytes())?;
                let mut buf = [0u8; 65_536];
                for (repo, pin, path) in &entries {
                    out.write_all(pin.sha256.as_bytes())?;
                    out.write_all(&pin.bytes.to_le_bytes())?;
                    let mut src = open_cache_regular_nofollow(path)?;
                    let mut hasher = Sha256::new();
                    let mut copied = 0u64;
                    loop {
                        let n = src.read(&mut buf)?;
                        if n == 0 {
                            break;
                        }
                        copied = copied.saturating_add(n as u64);
                        if copied > pin.bytes {
                            return Err(Error::Artifact(format!(
                                "artifact grew beyond pinned {} bytes during bundle for {repo}",
                                pin.bytes
                            )));
                        }
                        hasher.update(&buf[..n]);
                        out.write_all(&buf[..n])?;
                    }
                    if copied != pin.bytes || format!("{:x}", hasher.finalize()) != pin.sha256 {
                        return Err(Error::Artifact(format!(
                            "artifact changed or failed verification during bundle for {repo}"
                        )));
                    }
                    total_bytes += copied;
                }
                out.flush()?;
            }
            temp.persist(&output).map_err(|e| e.error)?;
            Ok(json!({
                "output": output,
                "artifact_count": entries.len(),
                "payload_bytes": total_bytes,
            }))
        }
        CacheCommand::Import { file } => {
            let known = pin_by_sha256();
            let mut reader = io::BufReader::new(fs::File::open(&file)?);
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
                if format!("{:x}", hasher.finalize()) != pin.sha256 {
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
            let mut imported = Vec::with_capacity(staged.len());
            for (temp_path, dest, pin, meta) in staged {
                persist_verified(temp_path, &dest, pin)?;
                imported.push(meta);
            }
            Ok(json!({
                "directory": directory,
                "imported_count": imported.len(),
                "imported": imported,
            }))
        }
    }
}
