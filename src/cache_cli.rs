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
use tempfile::NamedTempFile;

const BUNDLE_MAGIC: &[u8; 8] = b"LXCB0001";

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

fn verified(file: &Path, pin: &Artifact) -> Result<bool, Error> {
    let mut input = match fs::File::open(file) {
        Ok(f) => f,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(false),
        Err(e) => return Err(e.into()),
    };
    if input.metadata()?.len() != pin.bytes {
        return Ok(false);
    }
    let mut digest = Sha256::new();
    io::copy(&mut input, &mut digest)?;
    Ok(format!("{:x}", digest.finalize()) == pin.sha256)
}

fn pin_by_sha256() -> BTreeMap<&'static str, (&'static str, &'static Artifact)> {
    let mut map = BTreeMap::new();
    for m in lexcount::models() {
        if let Some(repo) = m.artifact.as_deref()
            && let Some(pin) = lexcount::artifact(repo)
        {
            map.entry(pin.sha256.as_str()).or_insert((repo, pin));
        }
    }
    map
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
        let mut temp = NamedTempFile::new_in(directory)?;
        match file {
            Some(file) => {
                io::copy(&mut fs::File::open(file)?, temp.as_file_mut())?;
            }
            None => {
                let mut cmd = Command::new("curl");
                cmd.args([
                    "--proto",
                    "=https",
                    "--proto-redir",
                    "=https",
                    "--fail",
                    "--location",
                    "--retry",
                    "2",
                    "--max-time",
                    "120",
                    "--silent",
                    "--show-error",
                    "--output",
                ])
                .arg(temp.path());
                if url.starts_with("https://huggingface.co/")
                    && let Ok(token) = std::env::var("HF_TOKEN")
                    && !token.is_empty()
                {
                    cmd.arg("-H").arg(format!("Authorization: Bearer {token}"));
                }
                let status = cmd.arg(&url).status()?;
                if !status.success() {
                    return Err(Error::Artifact(format!("curl failed for {repo}: {status}")));
                }
            }
        }
        if !verified(temp.path(), pin)? {
            return Err(Error::Artifact(format!(
                "checksum or length mismatch for {repo}"
            )));
        }
        temp.persist(&path).map_err(|e| e.error)?;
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
            let mut seen = BTreeSet::new();
            let mut installed = Vec::new();
            for m in lexcount::models() {
                if !m.provider.eq_ignore_ascii_case(&provider) {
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
                let (id, repo, pin, _, path, _) = install_one(&m.id, directory, None)?;
                installed.push(json!({
                    "model": id,
                    "artifact": repo,
                    "sha256": pin.sha256,
                    "bytes": pin.bytes,
                    "path": path,
                }));
            }
            if installed.is_empty() {
                return Err(Error::Invalid(format!(
                    "no external artifacts found for provider {provider}"
                )));
            }
            Ok(json!({ "provider": provider, "installed": installed }))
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
                    if !path.is_file() {
                        continue;
                    }
                    let name = entry.file_name().to_string_lossy().into_owned();
                    match known.get(name.as_str()) {
                        Some((repo, pin)) => {
                            if verified(&path, pin)? {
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
            let known = pin_by_sha256();
            let mut removed = Vec::new();
            let mut reclaimed_bytes = 0u64;
            if directory.exists() {
                for entry in fs::read_dir(directory)? {
                    let entry = entry?;
                    let path = entry.path();
                    if !path.is_file() {
                        continue;
                    }
                    let name = entry.file_name().to_string_lossy().into_owned();
                    let keep = match known.get(name.as_str()) {
                        Some((_, pin)) => verified(&path, pin)?,
                        None => false,
                    };
                    if !keep {
                        reclaimed_bytes += entry.metadata()?.len();
                        fs::remove_file(&path)?;
                        removed.push(name);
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
            if let Some(parent) = output.parent()
                && !parent.as_os_str().is_empty()
            {
                fs::create_dir_all(parent)?;
            }
            let mut out = io::BufWriter::new(fs::File::create(&output)?);
            out.write_all(BUNDLE_MAGIC)?;
            out.write_all(&(entries.len() as u32).to_le_bytes())?;
            let mut total_bytes = 0u64;
            for (_, pin, path) in &entries {
                out.write_all(pin.sha256.as_bytes())?;
                out.write_all(&pin.bytes.to_le_bytes())?;
                let mut src = fs::File::open(path)?;
                let copied = io::copy(&mut src, &mut out)?;
                if copied != pin.bytes {
                    return Err(Error::Artifact("artifact changed during bundle".into()));
                }
                total_bytes += copied;
            }
            out.flush()?;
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
            let count = u32::from_le_bytes(count_buf);
            fs::create_dir_all(directory)?;
            let mut imported = Vec::new();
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
                if len != pin.bytes {
                    return Err(Error::Artifact(format!(
                        "bundle length mismatch for {repo}"
                    )));
                }
                let mut temp = NamedTempFile::new_in(directory)?;
                let mut limited = (&mut reader).take(len);
                let copied = io::copy(&mut limited, temp.as_file_mut())?;
                if copied != len || !verified(temp.path(), pin)? {
                    return Err(Error::Artifact(format!(
                        "bundle checksum verification failed for {repo}"
                    )));
                }
                let dest = directory.join(&pin.sha256);
                temp.persist(&dest).map_err(|e| e.error)?;
                imported.push(json!({"artifact": repo, "sha256": pin.sha256, "bytes": len}));
            }
            Ok(json!({
                "directory": directory,
                "imported_count": imported.len(),
                "imported": imported,
            }))
        }
    }
}
