//! Explicit artifact provisioning, used only by the CLI.
use clap::Subcommand;
use lexcount::{Artifact, Error};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    fs, io,
    path::{Path, PathBuf},
    process::Command,
};
use tempfile::NamedTempFile;

#[derive(Subcommand)]
pub enum CacheCommand {
    /// Show the selected revision, digest, URL, license and verified cache status.
    Status { model: String },
    /// Verify and atomically install a local file, or fetch the reviewed URL with curl.
    Install {
        model: String,
        #[arg(long)]
        file: Option<PathBuf>,
    },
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

pub fn run(command: CacheCommand, directory: &Path) -> Result<Value, Error> {
    let id = match &command {
        CacheCommand::Status { model } | CacheCommand::Install { model, .. } => model,
    };
    let m = lexcount::model(id).ok_or_else(|| Error::UnknownModel(id.clone()))?;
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
    if let CacheCommand::Install { file, .. } = command
        && !ready
    {
        fs::create_dir_all(directory)?;
        let mut temp = NamedTempFile::new_in(directory)?;
        match file {
            Some(file) => {
                io::copy(&mut fs::File::open(file)?, temp.as_file_mut())?;
            }
            None => {
                let status = Command::new("curl")
                    .args([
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
                    .arg(temp.path())
                    .arg(&url)
                    .status()?;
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
    Ok(
        json!({"model":m.id,"artifact":repo,"revision":pin.revision,"sha256":pin.sha256,"bytes":pin.bytes,"license":pin.license,"url":url,"path":path,"verified":ready}),
    )
}
