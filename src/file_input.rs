//! Shared by the library and CLI. An explicit input path may be a symlink to
//! a regular file. Cache entries and files discovered by traversal may not.
use std::{fs, io, path::Path};

pub(crate) fn input(path: &Path) -> io::Result<fs::File> {
    open(path, true)
}

pub(crate) fn nofollow(path: &Path) -> io::Result<fs::File> {
    open(path, false)
}

fn open(path: &Path, follow: bool) -> io::Result<fs::File> {
    let invalid = || io::Error::new(io::ErrorKind::InvalidInput, "path is not a regular file");
    // Check before open, including on hosts without nonblocking file opens.
    let meta = if follow {
        fs::metadata(path)?
    } else {
        fs::symlink_metadata(path)?
    };
    if !meta.is_file() {
        return Err(invalid());
    }
    let mut opts = fs::OpenOptions::new();
    opts.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        // Also cover replacement by a FIFO between the metadata check and open.
        opts.custom_flags(libc::O_NONBLOCK | if follow { 0 } else { libc::O_NOFOLLOW });
    }
    #[cfg(windows)]
    if !follow {
        use std::os::windows::fs::OpenOptionsExt;
        const FILE_FLAG_OPEN_REPARSE_POINT: u32 = 0x0020_0000;
        opts.custom_flags(FILE_FLAG_OPEN_REPARSE_POINT);
    }
    let file = opts.open(path)?;
    // The path may have changed. Validate the actual handle before any reads.
    let opened = file.metadata()?;
    if !opened.is_file() {
        return Err(invalid());
    }
    #[cfg(windows)]
    if !follow {
        use std::os::windows::fs::MetadataExt;
        const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0400;
        if opened.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT != 0 {
            return Err(invalid());
        }
    }
    Ok(file)
}
