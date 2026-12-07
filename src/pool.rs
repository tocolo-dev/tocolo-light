//! Opt-in, application-owned pool of immutable, verified tokenizer engines.
use crate::{Artifact, Counter, Engine, Error, Options, load_tokenizer};
use std::{
    collections::HashMap,
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
};

#[derive(Hash, Eq, PartialEq)]
struct Key {
    digest: &'static str,
    format: Option<&'static str>,
    chunking: Option<&'static str>,
    pattern: Option<&'static str>,
    ordinary_vocab_size: Option<u32>,
}

type Slot = Mutex<Option<Arc<Engine>>>;

/// Reuses a verified in-memory snapshot for the lifetime of this pool.
/// Create a new pool to pick up repairs or changes in the cache directory.
/// Missing files and failed loads are never cached.
pub struct CounterPool {
    directory: PathBuf,
    engines: Mutex<HashMap<Key, Arc<Slot>>>,
}

impl CounterPool {
    /// Create a new pool backed by the given local SHA-256 artifact cache directory.
    pub fn new(directory: impl AsRef<Path>) -> Self {
        Self {
            directory: directory.as_ref().to_owned(),
            engines: Mutex::default(),
        }
    }

    /// Open a [`Counter`] for `id`, reusing any previously loaded verified engine in this pool.
    pub fn open(&self, id: &str, exact_text: bool) -> Result<Counter, Error> {
        Counter::prepare(
            id,
            Options {
                cache: Some(&self.directory),
                exact_text,
            },
            Some(self),
        )
    }

    /// Compare raw text across pooled candidate models for token count, context fit, and cost.
    pub fn compare_text(
        &self,
        model_ids: &[&str],
        text: &str,
        exact_text: bool,
        options: crate::CompareOptions<'_>,
    ) -> Result<Vec<crate::ModelComparison>, Error> {
        let counters: Vec<Counter> = model_ids
            .iter()
            .map(|id| self.open(id, exact_text))
            .collect::<Result<_, _>>()?;
        crate::compare_text(&counters, text, options)
    }

    /// Compare a structured [`crate::Request`] across pooled candidate models for offline cost routing.
    pub fn compare_request(
        &self,
        model_ids: &[&str],
        request: &crate::Request,
        exact_text: bool,
        options: crate::CompareOptions<'_>,
    ) -> Result<Vec<crate::ModelComparison>, Error> {
        let counters: Vec<Counter> = model_ids
            .iter()
            .map(|id| self.open(id, exact_text))
            .collect::<Result<_, _>>()?;
        crate::compare_request(&counters, request, options)
    }

    pub(super) fn load(
        &self,
        repo: &str,
        pin: &'static Artifact,
    ) -> Result<Option<Arc<Engine>>, Error> {
        let key = Key {
            digest: &pin.sha256,
            format: pin.format.as_deref(),
            chunking: pin.chunking.as_deref(),
            pattern: pin.pattern.as_deref(),
            ordinary_vocab_size: pin.ordinary_vocab_size,
        };
        let slot = self
            .engines
            .lock()
            .map_err(|_| Error::Artifact("tokenizer pool lock poisoned".into()))?
            .entry(key)
            .or_default()
            .clone();
        let mut engine = slot
            .lock()
            .map_err(|_| Error::Artifact("tokenizer load lock poisoned".into()))?;
        if let Some(cached) = engine.as_ref() {
            return Ok(Some(Arc::clone(cached)));
        }
        let loaded = load_tokenizer(repo, pin, &self.directory)?.map(Arc::new);
        engine.clone_from(&loaded);
        Ok(loaded)
    }
}

const _: fn() = || {
    fn send_sync<T: Send + Sync>() {}
    send_sync::<CounterPool>();
    send_sync::<Counter>();
};
