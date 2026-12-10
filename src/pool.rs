//! Opt-in, application-owned pool of immutable, verified tokenizer engines.
use crate::{Artifact, Counter, Engine, Error, Options, load_tokenizer};
use std::{
    collections::HashMap,
    path::{Path, PathBuf},
    sync::{Arc, Mutex, RwLock},
};

#[derive(Hash, Eq, PartialEq, Clone, Copy)]
struct Key {
    digest: &'static str,
    format: Option<&'static str>,
    chunking: Option<&'static str>,
    pattern: Option<&'static str>,
    ordinary_vocab_size: Option<u32>,
}

impl Key {
    fn from_pin(pin: &'static Artifact) -> Self {
        Self {
            digest: &pin.sha256,
            format: pin.format.as_deref(),
            chunking: pin.chunking.as_deref(),
            pattern: pin.pattern.as_deref(),
            ordinary_vocab_size: pin.ordinary_vocab_size,
        }
    }
}

type Slot = Mutex<Option<Arc<Engine>>>;

/// Reuses a verified in-memory snapshot for the lifetime of this pool.
/// Create a new pool (or call [`CounterPool::evict`] / [`CounterPool::clear`]) to pick up repairs
/// or changes in the cache directory. Missing files and failed loads are never cached.
pub struct CounterPool {
    directory: PathBuf,
    engines: RwLock<HashMap<Key, Arc<Slot>>>,
}

impl std::fmt::Debug for CounterPool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CounterPool")
            .field("directory", &self.directory)
            .field("loaded_engines", &self.len())
            .finish()
    }
}

impl CounterPool {
    /// Create a new pool backed by the given local SHA-256 artifact cache directory.
    #[must_use]
    pub fn new(directory: impl AsRef<Path>) -> Self {
        Self {
            directory: directory.as_ref().to_owned(),
            engines: RwLock::default(),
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

    /// Number of verified tokenizer engines currently resident in this pool.
    #[must_use]
    pub fn len(&self) -> usize {
        let slots: Vec<Arc<Mutex<Option<Arc<Engine>>>>> = {
            let map = self.engines.read().unwrap_or_else(|e| e.into_inner());
            map.values().cloned().collect()
        };
        slots
            .iter()
            .filter(|slot| slot.lock().unwrap_or_else(|e| e.into_inner()).is_some())
            .count()
    }

    /// True when no tokenizer engines are currently cached in this pool.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Eagerly load and verify the tokenizers for `model_ids` into this pool.
    pub fn preload<S: AsRef<str>>(&self, model_ids: &[S], exact_text: bool) -> Result<(), Error> {
        for id in model_ids {
            let _ = self.open(id.as_ref(), exact_text)?;
        }
        Ok(())
    }

    /// Evict the cached engine backing `model_id`, if present. Returns `true` if an entry was
    /// removed; counters already opened remain valid because they hold their own `Arc`.
    pub fn evict(&self, model_id: &str) -> Result<bool, Error> {
        let (model, _) = crate::catalog::resolve_model(model_id)
            .ok_or_else(|| Error::UnknownModel(model_id.into()))?;
        let Some(repo) = model.artifact.as_deref() else {
            return Ok(false);
        };
        let Some(pin) = crate::artifact(repo) else {
            return Ok(false);
        };
        let key = Key::from_pin(pin);
        let removed = {
            let mut map = self.engines.write().unwrap_or_else(|e| e.into_inner());
            map.remove(&key)
        };
        let mut evicted =
            removed.is_some_and(|slot| slot.lock().unwrap_or_else(|e| e.into_inner()).is_some());
        if pin.format.as_deref() == Some("gemini4_spm_v1")
            && let Some(fallback_pin) = crate::artifact("google/gemma_pytorch")
        {
            let fb_removed = {
                let mut map = self.engines.write().unwrap_or_else(|e| e.into_inner());
                map.remove(&Key::from_pin(fallback_pin))
            };
            if fb_removed
                .is_some_and(|slot| slot.lock().unwrap_or_else(|e| e.into_inner()).is_some())
            {
                evicted = true;
            }
        }
        Ok(evicted)
    }

    /// Evict all cached tokenizer engines from this pool. Existing [`Counter`] instances remain
    /// valid until dropped.
    pub fn clear(&self) {
        self.engines
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
    }

    /// Compare raw text across pooled candidate models for token count, context fit, and cost.
    pub fn compare_text<S: AsRef<str>>(
        &self,
        model_ids: &[S],
        text: &str,
        exact_text: bool,
        options: crate::CompareOptions<'_>,
    ) -> Result<Vec<crate::ModelComparison>, Error> {
        let counters: Vec<Counter> = model_ids
            .iter()
            .map(|id| self.open(id.as_ref(), exact_text))
            .collect::<Result<_, _>>()?;
        crate::compare_text(&counters, text, options)
    }

    /// Compare a structured [`crate::Request`] across pooled candidate models for offline cost routing.
    pub fn compare_request<S: AsRef<str>>(
        &self,
        model_ids: &[S],
        request: &crate::Request,
        exact_text: bool,
        options: crate::CompareOptions<'_>,
    ) -> Result<Vec<crate::ModelComparison>, Error> {
        let counters: Vec<Counter> = model_ids
            .iter()
            .map(|id| self.open(id.as_ref(), exact_text))
            .collect::<Result<_, _>>()?;
        crate::compare_request(&counters, request, options)
    }

    pub(super) fn load(
        &self,
        repo: &str,
        pin: &'static Artifact,
    ) -> Result<Option<Arc<Engine>>, Error> {
        let key = Key::from_pin(pin);
        let slot = {
            let map = self.engines.read().unwrap_or_else(|e| e.into_inner());
            map.get(&key).cloned()
        };
        let slot = match slot {
            Some(s) => s,
            None => self
                .engines
                .write()
                .unwrap_or_else(|e| e.into_inner())
                .entry(key)
                .or_default()
                .clone(),
        };
        let mut engine = slot.lock().unwrap_or_else(|e| e.into_inner());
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
