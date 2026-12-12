//! Opt-in, application-owned pool of immutable, verified tokenizer engines.
use crate::{Artifact, Counter, Engine, Error, Options, load_tokenizer};
use std::{
    collections::HashMap,
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex, OnceLock, RwLock,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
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

#[derive(Default)]
struct Slot {
    loaded: AtomicBool,
    ready: OnceLock<Arc<Engine>>,
    loading: Mutex<()>,
}

#[derive(Default)]
struct Registry {
    slots: HashMap<Key, Arc<Slot>>,
    // Only used for eviction. Every open must still try the primary file first.
    fallbacks: HashMap<Key, Key>,
}

/// Reuses a verified in-memory snapshot for the lifetime of this pool.
/// Create a new pool (or call [`CounterPool::evict`] / [`CounterPool::clear`]) to pick up repairs
/// or changes in the cache directory. Missing files and failed loads are never cached.
pub struct CounterPool {
    directory: PathBuf,
    engines: RwLock<Registry>,
    loaded_count: AtomicUsize,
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
            loaded_count: AtomicUsize::new(0),
        }
    }

    /// Open a [`Counter`] for `id`, reusing any previously loaded verified engine in this pool.
    pub fn open(&self, id: &str, exact_text: bool) -> Result<Counter, Error> {
        let mut missed = None;
        Counter::prepare_with(
            id,
            Options {
                cache: Some(&self.directory),
                exact_text,
            },
            |repo, pin, _| {
                let Some(engine) = self.load(repo, pin)? else {
                    missed = Some(pin);
                    return Ok(None);
                };
                if let Some(primary) = missed {
                    self.record_fallback(primary, pin, &engine);
                }
                Ok(Some(engine))
            },
        )
    }

    // A secondary vocabulary (e.g. prior Gemini installations) may already be
    // warm. Never record an alias for a slot replaced during this open.
    fn record_fallback(
        &self,
        primary: &'static Artifact,
        fallback: &'static Artifact,
        engine: &Arc<Engine>,
    ) {
        let key = Key::from_pin(fallback);
        let mut map = self.engines.write().unwrap_or_else(|e| e.into_inner());
        if map
            .slots
            .get(&key)
            .and_then(|s| s.ready.get())
            .is_some_and(|current| Arc::ptr_eq(current, engine))
        {
            map.fallbacks.insert(Key::from_pin(primary), key);
        }
    }

    /// Number of verified tokenizer engines currently resident in this pool.
    #[must_use]
    pub fn len(&self) -> usize {
        self.loaded_count.load(Ordering::Acquire)
    }

    /// True when no tokenizer engines are currently cached in this pool.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Eagerly load and verify the tokenizers for `model_ids` into this pool.
    pub fn preload<S: AsRef<str>>(&self, model_ids: &[S], exact_text: bool) -> Result<(), Error> {
        // Validate all model IDs upfront before doing any disk I/O.
        for id in model_ids {
            let s = id.as_ref();
            let (model, snapshot_fallback) =
                crate::catalog::resolve_model(s).ok_or_else(|| Error::UnknownModel(s.into()))?;
            if exact_text
                && (snapshot_fallback
                    || !matches!(
                        model.backend,
                        crate::Backend::Cl100kBase
                            | crate::Backend::O200kBase
                            | crate::Backend::Artifact
                    ))
            {
                return Err(Error::ExactUnavailable(s.into()));
            }
        }
        #[cfg(feature = "parallel")]
        if model_ids.len() >= 2 {
            use rayon::prelude::*;
            let refs: Vec<&str> = model_ids.iter().map(AsRef::as_ref).collect();
            return refs
                .par_iter()
                .try_for_each(|&id| self.open(id, exact_text).map(|_| ()));
        }
        for id in model_ids {
            let _ = self.open(id.as_ref(), exact_text)?;
        }
        Ok(())
    }

    /// Evict the cached engine backing `model_id`, if present. Returns `true` if an entry was
    /// removed. If a prior vocabulary provided the model's fallback, its shared slot is
    /// eligible for eviction. Counters already opened retain their own `Arc`.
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
            let mut actual = key;
            if let Some(fallback) = map.fallbacks.remove(&key)
                && !map.slots.contains_key(&key)
            {
                actual = fallback;
            }
            map.fallbacks.retain(|_, target| *target != actual);
            map.slots.remove(&actual)
        };
        let mut evicted = false;
        if let Some(slot) = removed
            && slot.loaded.swap(false, Ordering::AcqRel)
        {
            self.loaded_count.fetch_sub(1, Ordering::AcqRel);
            evicted = true;
        }
        Ok(evicted)
    }

    /// Evict all cached tokenizer engines from this pool. Existing [`Counter`] instances remain
    /// valid until dropped.
    pub fn clear(&self) {
        let drained: Vec<Arc<Slot>> = {
            let mut map = self.engines.write().unwrap_or_else(|e| e.into_inner());
            map.fallbacks.clear();
            map.slots.drain().map(|(_, slot)| slot).collect()
        };
        let mut count = 0usize;
        for slot in drained {
            if slot.loaded.swap(false, Ordering::AcqRel) {
                count += 1;
            }
        }
        if count > 0 {
            self.loaded_count.fetch_sub(count, Ordering::AcqRel);
        }
    }

    fn open_many<S: AsRef<str> + Sync>(
        &self,
        model_ids: &[S],
        exact_text: bool,
    ) -> Result<Vec<Counter>, Error> {
        #[cfg(feature = "parallel")]
        if model_ids.len() >= 2 {
            use rayon::prelude::*;
            return model_ids
                .par_iter()
                .map(|id| self.open(id.as_ref(), exact_text))
                .collect();
        }
        model_ids
            .iter()
            .map(|id| self.open(id.as_ref(), exact_text))
            .collect()
    }

    /// Compare raw text across pooled candidate models for token count, context fit, and cost.
    pub fn compare_text<S: AsRef<str> + Sync>(
        &self,
        model_ids: &[S],
        text: &str,
        exact_text: bool,
        options: crate::CompareOptions<'_>,
    ) -> Result<Vec<crate::ModelComparison>, Error> {
        let counters = self.open_many(model_ids, exact_text)?;
        crate::compare_text(&counters, text, options)
    }

    /// Compare a structured [`crate::Request`] across pooled candidate models for offline cost routing.
    pub fn compare_request<S: AsRef<str> + Sync>(
        &self,
        model_ids: &[S],
        request: &crate::Request,
        exact_text: bool,
        options: crate::CompareOptions<'_>,
    ) -> Result<Vec<crate::ModelComparison>, Error> {
        let counters = self.open_many(model_ids, exact_text)?;
        crate::compare_request(&counters, request, options)
    }

    fn load(&self, repo: &str, pin: &'static Artifact) -> Result<Option<Arc<Engine>>, Error> {
        let key = Key::from_pin(pin);
        let slot = {
            let map = self.engines.read().unwrap_or_else(|e| e.into_inner());
            map.slots.get(&key).cloned()
        };
        let slot = match slot {
            Some(s) => s,
            None => {
                // Fast lock-free miss check: when the artifact file does not exist in cache
                // (normal in proxy mode or Gemini 4 fallback), avoid taking two exclusive
                // `engines.write()` locks and allocating a transient `Slot`.
                let artifact_path = self.directory.join(&pin.sha256);
                if matches!(
                    std::fs::symlink_metadata(&artifact_path),
                    Err(ref e) if e.kind() == std::io::ErrorKind::NotFound
                ) {
                    return Ok(None);
                }
                self.engines
                    .write()
                    .unwrap_or_else(|e| e.into_inner())
                    .slots
                    .entry(key)
                    .or_default()
                    .clone()
            }
        };
        // Lock-free warm-hit fast path: avoid taking the per-slot Mutex once initialized.
        if let Some(cached) = slot.ready.get() {
            return Ok(Some(Arc::clone(cached)));
        }
        let _loading = slot.loading.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(cached) = slot.ready.get() {
            return Ok(Some(Arc::clone(cached)));
        }
        let result = load_tokenizer(repo, pin, &self.directory).map(|v| v.map(Arc::new));
        if let Ok(Some(engine)) = &result {
            let _ = slot.ready.set(Arc::clone(engine));
            // Only count this slot as resident if it is still registered in `self.engines`
            // (guards against concurrent `evict()` / `clear()` while disk I/O was in flight).
            let map = self.engines.read().unwrap_or_else(|e| e.into_inner());
            if map
                .slots
                .get(&key)
                .is_some_and(|cur| Arc::ptr_eq(cur, &slot))
                && !slot.loaded.swap(true, Ordering::AcqRel)
            {
                self.loaded_count.fetch_add(1, Ordering::AcqRel);
            }
        } else {
            // A failed load and a cache miss can both be retried. Leave any
            // replacement slot installed by a concurrent caller untouched.
            let mut map = self.engines.write().unwrap_or_else(|e| e.into_inner());
            if map
                .slots
                .get(&key)
                .is_some_and(|cur| Arc::ptr_eq(cur, &slot))
            {
                map.slots.remove(&key);
            }
        }
        result
    }
}

const _: fn() = || {
    fn send_sync<T: Send + Sync>() {}
    send_sync::<CounterPool>();
    send_sync::<Counter>();
};
