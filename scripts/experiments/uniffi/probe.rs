use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

uniffi::setup_scaffolding!();

#[derive(Debug, thiserror::Error, uniffi::Error)]
pub enum CountError {
    #[error("{message}")]
    Failed { message: String },
}

impl From<lexcount::Error> for CountError {
    fn from(error: lexcount::Error) -> Self {
        Self::Failed {
            message: error.to_string(),
        }
    }
}

#[derive(uniffi::Record)]
pub struct Measurement {
    pub tokens: u64,
    pub method: String,
    pub quality: String,
    pub unit: String,
}

#[derive(uniffi::Object)]
pub struct Probe(lexcount::Counter);

// Count live objects outside timed calls to check release on errors.
static LIVE: AtomicU64 = AtomicU64::new(0);

impl Drop for Probe {
    fn drop(&mut self) {
        LIVE.fetch_sub(1, Ordering::SeqCst);
    }
}

#[uniffi::export]
pub fn live_probes() -> u64 {
    LIVE.load(Ordering::SeqCst)
}

#[uniffi::export]
impl Probe {
    #[uniffi::constructor]
    pub fn new(model: String) -> Result<Arc<Self>, CountError> {
        let counter = lexcount::Counter::new(
            &model,
            lexcount::Options {
                cache: None,
                exact_text: true,
            },
        )?;
        LIVE.fetch_add(1, Ordering::SeqCst);
        Ok(Arc::new(Self(counter)))
    }

    pub fn text_tokens(&self, text: String) -> Result<u64, CountError> {
        Ok(self.0.text_tokens(&text)?)
    }

    pub fn bytes_tokens(&self, data: &[u8]) -> Result<u64, CountError> {
        let text = simdutf8::compat::from_utf8(data).map_err(|error| CountError::Failed {
            message: error.to_string(),
        })?;
        Ok(self.0.text_tokens(text)?)
    }

    pub fn text(&self, text: String) -> Result<Measurement, CountError> {
        let c = self.0.text(&text)?;
        Ok(Measurement {
            tokens: c.tokens,
            quality: c.quality.to_string(),
            method: c.method,
            unit: c.unit.to_string(),
        })
    }

    pub fn text_batch(&self, texts: Vec<String>) -> Result<Vec<u64>, CountError> {
        Ok(self.0.text_batch(&texts)?)
    }
}
