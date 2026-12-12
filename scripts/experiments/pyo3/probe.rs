#[pyo3::pymodule]
mod lexpyprobe {
    use lexcount::{Counter, Error, Options};
    use pyo3::exceptions::{PyTypeError, PyValueError};
    use pyo3::prelude::*;
    use pyo3::types::{PyByteArray, PyBytes, PyDict, PyString};
    use std::sync::{Arc, Mutex};

    fn err(e: Error) -> PyErr {
        PyValueError::new_err(e.to_string())
    }

    #[pyclass(frozen)]
    struct Probe(Mutex<Option<Arc<Counter>>>);

    impl Probe {
        fn active(&self) -> PyResult<Arc<Counter>> {
            self.0
                .lock()
                .unwrap()
                .clone()
                .ok_or_else(|| PyValueError::new_err("closed counter"))
        }
    }

    #[pymethods]
    impl Probe {
        #[new]
        fn new(py: Python<'_>, model: &str) -> PyResult<Self> {
            let counter = py
                .detach(|| {
                    Counter::new(
                        model,
                        Options {
                            cache: None,
                            exact_text: true,
                        },
                    )
                })
                .map_err(err)?;
            Ok(Self(Mutex::new(Some(Arc::new(counter)))))
        }

        fn close(&self) {
            self.0.lock().unwrap().take();
        }

        fn text_tokens(&self, py: Python<'_>, text: &str) -> PyResult<u64> {
            let counter = self.active()?;
            py.detach(|| counter.text_tokens(text)).map_err(err)
        }

        // Diagnostic only. Holding the GIL is undesirable for long documents.
        fn held(&self, text: &str) -> PyResult<u64> {
            self.active()?.text_tokens(text).map_err(err)
        }

        fn text<'py>(&self, py: Python<'py>, text: &str) -> PyResult<Bound<'py, PyDict>> {
            let counter = self.active()?;
            let c = py.detach(|| counter.text(text)).map_err(err)?;
            let d = PyDict::new(py);
            d.set_item("tokens", c.tokens)?;
            d.set_item("quality", c.quality.to_string())?;
            d.set_item("unit", c.unit.to_string())?;
            d.set_item("method", c.method)?;
            Ok(d)
        }

        fn text_batch(&self, py: Python<'_>, texts: &Bound<'_, PyAny>) -> PyResult<Vec<u64>> {
            if texts.is_instance_of::<PyString>()
                || texts.is_instance_of::<PyBytes>()
                || texts.is_instance_of::<PyByteArray>()
            {
                return Err(PyTypeError::new_err("expected an iterable of strings"));
            }
            // Keep immutable source strings alive independently of the original sequence.
            let strings = texts
                .try_iter()?
                .map(|v| Ok(v?.cast_into::<PyString>()?))
                .collect::<PyResult<Vec<_>>>()?;
            let rows = strings
                .iter()
                .map(|s| s.to_str())
                .collect::<PyResult<Vec<_>>>()?;
            let counter = self.active()?;
            py.detach(|| counter.text_batch(&rows)).map_err(err)
        }
    }
}
