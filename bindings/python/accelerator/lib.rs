//! CPython fast path for the ABI3 wheel. The extension and all C symbols live in one image.
//! Opening a custom, pooled or ordinary counter always uses the normal C ABI.
use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyByteArray, PyBytes, PyString};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::RwLock;
use tocolo::{Counter, Error};

#[pymodule]
fn _accelerated(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Text>()
}

#[pyclass(frozen, weakref, module = "tocolo._accelerated")]
struct Text(RwLock<Option<Counter>>);

impl Text {
    fn read<T: Send>(
        &self,
        py: Python<'_>,
        f: impl FnOnce(&Counter) -> Result<T, Error> + Send,
    ) -> PyResult<T> {
        // The guard must be gone before reattaching. A simultaneous close
        // waits for outstanding calls and never holds the GIL while waiting.
        py.detach(|| {
            let guard = self.0.read().unwrap_or_else(|e| e.into_inner());
            guard
                .as_ref()
                .map(|c| catch_unwind(AssertUnwindSafe(|| f(c))))
        })
        .ok_or_else(|| PyValueError::new_err("closed counter"))?
        .map_err(|_| PyValueError::new_err("invalid input: internal tokenizer failure"))?
        .map_err(|e| PyValueError::new_err(e.to_string()))
    }
}

#[pymethods]
impl Text {
    fn close(&self, py: Python<'_>) {
        py.detach(|| {
            self.0.write().unwrap_or_else(|e| e.into_inner()).take();
        });
    }

    fn count_json(&self, py: Python<'_>, request: &str) -> PyResult<String> {
        self.read(py, |c| c.ffi_count_json(request))
    }

    fn recount_json(&self, py: Python<'_>, text: &str) -> PyResult<String> {
        self.read(py, |c| c.ffi_recount_json(text))
    }

    fn text_tokens(&self, py: Python<'_>, text: &str) -> PyResult<u64> {
        self.read(py, |c| c.text_tokens(text))
    }

    fn fits(&self, py: Python<'_>, text: &str, budget: u64) -> PyResult<bool> {
        self.read(py, |c| c.fits(text, budget))
    }

    fn truncate<'a>(
        &self,
        py: Python<'_>,
        text: &'a str,
        budget: u64,
    ) -> PyResult<Option<&'a str>> {
        // Return the original Python string when it fits, including subclasses.
        let prefix = self.read(py, |c| c.truncate(text, budget))?;
        Ok((prefix.len() != text.len()).then_some(prefix))
    }

    fn text_batch(&self, py: Python<'_>, texts: &Bound<'_, PyAny>) -> PyResult<Vec<u64>> {
        if texts.is_instance_of::<PyString>()
            || texts.is_instance_of::<PyBytes>()
            || texts.is_instance_of::<PyByteArray>()
        {
            return Err(PyTypeError::new_err("expected an iterable of strings"));
        }
        // Iteration may reenter close(). Convert before locking and keep each
        // string alive even if a caller mutates the list while we are detached.
        let mut strings = Vec::new();
        for item in texts.try_iter()? {
            let s = item?
                .cast_into::<PyString>()
                .map_err(|_| PyTypeError::new_err("text must be str"))?;
            s.to_str()?;
            strings.push(s);
        }
        let rows = strings
            .iter()
            .map(|s| s.to_str())
            .collect::<PyResult<Vec<_>>>()?;
        self.read(py, |c| c.text_batch(&rows))
    }
}

/// Private bridge called once via ctypes.PyDLL. The result is a new Python
/// reference. Only the immutable engine is shared, never a borrowed pointer.
///
/// # Safety
/// The caller must hold the GIL and a live counter lease from this extension.
/// The pointer must have been returned by this exact image's v2 open functions.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tocolo_python_clone(counter: *const Counter) -> *mut pyo3::ffi::PyObject {
    Python::attach(|py| {
        let object = catch_unwind(AssertUnwindSafe(|| {
            // SAFETY: the caller holds a valid lease throughout this call.
            let c = unsafe { counter.as_ref() }
                .ok_or_else(|| PyValueError::new_err("closed counter"))?;
            Py::new(py, Text(RwLock::new(Some(c.clone()))))
        }))
        .unwrap_or_else(|_| Err(PyRuntimeError::new_err("could not clone counter")));
        match object {
            Ok(value) => value.into_ptr(),
            Err(e) => {
                e.restore(py);
                std::ptr::null_mut()
            }
        }
    })
}
