// CPython 3.10+ limited API. The Rust ABI owns all estimation logic.
#define PY_SSIZE_T_CLEAN
#define Py_LIMITED_API 0x030A0000
#include <Python.h>
#include "tocolo_light.h"

typedef int32_t (*estimate_fn)(int32_t, int32_t, const uint8_t *, size_t, tocolo_light_result *);

static PyObject *run_count(PyObject *const *args, Py_ssize_t nargs, long max_mode,
                           estimate_fn checked, estimate_fn unchecked) {
    if (nargs != 4) return PyErr_Format(PyExc_TypeError, "Expected four arguments");
    long family = PyLong_AsLong(args[0]);
    if (family == -1 && PyErr_Occurred()) return NULL;
    long mode = PyLong_AsLong(args[1]);
    if (mode == -1 && PyErr_Occurred()) return NULL;
    if (family < 0 || family > UINT8_MAX || mode < 0 || mode > max_mode)
        return PyErr_Format(PyExc_ValueError, "Invalid profile or mode");
    PyObject *value = args[2];
    if (args[3] != Py_True && args[3] != Py_False)
        return PyErr_Format(PyExc_TypeError, "Expected boolean details flag");
    int details = args[3] == Py_True;

    Py_ssize_t size;
    const char *data;
    int trusted = PyUnicode_Check(value);
    if (trusted) {
        data = PyUnicode_AsUTF8AndSize(value, &size);
        if (data == NULL) return NULL;
    } else if (PyBytes_Check(value)) {
        char *buffer;
        if (PyBytes_AsStringAndSize(value, &buffer, &size) < 0) return NULL;
        data = buffer;
    } else {
        return PyErr_Format(PyExc_TypeError, "expected str or UTF-8 bytes");
    }

    // The caller pins the immutable object for the call. Only the
    // Unicode view has a UTF-8 guarantee. Check arbitrary bytes in full.
    tocolo_light_result output;
    int status;
    estimate_fn estimate = trusted ? unchecked : checked;
    if (size > 16384 && (!trusted || mode == TOCOLO_LIGHT_FULL)) {
        Py_BEGIN_ALLOW_THREADS
        status = estimate(family, mode, (const uint8_t *)data, (size_t)size, &output);
        Py_END_ALLOW_THREADS
    } else {
        status = estimate(family, mode, (const uint8_t *)data, (size_t)size, &output);
    }
    if (status == TOCOLO_LIGHT_INVALID_UTF8)
        return PyErr_Format(PyExc_ValueError, "Expected valid UTF-8 bytes");
    if (status != TOCOLO_LIGHT_OK)
        return PyErr_Format(PyExc_ValueError, "Invalid Tocolo Light arguments (%d)", status);
    if (!details) return PyLong_FromUnsignedLongLong(output.tokens);
    return Py_BuildValue("(KKn)", (unsigned long long)output.tokens,
                         (unsigned long long)output.sampled_bytes, size);
}

static PyObject *count(PyObject *module, PyObject *const *args, Py_ssize_t nargs) {
    (void)module;
    return run_count(args, nargs, TOCOLO_LIGHT_TINY, tocolo_light_v1_estimate,
                     tocolo_light_v1_estimate_valid_utf8);
}

static PyObject *count_v3(PyObject *module, PyObject *const *args, Py_ssize_t nargs) {
    (void)module;
    return run_count(args, nargs, TOCOLO_LIGHT_SELECTIVE, tocolo_light_v3_estimate,
                     tocolo_light_v3_estimate_valid_utf8);
}

static PyObject *count_v3_batch(PyObject *module, PyObject *const *args, Py_ssize_t nargs) {
    (void)module;
    if (nargs != 3) return PyErr_Format(PyExc_TypeError, "Expected three arguments");
    long family = PyLong_AsLong(args[0]);
    if (family == -1 && PyErr_Occurred()) return NULL;
    long mode = PyLong_AsLong(args[1]);
    if (mode == -1 && PyErr_Occurred()) return NULL;
    if (family < 0 || family > UINT8_MAX || mode < 0 || mode > TOCOLO_LIGHT_SELECTIVE)
        return PyErr_Format(PyExc_ValueError, "Invalid profile or mode");
    PyObject *iter = PyObject_GetIter(args[2]);
    if (iter == NULL) return NULL;
    PyObject *out = PyList_New(0);
    if (out == NULL) {
        Py_DECREF(iter);
        return NULL;
    }
    PyObject *item;
    while ((item = PyIter_Next(iter)) != NULL) {
        Py_ssize_t size;
        const char *data;
        int trusted = PyUnicode_Check(item);
        if (trusted) {
            data = PyUnicode_AsUTF8AndSize(item, &size);
            if (data == NULL) {
                Py_DECREF(item);
                Py_DECREF(out);
                Py_DECREF(iter);
                return NULL;
            }
        } else if (PyBytes_Check(item)) {
            char *buffer;
            if (PyBytes_AsStringAndSize(item, &buffer, &size) < 0) {
                Py_DECREF(item);
                Py_DECREF(out);
                Py_DECREF(iter);
                return NULL;
            }
            data = buffer;
        } else {
            Py_DECREF(item);
            Py_DECREF(out);
            Py_DECREF(iter);
            return PyErr_Format(PyExc_TypeError, "expected str or UTF-8 bytes");
        }
        tocolo_light_result res;
        estimate_fn fn = trusted ? tocolo_light_v3_estimate_valid_utf8 : tocolo_light_v3_estimate;
        int status;
        if (size > 16384 && (!trusted || mode == TOCOLO_LIGHT_FULL)) {
            Py_BEGIN_ALLOW_THREADS
            status = fn((int32_t)family, (int32_t)mode, (const uint8_t *)data, (size_t)size, &res);
            Py_END_ALLOW_THREADS
        } else {
            status = fn((int32_t)family, (int32_t)mode, (const uint8_t *)data, (size_t)size, &res);
        }
        Py_DECREF(item);
        if (status == TOCOLO_LIGHT_INVALID_UTF8) {
            Py_DECREF(out);
            Py_DECREF(iter);
            return PyErr_Format(PyExc_ValueError, "Expected valid UTF-8 bytes");
        }
        if (status != TOCOLO_LIGHT_OK) {
            Py_DECREF(out);
            Py_DECREF(iter);
            return PyErr_Format(PyExc_ValueError, "Invalid Tocolo Light arguments (%d)", status);
        }
        PyObject *val = PyLong_FromUnsignedLongLong(res.tokens);
        if (val == NULL || PyList_Append(out, val) < 0) {
            Py_XDECREF(val);
            Py_DECREF(out);
            Py_DECREF(iter);
            return NULL;
        }
        Py_DECREF(val);
    }
    Py_DECREF(iter);
    if (PyErr_Occurred()) {
        Py_DECREF(out);
        return NULL;
    }
    return out;
}

static PyObject *prefix_v3(PyObject *module, PyObject *const *args, Py_ssize_t nargs) {
    (void)module;
    if (nargs != 3) return PyErr_Format(PyExc_TypeError, "Expected three arguments");
    long family = PyLong_AsLong(args[0]);
    if (family == -1 && PyErr_Occurred()) return NULL;
    if (family < 0 || family > UINT8_MAX)
        return PyErr_Format(PyExc_ValueError, "Invalid profile");
    PyObject *value = args[1];
    unsigned long long max_tokens = PyLong_AsUnsignedLongLong(args[2]);
    if (max_tokens == (unsigned long long)-1 && PyErr_Occurred()) return NULL;

    Py_ssize_t size;
    const char *data;
    int trusted = PyUnicode_Check(value);
    if (trusted) {
        data = PyUnicode_AsUTF8AndSize(value, &size);
        if (data == NULL) return NULL;
    } else if (PyBytes_Check(value)) {
        char *buffer;
        if (PyBytes_AsStringAndSize(value, &buffer, &size) < 0) return NULL;
        data = buffer;
    } else {
        return PyErr_Format(PyExc_TypeError, "expected str or UTF-8 bytes");
    }

    uint64_t cut = 0;
    int status;
    if (trusted) {
        if (size > 16384 && max_tokens > 4096) {
            Py_BEGIN_ALLOW_THREADS
            status = tocolo_light_v3_prefix_within_tokens_valid_utf8(
                (int32_t)family, (const uint8_t *)data, (size_t)size, (uint64_t)max_tokens, &cut);
            Py_END_ALLOW_THREADS
        } else {
            status = tocolo_light_v3_prefix_within_tokens_valid_utf8(
                (int32_t)family, (const uint8_t *)data, (size_t)size, (uint64_t)max_tokens, &cut);
        }
    } else {
        if (size > 16384) {
            Py_BEGIN_ALLOW_THREADS
            status = tocolo_light_v3_prefix_within_tokens(
                (int32_t)family, (const uint8_t *)data, (size_t)size, (uint64_t)max_tokens, &cut);
            Py_END_ALLOW_THREADS
        } else {
            status = tocolo_light_v3_prefix_within_tokens(
                (int32_t)family, (const uint8_t *)data, (size_t)size, (uint64_t)max_tokens, &cut);
        }
    }
    if (status == TOCOLO_LIGHT_INVALID_UTF8)
        return PyErr_Format(PyExc_ValueError, "Expected valid UTF-8 bytes");
    if (status != TOCOLO_LIGHT_OK)
        return PyErr_Format(PyExc_ValueError, "Invalid Tocolo Light arguments (%d)", status);
    return PyLong_FromUnsignedLongLong(cut);
}

static PyMethodDef methods[] = {
    // PyMethodDef stores every calling convention in its PyCFunction slot.
    {"count", (PyCFunction)(void (*)(void))count, METH_FASTCALL,
     "Estimate tokens (v1) from a Python str or UTF-8 bytes."},
    {"count_v3", (PyCFunction)(void (*)(void))count_v3, METH_FASTCALL,
     "Estimate tokens (unified all-26 v3) from a Python str or UTF-8 bytes."},
    {"count_v3_batch", (PyCFunction)(void (*)(void))count_v3_batch, METH_FASTCALL,
     "Estimate tokens (v3) across an iterable of str or UTF-8 bytes."},
    {"prefix_v3", (PyCFunction)(void (*)(void))prefix_v3, METH_FASTCALL,
     "Find the UTF-8 byte length of the longest v3 prefix within max_tokens."},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef definition = {
    PyModuleDef_HEAD_INIT, "_accelerator", NULL, 0, methods, NULL, NULL, NULL, NULL
};

PyMODINIT_FUNC PyInit__accelerator(void) {
    if (tocolo_light_v1_abi_version() != 1)
        return PyErr_Format(PyExc_ImportError, "Incompatible Tocolo Light ABI");
    return PyModule_Create(&definition);
}
