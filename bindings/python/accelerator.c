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

static PyMethodDef methods[] = {
    // PyMethodDef stores every calling convention in its PyCFunction slot.
    {"count", (PyCFunction)(void (*)(void))count, METH_FASTCALL,
     "Estimate tokens (v1) from a Python str or UTF-8 bytes."},
    {"count_v3", (PyCFunction)(void (*)(void))count_v3, METH_FASTCALL,
     "Estimate tokens (unified all-26 v3) from a Python str or UTF-8 bytes."},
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
