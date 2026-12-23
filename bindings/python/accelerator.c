// CPython 3.10+ limited API. The Rust ABI owns all estimation logic.
#define PY_SSIZE_T_CLEAN
#define Py_LIMITED_API 0x030A0000
#include <Python.h>
#include "tocolo_light.h"

typedef int32_t (*estimate_fn)(int32_t, int32_t, const uint8_t *, size_t, tocolo_light_result *);

static int extract_utf8(PyObject *value, const char **data, Py_ssize_t *size, int *trusted) {
    if (PyUnicode_Check(value)) {
        *data = PyUnicode_AsUTF8AndSize(value, size);
        if (*data == NULL) return -1;
        *trusted = 1;
        return 0;
    }
    if (PyBytes_Check(value)) {
        char *buffer;
        if (PyBytes_AsStringAndSize(value, &buffer, size) < 0) return -1;
        *data = buffer;
        *trusted = 0;
        return 0;
    }
    PyErr_Format(PyExc_TypeError, "expected str or UTF-8 bytes");
    return -1;
}

static PyObject *run_count(PyObject *const *args, Py_ssize_t nargs, long max_mode,
                           estimate_fn checked, estimate_fn unchecked) {
    if (nargs != 4) return PyErr_Format(PyExc_TypeError, "Expected four arguments");
    long family = PyLong_AsLong(args[0]);
    if (family == -1 && PyErr_Occurred()) return NULL;
    long mode = PyLong_AsLong(args[1]);
    if (mode == -1 && PyErr_Occurred()) return NULL;
    if (family < 0 || family > UINT8_MAX || mode < 0 || mode > max_mode)
        return PyErr_Format(PyExc_ValueError, "Invalid profile or mode");
    if (args[3] != Py_True && args[3] != Py_False)
        return PyErr_Format(PyExc_TypeError, "Expected boolean details flag");
    int details = args[3] == Py_True;

    Py_ssize_t size;
    const char *data;
    int trusted;
    if (extract_utf8(args[2], &data, &size, &trusted) < 0) return NULL;

    // The caller pins the immutable object for the call. Only the
    // Unicode view has a UTF-8 guarantee. Check arbitrary bytes in full.
    tocolo_light_result output;
    int status;
    estimate_fn estimate = trusted ? unchecked : checked;
    if (size > 16384 && (!trusted || mode == TOCOLO_LIGHT_FULL)) {
        Py_BEGIN_ALLOW_THREADS
        status = estimate((int32_t)family, (int32_t)mode, (const uint8_t *)data, (size_t)size, &output);
        Py_END_ALLOW_THREADS
    } else {
        status = estimate((int32_t)family, (int32_t)mode, (const uint8_t *)data, (size_t)size, &output);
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

#define BATCH_TILE 256
// Release references to large generator items before requesting more.
// An individual document may be larger than this threshold.
#define BATCH_BYTES (1U << 20)

static int flush_str_tile(long family, long mode, PyObject **refs,
                          const uint8_t **ptrs, size_t *lens, size_t count,
                          size_t total_bytes, PyObject *out) {
    if (count == 0) return 0;
    uint64_t counts[BATCH_TILE];
    int status;
    if (total_bytes > 16384 && (mode == TOCOLO_LIGHT_FULL || count >= 32)) {
        Py_BEGIN_ALLOW_THREADS
        status = tocolo_light_v3_tokens_batch_valid_utf8(
            (int32_t)family, (int32_t)mode, ptrs, lens, count, counts);
        Py_END_ALLOW_THREADS
    } else {
        status = tocolo_light_v3_tokens_batch_valid_utf8(
            (int32_t)family, (int32_t)mode, ptrs, lens, count, counts);
    }
    for (size_t i = 0; i < count; i++) Py_DECREF(refs[i]);
    if (status != TOCOLO_LIGHT_OK) {
        PyErr_Format(PyExc_ValueError, "Invalid Tocolo Light arguments (%d)", status);
        return -1;
    }
    for (size_t i = 0; i < count; i++) {
        PyObject *val = PyLong_FromUnsignedLongLong(counts[i]);
        if (val == NULL || PyList_Append(out, val) < 0) {
            Py_XDECREF(val);
            return -1;
        }
        Py_DECREF(val);
    }
    return 0;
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
    PyObject *refs[BATCH_TILE];
    const uint8_t *ptrs[BATCH_TILE];
    size_t lens[BATCH_TILE];
    size_t tile_n = 0;
    size_t tile_bytes = 0;
    PyObject *item;
    while ((item = PyIter_Next(iter)) != NULL) {
        Py_ssize_t size;
        const char *data;
        int trusted;
        if (extract_utf8(item, &data, &size, &trusted) < 0) {
            for (size_t i = 0; i < tile_n; i++) Py_DECREF(refs[i]);
            Py_DECREF(item);
            Py_DECREF(out);
            Py_DECREF(iter);
            return NULL;
        }
        if (trusted) {
            refs[tile_n] = item;
            ptrs[tile_n] = (const uint8_t *)data;
            lens[tile_n] = (size_t)size;
            tile_bytes += (size_t)size;
            tile_n++;
            if (tile_n == BATCH_TILE || tile_bytes >= BATCH_BYTES) {
                if (flush_str_tile(family, mode, refs, ptrs, lens, tile_n, tile_bytes, out) < 0) {
                    Py_DECREF(out);
                    Py_DECREF(iter);
                    return NULL;
                }
                tile_n = 0;
                tile_bytes = 0;
            }
            continue;
        }
        if (tile_n > 0) {
            if (flush_str_tile(family, mode, refs, ptrs, lens, tile_n, tile_bytes, out) < 0) {
                Py_DECREF(item);
                Py_DECREF(out);
                Py_DECREF(iter);
                return NULL;
            }
            tile_n = 0;
            tile_bytes = 0;
        }
        tocolo_light_result res;
        int status;
        if (size > 16384) {
            Py_BEGIN_ALLOW_THREADS
            status = tocolo_light_v3_estimate(
                (int32_t)family, (int32_t)mode, (const uint8_t *)data, (size_t)size, &res);
            Py_END_ALLOW_THREADS
        } else {
            status = tocolo_light_v3_estimate(
                (int32_t)family, (int32_t)mode, (const uint8_t *)data, (size_t)size, &res);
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
    if (PyErr_Occurred()) {
        for (size_t i = 0; i < tile_n; i++) Py_DECREF(refs[i]);
        Py_DECREF(out);
        Py_DECREF(iter);
        return NULL;
    }
    if (flush_str_tile(family, mode, refs, ptrs, lens, tile_n, tile_bytes, out) < 0) {
        Py_DECREF(out);
        Py_DECREF(iter);
        return NULL;
    }
    Py_DECREF(iter);
    return out;
}

static PyObject *prefix_v3(PyObject *module, PyObject *const *args, Py_ssize_t nargs) {
    (void)module;
    if (nargs < 3 || nargs > 5)
        return PyErr_Format(PyExc_TypeError, "Expected three to five arguments");
    long family = PyLong_AsLong(args[0]);
    if (family == -1 && PyErr_Occurred()) return NULL;
    if (family < 0 || family > UINT8_MAX)
        return PyErr_Format(PyExc_ValueError, "Invalid profile");
    if (PyBool_Check(args[2]))
        return PyErr_Format(PyExc_ValueError, "max_tokens must be a non-negative integer");
    unsigned long long max_tokens = PyLong_AsUnsignedLongLong(args[2]);
    if (max_tokens == (unsigned long long)-1 && PyErr_Occurred()) {
        if (!PyErr_ExceptionMatches(PyExc_OverflowError)) return NULL;
        // Negative integers also raise OverflowError in PyLong_AsUnsignedLongLong;
        // distinguish > UINT64_MAX (unlimited budget -> clamp) from < 0 (reject).
        PyErr_Clear();
        PyObject *zero = PyLong_FromLong(0);
        if (zero == NULL) return NULL;
        int is_neg = PyObject_RichCompareBool(args[2], zero, Py_LT);
        Py_DECREF(zero);
        if (is_neg < 0) return NULL;
        if (is_neg) return PyErr_Format(PyExc_ValueError, "max_tokens must be a non-negative integer");
        max_tokens = ULLONG_MAX;
    }
    long boundary = 0;
    if (nargs >= 4) {
        boundary = PyLong_AsLong(args[3]);
        if (boundary == -1 && PyErr_Occurred()) return NULL;
        if (boundary < 0 || boundary > TOCOLO_LIGHT_SPLIT_PARAGRAPH)
            return PyErr_Format(PyExc_ValueError, "Invalid split boundary");
    }

    Py_ssize_t size;
    const char *data;
    int trusted;
    if (extract_utf8(args[1], &data, &size, &trusted) < 0) return NULL;

    Py_ssize_t start = 0;
    if (nargs == 5) {
        start = PyLong_AsSsize_t(args[4]);
        if (start == -1 && PyErr_Occurred()) return NULL;
        if (start < 0 || start > size)
            return PyErr_Format(PyExc_ValueError, "Start offset out of range");
        if (trusted && start > 0 && start < size && (((unsigned char)data[start] & 0xc0) == 0x80))
            return PyErr_Format(PyExc_ValueError, "Start offset is not a UTF-8 boundary");
    }
    const uint8_t *ptr = (const uint8_t *)(data + start);
    size_t rem = (size_t)(size - start);

    uint64_t cut = 0;
    int status;
    if (trusted) {
        if (rem > 16384 && max_tokens > 4096) {
            Py_BEGIN_ALLOW_THREADS
            status = tocolo_light_v3_prefix_within_tokens_at_valid_utf8(
                (int32_t)family, ptr, rem,
                (uint64_t)max_tokens, (int32_t)boundary, &cut);
            Py_END_ALLOW_THREADS
        } else {
            status = tocolo_light_v3_prefix_within_tokens_at_valid_utf8(
                (int32_t)family, ptr, rem,
                (uint64_t)max_tokens, (int32_t)boundary, &cut);
        }
    } else {
        if (rem > 16384) {
            Py_BEGIN_ALLOW_THREADS
            status = tocolo_light_v3_prefix_within_tokens_at(
                (int32_t)family, ptr, rem,
                (uint64_t)max_tokens, (int32_t)boundary, &cut);
            Py_END_ALLOW_THREADS
        } else {
            status = tocolo_light_v3_prefix_within_tokens_at(
                (int32_t)family, ptr, rem,
                (uint64_t)max_tokens, (int32_t)boundary, &cut);
        }
    }
    if (status == TOCOLO_LIGHT_INVALID_UTF8)
        return PyErr_Format(PyExc_ValueError, "Expected valid UTF-8 bytes");
    if (status != TOCOLO_LIGHT_OK)
        return PyErr_Format(PyExc_ValueError, "Invalid Tocolo Light arguments (%d)", status);
    return PyLong_FromUnsignedLongLong(cut);
}

// Compute chunk advance byte offset in [min_step, cut] for overlap_tokens > 0 directly
// on the borrowed UTF-8 buffer of a Python str via Rust's single-pass reverse scan.
static PyObject *overlap_v3(PyObject *module, PyObject *const *args, Py_ssize_t nargs) {
    (void)module;
    if (nargs != 6) return PyErr_Format(PyExc_TypeError, "Expected six arguments");
    long family = PyLong_AsLong(args[0]);
    if (family == -1 && PyErr_Occurred()) return NULL;
    if (family < 0 || family > UINT8_MAX)
        return PyErr_Format(PyExc_ValueError, "Invalid profile");
    Py_ssize_t size;
    const char *data;
    int trusted;
    if (extract_utf8(args[1], &data, &size, &trusted) < 0) return NULL;
    if (!trusted) return PyErr_Format(PyExc_TypeError, "overlap_v3 expects a str");
    Py_ssize_t start = PyLong_AsSsize_t(args[2]);
    if (start == -1 && PyErr_Occurred()) return NULL;
    Py_ssize_t cut_s = PyLong_AsSsize_t(args[3]);
    if (cut_s == -1 && PyErr_Occurred()) return NULL;
    if (PyBool_Check(args[4]))
        return PyErr_Format(PyExc_ValueError, "overlap_tokens must be a non-negative integer");
    unsigned long long eff_overlap = PyLong_AsUnsignedLongLong(args[4]);
    if (eff_overlap == (unsigned long long)-1 && PyErr_Occurred()) {
        if (!PyErr_ExceptionMatches(PyExc_OverflowError)) return NULL;
        PyErr_Clear();
        PyObject *zero = PyLong_FromLong(0);
        if (zero == NULL) return NULL;
        int is_neg = PyObject_RichCompareBool(args[4], zero, Py_LT);
        Py_DECREF(zero);
        if (is_neg < 0) return NULL;
        if (is_neg) return PyErr_Format(PyExc_ValueError, "overlap_tokens must be a non-negative integer");
        eff_overlap = ULLONG_MAX;
    }
    long boundary = PyLong_AsLong(args[5]);
    if (boundary == -1 && PyErr_Occurred()) return NULL;
    if (boundary < 0 || boundary > TOCOLO_LIGHT_SPLIT_PARAGRAPH)
        return PyErr_Format(PyExc_ValueError, "Invalid split boundary");
    if (start < 0 || cut_s <= 0 || start > size - cut_s)
        return PyErr_Format(PyExc_ValueError, "Chunk slice out of range");
    const uint8_t *buf = (const uint8_t *)(data + start);
    size_t cut = (size_t)cut_s;
    if ((start > 0 && (buf[0] & 0xc0) == 0x80) ||
        (start + cut_s < size && (buf[cut] & 0xc0) == 0x80))
        return PyErr_Format(PyExc_ValueError, "Chunk slice is not on UTF-8 boundaries");

    uint64_t adv = 0;
    int status = tocolo_light_v3_overlap_start_valid_utf8(
        (int32_t)family, buf, cut, (uint64_t)eff_overlap, (int32_t)boundary, &adv);
    if (status != TOCOLO_LIGHT_OK)
        return PyErr_Format(PyExc_ValueError, "Invalid Tocolo Light arguments (%d)", status);
    return PyLong_FromUnsignedLongLong(adv);
}

static PyObject *stream_init(PyObject *module, PyObject *const *args, Py_ssize_t nargs) {
    (void)module;
    if (nargs != 1) return PyErr_Format(PyExc_TypeError, "Expected one argument");
    long family = PyLong_AsLong(args[0]);
    if (family == -1 && PyErr_Occurred()) return NULL;
    if (family < 0 || family > UINT8_MAX)
        return PyErr_Format(PyExc_ValueError, "Invalid profile");
    tocolo_light_v3_stream raw;
    if (tocolo_light_v3_stream_init((int32_t)family, &raw) != TOCOLO_LIGHT_OK)
        return PyErr_Format(PyExc_ValueError, "Invalid profile");
    return PyByteArray_FromStringAndSize((const char *)raw.bytes, sizeof(raw.bytes));
}

static PyObject *stream_resume(PyObject *module, PyObject *const *args, Py_ssize_t nargs) {
    (void)module;
    if (nargs != 3) return PyErr_Format(PyExc_TypeError, "Expected three arguments");
    long family = PyLong_AsLong(args[0]);
    if (family == -1 && PyErr_Occurred()) return NULL;
    if (family < 0 || family > UINT8_MAX)
        return PyErr_Format(PyExc_ValueError, "Invalid profile");
    if (PyBool_Check(args[2]))
        return PyErr_Format(PyExc_ValueError, "known_tokens must be a non-negative integer");
    unsigned long long known = PyLong_AsUnsignedLongLong(args[2]);
    if (known == (unsigned long long)-1 && PyErr_Occurred()) {
        if (!PyErr_ExceptionMatches(PyExc_OverflowError)) return NULL;
        PyErr_Clear();
        PyObject *zero = PyLong_FromLong(0);
        if (zero == NULL) return NULL;
        int is_neg = PyObject_RichCompareBool(args[2], zero, Py_LT);
        Py_DECREF(zero);
        if (is_neg < 0) return NULL;
        if (is_neg)
            return PyErr_Format(PyExc_ValueError, "known_tokens must be a non-negative integer");
        return PyErr_Format(PyExc_ValueError, "Invalid prefix token count");
    }

    Py_ssize_t size;
    const char *data;
    int trusted;
    if (extract_utf8(args[1], &data, &size, &trusted) < 0) return NULL;

    tocolo_light_v3_stream raw;
    int status = trusted
        ? tocolo_light_v3_stream_resume_valid_utf8(
              (int32_t)family, (const uint8_t *)data, (size_t)size, (uint64_t)known, &raw)
        : tocolo_light_v3_stream_resume(
              (int32_t)family, (const uint8_t *)data, (size_t)size, (uint64_t)known, &raw);
    if (status == TOCOLO_LIGHT_INVALID_UTF8)
        return PyErr_Format(PyExc_ValueError, "Expected valid UTF-8 bytes");
    if (status != TOCOLO_LIGHT_OK)
        return PyErr_Format(PyExc_ValueError, "Invalid prefix token count");
    return PyByteArray_FromStringAndSize((const char *)raw.bytes, sizeof(raw.bytes));
}

static PyObject *stream_push(PyObject *module, PyObject *const *args, Py_ssize_t nargs) {
    (void)module;
    if (nargs != 2) return PyErr_Format(PyExc_TypeError, "Expected two arguments");
    if (!PyByteArray_Check(args[0]) || PyByteArray_Size(args[0]) != (Py_ssize_t)sizeof(tocolo_light_v3_stream))
        return PyErr_Format(PyExc_TypeError, "Expected 40-byte stream state");
    Py_ssize_t size;
    const char *data;
    int trusted;
    if (extract_utf8(args[1], &data, &size, &trusted) < 0) return NULL;

    tocolo_light_v3_stream raw;
    char *state_buf = PyByteArray_AsString(args[0]);
    memcpy(raw.bytes, state_buf, sizeof(raw.bytes));

    uint64_t tokens = 0;
    int status;
    if (size > 16384) {
        Py_BEGIN_ALLOW_THREADS
        status = trusted
            ? tocolo_light_v3_stream_push_valid_utf8(&raw, (const uint8_t *)data, (size_t)size, &tokens)
            : tocolo_light_v3_stream_push(&raw, (const uint8_t *)data, (size_t)size, &tokens);
        Py_END_ALLOW_THREADS
    } else {
        status = trusted
            ? tocolo_light_v3_stream_push_valid_utf8(&raw, (const uint8_t *)data, (size_t)size, &tokens)
            : tocolo_light_v3_stream_push(&raw, (const uint8_t *)data, (size_t)size, &tokens);
    }
    if (status == TOCOLO_LIGHT_INVALID_UTF8)
        return PyErr_Format(PyExc_ValueError, "Expected valid UTF-8 bytes");
    if (status != TOCOLO_LIGHT_OK)
        return PyErr_Format(PyExc_ValueError, "Stream overflow or corrupt state");
    if (PyByteArray_Size(args[0]) != (Py_ssize_t)sizeof(tocolo_light_v3_stream))
        return PyErr_Format(PyExc_RuntimeError, "Stream state buffer was resized concurrently");
    memcpy(PyByteArray_AsString(args[0]), raw.bytes, sizeof(raw.bytes));
    return PyLong_FromUnsignedLongLong(tokens);
}

static PyObject *stream_tokens(PyObject *module, PyObject *const *args, Py_ssize_t nargs) {
    (void)module;
    if (nargs != 1) return PyErr_Format(PyExc_TypeError, "Expected one argument");
    if (!PyByteArray_Check(args[0]) || PyByteArray_Size(args[0]) != (Py_ssize_t)sizeof(tocolo_light_v3_stream))
        return PyErr_Format(PyExc_TypeError, "Expected 40-byte stream state");
    tocolo_light_v3_stream raw;
    memcpy(raw.bytes, PyByteArray_AsString(args[0]), sizeof(raw.bytes));
    uint64_t tokens = 0;
    if (tocolo_light_v3_stream_tokens(&raw, &tokens) != TOCOLO_LIGHT_OK)
        return PyErr_Format(PyExc_RuntimeError, "Corrupt stream state");
    return PyLong_FromUnsignedLongLong(tokens);
}

static PyObject *fragment_prepare(PyObject *module, PyObject *const *args, Py_ssize_t nargs) {
    (void)module;
    if (nargs != 2) return PyErr_Format(PyExc_TypeError, "Expected two arguments");
    long family = PyLong_AsLong(args[0]);
    if (family == -1 && PyErr_Occurred()) return NULL;
    if (family < 0 || family > UINT8_MAX)
        return PyErr_Format(PyExc_ValueError, "Invalid profile");
    Py_ssize_t size;
    const char *data;
    int trusted;
    if (extract_utf8(args[1], &data, &size, &trusted) < 0) return NULL;

    tocolo_light_v3_fragment raw;
    int status;
    if (size > 16384) {
        Py_BEGIN_ALLOW_THREADS
        status = trusted
            ? tocolo_light_v3_fragment_prepare_valid_utf8((int32_t)family, (const uint8_t *)data, (size_t)size, &raw)
            : tocolo_light_v3_fragment_prepare((int32_t)family, (const uint8_t *)data, (size_t)size, &raw);
        Py_END_ALLOW_THREADS
    } else {
        status = trusted
            ? tocolo_light_v3_fragment_prepare_valid_utf8((int32_t)family, (const uint8_t *)data, (size_t)size, &raw)
            : tocolo_light_v3_fragment_prepare((int32_t)family, (const uint8_t *)data, (size_t)size, &raw);
    }
    if (status == TOCOLO_LIGHT_INVALID_UTF8)
        return PyErr_Format(PyExc_ValueError, "Expected valid UTF-8 bytes");
    if (status != TOCOLO_LIGHT_OK)
        return PyErr_Format(PyExc_ValueError, "Failed to prepare fragment");
    return PyBytes_FromStringAndSize((const char *)raw.bytes, sizeof(raw.bytes));
}

static PyObject *fragment_join(PyObject *module, PyObject *const *args, Py_ssize_t nargs) {
    (void)module;
    if (nargs != 2) return PyErr_Format(PyExc_TypeError, "Expected two arguments");
    char *lbuf, *rbuf;
    Py_ssize_t lsize, rsize;
    if (!PyBytes_Check(args[0]) || !PyBytes_Check(args[1]))
        return PyErr_Format(PyExc_TypeError, "Expected 64-byte fragment state");
    if (PyBytes_AsStringAndSize(args[0], &lbuf, &lsize) < 0 ||
        PyBytes_AsStringAndSize(args[1], &rbuf, &rsize) < 0)
        return NULL;
    if (lsize != (Py_ssize_t)sizeof(tocolo_light_v3_fragment) ||
        rsize != (Py_ssize_t)sizeof(tocolo_light_v3_fragment))
        return PyErr_Format(PyExc_ValueError, "Invalid fragment state size");
    tocolo_light_v3_fragment left, right, out;
    memcpy(left.bytes, lbuf, sizeof(left.bytes));
    memcpy(right.bytes, rbuf, sizeof(right.bytes));
    int status = tocolo_light_v3_fragment_join(&left, &right, &out);
    if (status == TOCOLO_LIGHT_UNKNOWN_FAMILY)
        return PyErr_Format(PyExc_ValueError, "cannot join Fragments from different families");
    if (status != TOCOLO_LIGHT_OK)
        return PyErr_Format(PyExc_ValueError, "Fragment length overflow or corrupt state");
    return PyBytes_FromStringAndSize((const char *)out.bytes, sizeof(out.bytes));
}

static PyObject *fragment_count(PyObject *const *args, Py_ssize_t nargs, int averaged) {
    if (nargs != 1) return PyErr_Format(PyExc_TypeError, "Expected one argument");
    char *buf;
    Py_ssize_t size;
    if (!PyBytes_Check(args[0]))
        return PyErr_Format(PyExc_TypeError, "Expected 64-byte fragment state");
    if (PyBytes_AsStringAndSize(args[0], &buf, &size) < 0) return NULL;
    if (size != (Py_ssize_t)sizeof(tocolo_light_v3_fragment))
        return PyErr_Format(PyExc_ValueError, "Invalid fragment state size");
    tocolo_light_v3_fragment raw;
    memcpy(raw.bytes, buf, sizeof(raw.bytes));
    uint64_t tokens = 0;
    int status = averaged
        ? tocolo_light_v3_fragment_averaged_tokens(&raw, &tokens)
        : tocolo_light_v3_fragment_tokens(&raw, &tokens);
    if (status != TOCOLO_LIGHT_OK)
        return PyErr_Format(PyExc_RuntimeError, "Corrupt fragment state");
    return PyLong_FromUnsignedLongLong(tokens);
}

static PyObject *fragment_tokens(PyObject *module, PyObject *const *args, Py_ssize_t nargs) {
    (void)module;
    return fragment_count(args, nargs, 0);
}

static PyObject *fragment_averaged_tokens(PyObject *module, PyObject *const *args, Py_ssize_t nargs) {
    (void)module;
    return fragment_count(args, nargs, 1);
}

static PyObject *tokens_range_v3(PyObject *module, PyObject *const *args, Py_ssize_t nargs) {
    (void)module;
    if (nargs != 2) return PyErr_Format(PyExc_TypeError, "Expected two arguments");
    long mode = PyLong_AsLong(args[0]);
    if (mode == -1 && PyErr_Occurred()) return NULL;
    if (mode < 0 || mode > TOCOLO_LIGHT_SELECTIVE)
        return PyErr_Format(PyExc_ValueError, "Invalid mode");
    Py_ssize_t size;
    const char *data;
    int trusted;
    if (extract_utf8(args[1], &data, &size, &trusted) < 0) return NULL;
    tocolo_light_token_range out;
    int status;
    if (size > 16384 && (!trusted || mode == TOCOLO_LIGHT_FULL)) {
        Py_BEGIN_ALLOW_THREADS
        status = trusted
            ? tocolo_light_v3_tokens_range_valid_utf8((int32_t)mode, (const uint8_t *)data, (size_t)size, &out)
            : tocolo_light_v3_tokens_range((int32_t)mode, (const uint8_t *)data, (size_t)size, &out);
        Py_END_ALLOW_THREADS
    } else {
        status = trusted
            ? tocolo_light_v3_tokens_range_valid_utf8((int32_t)mode, (const uint8_t *)data, (size_t)size, &out)
            : tocolo_light_v3_tokens_range((int32_t)mode, (const uint8_t *)data, (size_t)size, &out);
    }
    if (status == TOCOLO_LIGHT_INVALID_UTF8)
        return PyErr_Format(PyExc_ValueError, "Expected valid UTF-8 bytes");
    if (status != TOCOLO_LIGHT_OK)
        return PyErr_Format(PyExc_ValueError, "Invalid Tocolo Light arguments (%d)", status);
    return Py_BuildValue("(KKK)", (unsigned long long)out.low,
                         (unsigned long long)out.median, (unsigned long long)out.high);
}

static PyObject *make_range_tuple(const tocolo_light_token_range *r) {
    PyObject *tup = PyTuple_New(3);
    if (tup == NULL) return NULL;
    PyObject *a = PyLong_FromUnsignedLongLong((unsigned long long)r->low);
    PyObject *b = PyLong_FromUnsignedLongLong((unsigned long long)r->median);
    PyObject *c = PyLong_FromUnsignedLongLong((unsigned long long)r->high);
    if (a == NULL || b == NULL || c == NULL) {
        Py_XDECREF(a);
        Py_XDECREF(b);
        Py_XDECREF(c);
        Py_DECREF(tup);
        return NULL;
    }
    PyTuple_SetItem(tup, 0, a);
    PyTuple_SetItem(tup, 1, b);
    PyTuple_SetItem(tup, 2, c);
    return tup;
}

static int flush_range_str_tile(long mode, PyObject **refs, const uint8_t **ptrs,
                                size_t *lens, size_t count, size_t total_bytes,
                                PyObject *out) {
    if (count == 0) return 0;
    tocolo_light_token_range ranges[BATCH_TILE];
    int status;
    if (total_bytes > 4096 || count >= 16) {
        Py_BEGIN_ALLOW_THREADS
        status = tocolo_light_v3_tokens_range_batch_valid_utf8(
            (int32_t)mode, ptrs, lens, count, ranges);
        Py_END_ALLOW_THREADS
    } else {
        status = tocolo_light_v3_tokens_range_batch_valid_utf8(
            (int32_t)mode, ptrs, lens, count, ranges);
    }
    for (size_t i = 0; i < count; i++) Py_DECREF(refs[i]);
    if (status != TOCOLO_LIGHT_OK) {
        PyErr_Format(PyExc_ValueError, "Invalid Tocolo Light arguments (%d)", status);
        return -1;
    }
    for (size_t i = 0; i < count; i++) {
        PyObject *tup = make_range_tuple(&ranges[i]);
        if (tup == NULL || PyList_Append(out, tup) < 0) {
            Py_XDECREF(tup);
            return -1;
        }
        Py_DECREF(tup);
    }
    return 0;
}

static PyObject *tokens_range_batch_v3(PyObject *module, PyObject *const *args, Py_ssize_t nargs) {
    (void)module;
    if (nargs != 2) return PyErr_Format(PyExc_TypeError, "Expected two arguments");
    long mode = PyLong_AsLong(args[0]);
    if (mode == -1 && PyErr_Occurred()) return NULL;
    if (mode < 0 || mode > TOCOLO_LIGHT_SELECTIVE)
        return PyErr_Format(PyExc_ValueError, "Invalid mode");
    PyObject *iter = PyObject_GetIter(args[1]);
    if (iter == NULL) return NULL;
    PyObject *out = PyList_New(0);
    if (out == NULL) {
        Py_DECREF(iter);
        return NULL;
    }
    PyObject *refs[BATCH_TILE];
    const uint8_t *ptrs[BATCH_TILE];
    size_t lens[BATCH_TILE];
    size_t tile_n = 0;
    size_t tile_bytes = 0;
    PyObject *item;
    while ((item = PyIter_Next(iter)) != NULL) {
        Py_ssize_t size;
        const char *data;
        int trusted;
        if (extract_utf8(item, &data, &size, &trusted) < 0) {
            for (size_t i = 0; i < tile_n; i++) Py_DECREF(refs[i]);
            Py_DECREF(item);
            Py_DECREF(out);
            Py_DECREF(iter);
            return NULL;
        }
        if (trusted) {
            refs[tile_n] = item;
            ptrs[tile_n] = (const uint8_t *)data;
            lens[tile_n] = (size_t)size;
            tile_bytes += (size_t)size;
            tile_n++;
            if (tile_n == BATCH_TILE || tile_bytes >= BATCH_BYTES) {
                if (flush_range_str_tile(mode, refs, ptrs, lens, tile_n, tile_bytes, out) < 0) {
                    Py_DECREF(out);
                    Py_DECREF(iter);
                    return NULL;
                }
                tile_n = 0;
                tile_bytes = 0;
            }
            continue;
        }
        if (flush_range_str_tile(mode, refs, ptrs, lens, tile_n, tile_bytes, out) < 0) {
            Py_DECREF(item);
            Py_DECREF(out);
            Py_DECREF(iter);
            return NULL;
        }
        tile_n = 0;
        tile_bytes = 0;
        tocolo_light_token_range rng;
        int status;
        if (size > 4096) {
            Py_BEGIN_ALLOW_THREADS
            status = tocolo_light_v3_tokens_range((int32_t)mode, (const uint8_t *)data, (size_t)size, &rng);
            Py_END_ALLOW_THREADS
        } else {
            status = tocolo_light_v3_tokens_range((int32_t)mode, (const uint8_t *)data, (size_t)size, &rng);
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
        PyObject *tup = make_range_tuple(&rng);
        if (tup == NULL || PyList_Append(out, tup) < 0) {
            Py_XDECREF(tup);
            Py_DECREF(out);
            Py_DECREF(iter);
            return NULL;
        }
        Py_DECREF(tup);
    }
    if (PyErr_Occurred()) {
        for (size_t i = 0; i < tile_n; i++) Py_DECREF(refs[i]);
        Py_DECREF(out);
        Py_DECREF(iter);
        return NULL;
    }
    if (flush_range_str_tile(mode, refs, ptrs, lens, tile_n, tile_bytes, out) < 0) {
        Py_DECREF(out);
        Py_DECREF(iter);
        return NULL;
    }
    Py_DECREF(iter);
    return out;
}

// Each module owns its Python objects. They must never outlive their
// interpreter or be reused by a later import in an embedded runtime.
typedef struct {
    PyObject *role, *content, *name, *type, *text, *get;
} ChatKeys;

static ChatKeys *chat_keys(PyObject *module) {
    ChatKeys *keys = PyModule_GetState(module);
    if (keys == NULL || keys->get == NULL) {
        PyErr_SetString(PyExc_RuntimeError, "Tocolo Light module is unavailable");
        return NULL;
    }
    return keys;
}

static int is_text_block_type(PyObject *kind) {
    if (kind == NULL || kind == Py_None) return 1;
    if (!PyUnicode_Check(kind)) return 0;
    Py_ssize_t len = 0;
    const char *s = PyUnicode_AsUTF8AndSize(kind, &len);
    if (s == NULL) {
        if (!PyErr_ExceptionMatches(PyExc_UnicodeEncodeError)) return -1;
        PyErr_Clear();
        return 0;
    }
    if (len == 4 && memcmp(s, "text", 4) == 0) return 1;
    if (len == 10 && memcmp(s, "input_text", 10) == 0) return 1;
    if (len == 11 && memcmp(s, "output_text", 11) == 0) return 1;
    return 0;
}

static int mapping_get_owned(ChatKeys *keys, PyObject *obj, PyObject *key, PyObject **out) {
    if (PyDict_CheckExact(obj)) {
        PyObject *v = PyDict_GetItemWithError(obj, key);
        if (v == NULL) {
            if (PyErr_Occurred()) return -1;
            *out = NULL;
            return 0;
        }
        if (v == Py_None) {
            *out = NULL;
            return 0;
        }
        Py_INCREF(v);
        *out = v;
        return 0;
    }
    PyObject *get = PyObject_GetAttr(obj, keys->get);
    if (get == NULL) {
        if (PyErr_ExceptionMatches(PyExc_AttributeError))
            PyErr_SetString(PyExc_TypeError, "Expected a mapping with a get method");
        return -1;
    }
    PyObject *v = PyObject_CallFunctionObjArgs(get, key, NULL);
    Py_DECREF(get);
    if (v == NULL) return -1;
    if (v == Py_None) {
        Py_DECREF(v);
        *out = NULL;
        return 0;
    }
    *out = v;
    return 0;
}

static int is_mapping_obj(PyObject *obj) {
    if (PyDict_Check(obj)) return 1;
    // CPython's PyMapping_Check returns true for sequences implementing mp_subscript
    // (tuple, list, str, bytes, bytearray). Reject them explicitly before probing .get.
    if (PyTuple_Check(obj) || PyList_Check(obj) || PyUnicode_Check(obj) ||
        PyBytes_Check(obj) || PyByteArray_Check(obj)) {
        return 0;
    }
    return PyMapping_Check(obj);
}

static int extract_msg_fields(ChatKeys *keys, PyObject *msg, PyObject **role_out,
                              PyObject **content_out, PyObject **name_out) {
    *role_out = NULL;
    *content_out = NULL;
    *name_out = NULL;
    if (PyTuple_Check(msg)) {
        Py_ssize_t n = PyTuple_Size(msg);
        if (n == 2 || n == 3) {
            PyObject *r = PyTuple_GetItem(msg, 0);
            PyObject *c = PyTuple_GetItem(msg, 1);
            PyObject *nm = n == 3 ? PyTuple_GetItem(msg, 2) : Py_None;
            if (r != Py_None) { Py_INCREF(r); *role_out = r; }
            if (c != Py_None) { Py_INCREF(c); *content_out = c; }
            if (nm != Py_None) { Py_INCREF(nm); *name_out = nm; }
            return 0;
        }
    } else if (is_mapping_obj(msg)) {
        if (mapping_get_owned(keys, msg, keys->role, role_out) < 0) return -1;
        if (mapping_get_owned(keys, msg, keys->content, content_out) < 0) {
            Py_XDECREF(*role_out);
            *role_out = NULL;
            return -1;
        }
        if (mapping_get_owned(keys, msg, keys->name, name_out) < 0) {
            Py_XDECREF(*role_out);
            Py_XDECREF(*content_out);
            *role_out = NULL;
            *content_out = NULL;
            return -1;
        }
        return 0;
    }
    PyErr_SetString(
        PyExc_TypeError,
        "Each message must be a mapping with 'role'/'content' or a (role, content) tuple");
    return -1;
}

typedef struct {
    PyObject *objs[8];
    const uint8_t *ptrs[8];
    size_t lens[8];
    uint64_t toks[8];
    size_t n;
} RoleCache;

static void role_cache_clear(RoleCache *rc) {
    for (size_t i = 0; i < rc->n; i++) Py_DECREF(rc->objs[i]);
    rc->n = 0;
}

static int role_cache_count(RoleCache *rc, long family, long mode, PyObject *role,
                            uint64_t *tok_out, size_t *bytes_out) {
    if (role == NULL) {
        *tok_out = 0;
        *bytes_out = 0;
        return 0;
    }
    for (size_t i = 0; i < rc->n; i++) {
        if (rc->objs[i] == role) {
            *tok_out = rc->toks[i];
            *bytes_out = rc->lens[i];
            return 0;
        }
    }
    Py_ssize_t size = 0;
    const char *data = NULL;
    int trusted = 0;
    if (extract_utf8(role, &data, &size, &trusted) < 0) {
        if (PyErr_ExceptionMatches(PyExc_TypeError)) {
            PyErr_Clear();
            PyErr_SetString(PyExc_TypeError, "message role and content must be str or bytes");
        }
        return -1;
    }
    *bytes_out = (size_t)size;
    if (size == 0) {
        *tok_out = 0;
        return 0;
    }
    if (trusted) {
        for (size_t i = 0; i < rc->n; i++) {
            if (rc->lens[i] == (size_t)size && memcmp(rc->ptrs[i], data, (size_t)size) == 0) {
                *tok_out = rc->toks[i];
                return 0;
            }
        }
    }
    tocolo_light_result res;
    int status = trusted
        ? tocolo_light_v3_estimate_valid_utf8((int32_t)family, (int32_t)mode,
                                              (const uint8_t *)data, (size_t)size, &res)
        : tocolo_light_v3_estimate((int32_t)family, (int32_t)mode,
                                   (const uint8_t *)data, (size_t)size, &res);
    if (status == TOCOLO_LIGHT_INVALID_UTF8) {
        PyErr_SetString(PyExc_ValueError, "Expected valid UTF-8 bytes");
        return -1;
    }
    if (status != TOCOLO_LIGHT_OK) {
        PyErr_Format(PyExc_ValueError, "Invalid Tocolo Light arguments (%d)", status);
        return -1;
    }
    *tok_out = res.tokens;
    if (trusted && rc->n < 8 && size <= 32) {
        Py_INCREF(role);
        rc->objs[rc->n] = role;
        rc->ptrs[rc->n] = (const uint8_t *)data;
        rc->lens[rc->n] = (size_t)size;
        rc->toks[rc->n] = res.tokens;
        rc->n++;
    }
    return 0;
}

typedef struct {
    PyObject *refs[BATCH_TILE];
    const uint8_t *ptrs[BATCH_TILE];
    size_t lens[BATCH_TILE];
    size_t n;
    size_t tile_bytes;
    uint64_t sum;
} SumTile;

static void sum_tile_drop(SumTile *st) {
    for (size_t i = 0; i < st->n; i++) Py_DECREF(st->refs[i]);
    st->n = 0;
    st->tile_bytes = 0;
}

static int sum_tile_flush(SumTile *st, long family, long mode) {
    if (st->n == 0) return 0;
    uint64_t counts[BATCH_TILE];
    int status;
    if (st->tile_bytes > 16384 && (mode == TOCOLO_LIGHT_FULL || st->n >= 32)) {
        Py_BEGIN_ALLOW_THREADS
        status = tocolo_light_v3_tokens_batch_valid_utf8(
            (int32_t)family, (int32_t)mode, st->ptrs, st->lens, st->n, counts);
        Py_END_ALLOW_THREADS
    } else {
        status = tocolo_light_v3_tokens_batch_valid_utf8(
            (int32_t)family, (int32_t)mode, st->ptrs, st->lens, st->n, counts);
    }
    size_t n = st->n;
    sum_tile_drop(st);
    if (status != TOCOLO_LIGHT_OK) {
        PyErr_Format(PyExc_ValueError, "Invalid Tocolo Light arguments (%d)", status);
        return -1;
    }
    for (size_t i = 0; i < n; i++) st->sum += counts[i];
    return 0;
}

static int sum_tile_push(SumTile *st, long family, long mode, PyObject *obj,
                         size_t *bytes_acc, int need_bytes) {
    Py_ssize_t size = 0;
    const char *data = NULL;
    int trusted = 0;
    if (extract_utf8(obj, &data, &size, &trusted) < 0) return -1;
    if (need_bytes) *bytes_acc += (size_t)size;
    if (size == 0) return 0;
    if (trusted) {
        Py_INCREF(obj);
        st->refs[st->n] = obj;
        st->ptrs[st->n] = (const uint8_t *)data;
        st->lens[st->n] = (size_t)size;
        st->tile_bytes += (size_t)size;
        st->n++;
        if (st->n == BATCH_TILE || st->tile_bytes >= BATCH_BYTES)
            return sum_tile_flush(st, family, mode);
        return 0;
    }
    tocolo_light_result res;
    int status;
    if (size > 16384) {
        Py_BEGIN_ALLOW_THREADS
        status = tocolo_light_v3_estimate((int32_t)family, (int32_t)mode,
                                          (const uint8_t *)data, (size_t)size, &res);
        Py_END_ALLOW_THREADS
    } else {
        status = tocolo_light_v3_estimate((int32_t)family, (int32_t)mode,
                                          (const uint8_t *)data, (size_t)size, &res);
    }
    if (status == TOCOLO_LIGHT_INVALID_UTF8) {
        PyErr_SetString(PyExc_ValueError, "Expected valid UTF-8 bytes");
        return -1;
    }
    if (status != TOCOLO_LIGHT_OK) {
        PyErr_Format(PyExc_ValueError, "Invalid Tocolo Light arguments (%d)", status);
        return -1;
    }
    st->sum += res.tokens;
    return 0;
}

static int sum_tile_push_content(ChatKeys *keys, SumTile *st, long family, long mode, PyObject *content,
                                 size_t *bytes_acc, int need_bytes) {
    if (content == NULL) return 0;
    if (PyUnicode_Check(content) || PyBytes_Check(content)) {
        return sum_tile_push(st, family, mode, content, bytes_acc, need_bytes);
    }
    if (PyList_Check(content) || PyTuple_Check(content)) {
        int is_list = PyList_Check(content);
        Py_ssize_t len = is_list ? PyList_Size(content) : PyTuple_Size(content);
        for (Py_ssize_t i = 0; i < len; i++) {
            if (is_list && i >= PyList_Size(content)) break;
            PyObject *part = is_list ? PyList_GetItem(content, i) : PyTuple_GetItem(content, i);
            if (part == NULL) return -1;
            Py_INCREF(part);
            if (!is_mapping_obj(part)) {
                Py_DECREF(part);
                PyErr_SetString(PyExc_TypeError, "Expected content block mapping");
                return -1;
            }
            PyObject *kind = NULL;
            if (mapping_get_owned(keys, part, keys->type, &kind) < 0) {
                Py_DECREF(part);
                return -1;
            }
            int is_txt = is_text_block_type(kind);
            Py_XDECREF(kind);
            if (is_txt < 0) {
                Py_DECREF(part);
                return -1;
            }
            if (!is_txt) {
                Py_DECREF(part);
                continue;
            }
            PyObject *txt = NULL;
            if (mapping_get_owned(keys, part, keys->text, &txt) < 0) {
                Py_DECREF(part);
                return -1;
            }
            Py_DECREF(part);
            if (txt == NULL) continue;
            int rc = sum_tile_push(st, family, mode, txt, bytes_acc, need_bytes);
            Py_DECREF(txt);
            if (rc < 0) return -1;
        }
        return 0;
    }
    PyErr_SetString(PyExc_TypeError, "message role and content must be str or bytes");
    return -1;
}

static PyObject *chat_collect_v3(PyObject *module, PyObject *const *args, Py_ssize_t nargs) {
    ChatKeys *keys = chat_keys(module);
    if (!keys) return NULL;
    if (nargs != 4) return PyErr_Format(PyExc_TypeError, "Expected four arguments");
    long family = PyLong_AsLong(args[0]);
    if (family == -1 && PyErr_Occurred()) return NULL;
    long mode = PyLong_AsLong(args[1]);
    if (mode == -1 && PyErr_Occurred()) return NULL;
    if (family < 0 || family > UINT8_MAX || mode < 0 || mode > TOCOLO_LIGHT_SELECTIVE)
        return PyErr_Format(PyExc_ValueError, "Invalid profile or mode");
    int need_bytes = PyObject_IsTrue(args[3]);
    if (need_bytes < 0) return NULL;

    tocolo_light_chat_overhead oh;
    if (tocolo_light_v3_chat_overhead((int32_t)family, &oh) != TOCOLO_LIGHT_OK)
        return PyErr_Format(PyExc_RuntimeError, "Invalid estimator profile");

    PyObject *seq = args[2];
    int is_list = PyList_CheckExact(seq);
    int is_tuple = !is_list && PyTuple_CheckExact(seq);
    PyObject *iter = NULL;
    Py_ssize_t seq_len = 0;
    if (is_list) {
        seq_len = PyList_Size(seq);
    } else if (is_tuple) {
        seq_len = PyTuple_Size(seq);
    } else {
        iter = PyObject_GetIter(seq);
        if (iter == NULL) return NULL;
    }

    RoleCache rc = {0};
    SumTile st = {0};
    uint64_t role_tokens = 0;
    uint64_t framing = 0;
    size_t total_bytes = 0;
    size_t msg_count = 0;

    Py_ssize_t idx = 0;
    for (;;) {
        PyObject *msg;
        if (iter == NULL) {
            if (is_list) seq_len = PyList_Size(seq);
            if (idx >= seq_len) break;
            msg = is_list ? PyList_GetItem(seq, idx) : PyTuple_GetItem(seq, idx);
            if (msg == NULL) goto fail;
            idx++;
            Py_INCREF(msg);
        } else {
            msg = PyIter_Next(iter);
            if (msg == NULL) break;
        }
        PyObject *role = NULL, *content = NULL, *name = NULL;
        int ok = extract_msg_fields(keys, msg, &role, &content, &name);
        Py_DECREF(msg);
        if (ok < 0) goto fail;

        uint64_t rt = 0;
        size_t rb = 0;
        if (role_cache_count(&rc, family, mode, role, &rt, &rb) < 0) {
            Py_XDECREF(role);
            Py_XDECREF(content);
            Py_XDECREF(name);
            goto fail;
        }
        Py_XDECREF(role);
        msg_count++;
        framing += oh.per_message;
        role_tokens += rt;
        if (need_bytes) total_bytes += rb;

        if (sum_tile_push_content(keys, &st, family, mode, content, &total_bytes, need_bytes) < 0) {
            Py_XDECREF(content);
            Py_XDECREF(name);
            goto fail;
        }
        Py_XDECREF(content);

        if (name != NULL) {
            if (!PyUnicode_Check(name) && !PyBytes_Check(name)) {
                Py_DECREF(name);
                PyErr_SetString(PyExc_TypeError, "message name must be str, bytes, or None");
                goto fail;
            }
            framing += oh.per_name;
            int nrc = sum_tile_push(&st, family, mode, name, &total_bytes, need_bytes);
            Py_DECREF(name);
            if (nrc < 0) goto fail;
        }
    }
    if (iter != NULL && PyErr_Occurred()) goto fail;
    if (sum_tile_flush(&st, family, mode) < 0) goto fail;
    role_cache_clear(&rc);
    Py_XDECREF(iter);
    if (msg_count > 0) framing += oh.reply_primer;
    return Py_BuildValue("(KKKK)",
                         (unsigned long long)(role_tokens + st.sum + framing),
                         (unsigned long long)msg_count,
                         (unsigned long long)framing,
                         (unsigned long long)total_bytes);

fail:
    sum_tile_drop(&st);
    role_cache_clear(&rc);
    Py_XDECREF(iter);
    return NULL;
}

static int score_single_msg_c(ChatKeys *keys, RoleCache *rc, long family, long mode,
                              const tocolo_light_chat_overhead *oh,
                              PyObject *msg, uint64_t *cost_out) {
    PyObject *role = NULL, *content = NULL, *name = NULL;
    if (extract_msg_fields(keys, msg, &role, &content, &name) < 0) return -1;
    uint64_t rt = 0;
    size_t rb = 0;
    if (role_cache_count(rc, family, mode, role, &rt, &rb) < 0) {
        Py_XDECREF(role);
        Py_XDECREF(content);
        Py_XDECREF(name);
        return -1;
    }
    Py_XDECREF(role);
    SumTile st = {0};
    size_t dummy = 0;
    uint64_t base = (uint64_t)oh->per_message + rt;
    if (sum_tile_push_content(keys, &st, family, mode, content, &dummy, 0) < 0) {
        Py_XDECREF(content);
        Py_XDECREF(name);
        sum_tile_drop(&st);
        return -1;
    }
    Py_XDECREF(content);
    if (name != NULL) {
        if (!PyUnicode_Check(name) && !PyBytes_Check(name)) {
            Py_DECREF(name);
            sum_tile_drop(&st);
            PyErr_SetString(PyExc_TypeError, "message name must be str, bytes, or None");
            return -1;
        }
        base += oh->per_name;
        int nrc = sum_tile_push(&st, family, mode, name, &dummy, 0);
        Py_DECREF(name);
        if (nrc < 0) {
            sum_tile_drop(&st);
            return -1;
        }
    }
    if (sum_tile_flush(&st, family, mode) < 0) return -1;
    *cost_out = base + st.sum;
    return 0;
}

#define FIT_CHUNK 32

static PyObject *fit_messages_v3(PyObject *module, PyObject *const *args, Py_ssize_t nargs) {
    ChatKeys *keys = chat_keys(module);
    if (!keys) return NULL;
    if (nargs != 5) return PyErr_Format(PyExc_TypeError, "Expected five arguments");
    long family = PyLong_AsLong(args[0]);
    if (family == -1 && PyErr_Occurred()) return NULL;
    long mode = PyLong_AsLong(args[1]);
    if (mode == -1 && PyErr_Occurred()) return NULL;
    if (family < 0 || family > UINT8_MAX || mode < 0 || mode > TOCOLO_LIGHT_SELECTIVE)
        return PyErr_Format(PyExc_ValueError, "Invalid profile or mode");
    if (PyBool_Check(args[3]))
        return PyErr_Format(PyExc_ValueError, "max_tokens must be a non-negative integer");
    unsigned long long max_tokens = PyLong_AsUnsignedLongLong(args[3]);
    if (max_tokens == (unsigned long long)-1 && PyErr_Occurred()) {
        if (!PyErr_ExceptionMatches(PyExc_OverflowError)) return NULL;
        PyErr_Clear();
        PyObject *zero = PyLong_FromLong(0);
        if (zero == NULL) return NULL;
        int is_neg = PyObject_RichCompareBool(args[3], zero, Py_LT);
        Py_DECREF(zero);
        if (is_neg < 0) return NULL;
        if (is_neg) return PyErr_Format(PyExc_ValueError, "max_tokens must be a non-negative integer");
        max_tokens = ULLONG_MAX;
    }
    if (PyBool_Check(args[4]))
        return PyErr_Format(PyExc_ValueError, "keep_leading must be a non-negative integer");
    Py_ssize_t keep_leading = PyLong_AsSsize_t(args[4]);
    if (keep_leading == -1 && PyErr_Occurred()) {
        if (!PyErr_ExceptionMatches(PyExc_OverflowError)) return NULL;
        PyErr_Clear();
        PyObject *zero = PyLong_FromLong(0);
        if (zero == NULL) return NULL;
        int is_neg = PyObject_RichCompareBool(args[4], zero, Py_LT);
        Py_DECREF(zero);
        if (is_neg < 0) return NULL;
        if (is_neg) return PyErr_Format(PyExc_ValueError, "keep_leading must be a non-negative integer");
        keep_leading = PY_SSIZE_T_MAX;
    }
    if (keep_leading < 0)
        return PyErr_Format(PyExc_ValueError, "keep_leading must be a non-negative integer");

    tocolo_light_chat_overhead oh;
    if (tocolo_light_v3_chat_overhead((int32_t)family, &oh) != TOCOLO_LIGHT_OK)
        return PyErr_Format(PyExc_RuntimeError, "Invalid estimator profile");

    PyObject *seq = args[2];
    PyObject *owned_seq = NULL;
    int is_list = PyList_Check(seq);
    int is_tuple = !is_list && PyTuple_Check(seq);
    if (!is_list && !is_tuple) {
        owned_seq = PySequence_List(seq);
        if (owned_seq == NULL) return NULL;
        seq = owned_seq;
        is_list = 1;
    }
    Py_ssize_t n = is_list ? PyList_Size(seq) : PyTuple_Size(seq);
    if (n == 0) {
        Py_XDECREF(owned_seq);
        return Py_BuildValue("(nnnnnK)", (Py_ssize_t)0, (Py_ssize_t)0, (Py_ssize_t)0,
                             (Py_ssize_t)0, (Py_ssize_t)0, 0ULL);
    }

    RoleCache rc = {0};
    Py_ssize_t pinned = keep_leading < n ? keep_leading : n;
    uint64_t total = 0;
    Py_ssize_t kept_leading = 0;

    for (Py_ssize_t i = 0; i < pinned; i++) {
        if (is_list && i >= PyList_Size(seq)) {
            role_cache_clear(&rc);
            Py_XDECREF(owned_seq);
            return PyErr_Format(PyExc_RuntimeError, "messages list mutated during fit_messages");
        }
        PyObject *m = is_list ? PyList_GetItem(seq, i) : PyTuple_GetItem(seq, i);
        if (m == NULL) {
            role_cache_clear(&rc);
            Py_XDECREF(owned_seq);
            return NULL;
        }
        Py_INCREF(m);
        uint64_t cost = 0;
        int rc_msg = score_single_msg_c(keys, &rc, family, mode, &oh, m, &cost);
        Py_DECREF(m);
        if (rc_msg < 0) {
            role_cache_clear(&rc);
            Py_XDECREF(owned_seq);
            return NULL;
        }
        uint64_t base_tot = kept_leading == 0 ? (uint64_t)oh.reply_primer : total;
        if (cost > UINT64_MAX - base_tot || base_tot + cost > max_tokens) break;
        total = base_tot + cost;
        kept_leading++;
    }

    Py_ssize_t drop_end = n;
    if (kept_leading == pinned) {
        Py_ssize_t hi = n;
        int stopped = 0;
        while (hi > pinned && !stopped) {
            Py_ssize_t lo = hi - FIT_CHUNK;
            if (lo < pinned) lo = pinned;
            Py_ssize_t take = hi - lo;

            uint64_t base_costs[FIT_CHUNK];
            uint16_t part_counts[FIT_CHUNK];
            PyObject *part_refs[BATCH_TILE];
            const uint8_t *part_ptrs[BATCH_TILE];
            size_t part_lens[BATCH_TILE];
            uint64_t part_toks[BATCH_TILE];
            size_t n_parts = 0;
            size_t tile_bytes = 0;
            int batch_ok = 1;
            Py_ssize_t collected = 0;

            for (Py_ssize_t k = 0; k < take; k++) {
                Py_ssize_t target_idx = hi - 1 - k;
                if (is_list && target_idx >= PyList_Size(seq)) {
                    for (size_t j = 0; j < n_parts; j++) Py_DECREF(part_refs[j]);
                    role_cache_clear(&rc);
                    Py_XDECREF(owned_seq);
                    return PyErr_Format(PyExc_RuntimeError, "messages list mutated during fit_messages");
                }
                PyObject *m = is_list ? PyList_GetItem(seq, target_idx)
                                      : PyTuple_GetItem(seq, target_idx);
                if (m == NULL) {
                    for (size_t j = 0; j < n_parts; j++) Py_DECREF(part_refs[j]);
                    role_cache_clear(&rc);
                    Py_XDECREF(owned_seq);
                    return NULL;
                }
                // Speculation is only for ordinary dicts and tuples. Defer
                // custom getters until we know this turn is in the window.
                if (!PyDict_CheckExact(m) &&
                    !(PyTuple_CheckExact(m) && (PyTuple_Size(m) == 2 || PyTuple_Size(m) == 3))) {
                    batch_ok = 0;
                    break;
                }
                Py_INCREF(m);
                PyObject *role = NULL, *content = NULL, *name = NULL;
                int ex_ok = extract_msg_fields(keys, m, &role, &content, &name);
                Py_DECREF(m);
                if (ex_ok < 0) goto tile_error;
                if (role && !PyUnicode_CheckExact(role)) {
                    Py_DECREF(role);
                    Py_XDECREF(content);
                    Py_XDECREF(name);
                    batch_ok = 0;
                    break;
                }
                uint64_t rt = 0;
                size_t rb = 0;
                if (role_cache_count(&rc, family, mode, role, &rt, &rb) < 0) {
                    Py_XDECREF(role);
                    Py_XDECREF(content);
                    Py_XDECREF(name);
                    if (!PyErr_ExceptionMatches(PyExc_UnicodeEncodeError)) goto tile_error;
                    batch_ok = 0;
                    PyErr_Clear();
                    break;
                }
                Py_XDECREF(role);

                size_t p0 = n_parts;
                uint64_t base = (uint64_t)oh.per_message + rt;
                int fast = 1;
                if (content != NULL) {
                    if (PyUnicode_Check(content) && n_parts < BATCH_TILE) {
                        Py_ssize_t sz = 0;
                        const char *dp = PyUnicode_AsUTF8AndSize(content, &sz);
                        if (dp == NULL) {
                            if (!PyErr_ExceptionMatches(PyExc_UnicodeEncodeError)) {
                                Py_XDECREF(content);
                                Py_XDECREF(name);
                                goto tile_error;
                            }
                            PyErr_Clear();
                            fast = 0;
                        } else if (sz > 0) {
                            Py_INCREF(content);
                            part_refs[n_parts] = content;
                            part_ptrs[n_parts] = (const uint8_t *)dp;
                            part_lens[n_parts] = (size_t)sz;
                            tile_bytes += (size_t)sz;
                            n_parts++;
                        }
                    } else {
                        fast = 0;
                    }
                }
                if (fast && name != NULL) {
                    if (PyUnicode_Check(name) && n_parts < BATCH_TILE) {
                        Py_ssize_t sz = 0;
                        const char *dp = PyUnicode_AsUTF8AndSize(name, &sz);
                        if (dp == NULL) {
                            if (!PyErr_ExceptionMatches(PyExc_UnicodeEncodeError)) {
                                Py_XDECREF(content);
                                Py_XDECREF(name);
                                goto tile_error;
                            }
                            PyErr_Clear();
                            fast = 0;
                        } else {
                            base += oh.per_name;
                            if (sz > 0) {
                                Py_INCREF(name);
                                part_refs[n_parts] = name;
                                part_ptrs[n_parts] = (const uint8_t *)dp;
                                part_lens[n_parts] = (size_t)sz;
                                tile_bytes += (size_t)sz;
                                n_parts++;
                            }
                        }
                    } else {
                        fast = 0;
                    }
                }
                Py_XDECREF(content);
                Py_XDECREF(name);
                if (!fast) {
                    while (n_parts > p0) Py_DECREF(part_refs[--n_parts]);
                    batch_ok = 0;
                    break;
                }
                base_costs[k] = base;
                part_counts[k] = (uint16_t)(n_parts - p0);
                collected++;
            }

            if (n_parts > 0) {
                int status;
                if (tile_bytes > 16384 && (mode == TOCOLO_LIGHT_FULL || n_parts >= 32)) {
                    Py_BEGIN_ALLOW_THREADS
                    status = tocolo_light_v3_tokens_batch_valid_utf8(
                        (int32_t)family, (int32_t)mode, part_ptrs, part_lens, n_parts, part_toks);
                    Py_END_ALLOW_THREADS
                } else {
                    status = tocolo_light_v3_tokens_batch_valid_utf8(
                        (int32_t)family, (int32_t)mode, part_ptrs, part_lens, n_parts, part_toks);
                }
                for (size_t i = 0; i < n_parts; i++) Py_DECREF(part_refs[i]);
                if (status != TOCOLO_LIGHT_OK) {
                    role_cache_clear(&rc);
                    Py_XDECREF(owned_seq);
                    return PyErr_Format(PyExc_ValueError, "Invalid Tocolo Light arguments (%d)", status);
                }
            }

            size_t pi = 0;
            for (Py_ssize_t k = 0; k < collected; k++) {
                uint64_t cost = base_costs[k];
                uint16_t pc = part_counts[k];
                for (uint16_t j = 0; j < pc; j++) cost += part_toks[pi++];
                uint64_t base_tot = total == 0 ? (uint64_t)oh.reply_primer : total;
                if (cost > UINT64_MAX - base_tot || base_tot + cost > max_tokens) {
                    stopped = 1;
                    break;
                }
                total = base_tot + cost;
                drop_end = hi - 1 - k;
            }

            if (!stopped && !batch_ok) {
                for (Py_ssize_t k = collected; k < take; k++) {
                    Py_ssize_t target_idx = hi - 1 - k;
                    if (is_list && target_idx >= PyList_Size(seq)) {
                        role_cache_clear(&rc);
                        Py_XDECREF(owned_seq);
                        return PyErr_Format(PyExc_RuntimeError, "messages list mutated during fit_messages");
                    }
                    PyObject *m = is_list ? PyList_GetItem(seq, target_idx)
                                          : PyTuple_GetItem(seq, target_idx);
                    if (m == NULL) {
                        role_cache_clear(&rc);
                        Py_XDECREF(owned_seq);
                        return NULL;
                    }
                    Py_INCREF(m);
                    uint64_t cost = 0;
                    int rc_msg = score_single_msg_c(keys, &rc, family, mode, &oh, m, &cost);
                    Py_DECREF(m);
                    if (rc_msg < 0) {
                        role_cache_clear(&rc);
                        Py_XDECREF(owned_seq);
                        return NULL;
                    }
                    uint64_t base_tot = total == 0 ? (uint64_t)oh.reply_primer : total;
                    if (cost > UINT64_MAX - base_tot || base_tot + cost > max_tokens) {
                        stopped = 1;
                        break;
                    }
                    total = base_tot + cost;
                    drop_end = target_idx;
                }
            }
            hi = lo;
            continue;

        tile_error:
            for (size_t j = 0; j < n_parts; j++) Py_DECREF(part_refs[j]);
            role_cache_clear(&rc);
            Py_XDECREF(owned_seq);
            return NULL;
        }
    }

    role_cache_clear(&rc);
    Py_XDECREF(owned_seq);
    Py_ssize_t dropped = drop_end > kept_leading ? (drop_end - kept_leading) : 0;
    return Py_BuildValue("(nnnnnK)",
                         kept_leading,
                         kept_leading,
                         drop_end,
                         dropped,
                         n - dropped,
                         (unsigned long long)total);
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
     "Find the UTF-8 byte length of a Full prefix within max_tokens."},
    {"overlap_v3", (PyCFunction)(void (*)(void))overlap_v3, METH_FASTCALL,
     "Find the chunk overlap advance byte offset directly on a str UTF-8 buffer."},
    {"stream_init", (PyCFunction)(void (*)(void))stream_init, METH_FASTCALL,
     "Initialize a 40-byte stream state buffer."},
    {"stream_resume", (PyCFunction)(void (*)(void))stream_resume, METH_FASTCALL,
     "Resume a 40-byte stream state in O(1) from a known prefix token count."},
    {"stream_push", (PyCFunction)(void (*)(void))stream_push, METH_FASTCALL,
     "Append a UTF-8 chunk to a 40-byte stream state and return updated tokens."},
    {"stream_tokens", (PyCFunction)(void (*)(void))stream_tokens, METH_FASTCALL,
     "Read current Full token count from a 40-byte stream state."},
    {"fragment_prepare", (PyCFunction)(void (*)(void))fragment_prepare, METH_FASTCALL,
     "Prepare an immutable 64-byte fragment state from UTF-8 text."},
    {"fragment_join", (PyCFunction)(void (*)(void))fragment_join, METH_FASTCALL,
     "Combine two 64-byte fragment states in O(1) time."},
    {"fragment_tokens", (PyCFunction)(void (*)(void))fragment_tokens, METH_FASTCALL,
     "Read exact Full token count from a 64-byte fragment state."},
    {"fragment_averaged_tokens", (PyCFunction)(void (*)(void))fragment_averaged_tokens, METH_FASTCALL,
     "Read parity-averaged token count from a 64-byte fragment state."},
    {"tokens_range_v3", (PyCFunction)(void (*)(void))tokens_range_v3, METH_FASTCALL,
     "Estimate (low, median, high) frontier token range from a str or UTF-8 bytes."},
    {"tokens_range_batch_v3", (PyCFunction)(void (*)(void))tokens_range_batch_v3, METH_FASTCALL,
     "Estimate (low, median, high) frontier token ranges across an iterable."},
    {"chat_collect_v3", (PyCFunction)(void (*)(void))chat_collect_v3, METH_FASTCALL,
     "Collect chat tokens, message count, framing tokens, and UTF-8 byte total in C."},
    {"fit_messages_v3", (PyCFunction)(void (*)(void))fit_messages_v3, METH_FASTCALL,
     "Compute O(N) sliding-window FitPlan directly in C."},
    {NULL, NULL, 0, NULL}
};

static int module_traverse(PyObject *module, visitproc visit, void *arg) {
    ChatKeys *keys = PyModule_GetState(module);
    if (!keys) return 0;
    Py_VISIT(keys->role);
    Py_VISIT(keys->content);
    Py_VISIT(keys->name);
    Py_VISIT(keys->type);
    Py_VISIT(keys->text);
    Py_VISIT(keys->get);
    return 0;
}

static int module_clear(PyObject *module) {
    ChatKeys *keys = PyModule_GetState(module);
    if (!keys) return 0;
    Py_CLEAR(keys->get);
    Py_CLEAR(keys->role);
    Py_CLEAR(keys->content);
    Py_CLEAR(keys->name);
    Py_CLEAR(keys->type);
    Py_CLEAR(keys->text);
    return 0;
}

static void module_free(void *module) {
    module_clear((PyObject *)module);
}

static int module_exec(PyObject *module) {
    if (tocolo_light_v1_abi_version() != 1) {
        PyErr_SetString(PyExc_ImportError, "Incompatible Tocolo Light ABI");
        return -1;
    }
    ChatKeys *keys = PyModule_GetState(module);
    if (!keys) {
        PyErr_SetString(PyExc_ImportError, "Missing Tocolo Light module state");
        return -1;
    }
    if (keys->get) return 0;
    return (keys->role = PyUnicode_InternFromString("role")) &&
           (keys->content = PyUnicode_InternFromString("content")) &&
           (keys->name = PyUnicode_InternFromString("name")) &&
           (keys->type = PyUnicode_InternFromString("type")) &&
           (keys->text = PyUnicode_InternFromString("text")) &&
           (keys->get = PyUnicode_InternFromString("get")) ? 0 : -1;
}

static PyModuleDef_Slot slots[] = {
    {Py_mod_exec, (void *)module_exec},
    {0, NULL}
};

static struct PyModuleDef definition = {
    PyModuleDef_HEAD_INIT, "_accelerator", NULL, sizeof(ChatKeys), methods,
    slots, module_traverse, module_clear, module_free
};

PyMODINIT_FUNC PyInit__accelerator(void) {
    return PyModuleDef_Init(&definition);
}
