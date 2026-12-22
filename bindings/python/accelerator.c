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
            if (tile_n == BATCH_TILE) {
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
    unsigned long long max_tokens = PyLong_AsUnsignedLongLong(args[2]);
    if (max_tokens == (unsigned long long)-1 && PyErr_Occurred()) return NULL;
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

static inline size_t utf8_floor(const uint8_t *buf, size_t p) {
    while (p > 0 && (buf[p] & 0xc0) == 0x80) p--;
    return p;
}

static inline size_t utf8_ceil(const uint8_t *buf, size_t len, size_t p) {
    while (p < len && (buf[p] & 0xc0) == 0x80) p++;
    return p;
}

static inline int is_ascii_ws(uint8_t c) {
    return c == ' ' || (c >= '\t' && c <= '\r');
}

// Compute chunk advance byte offset in [min_step, cut] for overlap_tokens > 0 directly
// on the borrowed UTF-8 buffer of a Python str. Returns >= 0 on completion, or -(hi + 1)
// when non-ASCII whitespace snapping requires Python's Unicode .isspace().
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
    unsigned long long eff_overlap = PyLong_AsUnsignedLongLong(args[4]);
    if (eff_overlap == (unsigned long long)-1 && PyErr_Occurred()) return NULL;
    long boundary = PyLong_AsLong(args[5]);
    if (boundary == -1 && PyErr_Occurred()) return NULL;
    if (start < 0 || cut_s <= 0 || start > size - cut_s)
        return PyErr_Format(PyExc_ValueError, "Chunk slice out of range");
    const uint8_t *buf = (const uint8_t *)(data + start);
    size_t cut = (size_t)cut_s;
    if ((start > 0 && (buf[0] & 0xc0) == 0x80) ||
        (start + cut_s < size && (buf[cut] & 0xc0) == 0x80))
        return PyErr_Format(PyExc_ValueError, "Chunk slice is not on UTF-8 boundaries");

    uint8_t lead0 = buf[0];
    size_t min_step = lead0 < 0x80 ? 1 : (lead0 < 0xe0 ? 2 : (lead0 < 0xf0 ? 3 : 4));
    if (min_step > cut) min_step = cut;
    size_t lo = min_step;
    size_t ov_sz = eff_overlap < (unsigned long long)cut ? (size_t)eff_overlap : cut;
    size_t hi = utf8_ceil(buf, cut, cut - ov_sz);
    if (hi < min_step) hi = min_step;
    size_t step = ov_sz <= (SIZE_MAX / 3) ? ov_sz * 3 : cut;
    if (step < 32) step = 32;

    tocolo_light_result res;
    while (hi > lo) {
        size_t raw = hi > step ? hi - step : 0;
        size_t cand = utf8_floor(buf, raw);
        if (cand < lo) cand = lo;
        if (cand >= hi) break;
        int st = tocolo_light_v3_estimate_valid_utf8(
            (int32_t)family, TOCOLO_LIGHT_FULL, buf + cand, cut - cand, &res);
        if (st != TOCOLO_LIGHT_OK)
            return PyErr_Format(PyExc_ValueError, "Invalid Tocolo Light arguments (%d)", st);
        if (res.tokens <= eff_overlap) {
            hi = cand;
            if (hi == lo) break;
            step = step <= (SIZE_MAX / 2) ? step * 2 : cut;
        } else {
            lo = utf8_ceil(buf, cut, cand + 1);
            break;
        }
    }
    while (lo < hi) {
        size_t raw_mid = lo + ((hi - lo) >> 1);
        size_t mid = utf8_floor(buf, raw_mid);
        if (mid < lo) mid = utf8_ceil(buf, cut, raw_mid);
        if (mid >= hi) break;
        int st = tocolo_light_v3_estimate_valid_utf8(
            (int32_t)family, TOCOLO_LIGHT_FULL, buf + mid, cut - mid, &res);
        if (st != TOCOLO_LIGHT_OK)
            return PyErr_Format(PyExc_ValueError, "Invalid Tocolo Light arguments (%d)", st);
        if (res.tokens <= eff_overlap) {
            hi = mid;
        } else {
            lo = utf8_ceil(buf, cut, mid + 1);
        }
    }
    size_t next_start = hi;
    if (next_start < cut && boundary != TOCOLO_LIGHT_SPLIT_CHAR) {
        uint8_t prev = buf[next_start - 1];
        if (prev >= 0x80) return PyLong_FromSsize_t(-(Py_ssize_t)next_start - 1);
        if (!is_ascii_ws(prev)) {
            size_t ws = next_start;
            while (ws < cut) {
                uint8_t c = buf[ws];
                if (c >= 0x80) return PyLong_FromSsize_t(-(Py_ssize_t)next_start - 1);
                if (is_ascii_ws(c)) break;
                ws++;
            }
            while (ws < cut) {
                uint8_t c = buf[ws];
                if (c >= 0x80) return PyLong_FromSsize_t(-(Py_ssize_t)next_start - 1);
                if (!is_ascii_ws(c)) break;
                ws++;
            }
            if (ws < cut) next_start = ws;
        }
    }
    if (next_start < min_step) next_start = min_step;
    return PyLong_FromSsize_t((Py_ssize_t)next_start);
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
    unsigned long long known = PyLong_AsUnsignedLongLong(args[2]);
    if (known == (unsigned long long)-1 && PyErr_Occurred()) return NULL;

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
        return PyErr_Format(PyExc_RuntimeError, "Corrupt fragment state");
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
        PyObject *tup = Py_BuildValue(
            "(KKK)", (unsigned long long)ranges[i].low,
            (unsigned long long)ranges[i].median,
            (unsigned long long)ranges[i].high);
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
            if (tile_n == BATCH_TILE) {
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
        PyObject *tup = Py_BuildValue(
            "(KKK)", (unsigned long long)rng.low,
            (unsigned long long)rng.median,
            (unsigned long long)rng.high);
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
