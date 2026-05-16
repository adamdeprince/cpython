/* _urllib_parse — SIMD-accelerated quote/unquote.
 *
 * Replaces the pure-Python implementations of:
 *   - urllib.parse.quote_from_bytes(bs, safe)
 *   - urllib.parse.unquote_to_bytes(string)
 *
 * For quote: a SIMD scan using the classic two-vpshufb bitmap classifier
 * jumps to the first byte outside the safe set, the safe prefix is
 * bulk-copied unchanged into the output, then the unsafe byte is
 * emitted as %XX.  Repeated until end of input.  The 32-byte bitmap is
 * derived from the safe set passed by the caller (the Python wrapper
 * caches it per-safe-set).
 *
 * For unquote: pure C with libc memchr for the '%' scan (glibc memchr
 * is already SIMD-tuned on x86_64).  The win comes from doing all the
 * per-chunk work in C rather than via Python's bytes.split + dict
 * lookups in _unquote_impl. */

#include "Python.h"
#include "pycore_simd.h"          // _Py_SIMD.url.quote_scan_bitmap

#include <stdint.h>
#include <string.h>


/* ------------------------------------------------------------------ *
 *                              QUOTE                                 *
 * ------------------------------------------------------------------ */

/* Upper-case hex digits (RFC 3986 §2.1 requires upper-case). */
static const char hex_digits[16] = "0123456789ABCDEF";


/* Pessimistic upper bound for quoted output length: every input byte
 * could become "%XX" = 3 chars. */
static inline int
quote_output_bound(Py_ssize_t in_len, Py_ssize_t *out_max)
{
    if (in_len > PY_SSIZE_T_MAX / 3) {
        PyErr_SetString(PyExc_OverflowError,
                        "input too large to URL-quote");
        return -1;
    }
    *out_max = in_len * 3;
    return 0;
}


static PyObject *
quote_from_bytes_impl(const uint8_t *bs, Py_ssize_t n,
                      const uint8_t *bitmap_lo, const uint8_t *bitmap_hi)
{
    if (n == 0) {
        return PyUnicode_FromStringAndSize("", 0);
    }

    /* SIMD fast path: scan once.  If the whole input is safe, the
     * output equals the input as an ASCII string. */
    Py_ssize_t first_unsafe = _Py_SIMD.url.quote_scan_bitmap(
        bs, n, bitmap_lo, bitmap_hi);
    if (first_unsafe == n) {
        /* All safe — every byte is < 0x80, so we can build a UCS1
         * PyUnicode by direct copy. */
        return PyUnicode_DecodeASCII((const char *)bs, n, "strict");
    }

    /* General path: alternate SIMD scan + bulk-copy + emit %XX. */
    Py_ssize_t out_max;
    if (quote_output_bound(n, &out_max) < 0) {
        return NULL;
    }
    PyObject *out = PyUnicode_New(out_max, 127);
    if (out == NULL) return NULL;
    Py_UCS1 *dst = PyUnicode_1BYTE_DATA(out);
    Py_ssize_t out_len = 0;
    Py_ssize_t pos = 0;
    /* Use the scan result we already have for the first iteration. */
    Py_ssize_t next = first_unsafe;
    for (;;) {
        if (next > 0) {
            memcpy(dst + out_len, bs + pos, (size_t)next);
            out_len += next;
            pos += next;
        }
        if (pos >= n) break;
        /* Burst-emit consecutive unsafe bytes inline before re-calling
         * the scan, matching the pattern from json.dumps escape. */
        do {
            uint8_t b = bs[pos];
            dst[out_len++] = '%';
            dst[out_len++] = (Py_UCS1)hex_digits[b >> 4];
            dst[out_len++] = (Py_UCS1)hex_digits[b & 0x0F];
            pos++;
        } while (pos < n &&
                 (bitmap_lo[bs[pos] & 0x0F] & bitmap_hi[bs[pos] >> 4]) == 0);
        if (pos >= n) break;
        next = _Py_SIMD.url.quote_scan_bitmap(
            bs + pos, n - pos, bitmap_lo, bitmap_hi);
    }

    /* Resize down to actual length.  PyUnicode_New gave us a UCS1
     * buffer sized for the worst case; out_len is the real size. */
    if (out_len != out_max) {
        PyObject *resized = PyUnicode_New(out_len, 127);
        if (resized == NULL) {
            Py_DECREF(out);
            return NULL;
        }
        memcpy(PyUnicode_1BYTE_DATA(resized), dst, (size_t)out_len);
        Py_DECREF(out);
        out = resized;
    }
#ifdef Py_DEBUG
    assert(_PyUnicode_CheckConsistency(out, 1));
#endif
    return out;
}


/* py_quote_from_bytes(bs, bitmap_lo, bitmap_hi)
 *
 * bs:         bytes or bytearray, the input to quote.
 * bitmap_lo:  16-byte bytes, the lo-nibble vpshufb table.
 * bitmap_hi:  16-byte bytes, the hi-nibble vpshufb table.
 *
 * The Python wrapper builds the bitmaps from the safe set (cached) and
 * passes them in.  This module doesn't know about the safe set itself —
 * it just consumes the precomputed classifier tables. */
static PyObject *
py_quote_from_bytes(PyObject *self, PyObject *const *args, Py_ssize_t nargs)
{
    if (nargs != 3) {
        PyErr_Format(PyExc_TypeError,
                     "quote_from_bytes() takes 3 arguments, got %zd",
                     nargs);
        return NULL;
    }

    Py_buffer bs_buf, lo_buf, hi_buf;
    if (PyObject_GetBuffer(args[0], &bs_buf, PyBUF_SIMPLE) < 0) {
        return NULL;
    }
    if (PyObject_GetBuffer(args[1], &lo_buf, PyBUF_SIMPLE) < 0) {
        PyBuffer_Release(&bs_buf);
        return NULL;
    }
    if (PyObject_GetBuffer(args[2], &hi_buf, PyBUF_SIMPLE) < 0) {
        PyBuffer_Release(&bs_buf);
        PyBuffer_Release(&lo_buf);
        return NULL;
    }
    if (lo_buf.len != 16 || hi_buf.len != 16) {
        PyErr_SetString(PyExc_ValueError,
                        "bitmap_lo and bitmap_hi must be 16 bytes each");
        PyBuffer_Release(&bs_buf);
        PyBuffer_Release(&lo_buf);
        PyBuffer_Release(&hi_buf);
        return NULL;
    }

    PyObject *result = quote_from_bytes_impl(
        (const uint8_t *)bs_buf.buf, bs_buf.len,
        (const uint8_t *)lo_buf.buf, (const uint8_t *)hi_buf.buf);

    PyBuffer_Release(&bs_buf);
    PyBuffer_Release(&lo_buf);
    PyBuffer_Release(&hi_buf);
    return result;
}


/* ------------------------------------------------------------------ *
 *                            UNQUOTE                                 *
 * ------------------------------------------------------------------ */

/* Decode a single hex digit.  Returns 0..15 on success, -1 on failure. */
static inline int
hex_value(uint8_t c)
{
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}


static PyObject *
unquote_to_bytes_impl(const uint8_t *src, Py_ssize_t n)
{
    if (n == 0) return PyBytes_FromStringAndSize("", 0);

    /* libc memchr is well-tuned (SIMD via glibc on x86_64); use it for
     * the '%' scan.  No SIMD dispatch needed here. */
    const uint8_t *first_pct = memchr(src, '%', (size_t)n);
    if (first_pct == NULL) {
        /* No %-escapes — return the input as-is (a copy in a new bytes
         * object, matching the existing semantics). */
        return PyBytes_FromStringAndSize((const char *)src, n);
    }

    /* Output is at most as large as input (each %XX consumes 3 bytes
     * and emits 1; non-% bytes pass through 1:1).  Allocate worst-case
     * and trim later. */
    PyObject *out = PyBytes_FromStringAndSize(NULL, n);
    if (out == NULL) return NULL;
    uint8_t *dst = (uint8_t *)PyBytes_AS_STRING(out);

    Py_ssize_t out_len = first_pct - src;
    memcpy(dst, src, (size_t)out_len);
    Py_ssize_t pos = out_len;

    while (pos < n) {
        if (src[pos] == '%' && pos + 2 < n) {
            int hi = hex_value(src[pos + 1]);
            int lo = hex_value(src[pos + 2]);
            if (hi >= 0 && lo >= 0) {
                dst[out_len++] = (uint8_t)((hi << 4) | lo);
                pos += 3;
                continue;
            }
        }
        /* Not a valid %XX: pass through as-is (matches the existing
         * fallback in _unquote_impl which appends b'%' + remainder). */
        dst[out_len++] = src[pos++];
        /* After a non-%-escape byte, scan ahead to the next '%' to
         * bulk-copy the safe run. */
        const uint8_t *p = memchr(src + pos, '%', (size_t)(n - pos));
        Py_ssize_t safe_len = p ? (p - (src + pos)) : (n - pos);
        if (safe_len > 0) {
            memcpy(dst + out_len, src + pos, (size_t)safe_len);
            out_len += safe_len;
            pos += safe_len;
        }
    }

    /* Trim if shorter than allocated. */
    if (out_len != n) {
        if (_PyBytes_Resize(&out, out_len) < 0) {
            return NULL;
        }
    }
    return out;
}


static PyObject *
py_unquote_to_bytes(PyObject *self, PyObject *arg)
{
    Py_buffer buf;
    if (PyObject_GetBuffer(arg, &buf, PyBUF_SIMPLE) < 0) {
        return NULL;
    }
    PyObject *result = unquote_to_bytes_impl((const uint8_t *)buf.buf,
                                              buf.len);
    PyBuffer_Release(&buf);
    return result;
}


/* ------------------------------------------------------------------ *
 *                            BITMAP BUILD                            *
 * ------------------------------------------------------------------ */

/* Build the 16-byte vpshufb bitmap_lo / bitmap_hi tables from a
 * 256-bit byte-classification bitmap.  Implemented in C so the Python
 * wrapper can build classifier tables for any safe set without doing
 * the bit-fiddling at Python speed.
 *
 * Input:  bytes-like of 32 bytes (256-bit bitmap, bit i = 1 if byte i
 *         is safe).
 * Output: a tuple (bitmap_lo, bitmap_hi) of two 16-byte bytes objects. */
static PyObject *
py_build_classifier(PyObject *self, PyObject *arg)
{
    Py_buffer buf;
    if (PyObject_GetBuffer(arg, &buf, PyBUF_SIMPLE) < 0) {
        return NULL;
    }
    if (buf.len != 32) {
        PyErr_SetString(PyExc_ValueError,
                        "safe bitmap must be 32 bytes");
        PyBuffer_Release(&buf);
        return NULL;
    }
    const uint8_t *bitmap = (const uint8_t *)buf.buf;

    uint8_t lo_tab[16] = {0};
    uint8_t hi_tab[16] = {0};

    /* hi_tab[hi] = (1 << hi) for hi in [0, 7]; 0 for [8, 15] so any byte
     * with the high bit set classifies as unsafe. */
    for (int hi = 0; hi < 8; hi++) {
        hi_tab[hi] = (uint8_t)(1u << hi);
    }
    /* lo_tab[lo] = bit-mask of hi-nibbles that produce a safe byte
     * when combined with this lo-nibble. */
    for (int b = 0; b < 256; b++) {
        if ((bitmap[b >> 3] >> (b & 7)) & 1) {
            int hi = b >> 4, lo = b & 0x0F;
            if (hi < 8) {
                lo_tab[lo] |= (uint8_t)(1u << hi);
            }
        }
    }
    PyBuffer_Release(&buf);

    PyObject *lo_bytes = PyBytes_FromStringAndSize((const char *)lo_tab, 16);
    if (lo_bytes == NULL) return NULL;
    PyObject *hi_bytes = PyBytes_FromStringAndSize((const char *)hi_tab, 16);
    if (hi_bytes == NULL) {
        Py_DECREF(lo_bytes);
        return NULL;
    }
    PyObject *tup = PyTuple_Pack(2, lo_bytes, hi_bytes);
    Py_DECREF(lo_bytes);
    Py_DECREF(hi_bytes);
    return tup;
}


/* ------------------------------------------------------------------ */

PyDoc_STRVAR(quote_doc,
"quote_from_bytes($module, bs, bitmap_lo, bitmap_hi, /)\n"
"--\n"
"\n"
"SIMD-accelerated URL-quote implementation backing\n"
"urllib.parse.quote_from_bytes.  Caller must precompute the 16-byte\n"
"vpshufb bitmap_lo and bitmap_hi tables via build_classifier().");

PyDoc_STRVAR(unquote_doc,
"unquote_to_bytes($module, string, /)\n"
"--\n"
"\n"
"SIMD-accelerated URL-unquote implementation backing\n"
"urllib.parse.unquote_to_bytes.");

PyDoc_STRVAR(build_classifier_doc,
"build_classifier($module, safe_bitmap, /)\n"
"--\n"
"\n"
"Given a 32-byte (256-bit) safe-byte bitmap, return a (bitmap_lo,\n"
"bitmap_hi) tuple of two 16-byte tables for the vpshufb classifier.");


static PyMethodDef methods[] = {
    {"quote_from_bytes", (PyCFunction)(void(*)(void))py_quote_from_bytes,
        METH_FASTCALL, quote_doc},
    {"unquote_to_bytes", py_unquote_to_bytes, METH_O, unquote_doc},
    {"build_classifier", py_build_classifier, METH_O, build_classifier_doc},
    {NULL, NULL, 0, NULL},
};


PyDoc_STRVAR(module_doc, "SIMD-accelerated urllib.parse.quote/unquote.");


static PyModuleDef_Slot slots[] = {
    {Py_mod_multiple_interpreters, Py_MOD_PER_INTERPRETER_GIL_SUPPORTED},
    {Py_mod_gil, Py_MOD_GIL_NOT_USED},
    {0, NULL},
};


static struct PyModuleDef moduledef = {
    .m_base = PyModuleDef_HEAD_INIT,
    .m_name = "_urllib_parse",
    .m_doc = module_doc,
    .m_methods = methods,
    .m_slots = slots,
};


PyMODINIT_FUNC
PyInit__urllib_parse(void)
{
    return PyModuleDef_Init(&moduledef);
}
