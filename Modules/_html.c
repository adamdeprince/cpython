/* _html — SIMD-accelerated implementation of html.escape().
 *
 * The pure-Python `html.escape(s, quote=True)` runs 5 sequential
 * `str.replace` calls (3 if quote=False), each of which walks the entire
 * string.  This module replaces that with a single SIMD-driven pass that
 * mirrors the json.dumps escape pattern:
 *
 *   1. Fast-path scan: if no chars need escaping, return input unchanged.
 *   2. Size pass: SIMD scan to find each escape, burst-count consecutive
 *      escapes inline to amortize scan-call overhead, accumulate the
 *      precise output size.
 *   3. Encode pass: SIMD scan + memcpy bulk-copy of each safe run +
 *      burst-emit of consecutive escapes inline.
 *
 * The SIMD kernels live in Python/simd/codec_*.c and dispatch through
 * `_Py_SIMD.html.escape_scan{,_ucs2,_ucs4}`.
 *
 * Only `type(s) is str` is accepted; the Python wrapper in
 * Lib/html/__init__.py routes subclasses (and anything else) to the
 * historical pure-Python implementation. */

#include "Python.h"
#include "pycore_simd.h"          // _Py_SIMD.html.escape_scan

#include <stdint.h>
#include <string.h>


/* Burst-emit predicate macros.  These must match the SIMD scan kernel's
 * predicate exactly — otherwise the burst loop can desync from the scan
 * and either skip an escape or loop forever. */
#define HTML_NEEDS_ESCAPE_NOQUOTE(c) \
    ((c) == '&' || (c) == '<' || (c) == '>')
#define HTML_NEEDS_ESCAPE_QUOTE(c) \
    (HTML_NEEDS_ESCAPE_NOQUOTE(c) || (c) == '"' || (c) == '\'')


/* Per-char output expansion (entity length including the leading '&'). */
static inline Py_ssize_t
html_escape_width(Py_UCS4 c)
{
    switch (c) {
        case '&':  return 5;  /* "&amp;"   */
        case '<':  return 4;  /* "&lt;"    */
        case '>':  return 4;  /* "&gt;"    */
        case '"':  return 6;  /* "&quot;"  */
        case '\'': return 6;  /* "&#x27;"  */
        default:   return 1;  /* unreachable on a true escape char */
    }
}


/* Emit the entity for `c` into out[chars..], advancing chars.
 * The HTML entities are all ASCII, so this works uniformly for any
 * ELEM_T width (UCS1/UCS2/UCS4). */
#define HTML_EMIT_ENTITY(out, chars, c) do { \
    switch (c) { \
    case '&': \
        out[chars++] = '&'; out[chars++] = 'a'; out[chars++] = 'm'; \
        out[chars++] = 'p'; out[chars++] = ';'; \
        break; \
    case '<': \
        out[chars++] = '&'; out[chars++] = 'l'; out[chars++] = 't'; \
        out[chars++] = ';'; \
        break; \
    case '>': \
        out[chars++] = '&'; out[chars++] = 'g'; out[chars++] = 't'; \
        out[chars++] = ';'; \
        break; \
    case '"': \
        out[chars++] = '&'; out[chars++] = 'q'; out[chars++] = 'u'; \
        out[chars++] = 'o'; out[chars++] = 't'; out[chars++] = ';'; \
        break; \
    case '\'': \
        out[chars++] = '&'; out[chars++] = '#'; out[chars++] = 'x'; \
        out[chars++] = '2'; out[chars++] = '7'; out[chars++] = ';'; \
        break; \
    } \
} while (0)


static PyObject *
html_escape_impl(PyObject *s, int quote)
{
    /* The Python wrapper guarantees type(s) is str; check defensively. */
    if (!PyUnicode_CheckExact(s)) {
        PyErr_Format(PyExc_TypeError,
                     "_html.escape() requires str, got %.200s",
                     Py_TYPE(s)->tp_name);
        return NULL;
    }

    Py_ssize_t input_chars = PyUnicode_GET_LENGTH(s);
    const void *input = PyUnicode_DATA(s);
    int kind = PyUnicode_KIND(s);
    Py_UCS4 maxchar = PyUnicode_MAX_CHAR_VALUE(s);
    PyObject *rval;
    Py_ssize_t output_size;

    /* SIMD fast path: if no chars in the input need escaping, return
     * the input unchanged.  str is immutable, so returning a new ref
     * to the same object is safe and matches str.replace's "0 matches"
     * behavior (which returns Py_NewRef(self) for exact str). */
    {
        Py_ssize_t scan;
        if (kind == PyUnicode_1BYTE_KIND) {
            scan = _Py_SIMD.html.escape_scan(
                (const uint8_t *)input, input_chars, quote);
        }
        else if (kind == PyUnicode_2BYTE_KIND) {
            scan = _Py_SIMD.html.escape_scan_ucs2(
                (const uint16_t *)input, input_chars, quote);
        }
        else {
            scan = _Py_SIMD.html.escape_scan_ucs4(
                (const uint32_t *)input, input_chars, quote);
        }
        if (scan == input_chars) {
            return Py_NewRef(s);
        }
    }

    /* SIMD size pass: scan, accumulate safe run + entity width, repeat.
     * Burst-count consecutive escapes inline (matches the SIMD scan's
     * predicate, see comment on HTML_NEEDS_ESCAPE_* above). */
#define HTML_SIZE_PASS(ELEM_T, SCAN_FN, NEEDS_ESCAPE) do { \
        const ELEM_T *p = (const ELEM_T *)input; \
        Py_ssize_t off = 0; \
        while (off < input_chars) { \
            Py_ssize_t next = SCAN_FN(p + off, input_chars - off, quote); \
            if (output_size > PY_SSIZE_T_MAX - next) goto size_overflow; \
            output_size += next; \
            off += next; \
            while (off < input_chars && NEEDS_ESCAPE(p[off])) { \
                Py_ssize_t d = html_escape_width((Py_UCS4)p[off]); \
                if (output_size > PY_SSIZE_T_MAX - d) goto size_overflow; \
                output_size += d; \
                off++; \
            } \
        } \
    } while (0)

    output_size = 0;
    if (quote) {
        if (kind == PyUnicode_1BYTE_KIND) {
            HTML_SIZE_PASS(uint8_t, _Py_SIMD.html.escape_scan,
                           HTML_NEEDS_ESCAPE_QUOTE);
        }
        else if (kind == PyUnicode_2BYTE_KIND) {
            HTML_SIZE_PASS(uint16_t, _Py_SIMD.html.escape_scan_ucs2,
                           HTML_NEEDS_ESCAPE_QUOTE);
        }
        else {
            HTML_SIZE_PASS(uint32_t, _Py_SIMD.html.escape_scan_ucs4,
                           HTML_NEEDS_ESCAPE_QUOTE);
        }
    }
    else {
        if (kind == PyUnicode_1BYTE_KIND) {
            HTML_SIZE_PASS(uint8_t, _Py_SIMD.html.escape_scan,
                           HTML_NEEDS_ESCAPE_NOQUOTE);
        }
        else if (kind == PyUnicode_2BYTE_KIND) {
            HTML_SIZE_PASS(uint16_t, _Py_SIMD.html.escape_scan_ucs2,
                           HTML_NEEDS_ESCAPE_NOQUOTE);
        }
        else {
            HTML_SIZE_PASS(uint32_t, _Py_SIMD.html.escape_scan_ucs4,
                           HTML_NEEDS_ESCAPE_NOQUOTE);
        }
    }
#undef HTML_SIZE_PASS

    /* Output kind matches input kind (all entities are ASCII, and the
     * bulk copy preserves the input range). */
    rval = PyUnicode_New(output_size, maxchar);
    if (rval == NULL) {
        return NULL;
    }
    assert(PyUnicode_KIND(rval) == kind);

    /* SIMD encode pass: same shape as size, with memcpy + entity emit. */
#define HTML_ENCODE_PASS(ELEM_T, SCAN_FN, NEEDS_ESCAPE) do { \
        const ELEM_T *p = (const ELEM_T *)input; \
        ELEM_T *out = (ELEM_T *)PyUnicode_DATA(rval); \
        Py_ssize_t chars = 0; \
        Py_ssize_t off = 0; \
        while (off < input_chars) { \
            Py_ssize_t next = SCAN_FN(p + off, input_chars - off, quote); \
            if (next > 0) { \
                memcpy(out + chars, p + off, \
                       (size_t)next * sizeof(ELEM_T)); \
                chars += next; \
                off += next; \
            } \
            while (off < input_chars && NEEDS_ESCAPE(p[off])) { \
                ELEM_T c = p[off]; \
                HTML_EMIT_ENTITY(out, chars, c); \
                off++; \
            } \
        } \
        assert(chars == output_size); \
    } while (0)

    if (quote) {
        if (kind == PyUnicode_1BYTE_KIND) {
            HTML_ENCODE_PASS(uint8_t, _Py_SIMD.html.escape_scan,
                             HTML_NEEDS_ESCAPE_QUOTE);
        }
        else if (kind == PyUnicode_2BYTE_KIND) {
            HTML_ENCODE_PASS(uint16_t, _Py_SIMD.html.escape_scan_ucs2,
                             HTML_NEEDS_ESCAPE_QUOTE);
        }
        else {
            HTML_ENCODE_PASS(uint32_t, _Py_SIMD.html.escape_scan_ucs4,
                             HTML_NEEDS_ESCAPE_QUOTE);
        }
    }
    else {
        if (kind == PyUnicode_1BYTE_KIND) {
            HTML_ENCODE_PASS(uint8_t, _Py_SIMD.html.escape_scan,
                             HTML_NEEDS_ESCAPE_NOQUOTE);
        }
        else if (kind == PyUnicode_2BYTE_KIND) {
            HTML_ENCODE_PASS(uint16_t, _Py_SIMD.html.escape_scan_ucs2,
                             HTML_NEEDS_ESCAPE_NOQUOTE);
        }
        else {
            HTML_ENCODE_PASS(uint32_t, _Py_SIMD.html.escape_scan_ucs4,
                             HTML_NEEDS_ESCAPE_NOQUOTE);
        }
    }
#undef HTML_ENCODE_PASS

#ifdef Py_DEBUG
    assert(_PyUnicode_CheckConsistency(rval, 1));
#endif
    return rval;

size_overflow:
    PyErr_SetString(PyExc_OverflowError, "string is too long to escape");
    return NULL;
}


static PyObject *
py_html_escape(PyObject *self, PyObject *const *args, Py_ssize_t nargs,
               PyObject *kwnames)
{
    /* escape(s, quote=True) */
    static const char * const kw_names[] = {"s", "quote", NULL};
    PyObject *s;
    int quote = 1;

    if (nargs < 1 || nargs > 2) {
        PyErr_Format(PyExc_TypeError,
                     "escape() takes 1 or 2 positional arguments, got %zd",
                     nargs);
        return NULL;
    }
    s = args[0];
    if (nargs == 2) {
        quote = PyObject_IsTrue(args[1]);
        if (quote < 0) return NULL;
    }
    if (kwnames != NULL) {
        Py_ssize_t nkw = PyTuple_GET_SIZE(kwnames);
        for (Py_ssize_t i = 0; i < nkw; i++) {
            PyObject *key = PyTuple_GET_ITEM(kwnames, i);
            if (PyUnicode_CompareWithASCIIString(key, "quote") == 0) {
                quote = PyObject_IsTrue(args[nargs + i]);
                if (quote < 0) return NULL;
            }
            else {
                PyErr_Format(PyExc_TypeError,
                             "escape() got unexpected keyword '%U'", key);
                return NULL;
            }
        }
    }
    (void)kw_names;  /* future: switch to _PyArg_ParseStackAndKeywords */

    return html_escape_impl(s, quote);
}


PyDoc_STRVAR(escape_doc,
"escape($module, s, quote=True, /)\n"
"--\n"
"\n"
"Replace special characters \"&\", \"<\" and \">\" with HTML-safe entity\n"
"references.  If quote is true (the default), the \"\\\"\" and \"\\'\"\n"
"characters are also escaped.\n"
"\n"
"This is the SIMD-accelerated implementation backing html.escape().\n"
"Only accepts exact str (no subclasses); the Python wrapper in\n"
"html/__init__.py routes everything else through the historical\n"
"pure-Python implementation.");


static PyMethodDef html_methods[] = {
    {"escape", (PyCFunction)(void(*)(void))py_html_escape,
        METH_FASTCALL | METH_KEYWORDS, escape_doc},
    {NULL, NULL, 0, NULL},
};


PyDoc_STRVAR(module_doc, "SIMD-accelerated html.escape().");


static PyModuleDef_Slot _html_slots[] = {
    {Py_mod_multiple_interpreters, Py_MOD_PER_INTERPRETER_GIL_SUPPORTED},
    {Py_mod_gil, Py_MOD_GIL_NOT_USED},
    {0, NULL},
};


static struct PyModuleDef htmlmodule = {
    .m_base = PyModuleDef_HEAD_INIT,
    .m_name = "_html",
    .m_doc = module_doc,
    .m_methods = html_methods,
    .m_slots = _html_slots,
};


PyMODINIT_FUNC
PyInit__html(void)
{
    return PyModuleDef_Init(&htmlmodule);
}
