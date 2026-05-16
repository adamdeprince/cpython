/* Generic (portable scalar) hex / base64 codec kernels.
 *
 * Matches the historical implementations in Python/pystrhex.c and
 * Modules/binascii.c byte-for-byte, so it serves both as the always-
 * available fallback and the correctness reference for the SIMD
 * backends. */

#include "Python.h"
#include "pycore_simd.h"

#include <stdint.h>


/* ------------------------------------------------------------------ */
/*  Hex                                                               */
/* ------------------------------------------------------------------ */

/* Reuses Py_hexdigits ("0123456789abcdef") from pyport.h via Python.h. */

void
_PySimd_hex_encode_generic(const uint8_t *src, Py_ssize_t n, uint8_t *dst)
{
    for (Py_ssize_t i = 0; i < n; i++) {
        uint8_t c = src[i];
        dst[2*i]     = (uint8_t)Py_hexdigits[c >> 4];
        dst[2*i + 1] = (uint8_t)Py_hexdigits[c & 0x0f];
    }
}


/* Branch-free hex-char → nibble.  Returns 0..15 for valid chars,
 * 0xff for anything else.  Same property table as
 * `_PyLong_DigitValue` for the hex range, just inlined here so the
 * kernel doesn't pull in the longobject internals. */
static inline uint8_t
hex_char_value(uint8_t c)
{
    if (c >= '0' && c <= '9') return (uint8_t)(c - '0');
    if (c >= 'a' && c <= 'f') return (uint8_t)(c - 'a' + 10);
    if (c >= 'A' && c <= 'F') return (uint8_t)(c - 'A' + 10);
    return 0xff;
}


Py_ssize_t
_PySimd_hex_decode_generic(const uint8_t *src, Py_ssize_t n, uint8_t *dst)
{
    /* Caller guarantees n is even. */
    for (Py_ssize_t i = 0; i < n; i += 2) {
        uint8_t hi = hex_char_value(src[i]);
        uint8_t lo = hex_char_value(src[i + 1]);
        if ((hi | lo) & 0x80) {
            /* hi or lo is 0xff -> non-hex digit. */
            return (hi == 0xff) ? i : (i + 1);
        }
        dst[i / 2] = (uint8_t)((hi << 4) | lo);
    }
    return -1;
}


/* ------------------------------------------------------------------ */
/*  Base64                                                            */
/* ------------------------------------------------------------------ */

/* Sized 65 to silence -Wunterminated-string-initialization (we only
 * index 0..63, the trailing NUL is unused). */
static const char b64_alphabet[] =
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";


Py_ssize_t
_PySimd_b64_encode_generic(const uint8_t *src, Py_ssize_t n, uint8_t *dst)
{
    /* Process complete 3-byte groups only.  Caller handles the
     * up-to-2-byte tail (with padding) scalar. */
    Py_ssize_t groups = n / 3;
    for (Py_ssize_t g = 0; g < groups; g++) {
        uint32_t v = ((uint32_t)src[3*g]     << 16)
                   | ((uint32_t)src[3*g + 1] << 8)
                   | ((uint32_t)src[3*g + 2]);
        dst[4*g + 0] = (uint8_t)b64_alphabet[(v >> 18) & 0x3f];
        dst[4*g + 1] = (uint8_t)b64_alphabet[(v >> 12) & 0x3f];
        dst[4*g + 2] = (uint8_t)b64_alphabet[(v >>  6) & 0x3f];
        dst[4*g + 3] = (uint8_t)b64_alphabet[(v      ) & 0x3f];
    }
    return groups;
}


/* Base64 char → 6-bit sextet, or 0xff for invalid.
 *
 * '+' = 62, '/' = 63, 'A'-'Z' = 0-25, 'a'-'z' = 26-51, '0'-'9' = 52-61.
 * Everything else (including '=' padding and whitespace) is invalid here;
 * the caller's scalar fallback handles those. */
static inline uint8_t
b64_char_value(uint8_t c)
{
    if (c >= 'A' && c <= 'Z') return (uint8_t)(c - 'A');
    if (c >= 'a' && c <= 'z') return (uint8_t)(c - 'a' + 26);
    if (c >= '0' && c <= '9') return (uint8_t)(c - '0' + 52);
    if (c == '+') return 62;
    if (c == '/') return 63;
    return 0xff;
}


/* ------------------------------------------------------------------ */
/*  bytes.translate                                                    */
/* ------------------------------------------------------------------ */

int
_PySimd_bytes_translate_generic(const uint8_t *src, Py_ssize_t n,
                                const uint8_t *table, uint8_t *dst)
{
    int changed = 0;
    for (Py_ssize_t i = 0; i < n; i++) {
        uint8_t b = src[i];
        uint8_t t = table[b];
        dst[i] = t;
        if (t != b) {
            changed = 1;
        }
    }
    return changed;
}

Py_ssize_t
_PySimd_bytes_translate_delete_generic(const uint8_t *src, Py_ssize_t n,
                                       const uint8_t *table,
                                       const uint8_t *keep_mask,
                                       uint8_t *dst)
{
    Py_ssize_t out = 0;
    for (Py_ssize_t i = 0; i < n; i++) {
        uint8_t b = src[i];
        if (keep_mask[b]) {
            dst[out++] = table[b];
        }
    }
    return out;
}

void
_PySimd_bytes_lower_generic(const uint8_t *src, Py_ssize_t n, uint8_t *dst)
{
    for (Py_ssize_t i = 0; i < n; i++) {
        uint8_t b = src[i];
        /* Bytes in [A, Z] → add 0x20.  Branchless via the standard trick:
         * is_upper = ((unsigned)(b - 'A') < 26).  Convert to 0x20/0x00. */
        uint8_t off = (uint8_t)(b - 'A');
        uint8_t add = (off < 26) ? 0x20 : 0;
        dst[i] = (uint8_t)(b ^ add);
    }
}

void
_PySimd_bytes_upper_generic(const uint8_t *src, Py_ssize_t n, uint8_t *dst)
{
    for (Py_ssize_t i = 0; i < n; i++) {
        uint8_t b = src[i];
        uint8_t off = (uint8_t)(b - 'a');
        uint8_t add = (off < 26) ? 0x20 : 0;
        dst[i] = (uint8_t)(b ^ add);
    }
}

/* JSON inner-loop scan: find first `"`, `\`, or (if strict) control byte. */
Py_ssize_t
_PySimd_json_scan_string_generic(const uint8_t *src, Py_ssize_t n, int strict)
{
    for (Py_ssize_t i = 0; i < n; i++) {
        uint8_t b = src[i];
        if (b == '"' || b == '\\') return i;
        if (strict && b < 0x20) return i;
    }
    return n;
}

Py_ssize_t
_PySimd_json_scan_string_ucs2_generic(const uint16_t *src, Py_ssize_t n,
                                      int strict)
{
    for (Py_ssize_t i = 0; i < n; i++) {
        uint16_t c = src[i];
        if (c == '"' || c == '\\') return i;
        if (strict && c < 0x20) return i;
    }
    return n;
}

Py_ssize_t
_PySimd_json_scan_string_ucs4_generic(const uint32_t *src, Py_ssize_t n,
                                      int strict)
{
    for (Py_ssize_t i = 0; i < n; i++) {
        uint32_t c = src[i];
        if (c == '"' || c == '\\') return i;
        if (strict && c < 0x20) return i;
    }
    return n;
}

/* json.dumps escape scan under ensure_ascii=True: find first char needing
 * escape ("\\", '"', c < 0x20, or c > 0x7E (non-ASCII)). */
Py_ssize_t
_PySimd_json_escape_scan_ascii_generic(const uint8_t *src, Py_ssize_t n)
{
    for (Py_ssize_t i = 0; i < n; i++) {
        uint8_t c = src[i];
        if (c < 0x20 || c > 0x7E || c == '"' || c == '\\') return i;
    }
    return n;
}

Py_ssize_t
_PySimd_json_escape_scan_ascii_ucs2_generic(const uint16_t *src, Py_ssize_t n)
{
    for (Py_ssize_t i = 0; i < n; i++) {
        uint16_t c = src[i];
        if (c < 0x20 || c > 0x7E || c == '"' || c == '\\') return i;
    }
    return n;
}

Py_ssize_t
_PySimd_json_escape_scan_ascii_ucs4_generic(const uint32_t *src, Py_ssize_t n)
{
    for (Py_ssize_t i = 0; i < n; i++) {
        uint32_t c = src[i];
        if (c < 0x20 || c > 0x7E || c == '"' || c == '\\') return i;
    }
    return n;
}

/* html.escape scan: find first char in `&`, `<`, `>` (always) plus
 * `"` and `'` when quote != 0. */
Py_ssize_t
_PySimd_html_escape_scan_generic(const uint8_t *src, Py_ssize_t n, int quote)
{
    for (Py_ssize_t i = 0; i < n; i++) {
        uint8_t c = src[i];
        if (c == '&' || c == '<' || c == '>') return i;
        if (quote && (c == '"' || c == '\'')) return i;
    }
    return n;
}

Py_ssize_t
_PySimd_html_escape_scan_ucs2_generic(const uint16_t *src, Py_ssize_t n,
                                      int quote)
{
    for (Py_ssize_t i = 0; i < n; i++) {
        uint16_t c = src[i];
        if (c == '&' || c == '<' || c == '>') return i;
        if (quote && (c == '"' || c == '\'')) return i;
    }
    return n;
}

Py_ssize_t
_PySimd_html_escape_scan_ucs4_generic(const uint32_t *src, Py_ssize_t n,
                                      int quote)
{
    for (Py_ssize_t i = 0; i < n; i++) {
        uint32_t c = src[i];
        if (c == '&' || c == '<' || c == '>') return i;
        if (quote && (c == '"' || c == '\'')) return i;
    }
    return n;
}



Py_ssize_t
_PySimd_b64_decode_generic(const uint8_t *src, Py_ssize_t n, uint8_t *dst)
{
    /* Process complete 4-char groups, no padding, no whitespace.
     * Returns the number of bytes written, or -1 if any char is
     * non-base64 — caller falls back to the strict-mode scalar path
     * for any input we reject. */
    Py_ssize_t groups = n / 4;
    for (Py_ssize_t g = 0; g < groups; g++) {
        uint8_t a = b64_char_value(src[4*g]);
        uint8_t b = b64_char_value(src[4*g + 1]);
        uint8_t c = b64_char_value(src[4*g + 2]);
        uint8_t d = b64_char_value(src[4*g + 3]);
        if ((a | b | c | d) & 0x80) {
            return -1;
        }
        dst[3*g + 0] = (uint8_t)((a << 2) | (b >> 4));
        dst[3*g + 1] = (uint8_t)((b << 4) | (c >> 2));
        dst[3*g + 2] = (uint8_t)((c << 6) | d);
    }
    return 3 * groups;
}


/* ------------------------------------------------------------------ */
/*  CSV field scans                                                   */
/* ------------------------------------------------------------------ */

Py_ssize_t
_PySimd_csv_field_scan_generic(const uint8_t *src, Py_ssize_t n,
                                uint8_t delim, uint8_t escape, int has_escape)
{
    for (Py_ssize_t i = 0; i < n; i++) {
        uint8_t c = src[i];
        if (c == delim || c == '\n' || c == '\r') return i;
        if (has_escape && c == escape) return i;
    }
    return n;
}

Py_ssize_t
_PySimd_csv_field_scan_ucs2_generic(const uint16_t *src, Py_ssize_t n,
                                     uint16_t delim, uint16_t escape,
                                     int has_escape)
{
    for (Py_ssize_t i = 0; i < n; i++) {
        uint16_t c = src[i];
        if (c == delim || c == '\n' || c == '\r') return i;
        if (has_escape && c == escape) return i;
    }
    return n;
}

Py_ssize_t
_PySimd_csv_field_scan_ucs4_generic(const uint32_t *src, Py_ssize_t n,
                                     uint32_t delim, uint32_t escape,
                                     int has_escape)
{
    for (Py_ssize_t i = 0; i < n; i++) {
        uint32_t c = src[i];
        if (c == delim || c == '\n' || c == '\r') return i;
        if (has_escape && c == escape) return i;
    }
    return n;
}

Py_ssize_t
_PySimd_csv_quoted_field_scan_generic(const uint8_t *src, Py_ssize_t n,
                                       uint8_t quote, uint8_t escape,
                                       int has_escape)
{
    for (Py_ssize_t i = 0; i < n; i++) {
        uint8_t c = src[i];
        if (c == quote) return i;
        if (has_escape && c == escape) return i;
    }
    return n;
}

Py_ssize_t
_PySimd_csv_quoted_field_scan_ucs2_generic(const uint16_t *src, Py_ssize_t n,
                                            uint16_t quote, uint16_t escape,
                                            int has_escape)
{
    for (Py_ssize_t i = 0; i < n; i++) {
        uint16_t c = src[i];
        if (c == quote) return i;
        if (has_escape && c == escape) return i;
    }
    return n;
}

Py_ssize_t
_PySimd_csv_quoted_field_scan_ucs4_generic(const uint32_t *src, Py_ssize_t n,
                                            uint32_t quote, uint32_t escape,
                                            int has_escape)
{
    for (Py_ssize_t i = 0; i < n; i++) {
        uint32_t c = src[i];
        if (c == quote) return i;
        if (has_escape && c == escape) return i;
    }
    return n;
}


/* ------------------------------------------------------------------ */
/*  URL quote scan: bitmap classifier                                 */
/* ------------------------------------------------------------------ */

Py_ssize_t
_PySimd_url_quote_scan_bitmap_generic(const uint8_t *src, Py_ssize_t n,
                                       const uint8_t *bitmap_lo,
                                       const uint8_t *bitmap_hi)
{
    /* byte b is safe iff (bitmap_lo[b & 0xF] & bitmap_hi[b >> 4]) != 0 */
    for (Py_ssize_t i = 0; i < n; i++) {
        uint8_t b = src[i];
        if ((bitmap_lo[b & 0x0F] & bitmap_hi[b >> 4]) == 0) return i;
    }
    return n;
}
