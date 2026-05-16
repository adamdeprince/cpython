/* Generic (portable scalar) ASCII validation kernel.
 *
 * This is the historical `ascii_decode` body from Objects/unicodeobject.c —
 * word-at-a-time bit-test on a `size_t`, with a byte tail.  It's the
 * baseline that the SIMD backends are measured against. */

#include "Python.h"
#include "pycore_simd.h"


#if (SIZEOF_SIZE_T == 8)
#  define ASCII_CHAR_MASK_SZ 0x8080808080808080ULL
#elif (SIZEOF_SIZE_T == 4)
#  define ASCII_CHAR_MASK_SZ 0x80808080U
#else
#  error "C size_t must be 4 or 8 bytes"
#endif


/* Word-at-a-time scan: load size_t at a time, mask high bits, return
 * offset of first non-zero result.  Same algorithm as the historical
 * find_first_nonascii in Objects/unicodeobject.c, with the alignment
 * dance trimmed: callers come from already-aligned-or-don't-care
 * contexts and the unaligned size_t load is fine on every platform
 * we care about. */
Py_ssize_t
_PySimd_find_first_nonascii_generic(const uint8_t *src, Py_ssize_t n)
{
    Py_ssize_t i = 0;
#if SIZEOF_SIZE_T <= SIZEOF_VOID_P
    while (i + SIZEOF_SIZE_T <= n) {
        size_t v;
        memcpy(&v, src + i, sizeof(size_t));
        v &= ASCII_CHAR_MASK_SZ;
        if (v) {
#if PY_LITTLE_ENDIAN
            /* Each non-ASCII byte sets bit 7 of its size_t position.
             * ctz gives the lowest set bit; (ctz - 7) / 8 maps that to
             * the byte index within the word. */
            return i + (__builtin_ctzll((unsigned long long)v) - 7) / 8;
#else
            /* Fall through to scalar tail; the byte-wise loop will find
             * the offset correctly. */
            break;
#endif
        }
        i += SIZEOF_SIZE_T;
    }
#endif
    while (i < n) {
        if (src[i] & 0x80) return i;
        i++;
    }
    return n;
}


/* Scalar UTF-8 validator — correctness reference for the SIMD versions.
 * Returns -1 if all of `src[0..n)` is well-formed UTF-8, else the byte
 * index of the first malformed byte (lead byte if a multi-byte sequence
 * is truncated or has bad continuation bytes). */
Py_ssize_t
_PySimd_utf8_validate_generic(const uint8_t *src, Py_ssize_t n)
{
    Py_ssize_t i = 0;
    while (i < n) {
        uint8_t b = src[i];
        if (b < 0x80) {
            i++;
            continue;
        }
        if (b < 0xC2) {
            /* 0x80..0xBF: continuation byte without lead.
             * 0xC0..0xC1: overlong 2-byte start. */
            return i;
        }
        if (b < 0xE0) {                                /* 2-byte: C2..DF */
            if (i + 1 >= n) return i;
            if ((src[i+1] & 0xC0) != 0x80) return i;
            i += 2;
        }
        else if (b < 0xF0) {                           /* 3-byte: E0..EF */
            if (i + 2 >= n) return i;
            if ((src[i+1] & 0xC0) != 0x80) return i;
            if ((src[i+2] & 0xC0) != 0x80) return i;
            /* Overlong: E0 followed by 80..9F. */
            if (b == 0xE0 && src[i+1] < 0xA0) return i;
            /* Surrogate: ED followed by A0..BF maps U+D800..U+DFFF. */
            if (b == 0xED && src[i+1] >= 0xA0) return i;
            i += 3;
        }
        else if (b < 0xF5) {                           /* 4-byte: F0..F4 */
            if (i + 3 >= n) return i;
            if ((src[i+1] & 0xC0) != 0x80) return i;
            if ((src[i+2] & 0xC0) != 0x80) return i;
            if ((src[i+3] & 0xC0) != 0x80) return i;
            /* Overlong: F0 followed by 80..8F. */
            if (b == 0xF0 && src[i+1] < 0x90) return i;
            /* Beyond U+10FFFF: F4 followed by 90..BF. */
            if (b == 0xF4 && src[i+1] >= 0x90) return i;
            i += 4;
        }
        else {                                         /* >= 0xF5: invalid */
            return i;
        }
    }
    return -1;
}


Py_ssize_t
_PySimd_ascii_decode_generic(const char *start, const char *end, Py_UCS1 *dest)
{
    const char *p = start;
    Py_UCS1 *q = dest;

#if SIZEOF_SIZE_T <= SIZEOF_VOID_P
    if (_Py_IS_ALIGNED(p, ALIGNOF_SIZE_T)
        && _Py_IS_ALIGNED(q, ALIGNOF_SIZE_T))
    {
        while (p + SIZEOF_SIZE_T <= end) {
            size_t value = *(const size_t *)p;
            if (value & ASCII_CHAR_MASK_SZ) {
                break;
            }
            *(size_t *)q = value;
            p += SIZEOF_SIZE_T;
            q += SIZEOF_SIZE_T;
        }
    }
#endif

    while (p < end) {
        if ((unsigned char)*p & 0x80) {
            break;
        }
        *q++ = (Py_UCS1)*p++;
    }
    return p - start;
}
