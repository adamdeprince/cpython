/* AVX2 ASCII validation kernel.
 *
 * Scans 32 bytes per iteration with `_mm256_movemask_epi8` to find the
 * first byte with the high bit set.  Falls back to a byte tail for the
 * residue.  Compiled with `-mavx2` only — this TU never sees other ISA
 * intrinsics. */

#include "Python.h"
#include "pycore_simd.h"

#ifdef _Py_SIMD_HAVE_X86_AVX2

#include <immintrin.h>
#include <string.h>


/* UTF-8 validator.
 *
 * Strategy: SIMD-scan for non-ASCII bytes in 32-byte chunks.  Inside
 * an ASCII-only chunk, just advance.  When we hit a non-ASCII byte,
 * fall through to a tight scalar validator that handles the multi-byte
 * sequence, then resume the SIMD scan once we're back in ASCII.
 *
 * For text that's mostly ASCII (which covers most real-world UTF-8
 * including international text with occasional non-Latin chars, JSON,
 * source code, logs, configs, etc.), this gets most of the speedup.
 * For text that's mostly non-ASCII (pure CJK / Arabic / etc.), this
 * doesn't beat scalar — a full Lemire-style classifier would be needed
 * for that, but the implementation cost is much larger.
 *
 * Returns -1 if all of `src[0..n)` is well-formed UTF-8, else the byte
 * index of the first malformed byte (matching the scalar reference). */
static inline Py_ssize_t
scalar_validate_one(const uint8_t *src, Py_ssize_t n, Py_ssize_t i)
{
    /* Validate exactly one codepoint starting at src[i].  Returns the
     * advance count (1, 2, 3, or 4) on success, or -(i+1) on error.
     * (Negative return encodes the error position so the caller can
     * distinguish from a normal advance.) */
    uint8_t b = src[i];
    if (b < 0x80) return 1;
    if (b < 0xC2) return -(i + 1);
    if (b < 0xE0) {
        if (i + 1 >= n) return -(i + 1);
        if ((src[i+1] & 0xC0) != 0x80) return -(i + 1);
        return 2;
    }
    if (b < 0xF0) {
        if (i + 2 >= n) return -(i + 1);
        if ((src[i+1] & 0xC0) != 0x80) return -(i + 1);
        if ((src[i+2] & 0xC0) != 0x80) return -(i + 1);
        if (b == 0xE0 && src[i+1] < 0xA0) return -(i + 1);
        if (b == 0xED && src[i+1] >= 0xA0) return -(i + 1);
        return 3;
    }
    if (b < 0xF5) {
        if (i + 3 >= n) return -(i + 1);
        if ((src[i+1] & 0xC0) != 0x80) return -(i + 1);
        if ((src[i+2] & 0xC0) != 0x80) return -(i + 1);
        if ((src[i+3] & 0xC0) != 0x80) return -(i + 1);
        if (b == 0xF0 && src[i+1] < 0x90) return -(i + 1);
        if (b == 0xF4 && src[i+1] >= 0x90) return -(i + 1);
        return 4;
    }
    return -(i + 1);
}

Py_ssize_t
_PySimd_utf8_validate_x86_avx2(const uint8_t *src, Py_ssize_t n)
{
    Py_ssize_t i = 0;
    while (i + 32 <= n) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(src + i));
        unsigned int mask = (unsigned int)_mm256_movemask_epi8(v);
        if (mask == 0) {
            /* All ASCII; skip ahead. */
            i += 32;
            continue;
        }
        /* Advance to the first non-ASCII byte in this chunk. */
        i += __builtin_ctz(mask);
        /* Scalar-validate every codepoint until we're back to ASCII.
         * Bounded: we exit this inner loop as soon as src[i] < 0x80. */
        while (i < n && (src[i] & 0x80)) {
            Py_ssize_t r = scalar_validate_one(src, n, i);
            if (r < 0) return -r - 1;
            i += r;
        }
    }
    /* Scalar tail for the up-to-31-byte residue. */
    while (i < n) {
        Py_ssize_t r = scalar_validate_one(src, n, i);
        if (r < 0) return -r - 1;
        i += r;
    }
    return -1;
}


/* Scan for the first byte with the high bit set.
 *
 * 32 bytes per iteration via vpmovmskb on the loaded vector.  If any
 * byte has the high bit set, ctz of the mask gives its position.
 * Scalar tail handles the up-to-31-byte residue. */
Py_ssize_t
_PySimd_find_first_nonascii_x86_avx2(const uint8_t *src, Py_ssize_t n)
{
    Py_ssize_t i = 0;
    while (i + 32 <= n) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(src + i));
        unsigned int m = (unsigned int)_mm256_movemask_epi8(v);
        if (m) {
            return i + (Py_ssize_t)__builtin_ctz(m);
        }
        i += 32;
    }
    while (i < n) {
        if (src[i] & 0x80) return i;
        i++;
    }
    return n;
}


Py_ssize_t
_PySimd_ascii_decode_x86_avx2(const char *start, const char *end, Py_UCS1 *dest)
{
    const char *p = start;
    Py_UCS1 *q = dest;
    const Py_ssize_t n = end - start;

    /* Vector body: 32 bytes per iteration.  Unaligned loads — the
     * historical kernel was alignment-gated, but on Haswell+ unaligned
     * 256-bit loads cost the same as aligned ones when not crossing
     * a page boundary, and we copy bytes only on success. */
    while (p + 32 <= end) {
        __m256i v = _mm256_loadu_si256((const __m256i *)p);
        int mask = _mm256_movemask_epi8(v);
        if (mask != 0) {
            /* Some byte has high bit set.  Trailing-zero count of the
             * mask gives the byte index of the first non-ASCII byte. */
            int idx = __builtin_ctz((unsigned int)mask);
            memcpy(q, p, (size_t)idx);
            p += idx;
            q += idx;
            return p - start;
        }
        _mm256_storeu_si256((__m256i *)q, v);
        p += 32;
        q += 32;
    }

    /* Byte tail. */
    while (p < end) {
        unsigned char c = (unsigned char)*p;
        if (c & 0x80) {
            break;
        }
        *q++ = c;
        p++;
    }

    (void)n;
    return p - start;
}

#endif  /* _Py_SIMD_HAVE_X86_AVX2 */
