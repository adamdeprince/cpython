/* AVX-512 BW+VL ASCII validation kernel.
 *
 * Scans 64 bytes per iteration.  `_mm512_movepi8_mask` produces a 64-bit
 * mask of high bits — non-zero means at least one non-ASCII byte.  Uses
 * `_mm512_mask_storeu_epi8` to write only the leading ASCII portion when
 * we find a stopper, then returns.  Compiled with
 * `-mavx512f -mavx512bw -mavx512vl` only. */

#include "Python.h"
#include "pycore_simd.h"

#ifdef _Py_SIMD_HAVE_X86_AVX512BWVL

#include <immintrin.h>
#include <stdint.h>
#include <string.h>


/* 64 bytes per iteration; vpmovb2m extracts the high bit of each byte
 * straight into a __mmask64.  Result: one load + one movmsk op per
 * 64 bytes of clean ASCII. */
Py_ssize_t
_PySimd_find_first_nonascii_x86_avx512bwvl(const uint8_t *src, Py_ssize_t n)
{
    Py_ssize_t i = 0;
    while (i + 64 <= n) {
        __m512i v = _mm512_loadu_si512((const void *)(src + i));
        __mmask64 m = _mm512_movepi8_mask(v);
        if (m != 0) {
            return i + (Py_ssize_t)__builtin_ctzll((unsigned long long)m);
        }
        i += 64;
    }
    /* Use a masked load for the residue rather than scalar — keeps
     * the dispatch overhead amortized for inputs not divisible by 64. */
    if (i < n) {
        __mmask64 tail = (((__mmask64)1) << (n - i)) - 1;
        __m512i v = _mm512_maskz_loadu_epi8(tail, (const void *)(src + i));
        __mmask64 m = _mm512_movepi8_mask(v) & tail;
        if (m != 0) {
            return i + (Py_ssize_t)__builtin_ctzll((unsigned long long)m);
        }
    }
    return n;
}


Py_ssize_t
_PySimd_ascii_decode_x86_avx512bwvl(const char *start, const char *end,
                                    Py_UCS1 *dest)
{
    const char *p = start;
    Py_UCS1 *q = dest;

    /* Vector body: 64 bytes per iteration. */
    while (p + 64 <= end) {
        __m512i v = _mm512_loadu_si512((const void *)p);
        __mmask64 mask = _mm512_movepi8_mask(v);
        if (mask != 0) {
            /* First non-ASCII byte index = ctz(mask). */
            unsigned long long m = (unsigned long long)mask;
            int idx = __builtin_ctzll(m);
            /* Use masked store: only write the ASCII prefix [0, idx). */
            __mmask64 keep = ((__mmask64)1 << idx) - (__mmask64)1;
            _mm512_mask_storeu_epi8((void *)q, keep, v);
            p += idx;
            q += idx;
            return p - start;
        }
        _mm512_storeu_si512((void *)q, v);
        p += 64;
        q += 64;
    }

    /* Short tail: handle the residue with a masked 64-byte op as well —
     * this avoids the byte-by-byte scalar loop entirely when 0 < remaining
     * < 64. */
    Py_ssize_t remaining = end - p;
    if (remaining > 0) {
        __mmask64 tail_mask = ((__mmask64)1 << remaining) - (__mmask64)1;
        __m512i v = _mm512_maskz_loadu_epi8(tail_mask, (const void *)p);
        __mmask64 hi = _mm512_movepi8_mask(v) & tail_mask;
        if (hi != 0) {
            int idx = __builtin_ctzll((unsigned long long)hi);
            __mmask64 keep = ((__mmask64)1 << idx) - (__mmask64)1;
            _mm512_mask_storeu_epi8((void *)q, keep, v);
            p += idx;
            q += idx;
        }
        else {
            _mm512_mask_storeu_epi8((void *)q, tail_mask, v);
            p += remaining;
            q += remaining;
        }
    }

    (void)q;
    return p - start;
}

#endif  /* _Py_SIMD_HAVE_X86_AVX512BWVL */
