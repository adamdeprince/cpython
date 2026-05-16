/* SSE2 Swiss-table metadata probe primitives.
 *
 * 16-byte groups, one SSE2 cmpeq per probe.  These are also used by the
 * AVX2 and AVX-512BW+VL backends — single-group probes don't benefit
 * from wider vectors, and keeping group width fixed at 16 makes the
 * table layout portable across backends. */

#include "Python.h"
#include "pycore_simd.h"

#ifdef _Py_SIMD_HAVE_X86_SSE2

#include <emmintrin.h>


uint16_t
_PySimd_swiss_match_h2_x86_sse2(const uint8_t *meta, uint8_t h2)
{
    __m128i v = _mm_loadu_si128((const __m128i *)meta);
    __m128i needle = _mm_set1_epi8((char)h2);
    __m128i eq = _mm_cmpeq_epi8(v, needle);
    return (uint16_t)_mm_movemask_epi8(eq);
}

uint16_t
_PySimd_swiss_match_empty_x86_sse2(const uint8_t *meta)
{
    __m128i v = _mm_loadu_si128((const __m128i *)meta);
    /* kEmpty == (int8_t)0x80 == -128. */
    __m128i needle = _mm_set1_epi8((char)0x80);
    __m128i eq = _mm_cmpeq_epi8(v, needle);
    return (uint16_t)_mm_movemask_epi8(eq);
}

uint16_t
_PySimd_swiss_match_empty_or_deleted_x86_sse2(const uint8_t *meta)
{
    /* Trick: movemask_epi8 already returns the high bit of each byte.
     * Full slots have the high bit clear; kEmpty / kDeleted / kSentinel
     * all have the high bit set.  No compare needed. */
    __m128i v = _mm_loadu_si128((const __m128i *)meta);
    return (uint16_t)_mm_movemask_epi8(v);
}

#endif  /* _Py_SIMD_HAVE_X86_SSE2 */
