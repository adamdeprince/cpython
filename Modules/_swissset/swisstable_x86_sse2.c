/* SSE2 Swiss-table backend, 16-wide groups (one __m128i per group).
 *
 * The probe primitives are inlined into find/insert/erase via the
 * templated implementation in swisstable_impl.h, so the inner probe
 * loop has no indirect-call overhead. */

#include "swisstable.h"

#ifdef _Py_SIMD_HAVE_X86_SSE2

#include <emmintrin.h>

#define SSE2_TARGET __attribute__((target("sse2")))

SSE2_TARGET static inline uint16_t
sse2_match_h2(const uint8_t *meta, uint8_t h2)
{
    __m128i v = _mm_loadu_si128((const __m128i *)meta);
    __m128i needle = _mm_set1_epi8((char)h2);
    return (uint16_t)_mm_movemask_epi8(_mm_cmpeq_epi8(v, needle));
}

SSE2_TARGET static inline uint16_t
sse2_match_empty(const uint8_t *meta)
{
    __m128i v = _mm_loadu_si128((const __m128i *)meta);
    __m128i needle = _mm_set1_epi8((char)0x80);
    return (uint16_t)_mm_movemask_epi8(_mm_cmpeq_epi8(v, needle));
}

SSE2_TARGET static inline uint16_t
sse2_match_avail(const uint8_t *meta)
{
    /* High bit set = empty (0x80) | deleted (0xFE) | sentinel (0xFF).
     * movemask already extracts the high bit of each byte. */
    __m128i v = _mm_loadu_si128((const __m128i *)meta);
    return (uint16_t)_mm_movemask_epi8(v);
}


#define IMPL_FN_ATTR       SSE2_TARGET
#define GROUP_WIDTH        16
#define MASK_TYPE          uint16_t
#define MATCH_H2(p, h2)    sse2_match_h2((p), (h2))
#define MATCH_EMPTY(p)     sse2_match_empty(p)
#define MATCH_AVAIL(p)     sse2_match_avail(p)
#define CTZ(m)             __builtin_ctz(m)
#define BACKEND_NAME_STR   "sse2_w16"
#define OPS_SYMBOL         swiss_ops_sse2_w16
#include "swisstable_impl.h"

#endif  /* _Py_SIMD_HAVE_X86_SSE2 */
