/* AVX2 Swiss-table backend, 32-wide groups (one __m256i per group).
 *
 * Doubles the slots-per-probe vs SSE2.  Cuts the average probe-chain
 * length in half at high load factor; trade-off is bigger metadata
 * working set per group and a slightly larger insert "scan radius"
 * for finding the first available slot. */

#include "swisstable.h"

#ifdef _Py_SIMD_HAVE_X86_AVX2

#include <immintrin.h>

#define AVX2_TARGET __attribute__((target("avx2")))

AVX2_TARGET static inline uint32_t
avx2_match_h2(const uint8_t *meta, uint8_t h2)
{
    __m256i v = _mm256_loadu_si256((const __m256i *)meta);
    __m256i needle = _mm256_set1_epi8((char)h2);
    return (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, needle));
}

AVX2_TARGET static inline uint32_t
avx2_match_empty(const uint8_t *meta)
{
    __m256i v = _mm256_loadu_si256((const __m256i *)meta);
    __m256i needle = _mm256_set1_epi8((char)0x80);
    return (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, needle));
}

AVX2_TARGET static inline uint32_t
avx2_match_avail(const uint8_t *meta)
{
    __m256i v = _mm256_loadu_si256((const __m256i *)meta);
    return (uint32_t)_mm256_movemask_epi8(v);
}


#define IMPL_FN_ATTR       AVX2_TARGET
#define GROUP_WIDTH        32
#define MASK_TYPE          uint32_t
#define MATCH_H2(p, h2)    avx2_match_h2((p), (h2))
#define MATCH_EMPTY(p)     avx2_match_empty(p)
#define MATCH_AVAIL(p)     avx2_match_avail(p)
#define CTZ(m)             __builtin_ctz(m)
#define BACKEND_NAME_STR   "avx2_w32"
#define OPS_SYMBOL         swiss_ops_avx2_w32
#include "swisstable_impl.h"

#endif  /* _Py_SIMD_HAVE_X86_AVX2 */
