/* Generic (scalar) Swiss-table backend, 16-wide groups.
 *
 * Always available — the dispatcher picks this when no SIMD backend
 * matches `_Py_SIMD.selected`, and it doubles as the correctness
 * reference for the SIMD variants. */

#include "swisstable.h"


/* Scalar match-* helpers. */
static inline uint16_t
generic_match_h2(const uint8_t *meta, uint8_t h2)
{
    uint16_t mask = 0;
    for (int i = 0; i < 16; i++) {
        if (meta[i] == h2) mask |= (uint16_t)(1u << i);
    }
    return mask;
}

static inline uint16_t
generic_match_empty(const uint8_t *meta)
{
    uint16_t mask = 0;
    for (int i = 0; i < 16; i++) {
        if (meta[i] == 0x80) mask |= (uint16_t)(1u << i);
    }
    return mask;
}

static inline uint16_t
generic_match_avail(const uint8_t *meta)
{
    uint16_t mask = 0;
    for (int i = 0; i < 16; i++) {
        if (meta[i] & 0x80) mask |= (uint16_t)(1u << i);
    }
    return mask;
}


#define GROUP_WIDTH        16
#define MASK_TYPE          uint16_t
#define MATCH_H2(p, h2)    generic_match_h2((p), (h2))
#define MATCH_EMPTY(p)     generic_match_empty(p)
#define MATCH_AVAIL(p)     generic_match_avail(p)
#define CTZ(m)             __builtin_ctz(m)
#define BACKEND_NAME_STR   "generic"
#define OPS_SYMBOL         swiss_ops_generic
#include "swisstable_impl.h"
