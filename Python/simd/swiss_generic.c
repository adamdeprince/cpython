/* Generic (scalar) Swiss-table metadata probe primitives.
 *
 * Always-available baseline.  Used on platforms where no SIMD backend is
 * compiled in, and as the correctness reference for the SIMD versions.
 *
 * Layout: 16-byte groups; each metadata byte is one of
 *   0x80 = kEmpty, 0xFE = kDeleted, 0xFF = kSentinel,
 *   0x00..0x7F = full slot tagged with h2 = (hash >> 7) & 0x7F. */

#include "Python.h"
#include "pycore_simd.h"


uint16_t
_PySimd_swiss_match_h2_generic(const uint8_t *meta, uint8_t h2)
{
    uint16_t mask = 0;
    for (int i = 0; i < 16; i++) {
        if (meta[i] == h2) {
            mask |= (uint16_t)(1u << i);
        }
    }
    return mask;
}

uint16_t
_PySimd_swiss_match_empty_generic(const uint8_t *meta)
{
    /* kEmpty = 0x80; only that one value. */
    uint16_t mask = 0;
    for (int i = 0; i < 16; i++) {
        if (meta[i] == 0x80) {
            mask |= (uint16_t)(1u << i);
        }
    }
    return mask;
}

uint16_t
_PySimd_swiss_match_empty_or_deleted_generic(const uint8_t *meta)
{
    /* High bit set distinguishes "not full" (kEmpty 0x80, kDeleted 0xFE,
     * kSentinel 0xFF) from full slots (0x00..0x7F).  We treat kSentinel
     * as "available" too — callers detect end-of-table separately. */
    uint16_t mask = 0;
    for (int i = 0; i < 16; i++) {
        if (meta[i] & 0x80) {
            mask |= (uint16_t)(1u << i);
        }
    }
    return mask;
}
