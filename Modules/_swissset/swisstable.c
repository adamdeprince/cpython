/* Swiss-table shell: ops picker + lifecycle.
 *
 * The actual algorithm (find/insert/erase/resize) lives per-backend in
 * swisstable_<backend>.c, instantiated from swisstable_impl.h.  This
 * file owns:
 *   - swiss_pick_ops    : maps `_Py_SIMD.selected` to a SwissOps*
 *   - swiss_init        : allocates storage, binds ops
 *   - swiss_clear       : drop refs, reset metadata
 *   - swiss_dealloc     : free storage
 */

#include "swisstable.h"

#include "Python.h"
#include "pycore_simd.h"

#include <string.h>


const SwissOps *
swiss_pick_ops(void)
{
    Py_SIMDKind k = _Py_SIMD.selected;

    /* Prefer the widest backend whose -m flag the build accepted AND
     * whose runtime CPU check passed.  AVX-512 is excluded by design:
     * the broadly-deployed AVX-512 parts (Skylake-X / Cascade Lake /
     * Ice Lake-SP) license-throttle on 512-bit ops, and a 64-wide
     * group only pays off if the throttling cost is small.  See the
     * downclock heuristic in Python/simd_dispatch.c. */

#ifdef _Py_SIMD_HAVE_X86_AVX2
    if (k == Py_SIMD_X86_AVX2
        || k == Py_SIMD_X86_AVX512F
        || k == Py_SIMD_X86_AVX512BWVL)
    {
        return &swiss_ops_avx2_w32;
    }
#endif
#ifdef _Py_SIMD_HAVE_X86_SSE2
    if (k == Py_SIMD_X86_SSE2
        || k == Py_SIMD_X86_SSE41
        || k == Py_SIMD_X86_AVX)
    {
        return &swiss_ops_sse2_w16;
    }
#endif
    return &swiss_ops_generic;
}


int
swiss_init(SwissTable *t, Py_ssize_t hint)
{
    t->ops = swiss_pick_ops();
    int gw = t->ops->group_width;

    /* Round hint up to a power-of-two capacity that fits 7/8 of it.
     * Minimum capacity is one group. */
    Py_ssize_t cap = gw;
    if (hint > 0) {
        Py_ssize_t needed = (hint * SWISS_LOAD_DEN + SWISS_LOAD_NUM - 1)
                            / SWISS_LOAD_NUM;
        while (cap < needed) {
            cap <<= 1;
            if (cap <= 0) {
                PyErr_NoMemory();
                return -1;
            }
        }
    }

    uint8_t *meta = PyMem_Malloc((size_t)cap + (size_t)gw);
    if (meta == NULL) {
        PyErr_NoMemory();
        return -1;
    }
    SwissEntry *entries = PyMem_Malloc((size_t)cap * sizeof(SwissEntry));
    if (entries == NULL) {
        PyMem_Free(meta);
        PyErr_NoMemory();
        return -1;
    }

    t->meta = meta;
    t->entries = entries;
    t->capacity = cap;
    t->live = 0;
    t->growth_left = (cap / SWISS_LOAD_DEN) * SWISS_LOAD_NUM;
    t->ops->reset_meta(t);
    return 0;
}


void
swiss_clear(SwissTable *t)
{
    for (Py_ssize_t i = 0; i < t->capacity; i++) {
        if ((t->meta[i] & 0x80) == 0) {
            Py_CLEAR(t->entries[i].key);
        }
    }
    t->live = 0;
    t->growth_left = (t->capacity / SWISS_LOAD_DEN) * SWISS_LOAD_NUM;
    t->ops->reset_meta(t);
}


void
swiss_dealloc(SwissTable *t)
{
    if (t->meta == NULL) {
        return;
    }
    for (Py_ssize_t i = 0; i < t->capacity; i++) {
        if ((t->meta[i] & 0x80) == 0) {
            Py_DECREF(t->entries[i].key);
        }
    }
    PyMem_Free(t->meta);
    PyMem_Free(t->entries);
    t->meta = NULL;
    t->entries = NULL;
    t->capacity = 0;
}
