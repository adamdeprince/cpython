/* Templated Swiss-table backend implementation.
 *
 * Each backend .c file:
 *   1. defines a few macros (GROUP_WIDTH, MATCH_H2, MATCH_EMPTY,
 *      MATCH_AVAIL, CTZ, MASK_TYPE, OPS_SYMBOL, BACKEND_NAME_STR),
 *   2. provides the corresponding inline match-* helpers above its
 *      `#include "swisstable_impl.h"`,
 *   3. ends up with a `static` set of impl functions + an exported
 *      `const SwissOps OPS_SYMBOL`.
 *
 * Because the static functions have internal linkage, multiple
 * translation units can share the same identifiers (`impl_find` etc.)
 * without symbol collisions.  The SIMD primitives are inlined into the
 * probe loops, so once the linker resolves `swiss_ops_<backend>.find`
 * to one of these statics there's no further indirection per probe.
 *
 * This file is intentionally one #include unit per backend — do not
 * include it twice in the same TU. */

#ifndef GROUP_WIDTH
#  error "backend .c must define GROUP_WIDTH before including swisstable_impl.h"
#endif
#ifndef MASK_TYPE
#  error "backend .c must define MASK_TYPE"
#endif
#ifndef MATCH_H2
#  error "backend .c must define MATCH_H2(meta, h2)"
#endif
#ifndef MATCH_EMPTY
#  error "backend .c must define MATCH_EMPTY(meta)"
#endif
#ifndef MATCH_AVAIL
#  error "backend .c must define MATCH_AVAIL(meta) (= empty or deleted)"
#endif
#ifndef CTZ
#  error "backend .c must define CTZ(mask)"
#endif
#ifndef OPS_SYMBOL
#  error "backend .c must define OPS_SYMBOL (the exported SwissOps name)"
#endif
#ifndef BACKEND_NAME_STR
#  error "backend .c must define BACKEND_NAME_STR (string literal)"
#endif

#include <stdlib.h>
#include <string.h>


/* IMPL_FN_ATTR — applied to every static function defined below.  Each
 * backend .c sets this to `__attribute__((target("<isa>")))` so the
 * compiler emits the right ISA without needing per-file `-m` flags;
 * the helpers (e.g. avx2_match_h2) need the same attribute or the
 * compiler will refuse to inline them. */
#ifndef IMPL_FN_ATTR
#  define IMPL_FN_ATTR
#endif


/* ------------------------------------------------------------------ */
/*  Storage helpers                                                   */
/* ------------------------------------------------------------------ */

static inline Py_ssize_t
impl_growth_budget(Py_ssize_t capacity)
{
    return (capacity / SWISS_LOAD_DEN) * SWISS_LOAD_NUM;
}

IMPL_FN_ATTR static void
impl_reset_meta(SwissTable *t)
{
    memset(t->meta, SWISS_EMPTY, (size_t)t->capacity);
    t->meta[t->capacity] = SWISS_SENTINEL;
    memset(t->meta + t->capacity + 1, SWISS_EMPTY, GROUP_WIDTH - 1);
}

IMPL_FN_ATTR static int
impl_alloc_storage(SwissTable *t, Py_ssize_t capacity)
{
    uint8_t *meta = PyMem_Malloc((size_t)capacity + GROUP_WIDTH);
    if (meta == NULL) {
        PyErr_NoMemory();
        return -1;
    }
    SwissEntry *entries = PyMem_Malloc((size_t)capacity * sizeof(SwissEntry));
    if (entries == NULL) {
        PyMem_Free(meta);
        PyErr_NoMemory();
        return -1;
    }
    t->meta = meta;
    t->entries = entries;
    t->capacity = capacity;
    t->live = 0;
    t->growth_left = impl_growth_budget(capacity);
    impl_reset_meta(t);
    return 0;
}


/* ------------------------------------------------------------------ */
/*  Inner probe primitives (inlined into find/insert)                 */
/* ------------------------------------------------------------------ */

IMPL_FN_ATTR static inline void
impl_insert_no_check(SwissTable *t, Py_hash_t hash, PyObject *key)
{
    size_t mix = swiss_mix(hash);
    uint8_t h2 = (uint8_t)(mix & 0x7F);
    /* group_byte_mask zeros the low log2(GROUP_WIDTH) bits, so offset is
     * always group-aligned. */
    size_t mask = (size_t)(t->capacity - GROUP_WIDTH);
    size_t offset = (mix >> 7) & mask;
    size_t step = 0;
    for (;;) {
        const uint8_t *g = t->meta + offset;
        MASK_TYPE avail = MATCH_AVAIL(g);
        if (avail) {
            int i = CTZ(avail);
            Py_ssize_t slot = (Py_ssize_t)offset + i;
            t->meta[slot] = h2;
            t->entries[slot].hash = hash;
            t->entries[slot].key = key;
            t->live++;
            return;
        }
        step += GROUP_WIDTH;
        offset = (offset + step) & mask;
    }
}

IMPL_FN_ATTR static int
impl_resize(SwissTable *t, Py_ssize_t new_capacity)
{
    SwissTable nt = {0};
    nt.ops = t->ops;
    if (impl_alloc_storage(&nt, new_capacity) < 0) {
        return -1;
    }
    for (Py_ssize_t i = 0; i < t->capacity; i++) {
        if ((t->meta[i] & 0x80) == 0) {
            impl_insert_no_check(&nt, t->entries[i].hash, t->entries[i].key);
        }
    }
    PyMem_Free(t->meta);
    PyMem_Free(t->entries);
    t->meta = nt.meta;
    t->entries = nt.entries;
    t->capacity = nt.capacity;
    t->live = nt.live;
    t->growth_left = impl_growth_budget(nt.capacity) - nt.live;
    return 0;
}


/* ------------------------------------------------------------------ */
/*  Public ops                                                        */
/* ------------------------------------------------------------------ */

IMPL_FN_ATTR static Py_ssize_t
impl_find(const SwissTable *t, Py_hash_t hash, PyObject *key,
          swiss_key_eq_t cmp, int *err)
{
    *err = 0;
    if (t->live == 0) {
        return -1;
    }
    size_t mix = swiss_mix(hash);
    uint8_t h2 = (uint8_t)(mix & 0x7F);
    size_t mask = (size_t)(t->capacity - GROUP_WIDTH);
    size_t offset = (mix >> 7) & mask;
    size_t step = 0;
    Py_ssize_t groups_left = t->capacity / GROUP_WIDTH;
    for (;;) {
        const uint8_t *g = t->meta + offset;
        MASK_TYPE hits = MATCH_H2(g, h2);
        while (hits) {
            int i = CTZ(hits);
            hits &= hits - 1;
            Py_ssize_t slot = (Py_ssize_t)offset + i;
            const SwissEntry *e = &t->entries[slot];
            if (e->hash == hash) {
                int r = cmp(e->key, key);
                if (r > 0) {
                    return slot;
                }
                if (r < 0) {
                    *err = 1;
                    return -1;
                }
            }
        }
        if (MATCH_EMPTY(g)) {
            return -1;
        }
        if (--groups_left == 0) {
            return -1;
        }
        step += GROUP_WIDTH;
        offset = (offset + step) & mask;
    }
}

IMPL_FN_ATTR static Py_ssize_t
impl_insert(SwissTable *t, Py_hash_t hash, PyObject *key,
            swiss_key_eq_t cmp, int *was_new)
{
    *was_new = 0;
    size_t mix = swiss_mix(hash);
    uint8_t h2 = (uint8_t)(mix & 0x7F);
    size_t mask = (size_t)(t->capacity - GROUP_WIDTH);
    size_t offset = (mix >> 7) & mask;
    size_t step = 0;
    Py_ssize_t insert_slot = -1;
    Py_ssize_t groups_left = t->capacity / GROUP_WIDTH;
    for (;;) {
        const uint8_t *g = t->meta + offset;
        MASK_TYPE hits = MATCH_H2(g, h2);
        while (hits) {
            int i = CTZ(hits);
            hits &= hits - 1;
            Py_ssize_t slot = (Py_ssize_t)offset + i;
            const SwissEntry *e = &t->entries[slot];
            if (e->hash == hash) {
                int r = cmp(e->key, key);
                if (r > 0) {
                    return slot;
                }
                if (r < 0) {
                    return -1;
                }
            }
        }
        if (insert_slot < 0) {
            MASK_TYPE avail = MATCH_AVAIL(g);
            if (avail) {
                int i = CTZ(avail);
                insert_slot = (Py_ssize_t)offset + i;
            }
        }
        if (MATCH_EMPTY(g)) {
            break;
        }
        if (--groups_left == 0) {
            break;
        }
        step += GROUP_WIDTH;
        offset = (offset + step) & mask;
    }

    if (t->growth_left == 0 || insert_slot < 0) {
        if (impl_resize(t, t->capacity * 2) < 0) {
            return -1;
        }
        impl_insert_no_check(t, hash, key);
        t->growth_left--;
        *was_new = 1;
        int err = 0;
        return impl_find(t, hash, key, cmp, &err);
    }

    uint8_t old = t->meta[insert_slot];
    t->meta[insert_slot] = h2;
    t->entries[insert_slot].hash = hash;
    t->entries[insert_slot].key = key;
    t->live++;
    if (old == SWISS_EMPTY) {
        t->growth_left--;
    }
    *was_new = 1;
    return insert_slot;
}

IMPL_FN_ATTR static void
impl_erase_at(SwissTable *t, Py_ssize_t i, PyObject **out_key)
{
    Py_ssize_t group_offset = i & ~((Py_ssize_t)GROUP_WIDTH - 1);
    const uint8_t *g = t->meta + group_offset;
    MASK_TYPE empties = MATCH_EMPTY(g);
    if (out_key) {
        *out_key = t->entries[i].key;
    }
    t->entries[i].key = NULL;
    t->entries[i].hash = 0;
    if (empties) {
        t->meta[i] = SWISS_EMPTY;
        t->growth_left++;
    }
    else {
        t->meta[i] = SWISS_DELETED;
    }
    t->live--;
}


/* ------------------------------------------------------------------ */
/*  Exported ops table                                                */
/* ------------------------------------------------------------------ */

const SwissOps OPS_SYMBOL = {
    .name        = BACKEND_NAME_STR,
    .group_width = GROUP_WIDTH,
    .find        = impl_find,
    .insert      = impl_insert,
    .erase_at    = impl_erase_at,
    .resize      = impl_resize,
    .reset_meta  = impl_reset_meta,
};
