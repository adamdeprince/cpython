/* Swiss-table data structure with per-backend vtable dispatch.
 *
 * Each table is bound at init time to one backend's `SwissOps`, picked
 * from `_Py_SIMD.selected`.  Lookups and inserts go through one indirect
 * call per top-level operation; the SIMD probe primitive is inlined into
 * each backend's `find`/`insert`/`erase` so the inner probe loop has no
 * function-call overhead.
 *
 * The group width is backend-specific:
 *   generic / sse2  : 16 bytes
 *   avx2            : 32 bytes
 *   avx512bwvl      : 64 bytes
 *
 * Tables are therefore not portable across backends within the same
 * process — a SwissTable created with ops_avx2 cannot be probed by
 * ops_sse2.  Since the active backend is fixed at interpreter startup
 * (`_PySimd_Init`), every SwissTable in a given process uses the same
 * ops, so this is fine in practice. */

#ifndef _SWISSSET_SWISSTABLE_H
#define _SWISSSET_SWISSTABLE_H

#include "Python.h"
#include "pycore_simd.h"

#include <stdint.h>


/* Metadata byte values (Abseil convention). */
#define SWISS_EMPTY      ((uint8_t)0x80)
#define SWISS_DELETED    ((uint8_t)0xFE)
#define SWISS_SENTINEL   ((uint8_t)0xFF)

/* Maximum group width across all backends — used for static buffer
 * padding so any backend's probe can safely load past meta[capacity]. */
#define SWISS_MAX_GROUP  ((Py_ssize_t)64)

/* Load factor numerator/denominator: 7/8 = 87.5% before resize. */
#define SWISS_LOAD_NUM   7
#define SWISS_LOAD_DEN   8


typedef struct {
    Py_hash_t hash;
    PyObject *key;
} SwissEntry;


typedef struct SwissTable SwissTable;
typedef int (*swiss_key_eq_t)(PyObject *a, PyObject *b);


/* Per-backend operation table.  Set on SwissTable.ops at init time. */
typedef struct {
    const char *name;       /* "generic" | "sse2_w16" | "avx2_w32" | ... */
    int group_width;        /* 16, 32, or 64 */

    /* Lookup; returns slot index or -1 if not present.  Sets *err to 1
     * if the key-equality callback raised an exception. */
    Py_ssize_t (*find)(const SwissTable *t, Py_hash_t hash, PyObject *key,
                       swiss_key_eq_t cmp, int *err);

    /* Insert.  On a new key, claims a slot, writes (hash, key), bumps
     * `live`, decrements `growth_left`, sets *was_new = 1, and returns
     * the slot index.  On a duplicate, returns the existing slot and
     * sets *was_new = 0 (caller is responsible for DECREFing its key).
     * Returns -1 on error. */
    Py_ssize_t (*insert)(SwissTable *t, Py_hash_t hash, PyObject *key,
                         swiss_key_eq_t cmp, int *was_new);

    /* Erase the entry at slot `i`.  Hands the previous key back via
     * *out_key (for the caller to DECREF). */
    void (*erase_at)(SwissTable *t, Py_ssize_t i, PyObject **out_key);

    /* Grow to `new_capacity` slots (a power of two multiple of
     * group_width).  Returns -1 on allocation failure. */
    int (*resize)(SwissTable *t, Py_ssize_t new_capacity);

    /* Re-fill meta with SWISS_EMPTY + sentinel after a logical clear. */
    void (*reset_meta)(SwissTable *t);
} SwissOps;


struct SwissTable {
    Py_ssize_t capacity;        /* power of 2, >= group_width */
    Py_ssize_t live;            /* full slots */
    Py_ssize_t growth_left;     /* free + tombstone budget before resize */
    uint8_t   *meta;            /* capacity + group_width bytes */
    SwissEntry *entries;        /* capacity slots */
    const SwissOps *ops;        /* backend bound at init */
};


/* Per-backend ops tables.  The generic one is always linked in; the
 * others are gated on the per-ISA compile flag. */
extern const SwissOps swiss_ops_generic;
#ifdef _Py_SIMD_HAVE_X86_SSE2
extern const SwissOps swiss_ops_sse2_w16;
#endif
#ifdef _Py_SIMD_HAVE_X86_AVX2
extern const SwissOps swiss_ops_avx2_w32;
#endif
#ifdef _Py_SIMD_HAVE_X86_AVX512BWVL
extern const SwissOps swiss_ops_avx512_w64;
#endif

/* Returns the ops table matching `_Py_SIMD.selected`.  Falls back to
 * generic if the selected backend has no Swiss implementation. */
extern const SwissOps *swiss_pick_ops(void);


/* ----- Lifecycle (shell, calls into ops as needed) ----- */
extern int  swiss_init(SwissTable *t, Py_ssize_t hint);
extern void swiss_clear(SwissTable *t);
extern void swiss_dealloc(SwissTable *t);


/* ----- Public op shims (dispatch through t->ops) ----- */
static inline Py_ssize_t
swiss_find(const SwissTable *t, Py_hash_t hash, PyObject *key,
           swiss_key_eq_t cmp, int *err)
{
    return t->ops->find(t, hash, key, cmp, err);
}

static inline Py_ssize_t
swiss_insert(SwissTable *t, Py_hash_t hash, PyObject *key,
             swiss_key_eq_t cmp, int *was_new)
{
    return t->ops->insert(t, hash, key, cmp, was_new);
}

static inline void
swiss_erase_at(SwissTable *t, Py_ssize_t i, PyObject **out_key)
{
    t->ops->erase_at(t, i, out_key);
}


/* ----- Hash mix (shared, inlined into every backend) ----- */
#if SIZEOF_SIZE_T == 8
#  define _SWISS_MIX_CONST  ((size_t)0x9E3779B97F4A7C15ULL)
#else
#  define _SWISS_MIX_CONST  ((size_t)0x9E3779B9U)
#endif

static inline size_t
swiss_mix(Py_hash_t hash) {
    size_t u = (size_t)(Py_uhash_t)hash;
    u ^= u >> 16;
    u *= _SWISS_MIX_CONST;
    u ^= u >> 16;
    return u;
}

#endif /* !_SWISSSET_SWISSTABLE_H */
