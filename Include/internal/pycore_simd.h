#ifndef Py_INTERNAL_SIMD_H
#define Py_INTERNAL_SIMD_H
#ifdef __cplusplus
extern "C" {
#endif

#ifndef Py_BUILD_CORE
#  error "this header requires Py_BUILD_CORE define"
#endif

#include <stdint.h>

#include "pyport.h"
#include "cpython/initconfig.h"

/*
 * SIMD backend dispatch.
 *
 * Each "backend" is an ISA target (generic scalar, x86 AVX2, x86 AVX-512BW+VL,
 * AArch64 SVE2, ...).  Each backend that is compiled into the build provides
 * its own implementation of every kernel registered in `_Py_SIMD_Dispatch`.
 *
 * The dispatch struct is a zero-cost vtable: hot-path callers do
 *
 *     _Py_SIMD.ascii.ascii_decode(start, end, dest);
 *
 * which is one indirect call with a stable target after initialization (the
 * branch predictor handles it well).  CPU feature detection and selection
 * happen exactly once, in `_PySimd_Init`, called from `pycore_init_runtime`
 * during interpreter startup.  Hot paths therefore never re-check CPU flags.
 *
 * Selection inputs (highest priority first):
 *   1. `-X simd=NAME` command-line option
 *   2. `PYTHONSIMD=NAME` environment variable
 *   3. Auto-detect the best available backend
 *
 * NAME accepts long internal names ("x86_avx512bwvl"), short aliases
 * ("avx512", "avx2", "neon"), the literal "none" (force scalar) or "auto".
 */

typedef enum {
    Py_SIMD_NONE             = 0,   /* force scalar; never auto-selected */
    Py_SIMD_GENERIC          = 1,   /* portable C / SWAR fallback */
    Py_SIMD_X86_SSE2         = 2,
    Py_SIMD_X86_SSE41        = 3,
    Py_SIMD_X86_AVX          = 4,
    Py_SIMD_X86_AVX2         = 5,
    Py_SIMD_X86_AVX512F      = 6,
    Py_SIMD_X86_AVX512BWVL   = 7,
    Py_SIMD_X86_AVX512VBMI   = 8,   /* AVX-512BW+VL + VBMI (vpermt2b) */
    Py_SIMD_AARCH64_NEON     = 9,
    Py_SIMD_AARCH64_SVE      = 10,
    Py_SIMD_AARCH64_SVE2     = 11,
    Py_SIMD_PPC64_VSX        = 12,
    Py_SIMD_RISCV_RVV        = 13,
    Py_SIMD_LOONGARCH_LSX    = 14,
    Py_SIMD_LOONGARCH_LASX   = 15,
    /* keep this last so iteration knows the count */
    _PY_SIMD_KIND_COUNT
} Py_SIMDKind;

/* Sentinel returned by name lookup for "auto" or unknown names. */
#define _PY_SIMD_AUTO     ((Py_SIMDKind)(-1))
#define _PY_SIMD_UNKNOWN  ((Py_SIMDKind)(-2))


/* Kernel category: ASCII operations.
 *
 * `ascii_decode` returns the count of leading ASCII bytes in [start, end),
 * copying them into `dest`.  Behaviour matches the historical `ascii_decode`
 * in Objects/unicodeobject.c:
 *   - on a non-ASCII byte, stops and returns the count copied so far
 *   - on a fully-ASCII range, returns end - start
 *   - dest must hold at least (end - start) bytes
 *
 * `find_first_nonascii` returns the byte index of the first byte in
 * `src[0..n)` whose high bit is set, or `n` if every byte is ASCII.
 * No copy.  This is the entry-point hot path for every UTF-8 decode
 * (file I/O, JSON, network, subprocess output, ...).
 */
typedef struct {
    Py_ssize_t (*ascii_decode)(const char *start, const char *end,
                               Py_UCS1 *dest);
    Py_ssize_t (*find_first_nonascii)(const uint8_t *src, Py_ssize_t n);
    /* `utf8_validate` returns -1 if the entire input is well-formed UTF-8,
     * or the byte index of the first malformed byte otherwise.  "Malformed"
     * covers: invalid byte values, missing/short continuation bytes,
     * overlong encodings, surrogate codepoints, and codepoints > U+10FFFF.
     * A truncated multi-byte sequence at the end of the buffer counts as an
     * error returned at the position of the lead byte. */
    Py_ssize_t (*utf8_validate)(const uint8_t *src, Py_ssize_t n);
} _Py_SIMD_AsciiOps;


/* Kernel category: Swiss-table metadata probes.
 *
 * Used by Modules/_swissset and (eventually) any other Swiss-table-style
 * hash container we add.  Group layout is 16 metadata bytes per group,
 * regardless of the running backend, so tables are portable across
 * backends.  Wider-vector backends still help with bulk operations
 * (resize, iteration) — those will be added as separate primitives if
 * the microbenchmarks justify them.
 *
 * Each metadata byte is one of:
 *   - 0x80 (kEmpty)     slot has never held an entry
 *   - 0xFE (kDeleted)   slot held an entry that was deleted (tombstone)
 *   - 0xFF (kSentinel)  end-of-table guard byte
 *   - 0x00..0x7F        slot is full; low 7 bits are h2 = hash low-7
 *
 * `meta` must point to 16 contiguous metadata bytes.  Returned masks
 * have bit i set iff slot i matches the predicate. */
typedef struct {
    /* slots whose tag equals h2 (caller passes h2 in [0x00, 0x7F]) */
    uint16_t (*match_h2)(const uint8_t *meta, uint8_t h2);
    /* slots equal to kEmpty (0x80) */
    uint16_t (*match_empty)(const uint8_t *meta);
    /* slots whose high bit is set — i.e. anything not full */
    uint16_t (*match_empty_or_deleted)(const uint8_t *meta);
} _Py_SIMD_SwissOps;


/* Kernel category: JSON parser primitives.
 *
 * `scan_string{,_ucs2,_ucs4}(src, n_chars, strict)` returns the
 * character index in src[0..n_chars) of the first char the JSON string
 * scanner needs to stop at:
 *   - `"` (end of string)
 *   - `\` (escape sequence start)
 *   - if strict != 0: any char < 0x20 (illegal raw control char)
 * Returns n_chars if no such char is found.  The three variants cover
 * the three CPython string kinds (UCS1 / UCS2 / UCS4); each takes a
 * native-byte-order array of 1, 2, or 4 byte chars respectively.
 *
 * `escape_scan_ascii{,_ucs2,_ucs4}(src, n_chars)` is the json.dumps
 * encoder equivalent under `ensure_ascii=True` (the default).  Returns
 * the index of the first char that needs escaping in the output:
 *   - `"` or `\`
 *   - any char < 0x20 (control)
 *   - any char > 0x7E (non-ASCII, including all of [0x7F, max])
 * Returns n_chars if none.  Used to fast-path strings that need no
 * escaping: output is just `"` + input narrowed to UCS1 + `"`. */
typedef struct {
    Py_ssize_t (*scan_string)(const uint8_t *src, Py_ssize_t n, int strict);
    Py_ssize_t (*scan_string_ucs2)(const uint16_t *src, Py_ssize_t n,
                                   int strict);
    Py_ssize_t (*scan_string_ucs4)(const uint32_t *src, Py_ssize_t n,
                                   int strict);
    Py_ssize_t (*escape_scan_ascii)(const uint8_t *src, Py_ssize_t n);
    Py_ssize_t (*escape_scan_ascii_ucs2)(const uint16_t *src, Py_ssize_t n);
    Py_ssize_t (*escape_scan_ascii_ucs4)(const uint32_t *src, Py_ssize_t n);
} _Py_SIMD_JsonOps;


/* Kernel category: bytes / bytearray operations.
 *
 * `translate(src, n, table, dst)` applies a 256-byte translation table:
 *   dst[i] = table[src[i]] for i in 0..n-1.
 * Returns non-zero if any output byte differs from the corresponding
 * input (caller can return `src` unchanged if 0).
 *
 * `translate_delete(src, n, table, keep_mask_256, dst)` applies the
 * table AND drops any input byte whose value-indexed `keep_mask_256`
 * entry is zero.  Returns the number of bytes written to `dst` (caller
 * is responsible for shrinking the output buffer).  The keep_mask is a
 * 256-byte table where `keep_mask[v] != 0` means "keep input bytes
 * with value v".  Caller is responsible for allocating it (typically
 * memset(0xFF) followed by zeroing the entries for delete-set bytes). */
typedef struct {
    int (*translate)(const uint8_t *src, Py_ssize_t n,
                     const uint8_t *table, uint8_t *dst);
    Py_ssize_t (*translate_delete)(const uint8_t *src, Py_ssize_t n,
                                   const uint8_t *table,
                                   const uint8_t *keep_mask_256,
                                   uint8_t *dst);
    /* ASCII case fold.  Touches only A-Z (lower) / a-z (upper) bytes;
     * leaves all other bytes (including non-ASCII) unchanged. */
    void (*lower)(const uint8_t *src, Py_ssize_t n, uint8_t *dst);
    void (*upper)(const uint8_t *src, Py_ssize_t n, uint8_t *dst);
} _Py_SIMD_BytesOps;


/* Kernel category: hex / base64 codec ops.
 *
 * `hex_encode(src, n, dst)`: write 2*n ASCII hex digits ('0'-'9','a'-'f')
 *   to `dst`, encoding `n` source bytes.  No separator support — that's
 *   the caller's job (Python/pystrhex.c handles it scalar in the slow path).
 *
 * `hex_decode(src, n, dst)`: read `n` ASCII hex digits, write n/2 bytes
 *   to `dst`.  Returns -1 on success; on the first non-hex char returns
 *   the byte index of that char so the caller can produce the right
 *   error.  `n` must be even.
 *
 * `b64_encode(src, n, dst)`: write 4*((n+2)/3) chars to `dst`.  Caller
 *   handles the trailing pad ('=') bytes if any.  Returns the number of
 *   complete 4-char groups written from full 3-byte input groups; the
 *   caller does the up-to-2-byte tail scalar.  In other words this kernel
 *   only processes the "round" prefix.
 *
 * `b64_decode(src, n, dst)`: read 4*k chars from `src` (groups of 4 only;
 *   no '=' handling, no whitespace skipping), write 3*k bytes to `dst`.
 *   Returns the number of bytes written, or -1 if any non-base64 char is
 *   found (caller falls back to scalar with full validation).  This is
 *   the fast path for clean, well-formed base64 input. */
typedef struct {
    void       (*hex_encode)(const uint8_t *src, Py_ssize_t n, uint8_t *dst);
    Py_ssize_t (*hex_decode)(const uint8_t *src, Py_ssize_t n, uint8_t *dst);
    Py_ssize_t (*b64_encode)(const uint8_t *src, Py_ssize_t n, uint8_t *dst);
    Py_ssize_t (*b64_decode)(const uint8_t *src, Py_ssize_t n, uint8_t *dst);
} _Py_SIMD_CodecOps;


/* Kernel category: URL percent-encoding primitives.
 *
 * `quote_scan_bitmap(src, n, bitmap_lo, bitmap_hi)` returns the index
 * of the first byte that is NOT a member of the safe set encoded by
 * the two 16-byte vpshufb tables.  Used by _urllib_parse.quote_from_bytes
 * to skip past long safe runs.
 *
 * The safe set must be a subset of ASCII (bytes < 0x80).  Any byte
 * with the high bit set is automatically classified as unsafe via the
 * bitmap_hi[8..15] = 0 entries.
 *
 * The bitmap encoding (Lemire/simdjson style):
 *   - bitmap_lo[lo] = bit-mask of hi-nibbles that produce a safe byte
 *     when combined with this lo-nibble (bit k set iff (k<<4)|lo is safe)
 *   - bitmap_hi[hi] = 1 << hi for hi in [0, 7]; 0 for hi in [8, 15]
 *   - byte b is safe iff (bitmap_lo[b & 0xF] & bitmap_hi[b >> 4]) != 0 */
typedef struct {
    Py_ssize_t (*quote_scan_bitmap)(const uint8_t *src, Py_ssize_t n,
                                     const uint8_t *bitmap_lo,
                                     const uint8_t *bitmap_hi);
} _Py_SIMD_UrlOps;


/* Kernel category: CSV reader field-scan primitives.
 *
 * `field_scan{,_ucs2,_ucs4}(src, n, delim, escape, has_escape)` returns
 * the index in src[0..n) of the first char that ends the current
 * unquoted CSV field:
 *   - delim (the dialect's delimiter, e.g. ',')
 *   - '\n' or '\r' (line termination)
 *   - if has_escape != 0: also the dialect's escape char
 * Returns n if none.  Used in IN_FIELD state to skip past safe
 * content in bulk.
 *
 * `quoted_field_scan{,_ucs2,_ucs4}(src, n, quote, escape, has_escape)`
 * does the same for the IN_QUOTED_FIELD state — stops at quote, or at
 * the escape char if set.  Newlines pass through (quoted fields may
 * contain embedded newlines per RFC 4180). */
typedef struct {
    Py_ssize_t (*field_scan)(const uint8_t *src, Py_ssize_t n,
                              uint8_t delim, uint8_t escape,
                              int has_escape);
    Py_ssize_t (*field_scan_ucs2)(const uint16_t *src, Py_ssize_t n,
                                   uint16_t delim, uint16_t escape,
                                   int has_escape);
    Py_ssize_t (*field_scan_ucs4)(const uint32_t *src, Py_ssize_t n,
                                   uint32_t delim, uint32_t escape,
                                   int has_escape);
    Py_ssize_t (*quoted_field_scan)(const uint8_t *src, Py_ssize_t n,
                                     uint8_t quote, uint8_t escape,
                                     int has_escape);
    Py_ssize_t (*quoted_field_scan_ucs2)(const uint16_t *src, Py_ssize_t n,
                                          uint16_t quote, uint16_t escape,
                                          int has_escape);
    Py_ssize_t (*quoted_field_scan_ucs4)(const uint32_t *src, Py_ssize_t n,
                                          uint32_t quote, uint32_t escape,
                                          int has_escape);
} _Py_SIMD_CsvOps;


/* Kernel category: HTML escape primitives.
 *
 * `escape_scan{,_ucs2,_ucs4}(src, n_chars, quote)` returns the index of
 * the first char that html.escape needs to replace with an entity:
 *   - `&`, `<`, `>` (always)
 *   - if quote != 0: also `"` and `'`
 * Returns n_chars if none.  Used by `_html.escape` for the scan-and-
 * bulk-copy + burst-emit pattern, mirroring `json.dumps`. */
typedef struct {
    Py_ssize_t (*escape_scan)(const uint8_t *src, Py_ssize_t n, int quote);
    Py_ssize_t (*escape_scan_ucs2)(const uint16_t *src, Py_ssize_t n,
                                   int quote);
    Py_ssize_t (*escape_scan_ucs4)(const uint32_t *src, Py_ssize_t n,
                                   int quote);
} _Py_SIMD_HtmlOps;


/* Master dispatch table.  Categories grow as we SIMDify more kernels. */
typedef struct {
    Py_SIMDKind selected;       /* effective backend after init */
    _Py_SIMD_AsciiOps ascii;
    _Py_SIMD_SwissOps swiss;
    _Py_SIMD_CodecOps codec;
    _Py_SIMD_BytesOps bytes;
    _Py_SIMD_JsonOps json;
    _Py_SIMD_HtmlOps html;
    _Py_SIMD_CsvOps csv;
    _Py_SIMD_UrlOps url;
} _Py_SIMD_Dispatch;


/* The single global dispatch table.  Statically initialized to the generic
 * (scalar) backend so that any code path running before `_PySimd_Init`
 * still gets a correct kernel; init only swaps the function pointers. */
PyAPI_DATA(_Py_SIMD_Dispatch) _Py_SIMD;


/* Lifecycle. */
extern PyStatus _PySimd_Init(const PyConfig *config);

/* Detection and introspection. */
extern Py_SIMDKind _PySimd_DetectBest(void);
extern int _PySimd_IsCompiled(Py_SIMDKind kind);
extern int _PySimd_IsAvailable(Py_SIMDKind kind);
extern const char *_PySimd_KindName(Py_SIMDKind kind);
extern Py_SIMDKind _PySimd_KindFromName(const char *name);


/* Per-backend kernel exports.
 *
 * Each backend's translation unit defines its own copies of these symbols.
 * The dispatch TU below is compiled with no extra `-m` flags and never
 * includes intrinsic headers; it only takes the addresses by name.
 *
 * The `_Py_SIMD_HAVE_<KIND>` macros are defined by configure when the
 * compiler accepts the corresponding `-m` flag set. */

extern Py_ssize_t _PySimd_ascii_decode_generic(
    const char *start, const char *end, Py_UCS1 *dest);
extern Py_ssize_t _PySimd_find_first_nonascii_generic(
    const uint8_t *src, Py_ssize_t n);
extern Py_ssize_t _PySimd_utf8_validate_generic(
    const uint8_t *src, Py_ssize_t n);

#ifdef _Py_SIMD_HAVE_X86_AVX2
extern Py_ssize_t _PySimd_ascii_decode_x86_avx2(
    const char *start, const char *end, Py_UCS1 *dest);
extern Py_ssize_t _PySimd_find_first_nonascii_x86_avx2(
    const uint8_t *src, Py_ssize_t n);
extern Py_ssize_t _PySimd_utf8_validate_x86_avx2(
    const uint8_t *src, Py_ssize_t n);
#endif

#ifdef _Py_SIMD_HAVE_X86_AVX512BWVL
extern Py_ssize_t _PySimd_ascii_decode_x86_avx512bwvl(
    const char *start, const char *end, Py_UCS1 *dest);
extern Py_ssize_t _PySimd_find_first_nonascii_x86_avx512bwvl(
    const uint8_t *src, Py_ssize_t n);
#endif


/* Swiss-table primitive declarations.  The generic backend is always
 * available; SSE2 / NEON / etc. are gated on the corresponding compile
 * flag.  All x86 backends share the SSE2 implementation since 16-byte
 * groups don't benefit from wider vectors for a single-group probe. */

extern uint16_t _PySimd_swiss_match_h2_generic(
    const uint8_t *meta, uint8_t h2);
extern uint16_t _PySimd_swiss_match_empty_generic(const uint8_t *meta);
extern uint16_t _PySimd_swiss_match_empty_or_deleted_generic(
    const uint8_t *meta);

#ifdef _Py_SIMD_HAVE_X86_SSE2
extern uint16_t _PySimd_swiss_match_h2_x86_sse2(
    const uint8_t *meta, uint8_t h2);
extern uint16_t _PySimd_swiss_match_empty_x86_sse2(const uint8_t *meta);
extern uint16_t _PySimd_swiss_match_empty_or_deleted_x86_sse2(
    const uint8_t *meta);
#endif


/* Codec primitives — generic always present; AVX2 backend is the
 * widest x86 we care about (AVX-512 throttling is not worth it here). */

extern void       _PySimd_hex_encode_generic(
    const uint8_t *src, Py_ssize_t n, uint8_t *dst);
extern Py_ssize_t _PySimd_hex_decode_generic(
    const uint8_t *src, Py_ssize_t n, uint8_t *dst);
extern Py_ssize_t _PySimd_b64_encode_generic(
    const uint8_t *src, Py_ssize_t n, uint8_t *dst);
extern Py_ssize_t _PySimd_b64_decode_generic(
    const uint8_t *src, Py_ssize_t n, uint8_t *dst);

#ifdef _Py_SIMD_HAVE_X86_SSE41
extern void       _PySimd_hex_encode_x86_sse41(
    const uint8_t *src, Py_ssize_t n, uint8_t *dst);
extern Py_ssize_t _PySimd_hex_decode_x86_sse41(
    const uint8_t *src, Py_ssize_t n, uint8_t *dst);
extern Py_ssize_t _PySimd_b64_encode_x86_sse41(
    const uint8_t *src, Py_ssize_t n, uint8_t *dst);
extern Py_ssize_t _PySimd_b64_decode_x86_sse41(
    const uint8_t *src, Py_ssize_t n, uint8_t *dst);
#endif

#ifdef _Py_SIMD_HAVE_X86_AVX2
extern void       _PySimd_hex_encode_x86_avx2(
    const uint8_t *src, Py_ssize_t n, uint8_t *dst);
extern Py_ssize_t _PySimd_hex_decode_x86_avx2(
    const uint8_t *src, Py_ssize_t n, uint8_t *dst);
extern Py_ssize_t _PySimd_b64_encode_x86_avx2(
    const uint8_t *src, Py_ssize_t n, uint8_t *dst);
extern Py_ssize_t _PySimd_b64_decode_x86_avx2(
    const uint8_t *src, Py_ssize_t n, uint8_t *dst);
#endif

#ifdef _Py_SIMD_HAVE_X86_AVX512BWVL
extern void       _PySimd_hex_encode_x86_avx512bwvl(
    const uint8_t *src, Py_ssize_t n, uint8_t *dst);
extern Py_ssize_t _PySimd_hex_decode_x86_avx512bwvl(
    const uint8_t *src, Py_ssize_t n, uint8_t *dst);
extern Py_ssize_t _PySimd_b64_encode_x86_avx512bwvl(
    const uint8_t *src, Py_ssize_t n, uint8_t *dst);
extern Py_ssize_t _PySimd_b64_decode_x86_avx512bwvl(
    const uint8_t *src, Py_ssize_t n, uint8_t *dst);
#endif

#ifdef _Py_SIMD_HAVE_X86_AVX512VBMI
/* VBMI overrides hex_encode (vpermt2b interleave) and the base64 codec
 * (vpmultishiftqb / vpermb).  Other ops inherit the AVX-512 BW+VL
 * implementations. */
extern void       _PySimd_hex_encode_x86_avx512vbmi(
    const uint8_t *src, Py_ssize_t n, uint8_t *dst);
extern Py_ssize_t _PySimd_b64_encode_x86_avx512vbmi(
    const uint8_t *src, Py_ssize_t n, uint8_t *dst);
extern Py_ssize_t _PySimd_b64_decode_x86_avx512vbmi(
    const uint8_t *src, Py_ssize_t n, uint8_t *dst);
extern int        _PySimd_bytes_translate_x86_avx512vbmi(
    const uint8_t *src, Py_ssize_t n, const uint8_t *table, uint8_t *dst);
/* The _delete variant additionally requires AVX-512 VBMI2 (for
 * vpcompressb).  Caller checks `__builtin_cpu_supports("avx512vbmi2")`
 * before installing this kernel; otherwise the generic scalar is used. */
extern Py_ssize_t _PySimd_bytes_translate_delete_x86_avx512vbmi(
    const uint8_t *src, Py_ssize_t n, const uint8_t *table,
    const uint8_t *keep_mask, uint8_t *dst);
#endif

extern int _PySimd_bytes_translate_generic(
    const uint8_t *src, Py_ssize_t n, const uint8_t *table, uint8_t *dst);
extern Py_ssize_t _PySimd_bytes_translate_delete_generic(
    const uint8_t *src, Py_ssize_t n, const uint8_t *table,
    const uint8_t *keep_mask, uint8_t *dst);
extern void _PySimd_bytes_lower_generic(
    const uint8_t *src, Py_ssize_t n, uint8_t *dst);
extern void _PySimd_bytes_upper_generic(
    const uint8_t *src, Py_ssize_t n, uint8_t *dst);
extern Py_ssize_t _PySimd_json_scan_string_generic(
    const uint8_t *src, Py_ssize_t n, int strict);
extern Py_ssize_t _PySimd_json_scan_string_ucs2_generic(
    const uint16_t *src, Py_ssize_t n, int strict);
extern Py_ssize_t _PySimd_json_scan_string_ucs4_generic(
    const uint32_t *src, Py_ssize_t n, int strict);
extern Py_ssize_t _PySimd_json_escape_scan_ascii_generic(
    const uint8_t *src, Py_ssize_t n);
extern Py_ssize_t _PySimd_json_escape_scan_ascii_ucs2_generic(
    const uint16_t *src, Py_ssize_t n);
extern Py_ssize_t _PySimd_json_escape_scan_ascii_ucs4_generic(
    const uint32_t *src, Py_ssize_t n);
extern Py_ssize_t _PySimd_html_escape_scan_generic(
    const uint8_t *src, Py_ssize_t n, int quote);
extern Py_ssize_t _PySimd_html_escape_scan_ucs2_generic(
    const uint16_t *src, Py_ssize_t n, int quote);
extern Py_ssize_t _PySimd_html_escape_scan_ucs4_generic(
    const uint32_t *src, Py_ssize_t n, int quote);
extern Py_ssize_t _PySimd_csv_field_scan_generic(
    const uint8_t *src, Py_ssize_t n,
    uint8_t delim, uint8_t escape, int has_escape);
extern Py_ssize_t _PySimd_csv_field_scan_ucs2_generic(
    const uint16_t *src, Py_ssize_t n,
    uint16_t delim, uint16_t escape, int has_escape);
extern Py_ssize_t _PySimd_csv_field_scan_ucs4_generic(
    const uint32_t *src, Py_ssize_t n,
    uint32_t delim, uint32_t escape, int has_escape);
extern Py_ssize_t _PySimd_csv_quoted_field_scan_generic(
    const uint8_t *src, Py_ssize_t n,
    uint8_t quote, uint8_t escape, int has_escape);
extern Py_ssize_t _PySimd_csv_quoted_field_scan_ucs2_generic(
    const uint16_t *src, Py_ssize_t n,
    uint16_t quote, uint16_t escape, int has_escape);
extern Py_ssize_t _PySimd_csv_quoted_field_scan_ucs4_generic(
    const uint32_t *src, Py_ssize_t n,
    uint32_t quote, uint32_t escape, int has_escape);
extern Py_ssize_t _PySimd_url_quote_scan_bitmap_generic(
    const uint8_t *src, Py_ssize_t n,
    const uint8_t *bitmap_lo, const uint8_t *bitmap_hi);

#ifdef _Py_SIMD_HAVE_X86_AVX2
extern void _PySimd_bytes_lower_x86_avx2(
    const uint8_t *src, Py_ssize_t n, uint8_t *dst);
extern void _PySimd_bytes_upper_x86_avx2(
    const uint8_t *src, Py_ssize_t n, uint8_t *dst);
extern Py_ssize_t _PySimd_json_scan_string_x86_avx2(
    const uint8_t *src, Py_ssize_t n, int strict);
extern Py_ssize_t _PySimd_json_scan_string_ucs2_x86_avx2(
    const uint16_t *src, Py_ssize_t n, int strict);
extern Py_ssize_t _PySimd_json_scan_string_ucs4_x86_avx2(
    const uint32_t *src, Py_ssize_t n, int strict);
extern Py_ssize_t _PySimd_json_escape_scan_ascii_x86_avx2(
    const uint8_t *src, Py_ssize_t n);
extern Py_ssize_t _PySimd_json_escape_scan_ascii_ucs2_x86_avx2(
    const uint16_t *src, Py_ssize_t n);
extern Py_ssize_t _PySimd_json_escape_scan_ascii_ucs4_x86_avx2(
    const uint32_t *src, Py_ssize_t n);
extern Py_ssize_t _PySimd_html_escape_scan_x86_avx2(
    const uint8_t *src, Py_ssize_t n, int quote);
extern Py_ssize_t _PySimd_html_escape_scan_ucs2_x86_avx2(
    const uint16_t *src, Py_ssize_t n, int quote);
extern Py_ssize_t _PySimd_html_escape_scan_ucs4_x86_avx2(
    const uint32_t *src, Py_ssize_t n, int quote);
extern Py_ssize_t _PySimd_csv_field_scan_x86_avx2(
    const uint8_t *src, Py_ssize_t n,
    uint8_t delim, uint8_t escape, int has_escape);
extern Py_ssize_t _PySimd_csv_field_scan_ucs2_x86_avx2(
    const uint16_t *src, Py_ssize_t n,
    uint16_t delim, uint16_t escape, int has_escape);
extern Py_ssize_t _PySimd_csv_field_scan_ucs4_x86_avx2(
    const uint32_t *src, Py_ssize_t n,
    uint32_t delim, uint32_t escape, int has_escape);
extern Py_ssize_t _PySimd_csv_quoted_field_scan_x86_avx2(
    const uint8_t *src, Py_ssize_t n,
    uint8_t quote, uint8_t escape, int has_escape);
extern Py_ssize_t _PySimd_csv_quoted_field_scan_ucs2_x86_avx2(
    const uint16_t *src, Py_ssize_t n,
    uint16_t quote, uint16_t escape, int has_escape);
extern Py_ssize_t _PySimd_csv_quoted_field_scan_ucs4_x86_avx2(
    const uint32_t *src, Py_ssize_t n,
    uint32_t quote, uint32_t escape, int has_escape);
extern Py_ssize_t _PySimd_url_quote_scan_bitmap_x86_avx2(
    const uint8_t *src, Py_ssize_t n,
    const uint8_t *bitmap_lo, const uint8_t *bitmap_hi);
#endif

#ifdef _Py_SIMD_HAVE_X86_AVX512BWVL
extern void _PySimd_bytes_lower_x86_avx512bwvl(
    const uint8_t *src, Py_ssize_t n, uint8_t *dst);
extern void _PySimd_bytes_upper_x86_avx512bwvl(
    const uint8_t *src, Py_ssize_t n, uint8_t *dst);
extern Py_ssize_t _PySimd_json_scan_string_x86_avx512bwvl(
    const uint8_t *src, Py_ssize_t n, int strict);
extern Py_ssize_t _PySimd_json_scan_string_ucs2_x86_avx512bwvl(
    const uint16_t *src, Py_ssize_t n, int strict);
extern Py_ssize_t _PySimd_json_scan_string_ucs4_x86_avx512bwvl(
    const uint32_t *src, Py_ssize_t n, int strict);
extern Py_ssize_t _PySimd_json_escape_scan_ascii_x86_avx512bwvl(
    const uint8_t *src, Py_ssize_t n);
extern Py_ssize_t _PySimd_json_escape_scan_ascii_ucs2_x86_avx512bwvl(
    const uint16_t *src, Py_ssize_t n);
extern Py_ssize_t _PySimd_json_escape_scan_ascii_ucs4_x86_avx512bwvl(
    const uint32_t *src, Py_ssize_t n);
extern Py_ssize_t _PySimd_html_escape_scan_x86_avx512bwvl(
    const uint8_t *src, Py_ssize_t n, int quote);
extern Py_ssize_t _PySimd_html_escape_scan_ucs2_x86_avx512bwvl(
    const uint16_t *src, Py_ssize_t n, int quote);
extern Py_ssize_t _PySimd_html_escape_scan_ucs4_x86_avx512bwvl(
    const uint32_t *src, Py_ssize_t n, int quote);
extern Py_ssize_t _PySimd_csv_field_scan_x86_avx512bwvl(
    const uint8_t *src, Py_ssize_t n,
    uint8_t delim, uint8_t escape, int has_escape);
extern Py_ssize_t _PySimd_csv_field_scan_ucs2_x86_avx512bwvl(
    const uint16_t *src, Py_ssize_t n,
    uint16_t delim, uint16_t escape, int has_escape);
extern Py_ssize_t _PySimd_csv_field_scan_ucs4_x86_avx512bwvl(
    const uint32_t *src, Py_ssize_t n,
    uint32_t delim, uint32_t escape, int has_escape);
extern Py_ssize_t _PySimd_csv_quoted_field_scan_x86_avx512bwvl(
    const uint8_t *src, Py_ssize_t n,
    uint8_t quote, uint8_t escape, int has_escape);
extern Py_ssize_t _PySimd_csv_quoted_field_scan_ucs2_x86_avx512bwvl(
    const uint16_t *src, Py_ssize_t n,
    uint16_t quote, uint16_t escape, int has_escape);
extern Py_ssize_t _PySimd_csv_quoted_field_scan_ucs4_x86_avx512bwvl(
    const uint32_t *src, Py_ssize_t n,
    uint32_t quote, uint32_t escape, int has_escape);
extern Py_ssize_t _PySimd_url_quote_scan_bitmap_x86_avx512bwvl(
    const uint8_t *src, Py_ssize_t n,
    const uint8_t *bitmap_lo, const uint8_t *bitmap_hi);
#endif


#ifdef __cplusplus
}
#endif
#endif /* !Py_INTERNAL_SIMD_H */
