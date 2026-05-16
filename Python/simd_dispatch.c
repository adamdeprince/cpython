/* SIMD backend dispatch.
 *
 * Picks a SIMD backend at interpreter startup based on CPU detection
 * and user override (`-X simd=` / `PYTHONSIMD`), then populates the
 * `_Py_SIMD` vtable with that backend's kernels.  Hot-path callers
 * use the vtable directly; no per-call CPU checks. */

#include "Python.h"
#include "pycore_initconfig.h"   // _PyStatus_OK, _PyStatus_ERR
#include "pycore_simd.h"

#include <string.h>
#include <strings.h>             // strcasecmp
#include <stdio.h>
#include <stdlib.h>
#include <wchar.h>


#if defined(__linux__) && (defined(__aarch64__) \
                            || defined(__loongarch__) \
                            || defined(__powerpc64__) || defined(__ppc64__) \
                            || defined(__riscv))
#  include <sys/auxv.h>
#  if defined(__aarch64__) || defined(__loongarch__) || defined(__riscv)
#    include <asm/hwcap.h>
#  endif
#  if defined(__powerpc64__) || defined(__ppc64__)
#    include <asm/cputable.h>
#  endif
#endif


/* ------------------------------------------------------------------ *
 *  Global dispatch table — statically initialized to the safe       *
 *  generic backend so that any code running before `_PySimd_Init`   *
 *  still gets a correct kernel.                                     *
 * ------------------------------------------------------------------ */

_Py_SIMD_Dispatch _Py_SIMD = {
    .selected = Py_SIMD_GENERIC,
    .ascii = {
        .ascii_decode = _PySimd_ascii_decode_generic,
        .find_first_nonascii = _PySimd_find_first_nonascii_generic,
        .utf8_validate = _PySimd_utf8_validate_generic,
    },
    .swiss = {
        .match_h2 = _PySimd_swiss_match_h2_generic,
        .match_empty = _PySimd_swiss_match_empty_generic,
        .match_empty_or_deleted = _PySimd_swiss_match_empty_or_deleted_generic,
    },
    .codec = {
        .hex_encode = _PySimd_hex_encode_generic,
        .hex_decode = _PySimd_hex_decode_generic,
        .b64_encode = _PySimd_b64_encode_generic,
        .b64_decode = _PySimd_b64_decode_generic,
    },
    .bytes = {
        .translate = _PySimd_bytes_translate_generic,
        .translate_delete = _PySimd_bytes_translate_delete_generic,
        .lower = _PySimd_bytes_lower_generic,
        .upper = _PySimd_bytes_upper_generic,
    },
    .json = {
        .scan_string = _PySimd_json_scan_string_generic,
        .scan_string_ucs2 = _PySimd_json_scan_string_ucs2_generic,
        .scan_string_ucs4 = _PySimd_json_scan_string_ucs4_generic,
        .escape_scan_ascii = _PySimd_json_escape_scan_ascii_generic,
        .escape_scan_ascii_ucs2 = _PySimd_json_escape_scan_ascii_ucs2_generic,
        .escape_scan_ascii_ucs4 = _PySimd_json_escape_scan_ascii_ucs4_generic,
    },
    .html = {
        .escape_scan = _PySimd_html_escape_scan_generic,
        .escape_scan_ucs2 = _PySimd_html_escape_scan_ucs2_generic,
        .escape_scan_ucs4 = _PySimd_html_escape_scan_ucs4_generic,
    },
    .csv = {
        .field_scan = _PySimd_csv_field_scan_generic,
        .field_scan_ucs2 = _PySimd_csv_field_scan_ucs2_generic,
        .field_scan_ucs4 = _PySimd_csv_field_scan_ucs4_generic,
        .quoted_field_scan = _PySimd_csv_quoted_field_scan_generic,
        .quoted_field_scan_ucs2 = _PySimd_csv_quoted_field_scan_ucs2_generic,
        .quoted_field_scan_ucs4 = _PySimd_csv_quoted_field_scan_ucs4_generic,
    },
    .url = {
        .quote_scan_bitmap = _PySimd_url_quote_scan_bitmap_generic,
    },
};


/* ------------------------------------------------------------------ *
 *  Backend metadata table                                           *
 * ------------------------------------------------------------------ */

typedef struct {
    Py_SIMDKind kind;
    const char *name;       /* canonical long name */
    const char *alias;      /* short alias (or NULL) */
} BackendInfo;

static const BackendInfo backends[] = {
    {Py_SIMD_NONE,            "none",              NULL},
    {Py_SIMD_GENERIC,         "generic",           NULL},
    {Py_SIMD_X86_SSE2,        "x86_sse2",          "sse2"},
    {Py_SIMD_X86_SSE41,       "x86_sse41",         "sse4"},
    {Py_SIMD_X86_AVX,         "x86_avx",           "avx"},
    {Py_SIMD_X86_AVX2,        "x86_avx2",          "avx2"},
    {Py_SIMD_X86_AVX512F,     "x86_avx512f",       NULL},
    {Py_SIMD_X86_AVX512BWVL,  "x86_avx512bwvl",    "avx512"},
    {Py_SIMD_X86_AVX512VBMI,  "x86_avx512vbmi",    "vbmi"},
    {Py_SIMD_AARCH64_NEON,    "aarch64_neon",      "neon"},
    {Py_SIMD_AARCH64_SVE,     "aarch64_sve",       "sve"},
    {Py_SIMD_AARCH64_SVE2,    "aarch64_sve2",      "sve2"},
    {Py_SIMD_PPC64_VSX,       "ppc64_vsx",         "vsx"},
    {Py_SIMD_RISCV_RVV,       "riscv_rvv",         "rvv"},
    {Py_SIMD_LOONGARCH_LSX,   "loongarch_lsx",     "lsx"},
    {Py_SIMD_LOONGARCH_LASX,  "loongarch_lasx",    "lasx"},
};

#define N_BACKENDS  ((int)(sizeof(backends) / sizeof(backends[0])))


const char *
_PySimd_KindName(Py_SIMDKind kind)
{
    for (int i = 0; i < N_BACKENDS; i++) {
        if (backends[i].kind == kind) {
            return backends[i].name;
        }
    }
    return "unknown";
}


Py_SIMDKind
_PySimd_KindFromName(const char *name)
{
    if (name == NULL || name[0] == '\0') {
        return _PY_SIMD_UNKNOWN;
    }
    if (strcasecmp(name, "auto") == 0) {
        return _PY_SIMD_AUTO;
    }
    for (int i = 0; i < N_BACKENDS; i++) {
        if (strcasecmp(name, backends[i].name) == 0) {
            return backends[i].kind;
        }
        if (backends[i].alias != NULL
            && strcasecmp(name, backends[i].alias) == 0) {
            return backends[i].kind;
        }
    }
    return _PY_SIMD_UNKNOWN;
}


/* ------------------------------------------------------------------ *
 *  Compile-time availability                                        *
 * ------------------------------------------------------------------ */

int
_PySimd_IsCompiled(Py_SIMDKind kind)
{
    switch (kind) {
        case Py_SIMD_NONE:
        case Py_SIMD_GENERIC:
            return 1;
#ifdef _Py_SIMD_HAVE_X86_SSE2
        case Py_SIMD_X86_SSE2:        return 1;
#endif
#ifdef _Py_SIMD_HAVE_X86_SSE41
        case Py_SIMD_X86_SSE41:       return 1;
#endif
#ifdef _Py_SIMD_HAVE_X86_AVX
        case Py_SIMD_X86_AVX:         return 1;
#endif
#ifdef _Py_SIMD_HAVE_X86_AVX2
        case Py_SIMD_X86_AVX2:        return 1;
#endif
#ifdef _Py_SIMD_HAVE_X86_AVX512F
        case Py_SIMD_X86_AVX512F:     return 1;
#endif
#ifdef _Py_SIMD_HAVE_X86_AVX512BWVL
        case Py_SIMD_X86_AVX512BWVL:  return 1;
#endif
#ifdef _Py_SIMD_HAVE_X86_AVX512VBMI
        case Py_SIMD_X86_AVX512VBMI:  return 1;
#endif
#ifdef _Py_SIMD_HAVE_AARCH64_NEON
        case Py_SIMD_AARCH64_NEON:    return 1;
#endif
#ifdef _Py_SIMD_HAVE_AARCH64_SVE
        case Py_SIMD_AARCH64_SVE:     return 1;
#endif
#ifdef _Py_SIMD_HAVE_AARCH64_SVE2
        case Py_SIMD_AARCH64_SVE2:    return 1;
#endif
#ifdef _Py_SIMD_HAVE_PPC64_VSX
        case Py_SIMD_PPC64_VSX:       return 1;
#endif
#ifdef _Py_SIMD_HAVE_RISCV_RVV
        case Py_SIMD_RISCV_RVV:       return 1;
#endif
#ifdef _Py_SIMD_HAVE_LOONGARCH_LSX
        case Py_SIMD_LOONGARCH_LSX:   return 1;
#endif
#ifdef _Py_SIMD_HAVE_LOONGARCH_LASX
        case Py_SIMD_LOONGARCH_LASX:  return 1;
#endif
        default:
            return 0;
    }
}


/* ------------------------------------------------------------------ *
 *  Runtime availability                                             *
 * ------------------------------------------------------------------ */

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#  define _PY_SIMD_X86 1
#endif

#if defined(_PY_SIMD_X86) && (defined(__GNUC__) || defined(__clang__))
#include <cpuid.h>

/* __builtin_cpu_supports() requires a string literal (the compiler
 * inlines the feature bit), so we can't have a single runtime helper.
 * Each x86 branch in `_PySimd_IsAvailable` inlines its own call. */
#define X86_INIT()  (__builtin_cpu_init(), 1)

/* Returns 1 if the running CPU is on a known-bad list for AVX-512
 * frequency throttling — server Skylake-derived parts that drop core
 * clocks substantially when 512-bit FMA units engage.  On those parts
 * AVX-512 is often a net loss for short bursts of work, so auto-detect
 * downgrades to AVX2.
 *
 * Explicit `-X simd=avx512` still selects AVX-512: this only affects
 * the implicit "auto" choice. */
static int
x86_avx512_downclocks(void)
{
    unsigned int eax, ebx, ecx, edx;
    char vendor[13] = {0};

    if (!__get_cpuid(0, &eax, &ebx, &ecx, &edx)) {
        return 0;
    }
    /* Vendor string layout: EBX, EDX, ECX. */
    memcpy(&vendor[0], &ebx, 4);
    memcpy(&vendor[4], &edx, 4);
    memcpy(&vendor[8], &ecx, 4);

    /* AMD AVX-512 implementations (Zen4, Zen5) double-pump 256-bit units
     * and don't suffer the same throttling, so leave them alone. */
    if (strcmp(vendor, "GenuineIntel") != 0) {
        return 0;
    }

    if (!__get_cpuid(1, &eax, &ebx, &ecx, &edx)) {
        return 0;
    }
    int family    = (eax >> 8) & 0xF;
    int model     = (eax >> 4) & 0xF;
    int ext_model = (eax >> 16) & 0xF;
    if (family == 0x6 || family == 0xF) {
        model |= (ext_model << 4);
    }
    if (family == 0xF) {
        family += (eax >> 20) & 0xFF;
    }
    if (family != 6) {
        return 0;
    }

    /* Models known to incur substantial AVX-512 license throttling.
     *
     * 0x55 = Skylake-X / Cascade Lake-X / Cooper Lake-X (server)
     * 0x66 = Cannon Lake (rare, mobile, never widely shipped)
     * 0x6A, 0x6C = Ice Lake server (Sunny Cove, less severe but
     *              still measurable on sustained 512-bit FMA)
     *
     * Tiger Lake / Rocket Lake / Alder Lake / Sapphire Rapids and
     * newer are excluded — their 512-bit ops run at near-baseline
     * frequency. AMD parts likewise excluded above by vendor check. */
    switch (model) {
        case 0x55:
        case 0x66:
        case 0x6A:
        case 0x6C:
            return 1;
        default:
            return 0;
    }
}
#endif

int
_PySimd_IsAvailable(Py_SIMDKind kind)
{
    if (!_PySimd_IsCompiled(kind)) {
        return 0;
    }
    switch (kind) {
        case Py_SIMD_NONE:
        case Py_SIMD_GENERIC:
            return 1;

#if defined(_PY_SIMD_X86) && (defined(__GNUC__) || defined(__clang__))
        case Py_SIMD_X86_SSE2:
            return X86_INIT() && __builtin_cpu_supports("sse2");
        case Py_SIMD_X86_SSE41:
            return X86_INIT() && __builtin_cpu_supports("sse4.1");
        case Py_SIMD_X86_AVX:
            return X86_INIT() && __builtin_cpu_supports("avx");
        case Py_SIMD_X86_AVX2:
            return X86_INIT() && __builtin_cpu_supports("avx2");
        case Py_SIMD_X86_AVX512F:
            return X86_INIT() && __builtin_cpu_supports("avx512f");
        case Py_SIMD_X86_AVX512BWVL:
            return X86_INIT()
                && __builtin_cpu_supports("avx512f")
                && __builtin_cpu_supports("avx512bw")
                && __builtin_cpu_supports("avx512vl");
        case Py_SIMD_X86_AVX512VBMI:
            return X86_INIT()
                && __builtin_cpu_supports("avx512f")
                && __builtin_cpu_supports("avx512bw")
                && __builtin_cpu_supports("avx512vl")
                && __builtin_cpu_supports("avx512vbmi");
#else
        case Py_SIMD_X86_SSE2:
        case Py_SIMD_X86_SSE41:
        case Py_SIMD_X86_AVX:
        case Py_SIMD_X86_AVX2:
        case Py_SIMD_X86_AVX512F:
        case Py_SIMD_X86_AVX512BWVL:
        case Py_SIMD_X86_AVX512VBMI:
            return 0;
#endif

#if defined(__linux__) && defined(__aarch64__)
        case Py_SIMD_AARCH64_NEON:
#  ifdef HWCAP_ASIMD
            return (getauxval(AT_HWCAP) & HWCAP_ASIMD) != 0;
#  else
            return 0;
#  endif
        case Py_SIMD_AARCH64_SVE:
#  ifdef HWCAP_SVE
            return (getauxval(AT_HWCAP) & HWCAP_SVE) != 0;
#  else
            return 0;
#  endif
        case Py_SIMD_AARCH64_SVE2:
#  if defined(HWCAP_SVE) && defined(HWCAP2_SVE2)
            return ((getauxval(AT_HWCAP) & HWCAP_SVE) != 0)
                && ((getauxval(AT_HWCAP2) & HWCAP2_SVE2) != 0);
#  else
            return 0;
#  endif
#elif defined(__APPLE__) && defined(__aarch64__)
        case Py_SIMD_AARCH64_NEON:    return 1;  /* baseline on Apple Silicon */
        case Py_SIMD_AARCH64_SVE:     return 0;
        case Py_SIMD_AARCH64_SVE2:    return 0;
#else
        case Py_SIMD_AARCH64_NEON:
        case Py_SIMD_AARCH64_SVE:
        case Py_SIMD_AARCH64_SVE2:
            return 0;
#endif

#if defined(__linux__) && (defined(__powerpc64__) || defined(__ppc64__))
        case Py_SIMD_PPC64_VSX:
#  ifdef PPC_FEATURE_HAS_VSX
            return (getauxval(AT_HWCAP) & PPC_FEATURE_HAS_VSX) != 0;
#  else
            return 0;
#  endif
#else
        case Py_SIMD_PPC64_VSX:       return 0;
#endif

#if defined(__linux__) && defined(__riscv)
        case Py_SIMD_RISCV_RVV:
#  ifdef COMPAT_HWCAP_ISA_V
            return (getauxval(AT_HWCAP) & COMPAT_HWCAP_ISA_V) != 0;
#  else
            return 0;
#  endif
#else
        case Py_SIMD_RISCV_RVV:       return 0;
#endif

#if defined(__linux__) && defined(__loongarch__)
        case Py_SIMD_LOONGARCH_LSX:
#  ifdef HWCAP_LOONGARCH_LSX
            return (getauxval(AT_HWCAP) & HWCAP_LOONGARCH_LSX) != 0;
#  else
            return 0;
#  endif
        case Py_SIMD_LOONGARCH_LASX:
#  ifdef HWCAP_LOONGARCH_LASX
            return (getauxval(AT_HWCAP) & HWCAP_LOONGARCH_LASX) != 0;
#  else
            return 0;
#  endif
#else
        case Py_SIMD_LOONGARCH_LSX:
        case Py_SIMD_LOONGARCH_LASX:  return 0;
#endif

        default:
            return 0;
    }
}


/* ------------------------------------------------------------------ *
 *  Best-backend selection                                           *
 * ------------------------------------------------------------------ */

Py_SIMDKind
_PySimd_DetectBest(void)
{
    /* Priority order: highest-throughput first.  We never auto-select
     * Py_SIMD_NONE; that's a debugging override only. */
    static const Py_SIMDKind priority[] = {
        Py_SIMD_X86_AVX512VBMI,
        Py_SIMD_X86_AVX512BWVL,
        Py_SIMD_X86_AVX512F,
        Py_SIMD_X86_AVX2,
        Py_SIMD_X86_AVX,
        Py_SIMD_X86_SSE41,
        Py_SIMD_X86_SSE2,
        Py_SIMD_AARCH64_SVE2,
        Py_SIMD_AARCH64_SVE,
        Py_SIMD_AARCH64_NEON,
        Py_SIMD_PPC64_VSX,
        Py_SIMD_RISCV_RVV,
        Py_SIMD_LOONGARCH_LASX,
        Py_SIMD_LOONGARCH_LSX,
        Py_SIMD_GENERIC,
    };

#if defined(_PY_SIMD_X86) && (defined(__GNUC__) || defined(__clang__))
    const int avoid_avx512 = x86_avx512_downclocks();
#else
    const int avoid_avx512 = 0;
#endif

    for (size_t i = 0; i < sizeof(priority) / sizeof(priority[0]); i++) {
        Py_SIMDKind k = priority[i];
        if (avoid_avx512
            && (k == Py_SIMD_X86_AVX512F
                || k == Py_SIMD_X86_AVX512BWVL
                || k == Py_SIMD_X86_AVX512VBMI))
        {
            continue;
        }
        if (_PySimd_IsCompiled(k) && _PySimd_IsAvailable(k)) {
            return k;
        }
    }
    return Py_SIMD_GENERIC;
}


/* ------------------------------------------------------------------ *
 *  Vtable population                                                *
 * ------------------------------------------------------------------ */

static void
install_backend(Py_SIMDKind kind)
{
    /* Default everything to generic; backends override only what they have. */
    _Py_SIMD.ascii.ascii_decode = _PySimd_ascii_decode_generic;
    _Py_SIMD.ascii.find_first_nonascii = _PySimd_find_first_nonascii_generic;
    _Py_SIMD.ascii.utf8_validate = _PySimd_utf8_validate_generic;
    _Py_SIMD.swiss.match_h2 = _PySimd_swiss_match_h2_generic;
    _Py_SIMD.swiss.match_empty = _PySimd_swiss_match_empty_generic;
    _Py_SIMD.swiss.match_empty_or_deleted =
        _PySimd_swiss_match_empty_or_deleted_generic;
    _Py_SIMD.codec.hex_encode = _PySimd_hex_encode_generic;
    _Py_SIMD.codec.hex_decode = _PySimd_hex_decode_generic;
    _Py_SIMD.codec.b64_encode = _PySimd_b64_encode_generic;
    _Py_SIMD.codec.b64_decode = _PySimd_b64_decode_generic;
    _Py_SIMD.bytes.translate = _PySimd_bytes_translate_generic;
    _Py_SIMD.bytes.translate_delete = _PySimd_bytes_translate_delete_generic;
    _Py_SIMD.bytes.lower = _PySimd_bytes_lower_generic;
    _Py_SIMD.bytes.upper = _PySimd_bytes_upper_generic;
    _Py_SIMD.json.scan_string = _PySimd_json_scan_string_generic;
    _Py_SIMD.json.scan_string_ucs2 = _PySimd_json_scan_string_ucs2_generic;
    _Py_SIMD.json.scan_string_ucs4 = _PySimd_json_scan_string_ucs4_generic;
    _Py_SIMD.json.escape_scan_ascii = _PySimd_json_escape_scan_ascii_generic;
    _Py_SIMD.json.escape_scan_ascii_ucs2 =
        _PySimd_json_escape_scan_ascii_ucs2_generic;
    _Py_SIMD.json.escape_scan_ascii_ucs4 =
        _PySimd_json_escape_scan_ascii_ucs4_generic;
    _Py_SIMD.html.escape_scan = _PySimd_html_escape_scan_generic;
    _Py_SIMD.html.escape_scan_ucs2 = _PySimd_html_escape_scan_ucs2_generic;
    _Py_SIMD.html.escape_scan_ucs4 = _PySimd_html_escape_scan_ucs4_generic;
    _Py_SIMD.csv.field_scan = _PySimd_csv_field_scan_generic;
    _Py_SIMD.csv.field_scan_ucs2 = _PySimd_csv_field_scan_ucs2_generic;
    _Py_SIMD.csv.field_scan_ucs4 = _PySimd_csv_field_scan_ucs4_generic;
    _Py_SIMD.csv.quoted_field_scan = _PySimd_csv_quoted_field_scan_generic;
    _Py_SIMD.csv.quoted_field_scan_ucs2 =
        _PySimd_csv_quoted_field_scan_ucs2_generic;
    _Py_SIMD.csv.quoted_field_scan_ucs4 =
        _PySimd_csv_quoted_field_scan_ucs4_generic;
    _Py_SIMD.url.quote_scan_bitmap = _PySimd_url_quote_scan_bitmap_generic;

    /* Swiss probe: 16-byte groups don't benefit from wider vectors per
     * call, so every x86 backend that has SSE2 uses the SSE2 kernels. */
#ifdef _Py_SIMD_HAVE_X86_SSE2
    if (kind == Py_SIMD_X86_SSE2 || kind == Py_SIMD_X86_SSE41
        || kind == Py_SIMD_X86_AVX || kind == Py_SIMD_X86_AVX2
        || kind == Py_SIMD_X86_AVX512F || kind == Py_SIMD_X86_AVX512BWVL)
    {
        _Py_SIMD.swiss.match_h2 = _PySimd_swiss_match_h2_x86_sse2;
        _Py_SIMD.swiss.match_empty = _PySimd_swiss_match_empty_x86_sse2;
        _Py_SIMD.swiss.match_empty_or_deleted =
            _PySimd_swiss_match_empty_or_deleted_x86_sse2;
    }
#endif

    switch (kind) {
        case Py_SIMD_NONE:
        case Py_SIMD_GENERIC:
            break;
#ifdef _Py_SIMD_HAVE_X86_SSE41
        case Py_SIMD_X86_SSE41:
            _Py_SIMD.codec.hex_encode = _PySimd_hex_encode_x86_sse41;
            _Py_SIMD.codec.hex_decode = _PySimd_hex_decode_x86_sse41;
            _Py_SIMD.codec.b64_encode = _PySimd_b64_encode_x86_sse41;
            _Py_SIMD.codec.b64_decode = _PySimd_b64_decode_x86_sse41;
            break;
#endif
#ifdef _Py_SIMD_HAVE_X86_AVX2
        case Py_SIMD_X86_AVX2:
            _Py_SIMD.ascii.ascii_decode = _PySimd_ascii_decode_x86_avx2;
            _Py_SIMD.ascii.find_first_nonascii =
                _PySimd_find_first_nonascii_x86_avx2;
            _Py_SIMD.ascii.utf8_validate = _PySimd_utf8_validate_x86_avx2;
            _Py_SIMD.bytes.lower = _PySimd_bytes_lower_x86_avx2;
            _Py_SIMD.bytes.upper = _PySimd_bytes_upper_x86_avx2;
            _Py_SIMD.json.scan_string = _PySimd_json_scan_string_x86_avx2;
            _Py_SIMD.json.scan_string_ucs2 =
                _PySimd_json_scan_string_ucs2_x86_avx2;
            _Py_SIMD.json.scan_string_ucs4 =
                _PySimd_json_scan_string_ucs4_x86_avx2;
            _Py_SIMD.json.escape_scan_ascii =
                _PySimd_json_escape_scan_ascii_x86_avx2;
            _Py_SIMD.json.escape_scan_ascii_ucs2 =
                _PySimd_json_escape_scan_ascii_ucs2_x86_avx2;
            _Py_SIMD.json.escape_scan_ascii_ucs4 =
                _PySimd_json_escape_scan_ascii_ucs4_x86_avx2;
            _Py_SIMD.html.escape_scan = _PySimd_html_escape_scan_x86_avx2;
            _Py_SIMD.csv.field_scan = _PySimd_csv_field_scan_x86_avx2;
            _Py_SIMD.csv.field_scan_ucs2 =
                _PySimd_csv_field_scan_ucs2_x86_avx2;
            _Py_SIMD.csv.field_scan_ucs4 =
                _PySimd_csv_field_scan_ucs4_x86_avx2;
            _Py_SIMD.csv.quoted_field_scan =
                _PySimd_csv_quoted_field_scan_x86_avx2;
            _Py_SIMD.csv.quoted_field_scan_ucs2 =
                _PySimd_csv_quoted_field_scan_ucs2_x86_avx2;
            _Py_SIMD.csv.quoted_field_scan_ucs4 =
                _PySimd_csv_quoted_field_scan_ucs4_x86_avx2;
            _Py_SIMD.url.quote_scan_bitmap =
                _PySimd_url_quote_scan_bitmap_x86_avx2;
            _Py_SIMD.html.escape_scan_ucs2 =
                _PySimd_html_escape_scan_ucs2_x86_avx2;
            _Py_SIMD.html.escape_scan_ucs4 =
                _PySimd_html_escape_scan_ucs4_x86_avx2;
            _Py_SIMD.codec.hex_encode = _PySimd_hex_encode_x86_avx2;
            _Py_SIMD.codec.hex_decode = _PySimd_hex_decode_x86_avx2;
            _Py_SIMD.codec.b64_encode = _PySimd_b64_encode_x86_avx2;
            _Py_SIMD.codec.b64_decode = _PySimd_b64_decode_x86_avx2;
            break;
#endif
#ifdef _Py_SIMD_HAVE_X86_AVX512BWVL
        case Py_SIMD_X86_AVX512BWVL:
            /* AVX-512 BWVL kernels that beat AVX2 in measurements: */
            _Py_SIMD.ascii.ascii_decode = _PySimd_ascii_decode_x86_avx512bwvl;
            _Py_SIMD.ascii.find_first_nonascii =
                _PySimd_find_first_nonascii_x86_avx512bwvl;
            _Py_SIMD.json.scan_string = _PySimd_json_scan_string_x86_avx512bwvl;
            _Py_SIMD.json.scan_string_ucs2 =
                _PySimd_json_scan_string_ucs2_x86_avx512bwvl;
            _Py_SIMD.json.scan_string_ucs4 =
                _PySimd_json_scan_string_ucs4_x86_avx512bwvl;
            _Py_SIMD.json.escape_scan_ascii =
                _PySimd_json_escape_scan_ascii_x86_avx512bwvl;
            _Py_SIMD.json.escape_scan_ascii_ucs2 =
                _PySimd_json_escape_scan_ascii_ucs2_x86_avx512bwvl;
            _Py_SIMD.json.escape_scan_ascii_ucs4 =
                _PySimd_json_escape_scan_ascii_ucs4_x86_avx512bwvl;
            _Py_SIMD.html.escape_scan =
                _PySimd_html_escape_scan_x86_avx512bwvl;
            _Py_SIMD.html.escape_scan_ucs2 =
                _PySimd_html_escape_scan_ucs2_x86_avx512bwvl;
            _Py_SIMD.html.escape_scan_ucs4 =
                _PySimd_html_escape_scan_ucs4_x86_avx512bwvl;
            _Py_SIMD.csv.field_scan =
                _PySimd_csv_field_scan_x86_avx512bwvl;
            _Py_SIMD.csv.field_scan_ucs2 =
                _PySimd_csv_field_scan_ucs2_x86_avx512bwvl;
            _Py_SIMD.csv.field_scan_ucs4 =
                _PySimd_csv_field_scan_ucs4_x86_avx512bwvl;
            _Py_SIMD.csv.quoted_field_scan =
                _PySimd_csv_quoted_field_scan_x86_avx512bwvl;
            _Py_SIMD.csv.quoted_field_scan_ucs2 =
                _PySimd_csv_quoted_field_scan_ucs2_x86_avx512bwvl;
            _Py_SIMD.csv.quoted_field_scan_ucs4 =
                _PySimd_csv_quoted_field_scan_ucs4_x86_avx512bwvl;
            _Py_SIMD.url.quote_scan_bitmap =
                _PySimd_url_quote_scan_bitmap_x86_avx512bwvl;
            _Py_SIMD.codec.hex_decode = _PySimd_hex_decode_x86_avx512bwvl;
            /* AVX-512 BWVL kernels that LOSE or TIE AVX2 in measurements
             * — route to the AVX2 kernel instead so we don't pay
             * AVX-512 frequency-throttling overhead for no benefit.
             *   - hex_encode: BWVL's 8 × vmovdqu lane fixup is slower
             *     than AVX2's 256-bit interleave (see BENCHMARKS.md).
             *   - bytes.lower/upper: BWVL's mask-blend has port pressure
             *     that AVX2's vpand/vpor sequence avoids.
             *   - b64 encode/decode: no BWVL-native impl — inherit AVX2.
             *   - utf8_validate: hybrid algorithm dominated by scalar
             *     codepoint validation; AVX2 SIMD scan is sufficient. */
#  ifdef _Py_SIMD_HAVE_X86_AVX2
            _Py_SIMD.ascii.utf8_validate = _PySimd_utf8_validate_x86_avx2;
            _Py_SIMD.bytes.lower = _PySimd_bytes_lower_x86_avx2;
            _Py_SIMD.bytes.upper = _PySimd_bytes_upper_x86_avx2;
            _Py_SIMD.codec.hex_encode = _PySimd_hex_encode_x86_avx2;
            _Py_SIMD.codec.b64_encode = _PySimd_b64_encode_x86_avx2;
            _Py_SIMD.codec.b64_decode = _PySimd_b64_decode_x86_avx2;
#  else
            /* No AVX2 in build: fall back to BWVL variants. */
            _Py_SIMD.bytes.lower = _PySimd_bytes_lower_x86_avx512bwvl;
            _Py_SIMD.bytes.upper = _PySimd_bytes_upper_x86_avx512bwvl;
            _Py_SIMD.codec.hex_encode = _PySimd_hex_encode_x86_avx512bwvl;
            _Py_SIMD.codec.b64_encode = _PySimd_b64_encode_x86_avx512bwvl;
            _Py_SIMD.codec.b64_decode = _PySimd_b64_decode_x86_avx512bwvl;
#  endif
            break;
#endif
#ifdef _Py_SIMD_HAVE_X86_AVX512VBMI
        case Py_SIMD_X86_AVX512VBMI:
            /* Inherit from BWVL or AVX2 per the measured-winner rule
             * (see install_backend for BWVL); override only kernels
             * where VBMI's specific primitives win:
             *   - b64 encode/decode: vpmultishiftqb + vpermb
             *   - bytes.translate: vpermt2b 4-way 256-byte lookup
             * VBMI hex_encode using vpermt2b was tried and lost to
             * AVX2 on Tiger Lake (port-5 saturation); use AVX2 instead. */
#  ifdef _Py_SIMD_HAVE_X86_AVX512BWVL
            _Py_SIMD.ascii.ascii_decode = _PySimd_ascii_decode_x86_avx512bwvl;
            _Py_SIMD.ascii.find_first_nonascii =
                _PySimd_find_first_nonascii_x86_avx512bwvl;
            _Py_SIMD.json.scan_string = _PySimd_json_scan_string_x86_avx512bwvl;
            _Py_SIMD.json.scan_string_ucs2 =
                _PySimd_json_scan_string_ucs2_x86_avx512bwvl;
            _Py_SIMD.json.scan_string_ucs4 =
                _PySimd_json_scan_string_ucs4_x86_avx512bwvl;
            _Py_SIMD.json.escape_scan_ascii =
                _PySimd_json_escape_scan_ascii_x86_avx512bwvl;
            _Py_SIMD.json.escape_scan_ascii_ucs2 =
                _PySimd_json_escape_scan_ascii_ucs2_x86_avx512bwvl;
            _Py_SIMD.json.escape_scan_ascii_ucs4 =
                _PySimd_json_escape_scan_ascii_ucs4_x86_avx512bwvl;
            _Py_SIMD.html.escape_scan =
                _PySimd_html_escape_scan_x86_avx512bwvl;
            _Py_SIMD.html.escape_scan_ucs2 =
                _PySimd_html_escape_scan_ucs2_x86_avx512bwvl;
            _Py_SIMD.html.escape_scan_ucs4 =
                _PySimd_html_escape_scan_ucs4_x86_avx512bwvl;
            _Py_SIMD.csv.field_scan =
                _PySimd_csv_field_scan_x86_avx512bwvl;
            _Py_SIMD.csv.field_scan_ucs2 =
                _PySimd_csv_field_scan_ucs2_x86_avx512bwvl;
            _Py_SIMD.csv.field_scan_ucs4 =
                _PySimd_csv_field_scan_ucs4_x86_avx512bwvl;
            _Py_SIMD.csv.quoted_field_scan =
                _PySimd_csv_quoted_field_scan_x86_avx512bwvl;
            _Py_SIMD.csv.quoted_field_scan_ucs2 =
                _PySimd_csv_quoted_field_scan_ucs2_x86_avx512bwvl;
            _Py_SIMD.csv.quoted_field_scan_ucs4 =
                _PySimd_csv_quoted_field_scan_ucs4_x86_avx512bwvl;
            _Py_SIMD.url.quote_scan_bitmap =
                _PySimd_url_quote_scan_bitmap_x86_avx512bwvl;
            _Py_SIMD.codec.hex_decode = _PySimd_hex_decode_x86_avx512bwvl;
#  endif
#  ifdef _Py_SIMD_HAVE_X86_AVX2
            _Py_SIMD.ascii.utf8_validate = _PySimd_utf8_validate_x86_avx2;
            _Py_SIMD.bytes.lower = _PySimd_bytes_lower_x86_avx2;
            _Py_SIMD.bytes.upper = _PySimd_bytes_upper_x86_avx2;
            _Py_SIMD.codec.hex_encode = _PySimd_hex_encode_x86_avx2;
#  endif
            _Py_SIMD.codec.b64_encode = _PySimd_b64_encode_x86_avx512vbmi;
            _Py_SIMD.codec.b64_decode = _PySimd_b64_decode_x86_avx512vbmi;
            _Py_SIMD.bytes.translate = _PySimd_bytes_translate_x86_avx512vbmi;
            /* translate_delete additionally needs VBMI2 (vpcompressb).
             * Runtime-check; on the rare VBMI-but-not-VBMI2 part
             * (Cannon Lake) we stay on the generic scalar fallback.
             * IsAvailable() called __builtin_cpu_init earlier; the
             * extra call here is idempotent. */
#  if defined(__GNUC__) || defined(__clang__)
            __builtin_cpu_init();
            if (__builtin_cpu_supports("avx512vbmi2")) {
                _Py_SIMD.bytes.translate_delete =
                    _PySimd_bytes_translate_delete_x86_avx512vbmi;
            }
#  endif
            break;
#endif
        default:
            /* Backends without a kernel for some category fall through to
             * generic for that category — already set above. */
            break;
    }
    _Py_SIMD.selected = kind;
}


/* ------------------------------------------------------------------ *
 *  Init: read overrides, validate, install                          *
 * ------------------------------------------------------------------ */

/* Lookup `-X simd=NAME` in the wide-string xoptions list.  Returns a
 * pointer into the list (not owned) or NULL. */
static const wchar_t *
get_simd_xoption(const PyConfig *config)
{
    const wchar_t prefix[] = L"simd";
    const Py_ssize_t prefix_len = (Py_ssize_t)wcslen(prefix);

    for (Py_ssize_t i = 0; i < config->xoptions.length; i++) {
        const wchar_t *opt = config->xoptions.items[i];
        if (wcsncmp(opt, prefix, prefix_len) != 0) {
            continue;
        }
        wchar_t after = opt[prefix_len];
        if (after == L'\0') {
            /* `-X simd` (no value) — treat as auto. */
            return L"";
        }
        if (after == L'=') {
            return opt + prefix_len + 1;
        }
        /* Different option that happens to share the prefix; skip. */
    }
    return NULL;
}


/* Convert a wide string (NUL-terminated) to a small narrow buffer for
 * the name lookup.  Returns 0 on success, -1 if the value contains
 * non-ASCII or doesn't fit. */
static int
wide_to_narrow_name(const wchar_t *wstr, char *out, size_t out_size)
{
    size_t i;
    for (i = 0; wstr[i] != L'\0'; i++) {
        if (i + 1 >= out_size) {
            return -1;
        }
        wchar_t c = wstr[i];
        if (c < 0x20 || c >= 0x7f) {
            return -1;
        }
        out[i] = (char)c;
    }
    out[i] = '\0';
    return 0;
}


PyStatus
_PySimd_Init(const PyConfig *config)
{
    Py_SIMDKind requested = _PY_SIMD_AUTO;
    const char *source = "auto";
    char namebuf[64];

    /* 1. -X simd=NAME (wins over env). */
    const wchar_t *xval = config ? get_simd_xoption(config) : NULL;
    if (xval != NULL) {
        if (wide_to_narrow_name(xval, namebuf, sizeof(namebuf)) < 0) {
            return _PyStatus_ERR("invalid -X simd= value");
        }
        requested = (namebuf[0] == '\0')
            ? _PY_SIMD_AUTO
            : _PySimd_KindFromName(namebuf);
        source = "-X simd=";
        if (requested == _PY_SIMD_UNKNOWN) {
            return _PyStatus_ERR("unknown -X simd= backend name");
        }
    }
    else {
        /* 2. PYTHONSIMD env var. */
        const char *envval = NULL;
        if (config == NULL || config->use_environment) {
            envval = getenv("PYTHONSIMD");
        }
        if (envval != NULL && envval[0] != '\0') {
            requested = _PySimd_KindFromName(envval);
            source = "PYTHONSIMD";
            if (requested == _PY_SIMD_UNKNOWN) {
                return _PyStatus_ERR("unknown PYTHONSIMD backend name");
            }
        }
    }

    /* 3. Resolve auto. */
    if (requested == _PY_SIMD_AUTO) {
        requested = _PySimd_DetectBest();
    }

    /* 4. Validate that what we picked is actually usable.  If the user
     * asked for a specific backend and it's not compiled or not
     * supported by the running CPU, that's a hard error — silently
     * falling back would invalidate any benchmark comparison. */
    if (!_PySimd_IsCompiled(requested)) {
        fprintf(stderr,
                "SIMD backend '%s' (from %s) is not compiled into this build\n",
                _PySimd_KindName(requested), source);
        return _PyStatus_ERR("requested SIMD backend not compiled");
    }
    if (!_PySimd_IsAvailable(requested)) {
        fprintf(stderr,
                "SIMD backend '%s' (from %s) is not supported by this CPU\n",
                _PySimd_KindName(requested), source);
        return _PyStatus_ERR("requested SIMD backend not supported by CPU");
    }

    install_backend(requested);
    return _PyStatus_OK();
}
