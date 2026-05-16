/* AVX-512 VBMI hex encode kernel.
 *
 * Uses `vpermt2b` (the byte-level cross-lane permute introduced with
 * AVX-512 VBMI) to interleave the high/low nibble char vectors into
 * the output in a single instruction per 64 output bytes — replacing
 * the 8 × 128-bit stores the BW+VL kernel needs to fix up the per-lane
 * `vpunpck` interleave.  Result: 2 × 512-bit stores per 64-byte
 * iteration, ~2x faster than the BW+VL hex_encode at the L2 sweet spot.
 *
 * Available on Ice Lake (client), Tiger Lake, Rocket Lake, Sapphire
 * Rapids and newer, plus AMD Zen 4+. */

#include "Python.h"
#include "pycore_simd.h"

#ifdef _Py_SIMD_HAVE_X86_AVX512VBMI

#include <immintrin.h>
#include <stdint.h>


/* Per-byte selection indices for vpermt2b:
 *   bit 6 of the index selects between the two source registers
 *   (clear -> first source `hi_chars`, set -> second source `lo_chars`).
 *   The low 6 bits index into the 64-byte source.
 *
 * For the first 64 output bytes we want
 *   out[2i]   = hi_chars[i]      -> index i        (i in [0, 31])
 *   out[2i+1] = lo_chars[i]      -> index i | 0x40
 *
 * For the second 64 output bytes (input bytes 32..63):
 *   out[2i]   = hi_chars[32 + i] -> index 32 + i
 *   out[2i+1] = lo_chars[32 + i] -> index 32 + i | 0x40 */

void
_PySimd_hex_encode_x86_avx512vbmi(const uint8_t *src, Py_ssize_t n,
                                  uint8_t *dst)
{
    const __m512i hex_lut = _mm512_set4_epi32(
        0x66656463, 0x62613938, 0x37363534, 0x33323130);
    const __m512i mask_lo = _mm512_set1_epi8(0x0f);

    /* Pre-baked interleave indices.  Each value `v` selects hi_chars[v]
     * if v < 64 and lo_chars[v - 64] if v >= 64.
     *
     * `_mm512_setr_epi8` doesn't exist in older intrinsics headers, so
     * we declare the tables as aligned static arrays and load them.
     * The compiler folds the load into a constant reference. */
    static const uint8_t interleave_lo_bytes[64] __attribute__((aligned(64))) = {
         0, 0x40,  1, 0x41,  2, 0x42,  3, 0x43,
         4, 0x44,  5, 0x45,  6, 0x46,  7, 0x47,
         8, 0x48,  9, 0x49, 10, 0x4A, 11, 0x4B,
        12, 0x4C, 13, 0x4D, 14, 0x4E, 15, 0x4F,
        16, 0x50, 17, 0x51, 18, 0x52, 19, 0x53,
        20, 0x54, 21, 0x55, 22, 0x56, 23, 0x57,
        24, 0x58, 25, 0x59, 26, 0x5A, 27, 0x5B,
        28, 0x5C, 29, 0x5D, 30, 0x5E, 31, 0x5F,
    };
    static const uint8_t interleave_hi_bytes[64] __attribute__((aligned(64))) = {
        32, 0x60, 33, 0x61, 34, 0x62, 35, 0x63,
        36, 0x64, 37, 0x65, 38, 0x66, 39, 0x67,
        40, 0x68, 41, 0x69, 42, 0x6A, 43, 0x6B,
        44, 0x6C, 45, 0x6D, 46, 0x6E, 47, 0x6F,
        48, 0x70, 49, 0x71, 50, 0x72, 51, 0x73,
        52, 0x74, 53, 0x75, 54, 0x76, 55, 0x77,
        56, 0x78, 57, 0x79, 58, 0x7A, 59, 0x7B,
        60, 0x7C, 61, 0x7D, 62, 0x7E, 63, 0x7F,
    };
    const __m512i interleave_lo = _mm512_load_si512(
        (const void *)interleave_lo_bytes);
    const __m512i interleave_hi = _mm512_load_si512(
        (const void *)interleave_hi_bytes);

    while (n >= 64) {
        __m512i in = _mm512_loadu_si512((const void *)src);
        __m512i hi = _mm512_and_si512(_mm512_srli_epi16(in, 4), mask_lo);
        __m512i lo = _mm512_and_si512(in, mask_lo);
        __m512i hi_chars = _mm512_shuffle_epi8(hex_lut, hi);
        __m512i lo_chars = _mm512_shuffle_epi8(hex_lut, lo);

        __m512i out0 = _mm512_permutex2var_epi8(hi_chars, interleave_lo,
                                                lo_chars);
        __m512i out1 = _mm512_permutex2var_epi8(hi_chars, interleave_hi,
                                                lo_chars);
        _mm512_storeu_si512((void *)dst,        out0);
        _mm512_storeu_si512((void *)(dst + 64), out1);

        src += 64;
        dst += 128;
        n   -= 64;
    }
    for (Py_ssize_t i = 0; i < n; i++) {
        uint8_t c = src[i];
        dst[2*i]     = (uint8_t)Py_hexdigits[c >> 4];
        dst[2*i + 1] = (uint8_t)Py_hexdigits[c & 0x0f];
    }
}


/* ------------------------------------------------------------------ */
/*  b64_encode (vpmultishiftqb + vpermb)                              */
/* ------------------------------------------------------------------ */

Py_ssize_t
_PySimd_b64_encode_x86_avx512vbmi(const uint8_t *src, Py_ssize_t n,
                                  uint8_t *dst)
{
    /* base64 alphabet — 64 bytes, fits in one ZMM. */
    static const uint8_t b64_alphabet[64] __attribute__((aligned(64))) =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        "abcdefghijklmnopqrstuvwxyz"
        "0123456789+/";
    const __m512i alphabet = _mm512_load_si512((const void *)b64_alphabet);

    /* Per-lane shuffle: each 8-byte lane holds 6 input bytes in BE order
     * (= byte-reversed within the lane) plus 2 zero bytes at the high
     * end.  bit 6 of an index byte selects the zero source. */
    static const uint8_t shuffle_bytes[64] __attribute__((aligned(64))) = {
        /* Lane 0: input bytes 0..5 reversed, then 2 zeros */
         5,  4,  3,  2,  1,  0, 0x40, 0x40,
        /* Lane 1: input bytes 6..11 */
        11, 10,  9,  8,  7,  6, 0x40, 0x40,
        /* Lane 2: 12..17 */
        17, 16, 15, 14, 13, 12, 0x40, 0x40,
        /* Lane 3: 18..23 */
        23, 22, 21, 20, 19, 18, 0x40, 0x40,
        /* Lane 4: 24..29 */
        29, 28, 27, 26, 25, 24, 0x40, 0x40,
        /* Lane 5: 30..35 */
        35, 34, 33, 32, 31, 30, 0x40, 0x40,
        /* Lane 6: 36..41 */
        41, 40, 39, 38, 37, 36, 0x40, 0x40,
        /* Lane 7: 42..47 */
        47, 46, 45, 44, 43, 42, 0x40, 0x40,
    };
    const __m512i shuffle = _mm512_load_si512((const void *)shuffle_bytes);
    const __m512i zero    = _mm512_setzero_si512();

    /* Shift counts (one per output byte, per 8-byte lane):
     *   byte 0: shift 42 -> extracts s0 (top sextet of first quartet)
     *   byte 1: shift 36 -> s1
     *   ...
     *   byte 7: shift  0 -> s7 (bottom sextet of second quartet) */
    const __m512i shifts = _mm512_set1_epi64(0x00060c12181e242aLL);
    const __m512i sextet_mask = _mm512_set1_epi8(0x3f);

    Py_ssize_t groups = n / 3;
    Py_ssize_t out_groups = 0;

    /* Iterate while we can safely load 64 bytes (we consume only 48). */
    while (n >= 64) {
        __m512i in = _mm512_loadu_si512((const void *)src);
        __m512i shuffled = _mm512_permutex2var_epi8(in, shuffle, zero);
        __m512i sextets = _mm512_multishift_epi64_epi8(shifts, shuffled);
        sextets = _mm512_and_si512(sextets, sextet_mask);
        __m512i ascii = _mm512_permutexvar_epi8(sextets, alphabet);
        _mm512_storeu_si512((void *)dst, ascii);

        src += 48;
        dst += 64;
        n   -= 48;
        out_groups += 16;
    }

    /* Scalar tail. */
    Py_ssize_t tail_groups = n / 3;
    for (Py_ssize_t g = 0; g < tail_groups; g++) {
        uint32_t v = ((uint32_t)src[0] << 16)
                   | ((uint32_t)src[1] <<  8)
                   | ((uint32_t)src[2]);
        dst[0] = b64_alphabet[(v >> 18) & 0x3f];
        dst[1] = b64_alphabet[(v >> 12) & 0x3f];
        dst[2] = b64_alphabet[(v >>  6) & 0x3f];
        dst[3] = b64_alphabet[(v      ) & 0x3f];
        src += 3;
        dst += 4;
        out_groups++;
    }

    (void)groups;
    return out_groups;
}


/* ------------------------------------------------------------------ */
/*  b64_decode (vpermb char->sextet lookup)                           */
/* ------------------------------------------------------------------ */

/* For decode we still need the per-char compare approach in AVX-512 too
 * (a 256-entry char->sextet table would need two 64-byte vpermb's
 * plus a select, no real win over the AVX2 compares).  VBMI offers
 * vpermb for the inverse direction (sextet->ascii on encode) but not
 * a direct char->sextet because the char range is wider than 64.
 *
 * What VBMI DOES give us is the 64-byte cross-lane byte permute for
 * the output packing, which lets us issue one 48-byte store instead
 * of the AVX2 path's 16+8 split.  Cleaner output, same algorithm
 * shape otherwise. */
Py_ssize_t
_PySimd_b64_decode_x86_avx512vbmi(const uint8_t *src, Py_ssize_t n,
                                  uint8_t *dst)
{
    Py_ssize_t pos = 0;
    Py_ssize_t bytes_out = 0;

    while (n - pos >= 96) {  /* leave room for tail without overrun */
        __m512i in = _mm512_loadu_si512((const void *)(src + pos));

        /* Validation + sextet computation via per-char compares. */
        __mmask64 is_upper = _kand_mask64(
            _mm512_cmpgt_epi8_mask(in, _mm512_set1_epi8('A' - 1)),
            _mm512_cmpgt_epi8_mask(_mm512_set1_epi8('Z' + 1), in));
        __mmask64 is_lower = _kand_mask64(
            _mm512_cmpgt_epi8_mask(in, _mm512_set1_epi8('a' - 1)),
            _mm512_cmpgt_epi8_mask(_mm512_set1_epi8('z' + 1), in));
        __mmask64 is_digit = _kand_mask64(
            _mm512_cmpgt_epi8_mask(in, _mm512_set1_epi8('0' - 1)),
            _mm512_cmpgt_epi8_mask(_mm512_set1_epi8('9' + 1), in));
        __mmask64 is_plus = _mm512_cmpeq_epi8_mask(in, _mm512_set1_epi8('+'));
        __mmask64 is_slash = _mm512_cmpeq_epi8_mask(in, _mm512_set1_epi8('/'));

        __mmask64 valid = _kor_mask64(
            _kor_mask64(is_upper, is_lower),
            _kor_mask64(is_digit, _kor_mask64(is_plus, is_slash)));
        if (~valid != 0) {
            return -1;
        }

        __m512i upper_val = _mm512_sub_epi8(in, _mm512_set1_epi8('A'));
        __m512i lower_val = _mm512_sub_epi8(
            in, _mm512_set1_epi8((char)('a' - 26)));
        __m512i digit_val = _mm512_sub_epi8(
            in, _mm512_set1_epi8((char)('0' - 52)));

        __m512i sextets = _mm512_maskz_mov_epi8(is_upper, upper_val);
        sextets = _mm512_mask_mov_epi8(sextets, is_lower, lower_val);
        sextets = _mm512_mask_mov_epi8(sextets, is_digit, digit_val);
        sextets = _mm512_mask_mov_epi8(sextets, is_plus,
                                       _mm512_set1_epi8(62));
        sextets = _mm512_mask_mov_epi8(sextets, is_slash,
                                       _mm512_set1_epi8(63));

        /* Same packing as AVX2: maddubs + madd_epi16 to get 32-bit
         * lanes with 24-bit packed values (s0 in top). */
        __m512i merged_ab = _mm512_maddubs_epi16(
            sextets, _mm512_set1_epi32(0x01400140));
        __m512i merged = _mm512_madd_epi16(
            merged_ab, _mm512_set1_epi32(0x00011000));

        /* VBMI vpermb for the cross-lane byte permute that
         * (a) reverses bytes 0..2 within each 4-byte lane and
         * (b) consolidates 16 quartets' 48 valid bytes into the low 48
         *     bytes of the output ZMM. */
        static const uint8_t pack_bytes[64] __attribute__((aligned(64))) = {
            /* 16 source 4-byte lanes; from each take bytes 2, 1, 0 (BE
             * reverse) and drop byte 3.  Result is 48 contiguous output
             * bytes followed by 16 don't-care bytes. */
             2,  1,  0,    6,  5,  4,   10,  9,  8,   14, 13, 12,
            18, 17, 16,   22, 21, 20,   26, 25, 24,   30, 29, 28,
            34, 33, 32,   38, 37, 36,   42, 41, 40,   46, 45, 44,
            50, 49, 48,   54, 53, 52,   58, 57, 56,   62, 61, 60,
            /* unused tail */
             0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        };
        const __m512i pack_idx = _mm512_load_si512((const void *)pack_bytes);
        __m512i packed = _mm512_permutexvar_epi8(pack_idx, merged);

        /* Store exactly 48 bytes: 32 + 16. */
        _mm256_storeu_si256((__m256i *)(dst + bytes_out),
                            _mm512_castsi512_si256(packed));
        _mm_storeu_si128((__m128i *)(dst + bytes_out + 32),
                         _mm512_extracti32x4_epi32(packed, 2));

        pos += 64;
        bytes_out += 48;
    }

    /* Scalar tail. */
    Py_ssize_t tail_groups = (n - pos) / 4;
    for (Py_ssize_t g = 0; g < tail_groups; g++) {
        uint8_t a = src[pos], b = src[pos+1], c = src[pos+2], d = src[pos+3];
        #define V(x) (((x) >= 'A' && (x) <= 'Z') ? (uint8_t)((x) - 'A')      \
                  : ((x) >= 'a' && (x) <= 'z') ? (uint8_t)((x) - 'a' + 26)  \
                  : ((x) >= '0' && (x) <= '9') ? (uint8_t)((x) - '0' + 52)  \
                  : ((x) == '+')               ? (uint8_t)62                \
                  : ((x) == '/')               ? (uint8_t)63                \
                  :                               (uint8_t)0xff)
        uint8_t va = V(a), vb = V(b), vc = V(c), vd = V(d);
        #undef V
        if ((va | vb | vc | vd) & 0x80) return -1;
        dst[bytes_out + 0] = (uint8_t)((va << 2) | (vb >> 4));
        dst[bytes_out + 1] = (uint8_t)((vb << 4) | (vc >> 2));
        dst[bytes_out + 2] = (uint8_t)((vc << 6) | vd);
        pos += 4;
        bytes_out += 3;
    }
    return bytes_out;
}


/* ------------------------------------------------------------------ */
/*  bytes.translate (vpermt2b 4-way 64-byte lookup)                   */
/* ------------------------------------------------------------------ */

/* Apply a 256-byte translation table.  Loads the table into four 64-byte
 * ZMM registers once at function entry; each 64-byte input chunk needs
 * two vpermt2b ops + one mask blend:
 *
 *   result_lower = vpermt2b(tbl[0..63], in & 0x7F, tbl[64..127])
 *   result_upper = vpermt2b(tbl[128..191], in & 0x7F, tbl[192..255])
 *   out = (input bit 7 set) ? result_upper : result_lower
 *
 * The reason this works: vpermt2b's 7-bit index addresses a 128-byte
 * source pair.  For input b in [0, 127], the lookup against (tbl0,tbl1)
 * gives the correct table[b].  For b in [128, 255], the lookup against
 * (tbl2,tbl3) gives table[b] because b & 0x7F == b - 128 and the source
 * starts at byte 128.  Bit 7 of the input selects between the two
 * results.
 *
 * Theoretical throughput: ~64 bytes per 3 cycles on Tiger Lake. */

int
_PySimd_bytes_translate_x86_avx512vbmi(const uint8_t *src, Py_ssize_t n,
                                       const uint8_t *table, uint8_t *dst)
{
    const __m512i tbl0 = _mm512_loadu_si512((const void *)(table +   0));
    const __m512i tbl1 = _mm512_loadu_si512((const void *)(table +  64));
    const __m512i tbl2 = _mm512_loadu_si512((const void *)(table + 128));
    const __m512i tbl3 = _mm512_loadu_si512((const void *)(table + 192));
    const __m512i mask_7 = _mm512_set1_epi8(0x7F);

    __m512i diff_acc = _mm512_setzero_si512();
    Py_ssize_t i = 0;
    while (i + 64 <= n) {
        __m512i in = _mm512_loadu_si512((const void *)(src + i));
        __m512i lo7 = _mm512_and_si512(in, mask_7);

        __m512i lower = _mm512_permutex2var_epi8(tbl0, lo7, tbl1);
        __m512i upper = _mm512_permutex2var_epi8(tbl2, lo7, tbl3);

        __mmask64 hi = _mm512_movepi8_mask(in);  /* bit 7 of each byte */
        __m512i out = _mm512_mask_mov_epi8(lower, hi, upper);

        _mm512_storeu_si512((void *)(dst + i), out);
        diff_acc = _mm512_or_si512(diff_acc, _mm512_xor_si512(in, out));
        i += 64;
    }

    int changed = (_mm512_test_epi8_mask(diff_acc, diff_acc) != 0);

    /* Scalar tail */
    while (i < n) {
        uint8_t b = src[i];
        uint8_t t = table[b];
        dst[i] = t;
        if (t != b) {
            changed = 1;
        }
        i++;
    }
    return changed;
}


/* ------------------------------------------------------------------ */
/*  bytes.translate(table, delete=...) — VBMI2 vpcompressb           */
/* ------------------------------------------------------------------ */

/* Combines:
 *   - vpermt2b lookup against the 256-byte translation table
 *     (same as plain translate)
 *   - vpermt2b lookup against the 256-byte keep_mask
 *     (0xFF = keep, 0x00 = delete)
 *   - vpmovb2m on the keep_mask bytes → __mmask64 of keep bits
 *   - vpcompressb (AVX-512 VBMI2) stores only the kept bytes
 *     contiguously, advancing the output pointer by popcount(mask).
 *
 * vpcompressb is VBMI2-only.  Caller (install_backend) must verify
 * `__builtin_cpu_supports("avx512vbmi2")` before installing this
 * kernel; otherwise translate_delete stays bound to the generic
 * scalar fallback.
 *
 * Throughput: ~64 input bytes per ~5 cycles (translate work) + ~5
 * cycles (keep-mask work) + ~3 cycles (compress), so roughly one
 * iteration per 13 cycles on Tiger Lake. */
Py_ssize_t
_PySimd_bytes_translate_delete_x86_avx512vbmi(
    const uint8_t *src, Py_ssize_t n,
    const uint8_t *table, const uint8_t *keep_mask, uint8_t *dst)
{
    const __m512i tbl0 = _mm512_loadu_si512((const void *)(table +   0));
    const __m512i tbl1 = _mm512_loadu_si512((const void *)(table +  64));
    const __m512i tbl2 = _mm512_loadu_si512((const void *)(table + 128));
    const __m512i tbl3 = _mm512_loadu_si512((const void *)(table + 192));
    const __m512i km0  = _mm512_loadu_si512((const void *)(keep_mask +   0));
    const __m512i km1  = _mm512_loadu_si512((const void *)(keep_mask +  64));
    const __m512i km2  = _mm512_loadu_si512((const void *)(keep_mask + 128));
    const __m512i km3  = _mm512_loadu_si512((const void *)(keep_mask + 192));
    const __m512i mask_7 = _mm512_set1_epi8(0x7F);

    Py_ssize_t out = 0;
    Py_ssize_t i = 0;
    while (i + 64 <= n) {
        __m512i in = _mm512_loadu_si512((const void *)(src + i));
        __m512i lo7 = _mm512_and_si512(in, mask_7);
        __mmask64 hi_bit = _mm512_movepi8_mask(in);

        /* Translation lookup. */
        __m512i t_lo = _mm512_permutex2var_epi8(tbl0, lo7, tbl1);
        __m512i t_hi = _mm512_permutex2var_epi8(tbl2, lo7, tbl3);
        __m512i translated = _mm512_mask_mov_epi8(t_lo, hi_bit, t_hi);

        /* Keep-mask lookup. */
        __m512i k_lo = _mm512_permutex2var_epi8(km0, lo7, km1);
        __m512i k_hi = _mm512_permutex2var_epi8(km2, lo7, km3);
        __m512i keep_bytes = _mm512_mask_mov_epi8(k_lo, hi_bit, k_hi);

        /* Convert keep bytes (high bit set ⇔ keep) to a 64-bit mask. */
        __mmask64 keep_mask_bits = _mm512_movepi8_mask(keep_bytes);

        /* Compress + store the kept translated bytes contiguously. */
        _mm512_mask_compressstoreu_epi8(dst + out, keep_mask_bits, translated);
        out += __builtin_popcountll((unsigned long long)keep_mask_bits);
        i += 64;
    }

    /* Scalar tail. */
    while (i < n) {
        uint8_t b = src[i];
        if (keep_mask[b]) {
            dst[out++] = table[b];
        }
        i++;
    }
    return out;
}

#endif  /* _Py_SIMD_HAVE_X86_AVX512VBMI */
