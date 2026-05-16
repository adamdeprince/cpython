/* SSE4.1 hex / base64 codec kernels (16-byte pshufb).
 *
 * Covers the Westmere through Ivy Bridge generations — pre-Haswell
 * x86 that has SSSE3's pshufb and SSE4.1's pblendvb but lacks AVX2's
 * 256-bit integer instructions.  Roughly half the AVX2 throughput.
 *
 * Same scope as the AVX2 file: hex paths are real SIMD, base64
 * paths are scalar inside this TU pending a Mula-style implementation. */

#include "Python.h"
#include "pycore_simd.h"

#ifdef _Py_SIMD_HAVE_X86_SSE41

#include <smmintrin.h>
#include <stdint.h>


/* ------------------------------------------------------------------ */
/*  hex_encode (16 input bytes / 32 output chars per iteration)       */
/* ------------------------------------------------------------------ */

void
_PySimd_hex_encode_x86_sse41(const uint8_t *src, Py_ssize_t n, uint8_t *dst)
{
    const __m128i hex_lut = _mm_setr_epi8(
        '0','1','2','3','4','5','6','7','8','9','a','b','c','d','e','f');
    const __m128i mask_lo = _mm_set1_epi8(0x0f);

    while (n >= 16) {
        __m128i in = _mm_loadu_si128((const __m128i *)src);
        __m128i hi = _mm_and_si128(_mm_srli_epi16(in, 4), mask_lo);
        __m128i lo = _mm_and_si128(in, mask_lo);
        __m128i hi_chars = _mm_shuffle_epi8(hex_lut, hi);
        __m128i lo_chars = _mm_shuffle_epi8(hex_lut, lo);
        __m128i out_lo = _mm_unpacklo_epi8(hi_chars, lo_chars);
        __m128i out_hi = _mm_unpackhi_epi8(hi_chars, lo_chars);
        _mm_storeu_si128((__m128i *)dst,        out_lo);
        _mm_storeu_si128((__m128i *)(dst + 16), out_hi);
        src += 16;
        dst += 32;
        n   -= 16;
    }
    for (Py_ssize_t i = 0; i < n; i++) {
        uint8_t c = src[i];
        dst[2*i]     = (uint8_t)Py_hexdigits[c >> 4];
        dst[2*i + 1] = (uint8_t)Py_hexdigits[c & 0x0f];
    }
}


/* ------------------------------------------------------------------ */
/*  hex_decode (16 input chars / 8 output bytes per iteration)        */
/* ------------------------------------------------------------------ */

static inline uint8_t
hex_char_value(uint8_t c)
{
    if (c >= '0' && c <= '9') return (uint8_t)(c - '0');
    if (c >= 'a' && c <= 'f') return (uint8_t)(c - 'a' + 10);
    if (c >= 'A' && c <= 'F') return (uint8_t)(c - 'A' + 10);
    return 0xff;
}

Py_ssize_t
_PySimd_hex_decode_x86_sse41(const uint8_t *src, Py_ssize_t n, uint8_t *dst)
{
    Py_ssize_t pos = 0;

    while (n - pos >= 16) {
        __m128i in = _mm_loadu_si128((const __m128i *)(src + pos));
        __m128i lower = _mm_or_si128(in, _mm_set1_epi8(0x20));
        __m128i is_digit = _mm_cmpgt_epi8(_mm_set1_epi8(':'), lower);

        __m128i digit_val = _mm_sub_epi8(lower, _mm_set1_epi8('0'));
        __m128i alpha_val = _mm_sub_epi8(
            lower, _mm_set1_epi8((char)('a' - 10)));
        /* SSE4.1 pblendvb: bytes with high bit set in mask take 'b', else 'a'.
         * is_digit has 0xff for digits (high bit set), so we blend digit_val
         * where it's a digit. */
        __m128i nibble = _mm_blendv_epi8(alpha_val, digit_val, is_digit);

        __m128i digit_ok = _mm_cmpgt_epi8(_mm_set1_epi8(10), digit_val);
        __m128i alpha_ok = _mm_and_si128(
            _mm_cmpgt_epi8(alpha_val, _mm_set1_epi8(9)),
            _mm_cmpgt_epi8(_mm_set1_epi8(16), alpha_val));
        __m128i ok = _mm_blendv_epi8(alpha_ok, digit_ok, is_digit);
        unsigned int bad_mask = (~_mm_movemask_epi8(ok)) & 0xFFFFu;
        if (bad_mask) {
            int bad = __builtin_ctz(bad_mask);
            return pos + bad;
        }

        /* Pack adjacent nibbles: out[i] = nibble[2i]*16 + nibble[2i+1]. */
        __m128i packed = _mm_maddubs_epi16(nibble, _mm_set1_epi16(0x0110));
        /* Now `packed` is 8 16-bit lanes; low byte of each is the result.
         * Pack down to 8 bytes via packus, then store the low 64 bits. */
        __m128i bytes = _mm_packus_epi16(packed, _mm_setzero_si128());
        _mm_storel_epi64((__m128i *)(dst + pos / 2), bytes);
        pos += 16;
    }

    for (Py_ssize_t i = pos; i < n; i += 2) {
        uint8_t hi = hex_char_value(src[i]);
        uint8_t lo = hex_char_value(src[i + 1]);
        if ((hi | lo) & 0x80) {
            return (hi == 0xff) ? i : (i + 1);
        }
        dst[i / 2] = (uint8_t)((hi << 4) | lo);
    }
    return -1;
}


/* ------------------------------------------------------------------ */
/*  b64_encode / b64_decode — scalar inside this TU                   */
/* ------------------------------------------------------------------ */

Py_ssize_t
_PySimd_b64_encode_x86_sse41(const uint8_t *src, Py_ssize_t n, uint8_t *dst)
{
    static const char alpha[] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    Py_ssize_t groups = n / 3;
    for (Py_ssize_t g = 0; g < groups; g++) {
        uint32_t v = ((uint32_t)src[3*g] << 16)
                   | ((uint32_t)src[3*g + 1] << 8)
                   | ((uint32_t)src[3*g + 2]);
        dst[4*g + 0] = (uint8_t)alpha[(v >> 18) & 0x3f];
        dst[4*g + 1] = (uint8_t)alpha[(v >> 12) & 0x3f];
        dst[4*g + 2] = (uint8_t)alpha[(v >>  6) & 0x3f];
        dst[4*g + 3] = (uint8_t)alpha[(v      ) & 0x3f];
    }
    return groups;
}

Py_ssize_t
_PySimd_b64_decode_x86_sse41(const uint8_t *src, Py_ssize_t n, uint8_t *dst)
{
    Py_ssize_t groups = n / 4;
    for (Py_ssize_t g = 0; g < groups; g++) {
        uint8_t a = src[4*g], b = src[4*g+1], c = src[4*g+2], d = src[4*g+3];
        #define V(x) (((x) >= 'A' && (x) <= 'Z') ? (uint8_t)((x) - 'A')      \
                  : ((x) >= 'a' && (x) <= 'z') ? (uint8_t)((x) - 'a' + 26)  \
                  : ((x) >= '0' && (x) <= '9') ? (uint8_t)((x) - '0' + 52)  \
                  : ((x) == '+')               ? (uint8_t)62                \
                  : ((x) == '/')               ? (uint8_t)63                \
                  :                               (uint8_t)0xff)
        uint8_t va = V(a), vb = V(b), vc = V(c), vd = V(d);
        #undef V
        if ((va | vb | vc | vd) & 0x80) return -1;
        dst[3*g + 0] = (uint8_t)((va << 2) | (vb >> 4));
        dst[3*g + 1] = (uint8_t)((vb << 4) | (vc >> 2));
        dst[3*g + 2] = (uint8_t)((vc << 6) | vd);
    }
    return 3 * groups;
}

#endif  /* _Py_SIMD_HAVE_X86_SSE41 */
