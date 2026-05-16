/* AVX-512 BW+VL hex / base64 codec kernels.
 *
 * 64 bytes per iteration for hex encode/decode.  Same scoping as the
 * AVX2 version: hex paths are real SIMD, base64 paths fall through to
 * scalar inside this TU pending a hand-tuned Mula-style implementation.
 *
 * Unlike the swiss-table case, base64/hex are batch operations on long
 * contiguous buffers — the AVX-512 frequency throttling cost is
 * amortized across many cycles of useful work, so AVX-512 is worth the
 * complexity here. */

#include "Python.h"
#include "pycore_simd.h"

#ifdef _Py_SIMD_HAVE_X86_AVX512BWVL

#include <immintrin.h>
#include <stdint.h>


/* ------------------------------------------------------------------ */
/*  hex_encode                                                        */
/* ------------------------------------------------------------------ */

void
_PySimd_hex_encode_x86_avx512bwvl(const uint8_t *src, Py_ssize_t n,
                                  uint8_t *dst)
{
    /* "0123456789abcdef" replicated to all 4 lanes. */
    const __m512i hex_lut = _mm512_set4_epi32(
        0x66656463, 0x62613938, 0x37363534, 0x33323130);
    const __m512i mask_lo = _mm512_set1_epi8(0x0f);

    while (n >= 64) {
        __m512i in = _mm512_loadu_si512((const void *)src);
        __m512i hi = _mm512_and_si512(_mm512_srli_epi16(in, 4), mask_lo);
        __m512i lo = _mm512_and_si512(in, mask_lo);
        __m512i hi_chars = _mm512_shuffle_epi8(hex_lut, hi);
        __m512i lo_chars = _mm512_shuffle_epi8(hex_lut, lo);

        /* Per-lane interleave produces 4 lanes of 16 chars each.
         * out_lo lane k = bytes 0..7 of input lane k, interleaved.
         * out_hi lane k = bytes 8..15 of input lane k, interleaved.
         * We need them stored as: lane0_lo, lane0_hi, lane1_lo, lane1_hi,
         * lane2_lo, lane2_hi, lane3_lo, lane3_hi (each 16 bytes). */
        __m512i lo_pairs = _mm512_unpacklo_epi8(hi_chars, lo_chars);
        __m512i hi_pairs = _mm512_unpackhi_epi8(hi_chars, lo_chars);

        /* Four 128-bit stores keeps the lane interleave correct without
         * needing a vpermt2 fixup. */
        _mm_storeu_si128((__m128i *)(dst +   0),
                         _mm512_extracti32x4_epi32(lo_pairs, 0));
        _mm_storeu_si128((__m128i *)(dst +  16),
                         _mm512_extracti32x4_epi32(hi_pairs, 0));
        _mm_storeu_si128((__m128i *)(dst +  32),
                         _mm512_extracti32x4_epi32(lo_pairs, 1));
        _mm_storeu_si128((__m128i *)(dst +  48),
                         _mm512_extracti32x4_epi32(hi_pairs, 1));
        _mm_storeu_si128((__m128i *)(dst +  64),
                         _mm512_extracti32x4_epi32(lo_pairs, 2));
        _mm_storeu_si128((__m128i *)(dst +  80),
                         _mm512_extracti32x4_epi32(hi_pairs, 2));
        _mm_storeu_si128((__m128i *)(dst +  96),
                         _mm512_extracti32x4_epi32(lo_pairs, 3));
        _mm_storeu_si128((__m128i *)(dst + 112),
                         _mm512_extracti32x4_epi32(hi_pairs, 3));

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
/*  hex_decode                                                        */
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
_PySimd_hex_decode_x86_avx512bwvl(const uint8_t *src, Py_ssize_t n,
                                  uint8_t *dst)
{
    Py_ssize_t pos = 0;

    while (n - pos >= 64) {
        __m512i in = _mm512_loadu_si512((const void *)(src + pos));

        /* Lowercase. */
        __m512i lower = _mm512_or_si512(in, _mm512_set1_epi8(0x20));

        /* Use mask registers throughout. */
        __mmask64 is_digit = _mm512_cmplt_epi8_mask(
            lower, _mm512_set1_epi8(':'));

        __m512i digit_val = _mm512_sub_epi8(lower, _mm512_set1_epi8('0'));
        __m512i alpha_val = _mm512_sub_epi8(
            lower, _mm512_set1_epi8((char)('a' - 10)));

        /* Blend via mask — no vpblendvb needed. */
        __m512i nibble = _mm512_mask_blend_epi8(is_digit, alpha_val,
                                                digit_val);

        /* Validate. */
        __mmask64 digit_ok = _mm512_cmplt_epi8_mask(
            digit_val, _mm512_set1_epi8(10));
        __mmask64 alpha_ok = _kand_mask64(
            _mm512_cmpgt_epi8_mask(alpha_val, _mm512_set1_epi8(9)),
            _mm512_cmplt_epi8_mask(alpha_val, _mm512_set1_epi8(16)));
        __mmask64 ok = _kor_mask64(
            _kand_mask64(is_digit, digit_ok),
            _kandn_mask64(is_digit, alpha_ok));
        __mmask64 bad = _knot_mask64(ok);
        if (bad != 0) {
            int idx = __builtin_ctzll((unsigned long long)bad);
            return pos + idx;
        }

        /* Pack pairs of nibbles via maddubs (BW). */
        __m512i packed = _mm512_maddubs_epi16(
            nibble, _mm512_set1_epi16(0x0110));

        /* Take low byte of each 16-bit lane.
         * cvtepi16_epi8 truncates to 8-bit and stores 32 bytes. */
        __m256i bytes = _mm512_cvtepi16_epi8(packed);
        _mm256_storeu_si256((__m256i *)(dst + pos / 2), bytes);

        pos += 64;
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
/*  b64_encode / b64_decode — currently scalar in this TU             */
/* ------------------------------------------------------------------ */

Py_ssize_t
_PySimd_b64_encode_x86_avx512bwvl(const uint8_t *src, Py_ssize_t n,
                                  uint8_t *dst)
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
_PySimd_b64_decode_x86_avx512bwvl(const uint8_t *src, Py_ssize_t n,
                                  uint8_t *dst)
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


/* ------------------------------------------------------------------ */
/*  bytes.lower / bytes.upper — ASCII case fold (64-byte chunks)      */
/* ------------------------------------------------------------------ */

static inline __m512i
avx512_case_fold(__m512i in, char letter_base)
{
    __m512i off = _mm512_sub_epi8(in, _mm512_set1_epi8(letter_base));
    __m512i clamp = _mm512_subs_epu8(off, _mm512_set1_epi8(25));
    /* clamp == 0 ⇔ off in [0, 25] ⇔ byte is a letter. */
    __mmask64 is_letter = _mm512_cmpeq_epi8_mask(clamp, _mm512_setzero_si512());
    /* No byte-granularity masked XOR in AVX-512BW (mask grain is dword
     * for vpxorq).  Compute the flipped vector unconditionally, then
     * mask-blend to keep non-letter bytes unchanged. */
    __m512i flipped = _mm512_xor_si512(in, _mm512_set1_epi8(0x20));
    return _mm512_mask_blend_epi8(is_letter, in, flipped);
}

void
_PySimd_bytes_lower_x86_avx512bwvl(const uint8_t *src, Py_ssize_t n,
                                   uint8_t *dst)
{
    Py_ssize_t i = 0;
    while (i + 64 <= n) {
        __m512i in = _mm512_loadu_si512((const void *)(src + i));
        _mm512_storeu_si512((void *)(dst + i), avx512_case_fold(in, 'A'));
        i += 64;
    }
    if (i < n) {
        /* Masked load+store handles the residue without scalar tail. */
        __mmask64 tail = (((__mmask64)1) << (n - i)) - 1;
        __m512i in = _mm512_maskz_loadu_epi8(tail, (const void *)(src + i));
        __m512i out = avx512_case_fold(in, 'A');
        _mm512_mask_storeu_epi8((void *)(dst + i), tail, out);
    }
}

void
_PySimd_bytes_upper_x86_avx512bwvl(const uint8_t *src, Py_ssize_t n,
                                   uint8_t *dst)
{
    Py_ssize_t i = 0;
    while (i + 64 <= n) {
        __m512i in = _mm512_loadu_si512((const void *)(src + i));
        _mm512_storeu_si512((void *)(dst + i), avx512_case_fold(in, 'a'));
        i += 64;
    }
    if (i < n) {
        __mmask64 tail = (((__mmask64)1) << (n - i)) - 1;
        __m512i in = _mm512_maskz_loadu_epi8(tail, (const void *)(src + i));
        __m512i out = avx512_case_fold(in, 'a');
        _mm512_mask_storeu_epi8((void *)(dst + i), tail, out);
    }
}


/* ------------------------------------------------------------------ */
/*  JSON string-scan: 64-byte chunks, mask-register short-circuit     */
/* ------------------------------------------------------------------ */

Py_ssize_t
_PySimd_json_scan_string_x86_avx512bwvl(const uint8_t *src, Py_ssize_t n,
                                        int strict)
{
    const __m512i quote = _mm512_set1_epi8('"');
    const __m512i bslash = _mm512_set1_epi8('\\');
    const __m512i ctrl_top3 = _mm512_set1_epi8((char)0xE0);

    Py_ssize_t i = 0;
    while (i + 64 <= n) {
        __m512i in = _mm512_loadu_si512((const void *)(src + i));
        __mmask64 mq = _mm512_cmpeq_epi8_mask(in, quote);
        __mmask64 mb = _mm512_cmpeq_epi8_mask(in, bslash);
        __mmask64 special = _kor_mask64(mq, mb);
        if (strict) {
            __mmask64 mc = _mm512_cmpeq_epi8_mask(
                _mm512_and_si512(in, ctrl_top3), _mm512_setzero_si512());
            special = _kor_mask64(special, mc);
        }
        if (special != 0) {
            return i + (Py_ssize_t)__builtin_ctzll((unsigned long long)special);
        }
        i += 64;
    }
    /* Tail via masked load. */
    if (i < n) {
        __mmask64 tail = (((__mmask64)1) << (n - i)) - 1;
        __m512i in = _mm512_maskz_loadu_epi8(tail, (const void *)(src + i));
        __mmask64 mq = _mm512_cmpeq_epi8_mask(in, quote);
        __mmask64 mb = _mm512_cmpeq_epi8_mask(in, bslash);
        __mmask64 special = _kor_mask64(mq, mb);
        if (strict) {
            __mmask64 mc = _mm512_cmpeq_epi8_mask(
                _mm512_and_si512(in, ctrl_top3), _mm512_setzero_si512());
            special = _kor_mask64(special, mc);
        }
        special &= tail;
        if (special != 0) {
            return i + (Py_ssize_t)__builtin_ctzll((unsigned long long)special);
        }
    }
    return n;
}

/* UCS2: 32 × uint16_t per 512-bit register; cmpeq_epi16_mask returns
 * a __mmask32 with one bit per element — ctz gives the char index. */
Py_ssize_t
_PySimd_json_scan_string_ucs2_x86_avx512bwvl(const uint16_t *src,
                                              Py_ssize_t n, int strict)
{
    const __m512i quote = _mm512_set1_epi16('"');
    const __m512i bslash = _mm512_set1_epi16('\\');
    const __m512i ctrl_top = _mm512_set1_epi16((short)0xFFE0);

    Py_ssize_t i = 0;
    while (i + 32 <= n) {
        __m512i in = _mm512_loadu_si512((const void *)(src + i));
        __mmask32 mq = _mm512_cmpeq_epi16_mask(in, quote);
        __mmask32 mb = _mm512_cmpeq_epi16_mask(in, bslash);
        __mmask32 special = mq | mb;
        if (strict) {
            __mmask32 mc = _mm512_cmpeq_epi16_mask(
                _mm512_and_si512(in, ctrl_top), _mm512_setzero_si512());
            special |= mc;
        }
        if (special != 0) {
            return i + (Py_ssize_t)__builtin_ctz((unsigned int)special);
        }
        i += 32;
    }
    while (i < n) {
        uint16_t c = src[i];
        if (c == '"' || c == '\\') return i;
        if (strict && c < 0x20) return i;
        i++;
    }
    return n;
}

/* UCS4: 16 × uint32_t per 512-bit register; cmpeq_epi32_mask -> __mmask16. */
Py_ssize_t
_PySimd_json_scan_string_ucs4_x86_avx512bwvl(const uint32_t *src,
                                              Py_ssize_t n, int strict)
{
    const __m512i quote = _mm512_set1_epi32('"');
    const __m512i bslash = _mm512_set1_epi32('\\');
    const __m512i ctrl_top = _mm512_set1_epi32((int)0xFFFFFFE0u);

    Py_ssize_t i = 0;
    while (i + 16 <= n) {
        __m512i in = _mm512_loadu_si512((const void *)(src + i));
        __mmask16 mq = _mm512_cmpeq_epi32_mask(in, quote);
        __mmask16 mb = _mm512_cmpeq_epi32_mask(in, bslash);
        __mmask16 special = mq | mb;
        if (strict) {
            __mmask16 mc = _mm512_cmpeq_epi32_mask(
                _mm512_and_si512(in, ctrl_top), _mm512_setzero_si512());
            special |= mc;
        }
        if (special != 0) {
            return i + (Py_ssize_t)__builtin_ctz((unsigned int)special);
        }
        i += 16;
    }
    while (i < n) {
        uint32_t c = src[i];
        if (c == '"' || c == '\\') return i;
        if (strict && c < 0x20) return i;
        i++;
    }
    return n;
}


/* ------------------------------------------------------------------ */
/*  JSON ensure_ascii=True escape scan: '"', '\\', c<0x20, c>0x7E.    */
/*  Uses AVX-512's native unsigned compares — no subus tricks needed. */
/* ------------------------------------------------------------------ */

Py_ssize_t
_PySimd_json_escape_scan_ascii_x86_avx512bwvl(const uint8_t *src, Py_ssize_t n)
{
    const __m512i quote = _mm512_set1_epi8('"');
    const __m512i bslash = _mm512_set1_epi8('\\');
    const __m512i lo = _mm512_set1_epi8(0x20);
    const __m512i hi = _mm512_set1_epi8(0x7E);

    Py_ssize_t i = 0;
    while (i + 64 <= n) {
        __m512i in = _mm512_loadu_si512((const void *)(src + i));
        __mmask64 mq = _mm512_cmpeq_epi8_mask(in, quote);
        __mmask64 mb = _mm512_cmpeq_epi8_mask(in, bslash);
        __mmask64 mlo = _mm512_cmplt_epu8_mask(in, lo);
        __mmask64 mhi = _mm512_cmpgt_epu8_mask(in, hi);
        __mmask64 bad = _kor_mask64(_kor_mask64(mq, mb), _kor_mask64(mlo, mhi));
        if (bad != 0) {
            return i + (Py_ssize_t)__builtin_ctzll((unsigned long long)bad);
        }
        i += 64;
    }
    if (i < n) {
        __mmask64 tail = (((__mmask64)1) << (n - i)) - 1;
        __m512i in = _mm512_maskz_loadu_epi8(tail, (const void *)(src + i));
        __mmask64 mq = _mm512_cmpeq_epi8_mask(in, quote);
        __mmask64 mb = _mm512_cmpeq_epi8_mask(in, bslash);
        __mmask64 mlo = _mm512_cmplt_epu8_mask(in, lo);
        __mmask64 mhi = _mm512_cmpgt_epu8_mask(in, hi);
        __mmask64 bad = _kor_mask64(_kor_mask64(mq, mb), _kor_mask64(mlo, mhi));
        bad &= tail;
        if (bad != 0) {
            return i + (Py_ssize_t)__builtin_ctzll((unsigned long long)bad);
        }
    }
    return n;
}

Py_ssize_t
_PySimd_json_escape_scan_ascii_ucs2_x86_avx512bwvl(const uint16_t *src,
                                                    Py_ssize_t n)
{
    const __m512i quote = _mm512_set1_epi16('"');
    const __m512i bslash = _mm512_set1_epi16('\\');
    const __m512i lo = _mm512_set1_epi16(0x20);
    const __m512i hi = _mm512_set1_epi16(0x7E);

    Py_ssize_t i = 0;
    while (i + 32 <= n) {
        __m512i in = _mm512_loadu_si512((const void *)(src + i));
        __mmask32 mq = _mm512_cmpeq_epi16_mask(in, quote);
        __mmask32 mb = _mm512_cmpeq_epi16_mask(in, bslash);
        __mmask32 mlo = _mm512_cmplt_epu16_mask(in, lo);
        __mmask32 mhi = _mm512_cmpgt_epu16_mask(in, hi);
        __mmask32 bad = mq | mb | mlo | mhi;
        if (bad != 0) {
            return i + (Py_ssize_t)__builtin_ctz((unsigned int)bad);
        }
        i += 32;
    }
    while (i < n) {
        uint16_t c = src[i];
        if (c < 0x20 || c > 0x7E || c == '"' || c == '\\') return i;
        i++;
    }
    return n;
}

Py_ssize_t
_PySimd_json_escape_scan_ascii_ucs4_x86_avx512bwvl(const uint32_t *src,
                                                    Py_ssize_t n)
{
    const __m512i quote = _mm512_set1_epi32('"');
    const __m512i bslash = _mm512_set1_epi32('\\');
    const __m512i lo = _mm512_set1_epi32(0x20);
    const __m512i hi = _mm512_set1_epi32(0x7E);

    Py_ssize_t i = 0;
    while (i + 16 <= n) {
        __m512i in = _mm512_loadu_si512((const void *)(src + i));
        __mmask16 mq = _mm512_cmpeq_epi32_mask(in, quote);
        __mmask16 mb = _mm512_cmpeq_epi32_mask(in, bslash);
        __mmask16 mlo = _mm512_cmplt_epu32_mask(in, lo);
        __mmask16 mhi = _mm512_cmpgt_epu32_mask(in, hi);
        __mmask16 bad = mq | mb | mlo | mhi;
        if (bad != 0) {
            return i + (Py_ssize_t)__builtin_ctz((unsigned int)bad);
        }
        i += 16;
    }
    while (i < n) {
        uint32_t c = src[i];
        if (c < 0x20 || c > 0x7E || c == '"' || c == '\\') return i;
        i++;
    }
    return n;
}


/* ------------------------------------------------------------------ */
/*  HTML escape scan: '&', '<', '>' + optionally '"', '\''            */
/* ------------------------------------------------------------------ */

Py_ssize_t
_PySimd_html_escape_scan_x86_avx512bwvl(const uint8_t *src, Py_ssize_t n,
                                         int quote)
{
    const __m512i amp = _mm512_set1_epi8('&');
    const __m512i lt  = _mm512_set1_epi8('<');
    const __m512i gt  = _mm512_set1_epi8('>');
    const __m512i dq  = _mm512_set1_epi8('"');
    const __m512i sq  = _mm512_set1_epi8('\'');

    Py_ssize_t i = 0;
    while (i + 64 <= n) {
        __m512i in = _mm512_loadu_si512((const void *)(src + i));
        __mmask64 ma = _mm512_cmpeq_epi8_mask(in, amp);
        __mmask64 ml = _mm512_cmpeq_epi8_mask(in, lt);
        __mmask64 mg = _mm512_cmpeq_epi8_mask(in, gt);
        __mmask64 bad = _kor_mask64(_kor_mask64(ma, ml), mg);
        if (quote) {
            __mmask64 md = _mm512_cmpeq_epi8_mask(in, dq);
            __mmask64 ms = _mm512_cmpeq_epi8_mask(in, sq);
            bad = _kor_mask64(bad, _kor_mask64(md, ms));
        }
        if (bad != 0) {
            return i + (Py_ssize_t)__builtin_ctzll((unsigned long long)bad);
        }
        i += 64;
    }
    if (i < n) {
        __mmask64 tail = (((__mmask64)1) << (n - i)) - 1;
        __m512i in = _mm512_maskz_loadu_epi8(tail, (const void *)(src + i));
        __mmask64 ma = _mm512_cmpeq_epi8_mask(in, amp);
        __mmask64 ml = _mm512_cmpeq_epi8_mask(in, lt);
        __mmask64 mg = _mm512_cmpeq_epi8_mask(in, gt);
        __mmask64 bad = _kor_mask64(_kor_mask64(ma, ml), mg);
        if (quote) {
            __mmask64 md = _mm512_cmpeq_epi8_mask(in, dq);
            __mmask64 ms = _mm512_cmpeq_epi8_mask(in, sq);
            bad = _kor_mask64(bad, _kor_mask64(md, ms));
        }
        bad &= tail;
        if (bad != 0) {
            return i + (Py_ssize_t)__builtin_ctzll((unsigned long long)bad);
        }
    }
    return n;
}

Py_ssize_t
_PySimd_html_escape_scan_ucs2_x86_avx512bwvl(const uint16_t *src,
                                              Py_ssize_t n, int quote)
{
    const __m512i amp = _mm512_set1_epi16('&');
    const __m512i lt  = _mm512_set1_epi16('<');
    const __m512i gt  = _mm512_set1_epi16('>');
    const __m512i dq  = _mm512_set1_epi16('"');
    const __m512i sq  = _mm512_set1_epi16('\'');

    Py_ssize_t i = 0;
    while (i + 32 <= n) {
        __m512i in = _mm512_loadu_si512((const void *)(src + i));
        __mmask32 ma = _mm512_cmpeq_epi16_mask(in, amp);
        __mmask32 ml = _mm512_cmpeq_epi16_mask(in, lt);
        __mmask32 mg = _mm512_cmpeq_epi16_mask(in, gt);
        __mmask32 bad = ma | ml | mg;
        if (quote) {
            bad |= _mm512_cmpeq_epi16_mask(in, dq);
            bad |= _mm512_cmpeq_epi16_mask(in, sq);
        }
        if (bad != 0) {
            return i + (Py_ssize_t)__builtin_ctz((unsigned int)bad);
        }
        i += 32;
    }
    while (i < n) {
        uint16_t c = src[i];
        if (c == '&' || c == '<' || c == '>') return i;
        if (quote && (c == '"' || c == '\'')) return i;
        i++;
    }
    return n;
}

Py_ssize_t
_PySimd_html_escape_scan_ucs4_x86_avx512bwvl(const uint32_t *src,
                                              Py_ssize_t n, int quote)
{
    const __m512i amp = _mm512_set1_epi32('&');
    const __m512i lt  = _mm512_set1_epi32('<');
    const __m512i gt  = _mm512_set1_epi32('>');
    const __m512i dq  = _mm512_set1_epi32('"');
    const __m512i sq  = _mm512_set1_epi32('\'');

    Py_ssize_t i = 0;
    while (i + 16 <= n) {
        __m512i in = _mm512_loadu_si512((const void *)(src + i));
        __mmask16 ma = _mm512_cmpeq_epi32_mask(in, amp);
        __mmask16 ml = _mm512_cmpeq_epi32_mask(in, lt);
        __mmask16 mg = _mm512_cmpeq_epi32_mask(in, gt);
        __mmask16 bad = ma | ml | mg;
        if (quote) {
            bad |= _mm512_cmpeq_epi32_mask(in, dq);
            bad |= _mm512_cmpeq_epi32_mask(in, sq);
        }
        if (bad != 0) {
            return i + (Py_ssize_t)__builtin_ctz((unsigned int)bad);
        }
        i += 16;
    }
    while (i < n) {
        uint32_t c = src[i];
        if (c == '&' || c == '<' || c == '>') return i;
        if (quote && (c == '"' || c == '\'')) return i;
        i++;
    }
    return n;
}



/* ------------------------------------------------------------------ */
/*  CSV field scans                                                   */
/* ------------------------------------------------------------------ */

Py_ssize_t
_PySimd_csv_field_scan_x86_avx512bwvl(const uint8_t *src, Py_ssize_t n,
                                       uint8_t delim, uint8_t escape,
                                       int has_escape)
{
    const __m512i vd = _mm512_set1_epi8((char)delim);
    const __m512i vn = _mm512_set1_epi8('\n');
    const __m512i vr = _mm512_set1_epi8('\r');
    const __m512i ve = _mm512_set1_epi8((char)escape);

    Py_ssize_t i = 0;
    while (i + 64 <= n) {
        __m512i in = _mm512_loadu_si512((const void *)(src + i));
        __mmask64 md = _mm512_cmpeq_epi8_mask(in, vd);
        __mmask64 mn = _mm512_cmpeq_epi8_mask(in, vn);
        __mmask64 mr = _mm512_cmpeq_epi8_mask(in, vr);
        __mmask64 bad = _kor_mask64(_kor_mask64(md, mn), mr);
        if (has_escape) {
            bad = _kor_mask64(bad, _mm512_cmpeq_epi8_mask(in, ve));
        }
        if (bad != 0) {
            return i + (Py_ssize_t)__builtin_ctzll((unsigned long long)bad);
        }
        i += 64;
    }
    if (i < n) {
        __mmask64 tail = (((__mmask64)1) << (n - i)) - 1;
        __m512i in = _mm512_maskz_loadu_epi8(tail, (const void *)(src + i));
        __mmask64 md = _mm512_cmpeq_epi8_mask(in, vd);
        __mmask64 mn = _mm512_cmpeq_epi8_mask(in, vn);
        __mmask64 mr = _mm512_cmpeq_epi8_mask(in, vr);
        __mmask64 bad = _kor_mask64(_kor_mask64(md, mn), mr);
        if (has_escape) {
            bad = _kor_mask64(bad, _mm512_cmpeq_epi8_mask(in, ve));
        }
        bad &= tail;
        if (bad != 0) {
            return i + (Py_ssize_t)__builtin_ctzll((unsigned long long)bad);
        }
    }
    return n;
}

Py_ssize_t
_PySimd_csv_field_scan_ucs2_x86_avx512bwvl(const uint16_t *src, Py_ssize_t n,
                                            uint16_t delim, uint16_t escape,
                                            int has_escape)
{
    const __m512i vd = _mm512_set1_epi16((short)delim);
    const __m512i vn = _mm512_set1_epi16('\n');
    const __m512i vr = _mm512_set1_epi16('\r');
    const __m512i ve = _mm512_set1_epi16((short)escape);

    Py_ssize_t i = 0;
    while (i + 32 <= n) {
        __m512i in = _mm512_loadu_si512((const void *)(src + i));
        __mmask32 md = _mm512_cmpeq_epi16_mask(in, vd);
        __mmask32 mn = _mm512_cmpeq_epi16_mask(in, vn);
        __mmask32 mr = _mm512_cmpeq_epi16_mask(in, vr);
        __mmask32 bad = md | mn | mr;
        if (has_escape) {
            bad |= _mm512_cmpeq_epi16_mask(in, ve);
        }
        if (bad != 0) {
            return i + (Py_ssize_t)__builtin_ctz((unsigned int)bad);
        }
        i += 32;
    }
    while (i < n) {
        uint16_t c = src[i];
        if (c == delim || c == '\n' || c == '\r') return i;
        if (has_escape && c == escape) return i;
        i++;
    }
    return n;
}

Py_ssize_t
_PySimd_csv_field_scan_ucs4_x86_avx512bwvl(const uint32_t *src, Py_ssize_t n,
                                            uint32_t delim, uint32_t escape,
                                            int has_escape)
{
    const __m512i vd = _mm512_set1_epi32((int)delim);
    const __m512i vn = _mm512_set1_epi32('\n');
    const __m512i vr = _mm512_set1_epi32('\r');
    const __m512i ve = _mm512_set1_epi32((int)escape);

    Py_ssize_t i = 0;
    while (i + 16 <= n) {
        __m512i in = _mm512_loadu_si512((const void *)(src + i));
        __mmask16 md = _mm512_cmpeq_epi32_mask(in, vd);
        __mmask16 mn = _mm512_cmpeq_epi32_mask(in, vn);
        __mmask16 mr = _mm512_cmpeq_epi32_mask(in, vr);
        __mmask16 bad = md | mn | mr;
        if (has_escape) {
            bad |= _mm512_cmpeq_epi32_mask(in, ve);
        }
        if (bad != 0) {
            return i + (Py_ssize_t)__builtin_ctz((unsigned int)bad);
        }
        i += 16;
    }
    while (i < n) {
        uint32_t c = src[i];
        if (c == delim || c == '\n' || c == '\r') return i;
        if (has_escape && c == escape) return i;
        i++;
    }
    return n;
}

Py_ssize_t
_PySimd_csv_quoted_field_scan_x86_avx512bwvl(const uint8_t *src, Py_ssize_t n,
                                              uint8_t quote, uint8_t escape,
                                              int has_escape)
{
    const __m512i vq = _mm512_set1_epi8((char)quote);
    const __m512i ve = _mm512_set1_epi8((char)escape);

    Py_ssize_t i = 0;
    while (i + 64 <= n) {
        __m512i in = _mm512_loadu_si512((const void *)(src + i));
        __mmask64 bad = _mm512_cmpeq_epi8_mask(in, vq);
        if (has_escape) {
            bad = _kor_mask64(bad, _mm512_cmpeq_epi8_mask(in, ve));
        }
        if (bad != 0) {
            return i + (Py_ssize_t)__builtin_ctzll((unsigned long long)bad);
        }
        i += 64;
    }
    if (i < n) {
        __mmask64 tail = (((__mmask64)1) << (n - i)) - 1;
        __m512i in = _mm512_maskz_loadu_epi8(tail, (const void *)(src + i));
        __mmask64 bad = _mm512_cmpeq_epi8_mask(in, vq);
        if (has_escape) {
            bad = _kor_mask64(bad, _mm512_cmpeq_epi8_mask(in, ve));
        }
        bad &= tail;
        if (bad != 0) {
            return i + (Py_ssize_t)__builtin_ctzll((unsigned long long)bad);
        }
    }
    return n;
}

Py_ssize_t
_PySimd_csv_quoted_field_scan_ucs2_x86_avx512bwvl(const uint16_t *src,
                                                   Py_ssize_t n,
                                                   uint16_t quote,
                                                   uint16_t escape,
                                                   int has_escape)
{
    const __m512i vq = _mm512_set1_epi16((short)quote);
    const __m512i ve = _mm512_set1_epi16((short)escape);

    Py_ssize_t i = 0;
    while (i + 32 <= n) {
        __m512i in = _mm512_loadu_si512((const void *)(src + i));
        __mmask32 bad = _mm512_cmpeq_epi16_mask(in, vq);
        if (has_escape) {
            bad |= _mm512_cmpeq_epi16_mask(in, ve);
        }
        if (bad != 0) {
            return i + (Py_ssize_t)__builtin_ctz((unsigned int)bad);
        }
        i += 32;
    }
    while (i < n) {
        uint16_t c = src[i];
        if (c == quote) return i;
        if (has_escape && c == escape) return i;
        i++;
    }
    return n;
}

Py_ssize_t
_PySimd_csv_quoted_field_scan_ucs4_x86_avx512bwvl(const uint32_t *src,
                                                   Py_ssize_t n,
                                                   uint32_t quote,
                                                   uint32_t escape,
                                                   int has_escape)
{
    const __m512i vq = _mm512_set1_epi32((int)quote);
    const __m512i ve = _mm512_set1_epi32((int)escape);

    Py_ssize_t i = 0;
    while (i + 16 <= n) {
        __m512i in = _mm512_loadu_si512((const void *)(src + i));
        __mmask16 bad = _mm512_cmpeq_epi32_mask(in, vq);
        if (has_escape) {
            bad |= _mm512_cmpeq_epi32_mask(in, ve);
        }
        if (bad != 0) {
            return i + (Py_ssize_t)__builtin_ctz((unsigned int)bad);
        }
        i += 16;
    }
    while (i < n) {
        uint32_t c = src[i];
        if (c == quote) return i;
        if (has_escape && c == escape) return i;
        i++;
    }
    return n;
}


/* ------------------------------------------------------------------ */
/*  URL quote scan: vpshufb bitmap classifier (AVX-512 mask path)     */
/* ------------------------------------------------------------------ */

Py_ssize_t
_PySimd_url_quote_scan_bitmap_x86_avx512bwvl(const uint8_t *src,
                                              Py_ssize_t n,
                                              const uint8_t *bitmap_lo,
                                              const uint8_t *bitmap_hi)
{
    /* Broadcast the 16-byte bitmaps into all four 128-bit lanes. */
    __m128i lo_128 = _mm_loadu_si128((const __m128i *)bitmap_lo);
    __m128i hi_128 = _mm_loadu_si128((const __m128i *)bitmap_hi);
    __m512i tab_lo = _mm512_broadcast_i32x4(lo_128);
    __m512i tab_hi = _mm512_broadcast_i32x4(hi_128);
    const __m512i lo_mask = _mm512_set1_epi8(0x0F);

    Py_ssize_t i = 0;
    while (i + 64 <= n) {
        __m512i in = _mm512_loadu_si512((const void *)(src + i));
        __m512i nib_lo = _mm512_and_si512(in, lo_mask);
        __m512i nib_hi = _mm512_and_si512(
            _mm512_srli_epi16(in, 4), lo_mask);
        __m512i row_mask = _mm512_shuffle_epi8(tab_lo, nib_lo);
        __m512i col_mask = _mm512_shuffle_epi8(tab_hi, nib_hi);
        __m512i intersect = _mm512_and_si512(row_mask, col_mask);
        __mmask64 unsafe = _mm512_cmpeq_epi8_mask(intersect,
                                                   _mm512_setzero_si512());
        if (unsafe != 0) {
            return i + (Py_ssize_t)__builtin_ctzll(
                (unsigned long long)unsafe);
        }
        i += 64;
    }
    if (i < n) {
        __mmask64 tail = (((__mmask64)1) << (n - i)) - 1;
        __m512i in = _mm512_maskz_loadu_epi8(tail, (const void *)(src + i));
        __m512i nib_lo = _mm512_and_si512(in, lo_mask);
        __m512i nib_hi = _mm512_and_si512(
            _mm512_srli_epi16(in, 4), lo_mask);
        __m512i row_mask = _mm512_shuffle_epi8(tab_lo, nib_lo);
        __m512i col_mask = _mm512_shuffle_epi8(tab_hi, nib_hi);
        __m512i intersect = _mm512_and_si512(row_mask, col_mask);
        __mmask64 unsafe = _mm512_cmpeq_epi8_mask(intersect,
                                                   _mm512_setzero_si512());
        unsafe &= tail;
        if (unsafe != 0) {
            return i + (Py_ssize_t)__builtin_ctzll(
                (unsigned long long)unsafe);
        }
    }
    return n;
}

#endif  /* _Py_SIMD_HAVE_X86_AVX512BWVL */
