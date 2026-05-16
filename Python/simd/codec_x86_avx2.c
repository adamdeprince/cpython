/* AVX2 hex / base64 codec kernels.
 *
 * Hex encode/decode are real AVX2 implementations.  Base64 encode/decode
 * fall through to scalar in this kernel for now — Mula-style SIMD base64
 * is correct-but-fiddly and the validation logic in particular is easy
 * to get subtly wrong.  We'll revisit if benchmarks show base64 is the
 * bottleneck. */

#include "Python.h"
#include "pycore_simd.h"

#ifdef _Py_SIMD_HAVE_X86_AVX2

#include <immintrin.h>
#include <stdint.h>


/* ------------------------------------------------------------------ */
/*  hex_encode                                                        */
/* ------------------------------------------------------------------ */

void
_PySimd_hex_encode_x86_avx2(const uint8_t *src, Py_ssize_t n, uint8_t *dst)
{
    const __m256i hex_lut = _mm256_setr_epi8(
        '0','1','2','3','4','5','6','7','8','9','a','b','c','d','e','f',
        '0','1','2','3','4','5','6','7','8','9','a','b','c','d','e','f');
    const __m256i mask_lo = _mm256_set1_epi8(0x0f);

    while (n >= 32) {
        __m256i in = _mm256_loadu_si256((const __m256i *)src);
        __m256i hi = _mm256_and_si256(_mm256_srli_epi16(in, 4), mask_lo);
        __m256i lo = _mm256_and_si256(in, mask_lo);
        __m256i hi_chars = _mm256_shuffle_epi8(hex_lut, hi);
        __m256i lo_chars = _mm256_shuffle_epi8(hex_lut, lo);

        /* Per-lane interleave; permute to combine. */
        __m256i lo_pairs = _mm256_unpacklo_epi8(hi_chars, lo_chars);
        __m256i hi_pairs = _mm256_unpackhi_epi8(hi_chars, lo_chars);
        __m256i first  = _mm256_permute2x128_si256(lo_pairs, hi_pairs, 0x20);
        __m256i second = _mm256_permute2x128_si256(lo_pairs, hi_pairs, 0x31);

        _mm256_storeu_si256((__m256i *)dst,        first);
        _mm256_storeu_si256((__m256i *)(dst + 32), second);

        src += 32;
        dst += 64;
        n   -= 32;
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
_PySimd_hex_decode_x86_avx2(const uint8_t *src, Py_ssize_t n, uint8_t *dst)
{
    Py_ssize_t pos = 0;

    while (n - pos >= 32) {
        __m256i in = _mm256_loadu_si256((const __m256i *)(src + pos));
        __m256i lower = _mm256_or_si256(in, _mm256_set1_epi8(0x20));
        __m256i is_digit = _mm256_cmpgt_epi8(_mm256_set1_epi8(':'), lower);

        __m256i digit_val = _mm256_sub_epi8(lower, _mm256_set1_epi8('0'));
        __m256i alpha_val = _mm256_sub_epi8(
            lower, _mm256_set1_epi8((char)('a' - 10)));
        __m256i nibble = _mm256_blendv_epi8(alpha_val, digit_val, is_digit);

        /* Validate. */
        __m256i digit_ok = _mm256_cmpgt_epi8(
            _mm256_set1_epi8(10), digit_val);
        __m256i alpha_ok = _mm256_and_si256(
            _mm256_cmpgt_epi8(alpha_val, _mm256_set1_epi8(9)),
            _mm256_cmpgt_epi8(_mm256_set1_epi8(16), alpha_val));
        __m256i ok = _mm256_blendv_epi8(alpha_ok, digit_ok, is_digit);
        unsigned int bad_mask = (~_mm256_movemask_epi8(ok)) & 0xFFFFFFFFu;
        if (bad_mask) {
            int bad = __builtin_ctz(bad_mask);
            return pos + bad;
        }

        /* Pack pairs of nibbles via maddubs. */
        __m256i packed = _mm256_maddubs_epi16(
            nibble, _mm256_set1_epi16(0x0110));
        __m256i bytes = _mm256_packus_epi16(packed, packed);
        /* lane0 has [b0..b7], lane1 has [b8..b15] (each duplicated).
         * Permute to produce [b0..b15] in low 128 bits. */
        __m256i shuf = _mm256_permute4x64_epi64(bytes, 0b00001000);
        _mm_storeu_si128((__m128i *)(dst + pos / 2),
                         _mm256_castsi256_si128(shuf));
        pos += 32;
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
/*  b64_encode (Muła's AVX2 algorithm)                                */
/* ------------------------------------------------------------------ */

/* Convert 32 sextets (one per byte, value 0..63) to base64 ASCII chars
 * via range lookup with bias offsets:
 *   0..25  -> +'A'         (uppercase)
 *   26..51 -> +('a' - 26)  (lowercase)
 *   52..61 -> +('0' - 52)  (digit)
 *   62     -> +('+' - 62)
 *   63     -> +('/' - 63)
 * Bucket = (sextet > 25) + (sextet > 51) + (sextet > 61) + (sextet > 62)
 * Indices into a per-bucket offset table; vpshufb gives us the bias. */
static inline __m256i
avx2_b64_sextet_to_ascii(__m256i sextets)
{
    const __m256i offsets = _mm256_setr_epi8(
        'A', (char)('a' - 26), (char)('0' - 52), (char)('+' - 62), (char)('/' - 63),
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        'A', (char)('a' - 26), (char)('0' - 52), (char)('+' - 62), (char)('/' - 63),
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
    __m256i b0 = _mm256_cmpgt_epi8(sextets, _mm256_set1_epi8(25));
    __m256i b1 = _mm256_cmpgt_epi8(sextets, _mm256_set1_epi8(51));
    __m256i b2 = _mm256_cmpgt_epi8(sextets, _mm256_set1_epi8(61));
    __m256i b3 = _mm256_cmpgt_epi8(sextets, _mm256_set1_epi8(62));
    __m256i bucket = _mm256_sub_epi8(_mm256_setzero_si256(), b0);
    bucket = _mm256_sub_epi8(bucket, b1);
    bucket = _mm256_sub_epi8(bucket, b2);
    bucket = _mm256_sub_epi8(bucket, b3);
    __m256i bias = _mm256_shuffle_epi8(offsets, bucket);
    return _mm256_add_epi8(sextets, bias);
}


Py_ssize_t
_PySimd_b64_encode_x86_avx2(const uint8_t *src, Py_ssize_t n, uint8_t *dst)
{
    static const char alpha[] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

    Py_ssize_t groups = n / 3;
    Py_ssize_t out_groups = 0;

    /* SIMD loop: 24 input bytes -> 32 output chars per iteration.
     * Two 128-bit loads at src+0 and src+12 avoid the classic src-4
     * underread trick: each 128-bit lane independently encodes 12
     * input bytes (4 quartets), and the lanes share the same shuffle.
     *
     * We stop with 24 input bytes still safely loadable (24 here, then
     * one more 16-byte read at +12 = +28 max).  Need n - consumed >= 28
     * for the loop to be safe; scalar tail handles the rest. */

    /* Per-lane shuffle: rearranges each 32-bit lane into [b2, b1, b0, 0]
     * so that LE-reading the 32-bit lane gives N = (b0 << 16) | (b1 << 8)
     * | b2 — the 24-bit BE base64 number — in the low 24 bits. */
    const __m256i shuf = _mm256_setr_epi8(
         2,  1,  0, -1,    /* quartet 0 = src[0..2] */
         5,  4,  3, -1,    /* quartet 1 = src[3..5] */
         8,  7,  6, -1,    /* quartet 2 = src[6..8] */
        11, 10,  9, -1,    /* quartet 3 = src[9..11] */
         2,  1,  0, -1,    /* quartet 4 = src[12..14] (from second load) */
         5,  4,  3, -1,    /* quartet 5 = src[15..17] */
         8,  7,  6, -1,    /* quartet 6 = src[18..20] */
        11, 10,  9, -1);   /* quartet 7 = src[21..23] */

    while (n >= 28) {
        __m128i lo = _mm_loadu_si128((const __m128i *)src);
        __m128i hi = _mm_loadu_si128((const __m128i *)(src + 12));
        __m256i in = _mm256_set_m128i(hi, lo);

        __m256i N = _mm256_shuffle_epi8(in, shuf);
        /* Each 32-bit lane: bits 0..23 = N, bits 24..31 = 0 (vpshufb
         * with index -1 = 0xFF returns zero for that byte). */

        /* Extract 4 sextets per 32-bit lane, placing each in its own
         * output byte:
         *   byte 0: s0 = (N >> 18) & 0x3F          -> shift right 18
         *   byte 1: s1 = (N >> 12) & 0x3F  at bit 8  -> shift right 4, mask
         *   byte 2: s2 = (N >>  6) & 0x3F  at bit 16 -> shift left 10, mask
         *   byte 3: s3 = (N      ) & 0x3F  at bit 24 -> shift left 24, mask */
        __m256i v0 = _mm256_and_si256(
            _mm256_srli_epi32(N, 18), _mm256_set1_epi32(0x0000003F));
        __m256i v1 = _mm256_and_si256(
            _mm256_srli_epi32(N,  4), _mm256_set1_epi32(0x00003F00));
        __m256i v2 = _mm256_and_si256(
            _mm256_slli_epi32(N, 10), _mm256_set1_epi32(0x003F0000));
        __m256i v3 = _mm256_and_si256(
            _mm256_slli_epi32(N, 24), _mm256_set1_epi32(0x3F000000));
        __m256i sextets = _mm256_or_si256(
            _mm256_or_si256(v0, v1),
            _mm256_or_si256(v2, v3));

        __m256i ascii = avx2_b64_sextet_to_ascii(sextets);
        _mm256_storeu_si256((__m256i *)dst, ascii);

        src += 24;
        dst += 32;
        n   -= 24;
        out_groups += 8;
    }

    /* Scalar tail handles the residual whole groups. */
    Py_ssize_t tail_groups = n / 3;
    for (Py_ssize_t g = 0; g < tail_groups; g++) {
        uint32_t v = ((uint32_t)src[0] << 16)
                   | ((uint32_t)src[1] <<  8)
                   | ((uint32_t)src[2]);
        dst[0] = (uint8_t)alpha[(v >> 18) & 0x3f];
        dst[1] = (uint8_t)alpha[(v >> 12) & 0x3f];
        dst[2] = (uint8_t)alpha[(v >>  6) & 0x3f];
        dst[3] = (uint8_t)alpha[(v      ) & 0x3f];
        src += 3;
        dst += 4;
        out_groups++;
    }

    (void)groups;
    return out_groups;
}

/* ------------------------------------------------------------------ */
/*  b64_decode (Muła-style AVX2)                                      */
/* ------------------------------------------------------------------ */

Py_ssize_t
_PySimd_b64_decode_x86_avx2(const uint8_t *src, Py_ssize_t n, uint8_t *dst)
{
    Py_ssize_t pos = 0;
    Py_ssize_t bytes_out = 0;

    /* Iterate while there are at least 32 chars to consume AND we won't
     * overrun dst on the 24-byte store (which we issue as 16 + 8 — see
     * below — so no actual overrun, but stay conservative by leaving
     * the last 32-char block to scalar). */
    while (n - pos >= 64) {
        __m256i in = _mm256_loadu_si256((const __m256i *)(src + pos));

        /* Per-byte range membership + value. */
        __m256i is_upper = _mm256_and_si256(
            _mm256_cmpgt_epi8(in, _mm256_set1_epi8('A' - 1)),
            _mm256_cmpgt_epi8(_mm256_set1_epi8('Z' + 1), in));
        __m256i is_lower = _mm256_and_si256(
            _mm256_cmpgt_epi8(in, _mm256_set1_epi8('a' - 1)),
            _mm256_cmpgt_epi8(_mm256_set1_epi8('z' + 1), in));
        __m256i is_digit = _mm256_and_si256(
            _mm256_cmpgt_epi8(in, _mm256_set1_epi8('0' - 1)),
            _mm256_cmpgt_epi8(_mm256_set1_epi8('9' + 1), in));
        __m256i is_plus = _mm256_cmpeq_epi8(in, _mm256_set1_epi8('+'));
        __m256i is_slash = _mm256_cmpeq_epi8(in, _mm256_set1_epi8('/'));

        __m256i valid = _mm256_or_si256(
            _mm256_or_si256(is_upper, is_lower),
            _mm256_or_si256(is_digit,
                _mm256_or_si256(is_plus, is_slash)));
        unsigned int invalid = (~_mm256_movemask_epi8(valid)) & 0xFFFFFFFFu;
        if (invalid) {
            return -1;
        }

        __m256i upper_val = _mm256_sub_epi8(in, _mm256_set1_epi8('A'));
        __m256i lower_val = _mm256_sub_epi8(
            in, _mm256_set1_epi8((char)('a' - 26)));
        __m256i digit_val = _mm256_sub_epi8(
            in, _mm256_set1_epi8((char)('0' - 52)));

        __m256i sextets = _mm256_and_si256(is_upper, upper_val);
        sextets = _mm256_or_si256(sextets,
            _mm256_and_si256(is_lower, lower_val));
        sextets = _mm256_or_si256(sextets,
            _mm256_and_si256(is_digit, digit_val));
        sextets = _mm256_or_si256(sextets,
            _mm256_and_si256(is_plus, _mm256_set1_epi8(62)));
        sextets = _mm256_or_si256(sextets,
            _mm256_and_si256(is_slash, _mm256_set1_epi8(63)));

        /* Pack 32 sextets (8 quartets) -> 24 bytes.
         *   maddubs(sextets, [0x40, 0x01, 0x40, 0x01, ...]) gives 16-bit
         *     lanes containing (s0<<6 | s1), (s2<<6 | s3), ...
         *   madd_epi16(prev, [0x1000, 0x0001, ...]) gives 32-bit lanes
         *     containing the full 24-bit packed value (s0..s3 in BE bit
         *     order: s0 = top 6 bits). */
        __m256i merged_ab = _mm256_maddubs_epi16(
            sextets, _mm256_set1_epi32(0x01400140));
        __m256i merged = _mm256_madd_epi16(
            merged_ab, _mm256_set1_epi32(0x00011000));

        /* Each 32-bit lane has the packed value in LE bytes: byte 0 =
         * base64 output byte 2, byte 1 = byte 1, byte 2 = byte 0,
         * byte 3 = zero.  Reverse bytes 0..2 per lane and drop byte 3. */
        const __m256i compact = _mm256_setr_epi8(
             2,  1,  0,  6,  5,  4, 10,  9,  8, 14, 13, 12,
            -1, -1, -1, -1,
             2,  1,  0,  6,  5,  4, 10,  9,  8, 14, 13, 12,
            -1, -1, -1, -1);
        __m256i compacted = _mm256_shuffle_epi8(merged, compact);

        /* Cross-lane consolidate: lane 0's valid bytes are at positions
         * 0..11; lane 1's at 16..27.  vpermd packs them contiguously. */
        const __m256i pack_idx = _mm256_setr_epi32(0, 1, 2, 4, 5, 6, 0, 0);
        __m256i packed = _mm256_permutevar8x32_epi32(compacted, pack_idx);

        /* Store exactly 24 bytes: 16 + 8. */
        _mm_storeu_si128((__m128i *)(dst + bytes_out),
                         _mm256_castsi256_si128(packed));
        _mm_storel_epi64((__m128i *)(dst + bytes_out + 16),
                         _mm256_extracti128_si256(packed, 1));

        pos += 32;
        bytes_out += 24;
    }

    /* Scalar tail handles the final groups exactly (no over-write). */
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
/*  bytes.lower / bytes.upper — ASCII case fold                       */
/* ------------------------------------------------------------------ */

/* For each input byte b:
 *   - compute off = b - 'A' (or - 'a' for upper)
 *   - if off < 26 (as unsigned): it's an A-Z (or a-z) letter
 *   - XOR 0x20 to toggle case
 * The "unsigned < 26" check uses the saturating subtract trick:
 *   subus_epu8(off, 25) returns 0 iff off in [0, 25] (= letter range).
 *
 * Each iteration processes 32 input bytes with ~5 SIMD ops:
 *   1 sub_epi8 (offset)
 *   1 subs_epu8 (clamp)
 *   1 cmpeq_epi8 (mask)
 *   1 and_si256 (mask & 0x20)
 *   1 xor_si256 (apply)
 * Plus load + store.  Pure throughput; no carry across iterations. */

static inline __m256i
avx2_case_fold(__m256i in, char letter_base)
{
    __m256i off = _mm256_sub_epi8(in, _mm256_set1_epi8(letter_base));
    __m256i clamp = _mm256_subs_epu8(off, _mm256_set1_epi8(25));
    __m256i is_letter = _mm256_cmpeq_epi8(clamp, _mm256_setzero_si256());
    __m256i flip = _mm256_and_si256(is_letter, _mm256_set1_epi8(0x20));
    return _mm256_xor_si256(in, flip);
}

void
_PySimd_bytes_lower_x86_avx2(const uint8_t *src, Py_ssize_t n, uint8_t *dst)
{
    Py_ssize_t i = 0;
    while (i + 32 <= n) {
        __m256i in = _mm256_loadu_si256((const __m256i *)(src + i));
        _mm256_storeu_si256((__m256i *)(dst + i), avx2_case_fold(in, 'A'));
        i += 32;
    }
    for (; i < n; i++) {
        uint8_t b = src[i];
        uint8_t off = (uint8_t)(b - 'A');
        dst[i] = (uint8_t)(b ^ ((off < 26) ? 0x20 : 0));
    }
}

void
_PySimd_bytes_upper_x86_avx2(const uint8_t *src, Py_ssize_t n, uint8_t *dst)
{
    Py_ssize_t i = 0;
    while (i + 32 <= n) {
        __m256i in = _mm256_loadu_si256((const __m256i *)(src + i));
        _mm256_storeu_si256((__m256i *)(dst + i), avx2_case_fold(in, 'a'));
        i += 32;
    }
    for (; i < n; i++) {
        uint8_t b = src[i];
        uint8_t off = (uint8_t)(b - 'a');
        dst[i] = (uint8_t)(b ^ ((off < 26) ? 0x20 : 0));
    }
}


/* ------------------------------------------------------------------ */
/*  JSON string-scan: find first `"`, `\`, or (strict) control byte   */
/* ------------------------------------------------------------------ */

Py_ssize_t
_PySimd_json_scan_string_x86_avx2(const uint8_t *src, Py_ssize_t n,
                                  int strict)
{
    const __m256i quote = _mm256_set1_epi8('"');
    const __m256i bslash = _mm256_set1_epi8('\\');
    /* For control char detection: byte < 0x20 iff (byte & 0xE0) == 0. */
    const __m256i ctrl_top3 = _mm256_set1_epi8((char)0xE0);

    Py_ssize_t i = 0;
    while (i + 32 <= n) {
        __m256i in = _mm256_loadu_si256((const __m256i *)(src + i));
        __m256i sm = _mm256_or_si256(
            _mm256_cmpeq_epi8(in, quote),
            _mm256_cmpeq_epi8(in, bslash));
        if (strict) {
            __m256i ctrl = _mm256_cmpeq_epi8(
                _mm256_and_si256(in, ctrl_top3), _mm256_setzero_si256());
            sm = _mm256_or_si256(sm, ctrl);
        }
        unsigned int m = (unsigned int)_mm256_movemask_epi8(sm);
        if (m) {
            return i + (Py_ssize_t)__builtin_ctz(m);
        }
        i += 32;
    }
    /* Scalar tail. */
    while (i < n) {
        uint8_t b = src[i];
        if (b == '"' || b == '\\') return i;
        if (strict && b < 0x20) return i;
        i++;
    }
    return n;
}

/* UCS2: 16 chars per 256-bit register (16 × uint16_t).  cmpeq_epi16
 * gives a 16-bit-element mask; movemask_epi8 spreads each match across
 * 2 bits, so the char index is ctz(mask) / 2. */
Py_ssize_t
_PySimd_json_scan_string_ucs2_x86_avx2(const uint16_t *src, Py_ssize_t n,
                                       int strict)
{
    const __m256i quote = _mm256_set1_epi16('"');
    const __m256i bslash = _mm256_set1_epi16('\\');
    /* c < 0x20 ⇔ (c & 0xFFE0) == 0. */
    const __m256i ctrl_top = _mm256_set1_epi16((short)0xFFE0);

    Py_ssize_t i = 0;
    while (i + 16 <= n) {
        __m256i in = _mm256_loadu_si256((const __m256i *)(src + i));
        __m256i sm = _mm256_or_si256(
            _mm256_cmpeq_epi16(in, quote),
            _mm256_cmpeq_epi16(in, bslash));
        if (strict) {
            __m256i ctrl = _mm256_cmpeq_epi16(
                _mm256_and_si256(in, ctrl_top), _mm256_setzero_si256());
            sm = _mm256_or_si256(sm, ctrl);
        }
        unsigned int mask = (unsigned int)_mm256_movemask_epi8(sm);
        if (mask) {
            /* Each matched 16-bit char shows up as 2 consecutive bits. */
            return i + (Py_ssize_t)(__builtin_ctz(mask) >> 1);
        }
        i += 16;
    }
    while (i < n) {
        uint16_t c = src[i];
        if (c == '"' || c == '\\') return i;
        if (strict && c < 0x20) return i;
        i++;
    }
    return n;
}

/* UCS4: 8 chars per 256-bit register (8 × uint32_t).  cmpeq_epi32
 * matches give 4 consecutive bits in movemask_epi8 — ctz(mask) / 4. */
Py_ssize_t
_PySimd_json_scan_string_ucs4_x86_avx2(const uint32_t *src, Py_ssize_t n,
                                       int strict)
{
    const __m256i quote = _mm256_set1_epi32('"');
    const __m256i bslash = _mm256_set1_epi32('\\');
    /* c < 0x20 ⇔ (c & 0xFFFFFFE0) == 0. */
    const __m256i ctrl_top = _mm256_set1_epi32((int)0xFFFFFFE0u);

    Py_ssize_t i = 0;
    while (i + 8 <= n) {
        __m256i in = _mm256_loadu_si256((const __m256i *)(src + i));
        __m256i sm = _mm256_or_si256(
            _mm256_cmpeq_epi32(in, quote),
            _mm256_cmpeq_epi32(in, bslash));
        if (strict) {
            __m256i ctrl = _mm256_cmpeq_epi32(
                _mm256_and_si256(in, ctrl_top), _mm256_setzero_si256());
            sm = _mm256_or_si256(sm, ctrl);
        }
        unsigned int mask = (unsigned int)_mm256_movemask_epi8(sm);
        if (mask) {
            return i + (Py_ssize_t)(__builtin_ctz(mask) >> 2);
        }
        i += 8;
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
/*  JSON ensure_ascii=True escape scan: find first char needing       */
/*  escape in the output: '"', '\\', c < 0x20, or c > 0x7E.           */
/* ------------------------------------------------------------------ */

Py_ssize_t
_PySimd_json_escape_scan_ascii_x86_avx2(const uint8_t *src, Py_ssize_t n)
{
    const __m256i quote = _mm256_set1_epi8('"');
    const __m256i bslash = _mm256_set1_epi8('\\');
    /* c < 0x20 ⇔ (c & 0xE0) == 0. */
    const __m256i ctrl_top3 = _mm256_set1_epi8((char)0xE0);
    /* c > 0x7E ⇔ c >= 0x7F ⇔ subus(0x7F, c) == 0. */
    const __m256i hi_thresh = _mm256_set1_epi8(0x7F);

    Py_ssize_t i = 0;
    while (i + 32 <= n) {
        __m256i in = _mm256_loadu_si256((const __m256i *)(src + i));
        __m256i eq_q = _mm256_cmpeq_epi8(in, quote);
        __m256i eq_b = _mm256_cmpeq_epi8(in, bslash);
        __m256i is_ctrl = _mm256_cmpeq_epi8(
            _mm256_and_si256(in, ctrl_top3), _mm256_setzero_si256());
        __m256i is_hi = _mm256_cmpeq_epi8(
            _mm256_subs_epu8(hi_thresh, in), _mm256_setzero_si256());
        __m256i bad = _mm256_or_si256(
            _mm256_or_si256(eq_q, eq_b),
            _mm256_or_si256(is_ctrl, is_hi));
        unsigned int m = (unsigned int)_mm256_movemask_epi8(bad);
        if (m) return i + (Py_ssize_t)__builtin_ctz(m);
        i += 32;
    }
    while (i < n) {
        uint8_t c = src[i];
        if (c < 0x20 || c > 0x7E || c == '"' || c == '\\') return i;
        i++;
    }
    return n;
}

Py_ssize_t
_PySimd_json_escape_scan_ascii_ucs2_x86_avx2(const uint16_t *src, Py_ssize_t n)
{
    const __m256i quote = _mm256_set1_epi16('"');
    const __m256i bslash = _mm256_set1_epi16('\\');
    /* c < 0x20 ⇔ (c & 0xFFE0) == 0. */
    const __m256i ctrl_top = _mm256_set1_epi16((short)0xFFE0);
    /* c > 0x7E ⇔ (c & 0xFF80) != 0  (any bit >= 0x80 set). */
    const __m256i hi_mask = _mm256_set1_epi16((short)0xFF80);

    Py_ssize_t i = 0;
    while (i + 16 <= n) {
        __m256i in = _mm256_loadu_si256((const __m256i *)(src + i));
        __m256i eq_q = _mm256_cmpeq_epi16(in, quote);
        __m256i eq_b = _mm256_cmpeq_epi16(in, bslash);
        __m256i is_ctrl = _mm256_cmpeq_epi16(
            _mm256_and_si256(in, ctrl_top), _mm256_setzero_si256());
        /* hi: (c & hi_mask) != 0 — i.e. NOT (and == 0). */
        __m256i hi_zero = _mm256_cmpeq_epi16(
            _mm256_and_si256(in, hi_mask), _mm256_setzero_si256());
        __m256i is_hi = _mm256_xor_si256(hi_zero,
                                         _mm256_set1_epi16(-1));
        __m256i bad = _mm256_or_si256(
            _mm256_or_si256(eq_q, eq_b),
            _mm256_or_si256(is_ctrl, is_hi));
        unsigned int m = (unsigned int)_mm256_movemask_epi8(bad);
        if (m) return i + (Py_ssize_t)(__builtin_ctz(m) >> 1);
        i += 16;
    }
    while (i < n) {
        uint16_t c = src[i];
        if (c < 0x20 || c > 0x7E || c == '"' || c == '\\') return i;
        i++;
    }
    return n;
}

Py_ssize_t
_PySimd_json_escape_scan_ascii_ucs4_x86_avx2(const uint32_t *src, Py_ssize_t n)
{
    const __m256i quote = _mm256_set1_epi32('"');
    const __m256i bslash = _mm256_set1_epi32('\\');
    const __m256i ctrl_top = _mm256_set1_epi32((int)0xFFFFFFE0u);
    const __m256i hi_mask = _mm256_set1_epi32((int)0xFFFFFF80u);

    Py_ssize_t i = 0;
    while (i + 8 <= n) {
        __m256i in = _mm256_loadu_si256((const __m256i *)(src + i));
        __m256i eq_q = _mm256_cmpeq_epi32(in, quote);
        __m256i eq_b = _mm256_cmpeq_epi32(in, bslash);
        __m256i is_ctrl = _mm256_cmpeq_epi32(
            _mm256_and_si256(in, ctrl_top), _mm256_setzero_si256());
        __m256i hi_zero = _mm256_cmpeq_epi32(
            _mm256_and_si256(in, hi_mask), _mm256_setzero_si256());
        __m256i is_hi = _mm256_xor_si256(hi_zero,
                                         _mm256_set1_epi32(-1));
        __m256i bad = _mm256_or_si256(
            _mm256_or_si256(eq_q, eq_b),
            _mm256_or_si256(is_ctrl, is_hi));
        unsigned int m = (unsigned int)_mm256_movemask_epi8(bad);
        if (m) return i + (Py_ssize_t)(__builtin_ctz(m) >> 2);
        i += 8;
    }
    while (i < n) {
        uint32_t c = src[i];
        if (c < 0x20 || c > 0x7E || c == '"' || c == '\\') return i;
        i++;
    }
    return n;
}


/* ------------------------------------------------------------------ */
/*  HTML escape scan: '&', '<', '>' (always) + '"', '\'' (when quote) */
/* ------------------------------------------------------------------ */

Py_ssize_t
_PySimd_html_escape_scan_x86_avx2(const uint8_t *src, Py_ssize_t n, int quote)
{
    const __m256i amp = _mm256_set1_epi8('&');
    const __m256i lt  = _mm256_set1_epi8('<');
    const __m256i gt  = _mm256_set1_epi8('>');
    const __m256i dq  = _mm256_set1_epi8('"');
    const __m256i sq  = _mm256_set1_epi8('\'');

    Py_ssize_t i = 0;
    while (i + 32 <= n) {
        __m256i in = _mm256_loadu_si256((const __m256i *)(src + i));
        __m256i bad = _mm256_or_si256(
            _mm256_or_si256(
                _mm256_cmpeq_epi8(in, amp),
                _mm256_cmpeq_epi8(in, lt)),
            _mm256_cmpeq_epi8(in, gt));
        if (quote) {
            bad = _mm256_or_si256(bad,
                _mm256_or_si256(
                    _mm256_cmpeq_epi8(in, dq),
                    _mm256_cmpeq_epi8(in, sq)));
        }
        unsigned int m = (unsigned int)_mm256_movemask_epi8(bad);
        if (m) return i + (Py_ssize_t)__builtin_ctz(m);
        i += 32;
    }
    while (i < n) {
        uint8_t c = src[i];
        if (c == '&' || c == '<' || c == '>') return i;
        if (quote && (c == '"' || c == '\'')) return i;
        i++;
    }
    return n;
}

Py_ssize_t
_PySimd_html_escape_scan_ucs2_x86_avx2(const uint16_t *src, Py_ssize_t n,
                                       int quote)
{
    const __m256i amp = _mm256_set1_epi16('&');
    const __m256i lt  = _mm256_set1_epi16('<');
    const __m256i gt  = _mm256_set1_epi16('>');
    const __m256i dq  = _mm256_set1_epi16('"');
    const __m256i sq  = _mm256_set1_epi16('\'');

    Py_ssize_t i = 0;
    while (i + 16 <= n) {
        __m256i in = _mm256_loadu_si256((const __m256i *)(src + i));
        __m256i bad = _mm256_or_si256(
            _mm256_or_si256(
                _mm256_cmpeq_epi16(in, amp),
                _mm256_cmpeq_epi16(in, lt)),
            _mm256_cmpeq_epi16(in, gt));
        if (quote) {
            bad = _mm256_or_si256(bad,
                _mm256_or_si256(
                    _mm256_cmpeq_epi16(in, dq),
                    _mm256_cmpeq_epi16(in, sq)));
        }
        unsigned int m = (unsigned int)_mm256_movemask_epi8(bad);
        if (m) return i + (Py_ssize_t)(__builtin_ctz(m) >> 1);
        i += 16;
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
_PySimd_html_escape_scan_ucs4_x86_avx2(const uint32_t *src, Py_ssize_t n,
                                       int quote)
{
    const __m256i amp = _mm256_set1_epi32('&');
    const __m256i lt  = _mm256_set1_epi32('<');
    const __m256i gt  = _mm256_set1_epi32('>');
    const __m256i dq  = _mm256_set1_epi32('"');
    const __m256i sq  = _mm256_set1_epi32('\'');

    Py_ssize_t i = 0;
    while (i + 8 <= n) {
        __m256i in = _mm256_loadu_si256((const __m256i *)(src + i));
        __m256i bad = _mm256_or_si256(
            _mm256_or_si256(
                _mm256_cmpeq_epi32(in, amp),
                _mm256_cmpeq_epi32(in, lt)),
            _mm256_cmpeq_epi32(in, gt));
        if (quote) {
            bad = _mm256_or_si256(bad,
                _mm256_or_si256(
                    _mm256_cmpeq_epi32(in, dq),
                    _mm256_cmpeq_epi32(in, sq)));
        }
        unsigned int m = (unsigned int)_mm256_movemask_epi8(bad);
        if (m) return i + (Py_ssize_t)(__builtin_ctz(m) >> 2);
        i += 8;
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
_PySimd_csv_field_scan_x86_avx2(const uint8_t *src, Py_ssize_t n,
                                 uint8_t delim, uint8_t escape, int has_escape)
{
    const __m256i vd = _mm256_set1_epi8((char)delim);
    const __m256i vn = _mm256_set1_epi8('\n');
    const __m256i vr = _mm256_set1_epi8('\r');
    const __m256i ve = _mm256_set1_epi8((char)escape);

    Py_ssize_t i = 0;
    while (i + 32 <= n) {
        __m256i in = _mm256_loadu_si256((const __m256i *)(src + i));
        __m256i bad = _mm256_or_si256(
            _mm256_or_si256(
                _mm256_cmpeq_epi8(in, vd),
                _mm256_cmpeq_epi8(in, vn)),
            _mm256_cmpeq_epi8(in, vr));
        if (has_escape) {
            bad = _mm256_or_si256(bad, _mm256_cmpeq_epi8(in, ve));
        }
        unsigned int m = (unsigned int)_mm256_movemask_epi8(bad);
        if (m) return i + (Py_ssize_t)__builtin_ctz(m);
        i += 32;
    }
    while (i < n) {
        uint8_t c = src[i];
        if (c == delim || c == '\n' || c == '\r') return i;
        if (has_escape && c == escape) return i;
        i++;
    }
    return n;
}

Py_ssize_t
_PySimd_csv_field_scan_ucs2_x86_avx2(const uint16_t *src, Py_ssize_t n,
                                      uint16_t delim, uint16_t escape,
                                      int has_escape)
{
    const __m256i vd = _mm256_set1_epi16((short)delim);
    const __m256i vn = _mm256_set1_epi16('\n');
    const __m256i vr = _mm256_set1_epi16('\r');
    const __m256i ve = _mm256_set1_epi16((short)escape);

    Py_ssize_t i = 0;
    while (i + 16 <= n) {
        __m256i in = _mm256_loadu_si256((const __m256i *)(src + i));
        __m256i bad = _mm256_or_si256(
            _mm256_or_si256(
                _mm256_cmpeq_epi16(in, vd),
                _mm256_cmpeq_epi16(in, vn)),
            _mm256_cmpeq_epi16(in, vr));
        if (has_escape) {
            bad = _mm256_or_si256(bad, _mm256_cmpeq_epi16(in, ve));
        }
        unsigned int m = (unsigned int)_mm256_movemask_epi8(bad);
        if (m) return i + (Py_ssize_t)(__builtin_ctz(m) >> 1);
        i += 16;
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
_PySimd_csv_field_scan_ucs4_x86_avx2(const uint32_t *src, Py_ssize_t n,
                                      uint32_t delim, uint32_t escape,
                                      int has_escape)
{
    const __m256i vd = _mm256_set1_epi32((int)delim);
    const __m256i vn = _mm256_set1_epi32('\n');
    const __m256i vr = _mm256_set1_epi32('\r');
    const __m256i ve = _mm256_set1_epi32((int)escape);

    Py_ssize_t i = 0;
    while (i + 8 <= n) {
        __m256i in = _mm256_loadu_si256((const __m256i *)(src + i));
        __m256i bad = _mm256_or_si256(
            _mm256_or_si256(
                _mm256_cmpeq_epi32(in, vd),
                _mm256_cmpeq_epi32(in, vn)),
            _mm256_cmpeq_epi32(in, vr));
        if (has_escape) {
            bad = _mm256_or_si256(bad, _mm256_cmpeq_epi32(in, ve));
        }
        unsigned int m = (unsigned int)_mm256_movemask_epi8(bad);
        if (m) return i + (Py_ssize_t)(__builtin_ctz(m) >> 2);
        i += 8;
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
_PySimd_csv_quoted_field_scan_x86_avx2(const uint8_t *src, Py_ssize_t n,
                                        uint8_t quote, uint8_t escape,
                                        int has_escape)
{
    const __m256i vq = _mm256_set1_epi8((char)quote);
    const __m256i ve = _mm256_set1_epi8((char)escape);

    Py_ssize_t i = 0;
    while (i + 32 <= n) {
        __m256i in = _mm256_loadu_si256((const __m256i *)(src + i));
        __m256i bad = _mm256_cmpeq_epi8(in, vq);
        if (has_escape) {
            bad = _mm256_or_si256(bad, _mm256_cmpeq_epi8(in, ve));
        }
        unsigned int m = (unsigned int)_mm256_movemask_epi8(bad);
        if (m) return i + (Py_ssize_t)__builtin_ctz(m);
        i += 32;
    }
    while (i < n) {
        uint8_t c = src[i];
        if (c == quote) return i;
        if (has_escape && c == escape) return i;
        i++;
    }
    return n;
}

Py_ssize_t
_PySimd_csv_quoted_field_scan_ucs2_x86_avx2(const uint16_t *src, Py_ssize_t n,
                                             uint16_t quote, uint16_t escape,
                                             int has_escape)
{
    const __m256i vq = _mm256_set1_epi16((short)quote);
    const __m256i ve = _mm256_set1_epi16((short)escape);

    Py_ssize_t i = 0;
    while (i + 16 <= n) {
        __m256i in = _mm256_loadu_si256((const __m256i *)(src + i));
        __m256i bad = _mm256_cmpeq_epi16(in, vq);
        if (has_escape) {
            bad = _mm256_or_si256(bad, _mm256_cmpeq_epi16(in, ve));
        }
        unsigned int m = (unsigned int)_mm256_movemask_epi8(bad);
        if (m) return i + (Py_ssize_t)(__builtin_ctz(m) >> 1);
        i += 16;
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
_PySimd_csv_quoted_field_scan_ucs4_x86_avx2(const uint32_t *src, Py_ssize_t n,
                                             uint32_t quote, uint32_t escape,
                                             int has_escape)
{
    const __m256i vq = _mm256_set1_epi32((int)quote);
    const __m256i ve = _mm256_set1_epi32((int)escape);

    Py_ssize_t i = 0;
    while (i + 8 <= n) {
        __m256i in = _mm256_loadu_si256((const __m256i *)(src + i));
        __m256i bad = _mm256_cmpeq_epi32(in, vq);
        if (has_escape) {
            bad = _mm256_or_si256(bad, _mm256_cmpeq_epi32(in, ve));
        }
        unsigned int m = (unsigned int)_mm256_movemask_epi8(bad);
        if (m) return i + (Py_ssize_t)(__builtin_ctz(m) >> 2);
        i += 8;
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
/*  URL quote scan: vpshufb bitmap classifier                         */
/* ------------------------------------------------------------------ */

Py_ssize_t
_PySimd_url_quote_scan_bitmap_x86_avx2(const uint8_t *src, Py_ssize_t n,
                                        const uint8_t *bitmap_lo,
                                        const uint8_t *bitmap_hi)
{
    /* Broadcast the 16-byte bitmaps into both 128-bit lanes of a YMM,
     * since vpshufb operates per lane. */
    __m128i lo_128 = _mm_loadu_si128((const __m128i *)bitmap_lo);
    __m128i hi_128 = _mm_loadu_si128((const __m128i *)bitmap_hi);
    __m256i tab_lo = _mm256_broadcastsi128_si256(lo_128);
    __m256i tab_hi = _mm256_broadcastsi128_si256(hi_128);
    const __m256i lo_mask = _mm256_set1_epi8(0x0F);

    Py_ssize_t i = 0;
    while (i + 32 <= n) {
        __m256i in = _mm256_loadu_si256((const __m256i *)(src + i));
        /* Extract low nibble (already 0..15, no mask needed for vpshufb
         * which would treat values 16+ specially, but here in_lo is
         * the input byte itself — vpshufb masks high bit to zero the
         * output.  AND with 0x0F to clear high nibble first. */
        __m256i nib_lo = _mm256_and_si256(in, lo_mask);
        /* Extract high nibble: shift right by 4 (using 16-bit shift then
         * AND with 0x0F to mask out the high half's contribution). */
        __m256i nib_hi = _mm256_and_si256(
            _mm256_srli_epi16(in, 4), lo_mask);
        __m256i row_mask = _mm256_shuffle_epi8(tab_lo, nib_lo);
        __m256i col_mask = _mm256_shuffle_epi8(tab_hi, nib_hi);
        __m256i intersect = _mm256_and_si256(row_mask, col_mask);
        /* unsafe iff intersect byte is 0 */
        __m256i unsafe = _mm256_cmpeq_epi8(intersect,
                                           _mm256_setzero_si256());
        unsigned int m = (unsigned int)_mm256_movemask_epi8(unsafe);
        if (m) return i + (Py_ssize_t)__builtin_ctz(m);
        i += 32;
    }
    /* Scalar tail. */
    while (i < n) {
        uint8_t b = src[i];
        if ((bitmap_lo[b & 0x0F] & bitmap_hi[b >> 4]) == 0) return i;
        i++;
    }
    return n;
}

#endif  /* _Py_SIMD_HAVE_X86_AVX2 */
