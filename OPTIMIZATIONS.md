# SIMD Optimizations

Tracking what's been SIMDified, by which ISA backends, and what's
planned next. The companion file `BENCHMARKS.md` has measured numbers.

## Architecture

Runtime SIMD dispatch via a single global vtable selected once at
interpreter startup. Hot paths call the function pointer directly — no
per-call CPU checks, no branching on backend identity. See
`Include/internal/pycore_simd.h` for the API and
`Python/simd_dispatch.c` for the selection logic.

The vtable starts statically initialized to the generic (portable)
backend. `_PySimd_Init`, called from `pycore_init_runtime` early in
startup, swaps the function pointers to the chosen backend before
any subsystem can run an ASCII-decoding hot path.

### Selection inputs (highest priority first)

1. `-X simd=NAME` command-line option
2. `PYTHONSIMD=NAME` environment variable
3. Auto-detect the best available backend (with the AVX-512 downclock
   heuristic)

`NAME` accepts long internal names (`x86_avx512bwvl`), short aliases
(`avx512`, `avx2`, `neon`, `sve2`), the literal `none` (force scalar)
or `auto`.

### Build integration

Each backend translation unit is compiled with its own `-m` flag set so
its intrinsics are visible only within that file. The dispatcher TU
itself uses default CFLAGS and references the kernels by symbol name,
guarded by `_Py_SIMD_HAVE_<KIND>` macros that `configure` defines
when the compiler accepts the flag set under `-Werror`.

`configure.ac` decides which backend `.o` files to build. The active
list is exported as `@PY_SIMD_BACKEND_OBJS@` and pulled into
`PYTHON_OBJS` in `Makefile.pre.in`.

## Kernels

### `json.scan_string` — `Modules/_json.c`

Inner-loop scan in `scanstring_unicode` for the next `"`, `\\`, or
(strict-mode) control byte that ends/breaks a JSON string body.
Dispatched via `_Py_SIMD.json.scan_string{,_ucs2,_ucs4}` based on the
Python string's `kind`, so all three CPython string widths use the
SIMD path:

- **UCS1**: ASCII-dominated JSON (most common shape).
- **UCS2**: CJK / Cyrillic / accented Latin / BMP non-ASCII content.
- **UCS4**: emoji / supplementary-plane content.

| Backend          | UCS1 | UCS2 | UCS4 | File                                       |
| ---              | ---  | ---  | ---  | ---                                        |
| `generic`        | done | done | done | `Python/simd/codec_generic.c` (scalar reference) |
| `x86_avx2`       | done | done | done | `Python/simd/codec_x86_avx2.c` (vpcmpeq + movemask, ctz / element_size) |
| `x86_avx512bwvl` | done | done | done | `Python/simd/codec_x86_avx512bwvl.c` (cmpeq_mask, direct ctz on mmask{64,32,16}) |
| `x86_avx512vbmi` | done | done | done | inherits BWVL                              |

Result on Tiger Lake (json.loads of a single large string, source bytes):

| Kind | Content                       | scalar    | AVX2      | VBMI      |
| ---  | ---                           | ---:      | ---:      | ---:      |
| UCS1 | 1 MB ASCII                    | 0.59 GB/s | 4.32 GB/s | 5.12 GB/s |
| UCS2 | 1.6 MB hiragana source        | 0.57 GB/s | 2.21 GB/s | 2.60 GB/s |
| UCS4 | 50 KB emoji source            | 0.56 GB/s | 1.50 GB/s | 1.91 GB/s |

Speedups at VBMI: **8.7× / 4.5× / 3.4×** for UCS1/UCS2/UCS4 respectively.
The UCS2/UCS4 wins are smaller because fewer chars fit per vector
(half and quarter, respectively), but the speedup matches that ratio —
the scalar per-char baseline is the same.

For typical mid-sized ASCII strings (~2 KB) we still see **4.6×**
speedup.  Small-string-heavy workloads see modest gains (per-call
overhead dominates short scans) and number-heavy workloads see no
change (strings aren't the hot path there).

Probably the largest user-visible SIMD win in the project: every
JSON-parsing service (which is most modern web infrastructure)
benefits, including services handling Chinese/Japanese/Korean/Russian/
emoji-heavy payloads.

### `json.dumps` string escape — `Modules/_json.c`

The mirror of the parser scan: `ascii_escape_unicode`
(`ensure_ascii=True`, default) and `escape_unicode`
(`ensure_ascii=False`) each used a two-pass per-char loop to compute
output size and emit chars.

Both passes are now **SIMD scan-and-bulk-copy iterations**: scan for
the next escape, memcpy the safe run, burst-emit consecutive escapes
inline, repeat.  The burst-emit inner loop is critical — without it,
dense-escape input would pay one SIMD dispatch per char and lose to
the original tight switch.  A degenerate single-scan fast path at the
top handles the "zero escapes" case in one shot.

- `ensure_ascii=False`: predicate is `"`, `\`, `c < 0x20` — *exactly*
  the strict-mode predicate of the parser's `scan_string`.  We reuse
  the kernels we already shipped for `json.loads`.  All three string
  kinds (UCS1/UCS2/UCS4) work — non-ASCII content passes through
  unescaped, so CJK/emoji-heavy payloads hit the fast path too.
- `ensure_ascii=True`: predicate adds `c > 0x7E` (all non-ASCII gets
  `\uXXXX`-escaped).  New kernel `escape_scan_ascii`.  Only the UCS1
  variant is reachable in practice — CPython only stores a string at
  PyUnicode_2/4BYTE_KIND when it has a codepoint ≥ 0x100/0x10000,
  which trips the `> 0x7E` test on the first char.  UCS2/UCS4
  variants exist for completeness in the dispatch table.

| Backend          | UCS1 | UCS2 | UCS4 | File                                       |
| ---              | ---  | ---  | ---  | ---                                        |
| `generic`        | done | done | done | `Python/simd/codec_generic.c`              |
| `x86_avx2`       | done | done | done | `Python/simd/codec_x86_avx2.c` (subus_epu8 + cmpeq for the range tests) |
| `x86_avx512bwvl` | done | done | done | `Python/simd/codec_x86_avx512bwvl.c` (native `cmplt_epu8` / `cmpgt_epu8`) |
| `x86_avx512vbmi` | done | done | done | inherits BWVL                              |

Result on Tiger Lake (json.dumps of a single large string, output bytes):

| Workload                            | ascii? | scalar    | AVX2      | VBMI      |
| ---                                 | :---:  | ---:      | ---:      | ---:      |
| 460 KB safe ASCII                   |  yes   | 0.44 GB/s | 6.14 GB/s | 8.14 GB/s |
| 460 KB safe ASCII                   |   no   | 0.67 GB/s | 6.21 GB/s | 9.16 GB/s |
| 460 KB w/ 1 `"` (anywhere)          |  yes   | 0.15 GB/s | 2.85 GB/s | 4.30 GB/s |
| 460 KB sparse (0.1% esc)            |  yes   | 0.22 GB/s | 3.26 GB/s | 5.53 GB/s |
| 460 KB medium (1% esc)              |  yes   | 0.21 GB/s | 1.38 GB/s | 1.28 GB/s |
| 600 KB realistic w/ quotes          |  yes   | 0.21 GB/s | 1.29 GB/s | 1.25 GB/s |
| 25 KB dense escape                  |  yes   | 0.26 GB/s | 0.25 GB/s | 0.24 GB/s |
| 400 KB CJK (UCS2)                   |   no   | 1.81 GB/s | 9.00 GB/s |11.72 GB/s |
| 60 KB emoji (UCS4)                  |   no   | 2.01 GB/s | 4.91 GB/s | 5.62 GB/s |

Speedups at VBMI for the new sparse-escape coverage:
- **30× on a 460KB paragraph with one embedded quote** (was 1.4× with fast-path only)
- **25× on sparse-escape (0.1% density)** content
- **6× on realistic paragraphs with quotes** (the "API response with quoted strings" pattern)

Dense-escape input is neutral with scalar (~250 MB/s) — burst-emit
prevents the regression that an unconditional per-escape SIMD
dispatch would cause.

**Workloads that don't benefit:**
- Dense escape (every char needs escaping): burst-emit keeps us at
  scalar parity but SIMD has nothing to do.
- `ensure_ascii=True` on UCS2/UCS4 input: every non-ASCII char gets
  `\uXXXX`-escaped, which is "dense escape" by another name.
- Small dicts: per-string overhead dominates short values.

Pairs with the parser-side `scan_string` family above: together,
`json.loads` and `json.dumps` now have SIMD acceleration on both
sides of the wire for the common "ASCII-dominated" and "international
text" cases.

### `csv.reader` field-scan fast-forward — `Modules/_csv.c`

The CSV reader is a per-char state machine.  In two of its eight
states — `IN_FIELD` (unquoted field body) and `IN_QUOTED_FIELD`
(quoted field body) — every char that isn't a delimiter / escape /
newline (or quote / escape for quoted) is just appended to the field
buffer.  Those two states are the hot loop for any non-trivial CSV.

**Fast-forward hook**: in the per-char loop, before each
`parse_process_char` call, check the current state.  If it's
`IN_FIELD` or `IN_QUOTED_FIELD` and >= 16 chars remain on the line,
call `_Py_SIMD.csv.field_scan` (or `quoted_field_scan`) to find the
next state-changing char in one shot, then bulk-append the safe
prefix to the field buffer with the right kind-widening to Py_UCS4
(the CSV field buffer is always UCS4).  The next loop iteration sees
the special char and the state machine handles it normally.

**Predicate**:
- `field_scan`: `delim`, `\n`, `\r`, plus `escape` if set
- `quoted_field_scan`: `quote`, plus `escape` if set

The `escape` slot is optional because most CSV dialects don't define
one (defaults to `None` → `NOT_SET = (Py_UCS4)-1`).  The kernels take
a `has_escape` flag so the cmp can be elided when unused.

**Range guard**: dialect chars are stored as `Py_UCS4` and may exceed
the input string's kind range (e.g. a `delim` of `'€'` against UCS1
input).  The caller detects this and skips SIMD — for UCS1 input,
any `Py_UCS4 > 0xFF` is unmatchable and we fall through to the
unchanged scalar loop.

**Tiny-input threshold**: SIMD setup (~15 ns) doesn't amortize for
fields shorter than ~8 chars.  We skip fast-forward when fewer than
16 chars remain on the line, avoiding regression on pathological
all-tiny-field workloads (e.g. 30 single-char fields per row).

| Backend          | UCS1 | UCS2 | UCS4 | File                                       |
| ---              | ---  | ---  | ---  | ---                                        |
| `generic`        | done | done | done | `Python/simd/codec_generic.c` (scalar reference) |
| `x86_avx2`       | done | done | done | `Python/simd/codec_x86_avx2.c` (3-4 `cmpeq` + OR + movemask) |
| `x86_avx512bwvl` | done | done | done | `Python/simd/codec_x86_avx512bwvl.c` (mmask64 kor) |
| `x86_avx512vbmi` | done | done | done | inherits BWVL                              |

Result on Tiger Lake (csv.reader total time, MB/s of input):

| Workload                       | scalar    | AVX2      | VBMI      |
| ---                            | ---:      | ---:      | ---:      |
| 500 rows × 20 text fields      | 0.09 GB/s | 0.13 GB/s | 0.12 GB/s |
| 1000 rows × 10 numeric         | 0.07 GB/s | 0.08 GB/s | 0.09 GB/s |
| 500 rows × 15 quoted fields    | 0.07 GB/s | 0.08 GB/s | 0.07 GB/s |
| 500 rows × 500-char quoted     | 0.17 GB/s | 0.21 GB/s | 0.21 GB/s |
| 1000 rows log-style            | 0.07 GB/s | 0.08 GB/s | 0.07 GB/s |
| 1000 rows × 30 tiny fields     | 0.03 GB/s | 0.03 GB/s | 0.03 GB/s |

Speedups at AVX2: **1.39× / 1.24× / 1.19× / 1.23× / 1.16× / 1.02×**.

Smaller per-call wins than the JSON/HTML scans because csv.reader's
per-row overhead is heavy: `PyIter_Next` for each line, per-field
`PyUnicode_FromKindAndData`, `PyList_Append`, the Python iterator
protocol — these eat ~half the runtime regardless of how fast the
per-char path is.  The SIMD fast-forward speeds up the other half
(the char-by-char state machine) by ~2-3×, which translates to the
~20-40% end-to-end wins seen above.

Real impact: pandas, `csv.DictReader`, log parsers, ETL pipelines —
anything reading non-trivial CSV files now runs 20-40% faster on the
parsing portion.

### `html.escape` — `Modules/_html.c` (new) + `Lib/html/__init__.py`

The pure-Python `html.escape(s, quote=True)` chains 5 sequential
`str.replace` calls (3 if `quote=False`), each of which walks the
entire string.  We replaced it with a new `_html` C accelerator
exposing `_html.escape(s, quote=True)` that does a single
SIMD-driven pass mirroring the `json.dumps` pattern: scan, bulk-copy
safe runs, burst-emit consecutive escapes.

The Python wrapper routes `type(s) is str` to the accelerator and
keeps the historical pure-Python path for subclasses (matching the
behavior of `str.replace`, which always returns plain `str`).

**Predicate**: find first char in `{'&', '<', '>'}` (always), plus
`{'"', '\''}` when `quote=True`.  All five chars are ASCII (< 0x80),
so the same scan kernel works for UCS1/UCS2/UCS4 input.  Output kind
matches input kind because the entities are all ASCII and the bulk
copy preserves the input range.

| Backend          | UCS1 | UCS2 | UCS4 | File                                       |
| ---              | ---  | ---  | ---  | ---                                        |
| `generic`        | done | done | done | `Python/simd/codec_generic.c`              |
| `x86_avx2`       | done | done | done | `Python/simd/codec_x86_avx2.c` (5 `cmpeq` + OR-tree) |
| `x86_avx512bwvl` | done | done | done | `Python/simd/codec_x86_avx512bwvl.c` (5 `cmpeq_mask` + `kor`) |
| `x86_avx512vbmi` | done | done | done | inherits BWVL                              |

Result on Tiger Lake (output bytes):

| Workload                       | scalar    | AVX2      | VBMI      |
| ---                            | ---:      | ---:      | ---:      |
| 46 KB plain paragraph (safe)   | 0.48 GB/s | 10.1 GB/s | **14.4 GB/s** |
| 460 KB plain paragraph (safe)  | 0.52 GB/s | 10.6 GB/s | **14.9 GB/s** |
| 4.5 KB CJK plain (UCS2, safe)  | 1.93 GB/s | 11.8 GB/s | **16.2 GB/s** |
| Mixed paragraphs (sparse esc)  | 0.35 GB/s | 3.19 GB/s | **3.65 GB/s** |
| 25 KB dense escape (`&<>"'`)   | 0.84 GB/s | 0.71 GB/s | 0.72 GB/s |

Speedups at VBMI:
- **30× on a 460KB safe paragraph** (the "templating user-supplied
  text without specials" common case)
- **10× on mixed-density paragraphs** with occasional escapes
- **8× on CJK content** (UCS2 input, no escapes)
- ~15% regression on pathological dense-escape input — pure-Python's
  hand-tuned `.replace` chain wins when every char is an escape.
  Real web content is overwhelmingly sparse-escape, so this is the
  right tradeoff.

The wins are particularly relevant for **server-side templating**
(Jinja2, Django templates, FastAPI HTML responses): every user-
supplied string interpolated into HTML output goes through this
function.  Most of those strings have zero or very few escape chars,
which is exactly the case our fast path nails (the safe-content
scan returns "no escapes" and we Py_NewRef the input — zero
allocation).

### `bytes.lower` / `bytes.upper` — `Objects/bytes_methods.c`

Dispatched via `_Py_SIMD.bytes.{lower,upper}` from `_Py_bytes_lower` /
`_Py_bytes_upper`.  Also reached from `str.lower()` / `str.upper()`
on ASCII strings (`ascii_upper_or_lower`).

ASCII case fold: detect A-Z (or a-z) via saturating-subtract trick
(`subus_epu8(b - letter_base, 25) == 0` iff byte is a letter), XOR
0x20 on matches.  Branchless, no carry across iterations.

| Backend          | Status   | File                                       |
| ---              | ---      | ---                                        |
| `generic`        | done     | `Python/simd/codec_generic.c` (branchless, GCC auto-vec) |
| `x86_avx2`       | done     | `Python/simd/codec_x86_avx2.c` (32-byte chunks)  |
| `x86_avx512bwvl` | done     | `Python/simd/codec_x86_avx512bwvl.c` (64-byte chunks, mask blend) |
| `x86_avx512vbmi` | done     | inherits BWVL (no VBMI-specific primitive helps) |

Result on Tiger Lake at L1-resident 32 KB:
- original Py_TOLOWER scalar: ~3 GB/s
- new branchless generic: 23.6 GB/s (~8× from replacing the data-
  dependent table lookup with branchless arithmetic)
- AVX2: **42.5 GB/s** (~14× over original; ~1.8× over branchless generic)
- BWVL: 36.4 GB/s

Big practical wins: HTTP header normalization, case-insensitive
compares, log line parsing.  All of these now run at ~40 GB/s
instead of ~3 GB/s.

### `bytes.translate` / `bytearray.translate` — `Objects/bytesobject.c`, `Objects/bytearrayobject.c`

Dispatched via `_Py_SIMD.bytes.translate` for the no-`delete=` fast
path.  256-byte table mapping via VBMI's `vpermt2b`: load the table
into 4 × 64-byte ZMM at function entry, then 1 AND + 2 vpermt2b +
1 mask blend per 64-byte chunk.

| Backend          | Status   | File                                       |
| ---              | ---      | ---                                        |
| `generic`        | done     | `Python/simd/codec_generic.c`              |
| `x86_sse41`      | inherits generic | (no SIMD primitive fast enough)   |
| `x86_avx2`       | inherits generic | (16-vpshufb approach loses to scalar) |
| `x86_avx512bwvl` | inherits generic | (same — needs VBMI's vpermt2b)    |
| `x86_avx512vbmi` | **done** | `Python/simd/codec_x86_avx512vbmi.c`       |

Result on Tiger Lake (random 256-byte table, L2-resident 256 KB):
- generic: 2.30 GB/s
- **VBMI: 40.26 GB/s — 17.5× over scalar**

This is the cleanest single-instruction-extension win in the project:
`vpermt2b` was designed for exactly this byte-level table lookup
shape, and the algorithm reduces to ~5 SIMD ops per 64 input bytes.

`bytes.translate(table, delete=...)` is now also SIMDified using
VBMI2's `vpcompressb`.  Same vpermt2b table+keep_mask lookup as
plain translate, then `vpmovb2m` converts keep bytes to a mask and
`vpcompressb` stores only the kept translated bytes contiguously.
VBMI2 is runtime-checked separately (Cannon Lake has VBMI without
VBMI2 — irrelevant in practice but correctly handled).

Result on Tiger Lake (big delete set ≈ 25% drop rate, L1-resident
32 KB): 0.47 GB/s → **18.04 GB/s** (**38×** speedup — scalar
mispredicts the keep/drop branch ~25% of the time; VBMI2 is
branchless).

`str.translate` (dict-based codepoint mapping) doesn't fit the same
SIMD shape and isn't dispatched.

### `utf8_validate` — exposed via `_testinternalcapi.simd_utf8_validate`

Standalone UTF-8 validity check.  Hybrid algorithm: 32-byte SIMD scan
for non-ASCII (vpmovmskb), tight scalar codepoint validator for
multi-byte sequences, resume SIMD scan when back in ASCII.  Returns
−1 if valid, else byte index of first malformed byte (catches
overlong encodings, surrogates, > U+10FFFF, truncated sequences,
lone continuation bytes, invalid lead bytes).

| Backend          | Status   | File                                       |
| ---              | ---      | ---                                        |
| `generic`        | done     | `Python/simd/ascii_generic.c` (pure scalar)|
| `x86_avx2`       | done     | `Python/simd/ascii_x86_avx2.c` (hybrid)    |
| `x86_avx512bwvl` | done     | inherits AVX2 (the SIMD work is the ASCII scan; wider primitive doesn't help once we drop into scalar codepoint validation) |
| `x86_avx512vbmi` | done     | inherits AVX2                              |

Result on Tiger Lake at L1-resident 32 KB:
- pure ASCII: 4.6 GB/s → **74.9 GB/s** (16×) with AVX2/VBMI
- 1% non-ASCII (typical real-world text): 3.5 GB/s → **19.7 GB/s** (5.7×)
- 10% non-ASCII (Unicode-heavy): 1.4 GB/s → 2.7 GB/s (1.9×)
- mostly non-ASCII (CJK/Arabic): 0.56 GB/s → 0.62 GB/s (1.1×, no real win)

Hybrid algorithm trade-off: wins big on the common case (ASCII-
dominated UTF-8 — configs, logs, source, English prose, Unicode-
light JSON) but degrades to scalar speed on dense Unicode.  A full
Lemire 3-table classifier would win the dense case too; deferred
as the implementation cost is much larger and dense Unicode is rare
in practice.

Not yet wired into `unicode_decode_utf8_impl` (which validates as it
decodes; replacing that with a separate pre-validation pass requires
non-trivial decoder refactoring).  Currently exposed for measurement
and future integration via `_testinternalcapi.simd_utf8_validate`.

### `find_first_nonascii` — `Objects/unicodeobject.c`

Scan for the first byte with the high bit set; returns the byte index
or `n` if every byte is ASCII.  Entry-point hot path for every UTF-8
decode in CPython (`bytes.decode`, file I/O, JSON, network input,
subprocess output, locale conversions, ...) — when the answer is "all
ASCII" the decoder takes a memcpy fast path and skips per-byte UTF-8
validation entirely.

| Backend          | Status   | File                                       |
| ---              | ---      | ---                                        |
| `generic`        | done     | `Python/simd/ascii_generic.c` (word-at-a-time size_t scan) |
| `x86_sse2`       | (inherits generic — auto-vectorized) | — |
| `x86_sse41`      | (inherits generic) | — |
| `x86_avx2`       | done     | `Python/simd/ascii_x86_avx2.c` (vpmovmskb, 32-byte chunks) |
| `x86_avx512bwvl` | done     | `Python/simd/ascii_x86_avx512bwvl.c` (vpmovb2m, 64-byte chunks) |
| `x86_avx512vbmi` | done     | inherits BWVL kernel — VBMI offers no new primitive for this scan |

Result on Tiger Lake (pure-ASCII bytes, L1-resident 32 KB):
- generic: 22.4 GB/s, AVX2: 35.7 GB/s, AVX-512: 42.0 GB/s (1.9× over generic)

The gain is smaller than for hex/b64 (~2× vs 15-17×) because the
existing "generic" code already does size_t-at-a-time scanning that
GCC auto-vectorizes into SSE2-equivalent loops.  We're stacking
explicit AVX2/AVX-512 on top of that already-fast baseline.

Short-string note: at typical 8-256 byte sizes, per-call Python
overhead (~80 ns) dwarfs the kernel cost.  See `BENCHMARKS.md` for
the per-call table.  SIMD wins kick in starting around 512 bytes.

### `ascii_decode` — `Objects/unicodeobject.c`

Replaces the historical `size_t`-at-a-time scalar loop in `ascii_decode`.
Used by `bytes.decode('ascii')` and (transitively) any UTF-8 decode that
short-circuits on a pure-ASCII prefix.

| Backend          | Status   | File                                       |
| ---              | ---      | ---                                        |
| `generic`        | done     | `Python/simd/ascii_generic.c`              |
| `x86_sse2`       | TODO     | —                                          |
| `x86_sse41`      | TODO     | —                                          |
| `x86_avx`        | TODO     | —                                          |
| `x86_avx2`       | done     | `Python/simd/ascii_x86_avx2.c`             |
| `x86_avx512f`    | TODO     | —                                          |
| `x86_avx512bwvl` | done     | `Python/simd/ascii_x86_avx512bwvl.c`       |
| `aarch64_neon`   | TODO     | —                                          |
| `aarch64_sve`    | TODO     | —                                          |
| `aarch64_sve2`   | TODO     | —                                          |
| `ppc64_vsx`      | TODO     | —                                          |
| `riscv_rvv`      | TODO     | —                                          |
| `loongarch_lsx`  | TODO     | —                                          |
| `loongarch_lasx` | TODO     | —                                          |


### `hex_encode` / `hex_decode` — `Python/pystrhex.c`, `Modules/binascii.c`

Dispatched via `_Py_SIMD.codec.{hex_encode,hex_decode}` from
`_Py_strhex_impl`'s no-separator fast path (`bytes.hex()`) and from
`binascii_a2b_hex_impl` (`binascii.unhexlify` / `bytes.fromhex` via
binascii).  Algorithm: split each byte into hi/lo nibbles, use
`pshufb` / `vpshufb` against a 16-byte hex digit table to get ASCII,
interleave for output.  Decode uses `maddubs` to pack two nibbles
per byte.

| Backend          | Status   | File                                       |
| ---              | ---      | ---                                        |
| `generic`        | done     | `Python/simd/codec_generic.c`              |
| `x86_sse2`       | n/a      | no pshufb at SSE2; falls back to generic   |
| `x86_sse41`      | done     | `Python/simd/codec_x86_sse41.c` (16-byte)  |
| `x86_avx`        | n/a      | no 256-bit integer ops; same as SSE4.1     |
| `x86_avx2`       | done     | `Python/simd/codec_x86_avx2.c` (32-byte)   |
| `x86_avx512bwvl` | done     | `Python/simd/codec_x86_avx512bwvl.c` (64-byte) |
| `x86_avx512vbmi` | done (enc only) | `Python/simd/codec_x86_avx512vbmi.c` (vpermt2b interleave) |
| (non-x86)        | TODO     | —                                          |

VBMI overrides only `hex_encode`; everything else inherits from
`x86_avx512bwvl`.  Result on Tiger Lake: ~15× speedup on hex.encode
L2-resident (1.54 → 23.68 GB/s) with **AVX2** (still the winner);
~15× on hex.decode L2 with AVX-512.  VBMI's `vpermt2b` collapses
hex_encode's lane-interleave-fixup stores from 8 to 2, which wins
+36% at 4 KB but ties/loses at L1/L2 due to port-5 issue
saturation — both `vpermt2b` retire on a single port on Tiger Lake.
See `BENCHMARKS.md` for full table and root cause.

### `b64_encode` / `b64_decode` — `Modules/binascii.c`

Real SIMD implementations for AVX2 and VBMI.  Dispatch slots populated
across all backends.  `binascii_b2a_base64_impl` and
`binascii_a2b_base64_impl` use the SIMD kernels for the clean bulk
(input ≥ 64 bytes / chars, no embedded whitespace, padding stripped to
end of trailing group) and the existing scalar state machine handles
the tail + padding + newline.

Encode: vpshufb to lay out [b2, b1, b0, 0] per 32-bit lane, then 4
shift-and-mask ops to extract the 4 sextets per quartet (avoids the
Muła mulhi/mullo trick which has a real corruption bug from
overlapping bits).  VBMI replaces this with one `vpmultishiftqb`
that produces all 8 sextets per 8-byte lane.

Decode: per-char compare-based validation rejects on first invalid
char (caller falls back to scalar for any whitespace).  `maddubs +
madd_epi16` to pack 4 sextets into a 24-bit packed value per 32-bit
lane; AVX2 path issues `vpshufb + vpermd + 16-byte store +
8-byte store` for exact 24-byte output, VBMI replaces the lane
fixup with a single `vpermb` and stores 48 bytes with one
32-byte + one 16-byte store.

| Backend          | Status   | File                                       |
| ---              | ---      | ---                                        |
| `generic`        | done     | `Python/simd/codec_generic.c`              |
| `x86_sse41`      | scalar   | `Python/simd/codec_x86_sse41.c` (no SIMD b64 — see BENCHMARKS) |
| `x86_avx2`       | **done** | `Python/simd/codec_x86_avx2.c`             |
| `x86_avx512bwvl` | done     | inherits `x86_avx2` (the AVX2 kernel runs at 256-bit even on AVX-512 hardware) |
| `x86_avx512vbmi` | **done** | `Python/simd/codec_x86_avx512vbmi.c` (vpmultishiftqb encode, vpermb decode) |

Result on Tiger Lake at L1-resident 32 KB:
- b64.encode: generic = 2.30 GB/s, AVX2 = 11.5 GB/s, **VBMI = 37 GB/s** (16×)
- b64.decode: generic = 0.97 GB/s, AVX2 = 6.19 GB/s, **VBMI = 11.4 GB/s** (12×)


### `swiss_match_*` — Swiss-table metadata probes

Three primitives over a 16-byte metadata group:
- `match_h2(meta, h2)` — slots whose tag equals `h2`
- `match_empty(meta)` — slots equal to `kEmpty` (0x80)
- `match_empty_or_deleted(meta)` — slots whose high bit is set

All x86 backends (`x86_sse2` through `x86_avx512bwvl`) share the SSE2
kernel — single-group probes don't benefit from wider vectors, and
keeping the group width fixed at 16 makes the table layout portable.

Used by `Modules/_swissset` (experimental SwissSet type) and any
future Swiss-table container.

| Backend          | Status   | File                                       |
| ---              | ---      | ---                                        |
| `generic`        | done     | `Python/simd/swiss_generic.c`              |
| `x86_sse2`       | done     | `Python/simd/swiss_x86_sse2.c`             |
| `x86_sse41`      | done     | (reuses SSE2 kernel)                       |
| `x86_avx`        | done     | (reuses SSE2 kernel)                       |
| `x86_avx2`       | done     | (reuses SSE2 kernel)                       |
| `x86_avx512f`    | done     | (reuses SSE2 kernel)                       |
| `x86_avx512bwvl` | done     | (reuses SSE2 kernel)                       |
| `aarch64_neon`   | TODO     | —                                          |
| `aarch64_sve2`   | TODO     | —                                          |
| `ppc64_vsx`      | TODO     | —                                          |
| `loongarch_lsx`  | TODO     | —                                          |

## Backend availability matrix

Compiled status comes from `configure`'s `-Werror`-gated flag probes
and is reflected in `sys.simd_info.available`. Available status is a
runtime CPUID/HWCAP check.

| Backend          | Detection                                     |
| ---              | ---                                           |
| `generic`        | always                                        |
| `x86_sse2`       | `__builtin_cpu_supports("sse2")`              |
| `x86_sse41`      | `__builtin_cpu_supports("sse4.1")`            |
| `x86_avx`        | `__builtin_cpu_supports("avx")`               |
| `x86_avx2`       | `__builtin_cpu_supports("avx2")`              |
| `x86_avx512f`    | `__builtin_cpu_supports("avx512f")`           |
| `x86_avx512bwvl` | `avx512f && avx512bw && avx512vl`             |
| `aarch64_neon`   | Linux: `HWCAP_ASIMD`; Darwin: baseline        |
| `aarch64_sve`    | Linux: `HWCAP_SVE`                            |
| `aarch64_sve2`   | Linux: `HWCAP_SVE && HWCAP2_SVE2`             |
| `ppc64_vsx`      | Linux: `PPC_FEATURE_HAS_VSX`                  |
| `riscv_rvv`      | Linux: `COMPAT_HWCAP_ISA_V`                   |
| `loongarch_lsx`  | Linux: `HWCAP_LOONGARCH_LSX`                  |
| `loongarch_lasx` | Linux: `HWCAP_LOONGARCH_LASX`                 |

### AVX-512 downclock heuristic

`_PySimd_DetectBest` skips AVX-512 backends on Intel CPUs known to
license-throttle when 512-bit FMA units engage. Affected family-6
models: `0x55` (Skylake-X / Cascade Lake / Cooper Lake), `0x66`
(Cannon Lake), `0x6A` / `0x6C` (Ice Lake-SP). Auto demotes to AVX2 on
those parts. Explicit `-X simd=avx512` always honours the request.
AMD AVX-512 implementations (Zen 4 / Zen 5) are excluded by vendor.

## Experimental containers

### SwissSet — `Modules/_swissset/`

Standalone Swiss-table-backed set type for benchmark comparisons against
the built-in `set`.  Each table carries a per-backend `SwissOps` vtable
picked once at `swiss_init` time from `_Py_SIMD.selected`; `find`,
`insert`, `erase` and `resize` are specialized translation units with
the SIMD probe primitive inlined throughout (via
`__attribute__((target("..")))` on the static helpers).  Result: one
indirect call per top-level operation, none per probe.

Backends:
- `swiss_ops_generic` — 16-wide groups, scalar match-* loop
- `swiss_ops_sse2_w16` — 16-wide groups, SSE2 cmpeq+movemask
- `swiss_ops_avx2_w32` — 32-wide groups, AVX2 cmpeq+movemask
  (also bound when the user picks any AVX-512 backend, since
  64-wide groups aren't worth the AVX-512 throttling cost on the
  parts we care about — see Python/simd_dispatch.c downclock list)

File layout:
- `swisstable.h` — types, public API, hash mix
- `swisstable_impl.h` — templated find/insert/erase, included by
  each backend .c after the relevant macros are #defined
- `swisstable.c` — shell: ops picker, init/clear/dealloc
- `swisstable_<backend>.c` — instantiations of the template

Key implementation notes:
- **Hash finalize-mix.**  Python's `hash(int) == int` clusters
  sequential keys in the same H1 group; without mixing, lookup
  degrades to O(n).  `swiss_mix` in `swisstable.h` applies a
  golden-ratio xor-multiply that restores O(1).  String hashes
  (SipHash13) are already well-distributed and the mix is harmless.
- **Tombstone vs empty on erase.**  We mark a slot empty if its
  group already contains an empty slot (no probe will pass through),
  otherwise we tombstone.  Matches Abseil's invariant.
- **Resize.**  Power-of-two capacities, doubling on growth.  Live
  entries re-probed into a fresh layout; tombstones discarded.

Microbenchmark verdict (final): SwissSet is correct but **does not
replace `set` on the workloads that matter for CPython**.  It wins on
exactly one pattern (lookup-miss on a large table, ~2× faster) and
loses by 1.2–2× on small-set construction, membership probes, and
small-set churn — which are the dominant patterns in real Python
code (kwargs, namespaces, `in {literals}`).  The Swiss experiment
is closed; see `BENCHMARKS.md` for the full table.

## Files added or changed

| Path                                             | Role                                 |
| ---                                              | ---                                  |
| `Include/internal/pycore_simd.h`                 | dispatch API + per-kernel decls      |
| `Python/simd_dispatch.c`                         | detection, selection, vtable install |
| `Python/simd/ascii_generic.c`                    | scalar baseline                      |
| `Python/simd/ascii_x86_avx2.c`                   | AVX2 ASCII kernel                    |
| `Python/simd/ascii_x86_avx512bwvl.c`             | AVX-512 BW+VL ASCII kernel           |
| `Python/simd/swiss_generic.c`                    | scalar Swiss-probe primitives        |
| `Python/simd/swiss_x86_sse2.c`                   | SSE2 Swiss-probe primitives          |
| `Python/simd/codec_generic.c`                    | scalar hex/b64 kernels               |
| `Python/simd/codec_x86_sse41.c`                  | SSE4.1 hex enc/dec (16-byte pshufb)  |
| `Python/simd/codec_x86_avx2.c`                   | AVX2 hex enc/dec (32-byte)           |
| `Python/simd/codec_x86_avx512bwvl.c`             | AVX-512 hex enc/dec (64-byte)        |
| `Objects/unicodeobject.c`                        | call-site replaced with vtable call  |
| `Python/pystrhex.c`                              | call-site uses `_Py_SIMD.codec.hex_encode` |
| `Modules/binascii.c`                             | hex_decode dispatched; b64 still scalar |
| `Modules/_swissset/swisstable.h`                 | SwissTable types, ops vtable, hash mix |
| `Modules/_swissset/swisstable.c`                 | shell: ops picker + lifecycle        |
| `Modules/_swissset/swisstable_impl.h`            | templated find/insert/erase/resize   |
| `Modules/_swissset/swisstable_generic.c`         | scalar 16-wide instantiation         |
| `Modules/_swissset/swisstable_x86_sse2.c`        | SSE2 16-wide instantiation           |
| `Modules/_swissset/swisstable_x86_avx2.c`        | AVX2 32-wide instantiation           |
| `Modules/_swissset/_swissset.c`                  | SwissSet PyType                      |
| `Modules/Setup.stdlib.in`                        | `_swissset` module entry             |
| `Python/initconfig.c`                            | `-X simd=` help text                 |
| `Python/pylifecycle.c`                           | calls `_PySimd_Init` in startup      |
| `Python/sysmodule.c`                             | `sys.simd_info` structseq            |
| `configure.ac`, `configure`, `pyconfig.h.in`     | per-ISA flag detection               |
| `Makefile.pre.in`                                | per-backend `.o` build rules         |
| `Tools/simdbench/simdbench.py`                   | benchmark harness                    |

## Adding a new SIMDified hot path

1. Pick the function. Extract its kernel into a new category in
   `_Py_SIMD_Dispatch` (or extend an existing category) in
   `pycore_simd.h`. Add the per-backend `extern` declarations.
2. For each ISA you want to target, drop a new `.c` file under
   `Python/simd/` that defines `_PySimd_<kernel>_<backend>`. Guard the
   body with `#ifdef _Py_SIMD_HAVE_<BACKEND>`.
3. Add a build rule in `Makefile.pre.in` that compiles the new file
   with the right `$(PY_SIMD_<BACKEND>_FLAGS)`.
4. Add the new `.o` filename to the `PY_SIMD_BACKEND_OBJS` list inside
   the matching `case` in `configure.ac` (rerun `autoconf`).
5. Wire `install_backend` in `simd_dispatch.c` so the chosen backend
   sets the new function pointer.
6. Replace the original call site with `_Py_SIMD.<category>.<kernel>(…)`.
7. Add a `@register('<kernel>')` function to `Tools/simdbench/simdbench.py`.

## Planned

- Add SSE2 / SSE4.1 / AVX1 backends for `ascii_decode` (currently TODO,
  so older CPUs without AVX2 fall through to `generic`).
- AArch64 NEON / SVE backends — would let us benchmark on M-series Macs
  and Graviton.
- LoongArch LSX / LASX — to compare against the `negcycle` /
  `stride-align` numbers on the Loongson 3A6000.
- Next kernel candidates: `find_first_nonascii` (related to
  `ascii_decode`), `_Py_str_to_int` digit-scan, `bytes.find` /
  `STRINGLIB_FAST_MEMCHR`, the UTF-8 validator in
  `unicode_decode_utf8_impl`.
- **Real SIMD base64 encode/decode**: the dispatch slots and
  binascii integration are partial — kernels are scalar stubs.
  Muła-style implementations (shuffle + mulhi/mullo for sextet
  extraction on encode; vpshufb-based char→sextet table on decode)
  would give similar wins as hex.  The b64 decode validation logic
  is the tricky part.
- ~~AVX-512 hex_encode with vpermt2b (VBMI)~~ — **done**, mixed
  result: +36% at 4 KB but ties or slightly loses at 32 KB / 256 KB
  on Tiger Lake.  Root cause: both `vpermt2b` retire on port 5, so
  collapsing 8 stores into 2 moves the bottleneck rather than removing
  it.  AVX2 hex_encode remains the best x86 backend at L1/L2-resident
  sizes.  A future investigation could split the work across more
  ports — e.g. use `vpermb` (single-source, same port) for one half
  and `vpunpck` (different port) for the other — but the headroom is
  limited.
- **`bytes.fromhex`**: currently doesn't go through dispatch — its
  implementation lives in `Objects/bytesobject.c` separate from
  binascii.  Wiring it would extend the hex.decode win to that path.

## Closed experiments

- **JSON number parsing digit scan** — built `scan_digits{,_ucs2,_ucs4}`
  kernels (generic + AVX2 + BWVL) that find the first non-`'0'..'9'`
  char, wired through `_Py_SIMD.json.scan_digits`, and patched
  `_match_number_unicode` to use them in the three digit-run loops
  (integer / fractional / exponent).  Negative result: throughput
  was flat or 1-3% slower across the workloads that *should* have
  benefited the most (10K-element arrays of short ints, 5K long
  ints / floats / scientific, 2K-record dicts, 5K geo coordinates,
  even 1000-digit single ints).  Root cause: the digit scan is
  ~10-20 ns per number, but `PyLong_FromString` /
  `PyFloat_FromString` per-number is ~280-300 ns (a standalone
  `float("1.234567890")` is 306 ns — essentially identical to the
  per-float work inside json.loads).  The actual numeric conversion
  dominates by ~20×; replacing the scan saves nothing measurable.
  **Reverted** (commits not landed).  The kernel code is preserved
  in git history if a future fast_double_parser-style effort wants
  to revisit, but the right place to win on json.loads numbers is
  the float-parsing itself, not the boundary scan.

- **SwissSet vs `set`** — built, refactored to inline the probe
  (per-backend specialized ops, no per-probe indirect call), and
  benchmarked across large hit/miss/insert, 16w-vs-32w group widths,
  and small-set kwargs-shaped workloads.  Negative result on the
  patterns that matter: `set` wins by 1.2–2× on small-set
  construction, membership, and churn.  The 32-wide AVX2 group is
  not a clear win over 16-wide SSE2 anywhere we care.  Inlining
  shaved ~10% but didn't change the ordering.  We are NOT porting
  Swiss-table probing into `setobject.c` / `dictobject.c`.  The
  infrastructure remains in tree for future experiments (e.g. a
  string-key-specialized SwissDict that bypasses `PyObject_Hash`
  and uses `PyUnicodeObject`'s cached hash directly — the only
  remaining angle that could plausibly close the gap).
