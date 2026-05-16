#!/usr/bin/env python3
"""Benchmark SIMD-dispatched kernels across all installed backends.

The driver inspects ``sys.simd_info.available`` to discover which backends
are both compiled into this build and supported by the running CPU.  It
then re-runs itself in a subprocess with ``-X simd=<NAME>`` for each
runnable backend, collects timings for every registered kernel, and
prints a comparison table.

The kernel registry is intentionally small — add a function decorated
with ``@register('name')`` per SIMDified hot path you want to compare.

The same script runs on x86 (avx2 / avx512), aarch64 (neon / sve / sve2),
ppc64 (vsx), riscv (rvv), or loongarch (lsx / lasx) — whatever the build
provides and the CPU exposes.

Usage:
    ./python Tools/simdbench/simdbench.py
    ./python Tools/simdbench/simdbench.py --kernels ascii_decode
    ./python Tools/simdbench/simdbench.py --json results.json
"""

from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
import time


# --------------------------------------------------------------------- #
# Kernel registry — each function returns a list of rows
#   (label, n, best_ns, value, unit)
# where `value` is either GB/s (for byte-throughput kernels) or ns/op
# (for per-element-cost kernels), as indicated by `unit`.
# --------------------------------------------------------------------- #

KERNELS: dict[str, "callable"] = {}


def register(name):
    def decorate(fn):
        KERNELS[name] = fn
        return fn
    return decorate


def _time_call(fn, *args, iters):
    samples = []
    for _ in range(iters):
        t0 = time.perf_counter_ns()
        fn(*args)
        samples.append(time.perf_counter_ns() - t0)
    return min(samples)


def _bench_block(setup_fn, work_fn, n_ops):
    """Run `work_fn` repeatedly, return ns/op (best of N).

    `setup_fn()` is called before each timed run and gets a fresh
    state if the work mutates it.  `work_fn(state)` does `n_ops` ops
    on `state` and is timed as a unit."""
    iters = max(5, min(500, 5_000_000 // n_ops))
    samples = []
    for _ in range(iters):
        state = setup_fn() if setup_fn else None
        t0 = time.perf_counter_ns()
        work_fn(state)
        samples.append(time.perf_counter_ns() - t0)
    best = min(samples)
    return best / n_ops, best


@register('hex_short')
def bench_hex_short():
    """Short-string hex codec — UUID / hash / token sizes.

    Most real Python hex/b64 work is on small payloads (UUIDs, session
    tokens, signature hashes, JWT segments, cookies).  The SIMD wins at
    L1-resident throughput don't necessarily translate when the input
    is below or near the SIMD activation threshold and dispatch overhead
    dominates.  Reports ns per call."""
    import binascii
    sizes = [
        ('UUID       16 B', 16),
        ('SHA-1      20 B', 20),
        ('SHA-256    32 B', 32),
        ('SHA-512    64 B', 64),
        ('cookie    128 B', 128),
        ('chunk     512 B', 512),
    ]
    rows = []
    for label, n in sizes:
        data = bytes((i * 31 + 7) & 0xff for i in range(n))
        hex_bytes = data.hex().encode()
        for _ in range(50):
            data.hex(); binascii.unhexlify(hex_bytes)
        iters = 50_000
        best = _time_call(data.hex, iters=iters)
        rows.append((f'hex.encode {label}', n, best, float(best), 'ns/call'))
        best = _time_call(binascii.unhexlify, hex_bytes, iters=iters)
        rows.append((f'hex.decode {label}', n, best, float(best), 'ns/call'))
    return rows


@register('b64_short')
def bench_b64_short():
    """Short-string b64 codec — UUID / hash / token sizes."""
    import binascii
    sizes = [
        ('UUID       16 B', 16),
        ('SHA-1      20 B', 20),
        ('SHA-256    32 B', 32),
        ('SHA-512    64 B', 64),
        ('cookie    128 B', 128),
        ('chunk     512 B', 512),
    ]
    rows = []
    for label, n in sizes:
        data = bytes((i * 31 + 7) & 0xff for i in range(n))
        b64_bytes = binascii.b2a_base64(data, newline=False)
        for _ in range(50):
            binascii.b2a_base64(data, newline=False)
            binascii.a2b_base64(b64_bytes)
        iters = 50_000
        best = _time_call(binascii.b2a_base64, data, iters=iters)
        rows.append((f'b64.encode {label}', n, best, float(best), 'ns/call'))
        best = _time_call(binascii.a2b_base64, b64_bytes, iters=iters)
        rows.append((f'b64.decode {label}', n, best, float(best), 'ns/call'))
    return rows


@register('b64')
def bench_b64():
    """binascii.b2a_base64 and binascii.a2b_base64 across cache sizes.

    Both dispatch through `_Py_SIMD.codec.{b64_encode,b64_decode}` when
    the input has no embedded whitespace and a clean trailing padding."""
    import binascii
    sizes = [
        ('  4 KB (L1)',      4 * 1024),
        (' 32 KB (L1)',     32 * 1024),
        ('256 KB (L2)',    256 * 1024),
        ('  2 MB (L3)',      2 * 1024 * 1024),
        (' 32 MB (RAM)',    32 * 1024 * 1024),
    ]
    rows = []
    for label, n in sizes:
        data = bytes((i * 31 + 7) & 0xff for i in range(n))
        encoded = binascii.b2a_base64(data, newline=False)
        for _ in range(5):
            binascii.b2a_base64(data, newline=False)
            binascii.a2b_base64(encoded)
        iters = max(20, min(50_000, 200_000_000 // n))

        best = _time_call(binascii.b2a_base64, data, iters=iters)
        gbs_enc = (n / (best / 1e9)) / (1024 ** 3)
        rows.append((f'b64.encode {label}', n, best, gbs_enc, 'GB/s'))

        best = _time_call(binascii.a2b_base64, encoded, iters=iters)
        gbs_dec = (n / (best / 1e9)) / (1024 ** 3)
        rows.append((f'b64.decode {label}', n, best, gbs_dec, 'GB/s'))
    return rows


@register('hex')
def bench_hex():
    """bytes.hex() and binascii.unhexlify() across cache-resident sizes.

    bytes.hex() goes through Python/pystrhex.c which now dispatches to
    `_Py_SIMD.codec.hex_encode`.  binascii.unhexlify() goes through
    Modules/binascii.c which dispatches to `_Py_SIMD.codec.hex_decode`.
    Both are size-stratified so we can see L1/L2/RAM behaviour.

    Reported as GB/s of *input* throughput; output is 2x for encode and
    0.5x for decode."""
    import binascii
    sizes = [
        ('  4 KB (L1)',      4 * 1024),
        (' 32 KB (L1)',     32 * 1024),
        ('256 KB (L2)',    256 * 1024),
        ('  2 MB (L3)',      2 * 1024 * 1024),
        (' 32 MB (RAM)',    32 * 1024 * 1024),
    ]
    rows = []
    for label, n in sizes:
        data = bytes((i * 31 + 7) & 0xff for i in range(n))   # arbitrary
        hex_str = data.hex().encode()                          # for decode
        for _ in range(5):
            data.hex()
            binascii.unhexlify(hex_str)
        iters = max(20, min(50_000, 200_000_000 // n))

        best = _time_call(data.hex, iters=iters)
        gbs_enc = (n / (best / 1e9)) / (1024 ** 3)
        rows.append((f'hex.encode {label}', n, best, gbs_enc, 'GB/s'))

        best = _time_call(binascii.unhexlify, hex_str, iters=iters)
        gbs_dec = (n / (best / 1e9)) / (1024 ** 3)
        rows.append((f'hex.decode {label}', n, best, gbs_dec, 'GB/s'))
    return rows


@register('utf8_decode_short')
def bench_utf8_decode_short():
    """bytes.decode('utf-8') on short pure-ASCII payloads.

    Real Python decode workloads are dominated by short strings
    (log lines, CSV fields, HTTP headers, file lines, function args).
    Reports ns per call so we can see when per-call Python overhead
    swamps the SIMD win."""
    sizes = [
        ('     8 B', 8),
        ('UUID 16 B', 16),
        ('   24 B', 24),
        ('   32 B', 32),
        ('   48 B', 48),
        ('   64 B', 64),
        ('  128 B', 128),
        ('  256 B', 256),
        (' line 512 B', 512),
    ]
    rows = []
    for label, n in sizes:
        payload = b'x' * n
        for _ in range(50):
            payload.decode('utf-8')
        iters = 50_000
        best = _time_call(payload.decode, 'utf-8', iters=iters)
        rows.append((f'utf8.decode {label}', n, best, float(best), 'ns/call'))
    return rows


@register('utf8_decode')
def bench_utf8_decode():
    """bytes.decode('utf-8') on a pure-ASCII payload.

    This exercises the SIMD `find_first_nonascii` entry path: the UTF-8
    decoder calls it first and if the whole input is ASCII takes a memcpy
    fast path, skipping per-byte UTF-8 validation entirely.  The kernel
    is the highest-traffic SIMD scan in CPython (every file read, JSON
    parse, network input, etc.)."""
    sizes = [
        ('  4 KB (L1)',      4 * 1024),
        (' 32 KB (L1)',     32 * 1024),
        ('256 KB (L2)',    256 * 1024),
        ('  2 MB (L3)',      2 * 1024 * 1024),
        ('  8 MB (L3)',      8 * 1024 * 1024),
    ]
    rows = []
    for label, n in sizes:
        payload = b'x' * n
        for _ in range(5):
            payload.decode('utf-8')
        iters = max(20, min(50_000, 200_000_000 // n))
        best = _time_call(payload.decode, 'utf-8', iters=iters)
        gbs = (n / (best / 1e9)) / (1024 ** 3)
        rows.append((f'utf8.decode pure-ASCII {label}', n, best, gbs, 'GB/s'))
    return rows


@register('ascii_decode')
def bench_ascii_decode():
    """bytes.decode('ascii') across cache-resident and streaming sizes.

    Pure-ASCII payloads — the SIMD fast path stays in its main loop the
    whole way and we measure raw throughput, not the non-ASCII branch."""
    sizes = [
        ('  4 KB (L1)',     4 * 1024),
        (' 32 KB (L1)',    32 * 1024),
        ('256 KB (L2)',   256 * 1024),
        ('  2 MB (L3)',     2 * 1024 * 1024),
        (' 32 MB (RAM)',   32 * 1024 * 1024),
    ]
    rows = []
    for label, n in sizes:
        payload = b'x' * n
        # Warm caches and the dispatched function-pointer target.
        for _ in range(5):
            payload.decode('ascii')
        # Aim for ~50 MB of work per measurement; clamp for tiny sizes.
        iters = max(20, min(50_000, 50_000_000 // n))
        best = _time_call(payload.decode, 'ascii', iters=iters)
        gbs = (n / (best / 1e9)) / (1024 ** 3)
        rows.append((label, n, best, gbs, 'GB/s'))
    return rows


def _setify(impl, items):
    return impl(items)


def _set_kernel_rows(impl_label, impl, key_kind='int'):
    """Run set/SwissSet micro-kernels at multiple sizes; return rows.

    impl is the constructor (set or _swissset.SwissSet).
    key_kind is 'int' or 'str' — strings exercise the dict/set fast path
    that real Python code (attribute lookups, kwargs) hits."""
    sizes = [16, 256, 4_096, 65_536, 1_048_576]
    out = []
    for n in sizes:
        if key_kind == 'int':
            keys = list(range(n))
        else:
            # 12-char alphanumeric strings; hash() is cached on first compute,
            # so the benchmark measures pure lookup, not hashing.
            rng = random.Random(0xC0FFEE + n)
            keys = []
            seen = set()
            while len(keys) < n:
                k = ''.join(rng.choices(
                    'abcdefghijklmnopqrstuvwxyz0123456789', k=12))
                if k not in seen:
                    seen.add(k)
                    keys.append(k)
        # ---- Lookup hit ----
        s = impl(keys)
        # Use the same shuffled probe list for every iteration.
        probe = keys[:]
        random.Random(0xDEAD).shuffle(probe)
        contains = s.__contains__
        def hit_work(_):
            for k in probe:
                contains(k)
        ns_per, best = _bench_block(None, hit_work, n_ops=n)
        out.append((f'{impl_label} lookup hit n={n:>7}', n, best, ns_per,
                    'ns/op'))

        # ---- Lookup miss ----
        if key_kind == 'int':
            miss_probe = [n + i for i in range(n)]
        else:
            rng = random.Random(0xBADBEEF + n)
            miss_probe = [''.join(rng.choices(
                'abcdefghijklmnopqrstuvwxyz0123456789', k=12))
                for _ in range(n)]
            # Almost certainly disjoint from `keys` for n << 36^12.
        def miss_work(_):
            for k in miss_probe:
                contains(k)
        ns_per, best = _bench_block(None, miss_work, n_ops=n)
        out.append((f'{impl_label} lookup miss n={n:>7}', n, best, ns_per,
                    'ns/op'))

        # ---- Insert ----
        # Rebuild a fresh set each measurement (it's the work being timed).
        def setup_insert():
            return impl()
        def insert_work(target):
            add = target.add
            for k in keys:
                add(k)
        ns_per, best = _bench_block(setup_insert, insert_work, n_ops=n)
        out.append((f'{impl_label} insert     n={n:>7}', n, best, ns_per,
                    'ns/op'))
    return out


def _set_kernel_rows_tagged(impl_label, impl, key_kind):
    return [
        (f"[{key_kind}] " + row[0],) + row[1:]
        for row in _set_kernel_rows(impl_label, impl, key_kind)
    ]


def _small_kernel_rows(impl_label, impl):
    """Small-set workloads — what CPython actually does most of the time.

    Three patterns at sizes that match real call frames:
      - construct: build a fresh small set from a tuple of keys
      - membership: probe a stable small set many times
      - churn: repeatedly add then discard the same items, exercising
        the tombstone path
    Sizes mirror typical kwargs / namespace / `in {literals}` dicts."""
    sizes = [4, 8, 16, 32, 64]
    out = []
    rng = random.Random(0xCAFEFEED)
    for n in sizes:
        keys = tuple(''.join(rng.choices(
            'abcdefghijklmnopqrstuvwxyz', k=8)) for _ in range(n))

        # ---- Construct (small allocation churn) ----
        # Build from a tuple, like building a set literal in real code.
        def construct_work(_):
            for _ in range(1000):
                impl(keys)
        ns_per, best = _bench_block(None, construct_work, n_ops=1000)
        out.append((f'{impl_label} small construct n={n:>3}', n, best,
                    ns_per, 'ns/build'))

        # ---- Membership (stable small set, lots of probes) ----
        s = impl(keys)
        # Mix hits and misses 50/50.
        miss_keys = tuple(''.join(rng.choices(
            'ABCDEFGHIJKLMNOPQRSTUVWXYZ', k=8)) for _ in range(n))
        probe = list(keys) + list(miss_keys)
        contains = s.__contains__
        def member_work(_):
            for _ in range(500):
                for k in probe:
                    contains(k)
        ns_per, best = _bench_block(None, member_work,
                                    n_ops=500 * len(probe))
        out.append((f'{impl_label} small in n={n:>3}', n, best,
                    ns_per, 'ns/probe'))

        # ---- Churn (add then discard, in a loop) ----
        s = impl()
        add = s.add
        discard = s.discard
        def churn_work(_):
            for _ in range(500):
                for k in keys:
                    add(k)
                for k in keys:
                    discard(k)
        # Each iteration of the inner two loops is one add + one discard,
        # so n_ops counts both.
        ns_per, best = _bench_block(None, churn_work,
                                    n_ops=500 * 2 * n)
        out.append((f'{impl_label} small churn n={n:>3}', n, best,
                    ns_per, 'ns/op'))
    return out


def _small_kernel_rows_tagged(impl_label, impl):
    return [("[small] " + row[0],) + row[1:]
            for row in _small_kernel_rows(impl_label, impl)]


@register('small_set_vs_swissset')
def bench_small_set_vs_swissset():
    """Small-set workloads — kwargs / namespace / `in {literals}` shapes.

    These are the patterns CPython hits most often in real code.  If
    SwissSet can't compete here, it can't compete anywhere it matters.
    """
    rows = []
    rows.extend(_small_kernel_rows_tagged('set', set))
    try:
        import _swissset
        rows.extend(_small_kernel_rows_tagged('SwissSet', _swissset.SwissSet))
    except ImportError:
        pass
    return rows


@register('set_vs_swissset')
def bench_set_vs_swissset():
    """Compare built-in set against _swissset.SwissSet for the
    primitive operations.  set runs identically under every backend
    (it doesn't use _Py_SIMD); SwissSet swaps in the active backend's
    probe kernels.

    Both int and str key kinds are exercised — string keys are the
    dominant case in CPython (attribute lookups, kwargs, namespaces),
    so they're the relevant benchmark for any future port into the
    interpreter itself."""
    rows = []
    rows.extend(_set_kernel_rows_tagged('set', set, 'int'))
    rows.extend(_set_kernel_rows_tagged('set', set, 'str'))
    try:
        import _swissset
        rows.extend(_set_kernel_rows_tagged('SwissSet', _swissset.SwissSet, 'int'))
        rows.extend(_set_kernel_rows_tagged('SwissSet', _swissset.SwissSet, 'str'))
    except ImportError:
        pass
    return rows




# --------------------------------------------------------------------- #
# Driver: enumerate backends, fan out, collect, format
# --------------------------------------------------------------------- #

def _list_backends(runner):
    """Return [{name, compiled, available}, ...] from `runner`'s sys.simd_info."""
    out = subprocess.check_output([
        runner, '-c',
        'import sys, json; '
        'print(json.dumps([{"name": n, "compiled": c, "available": a} '
        'for (n, c, a) in sys.simd_info.available]))',
    ])
    return json.loads(out)


def _run_child(runner, backend, kernels):
    """Re-invoke this script as a child with -X simd=<backend>."""
    out = subprocess.check_output([
        runner, '-X', f'simd={backend}', os.path.abspath(__file__),
        '--child', '--kernels', ','.join(kernels),
    ])
    return json.loads(out)


def _correctness_check(runner, runnable, kernels):
    """Run a tiny correctness probe on each backend before benchmarking.

    Right now this only matters for ascii_decode: the same payload must
    yield the same decoded string under every backend.  Failing here means
    one of the SIMD backends has a real bug; we abort early rather than
    publish wrong-by-construction timings."""
    if 'ascii_decode' not in kernels:
        return
    probe = (b'A' * 1024 + b'helloworld' * 1234 + b'Z' * 31)
    expected = probe.decode('ascii')
    for b in runnable:
        out = subprocess.check_output([
            runner, '-X', f'simd={b["name"]}', '-c',
            f'import sys; '
            f'data = bytes({list(probe)!r}); '
            f'r = data.decode("ascii"); '
            f'sys.stdout.write(repr(r == {expected!r}) + " " + sys.simd_info.selected)',
        ], text=True)
        ok, sel = out.split(' ', 1)
        marker = 'ok' if ok == 'True' else 'FAIL'
        print(f"  correctness  {b['name']:<22} -> selected={sel:<22} [{marker}]")
        if ok != 'True':
            print(f"FATAL: backend '{b['name']}' produced wrong output", file=sys.stderr)
            sys.exit(2)


def main_driver(args):
    runner = sys.executable
    backends = _list_backends(runner)
    runnable = [b for b in backends if b['compiled'] and b['available']]

    print(f"Host: {sys.platform} / {os.uname().machine}")
    print(f"Interpreter: {runner}")
    print()
    print(f"All known backends ({len(backends)}):")
    for b in backends:
        flags = ('C' if b['compiled'] else '-') + ('A' if b['available'] else '-')
        print(f"  [{flags}]  {b['name']}")
    print(f"  (C = compiled into this build, A = supported by this CPU)")
    print()
    if not runnable:
        print("No runnable SIMD backends — nothing to benchmark.", file=sys.stderr)
        return 1
    print(f"Will benchmark these {len(runnable)} backend(s):")
    for b in runnable:
        print(f"  - {b['name']}")
    print()

    kernels = args.kernels.split(',') if args.kernels else list(KERNELS)
    print(f"Kernels: {', '.join(kernels)}")
    print()

    print("Correctness probe:")
    _correctness_check(runner, runnable, kernels)
    print()

    all_results = {}
    for b in runnable:
        print(f"Timing: {b['name']}...", flush=True)
        all_results[b['name']] = _run_child(runner, b['name'], kernels)['kernels']

    print()
    backend_names = [b['name'] for b in runnable]
    for kernel in kernels:
        print(f"=== {kernel}  (best of N) ===")
        first = all_results[backend_names[0]][kernel]
        labels = [row[0] for row in first]
        # Look up unit from the first backend's result (uniform across).
        units = [(row[4] if len(row) > 4 else 'GB/s') for row in first]
        max_label = max(len(s) for s in labels) if labels else 14
        head = f"{'kernel':<{max_label}}" + ''.join(
            f"{n:>22}" for n in backend_names)
        print(head)
        print('-' * len(head))
        for i, label in enumerate(labels):
            line = f"{label:<{max_label}}"
            for n in backend_names:
                row = all_results[n][kernel][i]
                value = row[3]
                unit = units[i]
                line += f"{value:>15.2f} {unit:<5}"
            print(line)
        print()

    if args.json:
        payload = {
            'host': {'platform': sys.platform, 'machine': os.uname().machine},
            'backends': backends,
            'runnable': backend_names,
            'kernels': kernels,
            'results': all_results,
        }
        with open(args.json, 'w') as f:
            json.dump(payload, f, indent=2)
        print(f"Wrote raw results to {args.json}")

    return 0


def main_child(args):
    """Inside the subprocess: run kernels, emit JSON to stdout."""
    out = {
        'selected': sys.simd_info.selected,
        'kernels': {name: KERNELS[name]() for name in args.kernels.split(',')},
    }
    sys.stdout.write(json.dumps(out))


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--child', action='store_true',
                   help='Internal flag: run kernels in this process and emit JSON.')
    p.add_argument('--kernels', help='Comma-separated kernel names (default: all).')
    p.add_argument('--json', metavar='PATH',
                   help='Also write raw results as JSON to PATH.')
    return p.parse_args()


if __name__ == '__main__':
    args = parse_args()
    if args.child:
        main_child(args)
    else:
        sys.exit(main_driver(args) or 0)
