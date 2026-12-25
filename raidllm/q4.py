"""4-bit weights: about 5 bits per weight on disk and in RAM instead of 16.

Every 32 neighbouring weights share one scale. Inputs are rounded to 8 bits on
the fly and multiplied as integers. The inner loop is compiled on each device
for its own processor the first time it is used: with the 8-bit dot-product
instructions that PCs have, or as portable vector code elsewhere.
"""
import ctypes
import glob
import hashlib
import os
import platform
import sys
import threading
import numpy as np
import torch
from llvmlite import binding, ir
from numba import config, njit, prange, set_num_threads, types
from numba.extending import intrinsic

B = 32                                        # weights per scale
CPU = threading.Lock()                        # one calculation at a time, each on every core


def _kept():
    """The folder for what was compiled on this computer, or None. It goes with exactly this code."""
    here, h = os.path.dirname(os.path.abspath(__file__)), hashlib.sha256()
    try:
        for f in ("q4.py", "whole.py", "deepseek.py"):
            h.update(open(os.path.join(here, f), "rb").read())
        d = os.path.join(os.environ.get("RAIDLLM_HOME") or os.path.expanduser("~/.raidllm"), "compiled", h.hexdigest()[:12])
        os.makedirs(d, exist_ok=True)
        return d if os.access(d, os.W_OK) else None
    except OSError:
        return None


KEPT = _kept()
if KEPT:
    config.CACHE_DIR = KEPT
FAST = dict(fastmath=True, nogil=True, cache=bool(KEPT))
FIXED = dict(FAST, fastmath=False)            # every rounding stays where it is written


def sure(compiled):
    """Call it, and again with nothing kept if that was damaged, as after a power cut."""
    try:
        return compiled()
    except Exception:
        for f in glob.glob(os.path.join(KEPT, "**", "*.nb*"), recursive=True) if KEPT else ():
            os.remove(f)
        return compiled()


@njit(parallel=True, **FAST)
def _compress(w, p, sc):
    R, C = w.shape
    for blk in prange((R + 15) // 16):
        q, bq = np.empty(32, np.float32), np.empty(32, np.float32)
        for r in range(blk * 16, min(R, blk * 16 + 16)):
            for g in range(C // 32):
                x = w[r, g * 32:g * 32 + 32]
                big = np.float32(0)
                for i in range(32):
                    if abs(x[i]) > abs(big):
                        big = x[i]
                best, bs = np.float32(-1), np.float32(0)
                bq[:] = 0
                if big != 0:
                    for div in (-8.0, -7.4, -6.9, 7.0):   # keep the most accurate range
                        inv = np.float32(div) / big
                        a = b = np.float32(0)
                        for i in range(32):
                            v = min(max(np.rint(x[i] * inv), np.float32(-8)), np.float32(7))
                            q[i] = v
                            a += x[i] * v
                            b += v * v
                        gain = a * a / b              # error removed by the ideal scale
                        if gain > best:
                            best, bs = gain, a / b
                            bq[:] = q
                sc[r, g] = bs
                for i in range(16):
                    p[r, g * 16 + i] = np.uint8(int(bq[i]) + 8) | (np.uint8(int(bq[i + 16]) + 8) << 4)


def compress(w):
    """(rows, cols) floats -> packed nibbles (rows, cols/2), scales (rows, cols/32)."""
    R, C = w.shape
    assert C % B == 0
    p, s = np.empty((R, C // 2), np.uint8), np.empty((R, C // B), np.float32)
    for r in range(0, R, 4096):
        _compress(w[r:r + 4096].float().contiguous().numpy(), p[r:r + 4096], s[r:r + 4096])
    return torch.from_numpy(p), torch.from_numpy(s)


def expand(p, s):
    p = p.view(p.shape[0], -1, 16)
    q = torch.cat([p & 15, p >> 4], -1).float() - 8
    return (q * s[..., None]).reshape(p.shape[0], -1)


I8, I32, I64, F = ir.IntType(8), ir.IntType(32), ir.IntType(64), ir.FloatType()


def _sums():
    """Can this ARM processor add up four products in one step? The compiler does not always know."""
    try:
        if sys.platform == "darwin":          # all of Apple's can
            can = True
        elif sys.platform == "win32":
            can = bool(ctypes.windll.kernel32.IsProcessorFeaturePresent(43))      # PF_ARM_V82_DP_INSTRUCTIONS_AVAILABLE
        else:
            can = " asimddp" in open("/proc/cpuinfo").read()
        if can and not config.CPU_FEATURES:
            try:
                known = binding.get_host_cpu_features().flatten()
            except RuntimeError:
                known = ""
            config.CPU_FEATURES = ",".join(filter(None, (known, "+dotprod")))
        return can
    except (OSError, AttributeError):
        return False


def _cpu():
    if config.CPU_NAME == "generic":
        return "any"
    if platform.machine().lower() in ("arm64", "aarch64"):
        return "arm" if _sums() else "any"
    f = binding.get_host_cpu_features()
    if f.get("avxvnni") or f.get("avx512vnni") and f.get("avx512vl"):
        return "vnni"
    return "avx2" if f.get("avx2") else "any"


KIND = _cpu()


def _vec(t, vals):
    return ir.Constant(ir.VectorType(t, len(vals)), vals)


def sums32(b, u, q, more=None):
    """Eight sums of four products each, from 32 numbers u 0..15 (up to 24) and q -127..127, on
    top of more. All processors add up the same four, so rounding cannot differ later."""
    V8i, V16s = ir.VectorType(I32, 8), ir.VectorType(ir.IntType(16), 16)
    more = more or _vec(I32, [0] * 8)

    def call(name, ret, *a):
        f = b.module.globals.get(name) or ir.Function(b.module, ir.FunctionType(ret, [x.type for x in a]), name)
        return b.call(f, a)
    if KIND == "vnni":
        return call("llvm.x86.avx512.vpdpbusd.256", V8i, more, b.bitcast(u, V8i), b.bitcast(q, V8i))
    if KIND == "avx2":                        # 24 * 127 * 2 cannot overflow 16 bits
        two = call("llvm.x86.avx2.pmadd.ub.sw", V16s, u, q)
        return b.add(more, call("llvm.x86.avx2.pmadd.wd", V8i, two, _vec(ir.IntType(16), [1] * 16)))
    parts = []
    for k in (0, 1):                          # half by half
        m = _vec(I32, list(range(16 * k, 16 * k + 16)))
        x, y = b.shuffle_vector(u, u, m), b.shuffle_vector(q, q, m)
        if KIND == "arm":
            V4i = ir.VectorType(I32, 4)
            parts.append(call("llvm.aarch64.neon.sdot.v4i32.v16i8", V4i, b.shuffle_vector(more, more, _vec(I32, list(range(4 * k, 4 * k + 4)))), x, y))
            continue
        V = ir.VectorType(I32, 16)
        p = b.mul(b.zext(x, V), b.sext(y, V))
        for n in (16, 8):
            p = b.add(*[b.shuffle_vector(p, p, _vec(I32, list(range(z, n, 2)))) for z in (0, 1)])
        parts.append(p)
    p = b.shuffle_vector(*parts, _vec(I32, list(range(8))))
    return p if KIND == "arm" else b.add(more, p)


def _kernel(N):
    """Dot products of one weight row with N inputs, accumulators in registers."""
    @intrinsic
    def dot(typingctx, w, ws, x, xs, out, groups, cols):
        def gen(ctx, b, sig, args):
            w, ws, x, xs, out, G, C = args
            fast = ("fast",)
            V8f = ir.VectorType(F, 8)

            def load(p, t, n):
                return b.load(b.bitcast(p, ir.VectorType(t, n).as_pointer()), align=1 if t is I8 else 4)

            def spread(v):
                u = ir.Constant(V8f, ir.Undefined)
                return b.shuffle_vector(b.insert_element(u, v, I32(0)), u, _vec(I32, [0] * 8))
            pre, loop, done = b.block, b.append_basic_block("loop"), b.append_basic_block("done")
            b.branch(loop)
            b.position_at_end(loop)
            g = b.phi(I64)
            g.add_incoming(I64(0), pre)
            acc = [b.phi(V8f) for _ in range(N)]
            for a in acc:
                a.add_incoming(_vec(F, [0.0] * 8), pre)
            nib = load(b.gep(w, [b.mul(g, I64(16))]), I8, 16)
            lo, hi = b.and_(nib, _vec(I8, [15] * 16)), b.lshr(nib, _vec(I8, [4] * 16))
            u = b.shuffle_vector(lo, hi, _vec(I32, list(range(32))))      # 0..15; the 8 is taken off at the end
            scale = b.load(b.gep(ws, [g]))
            new = []
            for n in range(N):
                row = b.mul(I64(n), C)
                q = load(b.gep(x, [b.add(row, b.mul(g, I64(32)))]), I8, 32)
                t = b.sitofp(sums32(b, u, q), V8f)
                s = b.fmul(scale, b.load(b.gep(xs, [b.add(b.mul(I64(n), G), g)])), flags=fast)
                new.append(b.fadd(acc[n], b.fmul(t, spread(s), flags=fast), flags=fast))
            nxt = b.add(g, I64(1))
            for a, v in zip(acc, new):
                a.add_incoming(v, loop)
            g.add_incoming(nxt, loop)
            b.cbranch(b.icmp_signed("<", nxt, G), loop, done)
            b.position_at_end(done)
            for n, v in enumerate(new):
                tot = b.extract_element(v, I32(0))
                for i in range(1, 8):
                    tot = b.fadd(tot, b.extract_element(v, I32(i)))
                b.store(tot, b.gep(out, [I64(n)]))
            return ctx.get_dummy_value()
        return types.void(w, ws, x, xs, out, types.intp, types.intp), gen
    return dot


@intrinsic
def _ptr(typingctx, arr):
    def gen(ctx, b, sig, args):
        from numba.np.arrayobj import make_array
        return make_array(sig.args[0])(ctx, b, args[0]).data
    return types.CPointer(arr.dtype)(arr), gen


@intrinsic
def _at(typingctx, p, i):
    return p(p, types.intp), lambda ctx, b, sig, a: b.gep(a[0], [a[1]])


_dot1, _dot2, _dot3, _dot4 = (_kernel(n) for n in (1, 2, 3, 4))


@njit(**FAST)
def _round_inputs(x, xq, xs, xc):
    for n in range(x.shape[0]):
        for g in range(x.shape[1] // 32):
            r = x[n, g * 32:g * 32 + 32]
            m = np.float32(0)
            for i in range(32):
                m = max(m, abs(r[i]))
            s = m / np.float32(127)
            xs[n, g] = s
            inv = np.float32(1) / s if s > 0 else np.float32(0)
            o = xq[n, g * 32:g * 32 + 32]
            t = 0
            for i in range(32):
                o[i] = np.int8(np.rint(r[i] * inv))
                t += o[i]
            xc[n, g] = np.float32(8 * t) * s      # what storing 0..15 instead of -8..7 adds


@njit(**FAST, inline="always")
def _extra(ws, xc, r, n):
    t = np.float32(0)
    for g in range(ws.shape[1]):
        t += ws[r, g] * xc[n, g]
    return t


@njit(parallel=True, **FAST)
def _matmul(w, ws, xq, xs, xc, y):
    R, N, C = w.shape[0], xq.shape[0], xq.shape[1]
    G, BL = C // 32, 16
    for blk in prange((R + BL - 1) // BL):
        out = np.empty(4, np.float32)
        for n in range(0, N, 4):              # one block of rows stays in cache
            for r in range(blk * BL, min(R, blk * BL + BL)):
                pw, ps = _at(_ptr(w), r * (C // 2)), _at(_ptr(ws), r * G)
                if n + 4 <= N:
                    _dot4(pw, ps, _at(_ptr(xq), n * C), _at(_ptr(xs), n * G), _ptr(out), G, C)
                    for i in range(4):
                        y[n + i, r] = out[i] - _extra(ws, xc, r, n + i)
                else:
                    k, px, pz = N - n, _at(_ptr(xq), n * C), _at(_ptr(xs), n * G)
                    if k == 3:
                        _dot3(pw, ps, px, pz, _ptr(out), G, C)
                    elif k == 2:
                        _dot2(pw, ps, px, pz, _ptr(out), G, C)
                    else:
                        _dot1(pw, ps, px, pz, _ptr(out), G, C)
                    for i in range(k):
                        y[n + i, r] = out[i] - _extra(ws, xc, r, n + i)


class Q4:
    """A compressed weight matrix; multiply() is F.linear."""

    def __init__(self, p, s):
        self.p, self.s = p.contiguous().numpy(), s.float().contiguous().numpy()

    def multiply(self, x):
        n, c = x.shape
        x = x.float().contiguous().numpy()
        xq, xs, xc = np.empty((n, c), np.int8), np.empty((n, c // B), np.float32), np.empty((n, c // B), np.float32)
        y = np.empty((n, self.p.shape[0]), np.float32)
        _round_inputs(x, xq, xs, xc)
        with CPU:
            _matmul(self.p, self.s, xq, xs, xc, y)
        return torch.from_numpy(y)


# ---- the published 4-bit form: weights 0..15, one scale and one offset (bfloat16) per 64
W = 64


def _kernel64(N):
    """As _kernel, in steps of 64 weights. sb holds scale, offset, scale, offset...
    Every rounding is fixed, so an answer does not depend on what else was
    calculated with it, nor on the processor."""
    @intrinsic
    def dot(typingctx, w, sb, x, xs, xc, out, groups, cols):
        def gen(ctx, b, sig, args):
            w, sb, x, xs, xc, out, G, C = args
            I16 = ir.IntType(16)
            V8f, V8i, V16s, V32b = (ir.VectorType(t, n) for t, n in ((F, 8), (I32, 8), (I16, 16), (I8, 32)))

            def load(p):
                return b.load(b.bitcast(p, V32b.as_pointer()), align=1)

            def spread(v):
                u = ir.Constant(V8f, ir.Undefined)
                return b.shuffle_vector(b.insert_element(u, v, I32(0)), u, _vec(I32, [0] * 8))

            def wide(p):                      # bfloat16 is the upper half of a float
                return b.bitcast(b.shl(b.zext(b.load(p), I32), I32(16)), F)

            def call(name, ret, *a):
                f = b.module.globals.get(name) or ir.Function(b.module, ir.FunctionType(ret, [x.type for x in a]), name)
                return b.call(f, a)

            def sums(us, qs):
                """Eight partial sums of 64 products."""
                if KIND == "avx2":            # 15 * 127 * 4 cannot overflow 16 bits
                    two = b.add(*[call("llvm.x86.avx2.pmadd.ub.sw", V16s, u, q) for u, q in zip(us, qs)])
                    return call("llvm.x86.avx2.pmadd.wd", V8i, two, _vec(I16, [1] * 16))
                return sums32(b, us[1], qs[1], sums32(b, us[0], qs[0]))
            pre, loop, done = b.block, b.append_basic_block("loop"), b.append_basic_block("done")
            b.branch(loop)
            b.position_at_end(loop)
            g = b.phi(I64)
            g.add_incoming(I64(0), pre)
            acc, off = [b.phi(V8f) for _ in range(N)], [b.phi(F) for _ in range(N)]
            for v, o in zip(acc, off):
                v.add_incoming(_vec(F, [0.0] * 8), pre)
                o.add_incoming(F(0.0), pre)
            nib = load(b.gep(w, [b.mul(g, I64(32))]))
            us = [b.and_(nib, _vec(I8, [15] * 32)), b.lshr(nib, _vec(I8, [4] * 32))]
            scale = spread(wide(b.gep(sb, [b.mul(g, I64(2))])))
            base = wide(b.gep(sb, [b.add(b.mul(g, I64(2)), I64(1))]))
            for n in range(N):
                at = b.gep(x, [b.add(b.mul(I64(n), C), b.mul(g, I64(64)))])
                t = b.sitofp(sums(us, [load(at), load(b.gep(at, [I64(32)]))]), V8f)
                i = b.add(b.mul(I64(n), G), g)
                acc[n].add_incoming(call("llvm.fma.v8f32", V8f, b.fmul(t, scale), spread(b.load(b.gep(xs, [i]))), acc[n]), loop)
                off[n].add_incoming(call("llvm.fma.f32", F, base, b.load(b.gep(xc, [i])), off[n]), loop)
            nxt = b.add(g, I64(1))
            g.add_incoming(nxt, loop)
            b.cbranch(b.icmp_signed("<", nxt, G), loop, done)
            b.position_at_end(done)
            for n in range(N):
                v = acc[n].incomings[1][0]
                for k in (4, 2, 1):
                    v = b.fadd(*[b.shuffle_vector(v, v, _vec(I32, list(range(z, z + k)))) for z in (0, k)])
                b.store(b.fadd(b.extract_element(v, I32(0)), off[n].incomings[1][0]), b.gep(out, [I64(n)]))
            return ctx.get_dummy_value()
        return types.void(w, sb, x, xs, xc, out, types.intp, types.intp), gen
    return dot


_off1, _off2, _off3, _off4 = (_kernel64(n) for n in (1, 2, 3, 4))


@intrinsic
def _u8(typingctx, a):
    """An address as a pointer to bytes."""
    return types.CPointer(types.uint8)(types.intp), lambda ctx, b, sig, v: b.inttoptr(v[0], I8.as_pointer())


@intrinsic
def _u16(typingctx, a):
    return types.CPointer(types.uint16)(types.intp), lambda ctx, b, sig, v: b.inttoptr(v[0], ir.IntType(16).as_pointer())


@intrinsic
def _two_to(typingctx, i):
    """Two to the power of i."""
    return types.float32(types.int32), lambda ctx, b, sig, v: b.bitcast(b.shl(b.add(v[0], I32(127)), I32(23)), F)


@njit(inline="always", fastmath=False)
def exp(v):
    """e to the power of v, to seven digits. Every system has its own, which round differently; this one is
    the same everywhere, and several values fit into one step of the processor."""
    v = min(max(v, np.float32(-87)), np.float32(87))
    n = np.floor(v * np.float32(1.44269504) + np.float32(0.5))
    r = v - n * np.float32(0.693359375) - n * np.float32(-2.12194440e-4)
    t = np.float32(1.9875691500e-4)
    for c in (1.3981999507e-3, 8.3334519073e-3, 4.1665795894e-2, 1.6666665459e-1, 5.0000001201e-1, 1.0, 1.0):
        t = t * r + np.float32(c)
    return t * _two_to(np.int32(n))


@njit(**FIXED)
def _round64(x, xq, xs, xc):
    for n in range(x.shape[0]):
        for g in range(x.shape[1] // 64):
            r = x[n, g * 64:g * 64 + 64]
            m = np.float32(0)
            for i in range(64):
                m = max(m, abs(r[i]))
            s = m / np.float32(127)
            xs[n, g] = s
            inv = np.float32(1) / s if s > 0 else np.float32(0)
            o = xq[n, g * 64:g * 64 + 64]
            t = 0
            for i in range(64):
                o[i] = np.int8(np.rint(r[i] * inv))
                t += o[i]
            xc[n, g] = np.float32(t) * s


@njit(**FIXED)
def _rows(w, sb, r0, r1, xq, xs, xc, y, y0):
    """Rows r0..r1 of one matrix times every input, into y[y0:]."""
    N, C, G, out = xq.shape[0], xq.shape[1], xs.shape[1], np.empty(4, np.float32)
    for n in range(0, N, 4):
        k, x, z, c = min(4, N - n), _at(_ptr(xq), n * C), _at(_ptr(xs), n * G), _at(_ptr(xc), n * G)
        for r in range(r0, r1):
            pw, ps = _u8(w + r * (C // 2)), _u16(sb + r * G * 4)
            if k == 4:
                _off4(pw, ps, x, z, c, _ptr(out), G, C)
            elif k == 3:
                _off3(pw, ps, x, z, c, _ptr(out), G, C)
            elif k == 2:
                _off2(pw, ps, x, z, c, _ptr(out), G, C)
            else:
                _off1(pw, ps, x, z, c, _ptr(out), G, C)
            for i in range(k):
                y[y0 + n + i, r] = out[i]


@njit(parallel=True, **FAST)
def _matmul64(w, sb, R, xq, xs, xc, y):
    for blk in prange((R + 15) // 16):
        _rows(w, sb, blk * 16, min(R, blk * 16 + 16), xq, xs, xc, y, 0)


@njit(parallel=True, **FIXED)
def _experts(addr, off, ff, first, xq, xs, xc, y):
    """The expert stored at addr[j] works on inputs first[j]..first[j + 1]."""
    J, d, BL = len(addr), xq.shape[1], 32
    P = first[J]
    h = np.empty((P, ff), np.float32)
    T1 = (ff + BL - 1) // BL
    for t in prange(J * T1):
        j, r = t // T1, (t % T1) * BL
        a, b, e = first[j], first[j + 1], min(ff, r + BL)
        g = np.empty((b - a, ff), np.float32)
        _rows(addr[j] + off[0], addr[j] + off[1], r, e, xq[a:b], xs[a:b], xc[a:b], g, 0)
        _rows(addr[j] + off[2], addr[j] + off[3], r, e, xq[a:b], xs[a:b], xc[a:b], h, a)
        for i in range(a, b):
            for k in range(r, e):
                h[i, k] *= g[i - a, k] / (np.float32(1) + exp(-g[i - a, k]))
    G = ff // 64
    hq, hs, hc = np.empty((P, ff), np.int8), np.empty((P, G), np.float32), np.empty((P, G), np.float32)
    for i in prange(P):
        _round64(h[i:i + 1], hq[i:i + 1], hs[i:i + 1], hc[i:i + 1])
    T2 = (d + BL * 2 - 1) // (BL * 2)
    for t in prange(J * T2):
        j, r = t // T2, (t % T2) * BL * 2
        a, b = first[j], first[j + 1]
        _rows(addr[j] + off[4], addr[j] + off[5], r, min(d, r + BL * 2), hq[a:b], hs[a:b], hc[a:b], y, a)


def _rounded(x):
    n, c = x.shape
    q = np.empty((n, c), np.int8), np.empty((n, c // W), np.float32), np.empty((n, c // W), np.float32)
    _round64(x.float().contiguous().numpy(), *q)
    return q


class Q4o:
    """A matrix in the published form; multiply() is F.linear."""

    def __init__(self, p, sb):
        self.p, self.sb = p.contiguous().numpy(), sb.contiguous().numpy()

    def multiply(self, x):
        y = np.empty((len(x), len(self.p)), np.float32)
        with CPU:
            _matmul64(self.p.ctypes.data, self.sb.ctypes.data, len(self.p), *_rounded(x), y)
        return torch.from_numpy(y)


def repack(w, s, b):
    """Another order for the same numbers: not a single weight changes."""
    v = w.contiguous().numpy().view(np.uint8)
    v = np.stack([v & 15, v >> 4], -1).reshape(*w.shape[:-1], -1, 64)
    p = (v[..., :32] | v[..., 32:] << 4).reshape(*w.shape[:-1], -1)
    return torch.from_numpy(p), torch.stack([s, b], -1).flatten(-2).contiguous().view(torch.uint16)


def expand64(p, sb):
    """Back to plain numbers: rows of the published form."""
    s, b = sb.contiguous().view(torch.bfloat16).float().view(len(p), -1, 2).unbind(-1)
    p = p.view(len(p), -1, 32)
    q = torch.cat([p & 15, p >> 4], -1).float()
    return (q * s[..., None] + b[..., None]).reshape(len(p), -1)


def parts(d, ff):
    """Where the pieces of one expert are: gate, up, down, each weights then scales; and its size."""
    off, at = [], 0
    for r, c in ((ff, d), (ff, d), (d, ff)):
        off += [at, at + r * c // 2]
        at += r * c // 2 + r * c // W * 4
    return np.array(off, np.int64), at


def experts(addr, x, jobs, d, ff):
    """jobs: for each address, which rows of x it works on. Returns their outputs in order."""
    first = np.concatenate([[0], np.cumsum([len(j) for j in jobs])]).astype(np.int64)
    at = np.concatenate(jobs).astype(np.int64)
    y = np.empty((first[-1], d), np.float32)
    x = [q[at] for q in _rounded(x)]
    with CPU:
        _experts(np.array(addr, np.int64), parts(d, ff)[0], ff, first, *x, y)
    return torch.from_numpy(y)


def warm_experts():
    """The same for the parts that only expert models use."""
    m = Q4o(torch.zeros(16, 64, dtype=torch.uint8), torch.zeros(16, 4, dtype=torch.uint16))
    m.multiply(torch.randn(5, 128))
    box = np.zeros(parts(64, 64)[1], np.uint8)
    experts([box.ctypes.data], torch.randn(5, 64), [[0, 1, 2, 3, 4]], 64, 64)


def warmup(threads):
    """Compile now, so the first token does not pay for it."""
    set_num_threads(min(threads, config.NUMBA_NUM_THREADS))
    sure(lambda: Q4(*compress(torch.randn(32, 64))).multiply(torch.randn(5, 64)))
