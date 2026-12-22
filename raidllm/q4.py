"""4-bit weights: about 5 bits per weight on disk and in RAM instead of 16.

Every 32 neighbouring weights share one scale. Inputs are rounded to 8 bits on
the fly and multiplied as integers. The inner loop is compiled on each device
for its own processor the first time it is used: with the 8-bit dot-product
instructions that PCs have, or as portable vector code elsewhere.
"""
import numpy as np
import torch
from llvmlite import binding, ir
from numba import config, njit, prange, set_num_threads, types
from numba.extending import intrinsic

B = 32                                        # weights per scale


@njit(parallel=True, fastmath=True, nogil=True)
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


def _cpu():
    if config.CPU_NAME == "generic":
        return "any"
    f = binding.get_host_cpu_features()
    if f.get("avxvnni") or f.get("avx512vnni") and f.get("avx512vl"):
        return "vnni"
    return "avx2" if f.get("avx2") else "any"


KIND = _cpu()


def _vec(t, vals):
    return ir.Constant(ir.VectorType(t, len(vals)), vals)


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
            V8i, V16s = ir.VectorType(I32, 8), ir.VectorType(ir.IntType(16), 16)

            def call(name, ret, *a):
                f = b.module.globals.get(name) or ir.Function(b.module, ir.FunctionType(ret, [x.type for x in a]), name)
                return b.call(f, a)

            def sums(q):
                """Eight partial sums of 32 products."""
                if KIND == "vnni":
                    return call("llvm.x86.avx512.vpdpbusd.256", V8i, _vec(I32, [0] * 8), b.bitcast(u, V8i), b.bitcast(q, V8i))
                if KIND == "avx2":            # 15 * 127 * 2 cannot overflow 16 bits
                    two = call("llvm.x86.avx2.pmadd.ub.sw", V16s, u, q)
                    return call("llvm.x86.avx2.pmadd.wd", V8i, two, _vec(ir.IntType(16), [1] * 16))
                parts = []
                for k in (0, 16):
                    m, V = _vec(I32, list(range(k, k + 16))), ir.VectorType(I32, 16)
                    p = b.mul(b.zext(b.shuffle_vector(u, u, m), V), b.sext(b.shuffle_vector(q, q, m), V))
                    parts.append(b.add(b.shuffle_vector(p, p, _vec(I32, list(range(0, 16, 2)))),
                                       b.shuffle_vector(p, p, _vec(I32, list(range(1, 16, 2))))))
                return b.add(*parts)
            scale = b.load(b.gep(ws, [g]))
            new = []
            for n in range(N):
                row = b.mul(I64(n), C)
                q = load(b.gep(x, [b.add(row, b.mul(g, I64(32)))]), I8, 32)
                t = b.sitofp(sums(q), V8f)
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


_dot1, _dot4 = _kernel(1), _kernel(4)


@njit(fastmath=True, nogil=True)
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


@njit(fastmath=True, nogil=True, inline="always")
def _extra(ws, xc, r, n):
    t = np.float32(0)
    for g in range(ws.shape[1]):
        t += ws[r, g] * xc[n, g]
    return t


@njit(parallel=True, fastmath=True, nogil=True)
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
                    for i in range(n, N):
                        _dot1(pw, ps, _at(_ptr(xq), i * C), _at(_ptr(xs), i * G), _ptr(out), G, C)
                        y[i, r] = out[0] - _extra(ws, xc, r, i)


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
        _matmul(self.p, self.s, xq, xs, xc, y)
        return torch.from_numpy(y)


def warmup(threads):
    """Compile now, so the first token does not pay for it."""
    set_num_threads(min(threads, config.NUMBA_NUM_THREADS))
    m = Q4(*compress(torch.randn(32, 64)))
    m.multiply(torch.randn(5, 64))
