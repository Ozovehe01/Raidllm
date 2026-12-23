"""The guessing model as one compiled job.

Taken apart into some 200 multiplications with PyTorch in between, a guess of the
small model takes several times as long as reading its weights: two groups of threads
get in each other's way. Here all layers and the last step are calculated in one go.
The numbers differ in the last digits from those of model.py. For a guess that does
not matter: the big model checks every one.
"""
import numpy as np
import torch
from llvmlite import ir
from numba import carray, njit, prange, types
from numba.extending import intrinsic
from . import q4
from .q4 import FAST, _at, _ptr, _vec, sums32, _round64, _round_inputs, _rows, _u8

PARTS = "q", "k", "v", "o", "gate", "up", "down"


@intrinsic
def _f32(typingctx, a):
    return types.CPointer(types.float32)(types.intp), lambda ctx, b, sig, v: b.inttoptr(v[0], ir.FloatType().as_pointer())


def _kernel(R):
    """One input times R rows of weights. The rows take turns: adding to one sum again
    and again, the processor would have to wait each time until the last addition is done."""
    @intrinsic
    def dot(typingctx, w, ws, x, xs, xc, out, groups, bytes_a_row):
        def gen(ctx, b, sig, args):
            w, ws, x, xs, xc, out, G, W = args
            I32, I64, F, fast = ir.IntType(32), ir.IntType(64), ir.FloatType(), ("fast",)
            V8f, none = ir.VectorType(F, 8), _vec(F, [0.0] * 8)

            def spread(v):
                return b.shuffle_vector(b.insert_element(none, v, I32(0)), none, _vec(I32, [0] * 8))

            def load(p, n):
                return b.load(b.bitcast(p, ir.VectorType(ir.IntType(8), n).as_pointer()), align=1)
            pre, loop, done = b.block, b.append_basic_block("loop"), b.append_basic_block("done")
            b.branch(loop)
            b.position_at_end(loop)
            g = b.phi(I64)
            g.add_incoming(I64(0), pre)
            acc, off, new = [b.phi(V8f) for _ in range(R)], [b.phi(F) for _ in range(R)], []
            for a, o in zip(acc, off):
                a.add_incoming(none, pre)
                o.add_incoming(F(0.0), pre)
            q, z, c = load(b.gep(x, [b.mul(g, I64(32))]), 32), spread(b.load(b.gep(xs, [g]))), b.load(b.gep(xc, [g]))
            for r in range(R):
                nib = load(b.gep(w, [b.add(b.mul(I64(r), W), b.mul(g, I64(16)))]), 16)
                lo, hi = b.and_(nib, _vec(ir.IntType(8), [15] * 16)), b.lshr(nib, _vec(ir.IntType(8), [4] * 16))
                scale = b.load(b.gep(ws, [b.add(b.mul(I64(r), G), g)]))
                t = b.sitofp(sums32(b, b.shuffle_vector(lo, hi, _vec(I32, list(range(32)))), q), V8f)
                new.append((b.fadd(acc[r], b.fmul(t, b.fmul(spread(scale), z, flags=fast), flags=fast), flags=fast),
                            b.fadd(off[r], b.fmul(scale, c, flags=fast), flags=fast)))
            nxt = b.add(g, I64(1))
            g.add_incoming(nxt, loop)
            for a, o, (v, u) in zip(acc, off, new):
                a.add_incoming(v, loop)
                o.add_incoming(u, loop)
            b.cbranch(b.icmp_signed("<", nxt, G), loop, done)
            b.position_at_end(done)
            for r, (v, u) in enumerate(new):
                for k in (4, 2, 1):
                    v = b.fadd(*[b.shuffle_vector(v, v, _vec(I32, list(range(z, z + k)))) for z in (0, k)])
                b.store(b.fsub(b.extract_element(v, I32(0)), u), b.gep(out, [I64(r)]))
            return ctx.get_dummy_value()
        return types.void(w, ws, x, xs, xc, out, types.intp, types.intp), gen
    return dot


_one, _four = _kernel(1), _kernel(4)


@njit(**FAST, inline="always")
def _exp(x):
    """e^x in plain steps that the compiler does for many numbers at once."""
    x = min(max(x, np.float32(-87)), np.float32(87)) * np.float32(1 / 64)
    y = np.float32(1) + x * (np.float32(1) + x * (np.float32(1 / 2) + x * (np.float32(1 / 6) + x * (np.float32(1 / 24) + x * np.float32(1 / 120)))))
    y *= y
    y *= y
    y *= y
    y *= y
    y *= y
    return y * y


@njit(**FAST)
def _some(old, w, s, r0, r1, xq, xs, xc, y, c0):
    """Rows r0..r1 of the matrix stored at w (scales at s) times every input, into y[:, c0 + row]."""
    if not old:
        return _rows(w, s, r0, r1, xq, xs, xc, y[:, c0:], 0)
    N, C, G, out = xq.shape[0], xq.shape[1], xs.shape[1], np.empty(4, np.float32)
    for n in range(N):
        x, z, c = _at(_ptr(xq), n * C), _at(_ptr(xs), n * G), _at(_ptr(xc), n * G)
        for r in range(r0, r1, 4):
            if r + 4 <= r1:
                _four(_u8(w + r * (C // 2)), _f32(s + r * G * 4), x, z, c, _ptr(out), G, C // 2)
                for i in range(4):
                    y[n, c0 + r + i] = out[i]
                continue
            for i in range(r, r1):
                _one(_u8(w + i * (C // 2)), _f32(s + i * G * 4), x, z, c, _ptr(out), G, C // 2)
                y[n, c0 + i] = out[0]


@njit(**FAST)
def _ready(old, x, w, eps, y, xq, xs, xc):
    """Normalise, then round to 8 bits."""
    for n in range(len(x)):
        t = np.float32(0)
        for i in range(x.shape[1]):
            t += x[n, i] * x[n, i]
        t = np.float32(1) / np.sqrt(t / np.float32(x.shape[1]) + eps)
        for i in range(x.shape[1]):
            y[n, i] = x[n, i] * t * w[i]
    if old:
        _round_inputs(y, xq, xs, xc)
    else:
        _round64(y, xq, xs, xc)


@njit(**FAST)
def _turn(v, w, eps, co, si):
    """Queries or keys of one head: normalised if the model does that, then turned to their place."""
    H = len(v) // 2
    if len(w):
        t = np.float32(0)
        for i in range(2 * H):
            t += v[i] * v[i]
        t = np.float32(1) / np.sqrt(t / np.float32(2 * H) + eps)
        for i in range(2 * H):
            v[i] *= t * w[i]
    for i in range(H):
        a, b = v[i], v[i + H]
        v[i], v[i + H] = a * co[i] - b * si[i], b * co[i] + a * si[i]


@njit(**FAST)
def _look(q, K, V, out, p):
    """One head of attention for one word: K and V are its memory, a row a word."""
    hd, top = len(q), np.float32(-1e30)
    for m in range(len(K)):
        t, k = np.float32(0), K[m]
        for i in range(hd):
            t += q[i] * k[i]
        p[m] = t
    f = np.float32(1) / np.sqrt(np.float32(hd))
    for m in range(len(K)):
        top = max(top, p[m])
    t = np.float32(0)
    for m in range(len(K)):
        p[m] = _exp((p[m] - top) * f)
        t += p[m]
    f = np.float32(1) / t
    for i in range(hd):
        out[i] = 0
    for m in range(len(K)):
        a, v = p[m] * f, V[m]
        for i in range(hd):
            out[i] += a * v[i]


@njit(**FAST)
def _new(n, c):
    return np.empty((n, c), np.float32)


@njit(parallel=True, **FAST)
def _guess(old, B, x, W, S, n1, n2, qn, kn, eps, co, si, first, at, kv, size, h, kvh, hd, ff, norm, last, logits):
    N, d, L = x.shape[0], x.shape[1], len(W)
    A, Kd, R, BL = h * hd, kvh * hd, logits.shape[1], 16
    y, z, qkv, a = _new(N, d), _new(N, d), _new(N, A + 2 * Kd), _new(N, A)
    g, big, e = _new(N, 2 * ff), _new(N, ff), _new(len(last), d)
    xq, xs, xc = np.empty((N, d), np.int8), _new(N, d // B), _new(N, d // B)
    aq, as_, ac = np.empty((N, A), np.int8), _new(N, A // B), _new(N, A // B)
    fq, fs, fc = np.empty((N, ff), np.int8), _new(N, ff // B), _new(N, ff // B)
    for l in range(L):
        mem = carray(_f32(kv[l]), (2, kvh, size, hd))
        _ready(old, x, n1[l], eps, y, xq, xs, xc)
        for t in prange((A + BL - 1) // BL + 2 * ((Kd + BL - 1) // BL)):
            i, r, top = 0, t * BL, A
            if r >= A:
                r, top, i = r - A, Kd, 1
                if r >= Kd:
                    r, i = r - Kd, 2
            _some(old, W[l, i], S[l, i], r, min(top, r + BL), xq, xs, xc, qkv, 0 if i == 0 else A + (i - 1) * Kd)
        for n in range(N):
            for j in range(kvh):
                k = qkv[n, A + j * hd:A + j * hd + hd]
                _turn(k, kn[l], eps, co[n], si[n])
                mem[0, j, first[n] + at[n]] = k
                mem[1, j, first[n] + at[n]] = qkv[n, A + Kd + j * hd:A + Kd + j * hd + hd]
        for t in prange(N * h):
            n, j = t // h, t % h
            q, m, s = qkv[n, j * hd:j * hd + hd], first[n], j * kvh // h
            _turn(q, qn[l], eps, co[n], si[n])
            _look(q, mem[0, s, m:m + at[n] + 1], mem[1, s, m:m + at[n] + 1], a[n, j * hd:j * hd + hd], np.empty(at[n] + 1, np.float32))
        if old:
            _round_inputs(a, aq, as_, ac)
        else:
            _round64(a, aq, as_, ac)
        for t in prange((d + BL - 1) // BL):
            _some(old, W[l, 3], S[l, 3], t * BL, min(d, t * BL + BL), aq, as_, ac, z, 0)
        for n in range(N):
            for i in range(d):
                x[n, i] += z[n, i]
        _ready(old, x, n2[l], eps, y, xq, xs, xc)
        for t in prange((ff + BL - 1) // BL):
            r, to = t * BL, min(ff, t * BL + BL)
            _some(old, W[l, 4], S[l, 4], r, to, xq, xs, xc, g, 0)
            _some(old, W[l, 5], S[l, 5], r, to, xq, xs, xc, g, ff)
            for n in range(N):
                for i in range(r, to):
                    big[n, i] = g[n, i] / (np.float32(1) + _exp(-g[n, i])) * g[n, ff + i]
        if old:
            _round_inputs(big, fq, fs, fc)
        else:
            _round64(big, fq, fs, fc)
        for t in prange((d + BL - 1) // BL):
            _some(old, W[l, 6], S[l, 6], t * BL, min(d, t * BL + BL), fq, fs, fc, z, 0)
        for n in range(N):
            for i in range(d):
                x[n, i] += z[n, i]
    M = len(last)
    for n in range(M):
        e[n] = x[last[n]]
    _ready(old, e, norm, eps, y, xq, xs, xc)
    for t in prange((R + 63) // 64):
        _some(old, W[L - 1, 7], S[L - 1, 7], t * 64, min(R, t * 64 + 64), xq[:M], xs[:M], xc[:M], logits, 0)


_two, _ints = types.float32[:, ::1], types.int64[::1]
KINDS = (types.boolean, types.int64, _two, types.int64[:, ::1], types.int64[:, ::1], _two, _two, _two, _two, types.float32, _two, _two,
         _ints, _ints, _ints, *[types.int64] * 5, types.float32[::1], _ints, _two)


def prepare():
    """Compile, or fetch what was compiled before. The first time that takes a while."""
    q4.sure(lambda: _guess.compile(KINDS))


class Whole:
    """All layers of a small model and its last step. Uses the memory and the weights of
    the Slice s and the Ends e, so both ways of calculating can take turns."""

    def __init__(self, s, e):
        c, L = s.cfg, range(s.cfg.L)
        ms = [[s.w[i][k] for k in PARTS] + [e.out] for i in L]
        self.s, self.c, self.old = s, c, isinstance(e.out, q4.Q4)
        self.R = len(e.out.p)
        self.W = np.array([[m.p.ctypes.data for m in r] for r in ms], np.int64)
        self.S = np.array([[(m.s if self.old else m.sb).ctypes.data for m in r] for r in ms], np.int64)
        self.n1, self.n2, self.qn, self.kn = (np.stack([s.w[i][k].numpy() if k in s.w[i] else np.empty(0, np.float32) for i in L]) for k in ("n1", "n2", "qn", "kn"))
        self.norm, self.ms = e.norm.numpy(), ms

    @staticmethod
    def fits(s, e):
        """Is this model on the processor, with 4-bit weights?"""
        kind = type(e.out)
        return kind in (q4.Q4, q4.Q4o) and not s.pool and s.dt == torch.float32 and all(type(w[k]) is kind for w in s.w.values() for k in PARTS)

    def __call__(self, x, segs, last):
        """As Slice.forward and then Ends.logits for the rows `last`."""
        c, s = self.c, self.s
        s.ensure_kv(range(c.L))
        at = np.array([p % s.ctx + j for p, n in segs for j in range(n)], np.int64)
        first = np.array([p // s.ctx * s.ctx for p, n in segs for _ in range(n)], np.int64)
        out = np.empty((len(last), self.R), np.float32)
        with q4.CPU:
            _guess(self.old, q4.B if self.old else q4.W, x.float().numpy().copy(), self.W, self.S, self.n1, self.n2, self.qn, self.kn, np.float32(c.eps),
                   s.cos[at].numpy(), s.sin[at].numpy(), first, at, np.array([s.kv[i].data_ptr() for i in range(c.L)], np.int64), s.size, c.h, c.kvh, c.hd, c.ff, self.norm, np.array(last, np.int64), out)
        return torch.from_numpy(out)
