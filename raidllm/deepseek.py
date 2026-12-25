"""DeepSeek V4: what its layers do differently, in the numbers its makers published.

  four streams     a word travels through the layers as four rows of numbers, not one.
                   Every step reads a mixture of them and adds to all four.
  short memory     a word looks at the last 128 words one by one, and at everything
                   before in summaries: one for every 4 words, or for every 128.
  the best ones    if there are many summaries of 4 words, only those that matter for
                   this word are read. A small search in each layer finds them.
  experts          some are chosen for each word, and one works on every word. In the
                   first layers the word itself says which ones, looked up in a table.

What a layer remembers of a word is one row: what it read, its own entry, and, at the last
word of a group, the summary. A summary can be worked out again from the rows of its group,
so going back in a conversation works as for every other model.

The published weights are used as they are, bit for bit: 8-bit floating point, and 4-bit
floating point for the experts. The word itself (its number) travels along with its rows,
because the table of the first layers needs it.
"""
import math
import os
import time
import numpy as np
import torch
from llvmlite import ir
from numba import njit, prange, types
from numba.extending import intrinsic

from . import experts as pools
from .model import Guesser, Weights, choose
from .q4 import Q4, B, CPU, F, FIXED, I32, I64, I8, KIND, _at, _ptr, _u8, _vec, compress, exp, sums32

DT = torch.bfloat16
DIGITS = 3                                    # the word's number, in steps of 128: exact in bfloat16


def understand(cfg, c):
    """Fill in a Config from the settings published with the model."""
    cfg.h, cfg.eps, cfg.ff = c["num_attention_heads"], c["rms_norm_eps"], c["moe_intermediate_size"]
    cfg.head, cfg.rope, cfg.groups = c["head_dim"], c["qk_rope_head_dim"], c["o_groups"]
    cfg.window, cfg.ratios = c["sliding_window"], c["compress_ratios"]
    cfg.sh, cfg.shd, cfg.best = c["index_n_heads"], c["index_head_dim"], c["index_topk"]
    cfg.streams, cfg.rounds, cfg.mix_eps = c["hc_mult"], c["hc_sinkhorn_iters"], c["hc_eps"]
    cfg.experts, cfg.pick, cfg.eff = c["n_routed_experts"], c["num_experts_per_tok"], c["moe_intermediate_size"]
    cfg.scale, cfg.limit, cfg.tables = c["routed_scaling_factor"], c["swiglu_limit"], c["num_hash_layers"]
    cfg.theta, cfg.far = c["rope_theta"], dict(c["rope_scaling"], theta=c["compress_rope_theta"])
    cfg.kvh, cfg.hd = 1, (cfg.d + 2 * cfg.head + cfg.shd) // 2          # a remembered row, in two halves
    cfg.wide = cfg.streams * cfg.d + DIGITS
    cfg.ahead = int(bool(c.get("num_nextn_predict_layers")) and os.path.exists(os.path.join(cfg.path, f"layer-{cfg.L:03d}.safetensors")))


# ---- products with 8-bit floating point, bfloat16 or plain weights
def _kernel(N, kind):
    """One row of weights times N inputs. 32 sums side by side, each rounded in a fixed
    order, so that an answer does not depend on what else was calculated with it."""
    @intrinsic
    def dot(typingctx, w, x, out, cols):
        def gen(ctx, b, sig, args):
            w, x, out, C = args
            V, Vi = ir.VectorType(F, 16), ir.VectorType(I32, 16)

            def same(v):
                return _vec(I32, [v] * 16)

            def load(p, t, align):
                return b.load(b.bitcast(p, ir.VectorType(t, 16).as_pointer()), align=align)

            def weights(at):
                if kind == "plain":
                    return load(b.gep(w, [b.mul(at, I64(4))]), F, 1)
                if kind == "half":            # bfloat16 is the upper half of a float
                    return b.bitcast(b.shl(b.zext(load(b.gep(w, [b.mul(at, I64(2))]), ir.IntType(16), 1), Vi), same(16)), V)
                i = b.sext(load(b.gep(w, [at]), I8, 1), Vi)          # sign, 4 bits of exponent, 3 of fraction
                bits = b.and_(b.shl(i, same(20)), same(0x87F00000 - (1 << 32)))
                v = b.bitcast(b.add(bits, same(120 << 23)), V)
                one = b.bitcast(b.or_(b.and_(bits, same(-(1 << 31))), same(120 << 23)), V)
                tiny = b.fsub(v, one)         # without exponent there is no hidden 1
                return b.select(b.icmp_signed("!=", b.and_(i, same(0x78)), same(0)), v, b.fadd(tiny, tiny))

            def fma(p, q, r):
                f = b.module.globals.get("llvm.fma.v16f32") or ir.Function(b.module, ir.FunctionType(V, [V] * 3), "llvm.fma.v16f32")
                return b.call(f, [p, q, r])
            pre, loop, done = b.block, b.append_basic_block("loop"), b.append_basic_block("done")
            b.branch(loop)
            b.position_at_end(loop)
            i = b.phi(I64)
            i.add_incoming(I64(0), pre)
            acc = [[b.phi(V) for _ in range(2)] for _ in range(N)]
            for a in acc:
                for v in a:
                    v.add_incoming(_vec(F, [0.0] * 16), pre)
            for k in range(2):
                at = b.add(i, I64(16 * k))
                ws = weights(at)
                for n in range(N):
                    acc[n][k].add_incoming(fma(ws, load(b.gep(x, [b.add(b.mul(I64(n), C), at)]), F, 4), acc[n][k]), loop)
            nxt = b.add(i, I64(32))
            i.add_incoming(nxt, loop)
            b.cbranch(b.icmp_signed("<", nxt, C), loop, done)
            b.position_at_end(done)
            for n in range(N):
                v = b.fadd(acc[n][0].incomings[1][0], acc[n][1].incomings[1][0])
                for k in (8, 4, 2, 1):
                    v = b.fadd(*[b.shuffle_vector(v, v, _vec(I32, list(range(z, z + k)))) for z in (0, k)])
                b.store(b.extract_element(v, I32(0)), b.gep(out, [I64(n)]))
            return ctx.get_dummy_value()
        return types.void(w, x, out, types.intp), gen
    return dot


def _product(kind, size):
    _d1, _d2, _d4 = (_kernel(n, kind) for n in (1, 2, 4))
    wide = KIND in ("vnni", "arm")                     # enough registers for four inputs at once

    @njit(parallel=True, **FIXED)
    def product(w, s, x, y):
        """w: address of the weights (R, C). s: a scale for each 128 x 128 of them. x: (n, groups, C);
        the first rows of weights work on the first group, and so on."""
        n, G, C = x.shape
        R = y.shape[1]
        each = R // G
        for blk in prange((R + 31) // 32):
            r0, out = blk * 32, np.empty(4, np.float32)
            z, g = np.empty((n, C), np.float32), r0 // each
            for i in range(n):
                for c in range(C // 128):
                    f = s[r0 // 128, c]
                    for k in range(c * 128, c * 128 + 128):
                        z[i, k] = x[i, g, k] * f
            i = 0
            while i < n:
                k = 4 if wide and n - i >= 4 else 2 if n - i >= 2 else 1
                for r in range(r0, min(R, r0 + 32)):
                    p, q = _u8(w + r * C * size), _at(_ptr(z), i * C)
                    if k == 4:
                        _d4(p, q, _ptr(out), C)
                    elif k == 2:
                        _d2(p, q, _ptr(out), C)
                    else:
                        _d1(p, q, _ptr(out), C)
                    for j in range(k):
                        y[i + j, r] = out[j]
                i += k
    return product


_PRODUCT = {torch.uint8: _product("eighth", 1), DT: _product("half", 2), torch.float32: _product("plain", 4)}


class Matrix:
    """multiply() is F.linear. With groups, parts of the input go to parts of the output."""

    def __init__(self, w, scale=None):
        self.w, self.shape, self.go = w.contiguous(), w.shape, _PRODUCT[w.dtype]
        if w.shape[1] % 128:
            raise ValueError("a matrix of this width is not supported")
        self.s = np.ones(((len(w) + 127) // 128, w.shape[1] // 128), np.float32) if scale is None else power(scale).numpy()

    def multiply(self, x):
        x = x.float().contiguous()
        x = x[:, None] if x.dim() == 2 else x
        y = np.empty((len(x), self.shape[0]), np.float32)
        with CPU:
            self.go(self.w.data_ptr(), self.s, x.numpy(), y)
        return torch.from_numpy(y)


def power(s):
    """Published scales are powers of two: only the exponent is stored."""
    e = s.view(torch.uint8).int() - 127
    return torch.ldexp(torch.ones(e.shape), e)


# ---- experts: 4-bit floating point, a scale for each 32 weights
#      The eight sizes are 0 .5 1 1.5 2 3 4 6. Twice that, plus 12, is a whole number from 0 to 24.
CODE = [12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0]


def _kernel4(N):
    """As q4._kernel64: rows of weights in steps of 64, and every rounding is fixed."""
    @intrinsic
    def dot(typingctx, w, sc, x, xs, xc, out, groups, cols):
        def gen(ctx, b, sig, args):
            w, sc, x, xs, xc, out, G, C = args
            V8f, V32b = ir.VectorType(F, 8), ir.VectorType(I8, 32)

            def load(p):
                return b.load(b.bitcast(p, V32b.as_pointer()), align=1)

            def call(name, ret, *a):
                f = b.module.globals.get(name) or ir.Function(b.module, ir.FunctionType(ret, [x.type for x in a]), name)
                return b.call(f, a)

            def spread(v):
                u = ir.Constant(V8f, ir.Undefined)
                return b.shuffle_vector(b.insert_element(u, v, I32(0)), u, _vec(I32, [0] * 8))

            def decode(n):
                if KIND == "arm":
                    V16b = ir.VectorType(I8, 16)
                    return b.shuffle_vector(*[call("llvm.aarch64.neon.tbl1.v16i8", V16b, _vec(I8, CODE), b.shuffle_vector(n, n, _vec(I32, list(range(k, k + 16))))) for k in (0, 16)],
                                            _vec(I32, list(range(32))))
                if KIND != "any":
                    return call("llvm.x86.avx2.pshuf.b", V32b, _vec(I8, CODE * 2), n)

                def same(v):
                    return _vec(I8, [v] * 32)
                m = b.and_(n, same(7))        # 0 1 2 3 4 5 6 7 -> 0 1 2 3 4 6 8 12
                m = b.add(m, b.select(b.icmp_unsigned(">", m, same(4)), b.sub(m, same(4)), same(0)))
                m = b.select(b.icmp_unsigned(">", m, same(9)), same(12), m)
                return b.select(b.icmp_unsigned(">", n, same(7)), b.sub(same(12), m), b.add(same(12), m))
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
            us = [decode(b.and_(nib, _vec(I8, [15] * 32))), decode(b.lshr(nib, _vec(I8, [4] * 32)))]
            two = b.mul(g, I64(2))
            scale = [b.bitcast(b.shl(b.sub(b.zext(b.load(b.gep(sc, [b.add(two, I64(k))])), I32), I32(1)), I32(23)), F) for k in (0, 1)]
            for n in range(N):
                at = b.gep(x, [b.add(b.mul(I64(n), C), b.mul(g, I64(64)))])
                ts = [b.fmul(b.sitofp(sums32(b, us[k], load(b.gep(at, [I64(32 * k)]))), V8f), spread(scale[k])) for k in (0, 1)]
                i = b.add(b.mul(I64(n), G), g)
                acc[n].add_incoming(call("llvm.fma.v8f32", V8f, b.fadd(*ts), spread(b.load(b.gep(xs, [i]))), acc[n]), loop)
                o = off[n]
                for k in (0, 1):
                    c = b.load(b.gep(xc, [b.add(b.mul(i, I64(2)), I64(k))]))
                    o = call("llvm.fma.f32", F, scale[k], c, o)
                off[n].add_incoming(o, loop)
            nxt = b.add(g, I64(1))
            g.add_incoming(nxt, loop)
            b.cbranch(b.icmp_signed("<", nxt, G), loop, done)
            b.position_at_end(done)
            for n in range(N):
                v = acc[n].incomings[1][0]
                for k in (4, 2, 1):
                    v = b.fadd(*[b.shuffle_vector(v, v, _vec(I32, list(range(z, z + k)))) for z in (0, k)])
                b.store(b.fsub(b.extract_element(v, I32(0)), off[n].incomings[1][0]), b.gep(out, [I64(n)]))
            return ctx.get_dummy_value()
        return types.void(w, sc, x, xs, xc, out, types.intp, types.intp), gen
    return dot


_e1, _e2, _e3, _e4 = (_kernel4(n) for n in (1, 2, 3, 4))


@njit(**FIXED)
def _round(x, xq, xs, xc):
    """Inputs as whole numbers from -127 to 127, a scale for each 64."""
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
            for h in range(2):
                t = 0
                for i in range(h * 32, h * 32 + 32):
                    o[i] = np.int8(np.rint(r[i] * inv))
                    t += o[i]
                xc[n, 2 * g + h] = np.float32(12 * t) * s


@njit(**FIXED)
def _rows(w, sc, r0, r1, xq, xs, xc, y, y0):
    N, C, G, out = xq.shape[0], xq.shape[1], xs.shape[1], np.empty(4, np.float32)
    for n in range(0, N, 4):
        k, x, z, c = min(4, N - n), _at(_ptr(xq), n * C), _at(_ptr(xs), n * G), _at(_ptr(xc), n * G * 2)
        for r in range(r0, r1):
            pw, ps = _u8(w + r * (C // 2)), _u8(sc + r * G * 2)
            if k == 4:
                _e4(pw, ps, x, z, c, _ptr(out), G, C)
            elif k == 3:
                _e3(pw, ps, x, z, c, _ptr(out), G, C)
            elif k == 2:
                _e2(pw, ps, x, z, c, _ptr(out), G, C)
            else:
                _e1(pw, ps, x, z, c, _ptr(out), G, C)
            for i in range(k):
                y[y0 + n + i, r] = out[i]


@njit(parallel=True, **FIXED)
def _experts(addr, off, ff, first, limit, xq, xs, xc, y):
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
                v = min(g[i - a, k], limit)
                h[i, k] = max(-limit, min(limit, h[i, k])) * (v / (np.float32(1) + exp(-v)))
    G = ff // 64
    hq, hs, hc = np.empty((P, ff), np.int8), np.empty((P, G), np.float32), np.empty((P, G * 2), np.float32)
    for i in prange(P):
        _round(h[i:i + 1], hq[i:i + 1], hs[i:i + 1], hc[i:i + 1])
    T2 = (d + BL * 2 - 1) // (BL * 2)
    for t in prange(J * T2):
        j, r = t // T2, (t % T2) * BL * 2
        a, b = first[j], first[j + 1]
        _rows(addr[j] + off[4], addr[j] + off[5], r, min(d, r + BL * 2), hq[a:b], hs[a:b], hc[a:b], y, a)


def parts(d, ff):
    """Where the pieces of one expert are: gate, up, down, each weights then scales; and its size."""
    off, at = [], 0
    for r, c in ((ff, d), (ff, d), (d, ff)):
        off += [at, at + r * c // 2]
        at += r * c // 2 + r * c // B
    return np.array(off, np.int64), at


def experts(addr, x, jobs, cfg):
    """jobs: for each address, which rows of x it works on. Returns their outputs in order."""
    first = np.concatenate([[0], np.cumsum([len(j) for j in jobs])]).astype(np.int64)
    at = np.concatenate(jobs).astype(np.int64)
    y, x = np.empty((first[-1], cfg.d), np.float32), x.float().contiguous().numpy()
    q = np.empty(x.shape, np.int8), np.empty((len(x), cfg.d // 64), np.float32), np.empty((len(x), cfg.d // 32), np.float32)
    _round(x, *q)
    with CPU:
        _experts(np.array(addr, np.int64), parts(cfg.d, cfg.eff)[0], cfg.eff, first, np.float32(cfg.limit), *[v[at] for v in q], y)
    return torch.from_numpy(y)


@njit(parallel=True, **FIXED)
def _swish(g, u):
    for i in prange(len(g)):
        for k in range(g.shape[1]):
            u[i, k] *= g[i, k] / (np.float32(1) + exp(-g[i, k]))


def warm(cfg):
    """Compile now what the first word would have to wait for."""
    for t in _PRODUCT:
        Matrix(torch.zeros(64, 128, dtype=t)).multiply(torch.zeros(7, 128))
    box = np.zeros(parts(cfg.d, cfg.eff)[1], np.uint8)
    experts([box.ctypes.data], torch.zeros(1, cfg.d), [[0]], cfg)
    _swish(np.zeros((1, 64), np.float32), np.zeros((1, 64), np.float32))


# ---- small steps
def ceil2(x):
    """The smallest power of two that is not below x."""
    m, e = torch.frexp(x)
    return torch.ldexp(torch.ones_like(x), torch.where(m == 0.5, e - 1, e))


def eighth(x):
    """Rounded to 8-bit floating point, 64 numbers with one scale, as the model learned it."""
    z = x.unflatten(-1, (-1, 64))
    s = ceil2(z.abs().amax(-1, keepdim=True).clamp(min=1e-4) / 448)
    return ((z / s).clamp(-448, 448).to(torch.float8_e4m3fn).float() * s).flatten(-2)


SIZES = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6])
EDGES = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0])
UP = torch.tensor([False, True, False, True, False, True, False])      # a number just between two goes to the even one


def fourth(x):
    """Rounded to the eight sizes the experts' weights have, 32 numbers with one scale."""
    z = x.unflatten(-1, (-1, 32))
    s = ceil2(z.abs().amax(-1, keepdim=True).clamp(min=6 * 2.0 ** -126) / 6)
    a = z.abs() / s
    i = torch.bucketize(a, EDGES)             # how many edges lie below
    i = i + ((i < 7) & (a == EDGES[i.clamp(max=6)]) & UP[i.clamp(max=6)])
    return (SIZES[i] * z.sign() * s).flatten(-2)


def spin(x):
    """Every number becomes a sum of all, with changing signs (Hadamard)."""
    n, h = x.size(-1), 1
    while h < n:
        a, b = x.unflatten(-1, (-1, 2, h)).unbind(-2)
        x, h = torch.stack([a + b, a - b], -2).flatten(-3), 2 * h
    return x * n ** -0.5


def rms(x, w, eps):
    x = x.float()
    x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    return x if w is None else x * w


def turns(ctx, c, far):
    """Cosine and sine for every place. Layers with summaries count places more slowly."""
    n = c.rope
    base = c.far["theta"] if far else c.theta
    f = 1.0 / (base ** (torch.arange(0, n, 2).float() / n))
    if far:
        def edge(turn):
            return n * math.log(c.far["original_max_position_embeddings"] / (turn * 2 * math.pi)) / (2 * math.log(base))
        lo, hi = max(math.floor(edge(c.far["beta_fast"])), 0), min(math.ceil(edge(c.far["beta_slow"])), n - 1)
        keep = 1 - ((torch.arange(n // 2).float() - lo) / (hi - lo if hi != lo else 0.001)).clamp(0, 1)
        f = f / c.far["factor"] * (1 - keep) + f * keep
    a = torch.outer(torch.arange(ctx), f)
    return a.cos(), a.sin()


def turn(x, cos, sin, back=False):
    """Turn the last numbers of each row, in pairs, by the angle of its place."""
    n = cos.shape[-1] * 2
    rest, (a, b) = x[..., :-n], x[..., -n:].unflatten(-1, (-1, 2)).unbind(-1)
    sin = -sin if back else sin
    return torch.cat([rest, torch.stack([a * cos - b * sin, a * sin + b * cos], -1).flatten(-2)], -1)


def _mixture(x, m, c):
    """(what the next step reads, how much each stream takes of its result, how the streams mix)."""
    n, k = len(x), c.streams
    z = m["fn"].multiply(x.flatten(1)).double() * torch.rsqrt(x.flatten(1).double().pow(2).mean(-1, keepdim=True) + c.eps)
    s, base = m["scale"], m["base"]
    pre = torch.sigmoid(z[:, :k] * s[0] + base[:k]) + c.mix_eps
    post = 2 * torch.sigmoid(z[:, k:2 * k] * s[1] + base[k:2 * k])
    w = (z[:, 2 * k:] * s[2] + base[2 * k:]).view(n, k, k).softmax(-1) + c.mix_eps
    w = w / (w.sum(1, keepdim=True) + c.mix_eps)
    for _ in range(c.rounds - 1):             # rows and columns that all add up to one
        w = w / (w.sum(2, keepdim=True) + c.mix_eps)
        w = w / (w.sum(1, keepdim=True) + c.mix_eps)
    return _blend(x, pre.float()), post.float(), w.float()


def _blend(x, w):
    y = x[:, 0] * w[:, 0, None]
    for k in range(1, x.shape[1]):
        y = y + x[:, k] * w[:, k, None]
    return y


def _add(y, x, post, w):
    return torch.stack([y * post[:, k, None] + _blend(x, w[:, k]) for k in range(x.shape[1])], 1).to(DT).float()


# ---- a layer
def weights(f, i, c):
    """What a layer needs in RAM, besides the chosen experts."""
    def plain(n):
        return f.get(n).float()

    def matrix(n):
        return Matrix(f.get(n + ".weight"), f.get(n + ".scale") if n + ".scale" in f.meta else None)

    def streams(n):
        return dict(fn=Matrix(plain(n + "_fn")), scale=plain(n + "_scale").double(), base=plain(n + "_base").double())

    def summary(n):
        return dict(ape=plain(n + ".ape"), kv=matrix(n + ".wkv"), gate=matrix(n + ".wgate"), norm=plain(n + ".norm.weight"))
    w = dict(n1=plain("attn_norm.weight"), n2=plain("ffn_norm.weight"), h1=streams("hc_attn"), h2=streams("hc_ffn"),
             qn=plain("attn.q_norm.weight"), kn=plain("attn.kv_norm.weight"), sink=plain("attn.attn_sink"),
             router=plain("ffn.gate.weight").double())
    w.update({k: matrix("attn." + n) for k, n in dict(qa="wq_a", qb="wq_b", kv="wkv", oa="wo_a", ob="wo_b").items()})
    w.update({k: matrix("ffn.shared_experts." + n) for k, n in dict(gate="w1", down="w2", up="w3").items()})
    if c.ratios[i]:
        w["sum"] = summary("attn.compressor")
    if c.ratios[i] == 4:
        w["find"] = dict(sum=summary("attn.indexer.compressor"), q=matrix("attn.indexer.wq_b"), w=matrix("attn.indexer.weights_proj"))
    if i < c.tables:
        w["table"] = f.get("ffn.gate.tid2eid").long()
    else:
        w["bias"] = plain("ffn.gate.bias")
    return w


class Memory:
    """The places of one conversation in a layer. A row is kept in two halves, because
    that is the shape in which every model's memory is stored, copied and moved."""

    def __init__(self, kv, base, c):
        self.kv, self.base, self.half, self.d = kv, base, kv.shape[-1], c.d
        self.at = dict(own=(c.d, c.d + c.head), sum=(c.d + c.head, c.d + 2 * c.head),
                       find=(c.d + 2 * c.head, c.d + 2 * c.head + c.shd), read=(0, c.d))

    def _pieces(self, what):
        a, b = self.at[what]
        return [(h, max(a, h * self.half) - h * self.half, min(b, (h + 1) * self.half) - h * self.half)
                for h in (0, 1) if a < (h + 1) * self.half and b > h * self.half]

    def get(self, what, lo, hi, step=1):
        return torch.cat([self.kv[h, 0, self.base + lo:self.base + hi:step, a:b] for h, a, b in self._pieces(what)], -1).float()

    def put(self, what, lo, x, step=1):
        at = 0
        for h, a, b in self._pieces(what):
            self.kv[h, 0, self.base + lo:self.base + lo + len(x) * step:step, a:b] = x[:, at:at + b - a]
            at += b - a


def _summaries(m, x, first, n, ratio, c, far):
    """Summaries of groups first..first + n - 1. x: what the layer read at their words, and,
    if groups are of 4, at the 4 words before them."""
    back = ratio if ratio == 4 and first else 0
    k, g = m["kv"].multiply(x), m["gate"].multiply(x).double()
    k, g = k.unflatten(0, (-1, ratio)), g.unflatten(0, (-1, ratio)) + m["ape"]
    if ratio == 4:                            # each looks at the group before as well
        d = k.shape[-1] // 2
        if not back:                          # nothing stands before the first
            k, g = torch.cat([k[:1] * 0, k]), torch.cat([g[:1] * 0 - math.inf, g])
        k, g = torch.cat([k[:-1, :, :d], k[1:, :, d:]], 1), torch.cat([g[:-1, :, :d], g[1:, :, d:]], 1)
    y = (k.double() * g.softmax(1)).sum(1).float()
    cos, sin = (t[torch.arange(first, first + n) * ratio] for t in far)
    return turn(rms(y, m["norm"], c.eps).to(DT).float(), cos, sin)


def attend(c, i, w, y, mem, at, turned):
    """y: what the words at places at.. read. Returns what their look back gives."""
    n, ratio, (cos, sin) = len(y), c.ratios[i], turned
    co, si = cos[at:at + n], sin[at:at + n]
    small = rms(w["qa"].multiply(y), w["qn"], c.eps)
    q = turn(rms(w["qb"].multiply(small).view(n, c.h, c.head), None, c.eps), co[:, None], si[:, None])
    own = turn(rms(w["kv"].multiply(y), w["kn"], c.eps), co, si)
    mem.put("own", at, torch.cat([eighth(own[:, :-c.rope]), own[:, -c.rope:]], -1))
    find = None
    if ratio:
        mem.put("read", at, y)
        first, last = at // ratio, (at + n) // ratio
        if last > first:                      # some groups are complete now
            x = mem.get("read", max(0, first * ratio - (ratio if ratio == 4 else 0)), last * ratio)
            s = _summaries(w["sum"], x, first, last - first, ratio, c, turned)
            mem.put("sum", first * ratio + ratio - 1, torch.cat([eighth(s[:, :-c.rope]), s[:, -c.rope:]], -1), ratio)
            if ratio == 4:
                mem.put("find", first * ratio + ratio - 1, fourth(spin(_summaries(w["find"]["sum"], x, first, last - first, ratio, c, turned))), ratio)
        if ratio == 4 and last > c.best:      # too many to read them all
            f = w["find"]
            find = (fourth(spin(turn(f["q"].multiply(small).view(n, c.sh, c.shd), co[:, None], si[:, None]))),
                    f["w"].multiply(y), mem.get("find", ratio - 1, last * ratio, ratio))
        sums = mem.get("sum", ratio - 1, last * ratio, ratio) if last else None
    near = mem.get("own", max(0, at - c.window + 1), at + n)
    start, out = max(0, at - c.window + 1), torch.empty(n, c.h, c.head)
    for j in range(n):                        # word by word: company changes nothing
        p = at + j
        K = near[max(0, p - c.window + 1) - start:p + 1 - start]
        if ratio and (have := (p + 1) // ratio):
            S = sums[:have]
            if find and have > c.best:
                fq, fw, fk = find
                S = S[((fq[j] @ fk[:have].T).relu() * fw[j][:, None]).sum(0).topk(c.best).indices.sort().values]
            K = torch.cat([K, S])
        a = q[j] @ K.T * c.head ** -0.5
        a = torch.cat([a, w["sink"][:, None]], 1).softmax(-1)[:, :-1]          # looking at nothing is a choice, too
        out[j] = a @ K
    return w["ob"].multiply(w["oa"].multiply(turn(out, co[:, None], si[:, None], back=True).reshape(n, c.groups, -1)))


def route(y, w, words, c):
    """Which experts each word needs, and how much of each."""
    v = torch.nn.functional.softplus(y.double() @ w["router"].T).sqrt()
    ids = w["table"][words] if "table" in w else (v.float() + w["bias"]).topk(c.pick).indices
    ids = ids.sort(-1).values
    v = v.gather(1, ids)
    return (v / v.sum(-1, keepdim=True) * c.scale).float(), ids


def layer(c, i, w, x, kv, segs, pool, seen, near, far):
    """x: one row a word, all its streams and its number. segs: [(first row, end, place where
    its conversation begins, its place, how many)]."""
    n, ends = len(x), x[:, -DIGITS:].long()
    words = ends[:, 0] + 128 * ends[:, 1] + 128 * 128 * ends[:, 2]
    x = x[:, :-DIGITS].float().view(n, c.streams, c.d)
    y, post, mix = _mixture(x, w["h1"], c)
    y = rms(y, w["n1"], c.eps).to(DT).float()
    turned = far if c.ratios[i] else near
    y = torch.cat([attend(c, i, w, y[r:e], Memory(kv, base, c), p - base, turned) for r, e, base, p, *_ in segs])
    x = _add(y, x, post, mix)
    y, post, mix = _mixture(x, w["h2"], c)
    y = rms(y, w["n2"], c.eps).to(DT).float()
    z = pools.mix(y, None, c, i, pool, seen, route(y, w, words, c))
    g, u = w["gate"].multiply(y), w["up"].multiply(y)
    with CPU:
        _swish(g.numpy(), u.numpy())
    x = _add(z + w["down"].multiply(u), x, post, mix)
    if i + 1 >= c.tables:                     # no later layer asks which word it is, so it is not passed on
        ends = torch.zeros_like(ends)
    return torch.cat([x.flatten(1), ends.float()], 1)


def _last(x, fn, scale, base, norm, c):
    """All streams become one."""
    x = x[:, :-DIGITS].float()
    z = fn.multiply(x).double() * torch.rsqrt(x.double().pow(2).mean(-1, keepdim=True) + c.eps)
    return rms(_blend(x.reshape(len(x), c.streams, c.d), (torch.sigmoid(z * scale + base) + c.mix_eps).float()), norm, c.eps)


class Ends:
    """Table of words, last mixture and output layer. Only the main device has these."""

    def __init__(self, path, cfg, file):
        self.cfg, self.f, self.dt = cfg, file, torch.float32
        self.norm, self.out = file.get("norm.weight").float(), Matrix(file.get("head.weight"))
        self.fn = Matrix(file.get("hc_head_fn").float())
        self.scale, self.base = file.get("hc_head_scale").double(), file.get("hc_head_base").double()
        self.rows, self.card = {}, None

    def embed(self, toks):
        new = [t for t in set(toks) if t not in self.rows]
        if new:
            if len(self.rows) > 20000:
                self.rows, new = {}, list(set(toks))
            self.rows.update(zip(new, self.f.rows("embed.weight", new)))
        t = torch.tensor(toks)
        x = torch.stack([self.rows[t] for t in toks]).repeat(1, self.cfg.streams)
        return torch.cat([x, torch.stack([t % 128, t // 128 % 128, t // 128 // 128], 1).to(DT)], 1)

    @torch.inference_mode()
    def logits(self, x):
        return self.out.multiply(_last(x, self.fn, self.scale, self.base, self.norm, self.cfg))


class Ahead(Guesser):
    """Guesses with the layer that DeepSeek trained for it. That layer gets what the model thought
    at the last word together with the word it chose, and says what follows after that. Its own
    thoughts lead to one more guess, and so on, each less often right than the one before.
    It needs no memory of the conversation: that makes a difference of two in a hundred guesses
    (measured). The layer itself is worked out by one of the computers, see Head._tend."""
    deep, most, per, MOST = True, None, 0.0, 7
    SURE = [0.73, 0.5, 0.29, 0.18]               # how often the 1st, 2nd... guess in a row is right (measured), to begin with

    def __init__(self, ends, path, ask):
        self.ends, self.ask, self.sec, self.states, self.how, self.on = ends, ask, 0.05, {}, {}, False
        f = Weights(os.path.join(path, "guess.safetensors"))
        self.word, self.thought = (Matrix(f.get(k + ".weight"), f.get(k + ".scale")) for k in ("e_proj", "h_proj"))
        self.nw, self.nt, self.norm = (f.get(k + ".weight").float() for k in ("enorm", "hnorm", "norm"))
        self.fn, self.scale, self.base = Matrix(f.get("hc_head_fn").float()), f.get("hc_head_scale").double(), f.get("hc_head_base").double()
        self.out = Q4(ends.f.get("quick.p"), ends.f.get("quick.s"))       # a third of the size, and good enough for a guess
        self.out.multiply(torch.zeros(1, ends.cfg.d))         # compiles it and reads it once

    # what the leader tells it
    def learn(self, i, place, row):
        """What the model itself thought at this place of a conversation."""
        self.states[i] = {**{p: s for p, s in self.states.get(i, {}).items() if p > place}, place: (0, row)}

    def cut(self, i):
        """Its guesses for this conversation were wrong."""
        self.states[i] = {p: s for p, s in self.states.get(i, {}).items() if not s[0]}

    def forget(self, i):
        self.states.pop(i, None)

    def depth(self, i):
        """How many guesses in a row its last one for this conversation was. 0: it was copied from the text."""
        return self.how.get(i, 0)

    def takes(self, n):
        return self.sec * (1 + 0.3 * (n - 1))

    def _way(self, i, n):
        """The places it has to think about before it can say what follows n words: the last one, and
        those before it since the last thought it still has. None if there is no thought to start from."""
        s = self.states.get(i, {})
        if n - 2 in s and s[n - 2][0] < self.MOST:
            return [n - 2]
        sure = [p for p, x in s.items() if not x[0] and p <= n - 2]
        return list(range(max(sure), n - 1)) if sure and n - 1 - max(sure) <= self.MOST else None

    @torch.inference_mode()
    def _think(self, now):
        """One step for each of [(lane, place of a thought, the word after that place)]. Returns its own thoughts."""
        c, n = self.ends.cfg, len(now)
        had = [self.states[i][p] for i, p, _ in now]
        h = torch.stack([row for _, row in had])[:, :-DIGITS].float().reshape(n * c.streams, c.d)
        e = self.ends.embed([t for *_, t in now])[:, :c.d].float()
        x = self.thought.multiply(rms(h, self.nt, c.eps)).view(n, c.streams, c.d) + self.word.multiply(rms(e, self.nw, c.eps))[:, None]
        y = self.ask(torch.cat([x.flatten(1), torch.zeros(n, DIGITS)], 1).to(DT), [[i * (self.MOST + 1) + d, 1] for (i, *_), (d, _) in zip(now, had)])
        if y is None:                         # whoever does it is gone
            return None
        for (i, p, _), (d, _), row in zip(now, had, y):
            self.states[i][p + 1] = d + 1, row
        return y

    def _name(self, thoughts):
        """How likely each word is after these thoughts."""
        return self.out.multiply(_last(thoughts, self.fn, self.scale, self.base, self.norm, self.ends.cfg))

    def timed(self):
        """How long does a guess take? The first ones are slower: things are read and prepared."""
        had, took = self.states.get(0), []
        for _ in range(3):
            self.states[0], t0 = {0: (0, torch.zeros(self.ends.cfg.wide, dtype=DT))}, time.perf_counter()
            if (y := self._think([(0, 0, 1)])) is None:
                break
            self._name(y)
            took.append(time.perf_counter() - t0)
        self.sec = min(took, default=self.sec)
        self.states[0] = had or {}

    def draft(self, asks, tick=None):
        """asks: [(lane, its words, taste)]. Returns a guess for the next word of each, or None."""
        out, todo = [self.echo(t) for _, t, _ in asks], {}
        for j, (i, toks, _) in enumerate(asks):
            self.how[i] = 0
            if out[j] is None and self.on and (way := self._way(i, len(toks))):
                todo[j] = way
        while todo:
            t0, n = time.perf_counter(), len(todo)
            now = [(j, *asks[j], way.pop(0)) for j, way in todo.items()]
            y = self._think([(i, p, toks[p + 1]) for _, i, toks, _, p in now])
            if y is None:
                break
            done = [(r, j, i, toks, taste) for r, (j, i, toks, taste, _) in enumerate(now) if not todo[j]]
            if done:
                rows = self._name(y[[r for r, *_ in done]])
                for (_, j, i, toks, taste), row in zip(done, rows):
                    out[j], self.how[i] = choose(row, taste, len(toks)), self.states[i][len(toks) - 1][0]
                    del todo[j]
                self.sec += 0.2 * ((time.perf_counter() - t0) / (1 + 0.3 * (n - 1)) - self.sec)
        return out


# ---- from the published files to ours
def target(t, L):
    """Which of our files a published piece belongs to, and its name there. L: how many layers the
    model has. The one that guesses is kept like one more of them."""
    if t.startswith("mtp.0."):
        t = t[6:]
        if t.split(".")[0].rsplit("_", 1)[0] not in ("attn", "ffn", "hc_attn", "hc_ffn"):
            return "guess.safetensors", t
        t = f"layers.{L}.{t}"
    if not t.startswith("layers."):
        return "head.safetensors", t
    _, i, rest = t.split(".", 2)
    if ".experts." in rest:
        e = int(rest.split(".")[2])
        return f"experts-{int(i):03d}-{e // pools.STRIPE:02d}.bin", f"{e:04d}.{rest.split('.', 3)[3]}"
    return f"layer-{int(i):03d}.safetensors", rest


def keep(ts):
    """The numbers themselves stay; only their labels are ones that every version of the format has."""
    out = {}
    if "head.weight" in ts:                   # and a small copy of the last table, for guesses
        out["quick.p"], out["quick.s"] = compress(ts["head.weight"].float())
    for k, t in ts.items():
        if k.endswith("tid2eid"):
            if t.max() > 255 or t.min() < 0:
                raise ValueError("more experts than expected")
            t = t.to(torch.uint8)
        out[k] = t.view(torch.uint8) if t.dtype in (torch.float8_e4m3fn, torch.float8_e8m0fnu) else t
    return out


def expert_file(ts):
    """The experts of one stripe, each in one piece: gate, up, down."""
    out = []
    for e in sorted({k.split(".")[0] for k in ts}):
        for k in ("w1", "w3", "w2"):
            w, s = ts[f"{e}.{k}.weight"].contiguous().view(torch.uint8), ts[f"{e}.{k}.scale"].contiguous().view(torch.uint8)
            if s.min() < 1 or s.max() > 253:
                raise ValueError("a scale is out of range")
            v = w.view(len(w), -1, 32)        # 64 weights: the first 32 become the lower halves of 32 bytes
            v = torch.stack([v & 15, v >> 4], -1).flatten(-2)
            out += [(v[..., :32] | v[..., 32:] << 4).numpy().tobytes(), s.numpy().tobytes()]
    return b"".join(out)
