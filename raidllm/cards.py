"""Graphics cards: the same layers, where memory is several times faster.

Writing a word means reading all weights once, so it is the memory that sets the
pace. The memory of a laptop delivers some 40 GB a second, the one on its
graphics card 200 and more. That leaves a tenth of a millisecond for a layer, and
starting a job on a card takes about a hundredth. So it matters how many jobs a layer
is made of: work() below needs 15, where the plain way of writing it takes 55.

The weights stay in 4 bits. PyTorch has the inner loop for that, for NVIDIA cards
from the RTX 30 series on and for Apple's chips. No card is trusted blindly: it
first multiplies small matrices and then works out one real layer, and both have to
agree with the processor. If they do not, or it is slower, the processor does it.

RAIDLLM_GPU=off        do not use it
RAIDLLM_GPU=pretend:4  for tests without one: 4 GB on a card that is really the processor
RAIDLLM_GPU_GB=4       use at most this much of a real one
"""
import os, threading, time
import torch, torch.nn.functional as F

from . import experts, q4

DT = torch.bfloat16
_found, _lock = [], threading.Lock()


def find():
    """The card of this computer, or None."""
    with _lock:
        if not _found:
            try:
                c = _look()
                _found.append(c if c and (c.pretend or c.check()) else None)
            except Exception:                 # drivers fail in many ways, and none of them may stop us
                _found.append(None)
        return _found[0]


def _look():
    want = os.environ.get("RAIDLLM_GPU", "")
    if want == "off":
        return None
    if want.startswith("pretend"):
        return Card("cpu", "pretended card", limit=float(want.partition(":")[2] or 4) * 1e9)
    limit = float(os.environ.get("RAIDLLM_GPU_GB", 0)) * 1e9
    if torch.cuda.is_available():
        return Card("cuda", torch.cuda.get_device_name(0), limit=limit)
    if torch.backends.mps.is_available():
        return Card("mps", "Apple graphics", limit=limit, shared=True)


class Plain:
    """A matrix in full numbers on the card."""

    def __init__(self, w):
        self.w = w

    def multiply(self, x):
        return F.linear(x.to(self.w.dtype), self.w)


class Packed:
    """A 4-bit matrix in the order the card wants it."""

    def __init__(self, card, w, group, info):
        self.kind, self.w, self.group, self.info = card.exact, w, group, info

    def multiply(self, x):
        return torch._weight_int4pack_mm(x.to(self.kind).contiguous(), self.w, self.group, self.info)


class Beside:
    """Matrices that read the same words but cannot be made into one."""

    def __init__(self, ms):
        self.ms = ms

    def multiply(self, x):
        return torch.cat([m.multiply(x.float()) for m in self.ms], -1).to(DT)


class Card:
    """shared: its memory is the memory of the computer."""

    def __init__(self, kind, name, limit=0, shared=False):
        self.dev, self.name, self.limit, self.shared, self.pretend = torch.device(kind), name, limit, shared, kind == "cpu"
        self.exact = torch.float32 if kind == "mps" else DT      # what its inner loop calculates with
        self.flip, self._rate = False, None
        self.joint = True                     # attention for several words in one job; see cuts and trial

    def free(self):
        """Bytes we may use, leaving some for the screen and for calculating."""
        if self.pretend:
            return self.limit
        if self.dev.type == "cuda":
            free, used = torch.cuda.mem_get_info()[0], torch.cuda.memory_reserved()
        else:
            used = torch.mps.driver_allocated_memory()
            free = torch.mps.recommended_max_memory() - used
        if self.limit:
            free = min(free, self.limit - used)
        return max(0, free * 0.92 - 3e8)

    def tidy(self):
        """Give memory nobody uses back to the system."""
        if self.dev.type == "cuda":
            torch.cuda.empty_cache()
        elif self.dev.type == "mps":
            torch.mps.empty_cache()

    def matrix(self, *ms):
        """A matrix of the model, moved to the card; or several with the same input as one."""
        if self.pretend and not all(hasattr(m, "w") for m in ms):
            return Beside(ms)
        if len({type(m) for m in ms}) > 1:
            return Beside([self.matrix(m) for m in ms])
        if isinstance(ms[0], q4.Q4o):
            p, group = torch.cat([torch.from_numpy(m.p) for m in ms]), 64
            s, b = torch.cat([torch.from_numpy(m.sb).view(DT).float().view(len(m.p), -1, 2) for m in ms]).unbind(-1)
            zero = b + 8 * s                  # it counts from -8, the published form from 0
        elif isinstance(ms[0], q4.Q4):
            p, s, group = torch.cat([torch.from_numpy(m.p) for m in ms]), torch.cat([torch.from_numpy(m.s) for m in ms]), 32
            zero = torch.zeros_like(s)
        else:
            return Plain(torch.cat([m.w for m in ms]).to(self.dev, DT))
        rows, cols = len(p), 2 * p.shape[1]
        if rows % 8 or cols % 32:
            return Plain(torch.cat([q4.expand(torch.from_numpy(m.p), torch.from_numpy(m.s)) if group == 32 else
                                    q4.expand64(torch.from_numpy(m.p), torch.from_numpy(m.sb)) for m in ms]).to(self.dev, DT))
        v = p.to(self.dev).view(rows, -1, group // 2)
        v = torch.cat([v & 15, v >> 4], -1).view(rows, -1, 2)    # one number a byte, in the order of the matrix
        a, b = (v[..., 1], v[..., 0]) if self.flip else (v[..., 0], v[..., 1])
        tiles = 8 if cols % 128 == 0 else 4 if cols % 64 == 0 else 2
        w = torch._convert_weight_to_int4pack((a | b << 4).contiguous(), tiles)
        info = torch.stack([s, zero], -1).transpose(0, 1).contiguous().to(self.dev, self.exact)
        return Packed(self, w, group, info)

    def layer(self, w):
        """All of a layer. What reads the same words becomes one matrix."""
        out = {k: v.to(self.dev, self.exact) for k, v in w.items() if isinstance(v, torch.Tensor) and k != "router"}
        if "router" in w:                     # its experts come one by one, see Shelf
            return dict(out, qkv=self.matrix(w["q"], w["k"], w["v"]), o=self.matrix(w["o"]), router=w["router"])
        return dict(out, qkv=self.matrix(w["q"], w["k"], w["v"]), o=self.matrix(w["o"]),
                    gu=self.matrix(w["gate"], w["up"]), down=self.matrix(w["down"]))

    def turns(self, cos, sin, c):
        """The turn that tells a query and a key their place, for all heads side by side.
        The values stand beside them and are turned by nothing."""
        n, half = c.h + c.kvh, c.hd // 2
        t = torch.stack([cos, torch.cat([-sin[:, :half], sin[:, half:]], -1)]).to(self.dev)[:, :, None].expand(2, -1, n, -1)
        rest = torch.tensor([1.0, 0.0], device=self.dev).view(2, 1, 1, 1).expand(2, len(cos), c.kvh, c.hd)
        return torch.cat([t, rest], 2).unbind(0)

    def cuts(self, cuts, ctx, c):
        """The attention jobs for the words of one conversation, see Slice.forward: [(first row,
        last row, how much memory they look at, mask)]. Words that come one by one can share a
        job if each gets the same result as alone. For that all look at memory of the same
        length, in steps of 64, and a mask hides what comes after them."""
        out = []
        for b, f, m, mask in cuts:
            size = min(ctx, -(-m // 64) * 64)
            if mask is not None:
                out.append([b, f, m, mask])
            elif not self.joint:
                out.append([b, f, m, None])
            elif out and isinstance(out[-1][3], list) and out[-1][2] == size:
                out[-1][1] = f
                out[-1][3].append(m)
            else:
                out.append([b, f, size, [m]])
        for x in out:
            if x[3] is not None:
                see = torch.arange(x[2]) < torch.tensor(x[3])[:, None] if isinstance(x[3], list) else x[3]
                x[3] = torch.zeros(see.shape, dtype=DT).masked_fill(~see, float("-inf")).repeat(c.h // c.kvh, 1).to(self.dev)
        return out

    def _short(self, f, *a):
        """f(*a) in the short number format. An NVIDIA card converts while it writes, without another job."""
        if self.dev.type == "cuda":
            return f(*a, out=torch.empty(0, dtype=DT, device=self.dev))
        return f(*a).to(DT)

    def mix(self, c, w, i, y, shelf, pool, seen):
        """One expert layer, see experts.mix. The processor chooses the experts, the card works them
        out. Those that are not on it yet are worked out as if there were no card."""
        n, k, y = len(y), c.pick, y.to(DT)
        near = y.to("cpu")
        v, ids = experts.route(near, w["router"], c)
        if seen is not None:
            seen(i, ids)
        jobs, rows, back = experts.deal(ids)
        have, rest, out, at = [shelf.get(i, e) for e, _ in jobs], [], torch.empty(n * k, c.d, dtype=DT, device=self.dev), 0
        rows, spans = rows.to(self.dev), []
        for (e, r), m in zip(jobs, have):
            spans.append((at, at + len(r)))
            at += len(r)
            if m:
                g, u = m[0].multiply((y if n == 1 else y[rows[slice(*spans[-1])]]).to(self.exact)).chunk(2, -1)
                out[slice(*spans[-1])] = m[1].multiply(F.silu(g) * u).to(DT)
            else:
                rest.append((e, r))
        if rest:
            z, got = pool.work(i, near, rest).to(self.dev), 0
            for (a, b), m in zip(spans, have):
                if not m:
                    out[a:b] = z[got:got + b - a]
                    got += b - a
        return (out[back.to(self.dev)].view(n, k, -1).float() * v.to(self.dev)[..., None]).sum(1).to(self.exact)

    def work(self, c, w, x, turn, kv, parts, mix=None):
        """One layer for the words x, in as few jobs as possible. parts: see Slice.forward.
        mix: works out its experts, if it has any."""
        total, (co, si), one = len(x), turn, (c.hd,)
        y = w["qkv"].multiply(F.rms_norm(x, (c.d,), w["n1"], c.eps)).view(total, c.h + 2 * c.kvh, c.hd)
        if "qn" in w:                         # Qwen3 normalises queries and keys
            q, k, v = y.split([c.h, c.kvh, c.kvh], 1)
            y = torch.cat([F.rms_norm(q.contiguous(), one, w["qn"], c.eps), F.rms_norm(k.contiguous(), one, w["kn"], c.eps), v], 1)
        y = self._short(torch.addcmul, y * co, y.roll(c.hd // 2, -1), si)
        q, new = y[:, :c.h].transpose(0, 1), y[:, c.h:].reshape(total, 2, c.kvh, c.hd).permute(1, 2, 0, 3)
        a, shared = [], c.h // c.kvh
        for r, e, base, p, n, cuts in parts:
            kv[:, :, p:p + n] = new[:, :, r:e]
            K, V = kv[0, :, base:p + n], kv[1, :, base:p + n]
            for b, f, m, mask in cuts:
                if mask is not None:          # heads that share a memory are asked as if they were more words
                    k, v = (kv[j, :, base:base + m][:, None] for j in (0, 1))
                    y = F.scaled_dot_product_attention(q[:, b:f].reshape(c.kvh, 1, -1, c.hd), k, v, attn_mask=mask).view(c.h, f - b, c.hd)
                    a.append(y.transpose(0, 1).reshape(f - b, c.h * c.hd))
                    continue
                k, v, own = K[None, :, :m], V[None, :, :m], shared > 1 and self.dev.type != "mps"
                if shared > 1 and not own:
                    k, v = k.repeat_interleave(shared, 1), v.repeat_interleave(shared, 1)
                y = F.scaled_dot_product_attention(q[None, :, b:f], k, v, enable_gqa=own)[0]
                a.append(y.transpose(0, 1).reshape(f - b, c.h * c.hd))
        x = x + w["o"].multiply(a[0] if len(a) == 1 else torch.cat(a))
        if mix:
            return x + mix(F.rms_norm(x, (c.d,), w["n2"], c.eps))
        g, u = w["gu"].multiply(F.rms_norm(x, (c.d,), w["n2"], c.eps)).chunk(2, -1)
        return x + w["down"].multiply(F.silu(g) * u)

    def check(self):
        """Does it multiply correctly? The order inside a byte is found out here."""
        g = torch.Generator().manual_seed(1)
        x = torch.randn(9, 256, generator=g)
        p = torch.randint(0, 256, (16, 128), dtype=torch.uint8, generator=g)
        s = torch.rand(16, 8, generator=g) + 0.1
        sb = torch.stack([s[:, :4], -7 * s[:, 4:]], -1).to(DT).flatten(1).view(torch.uint16)
        for self.flip in (False, True):
            if all(((self.matrix(m).multiply(x.to(self.dev)).cpu() - want).norm() < 0.03 * want.norm())
                   for m, want in ((q4.Q4(p, s), F.linear(x, q4.expand(p, s))), (q4.Q4o(p, sb), F.linear(x, q4.expand64(p, sb))))):
                return True
        return False

    @property
    def rate(self):
        """Weights a second for a few words at once, as worker.speed() for the processor."""
        if self._rate is None:
            from . import worker
            if self.pretend:
                self._rate = 8 * worker.speed()
                return self._rate
            m = self.matrix(q4.Q4(torch.randint(0, 255, (8192, 2048), dtype=torch.uint8), torch.rand(8192, 128)))
            x = torch.randn(4, 4096)
            self._rate = 8192 * 4096 / middle(lambda: m.multiply(x.to(self.dev)).cpu(), 12)
        return self._rate

    def about(self):
        """What the others may know."""
        return dict(name=self.name, ram=self.free(), rate=self.rate, shared=self.shared)


class Shelf:
    """Experts that are on the card as well. The computer keeps them in its own memory too: from there
    it helps others, and they are still there when the card is not."""

    def __init__(self, card, store, most):
        self.card, self.store, self.most, self.have = card, store, most, {}      # (layer, expert): its matrices, oldest use first

    def get(self, layer, e):
        k, keep = (layer, e), self.store.pinned
        if keep and (layer, e // experts.STRIPE) not in keep:      # only passing through: next time it
            self.have.pop(k, None)            # would come from a processor, which rounds differently
            return None
        if k in self.have:
            self.have[k] = self.have.pop(k)
        elif k in self.store.ram and self.most:
            while len(self.have) >= self.most:
                del self.have[next(iter(self.have))]
            try:
                self.have[k] = self._bring(torch.from_numpy(self.store.get(layer, e)))
            except RuntimeError:              # something else took its memory
                self.most = len(self.have)
                self.card.tidy()
        return self.have.get(k)

    def _bring(self, box):
        c, ms = self.store.cfg, []
        off = q4.parts(c.d, c.eff)[0].tolist()
        for (a, b), (r, n) in zip(zip(off[::2], off[1::2]), ((c.eff, c.d), (c.eff, c.d), (c.d, c.eff))):
            ms.append(q4.Q4o(box[a:b].view(r, n // 2), box[b:b + r * n // q4.W * 4].view(torch.uint16).view(r, -1)))
        return self.card.matrix(*ms[:2]), self.card.matrix(ms[2])

    def drop(self, layers):
        for k in [k for k in self.have if k[0] in layers]:
            del self.have[k]


def _strangers(path):
    """Experts for a test when the real ones have not arrived yet: all the same, and made up."""
    from .model import Config
    c, g = Config(path), torch.Generator().manual_seed(5)
    store = experts.Store(path, c, budget=1 << 60)
    off, size = q4.parts(c.d, c.eff)
    box = torch.randint(0, 256, (size,), dtype=torch.uint8, generator=g)
    for b, n in zip(off[1::2].tolist(), (c.eff * c.d, c.eff * c.d, c.d * c.eff)):
        s = (torch.rand(n // q4.W, generator=g) + 0.5) * 0.004
        box[b:b + n // q4.W * 4] = torch.stack([s, -7.5 * s], -1).to(DT).flatten().view(torch.uint8)
    store.ram = dict.fromkeys(((0, e) for e in range(c.experts)), box.numpy())
    return experts.Local(store)


def middle(f, n=7):
    """Seconds f() takes, measured n times."""
    ts = []
    for _ in range(n):
        t = time.perf_counter()
        f()
        ts.append(time.perf_counter() - t)
    return sorted(ts)[n // 2]


def _alike(m):
    """Does a word get exactly the same result with others in one job as alone? Answers must
    not depend on what was calculated with them, and not every card can promise that."""
    x = torch.randn(16, m.cfg.d, generator=torch.Generator().manual_seed(3)).to(DT)
    return all(torch.equal(m.forward(x[:n], at)[i], m.forward(x[i:i + 1], at + i)[0])
               for at, n in ((8, 2), (40, 16), (55, 16), (501, 5), (900, 16)) for i in range(n))


def trial(path, words=4, mixed=False):
    """Work out a real layer on the card, for so many words at once. Returns (card, seconds for
    a layer, what one more word costs compared to the first), or (None, 0, 0) if the
    processor is the better choice. mixed: its layers are made of experts."""
    from .model import Slice
    card, no = find(), (None, 0, 0)
    if not card:
        return no
    try:
        pool = _strangers(path) if mixed else None
        a, b = Slice(path, 0, 1, 1024, torch.float32, pool=pool), Slice(path, 0, 1, 1024, torch.float32, pool=pool, card=card, fast=1)
        x = torch.randn(8, a.cfg.d, generator=torch.Generator().manual_seed(2)).to(DT)
        y, z = (m.forward(x, 0).float() - x.float() for m in (a, b))
        if not (y - z).norm() < 0.1 * y.norm():
            return no
        card.joint = card.joint and _alike(b)
        slow = middle(lambda: a.forward(x[:words], 8))
        one, sec, eight = (middle(lambda: b.forward(x[:n], 8, [0] * 8)) / 8 for n in (1, words, 8))      # one transfer for several layers, as in real work
        more = min(0.5, max(0.01, (eight / one - 1) / 7))
        if card.pretend:
            sec = slow / 8
        return (card, sec, more) if sec < 0.8 * slow else no
    except RuntimeError:                      # out of memory, or something it cannot do
        return no
    finally:
        card.tidy()
