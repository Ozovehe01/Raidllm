"""A slice of a Llama-family model: layers [lo, hi) plus their KV cache.

Every KV position carries a tag: the generation number of the chunk that wrote
it. A position is valid only if its tag equals the generation that committed the
token there. That one rule is what makes rollback, replay and failover safe.

Weights are either 4-bit ("q4", computed in float32) or full bfloat16, computed
in bfloat16 or float32, whichever is faster on this device. Values are rounded
to bfloat16 after every layer and before entering the KV cache, so where the
model is cut does not change the result, and KV moves losslessly.
"""
import json, os, time
import torch, torch.nn.functional as F
import numpy as np

from . import experts

DT = torch.bfloat16
FEW = 16                                      # up to so many words at once are guesses, not reading
KINDS = {"BF16": torch.bfloat16, "F32": torch.float32, "F16": torch.float16, "U8": torch.uint8,
         "U16": torch.uint16, "U32": torch.uint32}


class Weights:
    """Reads whole tensors with large sequential reads. Memory-mapping faults in
    small pages, which is far slower on a cold disk, and recovery is cold."""

    def __init__(self, file):
        self.f = open(file, "rb", buffering=0)
        n = int.from_bytes(self.f.read(8), "little")
        self.meta, self.base = json.loads(self.f.read(n)), 8 + n
        self.meta.pop("__metadata__", None)

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.f.close()

    def _read(self, at, n):
        buf = np.empty(n, dtype=np.uint8)
        view, got = memoryview(buf), 0
        self.f.seek(self.base + at)
        while got < n:
            r = self.f.readinto(view[got:])
            if not r:
                raise EOFError("weights file is cut short")
            got += r
        return torch.from_numpy(buf)

    def get(self, name):
        m = self.meta[name]
        a, b = m["data_offsets"]
        return self._read(a, b - a).view(KINDS[m["dtype"]]).view(*m["shape"])

    def rows(self, name, idx):
        """Selected rows only, so a huge embedding table never enters RAM."""
        m = self.meta[name]
        w = m["shape"][1] * (1 if m["dtype"] == "U8" else 2)
        return torch.stack([self._read(m["data_offsets"][0] + i * w, w) for i in idx]).view(KINDS[m["dtype"]])


class Config:
    def __init__(self, path):
        c = json.load(open(os.path.join(path, "config.json")))
        self.d, self.L, self.ff = c["hidden_size"], c["num_hidden_layers"], c["intermediate_size"]
        self.h, self.kvh = c["num_attention_heads"], c.get("num_key_value_heads", c["num_attention_heads"])
        self.hd = c.get("head_dim") or self.d // self.h
        self.eps, self.theta = c["rms_norm_eps"], c.get("rope_theta", 10000.0)
        self.experts, self.pick = c.get("num_experts") or 0, c.get("num_experts_per_tok", 0)
        self.eff, self.norm_pick = c.get("moe_intermediate_size", 0), c.get("norm_topk_prob", False)
        self.path = path


def layer_file(path, i):
    return os.path.join(path, f"layer-{i:03d}.safetensors")


def rms(x, w, eps):
    y = x.float()
    y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + eps)
    return (y * w).to(x.dtype)


class Full:
    def __init__(self, w):
        self.w = w

    def multiply(self, x):
        return F.linear(x, self.w)


def matrix(f, name, dt):
    if name + ".sb" in f.meta:
        from .q4 import Q4o
        return Q4o(f.get(name + ".p"), f.get(name + ".sb"))
    if name + ".p" in f.meta:
        from .q4 import Q4
        return Q4(f.get(name + ".p"), f.get(name + ".s"))
    return Full(f.get(name).to(dt))


class Slice:
    """Layers [lo, hi), able to grow or shrink while a conversation is live."""

    def __init__(self, path, lo, hi, ctx=2048, dtype=DT, budget=None, pool=None):
        self.cfg, self.ctx, self.dt = Config(path), ctx, dtype
        c = self.cfg
        inv = 1.0 / (c.theta ** (torch.arange(0, c.hd, 2).float() / c.hd))
        ang = torch.outer(torch.arange(ctx).float(), inv)
        self.cos, self.sin = torch.cat([ang, ang], -1).cos(), torch.cat([ang, ang], -1).sin()
        self.w, self.kv, self.pool, self.seen = {}, {}, None, None
        if c.experts:                         # pool: who works out the experts
            self.pool = pool or experts.Local(experts.Store(path, c, budget))
        self.tags = torch.full((ctx,), -1, dtype=torch.int32)
        self.load(range(lo, hi))
        self.lo, self.hi = lo, hi

    def load(self, layers):
        """Read weights from this device's own disk copy into RAM."""
        for i in layers:
            if i not in self.w:
                with Weights(layer_file(self.cfg.path, i)) as f:
                    w = {k: matrix(f, k, self.dt) for k in ("q", "k", "v", "o") + (() if self.pool else ("gate", "up", "down"))}
                    w.update({k: f.get(k).float() for k in ("n1", "n2", "qn", "kn", "router") if k in f.meta})
                    if "router" in w:         # precise enough that company does not matter
                        w["router"] = w["router"].double()
                    self.w[i] = w
                if self.pool:
                    self.pool.load([i])

    def ensure_kv(self, layers):
        c = self.cfg
        for i in layers:
            if i not in self.kv:
                self.kv[i] = torch.zeros(2, c.kvh, self.ctx, c.hd, dtype=self.dt)

    def drop(self, layers):
        for i in layers:
            if self.w.pop(i, None) and self.pool:
                self.pool.drop(i)
            self.kv.pop(i, None)

    def _rot(self, x, p, n):
        cos, sin = self.cos[p:p + n], self.sin[p:p + n]
        x = x.float()
        a, b = x.chunk(2, -1)
        return (x * cos + torch.cat([-b, a], -1) * sin).to(DT).to(self.dt)

    @torch.inference_mode()
    def forward(self, x, p, layers=None):
        """x: (n, d) activations for positions p..p+n. Overwrites KV from p on."""
        c, n = self.cfg, x.shape[0]
        layers = range(self.lo, self.hi) if layers is None else layers
        self.ensure_kv(layers)
        x = x.to(self.dt)
        mask, alone = None, n <= FEW
        if not alone:
            mask = torch.ones(n, p + n, dtype=torch.bool).tril(p)
        for i in layers:
            w = self.w[i]
            y = rms(x, w["n1"], c.eps)
            q = w["q"].multiply(y).view(n, c.h, c.hd)
            k = w["k"].multiply(y).view(n, c.kvh, c.hd)
            v = w["v"].multiply(y).view(n, c.kvh, c.hd).transpose(0, 1)
            if "qn" in w:                     # Qwen3 normalises queries and keys
                q, k = rms(q, w["qn"], c.eps), rms(k, w["kn"], c.eps)
            q, k = q.transpose(0, 1), k.transpose(0, 1)
            kv = self.kv[i]
            kv[0, :, p:p + n] = self._rot(k, p, n)
            kv[1, :, p:p + n] = v.to(DT)
            K, V = kv[0, :, :p + n], kv[1, :, :p + n]
            if c.kvh != c.h:
                r = c.h // c.kvh
                K, V = K.repeat_interleave(r, 0), V.repeat_interleave(r, 0)
            q = self._rot(q, p, n)
            if alone:                         # word by word: guessing ahead cannot change even the last bit
                a = torch.cat([F.scaled_dot_product_attention(q[None, :, j:j + 1], K[None, :, :p + j + 1], V[None, :, :p + j + 1])[0]
                               for j in range(n)], 1)
            else:
                a = F.scaled_dot_product_attention(q[None], K[None], V[None], attn_mask=mask)[0]
            x = x + w["o"].multiply(a.transpose(0, 1).reshape(n, c.h * c.hd))
            y = rms(x, w["n2"], c.eps)
            if self.pool:
                x = x + experts.mix(y, w["router"], c, i, self.pool, self.seen)
            else:
                x = x + w["down"].multiply(F.silu(w["gate"].multiply(y)) * w["up"].multiply(y))
            x = x.to(DT).to(self.dt)
        return x.to(DT)


def is_q4(path):
    with Weights(layer_file(path, 0)) as f:
        return "q.p" in f.meta


def dense_ram(cfg, ctx):
    """Bytes one layer of an expert model needs without its experts."""
    return os.path.getsize(layer_file(cfg.path, 0)) + 2 * cfg.kvh * cfg.hd * ctx * 4


def best_dtype(path):
    """Time one real layer. Returns (dtype, seconds per layer for a 4-token chunk)."""
    out = []
    for dt in (torch.float32,) if is_q4(path) else (DT, torch.float32):
        m = Slice(path, 0, 1, 64, dt)
        x = torch.randn(4, m.cfg.d).to(DT)
        m.forward(x, 0)
        ts = []
        for _ in range(7):
            t = time.perf_counter()
            m.forward(x, 4)
            ts.append(time.perf_counter() - t)
            if sum(ts) > 1.5:
                break
        out.append((sorted(ts)[len(ts) // 2], dt))
    out.sort(key=lambda z: z[0])
    return out[0][1], out[0][0]


class Ends:
    """Embedding, final norm and output layer. Only the main device has these."""

    def __init__(self, path, dtype=None):
        self.cfg, self.dt = Config(path), dtype or (torch.float32 if is_q4(path) else best_dtype(path)[0])
        self.f = Weights(os.path.join(path, "head.safetensors"))
        self.norm = self.f.get("norm").float()
        self.out = matrix(self.f, "out" if "out.p" in self.f.meta or "out" in self.f.meta else "embed", self.dt)
        self.rows = {}

    def embed(self, toks):
        new = [t for t in set(toks) if t not in self.rows]
        if new:
            if len(self.rows) > 20000:
                self.rows, new = {}, list(set(toks))
            self.rows.update(zip(new, self._table(new)))
        return torch.stack([self.rows[t] for t in toks]).to(DT)

    def _table(self, idx):
        if "embed" in self.f.meta:
            return self.f.rows("embed", idx)
        from .q4 import expand64
        return expand64(self.f.rows("embed.p", idx), self.f.rows("embed.sb", idx))

    @torch.inference_mode()
    def logits(self, x):
        return self.out.multiply(rms(x, self.norm, self.cfg.eps).to(self.dt)).float()


def choose(logits, taste, pos):
    """The next word for one row of logits. taste: (temperature, seed), or None for
    always the likeliest. The dice for position pos depend only on the seed, so the
    small and the big model, and a computer that takes over, all roll the same."""
    if not taste or not taste[0]:
        return int(logits.argmax())
    temp, seed = taste
    v, ids = (logits / temp).topk(min(40, len(logits)))
    p = v.softmax(-1)
    v, ids = v[(keep := p.cumsum(-1) - p < 0.9)], ids[keep]
    dice = torch.rand(len(logits), generator=torch.Generator().manual_seed(seed * 1000003 + pos))[ids]
    return int(ids[(v - (-dice.clamp(1e-12).log()).log()).argmax()])


class Drafter:
    """Small whole model. Feeds itself only what changed since its last call."""

    def __init__(self, path, ctx=2048):
        self.ends = Ends(path)
        self.s = Slice(path, 0, self.ends.cfg.L, ctx, self.ends.dt)
        self.fed = []

    def draft(self, toks, m, taste=None, tick=lambda: None):
        """Continue `toks` by m tokens."""
        common = 0
        for a, b in zip(self.fed, toks):
            if a != b:
                break
            common += 1
        common = min(common, len(toks) - 1)
        new, out = toks[common:], []
        pos = common
        self.fed = self.fed[:common]
        while len(new) > 128:                 # a long text, in pieces so that we can be interrupted
            self.s.forward(self.ends.embed(new[:128]), pos)
            self.fed, pos, new = self.fed + new[:128], pos + 128, new[128:]
            if tick():
                return []
        for _ in range(m):
            x = self.s.forward(self.ends.embed(new), pos)
            self.fed += new
            pos += len(new)
            t = choose(self.ends.logits(x[-1:])[0], taste, pos)
            out.append(t)
            new = [t]
        return out


def valid_prefix(tags, commit):
    """How many leading positions were written by the generation that committed."""
    n = len(commit)
    bad = (tags[:n] != commit).nonzero()
    return int(bad[0]) if len(bad) else n
