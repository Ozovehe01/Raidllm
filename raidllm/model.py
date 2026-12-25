"""A slice of a Llama-family model: layers [lo, hi) plus their KV cache.

The cache is one long strip, cut into lanes of ctx places: lane i has the places from
i * ctx on, and each lane holds one conversation. Words of several conversations go
through the layers together, because reading the weights once for all of them is
much faster than once for each; every word still sees only its own lane.

Every KV position carries a tag: the generation number of the chunk that wrote
it. A position is valid only if its tag equals the generation that committed the
token there. That one rule is what makes rollback, replay and failover safe.

Weights are either 4-bit ("q4", computed in float32) or full bfloat16, computed
in bfloat16 or float32, whichever is faster on this device. Values are rounded
to bfloat16 after every layer and before entering the KV cache, so where the
model is cut does not change the result, and KV moves losslessly.
"""
import json, os, threading, time
from itertools import groupby
import torch, torch.nn.functional as F
import numpy as np

from . import experts

DT = torch.bfloat16
BLOCK = 32                                    # long texts are read in blocks that start at multiples of this
KINDS = {"BF16": torch.bfloat16, "F32": torch.float32, "F16": torch.float16, "U8": torch.uint8, "I8": torch.int8,
         "U16": torch.uint16, "U32": torch.uint32, "I64": torch.int64, "F8_E4M3": torch.float8_e4m3fn, "F8_E8M0": torch.float8_e8m0fnu}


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
        self.d, self.L, self.path = c["hidden_size"], c["num_hidden_layers"], path
        self.form, self.wide = "deepseek" if c.get("model_type") == "deepseek_v4" else "plain", self.d     # wide: numbers a word travels as
        if self.form == "deepseek":
            from . import deepseek
            return deepseek.understand(self, c)
        self.ff = c["intermediate_size"]
        self.h, self.kvh = c["num_attention_heads"], c.get("num_key_value_heads", c["num_attention_heads"])
        self.hd = c.get("head_dim") or self.d // self.h
        self.eps, self.theta = c["rms_norm_eps"], c.get("rope_theta", 10000.0)
        self.ahead = 0                        # layers after the last one that only guess
        self.experts, self.pick = c.get("num_experts") or 0, c.get("num_experts_per_tok", 0)
        self.eff, self.norm_pick = c.get("moe_intermediate_size", 0), c.get("norm_topk_prob", False)

    def row(self):
        """Bytes in which a layer remembers one word, on the processor."""
        return 2 * self.kvh * self.hd * (2 if self.form == "deepseek" else 4)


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


def block(at, asked, most):
    """How many words to read next, from place at in a conversation. What was asked is read
    in whole blocks, and what was answered never as one, because it was not written so."""
    if at < asked:
        return min(at // BLOCK * BLOCK + most, asked) - at
    return BLOCK - at % BLOCK - (at % BLOCK == 0)


class Slice:
    """Layers [lo, hi), able to grow or shrink while a conversation is live.
    The first `fast` of them go to the graphics card, if there is one."""

    def __init__(self, path, lo, hi, ctx=2048, dtype=DT, budget=None, pool=None, lanes=1, card=None, fast=0):
        self.cfg, self.ctx, self.dt, self.size = Config(path), ctx, dtype, ctx * lanes
        c = self.cfg
        if c.form == "deepseek":
            from . import deepseek
            self.turns = deepseek.turns(ctx, c, False), deepseek.turns(ctx, c, True)
        else:
            inv = 1.0 / (c.theta ** (torch.arange(0, c.hd, 2).float() / c.hd))
            ang = torch.outer(torch.arange(ctx).float(), inv)
            self.cos, self.sin = torch.cat([ang, ang], -1).cos(), torch.cat([ang, ang], -1).sin()
        self.w, self.kv, self.pool, self.seen, self.shelf = {}, {}, None, None, None
        self.card, self.fast, self.on = card, fast, {}            # on: the card a layer is on, or None
        if c.experts:                         # pool: who works out the experts
            self.pool = pool or experts.Local(experts.Store(path, c, budget))
            if card:
                from .cards import Shelf
                self.shelf = Shelf(card, self.pool.store, fast * c.experts)
        self.tags = torch.full((self.size,), -1, dtype=torch.int32)
        self.load(range(lo, hi))
        self.lo, self.hi = lo, hi

    def load(self, layers):
        """Read weights from this device's own disk copy into RAM."""
        for i in layers:
            if i not in self.w:
                with Weights(layer_file(self.cfg.path, i)) as f:
                    if self.cfg.form == "deepseek":
                        from . import deepseek
                        self.w[i], self.on[i] = deepseek.weights(f, i, self.cfg), None
                        self.pool.load([i])
                        continue
                    w = {k: matrix(f, k, self.dt) for k in ("q", "k", "v", "o") + (() if self.pool else ("gate", "up", "down"))}
                    w.update({k: f.get(k).float() for k in ("n1", "n2", "qn", "kn", "router") if k in f.meta})
                    if "router" in w:         # precise enough that company does not matter
                        w["router"] = w["router"].double()
                self.w[i], self.on[i] = self._place(w)
                if self.pool:
                    self.pool.load([i])

    def _place(self, w):
        if self.card and sum(c is not None for c in self.on.values()) < self.fast:
            try:
                return self.card.layer(w), self.card
            except RuntimeError:              # something else took its memory
                self.card.tidy()
                self.fast = sum(c is not None for c in self.on.values())
        return w, None

    def settle(self):
        """Move layers to the card when others have left it."""
        for i in sorted(self.w) if self.card else ():
            if self.on[i] is None:
                self.w[i], self.on[i] = self._place(self.w[i])
                if self.on[i] is None:
                    break
                if i in self.kv:
                    self.kv[i] = self.kv[i].to(self.card.dev, DT)

    def ensure_kv(self, layers):
        c = self.cfg
        for i in layers:
            if i not in self.kv:
                on = self.on.get(i)
                self.kv[i] = torch.zeros(2, c.kvh, self.size, c.hd, dtype=DT if on or c.form == "deepseek" else self.dt, device=on.dev if on else None)

    def peek(self, layers, p, n):
        """The memory of n words from place p on, as it travels: (layer, 2, heads, n, size)."""
        return torch.cat([torch.stack([self.kv[i][:, :, p:p + n] for i in same]).to("cpu", DT)
                          for _, same in groupby(layers, key=lambda i: self.kv[i].device)])

    def resize(self, size):
        """Room for another number of words. Forgets the ones it had."""
        self.size, self.tags = size, torch.full((size,), -1, dtype=torch.int32)
        self.kv.clear()
        if self.card:
            self.card.tidy()

    def drop(self, layers):
        for i in layers:
            if self.w.pop(i, None) and self.pool:
                self.pool.drop(i)
            self.kv.pop(i, None)
            self.on.pop(i, None)
        if self.card and layers:
            if self.shelf:
                self.shelf.drop(set(layers))
            self.card.tidy()

    @staticmethod
    def _rot(x, cos, sin):
        x = x.float()
        a, b = x.chunk(2, -1)
        return (x * cos + torch.cat([-b, a], -1) * sin).to(DT)

    @torch.inference_mode()
    def forward(self, x, segs, layers=None):
        """x: activations, one row a word. segs: which places they belong to, as
        [(p, n), ...] in the order of the rows, at most one for each lane; or just p.
        Overwrites the KV of a lane from p on."""
        c, total = self.cfg, x.shape[0]
        segs = [(segs, total)] if isinstance(segs, int) else segs
        layers = range(self.lo, self.hi) if layers is None else layers
        self.ensure_kv(layers)
        if c.form == "deepseek":
            from . import deepseek
            parts, r = [], 0
            for p, n in segs:
                parts.append((r, r + n, p // self.ctx * self.ctx, p, n))
                r += n
            for i in layers:
                x = deepseek.layer(c, i, self.w[i], x, self.kv[i], parts, self.pool, self.seen, *self.turns)
            return x.to(DT)
        at, parts, r = [], [], 0
        for p, n in segs:
            base = p // self.ctx * self.ctx
            at += range(p - base, p - base + n)
            cuts, j = [], 0                   # a whole block together, all else word by word: so the
            while j < n:                      # result depends on nothing but the words before it
                at0 = p - base + j
                k = BLOCK if at0 % BLOCK == 0 and j + BLOCK <= n else 1
                cuts.append((r + j, r + j + k, at0 + k, torch.ones(k, at0 + k, dtype=torch.bool).tril(at0) if k > 1 else None))
                j += k
            parts.append((r, r + n, base, p, n, cuts))
            r += n
        here, co, si, on_cpu, dt = 0, self.cos[at], self.sin[at], parts, self.dt
        for i in layers:
            w, card = self.w[i], self.on[i]
            if card is not here:              # from the processor to the card, or back
                here, dev, turn = card, card.dev if card else torch.device("cpu"), card and card.turns(co, si, c)
                x = x.to(dev, card.exact if card else dt)
                parts = [(*q, card.cuts(cuts, self.ctx, c)) for *q, cuts in on_cpu] if card else on_cpu
            if card:
                mix = self.pool and (lambda y: card.mix(c, w, i, y, self.shelf, self.pool, self.seen))
                x = card.work(c, w, x, turn, self.kv[i], parts, mix).to(DT).to(card.exact)
                continue
            y = rms(x, w["n1"], c.eps)
            q = w["q"].multiply(y).view(total, c.h, c.hd)
            k = w["k"].multiply(y).view(total, c.kvh, c.hd)
            v = w["v"].multiply(y).view(total, c.kvh, c.hd).transpose(0, 1)
            if "qn" in w:                     # Qwen3 normalises queries and keys
                q, k = rms(q, w["qn"], c.eps), rms(k, w["kn"], c.eps)
            q, k, v = self._rot(q.transpose(0, 1), co, si).to(dt), self._rot(k.transpose(0, 1), co, si), v.to(DT)
            kv, a = self.kv[i], []
            for r, e, base, p, n, cuts in parts:
                kv[0, :, p:p + n], kv[1, :, p:p + n] = k[:, r:e], v[:, r:e]
                K, V = kv[0, :, base:p + n], kv[1, :, base:p + n]
                if c.kvh != c.h:
                    K, V = K.repeat_interleave(c.h // c.kvh, 0), V.repeat_interleave(c.h // c.kvh, 0)
                a += [F.scaled_dot_product_attention(q[None, :, b:f], K[None, :, :m], V[None, :, :m], attn_mask=mask)[0]
                      for b, f, m, mask in cuts]
            x = x + w["o"].multiply(torch.cat(a, 1).transpose(0, 1).reshape(total, c.h * c.hd))
            y = rms(x, w["n2"], c.eps)
            if self.pool:
                x = x + experts.mix(y, w["router"], c, i, self.pool, self.seen)
            else:
                x = x + w["down"].multiply(F.silu(w["gate"].multiply(y)) * w["up"].multiply(y))
            x = x.to(DT).to(dt)
        return x.to("cpu", DT)


def is_q4(path):
    with Weights(layer_file(path, 0)) as f:
        return "q.p" in f.meta


def dense_ram(cfg, ctx):
    """Bytes one layer of an expert model needs without its experts."""
    return max(os.path.getsize(layer_file(cfg.path, i)) for i in range(cfg.L)) + cfg.row() * ctx


def best_dtype(path):
    """Time one real layer. Returns (dtype, seconds for four words, what one more word
    costs compared to the first)."""
    out = []
    for dt in (torch.float32,) if is_q4(path) else (DT, torch.float32):
        m = Slice(path, 0, 1, 64, dt)
        x = torch.randn(8, m.cfg.d).to(DT)
        m.forward(x, 0)

        def sec(n):
            ts = []
            for _ in range(7):
                t = time.perf_counter()
                m.forward(x[:n], 8)
                ts.append(time.perf_counter() - t)
                if sum(ts) > 1.5:
                    break
            return sorted(ts)[len(ts) // 2]
        out.append((sec(4), dt, min(0.6, max(0.05, (sec(8) / sec(1) - 1) / 7))))
    sec, dt, each = min(out, key=lambda z: z[0])
    return dt, sec, each


def ends(path, card=None):
    cfg = Config(path)
    if cfg.form == "deepseek":
        from . import deepseek
        return deepseek.Ends(path, cfg, Weights(os.path.join(path, "head.safetensors")))
    return Ends(path, card=card)


def ahead(ends, path, ask):
    """Whoever guesses if the model brought a layer for that. ask: works that layer out."""
    from . import deepseek
    return deepseek.Ahead(ends, path, ask)


class Ends:
    """Embedding, final norm and output layer. Only the main device has these."""

    def __init__(self, path, dtype=None, card=None):
        self.cfg, self.dt = Config(path), dtype or (torch.float32 if is_q4(path) else best_dtype(path)[0])
        self.f = Weights(os.path.join(path, "head.safetensors"))
        self.norm = self.f.get("norm").float()
        self.out = matrix(self.f, "out" if "out.p" in self.f.meta or "out" in self.f.meta else "embed", self.dt)
        self.rows, self.card = {}, card
        if card:
            self.out, self.norm = card.matrix(self.out), self.norm.to(card.dev)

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
        if self.card:
            return self.out.multiply(rms(x.to(self.card.dev), self.norm, self.cfg.eps)).cpu().float()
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


class Guesser:
    """What the leader tells whoever guesses. reads: it reads the text itself, a piece at a time.
    deep: the further ahead, the less often it is right, so it starts from what the model thought."""
    reads = deep = False
    on, SURE = True, []

    def behind(self, i, toks):
        return 0

    def learn(self, i, place, row):
        pass

    def cut(self, i):
        pass

    def forget(self, i):
        pass

    def depth(self, i):
        return 0

    @staticmethod
    def echo(toks, n=8):
        """What followed when the last n words stood in this text before, or None. Whoever copies,
        to correct a letter or change a program, goes on like that nearly always, and finding it
        takes no time. After fewer words in common the small model guesses better (measured)."""
        key = toks[-n:]
        for j in range(len(toks) - 1, n - 1, -1):
            if toks[j - 1] == key[-1] and toks[j - n:j] == key:
                return toks[j]


class Drafter(Guesser):
    """Small whole model that guesses the next words, for several conversations at once.
    They share its memory: each has a window of it, and when one is full it goes on
    with the second half of the text. For a guess that is enough."""
    reads = True

    def __init__(self, path, ctx=2048, card=None):
        self.ends = Ends(path, card=card)
        self.s = Slice(path, 0, self.ends.cfg.L, ctx, self.ends.dt, card=card, fast=self.ends.cfg.L if card else 0)
        self.size, self.sec, self.whole = ctx, 0.0, None
        self.per, self.most = 0.0, None       # seconds to read a word of a text; how many are worth reading
        self.seats(1)
        if self.ends.dt == torch.float32 and is_q4(path):
            from . import whole
            if whole.Whole.fits(self.s, self.ends):
                t = threading.Thread(target=self._hurry, args=(whole,), daemon=True)
                t.start()
                t.join(1)                     # long enough if it was compiled before

    def _hurry(self, whole):
        """From now on calculate a guess in one go."""
        whole.prepare()
        self.whole, self.sec = whole.Whole(self.s, self.ends), 0.0          # what a guess takes is measured anew

    def timed(self):
        """How long does a guess take?"""
        for _ in range(4):
            self.draft([(0, [1, 2, 3], None)])
        return self

    def seats(self, n):
        """Divide the memory into n windows. Forgets what was in them."""
        self.n, self.s.ctx = n, self.size // n
        self.fed = [(0, [])] * n              # for each: where in the text its window starts, and the words in it

    def behind(self, i, toks):
        """How many words of this conversation it has not read yet."""
        o, fed = self.fed[i] if i < self.n else (0, [])
        return len(toks) - o - len(fed) if fed == toks[o:o + len(fed)] else len(toks)

    def takes(self, n):
        """Seconds to guess a word for each of n conversations."""
        return self.sec * (1 + 0.3 * (n - 1))

    def _new(self, i, toks):
        """What this window has to read before it can guess what follows toks: (from which place on, words)."""
        room, (o, fed) = self.s.ctx, self.fed[i]
        same = len(fed)
        if fed != toks[o:o + same]:
            same = next((k for k, (a, b) in enumerate(zip(fed, toks[o:])) if a != b), min(same, len(toks) - o))
        if len(toks) - o > room - 16 or same <= 0 and o:
            o, same = max(0, len(toks) - room // 2) if len(toks) > room - 16 else 0, 0
        same = min(same, len(toks) - o - 1)
        if self.most is not None and len(toks) - o - same > max(16, self.most):      # the end of it is enough
            o, same = len(toks) - max(16, self.most), 0
        self.fed[i] = o, fed[:same] if same else []
        return same, toks[o + same:]

    def draft(self, asks, tick=lambda: None):
        """asks: [(lane, its words, taste)]. Returns a guess for the next word of each,
        or None for those whose text is still being read."""
        if len(asks) > self.n or any(i >= self.n for i, _, _ in asks):
            self.seats(max(i for i, _, _ in asks) + 1)
        elif self.n > 1 and len(asks) == 1 and len(asks[0][1]) > self.s.ctx - 16 and asks[0][0] == 0:
            self.seats(1)                     # alone again: all of it
        out, now = {i: None for i, _, _ in asks}, []
        for i, toks, taste in asks:
            out[i] = self.echo(toks)
            if out[i] is not None:
                continue
            pos, new = self._new(i, toks)
            size = 128 if self.ends.card else 16
            while len(new) > size:            # a long text, in short pieces: results may be waiting for us
                t0, x, segs = time.perf_counter(), self.ends.embed(new[:size]), [(i * self.s.ctx + pos, size)]
                self.whole(x, segs, []) if self.whole else self.s.forward(x, segs)
                per = (time.perf_counter() - t0) / size
                self.per += (per - self.per) * (0.2 if self.per else 1)
                self.fed[i][1].extend(new[:size])
                pos, new = pos + size, new[size:]
                if tick():
                    break
            else:
                now.append((i, pos, new, taste, len(toks)))
        if now:
            t0 = time.perf_counter()
            x, segs = self.ends.embed([t for _, _, new, _, _ in now for t in new]), [(i * self.s.ctx + pos, len(new)) for i, pos, new, _, _ in now]
            last, r = [], -1
            for i, _, new, _, _ in now:
                self.fed[i][1].extend(new)
                r += len(new)
                last.append(r)
            for (i, _, _, taste, n), row in zip(now, self.whole(x, segs, last) if self.whole and len(x) <= 16 else self.ends.logits(self.s.forward(x, segs)[last])):
                out[i] = choose(row, taste, n)
            if all(len(new) == 1 for _, _, new, _, _ in now):
                sec = (time.perf_counter() - t0) / (1 + 0.3 * (len(now) - 1))
                self.sec += (sec - self.sec) * (0.2 if self.sec else 1)
        return [out[i] for i, _, _ in asks]


class Copier(Guesser):
    """For models without a small relative that knows the same words: its only guesses are
    those that echo finds in the conversation. They cost nothing."""
    sec = per = 0.0
    most = None

    def takes(self, n):
        return 0.0

    def draft(self, asks, tick=None):
        return [self.echo(toks) for _, toks, _ in asks]


def valid_prefix(tags, commit):
    """How many leading positions were written by the generation that committed."""
    n = len(commit)
    bad = (tags[:n] != commit).nonzero()
    return int(bad[0]) if len(bad) else n
