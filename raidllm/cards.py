"""Graphics cards: the same layers, where memory is several times faster.

Writing a word means reading all weights once, so it is the memory that sets the
pace. The memory of a laptop delivers some 40 GB a second, the one on its
graphics card 200 and more.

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
        return F.linear(x.to(self.w.dtype), self.w).float()


class Packed:
    """A 4-bit matrix in the order the card wants it."""

    def __init__(self, card, w, group, info):
        self.kind, self.w, self.group, self.info = card.exact, w, group, info

    def multiply(self, x):
        return torch._weight_int4pack_mm(x.to(self.kind).contiguous(), self.w, self.group, self.info).float()


class Card:
    """shared: its memory is the memory of the computer."""

    def __init__(self, kind, name, limit=0, shared=False):
        self.dev, self.name, self.limit, self.shared, self.pretend = torch.device(kind), name, limit, shared, kind == "cpu"
        self.exact = torch.float32 if kind == "mps" else DT      # what its inner loop calculates with
        self.flip, self._rate = False, None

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

    def matrix(self, m):
        """A matrix of the model, moved to the card."""
        from . import q4
        if self.pretend and not hasattr(m, "w"):
            return m
        if isinstance(m, q4.Q4o):
            p, group = torch.from_numpy(m.p), 64
            s, b = torch.from_numpy(m.sb).view(DT).float().view(len(p), -1, 2).unbind(-1)
            zero = b + 8 * s                  # it counts from -8, the published form from 0
        elif isinstance(m, q4.Q4):
            p, s, group = torch.from_numpy(m.p), torch.from_numpy(m.s), 32
            zero = torch.zeros_like(s)
        else:
            return Plain(m.w.to(self.dev, DT))
        rows, cols = len(p), 2 * p.shape[1]
        if rows % 8 or cols % 32:
            return Plain((q4.expand(p, s) if group == 32 else q4.expand64(p, torch.from_numpy(m.sb))).to(self.dev, DT))
        v = p.to(self.dev).view(rows, -1, group // 2)
        v = torch.cat([v & 15, v >> 4], -1).view(rows, -1, 2)    # one number a byte, in the order of the matrix
        a, b = (v[..., 1], v[..., 0]) if self.flip else (v[..., 0], v[..., 1])
        tiles = 8 if cols % 128 == 0 else 4 if cols % 64 == 0 else 2
        w = torch._convert_weight_to_int4pack((a | b << 4).contiguous(), tiles)
        info = torch.stack([s, zero], -1).transpose(0, 1).contiguous().to(self.dev, self.exact)
        return Packed(self, w, group, info)

    def layer(self, w):
        """All of a layer."""
        return {k: v.to(self.dev) if isinstance(v, torch.Tensor) else self.matrix(v) for k, v in w.items()}

    def check(self):
        """Does it multiply correctly? The order inside a byte is found out here."""
        from . import q4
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
            from . import q4, worker
            if self.pretend:
                self._rate = 8 * worker.speed()
                return self._rate
            m = self.matrix(q4.Q4(torch.randint(0, 255, (8192, 2048), dtype=torch.uint8), torch.rand(8192, 128)))
            x, ts = torch.randn(4, 4096), []
            for _ in range(12):
                t = time.perf_counter()
                m.multiply(x.to(self.dev)).cpu()
                ts.append(time.perf_counter() - t)
            self._rate = 8192 * 4096 / sorted(ts)[5]
        return self._rate

    def about(self):
        """What the others may know."""
        return dict(name=self.name, ram=self.free(), rate=self.rate, shared=self.shared)


def trial(path, slow):
    """Work out a real layer on the card. slow: seconds the processor needs for one.
    Returns (card, seconds for a layer), or (None, 0) if the processor is the better choice."""
    from .model import Slice
    card = find()
    if not card:
        return None, 0
    try:
        a, b = Slice(path, 0, 1, 64, torch.float32), Slice(path, 0, 1, 64, torch.float32, card=card, fast=1)
        x = torch.randn(8, a.cfg.d, generator=torch.Generator().manual_seed(2)).to(DT)
        y, z = (m.forward(x, 0).float() - x.float() for m in (a, b))
        if not (y - z).norm() < 0.1 * y.norm():
            return None, 0
        ts = []
        for _ in range(7):
            t = time.perf_counter()
            b.forward(x[:4], 8, [0] * 8)      # one transfer for several layers, as in real work
            ts.append((time.perf_counter() - t) / 8)
        sec = sorted(ts)[3]
        if card.pretend:
            sec = slow / 8
        return (card, sec) if sec < 0.8 * slow else (None, 0)
    except RuntimeError:                      # out of memory, or something it cannot do
        return None, 0
    finally:
        card.tidy()
