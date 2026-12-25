"""Every processor has its own fast instructions. Do all kinds round the same way? That is what lets any computer
work out any expert. Prints a number that has to be the same everywhere; with "all", also compares with the plain form here.
usage: python tests/kinds.py [all | speed]"""
import hashlib, os, subprocess, sys, time, types
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch
from raidllm import deepseek, q4

SAME = "44b3dcd14b2fb354"
g = np.random.default_rng(7); d, ff, h = 1024, 512, hashlib.sha256()
num = lambda *s: torch.from_numpy(g.standard_normal(s).astype(np.float32))
x = num(7, d); jobs = [[0, 3, 4, 6], [1, 2, 5, 0, 6], [2]]
seen = []


def short(y):
    b = y.float().contiguous().numpy().tobytes(); h.update(b); seen.append(hashlib.sha256(b).hexdigest()[:6])



boxes = []
for _ in jobs:                                # as Qwen3 is published
    off, size = q4.parts(d, ff); box = g.integers(0, 256, size, np.uint8)
    for b, n in zip(off[1::2], (ff * d, ff * d, d * ff)):
        s = torch.from_numpy(g.random(n // 64).astype(np.float32) * .01 + .01)
        box[b:b + n // 16] = torch.stack([s, -7.5 * s], -1).to(torch.bfloat16).flatten().view(torch.uint8).numpy()
    boxes.append(box)
a = q4.experts([b.ctypes.data for b in boxes], x, jobs, d, ff); short(a)
c = types.SimpleNamespace(d=d, eff=ff, limit=10.0); boxes = []
for _ in jobs:                                # as DeepSeek V4 is published
    off, size = deepseek.parts(d, ff); box = g.integers(0, 256, size, np.uint8)
    for b, n in zip(off[1::2], (ff * d, ff * d, d * ff)): box[b:b + n // 32] = g.integers(118, 122, n // 32, np.uint8)
    boxes.append(box)
b = deepseek.experts([b.ctypes.data for b in boxes], x, jobs, c); short(b)
v = num(1, 4096) * 6; w = torch.ones(1, 4096); deepseek._swish(v.numpy(), w.numpy()); short(w)
assert torch.allclose(w, v * v.double().neg().exp().add(1).reciprocal().float(), rtol=1e-6, atol=1e-30), "exp"
m = q4.Q4(*q4.compress(num(64, 256))); y = num(5, 256); y = m.multiply(y) - torch.nn.functional.linear(y, q4.expand(torch.from_numpy(m.p), torch.from_numpy(m.s))); assert y.abs().max() < 2, y.abs().max()
mine = h.hexdigest()[:16]; print(f"{q4.KIND}: {mine} ({' '.join(seen)})", "finite" if a.isfinite().all() and b.isfinite().all() else "NOT FINITE")
if "speed" in sys.argv:
    D, E = 2048, 768; box = np.zeros(q4.parts(D, E)[1], np.uint8); z = torch.randn(4, D); f = lambda: q4.experts([box.ctypes.data] * 32, z, [[0, 1, 2, 3]] * 32, D, E); f(); t = time.time()
    for _ in range(20): f()
    print(f"{128 * 3 * D * E * 20 / (time.time() - t) / 1e9:.0f} billion weights a second")
if "all" in sys.argv:
    out = subprocess.run([sys.executable, __file__], env=dict(os.environ, NUMBA_CPU_NAME="generic"), capture_output=True, text=True); print(out.stdout.strip() or out.stderr[-1500:])
    assert out.stdout.split()[:2] == ["any:", mine], "the plain form rounds differently"
assert mine == SAME, f"other processors got {SAME}"
