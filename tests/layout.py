"""Layout rules, checked over many random clusters (no model needed)."""
import os, random, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from raidllm.head import NoRoom, Head, arrange, fits, heirs, plan, weak, _As
class D:
    def __init__(s, id, cap, ms): s.id, s.cap, s.ms, s.lo, s.hi, s.fit = id, cap, ms, 0, 0, None
    n = property(lambda s: s.hi - s.lo)
random.seed(1); before = after = full = tested = joins = 0
for _ in range(1500):
    L = random.choice((24, 36, 40)); ds = [D(i, random.randint(3, L), random.choice((5, 10, 20, 40))) for i in range(random.randint(2, 5))]
    try: p = plan(ds, L)
    except NoRoom: continue
    q = arrange(p, 0)
    assert [x[1] for x in q] == [0] + [x[2] for x in q[:-1]] and q[-1][2] == L and all(0 < hi - lo <= d.cap for d, lo, hi in q)
    assert sorted((d.id, hi - lo) for d, lo, hi in p) == sorted((d.id, hi - lo) for d, lo, hi in q)
    assert weak(q, 0) <= weak(p, 0); tested += 1; before += bool(weak(p, 0)); after += bool(weak(q, 0))
    v = [_As(*x) for x in q]
    for i in range(len(v)):
        h = heirs(v, i); assert sum(b - a for _, a, b in h) == v[i].n * bool(h)
    # a newcomer joining live never breaks the chain
    h = Head.__new__(Head); h.devs = [d for d, *_ in q]; h.known, h.watch, h.uid, h.exposed = {}, {}, "main", [1]
    for d, lo, hi in q: d.lo, d.hi = lo, hi
    class E: pass
    h.ends = E(); h.ends.cfg = E(); h.ends.cfg.L = L
    new = D(99, random.randint(1, L), random.choice((5, 10, 20))); w = h._placement(new)
    if w:
        lo, hi = w; joins += 1; assert 0 <= lo < hi <= L and hi - lo <= new.cap
        for d in h.devs: assert d.n - max(0, min(hi, d.hi) - max(lo, d.lo)) > 0
print(f"{tested} clusters: {before} had a device its neighbours could not replace; reordering leaves {after}. {joins} live joins valid.")
moved = 0
for _ in range(1500):                         # rebalancing between living devices
    L = 36; n = random.randint(2, 4); cut = sorted(random.sample(range(1, L), n - 1)); b = [0] + cut + [L]
    h = Head.__new__(Head); h.known, h.watch, h.uid, h.devs = {}, {}, "main", []
    for i in range(n): d = D(i, random.randint(b[i + 1] - b[i], L), random.choice((5, 10, 20))); d.lo, d.hi = b[i], b[i + 1]; h.devs.append(d)
    w0, c0 = weak([(d, d.lo, d.hi) for d in h.devs]), max(d.n * d.ms for d in h.devs); s = h._shift()
    if s:
        get, give, lo, hi = s; assert give.lo <= lo < hi <= give.hi and hi - lo < give.n and (lo == get.hi or hi == get.lo); moved += 1
        if lo == give.lo: give.lo = hi
        else: give.hi = lo
        get.lo, get.hi = min(lo, get.lo), max(hi, get.hi)
        assert get.n <= get.cap and [d.lo for d in h.devs] == [0] + [d.hi for d in h.devs[:-1]] and max(d.n * d.ms for d in h.devs) < .85 * c0 and weak([(d, d.lo, d.hi) for d in h.devs]) <= w0
print(f"{moved} rebalancing moves valid, each at least 15% faster and never less safe.")
