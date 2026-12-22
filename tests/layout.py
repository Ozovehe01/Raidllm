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

class C(D):                                   # with graphics cards
    def __init__(s, id, cap, ms, fast=0, fms=0): D.__init__(s, id, cap, ms); s.fast, s.fms = fast, fms
from raidllm.head import split, strain
def lay(ds, L=36): return {d.id: hi - lo for d, lo, hi in split(ds, L)}
assert lay([C(1, 36, 10), C(2, 36, 10, 36, 1), C(3, 36, 10)]) == {2: 36}, "one card that holds everything does everything"
assert lay([C(1, 36, 10), C(2, 36, 10, 36, 1), C(3, 36, 10, 36, 1)]) == {2: 18, 3: 18}, "two cards share"
assert lay([C(1, 36, 10), C(2, 36, 10, 20, 1), C(3, 36, 10)])[2] >= 20, "a card is filled first"
used = stood = came = slower = 0
for _ in range(1500):
    L = random.choice((24, 36)); ds = [C(i, random.randint(6, L), random.choice((5, 10, 20))) for i in range(random.randint(2, 5))]
    for d in random.sample(ds, random.randint(1, 2)): d.fast, d.fms = random.randint(1, d.cap), random.choice((.5, 1, 2))
    try: p = split(ds, L)
    except NoRoom: continue
    n = {d.id: hi - lo for d, lo, hi in p}; assert sum(n.values()) == L and all(n.get(d.id, 0) <= d.cap for d in ds)
    assert not any(n.get(d.id, 0) > d.fast for d in ds) or all(n.get(d.id, 0) >= min(d.fast, d.cap) for d in ds), "a processor works while a card has room"
    idle = [d for d in ds if d.id not in n]; used += 1; v = [_As(*x) for x in p]
    for i in range(len(v)):
        h = heirs(v, i, idle); stood += bool(h) and h[0][0] in idle
        if not fits(h): assert sum(d.cap for d in idle) < v[i].n, "idle ones could have kept a copy"
        assert not h or [x[1] for x in h] == [v[i].lo] + [x[2] for x in h[:-1]] and h[-1][2] == v[i].hi
    h = Head.__new__(Head); h.devs = [d for d, *_ in p]; h.known, h.watch, h.uid, h.exposed, h.spares = {}, {}, "main", [], idle; h.ends = E(); h.ends.cfg = E(); h.ends.cfg.L = L
    for d, lo, hi in p: d.lo, d.hi = lo, hi
    new = C(99, random.randint(4, L), 10); new.fast, new.fms = random.randint(0, new.cap), 1; w = h._placement(new); old = strain([(d, d.n) for d in h.devs], True)
    if w:
        came += 1; lo, hi = w; rest = [(d, d.n - max(0, min(hi, d.hi) - max(lo, d.lo))) for d in h.devs]
        assert all(x >= 0 for _, x in rest); now = strain(rest + [(new, hi - lo)], True); slower += now > old
        assert now <= .9 * 1.15 ** weak([(d, d.lo, d.hi) for d in h.devs], "main", idle) * old + 1e-9, "a newcomer made it slower for nothing"
one = Head.__new__(Head); one.devs = [C(1, 24, 10), C(2, 24, 10)]; one.devs[0].hi = one.devs[1].lo = 12; one.devs[1].hi = 24; one.known, one.watch, one.uid, one.exposed, one.spares = {}, {}, "main", [], []; one.ends = E(); one.ends.cfg = E(); one.ends.cfg.L = 24
assert one._placement(C(3, 24, 10, 10, 1.3)), "a card was left aside"
hs = heirs([_As(C(1, 36, 10, 36, 1), 0, 36)], 0, [C(2, 20, 10), C(3, 9, 10), C(4, 20, 10)]); assert [(d.id, a, b) for d, a, b in hs] == [(2, 0, 18), (4, 18, 36)], hs
print(f"{used} clusters with cards: cards are filled first, {stood} times an idle one keeps the copy, {came} newcomers took layers, {slower} of them for safety at a little cost in speed.")
# left alone, every cluster comes to rest: nobody joins, leaves and joins again for ever
most = 0
for r in range(1200):
    L, cards = random.choice((24, 36)), r % 2
    ds = [C(i, random.randint(4, L), random.choice((5, 10, 10, 20))) for i in range(random.randint(2, 6))]
    for d in ds[:random.randint(1, 2)] if cards else (): d.fast, d.fms = random.randint(1, d.cap), random.choice((.5, 1, 2))
    k = random.randint(1, len(ds) - 1); here = ds[:k]
    try: p = split(here, L)
    except NoRoom: continue
    h = Head.__new__(Head); h.known, h.watch, h.uid, h.exposed, h.ends = {}, {}, "main", [], E(); h.ends.cfg = E(); h.ends.cfg.L = L
    for d, lo, hi in p: d.lo, d.hi = lo, hi
    h.devs = [d for d, *_ in p]; h.spares = [d for d in ds if d not in h.devs]; steps = 0
    while True:
        w = next(((d, *x) for d in h.spares if (x := h._placement(d))), None); s = None if w else h._shift()
        if not w and not s: break
        steps += 1; assert steps < 25, "it never comes to rest"
        if w:
            new, lo, hi = w; h.spares.remove(new)
            for d in h.devs:
                if d.lo < lo: d.hi = min(d.hi, lo)
                else: d.lo = min(max(d.lo, hi), max(d.hi, hi)); d.hi = max(d.hi, d.lo)
            new.lo, new.hi = lo, hi; h.spares += [d for d in h.devs if not d.n]; h.devs = sorted([d for d in h.devs if d.n] + [new], key=lambda d: d.lo)
        else:
            get, give, lo, hi = s
            if lo == give.lo: give.lo = hi
            else: give.hi = lo
            get.lo, get.hi = min(lo, get.lo), max(hi, get.hi)
        assert [d.lo for d in h.devs] == [0] + [d.hi for d in h.devs[:-1]] and h.devs[-1].hi == L and all(d.n <= d.cap for d in h.devs)
    most = max(most, steps)
print(f"every cluster comes to rest, after {most} moves at most.")
