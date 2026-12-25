"""An expert model over several devices, each with a disk of its own that starts empty.
usage: RAIDLLM_HOME=... python tests/experts.py SCENARIO [deepling]     (makes its small model itself;
deepling: one that is built like DeepSeek V4, for the scenarios from "whole" on)
  sums     the expert layer against plain arithmetic, and against itself with others helping
  slow     helpers that answer late, lose a question or are swamped: the work still gets done
  whole    everything fits next to its layer; a device is killed mid-answer
  sliced   layers do not fit: experts are spread; the largest holder is killed mid-answer
  helper   a device that only holds experts is killed mid-answer: no pause, no repair
  relay    as sliced, with every connection between devices blocked
  short    too little RAM for the model: the rest is read from disks
  grow     a device joins while an answer is being written"""
import json, os, random, signal, subprocess, sys, tempfile, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import torch
what, FIND, T00 = sys.argv[1], random.randrange(20000, 30000), time.monotonic()
DEEP = sys.argv[2:] == ["deepling"]
subprocess.run([sys.executable, os.path.join(ROOT, "tests", "deepling.py" if DEEP else "clone.py")], check=True)
NAME = "deepling" if DEEP else "clone-135m"
MODELS, BASE = os.path.join(os.environ["RAIDLLM_HOME"], "models"), tempfile.mkdtemp(prefix="raidllm-test-", dir=os.environ.get("TMPDIR"))


def sums():
    from raidllm import experts, fetch, q4
    from raidllm.model import Config, Weights, layer_file
    p = fetch.folder(NAME)
    c, L = Config(p), 7
    with Weights(layer_file(p, L)) as f:
        router = f.get("router").double()
    store, (off, size) = experts.Store(p, c), q4.parts(c.d, c.eff)
    y = torch.randn(37, c.d).to(experts.DT)

    def plain(e):
        b = torch.from_numpy(store.get(L, e).copy())
        m = [q4.expand64(b[o:o + r * k // 2].view(r, k // 2), b[o + r * k // 2:][:r * k // 16].view(torch.uint16).view(r, k // 32))
             for o, (r, k) in zip(off[::2], ((c.eff, c.d), (c.eff, c.d), (c.d, c.eff)))]
        a = y.float()
        return (torch.nn.functional.silu(a @ m[0].T) * (a @ m[1].T)) @ m[2].T
    v = (y.double() @ router.T).float().softmax(-1)
    want = torch.zeros(37, c.d)
    for i in range(37):
        top = v[i].topk(c.pick)
        for w, e in zip(top.values / top.values.sum(), top.indices.tolist()):
            want[i] += w * plain(e)[i]
    got = experts.mix(y, router, c, L, experts.Local(store))
    err = float((got - want).norm() / want.norm())
    print(f"  against plain arithmetic: {err:.2%} apart (inputs are rounded to 8 bits)")
    assert err < 0.02
    jobs = [(e, list(range(e, 37, 3))) for e in range(c.experts)]
    one = torch.cat([store.work(L, y[r:r + 1], [(e, [0])]) for e, rows in jobs for r in rows])
    many = store.work(L, y, jobs)
    tiny = experts.mix(y, router, c, L, experts.Local(experts.Store(p, c, budget=3 * size)))
    print("  one by one, together, and with room for three experts: identical", torch.equal(one, many) and torch.equal(tiny, got))
    assert torch.equal(one, many) and torch.equal(tiny, got)
    # who holds what: everything twice, next to its layer if possible, whatever the sizes
    rng = random.Random(3)
    for _ in range(300):
        n, layers, per = rng.randint(2, 9), rng.randint(2, 30), rng.randint(1, 8)
        room = {i: rng.uniform(0, 2.2) * layers * per / n for i in range(n)}
        homes = sorted(rng.randrange(n) for _ in range(layers))
        ram = {i: {(l, s) for l in range(layers) for s in range(per) if rng.random() < .2} for i in room}
        hold, keep, short = experts.share(homes, room, 1, layers, per, ram, ram, {l: (homes[l] + 1) % n for l in range(layers)})
        assert all(len(hold[i]) <= room[i] and len(set(hold[i])) == len(hold[i]) for i in room)
        for k in [(l, s) for l in range(layers) for s in range(per)]:
            assert len({i for i in room if k in hold[i] or k in keep[i]}) == 2
        assert short == max(0, short) and (short == 0 or sum(max(0, int(r)) for r in room.values()) - sum(map(len, hold.values())) == 0)
    print("  300 random groups: every expert on two computers, nobody over their limit")


def slow():
    """Three pools in this process. The one that asks has no experts at all."""
    import queue, threading
    from raidllm import experts, fetch
    from raidllm.model import Config
    p, empty = fetch.folder(NAME), tempfile.mkdtemp()
    c, pools, L = Config(p), {}, 5
    torch.manual_seed(1)
    y, jobs = torch.randn(9, c.d).to(experts.DT), [(e, [e % 9, (e + 4) % 9]) for e in range(0, c.experts, 3)]
    want = experts.Store(p, c).work(L, y, jobs)

    class Wire:
        closed = False

        def __init__(self, to):
            self.to, self.q, self.lose = to, queue.Queue(), 0
            threading.Thread(target=self.go, daemon=True).start()

        def go(self):
            while True:
                m, b = self.q.get()
                pools[self.to].on_msg(m, b)

        def send(self, m, x=None):
            if m["t"] == "ask" and self.lose:
                self.lose -= 1
            else:
                self.q.put((m, None if x is None else experts.net.pack(x)))
    wires = {i: Wire(i) for i in (1, 2, 3)}
    for i in wires:
        s = experts.Store(p if i > 1 else empty, c)
        s.path = p if i > 1 else empty
        pools[i] = experts.Shared(s, i, wires.get, lambda m: None, {})
    delay = {2: 0.0, 3: 0.0}
    for i in (2, 3):
        real = pools[i].store.work
        pools[i].store.work = lambda *a, i=i, real=real: (time.sleep(delay[i]), real(*a))[1]

    def go(name, who, limit, **d):
        delay.update({int(k[1]): v for k, v in d.items()})
        pools[1].disk = pools[1].ram = {(L, s): who for s in range(experts.stripes(c.experts))}
        pools[1].bad.clear()
        got, t = [], time.monotonic()
        threading.Thread(target=lambda: got.append(pools[1].work(L, y, jobs)), daemon=True).start()
        while not got and time.monotonic() - t < 25:
            time.sleep(.01)
        assert got, f"{name}: never finished"
        assert torch.equal(got[0], want), name
        t = time.monotonic() - t
        print(f"  {name}: {t:.2f}s")
        assert t < limit, name
    go("everyone quick", [2, 3], 2)
    go("the only holder needs 0.7 s", [2], 3, _2=0.7)
    go("and again, now that this is known", [2], 2)
    go("one is slow, the other quick", [2, 3], 1.6, _2=3, _3=0)
    time.sleep(3)
    wires[3].lose = 1
    go("a question gets lost", [3], 4)
    for _ in range(30):                       # questions that nobody waits for any more
        pools[1]._ask(2, L, y, jobs, [0])
    pools[1].open.clear()
    go("a helper with 30 old questions in its queue", [2], 4, _2=0.5)


if what in ("sums", "slow"):
    globals()[what]()
    print(f"PASSED in {time.monotonic() - T00:.0f}s")
    sys.exit()


def home(name, own=False):
    d = os.path.join(BASE, name)
    if not os.path.isdir(d):
        os.makedirs(d)
        if own:
            os.symlink(os.path.join(os.environ["RAIDLLM_HOME"], "catalog.json"), os.path.join(d, "catalog.json"))
        else:
            os.symlink(MODELS, os.path.join(d, "models"))
            os.symlink(os.path.join(MODELS, "..", "catalog.json"), os.path.join(d, "catalog.json"))
    return d


real = os.environ["RAIDLLM_HOME"] = os.path.abspath(os.environ["RAIDLLM_HOME"])
main = home("main")
os.environ.update(RAIDLLM_HOME=main, RAIDLLM_FIND_PORT=str(FIND))
if what == "relay":
    os.environ["RAIDLLM_NO_DIRECT"] = "1"
os.sched_setaffinity(0, {0})
torch.set_num_threads(1)
from tokenizers import Tokenizer
from raidllm import fetch, pair, q4
from raidllm.head import Head
from raidllm.succession import Door
q4.warmup(1)
tok = Tokenizer.from_file(fetch.folder(NAME) + "/tokenizer.json")
tok = tok.compile() if hasattr(tok, "compile") else tok
trusted = pair.Trusted()
uid = trusted.d["cluster"]
door = Door(uid, "Main", uid, trusted=trusted)
h = Head(door, ctx=1024, say=lambda s: print("  note:", s, flush=True))
h.open()
beacon = pair.announce(h.port, FIND, h.beacon)
h.use(NAME)
procs = {}


def device(name, core, gb, own=True):
    """gb: how much memory it would give away for the model."""
    id, key, _ = trusted.add(name)
    if own:
        os.environ["RAIDLLM_HOME"] = real
        d = home(name, True)
        os.environ["RAIDLLM_HOME"] = main
    else:
        d = home(name)
    c = trusted.d["cluster"]
    json.dump({c: dict(id=id, key=key, name=name, main="Main", cluster=c, once=False, addr=["127.0.0.1", 9])}, open(d + "/known.json", "w"))
    env = dict(os.environ, RAIDLLM_HOME=d, NUMBA_NUM_THREADS="1", RAIDLLM_RAM_GB=str((gb + 0.6) / 0.75))
    procs[name] = subprocess.Popen([sys.executable, "-m", "raidllm", "join", "--threads", "1"], cwd=ROOT, start_new_session=True,
                                   stdin=subprocess.PIPE, env=env, preexec_fn=lambda: os.sched_setaffinity(0, {core}),
                                   stdout=open(d + "/log", "w"), stderr=subprocess.STDOUT)


def until(f, s=90):
    end = time.monotonic() + s
    while not f():
        h.idle() if h.devs else h._collect()
        time.sleep(0.02)
        assert time.monotonic() < end, "waited too long"


def show(t):
    for d in h.devs + h.spares:
        size = sum(e.stat().st_size for e in os.scandir(os.path.join(BASE, d.name, "models", NAME))) if d.name != "A" else 0
        print(f"  {t} {d.name}: layers {d.lo}-{d.hi}, {len(d.ram)} of {len(h.every)} stripes in RAM, {len(d.disk)} on disk ({size / 1e6:.0f} MB)", flush=True)


def prompt(q):
    return tok.encode("<|im_start|>user\n" + q + "<|im_end|>\n<|im_start|>assistant\n").ids


signal.signal(signal.SIGTERM, lambda *a: sys.exit("stopped from outside"))      # so that the devices are stopped as well
try:
    # A stands on the main device's disk, as its helper does; the others start with nothing
    sizes = dict(whole=(.8, .8, .8), sliced=(.6, .55, .45), relay=(.6, .55, .45), helper=(.8, .75, .045), short=(.4, .4, .25), grow=(1.2, 1.2))[what]
    if DEEP:                                  # the whole of it takes 0.25 GB
        sizes = dict(whole=(.14, .14, .14), sliced=(.123, .1, .072), relay=(.145, .11, .08), helper=(.14, .13, .028), short=(.06, .06, .045),
                     grow=(.2, .2))[what]
    for i, (n, gb) in enumerate(zip("ABC", sizes)):
        device(n, i + 1, gb, n != "A")
    until(lambda: len(h.spares) == len(sizes))
    t = time.monotonic()
    h.begin()
    q, N = prompt("What is the capital of France, and what is it known for?"), 60
    first = h.generate(q, 8, eos=-1)
    print(f"  first words {time.monotonic() - t:.1f}s after the start, with {sum(len(d.disk) for d in h.devs[1:])} stripes copied so far")
    until(h.settled)
    print(f"  everything in place after {time.monotonic() - t:.1f}s; copies of each expert: at least {h.copies[0]}, {h.copies[1]:.1f} in RAM; {h.short} fit nowhere")
    show("now")
    assert h.copies[0] >= 2
    ref = h.generate(q, N, eos=-1, mode="plain")
    assert ref[:8] == first or os.environ.get("RAIDLLM_GPU", "off") != "off"      # not everything was on the cards yet
    print("  answer:", repr(tok.decode(ref))[:110])
    if DEEP:                                  # random weights guess badly, so the test plays a layer that knows more
        until(lambda: h.drafter.on or not h.seer and what in ("sliced", "helper", "short"))        # no room for it there
        print(f"  the layer that guesses is worked out by {h.seer.name if h.drafter.on else "nobody"}")
        real_draft, dice, true = h.drafter.draft, random.Random(1), h.generate(q, 300, eos=-1, mode="plain")

        def draft(asks, tick=None):
            out = real_draft(asks, tick)
            return [y if y is None or dice.random() > .8 or toks[:len(q)] != q or len(toks) - len(q) >= 300 else true[len(toks) - len(q)]
                    for y, (_, toks, _) in zip(out, asks)]
        h.drafter.draft = draft
    pipe = h.generate(q, N, eos=-1)
    print(f"  {N / (h.lane.t_end - h.lane.t_start):.1f} words/s; the same with guessing: {pipe == ref} ({h.lane.stats['accepted']} of {h.lane.stats['guessed']} guesses right, frames {h.lane.stats['chunks']})")
    assert pipe == ref
    if what == "whole":
        victim = h.devs[1].name
    elif what in ("sliced", "relay"):
        assert any(any(k[0] < d.lo or k[0] >= d.hi for k in d.told["hold"]) for d in h.devs), "nothing was sliced"
        victim = max((d for d in h.devs + h.spares if d.name != "A"), key=lambda d: len(d.ram)).name
    elif what == "helper":
        victim = "C"
        assert "C" in [d.name for d in h.spares], "C has layers"
    else:
        victim = None
    seen, st = [], {}

    def hook(h):
        if len(h.lane.T) - len(q) >= 15 and "t" not in st:
            st["t"] = time.monotonic()
            if victim:
                os.killpg(procs[victim].pid, signal.SIGKILL)
            if what == "grow":
                device("C", 3, .15 if DEEP else .9)
        if what == "grow" and "t" in st:
            time.sleep(0.02)
    n = 300 if what == "grow" else N
    out = h.generate(q, n, eos=-1, hook=hook)
    gaps = [b - a for a, b in zip(h.lane.stamps, h.lane.stamps[1:])]
    print(f"  {'lost ' + victim if victim else 'done'}: same text {out[:N] == ref}, longest pause {max(gaps):.2f}s, repairs {len(h.events)}")
    for e in h.events:
        print("   ", json.dumps({k: round(v, 2) if isinstance(v, float) else v for k, v in e.items()}))
    if os.environ.get("RAIDLLM_GPU", "off") == "off":
        assert out[:N] == ref
    else:                                     # until all experts are on a card again, processors help out, and they round differently
        k = next((i for i, (x, y) in enumerate(zip(out, ref)) if x != y), N)
        print(f"  the first {k} of {N} words are the same")
        assert len(out) >= N and k >= 15
    if DEEP:
        print(f"  guesses {h.lane.stats}, chances {[round(x, 2) for x in h.sure]}, seer {h.seer and h.seer.name}, {h.drafter.sec * 1000:.0f} ms each")
    if what == "helper":
        assert not h.events and max(gaps) < 1
    if what == "grow":
        until(lambda: len(h.devs) + len(h.spares) == 3 and h.settled())
    else:
        until(h.settled)
    show("then")
    if victim or what == "grow":
        assert h.copies[0] >= 2, h.copies
        print(f"  every expert is on two computers again; {h.short} fit in nobody's RAM")
    if os.environ.get("RAIDLLM_GPU", "off") != "off" and what != "whole":      # other experts than before are on a card now
        ref = h.generate(q, N, eos=-1, mode="plain")
    assert h.generate(q, N, eos=-1, mode="plain") == ref
    print(f"PASSED {what} in {time.monotonic() - T00:.0f}s")
except BaseException:
    for n in procs:
        print(f"---- {n}:", open(os.path.join(BASE, n, "log")).read()[-1500:])
    raise
finally:
    h.close()
    for p in procs.values():
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except OSError:
            pass
    import shutil
    shutil.rmtree(BASE, ignore_errors=True)
