"""End-to-end scenarios. Every device is a separate, paired 'raidllm join' process
with its own home folder. MODEL picks the model (it must be downloaded already).
usage: RAIDLLM_HOME=... [MODEL=qwen3-8b] python tests/cluster.py SCENARIO
  freeze   a device goes silent mid-answer, wakes, and rejoins by itself
  kill     a device is killed mid-answer
  end      the last device in the chain is killed; work is then moved to rebalance
  relay    same as kill, with every device-to-device connection blocked
  two      two of three devices vanish at once
  memory   too few devices remain; one returns and the answer continues
  varied   answers with chance in them: the same with and without guessing ahead and after a loss; stopping; odds
  speed    tokens per second by mode"""
import json, os, random, signal, subprocess, sys, tempfile, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
T00 = time.monotonic(); what, FIND = sys.argv[1], random.randrange(20000, 30000)
MODELS, BASE = os.path.join(os.environ["RAIDLLM_HOME"], "models"), tempfile.mkdtemp(prefix="raidllm-test-")
def home(name):
    d = os.path.join(BASE, name)
    if not os.path.isdir(d):
        os.makedirs(d); os.symlink(MODELS, os.path.join(d, "models")); mine = os.path.join(MODELS, "..", "catalog.json")
        if os.path.exists(mine): os.symlink(mine, os.path.join(d, "catalog.json"))
    return d
os.environ.update(RAIDLLM_HOME=home("main"), RAIDLLM_FIND_PORT=str(FIND), **({"RAIDLLM_NO_DIRECT": "1"} if what == "relay" else {}))
os.sched_setaffinity(0, {0})
import torch
torch.set_num_threads(1)
from tokenizers import Tokenizer
from raidllm import fetch, pair, q4
from raidllm.head import Head
from raidllm.succession import Door
MODEL = os.environ.get("MODEL", "smollm2-1.7b")
q4.warmup(1)
tok = Tokenizer.from_file(fetch.folder(MODEL) + "/tokenizer.json").compile()
trusted = pair.Trusted(); uid = trusted.d["cluster"]
door = Door(uid, "Main", uid, trusted=trusted)
h = Head(door, ctx=1536, say=lambda s: print("  note:", s, flush=True))
h.open(); beacon = pair.announce(h.port, FIND, h.beacon)
T0 = time.monotonic(); h.use(MODEL); print(f"main loaded {MODEL} in {time.monotonic() - T0:.1f}s", flush=True)
procs = {}

def device(name, core, **env):
    id, key, _ = trusted.add(name)            # pairing itself is covered by netcheck.py
    d, c = home(name), trusted.d["cluster"]
    json.dump({c: dict(id=id, key=key, name=name, main="Main", cluster=c, once=False, addr=["127.0.0.1", 9])}, open(d + "/known.json", "w"))
    procs[name] = subprocess.Popen([sys.executable, "-m", "raidllm", "join", "--threads", "1"], cwd=ROOT, start_new_session=True, stdin=subprocess.PIPE,
        env=dict(os.environ, RAIDLLM_HOME=d, NUMBA_NUM_THREADS="1", **env), preexec_fn=lambda: os.sched_setaffinity(0, {core}),
        stdout=open(d + "/log", "w"), stderr=subprocess.STDOUT)

def gather(n):
    end = time.monotonic() + 90
    while len(h.spares) < n:
        h._collect(); time.sleep(.02)
        assert time.monotonic() < end, "devices did not arrive"

def layout(): return [(d.name, d.lo, d.hi) for d in h.devs]
def rnd(e): return {k: round(v, 2) if isinstance(v, float) else v for k, v in e.items()}
def prompt(q, pad=0): return tok.encode("<|im_start|>user\n" + "The market opens at dawn. " * pad + q + "<|im_end|>\n<|im_start|>assistant\n" + fetch.CATALOG[MODEL]["prefix"]).ids

try:
    cap = {"RAIDLLM_RAM_GB": "1.75"} if what == "memory" else {}
    for i, n in enumerate("ABC"): device(n, i + 1, **cap)
    gather(3); print(f"3 devices ready after {time.monotonic() - T0:.1f}s:", [(d.name, round(d.ms, 1), d.cap) for d in h.spares], flush=True)
    h.begin(); print("layout", layout(), "direct", [d.direct for d in h.devs], flush=True)
    ids = prompt("Write an essay about markets.", 40)
    if what == "speed":
        for mode, k in (("plain", 0), ("sync", 4), ("pipe", 3)):
            n = s = 0
            for q in ("Write a short email asking a landlord to fix a leaking roof.", "Describe how vaccines train the immune system.",
                      "Write an SQL query that lists the five customers with the highest total orders, and explain it."):
                o = h.generate(prompt(q), 40, mode=mode, k=k, eos=-1); n += len(o); s += h.t_end - h.t_start
            print(json.dumps(dict(mode=mode, tok_s=round(n / s, 2))), flush=True)
    elif what == "varied":
        q, n = prompt("Invent a name for a boat and tell its story."), 40
        def same(a, b): return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), len(a))
        a = h.generate(q, n, mode="plain", eos=-1, taste=(0.8, 7)); b = h.generate(q, n, eos=-1, taste=(0.8, 7), odds=True)
        rate = h.stats["accepted"] / max(h.stats["guessed"], 1)
        print(f"  plain and guessing ahead agree on {same(a, b)} of {n} words; {rate:.0%} of guesses used; one odds entry per word: {len(h.odds) == n}")
        od = list(h.odds); x = h.generate(q, n, eos=-1, taste=(0.8, 8)); print(f"  another seed differs after {same(a, x)}"); assert same(a, x) < n
        print("  odds of the first words:", [(tok.decode([t]), p, [(tok.decode([i]), z) for i, z in alt]) for t, (p, alt) in list(zip(b, od))[:4]])
        def die(h):
            if len(h.T) - len(q) >= 12 and procs[h.devs[1].name].poll() is None and not h.events: os.killpg(procs[h.devs[1].name].pid, signal.SIGKILL); time.sleep(.05)
        c = h.generate(q, n, eos=-1, taste=(0.8, 7), hook=die); assert h.events, "nobody died"
        print(f"  after a loss in the middle {same(a, c)} of {n} words agree")
        def halt(h): h.halt = len(h.T) - len(q) >= 10
        o = h.generate(q, n, eos=-1, hook=halt); assert 10 <= len(o) < 20, len(o)
        long = prompt("What is that?", 180); t = time.monotonic(); at = []
        def tick():
            if h.reading: at.append(h.reading); h.halt = h.reading[0] > 200
        h.tick = tick; o = h.generate(long, n, eos=-1); h.tick = lambda: None
        print(f"  stopped while reading a text of {len(long)} tokens after {time.monotonic() - t:.1f}s, {at[-1]} read, {len(o)} words"); assert not o and len(h.ctag) >= len(h.T) - 1
        print("  and then:", repr(tok.decode(h.generate(prompt("What is the capital of Nigeria?"), 12))), flush=True)
        assert same(a, b) == n and same(a, c) == n
    else:
        N, st = 24, {}
        ref = h.generate(ids, N, mode="plain", eos=-1); base = list(h.ctag)
        h.T, h.ctag = [], []
        victims = [h.devs[1].name] if what in ("freeze", "kill", "relay") else [h.devs[0].name, h.devs[1].name] if what == "two" else [h.devs[2].name]
        n0 = len(ids)
        def hook(h):
            n = len(h.T) - len(ids)
            if n >= 6 and "t" not in st and not h.flight:
                st["hash"] = h.kv_hashes(n0); st["t"] = time.monotonic()
                for v in victims:
                    os.killpg(procs[v].pid, signal.SIGSTOP if what == "freeze" else signal.SIGKILL)
                if what == "memory":
                    device("D", 3)
            if what == "freeze" and h.events and "woke" not in st:
                st["woke"] = time.monotonic(); os.killpg(procs[victims[0]].pid, signal.SIGCONT)
        out = h.generate(ids, N, mode="plain", eos=-1, hook=hook)
        gaps = [b - a for a, b in zip(h.stamps, h.stamps[1:])]
        print(json.dumps(dict(scenario=what, same_output=out == ref, longest_pause=round(max(gaps), 2), layout=layout())), flush=True)
        for e in h.events: print("  event", json.dumps(rnd(e)), flush=True)
        print("  memory bit-exact:", h.kv_hashes(n0) == st["hash"], flush=True)
        if what == "end":
            end = time.monotonic() + 30
            while not any(e["kind"] == "shift" for e in h.events) and time.monotonic() < end: h.idle(); time.sleep(.02)
            print("  rebalanced to", layout(), "memory bit-exact:", h.kv_hashes(n0) == st["hash"], flush=True)
        if what == "freeze":
            end = time.monotonic() + 40
            while len(h.devs) < 3 and time.monotonic() < end: h.idle(); time.sleep(.02)
            print("  back to", layout(), f"{time.monotonic() - st['woke']:.1f}s after waking; memory bit-exact:", h.kv_hashes(n0) == st["hash"], flush=True)
        o = h.generate(prompt("What is the capital of Nigeria?"), 12)
        print("  next question:", repr(tok.decode(o)), flush=True)
finally:
    h.close()
    for p in procs.values():
        try: os.killpg(p.pid, signal.SIGKILL)
        except OSError: pass
    print(f"  whole test took {time.monotonic() - T00:.0f}s", flush=True); import shutil; shutil.rmtree(BASE, ignore_errors=True)
