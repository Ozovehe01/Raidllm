"""End-to-end scenarios. Every device is a separate, paired 'raidllm join' process
with its own home folder. MODEL picks the model (it must be downloaded already).
usage: RAIDLLM_HOME=... [MODEL=qwen3-8b] python tests/cluster.py SCENARIO
  freeze   a device goes silent mid-answer, wakes, and rejoins by itself
  kill     a device is killed mid-answer
  end      the last device in the chain is killed; work is then moved to rebalance
  relay    same as kill, with every device-to-device connection blocked
  two      two of three devices vanish at once
  memory   too few devices remain; one returns and the answer continues
  card     one device has a (pretended) graphics card that holds the whole model; it is lost, and another one with a card arrives
  part     the same with a card that holds only some of the layers
  varied   answers with chance in them: the same with and without guessing ahead and after a loss; stopping; odds
  speed    tokens per second by mode
  alone    the same with a single device
  many     LANES conversations at once: how fast together, and the same words as when each is alone (FAST=1: only how fast)
  manykill the same, and a device is killed while all of them are being answered
On a computer with a real graphics card (see laptops.py):
  CARD=6 gives device B at most 6 GB of it, LEAD=6 the leader; without them nobody uses it
  CORES=4 processor cores for each device and for the leader"""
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
if what in ("card", "part"): os.environ.setdefault("RAIDLLM_LAT_MS", "3"); os.environ.setdefault("RAIDLLM_MBPS", "300")      # like Wi-Fi: so the copies lag a little behind
CORES, CARD, LEAD = int(os.environ.get("CORES", 1)), os.environ.pop("CARD", ""), os.environ.pop("LEAD", "")
ALL = sorted(os.sched_getaffinity(0))
def pin(i):
    try: os.sched_setaffinity(0, set(ALL[i * CORES:(i + 1) * CORES]) or set(ALL))
    except OSError: pass                      # some rented computers do not allow it; the number of threads is limited anyway
def limit(gb): return {"RAIDLLM_GPU_GB": gb} if gb else {"RAIDLLM_GPU": "off"}
os.environ.update(limit(LEAD))
pin(0)
import torch
torch.set_num_threads(CORES)
from tokenizers import Tokenizer
from raidllm import fetch, pair, q4, whole
from raidllm.head import Head
from raidllm.succession import Door
MODEL = os.environ.get("MODEL", "smollm2-1.7b")
q4.warmup(CORES)
whole.prepare()
tok = Tokenizer.from_file(fetch.folder(MODEL) + "/tokenizer.json").compile()
trusted = pair.Trusted(); uid = trusted.d["cluster"]
door = Door(uid, "Main", uid, trusted=trusted)
h = Head(door, ctx=1536, say=lambda s: print("  note:", s, flush=True))
h.open(); beacon = pair.announce(h.port, FIND, h.beacon)
T0 = time.monotonic(); h.use(MODEL, 1 if what == 'memory' else int(os.environ.get('LANES', 4))); print(f"main loaded {MODEL} in {time.monotonic() - T0:.1f}s", flush=True)
procs = {}

def device(name, core, **env):
    id, key, _ = trusted.add(name)            # pairing itself is covered by netcheck.py
    d, c = home(name), trusted.d["cluster"]
    json.dump({c: dict(id=id, key=key, name=name, main="Main", cluster=c, once=False, addr=["127.0.0.1", 9])}, open(d + "/known.json", "w"))
    procs[name] = subprocess.Popen([sys.executable, "-m", "raidllm", "join", "--threads", str(CORES)], cwd=ROOT, start_new_session=True, stdin=subprocess.PIPE,
        env={**{k: v for k, v in os.environ.items() if not k.startswith("RAIDLLM_GPU")}, **limit(""), "RAIDLLM_HOME": d, "NUMBA_NUM_THREADS": str(CORES), **env}, preexec_fn=lambda: pin(core),
        stdout=open(d + "/log", "w"), stderr=subprocess.STDOUT)

def gather(n):
    end = time.monotonic() + 90
    while len(h.spares) < n:
        h._collect(); time.sleep(.02)
        assert time.monotonic() < end, "devices did not arrive"

def layout(): return [(d.name, d.lo, d.hi) for d in h.devs]
def rnd(e): return {k: round(v, 2) if isinstance(v, float) else v for k, v in e.items()}
def prompt(q, pad=0): return tok.encode("<|im_start|>user\n" + "The market opens at dawn. " * pad + q + "<|im_end|>\n<|im_start|>assistant\n" + fetch.CATALOG[MODEL]["prefix"]).ids

signal.signal(signal.SIGTERM, lambda *a: sys.exit("stopped from outside"))      # so that the devices are stopped as well
try:
    cap = {"RAIDLLM_RAM_GB": "1.75"} if what == "memory" else {}
    card = {"RAIDLLM_GPU": "", "RAIDLLM_GPU_GB": CARD} if CARD else {"RAIDLLM_GPU": "pretend:" + ("4" if what == "card" else "1")} if what in ("card", "part") else {}
    names = "B" if what == "alone" else "ABC"
    for i, n in enumerate(names): device(n, i + 1, **cap, **(card if n == "B" else {}))
    gather(len(names)); print(f"{len(names)} devices ready after {time.monotonic() - T0:.1f}s:", [(d.name, round(d.ms, 1), d.cap) + ((round(d.fms, 1), d.fast) if d.fast else ()) for d in h.spares], flush=True)
    h.begin(); print("layout", layout(), "direct", [d.direct for d in h.devs], flush=True)
    ids = prompt("Write an essay about markets.", 8 if what in ("card", "part") else 40)
    if what in ("speed", "alone"):
        for mode in ("plain", "pipe"):
            n = s = 0
            for q in ("Write a short email asking a landlord to fix a leaking roof.", "Describe how vaccines train the immune system.",
                      "Write an SQL query that lists the five customers with the highest total orders, and explain it."):
                o = h.generate(prompt(q), 40, mode=mode, eos=-1); n += len(o); s += h.lane.t_end - h.lane.t_first
            st = h.lane.stats; print(json.dumps(dict(mode=mode, tok_s=round(n / s, 2), guesses_right=round(st["accepted"] / max(st["guessed"], 1), 2))), flush=True)
        text = "The library in Lokoja opened in 1995. It has twelve rooms and four thousand books. Students from three schools use it every week. Last year the roof was damaged by a storm, and the city paid for a new one."
        a, b = (h.generate(prompt("Correct the spelling mistakes in this text and return all of it:\n" + text.replace("library", "libary")), 50, mode=m, eos=-1) for m in ("plain", "pipe"))
        st = h.lane.stats; print(json.dumps(dict(mode="copying", same_words=a == b, tok_s=round(len(b) / (h.lane.t_end - h.lane.t_first), 2), guesses_right=round(st["accepted"] / max(st["guessed"], 1), 2))), flush=True)
        t = time.monotonic(); long = prompt("What is that?", 180); h.generate(long, 1, eos=-1); print(json.dumps(dict(reading_tok_s=round(len(long) / (h.lane.t_first - t)))), flush=True)
    elif what in ("many", "manykill"):
        qs = ["Write a short email asking a landlord to fix a leaking roof.", "Describe how vaccines train the immune system.", "Explain what a RAID array is.", "Tell a story about a lost dog in Lagos.",
              "How do I cook jollof rice?", "Why is the sky blue?", "Give tips for a job interview.", "Describe a morning at a market."]
        n, ps = int(os.environ.get("WORDS", 24)), [prompt(q, i % 3 * 6) for i, q in enumerate(qs[:len(h.lanes)])]; tastes = [None if i % 2 else (0.8, i) for i in range(len(ps))]
        def together(k, hook=lambda: None):
            for l in h.lanes: l.clear()
            ls = [h.ask(ps[i], n, who=i, taste=tastes[i], eos=-1, mode=os.environ.get("GUESS", "pipe")) for i in range(k)]; assert h.ask(ps[0], n) is None or k < len(h.lanes), "more than there is room for"
            for l in h.lanes: l.on = l.on and l in ls
            t, log = time.monotonic(), []
            if os.environ.get("TRACE"):
                send, take = h._send, h._take
                h._send = lambda parts: (log.append((round(time.monotonic() - t, 2), ">", [(l.i, len(x), k) for l, x, k in parts])), send(parts))[1]
                h._take = lambda segs, buf: (log.append((round(time.monotonic() - t, 2), "<", [(p // h.ctx, n, k) for p, n, _, k in segs])), take(segs, buf))[1]
            while any(l.on for l in ls): hook(); h.step()
            if log: h._send, h._take = send, take; print(*log[:int(os.environ["TRACE"])], sep="\n")
            t0 = max(l.t_first for l in ls); words = sum(sum(x > t0 for x in l.stamps) for l in ls); t1 = min(l.t_end for l in ls); all_ = sum(sum(t0 < x <= t1 for x in l.stamps) for l in ls)
            return [l.out for l in ls], dict(chats=k, words_s_together=round(all_ / max(t1 - t0, 1e-6), 2), each=round(all_ / max(t1 - t0, 1e-6) / k, 2), last_first_word=round(t0 - t, 2), guesses_right=round(sum(l.stats["accepted"] for l in ls) / max(sum(l.stats["guessed"] for l in ls), 1), 2), whole=round(time.monotonic() - t, 1))
        ref = [h.generate(p, n, eos=-1, mode="plain", taste=ta) for p, ta in zip(ps, tastes)] if not os.environ.get("FAST") else None
        if what == "many":
            for k in [int(x) for x in os.environ.get("CHATS", "1 2 4 8").split() if int(x) <= len(ps)]:
                out, x = together(k); print(json.dumps(x), flush=True)
                if ref: print("  same words as alone:", [a == b for a, b in zip(out, ref)], flush=True); assert out == ref[:k]
            if not ref: raise SystemExit
        else:
            def die():
                if min(len(l.T) - l.begin if l.on else 99 for l in h.lanes) >= 8 and not h.events and procs[h.devs[1].name].poll() is None: os.killpg(procs[h.devs[1].name].pid, signal.SIGKILL)
            h.events = []; out, x = together(len(ps), die); assert h.events, "nobody died"; print(json.dumps(x), "same words:", [a == b for a, b in zip(out, ref)], flush=True)
            for e in h.events: print("  event", json.dumps(rnd(e)), flush=True)
            print("  longest pause", round(max(b - a for l in h.lanes for a, b in zip(l.stamps, l.stamps[1:])), 2), "s; layout", layout()); assert out == ref
        again = h.generate(ps[0] + ref[0] + prompt("Shorter, please."), 8, who=0); print("  the next question of the first one found", h.lane.reused, "of", len(ps[0] + ref[0]), "tokens in memory"); assert h.lane.reused >= len(ps[0] + ref[0]) - 1
    elif what == "varied":
        q, n = prompt("Invent a name for a boat and tell its story."), 40
        def same(a, b): return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), len(a))
        a = h.generate(q, n, mode="plain", eos=-1, taste=(0.8, 7)); b = h.generate(q, n, eos=-1, taste=(0.8, 7), odds=True)
        rate = h.lane.stats["accepted"] / max(h.lane.stats["guessed"], 1)
        print(f"  plain and guessing ahead agree on {same(a, b)} of {n} words; {rate:.0%} of guesses used; one odds entry per word: {len(h.lane.odds) == n}")
        od = list(h.lane.odds); x = h.generate(q, n, eos=-1, taste=(0.8, 8)); print(f"  another seed differs after {same(a, x)}"); assert same(a, x) < n
        print("  odds of the first words:", [(tok.decode([t]), p, [(tok.decode([i]), z) for i, z in alt]) for t, (p, alt) in list(zip(b, od))[:4]])
        def die(h):
            if len(h.lane.T) - len(q) >= 12 and procs[h.devs[1].name].poll() is None and not h.events: os.killpg(procs[h.devs[1].name].pid, signal.SIGKILL); time.sleep(.05)
        c = h.generate(q, n, eos=-1, taste=(0.8, 7), hook=die); assert h.events, "nobody died"
        print(f"  after a loss in the middle {same(a, c)} of {n} words agree")
        def halt(h): h.lane.halt = len(h.lane.T) - len(q) >= 10
        o = h.generate(q, n, eos=-1, hook=halt); assert 10 <= len(o) < 20, len(o)
        long = prompt("What is that?", 180); t = time.monotonic(); at = []
        def tick():
            l = h.lane
            if l.on and l.reading: at.append(l.reading); l.halt = l.reading[0] > 200
        o = h.generate(long, n, eos=-1, hook=lambda h: tick())
        print(f"  stopped while reading a text of {len(long)} tokens after {time.monotonic() - t:.1f}s, {at[-1]} read, {len(o)} words"); assert not o and len(h.lane.C) >= len(h.lane.T) - 1
        print("  and then:", repr(tok.decode(h.generate(prompt("What is the capital of Nigeria?"), 12))), flush=True)
        assert same(a, b) == n and same(a, c) == n
    else:
        N, st = 24, {}
        ref = h.generate(ids, N, mode="plain", eos=-1)
        for l in h.lanes: l.clear()
        victims = ["B"] if what in ("card", "part") else [h.devs[1].name] if what in ("freeze", "kill", "relay") else [h.devs[0].name, h.devs[1].name] if what == "two" else [h.devs[2].name]
        n0 = len(ids)
        def hook(h):
            n = len(h.lane.T) - len(ids)
            if n >= 6 and "t" not in st and not h.flight:
                st["hash"] = h.kv_hashes(n0); st["t"] = time.monotonic()
                for v in victims:
                    os.killpg(procs[v].pid, signal.SIGSTOP if what == "freeze" else signal.SIGKILL)
                if what == "memory":
                    device("D", 3)
            if what == "freeze" and h.events and "woke" not in st:
                st["woke"] = time.monotonic(); os.killpg(procs[victims[0]].pid, signal.SIGCONT)
        out = h.generate(ids, N, mode="plain", eos=-1, hook=hook)
        gaps = [b - a for a, b in zip(h.lane.stamps, h.lane.stamps[1:])]
        print(json.dumps(dict(scenario=what, same_output=out == ref, longest_pause=round(max(gaps), 2), layout=layout())), flush=True)
        for e in h.events: print("  event", json.dumps(rnd(e)), flush=True)
        print("  memory bit-exact:", h.kv_hashes(n0) == st["hash"], flush=True)
        if what in ("card", "part"):
            assert out[:7] == ref[:7] and 0 < h.events[0]["from_mirror"] and h.events[0]["recover"] < 15, "the copy was not used, or it took too long"
            device("D", 2, **card); end = time.monotonic() + 60
            while not any(d.name == "D" for d in h.devs) and time.monotonic() < end: h.idle(); time.sleep(.02)
            print("  another card arrived:", layout(), "idle:", [d.name for d in h.spares], "memory bit-exact:", h.kv_hashes(n0) == st["hash"], flush=True)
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
