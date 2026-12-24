"""Common laptops with and without a graphics card, on a rented computer at modal.com.

One computer there has a real NVIDIA card (L4). Several processes on it play the
laptops: each gets its own processor cores, its own amount of memory and of the card,
and the network between them is slowed down to that of Wi-Fi or a cable. An L4 reads its
memory at 300 GB a second, about like the card of a good gaming laptop (RTX 4060: 256).

It is your account that pays: about 2 dollars an hour for each such computer, up to three at a
time for some minutes. All of it together should stay below 2 dollars.
    pip install modal && modal setup
    modal run tests/laptops.py                       everything
    modal run tests/laptops.py --only card           only: does the card calculate correctly, and how fast
    modal run tests/laptops.py --model qwen3-8b
"""
import json, os, subprocess, sys, time
import modal

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("torch", "numpy", "tokenizers", "cryptography", "psutil", "numba", "llvmlite", "safetensors", "spake2"))
if modal.is_local():
    image = image.add_local_dir(os.path.join(ROOT, "raidllm"), "/app/raidllm", ignore=["**/__pycache__"]) \
                 .add_local_dir(os.path.join(ROOT, "tests"), "/app/tests", ignore=["**/__pycache__"])
app, disk = modal.App("raidllm-laptops", image=image), modal.Volume.from_name("raidllm-models", create_if_missing=True)
HOME = {"RAIDLLM_HOME": "/models"}
GPU, CORES = "L4", 4                          # cores for each of the four processes: the leader and three laptops
WIFI, CABLE = dict(RAIDLLM_LAT_MS="3", RAIDLLM_MBPS="300"), dict(RAIDLLM_LAT_MS="0.3", RAIDLLM_MBPS="940")

# name: (what to run, settings). RAM is what is free on each laptop. Between the leader and a card
# in the same computer there is no network, so no delay either.
SETS = {
    "no card, Wi-Fi":             ("speed", dict(LANES="2", RAIDLLM_RAM_GB="8", **WIFI)),
    "helper has 4 GB, Wi-Fi":     ("speed", dict(LANES="2", RAIDLLM_RAM_GB="8", CARD="4", **WIFI)),
    "helper has 8 GB, Wi-Fi":     ("speed", dict(LANES="2", RAIDLLM_RAM_GB="8", CARD="8", **WIFI)),
    "helper has 8 GB, cable":     ("speed", dict(LANES="2", RAIDLLM_RAM_GB="8", CARD="8", **CABLE)),
    "leader has 8 GB":            ("speed", dict(LANES="2", RAIDLLM_RAM_GB="8", CARD="7", LEAD="2")),
    "8 chats, no card, Wi-Fi":    ("many", dict(RAIDLLM_RAM_GB="8", LANES="8", CHATS="1 8", FAST="1", **WIFI)),
    "8 chats, leader has 8 GB":   ("many", dict(RAIDLLM_RAM_GB="8", LANES="8", CHATS="1 8", FAST="1", CARD="7", LEAD="2")),
    "the card is lost, Wi-Fi":    ("card", dict(LANES="2", RAIDLLM_RAM_GB="8", CARD="8", **WIFI)),
}


@app.function(volumes={"/models": disk}, cpu=4, memory=16384, timeout=3600, env=HOME)
def models(names):
    """Download once; later runs find them."""
    sys.path.insert(0, "/app")
    from raidllm import fetch
    for n in names:
        for x in (n, fetch.CATALOG[n]["guesser"]):
            fetch.prepare(x, say=lambda s: None)
    disk.commit()


@app.function(volumes={"/models": disk}, gpu=GPU, cpu=CORES, memory=24576, timeout=900, env=HOME)
def card(name):
    """Is it right, and how fast is one layer?"""
    sys.path.insert(0, "/app")
    import torch
    from raidllm import cards, fetch, q4, whole
    from raidllm.model import Config, Drafter, Slice, best_dtype
    torch.set_num_threads(CORES)
    q4.warmup(CORES)
    c, path = cards.find(), fetch.folder(name)
    out = dict(card=torch.cuda.get_device_name(0), torch=torch.__version__, accepted=bool(c))
    if not c:
        k = cards._look()
        try:
            out["check"] = k.check()
        except Exception as e:
            out["error"] = repr(e)[:500]
        return out
    a = Slice(path, 0, 4, 1024, torch.float32)
    b = Slice(path, 0, 4, 1024, torch.float32, card=c, fast=4)
    x = torch.randn(96, a.cfg.d).to(torch.bfloat16)
    y, z = a.forward(x, 0).float(), b.forward(x, 0).float()
    out.update(flip=c.flip, difference=round(float((y - z).norm() / (y - x.float()).norm()), 4), layers=a.cfg.L, card_rate=c.rate)
    alone, both = b.forward(x[:1], 96), b.forward(x[:8], 96)
    out["same alone and together"] = torch.equal(alone[0], both[0])
    for who, m in (("processor", a), ("card", b)):
        for n in (1, 4, 8, 32, 96):
            ts = []
            for _ in range(9 if who == "card" or n < 32 else 3):
                t = time.perf_counter()
                m.forward(x[:n], 96 if n < 32 else 0, [0, 1, 2, 3] * (4 if who == "card" else 1))
                ts.append((time.perf_counter() - t) / (16 if who == "card" else 4) * 1000)
            out[f"{who}: ms a layer for {n}"] = round(sorted(ts)[len(ts) // 2], 3)
    _, sec, more = cards.trial(path)
    out["one attention job for several words"], out["one more word costs, card"], out["one more word costs, processor"] = c.joint, round(more, 3), round(best_dtype(path)[2], 3)
    small = fetch.folder(fetch.CATALOG[name]["guesser"])
    for who, on in (("processor", {}), ("card", dict(card=c, fast=99))):
        m = Slice(small, 0, Config(small).L, 256, torch.float32, **on)
        y = torch.randn(1, m.cfg.d).to(torch.bfloat16)
        m.forward(y, 0)
        out[f"{who}: ms for a guess"] = round(1000 * cards.middle(lambda: m.forward(y, 1)), 2)
    whole.prepare()
    d = Drafter(small, 256).timed()
    out["processor in one go: ms for a guess"] = round(1000 * cards.middle(lambda: d.draft([(0, [1, 2, 3], None)])), 2)
    out.update(jobs(c, a.cfg, b.w[0]))
    return out


def jobs(c, cfg, w):
    """Milliseconds for the single jobs a layer is made of, and whether reading several
    words with one attention job would give the same as reading them one by one."""
    import torch, torch.nn.functional as F
    from raidllm import cards
    kind, h, hd, out = dict(device=c.dev, dtype=c.exact), cfg.h, cfg.hd, {}
    x, kv = torch.randn(8, cfg.d, **kind), torch.randn(2, 1, h, 512, hd, **kind)
    q, mask = torch.randn(1, h, 8, hd, **kind), torch.ones(8, 512, dtype=torch.bool, device=c.dev).tril(504)

    def look(i, m, mask=None):
        return F.scaled_dot_product_attention(q[:, :, i], kv[0][:, :, :m], kv[1][:, :, :m], attn_mask=mask)
    single = lambda: [look(slice(i, i + 1), 505 + i) for i in range(8)]
    for what, f in (("adding", lambda: x[:1] + x[:1]), ("normalising", lambda: F.rms_norm(x[:1], (cfg.d,), w["n1"], cfg.eps)), ("a small matrix", lambda: w["o"].multiply(x[:1])),
                    ("the largest matrix", lambda: w["qkv"].multiply(x[:1])), ("attention for 1", lambda: look(slice(0, 1), 505)), ("attention for 8, one by one", single),
                    ("attention for 8 at once", lambda: look(slice(0, 8), 512, mask))):
        def many():
            for _ in range(50):
                f()
            torch.cuda.synchronize()
        many()
        out["job, ms: " + what] = round(20 * cards.middle(many), 4)
    at_once = look(slice(0, 8), 512, mask)
    out["at once the same as one by one"] = torch.equal(at_once, torch.cat(single(), 2))
    out["at once the same with one mask"] = torch.equal(at_once, torch.cat([look(slice(i, i + 1), 512, mask[i:i + 1]) for i in range(8)], 2))
    return out


@app.function(volumes={"/models": disk}, gpu=GPU, cpu=4 * CORES, memory=49152, timeout=900, env=HOME, max_containers=3)
def laptops(title, name):
    what, env = SETS[title]
    t = time.time()
    try:
        r = subprocess.run([sys.executable, "tests/cluster.py", what], cwd="/app", text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           timeout=600, env=dict(os.environ, MODEL=name, CORES=str(CORES), **env))
        return title, r.returncode, round(time.time() - t), r.stdout
    except subprocess.TimeoutExpired as e:
        return title, "too slow", round(time.time() - t), (e.stdout or b"").decode()


def short(title, code, text):
    """One line that fits on the screen of a phone."""
    found = {}
    for x in text.splitlines():
        if x.startswith("{"):
            x = json.loads(x)
            found.update({{"plain": "word by word", "pipe": "guessing"}.get(x["mode"], x["mode"]): x["tok_s"]} if "mode" in x else {"reading": x["reading_tok_s"]} if "reading_tok_s" in x else
                         {f"{x['chats']} chats": x["words_s_together"]} if "chats" in x else {"pause, s": x["longest_pause"]} if "longest_pause" in x else {})
    return f"{title}\n   " + (", ".join(f"{k} {v}" for k, v in found.items()) or "nothing measured") + ("" if code == 0 else f"  FAILED ({code})")


@app.local_entrypoint()
def main(model="smollm2-1.7b", only=""):
    models.remote([model])
    found = card.remote(model)
    print(json.dumps(found, indent=1), flush=True)
    if only == "card":
        return
    lines = []
    for title, code, sec, text in laptops.starmap([(t, model) for t in SETS if only in t]):
        lines.append(short(title, code, text))
        print(f"\n=== {title} ({model}): exit {code}, {sec} s")
        print("\n".join(x[:300] for x in text.splitlines()[-14:]), flush=True)
    print(f"\n=== In short, words a second ({model})\n" + "\n".join(lines), flush=True)
    print("\n=== In short, milliseconds\n" + "\n".join(f"{k} {v}" for k, v in found.items() if "guess" in k or "one " in k and not k.startswith("job") or "for 1" in k or k.startswith("job") or k.startswith("at once")), flush=True)
