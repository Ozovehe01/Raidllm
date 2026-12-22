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

# name: (what to run, settings). RAM is what is free on each laptop.
SETS = {
    "no card, Wi-Fi":              ("speed", dict(LANES="2", RAIDLLM_RAM_GB="8", **WIFI)),
    "one RTX with 4 GB, Wi-Fi":    ("speed", dict(LANES="2", RAIDLLM_RAM_GB="8", CARD="4", **WIFI)),
    "one RTX with 8 GB, Wi-Fi":    ("speed", dict(LANES="2", RAIDLLM_RAM_GB="8", CARD="8", **WIFI)),
    "leader has the 8 GB, Wi-Fi":  ("speed", dict(LANES="2", RAIDLLM_RAM_GB="8", CARD="7", LEAD="2", **WIFI)),
    "leader has the 8 GB, cable":  ("speed", dict(LANES="2", RAIDLLM_RAM_GB="8", CARD="7", LEAD="2", **CABLE)),
    "eight chats, no card":        ("many", dict(RAIDLLM_RAM_GB="8", LANES="8", CHATS="1 8", FAST="1", **WIFI)),
    "eight chats, 8 GB":           ("many", dict(RAIDLLM_RAM_GB="8", LANES="8", CHATS="1 8", FAST="1", CARD="7", LEAD="2", **WIFI)),
    "the card is lost":            ("card", dict(LANES="2", RAIDLLM_RAM_GB="8", CARD="8", **WIFI)),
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
    from raidllm import cards, fetch, q4
    from raidllm.model import Slice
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


@app.local_entrypoint()
def main(model="smollm2-1.7b", only=""):
    models.remote([model])
    print(json.dumps(card.remote(model), indent=1), flush=True)
    if only == "card":
        return
    for title, code, sec, text in laptops.starmap([(t, model) for t in SETS if only in t]):
        print(f"\n=== {title} ({model}): exit {code}, {sec} s")
        print("\n".join(x[:300] for x in text.splitlines()[-14:]), flush=True)
