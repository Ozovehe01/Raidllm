"""Makes a small expert model whose right answers are known: every expert is the
original layer of a normal model with its inner order shuffled, and the routing is
random. Whoever computes, stores or adds up something wrongly gets other text.
  python tests/clone.py [experts] [chosen per word]
"""
import json, os, sys
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from safetensors.torch import save_file
from raidllm import fetch
from raidllm.experts import STRIPE
from raidllm.model import Weights, layer_file
from raidllm.q4 import expand, repack

SOURCE, NAME = "smollm2-135m", "clone-135m"


def shrink(x):
    """Plain numbers -> 0..15 with a scale and an offset per 64."""
    g = x.reshape(len(x), -1, 64)
    lo, hi = g.amin(-1), g.amax(-1)
    s = ((hi - lo) / 15).clamp(1e-8).to(torch.bfloat16)
    b = lo.to(torch.bfloat16)
    q = ((g - b.float()[..., None]) / s.float()[..., None]).round().clamp(0, 15).to(torch.uint8).flatten(1)
    return repack((q[:, 0::2] | q[:, 1::2] << 4).contiguous(), s, b)


def make(experts=32, pick=4):
    src, dst, m = fetch.prepare(SOURCE), fetch.folder(NAME), fetch.CATALOG[SOURCE]
    if fetch.manifest(NAME):
        return
    os.makedirs(dst, exist_ok=True)
    rng = torch.Generator().manual_seed(1)
    for i in range(m["shape"]["L"]):
        with Weights(layer_file(src, i)) as f:
            w = {k: expand(f.get(k + ".p"), f.get(k + ".s")) for k in ("q", "k", "v", "o", "gate", "up", "down")}
            out = {k: f.get(k) for k in ("n1", "n2")}
        for k in ("q", "k", "v", "o"):
            out[k + ".p"], out[k + ".sb"] = shrink(w[k])
        out["router"] = torch.randn(experts, m["shape"]["d"], generator=rng) * 0.05
        save_file(out, layer_file(dst, i))
        blobs = []
        for _ in range(experts):
            o = torch.randperm(m["shape"]["ff"], generator=rng)
            ps = [x for y in (w["gate"][o], w["up"][o], w["down"][:, o]) for x in shrink(y)]
            blobs.append(b"".join(x.contiguous().numpy().tobytes() for x in ps))
        for s in range(0, experts, STRIPE):
            open(os.path.join(dst, f"experts-{i:03d}-{s // STRIPE:02d}.bin"), "wb").write(b"".join(blobs[s:s + STRIPE]))
    c = json.load(open(os.path.join(src, "config.json")))
    c.update(num_experts=experts, num_experts_per_tok=pick, moe_intermediate_size=c["intermediate_size"], norm_topk_prob=True)
    json.dump(c, open(os.path.join(dst, "config.json"), "w"))
    for f in fetch.EXTRA:
        open(os.path.join(dst, f), "wb").write(open(os.path.join(src, f), "rb").read())
    fetch.save_manifest(NAME, {f: [os.path.getsize(os.path.join(dst, f)), fetch.sha(os.path.join(dst, f))]
                               for f in sorted(os.listdir(dst)) if f != "manifest.json"})
    mine = os.path.join(fetch.HOME, "catalog.json")
    cat = json.load(open(mine)) if os.path.exists(mine) else {}
    cat[NAME] = dict(m, title="Clone 135M", form="ready", guesser=SOURCE, files=[], hidden=False, note="for tests",
                     shape=dict(m["shape"], experts=experts, pick=pick, eff=m["shape"]["ff"]))
    json.dump(cat, open(mine, "w"), indent=1)


if __name__ == "__main__":
    make(*map(int, sys.argv[1:]))
