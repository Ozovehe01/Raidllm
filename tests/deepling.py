"""Makes a very small model that is built and published exactly like DeepSeek V4, with
random weights. What it writes means nothing, but every number in it can be checked.
  python tests/deepling.py [folder]        writes the published form there
"""
import hashlib, json, os, sys
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from safetensors.torch import save_file

NAME, SOURCE = "deepling", "smollm2-135m"
D, HEAD, H, SHD, SH, RANK, G, OR, FF, E, PICK, VOCAB = 512, 128, 8, 128, 4, 128, 2, 64, 256, 128, 4, 49152
RATIOS = [0, 0, 4, 128, 4, 128, 4, 0]
CONFIG = dict(model_type="deepseek_v4", hidden_size=D, num_hidden_layers=len(RATIOS), num_attention_heads=H, num_key_value_heads=1,
              head_dim=HEAD, qk_rope_head_dim=64, rms_norm_eps=1e-6, moe_intermediate_size=FF, n_routed_experts=E, n_shared_experts=1,
              num_experts_per_tok=PICK, num_hash_layers=3, o_groups=G, o_lora_rank=OR, q_lora_rank=RANK, sliding_window=128,
              index_n_heads=SH, index_head_dim=SHD, index_topk=24, hc_mult=4, hc_sinkhorn_iters=20, hc_eps=1e-6, routed_scaling_factor=1.5,
              num_nextn_predict_layers=1, swiglu_limit=10.0, rope_theta=10000, compress_rope_theta=160000, compress_ratios=RATIOS + [0], vocab_size=VOCAB,
              rope_scaling=dict(beta_fast=32, beta_slow=1, factor=16, original_max_position_embeddings=65536, type="yarn"))


def pieces():
    """The published pieces, layer by layer: [{name: numbers}]."""
    g = torch.Generator().manual_seed(4)

    def some(*shape, by=1.0):
        return torch.randn(*shape, generator=g) * by

    def half(*shape, by=None):
        return (some(*shape) * (by or shape[-1] ** -0.5)).to(torch.bfloat16)

    def power(like, *shape):                  # scales are powers of two, stored as their exponent
        return (torch.full(shape, 127 + like) + torch.randint(-1, 2, shape, generator=g)).to(torch.uint8).view(torch.float8_e8m0fnu)

    def eighth(name, r, c):
        return {name + ".weight": some(r, c).to(torch.float8_e4m3fn), name + ".scale": power(-round(torch.log2(torch.tensor(float(c))).item() / 2), r // 128, c // 128)}

    def fourth(name, r, c):
        return {name + ".weight": torch.randint(0, 256, (r, c // 2), generator=g).to(torch.uint8).view(torch.int8),
                name + ".scale": power(-1 - round(torch.log2(torch.tensor(float(c))).item() / 2), r, c // 32)}
    out = [{"embed.weight": half(VOCAB, D, by=1)}]
    for i, ratio in enumerate(RATIOS + [0]):  # the last one only guesses
        t, p = {}, f"layers.{i}." if i < len(RATIOS) else "mtp.0."
        for n in ("attn", "ffn"):
            t.update({p + f"hc_{n}_fn": some(24, 4 * D, by=0.05), p + f"hc_{n}_scale": some(3).abs(), p + f"hc_{n}_base": some(24)})
            t[p + n + "_norm.weight"] = (1 + 0.2 * some(D)).to(torch.bfloat16)
        t.update({p + "attn.attn_sink": some(H), p + "attn.q_norm.weight": (1 + 0.2 * some(RANK)).to(torch.bfloat16),
                  p + "attn.kv_norm.weight": (1 + 0.2 * some(HEAD)).to(torch.bfloat16)})
        for n, r, c in (("wq_a", RANK, D), ("wq_b", H * HEAD, RANK), ("wkv", HEAD, D), ("wo_a", G * OR, H * HEAD // G), ("wo_b", D, G * OR)):
            t.update(eighth(p + "attn." + n, r, c))
        for n, size in (("attn.compressor", HEAD),) * bool(ratio) + (("attn.indexer.compressor", SHD),) * (ratio == 4):
            wide = size * (2 if ratio == 4 else 1)
            t.update({p + n + ".ape": some(ratio, wide), p + n + ".wkv.weight": half(wide, D), p + n + ".wgate.weight": half(wide, D),
                      p + n + ".norm.weight": (1 + 0.2 * some(size)).to(torch.bfloat16)})
        if ratio == 4:
            t.update(eighth(p + "attn.indexer.wq_b", SH * SHD, RANK))
            t[p + "attn.indexer.weights_proj.weight"] = half(SH, D)
        for k, r, c in (("w1", FF, D), ("w2", D, FF), ("w3", FF, D)):
            t.update(eighth(p + "ffn.shared_experts." + k, r, c))
            for e in range(E):
                t.update(fourth(p + f"ffn.experts.{e}.{k}", r, c))
        t[p + "ffn.gate.weight"] = half(E, D)
        if i < 3:
            t[p + "ffn.gate.tid2eid"] = torch.rand(VOCAB, E, generator=g).topk(PICK).indices
        else:
            t[p + "ffn.gate.bias"] = some(E, by=0.1)
        out.append(t)
    guess = out.pop()
    out.append({"norm.weight": torch.ones(D).to(torch.bfloat16), "head.weight": half(VOCAB, D, by=0.2), "hc_head_fn": some(4, 4 * D, by=0.05),
                "hc_head_scale": some(1).abs(), "hc_head_base": some(4)})
    guess.update({f"mtp.0.{n}.weight": (1 + 0.2 * some(D)).to(torch.bfloat16) for n in ("enorm", "hnorm", "norm")})
    guess.update({**eighth("mtp.0.e_proj", D, D), **eighth("mtp.0.h_proj", D, D), "mtp.0.hc_head_fn": some(4, 4 * D, by=0.05),
                  "mtp.0.hc_head_scale": some(1).abs(), "mtp.0.hc_head_base": some(4)})
    return out + [guess]


def publish(to):
    """Files as the makers publish them. Returns [(name, size, checksum)]."""
    os.makedirs(to, exist_ok=True)
    ps, where, files = pieces(), {}, ["config.json", "model.safetensors.index.json"]
    for n, t in enumerate(ps):
        f = f"model-{n + 1:05d}-of-{len(ps):05d}.safetensors"
        save_file({k: v.contiguous() for k, v in t.items()}, os.path.join(to, f))
        where.update(dict.fromkeys(t, f))
        files.append(f)
    json.dump(CONFIG, open(os.path.join(to, "config.json"), "w"))
    json.dump(dict(weight_map=where), open(os.path.join(to, "model.safetensors.index.json"), "w"))
    return [(f, os.path.getsize(os.path.join(to, f)), hashlib.sha256(open(os.path.join(to, f), "rb").read()).hexdigest()) for f in files]


def make():
    """Prepare it like a downloaded model, from the published form."""
    import shutil, tempfile
    from raidllm import fetch
    if fetch.manifest(NAME):
        return
    src, tmp = fetch.prepare(SOURCE), tempfile.mkdtemp(dir=os.environ.get("TMPDIR"))
    files = publish(tmp)
    words = os.path.join(src, "tokenizer.json")
    shutil.copy(words, tmp)
    files.append(("tokenizer.json", os.path.getsize(words), fetch.sha(words)))
    c = fetch.CATALOG[SOURCE]
    entry = dict(title="Deepling", repo="", end=c["end"], prefix="", q4=True, form="deepseek", guesser=None, files=files, note="for tests",
                 shape=dict(d=D, L=len(RATIOS), ahead=1, ff=FF, h=H, kvh=1, hd=(D + 2 * HEAD + SHD) // 2, vocab=VOCAB, experts=E, pick=PICK, eff=FF, dense=2.4e6))
    fetch.CATALOG[NAME], real = entry, fetch._download
    fetch._download = lambda repo, f, size, digest, to, label: shutil.copy(os.path.join(tmp, f), to)
    try:
        fetch.prepare(NAME)
    finally:
        fetch._download = real
        shutil.rmtree(tmp)
    mine = os.path.join(fetch.HOME, "catalog.json")
    cat = json.load(open(mine)) if os.path.exists(mine) else {}
    cat[NAME] = dict(entry, files=[])
    json.dump(cat, open(mine, "w"), indent=1)


if __name__ == "__main__":
    publish(sys.argv[1]) if sys.argv[1:] else make()
