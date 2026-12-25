"""The model catalog: what can be downloaded, how big it is, and preparing it.

Models are downloaded piece by piece, checked against pinned checksums,
compressed, and split into one file per layer. Each downloaded piece is deleted
once used, so a 16 GB model never needs 16 GB of disk.
"""
import hashlib, json, os, re, sys, time, urllib.request
import torch
from safetensors.torch import save_file

from .disk import swap

HOME = os.environ.get("RAIDLLM_HOME", os.path.join(os.path.expanduser("~"), ".raidllm"))
CATALOG = json.load(open(os.path.join(os.path.dirname(__file__), "catalog.json")))
if os.path.exists(os.path.join(HOME, "catalog.json")):        # models you prepared yourself
    CATALOG.update(json.load(open(os.path.join(HOME, "catalog.json"))))
NAMES = {"input_layernorm": "n1", "post_attention_layernorm": "n2", "self_attn.q_norm": "qn",
         "self_attn.k_norm": "kn", "self_attn.q_proj": "q", "self_attn.k_proj": "k", "self_attn.v_proj": "v",
         "self_attn.o_proj": "o", "mlp.gate_proj": "gate", "mlp.up_proj": "up", "mlp.down_proj": "down",
         "mlp.gate": "router", "mlp.switch_mlp.gate_proj": "gate", "mlp.switch_mlp.up_proj": "up",
         "mlp.switch_mlp.down_proj": "down"}


def folder(name):
    return os.path.join(HOME, "models", name)


# ---- sizes, known before anything is downloaded
def _params(m):
    """Numbers in one layer that are read for every word."""
    c = m["shape"]
    if m.get("form") == "deepseek":
        return c["dense"] + 3 * c["d"] * c["pick"] * c["eff"]
    return 2 * c["d"] * c["hd"] * (c["h"] + c["kvh"]) + 3 * c["d"] * (c["pick"] * c["eff"] if "experts" in c else c["ff"])


def _stored(m):
    """Numbers in one layer altogether: in an expert model, most rest at any moment."""
    c = m["shape"]
    return _params(m) + (3 * c["d"] * c["eff"] * (c["experts"] - c["pick"]) if "experts" in c else 0)


def weight(m):
    """Bytes per number."""
    return dict(ready=0.5625, deepseek=0.53125)[m["form"]] if m.get("form") else 0.625 if m["q4"] else 2


def layer_ram(m, ctx):
    """RAM for one layer: weights plus conversation memory."""
    c = m["shape"]
    if m.get("form") == "deepseek":           # what every word reads has a byte for each number
        return c["dense"] + experts_ram(m) + 2 * c["kvh"] * c["hd"] * ctx * 2
    return _stored(m) * weight(m) + 2 * c["kvh"] * c["hd"] * ctx * (4 if m["q4"] else 2)


def experts_ram(m):
    """RAM for all experts of one layer."""
    c = m["shape"]
    return 3 * c["d"] * c["eff"] * c["experts"] * weight(m)


def share_size(m):
    """What every device has to store on disk."""
    return (m["shape"]["L"] + m["shape"].get("ahead", 0)) * layer_ram(m, 0)


def _quick(m):
    """What the leader needs to guess with the model's own layer for it: a small copy of the last table, and two matrices."""
    s = m["shape"]
    return (s["vocab"] * 0.625 + 2 * s["d"]) * s["d"] if s.get("ahead") else 0


def lead_size(m):
    """Extra disk that lets a device stand in for the main one."""
    s, g = m["shape"], CATALOG.get(m["guesser"])
    if not g:
        return s["vocab"] * s["d"] * 4 + _quick(m)
    return s["vocab"] * s["d"] * 2.625 + share_size(g) + g["shape"]["vocab"] * g["shape"]["d"] * 2.625


def head_ram(m, ctx):
    """Extra RAM on the main device: output layer plus the guessing model."""
    total = 0
    if m["guesser"] is None:                  # words it copied from the text are its only guesses
        return m["shape"]["vocab"] * m["shape"]["d"] * 2 + _quick(m)
    for x in (m, CATALOG[m["guesser"]]):
        total += x["shape"]["vocab"] * x["shape"]["d"] * (0.625 if x["q4"] else 2)
    return total + x["shape"]["L"] * layer_ram(x, ctx)


def download_size(m):
    return sum(size for file, size, _ in m["files"] if file.endswith(".safetensors"))


# ---- downloading
def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(8 << 20):
            h.update(b)
    return h.hexdigest()


_drawn = [0.0]


watch = [lambda label, got, size: None]       # the chat page shows progress too


def bar(label, got, size, t0, done=0):
    watch[0](label, got, size)
    if got < size and time.monotonic() - _drawn[0] < 0.25:
        return
    _drawn[0] = time.monotonic()
    speed = (got - done) / 1e6 / max(time.time() - t0, 0.01)
    print(f"\r  {label}: {100 * got // size}%  {got / 1e6:.0f} of {size / 1e6:.0f} MB  {speed:.0f} MB/s   ",
          end="", flush=True)


def _token(repo):
    u = f"https://auth.docker.io/token?service=registry.docker.io&scope=repository:{repo}:pull"
    return json.load(urllib.request.urlopen(u, timeout=30))["token"]


def _download(repo, file, size, digest, to, label):
    """Resumes after interruptions; the result always matches the checksum."""
    part = to + ".part"
    if os.path.exists(to):
        return
    for attempt in range(8):
        try:
            at = os.path.getsize(part) if os.path.exists(part) else 0
            if at < size:
                rq = urllib.request.Request(f"https://registry-1.docker.io/v2/{repo}/blobs/sha256:{digest}")
                # not forwarded when the registry redirects to its file host
                rq.add_unredirected_header("Authorization", "Bearer " + _token(repo))
                rq.add_header("Range", f"bytes={at}-")
                t0 = time.time()
                with urllib.request.urlopen(rq, timeout=60) as r, open(part, "ab") as f:
                    if at and r.status != 206:
                        f.truncate(0)
                        at = 0
                    got = at
                    while b := r.read(1 << 20):
                        f.write(b)
                        got += len(b)
                        if size > 5e6:
                            bar(label, got, size, t0, at)
                if size > 5e6:
                    print()
            if os.path.getsize(part) >= size:
                if sha(part) == digest:
                    return swap(part, to)
                os.remove(part)
                raise OSError("the file arrived damaged")
        except OSError as e:
            print(f"\n  Trying again ({e})", file=sys.stderr)
            time.sleep(2 + attempt * 3)
    raise SystemExit("The download keeps failing. Check your internet connection and run this again; "
                     "it continues where it stopped.")


# ---- preparing
EXTRA = ("head.safetensors", "tokenizer.json")      # needed only by a device that leads
LEADS = EXTRA + ("guess.safetensors",)             # and this one, if the model has it


def manifest(name):
    """{file: [size, checksum]} of a prepared model, or None."""
    p = os.path.join(folder(name), "manifest.json")
    if not os.path.exists(p):
        return None
    m = json.load(open(p))
    new = [f for f in EXTRA if f not in m]
    if new:                                   # prepared by an earlier version
        m.update({f: [os.path.getsize(os.path.join(folder(name), f)), sha(os.path.join(folder(name), f))] for f in new})
        save_manifest(name, m)
    return m


def save_manifest(name, m):
    p = os.path.join(folder(name), "manifest.json")
    try:
        if json.load(open(p)) == json.loads(json.dumps(m)):
            return                            # nothing new
    except (OSError, ValueError):
        pass
    part = f"{p}.{os.getpid()}"
    with open(part, "w") as f:
        json.dump(m, f)
    swap(part, p)


def layers_only(m):
    return {f: v for f, v in m.items() if f not in LEADS}


def must(files):
    """What a device needs before it can start. Experts arrive while it works."""
    return [f for f in files if not f.startswith("experts-")]


def complete(name):
    m = manifest(name)
    return m is not None and all(os.path.exists(os.path.join(folder(name), f)) for f in m)


def safe(name, files):
    """File names come from another device: nothing outside the model's folder."""
    return bool(re.fullmatch(r"[a-z0-9][a-z0-9.-]*", name)) and all(
        f in LEADS or re.fullmatch(r"config\.json|layer-\d{3}\.safetensors|experts-\d{3}-\d{2}\.bin", f) for f in files)


def _write(path, file, tensors):
    p = os.path.join(path, file)
    save_file({k: v.contiguous() for k, v in tensors.items()}, p + ".part")
    swap(p + ".part", p)


def _outputs(f, m):
    """The files made from one group of tensors."""
    if f.startswith("experts-") and not f.endswith(".bin"):
        from .experts import stripes
        return [f"{f}-{s:02d}.bin" for s in range(stripes(m["shape"]["experts"]))]
    return [f]


def _join(ts):
    """Published 4-bit pieces (weight, scales, biases) of each matrix, put together."""
    from .q4 import repack
    out = {}
    for k in {k.split("/")[0] for k in ts}:
        if k + "/scales" not in ts:
            out[k] = ts[k].float()
        elif k == "router":                   # 8-bit and tiny: kept as plain numbers
            w = ts[k].contiguous().view(torch.uint8).float().view(*ts[k + "/scales"].shape, -1)
            out[k] = (w * ts[k + "/scales"].float()[..., None] + ts[k + "/biases"].float()[..., None]).flatten(1)
        else:
            out[k + ".p"], out[k + ".sb"] = repack(ts[k], ts[k + "/scales"], ts[k + "/biases"])
    return out


def _write_experts(path, f, ts):
    """One file per stripe, each expert in one piece: gate, up, down."""
    from .experts import STRIPE
    t = _join(ts)
    pieces = [t[k + x].contiguous().view(torch.uint8).numpy() for k in ("gate", "up", "down") for x in (".p", ".sb")]
    for s in range((len(pieces[0]) + STRIPE - 1) // STRIPE):
        p = os.path.join(path, f"{f}-{s:02d}.bin")
        with open(p + ".part", "wb") as o:
            for e in range(s * STRIPE, min(len(pieces[0]), (s + 1) * STRIPE)):
                for x in pieces:
                    o.write(x[e].tobytes())
        swap(p + ".part", p)


def _pack(tensors, q4):
    from .q4 import compress
    out = {}
    for k, w in tensors.items():
        if k in ("n1", "n2", "qn", "kn", "norm"):
            out[k] = w.float()
        elif q4 and k != "embed":
            out[k + ".p"], out[k + ".s"] = compress(w)
        else:
            out[k] = w.to(torch.bfloat16)
    return out


def _target(t, form=None, L=0):
    """Which output file and short name a downloaded tensor belongs to, or None."""
    if form == "deepseek":
        from .deepseek import target
        return target(t, L)
    t, kind = t.removeprefix("model.").rsplit(".", 1)
    kind = "" if kind == "weight" else "/" + kind
    if t.startswith("layers."):
        _, i, rest = t.split(".", 2)
        return (f"experts-{int(i):03d}" if "switch_mlp" in rest else f"layer-{int(i):03d}.safetensors"), NAMES[rest] + kind
    return "head.safetensors", {"embed_tokens": "embed", "norm": "norm", "lm_head": "out"}[t] + kind


def prepare(name, say=print):
    """Download, check, compress and split a model. Safe to interrupt."""
    from .model import Config, Weights
    if complete(name):
        return folder(name)
    m, path = CATALOG[name], folder(name)
    raw = os.path.join(path, "raw")
    os.makedirs(raw, exist_ok=True)
    files = {f: (s, d) for f, s, d in m["files"]}
    for f in files:
        if not f.endswith(".safetensors"):
            _download(m["repo"], f, *files[f], os.path.join(path, f), f)
    c, want, form = Config(path), m["shape"], m.get("form")
    if [c.d, c.L, c.ff, c.h, c.kvh, c.hd, c.experts] != [want.get(k, 0) for k in ("d", "L", "ff", "h", "kvh", "hd", "experts")]:
        raise SystemExit(f"{name}: the catalog does not match the model")
    idx = os.path.join(path, "model.safetensors.index.json")
    shards = [f for f in files if f.endswith(".safetensors")]
    where = json.load(open(idx))["weight_map"] if os.path.exists(idx) else None
    parts, expect = {}, {}

    def expected(names):
        for f, k in filter(None, (_target(t, form, c.L) for t in names)):
            expect.setdefault(f, set()).add(k)

    def missing(f):
        return not all(os.path.exists(os.path.join(path, x)) for x in _outputs(f, m))
    if where:
        expected(where)
    for n, sh in enumerate(shards):
        if where and not any(s == sh and (to := _target(t, form, c.L)) and missing(to[0]) for t, s in where.items()):
            continue                          # everything in this piece is already done
        local = os.path.join(raw, sh)
        _download(m["repo"], sh, *files[sh], local, f"{m['title']}, part {n + 1} of {len(shards)}")
        with Weights(local) as w:
            if not where:
                expected(w.meta)
            for (f, k), t in sorted((to, t) for t in w.meta if (to := _target(t, form, c.L))):
                if missing(f):
                    parts.setdefault(f, {})[k] = w.get(t)
                    if set(parts[f]) == expect[f]:
                        ts = parts.pop(f)
                        if form == "deepseek":
                            from . import deepseek
                            if f.startswith("experts-"):
                                with open(os.path.join(path, f + ".part"), "wb") as o:
                                    o.write(deepseek.expert_file(ts))
                                swap(os.path.join(path, f + ".part"), os.path.join(path, f))
                            else:
                                _write(path, f, deepseek.keep(ts))
                        elif f.startswith("experts-"):
                            _write_experts(path, f, ts)
                        elif m.get("form") == "ready":
                            _write(path, f, _join(ts))
                        else:
                            if f == "head.safetensors" and m["q4"] and "out" not in ts:
                                ts["out"] = ts["embed"]  # shared table: compress a copy for output
                            _write(path, f, _pack(ts, m["q4"]))
                        print(f"\r  Compressing: {f.split('.')[0]}   ", end="", flush=True)
                        watch[0]("Compressing", 0, 0)
        print()
        os.remove(local)
    say("  Checking...")
    out = {f: [os.path.getsize(os.path.join(path, f)), sha(os.path.join(path, f))]
           for f in sorted(os.listdir(path))
           if f == "config.json" or f in LEADS or re.fullmatch(r"layer-\d+\.safetensors|experts-[\d-]+\.bin", f)}
    n = m["shape"].get("ahead", 0)
    if len(out) != (m["shape"]["L"] + n) * (1 + (len(_outputs("experts-", m)) if "experts" in m["shape"] else 0)) + 3 + n:
        raise SystemExit("The model is incomplete. Run this again.")
    save_manifest(name, out)
    return path
