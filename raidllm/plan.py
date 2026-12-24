"""What a group of laptops can run together, worked out before anybody brings one.

Everything follows from two facts about a laptop: how much memory it can lend, and how
fast it reads that memory. A model with experts reads only a few of them for each word,
and an expert is a small piece, so a layer can be cut into pieces of a few megabytes."""
import random, re, time
from . import fetch

# Sizes from the makers' papers. x and r: bytes per number in the experts and in the rest,
# as published. kv: bytes one conversation needs per token. lookup: numbers in a table of
# which each word reads a few rows, so that it can stay on disk.
GIANTS = {
    "deepseek-v4.1-flash": dict(title="DeepSeek V4.1 Flash", L=40, d=5120, ff=2304, experts=384, used=6, total=552e9,
                                active=16e9, lookup=196e9, x=0.5625, r=1, kv=890, source="arXiv 2609.19969"),
}
SYSTEM = 4e9                                  # what the system and open programs keep
WIRE = dict(cable=(0.3e-3, 110e6), wifi=(3e-3, 40e6))     # seconds one way; bytes a second (Wi-Fi: for all together)
GUESSED = 30                                  # GB a second, for a laptop nobody has measured


def giant(name):
    if name in GIANTS:
        return dict(GIANTS[name], runs=False)
    m = fetch.CATALOG[name]
    s = m["shape"]
    head, x = s["vocab"] * s["d"], fetch.weight(m)
    if m.get("form") == "deepseek":           # the expert that every word uses counts as rest: it cannot be cut off
        one, head = 3 * s["d"] * s["eff"], 2 * s["vocab"] * s["d"]                # two bytes for each number in its two tables
        return dict(title=m["title"], L=s["L"], d=s["d"], ff=s["eff"], experts=s["experts"], used=s["pick"], common=0, wide=4,
                    total=s["L"] * (s["dense"] + s["experts"] * one) + 2 * head, active=s["L"] * (s["dense"] + s["pick"] * one) + head,
                    lookup=0, x=x, r=1, kv=4 * s["hd"] * s["L"], runs=True)
    if "experts" in s:
        rest, one = 2 * s["d"] * s["hd"] * (s["h"] + s["kvh"]) + s["d"] * s["experts"], 3 * s["d"] * s["eff"]
        return dict(title=m["title"], L=s["L"], d=s["d"], ff=s["eff"], experts=s["experts"], used=s["pick"], common=0,
                    total=s["L"] * (rest + s["experts"] * one) + 2 * head, active=s["L"] * (rest + s["pick"] * one) + head,
                    lookup=0, x=x, r=x, kv=2 * s["kvh"] * s["hd"] * s["L"] * 4, runs=True)
    # without experts a whole layer is one piece
    layer = fetch._params(m)
    return dict(title=m["title"], L=s["L"], d=s["d"], ff=0, experts=0, used=0, total=s["L"] * layer + head, active=s["L"] * layer + head,
                lookup=0, x=x, r=x, kv=2 * s["kvh"] * s["hd"] * s["L"] * (4 if m["q4"] else 2), runs=True)


class Laptop:
    def __init__(self, gb, speed=None):
        from .worker import usable
        self.gb, self.speed, self.known = gb, (speed or GUESSED) * 1e9, bool(speed)
        self.room = usable(max(0, gb * 1e9 - SYSTEM))


def laptops(words):
    """'20x16 5x32@60' means 20 laptops of 16 GB, and 5 of 32 GB that read 60 GB a second."""
    out = []
    for w in words:
        m = re.fullmatch(r"(?:(\d+)x)?(\d+(?:\.\d+)?)(?:@(\d+(?:\.\d+)?))?", w.lower().replace("gb", ""))
        if not m:
            raise ValueError(f"'{w}' is not understood. Write 20x16 for 20 laptops with 16 GB each.")
        out += [Laptop(float(m[2]), float(m[3]) if m[3] else None) for _ in range(int(m[1] or 1))]
    return out


def shared(m):
    """How many experts of a layer every word uses, besides the chosen ones."""
    return m.get("common", 1 if m["experts"] else 0)


def need(m, chats, ctx):
    """Bytes of memory for the model and the conversations."""
    e = m["L"] * (m["experts"] + shared(m)) * 3 * m["d"] * m["ff"]
    return e * m["x"] + (m["total"] - e) * m["r"] + chats * ctx * m["kv"]


def place(m, group, chats, ctx):
    """Pour the layers into the laptops, piece by piece, each filled to the same level.
    Returns, for every layer, [(laptop, experts it holds)]; the first one also does the rest
    of the layer. None if it does not fit."""
    e = 3 * m["d"] * m["ff"] * m["x"]
    alone = (need(m, chats, ctx) - m["L"] * m["experts"] * e) / m["L"]        # what cannot be cut up
    level, total = need(m, chats, ctx), sum(p.room for p in group)
    while level <= total * 1.0001:
        left, out, i = [p.room * level / total for p in group], [], 0
        for _ in range(m["L"]):
            while i < len(group) and left[i] < alone:
                i += 1
            if i == len(group):
                break
            left[i] -= alone
            row, todo = [[i, 0]], m["experts"]
            while todo and i < len(group):
                n = min(todo, int(left[i] // e))
                if n:
                    if row[-1][0] != i:
                        row.append([i, 0])
                    row[-1][1] += n
                    left[i], todo = left[i] - n * e, todo - n
                if todo:
                    i += 1
            if todo:
                break
            out.append(row)
        else:
            return out
        level *= 1.01                         # pieces do not fill a laptop to the last byte
    return None


def pace(m, group, layers, net):
    """(words' tokens a second for one chat, for everybody together), without guessing ahead."""
    e, wait, wire = 3 * m["d"] * m["ff"] * m["x"], *WIRE[net]
    rest = (m["active"] - m["L"] * (m["used"] + shared(m)) * 3 * m["d"] * m["ff"]) * m["r"] / m["L"]
    rnd, busy, port, one, msg, at = random.Random(0), [0] * len(group), [0] * len(group), 0, m["d"] * 2, None
    for row in layers:
        lead = row[0][0]
        fixed = (rest + shared(m) * e) / group[lead].speed
        slowest = 0
        for _ in range(200 if m["experts"] else 0):       # which experts a word needs is close to chance
            got = [0] * len(row)
            for j in rnd.choices(range(len(row)), [n for _, n in row], k=m["used"]):
                got[j] += 1
            slowest += max(g * e / group[i].speed + (0 if i == lead else 2 * wait) for g, (i, _) in zip(got, row)) / 200
        busy[lead] += fixed
        for i, n in row:
            busy[i] += m["used"] * n / max(m["experts"], 1) * e / group[i].speed
            if i != lead:
                port[lead] += 2 * msg; port[i] += 2 * msg
        if at not in (None, lead):
            hop = msg * m.get("wide", 1)
            one += wait + hop / wire
            port[at] += hop; port[lead] += hop
        at, one = lead, one + fixed + slowest
    if len(group) > 1:
        one += wait
    air = max(port) / wire if net == "cable" else sum(port) / wire       # a radio channel is shared
    return 1 / one, 1 / max(max(busy), air)


def judge(m, group, chats, ctx, net):
    out = dict(need=need(m, chats, ctx), room=sum(p.room for p in group), fits=False, safe=False)
    layers = place(m, group, chats, ctx)
    if layers:
        big = max(range(len(group)), key=lambda i: group[i].room)
        one, everyone = pace(m, group, layers, net)
        out.update(fits=True, one=one, all=everyone, layers=layers, safe=place(m, group[:big] + group[big + 1:], chats, ctx) is not None,
                   used=len({i for row in layers for i, _ in row}))
    return out


def more(m, group, chats, ctx, test, most=2000):
    """How many more laptops like the most common one until test(group) holds."""
    kind = max({(p.gb, p.speed) for p in group}, key=lambda k: sum((p.gb, p.speed) == k for p in group))
    like = next(p for p in group if (p.gb, p.speed) == kind)
    if like.room <= (need(m, chats, ctx) if not m["experts"] else 0) / m["L"]:
        return None, like
    lo, hi = 0, most
    if not test(group + [like] * hi):
        return None, like
    while lo < hi:
        mid = (lo + hi) // 2
        lo, hi = (lo, mid) if test(group + [like] * mid) else (mid + 1, hi)
    return lo, like


def measure():
    """GB of weights this computer reads a second, in a matrix far bigger than its caches."""
    import torch
    from . import q4
    from .__main__ import cores
    torch.set_num_threads(cores())
    q4.warmup(cores())
    m, x = q4.Q4(torch.randint(0, 255, (16384, 16384), dtype=torch.uint8), torch.rand(16384, 1024)), torch.randn(1, 32768)
    m.multiply(x)
    ts = []
    for _ in range(7):
        t = time.perf_counter()
        m.multiply(x)
        ts.append(time.perf_counter() - t)
    return 16384 * 32768 * 0.625 / sorted(ts)[3] / 1e9


def show(name, group, chats, ctx, net, say=print):
    m = giant(name)
    j = judge(m, group, chats, ctx, net)
    gb = lambda b: f"{b / 1e9:.0f} GB" if b >= 1e10 else f"{b / 1e9:.1f} GB"
    n = len(group)
    say(f"\n{m['title']} on {n} laptop{'s' * (n > 1)}, {chats} chat{'s' * (chats > 1)} at a time\n")
    say(f"  Memory needed     {gb(j['need'])}")
    say(f"  Memory they lend  {gb(j['room'])}  (each keeps {SYSTEM / 1e9:.0f} GB for its system and a quarter of what is left)")
    test = lambda key: more(m, group, chats, ctx, lambda g: (judge(m, g, chats, ctx, net) if key == "safe" else dict(fits=place(m, g, chats, ctx)))[key])
    fit, like = (0, None) if j["fits"] else test("fits")
    if not j["fits"]:
        say("\n  Does not fit. " + (f"Bring {fit} more laptop{'s' * (fit > 1)} with {like.gb:g} GB." if fit is not None else
                                    f"Laptops with {like.gb:g} GB are too small to hold a piece of it."))
    if not j["safe"] and fit is not None:
        k, like = test("safe")
        if k:
            say(f"  To go on when one laptop leaves: {k} more with {like.gb:g} GB.")
    if j["fits"]:
        if j["safe"]:
            say("  Any one laptop may leave: the others have room for its part.")
        if m["experts"] or not m["runs"]:
            share = (j["need"] + m["lookup"]) / n
            say(f"  On each disk      about {gb(share * (2 if j['safe'] else 1))}" + (", its own part and a copy of another" if j["safe"] else ""))
        else:                                 # so that anybody can take over any layer
            c = fetch.CATALOG[name]
            say(f"  On each disk      {gb(fetch.share_size(c) + fetch.lead_size(c))}, the whole model")
        if m["lookup"]:
            say(f"                    ({gb(m['lookup'])} of the model is a lookup table that stays on disk)")
        say(f"  Cut into          {m['L']} layers" + (f" of {m['experts']} experts, {3 * m['d'] * m['ff'] * m['x'] / 1e6:.0f} MB each" if m["experts"] else ""))
        say(f"\n  Estimated speed, without guessing ahead, over {'cable' if net == 'cable' else 'Wi-Fi'}:")
        say(f"    one chat        {j['one']:.1f} tokens a second")
        say(f"    all together    {j['all']:.0f} tokens a second at most, with {max(1, round(j['all'] / j['one']))} or more chats at once")
        if not all(p.known for p in group):
            say(f"  Assumes {GUESSED} GB a second for laptops nobody measured. Run raidllm plan --measure on each.")
    if not m["runs"]:
        say(f"\n  raidllm cannot run this model yet. The sizes are from {m['source']}.")
    return j


def run(o):
    if o.measure:
        import psutil
        gb = round(psutil.virtual_memory().total / 2 ** 30)
        print("Measuring how fast this computer reads its memory...")
        return print(f"This computer: {gb}@{measure():.0f}\nGive that to whoever makes the plan: raidllm plan MODEL --laptops {gb}@{measure():.0f} ...")
    if not o.model or not o.laptops:
        names = list(GIANTS) + [k for k, m in fetch.CATALOG.items() if not m.get("hidden")]
        return print("Say which model and which laptops, for example:\n\n    raidllm plan deepseek-v4.1-flash --laptops 30x16 5x32\n\nModels: " + ", ".join(names))
    if o.model not in GIANTS and o.model not in fetch.CATALOG:
        return print(f"No model called {o.model}. There are: " + ", ".join(list(GIANTS) + [k for k, m in fetch.CATALOG.items() if not m.get("hidden")]))
    try:
        group = laptops(o.laptops)
    except ValueError as e:
        return print(e)
    show(o.model, group, max(1, o.chats), o.context, o.network)
