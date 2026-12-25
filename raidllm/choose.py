"""Which models fit the devices that are here right now, and how well."""
import shutil
from . import fetch
from .head import NoRoom, _As, arrange, fits, heirs, split, took
from .worker import usable

OK, TIGHT, NO = "ok", "tight", "no"
CALL = 0.3                                    # ms to start the work of one layer on a graphics card


class _D:
    """Stand-in for a device, with the capacity it would have for one model."""

    def __init__(self, id, cap, ms):
        self.id, self.cap, self.ms, self.fit, self.room, self.dense, self.size = id, cap, ms, None, 0, 0, 0
        self.fast, self.fms, self.lo, self.hi = 0, 0.0, 0, 0


def weigh(name, devices, ctx, main_free_disk, running=None, lanes=1):
    """devices: [(info, is_main)]. info comes from each device's own report.
    lanes: how many conversations have to fit at the same time."""
    m = fetch.CATALOG[name]
    L, per, params = m["shape"]["L"], fetch.layer_ram(m, ctx * lanes), fetch._params(m)
    share, sims, why = fetch.share_size(m) + fetch.lead_size(m), [], None
    for i, (info, is_main) in enumerate(devices):
        room = usable(info["ram"] - (fetch.head_ram(m, ctx) if is_main else 0))
        cap = int(min(L, room // per))
        part = share
        if "experts" in m["shape"]:           # it stores what it holds, and copies of about as much
            part = min(share, 2 * room)
        if not is_main and part - info["stored"].get(name, 0) > info["disk"] * 0.95:
            cap = room = 0                    # cannot store its copy of the model
            info = dict(info, card=None)
        d = _D(i, cap, 1.2 * params / max(info["rate"], 1) * 1000)
        d.lead = int(min(L, max(0, room - fetch.head_ram(m, ctx)) // per))      # its layers if it had to lead as well
        if "experts" in m["shape"]:
            d.dense = per - fetch.experts_ram(m)
            d.size, d.every = fetch.experts_ram(m), [(0, 0)]
            d.fit, d.room, d.cap = cap, room, int(min(L, room // d.dense))
            d.lead = int(min(L, max(0, room - fetch.head_ram(m, ctx)) // d.dense))
            c = info.get("card")
            if c and not c["shared"] and m.get("form") != "deepseek":      # a second copy of whole layers. See cards.Shelf
                d.fms = 1.2 * params / max(c["rate"], 1) * 1000 + 2 * CALL
                d.fast = int(min(d.cap, c["ram"] // (1.12 * per))) if d.fms < d.ms else 0
        elif info.get("card"):
            c = info["card"]
            d.fast = int(min(L, c["ram"] // (0.65 * params + (per - fetch.weight(m) * params) / 2)))
            d.fms = 1.2 * params / max(c["rate"], 1) * 1000 + CALL
            if d.fms >= d.ms:
                d.fast = 0
            elif not c["shared"]:
                d.cap, d.lead = min(L, cap + d.fast), min(L, d.lead + d.fast)
            d.fast = min(d.fast, d.cap)
        sims.append(d)
    out = dict(name=name, title=m["title"], note=m.get("note", ""), ready=name == running or fetch.complete(name),
               download=fetch.download_size(m), need=L * per + fetch.head_ram(m, ctx))
    if not out["ready"]:
        biggest = max((s for f, s, _ in m["files"]), default=0)
        own = share + m["shape"]["vocab"] * m["shape"]["d"] * 2.625 + biggest
        if own > main_free_disk * 0.95:
            why = f"needs {own / 1e9:.0f} GB of free disk here"
    try:
        p = split(sims, L)
    except NoRoom:
        return dict(out, state=NO, why=why or "too big for these devices")
    if why:
        return dict(out, state=NO, why=why)
    others = [d for d, (_, is_main) in zip(sims, devices) if not is_main and d.cap]
    if "experts" in m["shape"]:               # without one of them, half may come from disks
        total = sum(d.room for d in sims)
        out["safe"] = bool(others) and all(total - d.room >= L * per / 2 for d in others)
        out["disk"] = max(0, round(1 - total / (L * per), 2))
    else:
        total = sum(d.cap for d in sims)
        out["safe"] = bool(others) and all(total - d.cap >= L for d in others)
    used = {d.id for d, _, _ in p}
    out["quick"] = _quick(p, [m for _, m in devices], [d for d in sims if d.id not in used and d.cap])
    stages = [took(hi - lo, d) / 1000 for d, lo, hi in p]
    # About three tokens land between wrong guesses; a wrong guess costs one full
    # pass. The main device also does the guessing and the final scoring.
    rate = next((i["rate"] for i, is_main in devices if is_main), max(i["rate"] for i, _ in devices))
    rate = max([rate] + [i["card"]["rate"] for i, is_main in devices if is_main and i.get("card")])
    g, last = fetch.CATALOG.get(m["guesser"]), m["shape"]["vocab"] * m["shape"]["d"] / rate
    if g:
        guess = (g["shape"]["L"] * fetch._params(g) + g["shape"]["vocab"] * g["shape"]["d"]) / 2 / rate
        out["speed"] = 3 / (sum(stages) + max(stages) + 3 * guess + last)
    else:                                     # nobody guesses: word after word
        out["speed"] = 1 / (sum(stages) + last)
    out["uses"] = len(p)
    return dict(out, state=OK if out["speed"] >= 2 else TIGHT)


def _quick(p, mains, idle=()):
    """How many of the devices could be lost without reading the conversations again:
    their neighbours have room for their layers. Without the main device, the largest of
    the others also has to lead."""
    p, n = arrange(p), 0
    for i, (d, _, _) in enumerate(p):
        ds, spare = [_As(*x) for x in p], [_As(x, 0, 0) for x in idle]
        if mains[d.id]:
            x, y = max([(x, y) for x, (y, _, _) in zip(ds, p) if y is not d] + list(zip(spare, idle)), key=lambda x: x[1].lead, default=(None, None))
            if not x or y.lead < x.n:         # it cannot even keep its own
                continue
            x.cap = y.lead
        n += fits(heirs(ds, i, spare))
    return n


def options(devices, ctx, home=None, running=None):
    disk = shutil.disk_usage(home or fetch.HOME).free
    return [weigh(n, devices, ctx, disk, running) for n, m in fetch.CATALOG.items() if not m.get("hidden")]


def lanes(name, devices, ctx, most=8):
    """How many conversations at once there is room for, without giving up safety, or more
    than half of the speed: on a graphics card they take the place of layers."""
    one, card = weigh(name, devices, ctx, 1e18, name), any(i.get("card") for i, _ in devices)

    def bare(x):                              # devices that nobody could replace at once
        return x.get("uses", 0) - x.get("quick", 0)
    for n in range(most, 1, -1):
        x = weigh(name, devices, ctx, 1e18, name, n)
        if x["state"] != NO and x["safe"] >= one.get("safe", False) and x.get("disk", 0) <= one.get("disk", 0) and bare(x) <= bare(one) \
                and (x["speed"] >= 0.5 * one["speed"] if card else x["uses"] <= one["uses"]):
            return n
    return 1


def recommend(opts):
    """The smartest one that is comfortable, preferring one that survives a loss."""
    fit = [o for o in opts if o["state"] != NO]
    for test in (lambda o: o["state"] == OK and o["safe"], lambda o: o["state"] == OK):
        good = [o for o in fit if test(o)]
        if good:
            return good[-1]
    return max(fit, key=lambda o: o["speed"]) if fit else None


def table(opts, best, devices):
    lend = sum(usable(i["ram"]) for i, _ in devices) / 1e9
    n = len(devices)
    rows = [f"Your {n} device{'s' if n > 1 else ''} can lend {lend:.1f} GB of memory together.", ""]
    wide = max(len(o["title"]) for o in opts) + 2
    for i, o in enumerate(opts, 1):
        if o["state"] == NO:
            tail = o["why"]
        else:
            words = o["speed"] * 0.75
            pace = f"{words:.0f}" if words >= 1.5 else f"{words:.1f}"
            tail = f"{o['note']}; roughly {pace} word{'' if pace == '1' else 's'} a second"
            if n > 1:
                tail += "; survives losing a device" if o["safe"] else "; NOT protected if a device leaves"
        got = "downloaded" if o["ready"] else f"{o['download'] / 1e9:.1f} GB download"
        rows.append(f"{'>' if o is best else ' '} {i:>2}. {o['title']:<{wide}}{o['need'] / 1e9:5.1f} GB   {got:<18} {tail}")
    return "\n".join(rows)
