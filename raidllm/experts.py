"""Expert ("mixture of experts") layers: which experts a word needs, and who works them out.

In such a model a layer has many experts and each word uses only a few of them.
Experts remember nothing about a conversation, so any computer that has an
expert's weights can do its work at any moment. That makes them ideal for RAID:

  stripe    a fixed group of experts of one layer: what is stored, copied and moved
  Store     the experts this computer has, in RAM or only on disk
  Local     works everything out here
  Shared    also asks the computers that hold a copy, whichever would be done first,
            and somebody else when one does not answer: a loss costs one question
  share     decides who holds what: next to the layer where possible, always twice

Every expert's answer is rounded before it is added up, always in the same order.
So it makes no difference to the result which computer did the work.
"""
import hashlib, itertools, mmap, os, queue, secrets, threading, time
import numpy as np
import torch

from . import net
from .disk import swap

PRIVATE = dict(flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS) if hasattr(mmap, "MAP_PRIVATE") else {}      # Windows needs no flags

STRIPE = 16                                   # experts per stripe
DT = torch.bfloat16


def stripe_file(path, layer, s):
    return os.path.join(path, f"experts-{layer:03d}-{s:02d}.bin")


def stripes(count):
    return (count + STRIPE - 1) // STRIPE


class Store:
    """Expert weights of this computer. An expert that is not in RAM yet is read
    from disk the moment a word needs it, so work never waits for a whole stripe.
    Beyond the budget, the experts that were not needed for longest make room."""

    def __init__(self, path, cfg, budget=None):
        if cfg.form == "deepseek":
            from .deepseek import parts
        else:
            from .q4 import parts
        self.path, self.cfg, self.budget = path, cfg, budget
        self.size = parts(cfg.d, cfg.eff)[1]
        self.ram, self.used, self.lock = {}, 0, threading.Lock()      # (layer, expert): weights, oldest use first
        self.pinned = set()                   # stripes that must stay
        self.late = 0                         # experts that had to be read while a word waited
        self.files = {}

    def on_disk(self, layer, s):
        return os.path.exists(stripe_file(self.path, layer, s))

    def members(self, s):
        return range(s * STRIPE, min(self.cfg.experts, (s + 1) * STRIPE))

    def has(self, layer, s):
        return all((layer, e) in self.ram for e in self.members(s))

    def _read(self, layer, e):
        s, j = divmod(e, STRIPE)
        box = np.frombuffer(mmap.mmap(-1, self.size, **PRIVATE), np.uint8)       # goes back to the system the moment we let go of it
        with open(stripe_file(self.path, layer, s), "rb", buffering=0) as f:
            f.seek(j * self.size)
            view, got = memoryview(box), 0
            while got < self.size:
                r = f.readinto(view[got:])
                if not r:
                    raise EOFError("expert file is cut short")
                got += r
        return box

    def _keep(self, layer, e, box):
        with self.lock:
            if (layer, e) in self.ram:
                return self.ram[layer, e]
            self.ram[layer, e] = box
            self.used += self.size
            self._trim((layer, e))
            return box

    def _trim(self, but=None):
        if self.budget and self.used > self.budget:
            for k in list(self.ram):
                if (k[0], k[1] // STRIPE) not in self.pinned and k != but:
                    del self.ram[k]
                    self.used -= self.size
                    if self.used <= self.budget:
                        break

    def allow(self, budget):
        """From now on, no more than this many bytes."""
        with self.lock:
            self.budget = max(int(budget), 1)
            self._trim()

    def get(self, layer, e):
        box = self.ram.get((layer, e))
        if box is None:
            self.late += 1
            return self._keep(layer, e, self._read(layer, e))
        if self.budget:                       # most recently used goes last
            with self.lock:
                if (layer, e) in self.ram:
                    self.ram[layer, e] = self.ram.pop((layer, e))
        return box

    def load(self, layer, s, stop=lambda: False):
        for e in self.members(s):
            if stop():
                return
            if (layer, e) not in self.ram:
                self._keep(layer, e, self._read(layer, e))

    def drop(self, layer, s):
        with self.lock:
            for e in self.members(s):
                if self.ram.pop((layer, e), None) is not None:
                    self.used -= self.size

    def work(self, layer, y, jobs):
        """jobs: [(expert, rows of y)]. Returns all their answers, in that order."""
        boxes = [self.get(layer, e) for e, _ in jobs]                 # held here while in use
        if self.cfg.form == "deepseek":
            from .deepseek import experts
            return experts([b.ctypes.data for b in boxes], y, [r for _, r in jobs], self.cfg).to(DT)
        from .q4 import experts
        return experts([b.ctypes.data for b in boxes], y, [r for _, r in jobs], self.cfg.d, self.cfg.eff).to(DT)


class Local:
    """Works out every expert on this computer."""

    def __init__(self, store):
        self.store = store

    def load(self, layers):
        c = self.store.cfg
        if not self.store.budget:             # otherwise they come in as they are needed
            for i in layers:
                for s in range(stripes(c.experts)):
                    self.store.load(i, s)

    def drop(self, layer):
        for s in range(stripes(self.store.cfg.experts)):
            self.store.drop(layer, s)

    def work(self, layer, y, jobs):
        return self.store.work(layer, y, jobs)


class _Ask:
    def __init__(self, who, conn, jobs, due):
        self.who, self.conn, self.jobs, self.due = who, conn, jobs, due
        self.t0, self.out, self.late = time.monotonic(), None, 0


class Unwanted(Exception):
    """Whoever wanted this result is gone, or has changed their mind."""


class Shared:
    """Experts worked out by whichever computer will be done first. Because they
    remember nothing, any question can be asked again, to anyone who has a copy."""

    def __init__(self, store, me, route, tell, files, lost=lambda p: False):
        self.store, self.me, self.route, self.tell, self.files, self.lost = store, me, route, tell, files, lost
        self.ram, self.disk = {}, {}          # stripe: ids of the others that have it there
        self.seer = False
        self.asks, self.pulls = queue.Queue(), queue.Queue()
        self.open, self.ids, self.news = {}, itertools.count(1), threading.Condition()
        self.pace, self.trip, self.bad = 1e-3, {}, {}      # seconds per expert and word; per question
        self.hold, self.keep, self.order = [], [], threading.Event()
        self.run, self.first = secrets.token_hex(4), {}    # tells our numbers from those of an earlier session
        self.layers, self.free, self.per = set(), 2e18, 0
        self.unwanted = lambda: False         # asked while waiting for a part that nobody has
        self.closed, self.stats = False, dict(here=0, asked=0, again=0)
        for f in (self._serve, self._give, self._tidy):
            threading.Thread(target=f, daemon=True).start()

    def limit(self, free, per):
        """free: bytes for the model on this computer. per: bytes for a layer without its experts."""
        self.free, self.per = free, per
        self.store.allow(free - max(2, len(self.layers)) * per)

    def load(self, layers):
        """The leader's orders say which experts we hold. The layers themselves take some of the room."""
        self.layers.update(layers)
        self.limit(self.free, self.per)

    def drop(self, layer):
        self.layers.discard(layer)
        self.limit(self.free, self.per)

    def close(self):
        self.closed = True
        self.asks.put(None)
        self.pulls.put(None)
        self.order.set()

    # ---- using experts
    def _where(self, layer, e):
        """(id, seconds before it can start) of everyone who could work this out."""
        k, now = (layer, e // STRIPE), time.monotonic()
        out = [(self.me, 0.0)] if (layer, e) in self.store.ram else []
        ok = [p for p in {*self.ram.get(k, ()), *self.disk.get(k, ())} if self.bad.get(p, 0) < now and not self.lost(p)]
        out += [(p, self.trip.get(p, 1e-3)) for p in self.ram.get(k, ()) if p in ok]
        if not out:                           # nobody has it in RAM: straight from a disk
            out += [(self.me, 2e-3)] if self.store.on_disk(*k) else []
            out += [(p, 5e-3) for p in self.disk.get(k, ()) if p in ok]
        return out or [(p, 0.1) for p in self.disk.get(k, ())]

    def _deal(self, layer, jobs, but=None):
        """Give each job to whoever would finish it first. {id: [index of job]}"""
        busy, out = {}, {}
        for i in sorted(range(len(jobs)), key=lambda i: -len(jobs[i][1])):
            e, rows = jobs[i]
            while not (can := [(p, t) for p, t in self._where(layer, e) if p != but] or self._where(layer, e)):
                if self.closed or self.unwanted():
                    raise Unwanted
                self.tell(dict(t="missing", layer=layer, s=e // STRIPE))
                self.bad.clear()
                time.sleep(0.1)               # a computer with this part has to come back
            wire = 0 if len(can) == 1 else len(rows) * self.store.cfg.d * 4 / 1e8
            p, t = min(can, key=lambda c: busy.get(c[0], c[1]) + (wire if c[0] != self.me else 0))
            busy[p] = busy.get(p, t) + len(rows) * self.pace + (wire if p != self.me else 0)
            out.setdefault(p, []).append(i)
        return out

    def _ask(self, who, layer, y, jobs, idx):
        rows = sorted({r for i in idx for r in jobs[i][1]})
        at, n = {r: j for j, r in enumerate(rows)}, next(self.ids)
        conn, work = self.route(who), sum(len(jobs[i][1]) for i in idx)
        self.open[n] = a = _Ask(who, conn, idx, time.monotonic() + max(0.15, 6 * (self.trip.get(who, 1e-3) + work * self.pace)))
        a.work = work
        conn.send(dict(t="ask", id=n, by=self.me, run=self.run, first=min(list(self.open)), layer=layer, jobs=[[jobs[i][0], [at[r] for r in jobs[i][1]]] for i in idx],
                       n=len(rows)), y[rows])
        self.stats["asked"] += len(idx)
        return n

    def work(self, layer, y, jobs):
        waiting = set()
        try:
            return self._work(layer, y, jobs, waiting)
        finally:
            for n in waiting:
                self.open.pop(n, None)

    def _work(self, layer, y, jobs, waiting):
        dealt, out, mine = self._deal(layer, jobs), [None] * len(jobs), []
        for p, idx in dealt.items():
            if p == self.me:
                mine = idx
            else:
                waiting.add(self._ask(p, layer, y, jobs, idx))
        if mine:
            t0, w = time.monotonic(), sum(len(jobs[i][1]) for i in mine)
            r = self.store.work(layer, y, [jobs[i] for i in mine])
            self.pace += 0.05 * ((time.monotonic() - t0) / w - self.pace)
            for i, x in zip(mine, r.split([len(jobs[i][1]) for i in mine])):
                out[i] = x
            self.stats["here"] += len(mine)
        while any(x is None for x in out):
            if self.closed or self.unwanted():
                raise Unwanted
            with self.news:
                if not any(self.open[n].out is not None or self.open[n].conn.closed for n in waiting):
                    self.news.wait(max(0.001, min(0.05, min(self.open[n].due for n in waiting) - time.monotonic())))
            for n in list(waiting):
                a, now = self.open[n], time.monotonic()
                if isinstance(a.out, torch.Tensor):       # also from one we had given up on
                    for i, x in zip(a.jobs, a.out.split([len(jobs[i][1]) for i in a.jobs])):
                        out[i] = x
                    waiting.discard(n)
                    del self.open[n]
                    continue
                failed = a.out is not None or a.conn.closed
                if not failed and now <= a.due:
                    continue
                if a.out is None:             # silent: leave it alone for a while
                    self.bad[a.who] = now + 2
                else:
                    self.ram = {k: [p for p in v if p != a.who] if k[0] == layer else v for k, v in self.ram.items()}
                if failed:
                    waiting.discard(n)
                    del self.open[n]
                else:                         # its answer still counts, whenever it comes
                    a.due, a.late = now + 2 * (now - a.t0), a.late + 1
                sure = {i for m in waiting if self.open[m].due > now and m != n for i in self.open[m].jobs}
                todo = [i for i in a.jobs if out[i] is None and i not in sure]
                self.stats["again"] += len(todo)
                for p, idx in self._deal(layer, [jobs[i] for i in todo], a.who).items():
                    idx = [todo[i] for i in idx]
                    if p == self.me:
                        r = self.store.work(layer, y, [jobs[i] for i in idx])
                        for i, x in zip(idx, r.split([len(jobs[i][1]) for i in idx])):
                            out[i] = x
                    elif failed or p != a.who or a.late % 3 == 0:     # slow is not lost: ask again rarely
                        if failed and p == a.who:
                            time.sleep(0.02)  # it is gone, and nobody else has it
                        waiting.add(self._ask(p, layer, y, jobs, idx))
        return torch.cat(out)

    # ---- network threads
    def on_msg(self, msg, buf):
        t = msg["t"]
        if t == "ask":
            self.first[msg["by"], msg["run"]] = msg["first"]
            self.asks.put((msg, buf))
        elif t == "pull":
            self.pulls.put(msg)
        elif t in ("did", "piece"):
            a = self.open.get(msg["id"])
            if a is None:
                return                        # somebody else was quicker
            if t == "piece" or msg.get("no"):
                a.out = buf if buf is not None else False
            else:
                a.out = net.unpack(buf, (msg["n"], self.store.cfg.d))
                trip = time.monotonic() - a.t0 - msg["s"]
                self.trip[a.who] = trip if a.who not in self.trip else self.trip[a.who] + 0.1 * (trip - self.trip[a.who])
            with self.news:
                self.news.notify_all()

    # ---- helping others
    def _serve(self):
        while (item := self.asks.get()) is not None:
            m, buf = item
            if m["id"] < self.first[m["by"], m["run"]]:
                continue                      # nobody waits for this one any more
            try:
                if any((m["layer"], e) not in self.store.ram and not self.store.on_disk(m["layer"], e // STRIPE) for e, _ in m["jobs"]):
                    self.route(m["by"]).send(dict(t="did", id=m["id"], no=True))
                    continue
                t0 = time.monotonic()
                r = self.store.work(m["layer"], net.unpack(buf, (m["n"], self.store.cfg.d)), m["jobs"])
                self.route(m["by"]).send(dict(t="did", id=m["id"], n=len(r), s=time.monotonic() - t0), r)
            except (OSError, EOFError):
                self.route(m["by"]).send(dict(t="did", id=m["id"], no=True))

    def _give(self):
        """Pieces of our files, for a computer that is to keep a copy."""
        while (m := self.pulls.get()) is not None:
            if m["file"] in self.files and m["file"].startswith("experts-") and 0 < m["n"] <= 1 << 20:
                try:
                    with open(os.path.join(self.store.path, m["file"]), "rb") as f:
                        f.seek(m["off"])
                        self.route(m["by"]).send(dict(t="piece", id=m["id"]), f.read(m["n"]))
                except OSError:
                    self.route(m["by"]).send(dict(t="piece", id=m["id"]))

    # ---- holding what the leader asks for
    def orders(self, msg):
        key = lambda x: tuple(map(int, x.split("-")))
        self.ram = {key(k): [p for p in v if p != self.me] for k, v in msg["ram"].items()}
        self.disk = {key(k): [p for p in v if p != self.me] for k, v in msg["disk"].items()}
        self.seer = msg.get("seer") == self.me                 # do we work out the layer that guesses
        self.hold, self.keep = [tuple(k) for k in msg["hold"]], [tuple(k) for k in msg["keep"]]
        self.store.pinned = set(self.hold)
        self.order.set()

    def inventory(self):
        c = self.store.cfg
        every = [(l, s) for l in range(c.L + c.ahead) for s in range(stripes(c.experts))]
        return dict(ram=[k for k in every if self.store.has(*k)], disk=[k for k in every if self.store.on_disk(*k)])

    def _tidy(self):
        while True:
            self.order.wait()
            self.order.clear()
            if self.closed:
                return
            try:
                self._collect()
            except (OSError, EOFError, AttributeError):       # disk trouble, or the leader just left
                self.closed or time.sleep(0.5)
                self.order.set()

    def _collect(self):
        """Work through the leader's orders; new ones interrupt."""
        told = 0
        for k in self.hold + self.keep:
            if self.closed or self.order.is_set():
                break
            if not self.store.on_disk(*k) and not self._fetch(*k):
                self.order.wait(0.5)          # try again, perhaps from someone else
                self.order.set()
                continue
            if k in self.store.pinned:
                self.store.load(*k)
            if time.monotonic() - told > 0.3:
                self.tell(dict(t="held", **self.inventory()))
                told = time.monotonic()
        self.tell(dict(t="held", **self.inventory()))

    def _fetch(self, layer, s):
        """Copy one stripe from another computer, checked before it is used."""
        path = stripe_file(self.store.path, layer, s)
        name, (size, digest) = os.path.basename(path), self.files[os.path.basename(path)]
        for who in self.disk.get((layer, s), ()):
            sha, at, open_, BIT = hashlib.sha256(), 0, [], 256 << 10
            with open(path + ".part", "wb") as f:
                while at < size or open_:
                    while at < size and len(open_) < 4:
                        n = next(self.ids)
                        self.open[n] = _Ask(who, self.route(who), (), time.monotonic() + 5)
                        self.open[n].conn.send(dict(t="pull", id=n, by=self.me, file=name, off=at, n=min(BIT, size - at)))
                        open_.append(n)
                        at += BIT
                    a = self.open[open_[0]]
                    with self.news:
                        while a.out is None and not a.conn.closed and time.monotonic() < a.due and not self.closed:
                            self.news.wait(0.05)
                    if not a.out:
                        break
                    f.write(a.out)
                    sha.update(a.out)
                    del self.open[open_.pop(0)]
            for n in open_:
                self.open.pop(n, None)
            if not open_ and at >= size and sha.hexdigest() == digest:
                swap(path + ".part", path)
                return True
            os.remove(path + ".part")
        return False


def share(homes, room, size, layers, per, ram, disk, heir):
    """Decide who holds which stripe. homes: id for every layer; room: bytes each id
    can give; ram, disk: {id: stripes there now}; heir: who would take over a layer.
    Returns (hold, keep, short): stripes in RAM and stripes on disk only, for each id,
    and how many stripes fit in nobody's RAM."""
    left, own = dict(room), {}
    hold, keep = {i: [] for i in room}, {i: [] for i in room}
    every, spill, short = [(l, s) for s in range(per) for l in range(layers)], [], 0
    for k in every:                           # next to its layer: no network needed
        h = homes[k[0]]
        if left[h] >= size:
            own[k], left[h] = h, left[h] - size
        else:
            spill.append(k)
    for k in spill:                           # otherwise wherever there is most room
        can = [i for i in room if left[i] >= size]
        if can:
            i = max(can, key=lambda i: (k in ram[i], left[i], k in disk[i]))
            own[k], left[i] = i, left[i] - size
        else:
            short += 1
    for k in every:
        if k in own:
            hold[own[k]].append(k)
    if len(room) > 1:
        for k in every:                       # the copy: in RAM where there is still room
            others = [i for i in room if i != own.get(k)]
            can = [i for i in others if left[i] >= size]
            if can and k in own:
                i = max(can, key=lambda i: (i == heir[k[0]], k in ram[i], k in disk[i], left[i]))
                left[i] -= size
                hold[i].append(k)
            else:                             # or on disks, evenly: everyone helps to rebuild
                n = 1 if k in own else 2
                for i in sorted(others, key=lambda i: (k not in disk[i], len(keep[i])))[:n]:
                    keep[i].append(k)
    return hold, keep, short


def mix(y, router, cfg, layer, pool, seen=None, chosen=None):
    """One expert layer: y (words, d) -> (words, d). chosen: how much of which experts, if that is known."""
    n, k, y = len(y), cfg.pick, y.to(DT)      # what a helper receives is exactly what we use ourselves
    v, ids = chosen or route(y, router, cfg)
    if seen is not None:
        seen(layer, ids)
    jobs, _, back = deal(ids)
    out = pool.work(layer, y, jobs)
    return (out[back].view(n, k, -1).float() * v[..., None]).sum(1)


def route(y, router, cfg):
    """Which experts each word needs, and how much of each."""
    v, ids = (y.double() @ router.T).float().softmax(-1).topk(cfg.pick)
    ids, order = ids.sort(-1)
    v = v.gather(1, order)
    return v / v.sum(-1, keepdim=True) if cfg.norm_pick else v, ids


def deal(ids):
    """Everything one expert has to do, side by side: ([(expert, words)], the words of all
    of them in a row, where in that row the first word finds its first expert, and so on)."""
    flat = ids.flatten()
    by = flat.argsort(stable=True)
    which, counts = flat[by].unique_consecutive(return_counts=True)
    rows = by // ids.shape[1]
    back = torch.empty_like(by)
    back[by] = torch.arange(len(by))
    return [(e, r.tolist()) for e, r in zip(which.tolist(), rows.split(counts.tolist()))], rows, back
