"""The device you type on: tokens, guessing, verification, and the RAID logic.

One thread (the engine) runs everything here except the network readers, which
only record what arrived.

Several conversations are answered at once, each in its own lane (see model.py). While
one computer works on the words of some, the next one works on those of others, so
nobody waits. Guessed words fill the gaps that remain, and ride along with the others.
"""
import hashlib, math, os, queue, secrets, threading, time
import torch
from copy import copy
from itertools import permutations
from . import cards, experts, fetch, net
from .worker import runs
from .succession import spare
from .model import BLOCK, Copier, Drafter, ahead, block, choose, ends

CHUNK, SIP = 4 * BLOCK, BLOCK                 # words read at once: alone, and while others get answers


class Dead(Exception):
    """A device vanished, or a connection between two devices broke."""


class NoRoom(Exception):
    """The remaining devices cannot hold the model."""


class Moved(Exception):
    """Another device leads from now on. args[0] describes it."""


class _Gone:
    """Stands in for the connection of a device that did not follow."""
    ip, closed, backlog, id = "0.0.0.0", True, 0, ""

    def send(self, *a):
        pass

    def close(self):
        pass


class Watch:
    """A device that keeps a copy of our state and could replace us."""

    def __init__(self, conn, uid, name, port):
        ip = net.my_ip() if conn.ip.startswith("127.") else conn.ip
        self.conn, self.uid, self.name, self.addr = conn, uid, name, (ip, port)
        self.able, self.seen, self.sent, self.has = False, time.monotonic(), None, {}


class Dev:
    def __init__(self, id, conn, name, port, info, uid=None):
        ip = net.my_ip() if conn.ip.startswith("127.") else conn.ip
        self.id, self.conn, self.name, self.addr, self.uid = id, conn, name, (ip, port), uid
        self.lo = self.hi = 0
        self.ms, self.cap, self.info = 1.0, 0, info       # ms: for a layer on its processor
        self.fast, self.fms, self.more = 0, 0.0, 0.0      # layers that fit on its graphics card, ms for one there, and what one more word adds
        self.each = 0.25                      # what one more word adds on its processor, compared to the first
        self.links, self.progress, self.failed, self.direct = set(), None, None, True
        self.seen, self.gap, self.gone = time.monotonic(), 0.0, False
        self.keep_log, self.last = False, {}
        self.room = self.dense = self.size = 0            # experts: bytes for them, per layer without them, per stripe
        self.fit, self.ram, self.disk, self.told = None, set(), set(), None
        self.sees = False                     # has the layer that guesses

    def experts(self, m):
        """What it says it holds of an expert model."""
        self.ram, self.disk = {tuple(k) for k in m.get("ram", ())}, {tuple(k) for k in m.get("disk", ())}
        for k in ("room", "dense", "size", "fit"):
            if k in m:
                setattr(self, k, m[k])

    def heard(self):
        now = time.monotonic()
        self.gap = max(now - self.seen, self.gap * 0.995)   # slowly forget old hiccups
        self.seen = now

    def spare(self, L, old, new, saved):
        """What it could hold if the memory of conversations took less room.
        old, new: bytes for a layer. saved: the difference. Returns {name: value}."""
        if self.fit is None:
            return dict(cap=min(L, int(self.cap * old // new)), fast=min(L, int(self.fast * old // new)))
        free, dense = self.room + 2 * self.dense, self.dense - saved
        whole = dense + sum(1 for k in self.every if k[0] == 0) * self.size
        return dict(dense=dense, room=free - 2 * dense, fit=int(min(L, free // whole)), cap=int(min(L, self.cap * self.dense // dense)))

    @property
    def n(self):
        return self.hi - self.lo


HOP = 3                                       # ms from one device to the next


def on_card(d):
    return getattr(d, "fast", 0)


def took(n, d):
    """Milliseconds for n layers on d: the first ones are on its graphics card."""
    f = min(n, on_card(d))
    return n * d.ms if not f else f * d.fms + (n - f) * d.ms


def cost(n, d):
    """Cost of n layers on d; impossible beyond its memory. Experts that do not fit
    next to their layer have to be asked for elsewhere."""
    fit = getattr(d, "fit", None)
    return took(n, d) + (max(0, n - fit) / 2 * d.ms if fit is not None else 0) if n <= d.cap else 1e9 + n


def strain(parts, card):
    """What a division costs. parts: [(device, how many layers)]. Among equals it is the
    slowest one that holds up all others. With a graphics card among them it matters
    more how long a word takes on its way through everyone."""
    costs = [cost(n, d) for d, n in parts if n]
    return sum(costs) + max(costs) + HOP * (len(costs) - 1) if card else max(costs)


RISK = 1.15                                   # one device less that nobody could replace is worth 15% of speed


def plan(devs, L):
    """Give layers one at a time to whoever would still finish first, but graphics
    cards are filled before any processor gets one. Not everyone may get a layer."""
    devs = [d for d in devs if d.cap > 0]
    if sum(d.cap for d in devs) < L:
        raise NoRoom
    n = {d.id: 0 for d in devs}
    for _ in range(L):
        d = min((d for d in devs if n[d.id] < min(on_card(d), d.cap)), key=lambda d: took(n[d.id] + 1, d), default=None) \
            or min((d for d in devs if n[d.id] < d.cap), key=lambda d: took(n[d.id] + 1, d))
        n[d.id] += 1
    out, at = [], 0
    for d in devs:
        if n[d.id]:
            out.append((d, at, at + n[d.id]))
            at += n[d.id]
    return out


def split(devs, L):
    """plan(), or for an expert model: whole layers if they fit somewhere; if not,
    layers go where the memory is, and experts wherever there is room."""
    devs = [d for d in devs if d.cap > 0]
    if not devs or devs[0].fit is None:
        return plan(devs, L)
    if sum(d.fit for d in devs) >= L:
        whole = [_As(d, 0, 0) for d in devs]
        for w, d in zip(whole, devs):
            w.cap, w.dev = d.fit, d
        return [(w.dev, lo, hi) for w, lo, hi in plan(whole, L)]
    per = sum(1 for k in devs[0].every if k[0] == 0) * devs[0].size + devs[0].dense
    have = sum(d.room for d in devs)
    if have < L * per / 2:                    # with less than half in RAM, disks would be the bottleneck
        raise NoRoom
    want = {d.id: min(d.cap, L * d.room / have) for d in devs}
    for d in devs:                            # not worth a stop on the way: experts only
        if want[d.id] < min(1, L / len(devs) / 2):
            want[d.id] = -L
    n = {i: int(max(w, 0)) for i, w in want.items()}
    while sum(n.values()) < L:
        can = [d for d in devs if n[d.id] < d.cap]
        if not can:
            raise NoRoom
        n[max(can, key=lambda d: want[d.id] - n[d.id]).id] += 1
    out, at = [], 0
    for d in devs:
        if n[d.id]:
            out.append((d, at, at + n[d.id]))
            at += n[d.id]
    return out


def heirs(devs, i, idle=()):
    """Who adopts device i's layers: its neighbours, cut where it hurts least. If they
    cannot, one of the idle ones, which have no layers of their own, or as few of them
    as have the room together."""
    hs = _next(devs, i)
    if not fits(hs):
        n, lo = devs[i].hi - devs[i].lo, devs[i].lo
        able = sorted((d for d in idle if getattr(d, "fit", None) is None), key=lambda d: (-d.cap, d.id))
        one = [d for d in able if d.cap >= n]
        if one:
            return [(min(one, key=lambda d: (took(n, d), d.id)), lo, lo + n)]
        for k in range(2, len(able) + 1):
            if sum(d.cap for d in able[:k]) >= n:
                return [(d, lo + a, lo + b) for d, a, b in plan(able[:k], n)]
    return hs


def _next(devs, i):
    d, up = devs[i], devs[i - 1] if i else None
    dn = devs[i + 1] if i + 1 < len(devs) else None
    if up and dn:
        mid = min(range(d.lo, d.hi + 1), key=lambda m: (
            max(cost(m - up.lo, up), cost(dn.hi - m, dn)), abs(2 * m - d.lo - d.hi)))
        return [(h, a, b) for h, a, b in ((up, d.lo, mid), (dn, mid, d.hi)) if a < b]
    h = up or dn
    return [(h, d.lo, d.hi)] if h else []


def fits(hs):
    return bool(hs) and all(h.n + b - a <= h.cap for h, a, b in hs)


class _As:
    """A device as it would be with layers [lo, hi)."""

    def __init__(self, d, lo, hi):
        self.id, self.lo, self.hi, self.n, self.ms, self.cap = d.id, lo, hi, hi - lo, d.ms, d.cap
        self.fit, self.fast, self.fms, self.dev = getattr(d, "fit", None), on_card(d), getattr(d, "fms", 0), d


def weak(layout, main=None, idle=()):
    """How many devices of [(dev, lo, hi)] could not be replaced by their neighbours or
    an idle one. The main device does not count: without it there is no cluster."""
    ds = [_As(*x) for x in layout if x[1] < x[2]]
    idle = [_As(d, 0, 0) for d in idle]
    return sum(d.id != main and not fits(heirs(ds, i, idle)) for i, d in enumerate(ds))


def arrange(p, main=None):
    """Same share for everyone, but in the order that leaves the fewest exposed."""
    if len(p) > 6 or not weak(p, main):
        return p
    best = None
    for order in permutations(p):
        at, q = 0, []
        for d, lo, hi in order:
            q.append((d, at, at + hi - lo))
            at += hi - lo
        w = weak(q, main)
        if best is None or w < best[0]:
            best = (w, q)
        if w == 0:
            break
    return best[1]


def _odds(row, y):
    """How likely the chosen token was, and what else was: [p, [[token, p], ...]]."""
    p = row.softmax(-1)
    v, ids = p.topk(5)
    return [round(float(p[y]), 3), [[i, round(q, 3)] for q, i in zip(v.tolist(), ids.tolist()) if i != y and q > 0.02]]


def _same(a, b):
    """Length of the common start of two lists."""
    n = min(len(a), len(b))
    if a[:n] == b[:n]:
        return n
    return next(i for i in range(n) if a[i] != b[i])


class Lane:
    """One conversation in the memory of the model. It stays after its answer, so that
    the next question only needs its new words read.
    T: its words, or None if another leader had it and we only know its fingerprints
    C: for each word the devices have in memory, the generation that wrote it"""

    def __init__(self, i, ctx):
        self.i, self.at, self.ver = i, i * ctx, 0
        self.clear()

    def clear(self):
        self.T, self.C, self.prints, self.who, self.salt = [], [], [], None, b""
        self.on, self.halt, self.guess, self.sent, self.gen, self.used = False, False, [], 0, 0, 0.0
        self.deep = []                        # for each guess: how many in a row it was, from what is certain
        self.out_of_room = False              # its place is gone: this answer has to wait for another
        self.reading, self.turn, self.asked = None, 0.0, 0
        self.ver += 1

    def start(self, T, C, who, salt, goal, mode, k, eos, emit, taste, odds, said):
        self.T, self.C, self.who, self.salt, self.goal = T, C, who, salt, goal
        self.mode, self.k, self.eos, self.emit, self.taste, self.odds = mode, k, eos, emit, taste, [] if odds else None
        self.plan, self.copies, self.tried = None, (-1, False), {}           # see Head._plan, Head._copies and Head._hopes
        self.on, self.halt, self.begin, self.reused = True, False, len(T), len(C)
        self.asked = len(T) - said - 1        # up to here it is read in blocks; the rest was, or will be, written word by word
        self.stamps, self.stats, self.t_start = [], dict(chunks=0, misses=0, guessed=0, accepted=0), time.monotonic()
        self.t_first = self.t_end = None
        self._print = hashlib.blake2b(key=salt, digest_size=12)
        self._printed, self.prints = 0, []
        self.stamp()

    def stamp(self):
        """Note a fingerprint of the words so far. Without the salt, which its owner
        has, nobody can tell from it what the words are."""
        self._print.update(b"".join(t.to_bytes(4, "big") for t in self.T[self._printed:]))
        self._printed = len(self.T)
        self.prints = self.prints[:1] + self.prints[1:][-8:] + [[len(self.T), self._print.hexdigest()]]
        self.ver += 1

    def covers(self, prompt, salt):
        """How much of this prompt is in memory here."""
        most = min(len(self.C), len(prompt) - 1)
        if self.T is not None:
            return min(most, _same(self.T, prompt))
        for n, x in reversed(self.prints):
            if n <= len(prompt):
                words = b"".join(t.to_bytes(4, "big") for t in prompt[:n])
                if hashlib.blake2b(words, key=salt, digest_size=12).hexdigest() == x:
                    return min(most, n)
        return 0

    @property
    def out(self):
        return self.T[self.begin:]

    @property
    def place(self):
        """The next place whose result decides something."""
        return len(self.T) - 1


class Head:
    """door: how others reach this device. original: the main device people paired
    with, as opposed to one standing in for it."""

    def __init__(self, door, ctx=4096, mirror=True, timeout=1.0, say=lambda s: None, original=True, term=1, lanes=1):
        self.door, self.uid, self.ctx, self.mirror_on = door, door.uid, ctx, mirror
        self.lanes, self.many = [Lane(i, ctx) for i in range(lanes)], True
        self.original, self.term, self.slept, self.moved = original, term, False, None
        self.timeout, self.say = timeout + 2 * net.LAT, say
        self.ends = self.drafter = self.current = None
        self.inq, self.acks, self.arrivals = queue.Queue(), queue.Queue(), queue.Queue()
        self.pause = 0.0                      # no work is moved before this time
        self.known, self.nid, self.mid, self.lock = {}, 0, 0, threading.RLock()
        self.secret = secrets.token_bytes(32)
        self.epoch, self.gen, self.suspect = 0, 0, None
        self.devs, self.spares, self.events, self.joining = [], [], [], None
        self.flight, self.frame, self.lane = {}, 0, self.lanes[0]        # flight: {frame: (does it only read, lanes in it)}
        self.exposed, self.calm = [], -1
        self.seer, self.hints, self.hint, self.blind = None, queue.Queue(), 0, 0.0           # who works out the layer that guesses, and its answers
        self.guards, self.standing = {}, set()                # who has the copies of whose layers: {id: [(device, lo, hi)]}; the idle ones among them
        self.watch, self.version, self.redo = {}, 0, False
        self.had = 0                          # how many lanes there were before memory ran short
        self.every, self.short, self.safety = [], 0, None
        self.wish = None                      # (newcomer, lo, hi) while it collects its experts
        self.stirred, self.tended = False, 0.0            # who holds which experts may need a new look
        self.expect, self.names = {}, {}
        self.tick = lambda: None
        self.stop = False
        self.port = door.port

    def open(self):
        """Let others in."""
        self.door.head = self
        threading.Thread(target=self._heartbeat, daemon=True).start()

    def is_local(self, d):
        return d.uid == self.uid

    def beacon(self):
        """What the local network may know about us."""
        with self.lock:
            others = {d.uid for d in list(self.known.values()) if not d.gone and not self.is_local(d)}
        return dict(name=self.door.name, cluster=self.cluster, uid=self.uid, term=self.term,
                    machines=1 + len(others), steady=self.original and not self.slept)

    @property
    def cluster(self):
        return self.uid if self.original else self.door.cluster

    # ---- being replaceable: a live copy of our state on every able device
    def _able(self):
        return [w for w in list(self.watch.values()) if w.able and not w.conn.closed]

    def _ranked(self):
        cap = {d.uid: d.cap for d in list(self.known.values())}
        return sorted(self._able(), key=lambda w: (-cap.get(w.uid, 0), w.uid))

    def _line(self):
        """Tell everyone who comes after us, strongest first."""
        order = [dict(uid=w.uid, name=w.name, addr=w.addr) for w in self._ranked()]
        me = dict(uid=self.uid, name=self.door.name, addr=(net.my_ip(), self.port))
        for x in list(self.known.values()) + list(self.watch.values()):
            mine = order
            if x.uid == self.uid and self.original and self.door.trusted:   # our own helper cannot work these out
                mine = [dict(c, key=self.door.key_for(c["uid"]).hex()) for c in order if self.door.trusted.key(c["uid"])]
            x.conn.send(dict(t="line", order=mine, term=self.term, leader=me))
        protect = bool(order)
        if protect != getattr(self, "covered", False):
            self.covered = protect
            self.redo = True                  # our own layers now need copies too, or no longer

    def _replicate(self):
        """Tell each follower what changed: which memory is whose. The words themselves
        stay here and with the person who asked."""
        if not self.current:
            return
        for w in list(self.watch.values()):
            now, full = (self.version, self.gen, self.term, self.many), w.sent is None or w.sent[0] != self.version
            if full:
                w.has = {}
            news = {}
            for l in self.lanes:
                ver, C = w.has.get(l.i, (None, []))
                if ver != l.ver:
                    j = _same(C, l.C)
                    news[l.i] = [j, runs(l.C[j:]), l.prints, l.asked]
                    w.has[l.i] = l.ver, l.C[:]
            if not news and now == w.sent:
                continue
            m = dict(t="state", term=self.term, gen=self.gen, leader=self.uid, many=self.many, lanes=news)
            if full:
                m.update(epoch=self.epoch, mid=self.mid, model=self.model, ctx=self.ctx, count=len(self.lanes), nid=self.nid,
                         layout=[dict(id=d.id, uid=d.uid, name=d.name, lo=d.lo, hi=d.hi, cap=d.cap, ms=d.ms, fast=d.fast, fms=d.fms, more=d.more, each=d.each,
                                      keep_log=d.keep_log, addr=d.addr, room=d.room, dense=d.dense, size=d.size,
                                      fit=d.fit, guards=[(h.id, lo, hi) for h, lo, hi in self.guards.get(d.id, ())])
                                 for d in self.devs + [d for d in self.spares if d.fit is None and not self.is_dead(d)]])
            w.conn.send(m)
            w.sent = now

    def resume(self, rep, gone=None):
        """Take over from a copy of the previous leader's state. gone: its uid, if
        it is lost with everything it held."""
        t0 = time.monotonic()
        self.model, self.ctx, self.mid, self.epoch, self.gen = (rep[k] for k in ("model", "ctx", "mid", "epoch", "gen"))
        self._lanes(rep["count"])
        self.many = rep["many"]
        for i, (C, prints, asked) in rep["lanes"].items():
            l = self.lanes[i]
            l.T, l.C, l.prints, l.asked, l.used = None, list(C), prints, asked, time.monotonic()
        entry, self.target = fetch.CATALOG[self.model], fetch.folder(self.model)
        self.nid, self.eos = rep["nid"] + 100, entry["end"]
        self.expect = {x["uid"]: x for x in rep["layout"]}
        room = spare(self.model, self.ctx, self.size, sum(x["hi"] - x["lo"] for x in rep["layout"] if x["uid"] == self.uid))
        self.current = self._describe()
        self.open()                           # the others arrive while we load
        self._own(entry)
        want, idle = {x["id"] for x in rep["layout"] if x["uid"] != gone}, []
        while want - set(self.known) and time.monotonic() - t0 < 4:
            time.sleep(0.01)
        self.expect, devs, same = {}, [], True
        for x in rep["layout"]:
            d, busy = self.known.get(x["id"]), x["lo"] < x["hi"]
            if d is None and not busy:
                continue
            if d is None:
                name = self.door.name if x["uid"] == self.uid else self.names.get(x["uid"], x["name"])
                d = Dev(x["id"], _Gone(), name, 0, {}, x["uid"])
                d.lo, d.hi, d.cap, d.ms, d.gone = x["lo"], x["hi"], x["cap"], x["ms"], True
                d.fast, d.fms, d.more, d.each = x["fast"], x["fms"], x.get("more", 0.0), x.get("each", 0.25)
            else:
                k = d.kept
                d.experts({**x, **k.get("experts", {})})
                d.every = self.every
                same = same and (not busy or (k["epoch"], k["lo"], k["hi"]) == (self.epoch, d.lo, d.hi))
                self.gen, self.top = max(self.gen, k["gen"]), max(getattr(self, "top", 0), k["epoch"])
            (devs if busy else idle).append(d)
        self.loaded = time.monotonic() - t0
        for d in devs + idle:                 # leading takes memory that layers could have had
            if self.is_local(d) and not d.gone:
                held = d.hi - d.lo
                d.cap = min(d.cap, held + max(0, int(room // fetch.layer_ram(entry, self.size))))
        self._share_peers()
        self.guards = {x["id"]: [(self.known[i], lo, hi) for i, lo, hi in x["guards"] if i in self.known] for x in rep["layout"]}
        self.spares = idle
        if same:
            self.devs = devs
            self.recover()
        else:                                 # the old leader was lost while it was reorganising
            self.epoch = max(self.epoch, getattr(self, "top", 0)) + 1
            self.spares = [d for d in devs if not d.gone] + idle
            try:
                self._rebuild()
            except Dead:
                self.recover()

    def step_down(self, to):
        """Hand everything to another device, keeping layers and memory in place."""
        self._replicate()
        self.stop = True
        for x in list(self.known.values()) + list(self.watch.values()):
            x.conn.send(dict(t="handover", to=to))
        time.sleep(0.1)
        self.door.head = None

    def _describe(self):
        return dict(t="model", mid=self.mid, model=self.model, ctx=self.ctx, lanes=len(self.lanes), files=fetch.manifest(self.model),
                    guesser=fetch.CATALOG[self.model]["guesser"],
                    gfiles=fetch.manifest(fetch.CATALOG[self.model]["guesser"]) if fetch.CATALOG[self.model]["guesser"] else {})

    @property
    def size(self):
        """Places for words in all lanes together."""
        return self.ctx * len(self.lanes)

    def _lanes(self, n):
        self.lanes = [Lane(i, self.ctx) for i in range(n)]
        self.lane = self.lanes[0]
        self.flight.clear()

    def _own(self, entry):
        """What only the leader has: the first and last step, and the model that guesses.
        On the graphics card if it has room to spare. The guesser is small and reads word
        by word, so the processor may well be the faster place for it."""
        self._fresh()
        card = cards.find()
        if card and card.free() < 1.3 * fetch.head_ram(entry, self.ctx):
            card = None
        self.ends = ends(self.target, card)
        self._know_experts()
        if not entry["guesser"]:
            self.drafter = ahead(self.ends, self.target, self._foresee) if self.ends.cfg.ahead else Copier()
            self.sure = [1.0] + list(self.drafter.SURE)
            return
        guesser = fetch.folder(entry["guesser"])
        self.drafter = Drafter(guesser, self.ctx).timed()
        card = card and cards.trial(guesser, 1)[0]
        if card:
            other = Drafter(guesser, self.ctx, card).timed()
            if other.sec < self.drafter.sec:
                self.drafter = other
            del other
            card.tidy()

    def _know_experts(self):
        c = self.ends.cfg
        self.every, self.short = [(l, s) for l in range(c.L) for s in range(experts.stripes(c.experts))], 0
        self.extra, self.seer = [(l, s) for l in range(c.L, c.L + c.ahead) for s in range(experts.stripes(c.experts))], None
        self.safety = None

    # ---- choosing a model
    def use(self, model, lanes=None):
        """Switch every device to a model that is already prepared here.
        lanes: how many conversations it can work on at once."""
        with self.lock:
            self.current = None               # newcomers wait until we are set
        self.devs, self.spares, self.joining, self.suspect, self.wish = [], [], None, None, None
        self._lanes(lanes or len(self.lanes))
        self.had = 0
        self.epoch += 1
        self.ends = self.drafter = None       # free the old one first
        entry, self.target = fetch.CATALOG[model], fetch.folder(model)
        self.model, self.eos = model, entry["end"]
        self._own(entry)
        with self.lock:
            self.mid += 1
            while not self.arrivals.empty():
                self.arrivals.get()
            self.current = self._describe()
            for d in list(self.known.values()):
                self._offer(d)
            for w in list(self.watch.values()):
                w.able, w.sent = False, None
                w.conn.send(self.current)
        self._line()

    def _offer(self, d):
        d.lo = d.hi = d.cap = d.fast = 0
        d.fit, d.ram, d.disk, d.told = None, set(), set(), None
        d.failed, d.progress = None, None
        d.conn.send(dict(t="model", mid=self.mid, model=self.model, ctx=self.ctx, lanes=len(self.lanes),
                         files=fetch.layers_only(self.current["files"])))

    def remove(self, name):
        """Forget a device and disconnect it now. Returns whether it was known."""
        ids = self.door.trusted.remove(name)
        for d in list(self.known.values()) + list(self.watch.values()):
            if d.uid in ids:
                d.conn.send(dict(t="bye", final=True, why="The main device removed this device."))
                threading.Timer(0.3, d.conn.close).start()
        if ids:
            self.new_table()
        return bool(ids)

    def new_table(self):
        """After pairing or removing: followers must recognise the same devices."""
        for w in list(self.watch.values()):
            if self.door.trusted.key(w.uid):
                w.conn.send(dict(t="table", table=self.door.table_for(w.uid)))
        self._line()

    # ---- network threads
    def _hello(self, conn, msg):
        who = self.door.who(conn.id)
        if who is None:
            return conn.close()               # removed a moment ago
        uid, name = who
        if msg["role"] == "standby":
            w = conn.watch = Watch(conn, uid, name, msg["port"])
            with self.lock:
                old = self.watch.get(uid)
                self.watch[uid] = w
            if old:
                old.conn.close()
            conn.send(dict(t="welcome", id=0, term=self.term))
            if self.original and self.door.trusted and self.door.trusted.key(uid):
                conn.send(dict(t="table", table=self.door.table_for(uid)))
            self._line()
            with self.lock:
                if self.current:
                    conn.send(self.current)
            return
        info = dict(ram=float(msg["ram"]), disk=float(msg["disk"]), rate=float(msg["rate"]),
                    run=str(msg["run"]), stored=dict(msg["stored"]))
        with self.lock:
            for old in [d for d in list(self.known.values()) if d.uid == uid and not d.gone]:
                if old.info["run"] != info["run"] and time.monotonic() - old.seen < 1:
                    conn.send(dict(t="bye", final=True, why="This device is already connected from another window."))
                    return
                old.gone = True               # it lost the connection before we noticed
                old.conn.close()
            x, kept = self.expect.pop(uid, None), msg.get("resume")
            if x and kept and kept["mid"] == self.mid:      # it followed us here, layers and memory included
                d = conn.dev = Dev(x["id"], conn, name, msg["port"], info, uid)
                d.lo, d.hi, d.cap, d.ms, d.keep_log, d.kept = x["lo"], x["hi"], x["cap"], x["ms"], x["keep_log"], kept
                d.fast, d.fms, d.more, d.each = x["fast"], x["fms"], x.get("more", 0.0), x.get("each", 0.25)
                conn.send(dict(t="welcome", id=d.id, term=self.term))
                self.known[d.id] = d
            else:
                self.nid += 1
                d = conn.dev = Dev(self.nid, conn, name, msg["port"], info, uid)
                self.known[d.id] = d
                conn.send(dict(t="welcome", id=d.id, term=self.term))
                if self.current:
                    self._offer(d)
        self._line()

    def tell(self, msg, w=None):
        """Send something to the consoles of the others."""
        for x in [w] if w else list(self.watch.values()):
            x.conn.send(msg)

    def on_page(self, w, msg):
        """Something about the chat page, from another console."""

    def _from_watch(self, w, msg):
        t = msg["t"]
        w.seen = time.monotonic()
        if t in ("do", "job", "halt", "mark", "look"):
            return self.on_page(w, msg)
        if t == "want":
            c = self.current
            sets = {m: f for m, f in ((c["model"], c["files"]), (c["guesser"], c["gfiles"])) if m} if c else {}
            if c and msg["mid"] == c["mid"] and msg["file"] in sets.get(msg["model"], ()) and 0 < msg["n"] <= 4 << 20:
                with open(os.path.join(fetch.folder(msg["model"]), msg["file"]), "rb") as f:
                    f.seek(msg["off"])
                    w.conn.send(dict(t="file", mid=c["mid"]), f.read(msg["n"]))
        elif t == "able" and msg["mid"] == self.mid:
            w.able = bool(msg["ok"])
            self._line()
        elif t == "lead":
            if w.able and self.devs:
                self.moved = dict(uid=w.uid, name=w.name, addr=w.addr, asked=True)
            else:
                w.conn.send(dict(t="note", text="Not ready yet: this device is still getting its copy."))

    def _on_msg(self, conn, msg, buf):
        t, d = msg["t"], getattr(conn, "dev", None)
        if getattr(conn, "watch", None):
            return self._from_watch(conn.watch, msg)
        if d is None:
            if t == "hello":
                self._hello(conn, msg)
            return
        d.heard()
        if t == "fwd":
            self.inq.put((dict(msg, at=time.monotonic()), buf))
        elif t == "guess":
            self.hints.put((msg, buf))
        elif t == "seer":
            if msg["mid"] == self.mid:
                d.sees = self.stirred = True
        elif t == "ack":
            msg["id"] = d.id
            d.last[msg["tag"]] = msg
            self.acks.put(msg)
        elif t == "prog":
            d.last.setdefault("prog:" + msg["key"], {})[(msg["upto"] - 1) // self.ctx] = msg["upto"]
        elif t in ("held", "missing") and self.current and msg["mid"] == self.mid:
            if t == "held":
                d.experts(msg)
            self.stirred = True
        elif t == "relay":
            to = self.known.get(msg["to"])
            if to:
                to.conn.send(msg["m"], buf)
        elif t == "want":
            c = self.current
            if c and msg["mid"] == c["mid"] and msg["file"] in c["files"] and 0 < msg["n"] <= 4 << 20:
                d.progress = msg["got"] / max(msg["need"], 1)
                with open(os.path.join(self.target, msg["file"]), "rb") as f:
                    f.seek(msg["off"])
                    conn.send(dict(t="file", mid=c["mid"], file=msg["file"], off=msg["off"]), f.read(msg["n"]))
        elif t in ("ready", "cannot"):
            with self.lock:
                if self.current and msg["mid"] == self.current["mid"]:
                    if t == "ready":
                        d.ms, d.cap = max(msg["ms"], 0.01), msg["cap"]
                        d.fast, d.fms, d.more, d.each = msg.get("fast", 0), msg.get("fms", 0.0), msg.get("more", 0.0), msg.get("each", 0.25)
                        d.experts(msg)
                        d.every = self.every
                    if not d.cap:
                        d.failed = msg.get("why", "not enough free memory for even one layer")
                    self.arrivals.put(d)
        elif t == "link":
            d.links.add(msg["peer"])
        elif t == "linkdown":
            d.links.discard(msg["peer"])
            peer = self.known.get(msg["peer"])
            if peer and not peer.gone and d.lo < d.hi and peer.lo < peer.hi:
                self.suspect = self.suspect or time.monotonic()

    def _on_close(self, conn):
        d, w = getattr(conn, "dev", None), getattr(conn, "watch", None)
        if d:
            d.gone = True
        if w and self.watch.get(w.uid) is w and not self.stop:
            del self.watch[w.uid]
            self.on_left(w.uid)
            self._line()

    def _heartbeat(self):
        beat = time.monotonic()
        while not self.stop:
            if time.monotonic() - beat > 1.5:     # we were the one asleep, not them
                self.slept = self.slept or bool(self.watch)
                for w in list(self.watch.values()):
                    w.seen = time.monotonic()
                for d in list(self.known.values()):
                    d.seen = time.monotonic()
            beat = time.monotonic()
            for d in list(self.known.values()):
                if not d.gone:
                    d.conn.send(dict(t="ping"))
            for w in list(self.watch.values()):
                w.conn.send(dict(t="ping"))
                if time.monotonic() - w.seen > 5:
                    w.conn.close()
            time.sleep(0.2)

    def limit(self, d):
        """How much silence means gone. A device on shaky Wi-Fi earns more patience."""
        return min(max(self.timeout, 3 * d.gap), 4 * self.timeout)

    def is_dead(self, d):
        return d.gone or time.monotonic() - d.seen > self.limit(d)

    def _dead(self):
        return [d for d in self.devs if self.is_dead(d)]

    def _check(self):
        """Raise if the pipeline can no longer be trusted."""
        if self.moved:
            raise Moved(self.moved)
        if self._dead():
            raise Dead
        # A device-to-device link broke. Usually that is a death we are about to
        # notice; if both ends are still alive after the grace period, reroute.
        if self.suspect and time.monotonic() - self.suspect > 1.5 * self.timeout:
            raise Dead
        if self.stirred:
            self._tend()

    def _wait(self, tag, ids, timeout=300):
        """Collect one ack per id, noticing if someone dies meanwhile."""
        got, want, end = {}, set(ids), time.monotonic() + timeout
        while want - set(got):
            try:
                a = self.acks.get(timeout=0.02)
                if a["tag"] == tag and a["id"] in want:
                    got[a["id"]] = a
            except queue.Empty:
                if self._dead() or any(self.is_dead(self.known[i]) for i in want) or time.monotonic() > end:
                    raise Dead
                if self.every:                # they may be waiting for experts that somebody is just bringing back
                    self._collect()
                    if self.stirred:
                        self._tend()
        return got

    # ---- topology
    def _main(self):
        """The device whose loss would end everything, if nobody could replace us."""
        if self._able():
            return None
        return next((d.id for d in list(self.known.values()) if self.is_local(d)), None)

    def _pair_key(self, a, b):
        """Known only to these two devices and the head that introduced them."""
        return hashlib.sha256(self.secret + f"{min(a.id, b.id)}-{max(a.id, b.id)}".encode()).hexdigest()

    def _share_peers(self):
        live = [d for d in list(self.known.values()) if not self.is_dead(d) and d.cap]
        for d in live:
            d.conn.send(dict(t="peers", peers={x.id: dict(addr=x.addr, key=self._pair_key(d, x)) for x in live if x is not d}))

    def _configure(self):
        commit = self._commit()
        for i, d in enumerate(self.devs):
            nxt = self.devs[i + 1].id if i + 1 < len(self.devs) else 0
            d.conn.send(dict(t="config", epoch=self.epoch, gen=self.gen, lo=d.lo, hi=d.hi,
                             next=nxt, commit=commit, keep_log=d.keep_log))
            d.keep_log = True
        self._tend(True)
        for i, a in self._wait("config", [d.id for d in self.devs]).items():
            self.known[i].direct = a["direct"]
        self.suspect = None

    def _here(self):
        """Everyone who can hold experts, also the one that is just being given layers."""
        j = self.joining and self.joining["d"]
        return self.devs + self.spares + ([j] if j and j not in self.devs + self.spares else [])

    def _tend(self, now=False):
        """Experts: tell everyone what to hold, what to keep on disk, and who has what.
        They remember nothing, so this changes while words are on their way."""
        if not self.every or not self.devs or (not now and time.monotonic() - self.tended < 0.25):
            return
        self.stirred, self.tended = False, time.monotonic()
        live = [d for d in self._here() if not self.is_dead(d) and d.cap]
        if not live:
            return
        homes, heir = {}, {}
        if self.wish and self.is_dead(self.wish[0]):
            self.wish = None
        for i, d in enumerate(self.devs):
            homes.update({l: d.id for l in range(d.lo, d.hi)})
            for h, a, b in heirs(self.devs, i):
                heir.update({l: h.id for l in range(a, b)})
        if self.wish:
            heir.update({l: self.wish[0].id for l in range(*self.wish[1:])})
        L, ids = self.ends.cfg.L, {d.id for d in live}
        ram, disk = {d.id: d.ram for d in live}, {d.id: d.disk for d in live}
        guess = self._seer(live, ids)
        where = [{f"{l}-{s}": who for l, s in self.every + self.extra if (who := [i for i in x if (l, s) in x[i]])} for x in (ram, disk)]
        if len(homes) < L or not set(homes.values()) <= ids:
            self.stirred = True               # in the middle of a repair, which ends with a call to us
            for d in live:                    # until then only say who has what
                if d.told and (d.told["ram"], d.told["disk"]) != tuple(where):
                    d.told = dict(d.told, ram=where[0], disk=where[1])
                    d.conn.send(d.told)
            return
        room = {d.id: d.room - (d.n + (d is guess)) * d.dense for d in live}
        if guess:
            homes[L] = guess.id
        hold, keep, self.short = experts.share(homes, room, live[0].size, len(homes), len(self.every) // L, ram, disk, {l: heir.get(l) for l in homes})
        for d in live:
            m = dict(t="experts", mid=self.mid, seer=guess and guess.id, hold=hold[d.id], keep=keep[d.id], ram=where[0], disk=where[1])
            if m != d.told:
                d.conn.send(m)
                d.told = m

        self._safety(live)

    def _seer(self, live, ids):
        """Who works out the layer that guesses: best our own computer, the way is shortest. Nobody
        if its experts would push others out of RAM, because guesses must not slow down the rest."""
        fits = [d for d in live if d.room - (d.n + 1) * d.dense >= 0]
        room = sum(d.room - d.n * d.dense for d in live)
        if not self.extra or not fits or time.monotonic() < self.blind or room - live[0].dense < live[0].size * (len(self.every) + len(self.extra)):
            new = None
        else:
            new = next((d for d in fits if self.is_local(d)), None) or (self.seer if self.seer in fits else None) \
                or min(fits, key=lambda d: (d.n, d.ms, d.id))
        if self.extra and self.drafter:
            if new is not self.seer and new:
                new.sees, self.drafter.sec = False, new.ms / 1000 + self.last / 2             # it says when it is ready
            was, self.seer = self.drafter.on, new
            self.drafter.on = bool(new and new.sees and all(any(k in d.ram for d in live) for k in self.extra))
            if self.drafter.on and not was:
                self.drafter.timed()
                return self.drafter.on and new
        self.seer = new
        return new

    def _foresee(self, x, segs, tick=None):
        """One step of the layer that guesses. None if nobody answers."""
        d, self.hint, end = self.seer, self.hint + 1, time.monotonic() + max(0.5, 10 * self.drafter.sec)
        if d:
            d.conn.send(dict(t="guess", id=self.hint, segs=segs), x)
        while d and not d.gone and time.monotonic() < end:
            try:
                msg, buf = self.hints.get(timeout=0.02)
            except queue.Empty:
                continue
            if msg["id"] == self.hint:
                return net.unpack(buf, (msg["n"], self.ends.cfg.wide))
        self.drafter.on, self.stirred, self.blind = False, True, time.monotonic() + 5        # then _tend looks for somebody
        return None

    def _safety(self, live):
        """Tell people the moment it changes whether the experts survive a loss."""
        n = [sum(k in d.disk for d in live) for k in self.every]
        gone = n.count(0) / len(n)
        state = "hole" if gone else "twice" if min(n) > 1 else "once"
        if state == self.safety:
            return
        if state == "hole":
            self.say(f"{gone:.0%} of the experts were only on a computer that left. The answer goes on as soon as it is back.")
        elif state == "twice":
            self.say("Every expert is now on two computers: any one of them can leave.")
        elif self.safety == "hole":
            self.say("All experts are here again.")
        self.safety = state

    def alone(self):
        """Devices that have experts nobody else has yet, and how many of all experts are safe."""
        live = [d for d in self._here() if not self.is_dead(d)]
        once = [[d for d in live if k in d.disk] for k in self.every]
        return {h[0].name: h[0] for h in once if len(h) == 1}, sum(len(h) > 1 for h in once) / max(len(once), 1)

    @property
    def copies(self):
        """How safe the experts are: (computers that have the rarest one, average number that have one in RAM)."""
        live = [d for d in self._here() if not d.gone]
        return (min(sum(k in d.disk for d in live) for k in self.every),
                sum(k in d.ram for k in self.every for d in live) / len(self.every)) if self.every else (0, 0)

    def settled(self):
        """Is every expert where it should be?"""
        return all(set(d.told["hold"]) <= d.ram and set(d.told["keep"]) <= d.disk
                   for d in self._here() if d.told and not d.gone)

    def _heirs(self, i):
        """Who would adopt the layers of device i. If it is ours, one of them has to lead as well."""
        ds, idle = [_As(d, d.lo, d.hi) for d in self.devs], [_As(d, 0, 0) for d in self.spares if not self.is_dead(d)]
        after = next(iter(self._ranked()), None) if self.is_local(self.devs[i]) else None
        for x in ds + idle if after and self.current else ():
            if x.dev.uid == after.uid and x.fit is None:
                entry = fetch.CATALOG[self.model]
                x.cap = max(x.n, x.cap - math.ceil(fetch.head_ram(entry, self.ctx) / fetch.layer_ram(entry, self.size)))
        return [(x.dev, lo, hi) for x, lo, hi in heirs(ds, i, idle)]

    def _protect(self):
        """Stream each device's KV to exactly the devices that would adopt it."""
        self.exposed = []                     # whose loss means rereading the conversation
        self.standing, self.guards = set(), {}                # idle ones that keep a copy
        for i, d in enumerate(self.devs if self.mirror_on else ()):
            tg, hs = [], self._heirs(i)
            self.standing |= {h for h, _, _ in hs if h in self.spares}
            if d.id == self._main() or not fits(hs):
                if d.id != self._main():
                    self.exposed.append(d)
                d.conn.send(dict(t="mirror_out", targets=[], n={}))
                continue
            self.guards[d.id] = hs
            for h, lo, hi in hs:
                k = f"e{self.epoch}-{d.id}-{lo}-{hi}"
                h.conn.send(dict(t="mirror_in", key=k, lo=lo, hi=hi))
                self._wait(k, [h.id])
                tg.append(dict(key=k, lo=lo, hi=hi, to=h.id, addr=h.addr))
            d.conn.send(dict(t="mirror_out", targets=tg, n=self._sent()))
        self.redo = False
        self.version += 1                     # followers need the new layout
        self._replicate()

    def _sent(self):
        """How many words of each lane are to be copied. Those on their way count: whoever has worked
        them out already would leave them out, and the copy would wait for them for ever."""
        return {l.i: max(len(l.C), l.sent) for l in self.lanes}

    def _commit(self):
        """What the memory of each lane has to be, in short."""
        return {l.i: runs(l.C) for l in self.lanes if l.C}

    def _cancel(self, lanes=None):
        """Forget what is on its way for these lanes, or for all."""
        self.gen += 1
        lanes = self.lanes if lanes is None else lanes
        for l in lanes:
            l.gen, l.guess, l.deep, l.sent = self.gen, [], [], len(l.C)
            if self.drafter:
                self.drafter.cut(l.i)
        gone = {l.i for l in lanes}
        self.flight = {f: (r, s - gone) for f, (r, s) in self.flight.items() if s - gone}
        for d in self.devs:
            d.conn.send(dict(t="cancel", gen=self.gen, lanes=sorted(gone)))

    def _retire(self, d):
        """Fence a device off. If it wakes up it must join again as a new one."""
        self.known.pop(d.id, None)
        d.conn.close()

    def _collect(self):
        while not self.arrivals.empty():
            d = self.arrivals.get()
            if not self.is_dead(d) and d.cap and d not in self.spares:
                self.spares.append(d)
                self.version += 1             # followers need to know
                self._share_peers()
                self.stirred = True
                self.redo = self.redo or bool(self.exposed)      # perhaps it can keep a copy
        for d in [d for d in self.spares if self.is_dead(d)]:
            self.spares.remove(d)
            self.stirred = True
            self.redo = self.redo or d in self.standing
        for d in list(self.known.values()):   # gone before taking part
            if self.is_dead(d) and d not in self.devs and not (self.joining and self.joining["d"] is d):
                self._retire(d)

    def _rebuild(self):
        """Fresh split over every live device; memory is recomputed from the text."""
        told = False
        while True:
            self._collect()
            pool = [d for d in self.devs + self.spares if not self.is_dead(d)]
            try:
                p = arrange(split(pool, self.ends.cfg.L), self._main())
                break
            except NoRoom:
                if self._fewer(pool):
                    continue
                if not told:
                    self.say("Not enough memory left. Waiting for a device to come back...")
                    told = True
                if self.moved:
                    raise Moved(self.moved)
                self.on_wait()
                time.sleep(0.1)
        self.devs = [d for d, _, _ in p]
        self.spares = [d for d in pool if d not in self.devs]
        self._rest(self.spares)
        self.wish = None
        for d, lo, hi in p:
            d.lo, d.hi, d.keep_log = lo, hi, False
        self.epoch += 1
        for l in self.lanes:                  # whoever waits for an answer is read again first
            l.C = []
            l.ver += 1
            if l.T is None or not l.on:
                l.clear()
        self._cancel()
        self._configure()
        self._protect()

    def _rest(self, ds):
        """They have no layers now."""
        for d in ds:
            d.lo = d.hi = 0
            d.keep_log = False
            if not self.every or not d.told:  # with experts of its own it stays at work
                d.conn.send(dict(t="rest"))

    def _fewer(self, pool):
        """Too little memory for this many conversations at once. If it is enough for
        fewer, keep those that began first. Returns whether that helps."""
        entry, L, was = fetch.CATALOG[self.model], self.ends.cfg.L, len(self.lanes)
        ram = [fetch.layer_ram(entry, self.ctx * n) for n in range(was + 1)]
        for n in range(was - 1, 0, -1):
            new = [copy(d) for d in pool]
            for d in new:
                vars(d).update(d.spare(L, ram[was], ram[n], ram[was] - ram[n]))
            try:
                split(new, L)
                break
            except NoRoom:
                pass
        else:
            return False
        for d in list(self.known.values()):   # also whoever is still getting ready
            d.conn.send(dict(t="resize", lanes=n))
            if d.cap:
                vars(d).update(d.spare(L, ram[was], ram[n], ram[was] - ram[n]))
        for w in list(self.watch.values()):
            w.conn.send(dict(t="resize", lanes=n))
        stay = sorted(self.lanes, key=lambda l: (not l.on, l.t_start if l.on else -l.used))
        for l in stay[n:]:
            l.on, l.out_of_room, l.t_end = False, l.on, time.monotonic()
        self.lanes = stay[:n]
        for i, l in enumerate(self.lanes):
            l.i, l.at = i, i * self.ctx
        self.lane = self.lanes[0]
        self.flight.clear()
        with self.lock:
            self.current = self._describe()
        self.had = max(self.had, was)
        self.on_event(dict(kind="fewer", lanes=n, was=was))
        return True

    # ---- losing a device
    def recover(self):
        """Repair until the pipeline works."""
        again = False
        while True:
            try:
                self._recover_once(again)
                return
            except Dead:                      # more may vanish while we repair
                again = True

    def _recover_once(self, again):
        t0, dead = time.monotonic(), self._dead()
        n, old, hs = sum(len(l.C) for l in self.lanes), self.devs, []
        ev = dict(kind="loss" if dead else "reroute", dead=[d.name for d in dead], tokens=n,
                  silent=max([t0 - d.seen for d in dead], default=0))
        if self.joining:                      # the newcomer waits its turn
            if self.joining["new"]:
                self.spares.append(self.joining["d"])
            self.joining = None
        if len(dead) == 1 and not again:
            i = old.index(dead[0])
            hs = self.guards.get(dead[0].id, [])
            if not hs or sum(b - a for _, a, b in hs) < dead[0].n or any(self.is_dead(h) for h, _, _ in hs) or not fits(hs):
                hs = self._heirs(i)
        simple = not again and (not dead or fits(hs))
        for d in dead:
            self._retire(d)
        stand = [h for h, _, _ in hs if h in self.spares] if simple and dead else []
        for h in stand:
            self.spares.remove(h)
        self.devs = [d for d in old[:i] + stand + old[i:] if d not in dead] if stand else [d for d in old if d not in dead]
        self._cancel()
        if simple:
            h = self._inherit(dead[0], old[:i], hs, ev) if dead else n
            self.epoch += 1
            self._cancel()
            self._configure()
            self._protect()
        else:
            h = 0
            self._rebuild()
        ev.update(from_mirror=h, replayed=n - h, recover=time.monotonic() - t0)
        self.events.append(ev)
        self.on_event(ev)

    def _inherit(self, dead, ups, hs, ev):
        """The neighbours take over the layers of a lost device, with the copies of its
        memory. What the copies lack is worked out again, for each lane."""
        commit, chain = self._commit(), [dict(to=a.id, lo=lo, hi=hi) for a, lo, hi in hs]
        for a, lo, hi in hs:
            a.conn.send(dict(t="adopt", lo=lo, hi=hi, key=f"e{self.epoch}-{dead.id}-{lo}-{hi}", commit=commit, epoch=self.epoch))
        got = self._wait("adopt", [a.id for a, _, _ in hs])
        ev.update(load=max(x["load"] for x in got.values()), copy=max(x["copy"] for x in got.values()))
        have = {l.i: min(x["have"].get(str(l.i), 0) for x in got.values()) for l in self.lanes if l.C}
        less = [l for l in self.lanes if l.C and have[l.i] < len(l.C)]
        near, logged = bool(ups) and hs[0][0] is ups[-1], {}
        if less and near:                     # the upstream neighbour logged the lost inputs
            ups[-1].conn.send(dict(t="logstat", p=have, commit={l.i: commit[l.i] for l in less}))
            logged = self._wait("logstat", [ups[-1].id])[ups[-1].id]["ok"]
        for l in less:
            h, n = have[l.i], len(l.C)
            msg = dict(t="replay", epoch=self.epoch, p=l.at + h, end=l.at + n, asked=l.at + l.asked)
            if logged.get(str(l.i)):
                hs[0][0].conn.send(dict(msg, lo=hs[0][1], hi=hs[0][2], then=chain[1:]))
                self._wait("replay", [c["to"] for c in chain])
                ev["source"] = "log"
            elif l.T is None:                 # we do not have its words: its owner will send them
                l.C = l.C[:h]
                l.ver += 1
            else:                             # rebuild those inputs from the text
                pre, rest = [dict(to=u.id, lo=u.lo, hi=u.hi) for u in ups], chain
                if near:
                    pre[-1]["hi"], rest = chain[0]["hi"], chain[1:]
                first, *then = pre + rest
                self.known[first["to"]].conn.send(dict(msg, lo=first["lo"], hi=first["hi"], then=then),
                                                  self.ends.embed(l.T[h:n]))
                self._wait("replay", [c["to"] for c in pre + rest])
                ev["source"] = "text"
        for a, lo, hi in hs:
            if hi > a.hi:
                a.keep_log = False            # its output boundary moved
            a.lo, a.hi = (min(a.lo, lo), max(a.hi, hi)) if a.n else (lo, hi)
        return sum(have.values())

    # ---- gaining a device: prepared in the background while running
    def _placement(self, new):
        """Best range for a newcomer, or None if it would not help. Speed and safety make
        one score, and every move has to improve it by a tenth: so it comes to rest."""
        L, every = self.ends.cfg.L, []
        card = any(on_card(d) for d in self.devs + [new])
        now, few = strain([(d, d.n) for d in self.devs], card), 0 if card else 1      # next to a card, some may not be needed
        edges = {d.lo for d in self.devs} | {L}
        for lo in range(L):
            for hi in range(lo + 1, min(L, lo + (new.cap if new.fit is None else min(new.cap, new.fit))) + 1):
                if not any(lo <= e <= hi for e in edges):
                    continue                  # would cut one device in two
                left = [d.n - max(0, min(hi, d.hi) - max(lo, d.lo)) for d in self.devs]
                if min(left) < few:
                    continue
                c = strain([(new, hi - lo), *zip(self.devs, left)], card)
                every.append((c, lo, hi))
        if not every:
            return None
        every.sort()

        def after(lo, hi):
            keep = [(d, d.lo if d.lo < lo else max(d.lo, hi), d.hi if d.hi > hi else min(d.hi, lo)) for d in self.devs]
            idle = [x for x in getattr(self, "spares", ()) if x is not new] + [d for d, a, b in keep if a >= b]
            return weak(sorted(keep + [(new, lo, hi)], key=lambda x: x[1]), self._main(), idle)
        now *= RISK ** weak([(d, d.lo, d.hi) for d in self.devs], self._main(), getattr(self, "spares", ()))
        score, lo, hi = min((c * RISK ** after(lo, hi), lo, hi) for c, lo, hi in every if c <= RISK * every[0][0])
        return (lo, hi) if score <= 0.9 * now else None       # if not, it is more use with a copy

    def _shift(self):
        """Would moving layers between two neighbours clearly speed things up?
        After a loss at the end of the chain, one neighbour has inherited it all."""
        card, idle = any(on_card(d) for d in self.devs), getattr(self, "spares", ())
        now = strain([(d, d.n) for d in self.devs], card)
        risk = weak([(d, d.lo, d.hi) for d in self.devs], self._main(), idle)
        best = None
        for i in range(len(self.devs) - 1):
            a, b = self.devs[i], self.devs[i + 1]
            for m in range(a.lo + 1, b.hi):
                if m == a.hi:
                    continue
                new = [(d, d.lo, m) if d is a else (d, m, d.hi) if d is b else (d, d.lo, d.hi) for d in self.devs]
                c = strain([(d, hi - lo) for d, lo, hi in new], card)
                if c < 0.85 * now and (best is None or c < best[0]) and weak(new, self._main(), idle) <= risk:
                    best = (c, a, b, m)
        if best:
            _, a, b, m = best
            get, give, lo, hi = (a, b, a.hi, m) if m > a.hi else (b, a, m, b.lo)
            return get, give, lo, hi

    def _stocked(self, d, lo, hi):
        """A newcomer first collects the experts of its future layers, while everyone
        keeps working. True once it has them."""
        if not self.every:
            return True
        if self.wish is None:
            self.wish = d, lo, hi
            self._tend(True)
        return bool(d.told) and {tuple(k) for k in d.told["hold"]} <= d.ram

    def _prepare(self, d, lo, hi, parts, **kw):
        """Have d load layers and collect their memory while everyone keeps working."""
        parts = [(f"join{d.id}-{self.epoch}-{a}-{b}", a, b, s) for a, b, s in parts]
        self.joining = dict(d=d, lo=lo, hi=hi, parts=parts, step=0, **kw)
        for k in ["preload"] + [p[0] for p in parts]:
            d.last.pop(k, None)
            d.last.pop("prog:" + k, None)
        for k, a, b, _ in parts:
            d.conn.send(dict(t="preload", lo=a, hi=b))
            d.conn.send(dict(t="mirror_in", key=k, lo=a, hi=b))

    def _join_step(self):
        """Called between chunks; returns quickly unless the switch is due."""
        self._collect()
        if self.moved:
            raise Moved(self.moved)
        if self.redo and self.joining is None:
            self._protect()
        if self.joining is None:
            if time.monotonic() < self.pause:
                return
            for d in self.spares:
                if d.cap and not getattr(d, "resting", None) == self.epoch and (self.wish is None or self.wish[0] is d):
                    where = self.wish[1:] if self.wish else self._placement(d)
                    if where is None:
                        d.resting = self.epoch
                        continue
                    lo, hi = where
                    if not self._stocked(d, lo, hi):
                        return
                    self.wish = None
                    self.spares.remove(d)
                    self._prepare(d, lo, hi, [(max(lo, s.lo), min(hi, s.hi), s) for s in self.devs
                                              if max(lo, s.lo) < min(hi, s.hi)], new=True)
                    return
            if self.calm != self.epoch:
                self.calm = self.epoch
                s = self._shift()
                if s:
                    d, give, lo, hi = s
                    self._prepare(d, min(lo, d.lo), max(hi, d.hi), [(lo, hi, give)], new=False)
            return
        j = self.joining
        d, n = j["d"], sum(len(l.C) for l in self.lanes)
        if self.is_dead(d):
            self.joining = None
            if j["new"]:
                self._retire(d)
            return                            # otherwise the usual check notices
        if j["step"] == 0:
            if "preload" in d.last and all(k in d.last for k, *_ in j["parts"]):
                for k, a, b, s in j["parts"]:
                    s.conn.send(dict(t="mirror_out", add=True, n=self._sent(),
                                     targets=[dict(key=k, lo=a, hi=b, to=d.id, addr=d.addr)]))
                j["step"] = 1
            return
        if any(l.C and d.last.get("prog:" + k, {}).get(l.i, 0) < l.at + len(l.C) - 16 for k, *_ in j["parts"] for l in self.lanes):
            return                            # still catching up
        t0 = time.monotonic()
        self._cancel()
        commit = self._commit()
        while True:
            short = False
            for k, a, b, _ in j["parts"]:
                d.conn.send(dict(t="adopt", lo=a, hi=b, key=k, commit=commit))
                have = self._wait("adopt", [d.id])[d.id]["have"]
                short |= any(have.get(str(l.i), 0) < len(l.C) for l in self.lanes)
            if not short:
                break
            if time.monotonic() - t0 > 3:     # not converging: try again later
                self.joining, self.pause = None, time.monotonic() + 30
                if j["new"]:
                    self.spares.append(d)
                self.epoch += 1
                self._configure()
                self._protect()
                return
            time.sleep(0.02)
        for k, a, b, s in j["parts"]:
            if a == s.lo:
                s.lo = b
            else:
                s.hi, s.keep_log = a, False
        d.lo, d.hi, d.keep_log = j["lo"], j["hi"], False
        idle = [x for x in self.devs if not x.n]
        self.devs = sorted([x for x in self.devs if x.n] + [d] * j["new"], key=lambda x: x.lo)
        self.spares += idle
        self._rest(idle)
        self.joining = None
        self.epoch += 1
        self._cancel()
        self._configure()
        self._protect()
        ev = dict(kind="join" if j["new"] else "shift", name=d.name, pause=time.monotonic() - t0, tokens=n)
        self.events.append(ev)
        self.on_event(ev)

    # ---- running the pipeline
    def on_event(self, ev):
        pass

    def on_left(self, uid):
        """Called when a person's computer is no longer connected."""

    def on_wait(self):
        """Called again and again while too little memory is left. May raise."""

    def begin(self):
        """First split, over everyone who has joined so far. May raise NoRoom."""
        self._collect()
        split(self.spares, self.ends.cfg.L)
        ids, end = {d.id for d in self.spares}, time.monotonic() + 3
        while time.monotonic() < end and any(ids - d.links - {d.id} for d in self.spares):
            time.sleep(0.02)                  # let direct connections form first
        try:
            self._rebuild()
        except Dead:
            self.recover()

    def idle(self):
        """Keep the cluster healthy while nobody is asking anything."""
        try:
            self._check()
            self._collect()
            self._replicate()
            if self.spares and not any(l.C for l in self.lanes) and self.joining is None and getattr(self, "tried", None) != self.epoch:
                t0, new = time.monotonic(), list(self.spares)      # nothing to lose yet: split afresh
                self._rebuild()
                self.tried = self.epoch
                for d in new:
                    if d in self.devs:
                        self.on_event(dict(kind="join", name=d.name, pause=time.monotonic() - t0, tokens=0))
                return
            self._join_step()
            if any(not d.direct and x.id in d.links for d, x in zip(self.devs, self.devs[1:])):
                self.epoch += 1               # a direct route appeared: use it
                self._configure()
                self._protect()
        except Dead:
            self.recover()

    # ---- answering
    def ask(self, prompt, max_new, who=None, salt=b"", mode="pipe", k=None, eos=None, emit=None, taste=None, odds=False, said=0):
        """Start an answer. Returns its lane, or None if all are in use.
        who: the conversation. mode: plain (no guessing) | pipe (send guesses without
        waiting, so that every device works at the same time). taste: see model.choose.
        k: words in a frame of guesses, None: as is fastest.
        said: how many of the last words of the prompt are the start of this answer.
        odds: remember how sure the model was. Setting lane.halt ends it early."""
        free = [l for l in self.lanes if not l.on]
        if not free:
            return None
        have = {l.i: l.covers(prompt, salt) for l in free}
        best = max(free, key=lambda l: have[l.i])
        if have[best.i] <= len(best.C) / 2 and (who is None or best.who != who):    # little in common: spare it if we can
            mine = [l for l in free if who is not None and l.who == who]
            best = mine[0] if mine else min(free, key=lambda l: (bool(l.C), l.used))
        n = have[best.i]
        if n < min(len(best.C), len(prompt) - said):          # leaves the old words inside a block: read that whole block
            n = n // BLOCK * BLOCK
        best.start(list(prompt), best.C[:n], who, salt, min(len(prompt) + max_new, self.ctx - 16), mode, k,
                   self.eos if eos is None else eos, emit, taste, odds, said)
        self.lane = best
        self.drafter.forget(best.i)
        self._cancel([best])
        self._replicate()
        return best

    def step(self, wait=0.5):
        """One round for everyone who waits: send what can be sent, use what came back."""
        try:
            self._join_step()
            for l in self.lanes:
                if l.on and l.halt:
                    self._end(l)
            r, got = self._recv(0 if self._feed() else wait), []
            while r:                          # what is here already: four words take the last step in half the time
                got.append(r)                 # of four times one. More would keep the devices waiting
                r = self._recv(0) if sum(k for segs, _ in got for *_, k in segs) < 4 else None
            if got:
                self._take(got)
        except Dead:
            self.recover()

    @property
    def busy(self):
        return [l for l in self.lanes if l.on]

    def _end(self, l):
        """The answer of this lane is over. Its memory stays."""
        self._cancel([l])
        tried = l.stats["accepted"] + l.stats["misses"]
        self.luck += (l.stats["accepted"] / max(1, tried) - self.luck) * min(0.5, tried / 100)
        l.on, l.halt, l.reading, l.used, l.t_end = False, False, None, time.monotonic(), time.monotonic()
        if len(l.T) > len(l.C) + 1 and len(l.T) == l.begin:     # stopped before the question was read
            l.T, l.begin = l.T[:len(l.C) + 1], len(l.C) + 1
            l._print, l._printed, l.prints = hashlib.blake2b(key=l.salt, digest_size=12), 0, []
            l.stamp()
        self._replicate()

    def _send(self, parts):
        """parts: [(lane, words, how many results are needed)]"""
        self.frame += 1
        toks = [t for _, ts, _ in parts for t in ts]
        if not self.flight:                   # long frames say little: many words at once cost less each
            self.timed = (self.frame, time.monotonic(), self._times(len(toks))[1]) if len(toks) <= 8 else None
        self.devs[0].conn.send(dict(t="fwd", epoch=self.epoch, id=self.frame,
                                    segs=[[l.at + l.sent, len(ts), l.gen, k] for l, ts, k in parts]), self.ends.embed(toks))
        self.flight[self.frame] = not any(k for *_, k in parts), {l.i for l, _, _ in parts}
        self.sent_at = time.monotonic()
        for l, ts, _ in parts:
            l.sent += len(ts)
            l.turn = self.sent_at
            l.stats["chunks"] += 1

    def _recv(self, timeout):
        """Next useful results, or None. Raises Dead if the pipeline broke."""
        end = time.monotonic() + timeout
        while True:
            try:
                msg, buf = self.inq.get(timeout=max(0, min(0.02, end - time.monotonic())))
                if msg["epoch"] == self.epoch and self.flight.pop(msg["id"], None):
                    self.sent_at = time.monotonic()
                    if self.timed and self.timed[0] == msg["id"]:       # what the network adds. Sometimes a frame nobody
                        lag = msg["at"] - self.timed[1] - self.timed[2]        # needs is still in the way, so the shorter times count more
                        self.lag = lag if self.lag is None else self.lag + (0.3 if lag < self.lag else 0.03) * (lag - self.lag)
                    return msg["segs"], buf
            except queue.Empty:
                self._check()
                if self.flight and time.monotonic() - self.sent_at > 60:
                    raise Dead                # everyone answers, yet nothing arrives
                if time.monotonic() >= end:
                    return None

    def _feed(self):
        """Give the devices something to do. False if they have enough."""
        busy = self.busy
        if len(busy) == 1:
            return self._feed_one(busy[0])
        did, D = False, len(self.devs)
        while True:
            write = sorted((l for l in busy if l.sent == l.place), key=lambda l: l.turn)
            read = sorted((l for l in busy if l.sent < l.place), key=lambda l: l.turn)
            writers = sum(l.sent >= l.place for l in busy)
            reading = sum(r for r, _ in self.flight.values())
            if write and (len(self.flight) - reading < D or len(busy) < D):      # as many frames as devices: all of them work,
                now = write[:-(-writers // D)]                # and words gather while they wait. Guesses let others pass
                more = self._worth(len(busy))
                if self.drafter.deep and self.drafter.on and len(busy) >= D and (hope := [l for l in now if not l.guess and l.mode != "plain" and more(l)]):
                    self._draft(hope)         # its best guess starts from what has just come back
                self._send([(l, w, len(w)) for l in now for w in [(l.T + l.guess)[l.sent:][:1 + more(l)]]])
            elif read and reading < (max(1, D - 1) if writers else 2 * D + 1):
                self._send([self._read(read[0], SIP if writers else CHUNK)])
            elif not writers:
                return did
            else:                             # enough is under way: time to guess
                return self._guess(busy, len(self.flight) - reading) or did
            did = True

    def _times(self, n):
        """Seconds for a frame of n words: on the slowest device, and on all of them one after the other."""
        out = []
        for d in self.devs:
            more = d.each if d.n > on_card(d) else d.more or 0.05              # what one more word costs, compared to the first (measured)
            out.append(took(d.n, d) / 1000 / (1 + 3 * more) * (1 + more * (n - 1)))      # it was measured with four words
        return max(out), sum(out)

    def _right(self, l):
        """How often guesses for this conversation are right. At first, as often as for others.
        The less is known, the more it hopes: who never tries does not find out."""
        a, m = l.stats["accepted"], l.stats["misses"]
        return 0.95 if self._copies(l) else 0.0 if isinstance(self.drafter, Copier) or not self.drafter.on else min(0.95, (a + 6 * self.luck) / (a + m + 6) + 0.25 / math.sqrt(1 + a + m))

    def _hopes(self, l):
        """[1, chance that the first guess is right, that the first two are, that the first three are...]"""
        if not self.drafter.deep or not self.drafter.on or self._copies(l):
            p = self._right(l)
            return [p ** i for i in range(200)]
        out, chance = [1.0], 0.0
        for i in range(1, 200):
            if i < len(self.sure):
                a, m = l.tried.get(i, (0, 0))
                chance = min(0.95, (a + 6 * self.sure[i]) / (a + m + 6) + 0.05 / math.sqrt(1 + a + m))
            out.append(out[-1] * chance)
        return out

    def _copies(self, l):
        """Does this answer repeat something that stands above? See Guesser.echo."""
        if l.copies[0] != len(l.T):
            l.copies = len(l.T), self.drafter.echo(l.T) is not None
        return l.copies[1]

    def _fresh(self):
        """What is measured while answers are written: seconds the network adds to a frame, seconds
        for the last step, and how often guesses are right."""
        self.lag, self.last, self.luck, self.timed = None, 0.001, 0.5, None
        self.sure = [1.0]                     # and the 1st, 2nd... in a row, if that makes a difference

    def _worth(self, chats):
        """How many guesses to send along with each word when so many conversations are
        being answered. A guess is right only sometimes, makes a frame a little longer,
        and while the leader guesses, others may wait for it."""
        D, wait = len(self.devs), 0.5 * self.drafter.takes(chats) if chats >= len(self.devs) else 0

        def more(l):
            if l.mode == "plain":
                return 0
            hope = self._hopes(l)

            def speed(g):
                return sum(hope[:g + 1]) / (D * self._times(chats / D * (1 + g))[0] + (g + 1) * wait * (g > 0))
            return max(range(8), key=speed)
        return more

    def _plan(self, l):
        """The fastest way to guess for a single conversation: (how many guesses the next
        word waits for, how many words make a frame that is sent on trust, how many frames
        may be under way). See _one and _stream; tests/pace.py checks them."""
        if l.mode == "plain" or l.k:
            return (0, 1, 1) if l.mode == "plain" else (0, l.k, len(self.devs) + 1)
        now = l.stats["accepted"], l.stats["misses"], self.epoch, self._copies(l), self.drafter.on
        if not l.plan or l.plan[0] != now:
            hope, guess = self._hopes(l), 0 if self._copies(l) else self.drafter.takes(1)
            ways = [(self._one(g, hope, guess), (g, 1 + g, 1)) for g in range(8 if guess else 16)]
            ways += [(self._stream(k, f, hope, guess), (0, k, f)) for k in range(1, 6) for f in range(2, len(self.devs) + 2)]
            best = max(ways)
            l.plan = now, best[1]
            if self.drafter.reads and guess:  # reading must pay as well, say within 200 words
                self.drafter.most = int(200 * (1 / self._one(0, hope, guess) - 1 / best[0]) / (self.drafter.per or 0.4 * guess))
        return l.plan[1]

    def _one(self, g, hope, guess):
        """Words a second with one frame at a time, a word and g guesses. While it is away, the
        guesses for the next one are made. They are of use only if all before them were right.
        A guesser that needs the result to start from waits for it."""
        away, right = self._away(1 + g), hope[g + 1]
        wait = g * guess if self._waits(guess) else right * max(0, (g + 1) * guess - away) + (1 - right) * (g * guess + self._midway(g + 1, away, guess)) if g else 0
        return sum(hope[:g + 1]) / (away + wait)

    def _waits(self, guess):
        return bool(guess) and self.drafter.deep

    def _stream(self, k, most, hope, guess):
        """Words a second if the next word leaves at once and frames of k guesses follow it, so
        that all devices work. After a wrong guess it starts again, and then the first device
        may just have begun with a frame that nobody needs any more."""
        away, first, ready = self._away(1), self._times(1)[0], k * guess
        if ready > away:                      # the first guesses would come too late
            return 0
        each = max(self._times(k)[0], ready)
        start = max(first, ready)             # when the first device begins with the first guesses
        begun = min(most - 1, 1 + int(max(0, away - start) / each))
        late = max(0, start + (begun - 1) * each + self._times(k)[0] - away) if start < away else 0
        late = max(late, self._midway(most * k, away, guess))
        if self._waits(guess) and self.seer in self.devs:     # whoever works out the guesses has layers as well, and a word may wait there
            late += min(most * k, away // guess) * guess * took(self.seer.n, self.seer) / 1000 / away
        full = max(0, away - most * each)     # as many as allowed are under way: wait for one to return
        return sum(hope) / (away + late + each * sum(hope[1::k]) + full * sum(hope[(most - 1) * k + 1::most * k]))

    @staticmethod
    def _midway(n, away, guess):
        """Seconds until the leader, which began n guesses when it sent a frame, is done with the
        one it is at when the results arrive."""
        return guess - away % guess if guess and away < n * guess else 0

    def _away(self, n):
        """Seconds until the results of a frame with n words are here and read."""
        t = self._times(n)[1]
        return max(0.3 * t, t + (self.lag or 0)) + self.last

    def _guess(self, busy, frames):
        """Guess the next word of everybody who has too few guesses, all in one go. If
        devices would be idle, send guesses on trust."""
        D, writers = len(self.devs), [l for l in busy if l.sent >= l.place]
        self.drafter.most = None
        more, few = self._worth(len(busy)), len(busy) < D        # few: devices have nothing to do
        room = [l for l in writers if l.mode != "plain" and len(l.T) + len(l.guess) < self.ctx - 8]
        ahead = {l.i: len(l.T) + len(l.guess) - l.sent for l in room}
        if few:                               # the more devices are idle, the less sure a guess has to be
            least = 0.65 * len(busy) / D
            room = [l for l in room if (self._hopes(l)[min(199, len(l.guess) + 1)] > max(least, 0.3) if self.drafter.deep else self._right(l) > least)]
        fill = 1 if self.drafter.deep else 2  # words that make a frame on trust
        if few and frames < D + 1:
            for l in sorted(room, key=lambda l: l.turn):
                if ahead[l.i] >= (l.k or fill):
                    self._send([(l, (l.T + l.guess)[l.sent:], ahead[l.i])])
                    return True
        want = [l for l in room if ahead[l.i] < (max(1 + more(l), l.k or fill) if few else 1 + more(l) if more(l) and not self.drafter.deep else 0)]
        return bool(want) and self._draft(want)

    def _draft(self, ls):
        got = self.drafter.draft([(l.i, l.T + l.guess, l.taste) for l in ls], lambda: self.tick() or any(l.halt for l in ls) or not self.inq.empty())
        for l, y in zip(ls, got):
            if y is not None:
                l.guess.append(y)
                l.deep.append(self.drafter.depth(l.i))
                l.stats["guessed"] += 1
        return self.drafter.reads or any(y is not None for y in got)          # one that reads goes on reading

    @staticmethod
    def _read(l, most):
        """The next words of a question, cut where they are always cut. An answer that has
        begun is read as it was written, so that it goes on with exactly the same words."""
        return l, l.T[l.sent:l.sent + min(block(l.sent, l.asked, most), l.place - l.sent)], 0

    def _feed_one(self, l):
        """Only one conversation: guess its next words, and send them on trust if that pays."""
        if l.sent < l.place:
            if len(self.flight) > 2 * len(self.devs):      # few enough to stop soon
                return False
            self._send([self._read(l, CHUNK)])
            return True
        full, (g, k, most) = len(l.T) + len(l.guess), self._plan(l)
        pending, can = full - l.sent, l.mode != "plain" and full < self.ctx - 8
        if l.sent == l.place and not self.flight:             # the next word is certain. Do some guesses go with it?
            go = pending > g or not can or not l.guess and self.drafter.behind(l.i, l.T) > 8
        else:
            go = len(self.flight) < most and pending >= k
        if go:
            self._send([(l, (l.T + l.guess)[l.sent:], pending)])
        elif can and (g and not (self.flight and self._waits(not self._copies(l))) or most > 1) and (pending <= g or pending < k):
            if self._draft([l]):
                return True
            if l.sent == l.place and not self.flight:         # no guess: the certain word goes alone
                self._send([(l, (l.T + l.guess)[l.sent:], pending)])
                return True
            return False
        else:
            return False
        return True

    def _take(self, frames):
        """Results came back: the next word for each conversation that was in one of the frames."""
        use, live = [], lambda l, gen: l.on and l.gen == gen
        for segs, buf in frames:
            if total := sum(k for *_, k in segs):
                h, row = net.unpack(buf, (total, self.ends.cfg.wide)), 0
                for p, _, gen, k in segs:
                    if k and live(self.lanes[p // self.ctx], gen):
                        use.append(h[row:row + k])
                    row += k
        if use:
            t0 = time.monotonic()
            scores = iter(zip(self.ends.logits(torch.cat(use)).split([len(x) for x in use]), use))
            now = time.monotonic()
            self.last += 0.1 * (now - t0 - self.last)
        known = {(p, gen) for segs, _ in frames for p, _, gen, _ in segs if live(self.lanes[p // self.ctx], gen)}
        for segs, _ in frames:
            for p, n, gen, k in segs:
                l = self.lanes[p // self.ctx]
                rows, x = next(scores) if k and (p, gen) in known else (None, None)
                if live(l, gen):              # an earlier frame may have shown that this one was a wrong guess
                    l.C[p - l.at:] = [gen] * (n - k)
                    l.ver += 1
                    left = l.place - len(l.C)
                    l.reading = (len(l.C), l.place) if left > 0 and l.place - l.reused > CHUNK else None
                    if k:
                        self._words(l, rows, now, x)
        self._replicate()

    def _words(self, l, rows, now, thoughts):
        miss, fresh = False, []
        for row, thought in zip(rows, thoughts):
            y = choose(row, l.taste, len(l.T))
            if l.odds is not None:
                l.odds.append(_odds(row, y))
            l.C.append(l.gen)
            l.T.append(y)
            l.stamps.append(now)
            fresh.append(y)
            if self.drafter.deep:
                self.drafter.learn(l.i, len(l.T) - 2, thought)
            if l.guess:
                miss, d = l.guess.pop(0) != y, l.deep.pop(0)
                if d:                         # how often the 1st, 2nd... in a row is right, here and in general
                    d = min(d, len(self.sure) - 1)
                    self.sure[d] += 0.02 * ((not miss) - self.sure[d])
                    l.tried.setdefault(d, [0, 0])[miss] += 1
                l.stats["accepted"] += not miss
            if len(l.T) >= l.goal or y == l.eos or miss:
                break
        l.t_first = l.t_first or now
        l.stamp()
        if l.emit:
            l.emit(fresh)
        if len(l.T) >= l.goal or fresh[-1] == l.eos:
            self._end(l)
        elif miss:
            l.stats["misses"] += 1
            self._cancel([l])

    def generate(self, prompt, max_new, hook=None, **kw):
        """One answer, from start to end."""
        self.events = []
        l = self.ask(prompt, max_new, **kw)
        while l.on:
            if hook:
                hook(self)
            self.step()
        return l.out

    def kv_hashes(self, n, lane=None):
        for d in self.devs:
            d.conn.send(dict(t="hash", at=(lane or self.lane).at, n=n))
        return {int(i): h for a in self._wait("hash", [d.id for d in self.devs]).values()
                for i, h in a["h"].items()}

    def close(self):
        """End the session for everyone."""
        self.stop = True
        for x in list(self.known.values()) + list(self.watch.values()):
            x.conn.send(dict(t="bye", why="The session was ended."))
        time.sleep(0.2)
        self.door.head = None
        for x in list(self.known.values()) + list(self.watch.values()):
            x.conn.close()
