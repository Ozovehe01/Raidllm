"""The device you type on: tokens, guessing, verification, and the RAID logic.

One thread (the engine) runs everything here except the network readers, which
only record what arrived.
"""
import hashlib, os, queue, secrets, threading, time
from collections import deque
from itertools import permutations
from . import experts, fetch, net
from .succession import spare
from .model import Drafter, Ends, choose

CHUNK = 128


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
        self.able, self.seen, self.T, self.C, self.sent = False, time.monotonic(), [], [], None


class Dev:
    def __init__(self, id, conn, name, port, info, uid=None):
        ip = net.my_ip() if conn.ip.startswith("127.") else conn.ip
        self.id, self.conn, self.name, self.addr, self.uid = id, conn, name, (ip, port), uid
        self.lo = self.hi = 0
        self.ms, self.cap, self.info = 1.0, 0, info
        self.links, self.progress, self.failed, self.direct = set(), None, None, True
        self.seen, self.gap, self.gone = time.monotonic(), 0.0, False
        self.keep_log, self.last = False, {}
        self.room = self.dense = self.size = 0            # experts: bytes for them, per layer without them, per stripe
        self.fit, self.ram, self.disk, self.told = None, set(), set(), None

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

    @property
    def n(self):
        return self.hi - self.lo


def cost(n, d):
    """Seconds-like cost of n layers on d; impossible beyond its memory. Experts
    that do not fit next to their layer have to be asked for elsewhere."""
    fit = getattr(d, "fit", None)
    return (n + (max(0, n - fit) / 2 if fit is not None else 0)) * d.ms if n <= d.cap else 1e9 + n


def plan(devs, L):
    """Give layers one at a time to whoever would still finish first."""
    devs = [d for d in devs if d.cap > 0]
    if sum(d.cap for d in devs) < L:
        raise NoRoom
    n = {d.id: 0 for d in devs}
    for _ in range(L):
        d = min((d for d in devs if n[d.id] < d.cap), key=lambda d: (n[d.id] + 1) * d.ms)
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


def heirs(devs, i):
    """Who adopts device i's layers: its neighbours, cut where it hurts least."""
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
        self.fit = getattr(d, "fit", None)


def weak(layout, main=None):
    """How many devices of [(dev, lo, hi)] could not be replaced by their neighbours
    alone. The main device does not count: without it there is no cluster."""
    ds = [_As(*x) for x in layout]
    return sum(d.id != main and not fits(heirs(ds, i)) for i, d in enumerate(ds))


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


class Head:
    """door: how others reach this device. original: the main device people paired
    with, as opposed to one standing in for it."""

    def __init__(self, door, ctx=4096, mirror=True, timeout=1.0, say=lambda s: None, original=True, term=1):
        self.door, self.uid, self.ctx, self.mirror_on = door, door.uid, ctx, mirror
        self.original, self.term, self.slept, self.moved = original, term, False, None
        self.timeout, self.say = timeout + 2 * net.LAT, say
        self.ends = self.drafter = self.current = None
        self.inq, self.acks, self.arrivals = queue.Queue(), queue.Queue(), queue.Queue()
        self.known, self.nid, self.mid, self.lock = {}, 0, 0, threading.RLock()
        self.secret = secrets.token_bytes(32)
        self.epoch, self.gen, self.suspect = 0, 0, None
        self.devs, self.spares, self.events, self.joining = [], [], [], None
        self.T, self.ctag, self.flight = [], [], deque()
        self.exposed, self.calm = [], -1
        self.watch, self.version, self.redo = {}, 0, False
        self.every, self.short, self.safety = [], 0, None
        self.wish = None                      # (newcomer, lo, hi) while it collects its experts
        self.stirred, self.tended = False, 0.0            # who holds which experts may need a new look
        self.turn = dict(state="new")         # what the person is waiting for
        self.expect, self.names = {}, {}
        self.halt, self.reading, self.tick = False, None, lambda: None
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
        """Send each follower whatever changed since last time."""
        if not self.current:
            return
        secret, heir = self.turn.get("secret"), next(iter(self._ranked()), None)
        for w in list(self.watch.values()):
            T, C, turn = self.T, self.ctag, self.turn
            if secret and w is not heir:      # someone's private words: only who comes next gets them
                T, C, turn = [], [], dict(state="idle")
            full = w.sent is None or w.sent[0] != self.version
            if full:
                w.T, w.C = [], []
            now = (self.version, self.gen, dict(turn), self.term)
            i, j = _same(w.T, T), _same(w.C, C)
            if not full and now == w.sent and i == len(w.T) == len(T) and j == len(w.C) == len(C):
                continue
            m = dict(t="state", term=self.term, gen=self.gen, turn=turn, leader=self.uid,
                     i=i, toks=T[i:], j=j, tags=C[j:])
            if full:
                m.update(epoch=self.epoch, mid=self.mid, model=self.model, ctx=self.ctx, nid=self.nid,
                         layout=[dict(id=d.id, uid=d.uid, name=d.name, lo=d.lo, hi=d.hi, cap=d.cap, ms=d.ms,
                                      keep_log=d.keep_log, addr=d.addr, room=d.room, dense=d.dense, size=d.size,
                                      fit=d.fit) for d in self.devs])
            w.conn.send(m)
            w.T, w.C, w.sent = T[:], C[:], now

    def resume(self, rep, gone=None):
        """Take over from a copy of the previous leader's state. gone: its uid, if
        it is lost with everything it held."""
        t0 = time.monotonic()
        self.model, self.ctx, self.mid, self.epoch, self.gen = (rep[k] for k in ("model", "ctx", "mid", "epoch", "gen"))
        self.T, self.ctag, self.turn = list(rep["T"]), list(rep["C"]), rep["turn"]
        entry, self.target = fetch.CATALOG[self.model], fetch.folder(self.model)
        self.nid, self.eos = rep["nid"] + 100, entry["end"]
        self.expect = {x["uid"]: x for x in rep["layout"]}
        room = spare(self.model, self.ctx, sum(x["hi"] - x["lo"] for x in rep["layout"] if x["uid"] == self.uid))
        self.current = self._describe()
        self.open()                           # the others arrive while we load
        self.ends = Ends(self.target)
        self._know_experts()
        self.drafter = Drafter(fetch.folder(entry["guesser"]), self.ctx)
        want = {x["id"] for x in rep["layout"] if x["uid"] != gone}
        while want - set(self.known) and time.monotonic() - t0 < 4:
            time.sleep(0.01)
        self.expect, devs, same = {}, [], True
        for x in rep["layout"]:
            d = self.known.get(x["id"])
            if d is None:
                name = self.door.name if x["uid"] == self.uid else self.names.get(x["uid"], x["name"])
                d = Dev(x["id"], _Gone(), name, 0, {}, x["uid"])
                d.lo, d.hi, d.cap, d.ms, d.gone = x["lo"], x["hi"], x["cap"], x["ms"], True
            else:
                k = d.kept
                d.experts({**x, **k.get("experts", {})})
                d.every = self.every
                same = same and (k["epoch"], k["lo"], k["hi"]) == (self.epoch, d.lo, d.hi)
                self.gen, self.top = max(self.gen, k["gen"]), max(getattr(self, "top", 0), k["epoch"])
            devs.append(d)
        self.loaded = time.monotonic() - t0
        for d in devs:                        # leading takes memory that layers could have had
            if self.is_local(d) and not d.gone:
                held = d.hi - d.lo
                d.cap = min(d.cap, held + max(0, int(room // fetch.layer_ram(entry, self.ctx))))
        self._share_peers()
        if same:
            self.devs = devs
            self.recover("raid")
        else:                                 # the old leader was lost while it was reorganising
            self.epoch = max(self.epoch, getattr(self, "top", 0)) + 1
            self.spares = [d for d in devs if not d.gone]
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
        return dict(t="model", mid=self.mid, model=self.model, ctx=self.ctx, files=fetch.manifest(self.model),
                    guesser=fetch.CATALOG[self.model]["guesser"],
                    gfiles=fetch.manifest(fetch.CATALOG[self.model]["guesser"]))

    def _know_experts(self):
        c = self.ends.cfg
        self.every, self.short = [(l, s) for l in range(c.L) for s in range(experts.stripes(c.experts))], 0
        self.safety = None

    # ---- choosing a model
    def use(self, model):
        """Switch every device to a model that is already prepared here."""
        with self.lock:
            self.current = None               # newcomers wait until we are set
        self.devs, self.spares, self.joining, self.suspect, self.wish = [], [], None, None, None
        self.T, self.ctag, self.turn = [], [], dict(state="new")
        self.flight.clear()
        self.epoch += 1
        self.ends = self.drafter = None       # free the old one first
        entry, self.target = fetch.CATALOG[model], fetch.folder(model)
        self.model, self.eos = model, entry["end"]
        self.ends = Ends(self.target)
        self._know_experts()
        self.drafter = Drafter(fetch.folder(entry["guesser"]), self.ctx)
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
        d.lo = d.hi = d.cap = 0
        d.fit, d.ram, d.disk, d.told = None, set(), set(), None
        d.failed, d.progress = None, None
        d.conn.send(dict(t="model", mid=self.mid, model=self.model, ctx=self.ctx,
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
        if t in ("do", "job", "digest", "chat"):
            return self.on_page(w, msg)
        if t == "want":
            c = self.current
            sets = {c["model"]: c["files"], c["guesser"]: c["gfiles"]} if c else {}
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
            self.inq.put((msg, buf))
        elif t == "ack":
            msg["id"] = d.id
            d.last[msg["tag"]] = msg
            self.acks.put(msg)
        elif t == "prog":
            d.last["prog:" + msg["key"]] = msg["upto"]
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
        n = max(len(self.T) - 1, 0)
        for i, d in enumerate(self.devs):
            nxt = self.devs[i + 1].id if i + 1 < len(self.devs) else 0
            d.conn.send(dict(t="config", epoch=self.epoch, gen=self.gen, lo=d.lo, hi=d.hi,
                             next=nxt, commit=self.ctag[:n], keep_log=d.keep_log))
            d.keep_log = True
        self._tend(True)
        for i, a in self._wait("config", [d.id for d in self.devs]).items():
            self.known[i].direct = a["direct"]
        self.suspect = None

    def _tend(self, now=False):
        """Experts: tell everyone what to hold, what to keep on disk, and who has what.
        They remember nothing, so this changes while words are on their way."""
        if not self.every or not self.devs or (not now and time.monotonic() - self.tended < 0.25):
            return
        self.stirred, self.tended = False, time.monotonic()
        live = [d for d in self.devs + self.spares if not self.is_dead(d) and d.cap]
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
        if len(homes) < L or not set(homes.values()) <= ids:
            self.stirred = True
            return                            # in the middle of a repair, which ends with a call to us
        ram, disk = {d.id: d.ram for d in live}, {d.id: d.disk for d in live}
        hold, keep, self.short = experts.share(homes, {d.id: d.room - d.n * d.dense for d in live}, live[0].size, L,
                                               len(self.every) // L, ram, disk, {l: heir.get(l) for l in range(L)})
        where = [{f"{l}-{s}": ids for l, s in self.every if (ids := [i for i in x if (l, s) in x[i]])} for x in (ram, disk)]
        for d in live:
            m = dict(t="experts", mid=self.mid, hold=hold[d.id], keep=keep[d.id], ram=where[0], disk=where[1])
            if m != d.told:
                d.conn.send(m)
                d.told = m

        self._safety(live)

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
        live = [d for d in self.devs + self.spares if not self.is_dead(d)]
        once = [[d for d in live if k in d.disk] for k in self.every]
        return {h[0].name: h[0] for h in once if len(h) == 1}, sum(len(h) > 1 for h in once) / max(len(once), 1)

    @property
    def copies(self):
        """How safe the experts are: (computers that have the rarest one, average number that have one in RAM)."""
        live = [d for d in self.devs + self.spares if not d.gone]
        return (min(sum(k in d.disk for d in live) for k in self.every),
                sum(k in d.ram for k in self.every for d in live) / len(self.every)) if self.every else (0, 0)

    def settled(self):
        """Is every expert where it should be?"""
        return all(set(d.told["hold"]) <= d.ram and set(d.told["keep"]) <= d.disk
                   for d in self.devs + self.spares if d.told and not d.gone)

    def _protect(self):
        """Stream each device's KV to exactly the devices that would adopt it."""
        self.exposed = []                     # whose loss means rereading the conversation
        for i, d in enumerate(self.devs if self.mirror_on else ()):
            tg, hs = [], heirs(self.devs, i)
            if d.id == self._main() or not fits(hs):
                if d.id != self._main():
                    self.exposed.append(d)
                d.conn.send(dict(t="mirror_out", targets=[], n=0))
                continue
            for h, lo, hi in hs:
                k = f"e{self.epoch}-{d.id}-{lo}-{hi}"
                h.conn.send(dict(t="mirror_in", key=k, lo=lo, hi=hi))
                self._wait(k, [h.id])
                tg.append(dict(key=k, lo=lo, hi=hi, to=h.id, addr=h.addr))
            d.conn.send(dict(t="mirror_out", targets=tg, n=max(len(self.T) - 1, 0)))
        self.redo = False
        self.version += 1                     # followers need the new layout
        self._replicate()

    def _cancel(self):
        self.gen += 1
        for d in self.devs:
            d.conn.send(dict(t="cancel", gen=self.gen))
        self.flight.clear()

    def _retire(self, d):
        """Fence a device off. If it wakes up it must join again as a new one."""
        self.known.pop(d.id, None)
        d.conn.close()

    def _collect(self):
        while not self.arrivals.empty():
            d = self.arrivals.get()
            if not self.is_dead(d) and d.cap and d not in self.spares:
                self.spares.append(d)
                self._share_peers()
                self.stirred = True
        for d in [d for d in self.spares if self.is_dead(d)]:
            self.spares.remove(d)
            self.stirred = True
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
                if not told:
                    self.say("Not enough memory left. Waiting for a device to come back...")
                    told = True
                if self.moved:
                    raise Moved(self.moved)
                self.on_wait()
                time.sleep(0.1)
        self.devs = [d for d, _, _ in p]
        self.spares = [d for d in pool if d not in self.devs]
        self.wish = None
        for d, lo, hi in p:
            d.lo, d.hi, d.keep_log = lo, hi, False
        self.epoch += 1
        self.gen += 1
        self.flight.clear()
        self._configure()
        self._prefill(0)
        self._protect()

    # ---- losing a device
    def recover(self, mode="raid"):
        """Repair until the pipeline works. mode: raid | log | restart."""
        again = False
        while True:
            try:
                self._recover_once(mode, again)
                return
            except Dead:                      # more may vanish while we repair
                again = True

    def _recover_once(self, mode, again):
        t0, dead = time.monotonic(), self._dead()
        n = max(len(self.T) - 1, 0)
        commit, old, hs, h = self.ctag[:n], self.devs, [], 0
        ev = dict(kind="loss" if dead else "reroute", mode=mode, dead=[d.name for d in dead], tokens=n,
                  silent=max([t0 - d.seen for d in dead], default=0))
        if self.joining:                      # the newcomer waits its turn
            if self.joining["new"]:
                self.spares.append(self.joining["d"])
            self.joining = None
        if len(dead) == 1 and not again:
            i = old.index(dead[0])
            hs = heirs(old, i)
        simple = not again and (not dead or fits(hs))
        for d in dead:
            self._retire(d)
        self.devs = [d for d in old if d not in dead]
        self._cancel()
        if not simple:
            self._rebuild()
        else:
            if dead:
                h = self._inherit(mode, dead[0], old[:i], hs, commit, n, ev)
            else:
                h = n
            self.epoch += 1
            self.gen += 1
            self._configure()
            if mode == "restart":
                self._prefill(0)
                h = 0
            self._protect()
        ev.update(from_mirror=h, replayed=n - h, recover=time.monotonic() - t0)
        self.events.append(ev)
        self.on_event(ev)

    def _inherit(self, mode, dead, ups, hs, commit, n, ev):
        for a, lo, hi in hs:
            key = f"e{self.epoch}-{dead.id}-{lo}-{hi}" if mode == "raid" else ""
            a.conn.send(dict(t="adopt", lo=lo, hi=hi, key=key, commit=commit))
        r = self._wait("adopt", [a.id for a, _, _ in hs])
        ev.update(load=max(x["load"] for x in r.values()), copy=max(x["copy"] for x in r.values()))
        h = min(x["have"] for x in r.values())
        if h < n and mode != "restart":
            chain = [dict(to=a.id, lo=lo, hi=hi) for a, lo, hi in hs]
            ids, ok = [a.id for a, _, _ in hs], False
            if ups and hs[0][0] is ups[-1]:    # the upstream neighbour logged the lost inputs
                ups[-1].conn.send(dict(t="logstat", p=h, commit=commit))
                ok = self._wait("logstat", [ups[-1].id])[ups[-1].id]["ok"]
            msg = dict(t="replay", epoch=self.epoch, p=h, end=n)
            if ok:
                a, lo, hi = hs[0]
                a.conn.send(dict(msg, lo=lo, hi=hi, then=chain[1:]))
            else:                             # or rebuild those inputs from the text
                pre = [dict(to=u.id, lo=u.lo, hi=u.hi) for u in ups]
                if ups and hs[0][0] is ups[-1]:
                    pre[-1]["hi"] = chain[0]["hi"]
                    chain = chain[1:]
                chain = pre + chain
                ids = [c["to"] for c in chain]
                self.known[chain[0]["to"]].conn.send(
                    dict(msg, lo=chain[0]["lo"], hi=chain[0]["hi"], then=chain[1:]),
                    self.ends.embed(self.T[h:n]))
            self._wait("replay", ids)
            ev["source"] = "log" if ok else "text"
        for a, lo, hi in hs:
            if hi > a.hi:
                a.keep_log = False            # its output boundary moved
            a.lo, a.hi = min(a.lo, lo), max(a.hi, hi)
        return h

    # ---- gaining a device: prepared in the background while running
    def _placement(self, new):
        """Best range for a newcomer, or None if it would not help."""
        L, every = self.ends.cfg.L, []
        now = max(cost(d.n, d) for d in self.devs)
        edges = {d.lo for d in self.devs} | {L}
        for lo in range(L):
            for hi in range(lo + 1, min(L, lo + (new.cap if new.fit is None else min(new.cap, new.fit))) + 1):
                if not any(lo <= e <= hi for e in edges):
                    continue                  # would cut one device in two
                left = [d.n - max(0, min(hi, d.hi) - max(lo, d.lo)) for d in self.devs]
                if min(left) <= 0:
                    continue
                c = max([cost(hi - lo, new)] + [cost(x, d) for x, d in zip(left, self.devs)])
                every.append((c, lo, hi))
        if not every:
            return None
        every.sort()
        if every[0][0] > 0.9 * now and not self.exposed:
            return None

        def after(lo, hi):
            keep = [(d, d.lo if d.lo < lo else max(d.lo, hi), d.hi if d.hi > hi else min(d.hi, lo)) for d in self.devs]
            return weak(sorted(keep + [(new, lo, hi)], key=lambda x: x[1]), self._main())
        near = [x for x in every if x[0] <= 1.15 * every[0][0]]     # nearly as fast: take the safest
        return min(near, key=lambda x: (after(*x[1:]), x[0]))[1:]

    def _shift(self):
        """Would moving layers between two neighbours clearly speed things up?
        After a loss at the end of the chain, one neighbour has inherited it all."""
        now, risk = max(cost(d.n, d) for d in self.devs), weak([(d, d.lo, d.hi) for d in self.devs], self._main())
        best = None
        for i in range(len(self.devs) - 1):
            a, b = self.devs[i], self.devs[i + 1]
            for m in range(a.lo + 1, b.hi):
                if m == a.hi:
                    continue
                new = [(d, d.lo, m) if d is a else (d, m, d.hi) if d is b else (d, d.lo, d.hi) for d in self.devs]
                c = max(cost(hi - lo, d) for d, lo, hi in new)
                if c < 0.85 * now and (best is None or c < best[0]) and weak(new, self._main()) <= risk:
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
        d, n = j["d"], max(len(self.T) - 1, 0)
        if self.is_dead(d):
            self.joining = None
            if j["new"]:
                self._retire(d)
            return                            # otherwise the usual check notices
        if j["step"] == 0:
            if "preload" in d.last and all(k in d.last for k, *_ in j["parts"]):
                for k, a, b, s in j["parts"]:
                    s.conn.send(dict(t="mirror_out", add=True, n=n,
                                     targets=[dict(key=k, lo=a, hi=b, to=d.id, addr=d.addr)]))
                j["step"] = 1
            return
        if n and min(d.last.get("prog:" + k, 0) for k, *_ in j["parts"]) < n - 16:
            return                            # still catching up
        t0 = time.monotonic()
        self._cancel()
        commit = self.ctag[:n]
        while True:
            have = []
            for k, a, b, _ in j["parts"]:
                d.conn.send(dict(t="adopt", lo=a, hi=b, key=k, commit=commit))
                have.append(self._wait("adopt", [d.id])[d.id]["have"])
            if min(have) >= n:
                break
            if time.monotonic() - t0 > 3:     # not converging: try again later
                self.joining = None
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
        if j["new"]:
            self.devs.append(d)
        self.devs.sort(key=lambda x: x.lo)
        self.joining = None
        self.epoch += 1
        self.gen += 1
        self._configure()
        self._protect()
        ev = dict(kind="join" if j["new"] else "shift", name=d.name, pause=time.monotonic() - t0, tokens=n)
        self.events.append(ev)
        self.on_event(ev)

    # ---- running the pipeline
    def on_event(self, ev):
        pass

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

    def idle(self, on_loss="raid"):
        """Keep the cluster healthy while nobody is asking anything."""
        try:
            self._check()
            self._collect()
            self._replicate()
            if self.spares and len(self.T) < 2 and self.joining is None and getattr(self, "tried", None) != self.epoch:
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
            self.recover(on_loss)

    def _send(self, p, toks):
        self.devs[0].conn.send(dict(t="fwd", epoch=self.epoch, gen=self.gen, p=p, n=len(toks)),
                               self.ends.embed(toks))
        self.flight.append((p, len(toks)))
        self.sent_at = time.monotonic()

    def _recv(self, timeout):
        """Next live result, or None. Raises Dead if the pipeline broke."""
        end = time.monotonic() + timeout
        while True:
            try:
                msg, buf = self.inq.get(timeout=max(0, min(0.02, end - time.monotonic())))
                if msg["epoch"] == self.epoch and msg["gen"] == self.gen:
                    self.flight.popleft()
                    self.sent_at = time.monotonic()
                    return msg["p"], msg["n"], net.unpack(buf, (msg["n"], self.ends.cfg.d))
            except queue.Empty:
                self._check()
                if self.flight and time.monotonic() - self.sent_at > 60:
                    raise Dead                # everyone answers, yet nothing arrives
                if time.monotonic() >= end:
                    return None

    def _prefill(self, start, halting=False):
        """Push committed tokens (all but the last) through every layer."""
        n, at = len(self.T) - 1, start
        while at < n or self.flight:
            while at < n and len(self.flight) <= 2 * len(self.devs):      # few enough to stop soon
                self._send(at, self.T[at:min(at + CHUNK, n)])
                at = min(at + CHUNK, n)
            r = self._recv(0.1)
            if r:
                self.ctag[r[0]:] = [self.gen] * r[1]
            self.reading = (len(self.ctag), n) if n - start > CHUNK else None
            self.tick()
            if self.halt and halting:
                break
        self.reading = None

    def generate(self, prompt, max_new, mode="pipe", k=3, on_loss="raid", hook=None, eos=None, emit=None, taste=None,
                 odds=False):
        """mode: plain (no guessing) | sync (guess k, wait) | pipe (send guesses
        without waiting, so every device works at the same time).
        taste: see model.choose. odds: remember how sure the model was, in self.odds.
        Setting self.halt ends it early."""
        eos = self.eos if eos is None else eos
        same = 0                              # an earlier turn may cover the start
        for a, b in zip(self.T[:len(self.ctag)], prompt[:-1]):
            if a != b:
                break
            same += 1
        self.T, self.ctag = list(prompt), self.ctag[:same]
        self._replicate()
        self.stamps, self.stats, self.reused = [], dict(chunks=0, misses=0, guessed=0, accepted=0), same
        self.events, self.odds = [], []
        t0 = time.monotonic()
        try:
            self._cancel()
            self._prefill(same, True)
        except Dead:
            self.ctag = self.ctag[:same]
            self.recover("restart")
        self.t_prefill = time.monotonic() - t0
        goal = min(len(prompt) + max_new, self.ctx - 16)
        guess, sent, epoch = [], len(self.T) - 1, self.epoch
        self.t_start = time.monotonic()
        while True:
            try:
                if hook:
                    hook(self)
                if self.halt:
                    self._cancel()
                    self.halt, self.t_end = False, time.monotonic()
                    out = self.T[len(prompt):]
                    self.T = self.T[:len(self.ctag) + 1]      # stopped before the prompt was read
                    self.ctag = self.ctag[:len(self.T) - 1]
                    return out
                self._join_step()
                if self.epoch != epoch:
                    guess, sent, epoch = [], len(self.T) - 1, self.epoch
                room = len(self.flight) < (len(self.devs) + 1 if mode == "pipe" else 1)
                seq_len = len(self.T) + len(guess)
                pending = seq_len - sent
                can = mode != "plain" and seq_len < self.ctx - 8
                if mode == "pipe":
                    ready = pending >= k or (pending and not self.flight)
                else:
                    ready = pending and (not can or pending > k)
                if room and ready:
                    self._send(sent, (self.T + guess)[sent:])
                    self.stats["chunks"] += 1
                    sent = seq_len
                    r = self._recv(0)
                elif room and can:
                    guess += self.drafter.draft(self.T + guess, 1, taste, lambda: self.tick() or self.halt)
                    self.stats["guessed"] += 1
                    r = self._recv(0)
                else:
                    r = self._recv(0.5)
                while r:
                    p, n, h = r
                    now, miss, fresh = time.monotonic(), False, []
                    self.ctag[p:] = []
                    for row in self.ends.logits(h):
                        y = choose(row, taste, len(self.T))
                        if odds:
                            self.odds.append(_odds(row, y))
                        self.ctag.append(self.gen)
                        self.T.append(y)
                        self.stamps.append(now)
                        fresh.append(y)
                        if guess and guess[0] == y:
                            guess.pop(0)
                            self.stats["accepted"] += 1
                        elif guess:
                            miss = True
                        if len(self.T) >= goal or y == eos or miss:
                            break
                    self._replicate()
                    if emit:
                        emit(fresh)
                    if len(self.T) >= goal or fresh[-1] == eos:
                        self._cancel()
                        self.t_end = now
                        return self.T[len(prompt):]
                    if miss:
                        self.stats["misses"] += 1
                        self._cancel()
                        guess, sent = [], len(self.T) - 1
                    r = self._recv(0)
            except Dead:
                self.recover(on_loss)
                guess, sent, epoch = [], len(self.T) - 1, self.epoch

    def kv_hashes(self, n):
        for d in self.devs:
            d.conn.send(dict(t="hash", n=n))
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
