"""The device you type on: tokens, guessing, verification, and the RAID logic.

One thread (the engine) runs everything here except the network readers, which
only record what arrived.
"""
import hashlib, os, queue, secrets, threading, time
from collections import deque
from itertools import permutations
from . import fetch, net
from .model import Drafter, Ends

CHUNK = 128


class Dead(Exception):
    """A device vanished, or a connection between two devices broke."""


class NoRoom(Exception):
    """The remaining devices cannot hold the model."""


class Dev:
    def __init__(self, id, conn, name, port, info):
        ip = net.my_ip() if conn.ip.startswith("127.") else conn.ip
        self.id, self.conn, self.name, self.addr = id, conn, name, (ip, port)
        self.lo = self.hi = 0
        self.ms, self.cap, self.info = 1.0, 0, info
        self.links, self.progress, self.failed, self.direct = set(), None, None, True
        self.seen, self.gap, self.gone = time.monotonic(), 0.0, False
        self.keep_log, self.last = False, {}

    def heard(self):
        now = time.monotonic()
        self.gap = max(now - self.seen, self.gap * 0.995)   # slowly forget old hiccups
        self.seen = now

    @property
    def n(self):
        return self.hi - self.lo


def cost(n, d):
    """Seconds-like cost of n layers on d; impossible beyond its memory."""
    return n * d.ms if n <= d.cap else 1e9 + n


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


class Head:
    """trusted: pair.Trusted. local: (name, id, key) of a helper on this same device."""

    def __init__(self, trusted, local=None, port=0, ctx=4096, mirror=True, timeout=1.0,
                 say=lambda s: None, pairing=None):
        self.trusted, self.local, self.ctx, self.mirror_on = trusted, local, ctx, mirror
        self.timeout, self.say = timeout + 2 * net.LAT, say
        self.ends = self.drafter = self.current = None
        self.inq, self.acks, self.arrivals = queue.Queue(), queue.Queue(), queue.Queue()
        self.known, self.nid, self.mid, self.lock = {}, 0, 0, threading.Lock()
        self.secret = secrets.token_bytes(32)
        self.epoch, self.gen, self.suspect = 0, 0, None
        self.devs, self.spares, self.events, self.joining = [], [], [], None
        self.T, self.ctag, self.flight = [], [], deque()
        self.exposed, self.calm = [], -1
        self.stop = False
        self.lis = net.Listener(self._key, self._on_msg, self._on_close, port, pairing=pairing,
                                on_bad=lambda ip: say(f"Refused a device at {ip} that is not paired."))
        self.port = self.lis.port
        threading.Thread(target=self._heartbeat, daemon=True).start()

    def _key(self, id):
        return bytes.fromhex(self.local[2]) if self.local and id == self.local[1] else self.trusted.key(id)

    def is_local(self, d):
        return bool(self.local) and d.conn.id == self.local[1]

    # ---- choosing a model
    def use(self, model):
        """Switch every device to a model that is already prepared here."""
        with self.lock:
            self.current = None               # newcomers wait until we are set
        self.devs, self.spares, self.joining, self.suspect = [], [], None, None
        self.T, self.ctag = [], []
        self.flight.clear()
        self.epoch += 1
        self.ends = self.drafter = None       # free the old one first
        entry, self.target = fetch.CATALOG[model], fetch.folder(model)
        self.model, self.eos = model, entry["end"]
        self.ends = Ends(self.target)
        self.drafter = Drafter(fetch.folder(entry["guesser"]), self.ctx)
        with self.lock:
            self.mid += 1
            while not self.arrivals.empty():
                self.arrivals.get()
            self.current = dict(t="model", mid=self.mid, model=model, ctx=self.ctx, files=fetch.manifest(model))
            for d in self.known.values():
                self._offer(d)

    def _offer(self, d):
        d.lo = d.hi = d.cap = 0
        d.failed, d.progress = None, None
        d.conn.send(self.current)

    def remove(self, name):
        """Forget a device and disconnect it now. Returns whether it was known."""
        ids = self.trusted.remove(name)
        for d in list(self.known.values()):
            if d.conn.id in ids:
                d.conn.send(dict(t="bye", final=True, why="The main device removed this device."))
                threading.Timer(0.3, d.conn.close).start()
        return bool(ids)

    # ---- network threads
    def _hello(self, conn, msg):
        name = self.local[0] if self.local and conn.id == self.local[1] else self.trusted.names().get(conn.id)
        if name is None:
            return conn.close()               # removed a moment ago
        info = dict(ram=float(msg["ram"]), disk=float(msg["disk"]), rate=float(msg["rate"]),
                    run=str(msg["run"]), stored=dict(msg["stored"]))
        with self.lock:
            for old in [d for d in self.known.values() if d.conn.id == conn.id and not d.gone]:
                if old.info["run"] != info["run"] and time.monotonic() - old.seen < 1:
                    conn.send(dict(t="bye", final=True, why="This device is already connected from another window."))
                    return
                old.gone = True               # it lost the connection before we noticed
                old.conn.close()
            self.nid += 1
            d = conn.dev = Dev(self.nid, conn, name, msg["port"], info)
            self.known[d.id] = d
            conn.send(dict(t="welcome", id=d.id))
            if self.current:
                self._offer(d)

    def _on_msg(self, conn, msg, buf):
        t, d = msg["t"], getattr(conn, "dev", None)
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
        d = getattr(conn, "dev", None)
        if d:
            d.gone = True

    def _heartbeat(self):
        beat = time.monotonic()
        while not self.stop:
            if time.monotonic() - beat > 1.5:     # we were the one asleep, not them
                for d in list(self.known.values()):
                    d.seen = time.monotonic()
            beat = time.monotonic()
            for d in list(self.known.values()):
                if not d.gone:
                    d.conn.send(dict(t="ping"))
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
        if self._dead():
            raise Dead
        # A device-to-device link broke. Usually that is a death we are about to
        # notice; if both ends are still alive after the grace period, reroute.
        if self.suspect and time.monotonic() - self.suspect > 1.5 * self.timeout:
            raise Dead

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
        return next((d.id for d in self.known.values() if self.is_local(d)), None)

    def _pair_key(self, a, b):
        """Known only to these two devices and the head that introduced them."""
        return hashlib.sha256(self.secret + f"{min(a.id, b.id)}-{max(a.id, b.id)}".encode()).hexdigest()

    def _share_peers(self):
        live = [d for d in self.known.values() if not self.is_dead(d) and d.cap]
        for d in live:
            d.conn.send(dict(t="peers", peers={x.id: dict(addr=x.addr, key=self._pair_key(d, x)) for x in live if x is not d}))

    def _configure(self):
        n = max(len(self.T) - 1, 0)
        for i, d in enumerate(self.devs):
            nxt = self.devs[i + 1].id if i + 1 < len(self.devs) else 0
            d.conn.send(dict(t="config", epoch=self.epoch, gen=self.gen, lo=d.lo, hi=d.hi,
                             next=nxt, commit=self.ctag[:n], keep_log=d.keep_log))
            d.keep_log = True
        for i, a in self._wait("config", [d.id for d in self.devs]).items():
            self.known[i].direct = a["direct"]
        self.suspect = None

    def _protect(self):
        """Stream each device's KV to exactly the devices that would adopt it."""
        self.exposed = []                     # whose loss means rereading the conversation
        if not self.mirror_on:
            return
        for i, d in enumerate(self.devs):
            tg, hs = [], heirs(self.devs, i)
            if self.is_local(d) or not fits(hs):
                if not self.is_local(d):
                    self.exposed.append(d)
                d.conn.send(dict(t="mirror_out", targets=[], n=0))
                continue
            for h, lo, hi in hs:
                k = f"e{self.epoch}-{d.id}-{lo}-{hi}"
                h.conn.send(dict(t="mirror_in", key=k, lo=lo, hi=hi))
                self._wait(k, [h.id])
                tg.append(dict(key=k, lo=lo, hi=hi, to=h.id, addr=h.addr))
            d.conn.send(dict(t="mirror_out", targets=tg, n=max(len(self.T) - 1, 0)))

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
        for d in [d for d in self.spares if self.is_dead(d)]:
            self.spares.remove(d)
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
                p = arrange(plan(pool, self.ends.cfg.L), self._main())
                break
            except NoRoom:
                if not told:
                    self.say("Not enough memory left. Waiting for a device to come back...")
                    told = True
                self.on_wait()
                time.sleep(0.1)
        self.devs = [d for d, _, _ in p]
        self.spares = [d for d in pool if d not in self.devs]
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
            for hi in range(lo + 1, min(L, lo + new.cap) + 1):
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
        if self.joining is None:
            for d in self.spares:
                if d.cap and not getattr(d, "resting", None) == self.epoch:
                    where = self._placement(d)
                    if where is None:
                        d.resting = self.epoch
                        continue
                    self.spares.remove(d)
                    lo, hi = where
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
        plan(self.spares, self.ends.cfg.L)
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

    def _prefill(self, start):
        """Push committed tokens (all but the last) through every layer."""
        n = len(self.T) - 1
        for s in range(start, n, CHUNK):
            self._send(s, self.T[s:min(s + CHUNK, n)])
        while self.flight:
            r = self._recv(5)
            if r:
                self.ctag[r[0]:] = [self.gen] * r[1]

    def generate(self, prompt, max_new, mode="pipe", k=3, on_loss="raid", hook=None, eos=None, emit=None):
        """mode: plain (no guessing) | sync (guess k, wait) | pipe (send guesses
        without waiting, so every device works at the same time)."""
        eos = self.eos if eos is None else eos
        same = 0                              # an earlier turn may cover the start
        for a, b in zip(self.T[:len(self.ctag)], prompt[:-1]):
            if a != b:
                break
            same += 1
        self.T, self.ctag = list(prompt), self.ctag[:same]
        self.stamps, self.stats, self.reused = [], dict(chunks=0, misses=0, guessed=0, accepted=0), same
        self.events = []
        t0 = time.monotonic()
        try:
            self._cancel()
            self._prefill(same)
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
                    guess += self.drafter.draft(self.T + guess, 1)
                    self.stats["guessed"] += 1
                    r = self._recv(0)
                else:
                    r = self._recv(0.5)
                while r:
                    p, n, h = r
                    now, miss, fresh = time.monotonic(), False, []
                    self.ctag[p:] = []
                    for y in self.ends.logits(h).argmax(-1).tolist():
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
        self.stop = True
        for d in list(self.known.values()):
            d.conn.send(dict(t="bye", why="The main device ended the session."))
        time.sleep(0.2)
        self.lis.close()
        for d in list(self.known.values()):
            d.conn.close()
