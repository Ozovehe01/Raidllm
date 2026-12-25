"""One device: holds layers [lo, hi), computes, and protects its neighbours.

It only ever needs to reach the head. Devices also try to connect to each other
directly, because that is faster; where a firewall refuses, frames are relayed
through the head instead.

Protection has two parts, like a database:
  * activation log - what this device sent downstream, kept in RAM
  * KV mirror      - a neighbour's KV, streamed here in the background and kept
                     on disk, for exactly the layers this device would adopt
"""
import hashlib, os, queue, secrets, shutil, tempfile, threading, time
from itertools import groupby
import psutil, torch
from . import cards, experts, fetch, net
from .disk import swap
from .succession import Watchdog, knock, seek
from .model import Config, Slice, Weights, best_dtype, block, dense_ram, is_q4, layer_file, valid_prefix, DT

RUN = os.environ.get("RAIDLLM_RUN") or secrets.token_hex(8)   # tells a reconnect apart from a second copy
BITE = 256 << 10            # mirror frames stay small so they never block a token


class Mirror:
    def __init__(self, path, layers, cfg, size):
        self.layers, self.path = list(layers), path
        shape = (len(self.layers), 2, cfg.kvh, size, cfg.hd)
        n = 1
        for s in shape:
            n *= s
        self.t = torch.from_file(path, shared=True, size=n, dtype=DT).view(shape)
        try:
            os.unlink(path)   # space is reclaimed when the mapping goes away
        except OSError:
            pass              # Windows: removed with the session folder
        self.tags = torch.full((size,), -1, dtype=torch.int32)

    def write(self, p, n, tags, buf):
        s = self.t.shape
        self.t[:, :, :, p:p + n] = net.unpack(buf, (s[0], 2, s[2], n, s[4]))
        self.tags[p:p + n] = torch.tensor(tags, dtype=torch.int32)


class Relay:
    """Same send() as a connection, but goes through whoever leads."""

    def __init__(self, session, pid):
        self.ses, self.pid = session, pid

    @property
    def backlog(self):
        return self.ses.head.backlog

    @property
    def sent(self):
        return 0

    @property
    def closed(self):
        return self.ses.head is None or self.ses.head.closed

    def send(self, msg, payload=None):
        self.ses.head.send(dict(t="relay", to=self.pid, m=msg), payload)

    def close(self):
        pass


def runs(tags):
    """[5, 5, 5, 7] as [[5, 3], [7, 1]]: long lists of tags are mostly repeats."""
    return [[g, len(list(x))] for g, x in groupby(tags)]


def tags_of(pairs):
    return torch.tensor([g for g, n in pairs for _ in range(n)], dtype=torch.int32)


def peer_id(pid):
    return f"{pid:032x}"


def stored():
    """Bytes of each model already on this device."""
    root, out = os.path.join(fetch.HOME, "models"), {}
    for m in os.listdir(root) if os.path.isdir(root) else ():
        if m in fetch.CATALOG:
            out[m] = sum(e.stat().st_size for e in os.scandir(os.path.join(root, m)) if e.name.startswith(("layer-", "experts-")))
    return out


def usable(ram):
    """What this device can give without slowing its owner down much."""
    return max(0, ram * 0.75 - 6e8)


def free_ram():
    fake = os.environ.get("RAIDLLM_RAM_GB")   # tests pretend to be small devices
    return float(fake) * 1e9 if fake else psutil.virtual_memory().available


class Session:
    """This device's part of the model. Outlives the leader it started with."""

    def __init__(self, me, say=print):
        self.me, self.say, self.head, self.to, self.silent = me, say, None, None, False
        self.dog = Watchdog(self._silence)
        self.inbox, self.done = queue.Queue(), threading.Event()
        self.epoch, self.gen, self.next, self.m, self.mid = -1, 0, None, None, 0
        self.gens, self.last = [0], False     # of each lane; do we hold the last layer
        self.targets, self.mirrors, self.peers, self.keys, self.pid = [], {}, {}, {}, None
        self.busy, self.out, self.final, self.pool, self.sight = 0.0, None, None, None, None
        os.makedirs(os.path.join(fetch.HOME, "tmp"), exist_ok=True)
        self.tmp = tempfile.mkdtemp(dir=os.path.join(fetch.HOME, "tmp"))
        self.lis = net.Listener(lambda i: self.keys.get(i), self.on_peer)

    def hello(self):
        keep = dict(mid=self.mid, epoch=self.epoch, gen=self.gen, lo=self.m.lo, hi=self.m.hi) \
            if self.m is not None and (self.epoch >= 0 or not self.pool) else None        # also when it only keeps copies
        if keep and self.pool:
            keep["experts"] = dict(self.pool.inventory(), room=self.room)
        card = cards.find()
        return (dict(t="hello", role="worker", resume=keep, port=self.lis.port, ram=free_ram(), threads=torch.get_num_threads(),
                            disk=shutil.disk_usage(fetch.HOME).free, rate=speed(), run=RUN,
                            stored=stored(), card=card.about() if card else None))

    def connect(self, cand):
        return knock(self.me, cand, self.hello(), self.on_msg, self._closed, 3) not in (None, "notyet")

    def _silence(self):
        self.silent = True
        if self.head:
            self.head.close()

    def _closed(self, conn):
        if conn is self.head and not self.done.is_set():
            self.inbox.put((dict(t="lost"), None))

    def do_lost(self, msg, buf):
        """The leader is gone: take our layers and memory to the next one."""
        self.dog.rest()
        time.sleep(0.02)
        if self.done.is_set() or orphaned():
            return self.stop()
        c = seek(self.me, self.hello, self.on_msg, self._closed, self.silent, self.to, stop=self.done.is_set)
        self.silent, self.to = False, None
        if not c:
            self.stop()

    def stop(self):
        self.done.set()
        self.inbox.put((None, None))

    def close(self):
        self.stop()
        self.lis.close()
        self.dog.rest()
        if self.head:
            self.head.close()
        for c in list(self.peers.values()):
            if c:
                c.close()
        for t in self.targets:
            t["link"].close()
        if self.out:
            self.out.close()
        if self.pool:
            self.pool.close()
        self.mirrors = {}
        shutil.rmtree(self.tmp, ignore_errors=True)

    # ---- network threads: only what must not wait for compute
    def on_peer(self, conn, msg, buf):
        """Other devices may only pass work along, never give orders."""
        if msg["t"] in ("fwd", "replay", "mirror", "ask", "did", "pull", "piece"):
            self.on_msg(conn, msg, buf)

    def on_msg(self, conn, msg, buf):
        t = msg["t"]
        if conn is self.head or t == "welcome":
            self.dog.hear()
        if t == "ping":                       # answered even while computing:
            conn.send(dict(t="pong"))         # busy is not the same as dead
        elif t == "line":
            self.me.learn(msg)
        elif t == "handover":
            self.to = msg["to"]
            conn.close()
        elif t == "cancel":
            for i in msg["lanes"]:
                if i < len(self.gens):
                    self.gens[i] = max(self.gens[i], msg["gen"])
            self.gen = max(self.gen, msg["gen"])
        elif t == "mirror":
            m = self.mirrors.get(msg["key"])
            if m is not None:
                m.write(msg["p"], msg["n"], msg["tags"], buf)
                self.head.send(dict(t="prog", key=msg["key"], upto=msg["p"] + msg["n"]))
        elif t in ("ask", "did", "pull", "piece"):
            if self.pool:
                self.pool.on_msg(msg, buf)
        elif conn is self.head and t == "experts":
            if self.pool and msg["mid"] == self.mid:
                self.pool.orders(msg)
                self.inbox.put((dict(t="seer"), None))
        elif conn is self.head and t == "peers":
            self._peers({int(k): v for k, v in msg["peers"].items()})
        elif t == "welcome":
            self.head, self.pid = conn, msg["id"]
        elif conn is self.head and t == "bye":
            if msg.get("final"):
                self.final = msg["why"]
            else:
                self.say(msg["why"])
            self.stop()
        elif conn is self.head or t in ("fwd", "replay"):
            self.inbox.put((msg, buf))

    def _peers(self, now):
        """The head introduces devices to each other, with a key for each pair."""
        self.keys = {peer_id(p): bytes.fromhex(v["key"]) for p, v in now.items()}
        for p in [p for p in list(self.peers) if p not in now]:
            c = self.peers.pop(p)
            if c:
                c.close()
        for p, v in now.items():
            if p not in self.peers:
                self.peers[p] = None
                threading.Thread(target=self._meet, args=(p, v["addr"]), daemon=True).start()

    def _dial(self, pid, addr, on_close=None):
        return net.dial(addr, peer_id(self.pid), self.keys[peer_id(pid)], self.on_peer, on_close, 2.0).start()

    def _bulk(self, pid, addr):
        for _ in range(4):                    # the other side may be about to learn a new key
            try:
                return self._dial(pid, addr)
            except net.BadKey:
                time.sleep(0.1)
        return self._dial(pid, addr)

    def _meet(self, pid, addr):
        """Try a direct connection; the relay covers us if it never works."""
        if os.environ.get("RAIDLLM_NO_DIRECT"):
            return
        for wait in (0, 0.5, 2):              # the other side may not know our key yet
            time.sleep(wait)
            try:
                self.peers[pid] = self._dial(pid, addr, lambda c: self.head.send(dict(t="linkdown", peer=pid)))
                self.head.send(dict(t="link", peer=pid))
                return
            except (OSError, net.BadKey):
                pass
            except KeyError:
                return

    def _route(self, pid):
        """Fixed for a whole epoch, so frames can never overtake each other."""
        if pid == 0:
            return self.head
        c = self.peers.get(pid)
        return c if c and not c.closed else Relay(self, pid)

    # ---- receiving a model, piece by piece, from the head
    def do_model(self, msg, buf):
        self.mid, self.model, self.ctx, self.lanes = msg["mid"], msg["model"], msg["ctx"], msg["lanes"]
        self.size, self.gens = self.ctx * self.lanes, [0] * self.lanes
        for t in self.targets:
            t["link"].close()
        if self.out:
            self.out.close()
        self.targets, self.mirrors, self.m, self.epoch, self.out, self.sight = [], {}, None, -1, None, None
        if self.pool:
            self.pool.close()
            self.pool = None
        if not fetch.safe(self.model, msg["files"]):
            raise ValueError("unexpected file names")
        self.path, self.files = fetch.folder(self.model), msg["files"]
        os.makedirs(self.path, exist_ok=True)

        def have(f):
            p = os.path.join(self.path, f)
            return os.path.exists(p) and os.path.getsize(p) == self.files[f][0]
        todo = [f for f in fetch.must(self.files) if not have(f)]
        self.need, self.got, self.t0 = sum(self.files[f][0] for f in todo), 0, time.time()
        if self.need > shutil.disk_usage(self.path).free * 0.95:
            self.say(f"Not enough free disk space: this model needs {self.need / 1e9:.1f} GB.")
            return self.head.send(dict(t="cannot", mid=self.mid, why="not enough disk space"))
        self.plan = ((f, o, min(2 << 20, self.files[f][0] - o)) for f in todo
                     for o in range(0, self.files[f][0], 2 << 20))
        if not todo:
            return self.do_bench(dict(mid=self.mid), None)
        for _ in range(6):
            self._ask()

    def do_resize(self, msg, buf):
        """Memory for fewer conversations. What was in it is read again."""
        self.lanes, self.size = msg["lanes"], self.ctx * msg["lanes"]
        self.gens = [max(self.gens)] * self.lanes
        if self.m is None:
            return                            # still getting the model
        self._unmirror()
        self.mirrors = {}
        self.m.resize(self.size)
        self.log = torch.zeros(self.size, self.m.cfg.wide, dtype=DT)
        self.logtag = torch.full((self.size,), -1, dtype=torch.int32)
        self._lend(self._on_card())
        if self.pool:                         # what this frees is for experts
            per = dense_ram(self.m.cfg, self.size)
            self.room = int(max(0, self.free - 2 * per))
            self.pool.limit(self.free, per)

    def _ask(self):
        nxt = next(self.plan, None)
        if nxt:
            self.head.send(dict(t="want", mid=self.mid, model=self.model, file=nxt[0], off=nxt[1], n=nxt[2],
                                got=self.got, need=self.need))

    def do_file(self, msg, buf):
        if msg["mid"] != self.mid:
            return
        f, p = msg["file"], os.path.join(self.path, msg["file"])
        if msg["off"] == 0:
            self.out, self.hash = open(p + ".part", "wb"), hashlib.sha256()
        self.out.write(buf)
        self.hash.update(buf)
        self.got += len(buf)
        if self.got * 10 // self.need > (self.got - len(buf)) * 10 // self.need:
            mb = self.got / 1e6 / max(time.time() - self.t0, 0.01)
            self.say(f"Receiving the model: {100 * self.got // self.need}% of {self.need / 1e9:.1f} GB, {mb:.0f} MB/s")
        if msg["off"] + len(buf) >= self.files[f][0]:
            self.out.close()
            self.out = None
            if self.hash.hexdigest() != self.files[f][1]:
                os.remove(p + ".part")
                self.say("The model arrived damaged. Reconnecting to try again.")
                return self.stop()
            swap(p + ".part", p)
        if self.got >= self.need:
            self.do_bench(dict(mid=self.mid), None)
        else:
            self._ask()

    def do_bench(self, msg, buf):
        self.say("Measuring this device...")
        cfg = Config(self.path)
        if cfg.experts:
            return self._ready_experts(cfg)
        dt, sec, each = best_dtype(self.path)
        size = os.path.getsize(layer_file(self.path, 0)) * (2 if dt != DT and not is_q4(self.path) else 1)
        per = size + 2 * cfg.kvh * cfg.hd * self.size * (2 if dt == DT else 4)
        cap = int(min(cfg.L, usable(free_ram()) // per))
        card, csec, more = cards.trial(self.path)
        self.m = Slice(self.path, 0, 0, self.ctx, dt, lanes=self.lanes, card=card)
        self.lent = card.free() if card else 0
        self.m.fast = fast = min(cfg.L, self._on_card())
        if fast:
            cap = min(cfg.L, cap if card.shared else cap + fast)
            fast = min(fast, cap)
        self.log = torch.zeros(self.size, cfg.wide, dtype=DT)
        self.logtag = torch.full((self.size,), -1, dtype=torch.int32)
        self.head.send(dict(t="ready", mid=self.mid, ms=sec * 1000, cap=cap, fast=fast, fms=csec * 1000, more=more, each=each))
        self.say(f"Ready. Room for {cap} of {cfg.L} layers" + (f", {fast} of them on the graphics card ({card.name})." if fast else "."))

    def _on_card(self):
        """How many layers fit on the graphics card, each with its memory."""
        if not self.m.card:
            return 0
        cfg = self.m.cfg
        weights = os.path.getsize(layer_file(self.path, 0)) + (cfg.experts * self.pool.store.size if self.pool else 0)
        weights *= 1.12                       # its form is a little larger
        return int(self.lent // (weights + 2 * cfg.kvh * cfg.hd * self.size * 2))

    def _lend(self, n):
        """Put up to n layers on the graphics card, with all their experts."""
        self.m.fast = n
        if self.m.shelf:
            self.m.shelf.most = n * self.m.cfg.experts
        return n

    def _ready_experts(self, cfg):
        """Which layers and which experts we hold are two separate questions."""
        from . import q4
        if cfg.form == "deepseek":
            from . import deepseek
            q4.sure(lambda: deepseek.warm(cfg))
        else:
            q4.warm_experts()
        # what was sent on is remembered as well, and there words may be several times as wide
        per, free = dense_ram(cfg, self.size), usable(free_ram()) - 2 * (cfg.wide - cfg.d) * self.size
        self.free, self.room = free, int(max(0, free - 2 * per))
        store = experts.Store(self.path, cfg, budget=max(self.room, 1))
        self.pool = experts.Shared(store, self.pid, self._route, lambda m: self.head.send(dict(m, mid=self.mid)), self.files,
                                   lambda p: self.peers.get(p) is not None and self.peers[p].closed)
        self.pool.limit(free, per)
        # Apple's cards share the memory of the computer, so a second copy would cost what others need
        card, csec, more = cards.trial(self.path, mixed=True) if cfg.form != "deepseek" and not getattr(cards.find(), "shared", True) else (None, 0, 0)
        self.m = Slice(self.path, 0, 0, self.ctx, torch.float32, pool=self.pool, lanes=self.lanes, card=card)
        self.lent = card.free() if card else 0
        fast = self._lend(min(cfg.L, self._on_card()))
        self.log = torch.zeros(self.size, cfg.wide, dtype=DT)
        self.logtag = torch.full((self.size,), -1, dtype=torch.int32)
        layer = per + cfg.experts * store.size
        ms = 1.2e3 * fetch._params(fetch.CATALOG[self.model]) / speed()
        self.head.send(dict(t="ready", mid=self.mid, ms=ms, fast=fast, fms=csec * 1000, more=more, cap=int(min(cfg.L, free // per)), size=store.size * experts.STRIPE,
                            room=self.room, dense=per, fit=int(min(cfg.L, free // layer)), **self.pool.inventory()))
        self.say(f"Ready. Room for {min(self.room // store.size, cfg.L * cfg.experts)} of {cfg.L * cfg.experts} experts." + (f" {fast} layers with their experts also on the graphics card ({card.name})." if fast else ""))

    # ---- compute thread
    def run(self):
        while not self.done.is_set():
            try:
                msg, buf = self.inbox.get(timeout=0.005 if self._pump_due() else 1.0)
            except queue.Empty:
                self._pump()
                continue
            if msg is None:
                break
            if self.m is None and msg["t"] not in ("model", "file", "lost", "resize"):
                continue                      # left over from the previous model
            getattr(self, "do_" + msg["t"])(msg, buf)

    def ack(self, tag, **kw):
        self.head.send(dict(t="ack", tag=tag, **kw))

    def _forward(self, x, segs, layers, unwanted):
        """An expert that nobody has any more is waited for, but only as long as somebody
        wants the result. Otherwise we would never hear who leads now."""
        if self.pool:
            self.pool.unwanted = lambda: self.head.closed or self.done.is_set() or unwanted()
        return self.m.forward(x, segs, layers)

    def do_seer(self, msg, buf):
        """The model's own layer for guesses: one of us has it, next to its other work."""
        c = self.m.cfg
        if self.pool.seer and not self.sight:
            self.sight = Slice(self.path, c.L, c.L + 1, 8, torch.float32, pool=self.pool, lanes=max(8, self.lanes))
        elif not self.pool.seer and self.sight:
            self.sight.drop([c.L])
            self.sight = None
        if self.sight:
            self.head.send(dict(t="seer", mid=self.mid))

    def do_guess(self, msg, buf):
        if not self.sight:
            return
        end = time.monotonic() + 1
        self.pool.unwanted = lambda: self.head.closed or self.done.is_set() or time.monotonic() > end
        try:
            x = self.sight.forward(net.unpack(buf, (len(msg["segs"]), self.m.cfg.wide)), msg["segs"])
        except experts.Unwanted:
            return                            # an expert for it is missing, and it was only a guess
        self.head.send(dict(t="guess", id=msg["id"], n=len(x)), x)

    def do_fwd(self, msg, buf):
        """Words of one or more conversations: segs is [[place, how many, generation,
        how many of the last ones the leader needs], ...]."""
        if msg["epoch"] != self.epoch:
            return                            # old topology
        segs, live = msg["segs"], [s[2] >= self.gens[s[0] // self.ctx] for s in msg["segs"]]
        if not any(live):
            return                            # all of it was guesses that turned out wrong
        t0 = time.perf_counter()
        x = net.unpack(buf, (sum(s[1] for s in segs), self.m.cfg.wide))
        if not all(live):
            x = torch.cat([a for a, ok in zip(x.split([s[1] for s in segs]), live) if ok])
            segs = [s for s, ok in zip(segs, live) if ok]
        try:
            x = self._forward(x, [(p, n) for p, n, _, _ in segs], None, lambda: all(s[2] < self.gens[s[0] // self.ctx] for s in segs))
        except experts.Unwanted:
            for p, n, _, _ in segs:           # only half of it was written
                self.m.tags[p:p + n] = -1
            return
        self.busy += time.perf_counter() - t0
        out, r = [], 0
        for p, n, gen, k in segs:
            self.m.tags[p:p + n] = gen
            self.log[p:p + n] = x[r:r + n]
            self.logtag[p:p + n] = gen
            out.append(x[r + n - k:r + n])
            r += n
        self.next.send(dict(msg, segs=segs), torch.cat(out) if self.last else x)
        for tg in self.targets:
            for p, n, _, _ in segs:
                i = p // self.ctx
                tg["want"][i], tg["upto"][i] = p + n, min(tg["upto"][i], p)
        self._pump()

    # ---- mirroring: a background stream that yields to everything else
    def _pump_due(self):
        return any(u < w for t in self.targets for u, w in zip(t["upto"], t["want"]))

    def _pump(self):
        for tg in self.targets:
            per = (tg["hi"] - tg["lo"]) * 4 * self.m.cfg.kvh * self.m.cfg.hd
            for _ in range(8):
                due = [i for i in range(self.lanes) if tg["upto"][i] < tg["want"][i]]
                if not due or tg["link"].backlog > 2 * BITE:
                    break
                i = min(due, key=lambda i: tg["want"][i] - tg["upto"][i])       # almost safe first
                p = tg["upto"][i]
                n = min(max(1, BITE // per), tg["want"][i] - p)
                kv = self.m.peek(range(tg["lo"], tg["hi"]), p, n)
                tg["link"].send(dict(t="mirror", key=tg["key"], p=p, n=n,
                                     tags=self.m.tags[p:p + n].tolist()), kv)
                tg["upto"][i] = p + n

    def _warm(self, lo, hi):
        """Read inherited layers once so the system keeps them in spare RAM.
        Costs nothing: the cache is given back whenever a program needs it."""
        def go():
            try:
                for i in range(lo, hi):
                    with Weights(layer_file(self.path, i)) as f:
                        for k in f.meta:
                            f.get(k)
            except OSError:
                pass
        threading.Thread(target=go, daemon=True).start()

    # ---- topology changes
    def do_rest(self, msg, buf):
        """No layers for us at the moment. We may still keep copies for others."""
        if self.m.w or self.m.kv:
            self._unmirror()
            self.m.drop(set(self.m.w) | set(self.m.kv))
        self.m.lo = self.m.hi = 0
        self.epoch, self.mirrors = -1, {}

    def do_mirror_in(self, msg, buf):
        now = msg["key"].split("-")[0]
        if now[0] == "e":                     # copies from before the last change are of no use
            self.mirrors = {k: m for k, m in self.mirrors.items() if k[0] != "e" or k.split("-")[0] == now}
        self.mirrors[msg["key"]] = Mirror(os.path.join(self.tmp, msg["key"]),
                                          range(msg["lo"], msg["hi"]), self.m.cfg, self.size)
        self.ack(msg["key"])
        self._warm(msg["lo"], msg["hi"])

    def _unmirror(self):
        for t in self.targets:
            t["link"].close()
        self.targets = []

    def do_mirror_out(self, msg, buf):
        """Start (or replace) the streams that leave this device."""
        if not msg.get("add"):
            self._unmirror()
        for t in msg["targets"]:
            link = self._route(t["to"])
            if not isinstance(link, Relay):   # its own connection, so bulk data
                try:                          # never queues in front of tokens
                    link = self._bulk(t["to"], t["addr"])
                except (OSError, KeyError, net.BadKey):
                    link = Relay(self, t["to"])
            self.targets.append(dict(key=t["key"], lo=t["lo"], hi=t["hi"], link=link,
                                     upto=[i * self.ctx for i in range(self.lanes)],
                                     want=[i * self.ctx + msg["n"].get(str(i), 0) for i in range(self.lanes)]))

    def do_preload(self, msg, buf):
        self.m.load(range(msg["lo"], msg["hi"]))
        self.ack("preload")

    def _commit(self, msg):
        """(first place, tags) of what the leader counts on, for each lane."""
        return {int(i): (int(i) * self.ctx, tags_of(c)) for i, c in msg["commit"].items()}

    def do_adopt(self, msg, buf):
        """Take over layers [lo, hi). Replies with how much of each lane the mirror gave."""
        t0 = time.perf_counter()
        lo, hi = msg["lo"], msg["hi"]
        self.epoch = msg.get("epoch", self.epoch)     # from idle to work: what the copy lacks is worked out next
        self.m.load(range(lo, hi))
        t1 = time.perf_counter()
        self.m.ensure_kv(range(lo, hi))
        have, m = {}, self.mirrors.get(msg["key"])
        for i, (at, commit) in self._commit(msg).items():
            have[i] = 0
            if m is not None and m.layers == list(range(lo, hi)):
                have[i] = n = valid_prefix(m.tags[at:], commit)
                for j, l in enumerate(m.layers):
                    self.m.kv[l][:, :, at:at + n] = m.t[j, :, :, at:at + n]
        self.ack("adopt", have=have, load=t1 - t0, copy=time.perf_counter() - t1)

    def do_replay(self, msg, buf):
        """Recompute KV of layers [lo, hi) for places [p, end) of one lane, then hand the
        result to the next device in msg["then"]. Input: the wire, or our log."""
        if msg["epoch"] != self.epoch:
            return                            # a recovery that was itself interrupted
        p, end = msg["p"], msg["end"]
        x = self.log[p:end] if buf is None else net.unpack(buf, (end - p, self.m.cfg.wide))
        ys, s, at, gen = [], 0, p // self.ctx * self.ctx, self.gen
        while s < end - p:                    # cut where reading always cuts
            n = block(p - at + s, msg["asked"] - at, 128)
            try:
                ys.append(self._forward(x[s:s + n], p + s, range(msg["lo"], msg["hi"]), lambda: self.gen > gen))
            except experts.Unwanted:          # the leader began this repair again
                self.m.tags[p:end] = -1
                return
            s += n
        if msg["then"]:
            nx, rest = msg["then"][0], msg["then"][1:]
            self._route(nx["to"]).send(dict(msg, lo=nx["lo"], hi=nx["hi"], then=rest), torch.cat(ys))
        self.ack("replay")

    def do_config(self, msg, buf):
        """Enter a new epoch with a new range and neighbour."""
        self._unmirror()                      # may cover layers we are about to drop
        old, new = set(self.m.w) | set(self.m.kv), set(range(msg["lo"], msg["hi"]))
        self.m.drop(old - new)
        self.m.load(sorted(new))
        self.m.settle()
        self.m.lo, self.m.hi = msg["lo"], msg["hi"]
        self.epoch, self.gen, self.gens = msg["epoch"], msg["gen"], [max(g, msg["gen"]) for g in self.gens]
        for at, commit in self._commit(msg).values():
            self.m.tags[at:at + len(commit)] = commit
        if not msg["keep_log"]:
            self.logtag[:] = -1
        self.next, self.last = self._route(msg["next"]), msg["next"] == 0
        self.mirrors = {}
        self.ack("config", direct=not isinstance(self.next, Relay))

    def do_logstat(self, msg, buf):
        """Is our activation log intact from place p on, for each lane that needs it?"""
        out = {}
        for i, (at, c) in self._commit(msg).items():
            p = msg["p"][str(i)]
            out[i] = bool((self.logtag[at + p:at + len(c)] == c[p:]).all())
        self.ack("logstat", ok=out)

    def do_hash(self, msg, buf):
        """Fingerprint this device's KV, layer by layer, for n places from at on."""
        import hashlib
        self.ack("hash", h={i: hashlib.sha1(net.pack(self.m.kv[i][:, :, msg["at"]:msg["at"] + msg["n"]])).hexdigest()
                            for i in range(self.m.lo, self.m.hi)})


_speed = None


def speed():
    """Weights processed per second for a 4-token chunk, measured once."""
    global _speed
    if _speed is None:
        from . import q4
        q4.warmup(torch.get_num_threads())
        m, x = q4.Q4(torch.randint(0, 255, (8192, 1024), dtype=torch.uint8), torch.rand(8192, 64)), torch.randn(4, 2048)
        ts = []
        for _ in range(8):
            t = time.perf_counter()
            m.multiply(x)
            ts.append(time.perf_counter() - t)
        _speed = 8192 * 2048 / sorted(ts)[3]
    return _speed


PARENT = os.getppid()


def orphaned():
    """The program that started this helper has gone, so the whole device counts
    as gone."""
    return os.getppid() != PARENT if os.name == "posix" else not psutil.pid_exists(PARENT)


def serve(me, find, say=print):
    """Stay in the cluster; after sleep or a dropped network, connect again.
    find() returns whoever leads now, or None."""
    told = False
    speed()

    def watch():
        while not orphaned():
            time.sleep(1)
        os._exit(0)
    threading.Thread(target=watch, daemon=True).start()
    while True:
        s = Session(me, say)
        try:
            cand = find()
            if cand and s.connect(cand):
                say(f"Connected to {cand['name']}.")
                told = False
                s.run()
                if s.final:
                    return
        except net.BadKey:
            pass                              # the console explains this to the person
        except OSError:
            pass
        finally:
            s.close()
        if not told:
            say("Waiting for the main device... (Ctrl+C stops)")
            told = True
        time.sleep(1)
