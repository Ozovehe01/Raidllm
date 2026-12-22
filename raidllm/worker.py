"""One device: holds layers [lo, hi), computes, and protects its neighbours.

It only ever needs to reach the head. Devices also try to connect to each other
directly, because that is faster; where a firewall refuses, frames are relayed
through the head instead.

Protection has two parts, like a database:
  * activation log - what this device sent downstream, kept in RAM
  * KV mirror      - a neighbour's KV, streamed here in the background and kept
                     on disk, for exactly the layers this device would adopt
"""
import hashlib, os, queue, re, secrets, shutil, sys, tempfile, threading, time
import psutil, torch
from . import fetch, net
from .model import Config, Slice, Weights, best_dtype, is_q4, layer_file, valid_prefix, DT

RUN = secrets.token_hex(8)   # tells a reconnect apart from a second copy
BITE = 256 << 10            # mirror frames stay small so they never block a token


class Mirror:
    def __init__(self, path, layers, cfg, ctx):
        self.layers, self.path = list(layers), path
        shape = (len(self.layers), 2, cfg.kvh, ctx, cfg.hd)
        n = 1
        for s in shape:
            n *= s
        self.t = torch.from_file(path, shared=True, size=n, dtype=DT).view(shape)
        try:
            os.unlink(path)   # space is reclaimed when the mapping goes away
        except OSError:
            pass              # Windows: removed with the session folder
        self.tags = torch.full((ctx,), -1, dtype=torch.int32)

    def write(self, p, n, tags, buf):
        s = self.t.shape
        self.t[:, :, :, p:p + n] = net.unpack(buf, (s[0], 2, s[2], n, s[4]))
        self.tags[p:p + n] = torch.tensor(tags, dtype=torch.int32)


class Relay:
    """Same send() as a connection, but goes through the head."""

    def __init__(self, head, pid):
        self.head, self.pid = head, pid

    @property
    def backlog(self):
        return self.head.backlog

    @property
    def sent(self):
        return 0

    def send(self, msg, payload=None):
        self.head.send(dict(t="relay", to=self.pid, m=msg), payload)

    def close(self):
        pass


def peer_id(pid):
    return f"{pid:032x}"


def stored():
    """Bytes of each model already on this device."""
    root, out = os.path.join(fetch.HOME, "models"), {}
    for m in os.listdir(root) if os.path.isdir(root) else ():
        if m in fetch.CATALOG:
            out[m] = sum(e.stat().st_size for e in os.scandir(os.path.join(root, m)) if e.name.startswith("layer-"))
    return out


def usable(ram):
    """What this device can give without slowing its owner down much."""
    return max(0, ram * 0.75 - 6e8)


def free_ram():
    fake = os.environ.get("RAIDLLM_RAM_GB")   # tests pretend to be small devices
    return float(fake) * 1e9 if fake else psutil.virtual_memory().available


class Session:
    """Everything between connecting to a cluster and losing it."""

    def __init__(self, addr, id, key, say=print):
        self.say = say
        self.inbox, self.done = queue.Queue(), threading.Event()
        self.epoch, self.gen, self.next, self.m, self.mid = -1, 0, None, None, 0
        self.targets, self.mirrors, self.peers, self.keys, self.pid = [], {}, {}, {}, None
        self.busy, self.out, self.final = 0.0, None, None
        os.makedirs(os.path.join(fetch.HOME, "tmp"), exist_ok=True)
        self.tmp = tempfile.mkdtemp(dir=os.path.join(fetch.HOME, "tmp"))
        self.lis = net.Listener(lambda i: self.keys.get(i), self.on_msg)
        try:
            self.head = net.dial(addr, id, key, self.on_msg, lambda c: self.stop()).start()
        except BaseException:
            self.lis.close()
            shutil.rmtree(self.tmp, ignore_errors=True)
            raise
        self.head.send(dict(t="hello", port=self.lis.port, ram=free_ram(), threads=torch.get_num_threads(),
                            disk=shutil.disk_usage(fetch.HOME).free, rate=speed(), run=RUN,
                            stored=stored()))

    def stop(self):
        self.done.set()
        self.inbox.put((None, None))

    def close(self):
        self.stop()
        self.lis.close()
        self.head.close()
        for c in self.peers.values():
            if c:
                c.close()
        for t in self.targets:
            t["link"].close()
        if self.out:
            self.out.close()
        self.mirrors = {}
        shutil.rmtree(self.tmp, ignore_errors=True)

    # ---- network threads: only what must not wait for compute
    def on_msg(self, conn, msg, buf):
        t = msg["t"]
        if t == "ping":                       # answered even while computing:
            self.head.send(dict(t="pong"))    # busy is not the same as dead
        elif t == "cancel":
            self.gen = max(self.gen, msg["gen"])
        elif t == "mirror":
            m = self.mirrors.get(msg["key"])
            if m is not None:
                m.write(msg["p"], msg["n"], msg["tags"], buf)
                self.head.send(dict(t="prog", key=msg["key"], upto=msg["p"] + msg["n"]))
        elif conn is self.head and t == "peers":
            self._peers({int(k): v for k, v in msg["peers"].items()})
        elif conn is self.head and t == "welcome":
            self.pid = msg["id"]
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
        for p in [p for p in self.peers if p not in now]:
            c = self.peers.pop(p)
            if c:
                c.close()
        for p, v in now.items():
            if p not in self.peers:
                self.peers[p] = None
                threading.Thread(target=self._meet, args=(p, v["addr"]), daemon=True).start()

    def _dial(self, pid, addr, on_close=None):
        return net.dial(addr, peer_id(self.pid), self.keys[peer_id(pid)], self.on_msg, on_close, 2.0).start()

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
        return c if c and not c.closed else Relay(self.head, pid)

    # ---- receiving a model, piece by piece, from the head
    def do_model(self, msg, buf):
        self.mid, self.model, self.ctx = msg["mid"], msg["model"], msg["ctx"]
        for t in self.targets:
            t["link"].close()
        if self.out:
            self.out.close()
        self.targets, self.mirrors, self.m, self.epoch, self.out = [], {}, None, -1, None
        ok = re.fullmatch(r"[a-z0-9][a-z0-9.-]*", self.model) and all(
            re.fullmatch(r"config\.json|layer-\d{3}\.safetensors", f) for f in msg["files"])
        if not ok:
            raise ValueError("unexpected file names")
        self.path, self.files = fetch.folder(self.model), msg["files"]
        os.makedirs(self.path, exist_ok=True)

        def have(f):
            p = os.path.join(self.path, f)
            return os.path.exists(p) and os.path.getsize(p) == self.files[f][0]
        todo = [f for f in self.files if not have(f)]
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

    def _ask(self):
        nxt = next(self.plan, None)
        if nxt:
            self.head.send(dict(t="want", mid=self.mid, file=nxt[0], off=nxt[1], n=nxt[2],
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
        if sys.stdout.isatty():
            fetch.bar("Receiving the model", self.got, self.need, self.t0)
        if msg["off"] + len(buf) >= self.files[f][0]:
            self.out.close()
            self.out = None
            if self.hash.hexdigest() != self.files[f][1]:
                os.remove(p + ".part")
                self.say("The model arrived damaged. Reconnecting to try again.")
                return self.stop()
            os.replace(p + ".part", p)
        if self.got >= self.need:
            self.do_bench(dict(mid=self.mid), None)
        else:
            self._ask()

    def do_bench(self, msg, buf):
        self.say("\nMeasuring this device...")
        dt, sec = best_dtype(self.path)
        cfg = Config(self.path)
        size = os.path.getsize(layer_file(self.path, 0)) * (2 if dt != DT and not is_q4(self.path) else 1)
        per = size + 2 * cfg.kvh * cfg.hd * self.ctx * (2 if dt == DT else 4)
        cap = int(min(cfg.L, usable(free_ram()) // per))
        self.m = Slice(self.path, 0, 0, self.ctx, dt)
        self.log = torch.zeros(self.ctx, cfg.d, dtype=DT)
        self.logtag = torch.full((self.ctx,), -1, dtype=torch.int32)
        self.head.send(dict(t="ready", mid=self.mid, ms=sec * 1000, cap=cap))
        self.say(f"Ready. Room for {cap} of {cfg.L} layers.")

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
            if self.m is None and msg["t"] not in ("model", "file"):
                continue                      # left over from the previous model
            getattr(self, "do_" + msg["t"])(msg, buf)

    def ack(self, tag, **kw):
        self.head.send(dict(t="ack", tag=tag, **kw))

    def do_fwd(self, msg, buf):
        if msg["epoch"] != self.epoch or msg["gen"] < self.gen:
            return                            # old topology, or a cancelled guess
        p, n = msg["p"], msg["n"]
        t0 = time.perf_counter()
        x = self.m.forward(net.unpack(buf, (n, self.m.cfg.d)), p)
        self.busy += time.perf_counter() - t0
        self.m.tags[p:p + n] = msg["gen"]
        self.log[p:p + n] = x
        self.logtag[p:p + n] = msg["gen"]
        self.next.send(msg, x)
        for tg in self.targets:
            tg["want"], tg["upto"] = p + n, min(tg["upto"], p)
        self._pump()

    # ---- mirroring: a background stream that yields to everything else
    def _pump_due(self):
        return any(t["upto"] < t["want"] for t in self.targets)

    def _pump(self):
        for tg in self.targets:
            per = (tg["hi"] - tg["lo"]) * 4 * self.m.cfg.kvh * self.m.cfg.hd
            for _ in range(8):
                p, n = tg["upto"], min(max(1, BITE // per), tg["want"] - tg["upto"])
                if n <= 0 or tg["link"].backlog > 2 * BITE:
                    break
                kv = torch.stack([self.m.kv[i][:, :, p:p + n] for i in range(tg["lo"], tg["hi"])])
                tg["link"].send(dict(t="mirror", key=tg["key"], p=p, n=n,
                                     tags=self.m.tags[p:p + n].tolist()), kv)
                tg["upto"] = p + n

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
    def do_mirror_in(self, msg, buf):
        self.mirrors[msg["key"]] = Mirror(os.path.join(self.tmp, msg["key"]),
                                          range(msg["lo"], msg["hi"]), self.m.cfg, self.ctx)
        self.ack(msg["key"])
        self._warm(msg["lo"], msg["hi"])

    def do_mirror_out(self, msg, buf):
        """Start (or replace) the streams that leave this device."""
        if not msg.get("add"):
            for t in self.targets:
                t["link"].close()
            self.targets = []
        for t in msg["targets"]:
            link = self._route(t["to"])
            if not isinstance(link, Relay):   # its own connection, so bulk data
                try:                          # never queues in front of tokens
                    link = self._dial(t["to"], t["addr"])
                except (OSError, KeyError, net.BadKey):
                    link = Relay(self.head, t["to"])
            self.targets.append(dict(key=t["key"], lo=t["lo"], hi=t["hi"], upto=0, want=msg["n"], link=link))

    def do_preload(self, msg, buf):
        self.m.load(range(msg["lo"], msg["hi"]))
        self.ack("preload")

    def do_adopt(self, msg, buf):
        """Take over layers [lo, hi). Replies with how much KV the mirror gave."""
        t0 = time.perf_counter()
        lo, hi = msg["lo"], msg["hi"]
        commit = torch.tensor(msg["commit"], dtype=torch.int32)
        self.m.load(range(lo, hi))
        t1 = time.perf_counter()
        self.m.ensure_kv(range(lo, hi))
        have, m = 0, self.mirrors.get(msg["key"])
        if m is not None and m.layers == list(range(lo, hi)):
            have = valid_prefix(m.tags, commit)
            for j, i in enumerate(m.layers):
                self.m.kv[i][:, :, :have] = m.t[j, :, :, :have].to(self.m.dt)
        self.ack("adopt", have=have, load=t1 - t0, copy=time.perf_counter() - t1)

    def do_replay(self, msg, buf):
        """Recompute KV of layers [lo, hi) for positions [p, end), then hand the
        result to the next device in msg["then"]. Input: the wire, or our log."""
        if msg["epoch"] != self.epoch:
            return                            # a recovery that was itself interrupted
        p, end = msg["p"], msg["end"]
        x = self.log[p:end] if buf is None else net.unpack(buf, (end - p, self.m.cfg.d))
        ys = [self.m.forward(x[s:s + 128], p + s, range(msg["lo"], msg["hi"]))
              for s in range(0, end - p, 128)]
        if msg["then"]:
            nx, rest = msg["then"][0], msg["then"][1:]
            self._route(nx["to"]).send(dict(t="replay", epoch=msg["epoch"], p=p, end=end, lo=nx["lo"],
                                            hi=nx["hi"], then=rest), torch.cat(ys))
        self.ack("replay")

    def do_config(self, msg, buf):
        """Enter a new epoch with a new range and neighbour."""
        old, new = set(self.m.w) | set(self.m.kv), set(range(msg["lo"], msg["hi"]))
        self.m.drop(old - new)
        self.m.load(sorted(new))
        self.m.lo, self.m.hi = msg["lo"], msg["hi"]
        self.epoch, self.gen = msg["epoch"], msg["gen"]
        n = len(msg["commit"])
        if n:
            self.m.tags[:n] = torch.tensor(msg["commit"], dtype=torch.int32)
        if not msg["keep_log"]:
            self.logtag[:] = -1
        self.next = self._route(msg["next"])
        self.mirrors = {}
        self.ack("config", direct=not isinstance(self.next, Relay))

    def do_logstat(self, msg, buf):
        """Is our activation log intact for positions [p, end)?"""
        c = torch.tensor(msg["commit"], dtype=torch.int32)
        self.ack("logstat", ok=bool((self.logtag[msg["p"]:len(c)] == c[msg["p"]:]).all()))

    def do_hash(self, msg, buf):
        """Fingerprint this device's KV, layer by layer, for positions [0, n)."""
        import hashlib
        self.ack("hash", h={i: hashlib.sha1(net.pack(self.m.kv[i][:, :, :msg["n"]])).hexdigest()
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


def serve(find, id, key, main, once=False, say=print):
    """Stay in the cluster; after sleep or a dropped network, connect again.
    find() returns the main device's address and whether it is surely the right
    one, or None."""
    told, was = False, False
    speed()
    while True:
        s = None
        try:
            addr, sure = find() or (None, False)
            if addr:
                s = Session(addr, id, key, say)
                say(f"Connected to {main} again." if was else f"Connected to {main}.")
                told, was = False, True
                s.run()
                if s.final:
                    raise SystemExit(s.final)
        except net.BadKey:
            if sure:                          # otherwise the address now belongs to someone else
                raise SystemExit(f"{main} no longer recognises this device. To pair again, run: raidllm join --pair")
        except OSError:
            pass
        finally:
            if s:
                s.close()
        if once:
            return
        if not told:
            say(f"Waiting for {main}... (press Ctrl+C to stop)")
            told = True
        time.sleep(2)
