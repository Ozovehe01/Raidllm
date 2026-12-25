"""Letting any device lead, so that even the main one can leave.

Leading is a role, not a machine. While one device leads, every other one keeps a
live copy of the little that makes it special: the conversation as tokens, who
holds which layers, and the files for the first and last step of the model. When
the leader goes silent, everyone walks the same list in the same order, so they
agree on the next one without voting.

Trust: a device must be sure that whoever claims to lead was introduced by the
main device it paired with. For devices F and C the key is HMAC(F's key, C). F
works it out alone; C is told it by the main device, and learns nothing about
F's own key.

If a network splits, both halves may carry on. When they meet again the one with
more devices wins; then the original main device if it never stopped; then the
latest to take over.
"""
import hashlib, hmac, os, threading, time
from . import fetch, net
from .disk import swap


def cid(uid):
    """The name a device uses towards a stand-in leader."""
    return hashlib.sha256(b"crown" + uid.encode()).hexdigest()[:32]


def between(key, uid):
    return hmac.new(key, b"crown" + uid.encode(), hashlib.sha256).digest()


def strength(info):
    return (int(info.get("machines", 1)), bool(info.get("steady")), int(info.get("term", 1)))


class Me:
    """This device's identity in one cluster. uid: its paired id, or the cluster's
    own id on the original main device."""

    def __init__(self, uid, id, key, cluster, given=None, order=(), main=None):
        self.uid, self.id, self.key, self.cluster = uid, id, key, cluster
        self.given = {k: bytes.fromhex(v) for k, v in (given or {}).items()}
        self.order, self.main, self.term = list(order), main, 0
        self.vault = None                     # the list of paired devices, on the original main device

    def dump(self):
        return dict(uid=self.uid, id=self.id, key=self.key.hex(), cluster=self.cluster, order=self.order,
                    main=self.main, given={k: v.hex() for k, v in self.given.items()})

    @classmethod
    def load(cls, d):
        return cls(**dict(d, key=bytes.fromhex(d["key"])))

    def creds(self, uid):
        if uid == self.cluster:
            return self.id, self.key
        if self.vault and self.vault.key(uid):
            return cid(self.uid), between(self.vault.key(uid), self.uid)
        return cid(self.uid), self.given.get(uid) or between(self.key, uid)

    def trusts(self, uid):
        """May this device lead us? Only the main one, or one that it named."""
        return uid == self.cluster or uid in [c["uid"] for c in self.order] or bool(self.vault and self.vault.key(uid))

    def learn(self, msg):
        """The current line of succession, from whoever leads."""
        for c in msg["order"]:
            if "key" in c:
                self.given[c["uid"]] = bytes.fromhex(c.pop("key"))
        self.main, self.term = msg["leader"], msg["term"]
        self.order = msg["order"] + ([self.main] if self.main["uid"] != self.cluster else [])


class Door:
    """The one port others connect to, whoever leads. Answers 'not me' until this
    device does."""

    def __init__(self, uid, name, cluster, port=0, trusted=None, local=None, pairing=None, on_bad=None):
        self.cluster = cluster
        self.uid, self.name, self.trusted, self.local = uid, name, trusted, local
        self.head, self.table = None, {}
        self.lis = net.Listener(self._key, self._msg, self._closed, port, on_bad=on_bad, pairing=pairing)
        self.port = self.lis.port

    def _key(self, id):
        if self.local and id == self.local[0]:
            return bytes.fromhex(self.local[1])
        if id in self.table:
            return bytes.fromhex(self.table[id]["key"])
        return self.trusted.key(id) if self.trusted else None

    def who(self, id):
        """(uid, name) behind a connection, or None if it was removed meanwhile."""
        if self.local and id == self.local[0]:
            return self.uid, "This device"
        if id in self.table:
            uid = self.table[id]["uid"]
            return uid, "This device" if uid == self.uid else self.table[id]["name"]
        name = self.trusted.names().get(id) if self.trusted else None
        return (id, name) if name else None

    def key_for(self, uid):
        """Between the original main device and a stand-in."""
        return between(self.trusted.key(uid), self.uid)

    def table_for(self, uid):
        """What device uid needs to recognise everyone else, should it ever lead."""
        out = {cid(i): dict(uid=i, name=n, key=between(self.trusted.key(i), uid).hex())
               for i, n in self.trusted.names().items()}
        out[cid(self.uid)] = dict(uid=self.uid, name=self.name, key=self.key_for(uid).hex())
        return out

    def _msg(self, conn, msg, buf):
        if self.head:
            self.head._on_msg(conn, msg, buf)
        elif msg["t"] == "hello":
            conn.send(dict(t="notyet"))
            threading.Timer(1, conn.close).start()

    def _closed(self, conn):
        if self.head:
            self.head._on_close(conn)

    def close(self):
        self.lis.close()


def knock(me, cand, hello, on_msg, on_close, timeout=0.8):
    """Try to follow cand. Returns a connection, "notyet", or None."""
    answer, got = [], threading.Event()

    def first(conn, msg, buf):
        if not answer:
            answer.append(msg["t"])
            if msg["t"] == "welcome":
                on_msg(conn, msg, buf)
            got.set()
        elif answer[0] == "welcome":
            on_msg(conn, msg, buf)

    def closed(conn):
        if answer and answer[0] == "welcome":
            on_close(conn)
        got.set()
    try:
        c = net.dial(cand["addr"], *me.creds(cand["uid"]), first, closed, timeout).start()
    except OSError:
        return None
    c.send(hello)
    got.wait(timeout + 1)
    if answer and answer[0] == "welcome":
        return c
    c.close()
    return "notyet" if answer else None


def seek(me, hello, on_msg, on_close, silent=False, to=None, lead=False, stop=lambda: False, limit=20):
    """Find who leads now, everyone in the same order. Returns a connection, or
    "me" if that is this device (only when lead is allowed), or None."""
    end, patience = time.monotonic() + limit, 0
    while time.monotonic() < end and not stop():
        if to:
            line = [to]
        else:                                 # a frozen leader still accepts calls, so ask it last
            line = [c for c in me.order if c["uid"] != me.main["uid"]]
            line = line + [me.main] if silent else [me.main] + line
        for c in line:
            if lead and c["uid"] == me.uid:
                return "me"
            try:
                r = knock(me, c, hello(), on_msg, on_close)
            except net.BadKey:
                r = None
            if r == "notyet":
                patience += 1
                if patience < 40:
                    break                     # it has not noticed yet; do not jump the queue
            elif r:
                r.cand = c
                return r
        time.sleep(0.1)
    return None


class Watchdog:
    """Calls on_silence when the leader has been quiet for too long."""

    def __init__(self, on_silence, limit=2.5):
        self.heard, self.gap, self.on_silence, self.limit, self.last = None, 0.0, on_silence, limit, None
        threading.Thread(target=self._run, daemon=True).start()

    def hear(self):
        now = time.monotonic()
        if self.heard:
            self.gap = max(now - self.heard, self.gap * 0.995)
        self.heard = now

    def rest(self):
        self.heard, self.gap = None, 0.0

    def _run(self):
        last = time.monotonic()
        while True:
            time.sleep(0.1)
            now = time.monotonic()
            if now - last > 1.5 and self.heard:       # this device was asleep, not the leader
                self.heard = now
            last = now
            if self.heard and now - self.heard > min(max(self.limit, 3 * self.gap), 4 * self.limit):
                self.last = self.heard
                self.rest()
                self.on_silence()


def spare(model, ctx, size, held):
    """Memory that would be left if this device led on top of the layers it holds.
    size: places for words in all conversations together."""
    from .worker import free_ram
    m, free = fetch.CATALOG[model], free_ram()
    if os.environ.get("RAIDLLM_RAM_GB"):      # a pretended size does not shrink by itself
        free -= held * fetch.layer_ram(m, size)
    return free - fetch.head_ram(m, ctx)


class Standby:
    """Follows the leader, ready to replace it."""

    def __init__(self, me, door, run, say=print):
        self.me, self.door, self.say, self.run = me, door, say, run
        self.conn, self.rep, self.job, self.able = None, None, None, False
        self.end, self.to, self.silent, self.left = None, None, False, False
        self.lock, self.dog = threading.Lock(), Watchdog(self._silence)
        self.on_page = lambda conn, msg: None

    def hello(self):
        return dict(t="hello", role="standby", port=self.door.port, run=self.run)

    def follow(self, cand):
        """Start following. False if cand does not lead or cannot be reached."""
        c = knock(self.me, cand, self.hello(), self._msg, self._closed, 3)
        return c not in (None, "notyet")

    def _silence(self):
        self.silent = True
        if self.conn:
            self.conn.close()

    def _closed(self, conn):
        if conn is self.conn:
            self.left = True

    def next(self, stop=lambda: False):
        """The leader is gone. Returns "me", "followed", or None."""
        self.dog.rest()
        self.left = False
        r = seek(self.me, self.hello, self._msg, self._closed, self.silent, self.to,
                 self.able and bool(self.rep), stop)
        self.silent, self.to = False, None
        return r if r in ("me", None) else "followed"

    def _msg(self, conn, msg, buf):
        t = msg["t"]
        self.dog.hear()
        if t == "welcome":
            self.conn, self.rep = conn, None
            self.on_page(conn, msg)
        elif t in ("page", "yours", "live", "answer"):
            self.on_page(conn, msg)
        elif t == "ping":
            conn.send(dict(t="pong"))
        elif t == "table":
            self.door.table = msg["table"]
        elif t == "line":
            self.me.learn(msg)
        elif t == "state":
            self._state(msg)
        elif t == "note":
            self.say(msg["text"])
        elif t == "handover":
            self.to = msg["to"]
            conn.close()
        elif t == "bye":
            self.end = msg
            conn.close()
        elif t == "model":
            self.able, self.rep = False, None
            self.job = dict(msg, todo=[], at=0, out=None)
            for model, files in self._sets(msg):
                if not fetch.safe(model, files):
                    return conn.close()
                os.makedirs(fetch.folder(model), exist_ok=True)
                for f, (size, digest) in files.items():
                    p = os.path.join(fetch.folder(model), f)
                    mine = model != msg["model"] or f in fetch.LEADS       # layers: the helper fetches them
                    if mine and not (os.path.exists(p) and os.path.getsize(p) == size):
                        self.job["todo"].append((model, f, size, digest))
            self._ask(conn)
        elif t == "resize" and self.job:
            self.job["lanes"] = msg["lanes"]
        elif t == "file":
            self._file(conn, msg, buf)

    @staticmethod
    def _sets(j):
        """The model, and the one that guesses, if there is one."""
        return [(m, f) for m, f in ((j["model"], j["files"]), (j["guesser"], j["gfiles"])) if m]

    def _ask(self, conn):
        j = self.job
        if j["todo"]:
            model, f, size, _ = j["todo"][0]
            conn.send(dict(t="want", mid=j["mid"], model=model, file=f, off=j["at"], n=min(1 << 20, size - j["at"])))
        else:
            threading.Thread(target=self._finish, args=(conn, j), daemon=True).start()

    def _file(self, conn, msg, buf):
        j = self.job
        if not j or msg["mid"] != j["mid"] or not j["todo"]:
            return
        model, f, size, digest = j["todo"][0]
        p = os.path.join(fetch.folder(model), f)
        if j["at"] == 0:
            j["out"], j["hash"] = open(p + ".part", "wb"), hashlib.sha256()
        j["out"].write(buf)
        j["hash"].update(buf)
        j["at"] += len(buf)
        if j["at"] >= size:
            j["out"].close()
            j["at"] = 0
            if j["hash"].hexdigest() == digest:
                swap(p + ".part", p)
                j["todo"].pop(0)
        self._ask(conn)

    def _finish(self, conn, j):
        """Wait for the helper's part, then warm the files a takeover will need."""
        sets = self._sets(j)
        while not all(os.path.exists(os.path.join(fetch.folder(m), f)) for m, fs in sets for f in fetch.must(fs)):
            time.sleep(0.3)
            if j is not self.job or conn.closed:
                return
        for m, fs in sets:
            fetch.save_manifest(m, fs)
        for m, fs in sets:
            for f in fs:
                if m == j["guesser"] or f in fetch.LEADS:
                    with open(os.path.join(fetch.folder(m), f), "rb") as h:
                        while h.read(8 << 20):
                            pass
        # Offer to lead only while leading fits in memory. It must stay wrong for a
        # moment before we change our mind, so that loading does not make us flip.
        wrong, told = 0, False
        while j is self.job and not conn.closed:
            held = sum(x["hi"] - x["lo"] for x in (self.rep or {}).get("layout", ()) if x["uid"] == self.me.uid)
            room = spare(j["model"], j["ctx"], j["ctx"] * j["lanes"], held)
            fits = room > (0 if self.able else 3e8)
            wrong = wrong + 1 if fits != self.able else 0
            if wrong >= (3 if told else 1):
                self.able, wrong = fits, 0
                conn.send(dict(t="able", mid=j["mid"], ok=fits))
            if not self.able and not told:
                self.say("This computer helps, but has too little free memory to take over.")
            told = True
            time.sleep(0.5)

    def _state(self, msg):
        if "layout" in msg:
            self.rep = {k: msg[k] for k in ("layout", "epoch", "mid", "model", "ctx", "count", "nid")}
            self.rep["lanes"] = {}
        r = self.rep
        if r is None:
            return
        for i, (j, tags, prints, asked) in msg["lanes"].items():
            C = r["lanes"].get(int(i), ([],))[0]
            C[j:] = [g for g, n in tags for _ in range(n)]
            r["lanes"][int(i)] = C, prints, asked
        r.update(term=msg["term"], gen=msg["gen"], many=msg["many"], leader=msg["leader"])
