"""Finding the main device, pairing with a 6-digit code, and remembering devices.

A 6-digit code is easy to guess, so it is never used as a key. It goes through
SPAKE2, an established protocol in which each attempt tests exactly one guess
and an eavesdropper learns nothing to try offline. Wrong attempts slow further
ones down and change the code, and a person still has to approve the device.
Paired devices then share a long random key and never need the code again.
"""
import hashlib, json, os, secrets, socket, struct, sys, threading, time
from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import ChaCha20Poly1305
from spake2 import SPAKE2_A, SPAKE2_B
from spake2.spake2 import SPAKEError
from .disk import swap
from .fetch import HOME
from .net import PAIR, _exact
from .succession import strength

ASK = b"RAIDLLM-WHERE-3"


class WrongCode(Exception):
    pass


class Refused(Exception):
    pass


# ---- what each device remembers
def _path(name):
    return os.path.join(HOME, name)


def load(name, default):
    try:
        with open(_path(name)) as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def save(name, data):
    os.makedirs(HOME, exist_ok=True)
    fd = os.open(_path(name) + ".part", os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)   # only this user
    with os.fdopen(fd, "w") as f:
        json.dump(data, f, indent=1)
    swap(_path(name) + ".part", _path(name))


class Trusted:
    """The main device's list of paired devices."""

    def __init__(self):
        self.lock = threading.Lock()
        self.d = load("trusted.json", None) or dict(cluster=secrets.token_hex(8), devices={})
        self._save()

    def _save(self):                          # one-time devices are never written down
        save("trusted.json", dict(self.d, devices={i: v for i, v in self.d["devices"].items() if not v.get("once")}))

    def add(self, name, once=False):
        with self.lock:
            taken = {v["name"] for v in self.d["devices"].values()}
            base, n = name, 2
            while name in taken:
                name, n = f"{base}-{n}", n + 1
            id, key = secrets.token_hex(16), secrets.token_hex(32)
            self.d["devices"][id] = dict(name=name, key=key, since=int(time.time()), **({"once": True} if once else {}))
            self._save()
            return id, key, name

    def remove(self, name):
        with self.lock:
            ids = [i for i, v in self.d["devices"].items() if v["name"].lower() == name.lower()]
            for i in ids:
                del self.d["devices"][i]
            self._save()
            return ids

    def key(self, id):
        v = self.d["devices"].get(id)
        return bytes.fromhex(v["key"]) if v else None

    def names(self):
        return {i: v["name"] for i, v in self.d["devices"].items()}


# ---- the pairing conversation
def _put(s, b):
    s.sendall(struct.pack("<H", len(b)) + b)


def _take(s):
    return bytes(_exact(s, struct.unpack("<H", _exact(s, 2))[0]))


def _keys(shared):
    k = lambda who: ChaCha20Poly1305(hashlib.sha256(who + shared).digest())
    return k(b"join"), k(b"main")


def clean(text, n=40):
    """Names come from other devices; keep them printable and short."""
    return "".join(c for c in str(text) if c.isprintable())[:n].strip() or "device"


class Pairing:
    """Main-device side. approve(name, ip) blocks until a person decides:
    "yes", "once" (forget it when this session ends) or anything else for no."""

    def __init__(self, trusted, cluster_name, approve, on_code):
        self.trusted, self.name, self.approve, self.on_code = trusted, cluster_name, approve, on_code
        self.busy, self.fails, self.next_ok = threading.Lock(), 0, 0.0
        self.renew()

    def renew(self):
        self.code = f"{secrets.randbelow(10 ** 6):06d}"
        self.on_code(self.code)

    def handle(self, s):
        """Runs on the connection's own thread."""
        s.settimeout(10)
        if not self.busy.acquire(timeout=0.5):    # the last one may be a moment from done
            return _put(s, b"busy")
        try:
            wait = self.next_ok - time.monotonic()
            if wait > 0:
                return _put(s, b"wait %d" % (wait + 1))
            _put(s, b"ok")
            pake = SPAKE2_B(self.code.encode(), idA=b"join", idB=self.trusted.d["cluster"].encode())
            _put(s, pake.start())
            _put(s, self.trusted.d["cluster"].encode())
            try:
                rx, tx = _keys(pake.finish(_take(s)))
                name = clean(json.loads(rx.decrypt(bytes(12), _take(s), None))["name"])
            except (InvalidTag, SPAKEError):
                self.fails += 1
                self.next_ok = time.monotonic() + min(60, 2 ** self.fails)
                if self.fails % 3 == 0:
                    self.renew()
                return _put(s, b"no")
            _put(s, b"yes")
            answer = self.approve(name, s.getpeername()[0])
            if answer not in ("yes", "once"):
                return _put(s, tx.encrypt(bytes(12), json.dumps(dict(ok=False)).encode(), None))
            id, key, name = self.trusted.add(name, answer == "once")
            _put(s, tx.encrypt(bytes(12), json.dumps(dict(ok=True, id=id, key=key, name=name, main=self.name, once=answer == "once",
                                                          cluster=self.trusted.d["cluster"])).encode(), None))
            self.fails = 0
            self.renew()                      # every code works once
        finally:
            self.busy.release()


def remember(r):
    known = load("known.json", {})
    known[r["cluster"]] = r
    save("known.json", known)


def pair(addr, code, name, waiting=lambda: None):
    """Joining side. Returns what to remember about this cluster."""
    code = "".join(c for c in code if c.isdigit())
    with socket.create_connection((addr[0], int(addr[1])), timeout=5) as s:
        s.settimeout(10)
        s.sendall(PAIR)
        hello = _take(s)
        if hello != b"ok":
            raise OSError("another device is pairing right now" if hello == b"busy" else
                          f"too many wrong codes; try again in {hello.split()[1].decode()} seconds")
        theirs, cluster = _take(s), _take(s)
        pake = SPAKE2_A(code.encode(), idA=b"join", idB=cluster)
        _put(s, pake.start())
        try:
            tx, rx = _keys(pake.finish(theirs))
        except SPAKEError:
            raise WrongCode from None
        _put(s, tx.encrypt(bytes(12), json.dumps(dict(name=clean(name))).encode(), None))
        if _take(s) != b"yes":
            raise WrongCode
        waiting()
        s.settimeout(300)                     # a person is deciding
        try:
            r = json.loads(rx.decrypt(bytes(12), _take(s), None))
        except InvalidTag:
            raise WrongCode from None
    if not r["ok"]:
        raise Refused
    if r["cluster"].encode() != cluster:
        raise WrongCode
    r = dict(r, addr=[addr[0], int(addr[1])])
    if not r["once"]:
        remember(r)
    return r


# ---- finding each other. Answers are only hints: the keys decide who is real.
def announce(port, udp_port, info):
    """info() describes the leader. Answer 'is there a main device here?' on the local network."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    # one that sleeps on this computer must not keep another from being found
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT if sys.platform == "darwin" else socket.SO_REUSEADDR, 1)
    s.bind(("0.0.0.0", udp_port))

    def run():
        while True:
            try:
                b, who = s.recvfrom(64)
                if b == ASK:
                    s.sendto(json.dumps(dict(info(), port=port)).encode(), who)
            except OSError:
                if s.fileno() < 0:
                    return
    threading.Thread(target=run, daemon=True).start()
    return s


def look(udp_port, seconds=1.5, cluster=None, every=False):
    """Ask the local network. Returns who leads each cluster, or with every=True
    also rivals that a split network left behind."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
    s.settimeout(0.2)
    found, end, again = {}, time.monotonic() + seconds, 0.0
    try:
        while time.monotonic() < end:
            if time.monotonic() > again:
                again = time.monotonic() + 0.5
                for to in ("255.255.255.255", "127.0.0.1"):
                    try:
                        s.sendto(ASK, (to, udp_port))
                    except OSError:
                        pass
            try:
                b, who = s.recvfrom(1024)
                r = json.loads(b)
                key = (str(r["cluster"])[:32], str(r["uid"])[:32])
                if key not in found or found[key]["addr"][0].startswith("127."):
                    found[key] = dict(name=clean(r["name"]), cluster=key[0], uid=key[1], addr=[who[0], int(r["port"])],
                                      term=int(r["term"]), machines=int(r["machines"]), steady=bool(r["steady"]))
                    if cluster == key[0]:     # leave rivals a moment to answer too
                        end = min(end, time.monotonic() + 0.4)
            except (OSError, ValueError, KeyError, TypeError):
                pass
    finally:
        s.close()
    out = [f for f in found.values() if cluster in (None, f["cluster"])]
    if every:
        return out
    best = {}
    for f in out:
        if f["cluster"] not in best or strength(f) > strength(best[f["cluster"]]):
            best[f["cluster"]] = f
    return list(best.values())
