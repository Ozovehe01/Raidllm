"""Encrypted two-way connections between devices.

Every connection starts with an X25519 key exchange mixed with a random key that
only those two devices share, so nobody else can connect or read anything. After
that each frame is sealed with ChaCha20-Poly1305 and a counter nonce.

RAIDLLM_LAT_MS / RAIDLLM_MBPS add an emulated delay and bandwidth for tests.
The sender applies them, so no clock is ever compared between devices.
"""
import json, os, queue, secrets, socket, struct, threading, time
import torch
from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey, X25519PublicKey
from cryptography.hazmat.primitives.ciphers.aead import ChaCha20Poly1305
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

MAGIC, PAIR = b"RAIDLLM3", b"RAIDPAIR"
HDR = struct.Struct("<IQ")
MAX_HEAD, MAX_BODY = 8 << 20, 256 << 20
LAT = float(os.environ.get("RAIDLLM_LAT_MS", 0)) / 1000
BW = float(os.environ.get("RAIDLLM_MBPS", 0)) * 1e6 / 8


class BadKey(Exception):
    """The other side does not hold the same key."""


def pack(t):
    """Tensor to bytes; activations and KV always travel as bfloat16."""
    return t.detach().to("cpu", torch.bfloat16).contiguous().view(torch.uint8).numpy().tobytes()


def unpack(buf, shape):
    return torch.frombuffer(buf, dtype=torch.bfloat16).view(*shape)


def _exact(s, n):
    b = bytearray(n)
    v, got = memoryview(b), 0
    while got < n:
        r = s.recv_into(v[got:])
        if not r:
            raise ConnectionError("closed")
        got += r
    return b


def _handshake(s, client, id=None, key=None, lookup=None, wait=5):
    """The dialling side names itself; the other side looks up the shared key."""
    s.settimeout(wait)
    me = X25519PrivateKey.generate()
    mine = me.public_key().public_bytes_raw()
    if client:
        s.sendall(MAGIC + bytes.fromhex(id) + mine)
        theirs = bytes(_exact(s, 32))
        th = bytes.fromhex(id) + mine + theirs
    else:
        id = bytes(_exact(s, 16)).hex()
        key = lookup(id) or secrets.token_bytes(32)     # unknown devices fail the proof below
        theirs = bytes(_exact(s, 32))
        s.sendall(mine)
        th = bytes.fromhex(id) + theirs + mine
    dh = me.exchange(X25519PublicKey.from_public_bytes(theirs))
    k = HKDF(hashes.SHA256(), 64, salt=key, info=MAGIC + th).derive(dh)
    c2s, s2c = ChaCha20Poly1305(k[:32]), ChaCha20Poly1305(k[32:])
    tx, rx = (c2s, s2c) if client else (s2c, c2s)
    zero = bytes(12)                          # nonce 0 is used only for this proof
    try:
        if client:
            rx.decrypt(zero, bytes(_exact(s, 16)), th)
            s.sendall(tx.encrypt(zero, b"", th))
        else:
            s.sendall(tx.encrypt(zero, b"", th))
            rx.decrypt(zero, bytes(_exact(s, 16)), th)
    except InvalidTag:
        raise BadKey from None
    s.settimeout(None)
    return tx, rx, id


class Conn:
    """send() never blocks; on_msg and on_close run on the reader thread."""

    def __init__(self, s, tx, rx, id, on_msg, on_close=None):
        s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.id = id
        self.s, self.tx, self.rx, self.on_msg, self.on_close = s, tx, rx, on_msg, on_close
        self.ip, self.q, self.free_at = s.getpeername()[0], queue.Queue(), 0.0
        self.backlog, self.sent, self.closed = 0, 0, False
        self.lock = threading.Lock()

    def start(self):
        for f in (self._write, self._read):
            threading.Thread(target=f, daemon=True).start()
        return self

    def send(self, msg, payload=None):
        if self.closed:
            return
        body = payload if payload is not None else b""
        if isinstance(body, torch.Tensor):
            body = pack(body)
        with self.lock:
            self.backlog += len(body)
            now = time.monotonic()
            self.free_at = max(now, self.free_at) + (len(body) / BW if BW else 0)
            self.q.put((json.dumps(msg).encode(), body, self.free_at + LAT))

    def _write(self):
        n = 0
        try:
            while not self.closed:
                item = self.q.get()
                if item is None:
                    break
                h, body, due = item
                if LAT or BW:
                    time.sleep(max(0, due - time.monotonic()))
                n += 1
                head = HDR.pack(len(h), len(body))
                self.s.sendall(head + self.tx.encrypt(n.to_bytes(12, "little"), h + body, head))
                self.sent += len(body)
                with self.lock:
                    self.backlog -= len(body)
        except OSError:
            pass
        self.close()

    def _read(self):
        n = 0
        try:
            while True:
                head = bytes(_exact(self.s, HDR.size))
                a, b = HDR.unpack(head)
                if a > MAX_HEAD or b > MAX_BODY:
                    raise ConnectionError("frame too large")
                n += 1
                pt = self.rx.decrypt(n.to_bytes(12, "little"), bytes(_exact(self.s, a + b + 16)), head)
                self.on_msg(self, json.loads(pt[:a]), bytearray(pt[a:]) if b else None)
        except (OSError, InvalidTag, ValueError):
            pass
        self.close()

    def close(self):
        with self.lock:
            if self.closed:
                return
            self.closed = True
        self.q.put(None)
        try:
            self.s.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        self.s.close()
        if self.on_close:
            self.on_close(self)


def dial(addr, id, key, on_msg, on_close=None, timeout=3.0):
    s = socket.create_connection((addr[0], int(addr[1])), timeout=timeout)
    try:
        return Conn(s, *_handshake(s, True, id, key, wait=max(timeout, 0.5)), on_msg, on_close)
    except BaseException:
        s.close()
        raise


class Listener:
    """lookup(id) gives the key shared with that device, or None. pairing(socket)
    handles devices that have no key yet."""

    def __init__(self, lookup, on_msg, on_close=None, port=0, host="0.0.0.0", on_bad=None, pairing=None):
        self.lookup, self.on_msg, self.on_close = lookup, on_msg, on_close
        self.on_bad, self.pairing = on_bad, pairing
        self.l = socket.create_server((host, port))
        self.port = self.l.getsockname()[1]
        self.gate = threading.Semaphore(16)   # strangers cannot pile up handshakes
        threading.Thread(target=self._accept, daemon=True).start()

    def _accept(self):
        while True:
            try:
                s, _ = self.l.accept()
            except OSError:
                return
            if not self.gate.acquire(blocking=False):
                s.close()
                continue
            threading.Thread(target=self._greet, args=(s,), daemon=True).start()

    def _greet(self, s):
        try:
            s.settimeout(5)
            kind = bytes(_exact(s, 8))
            if kind == PAIR and self.pairing:
                self.pairing(s)
                return s.close()
            if kind != MAGIC:
                raise ConnectionError("not raidllm")
            c = Conn(s, *_handshake(s, False, lookup=self.lookup), self.on_msg, self.on_close)
        except BadKey:
            if self.on_bad:
                self.on_bad(s.getpeername()[0])
            s.close()
            return
        except (OSError, ValueError, KeyError, TypeError):
            s.close()
            return
        finally:
            self.gate.release()
        c.start()

    def close(self):
        self.l.close()


def my_ip():
    """This device's address on the local network (sends nothing)."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()
