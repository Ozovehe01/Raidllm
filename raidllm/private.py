"""Private conversations: only their owner can read what is stored.

Every person has one secret key, kept on their own computer. Anyone in the group can
seal something for that person (X25519, HKDF, ChaCha20-Poly1305, a fresh key each
time), but only the secret key opens it. So the other computers can keep backup
copies, and whoever leads can file an answer, without anyone being able to read them.

What this does not hide: the computer that leads sees the words of the question it is
answering, and the computers that compute see numbers from which much of a text can be
worked out. They keep it in memory only, but someone who changes the program could
read along. See "Private conversations" in the README.
"""
import base64, hashlib, hmac, json, os, secrets, zlib
from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey, X25519PublicKey
from cryptography.hazmat.primitives.ciphers.aead import ChaCha20Poly1305
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

BLOCK = 256                                   # sizes are rounded up, so a length says little


def _kdf(secret, info, salt=None):
    return HKDF(hashes.SHA256(), 32, salt=salt, info=b"raidllm " + info).derive(secret)


def _pack(obj):
    b = zlib.compress(json.dumps(obj, ensure_ascii=False).encode())
    return len(b).to_bytes(4, "big") + b + bytes(-(len(b) + 4) % BLOCK)


def _unpack(b):
    return json.loads(zlib.decompress(b[4:4 + int.from_bytes(b[:4], "big")]))


def lock(key, obj, about):
    """Seal with a key both sides have. about: what it belongs to; it cannot be moved elsewhere."""
    nonce = secrets.token_bytes(12)
    return base64.b64encode(nonce + ChaCha20Poly1305(key).encrypt(nonce, _pack(obj), about.encode())).decode()


def unlock(key, box, about):
    """What was sealed, or None if it is not for this key or was changed."""
    try:
        b = base64.b64decode(box)
        return _unpack(ChaCha20Poly1305(key).decrypt(b[:12], b[12:], about.encode()))
    except (InvalidTag, ValueError, TypeError, zlib.error):
        return None


def seal(owner, obj, about):
    """Seal for the person with this public key."""
    once = X25519PrivateKey.generate()
    mine, theirs = once.public_key().public_bytes_raw(), bytes.fromhex(owner)
    k = _kdf(once.exchange(X25519PublicKey.from_public_bytes(theirs)), b"seal", mine + theirs)
    return base64.b64encode(mine).decode() + "." + lock(k, obj, about)


def is_owner(x):
    return isinstance(x, str) and len(x) == 64 and all(c in "0123456789abcdef" for c in x)


class Person:
    """The secret keys of whoever uses this computer. The first is used for new
    conversations; the others still open old ones."""

    def __init__(self, load=lambda: None, save=lambda d: None):
        self.save, d = save, load()
        self.keys = [bytes.fromhex(k) for k in (d or {}).get("keys", [])]
        if not self.keys:
            self.keys = [secrets.token_bytes(32)]
            self._store()
        self._names()

    def _store(self):
        self.save(dict(keys=[k.hex() for k in self.keys]))

    def _names(self):
        self.by = {X25519PrivateKey.from_private_bytes(k).public_key().public_bytes_raw().hex(): k for k in self.keys}
        self.id = next(iter(self.by))

    def open(self, owner, box, about):
        """What was sealed for this person, or None."""
        k, (head, _, rest) = self.by.get(owner), box.partition(".")
        if not k:
            return None
        try:
            theirs = base64.b64decode(head)
            s = X25519PrivateKey.from_private_bytes(k).exchange(X25519PublicKey.from_public_bytes(theirs))
        except ValueError:
            return None
        return unlock(_kdf(s, b"seal", theirs + bytes.fromhex(owner)), rest, about)

    def live(self, owner, cid, nid):
        """The key for the words of one answer while it is being written."""
        return _kdf(self.by[owner], f"live {cid} {nid}".encode())

    def last(self, owner, cid):
        """Showing this secret deletes the conversation; only the owner knows it."""
        return _kdf(self.by[owner], f"delete {cid}".encode()).hex()

    # ---- the key on paper
    def words(self):
        b = self.keys[0]
        s = base64.b32encode(b + hashlib.sha256(b).digest()[:3]).decode()
        return " ".join(s[i:i + 4] for i in range(0, len(s), 4))

    def add(self, words):
        """Use the key from another computer. Returns False if it was mistyped."""
        try:
            b = base64.b32decode("".join(c for c in str(words).upper().replace("0", "O").replace("1", "I").replace("8", "B") if c.isalnum()))
        except ValueError:
            return False
        if len(b) != 35 or not hmac.compare_digest(hashlib.sha256(b[:32]).digest()[:3], b[32:]):
            return False
        self.keys = [b[:32]] + [k for k in self.keys if k != b[:32]]
        self._store()
        self._names()
        return True


def commit(last):
    return hashlib.sha256(last.encode()).hexdigest()
