"""The conversations of the person at this computer. They are kept here and nowhere else.

A conversation is a tree: editing a question or asking for another answer adds a
branch, and nothing is overwritten.
"""
import json, os, re, secrets, threading, time

from .disk import swap

ID = re.compile(r"[a-z0-9]{6,40}")
RANK = dict(queued=0, busy=1, stopped=2, failed=2, done=3)
META = ("title", "pin", "leaf", "text", "salt")
NODE = ("id", "parent", "role", "text", "files", "at", "state", "why", "v", "model", "ids", "seed", "taste", "think",
        "marks", "stats", "odds", "since", "keep", "crew")
RULES = "settings"                            # the person's instructions are kept like a conversation


def _order(n):
    """Which of two states of one message got further. v counts how often it was asked for."""
    return n.get("v", 0), RANK.get(n.get("state"), 3), len(n.get("ids") or []), len(n.get("text", ""))


def ok(n):
    """Is this a well-formed message? Answers come from another computer."""
    good = lambda x: isinstance(x, str) and ID.fullmatch(x)
    return isinstance(n, dict) and good(n.get("id")) and n.get("role") in ("user", "assistant") \
        and isinstance(n.get("text"), str) and (n.get("parent") is None or good(n["parent"])) \
        and isinstance(n.get("at"), (int, float)) and isinstance(n.get("v", 0), int) and n.get("state") in RANK \
        and all(isinstance(n.get(k) or [], list) for k in ("files", "ids", "odds", "marks", "crew"))


class Chats:
    """folder: where to keep them, or None for memory only."""

    def __init__(self, folder):
        self.folder, self.lock, self.d = folder, threading.RLock(), {}
        self.on_change = lambda patch: None
        if folder:
            os.makedirs(folder, mode=0o700, exist_ok=True)
            for f in os.listdir(folder):
                try:
                    with open(os.path.join(folder, f), encoding="utf-8") as h:
                        c = json.load(h)
                    if f == c["id"] + ".json" and ID.fullmatch(c["id"]) and all(ok(n) for n in c["nodes"].values()):
                        self.d[c["id"]] = c
                except (OSError, ValueError, KeyError, TypeError, AttributeError):
                    pass                      # one damaged file must not hide the others

    def _path(self, id):
        return os.path.join(self.folder, id + ".json")

    def _save(self, c):
        if self.folder:
            p = self._path(c["id"])
            fd = os.open(p + ".part", os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(c, f, ensure_ascii=False)
            swap(p + ".part", p)

    # ---- changing
    def begin(self, id):
        """The conversation, made if it does not exist yet."""
        return self.d.setdefault(id, dict(id=id, made=time.time(), salt=secrets.token_hex(16), nodes={}))

    def set(self, id, **meta):
        """Change the title, pin, shown branch and so on."""
        with self.lock:
            c = self.begin(id)
            c.update(meta)
            self._save(c)
            self.on_change({k: v for k, v in c.items() if k not in ("nodes", "salt")})

    def put(self, id, node, save=True):
        """Add a message, or a later state of it. An older state changes nothing."""
        with self.lock:
            c = self.begin(id)
            old = c["nodes"].get(node["id"])
            if old and _order(old) > _order(node):
                return False
            c["nodes"][node["id"]] = {a: node[a] for a in NODE if a in node}
            if save:
                self._save(c)
            self.on_change(dict({k: v for k, v in c.items() if k != "salt"}, nodes={node["id"]: c["nodes"][node["id"]]}))
            return True

    def drop(self, id):
        """Delete for good."""
        with self.lock:
            if self.d.pop(id, None) and self.folder:
                try:
                    os.remove(self._path(id))
                except FileNotFoundError:
                    pass
            self.on_change(dict(id=id, gone=True))

    # ---- reading
    def node(self, id, nid):
        with self.lock:
            n = (self.d.get(id) or dict(nodes={}))["nodes"].get(nid)
            return dict(n) if n else None

    def path(self, id, nid):
        """Messages from the first one to nid."""
        with self.lock:
            out, nodes = [], (self.d.get(id) or dict(nodes={}))["nodes"]
            while nid in nodes and len(out) <= len(nodes):
                out.append(dict(nodes[nid]))
                nid = nodes[nid]["parent"]
            return out[::-1]

    def full(self, id):
        with self.lock:
            c = self.d.get(id)
            return json.loads(json.dumps({k: v for k, v in c.items() if k != "salt"})) if c else None

    def _all(self):
        return [c for c in self.d.values() if c["id"] != RULES]

    def list(self):
        """Titles only, for the side bar."""
        with self.lock:
            return [dict({k: c[k] for k in ("id", "made", "title", "pin", "leaf") if c.get(k) is not None},
                         used=max([n["at"] for n in c["nodes"].values()], default=c["made"])) for c in self._all()]

    def search(self, words):
        """Conversations with all the words, each with a line around the first hit."""
        words, out = [w for w in words.lower().split() if w], []
        with self.lock:
            for c in self._all() if words else ():
                texts = [c.get("title") or ""] + [n["text"] for n in c["nodes"].values()]
                low = "\n".join(texts).lower()
                if all(w in low for w in words):
                    hit = next((t for t in texts[1:] if words[0] in t.lower()), "")
                    i = max(hit.lower().find(words[0]) - 30, 0)
                    out.append(dict(id=c["id"], line=" ".join(hit[i:i + 120].split())))
        return out

    def waiting(self, *states):
        """Answers that still have to be made, oldest first."""
        with self.lock:
            return [x[2:] for x in sorted((n["at"], n["id"], c["id"], n["id"]) for c in self.d.values()
                                          for n in c["nodes"].values() if n["state"] in states)]
