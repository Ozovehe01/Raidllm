"""Every conversation, kept on every paired computer.

A conversation is a tree: editing a question or asking for another answer adds a
branch, and nothing is overwritten. Two copies that grew apart while a network was
split can therefore always be merged: take all messages from both, and for each
message the version that got further. The order of merging does not matter.
"""
import hashlib, json, os, re, threading, time

ID = re.compile(r"[a-z0-9]{6,40}")
RANK = dict(queued=0, busy=1, stopped=2, failed=2, done=3)
META = ("title", "pin", "gone", "leaf", "text")
NODE = ("id", "parent", "role", "text", "files", "at", "state", "why", "v", "model", "ids", "seed", "taste", "think",
        "marks", "stats", "odds", "since", "keep", "crew")


def _order(n):
    return (n.get("v", 0), RANK.get(n.get("state"), 3), len(n.get("text", "")), json.dumps(n, sort_keys=True))


def _ok(c):
    """Is this a well-formed piece of a conversation? It may come from the network."""
    good = lambda x: isinstance(x, str) and ID.fullmatch(x)
    if not isinstance(c, dict) or not good(c.get("id")):
        return False
    rev, nodes = c.get("rev", [0, ""]), c.get("nodes", {})
    if not (isinstance(rev, list) and len(rev) == 2 and isinstance(rev[0], int) and isinstance(rev[1], str)):
        return False
    return isinstance(nodes, dict) and all(
        good(k) and isinstance(n, dict) and n.get("id") == k and n.get("role") in ("user", "assistant")
        and isinstance(n.get("text"), str) and (n.get("parent") is None or good(n["parent"]))
        and isinstance(n.get("at"), (int, float)) and isinstance(n.get("v", 0), int) and n.get("state") in RANK
        and isinstance(n.get("files") or [], list) and isinstance(n.get("ids") or [], list)
        for k, n in nodes.items())


class Chats:
    """folder: where to keep them, or None for memory only. uid: this device."""

    def __init__(self, folder, uid):
        self.folder, self.uid, self.lock, self.d = folder, uid, threading.RLock(), {}
        self.on_change = lambda patch: None
        if folder:
            os.makedirs(folder, mode=0o700, exist_ok=True)
            for f in os.listdir(folder):
                try:
                    with open(os.path.join(folder, f), encoding="utf-8") as h:
                        c = json.load(h)
                    if f == c["id"] + ".json" and _ok(c):
                        self.d[c["id"]] = c
                except (OSError, ValueError, KeyError, TypeError):
                    pass                      # one damaged file must not hide the others

    def _save(self, c):
        if self.folder:
            p = os.path.join(self.folder, c["id"] + ".json")
            fd = os.open(p + ".part", os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(c, f, ensure_ascii=False)
            os.replace(p + ".part", p)

    # ---- changing
    def merge(self, patch, save=True):
        """Add what a patch knows and we do not. Returns the news, or None."""
        if not _ok(patch):
            return None
        with self.lock:
            new = patch["id"] not in self.d
            c = self.d.setdefault(patch["id"], dict(id=patch["id"], rev=[0, ""], made=patch.get("made", 0), nodes={}))
            out = dict(id=c["id"], made=c["made"], rev=c["rev"], nodes={})
            news, was = new, c.get("gone")
            if patch.get("made") and (not c["made"] or patch["made"] < c["made"]):
                c["made"] = out["made"] = patch["made"]
                news = True
            if patch.get("rev", [0, ""]) > c["rev"]:
                c["rev"] = out["rev"] = list(patch["rev"])
                for k in META:
                    c.pop(k, None)
                    if patch.get(k) is not None:
                        c[k] = out[k] = patch[k]
                news = True
            if was or patch.get("gone"):      # deleted is for good, whatever another copy did meanwhile
                for k in META:
                    c.pop(k, None)
                    out.pop(k, None)
                news |= not was
                c["gone"], c["nodes"] = True, {}
            else:
                for k, n in (patch.get("nodes") or {}).items():
                    old = c["nodes"].get(k)
                    if old is None or _order(n) > _order(old):
                        c["nodes"][k] = out["nodes"][k] = {a: n[a] for a in NODE if a in n}
                        news = True
            if not news:
                return None
            for k in META:                    # a patch always carries the state it belongs to
                if c.get(k) is not None:
                    out[k] = c[k]
            if save:
                self._save(c)
        self.on_change(out)
        return out

    def set(self, id, **meta):
        """Change the title, pin, shown branch and so on."""
        with self.lock:
            c = self.d.get(id) or {}
            now = {k: c.get(k) for k in META}
            now.update(meta)
            return self.merge(dict(now, id=id, made=c.get("made") or time.time(),
                                   rev=[c.get("rev", [0, ""])[0] + 1, self.uid], nodes={}))

    def put(self, id, node, save=True):
        return self.merge(dict(id=id, rev=[0, ""], nodes={node["id"]: node}), save)

    # ---- reading
    def node(self, id, nid):
        with self.lock:
            n = self.d.get(id, {}).get("nodes", {}).get(nid)
            return dict(n) if n else None

    def path(self, id, nid):
        """Messages from the first one to nid."""
        out, nodes = [], self.d.get(id, {}).get("nodes", {})
        while nid in nodes and len(out) <= len(nodes):
            out.append(nodes[nid])
            nid = nodes[nid]["parent"]
        return out[::-1]

    def full(self, id):
        with self.lock:
            c = self.d.get(id)
            return json.loads(json.dumps(c)) if c else None

    def list(self):
        """Titles only, for the side bar."""
        with self.lock:
            return [dict({k: c[k] for k in ("id", "made", "title", "pin", "leaf") if c.get(k) is not None},
                         used=max([n["at"] for n in c["nodes"].values()], default=c["made"]))
                    for c in self.d.values() if not c.get("gone") and c["id"] != "settings"]

    def search(self, words):
        """Conversations with all the words, each with a line around the first hit."""
        words, out = [w for w in words.lower().split() if w], []
        with self.lock:
            for c in self.d.values():
                if c.get("gone") or c["id"] == "settings" or not words:
                    continue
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
            return [(c["id"], n["id"]) for _, c, n in sorted(
                ((n["at"], c, n) for c in self.d.values() for n in c["nodes"].values() if n["state"] in states),
                key=lambda x: x[0])]

    # ---- keeping copies equal
    def digest(self):
        with self.lock:
            return {k: hashlib.sha256(json.dumps(c, sort_keys=True).encode()).hexdigest()[:16]
                    for k, c in self.d.items()}

    def differing(self, digest):
        """Our version of everything the owner of this digest has differently or not at all."""
        mine = self.digest()
        return [self.full(k) for k, h in mine.items() if digest.get(k) != h]
