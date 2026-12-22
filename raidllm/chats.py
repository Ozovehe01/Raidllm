"""Every conversation, kept on every paired computer.

A conversation is a tree: editing a question or asking for another answer adds a
branch, and nothing is overwritten. Two copies that grew apart while a network was
split can therefore always be merged: take all messages from both, and for each
message the version that got further. The order of merging does not matter.

A private conversation has an owner. Its messages are kept and sent around sealed;
self.d holds only that form, and "look" opens it where the owner's key is. Whoever
leads gets the few messages it needs on loan, in memory, for one answer.
"""
import hashlib, json, os, re, threading, time
from . import private

ID = re.compile(r"[a-z0-9]{6,40}")
RANK = dict(queued=0, busy=1, stopped=2, failed=2, done=3)
META = ("title", "pin", "gone", "leaf", "text")
NODE = ("id", "parent", "role", "text", "files", "at", "state", "why", "v", "model", "ids", "seed", "taste", "think",
        "marks", "stats", "odds", "since", "keep", "crew")
OUTSIDE = ("id", "at", "state", "v", "n")     # of a sealed message, what everyone can see; n: how often it was saved


def _order(n):
    if "box" in n:
        return (n.get("v", 0), RANK.get(n.get("state"), 3), n.get("n", 0), n["box"])
    return (n.get("v", 0), RANK.get(n.get("state"), 3), len(n.get("text", "")), json.dumps(n, sort_keys=True))


def _ok(c):
    """Is this a well-formed piece of a conversation? It may come from the network."""
    good = lambda x: isinstance(x, str) and ID.fullmatch(x)
    if not isinstance(c, dict) or not good(c.get("id")):
        return False
    rev, nodes, sealed = c.get("rev", [0, ""]), c.get("nodes", {}), "owner" in c
    if sealed and not (private.is_owner(c["owner"]) and private.is_owner(c.get("lock")) and isinstance(c.get("box", ""), str)
                       and not any(k in c for k in ("title", "leaf", "text", "pin"))
                       and (not c.get("gone") or isinstance(c["gone"], str) and private.commit(c["gone"]) == c["lock"])):
        return False
    if not (isinstance(rev, list) and len(rev) == 2 and isinstance(rev[0], int) and isinstance(rev[1], str)):
        return False
    return isinstance(nodes, dict) and all(
        good(k) and isinstance(n, dict) and n.get("id") == k
        and (isinstance(n.get("box"), str) and isinstance(n.get("n"), int) and not set(n) - {*OUTSIDE, "box"} if sealed else
             "box" not in n and n.get("role") in ("user", "assistant") and isinstance(n.get("text"), str)
             and (n.get("parent") is None or good(n["parent"])))
        and isinstance(n.get("at"), (int, float)) and isinstance(n.get("v", 0), int) and n.get("state") in RANK
        and isinstance(n.get("files") or [], list) and isinstance(n.get("ids") or [], list)
        for k, n in nodes.items())


class Chats:
    """folder: where to keep them, or None for memory only. uid: this device.
    person: whose private conversations can be opened here."""

    def __init__(self, folder, uid, person=None):
        self.folder, self.uid, self.lock, self.d = folder, uid, threading.RLock(), {}
        self.person, self.loan, self.seen = person or private.Person(), {}, {}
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
            whose = {k: patch[k] for k in ("owner", "lock") if k in patch}
            if not new and any(self.d[patch["id"]].get(k) != whose.get(k) for k in ("owner", "lock")):
                return None                   # nobody can take over or open up a conversation
            c = self.d.setdefault(patch["id"], dict(id=patch["id"], rev=[0, ""], made=patch.get("made", 0), nodes={}, **whose))
            out = dict(id=c["id"], made=c["made"], rev=c["rev"], nodes={}, **whose)
            news, was = new, c.get("gone")
            if patch.get("made") and (not c["made"] or patch["made"] < c["made"]):
                c["made"] = out["made"] = patch["made"]
                news = True
            if patch.get("rev", [0, ""]) > c["rev"]:
                c["rev"] = out["rev"] = list(patch["rev"])
                for k in (*META, "box"):
                    c.pop(k, None)
                    if patch.get(k) is not None:
                        c[k] = out[k] = patch[k]
                news = True
            if was or patch.get("gone"):      # deleted is for good, whatever another copy did meanwhile
                for k in (*META, "box"):
                    c.pop(k, None)
                    out.pop(k, None)
                news |= not was
                c["gone"], c["nodes"] = was or patch["gone"], {}
            else:
                for k, n in (patch.get("nodes") or {}).items():
                    old = c["nodes"].get(k)
                    if old is None or _order(n) > _order(old):
                        c["nodes"][k] = out["nodes"][k] = {a: n[a] for a in ((*OUTSIDE, "box") if whose else NODE) if a in n}
                        news = True
            if not news:
                return None
            for k in (*META, "box"):          # a patch always carries the state it belongs to
                if c.get(k) is not None:
                    out[k] = c[k]
            if save:
                self._save(c)
        self.on_change(out)
        return out

    def set(self, id, **meta):
        """Change the title, pin, shown branch and so on."""
        with self.lock:
            c = self.look(id) or {}
            now = {k: c.get(k) for k in META}
            now.update(meta)
            head = dict(id=id, made=c.get("made") or time.time(), rev=[c.get("rev", [0, ""])[0] + 1, self.uid], nodes={})
            if "owner" not in c:
                return self.merge(dict(now, **head))
            who = c["owner"]
            if who not in self.person.by:
                return None
            head.update(owner=who, lock=c["lock"])
            if now.pop("gone"):
                return self.merge(dict(head, gone=self.person.last(who, id)))
            return self.merge(dict(head, box=private.seal(who, now, f"{id} about {head['rev'][0]} {self.uid}")))

    def begin(self, id):
        """Make an empty private conversation of the person at this computer."""
        with self.lock:
            if id not in self.d:
                who = self.person.id
                self.merge(dict(id=id, made=time.time(), rev=[0, ""], nodes={}, owner=who, lock=private.commit(self.person.last(who, id))))

    def put(self, id, node, save=True):
        """Add a message, or a later state of it."""
        with self.lock:
            c = self.d.get(id) or {}
            if "owner" not in c:
                return self.merge(dict(id=id, rev=[0, ""], nodes={node["id"]: node}, **({} if c else dict(made=time.time()))), save)
            node = {a: node[a] for a in NODE if a in node}
            out = dict({k: node[k] for k in OUTSIDE if k in node}, n=(c["nodes"].get(node["id"]) or {}).get("n", 0) + 1)
            out["box"] = private.seal(c["owner"], node, self._about(id, out))
            if id in self.loan:
                self.loan[id][node["id"]] = node
            return self.merge(dict(id=id, rev=[0, ""], nodes={node["id"]: out}, owner=c["owner"], lock=c["lock"]), save)

    # ---- private ones
    @staticmethod
    def _about(cid, n):
        return f"{cid} {n['id']} {n.get('v', 0)} {n['state']} {n['n']}"

    def mine(self, id):
        """May the person at this computer read it?"""
        return "owner" not in (c := self.d.get(id) or {}) or c["owner"] in self.person.by

    def lend(self, id, nodes):
        """Leading: the messages needed for one answer, from the owner. In memory only."""
        with self.lock:
            self.loan.setdefault(id, {}).update({n["id"]: n for n in nodes})

    def forget(self, id=None):
        """Drop what was lent."""
        with self.lock:
            self.loan = {k: v for k, v in self.loan.items() if id and k != id}

    def look(self, id):
        """The conversation as its owner sees it; or what was lent of it; or None."""
        with self.lock:
            c = self.d.get(id)
            if not c or "owner" not in c:
                return c
            who, out = c["owner"], {k: c[k] for k in ("id", "made", "rev", "owner", "lock", "gone") if k in c}
            if who not in self.person.by:
                return dict(out, nodes=dict(self.loan[id])) if id in self.loan else dict(out, nodes={}) if c.get("gone") else None
            old, now = self.seen.get(id) or {}, {}

            def read(box, about):
                now[box] = old[box] if box in old else self.person.open(who, box, about)
                return now[box]
            if c.get("box"):
                out.update({k: v for k, v in (read(c["box"], f"{id} about {c['rev'][0]} {c['rev'][1]}") or {}).items()
                            if k in META and v is not None})
            out["nodes"] = {}
            for k, n in c["nodes"].items():
                x = read(n["box"], self._about(id, n))
                if x and x.get("id") == k:    # else: damaged or forged
                    out["nodes"][k] = x
            self.seen[id] = now
            return out

    def shown(self, patch):
        """A patch as a page here may see it, or None."""
        if "owner" not in patch:
            return patch
        if not self.mine(patch["id"]):
            return None
        c = self.look(patch["id"])
        out = {k: v for k, v in c.items() if k != "lock"}
        return dict(out, nodes={k: n for k, n in c["nodes"].items() if k in patch["nodes"]})

    # ---- reading
    def node(self, id, nid):
        n = ((self.look(id) or {}).get("nodes") or {}).get(nid)
        return dict(n) if n else None

    def path(self, id, nid):
        """Messages from the first one to nid."""
        out, nodes = [], (self.look(id) or {}).get("nodes") or {}
        while nid in nodes and len(out) <= len(nodes):
            out.append(nodes[nid])
            nid = nodes[nid]["parent"]
        return out[::-1]

    def full(self, id):
        """For a page here."""
        with self.lock:
            c = self.look(id) if self.mine(id) else None
            return json.loads(json.dumps({k: v for k, v in c.items() if k != "lock"})) if c else None

    def _all(self):
        return [self.look(k) for k in list(self.d) if self.mine(k)]

    def list(self):
        """Titles only, for the side bar."""
        with self.lock:
            return [dict({k: c[k] for k in ("id", "made", "title", "pin", "leaf", "owner") if c.get(k) is not None},
                         used=max([n["at"] for n in c["nodes"].values()], default=c["made"]))
                    for c in self._all() if not c.get("gone") and not c["id"].startswith("settings")]

    def search(self, words):
        """Conversations with all the words, each with a line around the first hit."""
        words, out = [w for w in words.lower().split() if w], []
        with self.lock:
            for c in self._all():
                if c.get("gone") or c["id"].startswith("settings") or not words:
                    continue
                texts = [c.get("title") or ""] + [n["text"] for n in c["nodes"].values()]
                low = "\n".join(texts).lower()
                if all(w in low for w in words):
                    hit = next((t for t in texts[1:] if words[0] in t.lower()), "")
                    i = max(hit.lower().find(words[0]) - 30, 0)
                    out.append(dict(id=c["id"], line=" ".join(hit[i:i + 120].split())))
        return out

    def waiting(self, *states, owned=False):
        """Answers that still have to be made, oldest first. owned: private ones of the
        person here, instead of the shared ones."""
        with self.lock:
            return [(c["id"], n["id"]) for _, _, c, n in sorted(
                ((n["at"], n["id"], c, n) for c in self.d.values() if ("owner" in c) == owned and self.mine(c["id"])
                 for n in c["nodes"].values() if n["state"] in states), key=lambda x: x[:2])]

    @property
    def rules(self):
        """Where this person's instructions are kept."""
        return "settings" + self.person.id[:16]

    # ---- keeping copies equal
    def digest(self):
        with self.lock:
            return {k: hashlib.sha256(json.dumps(c, sort_keys=True).encode()).hexdigest()[:16]
                    for k, c in self.d.items()}

    def raw(self, id):
        """As it is kept and sent around."""
        with self.lock:
            c = self.d.get(id)
            return json.loads(json.dumps(c)) if c else None

    def differing(self, digest):
        """Our version of everything the owner of this digest has differently or not at all."""
        mine = self.digest()
        return [self.raw(k) for k, h in mine.items() if digest.get(k) != h]
