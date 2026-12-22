"""Conversations on the device that leads: what to answer next, and answering it."""
import secrets, threading, time
from collections import deque
from . import fetch
from .chats import ID

KEEP = 600                                    # seconds
TASTES = dict(exact=0, balanced=0.6, lively=1.0)
CLEAN = str.maketrans({c: None for c in map(chr, [*range(9), 11, 12, *range(14, 32), 127])})


def seen(text):
    """The part of an answer that is not thinking."""
    if text.startswith("<think>"):
        return text.partition("</think>")[2].lstrip("\n")
    return text


class Switch(Exception):
    """The person wants another model."""


class Acts:
    """Changes to conversations that people ask for. For shared ones the leader makes
    them; for private ones the owner's own computer does, because no other one can."""
    FAR = {"send", "again", "branch", "go", "stop", "title", "pin", "drop", "leaf", "model"}

    def __init__(self, chats, model=lambda: None, queue=lambda cid, nid: None, halt=lambda cid, nid: None):
        self.chats, self.model, self._queue, self._halt, self.lock = chats, model, queue, halt, threading.RLock()

    # ---- what people ask for (called on the page's threads)
    def act(self, a, far=False):
        """Returns {} or {"error": why}. far: from the page of another computer."""
        do = a.get("do")
        if do not in self.FAR:
            return dict(error="That only works on the main computer." if far else "Unknown request.")
        for k in ("cid", "uid", "aid", "nid"):
            if k in a and not (isinstance(a[k], str) and ID.fullmatch(a[k]) and not a[k].startswith("settings")):
                return dict(error="That request made no sense.")
        with self.lock:
            return getattr(self, "_" + do)(a) or {}

    def _answer(self, a, parent, nid, **kw):
        taste = a.get("taste") if a.get("taste") in TASTES else "balanced"
        return dict(dict(id=nid, parent=parent, role="assistant", text="", at=time.time(), state="queued", v=0,
                         seed=secrets.randbits(31), taste=taste, think=bool(a.get("think"))), **kw)

    def _send(self, a):
        files = [dict(name=str(f["name"])[:200], text=str(f["text"]).translate(CLEAN)) for f in a.get("files") or []][:20]
        text = str(a.get("text", "")).translate(CLEAN).strip()
        if not text and not files:
            return dict(error="There is nothing to send.")
        parent = a.get("parent")
        if parent is not None and not self.chats.node(a["cid"], parent):
            return dict(error="The message you are answering is gone.")
        if self.chats.node(a["cid"], a["uid"]) or self.chats.node(a["cid"], a["aid"]):
            return {}                         # sent twice
        u = dict(id=a["uid"], parent=parent, role="user", text=text, at=time.time(), state="done", v=0)
        if files:
            u["files"] = files
        old = self.chats.look(a["cid"]) or {}
        if old.get("gone"):
            return dict(error="That conversation was deleted.")
        self.chats.put(a["cid"], u)
        n = self._answer(a, u["id"], a["aid"])
        self.chats.put(a["cid"], n)
        title = old.get("title") or " ".join((text or files[0]["name"]).split())[:80]
        self.chats.set(a["cid"], leaf=n["id"], title=title)
        self._queue(a["cid"], n["id"])

    def _again(self, a):
        old = self.chats.node(a["cid"], a["aid"])
        if not old or old["role"] != "assistant":
            return dict(error="That answer is gone.")
        if self.chats.node(a["cid"], a["nid"]):
            return {}
        self.chats.put(a["cid"], self._answer(a, old["parent"], a["nid"]))
        self.chats.set(a["cid"], leaf=a["nid"])
        self._queue(a["cid"], a["nid"])

    def _branch(self, a):
        """The same answer up to one word, then another word there."""
        old, k = self.chats.node(a["cid"], a["aid"]), int(a["k"])
        if self.chats.node(a["cid"], a["nid"]):
            return {}
        if not old or not 0 <= k < len(old.get("ids") or []) or old.get("model") != self.model():
            return dict(error="This needs the model that wrote the answer.")
        if not any(int(a["token"]) == t for t, *_ in (old.get("odds") or [])[k][1]):
            return dict(error="That word is not one of the choices.")
        if any(o and len(o) < 3 for o in old["odds"]):
            return dict(error="That answer was cut off. Continue it first.")
        ids, odds = old["ids"][:k] + [int(a["token"])], old["odds"][:k + 1]
        p, others, text = odds[k]
        new = next(x for x in others if x[0] == ids[k])
        odds[k] = [new[1], [[old["ids"][k], p, text]] + [x for x in others if x is not new], new[2]]
        self.chats.put(a["cid"], self._answer(a, old["parent"], a["nid"], ids=ids, text="".join(o[2] for o in odds if o),
                                              model=old["model"], odds=odds, since=k, think=old.get("think", False),
                                              taste=old["taste"]))
        self.chats.set(a["cid"], leaf=a["nid"])
        self._queue(a["cid"], a["nid"])

    def _go(self, a):
        """Carry on with an answer that was stopped or cut off."""
        n = self.chats.node(a["cid"], a["aid"])
        if not n or n["state"] not in ("stopped", "failed"):
            return dict(error="That answer is already complete.")
        n.pop("why", None)
        self.chats.put(a["cid"], dict(n, state="queued", v=n["v"] + 1, at=time.time()))
        self._queue(a["cid"], n["id"])

    def _stop(self, a):
        n = self.chats.node(a["cid"], a["aid"])
        if n and n["state"] == "queued":
            self.chats.put(a["cid"], dict(n, state="stopped"))
        self._halt(a["cid"], a["aid"])

    def _title(self, a):
        self.chats.set(a["cid"], title=" ".join(str(a["title"]).translate(CLEAN).split())[:120] or "Untitled")

    def _pin(self, a):
        self.chats.set(a["cid"], pin=bool(a["pin"]))

    def _drop(self, a):
        self._halt(a["cid"], None)
        self.chats.set(a["cid"], gone=True, title=None, leaf=None, pin=None)

    def _leaf(self, a):
        if self.chats.node(a["cid"], a["nid"]):
            self.chats.set(a["cid"], leaf=a["nid"])

    def _settings(self, a):
        self.chats.begin(self.chats.rules)
        self.chats.set(self.chats.rules, text=str(a["text"]).translate(CLEAN)[:4000])

    def _share(self, a):
        """Show a private conversation to everyone in the group: a copy that is not sealed."""
        c = self.chats.look(a["cid"])
        if not c or "owner" not in c or c.get("gone") or a["nid"] in self.chats.d:
            return dict(error="That conversation cannot be shared.")
        if self.chats.waiting("queued", "busy", owned=True) and any(n["state"] in ("queued", "busy") for n in c["nodes"].values()):
            return dict(error="Wait until the answer is finished.")
        for n in c["nodes"].values():
            self.chats.put(a["nid"], n)
        self.chats.set(a["nid"], title=c.get("title"), leaf=c.get("leaf"), pin=c.get("pin"))
        self.chats.set(a["cid"], gone=True)


class Desk(Acts):
    """The private conversations of the person at this computer."""
    FAR = {"send", "again", "branch", "go", "stop", "title", "pin", "drop", "leaf", "settings", "share"}

    def takes(self, a):
        """Is this about a private conversation? A new one is, unless asked otherwise."""
        if a.get("do") == "settings":
            return True
        c = self.chats.d.get(a["cid"]) if isinstance(a.get("cid"), str) else None
        if a.get("do") == "send" and c is None and not a.get("shared") and isinstance(a.get("cid"), str) and ID.fullmatch(a["cid"]):
            return True
        return bool(c and "owner" in c)

    def act(self, a, far=False):
        c = self.chats.d.get(a.get("cid"))
        if c and not self.chats.mine(a["cid"]):
            return dict(error="That conversation belongs to someone else.")
        return super().act(a)

    def _send(self, a):
        if a.get("parent") is None and (str(a.get("text", "")).strip() or a.get("files")):
            self.chats.begin(a["cid"])
        return super()._send(a)

    def job(self, cid, nid):
        """What the leader needs to make one answer."""
        c, path = self.chats.d[cid], self.chats.path(cid, nid)
        slim = [{k: v for k, v in n.items() if k not in ("odds", "marks", "crew", "stats")} for n in path[:-1]] + path[-1:]
        return dict(t="job", cid=cid, nid=nid, nodes=slim, key=self.chats.person.live(c["owner"], cid, nid).hex(),
                    rules=(self.chats.look(self.chats.rules) or {}).get("text") or "")


class Talk(Acts):
    """The leader's side: whose turn it is, and answering."""

    def __init__(self, h, chats, hub, switch=lambda name: None, log=()):
        super().__init__(chats, lambda: getattr(h, "model", None), lambda cid, nid: self.jobs.append((cid, nid)), self._quiet)
        self.h, self.hub, self.switch, self.lent = h, hub, switch, {}
        self.jobs, self.now, self.tok, self.log = deque(), None, None, list(log)
        self.got, self.idle = [], time.monotonic()

    def act(self, a, far=False):
        if a.get("do") != "stop" and "owner" in (self.chats.d.get(str(a.get("cid"))) or {}):
            return dict(error="Only its owner can change that conversation.")
        return super().act(a, far)

    def _quiet(self, cid, nid):
        if self.now and self.now[0] == cid and nid in (None, self.now[1]):
            self.h.halt = True

    def job(self, j):
        """A private question, lent to us for one answer."""
        cid, nid, c = j["cid"], j["nid"], self.chats.d.get(j["cid"])
        with self.lock:
            if not c or "owner" not in c or c.get("gone") or self.now == (cid, nid) or (cid, nid) in self.jobs:
                return
            if not all(isinstance(n, dict) and isinstance(n.get("text"), str) for n in j["nodes"]) or len(bytes.fromhex(j["key"])) != 32:
                return
            self.chats.lend(cid, j["nodes"])
            self.lent[nid] = dict(key=j["key"], rules=str(j.get("rules", ""))[:4000])
            self.jobs.append((cid, nid))

    def _model(self, a):
        if a["name"] not in fetch.CATALOG or fetch.CATALOG[a["name"]].get("hidden"):
            return dict(error="There is no such model.")
        self.switch(a["name"])

    def _spell(self, ids, odds):
        """Add the letters to the word choices, for the page: [p, [[token, p, text], ...], text]."""
        out, part, say = [], [], lambda ts: self.tok.decode(ts, skip_special_tokens=False)
        for t, o in zip(ids, odds):
            part.append(t)                    # a rare character can take several tokens
            text = say(part)
            if text.endswith("\ufffd") and len(part) < 4:
                text = ""
            else:
                part = []
            p, others = o[:2] if o else (None, [])
            out.append([p, [x if len(x) > 2 else [*x, say([x[0]])] for x in others], text])
        return out

    # ---- the text the model gets to see
    def _enc(self, s):
        return self.tok.encode(s, add_special_tokens=False).ids

    def compose(self, cid, nid):
        """Tokens up to where answer nid starts, and the first message included.
        Raises ValueError with a reason if the question alone is too long."""
        h, m, clean = self.h, fetch.CATALOG[self.h.model], lambda s: s.replace("<|", "<\u200b|")
        me, path = self.chats.node(cid, nid), self.chats.path(cid, nid)[:-1]
        extra = self.lent.get(nid, {}).get("rules", "")
        top = self._enc(f"<|im_start|>system\n{clean(extra)}<|im_end|>") if extra.strip() else []
        parts = []
        for i, n in enumerate(path):
            if n["role"] == "user":
                text = "".join(f"File {f['name']}:\n```\n{f['text']}\n```\n\n" for f in n.get("files") or []) + n["text"]
                fix = m["prefix"] if not (me.get("think") and i == len(path) - 1) else ""
                parts.append([n["id"], f"<|im_start|>user\n{clean(text)}<|im_end|>\n<|im_start|>assistant\n{fix}", []])
            elif parts:                       # exactly what was written, so it need not be read again
                same = n.get("ids") and n.get("model") == h.model and not n["text"].startswith("<think>")
                parts[-1][2] = (n["ids"] if same else self._enc(clean(seen(n["text"])))) + [h.eos]
        first = None
        for n in reversed(path):              # keep the start that the last answer had
            if n["role"] == "assistant":
                first = n.get("keep")
                break
        at = next((i for i, p in enumerate(parts) if p[0] == first), 0)
        room = h.ctx - 16 - max(256, h.ctx // 4)

        def build(at):
            out = list(top)
            for _, q, ans in parts[at:]:
                out += self._enc(("\n" if out else "") + q) + ans
            return out
        out = build(at)
        if len(out) > room:                   # forget in big steps: each one means reading again
            while at < len(parts) - 1 and len(out) > 0.6 * room:
                at += 1
                out = build(at)
        if len(out) > h.ctx - 16 - 128:
            raise ValueError(f"This is too long for the model: {len(out)} tokens, and there is room for {h.ctx - 144}.")
        return out, parts[at][0]

    # ---- answering (called on the engine's thread)
    def next(self):
        """The next answer to make, or None."""
        while self.jobs:
            cid, nid = self.jobs.popleft()
            n = self.chats.node(cid, nid)
            if n and n["state"] == "queued":
                return cid, nid
            self.back(cid, nid)
        return None

    def leftovers(self, turn=None):
        """After a change of leader: queue what was waiting. Without a turn the old
        leader is not coming back, so nothing is being answered any more."""
        for cid, nid in self.chats.waiting("queued", "busy"):
            n = self.chats.node(cid, nid)
            if turn and turn.get("nid") == nid:
                continue
            if n["state"] == "queued" and turn is not None:
                self._queue(cid, nid)
            else:
                self.chats.put(cid, dict(n, state="stopped"))

    def mark(self, **m):
        """Remember at which word something happened to the devices."""
        t = self.h.turn
        if self.now and t.get("state") == "busy":
            m["off"] = len(self.shown)
            self.h.turn = dict(t, marks=t.get("marks", []) + [m])

    def run(self, cid, nid, show=lambda s: None, past=None, on_start=lambda: None):
        """Make one answer. past: (prompt, done) when another device started it."""
        h, lent = self.h, self.lent.get(nid)
        if past and h.turn.get("lent"):       # it was lent to the leader that is gone
            lent = self.lent[nid] = dict(key=h.turn["lent"]["key"], rules="")
            self.chats.lend(cid, [h.turn["lent"]["node"]])
        n = self.chats.node(cid, nid)
        if not n:
            return self.back(cid, nid)
        try:
            if past:
                prompt, done = past
                keep = n.get("keep")
            else:
                prompt, keep = self.compose(cid, nid)
                done = list(n.get("ids") or []) if n.get("model") == h.model else self._enc(n["text"])
        except ValueError as e:
            self.chats.put(cid, n := dict(n, state="failed", why=str(e)))
            self.back(cid, nid)
            return n
        n.update(state="busy", model=h.model, keep=keep)
        done = [t for t in done if t != h.eos] if not past else done
        goal, odds = h.ctx - 16 - len(prompt), list(n.get("odds") or [])[:len(done)]
        taste = (TASTES.get(n.get("taste"), 0), n.get("seed", 0))
        if not past:
            h.turn = dict(state="busy", cid=cid, nid=nid, start=len(prompt), marks=n.get("marks") or [])
            if lent:                          # for whoever is next, and only for them
                few = {k: v for k, v in n.items() if k not in ("ids", "odds", "text", "crew")}
                h.turn.update(secret=True, lent=dict(key=lent["key"], node=dict(few, text="")))
        self.got, self.shown, saved = [t for t in done if t != h.eos], "", time.monotonic()
        self.chats.put(cid, n)
        h.halt, self.now = False, (cid, nid)
        crew = [c for c in n.get("crew") or []]   # who held which layers, from which character on

        def tell(fresh):
            text = self.tok.decode(self.got, skip_special_tokens=False)
            if not text.endswith("\ufffd"):   # wait for the rest of a character
                off = len(self.shown) if text.startswith(self.shown) else 0
                held = [[d.uid, h.names.get(d.uid) or (h.door.name if h.is_local(d) else d.name), d.lo, d.hi] for d in h.devs]
                if held and (not crew or crew[-1][1] != held):
                    crew.append([off if not fresh else len(text) if crew else 0, held])
                    if not fresh:
                        self.chats.put(cid, dict(now(), crew=list(crew)))
                self.hub.say(cid, nid, 0 if fresh else off, text if fresh else text[off:], lent and lent["key"])
                show(text[off:])
                self.shown = text

        def now():
            return dict(n, ids=list(self.got), text=self.shown, marks=h.turn.get("marks", []), crew=list(crew[-100:]),
                        odds=(odds + [None] * (len(self.got) - len(odds) - len(h.odds)) + h.odds)[:len(self.got)])

        def emit(ts):
            nonlocal saved
            self.got += [t for t in ts if t != h.eos]
            tell(False)
            if time.monotonic() - saved > 3:
                saved = time.monotonic()
                self.chats.put(cid, now())
        h.odds = []
        tell(True)
        on_start()
        out, why, t0 = [], None, time.monotonic()
        try:
            if not (done and done[-1] == h.eos) and len(done) < goal:
                out = h.generate(prompt + done, goal - len(done), emit=emit, hook=lambda h: self.tick(), taste=taste, odds=True)
            last = (done + out)[-1:]
            state = "done" if last == [h.eos] else "stopped"
            if state == "stopped" and len(prompt) + len(done) + len(out) >= h.ctx - 17:
                why = "full"
        except Switch:                        # waited for memory, and another model was picked
            self._end(cid, dict(now(), state="stopped"))
            raise
        n = dict(now(), state=state)
        n["odds"] = self._spell(n["ids"], n["odds"])
        if why:
            n["why"] = why
        secs = max(time.monotonic() - t0, 1e-6)
        n["stats"] = dict(tokens=len(self.got), new=len(out), secs=round(secs, 1), read=len(prompt),
                          reused=min(getattr(h, "reused", 0), len(prompt)),
                          first=round(h.stamps[0] - t0, 1) if out and h.stamps else None,
                          rate=round(len(out) / max(h.t_end - h.t_start, 1e-6), 1) if out else None,
                          guessed=h.stats["guessed"] if out else 0, right=h.stats["accepted"] if out else 0,
                          devices=[d.name for d in h.devs], ctx=h.ctx)
        self._end(cid, n)
        return n

    def _end(self, cid, n):
        self.chats.put(cid, n)
        self.now, self.h.halt, nid = None, False, self.now[1]
        self.h.turn = dict(state="idle", cid=cid, **(dict(secret=True) if nid in self.lent else {}))
        self.idle = time.monotonic()
        self.hub.silent()
        self.back(cid, nid)
        self.tick()

    def back(self, cid, nid):
        """Give back what was lent for an answer."""
        self.lent.pop(nid, None)
        if not any(c == cid for c, _ in self.jobs):
            self.chats.forget(cid)

    def rest(self):
        """Nobody has asked anything for a while: forget the words of a private conversation.
        Until then they stay, because the next question is then answered sooner."""
        h = self.h
        if h.turn.get("secret") and h.turn["state"] == "idle" and time.monotonic() - self.idle > KEEP:
            h.T, h.ctag, h.turn = [], [], dict(state="new")

    def tick(self):
        """Replaced by the console: keeps everything else going while we answer."""
