"""Conversations: asking, on the computer of the person who asks (Desk), and answering,
on the computer that leads (Talk). What a person writes stays on their own computer.
The leader gets the messages it needs for one answer, keeps them in memory while it
works on it, and sends the words back to that computer only."""
import secrets, threading, time
from . import fetch
from .chats import ID, RULES, ok

KEEP = 600                                    # seconds a leader remembers words it read, for the next question
TASTES = dict(exact=0, balanced=0.6, lively=1.0)
CLEAN = str.maketrans({c: None for c in map(chr, [*range(9), 11, 12, *range(14, 32), 127])})


def seen(text):
    """The part of an answer that is not thinking."""
    if text.startswith("<think>"):
        return text.partition("</think>")[2].lstrip("\n")
    return text


class Switch(Exception):
    """The person wants another model."""


class Desk:
    """The conversations of the person at this computer."""
    DOES = {"send", "again", "branch", "go", "stop", "title", "pin", "drop", "leaf", "settings"}

    def __init__(self, chats, hub, model=lambda: None):
        self.chats, self.hub, self.model, self.lock = chats, hub, model, threading.RLock()
        self.lead = None                      # how to reach whoever leads: a function that takes a message
        self.there, self.asked, self.parts = {}, {}, {}     # answers the leader has: place in the queue; when asked; words so far
        self.last, self.cut = {}, {}          # when a word came; answers that lost their leader: (its name, how, when)
        self.stops, self.name = set(), ""     # answers that shall not go on
        for cid, nid in chats.waiting("queued", "busy"):    # from an earlier session
            chats.put(cid, dict(chats.node(cid, nid), state="stopped"))

    # ---- what the person asks for (called on the page's threads)
    def act(self, a):
        """Returns {} or {"error": why}."""
        do = a.get("do")
        if do not in self.DOES:
            return dict(error="Unknown request.")
        for k in ("cid", "uid", "aid", "nid"):
            if k in a and not (isinstance(a[k], str) and ID.fullmatch(a[k]) and a[k] != RULES):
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
        old = self.chats.d.get(a["cid"]) or {}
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
        self.stops.discard(n["id"])
        self.chats.put(a["cid"], dict(n, state="queued", v=n["v"] + 1, at=time.time()))
        self._queue(a["cid"], n["id"])

    def _stop(self, a):
        n = self.chats.node(a["cid"], a["aid"])
        if n and n["state"] in ("queued", "busy"):
            self._halt(a["cid"], a["aid"])
            self.stops.add(a["aid"])
            if n["state"] == "queued":
                self.chats.put(a["cid"], dict(n, state="stopped"))

    def _title(self, a):
        if a["cid"] in self.chats.d:
            self.chats.set(a["cid"], title=" ".join(str(a["title"]).translate(CLEAN).split())[:120] or "Untitled")

    def _pin(self, a):
        if a["cid"] in self.chats.d:
            self.chats.set(a["cid"], pin=bool(a["pin"]))

    def _drop(self, a):
        for n in list((self.chats.d.get(a["cid"]) or dict(nodes={}))["nodes"].values()):
            if n["state"] in ("queued", "busy"):
                self._halt(a["cid"], n["id"])
        self.chats.drop(a["cid"])

    def _leaf(self, a):
        if self.chats.node(a["cid"], a["nid"]):
            self.chats.set(a["cid"], leaf=a["nid"])

    def _settings(self, a):
        self.chats.set(RULES, text=str(a["text"]).translate(CLEAN)[:4000])

    # ---- having it answered
    def _queue(self, cid, nid):
        """Give one question to whoever leads. If that fails, mind() tries again."""
        self.asked[nid] = time.monotonic()
        if self.lead:
            slim = [{k: v for k, v in n.items() if k not in ("odds", "marks", "crew", "stats")} for n in self.chats.path(cid, nid)]
            self.lead(dict(t="job", cid=cid, nid=nid, nodes=slim[:-1] + [self.chats.node(cid, nid)], salt=self.chats.d[cid]["salt"],
                           rules=(self.chats.d.get(RULES) or {}).get("text") or ""))

    def _halt(self, cid, nid):
        if self.lead:
            self.lead(dict(t="halt", nid=nid))

    def mind(self, lost=2):
        """See that every question of ours is with whoever leads. One that was lost, perhaps
        together with a leader, is asked again, with the words it already had."""
        now = time.monotonic()
        if not self.lead:
            return
        with self.lock:
            for cid, nid in self.chats.waiting("queued", "busy"):
                if nid in self.there:
                    self.asked[nid] = now
                elif now - self.asked.setdefault(nid, 0) > lost:
                    n = self.chats.node(cid, nid)
                    self._keep(cid, nid, n)
                    self.chats.put(cid, dict(n, state="stopped" if nid in self.stops else "queued", v=n["v"] + 1))
                    if nid not in self.stops:
                        self._queue(cid, nid)

    def _keep(self, cid, nid, n):
        """Put the words that arrived since the last save into the message."""
        ids, text = self.parts.get(nid) or ([], "")
        if len(ids) > len(n.get("ids") or []):
            n.update(ids=list(ids), text=text)

    def left(self, name, asked=False):
        """The leader is gone. What it was writing goes on with the next one."""
        self.lead = None
        with self.lock:
            for cid, nid in self.chats.waiting("busy"):
                n = self.chats.node(cid, nid)
                self._keep(cid, nid, n)
                self.chats.put(cid, n)
                self.cut.setdefault(nid, (name, "move" if asked else "lead", self.last.get(nid, time.monotonic())))
            self.there = {}
            self.hub.set_mine(queue={})

    def meet(self, lead, name):
        """Someone leads now (it may be this computer): they get all our questions."""
        self.lead, self.there, self.name = lead, {}, name
        self.mind(0)

    def heard(self, m):
        """From the leader, about our answers."""
        t = m["t"]
        if t == "yours":                      # what it is working on or will be
            self.there = {str(k): v for k, v in m["at"].items()}
            self.hub.set_mine(queue=self.there)
            return
        cid, nid = m["cid"], m["nid"]
        n = self.chats.node(cid, nid)
        if not n or n["state"] not in ("queued", "busy") or m["v"] != n["v"]:
            return                            # deleted, stopped, or asked again meanwhile
        if t == "live":
            ids, text = self.parts.get(nid) or ([], "")
            text = text[:m["off"]] + m["add"]
            self.parts[nid] = ids[:m["i"]] + m["ids"], text
            self.hub.say(cid, nid, m["off"], m["add"], text)
            now, self.last[nid] = time.monotonic(), time.monotonic()
            if nid in self.cut and not m["i"]:
                if not m["ids"]:
                    self.cut.pop(nid)         # nothing was written yet
            elif nid in self.cut and m["ids"] and self.lead:
                who, how, t0 = self.cut.pop(nid)     # a mark where it was cut
                self.lead(dict(t="mark", nid=nid, mark=dict(kind=how, who=who, to=self.name, off=m["off"], secs=round(now - t0, 1))))
        elif t == "answer" and ok(m["node"]) and m["node"]["id"] == nid:
            self.chats.put(cid, dict(m["node"], parent=n["parent"], at=n["at"]))
            if m["node"]["state"] not in ("queued", "busy"):
                for x in (self.parts, self.cut, self.last):
                    x.pop(nid, None)
                self.hub.silent(nid)


# How each family of models marks who speaks: (start with rules, start without, a question,
# between an answer and the next question, how to keep typed text from looking like a mark)
MARKS = {
    "deepseek": ("<｜begin▁of▁sentence｜>{}", "<｜begin▁of▁sentence｜>", "<｜User｜>{}<｜Assistant｜>", "",
                 lambda s: s.replace("<｜", "<\u200b｜").replace("think>", "think\u200b>")),
    None: ("<|im_start|>system\n{}<|im_end|>", "", "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n", "\n",
           lambda s: s.replace("<|", "<\u200b|")),
}


class Job:
    """One question, lent to the leader until it is answered."""

    def __init__(self, m, who, to):
        self.cid, self.nid, self.nodes, self.salt, self.rules = m["cid"], m["nid"], m["nodes"], bytes.fromhex(m["salt"]), str(m["rules"])[:4000]
        if not (all(ok(n) for n in self.nodes) and self.nodes[-1]["id"] == self.nid and ID.fullmatch(self.cid) and len(self.salt) == 16):
            raise ValueError
        self.who, self.to, self.n, self.v = who, to, self.nodes[-1], self.nodes[-1]["v"]
        self.lane, self.shown, self.got, self.saved, self.stop = None, "", [], 0.0, False


class Talk:
    """The leader's side: whose turn it is, and answering. Several at once, or one by one."""

    def __init__(self, h, log=()):
        self.h, self.tok, self.log, self.lock = h, None, list(log), threading.RLock()
        self.queue, self.now, self.told = [], [], {}
        self.ends = lambda job, n: None       # the window shows its own answers

    # ---- called on network threads
    def job(self, m, who, to):
        """A question. who: the computer it is from. to: sends a message to that computer."""
        j = Job(m, who, to)
        with self.lock:
            for old in self.queue + self.now:
                if old.nid == j.nid:
                    old.to = to
                    if old.v >= j.v:
                        return
                    old.stop = True
            self.queue = [x for x in self.queue if x.nid != j.nid] + [j]
            self._places()                    # so that nobody asks twice

    def halt(self, nid, who):
        with self.lock:
            for j in self.queue + self.now:
                if j.nid == nid and j.who == who:
                    j.stop = True

    def gone(self, who):
        """A computer left. It asks again when it is back, so its answers can stop."""
        with self.lock:
            for j in self.queue + self.now:
                if j.who == who:
                    j.stop, j.to = True, lambda m: None

    def mark(self, m, nid=None, owner=None):
        """Remember at which word something happened to the devices."""
        with self.lock:
            for j in self.now:
                if nid is None or j.nid == nid and j.who == owner:
                    j.n["marks"] = (j.n.get("marks") or []) + [dict(dict(off=len(j.shown)), **m)]
                    self._send(j)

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

    def compose(self, nodes, rules):
        """Tokens up to where the last of these messages starts, and the first one included.
        Raises ValueError with a reason if the question alone is too long."""
        h, m = self.h, fetch.CATALOG[self.h.model]
        ruled, bare, asks, join, clean = MARKS.get(m.get("form"), MARKS[None])
        me, path, extra = nodes[-1], nodes[:-1], rules
        top = self._enc(ruled.format(clean(extra)) if extra.strip() else bare)
        parts = []
        for i, n in enumerate(path):
            if n["role"] == "user":
                text = "".join(f"File {f['name']}:\n```\n{f['text']}\n```\n\n" for f in n.get("files") or []) + n["text"]
                fix = m["prefix"] if not (me.get("think") and i == len(path) - 1) else ""
                parts.append([n["id"], asks.format(clean(text)) + fix, []])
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
                out += self._enc((join if out else "") + q) + ans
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
    @property
    def most(self):
        """How many answers may be written at the same time."""
        return len(self.h.lanes) if self.h.many else 1

    def _next(self):
        """Whose turn it is: whoever has the fewest answers running, then who asked first."""
        running = [j.who for j in self.now]
        return min(self.queue, key=lambda j: running.count(j.who), default=None)

    def step(self, start=True):
        """Start and finish answers. Returns whether anyone is waiting for words.
        start: False to only finish what has begun."""
        with self.lock:
            for j in [j for j in self.queue if j.stop]:
                self.queue.remove(j)
                if j.n["state"] == "queued":
                    self._over(j, "stopped")
            for j in list(self.now):
                if j.stop and j.lane:
                    j.lane.halt = True
                if getattr(j.lane, "out_of_room", False) and not j.stop:      # goes on when there is a place again
                    self.now.remove(j)
                    j.n, j.lane = dict(self._node(j), state="queued"), None
                    self.queue.insert(0, j)
                    self._send(j)
                elif not j.lane.on:
                    self._finish(j)
            while start and len(self.now) < self.most and (j := self._next()):
                self.queue.remove(j)
                self._start(j)
            self._places()
            return bool(self.now)

    def _places(self):
        """Tell everyone where their questions are: 0 is being answered."""
        at = {}
        for i, j in enumerate(self.now + self.queue):
            read = j.lane.reading if j.lane else None
            at.setdefault(j.who, (j.to, {}))[1][j.nid] = list(read) if read else max(0, i - len(self.now) + 1)
        for who in {*at, *self.told}:
            to, x = at.get(who) or (self.told[who][0], {})
            if self.told.get(who, (None, None))[1] != x:
                to(dict(t="yours", at=x))
                self.told[who] = to, x
            if not x:
                self.told.pop(who)

    def forget(self, who):
        """This computer has just connected: it knows nothing yet."""
        with self.lock:
            self.told.pop(who, None)

    def _send(self, j, **kw):
        j.saved = time.monotonic()
        j.to(dict(t="answer", cid=j.cid, nid=j.nid, v=j.v, node=dict(j.n, **kw)))

    def _over(self, j, state, **kw):
        j.n = dict(j.n, state=state, **kw)
        self._send(j)
        self.ends(j, j.n)

    def _start(self, j):
        h, n = self.h, j.n
        try:
            done = list(n.get("ids") or []) if n.get("model") == h.model else self._enc(n["text"])
            prompt, keep = self.compose(j.nodes, j.rules)
            seed, words = int(n.get("seed") or 0), self.tok.get_vocab_size()
            if not all(isinstance(t, int) and 0 <= t < words for t in prompt + done):
                raise ValueError("This conversation cannot be read.")
            if not done and n.get("think") and fetch.CATALOG[h.model].get("form") == "deepseek":
                done = self._enc("<think>")   # this family waits for us to open its thoughts
        except (KeyError, TypeError, AttributeError):
            return self._over(j, "failed", why="This conversation cannot be read.")
        except ValueError as e:
            return self._over(j, "failed", why=str(e))
        done = [t for t in done if t != h.eos]
        n.update(state="busy", model=h.model, keep=keep, ids=done)
        j.prompt, j.done, j.got, j.t0 = len(prompt), len(done), done, time.monotonic()
        j.odds, goal = (list(n.get("odds") or []) + [None] * len(done))[:len(done)], h.ctx - 16 - len(prompt)
        j.crew = list(n.get("crew") or [])    # who held which layers, from which character on
        self.now.append(j)
        self._tell(j, [], True)
        if len(done) >= goal:
            j.lane = _Full()
            return
        j.lane = h.ask(prompt + done, goal - len(done), who=j.cid, salt=j.salt, odds=True, said=len(done), emit=lambda ts: self._emit(j, ts),
                       taste=(TASTES.get(n.get("taste"), 0), seed))

    def _tell(self, j, fresh, first=False):
        h, text = self.h, self.tok.decode(j.got, skip_special_tokens=False)
        i = len(j.got) - len(fresh)
        if text.endswith("\ufffd"):           # wait for the rest of a character
            text = j.shown
        off = len(j.shown) if text.startswith(j.shown) and not first else 0
        held = [[d.uid, h.names.get(d.uid) or (h.door.name if h.is_local(d) else d.name), d.lo, d.hi] for d in h.devs]
        if held and (not j.crew or j.crew[-1][1] != held):
            j.crew = (j.crew + [[(len(text) if j.crew else 0) if first else off, held]])[-100:]
            j.saved = 0
        j.to(dict(t="live", cid=j.cid, nid=j.nid, v=j.v, off=off, add=text[off:], i=0 if first else i, ids=j.got if first else fresh))
        j.shown = text
        if time.monotonic() - j.saved > 3:
            j.n = self._node(j)
            self._send(j)

    def _emit(self, j, ts):
        new = [t for t in ts if t != self.h.eos]
        j.got = j.got + new
        self._tell(j, new)

    def _node(self, j):
        odds = j.odds + ((j.lane and j.lane.odds) or [])
        return dict(j.n, ids=list(j.got), text=j.shown, crew=j.crew, odds=(odds + [None] * len(j.got))[:len(j.got)])

    def _finish(self, j):
        h, l = self.h, j.lane
        self.now.remove(j)
        full = j.prompt + len(j.got) >= h.ctx - 17
        n = self._node(j)
        n.update(state="done" if l.out[-1:] == [h.eos] else "stopped", odds=self._spell(n["ids"], n["odds"]))
        if n["state"] == "stopped" and full:
            n["why"] = "full"
        new = len(l.out)
        n["stats"] = dict(tokens=len(j.got), new=new, secs=round(time.monotonic() - j.t0, 1), read=j.prompt, reused=min(l.reused, j.prompt),
                          first=round(l.t_first - j.t0, 1) if new else None,
                          rate=round((new - 1) / max(l.t_end - l.t_first, 1e-6), 1) if new > 1 else None,
                          guessed=l.stats["guessed"], right=l.stats["accepted"], devices=[d.name for d in h.devs], ctx=h.ctx)
        j.n = n
        self._over(j, n["state"])

    def stop_all(self):
        """Another model was chosen: what is being written ends here."""
        with self.lock:
            for j in list(self.now):
                j.lane.on = False
                j.lane.t_end = j.lane.t_end or time.monotonic()
                self._finish(j)
            self._places()

    def rest(self):
        """Forget the words of conversations that nobody continued for a while. Until then
        they stay, because the next question is then answered sooner."""
        for l in self.h.lanes:
            if l.C and not l.on and time.monotonic() - l.used > KEEP:
                l.clear()


class _Full:
    """Stands in for a lane when there was no room for another word."""
    on, halt, out, reused, odds, t_first, t_end, stats, reading = False, False, [], 0, [], 0, 0, dict(guessed=0, accepted=0), None
