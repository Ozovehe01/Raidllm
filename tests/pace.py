"""How fast words come, with imitated devices on an imitated clock: the scheduling is the
real one, only the calculating is replaced by its duration. Takes seconds, needs no model.
usage: python tests/pace.py [own]"""
import heapq, multiprocessing, os, queue, random, sys, warnings
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
warnings.filterwarnings("ignore", message="The given buffer")
torch.set_num_threads(1)
from raidllm import head, net
from raidllm.head import Head, Lane
from raidllm.model import Guesser
from raidllm.deepseek import Ahead

V = 251                                       # words are numbers below this, and each has one that follows it


def follows(x): return (x * 7 + 13) % V


class Clock:
    """Time passes only when somebody waits or works."""

    def __init__(s): s.now, s.events, s.n = 0.0, [], 0
    def monotonic(s): return s.now
    def sleep(s, x): s.till(s.now + x)
    def at(s, t, f): s.n += 1; heapq.heappush(s.events, (t, s.n, f))
    def till(s, t):
        while s.events and s.events[0][0] <= t:
            s.now, _, f = heapq.heappop(s.events); f()
        s.now = max(s.now, t)


class Inbox:
    def __init__(s, c): s.c, s.q = c, []
    def empty(s): s.c.till(s.c.now); return not s.q
    def get(s, timeout=0):
        end = s.c.now + timeout
        while not s.q and s.c.events and s.c.events[0][0] <= end: s.c.till(s.c.events[0][0])
        if s.q: return s.q.pop(0)
        s.c.till(end); raise queue.Empty


class Dev:
    """layers: how many; ms: for one of them with four words at once, as it is measured; more: what one more word adds."""

    def __init__(s, id, layers, ms, card, more): s.id, s.lo, s.hi, s.n, s.ms, s.cap, s.fast, s.fms, s.more, s.each, s.fit = id, 0, layers, layers, ms, layers, layers if card else 0, ms, more, more, None
    def join(s, world, next): s.w, s.next, s.conn, s.jobs, s.works, s.gens = world, next, s, [], False, {}
    def send(s, msg, x=None):
        s.w.clock.at(s.w.clock.now + s.w.lat, lambda: s.got(msg, x))
    def got(s, msg, x):
        if msg["t"] == "cancel": s.gens.update({i: msg["gen"] for i in msg["lanes"]})
        elif msg["t"] == "fwd": s.jobs.append((msg, x)); s.start()
    def busy(s, t):
        """Work out a guess, after what it is at, while the leader waits."""
        while s.works: s.w.clock.till(s.w.clock.events[0][0])
        s.works = True; s.w.clock.sleep(t); s.works = False; s.start()
    def start(s):
        while s.jobs and not s.works:
            msg, x = s.jobs.pop(0)
            if all(g < s.gens.get(p // s.w.h.ctx, 0) for p, _, g, _ in msg["segs"]): continue      # nobody wants it any more
            words = sum(n for _, n, _, _ in msg["segs"]); s.works = True
            first = s.n * s.ms / 1000 / (1 + 3 * s.more)
            s.w.clock.at(s.w.clock.now + first * (1 + s.more * (words - 1)), lambda: s.done(msg, x))
    def done(s, msg, x):
        s.works = False
        if s.next: s.next.w.clock.at(s.w.clock.now + s.w.lat, lambda: s.next.got(msg, x))
        else:
            r, rows = 0, []
            for _, n, _, k in msg["segs"]: rows.append(x[r + n - k:r + n]); r += n
            out = net.pack(torch.cat(rows)); s.w.clock.at(s.w.clock.now + s.w.lat, lambda: s.w.h.inq.q.append((dict(msg, at=s.w.clock.now), out)))
        s.start()


class Deep(Ahead):
    """Guesses that start from the result before, and are right less and less often the further ahead."""

    def __init__(s, w, sure): s.on, s.w, s.sec, s.states, s.how, s.sure = True, w, w.sec, {}, {}, sure
    def echo(s, toks): return None
    def draft(s, asks, tick=None):
        out, ways = [], [s._way(i, len(t)) for i, t, _ in asks]
        n = max(len(w or ()) for w in ways)
        if n: s.w.h.seer.busy(s.takes(len(asks)) * n)
        for (i, t, _), way in zip(asks, ways):
            for p in way or (): s.states[i][p + 1] = s.states[i][p][0] + 1, None
            d = s.how[i] = s.states[i][len(t) - 1][0] if way else 0
            out.append((follows(t[-1]) if s.w.dice.random() < s.sure[min(d, len(s.sure)) - 1] else 250 - follows(t[-1])) if way else None)
        return out


class World(Guesser):
    """devs: (layers, ms, card, more). guess: ms for a guess. right: how often one is right, or [the 1st, the 2nd... in a row]."""
    reads = True

    def __init__(s, devs, lat=3, guess=4, right=.6, last=.5, lanes=1, seed=1, copies=False):
        s.copies = copies; s.clock, s.lat, s.right, s.dice, s.last = Clock(), lat / 1000, right, random.Random(seed), last / 1000
        head.time = s.clock; h = s.h = Head.__new__(Head)
        h.devs = [Dev(i, *d) for i, d in enumerate(devs)]; [d.join(s, n) for d, n in zip(h.devs, h.devs[1:] + [None])]
        h.ctx, h.eos, h.gen, h.frame, h.epoch, h.flight, h.sent_at, h.spares = 1536, -1, 0, 0, 0, {}, 0, []
        h.lanes = [Lane(i, h.ctx) for i in range(lanes)]; h.lane = h.lanes[0]; h.inq = Inbox(s.clock)
        h._join_step = h._replicate = h._check = h.tick = lambda *a: None
        h.ends = s; h.drafter = s; s.cfg = s; s.d = s.wide = 1; s.sec = guess / 1000; s.per = .4 * s.sec
        h._fresh(); h.seer = h.devs[0]
        if isinstance(right, list): h.drafter, h.sure = Deep(s, right), [1.0] + Ahead.SURE
    def embed(s, toks): return torch.tensor(toks, dtype=torch.float32).view(-1, 1)
    def logits(s, x):
        s.clock.sleep(s.last * (1 + .2 * (len(x) - 1))); y = torch.zeros(len(x), V); y[range(len(x)), [follows(int(a)) for a in x[:, 0]]] = 1; return y
    def behind(s, i, toks): return 1
    def echo(s, toks): return follows(toks[-1]) if s.copies else None
    def takes(s, n): return s.sec * (1 + .3 * (n - 1))
    def draft(s, asks, tick=None):
        if s.copies: return [s.echo(t) for _, t, _ in asks]
        s.clock.sleep(s.takes(len(asks))); return [follows(t[-1]) if s.dice.random() < s.right else 250 - follows(t[-1]) for _, t, _ in asks]
    def pace(s, chats=1, words=400, **kw):
        """Words a second, all chats together."""
        ls = [s.h.ask([5, 6, 7 + i], words, who=i, eos=-1, **kw) for i in range(chats)]
        while any(l.on for l in ls): s.h.step()
        for l in ls: assert all(b == follows(a) for a, b in zip(l.T[2:], l.T[3:])), "wrong words"
        t0, t1 = max(l.t_first for l in ls), min(l.t_end for l in ls)
        return sum(t0 < x <= t1 for l in ls for x in l.stamps) / (t1 - t0)


def CARD(n, ms=.6, more=.03): return n, ms, True, more
def CPU(n, ms=4, more=.25): return n, ms * (1 + 3 * more), False, more


CASES = [("a card in the leader", [CARD(24)], .05), ("a card, cable", [CARD(24)], .3), ("a card, Wi-Fi", [CARD(24)], 3), ("two cards, cable", [CARD(12)] * 2, .3), ("two cards, Wi-Fi", [CARD(12)] * 2, 3),
         ("a card and a processor", [CARD(16), CPU(8)], 3), ("one processor", [CPU(24)], .05), ("three processors", [CPU(8)] * 3, 3)]


def mean(a):
    devs, lat, guess, right, chats, mode = a
    return sum(World(devs, lat, guess, right, lanes=8, seed=i).pace(chats, 250, mode=mode) for i in range(3)) / 3


def own():
    """DeepSeek's own guesses: 43 layers, 18 ms each here (measured), and a guess takes one more of them."""
    sure, big = Ahead.SURE, [("one computer", [CPU(43, 18, .3)], .05), ("4 computers", [CPU(11, 18, .3)] * 4, 3), ("24 computers", [CPU(2, 18, .3)] * 19 + [CPU(1, 18, .3)] * 5, 3)]
    for t, devs, lat in big:
        for chats in (1, 4):
            a, b, c = (sum(World(devs, lat, 40, r, last=53, lanes=8, seed=i).pace(chats, 150, mode=m) for i in range(3)) / 3 for r, m in ((sure, "plain"), (sure, "pipe"), ([.2, .1, .1, .1], "pipe")))
            print(f"its own layer, {t:13} {chats} chat{'s' * (chats > 1):1}: {a:.2f} | {b:.2f} ({b / a:.2f} times), if it is mostly wrong {c:.2f}"); assert b > (1.2 if chats == 1 else .97) * a and c > .85 * a, "its own guesses should pay"


if __name__ == "__main__":
    if sys.argv[1:] == ["own"]:
        sys.exit(own())
    print("words a second: word by word, and with guesses of which so many are right")
    rows = [(title, devs, lat, guess, chats) for title, devs, lat in CASES for guess in (3, 8) for chats in (1, 2, 8)]
    with multiprocessing.get_context("spawn").Pool(min(8, os.cpu_count())) as pool:
        out = pool.map(mean, [(devs, lat, guess, right, chats, mode) for _, devs, lat, guess, chats in rows for right, mode in ((.5, "plain"), (.2, "pipe"), (.4, "pipe"), (.6, "pipe"), (.75, "pipe"))], 1)
    speeds = {(t, g, c): out[5 * i:5 * i + 5] for i, (t, _, _, g, c) in enumerate(rows)}
    for (t, g, c), (plain, *got) in speeds.items():
        print(f"{t:23}{c} chat{'s' * (c > 1):1} {g} ms a guess: {plain:4.0f} | " + "  ".join(f"{r}: {x:.0f}" for r, x in zip(("20%", "40%", "60%", "75%"), got)))
    worst = min(min(got) / plain for plain, *got in speeds.values())
    print(f"in the worst case guessing costs {1 - worst:.0%}"); assert worst > .85, "guessing makes it slower"
    for t, devs, lat in CASES:
        a, b = (World(devs, lat, 8, copies=c).pace(mode=m) for m, c in (("plain", False), ("pipe", True)))
        print(f"copying, {t:23} {a:4.0f} | {b:.0f}"); assert b > 2 * a, "copying should be fast"
    one, card = (speeds[t, 3, 1][3] / speeds[t, 3, 1][0] for t in ("one processor", "a card in the leader"))
    print(f"with 60% right, one processor alone gains {one - 1:.0%} and a card {card - 1:.0%}"); assert one > 1.25 and card > 1.15
    own()
