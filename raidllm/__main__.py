"""raidllm: run one model across your devices.

  raidllm start      on the main device, the one you will type on
  raidllm join       on every other device
"""
import argparse, json, os, platform, queue, secrets, socket, subprocess, sys, threading, time

PORT = 7420
FIND = int(os.environ.get("RAIDLLM_FIND_PORT", PORT + 1))


def main():
    a = argparse.ArgumentParser(prog="raidllm", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = a.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("start", help="start a cluster and chat")
    s.add_argument("--port", type=int, default=PORT)
    s.add_argument("--model", help="skip the menu, like qwen3-8b")
    s.add_argument("--no-work", action="store_true", help="only chat here; other devices hold the whole model")
    s.add_argument("--wait", type=int, default=0, metavar="N", help="continue by itself once N devices are here")
    s.add_argument("--timeout", type=float, default=1.0, help="seconds of silence before a device counts as gone")
    s.add_argument("--context", type=int, default=4096)
    s.add_argument("--one-at-a-time", dest="one", action="store_true", help="answer one person after the other instead of everyone at once")
    j = sp.add_parser("join", help="add this device to a cluster")
    j.add_argument("address", nargs="?", help="only needed if the main device is not found by itself")
    j.add_argument("--code", help="the 6 digits shown on the main device (asked for if left out)")
    j.add_argument("--pair", action="store_true", help="pair again, or with a different main device")
    j.add_argument("--name", default=(platform.node() or socket.gethostname()).split(".")[0])
    j.add_argument("--threads", type=int, default=0)
    for x in (s, j):
        x.add_argument("--no-browser", action="store_true", help="do not open the chat page by itself")
    sp.add_parser("forget", help="make this device forget every main device it paired with")
    q = sp.add_parser("plan", help="work out what a group of laptops could run together")
    q.add_argument("model", nargs="?")
    q.add_argument("--laptops", nargs="+", metavar="NxGB", help="20x16 5x32@60: 20 with 16 GB, 5 with 32 GB that read 60 GB a second")
    q.add_argument("--chats", type=int, default=1, help="how many conversations at the same time")
    q.add_argument("--context", type=int, default=32768, help="tokens each conversation may hold")
    q.add_argument("--network", choices=("cable", "wifi"), default="cable")
    q.add_argument("--measure", action="store_true", help="how fast this computer reads its memory")
    k = sp.add_parser("helper")               # started by the two above
    k.add_argument("--threads", type=int, default=0)
    o = a.parse_args()
    sys.stdout.reconfigure(errors="replace")   # some Windows consoles lack characters
    from . import plan
    try:
        dict(join=join, start=start, forget=forget, helper=helper, plan=plan.run)[o.cmd](o)
    except KeyboardInterrupt:
        print("\nStopped.")


def cores():
    import psutil
    return psutil.cpu_count(logical=False) or os.cpu_count() or 1


def say(s=""):
    print(s, flush=True)


def spaced(code):
    return f"{code[:3]} {code[3:]}"


# ---------------------------------------------------------------- other devices
def forget(o):
    from . import pair
    names = [v["main"] for v in pair.load("known.json", {}).values()]
    pair.save("known.json", {})
    say(f"Forgot {', '.join(names)}." if names else "Nothing to forget.")


def parse(address):
    host, _, port = address.partition(":")
    return [host, int(port or PORT)]


def first_time(o):
    """Find the main device and pair with it."""
    from . import pair
    addr = parse(o.address) if o.address else None
    while not addr:
        say("Looking for your main device...")
        for _ in range(5):                    # it may still be starting
            found = [f for f in pair.look(FIND, 2) if f["uid"] == f["cluster"]]     # stand-ins cannot pair
            if found:
                break
        if len(found) == 1:
            say(f"Found: {found[0]['name']}")
            addr = found[0]["addr"]
        elif found:
            for i, f in enumerate(found, 1):
                say(f"  {i}. {f['name']} ({f['addr'][0]})")
            pick = input("Which one? ").strip()
            addr = found[int(pick) - 1]["addr"] if pick.isdigit() and 0 < int(pick) <= len(found) else None
        else:
            say("Not found. Is 'raidllm start' running there, on the same network?")
            text = input("Type the address shown there, or press Enter to look again: ").strip()
            addr = parse(text) if text else None
    code = o.code
    while True:
        code = code or input("Enter the 6-digit code shown there: ")
        try:
            r = pair.pair(addr, code, o.name, lambda: say("Code accepted. Now choose Allow on the main device..."))
            say(f"Paired with {r['main']}." + ("" if r["once"] else " Next time it connects without a code."))
            return r
        except pair.WrongCode:
            say("That code is not right. It changes after a few wrong tries, so check it again.")
        except pair.Refused:
            raise SystemExit("The main device said no.")
        except OSError as e:
            say(f"Could not pair: {e}")
        if o.code:
            raise SystemExit(1)
        code = None


def finder(me, first=None):
    from . import pair
    tries = [first] if first else []

    def find():
        if tries:
            return tries.pop()
        return next((f for f in pair.look(FIND, 1.5, me.cluster) if me.trusts(f["uid"])), None) or me.main
    return find


def helper(o):
    """The part that computes. Every device runs one, next to the part you see."""
    import torch
    from .succession import Me
    from .worker import serve
    torch.set_num_threads(o.threads or cores())
    d = json.loads(os.environ["RAIDLLM_SELF"])
    me = Me.load(d["me"])
    serve(me, finder(me, d["first"]), say=say)


class Node:
    """What a device keeps whether it leads or follows."""

    def __init__(self, o, name, me, threads, trusted=None, local=None, pairing=None, port=0, keep=True):
        import torch
        from . import chats, fetch, q4, web
        from .succession import Door, Standby
        from .talk import Desk
        mine = max(1, cores() // 2)
        torch.set_num_threads(mine)
        q4.warmup(mine)
        self.o, self.name, self.me, self.run = o, name, me, secrets.token_hex(8)
        self.ui, self.leading, self.child, self.threads = Console(), False, None, threads
        self.closing, self.crashes = False, 0
        self.door = Door(me.uid, name, me.cluster, port, trusted, local, pairing,
                         on_bad=lambda ip: self.ui.notes.put(f"Refused a device at {ip} that is not paired."))
        self.standby = Standby(me, self.door, self.run, say=self.ui.notes.put)
        self.chats = chats.Chats(os.path.join(fetch.HOME, "my-chats") if keep else None)
        self.hub = web.Hub(self.chats, uid=me.uid, name=name, lead=False, kept=keep, queue={})
        self.desk = Desk(self.chats, self.hub, lambda: (self.hub.view.get("model") or {}).get("name"))
        self.ui.on_note = lambda text: self.hub.set_mine(note=dict(at=time.time(), text=text))
        self.standby.on_page = self.page_news
        self.page = web.Page(self.hub)

    def ask(self, a):
        """The person here did something with their conversations."""
        if a.get("do") in ("send", "again", "branch", "go"):
            end = time.monotonic() + 8
            while not self.desk.lead and time.monotonic() < end:      # between two leaders
                time.sleep(0.05)
            if not self.desk.lead or self.hub.view.get("phase") not in ("chat", "memory", "takeover"):
                return dict(error="No main computer is connected right now. Try again in a moment.")
        return self.desk.act(a)

    def page_news(self, conn, msg):
        """Following: what the leader sends for the page, and about our own answers."""
        if msg["t"] == "welcome":
            conn.send(dict(t="look"))
        elif conn is self.standby.conn:
            try:
                (self.hub.heard if msg["t"] == "page" else self.desk.heard)(msg["ev"] if msg["t"] == "page" else msg)
            except (KeyError, TypeError, ValueError, AttributeError):
                pass                          # nonsense from another device changes nothing

    def follow_page(self, name=None, **kw):
        """Our own page while someone else leads, or nobody."""
        self.hub.far = None

        def act(a):
            do, conn = a.get("do"), self.standby.conn
            if do in self.desk.DOES:
                return self.ask(a)
            if not conn or conn.closed:
                return dict(error="No main computer is connected right now. Try again in a moment.")
            if do == "here":
                if not self.standby.able:
                    return dict(error="This computer does not have a full copy yet.")
                conn.send(dict(t="lead"))
            elif do == "model":
                conn.send(dict(t="do", a=a))
            else:
                return dict(error="That only works on the main computer.")
            return {}
        self.hub.act = act
        self.hub.set_mine(**dict(dict(lead=False, original=self.door.trusted is not None, able=False, away=name is None,
                                      code=None, ask=None, paired=None, join=None), **kw))
        if name:
            conn = self.standby.conn
            self.desk.meet(lambda m: conn.closed or conn.send(m), name)

    def announce(self):
        """Say where the page is, once, and open it."""
        from . import web
        say(f"\nChat page for this computer: {self.page.url}")
        if not self.o.no_browser and sys.stdout.isatty() and web.show(self.page.url):
            say("(It should open by itself.)")

    def help(self, first):
        """Start the part that computes."""
        env = dict(os.environ, RAIDLLM_RUN=self.run, RAIDLLM_SELF=json.dumps(dict(me=self.me.dump(), first=first)))
        self.child = subprocess.Popen([sys.executable, "-m", "raidllm", "helper", "--threads", str(self.threads)],
                                      env=env, stdout=subprocess.PIPE, text=True, errors="replace", stdin=subprocess.DEVNULL)

        child, born = self.child, time.monotonic()

        def relay():
            for line in child.stdout:
                if not self.leading:
                    self.ui.notes.put(line.strip())
            if child.wait() == 0 or self.closing:
                return
            self.crashes = self.crashes + 1 if time.monotonic() - born < 30 else 1
            if self.crashes > 3:
                return self.ui.notes.put("The part that computes keeps failing here. This computer no longer helps.")
            self.ui.notes.put("The part that computes stopped unexpectedly. Starting it again...")
            time.sleep(1)
            if not self.closing:
                self.help(None)
        threading.Thread(target=relay, daemon=True).start()

    def close(self):
        self.closing = True
        if self.child:
            self.child.terminate()
        self.door.close()
        self.page.close()


def join(o):
    say("Starting...")
    from . import net, pair
    from .succession import Me
    known = pair.load("known.json", {})
    if o.pair or not known:
        r = first_time(o)
        known = {r["cluster"]: r}
    here = None
    if len(known) > 1:                        # take whichever is on now
        here = next((known[f["cluster"]] for f in pair.look(FIND) if f["cluster"] in known), None)
    r = here or list(known.values())[-1]
    main = dict(uid=r["cluster"], name=r["main"], addr=r["addr"])
    me = Me(r["id"], r["id"], bytes.fromhex(r["key"]), r["cluster"], order=r.get("order", []), main=main)
    node = Node(o, r["name"], me, o.threads or cores(), keep=not r["once"])
    node.announce()
    find, saved = finder(me), [r.get("order", [])]

    def remember():
        """Who may stand in, and where the main device is, for next time."""
        lead = me.main if me.main["uid"] == me.cluster else None
        if r["once"] or (me.order == saved[0] and (not lead or lead["addr"] == r["addr"])):
            return
        r["order"] = saved[0] = me.order
        if lead:
            r["addr"] = lead["addr"]
        pair.remember(r)
    try:
        node.help(None)
        role = follow(node, find, remember)
        while role:
            role = lead_on(node, role, find, remember)
    except net.BadKey:
        raise SystemExit(f"{r['main']} no longer recognises this device. To pair again, run: raidllm join --pair")
    finally:
        node.close()


def follow(node, find, remember, to=None):
    """Help whoever leads. Returns what is needed to take over, or None to stop."""
    ui, sb, node.leading = node.ui, node.standby, False
    sb.able, sb.rep, sb.end, sb.left = False, None, None, False
    told, connected, cand = False, False, to
    node.follow_page()
    while True:
        if not connected:
            cand = cand or find()
            if not sb.follow(cand):
                if not told:
                    say(f"Waiting for {cand['name']}... (Ctrl+C stops)")
                told, cand = True, None
                if ui.poll() == "/quit":
                    return None
                time.sleep(1)
                continue
            say(f"Following {cand['name']}.")
        node.follow_page(cand["name"])
        told, able = False, False
        while not sb.left:
            line = ui.poll()
            remember()
            node.desk.mind()
            if able and not sb.able:
                able = False
                node.hub.set_mine(able=False)
                say("This computer can no longer take over: too little free memory.")
            if sb.able and sb.rep and not able:
                able = True
                node.hub.set_mine(able=True)
                say(f"This computer can now take over if {cand['name']} leaves. Type /here to lead from here.")
            word = (line or "").strip()
            if word == "/quit" or line is None and ui.eof and sys.stdin and sys.stdin.isatty():
                return None
            if word == "/here":
                sb.conn.send(dict(t="lead"))
            elif word == "/devices" and sb.rep:
                for x in sb.rep["layout"]:
                    say(f"  {x['name']}: " + (f"layers {x['lo'] + 1}-{x['hi']}" if x["hi"] else "standing by"))
            elif word:
                say("Ask on the page of this computer. Commands here: /here  /devices  /quit")
            time.sleep(0.02)
        node.desk.left(cand["name"], bool(sb.to))
        node.hub.set_mine(away=True, able=False)
        if sb.end:
            say(sb.end["why"])
            if sb.end.get("final"):
                return None
            sb.end, sb.left, cand, connected = None, False, None, False
            time.sleep(1)
            continue
        asked, t0, rep = sb.to, sb.dog.last if sb.silent else time.monotonic(), sb.rep
        r = sb.next()
        if r == "me":
            return dict(rep=rep, gone=None if asked else rep["leader"], was=cand["name"], t0=t0)
        connected = r == "followed"
        cand = sb.conn.cand if connected else None
        if connected:
            say(f"{cand['name']} is the main computer now.")


# ---------------------------------------------------------------- the main device
class Console:
    """One keyboard shared by chat and by devices asking to join."""

    def __init__(self):
        self.notes, self.lines, self.ask, self.now = queue.Queue(), queue.Queue(), queue.Queue(), None
        self.calls = queue.Queue()            # what the page asked for, done between two steps
        self.tick, self.on_note = lambda: None, lambda text: None
        self.eof = False
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in sys.stdin:
            self.lines.put(line.rstrip("\n"))
        self.eof = True

    def approve(self, name, ip):
        """Called on a network thread; blocks until someone answers."""
        q = dict(name=name, ip=ip, answer=queue.Queue(), end=time.monotonic() + 120)
        self.ask.put(q)
        try:
            return q["answer"].get(timeout=125)
        except queue.Empty:
            return None

    def _question(self):
        say(f'\n"{self.now["name"]}" at {self.now["ip"]} entered the right code and wants to join.')
        print("Allow it?  y = yes and remember it,  once = only this time,  n = no: ", end="", flush=True)

    def poll(self, pre="", lines=True):
        """Show news and settle join requests. Returns a typed line, or None.
        With lines=False, anything that is not an answer stays queued for later."""
        while not self.calls.empty():
            self.calls.get()()
        while not self.notes.empty():
            text = self.notes.get()
            say(f"{pre}[{text}]")
            self.on_note(text)
        self.tick()
        if self.now is None and not self.ask.empty():
            self.now = self.ask.get()
            self._question()
        if self.now and time.monotonic() > self.now["end"]:
            self.now["answer"].put(None)
            self.now = None
            say("\n[No answer, so the device was not let in.]")
        if self.now is None and not lines:
            return None
        try:
            line = self.lines.get_nowait()
        except queue.Empty:
            return None
        if self.now is None:
            return line
        a = {"y": "yes", "yes": "yes", "once": "once", "o": "once", "n": "no", "no": "no"}.get(line.strip().lower())
        if a:
            self.reply(a)
        else:
            self._question()
        return None

    def reply(self, a):
        if self.now and a in ("yes", "once", "no"):
            self.now["answer"].put(a)
            self.now = None

    def wait(self, each=lambda: None):
        while True:
            if each():
                return None                   # something changed: ask again
            line = self.poll("\n")
            if line is not None:
                return line
            if self.eof and self.lines.empty():
                raise EOFError
            time.sleep(0.05)


def start(o):
    say("Starting...")
    from . import fetch, pair
    from .head import Head
    from .succession import Me
    os.makedirs(fetch.HOME, exist_ok=True)
    trusted = pair.Trusted()
    name, uid = pair.clean((platform.node() or socket.gethostname()).split(".")[0]), trusted.d["cluster"]
    local = (secrets.token_hex(16), secrets.token_hex(32))
    node = None
    pairing = pair.Pairing(trusted, name, lambda n, ip: node.ui.approve(n, ip),
                           lambda code: node and node.leading and node.ui.notes.put(f"The code is now {spaced(code)}"))

    def meet(s):
        if node and node.door.head:           # only whoever leads can let someone in
            pairing.handle(s)
            node.door.head.new_table()
    me = Me(uid, local[0], bytes.fromhex(local[1]), uid, main=dict(uid=uid, name=name, addr=["127.0.0.1", o.port]))
    me.vault = trusted
    threads = 1 if o.no_work else max(1, cores() // 2)
    node = Node(o, name, me, threads, trusted, local, meet, o.port)
    node.pairing = pairing
    me.main["addr"] = ["127.0.0.1", node.door.port]
    me.given = {i: node.door.key_for(i) for i in trusted.names()}
    find = finder(me)
    node.announce()
    try:
        role, away = None, None
        if trusted.names():                   # did someone keep things going while we were off?
            away = next((f for f in pair.look(FIND, 1, uid) if f["uid"] != uid and trusted.key(f["uid"])), None)
        if away:
            say(f"{away['name']} has been looking after your session.")
            me.order = [away]
            if not o.no_work:
                node.help(away)
            role = follow(node, find, lambda: None, to=away)
        else:
            h = Head(node.door, o.context, timeout=o.timeout, say=node.ui.notes.put)
            h.many = not o.one and pair.load("settings.json", {}).get("many", True)
            h.open()
            if not o.no_work:
                node.help(None)
            role = lead(node, h)
        while role:
            role = lead_on(node, role, find, lambda: None) if "rep" in role else follow(node, find, lambda: None, **role)
    finally:
        node.close()


def lead_on(node, role, find, remember):
    """Become the main device, carrying on exactly where the last one was."""
    from .head import Head
    rep, ui = role["rep"], node.ui
    say(f"\n{role['was']} disappeared. This computer is taking over..." if role["gone"] else
        "\nThe lead is moving to this computer...")
    h = Head(node.door, rep["ctx"], timeout=getattr(node.o, "timeout", 1.0), say=ui.notes.put,
             original=node.door.trusted is not None, term=rep["term"] + 1)
    h.names = {rep["leader"]: role["was"]}
    out = lead(node, h, role)
    return follow(node, find, remember, **out) if out and "to" in out else out


def lead(node, h, role=None):
    """The main device. Returns None to stop, or who to follow from now on."""
    from tokenizers import Tokenizer
    from . import choose, fetch, net, pair
    from .head import Moved, NoRoom
    from .talk import Switch, Talk
    o, ui, name, node.leading = node.o, node.ui, node.name, True
    trusted = node.door.trusted
    o.model, o.wait = None if role else getattr(o, "model", None), getattr(o, "wait", 0)      # taking over: the model stays
    try:
        beacon = pair.announce(h.port, FIND, h.beacon)
    except OSError:
        beacon = None
    threading.Thread(target=rivals, args=(h, node.me), daemon=True).start()

    hub = node.hub
    o.begin = False
    talk = Talk(h, hub.view.get("events") or [])      # the page keeps its history
    h.tick = lambda: ui.poll("\n", lines=False)
    st = dict(phase="takeover" if role else "gather", work=None, problem=None, short=0.0, one=False)

    def news(text, **kw):
        talk.log = (talk.log + [dict(kw, at=time.time(), text=text)])[-60:]
    ui.on_note = news

    def model(a):
        if a["name"] not in fetch.CATALOG:
            return dict(error="There is no such model.")
        o.model, o.begin = a["name"], True    # when the answers that have begun are finished
        return {}

    def many(on):
        """Answer everyone at once, or one after the other."""
        h.many = on
        pair.save("settings.json", dict(many=on))
        if on and st["one"] and h.current and not o.model:
            o.model, o.begin = h.model, True  # it was loaded with room for a single conversation

    def take(msg, who, to):
        """From a person's computer, or from our own page."""
        t = msg["t"]
        try:
            if t == "job":
                talk.job(msg, who, to)
            elif t == "halt":
                talk.halt(msg["nid"], who)
            elif t == "mark":
                talk.mark(dict(msg["mark"]), msg["nid"], who)
            elif t == "look":                 # just connected
                talk.forget(who)
                to(dict(t="page", ev=dict(t="view", view=hub.view)))
            elif t == "do" and msg["a"]["do"] == "model":
                bad = model(msg["a"]).get("error")
                if bad:
                    to(dict(t="page", ev=dict(t="note", text=bad)))
        except (KeyError, TypeError, ValueError, AttributeError):
            pass                              # nonsense from another device changes nothing

    def act(a):
        do = a.get("do")
        if do == "allow":
            ui.calls.put(lambda: ui.reply(a.get("answer")))
        elif do == "remove":
            if not trusted:
                return dict(error="Only the original main computer can remove devices.")
            ui.calls.put(lambda: h.remove(str(a["name"])))
        elif do == "many":
            ui.calls.put(lambda: many(bool(a["on"])))
        elif do == "model":
            return model(a)
        elif do != "here":
            return node.ask(a)
        return {}
    mine = {}                                 # answers to what was typed in this window: [conversation, letters shown]

    def heard(m):
        """About the answers for this computer."""
        node.desk.heard(m)
        x = m["t"] == "live" and mine.get(m["nid"])
        if x:
            text = node.desk.parts.get(m["nid"], ((), ""))[1]
            print(text[x[1]:], end="", flush=True)
            x[1] = max(x[1], len(text))
    h.on_page, h.on_left, hub.far, hub.act = lambda w, m: take(m, w.uid, w.conn.send), talk.gone, h.tell, act
    screen = Screen(h, node, talk, st)
    ui.tick = screen.draw
    node.desk.meet(lambda m: take(m, h.uid, heard), name)

    def event(e):
        if e["kind"] == "fewer":
            return ui.notes.put(f"Less memory now, so there is room for {e['lanes']} answer{'s' if e['lanes'] > 1 else ''} at the same time instead of {e['was']}.")
        who = " and ".join(e["dead"]) if e.get("dead") else e.get("name", "")
        if e["kind"] == "loss":
            talk.mark(dict(kind="loss", who=who, secs=round(e["silent"] + e["recover"], 1), kept=e["from_mirror"], of=e["tokens"]))
        elif e["kind"] == "join":
            talk.mark(dict(kind="join", who=who))
            if h.had and h.many and not o.model and choose.lanes(h.model, [(d.info, h.is_local(d)) for d in here()], h.ctx) > len(h.lanes):
                o.model = h.model             # room for more again: load it anew once nobody waits for an answer
        screen.event = dict(kind=e["kind"], who=who, at=time.time())
        if e["kind"] == "loss":
            who = " and ".join(e["dead"]) or "a device"
            ui.notes.put(f"{who} disappeared. Recovered in {e['silent'] + e['recover']:.1f}s, "
                         f"{e['from_mirror']} of {e['tokens']} tokens of memory restored from copies.")
        elif e["kind"] == "join":
            ui.notes.put(f"{e['name']} is now helping; paused {e['pause']:.2f}s.")
        elif e["kind"] == "shift":
            ui.notes.put(f"Moved some work to {e['name']} for speed; paused {e['pause']:.2f}s.")
        else:
            ui.notes.put(f"A connection broke; rerouted in {e['recover']:.1f}s.")
    if not role:
        h.on_event = event                    # a takeover tells its own story first

    def on_wait():
        st["short"] = time.monotonic()
        if o.model:
            raise Switch
        line = ui.poll("\n")
        if line and not command(line):
            if line.strip() == "/model":
                raise Switch
            say("Waiting for memory. Reconnect or add a device, /model picks a smaller model, /quit stops.")
    h.on_wait = on_wait

    def invite():
        if not trusted:
            return say("New computers can be added again once the original main computer is back.")
        say("\nOn each other device, run:\n\n    raidllm join\n")
        say(f"and enter this code:  {spaced(node.pairing.code)}")
        say(f"(If it cannot find this device: raidllm join {net.my_ip()}:{h.port})")
        if not beacon:
            say("(Automatic finding is off: another program is using its port.)")
        old = [v["name"] for v in trusted.d["devices"].values()]
        if old:
            say(f"Already paired, no code needed: {', '.join(old)}")

    def here():
        return [d for d in list(h.known.values()) if not h.is_dead(d)]
    seen = {}

    def roll_call():
        h._collect()
        now = {d.id: d for d in here()}
        came, left = set(now) - set(seen), set(seen) - set(now)
        for i in came:
            say(f"  + {now[i].name}: {now[i].info['ram'] / 1e9:.1f} GB of memory free")
        for i in left:
            say(f"  - {seen[i]} left")
        seen.clear()
        seen.update({i: d.name for i, d in now.items()})
        return came or left

    def command(line):
        """Commands that work everywhere. True if handled."""
        word, _, rest = line.strip().partition(" ")
        if word == "/code":
            invite()
        elif word == "/remove" and not trusted:
            say("Only the original main computer can remove devices.")
        elif word == "/remove":
            say(f"{rest.strip()} removed." if h.remove(rest.strip()) else
                f"No paired device has that name. Paired: {', '.join(trusted.names().values()) or 'none'}")
        elif word in ("/many", "/one"):
            many(word == "/many")
            say("Everyone gets answers at the same time now." if h.many else "One person after the other now. Everyone else waits for their turn.")
        elif word in ("/quit", "/end"):
            o.end = word == "/end"
            raise EOFError
        else:
            return False
        return True

    def pick():
        """Ask which model to run, given who is here. Returns its name."""
        roll_call()
        while True:
            devices = [(d.info, h.is_local(d)) for d in here()]
            opts = choose.options(devices, h.ctx)
            st["phase"], o.begin = "pick", False
            best = choose.recommend(opts)
            say()
            say(choose.table(opts, best, devices))
            if o.model:
                want = next((x for x in opts if x["name"] == o.model), None)
                o.model = None
                if want and want["state"] != choose.NO:
                    return want["name"]
                say("\nThat model is not available here.")
                st["problem"] = "That model does not fit on these computers right now."
            if not best:
                say("\nNo model fits yet. Add a device or close some programs, then press Enter.")
                command(ui.wait(lambda: roll_call() or o.model) or "")
                continue
            i = opts.index(best) + 1
            print(f"\nType a number, or press Enter for {i}: ", end="", flush=True)
            line = ui.wait(lambda: roll_call() or o.model)
            if line is None or command(line):
                continue
            line = line.strip()
            if line and not (line.isdigit() and 0 < int(line) <= len(opts)):
                say("Please type one of the numbers.")
                continue
            c = opts[int(line) - 1] if line else best
            if c["state"] == choose.NO:
                say(f"{c['title']}: {c['why']}.")
                continue
            return c["name"]

    def prepare(model):
        """Download in the background so join requests still work."""
        out = []
        st.update(phase="download", problem=None, work=dict(name=fetch.CATALOG[model]["title"]))
        fetch.watch[0] = lambda label, got, size: st.update(work=dict(name=fetch.CATALOG[model]["title"], label=label, got=got, size=size))

        def go():
            try:
                if fetch.CATALOG[model]["guesser"]:
                    fetch.prepare(fetch.CATALOG[model]["guesser"])
                fetch.prepare(model)
                out.append(None)
            except BaseException as e:        # handed to the main thread
                out.append(e)
        threading.Thread(target=go, daemon=True).start()
        while not out:
            ui.poll("\n", lines=False)
            time.sleep(0.05)
        if out[0]:
            say(f"\n{out[0]}")
            st["problem"] = str(out[0])
        st["work"] = None
        return out[0] is None

    def ready_all():
        """Send the model out and begin as soon as enough devices are ready."""
        shown, told, t0 = {}, set(), time.monotonic()
        while True:
            h._collect()
            ds = here()
            for d in ds:
                if d.failed and d.id not in told:
                    told.add(d.id)
                    say(f"  {d.name} cannot help with this model: {d.failed}.")
                if d in h.spares and d.id not in told:
                    told.add(d.id)
                    say(f"  {d.name} is ready: room for {d.cap} of {h.ends.cfg.L} layers.")
                pct = None if d.progress is None or d.cap or d.failed else int(d.progress * 10) * 10
                if pct is not None and shown.get(d.id) != pct:
                    shown[d.id] = pct
                    say(f"  Sending the model to {d.name}: {pct}%")
            ui.poll(lines=False)
            todo = [d for d in ds if not d.cap and not d.failed]
            late = not any(h.is_local(d) for d in ds) and node.crashes <= 3 and time.monotonic() - t0 < 60
            if not late and not any(d.progress is None for d in todo):     # nobody is about to be ready, nor our own part still starting
                try:
                    h.begin()
                    for d in todo:
                        say(f"  {d.name} is still receiving the model and will start helping by itself.")
                    return True
                except NoRoom:
                    if not todo:
                        say("There is not enough free memory for this model right now.")
                        st["problem"] = "There is not enough free memory for this model right now."
                        return False
            time.sleep(0.05)

    def tokenizer(model):
        st["phase"] = "chat"
        t = Tokenizer.from_file(os.path.join(fetch.folder(model), "tokenizer.json"))
        return t.compile() if hasattr(t, "compile") else t

    def carry_on():
        """Take over: every answer goes on as soon as the computer it is for asks for it."""
        rep = role["rep"]
        talk.tok = tokenizer(rep["model"])
        screen.draw(True)
        h.resume(rep, role["gone"])
        kept = ", after rereading the conversations" if not h.events else f", {h.events[-1]['from_mirror']} of {h.events[-1]['tokens']} tokens of memory kept"
        h.on_event = event
        secs = time.monotonic() - role["t0"]
        say(f"Ready after {secs:.1f}s{kept}. Your own conversations are on your page.\n")
        news(f"{role['was']} left. {name} took over in {secs:.1f}s{kept}." if role["gone"] else
             f"The lead moved from {role['was']} to {name}.")
        screen.event = dict(kind="lead", who=role["was"], to=name, at=time.time())

    def set_up():
        while True:
            model = pick()
            if prepare(model):
                say("Loading...")
                st["phase"], st["one"] = "load", not h.many
                screen.draw(True)
                h.use(model, choose.lanes(model, [(d.info, h.is_local(d)) for d in here()], h.ctx) if h.many else 1)
                if ready_all():
                    show(h)
                    say("\nType a message. Commands: /model  /devices  /new  /code  /remove NAME  /one  /many  /quit  /end")
                    return tokenizer(model)

    try:
        if role:
            carry_on()
        else:
            say(f"{name} is the main computer.")
            invite()
            say("\nPress Enter when every device is listed.\n")
            while True:
                roll_call()
                line = ui.poll()
                if line is not None and not command(line) or o.begin or o.wait and len(seen) >= o.wait:
                    break
                if ui.eof and ui.lines.empty() and not o.wait:
                    h.close()
                    return None
                time.sleep(0.05)
            talk.tok = set_up()
        typed, prompt = None, True            # typed: the conversation of this window
        while True:
            try:
                for aid, (cid, _) in list(mine.items()):
                    n = node.chats.node(cid, aid)
                    if n and n["state"] in ("queued", "busy"):
                        continue
                    del mine[aid]
                    prompt = True
                    if n and n["state"] == "failed":
                        say(n["why"])
                    elif n and n.get("stats"):
                        x = n["stats"]
                        say(f"\n\n[{x['new']} tokens, {x['rate'] or 0} per second, first words after {x['first'] or 0}s]")
                if prompt and not mine:
                    print("\nyou> ", end="", flush=True)
                    prompt = False
                line = ui.poll("\n", lines=not mine)
                busy = talk.step(start=not o.model)
                if busy:
                    h.step(0.05)
                elif o.model:
                    raise Switch
                else:
                    h.idle()                  # stay healthy while everyone thinks
                    talk.rest()
                    if line is None:
                        if ui.eof and ui.lines.empty() and not talk.queue:
                            raise EOFError
                        time.sleep(0.02)
                if line is None:
                    continue
                prompt = True
                if not line.strip() or command(line):
                    continue
                if line.strip() == "/devices":
                    show(h)
                elif line.strip() == "/new":
                    typed = None
                elif line.strip() == "/model":
                    raise Switch
                elif line.strip().startswith("/"):
                    say("Commands: /model  /devices  /new  /code  /remove NAME  /one  /many  /quit  /end")
                else:
                    typed, aid = typed if typed in node.chats.d else secrets.token_hex(8), secrets.token_hex(8)
                    mine[aid] = [typed, 0]
                    bad = node.ask(dict(do="send", cid=typed, parent=(node.chats.d.get(typed) or {}).get("leaf"),
                                        uid=secrets.token_hex(8), aid=aid, text=line, taste="exact")).get("error")
                    if bad:
                        del mine[aid]
                        say(bad)
            except Switch:
                talk.stop_all()
                talk.tok, prompt = set_up(), True
    except Moved as e:
        to = {k: e.args[0][k] for k in ("uid", "name", "addr")}
        say(f"\nThe lead has moved to {to['name']}. This computer keeps helping.")
        h.step_down(to)
        return dict(to=to)
    except (EOFError, KeyboardInterrupt) as e:
        heir = None if getattr(o, "end", False) else next(iter(h._ranked()), None)
        if heir:                              # we leave, the others go on
            say(f"\n{heir.name} leads from now on. (/end would have stopped it for everyone.)")
            h.step_down(dict(uid=heir.uid, name=heir.name, addr=heir.addr))
        else:
            h.close()
        if isinstance(e, KeyboardInterrupt):
            raise
    except BaseException:
        h.close()
        raise
    finally:
        h.stop, hub.far = True, None
        node.desk.left(name, True)
        ui.tick, ui.on_note = lambda: None, lambda text: node.hub.set_mine(note=dict(at=time.time(), text=text))
        if beacon:
            beacon.close()
    return None


def rivals(h, me):
    """After a split network heals there can be two leaders: the weaker one yields."""
    from . import pair
    from .succession import strength
    while not h.stop:
        time.sleep(2)
        mine = h.beacon()
        if h.stop or not h.current or h.moved or (mine["steady"] and mine["machines"] > 1):
            continue
        for f in pair.look(FIND, 0.6, h.cluster, every=True):
            if f["uid"] != h.uid and me.trusts(f["uid"]) and not h.stop:
                if strength(f) > strength(h.beacon()):
                    h.moved = f
                elif f["term"] >= h.term:
                    h.term = f["term"] + 1


def facts(h):
    """What would happen if one of the devices left now."""
    everyone, L = h.devs + h.spares, h.ends.cfg.L

    def short(d):
        if h.every:                           # an expert model runs with half of it on disks
            return sum(x.room for x in everyone if x is not d) < L * (everyone[0].dense + len(h.every) / L * everyone[0].size) / 2
        return sum(x.cap for x in everyone if x is not d) < L
    sole, copied = h.alone() if h.every and len(everyone) > 1 else ({}, 1)
    lost = [d.name for d in everyone if not h.is_local(d) and short(d)] if len(h.devs) > 1 else []
    me = next((d for d in everyone if h.is_local(d)), None)
    return dict(lost=lost, slow=[d.name for d in h.exposed if not h.is_local(d) and d.name not in lost] if len(h.devs) > 1 else [],
                able=[w.name for w in h._able()], short=short(me), copied=round(copied, 2), experts=bool(h.every),
                sole=[h.door.name if h.is_local(d) else n for n, d in sole.items()], disk=round(h.short / max(len(h.every), 1), 2),
                reread=me in h.exposed or me in h.devs and len(h.devs) == 1)


class Screen:
    """Describes the state of everything for the chat page, a few times a second."""

    def __init__(self, h, node, talk, st):
        self.h, self.node, self.talk, self.st, self.event = h, node, talk, st, None
        self.due, self.opts, self.key = 0.0, [], None

    def draw(self, now=False):
        if not now and time.monotonic() < self.due:
            return
        self.due = time.monotonic() + 0.2
        h, node, ui = self.h, self.node, self.node.ui
        node.hub.set_view(self.view())
        node.desk.mind()
        left = ui.now and max(0, round(ui.now["end"] - time.monotonic(), -1))
        t = node.door.trusted
        node.hub.set_mine(lead=True, away=False, able=True, original=h.original,
                          code=spaced(node.pairing.code) if t else None,
                          join=f"raidllm join {'%s:%s' % (self.ip(), h.port)}" if t else None,
                          paired=sorted(v["name"] for v in t.d["devices"].values()) if t else None,
                          ask=dict(name=ui.now["name"], ip=ui.now["ip"], left=left) if ui.now else None)

    _ip = None

    def ip(self):
        from . import net
        self._ip = self._ip or net.my_ip()
        return self._ip

    def view(self):
        from . import choose, fetch
        from .head import fits, heirs
        h, talk, st = self.h, self.talk, self.st
        known = [d for d in list(h.known.values()) if not h.is_dead(d)]
        able = {w.uid for w in h._able()}
        key = [(d.id, d.info.get("ram"), sorted(d.info.get("stored", {}))) for d in known if d.info]
        if known and all(d.info for d in known) and (key, st["phase"]) != self.key:
            self.key = key, st["phase"]
            opts = choose.options([(d.info, h.is_local(d)) for d in known], h.ctx, running=h.model if h.current else None)
            best = choose.recommend(opts)
            self.opts = [dict({k: o.get(k) for k in ("name", "title", "note", "state", "why", "speed", "safe", "ready", "download", "need", "uses")},
                              best=o is best) for o in opts]
        model = st["phase"] in ("chat", "takeover") and h.current and fetch.CATALOG[h.model]
        devs = h.devs if model else []

        def one(d):
            hs = heirs(devs, devs.index(d), h.spares) if d in devs else []
            return dict(uid=d.uid, name=h.names.get(d.uid) or (h.door.name if h.is_local(d) else d.name), lead=h.is_local(d),
                        lo=d.lo, hi=d.hi, cap=d.cap if d.fit is None else min(d.cap, d.fit), experts=round(len(d.ram) / len(h.every), 2) if h.every else None, ram=d.info.get("ram"), direct=d.direct,
                        card=(d.info.get("card") or {}).get("name"), fast=min(d.n, d.fast), able=d.uid in able,
                        failed=d.failed or None, got=round(d.progress, 2) if d.progress is not None and not d.cap else None,
                        heirs=[[x.uid, a, b] for x, a, b in hs] if fits(hs) else [])
        return dict(phase="memory" if time.monotonic() - st["short"] < 0.6 else st["phase"], work=st["work"], problem=st["problem"],
                    leader=dict(uid=h.uid, name=h.door.name, original=h.original), term=h.term, cluster=h.cluster, ctx=h.ctx,
                    model=dict(name=h.model, title=model["title"], thinks=bool(model["prefix"]), L=model["shape"]["L"]) if model else None,
                    devices=[one(d) for d in devs] + [one(d) for d in known if d not in devs],
                    risk=facts(h) if model and h.ends and devs else None, opts=self.opts,
                    many=h.many, lanes=len(h.lanes), busy=len(talk.now), waiting=len(talk.queue), events=talk.log, event=self.event)


def show(h):
    say("Devices, in order:")
    for d in h.devs:
        n = min(d.n, d.fast)
        card = f"{'all' if n == d.n else n} on its graphics card, " if n else ""
        say(f"  {d.name}: layers {d.lo + 1}-{d.hi}, {card}sends {'direct' if d.direct else 'relayed through this device'}")
    for d in h.spares:
        say(f"  {d.name}: " + (f"holds {len(d.ram)} of {len(h.every)} groups of experts" if d.ram else "keeps a copy, ready to step in" if d in getattr(h, "standing", ()) else "standing by"))
    for d in list(h.known.values()):
        if not d.cap and not d.failed and not h.is_dead(d):
            say(f"  {d.name}: receiving the model, {100 * (d.progress or 0):.0f}% done")
    f = facts(h)
    lost, slow, able = f["lost"], f["slow"], f["able"]
    if f["disk"]:
        say(f"  {f['disk']:.0%} of the experts do not fit in anyone's memory and are read from disk, which is slower.")
    if f["sole"]:
        say(f"  Copying experts: {f['copied']:.0%} are on two computers. Until all are, {' and '.join(f['sole'])} should stay.")
    if len(h.devs) > 1:
        if lost:
            say(f"  Without {' or '.join(lost)} this model no longer fits: answers would wait until it is back.")
        if slow:
            say(f"  If {' or '.join(slow)} leaves, the conversation is read again first, which takes longer.")
        if not lost + slow + f["sole"]:
            say("  Any one of the other devices can vanish mid-answer.")
    else:
        say("  Only one device is needed for this model right now.")
    if not able:
        say("  This one has to stay on until another device has a full copy and memory to spare.")
    elif f["short"]:
        say(f"  If this one leaves, {' or '.join(able)} takes over, but can only answer once there is enough memory again.")
    else:
        say(f"  This one can vanish too: {' or '.join(able)} would take over"
            + (", after rereading the conversation." if f["reread"] else "."))


if __name__ == "__main__":
    main()
