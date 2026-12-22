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
    j = sp.add_parser("join", help="add this device to a cluster")
    j.add_argument("address", nargs="?", help="only needed if the main device is not found by itself")
    j.add_argument("--code", help="the 6 digits shown on the main device (asked for if left out)")
    j.add_argument("--pair", action="store_true", help="pair again, or with a different main device")
    j.add_argument("--name", default=(platform.node() or socket.gethostname()).split(".")[0])
    j.add_argument("--threads", type=int, default=0)
    sp.add_parser("forget", help="make this device forget every main device it paired with")
    k = sp.add_parser("helper")               # started by the two above
    k.add_argument("--threads", type=int, default=0)
    o = a.parse_args()
    sys.stdout.reconfigure(errors="replace")   # some Windows consoles lack characters
    try:
        dict(join=join, start=start, forget=forget, helper=helper)[o.cmd](o)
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

    def __init__(self, o, name, me, threads, trusted=None, local=None, pairing=None, port=0):
        import torch
        from . import q4
        from .succession import Door, Standby
        mine = max(1, cores() // 2)
        torch.set_num_threads(mine)
        q4.warmup(mine)
        self.o, self.name, self.me, self.run = o, name, me, secrets.token_hex(8)
        self.ui, self.leading, self.child, self.threads = Console(), False, None, threads
        self.closing, self.crashes = False, 0
        self.door = Door(me.uid, name, me.cluster, port, trusted, local, pairing,
                         on_bad=lambda ip: self.ui.notes.put(f"Refused a device at {ip} that is not paired."))
        self.standby = Standby(me, self.door, self.run, say=self.ui.notes.put)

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
    node = Node(o, r["name"], me, o.threads or cores())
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
        told, able = False, False
        while not sb.left:
            line = ui.poll()
            remember()
            if able and not sb.able:
                able = False
                say("This computer can no longer take over: too little free memory.")
            if sb.able and sb.rep and not able:
                able = True
                say(f"This computer can now take over if {cand['name']} leaves. Type /here to chat from here.")
            word = (line or "").strip()
            if word == "/quit" or line is None and ui.eof and sys.stdin and sys.stdin.isatty():
                return None
            if word == "/here":
                sb.conn.send(dict(t="lead"))
            elif word == "/devices" and sb.rep:
                for x in sb.rep["layout"]:
                    say(f"  {x['name']}: layers {x['lo'] + 1}-{x['hi']}")
            elif word:
                say(f"The chat is on {cand['name']}. Commands here: /here  /devices  /quit")
            time.sleep(0.02)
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
class Switch(Exception):
    """The person wants another model."""


class Console:
    """One keyboard shared by chat and by devices asking to join."""

    def __init__(self):
        self.notes, self.lines, self.ask, self.now = queue.Queue(), queue.Queue(), queue.Queue(), None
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
        while not self.notes.empty():
            say(f"{pre}[{self.notes.get()}]")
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
            self.now["answer"].put(a)
            self.now = None
        else:
            self._question()
        return None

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
        "\nThe chat is moving to this computer...")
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
    o, ui, name, node.leading = node.o, node.ui, node.name, True
    trusted = node.door.trusted
    o.model, o.wait = getattr(o, "model", None), getattr(o, "wait", 0)
    try:
        beacon = pair.announce(h.port, FIND, h.beacon)
    except OSError:
        beacon = None
    threading.Thread(target=rivals, args=(h, node.me), daemon=True).start()

    def event(e):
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
        elif word == "/quit":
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
            best = choose.recommend(opts)
            say()
            say(choose.table(opts, best, devices))
            if o.model:
                want = next((x for x in opts if x["name"] == o.model), None)
                o.model = None
                if want and want["state"] != choose.NO:
                    return want["name"]
                say("\nThat model is not available here.")
            if not best:
                say("\nNo model fits yet. Add a device or close some programs, then press Enter.")
                command(ui.wait(roll_call) or "")
                continue
            i = opts.index(best) + 1
            print(f"\nType a number, or press Enter for {i}: ", end="", flush=True)
            line = ui.wait(roll_call)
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

        def go():
            try:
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
        return out[0] is None

    def ready_all():
        """Send the model out and begin as soon as enough devices are ready."""
        shown, told = {}, set()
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
            if not any(d.progress is None for d in todo):     # nobody is about to be ready
                try:
                    h.begin()
                    for d in todo:
                        say(f"  {d.name} is still receiving the model and will start helping by itself.")
                    return True
                except NoRoom:
                    if not todo:
                        say("There is not enough free memory for this model right now.")
                        return False
            time.sleep(0.05)

    def tokenizer(model):
        t = Tokenizer.from_file(os.path.join(fetch.folder(model), "tokenizer.json"))
        return t.compile() if hasattr(t, "compile") else t

    def carry_on():
        """Show the conversation so far and finish the answer that was cut off."""
        tok, rep = tokenizer(role["rep"]["model"]), role["rep"]
        chat, turn = list(rep["T"]), rep["turn"]
        h.resume(rep, role["gone"])
        kept = ", after rereading the conversation" if not h.events else f", {h.events[-1]['from_mirror']} of {h.events[-1]['tokens']} tokens of memory kept"
        h.on_event = event
        say(f"Ready after {time.monotonic() - role['t0']:.1f}s{kept}.\n")
        if turn["state"] == "new":
            chat = []
        recall(tok, chat, turn["state"] == "busy", fetch.CATALOG[h.model]["prefix"])
        if turn["state"] == "busy":
            chat = stream(h, ui, tok, chat[:turn["start"]], chat[turn["start"]:], turn["goal"])
        return tok, chat

    def set_up():
        while True:
            model = pick()
            if prepare(model):
                say("Loading...")
                h.use(model)
                if ready_all():
                    show(h)
                    say("\nType a message. Commands: /model  /devices  /new  /code  /remove NAME  /quit")
                    return tokenizer(model)

    try:
        if role:
            tok, chat = carry_on()
        else:
            say(f"{name} is the main computer.")
            invite()
            say("\nPress Enter when every device is listed.\n")
            while True:
                roll_call()
                line = ui.poll()
                if line is not None and not command(line) or o.wait and len(seen) >= o.wait:
                    break
                if ui.eof and ui.lines.empty() and not o.wait:
                    h.close()
                    return None
                time.sleep(0.05)
            tok, chat = set_up(), []
        while True:
            print("\nyou> ", end="", flush=True)
            try:
                line = ui.wait(h.idle)        # stay healthy while you think
                if command(line) or not line.strip():
                    continue
                if line.strip() == "/devices":
                    show(h)
                elif line.strip() == "/new":
                    chat, h.turn = [], dict(state="new")
                elif line.strip() == "/model":
                    raise Switch
                elif line.strip().startswith("/"):
                    say("Commands: /model  /devices  /new  /code  /remove NAME  /quit")
                else:
                    chat = answer(h, ui, tok, chat, line)
            except Switch:
                tok, chat = set_up(), []
    except Moved as e:
        to = {k: e.args[0][k] for k in ("uid", "name", "addr")}
        say(f"\nThe chat has moved to {to['name']}. This computer keeps helping.")
        h.step_down(to)
        return dict(to=to)
    except EOFError:
        h.close()
    except BaseException:
        h.close()
        raise
    finally:
        h.stop = True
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


def recall(tok, ids, busy, prefix):
    """Print a conversation from its tokens."""
    turns = tok.decode(ids, skip_special_tokens=False).split("<|im_start|>")[1:]
    for i, t in enumerate(turns):
        who, _, text = t.partition("\n")
        text = text.removeprefix(prefix).split("<|im_end|>")[0]
        last = busy and i == len(turns) - 1
        print(f"you> {text}\n" if who == "user" else text + ("" if last else "\n\n"), end="", flush=True)


def answer(h, ui, tok, chat, line):
    from . import fetch
    chat = chat + tok.encode(("\n" if chat else "") + f"<|im_start|>user\n{line}<|im_end|>\n<|im_start|>assistant\n"
                             + fetch.CATALOG[h.model]["prefix"], add_special_tokens=False).ids
    if len(chat) > h.ctx - 200:
        say("This conversation is full. Type /new to start another.")
        return []
    return stream(h, ui, tok, chat, [], 1000)


def stream(h, ui, tok, prompt, done, goal):
    """Print an answer as it is made. done: what was already answered elsewhere."""
    h.turn = dict(state="busy", start=len(prompt), goal=goal)
    got = [t for t in done if t != h.eos]
    shown = [tok.decode(got) if got else ""]

    def emit(ts):
        got.extend(t for t in ts if t != h.eos)
        text = tok.decode(got)
        if not text.endswith("\ufffd"):       # wait for the rest of a character
            print(text[len(shown[0]):], end="", flush=True)
            shown[0] = text
    out = h.generate(prompt + done, goal - len(done), emit=emit, hook=lambda h: ui.poll("\n", lines=False))
    s = max(h.t_end - h.t_start, 1e-6)
    say(f"\n\n[{len(out)} tokens, {len(out) / s:.1f} per second, first words after "
        f"{h.stamps[0] - h.t_start + h.t_prefill:.1f}s]")
    h.turn = dict(state="idle")
    return prompt + done + out


def show(h):
    say("Devices, in order:")
    for d in h.devs:
        say(f"  {d.name}: layers {d.lo + 1}-{d.hi}, sends {'direct' if d.direct else 'relayed through this device'}")
    for d in h.spares:
        say(f"  {d.name}: standing by")
    for d in list(h.known.values()):
        if not d.cap and not d.failed and not h.is_dead(d):
            say(f"  {d.name}: receiving the model, {100 * (d.progress or 0):.0f}% done")
    everyone, L = h.devs + h.spares, h.ends.cfg.L

    def short(d):
        return sum(x.cap for x in everyone if x is not d) < L
    if len(h.devs) > 1:
        lost = [d.name for d in everyone if not h.is_local(d) and short(d)]
        slow = [d.name for d in h.exposed if not h.is_local(d) and d.name not in lost]
        if lost:
            say(f"  Without {' or '.join(lost)} this model no longer fits: answers would wait until it is back.")
        if slow:
            say(f"  If {' or '.join(slow)} leaves, the conversation is read again first, which takes longer.")
        if not lost + slow:
            say("  Any one of the other devices can vanish mid-answer.")
    else:
        say("  Only one device is needed for this model right now.")
    able, me = [w.name for w in h._able()], next((d for d in everyone if h.is_local(d)), None)
    if not able:
        say("  This one has to stay on until another device has a full copy and memory to spare.")
    elif short(me):
        say(f"  If this one leaves, {' or '.join(able)} keeps the chat, but can only answer once there is enough memory again.")
    else:
        say(f"  This one can vanish too: {' or '.join(able)} would take over"
            + (", after rereading the conversation." if me in h.exposed or me in h.devs and len(h.devs) == 1 else "."))


if __name__ == "__main__":
    main()
