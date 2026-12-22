"""raidllm: run one model across your devices.

  raidllm start      on the main device, the one you will type on
  raidllm join       on every other device
"""
import argparse, os, platform, queue, secrets, socket, subprocess, sys, threading, time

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
    j.add_argument("--local", action="store_true", help=argparse.SUPPRESS)
    sp.add_parser("forget", help="make this device forget every main device it paired with")
    o = a.parse_args()
    sys.stdout.reconfigure(errors="replace")   # some Windows consoles lack characters
    try:
        dict(join=join, start=start, forget=forget)[o.cmd](o)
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
        found = pair.look(FIND, 3)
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


def join(o):
    say("Starting...")
    import torch
    from . import pair
    from .worker import serve
    torch.set_num_threads(o.threads or cores())
    if o.local:                               # the main device's own helper
        id, key, port = os.environ["RAIDLLM_LOCAL"].split(":")
        return serve(lambda: (("127.0.0.1", int(port)), True), id, bytes.fromhex(key), "the main device", once=True)
    known = pair.load("known.json", {})
    if o.pair or not known:
        r = first_time(o)
        known = {r["cluster"]: r}

    # several main devices may be known: take whichever is on now
    here = None
    if len(known) > 1:
        here = next((known[f["cluster"]] for f in pair.look(FIND) if f["cluster"] in known), None)
    r = here or list(known.values())[-1]

    def find():
        f = next((f for f in pair.look(FIND, 1.5, r["cluster"]) if f["cluster"] == r["cluster"]), None)
        if f and f["addr"] != r["addr"]:
            r["addr"] = f["addr"]             # it moved
            if not r["once"]:
                pair.remember(r)
        return (f or r)["addr"], bool(f)
    serve(find, r["id"], bytes.fromhex(r["key"]), r["main"], say=say)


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
    import torch
    from tokenizers import Tokenizer
    from . import choose, fetch, net, pair, q4
    from .head import Head, NoRoom

    os.makedirs(fetch.HOME, exist_ok=True)
    helper = 1 if o.no_work else max(1, cores() // 2)
    mine = max(1, cores() if o.no_work else cores() - helper)
    torch.set_num_threads(mine)
    q4.warmup(mine)
    ui, me = Console(), None
    trusted = pair.Trusted()
    name = pair.clean((platform.node() or socket.gethostname()).split(".")[0])
    local = None if o.no_work else ("This device", secrets.token_hex(16), secrets.token_hex(32))
    quiet = [True]

    def on_code(code):
        if not quiet[0]:
            ui.notes.put(f"The code is now {spaced(code)}")
    pairing = pair.Pairing(trusted, name, ui.approve, on_code)
    quiet[0] = False
    h = Head(trusted, local, o.port, o.context, timeout=o.timeout, say=ui.notes.put, pairing=pairing.handle)
    try:
        beacon = pair.announce(h.port, FIND, dict(name=name, cluster=trusted.d["cluster"]))
    except OSError:
        beacon = None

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
    h.on_event = event

    def on_wait():
        line = ui.poll("\n")
        if line and not command(line):
            if line.strip() == "/model":
                raise Switch
            say("Waiting for memory. Reconnect or add a device, /model picks a smaller model, /quit stops.")
    h.on_wait = on_wait

    def invite():
        say("\nOn each other device, run:\n\n    raidllm join\n")
        say(f"and enter this code:  {spaced(pairing.code)}")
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
            opts = choose.options(devices, o.context)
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

    def set_up():
        while True:
            model = pick()
            if prepare(model):
                say("Loading...")
                h.use(model)
                if ready_all():
                    show(h)
                    t = Tokenizer.from_file(os.path.join(fetch.folder(model), "tokenizer.json"))
                    say("\nType a message. Commands: /model  /devices  /new  /code  /remove NAME  /quit")
                    return t.compile() if hasattr(t, "compile") else t

    try:
        if local:
            env = dict(os.environ, RAIDLLM_LOCAL=f"{local[1]}:{local[2]}:{h.port}")
            me = subprocess.Popen([sys.executable, "-m", "raidllm", "join", "--local", "--threads", str(helper)],
                                  env=env, stdout=subprocess.DEVNULL)
        say(f"{name} is the main device.")
        invite()
        say("\nPress Enter when every device is listed.\n")
        while True:
            roll_call()
            line = ui.poll()
            if line is not None and not command(line) or o.wait and len(seen) >= o.wait:
                break
            if ui.eof and ui.lines.empty() and not o.wait:
                return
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
                    chat = []
                elif line.strip() == "/model":
                    raise Switch
                elif line.strip().startswith("/"):
                    say("Commands: /model  /devices  /new  /code  /remove NAME  /quit")
                else:
                    chat = answer(h, ui, tok, chat, line)
            except Switch:
                tok, chat = set_up(), []
    except EOFError:
        pass
    finally:
        h.close()
        if beacon:
            beacon.close()
        if me:
            me.terminate()


def answer(h, ui, tok, chat, line):
    from . import fetch
    chat = chat + tok.encode(("\n" if chat else "") + f"<|im_start|>user\n{line}<|im_end|>\n<|im_start|>assistant\n"
                             + fetch.CATALOG[h.model]["prefix"], add_special_tokens=False).ids
    if len(chat) > h.ctx - 200:
        say("This conversation is full. Type /new to start another.")
        return []
    got, shown = [], [""]

    def emit(ts):
        got.extend(t for t in ts if t != h.eos)
        text = tok.decode(got)
        if not text.endswith("\ufffd"):       # wait for the rest of a character
            print(text[len(shown[0]):], end="", flush=True)
            shown[0] = text
    out = h.generate(chat, 1000, emit=emit, hook=lambda h: ui.poll("\n", lines=False))
    s = max(h.t_end - h.t_start, 1e-6)
    say(f"\n\n[{len(out)} tokens, {len(out) / s:.1f} per second, first words after "
        f"{h.stamps[0] - h.t_start + h.t_prefill:.1f}s]")
    return chat + out


def show(h):
    say("Devices, in order:")
    for d in h.devs:
        say(f"  {d.name}: layers {d.lo + 1}-{d.hi}, sends {'direct' if d.direct else 'relayed through this device'}")
    for d in h.spares:
        say(f"  {d.name}: standing by")
    for d in list(h.known.values()):
        if not d.cap and not d.failed and not h.is_dead(d):
            say(f"  {d.name}: receiving the model, {100 * (d.progress or 0):.0f}% done")
    if len(h.devs) > 1:
        lost = [d.name for d in h.devs + h.spares if not h.is_local(d) and
                sum(x.cap for x in h.devs + h.spares if x is not d) < h.ends.cfg.L]
        slow = [d.name for d in h.exposed if d.name not in lost]
        if lost:
            say(f"  Without {' or '.join(lost)} this model no longer fits: answers would wait until it is back.")
        if slow:
            say(f"  If {' or '.join(slow)} leaves, the conversation is read again first, which takes longer.")
        say("  Any one of the other devices can vanish mid-answer. This one has to stay on." if not lost + slow else
            "  This device has to stay on.")
    else:
        say("  Only one device is needed for this model right now.")


if __name__ == "__main__":
    main()
