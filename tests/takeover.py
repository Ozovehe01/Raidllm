"""The main device leaves. Every device is a full 'raidllm' program with its own home.
usage: RAIDLLM_HOME=... [MODEL=...] python tests/takeover.py SCENARIO
Someone at Desk asks a question on their page. While the answer is written:
  main     the main device is killed; another finishes the answer, then the old one returns and leads again
  chain    the main device and then its replacement are killed during one answer
  here     the lead is moved to another device, on request
  sleep    the main device is suspended, replaced, and wakes up
  quit     the main device leaves on purpose: another goes on with the answer
  card     the main device has the only graphics card (a pretended one) and does most of the work; it is killed
  over     the main device ends the session for everyone: nobody takes over
  small    one helper has too little memory to lead: it must say so and never be chosen
  crash    only the computing half of a helper dies: it is started again and helps again
  short    without the main device the model no longer fits: the answer waits, and goes on when it returns
  early    (OWN=1, an expert model) the main device leaves before the experts were copied: the answer goes on when it returns
  split    a helper loses its network for a while: it must not steal the lead for good
  cut      the main device loses its network for a while: the others go on, and it joins them again
With NET=1 (Linux, as root, needs 'ip') every device gets its own network with its own
address and Wi-Fi-like delay. split and cut need it. With OWN=1 the helpers start with empty disks."""
import atexit, json, os, random, re, secrets, shutil, signal, subprocess, sys, tempfile, time
from pc import Pc, crashed, step
what = sys.argv[1]
MODELS, BASE = os.path.join(os.environ["RAIDLLM_HOME"], "models"), tempfile.mkdtemp(prefix="raidllm-test-")
MODEL, FIND, PORT = os.environ.get("MODEL", "smollm2-1.7b"), random.randrange(20000, 30000), random.randrange(30000, 40000)
TINY = MODEL.startswith(("clone", "deepling", "smollm2-135m")); ENDS = ("done", "stopped") if TINY else ("done",)       # the stand-in talks until its memory is full, and knows little
if MODEL == "smollm2-135m":                   # not on the menu, because it only guesses for a larger one
    from raidllm import fetch
    p = os.path.join(os.environ["RAIDLLM_HOME"], "catalog.json"); had = json.load(open(p)) if os.path.exists(p) else {}
    if MODEL not in had: os.makedirs(os.path.dirname(p), exist_ok=True); json.dump(dict(had, **{MODEL: dict(fetch.CATALOG[MODEL], hidden=False)}), open(p, "w"))
Q = "Describe a morning at a market in about 100 words."
NET, NS = os.environ.get("NET") or what in ("split", "cut"), f"r{random.randrange(10**4)}"
def sh(c): subprocess.run(c, shell=True, check=True)
if NET:
    sh(f"ip link add {NS} type bridge && ip link set {NS} up")
def plug(i):
    n = f"{NS}n{i}"; sh(f"ip netns add {n} && ip link add {n}h type veth peer name {n}c && ip link set {n}h master {NS} up && ip link set {n}c netns {n}")
    sh(f"ip netns exec {n} sh -c 'ip addr add 10.77.0.{i + 1}/24 dev {n}c && ip link set {n}c up && ip link set lo up && ip route add default dev {n}c'")
@atexit.register
def unplug():
    if NET:
        for i in range(3): subprocess.run(f"ip netns del {NS}n{i}; ip link del {NS}n{i}h", shell=True, stderr=subprocess.DEVNULL)
        subprocess.run(f"ip link del {NS}", shell=True, stderr=subprocess.DEVNULL)
def cable(p, up): sh(f"ip link set {p.ns}h {'up' if up else 'down'}")
signal.signal(signal.SIGTERM, lambda *a: sys.exit("stopped from outside"))
cluster = secrets.token_hex(8); pcs = {}; trusted = dict(cluster=cluster, devices={})
def add(i, name, args):
    ram = {"small": "0.5" if name == "Desk" else "6", "short": "2.0", "chain": "4.5" if name == "Desk" else "5.5", "split": "4.5"}.get(what, os.environ.get("RAM", "3"))
    if NET: plug(i)
    pcs[name] = Pc(name, args, {i}, BASE, ns=f"{NS}n{i}" if NET else None, models=None if os.environ.get("OWN") and i else MODELS, RAIDLLM_FIND_PORT=str(FIND), RAIDLLM_PAGE_PORT=str(PORT + 100), RAIDLLM_LAT_MS="2" if NET else "0", **({} if ram == "0" else {"RAIDLLM_RAM_GB": ram}), **({"RAIDLLM_MBPS": "80" if MODEL == "deepling" else "250"} if what == "early" else {}), RAIDLLM_GPU="pretend:4" if what == "card" and name == "Main" else "off")
add(0, "Main", ["start", "--port", str(PORT), "--wait", "3", "--model", MODEL, "--context", os.environ.get("CTX", "2048")])
for i, n in enumerate(("Desk", "Lap")):
    id, key = ("f0"[i]) + secrets.token_hex(16)[1:], secrets.token_hex(32); trusted["devices"][id] = dict(name=n, key=key, since=0)      # with equal room the lower one leads next: Lap
    add(i + 1, n, ["join", "--threads", "1"])
    json.dump({cluster: dict(id=id, key=key, name=n, main="Main", cluster=cluster, once=False, addr=["10.77.0.1" if NET else "127.0.0.1", PORT])}, open(pcs[n].home + "/known.json", "w"))
json.dump(trusted, open(pcs["Main"].home + "/trusted.json", "w"))
main, desk, lap = pcs.values()
def leader(*c, sign="Ready after"):
    end = time.monotonic() + 40
    while time.monotonic() < end:
        for p in c:
            if re.search(sign, p.text): return p, [x for x in c if x is not p]
        time.sleep(.01)
    raise SystemExit("nobody took over")
try:
    for p in pcs.values(): p.on()
    for p in pcs.values(): p.open()
    main.see("\nyou> ", 90); desk.see("too little free memory" if what == "small" else "can now take over", 60); lap.see("can now take over", 60); os.environ.get("OWN") and what != "early" and main.see("Every expert is now on two computers", 90); step("three devices ready" + (", Desk says it cannot take over" if what == "small" else "")); desk.until(lambda: desk.view.get("phase") == "chat")
    cid, nid = desk.send(Q if what != "over" else "Hi")
    if what == "over":
        desk.done(cid, nid); main.type("/end"); desk.see("session was ended"); time.sleep(4); assert "taking over" not in desk.text + lap.text; step("ended on purpose: nobody took over"); raise SystemExit(0)
    said = desk.words(nid, 25); t = time.monotonic()
    if what == "split":
        cable(lap, False); leader(lap); step("helper cut off, thinks it must lead: " + lap.see(r"Ready after[^\n]*").group())
        main.see("Lap disappeared", 20); time.sleep(3); assert "has moved" not in main.text; cable(lap, True); step("network back")
        lap.see("lead has moved to|main computer now", 40); step("the helper stepped back by itself"); lap.see("can now take over.*can now take over", 60)
        desk.done(cid, nid, "done", t=120); assert "has moved" not in main.text; step("main device kept the lead and finished the answer"); new, rest = main, []
    elif what == "cut": cable(main, False); new, rest = leader(desk, lap)
    elif what == "crash":
        kid = int(subprocess.run(["pgrep", "-g", str(desk.p.pid), "-f", "raidllm helper"], capture_output=True, text=True).stdout.split()[0]); os.kill(kid, signal.SIGKILL)
        main.see("Desk disappeared", 20); step("half of Desk is gone, main went on"); main.see("Desk is now helping", 60); step("started again and helping"); assert "Traceback" not in desk.text; new, rest = main, []
    elif what == "short":
        main.kill(); new, rest = leader(desk, lap, sign="Not enough memory left"); step(f"{new.name} leads and waits for memory"); time.sleep(3); assert "Ready after" not in new.text
        main.on(); main.see("has been looking after your session", 30); step("main device is back")
    elif what == "early":
        main.kill(); new, rest = leader(desk, lap, sign="only on a computer that left"); step(f"{new.name} leads and says what is missing"); time.sleep(3)
        main.on(); new.see("experts are here again", 60); step("main device is back with the missing experts")
    elif what == "here": lap.type("/here"); new, rest = leader(lap)[0], [desk]
    elif what == "quit": main.type("/quit"); new, rest = leader(desk, lap); main.see("leads from now on"); main.p.wait(20); assert main.p.returncode == 0; step("the main device is gone, politely")
    elif what == "sleep": main.sleep(); new, rest = leader(desk, lap)
    else: main.kill(); new, rest = leader(desk, lap)
    if what not in ("split", "crash"): step(f"{new.name} is main, {time.monotonic() - t:.1f}s after the event: " + new.see(r"Ready after[^\n]*").group())
    if what == "card": assert int(re.search(r"(\d+) of \d+ tokens of memory kept", new.text)[1]) > 40, "the copies were not used"
    if what == "chain":
        assert new is lap; said = desk.words(nid, len(desk.live[nid].split()) + 25); step(f"longest silence so far {desk.gap(nid):.1f}s"); t = time.monotonic(); new.kill(); new, rest = leader(rest[0])
        step(f"{new.name} is main, {time.monotonic() - t:.1f}s after the second loss: " + new.see(r"Ready after[^\n]*").group())
    if what == "small": assert new is lap and "can now take over" not in desk.text; step("only the device with enough memory was chosen")
    if what == "cut":
        time.sleep(3); cable(main, True); main.see("lead has moved to", 30); step("network back: old main saw it was outnumbered and joined the others"); main.see("can now take over", 60)
    if what == "sleep":
        main.wake(); main.see("lead has moved to", 30); step("old main woke up and stepped aside by itself"); main.see("can now take over", 60)
    n = desk.done(cid, nid, *ENDS, t=int(os.environ.get("PATIENCE", 170))); assert n["text"].startswith(said) and n["text"] == desk.live[nid], "the text so far was lost"; step(f"answer finished on the same page, longest silence {desk.gap(nid):.1f}s: ...{n['text'][-70:]!r}"); step(f"marks: {[(m['kind'], m['who'], m['off']) for m in n.get('marks', [])]}")
    a = len(new.text); new.type("/devices"); new.see("you> ", after=a); step("devices:" + " |".join(l for l in new.text[a:].splitlines() if l.startswith("  ")))
    if what == "main":
        main.on(); main.see("has been looking after your session", 30); main.see("can now take over", 60); step("old main came back as a helper")
        main.type("/here"); main.see("Ready after.*tokens of memory kept", 40); step("and leads again: " + main.see(r"Ready after[^\n]*").group()); new.see("lead has moved"); desk.until(lambda: desk.mine.get("away") is False)
        new = main
    c2, x = desk.send("What did I ask you to describe? One sentence.", cid, nid); m = desk.done(c2, x, *ENDS); assert TINY or "market" in m["text"], m["text"]; step(f"next question: {m['text'][-80:]!r}, {m['stats']['reused']} of {m['stats']['read']} tokens still in memory"); assert TINY or what in ("short", "early", "split") or m["stats"]["reused"] > 100, "memory was lost"
    c3, y = desk.send(Q); w = desk.done(c3, y, *ENDS, t=170)["text"]; assert w == n["text"] or what == "card", "without the loss it would have said: " + w; step("word for word what it says when nothing happens" if w == n["text"] else "a card rounds a little differently than a processor, so without it the answer goes: ..." + repr(w[-70:]))
    a = len(new.text); new.type("What is the capital of Nigeria? One sentence."); m = new.see(r"(.*?)\[\d+ tokens", 90, after=a); step("typed in its window: " + repr(m.group(1).strip()[-80:])); assert TINY or "Abuja" in m.group(1); crashed(pcs)
    step("PASSED")
except (SystemExit, AssertionError) as e:
    if not isinstance(e, SystemExit) or e.code:
        for p in pcs.values(): print(f"----- {p.name}\n{p.text[-1800:]}")
        raise
finally:
    for p in pcs.values():
        if p.p:
            try: p.kill()
            except OSError: pass
    shutil.rmtree(BASE, ignore_errors=True)
