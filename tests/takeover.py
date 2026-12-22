"""The main device leaves. Every device is a full 'raidllm' program with its own home.
usage: RAIDLLM_HOME=... [MODEL=...] python tests/takeover.py SCENARIO
  main     the main device is killed mid-answer; another finishes it, then the old one returns and takes back the chat
  chain    the main device and then its replacement are killed during one answer
  here     the chat is moved to another device mid-answer, on request
  sleep    the main device is suspended, replaced, and wakes up
  quit     the main device ends the session on purpose: nobody takes over
  small    one helper has too little memory to lead: it must say so and never be chosen
  crash    only the computing half of a helper dies: it is started again and helps again
  short    without the main device the model no longer fits: the chat waits, and goes on when it returns
  early    (OWN=1, an expert model) the main device leaves before the experts were copied: the answer goes on when it returns
  split    a helper loses its network for a while: it must not steal the chat for good
  cut      the main device loses its network for a while: the others go on, and it joins them again
With NET=1 (Linux, as root, needs 'ip') every device gets its own network with its own
address and Wi-Fi-like delay. split and cut need it. With OWN=1 the helpers start with empty disks."""
import atexit, json, os, random, re, secrets, shutil, signal, subprocess, sys, tempfile, threading, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
what, T0 = sys.argv[1], time.monotonic()
MODELS, BASE = os.path.join(os.environ["RAIDLLM_HOME"], "models"), tempfile.mkdtemp(prefix="raidllm-test-")
MODEL, FIND, PORT = os.environ.get("MODEL", "smollm2-1.7b"), random.randrange(20000, 30000), random.randrange(30000, 40000)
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
def cable(p, up): sh(f"ip link set {NS}n{min(p.core)}h {'up' if up else 'down'}")
class Pc:
    def __init__(s, name, args, core):
        s.name, s.args, s.core, s.home, s.text = name, args, core, os.path.join(BASE, name), ""
        os.makedirs(s.home); s.p = None
        if name == "Main" or not os.environ.get("OWN"): os.symlink(MODELS, s.home + "/models")
        if os.path.exists(MINE := os.path.join(os.environ["RAIDLLM_HOME"], "catalog.json")): os.symlink(MINE, s.home + "/catalog.json")
        if NET: plug(min(core))
    def on(s):
        s.p = subprocess.Popen((["ip", "netns", "exec", f"{NS}n{min(s.core)}"] if NET else []) + [sys.executable, "-u", "-m", "raidllm"] + s.args, cwd=ROOT, start_new_session=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            env=dict(os.environ, RAIDLLM_HOME=s.home, RAIDLLM_FIND_PORT=str(FIND), RAIDLLM_LAT_MS="2" if NET else "0", **({"RAIDLLM_MBPS": "250"} if what == "early" else {}), NUMBA_NUM_THREADS="1", OMP_NUM_THREADS="1", **({"RAIDLLM_RAM_GB": "0.5"} if what == "small" and s.name == "Desk" else {"RAIDLLM_RAM_GB": "2.0"} if what == "short" else {})),
            preexec_fn=lambda: os.sched_setaffinity(0, s.core))
        s.text, s.log = "", []; threading.Thread(target=s._read, args=(s.p,), daemon=True).start(); return s
    def _read(s, p):
        while b := os.read(p.stdout.fileno(), 4096): s.text += b.decode(errors="replace"); s.log.append((round(time.monotonic() - T0, 1), b.decode(errors="replace")))
    def type(s, line): s.p.stdin.write((line + "\n").encode()); s.p.stdin.flush()
    def sig(s, n): os.killpg(s.p.pid, n)
    def see(s, pat, t=60, after=0):
        end = time.monotonic() + t
        while not (m := re.search(pat, s.text[after:], re.S)):
            if time.monotonic() > end: raise SystemExit(f"{s.name} never showed {pat!r}")
            time.sleep(.01)
        return m
signal.signal(signal.SIGTERM, lambda *a: sys.exit("stopped from outside"))
def quiet(p):
    """Longest gap between two pieces of an answer after a loss, with what came before and after."""
    at = lambda sign: [i for i, (_, x) in enumerate(p.log) if sign in x][:1]
    log = p.log[(at("Ready after") or at("disappeared"))[0]:]      # the second: main stayed, a helper was lost
    g, i = max((b[0] - a[0], i) for i, (a, b) in enumerate(zip(log, log[1:]))); return f"{g:.1f}s, between {log[i][1][-25:]!r} and {log[i + 1][1][:25]!r}"
def step(x): print(f"{time.monotonic() - T0:5.1f}s {x}", flush=True)
cluster = secrets.token_hex(8); pcs = {}; trusted = dict(cluster=cluster, devices={})
pcs["Main"] = Pc("Main", ["start", "--shared", "--port", str(PORT), "--wait", "3", "--model", MODEL, "--context", os.environ.get("CTX", "2048")], {0})
for i, n in enumerate(("Desk", "Lap")):
    id, key = secrets.token_hex(16), secrets.token_hex(32); trusted["devices"][id] = dict(name=n, key=key, since=0)
    pcs[n] = Pc(n, ["join", "--threads", "1"], {i + 1})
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
def answer(p): return re.search(r"in about 100 words\.\n\n(.*?)\n\n\[\d+ tokens", re.sub(r"\n+\[(?!\d+ tokens)[^\]]*\]\n*|\nThe chat has moved[^\n]*\n", "", p.text), re.S)
try:
    for p in pcs.values(): p.on()
    main.see("you> $", 90); desk.see("too little free memory" if what == "small" else "can now take over", 60); lap.see("can now take over", 60); os.environ.get("TIMES") and [print(p.name, t, repr(x[:110])) for p in pcs.values() for t, x in p.log]; os.environ.get("OWN") and what != "early" and main.see("Every expert is now on two computers", 90); step("three devices ready" + (", Desk says it cannot take over" if what == "small" else ", both others can take over"))
    main.type(Q if what != "quit" else "Hi"); time.sleep(.1); at = len(main.text)
    if what == "quit":
        main.see(r"\[\d+ tokens"); main.type("/quit"); desk.see("session was ended"); time.sleep(4); assert "taking over" not in desk.text + lap.text; step("ended on purpose: nobody took over"); raise SystemExit(0)
    main.see(r"(\S+\s+){25}", after=at); said = main.text[at:]
    t = time.monotonic()
    if what == "split":
        cable(lap, False); leader(lap); step("helper cut off, thinks it must lead: " + lap.see(r"Ready after[^\n]*").group())
        main.see("Lap disappeared", 20); time.sleep(3); assert "moved" not in main.text; cable(lap, True); step("network back")
        lap.see("chat has moved to|main computer now", 40); step("the helper stepped back by itself"); lap.see("can now take over.*can now take over", 60)
        main.see(r"\[\d+ tokens", 120); assert "chat has moved" not in main.text; step("main device kept the chat and finished the answer"); new, rest = main, []
    elif what == "cut": cable(main, False); new, rest = leader(desk, lap)
    elif what == "crash":
        kid = int(subprocess.run(["pgrep", "-g", str(desk.p.pid), "-f", "raidllm helper"], capture_output=True, text=True).stdout.split()[0]); os.kill(kid, signal.SIGKILL)
        main.see("Desk disappeared", 20); step("half of Desk is gone, main went on"); main.see("Desk is now helping", 60); step("started again and helping"); assert "Traceback" not in desk.text; new, rest = main, []
    elif what == "short":
        main.sig(signal.SIGKILL); new, rest = leader(desk, lap, sign="Not enough memory left"); step(f"{new.name} has the chat and waits for memory"); time.sleep(3); assert "Ready after" not in new.text
        main.on(); main.see("has been looking after your session", 30); step("main device is back")
    elif what == "early":
        main.sig(signal.SIGKILL); new, rest = leader(desk, lap, sign="only on a computer that left"); step(f"{new.name} has the chat and says what is missing"); time.sleep(3)
        main.on(); new.see("experts are here again", 60); step("main device is back with the missing experts")
    elif what == "here": lap.type("/here"); new, rest = leader(lap)[0], [desk]
    elif what == "sleep": main.sig(signal.SIGSTOP); new, rest = leader(desk, lap)
    else: main.sig(signal.SIGKILL); new, rest = leader(desk, lap)
    if what not in ("split", "crash"): step(f"{new.name} is main, {time.monotonic() - t:.1f}s after the event: " + new.see(r"Ready after[^\n]*").group())
    if what == "chain":
        a = len(new.text); new.see(r"(\S+\s+){60}", 170, after=a); step("longest silence while answering: " + quiet(new)); t = time.monotonic(); new.sig(signal.SIGKILL); new, rest = leader(rest[0])
        step(f"{new.name} is main, {time.monotonic() - t:.1f}s after the second loss: " + new.see(r"Ready after[^\n]*").group())
    if what == "small": assert new is lap and "can now take over" not in desk.text; step("only the device with enough memory was chosen")
    plain = lambda t: " ".join(re.sub(r"\n\[(?!\d+ tokens)[^\]]*\]\n", "", t).split()); assert " ".join(plain(said).split()[:20]) in plain(new.text), "the text so far was lost"; step("the text so far is shown on the new main device")
    if what == "cut":
        time.sleep(3); cable(main, True); main.see("chat has moved to", 30); step("network back: old main saw it was outnumbered and joined the others"); main.see("can now take over", 60)
    if what == "sleep":
        main.sig(signal.SIGCONT); main.see("chat has moved to", 30); step("old main woke up and stepped aside by itself"); main.see("can now take over", 60)
    new.see(r"\[\d+ tokens", int(os.environ.get("PATIENCE", 170))); step("answer finished: ..." + repr(answer(new).group(1)[-90:]) if answer(new) else "answer finished")
    step("longest silence while answering: " + quiet(new)); a = len(new.text); new.type("/devices"); new.see("you> ", after=a); step("devices:" + " |".join(l for l in new.text[a:].splitlines() if l.startswith("  ")))
    if what == "main":
        main.on(); main.see("has been looking after your session", 30); main.see("can now take over", 60); step("old main came back as a helper")
        main.type("/here"); main.see("Ready after.*tokens of memory kept", 40); step("and took the chat back: " + main.see(r"Ready after[^\n]*").group()); new.see("chat has moved")
        new = main
    a = len(new.text); new.type("What is the capital of Nigeria? One sentence."); m = new.see(r"(.*?)\[\d+ tokens", 90, after=a); step("next question: " + repr(m.group(1).strip()[-80:]))
    assert not any("Traceback" in p.text for p in pcs.values()), "something crashed on the way"
    step("PASSED")
except (SystemExit, AssertionError) as e:
    if not isinstance(e, SystemExit) or e.code:
        for p in pcs.values(): print(f"----- {p.name}\n{p.text[-1800:]}")
        raise
finally:
    for p in pcs.values():
        if p.p:
            try: p.sig(signal.SIGKILL)
            except OSError: pass
    shutil.rmtree(BASE, ignore_errors=True)
