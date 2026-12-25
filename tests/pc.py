"""A computer for the tests: a real 'raidllm' program with its own home, and what a browser on it would do."""
import http.client, json, os, re, secrets, shutil, subprocess, sys, threading, time
sys.stdout.reconfigure(errors="replace")      # Windows cannot write every character into a file
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
T0, new = time.monotonic(), lambda: secrets.token_hex(8)
def step(x): print(f"{time.monotonic() - T0:5.1f}s {x}", flush=True)


def link(real, to):
    """The same folder or file under another name. Windows allows that only to some people."""
    try: os.symlink(real, to)
    except OSError: (shutil.copytree if os.path.isdir(real) else shutil.copy)(real, to)


class Pc:
    """ns: the name of its own network, if it has one."""
    def __init__(s, name, args, core, base, ns=None, models=None, **env):
        s.name, s.args, s.core, s.home, s.text, s.p, s.ns, s.env, s.log = name, args, core, os.path.join(base, name), "", None, ns, env, []
        os.makedirs(s.home)
        if models: link(models, s.home + "/models")
        if os.path.exists(c := os.path.join(os.environ["RAIDLLM_HOME"], "catalog.json")): link(c, s.home + "/catalog.json")
    def on(s):
        s.p = subprocess.Popen((["ip", "netns", "exec", s.ns] if s.ns else []) + [sys.executable, "-u", "-m", "raidllm"] + s.args + ["--no-browser"], cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            **(dict(preexec_fn=lambda: os.sched_setaffinity(0, s.core), start_new_session=True) if hasattr(os, "sched_setaffinity") else {}), env=dict(dict(os.environ, RAIDLLM_RAM_GB=os.environ.get("RAM", "3")), RAIDLLM_HOME=s.home, NUMBA_NUM_THREADS="1", OMP_NUM_THREADS="1", **s.env))     # they share the memory of one machine
        s.text, s.log = "", []; threading.Thread(target=s._read, args=(s.p,), daemon=True).start(); return s
    def _read(s, p):
        while b := os.read(p.stdout.fileno(), 4096): s.text += b.decode(errors="replace"); s.log.append((round(time.monotonic() - T0, 1), b.decode(errors="replace")))
    def type(s, line): s.p.stdin.write((line + "\n").encode()); s.p.stdin.flush()
    def all(s, do):
        """To this program and those it started, on every system."""
        import psutil
        try: me = psutil.Process(s.p.pid); us = [me] + me.children(recursive=True)
        except psutil.NoSuchProcess: return
        for p in us:
            try: getattr(p, do)()
            except psutil.NoSuchProcess: pass
    def kill(s): s.all("kill")
    def sleep(s): s.all("suspend")
    def wake(s): s.all("resume")
    def see(s, pat, t=60, after=0):
        end = time.monotonic() + t
        while not (m := re.search(pat, s.text[after:], re.S)):
            if time.monotonic() > end: raise SystemExit(f"{s.name} never showed {pat!r}")
            time.sleep(.01)
        return m
    # ---- its page
    def http(s):
        c = http.client.HTTPConnection("127.0.0.1", s.port, timeout=None)
        if s.ns:                              # only this thread goes there, and only to connect
            back = os.open("/proc/thread-self/ns/net", os.O_RDONLY); there = os.open("/run/netns/" + s.ns, os.O_RDONLY)
            try: os.setns(there); c.connect()
            finally: os.setns(back); os.close(back); os.close(there)
        return c
    def open(s):
        """Listen to the events and keep the state, like the page does. raw: every byte it was sent."""
        m = s.see(r"http://127\.0\.0\.1:(\d+)/#key=(\S+)"); s.port, s.key, s.url = int(m[1]), m[2], m[0]; s.view, s.mine, s.live, s.when, s.raw = {}, {}, {}, {}, ""
        def go():
            c = s.http(); c.request("GET", "/events", headers={"X-Raidllm-Key": s.key}); r = c.getresponse()
            for l in r:
                e = json.loads(l); t = e["t"]; s.raw += l.decode()
                if t == "hello": s.mine = e["mine"]
                elif t == "view": s.view = e["view"]
                elif t == "mine": s.mine = e["mine"]
                elif t == "live":
                    s.live[e["nid"]] = s.live.get(e["nid"], "")[:e["off"]] + e["add"]
                    if e["add"]: s.when.setdefault(e["nid"], []).append(time.monotonic())
        def safe():
            try: go()
            except (OSError, ValueError, http.client.HTTPException): pass
        threading.Thread(target=safe, daemon=True).start(); return s
    def ask(s, path, body=None, head=None, raw=None):
        c = s.http(); h = {"X-Raidllm-Key": s.key} if head is None else head
        c.request("POST" if body is not None or raw else "GET", path, raw or (json.dumps(body) if body is not None else None), h); r = c.getresponse(); b = r.read(); c.close()
        return r.status, (json.loads(b) if "json" in r.getheader("Content-Type", "") else b.decode())
    def do(s, do, **a):
        code, out = s.ask("/do", dict(a, do=do)); assert code == 200, (do, out)
    def send(s, text, cid=None, parent=None, **a):
        cid, u, n = cid or new(), new(), new(); s.do("send", cid=cid, parent=parent, uid=u, aid=n, text=text, **dict(dict(taste="exact"), **a)); return cid, n
    def node(s, cid, nid): return (s.ask("/chat/" + cid)[1].get("nodes") or {}).get(nid)
    def until(s, f, t=60, why="nothing happened"):
        end = time.monotonic() + t
        while not (x := f()):
            if time.monotonic() > end: raise SystemExit(f"{s.name}: {why() if callable(why) else why}")
            time.sleep(.03)
        return x
    def words(s, nid, n, t=60): s.until(lambda: len(s.live.get(nid, "").split()) > n, t, "no words came"); return s.live[nid]
    def done(s, cid, nid, *states, t=90): return s.until(lambda: (n := s.node(cid, nid)) and n["state"] in (states or ("done", "stopped", "failed")) and n, t, lambda: f"the answer never ended, {len(s.when.get(nid, ()))} pieces came, {s.speed(nid)}")
    def speed(s, nid):
        w = s.when.get(nid) or [time.monotonic()]; now, first = time.monotonic(), w[0]
        return f"{len(s.live.get(nid, '').split())} words; pieces in every ten seconds since the first: {[sum(t <= x - first < t + 10 for x in w) for t in range(0, int(now - first) + 1, 10)]}; load {[round(x, 1) for x in os.getloadavg()] if hasattr(os, 'getloadavg') else '?'}; ends with {s.live.get(nid, '')[-80:]!r}"
    def gap(s, nid):
        """The longest silence within an answer."""
        w = s.when[nid]; return max((b - a for a, b in zip(w, w[1:])), default=0)
    def kept(s, x):
        """Files of this computer that contain x."""
        out = []
        for d, _, fs in os.walk(s.home):
            for f in fs:
                p = os.path.join(d, f)
                if "/models" not in p.replace(os.sep, "/") and x.encode() in open(p, "rb").read(): out.append(p)
        return out


def crashed(pcs):
    bad = [p for p in pcs.values() if "Traceback" in p.text]
    if bad: raise SystemExit("something crashed: " + "".join(p.name + ": " + p.text[-2500:] for p in bad))
