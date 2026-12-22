"""The chat page: what it answers, whom it refuses, and that it outlives the main computer.
usage: RAIDLLM_HOME=... [MODEL=...] python tests/page.py SCENARIO
  store    copies of conversations that grew apart become equal again, in any order
  talk     answers, stop, continue, versions, another word, files, search, deletion, settings
  guard    other web sites, other names, missing keys, nonsense, and powers a helper must not have
  lost     the main computer is killed mid-answer: the page on another one shows the answer finishing
  seal     private conversations stay equal on every computer, and only their owner can open them
  private  a private question from a helper: who can see what, on disk and on the pages, also after losses
  hold     start three computers, print their pages, and wait (to look around by hand)
store and seal need no model. The others start real 'raidllm' programs."""
import atexit, http.client, json, os, random, re, secrets, shutil, signal, subprocess, sys, tempfile, threading, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
what, T0 = sys.argv[1], time.monotonic()
def step(x): print(f"{time.monotonic() - T0:5.1f}s {x}", flush=True)
new = lambda: secrets.token_hex(8)


def store():
    from raidllm.chats import Chats
    rnd, words = random.Random(5), "ship stone river market lamp".split()
    for trial in range(300):
        cs, log = [Chats(None, x) for x in "abc"], []
        for c in cs: c.on_change = lambda p: log.append(json.loads(json.dumps(p)))
        ids = [new() for _ in range(2)]
        for _ in range(25):                   # each copy goes its own way
            c, cid = rnd.choice(cs), rnd.choice(ids); nodes = list(c.d.get(cid, {}).get("nodes", {}).values()); r = rnd.random()
            if r < .5: c.put(cid, dict(id=new(), parent=rnd.choice(nodes)["id"] if nodes else None, role="user", text=rnd.choice(words), at=rnd.random(), state="done", v=0))
            elif r < .75 and nodes: n = dict(rnd.choice(nodes)); n.update(state=rnd.choice(["busy", "stopped", "done"]), text=n["text"] + rnd.choice(words), v=n["v"] + rnd.randrange(2)); c.put(cid, n)
            elif r < .97: c.set(cid, title=rnd.choice(words), pin=rnd.random() < .5)
            else: c.set(cid, gone=True, title=None, leaf=None, pin=None)
        full = [[c.full(i) for i in ids if i in c.d] for c in cs]; out = []
        for _ in range(4):                    # all patches, shuffled, some twice
            x, todo = Chats(None, "x"), log + rnd.sample(log, len(log) // 3); rnd.shuffle(todo)
            for p in todo: x.merge(p)
            out.append(x.digest())
        y = Chats(None, "y"); [y.merge(c) for f in full for c in f if c]; out.append(y.digest())
        assert all(o == out[0] for o in out), "the order of merging changed the result"
        assert all(not y.d[i]["nodes"] for i in y.d if y.d[i].get("gone")), "a deleted conversation kept its messages"
        for a, b in ((cs[0], cs[1]), (cs[1], cs[2]), (cs[0], cs[1]), (cs[0], cs[2])):    # the way computers do it
            for p in a.differing(b.digest()): b.merge(p)
            for p in b.differing(a.digest()): a.merge(p)
        assert cs[0].digest() == cs[1].digest() == cs[2].digest() == y.digest()
    step("300 times: three copies that grew apart became equal, in any order, with repeats")
    c = Chats(None, "a"); bad = [None, 5, [], {}, dict(id="../../etc"), dict(id="abcdef", rev="x"), dict(id="abcdef", rev=[1, 2]), dict(id="abcdef", nodes=[]), dict(id="abcdef", nodes=dict(abcdef={})),
        dict(id="abcdef", nodes=dict(abcdef=dict(id="abcdeg", role="user", text="", at=0, state="done"))), dict(id="abcdef", nodes=dict(abcdef=dict(id="abcdef", role="root", text="", at=0, state="done")))]
    assert all(c.merge(b) is None for b in bad) and not c.d; step("malformed conversations are refused")
    d = tempfile.mkdtemp()
    try:
        a = Chats(d, "a"); cid = new(); a.put(cid, dict(id=new(), parent=None, role="user", text="hello", at=1, state="done", v=0)); open(d + "/broken.json", "w").write("{")
        assert Chats(d, "a").digest() == a.digest() and (os.name == "nt" or os.stat(f"{d}/{cid}.json").st_mode & 0o77 == 0); step("saved, private to this user, and read back despite a damaged file beside it")
    finally: shutil.rmtree(d)


class Pc:
    def __init__(s, name, args, core):
        s.name, s.args, s.core, s.home, s.text, s.p = name, args, core, os.path.join(BASE, name), "", None
        os.makedirs(s.home); os.symlink(MODELS, s.home + "/models")
    def on(s):
        s.p = subprocess.Popen([sys.executable, "-u", "-m", "raidllm"] + s.args + ["--no-browser"], cwd=ROOT, start_new_session=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, preexec_fn=lambda: os.sched_setaffinity(0, s.core),
            env=dict(os.environ, RAIDLLM_HOME=s.home, RAIDLLM_FIND_PORT=str(PORT + 1), RAIDLLM_PAGE_PORT=str(PORT + 100), NUMBA_NUM_THREADS="1", OMP_NUM_THREADS="1"))
        threading.Thread(target=s._read, args=(s.p,), daemon=True).start(); return s
    def _read(s, p):
        while b := os.read(p.stdout.fileno(), 4096): s.text += b.decode(errors="replace")
    def kill(s): os.killpg(s.p.pid, signal.SIGKILL)
    def see(s, pat, t=60):
        end = time.monotonic() + t
        while not (m := re.search(pat, s.text, re.S)):
            if time.monotonic() > end: raise SystemExit(f"{s.name} never showed {pat!r}: {s.text[-500:]}")
            time.sleep(.02)
        return m
    def open(s):
        """What a browser does: listen to the events and keep the state."""
        m = s.see(r"http://127\.0\.0\.1:(\d+)/#key=(\S+)"); s.port, s.key, s.url = int(m[1]), m[2], m[0]; s.view, s.mine, s.live, s.full, s.raw = {}, {}, {}, {}, ""
        def go():
            c = http.client.HTTPConnection("127.0.0.1", s.port); c.request("GET", "/events", headers={"X-Raidllm-Key": s.key}); r = c.getresponse()
            for l in r:
                e = json.loads(l); t = e["t"]; s.raw += l.decode()
                if t == "hello": s.mine = e["mine"]
                elif t == "view": s.view = e["view"]
                elif t == "mine": s.mine = e["mine"]
                elif t == "live": s.live[e["nid"]] = s.live.get(e["nid"], "")[:e["off"]] + e["add"]
        def safe():
            try: go()
            except (OSError, ValueError, http.client.HTTPException): pass
        threading.Thread(target=safe, daemon=True).start(); return s
    def ask(s, path, body=None, head=None, raw=None):
        c = http.client.HTTPConnection("127.0.0.1", s.port, timeout=20); h = {"X-Raidllm-Key": s.key} if head is None else head
        c.request("POST" if body is not None or raw else "GET", path, raw or (json.dumps(body) if body is not None else None), h); r = c.getresponse(); b = r.read()
        return r.status, (json.loads(b) if "json" in r.getheader("Content-Type", "") else b.decode())
    def do(s, do, **a):
        code, out = s.ask("/do", dict(a, do=do)); assert code == 200, (do, out)
    def send(s, text, cid=None, parent=None, **a):
        cid, u, n = cid or new(), new(), new(); s.do("send", cid=cid, parent=parent, uid=u, aid=n, text=text, **dict(dict(taste="exact", shared=True), **a)); return cid, n
    def node(s, cid, nid): return (s.ask("/chat/" + cid)[1].get("nodes") or {}).get(nid)
    def until(s, f, t=60, why="nothing happened"):
        end = time.monotonic() + t
        while not (x := f()):
            if time.monotonic() > end: raise SystemExit(f"{s.name}: {why}")
            time.sleep(.03)
        return x
    def done(s, cid, nid, *states, t=90): return s.until(lambda: (n := s.node(cid, nid)) and n["state"] in (states or ("done", "stopped", "failed")) and n, t, "the answer never ended")


def talk():
    main, desk = pcs["Main"], pcs["Desk"]
    c, a = main.send("What is the capital of France? One sentence."); n = main.done(c, a); assert "Paris" in n["text"] and n["state"] == "done" and n["stats"]["rate"]; step(f"answered: {n['text']!r}, {n['stats']['rate']} per second")
    assert "".join(o[2] for o in n["odds"]) == n["text"] and len(n["odds"]) == len(n["ids"]); step("the word choices spell the answer exactly")
    c2, b = desk.send("And of Italy? One sentence.", c, a); m = desk.done(c2, b); assert "Rome" in m["text"] and m["stats"]["reused"] > 0; step(f"asked from the page of a helper: {m['text']!r}, {m['stats']['reused']} of {m['stats']['read']} tokens still in memory")
    assert desk.until(lambda: desk.ask("/chat/" + c)[1] == main.ask("/chat/" + c)[1], 5, "the copies differ"); step("both computers hold the same conversation")
    x = new(); main.do("again", cid=c, aid=b, nid=x, taste="lively"); y = main.done(c, x); assert main.node(c, b)["text"] == m["text"] and y["parent"] == m["parent"]; step(f"another version, the first one kept: {y['text']!r}")
    c, a = main.send("Write a story of 300 words about a lighthouse.", taste="balanced"); main.until(lambda: len(main.live.get(a, "").split()) > 25); t = time.monotonic(); desk.do("stop", cid=c, aid=a); n = main.done(c, a); assert n["state"] == "stopped"; step(f"stopped from the other page after {time.monotonic() - t:.1f}s, {len(n['ids'])} tokens")
    k = next(i for i, o in enumerate(n["odds"]) if i > 3 and o[1]); alt = n["odds"][k][1][0]; z = new(); main.do("branch", cid=c, aid=a, k=k, token=alt[0], nid=z); main.until(lambda: len(main.live.get(z, "").split()) > 15); main.do("stop", cid=c, aid=z); q = main.done(c, z)
    assert q["ids"][:k] == n["ids"][:k] and q["ids"][k] == alt[0] and q["text"].startswith("".join(o[2] for o in n["odds"][:k]) + alt[2]) and "".join(o[2] for o in q["odds"]) == q["text"]; step(f"took {alt[2]!r} instead of {n['odds'][k][2]!r} and went on from there")
    main.do("go", cid=c, aid=a); main.until(lambda: len(main.live.get(a, "")) > len(n["text"]) + 60); main.do("stop", cid=c, aid=a); main.done(c, a, "stopped", "done"); assert main.until(lambda: len(main.node(c, a)["ids"]) > len(n["ids"])) and main.node(c, a)["ids"][:len(n["ids"])] == n["ids"]; step("continued where it had stopped")
    c3, f = main.send("What is the password in the file? Only the password.", files=[dict(name="notes.txt", text="The meeting is at 9.\nThe password is heron-42.\n")]); n = main.done(c3, f); assert "heron-42" in n["text"], n["text"]; step("read a file")
    c4, f = main.send("Summarize.", files=[dict(name="big.txt", text="word and stone " * 3000)]); n = main.done(c4, f); assert n["state"] == "failed" and "too long" in n["why"]; step("too long: " + n["why"])
    r = main.ask("/search?q=lighthouse")[1]; assert [h["id"] for h in r] == [c]; main.do("title", cid=c, title="  The\nlight "); main.do("pin", cid=c, pin=True); d = desk.until(lambda: (d := desk.ask("/chat/" + c)[1]).get("pin") and d, 5); assert d["title"] == "The light"; step("search, rename and pin")
    desk.do("drop", cid=c); main.until(lambda: main.ask("/chat/" + c)[1].get("gone"), 5); assert not main.ask("/chat/" + c)[1]["nodes"] and not main.ask("/search?q=lighthouse")[1]; files = [open(os.path.join(d, x)).read() for d, _, fs in os.walk(main.home + "/chats") for x in fs]; assert files and not any("lighthouse" in x for x in files); step("deleted on one page: gone from both, and from the disk")
    main.do("settings", text="Always answer in exactly one word."); c5, f = main.send("What colour is the sky on a clear day?", shared=False); n = main.done(c5, f); assert len(n["text"].split()) <= 3, n["text"]; step(f"instructions are followed: {n['text']!r}"); main.do("settings", text="")
    ids = []
    for w in ("Count to 40 in words.", "Say hello."): ids.append(main.send(w)); 
    assert main.until(lambda: ids[1][1] in main.view.get("queue", []), 5); main.do("stop", cid=ids[0][0], aid=ids[0][1]); n = main.done(*ids[1]); assert n["state"] == "done"; step("a second question waited for its turn")
    main.send("Tell me about rivers."); time.sleep(1); c7 = main.view["busy"]["cid"]; main.do("drop", cid=c7); main.until(lambda: not main.view.get("busy"), 10); assert not main.ask("/chat/" + c7)[1]["nodes"]; step("deleted while answering: stopped, and it stayed deleted")


def private():
    import glob, subprocess as sp
    main, desk, lap = pcs.values(); word = "zanzibar"
    kept = lambda p, x: [f for f in glob.glob(p.home + "/**/*", recursive=True) if "/models" not in f and os.path.isfile(f) and x.lower().encode() in open(f, "rb").read().lower()]
    def hidden(*texts):
        for p in pcs.values():
            if p is not desk:
                for x in texts: assert x not in p.raw and not kept(p, x) and x not in p.text and (p.p.poll() is not None or x not in json.dumps(p.ask("/search?q=" + word)[1])), (p.name, x, kept(p, x))
    c, a = desk.send("Tell me one sentence about Zanzibar.", shared=False); n = desk.done(c, a); said = n["text"]; assert n["state"] == "done" and len(said) > 20 and desk.live[a] == said, n; step(f"a private question, answered by {main.name}: {said!r}")
    lap.until(lambda: glob.glob(lap.home + f"/chats/*/{c}.json"), 5); time.sleep(.5); hidden("Zanzibar", said[:20]); assert all(p.ask("/chat/" + c)[0] == 404 for p in (main, lap)); step("the others keep a copy that contains neither question nor answer, and their pages never got them")
    for do in ("go", "drop", "again", "title", "stop"): code, out = lap.ask("/do", dict(do=do, cid=c, aid=a, nid=new(), title="x")); assert code == 400, (do, out)
    time.sleep(.5); assert desk.node(c, a)["text"] == said; step("someone else cannot change or delete it")
    c, b = desk.send("Write 150 words about the markets of Zanzibar.", c, a, shared=False); desk.until(lambda: len(desk.live.get(b, "").split()) > 25); said, t = desk.live[b], time.monotonic(); main.kill()
    lead = desk.until(lambda: next((p for p in (desk, lap) if p.mine.get("lead") and p.view.get("phase") == "chat"), None), 40); desk.until(lambda: len(desk.live.get(b, "")) > len(said) + 40, 60); step(f"main computer killed: {lead.name} leads, new words {time.monotonic() - t:.1f}s after the loss")
    n = desk.done(c, b, "done", t=150); assert n["text"].startswith(said), n; hidden("anzibar", said[:20]); step("the private answer was finished, still hidden from the others")
    assert lead is lap, 'the test needs the other one to lead'
    c, d = desk.send("Write 100 words about boats of Zanzibar.", c, b, shared=False); desk.until(lambda: len(desk.live.get(d, "").split()) > 25); lap.kill(); desk.until(lambda: desk.mine.get("lead") and desk.view.get("phase") == "chat", 40); n = desk.done(c, d, "done", t=150); step("then that one was killed too: the owner's own computer finished the next answer")
    main.text = ""; main.on(); main.open(); main.until(lambda: main.mine.get("away") is False and main.view.get("phase") == "chat", 60); time.sleep(1.5); hidden("anzibar", said[:20]); step("the old main computer came back and got only the sealed copy")
    code, k = desk.ask("/key"); words = k["words"]; assert code == 200 and main.ask("/do", dict(do="key", words=words[:-2] + "AA"))[0] == 400; main.do("key", words=words.lower()); assert main.node(c, b)["text"].startswith(said); step("with the key from paper another computer of the same person opens it")
    x = new(); desk.do("share", cid=c, nid=x); p = lap if lap.p.poll() is None else main; assert p.until(lambda: p.node(x, b), 5)["text"].startswith(said); p.until(lambda: not glob.glob(p.home + f"/chats/*/{c}.json") or '"gone": "' in open(glob.glob(p.home + f"/chats/*/{c}.json")[0]).read(), 5); step("shared on purpose: now everyone can read a copy, and the private one is gone")
    if any("Traceback" in p.text for p in pcs.values()): raise SystemExit("something crashed: " + "".join(p.text[-1500:] for p in pcs.values()))


def seal():
    from raidllm.chats import Chats
    from raidllm.private import Person, seal as shut
    rnd = random.Random(3)
    for trial in range(40):
        me, twin = Person(), Person(); twin.add(me.words()); log = []
        cs = [Chats(None, "a", me), Chats(None, "b", twin), Chats(None, "c")]; ids = [new(), new()]
        for c in cs: c.on_change = lambda p: log.append(json.loads(json.dumps(p)))
        for i in ids: cs[0].begin(i); [c.merge(cs[0].raw(i)) for c in cs[1:]]
        for _ in range(20):
            c, cid = rnd.choice(cs[:2]), rnd.choice(ids); nodes = list(c.look(cid)["nodes"].values()); r = rnd.random()
            if r < .5: c.put(cid, dict(id=new(), parent=None, role="user", text="secret " + new(), at=rnd.random(), state="done", v=0))
            elif r < .8 and nodes: n = dict(rnd.choice(nodes)); n.update(state=rnd.choice(["busy", "stopped", "done"]), text=n["text"] + " more", v=n["v"] + rnd.randrange(2)); c.put(cid, n)
            elif r < .97: c.set(cid, title="secret title", pin=rnd.random() < .5)
            else: c.set(cid, gone=True)
        assert "secret" not in json.dumps(log); out = []
        for _ in range(3):
            x, todo = Chats(None, "x", rnd.choice([me, twin])), log + rnd.sample(log, len(log) // 3); rnd.shuffle(todo); [x.merge(p) for p in todo]; out.append((x.digest(), json.dumps(sorted([sorted(x.look(i).items(), key=str) for i in ids], key=str), sort_keys=True)))
        assert all(o == out[0] for o in out); assert not cs[2].list() and cs[2].node(ids[0], "x") is None and cs[2].full(ids[1]) is None
    step("40 times: sealed copies became equal in any order; both computers of the owner read them, a third one nothing")
    me, a, b = Person(), None, None; a, b = Chats(None, "a", me), Chats(None, "b"); cid, nid = new(), new(); a.begin(cid); a.put(cid, dict(id=nid, parent=None, role="user", text="hello", at=1, state="done", v=0)); b.merge(a.raw(cid)); raw = b.raw(cid)
    assert not b.merge(dict(raw, gone="0" * 64)) and not b.merge(dict(raw, gone=True)) and not b.d[cid].get("gone"); assert b.merge(dict(id=cid, nodes={new(): dict(raw["nodes"][nid])})) is None and not b.merge(dict(raw, owner="0" * 64)); assert b.set(cid, gone=True) is None; step("nobody else can delete it, take it over, or slip in an open message")
    n = dict(raw["nodes"][nid], v=1); a.merge(dict(raw, nodes={nid: n})); assert a.node(cid, nid) is None; box = raw["nodes"][nid]["box"]; assert me.open(raw["owner"], box[:-8] + ("AAAAAAA=" if box[-8:] != "AAAAAAA=" else "BBBBBBB="), Chats._about(cid, raw["nodes"][nid])) is None; step("a changed or moved message does not open")
    p = Person(); w = p.words(); assert Person().add(w) and Person().add(w.lower().replace(" ", "-")); bad = w[:6] + ("A" if w[6] != "A" else "B") + w[7:]; assert not Person().add(bad) and not Person().add("hello") and not Person().add(""); q = Person(); old = q.id; q.add(w); assert q.id == p.id and old in q.by; step("the key survives paper; typing mistakes are noticed; older keys keep working")
    assert len(shut(p.id, "a", "x")) == len(shut(p.id, "a" * 200, "x")); step("short and longer texts look the same size")


def guard():
    main, desk = pcs["Main"], pcs["Desk"]; k = {"X-Raidllm-Key": main.key}; do = json.dumps(dict(do="settings", text="hacked"))
    for path in ("/events", "/chat/settings", "/search?q=a", "/nothing", "/chat/../page.json"): assert main.ask(path, head={})[0] == 401 and main.ask(path, head={"X-Raidllm-Key": "x"})[0] == 401
    assert main.ask("/do", head={}, raw=do)[0] == 401; step("nothing without the key")
    for h in ({"Host": "evil.example"}, {"Host": f"evil.example:{main.port}"}, {"Origin": "http://evil.example"}, {"Origin": "null"}, {"Origin": f"http://127.0.0.1:{main.port + 1}"}):
        for path in ("/", "/app.js", "/chat/settings"): assert main.ask(path, head=dict(k, **h))[0] == 403, h
        assert main.ask("/do", head=dict(k, **h), raw=do)[0] == 403
    assert main.ask("/do", head=dict(k, Origin=f"http://localhost:{main.port}"), raw=json.dumps(dict(do="settings", text="")))[0] == 200; step("other sites and other names are refused even with the key")
    assert main.key != desk.key and desk.ask("/chat/settings", head=k)[0] == 401; step("each computer has its own key")
    for raw in ("", "x", "[]", "{}", '{"do":1}', '{"do":"_answer"}', '{"do":"send"}', '{"do":"send","cid":"../../../x","uid":"aaaaaa","aid":"bbbbbb","text":"x"}', '{"do":"send","cid":"settings","uid":"aaaaaa","aid":"bbbbbb","text":"x"}', '{"do":"drop","cid":"settings"}',
                '{"do":"send","cid":"aaaaaa","parent":"cccccc","uid":"aaaaaa","aid":"bbbbbb","text":"x"}', '{"do":"send","cid":"aaaaaa","uid":"aaaaaa","aid":"bbbbbb","text":"x","files":[1]}', '{"do":"model","name":"../x"}', '{"do":"branch","cid":"aaaaaa","aid":"bbbbbb","nid":"dddddd","k":0,"token":1}'):
        code, out = main.ask("/do", raw=raw or " "); assert code == 400 and "error" in out, (raw, code, out)
    assert main.ask("/app.py")[0] == main.ask("/../chats.py")[0] == 404; step("nonsense is refused and changes nothing")
    for a in (dict(do="allow", answer="yes"), dict(do="remove", name="Lap")): desk.ask("/do", a)
    time.sleep(1.5); assert "Lap" in main.mine["paired"] and any(d["name"] == "Lap" for d in main.view["devices"]); step("a helper's page cannot let computers in or remove them")
    s = __import__("socket"); ip = [x for x in subprocess.run(["hostname", "-I"], capture_output=True, text=True).stdout.split() if "." in x]
    for i in ip:
        try: s.create_connection((i, main.port), 1).close(); raise SystemExit("the page can be reached from the network")
        except OSError: pass
    step(f"not reachable from the network (tried {', '.join(ip) or 'no other address'})")
    c, a = main.send("Say hello."); assert main.done(c, a)["state"] == "done"; assert "Traceback" not in main.text + desk.text; step("still answers")


def lost():
    main, desk, lap = pcs.values(); q = "Describe a morning at a market in about 70 words."
    was = desk.view["leader"]["name"]; c, a = desk.send(q); desk.until(lambda: len(desk.live.get(a, "").split()) > 20); said, t = desk.live[a], time.monotonic(); main.kill(); step("main computer killed mid-answer"); e, g = desk.send("Say hello."); step("a question sent into the gap was accepted")
    lead = desk.until(lambda: next((p for p in (desk, lap) if p.mine.get("lead") and p.view.get("phase") == "chat"), None), 40); step(f"{lead.name} leads after {time.monotonic() - t:.1f}s")
    desk.until(lambda: len(desk.live.get(a, "")) > len(said) + 40, 60); step(f"new words on the same page {time.monotonic() - t:.1f}s after the loss"); assert desk.live[a].startswith(said)
    n = desk.done(c, a, "done", t=150); assert n["text"].startswith(said) and n["text"] == desk.live[a]; m = [x for x in n["marks"] if x["kind"] == "lead"]; assert m and m[0]["who"] == was and len(said) - 5 <= m[0]["off"] <= len(said) + 60, n["marks"]; step(f"finished, with a mark where it happened: {m[0]}")
    assert len(n["crew"]) > 1 and n["crew"][0][0] == 0 and was in str(n["crew"][0]) and was not in str(n["crew"][-1]) and all(c[1][0][2] == 0 and c[1][-1][3] == 24 for c in n["crew"]); step(f"who held what is recorded: {[(o, [x[1:] for x in c]) for o, c in n['crew']]}")
    assert desk.done(e, g)["state"] == "done"; step("and the question from the gap was answered")
    lap.until(lambda: lap.ask("/chat/" + c)[1] == desk.ask("/chat/" + c)[1], 5, "the copies differ"); c2, b = lap.send("What did I ask you to describe? One sentence.", c, a); assert "market" in lap.done(c2, b)["text"]; step("the other page goes on with the same conversation")
    main.text = ""; main.on(); main.open(); main.until(lambda: main.ask("/chat/" + c)[1] == desk.ask("/chat/" + c)[1], 40, "the returning computer did not catch up"); assert not main.mine["lead"]; step("the old main computer is back and has everything it missed")
    main.until(lambda: main.mine.get("able"), 60); main.do("here"); main.until(lambda: main.mine["lead"] and main.view.get("phase") == "chat", 40); c3, d = desk.send("Say hello.", c, b); assert desk.done(c3, d)["state"] == "done"; step("moved the chat back with one click")
    if any("Traceback" in p.text for p in pcs.values()): raise SystemExit("something crashed: " + "".join(p.text[-1500:] for p in pcs.values()))


if what in ("store", "seal"): globals()[what](); step("PASSED"); raise SystemExit
MODELS, BASE = os.path.join(os.environ["RAIDLLM_HOME"], "models"), tempfile.mkdtemp(prefix="raidllm-test-"); PORT = random.randrange(20000, 40000)
cluster, pcs, trusted = secrets.token_hex(8), {}, {}
signal.signal(signal.SIGTERM, lambda *a: sys.exit("stopped from outside"))
@atexit.register
def end():
    for p in pcs.values():
        try: p.p and p.kill()
        except ProcessLookupError: pass
    shutil.rmtree(BASE, ignore_errors=True)
pcs["Main"] = Pc("Main", ["start", "--port", str(PORT), "--wait", "3", "--model", os.environ.get("MODEL", "smollm2-1.7b"), "--context", "2048"], {0})
for i, n in enumerate(("Desk", "Lap")):
    id, key = secrets.token_hex(16), secrets.token_hex(32)
    if what == "private": id = "f0"[i] + id[1:]      # with equal room the lower number leads next: not the one who asks
    trusted[id] = dict(name=n, key=key, since=0); pcs[n] = Pc(n, ["join", "--threads", "1"], {i + 1})
    json.dump({cluster: dict(id=id, key=key, name=n, main="Main", cluster=cluster, once=False, addr=["127.0.0.1", PORT])}, open(pcs[n].home + "/known.json", "w"))
json.dump(dict(cluster=cluster, devices=trusted), open(pcs["Main"].home + "/trusted.json", "w"))
for p in pcs.values(): p.on()
for p in pcs.values(): p.open()
for p in pcs.values(): p.until(lambda: p.view.get("phase") == "chat" and p.mine.get("able"), 90, "never became ready")
step("three computers ready, each with its own page")
if what == "hold":
    json.dump({p.name: dict(url=p.url, pid=p.p.pid) for p in pcs.values()}, open(os.environ.get("HOLD", BASE + "/pages.json"), "w")); [print(p.name, p.url, flush=True) for p in pcs.values()]; time.sleep(float(os.environ.get("SECS", 600)))
else: globals()[what](); step("PASSED")
