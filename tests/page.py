"""The chat page: what it answers, whom it refuses, that chats stay on one computer, and that it outlives the main one.
usage: RAIDLLM_HOME=... [MODEL=...] python tests/page.py SCENARIO
  store    conversations are saved for this user only, read back, and deleted for good
  talk     answers, stop, continue, versions, another word, files, search, deletion, settings
  guard    other web sites, other names, missing keys, nonsense, and powers a helper must not have
  own      every computer has its own conversations, and the others never get a word of them: on disk, on their pages, in their windows
  many     three people ask at the same time and get their words at the same time; then one after the other
  lost     the main computer is killed while three people get answers: all three go on
  few      two of three computers are lost at once while four answers are written: the last one has room for fewer, and all four are finished
  hold     start three computers, print their pages, and wait (to look around by hand)
store needs no model. The others start real 'raidllm' programs."""
import atexit, json, os, random, secrets, shutil, signal, subprocess, sys, tempfile, time
from pc import Pc, crashed, new, step
what = sys.argv[1]


def store():
    from raidllm.chats import Chats, ok
    d = tempfile.mkdtemp()
    try:
        c, cid, q, a = Chats(d + "/x"), new(), new(), new(); news = []; c.on_change = lambda p: news.append(json.dumps(p))
        c.put(cid, dict(id=q, parent=None, role="user", text="hello heron", at=1, state="done", v=0)); n = dict(id=a, parent=q, role="assistant", text="", at=2, state="queued", v=0, seed=1, secret=5); c.put(cid, n); c.set(cid, title="Birds", leaf=a)
        assert c.put(cid, dict(n, state="busy", text="Hi", ids=[1])) and not c.put(cid, n) and c.node(cid, a)["text"] == "Hi"; assert c.put(cid, dict(n, v=1)) and not c.put(cid, dict(n, state="done", text="late")); step("late news about a message changes nothing")
        open(d + "/x/broken.json", "w").write("{"); open(d + "/x/abcdef.json", "w").write('{"id":"abcdef","nodes":{"a":5}}'); e = Chats(d + "/x"); assert e.full(cid) == c.full(cid) and e.list() == c.list() and len(e.d) == 1
        assert os.name == "nt" or os.stat(f"{d}/x/{cid}.json").st_mode & 0o77 == 0 and os.stat(d + "/x").st_mode & 0o77 == 0; step("saved, private to this user, and read back despite damaged files beside it")
        assert c.d[cid]["salt"] == e.d[cid]["salt"] and c.d[cid]["salt"] not in json.dumps(c.full(cid)) + "".join(news) and "secret" not in c.node(cid, a); assert [h["id"] for h in c.search("HERON hello")] == [cid] and not c.search("heron stork"); step("the page never gets what is only for the program; search works")
        c.drop(cid); assert not c.d and not [f for f in os.listdir(d + "/x") if cid in f] and not Chats(d + "/x").d; m = Chats(None); m.put(cid, n); assert m.node(cid, a); step("deleted: the file is gone")
    finally: shutil.rmtree(d)
    good = dict(id="abcdef", parent=None, role="user", text="x", at=1, state="done", v=0); assert ok(good)
    for k, v in dict(id="../../x", parent=5, role="root", text=None, at="1", state="x", v="1", files=5, ids="x", odds=1, marks={"a": 1}, crew=7).items(): assert not ok(dict(good, **{k: v})), k
    assert not any(map(ok, (None, 5, [], {}, "x"))); step("malformed messages are refused")


def talk():
    main, desk = pcs["Main"], pcs["Desk"]
    c, a = main.send("What is the capital of France? One sentence."); n = main.done(c, a); assert "Paris" in n["text"] and n["state"] == "done" and n["stats"]["rate"], n; step(f"answered: {n['text']!r}, {n['stats']['rate']} per second")
    assert "".join(o[2] for o in n["odds"]) == n["text"] and len(n["odds"]) == len(n["ids"]); step("the word choices spell the answer exactly")
    k, x = desk.send("What is the capital of Italy? One sentence."); n = desk.done(k, x); assert "Rome" in n["text"], n; k, x = desk.send("And of Spain? One sentence.", k, x); m = desk.done(k, x); assert "Madrid" in m["text"] and m["stats"]["reused"] > 0, m; step(f"asked on a helper: {m['text']!r}, {m['stats']['reused']} of {m['stats']['read']} tokens still in memory")
    b = new(); desk.do("again", cid=k, aid=x, nid=b, taste="lively"); y = desk.done(k, b); assert desk.node(k, x)["text"] == m["text"] and y["parent"] == m["parent"]; step(f"another version, the first one kept: {y['text']!r}")
    c, a = desk.send("Write a story of 300 words about a lighthouse.", taste="balanced"); desk.words(a, 25); t = time.monotonic(); desk.do("stop", cid=c, aid=a); n = desk.done(c, a); assert n["state"] == "stopped"; step(f"stopped after {time.monotonic() - t:.1f}s, {len(n['ids'])} tokens")
    k = next(i for i, o in enumerate(n["odds"]) if i > 3 and o[1]); alt = n["odds"][k][1][0]; z = new(); desk.do("branch", cid=c, aid=a, k=k, token=alt[0], nid=z); desk.words(z, 15); desk.do("stop", cid=c, aid=z); q = desk.done(c, z)
    assert q["ids"][:k] == n["ids"][:k] and q["ids"][k] == alt[0] and q["text"].startswith("".join(o[2] for o in n["odds"][:k]) + alt[2]) and "".join(o[2] for o in q["odds"]) == q["text"]; step(f"took {alt[2]!r} instead of {n['odds'][k][2]!r} and went on from there")
    desk.do("go", cid=c, aid=a); desk.until(lambda: len(desk.live.get(a, "")) > len(n["text"]) + 60); desk.do("stop", cid=c, aid=a); m = desk.done(c, a, "stopped", "done"); assert len(m["ids"]) > len(n["ids"]) and m["ids"][:len(n["ids"])] == n["ids"]; step("continued where it had stopped")
    c3, f = main.send("What is the password in the file? Only the password.", files=[dict(name="notes.txt", text="The meeting is at 9.\nThe password is heron-42.\n")]); n = main.done(c3, f); assert "heron-42" in n["text"], n["text"]; step("read a file")
    c4, f = desk.send("Summarize.", files=[dict(name="big.txt", text="word and stone " * 3000)]); n = desk.done(c4, f); assert n["state"] == "failed" and "too long" in n["why"]; step("too long: " + n["why"])
    r = desk.ask("/search?q=lighthouse")[1]; assert [h["id"] for h in r] == [c]; desk.do("title", cid=c, title="  The\nlight "); desk.do("pin", cid=c, pin=True); d = desk.ask("/chat/" + c)[1]; assert d["title"] == "The light" and d["pin"]; step("search, rename and pin")
    assert desk.kept("lighthouse"); desk.do("drop", cid=c); assert desk.ask("/chat/" + c)[0] == 404 and not desk.ask("/search?q=lighthouse")[1] and not desk.kept("lighthouse"); step("deleted: gone from the page and from the disk")
    main.do("settings", text="Always answer in exactly one word."); c5, f = main.send("What colour is the sky on a clear day?"); n = main.done(c5, f); assert len(n["text"].split()) <= 3, n["text"]; step(f"instructions are followed: {n['text']!r}"); main.do("settings", text="")
    c7, g = desk.send("Tell me about rivers."); desk.words(g, 5); desk.do("drop", cid=c7); main.until(lambda: not main.view.get("busy"), 10); time.sleep(1); assert desk.ask("/chat/" + c7)[0] == 404 and not desk.kept("rivers"); step("deleted while answering: stopped, and it stayed deleted")
    main.type("What is the capital of Nigeria? One sentence."); m = main.see(r"(Abuja.*?)\n\n\[\d+ tokens"); c8 = main.ask("/search?q=Abuja")[1]; assert len(c8) == 1; step(f"typed in the window: {m[1]!r}, and it is on the page of this computer"); crashed(pcs)


def own():
    main, desk, lap = pcs.values(); secret = {"Main": "Zanzibar", "Desk": "Samarkand", "Lap": "Valparaiso"}
    def apart():
        for p in pcs.values():
            for q, x in secret.items():
                here = p.raw + p.text + json.dumps(p.ask("/search?q=" + x)[1]) + json.dumps(p.ask("/search?q=a")[1])
                assert (x in here) == (p.name == q) and bool(p.kept(x)) == (p.name == q), (p.name, "has", x, p.kept(x))
    ids = {n: pcs[n].send(f"Tell me one sentence about {x}.") for n, x in secret.items()}; said = {}
    for n, (c, a) in ids.items(): x = pcs[n].done(c, a); assert x["state"] == "done" and pcs[n].live[a] == x["text"], x; said[n] = x["text"]; step(f"{n}: {x['text']!r}")
    time.sleep(1); apart(); assert all(len(p.ask("/search?q=e")[1]) == 1 for p in pcs.values()); step("each one has its own conversation; the others have nothing of it: page, search, window or disk")
    for p in pcs.values():
        for n, (c, a) in ids.items():
            if n != p.name:
                assert p.ask("/chat/" + c)[0] == 404
                for do in ("go", "again", "branch"): code, out = p.ask("/do", dict(do=do, cid=c, aid=a, nid=new(), k=0, token=1)); assert code == 400, (do, out)
                for do in ("stop", "drop", "title", "pin", "leaf"): p.ask("/do", dict(do=do, cid=c, aid=a, nid=a, title="x", pin=True))
    time.sleep(1); assert all(pcs[n].node(*i)["text"] == said[n] for n, i in ids.items()) and all(len(p.ask("/search?q=e")[1]) == 1 for p in pcs.values()); step("nobody can open, change or delete what is on another computer")
    c, b = desk.send("Write 100 words about the markets of Samarkand.", *ids["Desk"]); text = desk.words(b, 20); lap.do("stop", cid=c, aid=b); main.do("stop", cid=c, aid=b); main.kill(); n = desk.done(c, b, "done", t=150); assert n["text"].startswith(text)
    main.on(); main.open(); main.until(lambda: main.mine.get("away") is False and main.view.get("phase") == "chat", 60); time.sleep(1); apart(); step("the same after the main computer was lost and came back"); crashed(pcs)


def many():
    main, desk, lap = pcs.values(); assert main.view["many"] and main.view["lanes"] >= 3, main.view; q = "Describe %s in about 60 words."; t0 = time.monotonic()
    asks = [(p, *p.send(q % x)) for p, x in ((main, "a harbour"), (desk, "a forest"), (lap, "a desert"), (desk, "a library"))]; main.until(lambda: main.view["busy"] == 4, 30, "not all at once"); step(f"four questions from three people, all being answered; room for {main.view['lanes']}")
    out = [p.done(c, a, "done", t=170) for p, c, a in asks]; took = time.monotonic() - t0; first = [p.when[a][0] for p, _, a in asks]; last = [p.when[a][-1] for p, _, a in asks]; assert max(first) < min(last), "they did not get words at the same time"
    step(f"words came for all at the same time: {sum(n['stats']['tokens'] for n in out)} tokens in {took:.1f}s, each {[n['stats']['rate'] for n in out]} per second")
    code, r = desk.ask("/do", dict(do="many", on=False)); assert code == 400; main.do("many", on=False); lap.until(lambda: lap.view["many"] is False, 5); step("the leading computer chose one after the other; the others see it")
    t0 = time.monotonic(); desk1 = desk.send(q % "a mountain"); desk.words(desk1[1], 3); desk2 = desk.send(q % "a lake"); time.sleep(.3); lap1 = lap.send(q % "a street"); lap.until(lambda: lap.mine["queue"].get(lap1[1]) == 2, 5, "no place in the queue"); main.until(lambda: (main.view["busy"], main.view["waiting"]) == (1, 2), 3, "wrong counts"); assert desk1[1] not in lap.raw; step("one is answered, two wait and know their place")
    a, b, c = desk.done(*desk1, t=170), desk.done(*desk2, t=170), lap.done(*lap1, t=170); w = desk.when[desk1[1]], desk.when[desk2[1]], lap.when[lap1[1]]; assert w[0][-1] <= w[1][0] and w[1][-1] <= w[2][0]; step(f"one after the other: {sum(n['stats']['tokens'] for n in (a, b, c))} tokens in {time.monotonic() - t0:.1f}s, each {[n['stats']['rate'] for n in (a, b, c)]} per second")
    assert json.load(open(main.home + "/settings.json")) == dict(many=False); main.do("many", on=True); x = [(p, *p.send("Say hello.")) for p in pcs.values()]; [p.done(c, a, "done") for p, c, a in x]; step("and back to everyone at once"); crashed(pcs)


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
    desk.ask("/do", dict(do="many", on=False)); time.sleep(1.5); assert main.view["many"] and "Lap" in main.mine["paired"] and any(d["name"] == "Lap" for d in main.view["devices"]); step("a helper's page cannot let computers in or remove them")
    s = __import__("socket"); ip = [x for x in subprocess.run(["hostname", "-I"], capture_output=True, text=True).stdout.split() if "." in x]
    for i in ip:
        try: s.create_connection((i, main.port), 1).close(); raise SystemExit("the page can be reached from the network")
        except OSError: pass
    step(f"not reachable from the network (tried {', '.join(ip) or 'no other address'})")
    c, a = main.send("Say hello."); assert main.done(c, a)["state"] == "done"; assert "Traceback" not in main.text + desk.text; step("still answers")


def lost():
    main, desk, lap = pcs.values(); was = main.view["leader"]["name"]
    asks = {p.name: (p, *p.send(f"Describe {x} in about 70 words.")) for p, x in ((main, "a harbour"), (desk, "a market"), (lap, "a forest"))}; said = {n: p.words(a, 15) for n, (p, c, a) in asks.items()}; t = time.monotonic(); main.kill(); step("the main computer is killed while three people get their answers"); e, g = desk.send("Say hello."); step("a question sent into the gap was accepted")
    lead = desk.until(lambda: next((p for p in (desk, lap) if p.mine.get("lead") and p.view.get("phase") == "chat"), None), 40); step(f"{lead.name} leads after {time.monotonic() - t:.1f}s")
    for p in (desk, lap):
        _, c, a = asks[p.name]; p.until(lambda: len(p.live.get(a, "")) > len(said[p.name]) + 40, 60); assert p.live[a].startswith(said[p.name]); step(f"{p.name}: new words on the same page {time.monotonic() - t:.1f}s after the loss")
    for p in (desk, lap):
        _, c, a = asks[p.name]; n = p.done(c, a, "done", t=150); assert n["text"].startswith(said[p.name]) and n["text"] == p.live[a]; m = [x for x in n["marks"] if x["kind"] == "lead"]; assert len(m) == 1 and m[0]["who"] == was and m[0]["to"] == lead.name and len(said[p.name]) - 5 <= m[0]["off"] <= len(said[p.name]) + 90, n["marks"]
        assert len(n["crew"]) > 1 and n["crew"][0][0] == 0 and was in str(n["crew"][0]) and was not in str(n["crew"][-1]) and all(c[1][0][2] == 0 and c[1][-1][3] == 24 for c in n["crew"]), n["crew"]; step(f"{p.name}: finished, longest silence {p.gap(a):.1f}s, marked where it happened: {m[0]}")
    assert desk.done(e, g)["state"] == "done"; step("and the question from the gap was answered"); _, c, a = asks["Main"]
    main.on(); main.open(); main.until(lambda: main.mine.get("away") is False and main.view.get("phase") == "chat", 60); n = main.node(c, a); assert n["state"] == "stopped" and n["text"] and main.live.get(a) is None; assert not main.mine["lead"]; main.do("go", cid=c, aid=a); m = main.done(c, a, "done", t=120); assert m["text"].startswith(n["text"]); step(f"the main computer is back; its own answer had stopped after {len(n['ids'])} tokens and was continued")
    main.until(lambda: main.mine.get("able"), 60); c3, d = desk.send("Describe a river in about 70 words."); said = desk.words(d, 10); main.do("here"); main.until(lambda: main.mine["lead"] and main.view.get("phase") == "chat", 40); n = desk.done(c3, d, t=120); assert n["state"] == "done" and n["text"].startswith(said) and n["marks"][-1]["kind"] == "move", n; step(f"it leads again after one click, and the answer that was being written went on, longest silence {desk.gap(d):.1f}s"); crashed(pcs)


def few():
    main, desk, lap = pcs.values(); room = main.view["lanes"]; assert room >= 4, room; q = [f"Describe {x} in about 40 words." for x in ("a harbour", "a market", "a forest", "a lake")]
    asks = [desk.send(x) for x in q]; said = [desk.words(a, 8) for _, a in asks]; t = time.monotonic(); main.kill(); lap.kill(); step(f"room for {room} answers, four being written, and two of three computers are killed")
    desk.until(lambda: desk.mine.get("lead") and desk.view.get("phase") == "chat", 40); left = desk.view["lanes"]; assert left < room; step(f"the last one leads after {time.monotonic() - t:.1f}s and has room for {left}")
    if left < 4: desk.until(lambda: any(desk.mine["queue"].values()), 10, "nobody waits"); step(f"waiting for a place: {sorted(desk.mine['queue'].values())}")
    out = [desk.done(c, a, "done", t=170) for c, a in asks]; assert all(n["text"].startswith(x) and n["text"] == desk.live[a] for n, x, (_, a) in zip(out, said, asks)); step(f"all four finished, longest silences {[round(desk.gap(a), 1) for _, a in asks]}")
    for x, n in zip(q, out): c, a = desk.send(x); assert desk.done(c, a, "done")["text"] == n["text"], x
    step("each is word for word what this computer says when nothing happens"); crashed({"Desk": desk})


if what == "store": store(); step("PASSED"); raise SystemExit
MODELS, BASE = os.path.join(os.environ["RAIDLLM_HOME"], "models"), tempfile.mkdtemp(prefix="raidllm-test-"); PORT = random.randrange(20000, 40000)
cluster, pcs, trusted = secrets.token_hex(8), {}, {}
signal.signal(signal.SIGTERM, lambda *a: sys.exit("stopped from outside"))
@atexit.register
def end():
    for p in pcs.values():
        try: p.p and p.kill()
        except ProcessLookupError: pass
    shutil.rmtree(BASE, ignore_errors=True)
env = dict(RAIDLLM_FIND_PORT=str(PORT + 1), RAIDLLM_PAGE_PORT=str(PORT + 100), **({"RAIDLLM_RAM_GB": "4.5" if what == "lost" else "6"} if what in ("many", "lost", "few") else {}))
pcs["Main"] = Pc("Main", ["start", "--port", str(PORT), "--wait", "3", "--model", os.environ.get("MODEL", "smollm2-1.7b"), "--context", "2048"], {0}, BASE, models=MODELS, **env)
for i, n in enumerate(("Desk", "Lap")):
    id, key = secrets.token_hex(16), secrets.token_hex(32)
    trusted[id] = dict(name=n, key=key, since=0); pcs[n] = Pc(n, ["join", "--threads", "1"], {i + 1}, BASE, models=MODELS, **env)
    json.dump({cluster: dict(id=id, key=key, name=n, main="Main", cluster=cluster, once=False, addr=["127.0.0.1", PORT])}, open(pcs[n].home + "/known.json", "w"))
json.dump(dict(cluster=cluster, devices=trusted), open(pcs["Main"].home + "/trusted.json", "w"))
for p in pcs.values(): p.on()
for p in pcs.values(): p.open()
for p in pcs.values(): p.until(lambda: p.view.get("phase") == "chat" and p.mine.get("able"), 90, "never became ready")
step("three computers ready, each with its own page")
if what == "hold":
    json.dump({p.name: dict(url=p.url, pid=p.p.pid) for p in pcs.values()}, open(os.environ.get("HOLD", BASE + "/pages.json"), "w")); [print(p.name, p.url, flush=True) for p in pcs.values()]; time.sleep(float(os.environ.get("SECS", 600)))
else: globals()[what](); step("PASSED")
