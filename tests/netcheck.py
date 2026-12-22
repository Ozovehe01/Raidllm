"""Pairing and connections: what should work does, what should not does not."""
import json, os, socket, stat, sys, tempfile, threading, time
os.environ["RAIDLLM_HOME"] = tempfile.mkdtemp()
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from raidllm import net, pair
got, bad, codes, asked = [], [], [], []
answer = ["yes"]
def approve(name, ip): asked.append(name); return answer[0]
T = pair.Trusted(); P = pair.Pairing(T, "Main-PC", approve, codes.append)
srv = net.Listener(T.key, lambda c, m, b: (got.append((m, b)), c.send(dict(t="echo"), b)), host="127.0.0.1", on_bad=bad.append, pairing=P.handle)
A = ("127.0.0.1", srv.port)
def fails(kind, f):
    try: f()
    except kind as e: return e
    raise SystemExit(f"should have failed with {kind}")
def fresh(): P.next_ok = 0
wrong = lambda: f"{(int(P.code) + 1) % 10**6:06d}"

b = pair.announce(srv.port, 17421, dict(name="Main-PC", cluster=T.d["cluster"]))
f = pair.look(17421, 1); assert f[0]["name"] == "Main-PC" and f[0]["addr"][1] == srv.port; print("found on the network:", f[0]["name"])
first = P.code
r = pair.pair(A, f"{first[:3]} {first[3:]}", "Old\x1b[31m-Laptop"); assert asked[-1] == "Old[31m-Laptop"; print("right code + yes: paired; control characters stripped from the name")
assert P.code != first; fails(pair.WrongCode, lambda: pair.pair(A, first, "again")); print("a used code no longer works"); fresh()
n = len(asked); fails(pair.WrongCode, lambda: pair.pair(A, wrong(), "x")); assert len(asked) == n; print("wrong code: refused, nobody is even asked")
e = fails(OSError, lambda: pair.pair(A, P.code, "x")); assert "too many" in str(e); print("right after a wrong code:", e)
fresh(); before = P.code; k = P.fails
while P.code == before: fresh(); fails(pair.WrongCode, lambda: pair.pair(A, wrong(), "x"))
print(f"code changed by itself after {P.fails} wrong tries"); fresh()
answer[0] = None; fails(pair.Refused, lambda: pair.pair(A, P.code, "x")); assert len(T.d["devices"]) == 1; print("right code + no: refused, nothing stored"); fresh()
answer[0] = "once"; o = pair.pair(A, P.code, "Guest"); disk = json.load(open(pair._path("trusted.json")))
assert T.key(o["id"]) and o["id"] not in disk["devices"] and list(pair.load("known.json", {}).values())[0]["id"] == r["id"]; print("allowed once: works now, never written to disk")
if os.name == "posix": assert all(stat.S_IMODE(os.stat(pair._path(x)).st_mode) == 0o600 for x in ("trusted.json", "known.json")); print("key files readable only by this user")

# an impostor main device that does not know the code
def impostor(l):
    s, _ = l.accept(); net._exact(s, 8); pair._put(s, b"ok")
    q = pair.SPAKE2_B(b"000000", idA=b"join", idB=b"c"); pair._put(s, q.start()); pair._put(s, b"c")
    q.finish(pair._take(s)); pair._take(s); pair._put(s, b"yes"); pair._put(s, os.urandom(80))
l = socket.create_server(("127.0.0.1", 0)); threading.Thread(target=impostor, args=(l,), daemon=True).start()
fails(pair.WrongCode, lambda: pair.pair(l.getsockname(), "123456", "x")); print("impostor main device: detected")

key = bytes.fromhex(r["key"]); back = threading.Event(); res = []
c = net.dial(A, r["id"], key, lambda c, m, b: (res.append(b), back.set())).start()
x = torch.randn(200, 2048).to(torch.bfloat16)
c.send(dict(t="x"), x); assert back.wait(5)
assert torch.equal(net.unpack(res[0], (200, 2048)), x); print("paired connection: round trip exact")
fails(net.BadKey, lambda: net.dial(A, r["id"], os.urandom(32), print)); print("right name, wrong key: refused")
fails(net.BadKey, lambda: net.dial(A, os.urandom(16).hex(), key, print)); print("unknown device: refused")
s = socket.create_connection(A); s.sendall(net.MAGIC + bytes.fromhex(r["id"]) + os.urandom(32) + bytes(16) + bytes(64)); time.sleep(.3)
assert len(got) == 1 and bad; print("a device that ignores our refusal and talks anyway: dropped")
def mitm(l):                                  # flips one bit
    a, _ = l.accept(); b = socket.create_connection(A); n = [0]
    def pump(x, y, flip):
        try:
            while d := x.recv(65536):
                n[0] += len(d)
                if flip and n[0] > 400: d = d[:-1] + bytes([d[-1] ^ 1])
                y.sendall(d)
        except OSError: pass
        for q in (x, y):
            try: q.shutdown(2)
            except OSError: pass
    threading.Thread(target=pump, args=(b, a, False), daemon=True).start(); pump(a, b, True)
l = socket.create_server(("127.0.0.1", 0)); threading.Thread(target=mitm, args=(l,), daemon=True).start()
gone = threading.Event()
c = net.dial(l.getsockname(), r["id"], key, print, lambda c: gone.set()).start()
c.send(dict(t="secret"), b"hello" * 100); assert gone.wait(5); assert len(got) == 1; print("tampered message: rejected, connection dropped")
assert T.remove("OLD[31m-laptop") == [r["id"]]; fails(net.BadKey, lambda: net.dial(A, r["id"], key, print)); print("removed device: refused")
assert pair.Trusted().d["devices"] == {}; print("ALL PASSED")
