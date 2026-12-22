"""The chat page. Every computer serves it, to itself only, and all show the same.

Whoever leads sends what the pages need to the others over the existing encrypted
connections. So when the leader is lost, the page on another computer stays open
and carries on; it only learns that someone else leads now.

The server listens on 127.0.0.1. Other programs and web sites on this computer
cannot use it without the key, which is part of the address that raidllm prints.
"""
import errno, hmac, json, os, queue, secrets, sys, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit
from . import pair, private

PORT = int(os.environ.get("RAIDLLM_PAGE_PORT", 7422))
HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "page")
FILES = {"/": ("index.html", "text/html"), "/app.js": ("app.js", "text/javascript"),
         "/text.js": ("text.js", "text/javascript"), "/app.css": ("app.css", "text/css"),
         "/icon.svg": ("icon.svg", "image/svg+xml"),
         **{f"/fonts/{f}.woff2": (f"fonts/{f}.woff2", "font/woff2") for f in ("b612", "b612-bold", "atkinson-mono")}}
RULES = ("default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self' data: blob:; connect-src 'self'; font-src 'self'; "
         "frame-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'")
# Programs written by the model run in here: no network, no access to the page.
FRAME = (b"<!doctype html><meta charset=utf-8><script>addEventListener('message',e=>{if(e.source!==parent)return;"
         b"document.open();document.write(e.data);document.close()},{once:true});parent.postMessage('ready','*')</script>")
FRAME_RULES = ("sandbox allow-scripts; default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
               "img-src data: blob:; font-src data:; media-src data: blob:; frame-ancestors 'self'")


class Hub:
    """What the pages on this computer show."""

    def __init__(self, chats, **mine):
        self.chats, self.mine, self.view, self.live = chats, mine, {}, None
        self.subs, self.lock = [], threading.RLock()
        self.act = lambda a: dict(error="Still starting.")
        self.key = lambda: None               # the owner's secret key, for paper
        self.far = None                       # leading: how to reach the pages on other computers
        chats.on_change = self.changed

    def _emit(self, ev, far=True):
        with self.lock:
            for q in list(self.subs):
                try:
                    q.put_nowait(ev)
                except queue.Full:            # a page that sleeps: it reconnects and starts afresh
                    self.subs.remove(q)
                    q.dead = True
        if far and self.far:
            self.far(dict(t="page", ev=ev))

    def changed(self, patch):
        mine = self.chats.shown(patch)
        if mine and patch["id"] == self.chats.rules:
            self._emit(dict(t="chat", chat=dict(mine, id="settings")), far=False)
        elif mine and patch["id"] != "settings":
            self._emit(dict(t="chat", chat=mine), far=False)
        if self.far:
            self.far(dict(t="chat", chat=patch))

    def set_view(self, view):
        if view != self.view:
            self.view = view
            self._emit(dict(t="view", view=view))

    def set_mine(self, **kw):
        new = dict(self.mine, **kw)
        if new != self.mine:
            self.mine = new
            self._emit(dict(t="mine", mine=new), far=False)

    def say(self, cid, nid, off, add, key=None):
        """Part of an answer: text from position off on is replaced by add. key: for a
        private one; only its owner can make the same key and read along."""
        with self.lock:
            old = self.live["text"] if self.live and self.live["nid"] == nid else ""
            self.live = dict(cid=cid, nid=nid, text=old[:off] + add, key=key)
            ev = dict(t="live", cid=cid, nid=nid, off=off, add=add)
            if self.chats.mine(cid):
                self._emit(ev, far=not key)
            if key and self.far:
                self.far(dict(t="page", ev=self._sealed(ev, key)))

    @staticmethod
    def _sealed(ev, key):
        return dict(t="live", cid=ev["cid"], nid=ev["nid"], box=private.lock(bytes.fromhex(key), [ev["off"], ev["add"]], ev["nid"]))

    def silent(self):
        self.live = None

    def heard(self, ev):
        """Following: an event from the leader."""
        if ev["t"] == "view":
            self.set_view(ev["view"])
            if not ev["view"].get("busy"):
                self.live = None
        elif ev["t"] == "live" and "box" in ev:
            c, p = self.chats.d.get(ev["cid"]) or {}, self.chats.person
            if c.get("owner") in p.by:
                key = p.live(c["owner"], ev["cid"], ev["nid"])
                x = private.unlock(key, ev["box"], ev["nid"])
                if x:
                    self.say(ev["cid"], ev["nid"], *x, key.hex())
        elif ev["t"] == "live":
            self.say(ev["cid"], ev["nid"], ev["off"], ev["add"])
        elif ev["t"] == "note":
            self._emit(ev)

    def catch_up(self, far=False):
        """What a page needs that has just opened (or a computer that just joined)."""
        out, x = [dict(t="view", view=self.view)], self.live
        if x:
            ev = dict(t="live", cid=x["cid"], nid=x["nid"], off=0, add=x["text"])
            if far and x.get("key"):
                out.append(self._sealed(ev, x["key"]))
            elif far or self.chats.mine(x["cid"]):
                out.append(ev)
        return out

    def subscribe(self):
        q = queue.Queue(5000)
        q.dead = False
        with self.lock:
            for ev in [dict(t="hello", chats=self.chats.list(), mine=self.mine, settings=self.chats.full(self.chats.rules))] \
                    + self.catch_up():
                q.put(ev)
            self.subs.append(q)
        return q

    def unsubscribe(self, q):
        with self.lock:
            if q in self.subs:
                self.subs.remove(q)


class Page:
    """The server itself."""

    def __init__(self, hub):
        self.hub = hub
        d = pair.load("page.json", {})
        if not d.get("key"):
            d = dict(key=secrets.token_urlsafe(24))
            pair.save("page.json", d)
        self.key = d["key"]
        page = self

        class Handler(BaseHTTPRequestHandler):
            server_version, sys_version = "raidllm", ""

            def log_message(self, *a):
                pass

            def do_GET(self):
                page.get(self)

            def do_POST(self):
                page.post(self)

        class Server(ThreadingHTTPServer):
            daemon_threads, allow_reuse_address = True, os.name != "nt"

            def handle_error(self, *a):
                if not isinstance(sys.exc_info()[1], OSError):     # a closed tab is not an error
                    super().handle_error(*a)
        for port in [*range(PORT, PORT + 20), 0]:
            try:
                self.http = Server(("127.0.0.1", port), Handler)
                break
            except OSError as e:
                if e.errno not in (errno.EADDRINUSE, errno.EACCES, 10013, 10048):
                    raise
        self.port = self.http.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}/#key={self.key}"
        threading.Thread(target=self.http.serve_forever, daemon=True).start()

    def close(self):
        self.http.shutdown()
        self.http.server_close()

    # ---- answering
    def _head(self, r, code, kind, size=None, rules=RULES):
        r.send_response(code)
        r.send_header("Content-Type", kind + ("" if kind.startswith("font") else "; charset=utf-8"))
        if size is not None:
            r.send_header("Content-Length", str(size))
        r.send_header("Cache-Control", "no-store")
        r.send_header("Content-Security-Policy", rules)
        r.send_header("X-Content-Type-Options", "nosniff")
        r.send_header("Referrer-Policy", "no-referrer")
        r.send_header("Cross-Origin-Resource-Policy", "same-origin")
        r.end_headers()

    def _send(self, r, code, obj):
        b = json.dumps(obj, ensure_ascii=False).encode()
        self._head(r, code, "application/json", len(b))
        r.wfile.write(b)

    def _allowed(self, r, open_file=False):
        """Refuse other names for this address (a web site may point its name here)
        and, for everything but the bare page, anyone without the key."""
        names = (f"127.0.0.1:{self.port}", f"localhost:{self.port}")
        origin = r.headers.get("Origin")
        if r.headers.get("Host") not in names or origin not in (None, *("http://" + n for n in names)):
            self._send(r, 403, dict(error="Not for you."))
        elif open_file or hmac.compare_digest(r.headers.get("X-Raidllm-Key", "").encode(), self.key.encode()):
            return True
        else:
            self._send(r, 401, dict(error="Open the address that raidllm printed. It contains the key."))
        return False

    def get(self, r):
        u = urlsplit(r.path)
        if u.path == "/frame":
            # Its own origin is opaque, so the Origin rule cannot apply. It holds nothing.
            self._head(r, 200, "text/html", len(FRAME), FRAME_RULES)
            r.wfile.write(FRAME)
        elif u.path in FILES:
            if self._allowed(r, True):
                name, kind = FILES[u.path]
                with open(os.path.join(HERE, name), "rb") as f:
                    b = f.read()
                self._head(r, 200, kind, len(b))
                r.wfile.write(b)
        elif not self._allowed(r):
            pass
        elif u.path == "/events":
            self.events(r)
        elif u.path.startswith("/chat/"):
            c = self.hub.chats.full(u.path[6:])
            self._send(r, 200 if c else 404, c or dict(error="That conversation is gone."))
        elif u.path == "/key":
            self._send(r, 200, dict(words=self.hub.key()))
        elif u.path == "/search":
            self._send(r, 200, self.hub.chats.search(parse_qs(u.query).get("q", [""])[0][:200]))
        else:
            self._send(r, 404, dict(error="Nothing here."))

    def events(self, r):
        self._head(r, 200, "text/event-stream")
        q = self.hub.subscribe()
        try:
            while not q.dead:
                try:
                    ev = json.dumps(q.get(timeout=5), ensure_ascii=False)
                except queue.Empty:
                    ev = '{"t":"beat"}'
                r.wfile.write(ev.encode() + b"\n")
                r.wfile.flush()
        except OSError:
            pass
        finally:
            self.hub.unsubscribe(q)

    def post(self, r):
        if not self._allowed(r):
            return
        try:
            n = int(r.headers.get("Content-Length", 0))
            if n > 8 << 20:
                return self._send(r, 413, dict(error="That is too large."))
            a = json.loads(r.rfile.read(n))
            out = self.hub.act(a) if r.path == "/do" and isinstance(a, dict) else dict(error="Nothing here.")
        except (ValueError, KeyError, TypeError, AttributeError):
            out = dict(error="That request made no sense.")
        self._send(r, 200 if "error" not in out else 400, out)


def show(url):
    """Open the browser if there is one to see it."""
    import webbrowser
    if sys.platform.startswith("linux") and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        return False
    try:
        return webbrowser.open(url)
    except Exception:
        return False
