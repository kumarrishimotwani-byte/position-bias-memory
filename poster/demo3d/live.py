"""Run the live 3D demo.

    python poster/demo3d/live.py            # then use the browser window it opens

A small web server on this computer only. The page draws; engine.py computes
every step with the project code. Stop it with Ctrl+C.
"""
from __future__ import annotations

import argparse
import json
import threading
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from results import load_results

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
THREE = ROOT / "data/demo/vendor/three.min.js"
MAX_BODY = 10_000


def build_page(state: dict) -> str:
    """The replay viewer, started empty, with the live controls added."""
    x, y = state["pos"]
    drive = {"id": 0, "regime": state["regimes"][state["regime"]], "goal": [x, y], "reached": False,
             "path": [[x, y]], "hit": [], "hazards": state["hazards"][state["regime"]],
             "memories": {}, "predNone": [], "runs": {"naive": [], "pbm": [], "cascade": []}}
    data = {"k": state["k"], "terrain": state["terrain"], "drives": [drive], "live": state,
            "results": load_results()}
    page = (HERE / "viewer.html").read_text(encoding="utf-8")
    payload = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    page = page.replace("/*__THREE__*/", THREE.read_text(encoding="utf-8"), 1)
    page = page.replace("/*__DATA__*/null", payload, 1)
    live = (HERE / "live.js").read_text(encoding="utf-8")
    return page.replace("<!--__LIVE__-->", f"<script>\n{live}\n</script>", 1)


def make_handler(demo, lock: threading.Lock):
    commands = {
        "/api/plan": lambda body: {"moves": demo.plan(body["goal"])},
        "/api/step": lambda body: demo.step(body["move"]),
        "/api/practise": lambda body: demo.practise(int(body["rounds"])),
        "/api/regime": lambda body: (demo.set_regime(int(body["regime"])), demo.state())[1],
        "/api/settings": lambda body: (demo.set_settings(**body), demo.state())[1],
        "/api/reset": lambda body: (demo.reset(), demo.state())[1],
    }

    class Handler(BaseHTTPRequestHandler):
        def local(self) -> bool:
            """Refuse requests that reach this server under another host name."""
            host = self.headers.get("Host", "").rsplit(":", 1)[0]
            return host in ("127.0.0.1", "localhost")

        def send(self, status: int, content: str, kind: str = "application/json") -> None:
            raw = content.encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", f"{kind}; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            if not self.local() or self.path.split("?")[0] != "/":
                return self.send(404, '{"error": "not found"}')
            with lock:
                demo.new_route()  # a reloaded page starts with an empty chart
                page = build_page(demo.state())
            self.send(200, page, "text/html")

        def do_POST(self):
            # requiring JSON stops other web pages from sending commands
            if (not self.local() or self.path not in commands
                    or self.headers.get("Content-Type", "") != "application/json"):
                return self.send(404, '{"error": "not found"}')
            try:
                size = int(self.headers.get("Content-Length", 0))
                if not 0 <= size <= MAX_BODY:
                    raise ValueError("request too large")
                body = json.loads(self.rfile.read(size) or b"{}")
                with lock:
                    reply = commands[self.path](body)
                self.send(200, json.dumps(reply, separators=(",", ":"), allow_nan=False))
            except (ValueError, KeyError, TypeError, IndexError) as error:
                self.send(400, json.dumps({"error": str(error)}))
            except Exception as error:  # show the problem instead of hanging the page
                traceback.print_exc()
                self.send(500, json.dumps({"error": f"{type(error).__name__}: {error}"}))

        def log_message(self, *args):
            pass

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8469)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    if not THREE.exists():
        parser.error(f"missing {THREE}; see poster/demo3d/README.md")
    print("Loading the world model (the first run trains it, which takes a minute or more) ...",
          flush=True)
    from engine import LiveDemo

    demo = LiveDemo()
    try:
        server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(demo, threading.Lock()))
    except OSError as error:
        parser.error(f"port {args.port} is in use ({error}); try --port {args.port + 1}")
    url = f"http://127.0.0.1:{args.port}/"
    print(f"Live demo ready at {url}   (Ctrl+C to stop)", flush=True)
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
