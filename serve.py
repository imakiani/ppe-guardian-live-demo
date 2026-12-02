"""Serves the demo dashboard (web/) on http://127.0.0.1:8770/. Works without a console:
request logs go to web/live/server.log."""
import functools, http.server, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
WEB = os.path.join(HERE, "web")
os.makedirs(os.path.join(WEB, "live"), exist_ok=True)
if sys.stderr is None:
    sys.stdout = sys.stderr = open(os.path.join(WEB, "live", "server.log"), "w", buffering=1)
port = int(os.environ.get("PORT", "8770"))
handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=WEB)
print(f"PPE Guardian demo on http://127.0.0.1:{port}/")
http.server.ThreadingHTTPServer(("127.0.0.1", port), handler).serve_forever()
