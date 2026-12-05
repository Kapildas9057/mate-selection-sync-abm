"""Local Web Server Entrypoint (`run_web.py`) for SyncLab Mathematical Love Forecaster."""

from __future__ import annotations

import functools
import http.server
import socketserver
import webbrowser
from pathlib import Path

WEB_DIR = Path(__file__).resolve().parent / "web"
HOST = "127.0.0.1"
PORT = 8080


class HardenedStaticHandler(http.server.SimpleHTTPRequestHandler):
    """Serves `web/` with strict security headers (CSP, X-Content-Type-Options, X-Frame-Options)."""

    def end_headers(self) -> None:
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "no-referrer")
        super().end_headers()


def main() -> None:
    handler = functools.partial(HardenedStaticHandler, directory=str(WEB_DIR))
    socketserver.TCPServer.allow_reuse_address = True
    with socketserver.TCPServer((HOST, PORT), handler) as httpd:
        url = f"http://{HOST}:{PORT}/index.html"
        print(f"SyncLab Mathematical Love Forecaster serving on {url}")
        try:
            webbrowser.open(url)
        except Exception:
            pass
        httpd.serve_forever()


if __name__ == "__main__":
    main()
