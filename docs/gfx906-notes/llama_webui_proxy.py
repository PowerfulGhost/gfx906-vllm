#!/usr/bin/env python3
"""Same-origin front for the llama.cpp service: static web UI + API passthrough.

Why this exists
---------------
llama-server's `--api-key` is enforced by a middleware that also rejects the
static files served by `--path`, so the official Llama Chat UI ships as a blank
page (its `_app/*.js` fetch gets 401).  It also only accepts one `--host`, and
we need both the IPv4 loopback (the reverse SSH tunnel from the "203" machine)
and the public IPv6 address (g292-z20-0.dynv6.net:8081).

This proxy listens on both stacks on :8081 and

  * serves the static UI (WEBUI) unauthenticated, with the cross-origin
    isolation headers the app expects, so the page can load;
  * forwards every API path verbatim to llama-server on 127.0.0.1:8082,
    including the Authorization header, so llama-server itself keeps enforcing
    `--api-key e7V6jYNpV5` (defense stays in one place);
  * streams (SSE) responses without buffering.

The UI's settings dialog has an API-key field (`asksForApiKey` in the build);
the customer pastes the token there once and it is kept in localStorage.  The
token is deliberately NOT baked into the served files.
"""

from __future__ import annotations

import os
import socket
import sys
import time
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

WEBUI = Path("/home/powerfulghost/qwen38-flash-next/webui")
UPSTREAM = ("127.0.0.1", 8082)
LISTEN_PORT = 8081

# The static app is a small, closed set of files; everything else is the API.
# (Inverting the test matters: the UI fetches e.g.
#  /props?model=<path>&autoload=false, and an allow-list of API prefixes kept
#  sending that to index.html, which the app then failed to parse as JSON.)
STATIC_EXACT = {"/", "/index.html", "/favicon.ico", "/favicon.svg",
                "/manifest.webmanifest", "/robots.txt"}
STATIC_PREFIXES = ("/_app/", "/apple-touch-icon", "/apple-splash-")
STATIC_SUFFIXES = (".js", ".mjs", ".css", ".json", ".webmanifest", ".svg",
                   ".png", ".jpg", ".jpeg", ".ico", ".wasm", ".woff", ".woff2",
                   ".txt", ".map")

ISO_HEADERS = {
    "Cross-Origin-Opener-Policy": "same-origin",
    "Cross-Origin-Embedder-Policy": "require-corp",
    "Cross-Origin-Resource-Policy": "same-origin",
}

MIME = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".mjs": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".webmanifest": "application/manifest+json",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".ico": "image/x-icon",
    ".wasm": "application/wasm",
    ".woff": "font/woff",
    ".woff2": "font/woff2",
    ".txt": "text/plain; charset=utf-8",
}


def is_static(path: str) -> bool:
    bare = path.split("?", 1)[0]
    if bare in STATIC_EXACT:
        return True
    if bare.startswith(STATIC_PREFIXES):
        return True
    return bare.lower().endswith(STATIC_SUFFIXES)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "llama-ui-front"

    def log_message(self, fmt, *args):  # keep the journal readable
        sys.stderr.write("%s %s\n" % (self.address_string(), fmt % args))

    # ---------------------------------------------------------------- static
    def _serve_static(self, head_only: bool) -> None:
        rel = self.path.split("?", 1)[0].split("#", 1)[0].lstrip("/")
        target = (WEBUI / rel).resolve()
        if not str(target).startswith(str(WEBUI.resolve())) or not target.is_file():
            target = WEBUI / "index.html"  # hash router: everything else is "/"
        try:
            data = target.read_bytes()
        except OSError:
            self.send_error(404)
            return
        ctype = MIME.get(target.suffix.lower(), "application/octet-stream")
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        for k, v in ISO_HEADERS.items():
            self.send_header(k, v)
        # hashed assets are immutable; index.html must always revalidate
        if "/_app/immutable/" in rel:
            self.send_header("Cache-Control", "public, max-age=31536000, immutable")
        else:
            self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        if not head_only:
            self.wfile.write(data)

    # ------------------------------------------------------------------- api
    def _proxy(self, method: str) -> None:
        length = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(length) if length else None

        conn = HTTPConnection(*UPSTREAM, timeout=3600)
        try:
            conn.putrequest(method, self.path, skip_host=True, skip_accept_encoding=True)
            conn.putheader("Host", "%s:%d" % UPSTREAM)
            for key, value in self.headers.items():
                if key.lower() in {"host", "connection", "content-length",
                                   "transfer-encoding", "accept-encoding", "keep-alive"}:
                    continue
                conn.putheader(key, value)
            conn.putheader("Accept-Encoding", "identity")  # keep the stream simple
            # Upstream must close at the end of the body: llama-server does not
            # always send Content-Length, and this proxy needs an EOF to stop.
            conn.putheader("Connection", "close")
            if body is not None:
                conn.putheader("Content-Length", str(len(body)))
            conn.endheaders(body)

            resp = conn.getresponse()
            self.send_response(resp.status)
            content_length = resp.getheader("Content-Length")
            chunked_out = content_length is None
            for key, value in resp.getheaders():
                if key.lower() in {"connection", "transfer-encoding", "content-length",
                                   "keep-alive"}:
                    continue
                self.send_header(key, value)
            if chunked_out:
                self.send_header("Transfer-Encoding", "chunked")
            else:
                self.send_header("Content-Length", content_length)
            for k, v in ISO_HEADERS.items():
                self.send_header(k, v)
            self.end_headers()

            while True:
                chunk = resp.read(4096)
                if not chunk:
                    break
                if chunked_out:
                    self.wfile.write(b"%x\r\n%s\r\n" % (len(chunk), chunk))
                else:
                    self.wfile.write(chunk)
                self.wfile.flush()  # SSE must reach the browser immediately
            if chunked_out:
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            conn.close()

    # --------------------------------------------------------------- methods
    def do_GET(self):
        if is_static(self.path):
            self._serve_static(head_only=False)
        else:
            self._proxy("GET")

    def do_HEAD(self):
        if is_static(self.path):
            self._serve_static(head_only=True)
        else:
            self._proxy("HEAD")

    def do_POST(self):
        self._proxy("POST")

    def do_PUT(self):
        self._proxy("PUT")

    def do_DELETE(self):
        self._proxy("DELETE")

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", self.headers.get("Origin", "*"))
        self.send_header("Access-Control-Allow-Methods", "GET, POST, PUT, DELETE, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type")
        self.send_header("Content-Length", "0")
        self.end_headers()


class DualStackServer(ThreadingHTTPServer):
    address_family = socket.AF_INET6
    daemon_threads = True

    def server_bind(self):
        # Disable IPV6_V6ONLY so the same socket also serves IPv4, which the
        # reverse tunnel (127.0.0.1:8081) and g292-z20-0.dynv6.net (IPv6) both need.
        self.socket.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 0)
        super().server_bind()


def main() -> int:
    if not (WEBUI / "index.html").is_file():
        print("missing %s/index.html" % WEBUI, file=sys.stderr)
        return 1
    server = DualStackServer(("::", LISTEN_PORT), Handler)
    print("serving %s on [::]:%d, api -> %s:%d" % (WEBUI, LISTEN_PORT, *UPSTREAM),
          file=sys.stderr, flush=True)
    server.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
