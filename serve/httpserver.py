"""serve/httpserver.py - the HTTP server's listening socket and the unreadable request body, out of
serve/server.py (PLAN-p11-server-split-f; ref/ARCH-16-server-split.md's serve/http.py line: routes,
envelope, streaming, keep-alive).  The plan and ARCH-16 name this module serve/http.py; it lives here
as httpserver.py because a serve/http.py shadows the stdlib `http` package whenever the server runs as
a script (`python serve/server.py` - the run-<model>.bat path - puts serve/ on sys.path[0]), which
broke server.py's own `import urllib.request` (-> http.client) and `from http.server import ...` and
the 33 subprocess-launching serve tests; `httpserver` collides with nothing.  See
REPORT-p11-server-split-f.md.

Move-only, no behaviour changed: Server (the ThreadingHTTPServer subclass - the listening socket, the
allow-list connection gate, the backlog, the close and the error hush), BadBody (the request body that
cannot be read) and _backlog (the SAGUARO_HTTP_BACKLOG reader Server's class body calls) are
serve/server.py's pieces, byte for byte.  serve/server.py imports this module at its top and so keeps
re-exporting them - every `from serve.server import Server, BadBody, _backlog` still resolves, and
serve()/serve_loading()/apply_server_env() and make_handler's routes run unchanged.

The routes (make_handler), the streaming (StreamJob) and the schema validator (check_request) stay
serve/server.py's for this part: active branches edit them - int-p3d reaches into make_handler,
StreamJob and check_request, int-p6c into make_handler and check_request - and PLAN-p11-server-split-f's
rule is that a piece an active branch edits stays put.  They join Server and BadBody here once those
branches merge.

client_allowed stays serve/server.py's too: Server.verify_request is its only caller and reads it
lazily, the way serve/admin.py and serve/auth.py already reach across (serve/server.py imports this
module at its top).  Every route keeps exactly today's key/admin checks (serve/test_route_auth.py pins
the route table's auth requirements); this move touches no route.

CPU only; no GPU, no engine, no card.
"""
from __future__ import annotations

import os
import socketserver
import sys
from http.server import ThreadingHTTPServer


def _backlog() -> int:
    try:
        return max(5, int(os.environ.get("SAGUARO_HTTP_BACKLOG") or 256))
    except ValueError:
        return 256


class BadBody(Exception):
    """A request body that cannot be read (a bad Content-Length, a malformed or oversized chunked body)."""

    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


class Server(ThreadingHTTPServer):
    # On Windows SO_REUSEADDR lets a second server bind a port that is already serving, and requests then land on
    # either one (a forgotten second start of run-<model>.bat).  Without it the second start fails loudly instead.
    allow_reuse_address = os.name != "nt"
    # socketserver listens with a backlog of 5: an agent or a load of clients opening 30-40 connections at once got
    # "connection reset by peer" on the first ones (Strata 0.1.41); the requests wait in the server's queue instead
    # (SAGUARO_HTTP_BACKLOG overrides it)
    request_queue_size = _backlog()

    def server_bind(self):
        # http.server's own bind asks the resolver for the bound address's host name (socket.getfqdn) - nothing here uses
        # it, and on a PC whose resolver is slow or down every start (and every test server) waited for it, tens of seconds
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[0], self.server_address[1]

    allow: list = []        # the client networks answered (parse_allow); empty = every client

    def verify_request(self, request, client_address):
        from serve.server import client_allowed   # (it stays serve/server.py's; lazy: it imports this module)
        # "allow": a client outside the listed networks is closed before a byte is read - no page, no API, no error
        # text (socketserver shuts the connection when this answers False).  One log line per address.
        ip = client_address[0] if client_address else ""
        if client_allowed(ip, self.allow):
            return True
        seen = self.__dict__.setdefault("_refused", set())
        if ip not in seen and len(seen) < 256:
            seen.add(ip)
            print(f"[saguaro] refused a connection from {ip}: not in \"allow\" "
                  f"({', '.join(str(n) for n in self.allow)})", flush=True)
        return False

    def server_close(self):
        service = getattr(self, "response_service", None)
        try:
            if service is not None:
                service.response_jobs.close()
        finally:
            super().server_close()

    def handle_error(self, request, client_address):
        if not isinstance(sys.exc_info()[1], ConnectionError):   # a client that hangs up needs no stack trace
            super().handle_error(request, client_address)
