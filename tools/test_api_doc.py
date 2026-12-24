#!/usr/bin/env python3
"""tools/test_api_doc.py - every HTTP route serve/server.py registers is on docs/USING.md.

docs/USING.md's API section is what clients (opencode, Hermes, curl) follow (the R6 audit, 1.2.5: the docs' API
list matches the server's real routes). Two checks, both directions:

  * the code: serve/server.py's do_GET / do_POST / do_DELETE blocks (the running Handler and the loading one)
    match request paths with `path == "..."`, `path in ("...", ...)` and `path.startswith("...")`; every path
    they answer must have a `| METHOD | /path |` row in docs/USING.md. A new route with no row - or a prefix the
    map below does not know - fails and names its line in serve/server.py.
  * the docs: every row of that table must still be a route the code answers. A removed route with a row left
    behind fails too.

CPU only, no engine, no server started: it reads the two files and matches them. Run: python tools/test_api_doc.py
"""
import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SERVER = ROOT / "serve" / "server.py"
DOC = ROOT / "docs" / "USING.md"

# the do_* blocks: the request methods the Handler and the LoadingHandler answer
DEF_BLOCK = re.compile(r"^ {8}def (do_GET|do_POST|do_DELETE)\(self\):$")
# path == "..." and self.path... == "..." on the same line
EQ = re.compile(r'(?:self\.)?path\b[^=!]*?==\s*"([^"]*)"')
# path in ("/a", "/b", ...) - the list may continue on the next lines
IN_HEAD = re.compile(r'(?:self\.)?path\b[^:]*?\bin\s*\(')
QUOTED = re.compile(r'"([^"]*)"')
# path.startswith("/prefix/") - a family of paths; canonical forms, keyed by method, in PREFIX_ROUTES
PREFIX = re.compile(r'(?:self\.)?path\b[^:]*?startswith\(\s*"([^"]*)"')

# a startswith() prefix as the docs' table names it. A new family of routes needs a row here AND a row in
# docs/USING.md; without one this test stops and says which.
PREFIX_ROUTES = {
    ("GET", "/v1/responses/"): "/v1/responses/{id}",            # + ?stream=true&starting_after, + /input_items
    ("DELETE", "/v1/responses/"): "/v1/responses/{id}",
    ("POST", "/v1/responses/"): "/v1/responses/{id}/cancel",    # (and endswith "/cancel")
    ("GET", "/fonts/"): "/fonts/{name}",
    ("GET", "/web/"): "/web/{name}",
    ("POST", "/api/conversations/"): "/api/conversations/{id}/priority",   # (and endswith "/priority")
    ("POST", "/slots/"): "/slots/{id}",                                     # (id 0|auto, ?action=save|restore)
}

# the table rows of docs/USING.md: | GET | `/path` | ... |  (a header or separator row never matches)
DOC_ROW = re.compile(r"^\|\s*(GET|POST|DELETE)\s*\|\s*`?([^`|\s]+)`?\s*\|")


def do_blocks(src):
    """[(method, body lines, first body line number)] for every do_GET/do_POST/do_DELETE in the file; a block
    runs from its def to the next method def or to the end of the make_*_handler function."""
    lines = src.splitlines()
    out = []
    for i, line in enumerate(lines):
        m = DEF_BLOCK.match(line)
        if not m:
            continue
        body, j = [], i + 1
        while j < len(lines):
            nxt = lines[j]
            if (nxt.strip() and len(nxt) - len(nxt.lstrip()) < 8) or DEF_BLOCK.match(nxt):
                break
            body.append(nxt)
            j += 1
        out.append((m.group(1)[3:], body, i + 2))
    return out


def _in_list(body, i, head):
    """The `in (...)` list starting at body[i]: the literals inside the parentheses, which may continue on the
    next lines; returns (literals, next index)."""
    depth, text = 0, ""
    k = head.end() - 1                                    # the "(" itself
    while i < len(body):
        line = body[i][k:] if k else body[i]
        text += line
        depth += line.count("(") - line.count(")")
        if depth <= 0:
            return QUOTED.findall(text), i
        k = 0
        i += 1
    return QUOTED.findall(text), i


def extract_routes():
    """[(method, path, line)] for every route serve/server.py's request handlers answer."""
    src = SERVER.read_text(errors="replace")
    found, unmapped = set(), []
    for method, body, first in do_blocks(src):
        i = 0
        while i < len(body):
            line = body[i]
            e = EQ.search(line)
            if e:
                found.add((method, e.group(1) or "/", first + i))
            h = IN_HEAD.search(line)
            if h:
                lits, last = _in_list(body, i, h)
                for p in lits:
                    found.add((method, p, first + i))
                i = last
            p = PREFIX.search(line)
            if p:
                route = PREFIX_ROUTES.get((method, p.group(1)))
                if route is None:
                    unmapped.append((method, p.group(1), first + i))
                else:
                    found.add((method, route, first + i))
            i += 1
    return sorted(found), unmapped


def doc_routes():
    """{(method, path): line} for every route row of docs/USING.md's table(s)."""
    out = {}
    for i, line in enumerate(DOC.read_text(errors="replace").splitlines(), 1):
        m = DOC_ROW.match(line)
        if m:
            out.setdefault((m.group(1), m.group(2)), i)
    return out


class ApiDocTests(unittest.TestCase):
    def setUp(self):
        self.assertTrue(SERVER.is_file(), f"{SERVER} missing")
        self.assertTrue(DOC.is_file(), f"{DOC} missing")
        self.routes, self.unmapped = extract_routes()
        self.doc = doc_routes()

    def test_the_extraction_saw_the_api(self):
        # a parse break must not pass quietly as "no routes": the three dialects and the page are always answered
        got = {(m, p) for m, p, _ in self.routes}
        for must in (("POST", "/v1/chat/completions"), ("POST", "/v1/responses"), ("POST", "/v1/messages"),
                     ("GET", "/health"), ("GET", "/v1/models"), ("GET", "/")):
            self.assertIn(must, got,
                          f"the extraction found no {must[0]} {must[1]}: serve/server.py's do_* blocks "
                          "are no longer simple path matches - fix this test before trusting it")

    def test_every_route_is_documented(self):
        missing = [(m, p, n) for m, p, n in self.routes if (m, p) not in self.doc]
        self.assertFalse(
            missing,
            "routes serve/server.py answers with no row in docs/USING.md: "
            + "; ".join(f"{m} {p} (serve/server.py:{n})" for m, p, n in missing),
        )

    def test_no_unmapped_route_families(self):
        self.assertFalse(
            self.unmapped,
            "path families the docs map does not know (add a docs/USING.md row and a PREFIX_ROUTES entry): "
            + "; ".join(f"{m} {p}* (serve/server.py:{n})" for m, p, n in self.unmapped),
        )

    def test_every_documented_route_still_exists(self):
        gone = [f"{m} {p} (docs/USING.md:{n})" for (m, p), n in self.doc.items()
                if (m, p) not in {(m2, p2) for m2, p2, _ in self.routes}]
        self.assertFalse(gone, "docs/USING.md lists routes the server no longer answers: " + "; ".join(gone))


if __name__ == "__main__":
    if "--routes" in sys.argv:                      # (for the R6 report: the route -> code line map)
        for m, p, n in extract_routes()[0]:
            print(f"{m:6} {p:38} serve/server.py:{n}")
        sys.exit(0)
    unittest.main(verbosity=2, argv=[sys.argv[0]] + [a for a in sys.argv[1:] if a != "--routes"])
