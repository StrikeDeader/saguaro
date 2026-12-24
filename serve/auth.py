"""serve/auth.py - the server's key checks and the per-key cap line, out of serve/server.py
(PLAN-p11-server-split-b; ref/ARCH-16-server-split.md's serve/auth.py line).

The checks the server's routes make of a request's API key, as functions: `check_key` (the door -
the Authorization: Bearer / x-api-key key against the config's key entries, compared in constant
time, as ever), `response_owner` (the /v1/responses owner: "public" when no key is set, else the
key's hash - the store is per-owner and the key itself never rides a response), `manage_local_only`
(the manage rule's this-PC half: which addresses may download, delete or switch models when the
server has no key set), and `note_priority_cap` (the one line per key for the whole run when a
request is held to its key's ceiling).  serve/server.py's handler methods and
Service._note_priority_cap are the thin delegators - move-only, no behaviour changed: every route
keeps exactly today's key/admin checks (serve/test_route_auth.py pins the route table's auth
requirements).

FairLock stays serve/server.py's (the plan's note: P5 replaces it), and so do the key's parsers
(key_entries / key_list - the checks here take the parsed entries) and the loading handler's own
check: this module is the running handler's checks, not every mention of a key.

CPU only; no GPU, no engine, no card.
"""
from __future__ import annotations

import hashlib
import hmac


def check_key(headers, entries):
    """The entry whose key let the request in, or None: the Authorization: Bearer <key> or the
    x-api-key header against the config's key entries (key_entries' shape), compared in constant
    time, as ever.  The entry may carry a priority and a name (1.2.5) - the handler stamps them in
    (_priority_header), and the ceiling caps the request (check_request)."""
    auth = headers.get("Authorization", "")
    given = auth[7:].strip() if auth.lower().startswith("bearer ") else headers.get("x-api-key", "")
    if given:
        for e in entries:
            if hmac.compare_digest(given.encode(), e["key"].encode()):
                return e
    return None


def response_owner(headers, has_key):
    """The /v1/responses owner a request belongs to: "public" when the server has no key set, else
    the sha256 of the key it presented.  (A keyless request with a key set gets the empty key's
    hash - the door's 401 is the handler's _authorized, not this.)"""
    if not has_key:
        return "public"
    auth = headers.get("Authorization", "")
    given = auth[7:].strip() if auth.lower().startswith("bearer ") else headers.get("x-api-key", "")
    return hashlib.sha256(given.encode()).hexdigest()


def manage_local_only(ip) -> bool:
    """Whether a client at `ip` is this PC - the only one that may manage models (pull, delete,
    switch) when the server has no API key set: nobody else on the network may download or delete
    models."""
    return ip in ("127.0.0.1", "::1", "::ffff:127.0.0.1")


def note_priority_cap(svc, label, asked, cap, what="priority"):
    """A request held to its key's ceiling (1.2.5): one line per key for the whole run, naming the key and the
    level it was kept to - never the key itself (`label` is the key's name, or a short hash when it has none).
    `what` (W3): "priority" for a request's own level, "conversation priority" for the Monitor's control on a
    conversation - the same rule and the same once-per-key line, said about the right thing."""
    from serve.server import PRIORITY_NAMES      # (it stays serve/server.py's; lazy: it imports this module)
    if label is None or label in svc._cap_said:
        return
    svc._cap_said.add(label)
    print(f"[saguaro] key '{label}': {what} {PRIORITY_NAMES[asked]} asked, {PRIORITY_NAMES[cap]} allowed",
          flush=True)
