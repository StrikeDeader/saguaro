"""serve/mem_ledger.py - the engine's memory ledger at /metrics and in the load line (PLAN-migration P2 item 5;
ARCH 13 / SPEC OBS-3: /metrics covers the ledger's bytes per owner per device).

The engine reports its Ledger (runtime/mem, P2 item 1) on stdout as ONE INFO line - the lines every driver already
parses into engine.info (the batch driver's ready loop and pump, serve/qfn_engine.py; this server's line driver,
serve/server.py):

    INFO mem=<rows>
    rows = row ("," row)*
    row  = owner "@" device ":" bytes

`owner` is one of the ledger's fixed owner tags (runtime/mem/include/saguaro/mem/types.hpp: weights, kv, experts,
vision, scratch, blas_ws, graph_pool, comm, driver, pinned_staging, other), `device` the engine's own word for where
the bytes live - a device index ("0"), or "host0" / "pin0" / "unified" for the host kinds and the unified pool
(ARCH 5.1's Where) - and `bytes` the ledger's count in bytes.  The whole table rides one line: a later report
replaces it, so no row goes stale.

The figures go to /metrics (the "mem" section and saguaro_mem_bytes{device,owner}) and to the one load line (the
owner x device MiB table, printed once per engine start - OBS-4's load prints gain it).  Nothing appears on the web
UI (OBS-1: the page stays clean).  An engine that says nothing - every build before the ledger's - yields None
everywhere: the feature is dormant until the engine reports (P2 item 4 routes the allocations through the Ledger;
this module is item 5's side of the report)."""
from __future__ import annotations

MIB = 1024 * 1024
WORD_MAX = 64        # the longest sensible owner/device word; a longer one is noise, not a name


def _word_ok(tok: str) -> bool:
    """A label-safe word: ASCII letters, digits and underscore, 1..WORD_MAX.  A quote, a brace, a backslash or a
    space in an engine line could not be told from the format's own separators, and must never reach a metric
    label or the table's columns."""
    return 0 < len(tok) <= WORD_MAX and all(c.isascii() and (c.isalnum() or c == "_") for c in tok)


def parse_report(value) -> dict | None:
    """The INFO mem= value as {device: {owner: bytes}}, in the order the engine reported; None when there is no
    report or no valid row.  A malformed row is skipped, never an error: an engine's line must not break /metrics
    or a load.  A repeated (owner, device) keeps the last row (a later report corrects an earlier one)."""
    if not isinstance(value, str):
        return None                      # (an INFO value that is all digits arrives as an int from the drivers)
    out: dict[str, dict[str, int]] = {}
    for row in value.split(","):
        owner, at, rest = row.partition("@")
        device, colon, nbytes = rest.partition(":")
        if not at or not colon or not _word_ok(owner) or not _word_ok(device) \
                or not (nbytes.isascii() and nbytes.isdigit()):
            continue
        out.setdefault(device, {})[owner] = int(nbytes)
    return out or None


def section(info) -> dict | None:
    """/metrics' "mem" section: the parsed table, or None when the engine has not reported (an older build, or a
    start that has not said yet)."""
    if not info:
        return None
    return parse_report(info.get("mem"))


def prom_rows(table: dict | None, copy=None) -> list[tuple[str, int]]:
    """One (sample line, bytes) per owner per device for /metrics/prometheus: saguaro_mem_bytes{device,owner} -
    the plan's name for ARCH 13's saguaro_mem_bytes{dev,node,owner} (the node label comes with the host reports).
    With `copy` (a "copies" server's copy number) the sample carries a copy label beside it; the unlabelled
    series stays the total over all copies."""
    labels = (f'copy="{copy}",' if copy is not None else "")
    return [(f'saguaro_mem_bytes{{{labels}device="{dev}",owner="{owner}"}}', n)
            for dev, owners in (table or {}).items() for owner, n in owners.items()]


def sum_tables(tables) -> dict:
    """The sum of several copies' ledger tables, per device per owner, in first-seen order - the total a
    "copies" server reports where one engine's table used to stand.  Empty tables contribute nothing."""
    out: dict[str, dict[str, int]] = {}
    for table in tables:
        for dev, owners in (table or {}).items():
            per = out.setdefault(dev, {})
            for owner, n in owners.items():
                per[owner] = per.get(owner, 0) + n
    return out


def format_report(table: dict | None) -> str:
    """A ledger table as one INFO mem= value (owner@device:bytes, comma-joined, in table order) - the form
    HostCopies.info carries a summed table in, so every reader of engine.info sees the total as it saw one
    engine's report.  "" for no table."""
    return ",".join(f"{owner}@{dev}:{n}" for dev, owners in (table or {}).items() for owner, n in owners.items())


def load_table_lines(table: dict | None) -> list[str]:
    """The load line's table: one line per owner and a total, the devices as columns, MiB with one decimal and "-"
    where a device holds nothing of that owner.  Empty when there is no table."""
    if not table:
        return []
    devs = list(table)
    owners: list[str] = []
    seen: set[str] = set()
    for per in table.values():
        for owner in per:
            if owner not in seen:
                seen.add(owner)
                owners.append(owner)

    def cell(n: int | None) -> str:
        return "-".rjust(10) if n is None else f"{n / MIB:.1f}".rjust(10)

    lines = ["  owner".ljust(12) + "".join(d.rjust(10) for d in devs)]
    for owner in owners:
        lines.append(("  " + owner).ljust(12) + "".join(cell(table[d].get(owner)) for d in devs))
    lines.append("  total".ljust(12) + "".join(cell(sum(table[d].values())) for d in devs))
    return lines


def say_load_table(engine) -> None:
    """The one load line: the engine's ledger table at load, owner x device in MiB, printed once per engine start
    (the QFN driver's hook, serve/server.py's QfnEngine).  An engine that reports nothing prints nothing, and
    nothing here may end a load - a print is never worth a start."""
    try:
        table = parse_report((getattr(engine, "info", None) or {}).get("mem"))
        if not table:
            return
        print("[saguaro] memory at load (MiB), the engine's ledger by owner and device:", flush=True)
        for line in load_table_lines(table):
            print("[saguaro] " + line, flush=True)
    except Exception:                    # noqa: BLE001 - a load line must never end a load
        pass