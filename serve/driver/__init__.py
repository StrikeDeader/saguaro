"""serve/driver/ - the engine lifecycle, out of serve/server.py
(PLAN-p11-server-split-d; ref/ARCH-16-server-split.md's serve/driver/ line: EngineClient over wire 3; engine
lifecycle).

The Service's engine lifecycle as functions of the Service: `close_for_restart` (the stop before the server
ends for an update), `_engine_ready` (the engine runs, so its stdin takes a command), `unload` (the engine
ended between requests), the idle unload (`idle_limit`, `start_idle_unload`) and the `_restart_*` guards and
spawners (`_restart_busy`, `_restart_into`, `_restart_for_models`).  serve/server.py's Service methods are
the thin delegators - move-only, no behaviour changed.  The EngineClient half of the line (serve/engine_client.py,
wire 3) is its own module already; wiring it in is later engine work.

Stays put (the plan's "one an active branch edits stays put"): `ensure_engine` (int-p3d adds its MEM-9
_check_card_room call) and `_restart_with` / `_restart_on_port` (int-p11a's admin split moves their bodies to
serve/admin.py).  `_reload` / `_save_context` / `reloading` and the module-level `_restart_after_answer` are
not this line's: the reload pair belongs with set_context (the admin split's), `reloading` is a status read,
and `_restart_after_answer` serves the crash / last-good pages' flow beside LoadState - the composition root
that stays.

The one name the moved code reads from serve/server.py - wait_gpu_release - is read lazily inside unload (the
house pattern: serve/server.py imports this package at its top).  The moved bodies call the Service's other
methods through svc (the delegators), so the class- and instance-level patches in the tests hold.

CPU only; no GPU, no engine, no card.
"""
from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path

from serve import models
from serve.update import RESTART_EXIT

import settings_schema  # noqa: E402  (tools/) who reads a config's "settings" block (serve.models' import puts tools/ on the path)


def close_for_restart(svc, why: str = "Saguaro is starting again"):
    """Before the server ends for an update: the engine, the pictures encoder and the MCP servers stop first."""
    svc.stopping, svc.stop_why = True, why
    for part in (svc.response_jobs, svc.engine, svc.vision, svc.mcp):
        try:
            if part is not None and hasattr(part, "close"):
                part.close()
        except Exception as e:  # noqa: BLE001 - ending anyway
            print(f"[saguaro] stopping {type(part).__name__}: {e}", flush=True)
    if svc.savings is not None:   # (PLAN-disk-stall-writes: the queued counts land before os._exit skips atexit)
        try:
            svc.savings.close()
        except Exception as e:  # noqa: BLE001 - ending anyway
            print(f"[saguaro] stopping: the token count did not land ({type(e).__name__}: {e})", flush=True)
    from serve.server import flush_server_log   # (lazy: serve/server.py imports this package)
    flush_server_log()             # (the callers end with os._exit: the queued log lines first)


def _engine_ready(svc) -> bool:
    """The engine runs, so its stdin takes a command (engines without an alive() are always ready here)."""
    return not hasattr(svc.engine, "alive") or svc.engine.alive()


def unload(svc, idle_for: float | None = None) -> str:
    """End the engine between requests: "unloaded", "not loaded", "busy" (a request is running or waiting, a context
    reload is on, or - with idle_for - one ran more recently than that) or "unsupported"."""
    from serve.server import wait_gpu_release
    #  (it lives in serve/server.py; server.py imports this package, so the read cannot be at the top)
    if not (hasattr(svc.engine, "close") and hasattr(svc.engine, "restart") and hasattr(svc.engine, "alive")):
        return "unsupported"
    if not svc.fifo.acquire(blocking=False):        # every place: nothing runs or waits for the engine
        return "busy"
    try:
        if not svc.engine.alive():
            return "not loaded"
        with svc.status_lock:
            if svc.status.get("busy") or svc.status.get("queued") or svc.active:
                return "busy"
            if svc.reload and svc.reload.get("state") in ("waiting", "running"):
                return "busy"
        if idle_for is not None and time.time() - (svc.last_request_at or svc.started_at) < idle_for:
            return "busy"
        # QUIT (close: with SAGUARO_GLM_SLOT_KEEP the engine first writes the conversation it holds), then the GPU has
        # its memory back.  (StrataEngine.stop is the request's STOP, not the engine's end.)
        svc.stop_why = "the model was unloaded"
        svc.engine.close()
        svc.engine.ended = True
        for proc in getattr(svc.engine, "procs", None) or [getattr(svc.engine, "proc", None)]:
            if getattr(proc, "pid", None) is not None:
                wait_gpu_release(proc.pid)
        svc.unloaded = True
        print(f"[saguaro] model unloaded{f' after {idle_for:.0f} s idle' if idle_for else ''} (GPU memory and the "
              "RAM tier given back); the next request loads it again", flush=True)
        return "unloaded"
    finally:
        svc.fifo.release()


def idle_limit(svc) -> float:
    """Seconds without a request before the model unloads: the last request's keep_alive, else the config's
    idle_unload_s; 0 = never."""
    ka = svc.keep_alive_s
    if ka is None:
        return svc.idle_unload_s
    return 0.0 if ka < 0 else ka


def start_idle_unload(svc):
    if not hasattr(svc.engine, "close"):
        return
    if svc.idle_unload_s:
        print(f"[saguaro] the model unloads after {svc.idle_unload_s:g} s without requests", flush=True)

    def loop():
        while True:
            limit = svc.idle_limit()
            time.sleep(max(1.0, min(30.0, (limit or 120.0) / 4)))
            limit = svc.idle_limit()
            if not limit:
                continue
            try:
                svc.unload(idle_for=limit)
            except Exception as e:  # noqa: BLE001 - tried again at the next turn; the thread keeps running
                print(f"[saguaro] idle unload: {e}", flush=True)
    threading.Thread(target=loop, daemon=True).start()


def _restart_busy(svc):
    if getattr(svc, "model_restart", None) or getattr(svc, "port_restart", None):
        raise ValueError("Saguaro is already starting again")
    if svc.reloading() or svc.updater.busy():
        raise ValueError("Saguaro is reloading or updating; try again when it is done")


class CardsHeld(ValueError):
    """A card hold (tools/card_hold.py) covers the cards a switch / reload would start on: the change is refused up
    front with a 503 - production keeps running, nothing is stopped for a start that would only refuse (review
    H2.3)."""


class SettingsRefused(ValueError):
    """The config a switch or restart would start is one the server refuses (settings_schema.connection_refusal): said
    here, before this server ends - else nothing would answer on the port and only the terminal would say why."""


def settings_gate(svc, path):
    """SettingsRefused when the config at `path` cannot start for its "settings" block (`svc`: the Service or the failed
    page's LoadState - start_flags are the flags saguaro.py passes to the next start too).  Names keys, no values."""
    p = Path(path)
    why = settings_schema.connection_refusal(models.read(p) or {}, getattr(svc, "start_flags", None))
    if why:
        raise SettingsRefused(f"{p.name} cannot start: {why}. This server stays as it is")


def hold_gate(svc, cfg=None):
    """CardsHeld when a live card hold covers `cfg`'s cards (the running config's when None).  Only a production
    server checks (svc.card_hold_cfg is set in main for a real engine; in-process test servers have None)."""
    if getattr(svc, "card_hold_cfg", None) is None:
        return
    from serve.server import card_hold_check
    why = card_hold_check(svc.card_hold_cfg if cfg is None else (cfg or {}))
    if why:
        raise CardsHeld(f"not now - {why}; the model running stays as it is")


def _restart_into(svc, p: Path, why: str):
    settings_gate(svc, p)
    hold_gate(svc, models.read(p) or {})          # (review H2.3: before the note and the exit, not after)
    _, port = getattr(svc, "listen", None) or ("127.0.0.1", None)
    note = {"config": str(p.resolve()), "port": port, "why": why, "time": time.time()}
    (svc.models_root() / models.SWITCH_FILE).write_text(json.dumps(note), encoding="utf-8")
    svc.model_restart = {"to": p.name, "why": why, "started": time.time()}
    threading.Thread(target=svc._restart_for_models, args=(p.name, why), daemon=True).start()


def _restart_for_models(svc, name: str, why: str):
    time.sleep(0.5)                                  # (the answer to the page goes out first)
    with svc.fifo:                                  # the request in flight finishes first
        try:                                         # review R4: a hold taken since the request - cancel, stay up
            p = svc.models_root() / name
            settings_gate(svc, p)                    # (... or the config edited since)
            hold_gate(svc, models.read(p) or {} if p.exists() else None)
        except (CardsHeld, SettingsRefused) as e:
            try:
                (svc.models_root() / models.SWITCH_FILE).unlink()
            except OSError:
                pass
            svc.model_restart = None
            print(f"[saguaro] the switch to {name} is cancelled: {e}", flush=True)
            return
        print(f"[saguaro] starting again with {name} ..." if why == "switch" else
              f"[saguaro] starting again with {name}'s new engine settings ...", flush=True)
        svc.close_for_restart(f"the server switches to {name}" if why == "switch" else
                               "Saguaro is starting again with new engine settings")
        from serve import telemetry
        from serve.server import flush_server_log
        telemetry.end_readers()
        flush_server_log()                           # (os._exit skips atexit: the queued log lines first)
        os._exit(RESTART_EXIT)
