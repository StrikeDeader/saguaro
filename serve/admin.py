"""serve/admin.py - the dashboard's and the Models page's admin, out of serve/server.py
(PLAN-p11-server-split-b; ref/ARCH-16-server-split.md's serve/admin.py line: settings, models, ports,
network).

The Service's admin as functions of the Service: the context reload (set_context), the port move
(set_port), the network allow list (network_info / set_allow), the model listing (models_info), the
engine settings (model_settings), the switch (switch_model) and the delete path (delete_model,
_delete_running, finish_delete).  Each takes `svc` and does what serve/server.py's Service method did
- the method itself a thin delegator - move-only, no behaviour changed: every route keeps exactly
today's checks (serve/test_route_auth.py pins the route table's auth requirements).

The pieces these share with the rest of the server stay where they are and are reached through
`svc`: the run config's writer (_save_run_config), the config's path checks (_model_path,
_is_running), the restart guards (_restart_busy, _restart_into) and the model listing
(models_root).  parse_allow and priority_idle_seconds stay serve/server.py's too - the two functions
that need them read them lazily, the way the file already reaches across (serve/server.py imports
this module at its top).

CPU only; no GPU, no engine, no card.
"""
from __future__ import annotations

import json
import os
import re
import threading
import time
from pathlib import Path

from serve import models
from serve.update import RESTART_EXIT

import config_names  # noqa: E402  (tools/) the config name family: the delete note's paths (serve.models' import puts tools/ on the path)


def set_context(svc, n: int) -> dict:
    """Reload the engine with an n-token context (the dashboard's Context size), on a thread: after the request in
    flight; new requests get a 503 meanwhile.  A start that fails (the context does not fit) puts the old one back;
    a good one is saved into the run config, so the next start keeps it."""
    from serve import driver
    driver.hold_gate(svc)                            # (review H2.2: a reload is a start - not while the cards are held)
    lim = svc.context_limits()
    if not lim["min"] <= n <= lim["max"]:
        raise ValueError(f"the context must be between {lim['min']} and {lim['max']} tokens")
    with svc.status_lock:
        if svc.reload and svc.reload.get("state") in ("waiting", "running"):
            raise ValueError("the model is already reloading")
        svc.reload = {"state": "waiting", "from": svc.engine.max_context, "to": n, "started": time.time(),
                       "error": None}
        reload = dict(svc.reload)
    threading.Thread(target=_reload, args=(svc, reload["from"], n), daemon=True).start()
    return reload


def _restart_with(svc, n: int):
    if hasattr(svc.engine, "set_context"):
        svc.engine.stop()
        svc.engine.set_context(n)
        svc.restart_engine()                         # (review H2.2: the card hold first)
    else:                                            # the mock engine: nothing to start
        time.sleep(float(os.environ.get("SAGUARO_MOCK_RELOAD_S", "2")))
        svc.engine.max_context = n


def _reload(svc, old: int, n: int):
    with svc.fifo:                                  # the request in flight finishes first
        with svc.status_lock:
            svc.reload["state"] = "running"
        print(f"[saguaro] reloading the model with a {n}-token context (was {old}) ...", flush=True)
        err = None
        t0 = time.time()
        try:
            _restart_with(svc, n)
            svc.engine.load_s = round(time.time() - t0, 1)
        except Exception as e:  # noqa: BLE001 - any failed start: put the old context back
            err = f"the engine did not start with a {n}-token context ({e})"
            print(f"[saguaro] {err}; starting it again with {old} ...", flush=True)
            try:
                _restart_with(svc, old)
            except Exception as e2:  # noqa: BLE001
                err += f"; starting again with {old} failed too ({e2}) - the next request tries once more"
        places = max(1, int(getattr(svc.engine, "multi", 0) or 1))   # the reloaded engine's conversations
        if places != svc.fifo.capacity:
            svc.fifo.set_capacity(places)
        if err is None:
            _save_context(svc, n)
            print(f"[saguaro] the model runs with a {n}-token context now", flush=True)
        with svc.status_lock:
            svc.reload.update(state="failed" if err else "done", error=err, ended=time.time(),
                               context=svc.engine.max_context)


def _save_context(svc, n: int):
    """--max-context in the run config (its other keys as they are), so the next start keeps the new size -
    and with it --rope-scale on a QFN config past its YaRN origin: the live move synced the driver's
    command but not this file, and the next start spawns from the file (models.qfn_yarn_follow)."""
    if not svc.config_path:
        return
    try:
        p = Path(svc.config_path)
        cfg = json.loads(p.read_text(encoding="utf-8-sig"))
        inst = cfg.setdefault("installer", {})       # (the first change from the page: what the setup wrote first,
        if "as_set_up" not in inst:                  #  the Models page's Reset - as models.save keeps it)
            inst["as_set_up"] = models.settings_of(cfg)
        args = list(cfg.get("args") or [])
        if "--max-context" in args[:-1]:
            args[args.index("--max-context") + 1] = str(int(n))
        elif "--ctx" in args[:-1] and models.family(cfg) == "ling":   # (saguaro-ling's own name for it)
            args[args.index("--ctx") + 1] = str(int(n))
        else:
            args += ["--max-context", str(int(n))]
        args = models.qfn_yarn_follow(args)          # (a 1M slider move saves --rope-scale 4 with it: saved
                                                     #  args the saved factor can actually reach)
        cfg["args"] = args
        tmp = p.with_name(p.name + ".tmp")
        tmp.write_text(json.dumps(cfg, indent=1), encoding="utf-8")
        os.replace(tmp, p)
    except (OSError, ValueError) as e:
        print(f"[saguaro] could not save the new context in {svc.config_path}: {e}", flush=True)


def set_port(svc, n: int) -> dict:
    """The dashboard's Port: n saved into the run config (and Saguaro's start scripts for it), then - when saguaro.py
    started this server - the server ends with RESTART_EXIT after the request in flight, and saguaro.py starts it again
    on n.  The port must be free on this server's address now (a busy one: an error, nothing saved)."""
    host, port = getattr(svc, "listen", None) or ("127.0.0.1", None)
    if not 1024 <= n <= 65535:
        raise ValueError("the port must be a number from 1024 to 65535")
    if n == port:
        raise ValueError(f"Saguaro listens on {n} already")
    if not svc.config_path:
        raise ValueError("this server runs without a config, so a port cannot be saved: start it with --port")
    if getattr(svc, "port_restart", None):
        raise ValueError("Saguaro is already moving to another port")
    from serve import driver
    driver.settings_gate(svc, svc.config_path)       # (this server would end into a start that refuses)
    import socket
    try:
        with socket.socket(socket.AF_INET6 if ":" in host else socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind((host, n))
    except OSError as e:
        raise ValueError(f"port {n} is in use or not allowed here ({e.strerror or e})") from None
    _save_port(svc, n)
    restarts = bool(os.environ.get("SAGUARO_RESTART_ON_UPDATE"))
    if restarts:
        svc.port_restart = n
        threading.Thread(target=_restart_on_port, args=(svc, n,), daemon=True).start()
    print(f"[saguaro] the port {n} is saved" + (": Saguaro starts again on it" if restarts else
          " - it applies from the next start"), flush=True)
    return {"port": n, "restarts": restarts}


def _restart_on_port(svc, n: int):
    time.sleep(0.5)                                  # (the answer to the page goes out first)
    with svc.fifo:                                  # the request in flight finishes first
        from serve import driver
        try:                                         # (the config edited since: stay up - the port is saved)
            driver.settings_gate(svc, svc.config_path)
        except driver.SettingsRefused as e:
            svc.port_restart = None
            print(f"[saguaro] the move to port {n} is cancelled: {e}", flush=True)
            return
        print(f"[saguaro] starting again on port {n} ...", flush=True)
        svc.close_for_restart()
        from serve import telemetry
        from serve.server import flush_server_log
        telemetry.end_readers()
        flush_server_log()                           # (os._exit skips atexit: the queued log lines first)
        os._exit(RESTART_EXIT)


def _save_port(svc, n: int):
    """"port" in the run config, and --port in Saguaro's start scripts beside it that start this config (setup writes
    run-saguaro-<model>.sh / .bat with the port then chosen; a script would otherwise move it back)."""
    svc._save_run_config({"port": int(n)})
    p = Path(svc.config_path)
    for script in list(p.parent.glob("run-*.bat")) + list(p.parent.glob("run-*.sh")):
        try:
            raw = script.read_bytes()                # (bytes: a .bat keeps its CR LF line ends)
            if p.name.encode() not in raw:
                continue
            new = re.sub(rb"(--port\s+)\d+", lambda m: m.group(1) + str(int(n)).encode(), raw)
            if new != raw:
                script.write_bytes(new)
        except OSError as e:
            print(f"[saguaro] could not change the port in {script.name}: {e}", flush=True)


def network_info(svc) -> dict:
    """The dashboard's Network: the client networks the server answers (the config's "allow", what
    Server.verify_request holds right now) and the low-priority idle grace (SAGUARO_PRIORITY_IDLE_S)."""
    from serve.server import parse_allow, priority_idle_seconds   # (they stay serve/server.py's; lazy: it imports this module)
    httpd = getattr(svc, "http_server", None)
    if httpd is not None:
        allow = [str(n) for n in httpd.allow]
    elif svc.config_path:
        try:
            allow = [str(n) for n in parse_allow(json.loads(
                Path(svc.config_path).read_text(encoding="utf-8-sig")).get("allow"))]
        except (OSError, ValueError):
            allow = []                       # (a config a hand left broken: nothing shown, the page can fix it)
    else:
        allow = []
    return {"allow": allow, "idle_s": priority_idle_seconds(), "saved": bool(svc.config_path)}


def set_allow(svc, value) -> dict:
    """The dashboard's Network allow list: the client networks the server answers, others closed before a byte
    is read.  Saved into the run config like the Port, and - the server checks every connection as it arrives -
    new connections follow it from now; a restart is needed for nothing.  This PC (loopback) is always let in,
    so this page cannot lock itself out.  parse_allow checks the entries and says which one is wrong."""
    from serve.server import parse_allow   # (as network_info's)
    strings = [str(n) for n in parse_allow(value)]      # (ValueError names a bad entry, nothing saved)
    if not svc.config_path:
        raise ValueError('this server runs without a config, so the allow list cannot be saved: start it with --allow')
    svc._save_run_config({"allow": strings})
    httpd = getattr(svc, "http_server", None)
    if httpd is not None:
        httpd.allow = parse_allow(strings)
        httpd.__dict__.pop("_refused", None)           # (an address allowed again may tell about itself again)
    print("[saguaro] \"allow\": " + (", ".join(strings) if strings else "every client the address reaches") +
          " - saved, new connections follow it now", flush=True)
    return {"allow": strings}


def models_info(svc) -> dict:
    """The configs the setup wrote, the running one marked, each with its engine settings; whether a switch or a
    change to the running one can start Saguaro again at once (saguaro.py started this server)."""
    out = models.listing(svc.models_root(), svc.config_path)
    out.update(restarts=bool(os.environ.get("SAGUARO_RESTART_ON_UPDATE")),
               running=Path(svc.config_path).name if svc.config_path else None,
               restarting=getattr(svc, "model_restart", None),
               deleted=getattr(svc, "deleted", None),          # (the model running before, deleted at this start)
               loaded=not hasattr(svc.engine, "alive") or bool(svc.engine.alive()),
               can_unload=all(hasattr(svc.engine, x) for x in ("close", "restart", "alive")),
               pull=svc.pull_slot().snapshot(),                # (the download running now, or the last one)
               leftovers=models.leftovers(svc.models_root()))
    return out


def model_settings(svc, name, settings, dry_run: bool = False) -> dict:
    """The engine settings of the config `name` (the Models page): checked, and unless dry_run saved into it.  The
    running model's start Saguaro again with them (when saguaro.py started this server), after the request in flight;
    another model's apply when it is switched to.  dry_run: the command they make, nothing saved."""
    p = svc._model_path(name)
    cfg = models.read(p)
    if not cfg:
        raise ValueError(f"{p.name}: not a config Saguaro can read")
    new = models.apply(cfg, settings)                 # (a ValueError: what is wrong, nothing saved)
    if dry_run:
        return {"command": models.command(new), "settings": models.shown_settings(new)}
    running = svc._is_running(p)
    if running:
        svc._restart_busy()
        if os.environ.get("SAGUARO_RESTART_ON_UPDATE"):
            from serve import driver
            driver.settings_gate(svc, p)
            driver.hold_gate(svc, new)               # (review H2.3: refused before anything is saved or stopped)
    out = models.save(p, settings)
    restarts = bool(running and out["changed"] and os.environ.get("SAGUARO_RESTART_ON_UPDATE"))
    if restarts:
        svc._restart_into(p, "settings")
    print(f"[saguaro] {p.name}: engine settings saved" + (": Saguaro starts again with them" if restarts else
          " - they apply from its next start" if out["changed"] else " (nothing changed)"), flush=True)
    return {**out, "running": running, "restarts": restarts}


def switch_model(svc, name) -> dict:
    """The Models page's Switch: the config `name` becomes the most recently used one (a start without --config
    picks it), and when saguaro.py started this server it ends with RESTART_EXIT after the request in flight, leaving
    saguaro.py a note (models.SWITCH_FILE) to start that config, on this port."""
    p = svc._model_path(name)
    if svc._is_running(p):
        raise ValueError(f"{p.name} is the model running now")
    cfg = models.read(p)
    why = models.missing(cfg)                        # (saguaro.py would stop at it: no model would run)
    if why:
        raise ValueError(f"{p.name} cannot start: {why} - run the setup again to repair it")
    svc._restart_busy()
    from serve import driver
    driver.settings_gate(svc, p)                     # (this server would end into a start that refuses)
    if os.environ.get("SAGUARO_RESTART_ON_UPDATE"):
        driver.hold_gate(svc, cfg)                   # (review H2.3: the switch would end this server into a refusal)
    if models.own_defaults(p):                       # (its model's own sampling and level, as the setup writes)
        print(f"[saguaro] {p.name}: its model's own sampling and thinking level written into it", flush=True)
    os.utime(p)
    restarts = bool(os.environ.get("SAGUARO_RESTART_ON_UPDATE"))
    if restarts:
        svc._restart_into(p, "switch")
    print(f"[saguaro] {p.name} is the model to start" + (": Saguaro starts again with it" if restarts else
          " next (a start without --config picks it)"), flush=True)
    return {"to": p.name, "model": cfg.get("model_name") or "", "restarts": restarts}


def delete_model(svc, name, files: bool = False, dry_run: bool = False, then=None) -> dict:
    """The Models page's Delete: the config `name` off the list (models.delete), with `files` what its setup
    downloaded for it as well.  Not while Saguaro starts again.  The model running: Saguaro switches to `then` first, and
    the next server deletes it (models.DELETE_FILE) once the engine that ran from it is gone.  dry_run: what would
    go (models.delete_plan), nothing deleted."""
    p = svc._model_path(name)
    running = svc._is_running(p)
    if getattr(svc, "model_restart", None):
        raise ValueError("Saguaro is starting again; try again when it is done")
    if dry_run:
        return {"file": p.name, "running": running, **models.delete_plan(svc.models_root(), p)}
    if running:
        return _delete_running(svc, p, files, then)
    out = models.delete(svc.models_root(), p, bool(files))
    print(f"[saguaro] {p.name} deleted" + (f", and its files ({out['freed'] / 2**30:.1f} GB)" if files else
          " (its files stay)") + "".join(f"; {n} drafts with MTP now (its DFlash2 drafter was deleted)"
                                         for n in out["drafter_users"]), flush=True)
    return out


def _delete_running(svc, p: Path, files: bool, then) -> dict:
    if not then:
        raise ValueError(f"{p.name} is the model running now: pick the model Saguaro switches to first")
    if not os.environ.get("SAGUARO_RESTART_ON_UPDATE"):
        raise ValueError("this server was not started by saguaro.sh or START-SAGUARO.bat, so it cannot switch to another "
                         f"model by itself: start another model, then delete {p.name}")
    if files:                                        # (checked now: the next server only reports)
        plan = models.delete_plan(svc.models_root(), p)
        if not plan["ok"]:
            raise ValueError(plan["why"])
    cfg = models.read(p)                             # (its name, for the page once the config is gone)
    note = svc.models_root() / models.DELETE_FILE
    note.write_text(json.dumps({"config": str(p.resolve()), "files": bool(files), "time": time.time(),
                                "model": cfg.get("model_name") or "", "quant": models.quant_label(cfg, p)}),
                    encoding="utf-8")
    try:
        out = switch_model(svc, then)                # (its checks: not this one, can start, not busy)
    except BaseException:
        note.unlink(missing_ok=True)
        raise
    print(f"[saguaro] {p.name} is deleted once {out['to']} runs" + (", with its files" if files else ""), flush=True)
    return {"deleting": p.name, "to": out["to"], "files": bool(files), "restarts": True}


def finish_delete(svc):
    """The model that ran before this start, deleted now that another one runs (the Models page deleted the
    running one: its note, models.DELETE_FILE, read once - a .maya-delete.json note of before the C122 rename
    is read too).  svc.deleted says how it went, for the page."""
    notes = config_names.note_paths(svc.models_root(), models.DELETE_FILE)
    try:
        note = json.loads(notes[0].read_text(encoding="utf-8"))
    except (IndexError, OSError, ValueError):
        return
    for f in notes:
        try:
            f.unlink()                               # (read once, under either name)
        except OSError:
            pass
    p = config_names.resolve(Path(str(note.get("config") or "")))
    if time.time() - float(note.get("time") or 0) > 900 or not p.is_file() or p.parent != svc.models_root():
        return                                       # (stale, gone already, or not one of these configs)
    if svc._is_running(p):                          # (the switch did not happen: it runs again)
        svc.deleted = {"file": p.name, "error": "it is the model running now", "time": time.time()}
        print(f"[saguaro] {p.name} not deleted: it is the model running now", flush=True)
        return
    try:
        out = models.delete(svc.models_root(), p, bool(note.get("files")))
    except (OSError, ValueError) as e:
        svc.deleted = {"file": p.name, "error": str(e), "time": time.time()}
        print(f"[saguaro] {p.name} not deleted: {e}", flush=True)
        return
    svc.deleted = {**out, "model": note.get("model") or "", "quant": note.get("quant") or "", "time": time.time()}
    print(f"[saguaro] {p.name} deleted" + (f", and its files ({out['freed'] / 2**30:.1f} GB)" if out["files"] else
          " (its files stay)"), flush=True)


