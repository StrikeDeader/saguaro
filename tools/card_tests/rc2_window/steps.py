#!/usr/bin/env python3
"""tools/card_tests/rc2_window/steps.py - the five steps of the rc2 card window (PLAN-rc2-window-scripts.md),
each one a function that measures and answers a result dict; window.py runs one step per child process.

The steps:
  device-parity - the device tests by name (glm_model_test, nemochonk_model_test first) and by ctest label
                  (nemochonk-device, glimmer, gpu), through --ctest-bin on --build-dir;
  files-load    - every offered file (the NemoChonk and Glimmer GGUFs, as paths) loads on a test copy of its
                  family's config and answers one greedy prompt; a file not on disk is "not here", not a
                  failure; one greedy answer per file is kept under <out>/answers/;
  switches      - each switch of --switches (a JSON table of env/arg arms per side) measured off vs on:
                  greedy output identical?, tokens/s of --measure-rounds answers of --measure-tokens a side,
                  the sides rotated per round; a switch that needs a reload (every one the table ships: the
                  engines read their switches at load) gets alternating loads, one server per answer;
  layouts       - the NemoChonk layouts of --layouts (a JSON table of config/env arms) on the window's cards:
                  one chat and two chats a side, the per-card busy % sampled at 10 Hz beside each run
                  (draft_measure.BusySampler at interval 0.1);
  glimmer       - one verify pass timed at --verify-rows rows (the draft width is rows minus
                  --rows-offset), drafted vs undrafted greedy identical, the draft acceptance off the engine's
                  own done line, and one and two chats.

Everything a server writes stays under its own out folder (cardrun.test_config: its own log, session folder
and learned-state files, no api_key); the busy sampler, the done-line reading and the greedy prompts are
draft_measure's; the HTTP shapes are cardrun's.  Nothing here touches a GPU itself - the servers it starts do,
on the box the manager runs this on.
"""
from __future__ import annotations

import copy
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE.parent))
import cardrun  # noqa: E402
import draft_measure as DM  # noqa: E402

PROMPT = DM.PROMPTS[0][1]
_SERVERS: list = []
_LOCK = threading.Lock()


def _register(srv):
    with _LOCK:
        _SERVERS.append(srv)


def _unregister(srv):
    with _LOCK:
        if srv in _SERVERS:
            _SERVERS.remove(srv)


def cleanup_started():
    """Stop every server THIS process started, newest first (a step's time limit or a kill ends exactly what
    the script itself started - never anything else)."""
    with _LOCK:
        srvs = list(reversed(_SERVERS))
    for srv in srvs:
        try:
            srv.stop()
        except Exception:
            pass


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Server:
    """One test copy of a run config on one port (cardrun.test_config's surgery), started with `overrides`
    applied on top: {"args": {flag: value}, "env": {VAR: value}, keys like "layout"/"draft"/"model" set at
    the top level}.  The command is --server-cmd's template when given (placeholders {python} {port}
    {config} {log} {out}), else the project's own `python -m serve.server --config ... --port ...`."""

    def __init__(self, a, cfg: dict, tag: str, overrides: dict | None = None):
        self.a = a
        self.tag = tag
        self.out = Path(a.out) / tag
        self.out.mkdir(parents=True, exist_ok=True)
        c = copy.deepcopy(cfg)
        for key, value in (overrides or {}).get("keys", {}).items():
            c[key] = value
        if overrides and overrides.get("args"):
            args = list(c.get("args") or [])
            for flag, value in overrides["args"].items():
                args = cardrun.set_flag(args, flag, value)
            c["args"] = args
        if overrides and overrides.get("env"):
            env = dict(c.get("env") or {})
            env.update(overrides["env"])
            c["env"] = env
        self.port = free_port()
        self.tc = cardrun.test_config(c, self.out, self.port)
        self.cfg_path = self.out / "config.json"
        self.cfg_path.write_text(json.dumps(self.tc, indent=1), encoding="utf-8")
        self.engine_log = Path(self.tc.get("log") or (self.out / "engine.log"))
        self.proc = None

    def command(self) -> list:
        import shlex
        if self.a.server_cmd:
            out = []
            for tok in shlex.split(self.a.server_cmd):
                out.append(tok.format(python=sys.executable, port=self.port, config=str(self.cfg_path),
                                      log=str(self.engine_log), out=str(self.out), root=str(ROOT)))
            return out
        return [sys.executable, "-m", "serve.server", "--config", str(self.cfg_path),
                "--port", str(self.port)]

    def start(self, load_timeout: int | None = None):
        kv = cardrun.kv_streaming_guard(self.tc.get("args") or [])
        if kv:
            raise RuntimeError(kv)
        _register(self)
        env = dict(os.environ)
        env.update({str(k): str(v) for k, v in (self.tc.get("env") or {}).items()})
        with open(self.out / "serve.log", "ab") as log:
            self.proc = subprocess.Popen(self.command(), cwd=str(ROOT), stdout=log,
                                         stderr=subprocess.STDOUT, env=env)
        (self.out / "serve.pid").write_text(str(self.proc.pid))
        self.wait_ready(load_timeout or self.a.load_timeout)
        return self.proc.pid

    def wait_ready(self, timeout_s: int, interval_s: float = 2.0):
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout_s:
            st = cardrun.health_status(self.port)
            if st == "ready":
                return
            if st == "failed":
                raise RuntimeError(f"the load failed; see {self.out / 'serve.log'} and {self.engine_log}")
            if self.proc is not None and self.proc.poll() is not None:
                raise RuntimeError(f"the server died while loading (exit {self.proc.returncode}); "
                                   f"see {self.out / 'serve.log'}")
            time.sleep(interval_s)
        raise RuntimeError(f"no ready /health on :{self.port} after {timeout_s} s")

    def read_engine_log(self) -> str:
        return cardrun.read_log(self.engine_log)

    def stop(self):
        if self.proc is None:
            return
        for pid in [self.proc.pid] + cardrun.port_pids(self.port):
            try:
                os.kill(pid, signal.SIGTERM)
            except (ProcessLookupError, PermissionError):
                pass
        t0 = time.monotonic()
        while cardrun.port_pids(self.port) and time.monotonic() - t0 < 30.0:
            time.sleep(0.5)
        for pid in cardrun.port_pids(self.port):
            try:
                os.kill(pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
        try:
            self.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            try:
                self.proc.kill()
                self.proc.wait(timeout=5)
            except (OSError, subprocess.TimeoutExpired):
                pass
        self.proc = None
        _unregister(self)


def greedy_body(max_tokens: int) -> dict:
    return {"messages": [{"role": "user", "content": PROMPT}], "temperature": 0, "max_tokens": int(max_tokens)}


def measure(a, srv: Server, max_tokens: int) -> dict:
    """One greedy answer: (text, tokens/s from the server's own completion_tokens over the wall time)."""
    t0 = time.monotonic()
    reply = cardrun.ask(srv.port, greedy_body(max_tokens), timeout=a.ask_timeout)
    wall = max(time.monotonic() - t0, 1e-6)
    text, finish, _cached = cardrun.answer_of(reply)
    if not text:   # (a model still thinking at the limit: the thinking is the answer to keep)
        text = str(((reply.get("choices") or [{}])[0].get("message") or {}).get("reasoning_content") or "")
    used = int((reply.get("usage") or {}).get("completion_tokens") or 0)
    return {"text": text, "finish": finish, "completion_tokens": used, "wall_s": round(wall, 3),
            "tok_s": round(used / wall, 2) if used else None}


def run_chats(a, srv: Server, n: int, max_tokens: int) -> list:
    """n concurrent greedy chats on one server; each returns its measurement (the threads' walls overlap)."""
    results: list = [{}] * n

    def one(i):
        results[i] = measure(a, srv, max_tokens)

    threads = [threading.Thread(target=one, args=(i,)) for i in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=a.ask_timeout + 30)
    return results


def wait_done_line(srv: Server, timeout_s: float = 10.0):
    """The engine's done line for the request that just finished - the engine writes it as the request ends,
    so the log can lag the API's answer by a moment; poll for it (draft_measure reads the same line)."""
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        line = DM.last_done_line(srv.read_engine_log()) or ""
        done = DM.parse_done_line(line)
        if done:
            return done
        time.sleep(0.1)
    return None


def busy_around(fn):
    """(the result of fn(), the per-card mean busy % at 10 Hz beside it) - draft_measure.BusySampler at
    interval 0.1; a box with no card tool samples None and the run says so (never silently)."""
    vendor = DM.detect_vendor()
    sampler = DM.BusySampler(vendor, interval=0.1)
    sampler.start()
    try:
        out = fn()
    finally:
        samples = sampler.stop()
    return out, DM.BusySampler.averages(samples), vendor


# ------------------------------------------------------------------------------------------- step 1
def run_device_parity(a) -> dict:
    if not a.build_dir:
        return {"status": "fail", "error": "--build-dir names the ctest build tree the device tests live in"}
    build = Path(a.build_dir)
    if not build.is_dir():
        return {"status": "fail", "error": f"the build dir {build} is not a directory"}
    runs = []

    def ctest(extra: list) -> dict:
        import shlex
        cmd = shlex.split(a.ctest_bin) + ["--test-dir", str(build), "--output-on-failure"] + extra
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=a.ctest_timeout)
        except subprocess.TimeoutExpired:
            return {"cmd": cmd, "rc": None, "error": f"ctest timed out after {a.ctest_timeout} s"}
        except OSError as e:
            return {"cmd": cmd, "rc": None, "error": str(e)}
        tail = [ln for ln in (p.stdout or "").splitlines() if ln.strip()][-6:]
        return {"cmd": cmd, "rc": p.returncode, "tail": tail}

    runs.append(ctest(["-R", "^(glm_model_test|nemochonk_model_test)$"]))
    for label in ("nemochonk-device", "glimmer", "gpu"):
        runs.append(ctest(["-L", label]))
    ran = [not any("No tests were found" in ln for ln in r.get("tail", [])) and any("tests passed" in ln for ln in r.get("tail", []))
           for r in runs]   # (ctest exits 0 when a label names no test: that is not a pass)
    for r, one in zip(runs, ran):
        r["ran"] = one
    ok = all(r.get("rc") == 0 for r in runs) and any(ran)
    return {"status": "pass" if ok else "fail", "runs": runs, "empty": [r["cmd"][-1] for r, one in zip(runs, ran) if not one]}


# ------------------------------------------------------------------------------------------- step 2
def run_files_load(a) -> dict:
    entries = []
    for model, paths, cfg_path in (("nemochonk", a.nc_files, a.nc_config), ("glimmer", a.gl_files, a.gl_config)):
        if not paths:
            continue
        if not cfg_path:
            return {"status": "fail", "error": f"--{model}-config is needed for the {model} files"}
        cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
        for f in paths:
            p = Path(f)
            if not p.is_file():
                entries.append({"model": model, "file": str(f), "status": "not-here"})
                continue
            entry = {"model": model, "file": str(f), "status": "fail"}
            srv = Server(a, cfg, f"files/{model}/{p.stem}",
                         overrides={"keys": {"pack": str(p.resolve())}} if cfg.get("engine") == "model-host"
                         else {"args": {a.model_flag: str(p.resolve())}})   # (a model-host config names its file in "pack")
            try:
                srv.start()
                m = measure(a, srv, a.answer_tokens)
                answers = Path(a.out) / "answers"
                answers.mkdir(parents=True, exist_ok=True)
                (answers / f"{model}-{p.stem}.txt").write_text(m["text"], encoding="utf-8")
                entry.update({"status": "pass", "completion_tokens": m["completion_tokens"], "tok_s": m["tok_s"],
                              "answer_file": str(answers / f"{model}-{p.stem}.txt")})
            except Exception as e:
                entry["error"] = str(e)
            finally:
                srv.stop()
            entries.append(entry)
    ok = not any(e["status"] == "fail" for e in entries)
    return {"status": "pass" if ok else "fail", "files": entries}


# ------------------------------------------------------------------------------------------- step 3
def _arm_overrides(arm: dict) -> dict:
    return {"args": dict(arm.get("args") or {}), "env": dict(arm.get("env") or {}),
            "keys": dict(arm.get("keys") or {})}


def run_switches(a) -> dict:
    table = json.loads(Path(a.switches).read_text(encoding="utf-8"))
    configs = {"nc": a.nc_config, "gl": a.gl_config}
    rows, errors = [], []
    for sw in table:
        item, model = sw.get("item"), sw.get("model", "nc")
        cfg_path = configs.get(model)
        if not cfg_path:
            errors.append(f"{item}: no config for model {model!r}")
            continue
        cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
        reload_needed = sw.get("reload", True)
        texts = {"off": [], "on": []}
        toks = {"off": [], "on": []}
        rounds = a.measure_rounds
        try:
            if reload_needed:
                for r in range(rounds):
                    order = ("off", "on") if r % 2 == 0 else ("on", "off")
                    for side in order:
                        srv = Server(a, cfg, f"switches/{item}/{side}{r}", overrides=_arm_overrides(sw[side]))
                        try:
                            srv.start()
                            m = measure(a, srv, a.measure_tokens)
                        finally:
                            srv.stop()
                        texts[side].append(m["text"])
                        if m["tok_s"] is not None:
                            toks[side].append(m["tok_s"])
            else:
                servers = {}
                try:
                    for side in ("off", "on"):
                        srv = Server(a, cfg, f"switches/{item}/{side}", overrides=_arm_overrides(sw[side]))
                        srv.start()
                        servers[side] = srv
                    for r in range(rounds):
                        order = ("off", "on") if r % 2 == 0 else ("on", "off")
                        for side in order:
                            m = measure(a, servers[side], a.measure_tokens)
                            texts[side].append(m["text"])
                            if m["tok_s"] is not None:
                                toks[side].append(m["tok_s"])
                finally:
                    for srv in servers.values():
                        srv.stop()
        except Exception as e:
            errors.append(f"{item}: {e}")
            continue
        out_dir = Path(a.out) / "switches"
        out_dir.mkdir(parents=True, exist_ok=True)
        for side in ("off", "on"):
            (out_dir / f"{item}-{side}.txt").write_text("\n---\n".join(texts[side]), encoding="utf-8")
        off_t = round(sum(toks["off"]) / len(toks["off"]), 2) if toks["off"] else None
        on_t = round(sum(toks["on"]) / len(toks["on"]), 2) if toks["on"] else None
        identical = len(set(texts["off"] + texts["on"])) == 1 and bool(texts["off"])
        change = round((on_t - off_t) / off_t * 100.0, 1) if off_t and on_t is not None else None
        verdict = "turn OFF by default" if (not identical or (on_t is not None and off_t and on_t < off_t)) \
            else ("ON by default" if on_t is not None else "no measurement")
        rows.append({"item": f"{model}:{item}", "off": off_t, "on": on_t, "change_pct": change,
                     "identical": identical, "verdict": verdict,
                     "off_texts": len(texts["off"]), "on_texts": len(texts["on"])})
    return {"status": "pass" if rows and not errors else "fail", "switches": rows, "errors": errors}


# ------------------------------------------------------------------------------------------- step 4
def run_layouts(a) -> dict:
    if not a.nc_config:
        return {"status": "fail", "error": "--nc-config is needed for the layout arms"}
    arms = json.loads(Path(a.layouts).read_text(encoding="utf-8"))
    cfg = json.loads(Path(a.nc_config).read_text(encoding="utf-8"))
    rows, baseline_text = [], None
    for arm in arms:
        entry = {"item": f"nc:{arm.get('name', 'arm')}", "arms": []}
        for n in arm.get("chats", [1]):
            srv = Server(a, cfg, f"layouts/{arm.get('name', 'arm')}/chats{n}",
                         overrides=_arm_overrides(arm))
            try:
                srv.start()

                def go(srv=srv, n=n):
                    return run_chats(a, srv, n, a.chat_tokens)

                results, busy, vendor = busy_around(go)
                entry["arms"].append({"chats": n, "tok_s": [m.get("tok_s") for m in results],
                                      "busy_avg": busy, "vendor": vendor,
                                      "texts": [m["text"] for m in results]})
                if n == 1 and baseline_text is None:
                    baseline_text = results[0]["text"]
            except Exception as e:
                entry["arms"].append({"chats": n, "error": str(e)})
            finally:
                srv.stop()
        solo = next((x for x in entry["arms"] if x.get("chats") == 1 and x.get("tok_s")), None)
        entry["tok_s"] = round(sum(solo["tok_s"]) / len(solo["tok_s"]), 2) if solo and solo["tok_s"] else None
        entry["identical"] = (baseline_text is not None
                              and all(t == baseline_text for x in entry["arms"] if x.get("texts")
                                      for t in x["texts"]))
        rows.append(entry)
    default_row = rows[0] if rows else None
    for row in rows:
        # every row carries itself in the table - the baseline too (off = on = its own tok/s, 0% change),
        # so the summary never renders the first layout row as Nones
        off_t = default_row.get("tok_s") if default_row else None
        on_t = row.get("tok_s")
        row["off"], row["on"] = off_t, on_t
        row["change_pct"] = round((on_t - off_t) / off_t * 100.0, 1) if off_t and on_t is not None else None
        row["verdict"] = ("turn OFF by default"
                          if row.get("identical") is False or (on_t is not None and off_t and on_t < off_t)
                          else ("OK" if on_t is not None else "no measurement"))
    ok = all(not any("error" in x for x in row["arms"]) for row in rows) and bool(rows)
    return {"status": "pass" if ok else "fail", "layouts": rows}


# ------------------------------------------------------------------------------------------- step 5
def run_glimmer(a) -> dict:
    if not a.gl_config:
        return {"status": "fail", "error": "--gl-config is needed for the Glimmer step"}
    cfg = json.loads(Path(a.gl_config).read_text(encoding="utf-8"))
    try:
        rows_spec = [int(x) for x in str(a.verify_rows).split(",") if x.strip()]
    except ValueError:
        return {"status": "fail", "error": f"--verify-rows {a.verify_rows!r} is not a comma list of integers"}
    verify, errors = [], []
    for rows_n in rows_spec:
        draft = max(rows_n - a.rows_offset, 1)
        srv = Server(a, cfg, f"glimmer/verify{rows_n}", overrides={"keys": {"draft": draft}})
        try:
            srv.start()
            m = measure(a, srv, a.verify_tokens)
            done = wait_done_line(srv)
            verify.append({"rows": rows_n, "draft": draft, "text": m["text"],
                           "completion_tokens": m["completion_tokens"], "done": done})
        except Exception as e:
            errors.append(f"verify{rows_n}: {e}")
        finally:
            srv.stop()
    undrafted = drafted = None
    try:
        srv = Server(a, cfg, "glimmer/undrafted", overrides={"keys": {"draft": 0}})
        try:
            srv.start()
            undrafted = measure(a, srv, a.verify_tokens)["text"]
        finally:
            srv.stop()
        srv = Server(a, cfg, "glimmer/drafted",
                     overrides={"keys": {"draft": a.draft_width}})
        try:
            srv.start()
            drafted = measure(a, srv, a.verify_tokens)["text"]
        finally:
            srv.stop()
    except Exception as e:
        errors.append(f"drafted-vs-undrafted: {e}")
    chats = []
    try:
        for n in (1, 2):
            srv = Server(a, cfg, f"glimmer/chats{n}", overrides={"keys": {"draft": a.draft_width}})
            try:
                srv.start()

                def go(srv=srv, n=n):
                    return run_chats(a, srv, n, a.chat_tokens)

                results, busy_avg, vendor = busy_around(go)
                chats.append({"chats": n, "tok_s": [m.get("tok_s") for m in results],
                              "busy_avg": busy_avg, "vendor": vendor,
                              "texts": [m["text"] for m in results]})
            finally:
                srv.stop()
    except Exception as e:
        errors.append(f"chats: {e}")
    identity = {"undrafted": undrafted, "identical": (undrafted is not None and undrafted == drafted)}
    return {"status": "pass" if verify and not errors else "fail",
            "verify_rows": verify, "drafted_vs_undrafted": identity, "chats": chats, "errors": errors}


STEPS = {"device-parity": run_device_parity, "files-load": run_files_load, "switches": run_switches,
         "layouts": run_layouts, "glimmer": run_glimmer}
STEP_ORDER = ("device-parity", "files-load", "switches", "layouts", "glimmer")