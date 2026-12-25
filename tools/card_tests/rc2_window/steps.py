#!/usr/bin/env python3
"""tools/card_tests/rc2_window/steps.py - the five steps of the rc2 card window (PLAN-rc2-window-scripts.md,
made faster by PLAN-rc2-window-faster.md), each one a function that answers a result dict; window.py runs one
step per child process.

The steps:
  device-parity - the device tests by name (glm_model_test, nemochonk_model_test first) and by ctest label
                  (nemochonk-device, glimmer, gpu), through --ctest-bin on --build-dir;
  files-load    - every offered file (the NemoChonk and Glimmer GGUFs, as paths) loads on a test copy of its
                  family's config and answers one greedy prompt; a file not on disk is "not here yet", not a
                  failure, and a later batch picks it up; the files that fit a card PAIR load two at a time
                  (one lane per card pair) because this step measures no speed; the answer of every file is
                  kept under <out>/answers/ and its record under <out>/shared/ (resume per file);
  switches      - each switch of --switches measured off vs on: greedy output identical?, tokens/s of
                  --measure-rounds answers of --measure-tokens a side.  The side that IS today's default
                  (the switch table's own claim, checked against the code it cites) rides the model's one
                  default load instead of a load of its own;
  layouts       - the --layouts (a JSON table of config/env arms) arms of THIS run's machine (an arm's
                  "machine" names it; "model" picks its config, nc/gl) on the window's cards: --matrix-rounds
                  loads each (the arms alternating, the odd rounds reversed), each load the arm's chats'
                  decodes and one read per --read-sizes (a NEW prompt each), the per-card busy % sampled at
                  10 Hz beside each run (draft_measure.BusySampler at interval 0.1), the step's ms and the
                  drafter's acceptance off the engine's done lines; every load first checks the engine's
                  layout line (PLAN-speed-matrix-141's step 3) against what was asked - an arm whose line
                  does not match is NOT-RUN, never a number;
  glimmer       - one verify pass timed at --verify-rows rows (the draft width is rows minus
                  --rows-offset), drafted vs undrafted greedy identical, the draft acceptance off the
                  engine's own done line, and one and two chats.  Arms on the same settings share a load.

What the runner shares (loads.py): ONE load carries every measurement every step asked of that arm, the
model's default arm is measured once per model and reused, a second default load at the end of each model's
block brackets the box's drift, and every load has a time limit of its own (--file-limit / --arm-limit) so
one hung load costs one load, not the step.  A load's record is <out>/shared/<key>.json: a PASSed record
that already carries every measure asked is reused, never reloaded.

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
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import cardrun  # noqa: E402
import draft_measure as DM  # noqa: E402
import loads as L  # noqa: E402

PROMPT = DM.PROMPTS[0][1]
FAMILY = {"nc": "nemochonk", "gl": "glimmer"}
_SERVERS: list = []
_LOCK = threading.Lock()
_PRINT_LOCK = threading.Lock()


def _log(msg: str) -> None:
    """One line under a lock: print(..., flush=True) performs more than one write call, and the files-load
    lanes run concurrently, so their lines could interleave mid-line in <out>/logs/<step>.log (the records
    under shared/ are authoritative either way, but the log is the manager's first debugging surface)."""
    with _PRINT_LOCK:
        print(msg, flush=True)


machine_of = L.machine_of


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
    the top level}, and `cards` as the config's own "gpu" key (serve/server.py's child_env turns it into
    HIP_VISIBLE_DEVICES / CUDA_VISIBLE_DEVICES for the backend the config names).  The command is
    --server-cmd's template when given (placeholders {python} {port} {config} {log} {out}), else the
    project's own `python -m serve.server --config ... --port ...`."""

    def __init__(self, a, cfg: dict, tag: str, overrides: dict | None = None, cards=None):
        self.a = a
        self.tag = tag
        self.out = Path(a.out) / tag
        self.out.mkdir(parents=True, exist_ok=True)
        c = copy.deepcopy(cfg)
        ov = copy.deepcopy(overrides or {})
        if cards:
            ov.setdefault("keys", {})["gpu"] = [int(x) for x in str(cards).split(",") if str(x).strip()]
        for key, value in ov.get("keys", {}).items():
            c[key] = value
        if ov.get("args"):
            args = list(c.get("args") or [])
            for flag, value in ov["args"].items():
                args = cardrun.set_flag(args, flag, value)
            c["args"] = args
        if ov.get("env"):
            env = dict(c.get("env") or {})
            env.update(ov["env"])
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
        """Poll /health until the server is ready, the load fails or the limit ends.  The poll starts fast
        and backs off (0.1 s to `interval_s`): a load that is ready in two seconds is measured from the
        second it is ready, and a box with a slow load still polls no tighter than before."""
        t0 = time.monotonic()
        wait = 0.1
        while time.monotonic() - t0 < timeout_s:
            st = cardrun.health_status(self.port)
            if st == "ready":
                return
            if st == "failed":
                raise RuntimeError(f"the load failed; see {self.out / 'serve.log'} and {self.engine_log}")
            if self.proc is not None and self.proc.poll() is not None:
                raise RuntimeError(f"the server died while loading (exit {self.proc.returncode}); "
                                   f"see {self.out / 'serve.log'}")
            time.sleep(wait)
            wait = min(wait * 2, interval_s)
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


def wait_done_line(srv: Server, timeout_s: float = 10.0, mark: int | None = None):
    """The engine's done line for the request that just finished - the engine writes it as the request ends,
    so the log can lag the API's answer by a moment; poll for it (draft_measure reads the same line).
    `mark` scopes the poll to the log fragment written after that byte offset (the matrix rows' own request,
    so an earlier request's line is never mistaken for this one's)."""
    def read() -> str:
        return cardrun.read_log(srv.engine_log, mark) if mark is not None else srv.read_engine_log()

    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        line = DM.last_done_line(read()) or ""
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


# ------------------------------------------------------------------------------------------- the runs
class Run:
    """One step's view of the plan: the loads it owns, the record book, and the one place a load is run -
    reused when its record already answers, else one server carrying every measure, under a limit of its
    own (--file-limit for a file, --arm-limit for every other load)."""

    def __init__(self, a):
        self.a = a
        self.cfgs, self.switches, self.layouts = L.load_inputs(a)
        self.book = L.Book(a.out)
        self.loads = L.plan_for(a)
        self._live: dict = {}
        self._entries: list = []
        self._lock = threading.Lock()

    def mine(self, step: str) -> list:
        return [l for l in self.loads if step in l["steps"]]

    def unit_limit(self, step: str) -> int:
        return int(self.a.file_limit if step == "files-load" else self.a.arm_limit)

    # -- the record of one load
    def record(self, load: dict) -> dict:
        a = self.a
        if not a.force:
            if load.get("drift"):
                # the drift load is its own record: it never SERVES another arm (covering() skips drift
                # records), but a restart still reuses the one it already measured
                rec = self.book.read(load["key"])
                if rec and rec.get("status") == "pass":
                    rec = dict(rec)
                    rec["reused"] = True
                    _log(f"[steps] {load['key']}: reused (the drift pair is already measured)")
                    return rec
            else:
                rec = self.book.covering(load["model"], load["group"], load["measures"])
            if rec:
                rec = dict(rec)
                rec["reused"] = True
                _log(f"[steps] {load['key']}: reused ({len(rec.get('measures') or [])} measures already "
                     f"measured)")
                return rec
        return self.run_load(load)

    def limited(self, step: str, load: dict) -> dict:
        """The load on a thread of its own, stopped at the unit's limit: one hung load costs one load's
        time, the run goes on and what is finished is kept."""
        limit = self.unit_limit(step)
        box: dict = {}

        def work():
            try:
                box["rec"] = self.record(load)
            except BaseException as e:                      # a step's own crash is this load's failure
                box["rec"] = {"key": load["key"], "status": "fail", "error": f"{type(e).__name__}: {e}"}

        t = threading.Thread(target=work, daemon=True)
        t.start()
        t.join(limit)
        if t.is_alive():
            # a snapshot: the OTHER files-load lane's thread inserts/pops _live concurrently (run_single /
            # run_pair), and iterating the dict live raised RuntimeError inside this thread
            for key in [k for k in list(self._live)
                        if k == load["key"] or k.startswith(f"{load['key']}/")]:
                srv = self._live.pop(key, None)   # the lane's own finally may have taken it already
                if srv is None:
                    continue
                try:
                    srv.stop()
                except Exception:
                    pass
            _log(f"[steps] {load['key']}: TIMEOUT at {limit} s - its server is stopped, the run goes on")
            return {"key": load["key"], "model": load["model"], "group": load["group"],
                    "label": load["label"], "status": "timeout", "measures": load["measures"],
                    "results": [], "steps": load["steps"], "drift": bool(load.get("drift")),
                    "seconds": round(limit, 1), "ts": L.stamp(),
                    "error": f"the load's {limit} s limit ended it; its server is stopped"}
        return box.get("rec") or {"key": load["key"], "status": "fail", "error": "no result"}

    def run_load(self, load: dict) -> dict:
        a = self.a
        t0 = time.monotonic()
        base = {"key": load["key"], "model": load["model"], "group": load["group"], "label": load["label"],
                "measures": load["measures"], "steps": load["steps"], "drift": bool(load.get("drift")),
                "default": bool(load.get("default")), "file": load.get("file"), "role": load.get("role")}
        if load.get("present") is False:
            rec = dict(base, status="not-here", results=[], seconds=0.0, ts=L.stamp(),
                       error=f"{load.get('file')} is not on disk yet - a later batch loads it")
            self.book.write(load["key"], rec)
            _log(f"[steps] {load['key']}: not here yet")
            return rec
        cfg = self.cfgs.get(load["model"])
        if cfg is None:
            return dict(base, status="fail", results=[], seconds=0.0, ts=L.stamp(),
                        error=f"no config for model {load['model']!r}")
        if load.get("pair"):
            status, results, error = self.run_pair(load, cfg)
        else:
            status, results, error = self.run_single(load, cfg)
        rec = dict(base, status=status, results=results, seconds=round(time.monotonic() - t0, 1),
                   ts=L.stamp())
        if error:
            rec["error"] = error
        self.book.write(load["key"], rec)
        _log(f"[steps] {load['key']}: {status} in {rec['seconds']} s")
        return rec

    def _tag(self, load: dict, extra: str = "") -> str:
        return f"{load['steps'][0]}/{L.slug(load['label'])}" + (f"/{L.slug(extra)}" if extra else "")

    def run_single(self, load: dict, cfg: dict):
        a = self.a
        srv = Server(a, cfg, self._tag(load), overrides=load["overrides"], cards=load.get("cards"))
        self._live[load["key"]] = srv
        try:
            srv.start()
            if load["role"]["kind"] == "layout":
                why = layout_check(srv)
                if why:                              # (the engine's line does not say what was asked: never a number)
                    return "not-run", [], why
            results = [self.one_measure(srv, m) for m in load["measures"]]
            return "pass", results, None
        except Exception as e:
            return "fail", [], f"{type(e).__name__}: {e}"
        finally:
            self._live.pop(load["key"], None)
            srv.stop()

    def run_pair(self, load: dict, cfg: dict):
        """A "reload": false switch: both sides' servers up at once, the rounds interleaved between them
        (two servers, one request stream - the sides cannot share one process, the engines read the switch
        at load).  One record, two sides."""
        a = self.a
        servers = {}
        try:
            for side in ("off", "on"):
                srv = Server(a, cfg, self._tag(load, side), overrides=load["pair"][side])
                self._live.setdefault(f"{load['key']}/{side}", srv)
                srv.start()
                servers[side] = srv
            answers = {"off": [], "on": []}
            for r in range(a.measure_rounds):
                order = ("off", "on") if r % 2 == 0 else ("on", "off")
                for side in order:
                    answers[side].append(measure(a, servers[side], a.measure_tokens))
            results = [dict(m, answers=answers[m["side"]]) for m in load["measures"]]
            return "pass", results, None
        except Exception as e:
            return "fail", [], f"{type(e).__name__}: {e}"
        finally:
            for key in list(self._live):
                if key.startswith(f"{load['key']}/"):
                    srv = self._live.pop(key)
                    try:
                        srv.stop()
                    except Exception:
                        pass

    def one_measure(self, srv: Server, m: dict) -> dict:
        a = self.a
        if m["kind"] == "id":
            r = measure(a, srv, m["tokens"])
            if m.get("done"):
                r["done"] = wait_done_line(srv)
            return dict(m, **r)
        if m["kind"] == "speed":
            answers = [measure(a, srv, m["tokens"]) for _ in range(m["rounds"])]
            return dict(m, answers=answers)
        if m["kind"] == "chats":
            def go():
                return run_chats(a, srv, m["n"], m["tokens"])
            if m.get("busy"):
                results, busy, vendor = busy_around(go)
            else:
                results, busy, vendor = go(), None, None
            return dict(m, results=results, busy_avg=busy, vendor=vendor)
        if m["kind"] == "decode":
            return measure_decode(a, srv, m["n"])
        if m["kind"] == "read":
            return measure_read(a, srv, m["size"], m["seed"], srv.tc)
        return dict(m, error=f"unknown measure {m.get('kind')!r}")

    # -- the files-load lanes
    def lane(self, step: str, loads: list, sink: list) -> None:
        for load in loads:
            rec = self.limited(step, load)
            with self._lock:
                sink.append(rec)

    def run_lanes(self, step: str, loads: list, lane_lists: list) -> list:
        """The lanes: two card pairs at once when the plan pairs (files-load only - a measured run is alone
        on the box), else one lane at a time.  A lane thread that dies FAILS the step: its remaining files
        would otherwise be skipped with the step still "pass" - the silent truncation the per-load limits
        exist to prevent."""
        sink: list = []
        if len(lane_lists) >= 2:
            errors: list = []

            def worker(lane_loads: list):
                try:
                    self.lane(step, lane_loads, sink)
                except BaseException as e:            # noqa: BLE001 - the thread must not die silently
                    errors.append(e)

            threads = [threading.Thread(target=worker, args=(ln,), daemon=True) for ln in lane_lists]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            if errors:
                raise RuntimeError(f"a files-load lane died ({len(errors)} lane(s)): "
                                   f"{errors[0]!r} - the step fails rather than skip its files silently")
        else:
            for ln in lane_lists:
                self.lane(step, ln, sink)
        order = {l["key"]: i for i, l in enumerate(loads)}
        return sorted(sink, key=lambda r: order.get(r.get("key"), 0))


def _serves(load: dict, **want) -> bool:
    """True when a merged load serves this role (an arm that shares a load keeps every arm it serves)."""
    return any(all(role.get(k) == v for k, v in want.items()) for role in load.get("serves") or [])


def _speed_texts(rec: dict, side: str | None = None) -> list:
    """Every speed answer of a record's measures - one side's when the record interleaved two (a
    "reload": false pair carries both sides in one record)."""
    out = []
    for res in rec.get("results") or []:
        if not isinstance(res, dict) or res.get("kind") != "speed":
            continue
        if side is not None and res.get("side") not in (None, side):
            continue
        out.extend(res.get("answers") or [])
    return out


def _chats_of(rec: dict, n: int) -> dict | None:
    for res in rec.get("results") or []:
        if isinstance(res, dict) and res.get("kind") == "chats" and res.get("n") == n:
            return res
    return None


# ------------------------------------------------------------------------------------------- step 2
def run_files_load(a) -> dict:
    run = Run(a)
    loads = run.mine("files-load")
    present = [l for l in loads if l.get("present")]
    entries: list = [run.limited("files-load", l) for l in loads if not l.get("present")]
    lane_lists = L.lanes(present, a)
    for ln in lane_lists:
        for load in ln:
            _log(f"[steps] files-load lane on cards {load.get('cards') or 'all'}: {load['key']}")
    entries += run.run_lanes("files-load", present, lane_lists)
    answers = Path(a.out) / "answers"
    for rec in entries:
        if rec.get("status") != "pass":
            continue
        for res in rec.get("results") or []:
            if isinstance(res, dict) and res.get("kind") == "id" and res.get("text") is not None:
                answers.mkdir(parents=True, exist_ok=True)
                name = Path(rec.get("file") or rec["key"]).stem
                path = answers / f"{FAMILY.get(rec.get('model'), rec.get('model'))}-{name}.txt"
                path.write_text(res["text"], encoding="utf-8")
                rec["answer_file"] = str(path)
                rec["completion_tokens"] = res.get("completion_tokens")
                rec["tok_s"] = res.get("tok_s")
    ok = not any(e.get("status") in ("fail", "timeout") for e in entries)
    return {"status": "pass" if ok else "fail", "files": entries}


# ------------------------------------------------------------------------------------------- step 3
def run_switches(a) -> dict:
    run = Run(a)
    loads = run.mine("switches")
    recs = {l["key"]: run.limited("switches", l) for l in loads}
    supply = {}
    for load in loads:
        for s in load.get("supplies") or []:
            supply[(s["item"], s["side"])] = (load["key"], recs[load["key"]])
    rows, errors = [], []
    for sw in run.switches:
        item, model = sw.get("item"), sw.get("model", "nc")
        if not run.cfgs.get(model):
            errors.append(f"{item}: no config for model {model!r}")
            continue
        side, why = L.default_side(sw, run.cfgs[model])
        texts, toks = {"off": [], "on": []}, {"off": [], "on": []}
        sources = {}
        for s in ("off", "on"):
            got = supply.get((item, s))
            if got is None:
                errors.append(f"{item}: nothing measured the {s} side")
                continue
            key, rec = got
            sources[s] = key
            if rec.get("status") != "pass":
                errors.append(f"{item}: the {s} side's load {rec.get('status')}: {rec.get('error')}")
                continue
            for ans in _speed_texts(rec, s):
                texts[s].append(ans["text"])
                if ans.get("tok_s") is not None:
                    toks[s].append(ans["tok_s"])
        off_t = round(sum(toks["off"]) / len(toks["off"]), 2) if toks["off"] else None
        on_t = round(sum(toks["on"]) / len(toks["on"]), 2) if toks["on"] else None
        if texts["off"] and texts["on"]:
            identical = len(set(texts["off"] + texts["on"])) == 1
            verdict = ("turn OFF by default"
                       if not identical or (on_t is not None and off_t and on_t < off_t)
                       else ("ON by default" if on_t is not None else "no measurement"))
        else:
            # a side that never answered (a load that failed or hit its limit) measured nothing: no verdict
            identical, verdict = None, "no measurement"
        change = round((on_t - off_t) / off_t * 100.0, 1) if off_t and on_t is not None else None
        out_dir = Path(a.out) / "switches"
        for s in ("off", "on"):
            if texts[s]:
                out_dir.mkdir(parents=True, exist_ok=True)
                (out_dir / f"{item}-{s}.txt").write_text("\n---\n".join(texts[s]), encoding="utf-8")
        rows.append({"item": f"{model}:{item}", "model": model, "off": off_t, "on": on_t,
                     "change_pct": change, "identical": identical, "verdict": verdict,
                     "off_texts": len(texts["off"]), "on_texts": len(texts["on"]),
                     "sources": sources, "default_arm": side, "default_why": why})
    return {"status": "pass" if rows and not errors else "fail", "switches": rows, "errors": errors}


# ------------------------------------------------------------------------------------------- step 4
def layout_want(srv: "Server") -> dict:
    """What the arm asked of the engine (PLAN-speed-matrix-141's step 3): the layout name (the config's
    "layout" key, when it names one) and the engine card set (the config's "devices", else its --devices -
    the engine's indices 0..n-1 in that order).  A config that names no cards asks no cards: the check
    then covers the layout name and the line's presence alone."""
    tc = srv.tc
    want = {"layout": tc.get("layout"), "devs": None}
    devs = tc.get("devices")
    if devs is None:
        args = [str(x) for x in (tc.get("args") or [])]
        for i, arg in enumerate(args):
            if arg == "--devices" and i + 1 < len(args):
                devs = [int(x) for x in str(args[i + 1]).split(",") if x.strip()]
                break
            if arg.startswith("--devices="):
                devs = [int(x) for x in arg.split("=", 1)[1].split(",") if x.strip()]
                break
    if devs:
        want["devs"] = set(range(len(devs)))
    return want


def parse_layout_line(line: str) -> dict | None:
    """The engine's layout line (PLAN-speed-matrix-141's step 3; host_main prints it as
    "[host]   note: layout: name=<layout> (<row>) stages=<i>:[<cards>]b<b0>-<b1>[tp<w>;...] head=<dev> ...")
    parsed into {"name", "row", "stages": [{"cards", "b0", "b1", "tp"}], "head", ...switches}; None when
    the line is not one of these."""
    i = line.find("layout: ")
    if i < 0:
        return None
    out = {"stages": []}
    for tok in line[i + len("layout: "):].split():
        if tok.startswith("(") and tok.endswith(")") and "name" in out:
            out["row"] = tok[1:-1]
            continue
        if "=" not in tok:
            continue
        k, v = tok.split("=", 1)
        if k == "name":
            out["name"] = v
        elif k == "stages":
            for part in v.split(";"):
                try:
                    idx, rest = part.split(":", 1)
                    cards_s, rest = rest.split("]", 1)
                    cards = [int(x) for x in cards_s[1:].split(",") if x.strip()]
                    tp = 1
                    if "tp" in rest:
                        rest, w = rest.split("tp")
                        tp = int(w)
                    b0_s, b1_s = rest.lstrip("b").split("-")
                    out["stages"].append({"cards": cards, "b0": int(b0_s), "b1": int(b1_s), "tp": tp})
                except (ValueError, IndexError):
                    return None
            if not out["stages"]:
                return None
        else:
            try:
                out[k] = int(v)
            except ValueError:
                out[k] = v
    return out if "name" in out else None


def layout_check(srv: "Server") -> str | None:
    """None when the engine's layout line says what the arm asked (PLAN-speed-matrix-141's step 3); else
    the reason it does not.  An arm whose line does not match what was asked is NOT-RUN, never a number:
    a missing line, an unreadable one, a layout name that is not the asked one, or cards that are not the
    asked ones all come back as a reason."""
    line = None
    for ln in cardrun.read_log(srv.engine_log).splitlines():
        if "layout: " in ln:
            line = ln
    if line is None:
        return "the engine did not say its layout at load (no 'layout: ' note in the engine log)"
    got = parse_layout_line(line)
    if got is None:
        return f"the engine's layout line is not one this runner can read: {line.strip()}"
    want = layout_want(srv)
    # the asked layout names the engine's layout name (NC: tp-stages; GL: tp) or its row id (GL's
    # mangonel-tp2x2) - either answers for it
    if want["layout"] and want["layout"] not in (got.get("name"), got.get("row")):
        return (f"the engine loaded layout '{got.get('name')}' ({got.get('row')}), "
                f"not the '{want['layout']}' that was asked")
    if want["devs"] is not None:
        cards = sorted({c for st in got["stages"] for c in st["cards"]})
        asked = sorted(want["devs"])
        if cards != asked:
            return f"the engine's cards {cards} are not the {asked} that were asked"
    return None


def measure_decode(a, srv: Server, n: int) -> dict:
    """One load's decode of n chats (PLAN-speed-matrix-141's step 2: "decode of one chat and two chats"):
    the chats' tokens/s with the per-card busy % sampled beside them, and the engine's own done line for
    the request that just ended - the step's milliseconds and the drafter's acceptance are the engine's
    figures, never this tool's estimate."""
    mark = cardrun.log_mark(srv.engine_log)

    def go():
        return run_chats(a, srv, n, a.chat_tokens)

    results, busy, vendor = busy_around(go)
    facts = wait_done_line(srv, mark=mark)   # poll: the engine writes the line as the request ends, so a
    # one-shot read can miss it and empty ms_step / drafter (REVIEW-RESULT F2)
    return {"kind": "decode", "chats": n, "tok_s": [m.get("tok_s") for m in results],
            "busy_avg": busy, "vendor": vendor, "texts": [m["text"] for m in results],
            "ms_step": DM.ms_per_step(facts), "drafter": DM.drafter_acc(facts),
            "launches_per_step": None}   # (the engine reports no launch count - the manager's profile does)


def measure_read(a, srv: Server, size: int, seed: str, cfg: dict) -> dict:
    """One read of a NEW `size`-token prompt (built on this server's /tokenize, a fresh seed every call so
    no two reads share a prefix): the prompt's tokens over the wall is the read's tok/s, the busy % beside
    it, max_tokens 1 so the decode adds one token and not a paragraph."""
    try:
        msgs, count = DM.new_read(srv.port, size, seed, reply_cap=8)
    except Exception as e:
        return {"kind": "read", "tokens": size, "error": f"the body could not be built: {e}"}
    body = {"messages": msgs, "temperature": 0, "max_tokens": 1}
    mc = cfg.get("max_context")
    if mc:
        why = cardrun.context_guard(int(mc), count, 1)
        if why:
            return {"kind": "read", "tokens": size, "prompt_tokens": count, "error": why}
    mark = cardrun.log_mark(srv.engine_log)

    def go():
        t0 = time.monotonic()
        reply = cardrun.ask(srv.port, body, timeout=a.ask_timeout)
        return reply, time.monotonic() - t0

    try:
        (reply, wall), busy, vendor = busy_around(go)
    except Exception as e:
        return {"kind": "read", "tokens": size, "prompt_tokens": count, "error": str(e)}
    facts = wait_done_line(srv, mark=mark)   # poll, same as measure_decode (REVIEW-RESULT F2)
    usage = reply.get("usage") or {}
    pt = usage.get("prompt_tokens") or count
    return {"kind": "read", "tokens": size, "prompt_tokens": pt, "wall_s": round(wall, 3),
            "read_tok_s": round(pt / wall, 2) if pt and wall > 0 else None,
            "busy_avg": busy, "vendor": vendor, "done": facts,
            "launches_per_step": None}   # (the engine reports no launch count - the manager's profile does)


def _mean(vals: list) -> float | None:
    vals = [v for v in vals if v is not None]
    return round(sum(vals) / len(vals), 2) if vals else None


def _busy_mean(loads: list, key: str) -> list | None:
    """The per-card mean busy % over the loads' per-load means (a card missing from a load averages over
    the loads it is in; None everywhere when no load sampled)."""
    per = {}
    for load in loads:
        for row in load.get("rows", []):
            for i, v in enumerate(row.get(key) or []):
                if v is not None:
                    per.setdefault(i, []).append(v)
    if not per:
        return None
    return [round(sum(per[i]) / len(per[i]), 1) if per.get(i) else None for i in range(max(per) + 1)]


def run_layouts(a) -> dict:
    """The plan's layout loads (loads.py: each arm of this machine --matrix-rounds times, the odd rounds reversed,
    so a drift in the box hits every arm alike), one row per arm over its loads."""
    try:
        sizes = L.read_sizes(a)
    except ValueError as e:
        return {"status": "fail", "error": str(e), "layouts": [], "errors": [], "machine": machine_of(a)}
    run = Run(a)
    machine = machine_of(a)
    arms = [arm for arm in run.layouts if L.arm_on_machine(arm, machine)]
    errors = [f"{arm.get('name', 'arm')}: no config for model {m!r} (--{m}-config)"
              for arm in arms for m in [str(arm.get("model", "nc"))] if not run.cfgs.get(m)]
    entries = {}
    for load in run.mine("layouts"):
        rec = run.limited("layouts", load)
        role = load["role"]
        if role["kind"] != "layout":                 # (the drift pair's second load: the summary reads its record)
            continue
        entry = entries.setdefault(role["item"], {"item": role["item"], "machine": machine, "model": load["model"],
                                                  "name": role["arm"], "arm": load["spec"], "loads": []})
        status = rec.get("status")
        entry["loads"].append({"round": role["round"], "load": load["key"],
                               "status": status if status in ("pass", "not-run") else "fail",
                               "why": rec.get("error"), "rows": rec.get("results") or []})
    rows, baseline = [], {}                          # (each model answers its own text)
    for entry in entries.values():
        arm, loads = entry["arm"], entry["loads"]
        bad = [ld for ld in loads if ld["status"] == "fail"]
        notrun = [ld for ld in loads if ld["status"] == "not-run"]
        solo = [r for ld in loads for r in ld["rows"] if r.get("kind") == "decode" and r.get("chats") == 1]
        duo = [r for ld in loads for r in ld["rows"] if r.get("kind") == "decode" and r.get("chats") == 2]
        entry["status"] = "fail" if bad else ("not-run" if notrun else "pass")
        entry["why"] = (bad or notrun)[0]["why"] if (bad or notrun) else None
        # PLAN-speed-matrix-141's step 3: a NOT-RUN arm never carries a number - its engine's line did not
        # say what was asked, so nothing it could have answered is a measurement of what was asked
        measured = entry["status"] != "not-run"
        entry["tok_s"] = _mean([_mean(r["tok_s"]) for r in solo]) if solo and measured else None
        entry["tok_s_2chat"] = _mean([_mean(r["tok_s"]) for r in duo]) if duo and measured else None
        entry["ms_step"] = _mean([r.get("ms_step") for r in solo]) if measured else None
        entry["drafter"] = next((r["drafter"] for r in solo if r.get("drafter")), None) if measured else None
        # the manager's ruling (PLAN-speed-matrix-141, 12-24): "launches a step" is NOT measured by the
        # harness - the column stays null with its reason, and the table names the profiler figure as the
        # source; no launch counter goes into the engine
        entry["launches_per_step"] = None
        entry["launches_why"] = ("not measured by the harness - the engine reports no launch count; the "
                                 "source is the profiler figure in ref/NEXT-nc-speed.md")
        entry["busy_avg"] = _busy_mean(loads, "busy_avg") if measured else None
        for size in sizes:
            reads = [r for ld in loads for r in ld["rows"] if r.get("kind") == "read" and r.get("tokens") == size]
            entry[f"read_{size}_tok_s"] = _mean([r.get("read_tok_s") for r in reads]) if measured else None
            rerr = next((r["error"] for r in reads if r.get("error")), None)
            if rerr:
                entry.setdefault("read_errors", {})[size] = rerr
        texts = [t for r in solo for t in (r.get("texts") or [])]
        if texts:
            baseline.setdefault(entry["model"], texts[0])
        baseline_text = baseline.get(entry["model"])
        # a NOT-RUN arm has no texts to compare: identical is unknown, not "NO"
        entry["identical"] = (None if entry["status"] == "not-run" else
                              (baseline_text is not None and bool(texts)
                               and all(t == baseline_text for t in texts)))
        rows.append(entry)
    default_by_model = {}
    for row in rows:
        default_by_model.setdefault(row["model"], row)
    for row in rows:
        # every row carries itself in the table - the baseline too (off = on = its own tok/s, 0% change),
        # so the summary never renders the first layout row as Nones
        default_row = default_by_model.get(row["model"])
        off_t = default_row.get("tok_s") if default_row else None
        on_t = row.get("tok_s")
        row["off"], row["on"] = off_t, on_t
        row["change_pct"] = round((on_t - off_t) / off_t * 100.0, 1) if off_t and on_t is not None else None
        row["verdict"] = ("turn OFF by default"
                          if row.get("identical") is False or (on_t is not None and off_t and on_t < off_t)
                          else ("OK" if on_t is not None else "no measurement"))
    if not arms:
        ok = not errors
    else:
        ok = (not errors and bool(rows)
              and all(r["status"] == "pass" for r in rows)
              and not any(r.get("read_errors") for r in rows))
    return {"status": "pass" if ok else "fail", "layouts": rows, "errors": errors, "machine": machine}


# ------------------------------------------------------------------------------------------- step 5
def run_glimmer(a) -> dict:
    run = Run(a)
    if not a.gl_config:
        return {"status": "fail", "error": "--gl-config is needed for the Glimmer step"}
    try:
        rows_spec = [int(x) for x in str(a.verify_rows).split(",") if x.strip()]
    except ValueError:
        return {"status": "fail", "error": f"--verify-rows {a.verify_rows!r} is not a comma list of integers"}
    loads = run.mine("glimmer")
    recs = {l["key"]: run.limited("glimmer", l) for l in loads}

    def rec_for(what: str) -> dict | None:
        load = next((l for l in loads if _serves(l, kind="glimmer", what=what)), None)
        return recs.get(load["key"]) if load else None

    verify, errors = [], []
    for rows_n in rows_spec:
        rec = rec_for(f"verify{rows_n}")
        if rec is None:
            errors.append(f"verify{rows_n}: no load in the plan")
            continue
        if rec.get("status") != "pass":
            errors.append(f"verify{rows_n}: {rec.get('status')}: {rec.get('error')}")
            continue
        res = next((r for r in rec["results"] if r.get("kind") == "id"), {})
        verify.append({"rows": rows_n, "draft": max(rows_n - a.rows_offset, 1), "text": res.get("text"),
                       "completion_tokens": res.get("completion_tokens"), "done": res.get("done"),
                       "load": rec["key"]})
    drafted = undrafted = None
    for what in ("undrafted", "drafted"):
        rec = rec_for(what)
        if rec is None:
            errors.append(f"{what}: no load in the plan")
            continue
        if rec.get("status") != "pass":
            errors.append(f"{what}: {rec.get('status')}: {rec.get('error')}")
            continue
        res = next((r for r in rec["results"] if r.get("kind") == "id"), {})
        if what == "undrafted":
            undrafted = res.get("text")
        else:
            drafted = res.get("text")
    chats = []
    for n in (1, 2):
        rec = rec_for(f"chats{n}")
        if rec is None:
            errors.append(f"chats{n}: no load in the plan")
            continue
        if rec.get("status") != "pass":
            errors.append(f"chats{n}: {rec.get('status')}: {rec.get('error')}")
            continue
        res = _chats_of(rec, n) or {}
        results = res.get("results") or []
        chats.append({"chats": n, "tok_s": [m.get("tok_s") for m in results],
                      "busy_avg": res.get("busy_avg"), "vendor": res.get("vendor"),
                      "texts": [m.get("text") for m in results], "load": rec["key"]})
    identity = {"undrafted": undrafted, "drafted": drafted,
                "identical": (undrafted is not None and undrafted == drafted)}
    return {"status": "pass" if verify and not errors else "fail",
            "verify_rows": verify, "drafted_vs_undrafted": identity, "chats": chats, "errors": errors}


STEPS = {"device-parity": run_device_parity, "files-load": run_files_load, "switches": run_switches,
         "layouts": run_layouts, "glimmer": run_glimmer}
STEP_ORDER = L.STEP_ORDER