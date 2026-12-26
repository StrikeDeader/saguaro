#!/usr/bin/env python3
"""tools/card_tests/cardrun.py - the one helper the four card checks share (pause.py, save_restore.py,
end_marker.py, elastic_start.py): start a TEST COPY of a run config on a port, and stop it by port owner.

What a test copy is (the same surgery tools/card_tests/layer_pause.sh does with inline python):

  * its OWN engine log - cfg["log"] moves under the out folder, so the engine's stderr never lands in the
    install's own log (the card box's live model keeps its file);
  * its OWN session / slot folder - a --session-dir in args (QFN) or the family's slot-dir env
    (SAGUARO_HY4_SLOT_DIR, SAGUARO_MM3_SLOT_DIR, SAGUARO_IK2_SLOT_DIR, SAGUARO_DS4_SLOT_DIR) moves under the out
    folder too, so the check never reads or writes the live box's saved conversations;
  * its OWN expert profile and learned-state files - the "expert_profile_save" key, the
    --expert-profile-save argument and the state env (STATE_ENV: the GLM family's usage and cpu-lane cal,
    Hy4's cpu-lane/route/draft/hot files, Inkling 2's drafting choice and lt picks) move under the out
    folder (PLAN gate-read-stall item 5: on mortar the gate's test copy saved the expert profile into the
    production var dir) - and a state path the rewrite set does not know that still points under the
    install's var/ or a folder the live config names its state in REFUSES the start
    (install_state_refusal): the test copy writes NOTHING into the standard install;
  * NO api_key - the readiness poll and the requests send none;
  * the port on the command line (--port), not only in the config.

The lessons the 12-02 hand runs (ref/pause_check.py, ref/mortar-h5.sh, ref/mortar-batch129b.sh,
ref/mortar-l11.sh) learned, baked in here so a tool cannot repeat them:

  * "exe" points at the TEST build, not the install's: SAGUARO_TEST_EXE names the candidate engine - a full
    path to the binary, or a build folder whose basename the config's exe is looked up in (the mortar runs'
    `exe = build-hip/<name>`).  Every tool prints the exe it started, so a PASS cannot be read as the
    install's engine passing.
  * --max-context is never shrunk below the prompt: context_guard() says so before a request is sent, and
    raise_context() only ever raises --ctx / --max-context (ref/mortar-l11.sh raised it to 262144; a tool
    that quietly lowered it would answer about a truncated prompt and call that a pass).
  * --kv-streaming takes a value: kv_streaming_guard() refuses a config whose --kv-streaming stands bare (the
    engine reads the next argument as its value - a following flag became the value and the start died).

Nothing here touches a GPU: the helper only starts/stops the server and speaks HTTP to it.  The card work is
the server's and the engine's, on the box the manager runs this on.

    from cardrun import CardServer, test_config, ask, ...
"""
from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import config_values as CV  # noqa: E402
import card_hold as CH  # noqa: E402  (PLAN card-hold: the run holds the cards while its test servers run)

# the family's saved-conversation folder, by engine (src/hy4/hy4_main.cpp, src/mm3/mm3_main.cpp,
# src/ik2/ik2_main.cu, src/ds4/ds4_main.cpp); QFN takes a --session-dir argument instead.
SLOT_ENV = {"hy4": "SAGUARO_HY4_SLOT_DIR", "minimax": "SAGUARO_MM3_SLOT_DIR", "ik2": "SAGUARO_IK2_SLOT_DIR",
            "deepseek": "SAGUARO_DS4_SLOT_DIR"}

# The learned-state files a config can name besides the conversations (PLAN gate-read-stall item 5, ADDED
# 12-08: the gate's test copy must write NOTHING into the standard install - on mortar it saved the expert
# profile into the production var dir).  Each is a file the engine WRITES (the GLM family's usage and
# cpu-lane cal, Hy4's cpu-lane/route/draft/hot files, Inkling 2's drafting choice and lt picks); the test
# copy moves every one under its own out folder.  The conversations are SLOT_ENV and --session-dir; the
# expert profile is the "expert_profile_save" key (and the --expert-profile-save argument); the log is
# "log".  What is left is the backstop: install_state_refusal refuses a copy that still points under the
# install.
STATE_ENV = ("SAGUARO_GLM_USAGE", "SAGUARO_GLM_CPU_CAL", "SAGUARO_HY4_Q4X_FILE", "SAGUARO_HY4_ROUTE_FILE",
             "SAGUARO_HY4_DRAFT_FILE", "SAGUARO_HY4_HOT_FILE", "SAGUARO_IK2_DRAFT_FILE", "SAGUARO_IK2_LT_STORE",
             "SAGUARO_METAL_EXPERT_PROFILE_SAVE")   # (the Mac's stock config: every G4 step refused on it, b10)
# paths the engine only READS (the Metal expert profile it starts from): the backstop leaves them be
READ_ENV = ("SAGUARO_METAL_EXPERT_PROFILE",)

# the turn-end marker each family answers with (serve/server.py's stop lists): the text that must NOT
# appear in an answer that ended naturally (end_marker.py).  hy4's carries the pack's tag (<｜hy_end:..｜>),
# which no fixed string can name - end_marker.py also fails any answer that leaks a "<|" ... "|>" token.
END_MARKERS = {"ling": ["<|role_end|>"],
               "glm": ["<|user|>", "<|observation|>"],
               "deepseek": ["<｜end▁of▁sentence｜>", "<｜User｜>"],
               "minimax": ["[e~[", "]~b]"],
               "ik2": ["<|content_model_end_sampling|>"],
               "qfn": ["<|endoftext|>"]}


def family_of(cfg: dict) -> str:
    """"hy4", "ik2", "ling", "minimax", "deepseek", "qfn" or "glm", from the exe name the way serve/models.py
    reads the hand-made card configs (its installer record is what the setup writes; a card box's config
    carries the exe, and that is what a test copy keeps)."""
    exe = Path(str(cfg.get("exe", ""))).name
    for fam, names in (("hy4", ("maya-hy4", "saguaro-hy4")), ("ik2", ("maya-ik2", "saguaro-ik2")),
                       ("ling", ("maya-ling", "saguaro-ling")), ("minimax", ("maya-mm3", "saguaro-mm3")),
                       ("deepseek", ("maya-ds4", "saguaro-ds4")), ("qfn", ("maya-qfn", "saguaro-qfn"))):
        if exe.startswith(names):
            return fam
    inst = (cfg.get("installer") or {}).get("family")
    return inst if inst in ("hy4", "ik2", "ling", "minimax", "deepseek", "qfn", "glm") else "glm"


def test_exe(cfg: dict, env: dict | None = None) -> str | None:
    """The TEST build's exe for this config, or None to keep the config's: SAGUARO_TEST_EXE is a full path to
    the binary, or a build folder - the config's exe basename is looked up in it (ref/mortar-l11.sh:
    `exe = os.path.join(T, "build-hip", os.path.basename(c["exe"]))`)."""
    v = (env if env is not None else os.environ).get("SAGUARO_TEST_EXE")
    if not v:
        return None
    p = Path(v)
    if p.is_dir():
        return str(p / Path(str(cfg.get("exe", ""))).name)
    return str(p)


def _under_out(value: str, out_dir: Path) -> str:
    """A state path moved under the out folder, keeping its file name (the copy's own folder is where its
    state goes: PLAN gate-read-stall item 5)."""
    name = Path(str(value)).name
    return str(Path(out_dir) / (name if name else "state"))


def _resolved_path(value: str, root: Path) -> Path:
    p = Path(str(value))
    return p if p.is_absolute() else root / p


def _is_path_like(value: str) -> bool:
    """A value that looks like a path (a bare flag or a number is not one)."""
    s = str(value)
    return s.startswith(("/", "~")) or "/" in s or "\\" in s


def _state_arg_values(args: list, flag: str) -> list:
    """The value a state argument carries (a bare flag at the end carries none: the config's own bad shape,
    left for the engine's words, as --session-dir's is)."""
    out = []
    args = list(args)
    for i, a in enumerate(args):
        if a == flag and i + 1 < len(args) and not str(args[i + 1]).startswith("-"):
            out.append(str(args[i + 1]))
    return out


def _live_state_values(cfg: dict) -> list:
    """Every state path the LIVE config carries: its log, the expert profile (key and argument), the
    conversations (--session-dir, the slot-folder env) and the learned-state files (STATE_ENV)."""
    vals = []
    for key in ("log", "expert_profile_save", "session_dir"):
        v = cfg.get(key)
        if isinstance(v, str) and v.strip():
            vals.append(v)
    args = cfg.get("args") or []
    vals += _state_arg_values(args, "--session-dir") + _state_arg_values(args, "--expert-profile-save")
    env = cfg.get("env") or {}
    for fam, var in SLOT_ENV.items():
        for key in (var, var.removeprefix("SAGUARO_")):   # the engines read both spellings
            if env.get(key):
                vals.append(str(env[key]))
    for key in STATE_ENV:
        if env.get(key):
            vals.append(str(env[key]))
    return vals


def install_state_refusal(tc: dict, live: dict, out_dir: Path) -> str:
    """'' when the test copy `tc` (test_config's output from the live config `live`) names no state path under
    the install: the install's var/ (ROOT/var - server.py's VAR_DIR, the production var dir: mortar 12-08's
    gate run saved the expert profile into it) or any folder the live config names its own state in (the
    parents of the state paths `live` carries).  PLAN gate-read-stall item 5: the gate's test copy writes
    NOTHING into the standard install.  test_config rewrites every state path it knows under the out folder
    first; this is the backstop for the ones it does not know - the start is refused, naming the first path
    left under the install, instead of letting the engine write into it.  The copy's own out folder is
    exempt (that is where its state goes)."""
    root = ROOT
    out = _resolved_path(str(out_dir), root)
    var = root / "var"
    live_dirs = {_resolved_path(v, root).parent for v in _live_state_values(live)}

    def under(p: Path, x: Path) -> bool:
        return p == x or x in p.parents

    def check(where: str, value) -> str:
        if not _is_path_like(value):
            return ""
        p = _resolved_path(value, root)
        if under(p, out):
            return ""                                   # the copy's own folder
        if under(p, var):
            return f"{where} still points into the install's var dir: {value}"
        for d in sorted(live_dirs):
            if under(p, d):
                return f"{where} still points into a folder the live config names its state in: {value}"
        return ""

    for key in ("log", "expert_profile_save", "session_dir"):
        if key in tc:
            why = check(f'the config\'s "{key}"', tc[key])
            if why:
                return why
    for flag in ("--session-dir", "--expert-profile-save"):
        for v in _state_arg_values(tc.get("args") or [], flag):
            why = check(f"the argument {flag}", v)
            if why:
                return why
    for k, v in (tc.get("env") or {}).items():
        if k in READ_ENV:
            continue
        why = check(f'the environment\'s {k}', v)
        if why:
            return why
    return ""


# The residency pins pause.py's test copy carries (PLAN-g4-pin-residency item 1, the set ref/REPORT.md
# proved on mortar's 16 GB card: with these the cut and the control answer byte-identically, 8/8).  The
# adaptive tier off (--adapt-every 0), no PCIe read share (--pcie-frac 0), a fixed prompt chunk
# (--prefill 2048) and the slot give off (SAGUARO_ELASTIC_SLOTS_GIVE=0): nothing moves expert residency
# between two requests, so the two answers compare at all.  --repeatable is NOT used (it would pin the
# one-slot path; G4 tests the batch path).
PIN_RESIDENCY_ARGS = (("--adapt-every", "0"), ("--pcie-frac", "0"), ("--prefill", "2048"))
PIN_RESIDENCY_ENV = "SAGUARO_ELASTIC_SLOTS_GIVE"


def set_flag(args: list, flag: str, value) -> list:
    """args with `flag value` in it: the flag's value replaced when it carries one, its value inserted
    after a bare flag (the --kv-streaming lesson: a bare flag at the end is the config's own bad shape,
    never an IndexError), the pair appended when the flag is absent."""
    args = list(args)
    value = str(value)
    if flag in args:
        i = args.index(flag)
        if i + 1 < len(args) and not str(args[i + 1]).startswith("-"):
            args[i + 1] = value
        else:
            args.insert(i + 1, value)
    else:
        args += [flag, value]
    return args


def drop_flag(args: list, flag: str) -> list:
    """args without `flag` (and the value it carries - a bare flag drops alone): the pin's "no
    --expert-profile-save" - the engine must not save a learned profile that a later start would load
    back (serve/qfn_engine.py's learned_profile_args swaps the load to it when the shapes match)."""
    args = list(args)
    while flag in args:
        i = args.index(flag)
        n = 2 if i + 1 < len(args) and not str(args[i + 1]).startswith("-") else 1
        del args[i:i + n]
    return args


def test_config(cfg: dict, out_dir: Path, port: int, exe: str | None = None,
                pin_residency: bool = False) -> dict:
    """The test copy of a run config: its own log, session/slot folder and learned-state files under
    out_dir (the expert profile - the "expert_profile_save" key and the --expert-profile-save argument -
    included: PLAN gate-read-stall item 5), no api_key, the port set, and the exe moved to the TEST build
    when one is given.  The config itself is only read.  Raises ValueError when a state path the rewrite
    set does not know still points under the install (install_state_refusal): the copy refuses to start
    rather than let the engine write into the production var dir.

    pin_residency (PLAN-g4-pin-residency item 1, pause.py's step): the proven pin set on top - the
    PIN_RESIDENCY_ARGS flags set, PIN_RESIDENCY_ENV=0, and the expert profile save DROPPED (the
    --expert-profile-save and --expert-profile-save-every arguments - the second orphaned without its
    save target - and the "expert_profile_save" / "expert_profile_save_every" keys: with the key gone,
    serve's learned_profile_args has nothing to re-add).  Default off: the other steps ask their own
    questions and keep the config's residency settings (the profile still moves under out_dir, as before)."""
    out_dir = Path(out_dir).resolve()        # absolute: the engine runs from the INSTALL's engines/qfn, so a
                                             # relative folder landed inside the install (mortar/Paul 12-08)
    c = json.loads(json.dumps(cfg))          # a deep copy over JSON: what a config file can carry
    c.pop("api_key", None)
    c["port"] = int(port)
    c["log"] = str(Path(out_dir) / "engine.log")
    args = list(c.get("args") or [])
    if pin_residency:
        for flag, value in PIN_RESIDENCY_ARGS:
            args = set_flag(args, flag, value)
        args = drop_flag(args, "--expert-profile-save")
        args = drop_flag(args, "--expert-profile-save-every")   # (its save target is gone: an orphaned
                                                                #  interval would be against the pin's intent)
        c.pop("expert_profile_save", None)
        c.pop("expert_profile_save_every", None)
    if "--session-dir" in args:              # QFN's saved conversations
        i = args.index("--session-dir")
        if i + 1 < len(args):                # a bare --session-dir is the config's own bad shape: leave
            args[i + 1] = str(Path(out_dir) / "sessions")   # it for the engine's words, do not IndexError
    for i, a in enumerate(args):
        # the expert profile the engine saves to (a bare flag at the end is the config's own bad shape: left
        # for the engine's words, as --session-dir's is)
        if a == "--expert-profile-save" and i + 1 < len(args) and not str(args[i + 1]).startswith("-"):
            args[i + 1] = _under_out(args[i + 1], out_dir)
    if CV.is_model_host(c):                  # (the model host: no args, its conversations' folder is a key)
        if c.get("session_dir"):
            c["session_dir"] = str(Path(out_dir) / "sessions")
    else:
        c["args"] = args
    save = c.get("expert_profile_save")
    if isinstance(save, str) and save.strip():
        c["expert_profile_save"] = _under_out(save, out_dir)
    env = dict(c.get("env") or {})
    for fam, var in SLOT_ENV.items():
        for key in (var, var.removeprefix("SAGUARO_")):   # the engines read both spellings
            if env.get(key):
                env[key] = str(Path(out_dir) / "sessions")
    for key in STATE_ENV:                    # the learned-state files (usage, cpu-lane cal, ...)
        if env.get(key):
            env[key] = _under_out(env[key], out_dir)
    if pin_residency:
        env[PIN_RESIDENCY_ENV] = "0"         # the slot give off (the setup's GENERIC_ENV writes it as "1")
    if env:
        c["env"] = env
    if exe:
        c["exe"] = exe
    why = install_state_refusal(c, cfg, out_dir)
    if why:
        raise ValueError(f"the test copy would write into the install - refusing to start: {why}")
    return c


def ensure_slot_dir(cfg: dict, out_dir: Path) -> str:
    """save_restore.py needs the engine to save conversations: point the family's slot folder (or QFN's
    --session-dir) at the out folder, setting it when the config has none.  Returns the folder."""
    out_dir = Path(out_dir).resolve()        # absolute, as in test_config
    fam = family_of(cfg)
    args = list(cfg.get("args") or [])
    if fam == "qfn":
        if "--session-dir" not in args:
            args += ["--session-dir", str(out_dir / "sessions")]
            cfg["args"] = args
            return str(out_dir / "sessions")
        i = args.index("--session-dir")
        if i + 1 >= len(args) or str(args[i + 1]).startswith("-"):
            args.insert(i + 1, str(out_dir / "sessions"))   # a bare flag gets its value (the --kv-
            cfg["args"] = args                              # streaming lesson): no IndexError
        return args[i + 1]
    var = SLOT_ENV.get(fam)
    if var is None:
        raise ValueError(f"{fam}: this engine saves no conversations - save_restore.py has nothing to check")
    env = dict(cfg.get("env") or {})
    if not env.get(var):
        env[var] = str(out_dir / "sessions")
        cfg["env"] = env
    return env[var]


def kv_streaming_guard(args: list) -> str:
    """'' when --kv-streaming is absent or carries its value; the lesson's words when it stands bare (the
    engine reads the NEXT argument as its value: a following flag became "on"'s replacement and the start
    died - the 12-02 hand runs learned it the slow way)."""
    for i, a in enumerate(args):
        if a == "--kv-streaming" and (i + 1 >= len(args) or str(args[i + 1]).startswith("-")):
            return "--kv-streaming takes a value (on / off): a bare one swallows the next argument"
    return ""


def raise_context(cfg: dict, ctx: int) -> None:
    """Raise --ctx / --max-context (and the config's own ctx key) to `ctx` - never below what they already
    say: shrinking the context under the prompt truncates it and the check answers about something else."""
    if CV.is_model_host(cfg):
        if CV.context_of(cfg):               # (none: the model's whole context already)
            CV.set_context(cfg, max(CV.context_of(cfg), int(ctx)))
        return
    args = list(cfg.get("args") or [])
    for key in ("--ctx", "--max-context"):
        if key in args:
            i = args.index(key) + 1
            if i < len(args) and str(args[i]).isdigit():
                args[i] = str(max(int(args[i]), int(ctx)))
    cfg["args"] = args
    if isinstance(cfg.get("ctx"), int):
        cfg["ctx"] = max(cfg["ctx"], int(ctx))


def context_guard(max_context: int, prompt_tokens: int, max_tokens: int, slack: int = 8) -> str:
    """'' when the prompt fits the context the way serve/server.py's prepare() counts it
    (prompt + max_tokens + CTX_SLACK <= max_context); the reason when it does not - said BEFORE the request,
    instead of the server's 400 after it."""
    need = int(prompt_tokens) + int(max_tokens) + int(slack)
    if need > int(max_context):
        return (f"the prompt ({prompt_tokens} tokens) + max_tokens ({max_tokens}) + slack ({slack}) = {need} "
                f"does not fit max_context {max_context} - raise --ctx / --max-context, never shrink it")
    return ""


def port_pids(port: int) -> list:
    """Whatever still holds the port (a previous run's engine child outlived its launcher, as layer_pause.sh
    found): ss first (only the lines naming this port), lsof as the fallback."""
    pids = set()
    try:
        out = subprocess.run(["ss", "-ltnp"], capture_output=True, text=True, timeout=10).stdout
        for line in out.splitlines():
            if f":{port} " in line:
                for tok in line.replace(",", " ").split():
                    if tok.startswith("pid=") and tok[4:].isdigit():
                        pids.add(int(tok[4:]))
    except (OSError, subprocess.SubprocessError):
        pass
    if not pids:
        try:
            out = subprocess.run(["lsof", "-nP", "-t", "-i", f"TCP:{port}", "-s", "TCP:LISTEN"],
                                 capture_output=True, text=True, timeout=10).stdout
            pids = {int(t) for t in out.split() if t.isdigit()}
        except (OSError, subprocess.SubprocessError):
            pass
    return sorted(pids)


def health_status(port: int) -> str:
    """"ready" (200), "failed" (the failed-load page - stop at once, tools/card_tests/health.sh's rule) or
    "loading" (still starting, or nothing answers the port)."""
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as r:
            return "ready" if r.status == 200 else "loading"
    except urllib.error.HTTPError as e:
        try:
            body = e.read().decode("utf-8", "replace")
        except Exception:
            body = ""
        # health.sh's rule: only `"status": "failed"` is the failed page - a loading line that merely
        # mentions a failed something stays loading (tools/test_card_tools.py pins the same)
        import re
        return "failed" if re.search(r'"status"\s*:\s*"failed"', body) else "loading"
    except Exception:
        return "loading"


class AnswerError(RuntimeError):
    """The server ANSWERED with an HTTP error; `.status` is the code and the message carries the server's body.
    A 5xx is the server's OWN transient answer - the restart's loading wall answers 503 "the model is loading"
    with Retry-After: 5 for the whole model load (stall_gate_run retries those) - while a 4xx is the request's
    own fault: a real failure.  A RuntimeError too, so every caller that already catches it is unchanged."""

    def __init__(self, status: int, reason: str):
        super().__init__(f"HTTP {status} from the server: {reason}")
        self.status = int(status)


def ask(port: int, body: dict, timeout: int = 1800) -> dict:
    """POST /v1/chat/completions (no key: the test copy has none) and answer the JSON; an HTTP error raises an
    `AnswerError` carrying the status and the server's body (the 400's reason, the loading wall's 503)."""
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                 data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        reason = e.read().decode("utf-8", "replace")[:300]
        raise AnswerError(e.code, reason) from None


def answer_of(reply: dict) -> tuple:
    """(the answer's text, its finish_reason, its cached_tokens) from a chat-completions answer."""
    ch = (reply.get("choices") or [{}])[0]
    msg = ch.get("message") or {}
    usage = reply.get("usage") or {}
    cached = ((usage.get("prompt_tokens_details") or {}).get("cached_tokens")) or 0
    return msg.get("content") or "", ch.get("finish_reason"), cached


def stream_tokens(port: int, body: dict, on_token) -> str:
    """POST /v1/chat/completions with stream=True, calling on_token(n, monotonic_time) for every token
    delta; returns the whole text (ref/pause_check.py's run_stream)."""
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                 data=json.dumps(dict(body, stream=True)).encode(),
                                 headers={"Content-Type": "application/json"})
    text, n = [], 0
    with urllib.request.urlopen(req, timeout=1800) as r:
        for raw in r:
            ln = raw.decode("utf-8", "replace").strip()
            if not ln.startswith("data:") or ln == "data: [DONE]":
                continue
            d = json.loads(ln[5:])
            ch = (d.get("choices") or [{}])[0].get("delta") or {}
            t = ch.get("content") or ch.get("reasoning_content") or ""
            if t:
                n += 1
                text.append(t)
                on_token(n, time.monotonic())
    return "".join(text)


def model_id(port: int) -> str:
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=30) as r:
        return json.loads(r.read())["data"][0]["id"]


def tokenize_count(port: int, messages: list) -> tuple:
    """(the prompt's token count, its max_model_len) for these messages - the server's own /tokenize, the
    same template and tokenizer the request itself uses (tools/card_tests/park_build.py's measure)."""
    req = urllib.request.Request(f"http://127.0.0.1:{port}/tokenize",
                                 data=json.dumps({"model": "m", "messages": messages}).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        out = json.loads(r.read())
    return int(out["count"]), int(out.get("max_model_len") or 0)


def read_log(path: Path, mark: int = 0) -> str:
    """The log's content from byte `mark` on (what THIS phase wrote), '' when the file does not exist."""
    try:
        with open(path, "rb") as fh:
            fh.seek(mark)
            return fh.read().decode("utf-8", "replace")
    except OSError:
        return ""


def log_mark(path: Path) -> int:
    try:
        return Path(path).stat().st_size
    except OSError:
        return 0


_HOLD = None


def card_hold_for(cfg: dict):
    """This run's card hold (tools/card_hold.py ProcessHold), widened to the config's GPUs: taken by the first test
    server, kept across the run's restarts and arms, released when the tool exits (Ctrl+C / SIGTERM too).  A hold
    someone else has on these cards: HeldError (the tool stops - they are not its cards)."""
    global _HOLD
    if _HOLD is None:
        _HOLD = CH.ProcessHold(f"card test {Path(sys.argv[0]).name}", f"card test {Path(sys.argv[0]).name}",
                               cards=CH.cards_of_config(cfg) or "all")
    return _HOLD.cover(CH.cards_of_config(cfg))


class CardServer:
    """One test copy of a config, running on one port, with everything it writes under `out`."""

    def __init__(self, cfg_path: Path, port: int, out: Path, python: str | None = None):
        self.cfg_path, self.port, self.out = Path(cfg_path), int(port), Path(out)
        self.python = python or os.environ.get("PYTHON") or sys.executable
        self.proc = None
        self.serve_log = self.out / "serve.log"
        self.engine_log = self.out / "engine.log"
        # where THIS run's evidence begins in the two logs (they only ever grow: serve.log opens "ab"
        # below, the engine log opens "a" in serve/server.py).  A re-run over the same --out must not
        # PASS on the previous run's lines - read_serve_log / read_engine_log read from the mark.
        self.serve_mark = self.engine_mark = None

    def start(self):
        pids = port_pids(self.port)
        if pids:
            raise RuntimeError(f"port {self.port} is still held by {pids} - stop the server on it first")
        kv = kv_streaming_guard(json.loads(self.cfg_path.read_text()).get("args") or [])
        if kv:
            raise RuntimeError(kv)
        # PLAN card-hold: the cards are this run's while it lasts - production's starts on the box refuse at once
        # (the hold ends with this process, a crash included); this server passes it (the token rides in the
        # environment it inherits)
        card_hold_for(json.loads(self.cfg_path.read_text()))
        if self.serve_mark is None:      # the FIRST start of this run; restart() keeps the mark, so a
            self.serve_mark = log_mark(self.serve_log)        # check that spans the restart still sees
            self.engine_mark = log_mark(self.engine_log)      # its own save line and its own read-back
        with open(self.serve_log, "ab") as log:
            self.proc = subprocess.Popen([self.python, "-m", "serve.server",
                                          "--config", str(self.cfg_path), "--port", str(self.port)],
                                         cwd=str(ROOT), stdout=log, stderr=subprocess.STDOUT)
        (self.out / "serve.pid").write_text(str(self.proc.pid))
        return self.proc.pid

    def read_serve_log(self) -> str:
        """This run's serve log - from the mark start() took, never from byte 0 of a log a previous run
        over the same --out already filled."""
        return read_log(self.serve_log, self.serve_mark or 0)

    def read_engine_log(self) -> str:
        """This run's engine log, same rule."""
        return read_log(self.engine_log, self.engine_mark or 0)

    def wait_ready(self, timeout_s: int = 1200, interval_s: float = 5.0) -> None:
        """The health.sh rule: ready wins, failed stops at once (the standing page says what went wrong),
        loading keeps waiting; a dead launcher is the caller's problem, said here too."""
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout_s:
            st = health_status(self.port)
            if st == "ready":
                return
            if st == "failed":
                raise RuntimeError(f"the load failed; see {self.serve_log} and {self.engine_log}")
            if self.proc is not None and self.proc.poll() is not None:
                raise RuntimeError(f"the server died while loading (exit {self.proc.returncode}); see {self.serve_log}")
            time.sleep(interval_s)
        raise RuntimeError(f"no ready /health on :{self.port} after {timeout_s} s")

    def stop(self, grace_s: float = 60.0) -> None:
        """Stop OUR server, then whatever still holds the port (the engine child can outlive the launcher -
        layer_pause.sh's cleanup).  Never called before a start: a failure before that leaves a live server
        on the port alone."""
        if self.proc is None:
            return
        for pid in [self.proc.pid] + port_pids(self.port):
            try:
                os.kill(pid, signal.SIGTERM)
            except (ProcessLookupError, PermissionError):
                pass
        t0 = time.monotonic()
        while port_pids(self.port) and time.monotonic() - t0 < grace_s:
            time.sleep(1)
        for pid in port_pids(self.port):
            try:
                os.kill(pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
        try:                                   # reap the launcher WE Popen'd: no zombie until the tool
            self.proc.wait(timeout=10)         # exits; the engine child is already gone by port owner
        except subprocess.TimeoutExpired:
            try:
                self.proc.kill()
            except OSError:
                pass
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
        self.proc = None

    def restart(self, wait_s: float = 8.0) -> None:
        """The save/restore check's restart: stop, let the port go, start the same test config again (its
        session folder stays - that is the point)."""
        self.stop()
        time.sleep(wait_s)
        self.start()
        self.wait_ready()


def write_test_config(cfg_path: Path, out: Path, port: int, pin_residency: bool = False) -> tuple:
    """Read the run config, write its test copy under `out`, and answer (path, test cfg, exe used).
    pin_residency: test_config's residency pin (PLAN-g4-pin-residency item 1, pause.py's step)."""
    cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
    exe = test_exe(cfg)
    tc = test_config(cfg, out, port, exe=exe, pin_residency=pin_residency)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    # a re-run starts with NO saved conversations: park_build's filler is deterministic (same seed, same
    # --tokens), so turn 2 must not read back the PREVIOUS run's file while this run's engine saved nothing
    sessions = out / "sessions"
    if sessions.is_dir():
        shutil.rmtree(sessions)
    sessions.mkdir(exist_ok=True)
    tc_path = out / "config.json"
    tc_path.write_text(json.dumps(tc, indent=1), encoding="utf-8")
    return tc_path, tc, tc["exe"]


def parse_common(tool: str, argv: list, extra=None, desc: str | None = None):
    """The shared argument shape - CONFIG and --port are what the plan asks every check to take; --out moves
    the run's folder (default scratch/<tool>).  desc is the CALLING tool's docstring: cardrun's own first
    line would describe the helper, not the tool, in every --help.  Returns the argparse Namespace; exits
    2 on a bad shape."""
    import argparse
    ap = argparse.ArgumentParser(prog=f"tools/card_tests/{tool}.py",
                                 description=desc.splitlines()[0] if desc else None)
    ap.add_argument("config", help="the run config JSON (the one the live server uses; it is only read)")
    ap.add_argument("--port", type=int, required=True, help="the port to run the test copy on")
    ap.add_argument("--out", default=f"scratch/{tool}", help="the run's folder (default scratch/%(default)s)")
    for a in (extra or []):
        ap.add_argument(*a[0], **a[1])
    return ap.parse_args(argv[1:])          # argv as sys.argv has it: [0] is the script, not an argument


def verdict(ok: bool, line: str) -> int:
    """The one PASS/FAIL line the plan asks for, and the exit code."""
    print(("PASS: " if ok else "FAIL: ") + line, flush=True)
    return 0 if ok else 1
