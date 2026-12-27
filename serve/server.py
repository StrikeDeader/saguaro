"""serve/server.py - plan v0.3 P8: OpenAI and Anthropic endpoints over any engine that maps token ids to tokens.

    python -m serve.server --engine mock --port 8095            (a scripted engine, for clients and tests)
    python -m serve.server --config saguaro.json --port 8080    (the real engine, resident: the config's exe picks the
                                                                 driver - engine_kind: the batch driver for a QFN
                                                                 config, the line driver for every other engine)

Endpoints: POST /v1/chat/completions and /v1/responses (OpenAI, stream and non-stream), POST /v1/messages (Anthropic, stream and
non-stream), POST /tokenize and /detokenize, POST /v1/cache/clear (empties this server's conversation cache while the engine
runs - off without SAGUARO_CACHE_CLEAR_API=1), GET /v1/models, GET /models, GET /props, GET /slots, GET /health, GET /mcp. One sequence at a time behind a FIFO (plan: one resident sequence).
With --slot-save-path DIR (also "slot_save_path" in the config): POST /slots/0?action=save|restore {"filename": NAME} (llama-server's
disk-session API, Strata PR #9483's server half) - the conversation the engine holds goes to or comes back from DIR/NAME between
two requests; an engine without session files (the line driver, the mock) or running parallel requests (the QFN engine refuses
session files with --batch) answers 501.
Tools from MCP servers (serve/mcp.py, `"mcp_servers"` in the config or --mcp-config) are offered only to requests that
ask for them with `"strata_mcp": true` - the web app does; other clients see exactly the API they always saw.
Images (optional, when the config has a "vision" entry): OpenAI image_url parts and Anthropic image blocks (base64
data, http(s) URLs or local file paths) go through `vision-glm` (the model's mmproj file) and reach the engine as
embeddings (`GENI`).  JPEG/PNG/BMP/GIF go straight in; WebP, TIFF, AVIF, ... (agents like omp send WebP) are
converted to PNG first with Pillow.  DeepSeek-V4.1 (maya-ds4, `INFO vision=ds4`) runs its vision tower in the engine:
the server only resizes the pictures (serve/ds4_vision.py) and sends their pixels with `GENI`; so does
MiniMax-M3.1-Flash (maya-mm3 with --vision on, `INFO vision=mm3`, serve/mm3_vision.py).
Requests whose prompt plus max tokens exceed the engine's context are REJECTED with 400, never truncated.
An unset (or 0, or -1) max tokens means "unlimited": whatever the prompt leaves of the context.

The engine boundary is `Engine.generate(prompt_ids, max_new, sampling, cancel) -> iterator of token ids`.
`StrataEngine` keeps one `saguaro-glm --serve` process resident (weights, expert arena and VRAM tier load once) and
talks to it over stdin/stdout; `MockEngine` is a scripted stand-in that makes every API path testable without a GPU.
"""
from __future__ import annotations

def engine_kind(cfg: dict) -> str | None:
    """The driver a config needs: "host" for a family served by the model host (serve/model_host.py: "engine":
    "model-host" or an exe named saguaro-model), "batch" for a Qwen3.8-Flash-Next config - its engine is the QFN batch binary
    (engines/qfn: saguaro-qfn, driven by serve/qfn_engine.py's batch protocol) - and "line" for every
    other engine config (today's maya engine, the one-token-at-a-time line protocol - saguaro-hy4, saguaro-ik2
    and saguaro-ling among them: Ling-3.2-air's engine speaks the same GEN/DONE line protocol and answers one
    request at a time); None with no config.  The signal is the engine binary (only the batch driver's name ends
    in qfn), or the model: a Qwen4 config ("arch": "qwen4exp") speaks the batch protocol whatever its engine is called
    (a 1.3.x config's saguaro-qfn-qwen4, before the start moves it to saguaro-qfn)."""
    if model_host.is_model_host(cfg):                   # (the generic model host: a family with a Model, wire 3)
        return "host"
    exe = str(cfg.get("exe") or "").replace("\\", "/").rsplit("/", 1)[-1].lower()
    if exe.endswith(".exe"):
        exe = exe[:-4]
    if exe and (exe.endswith("qfn") or cfg.get("arch") == "qwen4exp"):
        return "batch"
    return "line" if exe else None


# ---- a Qwen3.8-Flash-Next config (engine_kind: batch) runs its driver in THIS server (serve/qfn_engine.py: QFN's own
# batch-protocol driver).
import argparse
import atexit
import collections
import contextlib
import dataclasses
import base64
import hashlib
import hmac
import codecs
import itertools
import json
import math
import os
import queue
import socket
import re
import shutil
import subprocess
import struct
import sys
import tempfile
import threading
import time
import traceback
import urllib.request
import uuid
from array import array
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Iterator, Protocol
from urllib.parse import parse_qs, urlsplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT))   # run as a script (run-<model>.bat) as well as a module
from serve import admin, auth, driver, ds4_vision, errors, expert_counters, families, file_cache, gpu_map, hy4_vision, img1, logctx, loop_guard, mem_ledger, mm3_vision, model_api, model_pull, models, quality, ranks, savings, turbo_live, turn_record, vision_scale  # noqa: E402
from serve import logit_bias as bias_api  # noqa: E402  (batch-logit-bias: the slot's count bound)
from serve.gpu_map import nvml_pids  # noqa: E402  (P11 server split: moved to gpu_map.py)
from serve.families import glimmer, mistral5, nemochonk, qwen, qwen4  # noqa: E402  (serve/families/: the Qwen family's think close, Qwen4's segment tokenizing, Glimmer's ATEM piece, NemoChonk's piece and its picture facts)
from serve.httpserver import BadBody, Server, _backlog  # noqa: E402  (P11 server split F: Server, BadBody and _backlog moved to serve/httpserver.py - ARCH-16's "serve/http.py" line, renamed off http.py so it stops shadowing the stdlib http package when the server runs as a script)
from serve import queues as srv_queue  # noqa: E402  (P11 server split part D: serve/queues.py - rank order, heartbeats; the plan's serve/queue.py name would shadow the stdlib queue for the file's script runs)
import build_stamp  # noqa: E402  tools/build_stamp.py: the engine build stamp /health shows (PLAN-build-stamp-1310)
import card_hold  # noqa: E402  tools/card_hold.py: a test's card hold refuses this server's engine starts (PLAN card-hold)
import settings_schema  # noqa: E402  tools/settings_schema.py: the settings schema and its validator (P2a; CFG-1)

ENGINE_VISION = (ds4_vision.Vision, mm3_vision.Vision)   # the engines that run their vision tower themselves
#                                                          (hy4_vision.Vision is an mm3_vision.Vision)
HY4_TEXT_ONLY = "Hy4-Flash with its pictures off"         # (no vision tower loaded: the errors' name for it)
# the engines without the live per-request Turbo (saguaro-ik2 stops at its keys, saguaro-hy4 ignores them, and
# saguaro-ling reads the plain sampling keys but has no cvec= projection: its requests run exact either way): exact
NO_LIVE_TURBO = {"ik2": "Inkling 2", "hy4": "Hy4-Flash", "ling": "Ling-3.2-air"}
# saguaro-hy4's per-PC files where the config's env names none (child_env): the CPU lane's 4-bit copies' verdict,
# the prompt route's rates, --drafting auto's choice
HY4_LANE_FILE = ROOT / "data" / "hy4-cpu-lane.txt"
HY4_ROUTE_FILE = ROOT / "data" / "hy4-prompt-route.txt"
HY4_DRAFT_FILE = ROOT / "data" / "hy4-drafting.txt"
HY4_MEASURE_DOCS = ("docs/SETTINGS.md", "README.md")      # (the text its first start measures them on)
HY4_MEASURE_CHARS = 200_000
# saguaro-ik2's --drafting auto: this PC's choice (SAGUARO_IK2_DRAFT_FILE) and the requests it is timed on
IK2_DRAFT_FILE = ROOT / "data" / "ik2-drafting.txt"
# what the engines write while they run (not in git): saguaro-ik2's drafting requests, its AMD GEMM picks
VAR_DIR = ROOT / "var"
IK2_DRAFT_TOOL = {"type": "function", "function": {
    "name": "get_weather", "description": "The current weather in a city.",
    "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "The city's name."}},
                   "required": ["city"]}}}
IK2_DRAFT_QS = ("Explain in a few paragraphs how a refrigerator moves heat out of its inside.",
                "Write a Python function that returns the n-th Fibonacci number iteratively, with a docstring.",
                "What is the weather in Paris and in Rome right now? Use the tool for each city.")


def hy4_hot_file(cfg: dict) -> Path:
    """saguaro-hy4's SAGUARO_HY4_HOT scores for this config's model (each layer's experts a start places in VRAM): a file a
    model in the data folder, named by the model's folder."""
    args = cfg.get("args") or []
    pack = Path(args[args.index("--pack") + 1]) if "--pack" in args[:-1] else None
    name = "" if pack is None else pack.parent.name if pack.name in ("saguaro-hy4", "maya-hy4", "pack") else pack.name
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("._") or "model"
    return ROOT / "data" / f"hy4-expert-hot-{name}.bin"


HY4_HOT_SEEDS = ROOT / "data" / "hy4-hot-seed"            # (the scores shipped, a file a size: hy4_hot_seed)
#                                                          (Maya-S and -L: Maya-XS's copied, until learned on their own packs)


def hy4_hot_seed(cfg: dict) -> Path | None:
    """The SAGUARO_HY4_HOT scores shipped for this config's model - data/hy4-hot-seed/hy4-expert-hot-<folder>.bin, the folder's
    name as hy4_hot_file has it (a layout's folder, Hy4-Flash-Maya-XS-8GB, takes its size's) - for a PC that has no
    file of its own yet: its first start then places the experts as every start after it.  None: no such set."""
    name = hy4_hot_file(cfg).name
    stem = name[len("hy4-expert-hot-"):-len(".bin")]
    size = re.match(r"(Hy4-Flash-Maya-[A-Za-z0-9]+)-", stem)
    for s in dict.fromkeys([stem] + ([size.group(1)] if size else [])):
        p = HY4_HOT_SEEDS / f"hy4-expert-hot-{s}.bin"
        if p.is_file():
            return p
    return None


def hy4_measure_ids(cfg: dict) -> Path | None:
    """The text saguaro-hy4 measures this PC's prompt route on at its first start here (SAGUARO_HY4_MEASURE_IDS), before it
    says READY: this install's docs in the model's tokens, written once into the data folder.  None: no tokenizer,
    or the file cannot be written - the engine then measures while it answers."""
    tdir = Path(cfg.get("tokenizer") or "")
    vocab = tdir / "vocab.json"
    if not cfg.get("tokenizer") or not vocab.is_file():
        return None
    try:
        tag = hashlib.md5(vocab.read_bytes()).hexdigest()[:10]
    except OSError:
        return None
    path = ROOT / "data" / f"hy4-measure-ids-{tag}.txt"
    if path.is_file():
        return path
    try:
        import strata_tokenizer as ST
        text = ""
        for name in HY4_MEASURE_DOCS:
            p = ROOT / name
            if p.is_file() and len(text) < HY4_MEASURE_CHARS:
                text += p.read_text(encoding="utf-8", errors="replace")[:HY4_MEASURE_CHARS - len(text)] + "\n\n"
        ids = ST.Tokenizer.from_dir(tdir).encode(text)
        if len(ids) < 8192:
            return None
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.stem}.{os.getpid()}.tmp")   # (per process: two servers never share the tmp path)
        tmp.write_text(f"# saguaro: {', '.join(HY4_MEASURE_DOCS)} in the model's tokens ({len(ids)}) - the text "
                       "saguaro-hy4 measures a PC's prompt route on at its first start there\n" +
                       ",".join(map(str, ids)) + "\n", encoding="utf-8")
        os.replace(tmp, path)
        return path
    except Exception:  # noqa: BLE001 - no text: the engine measures while it answers
        return None


HY4_PICTURE_NOTE = "[a picture was here; pictures are off on this server, so it was not read]"


def hy4_tool_pictures_noted(messages: list) -> list:
    """Hy4-Flash with no vision tower loaded: the pictures (and videos) in tool results as a short text note, so the
    agent's turn goes on instead of failing at every retry.  A user's picture is left: the 400 that says why."""
    out = []
    for m in messages:
        c = m.get("content")
        if m.get("role") == "tool" and isinstance(c, list) and \
                any(isinstance(i, dict) and i.get("type") in ("image", "video") for i in c):
            m = {**m, "content": [{"type": "text", "text": HY4_PICTURE_NOTE}
                                  if isinstance(i, dict) and i.get("type") in ("image", "video") else i for i in c]}
        out.append(m)
    return out
from serve.frontend import (CALL_END, CALL_START, THINK_END, MINIMAX_NS, ChatTemplate, Event, OutputParser,  # noqa: E402
                            CALL_MARK, CALL_MARK_END,
                            EFFORT_WORDS, QWEN4_EFFORT, QWEN_EFFORT, anthropic_to_messages, check_messages,
                            deepseek_effort_kwargs, deepseek_images,
                            effort_kwargs,
                            effort_level, effort_name, literal_tags, media_of, openai_to_messages,
                            INK_CALL, INK_END, INK_EOS, INK_MODEL, INK_OTHER_TEXT, INK_TEXT)
from serve.mcp import McpCancelled, hub_from_config  # noqa: E402
from serve.responses import (ResponseStore, input_items, input_page, normalize_request,  # noqa: E402
                             new_response, response_collect, response_events)
from serve.response_config import ENV_KEYS as RESPONSE_ENV_KEYS, limits_from_env  # noqa: E402
from serve.env_switches import SWITCHES as ENGINE_ENV_SWITCHES  # noqa: E402  (generated: the engines' SAGUARO_* reads)
from serve.response_jobs import BackgroundJobs, JobError  # noqa: E402
from serve.response_store import StoreBusy  # noqa: E402
from serve.update import RESTART_EXIT, Updater, engine_stale_note  # noqa: E402
import config_names  # noqa: E402  (tools/) the config name family: saguaro-<model>.json, the old maya- one found too
import config_values as CV  # noqa: E402  (tools/) where a config keeps its context, answers at once, cards and files
from serve import host_copies  # noqa: E402  (several engines of one model behind this server)
from serve import qfn_host  # noqa: E402  (a saguaro-qfn config over the model host)
from serve import model_host  # noqa: E402  (the generic model host's driver, wire 3)
import maya_quants  # noqa: E402  (tools/) the quants' names users see (the model first: "GLM-5.3 · Maya-S")
import settings_schema  # noqa: E402  (tools/) the user-settings schema and the old-form mapping (1.4 P6)
import turbo_registry  # noqa: E402  (tools/) the Turbo registry (PLAN-p6-turbo): the lossy modes, the model's
                      #  availability and level, the labels a Turbo reply carries (SPEC DET-6, D-034)
from saguaro_version import installed_version  # noqa: E402  the one place the VERSION line is read
from serve.vision.elastic import VisionLifecycle  # noqa: E402  (P11 server split: vision encoder lifecycle)
from serve.metrics import MetricsTracker, RATE_WINDOW_S  # noqa: E402  (P11 server split: metrics and rate tracking)

SAGUARO_VERSION = installed_version(ROOT)     # Saguaro's release: /health, the dashboard's About and the report print
                                              #  this; asked in saguaro_version.py, never a stale or upstream string
MAC_FREE_SETTLE_BYTES = 1 << 30    # macOS: the old engine's memory is back once free memory rises by less than this ...
MAC_FREE_POLL_S = 0.5              # ... between two reads this far apart


def mac_free_bytes() -> int | None:
    """What macOS could give a process now (vm_stat: free, inactive, purgeable and speculative pages), as maya-metal's
    free_memory() counts it; None when vm_stat can't say."""
    try:
        out = subprocess.run(["vm_stat"], capture_output=True, text=True, timeout=5).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    size = re.search(r"page size of (\d+) bytes", out)
    counts = [re.search(rf"^Pages {k}:\s+(\d+)", out, re.M) for k in ("free", "inactive", "purgeable", "speculative")]
    if not size or not all(counts):
        return None
    return sum(int(c.group(1)) for c in counts) * int(size.group(1))


def wait_gpu_release(pid: int, timeout: float = 60.0):
    """An engine that has ended still holds its GPU memory for a few seconds - the driver frees tens of GB of VRAM and
    its pinned RAM tier after the process is gone - and an engine started at once finds the cards full (the split
    search measures them before anything loads: the context reload's new engine got 0.09 GB and failed).  Waits until
    no GPU lists the process any more (NVML), or a few seconds where NVML can't say (AMD).  On a Mac no GPU lists it,
    but its unified memory comes back over seconds too, and maya-metal sizes its expert pool from what is free when it
    starts (a restart after a crash came back with a smaller pool, partly streaming from the SSD and MTP off): waits
    until free memory stops rising."""
    if sys.platform == "darwin":
        t0, prev = time.time(), mac_free_bytes()
        while prev is not None and time.time() - t0 < timeout:
            time.sleep(MAC_FREE_POLL_S)
            cur = mac_free_bytes()
            if cur is None or cur - prev < MAC_FREE_SETTLE_BYTES:
                break
            prev = cur
        return
    try:
        from serve.telemetry import gpu_pids
    except ImportError:
        gpu_pids = None
    t0 = time.time()
    while time.time() - t0 < timeout:
        pids = gpu_pids() if gpu_pids else None
        if pids is None:
            time.sleep(max(0.0, 5.0 - (time.time() - t0)))
            return
        if pid not in pids:
            if time.time() - t0 > 1:
                print(f"[saguaro] the GPUs freed the engine's memory in {time.time() - t0:.0f} s", flush=True)
            return
        time.sleep(0.5)
    print(f"[saguaro] the GPUs still list the old engine after {timeout:.0f} s; starting anyway", flush=True)


# the dashboard's Context size range (serve/models.py: the Models page's Engine settings offer the same one)
CONTEXT_MIN, CONTEXT_FALLBACK_MAX = models.CONTEXT_MIN, models.CONTEXT_FALLBACK_MAX
CONTEXT_TESTED, CONTEXT_TESTED_DEFAULT = models.CONTEXT_TESTED, models.CONTEXT_TESTED_DEFAULT
# the engine log's lines a report carries (saguaro.py's --report reads the same ones)
REPORT_LINES = re.compile(r"glm fast:|glm prefill: (?:CUDA|HIP)|glm split|glm stat|glm slots|glm vram|ds4 serve: prompt read|glm prefill: \d|"
                          r"^saguaro ling:|^ling (?:prompt|stat|split|vram|cal|numa|profile|env|draft)|"
                          r"ERR|error|"
                          r"failed|out of memory|WARNING", re.I)
IM_END = "<|im_end|>"
IMAGE_PAD = "<|image_pad|>"
VISION_START = "<|vision_start|>"
CTX_SLACK = 8               # `saguaro-glm --serve` rejects prompt + max_new + 8 > context: keep the same margin here
# POST /slots save|restore waits the engine this long for its FIFO to free (a request in flight finishes first, as
# everywhere else); past that the answer is a 503 the client may retry (Strata PR #9483's CONTROL_WAIT_S shape).
SLOT_FILE_WAIT_S = 30.0
# PLAN-context-panel-idle: the conversation-row states that are not what the engine holds now - a released row it
# parked or saved on disk and gave its K/V back (the panel counts neither in Used).  PLAN-context-panel-held: the
# rows carry an explicit `held` figure now, and these states are the fallback for rows built without it (an "idle"
# row without the figure reads as 1.3.6 did - not held).  "file_cache": a released row whose session file the OS
# page cache holds; "on_disk": a released row whose data sits on disk (the engine's own park is neither - the
# PARKED figures are the engine's)
NOT_HELD_NOW = ("idle", "on_disk", "file_cache")
# PLAN-ctx-bar-unbacked: the headroom the Monitor's context bar judges the configured context against - the same
# 4 GiB the engine keeps beside every host-RAM consumer (host_ram_plan.hpp's kReserveBytes, the headroom
# --resident-budget-gib defaults to)
CTX_UNBACKED_HEADROOM = 4 << 30
TEXT_FILE_MIN, TEXT_FILE_MAX = 512 * 1024, 16 * 1024 * 1024
# F2: after a start that failed (the card held by another program, a GPU that fell off the bus), no request tries to
# start the engine again for this long - it gets the 503 with the reason instead - and after it a request does.
START_RETRY_S = max(0.0, float(os.environ.get("SAGUARO_START_RETRY_S", "30") or 0))
# MEM-9 (the unloaded clause) / D-038: the reason a request's heartbeats carry while the model is unloaded and a
# foreign process holds the card - the request WAITS (it is never refused: ERR-8's gpu_busy is gone) and the load
# starts by itself when the memory frees.  No load is attempted while the foreign process holds it (the game wins).
CARD_IN_USE = "card in use by another program"
# The engine's `--plan --json` - the memory plan's need, what a load requires, measured against the card's free
# memory before any load (MEM-9).  A plan is a manifest read, so seconds bound it; a start that cannot get the
# answer in that time measures nothing and starts as today.
PLAN_NEED_QUERY_S = 30.0


def _plan_json(text: str):
    """The memory plan's JSON out of an engine's `--plan --json` answer: the whole stdout when it is one document,
    else the first line that decodes to a plan - a warning or a log line beside the answer does not hide it.  None
    when there is no plan in there."""
    try:
        whole = json.loads(text or "")
    except ValueError:
        whole = None
    if isinstance(whole, dict) and "devices" in whole:
        return whole
    for line in (text or "").splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            value = json.loads(line)
        except ValueError:
            continue
        if isinstance(value, dict) and "devices" in value:
            return value
    return None


def _plan_mib(value):
    """A plan figure as whole MiB (its `*_bytes` field, or a `*_mib` one the answer already carries), or None when
    it is not a number."""
    if value is None:
        return None
    try:
        return int(int(value) >> 20)
    except (TypeError, ValueError):
        return None


def text_file_limit(context: int) -> int:
    """The largest text file the chat page attaches (#635): the context holds at most this many bytes of text (about 4
    bytes a token), at least the 512 KB the page always took and at most 16 MB.  The page sends the file as text, so
    the real limit is the model's context; the page says so when a file is over it."""
    return max(TEXT_FILE_MIN, min(TEXT_FILE_MAX, int(context or 0) * 4))
RATE_SAMPLE_S = 1.0        # PLAN-f8: the live rates are per-second samples - the tokens actually finished in the
#  last second (read: booked by the drivers' hooks from the engine's RHB beats and PP lines; write: emitted), one
#  sample a second, 0 in a second in which nothing advanced; the peaks are the highest samples seen, ungated
RATE_MIN_SPAN_S = 0.25      # younger than this there is no rate yet: the mean so far, with the span floored here
# A request that waited this long in the FIFO gets a line in the server window when its turn comes: with nothing else
# logged, a queue that had stopped moving (and requests piling up behind it) was indistinguishable from a busy server.
QUEUE_LOG_S = 5.0
# A queued request's keep-alive while it waits for its first turn (#483): often enough for any stream-idle timeout,
# seldom enough to cost nothing (queue_ping_seconds: SAGUARO_QUEUE_PING_S sets another).
QUEUE_PING_S = 2.0
# The queue watchdog (Service.start_queue_watch): how often it looks, the age at which the first waiter means the
# queue has stopped moving, and how often it says so again while it stays that way.
QUEUE_TICK_S = 15.0
QUEUE_WEDGED_S = 120.0
QUEUE_WARN_S = 60.0
# The Monitor's Conversations rows (Service.convs): a request continues a conversation only when its prompt starts
# with exactly that conversation's LAST PROMPT (minus the open reply's generation tail) - the part a later turn
# re-sends byte-for-byte, just what the engine's own prefix reuse keys on (a finished assistant turn re-renders with
# small differences, so it is not part of the key).  An opening, or a first message, is no identity: the longest
# last-prompt a request starts with wins, none -> a new row.  The table keeps the recent CONV_MAX with an LRU.
CONV_MAX = 64
CONV_IDLE_S = 2 * 3600.0


# ------------------------------------------------------------------------------------------------ engines
class Engine(Protocol):
    max_context: int
    def generate(self, ids: list[int], max_new: int, sampling: dict, cancel: threading.Event) -> Iterator[int]: ...


class MockEngine:
    """Replays a scripted completion (text) as token ids, one per step, then the end-of-turn token.  Given a list of
    scripts, each request gets the next one and the last one repeats (a tool call, then the answer after it)."""

    def __init__(self, tokenizer, script: str | list[str], max_context: int = 32768, delay_s: float = 0.0,
                 tok_s: float | None = None):
        self.tok, self.max_context, self.delay = tokenizer, max_context, delay_s
        # tok_s: it writes at about that speed and reports its clock as the engine's DONE does (the Monitor's speeds;
        # `--engine mock` takes SAGUARO_MOCK_TOK_S)
        self.tok_s = tok_s
        end = tokenizer.encode(IM_END, parse_special=True)
        self.scripts = [tokenizer.encode(x, parse_special=True) + end for x in ([script] if isinstance(script, str)
                                                                                 else script)]
        self.script, self.turns, self._runs = self.scripts[0], 0, 0
        self.last_prompt: list[int] = []
        # it samples nothing, so every request's bias is as good as applied; and a scripted token is certain: logprob 0,
        # the only token its row has (logprobs)
        self.info = {"logit_bias": 1, "logprobs": TOP_LOGPROBS_MAX}

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self.last_prompt = list(ids)
        self.last_embeddings = embeddings
        if len(self.scripts) > 1:
            self.script = self.scripts[min(self.turns, len(self.scripts) - 1)]
            self.turns += 1
        n_top = logprobs_asked(sampling)
        t0, steps = time.time(), self.script[:max_new]
        self._runs += 1
        for i, t in enumerate(steps):
            if cancel.is_set():
                return
            if self.delay:
                time.sleep(self.delay)
            if self.tok_s:
                time.sleep((0.8 + 0.4 * ((t * 7919 + self._runs * 104729) % 101) / 100) / self.tok_s)   # (uneven)
                if i == len(steps) - 1:                 # (its DONE, before the last token: the server stops there)
                    self.last = {"generated": i + 1, "decode_ms": (time.time() - t0) * 1000,
                                 "prompt_ms": len(ids) * 0.5, "reused": 0}
            if n_top is not None:
                t = LpToken(t)
                t.lp = (0.0, [(int(t), 0.0)] if n_top > 0 else [])
            yield t


# R122: the queue priorities (a request's "priority" field, its X-Saguaro-Priority header, the config's
# "priority"): a person's question steps an agent's long answer aside at once and runs first.  Everything
# without one is normal, so an old client's order is exactly the plain FIFO it always was.
PRIORITY_HIGH, PRIORITY_NORMAL, PRIORITY_LOW = 2, 1, 0
PRIORITY_NAMES = {PRIORITY_HIGH: "high", PRIORITY_NORMAL: "normal", PRIORITY_LOW: "low"}


def priority_level(value, field="priority") -> int:
    """One of "high" / "normal" / "low" as its level, or a ValueError naming the field (a 400).  Exactly the
    three (Ken's ONE name): "background" and "idle" are refused like any other wrong value."""
    if isinstance(value, str) and value.strip().lower() in PRIORITY_NAMES.values():
        return {"high": PRIORITY_HIGH, "normal": PRIORITY_NORMAL, "low": PRIORITY_LOW}[
            value.strip().lower()]
    raise ValueError(f'{field}: "high", "normal" or "low"')


# P4 step 1: a model id may carry the queue level instead of the request body, for the agents that cannot set a
# request field (opencode's provider config, an OpenAI-compatible client pointed at a model id): "glm:high",
# "glm:normal", "glm:low" (case-insensitive).  A ":latest" tag is NOT this - the model matcher takes that off - so
# only a trailing priority word is read, and "glm:latest" / a bare id keep their name untouched.
_MODEL_PRIORITY_SUFFIX = {":high": PRIORITY_HIGH, ":normal": PRIORITY_NORMAL, ":low": PRIORITY_LOW}


def model_priority_suffix(name):
    """("<model>", level) when `name` ends with ":high" / ":normal" / ":low" (any case), the level the model id asks
    for; ("", level) if the id was only the suffix; (name, None) otherwise.  ":latest" is left for the matcher."""
    s = str(name or "")
    low = s.lower()
    for suf, lvl in _MODEL_PRIORITY_SUFFIX.items():
        if low.endswith(suf):
            return s[:len(s) - len(suf)], lvl
    return s, None


def apply_model_priority(req):
    """Take a "glm:high" / ":normal" / ":low" suffix off the request's model id: rewrite req["model"] to the bare
    name (so the loaded model still matches it) and stash req["_priority_model"], which Service.check_request reads
    under the body and the X-Saguaro-Priority header but above the key's and the config's default.  Idempotent (a
    model id already stripped keeps its level); returns the level it found, or None."""
    if not isinstance(req, dict):
        return None
    if req.get("_priority_model") is not None:
        return req["_priority_model"]
    base, lvl = model_priority_suffix(req.get("model"))
    if lvl is None:
        return None
    req["model"] = base
    req["_priority_model"] = lvl
    return lvl


_ENV_S: dict = {}      # name -> (the raw env string, what it parsed to): see _env_seconds


def _env_seconds(name: str, default: float) -> float:
    """A seconds setting from the environment, parsed only when its raw string changed - the queue checks read
    them under the FIFO's lock, once per waiter per grant check, and re-parsing there is pure noise. Unset,
    empty or unparseable: the default; nothing under these goes below 0."""
    raw = os.environ.get(name)
    hit = _ENV_S.get(name)
    if hit is not None and hit[0] == raw:
        return hit[1]
    try:
        value = max(0.0, float(raw))
    except (TypeError, ValueError):
        value = float(default)
    _ENV_S[name] = (raw, value)
    return value


def priority_age_seconds() -> float:
    """SAGUARO_PRIORITY_AGE_S (0 = off): a low waiter that has waited this many seconds counts as normal.
    Off by default (Ken's rule): a low request waits as long as a higher-priority one uses or waits for the
    model, however long - it is never dropped or errored for waiting, only by its client, a stop or a shutdown."""
    return _env_seconds("SAGUARO_PRIORITY_AGE_S", 0.0)


def priority_idle_seconds() -> float:
    """SAGUARO_PRIORITY_IDLE_S (5): the idle rule (R122) - a low request starts, or resumes after a pause, only
    when nothing normal or high runs or waits AND none finished in the last this many seconds (0 = no grace):
    a person's follow-up a few seconds after an answer finds the model where they left it."""
    return _env_seconds("SAGUARO_PRIORITY_IDLE_S", 5.0)   # (30 until 1.2.4, 5 through 1.2.5; P125j's 0 is reverted (round 4): a low read steps aside at its next LAYER only where the read is kept - a batch read is cut only where its leg keeps it (Service._sliced: keeps_stopped_read, and for --batch only with pauses_batch_read - the P125m layer pause on the old-school leg - or keeps_stopped_batch_read - G10's slot keep on the slot-admit leg; an engine saying neither word drops a cut read, so that read still runs on) and the engine arms the pause only where it captures it - so the grace is again what keeps a follow-up's wait short on an engine that cannot pause; set 0 by hand where the cut read works)


def priority_reads_on(env=None) -> bool:
    """SAGUARO_PRIORITY_READS (default OFF): priority-aware prompt reads in QFN.  While any high request is decoding
    or reading, a lower-priority prompt read runs only in the gaps - smaller chunks and a decode share that protects
    the high rows (include/saguaro_qfn/program/priority_reads.hpp::decide) - and is paused, keeping what it read, when a
    high request arrives; normal vs low keeps today's rule (a low read steps aside for a normal one).  Off by
    default the reads are scheduled exactly as before.  The engine reads the same name (serve passes it down); the
    flag is what makes the whole feature opt-in.  SHIP STATE (P4-wire): the flag now arms the serve-side read
    scheduling - serve/qfn_engine.py's read queue orders its waiters by the request's level (a high read goes
    first) and a lower read in flight gives way (BYIELD, keeping what it read) when a high request arrives for the
    lines, while a high read never gives way - and it is the gate for the model-id level suffix, the done: prio=
    tag, the /metrics totals.by_priority key and the per-priority INFO tally line, so with it off every one of
    those is exactly the base's.  Still owed to the card box (review F2's engine half): the live-loop call site in
    generate.cpp (decide()'s gap chunk / decode share / pause for reads running beside the decoding slots) and the
    BGEN per-request level it needs - the decision unit is CPU-tested, nothing in the engine calls it yet."""
    v = (os.environ if env is None else env).get("SAGUARO_PRIORITY_READS")
    return str(v or "").strip().lower() in ("1", "on", "true", "yes")


# P4 step 4: per-priority metrics, so the 8-agent test can split the night's tally (written / read tokens, tok/s,
# read time, queue waits) by queue level.  One bucket per level, read off its SUMS (tokens / seconds), never an
# average of per-request rates; exposed at GET /metrics as totals.by_priority and logged as a one-line INFO.
def prio_bucket() -> dict:
    """One level's running metrics: requests, its output tokens and decode time (-> decode tok/s), its prompt read
    and read time (-> read tok/s), and its queue waits."""
    return {"requests": 0, "output_tokens": 0, "decode_ms": 0.0,
            "read_tokens": 0, "read_ms": 0.0, "wait_ms": 0.0, "waits": 0}


def prio_note(b: dict, out_tokens, decode_ms, read_tokens, read_ms, wait_ms=None) -> None:
    """Book one finished request into its level's bucket `b`.  None figures count as zero; a None `wait_ms` is not a
    wait (not counted)."""
    b["requests"] += 1
    b["output_tokens"] += out_tokens or 0
    b["decode_ms"] += decode_ms or 0.0
    b["read_tokens"] += read_tokens or 0
    b["read_ms"] += read_ms or 0.0
    if wait_ms is not None:
        b["waits"] += 1
        b["wait_ms"] += wait_ms


def prio_rate(b: dict) -> dict:
    """The bucket with its tok/s added (None where there is no time to divide by)."""
    out = dict(b)
    out["decode_tok_s"] = round(b["output_tokens"] / (b["decode_ms"] / 1000.0), 1) if b["decode_ms"] > 0 else None
    out["read_tok_s"] = round(b["read_tokens"] / (b["read_ms"] / 1000.0), 1) if b["read_ms"] > 0 else None
    out["wait_ms_mean"] = round(b["wait_ms"] / b["waits"], 0) if b["waits"] else None
    return out


def queue_wait_ms(stat) -> "float | None":
    """The queue wait P4 step 4 books (review F1): from the request's ENTRY into the FIFO (`queued_at`) to the
    engine TAKING it (`started`, stamped where it left the queue) - the wait the 8-agent priority split needs.
    NOT `engine_t0`: that is the read LEG's start, set on the first read step and re-based on every resumed leg -
    booking against it measures the take-to-read-start time (~0 ms, None on engines without the read-start hook)
    and grows with the read's pauses, not with the queue."""
    if stat.started and stat.queued_at and stat.started > stat.queued_at:
        return (stat.started - stat.queued_at) * 1000.0
    return None


def prio_log(by: dict) -> str:
    """One INFO line splitting the running tally by priority, for the 8-agent test to read out of the log."""
    parts = []
    for name in ("high", "normal", "low"):
        r = prio_rate(by.get(name) or prio_bucket())
        parts.append(f"{name}: {r['requests']} req "
                     f"{('%.1f tok/s' % r['decode_tok_s']) if r['decode_tok_s'] is not None else '-'} dec "
                     f"{r['read_tokens']} read{(' in %.0f ms' % r['read_ms']) if r['read_ms'] else ''}"
                     f"{(' (wait %.0f ms mean)' % r['wait_ms_mean']) if r['wait_ms_mean'] else ''}")
    return "priority tally - " + "  |  ".join(parts)


class FairLock:
    """The service's FIFO: waiters get the engine in the order they asked (threading.Lock promises no order), and the
    holder can see that someone is waiting (`waiting()`, the fair slices).  acquire/release/with as threading.Lock.

    With an engine that runs several conversations at once (READY ... multi=<n>) it has n places: a request takes
    one (`units=1`), and what needs the engine to itself - a context reload, an update, an image encode on an engine
    without slot_admit / VLEND - takes them all (the default, and `with`).  Places go in arrival order: a waiter for all of them holds back the ones behind
    it, so it is not starved.

    Entries carry a priority (`enqueue(units, priority)`, `acquire(priority=...)`, high 2 / normal 1 / low 0,
    normal the default): the highest priority is granted first, FIFO inside one priority, and an all-places waiter
    holds back the ones behind it of its own or a lower priority - with equal priorities the order is the plain
    FIFO's, unchanged.  A low waiter older than SAGUARO_PRIORITY_AGE_S counts as normal (aging), and a low one
    starts or resumes only while the model is idle (SAGUARO_PRIORITY_IDLE_S, `_idle_wait`); `waiting(above=p)`
    counts the waiters that would step ahead of a runner at level p, and `step_aside(p)` is the runner's own
tick decision: a low one gives its place up whenever a normal or high one runs OR waits - even when a place
     is free - a normal one only for a waiting high one that does not fit (claim_yield's counting, and of several
     running normals it is the one that started last), a high never."""

    def __init__(self, capacity: int = 1):
        self._cv = threading.Condition(threading.Lock())
        self._queue: collections.deque = collections.deque()   # [token, units, asked at, queued again, priority]
        self.capacity = max(1, int(capacity))
        self._used = 0
        self._yields = 0                                       # runners that decided to give their place up (claim_yield)
        self._one = False                                      # one holder at a time, whatever the capacity (Turbo)
        self._held: list = []                                  # one entry per grant: (the priority it was taken at,
        #  the thread that took it) - the idle rule's "nothing normal or high runs", and the order the running
        #  requests started their turns in: of several running normals it is the one that started LAST that steps
        #  aside for a waiting high one (Ken's "then the normal one that started last", `_last_normal`), and the
        #  ident is how a runner names itself about that without a handle plumbed through _turn and _sliced - a
        #  request's whole run, FIFO turn included, lives on one thread
        self._last_finish = 0.0                                # when the last normal or high request ended (release
        #  with its priority): the idle rule's grace counts from here; 0: since before the process started

    def set_one(self, on: bool):
        """One holder at a time while on (places and their sizes stay the capacity's, so a flip mid-run is safe)."""
        with self._cv:
            self._one = bool(on)
            self._cv.notify_all()

    def _fits(self, k: int) -> bool:
        return self._used + k <= self.capacity and not (self._one and self._used > 0)

    def set_capacity(self, n: int):
        with self._cv:
            n = max(1, int(n))
            if n != self.capacity:
                print(f"[saguaro] the engine's places: {self.capacity} -> {n} ({self._used} in use)", flush=True)
            self.capacity = n
            # A place held for "all of them" was sized by the old capacity: a smaller engine cannot hold more than it
            # has, or the FIFO would stay jammed (waiting for a place that is never free) - the releases that follow
            # give their places back and are clamped in release().
            self._used = min(self._used, self.capacity)
            self._cv.notify_all()

    def _units(self, units):
        return self.capacity if units is None else max(1, min(int(units), self.capacity))

    def _eff(self, e) -> int:
        """What priority a waiter counts at now: with SAGUARO_PRIORITY_AGE_S > 0 a low one that has waited
        that long has aged into normal; 0 (the default) = no promotion by waiting (an entry from before the
        priorities is normal)."""
        p = e[4] if len(e) > 4 else PRIORITY_NORMAL
        age = priority_age_seconds()
        if p == PRIORITY_LOW and 0 < age <= time.monotonic() - e[2]:
            return PRIORITY_NORMAL
        return p

    def _first(self, me) -> bool:
        """Whether `me` is the head of the grant order (the highest priority first, FIFO inside one priority):
        nothing that counts waits ahead of it at its own level or above, and nothing above it waits behind it.
        Entries in the deque are in arrival order, so a plain FIFO (all one priority) means exactly what the
        head of the deque meant before."""
        p = self._eff(me)
        ahead = True
        for e in self._queue:
            if e is me:
                ahead = False
                continue
            q = self._eff(e)
            if q > p or (q == p and ahead):
                return False
        return True

    def acquire(self, blocking: bool = True, timeout: float = -1, units: int | None = None,
                priority: int | None = None, tag=None) -> bool:
        k = self._units(units)
        p = PRIORITY_NORMAL if priority is None else priority
        with self._cv:
            # the fast path only when nobody of an equal or higher priority waits: a new normal request may step
            # over a queued low one, but never over its own kind or above a high one; and a low one takes it only
            # while the model is idle (the idle rule, `_idle_wait`)
            if self._fits(k) and not any(self._eff(e) >= p for e in self._queue) and self._idle_wait(p) == 0.0:
                self._used += k
                self._held.append((p, threading.get_ident()))    # (running at p: the idle rule counts it, and
                return True                                      #  the start order names who steps aside first)
            if not blocking:
                return False
        me = self.enqueue(units, p, tag)
        if self.wait_turn(me, timeout):
            return True
        self.leave(me)
        return False

    def _idle_wait(self, p: int) -> float:
        """Seconds a request at level p still waits under the idle rule (R122) - 0: it may start or resume now.
        A LOW one runs only while the model is idle: nothing normal or high holds a place, and none of them
        finished in the last SAGUARO_PRIORITY_IDLE_S seconds (0 = no grace), so a person's follow-up a few
        seconds after an answer finds the model where they left it.  -1: a normal or high request has the
        engine - its release wakes the line.  Waiters are not looked at: the grant order already keeps a low
        one behind every normal or high one in line.  Called under the lock; `self._held` carries one (level,
        thread) entry per live grant, and a release naming no level is a context manager or a maintenance path -
        it holds every place, so nothing else can have a grant to lose."""
        if p > PRIORITY_LOW:
            return 0.0
        if any(lvl > PRIORITY_LOW for lvl, _ in self._held):
            return -1.0
        return max(0.0, priority_idle_seconds() - (time.monotonic() - self._last_finish))

    def enqueue(self, units: int | None = None, priority: int | None = None, tag=None) -> object:
        """A place in line (wait_turn waits for it, leave gives it up): a waiter that wakes up now and then (to send
        a heartbeat) keeps its place.  `tag` (task W3): whose place this is - a request hands in its own RequestStat
        and `regrade_queued` then finds this entry again, so a level set on its conversation moves the place it is
        already standing in; no tag (an encode, a reload, the context manager) and nothing can name it later."""
        me = [object(), self._units(units), time.monotonic(), False,     # (token, units, asked at: the queue watchdog's age, queued again by a fair slice)
              PRIORITY_NORMAL if priority is None else priority,         # (R122: its place in the grant order)
              tag]                                                       # (W3: whose place it is: regrade_queued)
        with self._cv:
            self._queue.append(me)
        return me

    def claim_yield(self, slice_s: float, above: int | None = None) -> bool:
        """The fair slices' decision, made one runner at a time: True when this runner should give its place up now,
        and then counted until it does (yield_place) or says it did not (unclaim_yield).  Without the count, every
        runner past its slice saw the same waiter and gave up its place for it: with 4 conversations running, one
        short request cut all 4, each to read all it had written again.  The waiters that count are the ones that
        asked for a place (a request that has not run yet), and those a slice put back in line once they have waited
        a slice themselves (long answers still take turns); what they need, less the places free and the runners
        already on their way out, is how many more runners give up a place.

        `above` (R122): a priority preemption counts only the waiters above that level - a runner is never cut for
        its own or a lower priority; with it left out (the fair slices) every waiter counts, as before."""
        now = time.monotonic()
        with self._cv:
            need = sum(min(e[1], self.capacity) for e in self._queue
                       if (above is None or self._eff(e) > above)
                       and (not (len(e) > 3 and e[3]) or now - e[2] >= slice_s))
            free = 0 if self._one and self._used > 0 else self.capacity - self._used
            if need - free - self._yields > 0:
                self._yields += 1
                return True
            return False

    def unclaim_yield(self):
        with self._cv:
            self._yields = max(0, self._yields - 1)

    def regrade_held(self, p: int):
        """(the runner's own thread, at a pause point - task f1) its running grant moves to level p: the
        conversation's own priority was set while this answer ran.  The (level, thread) pairs keep finding
        this request's entry: the `yield_place` that follows releases it at p, and the idle rule and
        `_last_normal` count the level the answer really runs at from here.  A GRANT is only ever moved by the
        thread that holds it; a PLACE IN LINE is another matter - `regrade_queued` moves one from the control's
        thread, which is what makes a queued turn move up or down the queue the moment its conversation's level
        is set (an entry with no tag - an encode, a reload - keeps the claim it made)."""
        tid = threading.get_ident()
        with self._cv:
            for i in range(len(self._held) - 1, -1, -1):
                if self._held[i][1] == tid:                 # (this thread's grant, newest first, as in _unhold)
                    if self._held[i][0] != p:
                        self._held[i] = (p, tid)
                        self._cv.notify_all()               # (what runs changed: the idle rule and the
                    break                                   #  stepping-aside decisions around it deserve a look)

    def regrade_queued(self, tag, p: int) -> bool:
        """(task W3, from the control's thread) every place in line that carries `tag` moves to level p: the
        conversation's own priority was set while its request WAITED, and a place in line is exactly what the
        control is for - the grant order is recomputed from the entries' levels (`_first`, `waiting(above=)`,
        `_idle_wait`), so moving this one moves the request in the queue at once: a turn raised to high is
        granted before the normals that arrived before it and now steps them aside when it runs, and one pushed
        to low waits behind them and out of the idle rule's grace.  A runner's own thread never has to agree:
        the entry is only a place in line, and the grant it wins is taken at p under this same lock.  An entry
        already granted is not here - that move is the runner's (`regrade_held`), at its next pause point.
        True when something moved: the caller moves the request's `fifo_prio` with it, so the release of the
        grant this entry wins names the level that grant was taken at."""
        if tag is None:
            return False
        moved = False
        with self._cv:
            for e in self._queue:
                if len(e) > 5 and e[5] is tag and e[4] != p:
                    e[4] = p
                    moved = True
            if moved:
                # (the grant order changed, and so did what runs: the idle rule and every runner's step-aside
                #  decision around it deserve a look, and a waiter raised out of the grace must be re-looked-at)
                self._cv.notify_all()
        return moved

    def _unhold(self, p):
        """Giving one `_held` entry back (called under the lock): THIS thread's grant first - the (level, thread)
        pairs make the giver's own findable - at level p, or at any level when p is None; failing that any entry
        at p (a place taken on one thread and given back on another: the old behaviour the odd maintenance path
        needs); and with no level named and nothing of this thread's held, the newest, which is what a release
        without a level always popped."""
        tid = threading.get_ident()
        for i in range(len(self._held) - 1, -1, -1):
            lvl, th = self._held[i]
            if th == tid and (p is None or lvl == p):
                return self._held.pop(i)
        if p is not None:
            for i in range(len(self._held) - 1, -1, -1):
                if self._held[i][0] == p:
                    return self._held.pop(i)
            return None
        return self._held.pop() if self._held else None

    def _last_normal(self):
        """The thread that took its turn last among the running NORMAL grants - `_held` is appended in grant
        order, so the newest NORMAL entry names the one that started last (Ken's "then the normal one that
        started last" steps aside for a waiting high one); None with no normal running. Called under the lock."""
        for lvl, _tid in reversed(self._held):
            if lvl == PRIORITY_NORMAL:
                return _tid
        return None

    def step_aside(self, p: int, slice_s: float = 0.0) -> bool:
        """The runner's preemption decision on its token tick (R122, Ken's "who steps aside, exactly"): True when
        a runner at level p gives its place up now.  A LOW one does so whenever ANY normal or high request runs
        or waits - even when a place is free: low is "only while idle", and with parallel > 1 it would otherwise
        keep the card's speed from the people using it (every low runner steps aside on its own, all of them,
        while a person is around).  A NORMAL one only for a waiting HIGH one that does
        fit - `claim_yield`'s counting cuts just as many runners as that waiter needs, and a free place is its
        place, not a reason to cut anybody; when more than one normal runs, the one that STEPS ASIDE is the one
        that started its turn LAST (Ken's choice of victim, `_last_normal`) - an earlier one keeps its place and
        an earlier runner's tick simply does not claim.  A HIGH one never.  A True claims the decision like
        `claim_yield` does: the runner then either gives its place up (`yield_place`) or says it did not
        (`unclaim_yield`); the low one's claim needs no need/free arithmetic - it gives its place up beside a
        running person, where nobody is waiting at all."""
        if p >= PRIORITY_HIGH:
            return False
        if p == PRIORITY_LOW:
            with self._cv:
                if not (self._idle_wait(PRIORITY_LOW) != 0.0        # a normal or high holds a place, or the grace
                        or any(self._eff(e) > PRIORITY_LOW for e in self._queue)):   # (aged ones count)
                    return False
                self._yields += 1                               # (counted, as a fair slice's claim is: the place
                return True                                     #  is on its way out - nobody else must give one)
        with self._cv:
            if self._last_normal() != threading.get_ident():
                return False                        # (a normal that started earlier: not this one's place to give)
        return self.waiting(above=p) > 0 and self.claim_yield(slice_s, above=p)

    def highest_active(self):
        """The highest priority running or waiting (waiters aged), None with nothing at all: whose name a
        stepping-aside line logs - a low answer cut while a normal one runs has no WAITER to name."""
        with self._cv:
            levels = [lvl for lvl, _ in self._held] + [self._eff(e) for e in self._queue]
        return max(levels, default=None)

    def yield_place(self, units: int | None = 1, priority: int | None = None, tag=None) -> object:
        """A runner's place given up, and a place in line behind whoever waits now, in one step (the claim ends with it:
        the free place is counted from here).  It keeps its priority (R122): the resumed request waits with the same
        claim it had before it gave way, so a high-priority answer cut for a person's question does not land behind
        the agents' low queue.  `tag` (W3): the new place in line carries it too - an answer that gave its place up
        and is standing in line again IS a waiting request, and a level set on its conversation while it waits
        moves this entry just like the one it stood in before its first turn."""
        k = self._units(units)
        p = PRIORITY_NORMAL if priority is None else priority
        me = [object(), k, time.monotonic(), True, p, tag]
        with self._cv:
            self._queue.append(me)
            self._used -= min(k, self._used)
            self._unhold(p)                               # (waiting in line again, not running: the idle rule -
            self._yields = max(0, self._yields - 1)       #  and its OWN grant entry goes: the pairs are the key)
            self._cv.notify_all()
        return me

    def wait_turn(self, me, timeout: float = -1) -> bool:
        """Wait until `me` is first in line and its places are free, then hold them (True); False after `timeout`,
        still in line - and False at once when `me` was given up (leave) or is no longer in the line: a wedged FIFO
        (waiting for a place that never comes free) is what a queue that stops moving was.  A low entry (R122)
        also waits out the idle rule (`_idle_wait`): the sleep is capped by what is left of its grace, since
        only time clears that part."""
        with self._cv:
            end = None if timeout is None or timeout < 0 else time.monotonic() + timeout
            while True:
                if me not in self._queue:
                    return False
                p = me[4] if len(me) > 4 else PRIORITY_NORMAL
                #  (its OWN level, not `_eff`: with SAGUARO_PRIORITY_AGE_S > 0 a low waiter that has aged into
                #  normal grants in normal order and cuts runners like a normal one (_eff is what _first and
                #  waiting count with), but it still waits out the idle grace - the grace is the model's rest
                #  after a person, not a queue position - and the grant is recorded at the raw level, which is
                #  what the request's release(priority=) hands back to _held)
                grace = self._idle_wait(p)
                if grace == 0.0 and self._first(me) and self._fits(min(me[1], self.capacity)):
                    self._queue.remove(me)
                    me[1] = min(me[1], self.capacity)
                    self._used += me[1]
                    self._held.append((p, threading.get_ident()))   # (running at p: the idle rule counts it, and
                    self._cv.notify_all()                   #  the start order names who steps aside first)
                    return True
                left = None if end is None else end - time.monotonic()
                if left is not None and left <= 0:
                    return False
                if grace > 0:                               # grace left: sleep no longer than that, then look again
                    left = grace if left is None else min(left, grace)
                self._cv.wait(left)

    def leave(self, me):
        with self._cv:
            if me in self._queue:
                self._queue.remove(me)
                self._cv.notify_all()                   # the next one may now be first in line

    def release(self, units: int | None = None, priority: int | None = None):
        """Giving a place back.  `priority` (R122): the level the place was taken at - the request path passes it,
        and a normal or high request that ends here starts the idle rule's grace (`_idle_wait`); a release
        without it (an encode, a reload, the context manager) is no request that finished and starts none."""
        k = self._units(units)
        with self._cv:
            if self._used < k:
                # A capacity that shrank under a "all places" holder (the engine restarted with fewer conversations)
                # gives back what it has: raising here would leave the place held for ever - and the next release
                # would too, with every request behind it waiting for a place that never comes.
                print(f"[saguaro] a place was given back that is not held ({k} of {self._used} in use, capacity "
                      f"{self.capacity}): the engine's conversations changed while it ran", flush=True)
                k = self._used
            self._used -= k
            if priority is None:
                if self._held:                            # (no level given: this thread's own newest grant - and
                    self._unhold(None)                    #  the newest at all when it holds none of them here,
            else:                                         #  the release-without-a-level of before)
                self._unhold(priority)                    # (this thread's own at that level first: the pairs make
                #  the giver's entry findable; a level with no entry at all leaves _held alone, as before)
            if priority is not None and priority > PRIORITY_LOW:
                self._last_finish = time.monotonic()      # (a person's answer finished: the low grace starts)
            self._cv.notify_all()

    def locked(self) -> bool:
        return self._used > 0

    def waiting(self, above: int | None = None) -> int:
        """The waiters in line; with `above` (R122), only those of a HIGHER priority than that level - a runner asks
        this before it even looks at giving its place up.  Under the lock like every other view of the line (the
        values are advisory either way: `claim_yield` re-decides under the lock; this just reads the deque as the
        thread that appends or removes an entry left it)."""
        with self._cv:
            if above is None:
                return len(self._queue)
            return sum(1 for e in self._queue if self._eff(e) > above)

    def highest_waiting(self):
        """The highest priority waiting (aged), None with an empty line: whose name a preemption logs."""
        with self._cv:
            return max((self._eff(e) for e in self._queue), default=None)

    def all_low_waiting(self) -> bool:
        """True when the line holds waiters and every one of them is a low request (R122, the queue watchdog):
        a low request waiting a long time behind the people is Ken's rule (no promotion by waiting), not a
        wedged FIFO - the WARNING would fire on ordinary busy evenings.  With an age setting on an aged low
        waiter counts as normal, and the line is worth printing again."""
        with self._cv:
            return bool(self._queue) and all(self._eff(e) == PRIORITY_LOW for e in self._queue)

    def oldest_wait(self) -> float:
        """Seconds the request first in line has been waiting (0 when nobody waits): 0 while it is being served."""
        with self._cv:
            if not self._queue:
                return 0.0
            asked = self._queue[0][2] if len(self._queue[0]) > 2 else None
            return time.monotonic() - asked if isinstance(asked, float) else 0.0

    def held_by(self) -> str:
        """What has the engine (for a line when the queue stops moving): the places in use of its capacity."""
        with self._cv:
            return f"{self._used} of {self.capacity} place(s) in use"

    def __enter__(self):
        self.acquire()
        return self

    def __exit__(self, *exc):
        self.release()


def queue_ping_seconds() -> float:
    """SAGUARO_QUEUE_PING_S: how often a request waiting for its first turn sends a keep-alive (QUEUE_PING_S)."""
    try:
        return max(0.01, float(os.environ.get("SAGUARO_QUEUE_PING_S", "") or QUEUE_PING_S))
    except ValueError:
        return QUEUE_PING_S


def wait_event_seconds() -> float:
    """SAGUARO_WAIT_EVENT_S (10): R122's beat, at SCHED-11a's 10 s (ref/SPEC-saguaro.md, DECIDED Ken 12-15): a
    stream whose request was queued at least once, or paused for a higher priority (Ken's trigger: wait_events'
    `waited` gate), keeps its ": keep-alive" comments, and once this long goes by without a real event one empty
    event goes out too (an empty chat.completion.chunk, an Anthropic ping, a response.in_progress): clients that
    count only events stay.  A non-streaming request's space beat (SCHED-11a: one space byte every 10 s while it
    waits) is this same beat.  Never text in the answer; a request that never waited sends nothing extra, however
    long it takes."""
    try:
        return max(0.01, float(os.environ.get("SAGUARO_WAIT_EVENT_S", "") or 10))
    except ValueError:
        return 10.0


def wait_space_seconds() -> float:
    """SAGUARO_WAIT_SPACE_S (10): SCHED-11a (ref/SPEC-saguaro.md, DECIDED Ken 12-15) - a non-streaming request that
    has waited this long (or was paused once by a higher priority) gets its 200 and headers early, and a space every
    SAGUARO_WAIT_EVENT_S until the JSON: spaces before a JSON body are valid, and an error after the headers cannot
    change the status any more - it rides in the body as the ERR envelope (serve/errors.py; the log says so once)."""
    try:
        return max(0.01, float(os.environ.get("SAGUARO_WAIT_SPACE_S", "") or 10))
    except ValueError:
        return 10.0


def wait_events(items, empty, waited=None):
    """R122: a stream's keep-alive comments (the None items) stay as they are; once SAGUARO_WAIT_EVENT_S goes by
    without a real event, one empty event follows them - `empty()` builds it, and the answer text is never touched.
    `waited` (Ken's decision on the trigger): a callable saying whether THIS request is one that waits - queued at
    least once, or paused; while it says no, the None items stay plain comments and the stream is framed exactly as
    before R122, a long prompt read (whose PP ticks are None items too) included. `waited=None`: every gap counts,
    as the queued case does anyway. Closing this closes what it wraps."""
    last, every = time.monotonic(), wait_event_seconds()
    try:
        for c in items:
            if c is None:
                yield None
                if (waited is None or waited()) and time.monotonic() - last >= every:
                    yield empty()
                    last = time.monotonic()
            else:
                last = time.monotonic()
                yield c
    finally:
        close = getattr(items, "close", None)
        if close is not None:
            close()


def fair_slice_seconds() -> float:
    """SAGUARO_FAIR_SLICE_S: a request that has been answering this long while others wait gives the engine to the next
    one and queues again behind them (0, the default: it keeps the engine to the end, as before)."""
    try:
        return max(0.0, float(os.environ.get("SAGUARO_FAIR_SLICE_S", "0") or 0))
    except ValueError:
        return 0.0


def fair_read_seconds() -> float:
    """SAGUARO_FAIR_READ_S: a prompt read this long while another request waits behind it (sent to the engine, nothing
    heard from it yet) pauses at the engine's next chunk - the engine keeps what it read - and goes on with the rest
    once that request has started (0, the default: a prompt is read to the end).  The design is upstream PR #144's."""
    try:
        return max(0.0, float(os.environ.get("SAGUARO_FAIR_READ_S", "0") or 0))
    except ValueError:
        return 0.0


def fair_read_yield_seconds() -> float:
    """SAGUARO_FAIR_READ_YIELD_S: how long a paused prompt holds back at most for the requests it paused for (30)."""
    try:
        return max(0.0, float(os.environ.get("SAGUARO_FAIR_READ_YIELD_S", "30") or 0))
    except ValueError:
        return 30.0


class EngineDied(RuntimeError):
    """The engine process ended in the middle of a request (issue #27: on Linux, the out-of-memory killer)."""


class EngineStopped(EngineDied):
    """The server itself ended the engine - it is shutting down (SIGTERM from llama-swap or systemd, Ctrl+C), starting
    again (a model switch, a new port), or the model was unloaded: a request it cut, or one still waiting, gets a 503
    that says so, never the crash words (exit code, the out-of-memory hint) of an engine that died."""


class EngineFault(EngineDied):
    """The engine ended an answer itself because of an error - a GPU's fault, a failed decode step, numbers gone
    non-finite - with nothing asking it to stop (#827: the server called that "length", as if max_tokens had been
    reached).  Nothing catches it by name: it is caught as an EngineDied, so the request ends as an error with no
    finish reason, and the engine ends after it (its END line) - the next request starts a fresh one.
    engine_fault and restarts mark the kind for a reader that wants it; nothing here reads them."""
    engine_fault = True                                  # (tells it from other failures)

    def __init__(self, message: str, restarts: bool = False):
        super().__init__(message)
        self.restarts = restarts
        self.partial_text, self.partial_reasoning = "", ""


class EngineStartFailed(RuntimeError):
    """The engine process died before it said READY (P125m phase 2): the crash page shows its exit code and its
    last engine-log lines, so it carries them (`exit_code`, from the process; `lines`, the engine's own ~20 lines
    from the log).  exit_code is None only when the process would not report one (it never started)."""

    def __init__(self, message: str, exit_code=None, lines=None):
        super().__init__(message)
        self.exit_code = exit_code
        self.lines = list(lines or [])


class CardInUse(RuntimeError):
    """MEM-9 (the unloaded clause) / D-038: the model is unloaded and the card's free memory is below the load's
    plan need - another program holds it (the game wins).  No load is attempted while it holds: a request WAITS
    (heartbeats carrying the reason, Service._ensure_engine) and the load starts by itself when the memory frees.
    On a path that cannot wait (image preparation, a load on request) it is the 503 with the reason."""


class WaitExpired(RuntimeError):
    """ERR-10 / SCHED-11: the request's own deadline for waiting ran out (X-Saguaro-Max-Wait / max_wait_s) - it
    was only waiting (the FIFO, the engine, the card another program holds); nothing failed.  A 503 the client may
    retry, the error's code saying wait_expired.  Only ever from a deadline the client set: the server has no
    default one (D-009)."""
    code = "wait_expired"


class LendTimeout(ValueError):
    """A VLEND / VRECLAIM got no answer within its wait (PLAN-vision-fast-start review 4): the engine was busy reading
    its prompt and did not reach a settle.  Distinct from an ERR refusal (the engine alive and saying "no room"): on a
    timeout _vision_up waits once more, and a lending engine is not started without room.  (A refusal stays a ValueError.)"""


class ContextOverflow(ValueError):
    """A request too long for the context (rejected, never truncated): a 400 with OpenAI's error code and wording -
    "maximum context length is N tokens" - which OpenAI-compatible clients (opencode, pi-ai, OpenClaw) recognise as a
    context overflow and answer by compacting the conversation (#432)."""
    code = "context_length_exceeded"


class ConfigInvalid(RuntimeError):
    """The config's "settings" block failed validation (ERR-12 config_invalid, CFG-1): the load stops before the
    engine spawns - no engine process is started - and the message (every problem's key, rule and message) shows
    where a failed load shows today: the standing failed page, the log's "the model failed to load" line and
    /health's {"status": "failed", "error": ...}.  No new Monitor row.  tools/settings_schema.py is the report;
    this is the stop (P3 item 1's wiring, qfn_settings_args)."""


# Error bodies are built in one place now: serve/errors.py (the closed set of kinds, the one envelope with the
# stable saguaro_code, the HTTP status per kind) - the old error_body() is errors.from_exception().  tools/lint/
# err_lint.py fails on an error body built outside serve/errors.py.

_MEMORY_REFUSAL = None


def _memory_refusal(e: BaseException) -> bool:
    """D-053 (Ken 12-18) / D-038 / MEM-9: is this the engine's LAST RESORT memory refusal - the one the driver's
    _leave_slot bound raises when nothing could make the request viable (the engine's give-way exhausted, the only
    other outcome an OOM kill)?  The driver's classes (serve/qfn_engine.py - hand-edited source, so imported lazily
    and cached: EngineOutOfRam is an EngineOutOfVram); they are raised nowhere else (serve/test_delete_qe_refusals.py
    pins that).  Even the last resort is never the request's fault to answer as a 4xx: the engine goes on and the
    answer is the retryable ERR-7 503 with the numbers and the way out (tools/lint/err_lint.py pins this: the classes
    stay off the client-error side of serve/)."""
    global _MEMORY_REFUSAL
    if _MEMORY_REFUSAL is None:
        from serve import qfn_engine as QE
        _MEMORY_REFUSAL = QE.EngineOutOfVram
    return isinstance(e, _MEMORY_REFUSAL)


def _job_error_kind(status: int):
    """The closed set's kind for a JobError / StoreBusy answered at this HTTP status (the branch review's F2):
    409 is an admin action against a busy state (ERR-6); 400 / 410 / 413 are the request's own - a parameter out
    of range, an expired event cursor, an oversized body or event - so ERR-2 with the site's own status (errors.py
    bends statuses for exactly these, as it does for the 413 body limit and the 415 content type); every other
    status (429 queue / reader capacity, 503 the manager is stopping, a StoreBusy with no status) is the server
    not answerable right now - the retryable ERR-7, whose Retry-After says when.  A permanent 4xx never rides a
    kind that tells the client to retry in 5 s."""
    if status == 409:
        return errors.CONFLICT
    if status in (400, 410, 413):
        return errors.INVALID_REQUEST
    return errors.MODEL_LOADING


def slot_filename_problem(name) -> str | None:
    """POST /slots save|restore's "filename" (llama-server's): a plain file name inside the save folder - the server
    joins it to --slot-save-path itself, so a path, a ".." or a control character is refused here, not sent to the
    engine.  At most 255 UTF-8 bytes: a file name's limit is in bytes, not characters (surrogatepass: JSON can carry
    a lone surrogate, which encode() would raise on).  None when the name is one."""
    if not isinstance(name, str) or not name.strip():
        return 'the request must name the file ("filename": NAME inside the save folder)'
    if len(name.encode("utf-8", "surrogatepass")) > 255 or any(ord(c) < 32 for c in name):
        return "an invalid file name"
    if name in (".", "..") or "/" in name or "\\" in name or os.path.isabs(name):
        return "the file name must be a plain name inside the save folder (no path, no \"..\")"
    return None


# saguaro-ik2's ERR after which it ends (a GPU failure in a request: cu_fail), so the server starts a fresh one
ENGINE_ENDS_AFTER_ERR = "the engine starts again for the next request"
# the engine's ERR when a route met a NaN or an infinity (Glm5Model::route_ok): it has dropped that conversation's state
NONFINITE = "non-finite"

# what Service._sliced yields when the loop guard ends an answer (a loop that came back): run() ends it, "stop"
LOOP_STOP = object()
SEGMENT = object()          # separates one engine call's tokens from the next's in segments() (run's drain)
# ... and the answer it gets when that happens before any answer text (never a silent end after the thinking)
LOOP_STOP_NOTE = "(The answer was stopped: the model kept repeating itself.)"
# a request's max_tokens lowers the thinking budget only at or below this (Service.run)
THINK_TINY_LIMIT = 1024
# A reasoning block that reaches the thinking budget is closed at the end of its sentence or line, not mid-sentence
# (#613: an agent's turn closed in the middle of a formula, and the answer after it was garbled): Service._sliced
# closes it at the first boundary past the budget, and the engine's own close (its think_budget) only comes this many
# tokens later, for reasoning with no boundary at all - at most half the room the request's max_tokens leaves after
# the budget, so the answer keeps the rest.
THINK_GRACE = 512
# A model that writes the server's own markers inside its thinking (it quotes them while it works on them) ends the
# engine there: the engine stops at its end-of-sequence token, the server at its stop markers - and the agent dies
# mid-thinking.  Inside the thinking such a marker is the model's text, not the turn's end: the server skips it, and
# at the engine's own EOS token it goes on from the quote with this note as the server's (Service.run), at most
# THINK_RESTARTS times.  The answer's own markers still end the turn, in the answer.
THINK_RESTARTS = 2


def late_close_on() -> bool:
    """#1286 (SAGUARO_LATE_CLOSE, on by default): after a thinking budget's close, GLM's own second </think> in the
    answer ends the thinking there (OutputParser.late_close; a whole Chat Completions reply moves the text before it
    to reasoning_content)."""
    return os.environ.get("SAGUARO_LATE_CLOSE", "1") != "0"


THINK_NOTE = ("[The server's note, not the user: your thinking was cut off there - an end-of-turn marker written "
              "inside the thinking is a quote, not the turn's end. Do not stop: go on with the thinking, right where "
              "it stopped.]")
# Inkling 2, thinking off, a picture in the request (Service.prepare): the prompt opens the model's own thinking
# segment, and run() leaves that reasoning out of the answer.  This is that prompt's end - and run()'s sign for it.
IK2_HIDDEN_THINK = "<|message_model|><|content_thinking|>"
# Inkling 2, thinking off, text (Service.prepare): the prompt opens the answer's text segment.  The model may still
# write a note of its reasoning there and answer in a second message: run() reads that note as the reasoning
# (OutputParser's inkling_note, InklingRewriter's `note`).
IK2_TEXT_PREFILL = "<|message_model|><|content_text|>"


def without_reasoning(answer):
    """Service.run's events without the reasoning's (Inkling 2's hidden thinking); closed with it."""
    try:
        for item in answer:
            if not (isinstance(item, tuple) and item[0] == "event" and getattr(item[1], "kind", None) == "reasoning"):
                yield item
    finally:
        answer.close()


# DeepSeek can close its thinking early, go on thinking in the answer and close a second time before the real answer
# (#1392).  The end-of-thinking token's text is dropped (no literal tag in the answer), so the server itself moves what
# came between the two closes into the reasoning: after a close, the answer's first text is held back - up to
# THINK_RECLOSE_HOLD characters, a tool call, or a new thinking - and a second close turns what was held into reasoning.
# Text beyond the hold has gone out already and stays the answer's.  The tokens are the same; only their label moves.
# SAGUARO_THINK_RECLOSE_HOLD=0: no hold (as before).
THINK_RECLOSE_HOLD = max(0, int(os.environ.get("SAGUARO_THINK_RECLOSE_HOLD") or 400))
THINK_CLOSED = "think_closed"       # _answer's own item: (THINK_CLOSED, tokens so far); never leaves run()


def reclose_as_reasoning(answer, limit: int | None = None):
    """Service.run's items with DeepSeek's second end-of-thinking handled (see THINK_RECLOSE_HOLD); closed with it."""
    limit = THINK_RECLOSE_HOLD if limit is None else limit
    state, held, size, at, moved = "idle", [], 0, 0, 0     # idle -> hold (after a close) -> spent (the hold overflowed)

    def out():
        nonlocal held, size
        evs, held, size = held, [], 0
        return [("event", ev) for ev in evs]
    try:
        for item in answer:
            kind, value = item if isinstance(item, tuple) and len(item) == 2 else (None, None)
            if kind == THINK_CLOSED:
                if limit <= 0:
                    continue
                if state == "hold" and held:
                    # closed again with nothing but text since the last close: that text was thinking
                    print(f"[saguaro] thinking closed a second time after {value - at} tokens: they go to the "
                          "reasoning", flush=True)
                    for ev in held:
                        yield "event", dataclasses.replace(ev, kind="reasoning")
                    moved += value - at
                    held, size = [], 0
                elif state == "spent":
                    print("[saguaro] thinking closed a second time after more text than is held back: that text stays "
                          "the answer's", flush=True)
                    continue
                state, at = "hold", value
                continue
            if state == "hold" and kind == "event" and value.kind == "content":
                held.append(value)
                size += len(value.text or "")
                if size > limit:
                    yield from out()
                    state = "spent"
                continue
            if kind == "event" and value.kind != "content":
                if state == "hold" and (held or value.kind != "reasoning"):
                    yield from out()                       # (a call, or a new thinking: what was held is the answer)
                    state = "idle"
                elif state == "spent" and value.kind == "reasoning":
                    state = "idle"
            elif kind == "done":
                yield from out()
                if moved and isinstance(value, dict) and value.get("reasoning_tokens") is not None:
                    value = {**value, "reasoning_tokens": min(value["reasoning_tokens"] + moved,
                                                              value.get("completion_tokens") or 0)}
                item = (kind, value)
            yield item
        yield from out()
    finally:
        answer.close()


# A model whose thinking ends the turn even after the restarts above leaves nothing for the answer; the turn goes out
# with a reasoning block and no content at all, which an agent client retries as an empty answer.  As the loop guard
# does (LOOP_STOP_NOTE), the turn says so in one line instead of ending empty.
THINK_STOP_NOTE = "(The answer was stopped: the model's thinking ended the turn without an answer.)"
_THINK_BOUNDARY = re.compile(r"(?:\n|(?<![\d.])[.!?][\"')\]]*|[。！？])[ \t]*$")


_WEAK_BOUNDARY = re.compile(r"[.!?][\"')\]]*[ \t]*")


def think_stop_tables(tok) -> str:
    """The engine's soft close (#746): the ids that end a sentence or line, as GEN keys - `think_stop` (the token's own
    text ends one), `think_weak` (a bare . ! ? : one only when the token before does not end in a digit or a dot) and
    `think_dig` (the tokens that end in a digit or a dot).  "" for a tokenizer with no token list."""
    n = len(getattr(tok, "tokens", None) or ())
    if not n:
        return ""
    stop, weak, dig = [], [], []
    for t in range(n):
        try:
            text = tok.decode([t])
        except Exception:
            continue
        if not text:
            continue
        if text[-1].isdigit() or text[-1] == ".":
            dig.append(t)
        if _WEAK_BOUNDARY.fullmatch(text):
            weak.append(t)
        elif think_boundary(text):
            stop.append(t)
    j = lambda v: ",".join(map(str, v))
    return f" think_stop={j(stop)} think_weak={j(weak)} think_dig={j(dig)}" if stop or weak else ""


def think_boundary(text: str) -> bool:
    """The reasoning so far (its last characters will do) ends a line or a sentence: a newline, or . ! ? after
    something other than a digit or another dot (not "3." of "3.0", not "..."), closing quotes or brackets allowed
    after it."""
    return bool(_THINK_BOUNDARY.search(text))

# ---- log-probabilities (OpenAI's `logprobs` / `top_logprobs`; the engines' GEN logprobs=<n> and LP lines, and
# the model host's blp frames).  The definitions live in serve/logprobs.py (host-logprobs-142: the engines'
# drivers import them from there); re-exported here, as serve/test_logprobs.py and the QFN path's have always
# imported them from serve.server.
from serve.logprobs import (LOGPROB_FLOOR, LpToken, TOP_LOGPROBS_MAX,  # noqa: E402
                            logprobs_asked, logprobs_of, lp_attach, parse_lp)


def ik2_decode_stats(line: str) -> dict | None:
    """saguaro-ik2's "decode stats: N tokens, H expert hits, M misses (..)" (SAGUARO_IK2_STATS=1, before its DONE) as
    DONE's hit fields: the experts the answer's tokens found in VRAM, of those they asked for."""
    m = re.match(r"decode stats: \d+ tokens, (\d+) expert hits, (\d+) misses", line)
    return {"hits": int(m.group(1)), "lookups": int(m.group(1)) + int(m.group(2))} if m else None


def ik2_log_facts(text: str, ctx: int) -> dict:
    """What saguaro-ik2's start lines (its log) say of where the model went, under the names the other engines' INFO
    lines give them (the Monitor's facts): the routed experts, the VRAM cache's slots over its GPUs and its size, the
    experts kept in pinned host memory, the K / V cache's size at this context."""
    out: dict = {}
    m = re.search(r"saguaro ik2: (\d+) layers.*?, (\d+) experts \(", text)
    experts = int(m.group(1)) * int(m.group(2)) if m else 0
    pools = {int(g): (int(n), float(gib)) for g, n, gib in
             re.findall(r"expert cache, GPU (\d+): (\d+) slots across \d+ pools? \(([\d.]+) GiB\)", text)}
    if experts:
        out["experts"] = experts
        if pools:
            out["expert_slots"] = min(experts, sum(n for n, _ in pools.values()))
            out["cache_gb"] = round(sum(g for _, g in pools.values()), 2)
    m = re.search(r"experts in pinned .*?memory: ([\d.]+) GiB", text)
    if m and experts:
        out["ram_slots"], out["ram_gb"] = experts, float(m.group(1))
    m = re.search(r"kv cache: \S+ \(([\d.]+) GiB", text)
    if m and ctx > 0:
        out["kv_gb"], out["kv_ctx"] = float(m.group(1)), int(ctx)
    return out


def ik2_vision_gpu(cards: list, need: int, free_of) -> int | bool:
    """Where Inkling 2's on-demand image encoder starts: the config's GPU with the most free memory when that holds
    what the encoder measured (its number, as nvidia-smi numbers them), else False - the CPU."""
    free, gpu = max(((free_of(g) or 0), -i, g) for i, g in enumerate(cards))[::2]
    return int(gpu) if free >= need else False


def ik2_stat(info: dict, last: dict) -> dict | None:
    """An answer's figures as the STAT reading the Monitor's "Where the experts live" draws (saguaro-ik2 prints none
    while it writes: this is the finished answer's, from its DONE and "decode stats:" lines)."""
    n, ms, look = int(last.get("generated") or 0), float(last.get("decode_ms") or 0), int(last.get("lookups") or 0)
    experts, slots = int(info.get("experts") or 0), int(info.get("expert_slots") or 0)
    whole = experts > 0 and slots >= experts            # (every expert in VRAM: its tokens ask the cache for none)
    if n <= 0 or ms <= 0 or not (look or whole):
        return None
    hits = int(last.get("hits") or 0)
    st = {"tok_s": round(1000.0 * n / ms, 2), "ms_tok": round(ms / n, 2),
          "vram_hit": round(hits / look, 4) if look else 1.0, "ram_fetch": round((look - hits) / n, 3), "disk": 0.0}
    if experts and slots:
        st.update(vram_used=slots, ram_used=experts - slots, disk_gb=0.0)
        if info.get("ram_gb") and info.get("cache_gb"):
            st.update(vram_gb=min(float(info["cache_gb"]), float(info["ram_gb"])),
                      ram_gb=round(max(0.0, float(info["ram_gb"]) - float(info["cache_gb"])), 2))
    return st


def engine_token(field: str) -> int:
    """A T line's id.  Below 0 it is no token: an engine whose sample failed (maya-ds4 before #619, or one an
    update could not rebuild) wrote -1 as one - an error for the request, never an id for the tokenizer and the
    loop guard (#805: an IndexError there ended a 351K-token prompt's request with a traceback)."""
    t = int(field)
    if t < 0:
        raise ValueError(f"the engine could not pick a token (it wrote the id {t}: its sampling failed - the engine's "
                         "log says why)")
    return t


def token_piece(tok, t: int) -> bytes:
    """One token's bytes (a logprobs entry's `bytes`): the tokenizer's own, else its decode; b"" for an id it lacks."""
    try:
        if hasattr(tok, "token_bytes"):
            return tok.token_bytes(int(t))
        return tok.decode([int(t)]).encode("utf-8")
    except (IndexError, KeyError, ValueError):
        return b""


def logprob_entry(tok, t, n_top: int) -> dict | None:
    """OpenAI's logprobs entry for token t - {token, logprob, bytes, top_logprobs: [{token, logprob, bytes}, ...]} -
    from its LP line (LpToken.lp; at most n_top alternatives); None for a token without one (the loop guard's own
    end of thinking).  A token split inside a UTF-8 character has the replacement character in `token` and its own
    bytes in `bytes`, as OpenAI's do."""
    lp = getattr(t, "lp", None)
    if lp is None:
        return None

    def piece(i, v):
        b = token_piece(tok, i)
        return {"token": b.decode("utf-8", "replace"), "logprob": v if math.isfinite(v) else LOGPROB_FLOOR,
                "bytes": list(b)}
    e = piece(int(t), lp[0])
    e["top_logprobs"] = [piece(i, v) for i, v in lp[1][:n_top]]
    return e


def model_management_setting(cfg: dict | None, env=None) -> bool:
    """llama.cpp's model management (/models/load, /models/unload, /models/sse: load the model, free its GPU memory,
    watch its state from an API client or a command): on unless the run config has "model_management": false or
    SAGUARO_MODEL_MANAGEMENT says 0 / off / false / no; the environment, when set, wins over the config."""
    on = ("1", "on", "true", "yes")
    env = os.environ if env is None else env
    v = env.get("SAGUARO_MODEL_MANAGEMENT")
    if v is not None and str(v).strip():
        return str(v).strip().lower() in on
    v = (cfg or {}).get("model_management")
    return bool(v) if v is not None else True


def load_by_name_setting(cfg: dict | None, env=None) -> bool:
    """Load by name: a chat request whose "model" names another installed config switches to it first, the way the
    Models page's Switch and llama.cpp's /models/load do, so a client that sends a model id (opencode, Hermes) gets
    that model, like llama-swap.  OFF unless the run config has "load_by_name": true or SAGUARO_LOAD_BY_NAME says
    1 / on / true / yes (the environment, when set, wins over the config), and it needs model management on
    (`model_management_setting`): the switch is model management's own.  F11: the request's "model" is checked on
    every answer path whatever this says - a request naming another model is never answered by the loaded one -
    and this setting is the chat routes' half of it: on, a name for another installed model switches; off, the
    request is refused with a 409 naming the loaded model (the Ollama /api and /models/load keep switching as
    they always did)."""
    on = ("1", "on", "true", "yes")
    env = os.environ if env is None else env
    v = env.get("SAGUARO_LOAD_BY_NAME")
    if v is not None and str(v).strip():
        want = str(v).strip().lower() in on
    else:
        want = bool((cfg or {}).get("load_by_name"))
    return want and model_management_setting(cfg, env)


def pin_model_setting(cfg: dict | None) -> bool:
    """F6 - the model is pinned: a request that would switch it (llama.cpp's /models/load, a chat's load-by-name, an
    Ollama-style /api request naming another installed model) is refused with a 409 that names the loaded model; the
    Models page's own Switch still works (it is the owner's choice).  Off unless the run config has "pin_model": true
    (--pin-model on the server's command line sets it too); the setup never writes the key."""
    return bool((cfg or {}).get("pin_model"))


def loop_guard_setting(cfg: dict | None, env=None) -> bool:
    """The loop guard (serve/loop_guard.py), on unless SAGUARO_LOOP_GUARD says 0 / off / false / no
    or the run config has "loop_guard": false; the environment, when set, wins over the config."""
    off = ("0", "off", "false", "no", "none")
    env = os.environ if env is None else env
    v = env.get("SAGUARO_LOOP_GUARD")
    if v is not None and str(v).strip():
        return str(v).strip().lower() not in off
    v = (cfg or {}).get("loop_guard")
    return str(v).strip().lower() not in off if isinstance(v, str) else v is not False and v != 0


def priority_setting(cfg: dict | None):
    """The run config's "priority" (R122): the queue level a request without its own runs at - "low" makes
    every request on this server step aside for other clients' normal ones (a llama-swap alias of the same model
    sets it in its params).  None: normal, as ever; a bad value refuses to start the server."""
    v = (cfg or {}).get("priority")
    if v is None:
        return None
    try:
        return priority_level(v)
    except ValueError as e:
        raise SystemExit(f"[saguaro] config priority: {e}")


def rank_ceiling_setting(cfg: dict | None):
    """The run config's "rank_ceiling" (P5 item 4, SCHED-4 / D-035): the principal ceiling - the highest rank a
    request on this server may run at when its key names no ceiling of its own ("max_rank").  None: the default
    5 (D-018/D-035: the ceiling with no principal, behind llama-swap); a bad value refuses to start the server."""
    v = (cfg or {}).get("rank_ceiling")
    if v is None:
        return None
    try:
        return ranks.parse_rank(v, "rank_ceiling")
    except ValueError as e:
        raise SystemExit(f"[saguaro] config {e}")


def request_priority(sampling) -> int:
    """The level this request runs at: what Service.check_request put in "_priority" (R122); a caller that never
    went through it (an older integration, a test) is normal."""
    p = (sampling or {}).get("_priority")
    return p if p in (PRIORITY_HIGH, PRIORITY_NORMAL, PRIORITY_LOW) else PRIORITY_NORMAL


def client_stop_strings(req: dict | None) -> list[str]:
    """A request's own stop strings: OpenAI's "stop" (a string or a list) or Anthropic's "stop_sequences" (from
    Strata #454 - they were ignored, so a client that relied on them got text past its marker)."""
    s = (req or {}).get("stop")
    if s is None:
        s = (req or {}).get("stop_sequences")
    if isinstance(s, str):
        s = [s]
    return [x for x in s if isinstance(x, str) and x][:16] if isinstance(s, list) else []


# the penalties' window at most: what the engines count (GLM's and DeepSeek's samplers keep the last 4096 tokens) -
# a request's penalty_last_n / repeat_last_n of -1 (llama.cpp's "the whole context") asks for this
PENALTY_WINDOW_MAX = 4096

# a request's sampling fields and their JSON type (True: an integer); llama.cpp's names for two of them
SAMPLING_TYPES = (("temperature", False), ("top_p", False), ("min_p", False), ("presence_penalty", False),
                  ("frequency_penalty", False), ("repetition_penalty", False), ("top_k", True),
                  ("penalty_last_n", True), ("seed", True))


def check_request_sampling(req: dict) -> None:
    """A request's sampling fields, read the way the run config's are, or a 400 (ValueError) that names the field.
    Some clients send numbers as strings ("temperature": "0.7"): read and used.  A value that cannot be read as its
    type ("temperature": "warm", "top_k": 40.5, "seed": true) is refused - before, it replaced the configured default
    and the engine line left it out, so the answer was silently greedy.  Ranges behave as before (a temperature <= 0 is
    greedy, top_k 0 or above 64 the widest list, a seed <= 0 none) and an absent or null field is not checked.
    llama.cpp's repeat_penalty / repeat_last_n are taken as repetition_penalty / penalty_last_n (those win); the window
    means what it means there (penalty_keys): 0 = no penalties, -1 = the whole context, below -1 refused."""
    if not isinstance(req, dict):
        return
    if req.get("repeat_penalty") is not None and req.get("repetition_penalty") is None:
        req["repetition_penalty"] = req["repeat_penalty"]
    window_key = "penalty_last_n"
    if req.get("penalty_last_n") is None and req.get("repeat_last_n") is not None:
        req["penalty_last_n"] = req["repeat_last_n"]
        window_key = "repeat_last_n"
    for key, integer in SAMPLING_TYPES:
        value = req.get(key)
        if value is None:
            continue
        what = f"{window_key if key == 'penalty_last_n' else key}: {'an integer' if integer else 'a number'}"
        if isinstance(value, str) and value.strip():
            try:
                num = float(value)
            except ValueError:
                raise ValueError(what) from None
            if num != num or num in (float("inf"), float("-inf")):
                raise ValueError(what)
            if integer:
                if num != int(num):
                    raise ValueError(what)
                num = int(num)
            elif re.fullmatch(r"\s*[+-]?\d+\s*", value):
                num = int(value)
            req[key] = value = num
        if isinstance(value, bool) or not isinstance(value, int if integer else (int, float)):
            raise ValueError(what)
    if isinstance(req.get("penalty_last_n"), int) and req["penalty_last_n"] < -1:
        raise ValueError(f"{window_key}: -1 (the whole context), 0 (no penalties) or a positive number of tokens")
    guard = req.get("loop_guard")                   # the loop guard for this request only (serve/loop_guard.py)
    if guard is not None and not isinstance(guard, bool):
        if isinstance(guard, str) and guard.strip().lower() in ("true", "false", "on", "off", "1", "0"):
            req["loop_guard"] = guard.strip().lower() in ("true", "on", "1")
        elif isinstance(guard, int) and guard in (0, 1):
            req["loop_guard"] = bool(guard)
        else:
            raise ValueError("loop_guard: true or false")
    # PLAN-turbo-live: this request's lossy options (serve/turbo_live.py): {"drop": N, "skip": "off"|"ssd"|"ram"}
    # (OpenAI's extra-body form: a top-level field), checked and kept in its canonical form; absent = exact
    # (PLAN-p124s: only the app's own chats take the model's live Turbo - Service.check_request), off = exact too
    if "turbo" in req:
        # B14 (nits-g3; SPEC DET-6): `true` is the API's opt-in for the MODEL's level - the registry's own word
        # for it (turbo_registry.opt_in / resolve).  It passes the shape check here and Service.check_request's
        # availability gate resolves it against the model's config; every other shape is the normalizer's 400.
        req["turbo"] = True if req.get("turbo") is True else turbo_live.normalize_turbo(req.get("turbo"))


def logit_bias_of(value, vocab_size: int | None = None) -> dict[int, float]:
    """OpenAI's logit_bias - {"<token id>": bias, ...}, bias -100..100 - as {id: bias}; {} for none.  A bias of -100
    bans the token.  Anything else is a 400 (ValueError) naming the field, before anything is sent."""
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError('logit_bias: an object of {"<token id>": bias}')
    out = {}
    for token, bias in value.items():
        if isinstance(token, bool) or not re.fullmatch(r"[0-9]+", str(token)):
            raise ValueError("logit_bias: token ids are non-negative integers")
        tid = int(token)
        if tid > 2 ** 31 - 1 or (vocab_size and tid >= vocab_size):
            raise ValueError(f"logit_bias: token {tid} is outside the model's vocabulary")
        if tid in out:   # "5" and "05" name one token: refused, as the engine refuses a duplicate (never a silent merge)
            raise ValueError(f"logit_bias: token {tid} is named twice")
        if isinstance(bias, str):
            try:
                bias = float(bias)
            except ValueError:
                raise ValueError("logit_bias: biases are numbers from -100 to 100") from None
        if isinstance(bias, bool) or not isinstance(bias, (int, float)) or not -100 <= bias <= 100:
            raise ValueError("logit_bias: biases are numbers from -100 to 100")
        out[tid] = float(bias)
    if vocab_size and sum(b <= -100 for b in out.values()) >= vocab_size:
        raise ValueError("logit_bias: it cannot ban the whole vocabulary")
    return out


# A FROZEN engine (Strata #1317).  Silence alone proves nothing: on a slow PC the engine reads a long prompt chunk for
# minutes without a line.  But one that prints nothing for ENGINE_STALL_S and in that time uses no CPU, reads or writes
# no disk and leaves its GPUs idle is not slow, it is stuck (a deadlock, a driver stall), and waiting cannot help: it is
# ended, the request gets an error, and the next request starts it again.  One that is silent but working is never
# ended.  SAGUARO_ENGINE_STALL_S sets it (0 = off); it needs psutil (setup installs it), without it nothing is ended.
def _stall_seconds() -> float:
    try:
        return max(0.0, float(os.environ.get("SAGUARO_ENGINE_STALL_S", "90")))
    except ValueError:
        return 90.0


ENGINE_STALL_S = _stall_seconds()
# A request whose OWN lines stop (T / PP / DONE / ERR for its rid) is not slow, it is lost: the engine is working on
# other requests, so the engine-wide stall check above never fires, and this one waited for a line that no longer came
# while it held its place in the FIFO - four of those under --parallel and every request behind them waited for ever
# (nothing was logged, nothing expired).  After REQUEST_QUIET_S with no line of its own the request ends with an error
# (its place is given back) and the timeout is logged.  A prompt read reports PP lines as it goes, so quiet means lost,
# not busy; the waiting requests an engine admits later print "waits for a context" ... and 900 s is far past any read.
def _quiet_seconds() -> float:
    try:
        return max(0.0, float(os.environ.get("SAGUARO_REQUEST_QUIET_S", "900")))
    except ValueError:
        return 900.0


REQUEST_QUIET_S = _quiet_seconds()

# P124z: how often a request whose PROMPT READ is still unfinished wakes on its own while the engine says
# nothing of it.  The read preemption of R122 decides on the request loop's ticks, and a quiet reader says
# nothing for as long as it waits (saguaro-ds4's SAGUARO_DS4_READER hands its cards to a running answer between the
# read's pieces, src/ds4/ds4_main.cpp:2149): a normal request that fits a free place and is gone inside one
# silence was never seen by the low read beside it - the card's DS4 run logged no priority line at all
# (ref/rc2-ds4-engine.txt).  0.25 s: QFN's own read heartbeat's cadence (an RHB line every ~0.23 s), and a
# wake costs only the cancel/stall looks the line-less waits already take.
READ_TICK_S = 0.25


# The longest a stopped request's own lines (T / PP / DONE) are waited for when it is drained after a cancel with
# --parallel: a STOP an engine does not honour (or a rid it has already let go) would otherwise hold the FIFO place for
# ever.  With one conversation the drain waits for the DONE (its lines share one queue with the next request's) and
# this is only when it says it is still waiting; a stuck engine there is ended by the stall watchdog (ENGINE_STALL_S).
def _drain_seconds() -> float:
    try:
        return max(1.0, float(os.environ.get("SAGUARO_DRAIN_S", "60")))
    except ValueError:
        return 60.0


DRAIN_S = _drain_seconds()
STALL_CPU_SHARE = 0.02      # the engine may use 2% of one core over the window and still count as stuck: its idle
                            # threads' polls (the GLM service threads sleep 2 ms at a time when quiet); work is cores
STALL_IO_EPS_B = 1 << 20    # bytes it may read or write in that window
STALL_GPU_BUSY = 5.0        # a GPU busier than this (%, NVML) is work


def engine_frozen(base: tuple[float, int], now: tuple[float, int], window_s: float) -> bool:
    """True when two (CPU seconds, disk bytes) samples of the engine process, window_s apart, show no work between."""
    return (now[0] - base[0]) <= max(0.5, STALL_CPU_SHARE * window_s) and (now[1] - base[1]) <= STALL_IO_EPS_B


# SAGUARO_DS4_RESTORE_POINTS (4): the DeepSeek engine keeps restore points where a later prompt is likely to leave this
# one - its GEN line carries marks=<pos>,..., tail=<pos> and shared=<pos> - besides the end of the last prompt, the
# position before it and the anchor it keeps anyway.  N (1-16) turns them on, and is also the engine's cap a
# conversation (it reads the same setting); 0: no keys, every GEN line as before.  SAGUARO_DS4_RESTORE_TAIL (512): how far
# before the prompt's end the tail point sits (0: none); it goes as tail=, not in marks=, because the engine leaves it
# out where its read stop costs more than reading those tokens again (most experts outside VRAM, #668).
RESTORE_LEAST = 1024        # no point before this many tokens: such a start is read again in about the time a point costs


def restore_point_settings(env=None) -> tuple[bool, int]:
    """(on, tail) from SAGUARO_DS4_RESTORE_POINTS and SAGUARO_DS4_RESTORE_TAIL."""
    env = os.environ if env is None else env

    def whole(name, default):
        try:
            return max(0, int(str(env.get(name, default)).strip()))
        except ValueError:
            return default
    return whole("SAGUARO_DS4_RESTORE_POINTS", 4) > 0, whole("SAGUARO_DS4_RESTORE_TAIL", 512)


def restore_turns(env=None) -> int:
    """SAGUARO_DS4_RESTORE_TURNS (6; 0: only the last user turn, as before)."""
    env = os.environ if env is None else env
    try:
        return max(0, int(str(env.get("SAGUARO_DS4_RESTORE_TURNS", 6)).strip()))
    except ValueError:
        return 6


RESTORE_RECENT = 100000   # the agent context engines' fresh tail (hermes-lcm: 32 messages, at most 100K tokens)


def deepseek_restore_points(ids, user_id, system_id=None, tail=512, least=RESTORE_LEAST, assistant_id=None,
                            recent=RESTORE_RECENT, spacing=65536, turns=None) -> dict:
    """Where the DeepSeek engine keeps restore points for this prompt -> {"marks": [pos, ...], "tail": pos, "shared":
    pos} (any may be missing; {}: none).  From the prompt's ids as the template wrote them: a turn opens with its role's special
    token (<｜User｜>, a tool result's turn too; <｜System｜> for a system message after the first user turn), and text
    inside a message never encodes to one (render_ids), so the positions are the template's own.

    - the start of the last user turn: its last message edited, or sent again after another answer, goes back there;
    - "tail": `tail` tokens before the end, when the last turn is longer than that: a new question after the same long
      document in the same message (the engine keeps it where its read stop costs less than reading those tokens);
    - "shared": the end of the system prompt and its tools (the first user turn): another conversation behind the same
      start goes back there, and the engine gives that point up last.
    Positions under `least` are left out: a start that short is read again in about the time a point costs."""
    if user_id is None or len(ids) < 2:
        return {}
    first = last = None
    starts = []   # every message start after the first user turn (an agent's context engine cuts at any of them: a
    for i, t in enumerate(ids):   # tool loop is one user turn of many assistant / tool messages)
        if t == assistant_id and first is not None:
            starts.append(i)
        if t == user_id:
            if first is not None:
                starts.append(i)
            first = i if first is None else first
            last = i
        elif t == system_id and first is not None:
            starts.append(i)
            last = i
    marks, out = [], {}
    if first is not None and first >= least:
        out["shared"] = first
    if last is not None and last >= least and last != first:
        marks.append(last)
    # SAGUARO_DS4_RESTORE_TURNS (6): up to that many earlier turn starts besides the last, spread over the conversation
    # (a compaction or chain summary that keeps the history up to one of them reads only what follows it)
    k = restore_turns() if turns is None else turns
    early = [p for p in starts if p >= least and last is not None and p < last]   # (not the reply's own opener)
    if k > 0 and early:
        # the start nearest `recent` tokens before the end first (where a context engine keeping its fresh tail cuts),
        # the rest spread over the conversation
        # the rest on a fixed grid (the last message start at or before each multiple of `spacing`), newest first: the
        # same positions turn after turn, so an incremental turn finds them held and asks for no new read stops
        near = min(early, key=lambda p: abs((len(ids) - recent) - p))
        grid = []
        for g in range(spacing, len(ids), spacing):
            q = [p for p in early if p <= g]
            if q and q[-1] not in grid:   # (the near point may be one too: the window does not shift)
                grid.append(q[-1])
        pick = [near] + grid[::-1][:k - 1]
        marks.extend(p for p in pick if p not in marks)
        marks.sort()
    t = len(ids) - tail
    if tail > 0 and t >= least and (last is None or t > last):
        out["tail"] = t
    if marks:
        out["marks"] = sorted(marks)
    return out


def narrate_start(log_path: str, offset: int, args: list, done: threading.Event, heartbeat=20.0) -> None:
    """While the engine starts, say in the server window what it is doing, from its log: the start reads tens of GB
    into RAM and locks part of it for the GPU, and on many PCs everything is slow or frozen for a minute or more -
    people closed the window thinking it had hung.  The warning comes at that step, not after it."""
    gb = 0.0
    if "--native" in args:                              # about the size of the experts it will read
        try:
            gb = os.path.getsize(args[args.index("--native") + 1]) / 1e9
        except (OSError, IndexError):
            pass
    size = f"about {gb:.0f} GB" if gb >= 1 else "tens of GB"
    t0 = last = time.time()
    said = set()

    def say(key, text):
        nonlocal last
        if key not in said:
            said.add(key)
            last = time.time()
            print(text, flush=True)

    say("weights", "[saguaro] starting the engine: reading the model's weights ...")
    pos = offset
    while not done.wait(0.5):
        try:
            with open(log_path, "rb") as f:
                f.seek(pos)
                chunk = f.read()
        except OSError:
            chunk = b""
        if chunk.count(b"\n"):
            cut = chunk.rfind(b"\n") + 1
            pos += cut
            for line in chunk[:cut].decode("utf-8", "replace").splitlines():
                if "PLE on" in line or "expert arena:" in line:
                    say("arena", f"[saguaro] loading the experts into RAM ({size}) and locking part of them for the GPU.\n"
                                 "         YOUR PC CAN BE SLOW OR STOP RESPONDING FOR 1-3 MINUTES NOW - this is normal.\n"
                                 "         Please wait and don't close this window; the browser opens when it is ready.")
                elif " loaded " in line and "GiB at" in line:
                    say("loaded", "[saguaro] experts loaded: " + line.split(" loaded ", 1)[1].strip() +
                        f" ({time.time() - t0:.0f} s so far)")
                elif "expert cache " in line and " slots, " in line and "auto" not in line:
                    n = line.split("expert cache ", 1)[1].split(";")[0].replace(" slots,", " experts,").strip()
                    say("cache", f"[saguaro] filling the GPU's expert cache ({n}) ...")
                elif "session is up" in line:
                    say("up", "[saguaro] almost ready ...")
                elif "WARNING - " in line:   # the engine's own (e.g. Windows' commit limit capping the RAM tier)
                    print("[saguaro] WARNING: " + line.split("WARNING - ", 1)[1].strip(), flush=True)
        if time.time() - last > heartbeat:
            last = time.time()
            print(f"[saguaro] still starting ({time.time() - t0:.0f} s) - please wait ...", flush=True)


def engine_log_tail(log: str | None, offset: int = 0, n: int = 20) -> list:
    """The last ~n non-empty lines the engine wrote to its log at or after `offset` (P125m phase 2): the crash page
    shows these - the engine's own reason is in them (shards read, experts pinned ... and the line or traceback
    that ended it).  [] when there is no log or nothing in it from this start; each line trimmed to 500 chars."""
    if not log:
        return []
    try:
        with open(log, "rb") as f:
            f.seek(0, 2)
            start = max(offset, f.tell() - 65536)              # (enough for n lines, never an earlier start's whole log)
            f.seek(start)
            text = f.read().decode("utf-8", "replace")
    except OSError:
        return []
    text = text[1:] if start > offset else text                # (not a line cut in half at the window's edge)
    return [x.rstrip()[:500] for x in text.splitlines() if x.strip()][-n:]


# ADDENDUM 6: when KV streaming needs more RAM for a K/V host copy than is free, the engine shrinks the expert
# RAM tier and says so - "the expert RAM tier gave %.2f GiB back (%.2f asked)" (engines/qfn/src/core/layer.cpp).
# What those lines add up to since this start is the Monitor's Experts RAM cell ("current / full GB", its tooltip
# naming the sum): read from the engine's log as they are written, each line once, the same incremental tail the
# QFN driver uses for its conversation-cache lines (serve/qfn_engine.py, ConvCacheLog).
EXPERT_RAM_GAVEBACK = re.compile(r"the expert RAM tier gave (\d+(?:\.\d+)?) GiB back")


class ExpertRamGaveback:
    """GiB the expert RAM tier has given back since the engine's current start, summed from its log lines."""
    READ_MAX = 1 << 20                                  # at most the last MiB of new lines per read

    def __init__(self):
        self.key, self.pos, self.gb = None, 0, 0.0
        self.lock = threading.Lock()                    # poll reads the file AND adds to the sum: two /metrics
                                                        # readers (two tabs) hitting it at once must not each
                                                        # add the same window (unlike the ConvCacheLog it copies,
                                                        # whose snapshot state is idempotent, a sum is not)

    def poll(self, path, start) -> float:
        """The sum after the log's new lines; `start` is where the engine's current run began in it."""
        with self.lock:
            if not path or start is None:
                return self.gb if self.key == (path, start) else 0.0
            if self.key != (path, start):               # another start of the engine: its sum starts empty
                self.key, self.pos, self.gb = (path, start), start, 0.0
            try:
                size = os.path.getsize(path)
                if size < self.pos:                     # the log was emptied or replaced: its counted lines are
                    self.pos, self.gb = 0, 0.0          # gone, so the sum restarts from what the file now holds
                if size - self.pos > self.READ_MAX:     # grew faster than the Monitor polls: the newest window
                    self.pos = size - self.READ_MAX
                with open(path, "rb") as f:
                    f.seek(self.pos)
                    data = f.read(size - self.pos)
            except OSError:
                return self.gb
            end = data.rfind(b"\n") + 1                 # whole lines only: the rest is read next time
            self.pos += end
            for m in EXPERT_RAM_GAVEBACK.finditer(data[:end].decode("utf-8", "replace")):
                self.gb += float(m.group(1))
            return self.gb


# Windows NTSTATUS codes of a process the system ended (a crash, not an exit the engine chose): the same table the
# batch driver keeps (serve/qfn_engine.py), so both engines' crashes say the same thing on the page.
_WIN_CRASH = {0xC0000135: "a DLL the program needs was not found", 0xC00000FD: "stack overflow",
              0xC0000005: "bad memory access", 0xC000001D: "illegal instruction (the CPU lacks an instruction it used)",
              0xC0000409: "fast-fail / stack buffer overrun", 0xC0000374: "the heap was corrupted"}


def engine_exit_words(rc):
    """What the engine process's exit status says, in words (P125m phase 2, the crash page): "killed by signal 9
    (SIGKILL - the system's out-of-memory killer ends it this way)" on Linux/macOS, a named Windows crash code, or
    "exit code N"; "" when there is no status (None: the process never reported one)."""
    if rc is None:
        return ""
    if rc < 0 and os.name != "nt":
        import signal
        try:
            sig = signal.Signals(-rc)
            extra = " - the system's out-of-memory killer ends it this way" if sig.name == "SIGKILL" else ""
            return f"killed by signal {-rc} ({sig.name}, {signal.strsignal(sig) or sig.name}{extra})"
        except (ValueError, AttributeError):
            return f"killed by signal {-rc}"
    code = rc & 0xFFFFFFFF
    if code in _WIN_CRASH:
        return f"exit code 0x{code:08X}: {_WIN_CRASH[code]}"
    if 0xC0000000 <= code < 0xD0000000:
        return f"exit code 0x{code:08X} (a system error status)"
    return f"exit code {rc}"


def engine_build_stamp(exe=None, config_path=None):
    """The engine's build stamp (PLAN-build-stamp-1310 item 1), for /health: read from the build/<target>.stamp file
    saguaro.py's build wrote beside the engine (tools/build_stamp.py), so the page and the API can show which tree
    the running engine was compiled from - and --update / the bench guard compare the same number against the tree.
    None: no engine named, an engine this version does not stamp, or no stamp file there (an engine built before the
    stamp, or by a hand cmake that handed CMake no stamp)."""
    if exe is None and config_path:
        try:
            cfg = json.loads(Path(str(config_path)).read_text(encoding="utf-8-sig"))
            exe = cfg.get("exe") if isinstance(cfg, dict) else None   # (a config that is not an object holds no
        except (OSError, ValueError):                                 #  engine: /health must not die on file
            return None                                               #  content - it runs on every poll)
    if not exe:
        return None
    rec = build_stamp.stamp_record_for(Path(str(exe)))
    return (rec or {}).get("stamp")


class StrataEngine:
    """The resident engine: `saguaro-glm --serve` reads `GEN <max_new> <ids>` lines and streams `T <id>` lines, then
    `DONE ...`.  Requests are serialized by the service's FIFO, so one pipe is enough.

    Per-request sampling rides the same line as engine-side keys between max_new and the ids
    (`temperature=F top_p=F top_k=N seed=N`, the engine's own spelling).  An absent temperature keeps the
    engine's default, which is greedy; `temperature=0` means the same thing, so it is not forwarded.
    """

    gpu_busy = None   # () -> bool: the engine's GPUs are working (the service's telemetry); kept across restarts
    multi = 0         # READY ... multi=<n> (set per start; the class default for engines built without __init__)
    can_pause = False # default for lightweight test engines constructed without __init__
    keeps_stopped_read = False   # a stopped PROMPT read keeps what it read (Service._sliced's read preemption)

    def __init__(self, exe: str, args: list[str], cwd: str | None = None, log: str | None = None,
                 env: dict | None = None):
        self.spawn = (exe, list(args), cwd, log, env)   # to start it again after it died (issue #27)
        paths = {k: v for k, v in zip(args, args[1:]) if k in ("--native", "--pack")}
        self.model_path = paths.get("--native") or paths.get("--pack", "pack/full")
        if Path(exe).name.startswith(("saguaro-ik2", "maya-ik2")) and "--model" in args[:-1]:   # (its GGUF: /props)
            self.model_path = args[args.index("--model") + 1]
        self.log_path = log
        if log:
            Path(log).parent.mkdir(parents=True, exist_ok=True)   # (#2334: a deleted log folder is recreated at start/restart - open() creates the file, not its folder, and restart() re-enters __init__ with the stored spawn)
        self.log = open(log, "a", encoding="utf-8") if log else subprocess.DEVNULL
        loading = threading.Event()                     # set once READY: the narrator below stops
        log_start = os.path.getsize(log) if log else 0
        if log:
            threading.Thread(target=narrate_start, args=(log, log_start, args, loading),
                             daemon=True).start()
        self.proc = subprocess.Popen([exe, "--serve", *args], cwd=cwd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=self.log, text=True, encoding="utf-8", bufsize=1, env=env)
        track_spawned(self.proc)
        self.max_context = 0
        self.can_stop = False            # the engine honours a STOP line mid-request (READY <ctx> stop)
        self.can_pause = False           # ... and PAUSE: a STOP that keeps the state with what was written (fair slices)
        self.multi = 0                   # READY ... multi=<n>: n conversations at once (requests tagged rid=<id>)
        self._routes: dict[int, queue.Queue] = {}       # rid -> its lines (multi)
        self._routes_lock = threading.Lock()
        self._rids = itertools.count(1)
        self._tls = threading.local()                   # the request this thread is generating (pause())
        self._sent: dict[int, list] = {}                # rid -> [sent at, heard anything] (fair reads: who waits)
        self.last = {}
        self.info = {}                   # INFO key=value facts (engine 0.1.8+): kv, expert slots, ... (Monitor tab)
        self.vram = []                   # VRAM lines: what each part holds on its GPU (the Monitor's GPU map)
        self.prefill_tok_s_mean = None
        self.progress = None             # (read, total, reuse, ms) prompt progress while a prompt is read, from PP lines
        self.progress_reuse = None       # (P125l) the PP line's OWN reuse field - where its read started - or None
        #  when the engine's PP lines carry no such field (saguaro-ik2 prints one, a GLM line does not): Service.
        #  _sliced reports a resumed read's continuation from it, and a 0 is a lost read, not an unknown one
        try:                             # a ready-made engine's BUILD.json says its version
            self.info["version"] = json.loads((Path(exe).parent / "BUILD.json").read_text()).get("version")
        except (OSError, ValueError):
            self.info["version"] = None
        head = []                        # its other lines before READY (saguaro-ik2's start lines)
        keepread_said = False            # its READY carried the word `keepread` (below: the words are the truth)
        for line in self.proc.stdout:
            if line.startswith("NOTE "):
                print("[saguaro] " + line[5:].strip(), flush=True)
            elif not line.startswith(("INFO ", "VRAM ", "READY")) and len(head) < 400:
                head.append(line)
            if line.startswith("INFO "):
                for kv in line.split()[1:]:
                    k, eq, v = kv.partition("=")
                    if not eq or not k:      # (a sentence after INFO - saguaro-ik2's "INFO hand-offs between GPUs: ..."
                        continue             #  - is not facts: its words were the engine card's keys)
                    self.info[k] = int(v) if v.lstrip("-").isdigit() else v
            if line.startswith("VRAM "):
                part = gpu_map.parse(line)
                if part:
                    part["at"] = time.monotonic()   # (the Monitor says how fresh each card's split is)
                    self.vram.append(part)
            if line.startswith("READY"):
                f = line.split()
                self.max_context = int(f[1])
                self.can_stop = "stop" in f[2:]
                self.can_pause = "pause" in f[2:]
                self.multi = next((int(x[6:]) for x in f[2:] if x.startswith("multi=") and x[6:].isdigit()), 0)
                # P124h: GLM keeps a cancelled prompt read (#573), so solo reads can pause too; maya-metal drops one, so it does not
                self.keeps_stopped_read = self.can_pause and Path(exe).name.lower() != "maya-metal"
                # P124u + the parity audit's shared/server gap: `keepread` is the engine's OWN word for "a STOPped
                # prompt read keeps what it read" - saguaro-ds4 said it first (P124k) and saguaro-mm3 (solo and
                # --parallel), saguaro-ik2 (solo where its keep stands; --parallel since the 1.2.7 multi-keep (a2 §4), with its
                # SAGUARO_IK2_KEEP_READ on, default) and saguaro-hy4 say it now, so the driver
                # reads the words and not the exe's name.  The engine_kind rules (this one and the ik2 / hy4 ones after
                # the loop) are the fallback for a binary built before the word: mm3 and hy4 have no switch for their
                # keep, so it cannot contradict the word, and an ik2 says its keep on its line: with it off (keep_n 0:
                # SAGUARO_IK2_KEEP=0, KV-streaming, KV-Q4, or a drafter without SAGUARO_IK2_DRAFT_SNAP) its solo READY
                # says `pause` but no `keepread`, and I3 (the G9 review's MEDIUM, a2 brief 7) reads that pair - a solo
                # ik2 is given the flag by `keepread` alone, or by P125l's name rule only when its line predates BOTH
                # words, for its keep-off cut read rewinds instead of keeping (the ik2 block after the loop).
                keepread_said = "keepread" in f[2:]
                if keepread_said:
                    self.keeps_stopped_read = True
                elif self.info.get("engine_kind") == "mm3":   # P124j: an older MM3 keeps a cancelled read too (solo and multi), so a cut read resumes
                    self.keeps_stopped_read = True
                break
        loading.set()
        if self.max_context <= 0:
            # its output closed: it is gone, even before the OS says so (as _pump) - alive() is False at once, not
            # only after the process is reaped (a busy CI runner saw it alive right after a failed restart)
            self.ended = True
            # P125m phase 2: a crash mid-load gets the crash page - the process's exit code and the engine's own
            # last lines from the log go on the exception, so main() can hand them to the standing page.
            code = self.exit_code()
            lines = engine_log_tail(log, log_start)
            for closer in (self.proc.stdin, self.proc.stdout):        # (its pipes and our handle on its log go back)
                with contextlib.suppress(OSError, ValueError):
                    closer.close()
            if self.log is not subprocess.DEVNULL:
                with contextlib.suppress(OSError):
                    self.log.close()
            raise EngineStartFailed("the engine exited before it was ready" + (f" (see {log})" if log else ""),
                                    exit_code=code, lines=lines)
        # (#1026) a start that came out short of its VRAM reserve (INFO reserve_short=<MiB>) - the engine measured
        # what it allocates after its experts' plan and keeps that free from its next start on: started once more
        # now, so the first start after an update or a new setting never serves with the reserve used up
        if self.info.get("reserve_short") and not (env or os.environ).get("SAGUARO_RESERVE_RESTARTED"):
            print(f"[saguaro] this start came out short of the VRAM reserve: the engine starts once more and keeps "
                  f"{self.info['reserve_short']} MiB more free beside it (measured on this PC)", flush=True)
            self.close()
            if self.log is not subprocess.DEVNULL:
                self.log.close()
            self.__init__(exe, args, cwd, log, dict(env if env is not None else os.environ, SAGUARO_RESERVE_RESTARTED="1"))
            return
        # (from PR #41, midhatn) a locally built engine can sit next to another release's BUILD.json: engines that
        # report their own version (INFO engine=, 0.1.8+) win, the manifest stays the fallback for older ones
        if self.info.get("engine"):
            self.info["version"] = str(self.info["engine"])
        if log:
            self._context_cost(log_start)
        if self.info.get("engine_kind") == "ik2":
            # saguaro-ik2 says where the model went on its stdout, before INFO: the Monitor's facts, and the log's
            for k, v in ik2_log_facts("".join(head), self.max_context).items():
                self.info.setdefault(k, v)                # (an engine that says it itself, INFO: its own figure)
            self._ik2_log(head)
            if not self.multi and not keepread_said:   # (I3, the G9 review's MEDIUM: a SOLO ik2's read keep comes from
                self.keeps_stopped_read = not self.can_pause   #  its WORDS - `keepread` above, and here the two no-word
                #  shapes apart.  A line saying `pause` (G9) but no `keepread` is a G9-or-newer engine whose keep is
                #  OFF (keep_n 0: SAGUARO_IK2_KEEP=0, KV-streaming or KV-Q4, or a drafter without SAGUARO_IK2_DRAFT_SNAP
                #  - the same gate as the word, ik2_main.cu:13976-13978): its stopped read takes the rewind to the
                #  latest snapshot, or the reset (the cancelled branch :14911-14934: "nothing is kept there ... the
                #  cache rewinds"), so the pause word alone must NOT promise a continued read - a cut would throw the
                #  read away - and such solo reads run to their end, like every engine that says no keep word.
                #  can_pause itself stands: an ANSWER is kept at the token it wrote whatever the keep setting (the
                #  paused-answer note :15161-15170), so the fair slices and R122 preemptions still cut its answers
                #  with PAUSE, and a --parallel PAUSE keeps a reader's rows at its last finished pass (and since
                #  the 1.2.7 multi-keep so does a plain STOP, with SAGUARO_IK2_KEEP_READ on - the multi line then says
                #  `keepread` and the word gives the flag); the multi line keeps the flag from the pause rule
                #  above either way, its cut gating on can_pause + multi.  Only
                #  a line predating BOTH words - a bare `stop`, P125l's era, whose keep had no switch to contradict -
                #  still gets P125l's rule: SOLO honours a STOP only between a prompt's chunk passes (the two
                #  g_cancel checks at :14820-14822,14842-14844) and keeps the read and its conversation at that
                #  boundary, snapshotting there (:14860-14866), so a cut read continues from where the engine kept it;
                #  --parallel of such a binary slot_resets a stopped READER (the act loop before the 1.2.7 multi-keep) -
                #  so the multi one is not given it either way.)
        if self.info.get("engine_kind") == "hy4" and not keepread_said:   # (the fallback: hy4_main.cpp:983 says both words)
            self.keeps_stopped_read = True   # R122: a STOP between its prompt's chunks keeps the conversation live at the chunk reached (solo, hy4_main.cpp:1119-1122, :1133-1141); its READY says `pause` too (G5, the audit's Hy4 gap), so can_pause comes from the word and the fair slices send PAUSE / PAUSE keep - the same keep, said as its own wire
        # the engine's stdout on a thread, so a request can wait with a timeout (heartbeats, cancel checks)
        self.lines: queue.Queue = queue.Queue()
        threading.Thread(target=self._pump, args=(self.proc, self.lines), daemon=True).start()

    def _context_cost(self, offset: int):
        """What this start's context costs in VRAM, from the GLM engine's own start lines ("CUDA0 VRAM before the
        expert pool: ... state/KV (32768 ctx) 0.66"), summed over its GPUs: the dashboard scales it to the context
        sizes it offers (measured here, so it fits this model, this split and these cards)."""
        try:
            with open(self.log_path, "rb") as f:
                f.seek(offset)
                text = f.read(8 << 20).decode("utf-8", "replace")
        except OSError:
            return
        per = {}
        for m in re.finditer(r"\b((?:CUDA|HIP)\d+) VRAM before the expert pool:.*?state/KV \((\d+) ctx\) ([\d.]+)", text):
            per[m.group(1)] = (int(m.group(2)), float(m.group(3)))
        if per:
            self.info["kv_ctx"] = max(c for c, _ in per.values())
            self.info["kv_gb"] = round(sum(g for _, g in per.values()), 3)

    def _ik2_eof(self):
        """After QUIT, saguaro-ik2 only: its stdin closed.  Its exit waits for the thread that reads stdin (exit()
        flushes every stream, and that thread holds stdin's lock inside its read), so it ends at the end of input."""
        if (getattr(self, "info", None) or {}).get("engine_kind") == "ik2":
            try:
                self.proc.stdin.close()
            except (OSError, ValueError):
                pass

    def _ik2_done(self, stats):
        """saguaro-ik2's "decode stats:" with the DONE after it: the answer's hit fields, and the Monitor's reading.  An
        engine that says its own path (INFO path=) prints STAT and DONE's hit fields itself: nothing is made up here."""
        if stats and not self.info.get("path"):
            if stats["lookups"]:
                self.last.update(stats)
            st = ik2_stat(self.info, self.last)
            if st:
                self._parse_stat("STAT " + " ".join(f"{k}={v}" for k, v in st.items()))

    def _ik2_log(self, lines):
        """saguaro-ik2's plain stdout lines (its start, a request's stats) into the engine log, where the other
        engines' are."""
        log = getattr(self, "log", None)
        if hasattr(log, "write"):
            try:
                log.write("".join(lines))
                log.flush()
            except (OSError, ValueError):
                pass

    def set_context(self, n: int):
        """The next start's context: --max-context in the command (restart() runs it)."""
        exe, args, cwd, log, env = self.spawn
        args = list(args)
        if "--max-context" in args[:-1]:
            args[args.index("--max-context") + 1] = str(int(n))
        elif "--ctx" in args[:-1] and Path(str(exe)).name.startswith("saguaro-ling"):   # (saguaro-ling's own name
            args[args.index("--ctx") + 1] = str(int(n))                                 #  for it: a hand-made config)
        else:
            args += ["--max-context", str(int(n))]
        self.spawn = (exe, args, cwd, log, env)

    def stop(self, timeout: float = 60.0):
        """Ask the engine to end (QUIT: it frees its GPU memory itself), and end it if it does not in time - then wait
        until the GPUs have that memory back."""
        try:
            self.proc.stdin.write("QUIT\n")
            self.proc.stdin.flush()
            self.proc.wait(timeout=timeout)
        except (OSError, ValueError, subprocess.TimeoutExpired):
            try:
                self.proc.kill()
                self.proc.wait(timeout=20)
            except (OSError, subprocess.TimeoutExpired):
                pass
        self.ended = True
        wait_gpu_release(self.proc.pid)

    def _pump(self, proc=None, lines=None):
        # This start's process and line queue: a later start (restart) has its own.  An engine's output can close
        # well after a new one started - GLM's link mode: the AMD GPU's helper program shares the lead's output and
        # ends a little after it - and that late end must not mark the NEW engine ended (every request then started
        # the engine again, about a minute each)
        proc = proc if proc is not None else self.proc
        lines = lines if lines is not None else self.lines
        for line in proc.stdout:
            if proc is not self.proc:                   # replaced: what is left of its output is nobody's
                continue
            if line.startswith("VRAM "):
                self._vram_line(line)
                continue
            # END (maya-ds4, ahead of a request's DONE): a GPU's state is unknown and the engine ends once that DONE
            # is out - taken as ended now, so the next request, even one already waiting, starts a fresh engine
            # instead of writing to this one while it exits
            if line.startswith("END "):
                print("[saguaro] " + line[4:].strip(), flush=True)
                self.ended = True
                continue
            if self.multi and self._route(line):
                continue
            lines.put(line)
        if proc is not self.proc:                       # an engine already replaced: the running one is not ended
            return
        self.ended = True                               # its output closed: it is gone, even before the OS says so
        lines.put(None)
        with self._routes_lock:
            for q in self._routes.values():
                q.put(None)

    def _vram_line(self, line: str) -> None:
        """A VRAM line after the start (the engine's periodic re-print of a card whose split moved - elastic
        contexts, VLEND, a picture's room; PLAN-vram-live): the Monitor's map of that GPU follows it."""
        part = gpu_map.parse(line)
        if part:
            part["at"] = time.monotonic()
            hit = [v for v in self.vram if v.get("dev") == part["dev"]]
            if hit:
                self.vram = [part if v.get("dev") == part["dev"] else v for v in self.vram]
            else:
                self.vram = self.vram + [part]      # (a card that only appears at runtime: the map gains it)

    _TAGGED = ("T ", "LP ", "PP ", "DONE ", "ERR ")

    def _route(self, line: str) -> bool:
        """Several conversations at once: a request's own lines (T / LP / PP / RESUME / DONE / ERR <rid> ...) go to its
        queue, the engine's (STAT, NOTE) are handled here; True when the line was taken."""
        if line.startswith("RHB "):
            # (PLAN-pa10: a reading request's live beat - `RHB rid=<id> ...`, the shared helper's line
            #  (include/saguaro/program/read_beat.hpp); routed to its request's queue like its PP lines, the request's
            #  own loop parses it (_rhb) and books it.  A beat for a request already gone is dropped, as its
            #  T / PP lines are)
            rid = 0
            for tok in line.split()[1:]:
                if tok.startswith("rid="):
                    try:
                        rid = int(tok[4:])
                    except ValueError:
                        pass
                    break
            with self._routes_lock:
                q = self._routes.get(rid)
            if q is not None:
                q.put(line)
            return True
        if line.startswith(self._TAGGED):
            f = line.split(None, 2)
            if len(f) >= 2 and f[1].isdigit():
                with self._routes_lock:
                    q = self._routes.get(int(f[1]))
                if q is not None:
                    q.put(line)
                    return True
                return line.startswith(("T ", "LP ", "PP ", "DONE "))   # a request already gone: dropped
            return False
        if line.startswith("STAT "):
            self._parse_stat(line)
            return True
        if line.startswith("NOTE "):
            print("[saguaro] " + line[5:].strip(), flush=True)   # (glm tags its loop guard's NOTE with r<rid>: the
            return True                                          #  printed message says which answer it closed)
        if line.startswith("RESUME "):
            # (glm, before a restored read: this many of the prompt's tokens are not read again. The reuse base rides
            # the PP lines for these engines ("no RESUME base needed", the solo reader), so the line is only taken -
            # routed to its own request when one is live: it says that read began - and never left for the shared
            # queue, which in multi mode nothing reads. The request's own loop reads the figure from it into
            # engine.reused: the continued low read's line carries it (P124b, the StrataEngine driver's side))
            f = line.split()
            if len(f) >= 3 and f[1].isdigit():
                with self._routes_lock:
                    q = self._routes.get(int(f[1]))
                if q is not None:
                    q.put(line)
            return True
        return False

    def death_note(self) -> str:
        """Why the engine most likely ended, from the end of its log: its own watchdog (issue #29), a GPU's fault it
        caught after a request (exit 3), a GPU out of memory in a request
        (saguaro-ik2: exit 4), Saguaro's stall watchdog, else RAM."""
        tail = ""
        try:
            with open(self.log_path, "rb") as f:
                f.seek(0, 2)
                f.seek(max(0, f.tell() - 4096))
                tail = f.read().decode("utf-8", "replace")
        except (OSError, TypeError):
            pass
        for line in reversed(tail.splitlines()):
            if "issue #29" in line:
                return ("The engine stopped itself because it had stopped making progress - a hang it caught. Its log "
                        "line: " + line.strip() + " - please report it at github.com/ksanislo/saguaro/issues.")
            if "ran out of memory during this request" in line:
                return ("The engine ran out of GPU memory during the request and ended (its GPU state is not known "
                        "after that); a fresh engine starts with the next request. A smaller --chunk, context or prompt "
                        "needs less memory. Its log line: " + line.strip())
            if "a GPU's state is unknown" in line:
                return ("The engine stopped itself because a GPU took a fault inside a kernel (an illegal address or "
                        "the like), after which that GPU's state is lost; a fresh engine starts with the next request. "
                        "Its log line: " + line.strip() + " - the lines above it name the GPU and the error; please "
                        "report it at github.com/ksanislo/saguaro/issues.")
        if getattr(self, "stalled", False):         # (Saguaro's own stall watchdog ended it: _end)
            return ("Saguaro ended it because it had stopped making progress (no output and no CPU, disk or GPU work); "
                    "the lines at the end of its log say where it was - please report it at "
                    "github.com/ksanislo/saguaro/issues.")
        if getattr(getattr(self, "proc", None), "returncode", None) in (-2, -15):   # (#539: read as a lack of RAM)
            return ("A signal from outside ended it (SIGINT or SIGTERM: Ctrl+C, kill, a service manager), not a lack "
                    "of RAM.")
        if getattr(getattr(self, "proc", None), "returncode", None) == 1:
            # (upstream #1306: an engine that stops itself names why in its last line, "saguaro ik2: ..." - exit 1 is
            # never the out-of-memory killer, which ends it with SIGKILL)
            hit = next((ln.strip() for ln in reversed(tail.splitlines()) if ln.strip()), "")
            if re.match(r"saguaro[ -][\w.-]+(?: [\w.-]+)?: \S", hit):
                return ("The engine stopped itself with an error, not for a lack of RAM; a fresh engine starts with "
                        f"the next request. Its log line: {hit[:600]} - please report it at "
                        "github.com/ksanislo/saguaro/issues.")
        return ("The usual cause is running out of RAM: Linux then ends the biggest program (check: sudo dmesg | "
                "grep -i -E 'killed process|out of memory'); Windows slows down instead. Close other programs or use a "
                "smaller model (Q2_0 / IQ2_XS).")

    def alive(self) -> bool:
        return not getattr(self, "ended", False) and self.proc.poll() is None

    def _activity(self):
        """(CPU seconds, disk bytes read + written) the engine process has used so far; None without psutil."""
        try:
            import psutil
            p = psutil.Process(self.proc.pid)
            t, io = p.cpu_times(), p.io_counters()
            return t.user + t.system, io.read_bytes + io.write_bytes
        except Exception:  # noqa: BLE001 - no psutil or no access: nothing to decide on
            return None

    def _stall_check(self, heard: float, state: dict) -> str | None:
        """Called while the engine is silent (since `heard`, monotonic): a baseline soon after its last line, and at
        ENGINE_STALL_S of silence the comparison - no CPU, disk or GPU work in all that time: why it is ended."""
        t = time.monotonic()
        age = t - heard
        if "base" not in state:
            state["base"], state["t"], state["next"] = self._activity(), t, ENGINE_STALL_S
            return None
        if state["base"] is None or age < state["next"]:
            return None
        now = self._activity()
        try:
            gpu = bool(self.gpu_busy()) if self.gpu_busy is not None else False
        except Exception:  # noqa: BLE001 - a telemetry hiccup must not decide anything
            gpu = False
        if now is not None and not gpu and engine_frozen(state["base"], now, t - state["t"]):
            return (f"the engine said nothing for {age:.0f} s and used no CPU, disk or GPU in that time, so it was stuck "
                    "and has been ended (SAGUARO_ENGINE_STALL_S sets this, 0 = off)")
        state["base"], state["t"], state["next"] = now, t, age + ENGINE_STALL_S   # working: look again a window later
        return None

    def _end(self, why: str):
        """End a stuck engine now; the next request starts it again (Service.run)."""
        print(f"[saguaro] {why}", flush=True)
        self.ended = self.stalled = True
        try:
            self.proc.kill()
            self.proc.wait(timeout=20)
        except (OSError, subprocess.TimeoutExpired):
            pass

    def exit_code(self):
        try:
            return self.proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            return None

    def restart(self):
        """Start the engine again (the same command) after it died; the new process has its own line queue."""
        try:
            self.proc.kill()
            self.proc.wait(timeout=20)
        except (OSError, subprocess.TimeoutExpired):
            pass
        if self.proc.poll() is None:
            # still running after the kill and the wait - on Windows a child stuck in ExitProcess whose
            # TerminateProcess was refused, still holding the card: starting a second engine here would put
            # two on one card.  Say so (an EngineDied, so every handler answers it with a clean 503), and let
            # a later request try once this one has exited (upstream basalt c9b7991e5; the QFN driver guards
            # the same shape in serve/qfn_engine.py)
            raise EngineDied("the engine is still releasing GPU/RAM; retry starting after it exits")
        wait_gpu_release(self.proc.pid)
        with self._routes_lock:                         # requests still waiting on the dead one: it is gone
            for q in self._routes.values():
                q.put(None)
        info = dict(self.info)
        # The rid counter and the routes go on across the start: __init__ makes a new counter (from 1) and a new
        # table, and a request that comes in while the old ones are still unwinding would then be given the number of
        # one of them - its lines went to THAT request's queue, the request whose number it took popped its entry, and
        # it waited for its own lines for ever, holding its place in the FIFO (four of those under --parallel and no
        # request starts any more, the queue filling with requests nothing ever takes: the engine restart was the
        # trigger, the silent wait the bug).
        rids, routes, routes_lock, sent = self._rids, self._routes, self._routes_lock, self._sent
        ctx = self.max_context
        self.ended = self.stalled = False
        try:
            self.__init__(*self.spawn)
        except Exception:
            # (#351: a start that fails - a GPU that fell off the bus - left max_context 0, so every later request
            #  failed its size check with "exceeds the context (0)" before ensure_engine could try again; the context
            #  stays what it was, the next request starts it again or says why it cannot)
            self.max_context = ctx
            self.info = {**info, **self.info}
            self._rids, self._routes, self._routes_lock, self._sent = rids, routes, routes_lock, sent
            raise
        self._rids, self._routes, self._routes_lock, self._sent = rids, routes, routes_lock, sent
        self.info = {**info, **self.info}

    @property
    def last(self) -> dict:
        """The last DONE's figures.  With several conversations at once (multi), the figures of the request this thread
        runs (#310): requests decoded together finish within a step of each other, and one shared field let a request
        report another's timings and cached tokens.  Each request thread has its own (an empty one until its DONE)."""
        if self.multi:
            t = self._tls
            if not hasattr(t, "last"):
                t.last = {}
            return t.last
        return self._last

    @last.setter
    def last(self, v: dict):
        if self.multi:
            self._tls.last = v
        else:
            self._last = v

    @property
    def reused(self):
        """The RESUME line of the read in flight: the base that read continues from, the engine's own figure - the
        figure Service._sliced's continue line of a resumed low read carries (P124b, where only the QFN driver set
        it: a line-protocol engine that says RESUME - GLM, DS4 with its kept read - reaches it here too).  None
        until the line arrives: an engine that reports no figure over the pipe keeps the numberless wording, and
        generate()/_generate_multi reset it, so no stale figure crosses into the next call.  Multi: this thread's
        request's own (its RESUME was routed to it)."""
        if self.multi:
            return getattr(self._tls, "reused", None)
        return getattr(self, "_reused", None)

    @reused.setter
    def reused(self, v):
        if self.multi:
            self._tls.reused = v
        else:
            self._reused = v

    @staticmethod
    def _pp_read_fields(f):
        """(new_read, read_ms) of a PP line's key=value fields, or (None, None) (PLAN-s5-maya-new-read: GLM, DS4,
        MiniMax and Hy4 append QFN's `new_read=<n> read_ms=<ms>` to their PP lines - this request's tokens read from
        where its read started, never the reused / restored base, over the time that read has actually run, not
        its waits or the other conversations' pieces between).  A line without them - or a figure that cannot
        parse - is an engine before the fields: the caller keeps the pos - reuse fallback."""
        new = ms = None
        for kv in f:
            k, _, v = kv.partition("=")
            try:
                if k == "new_read":
                    new = int(float(v))
                elif k == "read_ms":
                    ms = float(v)
            except ValueError:
                pass
        return new, ms

    def _rhb_reset(self, rid):
        """A request starts on `rid`: its read-beat belt (_rhb) starts over - a solo engine's beats all carry rid=0, so
        a new request whose read has the same `new` as the last one must not keep the last one's done=."""
        belt = getattr(self, "_rhb_belt", None)
        if belt is not None:
            belt.pop(rid, None)

    def _rhb(self, line):
        """`RHB rid=<rid|0> stage=read done=<n> new=<n> reused=<n> pass=<i>/<n> ms=<ms> stage_ms=<ms>
        pos0=<p> chunk=<c>` (PLAN-pa10): the non-QFN engines' live read beat - the same line QFN's driver parses
        (serve/qfn_engine.py's _rhb), printed from inside their chunk loops by the shared helper
        (include/saguaro/program/read_beat.hpp): GLM, DS4/ERNIE, MM3, Hy4, IK2 and Ling, so the web graph follows
        their prompt reads at the beat cadence instead of showing the per-chunk PP lines as bursts.  -> the hb
        dict Service._note_hb takes (the live per-second read rate), or None when the line cannot be parsed.
        done= is belted per read - never decreasing within one, a new read (another rid or another `new`) starts
        the belt over - so a progress callback repeating its figure never walks the server's figure back.  The
        fields are plain integers / floats: int() of the string, no float round-trip; a malformed field reads as
        absent (the chunk-less beats carry pos0=-1 chunk=0: no unit in flight, nothing to share)."""
        kv = dict(x.partition("=")[::2] for x in line.split()[1:] if "=" in x)
        try:
            done, new, reused, ms = int(kv["done"]), int(kv["new"]), int(kv["reused"]), float(kv["ms"])
        except (KeyError, ValueError):
            return None
        rid = 0
        try:
            rid = int(kv.get("rid") or 0)
        except ValueError:
            pass
        belt = getattr(self, "_rhb_belt", None)
        if belt is None:
            belt = self._rhb_belt = {}
        prev = belt.get(rid)
        if not (prev and prev[0] == new):
            prev = None                             # a new read (another `new`): the belt starts over
        if prev:
            done = max(done, prev[1])               # the belt over this read's beats so far
        belt.pop(rid, None)
        belt[rid] = (new, done)
        while len(belt) > 64:                       # (bounded: the rid beaten longest ago goes, as QFN's driver prunes)
            belt.pop(next(iter(belt)))
        try:
            stage_ms = float(kv.get("stage_ms") or 0.0)
        except ValueError:
            stage_ms = 0.0
        entry = {"stage": kv.get("stage") or "read", "done": done, "new": new, "reused": reused, "ms": ms,
                 "stage_ms": stage_ms, "rt": max(0.0, ms - stage_ms), "slot": None, "rid": rid,
                 "t": time.time()}
        pi, slash, pn = kv.get("pass", "").partition("/")
        entry["pass"] = [int(pi), int(pn)] if pi.isdigit() and slash and pn.isdigit() else None
        try:
            entry["chunk"] = max(0, int(kv.get("chunk") or 0))
        except ValueError:
            entry["chunk"] = 0
        try:
            entry["pos0"] = int(kv["pos0"]) if "pos0" in kv else None
        except ValueError:
            entry["pos0"] = None
        return entry

    def _parse_done(self, line):
        f = line.split()
        self.last = {"generated": int(f[1]), "prompt_tokens": int(f[2]), "prompt_ms": float(f[3]),
                     "decode_ms": float(f[4]), "finish": f[5]}
        if len(f) >= 9:                                   # the conversation cache's fields (engine 0.1.3+)
            self.last.update(drafts_accepted=int(f[6]), drafts_offered=int(f[7]), reused=int(f[8]))
        if len(f) >= 11:                                  # decode hit rate fields
            self.last.update(hits=int(f[9]), lookups=int(f[10]))

    def _parse_stat(self, line):
        """STAT key=value ... (the GLM engine, every few tokens): live expert-tier counters for the Monitor."""
        st = {}
        for kv in line.split()[1:]:
            k, _, v = kv.partition("=")
            try:
                st[k] = float(v)
            except ValueError:
                st[k] = v
        st["time"] = time.time()
        self.stat = st
        hist = getattr(self, "stat_history", None)
        if hist is None:
            hist = self.stat_history = collections.deque(maxlen=120)
        hist.append(st)

    IK2_GEN_KEYS = ("temperature", "top_p", "top_k", "seed", "spec")   # all saguaro-ik2 reads on a GEN line

    def gen_keys(self, sampling: dict) -> str:
        """sampling_keys for this engine: saguaro-ik2 gets only the keys it reads (no budget, penalties, Turbo, gt=)."""
        keys = self.sampling_keys(sampling)
        if (getattr(self, "info", None) or {}).get("engine_kind") != "ik2":
            return keys
        out = [w for w in keys.split() if w.partition("=")[0] in self.IK2_GEN_KEYS]
        # its own top_k: up to its 1000 candidates, and 0 is "off" (the other engines' cap of 64 is not its)
        tk = sampling.get("top_k")
        out = [f"top_k={min(tk, 1000)}" if w.startswith("top_k=") else w for w in out
               if not (w.startswith("top_k=") and tk < 1)]
        return "".join(" " + w for w in out)

    @staticmethod
    def sampling_keys(sampling: dict) -> str:
        keys = ""
        t = sampling.get("temperature")
        tb, te = sampling.get("_think_budget"), sampling.get("_think_end")   # the run config's (StrataService.run)
        think = f" think_budget={tb} think_end={te}" if isinstance(tb, int) and isinstance(te, int) and tb > 0 and \
            te >= 0 else ""
        soft, stops = sampling.get("_think_soft"), sampling.get("_think_stops")
        if think and isinstance(soft, int) and soft > 0 and isinstance(stops, str) and stops:
            think += f" think_soft={soft}{stops}"   # (#746: the engine closes at the sentence's end, a prefix of the state)
        # setup's calibration (tools/calibrate.py): engine settings for this request only, measured without a restart
        tune, tune_keys = sampling.get("strata_tune"), ""
        if isinstance(tune, dict):
            for k in ("pcie_frac", "spec_min_p", "spec_cum"):
                v = tune.get(k)
                if isinstance(v, (int, float)) and not isinstance(v, bool) and 0.0 <= float(v) <= 1.0:
                    tune_keys += f" {k}={float(v)!r}"
            sd = tune.get("suffix_draft")   # the DeepSeek engine's prompt lookup beside DSpark: off (0) / on (1)
            if isinstance(sd, int) and not isinstance(sd, bool) and sd in (0, 1):
                tune_keys += f" suffix_draft={sd}"
            ct = tune.get("cpu_threads")   # the GLM engine's CPU lane threads (more: SAGUARO_GLM_CPU_LANE_MAX)
            if isinstance(ct, int) and not isinstance(ct, bool) and ct > 0:
                tune_keys += f" cpu_threads={ct}"
            rc = tune.get("read_chunks")   # ... and the pieces it reads an expert from the SSD in (x3)
            if isinstance(rc, int) and not isinstance(rc, bool) and 1 <= rc <= 16:
                tune_keys += f" read_chunks={rc}"
            mw = tune.get("miss_skip_w")   # the GLM engine's light-miss bar (SAGUARO_GLM_MISS_SKIP_W) for this request
            if isinstance(mw, (int, float)) and not isinstance(mw, bool) and 0.0 <= float(mw) <= 1.0:
                tune_keys += f" miss_skip_w={float(mw)!r}"
            mf = tune.get("miss_skip_from")   # ... and its first layer (SAGUARO_GLM_MISS_SKIP_FROM)
            if isinstance(mf, int) and not isinstance(mf, bool) and 0 <= mf <= 1000:
                tune_keys += f" miss_skip_from={mf}"
            sw = tune.get("spec")   # the GLM engine's DFlash decode: its verify window (the anchor and drafts), 2..16;
            if isinstance(sw, int) and not isinstance(sw, bool) and 1 <= sw <= 16:   # 1: no drafting (the token loop)
                tune_keys += f" spec={sw}"
            sn = tune.get("spec_n_min")   # ... drafts it keeps whatever their confidence
            if isinstance(sn, int) and not isinstance(sn, bool) and 0 <= sn <= 15:
                tune_keys += f" spec_n_min={sn}"
        bias = sampling.get("logit_bias")      # {id: bias}, checked by the handler (logit_bias_of)
        # .9g, not the default :g: the default rounds -99.99999 to -100, which the engine maps to -inf - a hard
        # exclusion, not the heavy suppression asked for (logit_bias.hpp); an explicit -100 still prints -100 and
        # still bans.  The cached engine_key (serve/logit_bias.py) formats the same way - the two sites move together.
        bias_key = (" logit_bias=" + ",".join(f"{int(i)}:{float(b):.9g}" for i, b in sorted(bias.items()))
                    if isinstance(bias, dict) and bias else "")
        penalty_keys = StrataEngine.penalty_keys(sampling)
        if isinstance(t, (int, float)) and not isinstance(t, bool) and float(t) <= 0.0:
            # temperature 0 is greedy: the engine reads temperature=0 as that whatever else the line says, and no other
            # sampler key goes (with only a config's top_p the engine took its sampled path: not deterministic) - but
            # the penalties do: they change the logits greedy picks from (#273: a greedy answer's loops)
            return (" temperature=0" + penalty_keys + think + tune_keys + turbo_live.turbo_keys(sampling) +
                    StrataEngine.projection_key(sampling) + bias_key + StrataEngine.restore_keys(sampling) +
                    StrataEngine.logprob_key(sampling) + StrataEngine.reply_key(sampling))
        if isinstance(t, (int, float)) and float(t) > 0.0:
            keys += f" temperature={float(t)!r}"
        tp = sampling.get("top_p")
        if isinstance(tp, (int, float)) and float(tp) < 1.0:
            keys += f" top_p={float(tp)!r}"
        tk = sampling.get("top_k")
        if isinstance(tk, int) and not isinstance(tk, bool) and tk >= 0:
            # the engine's sampled path keeps at most 64 candidates: 0 ("off") and wider lists get all 64
            keys += f" top_k={tk if 1 <= tk <= 64 else 64}"
        mp = sampling.get("min_p")
        if isinstance(mp, (int, float)) and 0.0 < float(mp) <= 1.0:
            keys += f" min_p={float(mp)!r}"
        keys += penalty_keys
        seed = sampling.get("seed")
        if isinstance(seed, int) and seed > 0:
            keys += f" seed={seed}"
        keys += think + tune_keys + turbo_live.turbo_keys(sampling)
        return (keys + StrataEngine.projection_key(sampling) + bias_key + StrataEngine.restore_keys(sampling) +
                StrataEngine.logprob_key(sampling) +
                StrataEngine.reply_key(sampling))

    @staticmethod
    def penalty_keys(sampling: dict) -> str:
        """The repetition / frequency / presence penalties (llama.cpp's repeat_penalty and repeat_last_n are read as
        repetition_penalty and penalty_last_n): only the ones that change something, and their window with them.  ""
        when none does - the GEN line is then the one it was without them.  The window as llama.cpp's: none given = the
        last 64 tokens, 0 = no penalties, -1 = the whole context - the engines count at most PENALTY_WINDOW_MAX."""
        keys = ""
        pln = sampling.get("penalty_last_n")
        if isinstance(pln, int) and not isinstance(pln, bool) and pln == 0:
            return keys
        rp = sampling.get("repetition_penalty")
        rp_on = isinstance(rp, (int, float)) and float(rp) != 1.0
        pf = sampling.get("frequency_penalty")
        pf_on = isinstance(pf, (int, float)) and float(pf) != 0.0
        pp = sampling.get("presence_penalty")
        pp_on = isinstance(pp, (int, float)) and float(pp) != 0.0
        if rp_on:
            keys += f" penalty_repeat={float(rp)!r}"
        if pf_on:
            keys += f" penalty_freq={float(pf)!r}"
        if pp_on:
            keys += f" penalty_present={float(pp)!r}"
        if rp_on or pf_on or pp_on:
            # a penalty without a window counts over nothing: the engine's default is the last 64 tokens
            if isinstance(pln, int) and not isinstance(pln, bool) and pln > 0:
                keys += f" penalty_last_n={pln}"
            elif pln == -1 and not isinstance(pln, bool):
                keys += f" penalty_last_n={PENALTY_WINDOW_MAX}"
            else:
                keys += " penalty_last_n=64"
        return keys

    @staticmethod
    def restore_keys(sampling: dict) -> str:
        """`marks=<pos>,...`, `tail=<pos>` and `shared=<pos>`: the DeepSeek engine's restore points for this prompt
        (Service.run puts them in `_restore` with SAGUARO_DS4_RESTORE_POINTS; no other engine gets them).  "" without: the
        line as before."""
        pts = sampling.get("_restore")
        if not isinstance(pts, dict):
            return ""

        def pos(v):
            return isinstance(v, int) and not isinstance(v, bool) and v > 0
        marks = [p for p in pts.get("marks") or () if pos(p)]
        tail, shared = pts.get("tail"), pts.get("shared")
        return ((" marks=" + ",".join(str(p) for p in marks) if marks else "") +
                (f" tail={tail}" if pos(tail) else "") + (f" shared={shared}" if pos(shared) else ""))

    @staticmethod
    def logprob_key(sampling: dict) -> str:
        """`logprobs=<n>`: an LP line after each of the request's T lines, n alternatives in each (OpenAI's logprobs /
        top_logprobs, checked by the handler: logprobs_of).  "" when the request does not ask: the line as before."""
        n = logprobs_asked(sampling)
        return f" logprobs={n}" if n is not None else ""

    @staticmethod
    def reply_key(sampling: dict) -> str:
        """`gt=<n>`: the prompt's last n tokens open the reply (prepare) - the engine keeps the conversation's state
        before them, so the next request continues it even when this answer is cancelled or dropped from the history."""
        v = (sampling or {}).get("_gen_tail")
        return f" gt={v}" if isinstance(v, int) and not isinstance(v, bool) and v > 0 else ""

    @staticmethod
    def projection_key(sampling: dict) -> str:
        """`cvec=0|1`: the experimental-speed-projection control vector for this request, when the engine was
        started with one (--control-vector-scaled; an engine without one ignores the key).  Absent = on."""
        on = sampling.get("experimental_speed_projection")
        return f" cvec={int(on)}" if isinstance(on, bool) else ""

    def _read_tick(self, otherwise: float) -> float:
        """The wait for the engine's next line in a request loop: `otherwise`, shortened to READ_TICK_S while
        THIS thread's prompt read is unfinished (P124z).  That is what hands a quiet reader its ticks: the
        read preemption of R122 (Service._sliced, `prio < PRIORITY_HIGH and t0 is None ...`) decides on the
        None ticks this wait yields, and an engine that says nothing of its read for seconds (SAGUARO_DS4_READER
        waiting on the cards, a chunk of a long context) must not put that decision to sleep beside a
        normal request that runs and finishes inside the silence.  The position it reads is exactly what
        Service._read_position looks at (its own lines: _tls.pp on the multi path, _tls.own_pp on the solo
        one and every driver's per-request read), so the two can never disagree on whether a read is open."""
        tls = getattr(self, "_tls", None)
        pp = (getattr(tls, "pp", None) if tls is not None else None) \
            or ((getattr(tls, "own_pp", None) or (None,))[0] if tls is not None else None)
        if isinstance(pp, (tuple, list)) and len(pp) >= 2 and 0 <= pp[0] < pp[1]:
            return min(READ_TICK_S, otherwise)
        return otherwise

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        """Yields token ids, and None as a heartbeat while the engine is quiet (reading a long prompt: every
        READ_TICK_S while that read is unfinished, 10 s otherwise - P124z): the HTTP layer turns it into an
        SSE comment, which keeps clients' watchdogs calm and notices a client that has gone.  A consumer that
        stops early (or `cancel`) makes the engine STOP, so it does not run to max_new."""
        if self.multi:
            yield from self._generate_multi(ids, max_new, sampling, cancel, embeddings)
            return
        self.progress = None
        self.progress_reuse = None       # (P125l) this call's PP lines report their reuse field or they don't
        self.prefill_tok_s_mean = None
        self.reused = None                            # (P124b: this call's own RESUME figure - none carried over)
        if getattr(self, "_tls", None) is not None:   # (this request's own prompt progress: Service._progress)
            self._tls.own_pp = None
        # an image request takes the same sampling keys as text (#75: it used to decode greedily whatever was asked)
        head = f"GENI {int(max_new)}{self.gen_keys(sampling or {})} {embeddings}" if embeddings else \
            f"GEN {int(max_new)}{self.gen_keys(sampling or {})}"
        self._rhb_reset(0)                            # (a solo engine's beats carry rid=0: this read's belt starts over)
        try:
            self.proc.stdin.write(f"{head} {','.join(str(int(t)) for t in ids)}\n")
            self.proc.stdin.flush()
        except (OSError, ValueError):                  # the pipe is gone (or a stop closed it under this request,
            #  PLAN-shutdown-inflight): the engine died (not the client)
            raise EngineDied(f"the engine stopped unexpectedly (exit code {self.exit_code()})") from None
        done = False
        heard, stall = time.monotonic(), {}               # the last line's time; the stall watchdog's samples
        # logprobs: a token is held until its LP line, which the engine writes right after its T line (an engine that
        # writes none for it: the token goes on at the next other line, without them)
        want_lp, lp_wait = logprobs_asked(sampling) is not None, None
        ik2, ik2_stats = (getattr(self, "info", None) or {}).get("engine_kind") == "ik2", None
        try:
            while True:
                try:
                    line = self.lines.get(timeout=self._read_tick(10.0))   # (P124z: a read that says nothing
                    #  of itself still ticks, so a low one beside a running normal is seen - _read_tick)
                except queue.Empty:
                    if lp_wait is not None:
                        t, lp_wait = lp_wait, None
                        yield t
                    if cancel.is_set():
                        return
                    if ENGINE_STALL_S > 0:
                        why = self._stall_check(heard, stall)
                        if why:
                            done = True                   # no STOP and no drain: nothing is listening
                            self._end(why)
                            raise EngineDied(why)
                    yield None
                    continue
                if line is None:
                    done = True
                    raise EngineDied(f"the engine stopped unexpectedly (exit code {self.exit_code()})")
                heard = time.monotonic()
                stall.clear()
                if lp_wait is not None and not line.startswith("LP "):
                    t, lp_wait = lp_wait, None
                    yield t
                if line.startswith("T "):
                    if cancel.is_set():
                        return
                    if want_lp:
                        lp_wait = LpToken(engine_token(line[2:]))
                    else:
                        yield engine_token(line[2:])
                elif line.startswith("LP "):
                    if lp_wait is not None:
                        t, lp_wait = lp_attach(lp_wait, line.split()[1:]), None
                        yield t
                elif line.startswith("PP "):
                    f = line.split()
                    if len(f) >= 3 and f[1].isdigit() and f[2].isdigit():
                        # (read, total, reuse, ms): prompt progress, one per chunk: also a heartbeat (the
                        # lines reset the 10 s wait, so without this a long prompt would send no keep-alives at all).
                        # `reuse` (engines that print the field): what the conversation cache already held,
                        # `ms` the prompt read's own clock - both go to the stream's prompt_progress
                        self.progress = (int(f[1]), int(f[2]),
                                         int(f[5]) if len(f) >= 6 and f[5].isdigit() else 0,
                                         float(f[3]) if len(f) >= 4 else 0.0)
                        self.progress_reuse = int(f[5]) if len(f) >= 6 and f[5].isdigit() else None
                        #  (P125l: kept apart from progress[2] - that one defaults to 0 for a line with no field,
                        #  this one is None there: saguaro-ik2's PP carries it and a resumed read's continuation
                        #  line is its figure, 0 included - a GLM line says nothing)
                        self.prefill_tok_s_mean = float(f[4]) if len(f) >= 5 else None
                        if getattr(self, "_tls", None) is not None:
                            # (PLAN-s5-maya-new-read: a PP line that carries QFN's new_read=/read_ms= (GLM, DS4,
                            #  MiniMax, Hy4) states this request's own read outright - its counted tokens over its own
                            #  running time - and the row and the read window take those, no pos-minus-reuse
                            #  subtraction and no RESUME base. An engine before the fields keeps the fallback.)
                            new, rms = self._pp_read_fields(f[5:])
                            cb = getattr(self._tls, "on_read", None)   # (engine-total read rate: Service._note_read)
                            if new is not None:
                                own = new / (rms / 1000.0) if new and rms and rms > 0 else self.prefill_tok_s_mean
                                self._tls.own_pp = (self.progress, own)
                                if cb:
                                    cb(new, own, False, False, rms if rms and rms > 0 else None)
                            else:
                                self._tls.own_pp = (self.progress, self.prefill_tok_s_mean)
                                if cb:
                                    cb(self.progress[0] - self.progress[2], self.prefill_tok_s_mean)
                    if cancel.is_set():                   # lines reset the 10 s wait, so without this a long prompt
                        return                            # would send no keep-alives at all)
                    yield None
                elif line.startswith("RHB "):             # PLAN-pa10: a reading request's live beat (the same
                    hb = self._rhb(line)                  #  line QFN's driver parses); the hook run() installed
                    cb = getattr(getattr(self, "_tls", None), "on_hb", None)   #  books it (Service._note_hb)
                    if hb is not None and cb:
                        cb(hb)
                    if cancel.is_set():
                        return
                    yield None
                elif line.startswith("STAT "):
                    self._parse_stat(line)
                elif line.startswith("NOTE "):                # what happens to the kept conversations
                    print("[saguaro] " + line[5:].strip(), flush=True)
                elif line.startswith("RESUME "):              # (GLM/DS4, before the read: the base this read goes on
                    f = line.split()                          #  from - its own figure, the continue line's; a figure
                    self.reused = int(f[1]) if len(f) >= 2 and f[1].isdigit() else None   #  that cannot parse is none)
                elif line.startswith("DONE"):
                    self._parse_done(line)
                    self._ik2_done(ik2_stats)
                    done = True
                    return
                elif line.startswith("ERR"):
                    done = True
                    self._done_after_err()        # (maya-ds4 / maya-mm3 end the request with a DONE after it)
                    if ENGINE_ENDS_AFTER_ERR in line:
                        self._wait_end()
                    raise ValueError(line[4:].strip())
                elif ik2 and line.startswith(("decode stats:", "prefill stats:", "prefill sources:")):
                    ik2_stats = ik2_decode_stats(line) or ik2_stats
                    self._ik2_log([line])
        finally:
            if not done:                                  # the consumer stopped early: stop the engine, drain to DONE
                if self.can_pause and os.environ.get("SAGUARO_CANCEL_STOP") != "1":
                    # a cancelled / disconnected request: PAUSE keep, so the engine keeps the conversation (the prompt's
                    # state set aside for the next turn) instead of STOP dropping it and the next prompt re-reading all
                    self.pause(keep=True)
                elif self.can_stop:
                    try:
                        self.proc.stdin.write("STOP\n")
                        self.proc.stdin.flush()
                    except (OSError, ValueError):         # (a stop closed the pipe under this request: nothing to stop)
                        pass
                # Not bounded like the multi one: one conversation shares one line queue, so going on before this
                # request's DONE handed its lines (T ... DONE) to the next request, and every request after it read
                # the one before's answer (a request cancelled 70 s into a long prompt: the engine looks
                # at STOP between the prompt's chunks, and a 32K chunk deep in a long context takes over a minute).
                # The engine is busy with it either way, so the drain waits; only a stuck engine (the stall watchdog,
                # SAGUARO_ENGINE_STALL_S) ends it.  DRAIN_S is when it says so.
                t0 = heard = time.monotonic()
                said, stall = False, {}
                while True:
                    try:
                        line, quiet = self.lines.get(timeout=5), False
                    except queue.Empty:
                        line, quiet = None, True
                    # (looked at on every line too: a prompt's progress lines go on while its chunk is read)
                    if not said and time.monotonic() - t0 >= DRAIN_S:
                        said = True
                        print(f"[saguaro] stopped, and the engine has not said the request ended after {DRAIN_S:.0f} s "
                              "(SAGUARO_DRAIN_S) - it is still working on it (a long prompt is stopped between its "
                              "chunks); waiting for it", flush=True)
                    if quiet:
                        why = self._stall_check(heard, stall) if ENGINE_STALL_S > 0 else None
                        if why:
                            self._end(why)
                            break
                        continue
                    heard = time.monotonic()
                    stall.clear()
                    if line is None:
                        self.lines.put(None)                # (the engine is gone: the next reader hears it too)
                        break
                    if line.startswith("STAT "):
                        self._parse_stat(line)   # the final snapshot can follow EOS or the consumer's last token
                        continue
                    if line.startswith("ERR"):
                        self._done_after_err()
                        break
                    if ik2 and line.startswith(("decode stats:", "prefill stats:", "prefill sources:")):
                        ik2_stats = ik2_decode_stats(line) or ik2_stats   # (an answer that ended at its stop token:
                        self._ik2_log([line])                             #  its last lines are read here)
                        continue
                    if line.startswith("DONE"):
                        self._parse_done(line)
                        self._ik2_done(ik2_stats)
                        if said:
                            print(f"[saguaro] the stopped request ended after {heard - t0:.0f} s", flush=True)
                        break

    def _wait_end(self):
        """An engine that ends after its ERR (saguaro-ik2's GPU failure in a request): its exit awaited here, still
        holding the request's place, so the next request finds it ended and starts a fresh one (ensure_engine) instead
        of writing to the one on its way out."""
        try:
            self.proc.wait(timeout=15)
        except (subprocess.TimeoutExpired, OSError, AttributeError):
            pass
        self.ended = True

    # How long, after an ERR, the reader waits for the DONE that may follow it: maya-ds4 and maya-mm3 print one right
    # after (in the same flush), the GLM engine none for most errors - so a short wait, not DRAIN_S.
    ERR_DONE_S = 0.5

    def _done_after_err(self):
        """After an ERR (single stream): take the DONE the engine may print after it, so the next request does not read
        that stale DONE as its own end (it returned an empty answer).  STAT / NOTE lines meanwhile are handled; the
        wait ends at another line, at the engine's end or after ERR_DONE_S."""
        end = time.monotonic() + self.ERR_DONE_S
        while True:
            try:
                line = self.lines.get(timeout=max(0.01, end - time.monotonic()))
            except queue.Empty:
                return
            if line is None:
                self.lines.put(None)
                return
            if line.startswith("DONE"):
                return
            if line.startswith("STAT "):
                self._parse_stat(line)
            elif line.startswith("NOTE "):
                print("[saguaro] " + line[5:].strip(), flush=True)
            else:
                return                                  # (not this request's end: dropped, as before)

    def command(self, line: str, expect: str, timeout: float = 60.0) -> str:
        """One control line between requests (the GLM engine's VLEND / VRECLAIM) -> its answer line; ValueError on
        the engine's ERR or no answer.  The caller holds the service's FIFO, so no request is reading the lines."""
        try:
            self.proc.stdin.write(line + "\n")
            self.proc.stdin.flush()
        except (OSError, ValueError):                    # the pipe is gone (or a stop closed it: the caller between
            #  requests hears the engine's end, not a raw ValueError - PLAN-shutdown-inflight)
            raise EngineDied(f"the engine stopped unexpectedly (exit code {self.exit_code()})") from None
        end = time.time() + timeout
        while True:
            try:
                got = self.lines.get(timeout=max(0.1, end - time.time()))
            except queue.Empty:
                raise ValueError(f"the engine did not answer {line.split()[0]}") from None
            if got is None:
                raise EngineDied(f"the engine stopped unexpectedly (exit code {self.exit_code()})")
            if got.startswith(expect):
                return got.strip()
            if got.startswith("ERR"):
                raise ValueError(got[4:].strip())

    def wrap(self):
        """The server is stopping: a request still thinking closes its reasoning at the next token and answers."""
        if (getattr(self, "info", None) or {}).get("engine_kind") == "ik2":   # (saguaro-ik2 has no WRAP: not sent)
            return
        try:
            self.proc.stdin.write("WRAP\n")
            self.proc.stdin.flush()
        except (OSError, ValueError):                    # (the pipe is gone or already closed by a stop: nothing to wrap)
            pass

    def _generate_multi(self, ids, max_new, sampling, cancel, embeddings=None):
        """generate() on an engine that runs several conversations: this request's GEN carries rid=<id>, its lines come
        back through its own queue (_route), and STOP <id> ends it alone."""
        rid = next(self._rids)
        q: queue.Queue = queue.Queue()
        with self._routes_lock:
            self._routes[rid] = q
            self._sent[rid] = [time.monotonic(), False]
        self._tls.rid = rid
        self._tls.pp = None                 # this request's last prompt-progress report (fair reads)
        self.progress = None
        self.progress_reuse = None
        self.prefill_tok_s_mean = None
        self.reused = None                  # (P124b: this request's own RESUME figure, reset per call)
        self._tls.own_pp = None
        keys = self.gen_keys(sampling or {}) + f" rid={rid}"
        head = f"GENI {int(max_new)}{keys} {embeddings}" if embeddings else f"GEN {int(max_new)}{keys}"
        self._rhb_reset(rid)
        done = False
        try:
            try:
                self.proc.stdin.write(f"{head} {','.join(str(int(t)) for t in ids)}\n")
                self.proc.stdin.flush()
            except (OSError, ValueError):                # the pipe is gone (or a stop closed it under this request,
                #  PLAN-shutdown-inflight): the engine died (not the client)
                raise EngineDied(f"the engine stopped unexpectedly (exit code {self.exit_code()})") from None
            heard, stall = time.monotonic(), {}
            # how long a wait before the checks (the engine-wide stall watchdog, this request's own quiet): 10 s, or
            # less when SAGUARO_REQUEST_QUIET_S is set low (so a test - or a tuned server - sees it in its own time)
            poll_s = 10.0 if REQUEST_QUIET_S <= 0 else min(10.0, max(0.2, REQUEST_QUIET_S / 2))
            want_lp, lp_wait = logprobs_asked(sampling) is not None, None   # (as generate(): a token waits for its LP)
            while True:
                try:
                    line = q.get(timeout=self._read_tick(poll_s))   # (P124z: same - a quiet reader's low
                    #  read must still tick while a normal request runs beside it on a free place)
                except queue.Empty:
                    if lp_wait is not None:
                        t, lp_wait = lp_wait, None
                        yield t
                    if cancel.is_set():
                        return
                    if ENGINE_STALL_S > 0:
                        why = self._stall_check(heard, stall)
                        if why:
                            done = True
                            self._end(why)
                            raise EngineDied(why)
                    quiet = time.monotonic() - heard
                    if REQUEST_QUIET_S > 0 and quiet >= REQUEST_QUIET_S:
                        # The engine is alive (the other requests' lines reach them), so silence for this rid is this
                        # request's loss: end it here rather than hold the FIFO place for a line that is not coming.
                        print(f"[saguaro] request {rid}: the engine has said nothing of it for {quiet:.0f} s - stopping it "
                              f"and giving its place in the queue back (SAGUARO_REQUEST_QUIET_S={REQUEST_QUIET_S:.0f})",
                              flush=True)
                        try:
                            self.proc.stdin.write(f"STOP {rid}\n")
                            self.proc.stdin.flush()
                        except (OSError, ValueError):     # (a stop closed the pipe under this request: nothing to stop)
                            pass
                        done = True                        # nothing of its own to drain: later lines are dropped
                        raise ValueError(f"the engine never answered this request ({quiet:.0f} s without a line of "
                                         "its own); it was stopped")
                    yield None
                    continue
                if line is None:
                    done = True
                    raise EngineDied(f"the engine stopped unexpectedly (exit code {self.exit_code()})")
                heard = time.monotonic()
                stall.clear()
                with self._routes_lock:
                    if rid in self._sent:
                        self._sent[rid][1] = True
                f = line.split()
                if lp_wait is not None and not line.startswith("LP "):
                    t, lp_wait = lp_wait, None
                    yield t
                if line.startswith("T "):
                    if cancel.is_set():
                        return
                    if want_lp:
                        lp_wait = LpToken(engine_token(f[2]))
                    else:
                        yield engine_token(f[2])
                elif line.startswith("LP "):
                    if lp_wait is not None:
                        t, lp_wait = lp_attach(lp_wait, f[2:]), None
                        yield t
                elif line.startswith("PP "):
                    if len(f) >= 4 and f[2].isdigit() and f[3].isdigit():
                        self.progress = (int(f[2]), int(f[3]),
                                         int(f[6]) if len(f) >= 7 and f[6].isdigit() else 0,
                                         float(f[4]) if len(f) >= 5 else 0.0)
                        self._tls.pp = self.progress
                        self.prefill_tok_s_mean = float(f[5]) if len(f) >= 6 else None
                        if getattr(self, "_tls", None) is not None:
                            # (PLAN-s5-maya-new-read: same as the solo path - the engine's own new_read=/read_ms=
                            #  when the line carries them, the pos - reuse fallback for an engine before them)
                            new, rms = self._pp_read_fields(f[7:])
                            cb = getattr(self._tls, "on_read", None)   # (engine-total read rate: Service._note_read)
                            if new is not None:
                                own = new / (rms / 1000.0) if new and rms and rms > 0 else self.prefill_tok_s_mean
                                self._tls.own_pp = (self.progress, own)
                                if cb:
                                    cb(new, own, False, False, rms if rms and rms > 0 else None)
                            else:
                                self._tls.own_pp = (self.progress, self.prefill_tok_s_mean)
                                if cb:
                                    cb(self.progress[0] - self.progress[2], self.prefill_tok_s_mean)
                    if cancel.is_set():
                        return
                    yield None
                elif line.startswith("RHB "):             # PLAN-pa10: this request's live beat (_route brought
                    hb = self._rhb(line)                  #  it here, rid-tagged); the hook run() installed books
                    cb = getattr(getattr(self, "_tls", None), "on_hb", None)   #  it (Service._note_hb)
                    if hb is not None and cb:
                        cb(hb)
                    if cancel.is_set():
                        return
                    yield None
                elif line.startswith("RESUME "):        # (this request's RESUME, _route brought it here:
                    self.reused = int(f[2]) if len(f) >= 3 and f[2].isdigit() else None   #  <rid> <reused> - its
                    #  read's own figure, the continue line's (P124b); f[1] is the rid _route routed on)
                elif line.startswith("DONE "):
                    self._parse_done("DONE " + line.split(None, 2)[2])
                    done = True
                    return
                elif line.startswith("ERR "):
                    done = True
                    raise ValueError(line.split(None, 2)[2].strip() if len(f) > 2 else "engine error")
        finally:
            if not done:                                  # the consumer stopped early: stop this request, drain it
                if self.can_pause and os.environ.get("SAGUARO_CANCEL_STOP") != "1":
                    self.pause(keep=True)
                else:
                    try:
                        self.proc.stdin.write(f"STOP {rid}\n")
                        self.proc.stdin.flush()
                    except (OSError, ValueError):             # (a stop closed the pipe under this request: nothing to stop)
                        pass
                # The drain is bounded: an engine that does not honour the STOP (or whose DONE for this rid was
                # already dropped) left this loop waiting for a line that never came, holding the request's place in
                # the FIFO for ever.  Past DRAIN_S: say so, drop the route, and let the next request run.
                end = time.monotonic() + DRAIN_S
                while True:
                    try:
                        line = q.get(timeout=max(0.05, end - time.monotonic()))
                    except queue.Empty:
                        print(f"[saguaro] request {rid}: stopped, and the engine did not say it had ended within "
                              f"{DRAIN_S:.0f} s (SAGUARO_DRAIN_S) - going on; the engine may still be writing it",
                              flush=True)
                        break
                    if line is None or line.startswith("ERR "):
                        break
                    if line.startswith("DONE "):
                        self._parse_done("DONE " + line.split(None, 2)[2])
                        break
            with self._routes_lock:
                if self._routes.get(rid) is q:                # (a restarted engine's table may hold another one)
                    del self._routes[rid]
                self._sent.pop(rid, None)
            self._tls.rid = None

    def waiting_behind(self, seconds: float) -> set:
        """Several conversations: the other requests sent this long ago that have heard nothing yet (no token, no read
        progress) - they wait behind this thread's prompt read."""
        me, now = getattr(self._tls, "rid", None), time.monotonic()
        with self._routes_lock:
            return {r for r, (t, h) in self._sent.items() if r != me and not h and now - t >= seconds}

    def started(self, rids) -> bool:
        """Those requests have heard from the engine (their read began) or are gone."""
        with self._routes_lock:
            return all(r not in self._sent or self._sent[r][1] for r in rids)

    def pause(self, keep: bool = False):
        """End the request in flight at its next step and keep the conversation's state with what it wrote (the
        fair slices: prompt + written tokens then continues with one token to read).  The tokens it still writes
        before its DONE come as usual.  keep (a request's first slice): the engine first sets its prompt's state
        aside for the chat's next turn, whose history does not repeat the answer as written (no reasoning)."""
        rid = getattr(getattr(self, "_tls", None), "rid", None) if self.multi else None
        try:
            if rid is not None:
                self.proc.stdin.write(f"PAUSE {rid}{' keep' if keep else ''}\n")
            else:
                self.proc.stdin.write("PAUSE keep\n" if keep else "PAUSE\n")
            self.proc.stdin.flush()
        except (OSError, ValueError):                     # (a stop closed the pipe under this request: nothing to pause)
            pass

    def stop(self):
        """End the request in flight at its next step (its answer is cut there)."""
        if self.can_stop:
            try:
                self.proc.stdin.write("STOP\n")
                self.proc.stdin.flush()
            except (OSError, ValueError):                 # (a stop closed the pipe already: nothing to stop)
                pass

    def close(self):
        """QUIT, then wait for the engine to end: SAGUARO_ENGINE_QUIT_S seconds (50) - or, once the engine says what its
        exit save holds (`INFO exit_save_s=<s> exit_save_bytes=<n>`, include/saguaro/program/exit_save.hpp; QFN's design),
        that budget plus the time to free the memory it holds (serve/qfn_engine.py release_budget_s, QFN's rule)."""
        wait = float(os.environ.get("SAGUARO_ENGINE_QUIT_S", "50") or 50)
        try:
            if self.can_stop:                           # a request in flight ends at its next step first: QUIT
                self.proc.stdin.write("STOP\n")         # alone lets it run to max_tokens before the engine ends
            self.proc.stdin.write("QUIT\n")
            self.proc.stdin.flush()
            self._ik2_eof()
            end = time.monotonic() + wait
            src = getattr(self, "lines", None)          # after start-up the pump thread owns stdout: read its queue
            while self.proc.poll() is None and time.monotonic() < end:
                if src is not None:
                    try:
                        line = src.get(timeout=max(0.1, min(1.0, end - time.monotonic())))
                    except queue.Empty:
                        continue
                else:
                    line = self.proc.stdout.readline()
                if not line:
                    break
                if line.startswith("NOTE "):
                    print("[saguaro] " + line[5:].strip(), flush=True)
                note = exit_save_note(line)
                if note is not None:
                    end = max(end, time.monotonic() + note["s"] + exit_release_s(self.proc.pid))
                    print(f"[saguaro] stopping: the engine saves its conversations - about {note['bytes'] / 1e9:.1f} "
                          f"GB, waiting up to {end - time.monotonic():.0f} s (its save and freeing its memory)",
                          flush=True)
            wait = max(wait, end - time.monotonic())
            self.proc.wait(timeout=max(0.1, end - time.monotonic()))
        except subprocess.TimeoutExpired:
            print(f"[saguaro] the engine did not end within {wait:.0f} s: stopped", flush=True)
            self.proc.kill()
        except Exception as e:  # noqa: BLE001 - its stdin gone (it had ended already: Ctrl+C reaches it too) or the like
            if self.proc.poll() is None:
                print(f"[saguaro] the engine could not be told to stop ({type(e).__name__}): stopped", flush=True)
                self.proc.kill()


def exit_save_note(line) -> dict | None:
    """An engine's `INFO exit_save_s=<s> exit_save_bytes=<n>` (its exit save's budget) as {"s", "bytes"}; else None."""
    if not isinstance(line, str) or not line.startswith("INFO exit_save_s="):
        return None
    f = dict(kv.partition("=")[::2] for kv in line[5:].split())
    try:
        s, n = float(f.get("exit_save_s") or 0), int(f.get("exit_save_bytes") or 0)
    except ValueError:
        return None
    return {"s": s, "bytes": n} if s > 0 and math.isfinite(s) else None


def exit_release_s(pid: int) -> float:
    """The time the engine takes to free its memory after the save - QFN's rule (serve/qfn_engine.py)."""
    from serve import qfn_engine as QE
    return QE.release_budget_s(QE.process_rss_bytes(pid))


PICTURE_DIR_PREFIXES = ("saguaro-vision-", "saguaro-ds4-pictures-", "saguaro-hy4-pictures-", "saguaro-mm3-pictures-",
                        "saguaro-host-pictures-")   # (host-pictures-141: the model host's IMG1 blobs)
PICTURE_DIR_PID = ".saguaro-pid"       # the server that owns the folder (a second server running at once keeps its own)


def picture_dir(prefix: str) -> Path:
    """A folder in the temp directory for the pictures a server reads (cached by hash while it runs).  It goes when the
    server ends (any way out of main(); #1180) - on tmpfs these folders were RAM that was never given back."""
    d = Path(tempfile.mkdtemp(prefix=prefix))
    with contextlib.suppress(OSError):
        (d / PICTURE_DIR_PID).write_text(str(os.getpid()), encoding="ascii")
    atexit.register(shutil.rmtree, str(d), True)
    return d


def clean_stale_picture_dirs(older_than: float = 86400.0, temp: str | None = None, now: float | None = None) -> int:
    """At start: the picture folders of earlier runs that ended without removing theirs (kill -9, a power cut): only
    ours (the prefixes above), only in the temp directory, only when older than a day and their server is gone.  The
    number removed."""
    root = Path(temp or tempfile.gettempdir())
    now = time.time() if now is None else now
    n = 0
    try:
        entries = list(root.iterdir())
    except OSError:
        return 0
    for d in entries:
        try:
            if not d.name.startswith(PICTURE_DIR_PREFIXES) or d.is_symlink() or not d.is_dir():
                continue
            if now - d.stat().st_mtime < older_than:
                continue
            try:
                pid = int((d / PICTURE_DIR_PID).read_text(encoding="ascii").strip())
            except (OSError, ValueError):
                pid = 0
            if pid and pid != os.getpid():
                try:
                    import psutil
                    if psutil.pid_exists(pid):
                        continue                         # (its server still runs)
                except ImportError:
                    pass
            shutil.rmtree(d, ignore_errors=True)
            n += not d.exists()
        except OSError:
            continue
    return n


def network_path(path: str) -> bool:
    r"""A path to another computer: \\host\share or //host/share (either slash), \\?\UNC\host\..., \\.\UNC\host\...
    or the NT form \??\UNC\host\...  Windows connects to that host at the first look at the path (os.path.isfile is
    enough) and signs in with the user's NTLM credentials.  \\?\ and \??\ name local files too; no client needs them.
    (R7: the QFN engine's loader - serve/qfn_engine.py, from engines/qfn - has had this helper and refused these
    since its own review; the shared server's Vision.load reads the same paths a request names, so it refuses them
    the same way.)"""
    p = path.replace("/", "\\")
    return p.startswith("\\\\") or p.startswith("\\??\\")


class Vision:
    """The resident image encoder: `vision-glm` (llama.cpp mtmd + the mmproj file) reads `ENC <image> <out>`
    and `VID <video> <out>` lines and writes each picture's embeddings (a video: one record per frame); results
    are cached by the source's hash, so a conversation that sends the same picture again (every turn, with most
    clients) encodes it once.

    On demand (start=False, `lend`/`reclaim` set - the GLM engine's VLEND / VRECLAIM): no process until a picture
    needs encoding; the engine first empties the tail of its expert cache on the first GPU and frees it, the encoder
    starts in that memory, and once the request's pictures are encoded (`active()`) it ends and the engine takes the
    memory back.  The decode keeps the whole cache between pictures (~18% faster on Mercury than with the encoder
    resident), for a second or two of start-up per request with new pictures."""

    def __init__(self, cfg: dict, log=None, env: dict | None = None, start: bool = True):
        # (no "model": no text model - Inkling 2's encoder reads its pictures from the mmproj alone)
        args = [cfg["exe"], "--mmproj", cfg["mmproj"]] + (["--model", cfg["model"]] if cfg.get("model") else [])
        vgpu = cfg.get("gpu")
        # "gpu": <n> means GPU <n> - 0 among them (bool is an int in Python: the pin is an int that is not a bool)
        if vgpu is True or (isinstance(vgpu, int) and not isinstance(vgpu, bool)):
            args.append("--gpu")
        if cfg.get("threads"):
            args += ["--threads", str(cfg["threads"])]
        if cfg.get("max_tokens"):
            args += ["--max-tokens", str(cfg["max_tokens"])]
        if cfg.get("no_pad_resize"):   # Qwen4: pictures stretched to the smart_resize size, not padded (vision-qfn)
            args.append("--no-pad-resize")
        if cfg.get("min_tokens"):      # mtmd's image_min_tokens (Qwen4: 64, its processor's), as QFN's reader passes it
            args += ["--min-tokens", str(cfg["min_tokens"])]
        if cfg.get("no_flash_attn"):   # GLM-5.3's encoder on a GPU: full-precision attention (cosine 0.9997 vs 0.999)
            args.append("--no-flash-attn")
        self.args, self.log, self.env = args, log, env
        self.dir = picture_dir("saguaro-vision-")
        self.proc = None
        self.lend = self.reclaim = None   # on demand: callables (the engine's VLEND / VRECLAIM), wired by main()
        # on demand without lending (Inkling 2): a callable, True when the GPU's free memory holds the encoder now -
        # it then starts there, else on the CPU (no GPU visible, `cpu_threads`); it ends after the request's pictures
        self.room = None
        self.cpu_threads = 0
        self.on_gpu = None                # (where the last on-demand start ran: True GPU, False CPU)
        self.owed = False                 # the engine's memory is not back yet (a reclaim that kept failing)
        self.lock = threading.RLock()
        self.cache: dict[str, tuple[Path, int]] = {}
        # P3 item 10 (MEM-13): the tower's maximum input, as a pixel budget.  Every picture is scaled down to it
        # before the encode (scale_to_tower), so the encoder's worst-case loan is the stored peak at THIS input -
        # known at load, not per picture.  The config's "max_pixels" wins, else its "max_tokens" on the tower's
        # patch grid; None when it names neither (the tower sizes the picture itself, nothing for the server to bound).
        self.max_pixels = vision_scale.tower_max_pixels(max_tokens=cfg.get("max_tokens"),
                                                        explicit=cfg.get("max_pixels"))
        self.last_picture_wh = None                # the (w, h) the last encode scaled to (the overrun's picture_wh)
        if start:
            self._start()

    def _start(self):
        if self.lend is not None:
            self.settle()
            self.lend()
        args, env = self.args, self.env
        if self.room is not None:
            where = self.room()                           # (True / False, or the GPU's number: Inkling 2 on two cards)
            self.on_gpu = where is not False and where is not None
            if self.on_gpu and where is not True:
                env = dict(env if env is not None else os.environ, CUDA_VISIBLE_DEVICES=str(int(where)))
            print("[saguaro] images: reading the pictures on " +
                  (("the GPU" if where is True else f"GPU {int(where)}") if self.on_gpu else "the CPU"), flush=True)
            if not self.on_gpu:
                args = [x for x in args if x != "--gpu"] + \
                    (["--threads", str(self.cpu_threads)] if self.cpu_threads and "--threads" not in args else [])
                env = dict(env if env is not None else os.environ, CUDA_VISIBLE_DEVICES="")
        try:
            self.proc = subprocess.Popen(args + (["--no-warmup"] if self.lend is not None or self.room is not None
                                                 else []),
                                         stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                         stderr=self.log or subprocess.DEVNULL, text=True, encoding="utf-8",
                                         bufsize=1, env=env)
            track_spawned(self.proc)
            line = self.proc.stdout.readline()
            if not line.startswith("READY"):
                raise RuntimeError("the vision encoder did not start: " + line.strip())
        except Exception:
            self._stop()
            raise

    def _stop(self):
        if self.proc is not None:
            try:
                self.proc.stdin.write("QUIT\n")
                self.proc.stdin.flush()
                self.proc.wait(timeout=10)
            except Exception:
                self.proc.kill()
                self.proc.wait()
            self.proc = None
        if self.reclaim is not None:
            self.owed = True
            for _ in range(40):          # the driver frees an ended process's memory within moments
                if self.settle():
                    return
                time.sleep(0.25)
            print("[saguaro] the vision encoder's GPU memory is not back yet: prompts are read token by token until "
                  "it is", flush=True)

    def settle(self) -> bool:
        """The engine takes back the memory an earlier encode borrowed (true when nothing is owed)."""
        if not self.owed:
            return True
        try:
            self.reclaim()
            self.owed = False
        except ValueError:
            pass
        return not self.owed

    @contextlib.contextmanager
    def active(self):
        """The request's pictures are encoded inside: an on-demand encoder ends at the exit and the engine has its
        memory back before the request runs."""
        with self.lock:
            try:
                yield self
            finally:
                if (self.lend is not None or self.room is not None) and self.proc is not None:
                    self._stop()

    @staticmethod
    def load(source: str) -> bytes:
        if source.startswith("data:"):
            return base64.b64decode(source.split(",", 1)[1])
        if source.startswith(("http://", "https://")):
            req = urllib.request.Request(source, headers={"User-Agent": "maya"})
            limit = body_limit()                    # (R7: a request body may not exceed this either; reading
            with urllib.request.urlopen(req, timeout=60) as r:   #  an URL of any size into RAM until the PC
                parts, total = [], 0                              #  stops was a DoS the body limit denies)
                while True:
                    piece = r.read(1 << 20)
                    if not piece:
                        return b"".join(parts)
                    parts.append(piece)
                    total += len(piece)
                    if total > limit:
                        raise ValueError(f"the downloaded media is larger than {limit >> 20} MiB "
                                         "(SAGUARO_MAX_BODY_MIB raises the limit)")
        path = source[7:] if source.startswith("file://") else source
        # (R7: refuse a path that names another computer before anything looks at it: on Windows even
        #  os.path.isfile connects to \\host\share and signs in there with this PC's NTLM credentials -
        #  an arbitrary host a request names.  serve/qfn_engine.py's loader refuses them the same way.)
        host = re.split(r"[/\\]", path, maxsplit=1)[0] if source.startswith("file://") else ""
        if network_path(path) or host and not re.fullmatch(r"[A-Za-z]:|localhost", host, re.IGNORECASE):
            raise ValueError("an image file must be on this computer: network paths (\\\\host\\share, "
                             "//host/share, file://host/...) are not read")
        if path and os.path.isfile(path):
            try:
                return Path(path).read_bytes()
            except OSError as e:                    # (a picture that vanished mid-request is a 400, as in QFN's)
                raise ValueError(f"the image could not be read from {path} ({e})") from None
        raise ValueError("an image must be a data: URL, an http(s) URL or a local file path")

    @staticmethod
    def normalize(data: bytes) -> bytes:
        """The formats vision-glm's decoder (stb_image) reads pass through; anything else is converted to PNG."""
        if data[:3] == b"\xff\xd8\xff" or data[:8] == b"\x89PNG\r\n\x1a\n" or data[:2] == b"BM" or \
                data[:6] in (b"GIF87a", b"GIF89a"):
            return data
        try:
            import io
            from PIL import Image
        except ImportError:
            raise ValueError("this image format needs Pillow (python -m pip install pillow); JPEG, PNG, BMP and "
                             "GIF work without it") from None
        try:
            im = Image.open(io.BytesIO(data))
            im.load()
        except Exception as e:
            raise ValueError(f"the image could not be read ({e})") from None
        if im.mode in ("RGBA", "LA", "P") and "transparency" in im.info or im.mode in ("RGBA", "LA"):
            im = im.convert("RGBA")
            bg = Image.new("RGB", im.size, (255, 255, 255))   # transparent areas become white, not black
            bg.paste(im, mask=im.split()[-1])
            im = bg
        elif im.mode != "RGB":
            im = im.convert("RGB")
        out = io.BytesIO()
        im.save(out, format="PNG")
        return out.getvalue()

    def encode(self, source: str) -> tuple[Path, int]:
        """-> (embeddings file, number of image tokens)."""
        data = self.normalize(self.load(source))
        # P3 item 10 (MEM-13): scale the picture down to the tower's maximum input before the encode, so the
        # encoder never sees more than the input its stored peak was measured at (the loan the load plans).  A
        # picture already inside the budget passes through untouched (the cache key is then exactly what it was).
        data, _w, _h = vision_scale.scale_to_tower(data, self.max_pixels)
        self.last_picture_wh = (_w, _h) if _w else None   # (the overrun's picture_wh: what the encoder was given)
        key = hashlib.sha256(data).hexdigest()[:32]
        with self.lock:
            if key in self.cache:
                if self.cache[key][0].is_file():
                    return self.cache[key]
                del self.cache[key]
            if self.proc is None:
                self._start()
            img, out = self.dir / f"{key}.img", self.dir / f"{key}.sve"
            img.write_bytes(data)
            self.proc.stdin.write(f"ENC {img} {out}\n")
            self.proc.stdin.flush()
            line = self.proc.stdout.readline().strip()
            img.unlink(missing_ok=True)
            if not line.startswith("OK"):
                raise ValueError("the image could not be read: " + (line[4:] if line.startswith("ERR") else
                                                                     "the vision encoder stopped"))
            self.cache[key] = (out, int(line.split()[1]))
            if len(self.cache) > 64:                                   # oldest first
                old = next(iter(self.cache))
                self.cache.pop(old)[0].unlink(missing_ok=True)
            return self.cache[key]

    VIDEO_FPS = 4.0                                        # (llama.cpp's mtmd default: the frames a second it reads)

    @staticmethod
    def video_container(data: bytes) -> str | None:
        """The container a video's first bytes name - MP4 / MOV, WebM / MKV or AVI - else None.  Only those reach
        ffmpeg: anything else (a playlist is text) could make it open other files or URLs while it reads."""
        if data[4:8] in (b"ftyp", b"moov", b"mdat", b"wide", b"free", b"skip"):
            return "mp4"
        if data[:4] == b"\x1a\x45\xdf\xa3":
            return "webm"
        if data[:4] == b"RIFF" and data[8:12] == b"AVI ":
            return "avi"
        return None

    @staticmethod
    def video_seconds(path: Path) -> float | None:
        """A video file's duration by ffprobe (files only - no other protocol), None when it does not say."""
        try:
            r = subprocess.run(["ffprobe", "-v", "error", "-protocol_whitelist", "file", "-show_entries",
                                "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
                               capture_output=True, text=True, timeout=30)
            return float(r.stdout.strip().splitlines()[0]) if r.returncode == 0 and r.stdout.strip() else None
        except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
            return None

    def encode_video(self, source: str) -> tuple[Path, list[int]]:
        """-> (embeddings file, the frames' token counts), one SVE1 record per frame."""
        import shutil
        if not (shutil.which("ffmpeg") and shutil.which("ffprobe")):
            raise ValueError("videos need ffmpeg and ffprobe on this PC (Linux: sudo apt install ffmpeg; Windows: winget "
                             "install Gyan.FFmpeg; macOS: brew install ffmpeg), then restart Saguaro")
        data = self.load(source)
        if self.video_container(data) is None:
            raise ValueError("this video's format is not one Saguaro reads: send MP4, MOV, WebM, MKV or AVI")
        key = hashlib.sha256(data).hexdigest()[:32]
        with self.lock:
            if key in self.cache:
                if self.cache[key][0].is_file():
                    return self.cache[key]
                del self.cache[key]
            vid, out = self.dir / f"{key}.vid", self.dir / f"{key}.sve"
            vid.write_bytes(data)
            # a long video is many frames (every one an image's tokens): refused before it is decoded
            limit = max(1, int(os.environ.get("SAGUARO_VIDEO_MAX_FRAMES", "240") or 240))
            seconds = self.video_seconds(vid)
            if seconds is not None and seconds * self.VIDEO_FPS > limit:
                vid.unlink(missing_ok=True)
                raise ValueError(f"the video is {seconds:.0f} s long: {seconds * self.VIDEO_FPS:.0f} frames at "
                                 f"{self.VIDEO_FPS:g} a second, more than the {limit} Saguaro reads (SAGUARO_VIDEO_MAX_FRAMES "
                                 f"sets it; every frame takes an image's share of the context)")
            if self.proc is None:
                self._start()
            self.proc.stdin.write(f"VID {vid} {out}\n")
            self.proc.stdin.flush()
            line = self.proc.stdout.readline().strip()
            vid.unlink(missing_ok=True)
            if not line.startswith("OK"):
                raise ValueError("the video could not be read: " + (line[4:] if line.startswith("ERR") else
                                                                     "the vision encoder stopped"))
            # the frames' token counts come from the record headers: int32 {magic, n_tokens, nx, ny, n_embd} each
            counts = []
            with open(out, "rb") as f:
                while hdr := f.read(20):
                    magic, n, _, _, n_embd = struct.unpack("<5i", hdr)
                    if magic != 0x31455653 or n_embd <= 0:
                        raise ValueError("not an SVE1 embeddings file")
                    counts.append(n)
                    f.seek(n * n_embd * 4, 1)
            self.cache[key] = (out, counts)
            if len(self.cache) > 64:                                   # oldest first
                old = next(iter(self.cache))
                self.cache.pop(old)[0].unlink(missing_ok=True)
            return self.cache[key]

    def close(self):
        if self.proc is not None:
            try:
                self.proc.stdin.write("QUIT\n")
                self.proc.stdin.flush()
                self.proc.wait(timeout=10)
            except Exception:
                self.proc.kill()
        shutil.rmtree(self.dir, ignore_errors=True)    # (#1180: the pictures it kept go with the server)


def ram_available_bytes() -> int | None:
    """The RAM this process may still use (PLAN-ctx-bar-unbacked): MemAvailable under this process's cgroup limits -
    tools/host_mem.py's rule, the one every RAM reading the setup and the dashboard take - or None when the host
    figure cannot be read (the caller then claims nothing)."""
    try:
        from host_mem import host_ram_available_bytes
        return host_ram_available_bytes()
    except (ImportError, OSError):                      # (no tools/ on the path, no /proc/meminfo: unknown)
        return None


def gpu_free_bytes(gpu: int) -> int | None:
    """The free memory of NVIDIA GPU `gpu` (nvidia-smi's numbering) now, or None when nvidia-smi cannot say."""
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits", "-i", str(gpu)],
                           capture_output=True, text=True, timeout=20)
        return int(r.stdout.strip().splitlines()[0]) << 20 if r.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired, ValueError, IndexError):
        return None


def amd_gpu_free_bytes(gpu: int, sysfs: str | None = None, meminfo: str = "/proc/meminfo") -> int | None:
    """The free memory of AMD GPU `gpu` (HIP's numbering, Linux) now: its VRAM's, as the amdgpu driver says
    (mem_info_vram_total / _used); on an APU whose memory is the RAM (a carve-out under 8 GiB beside a larger GTT)
    what MemAvailable leaves beyond the max(8 GiB, 10% of the RAM) the engines keep free.  None when it does not read."""
    from serve import telemetry   # (its KFD -> render node numbering, as the Monitor reads the cards)

    def num(path):
        try:
            with open(path, encoding="utf-8") as f:
                return int(f.read().strip())
        except (OSError, ValueError):
            return None
    dev = telemetry.amd_device_dir(gpu, sysfs)
    if not dev:
        return None
    total, used = num(os.path.join(dev, "mem_info_vram_total")), num(os.path.join(dev, "mem_info_vram_used"))
    gtt = num(os.path.join(dev, "mem_info_gtt_total"))
    if total is not None and total < (8 << 30) and gtt is not None and gtt > total:
        try:
            with open(meminfo, encoding="utf-8") as f:
                kb = {k: int(v.split()[0]) for k, v in (line.split(":", 1) for line in f if ":" in line)
                      if k in ("MemTotal", "MemAvailable")}
            margin = max(8 << 30, kb["MemTotal"] * 1024 // 10)
            return max(0, kb["MemAvailable"] * 1024 - margin)
        except (OSError, ValueError, KeyError):
            return None
    return total - used if total is not None and used is not None else None


def vision_plan(cfg: dict, env: dict, cache_file: Path):
    """(vision config, the encoder's environment, on demand?, footprint, the ENGINE's environment) for a config with
    pictures.  The one place the engine's environment gets its picture-related keys (the GLM engine's lend size; the
    server and the bench both start the engine from it).  maya-ik2 lends no memory and plans none for pictures: its
    start - context, cache, drafter - is the same with pictures on or off; the encoder takes what is free when a
    picture arrives, else the CPU."""
    vcfg = cfg.get("vision") or None
    venv = dict(env)
    # the encoder's GPU: "gpu": true is the engine's first card as before, "gpu": <n> pins it to card n
    # (nvidia-smi's number): on a second card the encoder's ~2 GB come off that card instead of off the
    # expert pool of the model's own card (where VLEND would have to empty its tail for every picture)
    vgpu = vcfg.get("gpu") if vcfg else None
    vdev = vgpu if isinstance(vgpu, int) and not isinstance(vgpu, bool) else None
    if vcfg and (vdev is not None or vgpu) and cfg.get("backend") != "metal":
        vis = vdev if vdev is not None else (gpu_list(cfg) or [None])[0]
        if vis is not None:   # CUDA_DEVICE_ORDER=PCI_BUS_ID in child_env keeps nvidia-smi's numbering
            venv["HIP_VISIBLE_DEVICES" if cfg.get("backend") == "hip" else "CUDA_VISIBLE_DEVICES"] = str(vis)
    # the GLM engine lends the encoder the tail of its expert cache while it encodes, sized by what the encoder
    # measured on this GPU ("resident": true keeps the encoder running beside the model, holding its VRAM)
    # (Metal: one memory shared with the engine, which answers ERR to VLEND / VRECLAIM: the encoder stays resident)
    # (a pinned card: the lending frees the pool on the engine's own card, which the encoder does not run on
    # there, so a pinned encoder is resident; pinned to the engine's first card, it still lends as before)
    on_demand = (bool(vcfg) and (vdev is not None or vgpu) and not vcfg.get("resident")
                 and cfg.get("backend") != "metal"
                 and (vdev is None or vdev == (gpu_list(cfg) or [None])[0]))
    engine_env, fp = env, None
    if on_demand:
        fp = vision_footprint(vcfg, venv, cache_file, (gpu_list(cfg) or [0])[0])
        if fp is None:
            vcfg, on_demand = dict(vcfg, gpu=False), False
        else:
            vcfg = dict(vcfg, max_tokens=fp[0])
            if models.family(cfg) != "ik2":
                engine_env = dict(env, SAGUARO_GLM_VISION_LEND_MB=str((fp[1] >> 20) + 1))
    return vcfg, venv, bool(on_demand), fp, engine_env


def engine_environment(cfg: dict, cache_file: Path) -> dict:
    """The environment the engine is started with for this config: child_env plus the picture keys."""
    return vision_plan(cfg, child_env(cfg), cache_file)[4]


def vision_footprint(vcfg: dict, env: dict, cache_file: Path, gpu: int) -> tuple[int, int] | None:
    """(image token cap, bytes) for the on-demand vision encoder on THIS machine's first GPU: measured once by
    `vision-glm --measure` (before the model loads, so the GPU is otherwise idle) and cached per encoder file, cap
    and GPU.  A cap the config does not set is the largest of 4096 / 2048 / 1024 image tokens whose footprint stays
    within 15% of the card (a 32 GB card keeps 4096, an 8-12 GB card gets 1024).  None: no GPU to measure on, or
    no measurement (the encoder failed or printed no well-formed MEM line)."""
    try:
        cache = json.loads(cache_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        cache = {}
    if not isinstance(cache, dict):                     # a hand-edited or damaged file: measured again
        cache = {}
    st = Path(vcfg["mmproj"]).stat()
    caps = [int(vcfg["max_tokens"])] if vcfg.get("max_tokens") else [4096, 2048, 1024]
    for i, cap in enumerate(caps):
        key = vision_cache_key(vcfg, gpu, cap, st)
        m = cache.get(key)
        if not isinstance(m, dict) or not all(isinstance(m.get(k), int) and m[k] > 0 for k in ("bytes", "total")):
            m = None
        if m is None:
            args = [vcfg["exe"], "--mmproj", vcfg["mmproj"]] + \
                (["--model", vcfg["model"]] if vcfg.get("model") else []) + \
                ["--gpu", "--max-tokens", str(cap), "--measure"] + (["--no-flash-attn"] if vcfg.get("no_flash_attn") else [])
            print(f"[saguaro] images: measuring the vision encoder on this GPU ({cap} image tokens) ...", flush=True)
            try:
                r = subprocess.run(args, capture_output=True, text=True, timeout=600, env=env)
                # only a measurement that ran to its end (an encoder whose warm-up failed exits 1 without one)
                f = next((l.split() for l in r.stdout.splitlines() if l.startswith("MEM ")), None) \
                    if r.returncode == 0 else None
            except (OSError, subprocess.TimeoutExpired):
                f = None
            if f is None or len(f) != 4 or not all(x.isdigit() for x in f[1:]) or int(f[3]) == 0:
                return None
            # its weights and work buffers, the context this process had (and whatever else used the card then -
            # the safe side), and 256 MB of slack
            m = cache[key] = {"bytes": int(f[1]) + int(f[2]) + (256 << 20), "total": int(f[3])}
            try:
                cache_file.write_text(json.dumps(cache, indent=1), encoding="utf-8")
            except OSError:
                pass
        if len(caps) == 1 or m["bytes"] <= 0.15 * m["total"] or i == len(caps) - 1:
            return cap, int(m["bytes"])
    return None


def vision_cache_key(vcfg: dict, gpu: int, cap: int, st=None) -> str:
    """The vision-memory.json key a measurement is stored under: the mmproj file (path, size, mtime), the card it was
    measured on, the image-token cap, and whether flash attention was off.  One builder so the load's loan reader and
    the overrun's peak raiser name the very same entry the measurement wrote."""
    if st is None:
        st = Path(vcfg["mmproj"]).stat()
    return (f"{Path(vcfg['mmproj']).resolve()}|{st.st_size}|{int(st.st_mtime)}|gpu{gpu}|cap{cap}|"
            f"fa{0 if vcfg.get('no_flash_attn') else 1}")


def vision_max_cap(vcfg: dict) -> int:
    """The tower's maximum input, as the image-token cap its peak is planned at: the config's "max_tokens" when it
    names one, else the largest cap the encoder is measured at (4096)."""
    return int(vcfg["max_tokens"]) if vcfg.get("max_tokens") else 4096


def vision_loan_mib(vcfg: dict | None, cache_file: Path, gpu: int) -> int | None:
    """The planned vision loan in MiB: the peak MEASURED and STORED in vision-memory.json at the tower's maximum
    input (MEM-13, D-031) - the worst case the load plans and the planner counts.  None when there is no vision
    config or no stored measurement at that input (nothing to plan yet; the first encode measures it)."""
    if not vcfg or not vcfg.get("mmproj"):
        return None
    try:
        cache = json.loads(cache_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(cache, dict):
        return None
    try:
        m = cache.get(vision_cache_key(vcfg, gpu, vision_max_cap(vcfg)))
    except OSError:
        return None
    if isinstance(m, dict) and isinstance(m.get("bytes"), int) and m["bytes"] > 0:
        return m["bytes"] >> 20
    return None


def vision_loan_args(vcfg: dict | None, cache_file: Path, gpu: int) -> list[str]:
    """The engine's argv piece that exposes the planned loan at load (P3 item 10, coordinated with p3-plan-at-load):
    `--vision-loan-mib <n>`, the stored peak at the tower's maximum input - the one number the planner counts
    (CTX-3).  Empty when there is no measured loan to expose."""
    mib = vision_loan_mib(vcfg, cache_file, gpu)
    return ["--vision-loan-mib", str(mib)] if mib is not None else []


def scale_elastic_vision(vision, vcfg: dict) -> None:
    """P3 item 10 (MEM-13): bound the QFN elastic reader's pictures at the tower's maximum input.  serve/qfn_engine.py
    is that reader's source and the server does not hand-edit it, so its scaling rides here: the budget - the config's
    explicit "max_pixels" when it names one, else the reader's own image-token limit on the tower's 28x28 grid - becomes
    the reader's `max_pixels`, and Service.prepare scales every picture to it before the reader's encode sees it (the
    one helper, vision_scale.scale_to_tower).  The reader then never runs above the input its stored peak was measured
    at, and `last_picture_wh` (what the overrun line names) starts unset."""
    vision.max_pixels = vision_scale.tower_max_pixels(max_tokens=getattr(vision, "max_tokens", None),
                                                      explicit=vcfg.get("max_pixels"))
    vision.last_picture_wh = None


def vision_read_cache(cache_file: Path) -> dict:
    """vision-memory.json as a dict ({} when it is missing, unreadable or damaged: a measurement is taken again)."""
    try:
        cache = json.loads(cache_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return cache if isinstance(cache, dict) else {}


def vision_raise_peak(cache_file: Path, peak_key: str, used_mib: int) -> int | None:
    """Raise the stored peak of one vision-memory.json entry to `used_mib` (MEM-13: an overrun means the measurement
    was wrong, so the next load plans the measured one).  Only ever up - a smaller measurement never lowers it.
    -> the peak the entry holds after the call, in MiB: `used_mib` when this call raised it, the stored one when the
    file was already at or above (so a caller's in-memory peak moves up to the stored one and never drifts below it),
    None when there is nothing to raise (no key, no measured use) or the file could not be written."""
    if not peak_key or used_mib <= 0:
        return None
    cache = vision_read_cache(cache_file)
    new_bytes = int(used_mib) << 20
    m = cache.get(peak_key)
    if isinstance(m, dict) and isinstance(m.get("bytes"), int) and m["bytes"] >= new_bytes:
        return m["bytes"] >> 20                          # already at or above: nothing to raise, the stored peak stands
    if not isinstance(m, dict):
        # an entry created by a raise (the measurement was lost): total is the raised peak itself - the card held at
        # least that much - so the entry passes vision_footprint's validity check (bytes>0 AND total>0) and the next
        # load plans the raised peak instead of measuring again and overwriting it (MEM-13: the next load plans it)
        m = {"bytes": new_bytes, "total": new_bytes}
        cache[peak_key] = m
    m["bytes"] = new_bytes
    try:
        cache_file.write_text(json.dumps(cache, indent=1), encoding="utf-8")
        return int(used_mib)
    except OSError:
        return None


def vision_overrun(used_mib: int, loan_mib: int | None, picture_wh, *, proc: str = "",
                   cache_file: Path | None = None, peak_key: str | None = None,
                   send_vover=None, log=None) -> dict:
    """One encode whose measured use passed the planned vision loan (MEM-13, D-026, D-031; ARCH 5.8).

    The loan is the stored peak at the tower's maximum input, so an overrun means that measurement was wrong (a
    driver or tower change).  The server owns the vision process and its telemetry, so it:
      - logs the overrun and lets the caller count it (saguaro_vision_overrun_total),
      - absorbs the excess through the engine - send_vover gets `VOVER <excess MiB>`, which the engine's give-way
        table takes in order (p3-vision-loan-engine) - and
      - raises the stored peak in vision-memory.json to the measured one, so the next load plans it.
    An encode wanting more than ~2x the stored peak is a probable vision bug, not a measurement: it is flagged
    `vision.suspect_bug{proc, loan, used, picture_wh}` and the stored peak is NOT raised (the excess is still
    absorbed - the memory is physically in use).  The encode is NEVER stopped for any of this.

    -> {"overrun", "excess_mib", "suspect", "peak_raised", "new_peak_mib", "vover_mib"} saying what happened
    (new_peak_mib is the peak the entry holds after the call: the measured one when this call raised it, the stored
    one when the file was already at or above - so a caller's in-memory peak never drifts below the stored one)."""
    used_mib = int(used_mib or 0)
    loan_mib = int(loan_mib or 0)
    wh = tuple(picture_wh) if picture_wh else (0, 0)
    out = {"overrun": False, "excess_mib": 0, "suspect": False, "peak_raised": False,
           "new_peak_mib": None, "vover_mib": None}
    if loan_mib <= 0 or used_mib <= loan_mib:
        return out                                     # no loan planned, or the encode fit inside it
    out["overrun"] = True
    out["excess_mib"] = used_mib - loan_mib
    out["suspect"] = used_mib > 2 * loan_mib
    say = log or (lambda msg: print(msg, flush=True))
    say(f"[saguaro] vision.loan_overrun{{proc={proc}, loan={loan_mib}, used={used_mib}, "
        f"picture_wh={wh[0]}x{wh[1]}}}: the encoder used {used_mib - loan_mib} MiB past its {loan_mib} MiB loan")
    if out["suspect"]:
        say(f"[saguaro] vision.suspect_bug{{proc={proc}, loan={loan_mib}, used={used_mib}, "
            f"picture_wh={wh[0]}x{wh[1]}}}: more than 2x the stored peak - a probable vision bug, not a measurement; "
            f"the stored peak is not raised")
    else:
        if cache_file is not None and peak_key:
            peak = vision_raise_peak(cache_file, peak_key, used_mib)
            out["peak_raised"] = peak is not None
            out["new_peak_mib"] = peak
    if send_vover is not None and out["excess_mib"] > 0:
        out["vover_mib"] = out["excess_mib"]
        try:
            send_vover(f"VOVER {out['excess_mib']}")
        except Exception as e:                         # noqa: BLE001 - an absorbed overrun never breaks the encode
            say(f"[saguaro] vision: the VOVER line did not reach the engine ({e}); the encode carries on")
    return out


trained_context = models.trained_context            # (the context a model was trained for: serve/models.py)
trained_context_ds4 = models.trained_context_ds4


gpu_list = CV.gpu_list                               # (the config's "gpu" as a list: tools/config_values.py)


def engine_args(cfg: dict) -> list[str]:
    """The engine's arguments: the config's, and with several GPUs the layer split across them ("layer_split" in the
    config: "auto" by default, or the first layer of each later GPU's share, e.g. "18" or "16,32")."""
    args = list(cfg["args"])
    # (saguaro-ik2 deals its layers itself, --gpus, and so does saguaro-ling: both stop at a flag they do not know)
    if len(gpu_list(cfg)) > 1 and "--layer-split" not in args and maya_quants.family_of(cfg) not in ("ik2", "ling"):
        args += ["--layer-split", str(cfg.get("layer_split") or "auto")]
    return args


def ik2_draft_ids(cfg: dict) -> Path | None:
    """The requests saguaro-ik2 times its --drafting auto on (SAGUARO_IK2_DRAFT_IDS): IK2_DRAFT_QS in the model's own
    chat template with thinking off (the last with IK2_DRAFT_TOOL offered), a line of token ids each, written once
    into the data folder.  None: not written - the engine then says it did not measure."""
    tdir = Path(cfg.get("tokenizer") or "")
    vocab, tpl = tdir / "vocab.json", tdir / "chat_template.jinja"
    if not cfg.get("tokenizer") or not vocab.is_file() or not tpl.is_file():
        return None
    try:
        tag = hashlib.md5(vocab.read_bytes() + tpl.read_bytes() + repr(IK2_DRAFT_QS).encode()).hexdigest()[:10]
    except OSError:
        return None
    path = VAR_DIR / f"ik2-draft-ids-{tag}.txt"
    if path.is_file():
        return path
    try:
        import strata_tokenizer as ST
        from serve.frontend import ChatTemplate
        tok, chat = ST.Tokenizer.from_dir(tdir), ChatTemplate(tpl)
        lines = []
        for i, q in enumerate(IK2_DRAFT_QS):
            tools = [IK2_DRAFT_TOOL] if i == len(IK2_DRAFT_QS) - 1 else None
            text = chat.render([{"role": "user", "content": q}], tools=tools, enable_thinking=False,
                               reasoning_effort="none")
            lines.append(",".join(map(str, tok.encode(text, parse_special=True))))
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.stem}.{os.getpid()}.tmp")
        tmp.write_text("# saguaro: requests in the model's chat template, a line each - the answers saguaro-ik2's "
                       "--drafting auto times at its first start on a PC\n" + "\n".join(lines) + "\n", encoding="utf-8")
        os.replace(tmp, path)
        return path
    except Exception:  # noqa: BLE001 - none: the engine drafts without measuring
        return None


def ik2_lt_store(cfg: dict) -> Path | None:
    """saguaro-ik2's measured hipBLASLt picks (AMD, SAGUARO_IK2_LT_STORE): var/<GGUF's name>-lt-picks.txt, so the
    model folder is not written at run time; an lt-picks.txt an earlier version left beside the GGUF is copied in
    first.  None: no var folder (the engine then keeps them beside the GGUF, as before)."""
    args = cfg.get("args") or []
    if "--model" not in args[:-1]:
        return None
    gguf = Path(args[args.index("--model") + 1])
    path = VAR_DIR / f"{gguf.stem}-lt-picks.txt"
    try:
        VAR_DIR.mkdir(parents=True, exist_ok=True)
        old = gguf.parent / "lt-picks.txt"
        if not path.exists() and old.is_file():
            shutil.copyfile(old, path)
    except OSError:
        return None
    return path


# Names 1.4 deleted (p6-delete-names; ref/DELETIONS-FOR-KEN.md): the engines read none of them any more - each is
# pinned to its compiled default (the four behaviour-changing ones) or went with its feature (the DEAD names' doc
# rows).  A config's env or the shell still carrying one is named once at load (child_env's NOTE line, the
# legacy_env_names complaint's kind) instead of being silently ignored.
DELETED_ENV_NAMES = {
    "SAGUARO_ALLOWED_HOSTS": "nothing reads it; this server reads no \"allowed_hosts\" key either (SETTINGS.md)",
    "SAGUARO_DROP_CACHE_ON_EXIT": "nothing reads it; the start's cache hint names the drop_caches command",
    "SAGUARO_GLM_BESIDE_STREAM": "pinned to on: a prompt read beside a decode under --kv-streaming always takes "
                                 "the read's own host copies and residency maps (the engine's opt-out is deleted; "
                                 "read-beside is the host's decision now)",
    "SAGUARO_GLM_CPU_PIN": "the CPU lane pins itself: Linux hosts with two NUMA nodes or more, left to the OS otherwise",
    "SAGUARO_GLM_KDA_GRAPH": "pinned to the compiled default: GLM decode graphs on in CUDA builds unless "
                             "SAGUARO_GLM_DEFER_CPU is set, off in HIP builds",
    "SAGUARO_GLM_MULTI_BOUNDARY": "pinned to 32, the multi-conversation tier-boundary cadence's only value",
    "SAGUARO_KEEP_EMPTY_TURNS": "nothing reads it; an empty completed assistant turn is dropped from the next prompt",
    "SAGUARO_NO_PRESET": "nothing reads or sets it; the start applies the active saved tuning",
    "SAGUARO_OFFLINE": "nothing reads it; the offline policy is the env's offline group and the URL check, not this name",
    "SAGUARO_OWNER_ATTEST_KEY": "nothing reads it; no launch-attestation key env surface exists",
    "SAGUARO_REPLICA_START": "nothing reads it; the config's \"replicas\" engines start together",
    "SAGUARO_REPLY_REUSE": "nothing reads it; no reply-reuse env surface exists",
    "SAGUARO_SM75_Q8G_ROWS": "pinned to 2, the Turing Q8G kernel's rows per warp",
    "SAGUARO_TELEMETRY_KEY": "nothing reads it; this server reads no \"telemetry_read_key\" either (SETTINGS.md)",
}


def legacy_env_names(cfg: dict) -> list:
    """A config's "env" keys the engines no longer read under those names: every key that is NOT SAGUARO_-prefixed
    whose SAGUARO_<key> form is a switch the engines do read (ENGINE_ENV_SWITCHES, generated from the source -
    serve/env_switches.py).  A pre-1.3.2 config (mangonel's DeepSeek hand configs: 25 / 10 keys DS4_*) kept working
    with every such switch silently OFF - DeepSeek's load went 43 s -> 18.6 min (DS4_COPY_DIRECT ignored).  Keys of
    neither kind (CUDA_*, HIP_*, OMP_*, ...) are not these, nor are the old MAYA_* / STRATA_* names
    (tools/saguaro/migrate_configs.py's).  Sorted, for the one start line's list."""
    e = cfg.get("env")
    if not isinstance(e, dict):
        return []
    return sorted(str(k) for k in e
                  if not str(k).startswith("SAGUARO_") and "SAGUARO_" + str(k) in ENGINE_ENV_SWITCHES)


def legacy_env_names_note(cfg: dict) -> str | None:
    """The ONE loud start line for a config whose "env" carries old setting names (legacy_env_names): every key and
    its new name, and the tool that renames them.  The text to print, else None.  Message only."""
    old = legacy_env_names(cfg)
    if not old:
        return None
    name = cfg.get("model_name") or Path(str(cfg.get("exe") or "")).stem or "this config"
    pairs = ", ".join(f"{k} -> SAGUARO_{k}" for k in old)
    return (f"[saguaro] config {name}: {len(old)} settings use old names the engine ignores: {pairs} "
            "(rename them; python3 tools/migrate_env_names.py --write <config> does it, keeping a .bak)")


def child_env(cfg: dict) -> dict:
    """The engine's environment: the CUDA libraries setup installed (pip's nvidia packages, or the toolkit that
    compiled it) first on the library search path."""
    env = dict(os.environ)
    if gpu_list(cfg) and cfg.get("backend") == "hip":   # AMD: numbered as HIP numbers them (setup's KFD order)
        env["HIP_VISIBLE_DEVICES"] = ",".join(str(i) for i in gpu_list(cfg))
    elif gpu_list(cfg) and cfg.get("backend") not in ("metal", "intel"):   # issue #51: the GPU(s) to run on, numbered as nvidia-smi does; CUDA's
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"      # own default order (fastest first) can number the cards otherwise
        env["CUDA_VISIBLE_DEVICES"] = ",".join(str(i) for i in gpu_list(cfg))
    # engine settings the config carries (AMD: the GEMM tuning table): each setting has one name (issue #686)
    cfg_env = cfg.get("env") or {}
    for k, v in cfg_env.items():
        env[str(k)] = str(v)
    # Old setting names the engines no longer read (a pre-1.3.2 config's env: the engines read only SAGUARO_*
    # since): ONE loud start line per config naming every key and its new name, instead of the setting going
    # silently OFF (legacy_env_names_note; tools/migrate_env_names.py renames them)
    if note := legacy_env_names_note(cfg):
        print(note, flush=True)
    # DeepSeek's / Hy4's bare DS4_X / HY4_X the start line above does not name (from the shell, or a name whose
    # SAGUARO_ form is gone for good): the engines read only SAGUARO_DS4_X / SAGUARO_HY4_X now - say so instead of
    # dropping them silently (saguaro.py's start rewrites a config's)
    covered = set(legacy_env_names(cfg))
    for k in [k for k in env if re.fullmatch(r"(?:DS4|HY4)_[A-Z0-9_]+", k) and k not in covered]:
        print(f"[saguaro] NOTE: {k} is not read any more: the engine reads SAGUARO_{k}"
              + (" (set too, that value is used)" if "SAGUARO_" + k in env else ""), file=sys.stderr, flush=True)
    # Names 1.4 deleted (DELETED_ENV_NAMES): a config's env or the shell still carrying one is named once at load,
    # instead of the setting going silently nowhere (the legacy_env_names complaint's kind)
    for k in sorted(k for k in env if k in DELETED_ENV_NAMES):
        print(f"[saguaro] NOTE: {k} is no longer read: {DELETED_ENV_NAMES[k]}", file=sys.stderr, flush=True)
    # Hy4-flash: what its engine measures once on this PC (the CPU lane's 4-bit copies, the prompt route's rates,
    # --drafting auto's choice) and SAGUARO_HY4_HOT's scores are kept in files - the config's env names them, else the data
    # folder's; the prompt route is measured before READY on this install's docs (SAGUARO_HY4_MEASURE_IDS)
    if models.family(cfg) == "hy4":
        env.setdefault("SAGUARO_HY4_Q4X_FILE", str(HY4_LANE_FILE))
        env.setdefault("SAGUARO_HY4_ROUTE_FILE", str(HY4_ROUTE_FILE))
        env.setdefault("SAGUARO_HY4_DRAFT_FILE", str(HY4_DRAFT_FILE))
        env.setdefault("SAGUARO_HY4_HOT_FILE", str(hy4_hot_file(cfg)))
        # (... and, where this PC has no such file yet, the scores shipped for the model - a first start places the
        #  experts as every start after it; a file of its own wins)
        seed = hy4_hot_seed(cfg)
        if seed is not None:
            env.setdefault("SAGUARO_HY4_HOT_SEED", str(seed))
        if "SAGUARO_HY4_MEASURE_IDS" not in env:
            ids = hy4_measure_ids(cfg)
            if ids is not None:
                env["SAGUARO_HY4_MEASURE_IDS"] = str(ids)
    # Inkling 2 (--drafting auto): which of no drafting, the prompt lookup and the drafter decodes fastest - measured
    # once on this PC at the first start, remembered in the data folder (off on Volta / Turing: the engine says so)
    if models.family(cfg) == "ik2" and "--drafting" in (cfg.get("args") or []):
        env.setdefault("SAGUARO_IK2_DRAFT_FILE", str(IK2_DRAFT_FILE))
        if "SAGUARO_IK2_DRAFT_IDS" not in env:
            ids = ik2_draft_ids(cfg)
            if ids is not None:
                env["SAGUARO_IK2_DRAFT_IDS"] = str(ids)
    # F4: GLM's picture tower - a saved conversation that holds pictures is bound to the mmproj file's name + size
    # (a text-only slot carries none).  An environment key, not a flag: a GLM engine built before F4 ignores it
    if maya_quants.family_of(cfg) == "glm" and isinstance(cfg.get("vision"), dict):
        mm = cfg["vision"].get("mmproj")
        if isinstance(mm, str) and mm and mm != "none":
            env.setdefault("SAGUARO_GLM_VISION_MMPROJ", mm)
    if models.family(cfg) == "ik2" and cfg.get("backend") == "hip" and "SAGUARO_IK2_LT_STORE" not in env:
        lt = ik2_lt_store(cfg)
        if lt is not None:
            env["SAGUARO_IK2_LT_STORE"] = str(lt)
    dirs = [d for d in cfg.get("lib_dirs") or [] if Path(d).is_dir()]
    if dirs:
        var = "PATH" if os.name == "nt" else "LD_LIBRARY_PATH"
        env[var] = os.pathsep.join(dirs + ([env[var]] if env.get(var) else []))
    if cfg.get("backend") == "hip" and model_host.is_model_host(cfg):   # (#654: folders that are gone crash the HIP runtime)
        from serve import qfn_engine as QE
        QE.hip_env_guard(env, cfg)
    return env


_BYTE_TOKENIZER_RX: dict = {}           # encode()'s special scan, compiled once per SPECIALS list


class ByteTokenizer:
    """Tiny stand-in tokenizer for tests without the pack: one id per UTF-8 byte, specials as ids >= 256."""
    SPECIALS = ["<|im_start|>", "<|im_end|>", "<|endoftext|>", "<|vision_start|>", "<|image_pad|>", "<|vision_end|>"]
    special_tokens = {s: 256 + k for k, s in enumerate(SPECIALS)}
    special_ids = {"eos": 256 + 1}         # (its <|im_end|>: the engine's own end of a turn, as the packs' eos is theirs)

    def encode(self, text, parse_special=False, plain=()):
        if not parse_special:                     # (no specials to look for: the bytes, one id each - the
            return list(text.encode("utf-8"))     #  per-char special scan was the test runs' hot spot)
        rx = _BYTE_TOKENIZER_RX.get(tuple(self.SPECIALS))
        if rx is None:                            # (one alternation per tokenizer's SPECIALS list)
            rx = _BYTE_TOKENIZER_RX[tuple(self.SPECIALS)] = re.compile(
                "|".join(re.escape(s) for s in self.SPECIALS))
        out, i = [], 0
        for m in rx.finditer(text):
            if plain and any(a <= m.start() < b for a, b in plain):
                # (a special spelled out inside protected text is bytes, and its tail goes back to walking
                #  one character at a time - the rare path, plain (carried image pads) is)
                j = i
                while j < len(text):
                    for k, s in enumerate(self.SPECIALS):
                        if text.startswith(s, j) and not any(a <= j < b for a, b in plain):
                            out.append(256 + k)
                            j += len(s)
                            break
                    else:
                        out.extend(text[j].encode("utf-8"))
                        j += 1
                return out
            out.extend(text[i:m.start()].encode("utf-8"))
            out.append(256 + self.SPECIALS.index(m.group()))
            i = m.end()
        out.extend(text[i:].encode("utf-8"))
        return out

    def decode(self, ids, errors="replace"):
        raw = bytearray()
        for t in ids:
            raw += self.SPECIALS[t - 256].encode() if t >= 256 else bytes([t])
        return raw.decode("utf-8", errors=errors)


# ------------------------------------------------------------------------------------------------ core
class Detokenizer:
    """Incremental decode: each token's bytes go through an incremental UTF-8 decoder, which emits the complete
    characters and holds a multi-byte character split across tokens until it is complete (invalid bytes become
    U+FFFD, as a whole decode with errors="replace" makes them).  Constant time per token - the old re-decode of
    every generated id cost 2 ms per token after 8K tokens and 4 ms after 16K (perf-review F-1).  A tokenizer
    without `token_bytes` (the tests' byte tokenizer) keeps the re-decode."""

    def __init__(self, tok):
        self.tok, self.ids, self.sent = tok, [], 0
        self.inc = codecs.getincrementaldecoder("utf-8")(errors="replace") if hasattr(tok, "token_bytes") else None

    def push(self, t: int) -> str:
        if self.inc is not None:
            return self.inc.decode(self.tok.token_bytes(t))
        self.ids.append(t)
        text = self.tok.decode(self.ids)
        if text.endswith("�"):
            return ""
        delta, self.sent = text[self.sent:], len(text)
        return delta


def speculation_modes(info: dict, dspark=None, lookup=None) -> list:
    """The drafters an engine runs with, for the Monitor's Speculation: DSpark (DeepSeek's server says, MiniMax's engine
    itself), DFlash2 or MTP (GLM's INFO dflash= / mtp=: its DFlash decode takes the request first, else MTP; QFN's
    mtp=) and the prompt lookup (QFN's INFO lookup=, DeepSeek's --suffix-draft).  Empty: drafting is off."""
    def on(v):
        try:
            return float(v) > 0
        except (TypeError, ValueError):
            return False
    if info.get("engine_kind") == "ling" and "spec" in info:
        # (saguaro-ling's INFO spec=: what its start decided - mtp+lookup, mtp, lookup or off; its mtp= says only that
        #  the draft block is loaded, also where the measurement then kept drafting off)
        return [{"mtp": "MTP", "lookup": "Lookup"}[p] for p in str(info["spec"]).split("+") if p in ("mtp", "lookup")]
    modes = []
    ds = dspark if dspark is not None else info.get("dspark")
    if on(ds):
        modes.append("DSpark")
    if on(info.get("dflash")):
        modes.append("DFlash2")
    elif on(info.get("mtp")):
        modes.append("MTP")
    elif on(info.get("dfly2")):                        # (saguaro-hy4's DFly2 drafter: its INFO dfly2=)
        modes.append("DFly2")
    lk = lookup if lookup is not None else info.get("lookup")
    if on(lk):
        modes.append("Lookup")
    return modes


def request_spec_off(sampling) -> bool:
    """A request that switches drafting off for itself (the GLM engine's spec=1: the plain token loop)."""
    tune = (sampling or {}).get("strata_tune")
    return isinstance(tune, dict) and tune.get("spec") == 1 and not isinstance(tune.get("spec"), bool)


def conv_hist_hash(ids: list[int]) -> bytes:
    """A conversation's identity: a hash of the tokens a later turn must start with - its last prompt minus the open
    reply's generation tail (blake2b of the int32 bytes).  A request continues a conversation only when its prompt
    starts with exactly that - never with its opening alone."""
    return hashlib.blake2b(array("i", ids).tobytes(), digest_size=8).digest()


def conv_first_words(messages, n: int = 10) -> str:
    """The Monitor's conversation row's label: the first user message's first words ("" when there is none)."""
    for m in messages or []:
        if not isinstance(m, dict) or m.get("role") != "user":
            continue
        c = m.get("content")
        if isinstance(c, list):
            c = " ".join(str(p.get("text", "")) for p in c if isinstance(p, dict))
        w = " ".join(str(c or "").split()[:n])
        if w:
            return w[:96] + ("..." if len(w) > 96 else "")
    return ""


# PLAN-conv-titles: what the CLIENT says about itself beside the prompt.  opencode's binary carries its sessionID
# in x-session-affinity / X-Session-Id / x-parent-session-id / prompt_cache_key, and an X-Title header - but its
# X-Title is the app's name ("opencode"), never a session's title.  These fields name the conversation and group
# its rows; they never change what the engine reads or answers.
CLIENT_META_HEADERS = (("X-Session-Id", "x-session-id"), ("x-session-affinity", "x-session-affinity"),
                       ("x-parent-session-id", "x-parent-session-id"), ("X-Title", "x-title"),
                       ("User-Agent", "user-agent"))


def client_identity(headers, req) -> dict | None:
    """The identity fields a request carries beside its prompt (PLAN-conv-titles step 1): the session headers
    (x-session-affinity, X-Session-Id, x-parent-session-id, X-Title), the User-Agent, and the body's
    prompt_cache_key / user / metadata.* (metadata.title a few UIs send; Anthropic's metadata.user_id).  None
    when the request carries none of them.  Nothing here is logged unless SAGUARO_LOG_CLIENT_META=1, and then
    one line per NEW conversation - never per request, and never the prompt's text."""
    meta = {}
    for hdr, name in CLIENT_META_HEADERS:
        try:
            v = headers.get(hdr) if headers is not None else None
        except (AttributeError, TypeError):
            v = None
        if v:
            meta[name] = str(v)
    for field in ("prompt_cache_key", "user"):
        v = (req or {}).get(field)
        if isinstance(v, str) and v.strip():
            meta[field] = v.strip()
    md = (req or {}).get("metadata")
    if isinstance(md, dict):
        for k, v in md.items():
            if isinstance(k, str) and (isinstance(v, str) or isinstance(v, int)) and not isinstance(v, bool) \
                    and str(v).strip():
                meta["metadata." + k] = str(v)
    return meta or None


def conv_meta_text(meta) -> str:
    """The identity fields as one log line's text - each value shortened, the prompt's text never in them."""
    return " ".join(f"{k}={str(v)[:64]}" for k, v in (meta or {}).items())


# PLAN-conv-titles step 2: the label rule.  A client-given conversation title wins (metadata.title or similar,
# never the app name in X-Title); else the label the client's session id was seen under - opencode's compactions
# continue a session under a new engine conversation, and the summary request ("Here is the conversation so
# far: ...") carries the parent's label marked "(compaction)"; else today's first-user-message label.
CONV_LABEL_MAX = 96                                   # a label's length, as the first words' are
CONV_SESSIONS_MAX = 512                               # session records kept (an LRU, as the rows' is)
COMPACTION_OPEN = "here is the conversation so far"   # opencode's compaction summary request opens with it
COMPACTION_MARK = " (compaction)"


def client_session(meta):
    """(session id, parent session id) of a request's identity (PLAN-conv-titles step 2): the X-Session-Id
    header, else x-session-affinity, else the body's prompt_cache_key - opencode sends its sessionID in all
    three; the parent is x-parent-session-id, which a compaction's new session names (the one it continues).
    (None, None) when the client says nothing."""
    if not meta:
        return None, None
    sid = meta.get("x-session-id") or meta.get("x-session-affinity") or meta.get("prompt_cache_key")
    parent = meta.get("x-parent-session-id")
    return (sid or None), (parent or None)


def client_title(meta):
    """A conversation title the client itself gave (PLAN-conv-titles step 2): metadata.title, or
    metadata.chat_title where a UI names it so - never the X-Title header, which opencode fills with the app's
    name ("opencode"), not a session's title.  "" when there is none."""
    for k in ("metadata.title", "metadata.chat_title"):
        v = (meta or {}).get(k)
        if isinstance(v, str) and v.strip():
            return " ".join(v.split())[:CONV_LABEL_MAX]
    return ""


def conv_is_compaction(words):
    """Is this conversation's first user message opencode's compaction summary request - "Here is the
    conversation so far: ..."?  `words` is the row's label source (the first user message's first words), so
    the opening is all it takes to tell."""
    return bool(words) and words.strip().lower().startswith(COMPACTION_OPEN)


class Conversation:
    """One row of the Monitor's Conversations card: one conversation's turns - found by CONTINUATION, never by an
    opening: cont_len + cont_hash are its last turn's prompt minus the generation tail, and a request continues it
    only when its prompt starts with exactly that (the part a client re-sends byte-for-byte; the answer re-renders
    with small differences, so it is no key).  What its last turn did (speeds, tokens, context) and which turn the
    engine holds now (None: it waits idle)."""

    def __init__(self, cid: int, api, words: str):
        self.id, self.key, self.api, self.words = cid, str(cid), api, words
        # PLAN-conv-titles: the row's label and the client session it belongs to.  `title` is what the row is
        # named by (a client-given title, or the label its session was seen under - the compaction summary
        # request's carries "(compaction)"); "" leaves the Monitor on `words`, the first user message's first
        # words, as today.  `session` is the client's session id grouping the row (None: the client names none)
        self.title, self.session = "", None
        self.cont_len, self.cont_hash = 0, None         # (0/None: no finished turn yet, nothing this could continue)
        self.turns, self.tokens_read, self.tokens_written = 0, 0, 0
        self.last_read_tok_s, self.last_decode_tok_s = None, None      # the last finished turn's rates
        self.prompt_last, self.out_last, self.ctx = 0, 0, 0            # its sizes: the idle row shows these
        self.stat = None                                                # the turn queued or with the engine now
        self.last_active = time.time()                                  # when one of its turns started or ended
        self.priority = None       # (task f1: the conversation's OWN queue priority, set from the Monitor:
        #  it beats what its requests ask for, for this turn and every following one, and it lives on this row
        #  - kept while the conversation is in a slot or parked, gone when the row leaves the cache)
        # PLAN-p6-turbo item 4 (LIFE-I5): the mode this row's turns were made in - "exact" or "turbo"
        #  (turbo_registry.mode_of).  A row is only ever continued by a request of the same mode: the K/V and
        #  the prefix behind it were made under that one, and a Turbo cache is never picked up by an exact chat
        #  or the reverse.  Set when the row opens (_conv_open); an old row reads as exact.
        self.mode = turbo_registry.EXACT


class RateSampler:
    """PLAN-f8: one per-second rate - the tokens actually finished in the last second (read: booked by the drivers'
    hooks; write: emitted), one sample a second, 0 in a second in which nothing advanced.  `cum` is the monotonic
    count the drivers book into; a sample is what was booked since the previous sample over the time since it (no
    window averaging: a steady read's figure moves by the engine's beat - 4 or 5 beats land in a second).
    An engine that books whole chunks only (Metal: 2,048 tokens every ~4 s) finishes nothing in most seconds: a booking
    that took more than a second (`took`, by the engine's own clock) is a chunk.  Its rate is the chunk over that time,
    not over the one second it landed in, and it stands until the next one is overdue."""
    __slots__ = ("cum", "rate", "at", "an", "last", "chunk")

    def __init__(self):
        self.cum, self.rate = 0, 0.0
        self.at, self.an = None, 0                    # the window's start: (time, count)
        self.last, self.chunk = None, None            # when the last chunk landed; its (tokens, start)

    def book(self, d, now, took=0.0, of=0, own=True):
        """`d` tokens done now.  `took`: the seconds the last `of` tokens took, by the engine's clock (0: not said).
        own=False: the engine total, over several reads."""
        if d <= 0:
            return
        if took <= RATE_SAMPLE_S:
            self.chunk = None
        elif self.chunk and self.cum > self.an:         # (several in one sample: one read's own ran one after another,
            self.chunk = (self.chunk[0] + of,           #  several reads' beside each other)
                          self.chunk[1] - took if own else min(self.chunk[1], now - took))
        else:                                           # (the total: another read's chunk may have landed in between)
            self.chunk = (of, now - took if own else max(now - took, self.last or 0.0))
        if self.chunk:
            self.last = now
        if self.at is None or (self.cum == self.an and now - self.at > RATE_SAMPLE_S):
            self.at = now      # (a stale baseline - nothing booked since a sample long ago: the gap is not this
            #  work's.  The booking itself counts in the window it opens: it stands for the beat of work before it)
        self.cum += d

    def sample(self, now, going=True) -> int:
        """Take a sample if a second has passed since the window's start; returns the tokens it counted (0: none).
        `going`: the work is still under way (a chunk's rate does not outlast it)."""
        if self.at is None or now - self.at < RATE_SAMPLE_S:
            return 0
        d = self.cum - self.an
        if d <= 0:
            if not (going and self.chunk and now - self.last <= 1.5 * (self.last - self.chunk[1])):   # (none due yet)
                self.rate = 0.0
            self.at = now
            return 0
        long = self.last - self.chunk[1] if self.chunk else 0.0
        self.rate = self.chunk[0] / long if long > RATE_SAMPLE_S else d / (now - self.at)
        self.at, self.an = now, self.cum
        return d


def turn_fact(stat, slot=None, restore_ms=None, mode=None, tier=None) -> None:
    """(a driver's hook) a fact for this request's turn record (serve/turn_record.py): the batch slot it was admitted
    to, the engine's placement report for that turn (BPLACE's mode - continue / branch / new - and tier - slot / none,
    PLAN-p5-conv-identity item 5), an engine-said K/V staging time (the longest kept).  Bookkeeping only - never
    fails the request."""
    try:
        if slot is not None:
            stat.slot = int(slot)
        if mode is not None:
            stat.mode = str(mode)
        if tier is not None:
            stat.tier = str(tier)
        if restore_ms is not None and float(restore_ms) > (stat.restore_ms or 0):
            stat.restore_ms = float(restore_ms)
    except (TypeError, ValueError):
        pass


class RequestStat:
    """One request's live figures: when its first answer token came (None while it reads the prompt) and its
    (time, generated) samples over RATE_WINDOW_S for the live decode rate."""

    def __init__(self):
        self.first_token = None
        self.spec_off = False                           # it asked for no drafting (spec=1)
        self.turbo = None                               # the request's lossy Turbo options (serve/turbo_live.py)
        self.base = None                                # (time, generated) at the window's start: the rate counts from it
        self.samples = collections.deque(maxlen=4096)   # the samples inside the window, oldest first
        # what the Monitor shows of this request (several answer at once: each its own, not the shared status's)
        self.phase, self.generated, self.prompt_tokens, self.max_tokens = "waiting", 0, 0, None
        # R122: its queue priority's name (the Monitor's small tag: high / low, normal shows nothing) and
        # whether it gave its place up for a request of a higher priority and waits for the engine again
        self.priority, self.paused_for_priority = None, False
        # P5 item 4 (SCHED-4): the request's effective rank 0-9 - what Service.check_request put in the
        # request's "_rank" (the body's "rank" / the X-Saguaro-Rank header, under the principal's ceiling).
        # The per-rank expert counters (SCHED-7) read it; None: a caller that never went through it
        self.rank = None
        self.rank_cap = None       # (the ceiling of a rank its queue level named; None: the client named the rank)
        self.key_name = None       # (1.2.5: the name of the API key that authenticated this request - what the
        #  Monitor shows beside its priority instead of the key; None: the server has no key, or it has no name)
        self.prio, self.fifo_prio = PRIORITY_NORMAL, PRIORITY_NORMAL    # (task f1: the level its step-aside
        #  decisions run at NOW, and the level its current FIFO grant / place-in-line was taken at.  A
        #  conversation's own priority moves the first from its next tick on (set_conv_priority updates it);
        #  at the next pause point the pause machinery moves the second with it (FairLock.regrade_held) -
        #  the two are only ever apart between such a set and that pause, and the release names the second)
        self.had_to_wait = False                          # (R122, Ken's trigger decision: this request waited in
        #  the FIFO at least once, or gave its place up - set where each happens below; the padding and the
        #  stream's empty events fire only once it is True, so a request that never waited is framed as in 1.2.1)
        self.started, self.progress, self.prefill_tok_s = None, None, None
        # the prompt read (the drivers' PP lines / the batch slots' read counters): tokens read so far - what the
        # conversation cache held stays out - the span the server saw them arrive over, and whether another chat
        # read beside it (then its own engine clock mixes the two and the Monitor labels the rate as shared)
        self.read_pos, self.read_t0, self.read_t1, self.read_shared = 0, None, None, False
        self.read_avg = None                            # the engine's mean over its read, from its last progress line
        self.read_last, self.read_prev_t, self.read_prev_n = None, None, 0   # its last observed read interval
        # the engine's OWN per-request read figures (PLAN-qfn-per-request-read-stats: PP/BRP new_read=/read_ms=,
        # RDONE / BRA at the read's end): counted tokens over the time its read actually ran - never a shared
        # reader's rate, never wall time since the engine took it
        self.read_eng_n, self.read_eng_ms = 0, None     # live pair (the last progress step's)
        self.read_engine = None                         # the finished read's exact (new tokens, read_ms)
        self.read_leg_ms = 0.0                          # P124v2: the read's closed legs' wall time (ms) so far
        self.read_count_reset = 0                       # P124v2 round 6: the tokens a mid-read restart dropped
        #  from the old cumulative readout's numerator.  PLAN-f8: the live rates are per-second samples of the
        #  tokens booked in each second, so a restart cannot put abandoned tokens over a new span any more -
        #  the field stays as the history figure's marker (_read_counted keeps the closed intervals) and
        #  _read_start does not release it
        # U5 read heartbeat (PLAN-u5-read-heartbeat): the engine's last RHB report of the read in flight - stage
        # (staging the reused prefix from RAM, or reading new tokens), done/new (new tokens done of total),
        # reused, the rate over the last heartbeat interval and when it arrived (consumers ignore a stale one)
        self.read_hb = None
        self.read_share_unit, self.read_split_share = None, False   # P124v2 round 5: the last shared unit's
        #  [pos0, best pass fraction] and whether a fraction came back down on the same unit (two cards of a
        #  split read beating it - from the flag on the in-flight share stops: the counter follows the engine)
        # PLAN-f8: this chat's own per-second samples (read: booked by the drivers' hooks; write: emitted)
        self.rs_read, self.rs_write = RateSampler(), RateSampler()
        self.read_book_hw, self.read_book_leg = 0, False   # f8: the read tokens booked so far (high-water mark) and
        #  whether a new admission leg has just started (its first step below the mark is a re-read: counted anew)
        self.read_book_ms, self.read_book_at = 0.0, 0     # the engine's clock of this read (read_eng_ms) at the last
        #  booking that moved it, and the read tokens then: a step without a clock is covered by the next one with it
        self.read_cur = None        # its read interval in Service.reads while one runs (closed when the answer starts)
        self.at_engine = False                            # it holds an engine place now (a fair slice lets it go)
        self.engine_t0 = None                             # when the engine took it (the real read time starts here)
        self.engine_first = None                          # (the turn record's queue_ms: when the engine FIRST took it)
        self.slot = None                                  # (the turn record: the batch slot it was admitted to, if any)
        self.mode, self.tier = None, None                 # (the turn record: BPLACE's mode - continue/branch/new - and
        #  tier - slot/none - the engine's placement report for this turn; null for an engine that reports none)
        self.restore_ms = None                            # (the turn record: the engine's K/V staging time, if said)
        # who this request is in the Monitor's "Now": a stable id, the client it came from and when it queued
        self.id, self.api, self.queued_at = None, None, None
        self.conv = None                                # the Conversation its opening names (its row in the card)
        # shared with other answers (several at once): the most decoding beside it, and the engine's total rate
        # (summed over them) sampled while it decoded - "this chat 7 tok/s · engine 14 tok/s across 2 chats"
        self.shared_max, self.eng_sum, self.eng_n = 1, 0.0, 0

    def shared(self) -> dict | None:
        if self.shared_max < 2 or not self.eng_n:
            return None
        return {"chats_max": self.shared_max, "engine_tok_s": round(self.eng_sum / self.eng_n, 1)}

    def view(self, now) -> dict:
        """One row of the Monitor's Conversations: reading (with its own progress), writing or between its turns."""
        pr = self.progress
        if pr and self.first_token and pr[1]:            # (the engines' last PP is n-1: the last prompt token is read
            pr = (pr[1], pr[1])                          #  by the first answer step) - once answering, all n are read
        return {"state": "writing" if self.first_token else "reading" if self.started else "waiting",
                "phase": self.phase, "prompt_tokens": self.prompt_tokens, "generated": self.generated,
                "priority": self.priority, "paused_for_priority": self.paused_for_priority,   # (R122: the tag, and
                #  its words while it waits: "paused for a higher-priority request")
                "key": self.key_name,                 # (1.2.5: the key that asked, by its name - never the key)
                "max_tokens": self.max_tokens, "prompt_read": pr[0] if pr else None, "prompt_total": pr[1] if pr else None,
                "prefill_tok_s": round(self.read_rate_1s, 1) if not self.first_token and self.read_rate_1s else None,
                "prefill_shared": self.read_shared,     # (it read beside another chat: that rate is a shared clock's)
                "turbo": dict(self.turbo) if self.turbo else None,   # (the Monitor's Turbo badge: its options, none = exact)
                "tok_s": round(self.write_rate_1s, 1) if self.first_token else None,
                "elapsed_s": round(now - self.started, 1) if self.started else None}

    @property
    def read_cum(self):
        return self.rs_read.cum

    @property
    def write_cum(self):
        return self.rs_write.cum

    @property
    def read_rate_1s(self):
        return self.rs_read.rate

    @read_rate_1s.setter
    def read_rate_1s(self, v):
        self.rs_read.rate = v

    @property
    def write_rate_1s(self):
        return self.rs_write.rate

    @write_rate_1s.setter
    def write_rate_1s(self, v):
        self.rs_write.rate = v

    def clear(self):
        self.base = None
        self.samples.clear()

    def _slide(self, now):
        while self.samples and self.samples[0][0] <= now - RATE_WINDOW_S:
            self.base = self.samples.popleft()

    def note(self, now, n):
        self.samples.append((now, n))
        self._slide(now)

    def tok_s(self, now) -> float:
        """From `base` (the last sample at or before now - RATE_WINDOW_S) to the newest.  Measuring from the first
        sample INSIDE the window read a burst after a long quiet stretch (tokens held up, then sent at once) as its size
        over a fraction of a second - a 300-token burst and a token 0.3 s later read ~1000 tok/s.  Younger than
        RATE_MIN_SPAN_S: the mean so far, span floored."""
        self._slide(now)
        start = self.base or (self.samples[0] if self.samples else None)
        if start is None:
            return 0.0
        t1, n1 = self.samples[-1] if self.samples else self.base
        if t1 - start[0] >= RATE_MIN_SPAN_S:
            return max(0.0, (n1 - start[1]) / (t1 - start[0]))
        return (n1 - start[1] + 1) / max(RATE_MIN_SPAN_S, now - start[0])


class Service:
    # Inkling 2 Small (main(): its config): a picture with thinking off gets the model's thinking segment, hidden
    # (prepare, IK2_HIDDEN_THINK).  Mini answers those plainly in its text segment and keeps it, as before.
    ik2_hidden_think = False

    def __init__(self, engine: Engine, tokenizer, template: ChatTemplate, model_name: str = "qwen3.8-flash-next",
                 vision: Vision | None = None, sampling_defaults: dict | None = None,
                 fit_max_tokens: bool = False):
        self.engine, self.tok, self.template, self.model, self.vision = engine, tokenizer, template, model_name, vision
        self.aliases: list[str] = []                  # F11 (QFN #297's, on the one shared server): other names this
        #                                             #  model answers to (the run config's `aliases`), see set_aliases
        self.fit_max_tokens = fit_max_tokens          # --fit-max-tokens: clamp the output cap instead of 400
        self.sampling_defaults = dict(sampling_defaults or {})   # the run config's `sampling` block
        self.default_effort = None                    # the run config's `reasoning_effort`: a request without one
        self.priority_default = None                  # the run config's `priority` (R122): None = normal
        self.rank_ceiling = ranks.CEILING_DEFAULT     # P5 item 4 (SCHED-4): the principal ceiling a request's rank
        #  is capped at - the run config's `rank_ceiling`, else a key's own `max_rank`; the default 5 (D-018/D-035)
        self._cap_said = set()                        # (1.2.5: the keys already logged for capping a request's
        #  priority - one line per key, not one per request)
        self._rank_cap_said = set()                   # (P5 item 4: the same, for a request held to its rank
        #  ceiling - its own set, so a key capped on one never hides the other's line)
        self.shared = {}                              # the web app's Chat settings for every client (POST /settings)
        self.shared_path = None                       # where they are kept between starts (next to the config)
        self.turbo_default = None                     # the model's live Turbo (PLAN-turbo-live): {"drop","skip"} or None
        self.turbo_path = None                        # its sidecar file (the engine config is never touched)
        self.fifo = FairLock()
        self.stopping = False            # the server is ending: a request still queued is refused, not started
        self.stop_why = None             # why the server itself ended the engine (EngineStopped): set before it does
        self.embeddings = threading.local()           # the current request's image embeddings file (GENI)
        self.picture_keys = {}                         # that file's name -> its pictures' keys, until its request runs
        self.api_key = ""                              # when set, /v1/* needs it (Bearer or x-api-key)
        self.response_limits = limits_from_env()
        self.responses = ResponseStore.from_limits(self.response_limits)
        self.response_jobs = BackgroundJobs(self.responses, self.response_limits)
        # pages on OTHER origins allowed to call /v1/* from a browser (CORS; the config's "cors_origins"): exact origins
        # like "http://127.0.0.1:8090", or "*" for every page.  Empty = no CORS headers at all.
        self.cors_origins: list[str] = []
        self.slot_save_path = None                       # --slot-save-path / "slot_save_path": POST /slots save|restore
        #                                             #  (llama-server's disk-session API) is off without it (501)
        self.status = {"busy": False, "queued": 0}      # GET /status: what the model is doing right now
        self.active = 0                                 # requests with the engine now (several: READY multi=<n>)
        self.current_requests: set[RequestStat] = set()  # the requests decoding now: first token to the end of run()
        self.latest_request: RequestStat | None = None  # the request that last got the engine
        self.running: set[RequestStat] = set()          # every request with the engine now, reading or writing
        self.waiting: set[RequestStat] = set()          # requests in the FIFO for their first turn (the "Now" rows)
        self._req_ids = itertools.count(1)              # stable per-request ids for the Monitor (live.chats)
        self.ended = collections.deque(maxlen=6)        # the last few that ended (kept for older readers of /metrics)
        # the Monitor's Conversations rows: recent conversations by their last turn (LRU, idle CONV_IDLE_S on gone;
        # the per-instance conv_max / conv_idle_s are what the tests turn down)
        self.convs: collections.OrderedDict = collections.OrderedDict()
        self._conv_ids = itertools.count(1)
        self.conv_max, self.conv_idle_s = CONV_MAX, CONV_IDLE_S
        # PLAN-conv-titles: the client sessions beside the rows (steps 2-4).  session id -> {"label": the name
        # this session's conversations carry, "at": when one was last seen}.  A conversation whose session id
        # was seen before keeps that session's label across opencode's compactions; the registry is an LRU like
        # the rows' (CONV_SESSIONS_MAX), and step 3 keeps the labels in a sidecar (conv_sessions_path) so they
        # survive a restart
        self.conv_sessions: collections.OrderedDict = collections.OrderedDict()
        self.conv_sessions_path = None                  # the sidecar's file (None: not kept between starts)
        self.history = collections.deque(maxlen=500)    # the last finished requests, newest last (GET /metrics)
        self.turns = turn_record.TurnLog()              # the per-turn records, schema 1 (GET /metrics/turns; the
        #  config's "turn_log" adds the JSONL file) - the interface for a turn's figures, never the log's prose
        # since the server started (the Monitor's totals, issue #35)
        self.totals = {"since": time.time(), "requests": 0, "prompt_tokens": 0, "reused": 0, "output_tokens": 0,
                       "prompt_ms": 0.0, "decode_ms": 0.0,
                       "peak_decode": None,   # the fastest answer's decode: {tok_s, tokens, time} - the highest
                       #  per-second write sample seen (PLAN-f8, ungated)
                       "peak_prefill": None,  # the fastest prompt read: {tok_s, tokens, time} - the highest
                       #  per-second read sample seen (PLAN-f8, ungated)
                       # P124v: the engine-total figures are kept SEPARATE and labelled as such (the summed rate
                       #  of several chats at once is not one answer's or one read's speed - mangonel's peaks were)
                       "peak_decode_engine": None, "peak_prefill_engine": None}
        # P5 item 8 (SCHED-7 / OBS-3): the per-rank expert ledger - VRAM expert hits, misses and bytes moved per rank,
        # monotonic for the server's life.  P5 item 4 gives every request its rank (RequestStat.rank), so each
        # request counts under its own; one that never went through check_request counts under rank 5 (the
        # ceiling's default).  /metrics carries the table ("expert_ranks") and the sum across the ranks
        # ("expert_totals"), and /metrics/prometheus the per-rank counter series.
        self.expert_counters = expert_counters.ExpertCounters()
        # P4 step 4: the same tallies split by queue level (high / normal / low) - written and read tok/s, read time
        # and waits, so the 8-agent test can split the night's tally by priority.  Updated on every finished
        # request (the done hook) and reported at GET /metrics as totals.by_priority.
        self.prio_stats = {name: prio_bucket() for name in PRIORITY_NAMES.values()}
        self._prio_log_t = 0.0       # the last time the per-priority INFO tally line was written (throttle)
        # every prompt read as its own INTERVAL [stat, t_start, t_end, tokens, steps] (the drivers' read hooks fill
        # it): the window's count = in-progress reads' steps inside it + finished reads' tokens spread over their
        # overlap with it - a top-up lands ACROSS the read it belongs to, not in the window it happens to end in.
        # (PLAN-f8: the live rates and the peaks no longer come from these - they are the per-second samples' and
        # their booked tokens' alone; the intervals stand for the bookkeeping the history rows and _read_counted read)
        self.reads: collections.deque = collections.deque()   # the intervals, oldest first (_read_prune drops closed)
        # PLAN-f8: the engine-total per-second rate sampler - the monotonic booked totals (read: every token the
        # reads in flight have booked; write: every token emitted) the engine-total samples divide, the last
        # samples, and each one's baseline (time, count)
        self._rs_read, self._rs_write = RateSampler(), RateSampler()
        self.read_wall_s, self.read_wall_since = 0.0, None   # wall seconds with >=1 prompt reading / >=1 answer writing
        self.decode_wall_s, self.decode_wall_since = 0.0, None
        # the loop guard (serve/loop_guard.py; SAGUARO_LOOP_GUARD=0 / "loop_guard": false: off) and what it did since
        # the server started: loops seen, and how each was broken (the Monitor's totals, /metrics, Prometheus)
        self.loop_guard = True
        self.loop_guard_counts = {"detected": 0, "penalised": 0, "thinking_closed": 0, "stopped": 0, "tool_repeats": 0,
                                  "tool_blocked": 0, "collapsed": 0, "kept_going": 0}
        # P3 item 10 (MEM-13): the vision loan and its overruns.  The planned loan is the stored peak at the tower's
        # maximum input (vision-memory.json); an encode whose measured use passes it is logged, counted, absorbed
        # (VOVER to the engine) and raises the stored peak - unless it wants more than ~2x the peak, which is flagged
        # as a probable vision bug and does NOT raise it.  The encode is never stopped for any of it.
        self.vision_loan_mib = None                  # the planned loan at load (None: no measured peak yet)
        self.vision_overrun_counts = {"total": 0, "suspect": 0}   # overruns seen, and the >2x suspected-bug ones
        self.vision_cache_file = None                # the vision-memory.json the peak is stored in (None: not kept)
        self.vision_peak_key = None                  # the cache entry the peak is raised in (None: not known yet)
        self.vision_peak_mib = None                  # the stored peak the loan was planned from (for the >2x flag)
        # ADDENDUM 6: what the expert RAM tier has given back since this start, from the engine's log lines
        self._gaveback = ExpertRamGaveback()
        self.last_timings = None                         # the last finished request's, llama.cpp's names (/v1/status)
        self.last_request_at = None                      # when a request last started or finished
        self.started_at = time.time()
        self.status_lock = threading.Lock()
        self.mcp = None                                  # serve/mcp.py's McpHub when MCP servers are configured
        self.config_path = None                          # the run config (a context change is saved into it)
        self.savings = None                              # serve/savings.py's Ledger: what the API would have charged
        self.model_dir = None                            # the model's folder (free disk on the dashboard)
        self.model_label = None                          # what runs, as users see it: "MiniMax M3.1 · Maya-XS"
        self.model_name_pretty = None                    # /health, /metrics: the model's display name on its own
        self.model_quant = None                          #   ("Qwen3.8 Flash Next") and its files' name as named
        #                                                  ("Q8_0"); None: this server does not say (the page's old text)
        self.supervisor = None                           # (llama-swap: it owns starts, stops, switches and configs)
        self.unknown_names = set()                       # (F11: model names no installed model has, logged once each)
        self.preserve_thinking_ignored = set()           # (PLAN-nc-preserve-thinking: the preserve_thinking modes
                                                         #  this model's renderer ignores, one log line each - never
                                                         #  silence; /health names the modes it honours)
        self.engine_stale = None                         # (a git pull since the build: the engine does not match
                                                         #  this version's source - /health and About say so; a
                                                         #  supervised start never compiles, it only warns)
        self.trained_context = None                      # what the model was trained for (its GGUF): the slider's top
        self.lookup = None                               # DeepSeek's prompt lookup (--suffix-draft above 0); the others' INFO says
        self.dspark = None                               # DeepSeek's: drafts with its DSpark blocks (its engine's INFO
        #                                                  does not say: the config's --dspark and the pack's drafter)
        self.reload = None                               # a context change: {state, from, to, started, error}
        # "idle_unload_s" / --idle-unload (as Strata's): after this long without a request the engine ends, giving back
        # its GPU memory and its pinned RAM tier, and the next request starts it again (0: never).  With
        # SAGUARO_GLM_SLOT_KEEP=1 the conversation in the model is kept on disk across it.
        self.idle_unload_s = 0.0
        self.keep_alive_s = None                          # a request's keep_alive (None: idle_unload_s; -1: never)
        self.puller = None                               # serve/model_pull.py: the one model download (the Models page, /api/pull)
        self.unloaded = False                            # the engine was ended by the idle unload (not by a crash)
        self.card_hold_cfg = None                        # (PLAN card-hold: the config whose GPUs a hold is checked
                                                         #  against before a start again - main() sets it; None: no check)
        self.asker_pending = None                        # (the load's "who asked" line waits for the first request)
        self._engine_start = threading.Lock()            # ensure_engine: one start, also with --parallel's requests
        self._start_failure = None                       # (F2: (monotonic, why) of the last failed start: the
                                                         #  back-off and the 503's reason read it, ensure_engine)
        self._plan_need_key = None                       # (MEM-9: the spawn command the cached plan answer was asked
        self._plan_need = None                           #  of; its per-card must-stay need in MiB, None with no --plan)
        self.vision_held = False                         # the elastic QFN encoder holds VRAM the expert cache gave it
        self.last_image_at = 0.0                         # when an image turn last ended (that encoder's idle stop)
        self._vision_enc = threading.Lock()              # the encode region of an encoder that runs beside the
        #                                                  batch slots (VLEND, or slot admission): one encode, and
        #                                                  the idle stop sees it
        self.vision_lifecycle = VisionLifecycle(self)    # P11 server split: vision encoder lifecycle methods
        self.metrics_tracker = MetricsTracker(self)      # P11 server split: metrics and rate tracking methods
        self.updater = Updater(SAGUARO_VERSION)             # About > Updates: a newer release, and updating to it
        # The ids that end an answer server-side.  A string that is not a special token in this vocabulary
        # (GLM-5.3 has no <|im_end|>) encodes to its TEXT pieces, whose ids occur inside ordinary answers -
        # stopping on them would cut generation at any '<'.  Only single-token (real special) encodings count.
        def _special_ids(s: str) -> list[int]:
            ids = tokenizer.encode(s, parse_special=True)
            return ids if len(ids) == 1 else []
        # GLM ends an assistant turn with the next role's token (<|user|> / <|observation|>): the engine stops on it,
        # and it must not reach the answer's text either
        self.stop_ids = set(_special_ids(IM_END) + _special_ids("<|endoftext|>") + _special_ids("<|user|>") +
                            _special_ids("<|observation|>") +
                            # DeepSeek-V4.1 ends a turn with its EOS (and would start the next with <｜User｜>)
                            _special_ids("<｜end▁of▁sentence｜>") + _special_ids("<｜User｜>") +
                            # MiniMax-M3.1 with [e~[ (and would start the next turn with ]~b])
                            _special_ids("[e~[") + _special_ids("]~b]") +
                            # Hy4-flash with <｜hy_end:..｜> (and would start the next turn with <｜hy_start:..｜>)
                            (_special_ids("<｜hy_end%s｜>" % template.hy4_tag) +
                             _special_ids("<｜hy_start%s｜>" % template.hy4_tag)
                             if getattr(template, "hy4", False) else []) +
                            # ERNIE-5.5-Flash with <|ernie:im_end|> (and would start the next turn with <|ernie:im_start|>)
                            (_special_ids("<|ernie:im_end|>") + _special_ids("<|ernie:im_start|>") + _special_ids("<|ERNIE_MASK|>")
                             if getattr(template, "ernie", False) else []) +
                            # Ling-3.2-air with <|role_end|>: its engine stops on that token but sends it (the wire
                            # every engine speaks), so the server ends the answer here - the marker's text is not it
                            _special_ids("<|role_end|>") +
                            # Inkling 2 with <|content_model_end_sampling|>
                            _special_ids("<|content_model_end_sampling|>") +
                            # Muse Glimmer ends a turn with <|eot|> (200008) and generation with its EOS
                            # (200001, <|end_of_text|>); <|eom|> (200007) ends a message inside a turn, not the
                            # turn, so it is not a stop
                            (sum((_special_ids(s) for s in glimmer.stops()), [])
                             if getattr(template, "glimmer", False) else []) +
                            # NemoChonk ends a turn with its EOS (</s>) - the mark its template writes after every
                            # assistant turn ([/INST] closes the user turn inside the prompt, never the answer)
                            (sum((_special_ids(s) for s in mistral5.stops()), [])
                             if getattr(template, "mistral5", False) else []))
        # DeepSeek's turn openers: where its last user turn starts and its system prompt ends (SAGUARO_DS4_RESTORE_POINTS)
        self.ds_user_id = (_special_ids("<｜User｜>") or [None])[0]
        self.ds_system_id = (_special_ids("<｜System｜>") or [None])[0]
        self.ds_assistant_id = (_special_ids("<｜Assistant｜>") or [None])[0]
        # ... and a model that spells a role marker out of ordinary pieces ('<|', 'user', '|>') has ended its turn just
        # the same: the text stops there.  Only markers that are special tokens in this vocabulary count.  Ling's
        # <|role_end|> rides here too: past its trained length the 12-02 run let the marker through into the answer.
        self.stop_texts = [s for s in ("<|user|>", "<|observation|>", "<|endoftext|>", "<｜end▁of▁sentence｜>", "<｜User｜>",
                                       "[e~[", "]~b]", "<|role_end|>")
                           if _special_ids(s)]
        # the thinking budget (run config `thinking_budget`, tokens; 0 = none): a reasoning block that reaches it is
        # closed with the template's </think> and the answer follows - GLM at High can plan for 14k+ tokens
        self.think_budget = 0
        # (MiniMax-M3.1 closes its reasoning with </mm:think>; its vocabulary may hold a plain "</think>" too)
        # (Hy4-flash with its suffixed </think:..>, which the pack's tokenizer names </think> in what the server reads)
        # (NemoChonk with [/THINK] - its template's own reasoning close)
        end = _special_ids("</mm:think>") if getattr(template, "minimax", False) else \
            _special_ids("</ernie:think>") if getattr(template, "ernie", False) else \
            _special_ids("[/THINK]") if getattr(template, "mistral5", False) else \
            (_special_ids("</think%s>" % template.hy4_tag) or _special_ids("</think>")) \
            if getattr(template, "hy4", False) else _special_ids("</think>")
        self.think_end_id = end[0] if end else None
        # Qwen4: <tool_call> / </tool_call> are control tokens, read by id as its reference parser does - the token
        # goes to the parser as its mark (CALL_MARK), so a reply that writes the tag as text keeps it as text
        call_ids = (_special_ids(CALL_START), _special_ids(CALL_END)) if getattr(template, "qwen4", False) else ([], [])
        self.call_marks = {call_ids[0][0]: CALL_MARK, call_ids[1][0]: CALL_MARK_END} if all(call_ids) else {}
        # (P124q: a MiniMax vocabulary that holds both names ends its thinking at EITHER token - since the token
        #  rule arrived, a plain "</think>" the model samples must close the reasoning too, as its text did before.
        #  The budget's forced close and the restarts' keep send the canonical id above; a quote of the tag as
        #  ordinary pieces stays text)
        alt = _special_ids("</think>") if getattr(template, "minimax", False) and self.think_end_id is not None else []
        self.think_end_id_alt = alt[0] if alt and alt[0] != self.think_end_id else None
        # Inkling 2 leaves its reasoning at segment marks, not </think>: <|end_message|><|message_model|><|content_text|>
        # opens the answer (the close Service.run puts there for a tiny max_tokens); its other marks end it too
        ink = getattr(template, "inkling", False)
        close = [i for m in (INK_END, INK_MODEL, INK_TEXT) for i in _special_ids(m)] if ink else []
        self.ink_close = close if len(close) == 3 else None
        # what ends the reasoning on an engine that closes none itself (the model host): the model's own end token -
        # Muse Glimmer's is its message's end and the next header's opening, so it picks the recipient (a tool or the
        # user) itself; host_think: (<|message|>, the header text a reasoning message has)
        self.host_close, self.host_think = [self.think_end_id] if self.think_end_id is not None else None, None
        if getattr(template, "glimmer", False):
            eom, start, msg = (_special_ids(s) for s in ("<|eom|>", "<|start|>", "<|message|>"))
            if eom and start and msg:
                self.host_close = [eom[0], start[0], *self.tok.encode("assistant", parse_special=False)]
                self.host_think = (msg[0], "to=self")
        self.ink_marks = [i for m in (INK_TEXT, INK_CALL, INK_END, INK_EOS) + INK_OTHER_TEXT
                          for i in _special_ids(m)] if ink else []
        # the tokens the engine itself ends a request at, whatever the server does (see THINK_RESTARTS): a pack
        # tokenizer that names its "eos" (DeepSeek's, MiniMax's: their engines' --eos default) ends there only; the
        # GLM/Qwen engine ends at every turn-end token of its vocabulary (GLM: <|endoftext|>, <|user|>,
        # <|observation|>), and its tokenizer names them by their GGUF keys - all of stop_ids then
        sid = getattr(tokenizer, "special_ids", None) or {}
        self.eos_ids = {sid["eos"]} if isinstance(sid.get("eos"), int) else set(self.stop_ids)
        # the special literals that stay text inside a message (frontend.mark_literals): every one the vocabulary has
        self.literals = literal_tags(getattr(tokenizer, "special_tokens", None))

    def text_only(self) -> str | None:
        """Hy4-Flash while its engine has no vision tower loaded (--vision off, a pack without one, no room for a
        picture): its name for the errors' words; None for every other model."""
        if getattr(self, "vision", None) is None and getattr(getattr(self, "template", None), "hy4", False):
            return HY4_TEXT_ONLY
        return None

    def check_request(self, req: dict) -> None:
        """A request's sampling fields and logit_bias, checked (a ValueError is the 400) and kept in the form the engine
        line takes, before anything is sent.  A logit_bias needs an engine that applies it (INFO logit_bias=1): an
        older one would answer as if it had none."""
        check_request_sampling(req)
        # R122: the queue priority.  The body's "priority" ("high" | "normal" | "low", anything else a 400),
        # else the X-Saguaro-Priority header the handler passed in (the body wins), else a "glm:high" model id (P4:
        # apply_model_priority took the suffix off and left _priority_model), else the key that authenticated
        # the request and its own "priority" (1.2.5), else the run config's "priority", else normal.  Last the key's
        # "max_priority" caps whatever that came to (a capped request logs one line per key).  OpenAI's
        # "service_tier" is NOT this: it names a billing tier and is refused where the dialect checks it
        # (/v1/responses), it never steps another client's request aside.
        # P4-wire (F3/G): the model-id suffix is behind SAGUARO_PRIORITY_READS - off (the default), a "glm:high" id
        # is left exactly as it was before P4 (the suffix is part of the name the matcher sees, and no level is read
        # off it), so the OFF path is byte-identical to the base; on, apply_model_priority takes the suffix off and
        # leaves _priority_model (idempotent).
        if priority_reads_on():
            apply_model_priority(req)       # (P4: a "glm:high" id carries its level on the model name; idempotent)
        want, where = req.get("priority"), "priority"
        if want is None and req.get("_priority_header") is not None:
            want, where = req.get("_priority_header"), "X-Saguaro-Priority header"
        if want is not None:
            level = priority_level(want, where)
        elif req.get("_priority_model") is not None:
            level = req["_priority_model"]      # (P4: a "glm:high" model id, off the id by apply_model_priority)
        elif req.get("_key_priority") is not None:
            level = req["_key_priority"]        # (the key's own default, a level the handler stamped in)
        else:
            level = self.priority_default if self.priority_default is not None else PRIORITY_NORMAL
        cap = req.get("_key_max_priority")      # (the key's ceiling: the highest level it may run at)
        if cap is not None and level > cap:
            self._note_priority_cap(req.get("_key_label"), level, cap)
            level = cap
        req["_priority"] = level
        # SCHED-11 / ERR-10: the client's own deadline for its waits - the body's "max_wait_s", else the
        # X-Saguaro-Max-Wait header the handler stamped in (the body wins) - in seconds, above 0.  It ends the
        # waits as wait_expired (a 503 the client may retry) when it runs out; the server sets no deadline of its
        # own (D-009), so without one a request waits as long as it must.  A value that cannot be read is the 400,
        # as a bad sampling field is.
        want = req.get("max_wait_s")
        if want is None and req.get("_max_wait_header") is not None:
            want = req.get("_max_wait_header")
        if want is not None:
            if isinstance(want, bool):
                raise ValueError("max_wait_s: a number of seconds above 0")
            try:
                secs = float(want)
            except (TypeError, ValueError):
                raise ValueError("max_wait_s: a number of seconds above 0") from None
            if secs != secs or secs in (float("inf"), float("-inf")) or secs <= 0:
                raise ValueError("max_wait_s: a number of seconds above 0")
            req["_max_wait_s"] = secs
        # P5 item 4 (SCHED-4, D-035): the request's rank 0-9.  The body's "rank", else the X-Saguaro-Rank header
        # the handler passed in (the body wins); the request names no rank, its queue level names it (rank-share-
        # 141, D-018's old-class map: high / normal / low -> 8 / 5 / 2, ranks.LEGACY_RANKS, so the old classes
        # carry their precedence into the rank system - the decode share and the rank-ordered admission - without
        # a client asking one; normal -> 5 is the default, so only a high/low level changes anything, and an
        # explicit rank is never remapped).  The principal's ceiling - the key's own "max_rank", else the run
        # config's "rank_ceiling", else 5 - caps it, the derived rank included (SCHED-4: never above the
        # ceiling): a client may LOWER its rank (an agent being polite, D-018), never raise it above the
        # ceiling; a higher ask is clamped and logged (one line per key, as the priority cap's).  A bad value of
        # either is the 400.  The effective rank rides the wire-3 request frame (the gen/geni/bgen/bgeni messages'
        # optional "rank" field) once the wire carries it, and the engine's admission and the per-rank expert
        # counters read it from here.
        want, where = req.get("rank"), "rank"
        if want is None and req.get("_rank_header") is not None:
            want, where = req.get("_rank_header"), "X-Saguaro-Rank header"
        ceiling = req.get("_key_max_rank")
        if ceiling is None:
            ceiling = self.rank_ceiling
        if want is None:
            rank = ranks.LEGACY_RANKS[PRIORITY_NAMES.get(level, "normal")]   # (rank-share-141: the level's rank)
        else:
            rank = ranks.parse_rank(want, where)
        if rank > ceiling:
            self._note_rank_cap(req.get("_key_label"), rank, ceiling, derived=want is None)
            rank = ceiling
        req["_rank"] = rank
        if want is None:                        # (named by the level: a conversation's own level moves it, under this)
            req["_rank_cap"] = ceiling
        # PLAN-p124s: the model's live Turbo (control panel, sidecar) is the web app's own chats' setting only - an
        # API request (_api is the handler's own marker, never the client's word) runs exact unless its OWN `turbo`
        # field asks; one of the app's chats that says off keeps off - it overrides the panel's setting for itself
        if req.get("_api") == "web" and not isinstance(req.get("turbo"), dict):
            default = self.turbo_default   # (read once: a concurrent POST /api/turbo/options stores None between two reads and dict(None) is a 500)
            req["turbo"] = dict(default) if default else None
        if self.no_live_turbo():   # (no Turbo in these engines: the request runs exact)
            req["turbo"] = None
        # PLAN-p6-turbo (SPEC DET-6, D-034): nothing lossy runs unless the request's chat opted in AND the
        # model's config makes Turbo available.  A request that asks where the config does not is refused
        # (ERR-2's 400); where it does, the config's level is the ceiling the request runs at.  Only a request
        # that asks pays for reading the config - an exact one never does.
        # B14 (nits-g3; SPEC DET-6): `true` is the request's opt-in for the MODEL's level (turbo_registry's
        # resolve(): the ask at the config's level as its ceiling) - the gate resolves it against the config
        # like a dict ask's, and the 400 above is its where the config does not make it available.  A server
        # with no run config has no model level to consult and `true` names no parts of its own (unlike a dict
        # ask): it reads as off - the request runs exact, there being no config whose word could say otherwise.
        if req.get("turbo") is True and not self.config_path:
            req["turbo"] = None
        if turbo_live.turbo_on(req.get("turbo")) or req.get("turbo") is True:
            level = self.turbo_level(req["turbo"])
            if level is None:
                raise ValueError("turbo: this model's config does not make Turbo available "
                                 "(settings: {\"turbo\": {\"available\": true, \"level\": {...}}})")
            req["turbo"] = level
        bias = logit_bias_of(req.get("logit_bias"), len(getattr(self.tok, "tokens", None) or ()) or None)
        if bias and (getattr(self.engine, "info", None) or {}).get("logit_bias") != 1:
            raise ValueError("logit_bias: this engine does not apply token biases - update Saguaro (./saguaro.sh --setup)")
        # ignore_eos (vLLM's and llama.cpp's): the tokens that end an answer are banned, so it runs to max_tokens - as
        # llama.cpp does it, through the logit bias, so the text past the model's natural end stays text it would write
        ignore = req.get("ignore_eos")
        if ignore is not None and not isinstance(ignore, bool):
            raise ValueError("ignore_eos: true or false")
        if ignore:
            try:
                limit = int(req.get("max_completion_tokens") or req.get("max_tokens") or 0)
            except (TypeError, ValueError):
                limit = 0
            if limit <= 0:
                raise ValueError("ignore_eos: needs max_tokens (the answer would run until the context is full)")
            if (getattr(self.engine, "info", None) or {}).get("logit_bias") != 1:
                raise ValueError("ignore_eos: this engine does not apply token biases - update Saguaro (./saguaro.sh --setup)")
            bias = {**bias, **{t: -100.0 for t in sorted(self.stop_ids | self.eos_ids)}}
        # batch-logit-bias: a batch slot takes up to one entry per vocabulary id (its bias is dense: the count costs
        # nothing).  The ids were checked against this vocabulary above, so a longer list cannot get here - the count
        # is said anyway, as the engine says it (parse_slot_logit_bias), a 400 before anything is sent, never truncated
        why = bias_api.slot_bias_error(len(bias), len(getattr(self.tok, "tokens", None) or ()) or None)
        if bias and why:
            raise ValueError(why)
        if "logit_bias" in req or ignore:
            req["logit_bias"] = bias
        # logprobs need an engine that writes them (INFO logprobs=<n>: the DeepSeek and GLM engines); another would answer
        # without them, which a client that asked could not tell from a bug
        n = logprobs_of(req)
        if isinstance(req.get("top_logprobs"), str):
            req["top_logprobs"] = n
        top = (getattr(self.engine, "info", None) or {}).get("logprobs")
        if n is not None and not (isinstance(top, int) and top >= n):
            # (an engine without them - QFN's: the answer comes without logprobs, as Strata's server did; /health's
            #  capabilities say so - a 400 would break clients that always ask)
            req.pop("logprobs", None)
            req.pop("top_logprobs", None)
            if not getattr(self, "_lp_said", False):
                self._lp_said = True
                print("[saguaro] logprobs asked, but this engine does not report them: answered without", flush=True)

    def _note_priority_cap(self, label, asked, cap, what="priority"):
        return auth.note_priority_cap(self, label, asked, cap, what)   # (serve/auth.py: the one line per key)

    def _note_rank_cap(self, label, asked, ceiling, derived=False):
        """A request held to its principal's rank ceiling (P5 item 4, SCHED-4 / D-035): one line for the whole run
        per key (and one for the keyless - the server's own ceiling), naming the rank asked (or `derived` from the
        request's queue level) and the one kept -
        never the key itself (`label` is the key's name, or a short hash when it has none, as the priority
        cap's is).  Its own once-per-label set: a key capped on its priority never hides the rank's line."""
        mark = label if label is not None else ""
        if mark in self._rank_cap_said:
            return
        self._rank_cap_said.add(mark)
        print(f"[saguaro] rank {asked} {'from the queue level' if derived else 'asked'}, kept to the ceiling {ceiling}"
              + (f" for key '{label}'" if label is not None else " (no key: the server's rank ceiling)"),
              flush=True)

    def _note_preserve_thinking_ignored(self, mode):
        """PLAN-nc-preserve-thinking step 3: a preserve_thinking this model's renderer does not honour is never
        silence - one log line per server run per mode (the F11 unknown_names pattern: a bounded set under the
        status lock), naming the model and the modes it does honour; /health carries the same list."""
        with self.status_lock:
            first = mode not in self.preserve_thinking_ignored and len(self.preserve_thinking_ignored) < 16
            if first:
                self.preserve_thinking_ignored.add(mode)
        if first:
            print(f"[saguaro] preserve_thinking {mode!r} is ignored by {self.model}: this model's renderer honours "
                  f"{', '.join(self.template.preserve_thinking_modes)} only", flush=True)

    def _note_prio(self, level: int, out_tokens, decode_ms, read_tokens, read_ms, wait_ms=None) -> None:
        """P4 step 4: book a finished request into its queue level's tally (written/decode tok/s, read tok/s and read
        time, and its queue wait), so the 8-agent test can split the night's tally by priority.  `level` is the
        request's effective queue level (serve.request_priority, which carries the model-id suffix too); a level
        outside the three (a caller that never resolved one) is booked as normal."""
        name = PRIORITY_NAMES.get(level, "normal")
        prio_note(self.prio_stats.setdefault(name, prio_bucket()),
                  out_tokens, decode_ms, read_tokens, read_ms, wait_ms)

    def capabilities(self) -> dict:
        """What this engine does, for the web app and clients (the same keys for every engine): logprobs (how many
        alternatives, 0: none), images, conversations at once, the engine's kind, and whether it runs in bl33's
        repeatable testing mode (the same prompt gives the same tokens on every start)."""
        info = getattr(self.engine, "info", None) or {}
        top = info.get("logprobs")
        return {"engine": getattr(self, "engine_kind", None) or "maya",
                "logprobs": top if isinstance(top, int) else 0,
                "images": self.reads_images,
                "parallel": max(1, int(getattr(self.engine, "multi", 0) or 1)),
                "max_context": getattr(self.engine, "max_context", None),
                "repeatable": bool(getattr(self.engine, "repeatable", False))}

    def _qwen4_ids(self, messages, tools, kwargs, suffix):
        return qwen4.qwen4_ids(self, messages, tools, kwargs, suffix)   # (serve/families/qwen4.py)

    def render_ids(self, messages, tools, kwargs, suffix="") -> list[int]:
        return families.render_ids(self, messages, tools, kwargs, suffix)   # (serve/families/: the shared render)

    def set_shared(self, defaults) -> dict:
        """The Chat settings every client gets for what it leaves out; {} / None = clients use their own again."""
        self.shared = clean_shared_defaults(defaults)
        if self.shared_path:
            try:
                if self.shared:
                    Path(self.shared_path).write_text(json.dumps(self.shared, indent=1), encoding="utf-8")
                else:
                    Path(self.shared_path).unlink(missing_ok=True)
            except OSError as e:
                print(f"[saguaro] could not save the shared settings: {e}", flush=True)
        return self.shared

    def set_turbo_default(self, value) -> dict:
        """The model's live Turbo (PLAN-turbo-live, the control panel's per-model setting): lossy options the
        web app's own chats run with while they carry none of their own (PLAN-p124s: an API request gets Turbo
        only from its own fields).  It applies at once - no config rewrite, no reload - and is kept in a sidecar
        file for the next start; the engine's run config is not touched."""
        t = turbo_live.normalize_turbo(value)
        if self.no_live_turbo() and turbo_live.turbo_on(t):
            raise ValueError(f"Turbo: {self.no_live_turbo()}'s engine has none - its requests run exact")
        if turbo_live.turbo_on(t) and not self.turbo_available():
            # (PLAN-p6-turbo: the model's config makes Turbo available; storing a level here would only buy a
            #  400 on every chat that follows it)
            raise ValueError("Turbo: this model's config does not make Turbo available "
                             '(settings: {"turbo": {"available": true, "level": {...}}})')
        self.turbo_default = turbo_live.turbo_on(t)     # (off, None: the model answers exact unless a request says otherwise)
        if self.turbo_path:
            try:
                if self.turbo_default:
                    Path(self.turbo_path).write_text(json.dumps(self.turbo_default, indent=1), encoding="utf-8")
                else:
                    Path(self.turbo_path).unlink(missing_ok=True)
            except OSError as e:
                print(f"[saguaro] could not save the live Turbo setting: {e}", flush=True)
        return dict(self.turbo_default) if self.turbo_default else None

    def no_live_turbo(self) -> str | None:
        """The model's name when its engine has no live Turbo (NO_LIVE_TURBO by engine, or an engine whose INFO says
        turbo=0: Qwen4's Mac engine), else None."""
        name = NO_LIVE_TURBO.get(getattr(self, "engine_kind", None))
        if name is None and (getattr(getattr(self, "engine", None), "info", None) or {}).get("turbo") == 0:
            name = getattr(self, "model_name_pretty", None) or "this model"
        return name

    def turbo_available(self) -> bool:
        """PLAN-p6-turbo (SPEC DET-6): whether this model's config makes Turbo available - its
        `settings.turbo.available`.  The page shows no button and a request asking for Turbo is refused where
        it is false.  A server started without a run config has no model config to consult, so today's live
        Turbo stands there: the request's own opt-in is the only gate (an engine with no Turbo at all is
        `no_live_turbo`, which says so by name)."""
        if not self.config_path:
            return True
        return turbo_registry.available(models.read(Path(self.config_path)))

    def turbo_level(self, ask):
        """The level a request that asked for Turbo runs at (PLAN-p6-turbo item 1): the ask at the model's
        config level as its ceiling, in the shape the engine's line takes - or None where the model's config
        does not make Turbo available (check_request's 400).  A server with no run config runs what it is
        asked (turbo_available's rule), normalized as always."""
        if not self.config_path:
            return turbo_live.normalize_turbo(ask)
        cfg = models.read(Path(self.config_path))
        level = turbo_registry.resolve(cfg, ask)
        return None if level is None else turbo_live.normalize_turbo(level)

    @property
    def reads_images(self) -> bool:
        """Pictures are read: by the server's own reader, or by the model host's tower."""
        return self.vision is not None or bool(getattr(self.engine, "images", False))

    def turbo_skip_supported(self) -> bool:
        """PLAN-p5: whether this engine applies the skip half of the live Turbo.  The engines do (GLM, DeepSeek,
        MiniMax by their SeqTurbo bars, QFN since its s1 residency-table skip); QFN is the one that says so over
        the pipe - INFO turbo_skip=1, kept in the driver's facts - so only a QFN started from an older build,
        one that parses the key and leaves it off, answers false and the page hides the Skip choice.
        Every other engine takes skip: the default is true."""
        if getattr(self, "engine_kind", None) != "qfn":
            return True
        return str((getattr(self.engine, "info", None) or {}).get("turbo_skip") or "") == "1"

    def with_shared(self, req: dict, api: str) -> dict:
        """The request with the shared thinking level and max tokens filled in where it has none of its own."""
        s = self.shared
        if not s:
            return req
        req = dict(req)
        if "max_tokens" in s and not req.get("max_tokens") and not req.get("max_completion_tokens"):
            req["max_tokens"] = s["max_tokens"]
        effort = s.get("reasoning_effort")
        if effort:
            if api == "openai":
                ctk = req.get("chat_template_kwargs") if isinstance(req.get("chat_template_kwargs"), dict) else {}
                if not req.get("reasoning_effort") and not req.get("reasoning") and \
                        "enable_thinking" not in ctk and "reasoning_effort" not in ctk:
                    req["reasoning_effort"] = effort
            elif not req.get("thinking") and not req.get("output_config"):
                if effort == "none":
                    req["thinking"] = {"type": "disabled"}
                else:
                    req["output_config"] = {"effort": effort}
        return req

    def close_for_restart(self, why: str = "Saguaro is starting again"):
        """Before the server ends for an update: the engine, the pictures encoder and the MCP servers stop first."""
        return driver.close_for_restart(self, why)   # (serve/driver/: the stop before an update)

    def _card_hold_gate(self):
        """EngineDied with the holder's words when a live card hold covers this server's cards (PLAN card-hold)."""
        if self.card_hold_cfg is not None:
            why = card_hold_check(self.card_hold_cfg)
            if why:
                print(f"[saguaro] the model is not loaded again {asked_by()}: {why}", flush=True)
                raise EngineDied(f"the model is not loaded: {why}")

    def restart_engine(self):
        """Every engine start after the first passes here (review H2.2): the idle-unload reload, the restart after
        a death mid-request, the context reload - the card hold first, then engine.restart()."""
        self._card_hold_gate()
        self.engine.restart()

    def ensure_engine(self):
        """The engine running (the caller holds the FIFO): started again after an idle unload, or after it died in an
        earlier request (issue #27) instead of failing every request.  With --parallel several requests hold a place
        each: the first one starts it, the others wait for that start.  A start that fails is remembered (F2): for
        START_RETRY_S no request tries again - it gets the 503 with the reason - and after that a request tries to
        start the engine again (a card another program held frees up; hammering it every request only delays that).
        Before the load, MEM-9's card check (_check_card_room): a card a foreign process holds is not loaded into -
        CardInUse, and the request waits (Service._ensure_engine)."""
        if not hasattr(self.engine, "alive") or self.engine.alive():
            return
        # p3-unloaded-wait 4: the plan's need query - the engine's `--plan --json`, up to PLAN_NEED_QUERY_S on a
        # slow or stuck one - used to run inside the _engine_start lock (the card check's first read), so the
        # lock was held for the query's full span before the start began: every request waiting for the start
        # queued behind it, and /api/ps' "weights are loading" (lock.locked()) claimed a load that had not begun.
        # The need is a property of the spawn command, not of the start: asked here it warms the cache
        # _check_card_room reads inside the lock - the query itself unchanged (once per command, its answer or
        # its absence cached).  Two threads arriving at once may each run it: the answer is the same and the
        # query changes nothing the start reads.
        self._plan_cards()
        with self._engine_start:
            if self.engine.alive():                      # (another request started it meanwhile)
                return
            fail = self._start_failure
            if fail is not None and time.monotonic() - fail[0] < START_RETRY_S:
                left = START_RETRY_S - (time.monotonic() - fail[0])
                raise EngineDied(f"the engine did not start ({fail[1]}); trying again in about {left:.0f} s")
            # PLAN card-hold: a test holds the cards (./saguaro.sh --hold-cards, a test tool's own hold) - no start,
            # a 503 with the holder's words at once (the hold's end is the test's; a request waiting on it would
            # only sit there).  Before the card-room check: the test's own memory is no reason to wait.
            self._card_hold_gate()
            # MEM-9 (the unloaded clause) / D-038: the card's free memory against the load's plan need.  Not enough
            # because a foreign process holds it: no load is attempted (the game wins) - CardInUse, and the request
            # waits (heartbeats, the reason) until the memory frees and the load starts by itself.
            self._check_card_room()
            if self.unloaded:
                print(f"[saguaro] loading the model again after an idle unload {asked_by()} (a minute or so) ...",
                      flush=True)
            else:
                code = self.engine.exit_code() if hasattr(self.engine, "exit_code") else None
                words = f"exit code {code}" if code is not None else "exit code not reported yet: it is still ending"
                print(f"[saguaro] the engine had stopped ({words}); starting it again "
                      "(a minute or two) ...", flush=True)
            try:
                self.restart_engine()
            except RuntimeError as e:                    # (F2: the line driver's EngineStartFailed and the QFN
                why = " ".join(str(e).split())           #  driver's EngineDied / EngineStuck are all
                self._start_failure = (time.monotonic(), why)   # RuntimeErrors: one clean 503 with the reason,
                raise EngineDied(f"the engine did not start: {why}") from e   # never an exception no handler catches
                                                         #  that left the request with an empty body (P40, 12-04)
            self._start_failure = None
            self.unloaded = False
            self.stop_why = None                         # (running again: a death from here on is the engine's own)
            # the FIFO's places are the conversations the restarted engine reports: a start that came back with other
            # numbers (a different --parallel, no multi= at all) queued or over-admitted every request from here on
            places = max(1, int(getattr(self.engine, "multi", 0) or 1))
            if places != self.fifo.capacity:
                self.fifo.set_capacity(places)
            print("[saguaro] the engine is running again", flush=True)

    # ---- MEM-9 (the unloaded clause) / D-038: the card's free memory against the load's plan need -----------
    #
    # The question is the setup's own (saguaro.py's plan_verdict): the engine's `--plan` with the model config's
    # `--settings-file` and the config's own cards in the environment - the spawn's env IS the engine's, so the
    # CUDA_VISIBLE_DEVICES / HIP_VISIBLE_DEVICES in it name the cards the plan answers for.  Asking only
    # `--plan --json` (what this server did) is exit 2 on the real Qwen engine ("--plan needs --settings-file
    # <config>"), the need stays unknown and the wait never starts (ref/finding.txt 1); the tests passed because
    # the stand-in answered in the shape the server expected.
    #
    # What is compared is each card's MUST-STAY bytes - `devices[].must_bytes`, planner.hpp's DeviceLine::must:
    # the weights' share and, on card 0, the vision loan - against that card's free memory.  The experts are NOT
    # in it and are never waited for: planner.hpp sizes them into whatever the need leaves (DeviceLine::
    # expert_vram), so a figure that grew with the room would make a healthy machine wait for ever.  A card the
    # plan says can never hold its must (the must over the card's own capacity) is not waited for either: the
    # start's own line speaks (D-041 - over-allocation is reported, never refused).
    #
    # Free memory counts what THIS server's own engine gives back (its pid's bytes come off the used figure):
    # an idle unload's engine is gone but the driver may still list its memory, and that is ours, not foreign.
    # (Only the engine's: a resident picture encoder holds its VRAM for good, and counting it would hide a card
    #  that really is short.)

    def _settings_file_of(self, spawn):
        """The model config's path the engine is spawned with (`--settings-file <path>`: CFG-1's argv,
        tools/settings_schema.py's qfn_settings_args), or None - the command names no config for the plan to read."""
        args = [str(a) for a in (spawn[1] or [])]
        for i, a in enumerate(args[:-1]):
            if a == "--settings-file":
                return args[i + 1]
        return None

    def _plan_cards(self):
        """The load's per-card MUST-STAY need in MiB - [{"id", "must_mib", "cap_mib"}] - from the engine's
        `--plan --settings-file <config> --json`; None when there is nothing to measure against (no --plan, no
        settings file, an engine that could not run, an answer with no per-card must): today's start.  Asked once
        per spawn command (the answer is cached; a context change rewrites the command and asks again)."""
        spawn = getattr(self.engine, "spawn", None)
        if not spawn:
            return None
        key = repr(spawn)
        if self._plan_need_key != key:
            self._plan_need = self._ask_plan_cards(spawn)   # (before its key: a second thread that sees the key has the answer)
            self._plan_need_key = key
        return self._plan_need

    def _ask_plan_cards(self, spawn):
        """The engine's plan answer as the per-card must-stay need, or None: no plan mode, no settings file, it
        could not run, or its answer carries no per-card must (a planner from before `must_bytes`: no wait).  The
        engine's own environment and folder, as its start gets them - the cards in it are the config's cards."""
        exe, cwd, _log = spawn[0], spawn[2], None
        env = spawn[4] if len(spawn) > 4 else None
        ask = getattr(self.engine, "plan_question", None)   # (the model host plans from its own command line)
        cfg = None if ask else self._settings_file_of(spawn)
        if not ask and not cfg:
            return None                      # (the engine's --plan needs the config: exit 2 without it)
        kw = {"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0)} if os.name == "nt" else {}
        try:
            # stdin is not the server's: the plan is a one-shot question, and a program that reads its stdin (the
            # test fakes that answer every flag by serving) would sit on it until the timeout
            r = subprocess.run(ask or [str(exe), "--plan", "--settings-file", str(cfg), "--json"], cwd=cwd or None,
                               env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True,
                               timeout=PLAN_NEED_QUERY_S, **kw)
        except (OSError, ValueError, subprocess.SubprocessError):
            return None                      # (no plan mode, or it could not run: today's start)
        if r.returncode != 0:
            return None
        plan = _plan_json(r.stdout or "")
        if plan is None:
            return None
        devices = plan.get("devices")
        if not isinstance(devices, list) or not devices:
            return None
        out = []
        for d in devices:
            if not isinstance(d, dict):
                return None
            must = _plan_mib(d.get("must_bytes"))
            if must is None:
                return None                  # (an engine whose planner has no must_bytes: no wait)
            out.append({"id": d.get("id"), "must_mib": must, "cap_mib": _plan_mib(d.get("have_bytes")) or None})
            # (a card so full that the planner could not open it reads 0: its size is the telemetry's to say)
        return out or None

    def _plan_card_index(self, dev_id, env):
        """The card the telemetry reads for the plan's device `dev_id`: the engine's own numbering, mapped through
        the CUDA_VISIBLE_DEVICES / HIP_VISIBLE_DEVICES the spawn's environment carries (child_env: the config's
        cards, in the order the engine stages them).  With no such variable the engine sees every card in the
        driver's order, so its device is the card.  None when the environment names no such card."""
        visible = []
        for key in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES"):
            v = (env or {}).get(key)
            if v:
                try:
                    visible = [int(x) for x in str(v).split(",") if str(x).strip() != ""]
                except ValueError:
                    return None              # (a list this cannot read: no card to measure against)
                break
        try:
            d = int(dev_id)
        except (TypeError, ValueError):
            return None
        if d < len(visible):
            return visible[d]
        return d if not visible else None

    def _own_gpu_pids(self) -> set:
        """The pids of this server's own GPU processes whose memory comes back: the model's engine WHILE its proc
        object lives - the case the count-back reaches is an engine that ended badly and lingers (a crashed engine
        the driver may still list memory for; that memory is ours, MEM-9: foreign is another program's).  A clean
        idle unload is not one: close() clears the proc, so the next request's check finds no pid and simply waits
        out the driver's release (seconds) - the safe, self-healing direction, the memory not being free until the
        driver gives it back.  The picture encoder is NOT one: a resident encoder holds its VRAM for good, so
        counting it would hide a card that really is short."""
        pids = set()
        pid = getattr(getattr(getattr(self, "engine", None), "proc", None), "pid", None)
        if isinstance(pid, int) and not isinstance(pid, bool) and pid > 0:
            pids.add(pid)
        return pids

    def _cards_free_mib(self):
        """{card index: (free MiB, total MiB)} from the telemetry's own card readings - the Monitor's map of a GPU's
        source - with this server's own engine's bytes counted as free (it gives the memory back).  None when the
        telemetry cannot say (no card readings, no GPU, a Mac's unified memory): today's start measures nothing."""
        now = getattr(getattr(self, "telemetry", None), "now", None) or {}
        cards = now.get("vram")
        if not isinstance(cards, list) or not cards:
            return None
        ours = self._own_gpu_pids()
        out = {}
        for c in cards:
            if not isinstance(c, dict):
                return None
            used, total, index = c.get("used"), c.get("total"), c.get("index")
            if not isinstance(used, (int, float)) or not isinstance(total, (int, float)):
                return None
            if not isinstance(index, int) or isinstance(index, bool):
                return None
            procs = c.get("procs") if isinstance(c.get("procs"), dict) else {}
            for pid in ours:
                held = procs.get(pid)
                if isinstance(held, int) and not isinstance(held, bool) and held > 0:
                    used -= held
            out[index] = (int((total - used) // (1 << 20)), int(total // (1 << 20)))   # (a float reading: no >>)
        return out or None

    def _check_card_room(self):
        """MEM-9 (the unloaded clause) / D-038, before any load: every card's free memory against the load's
        must-stay need on it, card by card.  Short - a foreign process holds the memory (the model is unloaded, so
        what it holds is not ours): CardInUse.  No load is attempted while it holds (the game wins); the request
        waits and the load starts by itself when the memory frees.  Without a plan need or a free-memory reading
        there is nothing to measure against: today's start."""
        cards = self._plan_cards()
        if not cards:
            return
        free = self._cards_free_mib()
        if not free:
            return
        spawn = getattr(self.engine, "spawn", None) or ()
        env = spawn[4] if len(spawn) > 4 else None      # (the engine's own environment: the config's cards in it)
        short = []
        for c in cards:
            idx = self._plan_card_index(c["id"], env)
            reading = free.get(idx)
            if reading is None:
                return                       # (a card the telemetry does not read: nothing to measure against)
            card_free, card_total = reading
            if (c["cap_mib"] is not None and c["must_mib"] > c["cap_mib"]) or c["must_mib"] > card_total:
                continue                     # (this card can never hold it: the start's own line speaks)
            if card_free < c["must_mib"]:
                short.append((idx, card_free, c["must_mib"]))
        if not short:
            return
        idx, card_free, must = min(short, key=lambda x: x[2] - x[1])
        raise CardInUse(f"card {idx} has {card_free} MiB free and the load needs {must} MiB of it: {CARD_IN_USE}")

    def _ensure_engine(self, cancel, stat):
        """ensure_engine from a request's turn (Service._answer), with MEM-9 / D-038's wait: a start that finds the
        card held by another program (its free memory below the load's plan need) does not run - the request WAITS,
        a heartbeat every QUEUE_PING_S carrying the reason ("card in use by another program"), and the load starts
        by itself when the memory frees.  The client's own deadline (SCHED-11: X-Saguaro-Max-Wait / max_wait_s, the
        queue wait's deadline) ends the wait as wait_expired (ERR-10); without one there is none.  Every other
        start failure keeps today's F2 shape (a clean 503 with the reason)."""
        said = False
        while True:
            try:
                self.ensure_engine()
                return
            except CardInUse as e:
                if cancel is not None and cancel.is_set():
                    return                              # (the caller's cancel ends the wait, as everywhere)
                if self.stopping:
                    raise EngineStopped(f"stopped: {self.stop_why or 'the server is shutting down'}")
                deadline = getattr(cancel, "_strata_queue_deadline", None) if cancel is not None else None
                if deadline is not None and time.monotonic() >= deadline:
                    raise WaitExpired("the inference queue wait deadline expired; retry later") from None
                if not said:
                    said = True
                    stat.had_to_wait = True             # (R122's mark: it waits for the model - the non-streaming
                    print(f"[saguaro] a request waits: {CARD_IN_USE} - the load starts by itself when the memory "
                          f"frees ({e})", flush=True)   #  keep-alive and the streams' empty events are its)
                self.touch_telemetry()                  # (the free-memory reading stays fresh through the wait)
                yield "wait", {"reason": CARD_IN_USE}
                time.sleep(queue_ping_seconds())

    def _engine_ready(self) -> bool:
        """The engine runs, so its stdin takes a command (engines without an alive() are always ready here)."""
        return driver._engine_ready(self)   # (serve/driver/: the engine runs)

    def _vision_lends(self) -> bool:
        """The QFN engine lends CUDA0's VRAM to the elastic encoder with VLEND / VRECLAIM (its INFO says so), so the
        encoder can start and stop while batch slots decode; without it the engine only takes VRAM between requests."""
        return self.vision_lifecycle._vision_lends()

    def _vision_up(self):
        """The image turn's start for an elastic QFN encoder that is not running.  With a lending engine (VLEND) the
        caller holds its own FIFO place only: CUDA0's expert cache keeps elastic_mib free at its next quiet moment
        while the batch slots decode, then the encoder starts.  Without one the caller holds every FIFO place (no
        conversation decodes, the engine takes the VRAM command between requests).  If the cache cannot shrink (an
        engine that neither lends nor has --vram-elastic), the encoder starts anyway, as a resident one would."""
        self.vision_lifecycle._vision_up()

    @contextlib.contextmanager
    def _vision_active(self):
        """The encode region: the shared encoder's lend/reclaim bracket; QFN's elastic reader needs none (its up and
        down are this service's, around the encode)."""
        with self.vision_lifecycle._vision_active() as v:
            yield v

    def _vision_keep_hot(self):
        """The cheap-restart state after an idle stop: the elastic reader's weight files held in the OS file cache
        for elastic_keep_s (the process itself cannot idle without GPU memory - see the Vision class).  It costs no
        VRAM, so it outlives the stop; the VRAM (VRECLAIM) already went back at elastic_idle_s."""
        self.vision_lifecycle._vision_keep_hot()

    def _vision_idle_down(self, force: bool = False) -> str:
        """An elastic encoder idle for elastic_idle_s (or force) stops and the expert cache takes its VRAM back:
        "down", "busy" (an encode is running, or with a non-lending engine a request holds the engine, or a picture
        came more recently) or "nothing"."""
        return self.vision_lifecycle._vision_idle_down(force)

    def _vision_encode_image(self, src, up=lambda: None):
        """One picture's encode (P3 item 10, MEM-13): every picture reaches its encoder inside the tower's maximum
        input.  serve/server.py's Vision scales inside its own encode (scale_to_tower, before the cache key); the QFN
        elastic reader scales nothing itself - serve/qfn_engine.py is its source and the server does not hand-edit it -
        so its pictures are scaled here through the same one helper and handed over as bytes (its encode takes bytes),
        with last_picture_wh set so the overrun line names the picture's real size.  Every other family resizes inside
        its own encode (ds4 / hy4 / mm3's geometry) and carries no budget of its own: it gets the source untouched.
        `up` starts an elastic encoder: called only for a picture its cache does not hold (a client sends every
        picture of the conversation again with each turn)."""
        v = self.vision
        raw = v.load(src) if hasattr(v, "cached") else None
        if raw is not None:
            hit = v.cached(raw)
            if hit is not None:
                return hit
            src = raw
        if not isinstance(v, Vision) and getattr(v, "max_pixels", None) is not None:
            src, w, h = vision_scale.scale_to_tower(v.normalize(v.load(src) if raw is None else raw), v.max_pixels)
            v.last_picture_wh = (w, h) if w else None
        up()
        item = v.encode(src)
        if raw is not None:
            v.known(raw, item)
        return item

    def _vision_vover(self, line: str):
        """One interim `VOVER <mib>` line to the engine (P3 item 10, Q12): the encoder overran its loan by mib, and
        the engine absorbs the excess through the give-way table in order (p3-vision-loan-engine).  Fire-and-forget -
        it is an interim line, not a command with an answer, and it never waits on or stops the encode."""
        eng = self.engine
        mib = int(line.split()[1]) if len(line.split()) > 1 else 0
        if hasattr(eng, "vision_overrun"):
            eng.vision_overrun(mib)
        elif hasattr(eng, "_send"):
            eng._send(line)

    def _vision_used_mib(self) -> int | None:
        """The vision encoder process's measured use in MiB, for the overrun check (the server owns its telemetry):
        the device memory NVML lists for the encoder's pid - the same figure the loan is planned against, read from
        the Monitor's own card snapshot.  None when the encoder is gone or the card's processes cannot be listed (no
        GPU, or a driver that will not say): the overrun check then does nothing rather than guess."""
        v = self.vision
        proc = getattr(v, "proc", None) if v is not None else None
        if proc is None:
            return None
        try:
            tel = self.telemetry.snapshot() if getattr(self, "telemetry", None) else None
        except Exception:                             # noqa: BLE001 - a telemetry read never breaks the encode
            tel = None
        for card in ((tel or {}).get("now") or {}).get("vram") or []:
            used = (card.get("procs") or {}).get(proc.pid)
            if isinstance(used, int) and not isinstance(used, bool) and used > 0:
                return used >> 20
        return None

    def _vision_overrun(self, used_mib: int | None = None, picture_wh=None) -> dict | None:
        """The overrun check for one encode (MEM-13, D-026, D-031): when the encoder's measured use passed the
        planned loan, log + count it, absorb the excess (VOVER), and raise the stored peak - unless it wanted more
        than ~2x the peak, which is flagged as a probable vision bug and does NOT raise it.  The encode is never
        stopped.  used_mib defaults to the encoder's measured use; picture_wh is the picture's (width, height).
        -> the vision_overrun result dict, or None when there was nothing to measure."""
        if used_mib is None:
            used_mib = self._vision_used_mib()
        if used_mib is None:
            return None
        loan = self.vision_loan_mib if self.vision_loan_mib is not None else self.vision_peak_mib
        v = self.vision
        proc = str(getattr(getattr(v, "proc", None), "pid", "") or "") if v is not None else ""
        out = vision_overrun(used_mib, loan, picture_wh, proc=proc, cache_file=self.vision_cache_file,
                             peak_key=self.vision_peak_key, send_vover=self._vision_vover)
        if out["overrun"]:
            with self.status_lock:                      # (the very lock prometheus() copies the counters under: the
                self.vision_overrun_counts["total"] += 1   #  increments and the copy are one atomic pair, no torn read)
                if out["suspect"]:
                    self.vision_overrun_counts["suspect"] += 1
            if out["peak_raised"] and out["new_peak_mib"]:
                self.vision_peak_mib = out["new_peak_mib"]
        return out

    def start_vision_idle(self):
        """The idle-stop thread for an elastic encoder (does nothing for every other vision setup)."""
        self.vision_lifecycle.start_vision_idle()

    def unload(self, idle_for: float | None = None) -> str:
        """End the engine between requests: "unloaded", "not loaded", "busy" (a request is running or waiting, a context
        reload is on, or - with idle_for - one ran more recently than that) or "unsupported"."""
        return driver.unload(self, idle_for)   # (serve/driver/: the engine ended between requests)

    def idle_limit(self) -> float:
        """Seconds without a request before the model unloads: the last request's keep_alive, else the config's
        idle_unload_s; 0 = never."""
        return driver.idle_limit(self)   # (serve/driver/: the idle unload's limit)

    def start_idle_unload(self):
        return driver.start_idle_unload(self)   # (serve/driver/: the idle unload thread)

    def reloading(self) -> bool:
        with self.status_lock:
            return bool(self.reload) and self.reload.get("state") in ("waiting", "running")

    def context_limits(self) -> dict:
        """The dashboard's Context size: the range it offers and the engine's measured cost of the current one."""
        info = dict(getattr(self.engine, "info", {}) or {})
        rng = models.context_range(self.trained_context, self.engine.max_context, str(info.get("engine_kind") or ""))
        with self.status_lock:
            reload = dict(self.reload) if self.reload else None
        # a streamed cache's RAM (KV streaming: maya-mm3's VRAM lines' kv_ram - every position's K / V in pinned RAM,
        # the engine's own count at this context) and the RAM free now: the dashboard scales the one against the other
        kv_ram = sum(int(p.get("kv_ram") or 0) for p in getattr(self.engine, "vram", None) or [])
        ram = {}
        if kv_ram:
            try:
                import psutil
                vm = psutil.virtual_memory()
                ram = {"ram_gb": round(vm.total / 2**30, 1), "ram_free_gb": round(vm.available / 2**30, 1)}
            except Exception:  # noqa: BLE001 - psutil is optional: no RAM figures, no RAM warning
                pass
        return {"context": self.engine.max_context, **rng,
                "kv_gb": info.get("kv_gb"), "kv_ctx": info.get("kv_ctx"),
                "kv_resident": info.get("kv_resident") or 0,
                # the engine's own K/V bytes of one position (every layer, the dtype it runs), and the pinned host
                # K/V it holds now (streaming engines; 0 when allocated lazily) - the dashboard scales these, never a constant
                "kv_bytes_token": info.get("kv_bytes_token"), "kv_ram_bytes": info.get("kv_ram_bytes"),
                "kv_ram_gb": round(kv_ram / 2**30, 3) if kv_ram else None, **ram,
                "vram_gb": info.get("vram_gb"), "vram_slots": info.get("vram_slots"), "reload": reload,
                "load_s": getattr(self.engine, "load_s", None)}   # (the engine's last load: what a reload takes here)

    def set_context(self, n: int) -> dict:
        return admin.set_context(self, n)            # (serve/admin.py: the Settings' context reload)

    def think_budget_info(self) -> dict:
        """The dashboard's Thinking budget: tokens (0 = no limit), whether this model has a think block at all."""
        return {"budget": int(self.think_budget or 0),
                "supported": self._has_think_budget(),
                "saved": bool(self.config_path)}

    def _has_think_budget(self) -> bool:
        if not getattr(getattr(self, "engine", None), "closes_thinking", True):
            return self.host_close is not None
        return self.think_end_id is not None and getattr(self, "engine_kind", None) != "ik2"   # (ik2 reads none)

    def set_think_budget(self, value) -> dict:
        """The dashboard's Thinking budget: 0 or 256..262144 tokens.  It applies from the next request (think_budget is
        read per request, no restart) and is saved into the run config - marked as the user's own, so a setup or a
        switch keeps it."""
        if not self._has_think_budget():
            raise ValueError("this model has no thinking budget")
        n = maya_quants.check_thinking_budget(value)
        self.think_budget = n
        saved = False
        if self.config_path:
            p = Path(self.config_path)
            cfg = json.loads(p.read_text(encoding="utf-8-sig"))
            cfg["thinking_budget"] = n
            cfg.setdefault("installer", {})["thinking_budget_set"] = True
            tmp = p.with_name(p.name + ".tmp")
            tmp.write_text(json.dumps(cfg, indent=1), encoding="utf-8")
            os.replace(tmp, p)
            saved = True
        print(f"[saguaro] thinking budget: {n or 'no limit'}" + (" (saved)" if saved else ""), flush=True)
        return {"budget": n, "supported": True, "saved": saved}

    def port_info(self) -> dict:
        """The dashboard's Port: where the server listens, and whether a new port can apply at once (saguaro.py started
        this server and starts it again on the saved port) or only from the next start."""
        host, port = getattr(self, "listen", None) or ("127.0.0.1", None)
        return {"port": port, "host": host, "restarts": bool(os.environ.get("SAGUARO_RESTART_ON_UPDATE")),
                "saved": bool(self.config_path), "restarting": getattr(self, "port_restart", None)}

    def set_port(self, n: int) -> dict:
        return admin.set_port(self, n)               # (serve/admin.py: the dashboard's Port)

    def _save_run_config(self, patch: dict):
        """Keys into the run config, the way the Port setting saves it: read, update, write beside, replace."""
        p = Path(self.config_path)
        cfg = json.loads(p.read_text(encoding="utf-8-sig"))
        cfg.update(patch)
        tmp = p.with_name(p.name + ".tmp")
        tmp.write_text(json.dumps(cfg, indent=1), encoding="utf-8")
        os.replace(tmp, p)

    def network_info(self) -> dict:
        return admin.network_info(self)              # (serve/admin.py: the dashboard's Network)

    def set_allow(self, value) -> dict:
        return admin.set_allow(self, value)          # (serve/admin.py: the Network allow list)

    def set_priority_idle(self, value) -> dict:
        """The dashboard's Network: the low-priority idle grace, SAGUARO_PRIORITY_IDLE_S (5 s; 0 = no grace).
        The queue re-reads it on every grant check, so it applies at once; saved into the run config as
        "priority_idle_s" and set in this server's environment, which is where it is read from."""
        if isinstance(value, bool):
            raise ValueError("the idle grace must be a number of seconds")
        try:
            n = float(value)
        except (TypeError, ValueError):
            raise ValueError("the idle grace must be a number of seconds") from None
        if not 0 <= n <= 3600:                             # (NaN fails both sides of this)
            raise ValueError("the idle grace must be 0 (no grace) to 3600 seconds")
        if not self.config_path:
            raise ValueError("this server runs without a config, so the idle grace cannot be saved: "
                             "start it with SAGUARO_PRIORITY_IDLE_S")
        self._save_run_config({"priority_idle_s": int(n) if n.is_integer() else n})
        os.environ["SAGUARO_PRIORITY_IDLE_S"] = str(n)
        print(f"[saguaro] low-priority idle grace: {n:g} s - saved, the queue follows it now", flush=True)
        return {"idle_s": priority_idle_seconds()}

    # -------------------------------------------------------------- the Models page (serve/models.py)
    def models_root(self) -> Path:
        """Where the configs are: beside this server's own (saguaro.py's folder)."""
        return Path(self.config_path).parent if self.config_path else ROOT

    def set_aliases(self, aliases) -> None:
        """F11 (QFN #297's, on the one shared server): the run config's `aliases` - other names this model answers
        to (a list of names, or one comma-separated string), like llama-server's --alias.  ValueError for anything
        else; the model's own name is never among them (it is its served id already)."""
        if aliases is None:
            aliases = []
        if isinstance(aliases, str):
            aliases = aliases.split(",")
        if not isinstance(aliases, list) or not all(isinstance(x, str) for x in aliases):
            raise ValueError(f"aliases={aliases!r}: expected a list of model names")
        names = []
        for x in (x.strip() for x in aliases):
            if x and x != self.model and x not in names:
                names.append(x)
        self.aliases = names

    def model_names(self) -> list[str]:
        """F11: the loaded model's own names - the id /v1/models serves and the config's aliases."""
        return [self.model, *self.aliases]

    def alias_collisions(self) -> list:
        """F11 (review N2): the aliases that are also another installed model's name.  The gate answers the loaded
        model's own names first (model_names before the listing), so such an alias shadows that model on every
        answer path - a request for it is answered (and /models/load loads) by the loaded model; the shadowed one
        stays reachable only through the Models page's Switch.  A misconfiguration to warn about at startup, not
        to refuse (QFN's set_aliases has the identical semantics): (alias, the shadowed config's file) pairs.
        Empty when no alias collides - and when there are no aliases or no config to check against."""
        if not self.aliases or not self.config_path:
            return []
        entries = self.model_listing()
        run = next((m for m in entries if m["running"]), None)
        out = []
        for alias in self.aliases:
            hit = model_api.match_name(alias, entries)
            if hit is not None and (run is None or hit["file"] != run["file"]):
                out.append((alias, hit["file"]))
        return out

    def models_info(self) -> dict:
        return admin.models_info(self)               # (serve/admin.py: the Models page's listing)

    def _model_path(self, name) -> Path:
        name = str(name or "")
        p = self.models_root() / name
        if (not config_names.is_config_name(name) or not p.is_file()):
            raise ValueError(f"no model config named {name!r} here")
        return p

    def _is_running(self, p: Path) -> bool:
        return bool(self.config_path) and p.resolve() == Path(self.config_path).resolve()

    def _restart_busy(self):
        return driver._restart_busy(self)   # (serve/driver/: the restart guards)

    def model_settings(self, name, settings, dry_run: bool = False) -> dict:
        return admin.model_settings(self, name, settings, dry_run)   # (serve/admin.py: the Models page's settings)

    def turbo_info(self) -> dict:
        """The Turbo button: whether it is on, what switching it on changes in the engine's settings, and whether this
        server can start the engine again by itself.  A server with no run config (--config) has only the request-level
        half: the page's greedy decoding, thinking and prompts."""
        restarts = bool(os.environ.get("SAGUARO_RESTART_ON_UPDATE"))
        if not self.config_path:
            return {"on": bool(getattr(self, "turbo_mem", False)), "engine": False, "plan": {}, "env": {},
                    "restarts": False, "family": None}
        cfg = models.read(Path(self.config_path))
        return {**models.turbo_info(cfg), "engine": True, "restarts": restarts,
                "restarting": getattr(self, "model_restart", None)}

    def quality_info(self) -> dict:
        """The "Speed and accuracy" page (PLAN-settings-quality-page-1): the rounding/Turbo table
        (config/quality.toml, gated by tools/quality_check.py) with this server's values and card class
        (serve/quality.py).  Read-only - changing a value from the page is part 2; the rows say where to
        set it."""
        return quality.info(self)

    def set_turbo(self, on: bool) -> dict:
        """Turbo on or off.  The engine's part (models.turbo_enable / turbo_disable: the context, the expert skipping, the
        drafting, written into the run config) starts Saguaro again as a saved engine setting does, after the request in
        flight; nothing to restart where the engine already runs so (or without a run config).  The live per-request
        Turbo (the sidecar, this app's own chats) is a separate choice: the button never switches it on or off
        (PLAN-p124s) - only Settings > Turbo, live and the chat's bolt set it."""
        if not self.config_path:
            self.turbo_mem = bool(on)
            return self.turbo_info()
        p = Path(self.config_path)
        self._restart_busy()
        if os.environ.get("SAGUARO_RESTART_ON_UPDATE"):
            driver.settings_gate(self, p)
            driver.hold_gate(self)                   # (review H2.3: before Turbo's settings are written)
        out = models.turbo_enable(p) if on else models.turbo_disable(p)
        self.fifo.set_one(models.turbo_one_at_a_time(models.read(p) or {}))
        restarts = bool(out["changed"] and os.environ.get("SAGUARO_RESTART_ON_UPDATE"))
        if restarts:
            self._restart_into(p, "settings")
        print(f"[saguaro] Turbo {'on' if on else 'off'}: {p.name}" + (": Saguaro starts again" if restarts else
              " - the engine settings apply from its next start" if out["changed"] else " (the engine needs no restart)"),
              flush=True)
        return {**self.turbo_info(), "restarting_now": restarts, "changed": out["changed"]}

    def switch_model(self, name) -> dict:
        return admin.switch_model(self, name)        # (serve/admin.py: the Models page's Switch)

    def delete_model(self, name, files: bool = False, dry_run: bool = False, then=None) -> dict:
        return admin.delete_model(self, name, files, dry_run, then)   # (serve/admin.py: the Models page's Delete)

    def finish_delete(self):
        return admin.finish_delete(self)             # (serve/admin.py: the delete note the next server reads)

    def pull_slot(self):
        """The model download slot (serve/model_pull.py); SAGUARO_PULL_COMMAND (a JSON list with {model} and
        {quant}) replaces the setup's command - a test hook."""
        if self.puller is None:
            def command(ident, cfg, quant=None):
                hook = os.environ.get("SAGUARO_PULL_COMMAND")
                if not hook:
                    return model_pull.setup_command(ident, cfg, quant)
                return [a.replace("{model}", ident).replace("{quant}", quant or "")
                        for a in json.loads(hook)]
            self.puller = model_pull.Puller(self.models_root(), command)
        return self.puller

    def pull_model(self, ident) -> dict:
        cfg = models.read(Path(self.config_path)) if self.config_path else None
        return self.pull_slot().start(ident, cfg).snapshot()

    def delete_installed(self, name) -> dict:
        """DELETE /api/delete and the Models page: the model's config and its own files (models.delete_plan
        never lists a file another config runs from).  Not the running model, not during a download."""
        p = model_api.find_config(self.models_root(), name)
        if p is None:
            raise KeyError(name)
        if self._is_running(p):
            raise ValueError(f"{p.name} is the model running now: load another model first")
        if self.pull_slot().busy():
            raise ValueError("a model is downloading; delete when it is done")
        return self.delete_model(p.name, True)

    def model_listing(self) -> list:
        return models.described(self.models_root(), self.config_path)   # (every request with a model name asks this)

    def expires_at(self):
        limit = self.idle_limit()
        return (self.last_request_at or self.started_at) + limit if limit else None

    def delete_leftover(self, path) -> dict:
        """The Models page's files no model uses: one deleted (models.delete_leftover)."""
        out = models.delete_leftover(self.models_root(), path)
        print(f"[saguaro] {out['deleted']} deleted ({out['freed'] / 2**30:.1f} GB): no model here used it", flush=True)
        return out

    def _restart_into(self, p: Path, why: str):
        return driver._restart_into(self, p, why)   # (serve/driver/: the switch note + the restart thread)

    def _restart_for_models(self, name: str, why: str):
        return driver._restart_for_models(self, name, why)   # (serve/driver/: the models restart)

    def storage(self) -> dict | None:
        """The model's folder and the free space on its drive (About)."""
        if not self.model_dir:
            return None
        try:
            import shutil
            u = shutil.disk_usage(self.model_dir)
            return {"path": str(self.model_dir), "free": u.free, "total": u.total}
        except OSError:
            return None

    def report(self) -> str:
        """A plain-text report for an issue (the dashboard's Copy report): versions, this PC, the engine's facts, the
        run config without its secrets, and the engine log's telling lines."""
        tel = self.telemetry.snapshot() if getattr(self, "telemetry", None) else {"now": {}, "static": {}}
        hw, st = tel.get("now") or {}, tel.get("static") or {}
        gib = lambda b: f"{b / 2**30:.1f} GB" if isinstance(b, (int, float)) else "?"  # noqa: E731
        import platform
        out = [f"Saguaro {SAGUARO_VERSION or '?'} - report of {time.strftime('%Y-%m-%d %H:%M')}",
               f"System: {platform.platform()}, Python {platform.python_version()}",
               f"GPU: {st.get('gpu_name') or 'not readable'} ({gib(hw.get('gpu_mem_total'))} VRAM)",
               f"CPU: {st.get('cpu_name') or '?'}, {st.get('threads') or '?'} threads; RAM {gib(hw.get('ram_total'))}",
               f"Model: {self.model}" + (f" ({self.model_label})" if self.model_label else "") +
               f", context {self.engine.max_context}"]
        info = dict(getattr(self.engine, "info", {}) or {})
        if info:
            out.append("Engine: " + " ".join(f"{k}={v}" for k, v in sorted(info.items())))
        if self.config_path:
            try:
                cfg = json.loads(Path(self.config_path).read_text(encoding="utf-8-sig"))
                secret = re.compile(r"key|token|secret|password", re.I)
                env = {k: ("***" if secret.search(k) else v) for k, v in (cfg.get("env") or {}).items()}
                out.append(f"Config: {Path(self.config_path).name}: args {' '.join(map(str, cfg.get('args') or []))}; "
                           f"gpu {cfg.get('gpu')}; env {json.dumps(env)}")
            except (OSError, ValueError):
                pass
        for log in getattr(self.engine, "log_paths", None) or [getattr(self.engine, "log_path", None)]:
            if not log:
                continue
            try:
                with open(log, "rb") as f:
                    f.seek(0, 2)
                    f.seek(max(0, f.tell() - (2 << 20)))
                    lines = f.read().decode("utf-8", "replace").splitlines()
                keep = [ln for ln in lines if REPORT_LINES.search(ln)]
                out += ["", f"Engine log ({log}), the telling lines of the last 2 MB:"] + keep[-150:]
            except OSError:
                pass
        return "\n".join(out) + "\n"

    def start_telemetry(self):
        """The hardware sampler behind GET /metrics (serve/telemetry.py), recording this server's tok/s too."""
        if getattr(self, "telemetry", None) is None:
            from serve.telemetry import Telemetry
            self.telemetry = Telemetry(extra=lambda: {"tok_s": self._tok_s(), "tok_s_mean": self._tok_s_mean(),
                                                    "prefill_tok_s_mean": self._prefill_tok_s_mean(),
                                                    "prefill_tok_s": self._prefill_tok_s()},   # (the sparkline's read rate)
                                       gpu_index=int(getattr(self, "gpu_index", 0) or 0),
                                       gpu_indices=getattr(self, "gpu_indices", None),
                                       amd=getattr(self, "backend", None) == "hip",
                                       intel=getattr(self, "backend", None) == "intel",
                                       busy=lambda: bool(self.active or self.status.get("busy") or self.status.get("queued")))
            if isinstance(self.engine, StrataEngine):
                self.engine.gpu_busy = self._gpu_busy     # the stall watchdog's third sign of work
        self.start_queue_watch()

    def touch_telemetry(self) -> None:
        """A request starts: the hardware sampler returns to its once-a-second pace now (an idle server samples slower)."""
        tel = getattr(self, "telemetry", None)
        if tel is not None:
            tel.touch()

    def start_queue_watch(self):
        """A queue that has stopped moving says so, every QUEUE_WARN_S, with what holds the engine and what is waiting:
        a FIFO place that is never given back (a request waiting on an engine line that never came, a place leaked by
        an error) makes every later request wait for ever, and until this line appeared nothing said anything - the
        server looked idle, the requests piled up, and none of them expired."""
        return srv_queue.start_queue_watch(self)   # (serve/queues.py: the queue watchdog)

    def _gpu_busy(self) -> bool:
        """Any of the engine's GPUs busier than STALL_GPU_BUSY in the telemetry's last sample (one a second)."""
        now = self.telemetry.now
        utils = [g.get("util") for g in now.get("gpus") or []] or [now.get("gpu_util")]
        return any(isinstance(u, (int, float)) and u > STALL_GPU_BUSY for u in utils)

    def _tok_s(self):
        """PLAN-f8: the engine-total WRITE rate - the tokens actually emitted per second over the last sampled
        second, summed over every chat (the drivers' token hooks feed it, as the reads feed _prefill_tok_s).
        One sample per second (RATE_SAMPLE_S), no window averaging; a second with no token samples 0.  The sample
        is returned even when the answer has just ended: the last second's tokens were written in that second.
        A per-second figure above the peak becomes the peak (_note_peak: ungated)."""
        return self.metrics_tracker._tok_s()

    def _note_peak(self, tok_s, tokens, when, engine=False):
        """The Monitor's peak decode (status_lock held): the highest per-second write sample seen (PLAN-f8: no
        gating - with correct per-second data the peak comes out right on its own) - rounded as shown
        (0.1 tok/s).  engine=True records the separate peak_decode_engine: the engine TOTAL's per-second sample
        over several chats writing at once; peak_decode itself is only ever one chat's own speed."""
        return self.metrics_tracker._note_peak(tok_s, tokens, when, engine=engine)

    def _tok_s_mean(self):
        """The whole-request mean since the first token (the old formula), kept so the two can be compared."""
        return self.metrics_tracker._tok_s_mean()

    def _prefill_tok_s_mean(self):
        """Engine-reported mean over newly read tokens, excluding the cached prefix."""
        return self.metrics_tracker._prefill_tok_s_mean()

    def _prefill_tok_s(self):
        """PLAN-f8: the engine-total READ rate - the tokens actually finished per second over the last sampled
        second, summed over every read in flight.  The bookings come from the drivers' read hooks (_note_read /
        _note_hb): QFN's RHB done= is counted per layer over every card of a split (read_progress.hpp), plus the
        in-flight unit's passed share where done still stands at its start (an older engine), and the PP / BRP /
        BRA lines the reads' whole chunks.  One sample per second (RATE_SAMPLE_S), no window averaging: 0 in a
        second in which nothing advanced - a stalled read shows 0, never a frozen figure - and no spike at a
        read's end: its tokens were booked second by second while it ran.  A read shorter than a second (most
        agent turns on a cached prefix) still shows: the sample is returned after the read ended - its tokens
        were read in that second."""
        return self.metrics_tracker._prefill_tok_s()

    def _sample_rates(self, now):
        """(status_lock held; PLAN-f8) the per-second samples (RateSampler): the engine totals (every read in
        flight's booked tokens; every token emitted) and each chat's own read and write.  Between samples the last
        value stands; a second in which nothing advanced reads 0.  The peaks are the highest samples seen, ungated:
        peak_prefill / peak_decode one chat's own, the *_engine ones the totals."""
        return self.metrics_tracker._sample_rates(now)

    def _book_read(self, stat, n_read, now):
        """(status_lock held; PLAN-f8) a read step - the request's read tokens so far, n_read (a beat's done +
        share, a PP / BRP / BRA step): what it adds above the request's high-water mark (its booked count) goes into
        the request's and the engine's per-second samplers.  Booked against the high-water mark, never as a step's
        delta: a split read's BRP (whole chunks the last card finished) trails the beats' per-layer done=, and a
        step that corrects read_pos down would have its tokens booked again on the way back up.  A real re-read
        (the restart branch, or a new admission leg starting below the mark) resets the mark."""
        return self.metrics_tracker._book_read(stat, n_read, now)

    def _book_write(self, stat, n, now):
        """(status_lock held; PLAN-f8) the write counterpart of _book_read: the answer's tokens so far, n."""
        return self.metrics_tracker._book_write(stat, n, now)

    def _read_open(self, stat, now):
        """One read of one request begins: its interval joins the list the window spreads reads over."""
        return self.metrics_tracker._read_open(stat, now)

    def _read_close(self, stat, at=None):
        """(status_lock held) the read is over - its answer's first token, a retry, or the request ending: the whole
        count stands with its span for the window to spread it over."""
        return self.metrics_tracker._read_close(stat, at=at)

    def _read_exact(self, stat, tokens):
        """(status_lock held) the engine's exact new tokens for this request's read stand as its count, spread over
        the read's real span (the engine taking it -> its first token) - progress steps only ever previewed it."""
        return self.metrics_tracker._read_exact(stat, tokens)

    def _read_prune(self, now):
        """(status_lock held) closed reads no window can reach anymore leave the list; an open one always stays."""
        return self.metrics_tracker._read_prune(now)

    def _read_span_s(self, stat, now) -> float:
        """P124v2: the read's own elapsed span on the server's clock - the closed legs' wall time plus
        the open leg's OWN time (from its own start: read_leg_ms already sums the closed legs, so a leg
        re-opened after a close WITHOUT a start hook - a late step after BRA / after the first token -
        must not re-count the closed legs' time from engine_t0; review round 5 nit),  with the staging
        time (the engine's stage_ms: the reused prefix's RAM -> VRAM copy, not read time) left out.
        0.0 when the server never saw the read's start (no start hook: the engine's own pair is the
        figure then); a closed read's span stands at its end."""
        return self.metrics_tracker._read_span_s(stat, now)

    def _own_read_rate(self, st, now, n_own) -> float:
        """One chat's live read rate (PLAN-f8): its own per-second sample - the prompt tokens this chat's read
        actually finished in the last sampled second (booked by _note_hb / _note_read from the engine's RHB
        beats and PP lines), 0.0 in a second in which nothing advanced.  The cumulative readout this replaces
        (counted tokens over the read's own span) is what showed ~0 during a read and a spike at its end: a
        pipelined read's tokens only landed in done= when its chunks retired, and the span divided them by the
        read's whole age.  `n_own` is kept for the callers and ignored - the sample needs no bookkeeping."""
        return self.metrics_tracker._own_read_rate(st, now, n_own)

    def _read_counted(self, stat) -> int:
        """The prompt tokens this request's reads have counted (closed intervals plus an open one's steps) - what
        the Monitor's figures and the tests read back.  int(): the -> int annotation stands even if a booking
        ever hands a fractional step (the RHB share at _note_hb is already booked whole)."""
        return self.metrics_tracker._read_counted(stat)

    def _read_start(self, stat):
        """(a driver's hook) the engine took this request - a QFN admission after its wait for a slot says so too:
        its read's interval starts HERE (a queue wait inside the turn is no read time), the previous leg closes."""
        return self.metrics_tracker._read_start(stat)

    def _note_read_safe(self, *a):
        """_note_read for the drivers' read callbacks: a Monitor figure must never fail the request it watches."""
        return self.metrics_tracker._note_read_safe(*a)

    def _turn_record(self, stat, ids, n, finish, err, last, read_n, eng_read, end) -> None:
        """(status_lock held) this turn's record into self.turns (serve/turn_record.py, schema 1): the server's own
        clocks for the queue, first token and writing; the engine's own figures (its DONE / BDONE / BRA / RDONE) for
        what it reused, read and drafted.  Bookkeeping only: a fault here is said once and never fails the turn."""
        return self.metrics_tracker._turn_record(stat, ids, n, finish, err, last, read_n, eng_read, end)

    def _note_hb_safe(self, *a):
        """_note_hb for the drivers' heartbeat hook: a Monitor figure must never fail the request it watches."""
        return self.metrics_tracker._note_hb_safe(*a)

    def _note_hb(self, stat, hb):
        """(a driver's hook, PLAN-u5-read-heartbeat + PLAN-p124v-read-rate) the engine's own ~four-times-a-second
        report of a read in flight: its stage (staging the reused prefix from RAM, or new tokens being read),
        done / new (new tokens done of the total), reused, and the read's own clocks - ms over its whole read
        time and rt = ms - stage_ms over the part of it actually spent READING.  It refreshes the chat's live
        figures every beat and books the counted tokens in as a normal read step, pairing them with the READ's
        own time (rt): the request's live rate is then done / rt - the tokens really read over the time the read
        really ran, with no staging / restore / queue / decode time mixed in (that mixing is what showed
        single-digit tok/s during a read that runs at 100-800).  The beat's own interval rate is NOT a peak
        candidate: only the readout itself feeds the peaks.  Nothing counts while it stages (the share is of a
        chunk being READ); while a chunk is being read its passed share counts (P124v2, below)."""
        return self.metrics_tracker._note_hb(stat, hb)

    def _note_read(self, stat, n_read, tok_s=None, exact=False, prov=False, read_ms=None):
        """A read step of one request: the drivers' PP lines and the batch slots' read counters call this (through
        the hook run() installs on the engine's thread-local) with the prompt tokens IT has read now - the reused
        prefix left out.  It counts into THIS request's read interval (the engine's on_read_start, or its first
        step, opens one) - which is how the engine-total window spreads it - and the request's own read span.
        exact=True: the engine's own final figures for this read (its BRA line): they stand as THE count, topping the
        steps' suggestion up or correcting it, negative included - and they END the read: its interval closes here,
        so its tokens spread over the read itself instead of piling into the window it finished in.
        prov=True: a slot admission's BRP step: its progress may count from the prompt's start, so it only gives
        the live figure (the engine's own tok/s) and the read's wall span - it never counts tokens or a peak.
        read_ms (PLAN-qfn-per-request-read-stats): the engine's OWN milliseconds this request's read has run
        (PP/BRP read_ms=, RDONE / BRA ms=) beside its own counted tokens - when it comes, the request's rate IS
        new_read / read_ms: no shared reader's clock, no wall time since the engine took it."""
        return self.metrics_tracker._note_read(stat, n_read, tok_s=tok_s, exact=exact, prov=prov, read_ms=read_ms)

    def _note_peak_read(self, tok_s, tokens, when, span=None, engine=False):
        """The Monitor's peak Prefill (status_lock held): the highest per-second READ sample seen (PLAN-f8: no
        gating - with correct per-second data the peak comes out right on its own), rounded as shown.  The
        samples are the booked tokens over the second they actually finished in, so the peak is a read's true
        speed - never a burst read as a rate, never a summed figure mislabelled as one chat's.  engine=True
        records the separate peak_prefill_engine: the engine TOTAL over several reads at once; peak_prefill
        itself is only ever ONE read's own speed.  (`span` is accepted and ignored: the old minimum-window gate
        is gone.)"""
        return self.metrics_tracker._note_peak_read(tok_s, tokens, when, span=span, engine=engine)

    def _wall_tick(self):
        """The totals' wall clocks (status_lock held): the seconds during which at least one prompt was being read,
        and those during which at least one answer was being written.  The requests' summed prompt_ms / decode_ms add
        the same seconds once per chat; the totals' "N tokens at X tok/s" divides by these, so it stands under overlap.
        Called wherever a request takes or gives back an engine place, answers its first token, or ends."""
        now = time.time()
        reading = any(r.at_engine and r.first_token is None for r in self.running)
        writing = any(r.at_engine and r.first_token is not None for r in self.running)
        if reading and self.read_wall_since is None:
            self.read_wall_since = now
        elif not reading and self.read_wall_since is not None:
            self.read_wall_s += now - self.read_wall_since
            self.read_wall_since = None
        if writing and self.decode_wall_since is None:
            self.decode_wall_since = now
        elif not writing and self.decode_wall_since is not None:
            self.decode_wall_s += now - self.decode_wall_since
            self.decode_wall_since = None

    def _wall_seconds(self):
        """(status_lock held) (read_s, decode_s) to now - an open interval counts as it goes (nothing to close)."""
        now = time.time()
        read_s = self.read_wall_s + (now - self.read_wall_since if self.read_wall_since is not None else 0.0)
        decode_s = self.decode_wall_s + (now - self.decode_wall_since if self.decode_wall_since is not None else 0.0)
        return round(read_s, 3), round(decode_s, 3)

    def _chats_list(self, now):
        """The Monitor's "Now": one row per request queued or with the engine, built from the per-request
        state (not the single shared status), both drivers - ids stable for the request's life.  Each row: its
        own read/write progress and rates, and - when the engine reports kv_bytes_token - the cache its context
        costs now, split VRAM / RAM where the cache streams (kv_resident positions in VRAM, the rest pinned RAM)."""
        info = getattr(self.engine, "info", None) or {}
        kbt = info.get("kv_bytes_token")
        kbt = float(kbt) if isinstance(kbt, (int, float)) and not isinstance(kbt, bool) and kbt > 0 else None
        win = info.get("kv_resident") if isinstance(info.get("kv_resident"), (int, float)) else 0
        stream = bool(kbt) and 0 < win < self.engine.max_context
        rows = []
        for st in sorted(self.waiting, key=lambda r: r.queued_at or 0.0):
            rows.append({"id": st.id, "cid": getattr(st, "cid", None), "label": st.api, "conv": st.conv.id if st.conv else None,
                         "state": "queued", "phase": None,
                          "priority": st.priority, "paused_for_priority": st.paused_for_priority,   # (R122)
                          "key": st.key_name,           # (1.2.5: the key's name beside its priority)
                         "prompt_tokens": st.prompt_tokens or None, "prompt_read": None, "prompt_total": None,
                         "generated": 0, "max_tokens": st.max_tokens, "tok_s": None, "prefill_tok_s": None,
                         "turbo": dict(st.turbo) if st.turbo else None,
                         "prefill_shared": False, "context_used": st.prompt_tokens or 0,
                         "elapsed_s": round(now - st.queued_at, 1) if st.queued_at else None})
        for st in sorted(self.running, key=lambda r: r.started or 0.0):
            v = st.view(now)
            state, ph = v["state"], v["phase"] or ""
            if state == "writing":                # (the same phase detection the single live.phase uses, per request)
                state = "thinking" if ph == "thinking" else \
                    "tool" if ph.startswith("writing a tool call") or ph == "tool call complete" else "writing"
            # its own read: the engine's new_read / read_ms when its lines carry them (per-request read stats),
            # else the tokens counted for THIS chat over the time since the engine took it
            n_own = self._read_counted(st) if state == "reading" else 0
            rate = self._own_read_rate(st, now, n_own)
            entry = dict(v, id=st.id, label=st.api, conv=st.conv.id if st.conv else None, state=state,
                         prefill_tok_s=round(max(0.0, rate), 1) if state == "reading" and rate else None)
            hb = getattr(st, "read_hb", None)          # U5 read heartbeat: the engine's ~1-per-second report of
            if state == "reading" and hb and now - hb.get("at", 0.0) <= 3.0:   #  the read in flight (a stale one
                entry["read_stage"] = hb.get("stage")  #  is none: the engine stopped reporting, or went quiet)
                entry["read_done"], entry["read_new"] = hb.get("done"), hb.get("new")
                entry["read_reused"] = hb.get("reused")
            used = (st.prompt_tokens or 0) + (st.generated or 0)
            entry["context_used"] = used
            if kbt:
                entry["cache_vram_bytes"] = int(min(used, win) * kbt) if stream else int(used * kbt)
                entry["cache_ram_bytes"] = int(max(0, used - win) * kbt) if stream else 0
            rows.append(entry)
        return rows

    def _conv_prune(self, now):
        """(status_lock held) drop conversations idle past conv_idle_s, and the least recently used ones while the
        table is over conv_max - a turn in the engine always keeps its row."""
        for k in [k for k, c in self.convs.items() if c.stat is None and now - c.last_active > self.conv_idle_s]:
            del self.convs[k]
        while len(self.convs) > self.conv_max:
            gone = next((k for k, c in self.convs.items() if c.stat is None), None)
            if gone is None:
                break
            del self.convs[gone]

    def _conv_open(self, ids, api, words, stat, gen_tail=0, meta=None) -> Conversation:
        """(status_lock held) the row this request continues: the LONGEST conversation whose last prompt - without
        the open reply's generation tail - this prompt starts with (the engine's prefix reuse works the same way:
        it never reaches past where two prompts diverge); none -> a row of its own (the table is an LRU, idle rows
        expire).  A fork: the branch that ran first advanced that row's last prompt, so the second no longer starts
        with it and takes its own row.  The turn count goes up the moment the request joins a row, so the row says
        "turn 14" while the fourteenth turn is still being written.  `meta` is the request's client identity
        (client_identity, PLAN-conv-titles): a NEW row takes its label by step 2's rule (_conv_session_label) and
        joins the client's session; a continued row keeps its label and its session (_conv_session_touch).  With
        SAGUARO_LOG_CLIENT_META=1 a new conversation says once what the client sent beside its prompt (step 1).

        PLAN-p6-turbo item 4 (SPEC DET-6, LIFE-I5): the row is tagged with the mode it was made in - exact or
        Turbo (turbo_registry.mode_of, from this request's own Turbo) - and only a row of the SAME mode is
        continued.  A Turbo turn's prefix is never picked up by an exact chat, and an exact one's by a Turbo
        chat: the K/V behind a continued row was made under that mode, and the two never mix."""
        now = time.time()
        n = max(0, len(ids) - gen_tail)
        mode = turbo_registry.mode_of(getattr(stat, "turbo", None))
        best = None
        for c in self.convs.values():                   # (the LRU holds <= CONV_MAX candidates; longest match wins)
            if c.mode == mode and 0 < c.cont_len <= n and c.cont_hash == conv_hist_hash(ids[:c.cont_len]):
                if best is None or c.cont_len > best.cont_len:
                    best = c
        if best is not None:
            self.convs.move_to_end(best.key)
            if words and not best.words:
                best.words = words
            self._conv_session_touch(best, meta, now)
            best.api, best.stat, best.last_active = api or best.api, stat, now
            best.turns += 1
            self._conv_prune(now)
            return best
        c = Conversation(next(self._conv_ids), api, words or "")
        c.mode = mode
        self.convs[c.key] = c
        c.stat, c.last_active, c.turns = stat, now, 1
        self._conv_session_label(c, words, meta, now, n)
        if meta and os.environ.get("SAGUARO_LOG_CLIENT_META"):   # (step 1: once per NEW conversation, never per
            print(f"[saguaro] conv {c.id}: new conversation from {api or '?'}: {conv_meta_text(meta)}", flush=True)  #  request)
        self._conv_prune(now)
        return c

    def _conv_session_put(self, sid, rec, now, changed=False):
        """(status_lock held) the session registry's door (PLAN-conv-titles): a record in with its last-seen
        time now, the least recently seen dropped while the table is over CONV_SESSIONS_MAX.  `changed`: the
        record is new or its label was rewritten - then the sidecar keeps the change (step 3); a mere last-seen
        refresh does not write the file on every turn."""
        self.conv_sessions[sid] = rec
        rec["at"] = now
        self.conv_sessions.move_to_end(sid)
        while len(self.conv_sessions) > CONV_SESSIONS_MAX:
            self.conv_sessions.popitem(last=False)
        if changed:
            self._conv_sessions_save()

    @staticmethod
    def _conv_session_rec(label, now):
        """A session record's whole shape (PLAN-conv-titles step 4): the label, when it was last seen, the
        session's engine conversations in order (each a summary, below), and the compaction story - how many
        times the session was compacted, when the last one was and the context size it compacted at, so the
        Monitor can mark over-compaction.  `convs` and the counts are this start's knowledge: the sidecar keeps
        the label alone (step 3), a restart begins the story again."""
        return {"label": label, "at": now, "convs": collections.OrderedDict(),
                "compacted": 0, "last_at": None, "last_ctx": None}

    @staticmethod
    def _conv_summary(rec, c, now, turns=None, ctx=None, vram=None, ram=None):
        """(status_lock held) the session record's summary of one of its conversations (PLAN-conv-titles step
        4): made on the conversation's first turn, refreshed as the row's figures move, kept when the row leaves
        the cache - the Monitor's expanded session row lists them, each with its context and where its cache
        still sits.  The label follows the row's (a client title or the session's).  They stay in the order the
        session's conversations happened (oldest first), so the expanded row reads as the session's history."""
        key = str(c.id)
        s = rec["convs"].get(key)
        if s is None:
            s = {"id": c.id, "label": c.title or c.words or "", "turns": 0, "ctx": 0,
                 "vram": None, "ram": None, "compaction": conv_is_compaction(c.words), "at": now}
            rec["convs"][key] = s
        s["label"] = c.title or c.words or s["label"]
        if turns is not None:
            s["turns"] = turns
        if ctx is not None:
            s["ctx"] = ctx
        if vram is not None:
            s["vram"] = vram
        if ram is not None:
            s["ram"] = ram
        s["at"] = now
        return s

    def _conv_session_label(self, c, words, meta, now, prompt_n=0):
        """(status_lock held) PLAN-conv-titles step 2: the label a NEW conversation row takes, and its place in
        the client's session.  A client-given title wins (client_title: metadata.title or similar - never the
        X-Title header, which opencode fills with the app's name); else the label the request's session id - or
        its parent's, which a compaction's new session names - was seen under, so a session keeps its name
        across opencode's compactions; the compaction summary request ("Here is the conversation so far: ...")
        carries "(compaction)" when the session it belongs to is known.  Else today's rule: the first user
        message's first words, and the row says nothing of its own (title stays "").  The session's record takes
        the label - a client title refines it - so the session's next conversation keeps it, and a session seen
        for the first time is recorded under the label this conversation gave it.  Step 4: the record also keeps
        this conversation's summary, and a compaction summary request counts as the session's compaction - with
        the context size it compacted at (the request's prompt), so the Monitor can mark over-compaction."""
        sid, parent = client_session(meta)
        title = client_title(meta)
        seen = self.conv_sessions.get(sid) if sid else None
        if seen is None and parent:
            seen = self.conv_sessions.get(parent)
        label = title or (seen["label"] if seen else "") or (words or "")
        compacting = bool(seen) and conv_is_compaction(words)
        if title or seen is not None:
            c.title = label + (COMPACTION_MARK if compacting else "")
        c.session = sid
        if not sid:
            return
        rec = self.conv_sessions.get(sid)
        if rec is None:
            rec = self._conv_session_rec(label, now)     # (the session's own record: the label it inherited or
            self._conv_session_put(sid, rec, now, changed=True)   #  took here, kept under its own id from now on)
        else:
            if title:
                rec["label"] = title                     # (a client title refines the session's name)
            self._conv_session_put(sid, rec, now, changed=bool(title))   # (in use: its last-seen moves)
        if compacting:                                   # (the session's compaction: how many, when the last
            rec["compacted"] += 1                        #  was, and the context it compacted at - the prompt)
            rec["last_at"] = now
            rec["last_ctx"] = prompt_n
        self._conv_summary(rec, c, now, turns=1, ctx=prompt_n)

    def _conv_session_touch(self, c, meta, now):
        """(status_lock held) a turn continues its row (PLAN-conv-titles step 2): the row keeps its label - a
        client title fills an empty one - and the registry learns the session is still in use, so its LRU keeps
        the sessions whose conversations are still turning over.  A row that had no session takes the request's
        (recorded under the label it already carries, or its parent's when the request names one); a row of
        another session is left be."""
        sid, parent = client_session(meta)
        title = client_title(meta)
        if title and not c.title:
            c.title = title
        if not sid or (c.session is not None and c.session != sid):
            return
        rec = self.conv_sessions.get(sid)
        if rec is None:
            if c.session is None:
                c.session = sid
            pr = self.conv_sessions.get(parent) if parent else None
            rec = self._conv_session_rec((pr or {}).get("label") or c.title or c.words or "", now)
            self._conv_session_put(sid, rec, now, changed=True)
        else:
            self._conv_session_put(sid, rec, now)
        self._conv_summary(rec, c, now)      # (the row's place in the session: made if it joined late, kept current)

    def _conv_sessions_save(self):
        """(status_lock held) PLAN-conv-titles step 3: the sidecar write - the session ids and their labels,
        nothing else (never the prompt's text), beside the run config like the server's other sidecars.  The
        engine's own --session-dir folder stays the engine's: its cap counts the folder's bytes and its scanner
        reads session files only.  A write that fails is said once and dropped: the labels are a convenience
        for the next start, never a state a request depends on."""
        if not self.conv_sessions_path:
            return
        try:
            path = Path(self.conv_sessions_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            data = {"sessions": {sid: {"label": r["label"], "at": r["at"]}
                                 for sid, r in self.conv_sessions.items()}}
            tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
            tmp.write_text(json.dumps(data, indent=1), encoding="utf-8")
            os.replace(tmp, path)
        except OSError as e:
            if not getattr(self, "_conv_meta_save_said", False):
                self._conv_meta_save_said = True
                print(f"[saguaro] the conversation labels are not kept between starts: {e}", flush=True)

    def conv_sessions_load(self):
        """PLAN-conv-titles step 3: the sidecar read at the start - the labels a previous start kept come back,
        so the first turn after a restart still labels a returning session's conversations (its compactions
        included).  Oldest first, so the registry's LRU drops what it must; a missing or unreadable file keeps
        nothing and the server starts as it always did."""
        if not self.conv_sessions_path:
            return
        try:
            data = json.loads(Path(self.conv_sessions_path).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        if not isinstance(data, dict):
            return
        kept = []
        for sid, rec in (data.get("sessions") or {}).items():
            if not isinstance(sid, str) or not sid or not isinstance(rec, dict):
                continue
            label = rec.get("label")
            if not isinstance(label, str) or not label.strip():
                continue
            try:
                at = float(rec.get("at") or 0)
            except (TypeError, ValueError):
                at = 0.0
            # (the whole record shape: the sidecar keeps the label and its time alone - the conversations and
            #  the compaction counts are this start's knowledge, so a restart begins the story again)
            kept.append((sid, self._conv_session_rec(label[:CONV_LABEL_MAX], at)))
        kept.sort(key=lambda kv: kv[1]["at"])
        for sid, rec in kept[:CONV_SESSIONS_MAX]:
            self.conv_sessions[sid] = rec

    def _conv_idle(self, c: Conversation, stat=None, ids=None, gen_tail=0, prompt_n=0, out_n=0, reused=None,
                   read_tok_s=None, decode_tok_s=None):
        """(status_lock held) a conversation's turn ended: its row loses the request and waits idle with the turn's
        figures, its key - this turn's prompt minus the generation tail - recorded so the turn that resumes this
        conversation matches it.  A turn that forks from it (an edited retry: its prompt no longer starts with that
        one, and the branch that ran first advanced it) continues nothing and takes a row of its own.  When a later
        turn of the same conversation is already under way (the row is not this request's any more), only the
        counts are added."""
        now = time.time()
        mine = c.stat is stat
        if reused is not None:
            c.tokens_read += max(0, prompt_n - reused)
            c.prompt_last, c.out_last, c.ctx = prompt_n, out_n, prompt_n + out_n
        c.tokens_written += out_n
        if read_tok_s is not None:
            c.last_read_tok_s = read_tok_s
        if decode_tok_s is not None:
            c.last_decode_tok_s = decode_tok_s
        if mine and ids:
            n = max(0, len(ids) - gen_tail)
            c.cont_len, c.cont_hash = n, conv_hist_hash(list(ids[:n]))   # (the prompt the next turn must continue:
            self.convs.move_to_end(c.key)                                #  longer every turn of this conversation)
        if mine:
            c.stat, c.last_active = None, now
        self._conv_prune(now)

    def _conv_held(self, c: Conversation):
        """PLAN-context-panel-held: is the engine still holding this idle conversation's K/V - its turn ended, but
        the slot (or the solo session) has not been given back yet?  The engine's to say: QFN's driver knows which
        conversation each slot holds and empties it on the engine's BIDLE (serve/qfn_engine.py).  None when the
        engine reports no such figure (every engine but QFN today): the panel then reads the row as 1.3.6 did -
        not held, no cache claim.  A figure, never the metrics' end: an engine that raises reads as None."""
        holds = getattr(self.engine, "holds_conversation", None)
        if not callable(holds):
            return None
        try:
            return bool(holds(c.id))
        except Exception:                                    # noqa: BLE001
            return None

    def _conv_file_cache(self, c: Conversation):
        """PLAN-context-panel-held step 2: how many bytes of this released conversation's session file the OS page
        cache holds now (serve/file_cache.py, mincore).  None when the engine names no file for it, the measure
        cannot run here (Mac/Windows), or it says nothing - the row then reads "on disk".  A figure, never the
        metrics' end: an engine that raises reads as None."""
        where = getattr(self.engine, "conversation_session_file", None)
        if not callable(where):
            return None
        try:
            path = where(c.id)
        except Exception:                                    # noqa: BLE001
            return None
        if not path:
            return None
        return file_cache.resident_bytes(str(path))

    def _session_file_cache(self):
        """PLAN-context-panel-held step 2: the saved conversations' folder - how many bytes of its session files
        the OS page cache holds now (the folder's figure, cached a few seconds; serve/file_cache.py).  The panel
        shows it as "in RAM (file cache)": the OS holds that context in RAM - a restore reads it from there -
        separately labelled from the engine's own park, and never counted against capacity: the OS can drop any
        of it.  None when the engine keeps no session folder or the measure says nothing here (Mac/Windows)."""
        sdir = getattr(self.engine, "session_dir", None)
        if not sdir:
            return None
        probe = getattr(self, "_file_cache_probe", None)
        if probe is None:
            probe = self._file_cache_probe = file_cache.FolderProbe()
        try:
            return probe.resident_bytes(str(sdir))
        except Exception:                                    # noqa: BLE001 - a figure, never the metrics' end
            return None

    def _convs_list(self, now) -> list:
        """(status_lock held) /metrics' live.conversations: one entry per conversation - the ones with a turn queued
        or in the engine first (their `turn` holds the per-request fields a row showed today), the idle ones after,
        most recently used first.  The cache split is the "Now" rows' (kv_bytes_token, VRAM window), and theirs plus
        the idle rows the engine still holds (PLAN-context-panel-held: a turn ended but its slot not given back -
        the engine's `holds_conversation` says); an idle row the engine let go carries context_used but no cache
        figures (PLAN-context-panel-idle: what the engine holds it now is the engine's to say)."""
        info = getattr(self.engine, "info", None) or {}
        kbt = info.get("kv_bytes_token")
        kbt = float(kbt) if isinstance(kbt, (int, float)) and not isinstance(kbt, bool) and kbt > 0 else None
        win = info.get("kv_resident") if isinstance(info.get("kv_resident"), (int, float)) else 0
        stream = bool(kbt) and 0 < win < self.engine.max_context
        self._conv_prune(now)
        live_rows, idle_rows = [], []
        for c in reversed(list(self.convs.values())):         # (most recently used first)
            e = {"id": c.id, "api": c.api, "words": c.words, "turns": c.turns,
                 # PLAN-conv-titles: the row's label (a client title or its session's, "" -> the Monitor shows
                 # `words`) and the client session id grouping it (None: the client names none)
                 "title": c.title or None, "session": c.session,
                 # PLAN-p6-turbo item 4: the mode this row's turns were made in ("exact" / "turbo") - a row is
                 # only continued by a request of the same mode, so the two never share a cache (LIFE-I5)
                 "mode": c.mode,
                 "read_tok_s": c.last_read_tok_s, "decode_tok_s": c.last_decode_tok_s,
                 "tokens_read": c.tokens_read, "tokens_written": c.tokens_written}
            st = c.stat
            # (task f1) the conversation's queue level as the Monitor shows it: its OWN priority when one is set,
            #  else the running turn's (the request's own level, which its next turn also gets), else none ("–":
            #  idle with no override).  priority_set: the row's level was set here, not read off a request - the
            #  control's "set here" dot; it sticks while the row is in the cache and is gone with it
            e["priority"] = (PRIORITY_NAMES[c.priority] if c.priority is not None
                             else st.priority if st is not None else None)
            e["priority_set"] = c.priority is not None
            if st is not None:
                v = st.view(now)
                state, ph = v["state"], v["phase"] or ""
                if state == "writing":
                    state = "thinking" if ph == "thinking" else \
                        "tool" if ph.startswith("writing a tool call") or ph == "tool call complete" else "writing"
                # its own read: the engine's new_read / read_ms when its lines carry them (per-request read
                # stats), else its counted tokens over the time since the engine took it
                n_own = self._read_counted(st) if state == "reading" else 0
                rate = self._own_read_rate(st, now, n_own)
                e["state"] = state
                e["turn"] = dict(v, state=state, prefill_tok_s=(round(max(0.0, rate), 1)
                                     if state == "reading" and rate else None))
                e["held"] = True                        # (PLAN-context-panel-held: a row with a turn is in the engine)
                used = (st.prompt_tokens or 0) + (st.generated or 0)
                live_rows.append((-(v["elapsed_s"] or 0), e, used, c))
            else:
                e["state"], e["idle_s"] = "idle", round(max(0.0, now - c.last_active), 1)
                e["prompt_last"], e["out_last"] = c.prompt_last, c.out_last
                # PLAN-context-panel-held: an idle row's K/V may still be the engine's - its turn ended but the
                # slot was not given back.  The engine says (None: it reports no such figure - the row reads as
                # 1.3.6 did, not held)
                e["held"] = self._conv_held(c)
                idle_rows.append((e, c.ctx, c))
        live_rows.sort(key=lambda t: t[0])
        out = [(e, used, c) for _, e, used, c in live_rows] + idle_rows
        rows = []
        for e, used, c in out:
            e["context_used"] = used
            # PLAN-context-panel-idle: the cache claim is for what the engine holds now - a row with a turn is in
            # a slot; PLAN-context-panel-held: so is an idle row the engine still holds (its slot not given back),
            # and its row's Cache column is filled the same way.  An idle row the engine let go carries no
            # VRAM/RAM figure (parked, or saved on disk and given back): the Monitor's Cache column then reads
            # "–", and the session summary keeps its last confirmed figures.  Claiming the released rows' cache
            # was the Context panel's bug, row by row.
            if kbt and e.get("held", e.get("state") not in NOT_HELD_NOW):
                e["cache_vram_bytes"] = int(min(used, win) * kbt) if stream else int(used * kbt)
                e["cache_ram_bytes"] = int(max(0, used - win) * kbt) if stream else 0
            # PLAN-context-panel-held step 2: a released row says where its context sits now - its session file
            # in the OS page cache ("in RAM (file cache)": the OS holds it, the next turn reads it back from
            # there, no drive) or on disk.  The engine identifies the conversation's session file when it can
            # (conversation_session_file); without the figure the row reads "on disk" - the data is on disk
            # whether the OS also caches it or not, and the panel never claims what it cannot measure
            if e["state"] == "idle" and e.get("held") is False:
                fc = self._conv_file_cache(c)
                if fc:
                    e["state"] = "file_cache"
                    e["cache_file_bytes"] = fc
                else:
                    e["state"] = "on_disk"
            # PLAN-conv-titles step 4: keep the session's summary of this conversation current while its row is
            # in the cache - its turns, its context and where its cache sits (VRAM / RAM).  When the row leaves
            # the cache the summary keeps these last figures: the expanded session row lists them
            if e["session"]:
                rec = self.conv_sessions.get(e["session"])
                if rec is not None:
                    self._conv_summary(rec, c, c.last_active, turns=c.turns, ctx=used,
                                       vram=e.get("cache_vram_bytes"), ram=e.get("cache_ram_bytes"))
            rows.append(e)
        return rows

    def set_conv_priority(self, cid, value, ceiling=None, key_label=None) -> dict | None:
        """(task f1, ADDENDUM 4; W3: the ceiling and the queue) A conversation's OWN queue priority, keyed by the
        id its Monitor row shows: it beats what the conversation's requests ask for (their "priority" field,
        header or config default) for its next turns, and an answer running now takes it at its next pause point
        - _sliced decides at stat.prio, which this updates, and moves the request's grant with it there
        (regrade_held).  A turn that is still WAITING moves now: its place in line is found by its tag and
        regraded (`FairLock.regrade_queued`), so raising a queued turn to high puts it in front of the normals
        that arrived before it - it is the waiting request the control is pressed for.  `ceiling` (W3, g9's rule
        for keys): the highest level the caller may set, from the API key that authenticated the call - an ask
        above it is kept to it, one line per key in the log, exactly as a request's own level is; `key_label` is
        what that line calls the key.  It lives on the conversation's row: kept while the conversation is in a
        slot or parked (idle in the table), gone when the row leaves the cache - the requests' own levels apply
        again as usual.  Exactly the three names, anything else a ValueError naming the field (a 400); an id the
        Monitor does not show: None (a 404).  Returns the row's new level - the level it was ALLOWED, which
        /metrics carries back to the control - plus "capped" when the ceiling held the ask down."""
        return srv_queue.set_conv_priority(self, cid, value, ceiling, key_label)   # (serve/queues.py: the conversation priority control)

    def clear_conversation_cache(self) -> dict:
        """(Basalt #2576's shape - POST /v1/cache/clear, the ops idea for the long-running serve) Empty this
        server's conversation cache while the engine runs: the Conversations rows and the client sessions'
        records go, so the Monitor starts its table over and the next turn re-labels under the sidecar's rule
        (PLAN-conv-titles step 3 - the sidecar itself, the labels kept between starts, is not this cache and
        stays).  A row with a turn in the engine stays (its request is still reading or writing, and the engine
        holds its K/V anyway): it is counted and left, and it leaves with the cache like any other row when its
        turn ends and a clear comes after.  What the ENGINE holds is the engine's own - the slots' K/V on its
        idle policy (its BIDLE), the session folder on its cap - and no wire command from here forces either:
        the figures say what was held at the clear, so the caller sees what this did not empty.
        (status_lock held throughout.)"""
        with self.status_lock:
            cleared = in_flight = held = 0
            for k in list(self.convs.keys()):
                c = self.convs[k]
                if self._conv_held(c):
                    held += 1
                if c.stat is not None:
                    in_flight += 1
                    continue
                del self.convs[k]
                cleared += 1
            sessions = len(self.conv_sessions)
            self.conv_sessions.clear()
        return {"cleared": {"conversations": cleared, "sessions": sessions},
                "in_flight": in_flight, "engine_held": held}

    def _context_unbacked(self) -> dict | None:
        """PLAN-ctx-bar-unbacked + UPDATE 1: the part of the configured context the host cannot BACK now, read live
        on every /metrics refresh (not only at the load).  `need`: the engine's pinned K/V for every session at
        --max-context - its HMEM line's `whole`, the addresses every holder's copy reserves for the whole context,
        the same figure the engine's load-time check judges.  The count follows the box and does not count our own
        use against us (UPDATE 1): off `need` come the K/V host copies the engine already holds - the HMEM line's
        `pinned`, the RAM pinned for the streaming host copies now (serve/qfn_engine.py's HMEM parse, the engine's
        qsa_kv_host_bytes) - and onto the room come the give-way-able expert RAM tier's bytes - the KMEM line's
        per-card `givable`, what the expert cache can still give a growing conversation (serve/qfn_engine.py's KMEM
        parse).  `room`: MemAvailable under the cgroup limits (tools/host_mem.py's rule) less the 4 GiB headroom,
        plus that give-way tier.  `bytes`: max(0, (need - held) - room) - so another program freeing RAM shrinks or
        clears the red on the next refresh, something else growing brings it back, and our own conversation growing
        (holding more host copies) moves the in-use right WITHOUT growing the red.  None when the engine reports no
        whole-context figure (no elastic slots: no HMEM line; every engine but QFN) or the RAM cannot be read - the
        Monitor's red segment is hidden then, as it is whenever everything fits."""
        info = getattr(self.engine, "info", None) or {}
        cr = info.get("context_ram")
        whole = cr.get("whole") if isinstance(cr, dict) else None
        need = int(whole) if isinstance(whole, (int, float)) and not isinstance(whole, bool) and whole > 0 else 0
        if need <= 0:
            return None
        avail = ram_available_bytes()
        if avail is None:
            return None
        held = cr.get("pinned")                                        # (the K/V host copies the engine holds now)
        held = int(held) if isinstance(held, (int, float)) and not isinstance(held, bool) and held > 0 else 0
        give = 0                                                       # (the expert RAM tier that can still give way)
        for card in info.get("slot_memory") or []:
            g = card.get("givable") if isinstance(card, dict) else None
            if isinstance(g, (int, float)) and not isinstance(g, bool) and g > 0:
                give += int(g)
        room = max(0, avail - CTX_UNBACKED_HEADROOM) + give
        return {"bytes": max(0, (need - held) - room), "need": need, "room": room}

    def _engine_context(self, convs: list) -> dict | None:
        """The Monitor's Context panel as the ENGINE's context (PLAN-context-panel): what the engine holds NOW.
        Used counts the conversations the engine holds - the rows with a turn, and the idle rows the engine still
        holds (PLAN-context-panel-held: a turn ended but its slot not given back; the engine's `holds_conversation`
        says, and a row built without the figure keeps the 1.3.6 reading); an idle row the engine let go is what it
        does NOT hold: it parked it (its bytes and positions are the PARKED figures below, never counted twice) or
        it saved it on disk and gave the K/V back (counted in neither - PLAN-context-panel-idle: summing the idle
        rows claimed 3.73M positions of RAM on mortar 12-10 where the engine held 690K live and one park).  Used
        splits into VRAM (each chat's positions inside its KV window)
        and RAM (its positions streamed to pinned RAM), and never claims past what the engine reports it holds -
        its lines' kv + kv_ram: a row the engine has let go is trimmed to them, so the panel never prints more
        than the engine says.  PARKED is the engine's own figures: `parked=` bytes, `parked_tok=` positions
        (PLAN-context-panel-idle: never derived from bytes / kv_bytes_token - a parked image carries checkpoints
        and n-gram state beside its K/V, which over-stated mortar's park by a third), `parked_n=` the count; a
        conversation saved on disk is in neither.  FILE CACHE (PLAN-context-panel-held) is the saved conversations'
        session files in the OS page cache - the OS holds them in RAM, a restore reads them from there; separately
        labelled from PARKED and never counted against capacity (the OS can drop them), and absent when there is
        nothing to measure (no session folder, Mac/Windows).
        Capacity is the BINDING limit: the engine's positions (max_context x its chat slots: QFN's --batch 8, MiniMax's
        --parallel 2, ...) or its live K/V budgets - (kv_room + kv_ram_room) / kv_bytes_token, its re-reported VRAM
        lines' fields; an engine without RAM streaming has no kv_ram_room and is VRAM only - whichever is smaller.
        None when the engine prints no VRAM lines: the page keeps its old per-request headline then.
        UNBACKED (PLAN-ctx-bar-unbacked) is the part of the configured context the host cannot back now - the
        engine's whole-context K/V against the RAM it may use, live - and is absent when there is nothing to say."""
        eng = self.engine
        rows = list(getattr(eng, "vram", None) or [])
        if not rows:
            return None
        info = getattr(eng, "info", None) or {}
        kbt = info.get("kv_bytes_token")
        kbt = float(kbt) if isinstance(kbt, (int, float)) and not isinstance(kbt, bool) and kbt > 0 else None
        merged = gpu_map.merge(rows)                       # (two split parts on one card add up)
        kv_room = sum(int(r.get("kv_room") or 0) for r in merged)
        kv_ram_room = max((int(r.get("kv_ram_room") or 0) for r in rows), default=0)
        parked = max((int(r.get("parked") or 0) for r in rows), default=0)
        # PLAN-context-panel-idle: the parked conversations' positions - the engine's own figure (`parked_tok=`),
        # never the bytes over kv_bytes_token; absent on an engine that does not report it, and then no claim
        parked_tok = max((int(r.get("parked_tok") or 0) for r in rows), default=0) \
            if any("parked_tok" in r for r in rows) else None
        # PLAN-qfn-park-budget (QFN): how many conversations are parked and what they may hold now; absent elsewhere
        parked_n = max((int(r.get("parked_n") or 0) for r in rows), default=0) \
            if any("parked_n" in r for r in rows) else None
        park_budget = max((int(r.get("park_budget") or 0) for r in rows), default=0) \
            if any("park_budget" in r for r in rows) else None
        max_ctx = int(eng.max_context or 0)
        slots = max(int(getattr(eng, "multi", 0) or 0), int(getattr(eng, "batch", 0) or 0), 1)
        pos_cap = max_ctx * slots
        mem_cap = int((kv_room + kv_ram_room) / kbt) if kbt and (kv_room or kv_ram_room) else None
        if mem_cap is not None and mem_cap < pos_cap:      # what the engine's live budgets hold binds
            kind, cap = "memory", mem_cap
            which = "VRAM+RAM" if kv_room and kv_ram_room else ("RAM" if kv_ram_room else "VRAM")
        else:                                              # 8 x 1M positions bind (or no budget figures to compare)
            kind, which, cap = "positional", "", pos_cap
        win = info.get("kv_resident") if isinstance(info.get("kv_resident"), (int, float)) else 0
        stream = 0 < win < max_ctx                         # (the "Now" rows' split, the same rule)
        used = vram_pos = ram_pos = 0
        for e in convs:
            # PLAN-context-panel-held: a row the engine holds now counts - a turn in a slot, or an idle row whose
            # slot it has not given back (BIDLE).  The rows built without the figure keep the 1.3.6 reading: the
            # state not in NOT_HELD_NOW (PLAN-context-panel-idle: an idle row the engine let go is not held)
            is_held = e.get("held")
            if is_held is None:
                is_held = e.get("state") not in NOT_HELD_NOW
            if not is_held:
                continue                                   # (not what the engine holds now)
            n = int(e.get("context_used") or 0)
            used += n
            if stream:
                vram_pos += min(n, int(win))
                ram_pos += max(0, n - int(win))
            else:
                vram_pos += n
        # PLAN-context-panel-idle: used + parked may never exceed what the engine reports it holds - its lines'
        # kv + kv_ram: a row the engine has let go is trimmed to them, so the panel never prints more than the
        # engine says.  Both sum over the merged lines (kv_ram is a per-card BYTES field like kv - gpu_map.merge
        # adds the split parts of one card; on this tree's QFN, whose kv_ram rides the primary card only, the
        # two readings agree)
        held = sum(int(r.get("kv") or 0) + int(r.get("kv_ram") or 0) for r in merged)
        if kbt and held and used * kbt > held:
            keep = held / (used * kbt)
            used = int(used * keep)
            vram_pos = int(vram_pos * keep)
            ram_pos = used - vram_pos                       # (one floor: the split still sums to used)
        fc_bytes = self._session_file_cache()               # (PLAN-context-panel-held: the OS page cache's share
        #  of the saved conversations' folder - None where there is nothing to measure)
        ub = self._context_unbacked()                       # (PLAN-ctx-bar-unbacked: the bar's red tail)
        return {"capacity": {"tokens": cap, "kind": kind, "which": which, "slots": slots,
                             "max_context": max_ctx, "positional": pos_cap, "memory": mem_cap,
                             "kv_room": kv_room, "kv_ram_room": kv_ram_room},
                "used": {"tokens": used, "vram_tokens": vram_pos, "ram_tokens": ram_pos,
                         **({"vram_bytes": int(vram_pos * kbt), "ram_bytes": int(ram_pos * kbt)} if kbt else {})},
                "parked": {"bytes": parked, **({"tokens": parked_tok} if parked and parked_tok is not None else {}),
                           **({"conversations": parked_n} if parked_n is not None else {}),
                           **({"budget_bytes": park_budget} if park_budget is not None else {})},
                # PLAN-context-panel-held: the saved conversations' session files in the OS page cache - the OS
                # holds that context in RAM (a restore reads it from there), separately labelled from the engine's
                # own park, and never counted against capacity (the OS can drop it any moment).  Absent when
                # there is nothing to measure (no session folder, Mac/Windows)
                **({"file_cache": {"bytes": fc_bytes}} if fc_bytes is not None else {}),
                # (the bar's FREE: the engine's parked positions count off the capacity when it reports them -
                #  an engine that does not say has nothing counted off, never the bytes' derived estimate)
                "free": max(0, cap - used - (parked_tok or 0)),
                # PLAN-ctx-bar-unbacked: the part of the configured context the host cannot back now - the bar's red
                # tail, anchored at its right edge.  Absent when the engine reports no whole-context K/V figure or
                # the RAM cannot be read (then the segment is hidden, as it is when everything fits) - and the panel
                # itself needs the engine's VRAM lines, so on an engine without them the figure still rides /health
                # and the prometheus gauges (their own presence rule; ctx-bar-unbacked N2's comment there).
                **({"unbacked": ub} if ub else {}),
                # (QFN turn saves: each place's last saved position and time - main, slotN)
                **({"turn_saves": dict(getattr(eng, "turn_saves", None) or {})} if getattr(eng, "turn_saves", None) else {})}

    def metrics(self, all_requests=False) -> dict:
        """GET /metrics: what the Monitor tab shows - the engine's facts, what it is doing, the last requests, and
        the hardware (with a minute of history per series)."""
        return self.metrics_tracker.metrics(all_requests)

    def _gpu_map(self, cards):
        """What fills each GPU (serve/gpu_map.py): the engine's VRAM lines and NVML's cards, with the engine's and the
        vision encoder's processes told apart from other programs; None for an engine without VRAM lines."""
        return self.metrics_tracker._gpu_map(cards)

    # the GLM engine's live STAT values (StrataEngine._parse_stat) exported as gauges: key -> help
    PROM_STAT = {"tok_s": "Decode rate over the running request, tokens/s",
                 "draft_rounds": "DSpark draft calls in the current decode interval (all requests with parallel serving)",
                 "draft_ms": "DSpark drafter measured host time in the current decode interval, ms",
                 "verify_ms": "DSpark verification forward measured host time in the current decode interval, ms",
                 "vram_hit": "Share of the routed experts found in VRAM (0..1)",
                 "ram_fetch": "Experts a token read from the RAM tier",
                 "disk": "Experts a token read from the SSD",
                 "promo": "Experts a token promoted into VRAM",
                 "cpu": "Experts a token computed on the CPU lane (DeepSeek)",
                 "disk_mb": "MB a token the storage read (DeepSeek, Linux)",
                 "engram_ms": "The n-gram memory's (Engram) read time a token, ms (DeepSeek)",
                 "eg_cache_rows": "Engram rows held in the host cache",
                 "eg_cache_cap": "Engram host cache capacity, rows",
                 "eg_cache_row_bytes": "Engram host cache payload bytes per row",
                 "eg_lookup_rows": "Consumer Engram row lookups since engine start",
                 "eg_lookup_hits": "Consumer Engram row lookups served without a file read since engine start",
                 "eg_lookup_reads": "Consumer Engram on-demand file reads since engine start (prefetch reads are separate)",
                 "slot_ram": "Parked DeepSeek conversations held in RAM",
                 "slot_disk": "Parked DeepSeek conversations held in the slot folder",
                 "slot_ram_bytes": "Parked DeepSeek conversation payload bytes in RAM",
                 "slot_ram_cap": "Parked DeepSeek conversation RAM budget, bytes; 0 means count-limited only",
                 "vram_used": "Expert slots in use in VRAM", "vram_slots": "Expert slots in VRAM",
                 "ram_used": "Expert slots in use in RAM", "ram_slots": "Expert slots in RAM"}
    PROM_STAT_COUNTERS = {"eg_lookup_rows", "eg_lookup_hits", "eg_lookup_reads"}

    def prometheus(self) -> str:
        """GET /metrics/prometheus: the totals and what is running in Prometheus' text format, under llama-server's
        metric names (llamacpp:*) so its dashboards work unchanged; the requests and the engine's expert tiers as
        maya:*."""
        with self.status_lock:
            s, t, active = dict(self.status), dict(self.totals), self.active
            guard = dict(self.loop_guard_counts)
        stat = dict(getattr(self.engine, "stat", None) or {})
        prompt_n = t["prompt_tokens"] - t["reused"]               # what was read, as llama.cpp counts it
        prompt_s, decode_s = t["prompt_ms"] / 1000, t["decode_ms"] / 1000
        rows = [
            ("llamacpp:prompt_tokens_total", "counter", "Prompt tokens read", prompt_n),
            ("llamacpp:prompt_tokens_cached_total", "counter", "Prompt tokens the kept conversation already held",
             t["reused"]),
            ("llamacpp:prompt_seconds_total", "counter", "Prompt read time", prompt_s),
            ("llamacpp:tokens_predicted_total", "counter", "Tokens generated", t["output_tokens"]),
            ("llamacpp:tokens_predicted_seconds_total", "counter", "Generation time", decode_s),
            ("llamacpp:prompt_tokens_seconds", "gauge", "Average prompt read throughput in tokens/s",
             prompt_n / prompt_s if prompt_s else 0),
            ("llamacpp:predicted_tokens_seconds", "gauge", "Average generation throughput in tokens/s",
             t["output_tokens"] / decode_s if decode_s else 0),
            ("llamacpp:requests_processing", "gauge", "Requests running", max(active, int(bool(s.get("busy"))))),
            ("llamacpp:requests_deferred", "gauge", "Requests waiting their turn", s.get("queued") or 0),
            ("maya:requests_total", "counter", "Requests finished", t["requests"]),
            ("maya:decode_peak_tokens_seconds", "gauge",
             "The fastest single answer's generation throughput in tokens/s - the highest per-second sample "
             "seen (PLAN-f8)",
             (t.get("peak_decode") or {}).get("tok_s") or 0),
            ("maya:decode_engine_peak_tokens_seconds", "gauge",
             "The highest engine-total generation throughput in tokens/s, summed over several answers at once "
             "(not one answer's speed)",
             (t.get("peak_decode_engine") or {}).get("tok_s") or 0),
            ("maya:prefill_peak_tokens_seconds", "gauge",
             "The fastest single prompt read throughput in tokens/s - the highest per-second sample seen "
             "(PLAN-f8); reused / restored tokens never count",
             (t.get("peak_prefill") or {}).get("tok_s") or 0),
            ("maya:prefill_engine_peak_tokens_seconds", "gauge",
             "The highest engine-total prompt read throughput in tokens/s, summed over several reads at once "
             "(not one read's speed)",
             (t.get("peak_prefill_engine") or {}).get("tok_s") or 0),
            ("maya:engine_alive", "gauge", "1 while the engine process runs",
             int(self.engine.alive()) if hasattr(self.engine, "alive") else 1),
            ("maya:loop_guard_detected_total", "counter", "Loops the loop guard saw in answers", guard["detected"]),
            ("maya:loop_guard_penalised_total", "counter",
             "Loops broken by dropping the repeats and a short repetition penalty", guard["penalised"]),
            ("maya:loop_guard_thinking_closed_total", "counter", "Loops in the thinking that closed it",
             guard["thinking_closed"]),
            ("maya:loop_guard_stopped_total", "counter", "Answers the loop guard ended (a loop that came back)",
             guard["stopped"]),
            ("maya:loop_guard_tool_repeats_total", "counter",
             "Tool calls made again and again with the same result that got a note after them", guard["tool_repeats"]),
            ("maya:loop_guard_tool_blocked_total", "counter",
             "Tool calls the loop guard did not let out (made again after its notes)", guard["tool_blocked"]),
            ("maya:loop_guard_kept_going_total", "counter",
             "Answers that would have ended the turn with nothing in a conversation that repeats itself, kept going",
             guard["kept_going"]),
            ("maya:loop_guard_collapsed_total", "counter",
             "Prompts the loop guard left the model's repeats out of (a conversation that repeats itself)",
             guard["collapsed"]),
        ]
        rows += [(f"maya:engine_{k}", "counter" if k in self.PROM_STAT_COUNTERS else "gauge", h, stat[k])
                 for k, h in self.PROM_STAT.items()
                 if isinstance(stat.get(k), (int, float)) and not isinstance(stat.get(k), bool)]
        # PLAN-bl31: the staged host-RAM pressure response's stage - the engine's INFO ram_pressure_stage= line
        # (its 1 Hz monitor, on change only), folded into the engine's facts like park_pinned_mib's and carried
        # by /metrics' engine section under the same name.  0 calm; 1 the conversation cache holds its growth;
        # 2 its oldest on-disk park has left RAM; 3 the PLE row cache has shrunk; 4 the expert RAM tier has
        # returned its lent slots.  Absent while the engine says nothing (an older build, or SAGUARO_RAM_PRESSURE=0).
        rp_stage = (getattr(self.engine, "info", {}) or {}).get("ram_pressure_stage")
        if isinstance(rp_stage, (int, float)) and not isinstance(rp_stage, bool):
            rows.append(("saguaro_ram_pressure_stage", "gauge",
                         "Host-RAM pressure response stage: 0 calm, 1 conversation cache holds its growth, "
                         "2 its oldest on-disk park dropped, 3 PLE row cache shrunk, 4 lent RAM-tier slots returned",
                         rp_stage))
        # P3 item 10 (MEM-13): vision encodes whose measured use passed the planned loan (and the >2x suspected-bug
        # ones among them).  Each is absorbed (VOVER) and, unless suspected, raises the stored peak; the encode runs on.
        with self.status_lock:
            voc = dict(self.vision_overrun_counts)
        rows.append(("saguaro_vision_overrun_total", "counter",
                     "Picture encodes whose measured use passed the planned vision loan (absorbed via VOVER)",
                     voc.get("total", 0)))
        rows.append(("saguaro_vision_suspect_bug_total", "counter",
                     "Vision overruns above ~2x the stored peak - a probable vision bug, peak not raised",
                     voc.get("suspect", 0)))
        # PLAN-ctx-bar-unbacked: the part of the configured context the host cannot back now (the Monitor's red
        # tail) and the two numbers behind it, read live like the panel's.  Absent while the engine reports no
        # whole-context K/V figure or the RAM cannot be read.  Presence follows the live read, as /health's
        # context_unbacked does (always present where the figure is readable) - not the Context panel's, which
        # carries `unbacked` only when the panel itself exists (its VRAM-lines contract: no lines, no panel, no
        # bar to tint).  The two surfaces can therefore disagree in presence on an engine that reports the
        # whole-context figure but no VRAM lines; that is the panel's contract, not a second reading (ctx-bar-
        # unbacked N2): the gauges and /health say what the box's RAM says, the page says it where it can draw it.
        ub = self._context_unbacked()
        if ub:
            rows += [("saguaro_context_unbacked_bytes", "gauge",
                      "Bytes of the configured context's K/V the host cannot back now (the engine's whole-context "
                      "K/V less the host copies it already holds, against the RAM it may give: MemAvailable less "
                      "the 4 GiB headroom plus the expert RAM tier that can give way)", ub["bytes"]),
                     ("saguaro_context_unbacked_need_bytes", "gauge",
                      "Bytes of pinned K/V the engine reserves for every session at --max-context", ub["need"]),
                     ("saguaro_context_unbacked_room_bytes", "gauge",
                      "Bytes of RAM the host may give the K/V: MemAvailable under the cgroup limits less 4 GiB, "
                      "plus the expert RAM tier that can give way", ub["room"])]
        for category, values in (("cache", self.responses.stats()), ("jobs", self.response_jobs.stats())):
            gauges = {"entries", "blocks", "bytes", "inflight_bytes", "peak_inflight_bytes", "max_entries",
                      "max_bytes", "ttl_s", "records", "running", "queued", "event_bytes", "readers"}
            rows += [(f"maya:responses_{category}_{key}", "gauge" if key in gauges else "counter",
                      f"Responses {category} {key}", value) for key, value in values.items()]
        out = "".join(f"# HELP {name} {help_}\n# TYPE {name} {kind}\n{name} {value}\n"
                      for name, kind, help_, value in rows)
        if hasattr(self.engine, "copies_view"):       # (serve/host_copies.py: the figures above are over all copies)
            view = self.engine.copies_view()
            for name, kind, help_, key in (
                    ("saguaro_copy_up", "gauge", "1 while this copy of the model runs", None),
                    ("saguaro_copy_chats", "gauge", "Requests on this copy", "chats"),
                    ("saguaro_copy_waiting", "gauge", "Requests waiting for a row on this copy", "waiting"),
                    ("saguaro_copy_unread_tokens", "gauge", "Prompt tokens waiting to be read on this copy", "unread_tokens"),
                    ("saguaro_copy_requests_total", "counter", "Requests this copy was given", "requests"),
                    ("saguaro_copy_chats_moved_in_total", "counter", "Conversations taken over from another copy", "moved_in"),
                    ("saguaro_copy_starts_total", "counter", "Starts of this copy", "starts")):
                out += f"# HELP {name} {help_}\n# TYPE {name} {kind}\n"
                out += "".join(f'{name}{{copy="{r["copy"]}"}} {int(r["state"] == "ready") if key is None else r[key]}\n'
                               for r in view)
        # P2 item 5 (OBS-3): the engine's ledger per owner per device - saguaro_mem_bytes (ARCH 13's
        # saguaro_mem_bytes{dev,node,owner}; the plan's name for now, the node label with the host reports).  One
        # HELP/TYPE block for the name, then one sample per owner per device; absent when the engine reports
        # nothing (every build before the ledger's).
        mem_rows = mem_ledger.prom_rows(mem_ledger.section(getattr(self.engine, "info", None)))
        if mem_rows:
            out += ("# HELP saguaro_mem_bytes Bytes the engine's memory ledger holds for an owner on a device "
                    "(the load line's table, in bytes)\n# TYPE saguaro_mem_bytes gauge\n")
            out += "".join(f"{sample} {value}\n" for sample, value in mem_rows)
            if hasattr(self.engine, "copies_view"):      # (the unlabelled series above is the sum; each copy by itself)
                view = self.engine.copies_view()
                if len(view) > 1:
                    out += "".join(f"{sample} {value}\n" for r in view
                                   for sample, value in mem_ledger.prom_rows(r.get("mem"), copy=r["copy"]))
        # p3-force UPDATE 1 (Ken 12-17, D-041; OBS-3): the engine's over-allocation facts - an over-allocated
        # plan or a failed dedicated pin LOADS (the load line says OVER-ALLOCATED: / PIN FAILED: ... running
        # shared) and reports.  saguaro_overallocated 1, one sample per short line under
        # saguaro_overallocation_shortfall_bytes{where} - the engine's INFO overallocation_short_<where>_bytes=
        # facts, the where in the label - and saguaro_pin_failed 1.  Absent while the engine says nothing
        # (every build before UPDATE 1's, or a load that has not planned yet).  The web UI shows nothing extra
        # (OBS-1): the facts ride the existing endpoints.
        einfo = getattr(self.engine, "info", None) or {}
        if einfo.get("over_allocated"):
            out += ("# HELP saguaro_overallocated 1 when the load ran an over-allocated plan (the configured "
                    "context does not fit the machine; the load warned with the numbers and went on)\n"
                    "# TYPE saguaro_overallocated gauge\nsaguaro_overallocated 1\n")
            copy_infos = getattr(self.engine, "copy_infos", None)
            infos = copy_infos() if callable(copy_infos) else []
            if len(infos) > 1:                       # (each copy by itself; the unlabelled sample above is any copy)
                out += "".join(f'saguaro_overallocated{{copy="{k}"}} {int(bool(i.get("over_allocated")))}\n'
                               for k, i in enumerate(infos))
            out += ("# HELP saguaro_overallocation_shortfall_bytes The over-allocated plan's shortfall per "
                    "line (device, node, host, unified pool), in bytes\n"
                    "# TYPE saguaro_overallocation_shortfall_bytes gauge\n")
            for k in sorted(einfo):                  # (the totals: the shortfalls summed over the copies)
                if k.startswith("overallocation_short_") and k.endswith("_bytes"):
                    v = einfo[k]
                    if isinstance(v, (int, float)) and not isinstance(v, bool):
                        where = k[len("overallocation_short_"):-len("_bytes")]
                        out += f'saguaro_overallocation_shortfall_bytes{{where="{where}"}} {v}\n'
            if len(infos) > 1:                       # (each copy's own shortfalls, copy-labelled)
                for k, i in enumerate(infos):
                    for key in sorted(i):
                        if key.startswith("overallocation_short_") and key.endswith("_bytes"):
                            v = i[key]
                            if isinstance(v, (int, float)) and not isinstance(v, bool):
                                where = key[len("overallocation_short_"):-len("_bytes")]
                                out += f'saguaro_overallocation_shortfall_bytes{{copy="{k}",where="{where}"}} {v}\n'
        if einfo.get("pin_failed"):
            out += ("# HELP saguaro_pin_failed 1 when a dedicated pin failed at load (the load continues "
                    "shared, never dedicated - D-020/D-041)\n"
                    "# TYPE saguaro_pin_failed gauge\nsaguaro_pin_failed 1\n")
        # P3 interim line protocol (ARCH 1.2, PLAN-p3-line-protocol item 5): the engine's BPAUSE/BRESUME/BWAIT
        # lines - the seconds and the bytes paused per cause (MEM-9: a pause's cause, bytes and length go to the
        # logs and /metrics; OBS-1 keeps the Monitor page itself clean).  The QE's pause_view(): the seconds
        # paused so far per cause (the BRESUME lines' paused_ms) and the bytes paused right now per cause.  An
        # engine that reports none (an older build) exports nothing.
        pause_view = getattr(self.engine, "pause_view", None)
        pv = pause_view() if callable(pause_view) else None
        if pv:
            causes = sorted(set(pv["seconds_total"]) | set(pv["bytes_by_cause"]))
            if causes:
                out += ("# HELP saguaro_pause_seconds_total Seconds conversations have spent paused, by cause\n"
                        "# TYPE saguaro_pause_seconds_total counter\n")
                out += "".join(f'saguaro_pause_seconds_total{{cause="{c}"}} {pv["seconds_total"].get(c, 0.0)}\n'
                               for c in causes)
                out += ("# HELP saguaro_paused_bytes Bytes paused right now, by cause\n"
                        "# TYPE saguaro_paused_bytes gauge\n")
                out += "".join(f'saguaro_paused_bytes{{cause="{c}"}} {pv["bytes_by_cause"].get(c, 0)}\n'
                               for c in causes)
        # P5 item 8 (SCHED-7 / OBS-3): the per-rank expert counters - hits, misses and bytes moved per rank, monotonic.
        # One HELP/TYPE block per figure, then one sample per rank that has a count (saguaro_expert_*_total{rank}).
        # Absent until a request has been counted (each under its own rank since P5 item 4; rank 5 when it has none).
        expert_rows = self.expert_counters.ledger_rows()
        if expert_rows:
            for figure, idx, help_text in (("hits", 1, "VRAM expert cache hits per rank since server start"),
                                           ("misses", 2, "Expert asks the VRAM cache did not have, per rank, since "
                                                         "server start"),
                                           ("bytes", 3, "Expert bytes moved per rank since server start")):
                out += (f"# HELP saguaro_expert_{figure}_total {help_text}\n"
                        f"# TYPE saguaro_expert_{figure}_total counter\n")
                out += "".join(f'saguaro_expert_{figure}_total{{rank="{row[0]}"}} {row[idx]}\n'
                               for row in expert_rows)
        return out

    def v1_status(self) -> dict:
        """GET /v1/status: what this server is and does, for a client that would rather ask than guess (a front-end
        that polls its OpenAI-compatible server's status, collabosm's for one): the model and its window, images,
        the APIs, what is running, and the last request's timings in llama.cpp's names.  /metrics has the rest."""
        return self.metrics_tracker.v1_status()

    @staticmethod
    def _reply_index(messages) -> int | None:
        """The message an agent client carries our last reply back in: the last assistant message of the history
        with a new turn after it.  None: nothing carried back - a plain chat ends on the user's own question, and
        an answer in progress has no reply to carry."""
        for i in range(len(messages) - 2, -1, -1):
            if isinstance(messages[i], dict) and messages[i].get("role") == "assistant":
                return i
        return None

    def _turn_head(self, messages, at, tools, kwargs) -> list[int] | None:
        """The tokens of `messages` up to and including the message at `at`, rendered with no generation prompt:
        the head of this request's prompt that a reply carried back accounts for (prepare, PLAN-port-conv-reuse).
        None: the template will not render those messages that way, or it rendered nothing."""
        try:
            head = self.render_ids(messages[:at + 1], tools, {**kwargs, "add_generation_prompt": False}, "")
        except Exception:   # noqa: BLE001 - a template that cannot render a history ending on an assistant's turn
            return None
        return head or None

    def prepare(self, messages, tools, kwargs, max_new=None, cancel=None, guard=None):
        """-> (ids, thinking, max_new). An unset or non-positive max_new (some clients send -1) means "unlimited":
        the rest of the context.  A tool_choice that requires a call ("_force_tool": "" any, else the tool's name)
        starts the answer with the call's opening, thinking off; that text goes back in kwargs["_prefill"] for run().
        With the loop guard (`guard`, else the server's) a tool call the model keeps making with the same result gets
        a note after that result (_tool_repeat); one it made again after TOOL_NUDGES such notes is blocked in this
        answer (kwargs["_blocked"] for run(), _block_suffixes); and in a conversation that repeats itself an answer
        may not end the turn short (kwargs["_blocked"]["_keep"], _keep_suffix)."""
        on = self.loop_guard if guard is None else guard
        blocked = loop_guard.tool_blocked(messages) if on else {}
        looping = bool(blocked) or bool(on and loop_guard.echoes(messages))
        asked = messages                            # (the request's own, before the prompt leaves anything out)
        if on:
            noted = self._tool_repeat(messages)
            if blocked and len(noted) == len(messages) and messages and messages[-1].get("role") == "user" \
                    and loop_guard.go_on(messages[-1]):     # "continue": which calls stay blocked, said at once
                noted = messages + [{"role": "user", "content": loop_guard.blocked_note(blocked)}]
            messages = self._collapse(messages) + noted[len(messages):]
        given, force = kwargs, kwargs.get("_force_tool")
        kwargs = {k: v for k, v in kwargs.items() if k != "_force_tool"}
        if force is not None and tools:
            kwargs["enable_thinking"] = False
        if self.default_effort and "reasoning_effort" not in kwargs and "enable_thinking" not in kwargs:
            kwargs = {**kwargs, **(deepseek_effort_kwargs(self.default_effort) if getattr(self.template, "deepseek", False)
                                  else effort_kwargs(self.default_effort))}   # the run config's thinking level
        # PLAN-nc-preserve-thinking step 3: a preserve_thinking this model's renderer does not honour is never
        # silence - one log line per server run per mode (_note_preserve_thinking_ignored) and the mode out of the
        # kwargs (render() falls back to keeping for it either way; the templates that read the switch are told the
        # false or get the reasoning dropped there, the rest would take the word for what it is not).  /health
        # names the modes this run honours.
        mode = kwargs.get("preserve_thinking")
        if mode is not None and mode not in self.template.preserve_thinking_modes:
            self._note_preserve_thinking_ignored(mode)
            kwargs = {k: v for k, v in kwargs.items() if k != "preserve_thinking"}
        prefill = ""
        if force is not None and tools:
            # GLM's form opens with the tool's name, Qwen's with <function=NAME>, DeepSeek's DSML with its calls block
            glm_calls = "<arg_key>" in self.template.source
            if getattr(self.template, "deepseek", False):
                prefill = "\n\n<｜DSML｜ calls>\n" + (f'<｜DSML｜ invoke name="{force}">\n' if force else "")
            elif getattr(self.template, "minimax", False):
                prefill = MINIMAX_NS + "<tool_call>\n" + (MINIMAX_NS + f'<invoke name="{force}">' if force else "")
            elif getattr(self.template, "inkling", False):
                # Inkling 2: a call is a model message of its own, <|message_model|>NAME<|content_invoke_tool_json|>{..}
                prefill = "<|message_model|>" + (force + "<|content_invoke_tool_json|>" if force else "")
            elif getattr(self.template, "glimmer", False):
                # Muse Glimmer: a call is a message to the tool's name; the header opens it and the model writes
                # the <atem:function_calls> block (with no name, the model names the tool itself)
                prefill = glimmer.force_prefill(force or "")
            elif getattr(self.template, "mistral5", False):
                # NemoChonk: a call is [TOOL_CALLS]name[ARGS] and the model writes the JSON object after it
                # (with no name, the model names the tool itself); the opening goes in the prompt
                prefill = mistral5.force_prefill(force or "")
            else:
                prefill = CALL_START + (force if glm_calls else "\n" + (f"<function={force}>\n" if force else ""))
        if not prefill and not tools and getattr(self.template, "inkling", False) and \
                kwargs.get("effort_name") != "minimal" and \
                (kwargs.get("enable_thinking") is False or kwargs.get("reasoning_effort") == "none"):
            # Inkling 2 has no switch for its thinking, only its effort, and at "none" it still thinks a little: with
            # thinking off the prompt opens the answer's text segment (with tools the first segment may be a call)
            kwargs = {**kwargs, "enable_thinking": False}
            prefill = IK2_TEXT_PREFILL   # (a note of its reasoning there and a second message: run() reads it so)
            if self.ik2_hidden_think and media_of(messages):
                # Inkling 2 Small, a picture: at that level the model still reasons first - and with its text segment
                # opened, it wrote that reasoning as the answer's text, then a second text message with the answer
                # ("The user is asking ... I should answer directly.The word written is ...").  The prompt opens its
                # thinking segment instead, as with thinking on, and run() keeps that reasoning out of the answer.
                # (Text requests, and Mini: as before.)
                prefill = IK2_HIDDEN_THINK
        given["_prefill"] = prefill
        if prefill and getattr(self.template, "hy4", False):
            # Hy4-flash: GLM's form under its own suffixed tags, inside its <tool_calls:..> wrapper.  The prompt gets
            # the opening as its template writes it; the parser reads it in GLM's spelling, as it reads the answer
            given["_prefill"], prefill = CALL_START + (force or ""), self.template.hy4_call_open(force)
        given["_conv_label"] = conv_first_words(asked)   # (the Monitor's conversation rows: its first words)
        given["_blocked"] = self._block_suffixes(blocked, tools, kwargs) if blocked and force is None else None
        if looping and tools and force is None and not loop_guard.answers_user(asked):   # (an answer to the user ends)
            keep = self._keep_suffix(tools, kwargs)
            if keep is not None:                     # (+ what the model said before: stops_short's `seen`)
                given["_blocked"] = {**(given["_blocked"] or {}), "_keep": keep + (loop_guard.said_before(asked),)}
        if getattr(self.template, "hy4", False) and getattr(self, "vision", None) is None:
            messages = hy4_tool_pictures_noted(messages)   # (a tool result's picture: a text note, not a 400)
        ids = self.render_ids(messages, tools, kwargs, prefill)
        # the reply's opening: the tokens the generation prompt (and a thinking-off close or a forced call) adds
        # (not DeepSeek: maya-ds4 has no gt= key, so its prompts skip this second render)
        given["_gen_tail"] = 0
        try:
            if not getattr(self.template, "deepseek", False):
                bare = self.render_ids(messages, tools, {**kwargs, "add_generation_prompt": False}, "")
                if 0 < len(bare) < len(ids) and ids[:len(bare)] == bare:
                    given["_gen_tail"] = len(ids) - len(bare)
        except Exception:   # a template that cannot render without the generation prompt: the last token only
            pass
        # PLAN-port-conv-reuse: an agent client (opencode, Hermes) sends our last reply back re-rendered - the
        # reasoning out, a tool call's arguments in another order, a wrapper of its own - so the prompt's tokens
        # break where the reply starts and the engine reads the whole conversation again (48 s to the first token
        # at 262K against 0.27 s when the prefix holds).  When this request carries that reply back, the tokens
        # between the history and the new turn go back in as the engine's own; anything else - no turn remembered,
        # the history moved before the reply, no assistant there, a prompt that does not split where the messages
        # do - keeps the prompt as rendered.  The messages ride on to the engine (sampling's "_turn"), which
        # remembers this turn's tokens when the reply is finished (its BDONE, or the EOS token's close).
        turn_reuse, turn = getattr(self.engine, "turn_reuse", None), None
        if turn_reuse is not None:
            from serve.qfn_engine import Turn
            turn = given["_turn"] = Turn(messages)   # (on this engine's requests only: an engine without a turn log's
                                             #  request carries no such key, so the feature-OFF path is unchanged)
            turn.asked = turn.sent = ids
            if turn_reuse.ready():
                at = self._reply_index(messages)
                head = self._turn_head(messages, at, tools, kwargs) if at is not None else None
                if head is not None:
                    spliced = turn_reuse.splice(messages, ids, head, at, self.stop_ids, self.tok.decode)
                    if spliced is not None and spliced[0] != ids:
                        print(f"[saguaro] the reply the client sent back is the engine's own: {len(head)} tokens of its "
                              f"spelling set aside for the {spliced[1]} the engine wrote", flush=True)
                        ids = turn.sent = spliced[0]
        self.embeddings.path = None
        media = media_of(messages)
        images = (deepseek_images(messages) if getattr(self.template, "deepseek", False)
                  else [src for kind, src in media if kind == "image"])
        videos = [src for kind, src in media if kind == "video"]
        if isinstance(self.vision, mm3_vision.Vision) and any(kind == "video" for kind, _ in media):
            raise ValueError(("Hy4-flash" if isinstance(self.vision, hy4_vision.Vision) else "MiniMax-M3.1")
                             + " reads pictures, not videos")
        if (images or videos) and getattr(self.engine, "images", False):
            # host-pictures-141 step 2: the model host's family tower reads the pictures itself (the seat's
            # encode).  The server decodes them (the family's preprocessor - serve/families/nemochonk.py or
            # serve/families/glimmer.py over serve/preprocess.py's base; gl-pictures-141 step 2),
            # swaps each template marker for the picture's image tokens, and writes the IMG1 blob
            # (serve/img1.py) with each picture's start; the driver sends the blob's path as the request's
            # embeddings (the host's bgeni).  The blob goes with the request: run()'s finally unlinks it.
            # gl-pictures-141 step 3: Glimmer also reads videos - a video's frames are pictures (the
            # family's rule: 2 fps, at most 600 frames, 256 tokens a frame; ffmpeg extracts them), and the
            # blob carries them after the pictures, each frame with its own start.
            if videos and not getattr(self.template, "glimmer", False):
                raise ValueError(f"{self.model} on the model host reads pictures, not videos")
            # gl-pictures-141 step 2: the family's own prepare and marker swap (NemoChonk's [IMG] and
            # Glimmer's <|patch|> - each family's serve/families/ module); the rest of the step is the
            # family's.
            prep = (qwen4 if getattr(self.engine, "family", None) == "qfn"
                    else glimmer if getattr(self.template, "glimmer", False) else nemochonk)
            # (glimmer-video-bounds-144 item 1: the request's cancel reaches the media step - a client that
            #  leaves during a decode stops it instead of paying it; prepare_videos checks it between its
            #  videos and inside the decode, and the branch's own check below covers the pictures)
            if cancel is not None and cancel.is_set():
                raise ValueError("image preparation was cancelled")
            pics = prep.prepare_pictures(self, images)
            vframes = glimmer.prepare_videos(self, videos, cancel) if videos else []
            # (host-pictures-141 step 4) each picture's key: the first 64 bits of the hash of its sides and
            # prepared pixels - the bytes the tower reads, so two sources that decode to the same picture carry the
            # same key, and a key fits the host's uint64 (its wire takes at most 16 hex chars per key).
            # The drivers send them as the request's strata_img_keys, and the host's store matches a record
            # only while its own keys are a prefix of these: a changed picture is another chat (QFN #2228 / #36)
            all_pics = pics + [f for v in vframes for f in v]
            given["_img_keys"] = [hashlib.sha256(b"%dx%d " % (p.width, p.height) + p.rgb).hexdigest()[:16]
                                  for p in all_pics]
            ids, starts = prep.expand_ids(self, ids, pics, vframes)
            d = getattr(self, "host_pics_dir", None)
            if d is None:
                d = self.host_pics_dir = picture_dir("saguaro-host-pictures-")
            self.embeddings.path = str(img1.write(d / f"req-{uuid.uuid4().hex[:12]}.img1", all_pics, starts))
        elif images and isinstance(self.vision, ENGINE_VISION):
            # DeepSeek: the engine encodes the pictures itself; each placeholder the template wrote (user text's are
            # plain text, see render_ids) becomes its picture's span, the resized pixels go in the GENI file
            pics = []
            for src in images:
                if cancel is not None and cancel.is_set():
                    raise ValueError("image preparation was cancelled")
                pics.append(self.vision.picture(src))
            if cancel is not None and cancel.is_set():
                raise ValueError("image preparation was cancelled")
            ids, starts = self.vision.expand(ids, pics)
            self.embeddings.path = self.vision.write(self.vision.dir / f"req-{uuid.uuid4().hex[:12]}.dsi", pics,
                                                     starts)
        elif media:
            if hasattr(self.engine, "images"):
                # (host-pictures-141 step 2: the model host without the family's mmproj - its config names no
                # tower to read, so the request is refused by name before anything is sent)
                if any(kind == "video" for kind, _ in media):
                    raise ValueError(f"{self.model} on the model host reads pictures, not videos")
                raise ValueError(f"{self.model} on the model host serves no pictures (its config names no mmproj "
                                 "file), so it cannot read images or videos: send the request without them "
                                 "(describe the picture in text instead)")
            if self.vision is None and getattr(self.template, "hy4", False):
                # (--vision off, a pack without the mmproj file, or no room for a picture: the engine's start says)
                raise ValueError(f"{HY4_TEXT_ONLY} reads text only, so it cannot read images or videos: send the "
                                 "request without them (describe the picture in text instead)")
            inkling = getattr(self.template, "inkling", False)
            if self.vision is None and inkling:
                # Inkling 2's GGUF has no vision tower: the image encoder (the config's "vision" entry) reads pictures
                raise ValueError(f"{self.model} on saguaro-ik2 reads text only without the image encoder (a \"vision\" "
                                 "entry in its config: the encoder and the model's mmproj file), so it cannot read "
                                 "images or videos: send the request without them (describe the picture in text "
                                 "instead)")
            if inkling and any(kind == "video" for kind, _ in media):
                raise ValueError(f"{self.model} reads pictures, not videos")
            if self.vision is None:
                raise ValueError("this server was started without the vision encoder (run setup again and choose "
                                 "'vision'), so it cannot read images or videos")
            if any(kind == "video" for kind, _ in media) and not hasattr(self.vision, "encode_video"):
                raise ValueError("this model's picture reader reads pictures, not videos")
            # the template's media markers: GLM-5.3 writes <|begin_of_image|><|image|><|end_of_image|> and
            # <|begin_of_video|><|video|><|end_of_video|>, Qwen <|vision_start|><|image_pad|><|vision_end|> and
            # <|vision_start|><|video_pad|><|vision_end|>
            glm = "<|begin_of_image|>" in self.template.source
            image_pad, image_start = ("<|image|>", "<|begin_of_image|>") if glm else (IMAGE_PAD, VISION_START)
            video_pad, video_start = ("<|video|>", "<|begin_of_video|>") if glm else ("<|video_pad|>", VISION_START)
            if inkling:
                # Inkling 2 writes <|content_image|><|unused_200054|><|end_message|>: the one placeholder becomes the
                # picture's image tokens (each takes one of the encoder's rows); pictures only
                image_pad, image_start = "<|unused_200054|>", "<|content_image|>"
            pad = self.tok.encode(image_pad, parse_special=True)[0]
            start = self.tok.encode(image_start, parse_special=True)[0]
            vp = vstart = iend = None
            if not inkling:
                vp = self.tok.encode(video_pad, parse_special=True)[0]
                vstart = self.tok.encode(video_start, parse_special=True)[0]
                # every frame is an independent image: the image's own begin / end markers around its pads
                iend = self.tok.encode("<|end_of_image|>" if glm else "<|vision_end|>", parse_special=True)[0]
            frame = (start, pad, iend)
            # The encode's turn in the FIFO.  An engine that admits a read beside its running answers gives the
            # picture's turn its OWN place, like any text request's, and the encode runs beside the decode: a QFN
            # batch engine's slot admission (its INFO says slot_admit=1 - every admission reads into its slot beside
            # the decoding slots, the batch driver's own path) and a lending engine (VLEND gives the encoder its room
            # while the slots decode).  Without that word the engine keeps the old rule - the encode takes every
            # place, the engine to itself: an encode during a running request left that request stuck at "reading
            # the prompt" with CPU and GPU busy, for good (reproduced, the GLM era).
            lend = self._vision_lends()
            # the batch driver's slot admission, ported to the picture's turn (the Mac 12-22 report: a picture
            # question's BGEN waited for the running text reply to end - its first token 1.8 s after the reply)
            beside = lend or bool(getattr(self.engine, "slot_admit", False))
            with self._turn([False, False], cancel, units=1 if beside else None):
                if cancel is not None and cancel.is_set():
                    raise ValueError("image preparation was cancelled")
                self.ensure_engine()                     # (the encoder borrows the engine's memory: it must run)
                # one encode on the encoder at a time (these requests now run beside each other), and the idle stop
                # waits for an encode through the very same lock
                enc_lock = self._vision_enc if beside else contextlib.nullcontext()
                with enc_lock:
                    used = False
                    def up():                            # (an elastic encoder: the cache frees room, then it starts)
                        nonlocal used
                        if not used:
                            self._vision_up()
                        used = True
                    with self._vision_active():
                        enc = []
                        # the overrun line names the pictures THIS turn encoded: a turn without one (video-only)
                        # does not carry the previous turn's picture size (review nit 4)
                        if hasattr(self.vision, "last_picture_wh"):
                            self.vision.last_picture_wh = None
                        combined = self.vision.dir / f"req-{uuid.uuid4().hex[:12]}.sve"
                        try:
                            with open(combined, "wb") as target:
                                for kind, src in media:
                                    if cancel is not None and cancel.is_set():
                                        raise ValueError("image preparation was cancelled")
                                    if kind == "image":
                                        item = self._vision_encode_image(src, up)
                                    else:
                                        up()
                                        item = self.vision.encode_video(src)
                                    enc.append((kind, item))
                                    # Own the bytes before the next encode can evict this cache entry. active()
                                    # holds the encoder lock, so another preparation cannot evict it mid-copy.
                                    with open(item[0], "rb") as source:
                                        shutil.copyfileobj(source, target)
                        except OSError as e:
                            combined.unlink(missing_ok=True)
                            raise BadBody(503, "vision embeddings could not be prepared. Retry the request.") from e
                        except BaseException:
                            combined.unlink(missing_ok=True)
                            raise
                        finally:
                            if used:
                                self.last_image_at = time.time()  # (a turn that failed still restarts the idle clock)
                        # P3 item 10 (MEM-13): the encoder's measured use against the planned loan.  An overrun is
                        # logged, counted, absorbed (VOVER) and raises the stored peak - unless it wanted more than
                        # ~2x the peak, which is flagged and not raised.  The pictures are already encoded and the
                        # encoder is never stopped for it; no loan planned or no reading, nothing happens.
                        if self.vision_loan_mib is not None:
                            try:
                                self._vision_overrun(picture_wh=getattr(self.vision, "last_picture_wh", None))
                            except Exception:         # noqa: BLE001 - the overrun check never breaks the turn
                                pass
                if cancel is not None and cancel.is_set():
                    combined.unlink(missing_ok=True)
                    raise ValueError("image preparation was cancelled")
            literal = self.tok.encode(image_pad, parse_special=False)
            encoded = [e for kind, e in enc if kind == "image"]
            # one <|image_pad|> per image -> one per image token.  Only the markers the template writes for an image
            # (right after <|vision_start|>) are images: the same text inside a message (an agent reading these docs,
            # #150) is kept as plain text, or it took an image's place and the counts no longer matched.
            out, k = [], 0
            for j, t in enumerate(ids):
                if t == pad and j > 0 and ids[j - 1] == start and k < len(encoded):
                    out += [pad] * encoded[k][1]
                    k += 1
                elif t == pad:
                    out += literal
                else:
                    out.append(t)
            if k != len(encoded):
                combined.unlink(missing_ok=True)
                raise ValueError("the prompt and its images do not match")
            ids = out
            # each <|video|> marker -> its frames, every frame an independent image wrapped in the image's own
            # markers (GLM-5.3 reads a video as a row of pictures; no timestamp text between the frames)
            videos = [e for kind, e in enc if kind == "video"]
            if videos:
                vliteral = self.tok.encode(video_pad, parse_special=False)
                out, k = [], 0
                for j, t in enumerate(ids):
                    if t == vp and j > 0 and ids[j - 1] == vstart and k < len(videos):
                        for n in videos[k][1]:
                            out += [frame[0]] + [pad] * n + [frame[2]]
                        k += 1
                    elif t == vp:
                        out += vliteral
                    else:
                        out.append(t)
                if k != len(videos):
                    combined.unlink(missing_ok=True)
                    raise ValueError("the prompt and its videos do not match")
                ids = out
            if not videos and all(isinstance(e[0], Path) for e in encoded):
                # (the encoder's cache names a file by its picture's hash; a request that never runs leaves its entry)
                keys = [e[0].stem[:16] for e in encoded]
                if all(re.fullmatch(r"[0-9a-f]{16}", k) for k in keys):
                    self.picture_keys[str(combined)] = keys
                else:
                    self.picture_keys[str(combined)] = []      # (no server keys for this file: run() drops a client's)
            else:                                             # (videos: the keys would not line up with the file's records)
                self.picture_keys[str(combined)] = []
            while len(self.picture_keys) > 256:
                self.picture_keys.pop(next(iter(self.picture_keys)), None)
            self.embeddings.path = combined
        if turn is not None:
            turn.length = len(ids)
        ctx = self.engine.max_context
        if ctx <= 0:
            if getattr(self.engine, "starting", False):   # (a reload / /models/load / a restart under way: the start
                raise BadBody(503, "the model is starting; try again in a moment")   # has not reported its context)
            # F2: a failed start leaves max_context 0 (QFN's __init__ zeroes it before READY).  Size the request
            # against the last known context - the engine's known_ctx, or the one a failed restart kept - so it
            # reaches run(), which starts the engine again (ensure_engine, with its back-off), instead of answering
            # "the model is starting" for ever: the stuck server after three failed starts on the P40, 12-04.
            ctx = getattr(self.engine, "known_ctx", 0)
            if ctx <= 0:
                raise BadBody(503, "the model is starting; try again in a moment")
        room = ctx - CTX_SLACK - len(ids)
        if max_new is None or max_new <= 0 or (self.fit_max_tokens and room < 1):
            if room < 1:
                raise ContextOverflow(f"maximum context length is {ctx} tokens; prompt "
                                      f"({len(ids)} tokens) leaves no room to answer in the context; requests are "
                                      "never truncated")
            max_new = room
        elif max_new > room:
            if not self.fit_max_tokens:
                raise ContextOverflow(f"maximum context length is {ctx} tokens; prompt "
                                      f"({len(ids)} tokens) + max tokens ({max_new}) exceeds the context; requests "
                                      "are never truncated")
            max_new = max(1, room)          # --fit-max-tokens: a shorter completion beats a 400
        # (Inkling 2's hidden thinking: the answer starts in the reasoning, as with thinking on - run() hides it)
        # (Muse Glimmer always thinks - "thinking off" is effort low, Q13 / llama.cpp #35191 - so its parser is
        # always in the reasoning state: the to=self channel is the reasoning, the other channels the answer.
        # NemoChonk the same: its template's efforts are low / high / max and "thinking off" is low)
        thinking = kwargs.get("enable_thinking", True) is not False or given.get("_prefill") == IK2_HIDDEN_THINK \
            or getattr(self.template, "glimmer", False) or getattr(self.template, "mistral5", False)
        if thinking and self.think_end_id is not None:
            # (the engine ends at its EOS token: a marker the model quotes inside its thinking would end the turn
            # there - run() goes on from the quote with THINK_NOTE, if the template opens the next thinking)
            resume = self._keep_suffix(tools, kwargs, THINK_NOTE)
            if resume is not None and resume[1]:
                given["_think_resume"] = resume
        return ids, thinking, max_new

    def chat_prompt(self, req: dict):
        return families.chat_prompt(self, req)   # (serve/families/: the request's messages, tools and kwargs)

    def tokenize(self, req: dict) -> dict:
        return families.tokenize(self, req)      # (serve/families/: POST /tokenize)

    def detokenize(self, req: dict) -> dict:
        return families.detokenize(self, req)    # (serve/families/: POST /detokenize)

    def count_tokens(self, req: dict) -> dict:
        return families.count_tokens(self, req)  # (serve/families/: POST /api/tokens, the context meter)

    @staticmethod
    def _say_malformed(parser):
        """A tool call the parser could not read (it went out as text, or as an incomplete call: OutputParser): the
        whole body in the server window (#613)."""
        while parser.malformed:
            body = parser.malformed.pop(0)
            print(f"[saguaro] a malformed tool call, sent on as written instead of failing the answer "
                  f"({len(body)} characters): {body!r}", flush=True)

    def _say_repaired(self, parser):
        """#6315 (Strata #4427's line): what the argument repair read of the answer's calls that parsed - the shapes
        named, once per answer; the counter rides /metrics' totals."""
        if getattr(parser, "notes", None):
            with self.status_lock:
                self.totals["tool_args_repaired"] = self.totals.get("tool_args_repaired", 0) + len(parser.notes)
            print(f"[saguaro] {len(parser.notes)} tool call argument(s) repaired: "
                  f"{'; '.join(sorted(set(parser.notes)))}", flush=True)

    def _note(self, n, evs, stat):
        with self.status_lock:
            s = self.status
            s["generated"] = n
            now = time.time()
            if stat.first_token is None:
                stat.first_token = now
                self.current_requests.add(stat)
                self._wall_tick()                       # (its read became a write: the wall clocks follow)
            stat.note(now, n)                           # this request's window over the last RATE_WINDOW_S
            self._book_write(stat, n, now)              # (PLAN-f8: the per-second write sample's counter)
            stat.generated = n
            k = len(self.current_requests)
            if k > 1:
                stat.shared_max = max(stat.shared_max, k)
                if now - getattr(stat, "eng_t", 0.0) >= 0.5:   # (the engine's total twice a second: cheap enough)
                    stat.eng_t = now
                    stat.eng_sum += sum(r.tok_s(now) for r in self.current_requests)
                    stat.eng_n += 1
            for ev in evs:
                if ev.kind == "reasoning":
                    s["phase"] = "thinking"
                elif ev.kind == "content":
                    s["phase"] = "answering"
                elif ev.kind == "tool_start":
                    s["phase"], s["tool"] = f"writing a tool call: {ev.call.name}", ev.call.name
                elif ev.kind == "tool_call":
                    s["phase"] = "tool call complete"
                else:
                    continue
                stat.phase = s["phase"]
            for ev in evs:
                s["tail"] = (s["tail"] + (ev.text or ""))[-600:]
            if stat.phase == "reading the prompt":
                stat.phase = "writing"

    def _progress(self, last_print, stat, every=1.0):
        """A progress line in the server window every `every` seconds while a request runs - its own figures (with
        several at once the shared status mixed one request's count with another's clock)."""
        return srv_queue._progress(self, last_print, stat, every)   # (serve/queues.py: the progress line)

    def _turn(self, hold, cancel=None, units=1, priority=None, stat=None):
        """The engine's turn for one request: the FIFO, given back at the end unless a fair slice already did.  The
        place is taken (and given up) inside the try: an exception while waiting - a FIFO that throws instead of
        waiting - left it in the line for ever, and every request behind it waited for a turn nothing would take.
        `stat` (task f1): the request's own record - its release is named by the level its grant was taken at
        (stat.fifo_prio), which a conversation-priority set moves at the pause points, not by the level the
        request opened with; without a stat (a maintenance path, an encode) the level given is the one to name.
        And (task W3) the tag its place in line carries, which is how `set_conv_priority` finds that place again
        to move it while the request still waits."""
        return srv_queue._turn(self, hold, cancel, units, priority, stat)   # (serve/queues.py: the engine turn)

    def _queue_wait(self, hold, cancel, units=1, priority=None, stat=None) -> Iterator[tuple[str, object]]:
        """A request's wait in the FIFO for its first turn, as ("ping", None) every QUEUE_PING_S - the streams write
        them as SSE comments (": keep-alive"), which every client's parser ignores (#483: a request queued behind a
        long answer sent nothing at all, and a client with a stream-idle timeout gave up on a turn that was only
        waiting).  hold[0] is True once the turn is this request's (_turn then holds it and gives it back); a client
        that goes away meanwhile - the GeneratorExit at a ping - gives its place back here.  `stat` (R122, Ken's
        trigger decision): a turn that does not come on the first look marks the request as one that had to wait -
        from there on its client may get the padding / empty events; one granted straight off never does.  The
        client's own deadline (SCHED-11: X-Saguaro-Max-Wait / max_wait_s, on `cancel`) ends the wait as
        wait_expired (ERR-10, a 503 the client may retry); without one there is none (D-009)."""
        if cancel is None:                              # (no way to leave the line: _turn waits as before)
            return
        every = queue_ping_seconds()
        place = self.fifo.enqueue(units, priority, stat)
        try:
            last = time.monotonic()
            while not cancel.is_set():
                deadline = getattr(cancel, "_strata_queue_deadline", None)
                if deadline is not None and time.monotonic() >= deadline:
                    raise WaitExpired("the inference queue wait deadline expired; retry later")
                if self.fifo.wait_turn(place, timeout=0.05):
                    hold[0] = True
                    return
                if stat is not None:
                    stat.had_to_wait = True             # (it waited: the engine was somebody else's)
                if time.monotonic() - last >= every:
                    last = time.monotonic()
                    yield "ping", None
        finally:
            if not hold[0]:
                self.fifo.leave(place)

    @staticmethod
    def _resumed_sampling(sampling, produced, hist=None):
        """The sampling for an engine call that goes on after `produced`: the thinking budget counts from where it got
        to (and is gone once the thinking was closed), and - when given - `hist`, the length of the ORIGINAL prompt
        (PLAN-port-conv-reuse): the engine remembers the turn by this call's prompt, which is the original plus what
        the earlier segments wrote - its generation prompt is no longer at its end - so the record's boundary must be
        measured from the original length (`_turn_hist`), not from the extended one."""
        tb = (sampling or {}).get("_think_budget")
        smp = dict(sampling or {})
        if isinstance(tb, int) and tb > 0:
            if (sampling or {}).get("_think_end") in produced:
                smp.pop("_think_budget", None)
                smp.pop("_think_end", None)
                smp.pop("_think_soft", None)
                smp.pop("_think_stops", None)
            else:
                smp["_think_budget"] = max(1, tb - len(produced))
                if isinstance(smp.get("_think_soft"), int):
                    smp["_think_soft"] = max(1, smp["_think_soft"] - len(produced))
        if hist is not None:
            smp["_turn_hist"] = hist
        return smp

    def _read_position(self):
        """(read, total) of the prompt THIS thread is reading, or None while it reads nothing: the pipe engines' PP
        lines land in `_tls.pp` (their multi path) and `_tls.own_pp` (solo, and QFN's per-request read - its batch
        slots report the same on BRP lines); both put the position and the prompt length first.  The fair reads
        read `_tls.pp` only (multi, where a read can pause with PAUSE); this sees every driver's own read, which is
        what the priority preemption of a read checks on its ticks (R122)."""
        tls = getattr(self.engine, "_tls", None)
        pp = getattr(tls, "pp", None) or (getattr(tls, "own_pp", None) or (None,))[0]
        return pp[:2] if isinstance(pp, (tuple, list)) and len(pp) >= 2 else None

    def _closed_as_rendered(self, ids, produced, think_end):
        return qwen.closed_as_rendered(self, ids, produced, think_end)   # (serve/families/qwen.py)

    def _loop_guard_on(self, sampling) -> bool:
        """The loop guard for this request: its own "loop_guard" when it sends one, else the server's."""
        own = (sampling or {}).get("loop_guard")
        return own if isinstance(own, bool) else bool(self.loop_guard)

    def _guard_piece(self):
        """The text of a token for the loop guard's tool-call markers: incremental (a character split across tokens
        whole), and a tokenizer without bytes decodes the token alone (no decode of the whole answer a token)."""
        d = Detokenizer(self.tok)
        return d.push if d.inc is not None else (lambda t: self.tok.decode([t]))

    def _block_suffixes(self, blocked, tools, kwargs):
        """{(name, args): (ToolRepeat, ids, thinks)}: for each blocked call (loop_guard.tool_blocked) the prompt that
        follows the model's completed tool-call block when the server answers it itself - its turn close, the tool
        result loop_guard.block_result, a user message loop_guard.block_note and the next assistant turn's opening
        (`thinks`: that opening is an open thinking block, which run() starts with loop_guard.block_steer).  None for
        a template with no supported call boundary or one that does not render a turn as a prefix of the next."""
        call_end = CALL_END
        if getattr(self.template, "deepseek", False):
            from serve.ds41_encoding import dsml_token, tool_calls_block_name
            # The parser rewrites DSML into CALL_END internally; the prompt and generated token IDs still use
            # the original DSML. Slice after the outer block, not an invoke or a legacy tag inside an argument.
            call_end = f"</{dsml_token}{tool_calls_block_name}>"
        elif getattr(self.template, "hy4", False):   # (Hy4-flash: the end of its wrapper, after the last call's own)
            call_end = "</tool_calls%s>" % self.template.hy4_tag
        elif getattr(self.template, "mistral5", False):   # (NemoChonk: a call's block ends at the turn's EOS -
            call_end = "</s>"                              #  the template writes </s> after the assistant turn)
        out = {}
        for key, rep in blocked.items():
            call = {"id": "call_loop_guard", "type": "function",
                    "function": {"name": key[0], "arguments": json.loads(key[1])}}
            head = [{"role": "user", "content": "."}, {"role": "assistant", "content": "", "tool_calls": [call]}]
            tail = [{"role": "tool", "tool_call_id": "call_loop_guard", "content": loop_guard.block_result(rep)},
                    {"role": "user", "content": loop_guard.block_note(rep)}]
            try:
                p = self.template.render(head, tools=tools, **{**kwargs, "add_generation_prompt": False})
                f = self.template.render(head + tail, tools=tools, **kwargs)
            except Exception as e:                  # (a template that wants more than this: notes only)
                print(f"[saguaro] loop guard: cannot block `{rep.name}` with this template ({e})", flush=True)
                return None
            if kwargs.get("enable_thinking") is False and f.endswith("<think>"):
                f += "</think>"                     # (as render_ids)
            if not f.startswith(p) or call_end not in p:
                return None
            out[key] = (rep, self.tok.encode(p[p.rindex(call_end) + len(call_end):] + f[len(p):], parse_special=True),
                        self._opens_thinking(f))
        return out

    def _keep_suffix(self, tools, kwargs, note=loop_guard.KEEP_NOTE):
        """(ids, thinks): the prompt that follows the model's own last words when it would end its turn short in a
        conversation that repeats itself (loop_guard.stops_short) - the template's turn end, a user message
        `note` (default loop_guard.KEEP_NOTE) and the next assistant turn's opening (`thinks`: an open thinking
        block).  None for a template that does not render a turn as a prefix of the next."""
        mark = "\u2063keep\u2063"                  # (the model's words, wherever the template puts them)
        head = [{"role": "user", "content": "."}, {"role": "assistant", "content": mark}]
        try:
            p = self.template.render(head, tools=tools, **{**kwargs, "add_generation_prompt": False})
            f = self.template.render(head + [{"role": "user", "content": note}], tools=tools, **kwargs)
        except Exception:
            return None
        if kwargs.get("enable_thinking") is False and f.endswith("<think>"):
            f += "</think>"
        if mark not in p or mark not in f:          # (the template keeps the assistant's words in the next turn)
            return None
        # what follows the model's own last words: the template's turn end, the note, the next assistant opening.
        # (Not "p's tail plus f past p": a template may render the assistant turn it ends differently from the one
        # before a user message - DeepSeek with no tools opens the current thinking with <think> and the earlier one
        # without, so p is not a prefix of f there; f's own copy of the words is the same position in both.)
        tail = f[f.rindex(mark) + len(mark):]
        if not tail:
            return None
        return (self.tok.encode(tail, parse_special=True), self._opens_thinking(f))

    def _opens_thinking(self, prompt: str) -> bool:
        return families.opens_thinking(self, prompt)   # (serve/families/: the open thinking block check)

    def _collapse(self, messages):
        return families.collapse(self, messages)   # (serve/families/: the loop guard's collapse)

    def _kept_going(self, kept, text):
        print(f"[saguaro] loop guard: the model would end its turn with nothing ({' '.join(text.split())[:80]!r}): "
              f"kept going ({kept}. time in this answer)", flush=True)
        with self.status_lock:
            self.loop_guard_counts["kept_going"] += 1

    def _tool_blocked(self, rep, tries):
        print(f"[saguaro] loop guard: `{rep.name}` again after {loop_guard.TOOL_NUDGES} notes ({rep.times} runs, the same "
              f"result): blocked ({tries}. time in this answer), not run - a note, the thinking steered away and on",
              flush=True)
        with self.status_lock:
            self.loop_guard_counts["tool_blocked"] += 1

    def _tool_repeat(self, messages):
        """The loop guard across turns (loop_guard.tool_repeat): the request's last tool call, made again and again
        with the same arguments and the same result - a user message with loop_guard.tool_note() follows its result
        (inside the result GLM-5.3 ran the call again; as a message of its own it moved on).  Only this prompt changes:
        the client's conversation stays as it sent it (its next request matches the kept one up to that result, so
        only the tail is read again)."""
        rep = loop_guard.tool_repeat(messages)
        if rep is None:
            return messages
        print(f"[saguaro] loop guard: `{rep.name}` {rep.times} times with the same arguments and result: a note after it",
              flush=True)
        with self.status_lock:
            self.loop_guard_counts["tool_repeats"] += 1
        return messages + [{"role": "user", "content": loop_guard.tool_note(rep)}]

    def _loop_noted(self, act, written: int):
        """A loop the guard broke: a line in the server window, and the Monitor's count."""
        print(f"[saguaro] loop guard: {act.describe()}"
              f"{' (now ' + format(written, ',') + ' tokens)' if act.kind != loop_guard.STOP else ''}", flush=True)
        with self.status_lock:
            c = self.loop_guard_counts
            c["detected"] += 1
            c[{loop_guard.PENALTY: "penalised", loop_guard.CLOSE_THINKING: "thinking_closed",
               loop_guard.STOP: "stopped"}[act.kind]] += 1

    def _sliced(self, ids, max_new, sampling, cancel, emb, hold, stat, guard=None) -> Iterator[int | None]:
        """engine.generate(), in fair slices (SAGUARO_FAIR_SLICE_S): once this answer has been decoding that long and
        another request waits for the engine, the engine stops here, the FIFO goes to the next request and this one
        queues behind it.  Back in turn, it goes on with prompt + what it already wrote as the new prompt: the
        engine's conversation slots hold this prompt's state, so only the tokens written since are read again (a
        prompt read is ~30x a decode step's speed).  Concurrent chats then all move on instead of waiting behind the
        longest answer, and a short side request (an agent's title, a summary) no longer waits for a whole turn.
        The caller sees one stream of token ids (None: a heartbeat, also while queued again).  `hold[0]` says
        whether this request holds the FIFO now.  Not for image prompts: their state is never kept in a slot.

        R122: a request gives its place up the same way and at once, on the next decode token's tick, where
        `FairLock.step_aside` says so - a LOW one whenever any normal or high request runs or waits (even when a
        place is free: low is "only while idle"), a NORMAL one only for a waiting high one that does not fit -
        and on a read tick (PP/BRP lines) only where the engine keeps a stopped read (PAUSE where it can, QFN's
        cut where its conversation stays live at the token reached; every other engine's read runs to its end).  The same resumed call: prompt + written tokens, _resumed_sampling, the segments'
        stats summed, the same streamed text - and it waits with keep-alives, leaving the line if the client goes.

        With the loop guard (`guard`, serve/loop_guard.py) every id goes through it and the caller gets only what
        lies before the short tail it holds back (what could still be a loop's repeats, at most HOLD_MAX tokens).  A
        loop restarts the engine the same way, at once and still holding the FIFO: prompt + what is kept (the repeats
        not sent yet dropped; after a third loop in the thinking, the model's end-of-thinking token too) with a short repetition penalty, which a call
        of its own ends and the request's own sampling follows; or the answer ends there (LOOP_STOP).  Until then the
        engine calls and their sampling are the ones without it."""
        produced, cur, left, smp = [], list(ids), max_new, sampling
        segments = []                                   # each slice's DONE (engine.last), summed at the end
        # (R122 + task f1: the level this answer gives its place up at is NOT captured once - a conversation's
        #  own priority can be set from the Monitor while the answer runs, so prio re-reads stat.prio at the top
        #  of every tick: each decision below, and the pause lines under it, run at the level it holds NOW)
        preempt = None                                  # (R122: the higher-priority request this answer gave its
        #  place up for - while it waits, what it waits for; its name goes in the pause lines)
        pos = None                                      # (a read cut: where its PP/BRP tick found it)
        resume_note = None                              # (P124b: a read cut that got its place back: the prompt
        #  tokens it is waiting to log the engine's real reused figure for; None: nothing to report)
        sent = 0                                        # produced[:sent] went to the caller (the guard holds the rest)
        # the thinking budget closed at a sentence's or line's end (THINK_GRACE, #613): past `soft` tokens of
        # reasoning, the first token that ends one is followed by the end of the thinking - this call stops there and
        # the next goes on with it (the engine's own close, its think_budget, comes later, for reasoning with none)
        soft, think_end = (sampling or {}).get("_think_soft"), (sampling or {}).get("_think_end")
        hard = (sampling or {}).get("_think_hard")      # (no engine close: here at the latest - Inkling 2)
        close = list((sampling or {}).get("_think_close") or [think_end])   # (what closes it: Inkling 2's three marks)
        leaves = set((sampling or {}).get("_think_marks") or ())   # (other tokens that end the reasoning)
        head = (sampling or {}).get("_think_head")      # (the message's header says whether it is reasoning: Glimmer)
        soft_text = self._guard_piece() if isinstance(soft, int) and isinstance(think_end, int) else None
        tail_text = ""
        read_s = fair_read_seconds() if getattr(self.engine, "multi", 0) else 0.0
        while True:
            last0 = getattr(self.engine, "last", None)
            smp_call, n_call = guard.sampling(smp, len(produced), left) if guard is not None else (smp, left)
            if stat is not None and stat.rank_cap is not None and stat.rank != (smp_call or {}).get("_rank"):
                smp_call = {**(smp_call or {}), "_rank": stat.rank, "_priority": stat.prio}   # (the conversation's own)
            gen = self.engine.generate(cur, n_call, smp_call, cancel, embeddings=emb) if emb else \
                self.engine.generate(cur, n_call, smp_call, cancel)
            slice_s, t0, cut, pausing, claimed = fair_slice_seconds(), None, False, False, False
            preempt, pos = None, None                   # (R122: the pause and its read position belong to THIS
            #  engine call: left over from an earlier one, a plain fair slice would be logged as a priority pause)
            act, got, closed = None, 0, False           # the loop guard's action; this call's tokens; a soft close
            t_read, paused_for = None, set()            # fair reads: the first chunk report's time, who it paused for
            try:
                for t in gen:
                    prio = stat.prio                    # (task f1: the conversation's level NOW - a set from the
                    if prio != stat.fifo_prio:          #  Monitor lands on the next tick, and the running grant
                        self.fifo.regrade_held(prio)    #  moves to it at once: the step-aside decision below, the
                        stat.fifo_prio = prio           #  idle rule's count and the pause line's naming all see
                                                        #  the level the answer really runs at from here)
                    if resume_note is not None:         # P124b: the resumed read logs the engine's OWN reused
                        kept = getattr(self.engine, "reused", None)   #  figure (QFN's RESUME line, the same one its
                        if isinstance(kept, bool):                    #  DONE carries). P125l: saguaro-ik2 says no
                            kept = None                               #  RESUME, but its PP line carries a reuse
                        if kept is None:                              #  field (progress_reuse) - and its 0 means
                            kept = getattr(self.engine, "progress_reuse", None)   #  the read was LOST, said as one
                        if kept == 0 and t is None and getattr(self.engine, "batch", 0) and \
                                not isinstance(getattr(self.engine, "progress_reuse", None), int):
                            pass    # (G4 b10: a QFN slot read's figure lands with its BRA; until then the per-request
                            #        0 stands - the line said "0 of 59,903 reused" for a read that reused 45,312:
                            #        under --batch a 0 waits for the first token)
                        elif isinstance(kept, int) and 0 <= kept <= resume_note:
                            print(f"[saguaro] priority: the {PRIORITY_NAMES[prio]} prompt read continued: "
                                  f"{kept:,} of {resume_note:,} tokens reused", flush=True)
                            resume_note = None
                        elif t is not None or getattr(self.engine, "progress", None) is not None:
                            #  the old numberless wording for an engine that reports no figure over the pipe
                            #  (GLM's PAUSE keeps by protocol, its line says no number). P125l: it waits for the
                            #  read to report SOMETHING (its first PP line, or a token): the quiet-10 s heartbeat
                            #  that can precede that first line says nothing about whether the engine kept the
                            #  read - the card run logged "continues from where the engine kept it" while its
                            #  first PP reported reuse 0 - and "continues" is only ever claimed once the read
                            #  has actually started reporting
                            print(f"[saguaro] priority: the {PRIORITY_NAMES[prio]} prompt read continues "
                                  f"from where the engine kept it", flush=True)
                            resume_note = None
                    if guard is None:
                        yield t
                    elif t is None:
                        yield None
                    if t is None:
                        # SAGUARO_FAIR_READ_S: this prompt read that long (from its first chunk report: a request
                        # queued behind another's read never pauses its own), someone waiting behind it - PAUSE: the
                        # engine stops at a chunk boundary and keeps what it read; the rest after they started
                        pp = getattr(getattr(self.engine, "_tls", None), "pp", None)
                        if pp and t_read is None:
                            t_read = time.monotonic()
                        if read_s > 0 and t0 is None and not pausing and not emb and not self.stopping and pp \
                                and pp[0] < pp[1] and time.monotonic() - t_read >= read_s \
                                and getattr(self.engine, "can_pause", False):
                            paused_for = self.engine.waiting_behind(2.0)
                            if paused_for:
                                self.engine.pause()
                                pausing = True
                                print(f"[saguaro] fair read: {pp[0]:,} of {pp[1]:,} prompt tokens read, paused for "
                                      f"{len(paused_for)} waiting request(s); the rest after they started", flush=True)
                        # R122: a read tick and step_aside saying so (a low read beside a running or waiting
                        # person, a normal one for a waiting high that does not fit) - give the place up at once,
                        # no timer, and only for engines that keep a stopped read: GLM by its PAUSE, a multi
                        # conversation engine or solo with keeps_stopped_read (the line engine keeps a cancelled
                        # read, generate.cpp #573; maya-metal drops one, so it never claims it), and QFN by its
                        # cut SOLO (the conversation stays live at the token reached, keeps_stopped_read) - and
                        # since P125m by its cut under --batch too, each leg keeping what it read by ONE mechanism:
                        # an old-school batch admission reads on the engine's own reader thread, which pauses
                        # between two LAYERS of its chunk and is kept with the conversation, rows included
                        # (generate.cpp captures the pause on that leg; the engine's INFO batch line says
                        # layer_pause=1 while SAGUARO_LAYER_PAUSE is on - its pauses_batch_read), so the cut lands
                        # within one layer pass; a slot-admit machine's read (SAGUARO_SLOT_ADMIT) is stopped in its
                        # SLOT and keeps its part there - BRA 0 cancel kept=<n>, the driver books the slot, the next
                        # BGEN continues (the engine says slot_keepread=1 - G10 - and the driver answers it with
                        # keeps_stopped_batch_read). A batch engine saying neither word still drops a cut read
                        # (nothing of it reaches the next BGEN), so its read runs on, as before; every other
                        # engine's read runs to its end rather than lose what it read.
                        if (prio < PRIORITY_HIGH and t0 is None and not pausing and not emb and not self.stopping
                                and ((getattr(self.engine, "can_pause", False) and getattr(self.engine, "multi", 0))
                                     or (getattr(self.engine, "keeps_stopped_read", False)
                                         and (not getattr(self.engine, "batch", 0)
                                              or getattr(self.engine, "pauses_batch_read", False)
                                              or getattr(self.engine, "keeps_stopped_batch_read", False))))):
                            pos = self._read_position()
                            if pos and pos[0] < pos[1] and self.fifo.step_aside(prio):
                                # (the decision held; the last waiter can still have left the line by now -
                                #  name the highest level that runs or waits, or this request's own one)
                                claimed, preempt = True, PRIORITY_NAMES[self.fifo.highest_active() or prio]
                                if getattr(self.engine, "can_pause", False):
                                    self.engine.pause()   # (GLM, multi or solo: the state with what it read stays)
                                    pausing = True
                                else:
                                    cut = True            # (STOP: gen.close() drains to the DONE, the engine keeps
                                    break                 #  the conversation at the token it reached)
                        continue
                    produced.append(t)
                    if soft_text is not None:
                        if head and t == head[0] and head[1] not in tail_text or t == think_end or t in leaves:
                            soft_text = None            # (closed: by the model, or the engine's budget)
                        else:
                            head = None if head and t == head[0] else head
                            tail_text = (tail_text + (soft_text(t) or ""))[-16:]
                            if len(produced) >= soft and (think_boundary(tail_text) or
                                                          isinstance(hard, int) and len(produced) >= hard) \
                                    and len(produced) < max_new - len(close):
                                closed = True
                    if guard is not None:
                        got += 1
                        act = guard.push(t, len(produced)) if not closed else None
                        if act is not None:
                            break                       # (gen.close(): STOP + drain, still holding the FIFO)
                        while sent < len(produced) - (guard.hold if not closed else 0):
                            sent += 1
                            yield produced[sent - 1]
                    if closed:
                        break                           # (gen.close(): STOP + drain, still holding the FIFO)
                    if t0 is None:
                        t0 = time.monotonic()
                    # R122: give the place up at once on this token's tick (as a fair slice does: PAUSE where the
                    # engine keeps the state, else cut), not on the SAGUARO_FAIR_SLICE_S timer, where step_aside
                    # says so: a low answer steps aside whenever a normal or high one runs or waits - a free place
                    # is no shield, low is "only while idle" - and a normal one only for a waiting high one that
                    # does not fit (claim_yield's counting: only as many runners as the waiter needs).  Never for
                    # a waiter of an equal or lower priority, and never a high answer.
                    if (prio < PRIORITY_HIGH and not pausing and not emb and not self.stopping
                            and len(produced) < max_new and self.fifo.step_aside(prio)):
                        # (the decision held; the last waiter can still have left the line by now - name the
                        #  highest level that runs or waits (the normal this low one steps aside for is RUNNING,
                        #  not waiting), or this request's own level rather than crash)
                        claimed, preempt = True, PRIORITY_NAMES[self.fifo.highest_active() or prio]
                        if getattr(self.engine, "can_pause", False):
                            self.engine.pause(keep=len(cur) == len(ids))   # its first slice (as a fair slice's)
                            pausing = True
                        else:
                            cut = True
                            if hasattr(self.engine, "collect_tail"):
                                self.engine.collect_tail()   # (QFN: the tokens it wrote past this one, below)
                            break
                    if slice_s > 0 and not pausing and not emb and not self.stopping and len(produced) < max_new \
                            and self.fifo.waiting() and time.monotonic() - t0 >= slice_s \
                            and self.fifo.claim_yield(slice_s):     # (one runner a waiter, not every runner)
                        claimed = True
                        if getattr(self.engine, "can_pause", False):
                            # PAUSE: the engine keeps the state with what it wrote; the tokens it still writes
                            # before its DONE go to the client as usual, so the next prompt continues that state
                            self.engine.pause(keep=len(cur) == len(ids))   # its first slice
                            pausing = True
                        else:
                            cut = True
                            if hasattr(self.engine, "collect_tail"):
                                self.engine.collect_tail()
                            break
                if pausing:
                    done = getattr(self.engine, "last", None)
                    cut = len(produced) < max_new and (done is last0 or (done or {}).get("finish") == "cancel")
            finally:
                gen.close()                             # STOP + drain to this slice's DONE, still holding the FIFO
                if claimed and not (cut and not closed and act is None):
                    self.fifo.unclaim_yield()           # (it ends, or goes on some other way: no place given up)
                fresh = getattr(self.engine, "last", None)
                if fresh is not None and fresh is not last0:
                    segments.append(fresh)
            tail = self.engine.take_spill() if cut and produced and hasattr(self.engine, "collect_tail") else None
            if tail and not closed and act is None:
                # G4 pause: a cut QFN answer's slot holds the prompt and every token but the last the engine WROTE -
                # it wrote past the one this loop stopped at.  Those tokens are the answer's (sent as usual): with
                # them the resumed prompt runs one token past the held stream and continues it; without them it
                # equals the held stream, which the engine can only serve from its turn checkpoint, re-reading the
                # written tokens - the resumed answer then differed from an uncut one (mortar 12-19, b10).
                for t in tail:
                    if len(produced) >= max_new:
                        break
                    produced.append(t)
                    if soft_text is not None and (t == think_end or t in leaves):
                        soft_text = None                # (closed by the model: no budget close after it)
                    if guard is None:
                        yield t
                        continue
                    got += 1
                    act = guard.push(t, len(produced))
                    if act is not None:
                        break
                    while sent < len(produced) - guard.hold:
                        sent += 1
                        yield produced[sent - 1]
                if act is not None or len(produced) >= max_new or produced[-1] in self.stop_ids:
                    cut = False                         # (it ended, or the guard acts: no resume from the cut)
                    if claimed:
                        self.fifo.unclaim_yield()
            if closed:                                  # the budget, at a sentence's or line's end: the thinking ends
                later = len(produced) - soft
                canon = self._closed_as_rendered(ids, produced, think_end) if close == [think_end] else None
                if canon is not None:                   # (as the next turn's history renders it: that turn reuses)
                    produced[:] = canon
                else:
                    produced.extend(close)
                sent = len(produced)
                soft_text = None
                yield from close
                if guard is not None:
                    guard.thinking_closed(produced)
                print(f"[saguaro] thinking reached its budget ({soft} tokens): closed "
                      f"{'at the end of a sentence or line, ' if think_boundary(tail_text) else ''}"
                      f"{later} tokens later; answering", flush=True)
                if cancel.is_set() or self.stopping:
                    break
                cur, left = list(ids) + produced, max_new - len(produced)
                smp = self._resumed_sampling(sampling, produced, len(ids))
                continue
            if act is not None:                         # a loop: what is kept, then on from there - or the end
                del produced[max(sent, len(produced) - act.drop):]   # (what was sent stays sent: only the held tail goes)
                if act.kind == loop_guard.CLOSE_THINKING:
                    produced.append(guard.think_end)
                guard.resume(produced, act)
                self._loop_noted(act, len(produced))
                if act.kind == loop_guard.STOP or len(produced) >= max_new or cancel.is_set() or self.stopping:
                    break
                cur, left = list(ids) + produced, max_new - len(produced)
                smp = self._resumed_sampling(sampling, produced, len(ids))
                continue
            if not cut:
                if guard is not None and n_call < left and got >= n_call and produced[-1] not in self.stop_ids \
                        and not cancel.is_set() and not self.stopping:
                    # the guard's penalty ended that call: on with the request's own sampling, still holding the FIFO
                    cur, left = list(ids) + produced, max_new - len(produced)
                    smp = self._resumed_sampling(sampling, produced, len(ids))
                    continue
                break
            with self.status_lock:
                mine = dict(self.status)
                stat.clear()                            # queued again: not decoding, so no part of the live rate
                self.active -= 1
                hold[1] = False
                stat.at_engine = False                  # (it holds no engine place: neither read nor write counts now)
                self.status["busy"] = self.active > 0
                self.status["queued"] += 1
                self._wall_tick()
            waiting = self.fifo.waiting()
            prio = stat.prio                            # (task f1: take a level the conversation was given while
            if prio != stat.fifo_prio:                  #  this answer ran - its pause point is where the queue
                self.fifo.regrade_held(prio)            #  claim moves too: the held grant goes over first (the
                stat.fifo_prio = prio                   #  release below names the new level), then the new place
            place = self.fifo.yield_place(units=1, priority=prio, tag=stat)   # (W3: tagged, so a level set
            #  while it stands in line again moves that place) in line, and the place free, in one step:
            #                                     behind whoever waits now - at its level NOW, so the resumed
            #                                     answer keeps its claim against the queue behind it
            stat.had_to_wait = True                     # (R122, Ken's trigger decision: back in line - a pause or
            #                                     a slice's wait counts as queued once: its client may get the
            #                                     padding / empty events from here)
            hold[0] = False
            if preempt:
                stat.paused_for_priority = True
                if produced:
                    where = f"answer paused at {len(produced)} tokens"
                else:
                    where = f"prompt read paused at {pos[0]:,} of {pos[1]:,} prompt tokens"
                    # P125j: a QFN solo read cut BETWEEN two layers of a chunk says where on its DONE
                    # (paused_layer/paused_chunk/paused_at) - name it: the chunk's lower layers were read,
                    # and the next call of this prompt goes on at that layer, not at the chunk's end.
                    lp = fresh if fresh is not last0 and isinstance(fresh, dict) else None
                    if lp is not None and isinstance(lp.get("paused_layer"), int):
                        where += (f", inside chunk {lp.get('paused_chunk', -1)} at layer {lp['paused_layer']}"
                                  f" (the chunk from token {lp.get('paused_at', -1):,})")
                print(f"[saguaro] priority: a {PRIORITY_NAMES[prio]} "
                      f"{where} for a {preempt}-priority request ({waiting} waiting)", flush=True)
            else:
                print(f"[saguaro] fair slice: {len(produced)} tokens written, the engine goes to the next request "
                      f"({waiting} waiting); this one continues after it", flush=True)
            try:
                paused_at, noted = time.monotonic(), False
                while not self.fifo.wait_turn(place, timeout=0.1):
                    if cancel.is_set() or self.stopping:
                        return
                    if preempt and not noted:
                        waited = time.monotonic() - paused_at
                        if waited >= 600:
                            # R122: a long pause says so once - the request is never ended or promoted for waiting,
                            # it ends only when its client goes away, asks to stop, or the server stops
                            noted = True
                            print(f"[saguaro] priority: a {PRIORITY_NAMES[prio]} "
                                  f"{'answer' if produced else 'prompt read'} has been paused for "
                                  f"{int(waited // 60)} min", flush=True)
                    yield None                          # keeps the client's watchdog calm while queued again
                hold[0] = True
            finally:
                if not hold[0]:                         # the client went away while queued again
                    self.fifo.leave(place)
                with self.status_lock:
                    self.status["queued"] -= 1
            if preempt:                                 # R122: its turn again - the answer goes on from exactly the
                stat.paused_for_priority = False        #  token it reached, nothing the engine holds re-read.
                if produced:
                    print(f"[saguaro] priority: the {PRIORITY_NAMES[prio]} answer continues", flush=True)
                else:
                    # P124b: a resumed READ used to say "continues from where the engine kept it" whether the engine
                    # had kept it or not - mortar's switch to another conversation had quietly dropped the partial
                    # read, and the "continued" read started from 0 again. The number the engine really reuses only
                    # exists on the resumed call (its RESUME line); the line waits for that call's first output.
                    resume_note = pos[1] if pos else None
            with self.status_lock:
                self.active += 1
                self.touch_telemetry()
                hold[1] = True
                stat.at_engine = True
                self.status.update({k: mine[k] for k in ("busy", "phase", "prompt_tokens", "started", "tool", "tail",
                                                         "max_tokens") if k in mine},
                                   generated=len(produced))
                self._wall_tick()
            if paused_for:   # a paused read: back once the requests it paused for have started (else the engine
                until = time.monotonic() + fair_read_yield_seconds()   # takes it up at once, ahead of them)
                while time.monotonic() < until and not self.stopping and not cancel.is_set() \
                        and not self.engine.started(paused_for):
                    yield None
                    time.sleep(0.25)
            if self.stopping or cancel.is_set():
                break
            if hasattr(self.engine, "alive") and not self.engine.alive():   # it died in the request in between
                print("[saguaro] the engine had stopped; starting it again (a minute or two) ...", flush=True)
                self.restart_engine()
            cur, left = list(ids) + produced, max_new - len(produced)
            smp = self._resumed_sampling(sampling, produced, len(ids))   # (the thinking budget counts from where it got to;
                                                                          #  the reply's boundary is the original prompt's end)
        if len(segments) > 1:                           # the request's figures, over all its slices
            first, last = segments[0], segments[-1]
            merged = dict(last, prompt_tokens=first.get("prompt_tokens"), reused=first.get("reused"))
            for k in ("generated", "prompt_ms", "decode_ms", "drafts_accepted", "drafts_offered", "hits", "lookups"):
                if all(k in sg for sg in segments):
                    merged[k] = sum(sg[k] for sg in segments)
            self.engine.last = merged
        lastd = getattr(self.engine, "last", None)
        if isinstance(lastd, dict) and (lastd.get("prompt_tokens") or 0) > len(ids):
            self.engine.last = own_prompt_figures(lastd, len(ids))   # (the first call's DONE was not seen)
        if guard is not None and not cancel.is_set():   # the end: what the guard still held back
            while sent < len(produced):
                sent += 1
                yield produced[sent - 1]
            if guard.events and guard.events[-1].kind == loop_guard.STOP:
                yield LOOP_STOP                         # (run(): the answer ends here, finish "stop")

    def run(self, ids, thinking, tools, max_new, sampling, cancel) -> Iterator[tuple[str, object]]:
        """Yields ("event", Event) as text arrives, then ("done", {"finish": .., "completion_tokens": ..}).  Inkling 2's
        hidden thinking (prepare: a picture with thinking off, IK2_HIDDEN_THINK) has its reasoning events left out."""
        answer = self._answer(ids, thinking, tools, max_new, sampling, cancel)
        if getattr(self.template, "deepseek", False) and self.think_end_id is not None:
            answer = reclose_as_reasoning(answer)      # (its THINK_CLOSED items: #1392)
        if getattr(self.template, "inkling", False) and (sampling or {}).get("_prefill") == IK2_HIDDEN_THINK:
            return without_reasoning(answer)
        return answer

    @staticmethod
    def lowered_think_budget(budget: int, max_new, forced: int = 1, *,
                             reserve_answer: bool = False) -> tuple[int, int | None]:
        """-> (budget, soft) for a request whose output limit is `max_new` (None or 0: none): `forced` tokens of the
        close count toward that limit (</think>: 1).  A limit of THINK_TINY_LIMIT or less lowers the budget (a side
        request such as a title must still get an answer: a reserve is kept for it) and leaves it at that - no soft;
        a larger one is the client's cap on the whole output and leaves the budget alone unless `reserve_answer` is
        set (Qwen4: keeps a quarter of `max_new`, 512..8192 tokens, so a client's `max_tokens` at or below the
        thinking budget still closes the thinking and leaves room for the answer).  Otherwise `soft` is the budget at
        which the reasoning is closed at its next sentence or line end, and `budget` the hard one THINK_GRACE tokens
        later (at most half the room the limit leaves after it; no room: no soft, #613)."""
        if max_new and int(max_new) <= THINK_TINY_LIMIT:
            reserve_floor = max(0, int(os.environ.get("SAGUARO_GLM_THINK_RESERVE", "1024") or 1024))
            reserve = max(int(max_new) // 4, min(reserve_floor, max(1, int(max_new) // 2)))
            return (max(1, min(budget, int(max_new) - reserve - forced)), None)
        if max_new and reserve_answer:
            reserve = min(max(int(max_new) // 4, 512), 8192)
            budget = max(1, min(budget, int(max_new) - reserve - forced))
        room = (int(max_new) - budget - forced) // 2 if max_new else THINK_GRACE
        grace = max(0, min(THINK_GRACE, room))
        return (budget + grace, budget) if grace > 0 else (budget, None)

    def _answer(self, ids, thinking, tools, max_new, sampling, cancel) -> Iterator[tuple[str, object]]:
        """run()'s answer, every event of it."""
        defaults = {**self.sampling_defaults, **self.shared}   # the config's, then the Chat settings shared with apps
        if defaults:                   # the request's own fields win (explicit 0 stays greedy)
            req_values = {k: v for k, v in (sampling or {}).items() if v is not None}
            sampling = {**defaults, **req_values}
        responses = (sampling or {}).get("_responses") is True
        single_tool = responses and (sampling or {}).get("parallel_tool_calls") is False
        glm = getattr(self.template, "glm_effort", False)   # (#1412: glm_dsa is not a Saguaro template, the effort flag is)
        # (#1392's THINK_CLOSED items: only run()'s DeepSeek wrapper takes them out - on any other template one would
        #  reach the streams as an unknown item, and token_only_end (P124q) is set for QFN/GLM/MiniMax/Hy4 too)
        reclose = getattr(self.template, "deepseek", False) and self.think_end_id is not None
        reject_tool_protocol = glm and (sampling or {}).get("_api") in ("openai", "web")
        def new_parser(in_thinking=None, note=False, marks=True):
            # (in_thinking: the segment's prompt already closed the thinking - see keep, below - so its first token
            # is the answer's, not the reasoning's)
            return OutputParser(thinking=thinking if in_thinking is None else thinking and in_thinking, tools=tools,
                                stream_tools=True, dsml=getattr(self.template, "deepseek", False),
                                token_only_end=((getattr(self.template, "deepseek", False) or   # (P124q: every engine
                                                 # whose model ends thinking with a SINGLE token closes on the token
                                                 # alone - QFN's </think> is its token 248069 at every turn's end,
                                                 # GLM's is its </think> (the thinking budget's forced close sends
                                                 # that very id), MiniMax's is </mm:think>, Hy4's the suffixed
                                                 # </think:..> the pack renames to </think>.  A quote of the tag in
                                                 # the thinking - an agent reading this server's code - is text, not
                                                 # its end.  Inkling 2 has no such token: its segment marks end the
                                                 # reasoning, so it keeps the text search.  ds4's ERNIE is the known
                                                 # exception to that rule: its end IS a vocabulary token (the id of
                                                 # </ernie:think>, :3622), but ErnieRewriter turns the mark into
                                                 # text and the text search closes the reasoning, so a quote of
                                                 # the tag ends it too - it stays out of this list as merged; and
                                                 # the whole rule needs the token to EXIST (think_end_id): with a
                                                 # tokenizer that has no end-of-thinking token the engine can never
                                                 # send one, so the text </think> closes the reasoning after all)
                                                 getattr(self, "engine_kind", None) in ("qfn", "glm",
                                                                                         "minimax", "hy4"))
                                                and self.think_end_id is not None),
                                quoted_think_end=getattr(self.template, "glm_effort", False),   # (#1407: a GLM quoting
                                                 # `</think>` in its reasoning keeps it - read only where the thinking
                                                 # ends as text, which here is a tokenizer with no end-of-thinking
                                                 # token (glm_dsa is not a Saguaro template))
                                minimax=getattr(self.template, "minimax", False),
                                inkling=getattr(self.template, "inkling", False),
                                ernie=getattr(self.template, "ernie", False),
                                glimmer=getattr(self.template, "glimmer", False),
                                mistral5=getattr(self.template, "mistral5", False),
                                strict_tools=responses, single_tool=single_tool, inkling_note=note,
                                reject_tool_protocol=reject_tool_protocol,
                                call_marks=marks and bool(getattr(self, "call_marks", None)))
        prefill = (sampling or {}).get("_prefill") or ""   # the call's opening, already in the prompt (prepare)
        # Inkling 2, thinking off (the prompt opened the answer's text): a note of its reasoning there, followed by a
        # second message, is the reasoning (IK2_TEXT_PREFILL).  Only the request's own first parser reads it so
        parser = new_parser(note=bool(getattr(self.template, "inkling", False)) and not thinking and
                            prefill == IK2_TEXT_PREFILL)
        # calls the loop guard blocks in this answer (prepare, _block_suffixes): {(name, args): (ToolRepeat, ids)}.
        # While there are any, the answer's calls are held back (`pending`) until it ends; one that ends it alone
        # with a blocked call never goes out - the server answers it in the prompt and the model goes on, as often as
        # it takes (only max_tokens ends it, as any answer)
        blocked = dict((sampling or {}).get("_blocked") or {})
        keep = blocked.pop("_keep", None)           # (ids, thinks, seen): the answer may not end the turn short
        think_resume = (sampling or {}).get("_think_resume")   # (ids, thinks): a quoted marker inside the thinking
        think_restarts = 0                          # times the thinking was resumed in this answer
        said = []                                   # this engine call's text for the user (stops_short)
        reason_said = []                            # its reasoning's text (a call the model wrote in it, salvaged below)
        join = None                                 # after a keep: the paragraph break before the continuation (#921)
        kept = 0                                    # times it was kept going in this answer
        called = False                              # it wrote a tool call (then its turn does not end here)
        pending, tries, sent_call = [], {}, False
        seg = {"prompt": ids, "ids": [], "next": None}   # this engine call's prompt and tokens; the next one's
        # (a forced call's opening is the model's call token in the prompt: its mark, where the parser reads marks)
        pre_events = parser.feed(prefill.replace(CALL_START, CALL_MARK) if parser.call_marks else prefill) \
            if prefill else []
        detok, n, finish = Detokenizer(self.tok), 0, "length"
        reasoning_tokens = 0
        note_tokens = 0                                 # (Inkling's held note: reasoning tokens once it is the reasoning)
        held = ""                                       # text that may be the start of a stop marker (stop_texts)
        # the client's own stop strings (OpenAI "stop", Anthropic "stop_sequences"): the answer ends before one.  They
        # apply to the answer, not inside the reasoning; the model's own end-of-turn markers apply everywhere
        client_stops = client_stop_strings(sampling)
        matched = None                                  # the client stop string that ended the answer
        timings, before = None, None                    # this request's timings; the engine's `last` before it
        raw_ids = []                                    # every generated id (SAGUARO_DEBUG: dump raw model text)
        guards = []                                     # this request's loop guard (the Monitor's row says what it did)
        # logprobs (a request that asks): each token's entry waits in lp_wait until text goes out, then rides with the
        # first text event (content or reasoning) after it.  The tokens of a tool call and of the end of the thinking
        # (a feed that leaves the reasoning: what waits then and is not the reasoning's last text) are none of the text
        # and are dropped, as are those of a stop string that ends the answer with no text before it (with text before
        # it, they go with that text); the end-of-turn token is never one (it ends the answer before its entry)
        n_top, lp_wait = logprobs_asked(sampling), []

        def with_lp(evs, was):
            if n_top is not None:
                crossed = was == "reasoning" and parser.state != "reasoning"
                for ev in evs:
                    if ev.kind in ("content", "reasoning") and ev.text:
                        if crossed and ev.kind == "content":
                            lp_wait.clear()
                            crossed = False
                        ev.logprobs = list(lp_wait)
                        lp_wait.clear()
                    elif ev.kind in ("tool_start", "tool_args", "tool_call"):
                        lp_wait.clear()
                if crossed:
                    lp_wait.clear()
            return evs
        emb = getattr(self.embeddings, "path", None)
        _no_picture_keys = object()                    # (no entry for this file: the host's own keys ride in sampling)
        if emb:                                        # (the server's keys for this file, or []: no keys for it)
            keys = self.picture_keys.pop(str(emb), _no_picture_keys)
            if keys is not _no_picture_keys:
                if keys:                               # (#2228: with them the engine reads no row it already holds)
                    sampling = {} if sampling is None else sampling
                    sampling["strata_img_keys"] = keys
                elif isinstance(sampling, dict):       # (a client's own keys never reach the engine)
                    sampling.pop("strata_img_keys", None)
        elif isinstance(sampling, dict):               # (no pictures at all: a client's keys mean nothing)
            sampling.pop("strata_img_keys", None)
        # Identity token: only a DONE line replaces engine.last, so a request that died, errored or was
        # disconnected must not have the PREVIOUS request's decode figures recorded as its own.
        engine_last0 = getattr(self.engine, "last", None)
        counted, my_started, my_first, queued = False, time.time(), None, False
        turn_err = None                                 # (the turn record's error: what ended the turn, if anything)
        stat = RequestStat()                            # this request's live figures
        stat.spec_off = request_spec_off(sampling)
        stat.turbo = turbo_live.turbo_of(sampling)      # (the Monitor's Turbo badge shows its options)
        stat.id, stat.api = next(self._req_ids), (sampling or {}).get("_api")
        stat.key_name = (sampling or {}).get("_key_name")   # (1.2.5: the key's name beside its priority in the Monitor)
        stat.rank = (sampling or {}).get("_rank")           # (P5 item 4: the request's rank - the per-rank
        #  expert counters count it; a caller that never went through check_request leaves it None = the default 5)
        stat.rank_cap = (sampling or {}).get("_rank_cap")
        prio = request_priority(sampling)               # (R122: its place in the FIFO and the preemption rule)
        stat.cid = (sampling or {}).get("_cid")
        stat.prompt_tokens, stat.max_tokens, stat.queued_at = len(ids), max_new, my_started
        conv_tail = (sampling or {}).get("_gen_tail")   # the reply's opening tokens (prepare's gt=): not the opening
        conv_tail = conv_tail if isinstance(conv_tail, int) and not isinstance(conv_tail, bool) and conv_tail > 0 else 0
        with self.status_lock:
            stat.conv = self._conv_open(ids, stat.api, (sampling or {}).get("_conv_label"), stat, conv_tail,
                                        meta=(sampling or {}).get("_client_meta"))
            if isinstance(sampling, dict):
                # (W3) back out to the caller's request: the id the Monitor's Conversations row shows for this
                #  turn.  openai_chunks carries it to the web app once (as `strata_conv`), whose header control
                #  then POSTs to the same endpoint the Monitor uses; nothing else reads it
                sampling["_conv_id"] = stat.conv.id
            cp = stat.conv.priority                     # (task f1: the conversation's OWN priority beats what this
            if cp is not None:                          #  request asked for - body, header or config default
                prio = cp
                srv_queue.level_rank(stat, prio)
            stat.prio = stat.fifo_prio = prio           # (its decisions and its FIFO claim start at one level;
            stat.priority = PRIORITY_NAMES[prio]        #  a set mid-answer moves them again, at the pause points)
            self.status["queued"] += 1
            self.waiting.add(stat)                      # (the Monitor's "Now": queued until its turn comes)
            queued = True                               # counted as waiting until its turn comes (below, or in finally)
        # SCHED-11 / ERR-10: the client's own deadline for this request's waits (check_request read it: the body's
        # max_wait_s, else the X-Saguaro-Max-Wait header) - on `cancel` where the driver's queue wait reads it (its
        # QueueWaitExpired), and the FIFO's and the card wait's own checks (SCHED-11: no server default deadline,
        # D-009: waiting is not refusing).
        mw = (sampling or {}).get("_max_wait_s")
        if mw is not None and cancel is not None and not getattr(cancel, "_strata_queue_deadline", None):
            cancel._strata_queue_deadline = time.monotonic() + float(mw)
        hold = [False, False]                           # holds the FIFO (fair slices let go of it); counts as active
        asked = time.monotonic()
        try:
            yield from self._queue_wait(hold, cancel, priority=prio,   # (#483: keep-alives while queued; the turn
                                        stat=stat)                     #  taken there; R122: at its own priority)
            with self._turn(hold, cancel, priority=prio, stat=stat):   #  (stat: the had_to_wait mark of a real
                #  wait, and the level its grant is taken and given back at - task f1)
                with self.status_lock:
                    self.status["queued"] -= 1
                    queued = False
                waited = time.monotonic() - asked
                if waited >= QUEUE_LOG_S:               # a long wait is worth a line: it is what a wedged FIFO looked like
                    print(f"[saguaro] this request waited {waited:.0f} s for the engine "
                          f"({self.fifo.waiting()} request(s) behind it)", flush=True)
                if cancel.is_set():
                    yield "done", {"finish": "cancel", "completion_tokens": 0}
                    return
                if self.stopping:
                    raise EngineStopped(f"stopped: {self.stop_why or 'the server is shutting down'}")
                if self.vision is not None and getattr(self.vision, "owed", False):   # memory an encode borrowed, not back yet
                    self.vision.settle()
                # after an idle unload, or issue #27: it died in an earlier request - and MEM-9 / D-038: when a
                # foreign process holds the card, the request waits here (heartbeats, the reason) and the load
                # starts by itself when the memory frees
                yield from self._ensure_engine(cancel, stat)
                if cancel.is_set():
                    yield "done", {"finish": "cancel", "completion_tokens": 0}
                    return
                with self.status_lock:
                    self.status.update(busy=True, phase="reading the prompt", prompt_tokens=len(ids), generated=0,
                                       started=time.time(), tool=None, tail="", max_tokens=max_new)
                    self.waiting.discard(stat)          # (out of the queue: its turn, and a row of its own now)
                    self.latest_request = stat
                    stat.phase, stat.prompt_tokens, stat.max_tokens = "reading the prompt", len(ids), max_new
                    stat.started = self.status["started"]
                    stat.at_engine = True                 # (its read's interval opens where the ENGINE took it: the
                    #  drivers' on_read_start marks it, or its first read step - a queue wait inside the turn is no
                    #  read time and must not spread the read's tokens over itself)
                    tls = getattr(self.engine, "_tls", None)   # this request's thread reads the engine's lines: its
                    if tls is not None:                        # PP steps count into the engine-total read rate
                        tls.on_read = lambda n, ts=None, ex=False, prov=False, rms=None, st=stat: \
                            self._note_read_safe(st, n, ts, ex, prov, rms)
                        tls.on_read_start = lambda st=stat: self._read_start(st)
                        tls.on_hb = lambda d, st=stat: self._note_hb_safe(st, d)   # (U5 read heartbeat, RHB lines)
                        tls.on_turn = lambda st=stat, **kw: turn_fact(st, **kw)   # (the turn record: slot, staging)
                        tls.read_leg_base = 0                  # (this request's read counting starts from nothing)
                    self.running.add(stat)
                    self.active += 1
                    self.touch_telemetry()
                    counted = hold[1] = True
                    my_started = self.status["started"]
                    self.last_request_at = time.time()
                    self._wall_tick()                     # (the totals' read/write wall clocks started or kept going)
                before = getattr(self.engine, "last", None)
                last_print = time.time()
                # the thinking budget goes to the engine with the request: a reasoning block still open after that many
                # tokens is closed there (its next token is </think>) and the answer follows in the same decode
                in_think = bool(thinking) and self.think_end_id is not None   # (tracked with no budget too, #786)
                alt_end = getattr(self, "think_end_id_alt", None)   # (P124q: MiniMax's plain "</think>" too, if its
                # vocabulary holds both names: sampling it means the same end as the canonical token above)
                host = bool(thinking) and not getattr(self.engine, "closes_thinking", True)   # (closed in _sliced)
                budgeted = in_think and self.think_budget > 0 and not host   # (0: the end token is still tracked)
                # The thinking budget is the config's ("thinking_budget"); a request's max_tokens (or the context
                # left) lowers it only when that output limit is tiny, THINK_TINY_LIMIT (1024) tokens or fewer - a
                # side request such as a title, which must still get an answer: a reserve is kept for it (a quarter,
                # with a preferred floor of SAGUARO_GLM_THINK_RESERVE, 1024, capped at half the limit). A larger
                # limit is the client's cap on the whole output and leaves the budget alone: a chat client's
                # max_tokens=4096 used to cut the thinking to ~3K tokens and close it while the model was still
                # reasoning - except with reserve_answer (Qwen4), where a client's max_tokens at or below the budget
                # keeps a quarter of the limit, 512..8192 tokens, for the answer instead. The forced </think> also
                # consumes one token of max_new, so account for it (lowered_think_budget).
                think_budget = self.think_budget
                soft = None                             # (the budget closed at a sentence's or line's end: _sliced)
                if budgeted:
                    think_budget, soft = self.lowered_think_budget(
                        think_budget, max_new, 1, reserve_answer=bool(getattr(self.template, "qwen4", False)))
                if host and self.host_close and self.think_budget > 0:
                    b, s_ = self.lowered_think_budget(self.think_budget, max_new, len(self.host_close),
                                                      reserve_answer=bool(getattr(self.template, "qwen4", False)))
                    sampling = {**(sampling or {}), "_think_budget": b, "_think_soft": s_ or b, "_think_hard": b,
                                "_think_end": self.host_close[0], "_think_close": self.host_close,
                                "_think_head": self.host_think}
                if bool(thinking) and self.ink_close and max_new and int(max_new) <= THINK_TINY_LIMIT:
                    # Inkling 2 (saguaro-ik2 closes no thinking itself): the same reserve for the answer as above -
                    # the server closes the reasoning at a sentence's or line's end past it, at the latest halfway
                    # through what is left, and the answer follows
                    reserve_floor = max(0, int(os.environ.get("SAGUARO_GLM_THINK_RESERVE", "1024") or 1024))
                    reserve = max(int(max_new) // 4, min(reserve_floor, max(1, int(max_new) // 2)))
                    ink_soft = max(1, int(max_new) - reserve - 1)
                    sampling = {**(sampling or {}), "_think_soft": ink_soft, "_think_end": self.ink_close[-1],
                                "_think_close": self.ink_close, "_think_marks": self.ink_marks,
                                "_think_hard": ink_soft + max(0, (int(max_new) - ink_soft - 3) // 2)}
                if budgeted:
                    sampling = {**(sampling or {}), "_think_budget": think_budget, "_think_end": self.think_end_id}
                    if soft is not None:
                        sampling["_think_soft"] = soft
                        if getattr(self.template, "deepseek", False):
                            stops = getattr(self, "_think_stops", None)
                            if stops is None:
                                stops = self._think_stops = think_stop_tables(self.tok)
                            if stops:
                                sampling["_think_stops"] = stops
                # SAGUARO_DS4_RESTORE_POINTS: where the DeepSeek engine keeps restore points for this prompt (never a
                # client's own `_restore`; not with pictures, whose spans the engine reads whole)
                if sampling and "_restore" in sampling:
                    sampling = {k: v for k, v in sampling.items() if k != "_restore"}
                on, tail = restore_point_settings()
                if on and not emb and getattr(self.template, "deepseek", False):
                    pts = deepseek_restore_points(ids, self.ds_user_id, self.ds_system_id, tail,
                                                  assistant_id=self.ds_assistant_id)
                    if pts:
                        print(f"[saguaro] restore points asked: {pts}", file=sys.stderr, flush=True)
                        sampling = {**(sampling or {}), "_restore": pts}

                def attempts(prompt, left):
                    """The engine's tokens.  When its numbers went non-finite (a NaN or an infinity in a route: the
                    engine's ERR says "non-finite") before the first token, the engine has dropped that conversation's
                    state and the request runs once more, its prompt read from token 0."""
                    for again in (False, True):
                        # (serve/loop_guard.py; a fresh one for a run again; leaves tool calls alone; the hesitation
                        # score - short prose lines again and again closing the thinking - behind
                        # SAGUARO_LOOP_GUARD_HESITATION, off by default (1.3.8's integration default), 1 turns it on)
                        guard = loop_guard.ToolSafeGuard(self.host_close[0] if self.host_think else self.think_end_id,
                                                         parser.state == "reasoning",
                                                         piece=self._guard_piece(),
                                                         hesitation=loop_guard.Hesitation()
                                                         if loop_guard.hesitation_on() else None) \
                            if guard_on else None
                        guards[:] = [guard] if guard is not None else []
                        sliced, got = self._sliced(prompt, left, sampling, cancel, emb, hold, stat, guard), 0
                        try:
                            for t in sliced:
                                got += t is not None
                                yield t
                            return
                        except ValueError as e:
                            if again or got or NONFINITE not in str(e):
                                raise
                            print(f"[saguaro] the engine's numbers went non-finite before the answer started ({e}): "
                                  "running the request again from token 0", flush=True)
                        finally:
                            sliced.close()
                def segments():
                    """attempts(), and after a blocked call (seg["next"]) the engine again on that prompt.  That prompt
                    also holds the server's own tokens (the call's result or KEEP_NOTE, a steer), which max_new - n
                    does not count: the context's room caps it too (with an unlimited max_new, prepare's room, the
                    engine rejected prompt + max_new + CTX_SLACK > context).  SEGMENT separates one call's tokens
                    from the next's: the thinking restarts' drain stops at it, and the token loop skips it."""
                    nonlocal sampling
                    first = True
                    while True:
                        if not first:
                            yield SEGMENT               # (a continuation begins: not a token, not a heartbeat)
                        first = False
                        room = self.engine.max_context - CTX_SLACK - len(seg["prompt"])
                        yield from attempts(seg["prompt"], max(1, min(max_new - n, room)))
                        if seg["next"] is None or cancel.is_set() or self.stopping:
                            return
                        seg["prompt"], seg["next"], seg["ids"] = seg["next"], None, []
                        # (its prompt holds the server's own turns: the QFN engine keeps no checkpoint inside the reply)
                        sampling = {**(sampling or {}), "_cont": True}

                def flush():
                    nonlocal sent_call, answered
                    for ev in pending:
                        sent_call = sent_call or ev.kind == "tool_call"
                        answered = answered or ev.kind != "reasoning"
                        yield "event", ev
                    pending.clear()

                def blocked_call():
                    """The key of the blocked call that alone ends what this engine call wrote, else None."""
                    calls = [ev for ev in pending if ev.kind == "tool_call"]
                    if sent_call or len(calls) != 1 or not calls[0].complete or \
                            any(ev.kind == "content" and ev.text.strip() for ev in pending):
                        return None
                    key = (calls[0].call.name, loop_guard.args_key(calls[0].call.arguments))
                    return key if key in blocked else None

                guard_on = self._loop_guard_on(sampling)
                gen = segments()
                answered = bool(pre_events)             # any answer (text or a call) went out yet
                said_note = False                       # (a stop that already explains itself: the loop guard's)
                for ev in pre_events:                   # a required call's opening (prepare put it in the prompt)
                    yield "event", ev
                try:
                    for t in gen:
                        if t is None:                   # heartbeat while the engine is quiet
                            last_print = self._progress(last_print, stat)
                            pr = getattr(self.engine, "progress", None)   # (read, total, reuse, ms), the PP parse
                            yield "ping", ({"total": pr[1], "cache": pr[2], "processed": pr[0],
                                            "time_ms": round(pr[3])} if pr and len(pr) >= 4 else None)
                            continue
                        if t is LOOP_STOP:              # the loop guard ended the answer (a loop that persisted)
                            finish = "stop"
                            if held:
                                was = parser.state
                                for ev in with_lp(parser.feed(held), was):
                                    answered = answered or ev.kind != "reasoning"
                                    yield "event", ev
                                held = ""
                            was = parser.state          # (the answer's last buffered log-probs go with its text)
                            for ev in with_lp(parser.release(), was):   # (Inkling's held note: the answer's text)
                                answered = answered or ev.kind != "reasoning"
                                yield "event", ev
                            if not answered:             # (a model with no end-of-thinking token, still thinking)
                                said_note = True
                                yield "event", Event("content", LOOP_STOP_NOTE)
                            break
                        if t is SEGMENT:                # a continuation's first token follows: not the model's
                            continue
                        n += 1
                        if my_first is None:
                            my_first = time.time()
                        raw_ids.append(t)
                        end_think = bool(in_think and t in (self.think_end_id, alt_end))
                        if end_think:
                            in_think = False
                            if think_budget > 0 and n == think_budget + 1:
                                print(f"[saguaro] thinking reached its budget ({think_budget} tokens"
                                      f"{f', {soft} + {think_budget - soft} without a sentence end' if soft else ''})"
                                      ": closed, answering", flush=True)
                            # #1286: GLM closed at its budget (the hard one, or at a sentence's end past the soft
                            # one) goes on with its working in the answer and closes it again itself - that second
                            # </think> ends the thinking (OutputParser.late_close).  GLM only (glm_effort); its close
                            # is a token here (token_only_end), fed to the parser as the tag below while armed
                            if think_budget > 0 and n > (soft if soft else think_budget) and late_close_on() \
                                    and getattr(self.template, "glm_effort", False):
                                parser.late_close = True
                        text, stopped = detok.push(t), False
                        if parser.call_marks and t in self.call_marks:   # (Qwen4's call tokens: their marks)
                            text = self.call_marks[t]
                        if t in (self.think_end_id, alt_end) and parser.token_only_end:
                            # the token's own text: the tag is no one's text.  Not only when it closes the reasoning
                            # (end_think): a model that closes twice - or the answer's continuation, a reasoning that
                            # was already closed (see the last restart) - would otherwise put the tag verbatim into
                            # the answer's text (measured: 46 turns of 11-23; an 8-char piece each).  The one
                            # exception: GLM's second close after a budget's (#1286, parser.late_close armed) - the
                            # parser takes the tag and drops it, ending the late thinking (and moves the text before
                            # it itself, so no THINK_CLOSED for it)
                            late = parser.late_close and not end_think and parser.state == "content"
                            text = THINK_END if late else ""
                            if reclose and thinking and not late and (end_think or parser.state == "content"):
                                yield THINK_CLOSED, n      # (run(): a second close moves the text between, #1392)
                        if t in self.stop_ids and parser.state == "reasoning" and not answered and not called \
                                and not pending:
                            # a marker inside the thinking is the model's own text - it quotes the server's own markers
                            # while it works on them - not the turn's end: skip its token and go on.  At the engine's own
                            # EOS token the engine ends there, though: then the server goes on from the quote with a note
                            # as the server's (the thinking continues; the answer's own markers still end the turn, the
                            # answer's)
                            if t not in self.eos_ids:
                                continue
                            if think_resume is None or think_restarts >= THINK_RESTARTS:
                                finish = "stop"
                                break
                            think_restarts += 1
                            last = think_restarts >= THINK_RESTARTS
                            print(f"[saguaro] thinking: an end-of-turn marker inside it is a quote - going on with the "
                                  f"{'answer' if last else 'thinking'} ({think_restarts}. of {THINK_RESTARTS})",
                                  flush=True)
                            ids_k, thinks = think_resume
                            if last:
                                # the restarts are spent, and asking the model to think on only made it plan again
                                # (measured: 565 more tokens of the same, then EOS).  Its thinking is done - it
                                # wrote the calls it means to make in it - so the reasoning is closed here, at the
                                # model's own end-of-thinking token put in the prompt, and the turn goes on from a
                                # thinking that is closed, not one that was cut
                                for ev in parser.close_reasoning():
                                    answered = answered or ev.kind != "reasoning"
                                    yield "event", ev
                                if reclose and thinks and parser.token_only_end:
                                    yield THINK_CLOSED, n  # (closed for the model: the same as its own close)
                                if thinks and self.think_end_id is not None:
                                    ids_k = [*ids_k, self.think_end_id]
                                thinks = False
                                # the engine restarts the thinking's budget at every call, and this continuation is the
                                # answer's: a budget firing here would swap a sampled token for the think-end one, whose
                                # text no one swallows now (a literal </think> in the answer).  The keep path strips
                                # the same keys for the same reason.
                                sampling = {k: v for k, v in (sampling or {}).items()
                                            if k not in ("_think_budget", "_think_soft", "_think_end", "_think_stops")}
                            steer = self.tok.encode(loop_guard.keep_steer(think_restarts)) if thinks else []
                            seg["next"] = list(seg["prompt"]) + seg["ids"] + ids_k + steer
                            # (reason_said stays: the restarts are one continuous thinking, and a call the model
                            # wrote in it is what the salvage at the end reads out)
                            parser, detok, held, said[:] = new_parser(thinks), Detokenizer(self.tok), "", []
                            in_think = thinks and bool(thinking) and self.think_end_id is not None
                            if last:
                                # this engine call's tail is the thinking's own (the continuation above re-reads
                                # it from its prompt): it is dropped - fed to the answer's parser, a stop token in
                                # it would end the turn before the continuation ever ran.  The drain stops at
                                # SEGMENT, so what follows is the continuation's own first token.
                                for t2 in gen:
                                    if t2 is SEGMENT:
                                        break
                            continue
                        # a marker the model wrote as its answer's text - quoted, in a code fence, a tool call's body - is
                        # not the turn's end (the stream's own parser has the same rule for calls)
                        quoted = t in self.stop_ids and t not in self.eos_ids and (
                            parser.call_opened or CALL_START in held + text or CALL_MARK in held + text or
                            parser.in_code_after(held + text))
                        if t in self.stop_ids and not quoted:
                            finish = "stop"
                            key = blocked_call() if blocked else None
                            if key is None and keep is not None and not called and kept < loop_guard.KEEP_MAX and \
                                    (not answered or loop_guard.stops_short("".join(said), keep[2])):
                                # it would end the turn in a conversation that repeats itself: with nothing at all,
                                # or with nothing new (talk about its loop, what it said before), it goes on - the
                                # note answered, never thought about: an answer that already went out keeps its
                                # reasoning closed (the continuation opens none: #640's thinking, retracted)
                                kept += 1
                                self._kept_going(kept, "".join(said))
                                tail = "".join(said)      # the join readable: the continuation starts a new
                                join = "\n\n"[len(tail) - len(tail.rstrip("\n")):] if tail.strip() else ""
                                ids_k, thinks, _ = keep
                                if answered and thinks and self.think_end_id is not None:
                                    ids_k, thinks = [*ids_k, self.think_end_id], False
                                    sampling = {k: v for k, v in (sampling or {}).items()
                                                if k not in ("_think_budget", "_think_soft", "_think_end", "_think_stops",
                                                             "_think_hard", "_think_marks", "_think_close",
                                                             "_think_head")}
                                steer = self.tok.encode(loop_guard.keep_steer(kept)) if thinks else []
                                seg["next"] = list(seg["prompt"]) + seg["ids"] + ids_k + steer
                                sampling = loop_guard.block_sampling(sampling, kept)
                                parser, detok, held, said[:], reason_said[:] = \
                                    new_parser(thinks), Detokenizer(self.tok), "", [], []
                                in_think = thinks and bool(thinking) and self.think_end_id is not None
                                continue
                            if key is None:
                                break
                            rep, suffix, thinks = blocked[key]
                            pending.clear()             # the call never goes out
                            called = False
                            tries[key] = tries.get(key, 0) + 1
                            self._tool_blocked(rep, tries[key])
                            # the server answers it: the call's result and a note in the prompt, and the model's next
                            # thinking starts a step away from it (never the end: it goes on until it does something
                            # else; from the 2nd time a little hotter)
                            steer = self.tok.encode(loop_guard.block_steer(rep, key[1], tries[key])) if thinks else []
                            seg["next"] = list(seg["prompt"]) + seg["ids"] + suffix + steer
                            sampling = loop_guard.block_sampling(sampling, tries[key])
                            parser, detok, held, said[:], reason_said[:] = new_parser(), Detokenizer(self.tok), "", [], []
                            in_think = bool(thinking) and self.think_end_id is not None
                            continue
                        seg["ids"].append(t)
                        if parser.state == "reasoning":
                            reasoning_tokens += 1
                        elif parser.holding:
                            note_tokens += 1
                        if n_top is not None:
                            e = logprob_entry(self.tok, t, n_top)
                            if e is not None:
                                lp_wait.append(e)
                        stops = (self.stop_texts + client_stops) if parser.state != "reasoning" else []
                        if quoted:
                            held = ""           # (its own token is a marker's whole text: not a marker's start)
                        elif stops:
                            held += text
                            hits = [(i, s) for s, i in ((s, held.find(s)) for s in stops) if i >= 0]
                            if hits:
                                cut, s = min(hits)
                                # a marker the model wrote as its text - quoted, in a code fence, a template's docs -
                                # is not the marker: an answer about this very server's markers would end the turn there
                                # (the stream's own parser has the same rule).  The scan keeps the text
                                # and looks for a real one, on the next piece.  A client's own stop string stops
                                # wherever it is, as the API says (a closing fence, a newline in code).
                                if s not in client_stops and (parser.in_code_after(held[:cut]) or parser.call_opened
                                                              or CALL_START in held[:cut] or CALL_MARK in held[:cut]):
                                    text, held, stopped = held, "", False
                                else:
                                    text, held, stopped = held[:cut], "", True
                                if not text:
                                    lp_wait.clear()   # (the marker's own tokens: no text of the answer)
                                matched = s if s in client_stops and s not in self.stop_texts else None
                            else:               # keep back the longest tail that could still grow into a marker
                                k = max((j for s in stops for j in range(1, len(s))
                                         if held.endswith(s[:j])), default=0)
                                text, held = held[:len(held) - k], held[len(held) - k:]
                        was = parser.state
                        evs = with_lp(parser.close_reasoning() if end_think and parser.token_only_end
                                      else parser.feed(text), was)
                        self._say_malformed(parser)
                        if note_tokens and not parser.holding:   # (the note went out: as the reasoning, or not)
                            reasoning_tokens += note_tokens if parser.noted else 0
                            note_tokens = 0
                        self._note(n, evs, stat)
                        last_print = self._progress(last_print, stat)
                        for ev in evs:
                            if ev.kind == "content" and join is not None:
                                # the continuation after a keep: in the client's text it starts a new paragraph (its
                                # own leading line breaks go, the break stands - once, before its first words)
                                t = ev.text.lstrip("\n")
                                if not t:
                                    continue
                                if join:
                                    yield "event", Event("content", join)
                                join = None
                                if t != ev.text:
                                    ev = dataclasses.replace(ev, text=t)
                            if ev.kind == "content":
                                said.append(ev.text)
                            elif ev.kind == "reasoning":
                                reason_said.append(ev.text)
                            elif ev.kind == "late_close":   # (#1286: the answer's text so far was thinking)
                                reason_said += said
                                said.clear()
                            elif ev.kind == "tool_call":
                                called = True
                            if blocked and (pending or ev.kind.startswith("tool")):
                                pending.append(ev)      # (a call: held back until the answer ends)
                            else:
                                answered = answered or ev.kind != "reasoning"
                                yield "event", ev
                            if single_tool and ev.kind == "tool_call" and ev.complete:
                                stopped = True
                                break
                        if stopped:
                            finish = "stop"
                            break
                    yield from flush()
                    if held:                    # the run ended on what only looked like a marker's start
                        was = parser.state
                        for ev in with_lp(parser.feed(held), was):
                            yield "event", ev
                        held = ""
                    was = parser.state          # (Inkling's held note at the answer's end: its text, as before)
                    for ev in with_lp(parser.release(), was):
                        answered = answered or ev.kind != "reasoning"
                        yield "event", ev
                    if finish == "stop" and not answered and not said_note and (reason_said or think_restarts):
                        # DeepSeek writes the call it means to make in its thinking and can end the turn there: the
                        # reasoning holds a whole <tool_call>, the answer holds nothing, and an agent client sees a
                        # turn that did nothing.  A call is read out of what the model wrote there - a fresh parser,
                        # so nothing goes out twice (this runs only when the turn emitted neither text nor a call;
                        # reason_said / think_restarts gate it to a thinking that truly happened, so a client's stop
                        # sequence on an empty answer keeps its old meaning: an empty answer, not this note)
                        salvaged = False
                        thought = "".join(reason_said)
                        if not called and thought.rstrip().endswith(CALL_END) \
                                and not (self.call_marks and THINK_END in thought):
                            # only a call the reasoning ENDS with: one it wrote and then went on reasoning past is a
                            # draft it thought better of (or a quoted example of this server's own syntax), not a call
                            # it meant to make - and never one the loop guard just blocked (blocked's own key).
                            # (#8073: on a mark-reading engine (Qwen4) a written end marker in the reasoning means the
                            #  parser has already read a call written directly after it during streaming - `called`
                            #  would be set - so a trailing call it did NOT read is one after prose between the marker
                            #  and the call: a draft or a quote that stays the model's text, not a call to read out.)
                            last = None
                            for ev in new_parser(False, marks=False).feed(thought):   # (the reasoning's text: tags)
                                if ev.kind == "tool_call":
                                    last = ev
                            if last is not None and (not blocked or (last.call.name, loop_guard.args_key(last.call.arguments)) not in blocked):
                                called, answered, salvaged = True, True, True
                                yield "event", last
                        if not salvaged:
                            if CALL_START in thought:
                                print(f"[saguaro] a tool call written in the thinking was not read out of it"
                                      f"{' (blocked)' if blocked else ''}: the turn ends with the note", flush=True)
                            # never end empty: an agent client retries an empty turn (the loop guard says its own line)
                            yield "event", Event("content", THINK_STOP_NOTE)
                    # The engine's own word on how this answer ended (its DONE, or the batch slot's BDONE): when the
                    # token-level checks above never set finish - it is still the opening "length" - the engine's
                    # finish wins, so an answer the engine ended on its stop/EOS is recorded "stop" and not "length"
                    # (the Monitor's "Max tokens" while the engine logged "(stop, cancel=False)").  A batch slot's
                    # answer can end this way: the slot's last token is one none of those checks reads as the turn's
                    # end.  Only this request's own DONE counts - engine.last is still engine_last0 when none of its
                    # calls reported one, as after a death, an error or a disconnect.
                    eng_last = getattr(self.engine, "last", None)
                    if finish == "length" and eng_last is not engine_last0 \
                            and isinstance(eng_last, dict) and eng_last.get("finish") == "stop":
                        finish = "stop"
                    if finish == "length" and eng_last is not engine_last0 and isinstance(eng_last, dict) \
                            and eng_last.get("memory_end") and not cancel.is_set():
                        print(f"[saguaro] {eng_last['memory_end']}", flush=True)
                        yield "event", Event("content", ("\n\n" if answered else "") + eng_last["memory_end"])
                    if cancel.is_set():
                        finish = "cancel"
                except EngineDied as e:
                    finish = "error"
                    if isinstance(e, EngineStopped) or self.stop_why:   # (the server ended it: no crash words)
                        print(f"[saguaro] a request ended: {self.stop_why or e}", flush=True)
                        if isinstance(e, EngineStopped):
                            raise
                        raise EngineStopped(f"stopped: {self.stop_why}") from e
                    note = self.engine.death_note() if hasattr(self.engine, "death_note") else ""
                    if hasattr(self.engine, "copies_view"):   # (serve/host_copies.py: which one, its log, who goes on)
                        print(f"[saguaro] {e}. {note}", flush=True)
                    else:
                        print(f"[saguaro] {e}. {note} The next request starts the engine again."
                              f"{' Its log: ' + self.engine.log_path if getattr(self.engine, 'log_path', None) else ''}",
                              flush=True)
                    raise
                except ValueError as e:                 # the engine's ERR line (it may have ended after it)
                    if NONFINITE in str(e) and n > 0:
                        # an answer already under way: it ends here (what was sent stands), and the engine has
                        # dropped the conversation's state, so the next turn reads it from token 0
                        finish = "error"                  # (#827: not "length" - the raise says an error ended it,
                        #                                  and the finally's history row and /metrics follow this)
                        print(f"[saguaro] the engine's numbers went non-finite after {n} tokens ({e}): the answer was "
                              "cut there (not the token limit)", flush=True)
                        yield from flush()
                        if held:
                            was = parser.state
                            for ev in with_lp(parser.feed(held), was):
                                yield "event", ev
                            held = ""

                        was = parser.state
                        for ev in with_lp(parser.release(), was):   # (what was written stands: Inkling's note too)
                            yield "event", ev
                        raise EngineFault(f"the engine's numbers went non-finite after {n} tokens ({e}); the answer "
                                          "was cut there (not the token limit)") from e
                    else:
                        finish = "error"
                        if self.stopping:                 # (PLAN-shutdown-inflight: the server's own stop ended this
                            #  request - its engine pipe closed under it, or the engine's last word came with the
                            #  STOP/QUIT: an end the server chose, said as one, never a 400 carrying the text)
                            print(f"[saguaro] a request ended: {self.stop_why or 'the server is shutting down'}"
                                  f" (the engine's last word: {e})", flush=True)
                            raise EngineStopped(f"stopped: {self.stop_why or 'the server is shutting down'}") from e
                        print(f"[saguaro] the engine reported an error: {e}", flush=True)
                        if getattr(e, "body", None):                    # (a malformed tool call: the whole of it, #613)
                            print(f"[saguaro] the malformed tool call, whole ({len(e.body)} characters): {e.body!r}", flush=True)
                        raise
                finally:
                    gen.close()                         # STOP+drain to THIS request's DONE while still holding the
                    #                                     fifo, so a stop-token break can't leave the shared engine
                    #                                     queue mid-drain for the next request to read as its own DONE
        except GeneratorExit:                           # the client disconnected mid-stream
            finish = "disconnect"
            raise
        except Exception as e:                          # (only noted for the turn record; it propagates unchanged)
            turn_err = f"{type(e).__name__}: {e}"
            raise
        finally:
            if emb:
                Path(emb).unlink(missing_ok=True)
            book = None                                 # (the savings' count: add() below queues it for the ledger's
                                                         #  writer thread - a slow disk never waits on this request)
            with self.status_lock:
                stat.at_engine = False
                self.waiting.discard(stat)
                self.current_requests.discard(stat)
                if stat in self.running:
                    self.running.discard(stat)
                    self.ended.appendleft({**stat.view(time.time()), "finish": finish, "time": time.time()})
                self._wall_tick()                       # (its read/write ends here: a clock may close with it)
                self._read_close(stat)                  # (its read's interval too: counted, spread over its span)
                if counted:
                    # only this request's DONE counts: same object means no DONE arrived (death, error, disconnect)
                    last = dict(getattr(self.engine, "last", {}) or {}) \
                        if getattr(self.engine, "last", None) is not engine_last0 else {}
                    started = my_started
                    loaded = str((getattr(self.engine, "info", {}) or {}).get("cvec", 0)) not in ("0", "", "None")
                    hit_rate = round(last["hits"] / last["lookups"], 3) if last.get("lookups") else None
                    eng_read = getattr(stat, "read_engine", None)
                    if eng_read and eng_read[1] > 0:
                        # the engine's OWN figures for this read (PLAN-qfn-per-request-read-stats: RDONE / BRA -
                        # new_read over read_ms, the time its read actually ran): no guessing from prompt minus
                        # reused, no wall span that mixes queueing and holds into the read.  The live window
                        # already closed on these counts when the read ended; nothing to top up here.
                        read_n = eng_read[0]
                        pf_s = round(read_n / (eng_read[1] / 1000.0), 1) if read_n else None
                    else:
                        read_n = max(0, len(ids) - (last.get("reused") or 0))
                        # the REAL read rate: the new tokens over the wall time from the engine taking the request to its
                        # first token (restores, queueing in the engine and pauses for other chats included) - one count
                        pf_s = round(read_n / (stat.first_token - stat.engine_t0), 1) \
                            if read_n and stat.engine_t0 and stat.first_token and stat.first_token > stat.engine_t0 else None
                        self._read_exact(stat, read_n)      # (status_lock held: the live window's record, the exact count)
                        # the wall clock of its read (first read step to first token): the engine's prompt_ms leaves out
                        # the time its read paused for other chats, so its rate can be 2-3x the real one - never shown above it
                        wall_pf = round(read_n / (stat.first_token - stat.read_t0), 1) \
                            if read_n and stat.read_t0 and stat.first_token and stat.first_token > stat.read_t0 else None
                        if wall_pf is not None and (pf_s is None or wall_pf < pf_s):
                            pf_s = wall_pf
                    row = {
                        "projection": (sampling or {}).get("experimental_speed_projection") is not False
                        if loaded else None,
                        "time": started, "duration_s": round(time.time() - started, 1), "finish": finish,
                        "api": (sampling or {}).get("_api"),
                        "prefill_tok_s": pf_s, "prefill_shared": bool(stat.read_shared),
                        "prompt_tokens": len(ids), "reused": last.get("reused"), "output_tokens": n,
                        "engine_generated": last.get("generated"),
                        "prompt_ms": last.get("prompt_ms"), "decode_ms": last.get("decode_ms"),
                        "decode_tok_s": round(last["generated"] / (last["decode_ms"] / 1000), 1)
                        if n and last.get("generated") and last.get("decode_ms") else None,
                        "hit_rate": hit_rate,
                        # the drafts offered and kept (the engine's DONE line; None: it reported none)
                        "drafts_offered": last.get("drafts_offered"), "drafts_accepted": last.get("drafts_accepted"),
                        "spec_off": stat.spec_off,
                        "priority": stat.priority,      # (R122: the level it queued and answered at)
                        "key": stat.key_name,           # (1.2.5: the key that asked, by name - never the key)
                        "turbo": dict(stat.turbo) if stat.turbo else None,
                        "loop_guard": guards[0].summary() if guards and guards[0].events else None}
                    self.history.append(row)
                    self._turn_record(stat, ids, n, finish, turn_err, last, read_n, eng_read, time.time())
                    t = self.totals
                    # (PLAN-f8: no peak is recorded here - the peaks are the highest per-second samples seen,
                    #  recorded by _sample_rates while the request runs)
                    t["requests"] += 1
                    t["prompt_tokens"] += len(ids)
                    t["reused"] += last.get("reused") or 0
                    t["output_tokens"] += n
                    book = (len(ids), last.get("reused") or 0, n)
                    t["prompt_ms"] += last.get("prompt_ms") or 0.0
                    t["decode_ms"] += last.get("decode_ms") or 0.0
                    # P5 item 8 (SCHED-7): this request's expert hits / misses / bytes into the per-rank ledger.
                    # P5 item 4 gives every request its rank (stat.rank, from the request's "_rank": the body's
                    # "rank" / the X-Saguaro-Rank header under the principal's ceiling), so each counts under its
                    # own rank; a caller that never went through check_request leaves it None = the default 5.
                    self.expert_counters.record_request(last, rank=getattr(stat, "rank", None))
                    # P4 step 4: the same figures by queue level - the request's effective level (request_priority
                    # carries a "glm:high" model id too), its decode ms and read tokens over the read's own time, and
                    # its queue wait (from the request's start to the engine taking it).
                    _p_read_ms = eng_read[1] if eng_read and eng_read[1] > 0 else (last.get("prompt_ms") or 0.0)
                    _p_wait = queue_wait_ms(stat)     # (F1: the FIFO's entry-to-take span; engine_t0 is the read
                    #  leg's clock - re-based on every resumed leg - and my_started is already the take)
                    self._note_prio(request_priority(sampling), n, last.get("decode_ms"), read_n,
                                    _p_read_ms, _p_wait)
                    fresh = getattr(self.engine, "last", None)
                    if fresh is not None and fresh is not before:      # the engine's clock for THIS request
                        timings = request_timings(len(ids), n, last)
                        if timings is not None and stat.shared():
                            timings["shared"] = stat.shared()
                        self.last_timings = dict(timings, at=int(time.time())) if timings else None
                    self.last_request_at = time.time()
                    now = time.time()
                    el = now - my_started
                    ft = my_first
                    # the engine's decode clock when there is one (the Monitor's row); else the tokens after the first
                    # over the time since it - `n / span` read a one-token answer as thousands of tok/s
                    rate = last["generated"] / (last["decode_ms"] / 1000) if n and last.get("generated") and \
                        last.get("decode_ms") else (n - 1) / (now - ft) if ft and n > 1 and now > ft else 0.0
                    hit_msg = f", expert cache {hit_rate*100:.1f}% hit" if hit_rate is not None else ""
                    # P4-wire (F3): the prio= tag is behind SAGUARO_PRIORITY_READS - off, the done: line is exactly
                    # the base's (no tag), so the OFF path is byte-identical; one print either way (the line's
                    # stdout interleaving is unchanged).
                    _p_suffix = f" prio={PRIORITY_NAMES[request_priority(sampling)]}" if priority_reads_on() else ""
                    print(f"[saguaro] done: {n} tokens in {el:.0f} s ({rate:.1f} tok/s) "
                          f"({finish}, cancel={cancel.is_set()}){hit_msg}{_p_suffix}", flush=True)
                    if priority_reads_on() and now - self._prio_log_t >= 30.0:   # (P4: the tally split by priority,
                        print(f"[saguaro] {prio_log(self.prio_stats)}", flush=True)   #  at most one line per 30 s)
                        self._prio_log_t = now
                    if os.environ.get("SAGUARO_DEBUG") and raw_ids:
                        print(f"[saguaro] raw: {self.tok.decode(raw_ids)!r}", flush=True)
                    if stat.conv is not None:
                        self._conv_idle(stat.conv, stat, ids, conv_tail, len(ids), n, last.get("reused") or 0,
                                        pf_s, row["decode_tok_s"])  # (its row waits idle with this turn's figures,
                                        #  its prompt recorded as the key the next turn continues)
                elif stat.conv is not None and stat.conv.stat is stat:
                    stat.conv.stat, stat.conv.last_active = None, time.time()   # (it died: free the row, keep its turns)
                if not counted and turn_err is not None:   # (an error before the engine took it: a record too)
                    self._turn_record(stat, ids, 0, "error", turn_err, {}, None, None, time.time())
                if queued:                              # never started (a cancel, an error while waiting): not waiting now
                    self.status["queued"] -= 1
                if hold[1]:
                    hold[1] = False
                    self.active -= 1
                self.status["busy"] = self.active > 0
            if book is not None and self.savings is not None:
                self.savings.add(*book)     # (queued for the ledger's writer thread, PLAN-disk-stall-writes: the
                                            #  "done" event below goes out without waiting on the count's file)
        was = parser.state
        for ev in with_lp(parser.finish(), was):
            yield "event", ev
        self._say_malformed(parser)
        self._say_repaired(parser)
        yield "done", {"finish": finish, "completion_tokens": n, "reasoning_tokens": reasoning_tokens,
                       "reused": (timings or {}).get("cache_n", 0),
                       "timings": timings, "stop_sequence": matched if finish == "stop" else None}


def own_prompt_figures(last: dict, n_prompt: int) -> dict:
    """A request's figures when its last engine call went on from what it had written (after the loop guard or a fair
    slice): that call's prompt was the request's prompt plus the tokens kept, all of them in the conversation cache,
    so its prompt_tokens and reused count those too - a guarded answer reported 5,919 cached tokens of a 246-token
    prompt.  The request's own: its prompt, and what the cache held of it (the call's reused less the kept tokens)."""
    extra = int(last.get("prompt_tokens") or 0) - n_prompt
    reused = max(0, min(n_prompt, int(last.get("reused") or 0) - max(0, extra)))
    return dict(last, prompt_tokens=n_prompt, reused=reused)


def request_timings(prompt_tokens: int, generated: int, last: dict) -> dict | None:
    """One request's `timings` in llama.cpp's names (what its clients show as speed), from the engine's own clock
    (StrataEngine.last): prompt_n is what was read, cache_n what the conversation cache already held.  None when the
    engine keeps no clock (MockEngine)."""
    if last.get("prompt_ms") is None:
        return None
    # what the cache held is a PART of this prompt: the Mac's Inkling engine answered its first request with
    # reused=86 for a prompt of 25, and clients read a usage with cached_tokens > prompt_tokens as a bug - clamp
    # the count here, so usage, timings and /v1/status all carry the same clamped figure
    cache_n = min(max(0, int(last.get("reused") or 0)), prompt_tokens)
    prompt_n, prompt_ms, decode_ms = max(0, prompt_tokens - cache_n), float(last["prompt_ms"]), float(last.get("decode_ms") or 0)
    decoded = int(last.get("generated") or generated)          # the engine's count gives its rate, as /metrics does
    return {"cache_n": cache_n, "prompt_n": prompt_n, "prompt_ms": round(prompt_ms, 1),
            "prompt_per_token_ms": round(prompt_ms / prompt_n, 3) if prompt_n else None,
            "prompt_per_second": round(prompt_n / (prompt_ms / 1000), 1) if prompt_n and prompt_ms > 0 else None,
            "predicted_n": generated, "predicted_ms": round(decode_ms, 1),
            "predicted_per_token_ms": round(decode_ms / decoded, 3) if decoded else None,
            "predicted_per_second": round(decoded / (decode_ms / 1000), 1) if decoded and decode_ms > 0 else None,
            # the speculative drafts, as llama.cpp names them (from PR #83, @mikicvi): only when the engine reported them
            **({"draft_n": int(last["drafts_offered"]), "draft_n_accepted": int(last["drafts_accepted"])}
               if last.get("drafts_offered") is not None else {})}


def _debug_req(api, req, messages, tools, max_new, thinking, prompt_tokens):
    """One compact line per request while diagnosing blank/empty turns. Set SAGUARO_DEBUG=1 to enable."""
    if not os.environ.get("SAGUARO_DEBUG"):
        return
    last = messages[-1] if messages else {}
    body = last.get("content")
    if isinstance(body, list):
        body = " ".join(p.get("text", "") for p in body if isinstance(p, dict))
    preview = (str(body or "")[:80]).replace("\n", " ")
    print(f"[saguaro] req {api}: msgs={len(messages)} tools={len(tools or [])} "
          f"max_tokens_raw={req.get('max_tokens')!r}/{req.get('max_completion_tokens')!r} "
          f"max_new={max_new} thinking={thinking} stream={bool(req.get('stream'))} "
          f"prompt_tokens={prompt_tokens} last={last.get('role')!r}:{preview!r}", flush=True)


# ------------------------------------------------------------------------------------------------ MCP tool loop
def run_with_mcp(svc: Service, hub, messages, tools, kw, ids, thinking, max_new, max_req, sampling, cancel,
                 mcp_names):
    """Service.run with the MCP tools executed here: the model writes a call to an MCP tool, the server runs it, adds
    the call and its result to the conversation and lets the model continue - up to `max_rounds` times.  Yields what
    Service.run yields (text, thinking, the request's own tool calls) plus ("mcp", {...}) for the tool activity, and
    one ("done", ...) at the very end with the output tokens of every round.

    `mcp_names`: the MCP tools this request offered; any other call is one of the request's own tools and ends the
    turn as always (the client answers it).  MCP calls written in the same answer are then not run (their results
    could not reach the model before the client's).

    A name that is neither (GitHub #39: `replace_in_file` for `workstation__replace_in_file`) is the one MCP tool it
    can mean; with none or several, the call's result is an error that names the right ones."""
    max_rounds = int(hub.settings["max_rounds"])
    own_names = {t.get("name") for t in tools or []} - set(mcp_names)
    unknown = {}                                         # call id -> the tools an unusable name could mean
    # the parser reads a short name's arguments by that tool's own schema: a text "42" stays a text
    offered = {t.get("name"): t for t in tools or []}
    short = {n: hub.short_name(n, mcp_names) for n in hub.own_names(mcp_names) - set(offered)}
    parse_tools = (tools or []) + [{**offered[m[0]], "name": n} for n, m in short.items() if len(m) == 1] or None

    def mcp_call(call):
        """The call as the MCP loop runs it, or None: one of the request's own."""
        if call is None or call.name in mcp_names:
            return call
        if call.name in own_names or call.namespace is not None:
            return None
        matches = hub.short_name(call.name, mcp_names)
        if len(matches) != 1:
            unknown[call.id] = matches
            return call
        return dataclasses.replace(call, name=matches[0])

    total, rounds, done = 0, 0, None
    messages = list(messages)
    while True:
        text, reasoning, calls, own_calls, cut = [], [], [], 0, False
        with contextlib.closing(svc.run(ids, thinking, parse_tools, max_new, sampling, cancel)) as _inner:
            # (closed on any exit: Python 3.12 ran the inner STOP + drain only when the outer one was freed)
            for kind, x in _inner:
                if kind == "done":
                    done = x
                    continue
                if kind == "event":
                    ev: Event = x
                    call = mcp_call(ev.call)
                    if call is not None:
                        if ev.kind == "tool_start":          # the model has started writing a call: say so at once
                            yield "mcp", {"event": "start", "id": call.id, "name": call.name}
                        elif ev.kind == "tool_call":
                            calls.append(call)
                            cut = cut or not ev.complete     # the output limit cut this call off: the parser says so
                        continue                             # its argument pieces are not streamed to the client
                    if ev.kind == "tool_call":
                        own_calls += 1
                    elif ev.kind == "content":
                        text.append(ev.text)
                    elif ev.kind == "reasoning":
                        reasoning.append(ev.text)
                yield kind, x
        total += done["completion_tokens"]
        # a whole answer's calls run at "stop" as always; at "length" (the output limit fell right after them) they
        # run too when the parser closed every one of them - a call the limit cut off (cut) means neither runs
        run_them = (calls and not own_calls and not cancel.is_set()
                    and (done["finish"] == "stop" or (done["finish"] == "length" and not cut)))
        if run_them and rounds >= max_rounds:
            yield "mcp", {"event": "limit", "max_rounds": max_rounds}
            run_them = False
        if not run_them:
            for c in calls:                              # announced, never run: close them in the client's view
                yield "mcp", {"event": "result", "id": c.id, "ok": False, "skipped": True, "text": "not run",
                              "chars": 0, "truncated": False, "ms": 0}
            break
        rounds += 1
        results = []
        for c in calls:
            s, tool = hub.routes().get(c.name, (None, c.name))
            yield "mcp", {"event": "call", "id": c.id, "name": c.name, "server": s.name if s else None,
                          "tool": tool, "arguments": c.arguments, "round": rounds}
            # The call runs on a thread while this generator keeps yielding heartbeats: they reach the client as
            # keep-alives, which is how a client that went away (the web app's Stop) is noticed during a slow tool.
            box = {}

            def work(c=c, box=box):
                try:
                    box["r"] = (hub.unknown_tool(c.name, unknown[c.id], mcp_names) if c.id in unknown
                                else hub.call(c.name, c.arguments, cancel))
                except McpCancelled:
                    box["cancelled"] = True
            worker = threading.Thread(target=work, daemon=True)
            worker.start()
            try:
                while worker.is_alive():
                    worker.join(1.0)
                    if worker.is_alive():
                        yield "ping", None
            except GeneratorExit:
                cancel.set()                             # the client is gone: stop the tool too
                raise
            if "r" not in box:
                break
            r = box["r"]
            print(f"[saguaro] tool {c.name}: {'ok' if r['ok'] else 'error'}, {r['chars']:,} characters in "
                  f"{r['ms'] / 1000:.1f} s{' (truncated for the model)' if r['truncated'] else ''}", flush=True)
            results.append(r["text"])
            yield "mcp", {"event": "result", "id": c.id, **{k: r[k] for k in ("ok", "text", "chars", "truncated", "ms")}}
        if cancel.is_set() or len(results) < len(calls):
            done = {**done, "finish": "cancel"}
            break
        deepseek = getattr(svc.template, "deepseek", False)
        messages.append({"role": "assistant", "content": "".join(text) if deepseek else "".join(text).strip(),
                         **({"reasoning_content": "".join(reasoning) if deepseek else "".join(reasoning).strip()}
                            if reasoning else {}),
                         "tool_calls": [{"id": c.id, "function": {"name": c.name, "arguments": c.arguments}}
                                        for c in calls]})
        messages += [{"role": "tool", "tool_call_id": c.id, "content": r} for c, r in zip(calls, results)]
        # a required tool call applies to the first answer only: after the tools ran, the model answers freely
        kw = {k: v for k, v in kw.items() if k not in ("_force_tool", "_prefill", "_blocked")}
        sampling = {k: v for k, v in (sampling or {}).items() if k != "_prefill"}
        # (glimmer-video-bounds-144 item 1: the round's preparation takes the request's cancel - a client
        #  that left during the tools' run stops a picture or video decode of the next round too)
        ids, thinking, max_new = svc.prepare(messages, tools, kw, max_req, cancel=cancel,
                                             guard=svc._loop_guard_on(sampling))
        sampling["_blocked"] = kw.get("_blocked")
        sampling["_think_resume"] = kw.get("_think_resume")
        if kw.get("_gen_tail"):                            # (PLAN-port-conv-reuse: every round re-renders - the
            sampling["_gen_tail"] = kw["_gen_tail"]        #  reply's opening and the turn's messages are this
        if kw.get("_turn") is not None:                    #  round's, not the first one's: the engine must
            sampling["_turn"] = kw["_turn"]                #  remember each round's own turn, not round 1's)
        if kw.get("_img_keys"):                            # (host-pictures-141 step 4) the pictures' keys -
            sampling["strata_img_keys"] = kw["_img_keys"]  #  the conversation's identity (QFN #2228's seam)
    yield "done", {**done, "completion_tokens": total, "prompt_tokens": len(ids)}


# ------------------------------------------------------------------------------------------------ OpenAI
def json_from_text(text: str) -> str:
    """The JSON in an answer that was asked for JSON: the answer itself when it parses, else the inside of its first
    code fence, else the first object or array in it; the text as it was when none parses."""
    s = text.strip()
    candidates = [s]
    fence = re.search(r"```(?:json)?\s*\n(.*?)```", s, re.S)
    if fence:
        candidates.append(fence.group(1).strip())
    for c in candidates:
        try:
            json.loads(c)
            return c
        except ValueError:
            pass
    dec = json.JSONDecoder()
    for m in re.finditer(r"[\[{]", s):
        try:
            _, end = dec.raw_decode(s, m.start())
            return s[m.start():end]
        except ValueError:
            continue
    return text


def turbo_label(req) -> dict | None:
    """What a reply made in Turbo carries beside OpenAI's fields (PLAN-p6-turbo item 3; SPEC DET-6): serve/
    turbo_live.py's turbo_label - the level, in words and as the features bent.  None for an exact reply."""
    return turbo_live.turbo_label(req)


def openai_chunks(svc: Service, req: dict, ids, thinking, tools, max_new, cancel, run=None):
    """The chat-completion stream, with one thing beside OpenAI's fields (W3): `strata_conv` - the id of the
    Conversation this turn rides on - on the first chunk that knows it, and only for the web app's own chats
    (`"_api" == "web"`, which its `strata_resume` marks it with), so every API client's stream is byte for byte
    what it was, as with `strata_mcp`.  The page keeps that id with the chat: the header's priority control is
    keyed by it, and the row's level comes back from /metrics.  Closing this closes its run with it (the 3.12
    shape P124c's audit asked for).

    PLAN-p6-turbo item 3: a reply made in Turbo also carries `saguaro_turbo` - the level and the features bent -
    on its first chunk, for every client (an exact reply carries neither and is unchanged)."""
    body = _openai_chunks(svc, req, ids, thinking, tools, max_new, cancel, run=run)
    mine = isinstance(req, dict) and req.get("_api") == "web"
    told, conv_told = False, False
    label = turbo_label(req)
    try:
        for c in body:
            if c is not None:
                if label and not told:
                    c["saguaro_turbo"] = label
                    told = True
                if mine and not conv_told and req.get("_conv_id") is not None:
                    c["strata_conv"] = req["_conv_id"]   # (Service.run stamps it as the conversation opens)
                    conv_told = True
            yield c
    finally:
        body.close()


def _openai_chunks(svc: Service, req: dict, ids, thinking, tools, max_new, cancel, run=None):
    """`run`: the events to send instead of Service.run's (run_with_mcp); its ("mcp", {...}) items become chunks with
    an empty delta and a `strata_mcp` field, which only the web app reads."""
    cid, created = "chatcmpl-" + uuid.uuid4().hex[:24], int(time.time())
    if isinstance(req, dict):
        req["_cid"] = cid                                # (its Monitor row carries it: the web app finds its own chat)

    def chunk(delta, finish=None):
        return {"id": cid, "object": "chat.completion.chunk", "created": created, "model": svc.model,
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}

    yield chunk({"role": "assistant", "content": ""})
    calls = 0
    streamed = {}                                  # tool call id -> index, for calls sent piece by piece
    # response_format json_object / json_schema: the answer is held and its JSON sent alone at the end (Strata #762)
    rf = req.get("response_format")
    json_mode = isinstance(rf, dict) and rf.get("type") in ("json_object", "json_schema")
    held, held_lp = [], []
    # logprobs (a request that asks): a text chunk's choice carries its tokens' entries - OpenAI's `content` for the
    # answer, and `reasoning_content` (as the delta's field of that name) for the reasoning
    want_lp = logprobs_asked(req) is not None

    def text_chunk(delta, entries, key="content"):
        c = chunk(delta)
        if want_lp:
            lp = {"content": [], "refusal": None}
            lp[key] = list(entries or [])
            c["choices"][0]["logprobs"] = lp
        return c

    with contextlib.closing(run if run is not None else svc.run(ids, thinking, tools, max_new, req, cancel)) as _inner:
        # (closed on any exit: Python 3.12 ran the inner STOP + drain only when the outer one was freed)
        for kind, x in _inner:
            # ^ kind "ping": x carries the prompt's progress (total, cache, processed, time_ms) while the engine reads,
            #   or None while this request just waits (queued again, an MCP round's engine work)
            if kind == "ping":
                if req.get("return_progress") and req.get("stream") and isinstance(x, dict):
                    c = chunk({})
                    c["prompt_progress"] = x          # llama.cpp's field: the prompt read's progress, for a client's bar
                    yield c
                else:
                    yield None
            elif kind == "mcp":
                c = chunk({})
                c["strata_mcp"] = x
                yield c
            elif kind == "wait":
                # MEM-9 / D-038: the request waits (the card another program holds): the heartbeat is an empty
                # chunk carrying the reason - the stream stays alive, and the client can see what it waits for
                c = chunk({})
                c["strata_wait"] = x
                yield c
            elif kind == "event":
                ev: Event = x
                if ev.kind == "reasoning" and ev.text:
                    yield text_chunk({"reasoning_content": ev.text}, ev.logprobs, "reasoning_content")
                elif ev.kind == "content" and ev.text:
                    if json_mode:
                        held.append(ev.text)
                        held_lp += ev.logprobs or []
                        continue
                    yield text_chunk({"content": ev.text}, ev.logprobs)
                elif ev.kind == "late_close":
                    # #1286: the text so far was the thinking, closed late by the model itself.  Held JSON-mode text
                    # goes out as reasoning; a whole reply (openai_collect) moves what it has; a stream already sent it
                    if json_mode and held:
                        yield text_chunk({"reasoning_content": "".join(held)}, held_lp, "reasoning_content")
                        held.clear()
                        held_lp = []
                    elif not req.get("stream"):
                        c = chunk({})
                        c["saguaro_late_close"] = True
                        yield c
                elif ev.kind == "tool_start":
                    streamed[ev.call.id] = calls
                    calls += 1
                    yield chunk({"tool_calls": [{"index": streamed[ev.call.id], **ev.call.to_openai(arguments="")}]})
                elif ev.kind == "tool_args":
                    yield chunk({"tool_calls": [{"index": streamed[ev.call.id], "function": {"arguments": ev.text}}]})
                elif ev.kind == "tool_call" and ev.call.id in streamed:
                    continue
                elif ev.kind == "tool_call":
                    yield chunk({"tool_calls": [{"index": calls, **ev.call.to_openai()}]})
                    calls += 1
            else:
                if held:
                    yield text_chunk({"content": json_from_text("".join(held))}, held_lp)
                finish = "tool_calls" if calls and x["finish"] == "stop" else {"cancel": "stop"}.get(x["finish"], x["finish"])
                last = chunk({}, finish)
                pt = x.get("prompt_tokens", len(ids))     # after MCP rounds: the last round's prompt
                last["usage"] = {"prompt_tokens": pt, "completion_tokens": x["completion_tokens"],
                                 "total_tokens": pt + x["completion_tokens"],
                                 # the part of the prompt the conversation cache already held (OpenAI's field)
                                 "prompt_tokens_details": {"cached_tokens": x.get("reused") or 0}}
                if x.get("timings"):
                    last["timings"] = x["timings"]          # llama.cpp's field: the speed its clients show
                yield last


def carry_embeddings(local, path, chunks):
    """`Service.embeddings` is thread-local (the request thread prepares the prompt and sets the image embeddings
    file).  A strata_resume answer runs its chunks on the job thread, which would see no file: the image's place
    in the prompt then went to the engine as plain pad tokens and the model answered about a black / blank picture."""
    local.path = path                                  # runs on the thread that first pulls from the generator
    yield from chunks


def watch_client(handler, cancel: threading.Event, every: float = 0.5) -> None:
    """A request's client watched on its own thread (#314): an API request writes nothing while it waits in the queue,
    and a non-streamed one nothing until its answer is done, so a client that timed out or went away was only noticed
    at its first write - queued requests nobody waited for any more piled up for hours, and each then ran its whole
    answer.  A connection the client closed (or reset) reads as end-of-file: `cancel` is set, the request leaves the
    queue (or its engine work stops).  Data the client sent meanwhile (its next request on a kept-alive connection) is
    not an end.  The watch ends with the request's cancel, the connection, or the next request on that connection
    (one watch a connection)."""
    import select
    import socket
    conn, token = handler.connection, object()
    handler._client_watch = token

    def watch():
        while not cancel.wait(every) and getattr(handler, "_client_watch", None) is token:
            try:
                ready, _, _ = select.select([conn], [], [], 0)
                if ready and conn.recv(1, socket.MSG_PEEK) == b"":
                    cancel.set()
                    return
            except ConnectionError:                     # (reset by the client: gone)
                cancel.set()
                return
            except (OSError, ValueError):               # (closed by this server: the request is done)
                return
    threading.Thread(target=watch, name="client-watch", daemon=True).start()


class StreamJob:
    """A web-app answer that outlives its connection (the request's `strata_resume`): a thread runs its chunks into
    `items` and any reader streams them from an index (GET /v1/strata/stream?id=&from=), so a phone whose screen
    sleeps mid-answer reconnects and carries on instead of losing it.  Only POST /v1/strata/cancel (the app's Stop)
    cancels it - a dropped connection does not."""

    ORPHAN_S = 300   # a running answer nobody has read for this long (the page was closed) is cancelled

    def __init__(self, jid: str, chunks, cancel: threading.Event):
        self.id, self.cancel = jid, cancel
        self.items: list = []
        self.done, self.ended = False, None
        self.readers, self.unread_since = 0, time.time()
        self.cv = threading.Condition()
        threading.Thread(target=self._run, args=(chunks,), daemon=True, name="strata-job").start()
        threading.Thread(target=self._watch, daemon=True, name="strata-job-watch").start()

    def reader(self, on: bool):
        with self.cv:
            self.readers += 1 if on else -1
            if self.readers == 0:
                self.unread_since = time.time()

    def _watch(self):
        while not self.done:
            time.sleep(5)
            with self.cv:
                orphan = not self.done and self.readers == 0 and time.time() - self.unread_since > self.ORPHAN_S
            if orphan:
                print(f"[saguaro] nobody read answer {self.id} for {self.ORPHAN_S} s: stopped", flush=True)
                self.cancel.set()
                return

    def _add(self, c):
        with self.cv:
            self.items.append(c)
            self.cv.notify_all()

    def _run(self, chunks):
        try:
            for c in chunks:
                if c is not None:                      # heartbeats: each reader writes its own
                    self._add(c)
        except EngineDied as e:
            self._add(errors.envelope(errors.ENGINE_FAULT, f"{e}; the next request restarts it"))
        except Exception as e:  # noqa: BLE001 - the engine's ERR after the stream started, or anything else
            self._add(errors.from_exception(e, default=errors.ENGINE_FAULT))   # (the one conversion; a
                                                                                #  WaitExpired's wait_expired code
                                                                                #  with it, ERR-10)
        finally:
            with self.cv:
                self.done, self.ended = True, time.time()
                self.cv.notify_all()

    def wait(self, n: int, timeout: float):
        """The items from index n (waiting up to `timeout` for one) and whether the answer is complete."""
        with self.cv:
            if len(self.items) <= n and not self.done:
                self.cv.wait(timeout)
            return self.items[n:], self.done


JOBS: dict[str, StreamJob] = {}
JOBS_LOCK = threading.Lock()


def jobs_put(job: StreamJob, places: int = 1) -> None:
    """Keeps the live answers and the finished ones of the last 15 minutes (at most 8, or the engine's places + 4)."""
    with JOBS_LOCK:
        now = time.time()
        if places <= 1:                            # one answer at a time: a new one ends one nobody reads any more
            for j in JOBS.values():                # (several at once: each chat's answer runs on - an unread one
                if not j.done and j.readers == 0:  #  ends after StreamJob.ORPHAN_S - a reconnecting page is not cut)
                    j.cancel.set()
        for k in [k for k, j in JOBS.items() if j.done and now - (j.ended or now) > 900]:
            del JOBS[k]
        while len(JOBS) >= max(8, places + 4):
            old = min(JOBS.values(), key=lambda j: (not j.done, j.ended or now))
            del JOBS[old.id]
        JOBS[job.id] = job


def openai_collect(chunks, logprobs: bool = False) -> dict:
    """The chunks as one chat.completion; `logprobs` (the request asked): the choice's logprobs, every text chunk's
    entries in order - OpenAI's `content`, and `reasoning_content` when there was reasoning.

    PLAN-p6-turbo item 3: a Turbo reply's `saguaro_turbo` (its first chunk carries it) comes back on the
    completion too - the same label, so a client that reads neither the stream's first chunk nor the header still
    cannot mistake a lossy answer for an exact one."""
    content, reasoning, by_index, last, mcp = [], [], {}, None, []
    lp_content, lp_reasoning = [], []
    turbo = None
    for c in chunks:
        if c is None or c.get("prompt_progress"):  # a heartbeat, a prompt-progress chunk: not answer content
            continue
        if turbo is None and c.get("saguaro_turbo"):
            turbo = c["saguaro_turbo"]
        if c.get("strata_mcp"):
            mcp.append(c["strata_mcp"])
        if c.get("saguaro_late_close"):           # (#1286: the answer's text so far was the thinking)
            reasoning += content
            content.clear()
            lp_reasoning += lp_content
            lp_content = []
            continue
        lp = c["choices"][0].get("logprobs") or {}
        lp_content += lp.get("content") or []
        lp_reasoning += lp.get("reasoning_content") or []
        d = c["choices"][0]["delta"]
        content.append(d.get("content") or "")
        reasoning.append(d.get("reasoning_content") or "")
        for tc in d.get("tool_calls") or []:       # streamed calls arrive in pieces: merge them by index
            cur = by_index.setdefault(tc.get("index", len(by_index)), {"id": None, "type": "function",
                                                                        "function": {"name": "", "arguments": ""}})
            cur["id"] = tc.get("id") or cur["id"]
            if tc.get("namespace") is not None:
                cur["namespace"] = tc["namespace"]
            fn = tc.get("function") or {}
            cur["function"]["name"] += fn.get("name") or ""
            cur["function"]["arguments"] += fn.get("arguments") or ""
        last = c
    calls = [by_index[i] for i in sorted(by_index)]
    msg = {"role": "assistant", "content": "".join(content) or None}
    if "".join(reasoning):
        msg["reasoning_content"] = "".join(reasoning)
    if calls:
        msg["tool_calls"] = calls
    if mcp:
        msg["strata_mcp"] = mcp
    out = {"id": last["id"], "object": "chat.completion", "created": last["created"], "model": last["model"],
           "choices": [{"index": 0, "message": msg, "finish_reason": last["choices"][0]["finish_reason"]}],
           "usage": last["usage"]}
    if logprobs:
        out["choices"][0]["logprobs"] = {"content": lp_content, "refusal": None,
                                         **({"reasoning_content": lp_reasoning} if lp_reasoning else {})}
    if last.get("timings"):
        out["timings"] = last["timings"]
    if turbo:
        out["saguaro_turbo"] = turbo
    return out


# ------------------------------------------------------------------------------------------------ Anthropic
def anthropic_events(svc: Service, req: dict, ids, thinking, tools, max_new, cancel):
    mid = "msg_" + uuid.uuid4().hex[:24]
    yield "message_start", {"type": "message_start", "message": {
        "id": mid, "type": "message", "role": "assistant", "model": svc.model, "content": [],
        "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": len(ids), "output_tokens": 0}}}
    index, open_kind, used_tool = -1, None, False

    def close():
        return ("content_block_stop", {"type": "content_block_stop", "index": index})

    streamed = set()
    with contextlib.closing(svc.run(ids, thinking, tools, max_new, req, cancel)) as _inner:
        # (closed on any exit: Python 3.12 ran the inner STOP + drain only when the outer one was freed)
        for kind, x in _inner:
            if kind == "ping":
                yield None
                continue
            if kind == "wait":
                yield None                    # (MEM-9: the card wait's heartbeat - a keep-alive comment; the
                continue                      #  reason is in the server's log, as the wait's line says it)
            if kind == "event":
                ev: Event = x
                if ev.kind == "tool_args":
                    yield "content_block_delta", {"type": "content_block_delta", "index": index,
                                                  "delta": {"type": "input_json_delta", "partial_json": ev.text}}
                    continue
                if ev.kind == "tool_call" and ev.call.id in streamed:
                    continue
                if ev.kind == "late_close":
                    continue                            # (#1286: the text before it already went out as text)
                want = {"reasoning": "thinking", "content": "text", "tool_call": "tool_use", "tool_start": "tool_use"}[ev.kind]
                if ev.kind not in ("tool_call", "tool_start") and not ev.text:
                    continue
                if ev.kind == "tool_start":
                    streamed.add(ev.call.id)
                    used_tool = True
                if open_kind != want or want == "tool_use":
                    if open_kind is not None:
                        yield close()
                    index += 1
                    open_kind = want
                    block = {"thinking": {"type": "thinking", "thinking": "", "signature": ""},
                             "text": {"type": "text", "text": ""},
                             "tool_use": {"type": "tool_use", "id": ev.call.id if ev.call else "", "name":
                                          ev.call.name if ev.call else "", "input": {}}}[want]
                    yield "content_block_start", {"type": "content_block_start", "index": index, "content_block": block}
                if want == "thinking":
                    yield "content_block_delta", {"type": "content_block_delta", "index": index,
                                                  "delta": {"type": "thinking_delta", "thinking": ev.text}}
                elif want == "text":
                    yield "content_block_delta", {"type": "content_block_delta", "index": index,
                                                  "delta": {"type": "text_delta", "text": ev.text}}
                elif ev.kind == "tool_start":
                    pass                                # its input follows as tool_args pieces
                else:
                    used_tool = True
                    yield "content_block_delta", {"type": "content_block_delta", "index": index, "delta": {
                        "type": "input_json_delta", "partial_json": json.dumps(ev.call.arguments, ensure_ascii=False)}}
            else:
                if open_kind is not None:
                    yield close()
                stop = "tool_use" if used_tool and x["finish"] == "stop" else \
                    "stop_sequence" if x.get("stop_sequence") else \
                    {"stop": "end_turn", "length": "max_tokens", "cancel": "end_turn"}[x["finish"]]
                # the final counts, Anthropic's way: input_tokens leaves out what the conversation cache already held,
                # which is cache_read_input_tokens (message_start could only say the whole prompt)
                reused = min(x.get("reused") or 0, len(ids))
                yield "message_delta", {"type": "message_delta", "delta": {"stop_reason": stop,
                                                                           "stop_sequence": x.get("stop_sequence")},
                                        "usage": {"input_tokens": len(ids) - reused, "cache_read_input_tokens": reused,
                                                  "output_tokens": x["completion_tokens"]}}
                yield "message_stop", {"type": "message_stop"}


def anthropic_collect(events) -> dict:
    msg, blocks = None, []
    for item in events:
        if item is None:                           # a heartbeat
            continue
        name, e = item
        if name == "message_start":
            msg = e["message"]
        elif name == "content_block_start":
            blocks.append(dict(e["content_block"]))
        elif name == "content_block_delta":
            d, b = e["delta"], blocks[-1]
            if d["type"] == "text_delta":
                b["text"] += d["text"]
            elif d["type"] == "thinking_delta":
                b["thinking"] += d["thinking"]
            else:                                  # input_json_delta pieces: parsed when complete
                b["_json"] = b.get("_json", "") + d["partial_json"]
        elif name == "content_block_stop" and blocks and "_json" in blocks[-1]:
            b = blocks[-1]
            b["input"] = json.loads(b.pop("_json") or "{}")
        elif name == "message_delta":
            msg["stop_reason"] = e["delta"]["stop_reason"]
            msg["stop_sequence"] = e["delta"].get("stop_sequence")
            msg["usage"].update(e["usage"])
    msg["content"] = blocks
    return msg


# ------------------------------------------------------------------------------------------------ HTTP
def request_timeout() -> float:
    """Seconds one socket read or write may wait (a client that sends half a request and nothing more must not hold a
    thread for ever): 300 by default, SAGUARO_REQUEST_TIMEOUT_S changes it.  Per operation: a long answer that writes
    nothing while it thinks is not cut."""
    try:
        s = float(os.environ.get("SAGUARO_REQUEST_TIMEOUT_S", "0"))
    except ValueError:
        s = 0.0
    return s if s > 0 else 300.0


def body_limit() -> int:
    """The most a request body may hold, in bytes (it is read into memory): 256 MiB, a million-token conversation with
    room to spare; SAGUARO_MAX_BODY_MIB changes it.  A larger one is answered 413 before it is read (Strata #893)."""
    try:
        mib = int(os.environ.get("SAGUARO_MAX_BODY_MIB", "0"))
    except ValueError:
        mib = 0
    return (mib if mib > 0 else 256) << 20


def key_entries(value) -> list[dict]:
    """The API keys the server accepts (Strata #1344), as their entries.  llama.cpp's form, several separated by
    commas ("k1,k2"), or a list in the config ("api_key": ["k1", "k2"], for a key that contains a comma); since
    1.2.5 a list's entries may also be objects that give a key its own queue priority:
    {"key": "...", "priority": "low", "max_priority": "low", "name": "agents"} - `priority` the level its
    requests run at when it names none, `max_priority` a ceiling it cannot be asked past, `name` what the logs
    and the Monitor call it (never the key).  Since P5 item 4 an entry may also carry `max_rank`: the key's
    principal ceiling - the highest rank (0-9) its requests may run at (D-035), the run config's "rank_ceiling"
    when it names none.  Every entry comes back as {"key", "priority", "max_priority", "max_rank", "name"}: the
    two priorities are queue LEVELS (priority_level) or None, the rank ceiling a rank (parse_rank) or None, the
    name a label or None.  A plain key (a string, or one half of a "k1,k2") carries none of them - it behaves
    exactly as it always did.  A bad "priority" / "max_priority" / "max_rank" is a ValueError naming the entry by its
    place in the list and its "name", never the key: the caller prints it as a startup error, which logs keep."""
    if not value:
        return []
    items = [value] if isinstance(value, dict) else (value if isinstance(value, (list, tuple))
                                                     else str(value).split(","))
    entries = []
    for n, item in enumerate(items, 1):
        if isinstance(item, dict):
            k = str(item.get("key", "")).strip()
            if not k:
                continue
            nm = item.get("name")
            nm = nm.strip() if isinstance(nm, str) else ""
            which = f"api_key entry {n}" + (f" ({nm!r})" if nm and k not in nm else "")
            ent = {"key": k, "priority": None, "max_priority": None, "max_rank": None, "name": None}
            for field in ("priority", "max_priority"):
                v = item.get(field)
                if v is not None:
                    try:
                        ent[field] = priority_level(v, field)
                    except ValueError as e:
                        raise ValueError(f"{which}: {e}") from None
            mr = item.get("max_rank")
            if mr is not None:
                try:
                    ent["max_rank"] = ranks.parse_rank(mr, "max_rank")
                except ValueError as e:
                    raise ValueError(f"{which}: {e}") from None
            ent["name"] = nm or None
            entries.append(ent)
        elif str(item).strip():
            entries.append({"key": str(item).strip(), "priority": None, "max_priority": None,
                            "max_rank": None, "name": None})
    return entries


def key_list(value) -> list[str]:
    """The API keys the server accepts (Strata #1344): llama.cpp's form, several separated by commas ("k1,k2"), or a
    list in the config ("api_key": ["k1", "k2"], for a key that contains a comma); an object entry (see key_entries)
    contributes just its "key"."""
    return [e["key"] for e in key_entries(value)]


def parse_allow(value) -> list:
    """The config's "allow" (or --allow / SAGUARO_ALLOW): the client networks the server answers, such as
    "192.168.40.0/22" - a list, or several separated by commas; a bare address is one host.  Missing or empty = every
    client the listening address reaches (the old behaviour).  This PC (loopback) is always let in.  A ValueError
    says which entry is wrong."""
    import ipaddress
    if value is None or value == "" or value == []:
        return []
    items = value if isinstance(value, (list, tuple)) else str(value).split(",")
    nets = []
    for item in items:
        t = str(item).strip()
        if not t:
            continue
        try:
            nets.append(ipaddress.ip_network(t, strict=False))
        except ValueError:
            raise ValueError(f'"allow": {t!r} is not a network like "192.168.40.0/22" or an address') from None
    return nets


def client_allowed(ip: str, nets) -> bool:
    """Whether a client at `ip` may connect: every client when no networks are set, loopback always, else an address
    inside one of `nets` (an IPv4 client on a dual-stack socket arrives as ::ffff:a.b.c.d and is checked as IPv4)."""
    if not nets:
        return True
    import ipaddress
    try:
        a = ipaddress.ip_address(str(ip).split("%", 1)[0])
    except ValueError:
        return False
    if getattr(a, "ipv4_mapped", None):
        a = a.ipv4_mapped
    return a.is_loopback or any(a.version == n.version and a in n for n in nets)


def parse_cors_origins(value) -> list[str]:
    """The config's "cors_origins": a list of page origins such as "http://127.0.0.1:8090" (or ["*"]) -> the list
    without trailing slashes; missing or empty = none (no CORS headers at all).  A ValueError says what is wrong."""
    if value is None or value == "":
        return []
    if not isinstance(value, list) or not all(isinstance(o, str) and o.strip() for o in value):
        raise ValueError('"cors_origins" must be a list of origins like "http://127.0.0.1:8090" (or ["*"])')
    return [o.strip().rstrip("/") for o in value]


def make_handler(svc: Service):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"                       # SSE ends by closing the connection
        answer_started = False                              # a malformed request's 400 only replaces an answer not begun
        timeout = request_timeout()

        def log_message(self, fmt, *args):
            pass

        def send_response(self, code, message=None):
            self.answer_started = True
            super().send_response(code, message)

        def _body(self) -> bytes:
            """The request body: Content-Length checked first (a bad one is a 400, one over body_limit() a 413 before
            anything is read), or a Transfer-Encoding: chunked one from a relay that does not buffer it."""
            limit = body_limit()
            te = self.headers.get("Transfer-Encoding", "") or ""
            if te.split(",")[-1].strip().lower() == "chunked":
                parts, total = [], 0
                while True:
                    line = self.rfile.readline(1025)
                    try:
                        size = int(line.split(b";", 1)[0].strip(), 16)
                    except ValueError:
                        raise BadBody(400, "malformed chunked request body") from None
                    if size < 0 or not line.endswith(b"\n"):
                        raise BadBody(400, "malformed chunked request body")
                    if size == 0:
                        for _ in range(64):                  # the trailers, up to the blank line
                            if self.rfile.readline(8193).strip() == b"":
                                break
                        return b"".join(parts)
                    total += size
                    if total > limit:
                        self.close_connection = True
                        raise BadBody(413, f"the request body is larger than {limit >> 20} MiB "
                                           "(SAGUARO_MAX_BODY_MIB raises the limit)")
                    piece = self.rfile.read(size)
                    if len(piece) != size or self.rfile.read(2) != b"\r\n":
                        raise BadBody(400, "malformed chunked request body")
                    parts.append(piece)
            try:
                length = int(self.headers.get("Content-Length", 0))
            except ValueError:
                raise BadBody(400, "invalid Content-Length") from None
            if length < 0:
                raise BadBody(400, "invalid Content-Length")
            if length > limit:
                self.close_connection = True                 # not read: the connection ends with the answer
                raise BadBody(413, f"the request body is larger than {limit >> 20} MiB "
                                   "(SAGUARO_MAX_BODY_MIB raises the limit)")
            return self.rfile.read(length)

        def _json(self, code, obj, retry_after=None):
            body = json.dumps(obj, ensure_ascii=False).encode()
            self.send_response(code)
            if retry_after:
                self.send_header("Retry-After", str(retry_after))
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _err(self, kind, message, status=None, retry_after=None, **extra):
            """The one way this handler answers an error (PLAN-p5-errors-envelope): serve/errors.py's envelope for
            the closed set's kind, the kind's HTTP status - or the site's own where the kind's would not do (the
            413 body limit, the 415 content type, the 501 disabled feature, the engine's SERR categories) - and the
            kind's Retry-After when it carries one (ERR-7)."""
            k = errors.kind_of(kind)
            self._json(status if status is not None else errors.status_of(k),
                       errors.envelope(k, message, **extra),
                       retry_after=retry_after if retry_after is not None else errors.retry_after_of(k))

        def _who(self) -> str:
            """F6: the client behind this request, for the switch and unload log lines - its address, and its
            User-Agent when it sends one."""
            ip = self.client_address[0] if self.client_address else "?"
            ua = self.headers.get("User-Agent") or ""
            return f"from {ip}" + (f', User-Agent "{ua}"' if ua else "")

        def _switch_log(self, path, requested, resolved):
            """F6: every switch says who asked it - the path it came by (Models page / OpenAI load-by-name / Ollama
            /api), the client's address and User-Agent, the name the request gave and the config it resolved to (the
            12-04 switches left no trace of the caller)."""
            print(f"[saguaro] model switch: {path}: {requested} -> {resolved} ({self._who()})", flush=True)

        def _unload_log(self, path, model):
            """F6: an unload by request says who asked it, like a switch."""
            print(f"[saguaro] model unload: {path}: {model} ({self._who()})", flush=True)

        def _cid_paused(self, req):
            """R122: is this request the one currently paused for a higher priority? Its answer carries the
            conversation id, and the live state says whose turn paused."""
            cid = (req or {}).get("_cid")
            return bool(cid) and any(getattr(s, "paused_for_priority", False) and getattr(s, "cid", None) == cid
                                     for s in list(svc.running))

        def _cid_waited(self, req):
            """R122 (Ken's decision on the trigger): is this request one that had to wait - queued in the FIFO at
            least once, or paused for a higher priority? Only those get the padding spaces and the streams' empty
            events; one that never waited is framed byte for byte as before R122, a slow answer and a long prompt
            read included. The state rides on the request's own live row: `had_to_wait` (set where it first waits
            for a turn or gives a place back) and `paused_for_priority`."""
            cid = (req or {}).get("_cid")
            return bool(cid) and any(getattr(s, "cid", None) == cid and
                                     (s.had_to_wait or s.paused_for_priority)
                                     for s in list(svc.running) + list(svc.waiting))

        def _collect_wait(self, make, name: str, cancel, paused, waited, code_of=lambda out: 200):
            """A non-streaming answer collected on a side thread. R122 (Ken's decision on the trigger): a client
            whose request waits for the model sees nothing of it - and only such a request changes its framing: the
            200 and headers go out as soon as this request is PAUSED (`paused()`) - a priority pause starts the
            padding at once - or `SAGUARO_WAIT_SPACE_S` has gone by since it first WAITED (`waited()`: queued at
            least once, or paused), and a space follows every SAGUARO_WAIT_EVENT_S until the JSON body: spaces
            before a JSON body are valid, so the client keeps waiting instead of dropping a request that is only
            waiting. A request that never waits answers whole exactly as before R122: no early 200, no chunked
            spaces, and an error keeps its real status however long the answer took. From the headers out an error
            cannot change the status any more - the log says so once, and the error's JSON rides as the body."""
            box = {}
            emb = getattr(svc.embeddings, "path", None)    # (thread-local: this thread prepared the prompt's pictures)

            def work():
                svc.embeddings.path = emb                  # (the answer runs here: without it a picture went to the
                try:                                       #  engine as bare pad tokens - see carry_embeddings)
                    box["body"] = make()
                except Exception as e:                     # any of them (a QueueWaitExpired is a plain
                    box["error"] = e                       #  RuntimeError): the thread must not die with the box
                    #  empty - the main thread would raise a KeyError no client asked for. After the headers an
                    #  error can only ride in the body; before them the caller re-raises it as its own status
            t = threading.Thread(target=work, daemon=True)
            t.start()
            if self.request_version == "HTTP/1.0":   # (an HTTP/1.0 client parses no chunked body: the padding
                t.join()                             #  spaces could not be framed for it - wait for the JSON
                if "error" in box:                   #  with the status still free, as this did before R122)
                    raise box["error"]
                self._json(code_of(box["body"]), box["body"])
                return
            # (R122, Ken's decision on the trigger): the padding is for a request that waits for the model -
            # SAGUARO_WAIT_SPACE_S counts from the first moment `waited()` says it queued or paused, and a
            # PAUSE starts it at once. A request that never waited answers whole exactly as before R122,
            # however slow it is: no early 200, and its error keeps its real status until the JSON is sent.)
            started = None
            while t.is_alive():
                if started is None:
                    if paused():
                        break                              # paused for a higher priority: the headers go now
                    if waited():
                        started = time.monotonic()         # queued at least once: the space counts from here
                if started is not None and time.monotonic() - started >= wait_space_seconds():
                    break
                t.join(0.05)
            if not t.is_alive():
                if "error" in box:
                    raise box["error"]
                self._json(code_of(box["body"]), box["body"])
                return
            print("[saguaro] " + name + ": the answer is still waiting - the status and headers go out now; "
                  "an error after this cannot change the status any more", flush=True)
            self.answer_started = True
            self.protocol_version = "HTTP/1.1"             # (chunked, so the spaces are a keep-alive body)
            self.close_connection = True
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Transfer-Encoding", "chunked")
            self.send_header("Connection", "close")
            self.end_headers()
            try:
                while t.is_alive():
                    t.join(wait_event_seconds())
                    if t.is_alive():
                        self.wfile.write(b"1\r\n \r\n")
                        self.wfile.flush()
            except OSError:
                cancel.set()                               # the client went away: stop the answer
                return
            out = (errors.from_exception(box["error"], default=errors.ENGINE_FAULT) if "error" in box
                   else box["body"])          # SCHED-11a: the status went with the headers; the error rides
                                              # in the body as the ERR envelope (serve/errors.py - a
                                              # WaitExpired's wait_expired code with it, ERR-10)
            data = json.dumps(out, ensure_ascii=False).encode()
            self.wfile.write(f"{len(data):x}\r\n".encode() + data + b"\r\n0\r\n\r\n")
            self.wfile.flush()

        def _llamacpp_model(self, op: str):
            """llama.cpp's /models/load and /models/unload: Open WebUI's Models page (load / switch)."""
            if not getattr(svc, "model_management", False):
                self._err(errors.NOT_FOUND, "model management is off (remove \"model_management\": false, or "
                                            "SAGUARO_MODEL_MANAGEMENT=1, turns it on)")
                return
            try:
                body = json.loads(self._body().decode() or "{}")
            except Exception:  # noqa: BLE001 - no body: the running model
                body = {}
            asked = (body or {}).get("model")
            # F11's one rule for a "model" that is no string - the gate's, on every path: it reads as no model
            # named, so these two ops load and unload the loaded model (as an empty body does), not a name to match
            name = (asked.strip() if isinstance(asked, str) else "") or svc.model
            # F11: one rule here too - the loaded model's own names (its id, an alias, its config's stem, its
            # model_name) are the model below; a load naming another installed model is the swap (200 + loading,
            # or a 409 saying why not); an unload or a load under any other name is a 404
            kind, _hit, _run = self._model_names_check(name)
            if kind == "loaded":
                name = svc.model                      # (the loaded model by its own name: the model below)
            elif op == "load":                        # (another installed model: the swap, a load on request)
                if not self._model_gate({"model": name}, "/models/load", plain=True, load=True):
                    return                            # (the answer went out: the swap, or a 409 saying why not)
            else:
                self._err(errors.NOT_FOUND, "model not found")
                return
            if op == "unload":
                from serve import qfn_engine as QE          # (lazy, as everywhere else in this file)
                try:
                    state = svc.unload()
                except QE.EngineStuck as e:                 # the engine is still releasing GPU/RAM - on Windows a
                    self._err(errors.MODEL_LOADING, str(e))   #  child stuck in ExitProcess holds the card:
                    return                                  #  a 503 that says so, never a dropped connection
                if state == "busy":
                    self._err(errors.CONFLICT, "a request is running or waiting; unload when idle")
                elif state == "unsupported":
                    self._err(errors.INVALID_REQUEST, "this engine cannot unload")
                else:
                    if state == "unloaded":
                        self._unload_log("Models page", name)
                    self._json(200, {"model": name, "status": {"value": "unloaded"}})
                return
            if hasattr(svc.engine, "alive") and svc.engine.alive():
                self._json(200, {"model": name, "status": {"value": "loaded"}})
                return
            if not svc.fifo.acquire(blocking=True):
                self._err(errors.MODEL_LOADING, "the engine has no free place to start")
                return
            try:
                svc.ensure_engine()
            except Exception as e:  # noqa: BLE001 - the reason goes back to the caller
                self._err(errors.MODEL_LOADING, f"the engine did not start: {e}")
                return
            finally:
                svc.fifo.release()
            self._json(200, {"model": name, "status": {"value": "loaded"}})

        # ------------------------------------------------------------ the model API (serve/model_api.py)
        def _mapi_gate(self, manage: bool = False) -> bool:
            """Model management on, the API key given when one is set; `manage` (pull, delete, swap): without a key only
            from this PC - nobody else on the network may download or delete models."""
            if not getattr(svc, "model_management", False):
                self._err(errors.NOT_FOUND, "model management is off (remove \"model_management\": false, or "
                                            "SAGUARO_MODEL_MANAGEMENT=1, turns it on)")
                return False
            if manage and not svc.api_key:
                ip = self.client_address[0] if self.client_address else ""
                if not auth.manage_local_only(ip):
                    self._err(errors.PERMISSION, "set an API key to download, delete or switch models over the network")
                    return False
            return True

        def _mapi_json(self) -> dict:
            req = json.loads(self._body() or b"{}")
            if not isinstance(req, dict):
                raise ValueError("the request body must be a JSON object")
            return req

        def _mapi_ps(self) -> dict:
            loaded = not hasattr(svc.engine, "alive") or svc.engine.alive()
            out = []
            run = next((m for m in svc.model_listing() if m["running"]), None)
            lock = getattr(svc, "_engine_start", None)
            starting = run is not None and loaded and lock is not None and lock.locked()   # (the weights are loading)
            if run is not None and loaded and not starting:
                out.append(model_api.ps_entry(run, svc.expires_at(), 0))
            res = {"models": out}
            restart = getattr(svc, "model_restart", None)
            if restart:
                res["loading"] = {"model": model_api.public_name(Path(restart["to"])) + ":latest", "since": restart["started"]}
            elif starting:
                res["loading"] = {"model": model_api.public_name(Path(run["file"])) + ":latest", "since": time.time()}
            elif run is not None and not loaded:
                res["unloaded"] = model_api.public_name(Path(run["file"])) + ":latest"
            return res

        def _mapi_get(self, path: str):
            if not self._mapi_gate():
                return
            if path == "/api/version":
                self._json(200, {"version": "0.0.0-maya"})
            elif path == "/api/tags":
                self._json(200, {"models": [model_api.tags_entry(m) for m in svc.model_listing()]})
            elif path == "/api/ps":
                self._json(200, self._mapi_ps())
            elif path == "/api/catalog":
                cfg = models.read(Path(svc.config_path)) if svc.config_path else None
                self._json(200, {"models": model_pull.catalog(svc.models_root()),
                                 "trees": model_pull.trees(backend=(cfg or {}).get("backend")),
                                 "pull": svc.pull_slot().snapshot(),
                                 "restarts": bool(os.environ.get("SAGUARO_RESTART_ON_UPDATE"))})
            elif path == "/api/pull/status":
                self._json(200, {"pull": svc.pull_slot().snapshot()})

        def _mapi_post(self, path: str):
            from serve import qfn_engine as QE          # (lazy, as everywhere else in this file)
            try:
                req = self._mapi_json()
                if path == "/api/show":
                    name = req.get("model") or req.get("name")
                    p = model_api.find_config(svc.models_root(), name)
                    if p is None:
                        self._err(errors.NOT_FOUND, f"model '{name}' not found")
                        return
                    d = models.describe(p, svc.config_path)
                    plan = models.delete_plan(svc.models_root(), p) if req.get("verbose") else None
                    self._json(200, model_api.show_entry(d, plan))
                elif path == "/api/pull":
                    if self._mapi_gate(manage=True):
                        self._pull(req)
                elif path == "/api/pull/cancel":
                    if self._mapi_gate(manage=True):
                        self._json(200, {"cancelled": svc.pull_slot().cancel()})
                elif path == "/api/delete":
                    if self._mapi_gate(manage=True):
                        self._mapi_delete(req)
                elif path in ("/api/chat", "/api/generate"):
                    note_asker(svc, self.headers, self.client_address[0] if self.client_address else None,
                               req.get("model"))
                    self._mapi_chat(path.rsplit("/", 1)[1], req)
            except RecursionError:                 # (R7: deeply nested JSON, as in do_POST; this path also runs
                if self.answer_started:            #  under do_DELETE, outside that handler's try)
                    raise
                self._err(errors.INVALID_REQUEST, "the request body is nested too deeply to read")
            except ValueError as e:
                if self.answer_started:
                    raise
                self._err(errors.INVALID_REQUEST, str(e))
            except QE.EngineStuck as e:                 # the engine is still releasing GPU/RAM - on Windows a
                if self.answer_started:                 #  child stuck in ExitProcess holds the card: a 503 that
                    raise                              #  says so, never a dropped connection (as /models/unload's
                self._err(errors.MODEL_LOADING, str(e))      #  own handler answers the unload behind keep_alive 0)

        def _mapi_delete(self, req: dict):
            name = req.get("model") or req.get("name")
            try:
                out = svc.delete_installed(name)
            except KeyError:
                self._err(errors.NOT_FOUND, f"model '{name}' not found")
                return
            except (ValueError, OSError) as e:
                self._err(errors.CONFLICT, str(e))
                return
            self._json(200, {"status": "success", "freed": out["freed"]})

        def _pull(self, req: dict):
            name = req.get("model") or req.get("name")
            quant = req.get("quant")                              # (a tree leaf: --quant <leaf>, PLAN item 1)
            slot = svc.pull_slot()
            try:
                pull = slot.current if slot.busy() and str(name or "").removesuffix(":latest").lower() == slot.current.id \
                    else slot.start(name, models.read(Path(svc.config_path)) if svc.config_path else None, quant)
            except ValueError as e:
                self._err(errors.CONFLICT if slot.busy() else errors.INVALID_REQUEST, str(e))
                return
            if req.get("detach"):                            # (the Models page: starts it, then polls /api/pull/status)
                self._json(202, {"pull": pull.snapshot()})
                return
            if req.get("stream") is False:
                last = None
                for last in model_pull.ndjson_events(pull, 1.0):
                    pass
                if last and "error" in last:
                    self._err(errors.ENGINE_FAULT, last["error"])   # (the pull failed: the ERR-9 envelope, 500)
                else:
                    self._json(200, last or {"status": "success"})
                return
            self._ndjson_start()
            try:
                for ev in model_pull.ndjson_events(pull, 1.0):
                    self.wfile.write((json.dumps(ev) + "\n").encode())
                    self.wfile.flush()
            except OSError:
                pass                                         # (the download goes on without the client)

        def _ndjson_start(self):
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.answer_started = True

        def _refuse_model(self, path, name, code, message):
            """F11: one log line per refusal - the path it came by, the name the request gave, the code and the
            reason, and who asked (as a switch's line does) - then the refusal itself: the one envelope of
            serve/errors.py on every path (PLAN-p5-errors-envelope: the Ollama /api's plain-string error and
            the llama.cpp endpoint's message-only error are gone - a client reads error.message on all of
            them, as the envelope carries it).  404 -> ERR-5, 409 -> ERR-6.  False: the answer is sent and the
            request goes no further - it is never answered by the loaded model."""
            print(f'[saguaro] model refusal: {path}: "{name}" -> {code} ({self._who()}): {message}', flush=True)
            self._err(errors.CONFLICT if code == 409 else errors.NOT_FOUND, message)
            return False

        def _model_names_check(self, name):
            """F11: a request's model name against the loaded model and the installed models (the configs beside
            this server): (kind, hit, running) - kind "loaded" when the name is one of the loaded model's own (its
            served id /v1/models shows, the config's aliases, its config's stem and the model's own name -
            case-insensitive, with ":latest" / ".json" / the leading family name tolerated, as the listings show
            them; `hit` then its listing row, None when no config of it is listed), "other" for another installed
            model (`hit` its row), "unknown" for a name no installed model has.  An empty name is "loaded": no
            model named, the loaded model answers those."""
            if not name:
                return "loaded", None, None
            if model_api.name_key(name) in {model_api.name_key(n) for n in svc.model_names()}:
                return "loaded", None, None                    # (the loaded model's served id or an alias)
            entries = svc.model_listing()
            run = next((m for m in entries if m["running"]), None)
            hit = model_api.match_name(name, entries)
            if hit is not None and run is not None and hit["file"] == run["file"]:
                return "loaded", hit, run                    # (the loaded model by its config's stem or model_name)
            return ("other", hit, run) if hit is not None else ("unknown", None, run)

        def _model_gate(self, req, path, plain=False, load=False) -> bool:
            """F11 - a request naming another model is never answered by the loaded one (the 12-04 fault: an
            agent's requests for Qwen4-35B-A3B-UD-Q4_K_XL answered by Qwen3.8-Flash-Next for half an hour,
            silently).  True: the loaded model answers - no model named, or the name is one of its own
            (_model_names_check), or a name no installed model has (a client's own name: "claude-...", "gpt-4o";
            logged once per distinct name).  False: the answer is sent - /models/load of a name no installed model
            has: a 404 naming the loaded model; another installed model: the switch (the chat routes under
            "load_by_name", the Ollama /api and /models/load as ever), or a 409 naming the loaded model when this
            server may not switch (pinned, under a supervisor that owns switching, load-by-name off, or not started
            by saguaro.sh).
            Every refusal logs one line, as a switch does.  `plain`: the Ollama /api's error shapes; `load`
            (/models/load): the switch is what was asked for, so it answers 200 + loading instead of the 503 a
            chat gets (a chat's request cannot be served by the model that is starting)."""
            asked = (req or {}).get("model")
            name = asked.strip() if isinstance(asked, str) else ""
            kind, hit, run = self._model_names_check(name)
            if kind == "loaded":
                return True
            if kind == "unknown" and not load:
                # a name no installed model has is answered by the loaded model, supervised or not: clients send
                # their own names (Claude Code "claude-...", OpenAI tools "gpt-4o", "default"), and under llama-swap
                # it is llama-swap's own id or alias for this model.  One log line per distinct name.
                key = model_api.name_key(name)
                with svc.status_lock:
                    first = key not in svc.unknown_names and len(svc.unknown_names) < 1024   # (bounded: no log flood)
                    if first:
                        svc.unknown_names.add(key)
                if first:
                    print(f"[saguaro] model '{name}' is not installed here: answered by {svc.model} "
                          f"({path}, {self._who()})", flush=True)
                return True
            if kind == "unknown":                       # (/models/load: nothing installed to load by that name)
                return self._refuse_model(
                    path, name, 404,
                    f"model '{name}' not found: no installed model has that name - this server runs {svc.model} "
                    f"(loaded)")
            # another installed model: the switch, or the 409 that says why this server cannot - every one naming
            # the loaded model (F11), and every refusal one log line
            loaded = run["file"] if run else svc.model
            if getattr(svc, "pin_model", False):
                return self._refuse_model(path, name, 409,
                                          f"{hit['file']} is installed, but this server is pinned to {loaded}: a "
                                          "request cannot switch the model (the Models page's Switch still works; "
                                          'remove "pin_model": true, or pass no --pin-model, to let requests '
                                          "switch)")
            if svc.supervisor:
                return self._refuse_model(path, name, 409,
                                          f"this server runs under {svc.supervisor}, which owns the model "
                                          f"switches: {hit['file']} is installed, but this server stays on "
                                          f"{svc.model} (loaded) - ask {svc.supervisor} for {hit['file']}, or "
                                          "send a request for the loaded model")
            if not plain and not getattr(svc, "load_by_name", False):
                return self._refuse_model(path, name, 409,
                                          f"{hit['file']} is installed, but this server does not switch models by "
                                          f"request (load-by-name is off): it runs {svc.model} (loaded) and "
                                          'answers requests for it alone - turn "load_by_name": true on to switch '
                                          "by name")
            if not self._mapi_gate(manage=True):
                return False
            if not getattr(svc, "model_restart", None):
                if not os.environ.get("SAGUARO_RESTART_ON_UPDATE"):
                    return self._refuse_model(path, name, 409,
                                              f"{hit['file']} is installed, but this server was not started by "
                                              "saguaro.sh or START-SAGUARO.bat, so it cannot switch models itself "
                                              f"(it runs {svc.model}): start it with that model")
                try:
                    svc.switch_model(hit["file"])
                except driver.CardsHeld as e:
                    return self._refuse_model(path, name, 503, str(e))
                except ValueError as e:
                    return self._refuse_model(path, name, 409, str(e))
                self._switch_log("Models page" if load else ("Ollama /api" if plain else "OpenAI load-by-name"),
                                 name, hit["file"])
            loading = model_api.public_name(Path(hit["file"])) + ":latest"
            shown = model_api.public_name(Path(hit["file"]))
            if load:    # /models/load asked for the swap: the switch started, so answer 200 (no Retry-After)
                body = json.dumps({"success": True, "loading": True, "model": loading,
                                   "message": f"loading model {shown}: Saguaro starts again "
                                              "with it (a big model takes minutes); GET /api/ps shows when it is "
                                              "loaded"}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return False
            self._err(errors.MODEL_LOADING,
                      f"loading model {shown}: Saguaro starts again with it (a big model takes minutes); "
                      f"retry this request, GET {'/api/ps' if plain else '/v1/models'} shows when it is loaded",
                      retry_after=30, loading=loading)
            return False

        def _mapi_chat(self, kind: str, req: dict):
            """/api/chat and /api/generate through the same pipeline as /v1/chat/completions."""
            if not self._mapi_gate():
                return
            if not self._model_gate(req, f"/api/{kind}", plain=True):   # (F11: the one rule, in the /api's shapes)
                return
            if kind == "chat":
                check_messages(req)   # (the wrong shape: a ValueError, do_POST's 400)
            ka = model_api.parse_keep_alive(req.get("keep_alive"))
            name = model_api.public_name(Path(svc.config_path)) + ":latest" if svc.config_path else svc.model
            empty = not (req.get("messages") if kind == "chat" else (req.get("prompt") or req.get("images")))
            if empty:                                          # the preload (load) and its unload (keep_alive 0)
                if ka == 0:
                    state = svc.unload()
                    if state == "busy":
                        self._err(errors.CONFLICT, "a request is running or waiting; unload when idle")
                        return
                    if state == "unloaded":
                        self._unload_log("Ollama /api", name)
                    reason = "unload"
                else:
                    svc.keep_alive_s = ka
                    svc.fifo.acquire(blocking=True)
                    try:
                        svc.ensure_engine()
                    except Exception as e:  # noqa: BLE001 - the reason goes back to the caller
                        self._err(errors.MODEL_LOADING, f"the engine did not start: {e}")
                        return
                    finally:
                        svc.fifo.release()
                    reason = "load"
                o = {"model": name, "created_at": model_api._iso(time.time()), "done": True, "done_reason": reason}
                o.update({"message": {"role": "assistant", "content": ""}} if kind == "chat" else {"response": ""})
                self._json(200, o)
                return
            oreq = model_api.chat_to_openai(req) if kind == "chat" else model_api.generate_to_openai(req)
            svc.keep_alive_s = ka                               # (the model stays loaded that long after this request)
            oreq = svc.with_shared(oreq, "openai")
            oreq["_api"] = "openai"
            self._priority_header(oreq)
            self._max_wait_header(oreq)                          # (SCHED-11: the client's deadline for its waits)
            self._rank_header(oreq)                             # (P5 item 4: the X-Saguaro-Rank header + the key's ceiling)
            self._client_meta(oreq)                              # (PLAN-conv-titles: the client's identity fields)
            svc.check_request(oreq)
            messages, tools, kw = openai_to_messages(oreq, deepseek=getattr(svc.template, "deepseek", False), inkling=getattr(svc.template, "inkling", False), glimmer=getattr(svc.template, "glimmer", False), mistral5=getattr(svc.template, "mistral5", False))
            max_new = int(oreq.get("max_tokens") or 0)
            # (glimmer-video-bounds-144 item 1: the watch starts before the preparation, so a client that
            #  leaves during a picture or video decode is noticed there - prepare takes the cancel)
            cancel = threading.Event()
            watch_client(self, cancel)
            ids, thinking, max_new = svc.prepare(messages, tools, kw, max_new, cancel=cancel,
                                                 guard=svc._loop_guard_on(oreq))
            if kw.get("_prefill"):
                oreq = {**oreq, "_prefill": kw["_prefill"]}
            oreq = {**oreq, "_blocked": kw.get("_blocked"), "_think_resume": kw.get("_think_resume")}
            if kw.get("_gen_tail"):
                oreq = {**oreq, "_gen_tail": kw["_gen_tail"]}
            if kw.get("_img_keys"):                         # (the pictures' keys, as in run_with_mcp)
                oreq = {**oreq, "strata_img_keys": kw["_img_keys"]}
            if kw.get("_turn") is not None:                 # (PLAN-port-conv-reuse: the turn's messages, for the engine)
                oreq = {**oreq, "_turn": kw["_turn"]}
            oreq = {**oreq, "_conv_label": kw.get("_conv_label")}   # the Monitor's conversation row: its first words
            chunks = openai_chunks(svc, oreq, ids, thinking, tools, max_new, cancel)
            tr = model_api.Translator(name, kind)

            def line(ev):
                self.wfile.write((json.dumps(ev, ensure_ascii=False) + "\n").encode())
            try:
                if not oreq.get("stream"):
                    def make():
                        pieces = [ev for c in chunks for ev in tr.feed(c)]
                        calls = [c for ev in tr.finish_calls() for c in ev["message"]["tool_calls"]]
                        last = tr.done()
                        if kind == "chat":
                            msg = {"role": "assistant",
                                   "content": "".join(p["message"]["content"] for p in pieces)}
                            think = "".join(p["message"].get("thinking", "") for p in pieces)
                            if think:
                                msg["thinking"] = think
                            if calls:
                                msg["tool_calls"] = calls
                            last["message"] = msg
                        else:
                            last["response"] = "".join(p["response"] for p in pieces)
                        return last
                    return self._collect_wait(make, f"ollama {kind}", cancel, lambda: self._cid_paused(oreq),
                                              waited=lambda: self._cid_waited(oreq))
                else:
                    self._ndjson_start()
                    for c in chunks:
                        for ev in tr.feed(c):
                            line(ev)
                            self.wfile.flush()
                    for ev in tr.finish_calls() + [tr.done()]:
                        line(ev)
                    self.wfile.flush()
            except OSError:
                cancel.set()
                chunks.close()
            except EngineDied as e:
                if self.answer_started:
                    line(errors.envelope(errors.ENGINE_FAULT, f"{e}; the next request restarts it"))
                else:
                    self._err(errors.MODEL_LOADING, f"{e}; the next request restarts it")
            finally:
                if ka == 0:                                      # keep_alive 0: out of memory as soon as it is idle
                    threading.Thread(target=svc.unload, daemon=True).start()

        def _models_sse(self):
            """llama.cpp's /models/sse: the Models page's live state, a snapshot every few seconds."""
            if not getattr(svc, "model_management", False):
                self._err(errors.NOT_FOUND, "model management is off (remove \"model_management\": false, or "
                                            "SAGUARO_MODEL_MANAGEMENT=1, turns it on)")
                return
            if not self._authorized():
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            try:
                while True:
                    alive = not hasattr(svc.engine, "alive") or svc.engine.alive()
                    value = "loaded" if alive else ("unloaded" if svc.unloaded else "loading")
                    payload = {"object": "list", "data": [{"id": svc.model, "status": {"value": value}}]}
                    self.wfile.write(("data: " + json.dumps(payload) + "\n\n").encode())
                    self.wfile.flush()
                    time.sleep(5)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def _cors_allow(self):
            """The Access-Control-Allow-Origin value for this request, or None: only /v1/* paths and only an origin the
            config's cors_origins lists (or "*")."""
            if not svc.cors_origins or not self.path.split("?")[0].startswith("/v1/"):
                return None
            if "*" in svc.cors_origins:
                return "*"
            origin = (self.headers.get("Origin") or "").rstrip("/")
            return origin if origin and origin in svc.cors_origins else None

        def end_headers(self):
            # every answer (JSON, a stream, an error) to an allowed page carries the CORS header - one place for all
            allow = self._cors_allow()
            if allow:
                self.send_header("Access-Control-Allow-Origin", allow)
                if allow != "*":
                    self.send_header("Vary", "Origin")
            super().end_headers()

        def do_OPTIONS(self):
            # a CORS preflight: no credentials come with it, so no API key; granted only for cors_origins
            allow = self._cors_allow()
            self.send_response(204 if allow else 403)
            if allow:
                self.send_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS")
                asked = self.headers.get("Access-Control-Request-Headers")
                self.send_header("Access-Control-Allow-Headers", asked or "Content-Type, Authorization, x-api-key")
                self.send_header("Access-Control-Max-Age", "600")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def _authorized(self) -> bool:
            self._auth_key = None                       # (1.2.5: the entry that let this request in, for check_request)
            if not svc.api_key:
                return True
            # (the check itself: serve/auth.py - constant-time compare, as ever; the entry that let
            #  the request in may carry a priority and a name: _priority_header stamps them in)
            e = auth.check_key(self.headers, key_entries(svc.api_key))
            if e is not None:
                self._auth_key = e
                return True
            self._err(errors.AUTHENTICATION, "missing or wrong API key")
            return False

        def _response_owner(self):
            return auth.response_owner(self.headers, bool(svc.api_key))   # (serve/auth.py: the per-owner store key)

        def _response_lookup(self, owner, response_id):
            try:
                return svc.response_jobs.get(owner, response_id)
            except KeyError:
                return svc.responses.get(owner, response_id)

        def _background_stream(self, owner, response_id, after=-1):
            try:
                svc.response_jobs.check_cursor(owner, response_id, after)
            except KeyError:
                raise JobError(409, "background event history is no longer retained") from None
            with svc.response_jobs.reader(owner, response_id, after) as events:
                self._write_background_stream(events, after)

        def _write_background_stream(self, events, after):
            self.connection.settimeout(svc.response_limits["STREAM_TIMEOUT_S"])
            self._sse()
            try:
                for item in events:
                    if item is None:
                        self.wfile.write(b": keep-alive\n\n")
                    else:
                        name, payload = item
                        after = payload["sequence_number"]
                        self.wfile.write(f"event: {name}\n".encode() + b"data: " +
                                         json.dumps(payload, ensure_ascii=False).encode() + b"\n\n")
                    self.wfile.flush()
            except (JobError, KeyError) as exc:
                payload = {"type": "error", "code": "event_history_unavailable", "param": None,
                           "message": str(exc), "sequence_number": after + 1}
                try:
                    self.wfile.write(b"event: error\ndata: " + json.dumps(payload).encode() + b"\n\n")
                except OSError:
                    pass
            except OSError:
                pass
            finally:
                events.close()

        def _response_resource(self, delete=False):
            if not self._authorized():
                return
            parts = self.path.split("?")[0].rstrip("/").removeprefix("/v1/responses/").split("/")
            query = parse_qs(urlsplit(self.path).query, keep_blank_values=True)
            if len(parts) > 2 or (len(parts) == 2 and (parts[1] != "input_items" or delete)):
                return self._err(errors.NOT_FOUND, "not found")
            try:
                owner = self._response_owner()
                if delete:
                    if query:
                        raise ValueError("response deletion does not support query options")
                    removed = False
                    for store in (svc.response_jobs, svc.responses):
                        try:
                            store.delete(owner, parts[0])
                            removed = True
                        except KeyError:
                            pass
                    if not removed:
                        raise KeyError(parts[0])
                    return self._json(200, {"id": parts[0], "object": "response.deleted", "deleted": True})
                stored = self._response_lookup(owner, parts[0])
                if len(parts) == 1 and query:
                    if (set(query) - {"stream", "starting_after"} or query.get("stream") != ["true"] or
                            any(len(value) != 1 for value in query.values())):
                        raise ValueError("retrieve accepts stream=true and optional starting_after")
                    after = int(query["starting_after"][0]) if "starting_after" in query else -1
                    if "starting_after" in query and after < 0:
                        raise ValueError("starting_after must be nonnegative")
                    return self._background_stream(owner, parts[0], after)
                result = input_page(stored["input"], query) if len(parts) == 2 else stored["response"]
                self._json(200, result)
            except KeyError:
                self._err(errors.NOT_FOUND, "stored response not found")
            except (JobError, StoreBusy) as exc:
                st = getattr(exc, "status", 503)
                self._err(_job_error_kind(st), str(exc), st)
            except ValueError as exc:
                self._err(errors.INVALID_REQUEST, str(exc))

        def _response_cancel(self, path):
            parts = path.removeprefix("/v1/responses/").split("/")
            if len(parts) != 2 or parts[1] != "cancel" or "?" in self.path:
                return self._err(errors.NOT_FOUND, "not found")
            owner = self._response_owner()
            try:
                out = svc.response_jobs.cancel(owner, parts[0])
            except KeyError:
                try:
                    out = self._response_lookup(owner, parts[0])["response"]
                except KeyError:
                    return self._err(errors.NOT_FOUND, "background response not found")
                if not out.get("background"):
                    raise ValueError("only background responses can be cancelled")
            self._json(200, out)

        def do_DELETE(self):
            if self._foreign_page():
                return
            if self.path.split("?")[0].startswith("/v1/responses/"):
                self._response_resource(delete=True)
            elif self.path.split("?")[0].rstrip("/") == "/api/delete":
                if self._authorized():
                    self._mapi_post("/api/delete")
            elif self._authorized():
                self._err(errors.NOT_FOUND, "not found")

        def do_GET(self):
            path = self.path.split("?")[0].rstrip("/")
            if path == "/models/sse":
                self._models_sse()
                return
            if path in ("/api/tags", "/api/ps", "/api/version", "/api/catalog", "/api/pull/status"):
                if self._authorized():
                    self._mapi_get(path)
                return
            if path.startswith("/v1/responses/"):
                self._response_resource()
                return
            if path.startswith("/fonts/"):
                # the web app's font (Outfit, OFL: serve/web/fonts); the page falls back to the system font
                name = path[len("/fonts/"):]
                f = ROOT / "serve" / "web" / "fonts" / name
                if "/" in name or "\\" in name or not name.endswith(".woff2") or not f.is_file():
                    self._err(errors.NOT_FOUND, "not found")
                    return
                body = f.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "font/woff2")
                self.send_header("Cache-Control", "max-age=86400")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if path == "/web":
                # a home-screen icon saved with the manifest's old start_url (/web/): the page is one level up. Relative,
                # so it still works behind a path-prefixed proxy
                raw = self.path.split("?")[0]
                query = self.path[len(raw):]
                self.send_response(302)
                self.send_header("Location", ("../" if raw.endswith("/") else "./") + query)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            if path.startswith("/web/"):
                # the web app's own files (serve/web): styles, script, icon sprite - same origin, no CDN
                name = path[len("/web/"):]
                types = {".css": "text/css; charset=utf-8", ".js": "text/javascript; charset=utf-8",
                         ".svg": "image/svg+xml", ".webmanifest": "application/manifest+json"}
                f = ROOT / "serve" / "web" / name
                ext = os.path.splitext(name)[1]
                if "/" in name or "\\" in name or ext not in types or not f.is_file():
                    self._err(errors.NOT_FOUND, "not found")
                    return
                body = f.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", types[ext])
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if path == "/metrics":
                if self._authorized():
                    # the last 12 requests; `?requests=all` every one kept (the Monitor's "Show all", issue #35)
                    try:
                        m = svc.metrics(all_requests="requests=all" in self.path)
                    except Exception:   # (said in the log - the handler's own traceback goes to a pipe nobody reads)
                        print("[saguaro] /metrics failed:\n" + traceback.format_exc(), flush=True)
                        raise
                    self._json(200, m)
                return
            if path == "/metrics/turns":
                if self._authorized():
                    # the per-turn records (serve/turn_record.py, schema 1): ?since=<unix seconds>&limit=<n>
                    code, body = turn_record.answer(svc.turns, parse_qs(urlsplit(self.path).query))
                    self._json(code, body)
                return
            if path == "/metrics/prometheus":
                if self._authorized():
                    body = svc.prometheus().encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                return
            if path == "/settings":
                if self._authorized():
                    self._json(200, {"shared": bool(svc.shared), "defaults": svc.shared})
                return
            if path == "/mcp":
                # the MCP servers, their state and tools (the web app's switch and Monitor card)
                if self._authorized():
                    self._json(200, svc.mcp.status() if svc.mcp else {"servers": [], "tools": 0})
                return
            if path == "":
                body = index_html()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif path == "/health":
                # the run config's recommended settings: the web app's Chat defaults until its user picks their own
                rec = {k: v for k, v in svc.sampling_defaults.items() if k in ("temperature", "top_p", "top_k", "min_p")}
                if svc.default_effort:   # (MiniMax's and Inkling's by their own names, Qwen3.8's by its three)
                    named = getattr(svc.template, "minimax", False) or getattr(svc.template, "inkling", False)
                    rec["reasoning_effort"] = (effort_name if named else effort_level)(
                        svc.default_effort) or svc.default_effort
                    if getattr(svc.template, "forced_thinking", False):
                        rec["reasoning_effort"] = QWEN_EFFORT.get(rec["reasoning_effort"], rec["reasoning_effort"])
                    if getattr(svc.template, "qwen4", False):   # (Qwen4's own words: low / high / xhigh)
                        rec["reasoning_effort"] = QWEN4_EFFORT.get(rec["reasoning_effort"], rec["reasoning_effort"])
                    if getattr(svc.template, "hy4", False):   # (Hy4-flash: the level it runs at, none / high)
                        rec["reasoning_effort"] = svc.template.effort_shown(svc.default_effort) or \
                            rec["reasoning_effort"]
                # Hy4-flash alone: its two levels (the page offers these and no others)
                levels = svc.template.thinking_levels() if getattr(svc.template, "hy4", False) else None
                # (PLAN-build-stamp-1310 item 1: the engine's build stamp - which tree it was compiled from -
                #  read from build/<target>.stamp beside it; None when there is none to show)
                eng = getattr(svc, "engine", None)
                eng_stamp = engine_build_stamp(exe=(getattr(eng, "spawn", None) or getattr(eng, "args", None) or (None,))[0],
                                               config_path=svc.config_path)
                # p3-plan-at-load (Ken 12-16) + p3-force UPDATE 1 (Ken 12-17, D-041): the engine's
                #  over-allocation facts - overallocated: true when the load ran an over-allocated plan (INFO
                #  over_allocated=1 at load: the load warned with the numbers and went on; the shortfall rides
                #  in /metrics, among the engine's facts), pin_failed: true when a dedicated pin failed (the
                #  load continues shared, never dedicated).  Absent until the engine says it (an older
                #  engine's, or a load that has not planned yet) - tools/gate/run.py reads them to refuse an
                #  unguaranteed engine even if the config was edited after the load.
                over_alloc = (getattr(svc.engine, "info", None) or {}).get("over_allocated")
                pin_failed = (getattr(svc.engine, "info", None) or {}).get("pin_failed")
                ub = svc._context_unbacked()      # (PLAN-ctx-overalloc-notice: the flag and the two figures the
                #  Monitor's red notice shows - the same live values as the Context bar's red tail)
                self._json(200, {"status": "updating" if svc.updater.busy() else
                                            "reloading" if svc.reloading() else "ok",
                                  "max_context": svc.engine.max_context, "model": svc.model,
                                  "max_text_file": text_file_limit(svc.engine.max_context),
                                   "model_label": svc.model_label,   # (the model first: "GLM-5.3 · Maya-S24")
                                   "model_name_pretty": svc.model_name_pretty,   # (the two parts a page names with:
                                   "model_quant": svc.model_quant,   #  "Qwen3.8 Flash Next" + "Q8_0"; None: not said)
                                  "images": svc.reads_images, "api_key": bool(svc.api_key), "defaults": rec,
                                  "version": SAGUARO_VERSION, "mcp_tools": bool(svc.mcp), "unloaded": svc.unloaded,
                                  "engine_stamp": eng_stamp,
                                  **({"overallocated": True} if over_alloc else {}),
                                  **({"pin_failed": True} if pin_failed else {}),
                                  **({"thinking_levels": levels} if levels else {}),
                                  # the web chat sends past answers' thinking back (a Qwen3.x template keeps it)
                                  "history_thinking": bool(getattr(svc.template, "keeps_thinking", False)),
                                   # PLAN-nc-preserve-thinking step 3: the preserve_thinking modes this run honours
                                   # (chat_template_kwargs {"preserve_thinking": ...}); the rest are logged once
                                   # and ignored, never silence
                                   "preserve_thinking": list(getattr(svc.template, "preserve_thinking_modes",
                                                                      ("keep",))),
                                  "capabilities": svc.capabilities(), "supervisor": svc.supervisor,
                                  "engine_stale": svc.engine_stale,
                                  **({"copies": svc.engine.copies_view()} if hasattr(svc.engine, "copies_view") else {}),
                                  # PLAN-ctx-overalloc-notice: whether this run's context is over-allocated (the
                                  # config is never refused for it, it is flagged) and the two figures the
                                  # Monitor's red notice shows - need against room, the red tail's own values.
                                  # The flag is always there (false when the engine reports no whole-context
                                  # figure or the RAM cannot be read); the figures ride it when there are some
                                  # (int-14e: named context_unbacked on the 1.4 line - p3-force UPDATE 1,
                                  #  D-041, retired the over_allocated key for the load's report, overallocated)
                                  "context_unbacked": bool(ub and ub["bytes"] > 0),
                                  **({"unbacked_need_bytes": ub["need"],
                                      "unbacked_room_bytes": ub["room"]} if ub else {})})
            elif path == "/api/context":
                # the dashboard's Context size: the range, the measured cost of the current size, a reload's state
                if self._authorized():
                    self._json(200, svc.context_limits())
            elif path == "/api/thinking-budget":
                if self._authorized():
                    self._json(200, svc.think_budget_info())
            elif path == "/api/port":
                # the dashboard's Port: where the server listens, and whether a new one applies at once
                if self._authorized():
                    self._json(200, svc.port_info())
            elif path == "/api/network":
                # the dashboard's Network: the client networks answered, and the low-priority idle grace
                if self._authorized():
                    self._json(200, svc.network_info())
            elif path == "/api/turbo":
                # the Turbo button (Settings > Chat defaults): on or off, and what it would change in the engine
                if self._authorized():
                    self._json(200, svc.turbo_info())
            elif path == "/api/turbo/options":
                # the live per-request Turbo (PLAN-turbo-live): the model's global setting (the control panel's),
                # what the app's own chats without their own `turbo` run with (PLAN-p124s) - changes apply at
                # once, no config rewrite
                if self._authorized():
                    self._json(200, {"turbo": dict(svc.turbo_default) if svc.turbo_default else None,
                                     "turbo_skip": svc.turbo_skip_supported(),   # (PLAN-p5: false only where the
                                     # engine leaves skip off - the page hides the Skip control on that)
                                     # PLAN-p6-turbo (DET-6): whether this model's config makes Turbo available -
                                     # false hides the chat's bolt and the panel's rows, and a request that asks
                                     # anyway is refused (check_request's 400)
                                     "available": svc.turbo_available(),
                                     **({"supported": False} if svc.no_live_turbo() else {})})
            elif path == "/api/quality":
                # the "Speed and accuracy" page (PLAN-settings-quality-page-1): the rounding/Turbo table
                # (config/quality.toml) with this server's values and card class - read-only; changing a
                # value from the page is part 2 (the rows say where to set it)
                if self._authorized():
                    self._json(200, svc.quality_info())
            elif path == "/api/models":
                # the Models page: the configs the setup wrote, the running one, each one's engine settings
                if self._authorized():
                    self._json(200, svc.models_info())
            elif path == "/api/savings":
                # the sidebar's Saved: what the model's own API would have charged for the same tokens, per model
                if self._authorized():
                    self._json(200, svc.savings.report() if svc.savings is not None else {"usd": None, "models": []})
            elif path == "/api/update":
                # About > Updates: the latest release (GitHub, cached six hours; ?force=1 asks now) and whether this
                # folder can update itself
                if self._authorized():
                    self._json(200, svc.updater.check(force="force=1" in self.path))
            elif path == "/api/report":
                # the dashboard's Copy report: what an issue needs (the run config's secrets left out)
                if self._authorized():
                    body = svc.report().encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/plain; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
            elif path == "/status":
                if not self._authorized():   # (it carries `tail`: the last 600 characters written)
                    return
                with svc.status_lock:
                    s = dict(svc.status)
                    answering = svc.latest_request in svc.current_requests
                now = time.time()
                if s.get("busy"):
                    s["elapsed_s"] = round(now - s["started"], 1)
                    if answering:
                        s["tokens_per_s"] = round(svc._tok_s(), 1)
                        s["tokens_per_s_mean"] = round(svc._tok_s_mean(), 1)
                s.pop("started", None)
                self._json(200, s)
            elif path in ("/v1/models", "/models"):
                if self._authorized():
                    loaded = not hasattr(svc.engine, "alive") or svc.engine.alive()
                    model = {"id": svc.model, "object": "model", "owned_by": "saguaro",
                             "status": {"value": "loaded" if loaded else "unloaded"},
                             "meta": {"n_ctx": svc.engine.max_context},
                             # (the same capacity under the name generic OpenAI-compatible
                             # clients read on a model listing: DeepSeek Harness's pi-ai discovery,
                             # open-webui, llama.cpp's server clients, ... - n_ctx stays above;
                             # no max_output_tokens: a client asking for the whole context as output gets a 400)
                             "context_length": svc.engine.max_context,
                             # (videos: the llama.cpp encoder's - GLM's; DeepSeek's encoder reads pictures only)
                             "architecture": {"input_modalities": ["text"] if not svc.reads_images else
                                              ["text", "image", "video"] if isinstance(svc.vision, Vision) else
                                              ["text", "image"],
                                              "output_modalities": ["text"]}}
                    if svc.aliases:                       # F11 (QFN #297): the aliases, each listed under its own
                        model["aliases"] = list(svc.aliases)   # id - they are the loaded model's own names
                    data = [model, *({**model, "id": x, "alias_of": svc.model} for x in svc.aliases)]
                    self._json(200, {"object": "list", "data": data if loaded or svc.unloaded else []})
            elif path == "/props":
                if self._authorized():
                    self._props()
            elif path == "/slots":
                if self._authorized():
                    loaded = not hasattr(svc.engine, "alive") or svc.engine.alive()
                    with svc.status_lock:
                        busy = bool(svc.status.get("busy"))
                    n_slots = max(1, int(getattr(svc.engine, "multi", 0) or 0))
                    with svc.status_lock:
                        active = svc.active
                    slots = [{"id": i, "n_ctx": svc.engine.max_context,
                              "is_processing": busy if n_slots == 1 else i < active} for i in range(n_slots)]
                    self._json(200, slots if loaded else [])
            elif path == "/v1/status":
                if self._authorized():
                    self._json(200, svc.v1_status())
            elif path == "/v1/strata/stream":
                if self._authorized():
                    self._job_get()
            else:
                self._err(errors.NOT_FOUND, "not found")

        def _foreign_page(self) -> bool:
            """A browser page on another site (its Origin neither this server nor in cors_origins): it can post a
            text/plain body with no CORS preflight (CSRF), so it is refused before anything runs.  curl and the SDKs
            send no Origin."""
            origin = self.headers.get("Origin")
            if not origin or origin.split("://", 1)[-1] == self.headers.get("Host", "") or self._cors_allow():
                return False
            self._err(errors.PERMISSION, "requests from other web pages are refused (the config's cors_origins "
                                         "lists the pages allowed)")
            return True

        def _fail(self, kind, message, status=None):
            """An error as JSON, while nothing was sent; once an answer has begun (a stream), only the log has it.
            The body is serve/errors.py's envelope for the kind (PLAN-p5-errors-envelope)."""
            if self.answer_started:
                print(f"[saguaro] request failed mid-answer: {message}", file=sys.stderr, flush=True)
                self.close_connection = True
                return
            self._err(kind, message, status)

        def _shutdown_503(self, message):
            """The server is stopping (PLAN-shutdown-inflight): a request its stop cut - or one still waiting - gets
            a 503 that says so, with a Retry-After the client may honour against the next start.  Never a 400:
            nothing was wrong with the request.  Once an answer has begun (a stream), only the log has it, as _fail.
            The body is the ERR-7 envelope (serve/errors.py)."""
            if self.answer_started:
                print(f"[saguaro] request ended by the stop: {message}", file=sys.stderr, flush=True)
                self.close_connection = True
                return
            self._err(errors.MODEL_LOADING, message, retry_after=5)

        def do_POST(self):
            if not self._authorized() or self._foreign_page():
                return
            path = self.path.split("?")[0].rstrip("/")   # issue #55: Claude Code posts /v1/messages?beta=true
            try:
                if path in ("/models/load", "/models/unload"):
                    self._llamacpp_model(path.rsplit("/", 1)[1])
                    return
                if path.startswith("/v1/responses/") and path.endswith("/cancel"):
                    self._response_cancel(path)
                    return
                if path in ("/api/show", "/api/pull", "/api/pull/cancel", "/api/delete", "/api/chat", "/api/generate"):
                    self._mapi_post(path)
                    return
                if path == "/settings":
                    self._settings()
                    return
                if path == "/v1/strata/cancel":
                    self._job_cancel()
                    return
                if path == "/v1/cache/clear":
                    self._cache_clear()
                    return
                if path.startswith("/slots/") and len(path) > 7:
                    self._slot_file(path[7:])            # POST /slots/<0|auto>?action=save|restore (below)
                    return
                # under a supervisor (llama-swap: it starts, stops and switches the models, and owns their configs):
                # what would restart this server, move it or rewrite a config is refused - said, not attempted
                # (F7: /api/savings/live is NOT here - the live-prices switch needs no restart: it applies at once,
                #  and its choice is kept in the savings ledger file, which the server itself owns)
                if svc.supervisor and path in ("/api/port", "/api/network", "/api/update", "/api/models/settings",
                                               "/api/models/switch", "/api/models/delete", "/api/models/leftovers",
                                               "/api/context", "/api/turbo", "/api/pull", "/api/delete"):
                    self._body()
                    self._err(errors.CONFLICT,
                              f"this server runs under {svc.supervisor}, which starts, stops and switches the "
                              f"models and owns their configs: {path} would restart this server, move it or "
                              f"rewrite a config it owns, so it is refused here - make that change in "
                              f"{svc.supervisor}, not through this server")
                    return
                if path == "/api/context":
                    self._context()
                    return
                if path.startswith("/api/conversations/") and path.endswith("/priority"):
                    # (task f1) the Monitor's H/N/L control: this conversation's own queue priority override,
                    #  keyed by the id its Conversations row shows.  API key like every POST here (the check at
                    #  the door); a level that is not one of the three: the same 400 a request's "priority"
                    #  gets; an id the Monitor does not show (never seen, or gone from the cache): 404.  And
                    #  (W3) the key's ceiling caps it like a request's own level: a key may not raise a
                    #  conversation above the level it may not be asked past; the answer carries the level it
                    #  was allowed, so the control shows the truth and can say why
                    cid = path[len("/api/conversations/"):-len("/priority")]
                    try:
                        req = json.loads(self._body() or b"{}")
                        ceiling, label = self._key_prio_cap()
                        out = svc.set_conv_priority(cid, req.get("priority") if isinstance(req, dict) else None,
                                                    ceiling=ceiling, key_label=label)
                    except (TypeError, ValueError) as e:
                        self._err(errors.INVALID_REQUEST, str(e))
                        return
                    if out is None:
                        self._err(errors.NOT_FOUND, f"no conversation {cid} in the cache")
                        return
                    self._json(200, out)
                    return
                if path == "/api/port":
                    self._port()
                    return
                if path == "/api/network":
                    self._network()
                    return
                if path == "/api/thinking-budget":
                    body = self._body()
                    if not self._own_page("the thinking budget can be changed"):
                        return
                    try:
                        req = json.loads(body or b"{}")
                        out = svc.set_think_budget(req.get("budget") if isinstance(req, dict) else None)
                    except (TypeError, ValueError, OSError) as e:
                        self._err(errors.INVALID_REQUEST, str(e))
                        return
                    self._json(200, out)
                    return
                if path == "/api/update":
                    self._update()
                    return
                if path == "/api/turbo":
                    self._turbo()
                    return
                if path == "/api/turbo/options":
                    self._turbo_options()
                    return
                if path in ("/api/models/settings", "/api/models/switch", "/api/models/delete", "/api/models/leftovers"):
                    self._models(path.rsplit("/", 1)[1])
                    return
                if path == "/api/savings/reset":
                    # it clears every model's count: the app's own page only
                    self._body()
                    if not self._own_page("the savings can be reset"):
                        return
                    if svc.savings is None:
                        self._err(errors.INVALID_REQUEST, "nothing is counted here")
                        return
                    svc.savings.reset()
                    self._json(200, svc.savings.report())
                    return
                if path == "/api/savings/prices":
                    # Settings > Savings: a model's API prices ({"model", "price": {input, cached, output} or null:
                    # the built-in ones}); every total is counted again with them - the app's own page only
                    body = self._body()
                    if not self._own_page("the prices can be changed"):
                        return
                    try:
                        req = json.loads(body or b"{}")
                        if svc.savings is None:
                            raise ValueError("nothing is counted here")
                        if not isinstance(req, dict):
                            raise ValueError("the request body must be a JSON object")
                        svc.savings.set_price(req.get("model"), req.get("price"))
                    except (TypeError, ValueError) as e:
                        self._err(errors.INVALID_REQUEST, str(e))
                        return
                    self._json(200, svc.savings.report())
                    return
                if path == "/api/savings/live":
                    # Settings > Savings: fetch the API prices from OpenRouter once a day, or keep to the shipped
                    # table ({"live": true|false}); applied at once, and the choice saved where the next start keeps
                    # it - the run config, or under a supervisor the savings ledger file (serve/savings.py) -
                    # the app's own page only
                    body = self._body()
                    if not self._own_page("live prices can be turned on"):
                        return
                    try:
                        req = json.loads(body or b"{}")
                        if svc.savings is None:
                            raise ValueError("nothing is counted here")
                        if not isinstance(req, dict) or not isinstance(req.get("live"), bool):
                            raise ValueError('the request body must be {"live": true} or {"live": false}')
                        svc.savings.set_live(req["live"])
                    except (TypeError, ValueError) as e:
                        self._err(errors.INVALID_REQUEST, str(e))
                        return
                    self._json(200, svc.savings.report())
                    return
                req = json.loads(self._body() or b"{}")
                if not isinstance(req, dict):
                    raise ValueError("the request body must be a JSON object")
                if path in ("/v1/chat/completions", "/v1/responses", "/v1/messages"):
                    note_asker(svc, self.headers, self.client_address[0] if self.client_address else None,
                               req.get("model"))
                if path == "/api/tokens":                    # the context meter: a prompt's size, nothing run
                    self._json(200, svc.count_tokens(req))
                    return
                if path == "/tokenize":                      # llama.cpp's and vLLM's: a text's or a prompt's ids
                    self._json(200, svc.tokenize(req))
                    return
                if path == "/detokenize":
                    self._json(200, svc.detokenize(req))
                    return
                if path in ("/v1/chat/completions", "/v1/responses", "/v1/messages") and (svc.reloading() or svc.updater.busy()):
                    # a context change is reloading the model, or Saguaro is updating: say so, and when to try again
                    why = ("Saguaro is updating and starts again in a few minutes" if svc.updater.busy() else
                           "the model is reloading with a new context size; try again in a minute")
                    self._err(errors.MODEL_LOADING, why, retry_after=30)
                    return
                if path in ("/v1/chat/completions", "/v1/responses", "/v1/messages") and priority_reads_on():
                    apply_model_priority(req)                # (P4: strip a "glm:high" suffix so the model still
                    #  matches; P4-wire F3/G - behind SAGUARO_PRIORITY_READS, so off the id reaches the matcher and
                    #  the load-by-name switch exactly as it did before P4)
                if path in ("/v1/chat/completions", "/v1/responses", "/v1/messages") and not self._model_gate(req, path):
                    return                                 # (F11: the answer went out - a switch started, or the
                                                           #  refusal named the loaded model and said why)
                if path in ("/v1/chat/completions", "/v1/responses", "/v1/messages"):
                    # (a list of messages of the wrong shape: a 400 in plain words before anything reads it)
                    check_messages(req, "input" if path == "/v1/responses" else "messages")
                if path == "/v1/chat/completions":
                    self._openai(req)
                elif path == "/v1/responses":
                    self._responses(req)
                elif path == "/v1/messages":
                    self._anthropic(req)
                else:
                    self._err(errors.NOT_FOUND, "not found")
            except BadBody as e:
                self._fail(errors.INVALID_REQUEST, str(e), e.status)
            except RecursionError:
                # (R7: a body - or a tool-call argument string - nested past Python's recursion depth makes
                #  json.loads raise this: a 400 like any other malformed body, not a traceback in the log
                #  and a connection dropped without an answer)
                self._fail(errors.INVALID_REQUEST, "the request body is nested too deeply to read")
            except (JobError, StoreBusy) as e:
                st = getattr(e, "status", 503)
                self._fail(_job_error_kind(st), str(e), st)
            except ValueError as e:                          # (a ContextOverflow with its code: #432)
                if self.answer_started:
                    self._fail(errors.INVALID_REQUEST, str(e))
                elif _memory_refusal(e):
                    # (D-053 / D-038 / MEM-9: the engine's LAST RESORT memory refusal - raised only where nothing
                    #  could make the request viable - is still never answered as the request's fault: the engine
                    #  goes on, so it is the retryable ERR-7 503 carrying the numbers and the way out, never a 400.
                    #  tools/lint/err_lint.py keeps the kinds off the client-error side.)
                    self._fail(errors.MODEL_LOADING, str(e))
                elif svc.stopping and not isinstance(e, ContextOverflow):
                    # (PLAN-shutdown-inflight: the server's stop ended this request - its engine pipe closed under
                    #  it, or the engine's last word came with the STOP/QUIT: a 503 the client may retry, and the
                    #  reason in the log - never a 400 carrying the exception's text)
                    print(f"[saguaro] a request ended by the stop ({type(e).__name__}: {e})", file=sys.stderr, flush=True)
                    self._shutdown_503(svc.stop_why or "the server is shutting down")
                else:
                    self._json(400, errors.from_exception(e))
            except EngineDied as e:
                if svc.stopping:
                    # (the server's own stop cut it - EngineStopped - or its engine pipe closed under it: a 503 that
                    #  says the server is shutting down, with a Retry-After; not "; the next request restarts it",
                    #  for here there is no next request)
                    self._shutdown_503(str(e))
                else:
                    self._fail(errors.MODEL_LOADING, f"{e}; the next request restarts it")
            except WaitExpired as e:
                # (ERR-10 / SCHED-11: the client's own deadline ran out while it waited - a 503 that says
                #  wait_expired and that the client may retry; nothing failed.  Mid-stream on a route without an
                #  error event of its own the log has it, as _fail does.)
                if self.answer_started:
                    print(f"[saguaro] request ended by its wait deadline: {e}", file=sys.stderr, flush=True)
                    self.close_connection = True
                else:
                    self._json(503, errors.from_exception(e))
            except CardInUse as e:
                # (MEM-9 / D-038: a foreign process holds the card, on a path that cannot wait with heartbeats
                #  (image preparation, a load on request): the 503 says so - a request's own wait is
                #  Service._ensure_engine)
                self._json(503, errors.envelope(errors.MODEL_LOADING, e))
            except (KeyError, TypeError, AttributeError, IndexError) as e:
                # a field of the wrong shape (Strata: a 400 with the traceback in the log, not a dropped connection)
                traceback.print_exc()
                self._fail(errors.INVALID_REQUEST, f"malformed request ({type(e).__name__}: {e})")

        def _slot_file(self, slot_id: str):
            """POST /slots/<0|auto>?action=save|restore {"filename": NAME} - llama-server's disk-session API (the
            server half of Strata PR #9483): the conversation the engine holds is written to, or read back from,
            --slot-save-path/NAME between two requests.  The QFN driver's session_file (serve/qfn_engine.py) sends the
            engine's SAVE / RESTORE lines and reads SAVED / RESTORED / SERR; an engine without them (the line driver,
            the mock) or running parallel requests - the QFN engine refuses session files with --batch, and this tree
            has no BSAVE / BRESTORE for its slots - is told 501 without a line being sent.  A request in flight is
            waited for first (the FIFO), then 503; an engine ended between requests (an idle unload, /models/unload)
            gets the same 503 - the next request starts it again.  Nothing is written without --slot-save-path: the
            feature is off by default."""
            from serve import qfn_engine as QE

            def error(kind, message, status=None):
                self._err(kind, message, status)

            action = (parse_qs(urlsplit(self.path).query).get("action") or [""])[0]
            try:
                req = json.loads(self._body() or b"{}")
            except ValueError:
                error(errors.INVALID_REQUEST, "the request body must be a JSON object")
                return
            if not isinstance(req, dict):
                error(errors.INVALID_REQUEST, "the request body must be a JSON object")
                return
            if not svc.slot_save_path:
                error(errors.INVALID_REQUEST,
                      "slot save/restore is disabled (start the server with --slot-save-path DIR)", 501)
                return
            if not hasattr(svc.engine, "session_file"):
                error(errors.INVALID_REQUEST,
                      "slot save/restore is not available with this engine (only the QFN engine writes session files)",
                      501)
                return
            if int(getattr(svc.engine, "batch", 0) or 0):
                error(errors.INVALID_REQUEST,
                      'slot save/restore is not available with parallel requests ("parallel" / --batch)', 501)
                return
            if slot_id not in ("0", "auto"):
                error(errors.INVALID_REQUEST, "this server has one slot: 0")
                return
            if action not in ("save", "restore"):
                error(errors.INVALID_REQUEST, "action must be save or restore")
                return
            why = slot_filename_problem(req.get("filename"))
            if why:
                error(errors.INVALID_REQUEST, why)
                return
            filename = req["filename"]
            path = os.path.join(svc.slot_save_path, filename)
            if action == "restore" and not os.path.isfile(path):
                error(errors.NOT_FOUND, f"no session file {filename}")
                return
            if not svc.fifo.acquire(timeout=SLOT_FILE_WAIT_S):
                error(errors.MODEL_LOADING, "a request is still running; try again when it has finished")
                return
            try:
                if hasattr(svc.engine, "alive") and not svc.engine.alive():
                    # ended between requests (an idle unload, /models/unload - Service.unload closes the engine
                    # holding this FIFO, so never mid-exchange): the driver's write would meet proc = None, so
                    # answer the dead engine's 503 instead - the next request starts the engine again
                    out = (503, errors.envelope(errors.MODEL_LOADING,
                                                "the engine is not running; the next request restarts it"))
                else:
                    r = svc.engine.session_file(action, path)
                    out = ((200, {"id_slot": 0, "filename": filename, "n_saved": r["tokens"], "n_written": r["bytes"],
                                  "timings": {"save_ms": r["ms"]}}) if action == "save" else
                           (200, {"id_slot": 0, "filename": filename, "n_restored": r["tokens"], "n_read": r["bytes"],
                                  "timings": {"restore_ms": r["ms"]}}))
            except QE.SessionRefused as e:                 # the engine refused or failed the file and is still in step
                #  the engine's SERR category to the closed set: invalid -> ERR-2, storage -> ERR-11 (507),
                #  io -> ERR-11 (500); memory (503) travels as ERR-7 - the set's only retryable non-deadline
                #  503 (REPORT-p5-errors-envelope.md's open question: the SPEC has no kind of its own for it)
                k = {"invalid": errors.INVALID_REQUEST, "storage": errors.STORAGE_FULL,
                     "memory": errors.MODEL_LOADING, "io": errors.STORAGE_ERROR}[e.kind]
                body = errors.envelope(k, e, published=True) if e.published else errors.envelope(k, e)
                out = (e.status, body)
            except (QE.EngineDied, EngineDied) as e:
                out = (503, errors.envelope(errors.MODEL_LOADING, f"{e}; the next request restarts it"))
            except ValueError as e:
                out = (400, errors.from_exception(e))
            finally:
                svc.fifo.release()
            self._json(out[0], out[1])

        def _cache_clear(self):
            """POST /v1/cache/clear - Basalt #2576's shape (merged upstream; the ops idea for the long-running
            serve): empty the conversation cache while the engine runs.  Off without SAGUARO_CACHE_CLEAR_API=1
            (501 naming the switch, like the disk-session API without --slot-save-path); on, the answer is what
            Service.clear_conversation_cache emptied - the Conversations rows and the sessions' records - plus
            the two figures that are the ENGINE's to give (in_flight: rows kept because a turn is running;
            engine_held: conversations the engine still held at the clear - the slots' K/V goes on the engine's
            idle policy and its session folder on its cap; there is no wire command from here to force either).
            A body, if the client sends one, is read and set aside: the call takes no fields."""
            if os.environ.get("SAGUARO_CACHE_CLEAR_API") != "1":
                self._err(errors.INVALID_REQUEST,
                          "the cache clear API is disabled (set SAGUARO_CACHE_CLEAR_API=1 to enable it)", 501)
                return
            self._body()
            self._json(200, svc.clear_conversation_cache())

        def _props(self):
            model = parse_qs(urlsplit(self.path).query).get("model", [svc.model])[0]
            if model_api.name_key(model) not in {model_api.name_key(n) for n in svc.model_names()}:
                self._err(errors.NOT_FOUND, "model not found")   # (F11: the loaded model's own names)
                return
            if hasattr(svc.engine, "alive") and not svc.engine.alive() and not svc.unloaded:
                self._err(errors.MODEL_LOADING, "the engine is not running")
                return
            defaults = {**svc.sampling_defaults, **svc.shared}
            names = {"repetition_penalty": "repeat_penalty", "penalty_last_n": "repeat_last_n"}
            params = {names.get(k, k): v for k, v in defaults.items()
                      if k in ("temperature", "top_p", "top_k", "min_p", "seed", "repetition_penalty",
                               "presence_penalty", "frequency_penalty", "penalty_last_n")}
            params["n_predict"] = svc.shared.get("max_tokens", -1)
            props = {"default_generation_settings": {"n_ctx": svc.engine.max_context, "params": params},
                     "total_slots": max(1, int(getattr(svc.engine, "multi", 0) or 0)), "model_alias": svc.model, "chat_template": svc.template.source,
                     "modalities": {"vision": svc.reads_images}, "models_autoload": False,
                     "is_sleeping": False}
            if getattr(svc.engine, "model_path", None):
                props["model_path"] = svc.engine.model_path
            version = getattr(svc.engine, "info", {}).get("version")
            if version:
                props["build_info"] = "Strata " + str(version)
            self._json(200, props)

        def _own_page(self, what) -> bool:
            """Only JSON (a form or a "simple" cross-site request can't send it without a CORS preflight, which this
            server grants only to the config's cors_origins and only on /v1/*) and no foreign Origin: a web page
            elsewhere must not change settings or run tools."""
            if not self.headers.get("Content-Type", "").startswith("application/json"):
                self._err(errors.INVALID_REQUEST, "send application/json", 415)
                return False
            origin = self.headers.get("Origin")
            if origin and origin.split("://", 1)[-1] != self.headers.get("Host", ""):
                self._err(errors.PERMISSION, f"{what} only from Saguaro's own page")
                return False
            return True

        def _key_prio_cap(self):
            """(W3) The ceiling of the key that authenticated this request and what the cap log calls it:
            (max_priority, label) - (None, None) with no key entry behind the request (no key configured, or a
            plain key with no fields of its own), which is g9's rule saying nothing may be capped.  The label is
            the key's name, or a short hash of it when it has none - never the key."""
            e = getattr(self, "_auth_key", None)
            if not e:
                return None, None
            return e.get("max_priority"), (e.get("name") or logctx.key_print(e["key"]))

        def _priority_header(self, req: dict):
            """The X-Saguaro-Priority header onto the request (R122): Service.check_request reads it together with
            the body's own "priority" - the body wins - and a bad value of either is the 400.  And the key that
            authenticated this request (1.2.5): its default priority, its ceiling and its name, which check_request
            applies under the body and the header - `_api`, `_priority_header` and these are the server's own fields."""
            h = self.headers.get("X-Saguaro-Priority")
            if h is not None:
                req["_priority_header"] = h
            e = getattr(self, "_auth_key", None)
            if e:
                for src, dst in (("priority", "_key_priority"), ("max_priority", "_key_max_priority"),
                                 ("name", "_key_name")):
                    if e.get(src) is not None:
                        req[dst] = e[src]
                # what the cap log calls the key: its name, or a short hash of it when it has none - never the key
                req["_key_label"] = self._key_prio_cap()[1]

        def _max_wait_header(self, req: dict):
            """The X-Saguaro-Max-Wait header onto the request (SCHED-11): Service.check_request reads it together
            with the body's own "max_wait_s" - the body wins - and a bad value of either is the 400.  The client's
            deadline for its waits (ERR-10's wait_expired when it runs out); the server sets no deadline of its own
            (D-009)."""
            h = self.headers.get("X-Saguaro-Max-Wait")
            if h is not None:
                req["_max_wait_header"] = h
        def _rank_header(self, req: dict):
            """The X-Saguaro-Rank header onto the request (P5 item 4, SCHED-4 / D-035): Service.check_request reads
            it together with the body's own "rank" - the body wins - and a bad value of either is the 400.  And
            the key that authenticated this request: its rank ceiling ("max_rank", P5 item 4), which check_request
            applies under the body and the header - `_rank_header` is the server's own field, like
            `_priority_header`.  A client may lower its rank with either, never raise it above the ceiling."""
            h = self.headers.get("X-Saguaro-Rank")
            if h is not None:
                req["_rank_header"] = h
            e = getattr(self, "_auth_key", None)
            if e and e.get("max_rank") is not None:
                req["_key_max_rank"] = e["max_rank"]

        def _client_meta(self, req: dict):
            """PLAN-conv-titles step 1: the client's identity fields - the session headers and the body's
            prompt_cache_key / user / metadata.* (client_identity) - onto the request as `_client_meta`, the
            server's own field like `_api` and `_cid`.  Service.run reads it when the conversation opens: it
            names the row and, with SAGUARO_LOG_CLIENT_META=1, is logged once per NEW conversation.  Never the
            prompt's text, and nothing here changes what the engine reads or answers."""
            req["_client_meta"] = client_identity(self.headers, req)

        def _context(self):
            # It reloads the model for every client, so only the app's own page may ask for it
            body = self._body()
            if not self._own_page("the context size can be changed"):
                return
            try:
                req = json.loads(body or b"{}")
                n = int(req.get("max_context")) if isinstance(req, dict) else 0
                reload = svc.set_context(n)
            except driver.CardsHeld as e:
                self._err(errors.MODEL_LOADING, str(e), retry_after=60)
                return
            except (TypeError, ValueError) as e:
                self._err(errors.INVALID_REQUEST, str(e))
                return
            self._json(202, {"reload": reload})

        def _port(self):
            # It moves the server for every client, so only the app's own page may ask for it
            body = self._body()
            if not self._own_page("the port can be changed"):
                return
            try:
                req = json.loads(body or b"{}")
                n = int(req.get("port")) if isinstance(req, dict) else 0
                out = svc.set_port(n)
            except (TypeError, ValueError, OSError) as e:
                self._err(errors.INVALID_REQUEST, str(e))
                return
            self._json(202, out)

        def _network(self):
            # It changes which clients the server answers, for everyone: only the app's own page
            body = self._body()
            if not self._own_page("the network settings can be changed"):
                return
            try:
                req = json.loads(body or b"{}")
                if not isinstance(req, dict):
                    raise ValueError("the request body must be a JSON object")
                if "allow" not in req and "priority_idle_s" not in req:
                    raise ValueError('send "allow" (the networks answered, [] for every client) '
                                     'or "priority_idle_s" (the idle grace in seconds)')
                out = {}
                if "allow" in req:
                    out.update(svc.set_allow(req.get("allow")))
                if "priority_idle_s" in req:
                    out.update(svc.set_priority_idle(req.get("priority_idle_s")))
            except (TypeError, ValueError, OSError) as e:
                self._err(errors.INVALID_REQUEST, str(e))
                return
            self._json(200, out)

        def _models(self, what: str):
            # They change which model runs, or how, for every client: only the app's own page
            body = self._body()
            if not self._own_page("models can be changed"):
                return
            try:
                req = json.loads(body or b"{}")
                if not isinstance(req, dict):
                    raise ValueError("the request body must be a JSON object")
                if what == "switch":
                    out = svc.switch_model(req.get("file"))
                    self._switch_log("Models page", req.get("file"), out["to"])
                elif what == "delete":
                    out = svc.delete_model(req.get("file"), bool(req.get("files")), bool(req.get("dry_run")),
                                           req.get("then"))
                elif what == "leftovers":
                    out = svc.delete_leftover(req.get("path"))
                else:
                    out = svc.model_settings(req.get("file"), req.get("settings") or {}, bool(req.get("dry_run")))
            except driver.CardsHeld as e:
                self._err(errors.MODEL_LOADING, str(e), retry_after=60)
                return
            except (TypeError, ValueError, OSError) as e:
                self._err(errors.INVALID_REQUEST, str(e))
                return
            self._json(200 if what in ("delete", "leftovers") and not out.get("deleting")
                       or (what == "settings" and req.get("dry_run")) else 202, out)

        def _turbo(self):
            # It changes the engine's settings (and restarts it) for every client: only the app's own page
            body = self._body()
            if not self._own_page("Turbo can be switched"):
                return
            try:
                req = json.loads(body or b"{}")
                if not isinstance(req, dict) or not isinstance(req.get("on"), bool):
                    raise ValueError('send {"on": true} or {"on": false}')
                out = svc.set_turbo(req["on"])
            except driver.CardsHeld as e:
                self._err(errors.MODEL_LOADING, str(e), retry_after=60)
                return
            except (TypeError, ValueError, OSError) as e:
                self._err(errors.INVALID_REQUEST, str(e))
                return
            self._json(202 if out.get("restarting_now") else 200, out)

        def _turbo_options(self):
            # The live per-request Turbo (PLAN-turbo-live): the model's global options in the control panel.  It
            # changes what the app's own chats without their own `turbo` run with (PLAN-p124s: API requests run
            # exact unless they ask) - engine state only: applied at once, no config rewrite, and it works under
            # llama-swap
            body = self._body()
            if not self._own_page("Turbo's options can be changed"):
                return
            try:
                req = json.loads(body or b"{}")
                if not isinstance(req, dict) or "turbo" not in req:
                    raise ValueError('send {"turbo": {"drop": N, "skip": "off"|"ssd"|"ram"}} or {"turbo": null}')
                out = svc.set_turbo_default(req.get("turbo"))
            except (TypeError, ValueError, OSError) as e:
                self._err(errors.INVALID_REQUEST, str(e))
                return
            print("[saguaro] live Turbo for this model: "
                  + (f"drop {out['drop']}, skip {out['skip']}" if out else "off")
                  + " (the app's own chats without their own, from the next one)", flush=True)
            self._json(200, {"turbo": out})

        def _update(self):
            # It replaces the server's files and restarts it for every client: only the app's own page
            self._body()
            if not self._own_page("an update can be started"):
                return
            try:
                state = svc.updater.start(svc)
            except ValueError as e:
                self._err(errors.INVALID_REQUEST, str(e))
                return
            self._json(202, {"update": state})

        def _settings(self):
            # They change what every client gets, so only the app's own page may set them
            body = self._body()
            if not self._own_page("settings can be changed"):
                return
            try:
                req = json.loads(body or b"{}")
                shared = svc.set_shared(req.get("defaults") if isinstance(req, dict) else None)
            except ValueError as e:
                self._err(errors.INVALID_REQUEST, str(e))
                return
            print("[saguaro] other apps now use the Chat settings: " + ", ".join(f"{k}={v}" for k, v in shared.items())
                  if shared else "[saguaro] other apps use their own settings again", flush=True)
            self._json(200, {"shared": bool(shared), "defaults": shared})

        def _sse(self):
            # token frames are small and flushed as they come; Nagle would otherwise hold one
            # for the peer's delayed ACK (~40 ms) on its way to the client.
            try:
                import socket
                self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except OSError:
                pass
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()

        def _responses(self, req):
            owner = self._response_owner()
            try:
                previous = req.get("previous_response_id")
                if previous is not None:
                    if not isinstance(previous, str) or not previous:
                        raise ValueError("previous_response_id must be a nonempty string")
                    stored = self._response_lookup(owner, previous)
                    if stored["response"]["status"] not in ("completed", "incomplete"):
                        raise JobError(409, "previous response is not a completed or incomplete generation")
                    added = req.get("input", [])
                    if isinstance(added, str):
                        added = [{"role": "user", "content": added}]
                    if not isinstance(added, list):
                        raise ValueError("input must be a string or array of input items")
                    req = {**req, "input": stored["input"] + stored["response"]["output"] + added}
            except KeyError:
                return self._err(errors.NOT_FOUND, "previous_response_id: stored response not found")
            sampling = normalize_request(req)
            validation = sampling.pop("_response_validation")
            history = input_items(req["input"]) if req.get("store") else None
            sampling = svc.with_shared(sampling, "openai")
            sampling["_api"] = "openai"
            sampling["_responses"] = True
            sampling["_cid"] = "resp-" + uuid.uuid4().hex[:24]   # (R122: the live state can name this request)
            self._priority_header(sampling)
            self._max_wait_header(sampling)                      # (SCHED-11: the client's deadline for its waits)
            self._rank_header(sampling)                          # (P5 item 4: the X-Saguaro-Rank header + the key's ceiling)
            # (PLAN-conv-titles: the client's identity fields - read off the request as sent: normalize_request
            #  drops prompt_cache_key / metadata, and the headers are the handler's)
            sampling["_client_meta"] = client_identity(self.headers, req)
            svc.check_request(sampling)
            if req.get("background"):
                initial = new_response(svc.model, req, status="queued")
                work = lambda cancel, rid: self._response_work(req, sampling, history, validation, owner, cancel, rid, False)
                svc.response_jobs.store = svc.responses
                out = svc.response_jobs.submit(owner, initial, history, work)
                if req.get("stream"):
                    return self._background_stream(owner, out["id"])
                return self._json(200, out)
            cancel = threading.Event()
            watch_client(self, cancel)
            events = self._response_work(req, sampling, history, validation, owner, cancel)
            try:
                if not req.get("stream"):
                    return self._collect_wait(lambda: response_collect(events), "responses", cancel,
                                              lambda: self._cid_paused(sampling),
                                              waited=lambda: self._cid_waited(sampling),
                                              code_of=lambda out: 500 if out["status"] == "failed" else 200)
                first = next(events)
                self._sse()
                for item in itertools.chain([first], events):
                    if item is None:
                        self.wfile.write(b": keep-alive\n\n")
                    else:
                        name, data = item
                        self.wfile.write(f"event: {name}\n".encode() + b"data: " +
                                         json.dumps(data, ensure_ascii=False).encode() + b"\n\n")
                    self.wfile.flush()
            except OSError:
                cancel.set()
                if not self.answer_started:
                    self._err(errors.ENGINE_FAULT, "could not prepare the response")
            finally:
                events.close()

        def _response_work(self, req, sampling, history, validation, owner, cancel, response_id=None, persist=True):
            sampling = dict(sampling)
            # Shared thinking defaults must be resolved by the same normalizer as request values.
            messages, tools, kw = openai_to_messages(sampling, inkling=getattr(svc.template, "inkling", False), glimmer=getattr(svc.template, "glimmer", False), mistral5=getattr(svc.template, "mistral5", False))
            max_new = int(sampling.get("max_completion_tokens") or sampling.get("max_tokens") or 0)
            events = None
            svc.embeddings.path = None
            try:
                if cancel.is_set():
                    raise ValueError("generation was cancelled before preparation")
                ids, thinking, max_new = svc.prepare(messages, tools, kw, max_new, cancel=cancel,
                                                     guard=svc._loop_guard_on(sampling))
                if kw.get("_prefill"):
                    sampling["_prefill"] = kw["_prefill"]
                sampling["_blocked"] = kw.get("_blocked")
                sampling["_think_resume"] = kw.get("_think_resume")
                if kw.get("_gen_tail"):
                    sampling["_gen_tail"] = kw["_gen_tail"]
                if kw.get("_img_keys"):                     # (the pictures' keys, as in run_with_mcp)
                    sampling["strata_img_keys"] = kw["_img_keys"]
                if kw.get("_turn") is not None:             # (PLAN-port-conv-reuse: the turn's messages)
                    sampling["_turn"] = kw["_turn"]
                sampling["_conv_label"] = kw.get("_conv_label")   # (the Monitor's conversation row: its first words)
                effective = {**svc.sampling_defaults, **svc.shared, **sampling}
                # B14 (nits-g3): the reply's Turbo label reads the level the run RESOLVED to (sampling's - what
                # the engine's line took), not the raw ask: the other dialects resolve in place, so a `true` ask
                # (the model's level) and a clamped dict ask both label what ran (DET-6: a lossy answer is never
                # mistaken for an exact one).  A request with no turbo field keeps no turbo key, as before.
                config = {**req, **{k: effective[k] for k in ("temperature", "top_p") if k in effective},
                          **({"turbo": sampling["turbo"]} if "turbo" in req else {})}
                run = svc.run(ids, thinking, tools, max_new, sampling, cancel)
                save = (lambda out: svc.responses.put(owner, out, history)) if req.get("store") and persist else None
                events = response_events(svc.model, config, run, len(ids), persist=save, response_id=response_id,
                                         validation=validation, cancel=cancel,
                                         waited=lambda: self._cid_waited(sampling))
                yield from events
            finally:
                if events is not None:
                    events.close()
                # A disconnect before the generator starts, or failed preparation, cannot run Service.run's cleanup.
                emb = getattr(svc.embeddings, "path", None)
                if emb:
                    Path(emb).unlink(missing_ok=True)

        def _openai(self, req):
            req = svc.with_shared(req, "openai")
            req["_api"] = "web" if req.get("strata_resume") is True else "openai"   # the Monitor's request table
            self._priority_header(req)
            self._max_wait_header(req)                           # (SCHED-11: the client's deadline for its waits)
            self._rank_header(req)                               # (P5 item 4: the X-Saguaro-Rank header + the key's ceiling)
            self._client_meta(req)                              # (PLAN-conv-titles: the client's identity fields)
            svc.check_request(req)                             # a bad sampling field or logit_bias: a 400, now
            messages, tools, kw = openai_to_messages(req, deepseek=getattr(svc.template, "deepseek", False), inkling=getattr(svc.template, "inkling", False), glimmer=getattr(svc.template, "glimmer", False), mistral5=getattr(svc.template, "mistral5", False))
            max_req = max_new = int(req.get("max_completion_tokens") or req.get("max_tokens") or 0)   # 0/-1: the rest
            use_mcp = req.get("strata_mcp") is True and svc.mcp is not None      # the web app's opt-in (serve/mcp.py)
            own = {t.get("name") for t in tools or []}
            if use_mcp:
                if not self._own_page("MCP tools can be used"):   # tools run with the user's rights on this PC
                    return
                svc.mcp.wait(10)                                  # servers still starting (only right after start)
                extra = svc.mcp.template_tools(exclude=own)       # the request's own tools win a name clash
                use_mcp = bool(extra)
                tools = (tools or []) + extra or None
            # (glimmer-video-bounds-144 item 1: the watch starts before the preparation, so a client that
            #  leaves during a picture or video decode is noticed there - prepare takes the cancel)
            cancel = threading.Event()
            if not (req.get("stream") and req.get("strata_resume") is True):   # (the web app's runs on, by design)
                watch_client(self, cancel)
            ids, thinking, max_new = svc.prepare(messages, tools, kw, max_new, cancel=cancel,
                                                 guard=svc._loop_guard_on(req))
            if kw.get("_prefill"):                             # a required tool call starts the answer
                req = {**req, "_prefill": kw["_prefill"]}
            req = {**req, "_blocked": kw.get("_blocked")}      # calls the loop guard blocks (Service.prepare)
            req = {**req, "_think_resume": kw.get("_think_resume")}
            if kw.get("_gen_tail"):                            # the reply's opening (gt=)
                req = {**req, "_gen_tail": kw["_gen_tail"]}
            if kw.get("_img_keys"):                            # (the pictures' keys, as in run_with_mcp)
                req = {**req, "strata_img_keys": kw["_img_keys"]}
            if kw.get("_turn") is not None:                     # (PLAN-port-conv-reuse: the turn's messages)
                req = {**req, "_turn": kw["_turn"]}
            req = {**req, "_conv_label": kw.get("_conv_label")}   # the Monitor's conversation row: its first words
            _debug_req("openai", req, messages, tools, max_new, thinking, len(ids))
            run = run_with_mcp(svc, svc.mcp, messages, tools, kw, ids, thinking, max_new, max_req, req, cancel,
                               {t["name"] for t in extra}) if use_mcp else None
            chunks = openai_chunks(svc, req, ids, thinking, tools, max_new, cancel, run=run)
            if not req.get("stream"):
                return self._collect_wait(lambda: openai_collect(chunks, logprobs=logprobs_asked(req) is not None),
                                          "openai", cancel, lambda: self._cid_paused(req),
                                          waited=lambda: self._cid_waited(req))
            if req.get("strata_resume") is True:
                # the web app: the answer runs on if the connection drops; the page reconnects to it by id
                first = next(chunks)
                job = StreamJob(first["id"], itertools.chain(
                    [first], carry_embeddings(svc.embeddings, getattr(svc.embeddings, "path", None), chunks)), cancel)
                jobs_put(job, svc.fifo.capacity)
                self._sse()
                self._stream_job(job, 0)
                return
            empty_chat_chunk = lambda: {"id": req.get("_cid") or "", "object": "chat.completion.chunk",
                                        "created": int(time.time()), "model": svc.model,
                                        "choices": [{"index": 0, "delta": {}, "finish_reason": None}]}
            self._sse()
            try:
                for c in wait_events(chunks, empty_chat_chunk, lambda: self._cid_waited(req)):
                    if c is None:
                        self.wfile.write(b": keep-alive\n\n")      # an SSE comment: clients ignore it
                    else:
                        self.wfile.write(b"data: " + json.dumps(c, ensure_ascii=False).encode() + b"\n\n")
                    self.wfile.flush()
                self.wfile.write(b"data: [DONE]\n\n")
            except OSError:
                cancel.set()                                 # client went away: stop the engine
                chunks.close()
            except EngineDied as e:                          # mid-stream: say so, then end the stream properly
                # (PLAN-shutdown-inflight: the server's stop cut it - no "the next request restarts it" for that)
                why = str(e) if svc.stopping else f"{e}; the next request restarts it"
                err = errors.envelope(errors.ENGINE_FAULT, why)
                self.wfile.write(b"data: " + json.dumps(err).encode() + b"\n\ndata: [DONE]\n\n")
            except WaitExpired as e:                          # ERR-10: the client's deadline ran out mid-stream
                err = errors.from_exception(e)                 # (the headers are sent, so it rides the stream,
                self.wfile.write(b"data: " + json.dumps(err).encode() + b"\n\ndata: [DONE]\n\n")   #  code and all)
            except ValueError as e:                          # the engine's ERR after the stream started: the
                err = errors.envelope(errors.ENGINE_FAULT, str(e))   # headers are sent, so no 400 now
                self.wfile.write(b"data: " + json.dumps(err).encode() + b"\n\ndata: [DONE]\n\n")

        def _stream_job(self, job: StreamJob, n: int):
            """A StreamJob's chunks from index n as SSE until it completes; a reader that goes away leaves it running."""
            job.reader(True)
            try:
                while True:
                    items, done = job.wait(n, 10.0)
                    if not items and not done:
                        self.wfile.write(b": keep-alive\n\n")
                    for c in items:
                        self.wfile.write(b"data: " + json.dumps(c, ensure_ascii=False).encode() + b"\n\n")
                    n += len(items)
                    self.wfile.flush()
                    if done and n >= len(job.items):
                        self.wfile.write(b"data: [DONE]\n\n")
                        self.wfile.flush()
                        return
            except OSError:
                return
            finally:
                job.reader(False)

        def _job_get(self):
            q = parse_qs(urlsplit(self.path).query)
            job = JOBS.get(q.get("id", [""])[0])
            if job is None:
                self._err(errors.NOT_FOUND, "no such answer (finished more than 15 minutes ago?)")
                return
            try:
                start = max(0, int(q.get("from", ["0"])[0]))
            except ValueError:
                start = 0
            self._sse()
            self._stream_job(job, start)

        def _job_cancel(self):
            body = self._body()
            if not self._own_page("answers can be stopped"):
                return
            try:
                jid = (json.loads(body or b"{}") or {}).get("id", "")
            except ValueError:
                jid = ""
            job = JOBS.get(jid)
            if job is not None:
                job.cancel.set()
            self._json(200, {"cancelled": job is not None})

        def _anthropic(self, req):
            req = svc.with_shared(req, "anthropic")
            req["_api"] = "anthropic"
            self._priority_header(req)
            self._max_wait_header(req)                           # (SCHED-11: the client's deadline for its waits)
            self._rank_header(req)                               # (P5 item 4: the X-Saguaro-Rank header + the key's ceiling)
            self._client_meta(req)                              # (PLAN-conv-titles: the client's identity fields)
            svc.check_request(req)                             # a bad sampling field: a 400, now
            messages, tools, kw = anthropic_to_messages(req, deepseek=getattr(svc.template, "deepseek", False), inkling=getattr(svc.template, "inkling", False), glimmer=getattr(svc.template, "glimmer", False), mistral5=getattr(svc.template, "mistral5", False))
            max_new = int(req.get("max_tokens") or 0)                  # 0/-1: the rest of the context
            # (glimmer-video-bounds-144 item 1: the watch starts before the preparation, so a client that
            #  leaves during a picture or video decode is noticed there - prepare takes the cancel)
            cancel = threading.Event()
            watch_client(self, cancel)
            ids, thinking, max_new = svc.prepare(messages, tools, kw, max_new, cancel=cancel,
                                                 guard=svc._loop_guard_on(req))
            if kw.get("_prefill"):                             # a required tool call starts the answer
                req = {**req, "_prefill": kw["_prefill"]}
            req = {**req, "_blocked": kw.get("_blocked")}      # calls the loop guard blocks (Service.prepare)
            req = {**req, "_think_resume": kw.get("_think_resume")}
            if kw.get("_gen_tail"):                            # the reply's opening (gt=)
                req = {**req, "_gen_tail": kw["_gen_tail"]}
            if kw.get("_img_keys"):                            # (the pictures' keys, as in run_with_mcp)
                req = {**req, "strata_img_keys": kw["_img_keys"]}
            if kw.get("_turn") is not None:                     # (PLAN-port-conv-reuse: the turn's messages)
                req = {**req, "_turn": kw["_turn"]}
            req = {**req, "_conv_label": kw.get("_conv_label")}   # the Monitor's conversation row: its first words
            _debug_req("anthropic", req, messages, tools, max_new, thinking, len(ids))
            req = {**req, "_cid": "anth-" + uuid.uuid4().hex[:24]}   # (R122: the live state can name this request)
            events = anthropic_events(svc, req, ids, thinking, tools, max_new, cancel)
            if not req.get("stream"):
                return self._collect_wait(lambda: anthropic_collect(events), "anthropic", cancel,
                                          lambda: self._cid_paused(req), waited=lambda: self._cid_waited(req))
            self._sse()
            try:
                for item in wait_events(events, lambda: ("ping", {"type": "ping"}),
                                        lambda: self._cid_waited(req)):
                    if item is None:
                        self.wfile.write(b": keep-alive\n\n")
                    else:
                        name, e = item
                        self.wfile.write(f"event: {name}\n".encode() + b"data: " +
                                         json.dumps(e, ensure_ascii=False).encode() + b"\n\n")
                    self.wfile.flush()
            except OSError:
                cancel.set()
                events.close()
            except EngineDied as e:                          # mid-stream: Anthropic's error event
                # (PLAN-shutdown-inflight: the server's stop cut it - no "the next request restarts it" for that)
                why = str(e) if svc.stopping else f"{e}; the next request restarts it"
                err = {"type": "error", "error": {"type": "api_error", "message": why}}
                self.wfile.write(b"event: error\ndata: " + json.dumps(err).encode() + b"\n\n")
            except WaitExpired as e:                          # ERR-10: the client's deadline ran out mid-stream
                err = {"type": "error", "error": {"type": "api_error", "message": str(e)}}
                self.wfile.write(b"event: error\ndata: " + json.dumps(err).encode() + b"\n\n")
            except ValueError as e:                          # the engine's ERR after the stream started
                err = {"type": "error", "error": {"type": "api_error", "message": str(e)}}
                self.wfile.write(b"event: error\ndata: " + json.dumps(err).encode() + b"\n\n")

    return Handler


SERVER_ENV = ("SAGUARO_ENGINE_STALL_S", "SAGUARO_REQUEST_QUIET_S", "SAGUARO_DRAIN_S", "SAGUARO_HTTP_BACKLOG",
              "SAGUARO_MAX_BODY_MIB", "SAGUARO_FAIR_SLICE_S", "SAGUARO_FAIR_READ_S", "SAGUARO_FAIR_READ_YIELD_S",
              "SAGUARO_DS4_KEEP_THINKING",
              "SAGUARO_SERVER_LOG", "SAGUARO_GLM_THINK_RESERVE", "SAGUARO_LOOP_GUARD",
              "SAGUARO_LOOP_GUARD_HESITATION", "SAGUARO_QUEUE_PING_S",
              "SAGUARO_LATE_CLOSE",
              "SAGUARO_PRIORITY_AGE_S", "SAGUARO_PRIORITY_IDLE_S", "SAGUARO_WAIT_EVENT_S", "SAGUARO_WAIT_SPACE_S",
              "SAGUARO_UPDATE_CHECK", "SAGUARO_PACK_TEMPLATE") + RESPONSE_ENV_KEYS + \
    ("SAGUARO_DS4_RESTORE_POINTS", "SAGUARO_DS4_RESTORE_TAIL")


def apply_server_env(cfg: dict) -> None:
    """The config's "env" entries this server reads itself (`--env` puts every setting there; the rest go to the
    engine): in effect before it starts."""
    global ENGINE_STALL_S, REQUEST_QUIET_S, DRAIN_S
    for k in SERVER_ENV:
        v = (cfg.get("env") or {}).get(k)
        if v is not None:
            os.environ[k] = str(v)
    # Settings > Network's low-priority idle grace: its own config key, applied when nothing set the variable
    # already (the environment or the config's "env" keep the lead, as they do over every server setting)
    if cfg.get("priority_idle_s") is not None and not os.environ.get("SAGUARO_PRIORITY_IDLE_S"):
        os.environ["SAGUARO_PRIORITY_IDLE_S"] = str(cfg["priority_idle_s"])
    ENGINE_STALL_S = _stall_seconds()
    REQUEST_QUIET_S = _quiet_seconds()
    DRAIN_S = _drain_seconds()
    Server.request_queue_size = _backlog()


def ds4_one_gpu_switch_note(cfg: dict, env: dict) -> str | None:
    """SAGUARO_DS4_STREAM_WIN / SAGUARO_DS4_LAND are the one-GPU decode path's switches, and that path is NVIDIA's (v1.1.27's stays on
    other cards).  Set by hand for DeepSeek on one AMD GPU they forced it on a card the path was not made for: decode 19
    -> 2 tok/s and a stalled answer (#1120).  The text to print at start for that case, else None.  Message only."""
    if models.family(cfg) != "deepseek" or cfg.get("backend") != "hip" or len(gpu_list(cfg)) > 1:
        return None
    on = [k for k in ("SAGUARO_DS4_STREAM_WIN", "SAGUARO_DS4_LAND") if str(env.get(k) or "").strip() not in ("", "0")]
    if not on:
        return None
    return ("[saguaro] NOTE: " + " and ".join(on) + (" is" if len(on) == 1 else " are") + " set, but the one-GPU decode "
            "path they belong to is NVIDIA's: it does not apply to one AMD GPU, where the default is the earlier "
            "decode path (the engine's line says so).  Forced on, they made decode much slower and stalled answers "
            "(#1120).  Remove them (and SAGUARO_DS4_STREAM_ZC) from the environment or the config's env to run as designed.")


def warn_tight_ram(arena_mib) -> None:
    """The model's experts live in RAM (INFO arena_mib, engine 0.1.10+).  With less than ~6 GB left beside them for the
    system, the engine and this server, Linux ends the engine mid-answer when memory runs out (issue #27) and Windows
    pages to disk; say so at start instead of after a lost answer."""
    if not isinstance(arena_mib, int) or arena_mib <= 0:
        return
    try:
        import psutil
        total = psutil.virtual_memory().total
    except Exception:  # noqa: BLE001 - psutil is optional here
        return
    left = total / 2**30 - arena_mib / 1024
    if left < 6:
        print(f"[saguaro] WARNING: RAM is tight - the model's experts take {arena_mib / 1024:.1f} GB of this PC's "
              f"{total / 2**30:.0f} GB, leaving {left:.1f} GB for everything else. "
              + ("Linux may stop the engine in the middle of an answer. " if os.name != "nt" else
                 "Windows will slow down (paging to disk). ")
              + "Close other programs, or run START-HERE --setup and pick a smaller size (Q2_0 / IQ2_XS).", flush=True)


def lan_addresses() -> list[str]:
    """This PC's IPv4 addresses on its networks (what another device types in), without loopback/link-local."""
    import socket
    first, ips = None, set()
    try:                                                # the address of the default route; sends nothing (UDP)
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.255.255.255", 1))
            first = s.getsockname()[0]
    except OSError:
        pass
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ips.add(info[4][0])
    except OSError:
        pass
    ok = lambda ip: ip and not ip.startswith(("127.", "169.254.", "0."))
    return ([first] if ok(first) else []) + sorted(ip for ip in ips if ok(ip) and ip != first)


def serve(svc: Service, host="127.0.0.1", port=8095, allow=()) -> ThreadingHTTPServer:
    svc.start_telemetry()
    httpd = Server((host, port), make_handler(svc))
    httpd.allow = list(allow)
    svc.listen = (host, httpd.server_address[1])         # (the dashboard's Port setting starts from it)
    svc.http_server = httpd                              # (the Network setting follows the live allow list)
    httpd.response_service = svc
    # (poll 0.05, not the 0.5 default: shutdown() waits out the loop's sleep - every test class that starts a
    #  server per test paid a fixed 0.5 s in tearDown for it, and the loading page's hand-over waits on it too)
    threading.Thread(target=httpd.serve_forever, daemon=True, kwargs={"poll_interval": 0.05}).start()
    return httpd


def index_html() -> bytes:
    """The page itself (serve/web/index.html), the favicon's cache-bust version from VERSION (a no-op when it carries
    no placeholder).  Both services serve it: the starting one and the real one (issue #20 phase 1)."""
    body = (ROOT / "serve" / "web" / "index.html").read_bytes()
    return body.replace(b"?v=__VERSION__", f"?v={SAGUARO_VERSION or ''}".encode())


# ------------------------------------------------- the engine's own load lines, as the load's progress (P125m phase 2)
# What the loading screen and the switch bar show is NOT a timer: it is what the engine is writing to its log right
# now, mapped through a small table of that engine's load milestones - shards read, experts pinned, cards ready ...
# The lines come from each engine's own sources (src/, engines/qfn/src/) and from what this server already reads of
# them (narrate_start, ik2_log_facts, _context_cost); the tables are tested against recorded lines in
# serve/testdata/.  A line the table does not know keeps the last value: the bar never jumps on noise.  The
# percentages say where a milestone sits in a usual load of that engine - the last stretch is quick and lands late,
# and the engines that write little while they load (hy4, mm3) simply hold longer between their lines.
def _between(lo: float, hi: float):
    """A milestone's percentage from a counter line "N / M": `lo` at none, `hi` at all of them."""
    def f(m):
        n, d = int(m.group(1)), int(m.group(2))
        return lo + (hi - lo) * (min(1.0, n / d) if d > 0 else 0.0)
    return f


# Each table: (pattern, percentage, the step's words), scanned in order, first match wins; a line none of them
# knows keeps the last (pct, step).  The families are maya_quants.family_of's, plus "qfn" (the batch engine); an
# engine with no table (the mock) simply never moves the bar.
LOAD_MILESTONES = {
    "glm": [
        (re.compile(r"PLE on\b"), 12, "setting up the expert fast path"),
        (re.compile(r"expert arena:"), 18, "making room for the experts in RAM"),
        (re.compile(r" loaded .*GiB at"), 55, "experts read into RAM"),
        (re.compile(r"(?:CUDA|HIP)\d+ VRAM before the expert pool"), 70, "cards ready: the context first"),
        (re.compile(r"expert cache \d+ slots, "), 82, "filling the GPU's expert cache"),
        (re.compile(r"session is up"), 95, "almost ready"),
    ],
    "deepseek": [
        (re.compile(r"saguaro ds4: loading \d+ experts"), 5, "reading the pack's expert list"),
        (re.compile(r"saguaro ds4: copying experts (\d+) / (\d+)"), _between(65, 82),
         "pinning the experts for the CPU lane"),
        (re.compile(r"saguaro ds4: experts (\d+) / (\d+)"), _between(8, 65), "copying the experts into RAM"),
        (re.compile(r"saguaro ds4: CUDA\d+ layers \["), 88, "cards ready: layers placed"),
    ],
    "qfn": [
        (re.compile(r"^\[strata\].*engine started"), 2, "the engine starts"),
        (re.compile(r"reading the model's geometry from"), 6, "reading the pack"),
        (re.compile(r"native pack: \d+ experts"), 10, "shards read: the pack's index"),
        (re.compile(r"PLE table .* in "), 14, "reading the PLE table"),
        (re.compile(r"experts via mmap"), 18, "mapping the experts from the model files"),
        (re.compile(r"expert arena:"), 18, "making room for the experts in RAM"),
        (re.compile(r"(?:CUDA|HIP)\d+ context ready, .* before expert arena registration"), 24, "cards ready"),
        (re.compile(r"expert arena read "), 68, "experts read into RAM"),
        (re.compile(r"expert arena checksum"), 74, "experts pinned in RAM"),
        (re.compile(r"expert cache:?\s+\d+ slots, "), 84, "filling the GPU's expert cache"),
        (re.compile(r"session is up"), 95, "almost ready"),
    ],
    "ik2": [
        (re.compile(r"saguaro ik2: \d+ layers.*?\d+ shards"), 8, "shards read"),
        (re.compile(r"kv cache: "), 30, "allocating the K/V cache"),
        (re.compile(r"experts in pinned "), 60, "experts pinned in RAM"),
        (re.compile(r"expert cache, GPU \d+: \d+ slots"), 85, "cards ready"),
    ],
    "hy4": [
        (re.compile(r"CPU lane: \d+ experts re-coded at 4 bits"), 55, "recoding the CPU lane's experts"),
        (re.compile(r"measuring this PC once"), 70, "measuring this PC once"),
        (re.compile(r"drafting trial: "), 80, "trying the drafters"),
    ],
    "minimax": [
        (re.compile(r"reading the model's files for NaN/Inf"), 45, "checking the model's files"),
        (re.compile(r"CPU lane"), 68, "measuring the CPU lane"),
    ],
}


def load_progress(family: str, line: str, pct=None, step: str = "") -> tuple:
    """One engine log line against the engine's milestone table: the (pct, step) after it.  A line the table does
    not know keeps the last value - and both stay None/"" until a table line has been seen."""
    for rx, p, s in LOAD_MILESTONES.get(family) or []:
        m = rx.search(line)
        if m:
            v = p(m) if callable(p) else p
            return (None if v is None else int(v)), (s(m) if callable(s) else s)
    return pct, step


class LoadState:
    """What the "starting" service answers with while the engine is not there yet (issue #20 phase 1): the model's
    name, and that the load runs.  main() hands the real Service over on the same socket (take_over); a load that
    fails says so here instead (fail), and the port keeps answering with it.  Phase 2 (P125m): /health carries the
    load's real progress - the engine's own load lines, read as they land in its log, through the family's
    milestone table (LOAD_MILESTONES): {"pct": 0..100 | null, "step": the current step's words}."""

    def __init__(self, model: str, log_path=None, api_key: str = "", supervisor: str | None = None, port=8095,
                 config_path=None, switching: bool = False, family: str = ""):
        self.model, self.log_path = model, log_path
        self.api_key, self.supervisor, self.port = api_key, supervisor, port
        self.config_path = str(config_path) if config_path else None
        self.engine_exe = None                    # the program this start runs, where it is not the config's "exe"
        self.start_flags = {}                     # this start's --host / --api-key / --allow (driver.settings_gate)
        self.switching = bool(switching)          # this start is the other half of a model switch (P125m): the page
                                                  #  that shows the app keeps it and waits, and /v1/models keeps listing
        self.family = family or ""                # the engine's family: which milestone table its log lines read by
        self.t0 = time.time()
        self.status, self.error = "loading", None
        self.failed_seen = threading.Event()      # a /health that told the supervisor about the failure
        # the crash of a load (P125m phase 2): the engine process's exit code and its last lines, set by fail()
        # when the load died (an EngineStartFailed / qfn's EngineDied carries them); None/[] otherwise.
        self.exit_code, self.crash_lines = None, []
        # the progress (P125m): the engine's log read as it lands, through the family's milestone table.  The first
        # look starts where this start began (the log file still holds the earlier starts' lines); a line that
        # died mid-load keeps the last value, so the bar waits rather than jumping back.
        self.pct, self.step = None, ""
        self._pos = None                          # bytes of the log read so far (None: take the size on first look)
        self.log_start = 0                        # where this start's lines begin (the crash page's log tail)
        self._log_lock = threading.Lock()
        if log_path:
            with contextlib.suppress(OSError):
                self._pos = self.log_start = Path(log_path).stat().st_size

    def fail(self, error, way_back: str = "") -> None:
        """The load failed (`way_back`: what starts this config another way, said with the reason) (issue #20): the standing page shows this, /health says {"status": "failed"} with it.
        A load that died with the engine (P125m phase 2) carries its exit code and last lines on the exception
        (EngineStartFailed from the line engine, the batch driver's EngineDied) - those make it a crash the page
        draws with the code, the engine's ~20 lines and the two ways out; a config error (no engine died) stays the
        plain error page."""
        self.status, self.error = "failed", str(error) or type(error).__name__
        if way_back:
            self.error += f".  {way_back}"
        code = getattr(error, "exit_code", None)
        self.exit_code = code if isinstance(code, int) else None
        lines = [str(x) for x in (getattr(error, "lines", None) or []) if str(x).strip()]
        if self.exit_code is not None and not lines:
            lines = engine_log_tail(self.log_path, self.log_start)   # (died but attached no lines: its log has them)
        self.crash_lines = lines[-20:]

    @property
    def crashed(self) -> bool:
        """The load failed with the engine process having died (not a config error): the crash page shows."""
        return self.status == "failed" and (self.exit_code is not None or bool(self.crash_lines))

    def restartable(self) -> bool:
        """Whether this standing page can end the start with RESTART_EXIT so saguaro.py starts a config again: not
        under a supervisor (it owns the starts) and only where saguaro.sh / START-SAGUARO.bat started this server."""
        return not self.supervisor and bool(os.environ.get("SAGUARO_RESTART_ON_UPDATE"))

    def _advance_progress(self) -> None:
        """Read what the engine wrote to its log since the last look and run every new line through the family's
        milestone table (load_progress): /health's pct and step follow the engine's own load, not a timer."""
        if not self.log_path:
            return
        with self._log_lock:
            try:
                with open(self.log_path, "rb") as f:
                    if self._pos is None:
                        f.seek(0, 2)
                        self._pos = f.tell()
                        return
                    f.seek(self._pos)
                    chunk = f.read(262144)                     # (a 256 KiB step of the log, per look at most)
                    cut = chunk.rfind(b"\n") + 1               # only complete lines: the half one is read again
                    if cut:
                        self._pos += cut
                for line in chunk[:cut].decode("utf-8", "replace").splitlines():
                    self.pct, self.step = load_progress(self.family, line, self.pct, self.step)
            except OSError:
                pass                                           # (no log yet, or it moved: wait for the next look)

    def last_log_line(self) -> str:
        """The engine log's last line, trimmed - what the loading screen shows while it waits ("" before the
        engine has written anything, or when this engine keeps no log)."""
        if not self.log_path:
            return ""
        try:
            with open(self.log_path, "rb") as f:
                f.seek(0, 2)
                f.seek(max(0, f.tell() - 65536))
                text = f.read().decode("utf-8", "replace")
        except OSError:
            return ""
        for line in reversed(text.splitlines()):
            if line.strip():
                return line.strip()[:400]
        return ""

    def health(self) -> dict:
        # 503 with this body is REQUIRED (issue #20): llama-swap and the other supervisors take a 200 from /health
        # as ready, and would send requests to a model that is not there yet.  The shape: status, the config's
        # model name, how long the load has run, and what the engine was last saying.  A failed load adds the error
        # and, when a different config loaded before, what the page's button would start (never under a supervisor,
        # which owns starts and switches itself).
        self._advance_progress()     # (P125m: the progress the answer carries is the engine's own lines, read now)
        out = {"status": self.status, "model": self.model, "elapsed_s": int(time.time() - self.t0),
               "line": self.last_log_line(), "supervisor": self.supervisor,
                "pct": self.pct, "step": self.step,
                # (PLAN-build-stamp-1310 item 1: the engine's build stamp, from build/<target>.stamp - which tree
                #  the loading engine was compiled from; None when there is none to show)
                "engine_stamp": engine_build_stamp(exe=self.engine_exe, config_path=self.config_path)}
        # (CTX-8 / D-033: an update that stopped on a config the new release's planner calls invalid - saguaro.py's
        #  --update writes the note, a completed update removes it; /health names the choice needed)
        blocked = read_update_blocked()
        if blocked:
            out["update_blocked"] = blocked
        if self.status == "loading" and self.switching:
            out["switch"] = True      # (P125m: a page that shows the app keeps it on screen and says "loading <model>")
        if self.status == "failed":
            out["error"] = self.error
            if not self.supervisor:
                lg = read_last_good()
                if lg and lg["path"] != self.config_path:
                    out["last_good"] = lg
            if self.crashed:
                # (P125m phase 2: the crash page - the engine's exit code, its last ~20 lines, and the way out)
                out["crashed"] = True
                out["exit_code"] = self.exit_code
                out["exit"] = engine_exit_words(self.exit_code)
                out["lines"] = self.crash_lines
                if self.config_path and self.restartable():
                    # (the "load again" button: shown only where this page can actually end the start and retry,
                    #  i.e. not under a supervisor and only when saguaro.sh / START-SAGUARO.bat started this server)
                    out["again"] = Path(self.config_path).name
        return out

    def models_listing(self) -> dict:
        """The /v1/models answer while a SWITCH loads (P125m): the model asked for, listed with status "loading" -
        the listing a client polls keeps answering across the switch instead of dropping to a bare 503; the chat
        routes still answer 503 + Retry-After until it is ready."""
        return {"object": "list", "data": [{"id": self.model, "object": "model", "owned_by": "saguaro",
                                            "created": int(self.t0), "status": {"value": "loading"}}]}


def notes_dir() -> Path:
    """Where the server's notes go (the last-good and switch notes, models.py's names): the repo's own root -
    saguaro.py's folder, where the configs live - by default, the path as ever.  SAGUARO_NOTES_DIR moves them
    (the tests: a module running beside a start test then cannot change what it sees, the same pattern as
    tools/card_hold.py's SAGUARO_HOLD_DIR); production never sets it."""
    d = os.environ.get("SAGUARO_NOTES_DIR")
    return Path(d) if d else ROOT


def last_good_note_path() -> Path:
    """Where "the config that loaded successfully last" is noted: the server's state folder, the one holding
    models.py's SWITCH_FILE note (saguaro.py's folder, where the maya-*.json configs live)."""
    return notes_dir() / models.LAST_GOOD


def read_last_good() -> dict | None:
    """The config path + time a successful load recorded; None when nothing was recorded or that config is gone."""
    try:
        note = json.loads(last_good_note_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    p = Path(str(note.get("config") or ""))
    if not p.is_file():
        return None
    return {"config": p.name, "path": str(p), "time": note.get("time")}


def write_last_good(config_path, model=None) -> None:
    """After a successful load (main): remember this config, so the page of a start whose load later fails can
    offer to start it again."""
    note = {"config": str(Path(config_path).resolve()), "time": time.time(), "model": model or ""}
    with contextlib.suppress(OSError):
        last_good_note_path().write_text(json.dumps(note), encoding="utf-8")


def update_blocked_note_path() -> Path:
    """Where --update's CTX-8 block note is (saguaro.py's UPDATE_BLOCKED, the folder's root - the same place as
    the last-good note)."""
    return ROOT / models.UPDATE_BLOCKED


def read_update_blocked() -> dict | None:
    """The CTX-8 / D-033 block /health shows: {"config", "shortfall", "choices"} - the update that stopped and
    the choices it is waiting for (D-033: "the log and /health name the choice"); None when no update is blocked
    (the note's absence, the usual state)."""
    try:
        note = json.loads(update_blocked_note_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(note, dict):
        return None
    return {"config": note.get("config"), "shortfall": note.get("shortfall"), "choices": note.get("choices")}


def ends_on_failed_load(supervisor, exit_on_fail) -> bool:
    """When a failed load ENDS the process (issue #20): a supervisor must not wait on a process that will never
    turn ready (llama-swap retries starts on its own), nor a run that asked for --exit-on-fail; a direct start
    stands with the page that says what went wrong."""
    return bool(supervisor) or bool(exit_on_fail)


def _restart_after_answer(delay: float = 0.5) -> None:
    """End this process so saguaro.py starts again with the noted config (its RESTART_EXIT loop): the page's
    answer still goes out, and the failed engine must not outlive this start."""
    time.sleep(delay)
    end_spawned()
    from serve import telemetry
    telemetry.end_readers()
    flush_server_log()                                   # (os._exit skips atexit: the queued log lines first)
    os._exit(RESTART_EXIT)


def start_last_good(state: LoadState) -> dict:
    """The failed page's button (issue #20): start again with the last config that worked.  The note saguaro.py
    reads on a RESTART_EXIT (models.SWITCH_FILE) is the same one the Models page's Switch leaves it - so this
    works when saguaro.py started this server, and only when no supervisor owns the starts."""
    if state.supervisor:
        raise ValueError(f"this server runs under {state.supervisor}, which owns the starts: the last config that "
                         f"worked cannot be started from here - start it in {state.supervisor}")
    lg = read_last_good()
    if lg is None:
        raise ValueError("no last config that worked is known here")
    if lg["path"] == state.config_path:
        raise ValueError(f"{lg['config']} is the config this server tried and failed with")
    if not os.environ.get("SAGUARO_RESTART_ON_UPDATE"):
        raise ValueError("this server was not started by saguaro.sh or START-SAGUARO.bat, so it cannot start "
                         f"again by itself: start the one that worked: python saguaro.py --config {lg['path']}")
    driver.settings_gate(state, lg["path"])
    (notes_dir() / models.SWITCH_FILE).write_text(json.dumps({"config": lg["path"], "port": state.port,
                                                              "why": "switch", "time": time.time()}),
                                                 encoding="utf-8")
    print(f"[saguaro] starting again with {lg['config']} (the last config that worked) ...", flush=True)
    threading.Thread(target=_restart_after_answer, daemon=True).start()
    return lg


def start_again(state: LoadState) -> dict:
    """The crash page's "load again" button (P125m phase 2): start this very config again - the one whose engine
    died mid-load.  It is the same RESTART_EXIT note the last-good button leaves, only for the current config, so it
    works when saguaro.py started this server and no supervisor owns the starts; after the operator fixed what the
    engine's last lines say (or to ride out a one-off crash) the page just tries it once more."""
    if state.supervisor:
        raise ValueError(f"this server runs under {state.supervisor}, which owns the starts: this config cannot be "
                         f"started again from here - start it in {state.supervisor}")
    if not state.config_path:
        raise ValueError("this server runs without a config of its own: it cannot start one again by itself")
    p = Path(state.config_path)
    if not p.is_file():
        raise ValueError(f"{p.name} is gone, so it cannot be started again")
    if not os.environ.get("SAGUARO_RESTART_ON_UPDATE"):
        raise ValueError("this server was not started by saguaro.sh or START-SAGUARO.bat, so it cannot start "
                         f"again by itself: start it again: python saguaro.py --config {p}")
    driver.settings_gate(state, p)
    (notes_dir() / models.SWITCH_FILE).write_text(json.dumps({"config": str(p), "port": state.port,
                                                              "why": "load again", "time": time.time()}),
                                                 encoding="utf-8")
    print(f"[saguaro] starting again with {p.name} (load again after the crash) ...", flush=True)
    threading.Thread(target=_restart_after_answer, daemon=True).start()
    return {"config": p.name, "path": str(p)}


def make_loading_handler(state: LoadState):
    """The service that answers on the port from the first second of every start (issue #20 phase 1): the page
    (index, web/*, fonts) and /health while the engine loads, and everything the engine would answer says the
    ERR-7 envelope of serve/errors.py ("the model is loading") with Retry-After: 5 - requests may not wait
    unbounded.  The API key, when configured, is checked on everything the real handler checks it on; /health and
    the page's files stay open."""

    class LoadingHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"                       # as the real handler: an answer ends the connection
        timeout = request_timeout()

        def log_message(self, fmt, *args):
            pass

        def _json(self, code, obj, retry_after=None):
            body = json.dumps(obj, ensure_ascii=False).encode()
            self.send_response(code)
            if retry_after:
                self.send_header("Retry-After", str(retry_after))
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _err(self, kind, message, status=None, retry_after=None, **extra):
            """The one way this handler answers an error, as the real handler's: serve/errors.py's envelope for
            the closed set's kind, the kind's status, the kind's Retry-After (PLAN-p5-errors-envelope)."""
            k = errors.kind_of(kind)
            self._json(status if status is not None else errors.status_of(k),
                       errors.envelope(k, message, **extra),
                       retry_after=retry_after if retry_after is not None else errors.retry_after_of(k))

        def _authorized(self) -> bool:                      # (the real handler's check, against the config's key)
            if not state.api_key:
                return True
            auth = self.headers.get("Authorization", "")
            given = auth[7:].strip() if auth.lower().startswith("bearer ") else self.headers.get("x-api-key", "")
            if given and any(hmac.compare_digest(given.encode(), e["key"].encode())
                             for e in key_entries(state.api_key)):
                return True
            self._err(errors.AUTHENTICATION, "missing or wrong API key")
            return False

        def _loading(self):
            self._err(errors.MODEL_LOADING, "the model is loading")

        def _foreign_page(self) -> bool:                    # (the real handler's CSRF check, without cors_origins:
            origin = self.headers.get("Origin")             #  there is no config to read them from yet)
            if not origin or origin.split("://", 1)[-1] == self.headers.get("Host", ""):
                return False
            self._err(errors.PERMISSION, "requests from other web pages are refused")
            return True

        def _static(self, path) -> bool:
            """The page's own files - index, /web/ (styles, script, icons, manifest) and the fonts - open, as today.
            True when this answer was one of them."""
            if path == "":
                body, ctype = index_html(), "text/html; charset=utf-8"
            elif path == "/web":
                # the manifest's old start_url: the page is one level up, relative (the real handler's redirect)
                raw = self.path.split("?")[0]
                self.send_response(302)
                self.send_header("Location", ("../" if raw.endswith("/") else "./") + self.path[len(raw):])
                self.send_header("Content-Length", "0")
                self.end_headers()
                return True
            elif path.startswith("/web/"):
                name = path[len("/web/"):]
                types = {".css": "text/css; charset=utf-8", ".js": "text/javascript; charset=utf-8",
                         ".svg": "image/svg+xml", ".webmanifest": "application/manifest+json"}
                ext = os.path.splitext(name)[1]
                f = ROOT / "serve" / "web" / name
                if "/" in name or "\\" in name or ext not in types or not f.is_file():
                    self._err(errors.NOT_FOUND, "not found")
                    return True
                body, ctype = f.read_bytes(), types[ext]
            elif path.startswith("/fonts/"):
                name = path[len("/fonts/"):]
                f = ROOT / "serve" / "web" / "fonts" / name
                if "/" in name or "\\" in name or not name.endswith(".woff2") or not f.is_file():
                    self._err(errors.NOT_FOUND, "not found")
                    return True
                body, ctype = f.read_bytes(), "font/woff2"
            else:
                return False
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return True

        def do_GET(self):
            path = self.path.split("?")[0].rstrip("/")
            if self._static(path):
                return
            if path == "/health":
                body = state.health()
                self._json(503, body)
                if body.get("status") == "failed":
                    # (the supervisor has now heard it from us: main() may end) - after the answer left, never
                    # before: this Event wakes the wait that ends the process under a supervisor, and the ending
                    # tore the very answer that had just told the supervisor (a poll cut mid-write saw nothing and
                    # every one after it a closed port).  The failed page answers until it ends.
                    state.failed_seen.set()
                return
            if state.switching and path in ("/v1/models", "/models"):
                # (P125m: a switch keeps the model listing answering: the model asked for, status "loading")
                if self._authorized():
                    self._json(200, state.models_listing())
                return
            if self._authorized():
                self._loading()

        def do_POST(self):
            path = self.path.split("?")[0].rstrip("/")
            if path == "/api/last-good/start":              # (the failed page's button: start with that config)
                if self._authorized() and not self._foreign_page():
                    try:
                        lg = start_last_good(state)
                    except ValueError as e:
                        self._err(errors.CONFLICT, str(e))
                        return
                    self._json(200, {"starting": lg["config"]})
                return
            if path == "/api/load-again":                   # (the crash page's "load again": start this config over)
                if self._authorized() and not self._foreign_page():
                    if state.status != "failed":
                        self._err(errors.CONFLICT, "nothing failed to load again")
                        return
                    try:
                        out = start_again(state)
                    except ValueError as e:
                        self._err(errors.CONFLICT, str(e))
                        return
                    self._json(200, {"starting": out["config"]})
                return
            if state.switching and path in ("/v1/chat/completions", "/v1/responses", "/v1/messages"):
                # (P125m: the chat API keeps answering through a switch, and names the model it is waiting for -
                #  the same words the running server uses when a request names another installed model)
                if self._authorized():
                    self._err(errors.MODEL_LOADING,
                              f"loading model {state.model}: Saguaro switched to it and answers once the load is "
                              f"done (GET /v1/models shows when)", loading=state.model)
                return
            if self._authorized():
                self._loading()

        def do_DELETE(self):
            if self._authorized():
                self._loading()

        def do_OPTIONS(self):
            self._loading()        # (a preflight while nothing runs: the same "ask again in 5" as its requests)

    return LoadingHandler


def serve_loading(state: LoadState, host="127.0.0.1", port=8095, allow=()) -> ThreadingHTTPServer:
    """Bind the port before the engine starts, and answer on it from the first second (issue #20 phase 1): every
    start and restart used to leave the port dead for the minutes the model takes to load.  `allow`: the client
    networks answered (parse_allow) - set before the first connection, kept when the real service takes over."""
    httpd = Server((host, port), make_loading_handler(state))
    httpd.allow = list(allow)
    threading.Thread(target=httpd.serve_forever, daemon=True, kwargs={"poll_interval": 0.05}).start()
    return httpd


def take_over(httpd, svc) -> None:
    """The real service takes the same listening socket: no gap, no second bind (issue #20 phase 1).  socketserver
    reads the handler class per connection, so the connection after this line gets the real handler."""
    svc.start_telemetry()
    svc.listen = (httpd.server_address[0], httpd.server_address[1])   # (the dashboard's Port setting starts from it)
    svc.http_server = httpd                              # (the Network setting follows the live allow list)
    httpd.response_service = svc
    httpd.RequestHandlerClass = make_handler(svc)


SHARED_KEYS = ("reasoning_effort", "temperature", "top_p", "top_k", "seed", "max_tokens", "experimental_speed_projection",
               "repetition_penalty", "frequency_penalty", "presence_penalty")


def clean_shared_defaults(d) -> dict:
    """The Chat settings other apps get (POST /settings): only known keys, each checked; ValueError names a bad one."""
    if d is None:
        return {}
    if not isinstance(d, dict):
        raise ValueError("defaults must be an object")
    out = {}
    for key, value in d.items():
        if value is None or value == "":
            continue
        number = isinstance(value, (int, float)) and not isinstance(value, bool)
        if key == "reasoning_effort":   # (kept by its own name: medium / xhigh are MiniMax's, GLM's High / Max else)
            if effort_level(value) is None:
                raise ValueError(f"reasoning_effort: {EFFORT_WORDS}")
            value = effort_name(value)
        elif key == "temperature":
            if not number or not 0 <= value <= 2:
                raise ValueError("temperature: 0..2")
        elif key == "top_p":
            if not number or not 0 < value <= 1:
                raise ValueError("top_p: 0 < top_p <= 1")
        elif key == "min_p":                            # the Chat's Min-p (the Creative preset's 0.05)
            if not number or not 0 <= value < 1:
                raise ValueError("min_p: 0 <= min_p < 1")
        elif key == "top_k":
            if not number or value != int(value) or not 0 <= value <= 64:   # (0: no top-k cut - the page's "off")
                raise ValueError("top_k: an integer 0..64")
            value = int(value)
        elif key in ("seed", "max_tokens"):
            if not number or value != int(value) or value <= 0:
                raise ValueError(f"{key}: a positive integer")
            value = int(value)
        elif key == "repetition_penalty":               # (the Chat's penalties: only those its user set)
            if not number or not 0 < value <= 10:
                raise ValueError("repetition_penalty: above 0, at most 10 (1 = off)")
        elif key in ("frequency_penalty", "presence_penalty"):
            if not number or not -2 <= value <= 2:
                raise ValueError(f"{key}: -2..2 (0 = off)")
        elif key == "experimental_speed_projection":
            if not isinstance(value, bool):
                raise ValueError("experimental_speed_projection: true or false")
        else:
            raise ValueError(f"unknown setting {key!r}")
        out[key] = float(value) if key in ("temperature", "top_p", "min_p") or key.endswith("_penalty") else value
    return out


def chat_template_path(tpath) -> Path:
    """The template a model renders with (main): its tokenizer's chat_template.jinja (the pack's copy: MiniMax's and
    DeepSeek's are tools/mm3's and tools/ds4's - DeepSeek's rendered by its pinned encoder, serve/ds41_encoding.py -
    CYBER-FROST's its own, verbatim), a GLM-5 pack's swapped for serve/glm5_chat_template.jinja (SAGUARO_PACK_TEMPLATE=1
    keeps the pack's), and serve/chat_template.jinja when the tokenizer has none."""
    tpl = Path(tpath) / "chat_template.jinja"
    tpl = tpl if tpl.exists() else ROOT / "serve/chat_template.jinja"
    glm5 = ROOT / "serve/glm5_chat_template.jinja"
    if glm5.exists() and os.environ.get("SAGUARO_PACK_TEMPLATE") != "1" and tpl != glm5:
        head = tpl.read_text(encoding="utf-8", errors="replace")
        if head.startswith("[gMASK]<sop>") and "reasoning_effort in ['low', 'high']" in head:
            tpl = glm5
    return tpl


# A model-host config's "family" -> its MODEL_DEFAULTS row (review F5): one explicit map, no other family's
# row by fallback.  NemoChonk's row is "mistral5"; a family absent here, or a row absent there, has none.
HOST_DEFAULTS_KEY = {"glimmer": "glimmer", "nemochonk": "mistral5"}


def host_sampling_defaults(cfg: dict) -> dict:
    """The sampling defaults of the family a model-host config serves ({} when it has none)."""
    key = HOST_DEFAULTS_KEY.get(maya_quants.host_family(cfg))
    row = maya_quants.MODEL_DEFAULTS.get(key) if key else None
    return dict(row[0]) if row else {}


def sampling_defaults_from_config(cfg: dict) -> dict:
    """The run config's optional `sampling` block: defaults for the sampling fields a request leaves out, so
    a plain client gets configured sampling instead of greedy.  Supported: temperature, top_p, top_k, min_p,
    presence_penalty, repetition_penalty, frequency_penalty, penalty_last_n, seed.  The request's own fields
    always win - an explicit temperature=0 still means greedy, a field set to null falls back to the default.
    A bad value refuses to start the server (a typo'd config should not quietly change sampling); unknown keys
    are named at startup and ignored."""
    out = {}
    for key, value in (cfg.get("sampling") or {}).items():
        if value is None:
            continue
        number = isinstance(value, (int, float)) and not isinstance(value, bool)
        if key == "temperature":
            if not number or value < 0:
                raise SystemExit(f"[saguaro] config sampling.temperature={value!r}: expected a number >= 0 (0 = greedy)")
            out[key] = float(value)
        elif key == "top_p":
            if not number or not 0 < value <= 1:
                raise SystemExit(f"[saguaro] config sampling.top_p={value!r}: expected 0 < top_p <= 1")
            out[key] = float(value)
        elif key == "min_p":
            if not number or not 0 <= value <= 1:
                raise SystemExit(f"[saguaro] config sampling.min_p={value!r}: expected 0 <= min_p <= 1")
            out[key] = float(value)
        elif key == "top_k":
            if not number or value != int(value) or not 1 <= value <= 64:
                raise SystemExit(f"[saguaro] config sampling.top_k={value!r}: the sampled path takes an integer 1..64")
            out[key] = int(value)
        elif key == "presence_penalty":
            if not number or value < 0:
                raise SystemExit(f"[saguaro] config sampling.presence_penalty={value!r}: expected a number >= 0")
            out[key] = float(value)
        elif key == "frequency_penalty":
            if not number or value < 0:
                raise SystemExit(f"[saguaro] config sampling.frequency_penalty={value!r}: expected a number >= 0")
            out[key] = float(value)
        elif key == "repetition_penalty":
            if not number or value <= 0:
                raise SystemExit(f"[saguaro] config sampling.repetition_penalty={value!r}: expected a number > 0 (1 = off)")
            out[key] = float(value)
        elif key == "penalty_last_n":
            if not number or value != int(value) or value < -1:
                raise SystemExit(f"[saguaro] config sampling.penalty_last_n={value!r}: expected an integer >= -1 (0 = no "
                                 "penalties, -1 = the whole context)")
            out[key] = int(value)
        elif key == "seed":
            if not number or value != int(value) or value <= 0:
                raise SystemExit(f"[saguaro] config sampling.seed={value!r}: expected a positive integer")
            out[key] = int(value)
        elif key == "experimental_speed_projection":
            if not isinstance(value, bool):
                raise SystemExit(f"[saguaro] config sampling.experimental_speed_projection={value!r}: expected true or "
                                 "false (the default for requests that leave it out, when the engine has the vector)")
            out[key] = value
        else:
            print(f"[saguaro] config sampling.{key}={value!r}: unknown key, ignored", flush=True)
    return out


def request_stop(stop: threading.Event, why: str) -> None:
    """The server's stop, once: main() wraps up the request in progress and ends the engine."""
    if not stop.is_set():
        stop.set()
        print(f"[saguaro] stopping ({why}): the engine ends", flush=True)


def wait_for_stop(stop: threading.Event, step: float = 0.5) -> None:
    """main()'s wait until the server stops. It polls the flag and never waits on the Event: the signal handlers
    (stop_signals) run on this same thread, between steps, and call stop.set() - while Event.wait holds the Event's
    lock, a SIGTERM / Ctrl+C landing in it made that stop.set() wait for the same lock forever (the server never
    ended; only SIGKILL did). time.sleep is interruptible on Windows too: Ctrl+C / Ctrl+Break act within a step."""
    while not stop.is_set():
        time.sleep(step)


def close_quietly(what: str, close) -> None:
    """One close of the stop (issue #4's rule, D-054): a program that does not end cleanly is said in one line and
    the stop goes on - never a traceback, which would end the server over a closing hiccup.  The atexit sweep
    (end_spawned) ends whatever is still running either way."""
    try:
        close()
    except Exception as e:                             # noqa: BLE001 - said in one line, never a traceback
        print(f"[saguaro] stopping: {what} did not end cleanly ({type(e).__name__}: {e})", flush=True)


# The programs this server started that must not outlive it (the engine, the vision encoder).  A server that ends -
# a signal while the engine loads, an exception, sys.exit - ends them on the way out (#1181: a SIGTERM during the load
# left the engine alone, holding the GPUs and the RAM tier).
_SPAWNED: list = []
_STARTING = [True]          # until main() has the server up: a stop signal ends the engine and the server at once


def track_spawned(proc) -> None:
    """Register a program the server started (engine.stop / close still end it the usual way)."""
    _SPAWNED[:] = [p for p in _SPAWNED if p.poll() is None]
    _SPAWNED.append(proc)


def end_spawned(grace: float = 5.0) -> None:
    """End every program this server started that still runs, with what it started in turn: asked first (SIGTERM),
    killed after `grace` seconds; on Windows the whole tree (taskkill /T) at once."""
    procs = [p for p in _SPAWNED if p.poll() is None]
    if not procs:
        return
    if os.name == "nt":
        for p in procs:
            try:
                subprocess.run(["taskkill", "/PID", str(p.pid), "/T", "/F"], stdout=subprocess.DEVNULL,
                               stderr=subprocess.DEVNULL, timeout=30)
            except (OSError, subprocess.SubprocessError):
                pass
            try:
                p.kill()
            except OSError:
                pass
    else:
        import signal
        kids = []
        for p in procs:
            try:
                import psutil
                kids += psutil.Process(p.pid).children(recursive=True)
            except Exception:  # noqa: BLE001 - no psutil: the child alone
                pass
        for p in procs:
            with contextlib.suppress(OSError):
                p.send_signal(signal.SIGTERM)
        end = time.monotonic() + grace
        for p in procs:
            with contextlib.suppress(Exception):
                p.wait(timeout=max(0.1, end - time.monotonic()))
            if p.poll() is None:
                with contextlib.suppress(OSError):
                    p.kill()
        for k in kids:
            with contextlib.suppress(Exception):
                if k.is_running():
                    k.kill()
    for p in procs:
        with contextlib.suppress(Exception):
            p.wait(timeout=10)


atexit.register(end_spawned)


def stop_signals(stop: threading.Event) -> None:
    """SIGTERM, SIGINT (Ctrl+C), SIGHUP (the terminal closed) and Windows' SIGBREAK (Ctrl+Break) stop the server
    (request_stop).  A later one is ignored while it stops - but a second Ctrl+C raises KeyboardInterrupt: at once.  A
    signal that is ignored (nohup) stays ignored.  main() installs them before it starts the engine: one that comes
    while the engine loads (nothing is serving yet, nothing to wrap up) ends the engine and the server right there."""
    import signal

    def on(signum, frame):
        if stop.is_set():
            if signum == signal.SIGINT:
                raise KeyboardInterrupt
            return
        request_stop(stop, signal.Signals(signum).name)
        if _STARTING[0]:
            end_spawned()
            raise SystemExit(128 + int(signum))
    for name in ("SIGTERM", "SIGINT", "SIGHUP", "SIGBREAK"):
        sig = getattr(signal, name, None)
        try:
            if sig is not None and signal.getsignal(sig) is not signal.SIG_IGN:
                signal.signal(sig, on)
        except (OSError, RuntimeError, ValueError):
            pass


def _fileno(f) -> int | None:
    """A stream's descriptor, or None (an in-memory stream, a closed one)."""
    try:
        return f.fileno()
    except (AttributeError, OSError, ValueError):
        return None


def watch_parent(stop, stdin=None, getppid=None, poll: float = 1.0) -> None:
    """--parent-pipe: stdin is a pipe from the program that started the server (saguaro.py), which writes nothing and
    holds it open while it runs.  Its end - however that program ended: a crash, SIGKILL, Task Manager - closes it,
    and the EOF stops the server (`stop(why)`) as Ctrl+C does.  On POSIX a new parent process does too (the parent
    ended and init or a subreaper took the server).  Both watch from threads of their own."""
    src = stdin if stdin is not None else getattr(sys.stdin, "buffer", None)

    def closed_polling():
        # Windows: the CRT keeps a descriptor's lock for a whole blocking read(), and the first `import numpy` (a
        # picture, in a request's thread) waits on stdin's: the server froze (#444).  Polling the pipe holds no lock.
        import ctypes
        import msvcrt
        from ctypes import wintypes
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        h = wintypes.HANDLE(msvcrt.get_osfhandle(src.fileno()))
        avail = wintypes.DWORD()
        while k32.PeekNamedPipe(h, None, 0, None, ctypes.byref(avail), None):
            if avail.value:
                src.read1(avail.value)
            time.sleep(0.25)
        return ctypes.get_last_error() == 109      # ERROR_BROKEN_PIPE: the parent's end is closed

    def eof():
        try:
            if not (os.name == "nt" and stdin is None and closed_polling()):
                fd = _fileno(src) if os.name != "nt" else None
                if fd is not None:
                    # POSIX: the descriptor itself, not the buffered stdin - a thread blocked in the buffer's read()
                    # holds its lock, and a server that ends while saguaro.py still runs (a SIGTERM to the server itself)
                    # could not close stdin at its exit: "Fatal Python error: _enter_buffered_busy", an abort (rc 250
                    # through saguaro.py) instead of 0.  os.read holds no lock of Python's.
                    while os.read(fd, 1 << 12):
                        pass
                else:
                    while src.read(1 << 12):
                        pass
        except (OSError, ValueError, AttributeError):
            pass
        stop("the program that started it ended")
    if src is not None:
        threading.Thread(target=eof, name="parent-pipe", daemon=True).start()
    if os.name == "nt" and getppid is None:
        return
    getppid = getppid or os.getppid
    first = getppid()

    def orphan():
        while getppid() == first:
            time.sleep(poll)
        stop("its parent process ended")
    threading.Thread(target=orphan, name="parent-pid", daemon=True).start()


class ServerLogTee:
    """stdout as it was, and the same text appended to the run's log (where the engine already writes its own lines).
    This server only printed to the terminal, so a run whose window was closed - or that was started by a script - left
    no record of what it did: a request that waited minutes for its turn, an engine restarted mid-session, a queue that
    stopped moving.  That record is what a report of a stuck server needs.

    PLAN-disk-stall-writes (issue #16): the text goes to a queue and one writer thread - the log file (on the SSD)
    and the terminal are both the writer's to block on, so a stalled writeback never stops a request's stream, the
    event loop or any other chat.  The line order is the queue's (one writer, in order); the stop flushes
    (flush_server_log / atexit)."""

    MAX_QUEUED_BYTES = 16 << 20   # (the queue's ceiling: past it a write is counted, not kept, and the next
                                  #  line written says how many were dropped - a full queue never blocks)

    def __init__(self, stream, handle):
        self.stream, self.handle = stream, handle
        self.q = queue.SimpleQueue()
        self._lock = threading.Lock()  # (the queued bytes and the dropped count; never held across a write)
        self._queued = 0
        self._dropped = 0
        self.thread = threading.Thread(target=self._loop, name="saguaro-log-writer", daemon=True)
        self.thread.start()

    def _out(self, text):
        try:
            self.handle.write(text)
        except (OSError, ValueError):        # the log went away: the terminal still gets the line
            pass
        try:
            self.stream.write(text)
            self.stream.flush()              # (the stream is block-buffered on a pipe: without this the line
        except (OSError, ValueError):        #  sits in the buffer until it fills - print(flush=True) has
            pass                             #  already returned by the time the writer gets here)

    def _loop(self):
        while True:
            item = self.q.get()
            if isinstance(item, threading.Event):   # (a drain's marker: every line queued before it is written)
                try:
                    self.handle.flush()
                except (OSError, ValueError):
                    pass
                item.set()
                continue
            with self._lock:
                self._queued -= len(item)
                dropped, self._dropped = self._dropped, 0
            if dropped:
                self._out(f"[saguaro] log: {dropped} write(s) of this server's text were dropped: the disk was "
                          f"behind by more than {self.MAX_QUEUED_BYTES >> 20} MiB\n")
            self._out(item)

    def write(self, text):
        if not text:
            return 0
        with self._lock:                     # (a stalled disk never waits on this: the queue is the writer's to
            if self._queued + len(text) > self.MAX_QUEUED_BYTES:   # pace, and a full one drops, never blocks)
                self._dropped += 1
                return len(text)
            self._queued += len(text)
            self.q.put(text)                 # (inside the lock: the queue's order is the order the bytes were counted)
        return len(text)

    def flush(self):
        # (nothing here: the writer flushes after every line, and flushing the stream from the caller's thread
        #  would put the request path back on the disk - stdout redirected to a file on the stalled SSD; the stop's
        #  flush is flush_server_log())
        pass

    def drain(self, timeout: float = 5.0) -> bool:
        """The stop: every line queued so far is written (file and terminal) when this returns.  False when the
        writer was still behind a stalled disk when the time was up - it goes on behind.  The writer stays up: a
        line said after the drain (a later stop line, atexit's) is still written."""
        done = threading.Event()
        self.q.put(done)
        return done.wait(timeout)

    def __getattr__(self, name):
        return getattr(self.stream, name)


class StampedStdout:
    """stdout with a local `HH:MM:SS ` before each of this server's own lines (`[saguaro] ...`, #783); the engine's lines and
    any other text pass through as they are.  A line is stamped when it starts, whatever pieces print() writes it in."""

    def __init__(self, stream):
        self.stream, self.at_start, self.lock = stream, True, threading.Lock()

    def write(self, text):
        with self.lock:
            out = []
            for seg in text.splitlines(keepends=True):
                if self.at_start and seg.startswith("[saguaro]"):
                    out.append(logctx.stamp(ms=True) + " ")   # (the engine's lines' format: one clock in the log)
                out.append(seg)
                self.at_start = seg.endswith(chr(10)) or seg.endswith(chr(13))
            if out:
                self.stream.write("".join(out))
        return len(text)

    def __getattr__(self, name):
        return getattr(self.stream, name)


_SERVER_LOG_TEE: ServerLogTee | None = None      # (the run's tee, for flush_server_log at the stop)


def flush_server_log(timeout: float = 5.0) -> bool:
    """PLAN-disk-stall-writes: the server's own log lines - queued for the writer thread so a stalled disk never
    stops a request - are all on the file (and the terminal) when this returns.  True when they are; False when the
    writer was still behind (it goes on behind the exit).  No tee: nothing to flush."""
    tee = _SERVER_LOG_TEE
    return tee is None or tee.drain(timeout)


def tee_server_log(path: str) -> None:
    """This server's own lines (`[saguaro] ...`) go to `path` as well as this terminal (SAGUARO_SERVER_LOG=0: terminal
    only).  The engine's stderr is already appended there, so the file tells both sides of a request."""
    global _SERVER_LOG_TEE
    path = os.path.abspath(path)
    if not path or isinstance(sys.stdout, ServerLogTee) or isinstance(getattr(sys.stdout, "stream", None), ServerLogTee):
        return
    try:
        handle = open(path, "a", encoding="utf-8", buffering=1)
    except OSError as e:
        print(f"[saguaro] this server's lines cannot also go to {path} ({e}): they stay on this terminal", flush=True)
        return
    print(f"[saguaro] this server's lines go to {path} too", flush=True)
    if isinstance(sys.stdout, StampedStdout):           # (the tee under the stamps: the file gets the times too)
        sys.stdout.stream = ServerLogTee(sys.stdout.stream, handle)
        _SERVER_LOG_TEE = sys.stdout.stream
    else:
        sys.stdout = ServerLogTee(sys.stdout, handle)
        _SERVER_LOG_TEE = sys.stdout
    atexit.register(flush_server_log)                   # (the stop's flush, whatever way the process ends)


def supervisor_name() -> str | None:
    """The program that started this server when it is a model switcher that owns its lifecycle (llama-swap: our
    parent after its /bin/sh exec'd us), else None.  SAGUARO_SUPERVISOR=<name> says it outright (""): none."""
    try:
        comm = Path(f"/proc/{os.getppid()}/comm").read_text().strip()
    except OSError:
        return None
    return "llama-swap" if comm.startswith("llama-swap") else None


def qfn_settings_args(cfg: dict, config_path) -> list[str]:
    """P3 (CFG-1, ERR-12): the config's "settings" block, validated before the QFN engine spawns.  A problem stops
    the load as ConfigInvalid - the key, the rule and the message of every problem, shown where a failed load is
    shown today (no new Monitor row).  The engine gets the config's PATH, never the values (the settings are
    config-file only - CFG-1 - and a path on argv is not the value; force_config is withdrawn - Ken 12-17,
    UPDATE 1, D-041): --settings-file <absolute path of the model config>,
    and the engine reads only the "settings" block itself (engines/qfn/include/saguaro_qfn/core/settings_file.hpp).
    A config without the block is valid (every 1.3.10 config passes) and still carries the flag - the engine's
    reader defaults the block, so the feature-off path is the behaviour it has always had.  The argv itself is
    tools/settings_schema.py's qfn_settings_args - the one implementation the tools that start the engine from
    a config share (GitHub #33: a key in the block never reaches the engine unless the run carries it)."""
    try:
        return settings_schema.qfn_settings_args(cfg, config_path)
    except settings_schema.SettingsError as e:               # the block's problems: the load stops as ConfigInvalid
        raise ConfigInvalid("config_invalid: " + "; ".join(str(p) for p in e.problems)) from e


def start_qfn(cfg: dict, tok, config_path, vmem_file: Path | None = None):
    """Qwen3.8-Flash-Next's engine (engines/qfn) under this server: QFN's own driver (serve/qfn_engine.py - its arguments,
    environment and batch protocol: the server-side slot admission, BGEN / BDONE, wrap spill, session files) behind this
    server's engine interface, and its picture encoder (vision-qfn: the same ENC protocol as vision-glm) resident, or
    elastic - not started until a picture arrives (the vision section's "elastic": true).  config_path is the model
    config's path: its "settings" block is validated before anything spawns (CFG-1, ERR-12), and its absolute path is
    what the engine gets (--settings-file; the path, never the values).  vmem_file is the
    vision-memory.json beside the run config (P3 item 10: the planned loan rides to the engine as --vision-loan-mib)."""
    from serve import qfn_engine as QE
    if not cfg:
        raise SystemExit("the batch driver needs a config (its exe names the *qfn engine)")
    settings_argv = qfn_settings_args(cfg, config_path)   # before the vision encoder and the engine spawn: a bad block stops here
    env = QE.child_env(cfg)
    QE.configure_batch_telemetry_env(env, cfg, None)
    sampling_defaults = sampling_defaults_from_config(cfg)
    vision = None
    vcfg = cfg.get("vision") or None
    if vcfg:
        if cfg.get("log"):
            Path(cfg["log"]).parent.mkdir(parents=True, exist_ok=True)   # (#2334: a deleted log folder is recreated)
        vlog = open(cfg["log"], "a", encoding="utf-8") if cfg.get("log") else None
        if vcfg.get("elastic") is True:
            # the elastic encoder (QFN's own reader class): it stays down until Service._vision_up starts it
            vision = QE.Vision(dict(vcfg), log=vlog, env=QE.vision_env(cfg, env))
            # P3 item 10 (MEM-13): the tower's maximum input rides on the reader as its picture bound - the reader
            # scales nothing itself and serve/qfn_engine.py is its source (not hand-edited), so Service.prepare
            # scales every picture to it before the reader's encode sees it
            scale_elastic_vision(vision, vcfg)
        else:
            vgpu = vcfg.get("gpu")
            print("loading the vision encoder ..." + (f" (GPU {vgpu}, resident)"
                  if isinstance(vgpu, int) and not isinstance(vgpu, bool) else ""), flush=True)
            vision = Vision(dict(vcfg), log=vlog, env=QE.vision_env(cfg, env))
    print("loading the model (the first start takes a minute or two) ...", flush=True)
    exe = cfg["exe"] if os.path.isabs(cfg["exe"]) else os.path.abspath(os.path.join(cfg.get("cwd") or ".", cfg["exe"]))
    QE.apply_ready_timeout(cfg)
    silence = QE.engine_silence_s(cfg)
    effort_end = QE.effort_end_args(cfg, exe, tok) or []
    # P3 item 10 (MEM-13, D-031): the planned loan - the peak stored at the tower's maximum input - rides to the
    # engine at load as --vision-loan-mib (the number the planner counts, p3-plan-at-load)
    loan_args = vision_loan_args(vcfg, vmem_file, (gpu_list(cfg) or [0])[0]) if vmem_file is not None else []
    t0 = time.time()
    engine = _qfn_engine_class()(exe, QE.engine_args(cfg) + effort_end + settings_argv + loan_args, cwd=cfg.get("cwd"), log=cfg.get("log"), env=env)
    engine.silence_s = silence
    engine.load_s = round(time.time() - t0, 1)
    warn_tight_ram(engine.info.get("arena_mib"))
    return engine, vision, sampling_defaults


class _VlenLines(queue.Queue):
    """serve/qfn_engine's line queue with the VLEND / VRECLAIM answers diverted: the engine answers those commands
    while batch requests run, so VLENT / VRECLAIMED (and their ERR lines) go to the lend queue - never into a
    request's line stream.  PLAN-vram-live: the engine's periodic `VRAM dev=...` lines (its split follows the cards)
    go to `vram_cb` the same way - they are neither a token line nor an answer to the `VRAM <mib>` command, whose
    own answer carries no dev= and still reaches the driver."""

    def __init__(self, vlen: queue.Queue, info: dict | None = None, vram_cb=None, grow_cb=None):
        super().__init__()
        self.vlen, self.info, self.vram_cb, self.grow_cb = vlen, info, vram_cb, grow_cb

    def put(self, item, block: bool = True, timeout: float | None = None):
        if isinstance(item, str) and item.startswith("VRAM ") and " dev=" in item:
            if self.vram_cb is not None:
                self.vram_cb(item)
            return
        if isinstance(item, str) and item.startswith(("VLENT ", "VRECLAIMED ", "ERR VLEND:", "ERR VRECLAIM:")):
            self.vlen.put(item, block, timeout)
            return
        if isinstance(item, str) and item.startswith("INFO ") and self.info is not None:
            # an INFO after READY (the batch setup's vision_lend=1): it joins the engine's facts, no request sees it
            for kv in item.split()[1:]:
                k, _, v = kv.partition("=")
                self.info[k] = int(v) if v.lstrip("-").isdigit() else v
            if self.grow_cb is not None:
                # batch-slots-regrow (PLAN-batch-slots-regrow): the folded facts go to the engine - an INFO
                # batch_slots=N that grew means the engine placed an owed slot late, and the driver's slot
                # tables grow with it (this queue swallows the INFO line before the dispatch sees it, so the
                # standalone driver's _pump_dispatch hook and this one are the two paths, and both ride the
                # engine's _grow_slots)
                self.grow_cb(self.info)
            return
        super().put(item, block, timeout)


def _qfn_engine_class():
    from serve import qfn_engine as QE

    class QfnEngine(QE.StrataEngine):
        """QFN's driver as this server's engine: several conversations at once are its batch slots (the FIFO's places);
        the fair-slice PAUSE of the GLM engine does not apply (QFN admits and yields slots itself).  A STOP is its
        cut: SOLO, a stopped request keeps its conversation, so an answer or a half-read prompt continues from the
        token it reached (see keeps_stopped_read) - which is what lets a priority preemption cut a solo QFN read.
        Under --batch the READS still run on the control lines (one at a time, the slots decoding beside them), and
        since P125m / G10 a stopped batch read is kept too - by ONE mechanism per leg, each said by its own INFO
        word: an old-school admission (no SAGUARO_SLOT_ADMIT) reads on the main loop's concurrent reader leg, where
        the engine pauses the read between two LAYERS of its chunk and keeps it, rows included, with the
        conversation (the P125j pause, generate.cpp's capture on that leg; the INFO batch line says `layer_pause=1`
        while SAGUARO_LAYER_PAUSE is on - what pauses_batch_read reads).  A slot-admit machine's read is stopped in
        its SLOT and keeps its part there (G10, audit A1 "QFN: S": "a read that failed keeps none" is gone -
        keep_stopped_read in generate.cpp, BRA 0 cancel kept=<n>, the driver books the slot and the same prompt's
        next BGEN continues; the INFO batch line says `slot_keepread=1` - what keeps_stopped_batch_read reads).
        A batch engine saying neither word (older, or SAGUARO_LAYER_PAUSE=0 without slot_admit) still drops a cut
        read, so its read runs on; a stopped ANSWER keeps its conversation live at the token it reached, as before."""
        can_pause = False

        @property
        def keeps_stopped_read(self) -> bool:
            """QFN's engine (*qfn) keeps a cut read (below); another batch-protocol engine only when its READY says
            `keepread`."""
            exe = Path(str(self.spawn[0])).name.lower().removesuffix(".exe")
            return exe.endswith(("qfn", "qfn-qwen4")) or "keepread" in (getattr(self, "ready_words", None) or ())
        # R122: a stopped (cut) request keeps its conversation LIVE at the token it
        #  reached, also in the middle of a prompt read, and the next request continues from it or parks it -
        #  engines/qfn/src/program/generate.cpp #1620 ("stopped between two windows ... it stays the live
        #  conversation", printed as "cancelled request keeps its conversation: N tokens live") and, for a read cut
        #  BETWEEN two layers, the P125j keep ("the read paused at chunk c, layer l: ... MiB of chunk rows stay
        #  with it", the rows parked with the conversation since P125x).  The batch side: the old-school leg keeps
        #  the cut read by that same pause (P125m, pauses_batch_read below), the slot-admit machine's read by its
        #  slot keep (G10, keeps_stopped_batch_read below) - the read preemption of Service._sliced fires for this
        #  engine with or without batch, the batch half only on one of those two words.

        @property
        def pauses_batch_read(self) -> bool:
            """The engine stops an old-school --batch prompt read (the main loop's concurrent reader leg) at a
            LAYER boundary and keeps what it read, rows included: its INFO batch line says `layer_pause=1`
            (generate.cpp, while Prefill::layer_pause_wanted() - SAGUARO_LAYER_PAUSE, default on).  With this the
            cut lands within one layer pass and the next request goes on at the saved layer; without it (older
            engine, or SAGUARO_LAYER_PAUSE=0) such a read runs to its end rather than lose what it read."""
            return bool(self.batch) and str(self.info.get("layer_pause") or "") == "1"

        @property
        def keeps_stopped_batch_read(self) -> bool:
            """G10: this engine's build keeps a stopped BATCH-slot read on the slot-admit machine's leg (INFO
            slot_keepread=1, paired with the engine's keep_stopped_read): its BRA 0 cancel carries kept=<n>, the
            driver books the slot as holding that part and the same prompt's next BGEN continues the read there.
            An engine that says neither this nor `layer_pause=1` still drops a stopped batch read, so _sliced
            leaves those run to their end."""
            return bool(getattr(self, "slot_keepread", False))
        vram_reserve = QE.StrataEngine.vram   # the VRAM give-back command; self.vram (below) is the Monitor's lines

        def __init__(self, *a, **kw):
            self._tls = threading.local()                # (this request's own prompt progress: Service._progress)
            self._reader = None                          # the thread reading its prompt now (QFN: one at a time)
            self.vram = []                               # the engine's start-up "VRAM dev=..." lines (gpu_map.parse)
            self.vlen_lines: queue.Queue = queue.Queue()  # the VLEND / VRECLAIM answers (see _pump), kept from lines
            super().__init__(*a, **kw)
            # P2 item 5: the engine's ledger report rides the INFO lines the driver already parses (its ready loop
            # and pump, serve/qfn_engine.py - no driver change); this is the one load print (OBS-4), once per
            # start: __init__ is what every load path ends in (the first start, a restart after death, a context
            # reload), and an engine that says nothing prints nothing
            mem_ledger.say_load_table(self)

        def _as_death(self, e):
            """A death the QFN driver raised as its own class (serve/qfn_engine.py) as this server's EngineDied:
            every request-path handler catches this server's by name (#27), and a driver's class escaping them ended
            the request with no answer at all - the empty body after a kill -9 whose restart could not get the card
            back (F2, the P40 12-04).  The crash page's fields ride along."""
            out = EngineDied(str(e))
            out.exit_code = getattr(e, "exit_code", None)
            out.lines = getattr(e, "lines", None)
            return out

        def restart(self, *a, **kw):
            """The driver's restart with its own death classes as this server's (F2, as generate() below): a request
            that dies mid-answer and is started again here (Service._sliced) ends with a clean 503, not an empty
            body."""
            try:
                super().restart(*a, **kw)
            except (QE.EngineDied, QE.EngineStuck) as e:
                raise self._as_death(e) from e

        def _pump(self):
            """The driver's reader with the lend answers diverted: wrap the line queue before the pump starts, so a
            VLENT / VRECLAIMED line (or the ERR answering one) reaches vision_lend / vision_reclaim and no request."""
            if getattr(self, "vlen_lines", None) is None:
                self.vlen_lines = queue.Queue()
            if not isinstance(self.lines, _VlenLines):
                wrapped = _VlenLines(self.vlen_lines, self.info, self._vram_follow, self._slots_grow)
                while True:                              # (whatever the driver queued between start and here)
                    try:
                        wrapped.put_nowait(self.lines.get_nowait())
                    except queue.Empty:
                        break
                self.lines = wrapped
            super()._pump()

        def _vram_follow(self, line: str) -> None:
            """A `VRAM dev=...` line at any time (PLAN-vram-live: the engine's split follows the cards): the Monitor's
            map of that GPU follows it, as the GLM driver's _vram_line does - never a request's line, never the
            answer to a `VRAM <mib>` command (whose own answer carries no dev=)."""
            part = gpu_map.parse(line)
            if not part:
                return
            part["at"] = time.monotonic()
            hit = [v for v in self.vram if v.get("dev") == part["dev"]]
            if hit:
                self.vram = [part if v.get("dev") == part["dev"] else v for v in self.vram]
            else:
                self.vram = self.vram + [part]

        def _slots_grow(self, info) -> None:
            """batch-slots-regrow (PLAN-batch-slots-regrow): the engine's joined INFO facts (its _VlenLines
            calls this after every fold): an INFO batch_slots=N that grew means the engine placed an owed
            --batch slot late - the slot tables grow with it and the room waiters wake onto the new slot
            (the engine's own line: it never refused or stopped over the shortfall, D-041/D-044).  The
            standalone driver's _pump_dispatch hooks the same grow for its own INFO path."""
            n = info.get("batch_slots")
            if isinstance(n, int) and n > self.batch:
                self._grow_slots(n)

        def vision_lend(self, mib: int, timeout: float = 45.0) -> dict:
            """`VLEND <mib>` (the engine's INFO says vision_lend=1): CUDA0 lends the picture encoder that much VRAM -
            its expert cache gives it at the next quiet moment while the batch slots keep decoding.  -> the VLENT
            line's figures (free_mib, cache_mib); raises ValueError with the engine's reason, EngineDied when it
            ended.  The room stays held until vision_reclaim (the engine keeps CUDA0's floor raised meanwhile)."""
            return self._vlen_command(f"VLEND {int(mib)}", "VLENT", timeout)

        def vision_reclaim(self, timeout: float = 45.0) -> dict:
            """`VRECLAIM`: the encoder is gone - drop the extra floor and let CUDA0's expert cache grow back over the
            free VRAM (refilled from the profile as the batch loop does).  -> {cache_mib}; ValueError, EngineDied."""
            return self._vlen_command("VRECLAIM", "VRECLAIMED", timeout)

        def vision_overrun(self, mib: int):
            """`VOVER <mib>` (P3 item 10, Q12): the picture encoder overran its loan by mib MiB - an interim line the
            engine absorbs through the give-way table in order (p3-vision-loan-engine).  Fire-and-forget: it has no
            answer line, it never waits, and it never stops or interrupts the encode that overran."""
            if not self.alive():
                return
            self._send(f"VOVER {int(mib)}")

        def _vlen_command(self, cmd: str, want: str, timeout: float) -> dict:
            if not self.alive():
                raise self._as_death(QE.EngineDied("the engine is not running"))   # (F2: this server's class - the
            while True:                                    #  request path catches it by name)
                try:
                    self.vlen_lines.get_nowait()
                except queue.Empty:
                    break
            self._send(cmd)
            end = time.monotonic() + timeout
            while True:
                try:
                    line = self.vlen_lines.get(timeout=max(0.1, end - time.monotonic()))
                except queue.Empty:
                    if self.ended or not self.alive():
                        raise self._as_death(QE.EngineDied("the engine ended")) from None
                    raise LendTimeout(f"the engine did not answer the {cmd} command") from None
                if line is None:
                    raise self._as_death(QE.EngineDied("the engine ended"))
                line = line.strip()
                if line.startswith("ERR"):
                    raise ValueError(line[4:].strip() or f"the engine refused the {cmd} command")
                if line.startswith(want):
                    out = {}
                    for kv in line.split()[1:]:
                        k, _, v = kv.partition("=")
                        out[k] = int(v) if v.lstrip("-").isdigit() else v
                    self.info["vlen"] = out
                    return out

        def _ready_line(self, line):
            """The handshake's start-up lines (EngineClient.wait_ready's per-line hook - serve/engine_client.py,
            the base's _ready_pump seam moved): the engine's `VRAM dev=...` lines become self.vram, the Monitor's
            GPU map's start-up figures (gpu_map.parse, as the base's _ready_pump took them); every other line is
            none of this engine's - the handshake itself reads up to READY and keeps the INFO facts."""
            if not line.startswith("VRAM "):
                return
            part = gpu_map.parse(line)
            if not part:
                return
            part["act_own"] = 1              # (act: everything else on the card - gpu_map.view uses NVML)
            part["at"] = time.monotonic()    # (the Monitor says how fresh each card's split is)
            self.vram.append(part)

        def _take_control(self, *a, **kw):
            got = yield from super()._take_control(*a, **kw)
            if got is not False:
                self._reader = threading.get_ident()
            return got

        def generate(self, ids, max_new, sampling, cancel, embeddings=None):
            me = threading.get_ident()
            self._tls.own_pp = None
            cb = getattr(self._tls, "on_read", None)     # (engine-total read rate: Service._note_read)
            seen, base = 0, None
            hb_seen = 0.0                                # (U5 heartbeat: the last solo RHB line's time)
            solo = not int(getattr(self, "batch", 0) or 0)
            try:
                with contextlib.closing(super().generate(ids, max_new, sampling, cancel, embeddings)) as _inner:
                    # (closed on any exit: Python 3.12 ran the inner STOP + drain only when the outer one was freed)
                    for t in _inner:
                        hb = (getattr(self, "read_live", None) or {}).get("solo")   # U5 read heartbeat: the solo read's
                        if hb and (self._reader == me or solo) and hb.get("t", 0.0) > hb_seen:   #  own, once per RHB
                            hb_seen = hb["t"]                    # line (~1 per s; the line itself wakes this loop)
                            hcb = getattr(self._tls, "on_hb", None)
                            if hcb is not None:
                                hcb(hb)
                            pg = self.progress               # (QFN's PP counts positions:
                            rel = (pg[1] == hb.get("new")) if pg else not hb.get("reused")   # follow the PP's own)
                            if rel and hb.get("stage") == "read" and hb.get("new"):   # (the log line's position between PP
                                d, p = int(hb.get("done") or 0), hb.get("pass")   #  lines: the beat's done plus
                                if p and p[1] > 0 and hb.get("chunk") and hb.get("pos0") is not None \
                                        and hb["pos0"] - int(hb.get("reused") or 0) == d:   # the unit in flight's
                                    d += hb["chunk"] * p[0] // p[1]                       # passed share)
                                prev = getattr(self._tls, "own_pp", None)
                                pos = min(int(hb["new"]), d)
                                if not prev or not prev[0] or pos > prev[0][0]:
                                    self._tls.own_pp = ((pos, int(hb["new"])), hb.get("rate") or (prev[1] if prev else None))
                        if (self._reader == me or solo) and self.progress:
                            new = getattr(self, "progress_new", None)
                            rms = getattr(self, "progress_read_ms", None)
                            if new is not None:
                                # PLAN-qfn-per-request-read-stats: the engine counts THIS request's read itself - PP's
                                # new_read= from where the read started (a restored conversation's positions never look
                                # like reads) and read_ms= the time that read has actually run.  No RESUME base needed:
                                # this chat's row and the engine-total window both take the engine's own figures.
                                rate = new / (rms / 1000.0) if new and rms and rms > 0 else self.prefill_tok_s_mean
                                self._tls.own_pp = (self.progress, rate)
                                if new > seen:
                                    seen = new
                                    if cb:
                                        cb(new, rate, False, False, rms if rms > 0 else None)
                            else:                                # (an engine before the fields: the old RESUME base)
                                self._tls.own_pp = (self.progress, self.prefill_tok_s_mean)
                                if cb and self.progress[0] > seen:   # the PP line's steps, counted from where this read starts:
                                    if base is None:                # only from RESUME's reused prefix: without it (a restored
                                        r = int(getattr(self, "reused", 0) or 0)   # conversation) where the read starts
                                        if not 0 < r <= self.progress[0]:          # unknown - count nothing until the exact
                                            continue_count = False                 # figures at its end (Service._read_exact)
                                        else:
                                            base, continue_count = r, True
                                    if base is not None:
                                        seen = self.progress[0]
                                        cb(max(0, seen - base))
                        rd = getattr(self, "read_done", None)    # RDONE: this solo read ended with its exact figures
                        if rd is not None and (self._reader == me or solo):
                            self.read_done = None                # (consume: never the next request's)
                            if cb:
                                n_done, ms_done = rd
                                cb(n_done, n_done / (ms_done / 1000.0) if n_done and ms_done > 0 else None,
                                   True, False, ms_done if ms_done > 0 else None)
                        yield t
            except QE.QueueWaitExpired as e:   # (ERR-10 / SCHED-11: the client's own deadline ran out in the
                raise WaitExpired(str(e)) from e   #  driver's queue wait - a 503 that says wait_expired, never
                                                   #  an engine's death)
            except QE.EngineDied as e:         # (F2: the driver's own death classes as this server's: the request
                raise self._as_death(e) from e     #  ends with a clean 503, never an exception no handler catches -
                                                   #  the empty body after a kill -9 (P40, 12-04))

        def _admission_wait(self, slot, cancel, live):
            """SAGUARO_SLOT_ADMIT: the admission reads beside the decoding slots, on its own lines: BRP <slot>
            <done> <total> <ms> <tok/s> [new_read=<n> read_ms=<ms>] steps its progress, BRA <slot> 1 prompt=N
            reused=R read_ms=M the engine's own figures.  The queue view below feeds both into the engine-total
            read rate - with the per-request fields (PLAN-qfn-per-request-read-stats) it takes them straight:
            this chat's new_read over its own read_ms; an engine before the fields falls back to the position
            deltas since the read's first BRP and the BRA's totals - and passes every line through untouched."""
            start = getattr(self._tls, "on_read_start", None)
            if start is not None:
                start()                                  # (its BGEN is out: the engine's read starts now, not the slot wait)
            fact = getattr(self._tls, "on_turn", None)
            if fact is not None:
                fact(slot=slot, mode=live.get("mode"),      # the turn record's slot, mode and tier: the engine's
                     tier=live.get("tier"))                 #  placement answer for this BGEN (D-003), stamped on
                                                            #  this request's own live record by the BPLACE booking
                                                            #  (qfn_engine's _book_bplace_line) - the shared _bplace
                                                            #  is read after the ctl lock is released and a
                                                            #  concurrent request can reset and answer over it
            cb = getattr(self._tls, "on_read", None)
            if cb is None:
                return (yield from super()._admission_wait(slot, cancel, live))
            base = int(getattr(self._tls, "read_leg_base", 0) or 0)   # counted before this admission's leg (legs add up)
            tls = self._tls
            eng = self                                                 # (U5 heartbeat: read_live, kept by the pump)
            hb_seen = [0.0]                                            # the last RHB line's time for this slot

            class _ReadCounted:
                def __init__(self, q):
                    self._q = q
                    self.first = None

                def __getattr__(self, name):          # put/put_nowait/empty...: the driver's pump still feeds the queue
                    return getattr(self._q, name)

                def get(self, timeout=None):
                    line = self._q.get(timeout=timeout)
                    if line:
                        f = line.split()
                        try:
                            if f[:1] == ["RHB"]:      # U5 read heartbeat (PLAN-u5-read-heartbeat): this slot's
                                entry = (getattr(eng, "read_live", None) or {}).get("slots", {}).get(slot)
                                if entry is not None and entry.get("t", 0.0) > hb_seen[0]:  # the pump kept read_live
                                    hb_seen[0] = entry["t"]                                 # current before routing
                                    hcb = getattr(tls, "on_hb", None)                       #  the line itself
                                    if hcb is not None:
                                        hcb({**entry, "done": base + entry["done"]})        # (legs add up, as on BRP)
                                        #  (review round 8, low - documented, not fixed: ONLY done
                                        #  shifts by base; pos0/new/reused stay engine-relative, so
                                        #  once a slice's base > 0 (set by its BRA below) the share
                                        #  guard's pos0 - reused == done and new > done cannot hold
                                        #  and this leg gets NO in-flight share - it books whole
                                        #  units, the P124v behavior: direction-safe (never above
                                        #  the engine's pair, the same conservative class as the
                                        #  split card, REPORT open question 3) but the plan's
                                        #  never-0-after-the-first-RHB property then holds for a
                                        #  whole read and its FIRST leg, not for a slice's legs
                                        #  after their BRA.)
                            if f[:2] == ["BRP", str(slot)] and len(f) >= 4 and f[2].isdigit() and f[3].isdigit():
                                kv = dict(x.partition("=")[::2] for x in f[5:] if "=" in x)
                                rate = float(f[5]) if len(f) >= 6 else None
                                pos = int(f[2])
                                if kv.get("new_read") is not None:
                                    # PLAN-qfn-per-request-read-stats: the engine counts THIS request's read on the
                                    # slot's own line - new_read= its tokens from where the read started (never its
                                    # reused / parked prefix), read_ms= the time that read has actually run.  No
                                    # first-position delta, no shared reader's rate: the legs add up in base.
                                    # P124v: read_ms minus its stage_ms (the K/V staging, an engine before the
                                    # field says 0) is the read's own READ time the rate divides by.
                                    new = int(float(kv["new_read"]))
                                    rms = float(kv.get("read_ms") or 0) or None
                                    sm = float(kv.get("stage_ms") or 0)
                                    if rms is not None and sm > 0:
                                        rms = max(0.0, rms - sm) or None
                                    own = new / (rms / 1000.0) if new and rms and rms > 0 else rate
                                    tls.own_pp = ((pos, int(f[3])), own)
                                    cb(base + new, own, False, False, rms)
                                else:                    # (an engine before the fields: the position-delta guess)
                                    if self.first is None or pos < self.first:
                                        self.first = pos                 # (where this read starts: the reused prefix)
                                    cb(base + pos - self.first)          # (positions read since: a real count)
                                    tls.own_pp = ((pos, int(f[3])), rate)  # (this chat's row shows its own read)
                            elif f[:2] == ["BRA", str(slot)] and f[2:3] == ["1"]:
                                kv = dict(x.partition("=")[::2] for x in f[3:] if "=" in x)
                                new = max(0, int(kv["prompt"]) - int(kv.get("reused") or 0))
                                ms = max(0.0, float(kv.get("read_ms") or 0)   # P124v: the read's own READ time:
                                              - float(kv.get("stage_ms") or 0))   #  the staging part is left out
                                tls.read_leg_base = base + new   # (a later leg of the same request counts from here)
                                fact = getattr(tls, "on_turn", None)
                                if fact is not None and kv.get("stage_ms"):
                                    fact(restore_ms=float(kv["stage_ms"]))   # (the turn record's restore_ms)
                                cb(base + new, new / (ms / 1000) if ms > 0 and new else None, True, False,
                                   ms if ms > 0 else None)     # (the engine's own read_ms rides along: its clock)
                        except (KeyError, ValueError, IndexError):
                            pass                                       # (a line this view cannot read is none of its business)
                    return line

            q0 = live.get("q") or self.slot_q[slot]       # (the placement's own queue, as the base reads it)
            live["q"] = _ReadCounted(q0)
            try:
                return (yield from super()._admission_wait(slot, cancel, live))
            finally:
                live["q"] = q0

        @property
        def multi(self) -> int:
            return int(getattr(self, "batch", 0) or 0)

        def pause(self, keep: bool = False):
            pass

        def waiting_behind(self, seconds: float) -> set:
            return set()

        def started(self, rids) -> bool:
            return True

        # (set_context: the driver's own - it rewrites --max-context in the spawn command and the shared
        #  _restart_with() (serve/admin.py) starts the engine again with it, as it does for the other engines)

        def stop(self, timeout: float = 60.0):
            pass   # (each request stops its own slot - BSTOP - when its consumer goes; no engine-wide STOP)

    return QfnEngine


def card_hold_check(cfg: dict) -> str | None:
    """The card hold's question for a start of this config (tools/card_hold.py): the refusal line when a live hold
    covers its GPUs and this process is not the holder's own (SAGUARO_HOLD_TOKEN), else None; an ignored hold
    (expired, its process gone, unreadable) is said in one line."""
    why, notes = card_hold.check_start(card_hold.cards_of_config(cfg))
    for n in notes:
        print(f"[saguaro] ({n})", flush=True)
    return why


_ASKER = threading.local()   # (PLAN card-hold item 4: the request this handler thread serves, in words)


def note_asker(svc, headers, client: str | None, model) -> None:
    """A model request arrived: remember who sent it for this thread (a start again after an idle unload names it),
    and the first one after the load gets the load's "who asked" line (under llama-swap the request that started
    this server - llama-swap holds it until the load is done, then passes it through)."""
    _ASKER.words = f"for model {model!r} " + card_hold.asker_words(headers, client) if model else \
        card_hold.asker_words(headers, client)
    pending, svc.asker_pending = getattr(svc, "asker_pending", None), None
    if pending:
        print(f"[saguaro] {pending}: {_ASKER.words}", flush=True)


def asked_by() -> str:
    """"(asked by a request for model 'x' from 10.0.0.5 (User-Agent ...))" - the current thread's request, or ""."""
    words = getattr(_ASKER, "words", "")
    return f"(asked by a request {words})" if words else ""


def card_hold_refused(cfg: dict, why: str) -> int:
    """A start the card hold refuses: the line on stderr (a supervisor's log - llama-swap reports the load failed at
    once) and in the run's log, exit EXIT_HELD; nothing touched a GPU and no engine started."""
    line = f"[saguaro] does not start: {why}"
    print(line, file=sys.stderr, flush=True)
    if cfg.get("log"):
        try:
            with open(cfg["log"], "a", encoding="utf-8") as f:
                f.write(time.strftime("%Y-%m-%d %H:%M:%S ") + line + "\n")
        except OSError:
            pass
    return card_hold.EXIT_HELD


def settings_refused(cfg: dict, why: str) -> int:
    """A start the config's "settings" block refuses (settings_schema.connection_refusal): the line on stderr and in the
    run's log, exit EX_CONFIG; nothing listened, no engine started.  `why` names keys, never a value."""
    line = f"[saguaro] does not start: {why}"
    print(line, file=sys.stderr, flush=True)
    if cfg.get("log"):
        try:
            with open(cfg["log"], "a", encoding="utf-8") as f:
                f.write(time.strftime("%Y-%m-%d %H:%M:%S ") + line + "\n")
        except OSError:
            pass
    return settings_schema.EX_CONFIG


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--engine", choices=["mock"], default=None,
                    help="mock: the scripted engine (tests, no GPU). Without it the real engine runs and its driver "
                         "comes from the config (engine_kind); --config is then required")
    ap.add_argument("--config", help="the engine's config (JSON: exe, args, cwd, tokenizer, model_name), "
                                     "written by setup.py; the exe picks the driver (engine_kind)")
    ap.add_argument("--host", default=None,
                    help="the address to listen on: 127.0.0.1 = this PC only (the default), 0.0.0.0 = also other devices "
                         "on your network (set an API key); also \"host\" in the config")
    ap.add_argument("--allow", default=os.environ.get("SAGUARO_ALLOW", ""),
                    help="answer only clients in these networks, e.g. 192.168.40.0/22 (several separated by commas; "
                         "this PC is always let in); also \"allow\" in the config.  Empty = every client --host reaches")
    ap.add_argument("--script", action="append",
                    help="the mock engine's answer (default: a short greeting); given more than once, requests get "
                         "them in turn and the last one repeats")
    ap.add_argument("--port", type=int, default=8095)
    ap.add_argument("--gpu", help="the GPU to run on, as nvidia-smi numbers them, or several for a layer split "
                                  "(\"0,2\"; also \"gpu\" in the config)")
    ap.add_argument("--tokenizer", default=str(ROOT / "pack/full/tokenizer"),
                    help="pack tokenizer directory (falls back to a byte tokenizer if absent)")
    ap.add_argument("--open", action="store_true", help="open the local page in the browser once the model is ready")
    ap.add_argument("--idle-unload", type=float, default=None, metavar="SECONDS",
                    help='unload the model after this many seconds without requests, so other programs can use the GPU '
                         'memory and the RAM; the next request loads it again (also "idle_unload_s" in the config; '
                         '0: never)')
    ap.add_argument("--pin-model", action="store_true",
                    help="pin the model that runs: a request that would switch it (llama.cpp's /models/load, a chat's "
                         "load-by-name, an Ollama /api request naming another installed model) is refused with a 409 "
                         'naming the loaded model; the Models page\'s Switch still works (also "pin_model": true in '
                         'the config)')
    ap.add_argument("--fit-max-tokens", action="store_true",
                    help="clamp max_tokens to the remaining context instead of rejecting the request "
                         "(default: reject with 400, like llama.cpp; also \"fit_max_tokens\": true in the config)")
    ap.add_argument("--slot-save-path", default=None, metavar="DIR",
                    help="enable POST /slots/0?action=save|restore {\"filename\": NAME} (llama-server's API): the "
                         "conversation the engine holds, to or from DIR/NAME between two requests (also "
                         "\"slot_save_path\" in the config; the QFN engine only - an engine without session files, "
                         "or one running parallel requests, answers 501)")
    ap.add_argument("--api-key", default=os.environ.get("SAGUARO_API_KEY", ""),
                    help="require this key on /v1/* (Authorization: Bearer ... or x-api-key); several separated by "
                         "commas; also $SAGUARO_API_KEY")
    ap.add_argument("--mcp-config", help="a JSON file with MCP servers in Claude Desktop's format ({\"mcpServers\": "
                                         "{...}}); the web app's chat can use their tools (also \"mcp_servers\" in "
                                         "the config)")
    ap.add_argument("--parent-pipe", action="store_true",
                    help="stdin is a pipe from the program that started this server (saguaro.py), open while it runs: "
                         "when it closes - that program ended, however it ended - the server stops as on Ctrl+C "
                         "(on Linux also when its parent process ends)")
    ap.add_argument("--exit-on-fail", action="store_true",
                    help="end the process when the model fails to load, instead of keeping the port up with the "
                         "page that says what went wrong (under a supervisor the process ends on a failed load "
                         "either way)")
    a = ap.parse_args()
    if a.config:                                         # (--config given as the old name after the 1.2.2 rename:
        a.config = str(config_names.resolve(Path(a.config)))   #  a path llama-swap or systemd was given keeps working)
    clean_stale_picture_dirs()
    stop = threading.Event()
    stop_signals(stop)                                  # before any engine starts (#1181); ends it if one comes then
    cfg = json.loads(Path(a.config).read_text(encoding="utf-8-sig")) if a.config else {}   # (a BOM: Notepad)
    kind = "mock" if a.engine == "mock" else engine_kind(cfg)
    block_kind, way_back = kind, ""                     # (who reads the config's "settings" block: the QFN engine does
    if kind == "batch" and qfn_host.wanted(cfg):        #  on the model host too) - a Qwen config over the shared model host
        from serve import qfn_engine as QE
        if a.gpu is not None:                           # (the cards of the host's layout, before it is made)
            cfg["gpu"] = a.gpu
        try:
            cfg, why = qfn_host.served(cfg, lambda: QE.engine_args(cfg), VAR_DIR / "qfn-host")
        except ValueError as e:
            ap.error(f"{e}.  {qfn_host.WAY_BACK}")
        kind = engine_kind(cfg)
        if why:
            print(f"[saguaro] saguaro-qfn serves this config: {why}", flush=True)
        else:
            way_back = qfn_host.WAY_BACK
            print("[saguaro] the model host (saguaro-model) serves this Qwen config; its own way: "
                  + "; ".join(cfg.pop("host_notes")), flush=True)
            if unused := cfg.pop("host_ignored"):
                print(f"[saguaro] set, but without effect on the model host: {', '.join(unused)}", flush=True)
            atexit.register(Path(cfg["env"][qfn_host.FILE]).unlink, True)
    if kind is None:
        ap.error("needs --config (its exe picks the driver: the batch driver for a Qwen3.8-Flash-Next config, the "
                 "line driver for the others), or --engine mock for the scripted engine")
    # a "settings" block that sets who can connect where nothing reads it: no start, before anything listens or loads
    # (the flags as this start and - from a switch - the next one get them)
    given = {"host": a.host, "api_key": a.api_key, "allow": a.allow}
    if why := settings_schema.connection_refusal(cfg, given):
        return settings_refused(cfg, why)
    if kind != "mock":                                  # the card hold (PLAN card-hold): before ANY GPU work
        why = card_hold_check(cfg)
        if why:
            return card_hold_refused(cfg, why)
    apply_server_env(cfg)
    if not isinstance(sys.stdout, StampedStdout):       # (#783: a time before each [saguaro] line, in the log too)
        sys.stdout = StampedStdout(sys.stdout)
    # the server's own lines go to the run's log as well (the engine writes its stderr there): a run whose terminal
    # was closed leaves the record a stuck queue needs (SAGUARO_SERVER_LOG=0 keeps them on the terminal only)
    _srv_log = os.environ.get("SAGUARO_SERVER_LOG")
    if _srv_log is None:
        _srv_log = str(cfg.get("log") or "")
    if _srv_log.strip().lower() not in ("", "0", "off", "no", "false", "none"):
        tee_server_log(_srv_log)
    # (1.4 P6: an old flag / config key still works - the one start line, in the log too, names the
    #  settings key that replaces it, where this engine reads that key.  flags=False when saguaro.py spawned this server with
    #  --parent-pipe: the parent passes --port/--host/--api-key/--gpu, the user typed none of them;
    #  the config's own keys get their line here whatever the start)
    if note := settings_schema.deprecation_note(sys.argv, cfg, flags="--parent-pipe" not in sys.argv, driver=block_kind):
        print(note, flush=True)
    if note := settings_schema.unread_note(cfg, block_kind, given):        # (the block's keys without effect: one line)
        print(note, flush=True)
    if note := settings_schema.dead_switch_note(os.environ, cfg, block_kind):   # (switches 1.4 stopped reading: one line)
        print(note, flush=True)
    if a.gpu is not None:
        gone = CV.set_gpus(cfg, int(a.gpu) if a.gpu.strip().isdigit() else a.gpu)
        if "copies" in gone:
            print(f'[saguaro] "copies" is for {len(gpu_list(models.read(a.config)))} GPUs: this start runs one engine on '
                  f'--gpu {a.gpu}', flush=True)
    a.host = a.host or cfg.get("host") or "127.0.0.1"   # issue #26: the run scripts pass no --host, the config can
    api_key = a.api_key or cfg.get("api_key", "")
    try:
        allow = parse_allow(a.allow or cfg.get("allow"))
    except ValueError as e:
        ap.error(str(e))
    supervisor = os.environ.get("SAGUARO_SUPERVISOR") or supervisor_name()
    # the page answers on this port from the first second of the load (issue #20); this bind doubles as the old
    # "is the port free" check: a second start stops here, before the minutes of loading.  SAGUARO_SWITCH=1 (set by
    # saguaro.py when it starts again because the page switched models, P125m): this load is a switch - /health says
    # "switch", /v1/models keeps listing, and a page that already shows the app keeps it on screen and waits.
    load_state = LoadState(cfg.get("model_name", "qwen3.8-flash-next"), log_path=cfg.get("log"),
                           api_key=api_key, supervisor=supervisor, switching=os.environ.get("SAGUARO_SWITCH") == "1",
                           family=maya_quants.family_of(cfg) if cfg and kind != "mock" else "",   # (P125m: whose
                           config_path=str(Path(a.config).resolve()) if a.config else None)   # (milestones its log has)
    load_state.engine_exe = cfg.get("exe")
    try:
        httpd = serve_loading(load_state, host=a.host, port=a.port, allow=allow)
    except OSError:
        ap.error(f"port {a.port} is already in use - is Saguaro (or another server) already running? "
                 f"Close it, or start this one with a different --port")
    load_state.port = httpd.server_address[1]
    load_state.start_flags = given                      # (the page's "start again" buttons ask the refusal first)
    if cfg.get("copies") and kind != "host":
        print('[saguaro] "copies" has no effect here: only the model host (saguaro-model) runs several', flush=True)
    if kind == "host" and cfg.get("tokenizer") == "gguf":   # (the pack's own tokenizer and template, from its GGUF)
        try:
            cfg["tokenizer"] = str(model_host.gguf_tokenizer_dir(cfg["pack"], VAR_DIR))
        except Exception as e:  # noqa: BLE001 - named: the pack carries no tokenizer this reader knows
            ap.error(f"the pack's tokenizer could not be read from {cfg.get('pack')}: {e}")
    if cfg.get("tokenizer"):
        a.tokenizer = cfg["tokenizer"]
    tok = ByteTokenizer()
    if kind == "host" and cfg.get("tokenizer") == "bytes":   # (a test pack without a tokenizer: bytes in its vocab)
        tok = model_host.ByteIdTokenizer()
    tpath = Path(a.tokenizer)
    if (kind in ("line", "batch") or (kind == "host" and cfg.get("tokenizer") != "bytes")) \
            and not (tpath / "vocab.json").exists():   # (a host pack's tokens are never bytes unless it says so)
        ap.error(f"the model's tokenizer is missing ({tpath / 'vocab.json'}); run setup again")
    try:                                                    # the load (issue #20): if it fails, the port keeps
        if (tpath / "vocab.json").exists():                 #  answering with the failed page instead of dying
            try:                                            # upstream-bugs-1211 (Basalt 5c135698f): the
                import strata_tokenizer as ST               #  tokenizer's own packages fail the model's check
            except ImportError as e:                        #  here, by name - a Python without `regex` failed
                raise RuntimeError(f"the model's tokenizer needs a Python package this start lacks ({e}); "
                                   "install it - for a missing 'regex': pip install regex - and start again") \
                    from None                               #  the load with a bare "No module named ..."
            tok = ST.Tokenizer.from_dir(tpath)              # with the pack's own pre-tokenizer (GLM: glm4, #27)
        hub = hub_from_config(cfg, a.mcp_config)            # before the minutes of loading: a bad entry stops here
        vcfg = None                                         # (the normalized vision config the line branch's vision_plan produces; None for batch/mock)
        if kind == "line":
            vision = None
            env = child_env(cfg)
            if note := ds4_one_gpu_switch_note(cfg, env):
                print(note, flush=True)
            sampling_defaults = sampling_defaults_from_config(cfg)
            if "sampling" not in cfg:                       # (a config without them: the model's own, not none)
                sampling_defaults = maya_quants.model_defaults(cfg)[0]
            if sampling_defaults:
                pretty = ", ".join(f"{k}={v}" for k, v in sampling_defaults.items())
                print(f"[saguaro] sampling defaults from the {'config' if 'sampling' in cfg else 'model'}: {pretty}",
                      flush=True)
            vcfg_in = cfg.get("vision") or None
            if vcfg_in and cfg.get("log"):
                Path(cfg["log"]).parent.mkdir(parents=True, exist_ok=True)   # (#2334: a deleted log folder is recreated)
            vlog = (open(cfg["log"], "a", encoding="utf-8") if cfg.get("log") else None) if vcfg_in else None
            # pictures: the encoder's environment, whether it runs on demand, and the engine's environment (one function,
            # also the bench's: tools/maya_bench.py start_command)
            vmem_file = Path(a.config).resolve().with_name("vision-memory.json")
            vcfg, venv, on_demand, fp, engine_env = vision_plan(cfg, env, vmem_file)
            # P3 item 10 (MEM-13, D-031): the planned loan - the peak stored at the tower's maximum input - rides to
            # the engine at load as --vision-loan-mib, the one number the planner counts (CTX-3, p3-plan-at-load).
            # Read from the NORMALIZED config (vision_plan's): on the on-demand path the measurement is stored under
            # the cap it chose and the config's max_tokens is re-stamped to it - the raw config's 4096 default would
            # name a key never written on a card whose chosen cap is below 4096, and the loan would be missed
            loan_gpu = (gpu_list(cfg) or [0])[0]
            loan_args = vision_loan_args(vcfg, vmem_file, loan_gpu)
            if loan_args:
                print(f"[saguaro] images: the planned vision loan is {loan_args[1]} MiB (the stored peak at the tower's "
                      "maximum input); the engine is told --vision-loan-mib", flush=True)
            vgpu_in = vcfg_in.get("gpu") if vcfg_in else None
            gpu_in = vgpu_in is True or (isinstance(vgpu_in, int) and not isinstance(vgpu_in, bool))
            if on_demand:
                print(f"[saguaro] images: the vision encoder needs {fp[1] / 2**30:.2f} GB on this GPU at up to {fp[0]} "
                      "image tokens", flush=True)
            elif gpu_in and vcfg and vcfg.get("gpu") is False:
                print("[saguaro] images: the vision encoder could not be measured on the GPU - it runs on the CPU",
                      flush=True)
            if vcfg and not on_demand:
                print("loading the vision encoder ..." + (f" (GPU {vgpu_in}, resident)"
                      if isinstance(vgpu_in, int) and not isinstance(vgpu_in, bool) else ""), flush=True)
                vision = Vision(vcfg, log=vlog, env=venv)
            print("loading the model (the first start takes a minute or two) ...", flush=True)
            if len(gpu_list(cfg)) > 1 and models.family(cfg) not in ("ik2", "ling"):
                print(f"[saguaro] layer split across GPUs {gpu_list(cfg)} ({cfg.get('layer_split') or 'auto'})", flush=True)
            t0 = time.time()
            engine = StrataEngine(cfg["exe"], engine_args(cfg) + loan_args, cwd=cfg.get("cwd"), log=cfg.get("log"), env=engine_env)
            engine.load_s = round(time.time() - t0, 1)      # (the dashboard's estimate of a reload: this start's time)
            warn_tight_ram(engine.info.get("arena_mib"))
            if vision is None and not vcfg and engine.info.get("vision") == "ds4":
                # DeepSeek-V4.1: the engine's own vision tower (the checkpoint's); the server resizes the pictures
                vision = ds4_vision.Vision(ds4_vision.Geometry.from_info(engine.info),
                                           picture_dir("saguaro-ds4-pictures-"), Vision.load)
                room = engine.info.get("vision_room")
                where = (f"{engine.info.get('vision_mib')} MiB kept" if room in (None, "resident") else
                         f"none between pictures, ~{engine.info.get('vision_room_mib')} MiB while one is read, lent by "
                         + {"chunk": "the prompt buffers", "tail": "expert slots", "free": "free memory"}.get(room, room))
                print(f"[saguaro] images: the model's vision tower runs in the engine (GPU {engine.info.get('vision_gpu')}: "
                      f"{where}), up to {vision.g.max_tokens} tokens a picture", flush=True)
            elif vision is None and not vcfg and engine.info.get("vision") == "hy4":
                # Hy4-flash: the engine's own vision tower (the mmproj file in its pack); the server resizes the pictures
                vision = hy4_vision.Vision(hy4_vision.Geometry.from_info(engine.info),
                                           picture_dir("saguaro-hy4-pictures-"), Vision.load)
                # (where a picture's room comes from - the engine's `vision_room`: "chunk" = lent by its prompt buffers)
                where = (f"; no VRAM kept for pictures (~{engine.info.get('vision_room_mib')} MiB while one is read, lent "
                         "by the prompt buffers)" if engine.info.get("vision_room") == "chunk" else "")
                print(f"[saguaro] images: the model's vision tower runs in the engine, up to {vision.g.max_pixels} pixels "
                      f"({vision.g.max_tokens} tokens for a square one) a picture{where}", flush=True)
            elif vision is None and not vcfg and engine.info.get("vision") == "mm3":
                # MiniMax-M3.1-Flash: the engine's own vision tower; the server resizes the pictures
                vision = mm3_vision.Vision(mm3_vision.Geometry.from_info(engine.info),
                                           picture_dir("saguaro-mm3-pictures-"), Vision.load)
                print(f"[saguaro] images: the model's vision tower runs in the engine, up to {vision.g.max_pixels} pixels "
                      f"({vision.g.max_tokens} tokens) a picture", flush=True)
            elif vision is None and not vcfg and engine.info.get("vision") == "off":
                # (DeepSeek-V4.1: its tower did not load - the engine's NOTE line above says why; no pictures offered)
                print("[saguaro] images: OFF - pictures are refused until the vision tower loads (see the line above)",
                      flush=True)
            if on_demand:
                lent = int(engine.info.get("vision_lend") or 0)
                if lent > 0:
                    vision = Vision(vcfg, log=vlog, env=venv, start=False)
                    vision.lend = lambda: engine.command("VLEND", "VLENT")
                    vision.reclaim = lambda: engine.command("VRECLAIM", "VRECLAIMED")
                    print(f"[saguaro] images: the vision encoder starts when a picture arrives, in {lent / 2**30:.2f} GB "
                          "the model lends it", flush=True)
                elif models.family(cfg) == "ik2":
                    # Inkling 2 (its engine lends no memory and keeps none for pictures): the encoder starts when a picture
                    # arrives - on the GPU when its free memory then holds what the encoder measured, else on the CPU -
                    # and ends once the request's pictures are read
                    need, cards = fp[1], gpu_list(cfg) or [0]
                    free_of = amd_gpu_free_bytes if cfg.get("backend") == "hip" else gpu_free_bytes   # (Windows: the Monitor finds the engine's cards with its hipInfo)
                    vision = Vision(vcfg, log=vlog, env=venv, start=False)
                    vision.room = lambda: ik2_vision_gpu(cards, need, free_of)
                    vision.cpu_threads = max(1, (os.cpu_count() or 2) // 2)
                    free = {g: (free_of(g) or 0) for g in cards}
                    print(f"[saguaro] images: the vision encoder starts when a picture arrives - on "
                          f"{'the GPU of ' + ', '.join(map(str, cards)) + ' with the most free memory' if len(cards) > 1 else f'GPU {cards[0]}'}"
                          f" while {need / 2**30:.2f} GB of it is free ("
                          + ", ".join(f"GPU {g}: {b_ / 2**30:.2f} GB" for g, b_ in free.items()) +
                          " now), else on the CPU; no VRAM kept for it", flush=True)
                else:   # the model's GPU memory is too small to lend that much (or an engine without lending)
                    print("[saguaro] images: the model cannot lend the vision encoder its GPU memory here - the encoder "
                          "runs on the CPU", flush=True)
                    vision = Vision(dict(vcfg, gpu=False), log=vlog, env=venv)
        elif kind == "host":
            vision = None
            sampling_defaults = sampling_defaults_from_config(cfg) if "sampling" in cfg else {}
            if "sampling" not in cfg and host_sampling_defaults(cfg):
                sampling_defaults = host_sampling_defaults(cfg)   # (the family's own: Glimmer's generation_config)
                print("[saguaro] sampling defaults from the model: " +
                      ", ".join(f"{k}={v}" for k, v in sampling_defaults.items()), flush=True)
            # the stops: the pack tokenizer's own end ids (a GGUF-built one names them by their GGUF keys - NemoChonk's
            # </s>, Glimmer's <|end_of_text|> / <|eot|>), and <|im_end|> / <|endoftext|> where each is one token of
            # the vocabulary (a text spelling of several tokens is no stop)
            sid = getattr(tok, "special_ids", None) or {}
            stop_ids = sorted({int(sid[k]) for k in ("tokenizer.ggml.eos_token_id", "tokenizer.ggml.eot_token_id", "eos")
                               if isinstance(sid.get(k), int)} |
                              {e[0] for s_ in (IM_END, "<|endoftext|>")
                               for e in [tok.encode(s_, parse_special=True)] if len(e) == 1})
            turn = tok.encode("<|im_start|>", parse_special=True)
            host_kw = dict(died=EngineDied, overflow=ContextOverflow, turn_token=turn[0] if len(turn) == 1 else None,
                           root_token=next((e[0] for s_ in ("<|im_start|>", "<|start|>", "[INST]")
                                            for e in [tok.encode(s_, parse_special=True)] if len(e) == 1), None))
            if cfg.get("copies"):                       # (one engine a card group: serve/host_copies.py)
                engine = host_copies.HostCopies(cfg, stop_ids, gpus=gpu_list(cfg), env_of=child_env, expired=WaitExpired,
                                                here=host_copies.cards_here(cfg, gpu_list(cfg)), **host_kw)
            else:
                env = child_env(cfg)
                engine = model_host.ModelHostEngine(cfg, stop_ids, log_path=cfg.get("log"), env=env, nice=qfn_host.nice(cfg, env),
                                                    **host_kw)
                if cfg.get("session_dir"):              # (chats a start with "copies" saved)
                    host_copies.adopt_strays(cfg["session_dir"], [(None, engine)])
            print(f"[saguaro] model host: {engine.family} ({engine.info.get('model')}), "
                  f"{engine.multi} rows, context {engine.max_context}, drafts {engine.info.get('draft')}", flush=True)
        elif kind == "batch":
            engine, vision, sampling_defaults = start_qfn(cfg, tok, a.config,
                                                          Path(a.config).resolve().with_name("vision-memory.json"))
        else:
            engine, vision, sampling_defaults = MockEngine(tok, a.script or [
                "Thinking about it.</think>\n\nHello from the mock engine."],
                tok_s=float(os.environ.get("SAGUARO_MOCK_TOK_S") or 0) or None), None, {}
    except Exception as e:                                  # the load failed (issue #20): /health now says
        load_state.fail(e, way_back)                        #  {"status": "failed", "error": ...}, the page shows it
        print(f"[saguaro] the model failed to load: {load_state.error}", flush=True)
        if ends_on_failed_load(supervisor, a.exit_on_fail):
            # a supervisor owns the starts: llama-swap retries a start whose process ends, but must not wait on one
            # that stands with a page it will never look at.  Give its /health poll one sight of the failure (rather
            # than a bare closed port), but never wait forever for a check that may never come.  With --exit-on-fail
            # alone nobody polls: end at once.
            if supervisor:
                load_state.failed_seen.wait(60)
            httpd.shutdown()
            end_spawned()                                   # a half-started engine must not outlive this start
            return 1
        here = "127.0.0.1" if a.host in ("0.0.0.0", "", "::") else a.host
        print(f"[saguaro] the page at http://{here}:{load_state.port}/ says what went wrong; Ctrl+C closes it",
              flush=True)
        try:
            wait_for_stop(stop)                             # the standing failed page (a direct start)
        except KeyboardInterrupt:
            pass
        httpd.shutdown()
        end_spawned()
        return 1
    # the model's own chat template (exported with its tokenizer), else the original model's.  A GLM-5.3-Flash pack's
    # copy is the one its GGUF carried (August's): the template zai-org publishes now renders the same prompts and
    # matches tool results to their calls without nested loops (zai-org/GLM-5.3-Flash PR #63: 100 parallel calls
    # 137 -> 6 ms a render), so the server uses the copy shipped here (serve/glm5_chat_template.jinja) for a GLM-5
    # pack.  SAGUARO_PACK_TEMPLATE=1 keeps the pack's own.
    tpl = chat_template_path(tpath)
    chat = ChatTemplate(tpl)
    if kind == "host":   # (the generic host: the pack's template gets its own <s> / </s> - frontend's set_special_tokens)
        chat.set_special_tokens(tok)
    svc = Service(engine, tok, chat,
                  model_name=cfg.get("model_name", "qwen3.8-flash-next"), vision=vision,
                  sampling_defaults=sampling_defaults,
                  fit_max_tokens=a.fit_max_tokens or cfg.get("fit_max_tokens") is True)
    # P3 item 10 (MEM-13): the vision loan the load planned - the stored peak at the tower's maximum input - and the
    # vision-memory.json entry an overrun raises, so _vision_overrun can count, absorb (VOVER) and re-plan it.  The
    # loan and the peak key are read from the NORMALIZED config (the line branch's vision_plan output: on the
    # on-demand path its max_tokens is the cap the measurement chose and stored the peak under - the raw config's
    # 4096 default would name a key never written); the batch (QFN) path plans no cap, so there vcfg stays None and
    # the raw config is the one.
    vcfg_run = vcfg or cfg.get("vision") or None
    if vcfg_run and vcfg_run.get("mmproj"):
        svc.vision_cache_file = Path(a.config).resolve().with_name("vision-memory.json")
        svc.vision_loan_mib = vision_loan_mib(vcfg_run, svc.vision_cache_file, (gpu_list(cfg) or [0])[0])
        if svc.vision_loan_mib is not None:
            svc.vision_peak_mib = svc.vision_loan_mib
            svc.vision_peak_key = vision_cache_key(vcfg_run, (gpu_list(cfg) or [0])[0], vision_max_cap(vcfg_run))
    if getattr(engine, "multi", 0) > 1:                 # n conversations at once: n places in the FIFO
        svc.fifo.set_capacity(engine.multi)
        print(f"[saguaro] {engine.multi} conversations at once (--parallel)", flush=True)
    svc.start_flags = given                             # (what a switch's start gets too: driver.settings_gate)
    svc.slot_save_path = a.slot_save_path or cfg.get("slot_save_path")   # POST /slots save|restore (off without it)
    if svc.slot_save_path:
        print(f"[saguaro] slot save/restore: on (POST /slots/0?action=save|restore -> {svc.slot_save_path})", flush=True)
    svc.start_vision_idle()                              # (the elastic QFN encoder's idle stop; a no-op for the rest)
    if "reasoning_effort" not in cfg and a.engine == "maya":   # (a config without one: the model's own level)
        cfg = dict(cfg, reasoning_effort=maya_quants.model_defaults(cfg)[1])
    if cfg.get("reasoning_effort") or (svc.template.deepseek and cfg.get("reasoning_effort") is not None):
        try:
            (deepseek_effort_kwargs if svc.template.deepseek else effort_kwargs)(cfg["reasoning_effort"])
        except ValueError as e:
            raise SystemExit(f"[saguaro] config reasoning_effort: {e}")
        svc.default_effort = cfg["reasoning_effort"]
        # (#363: DeepSeek's 1..100 budget is a level of its own - it was shown as "none")
        level = (effort_name if svc.template.minimax or getattr(svc.template, "inkling", False) else effort_level)(
            svc.default_effort) or \
            (f"{svc.default_effort} of 100" if type(svc.default_effort) is int
                                                     else "none")
        if getattr(svc.template, "forced_thinking", False):   # (a Qwen3.x template's own words: low / medium / xhigh)
            level = QWEN_EFFORT.get(level, level)
        if getattr(svc.template, "qwen4", False):             # (Qwen4's own words: low / high / xhigh)
            level = QWEN4_EFFORT.get(level, level)
        if getattr(svc.template, "hy4", False):               # (Hy4-flash: the level it runs at, none / high)
            level = svc.template.effort_shown(svc.default_effort) or level
        print(f"[saguaro] thinking level when a request names none: {level}"
              f"{'' if level in (svc.default_effort, f'{svc.default_effort} of 100') else f' (the config says {svc.default_effort})'}",
              flush=True)
    svc.think_budget = int(cfg["thinking_budget"] if cfg.get("thinking_budget") is not None else
                           cfg["reasoning_budget_tokens"] if kind == "batch" and cfg.get("reasoning_budget_tokens") else
                           maya_quants.default_thinking_budget(cfg))         if svc._has_think_budget() else 0
    if maya_quants.family_of(cfg) == "ik2":             # (saguaro-ik2 closes no thinking at a budget)
        svc.think_budget = 0
    svc.idle_unload_s = max(0.0, a.idle_unload if a.idle_unload is not None else float(cfg.get("idle_unload_s") or 0))
    if kind != "mock":
        svc.card_hold_cfg = cfg                         # (PLAN card-hold: a start again checks the hold too)
        try:
            svc.engine.start_gate = svc._card_hold_gate  # (review R3: and before each retry of a restart)
        except AttributeError:
            pass
        svc.asker_pending = "the first request since the load"   # (the load's "who asked" line: on its first request)
    if svc.think_budget:
        print(f"[saguaro] thinking budget: {svc.think_budget} tokens (then the answer)", flush=True)
    elif svc._has_think_budget():
        print("[saguaro] thinking budget: no limit (the model ends its own reasoning)", flush=True)
    svc.model_management = model_management_setting(cfg)   # ("model_management": true: llama.cpp's load/unload/sse)
    if svc.model_management:
        print("[saguaro] model management: on (/models/load, /models/unload, /models/sse)", flush=True)
    svc.load_by_name = load_by_name_setting(cfg)           # ("load_by_name": true, with model management: a chat
    if svc.load_by_name:                                   #  request naming another installed model switches to it)
        print("[saguaro] load by name: a chat request whose \"model\" names another installed model switches to it",
              flush=True)
    svc.pin_model = bool(a.pin_model) or pin_model_setting(cfg)   # (F6: --pin-model or "pin_model": true - a request
    if svc.pin_model:                                             #  naming another model is refused; the page's Switch)
        print("[saguaro] model pinned: a request naming another installed model is refused (409); the Models page's "
              "Switch still works", flush=True)
    try:
        svc.set_aliases(cfg.get("aliases"))               # F11 (QFN #297): other names this model answers to -
    except ValueError as e:                               #  the loaded model's own names, served by the gate
        raise SystemExit(f"[saguaro] config: {e}")
    if svc.aliases:
        print("[saguaro] model aliases: " + ", ".join(svc.aliases), flush=True)
    tpath_turns = turn_record.turns_file_path(cfg)      # ("turn_log": true / a path: every turn record appended
    if tpath_turns is not None:                         #  as one JSON line too; off by default)
        svc.turns = turn_record.TurnLog(path=tpath_turns)
        print(f"[saguaro] turn records: also appended to {tpath_turns} (one JSON line a turn, schema "
              f"{turn_record.SCHEMA})", flush=True)
    svc.loop_guard = loop_guard_setting(cfg)            # (SAGUARO_LOOP_GUARD=0 or "loop_guard": false: off)
    if not svc.loop_guard:
        print("[saguaro] loop guard: off (a request's \"loop_guard\": true turns it on for that request)", flush=True)
    svc.priority_default = priority_setting(cfg)        # (R122: "priority": the level a request without one runs at)
    if svc.priority_default is not None:
        print(f"[saguaro] request priority when a request names none: {PRIORITY_NAMES[svc.priority_default]}",
              flush=True)
    rank_ceiling = rank_ceiling_setting(cfg)            # (P5 item 4, SCHED-4: "rank_ceiling" - the principal's
    if rank_ceiling is not None:                        #  ceiling a request's rank is capped at; None = the 5)
        svc.rank_ceiling = rank_ceiling
        print(f"[saguaro] rank ceiling: {rank_ceiling} (a request may lower its rank, never raise it past this)",
              flush=True)
    svc.api_key = api_key
    try:
        key_entries(api_key)          # (1.2.5: validate the key objects now - a bad priority is a clear startup error)
    except ValueError as e:
        raise SystemExit(f"[saguaro] config: {e}")
    try:
        svc.cors_origins = parse_cors_origins(cfg.get("cors_origins"))
    except ValueError as e:
        raise SystemExit(f"config: {e}")
    if svc.cors_origins:
        print("[saguaro] browser pages allowed to call /v1/* (CORS): " + ", ".join(svc.cors_origins), flush=True)
    svc.gpu_index = (gpu_list(cfg) or [0])[0]           # the Monitor reads the card the engine runs on (issue #51)
    svc.gpu_indices = gpu_list(cfg)                     # ... or every card of a layer split (issue #112)
    svc.backend = cfg.get("backend")                    # the Monitor's GPU reader: sysfs on AMD/HIP, NVML otherwise
    if cfg.get("backend") == "hip":                      # (Windows: the Monitor finds the engine's cards with its hipInfo)
        from serve import telemetry
        telemetry.HIP_BIN_DIRS = [d for d in cfg.get("lib_dirs") or [] if Path(d).is_dir()]
    svc.supervisor = supervisor                           # (llama-swap: it owns starts, stops, switches and configs)
    if svc.supervisor:
        print(f"[saguaro] started by {svc.supervisor}: model switching, updates, port and config changes are its own",
              flush=True)
    # a git pull since the engine was compiled (U1): said in one loud line when a supervisor started this server -
    # a supervised start must not compile (it would time out the supervisor's health check) - and /health carries it
    # to the dashboard's About, which shows the same line
    svc.engine_stale = engine_stale_note(ROOT, cfg)
    if svc.engine_stale and supervisor:
        print(f"[saguaro] !!! ENGINE STALE: {svc.engine_stale}", flush=True)
    svc.engine_kind = "qfn" if kind == "batch" else (f"host:{engine.family}" if kind == "host" else
                                                      maya_quants.family_of(cfg) if cfg else "mock")
    svc.model_label = cfg.get("label") or (maya_quants.config_label(cfg)   # (configs of every release: their installer record)
                                          if (cfg.get("installer") or {}).get("written") else None)   # (else the id)
    svc.ik2_hidden_think = bool(getattr(svc.template, "inkling", False)) and not maya_quants.is_ik2_mini(cfg)
    svc.model_name_pretty, svc.model_quant = maya_quants.display_names(cfg) if cfg else (None, None)
    # (/health and /metrics name the model in two parts: the page never splits the id to guess the quant)
    if a.config:
        svc.config_path = str(Path(a.config).resolve())  # a context change from the dashboard is saved there
        p = Path(svc.config_path)                        # the tokens it serves, and what its API would have charged
        q = models.quant_label(cfg, p)
        # (the start's migration: the ledgers of the older places fold into the one state file before the Ledger
        #  reads them; the rows name the model as /health does; F7: env > config > the ledger - all of it in
        #  open_ledger, and serve/test_savings.py pins the wiring)
        svc.savings = savings.open_ledger(p, svc.model, q, names=(svc.model_name_pretty, svc.model_quant),
                                          supervised=bool(supervisor), cfg_value=cfg.get("live_prices"))
        atexit.register(svc.savings.close)               # (PLAN-disk-stall-writes: the stop's last word - the counts
                                                         #  add() queued land in the file before the process ends)
        threading.Thread(target=svc.finish_delete, daemon=True).start()   # (the model before, if the page deleted it)
        for alias, shadowed in svc.alias_collisions():   # F11 (review N2): an alias that is another installed
            print(f"[saguaro] warning: alias \"{alias}\" is also {shadowed}'s name - the gate answers the loaded "
                  f"model's own names first, so requests for it reach {svc.model}, not {shadowed} (the Models "
                  f"page's Switch still reaches it); rename the alias or that model to answer both by name",
                  flush=True)
    args = [str(x) for x in cfg.get("args") or []]
    flag = next((f for f in ("--glm-pack", "--gguf") if f in args[:-1]), None)   # (Metal: the first GGUF file, no pack)
    if CV.host_pack(cfg):                               # (the model host: its GGUF is a key of the config)
        svc.model_dir = CV.host_pack(cfg).resolve().parent
        threading.Thread(target=lambda: setattr(svc, "trained_context", models.trained_context_of(cfg)),
                         daemon=True).start()
    elif flag:                                            # the model's folder: the parent of the pack or GGUF file
        svc.model_dir = Path(args[args.index(flag) + 1]).resolve().parent
        threading.Thread(target=lambda: setattr(svc, "trained_context", trained_context(svc.model_dir)),
                         daemon=True).start()
    elif "--pack" in args[:-1]:                         # DeepSeek's pack (its ds4.txt), MiniMax's (mm3.txt); its folder
        svc.trained_context = trained_context_ds4(args[args.index("--pack") + 1])
        svc.model_dir = Path(args[args.index("--pack") + 1]).resolve().parent
        # (DeepSeek's engine drafts unless --dspark off / none - "none" does not even load the blocks - when the pack
        #  has them; MiniMax's says so itself, INFO dspark=)
        if models.family(cfg) == "deepseek":
            svc.dspark = models.flag(args, "--dspark", "on") not in ("off", "none") and models.ds4_has_drafter(cfg)
            try:
                svc.lookup = int(models.flag(args, "--suffix-draft", "3")) > 0
            except ValueError:
                svc.lookup = True
    if a.config:                                        # the Chat settings shared with other apps, from last time
        svc.shared_path = str(Path(a.config).with_suffix("")) + ".shared-settings.json"
        try:
            svc.shared = clean_shared_defaults(json.loads(Path(svc.shared_path).read_text(encoding="utf-8")))
            if svc.shared:
                print("[saguaro] other apps use the Chat settings: " +
                      ", ".join(f"{k}={v}" for k, v in svc.shared.items()), flush=True)
        except (OSError, ValueError):
            svc.shared = {}
        # the model's live Turbo (PLAN-turbo-live): its sidecar file, beside the config but never in it
        svc.turbo_path = str(Path(a.config).with_suffix("")) + ".turbo.json"
        # PLAN-conv-titles step 3: the client sessions' labels, kept between starts beside the config like the
        # server's other sidecars (the engine's --session-dir folder stays the engine's)
        svc.conv_sessions_path = str(Path(a.config).with_suffix("")) + ".conv-sessions.json"
        svc.conv_sessions_load()
        svc.fifo.set_one(models.turbo_one_at_a_time(cfg))   # (Turbo left on, holding one answer at a time)
        try:
            svc.turbo_default = turbo_live.turbo_on(turbo_live.normalize_turbo(
                json.loads(Path(svc.turbo_path).read_text(encoding="utf-8"))))
            if svc.turbo_default:
                print(f"[saguaro] live Turbo for this model: drop {svc.turbo_default['drop']}, "
                      f"skip {svc.turbo_default['skip']} (the app's own chats without their own)", flush=True)
        except (OSError, ValueError):
            svc.turbo_default = None
    if hub is not None:
        svc.mcp = hub
        print(f"[saguaro] starting {len(hub.servers)} MCP server{'s' * (len(hub.servers) != 1)} for the web app's "
              f"chat: {', '.join(hub.servers)}", flush=True)
        hub.start()
        atexit.register(hub.close)                      # the servers Strata started end with it
    if a.config:                                           # this config loaded: remember it (issue #20), so the
        write_last_good(a.config, cfg.get("model_name"))   #  page of a later start that fails can offer it again
    take_over(httpd, svc)                                  # (the same socket, from the first second to the end)
    svc.start_idle_unload()
    here = "127.0.0.1" if a.host in ("0.0.0.0", "", "::") else a.host
    print(f"ready: http://{here}:{a.port}/v1  (OpenAI: /v1/chat/completions, /v1/responses, Anthropic: /v1/messages, "
          f"context {engine.max_context} tokens{', images on' if vision else ''}"
          f"{', API key required' if svc.api_key else ''})", flush=True)
    print(f"       open http://{here}:{a.port}/ in a browser to chat; close this window to stop the model", flush=True)
    if a.host not in ("127.0.0.1", "localhost", "::1"):
        # issue #26: reachable from other devices - say at which address, and what can still block it
        ips = lan_addresses()
        for ip in ips:
            print(f"       from other devices: http://{ip}:{a.port}/   (API: http://{ip}:{a.port}/v1)", flush=True)
        if not ips:
            print("       from other devices: http://<this PC's IP address>:" + str(a.port) + "/", flush=True)
        if allow:
            print(f"       only clients in: {', '.join(str(n) for n in allow)} (and this PC); others are refused",
                  flush=True)
        if not svc.api_key:
            print("       WARNING: no API key - anyone on your network" + (" in those ranges" if allow else "") +
                  " can use this model. Add \"api_key\": \"...\" "
                  "to the config (clients send it as their API key; the web page asks for it)", flush=True)
        if os.name == "nt":
            print("       nothing arrives? Windows Firewall blocks it until allowed: accept its prompt for Python, or run "
                  "in an admin PowerShell:\n         New-NetFirewallRule -DisplayName \"Saguaro " + str(a.port) + "\" "
                  "-Direction Inbound -Protocol TCP -LocalPort " + str(a.port) + " -Action Allow -Profile Private\n"
                  "       (and set this network to Private in Windows' network settings)", flush=True)
    if a.open:
        import webbrowser
        webbrowser.open(f"http://{'127.0.0.1' if a.host in ('0.0.0.0', '') else a.host}:{a.port}/")
    # SIGTERM (llama-swap's cmdStop, systemd), SIGHUP (the terminal closed), Ctrl+C, Windows' Ctrl+Break and - with
    # --parent-pipe - the end of saguaro.py (watch_parent) end the server alike: the engine gets QUIT and time to keep its
    # conversation.  A second signal while that runs (systemd signals the whole group, then the supervisor again) is
    # ignored instead of cutting it short - except a second Ctrl+C, which ends the server at once (the engine then ends
    # when its input closes).
    _STARTING[0] = False                                # (the signals were installed before the engine started)
    if a.parent_pipe:
        watch_parent(lambda why: request_stop(stop, why))
    try:
        wait_for_stop(stop)
    except KeyboardInterrupt:
        request_stop(stop, "Ctrl+C")
    try:
        httpd.shutdown()
        # a request in progress is wrapped up, not dropped: its thinking is closed and it answers, for up to
        # SAGUARO_ENGINE_WRAP_S seconds (40), so the client still gets an answer and the turn ends; past that it is cut.
        # Requests still queued are refused. Then the engine ends (and keeps its conversation).
        svc.stopping = True
        svc.stop_why = svc.stop_why or "the server is shutting down"
        wrap_s = float(os.environ.get("SAGUARO_ENGINE_WRAP_S", "40") or 0)
        if wrap_s > 0 and hasattr(engine, "wrap") and svc.status.get("busy"):
            print(f"[saguaro] stopping: the request in progress closes its thinking and answers (up to {wrap_s:.0f} s)",
                  flush=True)
            engine.wrap()
            if svc.fifo.acquire(timeout=wrap_s):
                svc.fifo.release()
                print("[saguaro] stopping: the request in progress finished", flush=True)
            else:
                print(f"[saguaro] stopping: the answer was not done after {wrap_s:.0f} s - cut there", flush=True)
                engine.stop()
                # the cut request ends at its next step (DONE, or an error if the engine died): only then QUIT, so its
                # last lines are read by the request and not by close()
                with svc.fifo:
                    pass
        if hasattr(engine, "close"):
            close_quietly("the engine", engine.close)
        # (D-054: a close that fails is said in one line and the stop goes on - the vision encoder and the MCP servers
        #  are ended by the atexit sweep either way; a traceback here would end the server over a closing hiccup)
        if vision:
            close_quietly("the vision encoder", vision.close)
        if hub is not None:
            close_quietly("an MCP server", hub.close)
        if svc.savings is not None:
            try:
                svc.savings.close()      # (PLAN-disk-stall-writes: the run's queued counts land before the stop ends)
            except Exception as e:       # noqa: BLE001 - a count file that cannot be written is said, never fatal
                print(f"[saguaro] stopping: the token count did not land ({type(e).__name__}: {e})", flush=True)
        flush_server_log()               # (PLAN-disk-stall-writes: the stop's log lines are on the file before it ends)
    except KeyboardInterrupt:                          # a second Ctrl+C: at once
        print("[saguaro] stopped at once: the engine ends as its input closes", flush=True)
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
