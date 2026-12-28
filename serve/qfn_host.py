"""serve/qfn_host.py - a saguaro-qfn config served by the shared model host (saguaro-model) instead.

One switch, SAGUARO_QFN_HOST (in the config's "env", or in the shell): not set, the model host serves a Qwen config on
Linux with NVIDIA or AMD cards when this install's saguaro-model carries the QFN engine, else saguaro-qfn does; 0: saguaro-qfn; 1: the
model host or no start.  On a Mac always saguaro-qfn.  to_host() gives the model-host config that
serve/model_host.py starts, from the same file saguaro-qfn is started from: every engine option the config makes
(qfn_engine.engine_args) is either the load's (written for the engine's own load, SAGUARO_QFN_HOST_CONFIG), the host's
(a key of the model-host config), the host's own way (nothing to set), or refused by name.  Likewise the environment.
"""
from __future__ import annotations

import json
import mmap
import os
import re
import sys
from pathlib import Path

SWITCH = "SAGUARO_QFN_HOST"
FILE = "SAGUARO_QFN_HOST_CONFIG"
EXPERTS = "SAGUARO_QFN_HOST_EXPERTS"     # the adaptive expert tier: on here unless the config says 0

# the engine's load reads these itself (the same lists as models/qfn/qfn_host.cpp's host_args)
LOAD = frozenset("""--pack --native --native-dense-gguf --native-head-gguf --expert-profile --expert-profile-save
--expert-profile-save-every --kv --pool-workers --pool-cores --pool-affinity --vram-reserve-mib --vram-reserve-later-mib
--vram-elastic --vram-segment-mib --ple-io --ple-row-cache --ple-gguf --expert-cache --prefill --prefill-pipe --short-read
--memory-limit-mib --resident-experts --resident-cpu-experts --mmap-experts --resident-budget-gib --ssd-expert-cache-mib
--ssd-expert-cache-headroom-mib --pcie-frac --pcie-mode --spec-min-p --spec-split --no-spec-split --adapt-every --adapt-swaps
--adapt-min-gain --adapt-decay --mtp --mtp-max-t --mtp-window --mtp-q4 --mtp-draft-vocab --suffix-draft --yarn-orig-ctx
--rope-scaling --rope-scale --yarn-ext-factor --yarn-attn-factor --yarn-beta-fast --yarn-beta-slow""".split())

# the host does these in its own way: option -> what stands there instead
HOST_WAY = {
    "--serve": "the host serves", "--batch": '"parallel"', "--slots": '"parallel"', "--batch-groups": "the host's lanes",
    "--batch-mtp": "the drafter drafts for every chat", "--greedy": "each request's sampling",
    "--conversation-cache-mib": "the host's RAM plan", "--conversation-cache-slots": '"keep"',
    "--conversation-cache-min-tokens": "every chat is kept", "--conversation-cache-min-free-mib": "the host's RAM plan",
    "--conversation-cache-read-min-free-mib": "the host's RAM plan", "--conversation-cache-park-gain": "the host's RAM plan",
    "--prompt-cache": "the store's checkpoints", "--prompt-cache-every": "the store's checkpoints",
    "--prompt-cache-tail": "the store's checkpoints", "--prompt-cache-spread": "the store's checkpoints",
    "--session-dir-files": "4 x keep", "--session-dir-preload": "read when asked for",
    "--session-dir-exit-s": "the exit save's own time", "--session-min-free-mib": '"session_keep_free_gb"',
    "--session-save-reclaim": "the host's RAM plan", "--turn-token": "the tokenizer's", "--user-token": "the tokenizer's",
    "--tail-role-token": "the tokenizer's", "--eos": "the tokenizer's", "--eos-ids": "the tokenizer's",
    "--trim-stage-weights": "always on a layer split",
    "--adapt-async": "the experts always adapt beside the answers",
    "--kv-grow": "the K/V always follows use", "--no-kv-grow": "the K/V always follows use",
}

# the serve loop's switches that the shared host has a part of its own for (some are read by the engine's kernels too, so
# the whole environment goes along)
HOST_ENV = {
    "SAGUARO_PARK_FAST": "conv::Store", "SAGUARO_ELASTIC_SLOTS": "conv::Store", "SAGUARO_ELASTIC_SLOTS_GIVE": "give_way",
    "SAGUARO_ELASTIC_IDLE": '"idle_give_s"', "SAGUARO_ELASTIC_IDLE_S": '"idle_give_s"',
    "SAGUARO_ELASTIC_IDLE_FAST_S": "idle chats give way when another needs the room",
    "SAGUARO_SLOT_GRID": "conv::Store", "SAGUARO_CACHE_MESSAGE_BOUNDARY": "conv::Store", "SAGUARO_SLOT_ADMIT": "the host loop",
    "SAGUARO_SLOT_ADMIT_CHUNK": "the host loop", "SAGUARO_SLOT_ADMIT_MULTI": "the host loop", "SAGUARO_READ_YIELD": "the host loop",
    "SAGUARO_READ_YIELD_CHUNK": "the host loop", "SAGUARO_BATCH_READS_DECODE_SHARE": '"decode_share"', "SAGUARO_SLOT_COPY_DIRECT": "conv::Store",
    "SAGUARO_BATCH_WRAP_SPILL": "the answer runs to the budget and goes on from there",
}

# read by saguaro-qfn's own serve loop and driver alone: nothing here acts on them, so the start names the ones that are set
IGNORED_ENV = frozenset("SAGUARO_" + k for k in """ADAPT_ASYNC_BATCH ADAPT_ASYNC_WAIT ADAPT_JOB_CPU ADAPT_PICK_INLINE ADMIT_MAX_WAIT_S ADMIT_SHORT_FIRST
BATCH_DECODE_SHARE BATCH_READS_CHUNK BATCH_READS_DECODE_DRAIN_MS BATCH_READS_DECODE_MAX_MS BATCH_TELEMETRY BATCH_TRACE
BATCH_YIELD_CHUNKS BURST_BET BURST_EDIT CACHE_ROOT_RUN CKPT_LIVE_REUSE CKPT_POOL CKPT_REREAD
CKPT_THREADS DECODE_TIMING DF2_WAITCOMMIT DUMP_FIRST_LOGITS ELASTIC_SLOTS_STEP EXPERT_TIER_FLOOR_GIB
EXPERT_TIER_STEP_GIB EXPERT_TIER_TAKE_GIB EXPERT_TIER_TAKE_S FAST_LANE_DUMP FATAL_EXIT_S KV_ELASTIC_VRAM
KV_ELASTIC_VRAM_LOG_S KV_GROW_FLOOR KV_GROW_HOLD KV_GROW_STEP KV_VERIFY KV_VERIFY_FILE LEND_LAND_PENDING LOGPOS
LOGPOS_EXTRA LOOKUP_CHAIN_FIXED PARK_FREE_MIB PARK_IDLE_S PARK_MIB PARK_PSI PARK_SWAP_IO_MIB PARK_SWAP_MIB
PCIE_BALANCE PIPED_CONCURRENT PIPED_CONCURRENT_UNPIN PIPED_DECODE_MAX_MS PIPED_DECODE_MIN_MS PIPED_READ_PIECE PIPELINE_DEBUG
PIPELINE_FORCE_MISS PIPELINE_SNAP_OVERLAP PIPELINE_SWITCH PIPELINE_THETA PIPE_BYIELD_NODRAIN PREFILL_MULTI
PREFILL_MULTI_TEST QFN_PF_AHEAD QFN_PF_LANE QFN_PF_LOG QFN_PF_MAX QFN_PF_RANK QFN_PF_RECENT QFN_PREFETCH RAM_ADAPT2
RAM_ADAPT_CACHED_W RAM_ADAPT_PER_LAYER RAM_ADAPT_PROMPT_W RAM_ADAPT_SKIP_TOP READ_TURNS READ_YIELD_AHEAD
READ_YIELD_LINES READ_YIELD_STARVE_S REGROUP REQUEST_LINES RESTORE_BATCH REWIND_PARK ROUTE_RESIDENT_MTP
SESSION_IO_PRIO SLOT_CKPT_MOVE SLOT_COPY_BATCHSYNC SLOT_SOLO SNAPSHOT_COPY_THREADS SNAPSHOT_FULL_CAPTURE
SNAPSHOT_VERIFY SPEC_CAL SPEC_COST SPEC_COST_TABLE SPEC_DEPTH SPEC_DRAFT_RULE SPEC_TRACE SPEC_T_CYCLE SPEC_WATCH
SPLIT_OVERLAP SPLIT_TIMING STALL_WARN_MS START_RETRIES STATE_HASH TRACE_ADAPT VRAM_GIVEWAY_BAND_MIB
VRAM_GIVEWAY_MIB VRAM_GIVEWAY_PARK_S VRAM_GIVEWAY_STEP_MIB VRAM_REPORT_S
XCACHE_VERIFY YARN_PLAIN_REUSE""".split())

# answers that would come out different without them: refused, never dropped
REFUSED_ENV = ("SAGUARO_REPEATABLE", "SAGUARO_BASINKV")


CARRIES = b"saguaro-model: carries the QFN engine"      # (app/model_host/main.cpp: in a build with SAGUARO_QFN_HOST=ON)
WAY_BACK = f'{SWITCH}=0 (in the config\'s "env", or in the shell) starts this config on saguaro-qfn instead'
_carries: dict = {}


def switch(cfg: dict) -> str:
    """The switch as set: "1", "0", or "" (not set)."""
    v = str((cfg.get("env") or {}).get(SWITCH, os.environ.get(SWITCH, ""))).strip()
    return v if v in ("", "1") else "0"


def carries_qfn(exe) -> bool:
    """Whether this saguaro-model was built with the QFN engine (read from the file, nothing is started)."""
    try:
        st = os.stat(exe)
        key = (str(exe), st.st_mtime_ns, st.st_size)
        if key not in _carries:
            with open(exe, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as m:
                _carries[key] = m.find(CARRIES) >= 0
        return _carries[key]
    except (OSError, ValueError):
        return False


def wanted(cfg: dict) -> bool:
    """Whether the model host serves this saguaro-qfn config."""
    if sys.platform == "darwin" or cfg.get("backend") == "metal":
        return False
    v = switch(cfg)
    if v:
        return v == "1"
    if sys.platform == "win32" or cfg.get("backend", "cuda") not in ("cuda", "hip"):   # (Windows: only when asked)
        return False
    try:
        return carries_qfn(host_exe(cfg))
    except ValueError:                                   # (no saguaro-model here)
        return False


def served(cfg: dict, args, folder) -> tuple[dict, str]:
    """(the config the server starts, why saguaro-qfn serves it although the model host is the default - or "").  `args`:
    the engine options, or a function giving them.  A config the host does not serve goes to saguaro-qfn, unless
    SAGUARO_QFN_HOST=1 asks for the host: then ValueError."""
    if not wanted(cfg):
        return cfg, ""
    try:
        return to_host(cfg, args() if callable(args) else args, folder), ""
    except ValueError as e:
        if switch(cfg) == "1":
            raise
        return cfg, str(e)


def cards(cfg: dict) -> list:
    """The config's "gpu" as a list: 2, "0,2" or [0, 2]; without one, the first cards of a written layer split."""
    g = cfg.get("gpu")
    if g is None or g == "":
        split = str(cfg.get("layer_split") or "")
        return list(range(len(split.split(",")) + 1 if split and split != "auto" else 1))
    items = g if isinstance(g, (list, tuple)) else str(g).split(",")
    return [int(str(x)) for x in items if str(x).strip()] or [0]


def engine_cards(cfg: dict) -> list | None:
    """The cards' numbers in the order the engine takes them, chosen as for saguaro-qfn (qfn_engine.child_env): the faster
    card last, AMD's numbering, and where the config names none the card that can run.  None: the runtime's own order."""
    from serve import qfn_engine as QE
    hip = cfg.get("backend") == "hip"
    if chosen := QE.hip_visible(cfg) if hip else QE.ordered_gpus(cfg):
        return chosen
    if hip and not (os.environ | (cfg.get("env") or {})).get("HIP_VISIBLE_DEVICES"):
        if auto := QE.child_env(cfg).get("HIP_VISIBLE_DEVICES"):
            return [int(i) for i in auto.split(",")]
    return None


def nice(cfg: dict, env: dict) -> int:
    """The host's nice value for a Qwen config: a desktop on built-in Radeon graphics keeps its share of the CPU."""
    if cfg.get("family") != "qfn":
        return 0
    from serve.qfn_engine import engine_nice
    return engine_nice(env)


def options(args: list) -> dict:
    """--name -> its value (True: none)."""
    out, i = {}, 0
    args = [str(a) for a in args]
    while i < len(args):
        k = args[i]
        i += 1
        if not k.startswith("--"):
            raise ValueError(f"the config's args hold {k!r} where an option is expected")
        out[k] = True
        if i < len(args) and not re.match(r"--[a-z]", args[i]):
            out[k] = args[i]
            i += 1
    return out


def _whole(opts: dict, key: str):
    v = opts.pop(key, None)
    if v is None or v == "auto":
        return None
    try:
        return int(v)
    except (TypeError, ValueError):
        raise ValueError(f"{key} {v}: a whole number is expected") from None


def _seconds(v, default: float) -> float:
    """A number of seconds above 0, else the default (env.cpp's elastic_idle_seconds)."""
    try:
        return float(v) if float(v) > 0 else default
    except (TypeError, ValueError):
        return default


def _int(v) -> int:
    """atoi: the number a value begins with, else 0."""
    m = re.match(r"\s*[-+]?\d+", str(v))
    return int(m.group()) if m else 0


def _sweep(folder: Path) -> None:
    """The load files of servers that are gone (killed, or restarted in place)."""
    for f in folder.glob("*-*.json"):
        pid = f.stem.rpartition("-")[2]
        if not pid.isdigit():
            continue
        try:
            os.kill(int(pid), 0) if os.name == "posix" else None
        except ProcessLookupError:
            f.unlink(missing_ok=True)
        except OSError:                                  # (alive, another user's)
            pass


def _reader(vision: dict) -> dict:
    """The config's "vision" entry as the host's picture reader takes it (qfn_host.cpp host_vision): whole numbers."""
    num = lambda k, d: int(vision[k]) if isinstance(vision.get(k), (int, float)) and not isinstance(vision.get(k), bool) else d  # noqa: E731
    gpu = vision.get("gpu") is True or (isinstance(vision.get("gpu"), int) and not isinstance(vision.get("gpu"), bool))
    return {"gpu": int(gpu), "no_pad": int(bool(vision.get("no_pad_resize"))), "max_tokens": num("max_tokens", 1024 if gpu else 300),
            "min_tokens": num("min_tokens", 0), "threads": num("threads", 0), "loan_mib": num("elastic_mib", 1536),
            "idle_s": num("elastic_idle_s", 30)}


def host_exe(cfg: dict) -> str:
    """saguaro-model of the same install: build/saguaro-model beside build/qfn/saguaro-qfn ("host_exe" names another)."""
    if cfg.get("host_exe"):
        return str(cfg["host_exe"])
    exe = Path(str(cfg["exe"]))
    name = "saguaro-model.exe" if exe.suffix == ".exe" else "saguaro-model"
    for d in (exe.parent.parent, exe.parent):
        if (d / name).is_file():
            return str(d / name)
    raise ValueError(f"{SWITCH}=1 needs {name} in {exe.parent.parent} (run setup again, or name it as \"host_exe\")")


def to_host(cfg: dict, args: list, folder) -> dict:
    """The model-host config for a saguaro-qfn config whose engine options are `args`; `folder`: where the load's
    file goes.  ValueError names what the host does not do."""
    opts = options(args)
    env = {str(k): str(v) for k, v in (cfg.get("env") or {}).items()}
    for k in REFUSED_ENV:
        if env.get(k, os.environ.get(k, "0")) not in ("", "0"):
            raise ValueError(f"{k} is not served by the model host yet: start with {SWITCH}=0")
    load = {k: v for k, v in opts.items() if k in LOAD}
    rest = {k: v for k, v in opts.items() if k not in LOAD}
    var = lambda k: env.get(k, os.environ.get(k, "")).strip()  # noqa: E731
    on = lambda k: _int(var(k)) != 0  # noqa: E731
    if not isinstance(load.get("--native"), str):
        raise ValueError("the config's args have no --native: the model host reads the GGUF")
    if load.get("--kv", "fp16") != "int8":
        raise ValueError(f"the model host keeps Qwen's K/V as int8, this config asks for {load.get('--kv', 'fp16')} (--kv)")
    for k in ("--pack", "--expert-profile"):
        if not isinstance(load.get(k), str):
            raise ValueError(f"the config's args have no {k}, which the model host needs")
    if on("SAGUARO_IDX_FP16"):
        raise ValueError("the model host does not serve SAGUARO_IDX_FP16")
    out = {k: v for k, v in cfg.items() if k not in ("args", "user_args", "arch", "vision", "layer_split")}
    out.update(engine="model-host", exe=host_exe(cfg), family="qfn", pack=load["--native"],
               devices=list(range(len(cards(cfg)))))
    if chosen := engine_cards(cfg):
        out["gpu"] = chosen
    ctx = _whole(rest, "--max-context")
    if ctx:
        out["max_context"] = ctx
    window = _whole(rest, "--kv-resident")
    if window and (not ctx or window < ctx):
        out["kv_window"] = window
    spec = _whole(rest, "--spec")
    # a chat alone may copy drafts from its text (on unless --suffix-draft 0): windows up to 2 tokens longer, as the load has them
    if spec and spec >= 2 and str(load.get("--suffix-draft", 3)) != "0" and str(load.get("--mtp-max-t", 0)) == "0":
        spec = min(spec + 2, 8)
    # settings.spec_pipe: the window ahead of a lone chat holds up to 8 tokens (the engine asks for what it uses)
    if spec and spec >= 2 and (cfg.get("settings") or {}).get("spec_pipe"):
        spec = 8
    out["draft"] = max(0, (spec or 1) - 1) if "--mtp" in load else 0
    par = _whole(rest, "--batch") or _whole(rest, "--slots") or cfg.get("parallel") or 1
    out["parallel"] = int(par)
    out.setdefault("resident", int(par))
    sessions, gib = rest.pop("--session-dir", None), rest.pop("--session-dir-gib", None)
    days, delay = rest.pop("--session-dir-days", None), rest.pop("--session-dir-delay", None)
    if sessions and gib != "0":
        out["session_dir"] = str(Path(str(sessions)) / "host")
        # saguaro-qfn's own files stay beside it, unread: they count to the limit and leave by age, as they did there
        out["session_old"], out["session_old_days"] = str(sessions), max(1, _int(days or 7))
        if gib != "auto":                                          # (auto: the disk's free space alone)
            out["session_gib"] = max(1, _int(gib or 64))
        if delay is None:
            delay = var("SAGUARO_TURN_SAVE_DELAY_S") or None
        if delay is not None:
            out["save_delay"] = max(0.0, float(delay))
        if var("SAGUARO_TURN_SAVE") and not on("SAGUARO_TURN_SAVE"):
            out["save_delay"] = -1.0                               # (written when it leaves the RAM, and at the end)
        if (least := _int(var("SAGUARO_TURN_SAVE_MIN_TOKENS"))) > 0:
            out["save_min_tokens"] = least
        try:
            budget = float(var("SAGUARO_WRITE_BUDGET_GIB") or 0)
        except ValueError:
            budget = 0.0                                           # (as saguaro-qfn: not a number is off)
        if budget > 0:
            out["write_budget_gib"] = budget
        if var("SAGUARO_SESSION_APPEND") and not on("SAGUARO_SESSION_APPEND"):
            out["session_append"] = 0
        if on("SAGUARO_TURN_SAVE_QUIET"):
            out["save_quiet"] = True
        if var("SAGUARO_EXIT_SAVE") and not on("SAGUARO_EXIT_SAVE"):
            out["exit_save"] = False
    if all(map(on, ("SAGUARO_ELASTIC_IDLE", "SAGUARO_ELASTIC_SLOTS", "SAGUARO_ELASTIC_SLOTS_GIVE"))):
        out.setdefault("idle_give_s", _seconds(env.get("SAGUARO_ELASTIC_IDLE_S", os.environ.get("SAGUARO_ELASTIC_IDLE_S")), 120.0))
    if rest.pop("--session-dir-no-reserve", None):
        out["session_keep_free_gb"] = 0
    root = _whole(rest, "--prompt-cache-root")
    if root is not None:
        out["prompt_cache_root"] = root
    vision, reader = cfg.get("vision"), None
    if rest.pop("--vision", None) and isinstance(vision, dict) and vision.get("mmproj"):
        out["mmproj"], out["vision_exe"] = str(vision["mmproj"]), str(vision.get("exe") or "")
        reader = _reader(vision)
        out["picture_limits"] = {"max_tokens": reader["max_tokens"], "min_tokens": reader["min_tokens"],
                                 "no_pad": bool(reader["no_pad"])}
    split = rest.pop("--layer-split", None)
    if isinstance(split, str) and split != "auto":
        out["layout"] = split
    if "decode_share" not in out and (share := env.get("SAGUARO_BATCH_READS_DECODE_SHARE")):
        out["decode_share"] = float(share)
    way = [k for k in rest if k in HOST_WAY]
    left = [k for k in rest if k not in HOST_WAY]
    if left:
        raise ValueError(f"not served by the model host yet: {', '.join(sorted(left))} - start with {SWITCH}=0")
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    _sweep(folder)
    file = folder / f"{re.sub(r'[^A-Za-z0-9._-]', '_', str(cfg.get('model_name') or 'qfn'))}-{os.getpid()}.json"
    flat = [x for k, v in load.items() for x in ((k,) if v is True else (k, v))]
    made: dict = {"args": flat}
    if reader:
        made["vision"] = reader
    if cfg.get("settings"):                                        # (the engine reads the block from a file it is named)
        made["settings"] = cfg["settings"]
        flat += ["--settings-file", str(file)]
    file.unlink(missing_ok=True)
    with open(os.open(file, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w", encoding="utf-8") as f:
        json.dump(made, f, indent=1)                               # (its own alone: the settings block may hold a key)
    dropped = sorted(k for k in env if k in HOST_ENV)
    out["env"] = {EXPERTS: "1"} | env | {SWITCH: "1", FILE: str(file)}
    out["host_notes"] = [f"{k}: {HOST_WAY[k]}" for k in sorted(way)] + [f"{k}: {HOST_ENV[k]}" for k in dropped]
    out["host_ignored"] = sorted(k for k in IGNORED_ENV if var(k))
    if reader and "elastic_keep_s" in vision:
        out["host_notes"].append("vision elastic_keep_s: not used, the system's file cache alone keeps the picture reader's files")
    return out
