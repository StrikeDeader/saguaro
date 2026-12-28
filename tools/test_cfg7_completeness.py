"""tools/test_cfg7_completeness.py - the CFG-7 completeness test (PLAN-p6-cfg7-completeness; the plan's
reading of SPEC CFG-7's "Completeness" for settings).

The plan: every setting the code reads - env, args, config keys - is in config/settings.toml with its
type / default / doc, and nothing in settings.toml is unread.  It must fail on a planted unlisted read
(PlantedReads below shows it), and the gaps it found that p6-settings-complete missed are fixed in
config/settings.toml (mcp, mtp, user_args, vram_elastic, the vision.elastic_* fields, the drafting
union) and listed in REPORT-p6-cfg7-completeness.md.

What is scanned, and what is not:

  * CLI flags: every argparse add_argument in the two entry points (serve/server.py, saguaro.py).  Each
    flag the code parses is pinned, keyed to its settings entry (the entry's `replaces` names the flag)
    or excluded with the schema header's reason (actions, test/internal flags, the build toolchain, the
    install inputs and layout, the config path, the --env mechanism).
  * config keys: every direct read off a config-shaped receiver - cfg / config, including
    (cfg or {}).get - in every module the server and the setup carry (serve/*.py, test files out: a
    test's reads are its fixtures), plus saguaro.py and the QFN engine's two draft-layer modules
    (engines/qfn/strata_control/drafting.py, draft_layer.py - the ones that read the person's
    "drafting" / "mtp" keys, the review's F1).  Each (file, key) pair is pinned: keyed to a schema
    entry (the key is the entry's name, or one of its `replaces` old forms), excluded with a reason
    (the install descriptors, the engine's own keys, the Turbo toggle's record, the MCP server
    descriptors' fields, the model's identity), or marked not-a-setting (the tokenizer extract's
    pre / vocab_size - not config keys at all).
  * env: the ~2,424 SAGUARO_* names are PLAN-p6-names-classify's and the ban's (CFG-2): no schema key
    may come from env (env = false for every entry, pinned), and every SAGUARO_* env read in the
    scanned files must sit in config/env_reads_allow.txt - check_env_ban's allowlist, its read shapes
    reused here so the two agree.

Known limits of the scan, stated so the pin is honest (the house pattern - check_env_ban.py lists its
own): a read through a receiver the patterns do not name (a vision section passed as "vcfg", a key read
through a module constant - strata_control/user_args.py's USER_KEY), a call split over lines, or a name
built at runtime is outside the direct-read surface; the pin covers what the patterns see.  The reverse
direction still asks the stronger question - is every schema key read SOMEWHERE - by name, or through
the old form its `replaces` names, or as a p2a seed the settings mechanism itself provides.

CPU only, no engine, no GPU: python -m unittest tools.test_cfg7_completeness -v
"""
from __future__ import annotations

import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import settings_schema as SS  # noqa: E402
import check_env_ban as EB  # noqa: E402  the env ban's read shapes and allowlist: one source

# --------------------------------------------------------------------------------- the scanned files

# The two entry points' argparse blocks.
FLAG_FILES = ("serve/server.py", "saguaro.py")

# Every module the server and the setup carry reads the model config directly (test files out: their
# reads are fixtures), plus the QFN engine's two draft-layer modules (the review's F1).
KEY_FILES = tuple([p.relative_to(ROOT).as_posix() for p in sorted((ROOT / "serve").glob("*.py"))
                   if not p.name.startswith("test_")]
                  + ["saguaro.py", "tools/config_values.py",
                     "engines/qfn/strata_control/drafting.py",
                     "engines/qfn/strata_control/draft_layer.py"])

# --------------------------------------------------------------------------------- the scanners

FLAG_RE = re.compile(r"""add_argument\(\s*["'](--[A-Za-z0-9-]+)["']""")
# A direct read off a config-shaped receiver: cfg.get("k" / cfg["k"] / cfg.pop("k" / (cfg or {}).get("k"
# and the same for `config`.  Known limits: the module docstring's.
KEY_RES = (
    re.compile(r"""\bcfg\s*\.\s*get\s*\(\s*["']([A-Za-z0-9_]+)["']"""),
    re.compile(r"""\bcfg\s*\[\s*["']([A-Za-z0-9_]+)["']\s*\]"""),
    re.compile(r"""\bcfg\s*\.\s*pop\s*\(\s*["']([A-Za-z0-9_]+)["']"""),
    re.compile(r"""\(\s*(?:cfg|config)\s+or\s+[^)]*\)\s*\.\s*get\s*\(\s*["']([A-Za-z0-9_]+)["']"""),
    re.compile(r"""\bconfig\s*\.\s*get\s*\(\s*["']([A-Za-z0-9_]+)["']"""),
    re.compile(r"""\bconfig\s*\[\s*["']([A-Za-z0-9_]+)["']\s*\]"""),
)


def scan_flags(text: str) -> set:
    """The CLI flags a source parses."""
    return set(FLAG_RE.findall(text))


def scan_keys(text: str) -> set:
    """The config keys a source reads directly off a cfg/config receiver."""
    found = set()
    for rx in KEY_RES:
        found.update(rx.findall(text))
    return found


def env_reads_in(text: str) -> list:
    """The SAGUARO_* env reads a source carries, as (line, name) - check_env_ban's Python shapes, the
    assignment tail excluded (a bracket assignment sets, it is no read)."""
    out = []
    for i, line in enumerate(text.splitlines(), 1):
        if line.lstrip().startswith("#"):
            continue
        for rx, bracket in EB.PY_READS:
            for m in rx.finditer(line):
                if bracket and EB.ASSIGN_TAIL.match(line[m.end():]):
                    continue
                out.append((i, m.group(1)))
    return out


def unlisted(found: set, pinned: dict) -> list:
    """The reads the code carries that the pin does not name - the unlisted reads (sorted)."""
    return sorted(found - set(pinned))


def stale(pinned: dict, found: set) -> list:
    """The reads the pin names that the code no longer carries (sorted) - a stale pin is a read that
    moved or died without a review."""
    return sorted(set(pinned) - found)


# --------------------------------------------------------------------------------- the pin: the flags

KEYED, EXCLUDED, NOT_A_SETTING = "keyed", "excluded", "not-a-setting"


def K(path):                      # keyed: the read names this settings.toml entry (its name or a `replaces`)
    return (KEYED, path)


def X(reason):                    # excluded: not a setting, the reason says why (the schema header's list)
    return (EXCLUDED, reason)


def N(reason):                    # not a setting at all: the receiver is not the model config
    return (NOT_A_SETTING, reason)


ACTION = "a one-shot action or its modifier, not a model setting (the schema header's reason)"
BUILD = "the build toolchain - a build-time input recorded in the build's metadata, not a model setting (the header's reason; P6 item 4's calibrate driver and P11 own them)"
INSTALL = "the install inputs and layout - what to install and where (the header's reason)"
CONFIG_PATH = "the config's path itself, not a setting (the header's reason)"
ENV_MECH = "the engine-env mechanism - the config's \"env\" block; the ~2,424 env names are PLAN-p6-names-classify's (the header's reason)"
DESC = "the install descriptor the server reads but no one turns (the header's reason)"
ENGINE_ARGS = "the engine-args list - the install descriptor no one turns as a knob (the header's reason)"
IDENTITY = "the config's model identity, written by the setup - not a knob (the header's reason; ARCH 4's model -> model_name)"
ENGINE_OWN = "the QFN engine's own key - an operational/experimental knob read from the run config with the engine's own defaults; nothing in this tree's setup, server or app turns it (the header's reason)"
TURBO_NOTE = "the Turbo toggle's record - serve/models.py's turbo_enable writes it (since/before/args/env/parallel/applied/one_at_a_time) and turbo_info/turbo_disable read it: the mechanism's state, not a setting; the schema's turbo entry is ARCH 4's availability/level form (the header's reason)"
MCP_DESC = "the MCP server descriptor's own field - mcp_servers is free: the subtables are the user's own (the header's reason)"
VISION_EXE = "the install descriptor's exe, and the vision section's encoder exe (vision.exe - keyed under it)"
TOK_META = "the tokenizer extract's return (saguaro.py's qwen4_tokenizer_step: STK.extract's pre / vocab_size), not the model config"

# Every flag the two entry points parse, each keyed to its settings entry or excluded with the header's
# reason.  A flag the code grows without a pin fails TheScanMatchesThePin; a keyed flag must be named by
# its entry's `replaces` (TheSchemaCoversEveryRead).
FLAG_PINS = {
    "serve/server.py": {
        "--allow": K("allow"),
        "--api-key": K("api_key"),
        "--config": X(CONFIG_PATH),
        "--engine": X("a test/internal flag - the mock engine's answers (the header's reason)"),
        "--exit-on-fail": K("exit_on_fail"),
        "--fit-max-tokens": K("fit_max_tokens"),
        "--gpu": K("gpus"),
        "--host": K("host"),
        "--idle-unload": K("idle_unload_s"),
        "--mcp-config": K("mcp_servers"),
        "--open": X("the action form - its kept form is the open_browser key (the header's reason)"),
        "--parent-pipe": X("a test/internal flag - saguaro.py's own pipe (the header's reason)"),
        "--pin-model": K("pin_model"),
        "--port": K("port"),
        "--script": X("a test/internal flag - the mock engine's answers (the header's reason)"),
        "--slot-save-path": K("slot_save_path"),
        "--tokenizer": K("tokenizer"),
    },
    "saguaro.py": {
        "--all-text": X(ACTION),
        "--allow": K("allow"),
        "--api-key": K("api_key"),
        "--backend": K("backend"),
        "--bench": X(ACTION),
        "--bench-anyway": X(ACTION),
        "--bench-lock-ok": X(ACTION),
        "--bench-out": X(ACTION),
        "--bench-parallel": X(ACTION),
        "--bench-rounds": X(ACTION),
        "--bench-smoke": X(ACTION),
        "--bench-text-ref": X(ACTION),
        "--bench-tokens": X(ACTION),
        "--bench-wait": X(ACTION),
        "--calibrate": X(ACTION),
        "--cards": X(ACTION),             # (the card hold's: --hold-cards and its modifiers, PLAN card-hold)
        "--for": X(ACTION),
        "--hold-cards": X(ACTION),
        "--hold-pid": X(ACTION),
        "--hold-status": X(ACTION),
        "--hold-token": X(ACTION),
        "--release-cards": X(ACTION),
        "--until": X(ACTION),
        "--who": X(ACTION),
        "--check": X(ACTION),
        "--compare": X(ACTION),
        "--config": X(CONFIG_PATH),
        "--configs-dir": X(ACTION),
        "--context": K("max_context"),
        "--copy": X(ACTION),
        "--cuda-arch": X(BUILD),
        "--download-model": X(ACTION),
        "--draft": K("drafter"),
        "--drafting": K("drafting"),
        "--ds4-quant": X(INSTALL),
        "--env": X(ENV_MECH),
        "--full-build-output": X(ACTION),
        "--gguf-dir": X(INSTALL),
        "--gpu": K("gpus"),
        "--gpus": K("gpus"),
        "--host": K("host"),
        "--host-compiler": X(BUILD),
        "--hy4-quant": X(INSTALL),
        "--idle-unload": K("idle_unload_s"),
        "--ik2-quant": X(INSTALL),
        "--import-model": X(ACTION),
        "--isa-floor": X(BUILD),
        "--llama-dir": X(BUILD),
        "--mm3-quant": X(INSTALL),
        "--mmap-experts": K("mmap_experts"),
        "--model": X(INSTALL),
        "--model-dir": X(INSTALL),
        "--models-dir": X(INSTALL),
        "--no-speed-calibration": K("drafting"),
        "--no-start": X(ACTION),
        "--no-vision": K("vision"),
        "--nvcc": X(BUILD),
        "--parallel": K("parallel"),
        "--plain": X(ACTION),
        "--preview": X(ACTION),
        "--preview-pc": X(ACTION),
        "--port": K("port"),
        "--quant": X(INSTALL),
        "--qwen4-quant": X(INSTALL),
        "--ram-budget-gib": K("ram_budget_gib"),
        "--rebuild": X(ACTION),
        "--ref": X(ACTION),
        "--repack": X(ACTION),
        "--report": X(ACTION),
        "--session-saves": K("session_saves"),
        "--setup": X(ACTION),
        "--speed-calibration": X(ACTION),
        "--update": X(ACTION),
        "--vision-dir": X(INSTALL),
        "--vision-gpu": K("vision"),
        "--vram-reserve-mib": K("vram_reserve_mib"),
        "--yes": X(ACTION),
    },
}

# --------------------------------------------------------------------------------- the pin: the keys

# Every config key the scanned files read, each keyed to its settings entry or excluded with a reason.
# The contexts a key serves beyond its entry are named in the reason (exe / args / env / cwd serve the
# install descriptors and the MCP server descriptors alike; gpu serves gpus and vision.gpu; the vision
# section's fields are read off the section's own dict, which the callers also name cfg).
KEY_PINS = {
    "serve/admin.py": {                       # (P11 server split part B: the admin move - the same reads
        "model_name": X(IDENTITY),            #  keyed exactly as server.py's and models.py's copies are)
    },
    "serve/mcp.py": {
        "args": X(MCP_DESC),
        "command": X(MCP_DESC),
        "cwd": X(MCP_DESC),
        "env": X(MCP_DESC),
        "headers": X(MCP_DESC),
        "mcp": K("mcp"),
        "mcpServers": K("mcp_servers"),
        "mcp_servers": K("mcp_servers"),
        "type": X(MCP_DESC),
        "url": X(MCP_DESC),
    },
    "serve/model_pull.py": {
        "backend": K("backend"),
        "installer": X(DESC),
    },
    "serve/models.py": {
        "arch": X(DESC),
        "args": X(ENGINE_ARGS),
        "backend": K("backend"),
        "env": X(ENV_MECH),
        "exe": X(VISION_EXE),
        "gpu": K("gpus"),
        "installer": X(DESC),
        "model_name": X(IDENTITY),
        "parallel": K("parallel"),
        "port": K("port"),
        "reasoning_effort": K("reasoning_effort"),
        "sampling": K("sampling"),
        "tokenizer": K("tokenizer"),
        "turbo": X(TURBO_NOTE),
        "vision": K("vision"),
        "vision_off": K("vision"),
        "draft": X(DESC),
        "mmproj": X(DESC),
        "mtp_pack": X(DESC),
        "pack": X(DESC),
    },
    "serve/host_copies.py": {                 # (several of serve/model_host.py's engines: the same descriptor)
        "backend": K("backend"),
        "copies": X(DESC),
        "copies_move": X(DESC),
        "keep": X(DESC),
        "log": X(DESC),
        "numa": X(DESC),
        "p2p": X(DESC),
        "prompt_cache_root": X(DESC),
        "save_delay": X(DESC),
        "session_dir": X(DESC),
        "max_context": K("max_context"),
    },
    "serve/model_host.py": {                  # (the model host's driver: the descriptor its command line is built
        "copy_count": X(DESC),                #  from; serve/host_copies.py writes this one)
        "draft_fixed": X(DESC),
        "root_doc": X(DESC),
        "exit_save": X(DESC),
        "save_quiet": X(DESC),
        "exe": X(VISION_EXE),
        "family": X(IDENTITY),
        "layout": X(DESC),
        "mmproj": X(DESC),                    #  (the vision tower's file; absent: no pictures)
        "picture_limits": X(DESC),            #  (written by serve/qfn_host.py: the size the server resizes to)
        "numa": X(DESC),
        "p2p": X(DESC),
        "pack": X(DESC),
        "mtp_pack": X(DESC),
        "vision_exe": X(VISION_EXE),         #  (gl-pictures-141: Glimmer's tower drives the external vision program)
    },
    "serve/qfn_host.py": {                    # (a saguaro-qfn config read for the model host: the same keys)
        "family": X(IDENTITY),
        "backend": K("backend"),
        "env": X(ENV_MECH),
        "exe": X(VISION_EXE),
        "gpu": K("gpus"),
        "host_exe": X(VISION_EXE),
        "layer_split": K("layer_split"),
        "model_name": X(IDENTITY),
        "parallel": K("parallel"),
        "settings": X(DESC),                  #  (the engine's settings block, passed on)
        "vision": K("vision"),
    },
    "serve/qfn_engine.py": {
        "arch": X(DESC),
        "args": X(ENGINE_ARGS),
        "backend": K("backend"),
        "batch_telemetry": X(ENGINE_OWN),
        "cwd": X(DESC),
        "drafting": K("drafting"),
        "effort_position": X(ENGINE_OWN),
        "elastic": K("vision.elastic"),
        "elastic_idle_s": K("vision.elastic_idle_s"),
        "elastic_keep_s": K("vision.elastic_keep_s"),
        "elastic_mib": K("vision.elastic_mib"),
        "engine_ready_s": X(ENGINE_OWN),
        "engine_silence_s": X(ENGINE_OWN),
        "env": X(ENV_MECH),
        "exe": X(VISION_EXE),
        "exit_save_timeout_s": X(ENGINE_OWN),
        "expert_profile_save": X(ENGINE_OWN),
        "expert_profile_save_every": X(ENGINE_OWN),
        "gpu": K("gpus"),
        "gpu_order": X(ENGINE_OWN),
        "hip_ordinal": X(ENGINE_OWN),
        "layer_split": K("layer_split"),
        "lib_dirs": X(DESC),
        "log": X(DESC),
        "max_tokens": K("vision.max_tokens"),
        "min_tokens": K("vision.min_tokens"),
        "mmproj": K("vision.mmproj"),
        "model": K("vision.model"),
        "no_pad_resize": K("vision.no_pad_resize"),
        "parallel": K("parallel"),
        "pool_cores": X(ENGINE_OWN),
        "repeatable": X(ENGINE_OWN),
        "split_skip_if_fits": X(ENGINE_OWN),
        "threads": K("vision.threads"),
        "user_args": K("user_args"),
        "vision": K("vision"),
        "vram_elastic": K("vram_elastic"),
        "vram_segment_mib": X(ENGINE_OWN),
    },
    "serve/quality.py": {
        "settings": X("the settings block itself - the 'Speed and accuracy' page reads a row's key out of it to "
                      "show this server's value (the schema's default where the block leaves it out); the block's "
                      "name is the schema's container, not an entry"),
    },
    "serve/savings.py": {
        "live_prices": K("live_prices"),
    },
    "serve/server.py": {
        "host_notes": X(DESC),                #  (serve/qfn_host.py's own lines, printed at the start)
        "aliases": K("aliases"),
        "allow": K("allow"),
        "api_key": K("api_key"),
        "arch": X(DESC),
        "args": X(ENGINE_ARGS),
        "host_ignored": X("qfn_host.to_host's words for the start line, never in a file"),
        "host_notes": X("qfn_host.to_host's words for the start line, never in a file"),
        "backend": K("backend"),
        "copies": X(DESC),
        "cors_origins": K("cors_origins"),
        "cwd": X(DESC),
        "env": X(ENV_MECH),
        "exe": X(VISION_EXE),
        "fit_max_tokens": K("fit_max_tokens"),
        "gpu": K("gpus"),
        "host": K("host"),
        "idle_unload_s": K("idle_unload_s"),
        "installer": X(DESC),
        "label": X(DESC),
        "layer_split": K("layer_split"),
        "lib_dirs": X(DESC),
        "live_prices": K("live_prices"),
        "load_by_name": K("load_by_name"),
        "log": X(DESC),
        "loop_guard": K("loop_guard"),
        "max_pixels": X("the vision reader's pixel budget (P3 item 10, MEM-13): the config's explicit "
                        "max_pixels, else its max_tokens on the tower's grid - the reader's own bound, "
                        "the vision table does not name it"),
        "max_tokens": K("vision.max_tokens"),
        "min_tokens": K("vision.min_tokens"),
        "mmproj": K("vision.mmproj"),
        "model": K("vision.model"),
        "model_management": K("model_management"),
        "model_name": X(IDENTITY),
        "no_flash_attn": K("vision.no_flash_attn"),
        "no_pad_resize": K("vision.no_pad_resize"),
        "pack": X(DESC),
        "pin_model": K("pin_model"),
        "priority": K("priority"),
        "priority_idle_s": K("priority_idle_s"),
        "rank_ceiling": K("rank_ceiling"),
        "reasoning_budget_tokens": K("thinking_budget"),
        "reasoning_effort": K("reasoning_effort"),
        "sampling": K("sampling"),
        "session_dir": X(DESC),
        "slot_save_path": K("slot_save_path"),
        "thinking_budget": K("thinking_budget"),
        "threads": K("vision.threads"),
        "tokenizer": K("tokenizer"),
        "vision": K("vision"),
    },
    "serve/turn_record.py": {
        "log": X(DESC),
        "turn_log": K("turn_log"),
    },
    "serve/update.py": {
        "backend": K("backend"),
        "exe": X(DESC),
    },
    "saguaro.py": {
        "api_key": K("api_key"),
        "arch": X(DESC),
        "args": X(ENGINE_ARGS),
        "backend": K("backend"),
        "cwd": X(DESC),
        "env": X(ENV_MECH),
        "exe": X(DESC),
        "gpu": K("gpus"),
        "host": K("host"),
        "installer": X(DESC),
        "lib_dirs": X(DESC),
        "log": X(DESC),
        "model_name": X(IDENTITY),
        "mtp_pack": X(DESC),
        "no_peer": K("no_peer"),             # (1.3.11 setup-peer-device-mismatch: the setup's record - a settings.toml entry since settings-1311-env-to-toml)
        "open_browser": K("open_browser"),
        "parallel": K("parallel"),
        "port": K("port"),
        "pre": N(TOK_META),
        "reasoning_effort": K("reasoning_effort"),
        "settings": X("the settings block itself: a setup again keeps the block's connection keys nothing reads, "
                      "so the start still refuses (inherit_server_settings)"),
        "thinking_budget": K("thinking_budget"),
        "tokenizer": K("tokenizer"),
        "vision": K("vision"),
        "vision_exe": X(VISION_EXE),         #  (gl-pictures-141: Glimmer's tower drives the external vision program)
        "vocab_size": N(TOK_META),
        "vram_elastic": K("vram_elastic"),
    },
    "tools/config_values.py": {               # (where both kinds of config keep the same values)
        "args": X(ENGINE_ARGS),
        "copies": X(DESC),
        "devices": X(DESC),
        "exe": X(VISION_EXE),
        "gpu": K("gpus"),
        "max_context": K("max_context"),
        "numa": X(DESC),
        "p2p": X(DESC),
        "pack": X(DESC),
        "parallel": K("parallel"),
        "tokenizer": K("tokenizer"),
    },
    "engines/qfn/strata_control/drafting.py": {
        "args": X(ENGINE_ARGS),
        "drafting": K("drafting"),
        "model_name": X(IDENTITY),
        "mtp": K("mtp"),
    },
    "engines/qfn/strata_control/draft_layer.py": {
        "args": X(ENGINE_ARGS),
        "mtp": K("mtp"),
    },
    "tools/settings_schema.py": {
        "env": X("the config's env block: dead_switch_note names the switches in it that 1.4 reads no more"),
        # (GitHub #33: the block's read moved here with the --settings-file builder - serve/server.py's
        #  qfn_settings_args is now a thin wrapper over it, and every engine-starting tool shares this one)
        "settings": X("the settings block itself - the mechanism's entry (qfn_settings_args validates and "
                      "resolves the block before the engine spawns; the block's name is the schema's "
                      "container, not an entry)"),
    },
}

# The p2a seeds as they stand after the int-14d merges (test_settings_schema.py's SEED_KEYS, which the
# test below pins this against): the keys P3-P5 needed - the settings mechanism itself (settings_schema.validate /
# resolve) reads and provides them, the consumption is the engine's and P3's.  force_config is out - withdrawn
# (Ken 12-17, p3-force UPDATE 1, D-041: REMOVED_KEYS, warned about and ignored, never known); oom_priority is in
# (p3-foreign-pressure item B: the engine's reader takes it at load, settings_file.hpp, and generate.cpp applies
# its posture) - the same engine-read family as the others; the pin table scans the Python entry points only, so
# the engine's reads ride with the seeds.  They are the only entries the reverse direction accepts without a
# read of name or old form.
MECHANISM_SEEDS = {"memory_mode", "oom_priority", "ram_cap_mib", "vram_cap_mib",
                   "full_context_conversations", "ignore_machine_profile", "turbo",
                   # settings-1311-env-to-toml: 1.3.11's kernel switches, converted - the engine's reader
                   # takes them at load (settings_file.hpp into kernel_settings.hpp's store) and the batch
                   # pump / the P40 kernels consume them (generate.cpp + the kernel headers); the pin table
                   # scans the Python entry points only, so the engine's reads ride with the seeds - the
                   # same engine-read family as oom_priority's
                   "spec_pipe", "spec_pipe_rows", "spec_pipe_chain", "spec_pipe_gate", "spec_pipe_copy",
                   "spec_pipe_copy_rows", "spec_pipe_adapt", "spec_pipe_rows_lo", "spec_pipe_gate_lo",
                   "hc_p40", "qkv_packed", "p40_shgate", "attn_p40", "p40_expert", "router_p40",
                   "router_p40_dry", "scores_p40", "topk_p40",
                   # env-reads-1313-settings: the 1.3.12/1.3.13 reads, converted - the same engine-read
                   # family (settings_file.hpp parses them into the store; the session folder's options,
                   # verify.cpp, the GDN and the prefill MMQ's readers consume them), and their old env
                   # names stay accepted through the reader's legacy_env_settings shim
                   "dirty_cap_mb", "qsa_beside", "gdn_p40", "prefill_mmq_skip", "sm61_dense_mmq",
                   "sm61_dense_mmq_skip", "sm61_pattn_scores"}


# --------------------------------------------------------------------------------- the completeness functions

def schema_entry(schema: dict, path: str):
    """The schema entry a dotted path names (None when it does not): load_schema's tree, a table's
    fields under "fields"."""
    node = schema
    parts = path.split(".")
    for i, part in enumerate(parts):
        if not isinstance(node, dict) or part not in node:
            return None
        node = node[part]
        if i < len(parts) - 1:
            node = node.get("fields", {})
    return node


def reads_in_use() -> set:
    """Every flag and config key form the pin table covers - the old forms a `replaces` may name."""
    forms = set()
    for pinned in FLAG_PINS.values():
        forms.update(pinned)
    for pinned in KEY_PINS.values():
        forms.update(pinned)
    return forms


def unread_keys(schema: dict, forms: set, name_reads: set, seeds: set = MECHANISM_SEEDS) -> set:
    """The schema's top-level keys nothing reads: not read by name (a keyed pin whose path is the key
    itself), not through any `replaces` old form the code carries, not a mechanism seed.  A table's
    fields ride with the table."""
    unread = set()
    for key, entry in schema.items():
        if key in name_reads:
            continue
        if any(old in forms for old in entry.get("replaces") or []):
            continue
        if key in seeds:
            continue
        unread.add(key)
    return unread


def name_reads(pins: dict) -> set:
    """The top-level schema keys a keyed pin reads by their own name (the pin's key == its path)."""
    return {key for pinned in pins.values() for key, (kind, path) in pinned.items()
            if kind == KEYED and "." not in path and key == path}


def env_gaps(texts: dict, allowlist: set) -> list:
    """(file, name) pairs: the SAGUARO_* env reads the texts carry that the allowlist does not."""
    out = []
    for rel, text in texts.items():
        for _, name in env_reads_in(text):
            if (rel, name) not in allowlist:
                out.append((rel, name))
    return sorted(out)


def _text(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8")


# --------------------------------------------------------------------------------- the tests

class TheScanMatchesThePin(unittest.TestCase):
    """The code's reads are exactly what the pin table says - a flag or config key the code grows
    without a pin (an unlisted read) fails here, and so does a pin the code no longer carries."""

    def test_the_flags_are_what_the_pin_says(self):
        for rel in sorted(set(FLAG_FILES) | set(FLAG_PINS)):
            found = scan_flags(_text(rel)) if (ROOT / rel).is_file() else set()
            pinned = FLAG_PINS.get(rel, {})
            self.assertEqual(unlisted(found, pinned), [], f"{rel}: unlisted flag reads")
            self.assertEqual(stale(pinned, found), [], f"{rel}: stale flag pins")

    def test_the_config_keys_are_what_the_pin_says(self):
        for rel in sorted(set(KEY_FILES) | set(KEY_PINS)):
            found = scan_keys(_text(rel)) if (ROOT / rel).is_file() else set()
            pinned = KEY_PINS.get(rel, {})
            self.assertEqual(unlisted(found, pinned), [], f"{rel}: unlisted config-key reads")
            self.assertEqual(stale(pinned, found), [], f"{rel}: stale config-key pins")


class TheSchemaCoversEveryRead(unittest.TestCase):
    """Every read the pin keys names a settings.toml entry that really carries it."""

    def setUp(self):
        self.schema = SS.load_schema()

    def test_every_keyed_read_names_a_schema_entry(self):
        for rel, pinned in sorted(FLAG_PINS.items()):
            for flag, (kind, path) in sorted(pinned.items()):
                if kind == KEYED:
                    self.assertIsNotNone(schema_entry(self.schema, path), f"{rel}: {flag} -> {path}")

    def test_every_keyed_config_read_names_a_schema_entry(self):
        for rel, pinned in sorted(KEY_PINS.items()):
            for key, (kind, path) in sorted(pinned.items()):
                if kind == KEYED:
                    self.assertIsNotNone(schema_entry(self.schema, path), f"{rel}: {key} -> {path}")

    def test_a_keyed_top_level_read_is_the_entry_or_an_old_form_it_replaces(self):
        # (a flag or config key the code reads maps to its entry only through the entry's `replaces`, or
        # by the entry's own name - a mapping no entry claims is a gap the pin hides)
        for rel, pinned in sorted(FLAG_PINS.items()):
            for old, (kind, path) in sorted(pinned.items()):
                if kind != KEYED or "." in path:
                    continue
                replaces = schema_entry(self.schema, path).get("replaces") or []
                self.assertIn(old, replaces, f"{rel}: {old} -> {path} names no replaces")
        for rel, pinned in sorted(KEY_PINS.items()):
            for old, (kind, path) in sorted(pinned.items()):
                if kind != KEYED or "." in path:
                    continue
                entry = schema_entry(self.schema, path)
                self.assertTrue(old == path or old in (entry.get("replaces") or []),
                                f"{rel}: {old} -> {path} is neither the key nor one of its replaces")

    def test_every_excluded_and_not_a_setting_read_carries_its_reason(self):
        for pins, what in ((FLAG_PINS, "flag"), (KEY_PINS, "config key")):
            for rel, pinned in sorted(pins.items()):
                for read, (kind, detail) in sorted(pinned.items()):
                    if kind in (EXCLUDED, NOT_A_SETTING):
                        self.assertTrue(isinstance(detail, str) and detail.strip(),
                                        f"{rel}: {what} {read} is {kind} with no reason")


class NothingInSettingsIsUnread(unittest.TestCase):
    """The reverse direction: every settings.toml key is read - by name, or through the old form its
    `replaces` names, or as a p2a seed the settings mechanism itself provides."""

    def setUp(self):
        self.schema = SS.load_schema()

    def test_every_schema_key_is_read(self):
        unread = unread_keys(self.schema, reads_in_use(), name_reads(FLAG_PINS) | name_reads(KEY_PINS))
        self.assertEqual(unread, set(), f"settings.toml entries nothing reads: {sorted(unread)}")

    def test_the_mechanism_seeds_are_the_p2a_seeds_and_resolve(self):
        # (the seeds the reverse direction accepts without a read: exactly the p2a set, each a real
        # entry resolve() provides - the mechanism reads them, the consumption is P3's)
        from test_settings_schema import SEED_KEYS
        self.assertEqual(MECHANISM_SEEDS, SEED_KEYS)
        defaults = SS.defaults(self.schema)
        for key in sorted(MECHANISM_SEEDS):
            self.assertIn(key, self.schema, key)
            self.assertIn(key, defaults, key)


class TheEnvClause(unittest.TestCase):
    """The env half of the plan's enumeration: no setting comes from env (the ban, CFG-2), and every
    SAGUARO_* read the scanned files carry sits in the allowlist - the names are p6-names-classify's."""

    def test_no_schema_key_may_come_from_env(self):
        schema = SS.load_schema()
        for path, entry in SS._walk(schema):
            self.assertFalse(entry["env"], f"{path} must not be readable from env")

    def test_every_env_read_in_the_scanned_files_is_allowlisted(self):
        allowlist = EB.load_allowlist()
        texts = {rel: _text(rel) for rel in sorted(set(FLAG_FILES) | set(KEY_FILES))}
        self.assertEqual(env_gaps(texts, allowlist), [], "unlisted SAGUARO_* env reads")


class PlantedReads(unittest.TestCase):
    """"It must fail on a planted unlisted read (show it)" - the plan's own demand.  Each test plants a
    read the pin does not carry and shows the completeness check failing on it: the scanner sees it, the
    gap is reported, and the real tree stays clean (TheScanMatchesThePin above)."""

    def test_a_planted_flag_is_unlisted(self):
        rel = "serve/server.py"
        text = _text(rel) + '\nap.add_argument("--planted-knob")\n'
        gaps = unlisted(scan_flags(text), FLAG_PINS[rel])
        self.assertEqual(gaps, ["--planted-knob"])
        self.assertEqual(unlisted(scan_flags(_text(rel)), FLAG_PINS[rel]), [])

    def test_a_planted_config_key_read_is_unlisted(self):
        rel = "serve/server.py"
        text = _text(rel) + '\nv = cfg.get("planted_key")\n'
        gaps = unlisted(scan_keys(text), KEY_PINS[rel])
        self.assertEqual(gaps, ["planted_key"])
        self.assertEqual(unlisted(scan_keys(_text(rel)), KEY_PINS[rel]), [])

    def test_a_planted_env_read_is_unlisted(self):
        allowlist = EB.load_allowlist()
        # (the plant's text assembled apart: one literal would carry the read shape to the tree's env ban
        #  lint - tools/check_env_ban.py, whose PY_READS this module's scanner reuses - and the lint would
        #  see fixture data as a read; the runtime text is the same shape either way)
        planted = 'os.environ.get("SAGUARO_' + 'PLANTED_READ")'
        gaps = env_gaps({"serve/server.py": planted}, allowlist)
        self.assertEqual(gaps, [("serve/server.py", "SAGUARO_PLANTED_READ")])
        self.assertEqual(env_gaps({"serve/server.py": _text("serve/server.py")}, allowlist), [])

    def test_an_unread_schema_entry_is_caught(self):
        # (the reverse direction's failure, shown: a settings entry nothing reads - no name read, no
        # replaces form in use, no mechanism seed - is reported; the real schema reports none)
        schema = {"planted": {"type": "bool", "rule": "CFG-1", "doc": "d", "env": False, "fields": {}}}
        self.assertEqual(unread_keys(schema, set(), set()), {"planted"})
        real = SS.load_schema()
        self.assertEqual(unread_keys(real, reads_in_use(), name_reads(FLAG_PINS) | name_reads(KEY_PINS)), set())

    def test_an_entry_whose_old_form_is_read_is_not_unread(self):
        # (the control: the same entry with its old form among the reads the code carries is read - the
        # migration semantics: the old form keeps working and is mapped)
        schema = {"grown": {"type": "int", "rule": "CFG-1", "doc": "d", "env": False, "fields": {},
                            "replaces": ["--grown"]}}
        self.assertEqual(unread_keys(schema, {"--grown"}, set()), set())
        self.assertEqual(unread_keys(schema, set(), set()), {"grown"})


if __name__ == "__main__":
    unittest.main()