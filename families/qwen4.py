"""families/qwen4.py - Qwen4-35B-A3B (the "qwen4" family): its descriptor.

A model choice of its own whose configs are QFN's family (one engine, saguaro-qfn - the qwen4exp graph compiled
for the model's sizes; its kernels compiled for these sizes too).  Its catalog is tools/qwen4/models.json (the
models, their quants and sizes); offered once the catalog names a released model.  The engine answers
`--plan --json` (saguaro-qfn, p3-plan-at-load), as QFN's does.  The drafter is the MTP block ("dmtp": Qwen4's
own drafting choice); pictures through the QFN vision reader.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from families import qfn as QF   # (the Qwen4 family rides QFN's engine and reuses its measured
                                  #  constants - as the fit model did: tools/qwen4_fit.py imported
                                  #  qfn_fit for them)

FAMILY = "qwen4"
NAME = "Qwen4"                             # the --model id (the installer record's model; maya_quants.QWEN4)
SHOWN = "Qwen4 (saguaro-qfn)"              # the model question's row (saguaro.py QWEN4_SHOWN)
IDS = ("Qwen4",)

ENGINE = {"target": "saguaro-qfn", "exe": "saguaro-qfn", "planner": True}

QUANTS = {"manifest": None,
          "catalog": "tools/qwen4/models.json",   # the models and their quants (tools/qwen4_fit -> families)
          "shown": None,
          "default": None,                  # (the catalog's default_quant per model)
          "recommend": None}

VISION = {"note": "pictures through QFN's picture reader (families/qfn.py VISION); the catalog's models name "
                  "their own mmproj files"}

DRAFTER = {"mtp": "the model's MTP block (the default)", "dmtp": "Qwen4-35B-A3B's own drafting choice"}

CONTEXTS = None                            # (the menu comes from the catalog's model entry: cat["contexts"])
DEFAULT_CONTEXT = None

PARALLEL = {"supported": True, "max": 32,
            "why": "Qwen3.8-Flash-Next's batch window holds 8 rows; a layer split runs more in pipelined groups "
                   "and the engine says how many it uses"}

BACKENDS = ("cuda", "hip", "metal")
MIN_CC = 60                                # (QFN's engine's floor: it reads the sizes from the GGUF)

# ------------------------------------------------------------------------------------------------ the fit rules
# (moved here from tools/qwen4_fit.py verbatim - PLAN-p11-family-descriptors item 2: the fit models dissolve
#  into the descriptors; the setup, the docs' table and tools/qwen4_dayone.py read them from here.  The
#  engine's own `--plan --json` (saguaro-qfn, p3-plan-at-load - ENGINE["planner"] above) is the fit the
#  setup's check (saguaro.py setup_plan_check) and --update's CTX-8 check ask: fit() below prices the
#  catalog's models, the verdict comes from the engine.)

GIB = 1 << 30
CATALOG = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) / "tools" / "qwen4" / "models.json"
KV_BYTES_LAYER = QF.KV_BYTES // 12                    # int8 K/V a token per full-attention (QSA) layer (Flash-Next's)
KV_RESIDENT = QF.KV_RESIDENT
ACTIVATIONS_GIB = QF.ACTIVATIONS_GIB
RESERVE_GIB = QF.RESERVE_GIB
RAM_SPARE_GB = QF.RAM_SPARE_GB
RAM_SYSTEM_GIB = QF.RAM_SYSTEM_GIB
MAX_GROUP = QF.MAX_GROUP
# The least RAM the engine runs in (--resident-budget-gib 0.01: every expert read from the disk), measured on mortar
# (RX 9070 XT, 12-06; tools/card_tests/lowmem_sim.sh, logs plans/q1/shared-mode-134/LOWMEM-SIM.md ROUND 3): a memory limit of N
# GiB for the whole engine, a context FILLED to ~62K / ~250K tokens (a needle read back), a 200-token answer, then a 1 GiB
# neighbour - no OOM kill.  Each: (floor at 64K, at 256K); between them in proportion to the context.
ENGINE_FLOOR_GIB = {"default": (6.0, 12.0)}
OS_ALLOWANCE_GIB = 4.0         # (the OS, a desktop and an editor beside the engine)


QUALITY_FLOOR_QUANT = "ud-iq3_xxs"
SSD_CACHE_RATIO = 1.0         # (the SSD share must fit the spare page cache: a share beyond it keeps reading the disk)


def engine_floor_gib(quant: str, ctx: int = 65536) -> float:
    lo, hi = ENGINE_FLOOR_GIB.get(quant) or ENGINE_FLOOR_GIB["default"]
    t = min(1.0, max(0.0, (ctx - 65536) / (262144 - 65536)))
    return lo + (hi - lo) * t


def min_ram_gib(quant: str, ctx: int = 65536) -> float:
    """The PC's RAM the setup accepts for `quant` at `ctx`: the engine's floor and the OS allowance."""
    return engine_floor_gib(quant, ctx) + OS_ALLOWANCE_GIB
EMBED_B = 248320 * 2048 * 2 / 1e9                     # (Qwen3.5's vocabulary, in and out, at hidden 2048)
# the machines Saguaro is tested on (README's columns) and the ones the briefing names: cards, RAM, backend
HARDWARE = {
    "1x T4": {"cards": [15.0], "ram": 64, "backend": "cuda", "arch": "sm_75"},
    "2x T4": {"cards": [15.0] * 2, "ram": 128, "backend": "cuda", "arch": "sm_75"},
    "4x T4": {"cards": [15.0] * 4, "ram": 251, "backend": "cuda", "arch": "sm_75", "peer": 2},   # (2+2 sockets)
    "RX 9070 XT": {"cards": [16.0], "ram": 96, "backend": "hip", "arch": "gfx1201"},
    "Tesla P40": {"cards": [24.0], "ram": 32, "backend": "cuda", "arch": "sm_61"},
    "M2 Max 32 GB": {"cards": [24.0], "ram": 32, "backend": "metal", "arch": "apple"},
}
# the Mac (Metal): the setup reads this fit's "runs" / "where" / "tail_gib" for saguaro-qfn (its figures modelled
# on llama.cpp's Metal memory plan; streaming and the arena: saguaro.py QWEN4_COMPILED_METAL_*).  "cards" is the Metal
# working set (metal_gpus: 0.85 of the RAM; MTLDevice.recommendedMaxWorkingSetSize, 25.0 GiB on a 32 GB M2 Max).  On the
# GPU: the dense weights, the K/V (q8_0, the whole context, every attention layer's K and V and the indexer's f16 key)
# and METAL_RESERVE_GIB of buffers; the routed experts of as many layers as the rest holds; the other layers' experts
# computed on the CPU from the mmap, the n-gram table read on demand (the page cache) - both in the same unified RAM.
METAL_SHARE = 0.78                                    # (recommendedMaxWorkingSetSize / RAM, measured on the M2 Max)
METAL_RESERVE_GIB = 3.0                               # (the engine's --reserve-gib default: compute buffers, the OS)
METAL_KV_ELT = 34 / 32                                # (q8_0: 32 values in 34 bytes)
METAL_INDEX_KEY = 256                                 # (llama.cpp keeps the indexer's key at head_dim, in the K/V type)
METAL_CONTEXTS = (262144, 131072, 65536, 32768)
METAL_RAM_SYSTEM_GIB = 4.0                            # (macOS and the apps beside it)
METAL_ENGRAM_HOT = 0.1                                # (the n-gram table's rows a conversation touches stay cached)
METAL_COMPUTE_GIB = 1.2                               # (llama.cpp's Metal compute buffer at a 512-token chunk)
# pictures: vision-qfn resident beside the engine with Qwen4-35B-A3B's mmproj-F16 (0.84 GiB) - 1.15 GB footprint on an
# M2 Max after its 1024-token warm-up; counted in the working set and the RAM (the engine's --reserve-gib grows by it)
METAL_VISION_GIB = 1.2
# growing K/V (the engine's default): the K/V is made by steps - METAL_GROW_STEP, twice that, ... up to the context - and
# each step places the experts anew (a step whose K/V needs their room moves the last layers' experts to the CPU).  A
# Metal buffer counts whole in the working set once resident, untouched pages too, so a step is the unit, not a page.
# The reserve beside the weights and the K/V is then the compute buffer at that step (metal_compute_gib) and a margin.
METAL_GROW_STEP = 32768
METAL_GROW_MARGIN_GIB = 1.4                           # (M2 Max: prompts read with 23.47 GiB of buffers, 23.8 ran out)


def catalog() -> dict:
    return json.loads(CATALOG.read_text(encoding="utf-8"))


def models() -> dict:
    return catalog()["models"]


def model(key: str) -> dict:
    m = models().get(key)
    if m is None:
        raise KeyError(f"no Qwen4 model {key!r} in {CATALOG} (known: {', '.join(models())})")
    return m


def released() -> list:
    """The model keys the setup offers: released with a repo named."""
    return [k for k, m in models().items() if m.get("released") and m.get("repo")]


def quant_type(key: str, quant: str) -> str:
    return model(key)["quants"][quant]["type"]


def published(key: str) -> bool:
    """The model's GGUFs are on Hugging Face (its catalog "gguf": the setup downloads them, nothing is converted)."""
    return bool(model(key).get("gguf"))


def files(key: str, quant: str) -> list:
    """A published quant's files [(name, size, sha256)] in order (shard 1 first)."""
    return [(n, v[0], v[1]) for n, v in (model(key)["quants"][quant].get("files") or {}).items()]


ROLES = ("header", "model", "table", "model+table")


def roles(key: str, quant: str) -> dict:
    """What each of a published quant's files holds: the catalog's "roles" ("header": metadata only, "model": weights,
    "table": the n-gram table alone, "model+table": weights and the table - "engram_bytes" of it), else unsloth's pair:
    the model, then its n-gram table."""
    q = model(key)["quants"][quant]
    names = list(q.get("files") or {})
    given = q.get("roles")
    if given:
        if set(given) != set(names) or any(r not in ROLES for r in given.values()):
            raise ValueError(f"{quant}: \"roles\" must name each of its files once, as one of {', '.join(ROLES)}")
        return dict(given)
    return {n: "model" if i == 0 else "table" for i, n in enumerate(names)}


def offered(key: str) -> list:
    """The quants the setup's question lists: the model's "ladder" (one per card size), else every quant; the rest
    are taken by their id."""
    lad = model(key).get("ladder")
    return [r["quant"] for r in lad] if lad else list(model(key)["quants"])


def ladder_card(key: str, quant: str):
    """The card size (GB) a ladder row is picked for, None for one picked for quality (Q8_0)."""
    return next((r["card_gb"] for r in model(key).get("ladder") or [] if r["quant"] == quant), None)


def resolve_quant(key: str, name: str) -> str | None:
    """A quant by its key, its type ("UD-Q4_K_XL", "Q8_0") or an alias ("q4", "q8"), any case; None if unknown."""
    m, low = model(key), str(name or "").strip().lower()
    if low in m["quants"]:
        return low
    if low in (m.get("aliases") or {}):
        return m["aliases"][low]
    return next((q for q, e in m["quants"].items() if e["type"].lower() == low), None)


def file_name(key: str, quant: str) -> str:
    """The quant's model GGUF: a published one's first shard (the engine finds the others by their -0000N-of- names,
    whatever each holds), else <Name>-<TYPE>.gguf (tools/qwen4_dayone.py's)."""
    fs = files(key, quant)
    return fs[0][0] if fs else f"{model(key)['name']}-{quant_type(key, quant)}.gguf"


def engram_gib(key: str, quant: str) -> float:
    """The quant's n-gram (engram) table, read on demand from RAM / the page cache, never VRAM: its "table" files, and
    the "engram_bytes" a "model+table" file holds of it."""
    r = roles(key, quant)
    alone = sum(f[1] for f in files(key, quant) if r[f[0]] == "table")
    inside = (model(key)["quants"][quant].get("engram_bytes") or 0) if "model+table" in r.values() else 0
    return (alone + inside) / GIB


def quant_bytes(key: str, quant: str) -> float:
    """What a quant is ordered by: its model file's size, else its nominal bits."""
    fs = files(key, quant)
    if not fs:
        return model(key)["quants"][quant]["bpw"] * 1e9
    r = roles(key, quant)
    inside = (model(key)["quants"][quant].get("engram_bytes") or 0) if "model+table" in r.values() else 0
    return sum(f[1] for f in fs if r[f[0]] != "table") - inside


def weights_gib(key: str, quant: str, gguf: Path | None = None) -> float:
    """The quant's weights: its file's size when it exists, else parameters x nominal bits."""
    if gguf is not None and Path(gguf).is_file():
        return Path(gguf).stat().st_size / GIB
    if files(key, quant):
        return quant_bytes(key, quant) / GIB
    m = model(key)
    return m["params_b"] * 1e9 * m["quants"][quant]["bpw"] / 8 / GIB


def dense_fraction(key: str) -> float:
    """The share of a MoE's weights that is not routed experts (attention, embeddings, shared expert, router): the
    active parameters less the routed experts a token uses, over all of them.  1.0 for a dense model."""
    m = model(key)
    if m["kind"] != "moe":
        return 1.0
    g = m.get("geometry") or {}
    ff = g.get("moe_intermediate_size")
    routed = (g["num_hidden_layers"] * g["num_experts_per_tok"] * 3 * g["hidden_size"] * ff / 1e9) if ff else \
        m["active_b"] * 0.4
    dense_b = max(m["active_b"] - routed, EMBED_B)
    return min(1.0, dense_b / m["params_b"])


def kv_layers(key: str) -> int:
    g = model(key).get("geometry") or {}
    return max(1, int(g.get("num_hidden_layers", 48)) // int(g.get("full_attention_interval", 4)))


def kv_gib(key: str, tokens: int) -> float:
    return kv_layers(key) * KV_BYTES_LAYER * tokens / GIB


def kv_pinned_gib(key: str, tokens: int, par: int = 1) -> float:
    """The pinned RAM a conversation's K/V costs on the compiled engine (--kv int8): the whole cache is pinned - the
    newest KV_RESIDENT cells of each layer sit on the cards too - the QSA layers x KV_BYTES_LAYER a token: ~2.6 GiB at
    256K, ~10.3 at 1M (QFN's kv_pinned_gib, at this model's layers)."""
    return int(tokens) * kv_layers(key) * KV_BYTES_LAYER * max(1, int(par)) / GIB


def default_context(key: str, cards: list, quant: str | None = None,
                    ram_gb: float | None = None, slot_holds=None) -> int:
    """The setup's context on these cards (VRAM in GB) and RAM: the largest of the catalog's contexts the quant runs
    at - the fit's card check (its weights, the resident K/V window and the activations on the smallest card) - and a
    full conversation's int8 K/V (kv_pinned_gib) in the RAM the CPU-side experts, the n-gram table and
    RAM_HEADROOM_GIB leave: 1M on one T4 with 64 GB; else the catalog's largest context that does, else its smallest.
    (The quant menu is judged at QUANT_CONTEXT through ram_holds, not here.)
    slot_holds: (context, that context's fit) -> does a batch slot hold a whole conversation of it - the check the setup
    makes when it writes the config (saguaro.py's qfn_parallel_slot_check), so it never recommends what it refuses."""
    cat = catalog()
    if not cards:
        return cat["default_context"]
    cards = [float(c) for c in cards][:max_cards(key)]
    m = model(key)
    q = quant or m.get("default_quant") or next(iter(m["quants"]))

    def serves(c: int) -> bool:
        f = fit(key, q, cards, ram_gb or 0, ctx=c)
        if not f["runs"]:
            return False
        if ram_gb:
            left = ram_gb - RAM_SYSTEM_GIB - f.get("spill_gib", 0.0) - RAM_HEADROOM_GIB   # (the n-gram table: RAM or SSD)
            if kv_pinned_gib(key, c) > left:
                return False
        return slot_holds is None or slot_holds(c, f)
    fits = [c for c in cat["contexts"] if serves(c)]
    return max(fits) if fits else min(cat["contexts"])


def max_cards(key: str) -> int:
    """The compiled engine splits its layers across up to MAX_GROUP cards (the layer split)."""
    return MAX_GROUP


def print_path(exe, gguf, env=None) -> dict:
    """saguaro-qfn --print-path <gguf>: {"path": compiled|runtime|refused, "row", "reason", "dims"}; a file it
    refuses (exit 1) says so in "path" - and an engine without the flag reads {"path": None, "reason": ...}.
    env: the environment to run it in - the setup passes the build's library folders first on the search path
    (saguaro.py's engine_env): on Windows the engine imports CUDA's DLLs at load, and a console whose PATH lacks
    the toolkit's bin (CUDA installed in the same session) ends it with 0xC0000135 before it prints a line -
    "exit" then carries the code, for the caller's decoder (saguaro.py's win_exit_note)."""
    import subprocess
    try:
        r = subprocess.run([str(exe), "--print-path", str(gguf)], capture_output=True, text=True, timeout=300,
                           env=env)
    except (OSError, subprocess.TimeoutExpired) as e:
        return {"path": None, "reason": f"{exe} --print-path did not run: {e}"}
    line = next((ln for ln in reversed(r.stdout.splitlines()) if ln.strip().startswith("{")), "")
    try:
        got = json.loads(line)
    except ValueError:
        return {"path": None, "reason": f"{exe} --print-path printed no JSON line (exit {r.returncode})",
                "exit": r.returncode}
    if r.returncode != 0:
        got["path"] = "refused"
    return got


def card_rank(g: dict) -> tuple:
    """How good a card is for one-GPU work: more VRAM, then the higher compute capability, then more memory bandwidth
    ("bandwidth_gbs" where the PC check read it)."""
    cc = str(g.get("arch") or "")
    return (float(g.get("vram_gb") or 0), int(cc) if cc.isdigit() else 0, float(g.get("bandwidth_gbs") or 0))


def best_cards(cards: list, n: int = 1) -> list:
    """The n best cards by card_rank (a tie keeps the PC's order)."""
    return sorted(cards, key=card_rank, reverse=True)[:n]


def peer_group(cards: list, numa_of) -> list:
    """The cards a dense split takes: the largest group on one NUMA node (one socket pair: peer copies work there),
    of equal groups the one whose best card ranks highest, its cards best first; every card when no node is known."""
    groups: dict = {}
    for g in cards:
        groups.setdefault(numa_of(g), []).append(g)
    if None in groups and len(groups) == 1:
        return best_cards(cards, len(cards))
    best = max((v for k, v in groups.items() if k is not None),
               key=lambda v: (len(v), card_rank(best_cards(v)[0])))
    return best_cards(best, len(best))


def fit(key: str, quant: str, cards: list, ram_gb: float, backend: str = "cuda", ctx: int | None = None,
        gguf: Path | None = None, vision: bool = False, grow: bool = True) -> dict:
    """Where `key`'s `quant` runs on these cards (VRAM in GB each, up to MAX_GROUP of them, layers split) and RAM:
    {"runs": bool, "where": "vram" | "ram" | "ssd" | None, "why": one plain line, "weights_gib", "per_card_gib"}.
    "vram": everything on the cards; "ram": the experts that do not fit in a pinned RAM tier; "ssd": some read from
    the SSD as they route (slow); None: it cannot run here (the line says why)."""
    m = model(key)
    w = weights_gib(key, quant, gguf)
    out = {"weights_gib": round(w, 1), "per_card_gib": None,
           "expert_room_gib": 0.0}   # (the expert cache's give-way room - paul-kv-giveway-164k step 5: a dense
    #  model has no experts, its cache is empty and there is nothing to give the slot budget)
    if backend == "metal":
        return metal_fit(key, quant, cards, ram_gb, ctx, w, out, vision, grow)
    cards = [float(c) for c in cards][:max_cards(key)]
    if not cards:
        return {**out, "runs": False, "where": None, "why": "no GPU"}
    n = len(cards)
    ctx = ctx or catalog()["default_context"]   # (the quant menu's basis; the setup's context is default_context's)
    dense = w * dense_fraction(key)
    small = min(cards)
    # K/V on the compiled engine (--kv int8): the newest KV_RESIDENT cells of each layer stay on the cards (--kv-
    # resident), a conversation's whole cache pinned in RAM as it fills - a MoE keeps the window's room and gives the
    # experts the rest (default_context sizes the context; a dense model needs the window beside its weights)
    kv = kv_gib(key, min(ctx, KV_RESIDENT))
    need = dense / n + kv / n + ACTIVATIONS_GIB + RESERVE_GIB
    out["per_card_gib"] = round(need, 1)
    name = f"{m['name']} {quant_type(key, quant)}"
    if small < need:
        why = (f"{name} needs about {need:.1f} GB on each of {n} card(s) - "
               + ("all of its weights stay in VRAM (a dense model)" if m["kind"] != "moe" else
                  "its dense weights, the resident K/V and the activations") + f"; the smallest has {small:.0f} GB")
        return {**out, "runs": False, "where": None, "why": why}
    if m["kind"] != "moe":
        return {**out, "runs": True, "where": "vram",
                "why": f"{name}: {w:.1f} GB of weights over {n} card(s), about {need:.1f} GB each"}
    experts = w - dense
    room = sum(c - need for c in cards)
    out["expert_room_gib"] = round(max(0.0, room), 1)   # (the auto-sized cache's room: what the engine's give path
    #  may evict experts for when a conversation's K/V needs the VRAM - paul-kv-giveway-164k step 5.  The engine
    #  makes the cache at load AFTER the card's slot budget, so the setup's slot check prices the room minus the
    #  budget - saguaro.py's qwen4_give_room_mib, as write_config_qfn prices its own.)
    eg = engram_gib(key, quant)
    tier = max(0.0, ram_gb - RAM_SPARE_GB)
    least = min_ram_gib(quant)       # (the 64K floor: the least that runs at all, measured; a longer context asks the menu)
    if ram_gb and ram_gb < least:
        return {**out, "runs": False, "where": None,
                "why": f"{name} needs at least {least:.0f} GB of RAM ({ram_gb:.0f} here)"}
    out["spill_gib"] = round(max(0.0, experts - room), 2)   # (experts computed on the CPU from RAM)
    left = tier - max(0.0, experts - room)             # (RAM left for the n-gram table after the experts)
    table = "" if not eg else (f"; its {eg:.0f} GB n-gram table in RAM" if left >= eg else
                               f"; its {eg:.0f} GB n-gram table read from the SSD on demand")
    out["engram_gib"] = round(eg, 1)
    if room >= experts:
        return {**out, "runs": True, "where": "vram",
                "why": f"{name}: every expert in VRAM ({w:.1f} GB in all){table}"}
    if room + tier >= experts:
        return {**out, "runs": True, "where": "ram",
                "why": f"{name}: {room:.0f} GB of experts in VRAM, {experts - room:.0f} GB "
                       "computed on the CPU from RAM" + table}
    return {**out, "runs": True, "where": "ssd",
            "why": f"{name}: {experts - room - tier:.0f} GB of experts read from the SSD as they route (slow)"}


def metal_kv_gib(key: str, ctx: int) -> float:
    """The Metal fit's K/V for one conversation of `ctx` tokens at q8_0 (K, V and the indexer's key)."""
    g = model(key).get("geometry") or {}
    hkv, hd = int(g.get("num_key_value_heads", 2)), int(g.get("head_dim", 256))
    per = kv_layers(key) * (hkv * 2 * hd + METAL_INDEX_KEY) * METAL_KV_ELT
    return int(ctx) * per / GIB


def metal_compute_gib(ctx: int) -> float:
    """llama.cpp's Metal compute buffer at a step of `ctx` tokens (M2 Max: 517 MiB at 32K, 640 at 128K, 1188 at 256K)."""
    return max(0.52, 0.09 + 0.535 * ctx / 131072)


def metal_steps(ctx: int) -> list:
    """The K/V steps of a context: METAL_GROW_STEP, doubled, ... below `ctx`, then `ctx`."""
    out, c = [], METAL_GROW_STEP
    while c < ctx:
        out.append(c)
        c *= 2
    return out + [int(ctx)]


def metal_spill(w: float, ws: float, ctx: int, key: str, pics: float) -> float:
    """GiB of experts the working set cannot hold at a step of `ctx` tokens (computed on the CPU); with any on the CPU
    one layer's more, the room llama.cpp's op offload takes to run a CPU layer on the GPU for a prompt chunk."""
    over = w + metal_kv_gib(key, ctx) + metal_compute_gib(ctx) + METAL_GROW_MARGIN_GIB + pics - ws
    return 0.0 if over <= 0 else over + w * (1 - dense_fraction(key)) / layers(key)


def metal_first_step(w: float, ws: float, ctx: int, key: str, pics: float) -> int:
    """The step the engine starts at: the largest whose placement is the smallest step's."""
    steps = metal_steps(ctx)
    s0 = metal_spill(w, ws, steps[0], key, pics)
    return max(s for s in steps if abs(metal_spill(w, ws, s, key, pics) - s0) < 0.25)


def metal_fit(key: str, quant: str, cards: list, ram_gb: float, ctx: int | None, w: float, out: dict,
              vision: bool = False, grow: bool = True) -> dict:
    """fit() on a Mac (see METAL_RESERVE_GIB): "vram" - every expert in the Metal working set; "ram" - some computed
    on the CPU; "ssd" - the weights and the n-gram table outgrow the RAM (macOS pages them: slow); None - the dense
    weights and the K/V alone outgrow the working set, or a dense model does not fit whole.  vision: the picture
    reader's METAL_VISION_GIB beside it (the working set and the RAM).  grow (the engine's default): judged at the
    first K/V step, what a conversation starts with (metal_grow_fit); False: the whole context's K/V at load."""
    m = model(key)
    ws = float(cards[0]) if cards else 0.0
    if ram_gb:   # (metal_gpus' 0.85 of the RAM overstates it: a 32 GB M2 Max's recommendedMaxWorkingSetSize is 25.0 GiB)
        ws = min(ws, METAL_SHARE * ram_gb)
    ctx = ctx or QUANT_CONTEXT
    name = f"{m['name']} {quant_type(key, quant)}"
    if grow and m["kind"] == "moe":
        return metal_grow_fit(key, quant, ws, ram_gb, ctx, w, out, vision, name)
    dense = w * dense_fraction(key)
    # (the engine's plan with --no-kv-grow counts the indexer's key at f16: 3.9 GiB at 256K for 3.3 made)
    kv = metal_kv_gib(key, ctx) + kv_layers(key) * METAL_INDEX_KEY * (2 - METAL_KV_ELT) * ctx / GIB
    pics = METAL_VISION_GIB if vision else 0.0
    need = dense + kv + METAL_RESERVE_GIB + pics
    out["per_card_gib"] = round(need, 1)
    if m["kind"] != "moe":
        if ws < w + kv + METAL_RESERVE_GIB:
            return {**out, "runs": False, "where": None,
                    "why": f"{name} needs about {w + kv + METAL_RESERVE_GIB:.0f} GB of the GPU's share of the memory "
                           f"(a dense model, every weight on the GPU); this Mac's is {ws:.0f} GB"}
        return {**out, "runs": True, "where": "vram", "why": f"{name}: {w:.1f} GB of weights on the GPU"}
    if ws < need:
        return {**out, "runs": False, "where": None,
                "why": f"{name} needs about {need:.0f} GB of the GPU's share of the memory for its dense weights, "
                       f"{ctx // 1024}K of K/V and buffers; this Mac's is {ws:.0f} GB (a smaller quant or context)"}
    experts = w - dense
    room = ws - need
    eg = engram_gib(key, quant)
    out["engram_gib"] = round(eg, 1)
    out["spill_gib"] = round(max(0.0, experts - room), 2)
    total = dense + kv + METAL_COMPUTE_GIB + experts + eg * METAL_ENGRAM_HOT + pics
    if ram_gb and total > ram_gb - METAL_RAM_SYSTEM_GIB:
        return {**out, "runs": True, "where": "ssd",
                "why": f"{name}: about {total:.0f} GB of weights and {ctx // 1024}K of K/V for {ram_gb:.0f} GB of memory - "
                       "macOS reads the rest from the SSD as it routes (slow)"}
    if room >= experts:
        return {**out, "runs": True, "where": "vram",
                "why": f"{name}: every expert on the GPU ({w:.1f} GB); its {eg:.0f} GB n-gram table read on demand"}
    return {**out, "runs": True, "where": "ram",
            "why": f"{name}: {room:.0f} of {experts:.0f} GB of experts on the GPU, the rest computed on the CPU; its "
                   f"{eg:.0f} GB n-gram table read on demand"}


# the RAM a full conversation's last step may run over: none (M2 Max 32 GB, UD-Q4_K_XL: the 256K step, 0.1 GiB over by
# this count, read a 200K prompt at 202 tok/s and wrote 20 tok/s, swapping hard; the 128K step read 110K at 475, wrote 32)
METAL_GROW_TAIL_GIB = 0.0
# offered, not hidden: what a context that outgrows the RAM does (M2 Max 32 GB, UD-Q4_K_XL at 256K, measured)
METAL_SWAP_NOTE = "past ~110K it swaps and slows a lot (200K: ~20 tok/s writing)"


def metal_grow_fit(key: str, quant: str, ws: float, ram_gb: float, ctx: int, w: float, out: dict, vision: bool,
                   name: str) -> dict:
    """metal_fit with growing K/V: "where" at the first step (every conversation starts there); "full_spill_gib" the
    experts on the CPU at the last step, "tail_gib" the RAM that step runs over (0: none), "first_ctx" the first step."""
    pics = METAL_VISION_GIB if vision else 0.0
    # the file's MTP block (blk.40, about a layer's experts) loads only to draft, which needs every step all on the GPU
    if model(key).get("drafting"):
        w -= w * (1 - dense_fraction(key)) / layers(key)
    dense = w * dense_fraction(key)
    experts = w - dense
    first = metal_first_step(w, ws, ctx, key, pics)
    last = dense + metal_kv_gib(key, ctx) + metal_compute_gib(ctx) + METAL_GROW_MARGIN_GIB + pics
    out["per_card_gib"] = round(dense + metal_kv_gib(key, first) + metal_compute_gib(first) + METAL_GROW_MARGIN_GIB + pics, 1)
    if ws < last:
        return {**out, "runs": False, "where": None,
                "why": f"{name} needs about {last:.0f} GB of the GPU's share of the memory for its dense weights, "
                       f"{ctx // 1024}K of K/V and buffers; this Mac's is {ws:.0f} GB (a smaller quant or context)"}
    eg = engram_gib(key, quant)
    spill, full = (min(experts, metal_spill(w, ws, c, key, pics)) for c in (first, ctx))
    ram_at = lambda c: w + metal_kv_gib(key, c) + METAL_COMPUTE_GIB + eg * METAL_ENGRAM_HOT + pics
    room = (ram_gb - METAL_RAM_SYSTEM_GIB) if ram_gb else float("inf")
    tail = max(0.0, ram_at(ctx) - room)
    out.update({"engram_gib": round(eg, 1), "spill_gib": round(spill, 2), "full_spill_gib": round(full, 2),
                "first_ctx": first, "tail_gib": round(tail, 2)})
    if ram_at(first) > room:
        return {**out, "runs": True, "where": "ssd",
                "why": f"{name}: about {ram_at(first):.0f} GB of weights and K/V for {ram_gb:.0f} GB of memory - "
                       "macOS reads the rest from the SSD as it routes (slow)"}
    start = (f"every expert on the GPU ({w:.1f} GB)" if spill == 0 else
             f"{experts - spill:.0f} of {experts:.0f} GB of experts on the GPU, the rest computed on the CPU")
    later = ""
    if ctx > first:
        later = f" up to {first // 1024}K tokens of a conversation; the K/V grows with it"
        if full > spill:
            later += f", moving up to {full - spill:.0f} GB of experts to the CPU by {ctx // 1024}K"
        if tail > 0:   # (a step's K/V is made whole: past the last step the RAM holds, macOS pages)
            past = max([s for s in metal_steps(ctx) if ram_at(s) <= room] or [first])
            out["pages_past"] = past
            later += f" (past {past // 1024}K macOS pages and swaps: much slower)"
    return {**out, "runs": True, "where": "vram" if spill == 0 else "ram",
            "why": f"{name}: {start}{later}; its {eg:.0f} GB n-gram table read on demand"}


def metal_context(key: str, quant: str, ws_gb: float, ram_gb: float, vision: bool = False, grow: bool = True) -> int:
    """The Mac's default context: the largest of METAL_CONTEXTS at which the quant still runs off the SSD and keeps
    at least half of its experts on the GPU (a longer context's K/V takes their room), else the smallest.  Growing K/V:
    judged at the last step (a full conversation), its RAM over by at most METAL_GROW_TAIL_GIB."""
    w = weights_gib(key, quant)
    experts = w * (1 - dense_fraction(key))
    for c in METAL_CONTEXTS:
        f = fit(key, quant, [ws_gb], ram_gb, "metal", ctx=c, vision=vision, grow=grow)
        if not (f["runs"] and f["where"] != "ssd"):
            continue
        if grow and "full_spill_gib" in f:
            if f["full_spill_gib"] <= experts / 2 and f["tail_gib"] <= METAL_GROW_TAIL_GIB:
                return c
        elif f.get("spill_gib", 0.0) <= experts / 2:
            return c
    return METAL_CONTEXTS[-1]


def layers(key: str) -> int:
    return int((model(key).get("geometry") or {}).get("num_hidden_layers", QF.LAYERS))


HEAD_LAYERS = 4.5                                     # (the Q6_K head's decode time in layers, a T4 nsys profile)
HEAD_MEASURED = ("35b-a3b",)                          # (the models it was measured on)


def layer_split(key: str, cards: list) -> str | None:
    """The config's "layer_split" (the first layer of each later card) over this model's layers, in proportion to
    each card's VRAM; None for one card."""
    n, total = len(cards), layers(key)
    if n <= 1:
        return None
    vram = [float(g.get("vram_gb") or 0) for g in cards]
    if any(v <= 0 for v in vram):
        vram = [1.0] * n
    # a MoE's output head (248320 rows, Q6_K) runs on the last card: about HEAD_LAYERS layers of decode work there, so
    # the earlier cards take that much more (4 T4: 11,22,33 - 8 chats +12 %, 4 chats +14 % over 10,20,30)
    head = HEAD_LAYERS if key in HEAD_MEASURED else 0.0
    out, cum = [], 0.0
    for i, v in enumerate(vram[:-1]):
        cum += v
        b = round((total + head) * cum / sum(vram))
        # (the first later card starts at layer 2 or later: the engine keeps layers 0-1, the PLE layer, on the first)
        out.append(min(max(b, (out[-1] if out else 1) + 1), total - (n - 1 - i)))
    return ",".join(str(b) for b in out)


QUANT_CONTEXT = 262144                                # (the context a quant default is judged at)
RAM_HEADROOM_GIB = 8.0                                # (RAM left beside the CPU-side experts and the n-gram table)


def ram_holds(key: str, quant: str, cards: list, ram_gb: float, backend: str = "cuda") -> bool:
    """The quant runs here with its CPU-side experts, a full conversation's pinned K/V and its n-gram table in RAM
    and RAM_HEADROOM_GIB to spare - at the context it would default to (the resident K/V window the cards keep leaves
    those experts to RAM)."""
    # (judged at the default context up to 256K: past it the context menu takes what RAM is left, the quant comes first)
    ctx = min(QUANT_CONTEXT, default_context(key, cards, quant=quant, ram_gb=ram_gb))
    f = fit(key, quant, cards, ram_gb, backend, ctx=ctx)
    # (a full conversation's int8 K/V, pinned: kv_pinned_gib - the newest KV_RESIDENT cells sit on the cards too)
    return f["runs"] and ram_gb >= f.get("spill_gib", 0.0) + engram_gib(key, quant) + RAM_HEADROOM_GIB \
        + kv_pinned_gib(key, ctx)


def ladder_default(key: str, cards: list, ram_gb: float, backend: str = "cuda") -> str:
    """The default of a model with a quant ladder: its default (UD-Q4_K_XL) wherever RAM holds what the card does not
    - one T4 with 70 % of the experts in pinned RAM writes 43.6 tok/s, the CPU pool keeps this 3B-active MoE fast -
    else the largest row RAM + VRAM hold, else the largest whole on the card, else the smallest that runs at all."""
    d = model(key)["default_quant"]
    if backend == "metal":   # (the largest up to the default that runs off the SSD, else the smallest that runs)
        rows = sorted((q for q in offered(key) if quant_bytes(key, q) <= quant_bytes(key, d)),
                      key=lambda q: quant_bytes(key, q), reverse=True)
        # (judged with the whole context's K/V: the quant must serve a full conversation, growing K/V or not)
        fits = [(q, fit(key, q, cards, ram_gb, backend, grow=False)) for q in rows]
        good = [q for q, f in fits if f["runs"] and f["where"] != "ssd"]
        runs = [q for q, f in fits if f["runs"]]
        return good[0] if good else runs[-1] if runs else d
    if ram_holds(key, d, cards, ram_gb, backend):
        return d
    rows = sorted(offered(key), key=lambda q: quant_bytes(key, q), reverse=True)
    floor0 = quant_bytes(key, QUALITY_FLOOR_QUANT)
    for q in rows:
        if quant_bytes(key, q) >= floor0 - 1 and ram_holds(key, q, cards, ram_gb, backend):
            return q
    # QUALITY FLOOR (Ken 12-06: the super low quants answer noticeably worse whatever their tok/s): of the rows from
    # UD-IQ3_XXS up to the default whose SSD share is at most SSD_CACHE_RATIO times the page cache the PC can spare
    # (RAM - the engine's 64K floor - the OS allowance), the one serving the MOST context - smallest row first, because a
    # quant that must spill to SSD leaves less context the larger it is (PLAN-t40-support-141 item 11b: a 6 GB card's
    # UD-Q4_K_XL served 32K where UD-IQ3_XXS served 262K, so the larger quant was the worse offer, and an 8 GB card one
    # step up got the smaller quant at 16x the context); else UD-IQ3_XXS itself if it runs at all.  The IQ2 rows come
    # only where IQ3_XXS cannot run, UD-IQ1_M last (quality_note says so).
    top = quant_bytes(key, d)
    floor = quant_bytes(key, QUALITY_FLOOR_QUANT)
    good = [q for q in rows if floor <= quant_bytes(key, q) <= top]
    spare = max(0.0, ram_gb - engine_floor_gib(d) - OS_ALLOWANCE_GIB)
    for q in reversed(good):
        f = fit(key, q, cards, ram_gb, backend)
        if f["runs"] and f.get("spill_gib", 0.0) <= SSD_CACHE_RATIO * spare:
            ctx = default_context(key, cards, quant=q, ram_gb=ram_gb)
            # (a larger row whole on the cards at the same context: nothing spills, so the better answers win)
            return next((b for b in good if fit(key, b, cards, ram_gb, backend)["where"] == "vram"
                         and default_context(key, cards, quant=b, ram_gb=ram_gb) >= ctx), q)
    for q in reversed(good):
        if fit(key, q, cards, ram_gb, backend)["runs"]:
            return q
    for q in rows:                                     # (IQ3_XXS cannot run: the IQ2 rows, then UD-IQ1_M last)
        if quant_bytes(key, q) < floor0 - 1 and ram_holds(key, q, cards, ram_gb, backend):
            return q
    whole = [q for q in rows if fit(key, q, cards, ram_gb, backend)["where"] == "vram"]   # (all of it on the card)
    if whole:
        return whole[0]
    runs = [q for q in rows if fit(key, q, cards, ram_gb, backend)["runs"]]
    return runs[-1] if runs else d


def quality_note(key: str, quant: str) -> str:
    """The quant menu's plain words on the speed / quality trade (the sizes under UD-IQ3_XXS answer noticeably worse)."""
    b = quant_bytes(key, quant)
    if b < quant_bytes(key, QUALITY_FLOOR_QUANT) - 1:
        return "fastest, weakest answers" if b < 12 * GIB else "faster, weaker answers"
    return ""


def best_quant(key: str, cards: list, ram_gb: float, backend: str = "cuda") -> str | None:
    """The quant the setup recommends: the largest offered one up to the model's default that runs without the
    SSD (the default itself where it does - a larger one only by choice), else the smallest that runs, else None.
    A model with a quant ladder: ladder_default."""
    if model(key).get("ladder"):
        return ladder_default(key, cards, ram_gb, backend)
    top = quant_bytes(key, model(key)["default_quant"])
    qs = sorted((q for q in offered(key) if quant_bytes(key, q) <= top), key=lambda q: quant_bytes(key, q),
                reverse=True)
    fits = [(q, fit(key, q, cards, ram_gb, backend)) for q in qs]
    good = [q for q, f in fits if f["runs"] and f["where"] != "ssd"]
    if good:
        return good[0]
    runs = [q for q, f in fits if f["runs"]]
    return runs[-1] if runs else None


def table() -> str:
    """The docs' table: each model's offered quants on each machine of HARDWARE (a published quant's size: its
    model file + its n-gram table, GB)."""
    mark = {"vram": "VRAM", "ram": "VRAM + RAM", "ssd": "slow (SSD)", None: "-"}
    cols = list(HARDWARE)
    rows = ["| | " + " | ".join(cols) + " |", "| :-- |" + " :-: |" * len(cols)]
    for key, m in models().items():
        for q in offered(key):
            cells = []
            for h in cols:
                hw = HARDWARE[h]
                cards = hw["cards"][:hw.get("peer", MAX_GROUP)] if m["kind"] != "moe" else hw["cards"]
                f = fit(key, q, cards, hw["ram"], hw["backend"])
                cells.append(mark[f["where"]] if f["runs"] else ("no engine" if hw["backend"] == "metal" else "-"))
            eg = engram_gib(key, q) * GIB / 1e9
            size = (f"{weights_gib(key, q) * GIB / 1e9:.1f} + {eg:.1f} GB" if eg else
                    f"~{weights_gib(key, q):.0f} GB")
            rows.append(f"| {m['name']} {m['quants'][q]['type']} ({size}) | "
                        + " | ".join(cells) + " |")
    return "\n".join(rows)


if __name__ == "__main__":
    import sys
    if "--table" in sys.argv:
        print(table())
    else:
        for k, m in models().items():
            print(k, m["name"], "released" if k in released() else "not released",
                  {q: round(weights_gib(k, q), 1) for q in m["quants"]})

def default_parallel(where: str | None, ram_gb: float, dense: bool) -> int:
    """Conversations at once when the setup is not told (--parallel / an earlier config): a dense split runs one; a MoE
    with every expert in VRAM batches well (pipelined lanes on a split: 4 T4s 1 -> 8 chats ~58 -> ~252 tok/s together),
    each conversation's K/V living pinned in RAM (~10 KB a position, ~2.6 GB at 256K) - 8 with 192 GB of RAM or more,
    4 with 64 GB, else 2; experts partly outside VRAM gain little from more conversations (the 12-03 single-card
    survey): 2."""
    if dense:
        return 1
    if where != "vram":
        return 2
    return 8 if ram_gb >= 192 else 4 if ram_gb >= 64 else 2
