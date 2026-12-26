"""tools/config_values.py - where a run config keeps its context, answers at once, cards and model files, read and
written in one place (saguaro.py, serve/, tools/).

The model host's configs (saguaro-model: Muse Glimmer, NemoChonk) have keys of their own and no "args": "max_context",
"parallel", "pack", "mtp_pack", and "devices" beside "gpu".  "gpu" has the machine's card numbers, "devices" the
engine's: it sees only the "gpu" cards, numbered from 0.  saguaro-qfn keeps "parallel" as a key and the rest in "args";
the other engines keep all of it in "args"."""
from __future__ import annotations

import re
from pathlib import Path

import maya_quants
from maya_quants import is_model_host


# ---- one engine's argument list
def flag(args: list, name: str, default=None):
    """The value after `name` in the arguments, else `default`."""
    args = [str(a) for a in args]
    return args[args.index(name) + 1] if name in args[:-1] else default


def set_flag(args: list, name: str, value) -> list:
    """The arguments with `name value` (replaced where it was, else added at the end)."""
    out = [str(a) for a in args]
    if name in out[:-1]:
        out[out.index(name) + 1] = str(value)
    else:
        out += [name, str(value)]
    return out


def _int(v, default=None):
    try:
        return int(str(v).strip())
    except (TypeError, ValueError):
        return default


def qfn_yarn_follow(args: list) -> list:
    """The QFN args with --rope-scale kept in step with --max-context: past the config's own --yarn-orig-ctx
    the elastic YaRN extension reaches max / orig, so a context of 1M needs --rope-scale 4 (512K: 2,
    384K: 1.5; the engine parses the factor as a double, so it is written as computed, never rounded).  At or
    below it, and on a config without the YaRN pair, the args come back as they are (inside the trained
    context the elastic engine never reads the YaRN table, so the written factor stays).  Every writer of a QFN
    context goes through it (set_context); the driver rewriting its spawn command (serve/qfn_engine.py's
    set_context) matches it - gate on the config's own orig and compute with the same number: a constant gate could
    hand a hand-edited config a factor under 1, which the engine refuses."""
    yctx, yorig = _int(flag(args, "--max-context"), 0), _int(flag(args, "--yarn-orig-ctx"), 0)
    if yorig > 0 and yctx > yorig and flag(args, "--rope-scaling") == "yarn":
        return set_flag(args, "--rope-scale", "%g" % (yctx / yorig))
    return args


# ---- the context
def context_of(cfg: dict, default=None):
    """The context the config asks for (int), else `default`."""
    n = None
    if not is_model_host(cfg):
        args = cfg.get("args") or []
        n = _int(flag(args, "--max-context"))
        if n is None and maya_quants.family_of(cfg) in ("ik2", "ling"):    # (their other name for it)
            n = _int(flag(args, "--ctx"))
    if n is None:
        n = _int(cfg.get("max_context"))
    return default if n is None else n


def set_context(cfg: dict, n: int) -> None:
    """`cfg` changed in place to a context of n tokens."""
    n = int(n)
    if is_model_host(cfg):
        cfg["max_context"] = n
        cfg.pop("args", None)      # (up to 1.4.2 the page wrote one here, which the host never read)
        return
    args = [str(a) for a in cfg.get("args") or []]
    name = "--ctx" if maya_quants.family_of(cfg) in ("ik2", "ling") and "--ctx" in args[:-1] \
        and "--max-context" not in args[:-1] else "--max-context"
    cfg["args"] = qfn_yarn_follow(set_flag(args, name, n))


# ---- the answers at once
def parallel_is_key(cfg: dict) -> bool:
    """Whether the answers at once are the config's own "parallel" key (saguaro-qfn, the model host), not a flag."""
    return is_model_host(cfg) or maya_quants.family_of(cfg) == "qfn"


def parallel_of(cfg: dict, default: int = 1) -> int:
    n = None if parallel_is_key(cfg) else _int(flag(cfg.get("args") or [], "--parallel"))
    if n is None:
        p = cfg.get("parallel")
        n = None if isinstance(p, bool) else _int(p)
    return n if n is not None and n > 0 else default


def set_parallel(cfg: dict, n: int) -> None:
    if parallel_is_key(cfg):
        cfg["parallel"] = int(n)
    else:
        cfg["args"] = set_flag(cfg.get("args") or [], "--parallel", int(n))


# ---- the cards
def _numbers(v) -> list:
    items = v if isinstance(v, (list, tuple)) else str(v).split(",")
    return [int(str(x).strip()) for x in items if str(x).strip() != ""]


def gpu_list(cfg: dict) -> list[int]:
    """The config's "gpu": one card (2), or several ([0, 2] or "0,2"), numbered as nvidia-smi numbers them; [] when it
    names none."""
    g = cfg.get("gpu")
    return [] if g is None or g == "" else _numbers(g)


def seen_devices(cfg: dict):
    """The model host's "devices" as the engine numbers them (None: every card it sees).  1.4.1's setup wrote the
    machine's numbers there too ("gpu": [1], "devices": [1]): a card the engine cannot have, and all of them in "gpu"."""
    devs = cfg.get("devices")
    if devs is None or devs == "":
        return None
    try:
        devs, gpu = _numbers(devs), gpu_list(cfg)
    except (TypeError, ValueError):
        return devs                                    # (the engine names what it cannot read)
    if gpu and devs and max(devs) >= len(gpu) and all(d in gpu for d in devs):
        return [gpu.index(d) for d in devs]
    return devs


def set_gpus(cfg: dict, gpus) -> list:
    """`cfg` changed in place to run on `gpus` (as "gpu" takes them).  A model host config's "devices" follow, and
    "numa" and "p2p" while they are known for every card.  Returns the keys that had to go."""
    if not is_model_host(cfg):
        cfg["gpu"] = gpus
        return []
    old, now, devs = gpu_list(cfg), _numbers(gpus), seen_devices(cfg)
    cfg["gpu"] = now
    if now == old:
        return []
    if devs is None:
        devs = list(range(len(old)))
    else:
        cfg["devices"] = list(range(len(now)))
    cards = [old[d] if d < len(old) else None for d in devs] if old else devs
    gone = []
    numa = cfg.get("numa")
    if numa is not None:
        node = dict(zip(cards, numa)) if isinstance(numa, list) else {}
        if all(g in node for g in now):
            cfg["numa"] = [node[g] for g in now]
        else:
            gone.append("numa")
    if cfg.get("p2p"):                                 # (pairs of the engine's numbers; [] says none, for any cards)
        real = old or list(range(max(devs, default=-1) + 1))
        if all(g in real for g in now):
            cfg["p2p"] = [[now.index(real[a]), now.index(real[b])] for a, b in cfg["p2p"]
                          if max(a, b) < len(real) and real[a] in now and real[b] in now]
        else:
            gone.append("p2p")
    if cfg.get("copies") and len(now) != len(cards):   # (groups of places: they fit any cards of the same count)
        gone.append("copies")
    for k in gone:
        cfg.pop(k)
    return gone


# ---- the model host's files
SHARD = re.compile(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$", re.I)


def host_pack(cfg: dict) -> Path | None:
    return Path(str(cfg["pack"])) if is_model_host(cfg) and cfg.get("pack") else None


def host_files(cfg: dict) -> list:
    """Every model file a model host config runs from: the pack with all of its shards, the drafter, the mmproj."""
    pack = host_pack(cfg)
    if pack is None:
        return []
    m = SHARD.match(pack.name)
    out = [pack.with_name(f"{m[1]}-{i:05d}-of-{m[3]}.gguf") for i in range(1, int(m[3]) + 1)] if m else [pack]
    return out + [Path(str(cfg[k])) for k in ("mtp_pack", "mmproj") if cfg.get(k)]


def host_missing(cfg: dict) -> str | None:
    """What keeps a model host config from starting; None: nothing."""
    if not cfg.get("exe") or host_pack(cfg) is None:
        return "its engine or model file is not set"
    for f in host_files(cfg):
        if not f.is_file():
            return f"its model file is not on this PC ({f})"
    tok = cfg.get("tokenizer")
    if tok not in (None, "gguf", "bytes") and not (Path(str(tok)) / "vocab.json").is_file():
        return f"its tokenizer folder is not on this PC ({tok})"
    return None
