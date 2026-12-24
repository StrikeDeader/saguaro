"""families/ - one descriptor per model family (PLAN-p11-family-descriptors, PLAN-migration P11 item 2).

A family's setup facts live in its descriptor file - name, engine binary, quants and their files, vision
companion, drafter, default context/parallel rules, supported backends - and saguaro.py / setup.py read them
from here instead of carrying per-family branches of their own.  A new family is a new descriptor file
(families/<family>.py, registered in ORDER below) documented in docs/SETUP.md.

The engine's `--plan --json` (p3-plan-at-load; the setup's fit check reads it - saguaro.py setup_plan_check) is
the family's planner exactly when ENGINE["planner"] says so; the rest answer with their descriptor's rules
until their engine's planner lands (P7).
"""
from __future__ import annotations

# The model question's order (the setup's model rows show the families in it).  A new family adds its file and
# one line here; tools/test_family_descriptors.py fails on a file not registered or a registration without a file.
ORDER = ("glm", "deepseek", "minimax", "qfn", "qwen4", "hy4", "ling", "ik2", "ernie", "nemochonk", "glimmer")

# The bl26 table's order (CC_FLOORS / pascal_alternatives): the families whose floor is a plain number the
# alternatives sentence lists, in the sentence's own order.  MiniMax's and Hy4's engines have no Pascal kernels
# and Ling/ERNIE ride other engines' gates, so they are not in it (saguaro.py CC_FLOORS' comment).
CC_FLOOR_ORDER = ("glm", "deepseek", "qfn", "qwen4", "ik2", "ling")

# Every descriptor file defines these (None where the family has none: MIN_CC absent from the bl26 table,
# CONTEXTS from the family's catalog at run time, ...).  A new descriptor that misses one fails to load.
_REQUIRED = ("FAMILY", "NAME", "SHOWN", "IDS", "ENGINE", "QUANTS", "VISION", "DRAFTER", "CONTEXTS",
             "DEFAULT_CONTEXT", "PARALLEL", "BACKENDS", "MIN_CC")

_ENGINE_KEYS = ("target", "exe", "planner")
_PARALLEL_KEYS = ("supported", "max", "why")


def _check(mod, family: str) -> None:
    for key in _REQUIRED:
        if not hasattr(mod, key):
            raise AttributeError(f"families/{family}.py misses {key}")
    for key in _ENGINE_KEYS:
        if key not in mod.ENGINE:
            raise KeyError(f"families/{family}.py ENGINE misses {key}")
    for key in _PARALLEL_KEYS:
        if key not in mod.PARALLEL:
            raise KeyError(f"families/{family}.py PARALLEL misses {key}")
    if mod.FAMILY != family:
        raise ValueError(f"families/{family}.py names itself {mod.FAMILY!r}")
    if not isinstance(mod.BACKENDS, tuple) or not mod.BACKENDS:
        raise ValueError(f"families/{family}.py BACKENDS must be a non-empty tuple")


DESCRIPTORS: dict = {}
for _family in ORDER:
    _mod = __import__(f"families.{_family}", fromlist=[_family])
    _check(_mod, _family)
    DESCRIPTORS[_family] = _mod

FAMILIES: tuple = ORDER


def describe(family: str):
    """The family's descriptor module (KeyError on a name no descriptor file carries)."""
    return DESCRIPTORS[family]


def shown() -> dict:
    """{family: the model's shown name} in the model question's order (saguaro.py FAMILY_SHOWN)."""
    return {f: DESCRIPTORS[f].SHOWN for f in FAMILIES}


def ids_map() -> dict:
    """{--model id: family} for every id the descriptors name (saguaro.py choose_family's map; a name the
    map does not carry is GLM's, the model question's default)."""
    return {model_id: f for f in FAMILIES for model_id in DESCRIPTORS[f].IDS}


def engine_target(family: str) -> str:
    """The build target of a model family's engine; "maya" for a name no descriptor carries (as family_target's
    own .get default always did)."""
    mod = DESCRIPTORS.get(family)
    return mod.ENGINE["target"] if mod is not None else "maya"


def engine_exe(family: str) -> str:
    """The engine binary's stem (saguaro-<family>; the build folder resolves it - saguaro.py exe_for_target)."""
    return DESCRIPTORS[family].ENGINE["exe"]


def planner(family: str) -> bool:
    """Whether the family's engine answers `--plan --json` (p3-plan-at-load): the setup's fit check asks it
    (saguaro.py setup_plan_check) and --update's CTX-8 check reads it."""
    return DESCRIPTORS[family].ENGINE["planner"]


def planner_families() -> tuple:
    return tuple(f for f in FAMILIES if DESCRIPTORS[f].ENGINE["planner"])


def supports_backend(family: str, backend: str) -> bool:
    """Whether the family's engine exists for a backend (cuda / hip / metal)."""
    return backend in DESCRIPTORS[family].BACKENDS


def backend_families(backend: str) -> tuple:
    return tuple(f for f in FAMILIES if supports_backend(f, backend))


def cc_floors() -> tuple:
    """The bl26 table: ((family, the engine's compute-capability floor), ...) in CC_FLOOR_ORDER's order, for
    every family the table names (a family whose MIN_CC is None is not in it)."""
    rows = []
    for family in CC_FLOOR_ORDER:
        floor = DESCRIPTORS[family].MIN_CC
        if floor is not None:
            rows.append((family, floor))
    return tuple(rows)


def min_cc(family: str) -> int | None:
    """The engine's compute-capability floor, or None where the family gates dynamically (its own env switch)."""
    return DESCRIPTORS[family].MIN_CC


def contexts(family: str):
    """The contexts the setup's menu offers, or None where the family's menu comes from its catalog at run
    time (Qwen4's) or its fit planner (Hy4's, Inkling's, Ling's - until their engines plan)."""
    return DESCRIPTORS[family].CONTEXTS


def default_context(family: str):
    return DESCRIPTORS[family].DEFAULT_CONTEXT


def parallel_families() -> tuple:
    """The families whose engine answers several requests at once (--parallel), in the model question's order."""
    return tuple(f for f in FAMILIES if DESCRIPTORS[f].PARALLEL["supported"])


def parallel_engine_max() -> dict:
    """{family: (the engine's own cap, why)} for the families that have one (Ling's cap is the card's memory,
    not a number, so it carries none)."""
    out = {}
    for f in FAMILIES:
        p = DESCRIPTORS[f].PARALLEL
        if p["supported"] and p["max"] is not None:
            out[f] = (p["max"], p["why"])
    return out