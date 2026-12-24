"""tools/ram_budget.py - "How much RAM can Saguaro use?": the setup's one RAM question, shared by every engine.

A machine whose RAM is small next to the model (a laptop beside an IDE and a browser) is asked how much of it the model
may hold; the rest stays with the other apps and the engine reads what does not fit from the SSD. A big-RAM box is not
asked: it runs as a dedicated one, as before. Picking less than the most IS the shared mode (the engine gives memory
back under pressure). Each engine's setup maps the answer to its own knob (Qwen4 on a Mac: the streamed arena; QFN on
CUDA: --resident-budget-gib); this module is only the question's rule and words.
"""
from __future__ import annotations

ASK_RAM_MAX_GIB = 64          # (a machine of this much RAM or less is asked whatever the model)
ASK_TIER_SHARE = 0.5          # (a bigger one is asked when the model's RAM part would take more than this share)
SHARED_SHARE = 0.4            # (the recommendation: about this share of the RAM, at least what the model needs)
STEPS_GIB = (4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256)


def asked(ram_gib: float, tier_gib: float) -> bool:
    """Whether the setup asks: RAM of ASK_RAM_MAX_GIB or less, or the model's RAM part (tier_gib: what it would hold
    in RAM run as a dedicated box) more than ASK_TIER_SHARE of the RAM. Never when nothing is in RAM (tier 0)."""
    return tier_gib > 0 and (ram_gib <= ASK_RAM_MAX_GIB or tier_gib > ASK_TIER_SHARE * ram_gib)


def choices(ram_gib: float, floor_gib: float, top_gib: float, extra: float = 0.0, bare: float = 0.0) -> list:
    """The menu's amounts (GiB, rising): STEPS_GIB between floor_gib (the least the model runs with) and top_gib (the
    most that helps it: all it would hold as a dedicated box), then top_gib itself. Never more than the RAM."""
    top = min(float(top_gib), float(ram_gib))
    floor = min(float(floor_gib), top)
    out = [float(s) for s in STEPS_GIB if floor <= s < top - 1.5]   # (none within 1.5 GB of the top: it stands for them)
    if not out or out[0] - floor > 0.5:
        out.insert(0, floor)
    out = out + [top] if top - out[-1] > 0.5 else out
    if extra and floor < extra < top - 0.5 and all(abs(extra - c) > 0.5 for c in out):   # (a line that must be there)
        out = sorted(out + [float(extra)])
    if bare and 0 < bare < out[0] - 0.5:   # (the least the model runs in at all: every expert read from the disk)
        out.insert(0, float(bare))
    return out


def recommended(ram_gib: float, floor_gib: float, top_gib: float, min_rec: float = 0.0, bare: float = 0.0) -> float:
    """The amount Enter takes: the menu's largest at or under SHARED_SHARE of the RAM (its smallest where none is).
    min_rec: amounts under it are on the menu by choice, never the recommendation."""
    cs = choices(ram_gib, floor_gib, top_gib, min_rec, bare)
    ok = [c for c in cs if c >= min_rec - 0.05] or cs
    fit = [c for c in ok if c <= SHARED_SHARE * ram_gib + 0.5]
    return fit[-1] if fit else ok[0]


def shown(gib: float) -> str:
    """An amount as the menu says it: '16 GB', '7.5 GB'."""
    return f"{gib:.0f} GB" if abs(gib - round(gib)) < 0.05 else f"{gib:.1f} GB"


def label(gib: float, speed: str, rec: bool, top: bool, least: bool) -> str:
    """A menu line: the amount, what it means for speed (speed: the engine's words, e.g. 'about 40 tokens/s, the rest
    read from the SSD'), and the plain-words note of the first / recommended / last line."""
    note = "fastest, little left for other apps" if top else "leaves the most for your other apps" if least else ""
    if rec:
        note = "recommended" + (f"; {note}" if note else "")
    return f"{shown(gib)} - {speed}" + (f" ({note})" if note else "")


# ------------------------------------------------------------------ the menu kept in the config (the web page's Settings)
# The setup writes the question's menu and a recipe into the config (installer["ram_budget_menu"]): the page shows the
# same lines and applies a pick with the recipe, at the model's next load. The recipe, one of:
#   {"kind": "metal_arena", "held": GiB}   Qwen4 on a Mac: below the top the experts stream, the arena = the pick less
#                                          `held` (SAGUARO_METAL_STREAM=1, SAGUARO_METAL_ARENA_GB in GB); the top
#                                          resident ("resident_top") or the largest arena; "learn": False keeps
#                                          the expert profile as it is (Flash-Next: its shipped one)
#   {"kind": "arg", "flag": F, "held": GiB}   an engine argument F = the pick less `held` (dropped at the top, or
#                                             set to "top" where the recipe gives one: QFN's dedicated tier);
#                                             "gb": True writes it in GB (GLM on a Mac: --expert-gb)
#   {"kind": "env", "name": N, "held": GiB}   an environment variable N = the pick less `held` (dropped at the top);
#                                             "gb": True writes it in GB (DeepSeek: SAGUARO_DS4_COPY_GB)
def menu(ram_gib: float, floor_gib: float, top_gib: float, speed_of, recipe: dict, resident_top: bool = False,
         min_rec: float = 0.0, bare: float = 0.0) -> dict:
    """What installer["ram_budget_menu"] keeps: the amounts, their lines (as the setup showed them), the recommended
    one, the top (all of it) and the recipe."""
    cs = choices(ram_gib, floor_gib, top_gib, min_rec, bare)
    rec = recommended(ram_gib, floor_gib, top_gib, min_rec, bare)
    return {"choices": cs, "labels": [label(c, speed_of(c), c == rec, i == len(cs) - 1, i == 0) for i, c in enumerate(cs)],
            "recommended": rec, "top": cs[-1], "ram_gib": round(float(ram_gib), 1), "recipe": dict(recipe),
            "resident_top": bool(resident_top), "bare": float(bare)}


def apply_to(cfg: dict, gib: float) -> dict:
    """`cfg` (changed in place, and returned) set to `gib` of RAM by its menu's recipe; installer["ram_budget_gib"]
    kept below the top, dropped at it. A ValueError: no menu, or an amount it does not offer."""
    inst = cfg.setdefault("installer", {})
    m = inst.get("ram_budget_menu")
    if not m:
        raise ValueError("RAM for Saguaro: this model's setup did not offer a choice here")
    pick = min(m["choices"], key=lambda c: abs(c - float(gib)))
    if abs(pick - float(gib)) > 0.05:
        raise ValueError(f"RAM for Saguaro: one of {', '.join(shown(c) for c in m['choices'])}")
    top = abs(pick - m["top"]) < 0.05
    r = m["recipe"]
    held = float(r.get("held", 0))
    env = cfg.setdefault("env", {})
    args = [str(a) for a in cfg.get("args") or []]
    if r["kind"] == "metal_arena":
        if top and m.get("resident_top"):
            env["SAGUARO_METAL_STREAM"] = "0"
            for k in ("SAGUARO_METAL_ARENA_GB", "SAGUARO_METAL_EXPERT_PROFILE_SAVE"):
                env.pop(k, None)
        else:   # (streamed: the arena learns this Mac's routing into the config's expert profile, as the setup writes it)
            env["SAGUARO_METAL_STREAM"] = "1"
            env["SAGUARO_METAL_ARENA_GB"] = f"{(pick - held) * 2 ** 30 / 1e9:.1f}"
            if r.get("learn", True) and "--expert-profile" in args[:-1]:
                env["SAGUARO_METAL_EXPERT_PROFILE_SAVE"] = args[args.index("--expert-profile") + 1]
    elif r["kind"] == "arg":
        f = r["flag"]
        while f in args[:-1]:
            i = args.index(f)
            del args[i:i + 2]
        if not top and m.get("bare") and pick <= float(m["bare"]) + 0.05:
            args += [f, "0.01"]    # (the bare minimum: no expert kept in RAM, all read from the disk)
        elif not top:
            args += [f, f"{(pick - held) * 2 ** 30 / 1e9:.1f}" if r.get("gb") else f"{pick - held:g}"]
        elif r.get("top") is not None:
            args += [f, str(r["top"])]
        cfg["args"] = args
    elif r["kind"] == "env":
        if top:
            env.pop(r["name"], None)
        else:
            env[r["name"]] = f"{(pick - held) * 2 ** 30 / 1e9:.1f}" if r.get("gb") else f"{pick - held:g}"
    else:
        raise ValueError(f"RAM for Saguaro: an unknown recipe {r['kind']!r}")
    if top:
        inst.pop("ram_budget_gib", None)
    else:
        inst["ram_budget_gib"] = pick
    return cfg
