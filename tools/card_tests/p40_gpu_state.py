#!/usr/bin/env python3
"""tools/card_tests/p40_gpu_state.py - the card's own state around a p40_sweep run, and the clock-state signature
that sweep matches a pair's two runs on (tools/card_tests/p40_sweep.sh, PLAN-t2-p40-sweep-fixes).

Night 1 on Paul's P40 measured an OFF arm (the engine unchanged, so both arms are the same binary) of
16.40, 21.40, 17.20, 16.70, 16.35, 17.25, 21.25, 17.10 tok/s: the figures cluster near ~11-13 and ~21, i.e. the
card ran the sweep in two clock states, and with PAIRS=2 that swing dominated every delta (FUSE_DECODE -47%,
FUSE_WAIT +27%) while the sweep's own NOISE arm claimed +-4%.  So every run records what nvidia-smi said about the
card before the server started, once while it is measuring, and once at the end; a pair's two runs are comparable
only when they share a clock-state signature.

    /opt/llm/saguaro/.venv/bin/python tools/card_tests/p40_gpu_state.py --gpu 1     # one sample, one JSON line
    ... p40_gpu_state.py --show '<the JSON line>'                                  # the same sample, one readable line

p40_sweep.sh imports sample()/state_sig()/run_sig()/fmt_state() from here, so a card state is read and compared in
one place.  A field this card generation does not answer for (the clocks_throttle_reasons.* query is Volta+; the
performance state is asked by its query name, the older tool spells it pstate) is left out of the sample and named
in "_unsupported": the sweep is never killed over bookkeeping, and the signature is built from what did answer.

A SPLIT config (a layer split over several cards, e.g. issue #4's 2x P40) is sampled per card: its state is a dict
of one sample per nvidia-smi index ({"0": {...}, "1": {...}}), and every function here reads both shapes - a split
sample's signature is the AND of its cards' signatures (a pair counts only when EVERY card of both runs shares its
state), its fmt_state one line per card, and max_clocks_by_card() the maximum clocks per card for the lock hint.
"""
import json
import subprocess
import sys

FIELDS = ["clocks.sm", "clocks.mem", "clocks.max.sm", "clocks.max.mem", "power.draw", "power.limit",
          "temperature.gpu", "performance_state",
          "clocks_throttle_reasons.active", "clocks_throttle_reasons.sw_power_cap",
          "clocks_throttle_reasons.hw_slowdown", "clocks_throttle_reasons.hw_thermal_slowdown",
          "clocks_throttle_reasons.sw_thermal_slowdown", "clocks_throttle_reasons.hw_block_slowdown",
          "clocks_throttle_reasons.sync_utilization"]
THROTTLE_ACTIVE = "clocks_throttle_reasons.active"
THROTTLE_PREFIX = "clocks_throttle_reasons."
# the fields that DEFINE a clock state; power.draw and temperature.gpu are recorded but never compared, because they
# move continuously and say nothing the clocks and the throttle reasons do not already say
SIG_KEYS = ("clocks.sm", "clocks.mem", "clocks.max.sm", "clocks.max.mem", "performance_state", "power.limit")
# what a sample of a run is taken from: the two taken while the engine was up (the measured figures belong to that
# state); the "before" sample is taken with the engine up too - p40_sweep.sh samples it after the run's warm-up
# request, because a sample taken between runs catches the resting card's idle clocks (sm=544 mem=405 on a P40),
# which never match a hot one - and it is printed, and the pairing fallback's, never a pair's compared state
HOT_SAMPLES = ("during", "after")
BLANKS = ("", "n/a", "n.a.", "not supported", "not available", "unsupported", "null", "none")
SHORT = {"clocks.sm": "sm", "clocks.mem": "mem", "clocks.max.sm": "maxsm", "clocks.max.mem": "maxmem",
         "power.draw": "draw", "power.limit": "limit", "temperature.gpu": "temp", "performance_state": "pstate"}


def short(key):
    """a field name as it is printed and compared (the last word alone would read 'gpu=44' for a temperature)."""
    return SHORT.get(key, key.split(".")[-1])


def query(field, gpu, runner=subprocess.run):
    """one nvidia-smi field of one card, or None when this card/tool does not answer for it (one field per call:
    a combined --query-gpu dies as a whole on the first field the driver does not know)."""
    try:
        r = runner(["nvidia-smi", "--query-gpu=" + field, "--format=csv,noheader,nounits", "-i", str(gpu)],
                   capture_output=True, text=True, timeout=25)
    except Exception:
        return None
    if getattr(r, "returncode", 1) != 0:
        return None
    lines = [x.strip() for x in str(getattr(r, "stdout", "") or "").strip().splitlines() if x.strip()]
    return lines[0] if lines else None


def sample(gpu, runner=subprocess.run):
    """the whole state of card <gpu> as a dict: every field that answered, plus _unsupported when some did not.
    Never raises: a run's measurement is worth more than its bookkeeping, so a broken sampler is recorded as one."""
    got, missing = {}, []
    for f in FIELDS:
        v = query(f, gpu, runner)
        if v is None:
            missing.append(f)
        else:
            got[f] = v
    if not got:
        return {"error": "nvidia-smi answered none of the %d state fields for card %s" % (len(FIELDS), gpu)}
    if missing:
        got["_unsupported"] = missing
    return got


def norm(v):
    """one nvidia-smi value as it can be compared: a throttle mask as its hex value, a boolean-ish reason as on/off.
    Anything else keeps the spelling the tool used (P0 stays P0) - two samples from one tool spell it alike."""
    s = str(v).strip()
    low = s.lower()
    if low.startswith("0x"):
        try:
            return hex(int(low, 16))
        except ValueError:
            return low
    if low in ("active", "yes", "true", "1", "0x1"):
        return "on"
    if low in BLANKS + ("not active", "inactive", "off"):
        return "off"
    return s


def val(st, key):
    """a state field as "?" when the card did not answer it, and "?" is never equal to a real value: an unanswered
    field cannot make two runs look like the same clock state."""
    v = st.get(key)
    if v is None or str(v).strip().lower() in BLANKS:
        return "?"
    if key == "performance_state":          # P0 / P0. Full Power: the state itself is what identifies the state
        return str(v).strip().split(".")[0].strip().upper() or "?"
    return norm(v)


def throttle_state(st):
    """the throttle part of a sample: the active mask plus the reasons that are on (a hw slowdown or a power cap is
    the very bimodality the signature exists to catch)."""
    mask = val(st, THROTTLE_ACTIVE)
    on = sorted(k[len(THROTTLE_PREFIX):] for k, v in st.items()
                if str(k).startswith(THROTTLE_PREFIX) and k != THROTTLE_ACTIVE and norm(v) == "on")
    if mask == "?" and not on and not any(str(k).startswith(THROTTLE_PREFIX) for k in st):
        return None
    return "mask=" + mask + (" reasons=" + ",".join(on) if on else "")


def is_split(st):
    """a sample of a split config: a dict of one sample per card, keyed by nvidia-smi index.  A one-card sample is a
    flat dict of strings, so "every value is a dict" tells the two apart without a marker field."""
    return (isinstance(st, dict) and st and "error" not in st
            and all(isinstance(v, dict) for v in st.values()))


def state_sig(st):
    """the clock state a sample describes, as the string two runs are compared by, or None for nothing usable.
    A split sample: one signature per card joined with " & " - a pair is comparable only when EVERY card of both
    runs shares its state, so one card drifting is a pair the table must drop."""
    if is_split(st):
        sigs = []
        for k in sorted(st):
            s = state_sig(st[k])
            if s is None:
                return None
            sigs.append("card%s[%s]" % (k, s))
        return " & ".join(sigs)
    if not isinstance(st, dict) or not st or st.get("error"):
        return None
    body = " ".join("%s=%s" % (short(k), val(st, k)) for k in SIG_KEYS)
    thr = throttle_state(st)
    if all(val(st, k) == "?" for k in SIG_KEYS) and thr is None:
        return None
    return body + " throttle=" + (thr if thr else "unrecorded")


def run_sig(r):
    """the clock state a RUNS.JSONL record measured in: the state of its hot samples, "DRIFT ..." when the two hot
    samples of one run disagree (that run measured neither state), and None when it recorded no card state at all -
    a line written before the sweep recorded it, which the table then marks unrecorded instead of trusting."""
    st = (r or {}).get("gpu_state") or {}
    hot = [x for x in (state_sig(st.get(k)) for k in HOT_SAMPLES) if x]
    if not hot:
        return state_sig(st.get("before"))
    if len(set(hot)) > 1:
        return "DRIFT " + " || ".join(hot)
    return hot[0]


def max_clocks(st):
    """(sm, mem) maximum clocks as recorded by a run, for the lock hint the table prints - a --report-only of a
    finished run has no live card to ask, but its runs already carry clocks.max.sm / clocks.max.mem."""
    if not isinstance(st, dict):
        return None, None
    return val(st, "clocks.max.sm"), val(st, "clocks.max.mem")


def max_clocks_by_card(st):
    """{card index: (sm, mem)} of every card a sample recorded - {"": ...} for a one-card sample, one entry per
    card for a split's - so the sweep's lock hint names each card of the split with its own maximum clocks."""
    if is_split(st):
        return {k: max_clocks(v) for k, v in sorted(st.items())}
    return {"": max_clocks(st)}


def fmt_state(st):
    """one sample on one readable line (what the sweep echoes per run and the table prints per run); a split
    sample's line names every card."""
    if not isinstance(st, dict) or not st:
        return "-"
    if st.get("error"):
        return "nvidia-smi: " + str(st["error"])
    if is_split(st):
        return " | ".join("card %s: %s" % (k, fmt_state(v)) for k, v in sorted(st.items()))
    line = " ".join("%s=%s" % (short(k), val(st, k))
                    for k in ("clocks.sm", "clocks.mem", "performance_state",
                              "power.limit", "power.draw", "temperature.gpu"))
    thr = throttle_state(st)
    return line + (" throttle[" + thr + "]" if thr else "")


def main(argv):
    args = list(argv)
    if "--show" in args:
        try:
            print(fmt_state(json.loads(args[args.index("--show") + 1])))
        except Exception as e:
            print("unreadable state: %s" % e)
        return 0
    if "--max-clocks" in args:
        st = sample(args[args.index("--max-clocks") + 1] if args.index("--max-clocks") + 1 < len(args) else "0")
        msm, mmem = max_clocks(st)
        print("%s %s" % (msm or "?", mmem or "?"))
        return 0
    if "--gpu" not in args or args.index("--gpu") + 1 >= len(args):
        print("usage: p40_gpu_state.py --gpu <n>  |  --show '<json>'  |  --max-clocks <n>", file=sys.stderr)
        return 2
    print(json.dumps(sample(args[args.index("--gpu") + 1]), sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
