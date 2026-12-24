#!/usr/bin/env python3
"""tools/card_tests/pcie_fast_link_ab.py - the SAGUARO_PCIE_FAST_LINK card A/B (the port of Strata PR #8859):
on one host, the same single-GPU partial-VRAM MoE config run twice per pair - the switch unset, then
SAGUARO_PCIE_FAST_LINK=1 - asked one greedy prompt, with the engine's own facts read out of each arm's log:
the start-up PCIe probe line (the link's figure and the share the rule chose), any "PCIe share:"
refinement line, the INFO line's pcie_frac=, and the DONE line's decode time.

    ./tools/card_tests/pcie_fast_link_ab.py CONFIG --port 8091 [--max-tokens 256] [--pairs 2]
                                    [--out scratch/pcie_fast_link_ab]

What the switch does (engines/qfn, saguaro_qfn/core/pcie_fast_link.hpp): on a discrete card whose MEASURED
host->device link is fast (>= 20 GB/s - a PCIe 4.0/5.0 x16 slot), pcie_frac jumps to 1.0: the GPU reads
every missed expert over the link and the CPU expert pool is never woken for the 1-2 experts the 0.60
ceiling would have left over - the pool's per-layer dispatch/barrier stall is the cost Strata measured
(1.82 ms/round IQ3_S, 6.47 ms/round UD-Q4_K_XL; +18..57% on the packs it names).  A slow link (a PCIe
3.0 x16 slot measures ~15.75 GB/s: the P40, the T4 box, mangonel) keeps the split - the guard the rule
is built on - so on a PCIe 3.0 host this A/B is the guard's exercise: the ON arm must start on the same
rule as the OFF arm and never say the switch's line.  A layer split (the config's "gpu" list of 2+ cards):
the start-up jump is single-GPU by design (Strata's gate - a slow secondary must never inherit GPU 0's
1.0), so the switch is a no-op on a stock split config and the tool says so.

The verdict (the speed number is reported, never required - the manager reads it):
  * a fast link (the probe reads >= 20 GB/s, one card): the rule must fire - the ON arm's start line
    says pcie_frac 1.00 with SAGUARO_PCIE_FAST_LINK=1 named - else the port did not engage (FAIL).
    The tok/s delta and any answer movement are reported: the share moves experts between the CPU
    pool's and the GPU's expert paths, which are not bit-identical (--repeatable pins pcie_frac 0 for
    exactly that), so the manager weighs the shift - tools/qfn/kl.py is the house's KL gate (its
    --pcie-frac 0 pin lifted for this switch's two arms).
  * a slow link: the guard - the ON arm must start on the same rule as the OFF (no switch line, the
    start share within one 0.05 step - the probe's own noise - and a probe that failed in either arm
    makes the pair unreadable: FAIL, re-run).  Answer movement is reported, not failed: PcieAuto's
    refinement reads the pool's speed, which lands differently between ANY two runs - the refined
    lines say whether the shares did.
  * a probe that never ran (a --pcie-frac in the config pins the share and skips the block): FAIL with
    that reading - the switch has nothing to rule there, the config is the wrong shape for this check.

Every run is a fresh test copy of the config in its own folder (cardrun: its own log and session
folder, no api_key, the TEST build's exe when SAGUARO_TEST_EXE names one); --pairs N alternates the
arms' order (p40_sweep.sh's lesson: interleave, and read the deltas, not one run - a card's clock state
or the page cache can swing a small number; this switch's expected win is large, but the guard runs
must hold on EVERY pair).  Nothing here decides the default: the switch stays off until the manager's
card A/B says otherwise (the plan's rule).
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cardrun                     # noqa: E402

# the rule's gate, mirrored from engines/qfn/include/saguaro_qfn/core/pcie_fast_link.hpp (kPcieFastLinkMinGbps);
# test_pcie_fast_link_ab.py pins this figure to the header, so the two cannot drift unnoticed
kPcieFastLinkMinGbps = 20.0

# one greedy prompt per run: the decode it answers is what the share moves (the expert misses are the
# decode's; a short answer measures the noise, not the rule - raise --max-tokens for a longer read)
PROMPT = ("In two sentences, what does a graphics card's VRAM do, and why does a large language model "
          "care?  Then list three things that make an expert-heavy model slower on a card with limited "
          "VRAM.")

# the engine's start-up probe line (generate.cpp's pcie_frac block): the link's figure, the bursts, the
# share the rule chose - and, on the fast-link arm, the switch's own name in the line
PROBE_RE = re.compile(r"PCIe probe: ([\d.]+) GB/s host->device \(best of [^)]*\) -> pcie_frac ([\d.]+)")
PROBE_FAST_RE = re.compile(r"-> pcie_frac 1\.00 \(SAGUARO_PCIE_FAST_LINK=1")
PROBE_FAIL_RE = re.compile(r"PCIe probe failed -> pcie_frac default ([\d.]+)")
# the INFO line's effective share at start (generate.cpp's INFO printf)
INFO_PCIE_RE = re.compile(r"\bpcie_frac=([\d.]+)")
# PcieAuto's refinement line (generate.cpp's pcie_auto_step): the pool's speed, the link, the new share
REFINED_RE = re.compile(r"PCIe share: the CPU pool takes ([\d.]+) us per missed expert \(([\d.]+) GB/s of expert "
                        r"bytes\), the link ([\d.]+) GB/s -> pcie_frac ([\d.]+) \(was ([\d.]+)")
# the DONE line (generate.cpp :27727's shape, as dflash_vs_mtp.py reads it): generated prompt_tokens
# prompt_ms decode_ms finish accepted offered ...
DONE_RE = re.compile(r"^DONE\s+(\d+)\s+(\d+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\d+)\s+(\d+)")


def parse_run(engine_log: str, answers: list) -> dict:
    """The engine's own numbers for one arm, read out of its log.  A recorded log and a list of
    (text, finish) is what the CPU test feeds this, so the verdict is pinned by the snippets, not a live
    engine (dflash_vs_mtp.py's parse_facts' shape)."""
    link = frac = None
    probed = False
    fast_fired = False
    probe_line = ""
    for line in engine_log.splitlines():
        if "PCIe probe:" not in line:
            continue
        m = PROBE_RE.search(line)
        if m:
            link, frac, probed, probe_line = float(m.group(1)), float(m.group(2)), True, line.strip()
            fast_fired = bool(PROBE_FAST_RE.search(line))
            break
    if not probed:
        m = PROBE_FAIL_RE.search(engine_log)
        if m:
            frac = float(m.group(1))
            probe_line = m.group(0).strip()
    info_frac = None
    m = INFO_PCIE_RE.search(engine_log)
    if m:
        info_frac = float(m.group(1))
    refined = []
    for m in REFINED_RE.finditer(engine_log):
        refined.append({"tc_us": float(m.group(1)), "rate": float(m.group(2)),
                        "link": float(m.group(3)), "frac": float(m.group(4)), "was": float(m.group(5))})
    generated = dec_ms = 0
    finish = ""
    for line in engine_log.splitlines():
        m = DONE_RE.match(line)
        if not m:
            continue
        generated += int(m.group(1))
        try:
            dec_ms += float(m.group(4))
        except ValueError:
            pass
        finish = m.group(5)
    return {"link_gbps": link, "frac": frac, "probed": probed, "fast_fired": fast_fired,
            "probe_line": probe_line, "info_frac": info_frac, "refined": refined,
            "generated": generated, "decode_ms": dec_ms, "finish": finish,
            "answers": [a for a, _ in answers],
            "answered": bool(answers) and all(a.strip() for a, _ in answers) and finish in ("stop", "length")}


def tok_s(facts: dict):
    """Decode tokens/s from the run's DONE totals; None when the engine reported no decode time."""
    if facts.get("decode_ms", 0) and facts.get("generated", 0):
        return facts["generated"] / (facts["decode_ms"] / 1000.0)
    return None


def judge(pairs: list, split: bool) -> tuple:
    """(ok, the one-line evidence) over every pair's (off, on) facts.  The hard FAILs are what noise
    cannot explain: the switch's line on a slow link, no jump on a fast single-GPU link, an arm that
    never answered, a probe that ran in neither arm or only one.  The speed delta, the answer movement
    and the guard's start-share drift ride along as evidence.  Pure: the CPU test feeds it recorded
    pairs (test_pcie_fast_link_ab.py)."""
    bad = []
    deltas = []
    moved = 0
    guarded = 0
    drifts = []
    for i, (off, on) in enumerate(pairs, 1):
        if not off["answered"] or not on["answered"]:
            bad.append(f"pair {i}: an arm did not answer to a natural stop (off finish={off['finish']!r}, "
                       f"on finish={on['finish']!r})")
        if not off["probed"] or not on["probed"]:
            bad.append(f"pair {i}: the PCIe probe ran in only one arm (or in neither - a --pcie-frac in the "
                       f"config pins the share and skips the block): the pair is unreadable, re-run")
            continue
        link = on["link_gbps"]
        answers_moved = off["answers"] != on["answers"]
        if answers_moved:
            moved += 1
        if link >= kPcieFastLinkMinGbps:
            if not split and not (on["fast_fired"] and on["frac"] is not None and abs(on["frac"] - 1.0) < 1e-9):
                bad.append(f"pair {i}: a fast link ({link:.1f} GB/s) but the ON arm did not jump "
                           f"(pcie_frac {on['frac']}, the switch's line {on['fast_fired']})")
            t_off, t_on = tok_s(off), tok_s(on)
            if t_off and t_on and t_off > 0:
                deltas.append((t_on - t_off) / t_off * 100.0)
        else:
            # the guard: a slow link keeps the split - the ON arm starts on the OFF arm's rule
            if on["fast_fired"]:
                bad.append(f"pair {i}: a slow link ({link:.1f} GB/s) but the ON arm says the switch's line - "
                           f"the gate broke")
            elif off["frac"] is not None and on["frac"] is not None and abs(off["frac"] - on["frac"]) > 0.05:
                drifts.append((off["frac"], on["frac"]))
            else:
                guarded += 1
    line_parts = []
    if deltas:
        med = sorted(deltas)[len(deltas) // 2]
        line_parts.append(f"decode {med:+.1f}% median of {len(deltas)} pair(s) "
                          f"({', '.join(f'{d:+.1f}' for d in deltas)})")
    if guarded:
        line_parts.append(f"the guard held in {guarded} pair(s) (a slow link: the ON arm starts on the OFF "
                          f"arm's rule, never the switch's)")
    if drifts:
        line_parts.append("the arms' start shares drifted more than one 0.05 step on a slow link "
                          f"({', '.join(f'{a} -> {b}' for a, b in drifts)}): the probe's noise, or a moved "
                          f"share - re-run to tell")
    if moved:
        line_parts.append(f"answers moved in {moved} of {len(pairs)} pair(s) (on a fast link that is expected: "
                          f"the share moves experts between the CPU pool's and the GPU's paths, which are not "
                          f"bit-identical; on a slow link PcieAuto's refinement lands differently between any "
                          f"two runs - the refined lines say whether the shares did)")
    if split:
        line_parts.append("a layer split: the start-up jump is single-GPU by design - a stock split config "
                          "is a no-op for this switch")
    return (not bad, ("; ".join(bad) + " | " + "; ".join(line_parts)) if bad
            else ("; ".join(line_parts) if line_parts else "no comparable pair"))


def run_arm(name: str, cfg: dict, out: Path, port: int, exe: str | None, max_tokens: int, on: bool) -> dict:
    """One arm: a test copy of `cfg` in `out` - the ON copy carrying SAGUARO_PCIE_FAST_LINK=1 in its "env"
    (serve/server.py merges the config's "env" into the engine's environment) - asked PROMPT greedily;
    returns parse_run's facts.  Raises on a dead load (main turns it into a FAIL)."""
    out.mkdir(parents=True, exist_ok=True)
    tc = cardrun.test_config(cfg, out, port, exe=exe)
    if on:
        env = dict(tc.get("env") or {})
        env["SAGUARO_PCIE_FAST_LINK"] = "1"
        tc["env"] = env
    cfg_path = out / "config.json"
    cfg_path.write_text(json.dumps(tc, indent=1), encoding="utf-8")
    mc = 0
    args = tc.get("args") or []
    for flag in ("--max-context", "--ctx"):
        if flag in args and args.index(flag) + 1 < len(args) and str(args[args.index(flag) + 1]).isdigit():
            mc = int(args[args.index(flag) + 1])
            break
    srv = cardrun.CardServer(cfg_path, port, out)
    try:
        srv.start()
        srv.wait_ready()
        model = cardrun.model_id(port)
        pc, _ = cardrun.tokenize_count(port, [{"role": "user", "content": PROMPT}])
        why = cardrun.context_guard(mc or 32768, pc, max_tokens)
        if why:
            raise RuntimeError(f"{name}: {why}")
        reply = cardrun.ask(port, {"model": model, "temperature": 0, "max_tokens": max_tokens,
                                   "messages": [{"role": "user", "content": PROMPT}]})
        got, finish, _ = cardrun.answer_of(reply)
        return parse_run(srv.read_engine_log(), [(got, finish)])
    finally:
        srv.stop()


def main(argv: list) -> int:
    a = cardrun.parse_common("pcie_fast_link_ab", argv, desc=__doc__, extra=[
        (["--max-tokens"], {"type": int, "default": 256, "help": "the answer's cap (the decode's length)"}),
        (["--pairs"], {"type": int, "default": 1, "help": "off/on pairs, the arms' order alternating"}),
    ])
    out = Path(a.out)
    if str(out) in ("", ".", ".."):
        print("--out wants a dedicated folder, not '%s'" % a.out, file=sys.stderr)
        return 2
    try:
        cfg = json.loads(Path(a.config).read_text(encoding="utf-8"))
        if cardrun.family_of(cfg) != "qfn":
            raise ValueError(f"this check is for the QFN engine (engines/qfn's pcie_frac / PcieAuto); {a.config} "
                             f"is {cardrun.family_of(cfg)}")
        split = len(cfg.get("gpu") or [0]) > 1
        exe = cardrun.test_exe(cfg)
        print(f"pcie_fast_link_ab: config {a.config} on :{a.port}, exe {exe}, "
              f"{'a layer split (the jump is single-GPU: expect a no-op)' if split else 'one card'}, "
              f"{a.pairs} pair(s), out {out}", flush=True)
        pairs = []
        for n in range(1, a.pairs + 1):
            order = ("off", "on") if n % 2 == 1 else ("on", "off")   # alternate: a warming card cannot favour one arm
            facts = {}
            for arm in order:
                print(f"pcie_fast_link_ab: pair {n}/{a.pairs}, the {arm} arm ...", flush=True)
                facts[arm] = run_arm(arm, cfg, out / f"pair{n}" / arm, a.port, exe, a.max_tokens, on=(arm == "on"))
            pairs.append((facts["off"], facts["on"]))
    except Exception as e:
        return cardrun.verdict(False, f"{type(e).__name__}: {e}")
    ok, line = judge(pairs, split)
    return cardrun.verdict(ok, line)


if __name__ == "__main__":
    sys.exit(main(sys.argv))
