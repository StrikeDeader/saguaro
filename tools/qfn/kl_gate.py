#!/usr/bin/env python3
"""tools/qfn/kl_gate.py - the end-to-end check PR #24 passed, as a rule for the next opt-in kernel that changes results.

  kl.py compare <BF16 reference> q6-short-off q6-short-on q6-short-off2 --prompts --json short.json   (and depths, 128k)
  kl_gate.py short.json depths.json 128k.json     one model file; exit 0 pass, 1 fail, 77 a result is missing
  (kl.py run does not pass --settings-file: a config whose "settings" block is under test has to name itself in its "args")
  kl_gate.py                                      the rule on PR #24's own numbers (CPU, no model)

Arms: off (production as it runs, so with sm61_dense_mmq on), on (the same plus the new setting), off2 (off again, to
see what a mere repeat moves).  All three carry PR #24's own loss: the rule judges what the new kernel adds to it.

What is judged is the distance to the BF16 model, on minus off, prompt by prompt.  The distance from on to off cannot be
the test: PR #24 has 0.012 to 0.020 there, but adding the same numbers in another order already has 0.009 to 0.012.
"""
import json
import sys

DEPTHS = ["yaml-8k", "code-cpp-32k", "prose-ops-128k"]
STEADY = ["prose-ops", "code-cpp", "yaml-config", "code-py", "prose-notes"] + DEPTHS
AGENT = "agent-tools"   # apart: every arm is ten times as far from BF16 here as elsewhere, so it would drown the mean

# KL increases, in nats a token
MEAN = 0.0035        # over the STEADY prompts: the smaller of the two increases PR #24 was merged with (Q6_K +0.0035,
#                      Q4_K_XL +0.0067).  Half of a loss we know is real: Q6_K replaced by Q4_K_XL is +0.0069
ONE = 0.007          # for a single prompt: twice the prompt-to-prompt spread of PR #24 on 2x P40 (SD 0.0032), so a
#                      harmless kernel has some prompt over it in about one gate of nine
AGENT_ONE = 0.057    # for AGENT: what PR #24 did to it (+0.057 on Q6_K, -0.006 on Q4_K_XL)
REPEAT = 0.001       # mean |off2 - off| (0.0004 at worst so far): above it the runs are too noisy to resolve MEAN

# PR #24 on 2x P40, mean KL(BF16 || run) of each prompt: Q6_K off, on, Q4_K_XL off, on
PR24 = {
    "prose-ops": (0.025902, 0.023082, 0.030979, 0.030709), "code-cpp": (0.031622, 0.034543, 0.039825, 0.039849),
    "yaml-config": (0.032206, 0.025327, 0.034285, 0.038284), "code-py": (0.039885, 0.044301, 0.045255, 0.042864),
    "prose-notes": (0.021919, 0.021861, 0.027382, 0.030167), "yaml-8k": (0.026065, 0.027005, 0.035526, 0.031419),
    "code-cpp-32k": (0.023208, 0.024473, 0.031335, 0.034787), "prose-ops-128k": (0.027879, 0.027605, 0.039007, 0.038798),
    "agent-tools": (0.371126, 0.427762, 0.408205, 0.402470),
}


def one_over(over, change):
    """The mean is within MEAN, but the prompts in `over` are past ONE.  Let the kernel through all the same?  Never: no
    exceptions, so a harmless kernel that fails here has to be explained, not waved through."""
    return False


def gate(arms):
    """{"off" / "on" / "off2": {prompt: mean KL to BF16}} -> (exit code, report lines)"""
    prompts = STEADY + [AGENT]
    missing = [f"{a}/{p}" for a in ("off", "on", "off2") for p in prompts if p not in arms.get(a, {})]
    if missing:
        return 77, ["SKIP: no result for " + ", ".join(missing)]
    off, on, off2 = arms["off"], arms["on"], arms["off2"]
    change = {p: on[p] - off[p] for p in prompts}
    mean = sum(change[p] for p in STEADY) / len(STEADY)
    repeat = sum(abs(off2[p] - off[p]) for p in STEADY) / len(STEADY)
    same = [p for p in prompts if on[p] == off[p]]
    over = {p: change[p] for p in STEADY if change[p] > ONE}
    checks = [
        (not same, "the switch changed every prompt" if not same else   # (it caught us once: a shared session folder)
         "on is identical to off on " + ", ".join(same) + ": the kernel did not run there, or a saved session was restored"),
        (repeat <= REPEAT, f"off repeats itself to {repeat:.4f} (limit {REPEAT})"),
        (mean <= MEAN, f"mean change {mean:+.4f} (limit +{MEAN})"),
        (change[AGENT] <= AGENT_ONE, f"{AGENT} {change[AGENT]:+.4f} (limit +{AGENT_ONE})"),
        (not over or one_over(over, change),
         f"single prompts within +{ONE}" if not over else "over " + f"+{ONE}: " + ", ".join(f"{p} {d:+.4f}" for p, d in over.items())),
    ]
    lines = ["  " + "  ".join(f"{p} {change[p]:+.4f}" for p in prompts)]
    lines += [f"  {'ok  ' if ok else 'FAIL'} {text}" for ok, text in checks]
    return (0 if all(ok for ok, _ in checks) else 1), lines


def read(files):
    arms = {}
    for f in files:
        for run, prompts in json.load(open(f)).items():
            arm = arms.setdefault(run.rsplit("-", 1)[-1], {})
            for p, v in prompts.items():
                if p != "ALL" and p in arm:
                    sys.exit(f"two results for {run} {p}: give one model file's results at a time")
                arm[p] = v["kl"]
    return arms


def self_check():
    col = [{p: v[i] for p, v in PR24.items()} for i in range(4)]
    bad = 0
    for name, off, on, want in (("PR #24 on Q6_K", 0, 1, 0), ("PR #24 on Q4_K_XL", 2, 3, 0),
                                ("Q6_K replaced by Q4_K_XL: a real loss", 0, 2, 1), ("a switch that does nothing", 0, 0, 1)):
        code, lines = gate({"off": col[off], "on": col[on], "off2": col[off]})
        bad += code != want
        print(f"{'ok  ' if code == want else 'WRONG'} {name}: {'passes' if code == 0 else 'fails'}", *lines, sep="\n")
    return 1 if bad else 0


if __name__ == "__main__":
    if len(sys.argv) == 1:
        sys.exit(self_check())
    result, report = gate(read(sys.argv[1:]))
    print(*report, {0: "PASS", 1: "FAIL", 77: ""}[result], sep="\n")
    sys.exit(result)
