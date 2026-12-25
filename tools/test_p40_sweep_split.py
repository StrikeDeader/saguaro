#!/usr/bin/env python3
"""tools/test_p40_sweep_split.py - PLAN-pw1-p40-sweep-split / REVIEW-RESULT NIT 7, no card and no model: the SPLIT
paths of the P40 sweep (tools/card_tests/p40_sweep.sh) and of its card-state helper, which the disk and report
modules never drive (both test the ONE-card shapes).  Issue #4's tester runs a 2x P40 layer split, so the split has
to hold before a card run:

  * the card guard checks EACH configured card's own compute capability - caps is nvidia-smi's full per-physical-card
    list, so a non-prefix gpu list like [0, 2] reads caps[2], never caps[1] (the review's MEDIUM 1: a false refusal
    on one box, a false ACCEPT of a non-sm_6x card on the other) - and refuses a negative index (NIT 6);
  * write_cfg's arms set their value EXPLICITLY: the off arm writes the switch's documented off value over the
    config's own =1 (the sm_61 table turns SAGUARO_PATTN_SM60 ON on Pascal, so an unset off arm ran "on"), the noise
    arm touches nothing, api_key is dropped, and TABLE=0 adds SAGUARO_SM61_DEFAULTS=0 while TABLE=1 keeps it;
  * --lock-clocks books what it took PER CARD and gives back per card: on the review's MEDIUM 2 sequence (card 0's
    -lgc/-lmc ok, card 1's -lgc ok but its -lmc refused - the common Tesla case) the first card's "rmc" survives,
    -rmc goes out for card 0 alone, and a card the sweep locked nothing on (here: "?" max clocks) is not touched
    (NIT 3);
  * p40_gpu_state reads both shapes: is_split tells flat from split, a split state_sig joins the per-card sigs with
    " & " and is None when ANY card's sample is unusable, run_sig DRIFTs when one card moves between the hot
    samples, fmt_state names every card, max_clocks_by_card gives one entry per card;
  * the table reads a split runs.jsonl: a pair whose card 1 drifts is dropped and listed with both per-card
    signatures, and the lock hint prints one -lgc/-lmc line per card with each card's own maximum clocks;
  * --dry-run on a fake split config prints the split plan (the Qwen4 list for a qwen4 family, the SPLIT banner)
    and exits before the card guard - no nvidia-smi, no llama-swap, no server, no model.

    /opt/llm/saguaro/.venv/bin/python tools/test_p40_sweep_split.py    (or python3; needs bash)"""
import json
import os
import re
import shutil
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SWEEP = ROOT / "tools" / "card_tests" / "p40_sweep.sh"
SCRATCH = ROOT / "scratch" / ("test-p40-sweep-split-%d" % os.getpid())
sys.path.insert(0, str(ROOT / "tools" / "card_tests"))
import p40_gpu_state as gs  # noqa: E402  (the helper the sweep itself imports)


def script_text():
    return SWEEP.read_text(encoding="utf-8")


def bash_fn(name):
    """the named function's exact text, taken from the script so the harness runs the shipped code."""
    m = re.search(r"^%s\(\) \{.*?^\}" % re.escape(name), script_text(), re.M | re.S)
    assert m, "no %s() in p40_sweep.sh" % name
    return m.group(0)


def harness(fns, setup, call):
    """bash with the named script functions sourced, `setup` lines run first, then `call`."""
    body = "set -u -o pipefail\n" + "\n".join(bash_fn(f) for f in fns) + "\n" + setup + "\n" + call
    return subprocess.run(["bash", "-c", body], capture_output=True, text=True, timeout=60,
                          cwd=str(ROOT))


def sweep(args, env=None):
    """the script itself, driven from the repo root the way every caller runs it."""
    e = dict(os.environ, PYTHON=sys.executable)
    e.update(env or {})
    return subprocess.run(["bash", str(SWEEP)] + args, capture_output=True, text=True,
                          timeout=120, cwd=str(ROOT), env=e)


def card_state(sm="1531", mem="3615"):
    return {"clocks.sm": sm, "clocks.mem": mem, "clocks.max.sm": "1531", "clocks.max.mem": "3615",
            "performance_state": "P0", "power.limit": "250.00",
            "clocks_throttle_reasons.active": "0x0000000000000000"}


def split_card_state(c0, c1):
    return {k: {"0": card_state(*c0), "1": card_state(*c1)} for k in ("before", "during", "after")}


def fake_smi(bin_dir, names, caps=None):
    """a fake nvidia-smi answering the guard's --query-gpu=name / compute_cap from env, so no card is touched."""
    bin_dir.mkdir(parents=True, exist_ok=True)
    script = bin_dir / "nvidia-smi"
    script.write_text(
        "#!/usr/bin/env python3\n"
        "import os, sys\n"
        "field = next((a.split('=', 1)[1] for a in sys.argv[1:] if a.startswith('--query-gpu=')), '')\n"
        "vals = {'name': os.environ['FAKE_NAMES'].split(','),\n"
        "        'compute_cap': os.environ.get('FAKE_CAPS', '').split(',')}\n"
        "if field not in vals or not vals[field]:\n"
        "    sys.exit(1)\n"
        "print('\\n'.join(vals[field]))\n", encoding="utf-8")
    script.chmod(0o755)
    return bin_dir


@unittest.skipIf(os.name == "nt", "the sweep's parser and card guard run under bash; Windows' bash is the "
                 "WSL stub - with no distribution installed, every call ends in its store message")
class SplitTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        shutil.rmtree(SCRATCH, ignore_errors=True)
        SCRATCH.mkdir(parents=True)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(SCRATCH, ignore_errors=True)

    # ---- the card guard: each configured card's OWN capability -------------------------------------------
    def guard_python(self):
        m = re.search(r"CARD=\$\(\"\$PYTHON\" - \"\$CFG_SRC\" <<'PY'\n(.*?)\nPY\n", script_text(), re.S)
        self.assertIsNotNone(m, "no card guard heredoc in p40_sweep.sh")
        path = SCRATCH / "guard.py"
        path.write_text(m.group(1), encoding="utf-8")
        return path

    def guard(self, name, caps, gpu, bin_name="bin"):
        cfg = SCRATCH / ("cfg-%s.json" % name)
        cfg.write_text(json.dumps({"gpu": gpu}), encoding="utf-8")
        bin_dir = fake_smi(SCRATCH / bin_name, names=",".join(["Tesla P40"] * len(caps.split(","))), caps=caps)
        e = dict(os.environ, PATH=str(bin_dir) + os.pathsep + os.environ["PATH"],
                 FAKE_NAMES=",".join(["Tesla P40"] * len(caps.split(","))), FAKE_CAPS=caps)
        return subprocess.run([sys.executable, str(self.guard_python()), str(cfg)],
                              capture_output=True, text=True, timeout=60, env=e)

    def test_guard_reads_each_configured_cards_own_capability(self):
        """the review's MEDIUM 1, first box: caps [6.1, 8.6, 6.1, 6.1], gpu [0, 2] - cards 0 and 2 are both sm_6x,
        so the split is valid; the old pos-indexed read took card 1's 8.6 and refused it."""
        p = self.guard("box1", "6.1,8.6,6.1,6.1", [0, 2])
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertEqual(p.stdout, "0|Tesla P40\n2|Tesla P40\n")

    def test_guard_refuses_a_split_card_that_is_not_sm_6x(self):
        """the review's MEDIUM 1, second box: caps [6.1, 6.1, 8.6, 6.1], gpu [0, 2] - card 2 is NOT sm_6x, so the
        guard must refuse the split; the old pos-indexed read took cards 0+1's 6.1 and accepted it."""
        p = self.guard("box2", "6.1,6.1,8.6,6.1", [0, 2])
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("card 2 is compute capability 8.6", p.stdout + p.stderr)

    def test_guard_prefix_list_is_unchanged(self):
        p = self.guard("prefix", "6.1,6.1,6.1,6.1", [0, 1])
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertEqual(p.stdout, "0|Tesla P40\n1|Tesla P40\n")

    def test_guard_refuses_a_negative_card_index(self):
        """the review's NIT 6: python's names[-1] reads the LAST card, so a config "gpu": -1 used to pass the bound
        check and be guarded as that card."""
        p = self.guard("negative", "6.1,6.1", [-1])
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("no card -1", p.stdout + p.stderr)

    # ---- write_cfg: every arm sets its value EXPLICITLY -----------------------------------------------------
    def write_cfg(self, name, mode, swname, val, offval, table):
        cfg = SCRATCH / ("%s-cfg.json" % name)
        cfg.write_text(json.dumps({"args": ["--model", "m.gguf", "--session-dir", "orig"],
                                   "env": {"SAGUARO_PATTN_SM60": "1"}, "api_key": "secret"}), encoding="utf-8")
        out = SCRATCH / ("%s-out.json" % name)
        sess = SCRATCH / ("%s-sess" % name)
        setup = ('PYTHON="%s"\nCFG_SRC="%s"\nELOG="%s"\nPORT=8091\nTABLE=%s\n'
                 % (sys.executable, cfg, SCRATCH / ("%s.log" % name), table))
        p = harness(["write_cfg"], setup, 'write_cfg "%s" %s %s %s %s "%s"' % (out, mode, swname, val, offval, sess))
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        return json.loads(out.read_text(encoding="utf-8"))

    def test_off_arm_sets_the_documented_off_value_over_the_configs_own_on_value(self):
        """the issue's core: SAGUARO_PATTN_SM60 is ON by default on Pascal (the sm_61 table), so an off arm that
        UNSET it ran "on" - the off arm must write the documented off value, explicitly."""
        d = self.write_cfg("wc-off", "off", "SAGUARO_PATTN_SM60", "1", "0", table=0)
        self.assertEqual(d["env"]["SAGUARO_PATTN_SM60"], "0")
        self.assertEqual(d["env"]["SAGUARO_SM61_DEFAULTS"], "0")   # TABLE=0 drops the sm_61 table
        self.assertNotIn("api_key", d)
        args = d["args"]
        self.assertEqual(args[args.index("--session-dir") + 1], str(SCRATCH / "wc-off-sess"))
        self.assertEqual(d["log"], str(SCRATCH / "wc-off.log"))
        self.assertEqual(d["port"], 8091)

    def test_on_arm_sets_the_on_value(self):
        d = self.write_cfg("wc-on", "on", "SAGUARO_PATTN_SM60", "1", "0", table=0)
        self.assertEqual(d["env"]["SAGUARO_PATTN_SM60"], "1")

    def test_noise_arm_touches_the_environment_and_table_1_keeps_the_table(self):
        d = self.write_cfg("wc-noise", "off", "-", "-", "0", table=1)
        self.assertEqual(d["env"]["SAGUARO_PATTN_SM60"], "1")      # the config's own value, untouched
        self.assertNotIn("SAGUARO_SM61_DEFAULTS", d["env"])        # TABLE=1 keeps the filled sm_61 table

    # ---- the clock lock: per-card bookkeeping ----------------------------------------------------------------
    def test_lock_clocks_books_and_gives_back_per_card(self):
        """the review's MEDIUM 2 + NIT 3 sequence on a split: card 0 takes -lgc and -lmc, card 1's -lgc succeeds but
        its -lmc is refused (the common Tesla case), card 2 gives no max clocks and is skipped.  Card 0's "rmc"
        must survive card 1's -lgc, -rmc must go out for card 0 ALONE, and card 2 - which took nothing - must not
        be touched at all."""
        bin_dir = SCRATCH / "lockbin"
        bin_dir.mkdir(parents=True, exist_ok=True)
        (bin_dir / "sudo").write_text('#!/bin/bash\nexec "$@"\n', encoding="utf-8")
        smi = bin_dir / "nvidia-smi"
        smi.write_text('#!/bin/bash\n'
                       'echo "nvidia-smi $*" >> "$SMI_LOG"\n'
                       'if [ "$1" = "-lmc" ]; then\n'
                       '    card="" prev=""\n'
                       '    for a in "$@"; do [ "$prev" = "-i" ] && card=$a; prev=$a; done\n'
                       '    [ "$card" = 1 ] && { echo "refused by the fake Tesla driver" >&2; exit 6; }\n'
                       'fi\n'
                       'exit 0\n', encoding="utf-8")
        os.chmod(str(bin_dir / "sudo"), 0o755)
        os.chmod(str(smi), 0o755)
        log = SCRATCH / "smi.log"
        log.write_text("", encoding="utf-8")
        setup = ('max_clock_line() { printf \'0 1531 3615\\n1 1531 3615\\n2 ? ?\\n\'; }\n'
                 'GPU_INDEXES=(0 1 2)\n'
                 'LOCK_DONE=""\n'
                 'export SMI_LOG="%s"\n'
                 'export PATH="%s:$PATH"\n' % (log, bin_dir))
        p = harness(["lock_clocks", "unlock_clocks"], setup,
                    "lock_clocks\necho \"LOCK=[$LOCK_DONE]\"\nunlock_clocks\necho \"AFTER=[$LOCK_DONE]\"")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn("LOCK=[0:lgc 0:rmc 1:lgc]", p.stdout)       # card 0's rmc survived card 1's lgc
        self.assertIn("AFTER=[]", p.stdout)
        calls = log.read_text(encoding="utf-8").splitlines()
        self.assertIn("nvidia-smi -rgc -i 0", calls)
        self.assertIn("nvidia-smi -rmc -i 0", calls)
        self.assertIn("nvidia-smi -rgc -i 1", calls)
        self.assertFalse([c for c in calls if "-rmc" in c and c.endswith("-i 1")], calls)
        self.assertFalse([c for c in calls if "-i 2" in c], calls)   # card 2 took nothing: it is not touched

    # ---- p40_gpu_state: both shapes -------------------------------------------------------------------------
    def test_gpu_state_reads_flat_and_split(self):
        self.assertFalse(gs.is_split(card_state()))
        self.assertFalse(gs.is_split({"error": "no answer"}))
        self.assertTrue(gs.is_split({"0": card_state(), "1": card_state()}))
        split = {"0": card_state(), "1": card_state()}
        sig = gs.state_sig(split)
        self.assertIn("card0[", sig)
        self.assertIn("card1[", sig)
        self.assertIn(" & ", sig)
        self.assertIsNone(gs.state_sig({"0": card_state(), "1": {"error": "no answer"}}))  # fail-closed pairing
        self.assertEqual(sorted(gs.max_clocks_by_card(split)), ["0", "1"])
        self.assertEqual(gs.max_clocks_by_card(card_state()), {"": ("1531", "3615")})
        line = gs.fmt_state(split)
        self.assertTrue(line.startswith("card 0: "), line)
        self.assertIn(" | card 1: ", line)

    def test_run_sig_drifts_when_one_card_moves_between_the_hot_samples(self):
        steady = {"gpu_state": split_card_state(("1531", "3615"), ("1531", "3615"))}
        self.assertFalse(gs.run_sig(steady).startswith("DRIFT"))
        drifted = {"gpu_state": {"before": {"0": card_state(), "1": card_state()},
                                 "during": {"0": card_state(), "1": card_state()},
                                 "after": {"0": card_state(), "1": card_state(mem="2500")}}}
        self.assertTrue(gs.run_sig(drifted).startswith("DRIFT"))
        self.assertIn("card1[", gs.run_sig(drifted))

    # ---- the table on a split runs.jsonl ----------------------------------------------------------------------
    def rec(self, name, sw, pair, arm, dec0, state):
        return {"switch": sw, "pair": pair, "arm": arm,
                "fig": {"dec_0": dec0, "dec_8192": dec0, "read_8192": 250.0},
                "gate": "bitwise", "ident": "0123456789abcdef",
                "gpu": "0,1:Tesla P40,Tesla P40", "gpu_state": state,
                "ts": "2026-12-05T08:%02d:00Z" % pair}

    def test_report_reads_a_split_and_drops_the_pair_whose_card_drifted(self):
        out = SCRATCH / "split-table"
        out.mkdir(parents=True, exist_ok=True)
        steady = split_card_state(("1531", "3615"), ("1531", "3615"))
        drifted_on = {"before": {"0": card_state(), "1": card_state()},
                      "during": {"0": card_state(), "1": card_state()},
                      "after": {"0": card_state(), "1": card_state(mem="2500")}}
        recs = [self.rec("t", "NOISE", 1, "off", 20.0, steady),
                self.rec("t", "NOISE", 1, "on", 20.0, steady),
                self.rec("t", "SAGUARO_X=1", 1, "off", 20.0, steady),
                self.rec("t", "SAGUARO_X=1", 1, "on", 24.0, steady),
                self.rec("t", "SAGUARO_X=1", 2, "off", 20.0, steady),
                self.rec("t", "SAGUARO_X=1", 2, "on", 24.0, drifted_on)]
        with open(out / "runs.jsonl", "w", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r) + "\n")
        p = sweep(["--report-only", "--out", str(out.relative_to(ROOT))])
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        text = p.stdout
        row = next(ln for ln in text.splitlines() if ln.startswith("SAGUARO_X=1"))
        self.assertIn("1/2 same", row)                       # the steady pair counts, the drifted one is dropped
        self.assertIn("1 drift", row)
        self.assertIn("dropped pairs", text)
        self.assertIn("DRIFT", text)
        self.assertIn("card 0:", text)                       # the per-run lines name every card of the split
        self.assertIn("card 1:", text)
        self.assertIn("-i 0", text)                          # the lock hint: one line per card, its own clocks
        self.assertIn("-i 1", text)
        self.assertIn("3615,3615", text)

    # ---- --dry-run on a fake split config: the plan, no card ------------------------------------------------
    def test_dry_run_on_a_fake_split_config(self):
        cfg = SCRATCH / "split.json"
        cfg.write_text(json.dumps({"gpu": [0, 1], "model_name": "qwen4-30b-a3b",
                                   "installer": {"family": "qwen4"}}), encoding="utf-8")
        p = sweep(["--dry-run", "--out", str((SCRATCH / "dry-split").relative_to(ROOT))],
                  env={"CFG": str(cfg)})
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn("the Qwen4 list", p.stdout)
        self.assertIn("switches: 18 + NOISE", p.stdout)
        # the K-quant expert-pack switches joined the Qwen4 list with issue #16's port: their gates are shape-based
        # and match Qwen4's expert path (the "Flash-Next-ONLY" note was stale for it)
        self.assertIn("SAGUARO_KQ_SPLIT=1", p.stdout)
        self.assertIn("SAGUARO_EXPERT_V2K=1", p.stdout)
        self.assertIn("a SPLIT", p.stdout)
        self.assertIn("cards (the config's gpu, nvidia-smi numbers): 0,1", p.stdout)

    def test_dry_run_on_a_one_card_flash_config(self):
        cfg = SCRATCH / "flash.json"
        cfg.write_text(json.dumps({"gpu": 0}), encoding="utf-8")
        p = sweep(["--dry-run", "--out", str((SCRATCH / "dry-flash").relative_to(ROOT))],
                  env={"CFG": str(cfg)})
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn("the Flash-Next list", p.stdout)
        self.assertIn("switches: 13 + NOISE", p.stdout)
        self.assertNotIn("a SPLIT", p.stdout)
        self.assertIn("cards (the config's gpu, nvidia-smi numbers): 0", p.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)