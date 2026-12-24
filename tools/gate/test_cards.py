#!/usr/bin/env python3
"""tools/gate/test_cards.py - PLAN-gate-wait-cards-empty: the cards-empty wait (tools/gate/cards.py) with a
faked smi, on both backends.  No card, no model, no server: the wait is the pure decision between what the smi
answers and what it should do, and the smi is faked here - a bash script per backend in a scratch folder
(scratch/cards-tests-<pid>, never /tmp, never any path outside the worktree) that reads its state (mcount,
hold, busy_gpus, fail) from files beside itself and is the ONLY thing on PATH when the CLI runs, so a real
nvidia-smi on the box cannot leak in (this repo's dev boxes have one).  The fakes are pure bash builtins for
the same reason - with the fake folder alone on PATH there is no cat, grep or dirname to fall back on.

What is pinned, per the plan's three scenarios on both backends, plus the two decisions around them:
  * the cards empty at once (nothing held): the wait returns 0 without waiting;
  * the cards held for two polls then empty: the wait RETURNS 0 - and only after it really waited (elapsed
    >= two polls);
  * the cards never emptying: the wait times out with 1 and names the holder - pid, name and MiB - and the
    fix;
  * the card filter (Paul's box): a holder on GPU 0 does not block --gpus 1 - while the same host with no
    --gpus still times out on it;
  * an smi that does not answer is "not empty": the wait keeps going and times out saying so - a broken smi
    must never pass the wait;
  * the plan's three named parameters keep their defaults (gpus None, below_mib 1024, timeout_s 180), and a
    box with neither smi is a NOTE and 0 (the _vram_block pattern).

The VRAM the fakes answer is tools/mem_vs_ctx.py's shapes: nvidia-smi's "index, MiB" CSV (nounits) and
rocm-smi's "GPU[n] : VRAM Total Used Memory (B)" lines (25165824000 B = 24000 MiB); the process reads are
nvidia-smi --query-compute-apps per card and rocm-smi --showpidgpus, the holder pid 4242 "llama-server"
using 24000 MiB.

    /opt/llm/saguaro/.venv/bin/python tools/gate/test_cards.py    (or python3; stdlib only)"""
from __future__ import annotations

import inspect
import os
import shutil
import subprocess
import sys
import time
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cards as C  # noqa: E402

ROOT = HERE.parents[1]
WORK = ROOT / "scratch" / f"cards-tests-{os.getpid()}"
CARDS_PY = HERE / "cards.py"
BACKENDS = (("nvidia", "nvidia-smi"), ("rocm", "rocm-smi"))

# The fakes: state in files beside themselves - mcount (VRAM queries answered so far), hold (answer "held"
# while mcount < hold), busy_gpus (the cards that read high and list the holder), fail (answer nothing,
# non-zero).  Pure bash builtins: the tests run with PATH set to the fake folder ALONE.
NVIDIA_FAKE = """#!/bin/bash
# fake nvidia-smi (tools/gate/test_cards.py): VRAM + compute apps from the state files beside it
dir="${0%/*}"
if [ -f "$dir/fail" ]; then exit 1; fi
n=0
while IFS= read -r line || [ -n "$line" ]; do n="$line"; done < "$dir/mcount"
hold=0
while IFS= read -r line || [ -n "$line" ]; do hold="$line"; done < "$dir/hold"
busy="0 1"
while IFS= read -r line || [ -n "$line" ]; do busy="$line"; done < "$dir/busy_gpus"
case "$*" in
  *"--query-gpu=index,memory.used"*)
    echo $((n + 1)) > "$dir/mcount"
    for gpu in 0 1; do
      held=no
      case " $busy " in
        *" $gpu "*) [ "$n" -lt "$hold" ] && held=yes ;;
      esac
      if [ "$held" = yes ]; then echo "$gpu, 24000"; else echo "$gpu, 0"; fi
    done
    ;;
  *"--query-compute-apps"*)
    gpu=""
    prev=""
    for tok in "$@"; do
      [ "$prev" = "-i" ] && gpu="$tok"
      prev="$tok"
    done
    held=no
    case " $busy " in
      *" $gpu "*) [ "$n" -le "$hold" ] && held=yes ;;
    esac
    [ "$held" = yes ] && echo "4242, /opt/llm/saguaro-beta/llama-server, 24000"
    ;;
esac
exit 0
"""

ROCM_FAKE = """#!/bin/bash
# fake rocm-smi (tools/gate/test_cards.py): --showmeminfo vram + --showpidgpus from the state files beside it
dir="${0%/*}"
if [ -f "$dir/fail" ]; then exit 1; fi
n=0
while IFS= read -r line || [ -n "$line" ]; do n="$line"; done < "$dir/mcount"
hold=0
while IFS= read -r line || [ -n "$line" ]; do hold="$line"; done < "$dir/hold"
busy="0 1"
while IFS= read -r line || [ -n "$line" ]; do busy="$line"; done < "$dir/busy_gpus"
case "$1" in
  --showmeminfo)
    echo $((n + 1)) > "$dir/mcount"
    for gpu in 0 1; do
      held=no
      case " $busy " in
        *" $gpu "*) [ "$n" -lt "$hold" ] && held=yes ;;
      esac
      if [ "$held" = yes ]; then
        echo "GPU[$gpu] : VRAM Total Used Memory (B): 25165824000"
      else
        echo "GPU[$gpu] : VRAM Total Used Memory (B): 0"
      fi
    done
    ;;
  --showpidgpus)
    echo "GPU[pid]  Process Name                 GPU ID"
    for gpu in 0 1; do
      held=no
      case " $busy " in
        *" $gpu "*) [ "$n" -le "$hold" ] && held=yes ;;
      esac
      if [ "$held" = yes ]; then
        echo "| 4242     llama-server                  $gpu                              |"
      fi
    done
    ;;
esac
exit 0
"""


class CardsWaitTests(unittest.TestCase):
    """The wait's verdicts with a faked smi: the plan's three scenarios on both backends, the card filter,
    the unreadable smi, and the plan's named defaults."""

    @classmethod
    def setUpClass(cls):
        for backend, name in BACKENDS:
            d = WORK / f"{backend}-bin"
            d.mkdir(parents=True, exist_ok=True)
            script = d / name
            script.write_text(NVIDIA_FAKE if backend == "nvidia" else ROCM_FAKE)
            script.chmod(0o755)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(WORK, ignore_errors=True)

    def run_cli(self, backend: str, *args: str, hold: int = 0, busy: str = "0 1", fail: bool = False,
                cli_timeout: float = 90) -> subprocess.CompletedProcess:
        """The CLI against one fake: the state files rewritten fresh, the fake folder the ONLY thing on PATH
        (a real smi on the box cannot leak in), and the fake's own bash found through its shebang."""
        d = WORK / f"{backend}-bin"
        (d / "mcount").write_text("0\n")
        (d / "hold").write_text(f"{hold}\n")
        (d / "busy_gpus").write_text(f"{busy}\n")
        if fail:
            (d / "fail").write_text("yes\n")
        else:
            (d / "fail").unlink(missing_ok=True)     # (the state is fresh per run: no carry-over between tests)
        env = dict(os.environ, PATH=str(d))
        return subprocess.run([sys.executable, str(CARDS_PY), "wait", *args],
                              capture_output=True, text=True, env=env, timeout=cli_timeout)

    def test_empty_at_once(self):
        for backend, _name in BACKENDS:
            with self.subTest(backend=backend):
                r = self.run_cli(backend, "--poll-s", "0.1", "--timeout-s", "5", hold=0)
                self.assertEqual(0, r.returncode, r.stdout + r.stderr)
                self.assertIn("the cards are empty", r.stdout)

    def test_waits_then_empty(self):
        for backend, _name in BACKENDS:
            with self.subTest(backend=backend):
                t0 = time.monotonic()
                r = self.run_cli(backend, "--poll-s", "0.2", "--timeout-s", "30", hold=2)
                elapsed = time.monotonic() - t0
                self.assertEqual(0, r.returncode, r.stdout + r.stderr)
                self.assertIn("waiting for the cards to empty", r.stdout)
                self.assertGreaterEqual(elapsed, 0.3)      # (two held polls at 0.2 s: it really waited)

    def test_timeout_names_the_holder(self):
        for backend, _name in BACKENDS:
            with self.subTest(backend=backend):
                r = self.run_cli(backend, "--poll-s", "0.2", "--timeout-s", "2", hold=100000)
                self.assertEqual(1, r.returncode, r.stdout + r.stderr)
                for needle in ("4242", "llama-server", "24000", "fix:"):
                    self.assertIn(needle, r.stdout)

    def test_gpus_filter_ignores_other_cards(self):
        # (Paul's box: a holder on GPU 0 - his own - must not block --gpus 1; the same host with no --gpus
        # waits on every card the smi lists and times out on GPU 0)
        for backend, _name in BACKENDS:
            with self.subTest(backend=backend):
                r = self.run_cli(backend, "--gpus", "1", "--poll-s", "0.1", "--timeout-s", "5",
                                 hold=100000, busy="0")
                self.assertEqual(0, r.returncode, r.stdout + r.stderr)
                r = self.run_cli(backend, "--poll-s", "0.1", "--timeout-s", "1", hold=100000, busy="0")
                self.assertEqual(1, r.returncode, r.stdout + r.stderr)

    def test_unreadable_smi_is_not_empty(self):
        for backend, _name in BACKENDS:
            with self.subTest(backend=backend):
                r = self.run_cli(backend, "--poll-s", "0.1", "--timeout-s", "1", hold=0, fail=True)
                self.assertEqual(1, r.returncode, r.stdout + r.stderr)
                self.assertIn("did not answer", r.stdout)

    def test_plan_defaults(self):
        sig = inspect.signature(C.wait_cards_empty)
        self.assertIsNone(sig.parameters["gpus"].default)
        self.assertEqual(1024, sig.parameters["below_mib"].default)
        self.assertEqual(180, sig.parameters["timeout_s"].default)

    def test_no_smi_is_a_note(self):
        lines = []
        real_which = C.shutil.which
        C.shutil.which = lambda name: None
        try:
            rc = C.wait_cards_empty(out=lines.append)
        finally:
            C.shutil.which = real_which
        self.assertEqual(0, rc)
        self.assertTrue(any("NOTE" in line for line in lines), lines)


if __name__ == "__main__":
    unittest.main(verbosity=2)
