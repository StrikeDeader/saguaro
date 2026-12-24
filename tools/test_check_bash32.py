"""tools/test_check_bash32.py - the bash 3.2 guard (tools/check_bash32.py) must fail on every bash-4-only shape
the card scripts must not carry, leave the 3.2-safe forms and whole-line comments alone, and hold the tree itself
clean - the two scripts the g3-baseline-tag-build review named (ik2_kv_start.sh's declare -A, lost_read.sh's
mapfile) are rewritten to 3.2-safe forms and stay that way.  Mini repos under the ignored scratch/; no shell is
run, no GPU.

    python -m unittest tools.test_check_bash32 -v
"""
import io
import shutil
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_bash32 as C  # noqa: E402

REPO = Path(__file__).resolve().parents[1]


def _scratch_root():
    """Temp trees stay under the worktree's git-ignored scratch/ (the house rule), never the system temp."""
    scratch = REPO / "scratch"
    scratch.mkdir(exist_ok=True)
    return Path(tempfile.mkdtemp(prefix="bash32-", dir=str(scratch)))


# the shapes that stop bash 3.2 (the Mac's /bin/bash): one line per shape, each on its own
OFFENDERS = (
    "declare -A PLACEMENT KVGI\n",
    "    local -n ref=$1\n",
    "    typeset -g GLOBAL_ONE=1\n",
    "x=${y,,}\n",
    "x=${y^^}\n",
    "x=${y,PATTERN}\n",
    "mapfile -t ARR < <(seq 3)\n",
    "readarray -t ARR < <(seq 3)\n",
    "cmd &> out.log\n",
    "cmd &>> out.log\n",
    "a |& b\n",
    "coproc CAT { cat; }\n",
    "shopt -s globstar\n",
    "wait -n\n",
    "t=$EPOCHREALTIME\n",
    "t=${EPOCHSECONDS}\n",
    "p=$BASHPID\n",
    "n=${arr[-1]}\n",
    "q=${x@Q}\n",
    "if [[ -v arr[0] ]]; then :; fi\n",
)

# the 3.2-safe forms the card scripts do carry (layer_pause.sh's read loop, ik2_kv_start.sh's scalars, and the
# ordinary expansions): none of them is an offender
SAFE = (
    "#!/usr/bin/env bash\n"
    "set -eu\n"
    "# declare -A NOPE - a whole-line comment names the shape: prose, no offender\n"
    "# mapfile -t ARR too\n"
    "declare -a IDX=(1 2 3)\n"
    "declare -r CONST=1\n"
    "local i=0\n"
    'echo "${y:-d}" "${y#pre}" "${y%suf}" "${y/pat/rpl}" "${#IDX[@]}" "${IDX[@]:1:2}" "${!IDX[@]}"\n'
    "while IFS= read -r line || [ -n \"$line\" ]; do ARR[$n]=\"$line\"; n=$((n + 1)); done < <(seq 3)\n"
    "cmd 2>&1 > out.log\n"
    "cmd > out.log 2>&1\n"
    "a && b > c\n"
    "for p in $(seq 1 3); do kill \"$p\" 2>/dev/null || true; done\n"
    "wait \"$PID\"\n"
    "if [ \"$x\" != \"$(echo \"$LIST\" | cut -d' ' -f1)\" ]; then :; fi\n"
    "PLACEMENT=- ; GROWABLE=no ; [ -n \"$PLACEMENT\" ] || PLACEMENT=-\n"
)


class Bash32(unittest.TestCase):
    def repo(self, scripts):
        d = _scratch_root()
        self.addCleanup(shutil.rmtree, d, ignore_errors=True)
        (d / "tools/card_tests/harness").mkdir(parents=True)
        for name, text in scripts.items():
            (d / "tools/card_tests" / name).write_text(text, encoding="utf-8")
        return d

    def test_the_tree_is_clean(self):
        found, n = C.scan(REPO)
        self.assertEqual(found, [], str(found))
        self.assertGreaterEqual(n, 17)          # (the card scripts today: 16 top level + harness/win4.sh)

    def test_the_two_rewritten_scripts_stay_clean(self):
        for name in ("ik2_kv_start.sh", "lost_read.sh", "layer_pause.sh"):
            text = (REPO / "tools/card_tests" / name).read_text(encoding="utf-8")
            self.assertEqual(C.scan_text(text), [], name)

    def test_every_shape_fails(self):
        for shape in OFFENDERS:
            root = self.repo({"probe.sh": "#!/usr/bin/env bash\n" + shape})
            found, _ = C.scan(root)
            self.assertEqual(len(found), 1, f"{shape!r} -> {found}")
            self.assertIn("probe.sh", found[0][0].as_posix())

    def test_harness_scripts_are_scanned_too(self):
        root = self.repo({"harness/win4.sh": "mapfile -t ARR < <(seq 1)\n"})
        found, n = C.scan(root)
        self.assertEqual((len(found), n), (1, 1))

    def test_the_safe_forms_pass(self):
        root = self.repo({"safe.sh": SAFE})
        found, _ = C.scan(root)
        self.assertEqual(found, [], str(found))

    def test_a_whole_line_comment_is_no_offender_but_code_after_one_is(self):
        root = self.repo({"c.sh": "# declare -A NOPE\nmapfile -t ARR < <(seq 1)\n"})
        found, _ = C.scan(root)
        self.assertEqual([(p.name, line) for p, line, _ in found], [("c.sh", 2)])

    def test_main_exit_code(self):
        root = self.repo({"probe.sh": "mapfile -t ARR < <(seq 1)\n"})
        argv, sys.argv = sys.argv, ["check_bash32.py", str(root)]
        try:
            out = io.StringIO()
            with redirect_stdout(out):
                rc = C.main()
            self.assertEqual(rc, 1)
            self.assertIn("FAIL:", out.getvalue())
        finally:
            sys.argv = argv
        root = self.repo({"safe.sh": SAFE})
        argv, sys.argv = sys.argv, ["check_bash32.py", str(root)]
        try:
            out = io.StringIO()
            with redirect_stdout(out):
                rc = C.main()
            self.assertEqual(rc, 0)
            self.assertIn("clean:", out.getvalue())
        finally:
            sys.argv = argv


if __name__ == "__main__":
    unittest.main()
