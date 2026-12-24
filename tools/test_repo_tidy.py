"""tools/test_repo_tidy.py - no agent task files in the product tree: task reports (REPORT-/REVIEW-/PLAN-/FIX-REPORT/CARD-)
and scratch/ stay on the task branches.  ref/ is upstream's own reference code and stays.

    python -m unittest tools.test_repo_tidy -v
"""
from pathlib import Path
import re
import subprocess
import unittest

ROOT = Path(__file__).resolve().parents[1]
TASK = re.compile(r"(^|/)(REPORT-|REVIEW-|PLAN-|FIX-REPORT|CARD-)[^/]*\.md$|^scratch/")


class RepoTidy(unittest.TestCase):
    def test_no_task_files_tracked(self):
        try:
            out = subprocess.run(["git", "-C", str(ROOT), "ls-files"], capture_output=True, text=True, check=True).stdout
        except (OSError, subprocess.CalledProcessError):
            self.skipTest("not a git checkout")
        bad = [p for p in out.splitlines() if TASK.search(p)]
        self.assertEqual(bad, [], "agent task files in the tree - drop them at the merge")


if __name__ == "__main__":
    unittest.main()
