"""tools/test_docs_testing.py - the tester's checklist is there and reachable: docs/TESTING.md exists and carries the
round we ask for (the report, a bench per model, a long conversation near the context, a picture, the usual client
with a tool call and thinking, the failure lines - and the Windows and mixed-card parts), the README and SETUP.md
link it, the test-report issue template asks for the same fields, and the page's links resolve.

    python -m unittest tools.test_docs_testing -v
"""
from pathlib import Path
import re
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

PAGE = (ROOT / "docs" / "TESTING.md").read_text(encoding="utf-8")
TEMPLATE = (ROOT / ".github" / "ISSUE_TEMPLATE" / "test-report.md").read_text(encoding="utf-8")


def slug(h: str) -> str:
    return re.sub(r"[^a-z0-9 -]", "", h.lower().replace("`", "")).strip().replace(" ", "-")


class Docs(unittest.TestCase):
    def test_the_page_is_there_and_linked(self):
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        setup = (ROOT / "docs" / "SETUP.md").read_text(encoding="utf-8")
        self.assertIn("](docs/TESTING.md)", readme)             # (the README's Tested on sends the reader there)
        self.assertIn("](TESTING.md)", setup)                   # (and so does the setup guide)

    def test_the_page_carries_the_round(self):
        for part in ("## 1. The machine's report", "## 2. The speed, per model",
                     "## 3. Something long, near the context you chose", "## 4. One picture",
                     "## 5. The client you actually use", "## 6. When something fails",
                     "## Windows", "## Mixed-card machines"):
            self.assertIn(part, PAGE)
        for x in ("./saguaro.sh --report", "START-SAGUARO.bat --report", "./saguaro.sh --bench",
                  "saguaro-bench.txt", "drafting", "opencode", "Open WebUI", "tool call", "thinking",
                  "maya-setup.log", "saguaro-<model>.log", "~20", "systemd-oomd", "API key"):
            self.assertIn(x, PAGE)
        self.assertIn("K/V", PAGE)                              # (Qwen4 sets its context's K/V aside up front)
        # Windows: the --check output, the build log's FIRST errors, the page file / pinning
        for x in ("START-SAGUARO.bat --check", "build-engine.log", "Visual Studio", "CUDA", "page file", "pinned"):
            self.assertIn(x, PAGE.split("## Windows", 1)[1].split("## Mixed-card", 1)[0])
        mixed = PAGE.split("## Mixed-card machines", 1)[1]      # (mixed cards: the log's per-card lines)
        for x in ("per-card", "arch path", "split"):
            self.assertIn(x, mixed)

    def test_the_issue_template_asks_for_the_same(self):
        self.assertIn('name: "Test report"', TEMPLATE)
        for x in ("--report", "--bench", "long conversation", "picture", "tool calls", "thinking",
                  "maya-setup.log", "systemd-oomd", "START-SAGUARO.bat --check", "build-engine.log",
                  "Page file", "arch path"):
            self.assertIn(x, TEMPLATE)
        self.assertGreaterEqual(TEMPLATE.count("- [ ]"), 6)     # (one box per step of the round)
        self.assertNotIn("api_key", TEMPLATE)                   # (the page and the form both only warn about keys)

    def test_the_page_links_resolve(self):
        base = ROOT / "docs"
        for target in re.findall(r"\]\(([^)#\s]+)(?:#[^)]*)?\)", PAGE):
            if "://" in target:
                continue
            self.assertTrue((base / target).exists(), target)
        for page, anchor in re.findall(r"\]\(([^)#\s]+)#([^)\s]+)\)", PAGE):
            if "://" in page:
                continue
            text = (base / page).read_text(encoding="utf-8")
            self.assertIn(anchor, [slug(h) for h in re.findall(r"^#{1,4} (.+)$", text, re.M)], f"{page}#{anchor}")


if __name__ == "__main__":
    unittest.main()
