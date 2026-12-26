"""tools/test_model_pages.py - every model has a page, every page is linked, and every link in the pages works.

The README's top list and its "Tested on" table name the models; each one links to docs/models/<model>.md.
docs/MODELS.md points at the same pages. A page added without a README link (or a README row without a
page) fails here, as does a relative link or #anchor inside any model page that no longer resolves.

CPU only, no engine, no GPU: it reads README.md, docs/MODELS.md and docs/models/*.md and matches them.
Run: python -m unittest tools.test_model_pages -v
"""
from pathlib import Path
import re
import unittest

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text(encoding="utf-8")
MODELS = (ROOT / "docs" / "MODELS.md").read_text(encoding="utf-8")
PAGES_DIR = ROOT / "docs" / "models"


def slug(heading):
    """GitHub's anchor for a heading: lower-case, punctuation dropped, spaces to hyphens."""
    text = re.sub(r"<[^>]+>", "", heading).strip().lower()
    text = re.sub(r"[^\w\s-]", "", text, flags=re.UNICODE)
    return re.sub(r"\s+", "-", text)


def anchors_of(path):
    """The set of #anchors a Markdown file offers: its headings' slugs and any id="..." attributes."""
    found = {slug(m) for m in re.findall(r"^#{1,6}\s+(.+?)\s*#*$", path.read_text(encoding="utf-8"), re.M)}
    found |= set(re.findall(r'id="([^"]+)"', path.read_text(encoding="utf-8")))
    return found


def page_links(text):
    """Every link target in a page: Markdown ](target) and HTML href="target"."""
    return re.findall(r"\]\(([^)\s]+)\)", text) + re.findall(r'href="([^"]+)"', text)


def relative(target):
    return not target.startswith(("http://", "https://", "mailto:", "//"))


class ModelPages(unittest.TestCase):
    def test_every_model_of_the_readme_table_has_a_page(self):
        table = README.split("## Tested on", 1)[1]
        table = "\n".join(ln for ln in table.splitlines()[:40] if ln.startswith("|"))
        linked = set(re.findall(r'href="(docs/models/[^"]+\.md)"', table))
        self.assertTrue(linked, "README's 'Tested on' table links no model pages")
        for link in sorted(linked):
            self.assertTrue((ROOT / link).is_file(), f"README 'Tested on' links {link}, which does not exist")
        on_disk = {f"docs/models/{p.name}" for p in PAGES_DIR.glob("*.md")}
        self.assertEqual(linked, on_disk,
                         "README's 'Tested on' and docs/models/ differ: add the page or the table row")
        # (the top list carries the same models)
        top = README.split("## Tested on", 1)[0]
        self.assertEqual(set(re.findall(r'href="(docs/models/[^"]+\.md)"', top)), on_disk,
                         "README's top list does not link every model page")

    def test_every_page_is_linked_from_models_md(self):
        for page in sorted(PAGES_DIR.glob("*.md")):
            self.assertIn(f"](models/{page.name})", MODELS,
                          f"docs/MODELS.md does not link docs/models/{page.name}")

    def test_every_relative_link_and_anchor_in_the_pages_works(self):
        for page in sorted(PAGES_DIR.glob("*.md")):
            text = page.read_text(encoding="utf-8")
            for target in page_links(text):
                if not relative(target):
                    continue
                path_part, _, fragment = target.partition("#")
                dest = (page.parent / path_part).resolve() if path_part else page
                self.assertTrue(dest.is_file(), f"{page.name}: link {target} does not resolve")
                if fragment:
                    self.assertIn(fragment, anchors_of(dest),
                                  f"{page.name}: link {target} has no such anchor in {dest.relative_to(ROOT)}")


if __name__ == "__main__":
    unittest.main()
