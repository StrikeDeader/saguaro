"""tools/test_layering.py - CPU tests for the ARCH layering lint (tools/lint/layering.py).

Tiny fake trees under scratch/ (the repo's temp folder, gitignored; the system temp dir when
scratch/ cannot be made): one tree with a known set of violated edges and one clean tree.
Rules checked here, mirroring the lint's table:

- C++ layer classification: the directory prefixes (families src/{ds4,...,metal}, runtime
  include/saguaro + src + runtime + engines/qfn, kernels, platform, artifact, tests), the test-name
  rule for implementation files only (test_*, *_test, *_parity, *_bench, *_stress) so a shipped
  header with a test word (src/ling/ling_parity.hpp) stays in its directory's layer;
- the C++ direction rule: a file may include its own layer or one below (tests > families >
  runtime > kernels > platform > artifact), an upward edge is a violation;
- include resolution: relative to the includer, then the include roots, then a unique
  basename preferring the includer's tree; ambiguous and unresolvable are skipped and
  counted; angle-bracket includes are not scanned;
- Python layer classification and the module registry (serve -> server,
  engines/qfn/strata_control -> engine, tools/*.py and tools/* packages -> tools and the
  tools/ folder's own head name -> tools, top-level *.py -> root, test_*.py -> tests), every
  name on an `import a, b` line counted, relative imports skipped, stdlib/third-party skipped;
- the Python rule: serve/ imports nothing outside itself; tools/ and root/ may import it;
- warn-only: main() returns 0 with violations, on a clean tree, and with --rules/--detail.

CPU only: no GPU, no engine, no build, no network. Run: python3 tools/test_layering.py
"""
from __future__ import annotations

import importlib.util
import io
import shutil
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SCRATCH = REPO / "scratch"
_LINTER = Path(__file__).resolve().parent / "lint" / "layering.py"
_spec = importlib.util.spec_from_file_location("layering_under_test", _LINTER)
L = importlib.util.module_from_spec(_spec)
sys.modules["layering_under_test"] = L    # (dataclasses looks the module up by name)
_spec.loader.exec_module(L)

# One fake tree with a known violation set. Every edge that is NOT in EXPECTED_VIOLATIONS
# below is an edge the lint must leave alone (same layer or downward).
FAKE_FILES = {
    "include/saguaro/kernels/kk.hpp": "#pragma once\n",
    "include/saguaro/core/rc.hpp": "#pragma once\n",
    "include/saguaro/platform/pp.hpp": "#pragma once\n",
    "include/saguaro/artifact/aa.hpp": "#pragma once\n",
    "include/saguaro/kernels/up.hpp": '#include "saguaro/core/rc.hpp"\n',
    "include/saguaro/kernels/fam.hpp": '#include "../../../src/ds4/ds4_kern.cuh"\n',
    "include/saguaro/core/rev.hpp": '#include "saguaro/kernels/kk.hpp"\n',
    "include/saguaro/core/tofam.hpp": '#include "ds4_kern.cuh"\n',
    "include/saguaro/platform/up.hpp": '#include "saguaro/core/rc.hpp"\n',
    "include/saguaro/artifact/up.hpp": '#include "saguaro/platform/pp.hpp"\n',
    "src/ds4/ds4_main.cpp": '#include "saguaro/core/rc.hpp"\n#include "saguaro/kernels/kk.hpp"\n',
    "src/ds4/ds4_kern.cuh": "#pragma once\n",
    "src/ds4/ds4_test.cpp": '#include "saguaro/core/rc.hpp"\n',
    "src/ds4/ds4_parity.hpp": "#pragma once\n",
    "src/kernels/kt.cpp": '#include "saguaro/artifact/aa.hpp"\n',
    "src/core/ct.cpp": '#include "saguaro/kernels/kk.hpp"\n',
    "src/core/ct_parity.hpp": "#pragma once\n",
    "tests/t_test.cpp": '#include "saguaro/core/rc.hpp"\n#include <cuda_runtime.h>\n#include "nope_xyz_header.h"\n',
    "engines/qfn/include/saguaro_qfn/core/qc.hpp": "#pragma once\n",
    "engines/qfn/src/kernels/qk.cu": '#include "saguaro_qfn/core/qc.hpp"\n',
    "engines/qfn/src/ngram/nn.cpp": '#include "saguaro_qfn/core/qc.hpp"\n',
    "serve/__init__.py": "",
    "serve/helper.py": "X = 1\n",
    "serve/srv.py": "import json\nimport serve.helper\nimport mymod\nimport rootmod\nfrom strata_control import procs\n",
    "serve/test_srv.py": "import mymod\n",
    "tools/mymod.py": "import rootmod\nimport pkgmod\nfrom serve import helper\n",
    "tools/pkgmod/__init__.py": "",
    "tools/test_tools.py": "from serve import srv\n",
    "rootmod.py": "import mymod\nimport pkgmod\nfrom serve import helper\n",
    "engines/qfn/strata_control/__init__.py": "",
    "engines/qfn/strata_control/procs.py": "import os\n",
    "engines/qfn/strata_control/cons.py": "from strata_control import procs\nfrom . import procs\n",
    "engines/qfn/tools/devtool.py": "import rootmod\n",
}

EXPECTED_VIOLATIONS = [
    ("include", "kernels", "runtime", "include/saguaro/kernels/up.hpp", "include/saguaro/core/rc.hpp"),
    ("include", "kernels", "runtime", "engines/qfn/src/kernels/qk.cu", "engines/qfn/include/saguaro_qfn/core/qc.hpp"),
    ("include", "kernels", "families", "include/saguaro/kernels/fam.hpp", "src/ds4/ds4_kern.cuh"),
    ("include", "runtime", "families", "include/saguaro/core/tofam.hpp", "src/ds4/ds4_kern.cuh"),
    ("include", "platform", "runtime", "include/saguaro/platform/up.hpp", "include/saguaro/core/rc.hpp"),
    ("include", "artifact", "platform", "include/saguaro/artifact/up.hpp", "include/saguaro/platform/pp.hpp"),
    ("import", "server", "tools", "serve/srv.py", "mymod"),
    ("import", "server", "root", "serve/srv.py", "rootmod"),
    ("import", "server", "engine", "serve/srv.py", "strata_control"),
]

EXPECTED_COUNTS = {
    ("kernels", "runtime"): 2,
    ("kernels", "families"): 1,
    ("runtime", "families"): 1,
    ("platform", "runtime"): 1,
    ("artifact", "platform"): 1,
    ("server", "tools"): 1,
    ("server", "root"): 1,
    ("server", "engine"): 1,
}

# A tree with no edge against the table: families -> runtime/kernels, runtime -> kernels,
# kernels -> artifact, server -> server, tools -> server, root -> tools, engine -> engine.
CLEAN_FILES = {
    "src/ds4/m.cpp": '#include "saguaro/core/r.hpp"\n#include "saguaro/kernels/k.hpp"\n',
    "include/saguaro/core/r.hpp": '#include "saguaro/kernels/k.hpp"\n',
    "include/saguaro/kernels/k.hpp": '#include "saguaro/artifact/a.hpp"\n',
    "include/saguaro/artifact/a.hpp": "#pragma once\n",
    "serve/__init__.py": "",
    "serve/s.py": "import serve.t\n",
    "serve/t.py": "",
    "tools/m.py": "from serve import s\n",
    "root.py": "import m\n",
    "engines/qfn/strata_control/__init__.py": "",
    "engines/qfn/strata_control/e.py": "",
}


class FakeTreeCase(unittest.TestCase):
    def setUp(self):
        try:
            SCRATCH.mkdir(parents=True, exist_ok=True)
            self.root = Path(tempfile.mkdtemp(prefix="layering-fake-", dir=SCRATCH))
        except OSError:
            self.root = Path(tempfile.mkdtemp(prefix="layering-fake-"))

    def tearDown(self):
        shutil.rmtree(self.root, ignore_errors=True)

    def build(self, files):
        for rel, text in files.items():
            p = self.root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(text, encoding="utf-8")
        return self.root


class TestClassification(FakeTreeCase):
    def test_cpp_layer_by_directory(self):
        self.assertEqual(L.cpp_layer("src/ds4/x.cpp"), "families")
        self.assertEqual(L.cpp_layer("src/hy4/x.cpp"), "families")
        self.assertEqual(L.cpp_layer("src/ik2/x.cu"), "families")
        self.assertEqual(L.cpp_layer("src/ling/x.cpp"), "families")
        self.assertEqual(L.cpp_layer("src/mm3/x.cpp"), "families")
        self.assertEqual(L.cpp_layer("src/metal/x.cpp"), "families")
        self.assertEqual(L.cpp_layer("include/saguaro/kernels/x.hpp"), "kernels")
        self.assertEqual(L.cpp_layer("src/kernels/cpu/x.cpp"), "kernels")
        self.assertEqual(L.cpp_layer("engines/qfn/src/kernels/cuda/x.cu"), "kernels")
        self.assertEqual(L.cpp_layer("engines/qfn/include/saguaro_qfn/kernels/x.hpp"), "kernels")
        self.assertEqual(L.cpp_layer("include/saguaro/platform/x.hpp"), "platform")
        self.assertEqual(L.cpp_layer("engines/qfn/src/platform/x.hpp"), "platform")
        self.assertEqual(L.cpp_layer("include/saguaro/artifact/x.hpp"), "artifact")
        self.assertEqual(L.cpp_layer("engines/qfn/include/saguaro_qfn/artifact/x.hpp"), "artifact")
        self.assertEqual(L.cpp_layer("include/saguaro/core/x.hpp"), "runtime")
        self.assertEqual(L.cpp_layer("src/core/x.cpp"), "runtime")
        self.assertEqual(L.cpp_layer("src/program/generate.cpp"), "runtime")
        self.assertEqual(L.cpp_layer("engines/qfn/src/core/x.cpp"), "runtime")
        self.assertEqual(L.cpp_layer("engines/qfn/include/saguaro_qfn/program/x.hpp"), "runtime")
        self.assertEqual(L.cpp_layer("engines/qfn/metal/src/engine/x.cpp"), "runtime")
        # runtime/ is a classified layer, not skipped (p8-artifact-source N2).
        self.assertEqual(L.cpp_layer("runtime/mem/x.hpp"), "runtime")
        self.assertEqual(L.cpp_layer("runtime/wire/wire_gen.cpp"), "runtime")
        # ...but a test-named implementation file inside it is still tests (stem rule).
        self.assertEqual(L.cpp_layer("runtime/tests/p3_scenarios_test.cpp"), "tests")
        self.assertEqual(L.cpp_layer("tests/x.cpp"), "tests")
        self.assertEqual(L.cpp_layer("bench/x.cu"), "tests")
        self.assertEqual(L.cpp_layer("engines/qfn/tests/x.cpp"), "tests")
        self.assertEqual(L.cpp_layer("engines/qfn/metal/probe/x.cpp"), "tests")
        self.assertEqual(L.cpp_layer("tools/llm_logits_dump.cpp"), "tests")
        self.assertEqual(L.cpp_layer("engines/qfn/tools/vision/x.cpp"), "tests")
        self.assertIsNone(L.cpp_layer("README.md"))

    def test_cpp_test_names_are_impl_files_only(self):
        self.assertEqual(L.cpp_layer("src/kernels/sampler_parity.cpp"), "tests")
        self.assertEqual(L.cpp_layer("engines/qfn/src/core/conversation_cache_test.cpp"), "tests")
        self.assertEqual(L.cpp_layer("src/core/glm_model_test.cpp"), "tests")
        self.assertEqual(L.cpp_layer("tools/test_metal_alloc_free_blocks.c"), "tests")
        self.assertEqual(L.cpp_layer("engines/qfn/src/ngram/ple_reader_stress.cpp"), "tests")
        self.assertEqual(L.cpp_layer("src/kernels/b6_mmvq_bench.cpp"), "tests")
        # A shipped header whose name ends in a test word stays in its directory's layer.
        self.assertEqual(L.cpp_layer("src/ling/ling_parity.hpp"), "families")
        self.assertEqual(L.cpp_layer("src/core/ct_parity.hpp"), "runtime")
        self.assertEqual(L.cpp_layer("include/saguaro/kernels/glm_expert_bench.hpp"), "kernels")
        # A test header inside a tests directory is still tests (directory rule).
        self.assertEqual(L.cpp_layer("engines/qfn/metal/tests/coop_probe.h"), "tests")

    def test_py_layer(self):
        self.assertEqual(L.py_layer("serve/srv.py"), "server")
        self.assertEqual(L.py_layer("serve/test_srv.py"), "tests")
        self.assertEqual(L.py_layer("tools/mymod.py"), "tools")
        self.assertEqual(L.py_layer("tools/test_tools.py"), "tests")
        self.assertEqual(L.py_layer("tools/card_tests/cardrun.py"), "tools")
        self.assertEqual(L.py_layer("rootmod.py"), "root")
        self.assertEqual(L.py_layer("engines/qfn/strata_control/procs.py"), "engine")
        self.assertEqual(L.py_layer("engines/qfn/tools/devtool.py"), "tests")
        self.assertEqual(L.py_layer("engines/qfn/metal/tools/x.py"), "tests")
        self.assertEqual(L.py_layer("bench/x.py"), "tests")
        self.assertEqual(L.py_layer("tests/x.py"), "tests")
        self.assertEqual(L.py_layer("cmake/x.py"), "tests")

    def test_module_registry(self):
        root = self.build(FAKE_FILES)
        reg = L.build_module_registry(root)
        self.assertEqual(reg["serve"], "server")
        self.assertEqual(reg["strata_control"], "engine")
        self.assertEqual(reg["mymod"], "tools")
        self.assertEqual(reg["pkgmod"], "tools")
        self.assertEqual(reg["rootmod"], "root")
        # The folder's own head name is a module too (p1-layering-lint NIT-3):
        # `from tools import engine_lines` / `import tools.lint.x` must resolve.
        self.assertEqual(reg["tools"], "tools")


class TestIncludeResolution(FakeTreeCase):
    def test_relative_root_fallback_ambiguous_unresolved(self):
        import os
        root = self.build({
            "src/core/ct2.hpp": "#pragma once\n",
            "src/ds4/a.cpp": '#include "../core/ct2.hpp"\n',
            "src/deep/dup.hpp": "#pragma once\n",
            "engines/qfn/include/saguaro_qfn/deep/dup.hpp": "#pragma once\n",
            "include/saguaro/core/rc.hpp": "#pragma once\n",
        })
        files = list(L.iter_source_files(root, L.CPP_SOURCE_EXTS))
        bidx = {}
        for rel in files:
            bidx.setdefault(os.path.basename(rel), []).append(rel)
        # Relative to the includer.
        self.assertEqual(L.resolve_include("../core/ct2.hpp", "src/ds4/a.cpp", bidx, root),
                         ("src/core/ct2.hpp", "relative"))
        # An include root (the maya/... form).
        self.assertEqual(L.resolve_include("saguaro/core/rc.hpp", "src/ds4/a.cpp", bidx, root),
                         ("include/saguaro/core/rc.hpp", "root"))
        # Unique basename fallback.
        self.assertEqual(L.resolve_include("dup.hpp", "src/core/x.hpp", bidx, root)[0], "src/deep/dup.hpp")
        # Ambiguous: two matches, none in the includer's tree.
        t, how = L.resolve_include("dup.hpp", "include/saguaro/core/x.hpp", bidx, root)
        self.assertEqual((t, how), (None, "ambiguous"))
        # The includer's tree breaks the tie.
        t, how = L.resolve_include("dup.hpp", "engines/qfn/src/core/x.hpp", bidx, root)
        self.assertEqual((t, how), ("engines/qfn/include/saguaro_qfn/deep/dup.hpp", "fallback"))
        # Unresolvable.
        self.assertEqual(L.resolve_include("nope_xyz.h", "src/core/x.hpp", bidx, root), (None, "unresolved"))


class TestScan(FakeTreeCase):
    def test_fake_tree_violations(self):
        root = self.build(FAKE_FILES)
        res = L.scan_tree(root)
        got = sorted((v.kind, v.from_layer, v.to_layer, v.src, v.target) for v in res.violations)
        self.assertEqual(got, sorted(EXPECTED_VIOLATIONS))
        self.assertEqual(res.counts(), EXPECTED_COUNTS)
        # Scan stats: the angle-bracket include is not scanned, the unknown quoted one is.
        self.assertEqual(res.cpp_files, 21)
        self.assertEqual(res.py_files, 12)
        self.assertEqual(res.includes_seen, 15)
        self.assertEqual(res.includes_unresolved, 1)
        self.assertEqual(res.includes_ambiguous, 0)
        self.assertEqual(res.imports_seen, 16)
        self.assertEqual(res.imports_in_tree, 14)

    def test_clean_tree_has_no_violations(self):
        root = self.build(CLEAN_FILES)
        res = L.scan_tree(root)
        self.assertEqual(res.violations, [])
        self.assertEqual(res.counts(), {})

    def test_warn_only_exit_zero_and_flags(self):
        dirty = self.build(FAKE_FILES)
        with redirect_stdout(io.StringIO()):
            self.assertEqual(L.main([str(dirty)]), 0)      # violations, still 0
            clean_root = self.build(CLEAN_FILES)
            self.assertEqual(L.main([str(clean_root)]), 0)
        buf = io.StringIO()
        with redirect_stdout(buf):
            self.assertEqual(L.main(["--rules"]), 0)
        out = buf.getvalue()
        self.assertIn("C++ layers", out)
        self.assertIn("server   may import: server", out)
        buf = io.StringIO()
        with redirect_stdout(buf):
            self.assertEqual(L.main(["--detail", str(dirty)]), 0)
        out = buf.getvalue()
        self.assertIn("details:", out)
        self.assertIn("include/saguaro/kernels/up.hpp:1 -> include/saguaro/core/rc.hpp", out)
        self.assertIn("serve/srv.py:3 -> mymod", out)


class TestImportNamesAndRuntimeScan(FakeTreeCase):
    """p1-layering-lint NIT-1/NIT-3 + p8-artifact-source N2: `import a, b` counts both names
    (not just the first), the registered folders' own head name resolves (`from tools import x`),
    and runtime/ files are classified and scanned instead of skipped without a word."""

    def test_comma_imports_tools_head_and_runtime_edges(self):
        root = self.build({
            "serve/__init__.py": "",
            # A trailing comment must not leak into the module names.
            "serve/s.py": "import aaa, bbb  # trailing comment\nfrom tools import ccc\n",
            "aaa.py": "",
            "tools/bbb.py": "",
            "tools/ccc.py": "",
            # runtime/ has no CPP_DIR_RULES entry before the fix -> this file was skipped.
            "runtime/mem/r.hpp": '#include "../../../src/ds4/ds4_kern.cuh"\n',
            "src/ds4/ds4_kern.cuh": "#pragma once\n",
        })
        res = L.scan_tree(root)
        expected = [
            ("include", "runtime", "families", "runtime/mem/r.hpp", 1, "src/ds4/ds4_kern.cuh"),
            ("import", "server", "root", "serve/s.py", 1, "aaa"),
            ("import", "server", "tools", "serve/s.py", 1, "bbb"),
            ("import", "server", "tools", "serve/s.py", 2, "tools"),
        ]
        got = sorted((v.kind, v.from_layer, v.to_layer, v.src, v.line, v.target)
                     for v in res.violations)
        self.assertEqual(got, sorted(expected))
        # Both names on the comma line counted (was 1), plus the from-import: 3 in-tree names.
        self.assertEqual(res.imports_seen, 3)
        self.assertEqual(res.imports_in_tree, 3)


if __name__ == "__main__":
    unittest.main()