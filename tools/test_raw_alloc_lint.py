#!/usr/bin/env python3
"""tools/test_raw_alloc_lint.py - the MEM-1 / ARCH 5.1 raw-alloc lint (tools/lint/raw_alloc.py).

The lint passes on the repo (engines/qfn left the allowlist in P2: every allocation goes through
strata::mem_route; the src/ family trees hold their P7-port allowlist entries), a synthetic raw call
under engines/ or under src/ of a synthetic root fails it, the expiring allowlist turns a failure
into a pass (file or directory entry) and a malformed entry is an error, comments, strings, char
literals, decltype pointers and the route's own routed_* spellings never count, the fake backend's
own CUDA-name surface (src/gpu/fake/compat/) is exempt by design, and ARCH 5.1's seven tokens are
all in the list.  CPU only, no GPU, no engine.
"""
import os
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, ".."))
LINT = os.path.join(HERE, "lint", "raw_alloc.py")
ALLOW = os.path.join(HERE, "lint", "raw_alloc_allow.txt")
sys.path.insert(0, os.path.join(HERE, "lint"))

ARCH_51_TOKENS = {"cudaMalloc", "cuMemCreate", "cuMemMap", "hipMalloc", "hipHostMalloc",
                  "cudaHostRegister", "newBuffer"}


def run_lint(root=None, allowlist=None):
    cmd = [sys.executable, LINT]
    if root is not None:
        cmd.append(root)
    if allowlist is not None:
        cmd += ["--allowlist", allowlist]
    return subprocess.run(cmd, capture_output=True, text=True)


def write(repo, relpath, text):
    path = os.path.join(repo, relpath)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def write_allow(repo, text):
    path = os.path.join(repo, "allow.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    return path


class RawAllocLintTest(unittest.TestCase):
    def test_passes_on_the_repo(self):
        r = run_lint()
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def test_synthetic_violation_fails(self):
        with tempfile.TemporaryDirectory() as t:
            write(t, "engines/other/src/x.cpp", "void f() { void* p;\n  cudaMalloc(&p, 8); }\n")
            r = run_lint(t, os.path.join(t, "missing.txt"))
            self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
            self.assertIn("engines/other/src/x.cpp:2", r.stdout)
            self.assertIn("cudaMalloc", r.stdout)

    def test_synthetic_violation_under_src_fails(self):
        # p7-ling N3 and friends: the lint used to scan engines/ only, so a raw call under src/
        # never showed and the check passed wrongly on it.
        with tempfile.TemporaryDirectory() as t:
            write(t, "src/newdir/x.cpp", "void f() { void* p;\n  cudaHostAlloc(&p, 8, 0);\n}\n")
            r = run_lint(t, os.path.join(t, "missing.txt"))
            self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
            self.assertIn("src/newdir/x.cpp:2", r.stdout)
            self.assertIn("cudaHostAlloc", r.stdout)

    def test_fake_backend_compat_is_exempt_by_design(self):
        # src/gpu/fake/compat/ declares and defines the CUDA names for the fake backend - the
        # hip_compat/ reasoning (ARCH 17.1): the name mapping itself, not call sites.
        with tempfile.TemporaryDirectory() as t:
            write(t, "src/gpu/fake/compat/cuda_compat.cpp",
                  "cudaError_t cudaMalloc(void** devPtr, unsigned long long size);\n"
                  "cudaError_t cudaHostAlloc(void** p, unsigned long long s, unsigned f) {\n"
                  "  (void) devPtr; (void) p; (void) s; (void) f; return 0;\n}\n")
            r = run_lint(t, os.path.join(t, "missing.txt"))
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def test_file_entry_allows(self):
        with tempfile.TemporaryDirectory() as t:
            write(t, "engines/other/src/x.cpp", "void f() { void* p; cudaMalloc(&p, 8); }\n")
            allow = write_allow(t, "engines/other/src/x.cpp\tP7 port\tporting the engine\n")
            r = run_lint(t, allow)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def test_directory_entry_allows(self):
        with tempfile.TemporaryDirectory() as t:
            write(t, "engines/other/src/x.cpp", "void f() { void* p; hipHostMalloc(&p, 8, 0); }\n")
            allow = write_allow(t, "engines/other/\tP7 port\tporting the engine\n")
            r = run_lint(t, allow)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def test_malformed_entry_is_an_error(self):
        with tempfile.TemporaryDirectory() as t:
            write(t, "engines/other/src/x.cpp", "void f() { void* p; cudaMalloc(&p, 8); }\n")
            allow = write_allow(t, "engines/other/src/x.cpp\tP7 port\n")   # no reason
            r = run_lint(t, allow)
            self.assertEqual(r.returncode, 2, r.stdout + r.stderr)

    def test_comments_strings_literals_and_pointers_never_count(self):
        with tempfile.TemporaryDirectory() as t:
            write(t, "engines/other/src/x.cpp", "\n".join([
                "// cudaMalloc(&p, 8)",
                "/* hipHostMalloc(&p, 8, 0) */",
                'const char* s = "cuMemCreate";',
                "char c = '\\'';",
                "decltype(&cuMemMap) f = nullptr;",
                'resolve("newBuffer", g);',
                "strata::mem_route::routed_cudaMalloc(&p, 8);",
                "strata::mem_route::routed_hipMallocManaged(&p, 8, 0);",
                "",
            ]))
            r = run_lint(t, os.path.join(t, "missing.txt"))
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def test_qfn_left_the_allowlist(self):
        with open(ALLOW, encoding="utf-8") as f:
            for lineno, line in enumerate(f, 1):
                line = line.rstrip("\n")
                if not line.strip() or line.lstrip().startswith("#"):
                    continue
                parts = line.split("\t")
                self.assertEqual(len(parts), 3, f"{ALLOW}:{lineno}: path<TAB>phase<TAB>reason")
                self.assertFalse(parts[0].startswith("engines/qfn"),
                                 f"{ALLOW}:{lineno}: engines/qfn left the allowlist in P2 (MEM-1)")

    def test_arch_51_tokens_are_all_there(self):
        import raw_alloc
        self.assertTrue(ARCH_51_TOKENS <= set(raw_alloc.TOKENS),
                        f"missing: {ARCH_51_TOKENS - set(raw_alloc.TOKENS)}")


if __name__ == "__main__":
    unittest.main()