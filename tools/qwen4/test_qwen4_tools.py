"""tools/qwen4/test_qwen4_tools.py - the synthetic Qwen4 generator and the cross-check script, CPU only: a tiny file
of the full layout reads back (geometry keys, every tensor's size), the template copy keeps the tokenizer, the
cross-check's dry run and its row comparison."""
from __future__ import annotations

import io
import pathlib
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest import mock

import numpy as np

import importlib.util

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import crosscheck  # noqa: E402
import make_synthetic as ms  # noqa: E402

_ROOT = HERE.parents[1]
if str(_ROOT) not in sys.path:
    sys.path.append(str(_ROOT))
from tools import engine_lines  # noqa: E402

# engines/qfn's reader (qfn_gguf_reader.py, its own name since the clash with tools/gguf_reader.py ended): loaded by
# file location, so engines/qfn/tools never goes on sys.path - its other modules (iq_pack.py, strata_tokenizer.py)
# would shadow the tools' ones for the rest of the suite
_spec = importlib.util.spec_from_file_location("qfn_gguf_reader",
                                               HERE.parents[1] / "engines" / "qfn" / "tools" / "qfn_gguf_reader.py")
_qfn_reader = sys.modules["qfn_gguf_reader"] = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_qfn_reader)
GGUFFile = _qfn_reader.GGUFFile


class Synthetic(unittest.TestCase):
    def test_tiny_reads_back(self):
        with tempfile.TemporaryDirectory() as d, redirect_stdout(io.StringIO()):
            p = ms.write(pathlib.Path(d), ms.Dims(True), None, 1, 0.5, False)
            f = GGUFFile(p)
        m = f.metadata
        self.assertEqual(m["general.architecture"], "qwen4exp")
        self.assertEqual(m["qwen4exp.attention.indexer.key_length"], 256)
        self.assertEqual(m["qwen4exp.ple.layers"], [1])
        self.assertEqual(len(m["qwen4exp.ple.head_vocab_sizes"]), 16)
        self.assertEqual(m["qwen4exp.ple.head_offsets"][1], m["qwen4exp.ple.head_vocab_sizes"][0])
        names = {t.name: t for t in f.tensors}
        self.assertIn("blk.3.indexer.q_proj.weight", names)
        self.assertEqual(names["blk.3.indexer.q_proj.weight"].shape, [256, 4 * 256])
        self.assertIn("blk.1.ple_key.weight", names)
        self.assertNotIn("blk.0.attn_q.weight", names)
        for t in f.tensors:
            self.assertIsNotNone(t.expected_bytes(), t.name)
        offs = sorted(t.offset for t in f.tensors)
        self.assertTrue(all(o % 32 == 0 for o in offs))

    def test_template_keeps_the_tokenizer(self):
        with tempfile.TemporaryDirectory() as d, redirect_stdout(io.StringIO()):
            tpl = ms.write(pathlib.Path(d) / "a", ms.Dims(True), None, 1, 0.5, False)
            p = ms.write(pathlib.Path(d) / "b", ms.Dims(True), tpl, 2, 0.5, False)
            f = GGUFFile(p)
        self.assertEqual(len(f.metadata["tokenizer.ggml.tokens"]), 512)
        self.assertEqual(f.metadata["qwen4exp.expert_count"], 16)

    def test_mtp_block(self):
        with tempfile.TemporaryDirectory() as d, redirect_stdout(io.StringIO()):
            p = ms.write(pathlib.Path(d), ms.Dims(True), None, 1, 0.5, False, mtp=True)
            f = GGUFFile(p)
        self.assertEqual(f.metadata["qwen4exp.block_count"], 9)
        self.assertEqual(f.metadata["qwen4exp.nextn_predict_layers"], 1)
        self.assertEqual(len(f.metadata["qwen4exp.attention.compress_ratios"]), 9)
        names = {t.name: t for t in f.tensors}
        self.assertEqual(names["blk.8.nextn.eh_proj.weight"].shape, [512, 256])
        self.assertEqual(names["blk.8.nextn.hnorm.weight"].shape, [256, 4])
        self.assertIn("blk.8.indexer.q_proj.weight", names)

    def test_full_size_dry_run(self):
        out = io.StringIO()
        with redirect_stdout(out), mock.patch.object(ms, "read_template_kv", return_value=[]):
            ms.write(pathlib.Path("/nonexistent"), ms.Dims(False), pathlib.Path("/x.gguf"), 1, 0.5, True)
        self.assertIn("48 layers, hidden 2560, indexer 16 x 256, 512 experts top-10", out.getvalue())


class Crosscheck(unittest.TestCase):
    def test_referee(self):
        rng = np.random.default_rng(1)
        ref = rng.normal(size=(4, 50)).astype(np.float32)
        near = ref + 0.01 * rng.normal(size=ref.shape).astype(np.float32)
        far = ref + 1.0 * rng.normal(size=ref.shape).astype(np.float32)
        c_near, c_far = crosscheck.referee(ref, near), crosscheck.referee(ref, far)
        self.assertEqual(c_near["rows"], 4)
        self.assertLess(c_near["kl_mean"], 1e-3)
        self.assertTrue(crosscheck.referee_ok(c_near))
        self.assertFalse(crosscheck.referee_ok(c_far))

    def test_compiled_command_is_pinned(self):
        a = mock.Mock(model=pathlib.Path("/m/x.gguf"), pack=pathlib.Path("/p"), qfn=pathlib.Path("qfn"), gen=4, pcie_frac=0.3, expert_profile=pathlib.Path("/w/prof.bin"),
                      run_profile=pathlib.Path("/w/prof-run.bin"))
        qfn = crosscheck.commands(a, [1, 2, 3], pathlib.Path("b"))
        self.assertEqual(qfn[qfn.index("--pcie-frac") + 1], "0.3")
        self.assertEqual(qfn[qfn.index("--adapt-swaps") + 1], "0")
        self.assertEqual(qfn[qfn.index("--expert-profile") + 1], str(a.run_profile),
                         "the compiled run reads the per-run profile, not the one it was handed")

    def test_dry_run(self):
        out = io.StringIO()
        argv = ["crosscheck.py", "--model", "/m/x.gguf", "--pack", "/nonexistent/pack", "--dry-run", "--lens", "8,2100",
                "--mtp", "--llama", "/l/llm_logits_dump"]
        with mock.patch.object(sys, "argv", argv), redirect_stdout(out):
            self.assertEqual(crosscheck.main(), 0)
        s = out.getvalue()
        self.assertIn("iq_pack.py", s)
        self.assertIn("--dump-logits", s)
        self.assertIn("2100 ids", s)
        self.assertIn("mtp_from_gguf.py", s)


class EngineRule(unittest.TestCase):
    """crosscheck.qfn_args_problem mirrors the engine's native-pack rule (models/qfn/qfn_engine.cpp); the rule's line must still be the one mirrored."""
    def test_the_rule_is_the_engines(self):
        """(was a pin over generate.cpp's native-pack rule line; P1 item 7: it runs the engine's own condition.)

        The engine's native-pack refusal, host-compiled and run (CPU only, no engine build): a native pack is
        refused when --native is missing, --spec is below 2, --keep-canonical is on, or --prefill is not a positive
        chunk for a prompt of more than one token - and accepted for the complete command.  These are the cases
        crosscheck.qfn_args_problem (the mirror, driven by test_the_commands_pass_it below) answers the same way."""
        if engine_lines.compiler() is None:
            self.skipTest("a host C++ compiler is needed")
        src = (HERE.parents[1] / "models" / "qfn" / "qfn_engine.cpp").read_text(encoding="utf-8")
        cond = engine_lines.between(src, "o.native_preset.empty() || o.spec", "o.tokens.size() > 1)")
        fixture = r'''
#include <cstdio>
#include <string>
#include <vector>
struct Opts { std::string native_preset = "SHARD1"; int spec = 4; bool keep_canonical = false;
              int prefill_chunk = 4096; std::vector<int> tokens{1, 2, 3}; };
static int bad = 0;
static void check(const Opts& o, bool expect_refuse, const char* name) {
    const bool refuse = COND;
    if (refuse != expect_refuse) {
        std::fprintf(stderr, "%s: refuse=%d expected %d\n", name, refuse, expect_refuse);
        ++bad;
    }
}
int main() {
    Opts good;                       check(good, false, "the complete native-pack command");
    Opts no_native;   no_native.native_preset = "";      check(no_native, true, "--native missing");
    Opts low_spec;    low_spec.spec = 1;                 check(low_spec, true, "--spec below 2");
    Opts canonical;   canonical.keep_canonical = true;   check(canonical, true, "--keep-canonical on");
    Opts no_chunk;    no_chunk.prefill_chunk = 0;        check(no_chunk, true, "--prefill not a chunk, several tokens");
    Opts one_token;   one_token.prefill_chunk = 0; one_token.tokens = {1};
                                                       check(one_token, false, "no --prefill, a single token");
    Opts chunked;     chunked.prefill_chunk = 4096;      check(chunked, false, "--prefill a chunk, several tokens");
    return bad == 0 ? 0 : 1;
}
'''.replace("COND", cond)
        run = engine_lines.run_fixture(fixture)
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)

    def test_the_commands_pass_it(self):
        a = mock.Mock(model=pathlib.Path("/m/x.gguf"), pack=pathlib.Path("/p"), qfn=pathlib.Path("qfn"), gen=4)
        qfn = crosscheck.commands(a, [1, 2, 3], pathlib.Path("b"))
        self.assertEqual(crosscheck.qfn_args_problem(qfn, True), "")
        bare = [x for x in qfn]
        i = bare.index("--spec")
        del bare[i:i + 2]
        self.assertIn("--spec", crosscheck.qfn_args_problem(bare, True))
        j = qfn.index("--prefill")
        self.assertIn("--prefill", crosscheck.qfn_args_problem(qfn[:j] + qfn[j + 2:], True))


if __name__ == "__main__":
    unittest.main()
