#!/usr/bin/env python3
"""tools/test_settings_doc.py - every SAGUARO_* setting serve/ and saguaro.py read is on docs/SETTINGS.md.

docs/SETTINGS.md is the user's settings list (the R3 audit, 1.2.5: every setting documented, every documented
setting real). Two checks:

  * the server and the installer: a SAGUARO_* / MAYA_* / STRATA_* name serve/ or saguaro.py reads from the
    environment (os.environ / getenv) or from a config's engine "env" block must appear in docs/SETTINGS.md.
    The only exemptions are the test-only switches in TEST_ONLY below - they are listed in the R3 report instead.
  * the engines (C++): parsing the engine trees here would be a second compiler, so their user-facing names are
    guarded by ENGINE_CHECKED, a checked list: each is a setting the engine really reads and SETTINGS.md really
    carries; drop a row from the docs (or a read from the code's table of settings, which the R3 audit verified
    name by name) and this fails.

CPU only, no engine, no GPU: it reads files and matches them. Run: python tools/test_settings_doc.py
"""
import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / "docs" / "SETTINGS.md"

NAME = r"(?:SAGUARO|MAYA|STRATA)_[A-Z0-9_]+"
# a read of one: getenv("X"), environ.get("X"), env.get("X"), environ["X"] (env = a config's engine "env" dict,
# which the server reads the same way it reads its own environment)
READ_CALL = re.compile(rf"(?:getenv|environ\.get|env\.get)\s*\(\s*[\"']({NAME})[\"']")
READ_ITEM = re.compile(rf"\benviron\s*\[\s*[\"']({NAME})[\"']\s*\]")
# and (... environ ... / ... env ...).get("X"): a one-expression env the two above cannot see
READ_TAIL = re.compile(rf"\)\s*\.get\(\s*[\"']({NAME})[\"']")
READ_WIDER = re.compile(r"(?:environ|\benv\b)[^\"']*\.get\(")
ANY_NAME = re.compile(rf"[\"']({NAME})[\"']")

# test-only switches serve/ reads: the mock engine's knobs, which only the mock/fake engines
# (serve/fake_*_engine.py, the server's own tests) run against - not settings to document (R3 report, part b)
TEST_ONLY = {
    "SAGUARO_MOCK_RELOAD_S": "mock engine only: the fake reload's wait in serve/test_*.py's mock runs",
    "SAGUARO_MOCK_TOK_S": "mock engine only: the fake engine's token rate in serve/test_*.py's mock runs",
    "SAGUARO_NOTES_DIR": "test only: serve/test_starting.py's RealStart child points the last-good / switch "
                         "notes at its temp folder (the SAGUARO_HOLD_DIR pattern, tools/card_hold.py)",
}

# the engines' checked list: user-facing engine settings the C++ code reads and docs/SETTINGS.md carries,
# verified name by name by the R3 audit (getenv sites, the env()/ds4_env()/mm3_env()/Knob tables' entries).
# The engine's further development switches are, as SETTINGS.md says, documented in the engine's source comments
# and counted in the R3 report, not listed here.
ENGINE_CHECKED = [
    # GLM (saguaro-glm)
    "SAGUARO_GLM_EXPERT_HELPER", "SAGUARO_GLM_HELPER_CHECK", "SAGUARO_GLM_HELPER_ZEROCOPY",
    "SAGUARO_GLM_RAM_HEADROOM_GB", "SAGUARO_GLM_RAM_GB", "SAGUARO_GLM_COMPLETE_POOL",
    "SAGUARO_GLM_RESIDENT_SKIP", "SAGUARO_GLM_FLUSH", "SAGUARO_GLM_PREFILL_FLUSH",
    "SAGUARO_GLM_RAM_RESIDENT", "SAGUARO_GLM_RAM_SLACK", "SAGUARO_GLM_RAM_BALANCED",
    "SAGUARO_GLM_SPLIT", "SAGUARO_GLM_PARALLEL_LOAD", "SAGUARO_GLM_CPU_LANE", "SAGUARO_GLM_CPU_LANE_MAX",
    "SAGUARO_GLM_CPU_SHARED", "SAGUARO_GLM_CPU_CONCURRENT", "SAGUARO_GLM_CPU_CAL",
    "SAGUARO_GLM_PCIE_SHARE", "SAGUARO_GLM_CPU_PLAN", "SAGUARO_GLM_CPU_RETIME", "SAGUARO_GLM_ROW_HALVES",
    "SAGUARO_GLM_READ_CHUNKS", "SAGUARO_GLM_STREAM_FETCH", "SAGUARO_GLM_NUMA", "SAGUARO_GLM_DROP_CACHE",
    "SAGUARO_GLM_DSA_FFN_GRAPH", "SAGUARO_GLM_KV_INT8", "SAGUARO_GLM_KV_RESIDENT",
    "SAGUARO_GLM_USAGE", "SAGUARO_GLM_SLOTS", "SAGUARO_GLM_PREFIX_CUT", "SAGUARO_GLM_SLOT_KEEP",
    "SAGUARO_GLM_SEQS", "SAGUARO_GLM_SPLIT_ROWS", "SAGUARO_GLM_GROUP_EXPERTS", "SAGUARO_GLM_MULTI_MTP",
    "SAGUARO_GLM_MULTI_SPEC", "SAGUARO_GLM_SPEC_HEAD", "SAGUARO_GLM_SPEC_WIN", "SAGUARO_GLM_SPEC_CANCEL",
    "SAGUARO_GLM_SPEC_SAMPLE", "SAGUARO_GLM_PROMOTE", "SAGUARO_GLM_PROMOTE_MIN", "SAGUARO_GLM_PROMOTE_FILL",
    "SAGUARO_GLM_VRAM_EVICT", "SAGUARO_GLM_DISK_SKIP_W", "SAGUARO_GLM_DISK_SKIP_FROM",
    "SAGUARO_GLM_MISS_SKIP_W", "SAGUARO_GLM_MISS_SKIP_FROM", "SAGUARO_GLM_RESIDENT_TOPK",
    "SAGUARO_GLM_RESIDENT_SKIP_W", "SAGUARO_GLM_TRUNK_KEEP", "SAGUARO_GLM_TRUNK_KEEP_MAP",
    "SAGUARO_GLM_MTP_DECODE", "SAGUARO_GLM_MTP_GGUF", "SAGUARO_GLM_MTP_KEEP", "SAGUARO_GLM_MV_RDNA",
    "SAGUARO_GLM_NO_SPEC", "SAGUARO_GLM_NO_MTP", "SAGUARO_GLM_NO_PREFILL", "SAGUARO_GLM_LOOP_THINK",
    "SAGUARO_GLM_LOOP_ANSWER", "SAGUARO_GLM_SERVICE_IDLE_MS", "SAGUARO_GLM_SERVICE_DEEP_S",
    "SAGUARO_GLM_SCORE", "SAGUARO_GLM_EXPERT_CACHE", "SAGUARO_GLM_RESERVE_MB", "SAGUARO_GLM_RESERVE_LATER_MB",
    "SAGUARO_GLM_DFLASH",
    # DeepSeek (saguaro-ds4)
    "SAGUARO_DS4_WATCHDOG_S", "SAGUARO_DS4_CPU_LANE", "SAGUARO_DS4_CPU_PREPARE_ROWS",
    "SAGUARO_DS4_SERVICE_IDLE_MS", "SAGUARO_DS4_DISK_SKIP_W", "SAGUARO_DS4_RAM_SKIP_W",
    "SAGUARO_DS4_RESIDENT_TOPK", "SAGUARO_DS4_DISK_SKIP_AUTO", "SAGUARO_DS4_SLOT_KEEP",
    "SAGUARO_DS4_SLOT_CAP", "SAGUARO_DS4_SLOT_GB", "SAGUARO_DS4_SLOT_DIR", "SAGUARO_DS4_KEEP_THINKING",
    "SAGUARO_DS4_RESTORE_POINTS", "SAGUARO_DS4_RESTORE_TAIL", "SAGUARO_DS4_RESTORE_TURNS",
    "SAGUARO_DS4_PREFIX_KEEP", "SAGUARO_DS4_PREFIX_GB", "SAGUARO_DS4_PREFIX_MIN",
    "SAGUARO_DS4_DSPARK_CUM", "SAGUARO_DS4_DRAFT_COST", "SAGUARO_DS4_DRAFT_DEV", "SAGUARO_DS4_DRAFT_GPU",
    "SAGUARO_DS4_DRAFT_VRAM", "SAGUARO_DS4_HELPER", "SAGUARO_DS4_HELPER_GB", "SAGUARO_DS4_HELPER_RECENT",
    "SAGUARO_DS4_HELPER_RECENT_NEED", "SAGUARO_DS4_HELPER_RECENT_WIN", "SAGUARO_DS4_HELPER_RECENT_FILLS",
    "SAGUARO_DS4_PROMPT_SKIP", "SAGUARO_DS4_PROMPT_PICK", "SAGUARO_DS4_LOAD_THREADS",
    "SAGUARO_DS4_LOAD_DROP_CACHE", "SAGUARO_DS4_LOAD_INTERLEAVE", "SAGUARO_DS4_COPY_PIN",
    "SAGUARO_DS4_PIN_BY_NEED", "SAGUARO_DS4_PIN_LAST", "SAGUARO_DS4_IQ_PERSIST",
    # (these four the docs once carried under their old unprefixed spelling; the engine reads only the SAGUARO_ names)
    "SAGUARO_DS4_IQ512", "SAGUARO_DS4_DENSE_REQ", "SAGUARO_DS4_ENGRAM_RAM", "SAGUARO_DS4_REQUIRE_ALL_RAM",
    "SAGUARO_DS4_MULTI_ATTN",
    "SAGUARO_DS4_VISION_RESIDENT", "SAGUARO_DS4_EXPERT_MMQ", "SAGUARO_DS4_PREFILL_FUSED",
    # MiniMax (saguaro-mm3) and the shared link pick
    "SAGUARO_MM3_ELASTIC", "SAGUARO_MM3_DIRECT", "SAGUARO_MM3_GRAPH", "SAGUARO_MM3_HOST_FREE",
    "SAGUARO_MM3_KV_HOST_ELASTIC", "SAGUARO_MM3_RAM_HEADROOM_GB", "SAGUARO_MM3_LANE_FREE",
    "SAGUARO_LINK_PICK", "SAGUARO_LINK_PICK_MARGIN",
    # the Apple engine and the shared engine-wide names (the Inkling 2 knobs are documented in docs/INKLING2.md)
    "SAGUARO_IK2_KV", "SAGUARO_METAL_ARENA_GB", "SAGUARO_CUDA_STACK_BYTES",
    # the batch stall detector every src/ engine reads (include/saguaro/program/stall_watch.hpp, PLAN-nhs-other-engines)
    "SAGUARO_STALL_WARN_MS",
    # Qwen (saguaro-qfn)
    "SAGUARO_SLOT_ADMIT", "SAGUARO_SLOT_ADMIT_MULTI", "SAGUARO_READ_YIELD", "SAGUARO_BATCH_READS",
    "SAGUARO_FAST_LANE", "SAGUARO_PIPED_MTP", "SAGUARO_ELASTIC_SLOTS", "SAGUARO_ELASTIC_IDLE",
    "SAGUARO_KV_VRAM_ELASTIC", "SAGUARO_MTP_VRAM_RESERVE", "SAGUARO_NUMA_PLACE", "SAGUARO_NUMA_CARD", "SAGUARO_NUMA_POOL", "SAGUARO_PARALLEL_LOAD",
    "SAGUARO_DF2_FASTDRAFT",
    "SAGUARO_SHORT_READS", "SAGUARO_P2P_HANDOFF", "SAGUARO_SLOT_GRID", "SAGUARO_BATCH_MTP",
    "SAGUARO_BATCH_SLOT_RECLAIM",
    "SAGUARO_TURN_SAVE", "SAGUARO_TURN_SAVE_QUIET", "SAGUARO_PARK_FAST",
    "SAGUARO_YARN_ELASTIC", "SAGUARO_LAYER_PAUSE",
    "SAGUARO_SLOT_SOLO", "SAGUARO_SM75_PERF",
    "SAGUARO_BASINKV", "SAGUARO_BASINKV_RESIDENT", "SAGUARO_BASINKV_CAP", "SAGUARO_BASINKV_INDEX",
    "SAGUARO_BASINKV_KV_QUANT", "SAGUARO_BASINKV_ALPHA", "SAGUARO_BASINKV_BETA",
    "SAGUARO_SM75_STACK", "SAGUARO_MMQ_KQ", "SAGUARO_MMQ_DIRECT", "SAGUARO_BF16_TC",
    "SAGUARO_SELECT_SM75", "SAGUARO_PREFILL_AUTO_MAX", "SAGUARO_PARK_MIB", "SAGUARO_RAM_PRESSURE",
    "SAGUARO_SM75_EXPERT_MMA", "SAGUARO_SM75_EXPERT_MMA_MIN",
    "SAGUARO_EXL3_HIP_SCALAR_ROWS",
    "SAGUARO_GLM_THINK_RESERVE", "SAGUARO_WATCHDOG_S", "SAGUARO_HTTP_BACKLOG", "SAGUARO_MAX_BODY_MIB",
]


def read_names(path):
    """the SAGUARO_*/MAYA_*/STRATA_* names a Python file reads (its # comments and docstrings excluded:
    only call sites count)."""
    names = set()
    for line in path.read_text(errors="replace").splitlines():
        code = line.split("#", 1)[0]
        for rx in (READ_CALL, READ_ITEM):
            names.update(rx.findall(code))
        if READ_TAIL.search(code) or READ_WIDER.search(code):
            names.update(ANY_NAME.findall(code))
    return names


def doc_names():
    return DOC.read_text(errors="replace")


class SettingsDocTests(unittest.TestCase):
    def setUp(self):
        self.assertTrue(DOC.is_file(), f"{DOC} missing")
        self.doc = doc_names()

    def covered(self, name):
        # a prefix read ("SAGUARO_GLM_RESPONSES_") is covered by the docs' `SAGUARO_GLM_RESPONSES_*` row
        return name.rstrip("_") in self.doc

    def test_server_and_installer_reads_are_documented(self):
        files = [ROOT / "saguaro.py"]
        files += [f for f in sorted((ROOT / "serve").rglob("*.py")) if "test" not in f.name]
        missing = {}
        for f in files:
            for name in read_names(f):
                if name in TEST_ONLY or self.covered(name):
                    continue
                missing.setdefault(name, []).append(str(f.relative_to(ROOT)))
        self.assertFalse(
            missing,
            "settings read by serve/ or saguaro.py with no row in docs/SETTINGS.md: "
            + "; ".join(f"{n} ({', '.join(v)})" for n, v in sorted(missing.items())),
        )

    def test_test_only_exemptions_are_still_read(self):
        # an exemption earns its place by still being read: a name nothing reads any more must leave the list,
        # not sit there hiding a later setting that takes its name
        files = [ROOT / "saguaro.py"] + sorted((ROOT / "serve").rglob("*.py"))
        reads = set()
        for f in files:
            reads |= read_names(f)
        for name in TEST_ONLY:
            self.assertIn(name, reads, f"{name} is exempted as test-only but read nowhere any more")

    def test_engine_checked_list_is_documented(self):
        missing = [n for n in ENGINE_CHECKED if not self.covered(n)]
        self.assertFalse(missing, f"checked engine settings with no row in docs/SETTINGS.md: {missing}")

    def test_engine_checked_list_is_stable(self):
        self.assertEqual(
            len(ENGINE_CHECKED), len(set(ENGINE_CHECKED)),
            f"checked list carries a name twice: "
            + ", ".join(sorted({n for n in ENGINE_CHECKED if ENGINE_CHECKED.count(n) > 1})),
        )

    def test_the_two_dead_switches_stay_undocumented_and_said(self):
        # the docs keep SAGUARO_BATCH_READS_OVERTAKE and SAGUARO_PARK_STAGING_MIB as their own note (read
        # nowhere, listed so a config edit can drop them); nothing may start reading them without the note going
        for name in ("SAGUARO_BATCH_READS_OVERTAKE", "SAGUARO_PARK_STAGING_MIB"):
            self.assertIn(name, self.doc, f"{name}: the docs' dead-switch note went missing")


if __name__ == "__main__":
    unittest.main(verbosity=2, argv=[sys.argv[0]] + sys.argv[1:])
