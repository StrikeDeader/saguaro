"""tools/test_resolved_settings.py - the resolved-settings pin (PLAN-p40-beta-divergence step 2).

The 1.4 line must not change how a model answers (CHANGELOG's 1.4 heading), and the P40 check found 1.4.0-beta.12
and 1.3.13 answering greedy prompts differently.  The plan's first suspect was the P6 move of the per-arch default
rows (a lost or changed row), and the plan's fix clause: "a test that pins the resolved sm_61 settings to 1.3.13's
(and the same for sm_75 and gfx1201)".

What this module pins, all CPU-only through tools/resolved_settings.py (which reads the rows out of the tree's
OWN compiled lookups, so a row that moves out of nv_defaults.cpp / arch_defaults.cpp into
runtime/tuning/<family>.toml and the generated header cannot drift unnoticed):

  * the sm_61, sm_75 and gfx1201 default rows, name for name and value for value, to the v1.3.13 tables
    (v1.3.13's engines/qfn/src/core/nv_defaults.cpp:69-117 for sm_61, :36-55 for sm_75, and
    arch_defaults.cpp:14-48 for the gfx12 row) - the rows 1.3.13 shipped, recorded as the golden below;
  * the nine P40 names and the nine spec-pipe names the settings-1311 conversion moved into config/settings.toml:
    every store default is the v1.3.13 env-unset behaviour (the golden's second table, each value traced to the
     1.3.13 read site it replaces), and none of the eighteen is read by a literal getenv any more (the conversion's
     disclosed half: the old env names are dead on this base).  p40_expert: 1.4 defaulted it off
     (sm61-q5k-q6k-experts, CHANGELOG 1.4.0, the P40 grouped kernel bullet); D-063 / issue #34 turned it on again
     (off cost a P40 14-22 % of decode), so the pin is 1.3.13's true once more;
  * the 1.3.12/1.3.13 six (env-reads-1313-settings, in this base since int-14q) resolve from the store too, each
    default the v1.3.13 env-unset behaviour;
  * the rows still arrive as rows: the sm_61 names resolve from the nv row and the gfx1201 names from the arch row,
    so a row that silently stopped being applied (the lookup no longer matching) fails the source check too.

The goldens are 1.3.13's, taken from the tag itself (git show v1.3.13:...), not from this tree: the test fails
here if this tree's resolution drifts from what 1.3.13 resolved, which is the property the P40 check needs.

Run:  python3 -m unittest tools.test_resolved_settings -v
"""
from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import resolved_settings as RS  # noqa: E402

# ---- the v1.3.13 tables, recorded from the tag ----------------------------------------------------------
# v1.3.13 engines/qfn/src/core/nv_defaults.cpp:69-117 (the sm_61 row, off switch SAGUARO_SM61_DEFAULTS) and
# :36-55 (the sm_75 row, SAGUARO_SM75_STACK); arch_defaults.cpp:14-48 (the gfx12 row, SAGUARO_GFX12_DEFAULTS,
# gfx1200 and gfx1201 alike).  The order is the table's own; the pin compares the set and the values.
GOLDEN_NV = {
    "sm_61": {
        "SAGUARO_PATTN_SM60": "1",
        "SAGUARO_DENSE_F32": "1",
        "SAGUARO_KQ_SPLIT": "1",
        "SAGUARO_EXPERT_V2K": "1",
        "SAGUARO_SM61_EXPERT_GRP": "1",
        "SAGUARO_TSUM": "1",
        "SAGUARO_SIDE_MIXER": "2",
    },
    "sm_75": {
        "SAGUARO_ADAPT_NOWAIT": "1",
        "SAGUARO_ADAPT_LAG": "2",
        "SAGUARO_SIDE_MIXER": "2",
        "SAGUARO_ATTN_DAILY": "1",
        "SAGUARO_QSA_ROWS": "1",
        "SAGUARO_KQ_SPLIT": "1",
        "SAGUARO_EXPERT_V2K": "1",
        "SAGUARO_SM75_Q8ROWS1": "1",
        "SAGUARO_MMQ_DIRECT": "1",
    },
}
GOLDEN_ARCH = {
    # gfx1200 and gfx1201 carry the same six (the gfx12 row matches both)
    "gfx1201": {
        "SAGUARO_GDN_HEAD": "1",
        "SAGUARO_GDN_PP": "2",
        "SAGUARO_GDN_CONVL2": "1",
        "SAGUARO_GDN_NOY": "1",
        "SAGUARO_CVEC_FUSE": "1",
        "SAGUARO_Q8_PACKED": "1",
    },
}

# ---- the settings-1311 conversions: the store default IS the v1.3.13 env-unset behaviour ------------------
# Each value traced to the read site it replaced (v1.3.13): the nine P40 names at native_dense.cpp's hc_p40 /
# qkv_packed loads, verify.cpp's shgate, native_router.cu's router_plan_p40 / router_p40_on, and the four
# kernel headers' on-checks (attn_p40.cuh, scores_p40.cuh, topk_p40.cuh, expert_p40.cuh - unset meant on,
# "0" meant off); the nine spec-pipe names at generate.cpp:7408-7425's env_int/env_f defaults.
GOLDEN_STORE = {
    "SAGUARO_HC_P40": "auto",
    "SAGUARO_QKV_PACKED": "auto",
    "SAGUARO_P40_SHGATE": "true",
    "SAGUARO_ATTN_P40": "true",
    "SAGUARO_P40_EXPERT": "true",        # 1.4 defaulted it off (sm61-q5k-q6k-experts); D-063 / issue #34 turned
                                         # it on again (off cost a P40 14-22 % of decode) - 1.3.13 ran true
    "SAGUARO_ROUTER_P40": "16",
    "SAGUARO_ROUTER_P40_DRY": "true",
    "SAGUARO_SCORES_P40": "true",
    "SAGUARO_TOPK_P40": "true",
    "SAGUARO_SPEC_PIPE": "false",
    "SAGUARO_SPEC_PIPE_ROWS": "4",
    "SAGUARO_SPEC_PIPE_CHAIN": "7",
    "SAGUARO_SPEC_PIPE_GATE": "0.69",
    "SAGUARO_SPEC_PIPE_COPY_ROWS": "8",
    "SAGUARO_SPEC_PIPE_COPY": "6",
    "SAGUARO_SPEC_PIPE_ADAPT": "0.0",
    "SAGUARO_SPEC_PIPE_ROWS_LO": "2",
    "SAGUARO_SPEC_PIPE_GATE_LO": "0.2",
}

GOLDEN_1313_SIX = {
    "SAGUARO_DIRTY_CAP_MB": "512",
    "SAGUARO_QSA_BESIDE": "2",
    "SAGUARO_GDN_P40": "true",
    "SAGUARO_PREFILL_MMQ_SKIP": "",
    "SAGUARO_SM61_DENSE_MMQ": "false",
    "SAGUARO_SM61_DENSE_MMQ_SKIP": "",
}

def _resolved(arch: str) -> dict:
    """This tree's resolution for an arch, no config, with every SAGUARO_* stripped from the environment
    (the driver strips its own; the store and the env side read os.environ, so the test owns it)."""
    saved = {k: v for k, v in os.environ.items() if k.startswith("SAGUARO_")}
    for k in saved:
        del os.environ[k]
    try:
        return RS.resolve(ROOT, arch, None)
    finally:
        os.environ.update(saved)


class ResolvedSettingsPin(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sm61 = _resolved("sm_61")
        cls.sm75 = _resolved("sm_75")
        cls.gfx1201 = _resolved("gfx1201")

    def _pin_rows(self, resolved: dict, golden: dict, arch: str) -> None:
        for name, value in golden.items():
            self.assertIn(name, resolved, f"{arch}: {name} resolved by no row - the row was lost or renamed")
            got = resolved[name]
            self.assertEqual(got["value"], value,
                             f"{arch}: {name} resolves to {got['value']!r}, 1.3.13's table says {value!r}")
            self.assertIn("row", got["source"],
                          f"{arch}: {name} resolves from {got['source']!r}, not from a row - the row stopped applying")

    def test_sm61_rows_match_1_3_13(self):
        self._pin_rows(self.sm61, GOLDEN_NV["sm_61"], "sm_61")

    def test_sm75_rows_match_1_3_13(self):
        self._pin_rows(self.sm75, GOLDEN_NV["sm_75"], "sm_75")

    def test_gfx1201_rows_match_1_3_13(self):
        self._pin_rows(self.gfx1201, GOLDEN_ARCH["gfx1201"], "gfx1201")

    def test_store_defaults_are_the_env_unset_behaviour(self):
        for name, value in GOLDEN_STORE.items():
            self.assertIn(name, self.sm61, f"{name} resolved by nothing - the settings entry went missing")
            got = self.sm61[name]
            self.assertEqual(got["value"], value,
                             f"{name} resolves to {got['value']!r}; 1.3.13 with the env unset ran {value!r}")
            self.assertTrue(got["source"].startswith("settings."),
                            f"{name} resolves from {got['source']!r}, not the store")

    def test_converted_names_have_no_literal_read_left(self):
        # the conversion's disclosed half: on this base the eighteen old env names are dead (no shim - the
        # 1.3.13 six are not converted here).  A literal read coming back is a behaviour change for any config
        # or environment that still carries the old name, and the pin says so.
        for name in GOLDEN_STORE:
            self.assertFalse(self.sm61[name]["read"],
                             f"{name} is read by a literal getenv again - the old env name is live on this base")

    def test_the_six_1313_names_resolve_from_the_store(self):
        # env-reads-1313-settings is in this base (int-14q): the 1.3.12/1.3.13 six are settings keys, their store
        # defaults the v1.3.13 env-unset behaviour (session_dir.hpp's 512 MiB dirty cap, verify.cpp's beside 2,
        # gdn_p40.cuh's unset-means-on, gemm.cu's unset-means-off dense MMQ and empty skip lists).
        for name, value in GOLDEN_1313_SIX.items():
            got = self.sm61.get(name)
            self.assertIsNotNone(got, f"{name} resolved by nothing")
            self.assertEqual(got["value"], value, f"{name} resolves to {got['value']!r}; 1.3.13 ran {value!r}")
            self.assertTrue(got["source"].startswith("settings."),
                            f"{name} resolves from {got['source']!r}, not the store")
            self.assertFalse(got["read"], f"{name} is read by a literal getenv again")

if __name__ == "__main__":
    unittest.main()