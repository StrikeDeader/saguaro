"""tools/glimmer/test_card_rows.py - the GL1.7 card harness rows' pins (PLAN-gl1-7-harness.md:
"Written, unit-tested on canned outputs, not run (no card)").

CPU only, no card, no engine, no GPU: python3 -m unittest tools.glimmer.test_card_rows.  The rows
(card_rows.py + the entry script) are the manager's card work's plan and machinery: the dry run
exercises them end to end on the fake backend (card_rows.FakeBackend - card_batch.py's contract:
no card, no real measurement, scripted stand-ins, every result marked fake).  Pinned here: every
row carries what it measures, its seam, its bar and its budget; the G2 matrix covers both K/V
formats x both activation paths x every offered file at the 2K / 32K / 120K prompts and the needle
rows cover 256K / 1M for both K/V formats per host's fit; the G3 rows carry the PERF-3 arm list per
host and layout (Q5/Q6/Q8's set) with the plan's card-time bands; the G4 rows cover 1M smoke +
pictures (GPU and CPU encode) + video + drafting; GM carries VER-4's steps; the LOAD rows carry
NEW-MODEL-CHECKLIST section 1's steps on mangonel and mortar with the time-to-correct-answer
RECORDED, never judged (Q17); the grading passes a scripted pass and fails a scripted fail on every
bar kind; the result table round-trips; the plan names every row.
"""
from __future__ import annotations

import json
import pathlib
import sys
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))   # tools/: not tools/glimmer, whose gguf.py would shadow gguf-py
sys.path.insert(0, str(HERE.parents[1]))

from glimmer import card_rows as CR  # noqa: E402
from glimmer import card_rows_run as RUN  # noqa: E402
import g2 as G2MOD  # noqa: E402  (the gate modules the bars come from - the rows call, never copy)
import g3 as G3MOD  # noqa: E402
import g4 as G4MOD  # noqa: E402

ROOT = HERE.parents[1]
SCRATCH = ROOT / "scratch" / "gl1-7" / "test_card_rows"

KL_KINDS = ("kl", "needle", "floor", "steps", "report")


def rows_by_name(host: str):
    return {r["name"]: r for r in CR.rows_of(host)}


class RowContentTests(unittest.TestCase):
    def test_every_row_carries_its_measure_seam_bar_and_budget(self):
        for host in CR.HOSTS:
            for r in CR.rows_of(host):
                for key in ("name", "gate", "hosts", "measures", "seam", "bar", "budget_s"):
                    self.assertIn(key, r, f"{host}/{r.get('name')}: no {key}")
                self.assertTrue(r["measures"], f"{host}/{r['name']}: nothing measured")
                self.assertTrue(r["seam"], f"{host}/{r['name']}: no seam named")
                self.assertTrue(r["bar"]["metric"] and r["bar"]["rule"],
                                f"{host}/{r['name']}: no bar")
                self.assertTrue(r["budget_s"] > 0, f"{host}/{r['name']}: no budget")
                self.assertIn(r["gate"], CR.GATES, f"{host}/{r['name']}: unknown gate")

    def test_the_bar_kinds_are_the_known_ones(self):
        for host in CR.HOSTS:
            for r in CR.rows_of(host):
                self.assertIn(r["bar"]["kind"], KL_KINDS, f"{host}/{r['name']}: unknown bar kind")

    def test_the_hosts_are_the_plans_three_and_the_mac_is_not_here(self):
        self.assertEqual(CR.HOSTS, ("mangonel", "mortar", "paul"))
        for host in CR.HOSTS:
            for r in CR.rows_of(host):
                self.assertIn(host, r["hosts"], f"{r['name']}: host mismatch")
                for h in r["hosts"]:
                    self.assertIn(h, CR.HOSTS)
        with self.assertRaises(ValueError):
            CR.rows_of("mac")          # the Mac is metal-unify's (Q12), not this job's

    def test_every_row_names_a_seam_that_exists_or_says_owed(self):
        # the house honesty rule: a seam the tree does not have yet is named "owed", never silent.
        owed_words = ("owed", "not in this tree", "PENDING_WHY", "P0 item 3")
        for host in CR.HOSTS:
            for r in CR.rows_of(host):
                seam = r["seam"]
                self.assertTrue(seam and (any(w in seam for w in owed_words) or
                                          ".py" in seam or ".sh" in seam),
                                f"{host}/{r['name']}: the seam names neither a tool nor 'owed'")


class G2CoverageTests(unittest.TestCase):
    def test_the_kl_matrix_covers_files_kv_formats_and_activation_paths(self):
        # Q3 (both K/V formats) x Q4 (both activation paths) x Q5 (each offered file), per host.
        offered = {h: tuple(f for f, i in CR.FILES.items() if h in i["offered_on"])
                   for h in CR.HOSTS}
        self.assertEqual(offered["mangonel"], ("meta_q4_k", "ggmlorg_q8_0"))
        self.assertEqual(offered["mortar"], ("meta_q4_k",))
        self.assertEqual(offered["paul"], ("meta_q4_k",))
        for host in CR.HOSTS:
            names = rows_by_name(host)
            for f in offered[host]:
                for kv in CR.KV_FORMATS:
                    for act in CR.ACT_PATHS:
                        name = f"g2_kl_{f}_{kv}_{act}"
                        self.assertIn(name, names, f"{host}: the matrix misses {name}")
                        r = names[name]
                        self.assertEqual(r["gate"], "G2")
                        self.assertEqual(r["bar"]["kind"], "kl")
                        for prompt in CR.KL_PROMPTS:
                            self.assertIn(prompt, r["measures"] + " ".join(r["notes"]),
                                          f"{name}: the prompt {prompt} is not named")
            # no row for a file the host is not offered
            for f in CR.FILES:
                if f not in offered[host]:
                    self.assertNotIn(f"g2_kl_{f}_", " ".join(names),
                                     f"{host}: a row for the unoffered file {f}")

    def test_the_kv_and_activation_names_are_the_plans(self):
        self.assertEqual(tuple(CR.KV_FORMATS), ("int4_g32", "int8"))       # Q3: the default + the setting
        self.assertEqual(tuple(CR.ACT_PATHS), ("q8_1", "int8_per_token"))  # Q4: bring-up + trained
        self.assertIn("4,160", CR.KV_FORMATS["int4_g32"][0])               # section 3's bytes a token
        self.assertIn("6,760", CR.KV_FORMATS["int8"][0])
        self.assertIn("Q3", CR.KV_FORMATS["int4_g32"][0])
        self.assertIn("Q4", CR.ACT_PATHS["int8_per_token"])

    def test_the_needle_rows_cover_the_hosts_fit(self):
        # section 7: "Beyond 128K: needle retrieval at 256K and 1M ... for both K/V formats";
        # mortar's 1M is out of fit (one conversation up to ~360K, Q8/section 6).
        want = {"mangonel": {"g2_needle_256k_int4_g32", "g2_needle_256k_int8",
                             "g2_needle_1m_int4_g32", "g2_needle_1m_int8"},
                "mortar": {"g2_needle_256k_int4_g32", "g2_needle_256k_int8"},
                "paul": {"g2_needle_256k_int4_g32", "g2_needle_256k_int8",
                         "g2_needle_1m_int4_g32", "g2_needle_1m_int8"}}
        for host, names in want.items():
            got = {n for n in rows_by_name(host) if n.startswith("g2_needle_")}
            self.assertEqual(got, names, f"{host}: the needle rows are {sorted(got)}")
            for n in names:
                r = rows_by_name(host)[n]
                self.assertEqual(r["bar"]["kind"], "needle")
                self.assertIn("Basalt", r["measures"])

    def test_the_bar_is_the_gates_own_rule(self):
        # g2.py's pass_rule, called and never copied: KL <= max(1.5 x floor, 1e-3 nats).
        self.assertIs(CR.G2, G2MOD)
        self.assertEqual(CR.BAR_KL_RATIO, 1.5)
        self.assertEqual(CR.NAT_FLOOR, 1e-3)
        r = rows_by_name("mangonel")["g2_kl_meta_q4_k_int4_g32_q8_1"]
        self.assertIn("1.5", r["bar"]["rule"])
        self.assertIn(f"{CR.NAT_FLOOR:g}", r["bar"]["rule"])   # the nat floor, as the rule spells it
        # the llama.cpp #35154 comparison arm is named (the PR is open - the row says so)
        self.assertIn("35154", r["bar"]["rule"] + " ".join(r["notes"]) + CR.LLAMACPP_KV_ARM)

    def test_the_reference_prereq_is_the_plans(self):
        ref = CR.REFERENCE
        self.assertIn("llama.cpp", ref["what"])
        self.assertIn("FP16 K/V", ref["what"])
        self.assertIn("saved once", ref["what"])
        self.assertIn("6e57182938", ref["what"])          # section 8's pin + the 48 h re-pin rule
        self.assertIn("second time", ref["floor"])        # the floor is the same session's
        # the Q4 activation-path citation lives in the rows themselves (ACT_PATHS), pinned above


class G3CoverageTests(unittest.TestCase):
    def test_the_layouts_are_the_plans(self):
        # Q6: TP4, TP2 x 2, one pair TP2 in the same round; Q5: the Q8_0 option on mangonel;
        # Q8: mortar's (a) vs (b); Paul: the single card + the drafter.
        self.assertEqual({n for n in rows_by_name("mangonel") if n.startswith("g3_")},
                         {"g3_tp4_q4k", "g3_tp2x2_q4k", "g3_tp2_pair_q4k", "g3_tp4_q8_0"})
        self.assertEqual({n for n in rows_by_name("mortar") if n.startswith("g3_")},
                         {"g3_q8a_cpu10", "g3_q8b_cpu25_df2"})
        self.assertEqual({n for n in rows_by_name("paul") if n.startswith("g3_")},
                         {"g3_single_df2"})

    def test_every_g3_row_carries_the_perf3_arm_list(self):
        self.assertEqual(CR.PERF3_ARMS, ("decode 1", "decode 2", "decode 4", "8K read", "32K read",
                                         "TTFT under load", "decode during a 65K read", "resume",
                                         "edit"))
        for host in CR.HOSTS:
            for r in CR.rows_of(host, "G3"):
                self.assertEqual(r["arms"], CR.PERF3_ARMS, f"{r['name']}: the arm list is not PERF-3's")
                self.assertEqual(r["bar"]["kind"], "floor")   # the first rows are the floors (D-011)
                self.assertIn("D-011", r["bar"]["rule"])

    def test_the_budgets_are_the_plans_bands(self):
        # section 7's card time: "mangonel 4-6 h (G3 per layout ... under G2), mortar 2-3 h
        # ((a) vs (b), Q8; GPU vs CPU encode), Paul 2-3 h ... ~15-24 h in total".
        def mins(host, gate=None, names=()):
            rows = [r for r in CR.rows_of(host, gate) if not names or r["name"] in names]
            return sum(r["budget_s"] for r in rows) / 60.0
        mangonel_round = mins("mangonel", "G2") + mins("mangonel", "G3")
        self.assertLessEqual(4 * 60, mangonel_round)
        self.assertLessEqual(mangonel_round, 6 * 60)
        mortar_round = (mins("mortar", "G3")
                        + mins("mortar", names=("g4_picture_gpu", "g4_picture_cpu")))
        self.assertLessEqual(2 * 60, mortar_round)
        self.assertLessEqual(mortar_round, 3 * 60)
        paul_round = mins("paul", "G2") + mins("paul", "G3")
        self.assertLessEqual(1.5 * 60, paul_round)
        self.assertLessEqual(paul_round, 3 * 60)
        total = sum(CR.budget_s(h) for h in CR.HOSTS) / 3600.0
        self.assertLessEqual(15.0, total)
        self.assertLessEqual(total, 24.0)

    def test_pauls_rows_are_idle_only(self):
        # Q11: Paul = the P40, idle-only card tests.
        for r in CR.rows_of("paul"):
            self.assertTrue(r["idle_only"], f"{r['name']}: Paul's rows are idle-only (Q11)")


class G4CoverageTests(unittest.TestCase):
    def test_the_feature_rows_are_the_plans(self):
        # the plan's GL1.7: "G4 1M smoke + pictures (GPU and CPU encode) + video + drafting".
        names = {h: {n for n in rows_by_name(h) if n.startswith("g4_")} for h in CR.HOSTS}
        self.assertEqual(names["mangonel"], {"g4_1m_smoke", "g4_picture_gpu", "g4_video",
                                             "g4_drafting"})
        self.assertEqual(names["mortar"], {"g4_picture_gpu", "g4_picture_cpu", "g4_video",
                                           "g4_drafting"})     # no 1M: out of fit (Q8/section 6)
        self.assertEqual(names["paul"], {"g4_1m_smoke", "g4_picture_gpu", "g4_picture_cpu",
                                         "g4_drafting"})
        # No video row for Paul (the review's F4 - the manager's call, not settled here): the plan's
        # G4 names video with no per-host restriction, the exclusion is justified nowhere in the
        # report (contrast mortar's 1M, Q8/section 6, and the Mac, Q12), and Paul's 256K default
        # fits the ~150K-token video.  Whether to add an idle-only Paul video row or record an
        # exclusion reason is the manager's; until then the gap stands and this pin marks it.
        for host in CR.HOSTS:
            for r in CR.rows_of(host, "G4"):
                self.assertEqual(r["bar"]["kind"], "steps")
                self.assertIn("77", r["bar"]["rule"])           # g4.py's SKIP convention

    def test_the_picture_rows_cover_both_encode_paths(self):
        # Q9 + R1: the GPU encode (the loan counted, D-031) and the CPU encode fallback.
        for host in CR.HOSTS:
            self.assertIn("g4_picture_gpu", rows_by_name(host))
        for host in ("mortar", "paul"):
            r = rows_by_name(host)["g4_picture_cpu"]
            self.assertIn("CPU", r["measures"])
            self.assertIn("R1", " ".join(r["notes"]))


class GMCoverageTests(unittest.TestCase):
    def test_the_ver4_steps_are_all_named(self):
        for host in CR.HOSTS:
            r = rows_by_name(host)["gm_ver4"]
            self.assertEqual(r["gate"], "GM")
            text = r["measures"]
            for piece in ("200K", "max_context", "restore", "two long at once",
                          "impossible config", "1M"):
                self.assertIn(piece, text, f"{host}: VER-4 misses {piece!r}")
            self.assertIn("64 MiB", r["bar"]["rule"])
            self.assertIn("256 MiB", r["bar"]["rule"])


class LOADCoverageTests(unittest.TestCase):
    WANT = {"load_4conv_decode", "load_read_beside", "load_picture_beside", "load_displaced_back",
            "load_reload_saved", "load_10min_figures", "load_tta_record"}

    def test_the_load_rows_exist_on_mangonel_and_mortar_only(self):
        for host in CR.HOSTS:
            got = {n for n in rows_by_name(host) if n.startswith("load_")}
            if host in ("mangonel", "mortar"):
                self.assertEqual(got, self.WANT, f"{host}: the LOAD rows are {sorted(got)}")
            else:
                self.assertEqual(got, set(), f"{host}: no LOAD rows (the plan names mangonel + mortar)")

    def test_the_checklist_section1_steps_are_all_named(self):
        # NEW-MODEL-CHECKLIST section 1: 4 conversations at ~30K/100K/250K; a 64K+ read under 3
        # decoding; a displaced conversation back; a reload with all saved; 10 minutes of tokens a
        # minute and per-card busy %; plus the plan's picture-during-decode (both encode paths).
        for host in ("mangonel", "mortar"):
            rows = {r["name"]: r for r in CR.rows_of(host, "LOAD")}
            self.assertIn("30K", rows["load_4conv_decode"]["measures"])
            self.assertIn("100K", rows["load_4conv_decode"]["measures"])
            self.assertIn("250K", rows["load_4conv_decode"]["measures"])
            self.assertIn("64K", rows["load_read_beside"]["measures"])
            self.assertIn("GPU", rows["load_picture_beside"]["measures"])
            self.assertIn("CPU", rows["load_picture_beside"]["measures"])
            self.assertIn("displaced", rows["load_displaced_back"]["measures"])
            self.assertIn("saved", rows["load_reload_saved"]["measures"])
            self.assertIn("10 minutes", rows["load_10min_figures"]["measures"])
            self.assertIn("busy", rows["load_10min_figures"]["measures"])

    def test_the_time_to_correct_answer_is_recorded_never_judged(self):
        # Q17: Glimmer stays an extra model whatever the test says; only a dramatically better
        # result goes to Ken - so the row reports, it does not grade.
        for host in ("mangonel", "mortar"):
            r = rows_by_name(host)["load_tta_record"]
            self.assertEqual(r["bar"]["kind"], "report")
            self.assertIn("never graded", r["bar"]["rule"])
            self.assertIn("Q17", r["bar"]["rule"] + " ".join(r["notes"]))
            self.assertIn("Q13", " ".join(r["notes"]) + r["measures"])


class GradingTests(unittest.TestCase):
    def row(self, kind, **extra):
        r = dict(name="t", gate="G2", hosts=("mangonel",), measures="m", seam="s",
                 bar=dict(kind=kind, metric="m", rule="r"), budget_s=60, notes=(),
                 idle_only=False, arms=())
        r.update(extra)
        return r

    def test_kl_kind(self):
        r = self.row("kl")
        self.assertEqual(CR.grade(r, dict(kl_mean=8e-4, floor_mean=6e-4)), "pass")   # <= 1e-3
        self.assertEqual(CR.grade(r, dict(kl_mean=2e-3, floor_mean=6e-4)), "fail")   # past the bar
        self.assertEqual(CR.grade(r, dict(kl_mean=1e-4, floor_mean=2e-3)), "pass")   # 1.5x the floor
        self.assertEqual(CR.grade(r, dict(kl_mean=4e-3, floor_mean=2e-3)), "fail")   # past 1.5x
        per = dict(per_prompt={"2K": dict(kl_mean=1e-4, floor_mean=5e-5),
                               "32K": dict(kl_mean=9e-4, floor_mean=6e-4)})
        self.assertEqual(CR.grade(r, per), "pass")                       # every length within
        per["per_prompt"]["120K"] = dict(kl_mean=5e-3, floor_mean=6e-4)
        self.assertEqual(CR.grade(r, per), "fail")                       # one length past
        self.assertEqual(CR.grade(r, None), "fail")
        self.assertEqual(CR.grade(r, dict(kl_mean=1e-4)), "fail")        # no floor: not a pass
        # F5: a malformed per-prompt entry fails the row, it does not raise
        self.assertEqual(CR.grade(r, dict(per_prompt={"2K": dict(kl_mean=1e-4)})), "fail")
        self.assertEqual(CR.grade(r, dict(per_prompt={"2K": "nonsense"})), "fail")
        self.assertEqual(CR.grade(r, dict(per_prompt={"2K": dict(kl_mean="x", floor_mean=6e-4)})),
                         "fail")

    def test_needle_kind(self):
        r = self.row("needle")
        self.assertEqual(CR.grade(r, dict(missed=[])), "pass")
        self.assertEqual(CR.grade(r, dict(missed=[90])), "fail")
        self.assertEqual(CR.grade(r, None), "fail")

    def test_floor_kind(self):
        arms = ("decode 1", "decode 2", "8K read")
        r = self.row("floor", arms=arms)
        self.assertEqual(CR.grade(r, dict(arms={a: 1.0 for a in arms})), "pass")
        self.assertEqual(CR.grade(r, dict(arms={"decode 1": 1.0, "decode 2": 2.0})), "fail")
        self.assertEqual(CR.grade(r, dict(arms={})), "fail")
        self.assertEqual(CR.grade(r, None), "fail")

    def test_steps_kind_is_g4s_own_rule(self):
        self.assertIs(CR.G4, G4MOD)
        r = self.row("steps")
        self.assertEqual(CR.grade(r, dict(steps=[dict(name="s", rc=0, rule="T")])), "pass")
        self.assertEqual(CR.grade(r, dict(steps=[dict(name="s", rc=77, rule="T")] +
                                           [dict(name="t", rc=0, rule="T")])), "pass")
        self.assertEqual(CR.grade(r, dict(steps=[dict(name="s", rc=77, rule="T")])), "fail")
        self.assertEqual(CR.grade(r, dict(steps=[dict(name="s", rc=1, rule="T")])), "fail")
        self.assertEqual(CR.grade(r, dict(steps=[])), "fail")
        self.assertEqual(CR.grade(r, None), "fail")

    def test_report_kind_is_never_a_grade(self):
        self.assertEqual(CR.grade(self.row("report"), dict(tta_s=1.0)), "report")
        self.assertEqual(CR.grade(self.row("report"), None), "report")

    def test_unknown_kind_fails(self):
        self.assertEqual(CR.grade(self.row("nonsense"), 1.0), "fail")


class FakeBackendTests(unittest.TestCase):
    def test_every_row_gets_a_figure_and_both_sides_are_exercised(self):
        for host in CR.HOSTS:
            results = CR.run_dry(host)
            self.assertEqual(len(results), len(CR.rows_of(host)), f"{host}: a row is missing")
            for res in results:
                self.assertIsNotNone(res["figure"], f"{host}/{res['row']}: no figure")
                self.assertTrue(res["fake"])
                self.assertIn(res["status"], ("pass", "fail", "report"))
            fails = [res["row"] for res in results if res["status"] == "fail"]
            self.assertTrue(fails, f"{host}: the dry run exercises no fail - the grading is untested")
            # every gate the host carries has at least one row graded pass
            for gate in CR.gates_of(host):
                self.assertTrue(any(res["gate"] == gate and res["status"] == "pass"
                                    for res in results),
                                f"{host}/{gate}: nothing passes - the stand-ins are wrong")

    def test_the_result_table_round_trips(self):
        SCRATCH.mkdir(parents=True, exist_ok=True)
        out = SCRATCH / "table.json"
        results = CR.run_dry("mangonel", out_path=out)
        doc = json.loads(out.read_text(encoding="utf-8"))
        self.assertEqual(doc["host"], "mangonel")
        self.assertTrue(doc["fake"])
        self.assertEqual(doc["budget_s"], CR.budget_s("mangonel"))
        self.assertEqual(len(doc["results"]), len(results))
        for res, written in zip(results, doc["results"]):
            self.assertEqual(res["row"], written["row"])
            self.assertEqual(res["status"], written["status"])
            self.assertEqual(res["gate"], written["gate"])

    def test_the_gate_narrows(self):
        results = CR.run_dry("mortar", "G3")
        self.assertTrue(results)
        self.assertTrue(all(r["gate"] == "G3" for r in results))


class PlanTests(unittest.TestCase):
    def test_the_plan_names_every_row_and_the_prereq(self):
        for host in CR.HOSTS:
            plan = CR.render_plan(host)
            for r in CR.rows_of(host):
                self.assertIn(r["name"], plan, f"{host}: the plan misses {r['name']}")
            self.assertIn(CR.REFERENCE["what"], plan)
            self.assertIn(CR.PROTOCOL[host], plan)
            self.assertIn("fake backend", plan)
            # the per-gate plans narrow
            for gate in CR.gates_of(host):
                sub = CR.render_plan(host, gate)
                for r in CR.rows_of(host, gate):
                    self.assertIn(r["name"], sub)
                for r in CR.rows_of(host):
                    if r["gate"] != gate:
                        self.assertNotIn(f"## {r['name']}", sub)

    def test_the_entry_script_renders_and_dry_runs(self):
        import contextlib
        import io
        import tempfile
        base = ROOT / "scratch"
        base.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=str(base)) as td:
            out = pathlib.Path(td) / "entry.json"
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = RUN.main(["--host", "paul", "--gate", "G2", "--out", str(out)])
            self.assertEqual(rc, 0)
            self.assertIn("g2_kl_meta_q4_k_int4_g32_q8_1", buf.getvalue())
            self.assertTrue(out.is_file())
            doc = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(doc["gate"], "G2")
            self.assertTrue(all(r["gate"] == "G2" for r in doc["results"]))
            self.assertTrue(any(r["status"] == "fail" for r in doc["results"]))

    def test_the_plan_only_writes_nothing(self):
        import io
        import contextlib
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = RUN.main(["--host", "mortar", "--plan"])
        self.assertEqual(rc, 0)
        self.assertIn("g3_q8a_cpu10", buf.getvalue())
        self.assertNotIn("Table:", buf.getvalue())


if __name__ == "__main__":
    unittest.main()