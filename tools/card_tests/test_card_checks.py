#!/usr/bin/env python3
"""tools/card_tests/test_card_checks.py - the card checks' argument handling and their PASS/FAIL
parsing, on CPU, with no card, no server and no GPU (PLAN-c1-card-checks, plus the X12 DFlash2-vs-MTP check).

    /opt/llm/saguaro/.venv/bin/python tools/card_tests/test_card_checks.py     (or python3)

Two halves, as the plan asks:

  * the arguments and the config surgery: every tool takes a run config and a port (a missing one is an
    argparse exit 2); the test copy drops the api_key, moves the log, the session/slot folder and the
    expert profile / learned-state files under the out folder (PLAN gate-read-stall item 5: the copy
    writes NOTHING into the install - a state path left under it refuses the start), and points "exe" at
    the TEST build when SAGUARO_TEST_EXE names one; --kv-streaming must carry its value; --ctx is only
    ever raised, never shrunk under the prompt (context_guard says so).
  * the PASS/FAIL parsing on RECORDED log snippets - the lines the 12-02 hand runs actually saw
    (ref/pause_check.py's mechanism, src/mm3/mm3_main.cpp's read-back note, serve/qfn_engine.py's session
    events, src/ling/ling_model.cu's elastic line, the <|role_end|> leak of the l10 incident): the evidence
    functions and the verdicts are pure, so the snippets decide the test, not a live engine.
"""
from __future__ import annotations

import http.server
import json
import sys
import threading
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cardrun          # noqa: E402
import pause            # noqa: E402
import save_restore     # noqa: E402
import end_marker       # noqa: E402
import elastic_start    # noqa: E402
import dflash_vs_mtp    # noqa: E402


# ---------------------------------------------------------------- the arguments and the config surgery


def A(p):          # the test copy resolves its out folder to an absolute path (cardrun.test_config)
    return str(Path(p).resolve())

class Arguments(unittest.TestCase):
    def test_every_tool_wants_a_config_and_a_port(self):
        for tool in ("pause", "save-restore", "end-marker", "elastic-start", "dflash-vs-mtp"):
            for argv in ([tool], [tool, "cfg.json"], [tool, "cfg.json", "8091"]):
                with self.subTest(tool=tool, argv=argv):
                    with self.assertRaises(SystemExit) as cm:
                        cardrun.parse_common(tool, argv)
                    self.assertEqual(cm.exception.code, 2)      # argparse's usage exit

    def test_the_shared_shape_parses(self):
        a = cardrun.parse_common("pause", ["pause", "cfg.json", "--port", "8091"])
        self.assertEqual((a.config, a.port), ("cfg.json", 8091))
        self.assertEqual(a.out, "scratch/pause")
        self.assertEqual(cardrun.parse_common("pause", ["x", "c", "--port", "1", "--out", "scratch/p2"]).out,
                         "scratch/p2")

    def test_a_port_must_be_a_number(self):
        with self.assertRaises(SystemExit) as cm:
            cardrun.parse_common("pause", ["pause", "cfg.json", "--port", "eighty"])
        self.assertEqual(cm.exception.code, 2)

    def test_test_exe_points_at_the_build(self):
        cfg = {"exe": "bin/saguaro-ling"}
        self.assertIsNone(cardrun.test_exe(cfg, env={}))                       # the install's, unchanged
        self.assertEqual(cardrun.test_exe(cfg, env={"SAGUARO_TEST_EXE": "build-hip/saguaro-ling"}),
                         str(Path("build-hip/saguaro-ling")))                  # a full path, kept as given (the
                                                                               #  product renders it with the platform's separators)
        # a build FOLDER that exists: the config's exe basename inside it (ref/mortar-l11.sh's shape)
        build = Path(__file__).resolve().parents[2] / "scratch" / "test_exe_build"
        build.mkdir(parents=True, exist_ok=True)
        self.assertEqual(cardrun.test_exe(cfg, env={"SAGUARO_TEST_EXE": str(build)}),
                         str(build / "saguaro-ling"))

    def test_test_copy_moves_log_sessions_key_and_port(self):
        cfg = {"exe": "bin/saguaro-mm3", "api_key": "secret", "log": "logs/live.log",
               "args": ["--pack", "p", "--kv-streaming", "on"],
               "env": {"SAGUARO_MM3_SLOT_DIR": "var/live/sessions"}}
        tc = cardrun.test_config(cfg, Path("scratch/out"), 8091, exe="/b/saguaro-mm3")
        self.assertNotIn("api_key", tc)
        self.assertEqual(tc["port"], 8091)
        self.assertTrue(tc["log"].endswith(str(Path("out", "engine.log"))))    # (the product joins paths with the platform's separators)
        self.assertEqual(tc["env"]["SAGUARO_MM3_SLOT_DIR"], A("scratch/out/sessions"))
        self.assertEqual(tc["exe"], "/b/saguaro-mm3")
        self.assertEqual(cfg["api_key"], "secret")          # the run config itself is only read

    def test_test_copy_moves_qfn_session_dir(self):
        cfg = {"exe": "bin/saguaro-qfn", "args": ["--session-dir", "var/live/sessions"]}
        tc = cardrun.test_config(cfg, Path("scratch/out"), 8091)
        self.assertEqual(tc["args"][tc["args"].index("--session-dir") + 1], A("scratch/out/sessions"))

    def test_every_state_key_moves_under_out(self):
        # PLAN gate-read-stall item 5 (ADDED 12-08): a config with each such key -> the copy has none
        # left under the install (mortar 12-08: the gate's test copy saved the expert profile into the
        # production var dir /opt/llm/saguaro/var/models/...)
        cfg = {
            "exe": "bin/saguaro-qfn",
            "log": "var/Qwen4-35B-A3B/engine.log",
            "expert_profile_save": "var/Qwen4-35B-A3B/expert-profile.bin",
            "args": ["--session-dir", "var/Qwen4-35B-A3B/sessions",
                     "--expert-profile-save", "var/Qwen4-35B-A3B/expert-profile.bin"],
            "env": {"SAGUARO_HY4_SLOT_DIR": "var/live/sessions",
                    "SAGUARO_GLM_USAGE": "var/Qwen4-35B-A3B/expert-usage.txt",
                    "SAGUARO_GLM_CPU_CAL": "var/Qwen4-35B-A3B/cpu-cal.txt",
                    "SAGUARO_HY4_Q4X_FILE": "var/Hy4-Flash/hy4-cpu-lane.txt",
                    "SAGUARO_IK2_LT_STORE": "var/Inkling/lt-picks.txt"},
        }
        tc = cardrun.test_config(cfg, Path("scratch/out"), 8091)
        var = cardrun.ROOT / "var"
        vals = [tc["log"], tc["expert_profile_save"]] + list(tc["args"]) + list(tc["env"].values())
        for v in vals:
            p = cardrun._resolved_path(v, cardrun.ROOT)
            self.assertFalse(var == p or var in p.parents, f"still under the install: {v}")
        self.assertEqual(tc["expert_profile_save"], A("scratch/out/expert-profile.bin"))
        self.assertEqual(tc["args"][tc["args"].index("--expert-profile-save") + 1],
                         A("scratch/out/expert-profile.bin"))
        self.assertEqual(tc["env"]["SAGUARO_GLM_USAGE"], A("scratch/out/expert-usage.txt"))
        self.assertEqual(tc["env"]["SAGUARO_GLM_CPU_CAL"], A("scratch/out/cpu-cal.txt"))
        self.assertEqual(tc["env"]["SAGUARO_HY4_Q4X_FILE"], A("scratch/out/hy4-cpu-lane.txt"))
        self.assertEqual(tc["env"]["SAGUARO_IK2_LT_STORE"], A("scratch/out/lt-picks.txt"))
        self.assertEqual(tc["env"]["SAGUARO_HY4_SLOT_DIR"], A("scratch/out/sessions"))

    def test_the_metal_expert_profile_save_moves_and_its_read_stays(self):
        # the Mac's stock config (b10 G4): SAGUARO_METAL_EXPERT_PROFILE_SAVE refused every step; the profile it
        # only READS stays where it is
        cfg = {"exe": "build/qfn/saguaro-qfn",
               "env": {"SAGUARO_METAL_EXPERT_PROFILE_SAVE": "var/models/Qwen4-35B-A3B/expert-profile.bin",
                       "SAGUARO_METAL_EXPERT_PROFILE": "var/models/Qwen4-35B-A3B/expert-profile.bin"}}
        tc = cardrun.test_config(cfg, Path("scratch/out"), 8091)
        self.assertEqual(tc["env"]["SAGUARO_METAL_EXPERT_PROFILE_SAVE"], A("scratch/out/expert-profile.bin"))
        self.assertEqual(tc["env"]["SAGUARO_METAL_EXPERT_PROFILE"], "var/models/Qwen4-35B-A3B/expert-profile.bin")

    def test_a_state_path_left_under_the_install_refuses_the_start(self):
        # the backstop (PLAN gate-read-stall item 5): a state path the rewrite set does not know, still
        # pointing under the install's var/ -> the copy refuses to start rather than let the engine write
        # into the production var dir
        cfg = {"exe": "bin/saguaro-qfn", "env": {"SAGUARO_SOMETHING_FILE": "var/Qwen4-35B-A3B/other.bin"}}
        with self.assertRaises(ValueError) as cm:
            cardrun.test_config(cfg, Path("scratch/out"), 8091)
        self.assertIn("var/Qwen4-35B-A3B/other.bin", str(cm.exception))

    def test_a_path_in_a_folder_the_live_config_names_its_state_in_refuses(self):
        # ... or under a folder the live config itself names its state in (here its log's folder): the
        # copy's own log moves, but a state path still pointing there refuses the start
        cfg = {"exe": "bin/saguaro-qfn", "log": "logs/live.log",
               "env": {"SAGUARO_X_LOG": "logs/other.log"}}
        with self.assertRaises(ValueError) as cm:
            cardrun.test_config(cfg, Path("scratch/out"), 8091)
        self.assertIn("logs/other.log", str(cm.exception))

    def test_a_rerun_starts_with_no_saved_conversations(self):
        # the stale-evidence rule: a re-run over the same --out must not find the PREVIOUS run's
        # saved conversation (park_build's filler is deterministic), nor read logs from byte 0
        root = Path(__file__).resolve().parents[2] / "scratch" / "test_rerun"
        root.mkdir(parents=True, exist_ok=True)
        cfgp = root / "cfg.json"
        cfgp.write_text(json.dumps({"exe": "bin/saguaro-mm3"}), encoding="utf-8")
        cardrun.write_test_config(cfgp, root, 8091)
        stale = root / "sessions" / "old-conversation.json"
        stale.write_text("{}", encoding="utf-8")
        cardrun.write_test_config(cfgp, root, 8091)
        self.assertFalse(stale.exists())
        srv = cardrun.CardServer(cfgp, 8091, root)
        self.assertIsNone(srv.serve_mark)      # marks exist only once start() has run: a tool that
        self.assertEqual(srv.read_serve_log(), "")   # reads before a start sees nothing, not an old log

    def test_a_bare_session_dir_does_not_indexerror(self):
        cfg = {"exe": "bin/saguaro-qfn", "args": ["--pack", "p", "--session-dir"]}
        tc = cardrun.test_config(cfg, Path("scratch/out"), 8091)   # the config's own bad shape: left
        self.assertEqual(tc["args"], ["--pack", "p", "--session-dir"])   # for the engine, not an IndexError
        q = {"exe": "bin/saguaro-qfn", "args": ["--session-dir"]}  # save_restore's slot step gives it
        slot = cardrun.ensure_slot_dir(q, Path("scratch/out"))     # its value, no IndexError
        self.assertEqual(slot, A("scratch/out/sessions"))
        self.assertEqual(q["args"], ["--session-dir", A("scratch/out/sessions")])

    def test_ensure_slot_dir_sets_the_family_folder(self):
        cfg = {"exe": "bin/saguaro-hy4", "args": []}
        slot = cardrun.ensure_slot_dir(cfg, Path("scratch/out"))
        self.assertEqual(slot, A("scratch/out/sessions"))
        self.assertEqual(cfg["env"]["SAGUARO_HY4_SLOT_DIR"], slot)
        q = {"exe": "bin/saguaro-qfn", "args": []}
        self.assertEqual(cardrun.ensure_slot_dir(q, Path("scratch/out")), A("scratch/out/sessions"))
        self.assertIn("--session-dir", q["args"])
        with self.assertRaises(ValueError):
            cardrun.ensure_slot_dir({"exe": "saguaro-glm", "args": []}, Path("scratch/out"))

    def test_kv_streaming_takes_a_value(self):
        self.assertEqual(cardrun.kv_streaming_guard(["--pack", "p"]), "")
        self.assertEqual(cardrun.kv_streaming_guard(["--kv-streaming", "on", "--mtp"]), "")
        self.assertIn("takes a value", cardrun.kv_streaming_guard(["--kv-streaming"]))
        self.assertIn("takes a value", cardrun.kv_streaming_guard(["--kv-streaming", "--mtp"]))

    def test_set_kv_streaming_writes_the_value(self):
        cfg = {"args": ["--kv-streaming"]}                  # the hand runs' mistake: a bare flag
        save_restore.set_kv_streaming(cfg, "on")
        self.assertEqual(cfg["args"], ["--kv-streaming", "on"])
        self.assertEqual(cardrun.kv_streaming_guard(cfg["args"]), "")
        cfg = {"args": ["--kv-streaming", "off", "--mtp"]}
        save_restore.set_kv_streaming(cfg, "on")
        self.assertEqual(cfg["args"], ["--kv-streaming", "on", "--mtp"])

    def test_context_is_only_ever_raised(self):
        cfg = {"args": ["--ctx", "32768", "--max-context", "32768"], "ctx": 32768}
        cardrun.raise_context(cfg, 262144)                  # ref/mortar-l11.sh raised to the ceiling
        self.assertEqual(cfg["args"], ["--ctx", "262144", "--max-context", "262144"])
        self.assertEqual(cfg["ctx"], 262144)
        cardrun.raise_context(cfg, 4096)                    # never shrinks - the lesson
        self.assertEqual(cfg["args"], ["--ctx", "262144", "--max-context", "262144"])

    def test_context_guard_says_a_prompt_that_does_not_fit(self):
        self.assertEqual(cardrun.context_guard(8192, 8000, 80), "")
        why = cardrun.context_guard(8192, 8110, 80)          # 8110 + 80 + 8 = 8198 > 8192
        self.assertIn("does not fit", why)
        self.assertIn("never shrink", why)

    def test_family_of_reads_the_exe(self):
        for exe, fam in (("bin/saguaro-ling", "ling"), ("maya-mm3", "minimax"), ("saguaro-hy4", "hy4"),
                         ("saguaro-qfn", "qfn"), ("saguaro-ik2", "ik2"), ("saguaro-ds4", "deepseek"),
                         ("saguaro-glm", "glm")):
            self.assertEqual(cardrun.family_of({"exe": exe}), fam)

    def test_answer_of_pulls_cached_tokens(self):
        reply = {"choices": [{"message": {"content": "hi"}, "finish_reason": "stop"}],
                 "usage": {"prompt_tokens": 3012, "prompt_tokens_details": {"cached_tokens": 3000}}}
        self.assertEqual(cardrun.answer_of(reply), ("hi", "stop", 3000))
        self.assertEqual(cardrun.answer_of({"choices": [{}]}), ("", None, 0))


class PinResidency(unittest.TestCase):
    """PLAN-g4-pin-residency item 1: pause.py's test copy pins expert residency - the set ref/REPORT.md
    proved on mortar's 16 GB card (the adaptive tier / PCIe / elastic give-way move residency between
    requests there, and with it the last bits of the logits, so greedy answers differ at near-ties).
    The other steps keep the config's own residency settings (pin_residency defaults off)."""

    def test_the_pin_sets_the_proven_set(self):
        cfg = {"exe": "bin/saguaro-qfn",
               "args": ["--adapt-every", "4", "--pcie-frac", "0.25", "--prefill", "auto",
                        "--expert-profile-save", "var/m/expert-profile.bin",
                        "--expert-profile-save-every", "10", "--batch", "2"],
               "expert_profile_save": "var/m/expert-profile.bin",
               "expert_profile_save_every": 10,
               "env": {"SAGUARO_ELASTIC_SLOTS_GIVE": "1"}}
        tc = cardrun.test_config(cfg, Path("scratch/out"), 8091, pin_residency=True)
        a = tc["args"]
        self.assertEqual((a[a.index("--adapt-every") + 1], a[a.index("--pcie-frac") + 1],
                          a[a.index("--prefill") + 1]), ("0", "0", "2048"))
        self.assertNotIn("--expert-profile-save", a)       # the pin's "no --expert-profile-save"
        self.assertNotIn("--expert-profile-save-every", a)  # (and the review's nit 3: the interval
                                                           #  argument is orphaned without its target)
        self.assertNotIn("expert_profile_save", tc)        # (and the key serve's learned_profile_args
        self.assertNotIn("expert_profile_save_every", tc)  #  would turn back into the argument)
        self.assertEqual(tc["env"]["SAGUARO_ELASTIC_SLOTS_GIVE"], "0")
        self.assertIn("--batch", a)                        # the batch path stays (NOT --repeatable)

    def test_without_the_pin_nothing_changes(self):
        cfg = {"exe": "bin/saguaro-qfn",
               "args": ["--adapt-every", "4", "--expert-profile-save", "var/m/expert-profile.bin",
                        "--expert-profile-save-every", "10"],
               "env": {"SAGUARO_ELASTIC_SLOTS_GIVE": "1"}}
        tc = cardrun.test_config(cfg, Path("scratch/out"), 8091)
        self.assertEqual(tc["args"][tc["args"].index("--adapt-every") + 1], "4")   # the config's own, kept
        self.assertEqual(tc["args"][tc["args"].index("--expert-profile-save") + 1],
                         A("scratch/out/expert-profile.bin"))                      # still moved under out
        self.assertEqual(tc["args"][tc["args"].index("--expert-profile-save-every") + 1], "10")  # kept
        self.assertEqual(tc["env"]["SAGUARO_ELASTIC_SLOTS_GIVE"], "1")

    def test_the_pin_replaces_a_bare_flag_and_appends_a_missing_one(self):
        cfg = {"exe": "bin/saguaro-qfn", "args": ["--prefill", "--batch", "2"]}
        tc = cardrun.test_config(cfg, Path("scratch/out"), 8091, pin_residency=True)
        self.assertEqual(tc["args"][tc["args"].index("--prefill") + 1], "2048")   # the bare flag's value
        self.assertEqual(tc["args"][tc["args"].index("--adapt-every") + 1], "0")  # appended
        self.assertEqual(tc["args"][tc["args"].index("--pcie-frac") + 1], "0")
        self.assertEqual(tc["args"][tc["args"].index("--batch") + 1], "2")        # --batch keeps its value

    def test_drop_flag_takes_the_value_or_drops_alone(self):
        self.assertEqual(cardrun.drop_flag(["--a", "1", "--expert-profile-save", "p", "--b"],
                                           "--expert-profile-save"), ["--a", "1", "--b"])
        self.assertEqual(cardrun.drop_flag(["--expert-profile-save"], "--expert-profile-save"), [])
        # a bare flag at the end drops alone: the next argument is another flag, not its value
        self.assertEqual(cardrun.drop_flag(["--expert-profile-save", "--batch", "2"],
                                           "--expert-profile-save"), ["--batch", "2"])


class Readiness(unittest.TestCase):
    """cardrun.health_status is health.sh's rule in python (tools/test_card_tools.py pins the bash one)."""

    def status_for(self, body, code):
        class H(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                data = body.encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *a):
                pass

        srv = http.server.HTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            return cardrun.health_status(srv.server_address[1])
        finally:
            srv.shutdown()
            srv.server_close()

    def test_ready_failed_loading(self):
        self.assertEqual(self.status_for('{"status": "ok", "model": "m"}', 200), "ready")
        self.assertEqual(self.status_for('{"status": "failed", "error": "the engine exited"}', 503), "failed")
        self.assertEqual(self.status_for('{"status": "loading", "line": "loading the model ..."}', 503),
                         "loading")

    def test_a_loading_line_that_mentions_failed_stays_loading(self):
        body = ('{"status": "loading", "line": "layer 7 failed to warm, retrying"}')
        self.assertEqual(self.status_for(body, 503), "loading")

    def test_a_closed_port_is_loading(self):
        import socket
        s = socket.socket()
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
        s.close()
        self.assertEqual(cardrun.health_status(port), "loading")


# ---------------------------------------------------------------- PASS/FAIL on recorded log snippets

class PauseParsing(unittest.TestCase):
    SERVE_ANSWER = ("[saguaro] priority: a low answer paused at 30 tokens for a normal-priority request (1 "
                    "waiting)\n[saguaro] fair slice: 30 tokens written, the engine goes to the next request\n")
    SERVE_READ = ("[saguaro] priority: a low prompt read paused at 4,096 of 8,012 prompt tokens for a "
                  "normal-priority request (1 waiting)\n"
                  "[saguaro] priority: the low prompt read continued: 4,096 of 8,012 tokens reused\n")

    def test_answer_mode_finds_its_line(self):
        ev = pause.pause_evidence(self.SERVE_ANSWER, "answer")
        self.assertTrue(ev["paused"])
        self.assertIn("answer paused at 30 tokens", ev["pause_line"])

    def test_read_mode_finds_pause_and_resume(self):
        ev = pause.pause_evidence(self.SERVE_READ, "read")
        self.assertTrue(ev["paused"])
        self.assertTrue(ev["continued"])
        self.assertIn("4,096 of 8,012 tokens reused", ev["continue_line"])

    def test_a_missing_pause_line_is_the_fail(self):
        ev = pause.pause_evidence("[saguaro] sampling defaults from the config: temperature=0.9\n", "answer")
        self.assertFalse(ev["paused"])
        res = {"mode": "answer", "low_tokens": 160, "low_tokens_while_normal_ran": 0, "normal_answer": "51",
               "normal_s": 1.2, "same_as_control": True, "low_answered": True, "low_tail": "x",
               "control_tail": "x", "evidence": ev}
        ok, line = pause.pause_verdict(res)
        self.assertFalse(ok)
        self.assertIn("READY", line)

    def test_a_failed_cut_request_is_named_not_just_missing(self):
        ev = pause.pause_evidence(self.SERVE_ANSWER, "answer")
        res = {"mode": "answer", "low_tokens": 160, "low_tokens_while_normal_ran": None,
               "normal_answer": None, "normal_s": 0.0, "same_as_control": True, "low_answered": True,
               "normal_error": "RuntimeError: HTTP 500 from the server: engine died",
               "low_tail": "x", "control_tail": "x", "evidence": ev}
        ok, line = pause.pause_verdict(res)
        self.assertFalse(ok)
        self.assertIn("did not answer", line)
        self.assertIn("HTTP 500", line)

    def test_a_cut_answer_that_differs_fails(self):
        ev = pause.pause_evidence(self.SERVE_ANSWER, "answer")
        res = {"mode": "answer", "low_tokens": 160, "low_tokens_while_normal_ran": 0, "normal_answer": "51",
               "normal_s": 1.2, "same_as_control": False, "low_answered": True, "low_tail": "apple",
               "control_tail": "apricot", "evidence": ev}
        ok, line = pause.pause_verdict(res)
        self.assertFalse(ok)
        self.assertIn("differs", line)

    def test_a_residency_floor_mismatch_is_a_note_not_a_fail(self):
        # PLAN-g4-pin-residency item 3: the mismatch's control re-run also differs -> the box's answers
        # are not reproducible to the byte here, so the mismatch is the residency floor, not the pause:
        # a NOTE carrying both control answers, and still ok (the gate's rc 0)
        ev = pause.pause_evidence(self.SERVE_ANSWER, "answer")
        res = {"mode": "answer", "low_tokens": 160, "low_tokens_while_normal_ran": 0, "normal_answer": "51",
               "normal_s": 1.2, "same_as_control": False, "low_answered": True, "low_tail": "apple",
               "control_tail": "apricot", "control2_tail": "apricot!", "residency_floor": True,
               "evidence": ev}
        ok, line = pause.pause_verdict(res)
        self.assertTrue(ok, line)
        self.assertIn("NOTE: residency floor", line)
        self.assertIn("apricot", line)                       # both control answers ...
        self.assertIn("apricot!", line)                      # ... carried in the NOTE

    def test_a_clean_run_passes(self):
        ev = pause.pause_evidence(self.SERVE_READ, "read")
        res = {"mode": "read", "low_tokens": 64, "low_tokens_while_normal_ran": 0, "normal_answer": "51",
               "normal_s": 1.2, "same_as_control": True, "low_answered": True, "low_tail": "a",
               "control_tail": "a", "evidence": ev}
        ok, line = pause.pause_verdict(res)
        self.assertTrue(ok, line)


class SaveRestoreParsing(unittest.TestCase):
    ENGINE_MM3 = ("mm3 sessions: folder /out/sessions: 1 saved conversation(s)\n"
                  "mm3 sessions: read back a saved conversation of 3012 tokens in 0.4 s\n")
    SERVE_QFN = ("[saguaro] sessions: saved a 3,012-token conversation to disk on shutdown (1.2 GB, 2.1 s)\n"
                 "[saguaro] sessions: reading a 3,012-token conversation back from disk (1.2 GB, 0.4 s)\n"
                 "[saguaro] sessions: switched to a 3,012-token conversation from disk (0.9 s onto the GPU)\n")

    def test_mm3_read_back_line(self):
        ev = save_restore.readback_evidence(self.ENGINE_MM3, "")
        self.assertIn("read back a saved conversation of 3012 tokens", ev["read_line"])

    def test_qfn_session_events(self):
        ev = save_restore.readback_evidence("", self.SERVE_QFN)
        self.assertIn("from disk", ev["read_line"])       # "reading ... back from disk" / "switched to ... from disk"
        self.assertIn("saved a 3,012-token conversation to disk", ev["save_line"])

    def test_qfn_turn_save_line(self):
        # the b10 G4 run's wording (mortar 12-19): a turn save, not the shutdown's "to disk"
        ev = save_restore.readback_evidence("", "[saguaro] sessions: saved a 3,052-token conversation after its "
                                                "turn (slot0): 238 MB appended (0.1 s, in the background)\n")
        self.assertIn("saved a 3,052-token conversation after its turn", ev["save_line"])

    def test_the_turns_ask_with_the_thinking_off(self):
        # 48-token answers: with thinking on (Qwen4's default high) the reasoning took all 48, content ''
        self.assertEqual(save_restore.NO_THINK, {"chat_template_kwargs": {"enable_thinking": False}})

    def test_no_read_back_line_fails(self):
        ev = save_restore.readback_evidence("mm3 sessions: folder /out/sessions: 0 saved conversation(s)\n", "")
        self.assertIsNone(ev["read_line"])
        res = {"turn1_answered": True, "turn2_answered": True, "turn1_tokens": 3012, "turn1_tail": "a",
               "turn2_tail": "b", "cached_tokens": 0, "read_line": ev["read_line"],
               "save_line": ev["save_line"], "slot_files": 0}
        ok, line = save_restore.save_verdict(res)
        self.assertFalse(ok)
        self.assertIn("read it back", line)

    def test_a_save_gate_is_named_not_just_missed(self):
        # hy4 with --kv-streaming on ignores SAGUARO_HY4_SLOT_DIR (src/hy4/hy4_main.cpp:983) and says so at the
        # load - the FAIL must name those words, not blame the restart
        gate = ("saguaro hy4 sessions: conversations are not saved with KV streaming or a drafter "
                "loaded (SAGUARO_HY4_SLOT_DIR ignored)\n")
        ev = save_restore.readback_evidence(gate, "")
        self.assertIn("SLOT_DIR ignored", ev["gate_line"])
        self.assertIsNone(ev["read_line"])
        res = {"turn1_answered": True, "turn2_answered": True, "turn1_tokens": 3012, "turn1_tail": "a",
               "turn2_tail": "b", "cached_tokens": 0, "read_line": None, "save_line": None,
               "gate_line": ev["gate_line"], "slot_files": 0}
        ok, line = save_restore.save_verdict(res)
        self.assertFalse(ok)
        self.assertIn("saves no conversations", line)
        self.assertIn("SAGUARO_HY4_SLOT_DIR ignored", line)

    def test_cached_tokens_zero_fails_even_with_the_line(self):
        res = {"turn1_answered": True, "turn2_answered": True, "turn1_tokens": 3012, "turn1_tail": "a",
               "turn2_tail": "b", "cached_tokens": 0,
               "read_line": "read back a saved conversation of 3012 tokens in 0.4 s",
               "save_line": None, "slot_files": 2}
        ok, line = save_restore.save_verdict(res)
        self.assertFalse(ok)
        self.assertIn("cached_tokens", line)

    def test_a_restored_turn_passes(self):
        res = {"turn1_answered": True, "turn2_answered": True, "turn1_tokens": 3012, "turn1_tail": "a",
               "turn2_tail": "b", "cached_tokens": 3000,
               "read_line": "read back a saved conversation of 3012 tokens in 0.4 s",
               "save_line": None, "slot_files": 2}
        ok, line = save_restore.save_verdict(res)
        self.assertTrue(ok, line)


class EndMarkerParsing(unittest.TestCase):
    def test_a_leaked_role_end_fails(self):
        answers = [("What is 17 * 3? Answer with the number only.",
                    {"content": "51<|role_end|>", "finish": "stop"})]
        res = end_marker.marker_evidence(answers, cardrun.END_MARKERS["ling"])
        ok, line = end_marker.end_marker_verdict(res)
        self.assertFalse(ok)
        self.assertIn("role_end", line)

    def test_a_tagged_hy4_marker_leaks_by_shape(self):
        answers = [("q", {"content": "hello <｜hy_end:think｜>", "finish": "stop"})]
        res = end_marker.marker_evidence(answers, cardrun.END_MARKERS.get("hy4", []))
        ok, line = end_marker.end_marker_verdict(res)
        self.assertFalse(ok)
        self.assertIn("hy_end", line)

    def test_a_clean_natural_stop_passes(self):
        answers = [("What is 17 * 3? Answer with the number only.", {"content": "51", "finish": "stop"}),
                   ("Say hello in one short sentence.", {"content": "Hello!", "finish": "stop"})]
        res = end_marker.marker_evidence(answers, cardrun.END_MARKERS["ling"])
        ok, line = end_marker.end_marker_verdict(res)
        self.assertTrue(ok, line)

    def test_an_answer_cut_at_max_tokens_fails(self):
        answers = [("q", {"content": "many words", "finish": "length"})]
        res = end_marker.marker_evidence(answers, cardrun.END_MARKERS["ling"])
        ok, line = end_marker.end_marker_verdict(res)
        self.assertFalse(ok)
        self.assertIn("natural stop", line)


class ElasticParsing(unittest.TestCase):
    LING_ON = ("ling elastic: kv=on yarn=off (SAGUARO_LING_YARN_ELASTIC=0)\n"
               "ling elastic: CUDA0 layer 7 gives 12 expert slots (90 MB) to the context cache: 3 left\n")
    LING_OFF = "ling elastic: kv=off (no CUDA virtual memory management) yarn=off\n"
    HY4_OFF = ("NOTE elastic KV rows off: the driver refused the reservation (hip 1001) - a context's rows "
               "are allocated whole at the load, as before\n")

    def test_the_on_line_says_on(self):
        ev = elastic_start.elastic_evidence(self.LING_ON)
        self.assertTrue(ev["said_on"])
        self.assertEqual(ev["off_lines"], [])
        # a refused grow is named by the engine and rides the evidence (ref/mortar-l11.sh's grow/refuse row)
        ev2 = elastic_start.elastic_evidence(self.LING_ON +
                                             "ling elastic: CUDA0 the driver refused a context-cache "
                                             "granule: out of memory\n")
        self.assertEqual(len(ev2["refuse_lines"]), 1)

    def test_a_loose_off_word_does_not_condemn(self):
        # only the engines' own OFF words condemn (kv=off / "rows off:" / "off:"); an elastic line
        # that merely mentions another switch being off stays an on line
        ev = elastic_start.elastic_evidence("ling elastic: kv=on yarn=off, expert dropout off\n")
        self.assertEqual(ev["off_lines"], [])
        self.assertTrue(ev["said_on"])

    def test_the_qfn_segments_yield_line_is_not_an_off_line(self):
        # p40-g4-diag: one NVIDIA card with "vram_elastic" - the engine's yield line (generate.cpp) must not read
        # as an OFF word; the give-off line it replaces does
        ev = elastic_start.elastic_evidence(
            "saguaro generate: --vram-elastic yields to SAGUARO_ELASTIC_SLOTS_GIVE: the expert cache opens in VMM "
            "and the give path lends the picture encoder its room (VLEND); the VRAM command is not answered\n")
        self.assertEqual(ev["off_lines"], [])
        ev = elastic_start.elastic_evidence(
            "saguaro batch: SAGUARO_ELASTIC_SLOTS_GIVE is off: an expert cache is not in VMM\n")
        self.assertTrue(ev["off_lines"])

    def test_an_off_line_condemns_the_start(self):
        for log in (self.LING_OFF, self.HY4_OFF):
            ev = elastic_start.elastic_evidence(log)
            self.assertTrue(ev["off_lines"], log[:40])
            res = {"answered": True, "tail": "a", "prompt_tokens": 8000,
                   "before": {"used": 10**10, "kv": 10**8, "source": "metrics"},
                   "after": {"used": 11 * 10**10, "kv": 2 * 10**8, "source": "metrics"}, "evidence": ev}
            ok, line = elastic_start.elastic_verdict(res)
            self.assertFalse(ok)
            self.assertIn("not elastic", line)

    def test_no_growth_across_the_read_fails(self):
        ev = elastic_start.elastic_evidence(self.LING_ON)
        res = {"answered": True, "tail": "a", "prompt_tokens": 8000,
               "before": {"used": 10**10, "kv": 10**8, "source": "metrics"},
               "after": {"used": 10**10, "kv": 10**8, "source": "metrics"}, "evidence": ev}
        ok, line = elastic_start.elastic_verdict(res)
        self.assertFalse(ok)
        self.assertIn("did not grow", line)

    def test_before_and_after_from_different_sources_do_not_compare(self):
        # an engine-parts sum from /metrics against a whole-card used figure from the smi tool is not
        # a grow measurement - name the mismatch instead of judging it
        ev = elastic_start.elastic_evidence(self.LING_ON)
        res = {"answered": True, "tail": "a", "prompt_tokens": 8000,
               "before": {"used": 10**10, "kv": 10**8, "source": "metrics"},
               "after": {"used": 11 * 10**10, "kv": None, "source": "nvidia-smi"}, "evidence": ev}
        ok, line = elastic_start.elastic_verdict(res)
        self.assertFalse(ok)
        self.assertIn("different sources", line)

    def test_a_growing_elastic_start_passes(self):
        ev = elastic_start.elastic_evidence(self.LING_ON)
        res = {"answered": True, "tail": "a", "prompt_tokens": 8000,
               "before": {"used": 10**10, "kv": 10**8, "source": "metrics"},
               "after": {"used": 11 * 10**10, "kv": 2 * 10**8, "source": "metrics"}, "evidence": ev}
        ok, line = elastic_start.elastic_verdict(res)
        self.assertTrue(ok, line)

    def test_nvidia_smi_rows_on_a_multi_gpu_box(self):
        # csv,noheader,nounits prints one row per GPU: a 2-GPU box answers "123\\n456"
        self.assertEqual(elastic_start.parse_smi_values("123\n456\n"), [123.0, 456.0])
        self.assertEqual(elastic_start.parse_smi_values("811"), [811.0])
        self.assertEqual(elastic_start.parse_smi_values("[N/A]\n"), [])

    def test_vram_from_the_metrics_gpu_map(self):
        m = {"gpu_map": [{"dev": 0, "parts": {"weights": 8 * 10**9, "kv": 10**8, "act": 10**7,
                                              "rest": 10**8, "other": 0, "vision": 0, "prompt": 0,
                                              "tp": 0, "drafter": 0, "pool": 0, "helper": 0}}]}
        v = elastic_start.vram_from_metrics(m)
        self.assertEqual(v["kv"], 10**8)
        self.assertGreater(v["used"], v["kv"])
        self.assertIsNone(elastic_start.vram_from_metrics({"gpu_map": None}))


class DflashVsMtp(unittest.TestCase):
    """tools/card_tests/dflash_vs_mtp.py: the two runs' args, and the verdict pinned by RECORDED engine logs - the
    INFO drafter flags (src/program/generate.cpp `mtp=%d dflash=%d`) and the DONE draft counters
    (`DONE generated prompt_tokens prompt_ms decode_ms finish accepted offered reused`)."""

    CODE = "code answer"
    CHAT = "chat answer"
    ANS = [(CODE, "stop"), (CHAT, "stop")]

    def dflash_log(self, gen1=210, gen2=90, off1=150, off2=55, acc1=120, acc2=40, dm1=4000.0, dm2=1500.0):
        return ("INFO context=32768 engine_kind=glm-fast experts=1024 mtp=0 dflash=1 vision_lend=0\n"
                f"DONE {gen1} 100 500.0 {dm1} stop {acc1} {off1} 0 0 0\n"
                f"DONE {gen2} 40 300.0 {dm2} stop {acc2} {off2} 0 0 0")

    def mtp_log(self, mtp=1, dflash=0):
        return ("INFO context=32768 engine_kind=glm-fast mtp=%d dflash=%d\n"
                "DONE 150 100 200.0 3000.0 stop 0 0 0 0 0\n"
                "DONE 150 40 150.0 1500.0 stop 0 0 0 0 0" % (mtp, dflash))

    def test_drop_flag_takes_the_value_or_drops_alone(self):
        self.assertEqual(dflash_vs_mtp.drop_flag(["a", "--dflash", "x.gguf", "b"], "--dflash"), ["a", "b"])
        self.assertEqual(dflash_vs_mtp.drop_flag(["a", "--dflash", "--parallel", "1"], "--dflash"),
                         ["a", "--parallel", "1"])            # valueless: only the flag goes
        self.assertEqual(dflash_vs_mtp.drop_flag(["a"], "--dflash"), ["a"])

    def test_variant_args_drops_then_sets_dflash(self):
        va = dflash_vs_mtp.variant_args(["--max-context", "32768", "--dflash", "/old/gg", "--parallel", "1"], "/new")
        self.assertEqual(va["mtp"], ["--max-context", "32768", "--parallel", "1"])
        self.assertEqual(va["dflash2"], ["--max-context", "32768", "--parallel", "1", "--dflash", "/new"])
        self.assertNotIn("--dflash", va["mtp"])

    def test_baseline_label_follows_the_gpu_count(self):
        self.assertEqual(dflash_vs_mtp.baseline_label({"gpu": [0]}), "no drafting")   # one card: MTP block is off
        self.assertEqual(dflash_vs_mtp.baseline_label({}), "no drafting")
        self.assertEqual(dflash_vs_mtp.baseline_label({"gpu": [0, 1]}), "the MTP block")

    def test_max_context_of_reads_both_spellings(self):
        self.assertEqual(dflash_vs_mtp.max_context_of(["--max-context", "65536"]), 65536)
        self.assertEqual(dflash_vs_mtp.max_context_of(["--ctx", "131072"]), 131072)
        self.assertEqual(dflash_vs_mtp.max_context_of(["--parallel", "1"]), 32768)

    def test_parse_facts_reads_the_drafter_and_the_draft_counters(self):
        f = dflash_vs_mtp.parse_facts(self.dflash_log(), self.ANS)
        self.assertEqual((f["mtp"], f["dflash"]), (0, 1))
        self.assertEqual((f["generated"], f["drafts_offered"], f["drafts_accepted"]), (300, 205, 160))
        self.assertTrue(f["answered"])
        self.assertAlmostEqual(dflash_vs_mtp.tok_s(f), 300 / 5.5, places=3)
        self.assertIsNone(dflash_vs_mtp.tok_s({"generated": 0, "decode_ms": 0}))

    def test_parse_facts_not_answered_without_a_clean_stop(self):
        f = dflash_vs_mtp.parse_facts(self.dflash_log(), [(self.CODE, "stop"), (self.CHAT, "length")])
        self.assertFalse(f["answered"])
        self.assertFalse(dflash_vs_mtp.parse_facts(self.dflash_log(), [("", "stop"), (self.CHAT, "stop")])["answered"])

    def test_pass_drafted_and_answered(self):
        ok, line = dflash_vs_mtp.compare(dflash_vs_mtp.parse_facts(self.mtp_log(), self.ANS),
                                         dflash_vs_mtp.parse_facts(self.dflash_log(), self.ANS), "the MTP block")
        self.assertTrue(ok, line)
        self.assertIn("DFlash2 54.5 vs the MTP block 66.7 tok/s", line)   # 300/5.5 against 300/4.5
        self.assertIn("answers match", line)

    def test_fail_the_drafter_never_ran(self):
        d = dflash_vs_mtp.parse_facts(self.dflash_log().replace("dflash=1", "dflash=0"), self.ANS)
        ok, line = dflash_vs_mtp.compare(dflash_vs_mtp.parse_facts(self.mtp_log(), self.ANS), d, "the MTP block")
        self.assertFalse(ok)
        self.assertIn("did not run on this card", line)

    def test_fail_loaded_but_never_proposed(self):
        d = dflash_vs_mtp.parse_facts(self.dflash_log(off1=0, off2=0, acc1=0, acc2=0), self.ANS)
        ok, line = dflash_vs_mtp.compare(dflash_vs_mtp.parse_facts(self.mtp_log(), self.ANS), d, "the MTP block")
        self.assertFalse(ok)
        self.assertIn("drafted no tokens", line)

    def test_fail_proposals_never_kept(self):
        d = dflash_vs_mtp.parse_facts(self.dflash_log(acc1=0, acc2=0), self.ANS)
        ok, line = dflash_vs_mtp.compare(dflash_vs_mtp.parse_facts(self.mtp_log(), self.ANS), d, "the MTP block")
        self.assertFalse(ok)
        self.assertIn("never matched", line)

    def test_fail_baseline_still_has_the_drafter(self):
        m = dflash_vs_mtp.parse_facts(self.mtp_log(mtp=0, dflash=1), self.ANS)
        ok, line = dflash_vs_mtp.compare(m, dflash_vs_mtp.parse_facts(self.dflash_log(), self.ANS), "the MTP block")
        self.assertFalse(ok)
        self.assertIn("--dflash was not dropped", line)

    def test_fail_answers_differ_drafting_must_be_lossless(self):
        d = dflash_vs_mtp.parse_facts(self.dflash_log(), [(self.CODE, "stop"), ("different", "stop")])
        ok, line = dflash_vs_mtp.compare(dflash_vs_mtp.parse_facts(self.mtp_log(), self.ANS), d, "the MTP block")
        self.assertFalse(ok)
        self.assertIn("answers differ", line)

    def test_answers_not_compared_when_a_side_failed(self):
        d = dflash_vs_mtp.parse_facts(self.dflash_log(), [(self.CODE, "stop"), (self.CHAT, "length")])
        ok, line = dflash_vs_mtp.compare(dflash_vs_mtp.parse_facts(self.mtp_log(), self.ANS), d, "the MTP block")
        self.assertFalse(ok)                       # the unfinished DFlash2 run fails on its own
        self.assertIn("not compared", line)


class ToolHelp(unittest.TestCase):
    """--help describes the TOOL, not the helper (the nit: parse_common used cardrun's own docstring)."""

    def test_each_help_names_its_tool(self):
        import subprocess
        root = Path(__file__).resolve().parents[2]
        for tool, phrase in (("pause", "pause check as a tool"),
                             ("save_restore", "save/restore check as a tool"),
                             ("end_marker", "end-marker check as a tool"),
                             ("elastic_start", "elastic-start check as a tool"),
                             ("dflash_vs_mtp", "the X12 card check as a tool"),
                             ("pcie_fast_link_ab", "the SAGUARO_PCIE_FAST_LINK card A/B")):
            with self.subTest(tool=tool):
                r = subprocess.run([sys.executable, f"tools/card_tests/{tool}.py", "--help"],
                                   capture_output=True, text=True, cwd=str(root), timeout=60)
                self.assertEqual(r.returncode, 0)
                self.assertIn(phrase, r.stdout)
                self.assertNotIn("one helper", r.stdout)


class ToolsCompile(unittest.TestCase):
    def test_the_card_check_modules_import_and_help(self):
        import py_compile
        for f in ("cardrun.py", "pause.py", "save_restore.py", "end_marker.py", "elastic_start.py",
                  "dflash_vs_mtp.py", "pcie_fast_link_ab.py"):
            py_compile.compile(str(Path(__file__).resolve().parent / f), doraise=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
