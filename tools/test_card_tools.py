#!/usr/bin/env python3
"""tools/test_card_tools.py - PLAN-p124t2, no card and no model: the card tests' readiness probe
(tools/card_tests/health.sh) must SEE the failed-load state of /health and let the loop stop at once,
instead of waiting the full 20 min while the server stands with the error page (serve/server.py's
LoadState: 503 {"status": "failed", "error": ...}; while loading 503 {"status": "loading", ...}; the
running Service answers 200).  A fake /health on 127.0.0.1 answers each state and health_status, run
under bash with curl, must name it.  This is also the bash -n gate for every tools/card_tests script - and, from
PLAN-g3-baseline-tag-build, the 3.2-safe lint for layer_pause.sh: the Mac's /bin/bash is 3.2.57, and this host's
bash -n parses with bash 5, so the lint catches the bash-4-only syntax statically.  And from
PLAN-g4-pressure-cleanup, the two shared helpers health.sh adds: step_sessions_clean (the step's own session
saves go when the step ends, PASS or FAIL, --keep-work keeps them) and step_room_check (the disk-space
pre-check: refuse under (expected + margin) free), on temp dirs.

    /opt/llm/saguaro/.venv/bin/python tools/test_card_tools.py     (or python3; needs bash and curl)"""
import http.server
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CARD_TESTS = ROOT / "tools" / "card_tests"
HEALTH_SH = CARD_TESTS / "health.sh"
LAYER_PAUSE_SH = CARD_TESTS / "layer_pause.sh"

# bash-4+ syntax macOS's /bin/bash (3.2.57 - the shell layer_pause.sh runs under on the Mac) cannot parse or run.
# This host's bash -n is a bash 5 parser, which accepts all of it, so the static lint below is the check that
# stands in for a 3.2 parser.  The patterns are the high-confidence bash-4+ ones: mapfile/readarray and
# associative arrays and coproc (4.0), the ${v,,}/${v^^} case-modification (4.0) and ${v@...} transformation
# (4.3), negative array subscripts (not 3.2's), wait -n (5.0), EPOCHREALTIME (5.0) and SRANDOM (5.1).
BASH4_ONLY = (
    (r"\bmapfile\b", "mapfile is bash 4.0+"),
    (r"\breadarray\b", "readarray is bash 4.0+"),
    (r"\b(?:declare|typeset|local)\s+-[A-Za-z]*A\b", "associative arrays are bash 4.0+"),
    (r"\bcoproc\b", "coproc is bash 4.0+"),
    (r"\$\{[A-Za-z_][A-Za-z0-9_]*[,\^@]", "case-modification / @-transformation is bash 4.0+/4.3+"),
    (r"\$\{[A-Za-z_][A-Za-z0-9_]*\[\s*-", "negative array subscripts are not bash 3.2's"),
    (r"\bwait\s+-n\b", "wait -n is bash 5.0+"),
    (r"\bEPOCHREALTIME\b", "EPOCHREALTIME is bash 5.0+"),
    (r"\bSRANDOM\b", "SRANDOM is bash 5.1+"),
)


def strip_shell_comments(text: str) -> str:
    """The text without `#` comments: a `#` starts one at a line's start or after whitespace and only outside
    single/double quotes (the quote state is tracked per line; a `#` inside a quoted string is literal).  The
    heredoc bodies and multi-line strings the card tests use are not modelled - a `#` or a quote inside them is
    read as the line's own - and none of them carries a bash-4 pattern or an unbalanced quote that would matter
    here."""
    out = []
    for line in text.splitlines():
        quote = ""
        cut = len(line)
        i = 0
        while i < len(line):
            c = line[i]
            if quote:
                if c == quote:
                    quote = ""
                elif c == "\\" and quote == '"':
                    i += 1                      # (an escaped char inside double quotes is not the closing quote)
            else:
                if c in "'\"":
                    quote = c
                elif c == "#" and (i == 0 or line[i - 1] in " \t"):
                    cut = i
                    break
            i += 1
        out.append(line[:cut])
    return "\n".join(out)


def health_status_for(body, code):
    """The word health_status prints for a /health answering exactly (code, body)."""
    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            data = body.encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    srv = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        return probe("health_status %d" % srv.server_address[1])
    finally:
        srv.shutdown()
        srv.server_close()


def probe(command):
    """Run bash with health.sh sourced the way the card tests source it, under set -eu like park.sh."""
    out = subprocess.run(["bash", "-c", 'set -eu; . "%s"; %s' % (HEALTH_SH, command)],
                         capture_output=True, text=True, timeout=30)
    assert out.returncode == 0, out.stderr
    return out.stdout.strip()


class ReadinessProbeTest(unittest.TestCase):
    def test_failed_load_is_seen_at_once(self):
        # the failed-load /health, the shape LoadState.fail + LoadState.health send (issue #20): the readiness
        # loop takes this as its stop signal instead of waiting 240 x 5 s for a 200 that will never come
        body = ('{"status": "failed", "model": "qwen3.8-flash-next", "elapsed_s": 41, '
                '"line": "the engine exited before it was ready", "supervisor": null, '
                '"error": "the engine exited before it was ready (see scratch/x/engine.log)"}')
        self.assertEqual(health_status_for(body, 503), "failed")

    def test_still_loading_keeps_the_loop_waiting(self):
        body = ('{"status": "loading", "model": "m", "elapsed_s": 3, "line": "loading the model ...", '
                '"supervisor": null}')
        self.assertEqual(health_status_for(body, 503), "loading")

    def test_the_running_service_is_ready(self):
        self.assertEqual(health_status_for('{"status": "ok", "max_context": 131072, "model": "m"}', 200),
                         "ready")

    def test_a_closed_port_is_loading_not_failed(self):
        # a server that EXITED ends the loop through the script's own kill -0 check, not through /health
        import socket
        s = socket.socket()
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
        s.close()
        self.assertEqual(probe("health_status %d" % port), "loading")

    def test_no_other_state_reads_as_failed(self):
        # a loading answer whose engine line merely mentions a failed something stays "loading"
        body = ('{"status": "loading", "model": "m", "elapsed_s": 9, "line": "layer 7 failed to warm, '
                'retrying", "supervisor": null}')
        self.assertEqual(health_status_for(body, 503), "loading")

    def test_health_sh_is_bash_clean(self):
        subprocess.run(["bash", "-n", str(HEALTH_SH)], check=True)

    def test_card_test_scripts_are_bash_clean(self):
        major = subprocess.run(["bash", "-c", "echo ${BASH_VERSINFO[0]}"], capture_output=True, text=True).stdout
        # (a CUDA box's script; bash 3.2, the Mac's, cannot parse its PYTHON default)
        needs_4 = {"k4c_glm_start_batch.sh"} if int(major or 0) < 4 else set()
        for f in sorted(CARD_TESTS.glob("*.sh")):
            if f.name not in needs_4:
                subprocess.run(["bash", "-n", str(f)], check=True)


class LayerPauseBash32(unittest.TestCase):
    """layer_pause.sh runs on a Mac under /bin/bash 3.2.57 (PLAN-g3-baseline-tag-build): this host's bash is 5.x,
    so its `bash -n` cannot see 3.2's parser or its missing builtins (mapfile and the rest).  The `bash -n` here
    is the parse gate the plan names; the lint (BASH4_ONLY) is the static check that stands in for a 3.2 parser."""

    def test_layer_pause_sh_is_bash_n_clean(self):
        subprocess.run(["bash", "-n", str(LAYER_PAUSE_SH)], check=True)

    def test_layer_pause_sh_has_no_bash4_only_syntax(self):
        text = strip_shell_comments(LAYER_PAUSE_SH.read_text(encoding="utf-8"))
        for pat, why in BASH4_ONLY:
            m = re.search(pat, text)
            if m:
                line = text[:m.start()].count("\n") + 1
                self.fail(f"{LAYER_PAUSE_SH.name}:{line}: {why} (matched {m.group(0)!r}) - the Mac's bash 3.2 "
                          "cannot run it")


def layer_pause_config_writer():
    """The config-writing python layer_pause.sh pipes to `python -` (its "could not write the test
    config" heredoc), taken from the script itself so a test runs the real writer, not a copy of it."""
    text = LAYER_PAUSE_SH.read_text(encoding="utf-8")
    head = "<<'PY' || fail \"could not write the test config\""
    i = text.index(head) + len(head)
    j = text.index("\nPY\n", i)
    return text[i:j]


class LayerPauseConfigWriter(unittest.TestCase):
    """The test copy layer_pause.sh writes (PLAN-g4-pin-residency): residency pinned - the adaptive
    tier / PCIe / elastic give-way off, a fixed prompt chunk - so the cut and the control answer
    byte-comparably on a card that does not hold every expert (ref/REPORT.md's mortar diagnosis), and
    the expert profile kept under the run's --out folder: item 1's pin, item 2's "no write into the
    install under test"."""

    OUT = ROOT / "scratch" / "test_layer_pause_writer"

    def write(self, cfg):
        self.OUT.mkdir(parents=True, exist_ok=True)
        cfgp = self.OUT / "cfg.json"
        cfgp.write_text(json.dumps(cfg), encoding="utf-8")
        subprocess.run([sys.executable, "-c", layer_pause_config_writer(), str(cfgp),
                        str(self.OUT / "tc.json"), str(self.OUT / "sessions"),
                        str(self.OUT / "engine.log"), str(self.OUT)], check=True)
        return json.loads((self.OUT / "tc.json").read_text(encoding="utf-8"))

    def test_the_copy_pins_residency(self):
        tc = self.write({"exe": "build-hip/qfn/saguaro-qfn",
                         "args": ["--prefill", "auto", "--batch", "2"],
                         "env": {"SAGUARO_ELASTIC_SLOTS_GIVE": "1"}})
        a = tc["args"]
        self.assertEqual((a[a.index("--adapt-every") + 1], a[a.index("--pcie-frac") + 1],
                          a[a.index("--prefill") + 1]), ("0", "0", "2048"))
        self.assertEqual(tc["env"]["SAGUARO_ELASTIC_SLOTS_GIVE"], "0")
        self.assertEqual(a[a.index("--batch") + 1], "2")        # the batch path stays (NOT --repeatable)

    def test_a_bare_flag_gets_its_value_and_a_missing_one_is_appended(self):
        tc = self.write({"exe": "saguaro-qfn", "args": ["--prefill"]})
        a = tc["args"]
        self.assertEqual(a[a.index("--prefill") + 1], "2048")
        self.assertEqual(a[a.index("--adapt-every") + 1], "0")
        self.assertEqual(a[a.index("--pcie-frac") + 1], "0")

    def test_the_expert_profile_stays_under_out_not_in_the_install(self):
        tc = self.write({"exe": "saguaro-qfn",
                         "args": ["--expert-profile", "var/m/expert-profile.bin",
                                  "--expert-profile-save", "/opt/llm/saguaro/var/m/expert-profile.bin"],
                         "expert_profile_save": "/opt/llm/saguaro/var/m/expert-profile.bin",
                         "env": {"SAGUARO_METAL_EXPERT_PROFILE_SAVE": "/opt/llm/saguaro/var/m/x.bin"}})
        a = tc["args"]
        self.assertEqual(a[a.index("--expert-profile-save") + 1], str(self.OUT / "expert-profile.bin"))
        self.assertEqual(tc["expert_profile_save"], str(self.OUT / "expert-profile.bin"))
        self.assertEqual(tc["env"]["SAGUARO_METAL_EXPERT_PROFILE_SAVE"], str(self.OUT / "x.bin"))
        self.assertEqual(a[a.index("--expert-profile") + 1], "var/m/expert-profile.bin")   # the load: read-only

    def test_a_bare_expert_profile_save_gets_the_out_folder_path(self):
        # the review's nit 2: a bare --expert-profile-save left in place would have the engine save to its
        # default path - possibly inside the install under test (the very write item 2 removes)
        tc = self.write({"exe": "saguaro-qfn", "args": ["--batch", "2", "--expert-profile-save"]})
        a = tc["args"]
        self.assertEqual(a[a.index("--expert-profile-save") + 1], str(self.OUT / "expert-profile.bin"))
        self.assertEqual(a[a.index("--batch") + 1], "2")
        tc = self.write({"exe": "saguaro-qfn",
                         "args": ["--expert-profile-save", "--kv-streaming", "1"]})
        a = tc["args"]
        self.assertEqual(a[a.index("--expert-profile-save") + 1], str(self.OUT / "expert-profile.bin"))
        self.assertEqual(a[a.index("--kv-streaming") + 1], "1")   # the next flag is not eaten as the value

    def test_the_copy_keeps_its_other_surgeries(self):
        tc = self.write({"exe": "saguaro-qfn", "api_key": "secret", "log": "logs/live.log",
                         "args": ["--session-dir", "var/live/sessions"]})
        self.assertNotIn("api_key", tc)
        self.assertEqual(tc["log"], str(self.OUT / "engine.log"))
        self.assertEqual(tc["args"][tc["args"].index("--session-dir") + 1], str(self.OUT / "sessions"))


VERDICT_PY = CARD_TESTS / "layer_pause_verdict.py"


class LayerPauseVerdict(unittest.TestCase):
    """The verdict the script stands on (PLAN-layer-pause-test-142), through its CLI on fabricated
    response files - no card, no server: identical answers pass, a difference exits 3 for a retry, a broken
    answer (empty, a fragment repeated back to back, M = 0) or a large logprob gap fails the round, a near
    tie passes with a NOTE, and decide() carries the rounds - a later round reproducing passes with the
    first differing character named, every round differing fails.  The same function's unit tests are
    tools/card_tests/test_layer_pause_verdict.py."""

    OUT = ROOT / "scratch" / "test_layer_pause_verdict"

    def resp(self, path, text, lp=None):
        self.OUT.mkdir(parents=True, exist_ok=True)
        r = {"choices": [{"message": {"reasoning_content": text, "content": None}}]}
        if lp is not None:
            r["choices"][0]["logprobs"] = {"content": lp}
        path.write_text(json.dumps(r), encoding="utf-8")
        return path

    def run_cli(self, *args):
        return subprocess.run([sys.executable, str(VERDICT_PY), *map(str, args)],
                              capture_output=True, text=True, timeout=60)

    def test_equal_answers_pass_and_a_difference_exits_3(self):
        a = self.resp(self.OUT / "L.json", "the same answer")
        b = self.resp(self.OUT / "C.json", "the same answer")
        r = self.run_cli("judge", "--cut", a, "--control", b)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("answers identical", r.stdout)
        c = self.resp(self.OUT / "C.json", "a different answer")
        r = self.run_cli("judge", "--cut", a, "--control", c)
        self.assertEqual(r.returncode, 3, r.stdout + r.stderr)
        self.assertIn("answers differ at char", r.stdout)

    def test_a_broken_answer_and_a_reused_zero_fail_the_round(self):
        a = self.resp(self.OUT / "L.json", "the answer")
        e = self.resp(self.OUT / "C.json", "")
        r = self.run_cli("judge", "--cut", a, "--control", e)
        self.assertEqual(r.returncode, 4, r.stdout + r.stderr)
        self.assertIn("broken", r.stdout)
        c = self.resp(self.OUT / "C.json", "a different answer")
        r = self.run_cli("judge", "--cut", a, "--control", c, "--reused", "0")
        self.assertEqual(r.returncode, 4, r.stdout + r.stderr)
        self.assertIn("reused nothing", r.stdout)

    def test_the_logprobs_judge_the_first_differing_token(self):
        # a near tie (the candidates within TIE_GAP nats in every run that sees them) passes with a NOTE;
        # a large gap in one run fails at once
        lp_a = [{"token": "enormous", "logprob": -0.1,
                 "top_logprobs": [{"token": "enormous", "logprob": -0.1}, {"token": "massive", "logprob": -0.14}]}]
        lp_tie = [{"token": "massive", "logprob": -0.2,
                   "top_logprobs": [{"token": "massive", "logprob": -0.2}, {"token": "enormous", "logprob": -0.23}]}]
        lp_gap = [{"token": "massive", "logprob": -0.2,
                   "top_logprobs": [{"token": "massive", "logprob": -0.2}, {"token": "enormous", "logprob": -4.0}]}]
        a = self.resp(self.OUT / "L.json", "an enormous block", lp=lp_a)
        b = self.resp(self.OUT / "C.json", "a massive block", lp=lp_tie)
        r = self.run_cli("judge", "--cut", a, "--control", b)
        self.assertEqual(r.returncode, 5, r.stdout + r.stderr)
        self.assertIn("NOTE", r.stdout)
        self.assertIn("near tie", r.stdout)
        b = self.resp(self.OUT / "C.json", "a massive block", lp=lp_gap)
        r = self.run_cli("judge", "--cut", a, "--control", b)
        self.assertEqual(r.returncode, 6, r.stdout + r.stderr)

    def test_logprobs_are_asked_only_where_the_engine_reports_them(self):
        # (an engine without them answers such a request with a 400: the whole check would fail)
        import http.server
        import threading
        text = LAYER_PAUSE_SH.read_text(encoding="utf-8")
        i = text.index("\n", text.index('> "$DIR/body_$2.json"')) + 1
        body = text[i:text.index("\nPY\n", i)]
        self.OUT.mkdir(parents=True, exist_ok=True)
        (self.OUT / "prompt.txt").write_text("words", encoding="utf-8")
        for reports, asked in (0, None), (20, 5):
            class Health(http.server.BaseHTTPRequestHandler):
                def do_GET(self):
                    raw = json.dumps({"status": "ok", "capabilities": {"logprobs": reports}}).encode()
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)

                def log_message(self, *a):
                    pass
            srv = http.server.HTTPServer(("127.0.0.1", 0), Health)
            self.addCleanup(srv.server_close)
            self.addCleanup(srv.shutdown)
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            r = subprocess.run([sys.executable, "-c", body, str(self.OUT / "prompt.txt"), "m", "64", str(srv.server_port)],
                               capture_output=True, text=True, timeout=60)
            self.assertEqual(r.returncode, 0, r.stderr)
            req = json.loads(r.stdout)
            self.assertEqual((req.get("logprobs"), req.get("top_logprobs")), (True if asked else None, asked))

    def test_decide_carries_the_rounds(self):
        a = self.resp(self.OUT / "L.json", "the answer of the cut read")
        c1 = self.resp(self.OUT / "C.json", "the answer of the control")
        c2 = self.resp(self.OUT / "C2.json", "the answer of the cut read")   # round 2 reproduces
        r = self.run_cli("decide", "--pair", f"{a}:{c1}", "--pair", f"{a}:{c2}")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("NOTE", r.stdout)
        self.assertIn("at char", r.stdout)
        c3 = self.resp(self.OUT / "C3.json", "another answer of the control")
        c4 = self.resp(self.OUT / "C4.json", "a third answer of the control")
        r = self.run_cli("decide", "--pair", f"{a}:{c1}", "--pair", f"{a}:{c3}", "--pair", f"{a}:{c4}")
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("every round", r.stdout)


def layer_pause_slot_read_block() -> str:
    """The slot-read verification block of layer_pause.sh (the `if [ "$SLOT_READS" = 1 ]; then` branch),
    taken from the script itself so a test runs the real checks, not a copy of them: the text up to the
    branch's column-0 `else`, with the `fi` the `if` needs appended.  The block reads its figures through
    engine_lines/serve_lines and reports through fail/echo, all stubbed by the harness below."""
    text = LAYER_PAUSE_SH.read_text(encoding="utf-8")
    i = text.index('if [ "$SLOT_READS" = 1 ]; then')
    j = text.index("\nelse\n", i)
    return text[i:j] + "\nfi\n"


SLOT_READ_HARNESS = """set -u -o pipefail
fail() { echo "FAIL: $*" >&2; exit 1; }
engine_lines() { cat "$ENGINE_FIXTURE"; }
serve_lines() { cat "$SERVE_FIXTURE"; }
NTOK=59903
CUTS=1
MARK_EL=0
MARK_L=0
SLOT_READS=1
%s
"""


class LayerPauseSlotReadResume(unittest.TestCase):
    """The slot-read verification block against fabricated engine/server logs - no card, no server.
    MANAGER NOTE 12-22: a resume served by the slot itself must reuse exactly what the stop kept, but
    under memory pressure the engine parks the paused read (host RAM, or its session file on disk) and
    resumes it from there ("reused from RAM" / "reused from its session file") - a valid resume as long
    as the park's reused figure covers the read up to the cut (>= the stop position)."""

    OUT = ROOT / "scratch" / "test_layer_pause_slot_read"

    STOP = ("2026-12-22 00:00:00.000 saguaro batch: slot 0: its read was stopped at 57344 of 59903 "
            "tokens (123 ms read) (keeps 57344 read: G10)")
    SERVED_SLOT = ("2026-12-22 00:00:01.000 saguaro conv: slot 0 takes the request: continue (hint 7), "
                   "{served} of 59903 prompt tokens served by the slot's state, tier slot")
    ADMIT = ("2026-12-22 00:00:02.000 saguaro batch: slot 0 admitted beside the decoding slots: 59903 "
             "prompt tokens ({reused} reused) read in 100 ms after 2 ms queued; the other slots decoded "
             "0 rows during the read; first token 5 ms after its BGEN{src}")
    SERVER = "[saguaro] priority: the low prompt read continued: {reused:,} of 59,903 tokens reused"

    def run_block(self, engine_log, serve_log=""):
        self.OUT.mkdir(parents=True, exist_ok=True)
        ep = self.OUT / "engine.log"
        sp = self.OUT / "serve.log"
        ep.write_text(engine_log, encoding="utf-8")
        sp.write_text(serve_log, encoding="utf-8")
        return subprocess.run(
            ["bash", "-c", SLOT_READ_HARNESS % layer_pause_slot_read_block()],
            capture_output=True, text=True, timeout=60,
            env={**os.environ, "ENGINE_FIXTURE": str(ep), "SERVE_FIXTURE": str(sp)})

    def test_a_slot_resume_must_still_match_the_stop_exactly(self):
        r = self.run_block("\n".join([self.STOP, self.SERVED_SLOT.format(served=57344),
                                      self.ADMIT.format(reused=57344, src="")]) + "\n",
                           self.SERVER.format(reused=57344) + "\n")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("reused exactly that", r.stdout)

    def test_a_park_resume_from_ram_is_accepted_when_it_covers_the_cut(self):
        # the manager's 12-22 shape: 59899 of 59903 tokens "reused from RAM", the stop at 57344
        r = self.run_block("\n".join([self.STOP, self.SERVED_SLOT.format(served=0),
                                      self.ADMIT.format(reused=59899, src=", reused from RAM")]) + "\n",
                           self.SERVER.format(reused=59899) + "\n")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("came from the park", r.stdout)

    def test_a_park_resume_from_disk_is_accepted(self):
        r = self.run_block("\n".join([self.STOP,
                                      self.ADMIT.format(reused=59899, src=", reused from its session file")]) + "\n")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("came from the park", r.stdout)

    def test_a_park_resume_that_does_not_cover_the_cut_fails(self):
        r = self.run_block("\n".join([self.STOP, self.SERVED_SLOT.format(served=0),
                                      self.ADMIT.format(reused=4096, src=", reused from RAM")]) + "\n")
        self.assertEqual(r.returncode, 1)
        self.assertIn("no park resume (RAM / session file) reused at least that", r.stderr)

    def test_a_slot_resume_that_differs_with_no_park_line_fails(self):
        # the old check stands: a slot-served resume that is not the keep, with no park resume behind it,
        # is a read twice or lost - not a park
        r = self.run_block("\n".join([self.STOP, self.SERVED_SLOT.format(served=45056),
                                      self.ADMIT.format(reused=45056, src="")]) + "\n")
        self.assertEqual(r.returncode, 1)
        self.assertIn("the stop kept 57344", r.stderr)

    def test_a_stop_without_any_resume_fails(self):
        r = self.run_block(self.STOP + "\n")
        self.assertEqual(r.returncode, 1)
        self.assertIn("no park resume (RAM / session file) reused at least that", r.stderr)

    def test_no_stop_line_at_all_fails(self):
        r = self.run_block("saguaro generate: nothing here\n")
        self.assertEqual(r.returncode, 1)
        self.assertIn("its read was stopped at X of 59903", r.stderr)


def first_bash4_violation(text: str):
    """The first (reason, matched text, line number) BASH4_ONLY flags in `text`, or None - the lint's own probe
    the self-check below runs known-bad and known-good snippets through, so a broken pattern cannot pass
    everything silently."""
    for pat, why in BASH4_ONLY:
        m = re.search(pat, text)
        if m:
            return why, m.group(0), text[:m.start()].count("\n") + 1
    return None


class Bash32LintSelfCheck(unittest.TestCase):
    """The lint must catch bash-4 syntax (a broken pattern would pass everything) and must not flag the
    3.2-safe shapes layer_pause.sh now uses."""

    def test_each_bash4_pattern_is_caught(self):
        bad = {"mapfile -t X < <(cmd)": "mapfile", "readarray -t X": "readarray",
               "declare -A M": "associative", "typeset -A M": "associative", "local -A M": "associative",
               "coproc CAT { cat; }": "coproc", "echo ${V,,}": "case-modification",
               "echo ${V^^}": "case-modification", "echo ${V@Q}": "@-transformation",
               "echo ${ARR[-1]}": "negative", "wait -n $pid": "wait -n",
               "echo $EPOCHREALTIME": "EPOCHREALTIME", "echo $SRANDOM": "SRANDOM"}
        for snippet, want in bad.items():
            v = first_bash4_violation(snippet)
            self.assertIsNotNone(v, f"the lint missed {snippet!r}")
            self.assertIn(want, v[0], f"{snippet!r} flagged as {v[0]!r}, expected {want!r}")

    def test_bash32_safe_shapes_pass(self):
        good = ['PYTHON=${PYTHON:-python3}', 'echo "${STOPS[*]:-none}"', 'echo "${#TARGETS[@]}"',
                'echo "${!STOPS[@]}"', 'echo "${TARGETS[$((i - 1))]}"',
                'echo "${STOPS[$((${#STOPS[@]}-1))]}"', 'echo "${ADM:-none}"', 'wait "$LOW_PID"',
                'declare -a ARR', 'echo "${V//x/y}"', 'echo "${V:1:2}"',
                'for p in "${ARR[@]}"; do :; done', 'IFS= read -r line || [ -n "$line" ]',
                'OUT=${2:?wants a folder}', 'echo "${BASH_SOURCE[0]}"']
        for snippet in good:
            self.assertIsNone(first_bash4_violation(snippet), f"the lint false-flagged {snippet!r}")

    def test_strip_shell_comments_keeps_code_drops_comments(self):
        text = ('echo hi   # a comment\n'
                '# a whole-line comment\n'
                'echo "a # b"\n'
                "echo 'x # y'\n")
        self.assertEqual([l.rstrip() for l in strip_shell_comments(text).splitlines()],
                         ['echo hi', '', 'echo "a # b"', "echo 'x # y'"])


class StepSessionsAndRoom(unittest.TestCase):
    """PLAN-g4-pressure-cleanup: the two shared helpers health.sh adds, on temp dirs - no card, no model.
    The 12-22 G4 mortar-pressure step left 124 GB of session saves (~/.cache/saguaro-p3-exit/g4/mortar-
    pressure/sessions) and the 12-18 CB2 run 86 GB (<install>/scratch/cb2-pressure/sessions): a full disk
    then failed g4-saves ("auto session cap 0 MiB").  step_sessions_clean is the step's own saves going
    when the step ends (PASS or FAIL, the logs/prompts/JSON staying); step_room_check is the disk-space
    pre-check refusing under (expected + margin) free instead of a misleading FAIL mid-run."""

    def run_helper(self, command):
        """The helper under bash, health.sh sourced the way the card tests source it (probe's shape) - but the
        exit code is the test's to read: step_room_check refuses with exit 1, probe() would not return."""
        out = subprocess.run(["bash", "-c", 'set -eu; . "%s"; %s' % (HEALTH_SH, command)],
                             capture_output=True, text=True, timeout=30)
        return out.returncode, out.stdout + out.stderr

    def temp_dir(self, prefix):
        d = tempfile.mkdtemp(prefix=prefix)
        self.addCleanup(shutil.rmtree, d, True)
        return d

    def test_sessions_clean_deletes_the_saves_and_keeps_the_logs_prompts_and_json(self):
        d = self.temp_dir("g4pc-clean-")
        (Path(d) / "sessions").mkdir()
        (Path(d) / "sessions" / "conv-1").mkdir()
        (Path(d) / "sessions" / "conv-1" / "session.json").write_text("{}")
        (Path(d) / "serve.log").write_text("x")
        (Path(d) / "engine.log").write_text("x")
        (Path(d) / "prompt_A.txt").write_text("x")
        (Path(d) / "samples.csv").write_text("x")
        (Path(d) / "mortar-pressure.json").write_text("{}")      # (the test config copy: the JSON stays)
        rc, out = self.run_helper(f'step_sessions_clean "{d}" ""')
        self.assertEqual(rc, 0, out)
        self.assertFalse((Path(d) / "sessions").exists())
        for kept in ("serve.log", "engine.log", "prompt_A.txt", "samples.csv", "mortar-pressure.json"):
            self.assertTrue((Path(d) / kept).is_file(), kept)
        self.assertIn("session saves are deleted", out)

    def test_sessions_clean_keeps_the_saves_when_asked(self):
        # (--keep-work: the step's folder KEEP_WORK=1 rides through, the saves stay for debugging)
        d = self.temp_dir("g4pc-keep-")
        (Path(d) / "sessions").mkdir()
        (Path(d) / "sessions" / "session.json").write_text("{}")
        rc, out = self.run_helper(f'step_sessions_clean "{d}" 1')
        self.assertEqual(rc, 0, out)
        self.assertTrue((Path(d) / "sessions" / "session.json").is_file())

    def test_sessions_clean_is_quiet_without_a_sessions_folder(self):
        d = self.temp_dir("g4pc-none-")
        rc, out = self.run_helper(f'step_sessions_clean "{d}" ""')
        self.assertEqual(rc, 0, out)
        self.assertEqual(out.strip(), "")

    def test_room_check_passes_with_room_and_says_the_figures(self):
        d = self.temp_dir("g4pc-room-")
        need_kib = (1 + 20 * 1024) * 1024          # (1 MiB expected + the plan's 20 GB margin)
        if shutil.disk_usage(d).free // 1024 < need_kib:
            self.skipTest("this box has less than the margin free - the refusal path is the one that matters")
        rc, out = self.run_helper(f'step_room_check "{d}" 1 20')
        self.assertEqual(rc, 0, out)
        self.assertIn("NOTE disk:", out)
        self.assertIn("expects 1 MiB of session saves + 20 GiB margin", out)

    def test_room_check_refuses_under_the_need_with_the_numbers(self):
        d = self.temp_dir("g4pc-refuse-")
        rc, out = self.run_helper(f'step_room_check "{d}" 1000000000 20')   # (~1 PB: no filesystem holds it)
        self.assertEqual(rc, 1, out)
        self.assertIn("REFUSED:", out)
        self.assertIn("1000000000 MiB", out)
        self.assertIn("20 GiB of margin", out)
        self.assertIn("auto session cap 0 MiB", out)

    def test_room_check_reads_the_filesystem_through_a_folder_it_makes(self):
        # (the step's folder may not exist yet when the check runs - the helper makes it to read through, and
        # a refusing run leaves the folder for the step's own rm -rf)
        d = self.temp_dir("g4pc-make-")
        sub = str(Path(d) / "no" / "such" / "folder")
        need_kib = (1 + 20 * 1024) * 1024
        if shutil.disk_usage(d).free // 1024 < need_kib:
            self.skipTest("this box has less than the margin free")
        rc, out = self.run_helper(f'step_room_check "{sub}" 1 20')
        self.assertEqual(rc, 0, out)
        self.assertTrue(Path(sub).is_dir())


if __name__ == "__main__":
    unittest.main(verbosity=2)
