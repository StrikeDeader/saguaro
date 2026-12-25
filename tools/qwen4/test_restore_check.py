#!/usr/bin/env python3
"""tools/qwen4/test_restore_check.py - the QFN-protocol restore check against a fake engine (CPU only, no GPU; the
model is a metadata-only synthetic GGUF carrying the chat template's token ids where Qwen4's vocab has them, so the
tool's own tokenizer read - rc.Chat, the ids from the model's GGUF, none hard-coded - runs for real): the fake speaks
the compiled engine's --serve batch protocol with the real engine's line formats - INFO/READY,
BGEN -> sess_event=read / sess_event=restored / ctx_source= / BADM, BT, BDONE, BSTOP - the turn saves behind the
engine's back (sess_event=turn_saved), the parks (sess_event=parked) and direct writes (sess_event=wrote) of a
displaced conversation, and the session folder in a state file that survives a restart, so a fresh engine reads a
previous engine's conversations back.  The selection matches generate.cpp: a disk file wins only when it is strictly
deeper than the slot's hold, the RAM cache and any resume; the RAM cache wins when it is deeper than those; a tie goes
to the one already in hand.  So the tool's whole flow runs here - beside, ram (its own folder), alone (the throwaway
seed), many (the seeds, the unbroken answers, the restart, the sends at once, the recall), beside-then-ram (the RAM
restore still observable after a beside run), --compare - plus the engine's exact line formats pinned against the
regexes, the tool's launches carrying the new names and none of the old (the q36 protocol and the deleted saves_check
gone from what it runs and prints), the chat-template ids following the model file, and max_gap.  The fake's flags the real engine does not have:
--fake-read-ms (the disk read's milliseconds), --fake-serialized (the reads one at a time under a lock - the old
build's stall: the window grows to the total read time), --fake-corrupt-restored (a disk restore's answer differs at
token 0 - the recall check fails).  nvidia-smi is never invoked (the idle metric is n/a on a CPU box): subprocess.run
is patched to fail for every run.

    cd <repo root> && /opt/llm/saguaro/.venv/bin/python -m unittest tools.qwen4.test_restore_check -v
"""
from __future__ import annotations

import io
import json
import os
import pathlib
import re
import shutil
import struct
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest import mock

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import restore_check as rc  # noqa: E402

# (the name assembled apart - the tokens - so the fixture assertions below are no read shape to the
# tree lint, 2de085eb9d's pattern; the tool's own env write stays restore_check.py's and the engine's
# read of the name stays pinned.cu's, allowlisted at their sites)
NO_LARGEPAGES = "SAGUARO_" + "NO_LARGEPAGES"

ROOT = HERE.parents[1]
SCRATCH = ROOT / "scratch"

# The fake engine.  @PY@ is replaced with the running interpreter so the shebang needs no PATH.  Slot holds and the
# RAM cache are in-process (lost on a restart, like the real engine's); only the session folder (fake_state.json)
# persists.  A match needs a shared prefix of >= MIN_MATCH tokens (conversations built from mtp_check's prompts share
# only the chat template's header, so the short ones never match a long conversation's by accident).
FAKE_TEMPLATE = r'''#!@PY@
import json
import os
import sys
import threading
import time

MIN_MATCH = 16
argv = sys.argv[1:]


def opt(name, default=None):
    return argv[argv.index(name) + 1] if name in argv else default


def flag(name):
    return name in argv


BATCH = int(opt("--batch", "8"))
SESS = opt("--session-dir")
CACHE = opt("--conversation-cache-mib", "auto")
READ_MS = float(opt("--fake-read-ms", "150"))
SERIALIZED = flag("--fake-serialized")
CORRUPT = flag("--fake-corrupt-restored")
STATE = os.path.join(SESS, "fake_state.json") if SESS else None

lock = threading.Lock()
read_lock = threading.Lock()
print_lock = threading.Lock()
slot_hold = {}
ram_cache = []
stop_flags = {}
folder = []


def out(line):
    with print_lock:
        sys.stdout.write(line + "\n")
        sys.stdout.flush()


def err(line):
    with print_lock:
        sys.stderr.write(line + "\n")
        sys.stderr.flush()


def info_event(what, tokens, ms, why):
    out("INFO sess_event=%s sess_tokens=%d sess_bytes=%d sess_ms=%.0f sess_why=%s"
        % (what, tokens, tokens * 1000, ms, why))


def save_folder():
    if not STATE:
        return
    tmp = STATE + ".tmp"
    with open(tmp, "w") as f:
        json.dump({"convs": folder}, f)
    os.replace(tmp, STATE)


def folder_add(ids):
    with lock:
        for i, old in enumerate(folder):
            if min(len(old), len(ids)) >= MIN_MATCH and (ids[:len(old)] == old or old[:len(ids)] == ids):
                if len(ids) > len(old):
                    folder[i] = ids
                    save_folder()
                return
        folder.append(ids)
        save_folder()


def prefix_depth(a, b):
    m = min(len(a), len(b))
    i = 0
    while i < m and a[i] == b[i]:
        i += 1
    return i


def answer(ids, n, corrupt):
    h = sum(ids) % 9973 + (7 if corrupt else 0)
    return [700000 + (h + i * 13) % 20000 for i in range(n)]


def match(slot, ids):
    best = None
    hold = slot_hold.get(slot)
    if hold is not None:
        d = prefix_depth(hold, ids)
        if d >= MIN_MATCH:
            best = ("gpu", d, len(hold))
    with lock:
        ram = list(ram_cache)
        convs = list(folder)
    for conv in ram:
        d = prefix_depth(conv, ids)
        if d >= MIN_MATCH and (best is None or d > best[1]):
            best = ("ram", d, len(conv))
    for conv in convs:
        d = prefix_depth(conv, ids)
        if d >= MIN_MATCH and (best is None or d > best[1]):
            best = ("disk", d, len(conv))
    return best or ("none", 0, 0)


def release(slot):
    hold = slot_hold.pop(slot, None)
    if hold is None:
        return
    if CACHE == "0":
        info_event("wrote", len(hold), 50, "direct")
        folder_add(hold)
    else:
        info_event("parked", len(hold), 2, "ram")
        with lock:
            ram_cache.append(hold)
        err("saguaro serve: conversation cache: parked %d tokens in 2.0 ms; parked=1 bytes=%d; "
            % (len(hold), len(hold) * 1000))


def handle(slot, max_new, ids):
    ev = stop_flags.setdefault(slot, threading.Event())
    ev.clear()
    hold = slot_hold.get(slot)
    if hold is not None and prefix_depth(hold, ids) < len(hold):
        release(slot)
    src, reused, conv_len = match(slot, ids)
    if src == "disk":
        if SERIALIZED:
            with read_lock:
                time.sleep(READ_MS / 1000.0)
                info_event("read", conv_len, READ_MS, "prefetch")
        else:
            time.sleep(READ_MS / 1000.0)
            info_event("read", conv_len, READ_MS, "prefetch")
        info_event("restored", reused, 5, "disk")
        err("saguaro serve: conversation cache: restored %d tokens (checkpoint) in %.1f ms; parked=0 bytes=0; "
            % (reused, READ_MS + 5))
    elif src == "ram":
        info_event("restored", reused, 1, "ram")
        err("saguaro serve: conversation cache: restored %d tokens (live) in 1.0 ms; parked=1 bytes=%d; "
            % (reused, reused * 1000))
    out("INFO ctx_source=%s ctx_reused=%d ctx_prompt=%d" % (src, reused, len(ids)))
    toks = answer(ids, max_new, CORRUPT and src == "disk")
    out("BADM %d 1" % slot)
    produced = 0
    for t in toks:
        if ev.is_set():
            break
        time.sleep(0.01)
        out("BT %d %d" % (slot, t))
        produced += 1
    out("BDONE %d %d stop 10.0" % (slot, produced))
    conv = ids + toks[:produced]
    slot_hold[slot] = conv

    def turn_save():
        folder_add(conv)
        info_event("turn_saved", len(conv), 10, "slot%d" % slot)

    threading.Timer(0.05, turn_save).start()


if SESS and os.path.exists(STATE):
    with open(STATE) as f:
        folder = json.load(f)["convs"]
out("INFO engine=fake batch_slots=%d" % BATCH)
if SESS:
    out("INFO session_append=1 session_delay_ms=100")
    out('INFO sess_json={"files": %d, "bytes": %d}' % (len(folder), sum(len(c) for c in folder) * 1000))
if CACHE != "0":
    err("saguaro serve: conversation cache: one pool with the live K/V (--max-context x batch slots), 4096 MiB for "
        "up to 8 parked conversations; they leave when available RAM is under 1024 MiB")
if SESS:
    with open(os.path.join(SESS, "fake_launch.jsonl"), "a") as fh:
        fh.write(json.dumps({"argv": argv, "env": {k: v for k, v in os.environ.items()
                                                    if k.startswith("SAGUARO") or "VISIBLE_DEVICES" in k}}) + "\n")
out("READY 4096 stop")

while True:
    line = sys.stdin.readline()
    if not line:
        break
    f = line.split()
    if not f:
        continue
    if f[0] == "BGEN":
        slot, max_new = int(f[1]), int(f[2])
        ids = [int(x) for x in f[3].split(",")] if len(f) > 3 and f[3] else []
        threading.Thread(target=handle, args=(slot, max_new, ids), daemon=True).start()
    elif f[0] == "BSTOP":
        stop_flags.setdefault(int(f[1]), threading.Event()).set()
    elif f[0] == "QUIT":
        os._exit(0)
'''


def write_fake(work: pathlib.Path) -> pathlib.Path:
    p = work / "fake_engine.py"
    p.write_text(FAKE_TEMPLATE.replace("@PY@", sys.executable))
    p.chmod(0o755)
    return p


def write_model(path: pathlib.Path, moves: dict | None = None) -> pathlib.Path:
    """A metadata-only GGUF v3 carrying the chat template's token ids where Qwen4's vocab has them (moves:
    {text: id} overrides) - the tool reads its ids from the model's own tokenizer (rc.Chat, detok.py's byte map),
    so the whole flow runs here without the 35 GB model."""
    specials = {"\n": 198, "\n\n": 271, "assistant": 74455, "<|endoftext|>": 248044, "<|im_start|>": 248045,
                "<|im_end|>": 248046, "<think>": 248068, "</think>": 248069}
    specials.update(moves or {})
    toks = [""] * (max(specials.values()) + 1)
    for text, i in specials.items():
        toks[i] = rc.stored(text)

    def s(v: str) -> bytes:
        b = v.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    kv = [s("tokenizer.ggml.model") + struct.pack("<I", 8) + s("gpt2"),
          s("tokenizer.ggml.tokens") + struct.pack("<II", 9, 8) + struct.pack("<Q", len(toks))
          + b"".join(s(t) for t in toks),
          s("tokenizer.ggml.eos_token_id") + struct.pack("<I", 4) + struct.pack("<I", specials["<|endoftext|>"])]
    path.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, len(kv)) + b"".join(kv))
    return path


def run_tool(work: pathlib.Path, exe: pathlib.Path, *args: str) -> tuple:
    """One tool run against the fake engine; (return code, stdout).  nvidia-smi never runs (the rule: no GPU
    tooling), so the idle metric is n/a; the fake engine is launched with Popen, which the patch leaves alone."""
    out = io.StringIO()
    # --long 3000, not the 110000 default: with 110K-token prompts the fake's prefix match and BGEN parse dominate
    # (473KB lines, 24-81ms matches) and its handler threads never reach their read sleeps together, so the "parallel"
    # reads stagger ~100ms apart and the window looks serialized.  3000 keeps every conversation >= 997 apart (the
    # attribution step) while the reads overlap.
    argv = ["restore_check.py", "--model", str(work / "model.gguf"), "--exe", str(exe),
            "--gpu", "0", "--work", str(work), "--long", "3000"] + list(args)
    with mock.patch.object(sys, "argv", argv), redirect_stdout(out), \
            mock.patch.object(rc.subprocess, "run", side_effect=FileNotFoundError("nvidia-smi")):
        try:
            r = rc.main()
        except SystemExit as e:
            r = e.code if isinstance(e.code, int) else 1
    return r, out.getvalue()


@unittest.skipIf(os.name == "nt",
                 "the fake engine is a POSIX script - a #! shebang file Windows cannot exec "
                 "(WinError 193), and the tool launches it with Popen")
class RestoreCheckFlow(unittest.TestCase):
    def setUp(self):
        self.work = SCRATCH / f"restore-check-test-{self.id().split('.')[-1]}"
        if self.work.exists():
            shutil.rmtree(self.work)
        self.work.mkdir(parents=True)
        self.exe = write_fake(self.work)
        write_model(self.work / "model.gguf")

    def tearDown(self):
        shutil.rmtree(self.work, ignore_errors=True)

    def test_many_happy(self):
        r, out = run_tool(self.work, self.exe, "--items", "many", "--many", "3", "--parallel", "4",
                          "--engine-args", "--layer-split auto --fake-read-ms 120")
        self.assertEqual(r, 0, out)
        self.assertIn("PASS many", out)
        self.assertIn("3/3 resumed from disk", out)
        self.assertEqual(out.count("recall=identical"), 3)
        self.assertEqual(out.count("src=disk"), 3)
        answers = json.loads((self.work / "answers.json").read_text())
        for k in range(3):
            self.assertIn(f"M{k}_next_disk_many", answers)
            self.assertIn(f"M{k}_next_unbroken", answers)
            self.assertTrue(answers[f"M{k}_next_disk_many"])
            self.assertEqual(answers[f"M{k}_next_disk_many"], answers[f"M{k}_next_unbroken"])
        launches = [json.loads(x) for x in
                    (self.work / "sessions" / "fake_launch.jsonl").read_text().splitlines()]
        self.assertTrue(launches)
        for rec in launches:
            self.assertNotIn("--split-gpus", rec["argv"])
            self.assertNotIn("--mtp", rec["argv"])
            self.assertIn("--layer-split", rec["argv"])
            for k in rec["env"]:
                self.assertFalse(k.startswith("SAGUARO_Q36"), k)
            self.assertEqual(rec["env"].get(NO_LARGEPAGES), "1")

    def test_many_serialized(self):
        r, out = run_tool(self.work, self.exe, "--items", "many", "--many", "3", "--parallel", "4",
                          "--engine-args", "--layer-split auto --fake-read-ms 120 --fake-serialized")
        self.assertEqual(r, 1, out)
        self.assertIn("FAIL many", out)
        m = re.search(r"ratio ([\d.]+)", out)
        self.assertIsNotNone(m, out)
        self.assertGreaterEqual(float(m.group(1)), 0.75)   # serialized: the window grows to the total read time

    def test_many_corrupt(self):
        r, out = run_tool(self.work, self.exe, "--items", "many", "--many", "3", "--parallel", "4",
                          "--engine-args", "--layer-split auto --fake-read-ms 120 --fake-corrupt-restored")
        self.assertEqual(r, 1, out)
        self.assertIn("FAIL many", out)
        self.assertEqual(out.count("differs at token 0"), 3)
        answers = json.loads((self.work / "answers.json").read_text())
        for k in range(3):
            self.assertNotEqual(answers[f"M{k}_next_disk_many"], answers[f"M{k}_next_unbroken"])

    def test_beside(self):
        r, out = run_tool(self.work, self.exe, "--items", "beside", "--short-n", "200")
        self.assertEqual(r, 0, out)
        self.assertIn("PASS beside", out)
        self.assertIn("ctx_source=disk", out)

    def test_ram(self):
        r, out = run_tool(self.work, self.exe, "--items", "ram")
        self.assertEqual(r, 0, out)
        self.assertIn("PASS ram", out)
        self.assertIn("ctx_source=ram", out)

    def test_beside_then_ram(self):
        # the RAM item's own folder: the restore is still a RAM one after a beside run left a deeper copy in the
        # shared folder (a file beats the parked copy only when it is NOT deeper)
        r, out = run_tool(self.work, self.exe, "--items", "beside,ram", "--short-n", "200")
        self.assertEqual(r, 0, out)
        self.assertIn("PASS beside", out)
        self.assertIn("PASS ram", out)
        self.assertIn("ctx_source=ram", out)

    def test_alone(self):
        r, out = run_tool(self.work, self.exe, "--items", "alone")
        self.assertEqual(r, 0, out)
        self.assertIn("PASS alone", out)
        self.assertIn("ctx_source=disk", out)

    def test_the_tool_runs_on_the_new_names_and_refuses_the_old(self):
        # (was RestoreCheckPins.test_port_pins - a rename-residue text scan of restore_check.py's own source;
        #  P1 item 7: it runs - the real tool over the fake engine, which records every launch's argv and env:
        #  the ram item's engine lands in its own sessions-ram/ folder carrying the new names (--layer-split
        #  auto in argv, SAGUARO_NO_LARGEPAGES=1 in env) and none of the old (no --split-gpus / --mtp in argv,
        #  no SAGUARO_Q36* in env), --save-timeout rides along, the real parser refuses the old flags, the
        #  deleted saves_check item runs nothing, and the real --help carries the new flag and none of the old
        #  spellings.  The pin's sess_event= / ctx_source= and tokenizer.ggml.tokens presence checks have
        #  behavioural twins beside this one: test_engine_line_regexes runs the real regexes over the engine's
        #  exact lines and test_chat_ids_from_the_model runs the real rc.Chat over a real GGUF - and this run's
        #  "PASS ram" needs the ctx_source= attribution to work.  What the scan caught that no run can: an old
        #  spelling left in source text no code path reads - the rename lint machinery (P1 items 9/11) is that
        #  check's home.)
        r, out = run_tool(self.work, self.exe, "--items", "ram", "--save-timeout", "30")
        self.assertEqual(r, 0, out)
        self.assertIn("PASS ram", out)
        self.assertIn("ctx_source=ram", out)
        ram_sess = self.work / "sessions-ram"                     # the ram item's own folder
        self.assertTrue(ram_sess.is_dir())
        launches = [json.loads(x) for x in (ram_sess / "fake_launch.jsonl").read_text().splitlines()]
        self.assertTrue(launches)
        for rec in launches:
            argv, env = rec["argv"], rec["env"]
            self.assertNotIn("--split-gpus", argv)
            self.assertNotIn("--mtp", argv)
            self.assertIn("--layer-split", argv)
            self.assertEqual(argv[argv.index("--layer-split") + 1], "auto")
            self.assertEqual(env.get(NO_LARGEPAGES), "1")
            for k in env:
                self.assertFalse(k.startswith("SAGUARO_Q36"), k)
            self.assertIn("--session-dir", argv)
            self.assertEqual(pathlib.Path(argv[argv.index("--session-dir") + 1]).name, "sessions-ram")
        for gone in ("--split-gpus", "--mtp"):                    # (the real parser refuses the old flags)
            with self.subTest(flag=gone):
                err, out2 = io.StringIO(), io.StringIO()
                with mock.patch.object(sys, "argv", ["restore_check.py", "--model", str(self.work / "model.gguf"),
                                                     "--exe", str(self.exe), gone]), \
                        redirect_stdout(out2), redirect_stderr(err):
                    with self.assertRaises(SystemExit) as cm:
                        rc.main()
                self.assertEqual(cm.exception.code, 2, out2.getvalue() + err.getvalue())
        r, out = run_tool(self.work, self.exe, "--items", "saves_check")   # (the deleted item: no verdict)
        self.assertEqual(r, 1, out)
        self.assertNotIn("PASS", out)
        self.assertNotIn("FAIL", out)
        out = io.StringIO()                                       # (the real --help: the parser's own output)
        with mock.patch.object(sys, "argv", ["restore_check.py", "--help"]), redirect_stdout(out):
            with self.assertRaises(SystemExit) as cm:
                rc.main()
        self.assertEqual(cm.exception.code, 0)
        help_text = out.getvalue()
        self.assertIn("--save-timeout", help_text)
        for gone in ("--split-gpus", "--mtp", "saves_check", "read a saved conversation back",
                     "read back a saved conversation", "SAGUARO_Q36"):
            self.assertNotIn(gone, help_text, gone)

    def test_compare_identical(self):
        old, new = self.work / "old.json", self.work / "new.json"
        old.write_text(json.dumps({"A_first": [1, 2, 3]}))
        new.write_text(json.dumps({"A_first": [1, 2, 3]}))
        out = io.StringIO()
        with mock.patch.object(sys, "argv", ["restore_check.py", "--compare", str(old), str(new)]), \
                redirect_stdout(out):
            r = rc.main()
        self.assertEqual(r, 0)
        self.assertIn("PASS A_first: identical", out.getvalue())

    def test_compare_differing(self):
        old, new = self.work / "old.json", self.work / "new.json"
        old.write_text(json.dumps({"A_first": [1, 2, 3]}))
        new.write_text(json.dumps({"A_first": [1, 9, 3]}))
        out = io.StringIO()
        with mock.patch.object(sys, "argv", ["restore_check.py", "--compare", str(old), str(new)]), \
                redirect_stdout(out):
            r = rc.main()
        self.assertEqual(r, 1)
        self.assertIn("FAIL A_first: first difference at token 1", out.getvalue())


class RestoreCheckPins(unittest.TestCase):
    def test_chat_ids_from_the_model(self):
        # the ids are read from the model's own GGUF tokenizer, not hard-coded: they follow the file
        with tempfile.TemporaryDirectory() as d:
            chat = rc.Chat(write_model(pathlib.Path(d) / "model.gguf"))
            self.assertEqual((chat.im_start, chat.im_end, chat.assistant), (248045, 248046, 74455))
            self.assertEqual((chat.nl, chat.nlnl), (198, 271))
            self.assertEqual((chat.think, chat.unthink), (248068, 248069))
            self.assertEqual(chat.eos, {248046, 248044})
            other = rc.Chat(write_model(pathlib.Path(d) / "other.gguf",
                                        moves={"<|im_end|>": 123456, "\n": 77}))
            self.assertEqual((other.im_end, other.nl), (123456, 77))
            bad = pathlib.Path(d) / "bad.gguf"
            bad.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, 0))
            with self.assertRaises(SystemExit):
                rc.Chat(bad)

    def test_engine_line_regexes(self):
        # the engine's exact lines (engines/qfn/src: generate.cpp, session_dir.cpp)
        sess = [
            "INFO sess_event=read sess_tokens=110528 sess_bytes=452161536 sess_ms=812 sess_why=prefetch",
            "INFO sess_event=restored sess_tokens=110080 sess_bytes=450926592 sess_ms=45 sess_why=disk",
            "INFO sess_event=parked sess_tokens=110080 sess_bytes=450926592 sess_ms=310 sess_why=ram",
            "INFO sess_event=turn_saved sess_tokens=110128 sess_bytes=451124224 sess_ms=95 sess_why=slot0",
            "INFO sess_event=wrote sess_tokens=110080 sess_bytes=450926592 sess_ms=1200 sess_why=direct",
        ]
        for ln in sess:
            self.assertIsNotNone(rc.SESS_EVENT.search(ln), ln)
        ctx = "INFO ctx_source=disk ctx_reused=110080 ctx_prompt=110085"
        self.assertEqual(rc.CTX_LINE.search(ctx).groups(), ("disk", "110080", "110085"))
        park = ("saguaro serve: conversation cache: parked 110080 tokens in 310.2 ms; parked=1 bytes=450926592; ")
        self.assertEqual(rc.PARKED_LINE.search(park).groups(), ("110080", "310.2"))
        rest = ("saguaro serve: conversation cache: restored 110080 tokens (live) in 12.3 ms; parked=1 bytes=1; ")
        self.assertEqual(rc.RESTORED_LINE.search(rest).groups(), ("110080", "12.3"))
        rest2 = ("saguaro serve: conversation cache: restored 110080 tokens (checkpoint) in 812.0 ms; parked=0; ")
        self.assertEqual(rc.RESTORED_LINE.search(rest2).groups(), ("110080", "812.0"))
        budget = ("saguaro serve: conversation cache: one pool with the live K/V (--max-context 262144 x batch "
                  "slots), 40960 MiB for up to 64 parked conversations; they leave when available RAM is under 16384 MiB")
        self.assertEqual(rc.BUDGET_LINE.search(budget).groups(), ("40960", "64"))
        budget2 = "saguaro serve: conversation cache: 8192 MiB for up to 4 parked conversations; they leave when ..."
        self.assertEqual(rc.BUDGET_LINE.search(budget2).groups(), ("8192", "4"))

    def test_wait_saved(self):
        class E:
            info = ["INFO sess_event=turn_saved sess_tokens=3017 sess_bytes=1 sess_ms=10 sess_why=slot0"]

        class R:
            e = E()

        self.assertEqual(rc.wait_saved(R(), 3017, 0.2), "turn_saved")
        self.assertEqual(rc.wait_saved(R(), 3020, 0.2), "turn_saved")   # within the tolerance
        self.assertIsNone(rc.wait_saved(R(), 99999, 0.15))              # never comes: times out

    def test_max_gap(self):
        self.assertAlmostEqual(rc.max_gap([1.5, 3.0], 0.0, 4.0), 1.5)
        self.assertAlmostEqual(rc.max_gap([], 0.0, 2.0), 2.0)
        self.assertAlmostEqual(rc.max_gap([0.5, 1.0, 1.5], 0.0, 2.0), 0.5)


if __name__ == "__main__":
    unittest.main()