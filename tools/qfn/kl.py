#!/usr/bin/env python3
# tools/qfn/kl.py (from bench/strata-sm75/qkl.py) - QFN's next-token distributions against a reference run, teacher-forced:
# a switch against the base arm on one box, or one backend against another (AMD HIP vs the T4 reference; the same
# kl-set.json ids, so both runs score the same positions).  Quality of rounding-changing switches: KL against the base arm.
# Each prompt = a long head (8k-28k tokens) read by the BATCHED prompt path (where MMQ_KQ / BF16_TC act), a turn boundary,
# then a ~1k-token tail read through the verify windows (--short-read) with SAGUARO_LOGPOS / SAGUARO_LOGPOS_TOPK=64: the
# log-probabilities of every tail position, which see the K/V the prompt path wrote (upstream's "after a 16K prompt"
# method, docs/UNSLOTH_Q4.md).  SAGUARO_DUMP_FIRST_LOGITS adds the full-vocabulary logits after each whole prompt.
#   kl.py build --out kl-set.json [--tokenizer DIR]   tokenize the prompt set (CPU; run once, the ids are frozen)
#   kl.py run --config CFG.json --set kl-set.json --out DIR   one engine, every prompt once (GPUs: the lead only)
#   kl.py compare REF_DIR RUN_DIR [...] [--json F]    the table + verdict per run against REF (the base arm)
#                                                      [--record F --record-setting KEY --record-value VAL
#                                                       --record-run NAME ...]  append this compare's row to
#                                                      data/setting-measurements.json (item 2 of
#                                                      PLAN-settings-quality-page-2; the KL, the top-1 and the
#                                                      floor arm's KL are the compare's own)
# REF may instead be a BF16 reference directory (tools/qfn/bf16_ref.py: the BF16 model's own logits on the
# same set, meta.json's "bf16_reference"): compare then scores each run against the BF16 model and ranks the
# runs by closeness to it (mean KL, top-1, PPL) - RULE's PASS/FAIL is the kernel-against-kernel bar and is
# not printed for that reference (Ken 12-15: for a rounding-order-only kernel change the bar is the BF16
# model, not the previous kernel; idea from scoria's ref/ref_kld.py).  A run with no scored positions
# (every prompt errored, or none intersects the reference) is not ranked - its vacuous KL 0.0 would sort
# first - it prints after the ranking, marked.  A reference still marked "partial" (a bf16_ref.py run
# that crashed before finalizing) prints a warning: its scores cover only the prompts it holds.
# run: the engine's split of a prompt is pinned (--batch 1, SAGUARO_CACHE_MESSAGE_BOUNDARY=0 - see FIXED/FIXED_ENV) so
# it scores exactly the set's planned tail; a prompt that still fails (the engine's answer, or its scored count
# differing from the set) is marked in meta.json and the run goes on - compare reads the rest, and the run exits 1.
#
# build's prompt sources are a FIXED LIST OF FILES IN THE REPO (OPS_DOCS / YAML_DOCS / NOTE_DOCS below, the engine's
# own sources in agent_prompt), so every host at the same commit builds the same set; the chat-boundary ids
# (IM_START / IM_END) are read from the --tokenizer directory's own token table, not hard-coded, so the same tool
# builds a Qwen3.8 pack's or a Qwen4 pack's set.  The frozen Qwen4 set is tools/qfn/kl-set-qwen4.json.
import argparse, json, math, os, pathlib, queue, re, subprocess, sys, threading, time

TOPK = 64
TAIL = 1024
TOK_DIR = os.environ.get("QFN_TOKENIZER", "/opt/llm/models/Qwen3.8-Flash-Next-UD-Q4_K_XL/pack/tokenizer")
ROOT = pathlib.Path(__file__).resolve().parents[2]
SRC = str(ROOT / "engines" / "qfn")
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))
import settings_schema  # noqa: E402  tools/settings_schema.py: the settings schema - qfn_settings_args, the one
#  --settings-file builder the server and every engine-starting tool share (GitHub #33: a key in a config's
#  "settings" block never reaches the engine unless the run carries the config's path)
import setting_measurements as SM  # noqa: E402  tools/setting_measurements.py: the measurements table's
#  schema and its one writer (--record appends this compare's row through it)
# The prompt sources, repo-relative and fixed (every host at this commit builds the same set): the operations
# docs, the CI's YAML, the design notes - concatenated, each prompt takes its `head` tokens from the front.
OPS_DOCS = ["docs/USING.md", "docs/SETUP.md", "docs/TUNING.md", "docs/TROUBLESHOOTING.md",
            "docs/MONITOR.md", "docs/SPEEDS.md", "docs/BENCHMARKS.md"]
YAML_DOCS = [".github/workflows/tests.yml", ".github/workflows/macos.yml",
             ".github/workflows/windows.yml"]
NOTE_DOCS = ["docs/design/DESIGN-qwen4-dflash2.md", "docs/design/DESIGN-qwen4-dflash2-metal.md",
             "docs/design/burst-edit.md", "docs/design/kv-vram-elastic.md"]
# determinism: what the windows compute must not depend on timing (PCIe share probes, adaptive expert moves, CPU share),
# nor on how the prompt is split.  --batch is pinned to 1: since 1.3.7 the solo decode loop is gone and --serve answers
# in batch slots (generate.cpp's "--serve needs --batch 1 or more" gate), so a run without it never reaches READY; one
# slot also keeps every window carrying a single request (generate.cpp's SAGUARO_ROUTE_TAIL_SKIP / PCIe-share note).
# SAGUARO_CACHE_MESSAGE_BOUNDARY is pinned to 0: with it on, the engine also cuts a fresh prompt at the last complete
# message boundary within max_tail (1024) of the turn (message_checkpoint_boundary), and that segment - the agent
# transcript's short final <tool_call> turn, 64 tokens before agent-tools' turn - is itself <= --short-read, so the
# verify windows score it too and the prompt writes more positions than the set planned (1092 not 1028 on Paul's P40).
# The harness scores one tail per prompt (cuts() below); a chat-cache checkpoint placement must not add a second.
DROP_VALUE = {"--expert-profile-save", "--conversation-cache-mib", "--conversation-cache-slots", "--short-read",
              "--adapt-every", "--pcie-frac", "--suffix-draft", "--prompt-cache", "--batch", "--slots"}
FIXED = ["--adapt-every", "100000", "--pcie-frac", "0", "--suffix-draft", "0", "--prompt-cache", "6",
         "--batch", "1"]
FIXED_ENV = {"SAGUARO_ROUTE_TAIL_SKIP": "0", "SAGUARO_PREFILL_CPU_SHARE": "0", "SAGUARO_CACHE_MESSAGE_BOUNDARY": "0"}
# pass rule (vs base): upstream accepted summation-order switches at mean KL ~0.01 (BF16_TC #540: 8.4e-3 on V100;
# SELECT_SIMT #2071: 0.01); a rounding change may only flip near-ties, never a confident top token
RULE = {"kl": 0.01, "top1": 0.98, "top1_conf": 0.995, "conf_gap": 0.5, "ppl": 0.005, "first_kl": 0.01}


# ------------------------------------------------------------------------------------------------ build
def tokenizer(tk_dir):
    """The model's pack tokenizer/ directory (the setup writes it: vocab.json, merges.txt, token_type.json,
    tokenizer.json), read by the reference tokenizer - the same one serve/server.py uses, so the ids here are the
    ids a chat prompt of the same text gets.  Its tokenizer.json names the pre-tokenizer ("qwen35" for
    Qwen3.8-Flash-Next's pack, "qwen4" - Qwen3.5's split with ignore_merges - for Qwen4's), and the chat-boundary
    ids come out of its token table: special_tokens["<|im_start|>"] / ["<|im_end|>"]."""
    sys.path.insert(0, str(ROOT / "tools"))
    import strata_tokenizer as ST
    return ST.Tokenizer.from_dir(tk_dir)


def lines(path, a=1, b=None):
    L = pathlib.Path(path).read_text(encoding="utf-8", errors="replace").splitlines(keepends=True)
    return "".join(L[a - 1:b])


def doc_prompt(tok, im_start, im_end, name, kind, text, head):
    """user: <ask> + the first `head` tokens of text; assistant (the scored tail): the next TAIL tokens of it."""
    ids = tok.encode(text)
    if len(ids) < head + TAIL:
        head = len(ids) - TAIL
    ask = tok.encode(f"user\n[{name}] Continue the following {kind} exactly from where it stops.\n\n")
    hdr = tok.encode("assistant\n<think>\n\n</think>\n\n", parse_special=True)
    return [im_start] + ask + ids[:head] + [im_end] + tok.encode("\n") + [im_start] + hdr + ids[head:head + TAIL]


TOOLS = [("read_file", "Read a file of the repository, optionally a line range.",
          {"path": "string", "start_line": "integer", "end_line": "integer"}),
         ("grep", "Search the repository with a regular expression; returns file:line:text matches.",
          {"pattern": "string", "path": "string"}),
         ("run_command", "Run a shell command in the repository and return its output.", {"command": "string"}),
         ("edit_file", "Replace an exact string in a file.", {"path": "string", "old": "string", "new": "string"})]


def agent_prompt(tok, im_start, im_end):
    """A coding-agent transcript (Qwen tool-call format) whose tool responses are real files of the repository; the
    scored tail is the last tool response: the next part of a file the agent already read the start of.  Every file
    it reads is named repo-relative and exists in this tree (the transcript's own sources used to live in the
    engine's vendored docs/ and tools/, pruned with the rest of the product in f5ec61040b / 3b064de7d9)."""
    sp = lambda s: tok.encode(s, parse_special=True)   # noqa: E731
    tools = "\n".join(json.dumps({"type": "function", "function": {"name": n, "description": d, "parameters": {
        "type": "object", "properties": {k: {"type": v} for k, v in p.items()}, "required": list(p)[:1]}}})
        for n, d, p in TOOLS)
    sysmsg = ("system\nYou are a coding agent working in the user's repository (a C++/CUDA inference engine with a Python "
              "server). Read before you change anything, keep edits small and explain what you did.\n\n# Tools\n\nYou may "
              "call one or more functions to assist with the user query.\n\nYou are provided with function signatures "
              "within <tools></tools> XML tags:\n<tools>\n" + tools + "\n</tools>\n\nFor each function call, return a json "
              "object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n"
              "{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>")
    ids = [im_start] + sp(sysmsg) + [im_end] + sp("\n")

    def turn(role, body):
        return [im_start] + sp(role + "\n" + body) + [im_end] + sp("\n")

    def call(think, name, args):
        return turn("assistant", f"<think>\n{think}\n</think>\n\n<tool_call>\n" +
                    json.dumps({"name": name, "arguments": args}) + "\n</tool_call>")

    def resp(text):
        return turn("user", "<tool_response>\n" + text + "</tool_response>")

    def grep(pat, rel):
        out = []
        for i, l in enumerate((ROOT / rel).read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            if re.search(pat, l):
                out.append(f"{rel}:{i}:{l}")
        return "\n".join(out[:60]) + "\n"

    ids += turn("user", "How does the engine write the teacher-forced log-probabilities (SAGUARO_LOGPOS) and how does "
                        "tools/qfn/kl.py turn them into KL numbers? I want to add a top-5 overlap column.")
    steps = [("Find where SAGUARO_LOGPOS is read first.", "grep", {"pattern": "SAGUARO_LOGPOS",
                                                                   "path": "engines/qfn/src"},
              grep(r"SAGUARO_LOGPOS", "engines/qfn/src/program/generate.cpp")
              + grep(r"SAGUARO_LOGPOS", "engines/qfn/src/core/verify.cpp")),
             ("The prompt's window loop is in generate.cpp; read it.", "read_file",
              {"path": "engines/qfn/src/program/generate.cpp", "start_line": 26348, "end_line": 26508},
              lines(SRC + "/src/program/generate.cpp", 26348, 26508)),
             ("Now the writer itself in verify.cpp.", "read_file",
              {"path": "engines/qfn/src/core/verify.cpp", "start_line": 4180, "end_line": 4340},
              lines(SRC + "/src/core/verify.cpp", 4180, 4340)),
             ("Check how the short-read windows are described.", "read_file",
              {"path": "engines/qfn/include/saguaro_qfn/program/short_reads.hpp", "start_line": 1, "end_line": 66},
              lines(SRC + "/include/saguaro_qfn/program/short_reads.hpp", 1, 66)),
             ("Read the tool from the top.", "read_file",
              {"path": "tools/qfn/kl.py", "start_line": 1, "end_line": 260},
              lines(str(ROOT / "tools" / "qfn" / "kl.py"), 1, 260))]
    for think, name, args, out in steps:
        ids += call(think, name, args) + resp(out)
    ids += call("The compare function is further down; read the rest.", "read_file",
                {"path": "tools/qfn/kl.py", "start_line": 260, "end_line": 380})
    tail = tok.encode(lines(str(ROOT / "tools" / "qfn" / "kl.py"), 260, 380))[:TAIL]
    return ids + [im_start] + sp("user\n<tool_response>\n") + tail


def cuts(ids, short_read, im_start, root=2048):
    """The engine's split of a fresh prompt (generate.cpp: root_at, turn_at, n - 1) and whether each part goes through
    the windows (<= short_read tokens) - the head must be batched, the tail windowed.  cmd_run pins
    SAGUARO_CACHE_MESSAGE_BOUNDARY=0, so the engine adds no message_at cut here either (with it on, a complete message
    boundary within 1024 of the turn - the agent transcript's final <tool_call> turn - would be cut and windowed too,
    scoring positions this plan does not count); root_at matches generate.cpp's first-boundary scan (the run-end scan
    of SAGUARO_CACHE_ROOT_RUN gives the same root for these prompts: a single leading turn, or one under --prompt-cache-
    root's 2048)."""
    n = len(ids)
    turn_at = max(i for i in range(1, n) if ids[i] == im_start)
    root_at = -1
    for i in range(1, turn_at):
        if ids[i] == im_start:
            root_at = i if i >= root else -1
            break
    parts, at = [], 0
    for to in sorted({x for x in (root_at, turn_at, n - 1) if x > 0}):
        parts.append((at, to, to - at <= short_read))
        at = to
    return parts


def docs_text(names):
    """The fixed list of repo files concatenated (the prompt sources: every host at this commit reads the same)."""
    return "".join((ROOT / n).read_text(encoding="utf-8", errors="replace") + "\n\n" for n in names)


def cmd_build(a):
    tok = tokenizer(a.tokenizer)
    im_start = tok.special_tokens.get("<|im_start|>")
    im_end = tok.special_tokens.get("<|im_end|>")
    if im_start is None or im_end is None:
        raise SystemExit(f"{a.tokenizer}: no <|im_start|>/<|im_end|> control token in this tokenizer's token table")
    print(f"tokenizer: {a.tokenizer} (pre {tok.pre}, ignore_merges {tok.ignore_merges}, "
          f"vocab {len(tok.tokens)}; im_start {im_start}, im_end {im_end})")
    P = [("prose-ops", doc_prompt(tok, im_start, im_end, "prose-ops", "operations notes",
                                  docs_text(OPS_DOCS), 20000)),
         ("code-cpp", doc_prompt(tok, im_start, im_end, "code-cpp", "C++ source file",
                                 lines(SRC + "/src/program/generate.cpp", 11900), 28000)),
         ("agent-tools", agent_prompt(tok, im_start, im_end)),
         ("yaml-config", doc_prompt(tok, im_start, im_end, "yaml-config", "YAML configuration file",
                                    docs_text(YAML_DOCS), 12000)),
         ("code-py", doc_prompt(tok, im_start, im_end, "code-py", "Python source file",
                                lines(str(ROOT / "serve" / "server.py"), 1), 14000)),
         ("prose-notes", doc_prompt(tok, im_start, im_end, "prose-notes", "engineering notes",
                                    docs_text(NOTE_DOCS), 11000))]
    short_read = max(len(ids) - 1 - max(i for i in range(1, len(ids)) if ids[i] == im_start) for _, ids in P) + 8
    out = []
    for name, ids in P:
        parts = cuts(ids, short_read, im_start)
        if any(w for _, _, w in parts[:-1]) or not parts[-1][2] or parts[-1][1] - parts[-1][0] < TAIL:
            raise SystemExit(f"{name}: bad split {parts}")
        win = parts[-1][1] - parts[-1][0]
        print(f"{name:12s} {len(ids):6d} tokens: batched {parts[-1][0]:6d}, windows {win} (scored)")
        out.append({"name": name, "ids": ids, "turn_at": parts[-1][0], "scored": win})
    pathlib.Path(a.out).write_text(json.dumps({"short_read": short_read, "topk": TOPK,
                                               "im_start": im_start, "im_end": im_end, "prompts": out}))
    print(f"wrote {a.out}: {len(out)} prompts, {sum(len(p['ids']) for p in out)} tokens, --short-read {short_read}")
    return 0


# ------------------------------------------------------------------------------------------------ run
def engine_cmd(cfg, short_read, config_path=None):
    src, args, i = list(cfg["args"]), [], 0
    while i < len(src):
        if src[i] in DROP_VALUE:
            i += 2
            continue
        args.append(src[i])
        i += 1
    if len(cfg.get("gpu") or []) > 1 and "--layer-split" not in args:
        args += ["--layer-split", str(cfg.get("layer_split") or "auto")]
    cmd = [cfg["exe"], "--serve", *args, *FIXED, "--short-read", str(short_read)]
    if config_path is not None:   # GitHub #33: the config's "settings" block reaches the engine as its path
        cmd += settings_schema.qfn_settings_args(cfg, config_path)   # (the block, never the values; a bad block stops here)
    return cmd


def cmd_run(a):
    cfg = json.load(open(a.config))
    st = json.load(open(a.set))
    out = pathlib.Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    for f in list(out.glob("first.*")) + [out / "logpos.tsv", out / "meta.json"]:
        f.unlink(missing_ok=True)
    env = dict(os.environ)
    if cfg.get("gpu"):   # (an AMD config says "backend": "hip": HIP's own device list)
        if cfg.get("backend") == "hip":
            env["HIP_VISIBLE_DEVICES"] = ",".join(map(str, cfg["gpu"]))
        else:
            env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
            env["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, cfg["gpu"]))
    env.update({k: str(v) for k, v in (cfg.get("env") or {}).items()})
    env.update(FIXED_ENV)
    for kv in a.env or []:
        k, _, v = kv.partition("=")
        env[k] = v
    env.update({"SAGUARO_LOGPOS": str(out / "logpos.tsv"), "SAGUARO_LOGPOS_TOPK": str(TOPK),
                "SAGUARO_DUMP_FIRST_LOGITS": str(out / "first")})
    if st.get("im_end") is not None:   # the logpos extra column's id: the engine's own default is Qwen3.8's
        env["SAGUARO_LOGPOS_EXTRA"] = str(st["im_end"])
    try:
        cmd = engine_cmd(cfg, st["short_read"], a.config) + a.arg
    except settings_schema.SettingsError as e:   # a bad "settings" block stops the run before the engine spawns
        raise SystemExit(f"{a.config}: config_invalid: " + "; ".join(str(p) for p in e.problems)) from e
    print("engine:", " ".join(cmd), flush=True)
    print("env:", " ".join(f"{k}={v}" for k, v in sorted(env.items()) if k.startswith(("SAGUARO_", "CUDA_", "HIP_"))), flush=True)
    if a.dry_run:
        return 0
    errf = open(out / "engine.log", "w")
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=errf, text=True, cwd=cfg.get("cwd"),
                         env=env, bufsize=1)
    if a.pid_file:
        pathlib.Path(a.pid_file).write_text(str(p.pid))
    q = queue.Queue()
    threading.Thread(target=lambda: [q.put(l) for l in p.stdout] + [q.put(None)], daemon=True).start()

    def wait_for(prefixes, timeout):
        t_end = time.time() + timeout
        while True:
            try:
                l = q.get(timeout=max(1.0, t_end - time.time()))
            except queue.Empty:
                l = None
                if time.time() < t_end:
                    continue
            if l is None:
                return None
            if l.startswith(prefixes):
                return l.strip()

    meta = None

    def fail(msg):
        p.kill()
        if meta is not None and meta["prompts"]:   # keep what scored: a compare can still read the run
            meta["aborted"] = msg
            (out / "meta.json").write_text(json.dumps(meta, indent=1))
        raise SystemExit(f"{a.out}: {msg}; see {out}/engine.log")

    def send(line):
        """One line to the engine's stdin.  An engine that answers ERR and then exits leaves a narrow
        window: p.poll() can still say "running" when the next write lands, and the BrokenPipeError
        traceback would end the run with meta.json unwritten - this fails the run cleanly instead,
        keeping what scored (NITS-141 kl-qwen4-fix 2)."""
        try:
            p.stdin.write(line)
            p.stdin.flush()
        except OSError as e:
            fail(f"the engine's pipe broke ({e!r}) - it exited around an answer")

    t0 = time.time()
    if wait_for(("READY",), 1800) is None:
        fail("the engine did not get READY")
    meta = {"config": a.config, "cmd": cmd, "env": {k: v for k, v in env.items() if k.startswith("SAGUARO_")},
            "load_s": round(time.time() - t0, 1), "prompts": []}
    print(f"READY after {meta['load_s']} s", flush=True)

    def nlines():
        return sum(1 for _ in open(out / "logpos.tsv")) if (out / "logpos.tsv").exists() else 0

    only = set(a.only.split(",")) if a.only else None
    for k, pr in enumerate(st["prompts"]):
        if (only and pr["name"] not in only) or a.greedy_only:
            continue
        n0, t1 = nlines(), time.time()
        send("GEN 1 " + ",".join(map(str, pr["ids"])) + "\n")
        done = wait_for(("DONE", "ERR"), 1800)
        n1 = nlines()
        # a per-prompt failure marks the prompt in meta.json and the run goes on (a compare reads the rest); only a
        # dead engine or no answer at all ends the run - and fail() then still writes what scored
        err = None
        if done is None:
            err = "the engine did not answer (it exited, or no DONE in 1800 s)"
        elif not done.startswith("DONE") or "nonfinite" in done:
            err = f"the engine answered {done!r}"
        elif n1 - n0 != pr["scored"]:
            err = f"{n1 - n0} positions scored, expected {pr['scored']} (the split differs from the plan)"
        if err is not None:
            meta["prompts"].append({"name": pr["name"], "error": err, "s": round(time.time() - t1, 1)})
            if p.poll() is not None or done is None:   # the engine is gone or stuck: the run ends, meta.json keeps what scored
                fail(f"{pr['name']}: {err}")
            print(f"{pr['name']:12s} {len(pr['ids']):6d} tokens, FAILED: {err}; marked in meta.json, the run goes on",
                  flush=True)
            continue
        if not (out / f"first.{k}").exists():
            print(f"    {pr['name']}: no first-window logits (first.{k}): the full-vocab column stays empty", flush=True)
        meta["prompts"].append({"name": pr["name"], "first_line": n0, "end_line": n1, "first": f"first.{k}",
                                "s": round(time.time() - t1, 1)})
        print(f"{pr['name']:12s} {len(pr['ids']):6d} tokens, {n1 - n0} scored, {time.time() - t1:6.1f} s", flush=True)
    if a.greedy > 0:   # greedy answers after each prompt's head (the same load): tokens + where two runs part
        meta["greedy"] = []
        for k, pr in enumerate(st["prompts"]):
            if only and pr["name"] not in only:
                continue
            head = pr["ids"][:len(pr["ids"]) - pr["scored"]]
            t1 = time.time()
            # BGEN, not GEN: --batch 1 answers in batch slots (BRA / BT / BDONE), and GEN > 1 is refused
            send(f"BGEN {a.greedy} " + ",".join(map(str, head)) + "\n")
            toks = []
            while True:
                l = wait_for(("BPLACE", "BQ ", "BRA ", "BT ", "BDONE", "ERR", "BRE "), 1800)
                if l is None or l.startswith(("ERR", "BRE ")):
                    fail(f"{pr['name']}: greedy answer: {l!r}")
                if l.startswith("BRA "):
                    if l.split()[2:3] != ["1"]:   # BRA <slot> 0 <reason>: the admission was refused
                        fail(f"{pr['name']}: greedy answer: {l!r}")
                    continue
                if l.startswith("BDONE"):
                    break
                if l.startswith("BT "):   # BT <slot> <token>: [2] is the token, [1] is the slot
                    toks.append(int(l.split()[2]))
            meta["greedy"].append({"name": pr["name"], "tokens": toks, "s": round(time.time() - t1, 1)})
            print(f"{pr['name']:12s} greedy {len(toks)} tokens, {time.time() - t1:6.1f} s", flush=True)
    send("QUIT\n")
    try:
        p.wait(timeout=300)
    except subprocess.TimeoutExpired:
        p.kill()
    errf.close()
    log = (out / "engine.log").read_text(errors="replace").splitlines()
    meta["engine_lines"] = [l for l in log if re.search(r"expert cache \d+ slots|layer split: CUDA\d runs|prompt chunk "
                                                       r"auto|K-quant prompt kernels|BF16", l)][:12]
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    failed = [pr["name"] for pr in meta["prompts"] if "error" in pr]
    if failed:
        print(f"{a.out}: {len(failed)} of {len(meta['prompts'])} prompts FAILED ({', '.join(failed)}), marked in "
              f"meta.json; compare reads the rest", flush=True)
        return 1
    return 0


# ------------------------------------------------------------------------------------------------ compare
def read_run(d):
    d = pathlib.Path(d)
    meta = json.loads((d / "meta.json").read_text())
    rows = (d / "logpos.tsv").read_text().splitlines() if (d / "logpos.tsv").exists() else []
    res = {}
    for pr in meta["prompts"]:
        if pr.get("error"):   # a prompt that failed: marked in meta.json, its rows (if any) stay unread
            continue
        m = {}
        for l in rows[pr["first_line"]:pr["end_line"]]:
            f = l.split("\t")
            m[int(f[0])] = (int(f[1]), float(f[2]), [(int(x), float(y)) for x, y in (z.split(":") for z in f[8:8 + TOPK])])
        res[pr["name"]] = (m, d / pr["first"])
    return meta, res


def first_kl(fr, fa):
    import numpy as np

    def logp(f):
        x = np.fromfile(f, dtype=np.float32).astype(np.float64)
        x -= x.max()
        return x - np.log(np.exp(x).sum())
    lr, la = logp(fr), logp(fa)
    return float((np.exp(lr) * (lr - la)).sum()), bool(lr.argmax() == la.argmax())


def compare(ref, run):
    out, tot = {}, {"n": 0, "agree": 0, "conf": 0, "conf_agree": 0, "nll_r": 0.0, "nll_a": 0.0, "kls": [],
                    "fkl": [], "fagree": 0}
    for name, (rr, rf) in ref.items():
        if name not in run:   # a run of some prompts only (qkl.py run --only)
            continue
        ra, af = run[name]
        n = agree = conf = conf_agree = 0
        kls, nll_r, nll_a = [], 0.0, 0.0
        for q in sorted(set(rr) & set(ra)):
            tr, lr, kr = rr[q]
            ta, la, ka = ra[q]
            if tr != ta:
                raise SystemExit(f"{name} pos {q}: target {tr} != {ta} (not the same token set)")
            n += 1
            same = kr[0][0] == ka[0][0]
            agree += same
            if kr[0][1] - kr[1][1] >= RULE["conf_gap"]:
                conf += 1
                conf_agree += same
            nll_r -= lr
            nll_a -= la
            # KL(ref || run) over ref's top-64, both renormalized there; a token run does not list gets its 64th logp
            da, floor = dict(ka), min(b for _, b in ka)
            pr = [math.exp(b) for _, b in kr]
            pa = [math.exp(da.get(i, floor)) for i, _ in kr]
            sr, sa = sum(pr), sum(pa)
            kls.append(max(0.0, sum((x / sr) * math.log((x / sr) / (y / sa)) for x, y in zip(pr, pa) if x > 0)))
        fk, fs = first_kl(rf, af) if rf.exists() and af.exists() else (None, False)
        fkl = [fk] if fk is not None else []
        out[name] = summary(n, agree, conf, conf_agree, kls, nll_r, nll_a, fkl, int(fs))
        for k, v in (("n", n), ("agree", agree), ("conf", conf), ("conf_agree", conf_agree), ("nll_r", nll_r),
                     ("nll_a", nll_a), ("fagree", int(fs))):
            tot[k] += v
        tot["kls"] += kls
        tot["fkl"] += fkl
    out["ALL"] = summary(tot["n"], tot["agree"], tot["conf"], tot["conf_agree"], tot["kls"], tot["nll_r"], tot["nll_a"],
                         tot["fkl"], tot["fagree"])
    return out


def summary(n, agree, conf, conf_agree, kls, nll_r, nll_a, fkl, fagree):
    s = sorted(kls)
    n1 = max(n, 1)
    return {"positions": n, "top1": agree / n1, "top1_conf": conf_agree / max(conf, 1), "conf": conf,
            "flips": n - agree, "conf_flips": conf - conf_agree, "kl": sum(kls) / n1,
            "kl_p99": s[int(0.99 * (len(s) - 1))] if s else float("nan"),
            "kl_p999": s[int(0.999 * (len(s) - 1))] if s else float("nan"), "kl_max": s[-1] if s else float("nan"),
            "ppl_ref": math.exp(nll_r / n1), "ppl": math.exp(nll_a / n1),
            "first_kl": sum(fkl) / len(fkl) if fkl else float("nan"),
            "first_kl_max": max(fkl) if fkl else float("nan"), "first_agree": fagree, "first_n": len(fkl)}


def verdict(v):
    why = []
    if v["kl"] >= RULE["kl"]:
        why.append(f"KL {v['kl']:.4f} >= {RULE['kl']}")
    if v["top1"] < RULE["top1"]:
        why.append(f"top-1 {100 * v['top1']:.2f}% < {100 * RULE['top1']:.0f}%")
    if v["top1_conf"] < RULE["top1_conf"]:
        why.append(f"confident top-1 {100 * v['top1_conf']:.2f}% < {100 * RULE['top1_conf']:.1f}%")
    if v["ppl"] > v["ppl_ref"] * (1 + RULE["ppl"]):
        why.append(f"PPL +{100 * (v['ppl'] / v['ppl_ref'] - 1):.2f}% > +{100 * RULE['ppl']:.1f}%")
    if v["first_n"] and v["first_kl"] >= RULE["first_kl"]:
        why.append(f"first-token KL {v['first_kl']:.4f} >= {RULE['first_kl']}")
    if not why:
        return "PASS"
    # only the overall top-1 missed, with a small KL and no confident flip: near-tie flips, a judgement call
    return ("MARGINAL (" if len(why) == 1 and why[0].startswith("top-1") else "FAIL (") + "; ".join(why) + ")"


def verdict_floor(v, f):
    """The rule with each limit widened to what the floor arm (a change that cannot cost quality: another summation
    order or MORE precision) already shows against the same reference: a prompt that flips on any rounding change
    is judged against that flip rate, not against 0."""
    why = []
    kl = max(RULE["kl"], 1.5 * f["kl"])
    if v["kl"] >= kl:
        why.append(f"KL {v['kl']:.4f} >= {kl:.4f}")
    t1 = min(RULE["top1"], f["top1"] - 0.01)
    if v["top1"] < t1:
        why.append(f"top-1 {100 * v['top1']:.2f}% < {100 * t1:.2f}%")
    tc = min(RULE["top1_conf"], f["top1_conf"] - 0.005)
    if v["top1_conf"] < tc:
        why.append(f"confident top-1 {100 * v['top1_conf']:.2f}% < {100 * tc:.2f}%")
    dp = max(RULE["ppl"], 1.5 * abs(f["ppl"] / f["ppl_ref"] - 1))
    if v["ppl"] > v["ppl_ref"] * (1 + dp):
        why.append(f"PPL +{100 * (v['ppl'] / v['ppl_ref'] - 1):.2f}% > +{100 * dp:.2f}%")
    fk = max(RULE["first_kl"], 1.5 * f["first_kl"]) if f["first_n"] else RULE["first_kl"]
    if v["first_n"] and v["first_kl"] >= fk:
        why.append(f"first-token KL {v['first_kl']:.4f} >= {fk:.4f}")
    return why


def cmd_compare(a):
    ref_meta = json.loads((pathlib.Path(a.ref) / "meta.json").read_text())
    bf16 = bool(ref_meta.get("bf16_reference"))   # a BF16 model reference (tools/qfn/bf16_ref.py), not an engine run
    if ref_meta.get("partial"):   # bf16_ref.py marks meta.json "partial" from the start and clears it only
        print(f"WARNING: the reference {a.ref} is marked partial - its run did not finish; it holds only "
              f"the prompts it lists, and every score and the ranking are over that incomplete set.")
    _, ref_res = read_run(a.ref)
    if bf16:
        print(f"reference: {a.ref}   (the BF16 model's own distributions - tools/qfn/bf16_ref.py; "
              f"KL = KL(bf16 || run) over the reference's top-{TOPK} per scored position; conf = positions where "
              f"the reference's top-2 gap >= {RULE['conf_gap']} nats; first = full-vocab KL / same argmax after "
              f"the whole prompt)")
    else:
        print(f"reference: {a.ref}   (KL = KL(ref || run) over ref's top-{TOPK} per scored position; conf = positions where "
              f"ref's top-2 gap >= {RULE['conf_gap']} nats; first = full-vocab KL / same argmax after the whole prompt)")
    hdr = (f"{'run':10s} {'prompt':12s} {'pos':>5s} {'top1':>7s} {'flips':>5s} {'conf top1':>9s} {'KL mean':>9s} "
           f"{'KL p99':>8s} {'KL p99.9':>9s} {'KL max':>7s} {'PPL':>7s} {'dPPL':>7s} {'first KL':>9s} {'first=':>6s}")
    allres, verdicts = {}, []
    for d in a.runs:
        meta, run = read_run(d)
        r = compare(ref_res, run)
        name = pathlib.Path(d).name
        allres[name] = r
        print("\n" + hdr)
        for seg, v in r.items():
            if seg != "ALL" and not a.prompts:
                continue
            print(f"{name:10s} {seg:12s} {v['positions']:5d} {100 * v['top1']:6.2f}% {v['flips']:5d} "
                  f"{100 * v['top1_conf']:8.2f}% {v['kl']:9.6f} {v['kl_p99']:8.5f} {v['kl_p999']:9.5f} "
                  f"{v['kl_max']:7.4f} {v['ppl']:7.4f} "
                  f"{100 * (v['ppl'] / v['ppl_ref'] - 1):+6.2f}% {v['first_kl']:9.6f} {v['first_agree']:3d}/{v['first_n']}")
        verdicts.append(f"{name:10s} {verdict(r['ALL'])}")
        for l in meta.get("engine_lines", []):
            if "slots" in l or "K-quant" in l:
                print(f"    {l[:150]}")
        # the prompts that did not get compared, counted (NITS-141 kl-qwen4-fix 1): a prompt marked
        # failed in a meta.json simply drops out of compare(), and a run of some prompts (--only)
        # leaves the rest of the reference's prompts unscored - both were silent
        ref_names = [pr["name"] for pr in ref_meta.get("prompts", [])]
        not_scored = [n for n in ref_names if n not in r]
        if not_scored:
            ref_failed = {pr["name"] for pr in ref_meta.get("prompts", []) if pr.get("error")}
            run_failed = {pr["name"] for pr in meta.get("prompts", []) if pr.get("error")}
            cats = {"failed in the reference": [], "failed in the run": [], "not carried by the run": []}
            for n in not_scored:
                if n in ref_failed:
                    cats["failed in the reference"].append(n)
                elif n in run_failed:
                    cats["failed in the run"].append(n)
                else:
                    cats["not carried by the run"].append(n)
            why = [f"{k}: {', '.join(v)}" for k, v in cats.items() if v]
            print(f"{name}: {len(not_scored)} of {len(ref_names)} reference prompts not scored"
                  + (" (" + "; ".join(why) + ")" if why else ""))
    if bf16:
        print("\nthe reference is the BF16 model: RULE's PASS/FAIL is the kernel-against-kernel bar and does not "
              "apply - the question is closeness, ranked by mean KL (lower = closer), then top-1:")
        # a run with no scored positions (every prompt errored, or none intersects the reference) would sort
        # first on its vacuous KL 0.0 - rank only runs that actually scored, print the rest after, marked
        scored = {k: v for k, v in allres.items() if v["ALL"]["positions"] > 0}
        dead = [k for k in allres if k not in scored]
        for name, r in sorted(scored.items(), key=lambda kv: (kv[1]["ALL"]["kl"], -kv[1]["ALL"]["top1"])):
            v = r["ALL"]
            print(f"{name:10s} KL {v['kl']:.6f}  p99 {v['kl_p99']:.5f}  p99.9 {v['kl_p999']:.5f}  "
                  f"top1 {100 * v['top1']:.2f}%  "
                  f"confident top1 {100 * v['top1_conf']:.2f}%  PPL {v['ppl']:.4f} "
                  f"({100 * (v['ppl'] / v['ppl_ref'] - 1):+.2f}%)  first KL {v['first_kl']:.6f}")
        for name in dead:
            print(f"{name:10s} no positions scored against the reference - not ranked (its prompts all failed "
                  f"or none intersects the reference's)")
    else:
        print("\nPASS rule (each vs base): mean KL < %.2f, top-1 >= %.0f%%, top-1 >= %.1f%% where base's top-2 gap >= %.1f nats, "
              "PPL <= base +%.1f%%, mean first-token full-vocab KL < %.2f" % (RULE["kl"], 100 * RULE["top1"],
              100 * RULE["top1_conf"], RULE["conf_gap"], 100 * RULE["ppl"], RULE["first_kl"]))
        print("\n".join(verdicts))
    rg = json.loads((pathlib.Path(a.ref) / "meta.json").read_text()).get("greedy")
    for d in a.runs:
        g = json.loads((pathlib.Path(d) / "meta.json").read_text()).get("greedy")
        if not rg or not g:
            continue
        gr = {x["name"]: x["tokens"] for x in rg}
        same = tot = 0
        parts = []
        for x in g:
            r = gr.get(x["name"])
            if r is None:
                continue
            n = min(len(r), len(x["tokens"]))
            k = next((i for i in range(n) if r[i] != x["tokens"][i]), n)
            same += k
            tot += n
            parts.append(f"{x['name']} {k}/{n}")
        print(f"greedy {pathlib.Path(d).name}: identical prefix {same} of {tot} tokens ({100 * same / max(tot, 1):.1f}%): "
              + ", ".join(parts))
    if a.floor:
        fname = pathlib.Path(a.floor).name
        fl = allres.get(fname) or compare(ref_res, read_run(a.floor)[1])
        print(f"\nAgainst the floor arm {fname} (each prompt: KL < max(0.01, 1.5 x floor), top-1 >= min(98%, floor - 1%), "
              f"confident top-1 >= min(99.5%, floor - 0.5%), dPPL <= max(0.5%, 1.5 x |floor dPPL|), first KL < max(0.01, "
              f"1.5 x floor)):")
        print(f"{'floor':10s} " + "  ".join(f"{seg} KL {v['kl']:.4f} top1 {100 * v['top1']:.1f}%"
                                         for seg, v in fl.items() if seg != "ALL"))
        for name, r in allres.items():
            if name == fname:
                continue
            bad = {seg: verdict_floor(v, fl[seg]) for seg, v in r.items() if seg != "ALL" and seg in fl}
            bad = {k: w for k, w in bad.items() if w}
            print(f"{name:10s} " + ("PASS" if not bad else "FAIL (" + "; ".join(f"{k}: " + ", ".join(w) for k, w in bad.items()) + ")"))
    if a.record:
        record_measurement(a, a.ref, allres)
    if a.json:
        pathlib.Path(a.json).write_text(json.dumps(allres, indent=1))
    return 0


def record_measurement(a, ref, allres):
    """--record: append this compare's row to data/setting-measurements.json (PLAN-settings-quality-page-2
    item 2) through the ONE writer, tools/setting_measurements.py's append_row.  The numbers are the
    compare's own - the run's mean KL and top-1 against the reference, and the floor arm's KL as the
    repeat floor when --floor named one; nothing here is typed in.  One row per compare, for the run
    --record-run names (the only run when there is one): comparing several arms and recording one of them
    without naming it would put another arm's number under this one's value."""
    import setting_measurements as SM
    why = SM.record_ready(a)
    if why:
        raise SystemExit(why)
    names = [n for n in allres if n != "ALL"]
    want = a.record_run
    if want is None:
        if len(names) != 1:
            raise SystemExit(f"--record compares {len(names)} runs ({', '.join(names)}): name the one to "
                             f"record with --record-run")
        want = names[0]
    if want not in allres:
        raise SystemExit(f"--record-run {want!r} is not one of the compared runs ({', '.join(names)})")
    v = allres[want]["ALL"]
    if not v["positions"]:
        raise SystemExit(f"--record: run {want!r} scored no positions against {ref} - a KL of 0.0 over no "
                         f"positions is not a measurement (its prompts all failed, or none intersects the "
                         f"reference)")
    floor_kl = SM.NOT_MEASURED
    if a.floor:
        fname = pathlib.Path(a.floor).name
        fl = allres.get(fname)
        if fl and fl["ALL"]["positions"]:
            floor_kl = f"{fl['ALL']['kl']:.6f} (the floor arm {fname})"
    source = f"run: tools/qfn/kl.py compare {ref} {want}" + (f" --json {a.json}" if a.json else "")
    row = SM.new_row(a.record_setting, a.record_value, origin="run", date=SM.today(),
                     commit=SM.tree_commit(), kl=f"{v['kl']:.6f}",
                     kl_floor=floor_kl, top1=f"{100 * v['top1']:.2f}% of {v['positions']} positions",
                     source=source, note=(f"the run {want} against {pathlib.Path(ref).name}; "
                                          f"{verdict(v)}") + (f"; {a.record_note}" if a.record_note else ""),
                     **{k: val for k, val in SM.record_options(a).items() if k != "note"})
    written = SM.append_row(row, a.record)
    print(f"recorded: {a.record} - {written['setting']}={written['value']} on "
          f"{written['card_class']}, KL {written['kl']}, floor {written['kl_floor']}, "
          f"top-1 {written['top1']}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("build")
    p.add_argument("--out", required=True)
    p.add_argument("--tokenizer", default=TOK_DIR,
                   help="a model's pack tokenizer/ directory (the setup writes it: vocab.json, merges.txt, "
                        "token_type.json, tokenizer.json); the chat-boundary ids and the pre-tokenizer come from "
                        "it.  Default: $QFN_TOKENIZER or the Qwen3.8-Flash-Next pack on the lead's box - on any "
                        "other host (or for Qwen4) name the pack's tokenizer dir, e.g. "
                        "<models>/Qwen4-35B-A3B/pack-ud-iq3_xxs/tokenizer")
    p = sub.add_parser("run")
    p.add_argument("--config", required=True)
    p.add_argument("--set", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--env", action="append")
    p.add_argument("--pid-file")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--only", help="comma list of prompt names (a diagnosis run of some prompts)")
    p.add_argument("--greedy", type=int, default=0, help="then N greedy tokens after each prompt's head (same load)")
    p.add_argument("--greedy-only", action="store_true", help="only the greedy answers (no scored prompts)")
    p.add_argument("--arg", action="append", default=[], help="an extra engine argument (repeatable; e.g. --arg=--spec --arg=0)")
    p = sub.add_parser("compare")
    p.add_argument("ref")
    p.add_argument("runs", nargs="+")
    p.add_argument("--prompts", action="store_true")
    p.add_argument("--json")
    p.add_argument("--floor", help="a run dir (also one of the runs, or not): verdicts again with limits widened to it")
    SM.add_record_args(p)
    p.add_argument("--record-run", default=None,
                   help="which of the compared runs --record writes a row for (the only one when there is one)")
    a = ap.parse_args()
    return {"build": cmd_build, "run": cmd_run, "compare": cmd_compare}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
