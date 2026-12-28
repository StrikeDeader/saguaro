#!/usr/bin/env python3
"""tools/qwen4/long_ctx_check.py - the gate's long-ctx step (PLAN-gate-longctx; the 12-15 RCA's item D,
ref/RCA-paul-164k-20261215.md): the configured context proved on the host's own config - the 12-15 failure
was a 164K agent conversation refused 72 times because the slot budget was a fixed number, not the configured
context, and no gate grew a conversation past ~130K on a single card or restored one that large into a slot.

    long_ctx_check.py --config CONFIG.json [--port 8091] [--root CHECKOUT] [--long-tokens 200000]
                      [--pair-tokens 131072] [--turn-tokens 8192] [--grow-tokens 48] [--needle-tokens 256]
                      [--timeout 3600] [--load-timeout 900] [--save-timeout 300] [--seed 11]
                      [--prepared-session DIR] [--work DIR] [--dry-run]

CONFIG.json is a config ./saguaro.sh --setup wrote for ANY production engine - Qwen4/QFN (saguaro-qfn), DS4
(saguaro-ds4) or GLM (the plan p0-gm-per-engine item 1: the GM gate holds for every production engine, D-036;
the engine is read from the config and named in the output) - the host's production config, whose --max-context
is the context to prove - copied with only its port, log and the engine's saved-conversation folder moved
(served_smoke's rule; QFN's --session-dir, DS4's SAGUARO_DS4_SLOT_DIR and GLM's SAGUARO_GLM_SLOT_DIR - the
setup writes each - so a run never writes into the install's production state), served by the install's own
server.py on a spare port.  The items, in order:

  grow-200k   one conversation grown in agent-style turns to --long-tokens tokens (the plan: 200K; clamped to
              the host's context when it is smaller): a plain fact - the project's reference number - planted
              in the first turn (not a "vault code": the model took that for a trick and refused), tool-result-
              shaped synthetic filler per turn (ckpt_reuse_bench's corpus, deterministic from --seed), every
              answer appended exactly as answered, and the needle checked in the last turn.  A missed needle
              prints and saves the answer and the history, is asked once more in the live chat and once on a
              fresh server, and the FAIL line tells a refusal from lost context - a miss stays a FAIL
  grow-ctx    one conversation grown to the configured --max-context - or the guaranteed context the engine
              prints at load, when it prints one (the RCA's correction B, read from the engine log; until the
              engine prints one the configured --max-context is the target, and a box that cannot hold what it
              configures fails here, which is the point)
  restore     the server restarted, each grown conversation continued one turn from the engine's saved-
              conversation folder: the needle recalled, the restore's own lines in the log (QFN's
              ctx_source=disk/ram / sess_event=restored / read-back lines, DS4's "took back a N-token
              conversation", GLM's "glm slots: fast take" - a turn with none re-read the prompt from 0, and
              the RCA's failure lives in the restore path), the turn saves waited for before the restart (the
              serve path's write-behind)
  pair        two long conversations (>= --pair-tokens, the plan: 128K) grown and answered at once, one
              thread each: both needles recalled, no refusal between them

Each run also prints the impossible-config check's skip line (release_gate.longctx_impossible_skip: a model
that physically cannot run must be refused at load with numbers - the check is not wired into this step yet,
and force_config is withdrawn, Ken 12-17 p3-force UPDATE 1 D-041 - the plan p0-gm-per-engine item 1 names the
skip).

--prepared-session DIR (the plan p0-gm-per-engine item 2) takes the per-release saved conversation tools/
prepare_long_session.py wrote once per release per host (session.json - the conversation's history, its
needle, the target it was grown to - plus sessions/, the engine's saved-conversation files).  With it the
max_context conversation is NOT grown live: it is seeded into the run's session folder before the server
starts, restored from the saved file on its needle turn (the ctx-file item: the needle recalled AND the
restore's own lines in the log - the 1M read is paid once, here), and the restore item then covers the grown
200K conversation alone.  Without it the max_context conversation grows live (grow-ctx), as before.

Any refusal fails the step - EngineOutOfVram / EngineOutOfRam, "no free memory", "could not hold", the slot
budget's "has no room for N cells", BADM with its ram/solo marker, the DS4/GLM elastic refusals
(release_gate.longctx_refusal_lines, over the engine log and the server's output and over every failed
request's error body) - as does truncation (the needle gone) or finish=length below max_tokens (the 1.3.4
bug's shape: a refusal's one token read as max tokens; release_gate's own verdicts - the parsing is the
gate's, imported the way the soak step's scripts import it: the install is a checkout of this tree).  The
Paul 12-15 lines are pinned against the parser in tools/test_release_gate.py: they FAIL it - a build that
repeats them fails this step.  Exit 0 when every item passes.

stdlib only; no GPU is touched by the tool itself beyond the server it starts (the gate's model step: the
cards are the gate's around it).
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import shutil
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "tools"))
import ckpt_reuse_bench as CRB   # noqa: E402  (the replay's corpus: the filler's register and its ~1.33 tokens/word rule)
import config_values as CV       # noqa: E402
import maya_quants as MQ         # noqa: E402  (the config's engine family: QFN/Qwen4, DS4, GLM - each named in the output)
import release_gate as RG        # noqa: E402  (the step's pass/fail parsing - the gate and the hosts read it one way)
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))   # (gate_work beside this file)
import gate_work as GW  # noqa: E402  (tools/qwen4/gate_work.py: the work folder on disk, removed when the run ends)
from workdir import WorkFolder   # noqa: E402  (the gate's step work folder: removed on exit / signal, logs copied to --out)

NEEDLE = "ZULU-7-4412"           # the planted fact: unique, never generated by the filler
# A plain fact, not a secret: "Vault code ..." made the model treat the plant as a trick and refuse, so
# the needle is now the project's reference number, asked for the same way as any other first-turn fact.
PLANT = (f"Note for the record: the project's reference number is {NEEDLE}. Work the queue; each turn: read "
         f"the new instruction, do the step, report briefly, and stop. Begin.")
NEEDLE_QUESTION = "Report the project's reference number from the first instruction verbatim, and nothing else."
SYSTEM_PROMPT = " ".join(CRB.SYSTEM_LINES)
# the guaranteed context the engine prints at load (the RCA's correction B: the start-up memory plan proves the
# configured context fits and prints what the box guarantees).  The engine side (paul-kv-giveway-164k) has not
# landed in this tree yet, so the line's exact wording is the open question it owes; the parse is the loosest
# honest one - "guaranteed context" followed by the number, last line wins.  Until then the configured
# --max-context is the target.
GUARANTEED_RE = re.compile(r"guaranteed context[^\d]*(\d+)", re.IGNORECASE)
# a turn save's own lines: the server's INFO event (sess_event=turn_saved/wrote ... sess_tokens=N ...) and the
# engine's stderr line (session_dir.cpp via generate.cpp:19495 - ckpt_reuse_bench's TURN_SAVE_RE)
SAVE_EVENT_RE = re.compile(r"sess_event=(turn_saved|wrote)\b.*?sess_tokens=(\d+)")
# the growth loop's sizing of the FINAL turn's filler (PLAN-gate-longctx-fixes, bug 1 - the v1.3.10-rc1 gate's
# grow-ctx sent 1048782 prompt tokens + 48 to a 1048576-token config and the server rightly refused it: the
# loop's old stop checked only the post-answer prompt against the goal minus 816, then appended a full
# ~8192-token filler anyway).  The next filler is sized from the server's own usage.prompt_tokens instead:
#   NEEDLE_QUESTION_TOKENS  the needle question's own tokens (~13 words plus a template's message framing),
#   FINAL_MARGIN            the margin the sizing keeps over the corpus's ~1.33-tokens-per-word filler rule
#                           (the rule is the estimate, not the engine's count),
#   MIN_FINAL_FILLER        the smallest filler appended as a final turn - less and the loop grows no more.
NEEDLE_QUESTION_TOKENS = 64
FINAL_MARGIN = 512
# (gate-longctx #4: seconds a turn's restore-evidence lines may take to reach the log before the restore
# item declares their absence - the engine writes them at the request's start, so a genuine restore's line
# is already there when the answer comes back; the poll is for a lagging writer, not for the restore itself)
RESTORE_EVIDENCE_TIMEOUT = 30.0
MIN_FINAL_FILLER = 256

# The other production engines' own save lines (the plan p0-gm-per-engine item 1): DS4's slot keep writes a
# conversation aside ("saguaro ds4 slots: wrote a conversation to <path> (<s> s)" - ds4_main.cpp's note; it
# carries no token count, so any write inside the conversation's own window counts - the mark is taken before
# its last turn), and GLM's slot writer ("glm slots: fast save <n> positions, ..." / "glm slots: save <n>
# positions - ..." - glm_fast_path.cu; the count rule as QFN's, and the RAM move - "fast save <n> positions
# to RAM" - is not a disk save).
DS4_SAVE_RE = re.compile(r"wrote a conversation to\b")
GLM_SAVE_RE = re.compile(r"glm slots: (?:fast )?save (\d+) positions(?! to RAM)")
# The engine's saved-conversation folder is its own (the plan p0-gm-per-engine item 1): QFN's --session-dir
# argument; DS4's SAGUARO_DS4_SLOT_DIR and GLM's SAGUARO_GLM_SLOT_DIR environment keys (the setup writes
# them - saguaro.py's kept_conversations).
SESSION_ENV_KEY = {"qfn": None, "deepseek": "SAGUARO_DS4_SLOT_DIR", "glm": "SAGUARO_GLM_SLOT_DIR"}


def move_session_folder(cfg: dict, family: str, work: pathlib.Path) -> str | None:
    """Move the config's saved-conversation folder to the work folder (the test server must never write into
    the install's production state): QFN's --session-dir argument; DS4/GLM's slot-folder env key - set to the
    work folder when the config does not name one (a NOTE comes back), so the run's conversations stay inside
    the work folder whatever the install's default would be.  A NOTE, or None.  QFN with no --session-dir:
    None - the caller fails the config (the restore item cannot run without it)."""
    key = SESSION_ENV_KEY.get(family)
    if CV.is_model_host(cfg):                  # (a key of the config)
        cfg["session_dir"] = str(work / "sessions")
        return None
    if family == "qfn":
        args = cfg.get("args") or []
        if "--session-dir" in args[:-1]:
            args[args.index("--session-dir") + 1] = str(work / "sessions")
        return None
    if not key:
        return (f"NOTE the engine family {family!r} names no saved-conversation folder the tool knows: the "
                f"restore item proves what the engine's own folder shows (none moved)")
    env = cfg.get("env")
    if not isinstance(env, dict):
        env = {}
        cfg["env"] = env
    if key in env:
        env[key] = str(work / "sessions")
        return None
    env[key] = str(work / "sessions")
    return (f"NOTE the config names no {key}: the run's saved conversations go to {work / 'sessions'} (the "
            f"production folder is never written)")


def chat(port: int, body: dict, timeout: float) -> dict:
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def error_text(e: Exception) -> str:
    """A failed request's own words: an HTTPError's body (the server's error JSON - a refusal's message is in
    it), anything else its text."""
    if isinstance(e, urllib.error.HTTPError):
        try:
            return e.read().decode("utf-8", "replace")
        except Exception:   # noqa: BLE001
            return str(e)
    return str(e)


# every turn of a grown conversation is asked the same way: Qwen4's template writes the thinking level into the prompt's
# first line, so one turn with another setting shares no prefix with the rest and is read again from 0
THINK_OFF = {"chat_template_kwargs": {"enable_thinking": False}}


def answer_of(resp: dict) -> tuple:
    """(text, finish_reason, prompt_tokens, completion_tokens) of a chat completion."""
    c = (resp.get("choices") or [{}])[0]
    usage = resp.get("usage") or {}
    return ((c.get("message") or {}).get("content") or "", c.get("finish_reason"),
            usage.get("prompt_tokens"), usage.get("completion_tokens"))


def model_id(port: int) -> str | None:
    """The server's first model id (GET <port>/v1/models), or None when it does not answer (the request then
    carries the fallback id)."""
    try:
        req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/models")
        with urllib.request.urlopen(req, timeout=30) as r:
            data = json.loads(r.read().decode("utf-8", "replace"))
        models = data.get("data") or []
        if models and isinstance(models[0], dict):
            return models[0].get("id")
    except (urllib.error.URLError, OSError, ValueError, TimeoutError):
        pass
    return None


def read_max_context(args: list) -> int | None:
    """The config's --max-context - the context to prove (the RCA's rule: the configured context must be
    guaranteed).  None when the config does not name one."""
    if "--max-context" in (args or [])[:-1]:
        try:
            return int(args[args.index("--max-context") + 1])
        except ValueError:
            return None
    return None


def configured_context(cfg: dict) -> int | None:
    """read_max_context of a whole config (the model host's context is a key of its own, not an argument)."""
    return CV.context_of(cfg) if CV.is_model_host(cfg) else read_max_context(cfg["args"])


def guaranteed_context(text: str) -> int | None:
    """The guaranteed context the engine printed at load (the RCA's correction B), None when it prints none
    (the engine before B: the configured --max-context is the target, and a box that cannot hold it fails the
    step - which is the point)."""
    found = None
    for m in GUARANTEED_RE.finditer(text):
        found = int(m.group(1))
    return found


class Logs:
    """The run's two log files: the config's log (the engine's stderr, appended by the server's spawn) and the
    server's own output (stdout - the INFO lines).  Offsets per file so a phase's lines are that phase's
    alone; a file smaller than its mark (truncated across a restart) reads from 0."""

    def __init__(self, work: pathlib.Path):
        self.paths = (work / "server.log", work / "server.out")

    def sizes(self) -> tuple:
        return tuple(p.stat().st_size if p.exists() else 0 for p in self.paths)

    def text_since(self, mark: tuple) -> str:
        parts = []
        for p, off in zip(self.paths, mark):
            try:
                size = p.stat().st_size if p.exists() else 0
                with open(p, "rb") as f:
                    # (gate-longctx #2: a file smaller than its mark - truncated across a restart - reads
                    # from 0, as the class docstring says; min(off, size) skipped the lines written while
                    # the file was smaller than the mark, a third behaviour the docstring never named)
                    f.seek(0 if size < off else off)
                    parts.append(f.read().decode("utf-8", "replace"))
            except OSError:
                pass
        return "\n".join(parts)

    def text(self) -> str:
        return self.text_since((0, 0))


def wait_saved(logs: Logs, mark: tuple, expected: int, timeout: float, poll: float = 2.0):
    """The conversation's turn save reaching the engine's saved-conversation folder (the serve path's
    write-behind: the save lands seconds after the turn, ckpt_reuse_bench's docstring): a sess_event=turn_
    saved/wrote line or the engine's "turn save (...)" line with the conversation's token count (>= expected -
    256: the final save is the conversation's deepest, so an earlier turn's smaller save never matches), or -
    on the other production engines (the plan p0-gm-per-engine item 1) - GLM's disk save line with its
    position count (same count rule) or DS4's "wrote a conversation to" line (no count: any write inside the
    conversation's own window counts - the mark is taken before its last turn).  The matched line, or None
    when it never came.  `mark` is taken before the conversation's last (needle) turn, so the save that lands
    after it is in the scanned text from the first poll.  `poll` is the look-every-`poll`-seconds cadence:
    2.0 s on the live path (the save lands seconds after the turn); a test over a fixed log passes its own -
    the poll changes how often the text is read, never what counts as the save (PLAN-tools-suite-fast.md)."""
    end = time.time() + timeout
    while time.time() < end:
        text = logs.text_since(mark)
        for m in SAVE_EVENT_RE.finditer(text):
            if int(m.group(2)) >= expected - 256:
                return m.group(0)
        for m in CRB.TURN_SAVE_RE.finditer(text):
            if int(m.group(2)) >= expected - 256:
                return m.group(0)
        for m in GLM_SAVE_RE.finditer(text):
            if int(m.group(1)) >= expected - 256:
                return m.group(0)
        for m in DS4_SAVE_RE.finditer(text):
            return m.group(0)
        time.sleep(min(poll, max(0.0, end - time.time())))
    return None


def final_filler_tokens(goal: int, prompt_n: int, used: int, a) -> int:
    """The tokens the FINAL growth turn's filler may take, sized from the server's own count - prompt_n the
    last request's usage.prompt_tokens, used that answer's completion_tokens - so every request that follows
    lands at or under `goal`, never above (the server refuses a request whose prompt + max_tokens exceeds the
    context, and a refusal fails the step): the final growth turn itself (its answer budget grow_tokens), the
    needle turn (needle_tokens plus the question), and the restore item's continuation of the needle turn
    (both again - the restore re-sends the question over the saved history).  Negative when the goal has no
    room for that chain even without a final filler."""
    return (goal - prompt_n - used - a.grow_tokens
            - 2 * (a.needle_tokens + NEEDLE_QUESTION_TOKENS) - FINAL_MARGIN)


def grow_conv(port: int, model: str, tag: int, goal: int, a) -> tuple:
    """One conversation grown in agent-style turns to `goal` tokens: the reference number planted in the first turn,
    tool-result-shaped filler per turn (ckpt_reuse_bench's corpus, deterministic from the seed), every answer
    appended exactly as answered (the reuse-critical rule - a stripped history diverges).  The prompt's own
    token count comes from the server's usage (exact, not estimated), and every filler is sized from that
    count - a full turn's while a full turn's room remains, otherwise the FINAL turn sized to land the goal
    minus the answer budgets and FINAL_MARGIN, never above (final_filler_tokens; PLAN-gate-longctx-fixes,
    bug 1) - so the loop stops with the needle turn's prompt and every request after it inside the goal.
    Returns (hist, prompt_n, turns, err, why): err the failed request's text (the caller classifies it - a
    refusal or a plain failure), why the answer's own verdict (a growth turn's end is honest or it is the
    1.3.4 bug's shape: a refusal's one token with finish length)."""
    hist = [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": PLANT}]
    cap = max(16, goal // max(1, a.turn_tokens) + 16)   # (a runaway guard: each turn adds ~turn_tokens)
    prompt_n, turns = 0, 0
    while True:
        if turns >= cap:
            return hist, prompt_n, turns, None, f"the conversation never reached {goal} tokens in {cap} turns"
        try:
            resp = chat(port, {"model": model, "messages": hist, "temperature": 0,
                               "max_tokens": a.grow_tokens, **THINK_OFF}, a.timeout)
        except Exception as e:   # noqa: BLE001 - a failed request is the step's verdict to classify
            return hist, prompt_n, turns, error_text(e), None
        text, finish, pt, ct = answer_of(resp)
        why = RG.longctx_answer_verdict(finish, ct, a.grow_tokens)
        if why:
            return hist, prompt_n, turns, None, why
        hist.append({"role": "assistant", "content": text})
        turns += 1
        prompt_n = pt if isinstance(pt, int) else prompt_n + a.turn_tokens + max(1, len(text) * 4 // 3)
        used = ct if isinstance(ct, int) else max(1, len(text) * 4 // 3)
        room = final_filler_tokens(goal, prompt_n, used, a)
        if room >= a.turn_tokens:
            hist.append({"role": "user", "content": CRB.tool_message(tag, turns, a.turn_tokens, a.seed)})
        elif room >= MIN_FINAL_FILLER:
            hist.append({"role": "user", "content": CRB.tool_message(tag, turns, room, a.seed)})
        else:
            return hist, prompt_n, turns, None, None


def needle_turn(port: int, model: str, hist: list, a) -> tuple:
    """The conversation's last turn: the needle question - the planted fact must still be there (the
    truncation's detector: a context cut to fit, or a restore that lost it, takes it with it) and the answer
    must have finished (the needle turn asks for one line).  Sent with thinking OFF - chat_template_kwargs
    {"enable_thinking": false}, the field /v1/chat/completions reads (serve/frontend.py's openai_to_messages,
    which the Qwen4 template renders as a closed think block): the v1.3.10-rc1 gate's needle turn ran out
    of its 256-token budget on a thinking model (finish=length - mortar's pair, Paul's pair, the Mac's
    grow-200k), and how much a model thinks before answering is not bounded by anything the harness can
    name, so a bigger budget is a guess (rc1 guessed 256 and lost).  The question asks for one line of
    verbatim recall, which needs no thinking: with it off the 256 budget is honestly enough, the answer
    finishes with stop, and a finish=length here is then a true truncation (or a refusal in disguise) -
    which still FAILS (the plan; release_gate.longctx_needle_verdict is unchanged).  The growth turns are sent the
    same way (THINK_OFF), so this turn continues them; how much of it the server reused is printed.  Returns
    (why, text, err, pt, ct)."""
    msgs = list(hist) + [{"role": "user", "content": NEEDLE_QUESTION}]
    try:
        resp = chat(port, {"model": model, "messages": msgs, "temperature": 0,
                           "max_tokens": a.needle_tokens, **THINK_OFF}, a.timeout)
    except Exception as e:   # noqa: BLE001
        return None, "", error_text(e), None, None
    text, finish, pt, ct = answer_of(resp)
    reused = ((resp.get("usage") or {}).get("prompt_tokens_details") or {}).get("cached_tokens")
    if isinstance(reused, int) and isinstance(pt, int):
        print(f"NOTE the needle turn reused {reused} of its {pt} prompt tokens", flush=True)
    return RG.longctx_needle_verdict(finish, ct, a.needle_tokens, text, NEEDLE), text, None, pt, ct


# A missed needle is a diagnosis, not just a FAIL: the first answer is printed and saved with the whole
# history, the question is asked once more in the live chat and once on a fresh server, and the FAIL line
# tells a refusal (the model would not say it) from lost context (the context no longer holds it).  A miss
# stays a FAIL either way - the retries only name which of the two it was.
# "don't know" / "do not know" are NOT refusals: the model does not hold the fact, which is lost
# context - either spelling.  (Counting only the contracted form let the naming flip on punctuation.)
REFUSAL_RE = re.compile(r"\b(i (can'?t|cannot|couldn'?t|won'?t|will not|am (unable|not able))"
                        r"|refus\w*|unable to|not able to|i'?m sorry|i am sorry)\b", re.IGNORECASE)


def looks_like_refusal(text: str) -> bool:
    """The answer's own refusal shape (a finished answer that would not give the fact), as opposed to a
    plain miss with no refusal words - the first signal classify_needle_miss reads."""
    return bool(text) and REFUSAL_RE.search(text) is not None


def is_needle_miss(why, text: str) -> bool:
    """The needle-gone verdict (finish=stop, the fact absent) - the only miss the retries diagnose.  A
    finish=length / refusal-in-disguise verdict is already its own diagnosis and is not retried."""
    return why is not None and str(why).startswith("the needle is gone") and NEEDLE not in (text or "")


def save_needle_miss(work, label: str, hist: list, answer: str, why: str):
    """Print the missed answer and save the answer and the whole history (the run's work folder, when one
    is given - the gate's --out copy keeps it) so the miss can be read back without re-growing.  Returns
    the saved path, or None when there is no work folder to save into (the answer is still printed)."""
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "-", str(label or "needle")).strip("-") or "needle"
    print(f"needle miss ({safe}): the answer was:\n{answer}\n(why: {why}; {len(hist)} history messages)",
          flush=True)
    if work is None:
        return None
    path = pathlib.Path(work) / f"needle-miss-{safe}.json"
    try:
        path.write_text(json.dumps({"label": str(label), "why": why, "answer": answer, "hist": hist},
                                   indent=1), encoding="utf-8")
    except OSError as e:
        print(f"needle miss ({safe}): the answer and history could not be saved to {path}: {e}", flush=True)
        return None
    print(f"needle miss ({safe}): the answer and the history ({len(hist)} messages) saved to {path}",
          flush=True)
    return path


def classify_needle_miss(first: str, live: str | None, fresh: str | None) -> str:
    """Refusal or lost context, from the three answers: a retry that recalled the fact proves the context
    held it (the live retry first, then the fresh server - the live server had lost it); otherwise a
    refusal-shaped answer names a refusal, and no refusal shape anywhere names lost context."""
    if live and NEEDLE in live:
        return "the live retry recalled it (the first miss was not lost context)"
    if fresh and NEEDLE in fresh:
        return "a fresh server recalled it from the same history (the live server lost the context)"
    answers = [t for t in (first, live, fresh) if t]
    if answers and any(looks_like_refusal(t) for t in answers):
        return "refusal: neither retry recalled it and an answer refused"
    return "lost context: neither the live retry nor a fresh server recalled it"


def fresh_retry_due(diag: dict | None) -> bool:
    """Whether a diagnosed miss still earns the fresh-server ask: the live retry missed the needle
    (needle-gone) or it never got an answer (the live server ended - a restart is the next ask).  A live
    retry that recalled it needs no fresh ask, and a live finish=length / refusal-in-disguise verdict is
    its own diagnosis - neither is a needle-gone miss, so neither is re-asked on a fresh server."""
    if not diag:
        return False
    if diag.get("live_err") is not None:
        return True
    return is_needle_miss(diag.get("live_why"), diag.get("live_answer") or "")


def needle_turn_with_live_retry(port: int, model: str, hist: list, a, work=None, label: str = "needle") -> tuple:
    """needle_turn, with one more ask in the live chat on a miss (the first answer printed and saved first).
    Returns (why, text, err, pt, ct, diag): diag is None when there was no miss to diagnose (a pass, or a
    verdict that is its own diagnosis), else a dict with the first/live answers and a provisional
    classification (fresh-server evidence, when a caller has it, refines it via classify_needle_miss)."""
    why, text, err, pt, ct = needle_turn(port, model, hist, a)
    if err is not None or not is_needle_miss(why, text):
        return why, text, err, pt, ct, None
    saved = save_needle_miss(work, label, hist, text, why)
    live_why, live_text, live_err, _lpt, _lct = needle_turn(port, model, hist, a)
    diag = {"original_why": why, "first_answer": text, "live_answer": live_text, "live_why": live_why,
            "live_err": live_err, "saved": saved}
    if live_err is not None:
        diag["classification"] = f"the live retry failed: {live_err[:200]}"
    else:
        diag["classification"] = classify_needle_miss(text, live_text, None)
    return why, text, None, pt, ct, diag


def fresh_server_needle_retry(restart, port: int, model: str, hist: list, a, diag: dict) -> str:
    """The miss's second retry, on a fresh server: `restart` stops and starts the server (the caller's own
    stop/start), then the needle question is asked once over the same history.  Returns the refined
    classification (the first/live answers and this fresh answer through classify_needle_miss); a restart
    that fails keeps the live classification and says so - the miss stays a FAIL either way."""
    try:
        restart()
    except Exception as e:   # noqa: BLE001 - the fresh-server ask never ran: the live diagnosis stands
        return (f"{diag.get('classification', 'lost context')} (the fresh-server retry could not restart "
                f"the server: {type(e).__name__}: {e})")
    _why, fresh_text, fresh_err, _pt, _ct = needle_turn(port, model, hist, a)
    if fresh_err is not None:
        return (f"{diag.get('classification', 'lost context')} (the fresh-server retry failed: "
                f"{fresh_err[:200]})")
    return classify_needle_miss(diag.get("first_answer") or "", diag.get("live_answer"),
                                fresh_text)


def grow_and_check(port: int, model: str, tag: int, goal: int, a, logs: Logs) -> tuple:
    """One conversation grown and its needle checked: (ok, hist, why, expected, mark).  expected is the
    conversation's token count after the needle turn (the save the restore item waits for), mark the log
    sizes taken before the needle turn (its save's lines land after it).  A missed needle gets one live
    retry (grow_and_check_diag); the diagnosis is dropped here for the callers that only take the verdict."""
    ok, hist, why, expected, mark, _diag = grow_and_check_diag(port, model, tag, goal, a, logs)
    return ok, hist, why, expected, mark


def grow_and_check_diag(port: int, model: str, tag: int, goal: int, a, logs: Logs,
                        work=None, label: str | None = None) -> tuple:
    """grow_and_check with the miss diagnosis: (ok, hist, why, expected, mark, diag).  On a missed needle
    the first answer and history are printed and saved, the question is asked once more in the live chat,
    and `why` carries the classification (a miss stays a FAIL) - diag holds the evidence for a caller that
    can also restart the server (main's grow_item: one more ask on a fresh server)."""
    hist, prompt_n, turns, err, why = grow_conv(port, model, tag, goal, a)
    if err is not None:
        return False, hist, f"a request failed: {err[:200]}", None, None, None
    if why is not None:
        return False, hist, f"turn {turns}: {why}", None, None, None
    mark = logs.sizes()
    nwhy, text, nerr, pt, ct, diag = needle_turn_with_live_retry(
        port, model, hist, a, work=work, label=label or f"grow-{tag}")
    if nerr is not None:
        return False, hist, f"the needle turn's request failed: {nerr[:200]}", None, None, None
    if nwhy is not None:
        why_out = f"the needle turn: {nwhy}"
        if diag is not None:
            why_out += f" - {diag['classification']} (a miss stays a FAIL"
            if diag.get("saved"):
                why_out += f"; the first answer and history were saved to {diag['saved']}"
            why_out += ")"
        return False, hist, why_out, None, None, diag
    hist.append({"role": "user", "content": NEEDLE_QUESTION})
    hist.append({"role": "assistant", "content": text})
    expected = (pt if isinstance(pt, int) else prompt_n) + (ct if isinstance(ct, int) else 0)
    return True, hist, (f"reached ~{prompt_n} tokens in {turns} growth turns; the needle recalled "
                        f"(finish=stop, {len(text)} chars)"), expected, mark, None


class ServerProc:
    """The install's own server.py on the gate's port (the long-ctx tool and the prepare tool share it, the plan
    p0-gm-per-engine item 2): started in its own process group, waited for until /health answers (load_timeout
    seconds), stopped with SIGTERM to the group (SIGKILL when it does not come down; on Windows - no process
    groups, no killpg - the server process itself is ended).  The server's stdout goes
    to `out` - appended across restarts: the restart's lines follow the first engine's."""

    def __init__(self, root: pathlib.Path, argv: list, port: int, load_timeout: float, out):
        self.root, self.argv, self.port = root, argv, port
        self.load_timeout, self.out = load_timeout, out
        self.p = None

    def start(self):
        """serve/server.py up and healthy (SystemExit-free: a RuntimeError says why)."""
        self.p = subprocess.Popen(self.argv, cwd=str(self.root), stdout=self.out, stderr=subprocess.STDOUT,
                                  start_new_session=True, env=dict(os.environ, SAGUARO_NO_BROWSER="1"))
        t0 = time.time()
        while True:
            if self.p.poll() is not None:
                raise RuntimeError(f"the server exited ({self.p.returncode}); see {self.out.name}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=5) as r:
                    if r.status == 200:
                        return
            except (urllib.error.URLError, OSError):
                pass
            if time.time() - t0 > self.load_timeout:
                raise RuntimeError(f"not ready in {self.load_timeout:.0f} s; see {self.out.name}")
            time.sleep(2)

    def stop(self):
        p, self.p = self.p, None
        if p is None:
            return
        if hasattr(os, "killpg"):                       # (POSIX: the group - the server and the engine it
            try:                                        #  started together.  Windows has no process groups
                os.killpg(p.pid, signal.SIGTERM)        #  and no os.killpg: the server itself is ended -
            except ProcessLookupError:                  #  its exit ends the engine on its way out, as
                pass                                    #  anywhere; TerminateProcess is the hard stop)
        else:
            try:
                p.terminate()
            except OSError:
                pass                                    # (already gone: its exit is the run's verdict)
        try:
            p.wait(timeout=90)
        except Exception:              # noqa: BLE001 - TimeoutExpired or a signal's race: force it down
            try:
                if hasattr(os, "killpg"):
                    os.killpg(p.pid, getattr(signal, "SIGKILL", signal.SIGTERM))
                else:
                    p.kill()
            except (ProcessLookupError, OSError):
                pass
            p.wait()


def copied_config(cfg: dict, family: str, work: pathlib.Path, port: int) -> tuple:
    """The run's config (the plan p0-gm-per-engine item 2: the prepare tool and the check tool copy it the same
    way): the production config with only its port, log and the engine's saved-conversation folder moved to the
    work folder (served_smoke's rule - the test server never writes the install's production state) and the
    api_key popped (the test server is local, on its own port: no key to send, none to print).  The caller's
    config is not touched (the args and env lists are copied).  (cfg, note) - note is move_session_folder's
    NOTE, when there is one."""
    cfg = dict(cfg)
    for key in ("args", "env"):
        if isinstance(cfg.get(key), (list, dict)):
            cfg[key] = type(cfg[key])(cfg[key])
    cfg.update(port=port, log=str(work / "server.log"))
    cfg.pop("api_key", None)
    return cfg, move_session_folder(cfg, family, work)


def load_prepared(path: pathlib.Path, family: str, cfg_ctx: int | None) -> tuple:
    """The per-release saved conversation (the plan p0-gm-per-engine item 2): the artifact folder tools/
    prepare_long_session.py wrote once per release per host - session.json (the manifest: the conversation's
    history, its needle, the target it was grown to) + sessions/ (the engine's saved-conversation files) -
    read and checked against this run.  (manifest, err): err says why the artifact cannot serve this config
    (missing, malformed, another engine's, grown to another context), manifest the checked artifact."""
    manifest_path = path / "session.json"
    if not manifest_path.is_file():
        return None, (f"the prepared session {path} has no session.json: it is not a prepared session folder "
                      f"(tools/qwen4/prepare_long_session.py writes one)")
    try:
        m = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        return None, f"the prepared session's session.json cannot be read: {e}"
    if not isinstance(m, dict) or m.get("format") != "saguaro-longctx-session":
        return None, "the prepared session's session.json is not a saguaro-longctx-session manifest"
    if m.get("version") != 1:
        return None, f"the prepared session's format version is {m.get('version')!r}, this tree reads 1"
    if m.get("needle") != NEEDLE:
        return None, (f"the prepared session's needle is {m.get('needle')!r}, this tree plants {NEEDLE!r}: "
                      f"re-run tools/qwen4/prepare_long_session.py")
    if m.get("family") != family:
        return None, (f"the prepared session was made for the {m.get('family')!r} engine, this config is "
                      f"{family!r}: re-run prepare_long_session.py for this config")
    if not isinstance(m.get("hist"), list) or not m.get("hist"):
        return None, "the prepared session carries no conversation history"
    if not isinstance(m.get("target"), int) or m["target"] <= 0:
        return None, "the prepared session carries no token target"
    if cfg_ctx is not None and m["target"] != cfg_ctx:
        return None, (f"the prepared session was grown to {m['target']} tokens, this config's --max-context is "
                      f"{cfg_ctx}: re-run tools/qwen4/prepare_long_session.py (the artifact proves one "
                      f"configured context)")
    return m, None


def seed_sessions(prepared: pathlib.Path, work: pathlib.Path) -> str:
    """The prepared session's saved-conversation files into the run's session folder (before the server starts:
    the engine reads its folder at start), returning the number of entries copied."""
    src = prepared / "sessions"
    dst = work / "sessions"
    dst.mkdir(parents=True, exist_ok=True)
    n = 0
    if src.is_dir():
        for p in sorted(src.iterdir()):
            if p.is_file():
                shutil.copy2(p, dst / p.name)
                n += 1
    return n


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=pathlib.Path, default=pathlib.Path(__file__).resolve().parents[2])
    ap.add_argument("--config", type=pathlib.Path, required=True, help="a setup-written production config - "
                                                                       "Qwen4/QFN, DS4 or GLM (the host's "
                                                                       "production config: its --max-context is "
                                                                       "the context to prove; the engine is read "
                                                                       "from the config and named in the output)")
    ap.add_argument("--python", default=sys.executable, help="the server's Python (the setup's venv)")
    ap.add_argument("--port", type=int, default=8091)
    ap.add_argument("--work", type=pathlib.Path, default=None)
    ap.add_argument("--out", type=pathlib.Path, default=None,
                    help="the gate's own out dir: the run's logs are copied there and the tool's own temp "
                         "work dir (the session saves with it) removed on exit, on SIGINT/SIGTERM and on an "
                         "exception (PLAN-gate-tool-fixes-1311 item 1)")
    ap.add_argument("--keep-work", action="store_true",
                    help="keep the run's work folder for debugging (its path prints); default: the folder is "
                         "removed when the run ends, the saved conversations and logs with it")
    ap.add_argument("--long-tokens", type=int, default=200000,
                    help="the first conversation's target (the plan: 200K; clamped to the host's context)")
    ap.add_argument("--pair-tokens", type=int, default=131072,
                    help="the pair's conversations' target (the plan: >=128K; clamped to the host's context)")
    ap.add_argument("--turn-tokens", type=int, default=8192, help="each growth turn's filler message, ~tokens")
    ap.add_argument("--grow-tokens", type=int, default=48, help="each growth turn's answer cap")
    ap.add_argument("--needle-tokens", type=int, default=256, help="the needle turn's answer cap")
    ap.add_argument("--timeout", type=float, default=3600.0,
                    help="one request's timeout (s: a 200K prompt's prefill is minutes on the slow hosts, and "
                         "the pair runs two at once)")
    ap.add_argument("--load-timeout", type=float, default=900.0)
    ap.add_argument("--save-timeout", type=float, default=300.0,
                    help="seconds a conversation's turn save may take to reach the session folder (the serve "
                         "path's write-behind delay)")
    ap.add_argument("--seed", type=int, default=11, help="the filler's seed: same seed, same traffic")
    ap.add_argument("--prepared-session", type=pathlib.Path, default=None, metavar="DIR",
                    help="the per-release saved conversation (the plan p0-gm-per-engine item 2): the artifact "
                         "folder tools/qwen4/prepare_long_session.py wrote once per release per host (session."
                         "json + sessions/).  With it, the max_context conversation is NOT grown live - it is "
                         "restored from the saved file and its needle checked (the 1M read is paid once, here) "
                         "and the restore item covers the grown 200K conversation alone.  Without it the "
                         "max_context conversation grows live, as before (the step NOTEs it)")
    ap.add_argument("--dry-run", action="store_true", help="print the plan only; no HTTP, no server")
    a = ap.parse_args()
    GW.set_keep(a.keep_work)
    root = a.root.resolve()
    work = a.work or GW.default_work(root, "longctx-")
    GW.register(work)
    work.mkdir(parents=True, exist_ok=True)
    keeper = WorkFolder(work, own=a.work is None and not a.keep_work, out=a.out).install()   # (--keep-work: kept, logs still copied)
    # (gate-longctx #5: the config read, the args index and the session-dir move used to run before the run's
    # try, so a malformed config or a missing key exited as a traceback - the exit code was right, the message
    # was not; the setup's failures are the step's verdict too, as clean FAIL lines)
    try:
        cfg = json.loads(a.config.read_text(encoding="utf-8"))   # (only the port, the log and the saved conversations moved)
        family = MQ.family_of(cfg)
        label = RG.longctx_engine_label(family)
        cfg, note = copied_config(cfg, family, work, a.port)
        if note:
            print(note)
        cfg_path = work / "longctx.json"
        server = [a.python, str(root / "serve" / "server.py"), "--config", str(cfg_path), "--port", str(a.port),
                  "--host", "127.0.0.1"]
        print(f"engine: {family} ({label}): config {a.config}")
        print(RG.longctx_impossible_skip())
        # the per-release saved conversation (the plan p0-gm-per-engine item 2): checked against this config before
        # the server starts - a wrong or stale artifact fails the run here, never silently grows past it
        prepared = None
        if a.prepared_session is not None:
            cfg_ctx0 = configured_context(cfg)
            prepared, why = load_prepared(a.prepared_session.resolve(), family, cfg_ctx0)
            if prepared is None:
                print(f"FAIL prepared-session: {why}")
                return 1
            n = seed_sessions(a.prepared_session.resolve(), work)
            print(f"prepared session: {a.prepared_session} ({prepared['target']} tokens, {len(prepared['hist'])} "
                  f"messages, {n} session file(s) seeded into {work / 'sessions'}) - the max_context conversation "
                  f"is restored from it, not grown live")
        print(f"work {work}\nconfig: {json.dumps(cfg)}\nserver: {' '.join(server)}")
        if a.dry_run:
            print("the plan (dry run - nothing sent):")
            if prepared is not None:
                print(f"  items:       grow-200k (~{a.long_tokens} tokens), ctx-file (the prepared "
                      f"{prepared['target']}-token conversation restored from the saved file), restore (restart + "
                      f"continue grow-200k), pair (2 x ~{a.pair_tokens} at once)")
            else:
                print(f"  items:       grow-200k (~{a.long_tokens} tokens), grow-ctx (the configured --max-context), "
                      f"restore (restart + continue each), pair (2 x ~{a.pair_tokens} at once)")
            print(f"  growth:      agent-style turns of ~{a.turn_tokens}-token tool results, every answer appended "
                  f"as answered; the needle {NEEDLE!r} planted in the first turn, checked in the last")
            print(f"  verdicts:    release_gate's own - longctx_refusal_lines / longctx_answer_verdict / "
                  f"longctx_needle_verdict / longctx_restore_lines")
            keeper.cleanup()
            return 0
        cfg_path.write_text(json.dumps(cfg, indent=1), encoding="utf-8")
        if family == "qfn" and "--session-dir" not in (cfg.get("args") or [])[:-1]:
            print("FAIL config: the config has no --session-dir - the restore item cannot run (the host's "
                  "production config must carry it: the gate proves the restore path)")
            keeper.cleanup()
            return 1
        cfg_ctx = configured_context(cfg)
        if cfg_ctx is None:
            print("FAIL config: the config carries no --max-context: the configured context cannot be proved "
                  "(the engine's printed guaranteed context may still name it)")
            keeper.cleanup()
            return 1
    except Exception as e:   # noqa: BLE001 - a malformed config, a missing key or an unreadable file is the step's verdict
        print(f"FAIL config/setup: {type(e).__name__}: {e}")
        keeper.cleanup()
        return 1
    logs = Logs(work)
    out_f = open(work / "server.out", "ab")   # (append: the restart's lines follow the first engine's)
    srv = ServerProc(root, server, a.port, a.load_timeout, out_f)
    start, stop = srv.start, srv.stop

    results = []
    try:
        start()
        model = None
        t0 = time.time()
        while model is None and time.time() - t0 < 60:
            model = model_id(a.port)
            if model is None:
                time.sleep(2)
        model = model or "qwen4"
        # the guaranteed context the engine printed at load (the RCA's correction B): when it prints one, that
        # is the host's context to prove; when it does not, the configured --max-context is it - and a box that
        # cannot hold what it configures fails here, which is the point (the 12-15 RCA).
        g = guaranteed_context(logs.text())
        ctx = g if g else cfg_ctx
        if g and g != cfg_ctx:
            print(f"NOTE the engine printed a guaranteed context of {g} (the config's --max-context is "
                  f"{cfg_ctx}): the step proves {g}")
        goal_a = min(a.long_tokens, ctx)
        goal_pair = min(a.pair_tokens, ctx)
        if goal_a < a.long_tokens:
            print(f"NOTE the host's context is {ctx}: the 200K item is clamped to it")
        if goal_pair < a.pair_tokens:
            print(f"NOTE the host's context is {ctx}: the pair's conversations are clamped to it (the plan's "
                  f"floor is {a.pair_tokens})")
        # ---- grow-200k: one conversation grown in agent-style turns, the needle checked, its turn save waited
        # for (the wait's window stays that conversation's alone: a deeper later conversation's saves would
        # match its count otherwise).  The max_context conversation: grown live (grow-ctx), or - with the
        # per-release saved file (the plan p0-gm-per-engine item 2) - restored from it (ctx-file): the needle
        # turn proves the engine holds and answers the configured context, the 1M read is paid once, here.
        convs: dict = {}

        def grow_item(name: str, tag: int, goal: int):
            t1 = time.time()
            ok, hist, why, expected, mark, diag = grow_and_check_diag(a.port, model, tag, goal, a, logs,
                                                                      work=work, label=name)
            if not ok and fresh_retry_due(diag):
                # the live retry missed too: one more ask on a fresh server (stop/start - the server is
                # up again afterwards for the next item), refining refusal vs lost context in the FAIL
                # line; a miss stays a FAIL either way
                classification = fresh_server_needle_retry(lambda: (stop(), start()), a.port, model, hist, a, diag)
                why = f"the needle turn: {diag['original_why']} - {classification} (a miss stays a FAIL"
                if diag.get("saved"):
                    why += f"; the first answer and history were saved to {diag['saved']}"
                why += ")"
            convs[name] = {"hist": hist, "expected": expected, "mark": mark, "saved": None}
            results.append(ok)
            print(f"{'PASS' if ok else 'FAIL'} {name}: {why} ({time.time() - t1:.0f} s)", flush=True)
            if ok:
                convs[name]["saved"] = wait_saved(logs, mark, expected, a.save_timeout)
                if convs[name]["saved"] is None:
                    print(f"NOTE {name}: the conversation's turn save had not reached the session folder in "
                          f"{a.save_timeout:.0f} s (the restore item reports it)", flush=True)

        grow_item("grow-200k", 0, goal_a)
        if prepared is None:
            grow_item("grow-ctx", 1, ctx)
        else:
            t1 = time.time()
            mark = logs.sizes()
            nwhy, _text, nerr, _pt, _ct, diag = needle_turn_with_live_retry(
                a.port, model, prepared["hist"], a, work=work, label="ctx-file")
            restored = RG.longctx_restore_lines(logs.text_since(mark))
            if nerr is not None:
                why = f"the prepared conversation's request failed: {nerr[:200]}"
                ok = False
            elif nwhy is not None:
                why = f"the needle turn: {nwhy}"
                if diag is not None:
                    why += f" - {diag['classification']} (a miss stays a FAIL"
                    if diag.get("saved"):
                        why += f"; the first answer and history were saved to {diag['saved']}"
                    why += ")"
                ok = False
            elif not restored:
                why = ("the answer came back (finish=stop, the needle recalled) but the log carries no restore "
                       "line - the prepared conversation was re-read from 0, not restored from the saved file")
                ok = False
            else:
                why = (f"the prepared {prepared['target']}-token conversation restored from the saved file and "
                       f"recalled the needle in {time.time() - t1:.0f} s; the log's restore lines: "
                       f"{restored[0][:120]}")
                ok = True
            results.append(ok)
            print(f"{'PASS' if ok else 'FAIL'} ctx-file: {why}", flush=True)
        # ---- restore: the server restarts, the grown conversation(s) are continued one turn from the engine's
        # saved-conversation folder - the needle recalled and the restore's own lines in the log (a turn with
        # none re-read the prompt from 0: the RCA's failure lives in it).  With the prepared file the max_context
        # conversation's restore-from-disk is the ctx-file item above (the 1M read is paid once, there), so the
        # restart restores the grown 200K conversation alone.
        pending: dict = {}
        restore_names = ("grow-200k",) if prepared is not None else ("grow-200k", "grow-ctx")
        for name in restore_names:
            c = convs[name]
            if c["expected"] is None:
                results.append(False)
                print(f"FAIL restore/{name}: its grow item failed; the restore item cannot add to it",
                      flush=True)
                continue
            if c["saved"] is None:
                results.append(False)
                print(f"FAIL restore/{name}: the conversation never reached the session folder (no turn save "
                      f"landed in {a.save_timeout:.0f} s); the restore item cannot prove the restore",
                      flush=True)
                continue
            pending[name] = c
        if pending:
            stop()
            start()
            for name in restore_names:
                c = pending.get(name)
                if c is None:
                    continue
                t2 = time.time()
                # (gate-longctx M1/#1: the mark is each conversation's OWN, taken before ITS turn - one
                # restart-wide mark let grow-200k's restore line satisfy grow-ctx's check when grow-ctx
                # silently re-read its prompt from 0; the ctx-file item above already marks per turn)
                mark = logs.sizes()
                # (the restore server is already a fresh server - the restart above - so a miss here gets
                # the live retry only; the fresh-server ask would be the same server again)
                nwhy, _text, nerr, _pt, _ct, diag = needle_turn_with_live_retry(
                    a.port, model, c["hist"], a, work=work, label=f"restore-{name}")
                restored = RG.longctx_restore_lines(logs.text_since(mark))
                # (gate-longctx #4: a lagging log write gets a short poll before absence is declared -
                # wait_saved polls for the same reason; a genuine restore's line is already there)
                if nerr is None and nwhy is None and not restored:
                    end = time.time() + RESTORE_EVIDENCE_TIMEOUT
                    while not restored and time.time() < end:
                        time.sleep(1.0)
                        restored = RG.longctx_restore_lines(logs.text_since(mark))
                if nerr is not None:
                    why = f"the continued request failed: {nerr[:200]}"
                    ok = False
                elif nwhy is not None:
                    why = f"the continued turn: {nwhy}"
                    if diag is not None:
                        why += f" - {diag['classification']} (a miss stays a FAIL"
                        if diag.get("saved"):
                            why += f"; the first answer and history were saved to {diag['saved']}"
                        why += ")"
                    ok = False
                elif not restored:
                    why = ("the answer came back (finish=stop, the needle recalled) but the log carries no "
                           "restore line in the turn's window (the conversation's own mark to now, and the "
                           "short poll) - the conversation was re-read from 0, not restored "
                           "from the engine's saved-conversation folder (the RCA's failure lives in the "
                           "restore path)")
                    ok = False
                else:
                    why = (f"the needle recalled in {time.time() - t2:.0f} s; the log's restore lines: "
                           f"{restored[0][:120]}")
                    ok = True
                results.append(ok)
                print(f"{'PASS' if ok else 'FAIL'} restore/{name}: {why}", flush=True)
        # ---- pair: two long conversations (>= --pair-tokens) grown and answered at once, one thread each
        t1 = time.time()

        def pair_one(tag: int) -> tuple:
            # live retry only: the pair runs two threads at once, so a fresh-server restart here
            # would take the other conversation's server away with it
            ok, _hist, why, _expected, _mark = grow_and_check(a.port, model, tag, goal_pair, a, logs)
            return ok, why

        with ThreadPoolExecutor(max_workers=2) as pool:
            pair_results = list(pool.map(pair_one, (2, 3)))
        ok = all(r for r, _ in pair_results)
        results.append(ok)
        print(f"{'PASS' if ok else 'FAIL'} pair: two ~{goal_pair}-token conversations at once "
              f"({time.time() - t1:.0f} s): " + "; ".join(why for _, why in pair_results), flush=True)
        # ---- the refusals: the engine log and the server's output over the whole run (a refusal the server
        # retried and answered is still a refusal - the 12-07 rule: a refusal while a cache can yield is a bug)
        refusals = RG.longctx_refusal_lines(logs.text())
        if refusals:
            results.append(False)
            print(f"FAIL refusals: the engine log and the server's output carry {len(refusals)} refusal "
                  f"line(s) over the whole run:", flush=True)
            for ln in refusals[:5]:
                print(f"  {ln[:200]}", flush=True)
        else:
            results.append(True)
            print('PASS refusals: no EngineOutOfVram / EngineOutOfRam / "no free memory" / "could not hold" '
                  "/ slot-budget / BADM-ram-solo / DS4-GLM elastic line over the whole run", flush=True)
    except Exception as e:   # noqa: BLE001 - the run's own failure is the step's verdict
        results.append(False)
        print(f"FAIL run: {type(e).__name__}: {e}")
    finally:
        stop()
        out_f.close()
        keeper.cleanup()
    print(f"long-ctx [{family}]: {'PASS' if results and all(results) else 'FAIL'} "
          f"({sum(1 for r in results if r)}/{len(results)}; logs in {keeper.where()})")
    return 0 if results and all(results) else 1


if __name__ == "__main__":
    sys.exit(GW.run_main(main))   # (the run's work folder removed on every exit path; --keep-work keeps it)