# REPORT-gate-tool-fixes-1311 - the three v1.3.11-rc2 gate failures that were the gate's, not the rc's

Base: int-1311e (v1.3.11-rc3, c4ab8f5ee2).  Plan: PLAN-gate-tool-fixes-1311.md, carried out step by step;
one commit per numbered plan item (bb1f9b0d1e item 1, d8a5909585 item 2, c6ac5743ad item 3) plus this
report's commit.  No GPU was touched: no CUDA/HIP test binary, no engine, no nvidia-smi - the plan names no
card time and none was spent.  All test runs CPU-only, the plan's modules, one at a time.

## What changed

### Item 1 - the step temp dirs do not survive the gate (the 12-17 63 GB / 25 GB of leftover session saves)

The 12-17 aborted rc1 gates left 63 GB (mangonel tmpfs) and 25 GB (mortar tmpfs) of session saves in
/tmp/qwen4-*/ and /tmp/longctx-*/; the rc2 gates' session folder cap then fell to ~0 and restart-saves /
long-ctx failed.  Three parts, as the plan names them:

- **The step tools clean up after themselves.**  New `tools/qwen4/workdir.py` (`WorkFolder`): the four step
  tools - `served_smoke.py`, `vision_smoke.py` (the restart-saves step), `long_answer_check.py`,
  `long_ctx_check.py` - now take `--out DIR`, and their own temp work dir (a `tempfile.mkdtemp` under /tmp)
  is removed on exit, on SIGINT/SIGTERM (a signal handler runs the same cleanup and exits 128+signum) and
  on an exception (the `finally` blocks): the run's logs (`server.log`, `server.out`) are copied to
  `--out/<folder name>/` first, the session saves are deleted with the folder.  A `--work` folder the caller
  named is never removed; a tool's own folder without `--out` is kept with a NOTE (a manual run keeps its
  logs - the gate's steps always carry `--out`).  The dry-run and the config-error early returns clean up
  too.
- **The gate scans /tmp before its first model step** (the generated `gate_tmp_leftovers` block, the first
  model step's prod-clear, after the claim and the restore trap): the `/tmp/qwen4-*` and `/tmp/longctx-*`
  dirs of a previous gate that carry a `sessions/` folder and that no process holds open (checked through
  `/proc/*/cwd` and `/proc/*/fd/*` readlinks) are listed and their `sessions/` removed - the logs kept -
  saying so; a dir in use is left alone with a NOTE.  The pure half (`leftover_session_dirs`,
  `clean_leftovers`) is pinned against a fake /tmp.
- **The session folder's room is checked before anything loads**: before each saving model step
  (`STEP_SAVE_MIB`: served-smoke 512, restart-saves 1024, long-answer 512, long-ctx 4096 MiB - conservative
  planning figures, the long-ctx step's grown 200K-token conversations with their checkpoints), the
  filesystem of the step's session folder (`${TMPDIR:-/tmp}`) must hold the step's largest save plus the
  engine's keep-free reserve (`SAGUARO_SESSION_KEEP_FREE_GB`, 16 GB by default - the engine's own
  `kDirKeepFree` floor) - FAIL with the numbers (free KiB, need KiB) if not.  The arithmetic
  (`room_for_saves`) is pinned.  The scan runs before the check (it frees the room the check reads).

The gate's own out dir: new `--out` option (host path, default `<beta>/scratch/gate-out`); the four step
scripts define `GATE_OUT` and pass `--out "$GATE_OUT"` (the win host's steps too - PowerShell `$GATE_OUT`,
made with `New-Item`; its model steps SKIP while nvidia-smi does not answer).

### Item 2 - unloading production beside the host's agents (12-17 mangonel: 15 MiB free, monitor FAIL)

The hold file alone stopped no one: the agents' retried requests reloaded the model through llama-swap 2 min
after the unload.

- **`release_gate.agent_stop_pids(ps_text, host)`** (pure, pinned against fake `ps -eo pid=,args=` output):
  the opencode run processes whose `-m` names the host's provider - the provider ids name their host
  (`-m mangonel-...`, `-m=mortar-...`, matched case-insensitively); the gate's own ssh/ps/python processes
  never match.
- **mangonel**: after `touch /tmp/mangonel.hold`, the generated `gate_stop_agents` stops those pids
  (SIGTERM, the install's own python runs the selection through `release_gate.agent_stop_pids` - the house
  idiom, the soak step's scripts import release_gate the same way) and waits until none remain (up to 2
  min); still running: FAIL naming them - never an unload beside them (their retried requests would reload
  the model).  THEN the unload.  The supervisor resumes them in their sessions afterwards.
- **mortar**: same, with `/tmp/mortar.hold` (set it, stop mortar's agents, remove it after - the trap's
  `gate_restore` now `rm -f /tmp/mortar.hold` too; the old "the plan names no hold for mortar" comment in
  the tests is updated).  Paul's script carries no local hold (his agents run on mangonel, held by
  `/tmp/paul.hold` there - unchanged).
- **The VRAM fail-fast says WHO loaded the cards**: the nvidia-smi branch now resolves the compute apps'
  pids to their user and command line (`ps -o pid=,user=,args=`, a gone pid named as such); the rocm-smi
  branch keeps `--showpidgpus`' pid+process-name lines (its output format is not parsed further here).

### Item 3 - the over-allocated config runs the long-ctx step with a derived VALID config (Ken 12-17)

Paul's 2 x 512K on one P40 is the case to test.  When the engine's load-time context check warned
(generate.cpp's own words, read from the install's own engine log - the monitor step loads the model with
the install's config before this step), the long-ctx step now runs a derived config:

- `overalloc_advice(text)` - the warning's figures, last line wins: `total` ("it holds N or less for all of
  them together", the RAM check's warning), `card` ("the guaranteed context is N", the per-card warning's
  and the load line's alike), `lower_to` ("lower --max-context to N").
- `derive_overalloc(args, parallel, advice)` - `--max-context` reduced to what the box backs per
  conversation: the box's whole-conversations figure split over the configured parallel, capped by the
  card's guaranteed context and the engine's own advice (both per-conversation figures, taken at the
  engine's word); `parallel` unchanged (the split already counts the conversations at once, and the
  engine's own advice only lowers `--max-context`).  None when there is nothing to derive (no warning, no
  `--max-context`, or the configured context already fits).
- `derive_longctx_config(cfg_path, log_path, out_path)` - writes the derived file (the same config, only
  `--max-context` reduced) into the gate's out dir (`$GATE_OUT/longctx-derived.json`) and returns its path;
  None otherwise (the step then runs the given config and, if the box truly cannot hold it, the step's own
  refusals fail it - the gate's point).
- The long-ctx step's script: `LONGCTX_CFG="$CFG"`, the derivation through the install's python (heredoc,
  `sys.path` the install's `tools/`), and on a derivation: "the config $CFG is over-allocated for this box
  (the engine's load-time context check warns): the long-ctx step runs the derived config $DERIVED ..." -
  the gate log names both configs - and `long_ctx_check.py --config "$LONGCTX_CFG"`.  An unreadable or
  warning-free log derives nothing (the step proceeds with the given config).  The win host's long-ctx step
  is unchanged (SKIPs without a card; the derivation is Linux-only for now).

## Files

- `tools/release_gate.py` - the three items' gate side: the constants and pure functions
  (`LEFTOVER_PREFIXES`, `KEEP_FREE_GB`, `STEP_SAVE_MIB`, `leftover_session_dirs`, `clean_leftovers`,
  `room_for_saves`, `agent_stop_pids`, `OVERALLOC_*_RE`, `overalloc_advice`, `_flag_value`,
  `derive_overalloc`, `derive_longctx_config`), the generated blocks (`_tmp_leftover_block`,
  `_save_room_block`, `_out_block`, `_win_out`, the agent-stop in `_hold_block`, mortar's hold in
  `_restore_block`, the loader naming in `_vram_block`), the four step scripts' `--out "$GATE_OUT"`, the
  long-ctx step's derived-config block, the `--out` option, the docstrings.
- `tools/qwen4/workdir.py` (new) - `WorkFolder`, the step tools' work-folder cleanup.
- `tools/qwen4/served_smoke.py`, `tools/qwen4/vision_smoke.py`, `tools/qwen4/long_answer_check.py`,
  `tools/qwen4/long_ctx_check.py` - `--out`, the work folder through `WorkFolder` (cleanup in the finally,
  the signal handlers, the dry-run/config-error paths), the final lines name where the logs live.
- `tools/test_release_gate.py` - the new classes `AgentStop`, `DerivedConfig`, `TmpLeftovers`, `SaveRoom`,
  `OutDir`; the long-ctx assertion updated to `--config "$LONGCTX_CFG"`; the mortar comment updated.
- `tools/test_qwen4_workdir.py` (new) - the work folder pinned: cleanup (logs copied, folder removed, a
  --work folder kept, idempotent, missing logs) and the signal path (a real SIGTERM/SIGINT through a child
  process: exit 143/130, the folder gone, the logs in --out).  Temp folders under the worktree's scratch/.
- `REPORT-gate-tool-fixes-1311.md` (this file).

## Tests run and results (CPU only, the plan's modules, one at a time)

- `python -m unittest tools.test_release_gate -v` - **168 tests, OK** (the module's own `bash -n` syntax
  check of the generated scripts ran with it; TMPDIR=scratch so no temp file left the worktree).
- `python -m unittest tools.test_qwen4_workdir -v` - **7 tests, OK** (incl. the two real-signal children).
- `py_compile` + `--help` on the four step tools and `workdir.py` - all ok.
- `tools/release_gate.py <host> v1.3.11-rc3 --dry-run` for mangonel, mortar, paul, mac, win - all rc 0;
  the generated mangonel served-smoke and paul long-ctx scripts also `bash -n`-checked directly.
- End-to-end derivation on a fake Paul config + engine log (scratch/derive-e2e/): 524288 x parallel 2 with
  both warning lines derives `--max-context 350000` (700000 // 2, below the card's 400000), every other
  field untouched.

## GPU tests left to the manager (none run here; no card time was spent)

This plan adds no GPU test.  The fixes change what happens ON the hosts, so the next real gate runs verify
them - listed for the manager:

1. **mangonel rc gate**: the leftover scan clears /tmp before served-smoke (the 12-17 leftovers gone);
   `gate_stop_agents` stops the supervisor's mangonel agents after the hold and before the unload (their
   provider ids must really contain "mangonel" - see open question 1); the tmpfs room check passes; the
   monitor step's server starts with the cards clear.
2. **mortar rc gate**: `/tmp/mortar.hold` set, mortar's agents stopped, the hold removed by the trap after
   each model step; the service stopped/started as before.
3. **Paul's box rc gate with the over-allocated config (2 x 512K)**: the long-ctx step names both configs
   and runs the derived one; the derived `--max-context` is what the box backs (compare the engine's own
   "lower --max-context to N" line in the install's log); the conversation grows, restores and pairs at
   the derived context.
4. Any host: interrupt a step mid-run (SIGINT/SIGTERM) - no /tmp/qwen4-*/ or /tmp/longctx-*/ session saves
   survive, the logs are in `<beta>/scratch/gate-out/`.

## Open questions

1. **The provider ids are assumed to name their host.**  `agent_stop_pids` matches an opencode run whose
   `-m` value contains the host name (mangonel/mortar, case-insensitive); the tree carries no fact about
   the supervisor's provider ids.  If mangonel's/mortar's agents run with provider ids that do not contain
   the host name, the selection finds nobody and the 12-17 race is open again - the manager should check
   one real agent's command line (`ps -eo pid,args | grep opencode`) on each host and, if needed, widen
   the match (the constant lives in one function).
2. **`STEP_SAVE_MIB` are planning figures, not measurements.**  The largest single session save per step
   is not measurable from the tree (the session files hold the conversation's tokens in 32-bit form plus
   checkpoints; the 63 GB incident was accumulated saves, not one save).  The figures are generous
   (long-ctx 4 GiB); the check's purpose is the ~0-free tmpfs case, which any figure catches.
3. **The derivation keeps `parallel` and reduces only `--max-context`.**  The plan says "--max-context /
   --parallel reduced to what the box backs"; the engine's own warning advice only lowers `--max-context`,
   and the box's whole-conversations figure is split over the configured parallel, so the reduction rides
   `--max-context`.  If a case arises where the parallel itself must drop (the box cannot back even one
   conversation at the configured parallel), that is a new rule.
4. **The derivation reads the install's engine log.**  It relies on the monitor step (before long-ctx in
   the order) having loaded the model with the same config, so the warning is in that log.  If the install's
   server was already up on a different config, no warning is read and the step runs the given config (and
   fails on refusals if the box cannot hold it - the gate's point, but without the derivation).
5. **The generated scripts import `release_gate` from the beta install** (`agent_stop_pids`,
   `derive_longctx_config`) - the house idiom (the soak step's scripts do the same; the install is a
   checkout of this tree).  A ref older than this fix has neither function; the gate only runs refs of this
   tree, so this is consistent with the soak step's coupling, but it is a coupling.
6. **mortar's "who loaded them"** is rocm-smi `--showpidgpus`' pid + process name lines, not the
   nvidia-smi branch's user + command line resolution (its output format is not parsed here).
7. **No CHANGELOG bullet** - the plan does not name one and VERSION is already 1.3.11-rc3 (a released
   prerelease); the next rc's section should carry the three fixes' bullets.
8. **The plan's last line says "REPORT-gate-tool-fixes-1311.md untracked"; the run's instructions say to
   commit it.**  Committed, by named path force-added past the shared info/exclude (the house pattern the
   int-1311d/e reports took); the deviation is disclosed here.
9. **Process note:** one compound command carried a `cd scratch/derive-e2e` (inside the worktree; the
   command failed harmlessly on its own path mistake and the follow-ups ran with the workdir parameter);
   no path outside the worktree was read, listed or written, no GPU command was run, no sub-agent was
   started, no question was asked.

## Commits

- `bb1f9b0d1e` - item 1: the step temp dirs do not survive the gate (workdir cleanup + --out, the leftover
  scan, the session-folder room check).
- `d8a5909585` - item 2: the agents are stopped after the holds and waited for before the unload
  (mangonel + mortar), the VRAM fail-fast names the loader.
- `c6ac5743ad` - item 3: the over-allocated config runs the long-ctx step with a derived VALID config.
- (this report's commit follows.)