# bench/card-1310 - the 1.3.10 card batch

The card batch for the 1.3.10 ports: **one engine build of the beta install**, every port's env switch A/B'd
on it, the plan's arms measured in each load, and **one results table per host plus a keep/drop line per
port** out.  Written to `PLAN-card-prep-1310.md`; the run's record is `REPORT-card-prep-1310.md`.  It is the
card-138 batch carried to the 1.3.10 ports: the runner, the protocol and the four-figure grade are unchanged
(`bench/card-138/` is kept as it is), and what changes is the **table** - the nine rows below - plus the four
new arm kinds those rows need (the cross load and the tool / functional / config-ab / not-runnable grades).

    ./bench/card-1310/run_batch.py --host mangonel --config CFG.json --dry-run   # the plan, nothing run
    ./bench/card-1310/ports.py --host mortar --schedule                           # the loads, and why
    ./bench/card-1310/table.py --host mangonel --demo                             # the output's shape

Nothing here touches a GPU.  The scripts are the manager's card-box tools; the worktree run that wrote them
built nothing, started no server and ran no engine (the plan's own clause, and the box's rule).  No CUDA/HIP
test binary, no engine, no `nvidia-smi` load: the cards serve other work, and every GPU test is left to the
manager (the list at the bottom).

## The six files

| file | what it is |
| --- | --- |
| `ports.py` | **the table**: the ports, their switches, the hosts, and the load schedule.  Data only (plus the planner that reads it).  A row is added by appending a dict to `PORTS` |
| `arms.py` | the arms: what each load measures, how the prompts are built, what a figure is (unchanged from card-138) |
| `table.py` | the output: the per-host table and the keep/drop rule, now with the four 1.3.10 mode verdicts |
| `run_batch.py` | the runner: the protocol (run, step by step), the guards, the loads, the figures, the table (unchanged from card-138) |
| `test_card1310.py` | the unit tests: the card-138 module's 36 checks plus 8 for the new arm kinds (CPU only; `python3 bench/card-1310/test_card1310.py -v`) |
| `README.md` | this file |

## The nine rows, and where each came from

The batch's ports are the 1.3.10 integration's, read from the two integrations' own owed lists - both read
from the git history, inside the worktree (the plan names both commits):

* **`REPORT-int-1310a.md`** (commit `58e98cd1a9`), section "The card list owed":
  `q8-onecopy` (item 1), `sfx-skip` (item 2), `grid-pad` (item 3), `cache-root-run` (item 4),
  `ckpt-live-reuse` (item 5);
* **`REPORT-int-1310b.md`** (commit `bfb82aab27`), section "The combined card test list owed":
  `ernie-bench` (item 1), `arena-prefault` / faster-cold-load (item 3), `cache-clear-api` (item 4);
* the **Engram-table speed arm**: its branch REPORT is in the git history
  (`saguaro/q1-engram-table-bf16:REPORT-engram-table-bf16.md`) and its checker is in the tree
  (`tools/qwen4/engram_check.py`).  The plan's external folder (`plans/later/engram-table-bf16`) is OUTSIDE
  this worktree and was **not** read (the run's boundary), so the row is built from those two in-repo sources.

| row | switch | hosts | the arm kind | the bar, in one line |
| --- | --- | --- | --- | --- |
| `q8-onecopy` | `SAGUARO_Q8_ONE_COPY` | mortar | speed + a **negative** cross arm | byte-equal; arm B's log "Q8 one-copy: 50 of 50 ... 510.0 MiB of VRAM freed"; the negative arm (`SAGUARO_DENSE_MMQ=1` too) logs "asked for but no matrix took it" |
| `sfx-skip` | `SAGUARO_SFX_SKIP` | mangonel, mortar | **2x2 cross** with `SAGUARO_MTP_DRAFT_PASSES` | greedy tokens byte-identical across all four arms; the skip-rate line healthy on both switch-on arms |
| `grid-pad` | `SAGUARO_GRID_PAD` | mortar | **2x2 cross** with `SAGUARO_MTP_DRAFT_PASSES` | byte-identical arm for arm; prefill flat, decode up; **default moves on only if exact AND faster** |
| `cache-root-run` | `SAGUARO_CACHE_ROOT_RUN` | mangonel, mortar | speed (default-on vs `=0`) | identical greedy answers; the re-read tokens (BRA/RDONE) lower on the default-on arm |
| `ckpt-live-reuse` | `SAGUARO_CKPT_LIVE_REUSE` | mangonel | **tool** arm (separate long) | arm B's turn-save lines grow "already in its file"; the manager runs `tools/qwen4/ckpt_reuse_bench.py` |
| `ernie-bench` | - | (none) | **not runnable** | no ERNIE model on our hosts; the reporter of issue #9 is asked instead |
| `arena-prefault` | `SAGUARO_ARENA_PREFAULT` | mortar | speed (cold-start figure) | server-ready equal or better; greedy 8/8 identical; the `=1` arm's arena note carries the prefault line |
| `cache-clear-api` | `SAGUARO_CACHE_CLEAR_API` | mangonel | **functional** | off -> 501 naming the switch; on -> 200 + the clear behaves; the third turn continues |
| `engram-table` | - (`--ple-gguf`) | mangonel | **config A/B** (three arms) | speed only: IQ4_NL vs Q8_0 vs BF16 |

A row is added by appending a dict to `PORTS` in `ports.py`; the planner, the runner and the table all read
it from there.  Each row carries its switch, its on/off values, where the switch is read, the hosts it is
graded on, whether it claims byte-equal answers, the env that must stand on both arms, whether it may share a
load, the parity/ctest gate its own report names, and the note - plus, for the 1.3.10 rows, the new fields
below.

## The new arm kinds (what a 1.3.10 row may carry that a card-138 row did not)

* **`cross`** - a port crossed with a partner switch.  The planner emits the partner-alone (`pon/<port>`) and
  the both-on (`cross/<port>`) arms alongside the baseline and `on/<port>`, so the 2x2 cross's four arms are
  all scheduled.  `sfx-skip` and `grid-pad` cross with `SAGUARO_MTP_DRAFT_PASSES` (a true 2x2: `partner_arm`
  true); `q8-onecopy`'s cross is its **negative** arm (`SAGUARO_DENSE_MMQ=1` with `SAGUARO_Q8_ONE_COPY=1`,
  `partner_arm` false - the cross load IS the negative arm).  Two crosses that share one partner-alone server
  state (sfx-skip's and grid-pad's `(0,1)` arm on mortar) collapse into one load carrying both ports.
* **`mode`** - the kind of grading, and so the verdict the table gives:
  * `None` (the default) - the standard switch A/B: the baseline is the off arm, an `on/<port>` load is the on
    arm, the grade reads the four figures (decode, the 8K/32K reads, the resumed TTFT);
  * `"tool"` - an external tool measures it (`ckpt-live-reuse`), not the batch's arms; no standard load, the
    row is a planned arm the manager runs (`separate_long` marks it as yielding to the timing loads);
  * `"functional"` - a functional check, not a speed arm (`cache-clear-api`); no standard load;
  * `"config_ab"` - a multi-arm run-config A/B (`engram-table`: three `--ple-gguf` arms); a config load, the
    arms are the manager's;
  * `"not_runnable"` - cannot run on our hosts (`ernie-bench`); no load, the table says `NOT-RUNNABLE` and the
    row names who is asked instead.
* **`figure_note`** - what the row's figure is when it is not one of the batch's standard arms (the manager
  measures it on the card; the row names it so the schedule and the report carry it).

The verdict words the new modes add (`table.py`): `TOOL-ARM`, `FUNCTIONAL`, `CONFIG-AB`, `NOT-RUNNABLE` -
alongside the card-138 `KEEP` / `KEEP-WIN` / `KEEP-NEUTRAL` / `KEEP-SLOWER` / `DROP-DIFFERS` / `NEEDS-KL` /
`NO-SWITCH` / `NOT-MEASURED` / `FAIL-LOAD`.  A crossed port (`mode` None + a `cross` field) grades by the
standard rule: its baseline-vs-on arm is the A/B, and the `pon/` and `cross/` arms' byte-equal compare is the
manager's multi-arm gate the row's note names.

## The hosts, and the protocol each one's own records state

**The batch RUNS the protocol, it does not only print it** (`--dry-run` shows each step in order; a real run
takes them, re-checks production before EVERY load, and restores at the end and on any failure).  The three
boxes and their protocols are unchanged from card-138 (`docs/RELEASE-CHECKS.md`, `tools/card_tests/`):

| host | what it is | the 1.3.10 ports it grades |
| --- | --- | --- |
| **mangonel** | 4x Tesla T4 (sm_75), CUDA, clock-locked | `sfx-skip`, `cache-root-run`, `ckpt-live-reuse` (tool), `cache-clear-api` (functional), `engram-table` (config A/B) |
| **mortar** | RX 9070 XT (gfx1201), HIP, on 8091+ | `q8-onecopy` (+ its negative arm), `sfx-skip`, `grid-pad`, `cache-root-run`, `arena-prefault` (the serial-lock / UMA host) |
| **Paul's P40** | Tesla P40 (sm_61), CUDA 12.x - GPU 1 only | **NOTHING** - the 1.3.10 owed lists name no port for this box.  Its card-138 role was issues #14/#15 (1.3.8 ports, graded in 1.3.9).  Its 1.3.10 schedule is the empty baseline: **skip it for this batch** |

`arena-prefault` is on **mortar only**, chosen from the code's conditions: the switch is a no-op where
`cudaHostRegister` succeeds, and mangonel's T4 and p40's P40 are discrete CUDA GPUs whose registration
succeeds (`pinned.cu:564`); mortar's RX 9070 XT is the host whose expert arena takes the serial-lock path -
the UMA/working-set lock (`pinned.cu:535-551`) or the sliced/refused-registration fallback - so prefault fires
there.  The owed REPORT names two arm shapes (sliced tail `SAGUARO_ARENA_PIN_GIB=4`, whole-arena UMA lock
`SAGUARO_ARENA_PIN_GIB=none`); the latter is mortar's UMA lock path.

The batch never uses production's port, never writes into an install (`--out` inside one is refused), and
only ever **reads** the run config: the test copy's log, session folder and learned-state files all move
under `--out` (`tools/card_tests/cardrun.py`).

## A load, and why the schedule looks like this

**A load is one server start = one engine load, and one load carries one environment** (no env switch in this
tree can be changed inside a running server or engine process - `serve/server.py`'s `apply_server_env` writes
`os.environ` once, before the server starts).  So:

* the **baseline** load writes every in-scope switch's **off** value (and every cross partner's off value)
  explicitly and carries the host's companions; every switch port's off arm and every no-switch port's single
  measurement ride it;
* an **on/<port>** load is the baseline plus that port's switch on;
* a **pon/<port>** load (a crossed port's partner alone) and a **cross/<port>** load (both on) are the
  crossed port's other arms;
* a **config/<port>** load is the baseline with the port's run-config keys / engine flags (`engram-table`'s
  `--ple-gguf`) - a config is read at start, so it cannot share a load;
* a **tool / functional / not-runnable** port carries **no** standard load: it is a planned row the manager
  runs its own way, and `ports.py --schedule` lists it as planned so the schedule still says it is owed.

`--pack N` (unchanged from card-138) switches several independent ports together in one load; `--pack 1` (the
default) keeps every A/B clean.

## The arms

The arms are unchanged from card-138 (`arms.py`): `read8k`, `read32k`, `decode512`, `chats2`, `resumed`, and
the exactness gate (the greedy answers' shas compared across a port's off and on arms).  Every request is
greedy (`temperature 0`); the prompts are cut from this tree's own docs with a fixed seed; the token count is
measured through the server's `/tokenize` at run time.  A port that claims byte-equal answers is gated by the
greedy compare; a port that does not gets the agreement report plus the KL gate's commands.  The rows whose
figure is not one of these arms (`cache-root-run`'s re-read tokens, `arena-prefault`'s cold-start timing,
`engram-table`'s three-arm speed, `ckpt-live-reuse`'s tool figures, `cache-clear-api`'s functional witness)
carry a `figure_note` / `gate` naming what the manager measures on the card.

## The keep/drop rule

Unchanged from card-138: the grade reads **all four figures** - the decode, the 8K/32K reads and the resumed
TTFT.  `KEEP` (byte-equal and at least `--band` percent faster on decode), `KEEP-WIN` (exact, decode flat, a
read wins by at least `max(3 %, band)`), `KEEP-NEUTRAL`, `KEEP-SLOWER` (the DROP candidate - a loss on ANY
figure), `DROP-DIFFERS`, `NEEDS-KL`, `NO-SWITCH`, `FAIL-LOAD` - plus the four 1.3.10 mode words above.

## Running it

On the card box, inside the box's protocol (`--dry-run` prints every step, and a real run takes them):

    # mangonel - clock-locked; the production key names the protocol's unload call
    SAGUARO_TEST_EXE=/opt/llm/saguaro-beta/build-cuda/saguaro-qfn \
      ./bench/card-1310/run_batch.py --host mangonel --config /opt/llm/saguaro-beta/saguaro-qwen4-*.json \
      --api-key-file ~/.config/llama-swap-claude-key

    # mortar - the HIP ports, on 8091+; :8080's key when its listing needs one
    ./bench/card-1310/run_batch.py --host mortar --config CFG.json --port 8091 \
      --api-key-file <the production key file>

    # Paul's P40 - NO 1.3.10 ports: skip it for this batch (the schedule is the empty baseline)

The defaults are card-138's: `--python` is the install's `.venv/bin/python`, `--exe` defaults to the config's
own exe, the run config is only ever read, and `--out` defaults to `scratch/card-1310-<host>`.

`--dry-run` on any of them runs nothing: no card, no server, no engine, no `/tmp`, no clock command - it
prints the protocol step by step, the schedule, the estimate, the planned table and the KL commands.

**Time.** The estimate is printed before anything runs: the model load (**assumed** ~3 min - the dominant
term) plus the arms (~120 s, from `docs/BENCHMARKS.md`'s own rows for these cards).  That lands a load at
about five minutes, and a load or an arm past it is marked `OVER BUDGET` rather than hidden.  `--arms` scopes
a load when a box's real load runs longer than the assumption.

## The tests

`test_card1310.py` is the card-138 test module (36 checks - the grading and the protocol decisions the 12-13
runs proved wrong) carried over, plus 8 checks for the new arm kinds, CPU only - no server, no card, no GPU,
every temp file under the worktree's `scratch/`, every I/O the decisions touch stubbed or pointed at
`scratch/`:

    python3 bench/card-1310/test_card1310.py -v

* **the grading** (`table.py`): the four graded figures, the KEEP-WIN case, the win threshold, a loss on ANY
  figure as the DROP candidate, the FAIL-LOAD word, the keep/drop lines;
* **the protocol decisions** (`run_batch.py`): the nvidia-smi compute-app parse, the quiet log's age, the
  production process's choice, the keyed requests, the mangonel off-then-restore sequence, the FAIL-LOAD
  record, the `--python` / `--exe` defaults, the dry run's step-by-step protocol print on all three hosts;
* **the 1.3.10 arm kinds** (`Arm1310Test`): the cross load kind (the baseline / on / pon / cross arms, the
  negative arm, the collapse of two crosses that share one partner-alone state), the four mode verdicts and
  their keep/drop lines, the planned modes carrying no standard load, and the 1.3.10 table's own shape (the
  nine rows, their modes, the hosts each is owed on).

## What is left to the manager (the GPU list)

Everything in this folder is CPU-side and was run that way.  On a card - and **ahead of all of them, the
engine builds**: the merged `generate.cpp` (SAGUARO_SFX_SKIP + SAGUARO_CACHE_ROOT_RUN wiring) and the two
`.cu` edits (native_mmvq.cu, native_bf16.cu) and `pinned.cu` have never been compiled by anyone, so the first
full CUDA (sm_75, CUDA 12.x sm_61) and HIP (gfx1201) builds head the list.  Then, per row:

1. the two batches above (mangonel, mortar) inside each box's protocol; **p40 has no 1.3.10 ports - skip it**;
2. `q8-onecopy`: the first HIP build of the branch's native_mmvq.cu/native_dense.cpp (must print QFN HIP BUILD
   OK), then the arm A/B + the negative arm's log lines; `q8_one_copy_rule_test` (29 checks);
3. `sfx-skip` / `grid-pad`: the four-arm byte-equal compares + their named ctest gates (suffix_drafter_test,
   window_plan_test, mtp_pass_rows_test; grid_pad_test, check_hip_compat);
4. `cache-root-run`: the two-fresh-chats shape + the BRA/RDONE re-read figures; root_boundary_test,
   conv_cache_test;
5. `ckpt-live-reuse`: settle the review's MEDIUM-1 (the capture must carry a true stdout+stderr engine log),
   then the 2-arm A/B via `tools/qwen4/ckpt_reuse_bench.py` (a separate long arm);
6. `cache-clear-api`: the real-engine witness (off -> 501, on -> 200 + the clear behaves, the third turn
   continues, mid-answer clear -> in_flight);
7. `arena-prefault`: the cold-start A/B on mortar's serial-lock shape + the shared-arena exclusion + the
   feature-off no-op check; memory_test's prefault cases;
8. `engram-table`: the route-A download (the pinned Q8_0 + BF16 companions), the three-arm speed A/B, and
   `ple_reader_selftest` / `ple_reader_test --gguf` (GPU-configured);
9. `ernie-bench`: NOT RUNNABLE here - the reporter of issue #9 is asked to run the five shapes instead;
10. the nine ctest parity gates named per row in card-138's list that still stand, the KL gate for any port
    that does not claim exact, and the three engine builds (CUDA sm_75, CUDA 12.x sm_61, HIP gfx1201).

## Disclosed

* The plan says the engram-table row's "files and PLAN are at
  `/data/llm/logs/opencode-dev/plans/later/engram-table-bf16/` (copy what you need into the worktree)".  That
  path is OUTSIDE this worktree, and this run's boundary refuses it, so it was **not** read.  The row is
  built from what IS in the worktree: the branch's REPORT (`git show
  saguaro/q1-engram-table-bf16:REPORT-engram-table-bf16.md`, which carries the full A/B design - the three
  arms, the pinned companions, the RAM rule, the load line) and the in-tree checker
  (`tools/qwen4/engram_check.py`).  The manager who can read the external folder can diff it against this row.
* The runner, protocol, arms and the four-figure grade are card-138's, unchanged; the only logic additions are
  the cross load kind (`ports.py`'s planner) and the four mode verdicts (`table.py`), both tested.  The
  cosmetic self-name (the claim label, the lock file, the `--out` default, the printed header) reads
  `card-1310` so the batch is self-consistent; `bench/card-138/` is untouched.
* `p40` grades no 1.3.10 port; its schedule is the empty baseline.  The REPORT says to skip it.