# bench/card-138 - the 1.3.8 card batch

The card batch for the 1.3.8 ports: **one engine build of the beta install**, every port's env switch A/B'd
on it, the plan's arms measured in each load, and **one results table per host plus a keep/drop line per
port** out.  Written to `PLAN-card-prep-138.md`; the run's record is `REPORT-card-prep-138.md`.  The three
gaps the 12-13 card runs found (the protocol printed but not run, one failed load killing the batch, the
decode-only grade) are fixed per `PLAN-card-runner-fixes.md`; the record is `REPORT-card-runner-fixes.md`.

    ./bench/card-138/run_batch.py --host mangonel --config CFG.json --dry-run   # the plan, nothing run
    ./bench/card-138/ports.py --host p40 --schedule                             # the loads, and why
    ./bench/card-138/table.py --host p40 --demo                                 # the output's shape

Nothing here touches a GPU.  The scripts are the manager's card-box tools; the worktree run that wrote them
built nothing, started no server and ran no engine (the plan's own clause, and the box's rule).

## The five files

| file | what it is |
| --- | --- |
| `ports.py` | **the table**: the ports, their switches, the hosts, and the load schedule.  Data only.  int-138c appends rows here and nothing else changes |
| `arms.py` | the arms: what each load measures, how the prompts are built, what a figure is |
| `table.py` | the output: the per-host table and the keep/drop rule |
| `run_batch.py` | the runner: the protocol (run, step by step), the guards, the loads, the figures, the table |
| `test_card138.py` | the unit tests for the grading and the protocol decisions (CPU only; `python3 bench/card-138/test_card138.py -v`) |

## The ports, and where each row came from

The batch's ports are the 1.3.8 integration's, read from the integrations' own records:

* **int-138a** (`SWITCH-TABLE.md` on that branch): `SAGUARO_MTP_DRAFT_PASSES`, `SAGUARO_LOOP_GUARD_HESITATION`,
  the `mtp_q4` / `spec_min_p` **run-config keys** (not env), and the DFlash2 ring audit that has no code;
* **int-138b** (`REPORT-int-138b.md` section 3, "The switch table (for the manager's card batch)"): the eleven
  merges - `ple-reopen-hang`, `sampler-nan-temp`, `logit-bias-key`, `lane-mgpu-race`, `iq1s-shiftmask`,
  `schema-refs`, `convcache-publish`, `save-pingpong`, `session-ladder`, `q8v70-turing`, `zerocopy-combine`;
* **int-138c** (already on that branch): `SAGUARO_SM61_Q8IL` (issue #15's one-copy decline) and
  `SAGUARO_DENSE_F32` (issue #14's Qwen4 dense shapes) - the two ports Paul's P40 exists to grade;
* the **Engram-table speed arm**, a placeholder: the plan names `plans/later/engram-table-bf16`, which this
  tree does not carry (there is no `plans/` folder), so the arm is listed, planned and printed and **never
  measured** - its row says `PLACEHOLDER`.

A row is added by appending a dict to `PORTS` in `ports.py`; the planner, the runner and the table all read
it from there.  Each row carries its switch, its on/off values, where the switch is read, the hosts it is
graded on, whether it claims byte-equal answers, the env that must stand on both arms, whether it may share a
load, the parity/ctest gate its own report names, and the note.

## The hosts, and the protocol each one's own records state

**The batch RUNS the protocol, it does not only print it** (the plan's gap 1: the 12-13 runs found it
printed the protocol and never ran it - on mangonel production stayed loaded and the test load failed for
room).  `--dry-run` shows each step in order; a real run takes them, re-checks production before EVERY
load, and restores at the end and on any failure:

| host | what it is | the protocol (run, step by step) |
| --- | --- | --- |
| **mangonel** | 4x Tesla T4 (sm_75), CUDA | claim in `/tmp/gpu-status`; `touch /tmp/mangonel.hold` (the agents held); **POST `/api/models/unload/<model>`** through llama-swap with the key from `--api-key-file` (read into a variable, never printed; llama-swap itself stays up); **wait until no `saguaro-qfn` compute app is on any card** (`nvidia-smi`, up to 120 s; a box whose `nvidia-smi` does not answer stops the batch); re-checked before EVERY load; **clock-locked** - `sudo -n llm-gpu-clocks lock`, unlocked at the end; the batch's own port; **restore**: `rm /tmp/mangonel.hold` + one keyed request (llama-swap reloads on demand) |
| **mortar** | RX 9070 XT (gfx1201), HIP | claim; **:8080's own listing read - ONLY if a model is loaded**, POST `/models/unload` with the production key (the service stays up and reloads on the next request, so nothing is owed at the end); re-checked before EVERY load; the batch on **8091 and up** (the plan's clause) |
| **Paul's P40** | Tesla P40 (sm_61), CUDA 12.x - **GPU 1 only, never GPU 0** | claim in Paul's `/tmp/gpu-status`; **SIGTERM only the `llm`-owned `serve/server.py`** production Qwen4 process (the production config's name in its command line; the beta install, this batch's out folder and port excluded), **once its own log shows no request for 5 min** (up to 10 min, then the batch stops - an answer is never cut); **llama-swap's unload API is never used and GPU 0 is never touched**; re-checked before EVERY load (llama-swap may reload for an in-flight request); issues **#14** and **#15** are the two ports this box grades |

The batch never uses production's port, never writes into an install (`--out` inside one is refused), and
only ever **reads** the run config: the test copy's log, session folder and learned-state files all move
under `--out` (`tools/card_tests/cardrun.py`), and a copy that would still write into the install is refused
before it starts.

## A load, and why the schedule looks like this

**A load is one server start = one engine load, and one load carries one environment.**  No env switch in
this tree can be changed inside a running server or engine process: `serve/server.py`'s `apply_server_env`
(`serve/server.py:11069`) writes `os.environ` once, before the server starts, and the engine reads its
switches at start or at first dispatch.  So:

* the **baseline** load writes every in-scope switch's **off** value explicitly (the setup writes
  `SAGUARO_DENSE_F32` on, so an explicit off arm is owed) and carries the host's companions; every switch
  port's off arm and every no-switch port's single measurement ride it;
* an **on/<port>** load is the baseline plus that port's switch on;
* a **config/<port>** load is the baseline with the port's run-config keys / engine flags - a config is read
  at start, so it cannot share a load;
* a port whose companion env must stand on both arms (`zerocopy-combine` on mortar: `SAGUARO_FUSE_WAIT=0`)
  costs **no** extra load: its companion goes into every load of that host, which keeps every other port's
  A/B on that host valid too.

**"Several toggles per load" is `--pack`.**  With `--pack N` the ports the table marks `independent` are
switched together in one load - fewer loads, and each port's on-arm is then confounded with its chunk-mates,
which the row says.  `--pack 1` (the default) keeps every A/B clean: k switched ports cost k+1 loads instead
of 2k, because the baseline is shared.

## The arms

| arm | what it measures | the figure |
| --- | --- | --- |
| `read8k` | an ~8K-token prompt read, 8 tokens written | the read's tok/s (`prompt_per_second`) |
| `read32k` | a ~32K-token prompt read, 8 tokens written | the read's tok/s |
| `decode512` | a solo 512-token greedy answer | the decode's tok/s (`predicted_per_second`) |
| `chats2` | two chats at once (concurrent, different prompts) | the total tok/s and each chat's own |
| `resumed` | a resumed turn: turn 1, then the same conversation with a follow-up | the **TTFT** (the turn record's `first_token_ms`) and the reused tokens |
| *(exactness)* | not a request: the greedy answers' shas compared across a port's off and on arms | byte equal, or the first difference |

Every request is greedy (`temperature 0`) - the arms compare settings.  The prompts are cut from this tree's
own docs (`docs/*.md`, then `CHANGELOG.md`, the source `bench/hy4/make_prompts.py` uses) with a fixed seed,
so they are the same text on every run and every host; the token count is **measured** through the server's
own `/tokenize` at run time and the body rescaled once, so the figure the row carries is the count actually
sent.  Arms are run in a **rotated** order per rep (the plan's rotate-order clause), so a drift over a load
does not land on one arm every time.

A port that claims byte-equal answers is gated by the greedy compare; a port that does not gets the
**agreement** report (the common prefix and the first difference) plus the **KL gate's** `tools/qfn/kl.py`
commands, printed with the row and run by `--kl`.  The KL needs the lead's own prompt set and a card, so it
is the manager's gate: the batch's speed and agreement figures stand either way.

## The keep/drop rule

The grade reads **all four figures** - the decode, the 8K/32K reads and the resumed TTFT - not decode
alone (the plan's gap 3: Dense F32 on the P40, +7 % reads with decode flat, read neutral under the
decode-only rule):

| verdict | when |
| --- | --- |
| `FAIL-LOAD` | a load the port rides failed: the record says so and the batch went on with the next load (the plan's gap 2 - one failed load no longer aborts the batch) |
| `KEEP` | byte-equal answers **and** at least `--band` percent faster on decode - the house rule for a switch that may move its default ("default on only if exact AND faster") |
| `KEEP-WIN` | exact, decode **flat** (inside the band), and the 8K or the 32K read wins by at least 3 % (the threshold is `max(3 %, band)`: a win inside the noise band is noise) |
| `KEEP-NEUTRAL` | exact, and every graded figure is inside the band: nothing to change, it stands as shipped |
| `KEEP-SLOWER` | exact, but beyond the band on **any** graded figure - decode, a read or the TTFT (a TTFT past the band is a loss): the **DROP candidate**, the switch stays off, the line names the lost figures |
| `DROP-DIFFERS` | the answers differ on a port that claims byte-equal: a bug, not a tuning difference |
| `NEEDS-KL` | the port does not claim exact: the KL gate decides; the batch never calls this a keep |
| `NO-SWITCH` | the port has no switch: nothing to A/B, its figures ride the baseline load |
| `PLACEHOLDER` | the Engram-table arm |

A metric neither arm measured grades nothing: a reads-only `--arms` pass still grades its reads.

## Running it

On the card box, inside the box's protocol (`--dry-run` prints every step, and a real run takes them):

    # mangonel - the sm_75 ports, clock-locked; the production key names the protocol's unload call
    SAGUARO_TEST_EXE=/opt/llm/saguaro-beta/build-cuda/saguaro-qfn \
      ./bench/card-138/run_batch.py --host mangonel --config /opt/llm/saguaro-beta/saguaro-qwen4-*.json \
      --api-key-file ~/.config/llama-swap-claude-key

    # mortar - the HIP ports, on 8091+; :8080's key when its listing needs one
    ./bench/card-138/run_batch.py --host mortar --config CFG.json --port 8091 \
      --api-key-file <the production key file>

    # Paul's P40 - GPU 1 only; scope the arms if the box's real load runs past the assumption
    ./bench/card-138/run_batch.py --host p40 --config CFG.json --gpu 1

The defaults the plan set: `--python` is the **install's `.venv/bin/python`** (the system python lacks
jinja2 and the server dies at start; a tree without the venv falls back to the running interpreter and
says so), and `--exe` is no longer owed - it defaults to **the config's own exe** (the install's engine;
`SAGUARO_TEST_EXE` still names a candidate build when one is wanted).

The server is started from the **install** (`--install DIR`, default: the tree this script lives in), because
`cardrun`'s working directory and its state guards read the install's root: a copy of this folder inside the
beta install measures the install, and a run from a dev tree with `--exe` (or `SAGUARO_TEST_EXE`) pointing at
the install's engine measures that engine.

`--dry-run` on any of them runs nothing: no card, no server, no engine, no `/tmp`, no clock command - it
prints the protocol step by step (claim, the host's production-off steps, the re-check before every load,
the clock lock, the loads, the restore, the unclaim), the schedule, the estimate, the planned table and the
KL commands.

**A failed load is a `FAIL-LOAD`, not a dead batch**: the load's `record.json` under `--out` says so (the
failure's words, the two logs' paths), the ports it carried are graded `FAIL-LOAD`, and the next load runs.

**Time.** The estimate is printed before anything runs: the model load (**assumed** ~3 min - it is the
dominant term and the only figure in the estimate that is not measured from this repo's own numbers) plus the
arms (~120 s, taken from `docs/BENCHMARKS.md`'s own rows for these cards: the 4x T4 row reads 8K at 953
tok/s and decodes at 45.4 tok/s, the single P40 row reads 8K at 990 tok/s).  That lands a load at about the
plan's five minutes, and a load or an arm past it is marked `OVER BUDGET` rather than hidden - an over-budget
figure is still a figure, but the manager must know.  `--arms` scopes a load when a box's real load runs
longer than the assumption (a bigger model, a cold cache, a shared card): the reads are the expensive arms,
so `--arms decode512,chats2,resumed` is the cheap half and `--arms read8k,read32k` the expensive one.

## The tests

`test_card138.py` pins the two things the 12-13 runs proved wrong, CPU only - no server, no card, no GPU,
every temp file under the worktree's `scratch/`, every I/O the decisions touch stubbed or pointed at
`scratch/`:

    python3 bench/card-138/test_card138.py -v

* **the grading** (`table.py`): the four graded figures (decode, the 8K/32K reads, the resumed TTFT), the
  plan's KEEP-WIN case (Dense F32: +7 % reads, decode flat), the win threshold (`max(3 %, band)`), a loss
  on ANY figure as the DROP candidate (a TTFT past the band included), the FAIL-LOAD word, and the
  keep/drop lines;
* **the protocol decisions** (`run_batch.py`): the nvidia-smi compute-app parse, the quiet log's age, the
  production process's choice (the llm-owned `serve/server.py`, the excludes, GPU 0 never touched), the
  keyed requests (the key read into a variable, never printed; a refusal says `--api-key-file`), the
  mangonel off-then-restore sequence with its I/O stubbed, the FAIL-LOAD record and its port mapping, the
  `--python` / `--exe` defaults, and the dry run's step-by-step protocol print on all three hosts.

## What is left to the manager (the GPU list)

Everything in this folder is CPU-side and was run that way.  On a card:

1. the three batches above, one per host, inside each box's protocol (the times above);
2. the ports' own parity gates, which the table's `gate` field names per row and which are **ctest**, not
   this batch (`sampler_parity`, `mmq_qwen4_parity`, `iq_parity`, `iq_multi_parity`, `prefill_fused_moe_test`,
   `mmvq_il_parity`, `gemm_f32_parity`, `native_multi_parity`, `q8_gemv_bench`);
3. `lane-mgpu-race`'s trigger regime (a 2-GPU box, the ling engine - the recipe is in its row);
4. `save-pingpong`'s on-card save smoke with `--session-dir`;
5. the KL gate for the ports that do not claim exact (`--kl`, or the printed `tools/qfn/kl.py` lines).

## Disclosed

* The plan says `bench/card-138/` goes "under /data/llm/bench, not in the repo".  This run's boundary is the
  worktree - no path outside it may be read, listed or written - so the folder is here, in the tree, at the
  same relative path.  Keeping it in the tree also versions the scripts with the base they grade.
* `docs/BENCHMARKING.md`, which the plan says to read first, does not exist in this tree; `docs/BENCHMARKS.md`
  is the results document.  Its interleave/rotate clause is implemented as the rotated arm order per rep.
* The switch table's source (`/data/llm/saguaro-q1-int-138b/REPORT-int-138b.md` section 3) is outside the
  worktree; the same table was read from the git history (`saguaro/q1-int-138b`'s `REPORT-int-138b.md` and
  `SWITCH-TABLE.md`, and `saguaro/q1-int-138c`'s two merges), which is inside it.
* Issues #14 and #15 are not resolvable from this tree's docs (the highest issue link here is #12/#13); they
  are carried as the plan names them - the two int-138c ports (`SAGUARO_DENSE_F32`, `SAGUARO_SM61_Q8IL`) -
  which is what the P40 row's `issues` field says.