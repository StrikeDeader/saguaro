# Release checks: what changed, saved answers, the nightly run

Every model Maya runs adds a row to the release checks. Three tools keep a release from getting slower as that list
grows: only the models a change can reach get the full checks, the expected answers are saved once per release instead
of being re-derived, and the long part runs unattended every night, so on release day the table is already there.
A fourth (section 4) keeps a load from holding memory that no context is using.

| Tool | What it answers | Needs a GPU |
|---|---|---|
| `tools/maya_changed.py <previous release tag>` | which models need the FULL checks, which a SMOKE check, what to build | no |
| `tools/maya_golden.py` | are this build's greedy answers the ones the release gave, and if not, where they part | yes (one `--bench`) |
| `tools/maya_nightly.py` | per machine and model, every night: answers and speed against the previous release | yes |
| `tools/mem_vs_ctx.py <config>` | does the model hold the same memory at load whatever `--max-context` says | yes (two loads) |
| `tools/refresh_prices.py` | before cutting the release: refill the shipped Saved-line price fallback `data/api-prices.json` from OpenRouter's public model list (the file's `match`, `api`, `peak` and ids stay as written; docs/SETTINGS.md) | no |
| `tools/check_pre75.py` | do the CUDA sources the Pascal builds compile (saguaro-ik2, engines/qfn) keep every sm_70+ device intrinsic (`__nanosleep`, wmma, mma.sync / cp.async PTX, ...) inside a guard that excludes `__CUDA_ARCH__ < 700` - run it in CI (`tests.yml`, started by hand), and build QFN and ik2 for sm_61 on the P40 box before cutting a release: GitHub's runners cannot build CUDA for sm_61, and 1.2.5 shipped an unguarded `__nanosleep` in saguaro-ik2 that way | no |
| `tools/check_win_macros.py` | does any identifier in the sources a Windows build compiles (engines/qfn's src / include / tools/vision, src, include) carry a Windows SDK macro's name - `far`, `near`, `small`, `pascal`, `interface`, `ERROR`, `DELETE`, ... - that windows.h would replace (1.3.13's `far` / `small` stopped the Windows CUDA build, #31); does every CMake project there set NOMINMAX for Windows, or its files that include windows.h define it - run in CI (`tests.yml`, started by hand) | no |
| `tools/check_non_linux.py` | do the Mac build's host sources keep their non-Linux stubs in step with the Linux definitions - the `platform/` and `core/` sources of the Metal host sets in `engines/qfn/cmake/qfn_host_sources.cmake` compiled twice (the Linux world, and `-U__linux__`, the world a Mac compiles) with the Metal build's own flags, the strong `strata::` symbols compared: a Linux-only signature change whose stub drifted (12-05's `numa_bind` broke the macOS link and was found only on the Mac) fails here before the merge; and do the Metal kernel library's sources (`engines/qfn/metal/src/engine/*.cpp` - `stubs.cpp` and its hand-written siblings, the out-of-line members of the shared classes like `strata::prefill::Gemm`) still compile against the shared headers under the `metal_compat` shim - a member stub whose declaration moved (1.4.0-beta.11's `Gemm::native` + `tensor_name`, found only on the Mac, fixed by b4964f326) fails here before the merge; `tools/release_gate.py` runs it as a pre-check on the checkout it deploys from | no |
| `tools/release_gate.py <host> <ref>` | the deployment gate (below) on one test host: the candidate installed/updated with the STOCK commands into `/opt/llm/saguaro-beta` over ssh, the per-host steps run, a PASS / FAIL / AWAY table; `--release <ref>` prints the release commands only for an rc whose full gate - the soak step included - passed on every host (a beta is refused) | no (it drives the hosts; the steps run there) |
| `tools/card_tests/stall_gate.sh [config]` | the no-hard-stalls gate (PLAN-no-hard-stalls step 3): an agent-like run on the cards - 8-16 slots with 3-120 s pauses, a ~90K-token read, one mid-run restart - FAILS if any all-slot gap exceeds 2 s; the engine's stall detector (SAGUARO_STALL_WARN_MS) names every gap in the run's report | yes (the manager runs it) |

The first three sit on `./saguaro.sh --bench` (the speed-test standard: quiet machine, GPU lock, warm-up, 3 answers of
256 tokens, the 2K / 8K prompts, greedy, thinking off, and after them 1 / 2 / 4 different 2K prompts sent together
within the config's places - the total tok/s and each answer's own, queueing included, `--bench-parallel off` skips
that section) and on the config the setup wrote - never a hand-written one.

## The deployment gate: every release is a prerelease first, and passes on the four hosts before it ships

**The first rule:** every release - hotfixes included - starts as a PRERELEASE, and the early test builds are
BETAS: tag the candidate `vX.Y.Z-beta.N` (VERSION `X.Y.Z-beta.N`), `gh release create --prerelease`, and let the
gate below deploy it onto the four test hosts' `/opt/llm/saguaro-beta` with the stock commands. An RC
(`vX.Y.Z-rcN`, VERSION `X.Y.Z-rcN`) is only a build we would ship as-is if it passes: when a beta is that build,
tag its commit `vX.Y.Z-rcN` and let the FULL gate below run on it - the soak step included. Only after that gate
passes is the SAME commit tagged `vX.Y.Z` (a VERSION bump commit only) and released. The About/Update path offers
prereleases only to installs on the beta channel - a production install never sees an rc.
`tools/release_gate.py` **refuses to print a release command for anything but an rc whose full gate passed** (a
beta is refused; so is an rc whose soak step did not pass).

The candidate (a branch, a beta tag or an rc tag) is installed/updated with the STOCK commands into
`/opt/llm/saguaro-beta` - a second install beside production (around the steps that load a model production is
stopped and ALWAYS restored, but the gate never writes into it, nor uses its ports) - on every test host:

| Host | What it is |
|---|---|
| mangonel | 4x Tesla T4, CUDA 13, AVX1, llama-swap |
| mortar | RX 9070 XT (HIP) |
| Paul's box | Tesla P40 (sm_61, CUDA 12 - the toolkit that broke 1.2.14's build) |
| the Mac | Apple Silicon (Metal) |

Before any host is touched, the gate runs `tools/check_non_linux.py` on the checkout it deploys from: the Mac
build's `platform/` and `core/` sources compiled in both worlds (the Linux definitions and the non-Linux stubs a
Mac compiles) and their symbols compared - the 12-05 `numa_bind` break, found only on the Mac, fails here, on the
box with the compiler, instead of in a deploy - and the Metal kernel library's stub sources compiled with
`-fsyntax-only` against the shared headers, so a member stub whose declaration moved (1.4.0-beta.11's
`Gemm::native`) fails here instead of at the Mac's compile. A refusal stops the run; `--dry-run` runs nothing.

Each host, in order:

1. the build log clean - the stock update (`./saguaro.sh --update --ref <rc>`: the engines of every installed
   config whose source changed; a new install is set up with `--yes --no-start` so the gate owns the server's
   lifecycle), and its `maya-setup.log` / `build-engine.log` carry no stop or error line,
2. `./saguaro.sh --report`,
3. the production configs clean (`tools/check_production_configs.py --install` the production install - the
   1.4 P6 item 10 gate check, read-only: no production config carries an override the tuning table already
   gives; a FAIL names the keys - the stock `--update` on production migrates them),
4. `served_smoke` - answer / stream / thinking / tool / parallel / drafting (`tools/qwen4/served_smoke.py --config`
   the install's own run config) against the beta install's own server, on its own port (never production's),
5. the CLI: `./saguaro.sh monitor --once`,
6. the web page, headless - `tools/page_check.py` against the install's own server: the chat, Models, Monitor
   and Settings views load in headless chromium and any console error or failed request fails the step (the
   first line is named). A host with no browser (the Mac) prints SKIP and passes - the browser check runs
   before any server start, so such a host never pays for a model load; open its page by hand there.
7. a restart with saves - the server comes back and the saved (picture) conversation does
   (`tools/qwen4/vision_smoke.py --config <the run config> --saves`),
8. the configured context proved (`tools/qwen4/long_ctx_check.py`; the plan gate-longctx, the 12-15 RCA's item
   D - `ref/RCA-paul-164k-20261215.md`; per engine since the plan p0-gm-per-engine item 1), once per
   production engine the install carries - QFN/Qwen4, DS4, GLM (`tools/config_names.py`'s engine plan, each
   engine named in the output; `--config` narrows to one) - on the install's own config per engine: one
   conversation grown in agent-style turns to 200K tokens, the `max_context` conversation from the per-release
   saved file when the install carries one (item 2: `<beta>/longctx-session-<engine>`, `tools/
   prepare_long_session.py` built it once per release per host - otherwise grown live, with a NOTE), the
   server restarted and it restored from the engine's saved-conversation folder and continued one turn (the
   needle - a fact planted in the first turn - recalled, the restore's own lines in the log), then two >=128K
   conversations at once. Any refusal (`EngineOutOfVram` / `EngineOutOfRam`, "no free memory", "could not
   hold", the DS4/GLM elastic refusals), truncation (the needle gone) or `finish=length` below `max_tokens`
   fails the step. Each engine run prints the impossible-config check's skip line (a model that physically
   cannot run must be refused at load with numbers - the check is not wired into this step yet, and
   `force_config` is withdrawn, Ken 12-17 p3-force UPDATE 1 D-041 - the plan p0-gm-per-engine item 1 names
   the skip),
 9. the engine's unexplained RAM (`tools/ram_growth.py run`; 1.4.0-rc2 passed every gate, then its RAM grew ~20 MB
   an answer overnight): `--ram-answers` short answers (default 300) on the install's own server at its own slot
   count, prompts of mixed length and long conversations reused, then the engine's `host RAM ledger` lines of that
  run judged. It fails when "other" (what no named holder explains, swap included) passes 4 GiB above its value
  after warm-up, or grows over 2 MB an answer over the last half of the run, or when the lines are missing. Over
  300 answers the ~+-0.5 GiB swing of "other" fails the 2 MB rule ~12% of the time on a level run
  (PLAN-ram-gate-noise-142): when only that rule failed and the level holds, and the slope is not over 10 MB an
  answer (a real leak fails at once), the step goes on to 1000 answers on the same server and that verdict
  counts. The Mac and Windows engines print no such line: NOT-RUN, recorded as that. `--release` refuses an rc whose hosts have no
  verdict for this step. By hand over any log: `tools/ram_growth.py judge <engine.log>` (a slope verdict needs
  600 answers: below that NOT-RUN, never PASS, unless the level rule fails on its own),
10. for the engines that changed, a short load run (`--load`: `tools/parity_load.py --steady-s 120`, SKIP where the
   tree has no such tool),
11. the soak - for rc tags by default (`--soak` forces it on any ref, `--no-soak` skips it; `--soak-min N`,
   15-30, default 20): the install's own server, then `tools/qwen4/ckpt_reuse_bench.py` in a loop for N
   minutes - the host's slot count + 2 conversations at once (overloaded on purpose), 12K-token system
   prompts, 1.5K tool results, 5-40 s gaps, 8 turns, 1024-token answers - plus the long answer (the
   `long_answer_check` step's prompt, thinking on, max_tokens 6000). PASS = no request error, no engine
   exit/restart, no "no progress for" / FATAL / illegal / out of memory / signal line in the engine log,
   every conversation finished; the report carries TTFT p50/p90 first-turn vs resume and the total answers.
   The engine's RAM is judged over the soak too, by step 9's two rules.

**Production comes off the cards before the model steps** (the plan gate-prod-stop: 1.3.4's mangonel rc1 and
mortar rc2 failed served-smoke because production was loaded beside the beta engine). Around the model steps
(served-smoke, monitor, page, restart-saves, long-answer, long-ctx, ram-growth, load, soak), per host: the cards are claimed (a
`CLAIM release-gate: <ref> <date>` line in the
host's `/tmp/gpu-status`, removed after), production is stopped - mangonel: its model unloaded through llama-swap, which
itself stays up (with `/tmp/mangonel.hold` holding its agents), mortar: the `saguaro` service, stopped only if it was active,
Paul's box: ONLY its production Qwen4 server process (SIGTERM, once its own log shows no request for 5 min; never
llama-swap's unload API; `/tmp/paul.hold` on mangonel holds the agents) - and it is ALWAYS restored (a trap
EXIT, however the step ends; llama-swap reloads Paul's pinned model on demand afterwards). Before a model step, a
card whose VRAM another process holds mostly fails the step naming it; on Paul's box GPU 1 is re-checked right
before the step (llama-swap may reload for an in-flight request: stopped once more, else the host is AWAY with
the reason). The Mac runs its own gate locally: unchanged. `--dry-run` prints all of it.

Only when every available host passes (Away hosts, below): tag, release, then update production with the same commands.

Which incidents it would have caught: **1.2.15** (the CUDA 12 build that broke every Pascal box - the gate builds
on the P40 before the release), **1.2.14's missing CLI on mangonel** (the `monitor --once` line), **mortar's
stale config** (the beta install is redeployed from the candidate, never left running what it was), **12-05's
`numa_bind`** (a Linux-only signature change broke the macOS link and was found only on the Mac - the stubs
pre-check fails the drift on the checkout, before any deploy), and **12-15's 164K refusal on Paul's box** (the
`long_ctx_check` step grows a conversation past ~130K, restores one from the session folder and runs two long
conversations at once - the 12-15 RCA's item D, `ref/RCA-paul-164k-20261215.md`).

**Away hosts.** Hosts are not always all available. The gate passes when the rc passed on EVERY host that is
available to run it; the gate's table records each host as **PASS / FAIL / AWAY**, an AWAY with its reason
(unreachable, on hold by its owner, hardware down). A reachable host that was not run is a FAIL, not AWAY. The
release notes' check line lists which hosts the rc passed on.

**Test releases.** `/opt/llm/saguaro-beta` is ALSO where test releases go: a feature branch is deployed there with
the stock commands on every host to verify it is operational - card tests run against the beta install's server,
not a dev tree's binary. Local work outside the two installs (dev worktrees, scratch builds) is temporary, only
while actively working on a branch. The gate script's `<host> <ref>` mode does exactly this deploy for any ref (a
"test release"):

```
python tools/release_gate.py mangonel v1.3.0-rc8 --dry-run   # the host's commands, nothing run
python tools/release_gate.py mangonel v1.3.0-rc8             # run the gate on mangonel
python tools/release_gate.py mortar v1.3.0-rc8 --away "hardware down"   # record an AWAY, run nothing
python tools/release_gate.py --table v1.3.0-rc8              # the recorded PASS / FAIL / AWAY table
python tools/release_gate.py --release v1.3.0-rc8            # the release commands - only with a passing rc
python tools/release_gate.py mangonel v1.3.0-beta.2          # a beta: the gate runs (the soak step is rc-only by default)
python tools/release_gate.py mangonel v1.3.0-rc8 --no-soak   # a quick rc re-check: no soak - the run stays release-unready
```

## 1. What changed -> what to test

```
python tools/maya_changed.py v1.1.76
```

```
changed against v1.1.76: 3 file(s)
FULL   Inkling   (maya-ik2): src/ik2/ik2_main.cu
SMOKE  GLM       (maya): nothing it runs changed
...
build: maya-ik2
Python suites (always): python -m unittest discover -s serve -p "test_*.py" -t .; python -m unittest discover -s tools -p "test_*.py"
```

The tools command runs the suite's 2371 tests in full - since C2 that includes the 182 in `tools/card_tests/`
(the four card checks, the page smoke, the DS4 W4A8 switch, the parking tools): the folder carries an `__init__.py`,
without which discovery skips it since 3.11 and those tests ran only module by module. All of them are CPU-only and
write only under the ignored `scratch/` or the temp dir.

**The tools suite has one command now:** `python3 tools/run_tests.py` - it runs the same discovery on the
checkout's `.venv` python, the one `./saguaro.sh --setup` makes and pip-installs the suite's packages into
(jinja2, regex, ...: a system python without them errors the suite's optional-module tests or fails to import
them), re-execs onto it, and ends with one verdict line on stdout - `tools: 4436 tests in 328.8s - 4346 ok,
86 skipped, 4 failed` - exiting nonzero on any failure or error. A test whose optional module is missing skips
with the module named instead of erroring. Discovery runs with `tools/` itself the top level: `discover -s tools
-t .` cannot work - a start directory without an `__init__.py` is not importable as a package. The modules run
in parallel processes by default (`-j`, default min(8, cpus/4); `-j 1` or `--serial` is the old one-process
run), each worker with its own temp dir and card-hold dir under a per-run system-temp dir (not under `scratch/`:
chromium's headless singleton socket is `<TMPDIR>/org.chromium.Chromium.XXXXXX/SingletonSocket`, a UNIX socket
the kernel caps at 107 chars, and a worker dir under `scratch/` made that path 120 on this checkout, killing
test_page_check's page loads with SIGABRT - the run's child-output files stay under `scratch/`), the slowest
first - the same tests in the same discovery, only the order changes (PLAN-tools-suite-fast.md). No module runs
alone: `ALONE_MODULES` in tools/run_tests.py - the plan's mechanism for a module that cannot share the machine,
listed by name with the reason - is empty. `test_page_check`, the suite's only real-browser page-load test, was
on that list while its chromium -6 aborts went unexplained and read as intermittent machine-load windows; the
root cause is the worker temp dirs' path length above (chromium's own stderr, captured by a pass-through
wrapper, names it: "Socket path too long"), fixed at the source, so the module shares the machine again.
`--results-out PATH` writes the per-test verdict list the two runs are compared with - 4450 of 4453 lines came
out identical on the 40-cpu measurement box; the 3 that differ are machine-load-sensitive: test_page_check's
chromium load (ok serial, -6 in the pool default - fixed by the worker temp dirs above, ok in the pool since),
card_tests.test_page_load's skip-reason string (a live DOM measurement, same skipped verdict), and
test_setup_dash's IdleScreen wall-clock flake (errored serial, ok parallel - the baseline's own flake passing).
(REPORT-tools-suite-fast.md carries the comparison and the evidence.)

How a path is mapped:

- **An engine's sources.** Each engine's file list is read from `CMakeLists.txt` (the target's sources, the libraries
  it links) and followed through every `#include "..."`. A file in that list touches that engine - so
  `src/hy4/hy4_lane.cpp` touches Hy4 *and* Inkling (maya-ik2's CPU lane is built from it), and a header under
  `include/saguaro` touches exactly the engines that include it.
- **An engine's own folder** always touches it: `src/ik2` Inkling, `src/hy4` Hy4, `src/ds4` DeepSeek, `src/mm3`
  MiniMax, and `src/core`, `src/program`, `src/kernels`, `src/prefill`, `src/spec`, `src/ngram`, `src/plan`,
  `src/platform`, `src/artifact` GLM (`saguaro-glm`).
- **Everything a start runs through** touches all models: `saguaro.py`, the setup, `serve/`, `tools/` (the start imports
  them), `CMakeLists.txt`, `cmake/`, `third_party/`. Only the build files ask for a rebuild.
- **A Python or data file named after one model** (`tools/hy4/...`, `serve/ds4_vision.py`,
  `data/expert-profile-mm3.bin`) touches that model.
- **Tests, docs, CI files, the Mac engines** touch no model: the changed C++ tests are listed to build and run, the
  Python suites always run. A path the tool does not understand counts as "all".

**FULL** = on every machine and layout of that model: `./saguaro.sh --bench --compare <previous release>` (exactness
first, then speed) and `maya_golden.py --check`; plus the model's own release items (loop test, vision, long context)
that still need a person - see the last section. **SMOKE** = last night's PASS line for that model, or one
`maya_golden.py --check`.

CI (`tests.yml`) builds no engine - it runs the Python suites and the CPU-only C++ tests when started by hand, all of them
cheap - so there is nothing there to narrow; the tool's own tests run inside the "Installer and tools tests" step.

## 2. Saved expected answers

```
python tools/maya_golden.py --config saguaro-inkling-2-mini.json --capture --text-ref v1.1.76 --layout 1x-v100-resident
python tools/maya_golden.py --config saguaro-inkling-2-mini.json --check --layout 1x-v100-resident
python tools/maya_golden.py --list
```

A capture runs the bench once and stores each request's answer - token ids, their hash, the first words as text - in
`data/golden/<machine>/<model>-<layout>.json`. The folder is per machine and not in git: nothing is shipped for a PC
that is not ours. A check prints which request differs and from which token:

```
saved answers: inkling-2-mini-...-1x-v100-resident.json (v1.1.76 8c618a59 2026-11-24)
  DIFF  decode 2: differs from token 117 (saved 4821, now 993; 256 vs 256 tokens)
  DIFF: 10 request(s) compared, 1 differ, 0 not compared
```

Exit code 0 equal, 1 differs, 2 nothing saved / the run failed.

Two things make a comparison fair, and both are checked:

- **The prompts.** `--bench` cuts its 2K / 8K prompts from the README and docs, which change with every release.
  `--text-ref <tag>` (saguaro.py: `--bench-text-ref`) cuts them from that tag's docs instead; the set remembers the tag
  and every request's input hash. A request whose input changed is listed as "not compared", never as a difference.
- **Saved per-PC choices.** Some models' greedy answers legitimately depend on a measurement the engine saved on that
  PC (an expert profile, a CPU-lane or route choice in `data/`). A set is keyed by the layout, the config's settings
  and the hash of those files. A check takes the set with the same key; when the files changed it uses the newest set
  and names the files, so a difference reads as "maybe the new measurement - capture again if it is meant".
  An engine that varies between its own starts: capture from a `--compare` run (`--from-tokens`), which keeps every
  answer its rounds gave.

Capture once per release, per machine and layout, on the release commit (`--from-tokens` takes the file a
`--bench --bench-tokens` run wrote, so the release's own compare run can feed it).

## 3. The nightly run

`saguaro-nightly.json` in the checkout (per machine, not in git):

```json
{"base": "auto", "rounds": 2, "wait_min": 2, "slow_pct": 5, "budget_min": 20,
 "models": [
  {"name": "Inkling", "config": "saguaro-inkling-2-mini.json", "layout": "1x-v100-resident"},
  {"name": "Hy4 XS",  "config": "saguaro-hy4-flash-maya-xs.json", "layout": "3x-v100"},
  {"name": "GLM S",   "config": "saguaro-maya-s2.json", "layout": "3x-v100"}]}
```

The Halo box (Sun) has one more line, for the model that is too large for its card to run the standard in a night:

```json
  {"name": "GLM-5.3 full", "config": "saguaro-glm-5.3-maya-xs.json", "layout": "1x-v100-smoke", "smoke": true,
   "answers_vary": true, "locks": ["~/hy4/locks/v100"]}
```

`"smoke": true` is the short run (`./saguaro.sh --bench --bench-smoke`): the model loads, a warm-up and two answers of 64
tokens, greedy, checked against the saved ones - no previous release's build, no 2K / 8K prompts, no speed verdict
(about 3.5 minutes there). A build that cannot answer, or answers nothing, is an `ERROR` line. Save its answers once
per release with
`python tools/maya_golden.py --config saguaro-glm-5.3-maya-xs.json --capture --smoke --layout 1x-v100-smoke`
(`--check --smoke` by hand), on a second start: the first start on a PC measures it and answers differently.

`"answers_vary": true`: on that box the full model reads most experts from the disk while it answers, and which
experts the card holds at a given token follows those reads - so its greedy answers are not the same on every start
(measured: 1 to 3 of the 3 requests differ between two starts of one build, from token 0 to 33). Saved answers that
differ are then written in the line ("2 of 3 equal") and are not a `DIFF`; the line is there to prove that the model
loads and writes an answer. Read the answers' first words in `saguaro-nightly-glm-5.3-full.tokens.json` ("heads") when
in doubt.

`"base": "auto"` is the newest release tag before the checkout's commit. `"locks"` (optional, per model) names lock
files of the box that the bench does not take itself, e.g. `["~/hy4/locks/v100"]` for the V100 on the Halo box.

```
python tools/maya_nightly.py --dry-run     # the plan, the time budget, the commands: nothing started
python tools/maya_nightly.py --once        # tonight's run, now
```

Per model: quiet check (GPU, CPU load, heat flag, locks) -> `--bench --compare <base>` with the prompts of `<base>`
-> the saved answers from the same run -> one line in `saguaro-nightly-results.txt`. At the end
`saguaro-nightly-status.txt` holds the headline (`PASS` / `FAIL` / `PARTIAL` / `NOT RUN`) and a line per model:

```
PASS | 2026-11-24 | Jupiter | 8c618a59 vs v1.1.76 | 2 of 2 model(s) ran | 9.4 min
  PASS    Inkling (1x-v100-resident) 251 s
  PASS    Hy4 XS (3x-v100) 312 s
```

- `DIFF`: the answers differ from the previous release, or from the saved ones (the line says which request, which
  token). `SLOW`: decode or a prompt size is `slow_pct` or more below the previous release - on two runs in a row: a
  slow run with equal answers is run again once (`"retry_slow": false` turns that off), because a job that starts
  beside the run, or model files gone cold in the page cache, slow one build's first round only (seen on the first
  night: -28% on identical code, gone on the next run). `ERROR`: the run stopped (its output:
  `saguaro-nightly-<model>.log`).
- `BUSY`: the machine was not free for `wait_min` minutes (another job on the GPU, a held lock, CPU load 2 or more,
  the heat flag); the model is skipped and nothing was started. `SKIPPED`: it no longer fits the night's budget. The
  budget is printed first, from each model's last run time.
- Each model's run leaves `saguaro-nightly-<model>.log` (the bench's output) and `saguaro-nightly-<model>.tokens.json` (its
  answers): `maya_golden.py --check --from-tokens <that file>` re-checks them, `--capture --from-tokens` saves them,
  both without a GPU.
- Exit code 0 all PASS, 1 a DIFF / SLOW / ERROR, 3 nothing ran.
- The first night after a release builds the previous release's engines once (`.bench-builds/<commit>`); build them
  ahead (`./saguaro.sh --bench --compare <tag>` once per model) to keep that out of the night's budget.
- The nightly does not update the checkout. Run `git pull --ff-only` and the build before it (the lines below do).

Scheduling (shown here, not installed by anything):

Linux, cron (`crontab -e`), 03:30 every night:

```
30 3 * * * cd $HOME/project-maya && git pull -q --ff-only && cmake --build build -j 32 >> saguaro-nightly-cron.log 2>&1 && .venv/bin/python tools/maya_nightly.py --once >> saguaro-nightly-cron.log 2>&1
```

Windows, Task Scheduler (one line, from an administrator prompt; adjust the folder):

```
schtasks /Create /TN "Maya nightly" /SC DAILY /ST 03:30 /TR "cmd /c cd /d C:\maya && git pull -q --ff-only && cmake --build build --config Release && .venv\Scripts\python.exe tools\maya_nightly.py --once >> saguaro-nightly-task.log 2>&1"
```

## 4. Memory at load must not depend on --max-context (1.2.4)

Context not in use costs nothing: starting the same model at two context sizes must hold the same memory.
QFN broke it - it pinned host K/V for the whole max at load - and only a box short on RAM made it visible, so
this check runs **per engine on the smallest-RAM machine available that still runs the model - never only on
a big one** that would absorb the problem:

```
python3 tools/mem_vs_ctx.py saguaro-inkling-2-mini.json                     # 32768 vs 262144
python3 tools/mem_vs_ctx.py saguaro-qfn-1m.json --contexts 262144,1048576   # the sizes that broke QFN
```

For each context the tool starts the server from a copy of the config (its own port, session dir and engine
log, no api key, `--max-context` set to that value), waits for `/health` ok, and records the pinned RAM **two
ways** (1.2.4t): `VmLck`+`VmPin` summed over every process of the server's tree, and host-wide - the rise of
`/proc/meminfo` Mlocked + Unevictable + Shmem between before the start and after `/health` ok, since ROCm/CUDA
page-locked memory often lands in no process's `VmLck` (the 1.2.4 run printed 0.0 pinned everywhere while the
engines logged "68.00 GiB page-locked"); both are shown, the rule judges on the larger. Plus the RSS, the GPU
memory used (nvidia-smi or rocm-smi, whichever the box has, over the config's cards) and the engine's own K/V
and expert budget lines, *read into placement figures* (1.2.4t): the experts in the VRAM cache ("1729 in the
GPU cache", "every expert in VRAM (3072 copied", "N of M experts in VRAM", "(N of M in VRAM)"), the experts in
RAM / pinned, the GB left for the expert pool (GLM's "VRAM before the expert pool"), and the pinned RAM the
engine declares ("the latent cache in 2.95 GB of pinned RAM"); then it stops the run and starts the next. PASS
when every memory figure differs by less than max(2%, 256 MiB) between the contexts and no placement figure by
more than 2% - the placement rule is what catches Inkling's "every expert in VRAM (3072)" at 32768 becoming
"offload: 0 of 3072 experts in VRAM" at 262144 behind equal GPU totals; FAIL names the difference furthest
past its limit; the run copies (config, logs) stay under `scratch/mem-vs-ctx/<config>/` for the person to
read. Run it on a **quiet machine** like every bench
above: the host-wide pinned row and the GPU row are box-wide readings, so a neighbour job that starts between
the two loads can move them and flip the verdict. One side effect: every load records "the config
that worked last", so after a run a later failed start on that machine offers `scratch/mem-vs-ctx/<config>/...`
as the config to start again - starting your own config overwrites the note.

**QFN fails this check until the elastic K/V work (P124e) lands** - its FAIL line is the known state, not a
new regression; record its figures either way. Every other engine must PASS on every machine it releases on.

## How a release uses it

0. The deployment gate (the section above): tag the candidate `vX.Y.Z-rcN` (`gh release create --prerelease`), run
   `tools/release_gate.py <host> <ref>` on every test host - the gate passes when the rc passed on every host that
   was available to run it - and only then `tools/release_gate.py --release <ref>` prints the release commands
   (the VERSION bump, the `vX.Y.Z` tag, the release; production is updated with the same stock commands).
1. `python tools/maya_changed.py <previous tag>` -> the FULL / SMOKE plan, the builds, the suites.
2. Read last night's `saguaro-nightly-status.txt` on each machine. A model that is SMOKE in the plan and PASS there is
   done. A FULL model that is PASS there has its compare and saved-answer rows done for that machine's layouts.
3. Run by hand what the night did not cover: FULL models on layouts that are not in a machine's list, anything BUSY
   or SKIPPED, and every DIFF / SLOW line (investigate before calling the candidate good).
4. After the release: `maya_golden.py --capture --text-ref <new tag>` per machine and layout (or `--from-tokens` from
   the release's own compare run), so the next nights check against the new release.
5. Refresh `docs/SPEEDS.md` from the release's card results: where the gate's and the nightly's card numbers for this
   release are newer than a cell, update the cell - naming the release and the issue/PR in its sub line - and move the
   older figure to `docs/BENCHMARKS.md`, not deleted. Only measured figures, credited to the reporter.

Saguaro's GLM row is GLM-5.3-Flash only: upstream's full GLM-5.3 (744B) path (`src/core/glm_dsa_*`, and its
`glm_dsa_bind_widths_test` / `glm_dsa_pack_fast_test` release checks) is not in this tree, so a FULL GLM row needs one
smoke line only - `maya_golden.py --check --smoke` on the box that runs it.

What still needs a person:

- A `DIFF` that is meant (an answer-changing fix): decide, then capture again.
- The loop test, vision, tool calls, long context (32K and the deep points), the dashboard - the bench's requests do
  not cover them.
- Every install's page, on every machine: `python3 tools/page_check.py http://127.0.0.1:<port>` - it loads every
  page the server serves - the chat, and the Models, Monitor and Settings views (`#models`, `#monitor`,
  `#settings`) - in headless chromium and fails on any uncaught error, console error or failed request, or when a
  page draws its shell without its own view (or without even the loading screen: 1.2.2 shipped a page that died
   on load while every API smoke passed - none of them opened the page; W2 widened the one page load to every
   page, since the views break on their own). A loaded model is the precondition: while the model is still loading
   every page answers with the loading screen, which passes on its own, so a machine whose model never loads shows
   four PASS lines without exercising a view - run the line once the page says the model is up.
  Where a machine uses llama-swap, the page of the install it runs as well - that server's own port, with
  llama-swap holding it loaded (the page only answers while the Saguaro runs); `--key-file <the install's key file>`
  proves the install's key against `/v1/models` too (the page renders without it - the app asks inside). A PC with
  no chromium prints SKIP and exits 0: open that page by hand there. The tools suite (always run, section 1) runs
  the same check against the mock engine (`tools/test_page_check.py`), so a page break is caught even where no
  machine ran the line by hand - it skips itself cleanly when that PC has no chromium.
- The same page as the card box's own one-line smoke: `python3 tools/card_tests/page_load.py
  http://127.0.0.1:<port>` (`--key-file <the install's key file>` also proves that install's key against
  `/v1/models`, never printing it) - it opens the chat page in a headless browser (playwright when that
  python has it, else chromium), waits for the app to settle and prints ONE PASS/FAIL line: the console
  errors, the failed requests (a 4xx/5xx for one of the page's own files; chromium's CLI logs a dead
  request nowhere, so the CLI path asks the server for every static file the loaded DOM references) and
  whether the main panels drew - the chat box, the model line, the Models link. A server with no model
  loaded passes the same way: the page shows its idle state (its shell, or the loading screen while the
  engine comes up) with no errors. No browser prints SKIP and exits 0. Its CPU tests
  (`tools/card_tests/test_page_load.py`) judge recorded console/network logs and, where the PC has a
  chromium, run the check against serve/'s static page - a browser that cannot reach a local server skips,
  it is not a page break.
- The load-memory check: `python3 tools/mem_vs_ctx.py <config>` per engine, on the smallest-RAM machine that
  runs the model - never only on a big one (section 4; QFN's FAIL is the known state until P124e lands).
- Sampling: the saved answers are greedy; nothing here checks the sampler.
- Machines without a nightly yet, AMD on Windows, and any layout a machine's list does not name.
- The release decision itself.
