# FIX-REPORT.md - REVIEW-RESULT.md's findings, fixed (saguaro/q1-pr24-review fix pass)

Review: REVIEW-RESULT.md (verdict FIX-FIRST on plan conformance: **F1** the 99.9th-percentile KL - a required
per-arm metric of PLAN item 4 - deferred by the coder; **F2** the KL arms' required "at 8K/32K/128K" coverage
deferred; deviations **D1** (the MMQ/skip log fires at the first MMQ run, not "at load") and **D2** (the `hc_*`
skip classes are a no-op on the Qwen4 prompt path, unflagged); nit **N1** (REPORT §2.3 cites
engines/qfn/CMakeLists.txt:2626 for the `SAGUARO_PREFILL_MMQ=1` compile-def; the line is 2632)).

This pass fixed **F1 and F2 with the substantive option, and N1 and D2 in the report; D1 is left to the manager's
confirmation the review itself asks for**: F1 `acbc64ef37`, F2 `18f794a8bd`, the report fixes (N1, D2, §4's commands,
the open questions' resolutions) `b400f3b615`.  Everything CPU-only, inside this worktree: no GPU, no engine, no
CUDA/HIP binary, no `nvidia-smi`; temp files and test output under `scratch/` (gitignored).  This file supersedes
the bf16-kl-harness cycle's FIX-REPORT.md (that one stays in history, merge `2d181da86d`).

## F1 - the 99.9th-percentile KL, a required per-arm metric, deferred - FIXED

Commit `acbc64ef37` (`tools/qfn/kl.py`), the review's own option one: add the metric, not a sign-off.

* `summary()` now carries `kl_p999` beside `kl_p99` - `s[int(0.999 * (len(s) - 1))]`, the review's one-liner, the
  same index rule as p99, `nan` on an empty list - so `compare --json` carries it in every summary (per prompt and
  `ALL`); the raw per-position KLs were never written, so a summary field was the only place the metric could live.
* `compare`'s table gains the `KL p99.9` column (between `KL p99` and `KL max` - the BF16 path and the PASS-rule
  path share the table), and the BF16 closeness ranking prints `p99.9` beside `p99`.
* REPORT-pr24-review.md: the metric mapping now maps the plan's 99.9th-percentile KL to `KL p99.9` / the ranking's
  `p99.9` / `--json`'s `kl_p999`, and open question 1's deferral is resolved (`b400f3b615`).  The review's condition
  - "the p99.9 column (F1) must be in place before the KL arms run" - holds: it is, and the manager's list says so.
* Verified CPU-only: `py_compile` clean; `summary()` unit-checked (`kls=range(1000)`: `kl_p99` 989.0 unchanged,
  `kl_p999` 998.0, `kl_max` 999.0; a single value gives all three; empty gives `nan`); a synthetic end-to-end
  (`scratch/f1_check.py`, gitignored) builds a BF16-reference dir + an identical run + a two-flip run and runs
  `kl.py compare --prompts --json`: the new column and the ranking's `p99.9` print, the flips are caught (2, top-1
  96.88%), `scratch/f1.json` carries `kl_p999` in every summary; the non-BF16 PASS-rule path prints the column with
  its verdicts unchanged.  `tools/accuracy/vs_llamacpp.py` imports `kl.py` but not `summary()` (checked) - the
  change is additive.

## F2 - the KL arms "at 8K/32K/128K", required coverage, deferred - FIXED

Commits `18f794a8bd` (the set + its generator) and `b400f3b615` (the report's commands).  The review's option one:
a prompt set that covers 128K for the KL arms - not a sign-off for the frozen-set mapping.

* `tools/qfn/kl-set-qwen4-depths.json` (frozen, committed): `yaml-8k` / `code-cpp-32k` / `prose-ops-128k` at
  exactly 8192 / 32768 / 131072 tokens - 172032 tokens, 3 x 1030 = 3090 scored positions, `short_read` 1038,
  `topk` 64, the frozen set's `im_start`/`im_end`.
* `tools/qfn/make_kl_depths.py` (the generator, committed): derived from the frozen `kl-set-qwen4.json` alone - no
  tokenizer (this worktree has none; the frozen set's ids are the token source), no engine, no GPU, no network -
  so every host at this commit reads the same committed ids.  `yaml-8k` = `yaml-config` minus 1293 tokens taken off
  the head's end (just before `<|im_end|>`); `code-cpp-32k` / `prose-ops-128k` = the source prompt + 3714 / 110018
  filler tokens inserted before the turn's `<|im_start|>`.  The filler is the other four doc prompts' ask+head ids
  (`ids[1:<|im_end|>]`, the leading `<|im_start|>` excluded) cycled from the front - `speed.py` cycles the set's
  text the same way - and never contains `<|im_start|>`/`<|im_end|>` (`kl.cuts`, the engine's own split rule, would
  gain a root cut and the scored window would not match the plan).
* The tails stay the sources' byte-identical suffixes from the turn's `<|im_start|>` on, so every scored window
  stays 1030 <= `short_read` 1038, the engine's split is unchanged and `cmd_run`'s scored-count check passes;
  `bf16_ref.py` scores exactly the same positions.  Honest note (in the set's `note` and the generator's header):
  in the truncated prompt the tail no longer follows the head's last token (a 1293-token gap), and in the extended
  ones the filler sits between the head and the turn - the harness's own precedent allows it (`docs_text`
  concatenates several documents per prompt; `speed.py`'s depth prompts are arbitrary cycles); what the set measures
  is the scored window's KL against the BF16 reference at the three depths, not the filler's semantics.
* The 128K prompt needs the engine's context >= 131072 - the read-speed arm's 131072 depth already asks the same of
  the config (REPORT §4B/§4A say so, with the `--only yaml-8k --cap 64` probe, the 128K CPU forward being the long
  pole).
* REPORT §4A/§4B/§4D's KL arms now run the depth set; §4C's speed arms keep the frozen set as their token source
  (the depths come from `--depths`); open question 2's deferral is resolved.  The frozen set is untouched - the
  manager may still prefer the old mapping, but the plan's coverage is now in the tree.
* Verified CPU-only: `make_kl_depths.py --check` (the committed file rebuilds identically from the frozen set);
  an independent re-derivation (`scratch/f2_check.py`, gitignored - it recomputes the prompts from the frozen set,
  not from the generator's code) checks on all three: exact length, `<|im_start|>` only at 0 and `turn_at`, one
  `<|im_end|>`, head clean up to it, `scored == n-1-turn_at == the source's`, the byte-identical tail, and
  `kl.cuts`' two-part split (batched head + one window); `kl.py run --dry-run` against the set rc 0
  (`--short-read 1038`, `SAGUARO_LOGPOS_EXTRA=248046`); `bf16_ref.py --dry-run` rc 0 (3 prompts, 172032 tokens,
  3090 scored, tails at 7161/31737/130041) and rc 1 with the source note without `--model`; `py_compile` clean.

## N1 - REPORT §2.3's CMakeLists cite - FIXED

Commit `b400f3b615`: the cite corrected 2626 -> 2632.  Re-verified in-tree: line 2632 is
`target_compile_definitions(strata_prefill PUBLIC SAGUARO_PREFILL_MMQ=1 SAGUARO_PREFILL_FUSED=1)`; 2626 is the
`SAGUARO_ORCA_Q4KS_MMQ` line, as the review says.  The enclosing-gate claim stands (re-checked): inside
`SAGUARO_NATIVE_EXPERTS` (CMakeLists.txt:2230) and `SAGUARO_ENABLE_CUDA` (CMakeLists.txt:2440).

## D1 - the MMQ/skip log fires at the first MMQ run, not "at load" - NO CHANGE (the manager confirms, per the review)

The review frames D1 as a deviation, "not blocking on their own; the manager confirms": "confirm the first-run line
suffices or move it to load."  Moving it would restructure the routes' function-local static initialisation (the
skip-list statics sit inside `native_mmq_sm61`/`native_mmq`, gemm.cu:1726/1633, beside the PR's own MMQ-on line at
1753-1754) - a C++ change this worktree cannot compile-verify (no `nvcc`/`hipcc`; the review's own GPU list carries
the build).  The information is equivalent (the skip list names the classes that stay on the FP16 route; the PR's
line names the route that took them) and the record exists before any token is generated - the first MMQ run *is*
the first prompt read.  REPORT §3 already documents the behaviour honestly ("the engine names the list once, when
the MMQ first runs").  Left as the review's framing asks: the manager confirms the first-run line suffices or asks
for the move.

## D2 - the `hc_*` skip classes are a no-op on the Qwen4 prompt path - NOTED in the report, no code change

The review: "harmless (the knob is model-general and the mapping is tested), but whoever reads the arm should know."
Commit `b400f3b615`: REPORT open question 3 now covers `hc_*` beside `ssm_beta_alpha` - verified in-tree: the hc
projections run through `bf16_proj` -> `Gemm::bf16` (prefill.cpp:3170, the `hc_q8_to_bf16` expansion into the
reused scratch - the `SAGUARO_HC_REQ8` block at 3155-3172), never through `Gemm::native`, so they never reach
either MMQ route - and §4B states the skip arm's
effective Qwen4 exclusions (`attn_k`, `attn_q`, `attn_qkv_gate` -> `attn_qkv` + `attn_gate`).  No code change: the
knob stays model-general (the review's own word: harmless), and the no-op is now on the record where the arm is read.

## Tests re-run (the plan's, one at a time, at the fix pass's HEAD)

The fix pass touches only `tools/qfn/` (kl.py, the new generator + set), which none of the plan-named modules read -
the re-run is insurance, and all pass as before:

| test | result |
|---|---|
| `python3 tools/gen_env_switch_table.py --check` | pass (exit 0) |
| `python3 -m unittest tools.test_repeatable_switches -v` | pass (5/5) |
| `python3 -m unittest tools.test_engine_env_names -v` | pass (8/8) |
| `python3 -m unittest tools.test_settings_doc -v` | pass (5/5) |
| `python3 tools/check_hip_compat.py` | pass (exit 0) |
| `python3 tools/check_pre75.py` | pass (exit 0; 185 Pascal-tier sources) |
| `g++ -std=c++17 -Wall -Wextra -I engines/qfn/include engines/qfn/tests/prefill/mmq_dense_skip_test.cpp` + run | pass (all cases, no warnings) |

Plus the fix pass's own CPU verifications listed under F1/F2 above (`py_compile`, the `summary()` unit checks, the
synthetic `compare`, the independent set re-derivation + `kl.cuts`, both harness tools' `--dry-run`,
`make_kl_depths.py --check`).  No test changed from "answered" to "refused/fails"; no assertion weakened.

## GPU work left to the manager (none run here)

1. **PLAN item 4's card check**, now executable exactly as REPORT §4 writes it: the BF16 reference on the depth set
   (CPU, on the box holding the ~70 GB checkpoint; probe with `--only yaml-8k --cap 64` first - the 128K forward is
   the long pole), the P40 GPU 1 KL arms off/on/skip + `compare` for UD-Q4_K_XL and UD-Q6_K (the engine's context
   >= 131072 for the 128K prompt; the plan's mean / p99.9 / top-1-change metrics all print - F1 is in place), the
   P40 read-speed arms at 8K/32K/128K, and mortar's HIP arms (`SAGUARO_DENSE_MMQ` on/off/skip).
2. **A CUDA / HIP build** to compile-verify `gemm.cu` (the SKIP knob's C++ from step 3 - unchanged by this pass; no
   `nvcc`/`hipcc` in this worktree, so it is verified here by reading, the `g++` host test and the
   `check_pre75`/`check_hip_compat` source scans).
3. The PR's own not-tested list: other models (Qwen3.8-Flash-Next shares the engine), a mixed card pair, images,
   and a P100 (which keeps the FP16 route).

## Rules checked

- **No GPU run**: no CUDA/HIP test binary, no engine, no `nvidia-smi` (never invoked).  Only CPU work: the
  plan-named scans/tests re-run one at a time, `py_compile`, `g++`-compiled host tests, dry-runs, and the synthetic
  compare/set checks above.
- **Stayed inside the worktree**: relative paths only; nothing read, listed or written outside it (no `/tmp`, no
  `/opt/llm` - the venv python was not needed, system `python3` ran everything - no other `/data/llm` folder).
  Temp files under `scratch/` (gitignored): `f1_check.py`, `f2_check.py`, `fake-cfg.json`, `fake-model/`,
  `f1-ref/`, `f1-off/`, `f1-on/`, `f1-plain/`, `f1.json`, `f2-run/`, `mmq_dense_skip_fixpass`.
- **`serve/qfn_engine.py` untouched**: the fix pass changed no Python engine file (kl.py and the generator are
  tools, not the engine; no env name was added, so the generated `serve/env_switches.py` needed no regeneration -
  `gen_env_switch_table.py --check` confirms).
- **Commits**: one per step that changes files (`acbc64ef37` F1, `18f794a8bd` F2, `b400f3b615` the report, this
  one); `git add` named only the changed files (never `-A`); no `Co-Authored-By` / `Claude-Session` /
  `Assisted-by` lines.  No code commit carries a report change and vice versa.
- **No sub-agents**; **no `cd`**, **no `git stash`**, **no `pkill -f` / `pgrep -f`**; **unattended** - no question
  asked, every step decided and carried through to this committed report.
- **Rules checked: none touched** (no SPEC rule applies to a KL-metric column, a derived prompt set and report
  text).