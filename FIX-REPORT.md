# FIX-REPORT.md - REVIEW-RESULT.md's findings, fixed (bf16-kl-harness)

Review: REVIEW-RESULT.md (verdict FIX-FIRST: M1 the no-safetensors guard is a dead branch, M2 the BF16
closeness ranking crowns a run with zero scored positions, L1 a silently-ignoring `logits_to_keep` writes a
wrong reference, L2 not crash-safe, N1 `--cap` accepts negatives, O1/O2 observations). This run fixed **every
finding, one commit each**: M1 `b6bce22431`, M2 `69d3a95c7f`, L1 `1604de038c`, L2 `859a48e23e`, N1
`6ed5768620`; the two observations are recorded below as no-change. Everything CPU-only, inside this worktree:
no GPU, no engine, no CUDA/HIP binary, no `nvidia-smi`; temp files and test output under `scratch/` (gitignored).
The plan names no test modules, so none were run (the house convention); the verifications below are the review's
own probes re-run plus a new stubbed-torch CPU test (`scratch/fix_l1l2_test.py`, gitignored) for L1/L2.

## M1 - the "no safetensors" guard was a dead branch - FIXED

Commit `b6bce22431` (`tools/qfn/bf16_ref.py` + the REPORT line the review flagged).

* `model_check`'s guard was `if not idx and not shards:` with `idx` a `pathlib.Path` - always truthy - so the
  branch never fired and a config-only model dir passed the pre-flight check, then failed deep inside
  `from_pretrained` instead of stopping with the source note. Now `if not idx.exists() and not shards:`.
* Verified (the review's own probe, re-run): `--dry-run --model scratch/review-noshards` (a dir holding only
  config.json) prints `no safetensors (no model.safetensors.index.json, no *.safetensors)` + the source note,
  rc 1; a dir with a shard (`scratch/m1-ok`) still passes, rc 0. The plan's requirement - "stops with the source
  note when the files are absent" - now holds for both absence shapes (nosuchdir already worked).
* REPORT-bf16-kl-harness.md's dry-run test line (the review: "contradicted by this run") corrected in the same
  commit: it now says the config-only case was verified after the M1 fix, naming the dead-branch cause.

## M2 - the BF16 closeness ranking put a zero-scored run first - FIXED

Commit `69d3a95c7f` (`tools/qfn/kl.py`).

* `compare`'s BF16 ranking sorted on `(ALL kl, -ALL top1)`; a run whose prompts all errored (or whose positions
  do not intersect the reference) yields `ALL` with `n = 0` and `kl = sum([])/max(n,1) = 0.0`, which sorts as
  the closest possible run to BF16 - the ranking is this feature's answer to the plan's question, so it must not
  crown a dead run (the old RULE path at least FAILed it on top-1 0%).
* Fix, per the review's first option: only runs with `ALL["positions"] > 0` are ranked; the rest print after
  the ranking, explicitly marked `no positions scored against the reference - not ranked (its prompts all failed
  or none intersects the reference's)`. The header comment records the rule.
* Verified: the review's fake dead run (`scratch/review-emptyrun`) against the smoke BF16 reference
  (`scratch/smoke_ref`) now ranks below and marked after the real run (`scratch/smoke_run`, KL 0.001864) -
  previously it printed first with `KL 0.000000 p99 nan top1 0.00%`. The non-BF16 path is untouched:
  `compare smoke_plain smoke_run` still prints the PASS rule and the same FAIL verdict as before.

## L1 - a silently-ignoring `logits_to_keep` would write a wrong reference - FIXED

Commit `1604de038c` (`tools/qfn/bf16_ref.py`).

* After the forward (both the `logits_to_keep` path and the full-logits fallback, whose slice is always
  `keep` rows), `cmd_ref` now checks `logits.shape[1] == keep` and fails loudly otherwise: a modeling class
  that accepts and silently ignores the kwarg (`**kwargs`) returns the prompt's `n` rows, and the loop would
  have written `rows[0..cap-1]` - the prompt's HEAD - while labeling them `pos = n - keep + t` with targets
  `ids[pos+1]`, a reference `compare` cannot catch (it checks only target equality, and both sides write the
  same target ids).
* Verified with a stubbed-torch CPU test (`scratch/fix_l1l2_test.py`, real numpy, fake `torch`/`transformers`
  modules, tiny synthetic set `scratch/fix-l1l2-set.json` so ids fit the fake 512-vocab): a fake model ignoring
  the kwarg exits with the loud message and writes no rows; a fake model honoring it completes, and
  `kl.py compare` reads its output directory back (KL 0.000000 against itself, rc 0). The `TypeError` fallback
  (a transformers without the kwarg) is unchanged - the review marked it wasteful but correct.

## L2 - not crash-safe: a mid-run failure left a half-written "reference" - FIXED

Commit `859a48e23e` (`tools/qfn/bf16_ref.py`).

* Per the review's suggestion, meta.json is now written **first** (before the first forward), marked
  `"partial": true`, re-written after every prompt, and finalized at the end (`partial` removed, `total_s`
  added). A crash mid-run (e.g. OOM on the 29 GB fallback logits) now leaves a directory whose meta.json
  describes exactly what its logpos.tsv and `first.<k>` files hold - and since `read_run` slices rows by
  meta's `first_line`/`end_line`, that directory is readable for the prompts that did complete instead of
  looking like a finished reference while being unreadable. The header comment records the scheme.
* Verified (same stubbed-torch test): a simulated OOM on prompt 2 leaves meta.json marked `partial` listing
  only prompt 1, 3 rows in logpos.tsv, `first.0` present and `first.1` absent; a completed run's meta.json has
  no `partial` and compares cleanly through `kl.py compare`. The review's `fail()` parallel (kl.py's `cmd_run`)
  is not needed here: the marker + incremental rewrite covers the crash window without a signal handler.

## N1 - `--cap` accepts negatives - FIXED

Commit `6ed5768620` (`tools/qfn/bf16_ref.py`).

* `main()` now rejects `--cap < 0` with `ap.error("--cap must be >= 0")` before any work: a negative was
  truthy, gave `keep <= 0` and an empty `range(cap)` - undefined `logits_to_keep` behaviour in transformers.
* Verified: `--cap -5` exits 2 with the error; `--cap 0` still parses (falsy, means "no cap") and reaches the
  model check as before.

## O1 - the credited license file is not in the repo - NO CHANGE (observation)

The review notes `ref/scoria-LICENSE`, `ref/scoria-DESIGN.md` and `ref/scoria-ref_*.py` are excluded from git by
the shared `.git/info/exclude` and exist on this box only - the house convention (PLAN, REVIEW-BRIEF and
FIX-REPORT.md are excluded the same way; prior FIX-REPORTs record the same), and the plan's requirement is
credit "in commit messages", which the branch's three commits all carry (the review verified: grep clean). Nothing to change in
the tree; a merge to a box without the shared exclude will simply lack the ref/ copies, as every prior branch's
merge did.

## O2 - report accuracy otherwise good - NO CHANGE (observation)

The review verified the remaining report claims on CPU and found nothing to correct beyond M1's line (fixed
above); its own two-run ranking check (smoke_run2 above smoke_run) is consistent with the M2 fix - both runs
score positions, so both are ranked, closest-first as before.

## GPU tests owed to the manager (none run here)

Unchanged from REPORT-bf16-kl-harness.md's list, with the review's two blockers now cleared (M1 fixed, so the
probe's model check is real; M2 fixed, so the ranking cannot crown a dead run):

1. First real reference generation on mangonel: probe (`--only yaml-config --cap 100`) then the full set
   (CPU, on the box with the ~70 GB checkpoint) - settles the runtime estimate; the L1 guard and L2's partial
   marker make a bad run there self-announcing.
2. Engine arms: `kl.py run` per kernel/quant under comparison (GPU), then `kl.py compare <bf16-ref> <runs...>`
   - the ranking is the plan's answer; a dead arm now prints marked instead of first.
3. First-real-compare confirmation that a run's `first.N` is the after-the-whole-prompt row
   (REPORT-bf16-kl-harness.md:107-110).

Force-added past the shared info/exclude that names FIX-REPORT.md, the house way; named-path commits, no
attribution lines, no sub-agents, no questions asked; relative paths only, no cd, no git stash, no git add -A.