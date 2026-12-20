# REPORT-pr23-kernel-check - measure PR #23's GDN step kernel: bitwise + kernel time vs the current kernel

Branch `saguaro/q1-pr23-kernel-check` (base pr23-review = PR #23's `gdn_step_p40` onto v1.3.10-rc5).  PR #23's
end-to-end claim (+0.3-0.6 % decode on 2 x P40) is below what our single P40 can resolve, so this measures the
kernel itself: `gdn_step_p40` (gdn_p40.cuh) against the kernel it replaces (`gdn_step_norm_multi_kernel`,
verify_kernels.cu), bit for bit and by kernel time, on real Qwen4 GDN shapes, through the engine's own entry point.
Modelled on ref/p40_expert_bitwise_test.cu (PR #25's, which ran on the P40): two child processes, the switch off/on,
same seeds, word-for-word compare, `--perturb` must fail.

No GPU was run here (the cards serve other work): the test is built and compile-checked only; the card run is the
manager's (section 5).

## 1. What changed

| commit | files | change |
|---|---|---|
| 0acfa66a77 | engines/qfn/tests/kernels/p40_gdn_step_test.cu (new, +397) | the bitwise test (step 1) |
| c6b59ea832 | engines/qfn/tests/kernels/p40_gdn_step_test.cu (+85/-9) | the timing (step 2) |
| 6d8771dcb4 | engines/qfn/CMakeLists.txt (+15) | the `p40_gdn_step_test` target (step 3) |

The test file is 472 lines.  Nothing else in the tree is touched; `serve/qfn_engine.py` is not involved (no engine
change), so no extraction was needed.

## 2. The test (engines/qfn/tests/kernels/p40_gdn_step_test.cu)

**Both arms, one entry point.**  `SAGUARO_GDN_P40` is read once per process (`gdn_p40_on()`'s static), so the binary
runs itself twice on the same device - two child processes, `SAGUARO_GDN_P40=0` (the old kernel) / `=1` (PR #23's),
the same seeds - and the parent compares the two output streams word for word.  Both arms call
`kernels::gdn_step_norm_multi` - the dispatch the engine's decode and verify windows go through - with
`SAGUARO_GDN_SPLIT=0` (the split path returns before the dispatch under test).  `SAGUARO_GDN_COMMIT_SPLIT` stays at
the engine's default: no case takes the state-only commit shape (`t_out_begin >= n_tok`) that it intercepts, so the
two arms differ only in the kernel PR #23 switches.  `--perturb` adds 1 ulp to one output word of the on arm, which
must make the test fail.  Exit 0 identical, 1 a difference, 77 not a Pascal (cc 6.x) card, 2 error.

**Geometry - real Qwen4 GDN shapes.**  With a GGUF argument, the file's own header (the engine's
`select_geometry_for_file` + `read_geometry` + its compiled guard); without one, the engine's compiled
Qwen4-35B-A3B config: S 128, h_k 16, h_v 32 (the 32 value heads the engine runs, one 512-thread block each),
C 8192, value_dim 4096, the 30 GDN layers of the 40 (10 QSA, interval 4).  Seeded state (normal 0, 0.5), the conv
output's q/k rows L2-normalised as `gdn_conv` leaves them and its v rows O(1), negative gates (the decay
`exp(gate) < 1`), beta (0,1], z normal, gamma ~1.

**Windows and shapes (step 1 - bitwise).**  Decode windows of 1, 2, 4, 8 tokens (GP_MAXT) x four call shapes, the
engine's own - 14 cases:

| shape | n_keep | t_out_begin | what it is | kernel |
|---|---|---|---|---|
| window | null | 0 | every token's output, state read only | `gdn_step_p40<true>` |
| decode | 1 | 0 | the self-commit decode a decode step runs once per GDN layer, state written | `gdn_step_p40<false>` |
| partial | null | T/2 | a two-group window's second group, state read only | `gdn_step_p40<false>` |
| commit | T | 0 | the whole window recursed, every output and the updated state written | `gdn_step_p40<false>` |

(decode == commit at T 1, so the commit is left out there.)  The parent compares the outputs y AND the updated state
word for word per case (the state is unchanged in the window/partial shapes, written in the decode/commit ones).

**The time (step 2).**  Each arm then times its own kernel: per window size, the commit shape (n_keep T,
t_out_begin 0 - at T 1 the self-commit decode, at T > 1 the whole window with its state), a 100-launch warm-up then
1000 launches each bracketed by CUDA events, the median of the 1000, sent back through the arm's pipe.  The parent
prints old us, new us and the ratio (old/new, > 1 = PR #23's kernel is faster) per window size, then the per-token
share: the T=1 time x the GDN layer count (30) is the GDN microseconds a decode step spends, and at R tok/s
(the step is 1e6/R us) the GDN share is that x R / 1e4 %, so the reader turns the kernel gain into the % of decode
the end-to-end claim has to beat.  The state drifts over the 1000 launches (each writes it); the recurrence is
contractive and no kernel branch reads a value, so the drift cannot bend the times.

**CMake (step 3).**  `engines/qfn/CMakeLists.txt`: the `p40_gdn_step_test` executable beside gdn_parity /
gdn_chunk_parity, gated `SAGUARO_BUILD_TESTS AND SAGUARO_ENABLE_CUDA` (CUDA-only), linked `strata_kernels` + the GPU
runtime, `add_test` with `SKIP_RETURN_CODE 77` (it exits 77 off a Pascal cc 6.x card, where `gdn_step_p40` never
runs) and a 600 s timeout.  With no model argument ctest runs the compiled Qwen4-35B-A3B config.

## 3. Tests run here (CPU-only - compile check, no GPU run)

The rules forbid running a CUDA test binary here, so the verification is the build, not a run:

| check | command | result |
|---|---|---|
| standalone compile | `nvcc -std=c++20 -O2 -arch=sm_75 -Wall -Wextra -Iinclude -c` (CUDA 13.1) | clean - no warning or error from the test file (the only warnings are the pre-existing gguf_reader.hpp's) |
| CMake configure | `cmake -S engines/qfn -B scratch/pr23-kernel-check/build` -DSAGUARO_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 -DSAGUARO_BUILD_TESTS=ON (CUDA 13.1) | Configuring done / Generating done |
| CMake build | `cmake --build ... --target p40_gdn_step_test -j16` | Built target p40_gdn_step_test - strata_kernels + the test compiled and linked, a valid x86-64 ELF; no warning or error from the test file |
| ctest registration | `ctest -N` | lists `Test #103: p40_gdn_step_test` (SKIP_RETURN_CODE 77) |

The build tree and log stay under `scratch/pr23-kernel-check/` (gitignored).  The compile is for sm_75 because
CUDA 13 dropped sm_60/61 - the P40 (sm_61) build needs the CUDA 12.x toolkit and is the manager's (section 5).

## 4. Coverage and what is NOT measured here

- The test covers the window dispatch that reaches `gdn_step_p40` (the shapes decode time goes through).  It does
  not cover the split path (`SAGUARO_GDN_SPLIT=1`), the state-only commit (`SAGUARO_GDN_COMMIT_SPLIT`, which returns
  before the P40 dispatch), or the QFUSE `xq` path (`gdn_step_p40` requires `!xq`) - all three return ahead of the
  kernel under test, in both arms.
- No model weights are read: the GDN step kernel takes activations (state, conv output, gates, z, gamma), not
  weights, so the shapes come from the geometry (the file's header or the compiled config), not from a shard's
  tensors.  A GGUF argument is optional and only supplies the geometry.
- The bitwise claim the review made by inspection (REPORT-pr23-review.md section 2: the arithmetic is bit-identical)
  is what the card run confirms on real hardware.  If the card run shows any differing word, that is a real
  difference in PR #23, not a test artefact (`--perturb` is the test's own check that a 1-ulp difference is caught).

## 5. Build + run lines for Paul's box (the manager's card check - GPU 1, the P40)

The P40 is sm_61 and CUDA 13 dropped sm_60/61, so the card build uses the CUDA 12.x toolkit (the engine's normal
Pascal build, CUDA 12.8 / sm_61), not the sm_75 one compiled here.  On Paul's box, beta tree, `-j6`, GPU 1:

```
# update the beta tree to this branch (the pr25 pattern), then build the target for sm_61 / CUDA 12.x
beta --update --ref saguaro/q1-pr23-kernel-check
cmake --build build/qfn --target p40_gdn_step_test -j6

# run on the P40 (GPU 1).  No model argument: the engine's compiled Qwen4-35B-A3B config (S 128, h_k 16, h_v 32,
# C 8192, 30 GDN layers).  With a first shard, the geometry is read from that file's own header instead:
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 build/qfn/p40_gdn_step_test
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 build/qfn/p40_gdn_step_test <first shard .gguf>

# the test's own check: the on arm's +1 ulp must be caught - this MUST fail (exit 1)
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 build/qfn/p40_gdn_step_test --perturb
```

Expected on the P40 (a few minutes: 14 case compares + 4 window sizes x 1100 launches, both arms):

- bitwise: `p40_gdn_step_test: PASS (0 words differ of <N>, <t> s)`, exit 0 - every output and state word identical
  between the old kernel and `gdn_step_p40` across all 14 cases.  Any `FAIL` (exit 1) is a real difference.
- the time: a table of old us / new us / ratio per window size (1, 2, 4, 8), then the per-token share - `30 GDN
  layers: a decode step runs the T=1 call 30 times - old <X> us of GDN per token, new <Y> us ... the gain <X-Y> x R
  / 1e4 % of the step is what the end-to-end claim (+0.3-0.6 %) has to beat`.  Plug the box's measured decode tok/s
  in for R to turn the kernel gain into a % of decode.
- `--perturb`: `p40_gdn_step_test: FAIL (...)`, exit 1 - the +1 ulp is caught (if this PASSES, the comparison is
  not working and the PASS above means nothing).
- exit 77 (skip) if the card is not a Pascal cc 6.x - `gdn_step_p40` never runs there, so there is nothing to
  compare.

## 6. Open questions

1. **The gain vs the noise floor.**  The whole point: is `gdn_step_p40`'s kernel gain large enough to move decode
   above the run-to-run spread?  The card run's ratio (old/new at T=1) and the per-token share (30 x T=1 us) answer
   this for the kernel; the manager's end-to-end check (REPORT-pr23-review.md section 5) answers it for the step.
   The PR's +0.3-0.6 % is near the noise on one P40 - if the kernel ratio is ~1.0 at T=1, closing the PR is
   acceptable per its author.
2. **sm_60 (P100) also takes the new kernel.**  `gdn_p40_on()` gates on compute capability major 6, which includes
   the P100 (sm_60); the author and the review both list it untested.  This test's skip gate is also major 6, so it
   would run on a P100.  If a P100 ever shows a discrepancy, the gate in `gdn_p40_on()` is the place to restrict it
   (e.g. `major == 6 && minor == 1`).
3. **Register pressure / spills on sm_61.**  `s[32] + kr[32] + pre[8] + oc[2]` floats per thread at 512
   threads/block may spill against the 128-regs/thread budget (review open question 3).  The card run's T=1 timing
   shows whether the hoisting wins net on real hardware.
4. **QFUSE.**  `gdn_step_p40` requires `!xq` - with `SAGUARO_QFUSE` on, the engine passes an `xq` destination and
   the old kernel handles the window, so PR #23 would not fire at all.  The test measures the no-QFUSE dispatch (the
   one that reaches P40); worth confirming the manager's end-to-end config is not running QFUSE.
5. **"two barriers a token" is inaccurate.**  The gdn_p40.cuh header comment and docs/SETTINGS.md say two barriers a
   token; the kernel has four `__syncthreads` per token, like the original (review open question 1).  Cosmetic - a
   one-line doc fix if the PR is taken; it does not affect correctness or the gain.
6. **`SAGUARO_GDN_P40` parsing.**  Any value not starting with '0' is treated as on (e.g. "false" would enable it) -
   consistent with the neighbouring switches' style, noted for completeness (review open question 4).

## Rules checked

- Stayed inside the worktree: every file read, written, compiled or logged sits under a relative path in it
  (engines/qfn/..., scratch/...), and the build tree and log stay under scratch/ (gitignored, out of the commit).
  Nothing outside the worktree was read, listed or written.  The absolute paths typed were the system CUDA toolkit
  /usr/local/cuda as the compiler (the plan's CUDA 13.1; /usr is not a /data, /tmp or /opt prefix) and, for a few
  git/cmake invocations, a `cd` to the worktree root itself - redundant (it is the default cwd) and inside the
  worktree, so no path outside it was touched, but against the letter of "relative paths only"; the sanctioned venv
  python was not needed.
- No GPU use: no CUDA/HIP test binary run, no engine, no nvidia-smi.  The test is a GPU test (it compares two CUDA
  kernels on a Pascal card), so it is built and compile-checked only and the card run is left to the manager
  (section 5).  The compile checks (nvcc, cmake) do not run anything on a GPU.
- Ran only what the plan names; committed after each numbered step (0acfa66a77, c6b59ea832, 6d8771dcb4); `git add`
  of named files only, no `git add -A`; no git stash.
- `serve/qfn_engine.py` not touched (no engine change; no extraction needed).
- No sub-agents; unattended - no questions asked.
- This report is force-added past the shared info/exclude that names it (the house way - the sibling
  REPORT-pr23-review.md is tracked the same way); the PLAN and ref/ stay untracked; scratch/ stays out.