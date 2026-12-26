# NC-SPLIT-REVIEW-142 - independent review of saguaro/q1-nc-split

Scope: commit 673cfdd619 (the shared expert's halves, NEMOCHONK_SHARED_SPLIT=1) against the merge-base
diff from saguaro/q1-int-141k. The other four commits in that range are the q1-nc-speed2 base
(ep_on by number, GV_STAGE=2, speed_ab --giveback, draft-width) and were not re-audited here.
Reading only: no build, no card run, no test run; line numbers are the branch version.

## Verdict: fix first

The split arithmetic and the switch-off path are sound, and the fake test would fail without the
change. But one allowed type crashes on every GPU build, and price() and bind() disagree whenever
residency is off, so the books that place the model can be wrong. Both are small fixes; neither
needs a card. The switch stays off until they land.

## Faults

1. **F16 shared expert crashes the first MoE step on CUDA/HIP.**
   `models/nemochonk/model/nc_place.hpp:76-78` allows F16 in `shared_cut()`, so
   `models/nemochonk/model/nc_model.cpp:966-980` splits an F16 `ffn_*_shexp.weight` and
   `NcShared::half` runs it through `ops::matmul` (`models/nemochonk/model/nc_split.hpp:161-166`).
   `models/nemochonk/model/nc_ops_gpu.cu:129` (`mm_type`) has no F16 case and `matmul` at
   `nc_ops_gpu.cu:368,396-398` throws "no device matmul for ggml type". Concrete case: a GGUF with
   F16 shared experts, two P2P cards, residency on, switch on - bind succeeds, first `moe_finish`
   throws. No published file in ref/gguf-headers-nemochonk.md uses F16 for shexp (Q8_0 / Q5_K /
   BF16), which is why the fake test passes: the CPU `matmul` falls back to `moe::dense_mm`, which
   handles F16. Fix: drop F16 from `shared_cut()` (whole expert, as Q5_K already falls back) or add
   an F16 GPU route.
2. **Residency off: price() books a split bind() never makes.**
   `nc_place.hpp:329-346` books `split_far` / `sp_*_rows` whenever the switch is on, with no
   residency or card-ok condition. `nc_model.cpp:964-968` splits only when
   `res = (opt_.residency && !b.mtp) || !card_ok`, and `nc_place.hpp:1023-1029` (`stage_need`)
   applies `split_far` whenever `c.pair_split`. Concrete case: `nemochonk_model_run` without
   `--vram-experts` on a 2xT4 pair with Q8_0 experts (`card_ok`): the owner is understated by the
   far half of every shexp and the partner overstated by the same, so a cut that fits the partner
   can OOM the owner at upload. The author lists this as a known limit (ref/SHARED-SPLIT.md:23-24)
   and notes the server / speed_ab always use residency - that does not cover this entry point.
   Fix: thread residency and the expert-type card-ok test into the booking, or refuse the switch
   when residency is off. `stage_split_pool_bytes` overbooks in the same case (safe direction only).
3. **The new fake test cannot see the Q8_0 path it exists to protect.**
   `models/nemochonk/tests/model_place_fake_test.cpp:611-668` uses the BF16 fixture (author:
   ref/SHARED-SPLIT.md:29), so Q8_0 row/column slicing at 34-byte blocks, the 128-byte down pad
   (`nc_place.hpp:69-73`), and the MMQ/MM route fallbacks are unexercised. It pins greedy argmax
   only (logit drift printed, not asserted) and checks `stage_weight_bytes` against `need.dense`,
   never `stage_split_pool_bytes` against `NcShared::init`'s pool sizes
   (`nc_split.hpp:132-135` vs `nc_place.hpp:1061-1079`). It would fail without the change (the
   per-card byte delta vs `need[1]-need[0]` goes to zero while `need` is priced with the switch
   on), but a Q8_0 slicing regression would pass it. Add a Q8_0-retyped fixture and a pool-bytes
   CHECK.
4. **`shared_cut` is not ffn/2, and the 256 claim is stale.** `nc_place.hpp:77`
   (`ffn / 64 * 32`) truncates: ffn=96 gives cut 32 / far 64, ffn=160 gives 64 / 96. Harmless -
   both ends are multiples of 32 and cover the range - but ref/SHARED-SPLIT.md:25-26 calls it
   ffn/2 and blames a 256-multiple grouped-read product; `moe_read_finish`
   (`nc_ops_gpu.cu:1161-1170`) no longer computes the shared expert when `shared` is set, and
   `NcShared::half` uses plain `ops::matmul`, where 256 only gates the MMQ fast path
   (`nc_ops_gpu.cu:321`). Doc fix; halves are unequal for ffn not a multiple of 64.
5. **The load log can claim a split that never happens.** `nc_model.cpp:727` prints
   `pair_split_on() && shared_split_on()`, while bind additionally requires residency, non-MTP,
   and `shared_cut > 0` (`nc_model.cpp:966-967`). A Q5_K shexp (UD-IQ2_XXS) or a residency-off run
   prints `SHARED_SPLIT 1` with no `NcShared`. The RULES log line must say what bind did.

## Checked and clean

- **Switch off:** `price()` skips the loop (`nc_place.hpp:329`), `fsh` is -1, `moe_make` gets
  `shared_on_card=true`, and `moe_back` / `moe_read_finish` take the identical `nullptr` paths in
  the identical order. Only the log line changes. `NcSplit::pool` becoming public is visibility
  only.
- **Other card classes:** single P40 and Metal (`dev::on_device()` false, so `pair_split_on()`
  false) never split. No HIP-specific code was added; `NcShared` reuses the `dev::` event/peer
  API and `ops::matmul` / `ffn_relu2_clamp` exactly as `NcSplit` does - inert on a single 9070,
  unmeasured on any HIP pair (not a listed target).
- **Memory lent out / recorded steps:** `NcShared::init`'s pool sizes match `price()`'s `sp_*`
  (`far_out+dim`, `own_out+dim`); pools are grow-only and read afresh per `run()`. Every
  `moe_finish` exit calls `finish()` once (`nc_model.cpp:2059, 2080`, and `back()` at 2083-2098),
  and the returned pool-3 pointer is consumed on the same stream before any other split runs.
  Expert parallel uses its own `EpFar` buffers, not these pools. Halves live in `W.bufs`, not the
  expert slabs, so a give-way / take-back leaves them standing. `moe_make` with
  `shared_on_card=false` zeroes the plan fields and `moe_buffers` alloc/copy skip zero bytes.
  `can_capture()` is still unconditionally false, so no captured graph can bake the pools or
  events today.
- **speed_ab --step-out/--step-in:** arm 0 writes, `--step-in` overwrites `ref.back()` with the
  file before comparing, so the off/on/on/off protocol measures against the first load as
  intended. (Passing both flags in one process would be nonsense; the protocol never does.)

## Missing before it can be on by default

1. Fix 1 and 2 above; then re-check the residency-off and F16 cases by bind, not by reading.
2. Fault 3's Q8_0 and pool-bytes tests, and a KL assertion (not just argmax) on the fake model.
3. The card run in ref/SHARED-SPLIT.md:34-37 (off/on/on/off, KL, 1- and 3-row ms) is claimed
   measured, but this review could not verify it; repeat it on a 2xT4 pair and 4xT4 and require
   the read to stay neutral. The claimed gain (22.6->22.2 ms, 36.2->34.8 ms) is small.
4. Before graph capture is ever enabled: add `shared_split_on()` / `sp_sh` presence to the
   `StepKey` (`nc_model.cpp:2666`) and invalidate on rebind; `finish()` skipped on an exception
   between `run()` and `finish()` (`nc_model.cpp:2056-2080`) should not be left to luck.
