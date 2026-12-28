# SECOND-LOOKS-142 - five finished branches, a second independent look

Settled when the branches were merged for 1.4.1-rc2: the DIVERGENCE.md entry (1), the copy constructors (2, fault 4),
`other_conv` (3: it needed the fix, not a comment - the same tokens with another picture and a checkpoint before the
picture left the old conversation unsaved), the MiB wording and the help text (5). Branch 4 came after its
fix: the tests read the new log lines, and docs/SETTINGS.md has the switch (4, F1 and F3).

Read-only job (PLAN-second-looks-142.md): each branch's diff read as a new reviewer, base `057406de07` (B4's base is
`b79ab97ab7`), against `saguaro/q1-int-141k`. No build, no test run, no card run (the plan's own rule); the branches'
reports/reviews were read only after the diff. No branch carries its PLAN file in the tree, so "what its PLAN asks"
was judged from each branch's commit messages and its own REPORT; where a review restates the plan's items (B2, B5)
that table was used. B3 and B4 carry no REVIEW-RESULT.md.

| Branch | Verdict | One line |
| --- | --- | --- |
| saguaro/q1-host-honest-141 | MERGE (nits) | both points do what they say; tests decisive |
| saguaro/q1-gl-grow-fail-141 | MERGE | the fix is right; its test is shown to fail without it |
| saguaro/q1-replaced-picture-slot-141 | MERGE | correct, safe-direction for every other caller; no review on the branch |
| saguaro/q1-host-wait-shortfall-142 | FIX FIRST | the log-wording commit breaks two serve/test_model_host.py assertions; no REPORT, no review, switch undocumented |
| saguaro/q1-gates-small-141 | MERGE (nits) | all three points done; one wording nit the review missed |

## 1. q1-host-honest-141 - MERGE (nits)

Does what its commits ask: `serve/server.py:4990-5000` raises (a 400) naming `logprobs` / `top_logprobs` when the
engine reports none or fewer alternatives, and `serve/model_host.py:415-418` refuses the same before any `bgen`; a
CPU-only build with `--devices` named stops at start past the 256 MiB test allowance (`cpu_only_devices_refusal`,
`app/model_host/host_main.cpp:48-62`, wired at :753-761).

Faults (the first five the branch's review also named): `docs/DIVERGENCE.md:684-687` still says engines without
logprobs "answer instead of failing" - reversed here, not updated; `host_main.cpp:47` the 256 MiB allowance is a size
heuristic (a real sub-256 MiB pack with `--devices` on a CPU-only build is still served; disclosed);
`host_main.cpp:701-733` `--plan` / `--describe` are exempt - defensible (diagnostics), but "stop at start" does not
spell it out; `host_main.cpp:310-312` a settings file's `"devices": []` sets `devices_given` with an empty list, so
the refusal would name no device (cosmetic); `app/model_host/tests/host_devices_test.cpp` covers the helper and a
`--describe` toy run, not the serve-mode fatal end to end (no CPU-only pack available).

Test fails without the fix: yes. `serve/test_logprobs.py` `Api.test_refused` now asserts 400 where the old code
answered 200 (the report re-ran it against the restored old block); the new `serve/test_model_host.py` test would hit
`AttributeError` past the missing guard instead of the named `ValueError`; the two un-skipped `test_hy4_frontend`
tests assert the 400. Non-users: GPU builds unchanged (`device_backed()` -> `{}`); no `logprobs` ask unchanged. One
visible change for everyone: a client that always sends `logprobs: true` against a QFN / model-host engine now gets a
400 - the deliberate reversal the manager asked for (ref/FOLLOWUPS-141.md:33), and the old code's reason ("would break
clients that always ask") is what DIVERGENCE.md:684 recorded.

The review missed: (a) `serve/model_host.py:415` runs before the `alive()` check at :419, so a dead host plus a
logprobs ask reports the logprobs error, not "host gone" (cosmetic ordering); (b) the Responses API -
`serve/responses.py:284-285` normalizes `include: ["message.output_text.logprobs"]` into `logprobs=True`, so
`/v1/responses` on a QFN / model-host engine 400s too; the review's "left for the manager" names only clients that
always ask, not this route.

## 2. q1-gl-grow-fail-141 - MERGE

Does what its plan (as its review's table restates it) asks: alloc-before-free in
`models/glimmer/glm_devbuf.hpp:19-25`; `p[]` re-pointed per buffer and `cap` advanced only when all hold in
`glm_work.hpp:146-157`; `ws_gen` bumped before any allocation in `glm_model.cpp:2191-2198`; nemochonk checked by
reading and genuinely clean (`nc_dev.cpp:315-320`, `nc_state.cpp:347-352`, verified here).

Faults: (1) peak workspace during a grow is old+new, so on a tight card the failure threshold moved - it fails safely
(old cap kept), but a growth that fit before can now refuse (the review's accepted nit); (2) the `ensure_lanes`
`ws_gen` reorder is verified by reading only - `glm_grow_fail_test` does not cover it; (3) `WorkT::owned` advances
`cap` before `host(m)` (pre-existing, the review's nit); (4) `DevBufT` / `WorkT` keep an implicit copy constructor
next to a user-declared destructor: copying one double-frees. The old `DevBuf` had the same exposure, but the new
headers publish the API and nothing guards it.

Test fails without the fix: yes - the reviewer reproduced 28 of 263 checks failing with the free-first growth
restored, and `FailAlloc` tracks live pointers, so a dangling `p[]` or a double free is caught, not just a wrong
value. Non-users: the success path allocates the same buffers at the same sizes; only the alloc/free order inside
`ensure` / `host` differs, so output is unchanged; no switch needed (a bug fix). The review missed: fault (4), and
that the failing-allocator test exercises `FailAlloc` for both the device and pinned roles - the production
`GlmDevAlloc` / `GlmPinnedAlloc` pairing is never exercised under a refusal (minor; the trait is the only difference).
Its BLOCKED.md (sm_61 needs CUDA 12.x, absent here) is a toolchain gap, correctly filed, not a code fault.

## 3. q1-replaced-picture-slot-141 - MERGE (no review on the branch)

Does what its commits and REPORT ask: continuation is tokens AND pictures - `slot_persist.hpp:30-40` adds the
held/incoming key lists and gates on `admit_pics::state_matches`; the admission gate `generate.cpp:20882-20889` and
`persist_slot` (`:19245-19262`, passed `&j.imgs` at :20888) save a slot whose picture key differs even when the
placeholder tokens match - the fault ref/FOLLOWUPS-141.md:131 named.

Faults: (1) `include/saguaro/program/slot_persist.hpp` (the Maya/ik2 port) stays token-only - disclosed in the report;
ik2's `--parallel` has no pictures, acceptable, but the two copies now differ; (2) picture slots stay excluded from
`others` (`generate.cpp:19253-19257`), so a picture slot's conversation is saved even when another picture slot holds
the same conversation - over-saving, pre-existing and deliberate per the comment there.

Test fails without the fix: yes - the new signature does not compile against the old header, and the report re-ran the
token-only reduction with 5 of the new checks failing; the new cases (same tokens / other picture, text replacing
picture, picture past the shared prefix) pin the fault. Non-users: text-only chats hold no keys on either side and
`state_matches({}, {}, L)` is true - identical decisions. Every other `persist_slot` caller passes `next = {}` and no
keys: `slot_ids_continue({}, held)` was false before and is false after, so their saves are unchanged (all ten call
sites checked, `generate.cpp:19326-29006`). Missed: there is no REVIEW-RESULT.md on this branch, so the plan's
comparison step has no object here. From my own read: `j.other_conv` (`generate.cpp:20879`) still uses the token-only
`slot_ids_continue`, safe only because `from_at` is set through `own_pics`-checked checkpoints (`:20876-20878`) -
worth a comment, not a fix.

## 4. q1-host-wait-shortfall-142 - FIX FIRST

The switch itself is done and tested: `SAGUARO_HOST_WAIT_ON_SHORTFALL` (`host_main.cpp:931-934`, one load line, off by
default) makes `hold()` return before the stuck-clock end (`host_loop.cpp:558`), and `host_loop_test`'s
`wait_shortfall_cases` would fail without it (the answers end "memory" past the 60 ms stuck clock; the checks assert
no end). Faults, first one real:
- **F1 (breaks the suite):** `9e94366b78` rewrote the host's give / take-back log lines (`host_plan.hpp:462-464`,
  `:481-482`: "the %s gave way/took back ... MiB" became "mem.give owner=... bytes=... for_conv=...") but did not update
  `serve/test_model_host.py:984` (`r"card 1: the expert cache gave way [\d.]+ MiB"`) and `:996` (the "took back" twin).
  Concrete failure: the fake-card test runs the host with `MODEL_HOST_TEST_FAKE_CARDS=2`, its log now carries `card 1:
  mem.give owner=expert cache ...`, and both `assertRegex` calls fail. Nothing else in the tree parses the old wording
  (checked tools/, bench/, serve/ - the ik2 "expert tier gave way" lines are another engine's).
- **F2:** no REPORT, no REVIEW-RESULT.md, no plan in the tree, while the test comment cites
  "host-wait-shortfall-142 step 9" - a plan existed and was never committed; the house rule (report per job, review to
  compare) is unmet and this second look had nothing to check against.
- **F3 (nit):** the new switch is documented nowhere - `docs/SETTINGS.md` lists the host's other `SAGUARO_*`
  switches and was not touched.

Test fails without the fix: for the switch, yes (above). For the log-wording commit, no test would have failed without
it - the change is unprotected, and instead it broke the two assertions above. Non-users: with the switch off,
`hold()` is unchanged; but the log wording change is unconditional, so anyone reading or grepping host logs sees a new
format.

## 5. q1-gates-small-141 - MERGE (nits)

Does what its plan (as its review's table restates it) asks: plain-fact needle plus miss diagnosis in
`tools/qwen4/long_ctx_check.py` (save + print + one live retry :424-441, one fresh-server retry :444-461, refusal-vs-
lost-context in the FAIL line, miss stays a FAIL); docker data-folder room check + `--skip` in
`tools/old_compiler_check.py:129-172, 294-299` (exit 4 SKIPPED never PASS, exit 5 disk full) wired through
`tools/release_gate.py:3001-3020`; "disk full at <path>" ahead of the card hold in `release_gate.py:646-652, 851, 875`
and `p3_exit.py:662-668`.

Faults: (1) `long_ctx_check.py:371-373` - `REFUSAL_RE` counts "don't know" as a refusal while the test fixture "I do
not know." does not match, so the naming can flip on punctuation (the review's nit 1; FAIL behaviour unaffected); (2)
the fresh-server retry fires on a live-retry `finish=length` verdict too, and not on a live transport error (the
review's nit 2; diagnosis-only); (3) `release_gate.py:381-388` `disk_full_message()` pins "MiB free" but
`_save_room_block`'s shell (`:851`) echoes "$GATE_FREE_KB KiB free" while `save_room_precheck` (`:875`) converts to
MiB - the same feature's two blocks disagree on units, and only the MiB one is tested (`test_release_gate.py:1192`
asserts "MiB free" on real bash output; the KiB block's number is unpinned); (4) an incidental re-indent of the
`--keep-work` help text (`release_gate.py:2886-2889`).

Test fails without the fix: yes for all three points - the new tests pin the plant wording, the save/print/retry
sequence, the exit-4/5 mapping, and the "disk full at" wording and its order before `GATE_HOLD_TOKEN`
(`test_release_gate.py:1129-1131`); the review re-ran all four suites (43/16/221/95, OK). Non-users: `--skip-old-
compiler` / `--skip` default off; the room check runs only before building a missing image; `_prod_wrap` only moves
the room check ahead of the hold blocks, so a host with room runs the same blocks in the same order otherwise. The
review missed: fault (3), the KiB/MiB disagreement between the two generated blocks - its nits 1-5 do not name it.

## Left to the manager (nothing was built or run here, per the plan)

- B4: fix F1 (update the two `serve/test_model_host.py` regexes to the new wording, or revert the wording
  change), then run `serve.test_model_host`; commit the plan/report the house rule asks for (F2).
- B1/B2/B3: their own reports list the card runs (30B `--devices 0` on CUDA and HIP builds; a live Glimmer
  growth refusal; two same-size-different-picture chats with `--session-dir`). B2's sm_61 half stays blocked on a CUDA
  12.x host (its BLOCKED.md).
- B5: a live needle miss on a real server, and the room check against a real docker daemon.
- HIP/CUDA: no build was run for this job (the plan is read-only). Of the five diffs, only B2
  (`models/glimmer/*`) and B3 (`engines/qfn/*`) touch GPU-compiled files; their own reports and reviews already ran the
  HIP syntax sweep clean (B2's reviewer, B3's report) and B2's reviewer built sm_75. B1, B4, B5 touch no HIP/CUDA source
  (B1's report ran a clean sweep and an sm_75 build; B4 is host code; B5 is Python only).

