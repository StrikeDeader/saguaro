# burst-edit — the plan's survey and design: what exists, what the prefill path can carry, and the exactness + A/B protocol

PLAN-burst-edit.md (Ken 12-06, for 1.3.5) asked for three things: (1) a survey of how QFN's prompt lookup finds
runs, the verify-window path, and whether the prefill path can verify N draft rows against the live K/V, written
up as a design (when to burst, row counts, the forward cursor, rollback cost, the interactions); (2) an exactness
bar — measure prefill-vs-decode token agreement on our kernels, and if not bit-exact, burst only where it matches
(or Ken decides the bar), DankAttn's caveat and all; (3) a card A/B of the agent-style edit set, burst on/off,
default off until it passes.

This document is step 1's survey and design, and carries steps 2 and 3's protocols. Steps 2 and 3 are card
measurements; under this run's rules nothing ran on a GPU, so both are handed to the manager here (§3, §4) with
the tooling committed beside them (`tools/card_tests/burst_edit_ab.py`, §4).

## 0. Lineage: what the tree already carries

The burst line landed in pieces before this plan file was picked up; this survey states what exists so the
design does not re-litigate it. All four switches default **off**, and with them off every path is byte-identical
(the reviewed contracts):

- **burst-a** (`SAGUARO_BURST_EDIT`, merged): the *trigger* and the *forward cursor*. `DraftPolicy` counts a
  streak of back-to-back full lookup windows (`kBurstStreak = 2`,
  `engines/qfn/include/saguaro_qfn/spec/draft_policy.hpp:96-108`); while the streak is up the suffix drafter's
  re-lock bonus lifts candidates the cursor can re-onto (`engines/qfn/include/saguaro_qfn/spec/suffix_drafter.hpp:45-64`,
  the body at `engines/qfn/src/spec/suffix_drafter.cpp:87-104`). The header states the provenance: "DankAttn's
  BurstEdit idea as the plan's design A gives it; no DankAttn code is ported".
- **burst-b / burst-b1** (`SAGUARO_BURST_WIDE`, merged): the *width*. The solo serial path's verify window may
  reach `kVerifyWideMaxT` (64, `engines/qfn/include/saguaro_qfn/kernels/verify_kernels.hpp:29`) instead of
  `kVerifyMaxT` (8, `:22`); the cap rule is `wide_window_cap()` (`engines/qfn/src/program/generate.cpp:3108-3123`:
  on, and not `--batch`, not `--pipeline-windows`, and `--spec >= 2`). The design and its measurements are
  `docs/design/burst-b.md` (the per-row K/V read study §1-2, the VRAM table §4, the exactness invariant §5).
- **burst-b2** (`SAGUARO_BURST_BET`, merged): the *AIMD bet* over the window's width during a burst
  (`engines/qfn/include/saguaro_qfn/spec/draft_policy.hpp:110-124`, the record in `docs/design/burst-b2.md` §2),
  armed with burst-a's streak in the solo loops only (`engines/qfn/src/program/generate.cpp:15662-15673` and the
  second loop's copy at `:29769-29776`). Its §4 records why the multi-query exact attention kernel (burst-b.md
  §3.7) was **not** written: the parity contract is bitwise against `qsa_decode_attn_batch`, whose partials are
  per (row, the row's own 64-cell chunk), and a union-chunked kernel cannot reproduce that grouping.
- The MTP tail refresh and the cost-aware window (`SAGUARO_SPEC_COST`, the calibrated prior `SAGUARO_SPEC_CAL`,
  the DraftRule blend `SAGUARO_SPEC_DRAFT_RULE`) are adjacent machinery the bet rides on; not burst's own.

What the plan asks that these pieces do **not** answer is its step 1's third clause — the *prefill path* — and
its steps 2-3. Those are this document's subject.

## 1. The survey

### 1.1 How QFN's prompt lookup finds runs

The lookup is the **suffix drafter** (`engines/qfn/src/spec/suffix_drafter.cpp`, the contract at
`engines/qfn/include/saguaro_qfn/spec/suffix_drafter.hpp`): a trigram index over the request's whole history. Every
trigram of the history maps to its `WAYS = 4` most recent end positions in a fixed-size open-addressing table
(`suffix_drafter.hpp:7-10`); a proposal hashes the current suffix, checks those candidates, extends each match
backwards up to `max_match` (the engine constructs it with 64: `generate.cpp:15659`), and takes the longest,
most-recent on ties (`suffix_drafter.cpp:77-110`). Below `min_match` it proposes nothing; the engine's
`--suffix-draft` (default 3, `generate.cpp:1045`) sets the floor.

The history is the request's prompt plus every token the verify windows accept: the serve loop resets it per
request and appends the prompt's ids (`generate.cpp:26753-26754`), then each accepted output token
(`:27361`, `:27870`; the bench loop's copy at `:29811-29812`, `:30092`). The plan's premise holds in this
design: Qwen4 tool calls carry file text unescaped, so a file read earlier in the session is already verbatim in
the history, and an edit request that re-emits the file is a long lookup run by construction — the drafter was
built for exactly this ("when the output quotes its input (edits, refactors, repeated code) the continuation is
usually exact", `suffix_drafter.hpp:3-5`).

`--lookup-chain` continues a lookup behind the MTP drafts (`propose_after`, `suffix_drafter.cpp:112-120`; the
policy's `chain()`, `draft_policy.hpp:44-50`), and other sources can register beside the request's own text
(`extra_draft_sources()`, `engines/qfn/include/saguaro_qfn/spec/draft_source.hpp:54-60` — the retrieval-store hook a
codebase or earlier-conversation source would use; none registers today).

The policy decides per round whether the lookup window beats the MTP window: expected committed tokens per ms
from learned acceptance (4 match-length buckets, decayed) at the measured round cost per width
(`draft_policy.hpp:1-15`). It only chooses which drafts to verify — the output is unchanged (`:15`, and the
contract every burst piece rests on, §5 of burst-b.md).

### 1.2 The verify-window path, and the rollback cost

The window is `Verifier` (`engines/qfn/src/core/verify.cpp`): T rows (the last accepted token + T-1 drafts) run
through the whole model as one window; the attention reads each row's own selected cells per row
(burst-b.md §1: `qsa_decode_attn_batch`'s grid has the query row as `blockIdx.z`, no cross-row K/V sharing);
the dense projections run as multi-column MMVQ in groups of 8 (burst-b.md §3.1, carried by burst-b1).

The round ends in a commit: `Verifier::commit(n_keep)` (`verify.cpp:4224-4306`) fills `h_commit_` with the kept
rows' positions (-1 for the rest) and launches the commit graph, which advances the sequence state — every GDN
layer's conv history and state, the QSA position and indexer tails, the PLE history (the graph's capture at
`verify.cpp:3173-3200`; the host-side PLE advance at `verify.cpp:4295-4300`) — by exactly `n_keep`.
**Rejected rows cost the round's compute and nothing else**: their K/V cells sit at positions the next round
overwrites, and no state advanced past them. That is the rollback cost on the decode side today: zero beyond
the wasted rows.

Verification is exact for any window width — the greedy tokens are identical on vs off (burst-b.md §5; the
copy-corpus simulation in `engines/qfn/src/spec/draft_policy_test.cpp` pins it for the bet, burst-b2.md §2).
The wide window's cost is reads, not correctness: a T-row window issues T × 4.006 MiB of K/V reads per QSA
layer at 100K context (burst-b.md §2's table), which is why the bet keeps wide windows rare and profitable-only.

### 1.3 The prefill path

`Prefill::run(tokens, n, pos0, err)` (`engines/qfn/include/saguaro_qfn/prefill/prefill.hpp:275-277`) reads positions
[pos0, pos0+n) in chunks of `chunk` tokens through all layers, "leaving the session state (GDN recurrence and
conv state, QSA KV pools and indexer, PLE history) where the token path would have left it" (`prefill.hpp:3-5`).
Per layer the projections are tensor-core GEMMs and "the recurrences walk the chunk inside one kernel"
(`prefill.hpp:6-8`). Per chunk, the `on_chunk` callback receives the chunk's final multi-stream residual rows
(device, `T × hc*n_embd`, valid until the next chunk) and the chunk's first position (`prefill.hpp:341-344`) —
the raw material a logits pass would need. The token path exists as the alternative: `--prefill 0` is the token
path (`generate.cpp:862`), and `--prefill-until P` batches only positions [0, P) and runs the rest of the prompt
through the token path teacher-forced, "so the logits of positions >= P — which depend on the batched state —
can be scored against the oracle at many positions" (`generate.cpp:892-895`) — the engine's own P5 validation
machinery, and the exact instrument §3's measurement needs.

The precedent for "the prefill path computing rows of known tokens and writing K/V" already exists:
`Prefill::draft_kv()` (`engines/qfn/src/prefill/prefill.cpp:2145-2328`, the contract at `prefill.hpp:118-125`)
builds the MTP drafter's K/V for prompt cells from the chunk's residual rows, through this path's GEMMs and its
idle scratch, in batches of up to its region's size. Its contract is the honest one to read twice: "Not
bit-identical to that pass (FP16 GEMMs instead of Q8_1 activations): the drafts may differ, never the target's
tokens' logits" (`prefill.hpp:121-122`). It also declines on shapes a burst would inherit: a ring K/V without
`SAGUARO_MTP_BATCH_RING`, a hybrid K/V, another device than the path's, missing drafter tensors
(`prefill.cpp:2162-2188`), and Metal ("the Metal window feeds the draft layer itself", `prefill.cpp:2148-2151`).

### 1.4 Can the prefill path verify N draft rows against the live K/V?

**The compute: yes. The commit: not today. The exactness: not for free.** Three costs, in order of hardness:

1. **No partial commit.** Prefill's state advance is all-or-nothing per chunk: the recurrences walk the chunk
   inside one kernel (`prefill.hpp:6-8`), and the design goal is that `run()` leaves the state where the token
   path would have left it *after all n tokens*. A burst that diverges at row `a` of `n` has computed the state
   at row `n`, and the state at row `a` was never stored anywhere. The K/V cells themselves are the easy part
   (absolute positions; the next real write overwrites them; the page table and the cell count rewind) — the
   hard part is the small per-layer recurrence/conv state, the indexer tails and the PLE history, which is
   exactly what the verify window's commit graph advances by `n_keep` on the decode side (`verify.cpp:3173`).
   The decode side can afford per-row rejection because its window computes rows *statelessly* against the live
   K/V and advances state in a separate graph; prefill fuses the two. The layer-pause machinery (P125j,
   `prefill.hpp:391-427`) is not it: it saves the chunk's residual rows and RE-READS the chunk from a saved
   layer, it does not roll a state back.
2. **Exactness.** The prompt path's GEMMs are not the decode path's arithmetic: the tree's own register records
   the prompt-side rounding switches as answer-changing under a KL gate (`docs/DIVERGENCE.md`'s QFN section —
   item 3's prompt-MMQ stack is the exact exception it had to prove, "Exact (KL 0, 0 flips)"; item 4's Turing
   scorer and item 10's BF16 tensor-core path and item 11's GDN chunked recurrence are all "Answer-changing
   (near-ties)" with KL/top-1 numbers). `draft_kv`'s own contract says its rows are not bit-identical to the
   drafter's pass. So verifying a copy burst on the prefill path can flip near-tie greedy tokens against the
   decode path's reference — DankAttn's caveat verbatim ("prefill vs decode GEMM reduction order can flip
   near-tie greedy tokens on high-divergence text"; their kernels are not batch-invariant either). §3 is the
   measurement that decides whether that is acceptable here.
3. **Contention.** The prefill buffers are borrowed from the expert cache and refilled after the read
   (`prefill.hpp:136-142`, `LoanRoom` at `:379`), and under `SAGUARO_PIPED_CONCURRENT` a prompt reads on a
   thread of its own while the slots' doorbells are served beside it (`generate.cpp:18350-18353`; the read
   "gives way to a waiting shorter request", `prefill.hpp:428-432`). A burst-c verify needs the loan back and
   the path idle; on a serving box that is a scheduling decision, not a given.

## 2. The design

### 2.1 Recommendation

**The merged decode-side line already is DankAttn's burst shape inside the exactness contract** — the trigger
(streak), the forward cursor (re-lock), the width (up to 64 rows), the profitability gate (the AIMD bet) — and
it changes no output at any width. The prefill path ("burst-c") would add value only past 64 rows (DankAttn
verified 32-256 at once) and only if §3's measurement clears the bar; until then it is not built. The order of
work is: run §3's exactness measurement and §4's A/B on the cards; grade the merged switches; decide burst-c
only on a passing measurement. Everything below is the design burst-c would carry if greenlit, so the decision
does not have to re-survey.

### 2.2 When to burst (run length threshold)

Today's trigger is behavioral (a streak of full lookup windows), not a run-length threshold — the policy's
`choose()` weighs expected tokens per ms per round. A burst-c keeps that gate and adds the proposal length:

- fire only when `burst_active()` (the streak is up: `draft_policy.hpp:108`), AND
- the lookup proposal is at least `kBurstPrefillMin` rows — DankAttn's floor was 32; the suffix drafter already
  proposes up to 64 (`generate.cpp:15659`), so 32 is inside today's reach with no drafter change, AND
- the prefill path is idle (the loan is not lent, no read in flight — §1.4's third cost) and the run is solo
  (§2.6).

Below the threshold the decode window carries the burst as today (the bet's widths rise to 64 on profitable
rounds). The threshold is a policy constant with a switch, classified in the repeatable-switch list like
burst-a's and burst-b2's were.

### 2.3 Row counts

One burst pass per proposal: `n = min(proposal length, kBurstPrefillMax)`, `kBurstPrefillMax` at DankAttn's
256 ceiling. The pass is one prefill chunk when `n <= chunk()` (the buffers' chunk, typically 1024-8192;
`prefill.hpp:139-142`), so a 256-row burst is a *small* chunk and pays the per-chunk fixed costs the big-chunk
economics hide: the host routing plan per MoE layer, the expert staging for a chunk below `stream_all_min`
(1024) tokens stages only the routed experts (`generate.cpp:867-870`) — on an agent card whose experts live in
RAM that is the dominant term, and the reason the A/B (§4) must measure tok/s per arm and not assume the width
pays. The window's own arena does not enter (burst-c rides the prefill buffers, not `Verifier`'s), but the
prefill buffers' loan must be out for the duration.

### 2.4 The forward cursor

Burst-a's cursor is the whole design here: `cursor_` is the history end of the last locked match
(`suffix_drafter.cpp:104`), and while the streak is up a candidate whose end sits just past the cursor (within
`kRelockWindow = 512`) scores the `+16` re-lock bonus (`suffix_drafter.cpp:87-101`), so after an edit the
lookup re-locks onto the unchanged text instead of a stale match. A burst-c consumes the same proposal stream:
after the accepted prefix commits, the next round's proposal re-locks past the divergence through the same
cursor — DankAttn's "forward cursor that relocks onto the unchanged text right after an edit" is already in the
tree, on the decode side, and needs no new machinery for burst-c. What burst-c adds is only the *position*
bookkeeping on the model side: the burst pass runs at the session's current position, and the accepted prefix
leaves the state as if exactly those rows had been decoded (§2.5).

### 2.5 Rollback cost

Decode side today: zero beyond the round's compute (§1.2). Burst-c's accepted prefix at divergence row `a` of
`n` must leave the state as if the token path had run `a` rows. Three options, in ascending cost:

- **(i) Re-run the accepted prefix through the token path** (`a` one-token rounds). Correct by construction
  (the token path IS the reference), but it re-pays `a` rounds of decode — the burst's gain survives only where
  `a` is large and the divergence early relative to `n`... which is backwards: the gain is per accepted row, and
  re-running them eats exactly the gain. Only viable as the *fallback* on a shape burst-c declines.
- **(ii) A burst-c commit graph**, the decode side's `commit(n_keep)` shape applied to prefill-written state:
  the K/V cells past the boundary are abandoned (overwritten by the next write), the counters (QSA position,
  page table high-water, indexer tails) rewind, and the per-layer recurrence state rewinds to the boundary.
  The counters and the K/V are cheap; the recurrence state is the problem — the chunk kernel never stored the
  state at row `a`.
- **(iii) Per-row recurrence checkpoints** inside the chunk kernel (the GDN conv/SSM state at every row of the
  chunk, `30 layers × (conv history + SSM state)` per chunk). This is the real new machinery: a kernel change
  in the recurrences' walk (`prefill.hpp:6-8`), memory proportional to chunk rows, and a parity contract per
  recurrence (the card test `gdn_rec_parity`'s 1e-4 band is the precedent, `docs/DIVERGENCE.md` QFN item 11).
  It also slows the common prefill (the checkpoints are written every chunk) unless gated to burst chunks only —
  which the burst decision cannot know in advance (the divergence is found after the pass). The honest reading:
  (iii) is an L, and (i)+(ii) without the recurrence rewind is not correct at all.

### 2.6 The interactions the plan names

- **MTP**: unaffected in shape — the MTP window stays at or below `kVerifyMaxT` (`generate.cpp:15649`:
  `S_mtp` never passes 8; `mtp.load refuses more`), burst rounds are lookup-carried, and a round after a wide
  window starts at one row with the lookup carrying it (`wide_skip`, `generate.cpp:27555-27557`, `:27931`).
  Burst-c replaces the *verify* of a long run, not the drafting: the lookup proposal is the draft; the MTP
  chain is not consulted inside a burst pass (its K/V is fed by `draft_kv` from the same residual rows and stays
  correct for the rounds after).
- **Batch slots**: burst stays solo-only, as burst-b1/b2 are (`wide_window_cap`'s `o.batch == 0`,
  `generate.cpp:3120`; the bet arms "in both solo loops only", burst-b2.md §2). The reason is stronger than
  habit: batched decode is not bit-identical to solo (`docs/DIVERGENCE.md` QFN item 5), and a burst-c pass
  reads the main session's prefill path while slots have their own sessions (`prefill.hpp:437-440`,
  `set_session`) — a slot's burst would contend with the loan the main read holds. The slot path's text drafters
  do carry burst-a's cursor today (`generate.cpp:16092`, `:16115`), so the re-lock reaches slots without the
  width.
- **Read-beside paths**: `SAGUARO_PIPED_CONCURRENT` (a prompt reads on its own thread while the slots decode,
  `generate.cpp:18350-18353`), the batched reads (`SAGUARO_BATCH_READS`, `prefill.hpp:298-300`) and the queued
  jobs (`PromptJob`, `prefill.hpp:58-108`) all keep the prefill path busy or the loan out. Burst-c's gate
  (§2.2) is exactly "the loan is back and no read is in flight"; while a read runs beside decode, bursts wait —
  the same rule the elastic-slot code already uses ("a card gives the slots room only while quiet ... no prompt
  read beside", `generate.cpp:18354-18356`).
- **K/V shapes**: burst-c inherits `draft_kv`'s declines — a ring (KV streaming) without `SAGUARO_MTP_BATCH_RING`,
  a hybrid K/V, Metal (`prefill.cpp:2148-2167`) — plus the wide window's own refusal (a geometry whose device
  plan cannot hold the rows × top-k, or a non-native expert layout, refuses at `Verifier::init`,
  `generate.cpp:3116-3118`). Decline = the decode window carries the burst as today.
- **Layer split**: `on_chunk` belongs on the last stage (`prefill.hpp:341-344`, `:451-458`); a burst pass on a
  split's stage chain is the queued-job shape, not the solo `run()` — out of scope for a first burst-c.

### 2.7 Change list if burst-c is greenlit (after §3 passes)

| # | piece | primary sites | effort |
| --- | --- | --- | --- |
| 1 | the burst decision (threshold + gates) in the solo loop | beside `generate.cpp:27565-27575` (the serial loop's lookup site); a `DraftPolicy` field or a small `BurstPlan` | S |
| 2 | the burst pass: proposal rows through `Prefill::run` at the live position, per-row logits from the residual rows + the head | `prefill.hpp:275-277`, `:341-344`; the head's single-row form the bonus token uses | M |
| 3 | the commit: counters + K/V high-water rewind; the recurrence state per §2.5(iii) or the decline to (i) | the session state's advance sites (the commit graph's capture, `verify.cpp:3173-3200`, is the inventory) | **L** (iii) / S (i, fallback) |
| 4 | the loan gate (idle + not lent) | `LoanRoom` (`prefill.hpp:379`), the serve loop's read state | S |
| 5 | switch + repeatable-switch classification + unit tests (the policy half is CPU-testable like the bet's) | `tools/test_repeatable_switches.py`, a `burst_plan_test` beside `draft_policy_test.cpp` | S-M |

Sequencing: 1 → 4 → 2 → 3 → 5's tests per piece; 3 is the critical path and the reason §3 decides first.

## 3. The exactness bar (the plan's step 2)

**What the tree already knows.** (a) The merged burst switches are exact by construction: verification is exact
for any window width, so greedy tokens are identical on vs off — pinned by the copy-corpus simulation in
`draft_policy_test.cpp` (burst-b2.md §2) and owed its card confirmation (§4's identity gate). (b) The prefill
path is NOT bit-identical to the token path in general: the prompt-side rounding switches are a KL-gated class
(`docs/DIVERGENCE.md` QFN items 4, 10, 11; `draft_kv`'s contract, `prefill.hpp:121-122`), and the prompt-MMQ
stack is exact only because it was proven so ("Exact (KL 0, 0 flips)", QFN item 3). (c) The house bar for a
rounding-changing switch is `tools/qfn/kl.py`'s rule (`kl.py:24-26`: mean KL 0.01, top-1 0.98, top-1-conf 0.995,
conf gap 0.5, PPL 0.005, first-logits KL 0.01 — "a rounding change may only flip near-ties, never a confident
top token"), and the plan's own memory: Q4 carries the KL bar, Q8_0 is exact-first.

**What to measure (the manager, on a card; none of it ran here).** Prefill-vs-decode token agreement on OUR
kernels, per quant class (UD-Q4_K_XL and Q8_0), three arms on one box:

1. **The split-read agreement** — the engine's own instrument: `--prefill-until P` batches positions [0, P) and
   runs the rest teacher-forced (`generate.cpp:892-895`), so the logits at positions >= P — which depend on the
   batched state — score against the token-path oracle at many positions, with `SAGUARO_LOGPOS` /
   `SAGUARO_LOGPOS_TOPK=64` (the kl.py method's tail read, `kl.py:5-10`). Run P at a few depths (e.g. 1024,
   8192, 32768) on the edit-set prompts' own heads; count flips vs the `--prefill 0` oracle arm.
2. **The end-to-end agreement** — the same prompts and continuations decoded greedily with the prefix read by
   the prefill path (`--prefill C`, the config's chunk) vs the token path (`--prefill 0`): first-flip position,
   flip count over the continuation, and `kl.py compare` of the two arms' logprobs against rule (c).
3. **The burst identity (owed since burst-b1/b2)** — `SAGUARO_BURST_EDIT`/`_WIDE`/`_BET` 0-vs-1 on the same
   greedy run: the committed token streams must be IDENTICAL (the switches change only which window verifies).
   This is §4's tool's gate; it is listed here because it is the decode-side half of the exactness bar.

**The decision rule.** If (1)/(2) show flips only inside rule (c)'s bands (near-ties, KL under the bar), the
bar for burst-c is the same one every rounding switch carries: default off, documented answer-changing, graded
by kl.py per card class — and Q8_0 stays exact-first (any flip on Q8_0 refuses burst-c there until Ken decides
otherwise; the plan's "Ken decides the bar" is the escape hatch, as it was for ik2's chunk sizes,
`docs/DIVERGENCE.md` IK2 item 2). If the flips are not near-tie class, burst-c is not buildable: the prefill
GEMMs cannot be made bitwise the decode MMVQ's (different reduction orders — the same fact that killed piece 8
in burst-b2.md §4), so there is no "burst only where it matches" variant that keeps the output exact; the
decode-side line (already merged, already exact) is the answer, and this document's §2 stands as the record of
what was not built and why.

## 4. The card A/B (the plan's step 3)

**The tool**: `tools/card_tests/burst_edit_ab.py` (committed with this design; its parser/corpus/verdict halves
have a CPU test module beside them, `test_burst_edit_ab.py`). It runs the plan's shape: an agent-style edit set,
burst on/off, on one box, reading the engine's own numbers.

- **Arms** (one engine start each, the switches read at start; every switch set EXPLICITLY per arm — the
  p40_sweep lesson): `off` (all three = 0), `a` (`SAGUARO_BURST_EDIT=1`), `w` (+ `SAGUARO_BURST_WIDE=1`),
  `aw` (+ `SAGUARO_BURST_BET=1`). Arm order rotates per rep so a warming card cannot favour an arm.
- **Corpus**: `--corpus FILE.jsonl` (one request per line: `{"name", "messages", "max_new"}`), or
  `--make-corpus FILE` writes the starter set the plan names — doc edit, YAML edit, prose redline, template
  fill, small `edit_file`-style hunk, and a 32K-context edit (a deterministic filler block + an edit near its
  end, seeded, so every box gets the same corpus). Each entry's history carries the file text verbatim (the
  lookup's run) and then asks for the edit — the re-emit is the burst.
- **Metrics per arm** (the engine's own facts, from the engine log's stderr lines — the engine log carries the
  engine's stderr, `serve/server.py:1773`; its stdout `DONE` lines are consumed in-process and never reach the
  log): the solo serve line's decode tok/s and `drafts accepted A of B`
  (`engines/qfn/src/program/generate.cpp:28634-28639`), per entry and summed. Tokens-per-round is not in any
  log line (the per-round trace `SAGUARO_SPEC_TRACE` exists on the bench loop only, `generate.cpp:29723-29735`);
  the acceptance rate (accepted/offered) is the reportable proxy, and the round-level width table is the
  bench path's `SAGUARO_SPEC_TRACE` run, not this tool's.
- **Gates**: EXACTNESS — every arm's answers byte-identical to `off`'s (the switches change only speed; any
  diff FAILs and names the entry); every entry answered to a natural stop; the `aw` arm actually went wide
  (its acceptance rate above `off`'s — a run where the burst never fired says so and FAILs, the burst-b2
  script's "never traces T > 8" rule). SPEED is reported, never required (a burst that is correct but slower
  still passes the gate; whether it wins is the number the manager grades, the dflash_vs_mtp.py precedent).
- **Preflight** (refuses before any engine starts, with its message): a non-QFN config; `--batch` or
  `--pipeline-windows` in the args (the wide cap and the bet are solo-only, `generate.cpp:3119-3123`,
  burst-b2.md §2); `--spec` below 2 or absent (no verify window, no burst); `--suffix-draft 0` (the lookup
  cannot propose). `SAGUARO_TEST_EXE` names the test build as always (cardrun).
- **Cards** (the plan's three): mangonel's 4×T4 split (sm_75 — the CUDA build, the served class) APPLIES in
  full; mortar's RX 9070 XT (gfx1201 — the HIP build) APPLIES in full; Paul's P40 (sm_61) APPLIES to a
  single-P40 CUDA 12.x build only (CUDA 13 dropped sm_60/61 — burst-b2.md's re-probe; the tool is
  class-agnostic, the build is the gate). The Mac Metal class is NOT applicable (the burst switches arm in the
  CUDA/HIP serve loops; Metal keeps its own drafter — the same call the mtp_head2 card script made).
- **Default**: stays off until these runs pass — the switches already default off; the tool changes no default
  and the design changes none.

## 5. Provenance

DankAttn (github.com/Dankpaws/DankAttn, MIT) is the idea's source; its numbers in the plan file are theirs
(M5 Ultra, Qwen4 W4, greedy, n=5). No DankAttn code is ported anywhere in this line (burst-a's header says so,
`suffix_drafter.hpp:46-47`), and this run ports none: the design credit travels in the commit bodies and the
docs (the house position — NOTICE.md carries the ported-code credits and nothing here is ported code; the
burst-a/b2 merges credited the design in their bodies the same way).

## 6. Open questions

1. §3's measurement decides burst-c's fate; until it runs, "the prefill path can verify N rows" stands as
   §1.4's qualified yes (compute yes, commit no, exactness not for free).
2. The 32K-context edit entry's filler is synthetic; if Ken's real agent traffic shapes differently (tool-call
   wrappers around the file text), the corpus should be replaced with a redaction of it — the tool takes any
   JSONL, so that is a corpus edit, not a code edit.
3. `kBurstPrefillMin = 32` is DankAttn's floor carried over, not our measurement; the A/B's acceptance-rate
   column is where our number would come from.
4. The plan's "move to plans/q1/ + add to sup/queue.txt" could not be done from this worktree: neither path
   exists here nor anywhere in this repository's history (checked: `git ls-files`, `git log --all -- sup/
   queue.txt plans/` — both empty), and paths outside the worktree are off-limits under the run rules. The
   manager's queue is the hand-off.
5. Whether burst-c's per-chunk fixed costs (the host routing plan, the expert staging for a sub-`stream_all_min`
   chunk) eat the width's gain on the RAM-expert cards is exactly what §4's tok/s column will say; the design
   assumes nothing about it.