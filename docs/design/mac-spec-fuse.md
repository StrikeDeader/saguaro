# mac-spec-fuse — one command buffer per speculative round on Metal (design)

Status: **design only, not implemented.** The implementation and its verification need a Mac (the plan profiles on an
M2 Max); this document was written from a Linux worktree where neither the Metal build nor a profile can run. It
follows `PLAN-mac-spec-syncs.md`: profile first, cut the CPU↔GPU syncs per speculative round, EXACT only, behind a
default-OFF switch. Every file:line citation below was read in this tree (branch `saguaro/q1-mac-spec-syncs`, base
`ec20e9978`).

## 1. Census: the syncs per round today

A "sync" on Metal is one `Context::run_graph` — `[cb commit]; [cb waitUntilCompleted];`
(`engines/qfn/metal/src/mtl_rt.mm:337-338`). With the Mac defaults (Qwen4-35B-A3B UD-IQ3_XXS, `--mtp`, experts
resident, `--spec ≥ 2`, suffix drafting on) the engine crosses the boundary **twice per speculative round**:

| # | command buffer | encoded at | what it carries |
|---|---|---|---|
| 1 | the window | `window.cpp:1433` / `:1453` → `run_ds` → `run_graph` | the previous round's deferred GDN fold (`window.cpp:1303-1305`: `encode` puts `fold(ds, fold_n, …)` first), the PLE rows (`:1306-1311`), all NL layers, the head, the argmax (`:2542-2545`) |
| 2 | the MTP draft chain | `window.cpp:2616` → `run_graph` | the catch-up (rows `0..a-1`, K/V cells `p..p+a-1`, `:2609`), draft 0 (cell `p+a`, `:2610`), `mtp_pick` + GPU embedding per step (`:2611-2615`), all in one buffer |

The round's host code between the two buffers (`engines/qfn/src/program/generate.cpp`, CLI loop at `:27708`):

- accept: `while (a < T - 1 && window[a+1] == outv[a]) ++a;` (`:27834-27835`) — a host read of `tokout_`, which lives
  in shared memory and is already readable after buffer 1's wait (no extra sync);
- `ver.commit(a + 1)` (`:27875`) — with the lazy fold this is host bookkeeping only (below);
- emit, then `draft_next` (`:27899` → `:27705` → `MtpDrafter::draft` → `Window::mtp_draft`, `window.cpp:2598`):
  `kv_fit` (`window.cpp:2602`, `:3268-3282` — host), `mrope_sync` (`:2603`, `:526-530` — a host memcpy of the
  position rows), the host dequant of `tok = tokens[a]` into `memb_` row `a` (`:2339-2342`), the per-step host fill of
  the attention id table `mqids_` (`:2429-2431` — up to 2051 ints per step), and the dispatch encoding itself;
- `x = outv[a]; p += a + 1;` (`:27906-27907`).

The serve loop is the same shape: `ver.run` (`generate.cpp:25777`), accept (`:25807-25808`), commit (`:25823`),
`mtp.draft` (`:25904-25905`), and it already times the phases — `SAGUARO_DECODE_TIMING=1` prints
verify / commit/emit / draft ms per window (`generate.cpp:25944-25956`, gated at `:24780`).

### What is already fused (the plan's "commit fused with the next draft" is done)

`commit(n)` does **no** GPU work by default: `SAGUARO_METAL_LAZY_FOLD` (default on, `window.cpp:1994`) defers the
GDN fold of the kept prefix to `s_->pend_fold` (`:2005-2006`), and the next window's `encode` runs it at the head of
its own command buffer (`:1303-1305`). The comment at `:361-364` states the invariant: nothing reads the GDN state
between the two (the drafter reads the window's rows and its own caches). Commit `1f4b6b361` measured this: commit
0.87 → 0.05 ms/round on the M5 Max. So the remaining second buffer is the **draft** buffer, not the commit.

### Variants (each adds a sync)

- `SAGUARO_METAL_LAZY_FOLD=0`: commit folds in its own buffer (`window.cpp:2008-2011`) → **3** buffers/round.
- `SAGUARO_METAL_MTP_CHAIN=0`: one buffer per draft step (`window.cpp:2627-2653`, `run_graph` at `:2636`, the host
  picking and dequantizing between them) → **1 + max_steps** buffers/round. The chain is on by default for the
  embedding types in `ok_types` (`:2251-2253`; IQ3_XXS = 18 is in the list), gated by a load-time GPU-vs-host
  embedding parity probe that falls back to per-step on any mismatch (`:2262-2286`).
- Streaming (experts not resident — not the plan's profile target): `run_graph_seg` (`mtl_rt.mm:347-386`) replaces
  the single wait with per-cut shared-event handshakes plus a final wait.

### Non-sync host work in the round (candidates if the profile says so)

`kv_fit` (host), `mrope_sync` (host memcpy), the window's embedding dequant and PLE row gather
(`window.cpp:1306-1311`, `ple_on_`), the accept loop, the commit bookkeeping (`window.cpp:2016-2028`), the window
choice + `sfx.propose` (`generate.cpp:27712-27787`), and the graph-cache patch. The plan profiles the syncs; this
census names the rest so the profile can attribute what is *not* a sync.

## 2. What one buffer costs (measured precedents in this tree's history)

- `1f4b6b361` (lazy fold — one buffer removed per round): commit 0.87 → 0.05 ms/round (M5 Max, Q2_0, `--spec 4`);
  prompt1 109.25 → 110.21, story 83.99 → 85.14 tok/s. ≈ **+1%** for one buffer.
- `026d7cd4a` (draft chain in one buffer — `max_steps−1` buffers removed): Q2_0 101.4 → 109.5, IQ3_XXS 101.5 → 107.9
  tok/s (+6-8% at `--spec 4`, i.e. two buffers). That gain included the per-step host work (pick, softmax, dequant)
  that the chain also removed, so it over-states the pure buffer overhead.
- `e03c0fa43` (token_chain timings, M5 Max Q2_0): the window's GPU time is ≈ 12.0 ms (T=1) / 17.2 ms (T=3) per
  window — the round's GPU work dwarfs the buffer overhead, so the share to chase is the **per-buffer overhead plus
  the GPU bubble while the host encodes the draft buffer** (the draft encode happens only after buffer 1's wait
  returns, because `a` is a host-side value).

Estimate for fusing the draft buffer away: the draft encode's host time (kv_fit, mrope_sync, one-row dequant, the id
table fills, ~15-20 dispatch encodes) + one commit/wait pair ≈ 0.3-1 ms/round → ≈ **+1-3%** on the M5 Max
(round ≈ 25 ms), less on the M2 Max (round ≈ 35-40 ms at 62 tok/s drafted, `docs/SPEEDS.md:14`) → ≈ **+0.8-2.5%**.
Inside the plan's 2-5% expectation on the optimistic side; the profile gate below decides whether it is worth the
kernel surgery.

## 3. The profile gate (the plan's first step; no code needed)

On the M2 Max, Qwen4 UD-IQ3_XXS resident, greedy, the same config as `docs/METAL.md:70-73`:

```
cmake -S engines/qfn/metal -B build-qfn-metal -DCMAKE_BUILD_TYPE=Release \
      -DMETAL_CPP_DIR="$PWD/third_party/metal-cpp"          # the pin in saguaro.py; CI: .github/workflows/macos.yml:160-163
cmake --build build-qfn-metal -j "$(sysctl -n hw.ncpu)"

SAGUARO_METAL_PROFILE=1 SAGUARO_SPEC_TRACE=scratch/spec-trace.txt \
  ./build-qfn-metal/saguaro-qfn <model> <config args> --spec 4 --mtp ... --bench <corpus>
```

- `SAGUARO_METAL_PROFILE` prints at exit, per window class and for commit/draft: `run_graph X ms (GPU Y, so
  encode/submit/wait Z)` (`window.cpp:1668-1686`, the `Window` destructor). The sync share per round ≈
  (Z_window + Z_draft + Z_commit)/2 … more directly: `(round_ms − GPU_window − GPU_draft) / round_ms`, with the round
  ms from the trace and the GPU ms from the profile's `GPU Y` columns.
- `SAGUARO_SPEC_TRACE=<file>`: one line per round `T a sfx round_ms <dprobs…>` (`generate.cpp:27910-27914`).
- Serve path instead: `SAGUARO_DECODE_TIMING=1` prints the verify / commit/emit / draft split per window
  (`generate.cpp:25944-25956`) — the draft phase's non-GPU part is the fuseable share.

**Decision rule (the plan's):** if the draft buffer's overhead + bubble is under ~1% of round time, stop — the
kernel surgery below is not worth the EXACTness risk. The plan expects 2-5%; the precedents say 1-3% is the honest
range, so the gate matters.

## 4. Design: `SAGUARO_METAL_FUSE_ROUND` (default OFF)

One command buffer per round: **[deferred fold (if any) + window layers + head + argmax + accept + catch-up +
draft 0 + steps]**. The wall today is that the draft's encoding depends on the accept count `a` (the catch-up's row
count, draft 0's `srcR` row/`cell0`/`erow`, each step's `cell0`, and draft 0's input token `outv[a]`) — known only
after the window's result crosses to the host. GPU-side accept + an `a`-driven draft chain removes the wall: the
accept becomes a kernel inside the window's buffer, and the draft dispatches are encoded once, parameterized by `a`
read from a device buffer.

### 4.1 Round structure

1. Host (before commit, no sync): write the window's input ids `window[0..T-1]` into a small new device buffer
   `win_ids_` (shared memory; the previous round's wait has returned, so no race). Enlarge the host-side fits for the
   over-run: `kv_fit(p + T + max_steps + 2)` and `mrope_sync(p, T + max_steps + 1)` (today: `p + a + max_steps + 2`,
   `window.cpp:2602-2603`).
2. GPU buffer 1 (the fused round):
   - the deferred fold (as today, `window.cpp:1303-1305`);
   - the window's layers + head + argmax (unchanged dispatches; `tokout_` = `outv`);
   - **`spec_accept`** (new): `a` = the count of `i` in `0..T-2` with `win_ids_[i+1] == tokout_[i]`, capped at `T-1`
     (the host rule, `generate.cpp:27834-27835`); writes `a` into device buffer `aint_`;
   - **`mtp_embed_rows`** (new variant of `mtp_chain.metal`'s `mtp_embed`, `mtp_chain.metal:65-86`): dequantize
     `tokout_[0..T-1]` into `memb_` rows `0..T-1` on the GPU (the host dequant at `window.cpp:2339-2342` becomes
     GPU work; the existing per-row `mtp_embed` reads `dout[j]` and stays for the steps);
   - the catch-up over **T rows** (over-run, §4.2): `mtp_encode`-equivalent dispatches with `ntok = T`, `erow = 0`,
     `cell0 = p`, `full = false` — K/V cells `p..p+T-1`;
   - draft 0, `a`-driven: `srcR` row `a` (offset read from `aint_` inside the kernels), embedding `memb_` row `a`
     (= `tokout_[a]`, written by `mtp_embed_rows`), `cell0 = p + a`, `erow = a` — all read from `aint_`/`p` on the
     device;
   - **`spec_ids`** (new): fill `mqids_` slot `j` with `ids[c] = c` for `c = first..p+a+j`, `first = max(0, p+a+j −
     2050)` (the host fill at `window.cpp:2429-2431` becomes a kernel);
   - the steps (`mtp_pick` + `mtp_embed` + `mtp_encode`, `window.cpp:2612-2615`) with `cell0 = p+a+j` read from
     `aint_`;
3. Host (after the single wait): read `a` from `aint_`, the drafts/probs from `dout_`/`dprob_` (as today,
   `window.cpp:2617-2623`, shared memory, no copy), apply the `min_p` cut. The loop continues with
   `x = outv[a]; p += a + 1;` unchanged.

The commit stays lazy (no buffer of its own). Net: **one `run_graph` per round** instead of two.

### 4.2 EXACTness: the over-run is safe (the argument to re-verify on the Mac)

The fused catch-up runs T rows where today it runs `a`: rows `a..T-1` condition on rejected residuals
(`R_` rows `a..T-1`, embeddings `tokout_[a..T-1]`) and write K/V cells `p+a..p+T-1` with transitions that did not
happen. This is EXACT-safe because of the house's own overwrite invariant — "K/V and indexer cells past the prefix
are rewritten when those positions run again, before anything reads them" (`window.cpp:1990-1993`) — extended:

- **Within the round:** draft 0's `qsa_prep` writes cell `p+a` and steps `1..max_steps−1` write cells
  `p+a+1..p+a+max_steps−1`, all after the catch-up in stream order (the chain already depends on this order:
  catch-up < draft 0 < step 1 < step 1's attention < …, `window.cpp:2609-2615`). Every cell a dispatch reads is
  `first..cell0` (`window.cpp:2430`), and the dispatch with `cell0 = c` writes `c` before any dispatch with a larger
  `cell0` reads it. Cells `p+a+max_steps..p+T-1` (if `T−1 > max_steps−1`) are not read within the round (the max
  read is `p+a+max_steps−1`).
- **Across rounds:** by induction — round `r+1` starts at `p' = p+a+1`; its own catch-up + draft 0 + steps write the
  contiguous range `p'..p'+a'+max_steps'−1`, which covers everything its dispatches read (`≤ p'+a'+max_steps'−1`);
  cells `< p'` were written by round `r`'s catch-up + draft 0 (cells `p..p+a`, the committed tokens — the over-run
  wrote `p+a` too, and draft 0's later write of `p+a` is the last write in both paths, so the value read is
  identical). The stale over-run cells (`≥ p+a+max_steps`) are always re-written by the dispatch with `cell0 = c`
  before any dispatch reads `c`. The only requirement is that every cell in a read window has been written at some
  point — true today (the prompt's `mtp_prefill` writes `0..cell0`, `window.cpp:2550-2571`) and unchanged by the
  over-run.
- **Non-K/V state:** the over-run's extra rows write only scratch that later dispatches overwrite at row 0 or ignore:
  `mR_`/`men_`/`me2_`/`mhn_`/`mh2_`/`XA_` rows `≥ 1` (draft 0 and the steps re-write row 0 after the catch-up),
  `minj_[0]` rows (the catch-up's `attn_hyper_connection` runs with `apply = false`, `window.cpp:2402` — `gr_norm`
  ignores its inject input when `apply = false`, `gr.metal:33` — and the MTP head's inject ping-pong is
  self-contained per encode call at row 0: attn writes `minj_[0][0]`, mlp reads it and writes `minj_[1][0]`, mixer
  reads `minj_[1][0]`, all within one `mtp_encode`, `window.cpp:2402-2426` + the mixer/MLP tail), `memb_` rows
  `≥ a+1` (dead), `kcur_`/`vcur_`/`midx_` rows `≥ 1` (re-written at row 0 by draft 0's GEMVs, `window.cpp:2403-2407`).
  `mbo_` is untouched by the catch-up (`full = false` returns before o_proj, `window.cpp:2426`).

What must still be **read before implementing** (the design's open risks, §4.5): `gr.metal`'s row indexing is
confirmed per-token (`gr_norm`: `t = tg.y`, `gr.metal:31-33`), but the mixer/MLP tail of `mtp_encode`
(`window.cpp:2440+`) and the `nb_` flag's meaning were only skimmed here; the over-run changes their row counts.

### 4.3 The kernel changes (new variants only — the default path stays byte-identical)

- New MSL file `engines/qfn/metal/src/engine/msl/spec_fuse.metal`, compiled into its own library **only when the
  switch is on** (the chain's pattern: `lchain_ = kcompile({…, "mtp_chain.metal"})`, `window.cpp:2257`; the MSL is
  compiled at run time, `engines/qfn/metal/CMakeLists.txt:5`, so a separate library keeps a bug in it from breaking
  the default path's library load). Kernels: `spec_accept`, `mtp_embed_rows` (reads `tokout_`), `spec_ids`, and
  `a`-driven variants of the MTP dispatches whose arguments are baked at encode time today:
  - `mtp_rms`/`mtp_xprep`/`mtp_combine` row selection via `aint_` (draft 0's `erow = a`, `src_off = a*HC*N*4`);
  - `qsa_prep`/`qsa_attn` `cell0` from a device buffer (`QsaArgs` bakes `cell0` inline, `window.cpp:2412` — these
    kernels are **shared with the main window path**, so the change must be a new variant or a function-constant
    gate, never an edit of the existing behavior);
  - `gr_norm`/`gr_down`/`gr_up` already take `n_tok` as a function constant and index per token — no change needed
    for the over-run (they run T rows; the extra rows' outputs are dead per §4.2).
- `Window` (`engines/qfn/metal/src/engine/window.cpp`): a `fuse_round_` flag (env `SAGUARO_METAL_FUSE_ROUND=1`, read
  once like `chain_`/`lazy`), the new buffers (`win_ids_`, `aint_`), and a `run_fused(...)` (or a flag into `run`)
  that encodes §4.1 into one dispatch vector and one `run_graph`. `kv_fit`/`mrope_sync` widen to T (§4.1 step 1).
- Host: `engines/qfn/src/core/verify.cpp` (the `SAGUARO_GPU_METAL` branches at `:3321-3327` run / `:3902-3905`
  commit) and `engines/qfn/src/core/mtp.cpp` (`:1909-1922` draft) grow a fused entry point;
  `engines/qfn/src/program/generate.cpp`'s loops gain a Metal-only branch that, when fused, replaces
  `ver.run` + host accept + `draft_next` with one call returning `(a, drafts, probs)`. The branch is
  `#if defined(SAGUARO_GPU_METAL)` + a runtime capability check, so the shared source stays EXACT on CUDA/HIP.

### 4.4 Host-loop conditions (where the fused path must stand down)

- `follow` non-empty (the continuation stands in for the argmax, `generate.cpp:27827-27833`): the accept would have
  to happen on the host — stand down.
- `--dump-logits` (`:27856-27873`) and the hashes path (`:27816-27826`): read `ver.copy_logits(i)` /
  `final_R_all()` after the wait — they still work, but the fused path must keep writing `apv_`/`api_`/`R_` as today.
- The adapt thread (`:27850-27855`, launched during commit/draft today): launch before the fused buffer's commit,
  join after the single wait.
- DFlash2/DMTP (`use_dm`/`use_df2`) and the merged-prompt path (`:23385`/`:23407`): out of scope — the fuse targets
  the plain MTP path only; the switch stands down for those.
- `first_window` (T = 1, `:27739`): `a = 0` forced; the fused buffer still works (the catch-up over-runs to 1 row =
  no over-run; draft 0 with `a = 0` is today's `a = 0` case).

### 4.5 Risks, in the order they would bite

1. **The `mtp_encode` tail past `window.cpp:2440`** (mlp_hc, MoE, mixer, o_proj) was not fully re-read for this
   design; the over-run's row counts reach it only through `full = true` dispatches (draft 0/steps, ntok = 1 —
   unchanged), but this must be confirmed line by line before implementing.
2. **The shared `qsa_prep`/`qsa_attn` kernels**: the `cell0`-from-device variants must not perturb the main window
   path (EXACT rule: new variant or function-constant gate; the default compile byte-identical).
3. **`nb_`'s meaning** (set after the K/V GEMVs, `window.cpp:2404-2406`): whatever coherence flag it is, the
   over-run sets it for more rows — confirm it is per-buffer, not per-cell.
4. **The over-run's extra host dequant disappears** (the GPU embeds `tokout_`), but `mtp_embed_rows` must be
   bitwise the host's `ref::dequant` — the chain's load-time probe pattern (`window.cpp:2262-2286`, max |GPU − host|
   over probe rows, fall back on > 1e-6) extends to it; a mismatch stands the fuse down to the 2-buffer path.
5. **The M2 Max's per-buffer overhead is unmeasured** (the precedents are M5 Max) — the profile gate (§3) exists
   for exactly this.

## 5. Verification plan (all on the Mac; the plan names no test modules, so nothing runs on this host)

1. **Build**: §3's commands. CI's `qfn-metal` job (`.github/workflows/macos.yml:127-180`) compiles the C++ per
   push/PR; the MSL is compiled at run time, so a kernel bug surfaces at load — the separate library (§4.3) contains
   the blast radius to the switch being on.
2. **EXACT — greedy on/off identity** (the plan's rule): `--bench` with `SAGUARO_METAL_FUSE_ROUND` off vs on over
   the same corpus, token-for-token identical (the house's greedy A/B; `1f4b6b361` and `026d7cd4a` both shipped on
   this).
3. **Parity**: fused drafts + accept counts vs the 2-buffer path's, over a corpus that exercises `a = 0..T−1`
   (a new test in `engines/qfn/metal/tests/`, or `--spec-oracle` runs; the chain's load-time embedding probe pattern
   at `window.cpp:2262-2286` extends to `mtp_embed_rows`).
4. **Payoff**: the tok/s A/B (off vs on), M2 Max, UD-IQ3_XXS resident, `--spec 4` — the plan's 2-5% expectation,
   checked against §2's 1-3% estimate. If the profile gate (§3) said < 1%, steps 2-4 do not run.
5. The manager does the Mac runs (the plan: "the manager does no Mac runs" — read: the implementer on this host
   does none either); the design's deliverable is the census + this plan + the switch, verified per above.

## 6. Why this run did not implement it

- This worktree is a Linux host: `engines/qfn/metal` refuses to configure off macOS
  (`engines/qfn/metal/CMakeLists.txt:18-20`), `window.cpp` needs the macOS system headers, and the MSL has no
  compiler here — not even `-fsyntax-only` reaches `window.cpp` (the standing note from the MP rounds: `85d991c14`
  checked the shared sources with `generate.cpp -fsyntax-only` through `include/metal_compat` with
  `-DSAGUARO_GPU_METAL=1 -Wall -Wextra`, and `window.cpp` was "NOT compiled here … every line of this diff").
- The plan's gate (profile on the M2 Max) and its verification loop (Mac build + on/off greedy identity) cannot run
  here, and GPU runs are forbidden on this host.
- Shipping MSL whose EXACTness rests on the over-run argument (§4.2) and kernel-internal semantics (§4.5) without a
  single compile or run would violate the plan's EXACT-only rule and the house's verification standard. The census,
  the design, the profile recipe and the test plan are the deliverables that can be made EXACT here.

## 7. Open questions

1. `REPORT-dankattn-metal.md` (the plan's reference report) lives outside this worktree
   (`/data/llm/logs/opencode-dev/plans/later/burst-edit/`) and is absent from this repo's history
   (`git log --all --diff-filter=A -- '*REPORT-dankattn*'` and `-S` over `dankattn`/`04c6808` are empty) — it could
   not be read; this design is reconstructed from the plan's one-line description plus this tree's own measured
   precedents (`1f4b6b361`, `026d7cd4a`, `e03c0fa43`).
2. The M2 Max's per-buffer overhead + bubble is unmeasured; §2's estimate is extrapolated from the M5 Max. The
   profile gate (§3) settles it.
3. Whether the PLE row gather / `mrope_sync` / `kv_fit` host work (§1) is a larger share than the syncs on the M2
   Max — the census names them; the profile attributes them.
4. The `mtp_encode` tail past `window.cpp:2440` and `nb_`'s exact meaning (§4.5 items 1, 3) — to be read line by
   line before implementation.