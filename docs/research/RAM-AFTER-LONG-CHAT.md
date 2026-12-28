# RAM after a long chat: where the live trim differs from the probe (ram-after-long-chat-142)

Symptom (mortar, RX 9070 XT soak, ref/FOLLOWUPS-141.md "amd-host-trim"): a slot goes 344K -> 32K;
the ledger's K/V host copies fall 7.52 -> 4.34 GiB, RssAnon does not fall, "other" rises by the
same amount; the room is reused when the chat grows again. On CUDA it goes back every time.
New fact (ref/probe-9070xt.txt): on that card unregister + madvise returns the pages on BOTH
paths, 0 refusals - and hipHostRegister alone does NOT populate (RssAnon 0.5 MiB after registering
1 GiB). So the driver and discard_range are not the cause; the difference is in the live path.

Figures below use the tree's own K/V sizes: QFN Q8 = 12672 B/cell (12 QSA layers x 1056 B,
serve/test_context_panel.py:27; a model with 10560 B/token, serve/test_paul_kv_180k_2.py:53).
A 344K chat's written K/V is ~4.1 GiB a session; one pool array page = 4 cells x 1056 B = 4224 B.

## 1. PROVEN (code) - the bounded trim's remainder is never completed, and the ledger counts
##    registration, not residency.  This is the best explanation; the fix ports grow-524k.

(a) The trim is bounded and nothing finishes it.  qsa_host_trim gives back at most
    max(SAGUARO_KV_HOST_PIN_STEP_MIB, one growth unit) pages PER STATE per call
    (engines/qfn/src/core/layer.cpp:1893-1898 prefix, 1924-1927 pieces;
    kv_host_bounded_trim_pages, kv_host_growth.hpp:114-123).  "The remainder goes at the next
    trim" (layer.cpp:1895) - but for a parked slot there IS no next trim: elastic_idle skips a
    slot once its ring is at the keep and skips host-only slots outright
    (src/program/generate.cpp:17000-17003), and every park path fits the state exactly once
    (generate.cpp:19911 conv_park, 23970 elastic idle, 24080 ram_reclaim's park, 24212
    vram_reclaim; solo_host_trim once per request change, 26180).  The grow side got exactly this
    fix in grow-524k (its bounded steps repeat until covered, layer.cpp:1678-1684 +
    kv_host_growth.hpp:93-104); the trim side never did.
(b) The ledger over-counts the give-back on AMD.  g_kv_host_bytes tracks REGISTRATION
    (layer.cpp:1098/1294: -= old prefix, += new).  On this card registration does not populate
    (probe: "registered RssAnon 0.5 MiB"), so a registered-but-never-written run costs no RAM -
    and growth doubles the backing (kv_host_grow_pages, kv_host_growth.hpp:50), leaving a
    reserve tail (conversation end .. backed) that is registered and never resident.  A trim's
    unregistered range can therefore be mostly reserve tail: the ledger falls while RssAnon
    cannot.  On CUDA registration pins (materialises), so the same trim returns real pages and
    RssAnon follows the ledger down - "goes back every time".
Bytes for 344K -> 32K: one bounded call gives 57344 pages x 4224 B = 236 MiB a state
(ask 77824+ pages > the 63057-page cap, rounded to whole 8192-page units); x ~13 pools (12 QSA
layers + the drafter's host_follow) ~= 3.0-3.2 GiB - the observed 3.18 GiB fall in ONE call.
What stays: the written K/V above the keep (344064 - 32768 cells x 12672 B ~= 3.7 GiB a session)
registered AND resident, plus any reserve tail below the keep - reused when the slot grows again
(grow finds need <= backed: no new registration, the pages are already there; RssAnon flat,
"other" falls as "K/V" rises - FOLLOWUPS-141.md:76).  Fits every observation.
Fix: the covering trim loop (this branch) - the bounded steps repeat until the ask is covered,
the pool lock and the card's quiet dropping between steps (hang-2111's inter-step yield).
Residual, not fixable here: the ledger will still fall by more than RssAnon when the unregistered
range includes never-resident reserve tail (registration != residency on AMD).  That is an
accounting fact of the engine's counter, said here so the next reader does not chase it as a leak.

## 2. SUSPECTED, secondary - the turn save's capture and the park pool hold a second copy.

generate.cpp:15391-15396: beside the copies sit TWO conversation images - the write-behind turn
save's whole capture (a SessionLogTurn holds the conversation's K/V once more until its writer
lands it) and the park pool's idle blocks (conversation_buffer.hpp:113-124: freed 16 MiB segments
stay mapped, cap min(8 GiB, RAM/16), "RAM nobody counts").  A 344K chat's image ~= its K/V
(~3.5-4 GiB), so "other" rising by the given-back amount also fits THESE - they are the same
size by construction.  Against: platform-independent (CUDA would keep them too - it does not),
and the pool is bounded + trimmed under pressure (parked_block_pool_trim).  Kept as a contributor
to the "other" baseline, not the AMD-specific delta.

## 3. RULED OUT (with the probe's own facts)

- discard_range refused / driver keeps pages: probe, 0 refusals, pages return on both paths.
- The pieces path's unlogged madvise refusals (host_unpin_locked drops discard_range's result,
  layer.cpp:990 - the qfn-small-141 line covers only the prefix path): would fit the symptom
  exactly, but the probe shows 0 refusals on this card and mangonel's pieces path gives back.
- The arena re-registering the tail after the trim (SAGUARO_KV_HOST_ARENA, off by default;
  qsa_host_arena_ensure layer.cpp:1535): its target is the NEW conversation's watermark
  (generate.cpp:17531 passes upto + eslot_step), and registration does not populate on this
  card, so it cannot re-fault a discarded tail even when on.
- The smaller prefix's re-registration touching the tail (layer.cpp:1157-1205): it covers
  [0, keep) - the live prefix - and registration does not populate here.  (The probe's two
  missing steps - re-register the smaller prefix, the arena's ensure after the trim - were
  analysed off-card for this reason; the probe's own "registered" line already answers them.)
- Graph re-capture after the trim's epoch bump: host-side driver structures, KB-MB.
- glibc heap retention: fixed in paul-oom-140b6 round 2 (big_block_alloc's mmap/munmap,
  conversation_buffer.hpp:35-63; park_pool_rss_test.cpp pins it).

## 4. What the card check must show

A long chat ends and its slot parks: RssAnon falls by the chat's K/V (minus the 32768-cell start
step the design keeps, layer.cpp:694-695), and the ledger's K/V falls with it or further (the
further part is the reserve tail's accounting, section 1b).  With SAGUARO_DEBUG_VA=1 each trim
step now says RssAnon before and after it - the deciding line if RssAnon does not fall.