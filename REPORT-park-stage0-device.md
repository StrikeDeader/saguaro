# REPORT - park-stage0-device (issue #28, Saguaro 1.3.12)
Branch saguaro/q1-park-stage0-device, base saguaro/q1-snapshot-copy-p2p (6abe3db4e); final fc1ccc5cc. Plan PLAN-park-stage0-device.md; repro ref/issue-28-p40-repro.md.

## Cause
park_body (engines/qfn/src/program/generate.cpp) saved stage 0's part of a conversation with whatever card was current. The later stages selected their own card (`OnDevice on(st->dev)`); stage 0 did not. On the crashing path solo_vram_fit selects the card that ran short (`OnDevice on_k(eslot_dev(k))`), then vram_reclaim(k) -> persist_slot -> park_body. With k == 1, card 0's K/V was copied with CUDA1 current: "conversation snapshot copy: invalid argument". The base branch skips the failed save and keeps the engine alive, so the conversation was read again from 0. With k == 0 the current card happened to be right, which matches the passing runs.

## Changes
- be456daa8: the stage0_dev(f) helper (:13406). It returns primary_device for the main session and 0 for a --batch slot (the card the slots are carved on, :7223, the one eslot_dev(0) names). One OnDevice on0(stage0_dev(f)) in park_body (:14025) covers the estimates, the adopted capture and the save with its sync. The later stages nest inside it.
- 9fe57bfe4: the same fix on spill_from, turn_capture, SAVE/RESTORE, the two unpark restores, the three checkpoint mounts, solo_ring_rest and takeover_save (k == 0 -> primary_device). The stage-0 read callbacks select stage 0's card on every read.
- 2007a17e9: park_stage0_device_test (CPU source test, CMake-registered).
- fc1ccc5cc: the test's enclosure check now follows brace depth character by character (the old line-start check passed a scope closed on one line: with the scope wrapped dead as `{ const OnDevice on0(stage0_dev(f)); }` the old test passed 45/45, the new one fails). Also solo_vram_fit's k == 0 selects primary_device (the same as before while the primary is 0, which a layer split requires, :4113), and the CHANGELOG 1.3.12 line.

## Paths audited
Fixed: park_body :14025; spill_from :13490; turn_capture :13757; SAVE :25747; RESTORE :25920; unpark incoming :27030; unpark borrowed prefix :26957; checkpoint mounts :14290 :27274 :29758; solo_ring_rest :18097; takeover_save :20581; solo_vram_fit :18034.
No change needed: persist_slot :20497 (per-card sync; its saves go through park_body/turn_capture, which select their own card, so every caller is covered); slot_restore :22046 and takeover_restore :20620 (slot sessions under eslot_dev); the vram/ram reclaim trims :25207 :25138; copy_to_slot/copy_from_slot/direct_slot_copy (correct while the primary is 0); the state_* debug paths; the prompt-read checkpoint save :14593 (main loop, primary current); validate calls (host only).

## Tests
park_stage0_device_test 45 checks OK. ctest, 9 CPU modules (the new test plus the 8 conversation/device tests the base branch's report ran), GPUs hidden: 9/9 pass; the full ctest was not run. Serve suite: 2070 OK (24 skipped). Tools suite: 3067 tests, 3 failures from files this branch does not touch (rename_upstream x2, repo_tidy task files; REPORT-int-1312c lists the same three). CUDA sm_75 build of strata + the test (scratch/build-sm75-final): rc 0. HIP: the plan's command gave 91/91 clean for gfx1201; ROCm clang -fsyntax-only on generate.cpp gave 0 errors. No GPU or engine run.

## 1.4 (q1-rel-140b9, ba4dc3f9b)
The same stage-0 save without OnDevice: park_body :13789, estimates :13914 :13921 :13954, adoption :14022, save :14049; spill_from :13411; turn_capture :13664. Callers with another card current: main_vram_fit :17905 -> vram_reclaim :17922 -> persist_slot :25796; the Broker's conv_vram_evictable :18828 -> conv_park -> persist_slot :21615. Port: 12 of 14 hunks apply; the solo_ring_rest hunk has no target in 1.4 (no solo session); the incoming-park restore needs a hand port at :27534 (protocol_printf).

## Open
The GPU repro (the tester's P40 setup or ours on two T4s with CUDA1 short). A separate problem: --batch with SAGUARO_PRIMARY_DEVICE != 0 creates stage 0's slots on card 0 (:7223, eslot_dev, copy_to_slot, init_slots :12828).
