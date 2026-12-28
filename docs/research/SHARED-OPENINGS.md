# SHARED-OPENINGS - chats that begin with the same long text should share it

Written 2026-12-25 against the code of 1.4.1-beta.1. Document only. "(inferred)" marks inference.

## 0. The problem

An agent opens several chats whose first user message begins with the same long document. Muse
Glimmer (the model host) shares only the part before the first user turn, so every such chat reads
the whole document again. The Qwen engine has the mechanism for a cut anywhere in a prompt - a
pinned shared prefix - but nothing names the cut: no server resolver, no host request field.

## 1. What the Qwen engine shares, and where it cuts

A checkpoint is a conversation's running state - the Gated DeltaNet recurrence, the PLE history and
every QSA layer's indexer tails/dead rows/block positions
(`engines/qfn/include/saguaro_qfn/core/conversation_cache.hpp:27-61`) - ~118 MB of host RAM at the
Qwen3.8-Flash-Next geometry (`.../config/options.hpp:361-364`, `.../program/slot_grid.hpp:18`); the
K/V is positional and stays where it is. The recurrence "cannot be rewound, only restored"
(conversation_cache.hpp:66-68, slot_grid.hpp:91-93): a checkpoint is valid only at the exact
position it was taken - the cut rule everywhere below.

Where the engine cuts. A prompt read is split at a set of positions and checkpointed at them:
`cuts = {reread_to, root_at, message_at, turn_at, n - 1}` plus `pin_at`
(`engines/qfn/src/program/generate.cpp:27502-27506`); the checkpoint is taken as the read reaches
each cut (generate.cpp:27918-27928). The positions:

- Root - the end of the shared system prefix: the end of the run of leading same-role turns
  (`engines/qfn/include/saguaro_qfn/program/root_boundary.hpp:57-69` `leading_run_end`,
  `:88-98` `root_scan`), kept at or past `--prompt-cache-root` (2,048;
  `engines/qfn/include/saguaro_qfn/config/options.hpp:425-427`), scanned at generate.cpp:27379
  (solo) and :21147-21148 (batch). Every new chat of the same client sends the header + tools +
  system again, so the root is reused instead of read (root_boundary.hpp:3-10).
- Message boundary - the last turn boundary within 1,024 tokens of the end, at or past 8,192
  (`engines/qfn/include/saguaro_qfn/program/message_boundary.hpp:9-18`;
  `SAGUARO_CACHE_MESSAGE_BOUNDARY`). The turn checkpoint - the prompt's last `<|im_start|>`
  (options.hpp:429-434) - plus every `--prompt-cache-every` (16,384; options.hpp:421-422) tokens.
- Spread - `SAGUARO_CKPT_SPREAD` keeps checkpoints every N tokens back to the start, anchored at
  the start so a kept point stays kept (conversation_cache.hpp:63-81, `spread_keep` :91-113); the
  slot grid does the same for batch slots
  (`engines/qfn/include/saguaro_qfn/program/slot_grid.hpp:9-18`).

What it shares between chats. Parked conversations live in the `ConversationCache`
(conversation_cache.hpp:316-744). `best` (:466-491) matches a prompt against every parked entry's
live state and checkpoints by exact token prefix (`conversation_prefix` :282-295). A match inside a
parked conversation - a sibling subagent sharing its system prompt and tools - is borrowed: "its K/V
up to there and the checkpoint come over, and that conversation stays parked"
(generate.cpp:25589-25594, `ConversationCache::borrows` conversation_cache.hpp:505-521; the batch
slot path generate.cpp:20658-20659). A parked entry holding a pinned prefix is never evicted
(conversation_cache.hpp:554-600).

`pin=N` is the engine's shared-document cut, already built: "the first N prompt tokens are a shared
read-only prefix (a long document that many short queries follow) ... a later request that resumes
from it does not park the branch it leaves: N queries cost one prefix, not N"
(generate.cpp:24993-24996; parsed :25034; armed :27388-27409 - needs `--prompt-cache 3` or more, N
shorter than the prompt, a checkpoint already at N; the read cuts at :27503-27504; the checkpoint is
taken and marked pinned at :27918-27928; resuming at the pin does not park the suffix, `pin_sibling`
:25706-25715). The server side is missing: `serve/qfn_engine.py:2159-2165` forwards a resolved
`strata_prefix` as `pin=N`, but `Service.resolve_prefix`, which would name N, does not exist. The
Qwen path is complete in the engine, unused end to end.

## 2. What the model host does today

The host is `app/model_host/host_main.cpp` + `runtime/sched/src/host_loop.cpp` over `conv::Store`
(`runtime/conv/include/saguaro/conv/store.hpp`). Its sharing is the ROOT: "the shared opening of an
earlier chat ... kept as a parked copy of the whole state at that position ... A new chat copies it
and reads on" (store.hpp:26-29). `conv::root_scan` names the position
(`runtime/conv/include/saguaro/conv/root.hpp:15-28`): the first turn boundary opening with a
different role - the end of the leading run of same-role turns (system prompt and tools), before
the first user turn (the engine's root scan ported, root.hpp:1-3). Defaults: `root_min = 2048`,
`root_token`/`turn_token` from the CLI (`host_loop.hpp:68-71`, `host_main.cpp:157-159`, :922-924).

The flow: a new conversation's read names `root_at` (host_loop.cpp:495; a picture below it voids
it - "a shared opening holds no picture", :496). At `root_at` the state is kept as a root record:
`save_root` copies every part's bytes at that position (per-cell cells [0, N) and all fixed parts,
`bytes_of`) into a `Tier::host` record of its own, deduped by token identity, LRU past `kMaxRoots =
8` (`runtime/conv/src/store.cpp:29`, `:647-676`; taken at host_loop.cpp:671-675; the read's chunk
split makes `root_at` a cut point, :679). Unlike the engine's root (inside the donor conversation,
store.hpp:27-28), the host's root outlives the donor and is saved to its file like one (store.cpp:30,
`kRootHint`). A later chat whose prompt starts with the root's tokens takes it: `find_root` - the
longest strict prefix (store.cpp:678-685) - then `mount_root` copies its bytes into the new record's
own regions (store.cpp:687-702, host_loop.cpp:626-645); chats that start together read the opening
once (host_loop.cpp:647-654). A root leaves last, only for room (store.cpp:1219-1225).

The reply-start checkpoint is the host's other cut: the fixed parts' bytes before the prompt's last
turn start (host_loop.cpp:497-517, kept at :676/:946, restored from the fixed bytes only -
store.cpp:705-721; "a per-cell part needs no checkpoint: the cells below the checkpoint are not
rewritten", store.hpp:21-23). It serves the same conversation's next turn, not other chats.

Where a copy can start - the recurrent state. The Store ports the engine's continuation rule but not
its `edited_prefix`: "a recurrent state cannot roll back to an arbitrary position, so such an edit
reads from 0" (store.hpp:24-25). Per family:

- NemoChonk (`models/nemochonk/model/nc_state.hpp:1-30`): per attention block the int8 K/V
  (`kv.<b>`, 528 B a cell at Nano's 256, both tiers), the indexer keys (128 B) and scales (4 B,
  VRAM); per GDP block `gdp.<b>` - the recurrent state, fixed, both tiers - and the transient
  verify window. `nc_meta` (host, 64 B) records "the depth the recurrent parts hold ... the GDP
  state cannot be rewound without knowing which position it holds" (nc_state.hpp:23-25; sizes
  :74-87, `models/nemochonk/model/nc_spec.hpp:91-99`). A root or checkpoint is valid only at the
  position it was taken.
- Muse Glimmer (`models/glimmer/glm_spec.hpp:16-24`, declared at :241-261): `kv_global` per cell
  (the NoPE global layers' K/V, INT4-g32, `Tier::both`, sliding window), `kv_local` fixed - the
  SWA rings, 82 MB at 30B in FP16 - and `drafter_kv` fixed; `rewind = 16` (glm_spec.hpp:261).
  There is no recurrent state: the rings hold the last window+16 slots and the per-cell cells below
  a cut are never rewritten (store.hpp:21-23), so any cut position is state-consistent - the
  turn-boundary-only limit comes from `root_scan` naming only turn boundaries, not from the state
  (inferred).

## 3. What a cut inside the first user message would need

The mechanism exists on both sides; what is missing is naming the position and, on the host, a
request field for it.

1. A named cut N (tokens) inside the first user message. The client/server knows the document;
   the engine's pattern is `pin=N` resolved by a server-side resolver (generate.cpp:24993-24996;
   `serve/qfn_engine.py:2159-2165`; the resolver itself unbuilt). The host's request (`Submit`,
   host_loop.hpp:78-90) and the wire's bgen k=v table (`wire/schema.toml:223-262`) carry no such
   field today. Without a named N the host cannot take a useful cut by itself: a later chat's
   prompt diverges inside the document+question and no state exists at the divergence - the root
   reaches only the turn boundary above it (inferred from find_root's strict-prefix rule,
   store.cpp:678-685).
2. The host side is then small: `HostLoop::open` uses the named N as `root_at` when it lies past
   the leading run's end, before the last turn boundary and at or past `root_min` (today's scan,
   host_loop.cpp:495, is the only source). Everything past that works at any position already: the
   read splits at `root_at` (:679), `save_root` takes the state there (:671-675), `find_root`
   matches the longest strict prefix (store.cpp:678-685), `mount_root` copies it (:687-702), and
   simultaneous chats with the same cut read the document once (host_loop.cpp:647-654).
3. Constraints: the state at N is complete only after the model has read exactly [0, N) (the
   recurrence; nc_state.hpp:23-25); no picture may sit below N (host_loop.cpp:496); the root's
   tokens must be a strict prefix of every later prompt that mounts it, so N must be at or below
   the document's end - two chats whose documents differ inside the cut share nothing
   (store.cpp:678-685); for NemoChonk the GDP state at N serves only N, never a rewind
   (store.hpp:24-25).
4. When to take it: the first chat that reads the document, at `pos == N` during its read
   (host_loop.cpp:671-675) - a one-time full-state copy to host RAM, deduped per document
   (store.cpp:648-649). Later chats mount; they never re-read it. The engine's equivalent is the
   pinned checkpoint taken as the first request's read reaches `pin_at` (generate.cpp:27918-27928).

## 4. Checkpoint (root) size per model

- Qwen engine: ~118 MB of host RAM per running-state checkpoint (options.hpp:361-364,
  conversation_cache.hpp:70-73, slot_grid.hpp:18) plus 4 bytes/token of ids; the K/V is positional
  and stays in the cache (kv_bytes_token is an engine figure, generate.cpp:14345).
- NemoChonk (ref/gguf-headers-nemochonk.md:47): 5,940 B/token of per-cell state (int8 K/V 4,752 +
  indexer keys 1,188 - "the indexer keys ... must sit in VRAM") and a flat 31.7 MB GDP recurrent
  state (Nano; the ref states both geometries share these - the per-cell figure scales with the
  attention-block count, inferred). A root of N tokens is therefore about 5,940 x N B + 31.7 MB of
  host RAM, and N x 1,188 B of VRAM while its chat is on a card (inferred).
- Muse Glimmer: `kv_global` per cell - n_global layers x 2 sides x 2 KV heads x 80 B at 30B
  (INT4-g32: head_dim/2 + head_dim/8, `models/glimmer/kernels/glm_kv_fmt.hpp:43`,
  `glm_tp.hpp:31-32`) - plus the fixed `kv_local` rings (82 MB at 30B in FP16, glm_spec.hpp:19) and
  the drafter's f32 ring (glm_spec.hpp:21-22, :141-143); per-token figure is pack-dependent (inferred).

## 5. Costs in RAM and VRAM

- RAM: a root record is a full host-RAM copy of the state at N (store.cpp:647-676) - the figures
  above; up to `kMaxRoots = 8` distinct documents (store.cpp:29), LRU, leaving last
  (store.cpp:1219-1225), bounded by `keep_bytes` (store.hpp:96-98). Example at N = 100k tokens:
  NemoChonk ~0.63 GB per root, ~5 GB for eight (inferred). `save_root` transiently doubles a
  record's bytes while the device regions still exist (store.cpp:650).
- VRAM: none extra for the roots themselves - they are `Tier::host` (store.cpp:657). Mounting
  copies into the new chat's own device regions (store.cpp:687-702), which its read and decode need
  anyway; NemoChonk's indexer keys for the mounted cells then sit in VRAM as they would for any
  conversation of that length (ref/gguf-headers-nemochonk.md:47). Each chat that mounts a root holds
  its own copy of the shared cells once it parks or saves; the engine avoids re-parking a pin's branch
  (`pin_sibling`, generate.cpp:25706-25715), but the host has no equivalent (inferred).
- One-time read cost avoided per later chat: the document, N tokens of prefill.

## 6. Proposed small first step, and its CPU test

Step 1 - name the cut on the host, behind a switch (off until measured). `Submit`
gains an optional cut position (host_loop.hpp:78-90; the wire's bgen k=v table carries it,
wire/schema.toml:223-262); `HostLoop::open` (host_loop.cpp:495) uses it as `root_at` when it is past
the leading run's end, before the last turn boundary, at or past `root_min`, and no picture sits
below it (:496). The Store and the root path are unchanged. Switch e.g. `--root-doc`, default off.

CPU test: `app/model_host/tests/host_loop_test.cpp` (the existing root tests at :739-800 are the
pattern - a `Rig` over the fake device, `stats().roots`/`root_uses`, `toy::toy_greedy` parity). Two
chats sharing a long first user message with different endings and the cut named at the document's
end: chat 1 reads it whole (`reused == 0`, `roots == 1`); chat 2 reuses exactly the cut
(`ev.s[1].reused == N`, tokens equal to the toy model's); a third chat over another document reads
anew (`roots == 2`); a cut below `root_min` or at/after the first picture is ignored (the :496
rule); with the switch off nothing changes. No card run for this step.

Follow-ups, not this step: the server-side resolver that names N (the engine's
`Service.resolve_prefix`, serve/qfn_engine.py:2159-2165, is unbuilt; the host's equivalent would
send the k=v); the engine path needs nothing beyond the resolver (pin=N is complete,
generate.cpp:27388-27409); a host "do not re-park the mounted prefix" rule is the engine's
`pin_sibling` port (generate.cpp:25706-25715), needed once mounts are common.

## 7. Open questions

- Who names N: the client marks the document, the server hashes prompts to find the shared prefix,
  or a setting fixes a cut length? The engine's design left it to the server; the host step works
  with any of the three.
- NemoChonk's per-cell figure for Flash: the ref says both geometries share 5,940 B/token and the
  31.7 MB GDP state; the per-cell part should scale with the attention-block count - worth
  re-reading Flash's header before sizing a real deployment (inferred).
- `kMaxRoots = 8` (store.cpp:29): enough for an agent's fan-out, or should it follow `keep_bytes`?
  Glimmer's per-token `kv_global` needs the pack geometry to price (glm_spec.hpp:19).
