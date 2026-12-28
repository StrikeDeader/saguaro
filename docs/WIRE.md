# WIRE - the engine<->server message schema

GENERATED - do not edit by hand:  python3 tools/wire/gen.py   (--check verifies it against wire/schema.toml) (from `wire/schema.toml`, saguaro-wire proto 3,
`sha256:5bf24851cf3d58d82cea7b370beebfd33b1b0becb9a9e75dadbc5a6a2d292a2b` - the handshake compares proto and hash on both sides; a mismatch stops
the load with both values (ERR-12)).

One engine process per loaded model, driven by the server over a private pipe pair, framed
messages (ref/ARCH-saguaro.md section 1, D-006).  **Nothing switches to this wire yet**:
the interim text protocol (ARCH 1.2) stays in charge until P5's item 3 (EngineClient) lands.
The messages below are what that interim protocol carries today, listed from
serve/qfn_engine.py's line parser and the engine's protocol_out writers - plus the two
startup-handshake messages (`hello`, `hello_ack`, D-006, PLAN-p5-handshake), which no line
protocol carries today; their libraries are `serve/wire/handshake.py` and
`runtime/wire/handshake.hpp`, not yet called by the live engine.

## Framing

```
frame   = u32 length | u8 kind | header | optional binary payload   (little-endian)
          length counts the bytes AFTER the length field: kind + header + payload.
TOKEN   (the hot message; kinds 1-2): fixed binary header {u32 req, u16 n, u16 flags}
          + n x i32; no JSON.
others: the header is a NUL-terminated UTF-8 JSON object; when the message carries a
          binary payload (its one "tokens" field) the object holds the integer
          "bin" = the payload's byte count, and the payload follows the NUL.
```

A bad length or an unknown kind fails loudly (`wire_error` / `WireError`); there is no
resynchronisation - the protocol fd pair is rebuilt (ARCH 1, "Protocol fd").

## Messages

| kind | message | direction | frame | today's line |
|---:|---|---|---|---|
| 1 | `token` | engine->server | token | `T <id>  (serve/qfn_engine.py _control's T branch; generate.cpp's BT/T writers)` |
| 2 | `batch_token` | engine->server | token | `BT <slot> <id>  (SLOT_LINES; generate.cpp:19170/19263)` |
| 3 | `hello` | engine->server | json | `` |
| 4 | `hello_ack` | server->engine | json | `` |
| 20 | `gen` | server->engine | json | `GEN <max_new> [k=v ...] <id,id,...>  (server.py:2590-2594, qfn_engine.py:3095; generate.cpp:25246's GEN parse: the optional sampling keys sit between max_new and the ids)` |
| 21 | `geni` | server->engine | json | `GENI <max_new> [k=v ...] <file> <id,id,...>  (server.py:2590-2594, qfn_engine.py:3095; generate.cpp:25293's GENI parse: the same keys, and the file is the first token without an '=')` |
| 22 | `bgen` | server->engine | json | `BGEN <max_new> [k=v ...] <id,id,...>  (qfn_engine.py:2574/2584; generate.cpp:20985's BGEN parse, 20932's conv_place: the engine-placed form names no slot - the engine places the row and reports it on BPLACE (20923).  The optional sampling keys, conv=/gt= among them, sit between max_new and the ids.  A line that names the slot is the old form's, and the engine honours it)` |
| 23 | `bgeni` | server->engine | json | `BGENI <max_new> [k=v ...] <embeddings file> <id,id,...>  (qfn_engine.py:2574; as for bgen: the engine-placed form names no slot, the engine places it and reports the row on BPLACE)` |
| 24 | `stop` | server->engine | json | `STOP  (qfn_engine.py _control; generate.cpp:15749)` |
| 25 | `bstop` | server->engine | json | `BSTOP <slot>  (qfn_engine.py:2173; generate.cpp:24738)` |
| 26 | `byield` | server->engine | json | `BYIELD <slot>  (qfn_engine.py:2534; generate.cpp:24772)` |
| 27 | `vram_target` | server->engine | json | `VRAM [<reserve_mib>]  (qfn_engine.py:1889; generate.cpp's vram_command)` |
| 28 | `vlend` | server->engine | json | `VLEND <mib>  (serve/server.py:12409; generate.cpp:15753)` |
| 29 | `vreclaim` | server->engine | json | `VRECLAIM  (serve/server.py; generate.cpp:15753)` |
| 30 | `quit` | server->engine | json | `QUIT  (serve/server.py:3039; generate.cpp:24820)` |
| 31 | `conv_out` | server->engine | json | `` |
| 32 | `conv_in` | server->engine | json | `` |
| 40 | `ready` | engine->server | json | `READY <max_context> stop  (generate.cpp:16198; qfn_engine.py:1195)` |
| 41 | `info` | engine->server | json | `INFO <k>=<v> ...  (qfn_engine.py:1191/1405; generate.cpp's INFO writers)` |
| 42 | `pp` | engine->server | json | `PP <done> <total> <ms> <rate> new_read=<n> read_ms=<ms> rid=<id> [stage_ms=<ms>]  (generate.cpp:14578/26769; qfn_engine.py:2054)` |
| 43 | `resume` | engine->server | json | `RESUME <reused>  (generate.cpp; qfn_engine.py:2067)` |
| 44 | `reused` | engine->server | json | `REUSED <n>  (generate.cpp:28295)` |
| 45 | `rhb` | engine->server | json | `RHB rid=<id> stage=<s> done=<n> new=<n> reused=<n> pass=<i>/<n> ms=<ms> stage_ms=<ms> pos0=<n> chunk=<n> [slot=<b>]  (generate.cpp:14224; qfn_engine.py:1810)` |
| 46 | `rdone` | engine->server | json | `RDONE rid=<id> new=<n> ms=<ms> [stage_ms=<ms>]  (generate.cpp:28262; qfn_engine.py _rdone)` |
| 47 | `done` | engine->server | json | `DONE <produced> <prompt> <prompt_ms> <decode_ms> <finish> <draft_acc> <draft_off> <resume> <hits> <lookups> <ram_reads> <file_reads> <file_mb> <read_n> <offload> <chain> [chunk=...] [experts_streamed=...] [paused_layer=... paused_chunk=... paused_at=...]  (generate.cpp:29133; qfn_engine.py _parse_done)` |
| 48 | `bdone` | engine->server | json | `BDONE <slot> <produced> <finish> <ms> [<hits> <lookups> <drafts_acc> <drafts_off>]  (generate.cpp:18562; qfn_engine.py:2130)` |
| 49 | `badm` | engine->server | json | `BADM <slot> <ok> [<reason>]  (generate.cpp:20122/29458; qfn_engine.py:2085)` |
| 50 | `bq` | engine->server | json | `BQ <slot> <admit>  (generate.cpp:20860; qfn_engine.py:2089)` |
| 51 | `brp` | engine->server | json | `BRP <slot> <pos> <total> <mib> <ms> new_read=<n> read_ms=<ms> [stage_ms=<ms>]  (generate.cpp:19138/22140; SLOT_LINES)` |
| 52 | `bra` | engine->server | json | `BRA <slot> 1 prompt=<n> reused=<n> read_ms=<ms> wait_ms=<ms> [stage_ms=<ms>] | BRA <slot> 0 <reason> [kept=<n>]  (generate.cpp:19168/21291/21686; qfn_engine.py:1482)` |
| 53 | `bre` | engine->server | json | `BRE <slot> <msg>  (generate.cpp; SLOT_LINES)` |
| 54 | `yielded` | engine->server | json | `YIELDED <slot> <tokens_read>  (generate.cpp:29130; qfn_engine.py:2093)` |
| 55 | `err` | engine->server | json | `ERR <msg>  (everywhere; qfn_engine.py:1397/2097)` |
| 56 | `fatal` | engine->server | json | `FATAL <msg>  (generate.cpp:25190)` |
| 57 | `bstat` | engine->server | json | `BSTAT <windows> <rows> <active> <elapsed_ms>  (generate.cpp:16848; qfn_engine.py:797)` |
| 58 | `pstat` | engine->server | json | `PSTAT <stages> <elapsed_us> <us>...  (generate.cpp:19839; qfn_engine.py:811)` |
| 59 | `stat` | engine->server | json | `STAT tok_s=... ms_tok=... [vram_hit=...] [v]ram_fetch=... disk=... promo=... vram_used=... ... active=<n>  (generate.cpp:16816; qfn_engine.py _parse_stat)` |
| 60 | `hmem` | engine->server | json | `HMEM <pinned> <whole> <slots> <bytes>...  (qfn_engine.py:1450)` |
| 61 | `kmem` | engine->server | json | `KMEM <cards> (<device> <total> <free> [<givable>])...  (qfn_engine.py:1459)` |
| 62 | `bidle` | engine->server | json | `BIDLE <slot>  (generate.cpp; qfn_engine.py:1441)` |
| 63 | `vram_report` | engine->server | json | `VRAM dev=<n> pci=<s> total=... free=... weights=... kv=... ...  |  VRAM reserve_mib=... ...  (generate.cpp:16067/16390/16603; qfn_engine.py:1902)` |
| 64 | `vlent` | engine->server | json | `VLENT free_mib=<n> cache_mib=<n>  (generate.cpp:18218)` |
| 65 | `vreclaimed` | engine->server | json | `VRECLAIMED cache_mib=<n>  (generate.cpp:18051)` |
| 66 | `session` | engine->server | json | `SESSION <done> <total>  (generate.cpp:24888)` |
| 67 | `swait` | engine->server | json | `SWAIT <phase> <seconds>  (generate.cpp:24895)` |
| 68 | `saved` | engine->server | json | `SAVED <entries> <bytes> <ms>  (generate.cpp:25067)` |
| 69 | `restored` | engine->server | json | `RESTORED <entries> <bytes> <ms>  (generate.cpp:25219)` |
| 70 | `serr` | engine->server | json | `SERR <kind> <published> <msg>  (generate.cpp:24881)` |
| 71 | `paused` | engine->server | json | `BPAUSE <slot> <cause> <bytes>  (ARCH 1.2; the interim line protocol's form - no engine prints it today)` |
| 72 | `resumed` | engine->server | json | `BRESUME <slot> <paused_ms>  (ARCH 1.2; the interim line protocol's form - no engine prints it today)` |
| 73 | `bwait` | engine->server | json | `BWAIT <slot> <reason>  (ARCH 1.2; the interim line protocol's form - no engine prints it today)` |
| 74 | `bplace` | engine->server | json | `BPLACE <slot> <mode> <tier> [conv=<id>]  (PLAN-p5-conv-identity item 1: the engine's BGEN intake writes it once the engine places - generate.cpp; qfn_engine.py's line parser reads it)` |
| 75 | `conv_sent` | engine->server | json | `` |
| 76 | `blp` | engine->server | json | `` |

## Fields

### `token` (kind 1)

One generated token, solo request.  flags = 0.  req = the request's id.

| field | type | |
|---|---|---|
| `req` | u32 |  |
| `tokens` | tokens |  |
| `flags` | u16 |  |

### `batch_token` (kind 2)

One generated token in batch slot <slot>.  flags carries the slot (0..65535); req = request id.

| field | type | |
|---|---|---|
| `req` | u32 |  |
| `tokens` | tokens |  |
| `flags` | u16 |  |

### `hello` (kind 3)

Stage 1 of the startup handshake (D-006): the engine announces the wire proto and the schema hash it was generated from, its family, version and build stamp, and its capabilities (the kv the server checks before it sends settings).  No line-protocol form today: the engines print no handshake at all (docs/design/arch14/D-handshake.md section 0).

| field | type | |
|---|---|---|
| `proto` | u32 |  |
| `schema_hash` | str |  |
| `family` | str |  |
| `version` | str |  |
| `build_stamp` | str |  |
| `caps` | kv |  |

### `hello_ack` (kind 4)

Stage 2 of the startup handshake (D-006): the server answers with the proto and schema hash it was generated from (the engine checks them; a mismatch stops the load with both values, ERR-12) and the settings it resolved for this engine.  No line-protocol form today (D-handshake.md section 0).

| field | type | |
|---|---|---|
| `proto` | u32 |  |
| `schema_hash` | str |  |
| `settings` | kv |  |

### `gen` (kind 20)

A solo request: read the prompt, make max_new tokens.  sampling = the optional key table (temperature, top_p, top_k, min_p, penalty_*, seed, cvec, ckpt, cont, pin, img_keys, turbo_*, ...; absent key = default).  conv/gt are the identity fields (LIFE-I5; PLAN-p5-conv-identity item 1): conv = the server's conversation id, a lookup hint and display key only - the engine matches a request's conversation by its prompt's start, never by the id; gt = the open reply's generation tail, the prompt's last gt tokens are the reply in progress and the conversation's key is the prompt minus them.  The line carries them as conv=/gt= keys among the sampling keys (the engine's key parse skips unknown keys until an intake reads them).  rank = the request's rank 0-9 (P5 item 4, SCHED-4): in the text line it rides the k=v table as `rank=N`; absent = the default 5.

| field | type | |
|---|---|---|
| `max_new` | i64 |  |
| `rank` | i32 | optional |
| `sampling` | kv | optional |
| `conv` | i64 | optional |
| `gt` | i64 | optional |
| `tokens` | tokens |  |

### `geni` (kind 21)

A picture request: the embeddings' file path plus the prompt tokens.  conv/gt: the identity fields, as for gen (LIFE-I5).  rank rides the k=v table as `rank=N`; absent = the default 5.

| field | type | |
|---|---|---|
| `max_new` | i64 |  |
| `rank` | i32 | optional |
| `file` | str |  |
| `sampling` | kv | optional |
| `conv` | i64 | optional |
| `gt` | i64 | optional |
| `tokens` | tokens |  |

### `bgen` (kind 22)

A request admitted into a batch slot: its prompt is read and decoded in that slot.  The engine places it (SCHED-3, D-003 - the server sends the tokens, the rank and the conversation hint and never picks a row): the engine-placed form of the line drops <slot>, the engine chooses the row and reports the placement on BPLACE (kind 74).  A line that names the slot is the old form's, and the engine honours it (tools/qwen4/restore_check.py and tools/test_bench.py send it directly).  conv/gt: the identity fields, as for gen (LIFE-I5).  rank = the request's rank 0-9 (P5 item 4, SCHED-4): in the text line it rides the k=v table as `rank=N`; absent = the default 5.  logit_bias (batch-logit-bias): the request's token biases ride the k=v table as `logit_bias=<id>:<bias>,<id>:<bias>,...` - ids decimal and ascending, each bias -100..100 printed %.9g (serve/logit_bias.py engine_key, server.py sampling_keys' bias_key), -100 a ban (the engine's -inf, saguaro_qfn/core/logit_bias.hpp); absent = no bias.  The slot applies it before the penalties and the temperature, a greedy row taking the biased argmax.  prio (P4, SAGUARO_PRIORITY_READS): the request's queue level rides the k=v table as `prio=0|1|2` (low, normal, high), sent only with the switch on; the engine cuts a low or normal read in flight for a queued high admission (BRA <slot> 0 yield kept=<n>; the driver sends the line again and the read goes on in its slot) and never gives a high read's turn away; absent = none (the read schedules as before).  Up to one entry per vocabulary id (the slot keeps the bias dense, so the count costs nothing at sampling time; a 100K-entry ban is ~1.1 MB of line, carried whole - no line cap on either side): a list longer than the vocabulary, an id outside it, a duplicate or a bad value refuses the line (BQ <slot> 0, then ERR logit_bias: <reason>; the server refuses the same first, a 400) - never truncated.

| field | type | |
|---|---|---|
| `slot` | i32 | optional |
| `max_new` | i64 |  |
| `rank` | i32 | optional |
| `sampling` | kv | optional |
| `conv` | i64 | optional |
| `gt` | i64 | optional |
| `tokens` | tokens |  |

### `bgeni` (kind 23)

A picture request admitted into a batch slot.  As for bgen: the engine places it (the engine-placed form drops <slot>, the placement is reported on BPLACE; the old form's pinned slot is honoured), and conv/gt are the identity fields (LIFE-I5).  rank = the request's rank 0-9 (P5 item 4, SCHED-4): in the text line it rides the k=v table as `rank=N`; absent = the default 5.  logit_bias: as for bgen (`logit_bias=<id>:<bias>,...`, up to one entry per vocabulary id).  prio: as for bgen (`prio=0|1|2`, the switch on only).

| field | type | |
|---|---|---|
| `slot` | i32 | optional |
| `max_new` | i64 |  |
| `rank` | i32 | optional |
| `file` | str |  |
| `sampling` | kv | optional |
| `conv` | i64 | optional |
| `gt` | i64 | optional |
| `tokens` | tokens |  |

### `stop` (kind 24)

End the request in flight at its next token (the engine answers with its DONE).

(no fields)

### `bstop` (kind 25)

End batch slot <slot> at its next window; the engine answers BDONE (or BRA 0 cancel kept=<n>).

| field | type | |
|---|---|---|
| `slot` | i32 |  |

### `byield` (kind 26)

A prompt read gives way to a waiting request; the engine answers YIELDED when the read ended.

| field | type | |
|---|---|---|
| `slot` | i32 |  |

### `vram_target` (kind 27)

Set (or, bare, query) the VRAM reserve between requests; the engine answers a vram_report.

| field | type | |
|---|---|---|
| `reserve_mib` | i64 | optional |

### `vlend` (kind 28)

The picture encoder lends the model card's VRAM: keep <mib> MiB free for it.  Answered by vlent (or ERR).

| field | type | |
|---|---|---|
| `mib` | i64 |  |

### `vreclaim` (kind 29)

Take the encoder's lend back.  Answered by vreclaimed (or ERR).

(no fields)

### `quit` (kind 30)

Save the conversations, free the memory, exit (the server's shutdown path).

(no fields)

### `conv_out` (kind 31)

Several copies of one model behind one server (serve/host_copies.py): the idle conversation that <tokens> continue leaves this engine.  Its state is saved (unless its file is current), the engine forgets it without deleting the file, and answers conv_sent - from then on the file is the server's to hand to another copy (conv_in).  No line-protocol form.

| field | type | |
|---|---|---|
| `id` | i64 |  |
| `tokens` | tokens |  |

### `conv_in` (kind 32)

The saved conversation in <file> is this engine's from now on: the engine renames it into its own session folder (the rename is the change of owner) and finds it for the requests after this frame.  A file of another model or layout, or one that is gone, is left alone and said in the log.  No line-protocol form.

| field | type | |
|---|---|---|
| `file` | str |  |

### `ready` (kind 40)

The load finished: the context window, and whether STOP is honoured.  Before it: info lines.

| field | type | |
|---|---|---|
| `max_context` | i64 |  |
| `stop` | bool |  |

### `info` (kind 41)

An engine fact, any time: engine=, batch_slots=, slot_admit=, sess_event=..., exit_save_s=..., vision_lend=...  The keys are the engine's to choose, so the wire form is a k=v map; values are i64 | f64 | bool | str.

| field | type | |
|---|---|---|
| `entries` | kv |  |

### `pp` (kind 42)

Prompt-read progress: done of total tokens, the read's clock, the mean prefill rate.

| field | type | |
|---|---|---|
| `done` | i64 |  |
| `total` | i64 |  |
| `ms` | f64 |  |
| `rate` | f64 | optional |
| `new_read` | i64 |  |
| `read_ms` | f64 |  |
| `rid` | i64 |  |
| `stage_ms` | f64 | optional |

### `resume` (kind 43)

The read on these lines continues from <reused> prompt tokens already held (printed before the first PP).

| field | type | |
|---|---|---|
| `reused` | i64 |  |

### `reused` (kind 44)

The prompt will be read; the first window comes next.

| field | type | |
|---|---|---|
| `tokens_read` | i64 |  |

### `rhb` (kind 45)

Read heartbeat, about four times a second while a prompt is read (U5).

| field | type | |
|---|---|---|
| `rid` | i64 |  |
| `stage` | str |  |
| `done` | i64 |  |
| `new` | i64 |  |
| `reused` | i64 |  |
| `pass_i` | i64 |  |
| `pass_n` | i64 |  |
| `ms` | f64 |  |
| `stage_ms` | f64 | optional |
| `pos0` | i64 | optional |
| `chunk` | i64 | optional |
| `slot` | i32 | optional |

### `rdone` (kind 46)

The read on the control lines ended (per-request stats).

| field | type | |
|---|---|---|
| `rid` | i64 |  |
| `new` | i64 |  |
| `ms` | f64 |  |
| `stage_ms` | f64 | optional |

### `done` (kind 47)

A request ended: its figures.  finish: stop | length | cancel | nonfinite | ...  The bracketed fields are the engine's newer suffixes.  paused_layer/paused_chunk/paused_at (P125j, appended last) say WHERE a cancelled request's read paused between two layers of a chunk (layer l of chunk c, at token p) - the cancel response names the pause position from them (server.py:7810-7815); absent unless the read paused.

| field | type | |
|---|---|---|
| `produced` | i64 |  |
| `prompt` | i64 |  |
| `prompt_ms` | f64 |  |
| `decode_ms` | f64 |  |
| `finish` | str |  |
| `draft_accepted` | i64 |  |
| `draft_offered` | i64 |  |
| `resume` | i64 |  |
| `hits` | i64 |  |
| `lookups` | i64 |  |
| `ram_reads` | i64 |  |
| `file_reads` | i64 |  |
| `file_mb` | f64 |  |
| `read_tokens` | i64 |  |
| `offload` | i64 |  |
| `chain` | str |  |
| `chunk` | i64 | optional |
| `experts_streamed` | i64 | optional |
| `paused_layer` | i64 | optional |
| `paused_chunk` | i64 | optional |
| `paused_at` | i64 | optional |

### `bdone` (kind 48)

Batch slot <slot>'s request ended, with its own figures (the last four: engine 0.1.50+).

| field | type | |
|---|---|---|
| `slot` | i32 |  |
| `produced` | i64 |  |
| `finish` | str |  |
| `ms` | f64 |  |
| `hits` | i64 | optional |
| `lookups` | i64 | optional |
| `drafts_accepted` | i64 | optional |
| `drafts_offered` | i64 | optional |

### `badm` (kind 49)

An admission ended without decoding: ok=1 the slot took the request and stopped it, ok=0 a refusal (reason: ram | solo | vram | ...).

| field | type | |
|---|---|---|
| `slot` | i32 |  |
| `ok` | bool |  |
| `reason` | str | optional |

### `bq` (kind 50)

SAGUARO_SLOT_ADMIT: admit=1 the prompt is read beside the slots, on the slot's own lines.

| field | type | |
|---|---|---|
| `slot` | i32 |  |
| `admit` | bool |  |

### `brp` (kind 51)

A slot's read progress (the slot leg's PP).

| field | type | |
|---|---|---|
| `slot` | i32 |  |
| `pos` | i64 |  |
| `total` | i64 |  |
| `mib` | f64 |  |
| `ms` | f64 |  |
| `new_read` | i64 |  |
| `read_ms` | f64 |  |
| `stage_ms` | f64 | optional |

### `bra` (kind 52)

A slot's read ended: ok=1 it finished (the figures), ok=0 it was refused or stopped (reason: ram | solo | cancel | yield - P4's priority cut, the driver sends the BGEN again; kept = the tokens the slot still holds).

| field | type | |
|---|---|---|
| `slot` | i32 |  |
| `ok` | bool |  |
| `prompt` | i64 | optional |
| `reused` | i64 | optional |
| `read_ms` | f64 | optional |
| `wait_ms` | f64 | optional |
| `stage_ms` | f64 | optional |
| `reason` | str | optional |
| `kept` | i64 | optional |

### `bre` (kind 53)

A slot's read errored (the words go to the log and the request).

| field | type | |
|---|---|---|
| `slot` | i32 |  |
| `msg` | str |  |

### `yielded` (kind 54)

The read gave way (BYIELD): <tokens_read> tokens were read before it stopped.

| field | type | |
|---|---|---|
| `slot` | i32 |  |
| `tokens_read` | i64 |  |

### `err` (kind 55)

A request or the engine failed; the words end the request (a fatal ERR ends the engine - P124s).

| field | type | |
|---|---|---|
| `msg` | str |  |

### `fatal` (kind 56)

An unrecoverable failure after the device state changed: the engine says so and ends.

| field | type | |
|---|---|---|
| `msg` | str |  |

### `bstat` (kind 57)

The batch windows' verifier sample (opt-in): windows seen, rows processed, rows active, the window's clock.

| field | type | |
|---|---|---|
| `windows` | i64 |  |
| `processed_rows` | i64 |  |
| `active_rows` | i64 |  |
| `elapsed_ms` | i64 |  |

### `pstat` (kind 58)

Host scheduling spans: how many stages, the window's clock, each stage's in-flight microseconds.

| field | type | |
|---|---|---|
| `stages` | i64 |  |
| `elapsed_us` | i64 |  |
| `in_flight_us` | ints |  |

### `stat` (kind 59)

The batch windows' Monitor sample (tiers: vram_hit, the drafts).  Today's line spells the third key vram_fetch or ram_fetch with the tier; the wire form names it ram_fetch.  vram_hit is the share of routed experts found in VRAM (0..1; the dashboard's tier series and a PROM_STAT gauge read it), emitted only when the tier sample has a hit rate - optional.

| field | type | |
|---|---|---|
| `tok_s` | f64 |  |
| `ms_tok` | f64 |  |
| `vram_hit` | f64 | optional |
| `ram_fetch` | f64 |  |
| `disk` | f64 |  |
| `promo` | f64 |  |
| `vram_used` | i64 |  |
| `vram_slots` | i64 |  |
| `ram_used` | i64 |  |
| `ram_gb` | f64 |  |
| `vram_gb` | f64 |  |
| `disk_gb` | f64 |  |
| `draft_acc` | i64 |  |
| `draft_off` | i64 |  |
| `active` | i32 |  |

### `hmem` (kind 60)

RAM for the K/V host copies: pinned bytes, the whole, then each slot's bytes.

| field | type | |
|---|---|---|
| `pinned` | i64 |  |
| `whole` | i64 |  |
| `slot_bytes` | ints |  |

### `kmem` (kind 61)

Context memory per card.  Today's line repeats one record per card; the wire form keeps four parallel lists (same order).

| field | type | |
|---|---|---|
| `devices` | ints |  |
| `totals` | ints |  |
| `frees` | ints |  |
| `givables` | ints |  |

### `bidle` (kind 62)

SAGUARO_ELASTIC_IDLE parked the slot's conversation: it holds nothing.

| field | type | |
|---|---|---|
| `slot` | i32 |  |

### `vram_report` (kind 63)

The answer to a vram_target: the card's memory map (dev=...) or the reserve state (reserve_mib=...).  The keys are the engine's, so the wire form is a k=v map.

| field | type | |
|---|---|---|
| `entries` | kv |  |

### `vlent` (kind 64)

The VLEND landed: the card's free MiB and what the expert cache still maps.

| field | type | |
|---|---|---|
| `free_mib` | i64 |  |
| `cache_mib` | i64 |  |

### `vreclaimed` (kind 65)

The VRECLAIM landed: what the expert cache still maps.

| field | type | |
|---|---|---|
| `cache_mib` | i64 |  |

### `session` (kind 66)

Session save/restore progress: done of total.

| field | type | |
|---|---|---|
| `done` | i64 |  |
| `total` | i64 |  |

### `swait` (kind 67)

A session step waits <seconds> more in <phase> (the shutdown budget's countdown).

| field | type | |
|---|---|---|
| `phase` | str |  |
| `seconds` | i64 |  |

### `saved` (kind 68)

The conversations were saved: how many, how many bytes, how long.

| field | type | |
|---|---|---|
| `entries` | i64 |  |
| `bytes` | i64 |  |
| `ms` | f64 |  |

### `restored` (kind 69)

The session file was restored: how many, how many bytes, how long.

| field | type | |
|---|---|---|
| `entries` | i64 |  |
| `bytes` | i64 |  |
| `ms` | f64 |  |

### `serr` (kind 70)

A session error: its kind, whether the request saw it, and the words.

| field | type | |
|---|---|---|
| `kind` | str |  |
| `published` | bool |  |
| `msg` | str |  |

### `paused` (kind 71)

The engine paused slot <slot>'s conversation: its row and VRAM are released (<bytes>), and the slot id stays reserved for that conversation.  cause: memory | game | vision | card_in_use | deadlock_break.  ARCH's paused{cause, bytes}.

| field | type | |
|---|---|---|
| `slot` | i32 |  |
| `cause` | str |  |
| `bytes` | i64 |  |

### `resumed` (kind 72)

Slot <slot>'s conversation resumed: it was paused <paused_ms> ms.  ARCH's resumed{ms}.

| field | type | |
|---|---|---|
| `slot` | i32 |  |
| `paused_ms` | i64 |  |

### `bwait` (kind 73)

An admission or growth on slot <slot> is waiting (memory, game, vision encode, card in use).  reason: memory | game | vision | card_in_use | deadlock_break.  ARCH's queued{pos, reason}, slot-shaped.

| field | type | |
|---|---|---|
| `slot` | i32 |  |
| `reason` | str |  |

### `bplace` (kind 74)

The engine's placement report for one admitted batch request (LIFE-I6, SCHED-3): the row it placed the request in, the conversation's mode (continue / branch / new - the continuation match's answer, LIFE-I5), the tier the prefix came from as the placement saw it at intake (slot: the row's own held state serves the prompt's start; none: a fresh read - the read's own source, an idle slot's copy or the RAM / session-file cache, rides the lines that report the read), and the conversation id the request was given (a display key only; absent for an anonymous request).  The reused tokens and the read's time ride the lines that already carry them (BRA's reused= / read_ms=, RHB, BDONE and DONE).  This plan's addition: no line protocol carries it until the engine's BGEN intake reports its placement.

| field | type | |
|---|---|---|
| `slot` | i32 |  |
| `mode` | str |  |
| `tier` | str |  |
| `conv` | i64 | optional |

### `conv_sent` (kind 75)

conv_out's answer: ok and the file the conversation is in (<held> tokens), or ok = false - no idle conversation those tokens continue, no session folder, a write that failed, or a request that took it up meanwhile; the engine then still has what it had.

| field | type | |
|---|---|---|
| `id` | i64 |  |
| `ok` | bool |  |
| `file` | str |  |
| `held` | i64 |  |

### `blp` (kind 76)

One written token's logprob row: the LP line's fields after the tag - `<id> <logprob> <id>:<logprob> ...`, -inf and nan as printf spells them (serve/server.py's parse_lp) - written before the token's batch_token, for a bgen that asked (its sampling table's logprobs=<n>, 0..20 alternatives; the host clamps).  The logprob is of the token as written, over the softmax of the row's logits after the request's penalties at temperature 1, before top_k / top_p / min_p; the alternatives are the row's most likely, most likely first (ties: the lower id).

| field | type | |
|---|---|---|
| `slot` | i32 |  |
| `lp` | str |  |

## Codecs

- C++: `runtime/wire/wire_gen.hpp` / `wire_gen.cpp` (namespace `saguaro::wire`): one
  struct per message, `encode_<name>` / `decode_<name>`, `split_frame`, `wire_error`;
  the two-stage startup handshake (D-006) is `runtime/wire/handshake.hpp` / `.cpp`:
  `engine_hello` / `hello_ack` / `check_engine_hello` / `check_hello_ack`,
  `handshake_error`.
- Python: `serve/wire/wire_gen.py` (`serve.wire`): `encode(name, obj)`,
  `decode_frame(data) -> (name, dict)`, `WireError`, `PROTO`, `SCHEMA_HASH`;
  the handshake is `serve/wire/handshake.py` with the same four entries, `HandshakeError`.
- Tests: `serve/test_wire_codec.py` (Python round-trips),
  `tools/test_wire_cpp_codec.py` (compiles and runs `runtime/wire/tests/wire_gen_test.cpp`
  with the host compiler - CPU only); the handshake's pipe-pair tests are
  `serve/test_wire_handshake.py` and `tools/test_wire_cpp_handshake.py`;
  the fuzz target's bounded runs are `serve/test_wire_fuzz.py` and
  `tools/test_wire_cpp_fuzz.py`, and the replay fixture's tests (PLAN-p5-fuzz-replay)
  are `serve/test_wire_replay.py` and `tools/test_wire_cpp_replay.py` - the fixture
  `wire/fixtures/replay-exchange.frames`, recorded by `tools/wire/record_replay.py`.
- Fuzz: `python3 tools/wire/fuzz_decode.py --seed 1 --iterations 20000`, or the bounded
  `--seconds 60` (CPU; the decoder must fail loudly or succeed - never anything else);
  the C++ target is `runtime/wire/tests/wire_fuzz.cpp` - a libFuzzer entry under clang,
  a standalone deterministic driver under any host compiler.
