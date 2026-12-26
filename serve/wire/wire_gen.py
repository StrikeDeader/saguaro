"""serve/wire/wire_gen.py - the wire codecs, generated from wire/schema.toml.

GENERATED - do not edit by hand:  python3 tools/wire/gen.py   (--check verifies it against wire/schema.toml)

The one source of every engine<->server message (ref/ARCH-saguaro.md "Wire 3", D-006): PROTO and
SCHEMA_HASH are the handshake's two check values (ERR-12), MESSAGES the schema's messages, and
encode()/decode_frame() the codec.  The framing: frame = u32 length | u8 kind | header | optional
binary payload, little-endian, length counting the bytes after the length field; the TOKEN kinds
carries the fixed binary header {u32 req, u16 n, u16 flags} + n x i32 and no JSON, every other kind a
NUL-terminated UTF-8 JSON object whose optional integer "bin" is the payload's byte count.

Nothing switches to the wire yet: the interim text protocol stays in charge until EngineClient (P5
item 3) lands.  A bad frame raises WireError - loudly, never silently resynchronised (ARCH 1).
"""
from __future__ import annotations

import json as _json
import struct as _struct

# GENERATED - do not edit by hand:  python3 tools/wire/gen.py   (--check verifies it against wire/schema.toml)

PROTO = 3
SCHEMA_NAME = "saguaro-wire"
SCHEMA_HASH = "sha256:5bf24851cf3d58d82cea7b370beebfd33b1b0becb9a9e75dadbc5a6a2d292a2b"

#: the largest frame the decoder accepts
MAX_FRAME = 1 << 28


class WireError(Exception):
    """A bad frame: a bad length, an unknown kind, a truncated or wrongly typed header."""


class Field:
    __slots__ = ("name", "type", "optional")

    def __init__(self, name, type_, optional):
        self.name = name
        self.type = type_
        self.optional = optional

    def __repr__(self):
        return f"Field({self.name!r}, {self.type!r}, optional={self.optional})"


class Message:
    __slots__ = ("name", "kind", "direction", "frame", "line", "note", "fields")

    def __init__(self, name, kind, direction, frame, line, note, fields):
        self.name = name
        self.kind = kind
        self.direction = direction
        self.frame = frame
        self.line = line
        self.note = note
        self.fields = tuple(fields)

    @property
    def token_frame(self) -> bool:
        return self.frame == "token"

    def __repr__(self):
        return f"Message({self.name!r}, kind={self.kind}, {self.direction})"


MESSAGES = [
Message(
    'token', 1, 'engine->server', 'token',
    "T <id>  (serve/qfn_engine.py _control's T branch; generate.cpp's BT/T writers)",
    "One generated token, solo request.  flags = 0.  req = the request's id.",
    (
    Field('req', 'u32', False),
    Field('tokens', 'tokens', False),
    Field('flags', 'u16', False),
    ),
),
Message(
    'batch_token', 2, 'engine->server', 'token',
    'BT <slot> <id>  (SLOT_LINES; generate.cpp:19170/19263)',
    'One generated token in batch slot <slot>.  flags carries the slot (0..65535); req = request id.',
    (
    Field('req', 'u32', False),
    Field('tokens', 'tokens', False),
    Field('flags', 'u16', False),
    ),
),
Message(
    'hello', 3, 'engine->server', 'json',
    '',
    'Stage 1 of the startup handshake (D-006): the engine announces the wire proto and the schema hash it was generated from, its family, version and build stamp, and its capabilities (the kv the server checks before it sends settings).  No line-protocol form today: the engines print no handshake at all (docs/design/arch14/D-handshake.md section 0).',
    (
    Field('proto', 'u32', False),
    Field('schema_hash', 'str', False),
    Field('family', 'str', False),
    Field('version', 'str', False),
    Field('build_stamp', 'str', False),
    Field('caps', 'kv', False),
    ),
),
Message(
    'hello_ack', 4, 'server->engine', 'json',
    '',
    'Stage 2 of the startup handshake (D-006): the server answers with the proto and schema hash it was generated from (the engine checks them; a mismatch stops the load with both values, ERR-12) and the settings it resolved for this engine.  No line-protocol form today (D-handshake.md section 0).',
    (
    Field('proto', 'u32', False),
    Field('schema_hash', 'str', False),
    Field('settings', 'kv', False),
    ),
),
Message(
    'gen', 20, 'server->engine', 'json',
    "GEN <max_new> [k=v ...] <id,id,...>  (server.py:2590-2594, qfn_engine.py:3095; generate.cpp:25246's GEN parse: the optional sampling keys sit between max_new and the ids)",
    "A solo request: read the prompt, make max_new tokens.  sampling = the optional key table (temperature, top_p, top_k, min_p, penalty_*, seed, cvec, ckpt, cont, pin, img_keys, turbo_*, ...; absent key = default).  conv/gt are the identity fields (LIFE-I5; PLAN-p5-conv-identity item 1): conv = the server's conversation id, a lookup hint and display key only - the engine matches a request's conversation by its prompt's start, never by the id; gt = the open reply's generation tail, the prompt's last gt tokens are the reply in progress and the conversation's key is the prompt minus them.  The line carries them as conv=/gt= keys among the sampling keys (the engine's key parse skips unknown keys until an intake reads them).  rank = the request's rank 0-9 (P5 item 4, SCHED-4): in the text line it rides the k=v table as `rank=N`; absent = the default 5.",
    (
    Field('max_new', 'i64', False),
    Field('rank', 'i32', True),
    Field('sampling', 'kv', True),
    Field('conv', 'i64', True),
    Field('gt', 'i64', True),
    Field('tokens', 'tokens', False),
    ),
),
Message(
    'geni', 21, 'server->engine', 'json',
    "GENI <max_new> [k=v ...] <file> <id,id,...>  (server.py:2590-2594, qfn_engine.py:3095; generate.cpp:25293's GENI parse: the same keys, and the file is the first token without an '=')",
    "A picture request: the embeddings' file path plus the prompt tokens.  conv/gt: the identity fields, as for gen (LIFE-I5).  rank rides the k=v table as `rank=N`; absent = the default 5.",
    (
    Field('max_new', 'i64', False),
    Field('rank', 'i32', True),
    Field('file', 'str', False),
    Field('sampling', 'kv', True),
    Field('conv', 'i64', True),
    Field('gt', 'i64', True),
    Field('tokens', 'tokens', False),
    ),
),
Message(
    'bgen', 22, 'server->engine', 'json',
    "BGEN <max_new> [k=v ...] <id,id,...>  (qfn_engine.py:2574/2584; generate.cpp:20985's BGEN parse, 20932's conv_place: the engine-placed form names no slot - the engine places the row and reports it on BPLACE (20923).  The optional sampling keys, conv=/gt= among them, sit between max_new and the ids.  A line that names the slot is the old form's, and the engine honours it)",
    "A request admitted into a batch slot: its prompt is read and decoded in that slot.  The engine places it (SCHED-3, D-003 - the server sends the tokens, the rank and the conversation hint and never picks a row): the engine-placed form of the line drops <slot>, the engine chooses the row and reports the placement on BPLACE (kind 74).  A line that names the slot is the old form's, and the engine honours it (tools/qwen4/restore_check.py and tools/test_bench.py send it directly).  conv/gt: the identity fields, as for gen (LIFE-I5).  rank = the request's rank 0-9 (P5 item 4, SCHED-4): in the text line it rides the k=v table as `rank=N`; absent = the default 5.  logit_bias (batch-logit-bias): the request's token biases ride the k=v table as `logit_bias=<id>:<bias>,<id>:<bias>,...` - ids decimal and ascending, each bias -100..100 printed %.9g (serve/logit_bias.py engine_key, server.py sampling_keys' bias_key), -100 a ban (the engine's -inf, saguaro_qfn/core/logit_bias.hpp); absent = no bias.  The slot applies it before the penalties and the temperature, a greedy row taking the biased argmax.  prio (P4, SAGUARO_PRIORITY_READS): the request's queue level rides the k=v table as `prio=0|1|2` (low, normal, high), sent only with the switch on; the engine cuts a low or normal read in flight for a queued high admission (BRA <slot> 0 yield kept=<n>; the driver sends the line again and the read goes on in its slot) and never gives a high read's turn away; absent = none (the read schedules as before).  Up to one entry per vocabulary id (the slot keeps the bias dense, so the count costs nothing at sampling time; a 100K-entry ban is ~1.1 MB of line, carried whole - no line cap on either side): a list longer than the vocabulary, an id outside it, a duplicate or a bad value refuses the line (BQ <slot> 0, then ERR logit_bias: <reason>; the server refuses the same first, a 400) - never truncated.",
    (
    Field('slot', 'i32', True),
    Field('max_new', 'i64', False),
    Field('rank', 'i32', True),
    Field('sampling', 'kv', True),
    Field('conv', 'i64', True),
    Field('gt', 'i64', True),
    Field('tokens', 'tokens', False),
    ),
),
Message(
    'bgeni', 23, 'server->engine', 'json',
    'BGENI <max_new> [k=v ...] <embeddings file> <id,id,...>  (qfn_engine.py:2574; as for bgen: the engine-placed form names no slot, the engine places it and reports the row on BPLACE)',
    "A picture request admitted into a batch slot.  As for bgen: the engine places it (the engine-placed form drops <slot>, the placement is reported on BPLACE; the old form's pinned slot is honoured), and conv/gt are the identity fields (LIFE-I5).  rank = the request's rank 0-9 (P5 item 4, SCHED-4): in the text line it rides the k=v table as `rank=N`; absent = the default 5.  logit_bias: as for bgen (`logit_bias=<id>:<bias>,...`, up to one entry per vocabulary id).  prio: as for bgen (`prio=0|1|2`, the switch on only).",
    (
    Field('slot', 'i32', True),
    Field('max_new', 'i64', False),
    Field('rank', 'i32', True),
    Field('file', 'str', False),
    Field('sampling', 'kv', True),
    Field('conv', 'i64', True),
    Field('gt', 'i64', True),
    Field('tokens', 'tokens', False),
    ),
),
Message(
    'stop', 24, 'server->engine', 'json',
    'STOP  (qfn_engine.py _control; generate.cpp:15749)',
    'End the request in flight at its next token (the engine answers with its DONE).',
    (
    ),
),
Message(
    'bstop', 25, 'server->engine', 'json',
    'BSTOP <slot>  (qfn_engine.py:2173; generate.cpp:24738)',
    'End batch slot <slot> at its next window; the engine answers BDONE (or BRA 0 cancel kept=<n>).',
    (
    Field('slot', 'i32', False),
    ),
),
Message(
    'byield', 26, 'server->engine', 'json',
    'BYIELD <slot>  (qfn_engine.py:2534; generate.cpp:24772)',
    'A prompt read gives way to a waiting request; the engine answers YIELDED when the read ended.',
    (
    Field('slot', 'i32', False),
    ),
),
Message(
    'vram_target', 27, 'server->engine', 'json',
    "VRAM [<reserve_mib>]  (qfn_engine.py:1889; generate.cpp's vram_command)",
    'Set (or, bare, query) the VRAM reserve between requests; the engine answers a vram_report.',
    (
    Field('reserve_mib', 'i64', True),
    ),
),
Message(
    'vlend', 28, 'server->engine', 'json',
    'VLEND <mib>  (serve/server.py:12409; generate.cpp:15753)',
    "The picture encoder lends the model card's VRAM: keep <mib> MiB free for it.  Answered by vlent (or ERR).",
    (
    Field('mib', 'i64', False),
    ),
),
Message(
    'vreclaim', 29, 'server->engine', 'json',
    'VRECLAIM  (serve/server.py; generate.cpp:15753)',
    "Take the encoder's lend back.  Answered by vreclaimed (or ERR).",
    (
    ),
),
Message(
    'quit', 30, 'server->engine', 'json',
    'QUIT  (serve/server.py:3039; generate.cpp:24820)',
    "Save the conversations, free the memory, exit (the server's shutdown path).",
    (
    ),
),
Message(
    'conv_out', 31, 'server->engine', 'json',
    '',
    "Several copies of one model behind one server (serve/host_copies.py): the idle conversation that <tokens> continue leaves this engine.  Its state is saved (unless its file is current), the engine forgets it without deleting the file, and answers conv_sent - from then on the file is the server's to hand to another copy (conv_in).  No line-protocol form.",
    (
    Field('id', 'i64', False),
    Field('tokens', 'tokens', False),
    ),
),
Message(
    'conv_in', 32, 'server->engine', 'json',
    '',
    "The saved conversation in <file> is this engine's from now on: the engine renames it into its own session folder (the rename is the change of owner) and finds it for the requests after this frame.  A file of another model or layout, or one that is gone, is left alone and said in the log.  No line-protocol form.",
    (
    Field('file', 'str', False),
    ),
),
Message(
    'ready', 40, 'engine->server', 'json',
    'READY <max_context> stop  (generate.cpp:16198; qfn_engine.py:1195)',
    'The load finished: the context window, and whether STOP is honoured.  Before it: info lines.',
    (
    Field('max_context', 'i64', False),
    Field('stop', 'bool', False),
    ),
),
Message(
    'info', 41, 'engine->server', 'json',
    "INFO <k>=<v> ...  (qfn_engine.py:1191/1405; generate.cpp's INFO writers)",
    "An engine fact, any time: engine=, batch_slots=, slot_admit=, sess_event=..., exit_save_s=..., vision_lend=...  The keys are the engine's to choose, so the wire form is a k=v map; values are i64 | f64 | bool | str.",
    (
    Field('entries', 'kv', False),
    ),
),
Message(
    'pp', 42, 'engine->server', 'json',
    'PP <done> <total> <ms> <rate> new_read=<n> read_ms=<ms> rid=<id> [stage_ms=<ms>]  (generate.cpp:14578/26769; qfn_engine.py:2054)',
    "Prompt-read progress: done of total tokens, the read's clock, the mean prefill rate.",
    (
    Field('done', 'i64', False),
    Field('total', 'i64', False),
    Field('ms', 'f64', False),
    Field('rate', 'f64', True),
    Field('new_read', 'i64', False),
    Field('read_ms', 'f64', False),
    Field('rid', 'i64', False),
    Field('stage_ms', 'f64', True),
    ),
),
Message(
    'resume', 43, 'engine->server', 'json',
    'RESUME <reused>  (generate.cpp; qfn_engine.py:2067)',
    'The read on these lines continues from <reused> prompt tokens already held (printed before the first PP).',
    (
    Field('reused', 'i64', False),
    ),
),
Message(
    'reused', 44, 'engine->server', 'json',
    'REUSED <n>  (generate.cpp:28295)',
    'The prompt will be read; the first window comes next.',
    (
    Field('tokens_read', 'i64', False),
    ),
),
Message(
    'rhb', 45, 'engine->server', 'json',
    'RHB rid=<id> stage=<s> done=<n> new=<n> reused=<n> pass=<i>/<n> ms=<ms> stage_ms=<ms> pos0=<n> chunk=<n> [slot=<b>]  (generate.cpp:14224; qfn_engine.py:1810)',
    'Read heartbeat, about four times a second while a prompt is read (U5).',
    (
    Field('rid', 'i64', False),
    Field('stage', 'str', False),
    Field('done', 'i64', False),
    Field('new', 'i64', False),
    Field('reused', 'i64', False),
    Field('pass_i', 'i64', False),
    Field('pass_n', 'i64', False),
    Field('ms', 'f64', False),
    Field('stage_ms', 'f64', True),
    Field('pos0', 'i64', True),
    Field('chunk', 'i64', True),
    Field('slot', 'i32', True),
    ),
),
Message(
    'rdone', 46, 'engine->server', 'json',
    'RDONE rid=<id> new=<n> ms=<ms> [stage_ms=<ms>]  (generate.cpp:28262; qfn_engine.py _rdone)',
    'The read on the control lines ended (per-request stats).',
    (
    Field('rid', 'i64', False),
    Field('new', 'i64', False),
    Field('ms', 'f64', False),
    Field('stage_ms', 'f64', True),
    ),
),
Message(
    'done', 47, 'engine->server', 'json',
    'DONE <produced> <prompt> <prompt_ms> <decode_ms> <finish> <draft_acc> <draft_off> <resume> <hits> <lookups> <ram_reads> <file_reads> <file_mb> <read_n> <offload> <chain> [chunk=...] [experts_streamed=...] [paused_layer=... paused_chunk=... paused_at=...]  (generate.cpp:29133; qfn_engine.py _parse_done)',
    "A request ended: its figures.  finish: stop | length | cancel | nonfinite | ...  The bracketed fields are the engine's newer suffixes.  paused_layer/paused_chunk/paused_at (P125j, appended last) say WHERE a cancelled request's read paused between two layers of a chunk (layer l of chunk c, at token p) - the cancel response names the pause position from them (server.py:7810-7815); absent unless the read paused.",
    (
    Field('produced', 'i64', False),
    Field('prompt', 'i64', False),
    Field('prompt_ms', 'f64', False),
    Field('decode_ms', 'f64', False),
    Field('finish', 'str', False),
    Field('draft_accepted', 'i64', False),
    Field('draft_offered', 'i64', False),
    Field('resume', 'i64', False),
    Field('hits', 'i64', False),
    Field('lookups', 'i64', False),
    Field('ram_reads', 'i64', False),
    Field('file_reads', 'i64', False),
    Field('file_mb', 'f64', False),
    Field('read_tokens', 'i64', False),
    Field('offload', 'i64', False),
    Field('chain', 'str', False),
    Field('chunk', 'i64', True),
    Field('experts_streamed', 'i64', True),
    Field('paused_layer', 'i64', True),
    Field('paused_chunk', 'i64', True),
    Field('paused_at', 'i64', True),
    ),
),
Message(
    'bdone', 48, 'engine->server', 'json',
    'BDONE <slot> <produced> <finish> <ms> [<hits> <lookups> <drafts_acc> <drafts_off>]  (generate.cpp:18562; qfn_engine.py:2130)',
    "Batch slot <slot>'s request ended, with its own figures (the last four: engine 0.1.50+).",
    (
    Field('slot', 'i32', False),
    Field('produced', 'i64', False),
    Field('finish', 'str', False),
    Field('ms', 'f64', False),
    Field('hits', 'i64', True),
    Field('lookups', 'i64', True),
    Field('drafts_accepted', 'i64', True),
    Field('drafts_offered', 'i64', True),
    ),
),
Message(
    'badm', 49, 'engine->server', 'json',
    'BADM <slot> <ok> [<reason>]  (generate.cpp:20122/29458; qfn_engine.py:2085)',
    'An admission ended without decoding: ok=1 the slot took the request and stopped it, ok=0 a refusal (reason: ram | solo | vram | ...).',
    (
    Field('slot', 'i32', False),
    Field('ok', 'bool', False),
    Field('reason', 'str', True),
    ),
),
Message(
    'bq', 50, 'engine->server', 'json',
    'BQ <slot> <admit>  (generate.cpp:20860; qfn_engine.py:2089)',
    "SAGUARO_SLOT_ADMIT: admit=1 the prompt is read beside the slots, on the slot's own lines.",
    (
    Field('slot', 'i32', False),
    Field('admit', 'bool', False),
    ),
),
Message(
    'brp', 51, 'engine->server', 'json',
    'BRP <slot> <pos> <total> <mib> <ms> new_read=<n> read_ms=<ms> [stage_ms=<ms>]  (generate.cpp:19138/22140; SLOT_LINES)',
    "A slot's read progress (the slot leg's PP).",
    (
    Field('slot', 'i32', False),
    Field('pos', 'i64', False),
    Field('total', 'i64', False),
    Field('mib', 'f64', False),
    Field('ms', 'f64', False),
    Field('new_read', 'i64', False),
    Field('read_ms', 'f64', False),
    Field('stage_ms', 'f64', True),
    ),
),
Message(
    'bra', 52, 'engine->server', 'json',
    'BRA <slot> 1 prompt=<n> reused=<n> read_ms=<ms> wait_ms=<ms> [stage_ms=<ms>] | BRA <slot> 0 <reason> [kept=<n>]  (generate.cpp:19168/21291/21686; qfn_engine.py:1482)',
    "A slot's read ended: ok=1 it finished (the figures), ok=0 it was refused or stopped (reason: ram | solo | cancel | yield - P4's priority cut, the driver sends the BGEN again; kept = the tokens the slot still holds).",
    (
    Field('slot', 'i32', False),
    Field('ok', 'bool', False),
    Field('prompt', 'i64', True),
    Field('reused', 'i64', True),
    Field('read_ms', 'f64', True),
    Field('wait_ms', 'f64', True),
    Field('stage_ms', 'f64', True),
    Field('reason', 'str', True),
    Field('kept', 'i64', True),
    ),
),
Message(
    'bre', 53, 'engine->server', 'json',
    'BRE <slot> <msg>  (generate.cpp; SLOT_LINES)',
    "A slot's read errored (the words go to the log and the request).",
    (
    Field('slot', 'i32', False),
    Field('msg', 'str', False),
    ),
),
Message(
    'yielded', 54, 'engine->server', 'json',
    'YIELDED <slot> <tokens_read>  (generate.cpp:29130; qfn_engine.py:2093)',
    'The read gave way (BYIELD): <tokens_read> tokens were read before it stopped.',
    (
    Field('slot', 'i32', False),
    Field('tokens_read', 'i64', False),
    ),
),
Message(
    'err', 55, 'engine->server', 'json',
    'ERR <msg>  (everywhere; qfn_engine.py:1397/2097)',
    'A request or the engine failed; the words end the request (a fatal ERR ends the engine - P124s).',
    (
    Field('msg', 'str', False),
    ),
),
Message(
    'fatal', 56, 'engine->server', 'json',
    'FATAL <msg>  (generate.cpp:25190)',
    'An unrecoverable failure after the device state changed: the engine says so and ends.',
    (
    Field('msg', 'str', False),
    ),
),
Message(
    'bstat', 57, 'engine->server', 'json',
    'BSTAT <windows> <rows> <active> <elapsed_ms>  (generate.cpp:16848; qfn_engine.py:797)',
    "The batch windows' verifier sample (opt-in): windows seen, rows processed, rows active, the window's clock.",
    (
    Field('windows', 'i64', False),
    Field('processed_rows', 'i64', False),
    Field('active_rows', 'i64', False),
    Field('elapsed_ms', 'i64', False),
    ),
),
Message(
    'pstat', 58, 'engine->server', 'json',
    'PSTAT <stages> <elapsed_us> <us>...  (generate.cpp:19839; qfn_engine.py:811)',
    "Host scheduling spans: how many stages, the window's clock, each stage's in-flight microseconds.",
    (
    Field('stages', 'i64', False),
    Field('elapsed_us', 'i64', False),
    Field('in_flight_us', 'ints', False),
    ),
),
Message(
    'stat', 59, 'engine->server', 'json',
    'STAT tok_s=... ms_tok=... [vram_hit=...] [v]ram_fetch=... disk=... promo=... vram_used=... ... active=<n>  (generate.cpp:16816; qfn_engine.py _parse_stat)',
    "The batch windows' Monitor sample (tiers: vram_hit, the drafts).  Today's line spells the third key vram_fetch or ram_fetch with the tier; the wire form names it ram_fetch.  vram_hit is the share of routed experts found in VRAM (0..1; the dashboard's tier series and a PROM_STAT gauge read it), emitted only when the tier sample has a hit rate - optional.",
    (
    Field('tok_s', 'f64', False),
    Field('ms_tok', 'f64', False),
    Field('vram_hit', 'f64', True),
    Field('ram_fetch', 'f64', False),
    Field('disk', 'f64', False),
    Field('promo', 'f64', False),
    Field('vram_used', 'i64', False),
    Field('vram_slots', 'i64', False),
    Field('ram_used', 'i64', False),
    Field('ram_gb', 'f64', False),
    Field('vram_gb', 'f64', False),
    Field('disk_gb', 'f64', False),
    Field('draft_acc', 'i64', False),
    Field('draft_off', 'i64', False),
    Field('active', 'i32', False),
    ),
),
Message(
    'hmem', 60, 'engine->server', 'json',
    'HMEM <pinned> <whole> <slots> <bytes>...  (qfn_engine.py:1450)',
    "RAM for the K/V host copies: pinned bytes, the whole, then each slot's bytes.",
    (
    Field('pinned', 'i64', False),
    Field('whole', 'i64', False),
    Field('slot_bytes', 'ints', False),
    ),
),
Message(
    'kmem', 61, 'engine->server', 'json',
    'KMEM <cards> (<device> <total> <free> [<givable>])...  (qfn_engine.py:1459)',
    "Context memory per card.  Today's line repeats one record per card; the wire form keeps four parallel lists (same order).",
    (
    Field('devices', 'ints', False),
    Field('totals', 'ints', False),
    Field('frees', 'ints', False),
    Field('givables', 'ints', False),
    ),
),
Message(
    'bidle', 62, 'engine->server', 'json',
    'BIDLE <slot>  (generate.cpp; qfn_engine.py:1441)',
    "SAGUARO_ELASTIC_IDLE parked the slot's conversation: it holds nothing.",
    (
    Field('slot', 'i32', False),
    ),
),
Message(
    'vram_report', 63, 'engine->server', 'json',
    'VRAM dev=<n> pci=<s> total=... free=... weights=... kv=... ...  |  VRAM reserve_mib=... ...  (generate.cpp:16067/16390/16603; qfn_engine.py:1902)',
    "The answer to a vram_target: the card's memory map (dev=...) or the reserve state (reserve_mib=...).  The keys are the engine's, so the wire form is a k=v map.",
    (
    Field('entries', 'kv', False),
    ),
),
Message(
    'vlent', 64, 'engine->server', 'json',
    'VLENT free_mib=<n> cache_mib=<n>  (generate.cpp:18218)',
    "The VLEND landed: the card's free MiB and what the expert cache still maps.",
    (
    Field('free_mib', 'i64', False),
    Field('cache_mib', 'i64', False),
    ),
),
Message(
    'vreclaimed', 65, 'engine->server', 'json',
    'VRECLAIMED cache_mib=<n>  (generate.cpp:18051)',
    'The VRECLAIM landed: what the expert cache still maps.',
    (
    Field('cache_mib', 'i64', False),
    ),
),
Message(
    'session', 66, 'engine->server', 'json',
    'SESSION <done> <total>  (generate.cpp:24888)',
    'Session save/restore progress: done of total.',
    (
    Field('done', 'i64', False),
    Field('total', 'i64', False),
    ),
),
Message(
    'swait', 67, 'engine->server', 'json',
    'SWAIT <phase> <seconds>  (generate.cpp:24895)',
    "A session step waits <seconds> more in <phase> (the shutdown budget's countdown).",
    (
    Field('phase', 'str', False),
    Field('seconds', 'i64', False),
    ),
),
Message(
    'saved', 68, 'engine->server', 'json',
    'SAVED <entries> <bytes> <ms>  (generate.cpp:25067)',
    'The conversations were saved: how many, how many bytes, how long.',
    (
    Field('entries', 'i64', False),
    Field('bytes', 'i64', False),
    Field('ms', 'f64', False),
    ),
),
Message(
    'restored', 69, 'engine->server', 'json',
    'RESTORED <entries> <bytes> <ms>  (generate.cpp:25219)',
    'The session file was restored: how many, how many bytes, how long.',
    (
    Field('entries', 'i64', False),
    Field('bytes', 'i64', False),
    Field('ms', 'f64', False),
    ),
),
Message(
    'serr', 70, 'engine->server', 'json',
    'SERR <kind> <published> <msg>  (generate.cpp:24881)',
    'A session error: its kind, whether the request saw it, and the words.',
    (
    Field('kind', 'str', False),
    Field('published', 'bool', False),
    Field('msg', 'str', False),
    ),
),
Message(
    'paused', 71, 'engine->server', 'json',
    "BPAUSE <slot> <cause> <bytes>  (ARCH 1.2; the interim line protocol's form - no engine prints it today)",
    "The engine paused slot <slot>'s conversation: its row and VRAM are released (<bytes>), and the slot id stays reserved for that conversation.  cause: memory | game | vision | card_in_use | deadlock_break.  ARCH's paused{cause, bytes}.",
    (
    Field('slot', 'i32', False),
    Field('cause', 'str', False),
    Field('bytes', 'i64', False),
    ),
),
Message(
    'resumed', 72, 'engine->server', 'json',
    "BRESUME <slot> <paused_ms>  (ARCH 1.2; the interim line protocol's form - no engine prints it today)",
    "Slot <slot>'s conversation resumed: it was paused <paused_ms> ms.  ARCH's resumed{ms}.",
    (
    Field('slot', 'i32', False),
    Field('paused_ms', 'i64', False),
    ),
),
Message(
    'bwait', 73, 'engine->server', 'json',
    "BWAIT <slot> <reason>  (ARCH 1.2; the interim line protocol's form - no engine prints it today)",
    "An admission or growth on slot <slot> is waiting (memory, game, vision encode, card in use).  reason: memory | game | vision | card_in_use | deadlock_break.  ARCH's queued{pos, reason}, slot-shaped.",
    (
    Field('slot', 'i32', False),
    Field('reason', 'str', False),
    ),
),
Message(
    'bplace', 74, 'engine->server', 'json',
    "BPLACE <slot> <mode> <tier> [conv=<id>]  (PLAN-p5-conv-identity item 1: the engine's BGEN intake writes it once the engine places - generate.cpp; qfn_engine.py's line parser reads it)",
    "The engine's placement report for one admitted batch request (LIFE-I6, SCHED-3): the row it placed the request in, the conversation's mode (continue / branch / new - the continuation match's answer, LIFE-I5), the tier the prefix came from as the placement saw it at intake (slot: the row's own held state serves the prompt's start; none: a fresh read - the read's own source, an idle slot's copy or the RAM / session-file cache, rides the lines that report the read), and the conversation id the request was given (a display key only; absent for an anonymous request).  The reused tokens and the read's time ride the lines that already carry them (BRA's reused= / read_ms=, RHB, BDONE and DONE).  This plan's addition: no line protocol carries it until the engine's BGEN intake reports its placement.",
    (
    Field('slot', 'i32', False),
    Field('mode', 'str', False),
    Field('tier', 'str', False),
    Field('conv', 'i64', True),
    ),
),
Message(
    'conv_sent', 75, 'engine->server', 'json',
    '',
    "conv_out's answer: ok and the file the conversation is in (<held> tokens), or ok = false - no idle conversation those tokens continue, no session folder, a write that failed, or a request that took it up meanwhile; the engine then still has what it had.",
    (
    Field('id', 'i64', False),
    Field('ok', 'bool', False),
    Field('file', 'str', False),
    Field('held', 'i64', False),
    ),
),
Message(
    'blp', 76, 'engine->server', 'json',
    '',
    "One written token's logprob row: the LP line's fields after the tag - `<id> <logprob> <id>:<logprob> ...`, -inf and nan as printf spells them (serve/server.py's parse_lp) - written before the token's batch_token, for a bgen that asked (its sampling table's logprobs=<n>, 0..20 alternatives; the host clamps).  The logprob is of the token as written, over the softmax of the row's logits after the request's penalties at temperature 1, before top_k / top_p / min_p; the alternatives are the row's most likely, most likely first (ties: the lower id).",
    (
    Field('slot', 'i32', False),
    Field('lp', 'str', False),
    ),
)
]

BY_KIND = {m.kind: m for m in MESSAGES}
BY_NAME = {m.name: m for m in MESSAGES}


def _check_int(v, lo, hi, who):
    if isinstance(v, bool) or not isinstance(v, int):
        raise WireError(f"{who}: {v!r} is not an integer")
    if not lo <= v <= hi:
        raise WireError(f"{who}: {v} out of range")
    return v


def _encode_value(v, who):
    """One k=v value: i64 | f64 | bool | str (today's INFO lines' values)."""
    if isinstance(v, bool):
        return v
    if isinstance(v, int):
        _check_int(v, -(2 ** 63), 2 ** 63 - 1, who)
        return v
    if isinstance(v, float):
        return v
    if isinstance(v, str):
        return v
    raise WireError(f"{who}: {v!r} is not an i64 | f64 | bool | str")


def encode(name, obj):
    """One message into one frame: encode("bgen", {"slot": 3, ...}) -> bytes."""
    m = BY_NAME.get(name)
    if m is None:
        raise WireError(f"no message {name!r} in the schema")
    if not isinstance(obj, dict):
        raise WireError(f"{name}: the message is an object, got {type(obj).__name__}")
    if m.token_frame:
        req = _check_int(obj.get("req"), 0, 2 ** 32 - 1, f"{name}.req")
        tokens = obj.get("tokens")
        if not isinstance(tokens, (list, tuple)):
            raise WireError(f"{name}.tokens: the token ids are a list")
        toks = [_check_int(t, -(2 ** 31), 2 ** 31 - 1, f"{name}.tokens") for t in tokens]
        flags = _check_int(obj.get("flags"), 0, 2 ** 16 - 1, f"{name}.flags")
        return _struct.pack("<IBIHH", 9 + 4 * len(toks), m.kind, req, len(toks), flags) \
            + _struct.pack(f"<{len(toks)}i", *toks)
    header, payload = {}, b""
    for f in m.fields:
        who = f"{name}.{f.name}"
        if f.name not in obj:
            if not f.optional:
                raise WireError(f"{name}: missing field {f.name!r}")
            continue
        v = obj[f.name]
        if v is None:
            if not f.optional:
                raise WireError(f"{name}: missing field {f.name!r}")
            continue
        if f.type in ("i32", "i64", "u16", "u32"):
            lo, hi = {"i32": (-(2 ** 31), 2 ** 31 - 1), "i64": (-(2 ** 63), 2 ** 63 - 1),
                      "u16": (0, 2 ** 16 - 1), "u32": (0, 2 ** 32 - 1)}[f.type]
            header[f.name] = _check_int(v, lo, hi, who)
        elif f.type == "f64":
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise WireError(f"{who}: {v!r} is not a number")
            header[f.name] = float(v)
        elif f.type == "bool":
            if not isinstance(v, bool):
                raise WireError(f"{who}: {v!r} is not a bool")
            header[f.name] = v
        elif f.type == "str":
            if not isinstance(v, str):
                raise WireError(f"{who}: {v!r} is not a string")
            header[f.name] = v
        elif f.type == "tokens":
            if not isinstance(v, (list, tuple)):
                raise WireError(f"{who}: the token ids are a list")
            toks = [_check_int(t, -(2 ** 31), 2 ** 31 - 1, who) for t in v]
            header["bin"] = 4 * len(toks)
            payload = _struct.pack(f"<{len(toks)}i", *toks)
        elif f.type == "ints":
            if not isinstance(v, (list, tuple)):
                raise WireError(f"{who}: the values are a list")
            header[f.name] = [_check_int(t, -(2 ** 63), 2 ** 63 - 1, who) for t in v]
        elif f.type == "kv":
            if not isinstance(v, dict):
                raise WireError(f"{who}: the k=v entries are an object")
            header[f.name] = {str(k): _encode_value(x, f"{who}[{k}]") for k, x in v.items()}
        else:   # pragma: no cover - the generator rejects unknown types first
            raise WireError(f"{who}: unknown type {f.type!r}")
    text = _json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    length = 1 + len(text) + 1 + len(payload)
    if length > MAX_FRAME:
        raise WireError(f"{name}: frame of {length} bytes over the cap")
    return _struct.pack("<I", length) + bytes((m.kind,)) + text + b"\0" + payload


def _tokens_from_payload(m, payload):
    if len(payload) % 4:
        raise WireError(f"{m.name}: payload of {len(payload)} bytes is not whole i32 tokens")
    return list(_struct.unpack(f"<{len(payload) // 4}i", payload))


def decode_frame(data):
    """One frame (its bytes, length field first) into (message name, fields dict); WireError on a bad
    frame.  Optional fields absent from the header stay out of the dict; unknown header keys are
    dropped (the typed view of the message)."""
    if len(data) < 5:
        raise WireError("frame: shorter than the length + kind bytes")
    (length,) = _struct.unpack_from("<I", data, 0)
    if length > MAX_FRAME:
        raise WireError(f"frame: length {length} over the cap")
    if len(data) < 4 + length:
        raise WireError(f"frame: truncated (length {length}, {len(data) - 5} bytes given)")
    kind = data[4]
    m = BY_KIND.get(kind)
    if m is None:
        raise WireError(f"frame: unknown kind {kind}")
    end = 4 + length
    if m.token_frame:
        if length < 9:
            raise WireError("token frame: header truncated")
        req, n, flags = _struct.unpack_from("<IHH", data, 5)
        if length != 9 + 4 * n:
            raise WireError(f"token frame: length is not 9 + 4*n ({length} != {9 + 4 * n})")
        tokens = list(_struct.unpack_from(f"<{n}i", data, 13))
        return m.name, {"req": req, "tokens": tokens, "flags": flags}
    nul = data.find(b"\0", 5, end)
    if nul < 0:
        raise WireError("header: no NUL terminator")
    try:
        header = _json.loads(data[5:nul].decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as e:
        raise WireError(f"header: {e}") from e
    if not isinstance(header, dict):
        raise WireError("header: the JSON object is expected")
    payload = data[nul + 1:end]
    out = {}
    for f in m.fields:
        if f.type == "tokens":
            if "bin" in header:
                bin_len = header["bin"]
                if not isinstance(bin_len, int) or isinstance(bin_len, bool) or bin_len != len(payload):
                    raise WireError(f"{m.name}.bin: {bin_len!r} does not match the {len(payload)}-byte payload")
            out[f.name] = _tokens_from_payload(m, payload)
            continue
        if f.name not in header:
            if not f.optional:
                raise WireError(f"{m.name}: missing field {f.name!r}")
            continue
        v = header[f.name]
        who = f"{m.name}.{f.name}"
        if f.type in ("i32", "i64", "u16", "u32"):
            lo, hi = {"i32": (-(2 ** 31), 2 ** 31 - 1), "i64": (-(2 ** 63), 2 ** 63 - 1),
                      "u16": (0, 2 ** 16 - 1), "u32": (0, 2 ** 32 - 1)}[f.type]
            out[f.name] = _check_int(v, lo, hi, who)
        elif f.type == "f64":
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise WireError(f"{who}: {v!r} is not a number")
            out[f.name] = float(v)
        elif f.type == "bool":
            if not isinstance(v, bool):
                raise WireError(f"{who}: {v!r} is not a bool")
            out[f.name] = v
        elif f.type == "str":
            if not isinstance(v, str):
                raise WireError(f"{who}: {v!r} is not a string")
            out[f.name] = v
        elif f.type == "ints":
            if not isinstance(v, list):
                raise WireError(f"{who}: the values are a list")
            out[f.name] = [_check_int(t, -(2 ** 63), 2 ** 63 - 1, who) for t in v]
        elif f.type == "kv":
            if not isinstance(v, dict):
                raise WireError(f"{who}: the k=v entries are an object")
            kv = {}
            for k, x in v.items():
                if isinstance(x, bool) or isinstance(x, (int, float, str)):
                    if isinstance(x, int) and not isinstance(x, bool):
                        _check_int(x, -(2 ** 63), 2 ** 63 - 1, f"{who}[{k}]")
                    kv[str(k)] = x
                else:
                    raise WireError(f"{who}[{k}]: {x!r} is not an i64 | f64 | bool | str")
            out[f.name] = kv
        else:   # pragma: no cover - the generator rejects unknown types first
            raise WireError(f"{who}: unknown type {f.type!r}")
    return m.name, out


def decode(data):
    """decode_frame's (name, dict) with the name checked against nothing - the pair is the codec's
    whole answer.  Kept as the single entry the tests and the fuzzer drive."""
    return decode_frame(data)
