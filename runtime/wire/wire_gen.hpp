// runtime/wire/wire_gen.hpp - the wire codecs, generated from wire/schema.toml.
//
// GENERATED - do not edit by hand:  python3 tools/wire/gen.py   (--check verifies it against wire/schema.toml)
//
// The one source of every engine<->server message (ref/ARCH-saguaro.md "Wire 3", D-006): this header
// carries one struct per schema message, its frame encoder and its frame decoder, the framing itself
// (u32 length | u8 kind | header | optional binary payload, little-endian) and the schema's hash -
// the handshake (P5 item 2) compares it on both sides (ERR-12).  Nothing switches to the wire yet:
// the interim text protocol stays in charge until EngineClient (P5 item 3) lands.
//
// A bad length or kind throws wire_error - loudly, never silently resynchronised (ARCH 1).
#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace saguaro::wire {

/// The schema's protocol version and content hash (sha256 of wire/schema.toml): both sides check them
/// at the handshake; a mismatch stops the load with both values (ERR-12).
inline constexpr int proto = 3;
inline constexpr const char* schema_hash = "sha256:5bf24851cf3d58d82cea7b370beebfd33b1b0becb9a9e75dadbc5a6a2d292a2b";
inline constexpr const char* schema_name = "saguaro-wire";

/// The largest frame the decoders accept (a length over it, or a frame shorter than its length, fails).
inline constexpr uint32_t kMaxFrame = 1u << 28;

/// A bad frame: a bad length, an unknown kind, a truncated or wrongly typed header.  Thrown, never
/// swallowed: the protocol fd pair is rebuilt after one (ARCH 1, "Protocol fd").
class wire_error : public std::runtime_error {
public:
    explicit wire_error(const std::string& what) : std::runtime_error(what) {}
};

/// One k=v value (today's INFO / STAT lines): an integer, a real, a bool or a string.
struct Value {
    enum class T { Int, Real, Bool, Str };
    T t = T::Int;
    int64_t i = 0;
    double d = 0.0;
    bool b = false;
    std::string s;
};

using Kv = std::map<std::string, Value>;

/// A frame split into its parts, without the schema's types: kind, and for the TOKEN kinds the fixed
/// binary header {req, n, flags} + payload, for the JSON kinds the header's text + payload.
struct RawHeader {
    uint8_t kind = 0;
    bool token = false;       // the frame is a TOKEN frame (schema kinds 1-2)
    uint32_t req = 0;         //   TOKEN: the request id
    uint16_t n = 0;           //   TOKEN: the token count
    uint16_t flags = 0;       //   TOKEN: flags (batch_token: the slot)
    std::string json;         //   JSON kinds: the header object's text (NUL stripped)
    std::vector<uint8_t> payload;
};

/// One generated token, solo request.  flags = 0.  req = the request's id.
/// Today's line:  T <id>  (serve/qfn_engine.py _control's T branch; generate.cpp's BT/T writers)
struct Token {
    uint32_t req;
    std::vector<int32_t> tokens;
    uint16_t flags;
    static constexpr uint8_t msg_kind = 1;
    static constexpr const char* msg_name = "token";
};

/// One generated token in batch slot <slot>.  flags carries the slot (0..65535); req = request id.
/// Today's line:  BT <slot> <id>  (SLOT_LINES; generate.cpp:19170/19263)
struct BatchToken {
    uint32_t req;
    std::vector<int32_t> tokens;
    uint16_t flags;
    static constexpr uint8_t msg_kind = 2;
    static constexpr const char* msg_name = "batch_token";
};

/// Stage 1 of the startup handshake (D-006): the engine announces the wire proto and the schema hash it was generated from, its family, version and build stamp, and its capabilities (the kv the server checks before it sends settings).  No line-protocol form today: the engines print no handshake at all (docs/design/arch14/D-handshake.md section 0).
/// Today's line:  
struct Hello {
    uint32_t proto;
    std::string schema_hash;
    std::string family;
    std::string version;
    std::string build_stamp;
    Kv caps;
    static constexpr uint8_t msg_kind = 3;
    static constexpr const char* msg_name = "hello";
};

/// Stage 2 of the startup handshake (D-006): the server answers with the proto and schema hash it was generated from (the engine checks them; a mismatch stops the load with both values, ERR-12) and the settings it resolved for this engine.  No line-protocol form today (D-handshake.md section 0).
/// Today's line:  
struct HelloAck {
    uint32_t proto;
    std::string schema_hash;
    Kv settings;
    static constexpr uint8_t msg_kind = 4;
    static constexpr const char* msg_name = "hello_ack";
};

/// A solo request: read the prompt, make max_new tokens.  sampling = the optional key table (temperature, top_p, top_k, min_p, penalty_*, seed, cvec, ckpt, cont, pin, img_keys, turbo_*, ...; absent key = default).  conv/gt are the identity fields (LIFE-I5; PLAN-p5-conv-identity item 1): conv = the server's conversation id, a lookup hint and display key only - the engine matches a request's conversation by its prompt's start, never by the id; gt = the open reply's generation tail, the prompt's last gt tokens are the reply in progress and the conversation's key is the prompt minus them.  The line carries them as conv=/gt= keys among the sampling keys (the engine's key parse skips unknown keys until an intake reads them).  rank = the request's rank 0-9 (P5 item 4, SCHED-4): in the text line it rides the k=v table as `rank=N`; absent = the default 5.
/// Today's line:  GEN <max_new> [k=v ...] <id,id,...>  (server.py:2590-2594, qfn_engine.py:3095; generate.cpp:25246's GEN parse: the optional sampling keys sit between max_new and the ids)
struct Gen {
    int64_t max_new;
    std::optional<int32_t> rank;
    std::optional<Kv> sampling;
    std::optional<int64_t> conv;
    std::optional<int64_t> gt;
    std::vector<int32_t> tokens;
    static constexpr uint8_t msg_kind = 20;
    static constexpr const char* msg_name = "gen";
};

/// A picture request: the embeddings' file path plus the prompt tokens.  conv/gt: the identity fields, as for gen (LIFE-I5).  rank rides the k=v table as `rank=N`; absent = the default 5.
/// Today's line:  GENI <max_new> [k=v ...] <file> <id,id,...>  (server.py:2590-2594, qfn_engine.py:3095; generate.cpp:25293's GENI parse: the same keys, and the file is the first token without an '=')
struct Geni {
    int64_t max_new;
    std::optional<int32_t> rank;
    std::string file;
    std::optional<Kv> sampling;
    std::optional<int64_t> conv;
    std::optional<int64_t> gt;
    std::vector<int32_t> tokens;
    static constexpr uint8_t msg_kind = 21;
    static constexpr const char* msg_name = "geni";
};

/// A request admitted into a batch slot: its prompt is read and decoded in that slot.  The engine places it (SCHED-3, D-003 - the server sends the tokens, the rank and the conversation hint and never picks a row): the engine-placed form of the line drops <slot>, the engine chooses the row and reports the placement on BPLACE (kind 74).  A line that names the slot is the old form's, and the engine honours it (tools/qwen4/restore_check.py and tools/test_bench.py send it directly).  conv/gt: the identity fields, as for gen (LIFE-I5).  rank = the request's rank 0-9 (P5 item 4, SCHED-4): in the text line it rides the k=v table as `rank=N`; absent = the default 5.  logit_bias (batch-logit-bias): the request's token biases ride the k=v table as `logit_bias=<id>:<bias>,<id>:<bias>,...` - ids decimal and ascending, each bias -100..100 printed %.9g (serve/logit_bias.py engine_key, server.py sampling_keys' bias_key), -100 a ban (the engine's -inf, saguaro_qfn/core/logit_bias.hpp); absent = no bias.  The slot applies it before the penalties and the temperature, a greedy row taking the biased argmax.  prio (P4, SAGUARO_PRIORITY_READS): the request's queue level rides the k=v table as `prio=0|1|2` (low, normal, high), sent only with the switch on; the engine cuts a low or normal read in flight for a queued high admission (BRA <slot> 0 yield kept=<n>; the driver sends the line again and the read goes on in its slot) and never gives a high read's turn away; absent = none (the read schedules as before).  Up to one entry per vocabulary id (the slot keeps the bias dense, so the count costs nothing at sampling time; a 100K-entry ban is ~1.1 MB of line, carried whole - no line cap on either side): a list longer than the vocabulary, an id outside it, a duplicate or a bad value refuses the line (BQ <slot> 0, then ERR logit_bias: <reason>; the server refuses the same first, a 400) - never truncated.
/// Today's line:  BGEN <max_new> [k=v ...] <id,id,...>  (qfn_engine.py:2574/2584; generate.cpp:20985's BGEN parse, 20932's conv_place: the engine-placed form names no slot - the engine places the row and reports it on BPLACE (20923).  The optional sampling keys, conv=/gt= among them, sit between max_new and the ids.  A line that names the slot is the old form's, and the engine honours it)
struct Bgen {
    std::optional<int32_t> slot;
    int64_t max_new;
    std::optional<int32_t> rank;
    std::optional<Kv> sampling;
    std::optional<int64_t> conv;
    std::optional<int64_t> gt;
    std::vector<int32_t> tokens;
    static constexpr uint8_t msg_kind = 22;
    static constexpr const char* msg_name = "bgen";
};

/// A picture request admitted into a batch slot.  As for bgen: the engine places it (the engine-placed form drops <slot>, the placement is reported on BPLACE; the old form's pinned slot is honoured), and conv/gt are the identity fields (LIFE-I5).  rank = the request's rank 0-9 (P5 item 4, SCHED-4): in the text line it rides the k=v table as `rank=N`; absent = the default 5.  logit_bias: as for bgen (`logit_bias=<id>:<bias>,...`, up to one entry per vocabulary id).  prio: as for bgen (`prio=0|1|2`, the switch on only).
/// Today's line:  BGENI <max_new> [k=v ...] <embeddings file> <id,id,...>  (qfn_engine.py:2574; as for bgen: the engine-placed form names no slot, the engine places it and reports the row on BPLACE)
struct Bgeni {
    std::optional<int32_t> slot;
    int64_t max_new;
    std::optional<int32_t> rank;
    std::string file;
    std::optional<Kv> sampling;
    std::optional<int64_t> conv;
    std::optional<int64_t> gt;
    std::vector<int32_t> tokens;
    static constexpr uint8_t msg_kind = 23;
    static constexpr const char* msg_name = "bgeni";
};

/// End the request in flight at its next token (the engine answers with its DONE).
/// Today's line:  STOP  (qfn_engine.py _control; generate.cpp:15749)
struct Stop {
    static constexpr uint8_t msg_kind = 24;
    static constexpr const char* msg_name = "stop";
};

/// End batch slot <slot> at its next window; the engine answers BDONE (or BRA 0 cancel kept=<n>).
/// Today's line:  BSTOP <slot>  (qfn_engine.py:2173; generate.cpp:24738)
struct Bstop {
    int32_t slot;
    static constexpr uint8_t msg_kind = 25;
    static constexpr const char* msg_name = "bstop";
};

/// A prompt read gives way to a waiting request; the engine answers YIELDED when the read ended.
/// Today's line:  BYIELD <slot>  (qfn_engine.py:2534; generate.cpp:24772)
struct Byield {
    int32_t slot;
    static constexpr uint8_t msg_kind = 26;
    static constexpr const char* msg_name = "byield";
};

/// Set (or, bare, query) the VRAM reserve between requests; the engine answers a vram_report.
/// Today's line:  VRAM [<reserve_mib>]  (qfn_engine.py:1889; generate.cpp's vram_command)
struct VramTarget {
    std::optional<int64_t> reserve_mib;
    static constexpr uint8_t msg_kind = 27;
    static constexpr const char* msg_name = "vram_target";
};

/// The picture encoder lends the model card's VRAM: keep <mib> MiB free for it.  Answered by vlent (or ERR).
/// Today's line:  VLEND <mib>  (serve/server.py:12409; generate.cpp:15753)
struct Vlend {
    int64_t mib;
    static constexpr uint8_t msg_kind = 28;
    static constexpr const char* msg_name = "vlend";
};

/// Take the encoder's lend back.  Answered by vreclaimed (or ERR).
/// Today's line:  VRECLAIM  (serve/server.py; generate.cpp:15753)
struct Vreclaim {
    static constexpr uint8_t msg_kind = 29;
    static constexpr const char* msg_name = "vreclaim";
};

/// Save the conversations, free the memory, exit (the server's shutdown path).
/// Today's line:  QUIT  (serve/server.py:3039; generate.cpp:24820)
struct Quit {
    static constexpr uint8_t msg_kind = 30;
    static constexpr const char* msg_name = "quit";
};

/// Several copies of one model behind one server (serve/host_copies.py): the idle conversation that <tokens> continue leaves this engine.  Its state is saved (unless its file is current), the engine forgets it without deleting the file, and answers conv_sent - from then on the file is the server's to hand to another copy (conv_in).  No line-protocol form.
/// Today's line:  
struct ConvOut {
    int64_t id;
    std::vector<int32_t> tokens;
    static constexpr uint8_t msg_kind = 31;
    static constexpr const char* msg_name = "conv_out";
};

/// The saved conversation in <file> is this engine's from now on: the engine renames it into its own session folder (the rename is the change of owner) and finds it for the requests after this frame.  A file of another model or layout, or one that is gone, is left alone and said in the log.  No line-protocol form.
/// Today's line:  
struct ConvIn {
    std::string file;
    static constexpr uint8_t msg_kind = 32;
    static constexpr const char* msg_name = "conv_in";
};

/// The load finished: the context window, and whether STOP is honoured.  Before it: info lines.
/// Today's line:  READY <max_context> stop  (generate.cpp:16198; qfn_engine.py:1195)
struct Ready {
    int64_t max_context;
    bool stop;
    static constexpr uint8_t msg_kind = 40;
    static constexpr const char* msg_name = "ready";
};

/// An engine fact, any time: engine=, batch_slots=, slot_admit=, sess_event=..., exit_save_s=..., vision_lend=...  The keys are the engine's to choose, so the wire form is a k=v map; values are i64 | f64 | bool | str.
/// Today's line:  INFO <k>=<v> ...  (qfn_engine.py:1191/1405; generate.cpp's INFO writers)
struct Info {
    Kv entries;
    static constexpr uint8_t msg_kind = 41;
    static constexpr const char* msg_name = "info";
};

/// Prompt-read progress: done of total tokens, the read's clock, the mean prefill rate.
/// Today's line:  PP <done> <total> <ms> <rate> new_read=<n> read_ms=<ms> rid=<id> [stage_ms=<ms>]  (generate.cpp:14578/26769; qfn_engine.py:2054)
struct Pp {
    int64_t done;
    int64_t total;
    double ms;
    std::optional<double> rate;
    int64_t new_read;
    double read_ms;
    int64_t rid;
    std::optional<double> stage_ms;
    static constexpr uint8_t msg_kind = 42;
    static constexpr const char* msg_name = "pp";
};

/// The read on these lines continues from <reused> prompt tokens already held (printed before the first PP).
/// Today's line:  RESUME <reused>  (generate.cpp; qfn_engine.py:2067)
struct Resume {
    int64_t reused;
    static constexpr uint8_t msg_kind = 43;
    static constexpr const char* msg_name = "resume";
};

/// The prompt will be read; the first window comes next.
/// Today's line:  REUSED <n>  (generate.cpp:28295)
struct Reused {
    int64_t tokens_read;
    static constexpr uint8_t msg_kind = 44;
    static constexpr const char* msg_name = "reused";
};

/// Read heartbeat, about four times a second while a prompt is read (U5).
/// Today's line:  RHB rid=<id> stage=<s> done=<n> new=<n> reused=<n> pass=<i>/<n> ms=<ms> stage_ms=<ms> pos0=<n> chunk=<n> [slot=<b>]  (generate.cpp:14224; qfn_engine.py:1810)
struct Rhb {
    int64_t rid;
    std::string stage;
    int64_t done;
    int64_t new_;
    int64_t reused;
    int64_t pass_i;
    int64_t pass_n;
    double ms;
    std::optional<double> stage_ms;
    std::optional<int64_t> pos0;
    std::optional<int64_t> chunk;
    std::optional<int32_t> slot;
    static constexpr uint8_t msg_kind = 45;
    static constexpr const char* msg_name = "rhb";
};

/// The read on the control lines ended (per-request stats).
/// Today's line:  RDONE rid=<id> new=<n> ms=<ms> [stage_ms=<ms>]  (generate.cpp:28262; qfn_engine.py _rdone)
struct Rdone {
    int64_t rid;
    int64_t new_;
    double ms;
    std::optional<double> stage_ms;
    static constexpr uint8_t msg_kind = 46;
    static constexpr const char* msg_name = "rdone";
};

/// A request ended: its figures.  finish: stop | length | cancel | nonfinite | ...  The bracketed fields are the engine's newer suffixes.  paused_layer/paused_chunk/paused_at (P125j, appended last) say WHERE a cancelled request's read paused between two layers of a chunk (layer l of chunk c, at token p) - the cancel response names the pause position from them (server.py:7810-7815); absent unless the read paused.
/// Today's line:  DONE <produced> <prompt> <prompt_ms> <decode_ms> <finish> <draft_acc> <draft_off> <resume> <hits> <lookups> <ram_reads> <file_reads> <file_mb> <read_n> <offload> <chain> [chunk=...] [experts_streamed=...] [paused_layer=... paused_chunk=... paused_at=...]  (generate.cpp:29133; qfn_engine.py _parse_done)
struct Done {
    int64_t produced;
    int64_t prompt;
    double prompt_ms;
    double decode_ms;
    std::string finish;
    int64_t draft_accepted;
    int64_t draft_offered;
    int64_t resume;
    int64_t hits;
    int64_t lookups;
    int64_t ram_reads;
    int64_t file_reads;
    double file_mb;
    int64_t read_tokens;
    int64_t offload;
    std::string chain;
    std::optional<int64_t> chunk;
    std::optional<int64_t> experts_streamed;
    std::optional<int64_t> paused_layer;
    std::optional<int64_t> paused_chunk;
    std::optional<int64_t> paused_at;
    static constexpr uint8_t msg_kind = 47;
    static constexpr const char* msg_name = "done";
};

/// Batch slot <slot>'s request ended, with its own figures (the last four: engine 0.1.50+).
/// Today's line:  BDONE <slot> <produced> <finish> <ms> [<hits> <lookups> <drafts_acc> <drafts_off>]  (generate.cpp:18562; qfn_engine.py:2130)
struct Bdone {
    int32_t slot;
    int64_t produced;
    std::string finish;
    double ms;
    std::optional<int64_t> hits;
    std::optional<int64_t> lookups;
    std::optional<int64_t> drafts_accepted;
    std::optional<int64_t> drafts_offered;
    static constexpr uint8_t msg_kind = 48;
    static constexpr const char* msg_name = "bdone";
};

/// An admission ended without decoding: ok=1 the slot took the request and stopped it, ok=0 a refusal (reason: ram | solo | vram | ...).
/// Today's line:  BADM <slot> <ok> [<reason>]  (generate.cpp:20122/29458; qfn_engine.py:2085)
struct Badm {
    int32_t slot;
    bool ok;
    std::optional<std::string> reason;
    static constexpr uint8_t msg_kind = 49;
    static constexpr const char* msg_name = "badm";
};

/// SAGUARO_SLOT_ADMIT: admit=1 the prompt is read beside the slots, on the slot's own lines.
/// Today's line:  BQ <slot> <admit>  (generate.cpp:20860; qfn_engine.py:2089)
struct Bq {
    int32_t slot;
    bool admit;
    static constexpr uint8_t msg_kind = 50;
    static constexpr const char* msg_name = "bq";
};

/// A slot's read progress (the slot leg's PP).
/// Today's line:  BRP <slot> <pos> <total> <mib> <ms> new_read=<n> read_ms=<ms> [stage_ms=<ms>]  (generate.cpp:19138/22140; SLOT_LINES)
struct Brp {
    int32_t slot;
    int64_t pos;
    int64_t total;
    double mib;
    double ms;
    int64_t new_read;
    double read_ms;
    std::optional<double> stage_ms;
    static constexpr uint8_t msg_kind = 51;
    static constexpr const char* msg_name = "brp";
};

/// A slot's read ended: ok=1 it finished (the figures), ok=0 it was refused or stopped (reason: ram | solo | cancel | yield - P4's priority cut, the driver sends the BGEN again; kept = the tokens the slot still holds).
/// Today's line:  BRA <slot> 1 prompt=<n> reused=<n> read_ms=<ms> wait_ms=<ms> [stage_ms=<ms>] | BRA <slot> 0 <reason> [kept=<n>]  (generate.cpp:19168/21291/21686; qfn_engine.py:1482)
struct Bra {
    int32_t slot;
    bool ok;
    std::optional<int64_t> prompt;
    std::optional<int64_t> reused;
    std::optional<double> read_ms;
    std::optional<double> wait_ms;
    std::optional<double> stage_ms;
    std::optional<std::string> reason;
    std::optional<int64_t> kept;
    static constexpr uint8_t msg_kind = 52;
    static constexpr const char* msg_name = "bra";
};

/// A slot's read errored (the words go to the log and the request).
/// Today's line:  BRE <slot> <msg>  (generate.cpp; SLOT_LINES)
struct Bre {
    int32_t slot;
    std::string msg;
    static constexpr uint8_t msg_kind = 53;
    static constexpr const char* msg_name = "bre";
};

/// The read gave way (BYIELD): <tokens_read> tokens were read before it stopped.
/// Today's line:  YIELDED <slot> <tokens_read>  (generate.cpp:29130; qfn_engine.py:2093)
struct Yielded {
    int32_t slot;
    int64_t tokens_read;
    static constexpr uint8_t msg_kind = 54;
    static constexpr const char* msg_name = "yielded";
};

/// A request or the engine failed; the words end the request (a fatal ERR ends the engine - P124s).
/// Today's line:  ERR <msg>  (everywhere; qfn_engine.py:1397/2097)
struct Err {
    std::string msg;
    static constexpr uint8_t msg_kind = 55;
    static constexpr const char* msg_name = "err";
};

/// An unrecoverable failure after the device state changed: the engine says so and ends.
/// Today's line:  FATAL <msg>  (generate.cpp:25190)
struct Fatal {
    std::string msg;
    static constexpr uint8_t msg_kind = 56;
    static constexpr const char* msg_name = "fatal";
};

/// The batch windows' verifier sample (opt-in): windows seen, rows processed, rows active, the window's clock.
/// Today's line:  BSTAT <windows> <rows> <active> <elapsed_ms>  (generate.cpp:16848; qfn_engine.py:797)
struct Bstat {
    int64_t windows;
    int64_t processed_rows;
    int64_t active_rows;
    int64_t elapsed_ms;
    static constexpr uint8_t msg_kind = 57;
    static constexpr const char* msg_name = "bstat";
};

/// Host scheduling spans: how many stages, the window's clock, each stage's in-flight microseconds.
/// Today's line:  PSTAT <stages> <elapsed_us> <us>...  (generate.cpp:19839; qfn_engine.py:811)
struct Pstat {
    int64_t stages;
    int64_t elapsed_us;
    std::vector<int64_t> in_flight_us;
    static constexpr uint8_t msg_kind = 58;
    static constexpr const char* msg_name = "pstat";
};

/// The batch windows' Monitor sample (tiers: vram_hit, the drafts).  Today's line spells the third key vram_fetch or ram_fetch with the tier; the wire form names it ram_fetch.  vram_hit is the share of routed experts found in VRAM (0..1; the dashboard's tier series and a PROM_STAT gauge read it), emitted only when the tier sample has a hit rate - optional.
/// Today's line:  STAT tok_s=... ms_tok=... [vram_hit=...] [v]ram_fetch=... disk=... promo=... vram_used=... ... active=<n>  (generate.cpp:16816; qfn_engine.py _parse_stat)
struct Stat {
    double tok_s;
    double ms_tok;
    std::optional<double> vram_hit;
    double ram_fetch;
    double disk;
    double promo;
    int64_t vram_used;
    int64_t vram_slots;
    int64_t ram_used;
    double ram_gb;
    double vram_gb;
    double disk_gb;
    int64_t draft_acc;
    int64_t draft_off;
    int32_t active;
    static constexpr uint8_t msg_kind = 59;
    static constexpr const char* msg_name = "stat";
};

/// RAM for the K/V host copies: pinned bytes, the whole, then each slot's bytes.
/// Today's line:  HMEM <pinned> <whole> <slots> <bytes>...  (qfn_engine.py:1450)
struct Hmem {
    int64_t pinned;
    int64_t whole;
    std::vector<int64_t> slot_bytes;
    static constexpr uint8_t msg_kind = 60;
    static constexpr const char* msg_name = "hmem";
};

/// Context memory per card.  Today's line repeats one record per card; the wire form keeps four parallel lists (same order).
/// Today's line:  KMEM <cards> (<device> <total> <free> [<givable>])...  (qfn_engine.py:1459)
struct Kmem {
    std::vector<int64_t> devices;
    std::vector<int64_t> totals;
    std::vector<int64_t> frees;
    std::vector<int64_t> givables;
    static constexpr uint8_t msg_kind = 61;
    static constexpr const char* msg_name = "kmem";
};

/// SAGUARO_ELASTIC_IDLE parked the slot's conversation: it holds nothing.
/// Today's line:  BIDLE <slot>  (generate.cpp; qfn_engine.py:1441)
struct Bidle {
    int32_t slot;
    static constexpr uint8_t msg_kind = 62;
    static constexpr const char* msg_name = "bidle";
};

/// The answer to a vram_target: the card's memory map (dev=...) or the reserve state (reserve_mib=...).  The keys are the engine's, so the wire form is a k=v map.
/// Today's line:  VRAM dev=<n> pci=<s> total=... free=... weights=... kv=... ...  |  VRAM reserve_mib=... ...  (generate.cpp:16067/16390/16603; qfn_engine.py:1902)
struct VramReport {
    Kv entries;
    static constexpr uint8_t msg_kind = 63;
    static constexpr const char* msg_name = "vram_report";
};

/// The VLEND landed: the card's free MiB and what the expert cache still maps.
/// Today's line:  VLENT free_mib=<n> cache_mib=<n>  (generate.cpp:18218)
struct Vlent {
    int64_t free_mib;
    int64_t cache_mib;
    static constexpr uint8_t msg_kind = 64;
    static constexpr const char* msg_name = "vlent";
};

/// The VRECLAIM landed: what the expert cache still maps.
/// Today's line:  VRECLAIMED cache_mib=<n>  (generate.cpp:18051)
struct Vreclaimed {
    int64_t cache_mib;
    static constexpr uint8_t msg_kind = 65;
    static constexpr const char* msg_name = "vreclaimed";
};

/// Session save/restore progress: done of total.
/// Today's line:  SESSION <done> <total>  (generate.cpp:24888)
struct Session {
    int64_t done;
    int64_t total;
    static constexpr uint8_t msg_kind = 66;
    static constexpr const char* msg_name = "session";
};

/// A session step waits <seconds> more in <phase> (the shutdown budget's countdown).
/// Today's line:  SWAIT <phase> <seconds>  (generate.cpp:24895)
struct Swait {
    std::string phase;
    int64_t seconds;
    static constexpr uint8_t msg_kind = 67;
    static constexpr const char* msg_name = "swait";
};

/// The conversations were saved: how many, how many bytes, how long.
/// Today's line:  SAVED <entries> <bytes> <ms>  (generate.cpp:25067)
struct Saved {
    int64_t entries;
    int64_t bytes;
    double ms;
    static constexpr uint8_t msg_kind = 68;
    static constexpr const char* msg_name = "saved";
};

/// The session file was restored: how many, how many bytes, how long.
/// Today's line:  RESTORED <entries> <bytes> <ms>  (generate.cpp:25219)
struct Restored {
    int64_t entries;
    int64_t bytes;
    double ms;
    static constexpr uint8_t msg_kind = 69;
    static constexpr const char* msg_name = "restored";
};

/// A session error: its kind, whether the request saw it, and the words.
/// Today's line:  SERR <kind> <published> <msg>  (generate.cpp:24881)
struct Serr {
    std::string kind;
    bool published;
    std::string msg;
    static constexpr uint8_t msg_kind = 70;
    static constexpr const char* msg_name = "serr";
};

/// The engine paused slot <slot>'s conversation: its row and VRAM are released (<bytes>), and the slot id stays reserved for that conversation.  cause: memory | game | vision | card_in_use | deadlock_break.  ARCH's paused{cause, bytes}.
/// Today's line:  BPAUSE <slot> <cause> <bytes>  (ARCH 1.2; the interim line protocol's form - no engine prints it today)
struct Paused {
    int32_t slot;
    std::string cause;
    int64_t bytes;
    static constexpr uint8_t msg_kind = 71;
    static constexpr const char* msg_name = "paused";
};

/// Slot <slot>'s conversation resumed: it was paused <paused_ms> ms.  ARCH's resumed{ms}.
/// Today's line:  BRESUME <slot> <paused_ms>  (ARCH 1.2; the interim line protocol's form - no engine prints it today)
struct Resumed {
    int32_t slot;
    int64_t paused_ms;
    static constexpr uint8_t msg_kind = 72;
    static constexpr const char* msg_name = "resumed";
};

/// An admission or growth on slot <slot> is waiting (memory, game, vision encode, card in use).  reason: memory | game | vision | card_in_use | deadlock_break.  ARCH's queued{pos, reason}, slot-shaped.
/// Today's line:  BWAIT <slot> <reason>  (ARCH 1.2; the interim line protocol's form - no engine prints it today)
struct Bwait {
    int32_t slot;
    std::string reason;
    static constexpr uint8_t msg_kind = 73;
    static constexpr const char* msg_name = "bwait";
};

/// The engine's placement report for one admitted batch request (LIFE-I6, SCHED-3): the row it placed the request in, the conversation's mode (continue / branch / new - the continuation match's answer, LIFE-I5), the tier the prefix came from as the placement saw it at intake (slot: the row's own held state serves the prompt's start; none: a fresh read - the read's own source, an idle slot's copy or the RAM / session-file cache, rides the lines that report the read), and the conversation id the request was given (a display key only; absent for an anonymous request).  The reused tokens and the read's time ride the lines that already carry them (BRA's reused= / read_ms=, RHB, BDONE and DONE).  This plan's addition: no line protocol carries it until the engine's BGEN intake reports its placement.
/// Today's line:  BPLACE <slot> <mode> <tier> [conv=<id>]  (PLAN-p5-conv-identity item 1: the engine's BGEN intake writes it once the engine places - generate.cpp; qfn_engine.py's line parser reads it)
struct Bplace {
    int32_t slot;
    std::string mode;
    std::string tier;
    std::optional<int64_t> conv;
    static constexpr uint8_t msg_kind = 74;
    static constexpr const char* msg_name = "bplace";
};

/// conv_out's answer: ok and the file the conversation is in (<held> tokens), or ok = false - no idle conversation those tokens continue, no session folder, a write that failed, or a request that took it up meanwhile; the engine then still has what it had.
/// Today's line:  
struct ConvSent {
    int64_t id;
    bool ok;
    std::string file;
    int64_t held;
    static constexpr uint8_t msg_kind = 75;
    static constexpr const char* msg_name = "conv_sent";
};

/// One written token's logprob row: the LP line's fields after the tag - `<id> <logprob> <id>:<logprob> ...`, -inf and nan as printf spells them (serve/server.py's parse_lp) - written before the token's batch_token, for a bgen that asked (its sampling table's logprobs=<n>, 0..20 alternatives; the host clamps).  The logprob is of the token as written, over the softmax of the row's logits after the request's penalties at temperature 1, before top_k / top_p / min_p; the alternatives are the row's most likely, most likely first (ties: the lower id).
/// Today's line:  
struct Blp {
    int32_t slot;
    std::string lp;
    static constexpr uint8_t msg_kind = 76;
    static constexpr const char* msg_name = "blp";
};


// ---- the framing (implemented in wire_gen.cpp) ----

/// Split one frame (exactly its bytes, length field first) into its parts; wire_error on a bad frame.
RawHeader split_frame(const std::vector<uint8_t>& buf);

/// Assemble one JSON-header frame: kind + NUL-terminated header + payload, the length in front.
std::vector<uint8_t> finish_frame(uint8_t kind, const std::string& header_json,
                                  const std::vector<uint8_t>& payload);

    std::vector<uint8_t> encode_token(const Token& m);
    Token decode_token(const std::vector<uint8_t>& frame);
    std::vector<uint8_t> encode_batch_token(const BatchToken& m);
    BatchToken decode_batch_token(const std::vector<uint8_t>& frame);
    std::vector<uint8_t> encode_hello(const Hello& m);
    Hello decode_hello(const std::vector<uint8_t>& frame);
    std::vector<uint8_t> encode_hello_ack(const HelloAck& m);
    HelloAck decode_hello_ack(const std::vector<uint8_t>& frame);
    std::vector<uint8_t> encode_gen(const Gen& m);
    Gen decode_gen(const std::vector<uint8_t>& frame);
    std::vector<uint8_t> encode_geni(const Geni& m);
    Geni decode_geni(const std::vector<uint8_t>& frame);
    std::vector<uint8_t> encode_bgen(const Bgen& m);
    Bgen decode_bgen(const std::vector<uint8_t>& frame);
    std::vector<uint8_t> encode_bgeni(const Bgeni& m);
    Bgeni decode_bgeni(const std::vector<uint8_t>& frame);
    std::vector<uint8_t> encode_stop(const Stop& m);
    Stop decode_stop(const std::vector<uint8_t>& frame);
    std::vector<uint8_t> encode_bstop(const Bstop& m);
    Bstop decode_bstop(const std::vector<uint8_t>& frame);
    std::vector<uint8_t> encode_byield(const Byield& m);
    Byield decode_byield(const std::vector<uint8_t>& frame);
    std::vector<uint8_t> encode_vram_target(const VramTarget& m);
    VramTarget decode_vram_target(const std::vector<uint8_t>& frame);
    std::vector<uint8_t> encode_vlend(const Vlend& m);
    Vlend decode_vlend(const std::vector<uint8_t>& frame);
    std::vector<uint8_t> encode_vreclaim(const Vreclaim& m);
    Vreclaim decode_vreclaim(const std::vector<uint8_t>& frame);
    std::vector<uint8_t> encode_quit(const Quit& m);
    Quit decode_quit(const std::vector<uint8_t>& frame);
    std::vector<uint8_t> encode_conv_out(const ConvOut& m);
    ConvOut decode_conv_out(const std::vector<uint8_t>& frame);
    std::vector<uint8_t> encode_conv_in(const ConvIn& m);
    ConvIn decode_conv_in(const std::vector<uint8_t>& frame);
    std::vector<uint8_t> encode_ready(const Ready& m);
    Ready decode_ready(const std::vector<uint8_t>& frame);
    std::vector<uint8_t> encode_info(const Info& m);
    Info decode_info(const std::vector<uint8_t>& frame);
    std::vector<uint8_t> encode_pp(const Pp& m);
    Pp decode_pp(const std::vector<uint8_t>& frame);
    std::vector<uint8_t> encode_resume(const Resume& m);
    Resume decode_resume(const std::vector<uint8_t>& frame);
    std::vector<uint8_t> encode_reused(const Reused& m);
    Reused decode_reused(const std::vector<uint8_t>& frame);
    std::vector<uint8_t> encode_rhb(const Rhb& m);
    Rhb decode_rhb(const std::vector<uint8_t>& frame);
    std::vector<uint8_t> encode_rdone(const Rdone& m);
    Rdone decode_rdone(const std::vector<uint8_t>& frame);
    std::vector<uint8_t> encode_done(const Done& m);
    Done decode_done(const std::vector<uint8_t>& frame);
    std::vector<uint8_t> encode_bdone(const Bdone& m);
    Bdone decode_bdone(const std::vector<uint8_t>& frame);
    std::vector<uint8_t> encode_badm(const Badm& m);
    Badm decode_badm(const std::vector<uint8_t>& frame);
    std::vector<uint8_t> encode_bq(const Bq& m);
    Bq decode_bq(const std::vector<uint8_t>& frame);
    std::vector<uint8_t> encode_brp(const Brp& m);
    Brp decode_brp(const std::vector<uint8_t>& frame);
    std::vector<uint8_t> encode_bra(const Bra& m);
    Bra decode_bra(const std::vector<uint8_t>& frame);
    std::vector<uint8_t> encode_bre(const Bre& m);
    Bre decode_bre(const std::vector<uint8_t>& frame);
    std::vector<uint8_t> encode_yielded(const Yielded& m);
    Yielded decode_yielded(const std::vector<uint8_t>& frame);
    std::vector<uint8_t> encode_err(const Err& m);
    Err decode_err(const std::vector<uint8_t>& frame);
    std::vector<uint8_t> encode_fatal(const Fatal& m);
    Fatal decode_fatal(const std::vector<uint8_t>& frame);
    std::vector<uint8_t> encode_bstat(const Bstat& m);
    Bstat decode_bstat(const std::vector<uint8_t>& frame);
    std::vector<uint8_t> encode_pstat(const Pstat& m);
    Pstat decode_pstat(const std::vector<uint8_t>& frame);
    std::vector<uint8_t> encode_stat(const Stat& m);
    Stat decode_stat(const std::vector<uint8_t>& frame);
    std::vector<uint8_t> encode_hmem(const Hmem& m);
    Hmem decode_hmem(const std::vector<uint8_t>& frame);
    std::vector<uint8_t> encode_kmem(const Kmem& m);
    Kmem decode_kmem(const std::vector<uint8_t>& frame);
    std::vector<uint8_t> encode_bidle(const Bidle& m);
    Bidle decode_bidle(const std::vector<uint8_t>& frame);
    std::vector<uint8_t> encode_vram_report(const VramReport& m);
    VramReport decode_vram_report(const std::vector<uint8_t>& frame);
    std::vector<uint8_t> encode_vlent(const Vlent& m);
    Vlent decode_vlent(const std::vector<uint8_t>& frame);
    std::vector<uint8_t> encode_vreclaimed(const Vreclaimed& m);
    Vreclaimed decode_vreclaimed(const std::vector<uint8_t>& frame);
    std::vector<uint8_t> encode_session(const Session& m);
    Session decode_session(const std::vector<uint8_t>& frame);
    std::vector<uint8_t> encode_swait(const Swait& m);
    Swait decode_swait(const std::vector<uint8_t>& frame);
    std::vector<uint8_t> encode_saved(const Saved& m);
    Saved decode_saved(const std::vector<uint8_t>& frame);
    std::vector<uint8_t> encode_restored(const Restored& m);
    Restored decode_restored(const std::vector<uint8_t>& frame);
    std::vector<uint8_t> encode_serr(const Serr& m);
    Serr decode_serr(const std::vector<uint8_t>& frame);
    std::vector<uint8_t> encode_paused(const Paused& m);
    Paused decode_paused(const std::vector<uint8_t>& frame);
    std::vector<uint8_t> encode_resumed(const Resumed& m);
    Resumed decode_resumed(const std::vector<uint8_t>& frame);
    std::vector<uint8_t> encode_bwait(const Bwait& m);
    Bwait decode_bwait(const std::vector<uint8_t>& frame);
    std::vector<uint8_t> encode_bplace(const Bplace& m);
    Bplace decode_bplace(const std::vector<uint8_t>& frame);
    std::vector<uint8_t> encode_conv_sent(const ConvSent& m);
    ConvSent decode_conv_sent(const std::vector<uint8_t>& frame);
    std::vector<uint8_t> encode_blp(const Blp& m);
    Blp decode_blp(const std::vector<uint8_t>& frame);

}   // namespace saguaro::wire
