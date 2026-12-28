// include/saguaro/model/model.hpp - the model-family plug-in interface (ref/ARCH-saguaro.md 3;
// PLAN-migration P4's seat, first built by the DS4 port's unit 1 - PLAN-p7-ds4-port-1).
//
// A model DECLARES everything; the runtime plans, allocates, schedules and saves (ARCH 3). This header is
// the interface's seat in the tree: the types ARCH 3 names, with the types this tree has today filling
// ARCH's seats where a library is not built yet (each substitution is named at its field). The families
// live under models/<family>/ (ARCH 3: "models/<family>/register.cpp"); the first is models/ds4.
//
// Pure header, no allocation, no device: the registry is a map of the family's describe() and factory
// functions, and a family's Model implementation is what the engine path calls into (ARCH 3's Model).
#pragma once

#include "saguaro/exec/facts.hpp"
#include "saguaro/exec/plan.hpp"
#include "saguaro/mem/planner.hpp"
#include "saguaro/sample/types.hpp"

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace saguaro::mem {
struct HostBook;
}

namespace saguaro::model {

// ---- the outcome of every call (ARCH 3's Status; the engines' bool + err shape, one place) ------------

struct Status {
    bool ok = true;
    std::string message;   // the failure's words (empty when ok)
    // stopped: the call ended early on the host's stop flag (set_stop_flag), after `done` of the call's chunk
    // tokens were written; ok stays true (what was written is good), and the host keeps only those tokens.
    bool stopped = false;
    int64_t done = 0;
    // waits (ok false): the card had no memory for it and nothing of it ran; the host tries again when there is room.
    bool waits = false;

    static Status fail(std::string message) { return Status{false, std::move(message)}; }
    static Status wait(std::string message) { return Status{false, std::move(message), false, 0, true}; }
};

// ---- the declaration's vocabulary (ARCH 3's Caps / StatePart / ModelSpec) ------------------------------

// How a family's layers may be parallelised (ARCH 3: layer_split, tp, ep, cpu_lane; section 6).
enum class ParallelMode : uint8_t { layer_split, tp, ep, cpu_lane };

// The drafter kinds a family implements (ARCH 3: mtp, dspark, dflash; lookup/suffix are runtime-provided,
// never a family's declaration).
enum class DraftKind : uint8_t { mtp, dspark, dflash };

// The tiers a state part may live on (ARCH 3's StatePart.tiers: vram | host | both).
enum class Tier : uint8_t { vram, host, both };

// The determinism class (SPEC 6; ARCH 3's ModelSpec.det). E1: placement-variant - the sums' order may
// move with the placement, the result stays within the class's bar (G2's KL floor is measured per class).
enum class DeterminismClass : uint8_t { E0, E1 };

// A layer range, [begin, end).
struct LayerRange {
    int begin = 0;
    int end = 0;
};

// A host share's NUMA placement (ARCH 3; CTX-3a: the host share sits on the node of its device).
// -1: any - the runtime places it on the node of the device it serves.
struct NumaAffinity {
    int node = -1;
};

// What a family can do (ARCH 3's Caps). `turbo` carries the lossy features' names (ARCH's
// turbo::Feature; the Turbo registry is P6 item 8 - until it lands the feature names are the seat).
struct Caps {
    bool read_beside = false;   // a read may run beside decode (ARCH 2.1's reader)
    bool keep_read = true;      // a read in parts may keep its room between its parts
    bool layer_pause = true;    // a run of chunks may pause at a layer boundary (LIFE-5)
    bool images = false;        // the family has a vision tower
    bool kv_host_tier = false;  // state parts may live in host RAM and stream (QFN K/V streaming)
    std::vector<ParallelMode> parallel;
    std::vector<DraftKind> drafts;
    std::vector<std::string> turbo;
    // The conversations share the context's room: when the machine does not hold every one of them at the full context, the
    // plan guarantees as many as fit, and past those the ones at rest park. False: such a plan is refused.
    bool shares_context = false;
    std::vector<std::string> kv_formats;   // the K/V formats ModelConfig::kv may name, the default first (empty: one, no choice)
};

// One piece of a conversation's state (ARCH 3's StatePart; DRAFT-3: the drafter's parts included). A part
// is fixed (bytes_per_cell 0) or per cell (fixed_bytes 0), never both - a family with both shapes declares
// two parts. The runtime hands the allocated parts back to every call as SeqView::kv (PartView).
// `dev` is the card the part's VRAM region lives on under the family's placement (ModelSpec::placement): >= 0 a
// card of ModelConfig::devices, -1 host memory, kAnyDevice a family that places nothing (the host puts the part on
// the first device of its set - the single-card families' shape before placements were reported).
inline constexpr int kAnyDevice = -2;

struct StatePart {
    std::string name;               // "kv", "index_keys", "drafter", ...
    Tier tiers = Tier::vram;        // the tiers it may live on
    uint64_t bytes_per_cell = 0;    // per device it lives on (per the plan's layer range)
    uint64_t fixed_bytes = 0;       // per conversation (recurrent state)
    LayerRange layers;
    NumaAffinity numa;              // the host share's placement (CTX-3a)
    int dev = kAnyDevice;           // the card its region is allocated on (the placement's; see above)
    // A per-cell region's runs: `blocks` position-major runs of bytes_per_cell / blocks bytes a cell, run b at
    // b x region cells x that (a family's block-major layout, e.g. one run per (layer, K/V side)). 1: the region
    // is one position-major run. The runtime grows, windows, parks and saves a region run by run.
    int blocks = 1;
    // The cells whose bytes lie together in a run, moved only whole (a page of several heads: QFN's K/V pages, one
    // pooled key a block of cells); a region then also holds two units past the last position. 1: every cell alone.
    int unit = 1;
    // A per-cell Tier::host part in pinned memory the cards read and write themselves (QFN's streamed K/V: the card
    // holds the family's own cache of its pages). It grows in steps and stays where it is through a park.
    bool pinned = false;
    // The region grows where it is, the runs at PartRegion::stride(), and its addresses serve the next conversation when
    // this one leaves: what a family captured over them stays valid.  (Where the memory cannot: it moves, as others'.)
    bool in_place = false;
};

// ---- the family's placement report (ARCH 6: the family places its stages on the cards the host names, from
// the facts the host learned - ModelConfig::devices + ::topology; the runtime's planner checks every card's line
// from it, the conversation store allocates every part on its card, the logits window sits on the head's card).
// QFN's shape: the layer split's stage per card, priced from the pack's own bytes before load (engines/qfn
// src/exec/split_search.cpp), the K/V of a stage's layers on the stage's card, the head on the last stage's.

// One card's share of the model at the planned shape.
struct DevicePlace {
    int dev = 0;                  // the card (ModelConfig::devices' index space)
    int numa = -1;                // its NUMA node (the topology's; -1: not placed)
    std::string role;             // "stage 1 blocks 7-14", "stage 0 tp 1/2", ... (the load line's words)
    LayerRange layers;            // the layers it runs
    uint64_t weight_bytes = 0;    // the weights the family uploads to it (dense + the routed experts kept there)
    uint64_t work_bytes = 0;      // the family's own buffers on it at the planned shape (workspace, comm slots)
    uint64_t slack_bytes = 0;     // the device allocator's rounding of those allocations (an estimate)
    // the kernel library's own scratch on it at the planned shape, with its rounding: the grow-only per-card
    // buffers kernels allocate on first use (G1: NemoChonk's matmul q8 / round, the MoE quant, the chunked GDP
    // workspace). Booked in the card's must like work_bytes; 0: none (a family whose kernels allocate nothing).
    uint64_t scratch_bytes = 0;
    // of all the above, a wide prompt read's buffers: left out with ModelConfig::wide_read = false, reads then take
    // the family's slower path
    uint64_t read_bytes = 0;
    uint64_t host_bytes = 0;      // pinned host memory its stage holds (a hand-off's bounce slots, staging rings)
    // The routed experts as a cache (QFN's --expert-cache auto; the planner's expert tiers): cache_slots experts
    // of cache_slot_bytes each MAY live on this card (all of its blocks'), not in weight_bytes; the host sizes
    // the slots into what the card has left (ModelConfig::cache_slots) and refuses below cache_min_slots - the
    // rest the family serves from host RAM / the file. 0 slots: no cache (every routed expert in weight_bytes).
    uint64_t cache_slot_bytes = 0;
    int64_t cache_slots = 0;
    int64_t cache_min_slots = 0;
    // the VRAM a card whose cache is SHORT of its experts also holds (the stage a read's misses stream into); a card
    // that holds every one of its experts holds none of it (the planner books it only on a short card)
    uint64_t cache_stream_bytes = 0;
    // the stage by its width (the misses of one layer a step it streams; past it the CPU lane computes them): a
    // width of W holds cache_stream_fixed_bytes + cache_stream_turns allocations of W x cache_stream_expert_bytes
    // (each with the allocator's rounding), W at most cache_stream_width (the width cache_stream_bytes is at). The
    // host sizes it to the card's shortfall (0 per-expert: the whole stage).
    uint64_t cache_stream_fixed_bytes = 0, cache_stream_expert_bytes = 0;
    int64_t cache_stream_width = 0;
    int cache_stream_turns = 0;
};

struct Placement {
    std::string layout;               // "single", "layer-split", "tp-stages", ... (the family's row or exec's rule)
    std::vector<DevicePlace> devices; // the cards it uses, stage order
    int window_rows = 0;              // the rows of every lane's largest step together (0: the parallel rows)
    int logits_dev = -1;              // the card the head writes the logits window on (-1: host memory)
    std::vector<std::string> notes;   // why, in the load line's words
    // dense weights a card that is short may read from pinned host memory, in units of host_unit_bytes: how many
    // this placement does (ModelConfig::host_units) and the most it can (0: the family has no such path here)
    uint64_t host_unit_bytes = 0;
    uint64_t host_unit_slot = 0;   // what one takes on the card while it stands there (ModelConfig::host_units_loaded)
    int64_t host_units = 0, host_units_max = 0;
    // The host RAM the family keeps routed experts in, the one place it is booked (never in DevicePlace::host_bytes).
    // expert_ram_bytes: at most (every expert that may stand outside the cards); the plan grants none while every expert is
    // on a card, else what the conversations leave (ModelConfig::expert_ram_bytes), and the parked chats get the room less
    // that. expert_file_bytes: the drive's read cache, in RAM for good. Both 0: the family keeps none.
    uint64_t expert_ram_bytes = 0, expert_file_bytes = 0;
    bool expert_ram_whole = false;    // its copies take the RAM of the experts on the cards too (whole layers, or the model)
    bool expert_ram_pinned = false;   // it pins them (ROCm: within TTM's pages_limit)
    bool expert_ram_always = false;   // it wants them in RAM with every expert on a card too: the cards give them up as the chats grow
    bool expert_ram_must = false;     // with an expert off the cards it needs all of that: a smaller grant is no plan
};

// The model's identity (ARCH 3's ModelInfo).
struct ModelInfo {
    std::string family;
    std::string architecture;
    std::string name;
    int64_t trained_context = 0;
    int64_t vocab = 0;
    int layers = 0;
};

// Dense/shared weights per layer (ARCH 3's must: bytes, quant).
struct WeightGroup {
    std::string name;
    uint64_t bytes = 0;
    std::string quant;
    LayerRange layers;
};

// The routed experts of the MoE layers (ARCH 3's experts: n, bytes/expert, quant, staging need).
struct ExpertGroup {
    LayerRange layers;
    int n = 0;
    uint64_t bytes_per_expert = 0;
    std::string quant;
    uint64_t staging_bytes = 0;   // the pinned staging the upload needs (must(h, node)'s share)
};

// The vision tower's declaration (ARCH 3: peak bytes at the tower's max input, tokens-per-picture rule).
struct VisionSpec {
    uint64_t peak_bytes = 0;
    int tokens_per_picture = 1;
    bool served = false;    // Model::tower() encodes them; false: the pack only carries a tower
    bool on_card = false;   // the tower computes on a card: only then its peak is a loan of VRAM
};

// ---- the step's shapes (ARCH 3's SeqView / Step / StepOut; section 3.1's window) ------------------------

// One decode step's shape: `rows` conversations x `width` tokens each (1 + draft tokens per row).
struct StepShape {
    int rows = 1;
    int width = 1;
};

// A scratch view the runtime planned for the step (ARCH 3's ScratchView).
struct ScratchView {
    void* ptr = nullptr;
    size_t bytes = 0;
    int dev = -1;
};

// The step's handle set (ARCH 3's HandleSet). The runtime's handles (streams, events, graphs) land with
// P4's sched; until then the set is empty and the engine's own handles stay the engine's.
struct HandleSet {};

// ---- the conversation's state as the runtime hands it to a call (ARCH 3's KvView; 5.5: conversation-owned
// K/V, rows as views). The runtime allocates every StatePart the spec declared (the planner sizes it), keeps
// it, parks it, saves and restores it as bytes; the model reads and writes it only through these views and
// holds no conversation state of its own ("no model holds a bound sequence", ARCH 3).

// One region of one part: memory the runtime allocated. `dev` >= 0: the backend's pointer space on that
// device; -1: host memory (the host tier, registered for DMA by mem - ARCH 5.6).
struct PartRegion {
    void* base = nullptr;
    uint64_t bytes = 0;
    int64_t cells = 0;   // the positions the region holds (0 for a fixed part)
    int dev = -1;
    int64_t run_cells = 0;   // > 0: a StatePart::in_place region, its runs this many cells apart (`cells` of each backed)
    int64_t stride() const { return run_cells > 0 ? run_cells : cells; }   // run b starts at b x this
};

// One state part of one conversation, in the order of ModelSpec::state. A part is either fixed
// (bytes_per_cell 0: one region of >= fixed_bytes, in `vram` - or `host` for a host-only part) or per cell
// (fixed_bytes 0): positions [0, split) live in `host` (the host tier; caps.kv_host_tier), positions
// [split, split + vram.cells) in `vram`; host.cells is the host region's capacity (>= split). The layout inside
// a region is the family's (its spec header names it), with ONE rule the runtime relies on: a per-cell region
// is StatePart::blocks position-major runs - position p's bytes of run b at (b x region cells + p - the region's
// first position) x bytes_per_cell / blocks - so the runtime grows a region, slides its VRAM window (the oldest
// cells to the host region, split up) and parks or saves it by its [0, used) prefix run by run (runtime/conv's
// Store). The window slides only for a Tier::both part, and only when the host runs one (StoreConfig::window_cells).
// A fixed part is moved whole.
struct PartView {
    PartRegion vram;
    PartRegion host;
    int64_t split = 0;
};

struct KvView {
    std::span<const PartView> parts;   // ModelSpec::state's order (empty: the call touches no state)
};

// ARCH 3's ResidencyView: the experts' residency a row sees (P3's experts::Residency). Empty until the
// MoE families move their expert caches onto it; a dense family ignores it.
struct ResidencyView {};

// One conversation's row in a call (ARCH 3's SeqView - "all explicit"). `pos` is the position of the
// row's FIRST token in this call: a prefill chunk's tokens sit at pos .. pos + n - 1, a decode row's
// cells at pos .. pos + width - 1 (cell 0 the last sampled token, cells 1.. the drafts). The model keeps
// no depth of its own: everything at or past `pos` in the row's state is the call's to overwrite. A family's
// own per-cell slot below `pos` may be rewritten too when each call rewrites it from its own tokens (NemoChonk's
// MTP slot writes cell pos - 1, nc_model.cpp:499): the cells the RUNTIME relies on - [0, pos) as the history -
// must come out of a call as they went in, whatever positions it was sent.
// A family whose state is recurrent may refuse a `pos` it cannot serve (NemoChonk: only 0, the state's
// length, or a position inside its last decode window); the host (runtime/sched) only ever sends those:
// 0, the conversation's history length, or its reply-start checkpoint (the fixed parts restored first).
struct SeqView {
    uint64_t conv = 0;
    int64_t pos = 0;
    KvView kv;
    ResidencyView res;
    bool turbo = false;
    // The family's own note about the per-cell parts as they are now (0: a new conversation); the store keeps it with
    // them through parks and saves, and restoring a checkpoint does not set it back. QFN: the RoPE level of its keys.
    int32_t* mark = nullptr;
    // The chat's Turbo on a decode row (Caps::turbo names what the family has; all off: exact, and every read is).
    int turbo_drop = 0;   // the experts left out of each token's choice, the least wanted first (0: none)
    int turbo_skip = 0;   // leave out what is slow to reach: 1 what only the drive holds, 2 what no card holds
};

// One picture's rows for a read (the host's picture step, host-pictures-141 step 1: the request's IMG1
// blob encoded by the family's tower).  The rows replace the embedding input at positions [pos, pos + n)
// - the picture's image-token span, `pos` absolute in the row's state (the prompt's position of the
// picture's first image token, the IMG1 record's `start`).  A family's prefill intersects them with its
// chunk (a chunk may hold part of a span; the positions never move); a read without pictures carries
// none.  The rows live as long as the call (the host's encoded file outlives the read).
struct PictureRows {
    int64_t pos = 0;               // the picture's first image token's position
    int64_t n = 0;                 // the rows' count (the picture's image tokens)
    int n_embd = 0;                // each row's width
    const float* rows = nullptr;   // n x n_embd, f32, row-major
    int nx = 0, ny = 0;            // the picture's grid, columns and rows (n = nx x ny; a family with 2-D positions reads it)
};

// One read chunk's context (ARCH 3's ReadCtx; the contract is ARCH 2.1's). `logits`: where the chunk's
// LAST position's logits land (row 0, cell 0 of the runtime's window); null for a chunk whose logits
// nobody samples (a middle chunk of a long read). The ReadPipeline's handles arrive with P4's sched.
struct ReadCtx {
    sample::LogitsWindow* logits = nullptr;
    ScratchView scratch;
    HandleSet* handles = nullptr;
    // Set while the read runs when another request came: a family that can (reads_yield) ends the call at its next chunk
    // (Status::stopped, done), and the host goes on with the read that has the least left.
    const std::atomic<bool>* yield = nullptr;
    double decode_share = -1;   // read_begin(): the read stands back for steps under way for up to this share of its own time (< 0: never)
    std::span<const PictureRows> pictures;   // the read's pictures' rows (empty: a text read)
    int64_t total = 0;          // the whole prompt's length, this chunk a piece of it (0: not said)
    bool lone = false;          // nothing else runs or waits: a call of up to Model::lone_read() tokens
    std::function<void(int64_t)> read_to;   // called with the tokens done, from any thread (a lone call's progress)
    // ... and, by a family that can: card `dev`'s fixed parts stand `done` tokens on until this returns (from its own
    // thread, card by card); dev -1: `host`, the bytes of the host's fixed part there.
    std::function<void(int dev, int64_t done, std::span<const uint8_t> host)> card_at;
};

// The model's declaration to the runtime (ARCH 3's ModelSpec: pure - from the artifact + the host
// facts, no allocation).
struct ModelSpec {
    ModelInfo info;
    Caps caps;
    std::vector<WeightGroup> must;     // dense/shared weights per layer
    std::vector<ExpertGroup> experts;  // per MoE layer: n, bytes/expert, quant, staging need
    std::vector<StatePart> state;      // the conversation's state layout (DRAFT-3: drafter parts included)
    // The state's fixed parts serve every position up to this many before the one they stand at (a ring's slack past
    // its window; 0: only that one, a recurrent state). A checkpoint that close to a prompt's end needs no read of its own.
    int64_t rewind = 0;
    // A state that cannot be cut at any position (a recurrence): the conversation store keeps a restore point every so
    // many tokens of a read, thinned towards the start (conv::StoreConfig::point_every). 0: the reply start alone.
    int64_t point_every = 0;
    // A prompt past this many tokens is read another way from its first token on (SeqView::mark 1; QFN: YaRN past the
    // trained context), so a shorter one takes no such opening or point but the end of its own history. 0: no such line.
    int64_t long_from = 0;
    // ScratchFn: the bytes a StepShape needs, per device (ARCH 3: rows x window x ctx).
    std::function<uint64_t(const StepShape&)> scratch;
    std::optional<VisionSpec> vision;
    DeterminismClass det = DeterminismClass::E1;
    int64_t answer_reserve = 32768;   // compiled per family (D-001; the table's row is the source)
    // the placement over ModelConfig::devices (absent: the family places nothing - one card, every part on it)
    std::optional<Placement> placement;
};

// THE shared step (ARCH 3; SCHED-1: any number of rows, sched only). `tokens` is [rows x width], row
// major: row r's cell c is tokens[r * width + c], at position rows[r].pos + c. A row's cells are causal
// among themselves (cell c sees cells < c of its own row and the row's state below rows[r].pos); rows
// never see each other.
struct Step {
    std::span<const SeqView> rows;
    std::span<const int32_t> tokens;
    StepShape shape;
    ScratchView scratch;
    HandleSet& handles;
};

// The step's answer: the runtime-owned logits window (ARCH 3.1; one definition - the sampler's type). The
// model writes cell c of row r for every (r, c) of the step's shape (the window's `rows` pointer is the
// runtime's buffer: const in the sampler's type, written by the model) and never allocates logits. The window
// lives on ModelSpec::placement's logits_dev (the first device without a placement; host memory on a host seat).
struct StepOut {
    sample::LogitsWindow logits;
    std::vector<int> bad;   // the rows whose logits were not finite: their chats end, the others go on
    int refused = -1;       // begin() failed before anything ran, for this row alone: it ends, the others' step is made anew
    bool lost = false;      // ... and that row's state is unknown: its conversation goes, too
};

// ---- the model-provided drafter (ARCH 8's spec::Drafter for the MTP / DSpark / DFlash heads that live with
// the model; lookup / suffix are runtime-provided and implement the same propose()).
namespace spec {

// One conversation's draft request. `row.pos` is the anchor's position (the anchor is the last sampled
// token, not yet in the row's state); `row.kv` carries the conversation's parts - the drafter's own parts
// (DRAFT-3) among them. At most `max_drafts` tokens are proposed.
struct DraftReq {
    SeqView row;
    int32_t anchor = 0;
    int max_drafts = 0;
    std::span<const int32_t> text;   // the conversation's tokens before the anchor, for drafts copied from them
    uint64_t request = 0;            // the answer the row belongs to: within one the text only grows
};

// The proposals: `tokens` and `q` are [reqs x stride]; `n[i]` the drafts written for request i. `q` holds
// each drafted token's draft probability (rejection sampling's q, D-010; single-token q). It may be empty
// when the method is exact match. A drafter whose method needs the full q distribution writes `q_window`
// (a second runtime-owned window, ARCH 3.1's drafting note) when it is non-null. The host verifies drafts as
// point masses today (the sampler's qbuf null: exact for a greedy draft chain, which both families' MTP heads
// are); a sampling drafter needs its `q` passed to the verify - the host's follow-up when one exists.
struct DraftOut {
    std::span<int32_t> tokens;
    std::span<float> q;
    std::span<int> n;
    int stride = 0;
    sample::LogitsWindow* q_window = nullptr;
};

class ModelDrafter {
public:
    virtual ~ModelDrafter() = default;
    virtual DraftKind kind() const = 0;
    // The most drafts one propose() offers a row (DFlash: block - 1); the spec controller picks the width.
    virtual int max_drafts() const = 0;
    // ... and a row of a step of several rows.
    virtual int max_drafts_beside() const { return max_drafts(); }
    // It weighs the width of a chat that decodes alone itself: the loop's own choice stays out.
    virtual bool sizes_alone() const { return false; }
    // The step's drafts may follow acceptance and cost (sched::DraftWidth): the family's steps were measured at every
    // width.  Else each step verifies all of them.
    virtual bool width_by_cost() const { return false; }
    virtual Status propose(std::span<const DraftReq> reqs, DraftOut& out) = 0;
};

}  // namespace spec

// ---- the vision tower's seat (ARCH 3's Model::tower(); host-pictures-141 step 1) ------------------------------
//
// The family's picture encoder. A family without pictures answers nullptr from Model::tower(). The
// definition lives here - the interface's seat - so the host's picture step (runtime/sched's HostLoop:
// request -> IMG1 -> encode -> the rows at the image tokens' places) calls it without naming a family;
// models/glimmer/vision/tower.hpp (GL1.5's seat header) includes this file and adds nothing. The encode
// is the tower's whole contract: the IMG1 blob in (serve/img1.py - one magic for every tower), one SVE1
// embeddings file out (int32 {magic 0x31455653, n_tokens, nx, ny, n_embd} then n_tokens x n_embd
// float32 rows, one record per picture in prompt order), false + err on anything the tower refuses.
namespace vision {

// (gl-pictures-141 step 5) Where an encode runs at - R1's order (on_gpu()'s comment's): the free VRAM now;
// else the K/V park, then the encode; else the CPU.  The loop gathers the facts at the moment the
// encode starts (runtime/sched's pic_place) and asks the tower; the tower answers where its encode
// should run and how much room the park must make; the loop parks the room on its own thread before the
// encode starts and restores it when the encode lands; the encoder thread tells the tower the backend with
// set_gpu(), and once more (the CPU) for a card encode that failed.
// Reported, not planned (Q9): nothing is reserved at load, and the facts are the ones at that moment.
struct PlaceFacts {
    uint64_t free_vram = 0;    // the free VRAM on the encoder's card now (0: a CPU host, or none free)
    uint64_t parkable = 0;     // the bytes the park path can free on that card now (the idle device-tier records' + the
                               // asking conversation's own - its read waits for the rows anyway)
    uint64_t host_ram = 0;     // the host's available RAM (0: unknown - the park's room is not promised)
    uint64_t loan = 0;         // the tower's peak_bytes(): the figure the planner counts
};
struct PlacePlan {
    bool gpu = false;          // run the encode on a card (false: the CPU)
    uint64_t park_bytes = 0;   // the bytes to park to make the room (0: the free VRAM already fits, or CPU)
};

class Tower {
public:
    virtual ~Tower() = default;

    // The peak the planner counts in must(d) (D-031, ref/ARCH-saguaro.md 5.8): this tower's activations at
    // its maximum input.  Between encodes no loan exists and the room is the expert cache's (5.8); during
    // one the broker lends these bytes and they are not reclaimable.  A tower that takes pictures never
    // answers 0 - the planner would count nothing and the loan would be unbacked.
    virtual uint64_t peak_bytes() const = 0;

    // The tokens one picture's span carries in the prompt (the family's rule; GL1.5: 4,096).  The server
    // scales every picture to the tower's maximum input before encoding, so this is also the worst case
    // the loan above is sized against.
    virtual int tokens_per_picture() const = 0;

    // One encode: the IMG1 blob's pictures (serve/img1.py - one magic for every tower) -> one SVE1
    // embeddings file, one record per picture in prompt order.  The host splices the rows into the prompt
    // at each picture's `start` (host-pictures-141 step 1) and keeps each picture's rows in host RAM
    // (mmproj-reserve-142 step 2: keyed by the picture's content and this encoder's file, oldest out),
    // so a picture already encoded is not sent here again.
    // False + err: the blob is not IMG1, the tower refused a picture, or the encode failed.
    // `abandon` (the caller's, nullable): when set, the encode stops at its next check (per block / per picture,
    // so within a block) and returns false without writing a usable answer; the caller removes `out`.
    virtual bool encode(const std::string& blob, const std::string& out, std::string& err,
                        const std::atomic<bool>* abandon = nullptr) = 0;

    // Where the LAST encode ran.  Q9: the choice is made per encode, from the free VRAM at that moment -
    // never reserved at load - so the answer is only meaningful after an encode() and is reported, not
    // planned.  (R1's order: free VRAM now; else the K/V park, then the encode; else the CPU.)
    virtual bool on_gpu() const = 0;

    // (gl-pictures-141 step 5) The place this tower's NEXT encode should run at, from the facts at that
    // moment (the loop's pic_place gathers them).  The default answers the CPU and parks nothing: a tower
    // whose encoder is in the host - or that has no park policy - runs where it runs, and the loop changes
    // nothing for it.  A family whose tower runs in an external program answers R1's order here
    // (models/glimmer/vision's GlimmerTower).
    virtual PlacePlan place(const PlaceFacts& f) const {
        (void) f;
        return {};
    }

    // (gl-pictures-141 step 5) The backend the loop tells this tower's next encode to run at (place()'s
    // answer).  A tower that runs in an external program starts it there - a program at the other backend
    // is started fresh at the next encode (Q9's place is per encode); a tower whose encoder is in the host
    // answers the call and keeps its own backend (the default).
    virtual void set_gpu(bool gpu) { (void) gpu; }

    // The memory the encoder keeps between encodes goes back; the next encode loads it again.  The encoder thread
    // calls it between encodes: at once where chats were parked for the last one, else after a short idle time.
    virtual void release() {}

    // The card the encodes run on, as this process numbers it: the one the plan books the loan on.  Told once,
    // before the first encode.  A tower inside the host's own process keeps its own device (the default).
    virtual void set_device(int dev) { (void) dev; }

    // A tower in a program of its own that keeps its memory between encodes (QFN's elastic encoder).  device(): the card
    // it computes on (-1: the head's).  resident(): it stands there now - its next encode needs no room.  release_idle():
    // true once nothing of it stands on a card any more, stopping it after its own idle time; never waits.
    virtual int device() const { return -1; }
    virtual bool resident() const { return false; }
    virtual bool release_idle() { return true; }
};

}  // namespace vision

// ---- the Model (ARCH 3's class) -------------------------------------------------------------------------

class Model {
public:
    virtual ~Model() = default;

    // ARCH 3's bind() names (const mem::Plan&, mem::Bindings&, experts::Residency&, exec::Plan&). What
    // this tree has: mem::PlanResult (the planner's verdict, runtime/mem/planner.hpp) and exec::Plan
    // (runtime/exec/plan.hpp); experts::Residency is P3's (not built - the DS4 port's unit 3 moves the
    // engine's expert cache onto it) and the binding verdicts the engine reads at load (runtime/mem/
    // binding.hpp). Unit 1's bind() carries what exists; units 2-3 split it into ARCH's four as the
    // libraries land. The weights upload into buffers the planner allocated - no allocation inside
    // (ARCH 3); until the planner sizes the engine's buffers (units 2-3), bind() loads the engine as it
    // loads today, its own memory recorded through the Ledger route (src/ds4/ds4_mem_route.hpp).
    struct BindInput {
        const mem::PlanResult* plan = nullptr;   // the planner's verdict (may be null: the engine plans itself today)
        const exec::Plan* exec = nullptr;        // the execution plan (may be null)
        const mem::HostBook* ram = nullptr;      // the host's ledger and its free RAM (mem/host_book.hpp; may be null); outlives the model
    };
    virtual Status bind(const BindInput& in) = 0;

    // One read chunk for one conversation (ARCH 3; the contract is 2.1's): the chunk's tokens at
    // row.pos .. row.pos + n - 1 into the row's state, the last position's logits into ctx.logits when set.
    virtual Status prefill(const SeqView& row, std::span<const int32_t> chunk, ReadCtx& ctx) = 0;

    // THE shared step: any number of rows (1 + draft tokens each); sched only (SCHED-1).
    // Both calls return with their logits COMPLETE in the window: the host copies and samples them at once (a
    // family that launches on its own non-blocking stream synchronizes it before returning).
    virtual Status decode(const Step& step, StepOut& out) = 0;

    // A read under way beside steps, on threads of its own: prefill() cut in two.  One at a time; what `row`, `chunk` and
    // `ctx` point to stays the caller's until read_finish(), which waits for the read's end and carries its Status.  The
    // caller asks read_landed() at least a few times a second: a part of the read's work is done in it.
    virtual bool reads_beside() const { return false; }
    // Reads that cannot run beside steps take turns with the answers, a call and as much decoding of this long each (0: the
    // host's own share).
    virtual double read_turn_ms() const { return 0; }
    virtual Status read_begin(const SeqView& row, std::span<const int32_t> chunk, ReadCtx& ctx) { return prefill(row, chunk, ctx); }
    virtual bool read_landed() { return true; }
    virtual Status read_finish() { return {}; }
    // Several rows' reads in one call under way, their tokens in shared chunks (a family whose prompt path can): at most
    // reads_together() rows.  It ends once one of them has read its chunk, or gives way; `st` then says how far each came
    // (stopped, done >= 0).  A part that cannot be read is refused in its `st` at once, the others go on; the call fails
    // when none is left.  The parts stay the caller's until read_finish(), whose Status is the call's own.
    struct ReadPart {
        SeqView row;
        std::span<const int32_t> chunk;
        ReadCtx* ctx = nullptr;
        Status st;
    };
    virtual int reads_together() const { return 1; }
    // A prompt of at most so many tokens before its last goes through the decode windows; read anew it costs less than a
    // stop for a checkpoint in it.  0: none does.
    virtual int64_t short_read() const { return 0; }
    // Whether a part's chunk is through while the call goes on for the others: its `st` and its logits stand and its row may
    // step.  Asked again after true it says true; read_finish() leaves such a part alone.
    virtual bool read_part_over(ReadPart&) { return false; }
    virtual Status read_begin(std::span<ReadPart>) { return Status::fail("this family reads one prompt at a time"); }
    // A call of parts begun beside steps (decode_share >= 0; one part will do) that others may join: it goes on until every
    // part is through, each of them told by read_part_over() as it is.  read_join(): false: not now, nothing was done.
    virtual bool reads_join() const { return false; }
    virtual bool read_join(ReadPart&) { return false; }

    // Steps under way at once: a model over several stages of cards takes the next group of rows while a later stage
    // still works on the one before.  The host sends one step a lane, a conversation in one lane at most, and calls
    // everything here from one thread; prefill() and the drafter may be called for other rows meanwhile.  Steps
    // land in the order they began.  A model of one stage keeps the defaults: begin() is the whole step.
    virtual int lanes() const { return 1; }
    // Whether a chat stays in its lane from step to step (QFN's slot groups: a step is captured for the chats it holds).
    virtual bool lanes_keep_chats() const { return false; }
    // Once, before the first step: the largest step a lane will carry (buffers, prepared stages).
    virtual Status reserve(const StepShape& /*largest*/) { return {}; }
    // After reserve(): the shapes steps will have, the most usual first.  What a shape's first step would pay for is
    // done here, before a chat waits on it; a few seconds at most.
    virtual void warm(std::span<const StepShape> /*shapes*/) {}
    // Starts a step; what `step` and `out` point to stays the caller's until finish().  A failure leaves nothing under way.
    virtual Status begin(int /*lane*/, const Step& step, StepOut& out) { return decode(step, out); }
    // Would finish() return without waiting?
    virtual bool landed(int /*lane*/) { return true; }
    // Waits until the lane's logits are complete and the lane is free.
    virtual Status finish(int /*lane*/) { return {}; }
    // After a finish() that went well, once the host has chosen: the cells each row of the step keeps, 1 .. its width, in
    // the step's order.  The model may still be writing them behind this call - settle() waits.  A failure drops the rows.
    virtual Status keep(int /*lane*/, std::span<const int> /*cells*/) { return {}; }
    // Returns once nothing of the conversation's state is still being written: before the host moves, copies or frees it.
    virtual void settle(uint64_t /*conv*/) {}
    // Returns true once nothing on the cards waits for the host's thread: memory can go back (a free waits for the whole
    // card).  Steps and reads under way may stay so; a read may end at its next chunk.  False: not to be had now.
    virtual bool land() { return true; }

    // MTP / DSpark / DFlash heads live with the model; valid after bind(), owned by the model.
    virtual spec::ModelDrafter* drafter() { return nullptr; }
    virtual vision::Tower* tower() { return nullptr; }

    // A quiet point: no row in flight (the host calls it when its loop goes idle). A family with a cache to
    // settle (NemoChonk's expert refill) does it here, off every step's path.
    virtual void quiet() {}
    // The layer split the load chose where ModelConfig::layout left it open, as a layout's text (empty: as described).
    // The host describes the model again with it: the state parts and their cards follow.
    virtual std::string bound_layout() const { return {}; }
    // The prompt tokens a prefill() call takes best, once bound (0: the host's default).
    virtual int read_chunk() const { return 0; }
    // ... and the most while it is the host's only work (reads_yield: an arrival ends it at its next chunk). 0: no more.
    virtual int64_t lone_read() const { return 0; }
    // The store holds room for a prompt's whole length from its first chunk on (a family that borrows memory for its
    // read's buffers would lay them out again at every growth).
    virtual bool backs_whole_read() const { return false; }
    virtual bool reads_yield() const { return false; }

    // The host's watchdog, from its own thread: a count that moves while a long call gets on (a read's layers or passes);
    // -1: the family says nothing, a read's call gets time by its tokens.  stalled(): nothing moved for the limit and the
    // process ends next: say where it stands, let no card spin on.
    virtual int64_t progress() const { return -1; }
    virtual void stalled() {}

    // Called first on each thread the host starts for files: a family that pins the host's thread moves it off that core.
    virtual void side_thread() const {}
    // The host's stop flag (a service stop, or the cancel of the chat whose read runs): handed over once, before the first call. A family whose prefill
    // works in pieces checks it between pieces and ends early with Status::stopped and `done` tokens written;
    // one-piece families ignore it and end at the call's end, as before.
    virtual void set_stop_flag(const std::atomic<bool>* /*flag*/) {}

    // Book as used (QFN's give-way, engines/qfn/src/program/generate.cpp's resident budget): the conversations start
    // small and grow; a card short of room for a growth asks the family to give `bytes` of VRAM on `dev` back from
    // what it can (NemoChonk: its expert cache, coldest chunks first - those experts fall to the CPU lane); the bytes
    // freed. (A model of several lanes may be asked with steps under way.) take_back: at a quiet point the card has `bytes` free past its reserve again - the family may take up
    // to that back (its cache regrown to at most the load's size); the bytes taken.
    // short_of: what the family's cache should give before a chat takes `bytes` more on `dev`, so that the card keeps free
    // what the family leaves for the rest (its own windows, a desktop); 0: the plan's budget alone decides.
    virtual uint64_t short_of(int /*dev*/, uint64_t /*bytes*/) { return 0; }
    virtual uint64_t give_way(int /*dev*/, uint64_t /*bytes*/) { return 0; }
    virtual uint64_t take_back(int /*dev*/, uint64_t /*bytes*/) { return 0; }
    // The give-way table's rank 5 (expert_ram_tier, config::kGiveWayOrder): the family's expert RAM tier gives
    // `bytes` back, coldest first (NemoChonk: NcExperts::give_ram - its experts fall to the file tier, a read
    // re-stages them).  The bytes freed.  The RAM tier is global (no card).  (0: the family has no RAM tier.)
    virtual uint64_t give_ram(uint64_t /*bytes*/) { return 0; }
    // The RAM the experts' copies hold once bind() has returned, for a family whose copies stay as they are from then on
    // (-1: they may still grow, or are not counted: all of ModelConfig::expert_ram_bytes is theirs).
    virtual int64_t expert_ram_held() const { return -1; }
    // ... and beside them the drive's read cache (the RAM ledger's line).
    virtual uint64_t expert_cache_held() const { return 0; }
};

// ---- the family registry (ARCH 3's register_family; models/<family>/register.cpp) ------------------------

// The config a family's describe() and factory take (ARCH 3's config::ModelConfig seat: the request's
// model facts - the pack, the context, the shapes - not the runtime's settings, which the planner reads
// from config/settings.toml).
struct ModelConfig {
    std::string pack;             // the model's pack (DS4: the <model>/maya-ds4 folder, or a GGUF)
    std::string mtp_pack;         // the family's separate MTP GGUF (the release's two-file layout: mtp-<model>-*.gguf),
                                  // read when the pack carries no MTP tensors; empty: the pack alone (nc-n1-7-setup's key)
    std::string mmproj;           // the vision tower's mmproj file (host-pictures-141 step 2: NemoChonk reads it by
                                  // name; empty: the family locates its own, or has none - the vision fact is off)
    std::string vision_exe;       // the vision program's path (gl-pictures-141 step 1: Glimmer's tower drives an
                                  // external program - vision-glimmer, QFN's reader's shape; empty: a family whose
                                  // tower is in the host, or has none)
    int64_t max_context = 0;      // 0: the family's trained context
    std::vector<int> devices;     // the card indices (empty: every visible)
    // the facts the host learned about `devices` (exec's shapes: a DeviceFact per card - VRAM, NUMA node - and the
    // P2P matrix); empty: the family knows only the indices (no NUMA, no P2P, equal cards)
    exec::TopologyFacts topology;
    std::string layout;           // the family's layout row, or "exec" (exec::choose); empty: the family's default
    int tp = 1;                   // the tensor-parallel width of a group
    int parallel = 1;             // the conversations held at once (G)
    // the expert VRAM slots the host sized per card (DevicePlace::cache_slots), one entry per `devices` entry
    // (-1: every slot the card reports); empty: the family's default (every expert on its card)
    std::vector<int64_t> cache_slots;
    std::vector<int64_t> stream_width;   // per cfg.devices entry: the stream stage's width the host booked (-1: the family's)
    std::string kv;               // the K/V format, one of Caps::kv_formats (empty: the family's default)
    int64_t kv_window = -1;       // the K/V window's cells a chat (0: none; -1: not settled yet, one may be used)
    int64_t expert_ram_bytes = -1;   // what the plan granted of Placement::expert_ram_bytes (-1: none asked for, no plan)
    int64_t host_units = 0;       // the weight units kept in pinned host memory (Placement::host_units)
    int64_t host_units_loaded = 0;   // ... of them on the card from the load until the conversations need the room (give_way)
    bool drafter = true;          // the family's drafter on (DS4: the DSpark blocks)
    int draft = -1;               // the most drafts a row a step (-1: the drafter's own most)
    // The steps the host will ask for over this many lanes and up to this width (empty: parallel x width): reserve()'s and
    // warm()'s, for the plan.
    std::function<std::vector<StepShape>(int lanes, int width)> step_shapes;
    bool wide_read = true;        // the wide read's buffers, where the family has one (DevicePlace::read_bytes)
    bool lookup = false;          // prompt-lookup drafting
    bool vision = true;           // the vision tower, when the pack has one
};

using DescribeFn = ModelSpec (*)(const ModelConfig&);
using Factory = std::unique_ptr<Model> (*)(const ModelConfig&);

struct Family {
    std::string family;
    DescribeFn describe = nullptr;
    Factory factory = nullptr;
};

// The registry: one map for the process. A re-registration replaces the family's entry (a family's
// register.cpp is linked once per binary; the replacement exists for the tests' fakes).
inline std::unordered_map<std::string, Family>& family_table() {
    static std::unordered_map<std::string, Family> t;
    return t;
}

inline void register_family(std::string_view family, DescribeFn describe, Factory factory) {
    Family& f = family_table()[std::string(family)];
    f.family = std::string(family);
    f.describe = describe;
    f.factory = factory;
}

// The family's entry, or nullptr for an unknown family (a wiring error the caller names, never a
// memory outcome).
inline const Family* find_family(std::string_view family) {
    auto it = family_table().find(std::string(family));
    return it == family_table().end() ? nullptr : &it->second;
}

// A pack's general.architecture -> the family that serves it, for a family that is not in every build (the host's own
// table names the others).
inline std::unordered_map<std::string, std::string>& arch_table() {
    static std::unordered_map<std::string, std::string> t;
    return t;
}
inline void register_arch(std::string_view arch, std::string_view family) { arch_table()[std::string(arch)] = std::string(family); }

inline std::vector<std::string> family_names() {
    std::vector<std::string> out;
    out.reserve(family_table().size());
    for (const auto& [name, f] : family_table()) out.push_back(name);
    return out;
}

}  // namespace saguaro::model