// models/qfn/qfn_host.hpp - what QfnModel needs from the engine, as an interface: the GPU build registers the engine
// (qfn_host_engine.cpp), the CPU tests a fake, any other build nothing (bind() then refuses by name).
#pragma once

#include "qfn_state.hpp"

#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace saguaro::model::qfn {

// What the host's plan says about the experts, before the load.
struct ExpertPlan {
    const mem::HostBook* book = nullptr;     // the host's RAM
    int64_t ram_bytes = -1;                  // the RAM the plan leaves the experts (-1: no word)
    int chats = 1;                           // conversations at work at once
    uint64_t kept_bytes = 0;                 // of each card's reserve, what the host added to the config's (host_args)
    std::vector<int64_t> cache_slots;        // a card's experts as planned (-1: all of its layers'); empty: no word
};

class HostEngine {
public:
    virtual ~HostEngine() = default;
    // The whole load (QfnEngine::load over `args`, args[0] the program) and the windows' init, for `chats` at once.
    virtual bool load(const std::vector<std::string>& args, int chats, std::string& err) = 0;
    virtual int64_t vocab() const = 0;
    virtual std::vector<int64_t> split() const { return {}; }   // the first layer of each later card, as loaded
    // The conversations' memory: once after load(), `parts` as ModelSpec::state, `seats` conversations at work at once.
    virtual bool bind_state(std::span<const StatePart> parts, int seats, std::string& err) {
        (void) parts, (void) seats, (void) err;
        return true;
    }
    // A row's sessions ready for a call that takes its state to at most `end` positions: at the start of every call.
    // `total`: a read's whole prompt (0: a step) - past the trained context it is read at the YaRN level.
    virtual bool hold(const SeqView& row, int64_t end, int64_t total, RowState& out, std::string& err) {
        (void) row, (void) end, (void) total, (void) out, (void) err;
        return true;
    }
    // ... and after it moved the state on: where it stands, the tokens before that (the last two count).
    virtual void stand(const RowState& row, int64_t pos, std::span<const int32_t> tail) { (void) row, (void) pos, (void) tail; }
    // A read's part up to the cell `reach`: its pictures' embedding rows by absolute position in `rows` (null: text) and
    // every cell's position in the prompt path's table; reach 0: the table back to plain text.
    virtual bool pictures(const RowState& row, std::span<const PictureRows> pics, int64_t reach, const float* const*& rows, std::string& err) {
        (void) row, (void) reach, (void) err;
        rows = nullptr;
        return pics.empty();
    }
    virtual void busy(const RowState& row, bool on) { (void) row, (void) on; }
    // The batched step, as model.hpp's calls of the same names (qfn_step.hpp): it holds and moves on its rows itself.
    virtual int lanes() const { return 1; }
    virtual bool reserve(const StepShape& largest, std::string& err) { (void) largest, (void) err; return true; }
    virtual bool begin(int lane, const Step& step, StepOut& out, std::string& err) = 0;
    virtual bool landed(int lane) { (void) lane; return true; }
    virtual bool finish(int lane, std::string& err) { (void) lane, (void) err; return true; }
    virtual bool keep(int lane, std::span<const int> cells, std::string& err) = 0;
    virtual bool settle(uint64_t conv, std::string& err) { (void) conv, (void) err; return true; }
    virtual bool land() { return true; }   // Model::land()
    // Model's read calls (qfn_read.hpp); the row is held first and stands last inside them.
    virtual int64_t read_chunk() const { return 0; }
    virtual int64_t lone_read() const { return 0; }
    virtual bool reads_beside() const { return false; }
    virtual double read_turn_ms() const { return 0; }
    virtual Status read(const SeqView& row, std::span<const int32_t> chunk, ReadCtx& ctx) {
        (void) row, (void) chunk, (void) ctx;
        return Status::fail("qfn: this engine reads no prompts");
    }
    virtual Status read_begin(const SeqView& row, std::span<const int32_t> chunk, ReadCtx& ctx) { return read(row, chunk, ctx); }
    virtual bool read_landed() { return true; }
    virtual Status read_finish() { return {}; }
    virtual int reads_together() const { return 1; }
    virtual int64_t short_read() const { return 0; }
    virtual bool read_part_over(Model::ReadPart&) { return false; }
    virtual bool reads_join() const { return false; }
    virtual bool read_join(Model::ReadPart&) { return false; }
    virtual Status read_begin(std::span<Model::ReadPart>) { return Status::fail("qfn: one read at a time"); }
    virtual spec::ModelDrafter* drafter() { return nullptr; }
    // The experts' memory (qfn_expert_host.hpp): the plan before load(), then Model's calls of the same names.
    virtual void expert_plan(const ExpertPlan& p) { (void) p; }
    virtual bool gives_chunks() const { return false; }   // the expert caches give VRAM back in chunks (asked before load)
    virtual int least_reserve_mib() const { return 0; }   // what the load raises a smaller reserve to (asked before load)
    virtual uint64_t short_of(int dev, uint64_t bytes) { (void) dev, (void) bytes; return 0; }
    virtual uint64_t give_way(int dev, uint64_t bytes) { (void) dev, (void) bytes; return 0; }
    virtual uint64_t take_back(int dev, uint64_t bytes) { (void) dev, (void) bytes; return 0; }
    virtual uint64_t give_ram(uint64_t bytes) { (void) bytes; return 0; }
    virtual int64_t expert_ram_held() const { return -1; }
    virtual uint64_t expert_cache_held() const { return 0; }
    virtual void quiet() {}
    virtual int64_t progress() const { return -1; }   // Model's calls of the same names
    virtual void stalled() {}
    virtual void side_thread() {}   // Model's call of the same name
    virtual void set_stop_flag(const std::atomic<bool>* flag) { (void) flag; }
};

using HostEngineFactory = std::unique_ptr<HostEngine> (*)();
void set_host_engine(HostEngineFactory make);           // the program's entry, once, before the first bind()
HostEngineFactory host_engine();

// SAGUARO_QFN_HOST=1: bind() loads the engine.  Off by default.
bool host_switch_on();
// SAGUARO_QFN_HOST_EXPERTS=1: the experts the card does not hold follow the routing (qfn_tier.hpp).  Off by default.
bool host_experts_on();

inline constexpr int kHostWindow = 4;                   // --spec: what the load counts for the windows
inline constexpr int kWindowRows = 8;                   // the most tokens a batch window holds (strata::kernels::kVerifyMaxT)

// The engine's arguments for one greedy chat, from the model config the engine is served with today
// (SAGUARO_QFN_HOST_CONFIG: its "args" hold the pack folder and the expert profile, which a GGUF path does not give).
// `state_bytes`: what the host's own state parts take on the card, kept out of the expert cache.
// `chats`: conversations at once; `kv_window`: cells of a conversation's K/V on the card, the rest streamed (0: all).
// `drafter`: its files and settings go along; `pictures`: the 2-D positions' tables are set up (--vision).
// `cuts`: the layer split's, card i + 1 from layer cuts[i] on (empty: one card); `search`: the load finds them itself.
// `least_reserve`: the config's reserve is at least this many MiB.
bool host_args(const std::string& config_text, const std::string& pack, int64_t max_context, uint64_t state_bytes,
               const std::vector<int64_t>& cuts, std::vector<std::string>& out, std::string& err, int chats = 1, int64_t kv_window = 0,
               bool drafter = true, bool pictures = false, bool search = false, int64_t least_reserve = 0);

// The same config's "vision" entry, as serve/qfn_host.py writes it: the picture reader's settings (whole numbers).
struct HostVision {
    bool gpu = true, no_pad = true;
    int max_tokens = 1024, min_tokens = 0, threads = 0, loan_mib = 1536, idle_s = 30;
};
bool host_vision(const std::string& config_text, HostVision& out, std::string& err);

}  // namespace saguaro::model::qfn
