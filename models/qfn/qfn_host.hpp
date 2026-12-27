// models/qfn/qfn_host.hpp - what QfnModel needs from the engine, as an interface: the GPU build registers the engine
// (qfn_host_engine.cpp), the CPU tests a fake, any other build nothing (bind() then refuses by name).
#pragma once

#include "qfn_state.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace saguaro::model::qfn {

class HostEngine {
public:
    virtual ~HostEngine() = default;
    // The whole load (QfnEngine::load over `args`, args[0] the program) and the verify window's init.
    virtual bool load(const std::vector<std::string>& args, std::string& err) = 0;
    virtual int64_t vocab() const = 0;
    virtual int max_window() const = 0;                 // the most tokens one window() takes
    virtual bool reset(std::string& err) = 0;           // the session back to an empty conversation
    // Tokens [0, n) at pos0.. through one verify window, all of them kept.
    virtual bool window(const int32_t* tokens, int n, int64_t pos0, std::string& err) = 0;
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
    // Row t's logits of the last window, vocab() floats into `dst`, complete on return.
    virtual bool logits(int t, float* dst, bool on_device, std::string& err) = 0;
};

using HostEngineFactory = std::unique_ptr<HostEngine> (*)();
void set_host_engine(HostEngineFactory make);           // the program's entry, once, before the first bind()
HostEngineFactory host_engine();

// SAGUARO_QFN_HOST=1: bind() loads the engine.  Off by default.
bool host_switch_on();
// SAGUARO_QFN_HOST_EXPERTS=1: the experts the card does not hold follow the routing (qfn_tier.hpp).  Off by default.
bool host_experts_on();

inline constexpr int kHostWindow = 4;                   // the widest window the host seat asks for

// The engine's arguments for one greedy chat, from the model config the engine is served with today
// (SAGUARO_QFN_HOST_CONFIG: its "args" hold the pack folder and the expert profile, which a GGUF path does not give).
// `state_bytes`: what the host's own state parts take on the card, kept out of the expert cache.
// `cuts`: the layer split's, card i + 1 from layer cuts[i] on (empty: one card).
bool host_args(const std::string& config_text, const std::string& pack, int64_t max_context, uint64_t state_bytes,
               const std::vector<int64_t>& cuts, std::vector<std::string>& out, std::string& err);

}  // namespace saguaro::model::qfn
