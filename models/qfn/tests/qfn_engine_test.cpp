// models/qfn/tests/qfn_engine_test.cpp - QfnModel over a fake engine (qfn_host.hpp): the weights sized from a GGUF
// header, the switch and every refusal by name, a prompt read through windows, greedy steps, which conversation may go
// on, a failed window.  CPU only; the engine itself is the card test's (bench/qfn_host_u1_check.py).
#include "qfn/qfn_host.hpp"
#include "qfn/qfn_model.hpp"
#include "qfn/qfn_spec.hpp"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <vector>

namespace sm = saguaro::model;
namespace q = saguaro::model::qfn;
using saguaro::sample::LogitsWindow;

static int failures = 0;
static void check(bool ok, const std::string& what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
        ++failures;
    }
}
static bool has(const std::string& s, const char* part) { return s.find(part) != std::string::npos; }

static void set_env(const char* k, const char* v) {
#ifdef _WIN32
    _putenv_s(k, v != nullptr ? v : "");
#else
    v != nullptr ? setenv(k, v, 1) : unsetenv(k);
#endif
}

// ---- a GGUF of four layers with a few small tensors
struct Gguf {
    std::string kv, info, data;
    uint64_t nkv = 0, nt = 0;
    template <class T> static void put(std::string& s, T v) { s.append((const char*) &v, sizeof v); }
    static void str(std::string& s, const std::string& v) { put<uint64_t>(s, v.size()); s += v; }
    void u32(const char* k, uint32_t v) { str(kv, k); put<uint32_t>(kv, 4); put(kv, v); ++nkv; }
    void text(const char* k, const char* v) { str(kv, k); put<uint32_t>(kv, 8); str(kv, v); ++nkv; }
    void texts(const char* k, int n) {
        str(kv, k); put<uint32_t>(kv, 9); put<uint32_t>(kv, 8); put<uint64_t>(kv, (uint64_t) n); ++nkv;
        for (int i = 0; i < n; ++i) str(kv, "t" + std::to_string(i));
    }
    void f32(const std::string& name, std::vector<uint64_t> shape) {
        str(info, name); put<uint32_t>(info, (uint32_t) shape.size());
        uint64_t n = 4;
        for (uint64_t d : shape) { put(info, d); n *= d; }
        put<uint32_t>(info, 0); put<uint64_t>(info, data.size()); ++nt;
        data.append((size_t) ((n + 31) / 32 * 32), '\0');
    }
    void write(const std::filesystem::path& p) const {
        std::string s = "GGUF";
        put<uint32_t>(s, 3); put(s, nt); put(s, nkv);
        s += kv + info;
        s.append((32 - s.size() % 32) % 32, '\0');
        std::ofstream(p, std::ios::binary) << s << data;
    }
};

static constexpr int kVocab = 6;
static void write_pack(const std::filesystem::path& p) {
    Gguf g;
    g.text("general.architecture", "qwen4exp");
    g.u32("qwen4exp.block_count", 4);
    g.u32("qwen4exp.expert_count", 4);
    g.u32("qwen4exp.expert_used_count", 2);
    g.texts("tokenizer.ggml.tokens", kVocab);
    g.f32("token_embd.weight", {8, 6});              // 192
    g.f32("per_layer_token_embd.weight", {8, 100});  // 3200: neither must nor experts
    for (int l = 0; l < 4; ++l) {
        const std::string b = "blk." + std::to_string(l) + ".";
        g.f32(b + "ssm_a", {8});                     // 32
        g.f32(b + "ffn_gate_exps.weight", {8, l == 3 ? 4ull : 2ull, 4});   // 256, the last layer 512
    }
    g.write(p);
}

// ---- the fake: what reached it, and logits that name the last token and the position
struct Fake final : q::HostEngine {
    struct Log {
        std::vector<std::string> args;
        std::map<uint64_t, std::vector<int32_t>> fed;   // a conversation's tokens
        std::vector<int> widths, kept;
        std::vector<uint64_t> settled;
        int chats = 0, seats = 0, lanes = 1;
        bool fail_load = false, fail_window = false;
        int64_t vocab = kVocab;
    };
    static Log log;
    uint64_t held = 0;
    sm::Step const* step = nullptr;
    std::vector<uint64_t> step_convs;
    std::vector<int32_t> step_tokens;
    int step_width = 1;
    static void put(float* dst, int32_t tok, int64_t at) {   // the next token's logit: the count of tokens before it
        for (int i = 0; i < kVocab; ++i) dst[i] = 0;
        dst[(tok + 1) % kVocab] = (float) (at + 1);
    }
    bool load(const std::vector<std::string>& a, int chats, std::string& err) override {
        log.args = a;
        log.chats = chats;
        if (log.fail_load) err = "no room";
        return !log.fail_load;
    }
    int64_t vocab() const override { return log.vocab; }
    int max_window() const override { return 4; }
    int lanes() const override { return log.lanes; }
    bool bind_state(std::span<const sm::StatePart>, int seats, std::string&) override { log.seats = seats; return true; }
    bool hold(const sm::SeqView& row, int64_t, int64_t, q::RowState&, std::string& err) override {
        if (row.pos == 0) log.fed[row.conv].clear();
        if ((int64_t) log.fed[row.conv].size() != row.pos) { err = "asks for position " + std::to_string(row.pos); return false; }
        held = row.conv;
        return true;
    }
    bool row_window(const q::RowState&, const int32_t* t, int n, int64_t pos, float* dst, bool on_device, std::string& err) override {
        check(!on_device, "a host window is asked for as one");
        if (log.fail_window) { err = "pool"; return false; }
        auto& f = log.fed[held];
        check(pos == (int64_t) f.size(), "a window starts at the conversation's length");
        f.insert(f.end(), t, t + n);
        log.widths.push_back(n);
        if (dst) put(dst, t[n - 1], pos + n - 1);
        return true;
    }
    const std::atomic<bool>* stop = nullptr;
    void set_stop_flag(const std::atomic<bool>* f) override { stop = f; }
    sm::Status read(const sm::SeqView& row, std::span<const int32_t> chunk, sm::ReadCtx& ctx) override {
        std::string err;
        q::RowState st;
        if (!hold(row, 0, 0, st, err)) return sm::Status::fail("qfn: " + err);
        for (size_t at = 0; at < chunk.size();) {
            const size_t n = std::min<size_t>(4, chunk.size() - at);
            const bool last = at + n == chunk.size();
            if (!row_window(st, chunk.data() + at, (int) n, row.pos + (int64_t) at,
                            last && ctx.logits ? const_cast<float*>(ctx.logits->rows) : nullptr, false, err))
                return sm::Status::fail("qfn: " + err);
            at += n;
            if (!last && stop && stop->load()) {
                sm::Status s;
                s.stopped = true;
                s.done = (int64_t) at;
                return s;
            }
        }
        return {};
    }
    bool begin(int, const sm::Step& s, sm::StepOut& out, std::string& err) override {
        if (log.fail_window) { err = "pool"; return false; }
        step_convs.clear();
        step_tokens.assign(s.tokens.begin(), s.tokens.end());
        step_width = s.shape.width;
        for (size_t r = 0; r < s.rows.size(); ++r) {
            q::RowState st;
            if (!hold(s.rows[r], 0, 0, st, err)) return false;
            step_convs.push_back(s.rows[r].conv);
            for (int c = 0; c < step_width; ++c)
                put(const_cast<float*>(out.logits.rows) + (r * (size_t) step_width + (size_t) c) * kVocab, s.tokens[r * (size_t) step_width + (size_t) c],
                    s.rows[r].pos + c);
        }
        return true;
    }
    bool keep(int, std::span<const int> cells, std::string&) override {
        log.kept.assign(cells.begin(), cells.end());
        for (size_t r = 0; r < step_convs.size(); ++r)
            for (int c = 0; c < cells[r]; ++c) log.fed[step_convs[r]].push_back(step_tokens[r * (size_t) step_width + (size_t) c]);
        return true;
    }
    bool settle(uint64_t conv, std::string&) override { log.settled.push_back(conv); return true; }
};
Fake::Log Fake::log;
static std::unique_ptr<q::HostEngine> make_fake() { return std::make_unique<Fake>(); }

static std::string value_of(const std::vector<std::string>& a, const char* flag) {
    for (size_t i = 0; i + 1 < a.size(); ++i)
        if (a[i] == flag) return a[i + 1];
    return "(none)";
}

int main() {
    namespace fs = std::filesystem;
    const fs::path dir = fs::temp_directory_path() / ("qfn_engine_test-" + std::to_string((unsigned long long) (uintptr_t) &failures));
    fs::create_directories(dir);
    const fs::path pack = dir / "tiny.gguf", conf = dir / "model.json";
    write_pack(pack);
    auto write_conf = [&](const std::string& args) { std::ofstream(conf) << "{\"args\": [" << args << "], \"port\": 1}"; };
    const std::string good = "\"--pack\", \"/p\", \"--native\", \"/elsewhere/tiny.gguf\", \"--serve\", \"--mtp\", \"/m\", "
                             "\"--expert-profile\", \"/prof.bin\", \"--vram-reserve-mib\", \"100\"";
    write_conf(good);
    set_env("SAGUARO_QFN_HOST", nullptr);
    set_env("SAGUARO_QFN_HOST_CONFIG", nullptr);

    sm::ModelConfig cfg;
    cfg.pack = pack.string();
    cfg.max_context = 1024;
    cfg.devices = {0};

    // the sizes, from the header
    const sm::ModelSpec s = q::describe_config(cfg);
    check(s.info.layers == 4 && s.info.vocab == kVocab, "the fixture's geometry reads");
    uint64_t dense = 0, head = 0, must = 0, experts = 0;
    for (const auto& w : s.must) { must += w.bytes; if (w.name == "dense") dense = w.bytes; if (w.name == "head") head = w.bytes; }
    for (const auto& e : s.experts) experts += (uint64_t) e.n * e.bytes_per_expert;
    check(dense == 4 * 32 && head == 192 && must == dense + head, "the dense weights and the head are sized");
    check(s.experts.size() == 4 && experts == 3 * 256 + 512 && s.experts[3].bytes_per_expert == 128, "the experts are sized a layer");
    check(s.experts[0].quant == "F32" || s.experts[0].quant == "f32", "the experts' quant is the file's: " + s.experts[0].quant);

    auto bind_error = [&](const sm::ModelConfig& c) {
        const sm::Status st = q::make_model(c)->bind({});
        check(!st.ok, "bind refuses");
        return st.message;
    };
    float row[kVocab] = {};
    LogitsWindow w;
    w.rows = row;
    w.n_rows = 1;
    w.vocab = kVocab;
    w.where = saguaro::sample::Where::kHost;
    sm::HandleSet handles;
    auto decode = [&](sm::Model& m, uint64_t conv, int64_t pos, int32_t tok) {
        sm::SeqView v;
        v.conv = conv;
        v.pos = pos;
        const sm::Step step{{&v, 1}, {&tok, 1}, {1, 1}, {}, handles};
        sm::StepOut out;
        out.logits = w;
        return m.decode(step, out);
    };

    // the refusals, each by name
    {
        sm::ModelConfig bad = cfg;
        bad.pack = (dir / "none.gguf").string();
        check(has(bind_error(bad), "none.gguf"), "a pack that will not read is named");
        check(has(bind_error(cfg), "SAGUARO_QFN_HOST=1 turns it on"), "off by default");
        auto m = q::make_model(cfg);
        check(has(decode(*m, 1, 0, 1).message, "not bound"), "decode before bind");
        set_env("SAGUARO_QFN_HOST", "1");
        check(has(bind_error(cfg), "carries no QFN engine"), "a build without the engine");
        q::set_host_engine(&make_fake);
        check(has(bind_error(cfg), "SAGUARO_QFN_HOST_CONFIG must name"), "no config");
        set_env("SAGUARO_QFN_HOST_CONFIG", conf.string().c_str());
        sm::ModelConfig two = cfg;
        two.devices = {1, 0};
        check(has(bind_error(two), "in this order"), "the cards' order");
        two.devices = {0, 1};
        for (const char* bad_split : {"1", "4", "2,3", "x", "2,"}) {
            two.layout = bad_split;
            check(has(bind_error(two), "is no layer split over 2 cards"), std::string("the split ") + bad_split);
            check(!q::describe_config(two).placement, "and no placement");
        }
        two = cfg;
        two.parallel = 2;
        check(q::make_model(two)->bind({}).ok && Fake::log.chats == 2 && Fake::log.seats == 3, "two chats, and a seat for a read");
        write_conf("\"--pack\", \"/p\", \"--native\", \"/x/tiny.gguf\"");
        check(has(bind_error(cfg), "--expert-profile"), "a config without the profile");
        write_conf("\"--pack\", \"/p\", \"--native\", \"/x/other.gguf\", \"--expert-profile\", \"/e\"");
        check(has(bind_error(cfg), "other.gguf"), "another model's config");
        std::ofstream(conf) << "{";
        check(has(bind_error(cfg), "SAGUARO_QFN_HOST_CONFIG"), "a config that will not parse");
        write_conf(good);
        Fake::log.fail_load = true;
        check(has(bind_error(cfg), "no room"), "the load's error reaches the Status");
        Fake::log.fail_load = false;
        Fake::log.vocab = 9;
        check(has(bind_error(cfg), "vocabulary"), "another vocabulary");
        Fake::log.vocab = kVocab;
    }

    // a layer split: the placement, the parts a stage, the engine's arguments
    {
        sm::ModelConfig two = cfg;
        two.devices = {0, 1};
        two.layout = "3";
        const sm::ModelSpec t = q::describe_config(two);
        check(t.placement && t.placement->devices.size() == 2 && t.placement->logits_dev == 1 &&
                  t.placement->devices[1].layers.begin == 3 && t.placement->devices[1].layers.end == 4, "two stages");
        uint64_t w2 = 0;
        for (const auto& d : t.placement->devices) w2 += d.weight_bytes;
        check(w2 == must, "the cards' dense weights are the pack's");
        uint64_t one = 0, both = 0;
        for (const auto& p : s.state) one += p.fixed_bytes + p.bytes_per_cell * 1024;
        for (const auto& p : t.state) {
            both += p.fixed_bytes + p.bytes_per_cell * 1024;
            if (p.tiers != sm::Tier::host) check(p.dev == (p.layers.begin >= 3 ? 1 : 0), "part " + p.name + "'s card");
        }
        check(both >= one, "the split parts hold the whole ones (a stage has fixed parts of its own)");
        check(q::make_model(two)->bind({}).ok, "a split binds");
        const std::vector<std::string>& a2 = Fake::log.args;
        check(value_of(a2, "--layer-split") == "3" && value_of(a2, "--split-device") == "1", "the split reaches the engine");
        two.layout = "";
        const sm::ModelSpec u = q::describe_config(two);
        check(u.placement && u.placement->devices[1].layers.begin == 3, "no layout: by the cards' memory");
    }

    auto m = q::make_model(cfg);
    const sm::Status b = m->bind({});
    check(b.ok, "bind: " + b.message);
    // the arguments: the config's model options, none of the serve loop's, the host's parts beside the reserve
    const std::vector<std::string>& a = Fake::log.args;
    uint64_t state = 0;
    for (const auto& p : s.state)
        if (p.tiers != sm::Tier::host) state += p.fixed_bytes + p.bytes_per_cell * 1024;
    check(value_of(a, "--pack") == "/p" && value_of(a, "--native") == pack.string() && value_of(a, "--expert-profile") == "/prof.bin" &&
              value_of(a, "--max-context") == "1024" && value_of(a, "--mtp") == "/m", "the engine's arguments");
    check(value_of(a, "--vram-reserve-mib") == std::to_string(100 + 160 + 16 * 4 + ((state + 0xfffff) >> 20)),
          "the host's state parts and the step's room are kept free");
    for (const std::string& x : a) check(x != "--serve", "no serve loop");

    // a prompt of 9 through windows of 4, then greedy steps
    const std::vector<int32_t> prompt = {1, 2, 3, 4, 5, 0, 1, 2, 3};
    sm::SeqView v;
    v.conv = 7;
    sm::ReadCtx ctx;
    check(m->prefill(v, std::span<const int32_t>(prompt).first(5), ctx).ok, "the first chunk, without logits");
    v.pos = 5;
    ctx.logits = &w;
    check(m->prefill(v, std::span<const int32_t>(prompt).subspan(5), ctx).ok, "the last chunk");
    check(Fake::log.fed[7] == prompt && Fake::log.widths == std::vector<int>({4, 1, 4}), "every token once, in order");
    check(row[4] == 9.0f, "the logits are the prompt's last token's");
    int32_t tok = 4;
    for (int i = 0; i < 3; ++i) {
        check(decode(*m, 7, 9 + i, tok).ok, "a step");
        tok = (tok + 1) % kVocab;
        check(row[tok] == (float) (10 + i), "the step's logits");
    }

    // who may go on
    check(has(decode(*m, 7, 5, 1).message, "asks for position 5"), "a step back is refused");
    check(decode(*m, 7, 12, tok).ok, "a refusal leaves the conversation as it was");
    check(decode(*m, 8, 0, 1).ok && Fake::log.fed[8].size() == 1 && decode(*m, 7, 13, 1).ok, "a new conversation beside it");

    // two chats with a draft each: both rows' logits, and each keeps what it is told
    {
        std::vector<float> rows2(4 * kVocab);
        sm::SeqView two[2];
        two[0].conv = 7, two[0].pos = 14, two[1].conv = 8, two[1].pos = 1;
        const int32_t t2[4] = {1, 2, 3, 4};
        sm::StepOut out;
        out.logits = w;
        out.logits.rows = rows2.data();
        out.logits.n_rows = 2;
        out.logits.width = 2;
        check(m->reserve({2, 2}).ok && m->begin(0, sm::Step{two, t2, {2, 2}, {}, handles}, out).ok && m->landed(0) && m->finish(0).ok, "a drafted step");
        check(rows2[(size_t) kVocab + 3] == 16.0f && rows2[3 * (size_t) kVocab + 5] == 3.0f, "every cell's logits");
        const int cells[2] = {1, 2};
        check(m->keep(0, cells).ok && Fake::log.kept == std::vector<int>({1, 2}) && Fake::log.fed[7].size() == 15 && Fake::log.fed[8].size() == 3,
              "each row keeps its own");
        m->settle(8);
        check(Fake::log.settled == std::vector<uint64_t>({8}), "settled by name");
    }

    // a window that fails is the step's error
    Fake::log.fail_window = true;
    check(has(decode(*m, 8, 3, 1).message, "pool"), "the window's error reaches the Status");
    Fake::log.fail_window = false;

    // the stop flag: between windows, with what was read
    std::atomic<bool> stop{true};
    m->set_stop_flag(&stop);
    v.conv = 9;
    v.pos = 0;
    const sm::Status st = m->prefill(v, prompt, ctx);
    check(st.ok && st.stopped && st.done == 4 && Fake::log.fed[9].size() == 4, "a stopped read keeps its first window");

    m.reset();
    std::error_code ec;
    fs::remove_all(dir, ec);
    std::printf(failures == 0 ? "qfn_engine_test: OK\n" : "qfn_engine_test: %d FAILED\n", failures);
    return failures == 0 ? 0 : 1;
}
