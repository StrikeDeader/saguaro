// models/ik2/tests/ik2_store_test.cpp - save and restore of an Inkling 2 conversation in host memory: values written where
// the engine writes them (visit_states: each visit's K and V rows, rings and conv histories) are found there again after
// the conversation grew, was rolled back to its checkpoint, parked, saved and loaded by a new store. No GPU.
#include "../../../tests/ik2_synth_model.hpp"
#include "ik2/ik2_model.hpp"
#include "saguaro/conv/store.hpp"
#include "saguaro/mem/part_memory.hpp"

#include <unistd.h>

#include <cstdio>
#include <cstring>
#include <filesystem>

using namespace saguaro::model;
namespace fam = saguaro::model::ik2;
namespace fs = std::filesystem;
using saguaro::conv::Record;
using saguaro::conv::Store;

static int g_fail = 0, g_checks = 0;
static void expect(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) ++g_fail, std::printf("FAIL: %s\n", what.c_str());
}

static constexpr int64_t kCtx = 4096;

// position p's rows of every full visit, the whole of every ring and history: written with, or compared to, `seed`'s values
static bool touch(const fam::Geometry& g, int tp, const Record& r, int64_t used, int seed, bool write, bool fixed_only = false) {
    std::string err;
    const auto st = fam::visit_states(g, tp, kCtx, KvView{r.views}, used, err);
    if (st.empty()) return expect(false, err), false;
    const size_t KD = (size_t) (g.c.KV / tp) * g.c.D, row = KD * (size_t) fam::kv_value_bytes();
    bool same = true;
    auto piece = [&](void* p, size_t n, size_t key) {
        uint8_t* b = (uint8_t*) p;
        for (size_t i = 0; i < n; ++i) {
            const uint8_t v = (uint8_t) ((key * 1000003u + i * 131u + (size_t) seed * 17u) >> 3);
            if (write) b[i] = v;
            else same = same && b[i] == v;
        }
    };
    for (size_t i = 0; i < st.size(); ++i) {
        const auto& x = st[i];
        const bool slide = g.sliding((int) (i % (size_t) g.c.n_visit));
        if (slide || !fixed_only)
            for (int64_t p = 0; p < (slide ? x.cap : used); ++p) {
                piece((uint8_t*) x.k + (size_t) p * row, row, i * 100000 + (size_t) p * 2);
                piece((uint8_t*) x.v + (size_t) p * row, row, i * 100000 + (size_t) p * 2 + 1);
            }
        size_t h = 0;
        for (float* q : {x.h_k, x.h_v}) piece(q, 12 * KD, 777 + i * 10 + h++);
        for (float* q : {x.h_attn, x.h_mlp}) piece(q, 12 * (size_t) g.c.C, 777 + i * 10 + h++);
    }
    return same;
}

static void round_trip(const fam::Geometry& g, const ModelSpec& spec, int tp, const std::string& name) {
    const fs::path dir = fs::temp_directory_path() / ("ik2_store_test_" + std::to_string((long) ::getpid()));
    fs::remove_all(dir);
    fs::create_directories(dir);
    saguaro::conv::StoreConfig sc;
    sc.initial_cells = 16, sc.max_cells = kCtx, sc.dir = dir.string();
    sc.identity = saguaro::conv::spec_identity(spec, "pack");
    std::string err;
    {
        auto mem = saguaro::mem::make_host_part_memory();
        Store store(spec, *mem, sc);
        Record* r = store.create(0, err);
        expect(r && store.ensure_cells(*r, 16, err), name + "a conversation of 16 positions " + err);
        if (!r) return;
        touch(g, tp, *r, 16, 1, true);
        r->fed.assign(16, 7);
        const int64_t before = r->views[0].vram.cells;
        expect(store.ensure_cells(*r, 100, err) && r->views[0].vram.cells > before, name + "grown " + err);
        expect(touch(g, tp, *r, 16, 1, false), name + "the growth keeps every visit's rows");
        touch(g, tp, *r, 100, 2, true);
        r->fed.assign(100, 7);
        expect(store.checkpoint(*r, std::vector<int32_t>(100, 7), err), name + "checkpoint " + err);
        touch(g, tp, *r, 100, 3, true, true);
        expect(!touch(g, tp, *r, 100, 2, false), name + "the rings and histories were changed");
        expect(store.restore_checkpoint(*r, err) && touch(g, tp, *r, 100, 2, false), name + "back at the checkpoint " + err);
        expect(store.park(*r, err), name + "parked " + err);
        expect(store.make_resident(*r, err) && touch(g, tp, *r, 100, 2, false), name + "back from host memory " + err);
        expect(store.save(*r, err), name + "saved " + err);
    }
    auto mem = saguaro::mem::make_host_part_memory();
    Store again(spec, *mem, sc);
    expect(again.load_dir() == 1, name + "a new store finds the file");
    for (Record* r : again.records()) {
        expect(again.make_resident(*r, err) && r->fed.size() == 100, name + "loaded " + err);
        expect(touch(g, tp, *r, 100, 2, false), name + "every visit's state is the saved one");
    }
    fs::remove_all(dir);
}

int main() {
    ::unsetenv("SAGUARO_IK2_KV");
    std::string err;
    const std::string path = (fs::temp_directory_path() / ("ik2_store_test_" + std::to_string((long) ::getpid()) + ".gguf")).string();
    ik2_synth::write_model(path, err);
    fam::Geometry g;
    const bool ok = err.empty() && fam::read_geometry(path, g, err);
    expect(ok, "the synthetic model " + err);
    if (ok) {
        ModelConfig cfg;
        cfg.pack = path, cfg.max_context = kCtx, cfg.devices = {0};
        round_trip(g, fam::describe(g, cfg), 1, "f16: ");
        ::setenv("SAGUARO_IK2_KV", "fp8", 1);
        round_trip(g, fam::describe(g, cfg), 1, "fp8: ");
        ::unsetenv("SAGUARO_IK2_KV");
    }
    fs::remove(path);
    std::printf("ik2_store_test: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
