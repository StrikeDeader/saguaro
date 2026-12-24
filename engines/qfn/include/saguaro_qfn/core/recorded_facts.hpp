// include/saguaro_qfn/core/recorded_facts.hpp - gate-plan-precheck (Ken 12-19): the RECORDED machine facts -
// the JSON the engine's --dump-facts writes from the real probe on a host that has cards, and --facts
// feeds to --plan in the probe's place.  The precheck's shape: tools/gate_plan_precheck.py reads each
// host's production configs and its facts (the host's own installed engine's --dump-facts, else the
// tool's own probe), then runs a CANDIDATE's planner locally on each - `saguaro-qfn --plan
// --settings-file <config> --json --facts <facts.json>` - so the candidate answers another host's plan
// from that host's recorded machine: no driver call, no GPU, pure CPU (the planner is P2's pure
// arithmetic, runtime/mem/include/saguaro/mem/planner.hpp).
//
// The file says what the machine IS, not only what the plan reads: each card's total AND usable bytes,
// its arch ("sm_75", "gfx1201") and NUMA node; the host's MemTotal AND MemAvailable, the cgroup limit,
// the per-node shares, the ROCm pinning limit and its margin, and the Metal block when the host is
// unified.  The planner reads the MachineFacts fields (machine_from_recorded below); the rest is the
// record - what the manager reads when a verdict surprises.  A reader takes the keys it needs and
// ignores the others: the file crosses engine versions (the installed engine dumps it, the candidate
// reads it), so a newer engine's extra keys do not break an older candidate.
//
// Pure data and text: no GPU, no probe (the probe that fills this lives in generate.cpp and needs the
// driver), no I/O beyond the one file recorded_facts_from_file reads (tests/core/recorded_facts_test.cpp
// pins the round trip and the planner's answer over it on a CPU).
#pragma once

#include "saguaro/mem/planner.hpp"

#include "strata_fmt/sf_json.h"

#include <cstdint>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace strata::core {

/// One card as recorded: the planner's two figures (vram_bytes - the total the plan prices against - and
/// its NUMA node) beside the driver's own (the usable bytes at probe time, the card's arch).
struct RecordedCard {
    uint64_t vram_bytes = 0;
    uint64_t usable_bytes = 0;
    std::string arch;
    long numa_node = -1;   // -1: not placed (the planner charges the share to node 0)
};

/// The machine as recorded - --dump-facts' subject and --facts' input.  `unified` with the `metal`
/// block: the Apple host, the one pool counted once (the planner's MetalFacts, as probed).
struct RecordedFacts {
    std::vector<RecordedCard> cards;
    uint64_t ram_bytes = 0;             // MemTotal
    uint64_t mem_available_bytes = 0;   // MemAvailable (Linux; 0 elsewhere or unreadable - the record only)
    uint64_t cgroup_limit_bytes = 0;    // 0 = no limit visible
    std::vector<uint64_t> node_bytes;   // per-node MemTotal shares; empty = one node of ram_bytes
    uint64_t ttm_pinned_limit_bytes = 0;   // ROCm's pages_limit (CTX-3a); 0 = not ROCm / unknown
    uint64_t ttm_margin_bytes = 0;
    bool unified = false;
    saguaro::mem::MetalFacts metal;
};

// ---- the JSON (the one shape --dump-facts writes and --facts reads) ---------------------------

namespace recorded_facts_detail {

inline std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (char c : s) {
        if (c == '"' || c == '\\') out.push_back('\\');
        out.push_back(c);
    }
    return out;
}

/// A JSON number from a JVal: the integer form when it is one (the file's figures are byte counts),
/// false when the key is absent, of another type or negative.
inline bool uint_field(const strata_fmt::JVal& root, const char* key, uint64_t& out) {
    const strata_fmt::JVal* v = root.get(key);
    if (v == nullptr) return true;   // absent: the field keeps its default (0 / empty)
    if (v->t != strata_fmt::JVal::NUM || !v->is_int || v->inum < 0) return false;
    out = (uint64_t) v->inum;
    return true;
}

}  // namespace recorded_facts_detail

/// The file's text: one object, the cards in probe order, the host's figures beside them.
inline std::string recorded_facts_to_json(const RecordedFacts& rf) {
    std::ostringstream s;
    s << "{\"schema\":1,\"devices\":[";
    for (size_t i = 0; i < rf.cards.size(); ++i) {
        const RecordedCard& c = rf.cards[i];
        s << (i ? "," : "") << "{\"vram_bytes\":" << c.vram_bytes
          << ",\"usable_bytes\":" << c.usable_bytes
          << ",\"arch\":\"" << recorded_facts_detail::json_escape(c.arch) << "\""
          << ",\"numa_node\":" << c.numa_node << "}";
    }
    s << "],\"ram_bytes\":" << rf.ram_bytes
      << ",\"mem_available_bytes\":" << rf.mem_available_bytes
      << ",\"cgroup_limit_bytes\":" << rf.cgroup_limit_bytes << ",\"node_bytes\":[";
    for (size_t i = 0; i < rf.node_bytes.size(); ++i) s << (i ? "," : "") << rf.node_bytes[i];
    s << "],\"ttm_pinned_limit_bytes\":" << rf.ttm_pinned_limit_bytes
      << ",\"ttm_margin_bytes\":" << rf.ttm_margin_bytes;
    if (rf.unified) {
        s << ",\"unified\":true,\"metal\":{\"pool_bytes\":" << rf.metal.pool_bytes
          << ",\"os_allowance_bytes\":" << rf.metal.os_allowance_bytes
          << ",\"recommended_max_working_set_bytes\":" << rf.metal.recommended_max_working_set_bytes
          << ",\"wired_limit_bytes\":" << rf.metal.wired_limit_bytes << "}";
    } else {
        s << ",\"unified\":false";
    }
    s << "}";
    return s.str();
}

/// Read one recorded-facts text.  false + err on a malformed file or an unusable set (no card and no
/// Metal block, no MemTotal, a node share past the total, a card on a node past the node list) - the
/// same rules the planner's fixture parser states (runtime/mem planner.hpp's parse).  Unknown keys are
/// ignored: the file crosses engine versions and a newer engine's record must still answer.
inline bool recorded_facts_from_json(const std::string& text, RecordedFacts& out, std::string& err) {
    strata_fmt::JVal root;
    try {
        root = strata_fmt::json_parse(text);
    } catch (const std::exception& e) {
        err = std::string("the facts file is not valid JSON: ") + e.what();
        return false;
    }
    if (root.t != strata_fmt::JVal::OBJ) {
        err = "the facts file is not a JSON object";
        return false;
    }
    RecordedFacts rf;
    using recorded_facts_detail::uint_field;
    if (const strata_fmt::JVal* devs = root.get("devices")) {
        if (devs->t != strata_fmt::JVal::ARR) {
            err = "the facts file's \"devices\" is not an array";
            return false;
        }
        for (size_t i = 0; i < devs->a.size(); ++i) {
            const strata_fmt::JVal& d = devs->a[i];
            if (d.t != strata_fmt::JVal::OBJ) {
                err = "the facts file's devices[" + std::to_string(i) + "] is not an object";
                return false;
            }
            RecordedCard c;
            const strata_fmt::JVal* vb = d.get("vram_bytes");
            if (vb == nullptr || vb->t != strata_fmt::JVal::NUM || !vb->is_int || vb->inum < 0) {
                err = "the facts file's devices[" + std::to_string(i) + "] has no vram_bytes";
                return false;
            }
            c.vram_bytes = (uint64_t) vb->inum;
            if (!uint_field(d, "usable_bytes", c.usable_bytes)) {
                err = "the facts file's devices[" + std::to_string(i) + "] carries a malformed usable_bytes";
                return false;
            }
            if (const strata_fmt::JVal* node = d.get("numa_node")) {
                if (node->t != strata_fmt::JVal::NUM || !node->is_int) {
                    err = "the facts file's devices[" + std::to_string(i) + "] carries a malformed numa_node";
                    return false;
                }
                c.numa_node = (long) node->inum;   // -1: not placed
            }
            if (const strata_fmt::JVal* arch = d.get("arch"); arch != nullptr && arch->t == strata_fmt::JVal::STR)
                c.arch = arch->s;
            rf.cards.push_back(c);
        }
    }
    if (!uint_field(root, "ram_bytes", rf.ram_bytes)) {
        err = "the facts file's ram_bytes is malformed";
        return false;
    }
    if (root.get("ram_bytes") == nullptr) {
        err = "the facts file names no ram_bytes (MemTotal)";
        return false;
    }
    if (!uint_field(root, "mem_available_bytes", rf.mem_available_bytes) ||
        !uint_field(root, "cgroup_limit_bytes", rf.cgroup_limit_bytes) ||
        !uint_field(root, "ttm_pinned_limit_bytes", rf.ttm_pinned_limit_bytes) ||
        !uint_field(root, "ttm_margin_bytes", rf.ttm_margin_bytes)) {
        err = "the facts file's host figures are malformed";
        return false;
    }
    if (const strata_fmt::JVal* nodes = root.get("node_bytes")) {
        if (nodes->t != strata_fmt::JVal::ARR) {
            err = "the facts file's \"node_bytes\" is not an array";
            return false;
        }
        for (size_t i = 0; i < nodes->a.size(); ++i) {
            const strata_fmt::JVal& n = nodes->a[i];
            if (n.t != strata_fmt::JVal::NUM || !n.is_int || n.inum < 0) {
                err = "the facts file's node_bytes[" + std::to_string(i) + "] is malformed";
                return false;
            }
            rf.node_bytes.push_back((uint64_t) n.inum);
        }
    }
    if (const strata_fmt::JVal* unified = root.get("unified");
        unified != nullptr && unified->t == strata_fmt::JVal::BOOL && unified->b) {
        const strata_fmt::JVal* m = root.get("metal");
        if (m == nullptr || m->t != strata_fmt::JVal::OBJ) {
            err = "the facts file says unified but carries no metal block";
            return false;
        }
        uint64_t wired = 0;
        if (!uint_field(*m, "pool_bytes", rf.metal.pool_bytes) ||
            !uint_field(*m, "os_allowance_bytes", rf.metal.os_allowance_bytes) ||
            !uint_field(*m, "recommended_max_working_set_bytes", rf.metal.recommended_max_working_set_bytes) ||
            !uint_field(*m, "wired_limit_bytes", wired)) {
            err = "the facts file's metal block is malformed";
            return false;
        }
        rf.metal.wired_limit_bytes = wired;
        rf.unified = true;
    }
    // the fixture parser's rules (planner.hpp's parse): something to plan against, a real MemTotal, the
    // node shares within it, no card on a node past the list
    if (!rf.unified && rf.cards.empty()) {
        err = "the facts file has no device lines and no metal block: nothing to plan against";
        return false;
    }
    if (rf.ram_bytes == 0) {
        err = "the facts file's ram_bytes is zero: no MemTotal recorded";
        return false;
    }
    uint64_t node_sum = 0;
    for (uint64_t b : rf.node_bytes) node_sum += b;
    if (node_sum > rf.ram_bytes) {
        err = "the facts file's node shares exceed ram_bytes (MemTotal)";
        return false;
    }
    for (const RecordedCard& c : rf.cards)
        if (c.numa_node >= 0 && !rf.node_bytes.empty() && (size_t) c.numa_node >= rf.node_bytes.size()) {
            err = "the facts file's card names a NUMA node past the node list";
            return false;
        }
    out = rf;
    return true;
}

/// Read the file at `path` (false + err when it cannot be opened or does not parse).
inline bool recorded_facts_from_file(const std::string& path, RecordedFacts& out, std::string& err) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        err = "cannot open the facts file " + path;
        return false;
    }
    std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    return recorded_facts_from_json(text, out, err);
}

/// The planner's input from the record: the cards' vram_bytes and nodes as DeviceFacts, the host's
/// figures as they are, the Metal block when unified.  false + err on a set the planner cannot use
/// (the reader already refuses those; this is the second gate, for a RecordedFacts built by hand).
inline bool machine_from_recorded(const RecordedFacts& rf, saguaro::mem::MachineFacts& out, std::string& err) {
    if (!rf.unified && rf.cards.empty()) {
        err = "no device lines and no metal block: nothing to plan against";
        return false;
    }
    if (rf.ram_bytes == 0) {
        err = "ram_bytes is zero: no MemTotal recorded";
        return false;
    }
    out = saguaro::mem::MachineFacts{};
    for (const RecordedCard& c : rf.cards) {
        saguaro::mem::DeviceFact df;
        df.vram_bytes = c.vram_bytes;
        df.node = c.numa_node;
        out.devices.push_back(df);
    }
    out.ram_bytes = rf.ram_bytes;
    out.cgroup_limit_bytes = rf.cgroup_limit_bytes;
    out.node_bytes = rf.node_bytes;
    out.ttm_pinned_limit_bytes = rf.ttm_pinned_limit_bytes;
    out.ttm_margin_bytes = rf.ttm_margin_bytes;
    if (rf.unified) out.metal = rf.metal;
    return true;
}

}  // namespace strata::core