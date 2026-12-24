// Carrying out the release policy (park_policy.hpp) on the conversation cache and the session folder.  Host code,
// called by the serve loop on its own thread (the cache has no lock; the folder has its own).
#pragma once

#include "saguaro_qfn/core/conversation_cache.hpp"
#include "saguaro_qfn/core/park_policy.hpp"
#include "saguaro_qfn/core/session_dir.hpp"

#include <vector>

namespace strata::core::park {

/// The parked entries as the policy sees them, least recently active first.  An entry is on disk when it came from
/// its file, or the folder holds its file (or a newer one of the same conversation).  An image parked WITH a
/// paused prompt read (P125j) is never on disk: no file can carry its pause (SavedConversation), and the folder's
/// file of the same conversation - an older turn's or an older leg's, its deepest checkpoint matching the image's
/// - must not make it droppable as if written (mortar 2026-11-28: a 70,400-token paused park released beside the
/// stale 42,240-token file it was read back from; 28,160 tokens, the pause record and its rows gone).
inline std::vector<Entry> entries_of(const ConversationCache& cache, const SessionDir* dir, double now) {
    std::vector<Entry> out;
    for (const auto& i : cache.list()) {
        const auto image = cache.shared_serial(i.serial);
        const bool paused = image != nullptr && image->paused();
        const bool on_disk = !paused &&
                             (i.on_disk || (dir != nullptr && dir->saved(image) == SessionDir::Saved::yes));
        out.push_back({i.serial, i.bytes, i.tokens, now - i.parked_at, on_disk, i.keep, paused});
    }
    return out;
}

struct Released {
    Entry entry;
    Action action;
};

/// Each action in turn; returns the ones that released an entry.
///   drop          the entry leaves the cache (its file is in the folder).
///   write_drop    its session write is queued if it is not, the entry leaves the cache, and the write is moved up:
///                 the image lives on in the writer's queue (a request can still take it back from there) and its
///                 RAM is freed when the write ends.
///   drop_unsaved  a queued or running write of it is stopped and the entry leaves: its RAM is free now.
///   write         PLAN-p125y c3: the entry KEEPS its RAM.  Its session write is queued if it is not and moved
///                 up; nothing is released now, and a later tick - when entries_of sees the file complete - is
///                 the one whose drop takes it ("never on disk: no", PLAN-p125y 2).
inline std::vector<Released> release(ConversationCache& cache, SessionDir* dir, const std::vector<Entry>& entries,
                                     const std::vector<Action>& actions) {
    std::vector<Released> out;
    bool wrote = false;
    for (const Action& a : actions) {
        const Entry* e = nullptr;
        for (const Entry& x : entries)
            if (x.serial == a.serial) e = &x;
        auto image = cache.shared_serial(a.serial);
        if (e == nullptr || !image || e->keep) continue;
        if (a.what == Do::write) {
            if (dir == nullptr) continue;   // (plan only asks for this with a folder; the guard is the rule)
            if (dir->saved(image) == SessionDir::Saved::no) dir->write(image);   // (or its earlier write failed)
            dir->expedite(image.get());   // (the file sooner: the RAM it holds comes back sooner)
            continue;                     // (the entry stays parked; a later tick may drop it)
        }
        if (a.what == Do::write_drop) {
            // P125x: a PAUSED image is never written - the file has no room for its pause rows and would persist
            // the cells above the pause as complete (plan() hands out no write_drop for one since P125x; this is
            // the release-side twin of the park path's `!parked_paused` guard in generate.cpp).  Leave it parked.
            if (dir == nullptr || image->paused()) continue;
            if (dir->saved(image) == SessionDir::Saved::no) dir->write(image);   // (never queued, or its write failed)
            wrote = true;
        } else if (a.what == Do::drop_unsaved && dir != nullptr) {
            dir->claim(image.get());
        }
        if (!cache.drop(a.serial)) continue;
        out.push_back({*e, a});
    }
    if (wrote) dir->expedite();   // (the images only the queue holds now)
    return out;
}

}  // namespace strata::core::park
