// include/saguaro_qfn/program/admit_pics.hpp - GitHub #36: what a state a slot holds owes a request before the request
// may go on from it (header-only: key arithmetic, no device state, no environment).
//
// A picture is its PLACE and its KEY (#2228), not its tokens: the <|image_pad|> runs of two different pictures of
// the same size are the same tokens, so two conversations that hold the same tokens need not hold the same
// picture.  Before #36 the slot admission path therefore refused every picture conversation outright - a
// conversation with a picture was read again from the checkpoint before its first picture on every turn, even for
// an identical request (15,270 tokens: 0 reused, 10.6 s; after: 15,265 reused, 1.0 s).  A state is now a
// candidate when the pictures below its end are exactly the request's: their cells were then written at the same
// (t, h, w), so a copy of them is the state this read would have reached.
//
// For a text request (no pictures) every one of these reduces to the rule it replaced: a state with no pictures
// matches an empty request, and a slot marked for pictures is no source for a text request.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace strata::program::admit_pics {

/// The pictures' keys below `L`: the ones a state ending at L was written with.  `all` is the request's pictures'
/// keys in prompt order, each its place (`start`) and its key.
template <class K>
inline std::vector<K> imgs_below(const std::vector<K>& all, int64_t L) {
    std::vector<K> v;
    for (const K& k : all)
        if (k.start < L) v.push_back(k);
    return v;
}

/// A held state - a slot's whole conversation, one of its checkpoints, or a saved copy's - may be continued by
/// this request: the pictures below its end are exactly the request's.  A text request takes nothing of a state
/// that holds pictures, and a picture request takes nothing of a state holding another picture.
template <class K>
inline bool state_matches(const std::vector<K>& held, const std::vector<K>& req, int64_t L) {
    return held == imgs_below(req, L);
}

/// A slot is a candidate at all for this request: one marked for pictures is no source for a text request (its
/// cells sit at other positions than their index), and is for a picture request whose keys match - which the
/// caller then asks of its state with state_matches.
template <class K>
inline bool slot_candidate(bool slot_has_pics, const std::vector<K>& req) {
    return !slot_has_pics || !req.empty();
}

/// The placement (conv_place) names a request's slot by what the slots hold: whether this one's tokens may draw it.
/// A picture conversation's draw a picture request only.  Tokens are enough to name the slot: the read then asks
/// state_matches before it goes on from that state.
inline bool slot_attracts(bool cached, bool slot_has_pics, bool picture_request) {
    return cached && (!slot_has_pics || picture_request);
}

/// The server's picture keys ride the request's line (img_keys, prompt order), so the placement can tell another
/// picture before the read does: false when one of the held pictures differs before kEditKeeps of the held tokens -
/// two chats that open alike, not one chat edited.  A side without keys (an older server) is judged by its tokens.
template <class K>
inline bool pictures_draw(const std::vector<K>& held, const std::vector<uint64_t>& held_keys,
                          const std::vector<uint64_t>& req_keys, size_t held_tokens, double edit_keeps) {
    if (held_keys.size() != held.size() || req_keys.empty()) return true;
    for (size_t i = 0; i < held.size() && i < req_keys.size(); ++i)
        if (held_keys[i] != req_keys[i]) return (double) held[i].start >= edit_keeps * (double) held_tokens;
    return true;
}

/// The reader pool's pre-read is a text request's: it matches a conversation by its tokens alone, so for a
/// picture request it would settle for the checkpoint before the first picture and hide the deeper state the
/// inline fetch finds by tokens AND keys.  A picture request's file is that fetch's.
template <class K>
inline bool pre_read_eligible(const std::vector<K>& req) {
    return req.empty();
}

}  // namespace strata::program::admit_pics