// runtime/wire/tests/wire_dispatch.hpp - the kind->codec dispatcher the wire's fuzz target and the
// C++ replay test (wire_fuzz.cpp, wire_replay_test.cpp) drive: the generated codec gives one
// decode_<name> / encode_<name> per message and no generic entry, so the tests dispatch on the
// frame's kind themselves.  Header-only, test-only - nothing in the engine or the server includes
// it.  A bad frame throws wire_error (the loud family); any other exception escaping is the bug the
// fuzz target exists to catch.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "wire_gen.hpp"

namespace saguaro::wire::test {

/// Decode one frame by its kind; returns the message's name.  wire_error on any bad frame.
inline const char* decode_any(const std::vector<uint8_t>& frame) {
    if (frame.size() < 5) throw wire_error("frame: shorter than the length + kind bytes");
    const uint8_t kind = frame[4];
    switch (kind) {
        case Token::msg_kind: decode_token(frame); return Token::msg_name;
        case BatchToken::msg_kind: decode_batch_token(frame); return BatchToken::msg_name;
        case Hello::msg_kind: decode_hello(frame); return Hello::msg_name;
        case HelloAck::msg_kind: decode_hello_ack(frame); return HelloAck::msg_name;
        case Gen::msg_kind: decode_gen(frame); return Gen::msg_name;
        case Geni::msg_kind: decode_geni(frame); return Geni::msg_name;
        case Bgen::msg_kind: decode_bgen(frame); return Bgen::msg_name;
        case Bgeni::msg_kind: decode_bgeni(frame); return Bgeni::msg_name;
        case Stop::msg_kind: decode_stop(frame); return Stop::msg_name;
        case Bstop::msg_kind: decode_bstop(frame); return Bstop::msg_name;
        case Byield::msg_kind: decode_byield(frame); return Byield::msg_name;
        case VramTarget::msg_kind: decode_vram_target(frame); return VramTarget::msg_name;
        case Vlend::msg_kind: decode_vlend(frame); return Vlend::msg_name;
        case Vreclaim::msg_kind: decode_vreclaim(frame); return Vreclaim::msg_name;
        case Quit::msg_kind: decode_quit(frame); return Quit::msg_name;
        case Ready::msg_kind: decode_ready(frame); return Ready::msg_name;
        case Info::msg_kind: decode_info(frame); return Info::msg_name;
        case Pp::msg_kind: decode_pp(frame); return Pp::msg_name;
        case Resume::msg_kind: decode_resume(frame); return Resume::msg_name;
        case Reused::msg_kind: decode_reused(frame); return Reused::msg_name;
        case Rhb::msg_kind: decode_rhb(frame); return Rhb::msg_name;
        case Rdone::msg_kind: decode_rdone(frame); return Rdone::msg_name;
        case Done::msg_kind: decode_done(frame); return Done::msg_name;
        case Bdone::msg_kind: decode_bdone(frame); return Bdone::msg_name;
        case Badm::msg_kind: decode_badm(frame); return Badm::msg_name;
        case Bq::msg_kind: decode_bq(frame); return Bq::msg_name;
        case Brp::msg_kind: decode_brp(frame); return Brp::msg_name;
        case Bra::msg_kind: decode_bra(frame); return Bra::msg_name;
        case Bre::msg_kind: decode_bre(frame); return Bre::msg_name;
        case Yielded::msg_kind: decode_yielded(frame); return Yielded::msg_name;
        case Err::msg_kind: decode_err(frame); return Err::msg_name;
        case Fatal::msg_kind: decode_fatal(frame); return Fatal::msg_name;
        case Bstat::msg_kind: decode_bstat(frame); return Bstat::msg_name;
        case Pstat::msg_kind: decode_pstat(frame); return Pstat::msg_name;
        case Stat::msg_kind: decode_stat(frame); return Stat::msg_name;
        case Hmem::msg_kind: decode_hmem(frame); return Hmem::msg_name;
        case Kmem::msg_kind: decode_kmem(frame); return Kmem::msg_name;
        case Bidle::msg_kind: decode_bidle(frame); return Bidle::msg_name;
        case VramReport::msg_kind: decode_vram_report(frame); return VramReport::msg_name;
        case Vlent::msg_kind: decode_vlent(frame); return Vlent::msg_name;
        case Vreclaimed::msg_kind: decode_vreclaimed(frame); return Vreclaimed::msg_name;
        case Session::msg_kind: decode_session(frame); return Session::msg_name;
        case Swait::msg_kind: decode_swait(frame); return Swait::msg_name;
        case Saved::msg_kind: decode_saved(frame); return Saved::msg_name;
        case Restored::msg_kind: decode_restored(frame); return Restored::msg_name;
        case Serr::msg_kind: decode_serr(frame); return Serr::msg_name;
        default: throw wire_error("frame: unknown kind " + std::to_string(kind));
    }
}

/// Decode one frame and re-encode it: the round trip the replay test pins byte for byte.
/// wire_error on any bad frame.
inline std::vector<uint8_t> decode_and_reencode(const std::vector<uint8_t>& frame) {
    if (frame.size() < 5) throw wire_error("frame: shorter than the length + kind bytes");
    const uint8_t kind = frame[4];
    switch (kind) {
        case Token::msg_kind: return encode_token(decode_token(frame));
        case BatchToken::msg_kind: return encode_batch_token(decode_batch_token(frame));
        case Hello::msg_kind: return encode_hello(decode_hello(frame));
        case HelloAck::msg_kind: return encode_hello_ack(decode_hello_ack(frame));
        case Gen::msg_kind: return encode_gen(decode_gen(frame));
        case Geni::msg_kind: return encode_geni(decode_geni(frame));
        case Bgen::msg_kind: return encode_bgen(decode_bgen(frame));
        case Bgeni::msg_kind: return encode_bgeni(decode_bgeni(frame));
        case Stop::msg_kind: return encode_stop(decode_stop(frame));
        case Bstop::msg_kind: return encode_bstop(decode_bstop(frame));
        case Byield::msg_kind: return encode_byield(decode_byield(frame));
        case VramTarget::msg_kind: return encode_vram_target(decode_vram_target(frame));
        case Vlend::msg_kind: return encode_vlend(decode_vlend(frame));
        case Vreclaim::msg_kind: return encode_vreclaim(decode_vreclaim(frame));
        case Quit::msg_kind: return encode_quit(decode_quit(frame));
        case Ready::msg_kind: return encode_ready(decode_ready(frame));
        case Info::msg_kind: return encode_info(decode_info(frame));
        case Pp::msg_kind: return encode_pp(decode_pp(frame));
        case Resume::msg_kind: return encode_resume(decode_resume(frame));
        case Reused::msg_kind: return encode_reused(decode_reused(frame));
        case Rhb::msg_kind: return encode_rhb(decode_rhb(frame));
        case Rdone::msg_kind: return encode_rdone(decode_rdone(frame));
        case Done::msg_kind: return encode_done(decode_done(frame));
        case Bdone::msg_kind: return encode_bdone(decode_bdone(frame));
        case Badm::msg_kind: return encode_badm(decode_badm(frame));
        case Bq::msg_kind: return encode_bq(decode_bq(frame));
        case Brp::msg_kind: return encode_brp(decode_brp(frame));
        case Bra::msg_kind: return encode_bra(decode_bra(frame));
        case Bre::msg_kind: return encode_bre(decode_bre(frame));
        case Yielded::msg_kind: return encode_yielded(decode_yielded(frame));
        case Err::msg_kind: return encode_err(decode_err(frame));
        case Fatal::msg_kind: return encode_fatal(decode_fatal(frame));
        case Bstat::msg_kind: return encode_bstat(decode_bstat(frame));
        case Pstat::msg_kind: return encode_pstat(decode_pstat(frame));
        case Stat::msg_kind: return encode_stat(decode_stat(frame));
        case Hmem::msg_kind: return encode_hmem(decode_hmem(frame));
        case Kmem::msg_kind: return encode_kmem(decode_kmem(frame));
        case Bidle::msg_kind: return encode_bidle(decode_bidle(frame));
        case VramReport::msg_kind: return encode_vram_report(decode_vram_report(frame));
        case Vlent::msg_kind: return encode_vlent(decode_vlent(frame));
        case Vreclaimed::msg_kind: return encode_vreclaimed(decode_vreclaimed(frame));
        case Session::msg_kind: return encode_session(decode_session(frame));
        case Swait::msg_kind: return encode_swait(decode_swait(frame));
        case Saved::msg_kind: return encode_saved(decode_saved(frame));
        case Restored::msg_kind: return encode_restored(decode_restored(frame));
        case Serr::msg_kind: return encode_serr(decode_serr(frame));
        default: throw wire_error("frame: unknown kind " + std::to_string(kind));
    }
}

}   // namespace saguaro::wire::test
