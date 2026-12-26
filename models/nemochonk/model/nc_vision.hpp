// models/nemochonk/model/nc_vision.hpp - NemoChonk's tower behind the runtime's vision seat
// (host-pictures-141 step 2).
//
// The host's picture step (runtime/sched's HostLoop) encodes a request's IMG1 blob with the family's
// vision::Tower and splices the SVE1 answer's rows into every read.  This is the family's seat
// adapter: the Pixtral tower (vision/pixtral.hpp, read by vision/mmproj.hpp from the published mmproj
// GGUF) behind saguaro::model::vision::Tower, so the host never names a family.
//
// Q9 (ref/DECISIONS-ken-glimmer.md): the mmproj's whole file stays mapped in RAM and the encodes read
// it from there - the weights stream per encode, nothing is resident on a card between pictures.  The
// CPU backend (vision/pixtral.cpp's Tower::encode) is what runs here; the card path (vision/pixtral.cu's
// encode_device over a dev_upload) is the family's follow-up and answers on_gpu() true when it lands.
#pragma once

#include "nemochonk/vision/mmproj.hpp"
#include "nemochonk/vision/pixtral.hpp"

#include "saguaro/model/model.hpp"

#include <atomic>
#include <memory>
#include <string>

namespace nemochonk::model {

/// The family's seat adapter.  The constructor throws naming the mmproj's problem (a missing file, a
/// tensor the reader refuses, a geometry the tower cannot run); a tower that exists reads pictures.
class NcTower : public saguaro::model::vision::Tower {
public:
    explicit NcTower(const std::string& mmproj_path);

    // The activation loan at the tower's maximum input (D-031): the scratch one encode of the largest
    // picture the tower reads takes - vision/pixtral.hpp's room_for, the family's own figure.  Q9: only
    // the activations are a loan; the weights stay in RAM and are not counted.
    uint64_t peak_bytes() const override;

    // The rows the largest picture the tower reads carries: (max_side / factor)^2 - Pixtral's rule, no
    // newline row (unlike the Hy4 / Qwen towers', vision/model_handoff.hpp's note).
    int tokens_per_picture() const override;

    // One encode: the IMG1 blob's pictures in prompt order -> one SVE1 file, one record per picture
    // (the host's sve1_read reads it back).  False + err: the blob is not IMG1 or the tower refused a
    // picture; the partial file is removed.  `abandon` is checked before the file is opened and before
    // every picture (the tower checks it per block): an abandoned encode writes no usable file.
    bool encode(const std::string& blob, const std::string& out, std::string& err,
                const std::atomic<bool>* abandon = nullptr) override;

    // The CPU backend runs the encodes here (the card path is the follow-up).
    bool on_gpu() const override { return false; }

    const nemochonk::vision::Geo& geo() const { return mm_->geo; }

private:
    std::unique_ptr<nemochonk::vision::Mmproj> mm_;   // the mapping, the geometry and the weights view
    std::unique_ptr<nemochonk::vision::Tower> tower_;
};

/// The facts a published mmproj's geometry carries, without reading its weights (the spec's describe()
/// answers with these; the host's handshake reads the caps).  False + err when the file is not a
/// readable mmproj - the caller then reports the vision fact off by name.
inline bool mmproj_facts(const std::string& path, uint64_t& peak, int& tokens, std::string& err) {
    std::unique_ptr<maya::GgufFile> f;
    try {
        f = std::make_unique<maya::GgufFile>(path);
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    nemochonk::vision::Geo geo;
    if (!nemochonk::vision::mmproj_geometry(*f, geo, err)) return false;
    nemochonk::vision::Tower t(geo);   // (the constructor only stores the geometry; rows_of reads it)
    peak = nemochonk::vision::room_for(geo, geo.max_side, geo.max_side);
    tokens = (int) t.rows_of(geo.max_side, geo.max_side);
    return true;
}

}  // namespace nemochonk::model
