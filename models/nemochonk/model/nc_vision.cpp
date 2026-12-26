// models/nemochonk/model/nc_vision.cpp - the seat adapter's encode (host-pictures-141 step 2).
#include "nemochonk/model/nc_vision.hpp"

#include "nemochonk/vision/img1.hpp"

#include <cstdio>
#include <stdexcept>

namespace nemochonk::model {

NcTower::NcTower(const std::string& mmproj_path) {
    mm_ = std::make_unique<nemochonk::vision::Mmproj>(nemochonk::vision::mmproj_open(mmproj_path));
    tower_ = std::make_unique<nemochonk::vision::Tower>(mm_->geo);
    std::string err;
    if (!tower_->load(mm_->weights, err)) throw std::runtime_error(err);
}

uint64_t NcTower::peak_bytes() const { return nemochonk::vision::room_for(mm_->geo, mm_->geo.max_side, mm_->geo.max_side); }

int NcTower::tokens_per_picture() const { return (int) tower_->rows_of(mm_->geo.max_side, mm_->geo.max_side); }

bool NcTower::encode(const std::string& blob, const std::string& out, std::string& err,
                     const std::atomic<bool>* abandon) {
    if (abandon && abandon->load()) {
        err = "nemochonk: the encode was abandoned";
        return false;
    }
    std::vector<nemochonk::vision::Img1Picture> pics;
    try {
        pics = nemochonk::vision::img1_read_file(blob);
    } catch (const std::exception& e) {
        err = std::string("nemochonk: the picture blob is not IMG1 - ") + e.what();
        return false;
    }
    if (pics.empty()) {
        err = "nemochonk: the picture blob carries no pictures";
        return false;
    }
    FILE* f = std::fopen(out.c_str(), "wb");
    if (!f) {
        err = "nemochonk: the embeddings file cannot be opened: " + out;
        return false;
    }
    bool ok = true;
    for (const nemochonk::vision::Img1Picture& p : pics) {
        if (abandon && abandon->load()) {
            err = "nemochonk: the encode was abandoned";
            ok = false;
            break;
        }
        nemochonk::vision::Answer a;
        if (!tower_->encode(p.rgb.data(), p.head.width, p.head.height, a, err, abandon)) {
            ok = false;
            break;
        }
        // one SVE1 record (runtime/sched's sve1_read): the int32 header then the rows, row-major
        constexpr int32_t kSve1Magic = 0x31455653;   // serve/img1.py's SVE1_MAGIC
        const int32_t head[5] = {kSve1Magic, (int32_t)((int64_t) a.nx * a.ny), a.nx, a.ny, a.n_out};
        if (std::fwrite(head, 4, 5, f) != 5 ||
            (a.embd.empty() || std::fwrite(a.embd.data(), 4, a.embd.size(), f) != a.embd.size())) {
            err = "nemochonk: the embeddings file's write failed";
            ok = false;
            break;
        }
    }
    std::fclose(f);
    if (!ok) {
        std::remove(out.c_str());
        return false;
    }
    return true;
}

}  // namespace nemochonk::model
