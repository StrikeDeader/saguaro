// models/nemochonk/tests/ep_merge_device_test.cpp - expert parallel's merge on a card (int-nc-14 review H1): the
// owner's slot takes the far card's row only where the owner's table has no expert AND the far table has it; a pick
// neither card holds (a miss the CPU lane ran into the slot) keeps the lane's row.  The model's CPU twin merges the
// same way; this is the card's check (label nemochonk-device).
#include "nemochonk/model/nc_dev.hpp"
#include "nemochonk/model/nc_ops.hpp"

#include <cstdint>
#include <cstdio>
#include <vector>

namespace dev = nemochonk::model::dev;
namespace ops = nemochonk::model::ops;

int main() {
    const int lat = 8, items = 4;
    // ids 0..3: expert 0 the owner's, 1 the far card's, 2 nobody's (the lane's), 3 the far card's
    const std::vector<int32_t> ids = {0, 1, 2, 3};
    dev::Buf row(64);   // any card address: the tables are read for null only
    const uint8_t* r = row.as<const uint8_t>();
    const std::vector<const uint8_t*> up = {r, nullptr, nullptr, nullptr}, far_tab = {nullptr, r, nullptr, r};
    std::vector<float> slots(items * lat), far_slots(items * lat);
    for (int i = 0; i < items * lat; ++i) slots[i] = (float) i, far_slots[i] = 1000.0f + (float) i;
    dev::Buf d_slots(slots.size() * 4), d_far(far_slots.size() * 4), d_ids(ids.size() * 4), d_up(up.size() * sizeof(void*)),
        d_fu(far_tab.size() * sizeof(void*));
    dev::h2d(d_slots.get(), slots.data(), slots.size() * 4);
    dev::h2d(d_far.get(), far_slots.data(), far_slots.size() * 4);
    dev::h2d(d_ids.get(), ids.data(), ids.size() * 4);
    dev::h2d(d_up.get(), up.data(), up.size() * sizeof(void*));
    dev::h2d(d_fu.get(), far_tab.data(), far_tab.size() * sizeof(void*));
    ops::ep_merge(d_slots.as<float>(), d_far.as<const float>(), d_ids.as<const int32_t>(),
                  d_up.as<const uint8_t* const>(), d_fu.as<const uint8_t* const>(), items, lat);
    dev::sync();
    std::vector<float> got(slots.size());
    dev::d2h(got.data(), d_slots.get(), got.size() * 4);
    int fail = 0;
    for (int i = 0; i < items; ++i)
        for (int c = 0; c < lat; ++c) {
            const bool take = i == 1 || i == 3;
            const float want = take ? far_slots[i * lat + c] : slots[i * lat + c];
            if (got[i * lat + c] != want) {
                if (fail < 8) std::printf("FAIL: item %d col %d: %g, want %g\n", i, c, got[i * lat + c], want);
                ++fail;
            }
        }
    std::printf("nemochonk_ep_merge_device_test: %d of %d values wrong\n", fail, items * lat);
    return fail ? 1 : 0;
}
