// src/ling/ling_slot_restore.hpp - the bookkeeping a restore of lent expert slots owes
// (PLAN-ling-prompt-slot-143).  The prompt path writes over the expert slots a layer keeps resident
// (a prefill's borrowed tail, a picture's lent room) and the restore after it reads the experts back
// from their RAM/SSD copy.  A slot counts as an expert again ONLY after its bytes were read: a failed
// read leaves the slot free - the expert a miss the next request reads from its copy again - and the
// caller ends the request with a clear error.  The bookkeeping this replaces entered the slot as
// resident before the read, so a failed drive read left a slot holding the prompt's rows (or the
// picture's) and computed with it: wrong answers, said nowhere.  Pure functions, CPU only, shared by
// ling_model.cu and tests/ling_unit_test.cpp - the pattern src/ds4/ds4_borrow.hpp sets, and the same
// rule DS4's borrow_end already kept (a read that fails leaves the slot to the CPU lane, its table
// entry zeroed: src/ds4/ds4_model.cu's borrow_end_core) and QFN's refusal keeps (a failed read ends
// its request with the error, the engine stays up: engines/qfn's read_backing.hpp read_failure_fatal).
#pragma once

#include <cstddef>
#include <vector>

namespace ling::slot_restore {

// What one layer's restore decided: how many reads failed (0: every slot holds its expert's bytes
// again) and the first failure's slot and expert, for the caller's error.
struct Result {
    int failed = 0;
    int first_sl = -1;
    int first_e = -1;
};

// Restore the slots [from, n_res) of one layer.  owner[sl] names the expert slot sl held before the
// lend (-1: the lend never touched it, or it held none); slot is the layer's expert -> slot map and
// out_owner its slot -> expert map, both updated in place.  read(sl, e): the expert's bytes were read
// (into wherever put finds them) - false when the read failed.  put(sl, e): the bytes read are copied
// into the slot, the caller's copy call.  A read that failed leaves slot[e] = -1 and out_owner[sl] =
// -1 - the slot free, never resident over stale bytes - and the run goes on to every other slot, so
// the layer is decided whole before the caller acts on the result (no layer left half-restored).
template <class Read, class Put>
Result restore(int n_res, int from, const std::vector<int>& owner, std::vector<int>& slot,
               std::vector<int>& out_owner, Read read, Put put) {
    Result r;
    for (int sl = from; sl < n_res; ++sl) {
        const int e = sl < (int) owner.size() ? owner[(size_t) sl] : -1;
        if (e < 0 || e >= (int) slot.size()) continue;
        if (read(sl, e)) {
            put(sl, e);
            slot[(size_t) e] = sl;
            out_owner[(size_t) sl] = e;
        } else {
            slot[(size_t) e] = -1;
            out_owner[(size_t) sl] = -1;
            if (r.failed == 0) {
                r.first_sl = sl;
                r.first_e = e;
            }
            ++r.failed;
        }
    }
    return r;
}

}  // namespace ling::slot_restore