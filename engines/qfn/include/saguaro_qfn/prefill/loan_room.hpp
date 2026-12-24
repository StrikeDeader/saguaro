// include/saguaro_qfn/prefill/loan_room.hpp - whether the prompt path may write its buffers now.
//
// In serve its buffers lie over the last slots of a card's expert cache.  Those slots are its own only between a lend
// (their experts marked not resident) and the refill that puts experts back; a pass at any other time overwrites experts
// in use, and every conversation reads the damage.  Pure: the loans themselves are generate.cpp's.
#pragma once

#include <atomic>
#include <string>

namespace strata::prefill {

class LoanRoom {
public:
    void lent() { open_.store(true, std::memory_order_release); }
    void returned() { open_.store(false, std::memory_order_release); }
    /// `borrowed`: the buffers lie in another owner's memory; buffers of its own are always free to use.
    bool may_run(bool borrowed, int device, std::string& err) const {
        if (!borrowed || open_.load(std::memory_order_acquire)) return true;
        err = "prefill: no loan: a prompt pass on GPU " + std::to_string(device) +
              " without room lent by its expert cache (its buffers would overwrite experts in use)";
        return false;
    }

private:
    std::atomic<bool> open_{true};   // (a run outside serve owns the region for its one prompt)
};

}  // namespace strata::prefill
