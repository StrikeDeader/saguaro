// models/nemochonk/model/nc_split.hpp - the pair split of a stage's projections (decode on both cards of a P2P
// pair): a group of weights over one input, each weight's output rows cut in two - the stage's card computes the
// first part, its pair partner (the card the layer split leaves idle while this stage runs) the rest.  The input
// goes to the partner over P2P, the partner's rows come back packed and are scattered into the outputs.  Ordered
// by events between the two cards' null streams: no host wait.  Column-parallel only (every output row whole on
// one card), so no partial sums and the same per-row arithmetic as one card.  Zero extra bytes: each card holds
// its own rows of its own layers and the partner's rows of the partner's layers.
#pragma once

#include "nemochonk/model/nc_dev.hpp"
#include "nemochonk/model/nc_ops.hpp"

#include <cstdint>
#include <stdexcept>
#include <vector>

namespace nemochonk::model {

class NcSplit {
public:
    NcSplit() = default;
    NcSplit(const NcSplit&) = delete;
    NcSplit& operator=(const NcSplit&) = delete;
    ~NcSplit() {
        dev::event_free(ev_x_);
        dev::event_free(ev_y_);
    }

    // own (on own_dev) and far_m (on far_dev): weight i's two row ranges; in the inputs' width
    void init(int own_dev, int far_dev, std::vector<ops::Mat> own, std::vector<ops::Mat> far_m, int64_t in,
              int64_t max_T) {
        if (own.size() != far_m.size() || own.empty() || own.size() > 8)
            throw std::runtime_error("nemochonk split: 1..8 weights, two parts each");
        own_dev_ = own_dev, far_dev_ = far_dev, own_ = std::move(own), far_ = std::move(far_m), in_ = in, max_T_ = max_T;
        far_rows_ = own_rows_ = 0;
        for (const ops::Mat& m : far_) far_rows_ += m.out;
        for (const ops::Mat& m : own_) own_rows_ += m.out;
        // the staging is shared by every split of a card (grown here, at bind: nothing runs yet; run() reads the current
        // buffers); one role a buffer
        pool(far_dev_, 0, (size_t) (max_T * in) * 4);
        pool(far_dev_, 1, (size_t) (max_T * far_rows_) * 4);
        pool(own_dev_, 2, (size_t) (max_T * far_rows_) * 4);
        pool(own_dev_, 3, (size_t) (max_T * own_rows_) * 4);
        ev_x_ = dev::event_new(own_dev_);
        ev_y_ = dev::event_new(far_dev_);
    }
    bool on() const { return !own_.empty(); }
    const ops::Mat& own(int i) const { return own_[(size_t) i]; }
    int64_t out(int i) const { return own_[(size_t) i].out + far_[(size_t) i].out; }

    // y_i (T rows ldy_i apart; 0: the weight's full width) = x @ W_i^T; x on own_dev, the current card
    void run(const float* x, float* const* y, const int64_t* ldy, int64_t T) {
        if (T > max_T_) throw std::runtime_error("nemochonk split: a step past its planned rows");
        const int n = (int) own_.size();
        float *xf = pool(far_dev_, 0, 0), *stf = pool(far_dev_, 1, 0), *sto = pool(own_dev_, 2, 0), *sow = pool(own_dev_, 3, 0);
        dev::event_record(ev_x_);
        {
            dev::OnDevice on(far_dev_);
            dev::stream_wait_event(ev_x_);
            dev::peer_async(xf, far_dev_, x, own_dev_, (size_t) (T * in_) * 4);
            ops::MatOut fo[8];
            float* st = stf;
            for (int i = 0; i < n; ++i) {
                fo[i] = {&far_[(size_t) i], st, 0};
                st += T * far_[(size_t) i].out;
            }
            ops::matmul_multi(fo, n, xf, T);
            dev::peer_async(sto, own_dev_, stf, far_dev_, (size_t) (T * far_rows_) * 4);
            dev::event_record(ev_y_);
        }
        ops::MatOut oo[8];
        ops::ScatterSeg sg[8], so[8];
        const bool direct = T <= kDirectRows;   // the grouped GEMV writes strided rows itself
        float* st = sow;
        for (int i = 0; i < n; ++i) {
            const int64_t ld = ldy[i] ? ldy[i] : out(i);
            oo[i] = {&own_[(size_t) i], direct ? y[i] : st, direct ? ld : 0};
            so[i] = {y[i], ld, own_[(size_t) i].out};
            sg[i] = {y[i] + own_[(size_t) i].out, ld, far_[(size_t) i].out};
            st += T * own_[(size_t) i].out;
        }
        ops::matmul_multi(oo, n, x, T);
        if (!direct) ops::scatter_segs(sow, so, n, T);
        dev::stream_wait_event(ev_y_);
        ops::scatter_segs(sto, sg, n, T);
    }
    static constexpr int64_t kDirectRows = 8;   // k::mm_q8_multi's rows

    static void release() {
        for (auto& r : pools())
            for (dev::Buf& b : r) b = dev::Buf();
    }

private:
    static dev::Buf (&pools())[16][4] {
        static dev::Buf b[16][4];
        return b;
    }
    static float* pool(int devi, int role, size_t bytes) {
        if (devi < 0 || devi >= 16) throw std::runtime_error("nemochonk split: card index past the pools");
        dev::Buf& p = pools()[devi][role];
        if (p.size() < bytes) {
            dev::OnDevice on(devi);
            p = dev::Buf(bytes);
        }
        return p.as<float>();
    }
    int own_dev_ = -1, far_dev_ = -1;
    std::vector<ops::Mat> own_, far_;
    int64_t in_ = 0, max_T_ = 0, far_rows_ = 0, own_rows_ = 0;
    void* ev_x_ = nullptr;
    void* ev_y_ = nullptr;
};

}  // namespace nemochonk::model
