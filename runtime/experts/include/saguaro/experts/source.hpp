// runtime/experts/include/saguaro/experts/source.hpp - where a mixture-of-experts model's experts come from when they
// are not in a card's memory: the one interface the kernels, the CPU lane and the upload ring read them through
// (docs/design/EXPERTS-ON-HOST.md).  A family gives an ExpertLayout; the tiers behind this are shared.
//
// From QFN's ExpertSource (engines/qfn/include/saguaro_qfn/core/expert_source.hpp), with one change: QFN hands out bare
// pointers that stay valid for "the next one or two layers" (kStageAge), here a Batch holds its experts until it is
// released, so nothing depends on how fast a reader is.
#pragma once

#include "saguaro/experts/reader_fence.hpp"
#include "saguaro/experts/residency.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace saguaro::experts {

/// One tensor's part of an expert: expert e's bytes are [offset + e * stride, + bytes) of file `file`.
struct ExpertPart {
    int file = 0;
    uint64_t offset = 0;
    uint64_t stride = 0;
    uint64_t bytes = 0;
};

/// What a family fills in: the files, and for each layer the parts of one expert (gate, up, down, ...).  In memory an
/// expert is its parts back to back in this order, each part starting at a multiple of `align`.
struct ExpertLayout {
    std::vector<std::string> files;
    int64_t n_expert = 0;
    uint64_t align = 1;
    std::vector<std::vector<ExpertPart>> layers;

    int64_t n_layers() const { return (int64_t) layers.size(); }
    /// Where part `part` starts in the expert's memory.
    uint64_t part_at(int64_t layer, size_t part) const;
    /// One expert's bytes in memory.
    uint64_t blob_bytes(int64_t layer) const { return part_at(layer, layers[(size_t) layer].size()); }
    uint64_t max_blob() const;
    uint64_t total_bytes() const;   ///< every expert of every layer
    bool holds(int64_t layer, int64_t expert) const {
        return layer >= 0 && layer < n_layers() && expert >= 0 && expert < n_expert;
    }
    /// The same model for the residency rules.
    Geometry geometry() const;
    /// False, with the first thing wrong by name: an empty model, a part of a file that is not there, or (given each
    /// file's size) one that runs past its file's end.
    bool check(const std::vector<uint64_t>& file_bytes, std::string& err) const;
};

/// One expert as a Batch hands it out.
struct Blob {
    const uint8_t* p = nullptr;   ///< null while it is still being read
    uint64_t bytes = 0;
    Tier from = Tier::File;       ///< Ram: it was in the RAM store; File: read from the drive or held by its cache
    bool pinned = false;          ///< a card can copy it directly
};

class ExpertSource;

/// The experts of one request.  They stay where they are until release() (or the Batch's end), on whichever thread that
/// happens; a give-way waits for it.  Release it when the last read is over: for a copy to a card, when it has landed.
class Batch {
public:
    Batch() = default;
    ~Batch() { release(); }
    Batch(const Batch&) = delete;
    Batch& operator=(const Batch&) = delete;
    Batch(Batch&& o) noexcept { *this = std::move(o); }
    Batch& operator=(Batch&& o) noexcept;
    void release();

    size_t size() const { return blobs.size(); }
    bool ready(size_t i) const { return blobs[i].p != nullptr; }
    std::vector<Blob> blobs;       ///< one per expert asked for, in the order asked

private:
    friend class TieredSource;
    ExpertSource* src_ = nullptr;
    std::vector<int32_t> slot_;    // the file cache's slot of each blob, -1: from the RAM store
    std::vector<int64_t> key_;
    reader_fence::AsyncHold hold_;  // taken before the first pointer was
};

struct SourceStats {
    uint64_t ram_hits = 0;        // experts served from the RAM store
    uint64_t cache_hits = 0;      // from the file tier's cache
    uint64_t reads = 0;           // read from the drive
    uint64_t read_bytes = 0;
    uint64_t ahead = 0;           // of the reads: asked for by prefetch()
    uint64_t ahead_used = 0;      // and then used
    uint64_t failed = 0;
};

class ExpertSource {
public:
    virtual ~ExpertSource() = default;
    virtual const ExpertLayout& layout() const = 0;

    /// Starts on `n` experts of `layer`.  Those in memory are ready at once, the others are being read.  False with
    /// `err` when it cannot start (an unknown expert, more experts than the cache has room for, stopped).
    virtual bool begin(int64_t layer, const int32_t* experts, int64_t n, Batch& out, std::string& err) = 0;
    /// Waits until at least one more expert of `b` is ready; `landed` gets their places in the batch (nothing left to
    /// wait for: true and empty).  False with `err` when a read failed or the source was stopped.
    virtual bool wait_some(Batch& b, std::vector<int32_t>& landed, std::string& err) = 0;
    /// begin() and wait for all of them.
    bool acquire(int64_t layer, const int32_t* experts, int64_t n, Batch& out, std::string& err);

    /// These experts will probably be asked for soon: read them ahead where there is room.  Never waits, never fails.
    virtual void prefetch(int64_t layer, const int32_t* experts, int64_t n) = 0;
    /// The read path that streams a whole layer: expert (layers[i], experts[i]) into dst[i], neighbours in the file read
    /// together and nothing kept.  Any number of threads.
    virtual bool copy_many(const int32_t* layers, const int32_t* experts, uint8_t* const* dst, size_t n,
                           std::string& err) = 0;

    /// Where the expert is now (Ram or File).
    virtual Tier tier(int64_t layer, int64_t expert) const = 0;

    /// Hands at least `want` bytes of RAM back, the coldest experts first; returns what really went back.
    virtual uint64_t give_way(uint64_t want) = 0;
    virtual uint64_t can_give() const = 0;
    /// Fills up to `room` bytes of what was given back again, the hottest first; returns the bytes taken.
    virtual uint64_t take_back(uint64_t room, std::string& err) = 0;

    /// Ends every wait and read under way (a model stopping); all later calls fail with "stopped".
    virtual void stop() = 0;
    virtual SourceStats stats() const = 0;

private:
    friend class Batch;
    virtual void drop(Batch& b) = 0;
};

}  // namespace saguaro::experts
