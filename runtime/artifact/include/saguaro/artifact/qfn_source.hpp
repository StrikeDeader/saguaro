// runtime/artifact/include/saguaro/artifact/qfn_source.hpp - QfnSource: artifact::Source over the QFN pack
// folder, the directory `strata generate --pack DIR` reads today (PLAN-migration P8 item 3;
// ref/ARCH-saguaro.md section 11's QfnSource).
//
// The QFN pack folder is `index.txt` (one row per dense tensor: name, file, kind, src_off, src_bytes,
// dst_off, dst_bytes, ne0, ne1, and the canonical-form fields) beside the files it names - dense.bin,
// embd.bin, experts.bin, extra.bin.  The engine's reader of it is strata::core::WeightTable
// (engines/qfn/src/core/weights.cpp), which uploads each tensor into a device arena, converting some planes
// on the way.  QfnSource reads the SAME folder the SAME way - the same index.txt rows, the same files, the
// same src_off/src_bytes, the same file-id-to-name mapping - and hands back the pack's own bytes, unconverted
// (what the bytes mean is the engine's business, not this interface's).
//
// It is a thin reader of that documented format, not a rewrite of WeightTable: the engine's loader is left
// exactly as it is (P8 item 3 switches no engine), and it cannot be called from here - WeightTable::load
// uploads to a device arena, which a CPU leaf has neither nor should.  The agreement between the two is not
// taken on faith: qfn_source_test.cpp compiles the engine's weights.cpp against the gpu::fake shim, loads a
// tiny fixture pack with the engine's own WeightTable, and proves QfnSource lists the same tensors and reads
// the same bytes.  Until that parity holds for a folder shape, the shape is not served.
#pragma once

#include "saguaro/artifact/source.hpp"

#include <filesystem>
#include <memory>
#include <string>

namespace saguaro::artifact {

class QfnSource : public Source {
public:
    ~QfnSource() override;

    /// Open the QFN pack folder `pack_dir`: it must contain an index.txt the engine's loader can read.  Null
    /// and `err` when the folder is missing the index, the index has no header or no rows, or a row does not
    /// parse - the same refusals the engine's WeightTable makes (a malformed row is a wrong byte offset
    /// waiting to happen, and a wrong offset decodes to a plausible weight).
    static std::unique_ptr<QfnSource> create(const std::filesystem::path& pack_dir, std::string& err);

    const char* kind() const override { return "qfn-pack"; }
    std::vector<TensorRef> tensors() const override;
    const TensorRef* find(std::string_view name) const override;
    bool read(const TensorRef& t, uint64_t at, void* buf, size_t n) override;
    bool read(std::string_view name, uint64_t at, void* buf, size_t n) override;
    bool map(const TensorRef& t, MappedView& out) override;
    bool identity(uint64_t& out, std::string& err) const override;
    const std::string& error() const override { return err_; }

private:
    QfnSource() = default;
    struct Impl;
    std::unique_ptr<Impl> impl_;
    mutable std::string err_;
};

}  // namespace saguaro::artifact