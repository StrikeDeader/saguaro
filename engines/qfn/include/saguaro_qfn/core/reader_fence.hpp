// saguaro_qfn/core/reader_fence.hpp - the fence moved to runtime/experts (every engine's give-way waits on it);
// this keeps the engine's name.  A relative path: this header is read by many targets with include paths of their own.
#pragma once

#include "../../../../../runtime/experts/include/saguaro/experts/reader_fence.hpp"

namespace strata::core {
namespace reader_fence = saguaro::experts::reader_fence;
}
