// include/saguaro/platform/hosted_note.hpp - an engine built into the model host: what it would print as protocol lines
// goes to stderr, because stdout is the host's wire. The engine's file maps protocol_printf here after its includes.
#pragma once

#include <cstdarg>
#include <cstdio>

namespace maya::platform {

#if defined(__GNUC__)
__attribute__((format(printf, 1, 2)))
#endif
inline void hosted_note(const char* fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    std::vfprintf(stderr, fmt, ap);
    va_end(ap);
}

}  // namespace maya::platform
