#pragma once
// Visual Studio's cl (nvcc's host compiler on Windows) has no GCC builtins; nothing here on any other compiler.
#if defined(_MSC_VER) && !defined(__clang__)
#include <cstring>
#define __builtin_memcpy(d, s, n) memcpy((d), (s), (n))
#define __builtin_trap() __trap()   // device code only
#endif
