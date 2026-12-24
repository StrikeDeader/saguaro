// src/ling/ds4_gguf_cpu.hpp - the header this folder puts in front of src/ds4's for the engine's own files: the CPU
// lane saguaro-ling links is src/hy4/ds4's copy (the iq_cpu_q4x_* rows and iq_cpu_row_hint that src/hy4/hy4_lane.cpp
// calls exist only there, and the flat src/ds4 copy has no lane of them), and hy4_lane.hpp already reads that copy
// through its own folder.  So both engines' includes land on the one header - which is also what keeps
// src/ling/ling_parity.cpp, whose TU reads this file and hy4_lane.hpp's, from seeing src/ds4/ds4_gguf_cpu.hpp's
// maya::ds4::gguf entities a second time.
#pragma once
#include "../hy4/ds4/ds4_gguf_cpu.hpp"
