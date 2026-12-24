// src/exec/stage_serve.cpp - P4 item 1's seventeenth unit (PLAN-p4-unit-17; the map's M12 leaf, R16): the stage
// serve threads (StageServe / StagePools, with the spin_pause only they call) moved out of generate.cpp's
// anonymous namespace into include/saguaro_qfn/exec/stage_serve.hpp.  The types are templates over generate.cpp's
// file-local Drive (the map's R14/R15 stay - qwen4-ep-build's territory), so every definition rides the header -
// instantiated in generate.cpp, where Drive is complete - and this TU is the unit's compilation seat: the
// strata_exec source (engines/qfn/CMakeLists.txt's GPU gate, the strata_mem shape) and the Metal build's seat
// (metal/CMakeLists.txt's strata executable, under metal_compat like the other shared host sources).  No env reads
// moved with the region (the map's "Env: none"), so config/env_reads_allow.txt is untouched.
#include "saguaro_qfn/exec/stage_serve.hpp"
