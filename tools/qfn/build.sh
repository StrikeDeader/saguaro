#!/bin/bash
# tools/qfn/build.sh <build dir> [options] - a THIN WRAPPER over tools/build.py (U4: one build entry point for
# every backend).  There is one recipe now: the setup's own configure lines through the top-level CMake
# (-DSAGUARO_QFN=ON, engines/qfn its add_subdirectory sub-build since P1.3 - it used to be an ExternalProject -
# with the measured T4 options - the top CMakeLists names them, saguaro.py's compile_engine writes the line).
# This script keeps the old CLI for muscle memory; everything
# it used to set is the setup's default for this hardware now (docs/SETUP.md, "Building without the setup").
# USERS build with ./saguaro.sh --setup.
# Options:
#   --cuda <toolkit folder or its nvcc>   the CUDA toolkit to build with (default: the newest installed toolkit
#                                         that builds for these archs - the setup's probe, which refuses a CUDA 13
#                                         one for Pascal/Volta with the reason and where the 12.x toolkit lives)
#   --arch <list>                         CMAKE_CUDA_ARCHITECTURES (default 75; e.g. 61 for a Tesla P40, 70 for a
#                                         V100 - those need a CUDA 12.x toolkit, refused up front on CUDA 13)
# Output: <dir>/qfn/saguaro-qfn, Qwen3.8-Flash-Next and Qwen4-35B-A3B in one binary (+ libsaguaro_kq.so, libsaguaro_kq_tab.so).  VISION=1 also builds the picture
# reader (<dir>-vision/bin/vision-qfn).  The whole option set is tools/build.py's (--backend hip / metal too).
set -eu
R=$(cd "$(dirname "$0")/../.." && pwd)
B=; CUDA=; ARCH=
while [ $# -gt 0 ]; do
  case "$1" in
    --cuda)  CUDA=${2:?--cuda takes the toolkit folder or its nvcc}; shift 2 ;;
    --cuda=*) CUDA=${1#--cuda=}; shift ;;
    --arch)  ARCH=${2:?--arch takes the CUDA architectures, e.g. 61 or 75}; shift 2 ;;
    --arch=*) ARCH=${1#--arch=}; shift ;;
    -h|--help) echo "usage: tools/qfn/build.sh <build dir> [--cuda <toolkit folder or nvcc>] [--arch <list>]   (VISION=1 also builds the picture reader; the recipe is tools/build.py - one entry point for CUDA / HIP / Pascal / Metal)"; exit 0 ;;
    *) if [ -n "$B" ]; then echo "usage: tools/qfn/build.sh <build dir> [--cuda ...] [--arch ...] (build dir given twice: $B and $1)"; exit 1; fi; B=$1; shift ;;
  esac
done
B=${B:?build dir}
# the python that can run tools/build.py (it imports saguaro.py): the private .venv's, else the system's
PY=
for c in "$R/.venv/bin/python" python3 python; do
  if [ -x "$c" ] 2>/dev/null || command -v "$c" >/dev/null 2>&1; then PY=$c; break; fi
done
[ -n "$PY" ] || { echo "no python3 found (tools/build.py needs Python 3.10+)"; exit 1; }
NVCC=
if [ -n "$CUDA" ]; then
  case "$CUDA" in
    */nvcc*) NVCC=$CUDA ;;                          # (--cuda given the binary itself)
    *) NVCC=$CUDA/bin/nvcc ;;
  esac
fi
exec "$PY" "$R/tools/build.py" "$B" --backend cuda \
  ${NVCC:+--nvcc "$NVCC"} ${ARCH:+--arch "$ARCH"} ${VISION:+--vision} \
  ${QFN_GGML_DIR:+--llama-dir "$QFN_GGML_DIR"}   # (the old script's ggml-checkout override, kept)