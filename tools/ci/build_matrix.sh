#!/bin/bash
# tools/ci/build_matrix.sh - D-014's two-toolchain build matrix, compile-only: the CUDA engines configured and
# built with both supported CUDA toolkits - the 12.x one for the pre-Turing tier (sm_60/61, and sm_70 with them:
# CUDA 13 dropped sm_70 and older, saguaro.py's nvcc_range / cuda_arch_refusal), the 13.x one for sm_75 and
# newer.  Nothing here runs on a GPU: no ctest, no engine, no nvidia-smi - this is the compile half of D-014's
# "both in CI"; the card runs (12.x on the P40, 13.x on the T4) stay the manager's.
#
#   build_matrix.sh [--tree DIR] [--out DIR] [--only old|new] [--dry] [--jobs N]
#                   [--old-nvcc PATH] [--new-nvcc PATH] [--archs-old LIST] [--archs-new LIST]
#                   [--llama-dir DIR] [--host-compiler CC] [--no-qfn]
#
# Each leg: a real cmake configure of TREE (MAYA_ENABLE_CUDA=ON, saguaro-qfn's ExternalProject when a llama.cpp
# checkout is there), then a build of every engine target the arch list can produce.  --dry keeps the configure
# real and makes the build a `cmake --build -- -n` dry run - nothing compiles.
#
# Toolkits are probed as the setup probes (saguaro.py's nvcc_candidates): PATH, $CUDA_PATH, /usr/local/cuda*,
# /opt/cuda*; the newest 12.x found is the old leg's nvcc, the newest 13.x the new leg's.  A leg whose toolkit
# is not installed is skipped with a warning (D-014's CI box has both); --only naming a missing toolkit fails.
#
#   --archs-old  60;61;70             the 12.x tier: Pascal (the P40's 61, the experimental 60) + Volta (V100's 70)
#   --archs-new  75;80;86;89;90;120   T4, A100, RTX 30, RTX 40, H100, RTX 50 - the 13.x tier
#
# Every CUDA target embeds PTX for its newest arch (the CMakeLists' "<max>-virtual" append, D-014's unknown-card
# path), so a card newer than the list JIT-compiles that PTX instead of failing with no image for it.
#
# A llama.cpp checkout (--llama-dir, else TREE/third_party/llama.cpp) feeds both ggml dirs: without it the leg
# configures with -DMAYA_NATIVE_EXPERTS=OFF, and saguaro-qfn is left out of a real build (its sub-build cannot
# configure without ggml) though kept in a --dry one (nothing there runs).
#
# Exit: 0 every leg that could run built; 3 a leg failed (check.sh's number); 64 usage.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
TREE=$(cd "$HERE/../.." && pwd)
OUT="" ONLY="" DRY=0 JOBS="" OLD_NVCC="" NEW_NVCC="" HC="" LLAMA="" NO_QFN=0
ARCHS_OLD="60;61;70"
ARCHS_NEW="75;80;86;89;90;120"
while [ $# -gt 0 ]; do
  case "$1" in
    --tree)          TREE=${2:?--tree takes a folder}; shift 2;;
    --out)           OUT=${2:?--out takes a folder}; shift 2;;
    --only)          ONLY=${2:?--only takes old or new}; shift 2;;
    --dry)           DRY=1; shift;;
    --jobs)          JOBS=${2:?--jobs takes a number}; shift 2;;
    --old-nvcc)      OLD_NVCC=${2:?--old-nvcc takes the 12.x toolkit's nvcc}; shift 2;;
    --new-nvcc)      NEW_NVCC=${2:?--new-nvcc takes the 13.x toolkit's nvcc}; shift 2;;
    --archs-old)     ARCHS_OLD=${2:?--archs-old takes a ';'-separated list}; shift 2;;
    --archs-new)     ARCHS_NEW=${2:?--archs-new takes a ';'-separated list}; shift 2;;
    --llama-dir)     LLAMA=${2:?--llama-dir takes the llama.cpp checkout}; shift 2;;
    --host-compiler) HC=${2:?--host-compiler takes the compiler nvcc uses}; shift 2;;
    --no-qfn)        NO_QFN=1; shift;;
    -h|--help)       sed -n '2,30p' "$0"; exit 0;;
    *) echo "build_matrix.sh: unknown option $1" >&2; exit 64;;
  esac
done
case "$ONLY" in ""|old|new) ;; *) echo "build_matrix.sh: --only takes old or new" >&2; exit 64;; esac
TREE=$(cd "$TREE" && pwd) || { echo "build_matrix.sh: no such tree: $TREE" >&2; exit 64; }
OUT=${OUT:-$TREE/scratch/build-matrix}
OUT=$(mkdir -p "$OUT" && cd "$OUT" && pwd) || { echo "build_matrix.sh: cannot use $OUT" >&2; exit 64; }
JOBS=${JOBS:-$(nproc 2>/dev/null || echo 4)}
LLAMA=${LLAMA:-$TREE/third_party/llama.cpp}
say() { echo "[matrix $(date +%H:%M:%S)] $*"; }
nv_ver() { "$1" --version 2>/dev/null | sed -n 's/.*release \([0-9][0-9.]*\).*/\1/p' | head -1; }
max_arch() { printf '%s' "$1" | tr ';' '\n' | sed -n 's/^\([0-9]\+\)[a-z]*\(-\(real\|virtual\)\)\?$/\1/p' | sort -n | tail -1; }
min_arch() { printf '%s' "$1" | tr ';' '\n' | sed -n 's/^\([0-9]\+\)[a-z]*\(-\(real\|virtual\)\)\?$/\1/p' | sort -n | head -1; }

# ---- the toolkits: every nvcc the setup's places hold, the newest 12.x and the newest 13.x of them
# (the canonical path: /usr/local/cuda and /usr/local/cuda-13 are usually links to /usr/local/cuda-13.1, and one
#  toolkit must not count three times)
found=""
OLD_VER=""; OLD_NV=""; NEW_VER=""; NEW_NV=""
cands=()
[ -n "$OLD_NVCC" ] && cands+=("$OLD_NVCC")
[ -n "$NEW_NVCC" ] && cands+=("$NEW_NVCC")
for d in /usr/local/cuda* /opt/cuda*; do
  [ -x "$d/bin/nvcc" ] && cands+=("$d/bin/nvcc")
done
command -v nvcc >/dev/null 2>&1 && cands+=("$(command -v nvcc)")
[ -n "${CUDA_PATH:-}" ] && [ -x "${CUDA_PATH}/bin/nvcc" ] && cands+=("${CUDA_PATH}/bin/nvcc")
seen=""
for nv0 in ${cands[@]+"${cands[@]}"}; do
  nv=$(readlink -f "$nv0" 2>/dev/null || echo "$nv0")
  case " $seen " in *" $nv "*) continue;; esac
  seen="$seen $nv"
  v=$(nv_ver "$nv") || continue
  [ -n "$v" ] || continue
  found="$found$v|$nv"$'\n'
  say "toolkit: $nv (CUDA $v)"
done
OLD_BEST=$(printf '%s' "$found" | awk -F'|' '($1+0) == 12 {print $1, $2}' | sort -V | tail -1)
NEW_BEST=$(printf '%s' "$found" | awk -F'|' '($1+0) >= 13 {print $1, $2}' | sort -V | tail -1)
[ -n "$OLD_BEST" ] && read -r OLD_VER OLD_NV <<<"$OLD_BEST"
[ -n "$NEW_BEST" ] && read -r NEW_VER NEW_NV <<<"$NEW_BEST"
# an explicit toolkit is refused up front when its release cannot build the leg's tier (the setup's own rule,
# saguaro.py's cuda_arch_refusal: CUDA 13 dropped Pascal and Volta mid-configure with "Unsupported gpu architecture")
if [ -n "$OLD_NVCC" ]; then
  ov=$(nv_ver "$OLD_NVCC" | cut -d. -f1)
  if [ -n "$ov" ] && [ "$ov" -ge 13 ]; then
    echo "build_matrix.sh: $OLD_NVCC is CUDA $ov - CUDA 13 dropped Pascal (sm_6x) and Volta (sm_70); the old leg needs a CUDA 12.x toolkit" >&2
    exit 64
  fi
fi
if [ -n "$NEW_NVCC" ]; then
  nvv=$(nv_ver "$NEW_NVCC" | cut -d. -f1)
  if [ -n "$nvv" ] && [ "$nvv" -lt 13 ]; then
    say "warning: $NEW_NVCC is CUDA $(nv_ver "$NEW_NVCC") - the new tier is the 13.x toolkit's (D-014); 12.x below 12.8 cannot build sm_100 and newer, and 12.8's sm_120 builds crashed on long prompts (issues #220, #224)"
  fi
fi
# (the setup's refusal mirrored for this script's own tiers: a CUDA 13 toolkit with an sm_70-or-older list in the
#  new leg fails nvcc's compiler test mid-configure with "Unsupported gpu architecture" - said here instead)
if { [ -z "$ONLY" ] || [ "$ONLY" = new ]; } && [ -n "$NEW_VER" ] && [ "${NEW_VER%%.*}" -ge 13 ]; then
  mn=$(min_arch "$ARCHS_NEW")
  if [ -n "$mn" ] && [ "$mn" -lt 75 ]; then
    echo "build_matrix.sh: the new leg's list starts at sm_$mn and $NEW_NV is CUDA $NEW_VER - CUDA 13 dropped Pascal (sm_6x) and Volta (sm_70); those archs belong to the 12.x toolkit's leg (D-014)" >&2
    exit 64
  fi
fi
if [ -z "$ONLY" ] && [ -z "$OLD_NV" ] && [ -z "$NEW_NV" ]; then
  echo "build_matrix.sh: no CUDA toolkit found (probed PATH, \$CUDA_PATH, /usr/local/cuda*, /opt/cuda*)" >&2
  exit 3
fi

# ---- one leg: configure TREE for this toolkit and tier, then build (or dry-build) the engines it can produce
run_leg() {
  leg=$1 nv=$2 ver=$3 archs=$4
  bd="$OUT/$leg"
  say "[$leg] CUDA $ver, sm list $archs -> $bd"
  local -a targets=(maya maya-ds4 maya-hy4 saguaro-ik2)
  local mx; mx=$(max_arch "$archs")
  [ -n "$mx" ] && [ "$mx" -ge 61 ] && targets+=(saguaro-ling)
  [ -n "$mx" ] && [ "$mx" -ge 70 ] && targets+=(maya-mm3)
  local llama_abs="" qfn=0
  if [ -f "$LLAMA/ggml/CMakeLists.txt" ]; then
    llama_abs=$(cd "$LLAMA" && pwd)
    if [ $NO_QFN = 0 ]; then qfn=1; else say "[$leg] --no-qfn: saguaro-qfn left out"; fi
  else
    say "[$leg] warning: no llama.cpp checkout at $LLAMA - -DMAYA_NATIVE_EXPERTS=OFF$([ $DRY = 1 ] && echo ', saguaro-qfn kept for the configure-only dry run' || echo ', saguaro-qfn left out (a real build needs the checkout: ./saguaro.sh --setup fetches it, or --llama-dir)')"
    [ $DRY = 1 ] && [ $NO_QFN = 0 ] && qfn=1
  fi
  [ $qfn = 1 ] && targets+=(saguaro-qfn)
  local -a conf=(cmake -S "$TREE" -B "$bd" -DCMAKE_BUILD_TYPE=Release
                 -DMAYA_ENABLE_CUDA=ON -DMAYA_BUILD_TESTS=OFF
                 -DCMAKE_CUDA_COMPILER="$nv" "-DCMAKE_CUDA_ARCHITECTURES=$archs")
  command -v ninja >/dev/null 2>&1 && conf+=(-G Ninja)
  [ -n "$HC" ] && conf+=("-DCMAKE_CUDA_HOST_COMPILER=$HC")
  if [ -n "$llama_abs" ]; then
    conf+=("-DMAYA_GGML_DIR=$llama_abs" "-DSAGUARO_QFN_GGML_DIR=$llama_abs")
  else
    conf+=(-DMAYA_NATIVE_EXPERTS=OFF)
  fi
  [ $qfn = 1 ] && conf+=(-DSAGUARO_QFN=ON)
  mkdir -p "$OUT"
  say "[$leg] configuring"
  if ! "${conf[@]}" > "$OUT/$leg-configure.log" 2>&1; then
    say "[$leg] CONFIGURE FAILED ($OUT/$leg-configure.log)"
    grep -E "Error|error" "$OUT/$leg-configure.log" | head -10
    return 1
  fi
  grep -E '^-- (Saguaro|Strata)' "$OUT/$leg-configure.log" | sed 's/^-- //' | while read -r l; do say "[$leg] $l"; done
  # (issue #30 / qfn-dlcm-strip: the Pascal -dlcm=ca flag's scope in this leg's own build tree - the 12.x leg's
  #  is a Pascal configure, so its Maya targets carry the flag and saguaro-qfn carries none of it; the sm_75+
  #  leg's carries it nowhere.  tools/check_qfn_dlcm.py reads the command database `ninja -t commands` writes -
  #  no compile, no GPU.  A SKIP (77: no CUDA in the tree, no ninja) is named, not failed.)
  local dlcm_rc=0
  "${SAGUARO_CI_PYTHON:-python3}" "$TREE/tools/check_qfn_dlcm.py" "$bd" > "$OUT/$leg-dlcm.log" 2>&1 || dlcm_rc=$?
  case $dlcm_rc in
    0) say "[$leg] dlcm scope: $(tail -1 "$OUT/$leg-dlcm.log") ($OUT/$leg-dlcm.log)";;
    77) say "[$leg] dlcm scope: SKIP ($(tail -1 "$OUT/$leg-dlcm.log"))";;
    *) say "[$leg] DLCM SCOPE FAILED ($OUT/$leg-dlcm.log)"; tail -8 "$OUT/$leg-dlcm.log"; return 1;;
  esac
  say "[$leg] $([ $DRY = 1 ] && echo 'dry build (-n)' || echo "building ${targets[*]} (-j $JOBS)")"
  local rc=0
  if [ $DRY = 1 ]; then
    cmake --build "$bd" --target "${targets[@]}" -- -n > "$OUT/$leg-build.log" 2>&1 || rc=$?
  else
    cmake --build "$bd" --target "${targets[@]}" --parallel "$JOBS" > "$OUT/$leg-build.log" 2>&1 || rc=$?
  fi
  if [ $rc != 0 ]; then
    say "[$leg] BUILD FAILED ($OUT/$leg-build.log)"
    grep -E "error|FAILED" "$OUT/$leg-build.log" | head -20
    return 1
  fi
  say "[$leg] done ($OUT/$leg-build.log)"
  return 0
}

rc=0
if [ -z "$ONLY" ] || [ "$ONLY" = old ]; then
  if [ -n "$OLD_NV" ]; then
    run_leg old "$OLD_NV" "$OLD_VER" "$ARCHS_OLD" || rc=3
  elif [ -n "$OLD_NVCC" ]; then
    run_leg old "$OLD_NVCC" "$(nv_ver "$OLD_NVCC")" "$ARCHS_OLD" || rc=3
  else
    say "warning: no CUDA 12.x toolkit found - the old leg (sm_60/61/70) is skipped (D-014's box has both)"
    [ "$ONLY" = old ] && rc=3
  fi
fi
if [ -z "$ONLY" ] || [ "$ONLY" = new ]; then
  if [ -n "$NEW_NV" ]; then
    run_leg new "$NEW_NV" "$NEW_VER" "$ARCHS_NEW" || rc=3
  elif [ -n "$NEW_NVCC" ]; then
    run_leg new "$NEW_NVCC" "$(nv_ver "$NEW_NVCC")" "$ARCHS_NEW" || rc=3
  else
    say "warning: no CUDA 13.x toolkit found - the new leg (sm_75+) is skipped"
    [ "$ONLY" = new ] && rc=3
  fi
fi
if [ $rc = 0 ]; then
  say "matrix done: toolkits$(printf '%s' "$found" | awk -F'|' '{printf " CUDA %s", $1}'); legs: ${ONLY:-old+new}"
else
  say "matrix FAILED (a leg's log names where)"
fi
exit $rc
