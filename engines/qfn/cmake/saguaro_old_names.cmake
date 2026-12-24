# cmake/saguaro_old_names.cmake - engines/qfn's build options are SAGUARO_* since 1.2.5, with no aliases (Ken: no
# legacy names).  A configure that is still passed one -DSTRATA_X - or a build folder whose cache still holds one -
# fails here with one line per name saying what replaced it, so old scripts and old caches never silently build the
# wrong thing.  Include it first thing, before any option().  (_saguaro_kept below names the STRATA_* cache entries
# that are NOT renamed options and so must be left alone: STRATA_VERSION is a version string the engine prints and
# saved conversations are keyed on; the rest are internal tuning macros deliberately kept with their STRATA_ spelling
# and passed as raw -D compiler flags, never as build options - refusing them here would point at a SAGUARO_ name that
# does not exist.  They still work the way they always did, on the compiler (-DCXXFLAGS / CUDA_CXX_FLAGS), not here.)
set(_saguaro_kept "STRATA_VERSION;STRATA_XOR_BPERMUTE;STRATA_IQ_PARITY_DISPATCH_ONLY;STRATA_W_NO_T16;STRATA_W_LB;STRATA_W_NO_OCC")
get_cmake_property(_saguaro_cache CACHE_VARIABLES)
set(_saguaro_old "")
foreach(_v IN LISTS _saguaro_cache)
  if(_v MATCHES "^STRATA_(.+)$")
    list(FIND _saguaro_kept "${_v}" _saguaro_is_kept)   # (list FIND / MATCHES: no policy, so this works before project() too)
    if(_saguaro_is_kept EQUAL -1)
      list(APPEND _saguaro_old "${_v}")
    endif()
  endif()
endforeach()
if(_saguaro_old)
  list(SORT _saguaro_old)
  set(_saguaro_msg "engines/qfn's build options are named SAGUARO_* since 1.2.5; the old STRATA_ names are gone (no aliases):")
  foreach(_v IN LISTS _saguaro_old)
    if(_v STREQUAL "STRATA_EXPERIMENTAL_SM60")
      string(APPEND _saguaro_msg "\n  ${_v}: the opt-in gate is gone - name the sm_60/61/70 archs in CMAKE_CUDA_ARCHITECTURES and they build; nothing replaces it")
    else()
      string(REGEX REPLACE "^STRATA_" "SAGUARO_" _n "${_v}")
      string(APPEND _saguaro_msg "\n  ${_v}: use ${_n} instead (delete the old entry from this cache and pass -D${_n}=...)")
    endif()
  endforeach()
  message(FATAL_ERROR "${_saguaro_msg}")
endif()
unset(_saguaro_old)
unset(_saguaro_cache)
unset(_saguaro_kept)
unset(_saguaro_is_kept)
