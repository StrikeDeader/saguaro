# cmake/mmq_tab_instance.cmake - writes one pointer-table MMQ instance (mmq_tab/mmq-tab-<TYPE>.cu) from
# src/prefill/mmq_tab_instance.cu.in at BUILD time (BLD-1, ARCH 14.1: a generated file comes from a build-time
# command whose DEPENDS name the generator and its inputs - CMakeLists.txt's mmq_tab / mmq_tab_kq loops).  The
# configure_file this replaces ran only at configure time: an edit to the template left the instances - and the
# objects compiled from them - stale until the next configure, the stale-object class of bug.
#   cmake -DIN=<template> -DOUT=<instance> -DCUH=<moe_mmq_tab.cuh path> -DTYPE=<lowercase type> -P <this file>
# The instance is rewritten only when it changes (ONLY_IF_DIFFERENT, build_id.cmake's own pattern), so an
# unchanged template does not recompile the object; the two @_strata_tab_cuh@ / @_strata_tab_T@ placeholders
# are the template's whole substitution set (@ONLY had no other variable to pass).
get_filename_component(_dir "${OUT}" DIRECTORY)
file(MAKE_DIRECTORY "${_dir}")
string(TOUPPER "${TYPE}" _TYPE)
file(READ "${IN}" _content)
string(REPLACE "@_strata_tab_cuh@" "${CUH}" _content "${_content}")
string(REPLACE "@_strata_tab_T@" "${_TYPE}" _content "${_content}")
file(WRITE "${OUT}.tmp" "${_content}")
file(COPY_FILE "${OUT}.tmp" "${OUT}" ONLY_IF_DIFFERENT)
file(REMOVE "${OUT}.tmp")
