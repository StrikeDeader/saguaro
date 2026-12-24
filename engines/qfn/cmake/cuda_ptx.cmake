# cmake/cuda_ptx.cmake - D-014's unknown-card path, the PTX half: make sure a CUDA architecture list embeds PTX
# (a compute image, no SASS) for its newest architecture, so a card newer than every architecture the list names
# JIT-compiles that PTX at load instead of failing with no kernel image for it.
# (engines/qfn/cmake/cuda_ptx.cmake is this file's copy for that tree's own configures - engines/qfn builds
#  standalone (tools/qfn/build_hip.sh configures it directly), the way cmake/hip_backend.cmake and its engines/qfn
#  copy are kept in step.)
#
#   maya_cuda_embed_ptx(<out var> <list var> [floor <n>] [label <text>])
#
# The list var holds a CMAKE_CUDA_ARCHITECTURES-shaped list (plain numbers, "-real" / "-virtual" suffixes, the
# letter suffixes nvcc knows - 90a, 120a - or the keywords native / all / all-major).  The out var gets the list
# with "<max>-virtual" appended when the newest architecture's PTX is not in it yet:
#   - "<max>-virtual" already listed: the list is returned as it is (a second configure is a no-op);
#   - a plain "<max>" in the list: on the CMake this repo builds with (measured on 3.31.6 with nvcc 13.1) a plain
#     architecture already embeds the PTX beside its SASS - --generate-code=arch=compute_X,code=[compute_X,sm_X] -
#     so nothing is added; a CMake that gives a plain architecture SASS alone is why this file exists at all, and
#     there the caller names the architectures concretely (the setup does), so the entry below carries it;
#   - otherwise (the newest entry is arch-specific - saguaro-ik2's 90 becomes 90a, whose compute_90a PTX no newer
#     card can JIT - or the list is empty of PTX): "<max>-virtual" is appended, CMake turning it into exactly the
#     --generate-code=arch=compute_<max>,code=compute_<max> this asks for.  Where a plain "<max>" also sits in the
#     list nvcc folds the duplicate (the object comes out the same size and time), so the entry is harmless twice.
# "all" / "all-major" expand to the toolkit's own list (CMAKE_CUDA_ARCHITECTURES_ALL / _ALL_MAJOR, which
# enable_language(CUDA) fills) with entries below <floor> left out - the floor a named list is refused at - and
# the virtual entry joins that; "native" is left to the caller's own resolution (it needs the PC's cards).
# <label> names the STATUS line's speaker ("Saguaro", "Strata", "strata-vision"); <floor> defaults to 60, the
# oldest architecture this tree builds for (CMakeLists.txt's own check, engines/qfn's refusal).
function(maya_cuda_embed_ptx _out _list)
  set(_options "")
  set(_one VALUE floor label)
  cmake_parse_arguments(_ptx "${_options}" "${_one}" "" ${ARGN})
  if(NOT _ptx_floor)
    set(_ptx_floor 60)
  endif()
  if(NOT _ptx_label)
    set(_ptx_label "Saguaro")
  endif()
  set(_was "${${_list}}")
  set(_in "${_was}")
  if(_in STREQUAL "all" AND CMAKE_CUDA_ARCHITECTURES_ALL)
    set(_in "${CMAKE_CUDA_ARCHITECTURES_ALL}")
  elseif(_in STREQUAL "all-major" AND CMAKE_CUDA_ARCHITECTURES_ALL_MAJOR)
    set(_in "${CMAKE_CUDA_ARCHITECTURES_ALL_MAJOR}")
  endif()
  set(_max)
  foreach(_a IN LISTS _in)
    string(REGEX REPLACE "-.*$" "" _base "${_a}")       # 120-virtual / 120a are still 120
    string(REGEX REPLACE "[^0-9].*$" "" _num "${_base}")
    if(_num MATCHES "^[0-9]+$" AND (NOT _max OR _num GREATER _max))
      set(_max "${_num}")
    endif()
  endforeach()
  set(_result "${_was}")
  if(_max AND NOT ";${_was};" MATCHES ";${_max}-virtual;")
    if("${_was}" MATCHES "^(all|all-major)$")
      set(_kept)
      foreach(_a IN LISTS _in)
        string(REGEX REPLACE "-.*$" "" _base "${_a}")
        if(_base MATCHES "^[0-9]+[a-z]?$")   # (the saguaro-ling filter's spelling: the letter variants are
          string(REGEX REPLACE "[^0-9].*$" "" _num "${_base}")   #  architectures too - 90a, 120a are kept)
          if(NOT _num LESS _ptx_floor)       # (the floor compares the numeric base, not the string: 100a >= 60)
            list(APPEND _kept "${_a}")
          endif()
        endif()
      endforeach()
      list(APPEND _kept "${_max}-virtual")
      set(_result "${_kept}")
      message(STATUS "${_ptx_label}: CMAKE_CUDA_ARCHITECTURES '${_was}' expanded to this toolkit's list; PTX for sm_${_max} embedded (${_max}-virtual)")
    elseif("${_was}" STREQUAL "native" OR _was STREQUAL "")
      message(STATUS "${_ptx_label}: CMAKE_CUDA_ARCHITECTURES '${_was}' - no architecture number to embed PTX for; left as it is")
    else()
      list(APPEND _result "${_max}-virtual")
      message(STATUS "${_ptx_label}: PTX for sm_${_max} embedded (${_max}-virtual): a card newer than this list JIT-compiles it")
    endif()
  endif()
  set(${_out} "${_result}" PARENT_SCOPE)
endfunction()
