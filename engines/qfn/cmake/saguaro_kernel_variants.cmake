# engines/qfn/cmake/saguaro_kernel_variants.cmake - saguaro_kernel_variants(): one source compiled once per variant.
#
# BLD-4 (SPEC S-18, D-039, ARCH 13.1, PLAN-migration P1 item 10): per-model kernel instantiation never #includes a
# source file.  A kernel source compiled once per model shape - <name>.cu is the Flash-Next copy, the Qwen4 copy the
# same source under SAGUARO_KGEO_QWEN4=1 (core/kernel_geo.hpp's SAGUARO_KGEO_NS) - used to be a wrapper file
# (#define + #include): the compiler's depfile did not carry the included source, so an update rebuilt the base and
# linked the stale copy (27e2a3f0a2's OBJECT_DEPENDS glob was the patch, and that glob goes with the wrappers).  Here
# each variant is an OBJECT library of its own compiling the SAME source path under the variant's definitions, so
# the depfile is complete by construction and no wrapper file exists.  The CPU-lane rows (the pool's
# src/kernels/cpu/iq2v_rows.cpp / iq3v_rows.cpp, #1235's MSVC split) are served the same way.
#
#   saguaro_kernel_variants(TARGET <target>
#       SOURCES <src>...
#       VARIANT <name> [DEFINES <define>...] [OPTIONS <option>...]
#       [VARIANT <name> ...]
#       [COPY_SOURCES])
#
# ARCH 13.1's sketch (`VARIANTS generic "" qwen4 "SAGUARO_KGEO_QWEN4=1"`) needs the empty defines pair to survive
# cmake_parse_arguments, which drops empty-string arguments and flattens a ";"-carrying argument into the list -
# neither survives, and a variant's defines/options ARE lists.  So the parser is hand-rolled over ARGN (which keeps
# every argument as passed) and the generic variant needs no entry: the target's own compile of each source - the
# source stays in the target's source list, its object is the target's - IS the generic variant.  A VARIANT block
# with no DEFINES is that empty pair: it makes nothing.
#
# Every VARIANT block with definitions gets an OBJECT library <target>_<name>_<stem> (names are
# CMake-identifier-safe) whose objects join the target with target_sources($<TARGET_OBJECTS:...>), so the target's
# archive carries them beside its own.  (GNU ar takes the two same-named members - the base's and the variant's -
# in one archive; the linker reads members by their index.)
#
# The variant's compile replicates the target's flags exactly - read once, at the call:
#   - the target's COMPILE_DEFINITIONS and COMPILE_OPTIONS, and their per-configuration forms
#     (COMPILE_DEFINITIONS_<CONFIG> / COMPILE_OPTIONS_<CONFIG>, re-applied under $<CONFIG:...>);
#   - the target's INCLUDE_DIRECTORIES;
#   - the target's LINK_LIBRARIES, for the linked targets' interface include directories and definitions
#     ($<TARGET_OBJECTS:...> entries and bare -l/-Wl linker flags are not usage requirements and stay out);
#   - POSITION_INDEPENDENT_CODE, CUDA_ARCHITECTURES and CUDA_SEPARABLE_COMPILATION, when the target sets them;
#   - the directory's own properties, which every target in the directory inherits already;
# plus the variant's own: its DEFINES (one -D each) and its OPTIONS.
#
# Per-source-file properties of the source itself (LANGUAGE, INCLUDE_DIRECTORIES, COMPILE_OPTIONS,
# COMPILE_DEFINITIONS) are NOT copied - they belong to the file, not to a target, so the variant's compile of
# the same path gets them on its own, exactly as the target's compile does: a base .cu whose --use_fast_math is
# named for the file reaches its qwen4 variant too (the native_ple_postops pair in engines/qfn's CMakeLists.txt),
# and the HIP gfx906 block's LANGUAGE HIP over every .cu reaches the variant objects the same way.
#
# COPY_SOURCES is for the one case where that is wrong: a source whose per-file properties name one compile's
# ISA (/arch:AVX2 on the CPU-lane rows' bases, the MAYA_IQV_SPLIT pair in the pool's CMakeLists.txt) that another
# compile must not see.  A source file property has no per-target scope, and CMake puts them after the target's
# options on the command line, so the rows' AVX-512 variant (/arch:AVX512) would lose to the base's /arch:AVX2
# under cl.  With COPY_SOURCES each variant compiles a copy of the source generated into the build tree
# (add_custom_command with the source as its full DEPENDS - BLD-1's shape), which carries no per-file
# properties; the variant's definitions and options then say everything about the compile.  The copy's quote
# includes resolve against the target's include directories (copied like every other flag), so a copied source
# must not quote-include a file beside itself - the rows' PART 2 compiles skip their .inc includes exactly so.
#
# Call the function AFTER the target's compile flags are final: the flags are read once, at the call, and a later
# target_compile_definitions / target_compile_options / target_include_directories on the target does not reach
# the variant objects (every flag block of the targets below precedes their calls).
#
# No GPU, no compiler at configure time: it reads the targets and writes CMake.

function(saguaro_kernel_variants)
  set(_kv_target "")
  set(_kv_sources)
  set(_kv_names)            # the VARIANT names, in call order
  set(_kv_key "")           # TARGET | SOURCES | VARIANT
  set(_kv_sub "")           # inside a VARIANT block: DEFINES | OPTIONS
  set(_kv_pending_name OFF) # the argument after VARIANT is the name, not yet read
  set(_kv_copy OFF)
  foreach(_kv_arg IN LISTS ARGN)
    if(_kv_arg STREQUAL "TARGET")
      set(_kv_key "TARGET")
      set(_kv_sub "")
    elseif(_kv_arg STREQUAL "SOURCES")
      set(_kv_key "SOURCES")
      set(_kv_sub "")
    elseif(_kv_arg STREQUAL "VARIANT")
      set(_kv_key "VARIANT")
      set(_kv_sub "")
      set(_kv_pending_name ON)
    elseif(_kv_arg STREQUAL "COPY_SOURCES")
      set(_kv_key "")
      set(_kv_sub "")
      set(_kv_copy ON)
    elseif(_kv_key STREQUAL "VARIANT")
      if(_kv_pending_name)
        set(_kv_pending_name OFF)
        if(_kv_arg MATCHES "^[A-Za-z_][A-Za-z0-9_]*$")
          set(_kv_name "${_kv_arg}")
          list(APPEND _kv_names "${_kv_name}")
          set(_kv_sub "DEFINES")
        else()
          message(FATAL_ERROR "saguaro_kernel_variants: variant name '${_kv_arg}' is not identifier-safe "
                              "(it goes into the object library's target name)")
        endif()
      elseif(_kv_arg STREQUAL "DEFINES")
        set(_kv_sub "DEFINES")
      elseif(_kv_arg STREQUAL "OPTIONS")
        set(_kv_sub "OPTIONS")
      else()
        if(_kv_sub STREQUAL "OPTIONS")
          list(APPEND _kv_opts_${_kv_name} "${_kv_arg}")
        else()
          list(APPEND _kv_defs_${_kv_name} "${_kv_arg}")
        endif()
      endif()
    elseif(_kv_key STREQUAL "TARGET")
      if(NOT _kv_target)
        set(_kv_target "${_kv_arg}")
      else()
        message(FATAL_ERROR "saguaro_kernel_variants: TARGET takes one argument")
      endif()
    elseif(_kv_key STREQUAL "SOURCES")
      list(APPEND _kv_sources "${_kv_arg}")
    else()
      message(FATAL_ERROR "saguaro_kernel_variants: unexpected argument '${_kv_arg}'")
    endif()
  endforeach()

  if(NOT _kv_target)
    message(FATAL_ERROR "saguaro_kernel_variants: TARGET is required")
  endif()
  if(NOT TARGET ${_kv_target})
    message(FATAL_ERROR "saguaro_kernel_variants: ${_kv_target} is not a target")
  endif()
  if(NOT _kv_sources)
    message(FATAL_ERROR "saguaro_kernel_variants: SOURCES is required")
  endif()
  if(NOT _kv_names)
    message(FATAL_ERROR "saguaro_kernel_variants: at least one VARIANT is required")
  endif()

  foreach(_kv_src IN LISTS _kv_sources)
    get_filename_component(_kv_stem "${_kv_src}" NAME_WE)
    get_filename_component(_kv_ext "${_kv_src}" EXT)
    if(IS_ABSOLUTE "${_kv_src}")
      set(_kv_src_abs "${_kv_src}")
    else()
      set(_kv_src_abs "${CMAKE_CURRENT_SOURCE_DIR}/${_kv_src}")
    endif()

    foreach(_kv_name IN LISTS _kv_names)
      set(_kv_defs ${_kv_defs_${_kv_name}})
      set(_kv_vopts ${_kv_opts_${_kv_name}})
      if(NOT _kv_defs)
        continue()   # (the empty pair: the target's own compile of the source is that variant)
      endif()

      set(_kv_obj ${_kv_target}_${_kv_name}_${_kv_stem})
      if(TARGET ${_kv_obj})
        message(FATAL_ERROR "saguaro_kernel_variants: ${_kv_obj} already exists - a variant name or source stem "
                            "collides; names go into the object library's target name")
      endif()

      set(_kv_compiled "${_kv_src}")
      if(_kv_copy)
        set(_kv_dir ${CMAKE_CURRENT_BINARY_DIR}/saguaro_kernel_variants/${_kv_target}/${_kv_name})
        set(_kv_csrc ${_kv_dir}/${_kv_stem}${_kv_ext})
        add_custom_command(OUTPUT "${_kv_csrc}"
          COMMAND ${CMAKE_COMMAND} -E make_directory "${_kv_dir}"
          COMMAND ${CMAKE_COMMAND} -E copy_if_different "${_kv_src_abs}" "${_kv_csrc}"
          DEPENDS "${_kv_src_abs}"
          COMMENT "Copying ${_kv_src} for the ${_kv_target} ${_kv_name} variant")
        set(_kv_compiled "${_kv_csrc}")
      endif()

      add_library(${_kv_obj} OBJECT "${_kv_compiled}")

      # ---- the target's flags, replicated (read once, here) ----
      get_target_property(_kv_tdefs ${_kv_target} COMPILE_DEFINITIONS)
      if(_kv_tdefs)
        target_compile_definitions(${_kv_obj} PRIVATE ${_kv_tdefs})
      endif()
      get_target_property(_kv_topts ${_kv_target} COMPILE_OPTIONS)
      if(_kv_topts)
        target_compile_options(${_kv_obj} PRIVATE ${_kv_topts})
      endif()
      # (the four standard configurations: a custom CMAKE_BUILD_TYPE's COMPILE_DEFINITIONS_<CONFIG> /
      #  COMPILE_OPTIONS_<CONFIG> would not reach the variant objects - no custom configuration is used in
      #  this tree today)
      foreach(_kv_cfg Release Debug RelWithDebInfo MinSizeRel)
        get_target_property(_kv_tdefs ${_kv_target} COMPILE_DEFINITIONS_${_kv_cfg})
        if(_kv_tdefs)
          target_compile_definitions(${_kv_obj} PRIVATE "$<$<CONFIG:${_kv_cfg}>:${_kv_tdefs}>")
        endif()
        get_target_property(_kv_topts ${_kv_target} COMPILE_OPTIONS_${_kv_cfg})
        if(_kv_topts)
          target_compile_options(${_kv_obj} PRIVATE "$<$<CONFIG:${_kv_cfg}>:${_kv_topts}>")
        endif()
      endforeach()
      get_target_property(_kv_tincs ${_kv_target} INCLUDE_DIRECTORIES)
      if(_kv_tincs)
        target_include_directories(${_kv_obj} PRIVATE ${_kv_tincs})
      endif()
      get_target_property(_kv_tlibs ${_kv_target} LINK_LIBRARIES)
      if(_kv_tlibs)
        set(_kv_link)
        foreach(_kv_lib IN LISTS _kv_tlibs)
          if(_kv_lib MATCHES "^-" OR _kv_lib MATCHES "^\\$<TARGET_OBJECTS:")
            continue()
          endif()
          list(APPEND _kv_link "${_kv_lib}")
        endforeach()
        if(_kv_link)
          target_link_libraries(${_kv_obj} PRIVATE ${_kv_link})
        endif()
      endif()
      foreach(_kv_prop POSITION_INDEPENDENT_CODE CUDA_ARCHITECTURES CUDA_SEPARABLE_COMPILATION)
        get_target_property(_kv_val ${_kv_target} ${_kv_prop})
        if(_kv_val)
          set_target_properties(${_kv_obj} PROPERTIES ${_kv_prop} "${_kv_val}")
        endif()
      endforeach()

      # ---- the variant's own ----
      target_compile_definitions(${_kv_obj} PRIVATE ${_kv_defs})
      if(_kv_vopts)
        target_compile_options(${_kv_obj} PRIVATE ${_kv_vopts})
      endif()
      target_sources(${_kv_target} PRIVATE $<TARGET_OBJECTS:${_kv_obj}>)
    endforeach()
  endforeach()
endfunction()
