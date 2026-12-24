# The implicit Release default, run as a top-level include (#2312's shape: CMake 4.x with MSVC initializes the build
# type to Debug before project() enables the languages, so a default set after project() never fired).  The top-level
# CMakeLists.txt appends this file to CMAKE_PROJECT_TOP_LEVEL_INCLUDES before project() and removes it after, so it
# runs once: after reading the toolchain, before the languages.  An explicit type (-D or a toolchain's), the
# CMAKE_BUILD_TYPE environment variable and multi-config generators keep their own selection.
get_property(_maya_is_multi_config GLOBAL PROPERTY GENERATOR_IS_MULTI_CONFIG)
if(NOT _maya_is_multi_config AND NOT CMAKE_BUILD_TYPE)
  set(_maya_env_build_type "$ENV{CMAKE_BUILD_TYPE}")
  if(DEFINED CMAKE_BUILD_TYPE OR NOT _maya_env_build_type)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Choose the type of build." FORCE)
    # A normal variable set by a toolchain or an include can shadow the cache.
    set(CMAKE_BUILD_TYPE Release)
  endif()
  unset(_maya_env_build_type)
endif()
unset(_maya_is_multi_config)