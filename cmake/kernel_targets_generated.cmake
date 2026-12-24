# cmake/kernel_targets_generated.cmake - the build's fat-binary target list (1.4 P6 item 3;
# ARCH 4.1; SPEC CFG-5; D-005: "untested cards must work").
#
# GENERATED - do not edit by hand:  python3 tools/gen_kernel_registry.py   (writes this file;
# --check verifies it).  The list comes from the registry's capability classes: every
# NVIDIA class's compute capabilities (sm_60..current) and the gfx11/12 parts the
# matrix-core kernels are compiled for today (gfx_arch.hpp's WMMA lists), so an untested
# card in a supported class gets the class's kernels.  The variables are available to a
# fat-binary build to name; the default arch list stays the user's (switching it is a build
# change for every host - the report lists it as the build's follow-up).  Outside the list:
# gfx906's wave64 compat build, CDNA, RDNA2 and the CPU/Metal backends.
#
set(SAGUARO_KERNEL_FAT_TARGETS_CUDA "sm_60;sm_61;sm_62;sm_70;sm_72;sm_75;sm_80;sm_86;sm_87;sm_89;sm_90a;sm_100a;sm_103a;sm_120;sm_121")
set(SAGUARO_KERNEL_FAT_TARGETS_HIP "gfx1100;gfx1101;gfx1102;gfx1103;gfx1150;gfx1151;gfx1200;gfx1201")
