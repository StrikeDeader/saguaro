# cmake/glm_kernel_merge.cmake - the P7 GLM kernels merge (A9 2.1): ONE compile-time list of the
# GLM-side kernel sources the merge takes OFF the maya_kernels build, because the shared kernel set
# already carries every op they duplicate (the qwen4exp-era per-model copies: DESIGN-p7-glm-kernels
# §3.4's dead closure, re-verified caller-by-caller on this tree).  GLM points at the shared kernels
# by these files leaving the build; nothing in the live tree calls them (header-include + function-name
# greps across src/ tests/ tools/ serve/, re-run on int-14s for the merge's part 2: the survivors are
# their own parity harnesses and the six inert --native-* CLI flags in src/program/generate.cpp -
# --native-bf16, --native-bf16-extra, --native-moe-combine, --native-flash-attn-short, --native-rope,
# --native-router - parsed at :6039-6049 and never consumed; the deletion pass removes all six).
#
# This is the one place the G3 flips: a file whose removal regresses a measured G3 arm past the bar
# (R5: "a slower file stays in models/glm") comes back by deleting its entry here - no env knob, no
# source edit, one list.  The files stay on disk until the card batch confirms the merge, so the
# flip is a one-line revert, not a resurrection.
#
# NOT in the list, and why:
#   exl3_legacy.cu - DESIGN §3.4 called it dead; it is NOT: exl3.cu's use_legacy() dispatches to
#     maya::kernels::exl3::legacy (mv / moe_gate_up / moe_down / win_experts) on every NVIDIA GPU
#     below sm_80 (exl3.cu:44-59, :2985-3010), i.e. on T4 (sm_75) - a G3 gate host - where v1.1.8's
#     kernels are the FASTER decode path.  It is the "kept where it may be faster" case (the plan's
#     own rule); it stays in the build and in the G3's per-file fallback set.
#   glm_* / glmd_* - family-owned (glm5-next arithmetic / Ling's lineage), DESIGN §3.1/§3.5; the
#     glm_prompt_attn + glm_prompt_experts registry variants (src/prefill/moe_mmq.cu,
#     moe_fused_rdna4.cu) stay until the card G3 decides (DESIGN §3.2).
#
# Each entry is a base name; the source is src/kernels/cuda/<name>.cu and the gated parity harness
# (when it exists) is <name>_parity - the eight harnesses that exist only for these files.
set(MAYA_GLM_MERGE_EXCLUDED_KERNELS
  bf16_gemv          # dead: only callers were native_bf16.cu + shared_expert.cu (both excluded)
  dequant_s2         # dead: no caller (s2_expert_grouped.cu does not call it - verified)
  native_bf16        # dead: survives only the inert --native-bf16 / --native-bf16-extra flags
  native_flash_attn  # dead: survives only the inert --native-flash-attn-short flag
  native_moe         # dead: survives only the inert --native-moe-combine flag
  native_rope        # dead: survives only the inert --native-rope flag
  native_router      # dead: survives only the inert --native-router flag
  rope               # dead: only rope_parity.cpp called it (GLM's RoPE is inline in the family files)
  s2_gemv            # dead: only s2_gemv_parity.cpp + the other excluded s2_gemv_* files
  s2_gemv_fast       # dead: only s_gemv_parity.cpp referenced it
  s2_gemv_q8         # dead: only its consumer shared_expert.cu (excluded) + s2_gemv_q8_parity.cpp
  s2_gemv_quads      # dead: only s2_gemv_q8.cu + s_gemv_parity.cpp (both excluded)
  s_gemv             # dead: its only consumers (s2_gemv_fast/quads, shared_expert) are excluded
  shared_expert      # dead: no production caller (the moe_combine hits in ds4/ik2/ling/prefill are
                     #        each engine's own local function with a different signature)
  verify_kernels     # dead: GDN verify windows - GLM-5.3-Flash uses KDA, not GDN; the qfn_fit.py
                     #        reference is to engines/qfn's own verify_kernels.cu
  )

# The parity harnesses that exist only for the excluded kernels (DESIGN §3.4's eight).  Gated off
# with the kernels: they link maya_kernels, and a harness for an unbuilt kernel cannot link.
set(MAYA_GLM_MERGE_EXCLUDED_PARITY
  bf16_gemv_parity
  dequant_s2_parity
  rope_parity
  s2_gemv_parity
  s2_gemv_q8_parity
  s_gemv_parity
  s_gemv_q8k_parity
  shared_expert_parity
  )