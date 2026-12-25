"""tools/test_kernel_registry.py - the kernel registry's pins (PLAN-p6-kernel-registry; ref/PLAN-migration.md
P6 item 3; ARCH 4.1; SPEC CFG-5; D-005).

The plan: "A registry: each kernel variant declares the capabilities it needs (dp4a, fp16 tensor
cores, int8 mma, wmma, bf16, wave size, ...); the engine picks per card from the card's capability
class (tuning/*.toml), never from an exact-cc match.  Today's selection (arch_kernel_map /
nv_defaults / arch_defaults) answered by the registry with the same pick on every card we have
(sm_61, sm_75, gfx1201, gfx1036-not-run, Metal) - a test pins that table."  Plus item 3: "Unknown
capability = the portable kernel + one log line, never an abort."

What is pinned here (the data half; the engine's own kernel_registry_test - built CPU-only - pins
the compiled pick against the engine's lookups):

  * the committed include/saguaro/config/kernel_registry_generated.hpp is what
    tools/gen_kernel_registry.py gives (--check), and its class table equals tuning/qfn.toml's
    class tree exactly - the registry reads the tree, every capability bit one by one (declared,
    never inherited, CFG-5), with the backend the class id's vendor prefix names;
  * the variant table: every `needs` draws from CFG-5's twelve, every op carries its portable
    variant (needs = 0, every backend), exact_class is "" or a real class;
  * the pick table per card class, the plan's five cards: the pick recomputed from the generator's
    data (a second implementation of pick, so the data's answer is pinned independently of the
    compiled one) answers today's selection - and for the defaults half, every row of
    runtime/tuning/qfn.toml records the class the registry classifies its target to, and the
    classes with no row today (rdna2, the apple ones) get none from the registry either;
  * the GLM merge's two prompt ops (glm_prompt_attn / glm_prompt_experts; P7 GLM kernels merge,
    DESIGN-p7-glm-kernels §3.2 / §5 unit 1): the same pick-over-data answers today's GLM
    selection on the gate cards (mangonel sm_75 -> tc attn + dp4a experts, mortar gfx1201 ->
    wmma2 attn + rdna4_fused experts) and on the fallback classes;
  * the fat-binary target list (PLAN item 2: "the build's CUDA/HIP target list comes from the
    registry's capability classes (sm_60..current, gfx11/12), so an untested card in a supported
    class gets the class's kernels"): the header's and cmake/kernel_targets_generated.cmake's
    lists equal the classes' targets, the HIP list equals gfx_arch.hpp's WMMA lists, every target
    classifies back to its class, and an untested card of a supported class (sm_87, gfx1102) is a
    target of its class;
  * the unknown-card fallback: an unclassified card and a class declaring none of an op's needs
    both get the op's portable variant with one single-line log line - never an abort - printed
    once per (op, class) pair (CFG-5's "says so once") through the header's log_fallback_once.

CPU only, no engine, no GPU: python -m unittest tools.test_kernel_registry -v
"""
from __future__ import annotations

import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import gen_kernel_registry as GR  # noqa: E402
import tuning_schema as TS  # noqa: E402

HEADER = ROOT / "include" / "saguaro" / "config" / "kernel_registry_generated.hpp"


def read(rel: Path) -> str:
    return rel.read_text(encoding="utf-8")


def tree_classes() -> dict:
    """tuning/qfn.toml's class tree, id -> class (the schema-checked parse)."""
    return {c["id"]: c for c in TS.load("qfn")["class"]}


def caps_bits(cls: dict) -> int:
    return sum(1 << i for i, cap in enumerate(TS.CAPS) if cls["capabilities"][cap])


CLASS_LINE = re.compile(r'^  "([^"]+)", "([^"]+)", "([^"]*)", (\d+)u, (true|false),$', re.M)
VARIANT_LINE = re.compile(r'^    \{"([^"]+)", "([^"]*)", (\d+)u, "([^"]*)", "([^"]*)", (true|false),$', re.M)


def header_classes(text: str) -> dict:
    """The header's kKernelClasses table: id -> (backend, match, caps, arch_specific)."""
    return {m.group(1): (m.group(2), m.group(3), int(m.group(4)), m.group(5) == "true")
            for m in CLASS_LINE.finditer(text)}


def header_variants(text: str) -> list:
    """The header's kKernelVariants table, in registration order."""
    return [(m.group(1), m.group(2), int(m.group(3)), m.group(4), m.group(5), m.group(6) == "true")
            for m in VARIANT_LINE.finditer(text)]


# ---- a second implementation of pick, over the generator's own data ----
#
# The compiled pick is pinned by the engine's kernel_registry_test; this one pins that the DATA
# answers the plan's table (a drift between the two shows up as a failure here or there).

def py_pick(op: str, quant: str, class_id: str, variants: list, caps_of: dict):
    """ARCH 4.1's pick over the data: the best registered variant whose needs the device's OWN
    class declares, whose backend serves the class and whose exact class is the class itself;
    the op's portable variant when nothing fits (never null, never an abort)."""
    caps = caps_of.get(class_id, 0)
    backend = {"nv.": "cuda", "amd.": "hip", "apple": "metal", "x86.": "cpu", "arm.": "cpu"}
    be = next((b for p, b in backend.items() if class_id.startswith(p)), None)
    for vop, vq, vneeds, vexact, vbe, vportable in variants:
        if vportable or vop != op:
            continue
        if vq and vq != quant:
            continue
        if vneeds & ~caps:
            continue
        if vbe and (be is None or vbe != be):
            continue
        if vexact and vexact != class_id:
            continue
        return (vop, vq, vneeds, vexact, vbe, vportable)
    for v in variants:
        if v[0] == op and v[5] and (not v[4] or (be is not None and v[4] == be)):
            return v
    return None


class HeaderCheckTests(unittest.TestCase):
    def test_committed_files_are_what_the_generator_gives(self):
        self.assertEqual(GR.main(["--check"]), 0)

    def test_class_table_equals_the_tree_bit_for_bit(self):
        text = read(HEADER)
        got = header_classes(text)
        tree = tree_classes()
        self.assertEqual(sorted(got), sorted(tree), "the header's classes are not the tree's")
        for cid, cls in tree.items():
            backend, match, caps, arch_specific = got[cid]
            self.assertEqual(match, cls["match"], cid)
            self.assertEqual(arch_specific, cls["arch_specific"], cid)
            self.assertEqual(caps, caps_bits(cls),
                             f"{cid}: the header's capability bits are not the tree's declaration")
            self.assertEqual(backend, GR.backend_of(cid), cid)


class VariantTableTests(unittest.TestCase):
    def setUp(self):
        self.text = read(HEADER)
        self.variants = header_variants(self.text)
        self.tree = tree_classes()

    def test_header_carries_the_generators_variants(self):
        want = [(v["op"], v["quant"], GR.cap_bits(v["needs"]), v["exact_class"], v["backend"],
                 v["portable"]) for v in GR.KERNEL_VARIANTS]
        self.assertEqual(self.variants, want)

    def test_needs_draw_from_cfg5s_twelve(self):
        for op, quant, needs, exact, be, portable in self.variants:
            self.assertLess(needs, 1 << len(TS.CAPS), f"{op}: a need outside CFG-5's twelve")
            if portable:
                self.assertEqual(needs, 0, f"{op}: the portable variant needs nothing")
                self.assertEqual(be, "", f"{op}: the portable variant serves every backend")

    def test_every_op_has_a_portable_variant(self):
        ops = {v[0] for v in self.variants}
        for op in ops:
            portables = [v for v in self.variants if v[0] == op and v[5]]
            self.assertEqual(len(portables), 1, f"{op}: exactly one portable variant")

    def test_exact_class_is_empty_or_a_real_class(self):
        for op, quant, needs, exact, be, portable in self.variants:
            self.assertIn(exact, ("",) + tuple(self.tree), f"{op}: exact_class {exact!r} is no class")

    def test_backends_are_real(self):
        valid = {"", "cuda", "hip", "metal", "cpu"}
        for v in self.variants:
            self.assertIn(v[4], valid, f"{v[0]}: backend {v[4]!r}")


class PickTableTests(unittest.TestCase):
    """The plan's five cards - the registry answers today's selection with the same pick."""

    def setUp(self):
        self.variants = header_variants(read(HEADER))
        self.tree = tree_classes()
        self.caps_of = {cid: caps_bits(cls) for cid, cls in self.tree.items()}

    def pick(self, op, class_id, quant=""):
        v = py_pick(op, quant, class_id, self.variants, self.caps_of)
        self.assertIsNotNone(v, f"{op} on {class_id}: the registry answers no pick at all")
        return v

    def test_sm61_p40(self):
        # Tesla P40 (sm_61, nv.c61): the IL decode kernels are on today (arch_allowed, the P40's
        # table) - the registry picks them; no FP16 / int8 tensor cores (sm_61 runs FP16 at 1/64
        # rate, CFG-5's own example) - those ops fall back to their portable variants.
        self.assertEqual(GR.classify_cc(6, 1), "nv.c61")
        self.assertFalse(self.pick("decode_mmvq_il", "nv.c61")[5], "sm_61 picks the IL kernels")
        self.assertTrue(self.pick("prompt_mma_f16", "nv.c61")[5], "sm_61: no FP16 TC -> portable")
        self.assertTrue(self.pick("prompt_mma_i8", "nv.c61")[5], "sm_61: no int8 TC -> portable")
        self.assertTrue(self.caps_of["nv.c61"] & (1 << TS.CAPS.index("dp4a")),
                        "nv.c61 declares dp4a (dp4a.hpp:7)")

    def test_sm75_t4(self):
        # Tesla T4 / RTX 2080 Ti (sm_75, nv.c75): the IL path is on (the sm_75 series) and the
        # Turing TCs are declared (mma_f16 + mma_i8) - all three ops pick their kernels.
        self.assertEqual(GR.classify_cc(7, 5), "nv.c75")
        self.assertFalse(self.pick("decode_mmvq_il", "nv.c75")[5])
        self.assertFalse(self.pick("prompt_mma_f16", "nv.c75")[5])
        self.assertFalse(self.pick("prompt_mma_i8", "nv.c75")[5])

    def test_gfx1201_mortar(self):
        # Radeon AI PRO R9700 (gfx1201, amd.rdna4): the gfx12 WMMA prompt kernels are compiled for
        # it today (gfx_arch.hpp's gfx12 list) - the registry picks the wmma_gfx12 variant, and
        # RDNA4 does not get wmma_gfx11 (ARCH 4.1:418, declared false, never inherited).
        self.assertEqual(GR.classify_gfx("gfx1201"), "amd.rdna4")
        v = self.pick("prompt_wmma", "amd.rdna4")
        self.assertFalse(v[5], "gfx1201 picks the WMMA kernels")
        self.assertTrue(v[2] & (1 << TS.CAPS.index("wmma_gfx12")), "the pick needs wmma_gfx12")
        self.assertFalse(v[2] & (1 << TS.CAPS.index("wmma_gfx11")), "not the gfx11 variant")

    def test_gfx1036_not_run(self):
        # A card we have and have not run (gfx1036, RDNA2, amd.rdna2): no WMMA kernel is compiled
        # for it today (outside gfx_arch.hpp's lists) and no default row fires - the registry
        # answers the same: the class declares none of the twelve, prompt_wmma falls back.
        self.assertEqual(GR.classify_gfx("gfx1036"), "amd.rdna2")
        v = self.pick("prompt_wmma", "amd.rdna2")
        self.assertTrue(v[5], "gfx1036 gets the portable kernel")
        line = GR.fallback_line("prompt_wmma", "amd.rdna2")
        self.assertTrue(line and "\n" not in line and "portable" in line,
                        "the fallback is one line saying the portable kernel runs")

    def test_metal(self):
        # The Mac's Apple silicon: the simdgroup matrix kernels run today (mma.metal, unconditionally
        # on every Apple class) - the registry picks them on apple7/8/9.
        for chip, cls in (("Apple M1", "apple7"), ("Apple M2", "apple8"), ("Apple M4 Pro", "apple9")):
            self.assertEqual(GR.classify_metal(chip), cls)
            self.assertFalse(self.pick("decode_simdgroup", cls)[5], f"{cls} picks the simdgroup kernels")

    def test_the_default_rows_agree_with_the_registrys_class(self):
        # The defaults half of "the same pick": every row of runtime/tuning/qfn.toml records the
        # class the registry classifies its target to - the registry answers today's row selection
        # with the class, and the classes with no row today (rdna2, the apple ones) get none.
        import tomllib
        data = tomllib.loads((ROOT / "runtime" / "tuning" / "qfn.toml").read_text(encoding="utf-8"))
        sm_target = re.compile(r"^sm_(\d+)(\d+)$")
        classified = set()
        for row in data.get("row", []):
            for target in row["targets"]:
                m = sm_target.match(target)
                if m:
                    cls = GR.classify_cc(int(m.group(1)), int(m.group(2)))
                else:
                    cls = GR.classify_gfx(target)
                self.assertEqual(cls, row["class"],
                                 f"the {target} row's class is not the class the registry classifies {target} to")
                classified.add(cls)
        for cid in ("amd.rdna2", "apple7", "apple8", "apple9"):
            self.assertNotIn(cid, classified, f"today no row fires on {cid} - the registry adds none")


class GlmPickTableTests(unittest.TestCase):
    """P7 GLM kernels merge (A9 2.1; DESIGN-p7-glm-kernels §3.2 / §5 unit 1): the merge's two
    GLM prompt ops answer today's selection on the gate cards - the registry's GLM half is pinned
    here the way the QFN half is pinned by PickTableTests above.  The env A/Bs the ops replace
    (SAGUARO_GLM_MLA_WMMA / SAGUARO_GLM_MLA_F16 / SAGUARO_GLM_PREFILL_ATTN / SAGUARO_PF_WMMA)
    stay until the GLM port wires pick() (R7), so the pins are the DEFAULTS the selection code
    lands on today (glm_prefill.cu's mla_attn_path / moe_wmma_on, glm_batch.cu's tc_ok and
    mla_wmma2_arch probes, moe_fused_rdna4.cu's gfx12 gate)."""

    def setUp(self):
        self.variants = header_variants(read(HEADER))
        self.tree = tree_classes()
        self.caps_of = {cid: caps_bits(cls) for cid, cls in self.tree.items()}

    def pick(self, op, class_id):
        v = py_pick(op, "", class_id, self.variants, self.caps_of)
        self.assertIsNotNone(v, f"{op} on {class_id}: the registry answers no pick at all")
        return v

    def test_sm75_mangonel(self):
        # Tesla T4 (sm_75, nv.c75): today the prompt attention runs the FP16 tensor-core kernel
        # (glm_batch.cu's tc_ok probe: major >= 7) and the expert products are MMQ's dp4a ones;
        # the registry answers the same (the design's unit-1 test line: sm_75 -> tc/f32 attn,
        # mmq/dp4a experts).
        self.assertEqual(GR.classify_cc(7, 5), "nv.c75")
        v = self.pick("glm_prompt_attn", "nv.c75")
        self.assertFalse(v[5], "sm_75 picks the FP16 TC attention, not the portable F32 kernel")
        self.assertTrue(v[2] & (1 << TS.CAPS.index("mma_f16")), "the pick needs mma_f16 (the tc path)")
        self.assertEqual(v[4], "cuda", "the tc attention is CUDA's")
        e = self.pick("glm_prompt_experts", "nv.c75")
        self.assertFalse(e[5], "sm_75 picks the dp4a expert path, not the portable MMQ wrapper")
        self.assertTrue(e[2] & (1 << TS.CAPS.index("dp4a")), "the pick needs dp4a")
        self.assertNotEqual(e[3], "nv.c70", "the Volta grouped-WMMA experts do not run on Turing")

    def test_gfx1201_mortar(self):
        # Radeon AI PRO R9700 (gfx1201, amd.rdna4): today the prompt attention defaults to
        # wmma2 (mla_wmma2_arch's c==1) and the experts to the RDNA4 fused int8-WMMA MoE at
        # GLM's geometry (rdna4::available()); the registry answers the same (the design's
        # unit-1 test line: gfx1201 -> wmma2 attn, rdna4_fused experts).
        self.assertEqual(GR.classify_gfx("gfx1201"), "amd.rdna4")
        v = self.pick("glm_prompt_attn", "amd.rdna4")
        self.assertFalse(v[5], "gfx1201 picks the WMMA2 attention")
        self.assertTrue(v[2] & (1 << TS.CAPS.index("wmma_gfx12")), "the pick needs wmma_gfx12")
        self.assertFalse(v[2] & (1 << TS.CAPS.index("wmma_gfx11")), "not the gfx11 (f16q) variant")
        e = self.pick("glm_prompt_experts", "amd.rdna4")
        self.assertFalse(e[5], "gfx1201 picks the RDNA4 fused experts")
        self.assertTrue(e[2] & (1 << TS.CAPS.index("wmma_gfx12")), "the fused experts need wmma_gfx12")

    def test_sm61_p40(self):
        # Tesla P40 (sm_61, nv.c61): Pascal has no tensor cores and no WMMA - the attention is
        # the F32 kernel today (glm_batch.cu: "Pascal (sm_6x): no tensor cores - mla_attn takes
        # the F32 kernel there") and the expert products are dp4a's (the design's "dp4a for
        # sm_61"); the registry answers the same.
        self.assertEqual(GR.classify_cc(6, 1), "nv.c61")
        self.assertTrue(self.pick("glm_prompt_attn", "nv.c61")[5], "sm_61: F32 attention (portable)")
        e = self.pick("glm_prompt_experts", "nv.c61")
        self.assertFalse(e[5], "sm_61 picks the dp4a expert path")
        self.assertTrue(e[2] & (1 << TS.CAPS.index("dp4a")), "the pick needs dp4a")

    def test_volta_grouped_wmma_is_exact_class(self):
        # The PF_WMMA experts (fp16_tc) are Volta-only today (moe_wmma_on probes major==7 and
        # minor==0; "Turing and newer run MMQ on the int8 tensor cores, where the FP16 tiles are
        # not measured") and opt-in (SAGUARO_PF_WMMA, default MMQ) - the variant is pinned to its
        # exact class, so sm_70 is the only class that answers it and sm_75+ never do.
        self.assertEqual(GR.classify_cc(7, 0), "nv.c70")
        e = self.pick("glm_prompt_experts", "nv.c70")
        self.assertFalse(e[5], "sm_70 answers the grouped-WMMA variant")
        self.assertEqual(e[3], "nv.c70", "the variant runs only on its exact class")
        self.assertEqual(self.pick("glm_prompt_experts", "nv.c75")[3], "",
                         "sm_75 answers no exact-class variant")

    def test_rdna2_takes_the_f32_attention_whatever_is_asked(self):
        # RDNA2 (gfx1036, amd.rdna2) declares none of the twelve: today it takes the F32 kernel
        # whatever SAGUARO_GLM_PREFILL_ATTN asks (glm_prefill.cu's comment) and MMQ runs the
        # experts; the registry answers the same - both ops' portable variants.
        self.assertEqual(GR.classify_gfx("gfx1036"), "amd.rdna2")
        self.assertTrue(self.pick("glm_prompt_attn", "amd.rdna2")[5], "rdna2: F32 attention")
        self.assertTrue(self.pick("glm_prompt_experts", "amd.rdna2")[5], "rdna2: MMQ experts")

    def test_gfx11_default_is_f16q(self):
        # The gfx11 parts (gfx1100-1102, amd.rdna3) default to f16q today (mla_wmma2_default's
        # c==2 -> F16Q); the registry answers the same.  (gfx1151's wmma2 default is the
        # documented class-level abstraction: amd.rdna35 declares wmma_gfx11 only, and a
        # class-level pick cannot split gfx1150 from gfx1151 - the generator's note records it.)
        self.assertEqual(GR.classify_gfx("gfx1100"), "amd.rdna3")
        v = self.pick("glm_prompt_attn", "amd.rdna3")
        self.assertFalse(v[5], "gfx11 picks the f16q attention")
        self.assertTrue(v[2] & (1 << TS.CAPS.index("wmma_gfx11")), "the pick needs wmma_gfx11")
        self.assertTrue(self.pick("glm_prompt_experts", "amd.rdna3")[5],
                        "the fused experts are gfx12's - gfx11 keeps MMQ")

    def test_the_glm_ops_fall_back_like_every_op(self):
        # An unknown card and a backend mismatch get the ops' portable variants - the same
        # fallback contract as the QFN ops (never an abort).
        for op in ("glm_prompt_attn", "glm_prompt_experts"):
            v = py_pick(op, "", "", self.variants, self.caps_of)
            self.assertTrue(v[5], f"{op}: an unknown card gets the portable kernel")
            self.assertTrue(py_pick(op, "", "apple9", self.variants, self.caps_of)[5],
                            f"{op}: Metal gets the portable kernel (the GLM Metal step is MU-13)")


class TargetListTests(unittest.TestCase):
    """PLAN item 2: the build's CUDA/HIP target list comes from the registry's capability classes."""

    def setUp(self):
        self.text = read(HEADER)
        self.tree = tree_classes()

    def _union(self, name: str) -> list:
        m = re.search(rf"constexpr const char\* {name}\[\] = {{([^}}]*)}};", self.text)
        self.assertIsNotNone(m, f"the header carries no {name}")
        return re.findall(r'"([^"]+)"', m.group(1))

    def test_cuda_list_is_sm60_through_current(self):
        self.assertEqual(GR.fat_targets("cuda"),
                         ("sm_60", "sm_61", "sm_62", "sm_70", "sm_72", "sm_75", "sm_80", "sm_86",
                          "sm_87", "sm_89", "sm_90a", "sm_100a", "sm_103a", "sm_120", "sm_121"))
        self.assertEqual(self._union("kKernelBuildTargetsCuda"), list(GR.fat_targets("cuda")))

    def test_hip_list_is_the_gfx11_12_parts_of_gfx_arch_hpp(self):
        # The WMMA kernels' compile targets today (gfx_arch.hpp's lists) - the same parts the
        # runtime gates match, so the list and the gates cannot drift.
        src = read(ROOT / "engines" / "qfn" / "include" / "saguaro_qfn" / "kernels" / "gfx_arch.hpp")
        gfx11 = re.search(r"gfx_arch_is_gfx11_wmma.*?\n(.*?)\n}", src, re.S).group(1)
        gfx12 = re.search(r"gfx_arch_is_gfx12_wmma.*?return (.*?);", src, re.S).group(1)
        names11 = re.findall(r'"(gfx\d+)"', gfx11)
        names12 = re.findall(r'"(gfx\d+)"', gfx12)
        self.assertEqual(list(GR.fat_targets("hip")), names11 + names12)
        self.assertEqual(self._union("kKernelBuildTargetsHip"), list(GR.fat_targets("hip")))

    def test_every_target_classifies_back_to_its_class(self):
        for cls_id, cls in self.tree.items():
            bt = GR.build_targets(cls)
            if not bt:
                continue
            backend, targets = bt
            for t in targets:
                got = GR.classify_cc_target(t) if backend == "cuda" else GR.classify_gfx(t)
                self.assertEqual(got, cls_id, f"the build target {t} does not classify to {cls_id}")

    def test_classes_outside_the_build_contribute_nothing(self):
        for cls_id, cls in self.tree.items():
            if cls_id.startswith(("nv.", "amd.rdna3", "amd.rdna35", "amd.rdna4")):
                continue
            self.assertEqual(GR.build_targets(cls), (),
                             f"{cls_id} is outside the fat-binary list (gfx906's compat, CDNA, "
                             f"RDNA2, CPU/Metal name their own targets)")

    def test_an_untested_card_in_a_supported_class_gets_the_classs_kernels(self):
        # sm_87 (Ampere, never measured here) and gfx1102 (RDNA3, untested): targets of their
        # classes, in the build's list, and pick answers their classes (the compiled pin is the
        # engine's kernel_registry_test).
        self.assertEqual(GR.classify_cc(8, 7), "nv.c80")
        self.assertIn("sm_87", GR.fat_targets("cuda"))
        self.assertEqual(GR.classify_gfx("gfx1102"), "amd.rdna3")
        self.assertIn("gfx1102", GR.fat_targets("hip"))

    def test_the_cmake_file_carries_the_same_lists(self):
        cmake = read(ROOT / "cmake" / "kernel_targets_generated.cmake")
        cuda = re.search(r'set\(SAGUARO_KERNEL_FAT_TARGETS_CUDA "([^"]+)"\)', cmake).group(1)
        hip = re.search(r'set\(SAGUARO_KERNEL_FAT_TARGETS_HIP "([^"]+)"\)', cmake).group(1)
        self.assertEqual(cuda.split(";"), list(GR.fat_targets("cuda")))
        self.assertEqual(hip.split(";"), list(GR.fat_targets("hip")))


class FallbackTests(unittest.TestCase):
    """PLAN item 3: "Unknown capability = the portable kernel + one log line, never an abort"."""

    def setUp(self):
        self.variants = header_variants(read(HEADER))
        self.tree = tree_classes()
        self.caps_of = {cid: caps_bits(cls) for cid, cls in self.tree.items()}

    def test_unknown_card_falls_back_on_every_op(self):
        for op in GR.OPS:
            v = py_pick(op, "", "", self.variants, self.caps_of)
            self.assertIsNotNone(v, f"{op}: an unknown card still gets a variant - never an abort")
            self.assertTrue(v[5], f"{op}: the unknown card gets the portable kernel")
            line = GR.fallback_line(op, "")
            self.assertTrue(line and "\n" not in line and "unknown" in line,
                            f"{op}: the fallback is one line naming the card unknown")

    def test_a_class_declaring_none_of_the_needs_falls_back(self):
        # amd.rdna2 declares none of the twelve (the tree's own declaration): prompt_wmma falls
        # back; nv.c60 declares no FP16 TC and nv.c70 no int8 TC (Volta): those ops fall back.
        for op, cls in (("prompt_wmma", "amd.rdna2"), ("prompt_mma_f16", "nv.c60"),
                        ("prompt_mma_i8", "nv.c70")):
            v = py_pick(op, "", cls, self.variants, self.caps_of)
            self.assertTrue(v[5], f"{op} on {cls}: no variant's needs are declared -> portable")
            line = GR.fallback_line(op, cls)
            self.assertTrue(line and "\n" not in line and cls in line,
                            f"{op}: the fallback line names the class")

    def test_a_backend_mismatch_falls_back(self):
        # The IL kernels are CUDA's and the WMMA kernels HIP's: on the other backend the op falls
        # back (the portable variant's backend is "", so every backend is served).
        self.assertTrue(py_pick("decode_mmvq_il", "", "apple7", self.variants, self.caps_of)[5])
        self.assertTrue(py_pick("prompt_wmma", "", "nv.c75", self.variants, self.caps_of)[5])

    def test_fallback_line_is_one_line_and_never_an_abort(self):
        for op in GR.OPS:
            for cls in ("", "nv.c61", "amd.rdna2", "apple9", "no.such.class"):
                line = GR.fallback_line(op, cls)
                self.assertIsInstance(line, str)
                self.assertNotIn("\n", line)
                self.assertTrue(line.startswith("saguaro: "))

    def test_the_header_carries_the_once_logger(self):
        # "Unknown capability = the portable kernel + one log line, never an abort" (PLAN item 3):
        # the line prints once per (op, class) pair - CFG-5's "says so once" - through the header's
        # log_fallback_once (the compiled once-ness is pinned by the engine's kernel_registry_test).
        text = read(HEADER)
        self.assertIn("inline bool log_fallback_once(const char* op, const char* class_id)", text)
        self.assertIn("said.insert(key)", text)
        self.assertIn("std::fprintf(stderr", text)


if __name__ == "__main__":
    unittest.main(verbosity=2, argv=[sys.argv[0]] + sys.argv[1:])