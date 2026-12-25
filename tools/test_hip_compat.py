"""tools/test_hip_compat.py - the AMD build compiles the CUDA-shaped sources through include/saguaro/hip_compat/: every
CUDA runtime / cuBLAS name it compiles must have a mapping there (v1.0.21 shipped three without, and no AMD build
compiled).  No ROCm or GPU needed.

    python -m unittest tools.test_hip_compat
"""
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_hip_compat as C  # noqa: E402

REPO = Path(__file__).resolve().parents[1]


class HipCompat(unittest.TestCase):
    def test_every_cuda_name_the_hip_build_compiles_is_mapped(self):
        bad = C.unmapped(REPO)
        self.assertEqual(bad, [], "\n".join(f"{f}:{n}: {name} - add it to include/saguaro/hip_compat/"
                                            for f, n, name in bad))

    def test_the_check_sees_what_it_must(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            compat = root / "include" / "saguaro" / "hip_compat"
            compat.mkdir(parents=True)
            (compat / "cuda_runtime.h").write_text("#define cudaMalloc hipMalloc\n#define cudaFree hipFree\n")
            (root / "src").mkdir()
            (root / "src" / "a.cu").write_text(
                "void f() {\n"
                "  cudaMalloc(&p, 4);                       // mapped\n"
                "  cudaDeviceGetPCIBusId(b, 16, 0);         // not: the AMD build breaks\n"
                "  puts(\"cudaMemcpyPeer failed\");         // a string\n"
                "#ifndef MAYA_USE_HIP\n"
                "  cudaMemcpyPeerAsync(a, 1, b, 0, n, s);   // CUDA only\n"
                "#endif\n"
                "#if defined(MAYA_USE_HIP)\n"
                "  hipFree(p);\n"
                "#else\n"
                "  cudaFuncGetAttributes(&x, k);            // CUDA only: the #else of a HIP block\n"
                "#endif\n"
                "}\n")
            self.assertEqual([(n, name) for _, n, name in C.unmapped(root)], [(3, "cudaDeviceGetPCIBusId")])

    def test_no_inline_ptx_or_missing_header_in_the_hip_build(self):
        self.assertEqual(C.ptx_in_hip(REPO), [], "inline PTX an AMD device pass compiles: guard it")
        self.assertEqual(C.missing_headers(REPO), [], "CUDA headers include/saguaro/hip_compat/ lacks")

    def test_glm_dsa_prompt_gemms_are_mapped(self):
        # the glm-dsa prompt path (src/core/glm_prefill_dsa.cu) builds on HIP: its absorbed MLA products are
        # strided-batched GemmEx calls, mapped like the upstream GemmEx
        have = C.mapped_names(REPO / "include" / "saguaro" / "hip_compat")
        for name in ("cublasGemmStridedBatchedEx", "cublasGemmEx", "cublasSgemmStridedBatched", "CUBLAS_COMPUTE_32F",
                     "CUBLAS_GEMM_DEFAULT_TENSOR_OP", "CUDA_R_16F", "CUDA_R_32F"):
            self.assertIn(name, have)

    def test_ptx_and_headers_seen_where_compiled(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "include" / "saguaro" / "hip_compat").mkdir(parents=True)
            (root / "include" / "saguaro" / "hip_compat" / "cuda_fp16.h").write_text("")
            (root / "src").mkdir()
            (root / "src" / "k.cu").write_text(
                "#include <cuda_fp16.h>\n"                                   # 1: mapped
                "#include <cuda_bf16.h>\n"                                   # 2: not
                "__device__ void f(float* c, unsigned a) {\n"
                "    asm volatile(\"mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0}, {%1};\" : \"+f\"(c[0]) : \"r\"(a));\n"
                "#if !defined(MAYA_USE_HIP)\n"
                "    asm volatile(\"mov.u64 %0, %%globaltimer;\" : \"=l\"(t));\n"   # CUDA only
                "#endif\n"
                "#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800\n"
                "#define TC 1\n"
                "#endif\n"
                "#if defined(TC) && !defined(__HIPCC__)\n"
                "    asm volatile(\"ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0}, [%1];\" : \"=r\"(a) : \"r\"(a));\n"
                "#endif\n"
                "    asm volatile(\"v_alignbit_b32 %0, %1, %2, 8\" : \"=v\"(a) : \"v\"(a), \"v\"(a));\n"   # AMD's own
                "}\n")
            self.assertEqual(C.ptx_in_hip(root), [(str(Path("src") / "k.cu"), 4)])
            self.assertEqual(C.missing_headers(root),
                             [(str(Path("src") / "k.cu"), 2, "cuda_bf16.h")])

    def test_no_dangling_declarations_in_the_repo(self):
        # the graphs port's class of break: a member declared only in CUDA-only code, used in HIP-compiled
        # code.  The name-mapping scans cannot see it; this gate reads the declarations.  The 1.3.6 fix
        # (src/ds4/ds4_model.cu) left the tree clean.
        bad = C.dangling_decls(REPO)
        self.assertEqual(bad, [], "\n".join(f"{f}:{n}: {name}" for f, n, name in bad))

    def test_dangling_decl_seen_where_compiled(self):
        # the bug the gate exists for, reproduced: graphs_on / graphs_armed declared only in the CUDA-only
        # block, but their use left unguarded (HIP-compiled) -> both flagged (the graphs port's wait_seed)
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "src").mkdir()
            (root / "src" / "a.cu").write_text(
                "struct Impl {\n"
                "#if !defined(MAYA_USE_HIP)\n"
                "    bool graphs_on = false;        // CUDA-only member\n"
                "    bool graphs_armed = true;      // CUDA-only member\n"
                "#endif\n"
                "    bool wait_seed() {\n"
                "        if (graphs_armed && graphs_on) return true;   // use left unguarded -> flag both\n"
                "        return false;\n"
                "    }\n"
                "};\n")
            names = {name for _, _, name in C.dangling_decls(root)}
            self.assertEqual(names, {"graphs_on", "graphs_armed"})

    def test_dangling_decl_suppressed_by_a_hip_declaration(self):
        # the fix's shape: the CUDA-only member function has an inert #else stub the HIP build compiles, and
        # its use is left unguarded (HIP-compiled), so the stub satisfies the use and nothing is flagged
        # (graphs_run / graphs_arm's stubs)
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "src").mkdir()
            (root / "src" / "a.cu").write_text(
                "struct Impl {\n"
                "#if !defined(MAYA_USE_HIP)\n"
                "    bool graphs_run(int, int, std::string&);   // CUDA-only member function\n"
                "#else\n"
                "    bool graphs_run(int, int, std::string&) { return false; }   // HIP stub (suppresses)\n"
                "#endif\n"
                "    bool f() {\n"
                "        return graphs_run(1, 2, e);   // use unguarded (HIP-compiled), satisfied by the stub\n"
                "    }\n"
                "};\n")
            self.assertEqual(C.dangling_decls(root), [])

    def test_dangling_header_function_decl_does_not_suppress(self):
        # a header's function declaration is a different entity from a same-named CUDA-only member function
        # (Model::graphs_arm in the header vs Impl::graphs_arm in the CUDA-only block): it must not suppress
        # the member's candidate, or the forwarder's HIP use of the hidden member slips through
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "include").mkdir()
            (root / "include" / "hdr.hpp").write_text(
                "struct Model {\n"
                "    void foo();    // a function declaration, HIP-compiled, but a different entity\n"
                "};\n")
            (root / "src").mkdir()
            (root / "src" / "a.cu").write_text(
                "#include \"hdr.hpp\"\n"
                "struct Impl {\n"
                "#if !defined(MAYA_USE_HIP)\n"
                "    void foo();    // CUDA-only member function (the candidate)\n"
                "#endif\n"
                "    void bar() {\n"
                "        foo();     // use left unguarded (HIP-compiled) -> flag foo\n"
                "    }\n"
                "};\n")
            names = {name for _, _, name in C.dangling_decls(root)}
            self.assertEqual(names, {"foo"})

    def test_dangling_header_variable_decl_suppresses(self):
        # a header's variable / member declaration IS the same name for the same thing wherever it is
        # declared, so it suppresses the .cu's CUDA-only candidate (the exl3 / mm3_exl3 SetArgs case)
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "include").mkdir()
            (root / "include" / "hdr.hpp").write_text(
                "struct SetArgs {\n"
                "    int wbase;    // a member variable, HIP-compiled\n"
                "};\n")
            (root / "src").mkdir()
            (root / "src" / "a.cu").write_text(
                "#include \"hdr.hpp\"\n"
                "struct GArgs {\n"
                "#if !defined(MAYA_USE_HIP)\n"
                "    int wbase;    // CUDA-only member, same name as the header's\n"
                "#endif\n"
                "};\n"
                "void f(SetArgs a) {\n"
                "    return a.wbase;   // HIP use of the header's member, not the CUDA-only one\n"
                "}\n")
            self.assertEqual(C.dangling_decls(root), [])

if __name__ == "__main__":
    unittest.main()
