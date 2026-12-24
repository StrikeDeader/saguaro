// tests/ds4_q6k_mmv_bench_pdl.cpp - the bench links ds4_iq.cu alone: PDL (launch overlap) off, as without ds4_kernels.cu
namespace maya::ds4 { bool pdl_on() { return false; } }
