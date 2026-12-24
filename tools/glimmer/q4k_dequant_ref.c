// The ground truth for tools/glimmer/gguf.py's q4_k_decode (GL0.1b): llama.cpp 3cf03257's own
// dequantize_row_q4_K (ggml/src/ggml-quants.c, MIT, GGML_API), linked from the CPU-only llama.cpp build's
// libggml-base. Reads whole Q4_K blocks (144 B each) from a file, writes 256 f32 per block. No GPU code.
//
//   q4k_dequant_ref <in.bin> <out.f32>
#include "ggml-quants.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char** argv) {
    if (argc != 3) {
        fprintf(stderr, "usage: %s in.bin out.f32\n", argv[0]);
        return 2;
    }
    FILE* fi = fopen(argv[1], "rb");
    if (!fi) { fprintf(stderr, "cannot read %s\n", argv[1]); return 1; }
    fseek(fi, 0, SEEK_END);
    long sz = ftell(fi);
    fseek(fi, 0, SEEK_SET);
    if (sz <= 0 || sz % (long)sizeof(block_q4_K)) {
        fprintf(stderr, "%s: %ld bytes, not whole Q4_K blocks\n", argv[1], sz);
        fclose(fi);
        return 1;
    }
    const long nb = sz / (long)sizeof(block_q4_K);
    uint8_t* buf = (uint8_t*)malloc((size_t)sz);
    if (!buf || fread(buf, 1, (size_t)sz, fi) != (size_t)sz) { fprintf(stderr, "read failed\n"); return 1; }
    fclose(fi);
    float* y = (float*)malloc((size_t)nb * QK_K * sizeof(float));
    if (!y) { fprintf(stderr, "out of memory\n"); return 1; }
    dequantize_row_q4_K((const block_q4_K*)buf, y, nb * QK_K);
    FILE* fo = fopen(argv[2], "wb");
    if (!fo) { fprintf(stderr, "cannot write %s\n", argv[2]); return 1; }
    const size_t want = (size_t)nb * QK_K;
    const size_t wrote = fwrite(y, sizeof(float), want, fo);
    fclose(fo);
    if (wrote != want) { fprintf(stderr, "write failed\n"); return 1; }
    free(buf);
    free(y);
    return 0;
}