#include <cstdio>
#include <cstdlib>
#include <unistd.h>
#include <cuda_runtime.h>
int main(int c,char**v){ size_t mb=(size_t)(atof(v[1])*1024); void*p; size_t n=0; while(n<mb){ if(cudaMalloc(&p,256ul<<20)!=cudaSuccess){printf("fail at %zu MB\n",n);return 1;} cudaMemset(p,1,256ul<<20); n+=256; } cudaDeviceSynchronize(); printf("holding %zu MB\n",n); fflush(stdout); pause(); }
