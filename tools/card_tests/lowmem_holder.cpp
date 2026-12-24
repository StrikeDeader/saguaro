#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <unistd.h>
int main(int c,char**v){ size_t mb=(size_t)(atof(v[1])*1024); void*p; size_t n=0; while(n<mb){ if(hipMalloc(&p,256ul<<20)!=hipSuccess){printf("fail at %zu MB\n",n);return 1;} hipMemset(p,1,256ul<<20); n+=256; } hipDeviceSynchronize(); printf("holding %zu MB\n",n); fflush(stdout); pause(); }
