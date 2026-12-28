// tools/card_tests/host_lock_probe.cpp - AMD: does RAM given back after hipHostUnregister stay away?  Modes: none (only
// madvise), unlock (plus hsa_amd_memory_unlock), prot (plus mprotect(PROT_NONE), what platform::discard_range does), loop.
// RX 9070 XT, ROCm 7.1, 12-26: none and unlock are back at the peak 0.3 s later; prot stays away, and the range works again.
//   hipcc -O1 -w -o host_lock_probe host_lock_probe.cpp -lhsa-runtime64 && for m in none unlock prot loop; do ./host_lock_probe $m; done
#include <hip/hip_runtime.h>
#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>
#include <sys/mman.h>
#include <unistd.h>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <cstdint>
#include <chrono>
static double rss(){ FILE*f=fopen("/proc/self/status","r"); char l[256]; double v=0; while(fgets(l,256,f)) if(!strncmp(l,"RssAnon:",8)) v=atof(l+8)/1024; fclose(f); return v; }
static double now(){ return std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
int main(int c,char**v){
  const char* mode=c>1?v[1]:"unlock"; const size_t P=2u<<20,N=256; unsigned fl=hipHostRegisterPortable|hipHostRegisterMapped;
  hipSetDevice(0); void*dv; hipMalloc(&dv,P);
  char*m=(char*)mmap(0,P*(N+1),PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS|MAP_NORESERVE,-1,0); char*a=(char*)(((uintptr_t)m+P-1)/P*P);
  double r0=rss(); int bad=0,ub=0,ex=0;
  if(!strcmp(mode,"loop")){ for(int k=0;k<400&&!bad;k++){ for(size_t i=0;i<N;i++) bad+=hipHostRegister(a+i*P,P,fl)!=hipSuccess; for(size_t i=0;i<N;i++) ub+=hipHostUnregister(a+i*P)!=hipSuccess; ex=k; } printf("loop: %d rounds of 512 MiB, register refused %d, unregister refused %d, rss %.0f\n",ex+1,bad,ub,rss()); return 0; }
  for(size_t i=0;i<N;i++) bad+=hipHostRegister(a+i*P,P,fl)!=hipSuccess;
  memset(a,1,P*N); double r1=rss(); double t=now();
  for(size_t i=0;i<N;i++){ ub+=hipHostUnregister(a+i*P)!=hipSuccess; if(strstr(mode,"unlock")) ex+=hsa_amd_memory_unlock(a+i*P)==HSA_STATUS_SUCCESS; if(!strstr(mode,"prot")) madvise(a+i*P,P,MADV_DONTNEED);}
  if(strstr(mode,"prot")) { mprotect(a,P*N,PROT_NONE); madvise(a,P*N,MADV_DONTNEED); }
  t=now()-t; double r2=rss(); usleep(300000); double r3=rss(); double r4=r3,r5=r3; int again=0,diff=0;
  if(strstr(mode,"prot")) { // the chat grows again: the same pieces are used once more, by the CPU and the card
    size_t H=N/2; mprotect(a,P*H,PROT_READ|PROT_WRITE); for(size_t i=0;i<H;i++) again+=hipHostRegister(a+i*P,P,fl)!=hipSuccess;
    for(size_t i=0;i<H;i++) memset(a+i*P,(int)(i%200)+1,P); usleep(100000);
    char*b=(char*)malloc(P); for(size_t i=0;i<H;i++){ hipMemcpy(dv,a+i*P,P,hipMemcpyHostToDevice); hipMemcpy(b,dv,P,hipMemcpyDeviceToHost); for(size_t j=0;j<P;j+=4096) diff+=b[j]!=(char)((i%200)+1); }
    for(size_t i=0;i<H;i++){ memset(b,(int)(i%90)+3,P); hipMemcpy(dv,b,P,hipMemcpyHostToDevice); hipMemcpy(a+i*P,dv,P,hipMemcpyDeviceToHost); for(size_t j=0;j<P;j+=4096) diff+=a[i*P+j]!=(char)((i%90)+3); }
    r4=rss(); usleep(300000); r5=rss(); }
  printf("%-8s start %.0f used %.0f given back %.0f (%.1f ms) | 0.3 s later %.0f | half used again %.0f, later %.0f  (refused: register %d, unregister %d, again %d; extra unlocks that worked %d; wrong bytes %d)\n",mode,r0,r1,r2,t,r3,r4,r5,bad,ub,again,ex,diff);
}
