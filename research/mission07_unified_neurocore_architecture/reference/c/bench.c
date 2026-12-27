#include <stdio.h>
#include <time.h>
#include <stdint.h>
#include <stdlib.h>
#include "m7_kernel.h"
/* Deterministic workload; no target MCU timing. */
int main(int argc,char **argv){
 const int n=argc>1?atoi(argv[1]):200000;
 volatile int64_t checksum=0;
 clock_t start=clock();
 for(int i=0;i<n;i++){
  int32_t u=(i%41)-20, y=u+(i%5)-2, mask=(i%17==0)?6:7;
  m7_result r=m7_step(-8,8,u,mask,y,y+((i%13)==0?15:0),y,0,0);
  checksum+=(int64_t)r.lo+r.hi+r.r1lo+r.r1hi+r.r2lo+r.r2hi+r.status;
 }
 double sec=(double)(clock()-start)/CLOCKS_PER_SEC;
 printf("{\"frames\":%d,\"cpu_seconds\":%.9f,\"checksum\":%lld,\"result_struct_bytes\":%zu}\n",n,sec,(long long)checksum,sizeof(m7_result));
 return 0;
}
