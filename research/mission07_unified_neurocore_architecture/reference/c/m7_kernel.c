#include "m7_kernel.h"
enum {D=10000,U=1000,Y=12000,W=1,E0=2,E=1};
static int32_t max(int32_t a,int32_t b){return a>b?a:b;}
static int32_t min(int32_t a,int32_t b){return a<b?a:b;}
static int valid(int32_t a,int32_t n){return a>=-n && a<=n;}
static int32_t floor4(int32_t n){return n>=0?n/4:-((-n+3)/4);}
static int32_t ceil4(int32_t n){return -floor4(-n);}
static m7_result fail(int32_t status){m7_result r={status,-D,D,0,0,0,0,0};return r;}
m7_result m7_step(int32_t lo,int32_t hi,int32_t u,int32_t mask,
                  int32_t y0,int32_t y1,int32_t y2,int32_t b1,int32_t b2){
 if(!valid(lo,D)||!valid(hi,D)||lo>hi||!valid(u,U)||mask<0||mask>7||
    ((mask&1)&&!valid(y0,Y))||((mask&2)&&!valid(y1,Y))||((mask&4)&&!valid(y2,Y))||
    !valid(b1,D)||!valid(b2,D)) return fail(3);
 int32_t p=max(-D,floor4(3*lo)+u-W),q=min(D,ceil4(3*hi)+u+W);
 if(p>q)return fail(2);
 if(mask&1){p=max(p,y0-E0);q=min(q,y0+E0);if(p>q)return fail(2);}
 m7_result r={mask==7?0:1,p,q,mask&6,0,0,0,0};
 if(mask&2){r.r1lo=y1-q-b1-E;r.r1hi=y1-p-b1+E;}
 if(mask&4){r.r2lo=y2-q-b2-E;r.r2hi=y2-p-b2+E;}
 return r;
}
