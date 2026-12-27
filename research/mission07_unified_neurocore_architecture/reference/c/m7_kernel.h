#ifndef M7_KERNEL_H
#define M7_KERNEL_H
#include <stdint.h>
typedef struct {
 int32_t status, lo, hi, mask, r1lo, r1hi, r2lo, r2hi;
} m7_result;
/* mask bits 0,1,2 correspond to y0,y1,y2. All optional missing values ignored. */
m7_result m7_step(int32_t lo,int32_t hi,int32_t u,int32_t mask,
                  int32_t y0,int32_t y1,int32_t y2,int32_t b1,int32_t b2);
#endif
