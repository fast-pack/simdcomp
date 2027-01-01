#include "simdcomp.h"
#include <stdio.h>

int main(void) {
  uint32_t in[SIMDBlockSize], back[SIMDBlockSize];
  __m128i buffer[32];
  uint32_t b;
  int i;
  for (i = 0; i < SIMDBlockSize; i++)
    in[i] = 3 * i;
  b = maxbits(in);
  simdpack(in, buffer, b);
  simdunpack(buffer, back, b);
  if (memcmp(in, back, sizeof(in)) != 0) {
    printf("bug\n");
    return 1;
  }
  return 0;
}
