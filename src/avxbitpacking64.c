/**
 * This code is released under a BSD License.
 *
 * AVX2 binary packing for 64-bit integers.
 */
#ifdef __AVX2__
#include "avxbitpacking.h"
#include "simdcomp64.h"

#define V64 __m256i
#define V64_LANES 4
#define V64_LOAD(p) _mm256_loadu_si256((const __m256i *)(p))
#define V64_STORE(p, v) _mm256_storeu_si256((__m256i *)(p), v)
#define V64_SET1(x) _mm256_set1_epi64x((long long)(x))
#define V64_AND(a, b) _mm256_and_si256(a, b)
#define V64_OR(a, b) _mm256_or_si256(a, b)
#define V64_SHL(v, n) _mm256_slli_epi64(v, n)
#define V64_SHR(v, n) _mm256_srli_epi64(v, n)

#include "kernels64.h"

uint32_t avxmaxbits_64(const uint64_t *begin) {
  uint64_t lanes[V64_LANES];
  uint64_t acc = 0;
  __m256i accumulator = V64_LOAD(begin);
  int k;
  for (k = 1; k < AVXBlockSize / V64_LANES; ++k)
    accumulator = V64_OR(accumulator, V64_LOAD(begin + V64_LANES * k));
  V64_STORE(lanes, accumulator);
  for (k = 0; k < V64_LANES; ++k)
    acc |= lanes[k];
  return bits_64(acc);
}

void avxpack_64(const uint64_t *in, __m256i *out, const uint32_t bit) {
  if (bit != 0 && bit <= 64)
    packmask64_table[bit - 1](in, out);
}

void avxpackwithoutmask_64(const uint64_t *in, __m256i *out,
                           const uint32_t bit) {
  if (bit != 0 && bit <= 64)
    pack64_table[bit - 1](in, out);
}

void avxunpack_64(const __m256i *in, uint64_t *out, const uint32_t bit) {
  if (bit == 0)
    memset(out, 0, AVXBlockSize * sizeof(uint64_t));
  else if (bit <= 64)
    unpack64_table[bit - 1](in, out);
}

#else
/* ISO C forbids empty translation units */
typedef int simdcomp_avxbitpacking64_unused;
#endif /* __AVX2__ */
