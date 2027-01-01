/**
 * This code is released under a BSD License.
 *
 * AVX-512 binary packing for 64-bit integers.
 */
#ifdef __AVX512F__
#include "avx512bitpacking.h"
#include "simdcomp64.h"

#define V64 __m512i
#define V64_LANES 8
#define V64_LOAD(p) _mm512_loadu_si512((const __m512i *)(p))
#define V64_STORE(p, v) _mm512_storeu_si512((__m512i *)(p), v)
#define V64_SET1(x) _mm512_set1_epi64((long long)(x))
#define V64_AND(a, b) _mm512_and_si512(a, b)
#define V64_OR(a, b) _mm512_or_si512(a, b)
#define V64_SHL(v, n) _mm512_slli_epi64(v, n)
#define V64_SHR(v, n) _mm512_srli_epi64(v, n)

#include "kernels64.h"

uint32_t avx512maxbits_64(const uint64_t *begin) {
  uint64_t lanes[V64_LANES];
  uint64_t acc = 0;
  __m512i accumulator = V64_LOAD(begin);
  int k;
  for (k = 1; k < AVX512BlockSize / V64_LANES; ++k)
    accumulator = V64_OR(accumulator, V64_LOAD(begin + V64_LANES * k));
  V64_STORE(lanes, accumulator);
  for (k = 0; k < V64_LANES; ++k)
    acc |= lanes[k];
  return bits_64(acc);
}

void avx512pack_64(const uint64_t *in, __m512i *out, const uint32_t bit) {
  if (bit != 0 && bit <= 64)
    packmask64_table[bit - 1](in, out);
}

void avx512packwithoutmask_64(const uint64_t *in, __m512i *out,
                           const uint32_t bit) {
  if (bit != 0 && bit <= 64)
    pack64_table[bit - 1](in, out);
}

void avx512unpack_64(const __m512i *in, uint64_t *out, const uint32_t bit) {
  if (bit == 0)
    memset(out, 0, AVX512BlockSize * sizeof(uint64_t));
  else if (bit <= 64)
    unpack64_table[bit - 1](in, out);
}

#else
/* ISO C forbids empty translation units */
typedef int simdcomp_avx512bitpacking64_unused;
#endif /* __AVX512F__ */
