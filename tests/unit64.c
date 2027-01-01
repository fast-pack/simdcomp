/**
 * This code is released under a BSD License.
 *
 * Tests for the 64-bit functions. The packed data is compared with the output
 * of a simple scalar packer so that the format is the same on all systems.
 * Buffers have the exact size needed so that sanitizers catch overruns.
 */
#include "simdcomp.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(cond)                                                            \
  do {                                                                         \
    if (!(cond)) {                                                             \
      printf("%s:%d: failure (bit = %u): %s\n", __func__, __LINE__,            \
             (unsigned)bit, #cond);                                            \
      exit(EXIT_FAILURE);                                                      \
    }                                                                          \
  } while (0)

static uint64_t rng_state = UINT64_C(88172645463325252);

static uint64_t rng(void) {
  rng_state ^= rng_state << 13;
  rng_state ^= rng_state >> 7;
  rng_state ^= rng_state << 17;
  return rng_state * UINT64_C(2685821657736338717);
}

static uint64_t mask_for(uint32_t bit) {
  return bit == 0 ? 0 : ~UINT64_C(0) >> (64 - bit);
}

/* random values, with the extreme values being common */
static uint64_t rng_bits(uint32_t bit) {
  switch (rng() % 8) {
  case 0:
    return 0;
  case 1:
    return mask_for(bit);
  default:
    return rng() & mask_for(bit);
  }
}

static void *xmalloc(size_t size) {
  void *p = malloc(size ? size : 1);
  if (p == NULL) {
    printf("out of memory\n");
    exit(EXIT_FAILURE);
  }
  return p;
}

/* Scalar reference: value i goes to lane i % lanes, one bit at a time. */
static void ref_pack(const uint64_t *in, size_t length, uint64_t *out,
                     size_t words, uint32_t bit, size_t lanes) {
  size_t i, j;
  memset(out, 0, words * sizeof(uint64_t));
  for (i = 0; i < length; i++) {
    for (j = 0; j < bit; j++) {
      size_t pos = i / lanes * bit + j;
      if ((in[i] >> j) & 1)
        out[pos / 64 * lanes + i % lanes] |= UINT64_C(1) << (pos % 64);
    }
  }
}

typedef void (*pack_fn)(const uint64_t *, void *, uint32_t);
typedef void (*unpack_fn)(const void *, uint64_t *, uint32_t);
typedef uint32_t (*maxbits_fn)(const uint64_t *);

static void p128(const uint64_t *in, void *out, uint32_t bit) {
  simdpack_64(in, (__m128i *)out, bit);
}
static void pw128(const uint64_t *in, void *out, uint32_t bit) {
  simdpackwithoutmask_64(in, (__m128i *)out, bit);
}
static void u128(const void *in, uint64_t *out, uint32_t bit) {
  simdunpack_64((const __m128i *)in, out, bit);
}
#ifdef __AVX2__
static void p256(const uint64_t *in, void *out, uint32_t bit) {
  avxpack_64(in, (__m256i *)out, bit);
}
static void pw256(const uint64_t *in, void *out, uint32_t bit) {
  avxpackwithoutmask_64(in, (__m256i *)out, bit);
}
static void u256(const void *in, uint64_t *out, uint32_t bit) {
  avxunpack_64((const __m256i *)in, out, bit);
}
#endif
#ifdef __AVX512F__
static void p512(const uint64_t *in, void *out, uint32_t bit) {
  avx512pack_64(in, (__m512i *)out, bit);
}
static void pw512(const uint64_t *in, void *out, uint32_t bit) {
  avx512packwithoutmask_64(in, (__m512i *)out, bit);
}
static void u512(const void *in, uint64_t *out, uint32_t bit) {
  avx512unpack_64((const __m512i *)in, out, bit);
}
#endif

/* full blocks, for any vector size */
static void test_blocks(const char *name, size_t lanes, pack_fn pack,
                        pack_fn packwithoutmask, unpack_fn unpack,
                        maxbits_fn maxbits_block) {
  const size_t block = 64 * lanes;
  const size_t blockbytes = block * sizeof(uint64_t);
  uint64_t *in = (uint64_t *)xmalloc(blockbytes);
  uint64_t *masked = (uint64_t *)xmalloc(blockbytes);
  uint64_t *back = (uint64_t *)xmalloc(blockbytes);
  uint32_t bit;
  size_t i;
  int trial;
  printf("[%s] %s\n", __func__, name);
  for (bit = 0; bit <= 64; bit++) {
    const size_t words = lanes * bit;
    uint64_t *ref = (uint64_t *)xmalloc(words * sizeof(uint64_t));
    uint64_t *buf = (uint64_t *)xmalloc(words * sizeof(uint64_t));
    for (trial = 0; trial < 20; trial++) {
      for (i = 0; i < block; i++) {
        in[i] = rng_bits(64);
        masked[i] = in[i] & mask_for(bit);
      }
      ref_pack(masked, block, ref, words, bit, lanes);
      memset(buf, 0x55, words * sizeof(uint64_t));
      pack(in, buf, bit);
      CHECK(memcmp(buf, ref, words * sizeof(uint64_t)) == 0);
      memset(buf, 0x55, words * sizeof(uint64_t));
      packwithoutmask(masked, buf, bit);
      CHECK(memcmp(buf, ref, words * sizeof(uint64_t)) == 0);
      memset(back, 0x55, blockbytes);
      unpack(buf, back, bit);
      CHECK(memcmp(back, masked, blockbytes) == 0);
    }
    /* a single value with "bit" bits, at each position */
    for (i = 0; i < block; i++) {
      memset(in, 0, blockbytes);
      in[i] = bit == 0 ? 0 : UINT64_C(1) << (bit - 1);
      CHECK(maxbits_block(in) == bit);
    }
    free(ref);
    free(buf);
  }
  free(in);
  free(masked);
  free(back);
}

/* simdpack_length_64, simdpack_shortlength_64, simdpackFOR_length_64 */
static void test_length(void) {
  uint32_t bit;
  size_t length, i;
  printf("[%s]\n", __func__);
  for (bit = 0; bit <= 64; bit++) {
    for (length = 0; length <= 400; length += (length < 270 ? 1 : 13)) {
      const size_t bytes = simdpack_compressedbytes_64(length, bit);
      const size_t vectors = bytes / sizeof(__m128i);
      const uint64_t reference = rng_bits(64);
      uint64_t *in = (uint64_t *)xmalloc(length * sizeof(uint64_t));
      uint64_t *shifted = (uint64_t *)xmalloc(length * sizeof(uint64_t));
      uint64_t *back = (uint64_t *)xmalloc(length * sizeof(uint64_t));
      uint64_t *ref = (uint64_t *)xmalloc(bytes);
      __m128i *buf = (__m128i *)xmalloc(bytes);
      CHECK(bytes % sizeof(__m128i) == 0);
      CHECK(vectors == ((length + 1) / 2 * bit + 63) / 64);
      CHECK(simdpackFOR_compressedbytes_64(length, bit) == bytes);
      for (i = 0; i < length; i++) {
        in[i] = rng_bits(bit);
        shifted[i] = in[i] + reference; /* may wrap around */
      }
      ref_pack(in, length, ref, bytes / sizeof(uint64_t), bit, 2);

      CHECK(simdpack_length_64(in, length, buf, bit) == buf + vectors);
      CHECK(memcmp(buf, ref, bytes) == 0);
      CHECK(simdunpack_length_64(buf, length, back, bit) == buf + vectors);
      CHECK(memcmp(back, in, length * sizeof(uint64_t)) == 0);

      memset(buf, 0x55, bytes);
      memset(back, 0x55, length * sizeof(uint64_t));
      CHECK(simdpack_shortlength_64(in, (int)length, buf, bit) ==
            buf + vectors);
      CHECK(memcmp(buf, ref, bytes) == 0);
      CHECK(simdunpack_shortlength_64(buf, (int)length, back, bit) ==
            buf + vectors);
      CHECK(memcmp(back, in, length * sizeof(uint64_t)) == 0);

      memset(buf, 0x55, bytes);
      memset(back, 0x55, length * sizeof(uint64_t));
      CHECK(simdpackFOR_length_64(reference, shifted, length, buf, bit) ==
            buf + vectors);
      CHECK(memcmp(buf, ref, bytes) == 0);
      CHECK(simdunpackFOR_length_64(reference, buf, length, back, bit) ==
            buf + vectors);
      CHECK(memcmp(back, shifted, length * sizeof(uint64_t)) == 0);
      free(in);
      free(shifted);
      free(back);
      free(ref);
      free(buf);
    }
  }
}

static void test_utilities(void) {
  uint32_t bit;
  size_t length, i;
  printf("[%s]\n", __func__);
  for (bit = 0; bit <= 64; bit++) {
    CHECK(bits_64(mask_for(bit)) == bit);
    for (length = 0; length <= 130; length++) {
      const uint64_t init = rng_bits(bit);
      uint64_t *in = (uint64_t *)xmalloc(length * sizeof(uint64_t));
      uint64_t lo = ~UINT64_C(0), hi = 0, acc = 0, accd1 = 0;
      uint64_t minimum, maximum;
      for (i = 0; i < length; i++) {
        /* values close to each other, and around 2^63, half of the time */
        in[i] = length % 2 ? rng_bits(bit)
                           : (UINT64_C(1) << 63) + rng_bits(bit) -
                                 (mask_for(bit) >> 1);
        lo = in[i] < lo ? in[i] : lo;
        hi = in[i] > hi ? in[i] : hi;
        acc |= in[i];
        accd1 |= in[i] - (i == 0 ? init : in[i - 1]);
      }
      CHECK(maxbits_length_64(in, length) == bits_64(acc));
      CHECK(simdmaxbitsd1_length_64(init, in, length) == bits_64(accd1));
      CHECK(simdmin_length_64(in, length) == lo);
      simdmaxmin_length_64(in, length, &minimum, &maximum);
      CHECK(minimum == lo && maximum == hi);
      if (length == SIMDBlockSize) {
        CHECK(maxbits_64(in) == bits_64(acc));
        CHECK(simdmaxbitsd1_64(init, in) == bits_64(accd1));
        CHECK(simdmin_64(in) == lo);
        simdmaxmin_64(in, &minimum, &maximum);
        CHECK(minimum == lo && maximum == hi);
      }
      free(in);
    }
  }
}

/* expected result of a search over sorted values */
static int ref_search(const uint64_t *in, int length, uint64_t key,
                      uint64_t *result) {
  int i;
  for (i = 0; i < length; i++) {
    if (in[i] >= key) {
      *result = in[i];
      return i;
    }
  }
  *result = key + 1;
  return length;
}

/* packing, search, select, scan and updates, over sorted values */
static void test_sorted(int differential) {
  enum { N = SIMDBlockSize };
  uint64_t in[N], other[N], back[N], deltas[N], lanes[2], ref[N];
  __m128i buf[64], offset;
  uint32_t bit;
  int i, k, trial;
  printf("[%s] %s\n", __func__, differential ? "d1" : "FOR");
  for (bit = 0; bit <= 64; bit++) {
    const size_t bytes = bit * sizeof(__m128i);
    /* the sum of the differences must not overflow */
    const uint32_t gapbit = differential ? (bit < 56 ? bit : 56)
                                         : (bit < 7 ? 0 : bit - 7);
    for (trial = 0; trial < 30; trial++) {
      /* the last value must be smaller than 2^64 for the values to be sorted */
      const uint64_t init = rng_bits(!differential && bit == 64 ? 6 : 63);
      uint64_t previous = init;
      for (i = 0; i < N; i++) {
        uint64_t gap = rng_bits(gapbit);
        if (!differential && bit < 7)
          gap = (bit > 0 && i == N / 2); /* a single step */
        in[i] = previous + gap;
        previous = in[i];
      }
      for (i = 0; i < N; i++)
        deltas[i] =
            in[i] - (differential && i > 0 ? in[i - 1] : init);
      ref_pack(deltas, N, ref, 2 * bit, bit, 2);

      memset(buf, 0x55, sizeof(buf));
      if (differential) {
        simdpackwithoutmaskd1_64(init, in, buf, bit);
        CHECK(memcmp(buf, ref, bytes) == 0);
        memset(buf, 0x55, sizeof(buf));
        simdpackd1_64(init, in, buf, bit);
        CHECK(simdmaxbitsd1_64(init, in) <= bit);
      } else {
        simdpackFOR_64(init, in, buf, bit);
      }
      CHECK(memcmp(buf, ref, bytes) == 0);
      for (i = 0; i < (int)(sizeof(buf) - bytes); i++)
        CHECK(((uint8_t *)buf)[bytes + i] == 0x55);
      memset(back, 0x55, sizeof(back));
      if (differential)
        simdunpackd1_64(init, buf, back, bit);
      else
        simdunpackFOR_64(init, buf, back, bit);
      CHECK(memcmp(back, in, sizeof(in)) == 0);

      for (i = 0; i < N; i++)
        CHECK((differential ? simdselectd1_64(init, buf, bit, i)
                            : simdselectFOR_64(init, buf, bit, i)) == in[i]);

      for (k = 0; k < 3 * N + 2; k++) {
        const uint64_t key = k < 3 * N ? in[k / 3] + (uint64_t)(k % 3) - 1
                                       : (k == 3 * N ? 0 : ~UINT64_C(0));
        const int length = k % 2 ? N : (int)(rng() % (N + 1));
        uint64_t result = 12345, expected;
        int position = ref_search(in, length, key, &expected);
        CHECK((differential
                   ? simdsearchwithlengthd1_64(init, buf, bit, length, key,
                                               &result)
                   : simdsearchwithlengthFOR_64(init, buf, bit, length, key,
                                                &result)) == position);
        CHECK(result == expected);
        if (!differential)
          continue;
        lanes[0] = lanes[1] = init;
        memcpy(&offset, lanes, sizeof(offset));
        position = ref_search(in, N, key, &expected);
        CHECK(simdsearchd1_64(&offset, buf, bit, key, &result) == position);
        CHECK(result == expected);
        /* the offset is the last pair decoded */
        memcpy(lanes, &offset, sizeof(offset));
        if (bit != 0) {
          const int row = position == N ? N / 2 - 1 : position / 2;
          CHECK(lanes[0] == in[2 * row] && lanes[1] == in[2 * row + 1]);
        }
      }

      if (differential) {
        lanes[0] = ~init; /* only the last value matters */
        lanes[1] = init;
        memcpy(&offset, lanes, sizeof(offset));
        simdscand1_64(&offset, buf, bit);
        memcpy(lanes, &offset, sizeof(offset));
        CHECK(lanes[0] == in[N - 2] && lanes[1] == in[N - 1]);
      }

      /* change one value */
      k = (int)(rng() % N);
      if (differential) {
        const uint64_t before = k == 0 ? init : in[k - 1];
        const uint64_t value = before + rng_bits(bit);
        const uint64_t change = value - in[k];
        memcpy(other, in, sizeof(in));
        for (i = k; i < N; i++)
          other[i] += change; /* may wrap around */
        simdfastsetd1_64(init, buf, bit, value, k);
        simdunpackd1_64(init, buf, back, bit);
        CHECK(memcmp(back, other, sizeof(in)) == 0);
        simdfastsetd1fromprevious_64(buf, bit, before, in[k], k);
      } else {
        memcpy(other, in, sizeof(in));
        other[k] = init + rng_bits(bit);
        simdfastsetFOR_64(init, buf, bit, other[k], k);
        simdunpackFOR_64(init, buf, back, bit);
        CHECK(memcmp(back, other, sizeof(in)) == 0);
        simdfastsetFOR_64(init, buf, bit, in[k], k);
      }
      CHECK(memcmp(buf, ref, bytes) == 0);
    }
  }
}

/* wrapping differences, masking, and writing a block value by value */
static void test_unsorted(void) {
  enum { N = SIMDBlockSize };
  uint64_t in[N], back[N], expected[N], ref[N];
  __m128i buf[64];
  uint32_t bit;
  int i, trial;
  printf("[%s]\n", __func__);
  for (bit = 0; bit <= 64; bit++) {
    const size_t bytes = bit * sizeof(__m128i);
    for (trial = 0; trial < 20; trial++) {
      const uint64_t init = rng_bits(64);
      uint64_t sum = init;
      for (i = 0; i < N; i++)
        in[i] = rng_bits(64);
      for (i = 0; i < N; i++) {
        sum += (in[i] - (i == 0 ? init : in[i - 1])) & mask_for(bit);
        expected[i] = sum;
      }
      simdpackd1_64(init, in, buf, bit);
      simdunpackd1_64(init, buf, back, bit);
      CHECK(memcmp(back, expected, sizeof(back)) == 0);
      for (i = 0; i < N; i++)
        CHECK(simdselectd1_64(init, buf, bit, i) == expected[i]);

      for (i = 0; i < N; i++)
        expected[i] = in[i] & mask_for(bit);
      ref_pack(expected, N, ref, 2 * bit, bit, 2);
      memset(buf, 0x55, sizeof(buf));
      for (i = 0; i < N; i++)
        simdfastset_64(buf, bit, in[i], i);
      CHECK(memcmp(buf, ref, bytes) == 0);
      for (i = 0; i < (int)(sizeof(buf) - bytes); i++)
        CHECK(((uint8_t *)buf)[bytes + i] == 0x55);
    }
  }
}

int main(void) {
  test_blocks("simd", 2, p128, pw128, u128, maxbits_64);
#ifdef __AVX2__
  test_blocks("avx", 4, p256, pw256, u256, avxmaxbits_64);
#endif
#ifdef __AVX512F__
  test_blocks("avx512", 8, p512, pw512, u512, avx512maxbits_64);
#endif
  test_utilities();
  test_length();
  test_sorted(1);
  test_sorted(0);
  test_unsorted();
  printf("All tests OK!\n");
  return EXIT_SUCCESS;
}
