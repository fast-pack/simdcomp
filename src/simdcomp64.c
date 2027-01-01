/**
 * This code is released under a BSD License.
 *
 * 64-bit integers, 128-bit vectors (SSE2 or NEON). The same source serves both
 * architectures: see the V64 operations below.
 */
#include "simdcomp64.h"
#include <string.h>

#define V64 __m128i
#define V64_LANES 2

#if defined(__aarch64__) || defined(_M_ARM64)

/* __m128i is uint32x4_t, and the 64-bit operations need uint64x2_t */
#define TO64(v) vreinterpretq_u64_u32(v)
#define FROM64(v) vreinterpretq_u32_u64(v)
#define V64_LOAD(p) FROM64(vld1q_u64((const uint64_t *)(p)))
#define V64_STORE(p, v) vst1q_u64((uint64_t *)(p), TO64(v))
#define V64_SET1(x) FROM64(vdupq_n_u64(x))
#define V64_ZERO() vdupq_n_u32(0)
#define V64_AND(a, b) vandq_u32(a, b)
#define V64_OR(a, b) vorrq_u32(a, b)
#define V64_ADD(a, b) FROM64(vaddq_u64(TO64(a), TO64(b)))
#define V64_SUB(a, b) FROM64(vsubq_u64(TO64(a), TO64(b)))
#define V64_SHL(v, n) FROM64(vshlq_n_u64(TO64(v), n))
#define V64_SHR(v, n) FROM64(vshrq_n_u64(TO64(v), n))
/* shifts by a variable n in [0, 64] */
#define V64_SHLV(v, n) FROM64(vshlq_u64(TO64(v), vdupq_n_s64(n)))
#define V64_SHRV(v, n) FROM64(vshlq_u64(TO64(v), vdupq_n_s64(-(int64_t)(n))))
/* (a[1], b[0]) */
#define V64_MIDDLE(a, b) FROM64(vextq_u64(TO64(a), TO64(b), 1))
/* (a[1], a[1]) */
#define V64_DUPHIGH(a) FROM64(vdupq_laneq_u64(TO64(a), 1))
#define V64_MIN(a, b)                                                          \
  FROM64(vbslq_u64(vcltq_u64(TO64(a), TO64(b)), TO64(a), TO64(b)))
#define V64_MAX(a, b)                                                          \
  FROM64(vbslq_u64(vcltq_u64(TO64(a), TO64(b)), TO64(b), TO64(a)))

/* bit i is set if a[i] < b[i] (unsigned) */
static SIMDCOMP_ALWAYS_INLINE int v64_ltmask(V64 a, V64 b) {
  const uint64x2_t lt = vcltq_u64(TO64(a), TO64(b));
  return (int)((vgetq_lane_u64(lt, 0) & 1) | (vgetq_lane_u64(lt, 1) & 2));
}

#else /* SSE2 */

#define V64_LOAD(p) _mm_loadu_si128((const __m128i *)(p))
#define V64_STORE(p, v) _mm_storeu_si128((__m128i *)(p), v)
#define V64_SET1(x) _mm_set1_epi64x((long long)(x))
#define V64_ZERO() _mm_setzero_si128()
#define V64_AND(a, b) _mm_and_si128(a, b)
#define V64_OR(a, b) _mm_or_si128(a, b)
#define V64_ADD(a, b) _mm_add_epi64(a, b)
#define V64_SUB(a, b) _mm_sub_epi64(a, b)
#define V64_SHL(v, n) _mm_slli_epi64(v, n)
#define V64_SHR(v, n) _mm_srli_epi64(v, n)
/* shifts by a variable n in [0, 64] */
#define V64_SHLV(v, n) _mm_sll_epi64(v, _mm_cvtsi32_si128((int)(n)))
#define V64_SHRV(v, n) _mm_srl_epi64(v, _mm_cvtsi32_si128((int)(n)))
/* (a[1], b[0]) */
#define V64_MIDDLE(a, b)                                                       \
  _mm_castpd_si128(_mm_shuffle_pd(_mm_castsi128_pd(a), _mm_castsi128_pd(b), 1))
/* (a[1], a[1]) */
#define V64_DUPHIGH(a) _mm_unpackhi_epi64(a, a)

/* SSE2 lacks 64-bit comparisons. The most significant bit of each lane of the
 * result is set if a < b (unsigned): it is the borrow of a - b. */
static SIMDCOMP_ALWAYS_INLINE V64 v64_borrow(V64 a, V64 b) {
  return _mm_or_si128(
      _mm_andnot_si128(a, b),
      _mm_andnot_si128(_mm_xor_si128(a, b), _mm_sub_epi64(a, b)));
}

/* bit i is set if a[i] < b[i] (unsigned) */
static SIMDCOMP_ALWAYS_INLINE int v64_ltmask(V64 a, V64 b) {
  return _mm_movemask_pd(_mm_castsi128_pd(v64_borrow(a, b)));
}

/* all ones in the lanes where a < b (unsigned) */
static SIMDCOMP_ALWAYS_INLINE V64 v64_lt(V64 a, V64 b) {
  return _mm_shuffle_epi32(_mm_srai_epi32(v64_borrow(a, b), 31),
                           _MM_SHUFFLE(3, 3, 1, 1));
}

static SIMDCOMP_ALWAYS_INLINE V64 v64_select(V64 m, V64 a, V64 b) {
  return _mm_or_si128(_mm_and_si128(m, a), _mm_andnot_si128(m, b));
}

#define V64_MIN(a, b) v64_select(v64_lt(a, b), a, b)
#define V64_MAX(a, b) v64_select(v64_lt(a, b), b, a)

#endif

#include "kernels64.h"

/* differences between curr and the previous values, prev is the previous row */
#define DELTA64(curr, prev) V64_SUB(curr, V64_MIDDLE(prev, curr))

/* inverse of DELTA64 */
static SIMDCOMP_ALWAYS_INLINE V64 v64_prefixsum(V64 curr, V64 prev) {
  return V64_ADD(V64_ADD(curr, V64_MIDDLE(V64_ZERO(), curr)),
                 V64_DUPHIGH(prev));
}

/***
 * Differential coding and frame-of-reference kernels. In the former case,
 * "offset" is the previous row, in the latter case it is the reference.
 */
#define PACKD1_STEP64(B, i)                                                    \
  {                                                                            \
    const V64 curr = V64_LOAD(in + V64_LANES * (i));                           \
    const V64 v = DELTA64(curr, offset);                                       \
    offset = curr;                                                             \
    PACK_ROW64(B, i, v)                                                        \
  }
#define PACKMASKD1_STEP64(B, i)                                                \
  {                                                                            \
    const V64 curr = V64_LOAD(in + V64_LANES * (i));                           \
    const V64 v = V64_AND(DELTA64(curr, offset), mask);                        \
    offset = curr;                                                             \
    PACK_ROW64(B, i, v)                                                        \
  }
#define PACKFOR_STEP64(B, i)                                                   \
  {                                                                            \
    const V64 v = V64_SUB(V64_LOAD(in + V64_LANES * (i)), offset);             \
    PACK_ROW64(B, i, v)                                                        \
  }
#define UNPACKD1_STEP64(B, i)                                                  \
  {                                                                            \
    V64 v;                                                                     \
    UNPACK_ROW64(B, i, v)                                                      \
    offset = v64_prefixsum(v, offset);                                         \
    V64_STORE(out + V64_LANES * (i), offset);                                  \
  }
#define UNPACKFOR_STEP64(B, i)                                                 \
  {                                                                            \
    V64 v;                                                                     \
    UNPACK_ROW64(B, i, v)                                                      \
    V64_STORE(out + V64_LANES * (i), V64_ADD(v, offset));                      \
  }
/* Adds up the differences of the rows before the one we want. */
#define SUMD1_STEP64(B, i)                                                     \
  {                                                                            \
    V64 v;                                                                     \
    UNPACK_ROW64(B, i, v)                                                      \
    if ((i) == row)                                                            \
      return v64_finishsum(sum, v, offset);                                    \
    sum = V64_ADD(sum, v);                                                     \
  }
#define SEARCHD1_STEP64(B, i)                                                  \
  {                                                                            \
    V64 v;                                                                     \
    int lower;                                                                 \
    UNPACK_ROW64(B, i, v)                                                      \
    offset = v64_prefixsum(v, offset);                                         \
    lower = v64_ltmask(offset, keys);                                          \
    if (lower != 3) {                                                          \
      *initOffset = offset;                                                    \
      return 2 * (i) + (lower & 1);                                            \
    }                                                                          \
    if (2 * (i) + 2 >= length)                                                 \
      break;                                                                   \
  }

/* Decodes a row given the sum (per lane) of the rows between it and offset. */
static SIMDCOMP_ALWAYS_INLINE V64 v64_finishsum(V64 sum, V64 v, V64 offset) {
  return v64_prefixsum(
      v, V64_ADD(V64_ADD(sum, V64_MIDDLE(sum, sum)), V64_DUPHIGH(offset)));
}

#define DEFINE_PACKD1_64(B)                                                    \
  static void packd1_64_##B(V64 offset, const uint64_t *in, V64 *out) {        \
    V64 word;                                                                  \
    ROWS64(PACKD1_STEP64, B)                                                   \
  }
#define DEFINE_PACKMASKD1_64(B)                                                \
  static void packmaskd1_64_##B(V64 offset, const uint64_t *in, V64 *out) {    \
    const V64 mask = V64_SET1(MASK64(B));                                      \
    V64 word;                                                                  \
    ROWS64(PACKMASKD1_STEP64, B)                                               \
  }
#define DEFINE_PACKFOR_64(B)                                                   \
  static void packFOR_64_##B(V64 offset, const uint64_t *in, V64 *out) {       \
    V64 word;                                                                  \
    ROWS64(PACKFOR_STEP64, B)                                                  \
  }
#define DEFINE_UNPACKD1_64(B)                                                  \
  static void unpackd1_64_##B(V64 offset, const V64 *in, uint64_t *out) {      \
    const V64 mask = V64_SET1(MASK64(B));                                      \
    V64 word;                                                                  \
    (void)mask;                                                                \
    ROWS64(UNPACKD1_STEP64, B)                                                 \
  }
#define DEFINE_UNPACKFOR_64(B)                                                 \
  static void unpackFOR_64_##B(V64 offset, const V64 *in, uint64_t *out) {     \
    const V64 mask = V64_SET1(MASK64(B));                                      \
    V64 word;                                                                  \
    (void)mask;                                                                \
    ROWS64(UNPACKFOR_STEP64, B)                                                \
  }
/* decodes the specified row, 0 <= row < 64 */
#define DEFINE_ROWD1_64(B)                                                     \
  static V64 rowd1_64_##B(V64 offset, const V64 *in, int row) {                \
    const V64 mask = V64_SET1(MASK64(B));                                      \
    V64 sum = V64_ZERO();                                                      \
    V64 word;                                                                  \
    (void)mask;                                                                \
    ROWS64(SUMD1_STEP64, B)                                                    \
    return sum; /* unreachable */                                              \
  }
/* Returns the position of the first value >= key among the rows covering the
 * first length values, or 128. Sets *initOffset to the last row decoded. */
#define DEFINE_SEARCHD1_64(B)                                                  \
  static int searchd1_64_##B(V64 *initOffset, const V64 *in, int length,       \
                             uint64_t key) {                                   \
    const V64 mask = V64_SET1(MASK64(B));                                      \
    const V64 keys = V64_SET1(key);                                            \
    V64 offset = *initOffset;                                                  \
    V64 word;                                                                  \
    (void)mask;                                                                \
    do {                                                                       \
      ROWS64(SEARCHD1_STEP64, B)                                               \
    } while (0);                                                               \
    *initOffset = offset;                                                      \
    return SIMDBlockSize;                                                      \
  }

WIDTHS64(DEFINE_PACKD1_64)
WIDTHS64(DEFINE_PACKMASKD1_64)
WIDTHS64(DEFINE_PACKFOR_64)
WIDTHS64(DEFINE_UNPACKD1_64)
WIDTHS64(DEFINE_UNPACKFOR_64)
WIDTHS64(DEFINE_ROWD1_64)
WIDTHS64(DEFINE_SEARCHD1_64)

typedef void (*packoffset64_fn)(V64 offset, const uint64_t *in, V64 *out);
typedef void (*unpackoffset64_fn)(V64 offset, const V64 *in, uint64_t *out);
typedef V64 (*row64_fn)(V64 offset, const V64 *in, int row);
typedef int (*search64_fn)(V64 *initOffset, const V64 *in, int length,
                           uint64_t key);

/* The functions for a bit width of B are at index B - 1. */
#define PACKD1_64_ENTRY(B) packd1_64_##B,
#define PACKMASKD1_64_ENTRY(B) packmaskd1_64_##B,
#define PACKFOR_64_ENTRY(B) packFOR_64_##B,
#define UNPACKD1_64_ENTRY(B) unpackd1_64_##B,
#define UNPACKFOR_64_ENTRY(B) unpackFOR_64_##B,
#define ROWD1_64_ENTRY(B) rowd1_64_##B,
#define SEARCHD1_64_ENTRY(B) searchd1_64_##B,
static const packoffset64_fn packd1_64_table[] = {WIDTHS64(PACKD1_64_ENTRY)};
static const packoffset64_fn packmaskd1_64_table[] = {
    WIDTHS64(PACKMASKD1_64_ENTRY)};
static const packoffset64_fn packFOR_64_table[] = {WIDTHS64(PACKFOR_64_ENTRY)};
static const unpackoffset64_fn unpackd1_64_table[] = {
    WIDTHS64(UNPACKD1_64_ENTRY)};
static const unpackoffset64_fn unpackFOR_64_table[] = {
    WIDTHS64(UNPACKFOR_64_ENTRY)};
static const row64_fn rowd1_64_table[] = {WIDTHS64(ROWD1_64_ENTRY)};
static const search64_fn searchd1_64_table[] = {WIDTHS64(SEARCHD1_64_ENTRY)};

static void fill64(uint64_t *out, size_t length, uint64_t value) {
  size_t k;
  for (k = 0; k < length; ++k)
    out[k] = value;
}

/***
 * Utilities
 */
uint32_t bits_64(const uint64_t v) {
#ifdef _MSC_VER
  const uint32_t high = (uint32_t)(v >> 32);
  return high != 0 ? 32 + bits(high) : bits((uint32_t)v);
#else
  return v == 0 ? 0 : 64 - __builtin_clzll(v);
#endif
}

static uint32_t v64_bits(V64 accumulator) {
  uint64_t lanes[2];
  V64_STORE(lanes, accumulator);
  return bits_64(lanes[0] | lanes[1]);
}

uint32_t maxbits_length_64(const uint64_t *in, size_t length) {
  V64 accumulator = V64_ZERO();
  size_t k;
  for (k = 0; k + 2 <= length; k += 2)
    accumulator = V64_OR(accumulator, V64_LOAD(in + k));
  if (k < length)
    accumulator = V64_OR(accumulator, V64_SET1(in[k]));
  return v64_bits(accumulator);
}

uint32_t maxbits_64(const uint64_t *begin) {
  return maxbits_length_64(begin, SIMDBlockSize);
}

uint64_t simdmin_length_64(const uint64_t *in, size_t length) {
  V64 accumulator = V64_SET1(~(uint64_t)0);
  uint64_t lanes[2];
  size_t k;
  for (k = 0; k + 2 <= length; k += 2) {
    const V64 v = V64_LOAD(in + k);
    accumulator = V64_MIN(accumulator, v);
  }
  if (k < length) {
    const V64 v = V64_SET1(in[k]);
    accumulator = V64_MIN(accumulator, v);
  }
  V64_STORE(lanes, accumulator);
  return lanes[0] < lanes[1] ? lanes[0] : lanes[1];
}

uint64_t simdmin_64(const uint64_t *in) {
  return simdmin_length_64(in, SIMDBlockSize);
}

void simdmaxmin_length_64(const uint64_t *in, size_t length, uint64_t *getmin,
                          uint64_t *getmax) {
  V64 minaccumulator = V64_SET1(~(uint64_t)0);
  V64 maxaccumulator = V64_ZERO();
  uint64_t lanes[2];
  size_t k;
  for (k = 0; k + 2 <= length; k += 2) {
    const V64 v = V64_LOAD(in + k);
    minaccumulator = V64_MIN(minaccumulator, v);
    maxaccumulator = V64_MAX(maxaccumulator, v);
  }
  if (k < length) {
    const V64 v = V64_SET1(in[k]);
    minaccumulator = V64_MIN(minaccumulator, v);
    maxaccumulator = V64_MAX(maxaccumulator, v);
  }
  V64_STORE(lanes, minaccumulator);
  *getmin = lanes[0] < lanes[1] ? lanes[0] : lanes[1];
  V64_STORE(lanes, maxaccumulator);
  *getmax = lanes[0] > lanes[1] ? lanes[0] : lanes[1];
}

void simdmaxmin_64(const uint64_t *in, uint64_t *getmin, uint64_t *getmax) {
  simdmaxmin_length_64(in, SIMDBlockSize, getmin, getmax);
}

uint32_t simdmaxbitsd1_length_64(uint64_t initvalue, const uint64_t *in,
                                 size_t length) {
  V64 offset = V64_SET1(initvalue);
  V64 accumulator = V64_ZERO();
  size_t k;
  for (k = 0; k + 2 <= length; k += 2) {
    const V64 curr = V64_LOAD(in + k);
    accumulator = V64_OR(accumulator, DELTA64(curr, offset));
    offset = curr;
  }
  if (k < length)
    accumulator = V64_OR(
        accumulator, V64_SUB(V64_SET1(in[k]), V64_DUPHIGH(offset)));
  return v64_bits(accumulator);
}

uint32_t simdmaxbitsd1_64(uint64_t initvalue, const uint64_t *in) {
  return simdmaxbitsd1_length_64(initvalue, in, SIMDBlockSize);
}

/***
 * Binary packing
 */
void simdpack_64(const uint64_t *in, __m128i *out, const uint32_t bit) {
  if (bit != 0 && bit <= 64)
    packmask64_table[bit - 1](in, out);
}

void simdpackwithoutmask_64(const uint64_t *in, __m128i *out,
                            const uint32_t bit) {
  if (bit != 0 && bit <= 64)
    pack64_table[bit - 1](in, out);
}

void simdunpack_64(const __m128i *in, uint64_t *out, const uint32_t bit) {
  if (bit == 0)
    memset(out, 0, SIMDBlockSize * sizeof(uint64_t));
  else if (bit <= 64)
    unpack64_table[bit - 1](in, out);
}

size_t simdpack_compressedbytes_64(size_t length, const uint32_t bit) {
  const size_t rows = length / 2 + length % 2;
  /* 64 rows use exactly "bit" vectors */
  return (rows / 64 * bit + (rows % 64 * bit + 63) / 64) * sizeof(__m128i);
}

/* Packs the differences between the first length values and initvalue, for any
 * length and 1 <= bit <= 64. */
static __m128i *packtail64(uint64_t initvalue, const uint64_t *in,
                           size_t length, __m128i *out, const uint32_t bit) {
  const V64 offset = V64_SET1(initvalue);
  V64 word = V64_ZERO();
  uint32_t shift = 0;
  size_t k;
  for (k = 0; k < length; k += 2) {
    V64 v;
    if (k + 1 < length) {
      v = V64_LOAD(in + k);
    } else {
      uint64_t buffer[2];
      buffer[0] = in[k];
      buffer[1] = initvalue; /* padding */
      v = V64_LOAD(buffer);
    }
    v = V64_SUB(v, offset);
    word = V64_OR(word, V64_SHLV(v, shift));
    shift += bit;
    if (shift >= 64) {
      V64_STORE(out++, word);
      shift -= 64;
      /* the remaining "shift" bits of v */
      word = shift == 0 ? V64_ZERO() : V64_SHRV(v, bit - shift);
    }
  }
  if (shift != 0)
    V64_STORE(out++, word);
  return out;
}

/* inverse of packtail64 */
static const __m128i *unpacktail64(uint64_t initvalue, const __m128i *in,
                                   size_t length, uint64_t *out,
                                   const uint32_t bit) {
  const V64 offset = V64_SET1(initvalue);
  const V64 mask = V64_SET1(MASK64(bit));
  V64 word = V64_ZERO();
  uint32_t shift = 64; /* how many bits of word were consumed */
  size_t k;
  for (k = 0; k < length; k += 2) {
    V64 v = V64_SHRV(word, shift);
    if (shift + bit > 64) {
      word = V64_LOAD(in++);
      v = V64_OR(v, V64_SHLV(word, 64 - shift));
      shift = shift + bit - 64;
    } else {
      shift += bit;
    }
    v = V64_ADD(V64_AND(v, mask), offset);
    if (k + 1 < length) {
      V64_STORE(out + k, v);
    } else {
      uint64_t buffer[2];
      V64_STORE(buffer, v);
      out[k] = buffer[0];
    }
  }
  return in;
}

__m128i *simdpack_shortlength_64(const uint64_t *in, int length, __m128i *out,
                                 const uint32_t bit) {
  if (length <= 0 || bit == 0 || bit > 64)
    return out;
  return packtail64(0, in, (size_t)length, out, bit);
}

const __m128i *simdunpack_shortlength_64(const __m128i *in, int length,
                                         uint64_t *out, const uint32_t bit) {
  if (length <= 0 || bit > 64)
    return in;
  if (bit == 0) {
    memset(out, 0, (size_t)length * sizeof(uint64_t));
    return in;
  }
  return unpacktail64(0, in, (size_t)length, out, bit);
}

__m128i *simdpack_length_64(const uint64_t *in, size_t length, __m128i *out,
                            const uint32_t bit) {
  size_t k;
  if (bit == 0 || bit > 64)
    return out;
  for (k = 0; k < length / SIMDBlockSize; ++k) {
    pack64_table[bit - 1](in, out);
    in += SIMDBlockSize;
    out += bit;
  }
  return packtail64(0, in, length % SIMDBlockSize, out, bit);
}

const __m128i *simdunpack_length_64(const __m128i *in, size_t length,
                                    uint64_t *out, const uint32_t bit) {
  size_t k;
  if (bit > 64)
    return in;
  if (bit == 0) {
    memset(out, 0, length * sizeof(uint64_t));
    return in;
  }
  for (k = 0; k < length / SIMDBlockSize; ++k) {
    unpack64_table[bit - 1](in, out);
    out += SIMDBlockSize;
    in += bit;
  }
  return unpacktail64(0, in, length % SIMDBlockSize, out, bit);
}

void simdfastset_64(__m128i *in, uint32_t bit, uint64_t value, size_t index) {
  uint64_t *words = (uint64_t *)in + index % 2; /* two interleaved lanes */
  const size_t position = index / 2 * bit;      /* in bits, within the lane */
  const uint32_t shift = (uint32_t)(position % 64);
  uint64_t mask;
  if (bit == 0 || bit > 64)
    return;
  mask = MASK64(bit);
  value &= mask;
  words += position / 64 * 2;
  words[0] = (words[0] & ~(mask << shift)) | (value << shift);
  if (shift + bit > 64) /* implies shift > 0 */
    words[2] = (words[2] & ~(mask >> (64 - shift))) | (value >> (64 - shift));
}

/***
 * Frame-of-reference
 */
void simdpackFOR_64(uint64_t initvalue, const uint64_t *in, __m128i *out,
                    const uint32_t bit) {
  if (bit != 0 && bit <= 64)
    packFOR_64_table[bit - 1](V64_SET1(initvalue), in, out);
}

void simdunpackFOR_64(uint64_t initvalue, const __m128i *in, uint64_t *out,
                      const uint32_t bit) {
  if (bit == 0)
    fill64(out, SIMDBlockSize, initvalue);
  else if (bit <= 64)
    unpackFOR_64_table[bit - 1](V64_SET1(initvalue), in, out);
}

size_t simdpackFOR_compressedbytes_64(size_t length, const uint32_t bit) {
  return simdpack_compressedbytes_64(length, bit);
}

__m128i *simdpackFOR_length_64(uint64_t initvalue, const uint64_t *in,
                               size_t length, __m128i *out,
                               const uint32_t bit) {
  size_t k;
  if (bit == 0 || bit > 64)
    return out;
  for (k = 0; k < length / SIMDBlockSize; ++k) {
    simdpackFOR_64(initvalue, in, out, bit);
    in += SIMDBlockSize;
    out += bit;
  }
  return packtail64(initvalue, in, length % SIMDBlockSize, out, bit);
}

const __m128i *simdunpackFOR_length_64(uint64_t initvalue, const __m128i *in,
                                       size_t length, uint64_t *out,
                                       const uint32_t bit) {
  size_t k;
  if (bit > 64)
    return in;
  if (bit == 0) {
    fill64(out, length, initvalue);
    return in;
  }
  for (k = 0; k < length / SIMDBlockSize; ++k) {
    simdunpackFOR_64(initvalue, in, out, bit);
    out += SIMDBlockSize;
    in += bit;
  }
  return unpacktail64(initvalue, in, length % SIMDBlockSize, out, bit);
}

uint64_t simdselectFOR_64(uint64_t initvalue, const __m128i *in, uint32_t bit,
                          int slot) {
  const uint64_t *words = (const uint64_t *)in + slot % 2;
  const size_t position = (size_t)(slot / 2) * bit;
  const uint32_t shift = (uint32_t)(position % 64);
  uint64_t value;
  if (bit == 0 || bit > 64)
    return initvalue;
  words += position / 64 * 2;
  value = words[0] >> shift;
  if (shift + bit > 64) /* implies shift > 0 */
    value |= words[2] << (64 - shift);
  return initvalue + (value & MASK64(bit));
}

void simdfastsetFOR_64(uint64_t initvalue, __m128i *in, uint32_t bit,
                       uint64_t value, size_t index) {
  simdfastset_64(in, bit, value - initvalue, index);
}

int simdsearchwithlengthFOR_64(uint64_t initvalue, const __m128i *in,
                               uint32_t bit, int length, uint64_t key,
                               uint64_t *presult) {
  int count = length;
  int begin = 0;
  *presult = key + 1;
  while (count > 0) {
    const int step = count / 2;
    const uint64_t value = simdselectFOR_64(initvalue, in, bit, begin + step);
    if (value < key) {
      begin += step + 1;
      count -= step + 1;
    } else {
      *presult = value; /* best candidate so far */
      count = step;
    }
  }
  return begin;
}

/***
 * Differential coding
 */
void simdpackd1_64(uint64_t initvalue, const uint64_t *in, __m128i *out,
                   const uint32_t bit) {
  if (bit != 0 && bit <= 64)
    packmaskd1_64_table[bit - 1](V64_SET1(initvalue), in, out);
}

void simdpackwithoutmaskd1_64(uint64_t initvalue, const uint64_t *in,
                              __m128i *out, const uint32_t bit) {
  if (bit != 0 && bit <= 64)
    packd1_64_table[bit - 1](V64_SET1(initvalue), in, out);
}

void simdunpackd1_64(uint64_t initvalue, const __m128i *in, uint64_t *out,
                     const uint32_t bit) {
  if (bit == 0)
    fill64(out, SIMDBlockSize, initvalue);
  else if (bit <= 64)
    unpackd1_64_table[bit - 1](V64_SET1(initvalue), in, out);
}

static int searchd1_64(__m128i *initOffset, const __m128i *in, uint32_t bit,
                       int length, uint64_t key, uint64_t *presult) {
  uint64_t lanes[2];
  int position = SIMDBlockSize;
  if (length > 0 && bit <= 64) {
    if (bit == 0) {
      *initOffset = V64_DUPHIGH(*initOffset); /* all values are the same */
      if (v64_ltmask(*initOffset, V64_SET1(key)) == 0)
        position = 0;
    } else {
      position = searchd1_64_table[bit - 1](initOffset, in, length, key);
    }
  }
  if (position >= length) { /* includes matches beyond the end */
    *presult = key + 1;
    return length;
  }
  V64_STORE(lanes, *initOffset);
  *presult = lanes[position % 2];
  return position;
}

int simdsearchd1_64(__m128i *initOffset, const __m128i *in, uint32_t bit,
                    uint64_t key, uint64_t *presult) {
  return searchd1_64(initOffset, in, bit, SIMDBlockSize, key, presult);
}

int simdsearchwithlengthd1_64(uint64_t initvalue, const __m128i *in,
                              uint32_t bit, int length, uint64_t key,
                              uint64_t *presult) {
  __m128i initOffset = V64_SET1(initvalue);
  return searchd1_64(&initOffset, in, bit, length, key, presult);
}

uint64_t simdselectd1_64(uint64_t initvalue, const __m128i *in, uint32_t bit,
                         int slot) {
  uint64_t lanes[2];
  if (bit == 0 || bit > 64)
    return initvalue;
  V64_STORE(lanes,
            rowd1_64_table[bit - 1](V64_SET1(initvalue), in, slot / 2));
  return lanes[slot % 2];
}

void simdfastsetd1fromprevious_64(__m128i *in, uint32_t bit,
                                  uint64_t previousvalue, uint64_t value,
                                  size_t index) {
  simdfastset_64(in, bit, value - previousvalue, index);
}

void simdfastsetd1_64(uint64_t initvalue, __m128i *in, uint32_t bit,
                      uint64_t value, size_t index) {
  const uint64_t previousvalue =
      index == 0 ? initvalue
                 : simdselectd1_64(initvalue, in, bit, (int)index - 1);
  simdfastsetd1fromprevious_64(in, bit, previousvalue, value, index);
}

void simdscand1_64(__m128i *initOffset, const __m128i *in, uint32_t bit) {
  if (bit == 0)
    *initOffset = V64_DUPHIGH(*initOffset);
  else if (bit <= 64)
    *initOffset =
        rowd1_64_table[bit - 1](*initOffset, in, SIMDBlockSize / 2 - 1);
}
