/**
 * This code is released under a BSD License.
 *
 * Private header: unrolled packing and unpacking kernels for 64-bit integers.
 *
 * The including file provides the vector type and its operations:
 *   V64, V64_LOAD(p), V64_STORE(p, v), V64_SET1(x), V64_ZERO(), V64_AND(a, b),
 *   V64_OR(a, b), V64_ADD(a, b), V64_SUB(a, b),
 *   V64_SHL(v, n) for a constant n in [0, 63],
 *   V64_SHR(v, n) for a constant n in [1, 64] (a shift by 64 gives zero),
 * and V64_LANES, the number of 64-bit integers per vector.
 *
 * A block has 64 rows of V64_LANES integers. With B bits per integer, row i
 * starts at bit B * i of each lane. All positions are compile-time constants.
 */
#ifndef SIMDCOMP_KERNELS64_H_
#define SIMDCOMP_KERNELS64_H_

/* M(B, 0) M(B, 1) ... M(B, 63) */
#define ROWS64(M, B)                                                           \
  M(B, 0) M(B, 1) M(B, 2) M(B, 3) M(B, 4) M(B, 5) M(B, 6) M(B, 7)              \
  M(B, 8) M(B, 9) M(B, 10) M(B, 11) M(B, 12) M(B, 13) M(B, 14) M(B, 15)        \
  M(B, 16) M(B, 17) M(B, 18) M(B, 19) M(B, 20) M(B, 21) M(B, 22) M(B, 23)      \
  M(B, 24) M(B, 25) M(B, 26) M(B, 27) M(B, 28) M(B, 29) M(B, 30) M(B, 31)      \
  M(B, 32) M(B, 33) M(B, 34) M(B, 35) M(B, 36) M(B, 37) M(B, 38) M(B, 39)      \
  M(B, 40) M(B, 41) M(B, 42) M(B, 43) M(B, 44) M(B, 45) M(B, 46) M(B, 47)      \
  M(B, 48) M(B, 49) M(B, 50) M(B, 51) M(B, 52) M(B, 53) M(B, 54) M(B, 55)      \
  M(B, 56) M(B, 57) M(B, 58) M(B, 59) M(B, 60) M(B, 61) M(B, 62) M(B, 63)

/* F(1) F(2) ... F(64) */
#define WIDTHS64(F)                                                            \
  F(1) F(2) F(3) F(4) F(5) F(6) F(7) F(8) F(9) F(10) F(11) F(12) F(13) F(14)   \
  F(15) F(16) F(17) F(18) F(19) F(20) F(21) F(22) F(23) F(24) F(25) F(26)      \
  F(27) F(28) F(29) F(30) F(31) F(32) F(33) F(34) F(35) F(36) F(37) F(38)      \
  F(39) F(40) F(41) F(42) F(43) F(44) F(45) F(46) F(47) F(48) F(49) F(50)      \
  F(51) F(52) F(53) F(54) F(55) F(56) F(57) F(58) F(59) F(60) F(61) F(62)      \
  F(63) F(64)

/* the B least significant bits, 1 <= B <= 64 */
#define MASK64(B) ((~(uint64_t)0) >> (64 - (B)))

/* Packs v, the value of row i, in the accumulator "word". */
#define PACK_ROW64(B, i, v)                                                    \
  {                                                                            \
    enum { shift = ((B) * (i)) % 64, end = shift + (B) };                      \
    word = (shift == 0) ? (v) : V64_OR(word, V64_SHL(v, shift));               \
    if (end >= 64) {                                                           \
      V64_STORE(out + ((B) * (i)) / 64, word);                                 \
      if (end > 64)                                                            \
        word = V64_SHR(v, 64 - shift);                                         \
    }                                                                          \
  }

/* Sets v to the value of row i. "word" is the current input vector. */
#define UNPACK_ROW64(B, i, v)                                                  \
  {                                                                            \
    enum { shift = ((B) * (i)) % 64, end = shift + (B) };                      \
    if (shift == 0)                                                            \
      word = V64_LOAD(in + ((B) * (i)) / 64);                                  \
    v = (shift == 0) ? word : V64_SHR(word, shift ? shift : 1);                \
    if (end > 64) {                                                            \
      word = V64_LOAD(in + ((B) * (i)) / 64 + (end > 64));                     \
      v = V64_OR(v, V64_SHL(word, (64 - shift) % 64));                         \
    }                                                                          \
    if (end != 64)                                                             \
      v = V64_AND(v, mask);                                                    \
  }

/* plain packing, with and without mask, and unpacking */
#define PACK_STEP64(B, i)                                                      \
  {                                                                            \
    const V64 v = V64_LOAD(in + V64_LANES * (i));                              \
    PACK_ROW64(B, i, v)                                                        \
  }
#define PACKMASK_STEP64(B, i)                                                  \
  {                                                                            \
    const V64 v = V64_AND(V64_LOAD(in + V64_LANES * (i)), mask);               \
    PACK_ROW64(B, i, v)                                                        \
  }
#define UNPACK_STEP64(B, i)                                                    \
  {                                                                            \
    V64 v;                                                                     \
    UNPACK_ROW64(B, i, v)                                                      \
    V64_STORE(out + V64_LANES * (i), v);                                       \
  }

#define DEFINE_PACK64(B)                                                       \
  static void pack64_##B(const uint64_t *in, V64 *out) {                       \
    V64 word;                                                                  \
    ROWS64(PACK_STEP64, B)                                                     \
  }
#define DEFINE_PACKMASK64(B)                                                   \
  static void packmask64_##B(const uint64_t *in, V64 *out) {                   \
    const V64 mask = V64_SET1(MASK64(B));                                      \
    V64 word;                                                                  \
    ROWS64(PACKMASK_STEP64, B)                                                 \
  }
#define DEFINE_UNPACK64(B)                                                     \
  static void unpack64_##B(const V64 *in, uint64_t *out) {                     \
    const V64 mask = V64_SET1(MASK64(B));                                      \
    V64 word;                                                                  \
    (void)mask;                                                                \
    ROWS64(UNPACK_STEP64, B)                                                   \
  }

WIDTHS64(DEFINE_PACK64)
WIDTHS64(DEFINE_PACKMASK64)
WIDTHS64(DEFINE_UNPACK64)

typedef void (*pack64_fn)(const uint64_t *in, V64 *out);
typedef void (*unpack64_fn)(const V64 *in, uint64_t *out);

/* The functions for a bit width of B are at index B - 1. */
#define PACK64_ENTRY(B) pack64_##B,
#define PACKMASK64_ENTRY(B) packmask64_##B,
#define UNPACK64_ENTRY(B) unpack64_##B,
static const pack64_fn pack64_table[] = {WIDTHS64(PACK64_ENTRY)};
static const pack64_fn packmask64_table[] = {WIDTHS64(PACKMASK64_ENTRY)};
static const unpack64_fn unpack64_table[] = {WIDTHS64(UNPACK64_ENTRY)};

#endif /* SIMDCOMP_KERNELS64_H_ */
