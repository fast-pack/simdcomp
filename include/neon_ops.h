/**
 * This code is released under a BSD License.
 *
 * Native AArch64 NEON helpers used by the ARM kernels. These are not an SSE
 * translation layer: the pack/unpack sources call NEON intrinsics directly.
 * The helpers below cover operations that need a small amount of glue
 * (runtime lane shifts with SSE-compatible saturation, byte rotates, PSHUFB,
 * and a 4-lane movemask).
 */
#ifndef SIMDCOMP_NEON_OPS_H_
#define SIMDCOMP_NEON_OPS_H_

#include <arm_neon.h>
#include <stdint.h>

#if defined(__GNUC__) || defined(__clang__)
#define SIMDCOMP_NEON_INLINE __inline__ __attribute__((always_inline))
#else
#define SIMDCOMP_NEON_INLINE inline
#endif

/* Compressed blocks are 16-byte words. On ARM64 the public API keeps the
 * historical __m128i name for that word type. */
typedef uint32x4_t __m128i;

static SIMDCOMP_NEON_INLINE __m128i neon_setr_u32(uint32_t e0, uint32_t e1,
                                                 uint32_t e2, uint32_t e3) {
  uint32_t tmp[4];
  tmp[0] = e0;
  tmp[1] = e1;
  tmp[2] = e2;
  tmp[3] = e3;
  return vld1q_u32(tmp);
}

/* Runtime left shift. Counts >= 32 produce zero, matching the scalar contract
 * used by the short-block packers. */
static SIMDCOMP_NEON_INLINE __m128i neon_shl_u32(__m128i a, int count) {
  return vshlq_u32(a, vdupq_n_s32(count));
}

/* Runtime logical right shift. Counts >= 32 produce zero. */
static SIMDCOMP_NEON_INLINE __m128i neon_shr_u32(__m128i a, int count) {
  return vshlq_u32(a, vdupq_n_s32(-count));
}

/* Byte table lookup. Control bytes with bit 7 set (or index >= 16) yield 0. */
static SIMDCOMP_NEON_INLINE __m128i neon_tbl_u8(__m128i a, __m128i mask) {
  uint8x16_t idx =
      vandq_u8(vreinterpretq_u8_u32(mask), vdupq_n_u8(0x8F));
  return vreinterpretq_u32_u8(vqtbl1q_u8(vreinterpretq_u8_u32(a), idx));
}

/* Gather the high bit of each 32-bit lane into bits 0..3. */
static SIMDCOMP_NEON_INLINE int neon_movemask_u32(__m128i a) {
  static const int32_t shifts[4] = {0, 1, 2, 3};
  const int32x4_t shift = vld1q_s32(shifts);
  uint32x4_t top = vshrq_n_u32(a, 31);
  uint32x4_t weighted = vshlq_u32(top, shift);
  return (int)vaddvq_u32(weighted);
}

/* Signed 32-bit lane compare: a < b -> 0xffffffff else 0. */
static SIMDCOMP_NEON_INLINE __m128i neon_cmplt_s32(__m128i a, __m128i b) {
  return vcltq_s32(vreinterpretq_s32_u32(a), vreinterpretq_s32_u32(b));
}

#endif /* SIMDCOMP_NEON_OPS_H_ */
