/**
 * This code is released under a BSD License.
 *
 * 64-bit counterparts of the 32-bit functions. Each function has the name of
 * the 32-bit function followed by "_64".
 *
 * As in the 32-bit case, a block is made of SIMDBlockSize (128) integers and a
 * block packed with "bit" bits per integer uses exactly "bit" 128-bit vectors.
 * The integers are spread over two interleaved 64-bit lanes: the value at index
 * i is in lane i % 2. The bit width ranges from 0 to 64, inclusively. The
 * functions do nothing when the bit width exceeds 64.
 *
 * Differences with the 32-bit functions:
 *  - There is no special format for the largest bit width (64): differential
 *    coding and frame-of-reference apply to all bit widths.
 *  - Compressed data always occupies a whole number of 128-bit vectors.
 *  - Only SSE2 is needed on x86: all functions are always available.
 *
 * Pointers do not need to be aligned.
 */
#ifndef SIMDCOMP64_H_
#define SIMDCOMP64_H_

#include "portability.h"

/* SSE2 is required on x86. On ARM64 the kernels are native NEON. */
#if !(defined(__aarch64__) || defined(_M_ARM64))
#include <emmintrin.h>
#endif
#if defined(__AVX2__) || defined(__AVX512F__)
#include <immintrin.h>
#endif
#include <stddef.h>

#include "simdcomputil.h"

#ifdef __cplusplus
extern "C" {
#endif

/***
 * Utilities
 */

/* returns the integer logarithm of v (bit width) */
uint32_t bits_64(const uint64_t v);

/* max integer logarithm over a range of SIMDBlockSize integers (128 integer) */
uint32_t maxbits_64(const uint64_t *begin);

/* same as maxbits_64, but we specify the number of integers */
uint32_t maxbits_length_64(const uint64_t *in, size_t length);

/* computes (quickly) the minimal value of 128 values */
uint64_t simdmin_64(const uint64_t *in);

/* computes (quickly) the minimal value of the specified number of values,
 * returns UINT64_MAX when length is 0 */
uint64_t simdmin_length_64(const uint64_t *in, size_t length);

/* computes (quickly) the minimal and maximal value of 128 values */
void simdmaxmin_64(const uint64_t *in, uint64_t *getmin, uint64_t *getmax);

/* computes (quickly) the minimal and maximal value of the specified number of
 * values, gives UINT64_MAX and 0 when length is 0 */
void simdmaxmin_length_64(const uint64_t *in, size_t length, uint64_t *getmin,
                          uint64_t *getmax);

/* like maxbits_64 over 128 integers, but over the differences between
 * successive integers, with the provided initial value */
uint32_t simdmaxbitsd1_64(uint64_t initvalue, const uint64_t *in);

/* same as simdmaxbitsd1_64, but we specify the number of integers */
uint32_t simdmaxbitsd1_length_64(uint64_t initvalue, const uint64_t *in,
                                 size_t length);

/***
 * Binary packing
 */

/* reads 128 values from "in", writes  "bit" 128-bit vectors to "out".
 * The input values are masked so that only the least significant "bit" bits are
 * used. */
void simdpack_64(const uint64_t *in, __m128i *out, const uint32_t bit);

/* reads 128 values from "in", writes  "bit" 128-bit vectors to "out".
 * The input values are assumed to fit in "bit" bits. */
void simdpackwithoutmask_64(const uint64_t *in, __m128i *out,
                            const uint32_t bit);

/* reads  "bit" 128-bit vectors from "in", writes  128 values to "out" */
void simdunpack_64(const __m128i *in, uint64_t *out, const uint32_t bit);

/* how many compressed bytes are needed to compress length integers using a
 * bit width of bit with the simdpack_length_64, simdpack_shortlength_64 and
 * simdpackFOR_length_64 functions. The result is a multiple of 16. */
size_t simdpack_compressedbytes_64(size_t length, const uint32_t bit);

/* like simdpack_64, but supports an undetermined number of inputs.
 * The input values are assumed to fit in "bit" bits.
 * Returns a pointer to the (advanced) compressed array. Compressed data is
 * stored in the memory location between the provided (out) pointer and the
 * returned pointer. */
__m128i *simdpack_length_64(const uint64_t *in, size_t length, __m128i *out,
                            const uint32_t bit);

/* like simdunpack_64, but supports an undetermined number of inputs.
 * Exactly "length" integers are written.
 * Returns a pointer to the (advanced) compressed array. The read compressed
 * data is between the provided (in) pointer and the returned pointer. */
const __m128i *simdunpack_length_64(const __m128i *in, size_t length,
                                    uint64_t *out, const uint32_t bit);

/* same as simdpack_length_64, meant for fewer than 128 integers: it is slower
 * per integer. */
__m128i *simdpack_shortlength_64(const uint64_t *in, int length, __m128i *out,
                                 const uint32_t bit);

/* same as simdunpack_length_64, meant for fewer than 128 integers: it is slower
 * per integer. */
const __m128i *simdunpack_shortlength_64(const __m128i *in, int length,
                                         uint64_t *out, const uint32_t bit);

/* given a block of 128 packed values, this function sets the value at index
 * "index" to "value". Only the least significant "bit" bits are used. */
void simdfastset_64(__m128i *in, uint32_t bit, uint64_t value, size_t index);

/***
 * Frame-of-reference (FOR): we pack the differences with "initvalue"
 */

/* reads 128 values from "in", writes  "bit" 128-bit vectors to "out".
 * The differences are assumed to fit in "bit" bits. */
void simdpackFOR_64(uint64_t initvalue, const uint64_t *in, __m128i *out,
                    const uint32_t bit);

/* reads "bit" 128-bit vectors from "in", writes  128 values to "out" */
void simdunpackFOR_64(uint64_t initvalue, const __m128i *in, uint64_t *out,
                      const uint32_t bit);

/* same as simdpack_compressedbytes_64 */
size_t simdpackFOR_compressedbytes_64(size_t length, const uint32_t bit);

/* like simdpackFOR_64, but supports an undetermined number of inputs.
 * Compressed data is stored in the memory location between the provided (out)
 * pointer and the returned pointer. */
__m128i *simdpackFOR_length_64(uint64_t initvalue, const uint64_t *in,
                               size_t length, __m128i *out, const uint32_t bit);

/* like simdunpackFOR_64, but supports an undetermined number of inputs.
 * Exactly "length" integers are written. The read compressed data is between
 * the provided (in) pointer and the returned pointer. */
const __m128i *simdunpackFOR_length_64(uint64_t initvalue, const __m128i *in,
                                       size_t length, uint64_t *out,
                                       const uint32_t bit);

/* returns the value stored at the specified "slot". */
uint64_t simdselectFOR_64(uint64_t initvalue, const __m128i *in, uint32_t bit,
                          int slot);

/* given a block of 128 packed values, this function sets the value at index
 * "index" to "value" */
void simdfastsetFOR_64(uint64_t initvalue, __m128i *in, uint32_t bit,
                       uint64_t value, size_t index);

/* searches "bit" 128-bit vectors from "in" (= length<=128 encoded integers) for
 * the first encoded value which is >= |key|, and returns its position. It is
 * assumed that the values stored are in sorted order. The value found is stored
 * in "*presult". If no value is larger or equal to the key, length is returned
 * and "*presult" is set to key + 1. */
int simdsearchwithlengthFOR_64(uint64_t initvalue, const __m128i *in,
                               uint32_t bit, int length, uint64_t key,
                               uint64_t *presult);

/***
 * Differential coding: we pack the differences between successive integers
 */

/* reads 128 values from "in", writes  "bit" 128-bit vectors to "out".
 * The integer values should be in sorted order (for best results).
 * The differences are masked so that only the least significant "bit" bits are
 * used. */
void simdpackd1_64(uint64_t initvalue, const uint64_t *in, __m128i *out,
                   const uint32_t bit);

/* reads 128 values from "in", writes  "bit" 128-bit vectors to "out".
 * The integer values should be in sorted order (for best results).
 * The differences are assumed to fit in "bit" bits. */
void simdpackwithoutmaskd1_64(uint64_t initvalue, const uint64_t *in,
                              __m128i *out, const uint32_t bit);

/* reads "bit" 128-bit vectors from "in", writes  128 values to "out" */
void simdunpackd1_64(uint64_t initvalue, const __m128i *in, uint64_t *out,
                     const uint32_t bit);

/* searches "bit" 128-bit vectors from "in" (= 128 encoded integers) for the
 * first encoded value which is >= |key|, and returns its position. It is
 * assumed that the values stored are in sorted order. The value found is stored
 * in "*presult". If no value is larger or equal to the key, 128 is returned and
 * "*presult" is set to key + 1. The pointer initOffset is a pointer to the last
 * two values decoded (when starting out, both lanes can be set to the initial
 * value), and the vector gets updated. */
int simdsearchd1_64(__m128i *initOffset, const __m128i *in, uint32_t bit,
                    uint64_t key, uint64_t *presult);

/* like simdsearchd1_64, but only considers the first length integers
 * (length<=128). If no value is larger or equal to the key, length is returned
 * and "*presult" is set to key + 1. */
int simdsearchwithlengthd1_64(uint64_t initvalue, const __m128i *in,
                              uint32_t bit, int length, uint64_t key,
                              uint64_t *presult);

/* returns the value stored at the specified "slot". */
uint64_t simdselectd1_64(uint64_t initvalue, const __m128i *in, uint32_t bit,
                         int slot);

/* given a block of 128 packed values, this function sets the value at index
 * "index" to "value", you must somehow know the previous value. Because of
 * differential coding, all following values are incremented by the offset
 * between this new value and the old value... This functions is useful if you
 * want to modify the last value. */
void simdfastsetd1fromprevious_64(__m128i *in, uint32_t bit,
                                  uint64_t previousvalue, uint64_t value,
                                  size_t index);

/* same as simdfastsetd1fromprevious_64, but computes the previous value */
void simdfastsetd1_64(uint64_t initvalue, __m128i *in, uint32_t bit,
                      uint64_t value, size_t index);

/* Simply scan the data. The pointer initOffset is a pointer to the last two
 * values decoded (when starting out, both lanes can be set to the initial
 * value), and the vector gets updated. */
void simdscand1_64(__m128i *initOffset, const __m128i *in, uint32_t bit);

#ifdef __AVX2__
/***
 * AVX2: blocks of AVXBlockSize (256) integers, "bit" 256-bit vectors
 */

/* max integer logarithm over a range of 256 integers */
uint32_t avxmaxbits_64(const uint64_t *begin);

/* reads 256 values from "in", writes  "bit" 256-bit vectors to "out".
 * The input values are masked. */
void avxpack_64(const uint64_t *in, __m256i *out, const uint32_t bit);

/* reads 256 values from "in", writes  "bit" 256-bit vectors to "out".
 * The input values are assumed to fit in "bit" bits. */
void avxpackwithoutmask_64(const uint64_t *in, __m256i *out,
                           const uint32_t bit);

/* reads  "bit" 256-bit vectors from "in", writes  256 values to "out" */
void avxunpack_64(const __m256i *in, uint64_t *out, const uint32_t bit);
#endif /* __AVX2__ */

#ifdef __AVX512F__
/***
 * AVX-512: blocks of AVX512BlockSize (512) integers, "bit" 512-bit vectors
 */

/* max integer logarithm over a range of 512 integers */
uint32_t avx512maxbits_64(const uint64_t *begin);

/* reads 512 values from "in", writes  "bit" 512-bit vectors to "out".
 * The input values are masked. */
void avx512pack_64(const uint64_t *in, __m512i *out, const uint32_t bit);

/* reads 512 values from "in", writes  "bit" 512-bit vectors to "out".
 * The input values are assumed to fit in "bit" bits. */
void avx512packwithoutmask_64(const uint64_t *in, __m512i *out,
                              const uint32_t bit);

/* reads  "bit" 512-bit vectors from "in", writes  512 values to "out" */
void avx512unpack_64(const __m512i *in, uint64_t *out, const uint32_t bit);
#endif /* __AVX512F__ */

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* SIMDCOMP64_H_ */
