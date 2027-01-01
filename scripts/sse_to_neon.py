#!/usr/bin/env python3
"""Translate simdcomp SSE kernels into native AArch64 NEON C.

The generated sources call ARM NEON intrinsics directly. This is a source
translator, not a runtime shim: the ARM build compiles the NEON files and
never includes an SSE emulation header.
"""
from __future__ import print_function

import argparse
import ast
import os
import re
import sys


INTRINSIC_RE = re.compile(r"\b_mm_[A-Za-z0-9_]+\b")


def skip_ws_and_comments(s, i):
    n = len(s)
    while i < n:
        if s[i] in " \t\r\n":
            i += 1
            continue
        if s.startswith("/*", i):
            j = s.find("*/", i + 2)
            if j < 0:
                return n
            i = j + 2
            continue
        if s.startswith("//", i):
            j = s.find("\n", i + 2)
            if j < 0:
                return n
            i = j + 1
            continue
        break
    return i


def parse_call(s, name_end):
    """Parse a call whose '(' is at/after name_end. Return (args, end_index)."""
    i = skip_ws_and_comments(s, name_end)
    if i >= len(s) or s[i] != "(":
        raise ValueError("expected '(' after intrinsic at %d" % name_end)
    i += 1
    args = []
    start = i
    depth = 0
    n = len(s)
    while i < n:
        c = s[i]
        if c in "\"'":
            quote = c
            i += 1
            while i < n:
                if s[i] == "\\":
                    i += 2
                    continue
                if s[i] == quote:
                    i += 1
                    break
                i += 1
            continue
        if s.startswith("/*", i):
            j = s.find("*/", i + 2)
            i = n if j < 0 else j + 2
            continue
        if s.startswith("//", i):
            j = s.find("\n", i + 2)
            i = n if j < 0 else j + 1
            continue
        if c == "(":
            depth += 1
        elif c == ")":
            if depth == 0:
                args.append(s[start:i].strip())
                return args, i + 1
            depth -= 1
        elif c == "," and depth == 0:
            args.append(s[start:i].strip())
            start = i + 1
        i += 1
    raise ValueError("unterminated call")


def eval_const(expr):
    """Evaluate a constant integer expression, or return None."""
    expr = expr.strip()
    if not expr:
        return None
    try:
        node = ast.parse(expr, mode="eval")
    except SyntaxError:
        return None

    def walk(n):
        if isinstance(n, ast.Expression):
            return walk(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, int):
            return n.value
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.UAdd, ast.USub)):
            v = walk(n.operand)
            if v is None:
                return None
            return v if isinstance(n.op, ast.UAdd) else -v
        if isinstance(n, ast.BinOp) and isinstance(
            n.op, (ast.Add, ast.Sub, ast.Mult, ast.BitOr, ast.BitAnd, ast.LShift, ast.RShift)
        ):
            a = walk(n.left)
            b = walk(n.right)
            if a is None or b is None:
                return None
            if isinstance(n.op, ast.Add):
                return a + b
            if isinstance(n.op, ast.Sub):
                return a - b
            if isinstance(n.op, ast.Mult):
                return a * b
            if isinstance(n.op, ast.BitOr):
                return a | b
            if isinstance(n.op, ast.BitAnd):
                return a & b
            if isinstance(n.op, ast.LShift):
                return a << b
            if isinstance(n.op, ast.RShift):
                return a >> b
        # Python 3.7 Num
        if hasattr(ast, "Num") and isinstance(n, ast.Num) and isinstance(n.n, int):
            return n.n
        return None

    return walk(node)


def translate_fragment(s):
    """Translate SSE intrinsics inside a C fragment."""
    out = []
    i = 0
    n = len(s)
    while i < n:
        c = s[i]
        if c in "\"'":
            quote = c
            j = i + 1
            while j < n:
                if s[j] == "\\":
                    j += 2
                    continue
                if s[j] == quote:
                    j += 1
                    break
                j += 1
            out.append(s[i:j])
            i = j
            continue
        if s.startswith("/*", i):
            j = s.find("*/", i + 2)
            j = n if j < 0 else j + 2
            out.append(s[i:j])
            i = j
            continue
        if s.startswith("//", i):
            j = s.find("\n", i + 2)
            j = n if j < 0 else j
            out.append(s[i:j])
            i = j
            continue
        m = INTRINSIC_RE.match(s, i)
        if m:
            name = m.group(0)
            args, end = parse_call(s, m.end())
            args = [translate_fragment(a) for a in args]
            out.append(emit_intrinsic(name, args))
            i = end
            continue
        out.append(c)
        i += 1
    return "".join(out)


def emit_shl_imm(val, count):
    if count <= 0:
        return val
    if count >= 32:
        return "vdupq_n_u32(0)"
    return "vshlq_n_u32(%s, %d)" % (val, count)


def emit_shr_imm(val, count):
    if count <= 0:
        return val
    if count >= 32:
        return "vdupq_n_u32(0)"
    return "vshrq_n_u32(%s, %d)" % (val, count)


def emit_slli_bytes(val, count):
    if count <= 0:
        return val
    if count >= 16:
        return "vdupq_n_u32(0)"
    # Byte shift left by n == vext(zero, bytes, 16-n).
    return ("vreinterpretq_u32_u8(vextq_u8(vdupq_n_u8(0), "
            "vreinterpretq_u8_u32(%s), %d))" % (val, 16 - count))


def emit_srli_bytes(val, count):
    if count <= 0:
        return val
    if count >= 16:
        return "vdupq_n_u32(0)"
    return ("vreinterpretq_u32_u8(vextq_u8(vreinterpretq_u8_u32(%s), "
            "vdupq_n_u8(0), %d))" % (val, count))


def emit_intrinsic(name, args):
    if name == "_mm_loadu_si128":
        return "vld1q_u32((const uint32_t *)(%s))" % args[0]
    if name == "_mm_load_si128":
        return "vld1q_u32((const uint32_t *)(%s))" % args[0]
    if name == "_mm_storeu_si128":
        return "vst1q_u32((uint32_t *)(%s), %s)" % (args[0], args[1])
    if name == "_mm_store_si128":
        return "vst1q_u32((uint32_t *)(%s), %s)" % (args[0], args[1])
    if name == "_mm_setzero_si128":
        return "vdupq_n_u32(0)"
    if name == "_mm_set1_epi32":
        return "vdupq_n_u32((uint32_t)(%s))" % args[0]
    if name == "_mm_setr_epi32":
        return "neon_setr_u32((uint32_t)(%s), (uint32_t)(%s), (uint32_t)(%s), (uint32_t)(%s))" % tuple(args)
    if name == "_mm_and_si128":
        return "vandq_u32(%s, %s)" % (args[0], args[1])
    if name == "_mm_or_si128":
        return "vorrq_u32(%s, %s)" % (args[0], args[1])
    if name == "_mm_add_epi32":
        return "vaddq_u32(%s, %s)" % (args[0], args[1])
    if name == "_mm_sub_epi32":
        return "vsubq_u32(%s, %s)" % (args[0], args[1])
    if name == "_mm_min_epu32":
        return "vminq_u32(%s, %s)" % (args[0], args[1])
    if name == "_mm_max_epu32":
        return "vmaxq_u32(%s, %s)" % (args[0], args[1])
    if name == "_mm_slli_epi32":
        count = eval_const(args[1])
        if count is None:
            return "neon_shl_u32(%s, %s)" % (args[0], args[1])
        return emit_shl_imm(args[0], count)
    if name == "_mm_srli_epi32":
        count = eval_const(args[1])
        if count is None:
            return "neon_shr_u32(%s, %s)" % (args[0], args[1])
        return emit_shr_imm(args[0], count)
    if name == "_mm_cmplt_epi32":
        return "neon_cmplt_s32(%s, %s)" % (args[0], args[1])
    if name == "_mm_cvtsi128_si32":
        return "((int)vgetq_lane_u32(%s, 0))" % args[0]
    if name == "_mm_extract_epi32":
        lane = eval_const(args[1])
        if lane is None:
            raise ValueError("non-constant extract lane: %s" % args[1])
        return "((int)vgetq_lane_u32(%s, %d))" % (args[0], lane)
    if name == "_mm_shuffle_epi32":
        imm = eval_const(args[1])
        if imm is None:
            raise ValueError("non-constant shuffle imm: %s" % args[1])
        if imm == 0xFF:
            return "vdupq_laneq_u32(%s, 3)" % args[0]
        i0 = imm & 3
        i1 = (imm >> 2) & 3
        i2 = (imm >> 4) & 3
        i3 = (imm >> 6) & 3
        return ("neon_setr_u32(vgetq_lane_u32(%s, %d), vgetq_lane_u32(%s, %d), "
                "vgetq_lane_u32(%s, %d), vgetq_lane_u32(%s, %d))"
                % (args[0], i0, args[0], i1, args[0], i2, args[0], i3))
    if name == "_mm_slli_si128":
        count = eval_const(args[1])
        if count is None:
            raise ValueError("non-constant slli_si128: %s" % args[1])
        return emit_slli_bytes(args[0], count)
    if name == "_mm_srli_si128":
        count = eval_const(args[1])
        if count is None:
            raise ValueError("non-constant srli_si128: %s" % args[1])
        return emit_srli_bytes(args[0], count)
    if name == "_mm_alignr_epi8":
        count = eval_const(args[2])
        if count is None:
            raise ValueError("non-constant alignr: %s" % args[2])
        if count <= 0:
            return args[1]
        if count >= 16:
            return args[0]
        return ("vreinterpretq_u32_u8(vextq_u8(vreinterpretq_u8_u32(%s), "
                "vreinterpretq_u8_u32(%s), %d))" % (args[1], args[0], count))
    if name == "_mm_shuffle_epi8":
        return "neon_tbl_u8(%s, %s)" % (args[0], args[1])
    if name == "_mm_castsi128_ps":
        # Only used as the argument of _mm_movemask_ps.
        return args[0]
    if name == "_mm_movemask_ps":
        return "neon_movemask_u32(%s)" % args[0]
    raise ValueError("unsupported intrinsic %s" % name)


def unroll_unpack1(text):
    """Replace the runtime-shift unpack1 loop with constant NEON shifts."""
    old = """static void __SIMD_fastunpack1_32(const __m128i *in, uint32_t *_out) {
  __m128i *out = (__m128i *)(_out);
  __m128i InReg1 = vld1q_u32((const uint32_t *)(in));
  __m128i InReg2 = InReg1;
  __m128i OutReg1, OutReg2, OutReg3, OutReg4;
  const __m128i mask = vdupq_n_u32((uint32_t)(1));

  uint32_t i, shift = 0;

  for (i = 0; i < 8; ++i) {
    OutReg1 = vandq_u32(neon_shr_u32(InReg1, shift++), mask);
    OutReg2 = vandq_u32(neon_shr_u32(InReg2, shift++), mask);
    OutReg3 = vandq_u32(neon_shr_u32(InReg1, shift++), mask);
    OutReg4 = vandq_u32(neon_shr_u32(InReg2, shift++), mask);
    vst1q_u32((uint32_t *)(out++), OutReg1);
    vst1q_u32((uint32_t *)(out++), OutReg2);
    vst1q_u32((uint32_t *)(out++), OutReg3);
    vst1q_u32((uint32_t *)(out++), OutReg4);
  }
}"""
    # Fully unrolled constant shifts: 32 output vectors from the single input word.
    body = []
    body.append("  InReg = vld1q_u32((const uint32_t *)in);")
    body.append("  vst1q_u32((uint32_t *)(out + 0), vandq_u32(InReg, mask));")
    for shift in range(1, 32):
        body.append(
            "  vst1q_u32((uint32_t *)(out + %d), vandq_u32(vshrq_n_u32(InReg, %d), mask));"
            % (shift, shift)
        )
    new = "\n".join(
        [
            "static void __SIMD_fastunpack1_32(const __m128i *in, uint32_t *_out) {",
            "  __m128i *out = (__m128i *)(_out);",
            "  __m128i InReg;",
            "  const __m128i mask = vdupq_n_u32(1);",
            "",
        ]
        + body
        + ["}"]
    )
    if old not in text:
        raise SystemExit("could not find translated unpack1 kernel to unroll")
    return text.replace(old, new)


HEADER = """\
/**
 * This code is released under a BSD License.
 *
 * Native AArch64 NEON kernels for simdcomp.
 * Generated by scripts/sse_to_neon.py from %s.
 * Do not edit by hand; regenerate with:
 *   python3 scripts/sse_to_neon.py
 */
"""


# Each src/*.c selects its NEON counterpart on ARM64; translate only the x86 part.
DISPATCH_RE = re.compile(
    r"\A#if defined\(__aarch64__\).*?\n#else /\* x86 \*/\n(.*)"
    r"\n#endif /\* ARM64 or x86 \*/\n\Z", re.S)


def rewrite_source(text, src_name):
    m = DISPATCH_RE.match(text)
    if not m:
        raise SystemExit("%s: missing ARM64 dispatch block" % src_name)
    text = m.group(1)

    # Drop x86-only intrinsic includes; NEON comes from portability.h.
    text = re.sub(r"#ifdef __SSE4_1__\n#include <smmintrin.h>\n#endif\n", "", text)
    text = re.sub(r"#include <smmintrin.h>\n", "", text)
    text = re.sub(r"#include <emmintrin.h>\n", "", text)

    # Prefer the native NEON delta: previous lane 3 becomes the next lane 0.
    text = text.replace(
        """#if defined(__SSSE3__) || defined(__AVX__)
#define Delta(curr, prev) _mm_sub_epi32(curr, _mm_alignr_epi8(curr, prev, 12))
#else
#define Delta(curr, prev)                                                      \\
  _mm_sub_epi32(                                                               \\
      curr, _mm_or_si128(_mm_slli_si128(curr, 4), _mm_srli_si128(prev, 12)))
#endif
""",
        "#define Delta(curr, prev) vsubq_u32((curr), vextq_u32((prev), (curr), 3))\n",
    )
    text = text.replace(
        """#define Delta(curr, prev)                                                      \\
  _mm_sub_epi32(                                                               \\
      curr, _mm_or_si128(_mm_slli_si128(curr, 4), _mm_srli_si128(prev, 12)))
""",
        "#define Delta(curr, prev) vsubq_u32((curr), vextq_u32((prev), (curr), 3))\n",
    )

    translated = translate_fragment(text)

    leftover = sorted(set(INTRINSIC_RE.findall(translated)))
    leftover = [x for x in leftover if not x.startswith("_mm_prefetch")]
    if leftover:
        raise SystemExit("%s still contains SSE intrinsics: %s" % (src_name, leftover))

    if src_name.endswith("simdbitpacking.c"):
        translated = unroll_unpack1(translated)

    if src_name.endswith("simdcomputil.c"):
        translated = translated.replace(
            """static uint32_t minasint(const __m128i accumulator) {
  const __m128i _tmp1 = vminq_u32(vreinterpretq_u32_u8(vextq_u8(vreinterpretq_u8_u32(accumulator), vdupq_n_u8(0), 8)), accumulator); /* (A,B,C,D) xor (0,0,A,B) = (A,B,C xor A,D xor B)*/
  const __m128i _tmp2 =
      vminq_u32(vreinterpretq_u32_u8(vextq_u8(vreinterpretq_u8_u32(_tmp1), vdupq_n_u8(0), 4)), _tmp1); /*  (A,B,C xor A,D xor B) xor  (0,0,0,C xor A)*/
  return ((int)vgetq_lane_u32(_tmp2, 0));
}""",
            """static uint32_t minasint(const __m128i accumulator) {
  return vminvq_u32(accumulator);
}""",
        )
        translated = translated.replace(
            """static uint32_t maxasint(const __m128i accumulator) {
  const __m128i _tmp1 = vmaxq_u32(vreinterpretq_u32_u8(vextq_u8(vreinterpretq_u8_u32(accumulator), vdupq_n_u8(0), 8)), accumulator); /* (A,B,C,D) xor (0,0,A,B) = (A,B,C xor A,D xor B)*/
  const __m128i _tmp2 =
      vmaxq_u32(vreinterpretq_u32_u8(vextq_u8(vreinterpretq_u8_u32(_tmp1), vdupq_n_u8(0), 4)), _tmp1); /*  (A,B,C xor A,D xor B) xor  (0,0,0,C xor A)*/
  return ((int)vgetq_lane_u32(_tmp2, 0));
}""",
            """static uint32_t maxasint(const __m128i accumulator) {
  return vmaxvq_u32(accumulator);
}""",
        )

    # The original files start with a BSD banner; keep it and add a generation note.
    return HEADER % src_name + translated


SOURCES = [
    "simdbitpacking.c",
    "simdintegratedbitpacking.c",
    "simdfor.c",
    "simdcomputil.c",
    "simdpackedsearch.c",
    "simdpackedselect.c",
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    args = parser.parse_args()
    root = args.root
    out_dir = os.path.join(root, "src", "neon")
    os.makedirs(out_dir, exist_ok=True)
    for name in SOURCES:
        src_path = os.path.join(root, "src", name)
        with open(src_path, "r") as f:
            text = f.read()
        translated = rewrite_source(text, "src/" + name)
        out_path = os.path.join(out_dir, name)
        with open(out_path, "w") as f:
            f.write(translated)
        print("wrote", out_path, "(%d bytes)" % len(translated))


if __name__ == "__main__":
    main()
