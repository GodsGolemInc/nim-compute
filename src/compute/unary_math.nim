## The formulas of the unary operations and their gradients, written once: the CPU reference
## (`cpu/backend.nim`) calls the float32 and float64 procs, and nim-kernel-gen generates the
## float32 ones into the GPU kernels `k_unary` and `k_unary_backward` (`gpu_kernels`).
##
## The definitions are nim-autograd's, each step in the
## operand's type T (CT-1, CT-3, CT-4). The numbers (alpha, the clamp's ends,
## the floor) arrive already rounded to T (CT-2); the caller rounds them once. max and min are
## Nim's (the operand that is not NaN). softplus's log(1 + e) is `log1pOf`'s formula in both
## types, since Metal has no log1p.
##
## One body for both types: a template stamps out non-generic procs, because nim-kernel-gen
## reads a routine's body through `getImpl` and a generic instance's parameters come back
## generic. The template is dirty because nim-kernel-gen
## names C variables after the Nim ones, and a hygienic template's parameters are gensym'd.
## The procs are `inline` so that the CPU's loops expand them.

import std/math
import ./device

# The procs are inline and expand into their callers' C, which stop a*b + c fusing; so does
# this module's own (CT-7).
{.localPassC: "-ffp-contract=off".}

const
  geluC = 0.7978845608028654   ## sqrt(2 / pi)
  geluA = 0.044715

template unaryFormulas(T: typedesc, log1pOf, valueOf, gradOf: untyped) {.dirty.} =
  func log1pOf(e: T): T {.inline.} =
    ## log(1 + e) for e >= 0 without losing a small e: u - 1 is exact, and the ratio
    ## corrects log(u) for the rounding of 1 + e.
    let u = T(1) + e
    if u == T(1): e
    else: ln(u) * e / (u - T(1))

  func valueOf*(op: UnaryOp, alpha, lo, hi, floor, x: T): T {.inline.} =
    case op
    of uoNeg: -x
    of uoAbs: abs(x)
    of uoSquare: x * x
    of uoScale: x * alpha
    of uoClamp: min(max(x, lo), hi)
    of uoRelu: max(x, T(0))
    of uoSqrt: sqrt(x)
    of uoExp: exp(x)
    of uoLog: ln(x)
    of uoTanh: tanh(x)
    of uoSigmoid: T(1) / (T(1) + exp(-x))
    of uoSilu: x / (T(1) + exp(-x))
    of uoSoftplus:
      # ggml's threshold: above 20 the two agree to float32 and exp would overflow later.
      (if x > T(20): x else: log1pOf(exp(x)))
    of uoSignedSqrt: copySign(sqrt(max(abs(x), floor)), x)
    of uoGeluTanh: T(0.5) * x * (T(1) + tanh(T(geluC) * (x + T(geluA) * x * x * x)))

  func gradOf*(op: UnaryOp, alpha, lo, hi, floor, x, y, g: T): T {.inline.} =
    ## The gradient at `x` (result `y`) for the incoming `g`.
    case op
    of uoNeg: -g
    of uoScale: g * alpha
    of uoAbs: (if x > T(0): g elif x < T(0): -g else: T(0))
    of uoSquare: T(2) * x * g
    of uoClamp: (if x >= lo and x <= hi: g else: T(0))
    of uoRelu: (if x > T(0): g else: T(0))
    of uoSqrt: g / (T(2) * y)
    of uoExp: g * y
    of uoLog: g / x
    of uoTanh: g * (T(1) - y * y)
    of uoSigmoid: g * y * (T(1) - y)
    of uoSilu:
      let s = T(1) / (T(1) + exp(-x))
      g * s * (T(1) + x * (T(1) - s))
    of uoSoftplus: (if x > T(20): g else: g / (T(1) + exp(-x)))
    of uoSignedSqrt: (if abs(x) > floor: g / (T(2) * sqrt(abs(x))) else: T(0))
    of uoGeluTanh:
      let t = tanh(T(geluC) * (x + T(geluA) * x * x * x))
      g * (T(0.5) * (T(1) + t) + T(0.5) * x * (T(1) - t * t) * T(geluC) *
        (T(1) + T(3) * T(geluA) * x * x))

unaryFormulas(float32, log1pF32, unaryValueF32, unaryGradF32)
unaryFormulas(float64, log1pF64, unaryValueF64, unaryGradF64)

const
  valueDrops*: array[UnaryOp, set[NanDrop]] = [uoNeg: {}, uoAbs: {}, uoSquare: {}, uoSqrt: {},
    uoExp: {}, uoLog: {}, uoTanh: {}, uoSigmoid: {}, uoSilu: {}, uoRelu: {ndRelu}, uoSoftplus: {},
    uoSignedSqrt: {ndSignedSqrt}, uoGeluTanh: {}, uoScale: {}, uoClamp: {ndClamp}]
    ## ND-2: the kind an operation records when its formula compares a NaN
    ## away. The CPU reads it after its loop; the GPU kernels get the word from it.
  gradDrops*: array[UnaryOp, set[NanDrop]] = [uoNeg: {}, uoAbs: {ndAbsBackward}, uoSquare: {},
    uoSqrt: {}, uoExp: {}, uoLog: {}, uoTanh: {}, uoSigmoid: {}, uoSilu: {}, uoRelu: {ndReluBackward},
    uoSoftplus: {}, uoSignedSqrt: {ndSignedSqrtBackward}, uoGeluTanh: {}, uoScale: {},
    uoClamp: {ndClampBackward}]
