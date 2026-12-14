## The formulas of the binary operations, written once in the form of `unary_math`: the CPU
## reference (`cpu/backend.nim`) calls the float32 and float64 procs, and nim-kernel-gen
## generates the float32 one into the GPU kernel `k_binary` (`gpu_kernels`). max and min carry a NaN of either operand, unlike Nim's `max` and `min` that
## relu and clamp use.

import ./device

{.localPassC: "-ffp-contract=off".}

template binaryFormulas(T: typedesc, valueOf: untyped) {.dirty.} =
  func valueOf*(op: BinaryOp, a, b: T): T {.inline.} =
    case op
    of boAdd: a + b
    of boSub: a - b
    of boMul: a * b
    of boDiv: a / b
    of boMax: (if a != a or b != b: T(NaN) elif b > a: b else: a)
    of boMin: (if a != a or b != b: T(NaN) elif b < a: b else: a)

binaryFormulas(float32, binaryValueF32)
binaryFormulas(float64, binaryValueF64)
