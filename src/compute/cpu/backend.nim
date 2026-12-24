## The CPU device: the reference every other backend is held to.
##
##
## The rules that make it a reference rather than one implementation among
## several:
##
## - Every operation computes in its operands' type, as every device does
##   (CT-1): a float32 input is computed in float32 with
##   libm's float functions (CT-4), a float64 input in float64. An operation's
##   numbers (alpha, the clamp's ends, the floor) are rounded to that type
##   once (CT-2). The unary formulas are `unary_math`'s, which the GPU kernels are
##   generated from too.
## - Sums, means and the softmax add in index order along the axis (CT-5):
##   ml_core's kernels, which nim-autograd used before it moved here.
## - Max takes the first of equal values; a NaN anywhere makes the max NaN.
## - An operation that drops a NaN of its input (relu, clamp, signedSqrt, four
##   gradients, a cast to an integer or bool) writes the value it always wrote
##   and records the drop in the device's `nanFlags`.
##
## Every loop is single-threaded and in index order, so one input gives one
## set of bits. Matrix products are Accelerate's, which
## MLCORE-04 measured to give the same bits for the same input.

import std/math
import llm_quantize/codec/fp16
import ../device, ../unary_math, ../binary_math, ./blas, ./nn, ./loss, ./delta, ./ssm, ./update

# C may otherwise fuse a*b + c into one rounding, which the formulas here do
# not state and the devices do not do (CT-7).
{.localPassC: "-ffp-contract=off".}

const mathDtypes* = {dtFloat32, dtFloat64}
  ## The dtypes the math operations take. Copies, fills and casts take every
  ## real dtype.

# --- memory ---------------------------------------------------------------

proc cpuAlloc(dev: Device, bytes: int): Result[pointer, ComputeError] {.nimcall, raises: [], gcsafe.} =
  let p = allocShared0(max(bytes, 1))
  if p.isNil:
    return err(computeErr(cekOutOfMemory, "cpu: cannot allocate " & $bytes & " bytes"))
  ok(p)

proc cpuFree(dev: Device, handle: pointer, bytes: int) {.nimcall, raises: [], gcsafe.} =
  deallocShared(handle)

proc cpuHostPointer(dev: Device, handle: pointer): pointer {.nimcall, raises: [], gcsafe.} =
  handle

proc cpuCopyIn(dev: Device, handle: pointer, offset: int, src: pointer,
               bytes: int): Result[void, ComputeError] {.nimcall, raises: [], gcsafe.} =
  if bytes > 0:
    copyMem(cast[pointer](cast[uint](handle) + uint(offset)), src, bytes)
  ok()

proc cpuCopyOut(dev: Device, handle: pointer, offset: int, dst: pointer,
                bytes: int): Result[void, ComputeError] {.nimcall, raises: [], gcsafe.} =
  if bytes > 0:
    copyMem(dst, cast[pointer](cast[uint](handle) + uint(offset)), bytes)
  ok()

proc cpuSync(dev: Device): Result[void, ComputeError] {.nimcall, raises: [], gcsafe.} =
  ok()

proc cpuTrim(dev: Device): Result[void, ComputeError] {.nimcall, raises: [], gcsafe.} =
  ## A dropped buffer goes back to the allocator at once; the device keeps nothing.
  ok()

# --- element access -------------------------------------------------------

template base(v: View): uint = cast[uint](v.buffer.handle) + uint(v.offset)

template at[T](v: View, off: int): ptr T =
  cast[ptr T](base(v) + uint(off * sizeof(T)))

proc loadF64(v: View, off: int): float64 {.raises: [].} =
  case v.dtype
  of dtFloat16: float64(halfToFloat32(at[uint16](v, off)[]))
  of dtBFloat16: float64(bf16ToFloat32(at[uint16](v, off)[]))
  of dtFloat32: float64(at[float32](v, off)[])
  of dtFloat64: at[float64](v, off)[]
  of dtInt8: float64(at[int8](v, off)[])
  of dtInt16: float64(at[int16](v, off)[])
  of dtInt32: float64(at[int32](v, off)[])
  of dtInt64: float64(at[int64](v, off)[])
  of dtUInt8: float64(at[uint8](v, off)[])
  of dtUInt16: float64(at[uint16](v, off)[])
  of dtUInt32: float64(at[uint32](v, off)[])
  of dtUInt64: float64(at[uint64](v, off)[])
  of dtBool: (if at[uint8](v, off)[] != 0: 1.0 else: 0.0)
  of dtComplex64, dtComplex128: 0.0  # `ops` refuses complex views before they get here

proc toInt[T: SomeInteger](x: float64): T {.raises: [].} =
  ## Toward zero, saturating at the type's range; NaN is 0.
  if x != x: return T(0)
  let t = trunc(x)
  if t <= float64(low(T)): return low(T)
  if t >= float64(high(T)): return high(T)
  T(t)

proc storeF64(v: View, off: int, x: float64) {.raises: [].} =
  ## float16 and bfloat16 are rounded through float32 (to nearest even at
  ## each step).
  case v.dtype
  of dtFloat16: at[uint16](v, off)[] = halfFromFloat32(float32(x))
  of dtBFloat16: at[uint16](v, off)[] = bf16FromFloat32(float32(x))
  of dtFloat32: at[float32](v, off)[] = float32(x)
  of dtFloat64: at[float64](v, off)[] = x
  of dtInt8: at[int8](v, off)[] = toInt[int8](x)
  of dtInt16: at[int16](v, off)[] = toInt[int16](x)
  of dtInt32: at[int32](v, off)[] = toInt[int32](x)
  of dtInt64: at[int64](v, off)[] = toInt[int64](x)
  of dtUInt8: at[uint8](v, off)[] = toInt[uint8](x)
  of dtUInt16: at[uint16](v, off)[] = toInt[uint16](x)
  of dtUInt32: at[uint32](v, off)[] = toInt[uint32](x)
  of dtUInt64: at[uint64](v, off)[] = toInt[uint64](x)
  of dtBool: at[uint8](v, off)[] = (if x != 0.0: 1'u8 else: 0'u8)
  of dtComplex64, dtComplex128: discard  # refused by `ops`

template walk(dims: seq[int], sa, sb, sc: seq[int], body: untyped) =
  ## Visits every index of `dims` in row-major order with the element offsets
  ## `oa`, `ob`, `oc` of three strided views.
  block:
    let count = elementCount(dims)
    if count > 0:
      var idx = newSeq[int](dims.len)
      var oa {.inject.} = 0
      var ob {.inject.} = 0
      var oc {.inject.} = 0
      for _ in 0 ..< count:
        body
        var d = dims.high
        while d >= 0:
          inc idx[d]
          oa += sa[d]
          ob += sb[d]
          oc += sc[d]
          if idx[d] < dims[d]: break
          oa -= sa[d] * dims[d]
          ob -= sb[d] * dims[d]
          oc -= sc[d] * dims[d]
          idx[d] = 0
          dec d

template walk4(dims: seq[int], sa, sb, sc, sd: seq[int], body: untyped) =
  ## `walk` for four views; the fourth offset is `od`.
  block:
    let count = elementCount(dims)
    if count > 0:
      var idx = newSeq[int](dims.len)
      var oa {.inject.} = 0
      var ob {.inject.} = 0
      var oc {.inject.} = 0
      var od {.inject.} = 0
      for _ in 0 ..< count:
        body
        var d = dims.high
        while d >= 0:
          inc idx[d]
          oa += sa[d]
          ob += sb[d]
          oc += sc[d]
          od += sd[d]
          if idx[d] < dims[d]: break
          oa -= sa[d] * dims[d]
          ob -= sb[d] * dims[d]
          oc -= sc[d] * dims[d]
          od -= sd[d] * dims[d]
          idx[d] = 0
          dec d

# --- the record of dropped NaN ---------------------------

const floatDtypes = {dtFloat16, dtBFloat16, dtFloat32, dtFloat64}

proc noteDrop(dev: Device, kind: NanDrop) {.raises: [].} =
  ## ND-3: a 1 in the kind's word. A device without a record has nowhere to put it, and
  ## `takeNanDrops` tells its caller so.
  if not dev.nanFlags.isNil:
    cast[ptr UncheckedArray[uint32]](dev.nanFlags.host)[ord(kind)] = 1

proc drops(src, dst: View): bool {.raises: [].} =
  ## Whether copying `src` into `dst` casts a float to a dtype without NaN (ND-2's ndCast).
  src.dtype in floatDtypes and dst.dtype notin floatDtypes

# --- copy and fill --------------------------------------------------------

proc cpuCopyView(dev: Device, src, dst: View): Result[void, ComputeError] {.nimcall, raises: [], gcsafe.} =
  if src.dtype == dst.dtype:
    let size = dtypeSize(src.dtype)
    if src.isContiguous and dst.isContiguous:
      let bytes = elementCount(dst.dims) * size
      if bytes > 0:
        copyMem(cast[pointer](base(dst)), cast[pointer](base(src)), bytes)
    else:
      walk(dst.dims, src.strides, dst.strides, dst.strides):
        copyMem(cast[pointer](base(dst) + uint(ob * size)),
                cast[pointer](base(src) + uint(oa * size)), size)
  else:
    let casting = drops(src, dst)
    var dropped = false
    walk(dst.dims, src.strides, dst.strides, dst.strides):
      let v = loadF64(src, oa)
      if casting and v != v: dropped = true
      storeF64(dst, ob, v)
    if dropped: noteDrop(dev, ndCast)
  ok()

proc cpuFill(dev: Device, dst: View, value: float64): Result[void, ComputeError] {.nimcall, raises: [], gcsafe.} =
  walk(dst.dims, dst.strides, dst.strides, dst.strides):
    storeF64(dst, oa, value)
  ok()

# --- elementwise ----------------------------------------------------------

type UnaryArgs[T] = object
  ## An operation's numbers rounded to T once, before the loop (CT-2).
  alpha, lo, hi, floor: T

func argsOf[T](p: UnaryParams): UnaryArgs[T] =
  UnaryArgs[T](alpha: T(p.alpha), lo: T(p.lo), hi: T(p.hi), floor: T(p.floor))

template unaryValue(T: typedesc, op: UnaryOp, a, x: untyped): untyped =
  ## `unary_math`'s formula for T.
  when T is float32: unaryValueF32(op, a.alpha, a.lo, a.hi, a.floor, x)
  else: unaryValueF64(op, a.alpha, a.lo, a.hi, a.floor, x)

template unaryGrad(T: typedesc, op: UnaryOp, a, x, y, g: untyped): untyped =
  when T is float32: unaryGradF32(op, a.alpha, a.lo, a.hi, a.floor, x, y, g)
  else: unaryGradF64(op, a.alpha, a.lo, a.hi, a.floor, x, y, g)

template flat[T](v: View): ptr UncheckedArray[T] =
  cast[ptr UncheckedArray[T]](base(v))

proc unaryT[T: float32 | float64](op: UnaryOp, params: UnaryParams, x, y: View): bool =
  ## Whether an element of `x` was NaN and its result is not (ND-1). The test runs on every
  ## element without a branch, and `cpuUnary` reads it only for the operations that can drop
  ## a NaN: a branch here would take the formula out of line (measured: 10 to 20 % slower).
  var dropped = false
  let a = argsOf[T](params)
  if x.isContiguous and y.isContiguous:
    let (xp, yp) = (flat[T](x), flat[T](y))
    for i in 0 ..< elementCount(y.dims):
      let v = xp[i]
      let r = unaryValue(T, op, a, v)
      yp[i] = r
      dropped = dropped or (v != v and r == r)
  else:
    walk(y.dims, x.strides, y.strides, y.strides):
      let v = at[T](x, oa)[]
      let r = unaryValue(T, op, a, v)
      at[T](y, ob)[] = r
      dropped = dropped or (v != v and r == r)
  dropped

proc cpuUnary(dev: Device, op: UnaryOp, params: UnaryParams, x, y: View
             ): Result[void, ComputeError] {.nimcall, raises: [], gcsafe.} =
  let dropped =
    case x.dtype
    of dtFloat32: unaryT[float32](op, params, x, y)
    of dtFloat64: unaryT[float64](op, params, x, y)
    else: return err(computeErr(cekDtype, "cpu unary: " & $x.dtype))
  if dropped:
    for kind in valueDrops[op]: noteDrop(dev, kind)
  ok()

proc unaryBackwardT[T: float32 | float64](op: UnaryOp, params: UnaryParams, x, y, g, dx: View): bool =
  ## Whether an element of `x`, `y` or `g` was NaN and its gradient is not (ND-1); tested
  ## as in `unaryT`.
  var dropped = false
  let a = argsOf[T](params)
  if x.isContiguous and y.isContiguous and g.isContiguous and dx.isContiguous:
    let (xp, yp, gp, dp) = (flat[T](x), flat[T](y), flat[T](g), flat[T](dx))
    for i in 0 ..< elementCount(dx.dims):
      let (xv, yv, gv) = (xp[i], yp[i], gp[i])
      let r = unaryGrad(T, op, a, xv, yv, gv)
      dp[i] = r
      dropped = dropped or ((xv != xv or yv != yv or gv != gv) and r == r)
  else:
    walk4(dx.dims, x.strides, y.strides, g.strides, dx.strides):
      let (xv, yv, gv) = (at[T](x, oa)[], at[T](y, ob)[], at[T](g, oc)[])
      let r = unaryGrad(T, op, a, xv, yv, gv)
      at[T](dx, od)[] = r
      dropped = dropped or ((xv != xv or yv != yv or gv != gv) and r == r)
  dropped

proc cpuUnaryBackward(dev: Device, op: UnaryOp, params: UnaryParams, x, y, g, dx: View
                     ): Result[void, ComputeError] {.nimcall, raises: [], gcsafe.} =
  let dropped =
    case x.dtype
    of dtFloat32: unaryBackwardT[float32](op, params, x, y, g, dx)
    of dtFloat64: unaryBackwardT[float64](op, params, x, y, g, dx)
    else: return err(computeErr(cekDtype, "cpu unaryBackward: " & $x.dtype))
  if dropped:
    for kind in gradDrops[op]: noteDrop(dev, kind)
  ok()

template binaryValue(T: typedesc, op: BinaryOp, a, b: untyped): untyped =
  ## `binary_math`'s formula for T.
  when T is float32: binaryValueF32(op, a, b) else: binaryValueF64(op, a, b)

proc binaryT[T: float32 | float64](op: BinaryOp, a, b, y: View) =
  if a.isContiguous and b.isContiguous and y.isContiguous:
    let (ap, bp, yp) = (flat[T](a), flat[T](b), flat[T](y))
    for i in 0 ..< elementCount(y.dims): yp[i] = binaryValue(T, op, ap[i], bp[i])
  else:
    walk(y.dims, a.strides, b.strides, y.strides):
      at[T](y, oc)[] = binaryValue(T, op, at[T](a, oa)[], at[T](b, ob)[])

proc cpuBinary(dev: Device, op: BinaryOp, a, b, y: View
              ): Result[void, ComputeError] {.nimcall, raises: [], gcsafe.} =
  case y.dtype
  of dtFloat32: binaryT[float32](op, a, b, y)
  of dtFloat64: binaryT[float64](op, a, b, y)
  else: return err(computeErr(cekDtype, "cpu binary: " & $y.dtype))
  ok()

# --- along one axis -------------------------------------------------------

proc reduceT[T: float32 | float64](op: ReduceOp, x: View, axis: int, y: View) =
  ## Sums in the operand's type in index order, and a mean as that sum over
  ## T(n): ml_core's `sumAxisKernel` / `meanAxisKernel`, which nim-autograd
  ## used before it moved here, so the bits stay the same.
  let n = x.dims[axis]
  let step = x.strides[axis]
  walk(y.dims, x.strides, y.strides, y.strides):
    case op
    of roSum, roMean:
      var total: T = 0
      for i in 0 ..< n: total += at[T](x, oa + i * step)[]
      at[T](y, ob)[] = (if op == roMean: total / T(n) else: total)
    of roMax:
      var acc = at[T](x, oa)[]
      for i in 1 ..< n:
        let v = at[T](x, oa + i * step)[]
        if acc != acc: break
        if v != v or v > acc: acc = v
      at[T](y, ob)[] = acc

proc cpuReduce(dev: Device, op: ReduceOp, x: View, axis: int, y: View
              ): Result[void, ComputeError] {.nimcall, raises: [], gcsafe.} =
  case x.dtype
  of dtFloat32: reduceT[float32](op, x, axis, y)
  of dtFloat64: reduceT[float64](op, x, axis, y)
  else: return err(computeErr(cekDtype, "cpu reduce: " & $x.dtype))
  ok()

proc softmaxT[T: float32 | float64](x: View, axis: int, y: View) =
  ## Line by line along `axis`, as ml_core's `softmaxKernel` did: the max by
  ## `>` from the first element, exp(x - max) in the operand's type, their
  ## sum in that type, then the division.
  let n = x.dims[axis]
  let xs = x.strides[axis]
  let ys = y.strides[axis]
  var lineDims = x.dims
  lineDims[axis] = 1
  walk(lineDims, x.strides, y.strides, y.strides):
    var m = at[T](x, oa)[]
    for i in 1 ..< n:
      let v = at[T](x, oa + i * xs)[]
      if v > m: m = v
    var total: T = 0
    for i in 0 ..< n:
      let e = exp(at[T](x, oa + i * xs)[] - m)
      at[T](y, ob + i * ys)[] = e
      total += e
    for i in 0 ..< n:
      at[T](y, ob + i * ys)[] = at[T](y, ob + i * ys)[] / total

proc cpuSoftmax(dev: Device, x: View, axis: int, y: View
               ): Result[void, ComputeError] {.nimcall, raises: [], gcsafe.} =
  case x.dtype
  of dtFloat32: softmaxT[float32](x, axis, y)
  of dtFloat64: softmaxT[float64](x, axis, y)
  else: return err(computeErr(cekDtype, "cpu softmax: " & $x.dtype))
  ok()

# --- matrix product -------------------------------------------------------

proc widened(v: View, to: DType): View {.raises: [].} =
  ## A contiguous host copy of `v` in `to`, owned by a CPU buffer.
  let bytes = elementCount(v.dims) * dtypeSize(to)
  let handle = allocShared0(max(bytes, 1))
  let buf = Buffer(device: v.buffer.device, handle: handle, byteLen: bytes, host: handle)
  noteAllocated()
  result = View(buffer: buf, offset: 0, dtype: to, dims: v.dims,
                strides: contiguousStrides(v.dims))
  let target = result
  if v.dtype == dtBFloat16 and v.isContiguous and to in {dtFloat32, dtFloat64}:
    # A frozen bfloat16 weight, widened once per product: the top 16 bits of
    # a float32, exactly what the general path gives, without its per-element
    # dispatch on the dtype.
    let src = cast[ptr UncheckedArray[uint16]](base(v))
    let count = elementCount(v.dims)
    if to == dtFloat32:
      let dst = cast[ptr UncheckedArray[float32]](handle)
      for i in 0 ..< count: dst[i] = bf16ToFloat32(src[i])
    else:
      let dst = cast[ptr UncheckedArray[float64]](handle)
      for i in 0 ..< count: dst[i] = float64(bf16ToFloat32(src[i]))
    return
  walk(v.dims, v.strides, target.strides, target.strides):
    storeF64(target, ob, loadF64(v, oa))

proc matrixLayout(v: View, trans: bool): tuple[trans: bool, ld: int] =
  ## How `gemmHost` reads the last two dims of `v`: row-major with a leading
  ## dimension, or the transpose of a row-major matrix.
  let r = v.dims.len
  if v.strides[r - 1] == 1 or v.dims[r - 1] == 1:
    (trans, max(v.strides[r - 2], v.dims[r - 1]))
  else:
    (not trans, max(v.strides[r - 1], v.dims[r - 2]))

proc rowMajorOrTransposed(v: View): bool =
  let r = v.dims.len
  v.strides[r - 1] == 1 or v.dims[r - 1] == 1 or v.strides[r - 2] == 1 or v.dims[r - 2] == 1

proc cpuSnake(dev: Device, x, a, inv, y, bias: Buffer, channels: int, p: SnakeParams
              ): Result[void, ComputeError] =
  template data(buf: Buffer): untyped = cast[ptr UncheckedArray[float32]](buf.host)
  for ch in 0..<channels:
    let b = if p.useBias != 0: data(bias)[p.bo+ch] else: 0'f32
    for t in 0..<p.t:
      let idx = ch*p.t+t
      let z = data(x)[p.xo+idx]+b
      let s = sin(z*data(a)[p.ao+ch])
      data(y)[p.yo+idx] = z + s*s*data(inv)[p.io+ch]
  ok()

proc cpuConv1d(dev: Device, x, w, y, bias, residual: Buffer, p: Conv1dParams
               ): Result[void, ComputeError] =
  template data(buf: Buffer): untyped = cast[ptr UncheckedArray[float32]](buf.host)
  let halves = cast[ptr UncheckedArray[HalfBits]](w.host)
  for o in 0..<p.oc:
    for j in 0..<p.n:
      var sum = 0'f32
      for i in 0..<p.ic:
        for tap in 0..<p.k:
          var at: int32
          if p.stride == 0:
            at = j - p.left + tap*p.dilation
          else:
            if j < tap or (j-tap) mod p.stride != 0: continue
            at = (j-tap) div p.stride
          if at >= 0 and at < p.t:
            let wi = p.wo + (o*p.ic+i)*p.k+tap
            let a = if (p.flags and 1) != 0: halfToFloat32(halves[wi]) else: data(w)[wi]
            sum += data(x)[p.xo + i*p.t + at]*a
      let idx = o*p.n+j
      if (p.flags and 2) != 0: sum += data(bias)[p.bo+o]
      if (p.flags and 4) != 0: sum += data(residual)[p.ro+idx]
      data(y)[p.yo+idx] = sum
  ok()

proc cpuGemvQ4K(dev: Device, weights, x, y: Buffer, rows, blocks: int, silu: bool
                ): Result[void, ComputeError] =
  let w = cast[ptr UncheckedArray[byte]](weights.host)
  let input = cast[ptr UncheckedArray[float32]](x.host)
  let output = cast[ptr UncheckedArray[float32]](y.host)
  template factor(i: int): float32 =
    halfToFloat32(HalfBits(uint16(w[i]) or (uint16(w[i+1]) shl 8)))
  for row in 0..<rows:
    var sum = 0'f32
    for b in 0..<blocks:
      let base = (row*blocks+b)*144
      let d = factor(base)
      let dm = factor(base+2)
      for g in 0..<8:
        let i = base+4+(g mod 4)
        let sc = if g < 4: w[i] and 63 else: (w[i+8] and 15) or ((w[i] shr 6) shl 4)
        let mn = if g < 4: w[i+4] and 63 else: (w[i+8] shr 4) or ((w[i+4] shr 6) shl 4)
        for j in 0..<32:
          let q = (w[base+16+32*(g div 2)+j] shr (4*(g mod 2))) and 15
          let weight = d*float32(sc)*float32(q)-dm*float32(mn)
          sum += weight * input[b*256+32*g+j]
    output[row] = if silu: sum / (1'f32 + exp(-sum)) else: sum
  ok()

proc cpuGemm(dev: Device, a, b, c: View, transA, transB, accumulate: bool
            ): Result[void, ComputeError] {.nimcall, raises: [], gcsafe.} =
  ## `ops` has checked the dims; inputs of another dtype than `c` (float16,
  ## bfloat16) are widened to `c`'s dtype first, as are inputs whose last two
  ## dims are neither row-major nor transposed.
  let aa = if a.dtype != c.dtype or not rowMajorOrTransposed(a): widened(a, c.dtype) else: a
  let bb = if b.dtype != c.dtype or not rowMajorOrTransposed(b): widened(b, c.dtype) else: b
  let r = c.dims.len
  let m = c.dims[r - 2]
  let n = c.dims[r - 1]
  let k = if transA: aa.dims[r - 2] else: aa.dims[r - 1]
  let (ta, lda) = matrixLayout(aa, transA)
  let (tb, ldb) = matrixLayout(bb, transB)
  let ldc = max(c.strides[r - 2], n)
  let batches = if r == 3: c.dims[0] else: 1
  for bi in 0 ..< batches:
    let oa = if r == 3: bi * aa.strides[0] else: 0
    let ob = if r == 3: bi * bb.strides[0] else: 0
    let oc = if r == 3: bi * c.strides[0] else: 0
    case c.dtype
    of dtFloat32:
      ? gemmHost[float32](ta, tb, m, n, k,
          cast[ptr UncheckedArray[float32]](at[float32](aa, oa)), lda,
          cast[ptr UncheckedArray[float32]](at[float32](bb, ob)), ldb,
          cast[ptr UncheckedArray[float32]](at[float32](c, oc)), ldc, accumulate)
    of dtFloat64:
      ? gemmHost[float64](ta, tb, m, n, k,
          cast[ptr UncheckedArray[float64]](at[float64](aa, oa)), lda,
          cast[ptr UncheckedArray[float64]](at[float64](bb, ob)), ldb,
          cast[ptr UncheckedArray[float64]](at[float64](c, oc)), ldc, accumulate)
    else:
      return err(computeErr(cekDtype, "cpu gemm: output " & $c.dtype))
  ok()

# --- rows by number -------------------------------------------------------

proc cpuGatherRows(dev: Device, table, ids, dst: View): Result[void, ComputeError] {.nimcall, raises: [], gcsafe.} =
  ## Row by row: the same bytes when the dtypes agree, the element conversion of `copy`
  ## otherwise (a bfloat16 row widens exactly).
  let width = if table.dims[0] == 0: 0 else: elementCount(table.dims) div table.dims[0]
  let idp = cast[ptr UncheckedArray[int32]](base(ids))
  for i in 0 ..< ids.dims[0]:
    let r = int(idp[i])
    if table.dtype == dst.dtype:
      let size = dtypeSize(table.dtype)
      if width > 0:
        copyMem(cast[pointer](base(dst) + uint(i * width * size)),
                cast[pointer](base(table) + uint(r * width * size)), width * size)
    else:
      let casting = drops(table, dst)
      var dropped = false
      for j in 0 ..< width:
        let v = loadF64(table, r * width + j)
        if casting and v != v: dropped = true
        storeF64(dst, i * width + j, v)
      if dropped: noteDrop(dev, ndCast)
  ok()

proc scatterAddT[T: float32 | float64](src, ids, dst: View) =
  let width = if dst.dims[0] == 0: 0 else: elementCount(dst.dims) div dst.dims[0]
  let (sp, dp) = (flat[T](src), flat[T](dst))
  let idp = cast[ptr UncheckedArray[int32]](base(ids))
  for i in 0 ..< ids.dims[0]:
    let r = int(idp[i])
    for j in 0 ..< width: dp[r * width + j] += sp[i * width + j]

proc cpuScatterAddRows(dev: Device, src, ids, dst: View): Result[void, ComputeError] {.nimcall, raises: [], gcsafe.} =
  case dst.dtype
  of dtFloat32: scatterAddT[float32](src, ids, dst)
  of dtFloat64: scatterAddT[float64](src, ids, dst)
  else: return err(computeErr(cekDtype, "cpu scatterAddRows: " & $dst.dtype))
  ok()

# --- the device -----------------------------------------------------------

proc newCpuDevice*(): Device {.raises: [].} =
  result = Device(
    caps: Capabilities(name: "cpu", dtypes: mathDtypes, hostVisible: true),
    backend: Backend(
      alloc: cpuAlloc, free: cpuFree, hostPointer: cpuHostPointer,
      copyIn: cpuCopyIn, copyOut: cpuCopyOut, sync: cpuSync, trim: cpuTrim,
      copyView: cpuCopyView, fill: cpuFill, gemm: cpuGemm, gemvQ4K: cpuGemvQ4K, conv1d: cpuConv1d, snakeBeta: cpuSnake,
      unary: cpuUnary, unaryBackward: cpuUnaryBackward, binary: cpuBinary, reduce: cpuReduce,
      softmax: cpuSoftmax, rmsNorm: cpuRmsNorm, rmsNormBackward: cpuRmsNormBackward,
      rope: cpuRope, causalMask: cpuCausalMask,
      crossEntropyChunk: cpuCrossEntropyChunk, crossEntropyChunkBackward: cpuCrossEntropyChunkBackward,
      gatedDeltaRule: cpuGatedDeltaRule, gatedDeltaRuleBackward: cpuGatedDeltaRuleBackward,
      causalConv1d: cpuCausalConv1d, causalConv1dBackward: cpuCausalConv1dBackward,
      gatherRows: cpuGatherRows, scatterAddRows: cpuScatterAddRows,
      l2Normalize: cpuL2Normalize, l2NormalizeBackward: cpuL2NormalizeBackward,
      ssmScan: cpuSsmScan, ssmScanBackward: cpuSsmScanBackward,
      emaScan: cpuEmaScan, emaScanBackward: cpuEmaScanBackward, adamW: cpuAdamW))
  # 32 bytes that cannot be allocated leave the device without a record of dropped NaN;
  # `takeNanDrops` then answers cekUnsupported for it (ND-5), so the
  # failure reaches whoever asks for the record.
  if openNanFlags(result).isErr: result.nanFlags = nil
