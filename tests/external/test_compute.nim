## E tests of the compute interface (COMPUTE-01 to 15,
## COMPUTE-16 to 20).
##
## Every operation is checked on every device this build compiled in, against
## an oracle written here in plain float64 loops (not against the CPU
## backend, which is one of the devices under test). Run with `nim test` for
## the CPU alone and `nim testMetal` to add Metal.

import std/[unittest, math, strutils, sequtils]

# The float32 formula COMPUTE-13 holds the CPU to is written out below; C's
# default contraction would fuse its a*b + c and give other bits than the
# unfused formula it states (CT-7).
{.localPassC: "-ffp-contract=off".}
import llm_quantize/codec/fp16
import compute
import compute/cpu/backend as cpuBackend

# --- helpers --------------------------------------------------------------

proc lcg(state: var uint64): float64 =
  ## Uniform in [-1, 1), deterministic.
  state = state * 6364136223846793005'u64 + 1442695040888963407'u64
  float64(state shr 11) / float64(1'u64 shl 53) * 2.0 - 1.0

proc randoms(n: int, seed: uint64): seq[float64] =
  var s = seed
  for _ in 0 ..< n: result.add lcg(s)

proc encode(dtype: DType, values: openArray[float64]): seq[byte] =
  let size = dtypeSize(dtype)
  result = newSeq[byte](values.len * size)
  for i, x in values:
    case dtype
    of dtFloat32:
      let f = float32(x)
      copyMem(addr result[i * size], unsafeAddr f, size)
    of dtFloat64:
      var f = x
      copyMem(addr result[i * size], addr f, size)
    of dtBFloat16:
      var h = bf16FromFloat32(float32(x))
      copyMem(addr result[i * size], addr h, size)
    of dtFloat16:
      var h = halfFromFloat32(float32(x))
      copyMem(addr result[i * size], addr h, size)
    of dtInt32:
      var v = int32(x)
      copyMem(addr result[i * size], addr v, size)
    else: doAssert false, "encode: " & $dtype

proc decodeAt(dtype: DType, bytes: seq[byte], i: int): float64 =
  let size = dtypeSize(dtype)
  case dtype
  of dtFloat32:
    var f: float32
    copyMem(addr f, unsafeAddr bytes[i * size], size)
    float64(f)
  of dtFloat64:
    var f: float64
    copyMem(addr f, unsafeAddr bytes[i * size], size)
    f
  of dtBFloat16, dtFloat16:
    var h: uint16
    copyMem(addr h, unsafeAddr bytes[i * size], size)
    float64(if dtype == dtBFloat16: bf16ToFloat32(h) else: halfToFloat32(h))
  of dtInt32:
    var v: int32
    copyMem(addr v, unsafeAddr bytes[i * size], size)
    float64(v)
  else:
    doAssert false, "decode: " & $dtype
    0.0

proc upload(dev: Device, dtype: DType, dims: openArray[int], values: openArray[float64]): View =
  result = newView(dev, dtype, dims).get
  writeBytes(result.buffer, 0, encode(dtype, values)).get

proc download(v: View): seq[float64] =
  ## The view's elements in row-major order, whatever its strides.
  let bytes = readBytes(v.buffer, 0, v.buffer.byteLen).get
  let size = dtypeSize(v.dtype)
  let n = elementCount(v.dims)
  var idx = newSeq[int](v.dims.len)
  for _ in 0 ..< n:
    var off = 0
    for d in 0 ..< v.dims.len: off += idx[d] * v.strides[d]
    result.add decodeAt(v.dtype, bytes, v.offset div size + off)
    var d = v.dims.high
    while d >= 0:
      inc idx[d]
      if idx[d] < v.dims[d]: break
      idx[d] = 0
      dec d

proc close(got, want: float64, rel, abs: float64): bool =
  if want != want: return got != got
  if want == Inf or want == NegInf: return got == want
  abs(got - want) <= abs + rel * abs(want)

proc allClose(got, want: seq[float64], rel, abs: float64): bool =
  if got.len != want.len: return false
  for i in 0 ..< got.len:
    if not close(got[i], want[i], rel, abs):
      echo "    element ", i, ": got ", got[i], " want ", want[i]
      return false
  true

proc devices(): seq[Device] =
  for name in compiledDevices(): result.add selectDevice(name).get

# Tolerances of design decision 8: float64 results, and the float32
# results of the operations CT-9 does not list.
const
  relPointwise = 1e-5
  relGemm = 1e-4
  absFloor = 1e-6

# CT-9: float32 results against the reference value, the
# operation computed in float64 from the stored inputs and rounded to float32.
const
  u32 = pow(2.0, -24)     ## float32's unit roundoff
  tau = pow(2.0, -126)    ## the floor for a subnormal a device flushes to 0 (CT-8)

proc f32(x: float64): float64 = float64(float32(x))

proc ulp32(r: float64): float64 =
  ## The float32 ulp at r: the spacing of the binade of |r|, 2^-149 below the normal range.
  if r != r or r == 0.0 or abs(r) == Inf: return pow(2.0, -149)
  let e = frexp(abs(r)).exp
  max(pow(2.0, float64(e - 24)), pow(2.0, -149))

proc sameBits(got, want: float64): bool =
  ## Equal as float32 bits, NaN payloads aside: -0 and +0 differ.
  if want != want: return got != got
  got == want and signbit(got) == signbit(want)

proc within(got, want, bound: float64): bool =
  ## |got - want| <= bound, NaN where the reference is NaN and the same infinity; a bound
  ## of 0 asks for the same bits.
  if bound == 0.0 or want != want or abs(want) == Inf: return sameBits(got, want)
  abs(got - want) <= bound

proc allWithin(got, want, bounds: seq[float64]): bool =
  if got.len != want.len: return false
  for i in 0 ..< got.len:
    if not within(got[i], want[i], bounds[i]):
      echo "    element ", i, ": got ", got[i], " want ", want[i], " bound ", bounds[i],
           " (", abs(got[i] - want[i]) / ulp32(want[i]), " ulp)"
      return false
  true

proc unaryBound(op: UnaryOp, x, r: float64): float64 =
  ## CT-9's allowance for a float32 unary result whose reference value is r, at input x.
  case op
  of uoExp, uoLog: 4 * ulp32(r) + tau
  of uoTanh: 5 * ulp32(r) + tau
  of uoSigmoid, uoSilu, uoSoftplus: 8 * ulp32(r) + tau
  of uoGeluTanh: 8 * ulp32(r) + 4 * u32 * abs(x) + tau
  of uoNeg, uoAbs, uoSquare, uoScale, uoClamp, uoRelu, uoSqrt, uoSignedSqrt: 0.0

proc sumBound(xs: openArray[float64]): float64 =
  ## CT-9 for a float32 sum of n terms: (n - 1) u sum|x_i| + tau.
  var s = 0.0
  for x in xs: s += abs(x)
  float64(max(xs.len - 1, 0)) * u32 * s + tau

proc roundedParams(p: UnaryParams): UnaryParams =
  ## CT-2: the operation's numbers rounded to float32 once.
  UnaryParams(alpha: f32(p.alpha), lo: f32(p.lo), hi: f32(p.hi), floor: f32(p.floor))

proc sigmoid(x: float64): float64 = 1.0 / (1.0 + exp(-x))
proc log1p(x: float64): float64 {.importc: "log1p", header: "<math.h>", noSideEffect.}

proc oracleUnary(op: UnaryOp, p: UnaryParams, x: float64): float64 =
  case op
  of uoNeg: -x
  of uoAbs: abs(x)
  of uoSquare: x * x
  of uoScale: x * p.alpha
  of uoClamp: min(max(x, p.lo), p.hi)
  of uoRelu: max(x, 0.0)
  of uoSqrt: sqrt(x)
  of uoExp: exp(x)
  of uoLog: ln(x)
  of uoTanh: tanh(x)
  of uoSigmoid: sigmoid(x)
  of uoSilu: x * sigmoid(x)
  of uoSoftplus: (if x > 20.0: x else: log1p(exp(x)))
  of uoSignedSqrt: copySign(sqrt(max(abs(x), p.floor)), x)
  of uoGeluTanh: 0.5 * x * (1.0 + tanh(sqrt(2.0 / PI) * (x + 0.044715 * x * x * x)))

proc oracleGemm(a, b: seq[float64], m, n, k: int, transA, transB: bool): seq[float64] =
  result = newSeq[float64](m * n)
  for i in 0 ..< m:
    for j in 0 ..< n:
      var s = 0.0
      for l in 0 ..< k:
        let av = if transA: a[l * m + i] else: a[i * k + l]
        let bv = if transB: b[j * k + l] else: b[l * n + j]
        s += av * bv
      result[i * n + j] = s

# --- COMPUTE-01 -----------------------------------------------------------

suite "COMPUTE-01: choosing a device by name":
  # SPEC: COMPUTE-01
  test "Given this build When auto and cpu are asked for Then each opens, and cpu twice is one device":
    let auto = selectDevice("auto")
    check auto.isOk
    check auto.get.caps.name == compiledDevices()[0]
    check selectDevice("cpu").get == selectDevice("cpu").get
    check compiledDevices()[^1] == "cpu"

  # SPEC: COMPUTE-01
  test "Given a name not compiled in When it is asked for Then cekDevice names what the build has":
    let r = selectDevice("tpu")
    check r.isErr
    check r.error.kind == cekDevice
    check "cpu" in r.error.msg
    when not defined(computeMetal):
      let m = selectDevice("metal")
      check m.isErr and m.error.kind == cekDevice and "cpu" in m.error.msg

# --- COMPUTE-02 -----------------------------------------------------------

proc roundTrip(dev: Device): bool =
  let buf = allocBuffer(dev, 1000).get
  let zeros = readBytes(buf, 0, 1000).get
  if zeros.anyIt(it != 0): return false
  var pattern = newSeq[byte](1000)
  for i in 0 ..< 1000: pattern[i] = byte((i * 37 + 11) and 0xFF)
  writeBytes(buf, 0, pattern).get
  readBytes(buf, 0, 1000).get == pattern

suite "COMPUTE-02: buffers":
  # SPEC: COMPUTE-02
  test "Given each device When bytes are written and read back Then they match, and a new buffer reads zero":
    for dev in devices():
      check roundTrip(dev)

  # SPEC: COMPUTE-02
  test "Given buffers whose references are dropped When they go Then the live count returns to where it was":
    for dev in devices():
      let before = liveBuffers()
      for _ in 0 ..< 10:
        check roundTrip(dev)
      check liveBuffers() == before

# --- COMPUTE-03 -----------------------------------------------------------

proc unaryAt(op: UnaryOp, p: UnaryParams, x: float64): float64 =
  ## The CPU device's value at one float64 point, for the central difference.
  let dev = selectDevice("cpu").get
  let xv = upload(dev, dtFloat64, [1], [x])
  let yv = newView(dev, dtFloat64, [1]).get
  unary(op, xv, yv, p).get
  download(yv)[0]

suite "COMPUTE-03: each operation agrees with the oracle on each device":
  # SPEC: COMPUTE-03
  test "Given random float32 and float64 inputs When every unary operation runs Then results match":
    let p = UnaryParams(alpha: 1.75, lo: -0.3, hi: 0.4, floor: 0.05)
    for dev in devices():
      for dt in [dtFloat32, dtFloat64]:
        if dt notin dev.caps.dtypes: continue
        let xs = randoms(60, 7).mapIt(it * 3.0)
        for op in UnaryOp:
          let input = if op in {uoSqrt, uoLog}: xs.mapIt(abs(it) + 0.01) else: xs
          let x = upload(dev, dt, [3, 4, 5], input)
          let y = newView(dev, dt, [3, 4, 5]).get
          check unary(op, x, y, p).isOk
          let stored = download(x)
          checkpoint($dev.caps.name & " " & $dt & " " & $op)
          if dt == dtFloat32:
            # CT-9
            let want = stored.mapIt(f32(oracleUnary(op, roundedParams(p), it)))
            check allWithin(download(y), want, toSeq(0 ..< want.len).mapIt(unaryBound(op, stored[it], want[it])))
          else:
            check allClose(download(y), stored.mapIt(oracleUnary(op, p, it)), relPointwise, absFloor)

  # SPEC: COMPUTE-03
  test "Given each unary operation When its gradient runs Then it matches the central difference in float64 and agrees across devices":
    let p = UnaryParams(alpha: 1.75, lo: -0.3, hi: 0.4, floor: 0.05)
    # Points away from the kinks (0, the clamp ends, the floor, 20) so that
    # the central difference is meaningful.
    let xs = @[-2.3, -1.1, -0.7, -0.2, 0.15, 0.33, 0.9, 1.7, 2.6, 25.0]
    let gs = @[0.5, -1.25, 2.0, 0.75, -0.4, 1.5, -2.0, 0.3, 1.1, -0.6]
    for op in UnaryOp:
      let pts = if op in {uoSqrt, uoLog}: xs.mapIt(abs(it) + 0.01) else: xs
      # Reference: float64 on the CPU against the central difference.
      let cpu = selectDevice("cpu").get
      let x = upload(cpu, dtFloat64, [pts.len], pts)
      let y = newView(cpu, dtFloat64, [pts.len]).get
      check unary(op, x, y, p).isOk
      let g = upload(cpu, dtFloat64, [gs.len], gs)
      let dx = newView(cpu, dtFloat64, [pts.len]).get
      check unaryBackward(op, x, y, g, dx, p).isOk
      let got = download(dx)
      for i, v in pts:
        let h = 1e-6 * max(1.0, abs(v))
        let fd = (unaryAt(op, p, v + h) - unaryAt(op, p, v - h)) / (2 * h) * gs[i]
        checkpoint($op & " at " & $v & ": got " & $got[i] & " want " & $fd)
        check close(got[i], fd, 1e-3, 1e-6)
      # Every device against the CPU reference in float32.
      for dev in devices():
        if dtFloat32 notin dev.caps.dtypes: continue
        let xf = upload(dev, dtFloat32, [pts.len], pts)
        let yf = newView(dev, dtFloat32, [pts.len]).get
        check unary(op, xf, yf, p).isOk
        let gf = upload(dev, dtFloat32, [gs.len], gs)
        let dxf = newView(dev, dtFloat32, [pts.len]).get
        check unaryBackward(op, xf, yf, gf, dxf, p).isOk
        checkpoint($dev.caps.name & " " & $op)
        check allClose(download(dxf), got, 1e-5, 1e-5)

  # SPEC: COMPUTE-03
  test "Given operands of different dims When a binary operation broadcasts them Then results match":
    for dev in devices():
      for dt in [dtFloat32, dtFloat64]:
        if dt notin dev.caps.dtypes: continue
        let av = randoms(12, 3)
        let bv = randoms(5, 4).mapIt(it + 2.0)
        let a = upload(dev, dt, [3, 1, 4], av)
        let b = upload(dev, dt, [5, 1], bv)
        let y = newView(dev, dt, [3, 5, 4]).get
        for op in BinaryOp:
          check binary(op, a, b, y).isOk
          let sa = download(a)
          let sb = download(b)
          var want: seq[float64]
          for i in 0 ..< 3:
            for j in 0 ..< 5:
              for k in 0 ..< 4:
                let x = sa[i * 4 + k]
                let z = sb[j]
                want.add(case op
                  of boAdd: x + z
                  of boSub: x - z
                  of boMul: x * z
                  of boDiv: x / z
                  of boMax: max(x, z)
                  of boMin: min(x, z))
          checkpoint($dev.caps.name & " " & $dt & " " & $op)
          if dt == dtFloat32: check download(y) == want.mapIt(f32(it))   # CT-9: the same bits
          else: check allClose(download(y), want, relPointwise, absFloor)

  # SPEC: COMPUTE-03
  test "Given a rank-3 input When it is summed, averaged and maxed over each axis Then results match":
    for dev in devices():
      for dt in [dtFloat32, dtFloat64]:
        if dt notin dev.caps.dtypes: continue
        let xv = randoms(60, 11)
        let x = upload(dev, dt, [3, 5, 4], xv)
        let sx = download(x)
        let dims = [3, 5, 4]
        for axis in 0 ..< 3:
          var outDims = @dims
          outDims[axis] = 1
          for op in ReduceOp:
            let y = newView(dev, dt, outDims).get
            check reduce(op, x, axis, y).isOk
            var want, bounds: seq[float64]
            for i in 0 ..< outDims[0]:
              for j in 0 ..< outDims[1]:
                for k in 0 ..< outDims[2]:
                  var acc = if op == roMax: NegInf else: 0.0
                  var line: seq[float64]
                  for t in 0 ..< dims[axis]:
                    var idx = [i, j, k]
                    idx[axis] = t
                    let v = sx[idx[0] * 20 + idx[1] * 4 + idx[2]]
                    line.add v
                    if op == roMax: acc = max(acc, v) else: acc += v
                  if op == roMean: acc /= float64(dims[axis])
                  want.add acc
                  # CT-9
                  bounds.add(case op
                    of roMax: 0.0
                    of roSum: sumBound(line)
                    of roMean: sumBound(line) / float64(dims[axis]) + ulp32(f32(acc)))
            checkpoint($dev.caps.name & " " & $dt & " " & $op & " axis " & $axis)
            if dt == dtFloat32: check allWithin(download(y), want.mapIt(f32(it)), bounds)
            else: check allClose(download(y), want, relPointwise, absFloor)

  # SPEC: COMPUTE-03
  test "Given an empty axis When it is reduced Then the sum is 0 and a mean or a max is refused":
    for dev in devices():
      let x = newView(dev, dtFloat32, [2, 0, 3]).get
      let y = upload(dev, dtFloat32, [2, 1, 3], [9.0, 9, 9, 9, 9, 9])
      check reduce(roSum, x, 1, y).isOk
      check download(y) == @[0.0, 0, 0, 0, 0, 0]
      for op in [roMean, roMax]:
        let r = reduce(op, x, 1, y)
        check r.isErr and r.error.kind == cekShape

  # SPEC: COMPUTE-03
  test "Given a NaN in the input When max reduces over it Then the max is NaN":
    for dev in devices():
      let x = upload(dev, dtFloat32, [1, 4], [1.0, NaN, 3.0, 2.0])
      let y = newView(dev, dtFloat32, [1, 1]).get
      check reduce(roMax, x, 1, y).isOk
      check download(y)[0].isNaN

  # SPEC: COMPUTE-03
  test "Given large logits When softmax runs over an axis Then each line sums to 1 and matches":
    for dev in devices():
      for dt in [dtFloat32, dtFloat64]:
        if dt notin dev.caps.dtypes: continue
        let xv = randoms(24, 5).mapIt(it * 400.0)
        let x = upload(dev, dt, [2, 3, 4], xv)
        let sx = download(x)
        for axis in 0 ..< 3:
          let y = newView(dev, dt, [2, 3, 4]).get
          check softmax(x, axis, y).isOk
          let dims = [2, 3, 4]
          let strides = [12, 4, 1]
          var want, bounds = newSeq[float64](24)
          for flat in 0 ..< 24:
            let start = flat - ((flat div strides[axis]) mod dims[axis]) * strides[axis]
            var m = NegInf
            for t in 0 ..< dims[axis]: m = max(m, sx[start + t * strides[axis]])
            var s = 0.0
            var spread = 0.0
            for t in 0 ..< dims[axis]:
              s += exp(sx[start + t * strides[axis]] - m)
              spread = max(spread, abs(sx[start + t * strides[axis]] - m))
            want[flat] = exp(sx[flat] - m) / s
            # CT-9: (n + 6 + max|x_i - m|) u r + tau
            bounds[flat] = (float64(dims[axis]) + 6 + spread) * u32 * f32(want[flat]) + tau
          checkpoint($dev.caps.name & " " & $dt & " axis " & $axis)
          if dt == dtFloat32: check allWithin(download(y), want.mapIt(f32(it)), bounds)
          else: check allClose(download(y), want, relPointwise, absFloor)

  # SPEC: COMPUTE-03
  test "Given every transpose flag and accumulate When gemm runs Then the product matches":
    for dev in devices():
      for dt in [dtFloat32, dtFloat64]:
        if dt notin dev.caps.dtypes: continue
        let (m, n, k) = (7, 9, 13)
        for transA in [false, true]:
          for transB in [false, true]:
            let av = randoms(m * k, 21)
            let bv = randoms(k * n, 22)
            let a = upload(dev, dt, (if transA: [k, m] else: [m, k]), av)
            let b = upload(dev, dt, (if transB: [n, k] else: [k, n]), bv)
            let c = upload(dev, dt, [m, n], randoms(m * n, 23))
            let before = download(c)
            check gemm(a, b, c, transA, transB, accumulate = true).isOk
            let prod = oracleGemm(download(a), download(b), m, n, k, transA, transB)
            checkpoint($dev.caps.name & " " & $dt & " " & $transA & " " & $transB)
            if dt == dtFloat32:
              # CT-9: k u sum|a||b| + tau, and an accumulating product adds
              # the existing value as one more term.
              let mags = oracleGemm(download(a).mapIt(abs(it)), download(b).mapIt(abs(it)), m, n, k, transA, transB)
              check allWithin(download(c), toSeq(0 ..< m * n).mapIt(f32(before[it] + prod[it])),
                              toSeq(0 ..< m * n).mapIt(float64(k + 1) * u32 * (mags[it] + abs(before[it])) + tau))
              check gemm(a, b, c, transA, transB).isOk
              check allWithin(download(c), prod.mapIt(f32(it)), mags.mapIt(float64(k) * u32 * it + tau))
            else:
              check allClose(download(c), toSeq(0 ..< m * n).mapIt(before[it] + prod[it]), relGemm, absFloor)
              check gemm(a, b, c, transA, transB).isOk
              check allClose(download(c), prod, relGemm, absFloor)

  # SPEC: COMPUTE-03
  test "Given a batch with a repeated weight in bfloat16 and a transposed view When gemm runs Then it matches":
    for dev in devices():
      let (bs, m, n, k) = (3, 4, 6, 5)
      let av = randoms(bs * m * k, 31)
      let wv = randoms(k * n, 32)
      let a = upload(dev, dtFloat32, [bs, m, k], av)
      let w = upload(dev, dtBFloat16, [1, k, n], wv)
      let wRepeated = viewOf(w.buffer, dtBFloat16, [bs, k, n], [0, n, 1]).get
      let c = newView(dev, dtFloat32, [bs, m, n]).get
      check gemm(a, wRepeated, c).isOk
      let sa = download(a)
      let sw = download(w)
      var want: seq[float64]
      for bi in 0 ..< bs:
        want.add oracleGemm(sa[bi * m * k ..< (bi + 1) * m * k], sw, m, n, k, false, false)
      check allClose(download(c), want, relGemm, absFloor)
      # The same weight under a float64 product, on a device that takes float64.
      if dtFloat64 in dev.caps.dtypes:
        let a64 = upload(dev, dtFloat64, [bs, m, k], sa)
        let c64 = newView(dev, dtFloat64, [bs, m, n]).get
        check gemm(a64, wRepeated, c64).isOk
        check allClose(download(c64), want, 1e-12, 1e-12)
      # a [m, k] seen through its transpose's storage: strides (1, m)
      let stored = upload(dev, dtFloat32, [k, m], randoms(k * m, 33))
      let aT = viewOf(stored.buffer, dtFloat32, [m, k], [1, m]).get
      let b2 = upload(dev, dtFloat32, [k, n], randoms(k * n, 34))
      let c2 = newView(dev, dtFloat32, [m, n]).get
      check gemm(aT, b2, c2).isOk
      check allClose(download(c2), oracleGemm(download(aT), download(b2), m, n, k, false, false),
                     relGemm, absFloor)

  # SPEC: COMPUTE-03
  test "Given views of each dtype When copy converts between them Then values round as specified":
    for dev in devices():
      let xv = @[1.0 + pow(2.0, -8), -2.5, 3.9, -3.9, NaN, 1e10, -1e10, 0.0]
      let x = upload(dev, dtFloat32, [8], xv)
      let bf = newView(dev, dtBFloat16, [8]).get
      check copy(x, bf).isOk
      let stored = download(x)
      check download(bf)[0 .. 3] == stored[0 .. 3].mapIt(float64(bf16ToFloat32(bf16FromFloat32(float32(it)))))
      let ints = newView(dev, dtInt32, [8]).get
      check copy(x, ints).isOk
      check download(ints) == @[1.0, -2.0, 3.0, -3.0, 0.0, float64(high(int32)), float64(low(int32)), 0.0]
      # a strided source: every other element
      let src = upload(dev, dtFloat32, [6], [0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
      let evens = viewOf(src.buffer, dtFloat32, [3], [2]).get
      let dst = newView(dev, dtFloat32, [3]).get
      check copy(evens, dst).isOk
      check download(dst) == @[0.0, 2.0, 4.0]
      check fill(dst, 0.5).isOk
      check download(dst) == @[0.5, 0.5, 0.5]

  # SPEC: COMPUTE-03
  test "Given views with no elements When operations run on them Then they succeed and write nothing":
    for dev in devices():
      let e = newView(dev, dtFloat32, [0, 3]).get
      let f = newView(dev, dtFloat32, [0, 3]).get
      check unary(uoExp, e, f).isOk
      check binary(boAdd, e, e, f).isOk
      check copy(e, f).isOk

proc oracleRms(x, w: seq[float64], rows, n: int, eps: float64): seq[float64] =
  for r in 0 ..< rows:
    var ss = 0.0
    for j in 0 ..< n: ss += x[r * n + j] * x[r * n + j]
    let s = 1.0 / sqrt(ss / n.float64 + eps)
    for j in 0 ..< n: result.add x[r * n + j] * s * (if w.len > 0: w[j] else: 1.0)

suite "COMPUTE-03: the fused transformer operations agree with the oracle on each device":
  # SPEC: COMPUTE-03
  test "Given rows with and without a weight When rmsNorm runs Then it matches, and its gradients match the central difference":
    let (rows, n, eps) = (3, 8, 1e-6)
    let xv = randoms(rows * n, 61).mapIt(it * 2.0)
    let wv = randoms(n, 62).mapIt(it + 1.5)
    let gv = randoms(rows * n, 63)
    for dev in devices():
      for dt in [dtFloat32, dtFloat64]:
        if dt notin dev.caps.dtypes: continue
        let x = upload(dev, dt, [rows, n], xv)
        let w = upload(dev, dt, [n], wv)
        let y = newView(dev, dt, [rows, n]).get
        check rmsNorm(x, y, eps, some(w)).isOk
        checkpoint($dev.caps.name & " " & $dt)
        check allClose(download(y), oracleRms(download(x), download(w), rows, n, eps), relPointwise, absFloor)
        check rmsNorm(x, y, eps).isOk
        check allClose(download(y), oracleRms(download(x), @[], rows, n, eps), relPointwise, absFloor)
    # Gradients in float64 on the CPU: L = sum(g * rmsNorm(x, w)).
    let cpu = selectDevice("cpu").get
    proc loss(xs, ws: seq[float64]): float64 =
      let y = oracleRms(xs, ws, rows, n, eps)
      for i in 0 ..< y.len: result += gv[i] * y[i]
    let x = upload(cpu, dtFloat64, [rows, n], xv)
    let w = upload(cpu, dtFloat64, [n], wv)
    let g = upload(cpu, dtFloat64, [rows, n], gv)
    let dx = newView(cpu, dtFloat64, [rows, n]).get
    let dw = newView(cpu, dtFloat64, [n]).get
    check rmsNormBackward(x, g, eps, some(w), some(dx), some(dw)).isOk
    let gx = download(dx)
    let gw = download(dw)
    for i in 0 ..< rows * n:
      var up = xv
      var down = xv
      up[i] += 1e-6
      down[i] -= 1e-6
      check close(gx[i], (loss(up, wv) - loss(down, wv)) / 2e-6, 1e-4, 1e-7)
    for j in 0 ..< n:
      var up = wv
      var down = wv
      up[j] += 1e-6
      down[j] -= 1e-6
      check close(gw[j], (loss(xv, up) - loss(xv, down)) / 2e-6, 1e-4, 1e-7)

  # SPEC: COMPUTE-03
  test "Given positions and tables When rope runs and then runs inverse Then it matches the rotation and comes back":
    let (lanes, positions, d) = (6, 3, 8)
    let half = d div 2
    let xv = randoms(lanes * d, 71)
    var cv, sv: seq[float64]
    for p in 0 ..< positions:
      for i in 0 ..< half:
        let angle = float64(p + 1) * pow(10000.0, -float64(2 * i) / float64(d))
        cv.add cos(angle)
        sv.add sin(angle)
    for dev in devices():
      for dt in [dtFloat32, dtFloat64]:
        if dt notin dev.caps.dtypes: continue
        let x = upload(dev, dt, [lanes div positions, positions, d], xv)
        let c = upload(dev, dt, [positions, half], cv)
        let sn = upload(dev, dt, [positions, half], sv)
        let y = newView(dev, dt, [lanes div positions, positions, d]).get
        check rope(x, c, sn, y).isOk
        let sx = download(x)
        let sc = download(c)
        let ss = download(sn)
        var want = newSeq[float64](lanes * d)
        for l in 0 ..< lanes:
          let p = l mod positions
          for i in 0 ..< half:
            let (a, b) = (sx[l * d + i], sx[l * d + half + i])
            want[l * d + i] = a * sc[p * half + i] - b * ss[p * half + i]
            want[l * d + half + i] = b * sc[p * half + i] + a * ss[p * half + i]
        checkpoint($dev.caps.name & " " & $dt)
        check allClose(download(y), want, relPointwise, absFloor)
        let back = newView(dev, dt, [lanes div positions, positions, d]).get
        check rope(y, c, sn, back, inverse = true).isOk
        check allClose(download(back), sx, 1e-5, 1e-6)
        # The llama layout: the pairs are neighbours.
        check rope(x, c, sn, y, adjacent = true).isOk
        for l in 0 ..< lanes:
          let p = l mod positions
          for i in 0 ..< half:
            let (a, b) = (sx[l * d + 2 * i], sx[l * d + 2 * i + 1])
            want[l * d + 2 * i] = a * sc[p * half + i] - b * ss[p * half + i]
            want[l * d + 2 * i + 1] = b * sc[p * half + i] + a * ss[p * half + i]
        check allClose(download(y), want, relPointwise, absFloor)
        check rope(y, c, sn, back, inverse = true, adjacent = true).isOk
        check allClose(download(back), sx, 1e-5, 1e-6)

  # SPEC: COMPUTE-03
  test "Given a sequence shorter and longer than the kernel When causalConv1d runs and is differentiated Then it matches the convolution, its gradients match the central difference, and every device the CPU":
    for (t, c, k) in [(2, 3, 4), (9, 70, 4)]:
      let xv = randoms(t * c, uint64(101 + t))
      let wv = randoms(c * k, uint64(102 + t))
      let gv = randoms(t * c, uint64(103 + t))
      proc conv(x, w: seq[float64]): seq[float64] =
        result = newSeq[float64](t * c)
        for ti in 0 ..< t:
          for ci in 0 ..< c:
            for j in 0 ..< k:
              let src = ti - (k - 1) + j
              if src >= 0: result[ti * c + ci] += w[ci * k + j] * x[src * c + ci]
      proc loss(x, w: seq[float64]): float64 =
        let y = conv(x, w)
        for i in 0 ..< y.len: result += gv[i] * y[i]
      var reference: seq[seq[float64]]
      for dev in devices().filterIt(it.caps.name == "cpu") & devices().filterIt(it.caps.name != "cpu"):
        for dt in [dtFloat64, dtFloat32]:
          if dt notin dev.caps.dtypes: continue
          let (x, w, g) = (upload(dev, dt, [t, c], xv), upload(dev, dt, [c, k], wv), upload(dev, dt, [t, c], gv))
          let y = newView(dev, dt, [t, c]).get
          check causalConv1d(x, w, y).isOk
          checkpoint $dev.caps.name & " " & $dt & " " & $(t, c, k)
          check allClose(download(y), conv(download(x), download(w)), relPointwise, absFloor)
          let (dx, dw) = (newView(dev, dt, [t, c]).get, newView(dev, dt, [c, k]).get)
          check causalConv1dBackward(g, x, w, some(dx), some(dw)).isOk
          let got = @[download(dx), download(dw)]
          if dt == dtFloat64:
            reference = got
            for (which, n) in [(0, t * c), (1, c * k)]:
              for idx in [0, n div 2, n - 1]:
                var (xu, wu, xd, wd) = (xv, wv, xv, wv)
                if which == 0:
                  xu[idx] += 1e-6
                  xd[idx] -= 1e-6
                else:
                  wu[idx] += 1e-6
                  wd[idx] -= 1e-6
                check close(got[which][idx], (loss(xu, wu) - loss(xd, wd)) / 2e-6, 1e-6, 1e-8)
          else:
            for which in 0 .. 1: check allClose(got[which], reference[which], relPointwise, absFloor)

  # SPEC: COMPUTE-03
  test "Given ids naming rows, one of them twice, When rows are gathered and gradients scattered back Then the rows are the table's, bfloat16 widens exactly, and a row named twice receives both":
    for dev in devices():
      let (v, w) = (7, 5)
      let tv = randoms(v * w, 111)
      let idv = @[3.0, 0.0, 6.0, 3.0]
      let table = upload(dev, dtFloat32, [v, w], tv)
      let ids = rowIds(dev, idv.mapIt(int(it))).get
      let rows = newView(dev, dtFloat32, [4, w]).get
      check gatherRows(table, ids, rows).isOk
      let st = download(table)
      var want: seq[float64]
      for id in idv: want.add st[int(id) * w ..< int(id) * w + w]
      check download(rows) == want
      let bf = newView(dev, dtBFloat16, [v, w]).get
      check copy(table, bf).isOk
      check gatherRows(bf, ids, rows).isOk
      let sb = download(bf)
      want.setLen(0)
      for id in idv: want.add sb[int(id) * w ..< int(id) * w + w]
      check download(rows) == want
      let g = upload(dev, dtFloat32, [4, w], randoms(4 * w, 112))
      let back = newView(dev, dtFloat32, [v, w]).get
      check scatterAddRows(g, ids, back).isOk
      let sg = download(g)
      var wantBack = newSeq[float64](v * w)
      for i, id in idv:
        for j in 0 ..< w: wantBack[int(id) * w + j] = float64(float32(wantBack[int(id) * w + j] + sg[i * w + j]))
      check download(back) == wantBack
      let outside = rowIds(dev, [7]).get
      let r = gatherRows(table, outside, newView(dev, dtFloat32, [1, w]).get)
      check r.isErr and r.error.kind == cekShape
      check rowIds(dev, [-1]).isErr

  # SPEC: COMPUTE-03
  test "Given rows, one of them zero, When l2Normalize runs and is differentiated Then each row is x / max(|x|, eps), and the gradient matches the central difference and the CPU":
    let (rows, n, eps) = (4, 37, 1e-6)
    var xv = randoms(rows * n, 121)
    for j in 0 ..< n: xv[n + j] = 0.0          # row 1 is zero: it stays zero and takes g / eps
    let gv = randoms(rows * n, 122)
    proc normed(x: seq[float64]): seq[float64] =
      for r in 0 ..< rows:
        var ss = 0.0
        for j in 0 ..< n: ss += x[r * n + j] * x[r * n + j]
        let d = max(sqrt(ss), eps)
        for j in 0 ..< n: result.add x[r * n + j] / d
    proc loss(x: seq[float64]): float64 =
      let y = normed(x)
      for i in 0 ..< y.len: result += gv[i] * y[i]
    var reference: seq[float64]
    for dev in devices().filterIt(it.caps.name == "cpu") & devices().filterIt(it.caps.name != "cpu"):
      for dt in [dtFloat64, dtFloat32]:
        if dt notin dev.caps.dtypes: continue
        let (x, g) = (upload(dev, dt, [rows, n], xv), upload(dev, dt, [rows, n], gv))
        let (y, dx) = (newView(dev, dt, [rows, n]).get, newView(dev, dt, [rows, n]).get)
        check l2Normalize(x, y, eps).isOk
        checkpoint $dev.caps.name & " " & $dt
        check allClose(download(y), normed(download(x)), relPointwise, absFloor)
        check l2NormalizeBackward(x, g, dx, eps).isOk
        let got = download(dx)
        if dt == dtFloat64:
          reference = got
          for idx in [0, 2 * n + 5, rows * n - 1]:
            var (up, down) = (xv, xv)
            up[idx] += 1e-7
            down[idx] -= 1e-7
            check close(got[idx], (loss(up) - loss(down)) / 2e-7, 1e-5, 1e-7)
          check got[n ..< 2 * n] == gv[n ..< 2 * n].mapIt(it / eps)
        else:
          let scale = reference.mapIt(abs(it)).foldl(max(a, b))
          check allClose(got, reference, relPointwise, 1e-5 * scale)

  # SPEC: COMPUTE-03
  test "Given stacked queries and a cached prefix When causalMask runs Then later columns are filled, or zeroed for the gradient":
    for dev in devices():
      let (heads, q, cols, offset) = (2, 3, 5, 2)
      let xv = randoms(heads * q * cols, 81)
      let x = upload(dev, dtFloat32, [heads * q, cols], xv)
      let y = newView(dev, dtFloat32, [heads * q, cols]).get
      check causalMask(x, y, q, offset, -1e30).isOk
      let sx = download(x)
      var fill32 = -1e30'f32   # a variable, so the rounding to float32 happens
      let filled = float64(fill32)
      var want, wantGrad: seq[float64]
      for r in 0 ..< heads * q:
        for c in 0 ..< cols:
          let masked = c > (r mod q) + offset
          want.add(if masked: filled else: sx[r * cols + c])
          wantGrad.add(if masked: 0.0 else: sx[r * cols + c])
      check download(y) == want
      check causalMask(x, y, q, offset, -1e30, zeroMasked = true).isOk
      check download(y) == wantGrad
      let bad = causalMask(x, y, 4, 0, -1e30)
      check bad.isErr and bad.error.kind == cekShape
      # A window of 2: each query sees itself and the one key before it.
      check causalMask(x, y, q, offset, -1e30, window = 2).isOk
      var windowed: seq[float64]
      for r in 0 ..< heads * q:
        let qpos = (r mod q) + offset
        for c in 0 ..< cols:
          windowed.add(if c > qpos or c <= qpos - 2: filled else: sx[r * cols + c])
      check download(y) == windowed

# --- COMPUTE-06 -----------------------------------------------------------

proc oracleDelta(q, k, v, g, beta: seq[float64], t, h, dk, dv, gw: int
                ): tuple[o, final: seq[float64]] =
  ## The recurrence token by token in float64.
  result.o = newSeq[float64](t * h * dv)
  result.final = newSeq[float64](h * dk * dv)
  for hi in 0 ..< h:
    var s = newSeq[float64](dk * dv)
    for ti in 0 ..< t:
      let base = ti * h + hi
      var a = newSeq[float64](dk)
      for i in 0 ..< dk: a[i] = exp(g[base * gw + (if gw == 1: 0 else: i)])
      for i in 0 ..< dk:
        for j in 0 ..< dv: s[i * dv + j] *= a[i]
      for j in 0 ..< dv:
        var u = 0.0
        for i in 0 ..< dk: u += s[i * dv + j] * k[base * dk + i]
        let d = beta[base] * (v[base * dv + j] - u)
        for i in 0 ..< dk: s[i * dv + j] += k[base * dk + i] * d
      for j in 0 ..< dv:
        var o = 0.0
        for i in 0 ..< dk: o += s[i * dv + j] * q[base * dk + i]
        result.o[base * dv + j] = o
    for e in 0 ..< dk * dv: result.final[hi * dk * dv + e] = s[e]

suite "COMPUTE-06: the gated delta rule":
  # SPEC: COMPUTE-06
  test "Given lengths across the checkpoint blocks, heads, wide states and a per-channel decay When the rule runs and is differentiated on each device Then the read-out and the final state match the float64 recurrence, and the gradients match the central difference and the CPU":
    for (t, h, dk, dv, gw) in [(1, 1, 4, 3, 1), (17, 2, 16, 8, 1), (33, 2, 40, 70, 40), (20, 3, 8, 33, 1)]:
      let seed = uint64(t * 1000 + dk)
      let qv = randoms(t * h * dk, seed).mapIt(it * 0.3)
      let kv = randoms(t * h * dk, seed + 1).mapIt(it * 0.3)
      let vv = randoms(t * h * dv, seed + 2)
      let gv = randoms(t * h * gw, seed + 3).mapIt(-0.5 + 0.4 * it)
      let bv = randoms(t * h, seed + 4).mapIt(0.5 + 0.4 * it)
      let wo = randoms(t * h * dv, seed + 5)
      let wf = randoms(h * dk * dv, seed + 6)
      let want = oracleDelta(qv, kv, vv, gv, bv, t, h, dk, dv, gw)
      checkpoint $(t, h, dk, dv, gw)
      # The loss L = sum(wo * o) + sum(wf * final): its gradient as the reference.
      proc lossAt(q, k, v, g, b: seq[float64]): float64 =
        let r = oracleDelta(q, k, v, g, b, t, h, dk, dv, gw)
        for i in 0 ..< r.o.len: result += wo[i] * r.o[i]
        for i in 0 ..< r.final.len: result += wf[i] * r.final[i]
      var cpuGrads: seq[seq[float64]]
      # The CPU first: its float64 gradients are what the others are held to.
      for dev in devices().filterIt(it.caps.name == "cpu") & devices().filterIt(it.caps.name != "cpu"):
        for dt in [dtFloat64, dtFloat32]:
          if dt notin dev.caps.dtypes: continue
          let (q, k, v) = (upload(dev, dt, [t, h, dk], qv), upload(dev, dt, [t, h, dk], kv), upload(dev, dt, [t, h, dv], vv))
          let (g, b) = (upload(dev, dt, [t, h, gw], gv), upload(dev, dt, [t, h], bv))
          let o = newView(dev, dt, [t, h, dv]).get
          let final = newView(dev, dt, [h, dk, dv]).get
          let ck = newView(dev, dt, checkpointDims(t, h, dk, dv)).get
          check gatedDeltaRule(k, v, g, b, some(q), some(o), some(ck), some(final)).isOk
          let tol = if dt == dtFloat64: 1e-12 else: 1e-5
          checkpoint $dev.caps.name & " " & $dt
          check allClose(download(o), want.o, tol, tol)
          check allClose(download(final), want.final, tol, tol)
          # Both gradients at once: of the read-out and of the final state.
          let (dq, dk2, dv2, dg, db) = (newView(dev, dt, [t, h, dk]).get, newView(dev, dt, [t, h, dk]).get,
                                        newView(dev, dt, [t, h, dv]).get, newView(dev, dt, [t, h, gw]).get,
                                        newView(dev, dt, [t, h]).get)
          let dOut = upload(dev, dt, [t, h, dv], wo)
          let dFinal = upload(dev, dt, [h, dk, dv], wf)
          check gatedDeltaRuleBackward(k, v, g, b, ck, dk2, dv2, dg, db, some(q), some(dOut), some(dq),
                                       some(dFinal)).isOk
          let got = @[download(dq), download(dk2), download(dv2), download(dg), download(db)]
          if dev.caps.name == "cpu" and dt == dtFloat64:
            cpuGrads = got
            # central differences of a few entries of each operand
            let inputs = @[qv, kv, vv, gv, bv]
            for which in 0 ..< 5:
              for idx in [0, inputs[which].len div 2, inputs[which].len - 1]:
                var up = inputs
                var down = inputs
                up[which][idx] += 1e-6
                down[which][idx] -= 1e-6
                let fd = (lossAt(up[0], up[1], up[2], up[3], up[4]) -
                          lossAt(down[0], down[1], down[2], down[3], down[4])) / 2e-6
                checkpoint "operand " & $which & " entry " & $idx & ": got " & $got[which][idx] & " want " & $fd
                check close(got[which][idx], fd, 1e-4, 1e-6)
          elif dt == dtFloat32:
            for which in 0 ..< 5:
              checkpoint "operand " & $which
              var scale = 0.0
              for x in cpuGrads[which]: scale = max(scale, abs(x))
              check allClose(got[which], cpuGrads[which], 0.0, 1e-4 * scale)

# --- COMPUTE-11 -----------------------------------------------------------

proc oracleSsm(x, dt, a, b, c: seq[float64], t, h, p, g, n: int): seq[float64] =
  ## The Mamba-2 recurrence token by token in float64.
  result = newSeq[float64](t * h * p)
  for hi in 0 ..< h:
    let gi = hi div (h div g)
    var s = newSeq[float64](p * n)
    for ti in 0 ..< t:
      let step = dt[ti * h + hi]
      let decay = exp(step * a[hi])
      for pi in 0 ..< p:
        var acc = 0.0
        for ni in 0 ..< n:
          let k = (ti * g + gi) * n + ni
          s[pi * n + ni] = decay * s[pi * n + ni] + step * x[(ti * h + hi) * p + pi] * b[k]
          acc += s[pi * n + ni] * c[k]
        result[(ti * h + hi) * p + pi] = acc

suite "COMPUTE-11: the Mamba-2 scan":
  # SPEC: COMPUTE-11
  test "Given lengths across the checkpoint blocks, heads sharing groups and wide states When the scan runs and is differentiated on each device Then it matches the float64 recurrence, and the gradients match the central difference and the CPU":
    for (t, h, p, g, n) in [(1, 1, 3, 1, 4), (70, 4, 5, 2, 16), (130, 2, 40, 1, 40)]:
      let seed = uint64(t * 100 + p)
      let xv = randoms(t * h * p, seed)
      let dtv = randoms(t * h, seed + 1).mapIt(0.05 + 0.04 * (it + 1.0))
      let av = randoms(h, seed + 2).mapIt(-0.5 - 0.4 * (it + 1.0))
      let bv = randoms(t * g * n, seed + 3).mapIt(it * 0.5)
      let cv = randoms(t * g * n, seed + 4).mapIt(it * 0.5)
      let gv = randoms(t * h * p, seed + 5)
      let want = oracleSsm(xv, dtv, av, bv, cv, t, h, p, g, n)
      proc lossAt(ins: seq[seq[float64]]): float64 =
        let y = oracleSsm(ins[0], ins[1], ins[2], ins[3], ins[4], t, h, p, g, n)
        for i in 0 ..< y.len: result += gv[i] * y[i]
      checkpoint $(t, h, p, g, n)
      var reference: seq[seq[float64]]
      for dev in devices().filterIt(it.caps.name == "cpu") & devices().filterIt(it.caps.name != "cpu"):
        for dt in [dtFloat64, dtFloat32]:
          if dt notin dev.caps.dtypes: continue
          let cdt = if dtFloat64 in dev.caps.dtypes: dtFloat64 else: dtFloat32
          let (x, dtt, a) = (upload(dev, dt, [t, h, p], xv), upload(dev, dt, [t, h], dtv), upload(dev, dt, [h], av))
          let (b, c) = (upload(dev, dt, [t, g, n], bv), upload(dev, dt, [t, g, n], cv))
          let y = newView(dev, dt, [t, h, p]).get
          let ck = newView(dev, cdt, ssmCheckpointDims(t, h, p, n)).get
          check ssmScan(x, dtt, a, b, c, y, some(ck)).isOk
          let tol = if dt == dtFloat64: 1e-12 else: 1e-5
          checkpoint $dev.caps.name & " " & $dt
          check allClose(download(y), want, tol, tol)
          let gyv = upload(dev, dt, [t, h, p], gv)
          let outs = @[newView(dev, dt, [t, h, p]).get, newView(dev, dt, [t, h]).get, newView(dev, dt, [h]).get,
                       newView(dev, dt, [t, g, n]).get, newView(dev, dt, [t, g, n]).get]
          check ssmScanBackward(gyv, x, dtt, a, b, c, ck, some(outs[0]), some(outs[1]), some(outs[2]),
                                some(outs[3]), some(outs[4])).isOk
          let got = outs.mapIt(download(it))
          if dev.caps.name == "cpu" and dt == dtFloat64:
            reference = got
            let inputs = @[xv, dtv, av, bv, cv]
            for which in 0 ..< 5:
              for idx in [0, inputs[which].len div 2, inputs[which].len - 1]:
                var (up, down) = (inputs, inputs)
                up[which][idx] += 1e-6
                down[which][idx] -= 1e-6
                let fd = (lossAt(up) - lossAt(down)) / 2e-6
                checkpoint "operand " & $which & " entry " & $idx & ": got " & $got[which][idx] & " want " & $fd
                check close(got[which][idx], fd, 1e-5, 1e-7)
          elif dt == dtFloat32:
            for which in 0 ..< 5:
              checkpoint "operand " & $which
              let scale = reference[which].mapIt(abs(it)).foldl(max(a, b))
              check allClose(got[which], reference[which], 0.0, 1e-4 * scale)

# --- COMPUTE-12, COMPUTE-13 -----------------------------------------------

suite "COMPUTE-12: the moving average down a sequence":
  # SPEC: COMPUTE-12
  test "Given columns and a weight per row, the first being 1, When emaScan runs and is differentiated Then it is the moving average, and the gradients match the central difference and the CPU":
    let (t, d) = (37, 45)
    let xv = randoms(t * d, 131)
    var pv = randoms(t, 132).mapIt(0.5 + 0.45 * it)
    pv[0] = 1.0
    let gv = randoms(t * d, 133)
    proc ema(x, p: seq[float64]): seq[float64] =
      result = newSeq[float64](t * d)
      for j in 0 ..< d:
        var prev = 0.0
        for i in 0 ..< t:
          result[i * d + j] = p[i] * x[i * d + j] + (1.0 - p[i]) * prev
          prev = result[i * d + j]
    proc loss(x, p: seq[float64]): float64 =
      let y = ema(x, p)
      for i in 0 ..< y.len: result += gv[i] * y[i]
    var reference: seq[seq[float64]]
    for dev in devices().filterIt(it.caps.name == "cpu") & devices().filterIt(it.caps.name != "cpu"):
      for dt in [dtFloat64, dtFloat32]:
        if dt notin dev.caps.dtypes: continue
        let (x, p, g) = (upload(dev, dt, [t, d], xv), upload(dev, dt, [t], pv), upload(dev, dt, [t, d], gv))
        let y = newView(dev, dt, [t, d]).get
        check emaScan(x, p, y).isOk
        let tol = if dt == dtFloat64: 1e-12 else: 1e-5
        checkpoint $dev.caps.name & " " & $dt
        check allClose(download(y), ema(download(x), download(p)), tol, tol)
        let (dx, dp) = (newView(dev, dt, [t, d]).get, newView(dev, dt, [t]).get)
        check emaScanBackward(g, x, p, y, dx, dp).isOk
        let got = @[download(dx), download(dp)]
        if dt == dtFloat64:
          reference = got
          for (which, n) in [(0, t * d), (1, t)]:
            for idx in [1, n div 2, n - 1]:
              var (xu, pu, xd, pd) = (xv, pv, xv, pv)
              if which == 0:
                xu[idx] += 1e-6
                xd[idx] -= 1e-6
              else:
                pu[idx] += 1e-6
                pd[idx] -= 1e-6
              check close(got[which][idx], (loss(xu, pu) - loss(xd, pd)) / 2e-6, 1e-6, 1e-8)
        else:
          for which in 0 .. 1:
            let scale = reference[which].mapIt(abs(it)).foldl(max(a, b))
            check allClose(got[which], reference[which], 0.0, 1e-5 * scale)

suite "COMPUTE-13: AdamW in place":
  # SPEC: COMPUTE-13
  test "Given values, moments and gradients over three steps, with and without weight decay When adamW updates them Then the CPU follows the formula in the values' dtype bit for bit (in float64 nim-lm-train's Adam without decay), and the other devices agree within the tolerance":
    let n = 50
    let x0 = randoms(n, 141)
    let gs = @[randoms(n, 142), randoms(n, 143), randoms(n, 144)]
    for wd in [0.0, 0.1]:
      # float64: the formula as nim-lm-train's Adam computes it.
      var (x64, m64, v64) = (x0, newSeq[float64](n), newSeq[float64](n))
      # float32 (CT-1, CT-2 ): every step in
      # float32, the numbers rounded to float32 once, the constants derived from them (1 - beta,
      # the bias corrections) formed in float64 and rounded once.
      var (x32, m32, v32) = (x0.mapIt(float32(it)), newSeq[float32](n), newSeq[float32](n))
      let (b1, b2, lr, eps, decay) = (0.9'f32, 0.999'f32, 0.01'f32, 1e-8'f32, float32(wd))
      for step in 1 .. 3:
        let c1 = 1.0 - pow(0.9, float64(step))
        let c2 = 1.0 - pow(0.999, float64(step))
        let (c1f, c2f) = (float32(c1), float32(c2))
        for i in 0 ..< n:
          let g = gs[step - 1][i]
          let mi = 0.9 * m64[i] + (1.0 - 0.9) * g
          let vi = 0.999 * v64[i] + (1.0 - 0.999) * g * g
          m64[i] = mi
          v64[i] = vi
          let x = if wd == 0.0: x64[i] else: x64[i] * (1.0 - 0.01 * wd)
          x64[i] = x - 0.01 * (mi / c1) / (sqrt(vi / c2) + 1e-8)
          let gf = float32(g)
          let mf = b1 * m32[i] + float32(1.0 - 0.9) * gf
          let vf = b2 * v32[i] + float32(1.0 - 0.999) * gf * gf
          m32[i] = mf
          v32[i] = vf
          let xf = if decay == 0'f32: x32[i] else: x32[i] * (1'f32 - lr * decay)
          x32[i] = xf - lr * (mf / c1f) / (sqrt(vf / c2f) + eps)
      let want32 = x32.mapIt(float64(it))
      for dev in devices():
        for dt in [dtFloat32, dtFloat64]:
          if dt notin dev.caps.dtypes: continue
          let x = upload(dev, dt, [5, 10], x0)
          let (m, v) = (newView(dev, dt, [5, 10]).get, newView(dev, dt, [5, 10]).get)
          for step in 1 .. 3:
            let g = upload(dev, dt, [5, 10], gs[step - 1])
            check adamW(x, m, v, g, step, 0.01, weightDecay = wd).isOk
          checkpoint $dev.caps.name & " " & $dt & " wd " & $wd
          if dt == dtFloat64: check download(x) == x64
          elif dev.caps.name == "cpu": check download(x) == want32
          else: check allClose(download(x), want32, 1e-5, 1e-6)

  # SPEC: COMPUTE-13
  test "Given beta2 = 0.999, whose 1 - beta2 cancels when formed from a rounded beta2, When float32 AdamW takes five steps Then each value is within the CT-9-style bound of the float64 formula":
    # Bound per element:
    #   |x32 - x64| <= sum over steps t of (2u|x_t| + (8t + 8)u|d_t|) + tau,
    # d_t = lr m^_t / (sqrt(v^_t) + eps) the float64 step. 2u|x_t|: the decay and the
    # subtraction; (8t + 8)u: m carries at most 4tu (two products, a sum and the rounded
    # beta1 and 1 - beta1 a step), v the same, so sqrt(v^) (2t + 1)u, and the divisions, the
    # addition, the product and the rounding of lr and eps 7u more [推論].
    # 1 - float32(0.999) is 1.29e-5 off 1 - 0.999 (216u), which moves d_t by about 108u.
    let (n, steps) = (256, 5)
    let x0 = randoms(n, 151)
    var gs: seq[seq[float64]]
    for s in 1 .. steps: gs.add randoms(n, uint64(151 + s))
    for wd in [0.0, 0.1]:
      var (x64, m64, v64) = (x0.mapIt(f32(it)), newSeq[float64](n), newSeq[float64](n))
      var bound = newSeq[float64](n)
      for s in 1 .. steps:
        let (c1, c2) = (1.0 - pow(0.9, float64(s)), 1.0 - pow(0.999, float64(s)))
        for i in 0 ..< n:
          let g = f32(gs[s - 1][i])
          m64[i] = 0.9 * m64[i] + (1.0 - 0.9) * g
          v64[i] = 0.999 * v64[i] + (1.0 - 0.999) * g * g
          let d = 0.01 * (m64[i] / c1) / (sqrt(v64[i] / c2) + 1e-8)
          let x = x64[i] * (1.0 - 0.01 * wd)
          bound[i] += 2 * u32 * abs(x) + float64(8 * s + 8) * u32 * abs(d)
          x64[i] = x - d
      for dev in devices():
        let x = upload(dev, dtFloat32, [n], x0)
        let (m, v) = (newView(dev, dtFloat32, [n]).get, newView(dev, dtFloat32, [n]).get)
        for s in 1 .. steps:
          check adamW(x, m, v, upload(dev, dtFloat32, [n], gs[s - 1]), s, 0.01, weightDecay = wd).isOk
        checkpoint $dev.caps.name & " wd " & $wd
        check allWithin(download(x), x64, bound.mapIt(it + tau))

# --- COMPUTE-10 -----------------------------------------------------------

suite "COMPUTE-10: the cross-entropy folded over chunks of the vocabulary":
  # SPEC: COMPUTE-10
  test "Given scores over chunks, two targets a row, a row left out and a softcap When the chunks are folded and differentiated Then the log-sum-exp, the target term and the gradient match the whole vocabulary's":
    let (n, v, k, chunk) = (4, 37, 2, 16)
    let sv = randoms(n * v, 91).mapIt(it * 6.0)
    let targetIds = @[3, 30, 17, 17, -1, -1, 36, 0]
    let pv = @[0.25, 0.75, 0.5, 0.5, 1.0, 0.0, 1.0, 0.0]
    for softcap in [0.0, 5.0]:
      # The oracle in float64 over the whole vocabulary.
      var wantLse, wantPicked: seq[float64]
      var wantGrad = newSeq[float64](n * v)
      for i in 0 ..< n:
        var cs: seq[float64]
        for j in 0 ..< v:
          let s = float64(float32(sv[i * v + j]))
          cs.add(if softcap == 0.0: s else: softcap * tanh(s / softcap))
        let m = cs.foldl(max(a, b))
        var total = 0.0
        for c in cs: total += exp(c - m)
        let lse = m + ln(total)
        wantLse.add lse
        var picked = 0.0
        for t in 0 ..< k:
          if targetIds[i * k + t] >= 0: picked += pv[i * k + t] * cs[targetIds[i * k + t]]
        wantPicked.add picked
        if targetIds[i * k] < 0: continue
        for j in 0 ..< v:
          var g = exp(cs[j] - lse)
          for t in 0 ..< k:
            if targetIds[i * k + t] == j: g -= pv[i * k + t]
          let s = float64(float32(sv[i * v + j]))
          let dcap = if softcap == 0.0: 1.0 else: 1.0 - tanh(s / softcap) ^ 2
          wantGrad[i * v + j] = g * 0.5 * dcap
      for dev in devices():
        let sdt = if dtFloat64 in dev.caps.dtypes: dtFloat64 else: dtFloat32
        let targets = upload(dev, dtInt32, [n, k], targetIds.mapIt(float64(it)))
        let probs = upload(dev, sdt, [n, k], pv)
        let state = newView(dev, sdt, [n, 3]).get
        for i in 0 ..< n:
          check fill(viewOf(state.buffer, sdt, [1], offset = i * 3 * dtypeSize(sdt)).get, NegInf).isOk
        var gotGrad = newSeq[float64](n * v)
        var lses: seq[float64]
        for pass in 0 .. 1:
          var first = 0
          while first < v:
            let count = min(chunk, v - first)
            var part: seq[float64]
            for i in 0 ..< n:
              for j in 0 ..< count: part.add sv[i * v + first + j]
            let scores = upload(dev, dtFloat32, [n, count], part)
            if pass == 0:
              check crossEntropyChunk(scores, targets, probs, state, first, softcap).isOk
            else:
              let lse = upload(dev, sdt, [n], lses)
              check crossEntropyChunkBackward(scores, targets, probs, lse, scores, first, 0.5, softcap).isOk
              let d = download(scores)
              for i in 0 ..< n:
                for j in 0 ..< count: gotGrad[i * v + first + j] = d[i * count + j]
            first += count
          if pass == 0:
            let st = download(state)
            for i in 0 ..< n: lses.add st[i * 3] + ln(st[i * 3 + 1])
            checkpoint $dev.caps.name & " softcap " & $softcap
            check allClose(lses, wantLse, relPointwise, absFloor)
            check allClose(toSeq(0 ..< n).mapIt(st[it * 3 + 2]), wantPicked, relPointwise, absFloor)
        check allClose(gotGrad, wantGrad, relPointwise, absFloor)

  # SPEC: COMPUTE-10
  test "Given targets that are not int32 or a state of the wrong shape When the chunk is folded Then each refuses by kind":
    for dev in devices():
      let scores = newView(dev, dtFloat32, [2, 4]).get
      let probs = newView(dev, dtFloat32, [2, 1]).get
      let state = newView(dev, dtFloat32, [2, 3]).get
      let wrongTargets = newView(dev, dtFloat32, [2, 1]).get
      let r1 = crossEntropyChunk(scores, wrongTargets, probs, state, 0)
      check r1.isErr and r1.error.kind == cekDtype
      let targets = newView(dev, dtInt32, [2, 1]).get
      let r2 = crossEntropyChunk(scores, targets, probs, newView(dev, dtFloat32, [2, 2]).get, 0)
      check r2.isErr and r2.error.kind == cekShape

# --- COMPUTE-04 -----------------------------------------------------------

suite "COMPUTE-04: one input gives one set of bits":
  # SPEC: COMPUTE-04
  test "Given the same inputs When gemm, softmax, reduce and unary run twice Then the outputs are byte-equal":
    for dev in devices():
      let a = upload(dev, dtFloat32, [33, 65], randoms(33 * 65, 41))
      let b = upload(dev, dtFloat32, [65, 17], randoms(65 * 17, 42))
      var runs: seq[seq[byte]]
      for _ in 0 ..< 2:
        let c = newView(dev, dtFloat32, [33, 17]).get
        let s = newView(dev, dtFloat32, [33, 17]).get
        let r = newView(dev, dtFloat32, [1, 17]).get
        let u = newView(dev, dtFloat32, [33, 17]).get
        check gemm(a, b, c).isOk
        check softmax(c, 1, s).isOk
        check reduce(roSum, s, 0, r).isOk
        check unary(uoSilu, c, u).isOk
        runs.add readBytes(c.buffer, 0, c.buffer.byteLen).get &
          readBytes(s.buffer, 0, s.buffer.byteLen).get &
          readBytes(r.buffer, 0, r.buffer.byteLen).get &
          readBytes(u.buffer, 0, u.buffer.byteLen).get
      check runs[0] == runs[1]

# --- COMPUTE-05 -----------------------------------------------------------

proc unchanged(v: View, before: seq[byte]): bool =
  readBytes(v.buffer, 0, v.buffer.byteLen).get == before

suite "COMPUTE-05: refusals return values and write nothing":
  # SPEC: COMPUTE-05
  test "Given dims, dtypes and extents that do not fit When operations are called Then each refuses by kind":
    for dev in devices():
      let x = upload(dev, dtFloat32, [2, 3], randoms(6, 51))
      let y = upload(dev, dtFloat32, [3, 2], randoms(6, 52))
      let before = readBytes(y.buffer, 0, y.buffer.byteLen).get
      let shape = unary(uoExp, x, y)
      check shape.isErr and shape.error.kind == cekShape
      check unchanged(y, before)
      let i = upload(dev, dtInt32, [2, 3], [1.0, 2, 3, 4, 5, 6])
      let iy = newView(dev, dtInt32, [2, 3]).get
      let dtype = unary(uoExp, i, iy)
      check dtype.isErr and dtype.error.kind == cekDtype
      let outside = viewOf(x.buffer, dtFloat32, [2, 4])
      check outside.isErr and outside.error.kind == cekShape
      let mismatch = gemm(x, x, newView(dev, dtFloat32, [2, 3]).get)
      check mismatch.isErr and mismatch.error.kind == cekShape
      let noBroadcast = binary(boAdd, x, y, newView(dev, dtFloat32, [2, 3]).get)
      check noBroadcast.isErr and noBroadcast.error.kind == cekShape
      check unchanged(y, before)
      check transferStats(dev).toHost == 0 or not dev.caps.hostVisible

  # SPEC: COMPUTE-05
  test "Given views on two devices When an operation mixes them Then cekDevice and nothing is written":
    let first = selectDevice("cpu").get
    let second = cpuBackend.newCpuDevice()
    let x = upload(first, dtFloat32, [4], [1.0, 2, 3, 4])
    let y = upload(second, dtFloat32, [4], [9.0, 9, 9, 9])
    let r = unary(uoNeg, x, y)
    check r.isErr and r.error.kind == cekDevice
    check download(y) == @[9.0, 9, 9, 9]

  # SPEC: COMPUTE-05
  test "Given a device without an operation When it is called Then cekUnsupported and nothing is written":
    let lacking = cpuBackend.newCpuDevice()
    lacking.backend.softmax = nil
    let x = upload(lacking, dtFloat32, [4], [1.0, 2, 3, 4])
    let y = upload(lacking, dtFloat32, [4], [9.0, 9, 9, 9])
    let r = softmax(x, 0, y)
    check r.isErr and r.error.kind == cekUnsupported
    check download(y) == @[9.0, 9, 9, 9]
    check transferStats(lacking).toHost == 0

# --- COMPUTE-09 -----------------------------------------------------------

var syncCalls = 0

proc countingSync(dev: Device): Result[void, ComputeError] {.nimcall, raises: [], gcsafe.} =
  {.cast(gcsafe).}:
    inc syncCalls
  ok()

suite "COMPUTE-09: the host waits for queued work before it reads":
  # SPEC: COMPUTE-09
  test "Given a device with work queued When the host reads a buffer Then it syncs once, and not again until more is queued":
    let dev = cpuBackend.newCpuDevice()
    dev.backend.sync = countingSync
    let v = upload(dev, dtFloat32, [4], [1.0, 2, 3, 4])
    syncCalls = 0
    discard hostAddress(v.buffer)
    check syncCalls == 0
    markPending(dev)
    discard hostAddress(v.buffer)
    check syncCalls == 1
    check not dev.pending
    discard hostAddress(v.buffer)
    check hostPointer(v.buffer).isOk
    check syncCalls == 1
    markPending(dev)
    check hostPointer(v.buffer).get == v.buffer.host
    check syncCalls == 2

# --- COMPUTE-14 -----------------------------------------------------------

var copyIns, copyOuts = 0
var realCopyIn: CopyInProc
var realCopyOut: CopyOutProc

proc countingCopyIn(dev: Device, handle: pointer, offset: int, src: pointer, bytes: int): Result[void, ComputeError] {.nimcall, raises: [], gcsafe.} =
  {.cast(gcsafe).}:
    inc copyIns
    result = realCopyIn(dev, handle, offset, src, bytes)

proc countingCopyOut(dev: Device, handle: pointer, offset: int, dst: pointer, bytes: int): Result[void, ComputeError] {.nimcall, raises: [], gcsafe.} =
  {.cast(gcsafe).}:
    inc copyOuts
    result = realCopyOut(dev, handle, offset, dst, bytes)

proc countingDevice(ordered: bool): Device =
  ## A CPU device whose sync and copies are counted; `ordered` declares that its
  ## copies take their place in its queue (Capabilities.orderedTransfers).
  result = cpuBackend.newCpuDevice()
  result.caps.orderedTransfers = ordered
  result.backend.sync = countingSync
  realCopyIn = result.backend.copyIn
  realCopyOut = result.backend.copyOut
  result.backend.copyIn = countingCopyIn
  result.backend.copyOut = countingCopyOut

suite "COMPUTE-14: copies on a device that queues them in order do not wait first":
  # SPEC: COMPUTE-14
  test "Given a device that queues copies in order, with work queued When the host writes bytes Then the copy is queued without a sync":
    let dev = countingDevice(ordered = true)
    let v = upload(dev, dtFloat32, [2], [1.0, 2])
    markPending(dev)
    syncCalls = 0
    copyIns = 0
    check writeBytes(v.buffer, 0, @[0'u8, 0, 128, 63]).isOk
    check syncCalls == 0
    check copyIns == 1

  test "Given a device that does not queue copies When the host writes bytes with work queued Then it syncs first, as before":
    let dev = countingDevice(ordered = false)
    let v = upload(dev, dtFloat32, [2], [1.0, 2])
    markPending(dev)
    syncCalls = 0
    check writeBytes(v.buffer, 0, @[0'u8, 0, 128, 63]).isOk
    check syncCalls == 1

  test "Given a device that queues copies in order, with work queued When the host reads bytes Then the copy itself waits, no sync is made, and the device is no longer pending":
    let dev = countingDevice(ordered = true)
    let v = upload(dev, dtFloat32, [2], [1.0, 2])
    markPending(dev)
    syncCalls = 0
    copyOuts = 0
    let r = readBytes(v.buffer, 0, 8)
    check r.isOk
    check r.get == @[0'u8, 0, 128, 63, 0, 0, 0, 64]
    check syncCalls == 0
    check copyOuts == 1
    check not dev.pending

# --- COMPUTE-15 -----------------------------------------------------------

suite "COMPUTE-15: a device gives back the memory it keeps for later allocations":
  # SPEC: COMPUTE-15
  test "Given each device, with a buffer dropped and another kept, When it is trimmed Then it has the operation, the trim succeeds and the kept buffer still reads back":
    for dev in devices():
      checkpoint dev.caps.name
      check not dev.backend.trim.isNil
      let kept = upload(dev, dtFloat32, [4], [1.0, 2, 3, 4])
      block:
        let dropped = newView(dev, dtFloat32, [1 shl 16]).get
        check fill(dropped, 1.0).isOk
      check trim(dev).isOk
      check download(kept) == @[1.0, 2, 3, 4]

  # SPEC: COMPUTE-15
  test "Given a device with work queued When it is trimmed Then it waits for the work first, once":
    let dev = cpuBackend.newCpuDevice()
    dev.backend.sync = countingSync
    markPending(dev)
    syncCalls = 0
    check trim(dev).isOk
    check syncCalls == 1
    check not dev.pending

  # SPEC: COMPUTE-15
  test "Given a device without trim When it is trimmed Then cekUnsupported, and nothing is waited for":
    let lacking = cpuBackend.newCpuDevice()
    lacking.backend.trim = nil
    lacking.backend.sync = countingSync
    markPending(lacking)
    syncCalls = 0
    let r = trim(lacking)
    check r.isErr and r.error.kind == cekUnsupported
    check syncCalls == 0

# --- COMPUTE-16 to COMPUTE-20 ---------------------------

proc oracleBinary(op: BinaryOp, a, b: float64): float64 =
  ## In float64; max and min give NaN when either operand is NaN.
  case op
  of boAdd: a + b
  of boSub: a - b
  of boMul: a * b
  of boDiv: a / b
  of boMax: (if a != a or b != b: NaN elif b > a: b else: a)
  of boMin: (if a != a or b != b: NaN elif b < a: b else: a)

proc maxOfLine(line: openArray[float64]): float64 =
  ## The first of equal values; a NaN anywhere makes it NaN.
  result = line[0]
  for v in line:
    if v != v: return NaN
    if v > result: result = v

const exactUnary = {uoNeg, uoAbs, uoSquare, uoScale, uoClamp, uoRelu, uoSqrt, uoSignedSqrt}
const transcendental = {uoExp, uoLog, uoTanh, uoSigmoid, uoSilu, uoSoftplus, uoGeluTanh}

suite "COMPUTE-16: operations without a transcendental function give the reference's bits on every device":
  # SPEC: COMPUTE-16
  test "Given float32 inputs, contiguous and strided, When each such unary operation runs Then every element is the float64 value rounded to float32":
    # alpha, floor and the clamp's ends are not float32 numbers: CT-2 rounds them once.
    let p = UnaryParams(alpha: 0.3, lo: -0.3, hi: 0.4, floor: 0.05)
    let rp = roundedParams(p)
    for dev in devices():
      var xs = randoms(120, 161).mapIt(it * 3.0)
      for i in 0 ..< 12: xs[i] = randoms(12, 162)[i] * 0.06   # under the floor of signedSqrt
      xs[12] = f32(-0.3)
      xs[13] = f32(0.4)
      for op in exactUnary:
        let input = if op == uoSqrt: xs.mapIt(abs(it) + 0.01) else: xs
        let buf = upload(dev, dtFloat32, [120], input)
        for strided in [false, true]:
          let x = if strided: viewOf(buf.buffer, dtFloat32, [3, 4, 5], [40, 10, 2]).get
                  else: viewOf(buf.buffer, dtFloat32, [3, 4, 5]).get
          let y = newView(dev, dtFloat32, [3, 4, 5]).get
          check unary(op, x, y, p).isOk
          checkpoint $dev.caps.name & " " & $op & " strided " & $strided
          let want = download(x).mapIt(f32(oracleUnary(op, rp, it)))
          check allWithin(download(y), want, want.mapIt(0.0))

  # SPEC: COMPUTE-16
  test "Given float32 operands broadcast against each other, one of them strided, When each binary operation runs Then every element is the float64 value rounded to float32":
    for dev in devices():
      let a = upload(dev, dtFloat32, [3, 1, 4], randoms(12, 163).mapIt(it * 5.0))
      let bStore = upload(dev, dtFloat32, [10], randoms(10, 164).mapIt(it * 3.0 + 0.5))
      let b = viewOf(bStore.buffer, dtFloat32, [5, 1], [2, 1]).get
      let y = newView(dev, dtFloat32, [3, 5, 4]).get
      let (sa, sb) = (download(a), download(b))
      for op in BinaryOp:
        check binary(op, a, b, y).isOk
        var want: seq[float64]
        for i in 0 ..< 3:
          for j in 0 ..< 5:
            for k in 0 ..< 4: want.add f32(oracleBinary(op, sa[i * 4 + k], sb[j]))
        checkpoint $dev.caps.name & " " & $op
        check allWithin(download(y), want, want.mapIt(0.0))

  # SPEC: COMPUTE-16
  test "Given a strided float32 view When it is copied and cast to bfloat16 and float16 Then the copy has its bits and each cast rounds once to nearest even":
    for dev in devices():
      let src = upload(dev, dtFloat32, [24], randoms(24, 165).mapIt(it * 70.0))
      let x = viewOf(src.buffer, dtFloat32, [3, 4], [8, 2]).get
      let sx = download(x)
      let same = newView(dev, dtFloat32, [3, 4]).get
      check copy(x, same).isOk
      check allWithin(download(same), sx, sx.mapIt(0.0))
      let bf = newView(dev, dtBFloat16, [3, 4]).get
      check copy(x, bf).isOk
      let wantBf = sx.mapIt(float64(bf16ToFloat32(bf16FromFloat32(float32(it)))))
      checkpoint $dev.caps.name & " bfloat16"
      check allWithin(download(bf), wantBf, wantBf.mapIt(0.0))
      let half = newView(dev, dtFloat16, [3, 4]).get
      check copy(x, half).isOk
      let wantHalf = sx.mapIt(float64(halfToFloat32(halfFromFloat32(float32(it)))))
      checkpoint $dev.caps.name & " float16"
      check allWithin(download(half), wantHalf, wantHalf.mapIt(0.0))

  # SPEC: COMPUTE-16
  test "Given a float32 input contiguous and transposed When max reduces each axis Then every element is the reference's":
    for dev in devices():
      let store = upload(dev, dtFloat32, [60], randoms(60, 166))
      for transposed in [false, true]:
        # The transposed view reads the [5, 12] storage as [12, 5].
        let x = if transposed: viewOf(store.buffer, dtFloat32, [12, 5], [1, 12]).get
                else: viewOf(store.buffer, dtFloat32, [12, 5]).get
        let sx = download(x)
        for axis in 0 .. 1:
          let outDims = if axis == 0: [1, 5] else: [12, 1]
          let y = newView(dev, dtFloat32, outDims).get
          check reduce(roMax, x, axis, y).isOk
          var want: seq[float64]
          if axis == 0:
            for j in 0 ..< 5: want.add maxOfLine(toSeq(0 ..< 12).mapIt(sx[it * 5 + j]))
          else:
            for i in 0 ..< 12: want.add maxOfLine(sx[i * 5 ..< i * 5 + 5])
          checkpoint $dev.caps.name & " transposed " & $transposed & " axis " & $axis
          check allWithin(download(y), want, want.mapIt(0.0))

suite "COMPUTE-17: transcendental functions are within CT-9 of the reference on every device":
  # SPEC: COMPUTE-17
  test "Given float32 inputs with |x| up to 3 and up to 30 When exp, log, tanh, sigmoid, silu, softplus and geluTanh run Then every element is within CT-9 of the float64 value rounded to float32":
    for dev in devices():
      for scale in [3.0, 30.0]:
        let xs = randoms(4096, 171).mapIt(it * scale)
        for op in transcendental:
          let input = if op == uoLog: xs.mapIt(abs(it) + 0.01) else: xs
          let x = upload(dev, dtFloat32, [64, 64], input)
          let y = newView(dev, dtFloat32, [64, 64]).get
          check unary(op, x, y).isOk
          let sx = download(x)
          let want = sx.mapIt(f32(oracleUnary(op, UnaryParams(), it)))
          checkpoint $dev.caps.name & " " & $op & " |x| <= " & $scale
          check allWithin(download(y), want, toSeq(0 ..< want.len).mapIt(unaryBound(op, sx[it], want[it])))

suite "COMPUTE-18: sums, means and softmaxes are within CT-9 of the reference on every device":
  # SPEC: COMPUTE-18
  test "Given lines of 1, 1000 and 2^20 float32 values, positive and of mixed sign, When sum, mean and softmax run Then each result is within CT-9 of the float64 value rounded to float32":
    for dev in devices():
      for n in [1, 1000, 1 shl 20]:
        for positive in [true, false]:
          let raw = randoms(n, uint64(181 + n))
          let line = if positive: raw.mapIt((it + 1.0) * 0.5) else: raw
          let x = upload(dev, dtFloat32, [1, n], line)
          let sx = download(x)
          var total = 0.0
          for v in sx: total += v
          let bound = sumBound(sx)
          checkpoint $dev.caps.name & " n " & $n & " positive " & $positive
          let ys = newView(dev, dtFloat32, [1, 1]).get
          check reduce(roSum, x, 1, ys).isOk
          check allWithin(download(ys), @[f32(total)], @[bound])
          let ym = newView(dev, dtFloat32, [1, 1]).get
          check reduce(roMean, x, 1, ym).isOk
          let mean = f32(total / float64(n))
          check allWithin(download(ym), @[mean], @[bound / float64(n) + ulp32(mean)])
          # The softmax of the line spread over 16 units, so that x_i - m matters.
          let z = upload(dev, dtFloat32, [1, n], line.mapIt(it * 8.0))
          let sz = download(z)
          let m = maxOfLine(sz)
          var s, spread = 0.0
          for v in sz:
            s += exp(v - m)
            spread = max(spread, abs(v - m))
          let want = sz.mapIt(f32(exp(it - m) / s))
          let soft = newView(dev, dtFloat32, [1, n]).get
          check softmax(z, 1, soft).isOk
          check allWithin(download(soft), want, want.mapIt((float64(n) + 6 + spread) * u32 * it + tau))

suite "COMPUTE-19: float32 products are not narrowed, and are within CT-9 on every device":
  # SPEC: COMPUTE-19
  test "Given operands of 1 + 2^-20, which TF32 would round to 1, When gemm multiplies them Then each product is 1 + 2^-19 and k of them sum exactly":
    let e = 1.0 + pow(2.0, -20)
    for dev in devices():
      for (m, n, k) in [(1, 1, 1), (64, 64, 1), (64, 64, 4)]:
        let a = upload(dev, dtFloat32, [m, k], newSeq[float64](m * k).mapIt(e))
        let b = upload(dev, dtFloat32, [k, n], newSeq[float64](k * n).mapIt(e))
        let c = newView(dev, dtFloat32, [m, n]).get
        check gemm(a, b, c).isOk
        checkpoint $dev.caps.name & " " & $(m, n, k)
        check download(c) == newSeq[float64](m * n).mapIt(float64(k) * (1.0 + pow(2.0, -19)))

  # SPEC: COMPUTE-19
  test "Given random float32 and bfloat16 matrices When gemm runs Then each element is within k u sum|a||b| + tau of the float64 product rounded to float32":
    # The later shapes span several 64 x 64 tiles of the tiled kernels in both dims, the last
    # ones partial, with more tiles down the rows in one and across the columns in the other.
    for (m, n, k) in [(33, 17, 65), (130, 75, 65), (75, 130, 65)]:
     for dev in devices():
      for (adt, bdt) in [(dtFloat32, dtFloat32), (dtFloat32, dtBFloat16), (dtBFloat16, dtBFloat16)]:
        let a = upload(dev, adt, [m, k], randoms(m * k, 191).mapIt(it * 4.0))
        let b = upload(dev, bdt, [k, n], randoms(k * n, 192))
        let c = newView(dev, dtFloat32, [m, n]).get
        check gemm(a, b, c).isOk
        let (sa, sb) = (download(a), download(b))
        let want = oracleGemm(sa, sb, m, n, k, false, false).mapIt(f32(it))
        let mags = oracleGemm(sa.mapIt(abs(it)), sb.mapIt(abs(it)), m, n, k, false, false)
        checkpoint $dev.caps.name & " " & $adt & " x " & $bdt & " " & $(m, n, k)
        check allWithin(download(c), want, mags.mapIt(float64(k) * u32 * it + tau))

suite "COMPUTE-20: NaN and infinities are kept as the reference keeps them on every device":
  # SPEC: COMPUTE-20
  test "Given float32 operands with NaN, +Inf, -Inf and -0 When each binary operation, max, exp and log run Then NaN stands where the reference has NaN and each infinity where it has that infinity":
    let special = @[NaN, Inf, NegInf, -0.0, 0.0, 1.5, -2.0, 1e30]
    let s = special.len
    proc agree(got, want: seq[float64]): bool =
      result = got.len == want.len
      for i in 0 ..< min(got.len, want.len):
        let ok = (want[i] != want[i]) == (got[i] != got[i]) and
                 (abs(want[i]) != Inf or got[i] == want[i])
        if not ok:
          echo "    element ", i, ": got ", got[i], " want ", want[i]
          return false
    for dev in devices():
      var av: seq[float64]
      for v in special:
        for _ in 0 ..< s: av.add v
      let a = upload(dev, dtFloat32, [s, s], av)
      let b = upload(dev, dtFloat32, [1, s], special)
      let y = newView(dev, dtFloat32, [s, s]).get
      for op in BinaryOp:
        check binary(op, a, b, y).isOk
        var want: seq[float64]
        for i in 0 ..< s:
          for j in 0 ..< s: want.add f32(oracleBinary(op, special[i], special[j]))
        checkpoint $dev.caps.name & " " & $op
        check agree(download(y), want)
      # max along each line of the operand table, and along lines without a NaN
      let lines = upload(dev, dtFloat32, [4, 3], [1.0, NaN, 2.0, -Inf, -Inf, -Inf, 3.0, Inf, -0.0, -0.0, 0.0, -1.0])
      let ym = newView(dev, dtFloat32, [4, 1]).get
      check reduce(roMax, lines, 1, ym).isOk
      checkpoint $dev.caps.name & " max"
      check agree(download(ym), @[NaN, NegInf, Inf, 0.0])
      for op in [uoExp, uoLog]:
        let x = upload(dev, dtFloat32, [s], special)
        let yu = newView(dev, dtFloat32, [s]).get
        check unary(op, x, yu).isOk
        checkpoint $dev.caps.name & " " & $op
        check agree(download(yu), special.mapIt(f32(oracleUnary(op, UnaryParams(), it))))

  # SPEC: COMPUTE-20
  test "Given float32 inputs with NaN, +Inf, -Inf and -0 When relu, clamp and signedSqrt run Then every element has the reference's bits: max and min give the operand that is not NaN":
    # Nim's max(x, y) is `if y <= x or y != y: x else: y` and min(x, y) `if x <= y or y != y: x else: y`
    # (the CPU reference ): relu(NaN) = 0, clamp(NaN) = lo.
    let special = @[NaN, -NaN, Inf, NegInf, -0.0, 0.0, 0.01, -0.01, 1.5, -2.0, 1e30]
    let p = UnaryParams(lo: -1.0, hi: 1.0, floor: 0.0625)
    for dev in devices():
      for op in [uoRelu, uoClamp, uoSignedSqrt]:
        let x = upload(dev, dtFloat32, [special.len], special)
        let y = newView(dev, dtFloat32, [special.len]).get
        check unary(op, x, y, p).isOk
        let want = download(x).mapIt(f32(oracleUnary(op, p, it)))
        checkpoint $dev.caps.name & " " & $op
        check allWithin(download(y), want, want.mapIt(0.0))

# --- COMPUTE-22 to COMPUTE-27 ---------------------------

proc oracleGrad(op: UnaryOp, p: UnaryParams, x, g: float64): float64 =
  ## The gradients of the operations that can drop a NaN, with Nim's comparisons in float64.
  case op
  of uoAbs: (if x > 0.0: g elif x < 0.0: -g else: 0.0)
  of uoRelu: (if x > 0.0: g else: 0.0)
  of uoClamp: (if x >= p.lo and x <= p.hi: g else: 0.0)
  of uoSignedSqrt: (if abs(x) > p.floor: g / (2.0 * sqrt(abs(x))) else: 0.0)
  else: NaN

proc dropsOf(dev: Device): set[NanDrop] =
  let r = takeNanDrops(dev)
  doAssert r.isOk, r.error.msg
  r.get

const nanSpecial = @[NaN, -NaN, Inf, NegInf, -0.0, 0.0, 0.01, -0.01, 1.5, -2.0, 1e30]
const dropParams = UnaryParams(lo: -1.0, hi: 1.0, floor: 0.0625)

suite "COMPUTE-22: relu, clamp and signedSqrt record that they dropped a NaN":
  # SPEC: COMPUTE-22
  test "Given inputs with NaN When each of relu, clamp and signedSqrt runs Then its output is the reference's, the record holds that operation alone, and a second read is empty":
    for dev in devices():
      discard dropsOf(dev)
      for (op, kind) in [(uoRelu, ndRelu), (uoClamp, ndClamp), (uoSignedSqrt, ndSignedSqrt)]:
        let x = upload(dev, dtFloat32, [nanSpecial.len], nanSpecial)
        let y = newView(dev, dtFloat32, [nanSpecial.len]).get
        check unary(op, x, y, dropParams).isOk
        let want = download(x).mapIt(f32(oracleUnary(op, dropParams, it)))
        checkpoint $dev.caps.name & " " & $op
        check allWithin(download(y), want, want.mapIt(0.0))
        check dropsOf(dev) == {kind}
        check dropsOf(dev) == {}

suite "COMPUTE-23: the gradients that compare x record that they dropped a NaN":
  # SPEC: COMPUTE-23
  test "Given x or g with NaN When the abs, relu, clamp and signedSqrt gradients run Then the record holds that gradient alone and the NaN elements' dx are the reference's":
    let kinds = [(uoAbs, ndAbsBackward), (uoRelu, ndReluBackward), (uoClamp, ndClampBackward),
                 (uoSignedSqrt, ndSignedSqrtBackward)]
    # NaN in x; then NaN in g where x is 0 and where x is -1.5 (each gradient drops at one of them)
    let xs = @[nanSpecial, @[0.0, -1.5, 0.7, -0.3, 2.0, 0.0, -1.5]]
    let gs = @[nanSpecial.mapIt(0.75), @[NaN, NaN, 1.25, -0.5, 2.0, 0.5, -1.0]]
    for dev in devices():
      discard dropsOf(dev)
      for (op, kind) in kinds:
        for which in 0 .. 1:
          let n = xs[which].len
          let x = upload(dev, dtFloat32, [n], xs[which])
          let y = newView(dev, dtFloat32, [n]).get
          check unary(op, x, y, dropParams).isOk
          let g = upload(dev, dtFloat32, [n], gs[which])
          let dx = newView(dev, dtFloat32, [n]).get
          discard dropsOf(dev)
          check unaryBackward(op, x, y, g, dx, dropParams).isOk
          checkpoint $dev.caps.name & " " & $op & " case " & $which
          check dropsOf(dev) == {kind}
          let (sx, sg, got) = (download(x), download(g), download(dx))
          for i in 0 ..< n:
            if sx[i] != sx[i] or sg[i] != sg[i]:
              check sameBits(got[i], f32(oracleGrad(op, roundedParams(dropParams), sx[i], sg[i])))

suite "COMPUTE-24: a cast from float to an integer or bool records that it dropped a NaN":
  # SPEC: COMPUTE-24
  test "Given a strided float32 view with NaN When it is copied to int32, uint8 and bool and gathered into int32 Then each records ndCast and NaN becomes 0, or 1 in bool, while a copy to bfloat16 and float16 keeps NaN and records nothing":
    for dev in devices():
      discard dropsOf(dev)
      let store = upload(dev, dtFloat32, [12], [NaN, 9.0, 1.5, 9.0, -2.7, 9.0, NaN, 9.0, 300.0, 9.0, 0.0, 9.0])
      let x = viewOf(store.buffer, dtFloat32, [6], [2]).get
      for (dt, want) in [(dtInt32, @[0.0, 1.0, -2.0, 0.0, 300.0, 0.0]), (dtUInt8, @[0.0, 1.0, 0.0, 0.0, 255.0, 0.0]),
                         (dtBool, @[1.0, 1.0, 1.0, 1.0, 1.0, 0.0])]:
        let y = newView(dev, dt, [6]).get
        check copy(x, y).isOk
        checkpoint $dev.caps.name & " " & $dt
        let got = readBytes(y.buffer, 0, y.buffer.byteLen).get
        var values: seq[float64]
        for i in 0 ..< 6:
          values.add(case dt
            of dtInt32: float64(int32(got[4 * i]) or (int32(got[4 * i + 1]) shl 8) or
                                (int32(got[4 * i + 2]) shl 16) or (int32(got[4 * i + 3]) shl 24))
            else: float64(got[i]))
        check values == want
        check dropsOf(dev) == {ndCast}
      for dt in [dtBFloat16, dtFloat16]:
        let y = newView(dev, dt, [6]).get
        check copy(x, y).isOk
        check download(y)[0].isNaN
        check dropsOf(dev) == {}
      let table = upload(dev, dtFloat32, [3, 2], [1.0, 2.0, NaN, 4.0, 5.0, 6.0])
      let rows = newView(dev, dtInt32, [2, 2]).get
      check gatherRows(table, rowIds(dev, [1, 0]).get, rows).isOk
      check download(rows) == @[0.0, 4.0, 1.0, 2.0]
      check dropsOf(dev) == {ndCast}

suite "COMPUTE-25: operations that carry NaN to their output record nothing":
  # SPEC: COMPUTE-25
  test "Given inputs with NaN When binary operations, max and sum, softmax, exp, gemm, a mask over a NaN and a fill of NaN into integers run Then nothing is recorded and the arithmetic gives NaN where the reference does":
    for dev in devices():
      discard dropsOf(dev)
      let a = upload(dev, dtFloat32, [2, 3], [NaN, 1.0, 2.0, 3.0, 4.0, 5.0])
      let b = upload(dev, dtFloat32, [2, 3], [1.0, 1.0, NaN, 1.0, 1.0, 1.0])
      let y = newView(dev, dtFloat32, [2, 3]).get
      for op in BinaryOp:
        check binary(op, a, b, y).isOk
        let got = download(y)
        check got[0].isNaN and got[2].isNaN and not got[1].isNaN
      let r = newView(dev, dtFloat32, [2, 1]).get
      for op in [roMax, roSum]:
        check reduce(op, a, 1, r).isOk
        check download(r)[0].isNaN and not download(r)[1].isNaN
      check softmax(a, 1, y).isOk
      check download(y)[0 .. 2].allIt(it.isNaN)
      check unary(uoExp, a, y).isOk
      check download(y)[0].isNaN
      let w = upload(dev, dtFloat32, [3, 2], [1.0, 0.0, 0.0, 1.0, 1.0, 1.0])
      let c = newView(dev, dtFloat32, [2, 2]).get
      check gemm(a, w, c).isOk
      check download(c)[0].isNaN
      # the NaN at column 2 of row 0 lies after query 0: masked by position
      let scores = upload(dev, dtFloat32, [1, 3], [1.0, 2.0, NaN])
      let masked = newView(dev, dtFloat32, [1, 3]).get
      check causalMask(scores, masked, 1, 0, -1e30).isOk
      check not download(masked)[2].isNaN
      check fill(newView(dev, dtInt32, [4]).get, NaN).isOk
      checkpoint dev.caps.name
      check dropsOf(dev) == {}

suite "COMPUTE-26: no NaN, no record; the same input, the same output and the same record":
  # SPEC: COMPUTE-26
  test "Given inputs without NaN When every operation that can drop a NaN runs Then nothing is recorded":
    for dev in devices():
      discard dropsOf(dev)
      let xs = randoms(64, 261).mapIt(it * 3.0)
      let x = upload(dev, dtFloat32, [64], xs)
      let y = newView(dev, dtFloat32, [64]).get
      let g = upload(dev, dtFloat32, [64], randoms(64, 262))
      let dx = newView(dev, dtFloat32, [64]).get
      for op in [uoRelu, uoClamp, uoSignedSqrt, uoAbs]:
        check unary(op, x, y, dropParams).isOk
        check unaryBackward(op, x, y, g, dx, dropParams).isOk
      check copy(x, newView(dev, dtInt32, [64]).get).isOk
      checkpoint dev.caps.name
      check dropsOf(dev) == {}

  # SPEC: COMPUTE-26
  test "Given inputs with NaN When the same operations run twice Then the outputs are byte-equal and the records are equal":
    for dev in devices():
      var xs = randoms(4096, 263).mapIt(it * 3.0)
      for i in countup(0, xs.high, 7): xs[i] = NaN
      var runs: seq[seq[byte]]
      var records: seq[set[NanDrop]]
      for _ in 0 ..< 2:
        discard dropsOf(dev)
        let x = upload(dev, dtFloat32, [64, 64], xs)
        let y = newView(dev, dtFloat32, [64, 64]).get
        let dx = newView(dev, dtFloat32, [64, 64]).get
        let ints = newView(dev, dtInt32, [64, 64]).get
        check unary(uoRelu, x, y).isOk
        check unaryBackward(uoClamp, x, y, x, dx, dropParams).isOk
        check copy(x, ints).isOk
        runs.add readBytes(y.buffer, 0, y.buffer.byteLen).get & readBytes(dx.buffer, 0, dx.buffer.byteLen).get &
                 readBytes(ints.buffer, 0, ints.buffer.byteLen).get
        records.add dropsOf(dev)
      checkpoint dev.caps.name
      check runs[0] == runs[1]
      check records[0] == records[1]
      check records[0] == {ndRelu, ndClampBackward, ndCast}

suite "COMPUTE-27: reading the record":
  # SPEC: COMPUTE-27
  test "Given a device without a record When it is read Then cekUnsupported":
    let lacking = cpuBackend.newCpuDevice()
    lacking.nanFlags = nil
    let r = takeNanDrops(lacking)
    check r.isErr and r.error.kind == cekUnsupported

  # SPEC: COMPUTE-27
  test "Given a device with work queued When the record is read Then it syncs once first":
    let dev = countingDevice(ordered = false)
    let x = upload(dev, dtFloat32, [2], [NaN, 1.0])
    check unary(uoRelu, x, newView(dev, dtFloat32, [2]).get).isOk
    markPending(dev)
    syncCalls = 0
    check takeNanDrops(dev).get == {ndRelu}
    check syncCalls == 1
    check not dev.pending
