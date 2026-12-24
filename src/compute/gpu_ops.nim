## How the GPU devices (nim-metal-compute, nim-cuda-compute) call their kernels: the layout of
## every kernel's arguments, and each operation of nim-compute's backend table as the kernels it
## dispatches. Both backends compile kernels of the same names and argument layouts
## (`kernels.metal`, `kernels.cu`), so the arguments are put together here once and each backend
## only says how a kernel is dispatched and where scratch memory comes from.
##
## A backend is a type `L` with two procs, found where an operation is instantiated:
##   L.dispatch(dev, kernel, buffers, args, grid, group): Result[void, ComputeError]
##     `kernel` over `grid[0]` threads when `group` is 0 (a device that needs it passes the
##     thread count as the kernel's last argument), otherwise over `grid` groups of `group`
##     threads. `buffers` bind first, then `args` by value, in order.
##   L.scratch(dev, floats): Result[Buffer, ComputeError]
##     device memory for one operation's intermediate values; the operation drops it at once,
##     and the backend must not hand it out again before the queued work that uses it.
## A backend table entry is an instantiation, e.g. `unary: gpuUnary[MetalKernels]`.
##
## The kernels compute in float32. Copies and fills take every real dtype of at most 32 bits,
## and the 64-bit dtypes when source and destination agree (their bits are copied).

import std/[math, strutils]
import llm_quantize/codec/fp16
import kernel_gen
import ./device, ./delta_rule, ./unary_math, ./gpu_kernels

export elementwiseKernelsMetal, elementwiseKernelsCuda, elementwiseKernelsGlsl

# A view as the kernels read it is nim-kernel-gen's `Layout`: element offset, dims and
# strides in int32, at most `maxRank` dims (the hand-written kernels' `Desc` has its bytes).

# --- views as the kernels read them ---------------------------------------

proc fits*(x: int): bool = x >= int(low(int32)) and x <= int(high(int32))

proc descOf*(v: View, dims: openArray[int], strides: openArray[int]): Result[Layout, ComputeError] =
  ## `v`'s offset with the given dims and strides. Refused when the rank or an
  ## index does not fit the kernels' 32-bit arithmetic.
  let size = dtypeSize(v.dtype)
  if dims.len > maxRank:
    return err(computeErr(cekShape, "gpu kernels: rank " & $dims.len & " is above " & $maxRank))
  if v.offset mod size != 0:
    return err(computeErr(cekShape, "gpu kernels: offset " & $v.offset & " is not a multiple of " &
      $v.dtype & "'s " & $size & " bytes"))
  if v.buffer.byteLen div size > int(high(int32)) or elementCount(dims) > int(high(int32)):
    return err(computeErr(cekShape, "gpu kernels: more than 2^31 elements"))
  var d = Layout(rank: int32(dims.len), offset: int32(v.offset div size))
  for i in 0 ..< dims.len:
    if not fits(strides[i]):
      return err(computeErr(cekShape, "gpu kernels: stride " & $strides[i] & " does not fit 32 bits"))
    d.dims[i] = int32(dims[i])
    d.strides[i] = int32(strides[i])
  ok(d)

proc descOf*(v: View): Result[Layout, ComputeError] = descOf(v, v.dims, v.strides)

proc elementOffset*(v: View): Result[int32, ComputeError] =
  ## The offset in elements of a contiguous view (the fused operations).
  let d = ? descOf(v, [], [])
  ok(d.offset)

template arg*[T](x: T): (pointer, int) = (cast[pointer](unsafeAddr x), sizeof(T))

proc nanFlagsOf(dev: Device): Result[Buffer, ComputeError] =
  ## The record of dropped NaN that the kernels which can drop one write into;
  ## a GPU device opens it with the device.
  if dev.nanFlags.isNil:
    return err(computeErr(cekBackend, dev.caps.name & ": the device has no record of dropped NaN"))
  ok(dev.nanFlags)

proc run[L](dev: Device, kernel: string, buffers: openArray[Buffer], args: openArray[(pointer, int)],
            threads: int): Result[void, ComputeError] =
  ## `kernel` over `threads` threads; nothing when there are none.
  mixin dispatch
  if threads == 0: return ok()
  L.dispatch(dev, kernel, buffers, args, [threads, 1, 1], 0)

proc gpuSnake*[L](dev: Device, x, a, inv, y, bias: Buffer, channels: int, p: SnakeParams
                  ): Result[void, ComputeError] =
  mixin dispatch
  L.dispatch(dev, "k_snake_beta", [x, a, inv, y, bias], [arg(p)],
             [(int(p.t)+127) div 128, channels, 1], 128)

proc gpuConv1d*[L](dev: Device, x, w, y, bias, residual: Buffer, p: Conv1dParams
                   ): Result[void, ComputeError] =
  mixin dispatch
  L.dispatch(dev, "k_dense_conv1d", [x, w, y, bias, residual], [arg(p)],
             [(int(p.n)+31) div 32, (int(p.oc)+7) div 8, 1], 64)

proc gpuGemvQ4K*[L](dev: Device, weights, x, y: Buffer, rows, blocks: int, silu: bool
                    ): Result[void, ComputeError] =
  mixin dispatch
  let n = int32(blocks)
  let activation = int32(silu)
  L.dispatch(dev, "k_gemv_q4k", [weights, x, y], [arg(n), arg(activation)], [rows, 1, 1], 32)

# --- copy and fill --------------------------------------------------------

proc dtypeCode*(dt: DType): int32 =
  ## The kernels' dtype codes (DT_* in both kernel sources); -1 for a dtype they do not convert.
  case dt
  of dtFloat32: 0
  of dtFloat16: 1
  of dtBFloat16: 2
  of dtInt8: 3
  of dtInt16: 4
  of dtInt32: 5
  of dtUInt8: 6
  of dtUInt16: 7
  of dtUInt32: 8
  of dtBool: 9
  else: -1

type
  ConvertParams {.bycopy.} = object
    srcCode, dstCode: int32
  BitsParams {.bycopy.} = object
    size: int32
    lo, hi: uint32

proc gpuCopyView*[L](dev: Device, src, dst: View): Result[void, ComputeError] {.nimcall, raises: [], gcsafe.} =
  let s = ? descOf(src)
  let d = ? descOf(dst)
  if src.dtype == dst.dtype:
    let p = BitsParams(size: int32(dtypeSize(src.dtype)))
    return run[L](dev, "k_copy_bits", [src.buffer, dst.buffer], [arg(s), arg(d), arg(p)], dst.numel)
  let p = ConvertParams(srcCode: dtypeCode(src.dtype), dstCode: dtypeCode(dst.dtype))
  if p.srcCode < 0 or p.dstCode < 0:
    return err(computeErr(cekDtype, dev.caps.name & " copy: " & $src.dtype & " to " & $dst.dtype &
      " (64-bit dtypes are copied only to their own dtype)"))
  run[L](dev, "k_convert", [src.buffer, dst.buffer, ? nanFlagsOf(dev)], [arg(s), arg(d), arg(p)], dst.numel)

proc toInt[T: SomeInteger](x: float64): T =
  ## The CPU's conversion: toward zero, saturating; NaN is 0.
  if x != x: return T(0)
  let t = trunc(x)
  if t <= float64(low(T)): return low(T)
  if t >= float64(high(T)): return high(T)
  T(t)

proc pattern(dt: DType, value: float64): uint64 =
  ## `value` stored as the CPU stores it in `dt`, as the element's bits.
  case dt
  of dtFloat16: uint64(halfFromFloat32(float32(value)))
  of dtBFloat16: uint64(bf16FromFloat32(float32(value)))
  of dtFloat32: uint64(cast[uint32](float32(value)))
  of dtFloat64: cast[uint64](value)
  of dtInt8: uint64(cast[uint8](toInt[int8](value)))
  of dtInt16: uint64(cast[uint16](toInt[int16](value)))
  of dtInt32: uint64(cast[uint32](toInt[int32](value)))
  of dtInt64: cast[uint64](toInt[int64](value))
  of dtUInt8: uint64(toInt[uint8](value))
  of dtUInt16: uint64(toInt[uint16](value))
  of dtUInt32: uint64(toInt[uint32](value))
  of dtUInt64: toInt[uint64](value)
  of dtBool: (if value != 0.0: 1'u64 else: 0'u64)
  of dtComplex64, dtComplex128: 0'u64  # refused by `ops`

proc gpuFill*[L](dev: Device, dst: View, value: float64): Result[void, ComputeError] {.nimcall, raises: [], gcsafe.} =
  let d = ? descOf(dst)
  let bits = pattern(dst.dtype, value)
  let p = BitsParams(size: int32(dtypeSize(dst.dtype)), lo: uint32(bits and 0xFFFF_FFFF'u64),
                     hi: uint32(bits shr 32))
  run[L](dev, "k_fill", [dst.buffer], [arg(d), arg(p)], dst.numel)

# --- elementwise ----------------------------------------------------------

# k_binary, k_unary and k_unary_backward are generated whole by nim-kernel-gen from
# `binary_math`'s and `unary_math`'s float32 formulas, the procs the CPU reference calls
# (`gpu_kernels`). Both backends take `elementwiseKernels<Device>`
# in where their kernel source says `elementwiseKernelsMarker`.

const elementwiseKernelsMarker* = "// nim-kernel-gen: elementwiseKernels"

proc withElementwiseKernels*(kernelSource, kernels: static string): string {.compileTime.} =
  ## `kernelSource` with its one `elementwiseKernelsMarker` line replaced by `kernels`.
  doAssert kernelSource.count(elementwiseKernelsMarker) == 1,
    "the kernel source needs exactly one " & elementwiseKernelsMarker
  kernelSource.replace(elementwiseKernelsMarker, kernels)

func buffersFirst(params: openArray[KernelParam]): bool =
  ## `run` binds the buffers and then the values, in order; a generated kernel's parameters
  ## must come in that order (the thread count, last, is the device's to pass).
  var value = false
  for p in params:
    case p.kind
    of pkBuffer, pkNanRecord:
      if value: return false
    of pkCount: discard
    of pkScalar, pkNanWord, pkLayout: value = true
  true

static:
  doAssert buffersFirst(k_binaryParams) and buffersFirst(k_unaryParams) and
    buffersFirst(k_unary_backwardParams)

func nanWordOf(kinds: set[NanDrop]): int32 =
  ## The record's word an operation sets when it drops a NaN (`valueDrops`, `gradDrops`),
  ## -1 when it drops none.
  for k in kinds: return int32(ord(k))
  -1

proc float32Only*(what: string, dt: DType): Result[void, ComputeError] =
  ## The kernels compute in float32 only.
  if dt != dtFloat32:
    return err(computeErr(cekDtype, "gpu kernels: " & what & " of " & $dt & " (they take float32)"))
  ok()

proc gpuUnary*[L](dev: Device, op: UnaryOp, params: UnaryParams, x, y: View
               ): Result[void, ComputeError] {.nimcall, raises: [], gcsafe.} =
  ? float32Only("unary", x.dtype)
  let (lx, ly) = (? descOf(x), ? descOf(y))
  # CT-2: the numbers rounded to float32 once.
  let (code, alpha, lo, hi, fl) = (int32(ord(op)), float32(params.alpha), float32(params.lo),
                                   float32(params.hi), float32(params.floor))
  let word = nanWordOf(valueDrops[op])
  run[L](dev, "k_unary", [x.buffer, y.buffer, ? nanFlagsOf(dev)],
      [arg(lx), arg(ly), arg(code), arg(alpha), arg(lo), arg(hi), arg(fl), arg(word)], y.numel)

proc gpuUnaryBackward*[L](dev: Device, op: UnaryOp, params: UnaryParams, x, y, g, dx: View
                       ): Result[void, ComputeError] {.nimcall, raises: [], gcsafe.} =
  ? float32Only("unaryBackward", x.dtype)
  let (lx, ly, lg, ld) = (? descOf(x), ? descOf(y), ? descOf(g), ? descOf(dx))
  let (code, alpha, lo, hi, fl) = (int32(ord(op)), float32(params.alpha), float32(params.lo),
                                   float32(params.hi), float32(params.floor))
  let word = nanWordOf(gradDrops[op])
  run[L](dev, "k_unary_backward", [x.buffer, y.buffer, g.buffer, dx.buffer, ? nanFlagsOf(dev)],
      [arg(lx), arg(ly), arg(lg), arg(ld), arg(code), arg(alpha), arg(lo), arg(hi), arg(fl),
       arg(word)], dx.numel)

proc gpuBinary*[L](dev: Device, op: BinaryOp, a, b, y: View
                ): Result[void, ComputeError] {.nimcall, raises: [], gcsafe.} =
  ? float32Only("binary", y.dtype)
  let (la, lb, ly) = (? descOf(a), ? descOf(b), ? descOf(y))
  let code = int32(ord(op))
  run[L](dev, "k_binary", [a.buffer, b.buffer, y.buffer], [arg(la), arg(lb), arg(ly), arg(code)],
      y.numel)

# --- along one axis -------------------------------------------------------

type
  AxisParams {.bycopy.} = object
    op, n, xStep, yStep: int32

proc gpuReduce*[L](dev: Device, op: ReduceOp, x: View, axis: int, y: View
                ): Result[void, ComputeError] {.nimcall, raises: [], gcsafe.} =
  ? float32Only("reduce", x.dtype)
  # `x` seen with `y`'s dims: each thread starts at the first element of its line.
  let dx = ? descOf(x, y.dims, x.strides)
  let dy = ? descOf(y)
  if not fits(x.strides[axis]):
    return err(computeErr(cekShape, dev.caps.name & " reduce: stride " & $x.strides[axis]))
  let p = AxisParams(op: int32(ord(op)), n: int32(x.dims[axis]), xStep: int32(x.strides[axis]))
  run[L](dev, "k_reduce", [x.buffer, y.buffer], [arg(dx), arg(dy), arg(p)], y.numel)

proc gpuSoftmax*[L](dev: Device, x: View, axis: int, y: View
                 ): Result[void, ComputeError] {.nimcall, raises: [], gcsafe.} =
  ? float32Only("softmax", x.dtype)
  var lineDims = x.dims
  lineDims[axis] = 1
  let dx = ? descOf(x, lineDims, x.strides)
  let dy = ? descOf(y, lineDims, y.strides)
  if not fits(x.strides[axis]) or not fits(y.strides[axis]):
    return err(computeErr(cekShape, dev.caps.name & " softmax: strides " & $x.strides & ", " & $y.strides))
  let p = AxisParams(n: int32(x.dims[axis]), xStep: int32(x.strides[axis]),
                     yStep: int32(y.strides[axis]))
  run[L](dev, "k_softmax", [x.buffer, y.buffer], [arg(dx), arg(dy), arg(p)], elementCount(lineDims))

# --- fused transformer operations -----------------------------------------

type
  RowParams {.bycopy.} = object
    rows, n, hasWeight: int32
    eps: float32
    xOff, yOff, wOff, gOff, sOff: int32
  RopeParams {.bycopy.} = object
    d, positions, inverse, adjacent: int32
    xOff, cOff, sOff, yOff: int32
  MaskParams {.bycopy.} = object
    rows, cols, queryLength, offset, window: int32
    fill: float32
    zeroMasked: int32
    xOff, yOff: int32

proc rowsOf*(x: View): tuple[rows, n: int] =
  let n = x.dims[^1]
  (elementCount(x.dims) div n, n)

proc gpuRmsNorm*[L](dev: Device, x, y: View, weight: Option[View], eps: float64
                 ): Result[void, ComputeError] {.nimcall, raises: [], gcsafe.} =
  ? float32Only("rmsNorm", x.dtype)
  let (rows, n) = rowsOf(x)
  var p = RowParams(rows: int32(rows), n: int32(n), hasWeight: int32(weight.isSome),
                    eps: float32(eps), xOff: ? elementOffset(x), yOff: ? elementOffset(y))
  # Without a weight the kernel never reads its third buffer; `x` stands in.
  let w = if weight.isSome: weight.get else: x
  p.wOff = ? elementOffset(w)
  run[L](dev, "k_rms_norm", [x.buffer, y.buffer, w.buffer], [arg(p)], rows)

proc gpuRmsNormBackward*[L](dev: Device, x, g: View, weight: Option[View], eps: float64,
                          dx, dw: Option[View]): Result[void, ComputeError] {.nimcall, raises: [], gcsafe.} =
  ? float32Only("rmsNormBackward", x.dtype)
  let (rows, n) = rowsOf(x)
  let w = if weight.isSome: weight.get else: x
  var p = RowParams(rows: int32(rows), n: int32(n), hasWeight: int32(weight.isSome),
                    eps: float32(eps), xOff: ? elementOffset(x), gOff: ? elementOffset(g),
                    wOff: ? elementOffset(w))
  if dx.isSome:
    p.yOff = ? elementOffset(dx.get)
    ? run[L](dev, "k_rms_norm_dx", [x.buffer, g.buffer, w.buffer, dx.get.buffer], [arg(p)], rows)
  if dw.isSome:
    # The rows' scales go through a buffer of the device, released at once:
    # the pool hands it out again only to work queued after this.
    let scale = ? L.scratch(dev, rows)
    p.sOff = 0
    ? run[L](dev, "k_rms_scale", [x.buffer, scale], [arg(p)], rows)
    p.yOff = ? elementOffset(dw.get)
    ? run[L](dev, "k_rms_norm_dw", [x.buffer, g.buffer, scale, dw.get.buffer], [arg(p)], n)
  ok()

proc gpuRope*[L](dev: Device, x, cosT, sinT, y: View, inverse, adjacent: bool
              ): Result[void, ComputeError] {.nimcall, raises: [], gcsafe.} =
  ? float32Only("rope", x.dtype)
  let d = x.dims[^1]
  let p = RopeParams(d: int32(d), positions: int32(x.dims[^2]), inverse: int32(inverse),
                     adjacent: int32(adjacent), xOff: ? elementOffset(x),
                     cOff: ? elementOffset(cosT), sOff: ? elementOffset(sinT),
                     yOff: ? elementOffset(y))
  run[L](dev, "k_rope", [x.buffer, cosT.buffer, sinT.buffer, y.buffer], [arg(p)], x.numel div 2)

proc gpuCausalMask*[L](dev: Device, x, y: View, queryLength, offset, window: int, fill: float64,
                     zeroMasked: bool): Result[void, ComputeError] {.nimcall, raises: [], gcsafe.} =
  ? float32Only("causalMask", x.dtype)
  if not fits(offset) or not fits(window):
    return err(computeErr(cekShape, dev.caps.name & " causalMask: offset " & $offset & ", window " & $window))
  let p = MaskParams(rows: int32(x.dims[^2]), cols: int32(x.dims[^1]),
                     queryLength: int32(queryLength), offset: int32(offset), window: int32(window),
                     fill: float32(fill), zeroMasked: int32(zeroMasked),
                     xOff: ? elementOffset(x), yOff: ? elementOffset(y))
  run[L](dev, "k_causal_mask", [x.buffer, y.buffer], [arg(p)], x.numel)

# --- the chunked cross-entropy --------------------------------------------

type
  LossParams {.bycopy.} = object
    n, count, k, first: int32
    softcap, gradScale: float32
    sOff, tOff, pOff, rOff, dOff: int32

proc lossParams(scores, targets, probs, rowState: View, first: int, softcap, gradScale: float64
               ): Result[LossParams, ComputeError] =
  ? float32Only("crossEntropyChunk", scores.dtype)
  ? float32Only("crossEntropyChunk", probs.dtype)
  if not fits(first):
    return err(computeErr(cekShape, "gpu kernels: crossEntropyChunk first " & $first))
  ok(LossParams(n: int32(scores.dims[0]), count: int32(scores.dims[1]), k: int32(targets.dims[1]),
                first: int32(first), softcap: float32(softcap), gradScale: float32(gradScale),
                sOff: ? elementOffset(scores), tOff: ? elementOffset(targets),
                pOff: ? elementOffset(probs), rOff: ? elementOffset(rowState)))

proc gpuCrossEntropyChunk*[L](dev: Device, scores, targets, probs, state: View, first: int,
                            softcap: float64): Result[void, ComputeError] {.nimcall, raises: [], gcsafe.} =
  let p = ? lossParams(scores, targets, probs, state, first, softcap, 0.0)
  run[L](dev, "k_ce_chunk", [scores.buffer, targets.buffer, probs.buffer, state.buffer], [arg(p)],
      scores.dims[0])

proc gpuCrossEntropyChunkBackward*[L](dev: Device, scores, targets, probs, lse, dScores: View, first: int,
                                    gradScale, softcap: float64): Result[void, ComputeError] {.nimcall, raises: [], gcsafe.} =
  var p = ? lossParams(scores, targets, probs, lse, first, softcap, gradScale)
  p.dOff = ? elementOffset(dScores)
  run[L](dev, "k_ce_chunk_backward", [scores.buffer, targets.buffer, probs.buffer, lse.buffer, dScores.buffer],
      [arg(p)], scores.numel)

# --- L2 normalization -----------------------------------------------------

type
  L2Params {.bycopy.} = object
    n: int32
    eps: float32
    xOff, gOff, yOff: int32

proc gpuL2Normalize*[L](dev: Device, x, y: View, eps: float64): Result[void, ComputeError] {.nimcall, raises: [], gcsafe.} =
  ? float32Only("l2Normalize", x.dtype)
  let (rows, n) = rowsOf(x)
  let p = L2Params(n: int32(n), eps: float32(eps), xOff: ? elementOffset(x), yOff: ? elementOffset(y))
  run[L](dev, "k_l2_normalize", [x.buffer, y.buffer], [arg(p)], rows)

proc gpuL2NormalizeBackward*[L](dev: Device, x, g, dx: View, eps: float64): Result[void, ComputeError] {.nimcall, raises: [], gcsafe.} =
  ? float32Only("l2NormalizeBackward", x.dtype)
  let (rows, n) = rowsOf(x)
  let p = L2Params(n: int32(n), eps: float32(eps), xOff: ? elementOffset(x), gOff: ? elementOffset(g),
                   yOff: ? elementOffset(dx))
  run[L](dev, "k_l2_normalize_backward", [x.buffer, g.buffer, dx.buffer], [arg(p)], rows)

# --- rows by number -------------------------------------------------------

type
  RowsParams {.bycopy.} = object
    n, width, srcCode, dstCode, size: int32
    tOff, iOff, dOff: int32

proc rowWidth(v: View): int =
  if v.dims[0] == 0: 0 else: v.numel div v.dims[0]

proc gpuGatherRows*[L](dev: Device, table, ids, dst: View): Result[void, ComputeError] {.nimcall, raises: [], gcsafe.} =
  let p = RowsParams(n: int32(ids.dims[0]), width: int32(rowWidth(table)),
                     srcCode: dtypeCode(table.dtype), dstCode: dtypeCode(dst.dtype),
                     size: int32(dtypeSize(table.dtype)), tOff: ? elementOffset(table),
                     iOff: ? elementOffset(ids), dOff: ? elementOffset(dst))
  if table.dtype != dst.dtype and (p.srcCode < 0 or p.dstCode < 0):
    return err(computeErr(cekDtype, dev.caps.name & " gatherRows: " & $table.dtype & " to " & $dst.dtype))
  if table.dtype == dst.dtype and p.size > 4:
    return err(computeErr(cekDtype, dev.caps.name & " gatherRows: rows of " & $table.dtype))
  run[L](dev, "k_gather_rows", [table.buffer, ids.buffer, dst.buffer, ? nanFlagsOf(dev)], [arg(p)], dst.numel)

proc gpuScatterAddRows*[L](dev: Device, src, ids, dst: View): Result[void, ComputeError] {.nimcall, raises: [], gcsafe.} =
  ? float32Only("scatterAddRows", dst.dtype)
  let p = RowsParams(n: int32(ids.dims[0]), width: int32(rowWidth(dst)), tOff: ? elementOffset(src),
                     iOff: ? elementOffset(ids), dOff: ? elementOffset(dst))
  run[L](dev, "k_scatter_add_rows", [src.buffer, ids.buffer, dst.buffer], [arg(p)], int(p.width))

# --- causal depthwise convolution -----------------------------------------

type
  ConvParams {.bycopy.} = object
    t, c, k, hasDx, hasDw: int32
    xOff, wOff, yOff, gOff, dxOff, dwOff: int32

proc gpuCausalConv1d*[L](dev: Device, x, w, y: View): Result[void, ComputeError] {.nimcall, raises: [], gcsafe.} =
  ? float32Only("causalConv1d", x.dtype)
  let p = ConvParams(t: int32(x.dims[0]), c: int32(x.dims[1]), k: int32(w.dims[1]),
                     xOff: ? elementOffset(x), wOff: ? elementOffset(w), yOff: ? elementOffset(y))
  run[L](dev, "k_conv1d", [x.buffer, w.buffer, y.buffer], [arg(p)], x.numel)

proc gpuCausalConv1dBackward*[L](dev: Device, g, x, w: View, dx, dw: Option[View]
                              ): Result[void, ComputeError] {.nimcall, raises: [], gcsafe.} =
  ? float32Only("causalConv1dBackward", x.dtype)
  var p = ConvParams(t: int32(x.dims[0]), c: int32(x.dims[1]), k: int32(w.dims[1]),
                     xOff: ? elementOffset(x), wOff: ? elementOffset(w), gOff: ? elementOffset(g))
  if dx.isSome:
    p.dxOff = ? elementOffset(dx.get)
    ? run[L](dev, "k_conv1d_dx", [g.buffer, w.buffer, dx.get.buffer], [arg(p)], x.numel)
  if dw.isSome:
    p.dwOff = ? elementOffset(dw.get)
    ? run[L](dev, "k_conv1d_dw", [g.buffer, x.buffer, dw.get.buffer], [arg(p)], w.numel)
  ok()

# --- the gated delta rule -------------------------------------------------

type
  DeltaParams {.bycopy.} = object
    t, h, dk, dv, gw: int32
    reads, keep, final: int32
    qOff, kOff, vOff, gOff, bOff, oOff, cOff, fOff: int32
  DeltaGradParams {.bycopy.} = object
    t, h, dk, dv, gw, groups: int32
    reads, hasFinal: int32
    dOff, qOff, kOff, vOff, gOff, bOff, cOff, fOff: int32
    dvOff: int32
  DeltaReduceParams {.bycopy.} = object
    t, h, dk, gw, groups, reads: int32
    dqOff, dkOff, dgOff, dbOff: int32

const deltaRowsPerGroup* = 16   ## the kernels' DELTA_SG: 16 simdgroups (warps) per threadgroup (block)

proc deltaVariant*(dk: int): Result[string, ComputeError] =
  ## The kernel instance whose R entries per thread hold a column of the state: R rows for
  ## each of the 16 simdgroups, a power of 2 up to 8.
  var r = 1
  while r * deltaRowsPerGroup < dk: r *= 2
  if r > 8:
    return err(computeErr(cekUnsupported, "gpu kernels: gatedDeltaRule with a key width of " & $dk &
      " (the kernels hold up to 128)"))
  ok($r)

proc offsetOr*(v: Option[View]): Result[int32, ComputeError] =
  if v.isSome: elementOffset(v.get) else: ok(0'i32)

proc bufferOr*(v: Option[View], stand: View): Buffer =
  ## The view's buffer, or `stand`'s for an operand the kernel is told not to touch.
  if v.isSome: v.get.buffer else: stand.buffer

proc gpuGatedDeltaRule*[L](dev: Device, q: Option[View], k, v, g, beta: View,
                         o, checkpoints, finalState: Option[View]): Result[void, ComputeError] {.nimcall, raises: [], gcsafe.} =
  ? float32Only("gatedDeltaRule", k.dtype)
  let (t, h, dk, dv) = (k.dims[0], k.dims[1], k.dims[2], v.dims[2])
  let variant = ? deltaVariant(dk)
  let p = DeltaParams(t: int32(t), h: int32(h), dk: int32(dk), dv: int32(dv), gw: int32(g.dims[2]),
                      reads: int32(o.isSome), keep: int32(checkpoints.isSome), final: int32(finalState.isSome),
                      qOff: ? offsetOr(q), kOff: ? elementOffset(k), vOff: ? elementOffset(v),
                      gOff: ? elementOffset(g), bOff: ? elementOffset(beta), oOff: ? offsetOr(o),
                      cOff: ? offsetOr(checkpoints), fOff: ? offsetOr(finalState))
  L.dispatch(dev, "k_delta_forward_" & variant,
         [bufferOr(q, k), k.buffer, v.buffer, g.buffer, beta.buffer, bufferOr(o, k),
          bufferOr(checkpoints, k), bufferOr(finalState, k)], [arg(p)],
         [(dv + 31) div 32, h, 1], deltaRowsPerGroup * 32)

proc gpuGatedDeltaRuleBackward*[L](dev: Device, dOut, q: Option[View], k, v, g, beta, checkpoints: View,
                                 dFinal, dq: Option[View], dk, dv, dg, dbeta: View
                                ): Result[void, ComputeError] {.nimcall, raises: [], gcsafe.} =
  ? float32Only("gatedDeltaRuleBackward", k.dtype)
  let (t, h, dkw, dvw) = (k.dims[0], k.dims[1], k.dims[2], v.dims[2])
  let variant = ? deltaVariant(dkw)
  let groups = (dvw + 31) div 32
  let p = DeltaGradParams(t: int32(t), h: int32(h), dk: int32(dkw), dv: int32(dvw), gw: int32(g.dims[2]),
                          groups: int32(groups), reads: int32(dOut.isSome), hasFinal: int32(dFinal.isSome),
                          dOff: ? offsetOr(dOut), qOff: ? offsetOr(q), kOff: ? elementOffset(k),
                          vOff: ? elementOffset(v), gOff: ? elementOffset(g), bOff: ? elementOffset(beta),
                          cOff: ? elementOffset(checkpoints), fOff: ? offsetOr(dFinal),
                          dvOff: ? elementOffset(dv))
  # Each column group's block of states (the state before the block and after each of its
  # tokens, 32 columns wide), and the groups' shares of the sums over columns.
  let hist = ? L.scratch(dev, h * groups * (deltaCheckpointEvery + 1) * dkw * 32)
  let rows = t * h * dkw
  let part = ? L.scratch(dev, 3 * groups * rows + groups * t * h)
  ? L.dispatch(dev, "k_delta_backward_" & variant,
           [bufferOr(dOut, k), bufferOr(q, k), k.buffer, v.buffer, g.buffer, beta.buffer, checkpoints.buffer,
            bufferOr(dFinal, k), hist, part, dv.buffer], [arg(p)], [groups, h, 1], deltaRowsPerGroup * 32)
  let r = DeltaReduceParams(t: int32(t), h: int32(h), dk: int32(dkw), gw: int32(g.dims[2]),
                            groups: int32(groups), reads: int32(dq.isSome), dqOff: ? offsetOr(dq),
                            dkOff: ? elementOffset(dk), dgOff: ? elementOffset(dg), dbOff: ? elementOffset(dbeta))
  run[L](dev, "k_delta_reduce", [part, bufferOr(dq, k), dk.buffer, dg.buffer, dbeta.buffer], [arg(r)], rows)

# --- the Mamba-2 scan -----------------------------------------------------

type
  SsmParams {.bycopy.} = object
    t, h, p, g, n, groups, keep: int32
    xOff, dtOff, aOff, bOff, cOff, yOff, gyOff, dxOff: int32
  SsmReduceParams {.bycopy.} = object
    t, h, g, n, groups: int32
    hasDt, hasA, hasB, hasC: int32
    dtOff, aOff, bOff, cOff: int32

proc ssmParams(x, dt, a, b, c: View): Result[SsmParams, ComputeError] =
  ok(SsmParams(t: int32(x.dims[0]), h: int32(x.dims[1]), p: int32(x.dims[2]), g: int32(b.dims[1]),
               n: int32(b.dims[2]), groups: int32((x.dims[2] + 31) div 32),
               xOff: ? elementOffset(x), dtOff: ? elementOffset(dt), aOff: ? elementOffset(a),
               bOff: ? elementOffset(b), cOff: ? elementOffset(c)))

proc gpuSsmScan*[L](dev: Device, x, dt, a, b, c, y: View, checkpoints: Option[View]
                 ): Result[void, ComputeError] {.nimcall, raises: [], gcsafe.} =
  ? float32Only("ssmScan", x.dtype)
  if checkpoints.isSome: ? float32Only("ssmScan checkpoints", checkpoints.get.dtype)
  let variant = ? deltaVariant(b.dims[2])
  var p = ? ssmParams(x, dt, a, b, c)
  p.keep = int32(checkpoints.isSome)
  p.yOff = ? elementOffset(y)
  if checkpoints.isSome and (? elementOffset(checkpoints.get)) != 0:
    return err(computeErr(cekShape, dev.caps.name & " ssmScan: checkpoints at an offset"))
  L.dispatch(dev, "k_ssm_forward_" & variant,
         [x.buffer, dt.buffer, a.buffer, b.buffer, c.buffer, y.buffer, bufferOr(checkpoints, x)], [arg(p)],
         [int(p.groups), x.dims[1], 1], deltaRowsPerGroup * 32)

proc gpuSsmScanBackward*[L](dev: Device, gy, x, dt, a, b, c, checkpoints: View,
                          dx, ddt, da, db, dc: Option[View]): Result[void, ComputeError] {.nimcall, raises: [], gcsafe.} =
  ? float32Only("ssmScanBackward", x.dtype)
  ? float32Only("ssmScanBackward checkpoints", checkpoints.dtype)
  if (? elementOffset(checkpoints)) != 0:
    return err(computeErr(cekShape, dev.caps.name & " ssmScanBackward: checkpoints at an offset"))
  let variant = ? deltaVariant(b.dims[2])
  var p = ? ssmParams(x, dt, a, b, c)
  p.gyOff = ? elementOffset(gy)
  p.dxOff = ? offsetOr(dx)
  let (t, h, n, units) = (int(p.t), int(p.h), int(p.n), int(p.h) * int(p.groups))
  let hist = ? L.scratch(dev, units * (ssmCheckpointEvery + 1) * n * 32)
  let part = ? L.scratch(dev, 2 * units * t * n + units * t + units)
  # dx is written per column; without one the kernel writes into the scratch's start, unread.
  let dxBuffer = if dx.isSome: dx.get.buffer else: part
  if dx.isNone: p.dxOff = 0
  ? L.dispatch(dev, "k_ssm_backward_" & variant,
           [gy.buffer, x.buffer, dt.buffer, a.buffer, b.buffer, c.buffer, checkpoints.buffer, hist, part, dxBuffer],
           [arg(p)], [int(p.groups), h, 1], deltaRowsPerGroup * 32)
  let r = SsmReduceParams(t: p.t, h: p.h, g: p.g, n: p.n, groups: p.groups,
                          hasDt: int32(ddt.isSome), hasA: int32(da.isSome), hasB: int32(db.isSome),
                          hasC: int32(dc.isSome), dtOff: ? offsetOr(ddt), aOff: ? offsetOr(da),
                          bOff: ? offsetOr(db), cOff: ? offsetOr(dc))
  if db.isSome or dc.isSome:
    ? run[L](dev, "k_ssm_reduce_bc", [part, bufferOr(db, x), bufferOr(dc, x)], [arg(r)], b.numel)
  if ddt.isSome or da.isSome:
    ? run[L](dev, "k_ssm_reduce_dt", [part, bufferOr(ddt, x), bufferOr(da, x)], [arg(r)], t * h)
  ok()

# --- the moving average and AdamW -----------------------------------------

type
  EmaParams {.bycopy.} = object
    t, d, xOff, pOff, yOff, gOff, dxOff, dpOff: int32
  AdamParams {.bycopy.} = object
    lr, beta1, beta2, eps, wd, c1, c2: float32
    rest1, rest2: float32   ## 1 - beta1, 1 - beta2, formed in float64 and rounded once
    vOff, mOff, sOff, gOff: int32

proc gpuEmaScan*[L](dev: Device, x, p, y: View): Result[void, ComputeError] {.nimcall, raises: [], gcsafe.} =
  ? float32Only("emaScan", x.dtype)
  let q = EmaParams(t: int32(x.dims[0]), d: int32(x.dims[1]), xOff: ? elementOffset(x),
                    pOff: ? elementOffset(p), yOff: ? elementOffset(y))
  run[L](dev, "k_ema_scan", [x.buffer, p.buffer, y.buffer], [arg(q)], x.dims[1])

proc gpuEmaScanBackward*[L](dev: Device, gy, x, p, y, dx, dp: View): Result[void, ComputeError] {.nimcall, raises: [], gcsafe.} =
  ? float32Only("emaScanBackward", x.dtype)
  let q = EmaParams(t: int32(x.dims[0]), d: int32(x.dims[1]), xOff: ? elementOffset(x),
                    pOff: ? elementOffset(p), yOff: ? elementOffset(y), gOff: ? elementOffset(gy),
                    dxOff: ? elementOffset(dx), dpOff: ? elementOffset(dp))
  let part = ? L.scratch(dev, x.numel)
  ? run[L](dev, "k_ema_scan_backward", [gy.buffer, x.buffer, p.buffer, y.buffer, dx.buffer, part], [arg(q)], x.dims[1])
  run[L](dev, "k_ema_dp", [part, dp.buffer], [arg(q)], x.dims[0])

proc gpuAdamW*[L](dev: Device, values, m, v, grad: View, step: int, lr, beta1, beta2, eps, weightDecay: float64
               ): Result[void, ComputeError] {.nimcall, raises: [], gcsafe.} =
  ? float32Only("adamW", values.dtype)
  let q = AdamParams(lr: float32(lr), beta1: float32(beta1), beta2: float32(beta2), eps: float32(eps),
                     wd: float32(weightDecay), c1: float32(1.0 - pow(beta1, float64(step))),
                     c2: float32(1.0 - pow(beta2, float64(step))),
                     rest1: float32(1.0 - beta1), rest2: float32(1.0 - beta2), vOff: ? elementOffset(values),
                     mOff: ? elementOffset(m), sOff: ? elementOffset(v), gOff: ? elementOffset(grad))
  run[L](dev, "k_adamw", [values.buffer, m.buffer, v.buffer, grad.buffer], [arg(q)], values.numel)


# --- matrix product -------------------------------------------------------

type
  GemmParams* {.bycopy.} = object
    ## The arguments of the tiled `k_gemm_<a>_<b>` kernels: operands as (batch, rows, cols)
    ## with their strides (a batch stride of 0 repeats one matrix) and their dtype codes.
    m*, n*, k*: int32
    transA*, transB*, accumulate*: int32
    aCode*, bCode*: int32
    aBatch*, aRow*, aCol*: int32
    bBatch*, bRow*, bCol*: int32
    cBatch*, cRow*: int32
    aOffset*, bOffset*, cOffset*: int32

proc layout(v: View): Result[tuple[batch, row, col, offset: int32], ComputeError] =
  ## The strides of the last two dims and of the batch dim (0 without one).
  let d = ? descOf(v)
  let r = v.dims.len
  let batch = if r == 3: v.strides[0] else: 0
  if not fits(batch):
    return err(computeErr(cekShape, "gpu kernels: gemm batch stride " & $batch))
  ok((int32(batch), d.strides[r - 2], d.strides[r - 1], d.offset))

proc gemmParams*(a, b, c: View, transA, transB, accumulate: bool): Result[GemmParams, ComputeError] =
  ## The tiled kernels read each operand where it is, in its dtype (float32, float16 or
  ## bfloat16): nothing is written out first.
  ? float32Only("gemm", c.dtype)
  let r = c.dims.len
  let (la, lb, lc) = (? layout(a), ? layout(b), ? layout(c))
  ok(GemmParams(
    m: int32(c.dims[r - 2]), n: int32(c.dims[r - 1]),
    k: int32(if transA: a.dims[r - 2] else: a.dims[r - 1]),
    transA: int32(transA), transB: int32(transB), accumulate: int32(accumulate),
    aCode: dtypeCode(a.dtype), bCode: dtypeCode(b.dtype),
    aBatch: la.batch, aRow: la.row, aCol: la.col,
    bBatch: lb.batch, bRow: lb.row, bCol: lb.col,
    cBatch: lc.batch, cRow: lc.row,
    aOffset: la.offset, bOffset: lb.offset, cOffset: lc.offset))

proc gemmKernel*(p: GemmParams): string =
  ## The instance for the operands' dtypes.
  "k_gemm_" & $p.aCode & "_" & $p.bCode
