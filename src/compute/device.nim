## The types every backend and every caller share: a device, a buffer on it, and a view into a buffer.
##
## A backend is a table of procs (`Backend`) that a device carries, not a
## subtype of `Device` with methods. Why not methods: a method that a backend
## does not override has to answer something at run time; a nil entry in the table is
## read as `cekUnsupported` by `ops`, which keeps every public proc
## `raises: []`.
##
## The backend procs take views that `ops` has already checked: same device,
## dtypes the operation takes, dims that fit, extents inside their buffers.
## A backend does not check them again and does not need to.

import std/[atomics, options, macros]
import ./errors, ./dtype
export errors, dtype, options

type
  UnaryOp* = enum
    ## Elementwise operations of one operand. Named, never a closure, so that
    ## every backend can compile the same set.
    ## The definitions (thresholds, which form of a formula, NaN handling)
    ## are the ones nim-autograd used before it moved onto compute;
    ## `unary_math` holds them, once
    ## for the CPU reference and the GPU kernels.
    uoNeg, uoAbs, uoSquare, uoSqrt, uoExp, uoLog, uoTanh,
    uoSigmoid, uoSilu, uoRelu, uoSoftplus, uoSignedSqrt,
    uoGeluTanh  ## GELU's tanh approximation, 0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3)))
    uoScale   ## x * params.alpha
    uoClamp   ## min(max(x, params.lo), params.hi)

  UnaryParams* = object
    ## The scalars a few unary operations take; the others ignore it. An
    ## operation rounds them to its compute type once (CT-2).
    alpha*, lo*, hi*: float64
    floor*: float64   ## uoSignedSqrt: |x| below it counts as `floor`

  BinaryOp* = enum
    ## Elementwise operations of two operands, after broadcasting.
    boAdd, boSub, boMul, boDiv, boMax, boMin

  ReduceOp* = enum
    roSum, roMean, roMax

  NanDrop* = enum
    ## The operations that can drop a NaN of their input: compare it away or cast it to a
    ## dtype without NaN (ND-1, ND-2). The ordinals index the device's
    ## record (`Device.nanFlags`), and the kernels write them by number (ND_* in
    ## `kernels.metal` and `kernels.cu`): append, never reorder.
    ndRelu, ndClamp, ndSignedSqrt,
    ndAbsBackward, ndReluBackward, ndClampBackward, ndSignedSqrtBackward,
    ndCast   ## `copy` and `gatherRows` from a float dtype to an integer or bool

  Capabilities* = object
    name*: string          ## for logs and errors; callers do not branch on it
    dtypes*: set[DType]    ## the dtypes its math operations take
    hostVisible*: bool     ## whether the host can read its memory directly
    orderedTransfers*: bool
      ## whether `copyIn` and `copyOut` take their place in the device's queue
      ## (COMPUTE-14): `copyIn` takes the bytes at the call and runs after the work
      ## queued before it, and `copyOut` returns once everything queued before it
      ## has run. A device whose queue lives on another machine does this; a local
      ## GPU, whose copies bypass the queue, does not.

  TransferStats* = object
    ## Copies made because the device memory is not visible to the host.
    ## A host-visible device never counts any.
    toHost*, toDevice*: int
    bytesToHost*, bytesToDevice*: int

  Device* = ref object
    backend*: Backend
    caps*: Capabilities
    state*: RootRef        ## the backend's own data (queue, caches): a ref of a type the backend
                           ## derives from RootObj, so it lives and dies with the device and is read
                           ## back with `of`, never a cast
    stats*: TransferStats
    pending*: bool         ## work queued since the last sync; set through
                           ## `markPending`, cleared through `clearPending`
    nanFlags*: Buffer      ## the record of dropped NaN: one uint32 per `NanDrop`, which
                           ## an operation sets to 1 when it drops one (ND-3); nil on a device that keeps no record

  BufferObj* = object
    device*: Device
    handle*: pointer
    byteLen*: int
    host*: pointer         ## the host address of the memory, or nil when the
                           ## host cannot see it; fixed at allocation

  Buffer* = ref BufferObj
    ## Device memory. Freed by its destructor when the last reference goes;
    ## there is no `free` to call by hand.

  View* = object
    ## A typed, strided window on a buffer. `strides` count elements, not
    ## bytes; a stride of 0 repeats an element (broadcasting).
    buffer*: Buffer
    offset*: int           ## bytes from the start of the buffer
    dtype*: DType
    dims*: seq[int]
    strides*: seq[int]

  LaunchParamKind* = enum
    ## What a kernel parameter is, as nim-kernel-gen's `ParamKind` says it. Declared here, not
    ## imported: nim-kernel-gen's `--path` does not travel to the packages that import compute,
    ## and importing it would stop all of them building. `lpOther` is every kind this package
    ## does not launch (the record of dropped NaN, its word, a layout), so a kind that
    ## nim-kernel-gen adds later is refused until it is taken here.
    lpScalar   ## passed by value
    lpBuffer   ## an `openArray`
    lpCount    ## the element count the generator appends
    lpOther

  LaunchScalar* = enum
    ## The scalar types of a kernel; `lsOther` is one this package does not know.
    lsBool, lsInt32, lsUInt32, lsFloat32, lsOther

  LaunchParam* = object
    ## One parameter of a generated kernel (an entry of `<name>Params`, which nim-kernel-gen types `KernelParam`: the same fields).
    name*: string
    kind*: LaunchParamKind
    elem*: LaunchScalar    ## the scalar's type, or the buffer's element type
    writable*: bool        ## a `var openArray`
    slot*: int             ## Metal `[[buffer(slot)]]`, the CUDA parameter position

  KernelSource* = object
    ## A kernel as `{.deviceKernel.}` generates it: the entry's
    ## name, the source for each family of device, and the argument list the sources agree on.
    entry*: string
    metal*: string
    cuda*: string
    params*: seq[LaunchParam]

  KernelArgKind* = enum
    kaView, kaFloat32, kaInt32, kaUInt32, kaBool

  KernelArg* = object
    ## One argument of a launch: a view for a buffer, or a scalar of the types a kernel takes.
    case kind*: KernelArgKind
    of kaView: view*: View
    of kaFloat32: f32*: float32
    of kaInt32: i32*: int32
    of kaUInt32: u32*: uint32
    of kaBool: flag*: bool

  AllocProc* = proc (dev: Device, bytes: int): Result[pointer, ComputeError] {.nimcall, raises: [], gcsafe.}
    ## Zero-filled memory of at least `bytes` (at least 1).
  FreeProc* = proc (dev: Device, handle: pointer, bytes: int) {.nimcall, raises: [], gcsafe.}
  HostPointerProc* = proc (dev: Device, handle: pointer): pointer {.nimcall, raises: [], gcsafe.}
    ## The host address of the memory, or nil when the host cannot see it.
  CopyInProc* = proc (dev: Device, handle: pointer, offset: int, src: pointer,
                      bytes: int): Result[void, ComputeError] {.nimcall, raises: [], gcsafe.}
  CopyOutProc* = proc (dev: Device, handle: pointer, offset: int, dst: pointer,
                       bytes: int): Result[void, ComputeError] {.nimcall, raises: [], gcsafe.}
  SyncProc* = proc (dev: Device): Result[void, ComputeError] {.nimcall, raises: [], gcsafe.}
  TrimProc* = proc (dev: Device): Result[void, ComputeError] {.nimcall, raises: [], gcsafe.}
    ## Returns the memory the device keeps for later allocations, and that no live
    ## buffer uses, to outside the device (its driver, the system). Called with
    ## nothing queued (`ops.trim` syncs first). A device that keeps no such memory
    ## does nothing and answers ok; it does not leave the entry nil (COMPUTE-15).
  CopyViewProc* = proc (dev: Device, src, dst: View): Result[void, ComputeError] {.nimcall, raises: [], gcsafe.}
    ## Element by element, converting the dtype; same dims.
  FillProc* = proc (dev: Device, dst: View, value: float64): Result[void, ComputeError] {.nimcall, raises: [], gcsafe.}
  GemmProc* = proc (dev: Device, a, b, c: View, transA, transB, accumulate: bool
                   ): Result[void, ComputeError] {.nimcall, raises: [], gcsafe.}
  UnaryProc* = proc (dev: Device, op: UnaryOp, params: UnaryParams, x, y: View
                    ): Result[void, ComputeError] {.nimcall, raises: [], gcsafe.}
  BinaryProc* = proc (dev: Device, op: BinaryOp, a, b, y: View
                     ): Result[void, ComputeError] {.nimcall, raises: [], gcsafe.}
    ## `a` and `b` arrive with `y`'s dims, broadcast by zero strides.
  UnaryBackwardProc* = proc (dev: Device, op: UnaryOp, params: UnaryParams, x, y, g, dx: View
                            ): Result[void, ComputeError] {.nimcall, raises: [], gcsafe.}
    ## dx = the gradient of `op` at `x` (whose result was `y`) for the
    ## incoming gradient `g`; all four have the same dims.
  ReduceProc* = proc (dev: Device, op: ReduceOp, x: View, axis: int, y: View
                     ): Result[void, ComputeError] {.nimcall, raises: [], gcsafe.}
    ## `y` has `x`'s dims with `axis` of length 1.
  SoftmaxProc* = proc (dev: Device, x: View, axis: int, y: View
                      ): Result[void, ComputeError] {.nimcall, raises: [], gcsafe.}

  RmsNormProc* = proc (dev: Device, x, y: View, weight: Option[View], eps: float64
                      ): Result[void, ComputeError] {.nimcall, raises: [], gcsafe.}
    ## Row by row along the last axis; contiguous views.
  RmsNormBackwardProc* = proc (dev: Device, x, g: View, weight: Option[View], eps: float64,
                               dx, dw: Option[View]): Result[void, ComputeError] {.nimcall, raises: [], gcsafe.}
  RopeProc* = proc (dev: Device, x, cosT, sinT, y: View, inverse, adjacent: bool
                   ): Result[void, ComputeError] {.nimcall, raises: [], gcsafe.}
  CausalMaskProc* = proc (dev: Device, x, y: View, queryLength, offset, window: int, fill: float64,
                          zeroMasked: bool): Result[void, ComputeError] {.nimcall, raises: [], gcsafe.}

  CrossEntropyChunkProc* = proc (dev: Device, scores, targets, probs, state: View, first: int,
                                 softcap: float64): Result[void, ComputeError] {.nimcall, raises: [], gcsafe.}
    ## Folds one chunk of the vocabulary's scores into each row's running
    ## (max, sum of exp, weighted target score).
  CrossEntropyChunkBackwardProc* = proc (dev: Device, scores, targets, probs, lse, dScores: View,
                                         first: int, gradScale, softcap: float64
                                        ): Result[void, ComputeError] {.nimcall, raises: [], gcsafe.}

  GatedDeltaRuleProc* = proc (dev: Device, q: Option[View], k, v, g, beta: View,
                              o, checkpoints, finalState: Option[View]
                             ): Result[void, ComputeError] {.nimcall, raises: [], gcsafe.}
  GatedDeltaRuleBackwardProc* = proc (dev: Device, dOut, q: Option[View], k, v, g, beta, checkpoints: View,
                                      dFinal, dq: Option[View], dk, dv, dg, dbeta: View
                                     ): Result[void, ComputeError] {.nimcall, raises: [], gcsafe.}

  CausalConv1dProc* = proc (dev: Device, x, w, y: View): Result[void, ComputeError] {.nimcall, raises: [], gcsafe.}
  CausalConv1dBackwardProc* = proc (dev: Device, g, x, w: View, dx, dw: Option[View]
                                   ): Result[void, ComputeError] {.nimcall, raises: [], gcsafe.}

  GatherRowsProc* = proc (dev: Device, table, ids, dst: View): Result[void, ComputeError] {.nimcall, raises: [], gcsafe.}
    ## dst[i] = table[ids[i]], converting the dtype as `copy` does; rows are the first axis.
  ScatterAddRowsProc* = proc (dev: Device, src, ids, dst: View): Result[void, ComputeError] {.nimcall, raises: [], gcsafe.}
    ## dst[ids[i]] += src[i], for i in order.

  L2NormalizeProc* = proc (dev: Device, x, y: View, eps: float64): Result[void, ComputeError] {.nimcall, raises: [], gcsafe.}
  L2NormalizeBackwardProc* = proc (dev: Device, x, g, dx: View, eps: float64): Result[void, ComputeError] {.nimcall, raises: [], gcsafe.}

  SsmScanProc* = proc (dev: Device, x, dt, a, b, c, y: View, checkpoints: Option[View]
                       ): Result[void, ComputeError] {.nimcall, raises: [], gcsafe.}
  SsmScanBackwardProc* = proc (dev: Device, gy, x, dt, a, b, c, checkpoints: View,
                               dx, ddt, da, db, dc: Option[View]): Result[void, ComputeError] {.nimcall, raises: [], gcsafe.}

  EmaScanProc* = proc (dev: Device, x, p, y: View): Result[void, ComputeError] {.nimcall, raises: [], gcsafe.}
  EmaScanBackwardProc* = proc (dev: Device, gy, x, p, y, dx, dp: View): Result[void, ComputeError] {.nimcall, raises: [], gcsafe.}
  AdamWProc* = proc (dev: Device, values, m, v, grad: View, step: int,
                     lr, beta1, beta2, eps, weightDecay: float64): Result[void, ComputeError] {.nimcall, raises: [], gcsafe.}

  KernelProc* = proc (dev: Device, src: KernelSource, args: openArray[KernelArg], threads: uint32
                     ): Result[void, ComputeError] {.nimcall, raises: [], gcsafe.}
    ## Compiles `src` for the device (once per source, `kernelCacheLimit` held) and runs
    ## `entry` over `threads` threads, one dimension. `args` are the params without `kg_count`,
    ## in order, already checked by `ops.launchKernel`; the device binds `threads` as
    ## `kg_count` and each argument at its param's slot (`kernel_launch.bindKernelArgs`).

  SnakeParams* {.bycopy.} = object
    t*, xo*, ao*, io*, yo*, bo*, useBias*: int32

  Conv1dParams* {.bycopy.} = object
    ## Shared 32-bit kernel ABI. stride > 0 denotes transposed convolution.
    t*, n*, ic*, oc*, k*, dilation*, left*, stride*, flags*: int32
    xo*, wo*, yo*, bo*, ro*: int32

  GemvQ4KProc* = proc (dev: Device, weights, x, y: Buffer, rows, blocks: int, silu: bool
                      ): Result[void, ComputeError] {.nimcall, raises: [], gcsafe.}
    ## Every field of `Backend` has a named procedure type: users read the parameters from the
    ## type's declaration (a backend that forwards the calls to another machine, for one).

  Conv1dProc* = proc (dev: Device, x, w, y, bias, residual: Buffer, p: Conv1dParams
                     ): Result[void, ComputeError] {.nimcall, raises: [], gcsafe.}

  SnakeBetaProc* = proc (dev: Device, x, alpha, invBeta, y, bias: Buffer, channels: int, p: SnakeParams
                        ): Result[void, ComputeError] {.nimcall, raises: [], gcsafe.}

  Backend* = object
    ## What a device can do. A nil operation is an operation the device does
    ## not have; `ops` answers `cekUnsupported` for it and never computes it
    ## somewhere else.
    alloc*: AllocProc
    free*: FreeProc
    hostPointer*: HostPointerProc
    copyIn*: CopyInProc
    copyOut*: CopyOutProc
    sync*: SyncProc
    trim*: TrimProc
    copyView*: CopyViewProc
    fill*: FillProc
    gemm*: GemmProc
    unary*: UnaryProc
    unaryBackward*: UnaryBackwardProc
    binary*: BinaryProc
    reduce*: ReduceProc
    softmax*: SoftmaxProc
    rmsNorm*: RmsNormProc
    rmsNormBackward*: RmsNormBackwardProc
    rope*: RopeProc
    causalMask*: CausalMaskProc
    crossEntropyChunk*: CrossEntropyChunkProc
    crossEntropyChunkBackward*: CrossEntropyChunkBackwardProc
    gatedDeltaRule*: GatedDeltaRuleProc
    gatedDeltaRuleBackward*: GatedDeltaRuleBackwardProc
    causalConv1d*: CausalConv1dProc
    causalConv1dBackward*: CausalConv1dBackwardProc
    gatherRows*: GatherRowsProc
    scatterAddRows*: ScatterAddRowsProc
    l2Normalize*: L2NormalizeProc
    l2NormalizeBackward*: L2NormalizeBackwardProc
    ssmScan*: SsmScanProc
    ssmScanBackward*: SsmScanBackwardProc
    emaScan*: EmaScanProc
    emaScanBackward*: EmaScanBackwardProc
    adamW*: AdamWProc
    kernel*: KernelProc
    # Append entries so users that number the table keep their existing IDs.
    gemvQ4K*: GemvQ4KProc
    conv1d*: Conv1dProc
    snakeBeta*: SnakeBetaProc

var liveBufferCount: Atomic[int]

proc markPending*(dev: Device) {.raises: [].} =
  ## Called by a backend when it queues work that the host must wait for.
  dev.pending = true

proc clearPending*(dev: Device) {.raises: [].} =
  ## Called once `dev` has finished everything it had queued.
  dev.pending = false

proc `=copy`(dst: var BufferObj, src: BufferObj) {.error: "a buffer is shared through its ref, never copied".}

proc `=destroy`(b: BufferObj) {.raises: [].} =
  if b.handle != nil and b.device != nil and b.device.backend.free != nil:
    b.device.backend.free(b.device, b.handle, b.byteLen)
    discard liveBufferCount.fetchSub(1)
  `=destroy`(b.device)   # a custom =destroy does not release the ref fields itself

proc openNanFlags*(dev: Device): Result[void, ComputeError] {.raises: [].} =
  ## Gives `dev` its record of dropped NaN, zero-filled; a backend calls it once it has
  ## made the device. The device holds the buffer for as long as it lives.
  let bytes = (ord(high(NanDrop)) + 1) * sizeof(uint32)
  let handle = ? dev.backend.alloc(dev, bytes)
  discard liveBufferCount.fetchAdd(1)
  dev.nanFlags = Buffer(device: dev, handle: handle, byteLen: bytes,
                        host: dev.backend.hostPointer(dev, handle))
  ok()

proc liveBuffers*(): int {.raises: [].} =
  ## Buffers allocated and not yet freed, across every device.
  liveBufferCount.load

proc noteAllocated*() {.raises: [].} =
  ## Called by `ops.allocBuffer` once a backend has handed out memory.
  discard liveBufferCount.fetchAdd(1)

func elementCount*(dims: openArray[int]): int {.raises: [].} =
  result = 1
  for d in dims: result *= d

func contiguousStrides*(dims: openArray[int]): seq[int] {.raises: [].} =
  ## Row-major strides, in elements.
  result = newSeq[int](dims.len)
  var step = 1
  for i in countdown(dims.high, 0):
    result[i] = step
    step *= max(dims[i], 1)

func numel*(v: View): int {.raises: [].} = elementCount(v.dims)

func rank*(v: View): int {.raises: [].} = v.dims.len

func device*(v: View): Device {.raises: [].} =
  if v.buffer.isNil: nil else: v.buffer.device

func isContiguous*(v: View): bool {.raises: [].} =
  ## Row-major with no gaps and no repeats (dims of length 1 may have any stride).
  var step = 1
  for i in countdown(v.dims.high, 0):
    if v.dims[i] != 1 and v.strides[i] != step: return false
    step *= v.dims[i]
  true

const
  kernelCacheLimit* = 64
    ## Sources a device holds compiled; the oldest is dropped past it.
  kernelSourceLimit* = 256 * 1024
    ## Bytes of one source `launchKernel` takes.

func kernelArg*(v: View): KernelArg {.raises: [].} = KernelArg(kind: kaView, view: v)
func kernelArg*(x: float32): KernelArg {.raises: [].} = KernelArg(kind: kaFloat32, f32: x)
func kernelArg*(x: int32): KernelArg {.raises: [].} = KernelArg(kind: kaInt32, i32: x)
func kernelArg*(x: uint32): KernelArg {.raises: [].} = KernelArg(kind: kaUInt32, u32: x)
func kernelArg*(x: bool): KernelArg {.raises: [].} = KernelArg(kind: kaBool, flag: x)

func kernelParamsOf*[T](generated: openArray[T]): seq[LaunchParam] {.raises: [].} =
  ## The entries of a `<name>Params` const as `LaunchParam`s. It reads them by field and by the
  ## names of their enums, so this package needs nothing of nim-kernel-gen.
  for g in generated:
    let kind =
      case $g.kind
      of "pkScalar": lpScalar
      of "pkBuffer": lpBuffer
      of "pkCount": lpCount
      else: lpOther
    let elem =
      case $g.elem
      of "skBool": lsBool
      of "skInt32": lsInt32
      of "skUInt32": lsUInt32
      of "skFloat32": lsFloat32
      else: lsOther
    result.add LaunchParam(name: g.name, kind: kind, elem: elem, writable: g.writable, slot: g.slot)

macro kernelSourceOf*(name: untyped): untyped =
  ## The `KernelSource` of a kernel written with `{.deviceKernel.}`: `<name>Metal`, `<name>Cuda`
  ## and `<name>Params` in the caller's scope.
  let n = $name
  result = nnkObjConstr.newTree(bindSym"KernelSource",
    nnkExprColonExpr.newTree(ident"entry", newLit(n)),
    nnkExprColonExpr.newTree(ident"metal", ident(n & "Metal")),
    nnkExprColonExpr.newTree(ident"cuda", ident(n & "Cuda")),
    nnkExprColonExpr.newTree(ident"params", newCall(bindSym"kernelParamsOf", ident(n & "Params"))))
