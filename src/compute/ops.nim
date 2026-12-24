## The public operations. Every check lives
## here, once: devices match, dtypes are taken, dims fit, and every view lies
## inside its buffer. A backend receives only views that passed, and an
## operation that fails a check writes nothing.
##
## Outputs are views the caller allocated; an operation never allocates its
## own result. That keeps "the output is unchanged on failure" a property of
## this module rather than of each backend.

import ./device, ./delta_rule
export device, deltaCheckpointEvery, ssmCheckpointEvery

# --- buffers and views ----------------------------------------------------

proc allocBuffer*(dev: Device, bytes: int): Result[Buffer, ComputeError] {.raises: [].} =
  ## Zero-filled memory on `dev`.
  if dev.isNil:
    return err(computeErr(cekDevice, "allocBuffer: no device"))
  if bytes < 0:
    return err(computeErr(cekShape, "allocBuffer: negative size " & $bytes))
  let handle = ? dev.backend.alloc(dev, bytes)
  noteAllocated()
  let host = if dev.caps.hostVisible: dev.backend.hostPointer(dev, handle) else: nil
  ok(Buffer(device: dev, handle: handle, byteLen: bytes, host: host))

proc newView*(dev: Device, dtype: DType, dims: openArray[int]): Result[View, ComputeError] {.raises: [].} =
  ## A contiguous, zero-filled view of its own buffer.
  for d in dims:
    if d < 0:
      return err(computeErr(cekShape, "newView: negative dimension in " & $(@dims)))
  let buf = ? allocBuffer(dev, elementCount(dims) * dtypeSize(dtype))
  ok(View(buffer: buf, offset: 0, dtype: dtype, dims: @dims, strides: contiguousStrides(dims)))

proc spanBytes(v: View): int =
  ## Bytes from the view's offset to the end of its last element.
  if elementCount(v.dims) == 0: return 0
  var last = 0
  for i, d in v.dims: last += (d - 1) * v.strides[i]
  (last + 1) * dtypeSize(v.dtype)

proc checkInside*(v: View, what: string): Result[void, ComputeError] {.raises: [].} =
  if v.buffer.isNil:
    return err(computeErr(cekDevice, what & ": a view without a buffer"))
  if v.dims.len != v.strides.len:
    return err(computeErr(cekShape, what & ": " & $v.dims.len & " dims but " &
      $v.strides.len & " strides"))
  for i, d in v.dims:
    if d < 0 or v.strides[i] < 0:
      return err(computeErr(cekShape, what & ": dims " & $v.dims & " strides " & $v.strides &
        " (negative values are not taken)"))
  if v.dtype in {dtComplex64, dtComplex128}:
    return err(computeErr(cekDtype, what & ": complex views are not taken"))
  if v.offset < 0 or v.offset + spanBytes(v) > v.buffer.byteLen:
    return err(computeErr(cekShape, what & ": view of " & $spanBytes(v) & " bytes at " &
      $v.offset & " runs past a buffer of " & $v.buffer.byteLen))
  ok()

proc viewOf*(buf: Buffer, dtype: DType, dims: openArray[int], strides: openArray[int] = [],
             offset: int = 0): Result[View, ComputeError] {.raises: [].} =
  ## A view on an existing buffer; contiguous strides when none are given.
  let v = View(buffer: buf, offset: offset, dtype: dtype, dims: @dims,
               strides: if strides.len == 0: contiguousStrides(dims) else: @strides)
  ? checkInside(v, "viewOf")
  ok(v)

proc sameDevice(what: string, views: varargs[View]): Result[Device, ComputeError] =
  let dev = views[0].device
  for v in views:
    if v.device != dev:
      return err(computeErr(cekDevice, what & ": views on " & v.device.caps.name &
        " and " & dev.caps.name))
  ok(dev)

proc mathDtype(dev: Device, what: string, dt: DType): Result[void, ComputeError] =
  if dt notin dev.caps.dtypes:
    return err(computeErr(cekDtype, what & ": " & $dt & " is not taken on " & dev.caps.name))
  ok()

template need(dev: Device, entry: untyped, what: string) =
  if dev.backend.entry.isNil:
    return err(computeErr(cekUnsupported, what & " is not implemented on " & dev.caps.name))

# --- host access ----------------------------------------------------------

proc sync*(dev: Device): Result[void, ComputeError] {.raises: [].} =
  ## Waits until everything queued on `dev` has run.
  ? dev.backend.sync(dev)
  clearPending(dev)
  ok()

proc trim*(dev: Device): Result[void, ComputeError] {.raises: [].} =
  ## Gives the memory `dev` keeps for later allocations, and that no live buffer
  ## uses, back to outside the device, once the work queued on it has run
  ## (COMPUTE-15). Live buffers are untouched. A device that keeps none does nothing.
  need(dev, trim, "trim")
  ? sync(dev)
  dev.backend.trim(dev)

proc hostPointer*(buf: Buffer): Result[pointer, ComputeError] {.raises: [].} =
  ## The host address of the buffer after a sync, or `cekDevice` when the host
  ## cannot see the device's memory.
  if buf.host.isNil:
    return err(computeErr(cekDevice, buf.device.caps.name & " memory is not visible to the host"))
  if buf.device.pending:
    ? sync(buf.device)
  ok(buf.host)

proc settleOrDie*(buf: Buffer) {.noinline, raises: [].} =
  ## The slow side of `hostAddress`; public only because the template expands
  ## in the caller's module.
  if buf.host.isNil:
    raiseAssert buf.device.caps.name & " memory is not visible to the host"
  if buf.device.pending:
    let r = sync(buf.device)
    if r.isErr:
      raiseAssert "waiting for " & buf.device.caps.name & ": " & $r.error

template hostAddress*(buf: Buffer): pointer =
  ## `hostPointer` for a caller that has already decided the host must see
  ## this buffer: the address, after waiting for queued work, and a defect
  ## otherwise. A template, not an inline proc: ml_core's typed views call it
  ## once per element, and an inline proc in another module is not always
  ## inlined by the C compiler.
  let b {.cursor.} = buf
  if b.host.isNil or b.device.pending:
    settleOrDie(b)
  b.host

proc writeBytes*(buf: Buffer, offset: int, src: openArray[byte]): Result[void, ComputeError] {.raises: [].} =
  if offset < 0 or offset + src.len > buf.byteLen:
    return err(computeErr(cekShape, "writeBytes: " & $src.len & " bytes at " & $offset &
      " run past a buffer of " & $buf.byteLen))
  if src.len == 0: return ok()
  let dev = buf.device
  # Queued work may still read this buffer. A device that queues copies in order
  # runs the copy after that work; any other must finish it first.
  if not dev.caps.orderedTransfers:
    ? sync(dev)
  ? dev.backend.copyIn(dev, buf.handle, offset, unsafeAddr src[0], src.len)
  if not dev.caps.hostVisible:
    inc dev.stats.toDevice
    dev.stats.bytesToDevice += src.len
  ok()

proc readBytes*(buf: Buffer, offset, count: int): Result[seq[byte], ComputeError] {.raises: [].} =
  if offset < 0 or count < 0 or offset + count > buf.byteLen:
    return err(computeErr(cekShape, "readBytes: " & $count & " bytes at " & $offset &
      " run past a buffer of " & $buf.byteLen))
  var data = newSeq[byte](count)
  if count == 0: return ok(data)
  let dev = buf.device
  if dev.caps.orderedTransfers:
    # the copy itself waits for everything queued before it
    ? dev.backend.copyOut(dev, buf.handle, offset, addr data[0], count)
    clearPending(dev)
  else:
    ? sync(dev)
    ? dev.backend.copyOut(dev, buf.handle, offset, addr data[0], count)
  if not dev.caps.hostVisible:
    inc dev.stats.toHost
    dev.stats.bytesToHost += count
  ok(data)

proc moveTo*(views: openArray[View], dst: Device): Result[void, ComputeError] {.raises: [].} =
  ## Moves the buffers of `views` to `dst` at a boundary the caller chose.
  ## Each buffer keeps its ref and comes to hold memory on `dst` with the same bytes, so the
  ## views, and anything else holding those buffers, are used on `dst` unchanged (MV-1, MV-4).
  ## The devices the buffers are on finish their queued work first (MV-2). All or nothing: the
  ## memory on the old devices is given back only once every buffer was copied, and a failure
  ## leaves every buffer where it was (MV-3). Refused, before anything moves, when `dst` does
  ## not take a view's dtype (MV-7). Buffers not passed stay where they are (MV-5).
  ##
  ## A buffer's host address changes with it: one a caller read through `hostPointer` before
  ## the move is the old memory's.
  if dst.isNil:
    return err(computeErr(cekDevice, "moveTo: no device"))
  var buffers: seq[Buffer]
  for v in views:
    if v.buffer.isNil:
      return err(computeErr(cekDevice, "moveTo: a view without a buffer"))
    ? mathDtype(dst, "moveTo", v.dtype)
    if v.buffer.device != dst and v.buffer notin buffers:
      buffers.add v.buffer
  var synced: seq[Device]
  for b in buffers:
    if b.device notin synced:
      ? sync(b.device)
      synced.add b.device
  # Copied through the host, counted as any other copy on both devices (MV-6). Until every
  # buffer is copied the copies are buffers of their own, which free themselves on a failure.
  var copies: seq[Buffer]
  for b in buffers:
    let bytes = ? readBytes(b, 0, b.byteLen)
    let copy = ? allocBuffer(dst, b.byteLen)
    ? writeBytes(copy, 0, bytes)
    copies.add copy
  for i, b in buffers:
    # Each copy leaves with the old memory, and frees it when it goes.
    swap(b.device, copies[i].device)
    swap(b.handle, copies[i].handle)
    swap(b.host, copies[i].host)
  ok()

proc takeNanDrops*(dev: Device): Result[set[NanDrop], ComputeError] {.raises: [].} =
  ## The operations that dropped a NaN of their input on `dev` since the last call (or
  ## since the device opened), once the work queued on it has run; the record is then
  ## cleared (ND-5). The values those operations wrote are unchanged:
  ## this is the fact that a NaN went, not an error. `cekUnsupported` on a device that
  ## keeps no record.
  if dev.nanFlags.isNil:
    return err(computeErr(cekUnsupported, dev.caps.name & ": no record of dropped NaN"))
  let words = ? readBytes(dev.nanFlags, 0, dev.nanFlags.byteLen)
  var dropped: set[NanDrop]
  for kind in NanDrop:
    let at = ord(kind) * sizeof(uint32)
    if words[at] != 0 or words[at + 1] != 0 or words[at + 2] != 0 or words[at + 3] != 0:
      dropped.incl kind
  if dropped != {}:
    # Not `writeBytes`: the read above has waited for the queue, and a second wait would
    # find nothing to wait for (COMPUTE-27 asks for one).
    var zeros = newSeq[byte](dev.nanFlags.byteLen)   # var: copyIn takes its address
    ? dev.backend.copyIn(dev, dev.nanFlags.handle, 0, addr zeros[0], zeros.len)
    if not dev.caps.hostVisible:
      inc dev.stats.toDevice
      dev.stats.bytesToDevice += zeros.len
  ok(dropped)

proc transferStats*(dev: Device): TransferStats {.raises: [].} = dev.stats

# --- operations -----------------------------------------------------------

proc copy*(src, dst: View): Result[void, ComputeError] {.raises: [].} =
  ## dst = src element by element, converting the dtype (float16 and bfloat16
  ## round to nearest even; float to integer goes toward zero, saturates, and
  ## takes NaN to 0).
  ? checkInside(src, "copy")
  ? checkInside(dst, "copy")
  let dev = ? sameDevice("copy", src, dst)
  if src.dims != dst.dims:
    return err(computeErr(cekShape, "copy: dims " & $src.dims & " to " & $dst.dims))
  need(dev, copyView, "copy")
  dev.backend.copyView(dev, src, dst)

proc fill*(dst: View, value: float64): Result[void, ComputeError] {.raises: [].} =
  ? checkInside(dst, "fill")
  let dev = dst.device
  need(dev, fill, "fill")
  dev.backend.fill(dev, dst, value)

proc unary*(op: UnaryOp, x, y: View, params = UnaryParams()): Result[void, ComputeError] {.raises: [].} =
  ? checkInside(x, "unary")
  ? checkInside(y, "unary")
  let dev = ? sameDevice("unary", x, y)
  if x.dims != y.dims:
    return err(computeErr(cekShape, "unary: dims " & $x.dims & " to " & $y.dims))
  if x.dtype != y.dtype:
    return err(computeErr(cekDtype, "unary: " & $x.dtype & " to " & $y.dtype))
  ? mathDtype(dev, "unary", x.dtype)
  need(dev, unary, "unary")
  dev.backend.unary(dev, op, params, x, y)

proc unaryBackward*(op: UnaryOp, x, y, g, dx: View, params = UnaryParams()
                   ): Result[void, ComputeError] {.raises: [].} =
  ## dx = the gradient of `unary(op, x, y, params)` for the incoming `g`.
  for (name, v) in [("x", x), ("y", y), ("g", g), ("dx", dx)]:
    ? checkInside(v, "unaryBackward " & name)
  let dev = ? sameDevice("unaryBackward", x, y, g, dx)
  for v in [y, g, dx]:
    if v.dims != x.dims:
      return err(computeErr(cekShape, "unaryBackward: dims " & $v.dims & " against " & $x.dims))
    if v.dtype != x.dtype:
      return err(computeErr(cekDtype, "unaryBackward: " & $v.dtype & " against " & $x.dtype))
  ? mathDtype(dev, "unaryBackward", x.dtype)
  need(dev, unaryBackward, "unaryBackward")
  dev.backend.unaryBackward(dev, op, params, x, y, g, dx)

proc broadcastTo(v: View, dims: seq[int]): Result[View, ComputeError] =
  ## `v` seen with `dims`: leading dims are added and length-1 dims are
  ## repeated, both by stride 0 (NumPy's rule).
  if v.dims.len > dims.len:
    return err(computeErr(cekShape, "cannot broadcast " & $v.dims & " to " & $dims))
  let lead = dims.len - v.dims.len
  var strides = newSeq[int](dims.len)
  for i in 0 ..< dims.len:
    if i < lead: continue
    let d = v.dims[i - lead]
    if d == dims[i]: strides[i] = v.strides[i - lead]
    elif d == 1: strides[i] = 0
    else: return err(computeErr(cekShape, "cannot broadcast " & $v.dims & " to " & $dims))
  ok(View(buffer: v.buffer, offset: v.offset, dtype: v.dtype, dims: dims, strides: strides))

proc binary*(op: BinaryOp, a, b, y: View): Result[void, ComputeError] {.raises: [].} =
  ## y = a op b, with `a` and `b` broadcast to `y`'s dims.
  ? checkInside(a, "binary")
  ? checkInside(b, "binary")
  ? checkInside(y, "binary")
  let dev = ? sameDevice("binary", a, b, y)
  if a.dtype != y.dtype or b.dtype != y.dtype:
    return err(computeErr(cekDtype, "binary: " & $a.dtype & ", " & $b.dtype & " to " & $y.dtype))
  ? mathDtype(dev, "binary", y.dtype)
  let ab = ? broadcastTo(a, y.dims)
  let bb = ? broadcastTo(b, y.dims)
  need(dev, binary, "binary")
  dev.backend.binary(dev, op, ab, bb, y)

proc axisOutput(x, y: View, axis: int, what: string, emptyOk: bool): Result[void, ComputeError] =
  if axis < 0 or axis >= x.dims.len:
    return err(computeErr(cekShape, what & ": axis " & $axis & " of rank " & $x.dims.len))
  if x.dims[axis] == 0 and not emptyOk:
    return err(computeErr(cekShape, what & ": axis " & $axis & " is empty"))
  var want = x.dims
  want[axis] = 1
  if y.dims != want:
    return err(computeErr(cekShape, what & ": output dims " & $y.dims & ", want " & $want))
  ok()

proc reduce*(op: ReduceOp, x: View, axis: int, y: View): Result[void, ComputeError] {.raises: [].} =
  ## y = op over `axis` of x; `y` keeps the axis with length 1.
  ? checkInside(x, "reduce")
  ? checkInside(y, "reduce")
  let dev = ? sameDevice("reduce", x, y)
  if x.dtype != y.dtype:
    return err(computeErr(cekDtype, "reduce: " & $x.dtype & " to " & $y.dtype))
  ? mathDtype(dev, "reduce", x.dtype)
  # The sum of no elements is 0; a mean or a max of none has no value.
  ? axisOutput(x, y, axis, "reduce", emptyOk = op == roSum)
  need(dev, reduce, "reduce")
  dev.backend.reduce(dev, op, x, axis, y)

proc softmax*(x: View, axis: int, y: View): Result[void, ComputeError] {.raises: [].} =
  ? checkInside(x, "softmax")
  ? checkInside(y, "softmax")
  let dev = ? sameDevice("softmax", x, y)
  if x.dtype != y.dtype:
    return err(computeErr(cekDtype, "softmax: " & $x.dtype & " to " & $y.dtype))
  ? mathDtype(dev, "softmax", x.dtype)
  if x.dims != y.dims:
    return err(computeErr(cekShape, "softmax: dims " & $x.dims & " to " & $y.dims))
  if axis < 0 or axis >= x.dims.len or x.dims[axis] == 0:
    return err(computeErr(cekShape, "softmax: axis " & $axis & " of dims " & $x.dims))
  need(dev, softmax, "softmax")
  dev.backend.softmax(dev, x, axis, y)

proc gemvQ4K*(weights, x, y: Buffer, rows, cols: int, silu = false
             ): Result[void, ComputeError] {.raises: [].} =
  ## Contiguous row-major GGML Q4_K (144 bytes per 256 weights) times
  ## one float32 vector. Optionally apply SiLU before storing the float32
  ## result. The caller owns all buffers. No implicit device transfers.
  if weights.isNil or x.isNil or y.isNil or weights.device.isNil or
      weights.device != x.device or weights.device != y.device:
    return err(computeErr(cekDevice, "gemvQ4K requires buffers on one device"))
  let dev = weights.device
  let blocks = cols div 256
  if rows <= 0 or cols <= 0 or cols mod 256 != 0 or
      cols > high(int32) div 4 or rows > high(int32) div 144 div blocks or
      weights.byteLen != rows * blocks * 144 or x.byteLen != cols * 4 or
      y.byteLen != rows * 4 or y == x or y == weights:
    return err(computeErr(cekShape, "invalid Q4_K projection layout"))
  need(dev, gemvQ4K, "gemvQ4K")
  dev.backend.gemvQ4K(dev, weights, x, y, rows, blocks, silu)

proc gemm*(a, b, c: View, transA = false, transB = false, accumulate = false
          ): Result[void, ComputeError] {.raises: [].} =
  ## c (+)= op(a) @ op(b) over the last two dims; a leading batch dim (rank 3)
  ## is taken when all three have it, and a batch stride of 0 repeats an
  ## operand. `c` is float32 or float64; `a` and `b` are `c`'s dtype, or
  ## float16 / bfloat16 (frozen weights).
  ? checkInside(a, "gemm")
  ? checkInside(b, "gemm")
  ? checkInside(c, "gemm")
  let dev = ? sameDevice("gemm", a, b, c)
  ? mathDtype(dev, "gemm", c.dtype)
  for (name, v) in [("a", a), ("b", b)]:
    if v.dtype != c.dtype and v.dtype notin {dtFloat16, dtBFloat16}:
      return err(computeErr(cekDtype, "gemm: " & name & " is " & $v.dtype & " under a " &
        $c.dtype & " output"))
  let r = c.dims.len
  if r notin 2 .. 3 or a.dims.len != r or b.dims.len != r:
    return err(computeErr(cekShape, "gemm: ranks " & $a.dims.len & ", " & $b.dims.len & ", " &
      $r & " (want all 2 or all 3)"))
  if r == 3 and (a.dims[0] != c.dims[0] or b.dims[0] != c.dims[0]):
    return err(computeErr(cekShape, "gemm: batch " & $a.dims[0] & ", " & $b.dims[0] & ", " &
      $c.dims[0]))
  let (am, ak) = if transA: (a.dims[r - 1], a.dims[r - 2]) else: (a.dims[r - 2], a.dims[r - 1])
  let (bk, bn) = if transB: (b.dims[r - 1], b.dims[r - 2]) else: (b.dims[r - 2], b.dims[r - 1])
  if ak != bk or am != c.dims[r - 2] or bn != c.dims[r - 1]:
    return err(computeErr(cekShape, "gemm: " & $a.dims & (if transA: "ᵀ" else: "") & " @ " &
      $b.dims & (if transB: "ᵀ" else: "") & " into " & $c.dims))
  if c.strides[r - 1] != 1 and c.dims[r - 1] > 1:
    return err(computeErr(cekShape, "gemm: the output's rows must be contiguous, strides " &
      $c.strides))
  need(dev, gemm, "gemm")
  dev.backend.gemm(dev, a, b, c, transA, transB, accumulate)

# --- fused transformer operations (contiguous views) ----------------------

proc fusedOperands(what: string, views: openArray[View]): Result[Device, ComputeError] =
  ## Every operand inside its buffer, contiguous, on one device, of one
  ## float dtype the device takes.
  for v in views:
    ? checkInside(v, what)
    if not v.isContiguous:
      return err(computeErr(cekShape, what & ": needs contiguous views, got strides " & $v.strides))
    if v.dtype != views[0].dtype:
      return err(computeErr(cekDtype, what & ": " & $v.dtype & " against " & $views[0].dtype))
  let dev = ? sameDevice(what, views)
  ? mathDtype(dev, what, views[0].dtype)
  ok(dev)

proc snakeBeta*(x, alpha, invBeta, y: View, bias = none(View)): Result[void, ComputeError] {.raises: [].} =
  ## FP32 [channels, time]. Per-channel coefficients are already transformed.
  ## z = x + bias; y = z + sin(alpha*z)^2 * invBeta.
  var views = @[x, alpha, invBeta, y]
  if bias.isSome: views.add bias.get
  for i, v in views:
    if v.buffer.isNil or v.device.isNil:
      return err(computeErr(cekDevice, "snakeBeta: missing buffer"))
    if v.dtype != dtFloat32:
      return err(computeErr(cekDtype, "snakeBeta: expected float32"))
    if v.offset < 0 or v.offset mod 4 != 0 or v.buffer.byteLen > high(int32) or
        v.offset > v.buffer.byteLen or (i != 3 and v.buffer == y.buffer):
      return err(computeErr(cekShape, "snakeBeta: invalid extent, alignment or output alias"))
  if x.dims.len != 2 or x.dims[0] < 1 or x.dims[1] < 1 or
      x.dims[0] > (high(int32) div 4) div x.dims[1] or y.dims != x.dims or
      alpha.dims != @[x.dims[0]] or invBeta.dims != alpha.dims or
      (bias.isSome and bias.get.dims != alpha.dims):
    return err(computeErr(cekShape, "snakeBeta: incompatible dimensions"))
  let dev = ? fusedOperands("snakeBeta", views)
  need(dev, snakeBeta, "snakeBeta")
  let b = bias.get(alpha)
  template off(v: View): int32 = int32(v.offset div 4)
  let p = SnakeParams(t: int32(x.dims[1]), xo: off(x), ao: off(alpha), io: off(invBeta),
                      yo: off(y), bo: off(b), useBias: int32(bias.isSome))
  dev.backend.snakeBeta(dev, x.buffer, alpha.buffer, invBeta.buffer, y.buffer, b.buffer, x.dims[0], p)

proc denseConv(x, w, y: View, dilation, left, stride: int, bias, residual: Option[View]
               ): Result[void, ComputeError] {.raises: [].} =
  var views = @[x, w, y]
  if bias.isSome: views.add bias.get
  if residual.isSome: views.add residual.get
  for i, v in views:
    if v.dtype != dtFloat32 and not (i == 1 and v.dtype == dtFloat16):
      return err(computeErr(cekDtype, "conv1d: need FP32 with FP32 or FP16 weights"))
    if v.buffer.isNil or v.device.isNil:
      return err(computeErr(cekDevice, "conv1d: missing buffer or device"))
    if v.offset < 0 or v.offset mod dtypeSize(v.dtype) != 0 or
        v.buffer.byteLen > high(int32) or v.offset > v.buffer.byteLen:
      return err(computeErr(cekShape, "conv1d: invalid buffer extent or alignment"))
    var count = 1
    for dim in v.dims:
      if dim <= 0 or dim > high(int32) div count:
        return err(computeErr(cekShape, "conv1d: invalid dimension"))
      count *= dim
    if v.strides.len != v.dims.len or not v.isContiguous or
        count > (v.buffer.byteLen - v.offset) div dtypeSize(v.dtype) or
        (i != 2 and v.buffer == y.buffer):
      return err(computeErr(cekShape, "conv1d: need contiguous inputs and separate output"))
  let dev = ? sameDevice("conv1d", views)
  if x.dims.len != 2 or w.dims.len != 3 or y.dims.len != 2 or
      w.dims[1] != x.dims[0] or w.dims[0] != y.dims[0] or
      (bias.isSome and bias.get.dims != @[w.dims[0]]) or
      (residual.isSome and residual.get.dims != y.dims):
    return err(computeErr(cekShape, "conv1d: incompatible channels or rank"))
  let t = x.dims[1]
  let k = w.dims[2]
  if dilation < 1 or dilation > high(int32) div k or left < 0 or
      left > (k-1)*dilation or stride < 0 or stride > (high(int32)-k) div t:
    return err(computeErr(cekShape, "conv1d: invalid dilation, padding or stride"))
  let n = if stride == 0: t - ((k-1)*dilation-left) else: (t-1)*stride+k
  if n != y.dims[1]:
    return err(computeErr(cekShape, "conv1d: incorrect output length"))
  template off(v: View): int32 = int32(v.offset div dtypeSize(v.dtype))
  let b = bias.get(x)
  let r = residual.get(x)
  let flags = ord(w.dtype == dtFloat16) + 2*ord(bias.isSome) + 4*ord(residual.isSome)
  let p = Conv1dParams(t: int32(t), n: int32(n), ic: int32(x.dims[0]), oc: int32(y.dims[0]),
      k: int32(k), dilation: int32(dilation), left: int32(left), stride: int32(stride),
      flags: int32(flags), xo: off(x), wo: off(w), yo: off(y), bo: off(b), ro: off(r))
  need(dev, conv1d, "conv1d")
  dev.backend.conv1d(dev, x.buffer, w.buffer, y.buffer, b.buffer, r.buffer, p)

proc conv1d*(x, w, y: View, dilation = 1, leftPad = 0,
             bias = none(View), residual = none(View)): Result[void, ComputeError] {.raises: [].} =
  ## Dense cross-correlation [IC,T] * [OC,IC,K] -> [OC,T+leftPad-(K-1)*dilation].
  ## For causal zero padding use (K-1)*dilation. For a streaming chunk, prefix
  ## that many history samples to each channel and leave leftPad at zero.
  denseConv(x, w, y, dilation, leftPad, 0, bias, residual)

proc transposedConv1d*(x, w, y: View, stride: int, bias = none(View),
                       residual = none(View)): Result[void, ComputeError] {.raises: [].} =
  ## Full overlap-add [IC,T] * [OC,IC,K] -> [OC,(T-1)*stride+K].
  if stride <= 0: return err(computeErr(cekShape, "transposedConv1d: need positive stride"))
  denseConv(x, w, y, 1, 0, stride, bias, residual)

proc rmsNorm*(x, y: View, eps: float64, weight = none(View)): Result[void, ComputeError] {.raises: [].} =
  ## y = x / sqrt(mean(x^2) + eps) along the last axis, times `weight` (a
  ## vector of the last axis' length) when given. The mean is taken in the
  ## operands' dtype, `eps` rounded to it (CT-1, CT-2).
  var views = @[x, y]
  if weight.isSome: views.add weight.get
  let dev = ? fusedOperands("rmsNorm", views)
  if x.dims.len < 1 or x.dims[^1] == 0:
    return err(computeErr(cekShape, "rmsNorm: needs a non-empty last axis, got " & $x.dims))
  if y.dims != x.dims:
    return err(computeErr(cekShape, "rmsNorm: dims " & $x.dims & " to " & $y.dims))
  if weight.isSome and weight.get.dims != @[x.dims[^1]]:
    return err(computeErr(cekShape, "rmsNorm: weight " & $weight.get.dims & " for rows of " & $x.dims[^1]))
  need(dev, rmsNorm, "rmsNorm")
  dev.backend.rmsNorm(dev, x, y, weight, eps)

proc rmsNormBackward*(x, g: View, eps: float64, weight = none(View),
                      dx = none(View), dw = none(View)): Result[void, ComputeError] {.raises: [].} =
  ## The gradients of `rmsNorm` for the incoming `g`: into `dx` (x's dims)
  ## and `dw` (the weight's dims), each only when given.
  var views = @[x, g]
  for o in [weight, dx, dw]:
    if o.isSome: views.add o.get
  let dev = ? fusedOperands("rmsNormBackward", views)
  if x.dims.len < 1 or x.dims[^1] == 0:
    return err(computeErr(cekShape, "rmsNormBackward: needs a non-empty last axis, got " & $x.dims))
  if g.dims != x.dims or (dx.isSome and dx.get.dims != x.dims):
    return err(computeErr(cekShape, "rmsNormBackward: g / dx do not have dims " & $x.dims))
  for o in [weight, dw]:
    if o.isSome and o.get.dims != @[x.dims[^1]]:
      return err(computeErr(cekShape, "rmsNormBackward: weight / dw " & $o.get.dims &
        " for rows of " & $x.dims[^1]))
  if dw.isSome and weight.isNone:
    return err(computeErr(cekShape, "rmsNormBackward: dw asked for without a weight"))
  need(dev, rmsNormBackward, "rmsNormBackward")
  dev.backend.rmsNormBackward(dev, x, g, weight, eps, dx, dw)

proc l2Normalize*(x, y: View, eps: float64): Result[void, ComputeError] {.raises: [].} =
  ## y = x / max(|x|, eps) along the last axis, so a zero row stays zero. The norm is
  ## taken in the operands' dtype (CT-1).
  let dev = ? fusedOperands("l2Normalize", [x, y])
  if x.dims.len < 1 or x.dims[^1] == 0 or y.dims != x.dims or not (eps > 0.0):
    return err(computeErr(cekShape, "l2Normalize: dims " & $x.dims & " to " & $y.dims & ", eps " & $eps))
  need(dev, l2Normalize, "l2Normalize")
  dev.backend.l2Normalize(dev, x, y, eps)

proc l2NormalizeBackward*(x, g, dx: View, eps: float64): Result[void, ComputeError] {.raises: [].} =
  ## The gradient of `l2Normalize` at `x` for the incoming `g`, into `dx`.
  let dev = ? fusedOperands("l2NormalizeBackward", [x, g, dx])
  if x.dims.len < 1 or x.dims[^1] == 0 or g.dims != x.dims or dx.dims != x.dims or not (eps > 0.0):
    return err(computeErr(cekShape, "l2NormalizeBackward: dims " & $x.dims & ", eps " & $eps))
  need(dev, l2NormalizeBackward, "l2NormalizeBackward")
  dev.backend.l2NormalizeBackward(dev, x, g, dx, eps)

proc rope*(x, cosT, sinT, y: View, inverse = false, adjacent = false): Result[void, ComputeError] {.raises: [].} =
  ## Rotary position embedding: x is (..., positions, d) with d even, the tables
  ## (positions, d/2); pair i turns by the angle of table entry i. The pairs are
  ## (x_i, x_{i+d/2}) (half-split, NeoX; ggml's NEOX mode), or with `adjacent`
  ## (x_{2i}, x_{2i+1}) (ggml's NORM mode, the llama layout). `inverse` rotates
  ## the other way (the gradient).
  let dev = ? fusedOperands("rope", [x, cosT, sinT, y])
  if x.dims.len < 2 or x.dims[^1] == 0 or x.dims[^1] mod 2 != 0:
    return err(computeErr(cekShape, "rope: needs (..., positions, d) with d even, got " & $x.dims))
  if y.dims != x.dims:
    return err(computeErr(cekShape, "rope: dims " & $x.dims & " to " & $y.dims))
  let table = @[x.dims[^2], x.dims[^1] div 2]
  if cosT.dims != table or sinT.dims != table:
    return err(computeErr(cekShape, "rope: tables must be " & $table & ", got " & $cosT.dims &
      " and " & $sinT.dims))
  need(dev, rope, "rope")
  dev.backend.rope(dev, x, cosT, sinT, y, inverse, adjacent)

proc causalMask*(x, y: View, queryLength: int, offset = 0, fill: float64,
                 zeroMasked = false, window = 0): Result[void, ComputeError] {.raises: [].} =
  ## Scores (..., rows, cols) with the entries after each row's query position
  ## replaced by `fill` (by 0 with `zeroMasked`, the gradient). Row r holds
  ## query position (r mod queryLength) + offset. A `window` > 0 also masks
  ## the keys at or before q - window: the query sees `window` keys, itself
  ## included (the sliding-window attention of Gemma 4 and LFM3).
  let dev = ? fusedOperands("causalMask", [x, y])
  if x.dims.len < 2:
    return err(computeErr(cekShape, "causalMask: needs (..., rows, cols), got " & $x.dims))
  if y.dims != x.dims:
    return err(computeErr(cekShape, "causalMask: dims " & $x.dims & " to " & $y.dims))
  if queryLength <= 0 or x.dims[^2] mod queryLength != 0 or offset < 0 or window < 0:
    return err(computeErr(cekShape, "causalMask: rows " & $x.dims[^2] & " is not a multiple of queryLength " &
      $queryLength & " (offset " & $offset & ")"))
  need(dev, causalMask, "causalMask")
  dev.backend.causalMask(dev, x, y, queryLength, offset, window, fill, zeroMasked)

proc convOperands(what: string, x, w: View, more: openArray[View]): Result[Device, ComputeError] =
  let dev = ? fusedOperands(what, @[x, w] & @more)
  if x.dims.len != 2 or w.dims.len != 2 or x.dims[0] == 0 or x.dims[1] == 0 or w.dims[1] == 0 or
      w.dims[0] != x.dims[1]:
    return err(computeErr(cekShape, what & ": needs x (T, C) and w (C, K), got " & $x.dims & " and " & $w.dims))
  ok(dev)

proc causalConv1d*(x, w, y: View): Result[void, ComputeError] {.raises: [].} =
  ## The causal depthwise convolution: x (T, C), w (C, K),
  ## y[t, c] = sum_j w[c, j] x[t - (K-1) + j, c], with no history before position 0.
  let dev = ? convOperands("causalConv1d", x, w, [y])
  if y.dims != x.dims:
    return err(computeErr(cekShape, "causalConv1d: output " & $y.dims & " for " & $x.dims))
  need(dev, causalConv1d, "causalConv1d")
  dev.backend.causalConv1d(dev, x, w, y)

proc causalConv1dBackward*(g, x, w: View, dx = none(View), dw = none(View)): Result[void, ComputeError] {.raises: [].} =
  ## The gradients of `causalConv1d` for the incoming `g`: into `dx` (x's dims) and `dw`
  ## (w's dims), each only when given; they are overwritten.
  var outs: seq[View]
  for o in [dx, dw]:
    if o.isSome: outs.add o.get
  let dev = ? convOperands("causalConv1dBackward", x, w, @[g] & outs)
  if g.dims != x.dims or (dx.isSome and dx.get.dims != x.dims) or (dw.isSome and dw.get.dims != w.dims):
    return err(computeErr(cekShape, "causalConv1dBackward: g, dx or dw has other dims"))
  need(dev, causalConv1dBackward, "causalConv1dBackward")
  dev.backend.causalConv1dBackward(dev, g, x, w, dx, dw)

# --- rows by number (contiguous views) --------------------------------------

proc rowOperands(what: string, rowsOf, ids, perId: View): Result[Device, ComputeError] =
  ## `rowsOf` (V, ...) and `perId` (n, ...) with the same trailing dims, `ids` (n) int32.
  for v in [rowsOf, ids, perId]:
    ? checkInside(v, what)
    if not v.isContiguous:
      return err(computeErr(cekShape, what & ": needs contiguous views, got strides " & $v.strides))
  let dev = ? sameDevice(what, rowsOf, ids, perId)
  if ids.dtype != dtInt32 or ids.dims.len != 1:
    return err(computeErr(cekDtype, what & ": ids are a vector of int32, got " & $ids.dtype & " " & $ids.dims))
  if rowsOf.dims.len < 1 or perId.dims.len != rowsOf.dims.len or perId.dims[0] != ids.dims[0] or
      perId.dims[1 .. ^1] != rowsOf.dims[1 .. ^1]:
    return err(computeErr(cekShape, what & ": rows " & $rowsOf.dims & " and " & $perId.dims & " for " &
      $ids.dims[0] & " ids"))
  ok(dev)

type
  RowIds* = object
    ## Row numbers on a device, checked on the host when they were made: none is negative and
    ## all are below `limit`. The row operations compare `limit` with the table instead of
    ## reading the ids back, which on a GPU would wait for the queue.
    view*: View       ## (n) int32
    limit*: int       ## the largest id + 1 (0 for no ids)

proc rowIds*(dev: Device, ids: openArray[int]): Result[RowIds, ComputeError] {.raises: [].} =
  ## `ids` as int32 on `dev`, refused with `cekShape` if one is negative or does not fit int32.
  var limit = 0
  var bytes = newSeq[byte](ids.len * 4)
  for i, id in ids:
    if id < 0 or id > int(high(int32)):
      return err(computeErr(cekShape, "rowIds: id " & $id & " is not a row number"))
    limit = max(limit, id + 1)
    let v = int32(id)
    copyMem(addr bytes[i * 4], unsafeAddr v, 4)
  let view = ? newView(dev, dtInt32, [ids.len])
  if bytes.len > 0:
    ? writeBytes(view.buffer, 0, bytes)
  ok(RowIds(view: view, limit: limit))

proc fitsRows(what: string, ids: RowIds, count: int): Result[void, ComputeError] =
  if ids.limit > count:
    return err(computeErr(cekShape, what & ": id " & $(ids.limit - 1) & " is outside " & $count & " rows"))
  ok()

proc gatherRows*(table: View, ids: RowIds, dst: View): Result[void, ComputeError] {.raises: [].} =
  ## dst[i] = table[ids[i]] along the first axis, converting the dtype as `copy` does.
  let dev = ? rowOperands("gatherRows", table, ids.view, dst)
  ? fitsRows("gatherRows", ids, table.dims[0])
  need(dev, gatherRows, "gatherRows")
  dev.backend.gatherRows(dev, table, ids.view, dst)

proc scatterAddRows*(src: View, ids: RowIds, dst: View): Result[void, ComputeError] {.raises: [].} =
  ## dst[ids[i]] += src[i] along the first axis, for i in order: a row named twice
  ## receives both. One float dtype the device takes.
  let dev = ? rowOperands("scatterAddRows", dst, ids.view, src)
  if src.dtype != dst.dtype:
    return err(computeErr(cekDtype, "scatterAddRows: " & $src.dtype & " into " & $dst.dtype))
  ? mathDtype(dev, "scatterAddRows", dst.dtype)
  ? fitsRows("scatterAddRows", ids, dst.dims[0])
  need(dev, scatterAddRows, "scatterAddRows")
  dev.backend.scatterAddRows(dev, src, ids.view, dst)

# --- the chunked cross-entropy (contiguous views) --------------------------

proc lossOperands(what: string, scores, targets, probs: View, rowState: openArray[View]
                 ): Result[Device, ComputeError] =
  ## `scores` (n, count) of a float dtype; `targets` (n, k) int32; `probs` (n, k)
  ## and each of `rowState` (n, ...) of one float dtype the device takes,
  ## which may differ from the scores' (the CPU keeps the state in float64).
  for v in @[scores, targets, probs] & @rowState:
    ? checkInside(v, what)
    if not v.isContiguous:
      return err(computeErr(cekShape, what & ": needs contiguous views, got strides " & $v.strides))
  let dev = ? sameDevice(what, @[scores, targets, probs] & @rowState)
  ? mathDtype(dev, what, scores.dtype)
  ? mathDtype(dev, what, probs.dtype)
  if targets.dtype != dtInt32:
    return err(computeErr(cekDtype, what & ": targets are int32, got " & $targets.dtype))
  for v in rowState:
    if v.dtype != probs.dtype:
      return err(computeErr(cekDtype, what & ": " & $v.dtype & " against probabilities of " & $probs.dtype))
  if scores.dims.len != 2 or targets.dims.len != 2 or probs.dims != targets.dims or
      targets.dims[0] != scores.dims[0] or targets.dims[1] < 1:
    return err(computeErr(cekShape, what & ": scores " & $scores.dims & ", targets " & $targets.dims &
      ", probabilities " & $probs.dims))
  ok(dev)

proc crossEntropyChunk*(scores, targets, probs, state: View, first: int, softcap = 0.0
                       ): Result[void, ComputeError] {.raises: [].} =
  ## Folds the scores of words `first ..< first + count` (`scores` is (n, count))
  ## into each row's running state (n, 3): the max of the scores so far, the
  ## sum of exp(score - max), and the sum over the row's targets t that fall
  ## in this chunk of probs * score[t]. A row's target is its word id; one
  ## outside the chunk (a negative one included) adds nothing. With `softcap`
  ## > 0 each score is first capped to softcap * tanh(score / softcap). The
  ## state starts as (-inf, 0, 0); the row's log-sum-exp is then
  ## max + ln(sum), and its loss that minus the target term.
  let dev = ? lossOperands("crossEntropyChunk", scores, targets, probs, [state])
  if state.dims != @[scores.dims[0], 3]:
    return err(computeErr(cekShape, "crossEntropyChunk: state " & $state.dims & " for " & $scores.dims[0] & " rows"))
  if first < 0 or not (softcap >= 0.0):
    return err(computeErr(cekShape, "crossEntropyChunk: first " & $first & ", softcap " & $softcap))
  need(dev, crossEntropyChunk, "crossEntropyChunk")
  dev.backend.crossEntropyChunk(dev, scores, targets, probs, state, first, softcap)

proc crossEntropyChunkBackward*(scores, targets, probs, lse, dScores: View, first: int,
                                gradScale: float64, softcap = 0.0): Result[void, ComputeError] {.raises: [].} =
  ## The gradient of the mean loss with respect to one chunk's (raw) scores,
  ## times `gradScale`: softmax(score) - the row's target probabilities (with
  ## the cap's derivative when `softcap` > 0), given each row's log-sum-exp
  ## `lse` (n). A row whose first target is negative gets 0. `dScores` has the
  ## scores' dims and dtype and may be `scores` itself.
  let dev = ? lossOperands("crossEntropyChunkBackward", scores, targets, probs, [lse])
  ? checkInside(dScores, "crossEntropyChunkBackward")
  if dScores.device != dev:
    return err(computeErr(cekDevice, "crossEntropyChunkBackward: the output is on another device"))
  if lse.dims != @[scores.dims[0]] or dScores.dims != scores.dims or dScores.dtype != scores.dtype or
      not dScores.isContiguous:
    return err(computeErr(cekShape, "crossEntropyChunkBackward: lse " & $lse.dims & ", output " & $dScores.dims))
  if first < 0 or not (softcap >= 0.0):
    return err(computeErr(cekShape, "crossEntropyChunkBackward: first " & $first & ", softcap " & $softcap))
  need(dev, crossEntropyChunkBackward, "crossEntropyChunkBackward")
  dev.backend.crossEntropyChunkBackward(dev, scores, targets, probs, lse, dScores, first, gradScale, softcap)

# --- the gated delta rule (contiguous views) --------------------------------

proc deltaOperands(what: string, k, v, g, beta: View, more: openArray[Option[View]]
                  ): Result[tuple[dev: Device, t, h, dk, dv: int], ComputeError] =
  ## k (T, H, Dk), v (T, H, Dv), g (T, H, 1) or (T, H, Dk), beta (T, H), and the
  ## optional views of `more`, all contiguous, of one float dtype the device takes.
  var views = @[k, v, g, beta]
  for o in more:
    if o.isSome: views.add o.get
  let dev = ? fusedOperands(what, views)
  if k.dims.len != 3 or v.dims.len != 3 or g.dims.len != 3 or beta.dims.len != 2:
    return err(computeErr(cekShape, what & ": needs k, v, g of rank 3 and beta of rank 2, got " &
      $k.dims & ", " & $v.dims & ", " & $g.dims & ", " & $beta.dims))
  let (t, h, dk, dv) = (k.dims[0], k.dims[1], k.dims[2], v.dims[2])
  if t == 0 or h == 0 or dk == 0 or dv == 0 or v.dims[0] != t or v.dims[1] != h or
      g.dims[0] != t or g.dims[1] != h or (g.dims[2] != 1 and g.dims[2] != dk) or beta.dims != @[t, h]:
    return err(computeErr(cekShape, what & ": k " & $k.dims & ", v " & $v.dims & ", g " & $g.dims &
      ", beta " & $beta.dims & " do not fit"))
  ok((dev, t, h, dk, dv))

proc checkpointDims*(t, h, dk, dv: int): seq[int] {.raises: [].} =
  ## The dims of `gatedDeltaRule`'s checkpoints: the state of each head at the start
  ## of every `deltaCheckpointEvery` tokens.
  @[h, (t + deltaCheckpointEvery - 1) div deltaCheckpointEvery, dk, dv]

proc gatedDeltaRule*(k, v, g, beta: View, q = none(View), o = none(View), checkpoints = none(View),
                     finalState = none(View)): Result[void, ComputeError] {.raises: [].} =
  ## The gated delta rule over one sequence from a zero state, per head:
  ##   S' = diag(exp(g_t)) S;  d = beta_t (v_t - S'^T k_t);  S = S' + k_t d^T;  o_t = S^T q_t.
  ## q, k (T, H, Dk); v, o (T, H, Dv); g (T, H, 1) or (T, H, Dk), the log of the decay; beta
  ## (T, H). `o` (with `q`) receives the read-out, `checkpoints` (`checkpointDims`) the states
  ## the backward pass starts from, `finalState` (H, Dk, Dv) the state after the last token.
  let (dev, t, h, dk, dv) = ? deltaOperands("gatedDeltaRule", k, v, g, beta, [q, o, checkpoints, finalState])
  if q.isSome != o.isSome or (q.isSome and (q.get.dims != k.dims or o.get.dims != v.dims)):
    return err(computeErr(cekShape, "gatedDeltaRule: q and o come together, with k's and v's dims"))
  if checkpoints.isSome and checkpoints.get.dims != checkpointDims(t, h, dk, dv):
    return err(computeErr(cekShape, "gatedDeltaRule: checkpoints " & $checkpoints.get.dims & ", want " &
      $checkpointDims(t, h, dk, dv)))
  if finalState.isSome and finalState.get.dims != @[h, dk, dv]:
    return err(computeErr(cekShape, "gatedDeltaRule: final state " & $finalState.get.dims))
  need(dev, gatedDeltaRule, "gatedDeltaRule")
  dev.backend.gatedDeltaRule(dev, q, k, v, g, beta, o, checkpoints, finalState)

proc gatedDeltaRuleBackward*(k, v, g, beta, checkpoints: View, dk, dv, dg, dbeta: View,
                             q = none(View), dOut = none(View), dq = none(View),
                             dFinal = none(View)): Result[void, ComputeError] {.raises: [].} =
  ## The gradients of `gatedDeltaRule` from its checkpoints: of the read-out `dOut` (with `q`,
  ## giving `dq`) and of the final state `dFinal`, at least one of them. dk, dv, dg, dbeta have
  ## the dims of k, v, g, beta and are overwritten.
  let (dev, t, h, dkw, dvw) = ? deltaOperands("gatedDeltaRuleBackward", k, v, g, beta,
                                               [some(checkpoints), some(dk), some(dv), some(dg), some(dbeta),
                                                q, dOut, dq, dFinal])
  if q.isSome != dOut.isSome or q.isSome != dq.isSome or
      (q.isSome and (q.get.dims != k.dims or dOut.get.dims != v.dims or dq.get.dims != k.dims)):
    return err(computeErr(cekShape, "gatedDeltaRuleBackward: q, dOut and dq come together"))
  if dOut.isNone and dFinal.isNone:
    return err(computeErr(cekShape, "gatedDeltaRuleBackward: needs dOut or dFinal"))
  if checkpoints.dims != checkpointDims(t, h, dkw, dvw) or (dFinal.isSome and dFinal.get.dims != @[h, dkw, dvw]) or
      dk.dims != k.dims or dv.dims != v.dims or dg.dims != g.dims or dbeta.dims != beta.dims:
    return err(computeErr(cekShape, "gatedDeltaRuleBackward: checkpoints, dFinal or a gradient has other dims"))
  need(dev, gatedDeltaRuleBackward, "gatedDeltaRuleBackward")
  dev.backend.gatedDeltaRuleBackward(dev, dOut, q, k, v, g, beta, checkpoints, dFinal, dq, dk, dv, dg, dbeta)

# --- the Mamba-2 scan (contiguous views) ------------------------------------

proc ssmCheckpointDims*(t, h, p, n: int): seq[int] {.raises: [].} =
  ## The dims of `ssmScan`'s checkpoints: each head's state at the start of every
  ## `ssmCheckpointEvery` tokens.
  @[h, (t + ssmCheckpointEvery - 1) div ssmCheckpointEvery, p, n]

proc ssmOperands(what: string, x, dt, a, b, c: View, more: openArray[View]
                ): Result[tuple[dev: Device, t, h, p, n: int], ComputeError] =
  let dev = ? fusedOperands(what, @[x, dt, a, b, c] & @more)
  if x.dims.len != 3 or dt.dims.len != 2 or a.dims.len != 1 or b.dims.len != 3 or c.dims.len != 3:
    return err(computeErr(cekShape, what & ": needs x (T, H, P), dt (T, H), a (H), b and c (T, G, N), got " &
      $x.dims & ", " & $dt.dims & ", " & $a.dims & ", " & $b.dims & ", " & $c.dims))
  let (t, h, p, g, n) = (x.dims[0], x.dims[1], x.dims[2], b.dims[1], b.dims[2])
  if t == 0 or h == 0 or p == 0 or g == 0 or n == 0 or dt.dims != @[t, h] or a.dims != @[h] or
      b.dims != c.dims or b.dims[0] != t or h mod g != 0:
    return err(computeErr(cekShape, what & ": x " & $x.dims & ", dt " & $dt.dims & ", a " & $a.dims & ", b " &
      $b.dims & " and c " & $c.dims & " do not fit together (H must be a multiple of G)"))
  ok((dev, t, h, p, n))

proc checkpointView(what: string, dev: Device, ck: View, want: seq[int]): Result[void, ComputeError] =
  ## Checkpoints: contiguous, `want` dims, a float dtype the device takes (it may differ from
  ## the operands': the CPU keeps them in float64).
  ? checkInside(ck, what)
  if ck.device != dev:
    return err(computeErr(cekDevice, what & ": checkpoints on another device"))
  if not ck.isContiguous or ck.dims != want:
    return err(computeErr(cekShape, what & ": checkpoints " & $ck.dims & ", want " & $want))
  if ck.dtype notin {dtFloat32, dtFloat64}:
    return err(computeErr(cekDtype, what & ": checkpoints of " & $ck.dtype))
  mathDtype(dev, what, ck.dtype)

proc ssmScan*(x, dt, a, b, c, y: View, checkpoints = none(View)): Result[void, ComputeError] {.raises: [].} =
  ## The Mamba-2 scan over one sequence from a zero state. For head h of group
  ## g = h div (H div G), with dt already positive:
  ##   S_t = exp(dt_t A_h) S_{t-1} + (dt_t x_t) B_t^T  (S: (P, N)),  y_t = S_t C_t.
  ## x, y (T, H, P); dt (T, H); a (H); b, c (T, G, N). `checkpoints` (`ssmCheckpointDims`)
  ## receives the states the backward pass starts from.
  let (dev, t, h, p, n) = ? ssmOperands("ssmScan", x, dt, a, b, c, [y])
  if y.dims != x.dims:
    return err(computeErr(cekShape, "ssmScan: output " & $y.dims & " for " & $x.dims))
  if checkpoints.isSome: ? checkpointView("ssmScan", dev, checkpoints.get, ssmCheckpointDims(t, h, p, n))
  need(dev, ssmScan, "ssmScan")
  dev.backend.ssmScan(dev, x, dt, a, b, c, y, checkpoints)

proc ssmScanBackward*(gy, x, dt, a, b, c, checkpoints: View, dx = none(View), ddt = none(View),
                      da = none(View), db = none(View), dc = none(View)): Result[void, ComputeError] {.raises: [].} =
  ## The gradients of `ssmScan` for the incoming `gy`, each into its view when given
  ## (overwritten), from the forward pass's checkpoints.
  var outs: seq[View]
  for o in [dx, ddt, da, db, dc]:
    if o.isSome: outs.add o.get
  let (dev, t, h, p, n) = ? ssmOperands("ssmScanBackward", x, dt, a, b, c, @[gy] & outs)
  ? checkpointView("ssmScanBackward", dev, checkpoints, ssmCheckpointDims(t, h, p, n))
  if gy.dims != x.dims or (dx.isSome and dx.get.dims != x.dims) or (ddt.isSome and ddt.get.dims != dt.dims) or
      (da.isSome and da.get.dims != a.dims) or (db.isSome and db.get.dims != b.dims) or
      (dc.isSome and dc.get.dims != c.dims):
    return err(computeErr(cekShape, "ssmScanBackward: gy or a gradient has other dims"))
  need(dev, ssmScanBackward, "ssmScanBackward")
  dev.backend.ssmScanBackward(dev, gy, x, dt, a, b, c, checkpoints, dx, ddt, da, db, dc)

# --- the moving average and AdamW (contiguous views) ------------------------

proc emaScan*(x, p, y: View): Result[void, ComputeError] {.raises: [].} =
  ## y_t = p_t x_t + (1 - p_t) y_{t-1} down the rows of x (T, D), from y_{-1} = 0, with one
  ## weight p_t (T) per row: the smoothing of H-Net's dechunking (Eq.5).
  let dev = ? fusedOperands("emaScan", [x, p, y])
  if x.dims.len != 2 or p.dims != @[x.dims[0]] or y.dims != x.dims:
    return err(computeErr(cekShape, "emaScan: x " & $x.dims & ", p " & $p.dims & ", y " & $y.dims))
  need(dev, emaScan, "emaScan")
  dev.backend.emaScan(dev, x, p, y)

proc emaScanBackward*(gy, x, p, y, dx, dp: View): Result[void, ComputeError] {.raises: [].} =
  ## The gradients of `emaScan` (whose output was `y`) for the incoming `gy`, into `dx` (T, D)
  ## and `dp` (T); both are overwritten.
  let dev = ? fusedOperands("emaScanBackward", [gy, x, p, y, dx, dp])
  if x.dims.len != 2 or p.dims != @[x.dims[0]] or y.dims != x.dims or gy.dims != x.dims or
      dx.dims != x.dims or dp.dims != p.dims:
    return err(computeErr(cekShape, "emaScanBackward: dims do not fit x " & $x.dims))
  need(dev, emaScanBackward, "emaScanBackward")
  dev.backend.emaScanBackward(dev, gy, x, p, y, dx, dp)

proc adamW*(values, m, v, grad: View, step: int, lr: float64, beta1 = 0.9, beta2 = 0.999,
            eps = 1e-8, weightDecay = 0.0): Result[void, ComputeError] {.raises: [].} =
  ## One step of AdamW on `values` in place, with its moments `m` and `v` (all four of one
  ## dims and dtype): the arithmetic of nim-lm-train's Adam, with decoupled weight decay.
  ## `step` counts from 1.
  let dev = ? fusedOperands("adamW", [values, m, v, grad])
  if m.dims != values.dims or v.dims != values.dims or grad.dims != values.dims:
    return err(computeErr(cekShape, "adamW: values " & $values.dims & ", moments and gradient differ"))
  if step < 1 or not (lr >= 0.0) or not (eps > 0.0) or not (weightDecay >= 0.0):
    return err(computeErr(cekShape, "adamW: step " & $step & ", lr " & $lr & ", eps " & $eps &
      ", weight decay " & $weightDecay))
  need(dev, adamW, "adamW")
  dev.backend.adamW(dev, values, m, v, grad, step, lr, beta1, beta2, eps, weightDecay)

# --- launching a kernel from its source -------------------

func elemDtype(k: LaunchScalar): DType =
  ## `lsOther` never gets here: `launchKernel` refuses it first.
  case k
  of lsBool: dtBool
  of lsInt32: dtInt32
  of lsUInt32: dtUInt32
  of lsFloat32, lsOther: dtFloat32

func scalarArgKind(k: LaunchScalar): KernelArgKind =
  case k
  of lsBool: kaBool
  of lsInt32: kaInt32
  of lsUInt32: kaUInt32
  of lsFloat32, lsOther: kaFloat32

proc launchKernel*(dev: Device, src: KernelSource, args: openArray[KernelArg], threads: int
                  ): Result[void, ComputeError] {.raises: [].} =
  ## Compiles `src` for `dev` (once per source) and runs its entry over `threads` threads of one
  ## dimension. `args` follow `src.params` without `kg_count`, which the device binds to
  ## `threads`: a view for each buffer, a scalar of the param's type for each scalar. A view is
  ## read and written at its own offset, linearly, so it must be contiguous; whether a buffer is
  ## written is not checked (`writable` only shapes the generated source). Nothing runs unless
  ## every check passes, and no threads is a launch that does nothing.
  if dev.isNil:
    return err(computeErr(cekDevice, "launchKernel: no device"))
  var buffers, scalars = 0
  for p in src.params:
    if p.kind != lpCount and p.elem == lsOther:
      return err(computeErr(cekUnsupported, "launchKernel: " & src.entry & " takes " & p.name &
        " of a type this package does not launch"))
    case p.kind
    of lpOther:
      return err(computeErr(cekUnsupported, "launchKernel: " & src.entry & " takes " & p.name &
        " (the record of dropped NaN, its word or a layout), which is not launched yet"))
    of lpBuffer: inc buffers
    of lpScalar: inc scalars
    of lpCount: discard
  if args.len != buffers + scalars:
    return err(computeErr(cekShape, "launchKernel: " & src.entry & " takes " & $(buffers + scalars) &
      " arguments, got " & $args.len))
  if threads < 0 or int64(threads) > int64(high(uint32)):
    return err(computeErr(cekShape, "launchKernel: " & $threads & " threads"))
  if src.metal.len > kernelSourceLimit or src.cuda.len > kernelSourceLimit:
    return err(computeErr(cekShape, "launchKernel: a source of " & $max(src.metal.len, src.cuda.len) &
      " bytes, at most " & $kernelSourceLimit))
  var next = 0
  for p in src.params:
    if p.kind == lpCount: continue
    let a = args[next]
    let what = "launchKernel: argument " & $next & " (" & p.name & ")"
    inc next
    if p.kind == lpScalar:
      if a.kind != scalarArgKind(p.elem):
        return err(computeErr(cekDtype, what & " is a " & $a.kind & ", the kernel takes " & $p.elem))
      continue
    if a.kind != kaView:
      return err(computeErr(cekDtype, what & " is a " & $a.kind & ", the kernel takes a buffer"))
    let v = a.view
    ? checkInside(v, what)
    if v.device != dev:
      return err(computeErr(cekDevice, what & " is on " & v.device.caps.name & ", the launch is on " &
        dev.caps.name))
    if v.dtype != elemDtype(p.elem):
      return err(computeErr(cekDtype, what & " is " & $v.dtype & ", the kernel takes " & $p.elem))
    if not v.isContiguous:
      return err(computeErr(cekShape, what & " is not contiguous (dims " & $v.dims & ", strides " &
        $v.strides & ")"))
    if v.offset mod dtypeSize(v.dtype) != 0:
      return err(computeErr(cekShape, what & " starts at byte " & $v.offset &
        ", not a multiple of its element size " & $dtypeSize(v.dtype)))
  need(dev, kernel, "launchKernel")
  if threads == 0: return ok()
  dev.backend.kernel(dev, src, args, uint32(threads))
