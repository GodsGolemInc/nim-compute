## The CPU reference of the Mamba-2 selective scan (ggml's `ssm_scan` with a scalar decay per
## head): nim-autograd's `tape_ssm` loops.
## The arithmetic, the decay's exp and the sums included, is in
## the operands' dtype T (CT-1); the checkpoints are kept in their own dtype,
## which the caller chooses (a float64 checkpoint holds a float32 state exactly).

import std/math
import ../device, ../delta_rule

# See cpu/backend.nim: no fused multiply-add the formulas do not state (CT-7).
{.localPassC: "-ffp-contract=off".}

type
  ScanSizes = object
    t, h, p, g, n: int

template base(v: View): uint = cast[uint](v.buffer.handle) + uint(v.offset)

proc at[T: float32 | float64](v: View, i: int): T {.inline.} =
  ## Element `i` of a float32 or float64 view, in T.
  if v.dtype == dtFloat32: T(cast[ptr UncheckedArray[float32]](base(v))[i])
  else: T(cast[ptr UncheckedArray[float64]](base(v))[i])

proc put[T: float32 | float64](v: View, i: int, x: T) {.inline.} =
  if v.dtype == dtFloat32: cast[ptr UncheckedArray[float32]](base(v))[i] = float32(x)
  else: cast[ptr UncheckedArray[float64]](base(v))[i] = float64(x)

proc sizesOf(x, b: View): ScanSizes =
  ScanSizes(t: x.dims[0], h: x.dims[1], p: x.dims[2], g: b.dims[1], n: b.dims[2])

proc scanT[T: float32 | float64](x, dt, a, b, c, y: View, checkpoints: Option[View]) =
  ## y, and (with `checkpoints`) the state before every block of each head.
  let sz = sizesOf(x, b)
  let (p, n) = (sz.p, sz.n)
  let blocks = (sz.t + ssmCheckpointEvery - 1) div ssmCheckpointEvery
  var s = newSeq[T](p * n)
  for h in 0 ..< sz.h:
    let g = h div (sz.h div sz.g)
    for i in 0 ..< s.len: s[i] = T(0)
    for t in 0 ..< sz.t:
      if checkpoints.isSome and t mod ssmCheckpointEvery == 0:
        let base = (h * blocks + t div ssmCheckpointEvery) * p * n
        for i in 0 ..< p * n: put(checkpoints.get, base + i, s[i])
      let step = at[T](dt, t * sz.h + h)
      let decay = exp(step * at[T](a, h))
      for pi in 0 ..< p:
        let u = step * at[T](x, (t * sz.h + h) * p + pi)
        var acc = T(0)
        for ni in 0 ..< n:
          let k = (t * sz.g + g) * n + ni
          let v = decay * s[pi * n + ni] + u * at[T](b, k)
          s[pi * n + ni] = v
          acc += v * at[T](c, k)
        put(y, (t * sz.h + h) * p + pi, acc)

proc cpuSsmScan*(dev: Device, x, dt, a, b, c, y: View, checkpoints: Option[View]
                ): Result[void, ComputeError] {.nimcall, raises: [], gcsafe.} =
  case x.dtype
  of dtFloat32: scanT[float32](x, dt, a, b, c, y, checkpoints)
  of dtFloat64: scanT[float64](x, dt, a, b, c, y, checkpoints)
  else: return err(computeErr(cekDtype, "cpu ssmScan: " & $x.dtype))
  ok()

proc scanBackwardT[T: float32 | float64](gy, x, dt, a, b, c, checkpoints: View,
                                         dx, ddt, da, db, dc: Option[View]) =
  let sz = sizesOf(x, b)
  let (p, n) = (sz.p, sz.n)
  let blocks = (sz.t + ssmCheckpointEvery - 1) div ssmCheckpointEvery
  var accDx = newSeq[T](sz.t * sz.h * p)
  var accDdt = newSeq[T](sz.t * sz.h)
  var accDa = newSeq[T](sz.h)
  var accDb = newSeq[T](sz.t * sz.g * n)
  var accDc = newSeq[T](sz.t * sz.g * n)
  var grad = newSeq[T](p * n)      # dL/dS_t, carried backwards
  var states = newSeq[T]((ssmCheckpointEvery + 1) * p * n)
  for h in 0 ..< sz.h:
    let g = h div (sz.h div sz.g)
    let ah = at[T](a, h)
    for i in 0 ..< grad.len: grad[i] = T(0)
    for blk in countdown(blocks - 1, 0):
      let first = blk * ssmCheckpointEvery
      let last = min(sz.t, first + ssmCheckpointEvery)
      # states[j] is S_{first + j - 1}: states[0] the checkpoint, then the block's states.
      let base = (h * blocks + blk) * p * n
      for i in 0 ..< p * n: states[i] = at[T](checkpoints, base + i)
      for t in first ..< last:
        let j = t - first + 1
        let step = at[T](dt, t * sz.h + h)
        let decay = exp(step * ah)
        for pi in 0 ..< p:
          let u = step * at[T](x, (t * sz.h + h) * p + pi)
          for ni in 0 ..< n:
            states[j * p * n + pi * n + ni] = decay * states[(j - 1) * p * n + pi * n + ni] +
                                              u * at[T](b, (t * sz.g + g) * n + ni)
      for t in countdown(last - 1, first):
        let j = t - first + 1
        let step = at[T](dt, t * sz.h + h)
        let decay = exp(step * ah)
        for pi in 0 ..< p:
          let gv = at[T](gy, (t * sz.h + h) * p + pi)
          for ni in 0 ..< n:
            let k = (t * sz.g + g) * n + ni
            grad[pi * n + ni] += gv * at[T](c, k)
            accDc[k] += states[j * p * n + pi * n + ni] * gv
        var dDecay = T(0)
        for pi in 0 ..< p:
          let xv = at[T](x, (t * sz.h + h) * p + pi)
          var du = T(0)
          for ni in 0 ..< n:
            let k = (t * sz.g + g) * n + ni
            let gs = grad[pi * n + ni]
            dDecay += gs * states[(j - 1) * p * n + pi * n + ni]
            du += gs * at[T](b, k)
            accDb[k] += gs * step * xv
          accDx[(t * sz.h + h) * p + pi] += du * step
          accDdt[t * sz.h + h] += du * xv
        accDdt[t * sz.h + h] += dDecay * decay * ah
        accDa[h] += dDecay * decay * step
        for i in 0 ..< grad.len: grad[i] *= decay
  for (o, acc) in [(dx, accDx), (ddt, accDdt), (da, accDa), (db, accDb), (dc, accDc)]:
    if o.isSome:
      for i in 0 ..< acc.len: put(o.get, i, acc[i])

proc cpuSsmScanBackward*(dev: Device, gy, x, dt, a, b, c, checkpoints: View,
                         dx, ddt, da, db, dc: Option[View]): Result[void, ComputeError] {.nimcall, raises: [], gcsafe.} =
  case x.dtype
  of dtFloat32: scanBackwardT[float32](gy, x, dt, a, b, c, checkpoints, dx, ddt, da, db, dc)
  of dtFloat64: scanBackwardT[float64](gy, x, dt, a, b, c, checkpoints, dx, ddt, da, db, dc)
  else: return err(computeErr(cekDtype, "cpu ssmScanBackward: " & $x.dtype))
  ok()
