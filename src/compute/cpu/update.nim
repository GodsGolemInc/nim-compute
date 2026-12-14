## The CPU reference of two operations that walk a sequence or update parameters in place:
## the exponential moving average of H-Net's dechunking and AdamW (nim-lm-train's
## Adam, with decoupled weight decay). Both compute in the operands' dtype T
## (CT-1), the numbers of AdamW rounded to T once (CT-2).

import std/math
import ../device

# See cpu/backend.nim: no fused multiply-add the formulas do not state (CT-7).
{.localPassC: "-ffp-contract=off".}

template base(v: View): uint = cast[uint](v.buffer.handle) + uint(v.offset)

template flat[T](v: View): ptr UncheckedArray[T] =
  cast[ptr UncheckedArray[T]](base(v))

proc emaT[T: float32 | float64](x, p, y: View) =
  let (t, d) = (x.dims[0], x.dims[1])
  let (xp, pp, yp) = (flat[T](x), flat[T](p), flat[T](y))
  for j in 0 ..< d:
    var prev = T(0)
    for i in 0 ..< t:
      let pt = pp[i]
      prev = pt * xp[i * d + j] + (T(1) - pt) * prev
      yp[i * d + j] = prev

proc cpuEmaScan*(dev: Device, x, p, y: View): Result[void, ComputeError] {.nimcall, raises: [], gcsafe.} =
  ## y_t = p_t x_t + (1 - p_t) y_{t-1} along the first axis, from y_{-1} = 0; each column on its
  ## own.
  case x.dtype
  of dtFloat32: emaT[float32](x, p, y)
  of dtFloat64: emaT[float64](x, p, y)
  else: return err(computeErr(cekDtype, "cpu emaScan: " & $x.dtype))
  ok()

proc emaBackwardT[T: float32 | float64](gy, x, p, y, dx, dp: View) =
  let (t, d) = (x.dims[0], x.dims[1])
  let (gp, xp, pp, yp, dxp, dpp) = (flat[T](gy), flat[T](x), flat[T](p), flat[T](y), flat[T](dx), flat[T](dp))
  var carry = newSeq[T](d)
  var dpAcc = newSeq[T](t)
  for i in countdown(t - 1, 0):
    let pt = pp[i]
    let pNext = if i + 1 < t: pp[i + 1] else: T(0)
    for j in 0 ..< d:
      let a = gp[i * d + j] + (T(1) - pNext) * carry[j]
      carry[j] = a
      dxp[i * d + j] = pt * a
      let prev = if i > 0: yp[(i - 1) * d + j] else: T(0)
      dpAcc[i] += a * (xp[i * d + j] - prev)
  for i in 0 ..< t: dpp[i] = dpAcc[i]

proc cpuEmaScanBackward*(dev: Device, gy, x, p, y, dx, dp: View): Result[void, ComputeError] {.nimcall, raises: [], gcsafe.} =
  ## a_t = gy_t + (1 - p_{t+1}) a_{t+1} (the gradient reaching y_t), dx_t = p_t a_t and
  ## dp_t = sum_j a_t (x_t - y_{t-1}), the sum over columns in order.
  case x.dtype
  of dtFloat32: emaBackwardT[float32](gy, x, p, y, dx, dp)
  of dtFloat64: emaBackwardT[float64](gy, x, p, y, dx, dp)
  else: return err(computeErr(cekDtype, "cpu emaScanBackward: " & $x.dtype))
  ok()

proc adamT[T: float32 | float64](values, m, v, grad: View, step: int, lr, beta1, beta2, eps, weightDecay: float64) =
  # The constants derived from the call's numbers (the bias corrections and 1 - beta) are
  # formed in float64 from the numbers as given and rounded once, as the devices form them
  # on the host (gpu_ops' `gpuAdamW`; CT-2 and its correction of
  # 2026-11-11). 1 - T(0.999) would cancel: 1.29e-5 off in float32.
  let (c1, c2) = (T(1.0 - pow(beta1, float64(step))), T(1.0 - pow(beta2, float64(step))))
  let (rest1, rest2) = (T(1.0 - beta1), T(1.0 - beta2))
  let (b1, b2, rate, e, wd) = (T(beta1), T(beta2), T(lr), T(eps), T(weightDecay))
  let (xp, mp, vp, gp) = (flat[T](values), flat[T](m), flat[T](v), flat[T](grad))
  for i in 0 ..< values.numel:
    let g = gp[i]
    let mi = b1 * mp[i] + rest1 * g
    let vi = b2 * vp[i] + rest2 * g * g
    mp[i] = mi
    vp[i] = vi
    let x = xp[i]
    let decayed = if wd == T(0): x else: x * (T(1) - rate * wd)
    xp[i] = decayed - rate * (mi / c1) / (sqrt(vi / c2) + e)

proc cpuAdamW*(dev: Device, values, m, v, grad: View, step: int, lr, beta1, beta2, eps, weightDecay: float64
              ): Result[void, ComputeError] {.nimcall, raises: [], gcsafe.} =
  ## m = b1 m + (1 - b1) g;  v = b2 v + (1 - b2) g^2;
  ## x = x (1 - lr wd) - lr (m / c1) / (sqrt(v / c2) + eps), c_i = 1 - b_i^step.
  ## In float64 with wd = 0 it is nim-lm-train's `adamUpdate`, bit for bit.
  case values.dtype
  of dtFloat32: adamT[float32](values, m, v, grad, step, lr, beta1, beta2, eps, weightDecay)
  of dtFloat64: adamT[float64](values, m, v, grad, step, lr, beta1, beta2, eps, weightDecay)
  else: return err(computeErr(cekDtype, "cpu adamW: " & $values.dtype))
  ok()
