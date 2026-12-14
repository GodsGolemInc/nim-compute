## The CPU reference of the fused transformer operations: RMSNorm with its
## gradient, the rotary embedding, the causal mask, the causal convolution and
## the L2 normalization. The loops are nim-autograd's; every step, sums included, runs in the
## operands' dtype T, and `eps` is rounded to T once (CT-1,
## CT-2, CT-5). `ops` hands in contiguous views of float32 or float64 whose
## dims it has checked.
##
## The RMSNorm gradient recomputes each row's 1 / sqrt(mean(x^2) + eps)
## instead of receiving it from the forward pass: the same arithmetic gives
## the same value.

import std/math
import ../device

# See cpu/backend.nim: no fused multiply-add the formulas do not state (CT-7).
{.localPassC: "-ffp-contract=off".}

template base[T](v: View): ptr UncheckedArray[T] =
  cast[ptr UncheckedArray[T]](cast[uint](v.buffer.handle) + uint(v.offset))

proc lanes(v: View): tuple[rows, n: int] =
  let n = v.dims[^1]
  ((if n == 0: 0 else: elementCount(v.dims) div n), n)

proc rowScale[T](x: ptr UncheckedArray[T], r, n: int, eps: T): T {.inline.} =
  var ss = T(0)
  for j in 0 ..< n:
    let v = x[r * n + j]
    ss += v * v
  T(1) / sqrt(ss / T(n) + eps)

proc rmsNormT[T: float32 | float64](x, y: View, weight: Option[View], eps: float64) =
  let (rows, n) = lanes(x)
  let xp = base[T](x)
  let yp = base[T](y)
  let wp = if weight.isSome: base[T](weight.get) else: nil
  for r in 0 ..< rows:
    let s = rowScale(xp, r, n, T(eps))
    for j in 0 ..< n:
      let scaled = xp[r * n + j] * s
      yp[r * n + j] = (if wp.isNil: scaled else: scaled * wp[j])

proc cpuRmsNorm*(dev: Device, x, y: View, weight: Option[View], eps: float64
                ): Result[void, ComputeError] {.nimcall, raises: [], gcsafe.} =
  case x.dtype
  of dtFloat32: rmsNormT[float32](x, y, weight, eps)
  of dtFloat64: rmsNormT[float64](x, y, weight, eps)
  else: return err(computeErr(cekDtype, "cpu rmsNorm: " & $x.dtype))
  ok()

proc rmsNormBackwardT[T: float32 | float64](x, g: View, weight: Option[View], eps: float64,
                                            dx, dw: Option[View]) =
  ## dx_k = s * g_k w_k - (s^3 / n) * x_k * sum_j(g_j w_j x_j);  dw_j = sum_rows(g_j x_j s).
  ## `dw` is accumulated over the rows in order and written once.
  let (rows, n) = lanes(x)
  let xp = base[T](x)
  let gp = base[T](g)
  let wp = if weight.isSome: base[T](weight.get) else: nil
  let dxp = if dx.isSome: base[T](dx.get) else: nil
  let dwp = if dw.isSome: base[T](dw.get) else: nil
  var dwAcc: seq[T]
  if not dwp.isNil: dwAcc = newSeq[T](n)
  for r in 0 ..< rows:
    let s = rowScale(xp, r, n, T(eps))
    if not dxp.isNil:
      var dot = T(0)
      for j in 0 ..< n:
        let wj = if wp.isNil: T(1) else: wp[j]
        dot += gp[r * n + j] * wj * xp[r * n + j]
      let coef = s * s * s / T(n) * dot
      for j in 0 ..< n:
        let wj = if wp.isNil: T(1) else: wp[j]
        dxp[r * n + j] = s * gp[r * n + j] * wj - coef * xp[r * n + j]
    if not dwp.isNil:
      for j in 0 ..< n:
        dwAcc[j] += gp[r * n + j] * xp[r * n + j] * s
  if not dwp.isNil:
    for j in 0 ..< n: dwp[j] = dwAcc[j]

proc cpuRmsNormBackward*(dev: Device, x, g: View, weight: Option[View], eps: float64,
                         dx, dw: Option[View]): Result[void, ComputeError] {.nimcall, raises: [], gcsafe.} =
  case x.dtype
  of dtFloat32: rmsNormBackwardT[float32](x, g, weight, eps, dx, dw)
  of dtFloat64: rmsNormBackwardT[float64](x, g, weight, eps, dx, dw)
  else: return err(computeErr(cekDtype, "cpu rmsNormBackward: " & $x.dtype))
  ok()

proc ropeT[T: float32 | float64](x, cosT, sinT, y: View, inverse, adjacent: bool) =
  ## Rotates the pairs (i, i + d/2) -- or (2i, 2i + 1) when `adjacent` -- of each
  ## lane by the angle of its position. `inverse` rotates the other way, which
  ## is the gradient of the rotation.
  let d = x.dims[^1]
  let positions = x.dims[^2]
  let lanes = elementCount(x.dims) div d
  let half = d div 2
  let xp = base[T](x)
  let yp = base[T](y)
  let cp = base[T](cosT)
  let sp = base[T](sinT)
  for l in 0 ..< lanes:
    let p = l mod positions
    for i in 0 ..< half:
      let c = cp[p * half + i]
      let s = (if inverse: T(-1) else: T(1)) * sp[p * half + i]
      let (ia, ib) = if adjacent: (2 * i, 2 * i + 1) else: (i, half + i)
      let a = xp[l * d + ia]
      let b = xp[l * d + ib]
      yp[l * d + ia] = a * c - b * s
      yp[l * d + ib] = b * c + a * s

proc cpuRope*(dev: Device, x, cosT, sinT, y: View, inverse, adjacent: bool
             ): Result[void, ComputeError] {.nimcall, raises: [], gcsafe.} =
  case x.dtype
  of dtFloat32: ropeT[float32](x, cosT, sinT, y, inverse, adjacent)
  of dtFloat64: ropeT[float64](x, cosT, sinT, y, inverse, adjacent)
  else: return err(computeErr(cekDtype, "cpu rope: " & $x.dtype))
  ok()

proc causalMaskT[T: float32 | float64](x, y: View, queryLength, offset, window: int, fill: float64,
                                       zeroMasked: bool) =
  ## Row r of each (rows, cols) block is query position (r mod queryLength) + offset;
  ## columns after it are masked, and with a `window` > 0 so are columns at or
  ## before q - window (the query sees itself and the window - 1 before it).
  ## With `zeroMasked` the masked entries become 0 (the gradient) instead of
  ## `fill`.
  let rows = x.dims[^2]
  let cols = x.dims[^1]
  let blocks = if rows * cols == 0: 0 else: elementCount(x.dims) div (rows * cols)
  let src = base[T](x)
  let dst = base[T](y)
  for b in 0 ..< blocks:
    for r in 0 ..< rows:
      let q = (r mod queryLength) + offset
      let at = (b * rows + r) * cols
      for c in 0 ..< cols:
        if c > q or (window > 0 and c <= q - window):
          dst[at + c] = T(if zeroMasked: 0.0 else: fill)
        else:
          dst[at + c] = src[at + c]

proc cpuCausalMask*(dev: Device, x, y: View, queryLength, offset, window: int, fill: float64,
                    zeroMasked: bool): Result[void, ComputeError] {.nimcall, raises: [], gcsafe.} =
  case x.dtype
  of dtFloat32: causalMaskT[float32](x, y, queryLength, offset, window, fill, zeroMasked)
  of dtFloat64: causalMaskT[float64](x, y, queryLength, offset, window, fill, zeroMasked)
  else: return err(computeErr(cekDtype, "cpu causalMask: " & $x.dtype))
  ok()

proc convForward[T: float32 | float64](x, w, y: View) =
  ## y[t, c] = sum_j w[c, j] x[t - (K-1) + j, c], j in order (nim-autograd's loop).
  let (t, c, k) = (x.dims[0], x.dims[1], w.dims[1])
  let (xp, wp, yp) = (base[T](x), base[T](w), base[T](y))
  for ti in 0 ..< t:
    for ci in 0 ..< c:
      var acc = T(0)
      for j in 0 ..< k:
        let src = ti - (k - 1) + j
        if src >= 0: acc += wp[ci * k + j] * xp[src * c + ci]
      yp[ti * c + ci] = acc

proc cpuCausalConv1d*(dev: Device, x, w, y: View): Result[void, ComputeError] {.nimcall, raises: [], gcsafe.} =
  case x.dtype
  of dtFloat32: convForward[float32](x, w, y)
  of dtFloat64: convForward[float64](x, w, y)
  else: return err(computeErr(cekDtype, "cpu causalConv1d: " & $x.dtype))
  ok()

proc convBackward[T: float32 | float64](g, x, w: View, dx, dw: Option[View]) =
  let (t, c, k) = (x.dims[0], x.dims[1], w.dims[1])
  let (gp, xp, wp) = (base[T](g), base[T](x), base[T](w))
  let dxp = if dx.isSome: base[T](dx.get) else: nil
  let dwp = if dw.isSome: base[T](dw.get) else: nil
  if not dxp.isNil:
    for e in 0 ..< t * c: dxp[e] = T(0)
  for ci in 0 ..< c:
    for j in 0 ..< k:
      var accW = T(0)
      for ti in 0 ..< t:
        let src = ti - (k - 1) + j
        if src < 0: continue
        if not dwp.isNil: accW += gp[ti * c + ci] * xp[src * c + ci]
        if not dxp.isNil: dxp[src * c + ci] = dxp[src * c + ci] + gp[ti * c + ci] * wp[ci * k + j]
      if not dwp.isNil: dwp[ci * k + j] = accW

proc cpuCausalConv1dBackward*(dev: Device, g, x, w: View, dx, dw: Option[View]
                             ): Result[void, ComputeError] {.nimcall, raises: [], gcsafe.} =
  case x.dtype
  of dtFloat32: convBackward[float32](g, x, w, dx, dw)
  of dtFloat64: convBackward[float64](g, x, w, dx, dw)
  else: return err(computeErr(cekDtype, "cpu causalConv1dBackward: " & $x.dtype))
  ok()

proc rowNorm[T](x: ptr UncheckedArray[T], r, n: int): T {.inline.} =
  var ss = T(0)
  for j in 0 ..< n:
    let v = x[r * n + j]
    ss += v * v
  sqrt(ss)

proc l2T[T: float32 | float64](x, y: View, eps: float64) =
  ## x / max(|x|, eps) along the last axis (nim-autograd's loop).
  let (rows, n) = lanes(x)
  let (xp, yp) = (base[T](x), base[T](y))
  for r in 0 ..< rows:
    let d = max(rowNorm(xp, r, n), T(eps))
    for j in 0 ..< n: yp[r * n + j] = xp[r * n + j] / d

proc cpuL2Normalize*(dev: Device, x, y: View, eps: float64): Result[void, ComputeError] {.nimcall, raises: [], gcsafe.} =
  case x.dtype
  of dtFloat32: l2T[float32](x, y, eps)
  of dtFloat64: l2T[float64](x, y, eps)
  else: return err(computeErr(cekDtype, "cpu l2Normalize: " & $x.dtype))
  ok()

proc l2BackwardT[T: float32 | float64](x, g, dx: View, eps: float64) =
  ## Above the floor, y = x / |x| and dx = (g - y (y . g)) / |x|; at or below it, y = x / eps
  ## and dx = g / eps. The norm is recomputed as the forward pass had it.
  let (rows, n) = lanes(x)
  let (xp, gp, dp) = (base[T](x), base[T](g), base[T](dx))
  let e = T(eps)
  for r in 0 ..< rows:
    let norm = rowNorm(xp, r, n)
    if norm <= e:
      for j in 0 ..< n: dp[r * n + j] = gp[r * n + j] / e
    else:
      var dot = T(0)
      for j in 0 ..< n: dot += gp[r * n + j] * xp[r * n + j]
      dot = dot / (norm * norm)
      for j in 0 ..< n:
        dp[r * n + j] = (gp[r * n + j] - xp[r * n + j] * dot) / norm

proc cpuL2NormalizeBackward*(dev: Device, x, g, dx: View, eps: float64): Result[void, ComputeError] {.nimcall, raises: [], gcsafe.} =
  case x.dtype
  of dtFloat32: l2BackwardT[float32](x, g, dx, eps)
  of dtFloat64: l2BackwardT[float64](x, g, dx, eps)
  else: return err(computeErr(cekDtype, "cpu l2NormalizeBackward: " & $x.dtype))
  ok()
