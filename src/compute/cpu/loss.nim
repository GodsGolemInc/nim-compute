## The CPU reference of the chunked cross-entropy: nim-autograd's loops of
## `tape_loss`. `ops` hands in contiguous views
## it has checked.
##
## A score s is capped first when `softcap` > 0: the capped score is
## softcap * tanh(s / softcap) computed in the scores' dtype T, `softcap`
## rounded to T once (CT-1, CT-2). The running state, and the
## arithmetic on it, is in the state's dtype S, which the caller chooses
## (float64 on the CPU); a capped score widens to S exactly.

import std/math
import ../device

# See cpu/backend.nim: no fused multiply-add the formulas do not state (CT-7).
{.localPassC: "-ffp-contract=off".}

template base[T](v: View): ptr UncheckedArray[T] =
  cast[ptr UncheckedArray[T]](cast[uint](v.buffer.handle) + uint(v.offset))

proc capped[T, S: float32 | float64](s: T, softcap: float64): S {.inline.} =
  if softcap == 0.0: S(s) else: S(T(softcap) * tanh(s / T(softcap)))

proc chunkT[T, S: float32 | float64](scores, targets, probs, state: View, first: int, softcap: float64) =
  let (n, count) = (scores.dims[0], scores.dims[1])
  let k = targets.dims[1]
  let sc = base[T](scores)
  let tg = base[int32](targets)
  let pr = base[S](probs)
  let st = base[S](state)
  for i in 0 ..< n:
    var m = st[i * 3]
    for j in 0 ..< count:
      m = max(m, capped[T, S](sc[i * count + j], softcap))
    var s = st[i * 3 + 1] * exp(st[i * 3] - m)
    for j in 0 ..< count:
      s += exp(capped[T, S](sc[i * count + j], softcap) - m)
    st[i * 3] = m
    st[i * 3 + 1] = s
    for j in 0 ..< k:
      let t = int(tg[i * k + j])
      if t >= first and t < first + count:
        st[i * 3 + 2] = st[i * 3 + 2] + pr[i * k + j] * capped[T, S](sc[i * count + (t - first)], softcap)

proc chunkBackwardT[T, S: float32 | float64](scores, targets, probs, lse, dScores: View, first: int,
                                             gradScale, softcap: float64) =
  let (n, count) = (scores.dims[0], scores.dims[1])
  let k = targets.dims[1]
  let sc = base[T](scores)
  let tg = base[int32](targets)
  let pr = base[S](probs)
  let ls = base[S](lse)
  let d = base[T](dScores)
  let scale = S(gradScale)
  for i in 0 ..< n:
    if tg[i * k] < 0:
      for j in 0 ..< count: d[i * count + j] = T(0)
      continue
    let l = ls[i]
    if softcap == 0.0:
      for j in 0 ..< count:
        d[i * count + j] = T(exp(S(sc[i * count + j]) - l) * scale)
      for j in 0 ..< k:
        let t = int(tg[i * k + j])
        if t >= first and t < first + count:
          d[i * count + (t - first)] = T(S(d[i * count + (t - first)]) - pr[i * k + j] * scale)
    else:
      # The cap and its derivative 1 - th^2 are in T, as the forward pass caps;
      # the probability and the target term are in the state's dtype S.
      let cap = T(softcap)
      for j in 0 ..< count:
        let th = tanh(sc[i * count + j] / cap)
        var g = exp(S(cap * th) - l)
        for m in 0 ..< k:
          if int(tg[i * k + m]) == first + j: g -= pr[i * k + m]
        d[i * count + j] = T(g * scale * S(T(1) - th * th))

proc cpuCrossEntropyChunk*(dev: Device, scores, targets, probs, state: View, first: int,
                           softcap: float64): Result[void, ComputeError] {.nimcall, raises: [], gcsafe.} =
  case scores.dtype
  of dtFloat32:
    if state.dtype == dtFloat64: chunkT[float32, float64](scores, targets, probs, state, first, softcap)
    else: chunkT[float32, float32](scores, targets, probs, state, first, softcap)
  of dtFloat64:
    if state.dtype == dtFloat64: chunkT[float64, float64](scores, targets, probs, state, first, softcap)
    else: chunkT[float64, float32](scores, targets, probs, state, first, softcap)
  else: return err(computeErr(cekDtype, "cpu crossEntropyChunk: " & $scores.dtype))
  ok()

proc cpuCrossEntropyChunkBackward*(dev: Device, scores, targets, probs, lse, dScores: View, first: int,
                                   gradScale, softcap: float64): Result[void, ComputeError] {.nimcall, raises: [], gcsafe.} =
  case scores.dtype
  of dtFloat32:
    if lse.dtype == dtFloat64: chunkBackwardT[float32, float64](scores, targets, probs, lse, dScores, first, gradScale, softcap)
    else: chunkBackwardT[float32, float32](scores, targets, probs, lse, dScores, first, gradScale, softcap)
  of dtFloat64:
    if lse.dtype == dtFloat64: chunkBackwardT[float64, float64](scores, targets, probs, lse, dScores, first, gradScale, softcap)
    else: chunkBackwardT[float64, float32](scores, targets, probs, lse, dScores, first, gradScale, softcap)
  else: return err(computeErr(cekDtype, "cpu crossEntropyChunkBackward: " & $scores.dtype))
  ok()
