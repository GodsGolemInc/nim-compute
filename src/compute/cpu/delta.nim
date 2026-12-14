## The CPU reference of the gated delta rule over a sequence: the
## loops of nim-autograd's `tape_recurrent`. The
## arithmetic, the decay's exp included, is in the operands' dtype (CT-1), as llama.cpp's CPU kernel keeps a float state. `ops` hands in contiguous
## views it has checked.

import std/math
import ../device, ../delta_rule

# See cpu/backend.nim: no fused multiply-add the formulas do not state (CT-7).
{.localPassC: "-ffp-contract=off".}

type
  Sizes = object
    t, h, dk, dv, gw: int

template base[T](v: View): ptr UncheckedArray[T] =
  cast[ptr UncheckedArray[T]](cast[uint](v.buffer.handle) + uint(v.offset))

template baseOr[T](v: Option[View]): ptr UncheckedArray[T] =
  (if v.isSome: base[T](v.get) else: nil)

proc readState[T: float32 | float64](state: ptr UncheckedArray[T], dk, dv: int,
                                     q: ptr UncheckedArray[T], o: ptr UncheckedArray[T]) {.raises: [].} =
  for j in 0 ..< dv: o[j] = T(0)
  for i in 0 ..< dk:
    let qi = q[i]
    let row = cast[ptr UncheckedArray[T]](addr state[i * dv])
    for j in 0 ..< dv: o[j] += row[j] * qi

proc decayAt[T: float32 | float64](g: ptr UncheckedArray[T], sz: Sizes, ti, hi: int,
                                   into: var seq[T]) {.raises: [].} =
  for i in 0 ..< sz.dk:
    into[i] = exp(g[(ti * sz.h + hi) * sz.gw + (if sz.gw == 1: 0 else: i)])

proc deltaForward[T: float32 | float64](q, k, v, g, beta, o: ptr UncheckedArray[T], sz: Sizes,
                                        checkpoints, finalState: ptr UncheckedArray[T]) {.raises: [].} =
  ## `checkpoints` (heads x blocks x dk x dv), when not nil, receives the state at the start of every block.
  ## `finalState` (heads x dk x dv), when not nil, receives the state after the last token. With `o` nil
  ## (and `q` nil) nothing is read out: the call only advances the state.
  let blocks = (sz.t + deltaCheckpointEvery - 1) div deltaCheckpointEvery
  var
    state = newSeq[T](sz.dk * sz.dv)
    scratch = newDeltaScratch[T](sz.dv)
    decay = newSeq[T](sz.dk)
  let sp = cast[ptr UncheckedArray[T]](addr state[0])
  for hi in 0 ..< sz.h:
    for e in 0 ..< state.len: state[e] = T(0)
    for ti in 0 ..< sz.t:
      if not checkpoints.isNil and ti mod deltaCheckpointEvery == 0:
        let base = ((hi * blocks) + ti div deltaCheckpointEvery) * sz.dk * sz.dv
        for e in 0 ..< state.len: checkpoints[base + e] = state[e]
      decayAt[T](g, sz, ti, hi, decay)
      let ki = cast[ptr UncheckedArray[T]](addr k[(ti * sz.h + hi) * sz.dk])
      let vi = cast[ptr UncheckedArray[T]](addr v[(ti * sz.h + hi) * sz.dv])
      deltaRuleStep[T](sp, sz.dk, decay, ki, vi, beta[ti * sz.h + hi], scratch)
      if not o.isNil:
        let qi = cast[ptr UncheckedArray[T]](addr q[(ti * sz.h + hi) * sz.dk])
        readState[T](sp, sz.dk, sz.dv, qi, cast[ptr UncheckedArray[T]](addr o[(ti * sz.h + hi) * sz.dv]))
    if not finalState.isNil:
      for e in 0 ..< state.len: finalState[hi * state.len + e] = state[e]

proc deltaBackward[T: float32 | float64](dOut, q, k, v, g, beta: ptr UncheckedArray[T], sz: Sizes,
                                         checkpoints, dFinal: ptr UncheckedArray[T],
                                         dq, dk, dv, dg, dbeta: ptr UncheckedArray[T]) {.raises: [].} =
  ## `dFinal` (heads x dk x dv), when not nil, is the gradient of the state after the last token. With
  ## `dOut` (and `q`) nil nothing was read out, so only the state's gradient flows back and `dq` is not made.
  ## Three passes over the state per token (dS is the gradient of the state S_t flowing back):
  ##   u_j = sum_i a_i S_{t-1}[i][j] k_i,  d = beta (v - u)
  ##   dS += q dO^T;  dq_i = sum_j S_t[i][j] dO_j;  dd_j = sum_i dS[i][j] k_i;  dk_i = sum_j dS[i][j] d_j
  ##   du = -beta dd;  dk_i += a_i sum_j S_{t-1}[i][j] du_j;  dS'[i][j] = dS[i][j] + k_i du_j;
  ##   da_i = sum_j dS'[i][j] S_{t-1}[i][j];  dS = a_i dS'
  let
    blocks = (sz.t + deltaCheckpointEvery - 1) div deltaCheckpointEvery
    sd = sz.dk * sz.dv
  var
    states = newSeq[T]((deltaCheckpointEvery + 1) * sd)   # S_{t0-1}, S_{t0}, ... of the block in hand
    dS = newSeq[T](sd)
    scratch = newDeltaScratch[T](sz.dv)
    decay = newSeq[T](sz.dk)
    u = newSeq[T](sz.dv)
    d = newSeq[T](sz.dv)
    dd = newSeq[T](sz.dv)
    du = newSeq[T](sz.dv)
  for hi in 0 ..< sz.h:
    for e in 0 ..< sd: dS[e] = (if dFinal.isNil: T(0) else: dFinal[hi * sd + e])
    for b in countdown(blocks - 1, 0):
      let (t0, t1) = (b * deltaCheckpointEvery, min(sz.t, (b + 1) * deltaCheckpointEvery))
      # redo the block, keeping every state
      let ckBase = ((hi * blocks) + b) * sd
      for e in 0 ..< sd: states[e] = checkpoints[ckBase + e]
      for ti in t0 ..< t1:
        let m = ti - t0
        for e in 0 ..< sd: states[(m + 1) * sd + e] = states[m * sd + e]
        decayAt[T](g, sz, ti, hi, decay)
        deltaRuleStep[T](cast[ptr UncheckedArray[T]](addr states[(m + 1) * sd]), sz.dk, decay,
                         cast[ptr UncheckedArray[T]](addr k[(ti * sz.h + hi) * sz.dk]),
                         cast[ptr UncheckedArray[T]](addr v[(ti * sz.h + hi) * sz.dv]),
                         beta[ti * sz.h + hi], scratch)
      for ti in countdown(t1 - 1, t0):
        let
          m = ti - t0
          row = ti * sz.h + hi
          sPrev = cast[ptr UncheckedArray[T]](addr states[m * sd])
          sNow = cast[ptr UncheckedArray[T]](addr states[(m + 1) * sd])
          bt = beta[row]
          reads = not dOut.isNil
          qr = if reads: cast[ptr UncheckedArray[T]](addr q[row * sz.dk]) else: nil
          kr = cast[ptr UncheckedArray[T]](addr k[row * sz.dk])
          vr = cast[ptr UncheckedArray[T]](addr v[row * sz.dv])
          dOr = if reads: cast[ptr UncheckedArray[T]](addr dOut[row * sz.dv]) else: nil
        decayAt[T](g, sz, ti, hi, decay)
        # pass 1: u = S'^T k, d = beta (v - u), from the rule's own formula
        deltaRuleResidual[T](sPrev, sz.dk, sz.dv, decay, kr, vr, bt,
                             cast[ptr UncheckedArray[T]](addr u[0]), cast[ptr UncheckedArray[T]](addr d[0]))
        # pass 2: read-out gradient into dS, then dd = dS^T k and the direct part of dk
        for j in 0 ..< sz.dv: dd[j] = T(0)
        for i in 0 ..< sz.dk:
          let ki = kr[i]
          let sr = cast[ptr UncheckedArray[T]](addr sNow[i * sz.dv])
          let dr = cast[ptr UncheckedArray[T]](addr dS[i * sz.dv])
          let qi = if reads: qr[i] else: T(0)
          var dqi, dki = T(0)
          for j in 0 ..< sz.dv:
            if reads:
              dr[j] += qi * dOr[j]
              dqi += sr[j] * dOr[j]
            dd[j] += dr[j] * ki
            dki += dr[j] * d[j]
          if reads: dq[row * sz.dk + i] = dqi
          dk[row * sz.dk + i] = dki
        var dbetaAcc = T(0)
        for j in 0 ..< sz.dv:
          dbetaAcc += dd[j] * (vr[j] - u[j])
          dv[row * sz.dv + j] = bt * dd[j]
          du[j] = -bt * dd[j]
        dbeta[row] = dbetaAcc
        # pass 3: through u and through the decay
        var dgSum = T(0)
        for i in 0 ..< sz.dk:
          let (ai, ki) = (decay[i], kr[i])
          let pr = cast[ptr UncheckedArray[T]](addr sPrev[i * sz.dv])
          let dr = cast[ptr UncheckedArray[T]](addr dS[i * sz.dv])
          var dki, da = T(0)
          for j in 0 ..< sz.dv:
            dki += pr[j] * du[j]
            let dSp = dr[j] + ki * du[j]
            da += dSp * pr[j]
            dr[j] = ai * dSp
          dk[row * sz.dk + i] = dk[row * sz.dk + i] + ai * dki
          if sz.gw == 1: dgSum += da * ai
          else: dg[row * sz.dk + i] = da * ai
        if sz.gw == 1: dg[row] = dgSum

proc sizesOf(k, v, g: View): Sizes =
  Sizes(t: k.dims[0], h: k.dims[1], dk: k.dims[2], dv: v.dims[2], gw: g.dims[2])

proc cpuGatedDeltaRule*(dev: Device, q: Option[View], k, v, g, beta: View,
                        o, checkpoints, finalState: Option[View]): Result[void, ComputeError] {.nimcall, raises: [], gcsafe.} =
  let sz = sizesOf(k, v, g)
  case k.dtype
  of dtFloat32:
    deltaForward[float32](baseOr[float32](q), base[float32](k), base[float32](v), base[float32](g),
                          base[float32](beta), baseOr[float32](o), sz, baseOr[float32](checkpoints),
                          baseOr[float32](finalState))
  of dtFloat64:
    deltaForward[float64](baseOr[float64](q), base[float64](k), base[float64](v), base[float64](g),
                          base[float64](beta), baseOr[float64](o), sz, baseOr[float64](checkpoints),
                          baseOr[float64](finalState))
  else: return err(computeErr(cekDtype, "cpu gatedDeltaRule: " & $k.dtype))
  ok()

proc cpuGatedDeltaRuleBackward*(dev: Device, dOut, q: Option[View], k, v, g, beta, checkpoints: View,
                                dFinal, dq: Option[View], dk, dv, dg, dbeta: View
                               ): Result[void, ComputeError] {.nimcall, raises: [], gcsafe.} =
  let sz = sizesOf(k, v, g)
  case k.dtype
  of dtFloat32:
    deltaBackward[float32](baseOr[float32](dOut), baseOr[float32](q), base[float32](k), base[float32](v),
                           base[float32](g), base[float32](beta), sz, base[float32](checkpoints),
                           baseOr[float32](dFinal), baseOr[float32](dq), base[float32](dk), base[float32](dv),
                           base[float32](dg), base[float32](dbeta))
  of dtFloat64:
    deltaBackward[float64](baseOr[float64](dOut), baseOr[float64](q), base[float64](k), base[float64](v),
                           base[float64](g), base[float64](beta), sz, base[float64](checkpoints),
                           baseOr[float64](dFinal), baseOr[float64](dq), base[float64](dk), base[float64](dv),
                           base[float64](dg), base[float64](dbeta))
  else: return err(computeErr(cekDtype, "cpu gatedDeltaRuleBackward: " & $k.dtype))
  ok()
