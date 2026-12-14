## One token of the delta rule on a state matrix in host memory. This is the only place
## the recurrence is written: the CPU device's `gatedDeltaRule` and every caller that
## advances a state on the host (nim-autograd's `advanceDeltaRule`) run this step (moved from nim-autograd unchanged).

# No fused multiply-add the formulas do not state (CT-7): the step is the
# CPU reference's.
{.localPassC: "-ffp-contract=off".}

proc deltaRuleResidual*[T: float32 | float64](prev: ptr UncheckedArray[T], dk, dv: int,
                                              decay: openArray[T],
                                              k, v: ptr UncheckedArray[T], beta: T,
                                              u, d: ptr UncheckedArray[T]) {.raises: [].} =
  ## The error term of one token, from the state before it (dk x dv, row i = key channel i):
  ##   u = (diag(decay) S)^T k,  d = beta (v - u).
  ## The step below and the backward pass of the tape both take u and d from here, so the
  ## formula of the rule is written once. `decay[i]` is the factor of key channel i.
  for j in 0 ..< dv: u[j] = T(0)
  for i in 0 ..< dk:
    let ak = decay[i] * k[i]
    let row = cast[ptr UncheckedArray[T]](addr prev[i * dv])
    for j in 0 ..< dv: u[j] += row[j] * ak
  for j in 0 ..< dv: d[j] = beta * (v[j] - u[j])

const deltaCheckpointEvery* = 16
  ## The gated delta rule keeps the state at the start of every 16th token for its backward
  ## pass, which redoes the tokens of one block at a time (`gatedDeltaRule`'s checkpoints).

const ssmCheckpointEvery* = 64
  ## The Mamba-2 scan keeps the state at the start of every 64th token for its backward pass
  ## (`ssmScan`'s checkpoints).

type
  DeltaScratch*[T: float32 | float64] = object
    ## The two rows of dv that one step needs. The width travels with the buffers, so a step cannot
    ## be given buffers of another width.
    dv: int
    u, d: seq[T]

proc newDeltaScratch*[T: float32 | float64](dv: int): DeltaScratch[T] {.raises: [].} =
  DeltaScratch[T](dv: dv, u: newSeq[T](dv), d: newSeq[T](dv))

proc deltaRuleStep*[T: float32 | float64](state: ptr UncheckedArray[T], dk: int,
                                          decay: openArray[T],
                                          k, v: ptr UncheckedArray[T], beta: T,
                                          scratch: var DeltaScratch[T]) {.raises: [].} =
  ## One token of the recurrence on the state S (dk x scratch.dv, row i = key channel i):
  ##   S' = diag(decay) S;  d = beta (v - S'^T k);  S = S' + k d^T.
  ## `decay[i]` is the factor of key channel i: the caller repeats a per-head
  ## decay across the channels, so this step has no case for either shape.
  ## The pointers are the caller's to size (state dk * dv, k dk, v dv); `advanceDeltaRule` checks them.
  ## The arithmetic is in the dtype of the state, as llama.cpp's CPU kernel does; the sums are over
  ## one row of dv or one column of dk.
  let dv = scratch.dv
  deltaRuleResidual[T](state, dk, dv, decay, k, v, beta, cast[ptr UncheckedArray[T]](addr scratch.u[0]),
                       cast[ptr UncheckedArray[T]](addr scratch.d[0]))
  for i in 0 ..< dk:
    let (a, ki) = (decay[i], k[i])
    let row = cast[ptr UncheckedArray[T]](addr state[i * dv])
    for j in 0 ..< dv:
      row[j] = row[j] * a + ki * scratch.d[j]
