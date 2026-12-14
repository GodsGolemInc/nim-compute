## Matrix-multiply core: C (+)= op(A) @ op(B), row-major, on host pointers.
##
## Moved from ml_core's `kernels/cpu/gemm.nim`
## without changing a line of the arithmetic, so that the bits it gives stay
## the bits ml_core gave (MLCORE-04, MLCORE-14). ml_core keeps its `gemm` as a
## wrapper that returns `MlCoreError`.
##
## On macOS this is Accelerate's `cblas_sgemm` / `cblas_dgemm`; on every other
## OS it is a plain triple loop. `gemmNaive` is exported on both so that the
## two can be compared on the machine that has both.
##
## Why the C symbols are imported without a header: the old CBLAS prototypes in
## `<Accelerate/Accelerate.h>` are marked deprecated since macOS 13.3, and the
## replacement needs `-DACCELERATE_NEW_LAPACK`, which would change the types of
## every LAPACK name a later importer might declare. The symbols themselves are
## stable and take the argument list written below.

import ../errors

const
  cblasRowMajor = 101.cint
  cblasNoTrans = 111.cint
  cblasTrans = 112.cint
  cblasIntLimit = high(int32).int

when defined(macosx):
  {.passL: "-framework Accelerate".}

  proc cblasSgemm(order, transA, transB: cint, m, n, k: cint, alpha: cfloat,
                  a: ptr cfloat, lda: cint, b: ptr cfloat, ldb: cint,
                  beta: cfloat, c: ptr cfloat, ldc: cint)
    {.importc: "cblas_sgemm", cdecl.}

  proc cblasDgemm(order, transA, transB: cint, m, n, k: cint, alpha: cdouble,
                  a: ptr cdouble, lda: cint, b: ptr cdouble, ldb: cint,
                  beta: cdouble, c: ptr cdouble, ldc: cint)
    {.importc: "cblas_dgemm", cdecl.}

const accelerateAvailable* = defined(macosx)
  ## Whether `gemmHost` runs on Accelerate in this build.

proc gemmNaive*[T: float32 | float64](transA, transB: bool, m, n, k: int,
                                      a: ptr UncheckedArray[T], lda: int,
                                      b: ptr UncheckedArray[T], ldb: int,
                                      c: ptr UncheckedArray[T], ldc: int,
                                      accumulate: bool = false) {.raises: [].} =
  ## The reference loop. Sums over `k` in index order, one accumulator per
  ## output element, so a given input always gives the same bits.
  for i in 0 ..< m:
    for j in 0 ..< n:
      var total: T = 0
      for l in 0 ..< k:
        let av = if transA: a[l * lda + i] else: a[i * lda + l]
        let bv = if transB: b[j * ldb + l] else: b[l * ldb + j]
        total += av * bv
      if accumulate:
        c[i * ldc + j] += total
      else:
        c[i * ldc + j] = total

proc checkGemmArgs(m, n, k, lda, ldb, ldc: int, transA, transB: bool
                  ): Result[void, ComputeError] {.raises: [].} =
  for (name, v) in [("m", m), ("n", n), ("k", k), ("lda", lda), ("ldb", ldb),
                    ("ldc", ldc)]:
    if v < 0 or v > cblasIntLimit:
      return err(computeErr(cekShape,
        "gemm: " & name & " = " & $v & " is outside 0 .. " & $cblasIntLimit))
  let aCols = if transA: m else: k
  let bCols = if transB: k else: n
  if lda < max(aCols, 1) or ldb < max(bCols, 1) or ldc < max(n, 1):
    return err(computeErr(cekShape,
      "gemm: a leading dimension is smaller than its row length (lda=" & $lda &
      " ldb=" & $ldb & " ldc=" & $ldc & ")"))
  ok()

proc gemmHost*[T: float32 | float64](transA, transB: bool, m, n, k: int,
                                     a: ptr UncheckedArray[T], lda: int,
                                     b: ptr UncheckedArray[T], ldb: int,
                                     c: ptr UncheckedArray[T], ldc: int,
                                     accumulate: bool = false): Result[void, ComputeError] {.raises: [].} =
  ## C[m, n] = op(A) @ op(B), or `+=` with `accumulate`. `op` transposes when
  ## its flag is set. All three matrices are row-major with the given leading
  ## dimension (the stored row length): A is m x k (k x m when `transA`),
  ## B is k x n (n x k when `transB`).
  ? checkGemmArgs(m, n, k, lda, ldb, ldc, transA, transB)
  if m == 0 or n == 0:
    return ok()
  if k == 0:
    # Nothing to sum: the product is the zero matrix. cblas leaves C alone
    # for beta = 1 and scales it by 0 otherwise, which is what we want, but
    # NaNs in an uninitialised C would survive 0 * NaN, so write zeros.
    if not accumulate:
      for i in 0 ..< m:
        for j in 0 ..< n:
          c[i * ldc + j] = 0
    return ok()
  when defined(macosx):
    let ta = if transA: cblasTrans else: cblasNoTrans
    let tb = if transB: cblasTrans else: cblasNoTrans
    let beta = if accumulate: 1 else: 0
    when T is float32:
      cblasSgemm(cblasRowMajor, ta, tb, m.cint, n.cint, k.cint, 1'f32,
                 cast[ptr cfloat](a), lda.cint, cast[ptr cfloat](b), ldb.cint,
                 beta.cfloat, cast[ptr cfloat](c), ldc.cint)
    else:
      cblasDgemm(cblasRowMajor, ta, tb, m.cint, n.cint, k.cint, 1'f64,
                 cast[ptr cdouble](a), lda.cint, cast[ptr cdouble](b), ldb.cint,
                 beta.cdouble, cast[ptr cdouble](c), ldc.cint)
  else:
    gemmNaive[T](transA, transB, m, n, k, a, lda, b, ldb, c, ldc, accumulate)
  ok()
