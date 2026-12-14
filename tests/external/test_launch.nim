## E tests of launching a kernel from its source (COMPUTE-KL-01 to 04).
##
## The kernels are written here with nim-kernel-gen's `{.deviceKernel.}`; the same body is the
## CPU proc the device's result is compared with, bit for bit. `nim test` checks what `ops`
## answers on the CPU (a device that records its calls stands in for one with the entry);
## `nim testMetal` and `nim testCuda` add the devices that compile the source.

import std/[unittest, strutils]

# The CPU side of the bit comparison states a * x + y unfused, as the devices' compile flags do
# (CT-7); C's default contraction would fuse it.
{.localPassC: "-ffp-contract=off".}
import kernel_gen
import compute
import compute/cpu/backend as cpuBackend
when defined(computeMetal):
  import metal_compute/backend as metalBackend
when defined(computeCuda):
  import nim_cuda_compute/backend as cudaBackend

proc axpy(a: float32, x: openArray[float32], y: var openArray[float32],
          i: ThreadIndex) {.deviceKernel.} =
  y[i] = a * x[i] + y[i]

proc mixed(a: float32, x: openArray[float32], k: int32, flag: bool, n: uint32,
           y: var openArray[float32], i: ThreadIndex) {.deviceKernel.} =
  ## Scalars and buffers interleaved: the slots follow the declaration, not buffers first.
  if flag:
    y[i] = a * x[i] + float32(k) + float32(n)
  else:
    y[i] = x[i]

proc reluRecorded(x: openArray[float32], y: var openArray[float32],
                  drops: var openArray[NanFlag], word: NanWord, i: ThreadIndex) {.deviceKernel.} =
  y[i] = max(x[i], 0'f32)

proc positions(o: var openArray[int32], l: Layout, i: ThreadIndex) {.deviceKernel.} =
  o[i] = int32(l.at(i))

proc addBase(base: int32, x: openArray[int32], y: var openArray[int32],
             i: ThreadIndex) {.deviceKernel.} =
  y[i] = x[i] + base

# --- helpers --------------------------------------------------------------

proc lcg(state: var uint64): float32 =
  state = state * 6364136223846793005'u64 + 1442695040888963407'u64
  float32(float64(state shr 11) / float64(1'u64 shl 53) * 200.0 - 100.0)

proc randoms(n: int, seed: uint64): seq[float32] =
  var s = seed
  for _ in 0 ..< n: result.add lcg(s)

proc bytesOf[T](values: openArray[T]): seq[byte] =
  result = newSeq[byte](values.len * sizeof(T))
  for i, v in values:
    var x = v
    copyMem(addr result[i * sizeof(T)], addr x, sizeof(T))

proc upload(dev: Device, dtype: DType, values: openArray[float32]): View =
  result = newView(dev, dtype, [values.len]).get
  check writeBytes(result.buffer, 0, bytesOf(values)).isOk

proc contents(v: View): seq[byte] = readBytes(v.buffer, v.offset, v.numel * dtypeSize(v.dtype)).get

proc blank(dev: Device, dtype: DType, n: int): View = newView(dev, dtype, [n]).get

var calls {.threadvar.}: int
var seenThreads {.threadvar.}: uint32
var seenArgs {.threadvar.}: int

proc recordKernel(dev: Device, src: KernelSource, args: openArray[KernelArg],
                  threads: uint32): Result[void, ComputeError] {.nimcall, raises: [], gcsafe.} =
  inc calls
  seenThreads = threads
  seenArgs = args.len
  ok()

proc recordingDevice(): Device =
  ## A CPU device that has the entry and only records that it was reached.
  result = newCpuDevice()
  result.backend.kernel = recordKernel
  calls = 0

proc axpyArgs(dev: Device, n: int): seq[KernelArg] =
  @[kernelArg(2.5'f32), kernelArg(upload(dev, dtFloat32, randoms(n, 1))),
    kernelArg(upload(dev, dtFloat32, randoms(n, 2)))]

proc deviceNames(): seq[string] =
  ## The devices of this build that compile a source.
  for name in compiledDevices():
    if name in ["metal", "cuda"]: result.add name

suite "launching a kernel from its source":

  test "given a CPU device, when a valid kernel is launched, then it is unsupported":
    # SPEC: COMPUTE-KL-01
    let dev = selectDevice("cpu").get
    let r = launchKernel(dev, kernelSourceOf(axpy), axpyArgs(dev, 8), 8)
    check r.isErr
    check r.error.kind == cekUnsupported

  test "given a device with the entry, when a valid kernel is launched, then it is reached once with the args and the thread count":
    # SPEC: COMPUTE-KL-02
    let dev = recordingDevice()
    check launchKernel(dev, kernelSourceOf(axpy), axpyArgs(dev, 8), 8).isOk
    check calls == 1
    check seenThreads == 8
    check seenArgs == 3   # kg_count is bound by the device, not passed

  test "given zero threads, when launched, then nothing runs and it is ok":
    # SPEC: COMPUTE-KL-02
    let dev = recordingDevice()
    check launchKernel(dev, kernelSourceOf(axpy), axpyArgs(dev, 8), 0).isOk
    check calls == 0

  test "given the wrong number of args, when launched, then cekShape and the device is not reached":
    # SPEC: COMPUTE-KL-02
    let dev = recordingDevice()
    let args = axpyArgs(dev, 8)
    check launchKernel(dev, kernelSourceOf(axpy), args[0 .. 1], 8).error.kind == cekShape
    check launchKernel(dev, kernelSourceOf(axpy), args & args[0], 8).error.kind == cekShape
    check calls == 0

  test "given threads below 0 or above uint32, when launched, then cekShape":
    # SPEC: COMPUTE-KL-02
    let dev = recordingDevice()
    let args = axpyArgs(dev, 8)
    check launchKernel(dev, kernelSourceOf(axpy), args, -1).error.kind == cekShape
    check launchKernel(dev, kernelSourceOf(axpy), args, int(high(uint32)) + 1).error.kind == cekShape
    check calls == 0

  test "given a source of 256 KiB plus one byte, when launched, then cekShape; at 256 KiB it is taken":
    # SPEC: COMPUTE-KL-02
    let dev = recordingDevice()
    let args = axpyArgs(dev, 8)
    var src = kernelSourceOf(axpy)
    src.metal = "/" & repeat('x', 256 * 1024 - 1)
    src.cuda = src.metal
    check launchKernel(dev, src, args, 8).isOk
    src.metal.add 'x'
    check launchKernel(dev, src, args, 8).error.kind == cekShape
    src.metal = "// ok"
    src.cuda.add 'x'
    check launchKernel(dev, src, args, 8).error.kind == cekShape
    check calls == 1

  test "given arguments of the wrong type, when launched, then cekDtype":
    # SPEC: COMPUTE-KL-02
    let dev = recordingDevice()
    let x = upload(dev, dtFloat32, randoms(8, 1))
    let y = upload(dev, dtFloat32, randoms(8, 2))
    let ints = blank(dev, dtInt32, 8)
    # a scalar of another type, a view where a scalar goes, a scalar where a buffer goes
    check launchKernel(dev, kernelSourceOf(axpy), [kernelArg(2'i32), kernelArg(x), kernelArg(y)], 8).error.kind == cekDtype
    check launchKernel(dev, kernelSourceOf(axpy), [kernelArg(x), kernelArg(x), kernelArg(y)], 8).error.kind == cekDtype
    check launchKernel(dev, kernelSourceOf(axpy), [kernelArg(2.5'f32), kernelArg(1.0'f32), kernelArg(y)], 8).error.kind == cekDtype
    # a view of another element type
    check launchKernel(dev, kernelSourceOf(axpy), [kernelArg(2.5'f32), kernelArg(ints), kernelArg(y)], 8).error.kind == cekDtype
    check launchKernel(dev, kernelSourceOf(mixed),
      [kernelArg(1'f32), kernelArg(x), kernelArg(1'i32), kernelArg(1'u32), kernelArg(1'u32), kernelArg(y)], 8
      ).error.kind == cekDtype   # a uint32 where the bool goes
    check calls == 0

  test "given a view that is not contiguous, when launched, then cekShape":
    # SPEC: COMPUTE-KL-02
    let dev = recordingDevice()
    let x = upload(dev, dtFloat32, randoms(16, 1))
    let y = upload(dev, dtFloat32, randoms(8, 2))
    let every2nd = viewOf(x.buffer, dtFloat32, [8], [2]).get
    let broadcast = viewOf(y.buffer, dtFloat32, [8], [0]).get
    check launchKernel(dev, kernelSourceOf(axpy), [kernelArg(2.5'f32), kernelArg(every2nd), kernelArg(y)], 8).error.kind == cekShape
    check launchKernel(dev, kernelSourceOf(axpy), [kernelArg(2.5'f32), kernelArg(x), kernelArg(broadcast)], 8).error.kind == cekShape
    check calls == 0

  test "given a view at an offset that is not a multiple of its element size, when launched, then cekShape":
    # SPEC: COMPUTE-KL-02
    # A misaligned offset reaches the device API, which refuses it or reads the wrong bytes.
    let dev = recordingDevice()
    let x = upload(dev, dtFloat32, randoms(16, 1))
    let y = upload(dev, dtFloat32, randoms(8, 2))
    let odd = viewOf(x.buffer, dtFloat32, [4], offset = 2).get
    check launchKernel(dev, kernelSourceOf(axpy), [kernelArg(2.5'f32), kernelArg(odd), kernelArg(y)], 4).error.kind == cekShape
    check calls == 0

  test "given a view at an element offset, when launched, then it is taken":
    # SPEC: COMPUTE-KL-02
    let dev = recordingDevice()
    let x = upload(dev, dtFloat32, randoms(16, 1))
    let y = upload(dev, dtFloat32, randoms(8, 2))
    let tail = viewOf(x.buffer, dtFloat32, [8], offset = 32).get
    check launchKernel(dev, kernelSourceOf(axpy), [kernelArg(2.5'f32), kernelArg(tail), kernelArg(y)], 8).isOk
    check calls == 1

  test "given a view on another device, when launched, then cekDevice":
    # SPEC: COMPUTE-KL-02
    let dev = recordingDevice()
    let other = newCpuDevice()
    let x = upload(other, dtFloat32, randoms(8, 1))
    let y = upload(dev, dtFloat32, randoms(8, 2))
    check launchKernel(dev, kernelSourceOf(axpy), [kernelArg(2.5'f32), kernelArg(x), kernelArg(y)], 8).error.kind == cekDevice
    check calls == 0

  test "given a kernel that records dropped NaN or takes a layout, when launched, then it is unsupported":
    # SPEC: COMPUTE-KL-02
    let dev = recordingDevice()
    # genuine kernels: the generator's own NaN record and word, and its layout
    let x = upload(dev, dtFloat32, randoms(8, 1))
    let y = upload(dev, dtFloat32, randoms(8, 2))
    let record = blank(dev, dtUInt32, 4)
    let r = launchKernel(dev, kernelSourceOf(reluRecorded),
      [kernelArg(x), kernelArg(y), kernelArg(record), kernelArg(0'i32)], 8)
    check r.isErr
    check r.error.kind == cekUnsupported
    let l = launchKernel(dev, kernelSourceOf(positions), [kernelArg(blank(dev, dtInt32, 8))], 8)
    check l.isErr
    check l.error.kind == cekUnsupported
    # a parameter kind or type this package does not know is refused as well
    var odd = kernelSourceOf(axpy)
    odd.params[0].elem = lsOther
    check launchKernel(dev, odd, axpyArgs(dev, 8), 8).error.kind == cekUnsupported
    check calls == 0

  test "given a generated kernel, when its params are read, then they carry the generator's order, kinds, types and slots":
    # SPEC: COMPUTE-KL-02
    let ps = kernelSourceOf(mixed).params
    check ps.len == 7
    check ps[0].kind == lpScalar and ps[0].elem == lsFloat32 and ps[0].slot == 0
    check ps[1].kind == lpBuffer and ps[1].elem == lsFloat32 and not ps[1].writable and ps[1].slot == 1
    check ps[2].kind == lpScalar and ps[2].elem == lsInt32 and ps[2].slot == 2
    check ps[3].kind == lpScalar and ps[3].elem == lsBool and ps[3].slot == 3
    check ps[4].kind == lpScalar and ps[4].elem == lsUInt32 and ps[4].slot == 4
    check ps[5].kind == lpBuffer and ps[5].writable and ps[5].slot == 5
    check ps[6].kind == lpCount and ps[6].elem == lsUInt32 and ps[6].slot == 6

  test "given an error kind past the others, then it is cekRefused, appended last":
    # SPEC: COMPUTE-KL-02
    check ord(cekRefused) == ord(cekBackend) + 1
    check $computeErr(cekRefused, "no") == "cekRefused: no"

  test "given the kind of a connection that did not answer, then it is cekConnection, appended after cekRefused":
    # SPEC: COMPUTE-ER-01
    check ord(cekConnection) == ord(cekRefused) + 1
    check $computeErr(cekConnection, "gone") == "cekConnection: gone"

  test "given a Metal or CUDA device, when axpy runs from its source, then y equals the CPU run of the same body bit for bit":
    # SPEC: COMPUTE-KL-03
    if deviceNames().len == 0:
      skip()   # this build compiles in no device that takes a source (nim testMetal, nim testCuda)
    else:
      for name in deviceNames():
        let dev = selectDevice(name).get
        for n in [1, 7, 256, 1000, 4097]:
          let (a, xs, ys) = (2.5'f32, randoms(n, 1), randoms(n, 2))
          var want = ys
          for i in threadIndices(n): axpy(a, xs, want, i)
          let y = upload(dev, dtFloat32, ys)
          let args = [kernelArg(a), kernelArg(upload(dev, dtFloat32, xs)), kernelArg(y)]
          check launchKernel(dev, kernelSourceOf(axpy), args, n).isOk
          check sync(dev).isOk
          check contents(y) == bytesOf(want)

  test "given scalars between the buffers and a view at an offset, when mixed runs, then every argument reaches its slot and y equals the CPU run":
    # SPEC: COMPUTE-KL-03
    if deviceNames().len == 0:
      skip()
    else:
      for name in deviceNames():
        let dev = selectDevice(name).get
        let n = 300
        let (xs, ys) = (randoms(n + 16, 3), randoms(n + 16, 4))
        for flag in [true, false]:
          var want = ys[8 ..< 8 + n]
          for i in threadIndices(n): mixed(1.5'f32, xs[8 ..< 8 + n], -7'i32, flag, 11'u32, want, i)
          let xv = upload(dev, dtFloat32, xs)
          let yv = upload(dev, dtFloat32, ys)
          let xo = viewOf(xv.buffer, dtFloat32, [n], offset = 8 * 4).get
          let yo = viewOf(yv.buffer, dtFloat32, [n], offset = 8 * 4).get
          let args = [kernelArg(1.5'f32), kernelArg(xo), kernelArg(-7'i32), kernelArg(flag),
                      kernelArg(11'u32), kernelArg(yo)]
          check launchKernel(dev, kernelSourceOf(mixed), args, n).isOk
          check sync(dev).isOk
          check contents(yo) == bytesOf(want)
          # the elements outside the window are untouched
          check contents(yv)[0 ..< 32] == bytesOf(ys[0 ..< 8])
          check contents(yv)[(8 + n) * 4 .. ^1] == bytesOf(ys[8 + n .. ^1])

  test "given an int32 kernel, when addBase runs, then y holds x plus base":
    # SPEC: COMPUTE-KL-03
    if deviceNames().len == 0:
      skip()
    else:
      for name in deviceNames():
        let dev = selectDevice(name).get
        var xs = newSeq[int32](513)
        for i in 0 ..< 513: xs[i] = int32(i * 7 - 1000)
        let x = newView(dev, dtInt32, [513]).get
        check writeBytes(x.buffer, 0, bytesOf(xs)).isOk
        let y = blank(dev, dtInt32, 513)
        check launchKernel(dev, kernelSourceOf(addBase), [kernelArg(-100'i32), kernelArg(x), kernelArg(y)], 513).isOk
        check sync(dev).isOk
        var want = xs
        for i in 0 ..< 513: want[i] = xs[i] - 100'i32
        check contents(y) == bytesOf(want)

  test "given a source that does not compile, when launched, then cekBackend carries the compiler's text and the device still works":
    # SPEC: COMPUTE-KL-05
    if deviceNames().len == 0:
      skip()
    else:
      for name in deviceNames():
        let dev = selectDevice(name).get
        var src = kernelSourceOf(axpy)
        src.metal = "this is not MSL"
        src.cuda = "this is not CUDA"
        let r = launchKernel(dev, src, axpyArgs(dev, 8), 8)
        check r.isErr
        check r.error.kind == cekBackend
        check r.error.msg.len > 0
        check launchKernel(dev, kernelSourceOf(axpy), axpyArgs(dev, 8), 8).isOk
        check sync(dev).isOk

  test "given the same source launched twice, when counted, then it compiled once; after 65 sources the oldest is compiled again":
    # SPEC: COMPUTE-KL-04
    if deviceNames().len == 0:
      skip()
    else:
      for name in deviceNames():
        let dev = selectDevice(name).get
        proc compiles(): int =
          when defined(computeMetal):
            if name == "metal": return metalBackend.pipelineStats(dev).sourceCompiles
          when defined(computeCuda):
            if name == "cuda": return cudaBackend.kernelStats(dev).sourceCompiles
          -1
        proc variant(k: int): KernelSource =
          ## The same kernel with a comment that makes it a different source.
          result = kernelSourceOf(axpy)
          result.metal = "// source " & $k & "\n" & result.metal
          result.cuda = "// source " & $k & "\n" & result.cuda
        let args = axpyArgs(dev, 64)
        let base = compiles()
        check launchKernel(dev, variant(0), args, 64).isOk
        check launchKernel(dev, variant(0), args, 64).isOk
        check compiles() == base + 1
        for k in 1 .. 64:   # 65 distinct sources in all: variant(0) is the oldest
          check launchKernel(dev, variant(k), args, 64).isOk
        check compiles() == base + 65
        check launchKernel(dev, variant(64), args, 64).isOk   # the newest is still held
        check compiles() == base + 65
        check launchKernel(dev, variant(0), args, 64).isOk    # the oldest was dropped
        check compiles() == base + 66
        check sync(dev).isOk
