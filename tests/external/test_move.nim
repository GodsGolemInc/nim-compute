## E tests of moving live buffers to another device at a boundary (COMPUTE-29
## to 32, which hold MV-1 to MV-7). Two CPU devices stand for two devices: each is its own
## `Device`, and `ops` refuses to mix their views as it refuses to mix any two devices'. A device the host cannot see, a device
## whose sync fails and one that runs out of memory part way are CPU devices with that field or
## backend entry replaced.

import std/[unittest, sequtils]
import compute
import compute/cpu/backend as cpuBackend

proc bytesOf(n: int, seed: int): seq[byte] =
  ## Every byte value, NaN payloads in float32 included, in some order.
  for i in 0 ..< n: result.add byte((i * 37 + seed * 11) and 0xff)

proc filled(dev: Device, dtype: DType, dims: openArray[int], seed: int): View =
  let v = newView(dev, dtype, dims).get
  check writeBytes(v.buffer, 0, bytesOf(v.buffer.byteLen, seed)).isOk
  v

proc contents(v: View): seq[byte] = readBytes(v.buffer, 0, v.buffer.byteLen).get

proc float32s(values: openArray[float32]): seq[byte] =
  result = newSeq[byte](values.len * 4)
  if values.len > 0: copyMem(addr result[0], unsafeAddr values[0], result.len)

proc failingSync(dev: Device): Result[void, ComputeError] {.nimcall, raises: [], gcsafe.} =
  err(computeErr(cekBackend, "the queue is gone"))

var allocsLeft {.threadvar.}: int
var cpuAlloc {.threadvar.}: AllocProc
  ## Taken once: every CPU device also allocates its record of dropped NaN, which would count
  ## among the live buffers the tests compare.
cpuAlloc = newCpuDevice().backend.alloc

proc allocUntilFull(dev: Device, bytes: int): Result[pointer, ComputeError] {.nimcall, raises: [], gcsafe.} =
  ## The CPU's allocation for the first `allocsLeft` calls, out of memory after.
  if allocsLeft <= 0: return err(computeErr(cekOutOfMemory, "full"))
  dec allocsLeft
  cpuAlloc(dev, bytes)

suite "moving live buffers to another device":

  test "given views on one device, when they are moved, then their buffers are the same refs on the other device, and an operation on the views runs there":
    # SPEC: COMPUTE-29
    let a = newCpuDevice()
    let b = newCpuDevice()
    let x = newView(a, dtFloat32, [3]).get
    check writeBytes(x.buffer, 0, float32s([1'f32, -2, 3])).isOk
    let y = newView(a, dtFloat32, [3]).get
    let held = x.buffer
    check moveTo([x, y], b).isOk
    check x.buffer == held
    check x.device == b
    check y.device == b
    check unary(uoNeg, x, y).isOk
    check contents(y) == float32s([-1'f32, 2, -3])

  test "given two views on one buffer, when both are moved, then the buffer is moved once and both still see it":
    # SPEC: COMPUTE-29
    let a = newCpuDevice()
    let b = newCpuDevice()
    let whole = filled(a, dtFloat32, [4], 1)
    let half = viewOf(whole.buffer, dtFloat32, [2], offset = 8).get
    let before = liveBuffers()
    check moveTo([whole, half], b).isOk
    check liveBuffers() == before
    check half.buffer == whole.buffer
    check half.device == b

  test "given a device whose sync fails, when its views are moved, then that error comes back and nothing moved":
    # SPEC: COMPUTE-30
    let a = newCpuDevice()
    let b = newCpuDevice()
    let x = filled(a, dtFloat32, [8], 2)
    let expected = contents(x)
    a.backend.sync = failingSync
    let moved = moveTo([x], b)
    check moved.isErr
    check moved.error.kind == cekBackend
    check moved.error.msg == "the queue is gone"
    check x.device == a
    a.backend.sync = newCpuDevice().backend.sync
    check contents(x) == expected

  test "given a destination that runs out of memory part way, when views are moved, then every buffer stays where it was, unchanged, and what was taken there is given back":
    # SPEC: COMPUTE-30
    let a = newCpuDevice()
    let b = newCpuDevice()
    let views = @[filled(a, dtFloat32, [16], 3), filled(a, dtFloat64, [5], 4),
                  filled(a, dtFloat32, [7], 5)]
    let expected = views.mapIt(contents(it))
    let before = liveBuffers()
    allocsLeft = 2
    b.backend.alloc = allocUntilFull
    let moved = moveTo(views, b)
    check moved.isErr
    check moved.error.kind == cekOutOfMemory
    check liveBuffers() == before
    for i, v in views:
      check v.device == a
      check contents(v) == expected[i]

  test "given views of every byte value, when they are moved, then the bytes on the other device are the bytes they were":
    # SPEC: COMPUTE-29
    let a = newCpuDevice()
    let b = newCpuDevice()
    let views = @[filled(a, dtFloat32, [64], 6), filled(a, dtFloat64, [33], 7),
                  filled(a, dtFloat32, [9], 8)]
    let expected = views.mapIt(contents(it))
    check moveTo(views, b).isOk
    for i, v in views:
      check v.device == b
      check v.dtype == [dtFloat32, dtFloat64, dtFloat32][i]
      check contents(v) == expected[i]

  test "given a view that was not moved, when it meets a moved one in an operation, then the operation refuses with cekDevice and nothing is copied":
    # SPEC: COMPUTE-29
    let a = newCpuDevice()
    let b = newCpuDevice()
    let moved = filled(a, dtFloat32, [4], 9)
    let left = filled(a, dtFloat32, [4], 10)
    let output = newView(b, dtFloat32, [4]).get
    let leftBytes = contents(left)
    check moveTo([moved], b).isOk
    check left.device == a
    let r = binary(boAdd, moved, left, output)
    check r.isErr
    check r.error.kind == cekDevice
    check contents(left) == leftBytes
    check contents(output) == newSeq[byte](16)

  test "given devices the host cannot see, when views are moved between them, then the bytes copied are counted on both, as any other copy":
    # SPEC: COMPUTE-31
    let a = newCpuDevice()
    let b = newCpuDevice()
    a.caps.hostVisible = false
    b.caps.hostVisible = false
    let x = filled(a, dtFloat32, [10], 11)
    let y = filled(a, dtFloat64, [3], 12)
    let fromA = a.stats
    let fromB = b.stats
    check moveTo([x, y], b).isOk
    check a.stats.toHost == fromA.toHost + 2
    check a.stats.bytesToHost == fromA.bytesToHost + 40 + 24
    check b.stats.toDevice == fromB.toDevice + 2
    check b.stats.bytesToDevice == fromB.bytesToDevice + 40 + 24

  test "given a destination without a dtype of one of the views, when they are moved, then it refuses with cekDtype before anything moves":
    # SPEC: COMPUTE-32
    let a = newCpuDevice()
    let b = newCpuDevice()
    b.caps.dtypes = {dtFloat32}
    let x = filled(a, dtFloat32, [4], 13)
    let y = filled(a, dtFloat64, [4], 14)
    let before = liveBuffers()
    let moved = moveTo([x, y], b)
    check moved.isErr
    check moved.error.kind == cekDtype
    check moved.error.msg == "moveTo: float64 is not taken on cpu"
    check x.device == a
    check y.device == a
    check liveBuffers() == before

suite "moving between each pair of the devices this build compiled in":

  # Built with `nim testMetal` (or testCuda) this covers the GPU in both directions; the CPU
  # build has only the CPU, and a pair of one device moves nothing.
  var devices: seq[Device]
  for name in compiledDevices(): devices.add selectDevice(name).get

  for src in devices:
    for dst in devices:
      if src == dst: continue
      test "given views on " & src.caps.name & ", when they are moved to " & dst.caps.name &
           ", then the same bytes are there and an operation on them gives what it gave before":
        # SPEC: COMPUTE-29
        let x = newView(src, dtFloat32, [5]).get
        check writeBytes(x.buffer, 0, float32s([0.5'f32, -1, 2, -4, 8])).isOk
        let y = newView(src, dtFloat32, [5]).get
        check unary(uoSquare, x, y).isOk
        let before = contents(y)
        check moveTo([x, y], dst).isOk
        check x.device == dst
        check contents(x) == float32s([0.5'f32, -1, 2, -4, 8])
        check unary(uoSquare, x, y).isOk
        check contents(y) == before
