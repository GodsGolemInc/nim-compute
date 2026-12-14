## S regression test: a buffer's destructor lets go of the device it holds, so a device whose
## buffers are all gone is collected and its backend state is destroyed. A custom `=destroy`
## does not release the ref fields of its object by itself (Nim 2.4.2, --mm:orc); before the
## fix, one allocated and dropped buffer kept its device alive for the life of the process.

import std/unittest
import compute

type
  CountedStateObj = object of RootObj
    tag: int
  CountedState = ref CountedStateObj

var statesAlive = 0
var memory: int

proc `=destroy`(s: CountedStateObj) {.raises: [].} =
  dec statesAlive

proc fakeAlloc(dev: Device, bytes: int): Result[pointer, ComputeError] {.nimcall, raises: [], gcsafe.} =
  ok(addr memory)

proc fakeFree(dev: Device, handle: pointer, bytes: int) {.nimcall, raises: [], gcsafe.} = discard

proc newFakeDevice(): Device =
  inc statesAlive
  Device(caps: Capabilities(name: "fake"), state: CountedState(tag: 1),
         backend: Backend(alloc: fakeAlloc, free: fakeFree))

suite "a buffer lets go of its device":
  test "Given a device that allocated one buffer When both are dropped Then the device's state is destroyed":
    let before = statesAlive
    block:
      let dev = newFakeDevice()
      let buf = allocBuffer(dev, 16).get
      check buf.device == dev
    GC_fullCollect()
    check statesAlive == before
