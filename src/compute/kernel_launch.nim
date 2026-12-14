## What a device needs to run a kernel source: the arguments
## `ops.launchKernel` checked, each put at the slot its param names, and `kg_count` bound to
## the thread count. Metal and CUDA bind from the same list, so the order of the arguments
## is read from the params in one place.

import ./device

type
  BoundArg* = object
    ## One argument at its position in the kernel's parameter list (Metal `[[buffer(slot)]]`,
    ## the CUDA parameter position).
    slot*: int
    case isBuffer*: bool
    of true:
      buffer*: Buffer
      offset*: int       ## bytes from the start of the buffer
    of false:
      bytes*: array[4, byte]   ## the scalar as the device reads it
      size*: int               ## 1 for a bool, 4 for the rest

proc scalar(slot: int, value: array[4, byte], size: int): BoundArg {.raises: [].} =
  BoundArg(isBuffer: false, slot: slot, bytes: value, size: size)

proc bindKernelArgs*(src: KernelSource, args: openArray[KernelArg], threads: uint32
                    ): seq[BoundArg] {.raises: [].} =
  ## `args` are the params without `kg_count`, in order (`ops.launchKernel` has checked their
  ## number and types); `kg_count` is `threads`. A bound argument for every param, in the
  ## order of the params.
  var next = 0
  for p in src.params:
    if p.kind == lpCount:
      var raw: array[4, byte]
      copyMem(addr raw[0], addr threads, 4)
      result.add scalar(p.slot, raw, 4)
      continue
    let a = args[next]
    inc next
    case a.kind
    of kaView:
      result.add BoundArg(isBuffer: true, slot: p.slot, buffer: a.view.buffer, offset: a.view.offset)
    of kaFloat32:
      var raw: array[4, byte]
      var x = a.f32
      copyMem(addr raw[0], addr x, 4)
      result.add scalar(p.slot, raw, 4)
    of kaInt32:
      var raw: array[4, byte]
      var x = a.i32
      copyMem(addr raw[0], addr x, 4)
      result.add scalar(p.slot, raw, 4)
    of kaUInt32:
      var raw: array[4, byte]
      var x = a.u32
      copyMem(addr raw[0], addr x, 4)
      result.add scalar(p.slot, raw, 4)
    of kaBool:
      var raw: array[4, byte]
      raw[0] = if a.flag: 1'u8 else: 0'u8
      result.add scalar(p.slot, raw, 1)
