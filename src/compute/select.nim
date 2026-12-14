## Which device a program runs on.
##
## This is the one module that reads the build defines naming a backend
## (`-d:computeMetal`, `-d:computeCuda`, `-d:computeRemote`). Code above compute
## passes a name from its configuration ("auto", "cpu", "metal", "cuda",
## "remote") and never writes `when defined` itself.
##
## "remote" is a device on another machine (a backend of your own named compute_remote);
## which machine is read by that backend, not here. "auto" tries it first: a
## build only compiles it in to use it.

import std/strutils
import ./device, ./cpu/backend as cpuBackend

when defined(computeMetal):
  import metal_compute/backend as metalBackend
when defined(computeCuda):
  import nim_cuda_compute/backend as cudaBackend
when defined(computeRemote):
  import compute_remote/backend as remoteBackend

var cpuDevice {.threadvar.}: Device
when defined(computeMetal):
  var metalDevice {.threadvar.}: Device
when defined(computeCuda):
  var cudaDevice {.threadvar.}: Device
when defined(computeRemote):
  var remoteDevice {.threadvar.}: Device

proc compiledDevices*(): seq[string] {.raises: [].} =
  ## The device names this build can open, in the order "auto" tries them.
  when defined(computeRemote): result.add "remote"
  when defined(computeCuda): result.add "cuda"
  when defined(computeMetal): result.add "metal"
  result.add "cpu"

proc cpu(): Device =
  if cpuDevice.isNil: cpuDevice = newCpuDevice()
  cpuDevice

proc open(name: string): Result[Device, ComputeError] =
  ## One device per name per thread: opening it twice gives the same device.
  case name
  of "cpu": return ok(cpu())
  of "metal":
    when defined(computeMetal):
      if metalDevice.isNil: metalDevice = ? newMetalDevice()
      return ok(metalDevice)
  of "cuda":
    when defined(computeCuda):
      if cudaDevice.isNil: cudaDevice = ? newCudaDevice()
      return ok(cudaDevice)
  of "remote":
    when defined(computeRemote):
      if remoteDevice.isNil: remoteDevice = ? newRemoteDevice()
      return ok(remoteDevice)
  else: discard
  err(computeErr(cekDevice, "device " & name.escape & " is not compiled in; this build has " &
    compiledDevices().join(", ")))

proc selectDevice*(name: string): Result[Device, ComputeError] {.raises: [].} =
  ## "auto" opens the first compiled-in device that opens, trying them in
  ## `compiledDevices` order; the CPU always opens. Any other name opens that
  ## device or fails with `cekDevice`, never falling back to another.
  if name == "auto":
    for candidate in compiledDevices():
      let dev = open(candidate)
      if dev.isOk: return dev
  open(name)
