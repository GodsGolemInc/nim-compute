## Which device a program runs on.
##
## This is the one module that reads the build defines naming a backend
## (`-d:computeMetal`, `-d:computeCuda`, `-d:computeVulkan`, `-d:computeRocm`, `-d:computeRemote`). Code above
## compute passes a name from its configuration ("auto", "cpu", "metal", "cuda", "vulkan",
## "rocm", "remote") and never writes `when defined` itself.
##
## "vulkan" is nim-vulkan-compute: Android's GPUs, and MoltenVK on macOS. "auto"
## tries it after Metal and CUDA, which a machine that has them runs natively.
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
when defined(computeRocm):
  import nim_rocm_compute/backend as rocmBackend
  var rocmDevice {.threadvar.}: Device
when defined(computeVulkan):
  import nim_vulkan_compute/backend as vulkanBackend
when defined(computeRemote):
  import compute_remote/backend as remoteBackend

var cpuDevice {.threadvar.}: Device
when defined(computeMetal):
  var metalDevice {.threadvar.}: Device
when defined(computeCuda):
  var cudaDevice {.threadvar.}: Device
when defined(computeVulkan):
  var vulkanDevice {.threadvar.}: Device
when defined(computeRemote):
  var remoteDevice {.threadvar.}: Device

proc compiledDevices*(includePartial = false): seq[string] {.raises: [].} =
  ## Names this build can open. Partial ROCm devices require explicit selection.
  when defined(computeRemote): result.add "remote"
  when defined(computeCuda): result.add "cuda"
  when defined(computeMetal): result.add "metal"
  when defined(computeVulkan): result.add "vulkan"
  when defined(computeRocm):
    if includePartial: result.add "rocm"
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
  of "rocm":
    when defined(computeRocm):
      if rocmDevice.isNil: rocmDevice = ? newRocmDevice()
      return ok(rocmDevice)
  of "vulkan":
    when defined(computeVulkan):
      if vulkanDevice.isNil: vulkanDevice = ? newVulkanDevice()
      return ok(vulkanDevice)
  of "remote":
    when defined(computeRemote):
      if remoteDevice.isNil: remoteDevice = ? newRemoteDevice()
      return ok(remoteDevice)
  else: discard
  err(computeErr(cekDevice, "device " & name.escape & " is not compiled in; this build has " &
    compiledDevices(includePartial=true).join(", ")))

proc selectDevice*(name: string): Result[Device, ComputeError] {.raises: [].} =
  ## "auto" opens the first compiled-in device that opens, trying them in
  ## `compiledDevices` order; the CPU always opens. Any other name opens that
  ## device or fails with `cekDevice`, never falling back to another.
  if name == "auto":
    for candidate in compiledDevices():
      let dev = open(candidate)
      if dev.isOk: return dev
  open(name)
