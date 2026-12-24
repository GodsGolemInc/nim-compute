# nim-compute

One meaning per tensor operation across devices: the device, buffer and view types, the operation
set with its CPU reference, device selection, and the conformance tests every backend must pass.

```nim
import compute

let device = selectDevice("auto")   # a Result: the first compiled-in device that opens
```

- "cpu" is always there. "metal" is compiled in with -d:computeMetal (nim-metal-compute),
  "cuda" with -d:computeCuda (nim-cuda-compute), "vulkan" with -d:computeVulkan
  (nim-vulkan-compute) and "rocm" with -d:computeRocm (nim-rocm-compute). Any other name than
  "auto" opens that device or fails; it never falls back to another.
- A backend that lacks an operation answers with the error cekUnsupported.
- docs/conv1d.md describes the dense and transposed temporal convolution and SnakeBeta, and
  docs/q4k.md the Q4_K matrix-vector projection.

The packages named in nim.cfg are looked for beside this repository. nim.cfg does not travel to a
consumer, so a package that imports compute needs the same paths in its own nim.cfg.

```sh
nim test        # the CPU
nim testMetal   # also on a Metal device
nim testCuda    # also on an NVIDIA GPU
nim testVulkan  # also on a Vulkan device (or MoltenVK on macOS)
nim testRocmConv; nim testRocmQ4K   # the convolution and Q4_K tests on an AMD GPU
```

Apache-2.0.
