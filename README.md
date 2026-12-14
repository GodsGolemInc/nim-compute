# nim-compute

One meaning per tensor operation across devices: the device, buffer and view types, the operation
set with its CPU reference, device selection, and the conformance tests every backend must pass.

```nim
import compute

let device = selectDevice("auto")   # a Result: the first compiled-in device that opens
```

- "cpu" is always there. "metal" is compiled in with -d:computeMetal (nim-metal-compute) and
  "cuda" with -d:computeCuda (nim-cuda-compute). Any other name than "auto" opens that device or
  fails; it never falls back to another.
- A backend that lacks an operation answers with the error cekUnsupported.

The packages named in nim.cfg are looked for beside this repository. nim.cfg does not travel to a
consumer, so a package that imports compute needs the same paths in its own nim.cfg.

```sh
nim test        # the CPU
nim testMetal   # also on a Metal device
nim testCuda    # also on an NVIDIA GPU
```

Apache-2.0.
