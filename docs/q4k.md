# Q4_K matrix-vector projection

Import `compute`. Use `gemvQ4K(weights, x, y, rows, cols, silu = true)` to project and apply SiLU in one dispatch. Omit the last argument for a linear projection. Use the fused form only where the model already calls for SiLU immediately after the projection.

- Weights use row-major GGML Q4_K, 144 bytes per 256 elements. This operation accepts a single Q4_K tensor. A Q4_K_M file can also contain other tensor types.
- Supply positive dimensions with cols divisible by 256. Allocate exactly rows * (cols / 256) * 144 bytes for weights, cols * 4 for x and rows * 4 for y. The FP32 vectors are contiguous. Output must be separate.
- The caller allocates all buffers on one device. Keep the weights resident across calls. Use readBytes or sync before host access. GPU reduction order may change rounding compared with the CPU reference.
- Check `dev.backend.gemvQ4K.isNil` to detect unsupported devices. No CPU fallback is inserted.
- The CUDA, HIP and Metal variants share the source in src/compute/q4k_gpu.nim. Vulkan uses GLSL. All GPU variants use a 32-thread group per output row with a barrier between reduction steps.

## Test commands

Run from nim-compute, on each relevant host.

```sh
nim c -r tests/external/test_q4k.nim cpu
nim c -r -d:computeMetal tests/external/test_q4k.nim metal
nim c -r -d:computeCuda tests/external/test_q4k.nim cuda
nim c -r -d:computeVulkan tests/external/test_q4k.nim vulkan
nim testRocmQ4K
```

The test independently packs integer weights, scales and minima and builds an uncompressed reference. It checks both epilogues, invalid dimensions, incompatible devices, unsupported backends and output aliasing. CPU, Metal, CUDA and Android Vulkan passed. ROCm needs a hardware run.

With `-d:computeRocm` use `selectDevice("rocm")` explicitly. The projection and convolution HIP backend is listed by `compiledDevices(includePartial=true)` and excluded from automatic selection. It needs the HIP runtime and HIPRTC. Keep the same current HIP device on the calling thread throughout the buffer lifetime.
