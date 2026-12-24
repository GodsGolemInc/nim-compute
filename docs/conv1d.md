# Dense temporal convolution

`import compute` exposes `conv1d(x, w, y, dilation=1, leftPad=0, bias=none(View), residual=none(View))` and `transposedConv1d(x, w, y, stride, bias=none(View), residual=none(View))`.

- Input is contiguous [input channels, time], weights [output channels, input channels, taps], output [output channels, output time]. The last axis is contiguous. FP16 and FP32 weights are supported. Other tensors and accumulation are FP32. A single call processes one sequence.
- Ordinary convolution uses input time j - leftPad + tap * dilation. Missing samples to the left are zero. Output length is T + leftPad - (K-1) * dilation. Supply 0 through (K-1) * dilation for leftPad. With explicit streaming history concatenated to each input channel, leave leftPad at zero.
- Transposed convolution sums each sample's contributions to j * stride + tap. It returns the entire (T-1) * stride + K samples. For streaming, add the previous tail before emitting the prefix and retaining the new tail. Apply bias once after overlap-add.
- Optional bias has one value per output channel. Residual has the same dimensions as the output. Both additions are fused. The output buffer must be distinct from every input buffer. Nonzero aligned offsets are supported. No im2col workspace is allocated.
- This operation mixes channels. The existing causalConv1d is depthwise with a different layout.

Run `nim c -r tests/external/test_dense_conv.nim cpu` or build with -d:computeCuda, -d:computeMetal or -d:computeVulkan and pass the corresponding device name. Use `nim testRocmConv` for HIP. The first 56 cases cover FP16 and FP32, boundaries, offsets, dilation, transpose strides, tails and fused outputs. The microbenchmark in tests/bench_conv1d.nim uses four DAC shapes and reports a median after one warmup. Hardware testing of HIP remains pending.

## SnakeBeta before pointwise convolution

Use `snakeBeta(x, alpha, invBeta, activated, bias = none(View))` on contiguous FP32 tensors shaped [channels, time]. Supply precomputed alpha and inverse beta as [channels] vectors. The optional input bias is also [channels]. Each output is z + sin(alpha × z)² × invBeta, with z equal to the input plus the optional bias. Use a separate output buffer. Pass activated directly to conv1d on the same device. The convolution's own bias is applied after the projection.

The dense convolution test also checks the chained result against a scalar reference with and without activation bias. It uses nonzero offsets and a time axis of 131 samples. The mixed absolute and relative tolerance allows for device implementations of sine. The chain passed on CPU, Metal, CUDA and Pixel 6 Vulkan. HIP hardware verification remains open.

Another 50 FP32 transposed convolution cases cover the Vulkan two-tap specialization with and without fused bias and residual. Input lengths 4, 5, 6, 7 and 32 exercise the final overlap and partial tiles. All 106 cases passed on CPU and Pixel 6 Vulkan.
