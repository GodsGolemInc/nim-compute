## One 32-lane group per row. No warp/wave size assumption.
const q4kGpuSource* = """
#ifdef __METAL_VERSION__
kernel void k_gemv_q4k(device const uchar * w [[buffer(0)]],
                       device const float * x [[buffer(1)]], device float * y [[buffer(2)]],
                       constant int & blocks [[buffer(3)]], constant int & silu [[buffer(4)]],
                       uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
    int row = int(tg.x);
    threadgroup float sums[32];
#else
// Convert binary16 with arithmetic on exact powers of two, including subnormals.
__device__ inline float q4k_fp16(unsigned int h) {
    unsigned int e = (h >> 10) & 31, m = h & 1023;
    unsigned int bits = (h & 32768) << 16;
    if (e == 0 && m != 0) {
        float val = float(m) * 5.9604644775390625e-8f;
        return (h & 32768) ? -val : val;
    }
    return __uint_as_float(bits | ((e == 31 ? 255 : e ? e + 112 : 0) << 23) | (m << 13));
}
extern "C" __global__ void k_gemv_q4k(const unsigned char * w, const float * x,
                                      float * y, int blocks, int silu) {
    int row = blockIdx.x, lane = threadIdx.x;
    __shared__ float sums[32];
#endif
    float sum = 0.0f;
    for (int b = 0; b < blocks; ++b) {
        int base = 144*(row*blocks + b);
#ifdef __METAL_VERSION__
        float d = float(as_type<half>(ushort(w[base] | (w[base+1] << 8))));
        float dm = float(as_type<half>(ushort(w[base+2] | (w[base+3] << 8))));
#else
        float d = q4k_fp16(w[base] | (w[base+1] << 8));
        float dm = q4k_fp16(w[base+2] | (w[base+3] << 8));
#endif
        for (int g = 0; g < 8; ++g) {
            int i = base + 4 + (g & 3);
            int sc = g < 4 ? w[i] & 63 : (w[i+8] & 15) | ((w[i] >> 6) << 4);
            int mn = g < 4 ? w[i+4] & 63 : (w[i+8] >> 4) | ((w[i+4] >> 6) << 4);
            int q = (w[base+16+32*(g/2)+lane] >> (4*(g&1))) & 15;
            sum += (d*float(sc)*float(q) - dm*float(mn))*x[b*256+32*g+lane];
        }
    }
    sums[lane] = sum;
    for (int step = 16; step; step >>= 1) {
#ifdef __METAL_VERSION__
        threadgroup_barrier(mem_flags::mem_threadgroup);
#else
        __syncthreads();
#endif
        if (lane < step) sums[lane] += sums[lane+step];
    }
    if (lane == 0) {
#ifdef __METAL_VERSION__
        y[row] = silu ? sums[0]/(1.0f+precise::exp(-sums[0])) : sums[0];
#else
        y[row] = silu ? sums[0]/(1.0f+expf(-sums[0])) : sums[0];
#endif
    }
}
"""
