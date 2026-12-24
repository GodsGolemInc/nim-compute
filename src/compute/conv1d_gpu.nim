## Dense temporal convolutions. Use the same buffer and parameter order as Conv1dParams.
const conv1dGpuSource* = """
struct SnakeParams { int t, xo, ao, io, yo, bo, useBias; };
#ifdef __METAL_VERSION__
kernel void k_snake_beta(device const float * x [[buffer(0)]], device const float * a [[buffer(1)]],
                         device const float * inv [[buffer(2)]], device float * y [[buffer(3)]],
                         device const float * bias [[buffer(4)]], constant SnakeParams & p [[buffer(5)]],
                         uint3 gid [[thread_position_in_grid]]) {
    int t = gid.x, ch = gid.y;
#else
extern "C" __global__ void k_snake_beta(const float * x, const float * a, const float * inv,
                                        float * y, const float * bias, SnakeParams p) {
    int t = blockIdx.x*128 + threadIdx.x, ch = blockIdx.y;
#endif
    if (t >= p.t) return;
    int idx = ch*p.t+t;
    float z = x[p.xo+idx];
    if (p.useBias) z += bias[p.bo+ch];
#ifdef __METAL_VERSION__
    float s = precise::sin(z*a[p.ao+ch]);
#else
    float s = sinf(z*a[p.ao+ch]);
#endif
    y[p.yo+idx] = z + s*s*inv[p.io+ch];
}
struct DenseConvParams {
    int t, n, ic, oc, k, dilation, left, stride, flags, xo, wo, yo, bo, ro;
};
#ifdef __METAL_VERSION__
kernel void k_dense_conv1d(device const float * x [[buffer(0)]],
                           device const uchar * w [[buffer(1)]], device float * y [[buffer(2)]],
                           device const float * bias [[buffer(3)]], device const float * residual [[buffer(4)]],
                           constant DenseConvParams & p [[buffer(5)]],
                           uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
    int o = int(tg.y)*8 + int(lane)/8, j = int(tg.x)*32 + int(lane%8)*4;
#else
extern "C" __global__ void k_dense_conv1d(const float * x, const unsigned char * w,
        float * y, const float * bias, const float * residual, DenseConvParams p) {
    int o = blockIdx.y*8 + threadIdx.x/8, j = blockIdx.x*32 + (threadIdx.x%8)*4;
#endif
    if (o >= p.oc || j >= p.n) return;
    float sum[4] = {0, 0, 0, 0};
    for (int i = 0; i < p.ic; ++i) {
        for (int tap = 0; tap < p.k; ++tap) {
            int wi = p.wo + (o*p.ic+i)*p.k + tap;
#ifdef __METAL_VERSION__
            float a = (p.flags & 1) ? float(((device const half *)w)[wi]) : ((device const float *)w)[wi];
#else
            float a = (p.flags & 1) ? q4k_fp16(((const unsigned short *)w)[wi]) : ((const float *)w)[wi];
#endif
            for (int l = 0; l < 4 && j+l < p.n; ++l) {
                int at;
                if (p.stride) {
                    int pos = j+l-tap;
                    if (pos < 0 || pos%p.stride != 0) continue;
                    at = pos/p.stride;
                } else {
                    at = j+l-p.left+tap*p.dilation;
                }
                if (at >= 0 && at < p.t) sum[l] += x[p.xo+i*p.t+at]*a;
            }
        }
    }
    for (int l = 0; l < 4 && j+l < p.n; ++l) {
        int idx = o*p.n+j+l;
        if (p.flags & 2) sum[l] += bias[p.bo+o];
        if (p.flags & 4) sum[l] += residual[p.ro+idx];
        y[p.yo+idx] = sum[l];
    }
}
"""
