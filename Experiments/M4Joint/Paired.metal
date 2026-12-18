// 2048 columns × two positions. Eight SIMD groups decode consecutive
// 256-value blocks. The first group reduces individual products in the same
// FP32 order as short_q8<2>, preserving activation rounding.
kernel void sliced_q8_2(device const uchar *w, device const uchar *s, device const uchar *b,
                        device const float *x, device float *out, constant uint *p,
                        uint tid [[thread_position_in_grid]]) {
    uint row = tid / 256, lane = tid % 32, block = (tid / 32) % 8;
    uint rows = p[0], cols = p[1], shift = ctz(p[3]), groups = cols >> shift;
    uint col = block * 256 + lane * 8;
    w += p[6] + row * cols;
    s += p[7] + row * groups * 2;
    b += p[8] + row * groups * 2;
    float2 input[8], total = 0, dot = 0;
    for (uint t = 0; t < 2; ++t) {
        device const float4 *v = reinterpret_cast<device const float4 *>(x + t * cols + col);
        float4 lo = v[0], hi = v[1];
        for (uint j = 0; j < 8; ++j) {
            input[j][t] = j < 4 ? lo[j] : hi[j - 4];
            total[t] += input[j][t];
        }
    }
    device const packed_uchar4 *codes = reinterpret_cast<device const packed_uchar4 *>(w + col);
    for (uint i = 0; i < 2; ++i) {
        float4 q = float4(uchar4(codes[i]));
        for (uint j = 0; j < 4; ++j) dot = fma(float2(q[j]), input[4 * i + j], dot);
    }
    uint g = col >> shift;
    float2 value = fma(dot, float2(packed_bf(s,g)), total * packed_bf(b,g));
    threadgroup float terms[2][8][32];
    for (uint t = 0; t < 2; ++t) terms[t][block][lane] = value[t];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (block != 0) return;
    float2 sums = 0;
    for (uint i = 0; i < 8; ++i)
        for (uint t = 0; t < 2; ++t) sums[t] += terms[t][i][lane];
    for (uint t = 0; t < 2; ++t) {
        float v = simd_sum(sums[t]);
        if (!lane) out[t * rows + row] = projection_output(v, p[5]);
    }
}
