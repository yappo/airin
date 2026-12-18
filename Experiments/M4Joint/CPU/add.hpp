static inline float32x4_t toBF16(float32x4_t v) {
    const auto bits = vreinterpretq_u32_f32(v);
    const auto even = vandq_u32(vshrq_n_u32(bits, 16), vdupq_n_u32(1));
    return vreinterpretq_f32_u32(
        vandq_u32(vaddq_u32(bits, vaddq_u32(even, vdupq_n_u32(32767))), vdupq_n_u32(0xffff0000u)));
}
static inline void addStreams(float *x, const float *b, const float *g, int l, int u) {
    assert(u - l == 512 && l % 512 == 0);
    const float *y = b + (l / 8192) * 2048 + l % 2048;
    auto s = vdupq_n_f32(g[l / 2048]);
    for (int i = 0; i < 512; i += 4) {
        auto z = toBF16(vmulq_f32(vld1q_f32(y + i), s));
        vst1q_f32(x + l + i, toBF16(vaddq_f32(vld1q_f32(x + l + i), z)));
    }
}
