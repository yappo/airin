// A single selected expert receives 1..4 token positions. Reuse their
// quantized activations, sums and scales for a pair of output rows. The
// two rows can be a gate/up pair or neighboring down rows.
template <int N>
static inline void q4pair(const Matrix &a, int ia, const Matrix &b, int ib, const Pack *const *xs,
                          float *av, float *bv) {
    static_assert(N >= 1 && N <= 4);
    const int n = a.cols, groups = n / 64;
    const U *q = a.w + (size_t)ia * (n / 2);
    const U *z = b.w + (size_t)ib * (n / 2);
    const U *sa = a.s + ia * groups * 2, *ba = a.b + ia * groups * 2;
    const U *sb = b.s + ib * groups * 2, *bb = b.b + ib * groups * 2;
    float32x4_t va[N] = {}, vb[N] = {}, oa[N] = {}, ob[N] = {};
#pragma clang loop unroll(disable)
    for (int i = 0; i < n; i += 256) {
        int32x4_t da[N][4] = {}, db[N][4] = {};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                auto x = vld1q_u8(q + 32 * k + 16 * j);
                auto y = vld1q_u8(z + 32 * k + 16 * j);
                auto x0 = vreinterpretq_s8_u8(x & 15), x1 = vreinterpretq_s8_u8(x >> 4);
                auto y0 = vreinterpretq_s8_u8(y & 15), y1 = vreinterpretq_s8_u8(y >> 4);
#pragma unroll
                for (int t = 0; t < N; ++t) {
                    const int8_t *p = xs[t]->x + i + 64 * k + 32 * j;
                    auto lo = vld1q_s8(p), hi = vld1q_s8(p + 16);
                    da[t][k] = vdotq_s32(vdotq_s32(da[t][k], x0, lo), x1, hi);
                    db[t][k] = vdotq_s32(vdotq_s32(db[t][k], y0, lo), y1, hi);
                }
            }
        }
        auto reduce = [](int32x4_t *p) {
            return vcvtq_f32_s32(vpaddq_s32(vpaddq_s32(p[0], p[1]), vpaddq_s32(p[2], p[3])));
        };
        auto ma = weight4(sa, i / 64), mb = weight4(sb, i / 64);
        auto za = weight4(ba, i / 64), zb = weight4(bb, i / 64);
#pragma unroll
        for (int t = 0; t < N; ++t) {
            auto mul = vld1q_f32(xs[t]->scale + i / 64), raw = vld1q_f32(xs[t]->sum + i / 64);
            va[t] = vfmaq_f32(va[t], vmulq_f32(reduce(da[t]), mul), ma);
            vb[t] = vfmaq_f32(vb[t], vmulq_f32(reduce(db[t]), mul), mb);
            oa[t] = vfmaq_f32(oa[t], raw, za);
            ob[t] = vfmaq_f32(ob[t], raw, zb);
        }
        q += 128;
        z += 128;
    }
#pragma unroll
    for (int t = 0; t < N; ++t) {
        av[t] = vaddvq_f32(va[t] + oa[t]);
        bv[t] = vaddvq_f32(vb[t] + ob[t]);
    }
}
static inline void q4rows(int count, const Matrix &a, int ia, const Matrix &b, int ib,
                          const Pack *const *xs, float *av, float *bv) {
    switch (count) {
#define PAIR(t)                                                                                            \
    case t:                                                                                                \
        q4pair<t>(a, ia, b, ib, xs, av, bv);                                                               \
        break;
        PAIR(1)
        PAIR(2) PAIR(3) PAIR(4)
#undef PAIR
            default : abort();
    }
}
