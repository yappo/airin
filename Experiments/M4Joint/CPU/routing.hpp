// Keep each router score's exact accumulation order, but issue work on
// several independent rows at once. The BF16 router is shared by the batch.
template <int N, int R>
static inline void routeBlock(const Matrix &m, const float *in, float *out, int lo, int hi) {
    static_assert(N >= 1 && N <= 8 && R >= 1 && R <= 8);
    for (int first = lo; first < hi; first += R) {
        float32x4_t dot[R][N] = {};
#pragma clang loop unroll(disable)
        for (int i = 0; i < 2048; i += 4) {
            float32x4_t xs[N];
#pragma unroll
            for (int j = 0; j < N; ++j)
                xs[j] = vld1q_f32(in + 2048 * j + i);
#pragma unroll
            for (int k = 0; k < R; ++k) {
                auto w = weight4(m.w + 4096 * (first + k), i);
#pragma unroll
                for (int j = 0; j < N; ++j)
                    dot[k][j] = vfmaq_f32(dot[k][j], xs[j], w);
            }
        }
        for (int k = 0; k < R; ++k)
            for (int j = 0; j < N; ++j)
                out[j * 256 + first + k] = r(vaddvq_f32(dot[k][j]));
    }
}

template <int N>
static inline void routed(const Matrix &m, const float *x, float *p, int lo, int hi, bool wide) {
    static_assert(N >= 1 && N <= 8);
    if (wide)
        routeBlock<N, (N == 1 ? 8 : N <= 3 ? 4 : N <= 6 ? 2 : 1)>(m, x, p, lo, hi);
    else
        routeBlock<N, (N <= 2 ? 4 : 2)>(m, x, p, lo, hi);
}
static inline void routeTiles(const Matrix &m, const float *x, float *p, int batch, bool wide) {
    assert(m.rows == 256 && m.cols == 2048 && m.width == 16);
    parallel(
        256,
        [&](int lo, int hi) {
            switch (batch) {
#define CASE(j)                                                                                            \
    case j:                                                                                                \
        routed<j>(m, x, p, lo, hi, wide);                                                                  \
        break;
                CASE(1)
                CASE(2) CASE(3) CASE(4) CASE(5) CASE(6) CASE(7) CASE(8)
#undef CASE
                    default : abort();
            }
        },
        8);
}

static inline float32x4_t bfRound4(float32x4_t x) {
    auto b = vreinterpretq_u32_f32(x);
    auto hi = vshrq_n_u32(b, 16) & 1;
    return vreinterpretq_f32_u32((b + vdupq_n_u32(32767) + hi) & 0xffff0000u);
}
static inline void combineSlots(const float dest[][2048], const float w[][8], const float *scalar, float *y,
                                int lo, int hi) {
    assert(lo % 16 == 0 && hi % 16 == 0);
    for (int i = lo; i < hi; i += 16) {
        int t = i / 2048, k = i % 2048;
        float32x4_t values[4] = {};
#pragma clang loop unroll(disable)
        for (int j = 0; j < 9; ++j) {
            float scale = j == 8 ? scalar[t] : w[t][j];
            const float *row = dest[t * 9 + j] + k;
#pragma unroll
            for (int a = 0; a < 4; ++a) {
                auto product = bfRound4(vmulq_n_f32(vld1q_f32(row + a * 4), scale));
                values[a] = bfRound4(vaddq_f32(values[a], product));
            }
        }
        for (int a = 0; a < 4; ++a)
            vst1q_f32(y + i + 4 * a, values[a]);
    }
}
