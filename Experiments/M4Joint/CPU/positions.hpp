// Pack activations, leaving the model allocation and every weight byte untouched.
// A dot lane gets the same four weights and the inputs of four distinct positions.
struct alignas(128) LanePanel {
    int32_t x[8192]; // one word per group of four int8 inputs, times four positions
    float32x4_t sum[128], scale[128];
    void pack(const Pack *p, int n, int cols) {
        assert(n >= 1 && n <= 4 && cols <= 8192 && cols % 256 == 0);
        const Pack *rows[4];
        for (int k = 0; k < 4; k++)
            rows[k] = p + min(k, n - 1);
        for (int j = 0; j < cols; j += 16) {
            int32x4x4_t block;
            for (int t = 0; t < 4; t++)
                block.val[t] = vreinterpretq_s32_s8(vld1q_s8(rows[t]->x + j));
            vst4q_s32(x + j, block);
        }
        for (int g = 0; g < cols / 64; g++) {
            sum[g] = {rows[0]->sum[g], rows[1]->sum[g], rows[2]->sum[g], rows[3]->sum[g]};
            scale[g] = {rows[0]->scale[g], rows[1]->scale[g], rows[2]->scale[g], rows[3]->scale[g]};
        }
    }
};
static inline int32x4_t fourDots(int32x4_t v, const int32_t *x, int8x16_t w) {
    v = vdotq_laneq_s32(v, vreinterpretq_s8_s32(vld1q_s32(x)), w, 0);
    v = vdotq_laneq_s32(v, vreinterpretq_s8_s32(vld1q_s32(x + 4)), w, 1);
    v = vdotq_laneq_s32(v, vreinterpretq_s8_s32(vld1q_s32(x + 8)), w, 2);
    return vdotq_laneq_s32(v, vreinterpretq_s8_s32(vld1q_s32(x + 12)), w, 3);
}

template <int Width, int Panels>
static inline void byPosition(const Matrix &m, int id, const LanePanel *p, float *out) {
    static_assert(Width == 6 || Width == 8);
    static_assert(Panels == 1 || Panels == 2);
    const U *w = m.w + size_t(id) * (m.cols * Width / 8);
    const U *sc = m.s + id * 2 * (m.cols / 64);
    const U *bi = m.b + id * 2 * (m.cols / 64);
    float32x4_t total[Panels][4] = {}, bias[Panels][4] = {};
    for (int i = 0; i < m.cols; i += 256) {
        const auto multiplier = weight4(sc, i / 64), offset = weight4(bi, i / 64);
        auto one = [&]<int k>() {
            const U *start = w + k * 8 * Width;
            int8x16_t codes[4];
            if constexpr (Width == 8) {
#pragma unroll
                for (int j = 0; j < 4; j++)
                    codes[j] = vreinterpretq_s8_u8(veorq_u8(vld1q_u8(start + j * 16), vdupq_n_u8(128)));
            } else {
                auto v = vld3q_u8(start);
                uint8x16_t a = v.val[0], b = v.val[1], c = v.val[2];
                codes[0] = vreinterpretq_s8_u8(a & 63);
                codes[1] = vreinterpretq_s8_u8(((a >> 6) | (b << 2)) & 63);
                codes[2] = vreinterpretq_s8_u8(((b >> 4) | (c << 4)) & 63);
                codes[3] = vreinterpretq_s8_u8(c >> 2);
            }
#pragma unroll
            for (int t = 0; t < Panels; t++) {
                const auto *x = p[t].x + i + k * 64;
                int32x4_t da = {}, db = {};
                da = fourDots(da, x, codes[0]);
                db = fourDots(db, x + 16, codes[1]);
                da = fourDots(da, x + 32, codes[2]);
                db = fourDots(db, x + 48, codes[3]);
                auto d = vcvtq_f32_s32(vaddq_s32(da, db));
                auto sum = p[t].sum[i / 64 + k];
                auto value = vmulq_f32(d, p[t].scale[i / 64 + k]);
                if constexpr (Width == 8)
                    value = vfmaq_n_f32(value, sum, 128.f);
                total[t][k] = vfmaq_laneq_f32(total[t][k], value, multiplier, k);
                bias[t][k] = vfmaq_laneq_f32(bias[t][k], sum, offset, k);
            }
        };
        one.template operator()<0>();
        one.template operator()<1>();
        one.template operator()<2>();
        one.template operator()<3>();
        w += Width * 32;
    }
#pragma unroll
    for (int t = 0; t < Panels; t++) {
        auto term = [&](int i) { return vaddq_f32(total[t][i], bias[t][i]); };
        // Preserve the pairwise order of vaddvq_f32 over the four group sums.
        auto a = vaddq_f32(term(0), term(1)), b = vaddq_f32(term(2), term(3));
        vst1q_f32(out + 4 * t, vaddq_f32(a, b));
    }
}
