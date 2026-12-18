// When a selected expert handles 3 or 4 positions, use one lane per
// position. A worker packs just the inputs for its slice of the matrix.
template <int Cols> struct alignas(128) ExpertInputs {
    int32_t words[Cols];
    float32x4_t gain[Cols / 64], sum[Cols / 64];
    void init(int n, const Pack *const *p) {
        static_assert(Cols == 2048 || Cols == 512);
        assert(n == 3 || n == 4);
        const auto *last = p[n - 1];
        for (int i = 0; i < Cols; i += 16) {
            int32x4x4_t x;
#pragma unroll
            for (int k = 0; k < 3; k++)
                x.val[k] = vreinterpretq_s32_s8(vld1q_s8(p[k]->x + i));
            x.val[3] = vreinterpretq_s32_s8(vld1q_s8(last->x + i));
            vst4q_s32(words + i, x);
        }
        for (int g = 0; g < Cols / 64; g++) {
            gain[g] = {p[0]->scale[g], p[1]->scale[g], p[2]->scale[g], last->scale[g]};
            sum[g] = {p[0]->sum[g], p[1]->sum[g], p[2]->sum[g], last->sum[g]};
        }
    }
    void dot(const Matrix &a, int ia, const Matrix &b, int ib, float *x, float *y) const {
        assert(a.cols == Cols && b.cols == Cols && a.width == 4 && b.width == 4 && a.group == 64 &&
               b.group == 64);
        constexpr int groups = Cols / 64;
        const U *q = a.w + size_t(ia) * (Cols / 2), *z = b.w + size_t(ib) * (Cols / 2);
        const U *sa = a.s + ia * groups * 2, *ba = a.b + ia * groups * 2;
        const U *sb = b.s + ib * groups * 2, *bb = b.b + ib * groups * 2;
        float32x4_t aa[4] = {}, ab[4] = {}, oa[4] = {}, ob[4] = {};
#pragma clang loop unroll(disable)
        for (int g = 0; g < groups; g += 4) {
            auto ma = weight4(sa, g), mb = weight4(sb, g), za = weight4(ba, g), zb = weight4(bb, g);
            auto group = [&]<int k>() {
                int32x4_t a0 = {}, b0 = {}, a1 = {}, b1 = {};
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    int base = (g + k) * 32 + j * 16;
                    auto v = vld1q_u8(q + base), u = vld1q_u8(z + base);
                    const int32_t *w = words + base * 2;
                    a0 = fourDots(a0, w, vreinterpretq_s8_u8(v & 15));
                    b0 = fourDots(b0, w, vreinterpretq_s8_u8(u & 15));
                    a1 = fourDots(a1, w + 16, vreinterpretq_s8_u8(v >> 4));
                    b1 = fourDots(b1, w + 16, vreinterpretq_s8_u8(u >> 4));
                }
                auto m = gain[g + k], s = sum[g + k];
                aa[k] = vfmaq_laneq_f32(aa[k], vcvtq_f32_s32(a0 + a1) * m, ma, k);
                ab[k] = vfmaq_laneq_f32(ab[k], vcvtq_f32_s32(b0 + b1) * m, mb, k);
                oa[k] = vfmaq_laneq_f32(oa[k], s, za, k);
                ob[k] = vfmaq_laneq_f32(ob[k], s, zb, k);
            };
            group.template operator()<0>();
            group.template operator()<1>();
            group.template operator()<2>();
            group.template operator()<3>();
        }
        auto finish = [](float32x4_t *a, float32x4_t *b) {
            return ((a[0] + b[0]) + (a[1] + b[1])) + ((a[2] + b[2]) + (a[3] + b[3]));
        };
        vst1q_f32(x, finish(aa, oa));
        vst1q_f32(y, finish(ab, ob));
    }
};
