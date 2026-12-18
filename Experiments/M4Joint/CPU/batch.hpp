// The group at each position sees exactly the causal prefix.
static constexpr int pitch = (MaxWindow + 31) & ~31;
struct alignas(128) QuerySet {
    int length;
    int positions[MaxWindow];
    IntKey query[16];
    alignas(128) float scores[16][pitch];
    alignas(128) float packed[4][pitch * 4];
    void convert(int head, const float *q) {
        alignas(128) B a[256];
        for (int j = 0; j < 256; j += 4) {
            auto v = vreinterpretq_u32_f32(vld1q_f32(q + head * 512 + j));
            vst1_u16(a + j, vshrn_n_u32(v, 16));
        }
        toBytes(a, query[head]);
    }
    void score(int g, int first, int end) {
        for (int t = first; t < end; ++t) {
            auto &key = bytesByPosition[indexKey(positions[t])][g];
            float32x4_t accum[8] = {};
            for (int i = 0; i < 4; ++i) {
                int32x4_t sums[8] = {};
                for (int j = 0; j < 4; ++j) {
                    int offset = i * 64 + j * 16;
                    auto v = vld1q_s8(key.data + offset);
#pragma unroll
                    for (int h = 0; h < 8; ++h)
                        sums[h] = vdotq_s32(sums[h], v, vld1q_s8(query[g * 8 + h].data + offset));
                }
#pragma unroll
                for (int h = 0; h < 8; ++h) {
                    float multiplier = key.scales[i] * query[g * 8 + h].scales[i];
                    accum[h] = vfmaq_n_f32(accum[h], vcvtq_f32_s32(sums[h]), multiplier);
                }
            }
            for (int h = 0; h < 8; ++h)
                scores[g * 8 + h][t] = vaddvq_f32(accum[h] + vdupq_n_f32(0)) / 16.f;
        }
    }
    // The four rows are already normalized. Store consecutive groups
    // as four coefficients so the inner FMA loop can use one vector load.
    void interleave(int group) {
        int t = 0;
        for (; t + 4 <= length; t += 4) {
            float32x4x4_t v;
            for (int k = 0; k < 4; ++k)
                v.val[k] = vld1q_f32(scores[group * 4 + k] + t);
            vst4q_f32(packed[group] + t * 4, v);
        }
        for (; t < length; t++)
            for (int k = 0; k < 4; k++)
                packed[group][t * 4 + k] = scores[group * 4 + k][t];
    }
    template <int Heads, int Groups, bool Packed>
    void value(int g, int first, const B *values, const float *q, float *out) {
        for (int h = g * 8; h < g * 8 + 8; h += Heads) {
            float32x4_t sum[Heads][Groups] = {};
            for (int t = 0; t < length; ++t) {
                auto v = values + positions[t] * 512 + g * 256 + first;
                if constexpr (Packed) {
                    float32x4_t parts[Heads / 4];
#pragma unroll
                    for (int k = 0; k < Heads / 4; ++k)
                        parts[k] = vld1q_f32(packed[h / 4 + k] + t * 4);
#pragma unroll
                    for (int j = 0; j < Groups; ++j) {
                        auto a = expand4(v + 4 * j);
#pragma unroll
                        for (int k = 0; k < Heads; k += 4) {
                            sum[k][j] = vfmaq_laneq_f32(sum[k][j], a, parts[k / 4], 0);
                            sum[k + 1][j] = vfmaq_laneq_f32(sum[k + 1][j], a, parts[k / 4], 1);
                            sum[k + 2][j] = vfmaq_laneq_f32(sum[k + 2][j], a, parts[k / 4], 2);
                            sum[k + 3][j] = vfmaq_laneq_f32(sum[k + 3][j], a, parts[k / 4], 3);
                        }
                    }
                } else {
#pragma unroll
                    for (int j = 0; j < Groups; ++j) {
                        auto a = expand4(v + 4 * j);
#pragma unroll
                        for (int k = 0; k < Heads; ++k)
                            sum[k][j] = vfmaq_n_f32(sum[k][j], a, scores[h + k][t]);
                    }
                }
            }
            for (int k = 0; k < Heads; ++k) {
                float tmp[Groups * 4];
                for (int j = 0; j < Groups; ++j)
                    vst1q_f32(tmp + j * 4, sum[k][j]);
                auto dst = out + (h + k) * 256 + first;
                auto gate = q + (h + k) * 512 + 256 + first;
                for (int j = 0; j < Groups * 4; ++j)
                    dst[j] = r(r(tmp[j]) * bfGate(gate[j]));
            }
        }
    }
};
static QuerySet inputsByPosition[T];

static void batchLookup(int batch, const float *q, float *o, const B *keys, const B *values, int first,
                        int layer) {
    assert(first >= 63 && first + batch <= MaxContext && bankID == layer / 4);
    int pending[T * MaxWindow], count = 0, maxLength = 0;
    for (int i = 0; i < batch; ++i) {
        auto &s = inputsByPosition[i];
        int p = first + i;
        s.length = p + 1;
        for (int j = 0; j <= p; j++)
            s.positions[j] = j;
        assert(s.length > 0 && s.length <= MaxWindow);
        maxLength = max(maxLength, s.length);
        for (int j = 0; j < s.length; ++j) {
            int k = s.positions[j];
            assert(k >= 0 && k <= p && (!j || k > s.positions[j - 1]));
            int idx = indexKey(k);
            if (rowID[idx] == k)
                continue;
            rowID[idx] = k;
            pending[count++] = k;
        }
    }
    // Source order is already established. Prepare different heads and
    // distinct cached keys in one worker dispatch.
    parallel(
        batch * 16 + 2 * count,
        [&](int lo, int hi) {
            for (int j = lo; j < hi; ++j) {
                if (j < batch * 16) {
                    inputsByPosition[j / 16].convert(j % 16, q + (j / 16) * 8192);
                } else {
                    int index = j - batch * 16, p = pending[index / 2], g = index % 2;
                    toBytes(keys + p * 512 + g * 256, bytesByPosition[indexKey(p)][g]);
                }
            }
        },
        count > 64 ? 16 : 2);
    const int span = 32;
    int tiles = (maxLength + span - 1) / span;
    parallel(
        tiles * batch * 2,
        [&](int lo, int hi) {
            for (int j = lo; j < hi; ++j) {
                int i = j / (tiles * 2);
                int tile = (j / 2) % tiles;
                auto &s = inputsByPosition[i];
                s.score(j % 2, tile * span, min(s.length, (tile + 1) * span));
            }
        },
        1);

    parallel(
        batch * 16,
        [&](int lo, int hi) {
            for (int j = lo; j < hi; ++j) {
                auto &s = inputsByPosition[j / 16];
                softmax(s.scores[j % 16], s.length);
            }
        },
        1);
    parallel(
        batch * 4,
        [&](int lo, int hi) {
            for (int j = lo; j < hi; ++j)
                inputsByPosition[j / 4].interleave(j % 4);
        },
        1);
    auto dispatch = [&]<int H, int G, bool P>() {
        constexpr int columns = G * 4, parts = 256 / columns;
        parallel(
            batch * parts * 2,
            [&](int lo, int hi) {
                for (int j = lo; j < hi; ++j) {
                    int i = j / (parts * 2);
                    int tile = (j / 2) % parts;
                    inputsByPosition[i].value<H, G, P>(j % 2, tile * columns, values, q + i * 8192,
                                                       o + i * 4096);
                }
            },
            1);
    };
    dispatch.template operator()<8, 2, true>();
}
