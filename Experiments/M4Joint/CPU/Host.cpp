#include <array>
#include <cstring>
#include "../Joint.h"
#include <optional>
#include <arm_neon.h>
#include <vector>
#include <thread>
#include <pthread.h>
#include <atomic>
#include <cmath>
#include <algorithm>
#include <string>
#include <unordered_map>

#include <cassert>
using namespace std;
using B = uint16_t;
using U = uint8_t;
static inline float bf(B a) {
    return __builtin_bit_cast(float, uint32_t(a) << 16);
}
static inline B bits(float a) {
    auto v = __builtin_bit_cast(uint32_t, a);
    return (v + 32767 + ((v >> 16) & 1)) >> 16;
}
static inline float r(float a) {
    return bf(bits(a));
}
static inline float sig(float a) {
    return 1 / (1 + expf(-a));
}
static inline float gate(float a) {
    float y = r(1 / r(1 + r(expf(fabsf(a)))));
    return a < 0 ? y : r(1 - y);
}

static inline float32x4_t weight4(const U *bytes, int index) {
    auto raw = vreinterpret_u16_u8(vld1_u8(bytes + 2 * index));
    return vreinterpretq_f32_u32(vshll_n_u16(raw, 16));
}
struct Matrix {
    U *w;
    const U *s, *b;
    int rows, cols, width, group;
    // Many tensor offsets inside the safetensors files are odd.
    // Never form a uint16_t lvalue from this file-backed address.
    float at(int j) const {
        B raw;
        memcpy(&raw, w + 2 * size_t(j), sizeof raw);
        return bf(raw);
    }
};
static unordered_map<string, Matrix> weights;
void bindTensor(const char *k, void *w, void *s, void *b, int rows, int cols, int width, int group) {
    weights[k] = {(U *)w, (const U *)s, (const U *)b, rows, cols, width, group};
}
static void *state[41][2];
void bindState(int i, void *a, void *b) {
    state[i][0] = a;
    state[i][1] = b;
}
static constexpr int firstLayer = 24;
// At 2048 positions the 512 four-token slots cover every key. No sparse
// selection, auxiliary index or index rollback is needed in the CPU tail.
static constexpr int MaxContext = 2048;
// Keep the accepted anchor in the original state. Represent later
// verification positions by their per-row updates until the next round.
static constexpr int maxTokens = 8;
struct Update {
    float k[2048], a[32], d[4096];
};
static Update logbook[40][maxTokens];
static int committed = 0;
// Position scheduling uses the GPU's own update buffers and extended
// convolution rings. Rejects only need a prefix length in that mode.
static constexpr int extraSlots = 32;
static Update *positionLog[40];
static_assert(sizeof(Update) == (2048 + 32 + 4096) * sizeof(float));
void bindUpdates(int layer, void *updates) {
    assert(layer >= 0 && layer < 40 && layer % 4 != 3 && updates);
    positionLog[layer] = static_cast<Update *>(updates);
}
struct Undo {
    float *address;
    alignas(64) float values[8192];
};
static Undo rings[40][maxTokens];
void finishBatch(int n, int steps) {
    assert(1 <= n && n <= steps && steps <= maxTokens);
    committed = n - 1;
    for (int i = firstLayer; i < 40; i++) {
        if (i % 4 == 3)
            continue;
        for (int t = steps - 1; t >= n; t--) {
            auto &v = rings[i][t];
            memcpy(v.address, v.values, sizeof(v.values));
        }
    }
}

#include "Team.hpp"

// One signed-byte scale per quantization group. Match the packed weight
// interleaving here, once per input, so rows can use consecutive dot products.
struct Pack {
    alignas(64) int8_t x[8192];
    float scale[128], sum[128];
    void init(const float *a, int cols, int g, int width, int first = 0) {
        assert(first % g == 0 && cols % g == 0 && cols <= 8192);
        for (int i = first; i < cols; i += g) {
            float32x4_t mx = {}, sm = {};
            for (int j = 0; j < g; j += 4) {
                auto v = vld1q_f32(a + i + j);
                mx = vmaxq_f32(mx, vabsq_f32(v));
                sm += v;
            }
            float m = vmaxvq_f32(mx), inv = m ? 127 / m : 0;
            scale[i / g] = m / 127;
            sum[i / g] = vaddvq_f32(sm);
            auto pack = [&](int j) {
                int16x4_t h[4];
#pragma unroll
                for (int z = 0; z < 4; z++) {
                    auto v = vld1q_f32(a + i + j + z * 4) * inv;
                    auto u = vcvtnq_s32_f32(v);
                    h[z] = vmovn_s32(u);
                }
                auto join = [](int16x4_t *t) {
                    return vcombine_s8(vmovn_s16(vcombine_s16(t[0], t[1])),
                                       vmovn_s16(vcombine_s16(t[2], t[3])));
                };
                vst1q_s8(x + i + j, join(h));
            };
            for (int j = 0; j < g; j += 16)
                pack(j);
            auto reorder = [&](int8_t *t) {
                if (width == 4) {
                    for (int j = 0; j < 64; j += 32) {
                        auto v = vld2q_s8(t + j);
                        vst1q_s8(t + j, v.val[0]);
                        vst1q_s8(t + j + 16, v.val[1]);
                    }
                } else if (width == 6) {
                    auto v = vld4q_s8(t);
                    for (int j = 0; j < 4; j++)
                        vst1q_s8(t + 16 * j, v.val[j]);
                }
            };
            reorder(x + i);
        }
    }
};
template <int W, int G> static inline float row(const Matrix &m, int id, const Pack &p) {
    const U *w = m.w + size_t(id) * (m.cols * W / 8);
    const U *s = m.s + 2 * id * (m.cols / G), *b = m.b + 2 * id * (m.cols / G);
    float32x4_t total = {}, bias = {};
    for (int i = 0; i < m.cols; i += G * 4) {
        int32x4_t a[4] = {};
#pragma unroll
        for (int k = 0; k < 4; k++) {
            auto dot = [&](uint8x16_t v, int j) {
                auto q = vreinterpretq_s8_u8(v);
                a[k] = vdotq_s32(a[k], q, vld1q_s8(p.x + i + k * G + j));
            };
            if constexpr (W == 8) {
#pragma unroll
                for (int j = 0; j < G; j += 16)
                    dot(veorq_u8(vld1q_u8(w + j), vdupq_n_u8(128)), j);
            } else if constexpr (W == 4) {
#pragma unroll
                for (int j = 0; j < G; j += 32) {
                    auto v = vld1q_u8(w + j / 2);
                    dot(v & 15, j);
                    dot(v >> 4, j + 16);
                }
            } else {
                auto t = vld3q_u8(w);
                auto x = t.val[0], y = t.val[1], z = t.val[2];
                dot(x & 63, 0);
                dot(((x >> 6) | (y << 2)) & 63, 16);
                dot(((y >> 4) | (z << 4)) & 63, 32);
                dot(z >> 2, 48);
            }
            w += G * W / 8;
        }
        auto sums = [](int32x4_t *v) {
            return vcvtq_f32_s32(vpaddq_s32(vpaddq_s32(v[0], v[1]), vpaddq_s32(v[2], v[3])));
        };
        auto d = sums(a);
        auto sc = weight4(s, i / G), offset = weight4(b, i / G);
        auto sum = vld1q_f32(p.sum + i / G);
        auto v = d * vld1q_f32(p.scale + i / G);
        if constexpr (W == 8)
            v += sum * 128.f;
        total = vfmaq_f32(total, v, sc);
        bias = vfmaq_f32(bias, sum, offset);
    }
    return vaddvq_f32(total + bias);
}
static constexpr int T = 8;

// Quantized rows. Read every weight octet once for a short batch.
template <int W, int G, int N>
static inline void multiRow(const Matrix &m, int id, const Pack *const *ps, float *res) {
    const U *w = m.w + size_t(id) * (m.cols * W / 8);
    const U *s = m.s + 2 * id * (m.cols / G), *b = m.b + 2 * id * (m.cols / G);
    float32x4_t total[N] = {}, bias[N] = {};
    for (int i = 0; i < m.cols; i += 4 * G) {
        int32x4_t a[N][4] = {};
#pragma unroll
        for (int k = 0; k < 4; k++) {
            auto dot = [&](uint8x16_t v, int j) {
                auto q = vreinterpretq_s8_u8(v);
#pragma unroll
                for (int t = 0; t < N; t++)
                    a[t][k] = vdotq_s32(a[t][k], q, vld1q_s8(ps[t]->x + i + k * G + j));
            };
            if constexpr (W == 8) {
#pragma unroll
                for (int j = 0; j < G; j += 16)
                    dot(veorq_u8(vld1q_u8(w + j), vdupq_n_u8(128)), j);
            } else if constexpr (W == 4) {
#pragma unroll
                for (int j = 0; j < G; j += 32) {
                    auto v = vld1q_u8(w + j / 2);
                    dot(v & 15, j);
                    dot(v >> 4, j + 16);
                }
            } else {
                auto v = vld3q_u8(w);
                auto x = v.val[0], y = v.val[1], z = v.val[2];
                dot(x & 63, 0);
                dot(((x >> 6) | (y << 2)) & 63, 16);
                dot(((y >> 4) | (z << 4)) & 63, 32);
                dot(z >> 2, 48);
            }
            w += G * W / 8;
        }
        auto sc = weight4(s, i / G), offset = weight4(b, i / G);
#pragma unroll
        for (int t = 0; t < N; t++) {
            auto v = a[t];
            auto d = vcvtq_f32_s32(vpaddq_s32(vpaddq_s32(v[0], v[1]), vpaddq_s32(v[2], v[3])));
            auto sum = vld1q_f32(ps[t]->sum + i / G);
            auto value = d * vld1q_f32(ps[t]->scale + i / G);
            if constexpr (W == 8)
                value = vfmaq_f32(value, sum, vdupq_n_f32(128));
            total[t] = vfmaq_f32(total[t], value, sc);
            bias[t] = vfmaq_f32(bias[t], sum, offset);
        }
    }
#pragma unroll
    for (int t = 0; t < N; t++)
        res[t] = vaddvq_f32(total[t] + bias[t]);
}
#include "positions.hpp"
#include "routing.hpp"
#include "add.hpp"
#include "experts.hpp"
#include "group.hpp"

static void *headContext = nullptr;
static TakeRows beginHead = nullptr;
static JoinRows endHead = nullptr;
void shareHead(void *context, TakeRows start, JoinRows finish) {
    headContext = context;
    beginHead = start;
    endHead = finish;
}

static int predictedRows[8];
static void *advanceContext;
static void (*onLikelyAccept)(void *);
extern "C" void hintAhead(const int *prediction, void *context, void (*ready)(void *)) {
    onLikelyAccept = ready;
    advanceContext = context;
    if (ready)
        copy_n(prediction, 8, predictedRows);
}
static void pairProj(int batch, const string &key, const float *x, float *y, int mode = 0,
                     const Matrix *extra = nullptr, float *gates = nullptr, Pack *preparedInput = nullptr) {
    auto &m = weights.at(key);

    assert(m.group == 64 && (m.width == 8 || m.width == 6) && m.rows % 2 == 0);
    alignas(64) Pack local[T];
    Pack *p = preparedInput ? preparedInput : local;
    if (preparedInput)
        assert(m.width == 8 && m.cols == 8192 && m.group == 64);
    const Pack *ps[T];
    auto pack = [&](int l, int u) {
        for (int i = l; i < u; i++) {
            if (!preparedInput)
                p[i].init(x + i * m.cols, m.cols, m.group, m.width);
            ps[i] = p + i;
            if (extra) {
                assert(mode == 1 && m.cols == 8192 && m.width == 8 && m.rows == 256);
                assert(extra->rows == 4 && extra->cols == 8192 && extra->width == 8 && extra->group == 64);
                for (int j = 0; j < 4; ++j) {
                    float u = row<8, 64>(*extra, j, p[i]);
                    gates[i * 4 + j] = r(2 * sig(u * 0.25f));
                }
            }
        }
    };
    if (batch > 1 && m.cols >= 2048 && (!preparedInput || extra)) {
        parallel(batch, [&](int a, int b) { pack(a, b); }, 1);
    } else
        pack(0, batch);
    LanePanel panels[2];
    const bool byLane = m.rows >= 128 && (batch == 3 || batch == 4 || batch >= 6);
    if (byLane) {
        panels[0].pack(p, min(batch, 4), m.cols);
        if (batch > 4)
            panels[1].pack(p + 4, batch - 4, m.cols);
    }
    assert(mode == 0 || mode == 1);
    auto store = [&](int t, int i, float v) {
        y[t * m.rows + i] = mode == 1 ? r(0.25f * v * sig(v * 0.25f)) : r(v);
    };
    auto run = [&]<int W>() {
        int tile = m.rows < 128 ? 2 : m.rows > 10000 ? 128 : m.cols >= 2048 ? 16 : 64;
        if (mode == 1 && m.rows == 256)
            tile = 8;
        auto evaluateRange = [&](int from, int until) {
            parallel(
                until - from,
                [&](int l, int u) {
                    l += from;
                    u += from;
                    float v[T * 2];
                    if (byLane) {
                        for (int i = l; i < u; i++) {
                            if (batch > 4)
                                byPosition<W, 2>(m, i, panels, v);
                            else
                                byPosition<W, 1>(m, i, panels, v);
                            for (int j = 0; j < batch; j++)
                                store(j, i, v[j]);
                        }
                        return;
                    }
                    for (int i = l; i < u; i++) {
                        if (batch == 1) {
                            for (int t = 0; t < batch; t++)
                                store(t, i, row<W, 64>(m, i, p[t]));
                        } else {
                            int t = 0;
                            while (t + 4 <= batch) {
                                multiRow<W, 64, 4>(m, i, ps + t, v + t);
                                t += 4;
                            }
                            if (t + 3 <= batch) {
                                multiRow<W, 64, 3>(m, i, ps + t, v + t);
                                t += 3;
                            }
                            if (t + 2 <= batch) {
                                multiRow<W, 64, 2>(m, i, ps + t, v + t);
                                t += 2;
                            }
                            if (t < batch)
                                v[t] = row<W, 64>(m, i, p[t]);
                            for (int j = 0; j < batch; j++)
                                store(j, i, v[j]);
                        }
                    }
                },
                tile);
        };
        if (W == 6 && m.rows == 248320 && onLikelyAccept) {
            // This evaluates each target row exactly once. A partial winner may
            // release more work, but is never used to select a target token.
            int split = 16384;
            evaluateRange(0, split);
            bool likely = true;
            for (int i = 0; i < batch && likely; i++)
                if (predictedRows[i] < split)
                    likely = selectBest(y + i * m.rows, split) == predictedRows[i];
            if (likely)
                onLikelyAccept(advanceContext);
            onLikelyAccept = nullptr;
            evaluateRange(split, m.rows);
        } else if (W == 6 && m.rows == 248320 && headContext) {
            assert(m.cols == 2048 && mode == 0 && batch <= 4);
            const int end = beginHead(headContext, p->x, p->scale, p->sum, sizeof(Pack), batch);
            assert(end > 0 && end <= m.rows && end % 128 == 0);
            evaluateRange(0, end);
            if (end < m.rows)
                endHead(headContext, y, end, batch);
        } else
            evaluateRange(0, m.rows);
    };
    if (m.width == 6)
        run.template operator()<6>();
    else
        run.template operator()<8>();
}

static float dot(const float *x, const float *y, int n) {
    float32x4_t a = {}, b = {};
    for (int j = 0; j < n; j += 8) {
        a = vfmaq_f32(a, vld1q_f32(x + j), vld1q_f32(y + j));
        b = vfmaq_f32(b, vld1q_f32(x + j + 4), vld1q_f32(y + j + 4));
    }
    return vaddvq_f32(a + b);
}
static void norm(string key, const float *x, float *y, int heads, int n, bool shared = false,
                 bool centered = true) {
    auto m = weights.at(key);
    for (int h = 0; h < heads; h++) {
        float inv = 1 / sqrtf(dot(x, x, n) / n + 1e-6f);
        for (int i = 0; i < n; i++) {
            float a = x[i] * inv, w = m.at((shared ? 0 : h * n) + i);
            y[i] = centered ? r(a * (1 + w)) : r(r(a) * w);
        }
        x += n;
        y += n;
    }
}

static inline float bfGate(float a) {
    // Only callers with previously rounded activations may use this path.
    static const auto table = []() {
        array<float, 65536> t;
        for (unsigned i = 0; i < 65536; i++)
            t[i] = gate(bf(i));
        return t;
    }();
    return table[__builtin_bit_cast(uint32_t, a) >> 16];
}
static inline float bfSigmoid(float a) {
    static const auto table = []() {
        array<float, 65536> t;
        for (unsigned i = 0; i < 65536; i++)
            t[i] = sig(bf(i));
        return t;
    }();
    return table[__builtin_bit_cast(uint32_t, a) >> 16];
}
#include "mixer.hpp"
static void mixStreams(int batch, string key, float *x, float *y, float *g) {
    float n[T * 8192], down[T * 256];
    // The host decoder has one producer. Each work item owns a
    // disjoint 2048-column part of one activation and its metadata.
    alignas(128) static Pack prepared[T];
    Pack *input = prepared;
    {
        auto weightsHC = weights.at(key + ".hc_norm");
        parallel(
            4 * batch,
            [&](int l, int u) {
                for (int h = l; h < u; h++) {
                    auto src = x + h * 2048;
                    float inv = 1 / sqrtf(dot(src, src, 2048) / 2048 + 1e-6f);
                    for (int j = 0; j < 2048; j++)
                        n[h * 2048 + j] = r(src[j] * inv * (1 + weightsHC.at(h % 4 * 2048 + j)));
                    if (input) {
                        int t = h / 4, first = (h % 4) * 2048;
                        input[t].init(n + t * 8192, first + 2048, 64, 8, first);
                    }
                }
            },
            1);
    }
    const Matrix *extra = g ? &weights.at(key + ".block_inject_weight") : nullptr;
    pairProj(batch, key + ".input_mix_weight_down", n, down, 1, extra, g, input);
    mergeUp(batch, weights.at(key + ".input_mix_weight_up"), down, y, n);
}
static void inject(float *x, float *y, float *g) {
    for (int i = 0; i < 8192; i++)
        x[i] = r(x[i] + r(y[i % 2048] * g[i / 2048]));
}
static void pleConvolution(string name, float *x, float *h, int pos, int dilation) {
    auto m = weights.at(name + ".conv1d");
    parallel(
        8192,
        [&](int l, int u) {
            for (int i = l; i < u; i++) {
                float v = 0;
                for (int j = 0; j < 3; j++) {
                    int p = pos - (3 - j) * dilation;
                    if (p >= 0)
                        v += h[p % (9 + extraSlots) * 8192 + i] * m.at(i * 4 + j);
                }
                v += x[i] * m.at(i * 4 + 3);
                h[pos % (9 + extraSlots) * 8192 + i] = x[i];
                x[i] = r(r(v) * bfGate(r(v)));
            }
        },
        256);
}
static void pleBatch(int batch, string n, float *x, float *input, float *h, int pos) {
    static float k[T * 8192], q[T * 8192], v[T * 2048], a[T * 8192];
    pairProj(batch, n + ".key_proj", input, k);
    pairProj(batch, n + ".value_proj", input, v);
    auto wk = weights.at(n + ".norm_key"), wq = weights.at(n + ".norm_query"),
         wc = weights.at(n + ".norm_conv");
    parallel(
        batch * 4,
        [&](int l, int u) {
            for (int head = l; head < u; head++) {
                int off = head * 2048, base = head / 4 * 2048;
                auto localNorm = [&](const Matrix &m, float *src, float *into) {
                    float inv = 1 / sqrtf(dot(src + off, src + off, 2048) / 2048 + 1e-6f);
                    for (int i = 0; i < 2048; i++)
                        into[off + i] = r(src[off + i] * inv * (1 + m.at(head % 4 * 2048 + i)));
                };
                localNorm(wk, k, k);
                localNorm(wq, x, q);
                float s = 0;
                for (int t = off; t < off + 2048; t += 128) {
                    float sub = 0;
                    for (int i = t; i < t + 128; i += 4) {
                        float z = 0;
                        for (int j = i; j < i + 4; j++)
                            z = r(z + r(k[j] * q[j]));
                        sub += z;
                    }
                    s += r(sub);
                }
                float z = r(r(s) / r(sqrtf(2048)));
                float g = gate(z == 0 ? 0 : copysignf(r(sqrtf(max(fabsf(z), 1e-6f))), z));
                for (int i = 0; i < 2048; i++)
                    a[off + i] = r(g * v[i + base]);
                localNorm(wc, a, q);
            }
        },
        1);
    for (int t = 0; t < batch; t++) {
        pleConvolution(n, q + 8192 * t, h, pos + t, 3);
    }
    parallel(
        batch * 8192,
        [&](int l, int u) {
            for (int i = l; i < u; i++)
                x[i] = r(x[i] + r(a[i] + q[i]));
        },
        256);
}

template <bool positions>
static void recurrent(int batch, string n, float *x, float *y, int pos, int layer, int pending, int prior) {
    constexpr int slots = positions ? 3 + extraSlots : 3;
    Update *updates = positions ? positionLog[layer] : logbook[layer];
    assert(updates);
    float packed[T * 8192], gates[T * 4096], as[T * 32], bs[T * 32], result[T * 4096];
    pairProj(batch, n + ".in_proj_qkv", x, packed);
    pairProj(batch, n + ".in_proj_z", x, gates);
    pairProj(batch, n + ".in_proj_a", x, as);
    pairProj(batch, n + ".in_proj_b", x, bs);
    {
        auto m = weights.at(n + ".conv1d");
        auto h = (float *)state[layer][0];
        for (int t = 1; !positions && t < batch; t++) {
            auto &u = rings[layer][t];
            u.address = h + (pos + t) % 3 * 8192;
        }
        parallel(
            8192,
            [&](int l, int u) {
                for (int i = l; i < u; i++) {
                    float a = m.at(i * 4), b = m.at(i * 4 + 1), c = m.at(i * 4 + 2), d = m.at(i * 4 + 3);
                    float v0 = pos >= 3 ? h[(pos - 3) % slots * 8192 + i] : 0,
                          v1 = pos >= 2 ? h[(pos - 2) % slots * 8192 + i] : 0,
                          v2 = pos >= 1 ? h[(pos - 1) % slots * 8192 + i] : 0;
                    for (int t = 0; t < batch; t++) {
                        if (!positions && t)
                            rings[layer][t].values[i] = v0;
                        auto &f = packed[t * 8192 + i];
                        float value = r(((v0 * a + v1 * b) + v2 * c) + f * d);
                        h[(pos + t) % slots * 8192 + i] = f;
                        v0 = v1;
                        v1 = v2;
                        v2 = f;
                        f = r(value * bfGate(value));
                    }
                }
            },
            256);
    }
    for (int t = 0; t < batch; t++) {
        auto qkv = packed + 8192 * t, a = as + 32 * t, b = bs + 32 * t;
        auto dt = weights.at(n + ".dt_bias"), al = weights.at(n + ".A_log");
        auto prepare = [&](int j0, int j1) {
            for (int h = j0; h < j1; h++) {
                float *row = qkv + 128 * h, s = 0;
                for (int j = 0; j < 128; j += 4) {
                    float t = 0;
                    for (int k = j; k < j + 4; k++)
                        t = r(t + r(row[k] * row[k]));
                    s += t;
                }
                float inv = r(1 / sqrtf(r(r(s) + 1e-6f)));
                for (int j = 0; j < 128; j++)
                    row[j] = r(r(row[j] * inv) * (h < 16 ? r(1 / sqrtf(128)) : 1));
                float w = r(a[h] + dt.at(h)), t = r(expf(-fabsf(w)));
                a[h] = expf(-expf(al.at(h)) * r(max(w, 0.f) + (t < 0.00025f ? t : logf(1 + t))));
                b[h] = gate(b[h]);
            }
        };
        parallel(32, prepare, 2);
    }
    auto pipeline = [&](int l, int u) {
        for (int i = l; i < u; i += 2) {
            float *src = (float *)state[layer][1] + i * 128;
            alignas(64) float tmp[256];
            // If the GPU leads, it still owns the base. Fold its deltas
            // into a private row, without making a rejected token permanent.
            if (prior) {
                memcpy(tmp, src, sizeof(tmp));
                src = tmp;
            }
            for (int a = 0; a < (prior ? prior - 1 : pending); a++) {
                auto &v = updates[a];
                float *key = v.k + i / 256 * 128;
                for (int j = 0; j < 128; j += 4) {
                    auto k = vld1q_f32(key + j);
                    for (int u = 0; u < 2; u++) {
                        float *m = src + u * 128 + j;
                        vst1q_f32(m, vfmaq_n_f32(vld1q_f32(m) * v.a[i / 128], k, v.d[i + u]));
                    }
                }
            }
            for (int t = 0; t < batch; t++) {
                float *q = packed + 8192 * t + i / 256 * 128, *k = q + 2048;
                float *m = t ? tmp : src;
                const float *base = t > 1 ? tmp : src;
                float decay = as[t * 32 + i / 128];
                float32x4_t dots[2][2] = {}, outputs[2][2] = {};
#pragma unroll 4
                for (int j = 0; j < 128; j += 8) {
#pragma unroll
                    for (int z = 0; z < 2; z++) {
                        auto vk = vld1q_f32(k + j + z * 4);
#pragma unroll
                        for (int u = 0; u < 2; u++) {
                            int ix = u * 128 + j + z * 4;
                            auto v = vld1q_f32(base + ix) * decay;
                            dots[u][z] = vfmaq_f32(dots[u][z], v, vk);
                            vst1q_f32(m + ix, v);
                        }
                    }
                }
                float d[2];
                for (int u = 0; u < 2; u++) {
                    d[u] = (packed[t * 8192 + 4096 + i + u] - vaddvq_f32(dots[u][0] + dots[u][1])) *
                           bs[t * 32 + i / 128];
                    if (prior + t)
                        updates[prior + t - 1].d[i + u] = d[u];
                }
#pragma unroll 4
                for (int j = 0; j < 128; j += 8) {
#pragma unroll
                    for (int z = 0; z < 2; z++) {
                        auto vk = vld1q_f32(k + j + z * 4), vq = vld1q_f32(q + j + z * 4);
#pragma unroll
                        for (int u = 0; u < 2; u++) {
                            float *at = m + u * 128 + j + z * 4;
                            auto v = vfmaq_n_f32(vld1q_f32(at), vk, d[u]);
                            outputs[u][z] = vfmaq_f32(outputs[u][z], v, vq);
                            vst1q_f32(at, v);
                        }
                    }
                }
                for (int u = 0; u < 2; u++)
                    result[t * 4096 + i + u] = r(vaddvq_f32(outputs[u][0] + outputs[u][1]));
            }
        }
    };
    parallel(4096, pipeline, 32);
    for (int t = prior ? 0 : 1; t < batch; t++) {
        auto &a = updates[prior + t - 1];
        memcpy(a.k, packed + 8192 * t + 2048, sizeof(a.k));
        memcpy(a.a, as + 32 * t, sizeof(a.a));
    }
    auto nm = weights.at(n + ".norm");
    auto finish = [&](int l, int u) {
        for (int j = l; j < u; j++) {
            float *z = result + j * 128, *g = gates + j * 128;
            float inv = 1 / sqrtf(dot(z, z, 128) / 128 + 1e-6f);
            for (int i = 0; i < 128; i++)
                z[i] = r(r(z[i] * inv) * nm.at(i));
            for (int i = 0; i < 128; i++)
                z[i] = r(z[i] * bfSigmoid(g[i]));
        }
    };
    parallel(32 * batch, finish, 2);
    pairProj(batch, n + ".out_proj", result, y);
}
static void softmax(float *x, int n) {
    float m = *max_element(x, x + n), s = 0;
    for (int j = 0; j < n; j++)
        s += (x[j] = expf(x[j] - m));
    for (int j = 0; j < n; j++)
        x[j] /= s;
}
alignas(128) static float workScores[10][MaxContext];
// One request in flight in this experiment. Each KV head is shared by
// eight query heads. Keep the original order in the FP32 experiment.
static constexpr int MaxWindow = MaxContext;

struct alignas(64) IntKey {
    int8_t data[256];
    float scales[4];
};
struct Bank {
    IntKey keys[MaxContext][2];
    int positions[MaxContext];
};
static Bank banks[11];
static int bankID;
#define bytesByPosition banks[bankID].keys
#define rowID banks[bankID].positions
static void invalidateKeys() {
    for (auto &bank : banks)
        fill_n(bank.positions, MaxContext, -1);
}
// A failed CPU prediction can leave derived keys for a GPU position.
void invalidateGPUKeys(int position, int count) {
    assert(position >= 0 && count > 0 && position + count <= MaxContext);
    for (int i = 0; i < 10; ++i)
        fill_n(banks[i].positions + position, count, -1);
}
static inline int indexKey(int position) {
    return position;
}
static inline float32x4_t expand4(const B *source) {
    return vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(source), 16));
}
static inline void toBytes(const B *source, IntKey &out) {
    for (int i = 0; i < 256; i += 64) {
        float32x4_t maximum = {};
        for (int k = 0; k < 64; k += 4)
            maximum = vmaxq_f32(maximum, vabsq_f32(expand4(source + i + k)));
        float mx = vmaxvq_f32(maximum);
        float factor = mx > 0 ? 127.f / mx : 0;
        out.scales[i / 64] = mx / 127.f;
        for (int k = 0; k < 64; k += 16) {
            int16x4_t tmp[4];
            for (int z = 0; z < 4; z++)
                tmp[z] = vmovn_s32(vcvtnq_s32_f32(expand4(source + i + k + 4 * z) * factor));
            vst1q_s8(out.data + i + k, vcombine_s8(vmovn_s16(vcombine_s16(tmp[0], tmp[1])),
                                                   vmovn_s16(vcombine_s16(tmp[2], tmp[3]))));
        }
    }
}
// For fewer than 64 cached positions use the FP32 short attention
// loop below. A group crossing 64 must use the same int8 formula for
// the later positions as in single-position verification.
#include "batch.hpp"
static void attention(int batch, string n, float *x, float *y, int position, int layer,
                      bool storeOnly = false) {
    assert(position >= 0 && position + batch <= MaxContext);
    const bool grouped = position >= 63 && !storeOnly;

    float qs[T * 8192], ks[T * 512], vs[T * 512], os[T * 4096];
    if (!storeOnly)
        pairProj(batch, n + ".q_proj", x, qs);
    pairProj(batch, n + ".k_proj", x, ks);
    pairProj(batch, n + ".v_proj", x, vs);
    for (int token = 0; token < batch; token++) {
        int pos = position + token;
        float cs[32], sn[32];
        auto q = qs + token * 8192, k = ks + token * 512, v = vs + token * 512, o = os + token * 4096;
        for (int j = 0; j < 32; j++) {
            float theta = pos * powf(1e7f, -j / 32.f);
            cs[j] = cosf(theta);
            sn[j] = sinf(theta);
        }
        auto rope = [&](float *a) {
            for (int j = 0; j < 32; j++) {
                float u = a[j], w = a[j + 32];
                a[j] = r(u * cs[j] - w * sn[j]);
                a[j + 32] = r(w * cs[j] + u * sn[j]);
            }
        };
        norm(n + ".k_norm", k, k, 2, 256, true);
        rope(k);
        rope(k + 256);
        auto keys = (B *)state[layer][0], values = (B *)state[layer][1];
        for (int i = 0; i < 512; i++) {
            keys[pos * 512 + i] = bits(k[i]);
            values[pos * 512 + i] = bits(v[i]);
        }
        assert(layer >= 0 && layer <= 40 && pos < MaxContext);

        bankID = layer / 4;
        rowID[indexKey(pos)] = -1;
        if (storeOnly)
            continue;
        for (int h = 0; h < 16; h++) {
            auto a = q + h * 512;
            norm(n + ".q_norm", a, a, 1, 256, true);
            rope(a);
        }
        if (grouped)
            continue;
        if (pos >= 63) {
            batchLookup(1, q, o, keys, values, pos, layer);
            continue;
        }
        const int length = pos + 1;
        assert(length > 0 && pos < MaxWindow);
        parallel(
            16,
            [&](int l, int u) {
                float *scores = workScores[workerID];
                for (int h = l; h < u; h++) {
                    auto a = q + h * 512, out = o + h * 256;
                    auto load = [](const B *x) {
                        return vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(x), 16));
                    };
                    fill_n(out, 256, 0);
                    for (int t = 0; t < length; t++) {
                        auto base = keys + t * 512 + h / 8 * 256;
                        float32x4_t v0 = {}, v1 = {};
                        for (int i = 0; i < 256; i += 8) {
                            v0 = vfmaq_f32(v0, vld1q_f32(a + i), load(base + i));
                            v1 = vfmaq_f32(v1, vld1q_f32(a + i + 4), load(base + i + 4));
                        }
                        scores[t] = vaddvq_f32(v0 + v1) / 16;
                    }
                    softmax(scores, length);
                    for (int t = 0; t < length; t++) {
                        auto base = values + t * 512 + h / 8 * 256;
                        for (int i = 0; i < 256; i += 4) {
                            auto v = vfmaq_n_f32(vld1q_f32(out + i), load(base + i), scores[t]);
                            vst1q_f32(out + i, v);
                        }
                    }
                    for (int i = 0; i < 256; i++)
                        out[i] = r(r(out[i]) * bfGate(a[256 + i]));
                }
            },
            1);
    }
    if (grouped)
        batchLookup(batch, qs, os, (const B *)state[layer][0], (const B *)state[layer][1], position, layer);
    if (!storeOnly)
        pairProj(batch, n + ".o_proj", os, y);
}
#include "flow.hpp"
struct SlotBatch {
    int expert, count;
    int slot[4]; // 0-7 routed, 8 shared
};
static void expertBlock(int batch, string n, float *x, float *y) {
    const Matrix &routerW = weights.at(n + ".gate");
    assert(routerW.width == 16);
    float p[256 * T], w[T][8], scalar[T];
    int ids[T][8];
    const auto &sg = weights.at(n + ".shared_expert_gate");
    SlotBatch groups[9 * T];
    int latest[257];
    fill_n(latest, 257, -1);
    int ng = 0;
    static Pack inputs[2 * T], second[9 * T];
    static float hidden[9 * T][512], dest[9 * T][2048];
    auto matrices = [&](string k) {
        return array<const Matrix *, 2>{&weights.at(n + ".switch_mlp." + k),
                                        &weights.at(n + ".shared_expert." + k)};
    };
    auto a = matrices("gate_proj"), b = matrices("up_proj"), d = matrices("down_proj");
    auto runrow = [&]<int W, int G>(const Matrix &m, const Pack *const *ps, int rowid, int count,
                                    float *out) {
        switch (count) {
        case 4:
            multiRow<W, G, 4>(m, rowid, ps, out);
            break;
        case 3:
            multiRow<W, G, 3>(m, rowid, ps, out);
            break;
        case 2:
            multiRow<W, G, 2>(m, rowid, ps, out);
            break;
        default:
            *out = row<W, G>(m, rowid, *ps[0]);
            break;
        }
    };
    auto gates = [&](int l, int u) {
        auto &g = groups[l / 512];
        bool shared = g.expert == 256;
        int base = shared ? 0 : g.expert * 512;
        const Pack *ps[4];
        for (int j = 0; j < g.count; j++)
            ps[j] = inputs + g.slot[j] / 9 + (shared ? batch : 0);
        const bool columns = !shared && g.count >= 3;
        ExpertInputs<2048> lanes;
        if (columns)
            lanes.init(g.count, ps);
        for (int i = l; i < u; i++) {
            int r0 = i % 512;
            float av[4], bv[4];
            if (shared) {
                runrow.template operator()<8, 128>(*a[1], ps, r0, g.count, av);
                runrow.template operator()<8, 128>(*b[1], ps, r0, g.count, bv);
            } else if (columns) {
                lanes.dot(*a[0], base + r0, *b[0], base + r0, av, bv);
            } else {
                q4rows(g.count, *a[0], base + r0, *b[0], base + r0, ps, av, bv);
            }
            for (int j = 0; j < g.count; j++)
                hidden[g.slot[j]][r0] = r(r(r(av[j]) * bfGate(r(av[j]))) * r(bv[j]));
        }
    };
    auto down = [&](int l, int u) {
        auto &g = groups[l / 2048];
        bool shared = g.expert == 256;
        int base = shared ? 0 : g.expert * 2048;
        const Pack *ps[4];
        for (int j = 0; j < g.count; j++)
            ps[j] = second + g.slot[j];
        if (!shared) {
            assert(!(l & 1) && !(u & 1));
            for (int i = l; i < u; i += 2) {
                int index = i % 2048;
                float first[4], second[4];
                q4rows(g.count, *d[0], base + index, *d[0], base + index + 1, ps, first, second);
                for (int j = 0; j < g.count; ++j) {
                    dest[g.slot[j]][index] = r(first[j]);
                    dest[g.slot[j]][index + 1] = r(second[j]);
                }
            }
            return;
        }
        for (int i = l; i < u; i++) {
            int r0 = i % 2048;
            float out[4];
            runrow.template operator()<8, 128>(*d[1], ps, r0, g.count, out);
            for (int j = 0; j < g.count; j++)
                dest[g.slot[j]][r0] = r(out[j]);
        }
    };

    routeTiles(routerW, x, p, batch, false);
    auto rank = [&](int l, int u) {
        for (int t = l; t < u; t++) {
            auto v = p + 256 * t;
            softmax(v, 256);
            for (int i = 0; i < 256; i++)
                v[i] = r(v[i]);
            float sum = 0;
            for (int j = 7; j >= 0; j--) {
                int b = 0;
                {
                    uint32x4_t best = {};
                    for (unsigned i = 0; i < 256; i += 4) {
                        auto r = vreinterpretq_u32_f32(vld1q_f32(v + i));
                        uint32x4_t tags = {i, i + 1, i + 2, i + 3};
                        best = vmaxq_u32(best, vbslq_u32(vcltq_u32(r, vdupq_n_u32(0x80000000)), r | tags,
                                                         vdupq_n_u32(0)));
                    }
                    b = vmaxvq_u32(best) & 255;
                }
                ids[t][j] = b;
                sum += w[t][j] = v[b];
                v[b] = -1;
            }
            for (float &z : w[t])
                z = r(z / r(sum));
            Pack v0;
            v0.init(x + t * 2048, 2048, 64, 8);
            scalar[t] = gate(r(row<8, 64>(sg, 0, v0)));
            {
                auto &v = inputs[t];
                for (int i = 0; i < 2048; i += 32) {
                    auto pair = vld2q_s8(v0.x + i);
                    vst1q_s8(v.x + i, pair.val[0]);
                    vst1q_s8(v.x + i + 16, pair.val[1]);
                }
                copy_n(v0.sum, 32, v.sum);
                copy_n(v0.scale, 32, v.scale);
            }
        }
    };
    if (batch > 1)
        parallel(batch, rank, 1);
    else
        rank(0, batch);
    for (int t = 0; t < batch; t++) {
        for (int j = 8; j >= 0; j--) {
            int e = j == 8 ? 256 : ids[t][j];
            int &k = latest[e];
            if (k == -1 || groups[k].count == 4) {
                k = ng++;
                groups[k].expert = e;
                groups[k].count = 0;
            }
            auto &g = groups[k];
            g.slot[g.count++] = t * 9 + j;
        }
    }
    parallel(
        2 * batch,
        [&](int l, int u) {
            for (int i = l; i < u; i++)
                if (i >= batch)
                    inputs[i].init(x + (i % batch) * 2048, 2048, i >= batch ? 128 : 64, i >= batch ? 8 : 4);
        },
        1);
    // Each slot belongs to exactly one expert group. This is independent
    // of how many consecutive tokens selected the same expert.
    int indices[9 * T], orderCount = 0;
    // Shared experts use eight-bit weights. Start them early.
    for (int i = 0; i < ng; ++i)
        if (groups[i].expert == 256)
            indices[orderCount++] = i;
    for (int size = 4; size >= 1; --size)
        for (int i = 0; i < ng; ++i)
            if (groups[i].count == size && groups[i].expert != 256)
                indices[orderCount++] = i;
    assert(orderCount == ng);
    auto prepare = [&](int index, int first, int tile) {
        auto &g = groups[index];
        gates(index * 512 + first, index * 512 + first + tile);
        const bool shared = g.expert == 256;
        for (int j = 0; j < g.count; ++j) {
            int slot = g.slot[j];
            second[slot].init(hidden[slot], first + tile, shared ? 128 : 64, shared ? 8 : 4, first);
        }
    };
    pipeline(batch > 4, ng, indices, prepare, down);
    parallel(2048 * batch, [&](int l, int u) { combineSlots(dest, w, scalar, y, l, u); }, 256);
}

static optional<Team> persistent;
struct Session {
    Session() {
        if (!persistent)
            persistent.emplace();
    }
    ~Session() { generation.value.store(-2, memory_order_release); }
};
void endTeam() {
    persistent.reset();
}

void startDecode() {
    // Fixed M4 profile. One controlling thread and seven other CPU workers.
    committed = 0;
    invalidateKeys();
}

template <bool positions>
static void decodeRange(int pos, void *streams, void *logits, int batch, void *input, void *history,
                        int pending, int prior, void *context, LayerCallback callback) {
    {
        Session session;
        string root = "language_model.model";
        float *x = (float *)streams, a[2048 * T], b[2048 * T], g[T * 4];
        for (int i = positions ? 0 : firstLayer; i < 40; i++) {
            string n = root + ".layers." + to_string(i);
            if (callback && prior && callback(context, i))
                return;
            if (positions && i == 1)
                pleBatch(batch, n + ".ple", x, (float *)input, (float *)history, pos);
            mixStreams(batch, n + ".attn_hyper_connection", x, a, g);
            if (i % 4 == 3)
                attention(batch, n + ".self_attn", a, b, pos, i);
            else
                recurrent<positions>(batch, n + ".linear_attn", a, b, pos, i, pending, prior);
            // The rest of this layer never writes to its time-dependent state.
            if (callback && !prior)
                callback(context, i + 1);
            parallel(batch * 8192, [&](int l, int u) { addStreams(x, b, g, l, u); }, 512);
            mixStreams(batch, n + ".mlp_hyper_connection", x, a, g);
            expertBlock(batch, n + ".mlp", a, b);
            parallel(batch * 8192, [&](int l, int u) { addStreams(x, b, g, l, u); }, 512);
        }
        if (callback && prior && callback(context, 40))
            return;
        mixStreams(batch, root + ".hyper_connection_mixer", x, a, nullptr);
        pairProj(batch, "language_model.lm_head", a, (float *)logits);
    }
}
void decodeCPU(int pos, void *streams, void *logits, int batch) {
    decodeRange<false>(pos, streams, logits, batch, nullptr, nullptr, committed, 0, nullptr, nullptr);
}
void decodePositions(int pos, void *streams, void *logits, int batch, void *input, void *history,
                     int pending, int prior, void *context, LayerCallback callback) {
    assert(batch > 0 && batch <= 4 && pending >= 0 && pending <= 8 && prior >= 0 && prior <= 5);
    decodeRange<true>(pos, streams, logits, batch, input, history, pending, prior, context, callback);
}
// Expand packed Q6 rows once to build the optional MTP sign index.
struct alignas(128) CandidateRow {
    int8_t data[2048];
    B scale[32], bias[32];

    void use(const Matrix &m, int id) {
        assert(m.width == 6 && m.group == 64 && m.cols == 2048 && id >= 0 && id < m.rows);
        const U *in = m.w + id * 1536;

        memcpy(scale, m.s + id * 64, sizeof scale);
        memcpy(bias, m.b + id * 64, sizeof bias);
        for (int i = 0; i < 2048; i += 64) {
            auto bytes = vld3q_u8(in);
            auto a = bytes.val[0], b = bytes.val[1], c = bytes.val[2];
            vst1q_s8(data + i, vreinterpretq_s8_u8(a & 63));
            vst1q_s8(data + i + 16, vreinterpretq_s8_u8(((a >> 6) | (b << 2)) & 63));
            vst1q_s8(data + i + 32, vreinterpretq_s8_u8(((b >> 4) | (c << 4)) & 63));
            vst1q_s8(data + i + 48, vreinterpretq_s8_u8(c >> 2));
            in += 48;
        }
    }
};
// This index is only consulted by MTP. No approximation is allowed in
// the full verification pass. The index comes entirely from the checkpoint.
static bool alwaysSearch = false;
static int winID;
static double strength;
static int boundarySearch = 0, secondID = -1;
static double secondMass = 0;
void setBoundarySearch(int mode) {
    // 0 is normal, 1 saves a possible sibling, 2 scores every word.
    boundarySearch = mode;
}
int secondProposal() {
    return secondID;
}
double secondStrength() {
    return secondMass;
}
extern "C" int proposeWinner() {
    return winID;
}
extern "C" double proposeStrength() {
    return strength;
}
static constexpr int vocabSize = 248320, spanSize = 64, rowsPerVote = vocabSize / spanSize;
struct alignas(128) Sketch {
    uint8_t bits[256];
};
static vector<Sketch> signs;
static uint8_t bitsOf8(uint8x8_t v) {
    const uint8x8_t mask = {1, 2, 4, 8, 16, 32, 64, 128};
    return vaddv_u8(vand_u8(v, mask));
}
static void toBits(uint8_t *out, const float *v) {
    for (int j = 0; j < 2048; j += 8) {
        auto low = vmovn_u32(vcgeq_f32(vld1q_f32(v + j), vdupq_n_f32(0)));
        auto high = vmovn_u32(vcgeq_f32(vld1q_f32(v + j + 4), vdupq_n_f32(0)));
        out[j / 8] = bitsOf8(vmovn_u16(vcombine_u16(low, high)));
    }
}
static void expandRow(const Matrix &m, int i, float *unpacked) {
    CandidateRow row;
    row.use(m, i);
    for (int j = 0; j < 2048; j += 64) {
        float s = bf(row.scale[j / 64]), b = bf(row.bias[j / 64]);
        for (int k = 0; k < 64; k++)
            unpacked[j + k] = s * row.data[j + (k % 4) * 16 + k / 4] + b;
    }
}
extern "C" void prepareDraftSearch(int scanAll) {
    alwaysSearch = scanAll != 0;
    if (!signs.empty())
        return;
    const auto &m = weights.at("language_model.lm_head");
    assert(m.cols == 2048 && m.rows == vocabSize && m.width == 6);
    signs.resize(vocabSize);
    Session run;
    parallel(
        vocabSize,
        [&](int lo, int hi) {
            alignas(128) float decoded[2048];
            for (int i = lo; i < hi; i++) {
                expandRow(m, i, decoded);
                toBits(signs[i].bits, decoded);
            }
        },
        128);
}
static int hamming(const uint8_t *q, const uint8_t *w) {
    uint8x16_t v[4]{};
#pragma unroll
    for (int k = 0; k < 16; k++) {
        auto changed = veorq_u8(vld1q_u8(q + 16 * k), vld1q_u8(w + 16 * k));
        v[k & 3] = vaddq_u8(v[k & 3], vcntq_u8(changed));
    }
    return vaddlvq_u8(vaddq_u8(vaddq_u8(v[0], v[1]), vaddq_u8(v[2], v[3])));
}
static uint8_t seen[vocabSize];
static float estimates[rowsPerVote];
static int selectedRow[rowsPerVote];
static void rankDraft(const Matrix &m, const Pack &p, const float *a, const uint32_t *ids, int n,
                      const float *result) {
    memset(seen, 0, sizeof seen);
    float high = -INFINITY;
    for (int i = 0; i < n; i++) {
        seen[ids[i]] = 1;
        if (result[i] > high) {
            winID = ids[i];
            high = result[i];
        }
    }
    int extra = 0;
    float runner = -INFINITY;
    for (int i = 0; i < n; i++)
        if (int(ids[i]) != winID)
            runner = max(runner, result[i]);
    if (alwaysSearch || high - runner < 2.5f) {
        Sketch query;
        toBits(query.bits, a);
        extra = rowsPerVote;
        parallel(
            extra,
            [&](int lo, int hi) {
                for (int i = lo; i < hi; i++) {
                    int first = i * spanSize, pick = first, score = 2049;
                    for (int j = first; j < first + spanSize; j++) {
                        int d = hamming(query.bits, signs[j].bits);
                        if (d < score) {
                            score = d;
                            pick = j;
                        }
                    }
                    selectedRow[i] = pick;
                    estimates[i] = r(row<6, 64>(m, pick, p));
                }
            },
            8);
    }
    for (int j = 0; j < extra; j++) {
        int id = selectedRow[j];
        if (seen[id]) {
            estimates[j] = -INFINITY;
            continue;
        }
        if (estimates[j] > high) {
            winID = id;
            high = estimates[j];
        }
    }
    double z = 0;
    for (int i = 0; i < n; i++)
        if (result[i] >= high - 12)
            z += exp(double(result[i] - high));
    for (int j = 0; j < extra; j++)
        if (estimates[j] >= high - 12)
            z += exp(double(estimates[j] - high));
    strength = 1 / z;
    assert(z >= 1);
    if (boundarySearch == 1) {
        float bestOther = -INFINITY;
        secondID = -1;
        auto consider = [&](int id, float value) {
            if (id != winID && value > bestOther) {
                bestOther = value;
                secondID = id;
            }
        };
        for (int i = 0; i < n; ++i)
            consider(ids[i], result[i]);
        for (int i = 0; i < extra; ++i)
            consider(selectedRow[i], estimates[i]);
        secondMass = exp(double(bestOther - high)) / z;
    }
}
// A small list from already evaluated scores. Each slot comes from a distinct
// 128-row group. No output from future steps enters the draft.
extern "C" int recentRows(const float *scores, int *ids) {
    array<int, vocabSize / 128> candidates;
    for (int i = 0; i < int(candidates.size()); i++) {
        const int best = selectBest(scores + 128 * i, 128);
        if (best < 0)
            return -1;
        candidates[i] = 128 * i + best;
    }
    auto higher = [&](int a, int b) { return scores[a] == scores[b] ? a < b : scores[a] > scores[b]; };
    nth_element(candidates.begin(), candidates.begin() + 64, candidates.end(), higher);
    copy_n(candidates.data(), 64, ids);
    // The global maximum is among the top block winners. Keep the same
    // tie rule and candidate order, without rescanning the full logits.
    return *min_element(ids, ids + 64, higher);
}

void draftCPU(int pos, void *embedding, void *hidden, void *keys, void *values, void *ids, int n,
              void *result, void *newHidden) {
    Session session;
    float e[2048], h[8192], x[8192], a[2048], b[2048], g[4];
    norm("mtp.pre_fc_norm_embedding", (float *)embedding, a, 1, 2048, true);
    pairProj(1, "mtp.fc_embedding", a, e);
    norm("mtp.pre_fc_norm_hidden", (float *)hidden, h, 1, 8192, true);
    pairProj(4, "mtp.fc_hidden", h, x);
    for (int j = 0; j < 8192; j++)
        x[j] = r(x[j] + e[j % 2048]);
    string layer = "mtp.layers.0";
    mixStreams(1, layer + ".attn_hyper_connection", x, a, g);
    state[40][0] = keys;
    state[40][1] = values;
    attention(1, layer + ".self_attn", a, b, pos, 40, n == 0);
    if (n == 0)
        return;
    inject(x, b, g);
    mixStreams(1, layer + ".mlp_hyper_connection", x, a, g);
    expertBlock(1, layer + ".mlp", a, b);
    inject(x, b, g);
    memcpy(newHidden, x, sizeof(x));
    mixStreams(1, "mtp.hyper_connection_mixer", x, a, nullptr);
    if (boundarySearch == 2) {
        // Reuse the full projection at the first group boundary while
        // Metal verifies the first group. Do not also run a shortlist.
        static float logits[vocabSize];
        pairProj(1, "language_model.lm_head", a, logits);
        winID = selectBest(logits, vocabSize);
        assert(winID >= 0);
        const float top = logits[winID];
        double z = 0;
        for (float value : logits)
            if (value >= top - 12)
                z += exp(double(value - top));
        strength = 1 / z;
        return;
    }
    Pack p;
    p.init(a, 2048, 64, 6);
    auto &m = weights.at("language_model.lm_head");
    parallel(n, [&](int l, int u) {
        for (int j = l; j < u; j++) {
            int id = ((uint32_t *)ids)[j];
            ((float *)result)[j] = r(row<6, 64>(m, id, p));
        }
    });
    rankDraft(m, p, a, (const uint32_t *)ids, n, (const float *)result);
}
void observeCPU(int pos, int batch, void *embeddings, void *hidden, void *keys, void *values) {
    assert(batch >= 1 && batch <= 8);
    Session session;
    float e[T * 2048], h[T * 8192], x[T * 8192], a[T * 2048];
    parallel(
        batch,
        [&](int l, int u) {
            for (int t = l; t < u; t++) {
                norm("mtp.pre_fc_norm_embedding", (float *)embeddings + 2048 * t, a + 2048 * t, 1, 2048,
                     true);
                norm("mtp.pre_fc_norm_hidden", (float *)hidden + 8192 * t, h + 8192 * t, 1, 8192, true);
            }
        },
        1);
    pairProj(batch, "mtp.fc_embedding", a, e);
    for (int i = 0; i < batch * 4; i += 8)
        pairProj(min(8, batch * 4 - i), "mtp.fc_hidden", h + 2048 * i, x + 2048 * i);
    parallel(
        8192 * batch,
        [&](int l, int u) {
            for (int j = l; j < u; j++)
                x[j] = r(x[j] + e[(j / 8192) * 2048 + j % 2048]);
        },
        512);
    string layer = "mtp.layers.0";
    mixStreams(batch, layer + ".attn_hyper_connection", x, a, nullptr);
    state[40][0] = keys;
    state[40][1] = values;
    attention(batch, layer + ".self_attn", a, nullptr, pos, 40, true);
}

extern "C" int selectBest(const float *x, int n) {
    assert(n > 0 && n % 16 == 0);
    float32x4_t a = vdupq_n_f32(-__builtin_inff()), b = a, c = a, d = a;
    for (int j = 0; j < n; j += 16) {
        a = vmaxq_f32(a, vld1q_f32(x + j));
        b = vmaxq_f32(b, vld1q_f32(x + j + 4));
        c = vmaxq_f32(c, vld1q_f32(x + j + 8));
        d = vmaxq_f32(d, vld1q_f32(x + j + 12));
    }
    const float m = vmaxvq_f32(vmaxq_f32(vmaxq_f32(a, b), vmaxq_f32(c, d)));
    if (!__builtin_isfinite(m))
        return -1;
    const auto target = vdupq_n_f32(m);
    for (int j = 0; j < n; j += 8) {
        if (vmaxvq_u32(
                vorrq_u32(vceqq_f32(vld1q_f32(x + j), target), vceqq_f32(vld1q_f32(x + j + 4), target)))) {
            for (int i = j; i < j + 8; i++)
                if (x[i] == m)
                    return i;
        }
    }
    return -1;
}
