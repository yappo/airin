#include <metal_stdlib>
using namespace metal;

constant bool use_bf16 [[function_constant(0)]];
inline float activation(float value) {
    return use_bf16 ? float(bfloat(value)) : value;
}

inline float read_bf(device const uchar *w, uint i) {
    return as_type<float>((uint(w[2*i]) << 16) | (uint(w[2*i+1]) << 24));
}
inline float sigmoidf(float x) { return 1.f / (1.f + exp(-x)); }
// The checkpoint uses BF16 elementwise activations. The rounded reciprocal
// and the subtraction on the positive branch both affect the stored value.
inline float activation_sigmoid(float x) {
    float denominator = activation(1.f + activation(precise::exp(abs(x))));
    float tail = activation(1.f / denominator);
    return x < 0 ? tail : activation(1.f - tail);
}
inline float siluf(float x) { return x * activation_sigmoid(x); }

// The quantized Qwen4 residual mixer activates the full-precision dot
// product before storing its gate or activation in BF16.
inline float projection_output(float sum, uint mode) {
    if (mode == 1) return activation(0.25f * sum * sigmoidf(0.25f * sum));
    if (mode == 2) return sum;
    if (mode == 3) return activation(2.f * sigmoidf(0.25f * sum));
    return activation(sum);
}
kernel void copy_floats(device const float *x, device float *out, uint i [[thread_position_in_grid]]) { out[i]=x[i]; }

// Eight consecutive values share one affine scale in every checkpoint layout.
// Byte loads also accept tensors starting at a non-aligned safetensors offset.
template<uint bits>
inline float affine_row(device const uchar *w, device const uchar *scales, device const uchar *biases,
                        device const float *x, uint cols, uint group, uint lane) {
    float result = 0;
    for (uint col = lane * 8; col < cols; col += 256) {
        device const uchar *bytes = w + col / 8 * bits;
        float dot = 0, inputSum = 0;
        for (uint j = 0; j < 8; ++j) {
            constexpr uint mask = (1u << bits) - 1;
            uint bit = j * bits, packed = bytes[bit / 8];
            if ((bit % 8) + bits > 8) packed |= uint(bytes[bit / 8 + 1]) << 8;
            float quantized = float((packed >> (bit % 8)) & mask);
            float value = x[col+j];
            dot = fma(quantized,value,dot);
            inputSum += value;
        }
        result += fma(dot,read_bf(scales,col/group),inputSum*read_bf(biases,col/group));
    }
    return result;
}

// One SIMD group computes one output row. The selected expert remains on the GPU.
kernel void affine_mv(device const uchar *weights, device const uchar *scales,
                      device const uchar *biases, device const float *input,
                      device float *output, device const uint *experts,
                      constant uint *p, uint tid [[thread_position_in_grid]]) {
    uint lane = tid % 32, row = tid / 32, rows = p[0], cols = p[1];
    uint bits = p[2], group = p[3], slot = row / rows;
    uint plane = p[4] == 2 ? slot : (p[4] == 1 ? experts[slot] : 0);
    uint actual = plane * rows + row % rows;
    device const uchar *w = weights + p[7] + ulong(actual) * (cols * bits / 8);
    device const float *x = input + ((p[5] == 2 ? slot / 8 : (p[5] ? slot : 0)) * cols);
    device const uchar *s = scales+p[8]+actual*(cols/group)*2;
    device const uchar *b = biases+p[9]+actual*(cols/group)*2;
    float sum;
    if (bits == 4) sum=affine_row<4>(w,s,b,x,cols,group,lane);
    else if (bits == 6) sum=affine_row<6>(w,s,b,x,cols,group,lane);
    else sum=affine_row<8>(w,s,b,x,cols,group,lane);
    sum = simd_sum(sum);
    if (!lane) output[row] = projection_output(sum,p[6]);
}

// The caller supplies a word-aligned base and the byte inset of this octet.
// A packed byte vector can start at any byte in the mapped checkpoint.
template<uint bits>
inline uint2 packed_words(device const uchar *aligned, uint inset) {
    uint low = 0, high = 0;
    if constexpr (bits == 6) {
        device const uchar *p = aligned + inset;
        low = uint(p[0]) | (uint(p[1]) << 8) | (uint(p[2]) << 16);
        high = uint(p[3]) | (uint(p[4]) << 8) | (uint(p[5]) << 16);
    } else if (inset) {
        device const packed_uchar4 *p = reinterpret_cast<device const packed_uchar4 *>(aligned + inset);
        low = as_type<uint>(p[0]);
        if constexpr (bits == 8) high = as_type<uint>(p[1]);
    } else {
        device const uint *p = reinterpret_cast<device const uint *>(aligned);
        low = p[0];
        if constexpr (bits == 8) high = p[1];
    }
    if constexpr (bits == 4) high = low >> 16;
    return uint2(low, high);
}

template<uint bits>
inline float packed_dot(device const uchar *aligned, uint inset, float4 a, float4 b) {
    uint2 words = packed_words<bits>(aligned, inset);
    uint low = words.x, high = words.y;
    constexpr uint mask = (1u << bits) - 1;
    float dot = 0;
    for (uint j = 0; j < 4; ++j) dot = fma(float((low >> (bits * j)) & mask), a[j], dot);
    for (uint j = 0; j < 4; ++j) dot = fma(float((high >> (bits * j)) & mask), b[j], dot);
    return dot;
}

// Reuse each group of eight activations and its sum across four output rows.
// The eight products, lane accumulation and SIMD reduction use the same order
// as affine_row. File-backed weights may start at any byte in a safetensors shard.
template<uint bits>
inline void affine_four_rows(device const uchar *w, device const uchar *scales,
                             device const uchar *biases, device const float *input,
                             device float *out, uint cols, uint group, uint mode, uint lane, uint inset) {
    uint weightStride = cols * bits / 8, scaleStride = cols / group * 2;
    uint groupShift = ctz(group);
    float sums[4] = {};
    for (uint col = lane * 8; col < cols; col += 256) {
        device const float4 *x = reinterpret_cast<device const float4 *>(input + col);
        float4 a = x[0], b = x[1];
        float total = 0;
        for (uint j = 0; j < 4; ++j) total += a[j];
        for (uint j = 0; j < 4; ++j) total += b[j];
        for (uint r = 0; r < 4; ++r) {
            device const uchar *packed = w + r * weightStride + col / 8 * bits;
            float dot = packed_dot<bits>(packed, inset, a, b);
            float scale = read_bf(scales + r * scaleStride, col >> groupShift);
            float bias = read_bf(biases + r * scaleStride, col >> groupShift);
            sums[r] += fma(dot, scale, total * bias);
        }
    }
    for (uint r = 0; r < 4; ++r) {
        float sum = simd_sum(sums[r]);
        if (!lane) out[r] = projection_output(sum, mode);
    }
}

kernel void affine_mv_four(device const uchar *weights, device const uchar *scales,
                           device const uchar *biases, device const float *input,
                           device float *output, device const uint *experts,
                           constant uint *p, uint tid [[thread_position_in_grid]]) {
    uint lane = tid % 32, row = (tid / 32) * 4, rows = p[0], cols = p[1];
    uint bits = p[2], group = p[3], slot = row / rows;
    uint plane = p[4] == 2 ? slot : (p[4] == 1 ? experts[slot] : 0);
    uint actual = plane * rows + row % rows;
    device const uchar *w = weights + (p[7] & ~3u) + ulong(actual) * (cols * bits / 8);
    uint meta = actual * (cols / group) * 2;
    device const uchar *s = scales + p[8] + meta, *b = biases + p[9] + meta;
    device const float *x = input + ((p[5] == 2 ? slot / 8 : (p[5] ? slot : 0)) * cols);
    if (bits == 4) affine_four_rows<4>(w,s,b,x,output+row,cols,group,p[6],lane,p[7] & 3u);
    else if (bits == 6) affine_four_rows<6>(w,s,b,x,output+row,cols,group,p[6],lane,p[7] & 3u);
    else affine_four_rows<8>(w,s,b,x,output+row,cols,group,p[6],lane,p[7] & 3u);
}

// A SIMD group computes a tile of two output rows by four prompt positions.
// Keep each activation octet in registers across rows, and share each
// unpacked weight across all four positions. The scalar dot order is unchanged.
template <uint bits, uint positions>
inline void prompt_tile(device const uchar *weights, device const uchar *scales, device const uchar *biases,
                        device const float *input, device float *out, constant uint *p, uint lane, uint row,
                        uint first) {
    uint rows = p[0], cols = p[1], group = p[3], tokens = p[4], inset = p[6] & 3u;
    uint weightStride = cols * bits / 8, metaStride = cols / group * 2;
    device const uchar *w = weights + (p[6] & ~3u) + ulong(row) * weightStride;
    device const uchar *s = scales + p[7] + row * metaStride, *b = biases + p[8] + row * metaStride;
    vec<float, positions> sums[2] = {};
    for (uint col = lane * 8; col < cols; col += 256) {
        float4 lo[positions], hi[positions];
        vec<float, positions> totals = 0;
        for (uint t = 0; t < positions; ++t) {
            device const float4 *x =
                reinterpret_cast<device const float4 *>(input + min(first + t, tokens - 1) * cols + col);
            lo[t] = x[0];
            hi[t] = x[1];
            for (uint j = 0; j < 4; ++j)
                totals[t] += lo[t][j];
            for (uint j = 0; j < 4; ++j)
                totals[t] += hi[t][j];
        }
        for (uint r = 0; r < 2 && row + r < rows; ++r) {
            uint2 words = packed_words<bits>(w + r * weightStride + col / 8 * bits, inset);
            vec<float, positions> dot = 0;
            for (uint j = 0; j < 8; ++j) {
                float q = float(((j < 4 ? words.x : words.y) >> (bits * (j % 4))) & ((1u << bits) - 1));
                for (uint t = 0; t < positions; ++t)
                    dot[t] = fma(q, j < 4 ? lo[t][j % 4] : hi[t][j % 4], dot[t]);
            }
            uint g = col >> ctz(group);
            sums[r] +=
                fma(dot, vec<float, positions>(read_bf(s + r * metaStride, g)), totals * read_bf(b + r * metaStride, g));
        }
    }
    for (uint r = 0; r < 2 && row + r < rows; ++r) {
        for (uint t = 0; t < positions; ++t) {
            float v = simd_sum(sums[r][t]);
            if (!lane && first + t < tokens)
                out[(first + t) * rows + row + r] = projection_output(v, p[5]);
        }
    }
}
template <uint bits>
inline void prompt_positions(device const uchar *weights, device const uchar *scales, device const uchar *biases,
                             device const float *input, device float *out, constant uint *p,
                             uint lane, uint row, uint first) {
    uint remaining = p[4] - first;
    switch (min(4u, remaining)) {
        case 1: {
            uint rows = p[0], cols = p[1], group = p[3];
            if (rows % 4 != 0) {
                prompt_tile<bits,2>(weights, scales, biases, input, out, p, lane, row, first);
                break;
            }
            // Two adjacent row pairs share the existing four-row matrix-vector kernel.
            if (row % 4 != 0) break;
            uint metaStride = cols / group * 2;
            affine_four_rows<bits>(weights + (p[6] & ~3u) + ulong(row) * (cols * bits / 8),
                                   scales + p[7] + row * metaStride, biases + p[8] + row * metaStride,
                                   input + first * cols, out + first * rows + row, cols, group, p[5], lane, p[6] & 3u);
            break;
        }
        case 2: prompt_tile<bits,2>(weights, scales, biases, input, out, p, lane, row, first); break;
        case 3: prompt_tile<bits,3>(weights, scales, biases, input, out, p, lane, row, first); break;
        default: prompt_tile<bits,4>(weights, scales, biases, input, out, p, lane, row, first);
    }
}
kernel void affine_prompt(device const uchar *weights, device const uchar *scales, device const uchar *biases,
                          device const float *input, device float *out, constant uint *p,
                          uint tid [[thread_position_in_grid]]) {
    uint rowTiles = (p[0] + 1) / 2, row = (tid / 32 % rowTiles) * 2, first = (tid / 32 / rowTiles) * 4,
         lane = tid % 32;
    if (p[2] == 4)
        prompt_positions<4>(weights, scales, biases, input, out, p, lane, row, first);
    else if (p[2] == 6)
        prompt_positions<6>(weights, scales, biases, input, out, p, lane, row, first);
    else
        prompt_positions<8>(weights, scales, biases, input, out, p, lane, row, first);
}

// Gate and up use the same input and expert route. Compute two rows from
// each matrix, preserving both BF16 projection stores before the SiLU product.
template <uint bits>
inline void gated_rows(device const uchar *gw, device const uchar *gs, device const uchar *gb,
                       device const uchar *uw, device const uchar *us, device const uchar *ub,
                       device const float *x, device float *out, constant uint *p, uint row, uint lane) {
    uint cols = p[1], group = p[3], weightStride = cols * bits / 8, metaStride = cols / group * 2;
    gw += (p[5] & ~3u) + ulong(row) * weightStride;
    uw += (p[8] & ~3u) + ulong(row) * weightStride;
    gs += p[6] + row * metaStride;
    gb += p[7] + row * metaStride;
    us += p[9] + row * metaStride;
    ub += p[10] + row * metaStride;
    float gates[2] = {}, ups[2] = {};
    for (uint col = lane * 8; col < cols; col += 256) {
        device const float4 *input = reinterpret_cast<device const float4 *>(x + col);
        float4 a = input[0], b = input[1];
        float total = 0;
        for (uint j = 0; j < 4; ++j)
            total += a[j];
        for (uint j = 0; j < 4; ++j)
            total += b[j];
        for (uint r = 0; r < 2; ++r) {
            uint byte = r * weightStride + col / 8 * bits, g = col >> ctz(group);
            float gate = packed_dot<bits>(gw + byte, p[5] & 3u, a, b);
            float up = packed_dot<bits>(uw + byte, p[8] & 3u, a, b);
            gates[r] += fma(gate, read_bf(gs + r * metaStride, g), total * read_bf(gb + r * metaStride, g));
            ups[r] += fma(up, read_bf(us + r * metaStride, g), total * read_bf(ub + r * metaStride, g));
        }
    }
    for (uint r = 0; r < 2; ++r) {
        float gate = activation(simd_sum(gates[r])), up = activation(simd_sum(ups[r]));
        if (!lane)
            out[r] = activation(activation(siluf(gate)) * up);
    }
}
kernel void gated_experts(device const uchar *gw, device const uchar *gs, device const uchar *gb,
                          device const uchar *uw, device const uchar *us, device const uchar *ub,
                          device const float *input, device const uint *indices, device float *out,
                          constant uint *p, uint tid [[thread_position_in_grid]]) {
    uint row = (tid / 32) * 2, slot = row / p[0], lane = tid % 32;
    uint actual = (p[4] ? indices[slot] : 0) * p[0] + row % p[0];
    input += (p[4] ? slot / 8 : 0) * p[1];
    if (p[2] == 4)
        gated_rows<4>(gw, gs, gb, uw, us, ub, input, out + row, p, actual, lane);
    else
        gated_rows<8>(gw, gs, gb, uw, us, ub, input, out + row, p, actual, lane);
}

kernel void dense_bf_mv(device const uchar *w, device const float *x, device float *out,
                        constant uint *p, uint tid [[thread_position_in_grid]]) {
    uint row = tid / 32, lane = tid % 32;
    float s = 0;
    x += (row / p[2]) * p[0];
    for (uint i = lane; i < p[0]; i += 32) s += x[i] * read_bf(w+p[3], (row % p[2]) * p[0] + i);
    s = simd_sum(s);
    if (!lane) out[row] = projection_output(s,p[1]);
}

// Group normalization for hyper-connections, attention heads and gated delta heads.
kernel void norm(device const float *x, device const uchar *w, device float *y,
                 constant uint *p, uint tid [[thread_position_in_grid]]) {
    uint width = p[0], h = tid / 32, lane = tid % 32, start = h * width;
    float s = 0;
    for (uint i = lane; i < width; i += 32) s += x[start+i] * x[start+i];
    float inv = rsqrt(simd_sum(s) / width + 1e-6f);
    for (uint i = lane; i < width; i += 32) {
        float scale = read_bf(w+p[5], (p[1] ? (h % p[3]) * width : 0) + i) + float(p[2]);
        float normalized = x[start+i] * inv;
        // Gated DeltaNet uses a BF16 norm weight and rounds before its
        // multiplication. Centered Qwen4 weights use an FP32 scale.
        y[start+i] = activation((p[2] ? normalized : activation(normalized)) * scale);
    }
}

kernel void elementwise(device const float *a, device const float *b, device float *y,
                        constant uint *p, uint i [[thread_position_in_grid]]) {
    switch (p[0]) {
    case 1: y[i] = activation(activation(siluf(a[i])) * b[i]); break;
    case 2: y[i] = activation(a[i] * sigmoidf(b[i])); break;
    case 3: y[i] = activation(a[i] + b[i]); break;
    }
}

kernel void mix_streams(device const float *normalized, device const float *weights,
                        device float *out, uint i [[thread_position_in_grid]]) {
    uint base = (i / 2048) * 8192 + i % 2048;
    float products[4];
    for(uint h = 0; h < 4; ++h) {
        products[h] = normalized[h*2048+base] * sigmoidf(weights[h*2048+base]);
    }
    out[i] = activation(0.25f * ((products[0]+products[1])+(products[2]+products[3])));
}

kernel void inject_streams(device const float *hyper, device const float *value,
                           device const float *inject, device float *out,
                           uint i [[thread_position_in_grid]]) {
    out[i] = activation(hyper[i] + activation(value[(i / 8192) * 2048 + i % 2048] * inject[i/2048]));
}

// Shared depthwise convolution for DeltaNet and the dilated PLE short convolution.
kernel void convolution(device const float *x, device const uchar *weights, device float *history,
                        device float *out, constant uint *p, uint i [[thread_position_in_grid]]) {
    uint width=p[0], dilation=p[1], length=p[4];
    for (uint t=0; t<p[3]; ++t) {
        uint pos=p[2]+t;
        float s=0;
        for(uint j=0; j<3; ++j) {
            uint lag=(3-j)*dilation;
            if(pos>=lag) s+=history[((pos-lag)%length)*width+i]*read_bf(weights+p[6],4*i+j);
        }
        s+=x[t*width+i]*read_bf(weights+p[6],4*i+3);
        history[(pos%length)*width+i]=x[t*width+i];
        out[t*width+i]=activation(siluf(activation(s)));
    }
}

// One SIMD group normalizes a key or query. Its lane zero also prepares
// one value head's decay and update gate, shared by all 128 state rows.
kernel void prepare_delta(device float *qkv, device const float *a, device const float *b,
                          device const uchar *alog, device const uchar *dt, device float2 *coefficients,
                          constant uint *offsets, uint tid [[thread_position_in_grid]]) {
    uint token = tid / 1024, h = (tid / 32) % 32, lane = tid % 32, base = token * 8192 + h * 128;
    float s = 0;
    for (uint j = 0; j < 4; ++j) {
        float value = qkv[base + lane * 4 + j];
        s = activation(s + activation(value * value));
    }
    float inv = activation(rsqrt(activation(activation(simd_sum(s)) + 1e-6f)));
    for (uint i = lane; i < 128; i += 32)
        qkv[base + i] =
            activation(activation(qkv[base + i] * inv) * (h < 16 ? activation(rsqrt(128.f)) : 1.f));
    if (lane == 0) {
        float z = activation(a[token * 32 + h] + read_bf(dt + offsets[4], h));
        float tail = activation(exp(-abs(z)));
        float softplus = activation(max(z, 0.f) + (tail < 0.00025f ? tail : log(1.f + tail)));
        float decay = exp(-exp(read_bf(alog + offsets[3], h)) * softplus);
        coefficients[token * 32 + h] = float2(decay, activation_sigmoid(b[token * 32 + h]));
    }
}

// A verified prefix retains the original FP32 decay, update scalar and key.
constant uint deltaKeyCount = 2048;
constant uint deltaHeadCount = 32;
constant uint deltaRowCount = 4096;
constant uint deltaEntryFloats = deltaKeyCount + deltaHeadCount + deltaRowCount;

inline float4 apply_delta_updates(float4 values, device const float *updates, uint count, uint row, uint lane) {
    uint head = row / 128, keyHead = head / 2;
    for (uint t = 0; t < count; ++t) {
        device const float *entry = updates + t * deltaEntryFloats;
        float4 key = reinterpret_cast<device const float4 *>(entry + keyHead * 128)[lane];
        values *= entry[deltaKeyCount + head];
        values = fma(key, float4(entry[deltaKeyCount + deltaHeadCount + row]), values);
    }
    return values;
}

template<bool verified>
inline void delta_rows(device const float *qkv, device const float2 *coefficients, device float4 *state,
                       device float *out, device float4 *nextState, device const float *updates, device float *writeLog,
                       constant uint *p, uint tid) {
    uint row = tid / 32, lane = tid % 32, h = row / 128, kh = h / 2;
    float4 values = state[tid];
    if constexpr (verified) {
        values = apply_delta_updates(values, updates, p[1], row, lane);
        if (p[3]) state[tid] = values;
    }
    for (uint t = 0; t < p[0]; ++t) {
        float4 q = reinterpret_cast<device const float4 *>(qkv + kh * 128)[lane];
        float4 k = reinterpret_cast<device const float4 *>(qkv + 2048 + kh * 128)[lane];
        float2 gates = coefficients[t * 32 + h];
        values *= gates.x;
        float s = 0;
        for (uint j = 0; j < 4; ++j)
            s += values[j] * k[j];
        float delta = (qkv[4096 + row] - simd_sum(s)) * gates.y;
        if constexpr (verified) {
            if (p[2]) {
                device float *entry = writeLog + ((p[3] ? 0 : p[1]) + t) * deltaEntryFloats;
                if (row % 256 == 0) reinterpret_cast<device float4 *>(entry + kh * 128)[lane] = k;
                if (lane == 0) {
                    if (row % 128 == 0) entry[deltaKeyCount + h] = gates.x;
                    entry[deltaKeyCount + deltaHeadCount + row] = delta;
                }
            }
        }
        values = fma(k, float4(delta), values);
        float y = 0;
        for (uint j = 0; j < 4; ++j)
            y += values[j] * q[j];
        y = simd_sum(y);
        if (!lane)
            out[t * 4096 + row] = activation(y);
        qkv += 8192;
    }
    if constexpr (verified) {
        if (!p[2]) state[tid] = values;
    } else {
        nextState[tid] = values;
    }
}

kernel void delta_step(device const float *qkv, device const float2 *coefficients, device float4 *state,
                       device float *out, device float4 *nextState, constant uint *p, uint tid [[thread_position_in_grid]]) {
    delta_rows<false>(qkv,coefficients,state,out,nextState,nullptr,nullptr,p,tid);
}

kernel void verified_delta_step(device const float *qkv, device const float2 *coefficients, device float4 *state,
                       device float *out, device const float *updates, device float *writeLog,
                       constant uint *p, uint tid [[thread_position_in_grid]]) {
    delta_rows<true>(qkv,coefficients,state,out,nullptr,updates,writeLog,p,tid);
}

// Match MLX's precise softmax cast to BF16 before the stable ascending
// partition. The last eight entries favor higher expert IDs at a tied cutoff.
kernel void select_experts(device const float *logits, device uint *indices, device float *weights,
                           uint tid [[thread_position_in_grid]]) {
    uint token = tid / 32, lane = tid % 32;
    logits += token * 256; indices += token * 8; weights += token * 8;
    float scores[8], maximum=-INFINITY;
    for(uint i=0;i<8;++i) maximum=max(maximum,logits[32*i+lane]);
    maximum=simd_max(maximum);
    float denominator=0;
    for(uint i=0;i<8;++i) {
        scores[i]=exp(logits[32*i+lane]-maximum);
        denominator+=scores[i];
    }
    denominator=simd_sum(denominator);
    for(uint i=0;i<8;++i) scores[i]=activation(scores[i]/denominator);
    float selectedScores[8], total=0;
    for(int rank=7;rank>=0;--rank) {
        float best=-INFINITY;
        for(uint i=0;i<8;++i) best=max(best,scores[i]);
        best=simd_max(best);
        uint id=0;
        for(uint i=0;i<8;++i) if(scores[i]==best) id=32*i+lane;
        id=simd_max(id);
        if(lane==id%32) scores[id/32]=-INFINITY;
        if(lane==0) indices[rank]=id;
        selectedScores[rank]=best;
        total+=best;
    }
    if(lane<8) weights[lane]=activation(selectedScores[lane]/activation(total));
}

kernel void combine_experts(device const float *routed, device const float *weights,
                            device const float *shared, device const float *gate,
                            device float *out, uint i [[thread_position_in_grid]]) {
    uint token = i / 2048;
    weights += token*8; routed += token*8*2048; gate += token;
    float s=0;
    for(uint k=0;k<8;++k) s=activation(s+activation(weights[k]*routed[k*2048+i%2048]));
    out[i]=activation(activation(s)+activation(activation_sigmoid(gate[0])*shared[i]));
}

kernel void ple_gate(device const float *q, device const float *key, device const float *v,
                     device float *out, uint tid [[thread_position_in_grid]]) {
    uint h=tid/32, lane=tid%32;
    float contribution=0;
    for(uint block=0;block<16;++block) {
        float partial=0;
        uint start=h*2048+block*128+lane*4;
        for(uint j=0;j<4;++j) partial=activation(partial+activation(q[start+j]*key[start+j]));
        float subtotal=activation(simd_sum(partial));
        if(lane==block) contribution=subtotal;
    }
    float g=activation(activation(simd_sum(contribution))/activation(sqrt(2048.f)));
    g=activation_sigmoid(sign(g)*activation(sqrt(max(abs(g),1e-6f))));
    for(uint i=lane;i<2048;i+=32) out[h*2048+i]=activation(g*v[(h/4)*2048+i]);
}

kernel void split_query(device const float *x, device float *q, device float *g,
                        uint i [[thread_position_in_grid]]) {
    uint j=(i/256)*512+i%256;
    q[i]=x[j]; g[i]=x[j+256];
}

inline float rotary_value(device const float *x, constant uint *p, uint i) {
    uint col=i%p[0];
    if(col>=64) return x[i];
    uint j=col%32;
    float theta=float(p[1])*pow(10000000.f,-float(j)/32.f);
    uint start=i-col;
    float a=x[start+j], b=x[start+j+32];
    return activation(col<32 ? a*cos(theta)-b*sin(theta) : b*cos(theta)+a*sin(theta));
}

kernel void rope(device const float *x, device float *y, constant uint *p, uint i [[thread_position_in_grid]]) {
    y[i]=rotary_value(x,p,i);
}

kernel void rope_cache(device const float *x, device bfloat *cache, constant uint *p, uint i [[thread_position_in_grid]]) {
    cache[i]=bfloat(rotary_value(x,p,i));
}

kernel void store_values(device const float *x, device bfloat *cache, uint i [[thread_position_in_grid]]) {
    cache[i]=bfloat(x[i]);
}

kernel void index_pool(device const float *key, device float *sum, device float *average,
                       constant uint *p, uint i [[thread_position_in_grid]]) {
    float total=(p[0]%4 ? sum[i] : 0.f)+key[i];
    sum[i]=total; average[i]=activation(total*0.25f);
}

kernel void index_scores(device const float *q, device const bfloat *key, device float *scores,
                         uint tid [[thread_position_in_grid]]) {
    uint block=tid/32,lane=tid%32;
    float score=0;
    for(uint h=0;h<4;++h) {
        float dot=0;
        for(uint j=lane;j<128;j+=32) dot+=q[128*h+j]*float(key[128*block+j]);
        score+=max(0.f,simd_sum(dot));
    }
    if(!lane) scores[block]=score*rsqrt(128.f);
}

// Scores are nonnegative floats. Select the 512th greatest bit pattern,
// then include tied blocks from the highest index, as in MLX's sorted suffix.
kernel void index_select(device const float *scores, device uint *blocks, constant uint *p,
                         uint tid [[thread_position_in_threadgroup]]) {
    // Find the exact 512th score, four bits per pass. Each SIMD group uses its
    // own histogram, and rank tracks the number still needed in the chosen bin.
    threadgroup atomic_uint bins[64];
    threadgroup uint prefix, rank;
    if(tid==0) { prefix=0; rank=512; }
    uint mask=0;
    for(int shift=28;shift>=0;shift-=4) {
        if(tid<64) atomic_store_explicit(&bins[tid],0u,memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint match=prefix;
        for(uint j=tid;j<p[0];j+=128) {
            uint key=as_type<uint>(scores[j]);
            if((key&mask)==match)
                atomic_fetch_add_explicit(&bins[(tid/32)*16+((key>>shift)&15)],1u,memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(tid==0) {
            for(int digit=15;digit>=0;--digit) {
                uint count=0;
                for(uint group=0;group<4;++group)
                    count+=atomic_load_explicit(&bins[group*16+digit],memory_order_relaxed);
                if(rank<=count) { prefix|=uint(digit)<<shift; break; }
                rank-=count;
            }
        }
        mask|=15u<<shift;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if(tid>=32) return;
    uint lane=tid, threshold=prefix, available=rank, remaining=512;
    for(uint base=0;base<p[0];base+=32) {
        uint j=p[0]-1-(base+lane);
        uint key=j<p[0]?as_type<uint>(scores[j]):0;
        uint tied=j<p[0] && key==threshold;
        uint ordinal=simd_prefix_exclusive_sum(tied);
        uint take=j<p[0] && (key>threshold || (tied && ordinal<available));
        uint rank=simd_prefix_exclusive_sum(take);
        if(take) blocks[remaining-1-rank]=j;
        remaining-=simd_sum(take);
        available-=min(available,simd_sum(tied));
    }
}

// Complete blocks are in chronological order, followed by the 0..3 newest tokens.
inline uint cache_position(uint slot, uint length, device const uint *blocks) {
    if(length<=2048) return slot;
    if(slot<2048) return blocks[slot/4]*4+slot%4;
    return length-length%4+slot-2048;
}

// Four adjacent query heads share one KV head. Each lane reads the key once
// and accumulates each head's dot product in the original column order.
kernel void score_keys(device const float *q, device const bfloat *keys, device float *scores,
                       device const uint *blocks, constant uint *p, uint tid [[thread_position_in_grid]]) {
    uint entry = tid / 32, lane = tid % 32, slot = entry % p[0];
    uint head = (entry / p[0]) * 4;
    uint t = cache_position(slot, p[1], blocks);
    uint key = (t * 2 + head / 8) * 256;
    float sums[4] = {};
    for (uint col = lane; col < 256; col += 32) {
        float value = float(keys[key + col]);
        for (uint h = 0; h < 4; ++h) sums[h] += q[(head + h) * 256 + col] * value;
    }
    for (uint h = 0; h < 4; ++h) {
        float sum = simd_sum(sums[h]);
        if (!lane) scores[(head + h) * p[0] + slot] = sum / 16.f;
    }
}
kernel void softmax_rows(device float *scores, constant uint *p, uint tid [[thread_position_in_grid]]) {
    uint h=tid/32,lane=tid%32;
    device float *v=scores+h*p[0];
    float m=-INFINITY;
    for(uint i=lane;i<p[0];i+=32) m=max(m,v[i]);
    m=simd_max(m);
    float s=0;
    for(uint i=lane;i<p[0];i+=32) { v[i]=exp(v[i]-m);s+=v[i]; }
    s=simd_sum(s);
    for(uint i=lane;i<p[0];i+=32) v[i]/=s;
}
kernel void sparse_softmax_rows(device float *scores, device const uint *blocks, constant uint *p,
                                uint head [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]]) {
    threadgroup uint masks[16][8];
    threadgroup float values[2051];
    threadgroup float maxima[4], denominator;
    const uint lane = tid % 32, group = tid / 32, width = p[0], length = p[1];
    device float *row = scores + head * width;
    float localMax = -INFINITY;
    for (uint i = tid; i < width; i += 128) localMax = max(localMax, row[i]);
    float groupMax = simd_max(localMax);
    if (lane == 0) maxima[group] = groupMax;
    // In mask r, bit k is set when the kth compact block in this chunk
    // has an original block index congruent to r modulo eight.
    for (uint part = group; part < 16; part += 4) {
        uint residue = blocks[part * 32 + lane] & 7;
        for (uint r = 0; r < 8; ++r) {
            uint mask = simd_or(residue == r ? (1u << lane) : 0);
            if (lane == r) masks[part][r] = mask;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float maximum = max(max(maxima[0], maxima[1]), max(maxima[2], maxima[3]));
    for (uint i = tid; i < width; i += 128) values[i] = exp(row[i] - maximum);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Match the dense kernel's FP32 order. Lane L sums original positions
    // t % 32 == L in chronological order, then participates in simd_sum.
    if (group == 0) {
        float subtotal = 0;
        for (uint part = 0; part < 16; ++part) {
            uint remaining = masks[part][lane / 4];
            while (remaining) {
                uint slot = (part * 32 + ctz(remaining)) * 4 + lane % 4;
                subtotal += values[slot];
                remaining &= remaining - 1;
            }
        }
        uint tail = length % 4, firstLane = (length - tail) % 32;
        if (lane >= firstLane && lane - firstLane < tail) subtotal += values[2048 + lane - firstLane];
        float sum = simd_sum(subtotal);
        if (lane == 0) denominator = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < width; i += 128) row[i] = values[i] / denominator;
}

kernel void attend(device const float *scores, device const bfloat *values, device const float *gate,
                   device float *out, device const uint *blocks, constant uint *p, uint i [[thread_position_in_grid]]) {
    uint head = i / 256, col = i % 256, width = p[0], length = p[1];
    scores += head * width;
    values += (head / 8) * 256 + col;
    float s = 0;
    // The sparse index selects entire four-token blocks in chronological order.
    // Resolve the address once per block and issue its four independent loads.
    for (uint block = 0; block < width / 4; ++block) {
        uint first = length <= 2048 ? block : blocks[block];
        device const bfloat *v = values + first * 4 * 512;
        for (uint j = 0; j < 4; ++j) s += scores[block * 4 + j] * float(v[j * 512]);
    }
    for (uint j = 0; j < width % 4; ++j) {
        s += scores[width - width % 4 + j] * float(values[(length - length % 4 + j) * 512]);
    }
    out[i]=activation(activation(s)*activation_sigmoid(gate[i]));
}

// Sort the at most 128 routed slots on-device. Each entry records its original
// output slot, the start and length of its expert run, and its expert ID.
kernel void order_experts(device const uint *ids, device uint4 *sorted, constant uint *p,
                          uint slot [[thread_position_in_grid]]) {
    uint first = 0, count = 0, before = 0, id = ids[slot];
    for (uint j=0; j<p[0]; ++j) {
        uint other = ids[j];
        first += other < id;
        count += other == id;
        before += other == id && j < slot;
    }
    sorted[first+before] = uint4(slot,first,count,id);
}
// Each SIMD group computes four rows for two inputs that selected the same expert.
// The gate uses two rows each of gate and up. The down projection uses four rows
// of one matrix. Each input retains its scalar dot products and reduction order.
template <bool gate>
inline void expert_pair_rows(device const uchar *weight, device const uchar *scale, device const uchar *bias,
                             device const uchar *up, device const uchar *upScale, device const uchar *upBias,
                             device const float *input, device float *output, constant uint *p,
                             uint firstRow, uint2 slots, uint row, uint lane) {
    uint rows = p[0], cols = p[1], metaStride = cols / 64 * 2, weightStride = cols / 2;
    uint weightOffset = gate ? p[5] : p[7];
    uint scaleOffset = gate ? p[6] : p[8];
    uint biasOffset = gate ? p[7] : p[9];
    weight += (weightOffset & ~3u) + ulong(firstRow) * weightStride;
    scale += scaleOffset + firstRow * metaStride;
    bias += biasOffset + firstRow * metaStride;
    if (gate) {
        up += (p[8] & ~3u) + ulong(firstRow) * weightStride;
        upScale += p[9] + firstRow * metaStride;
        upBias += p[10] + firstRow * metaStride;
    }
    uint2 inputs = gate ? slots / 8u : slots;
    float2 sums[4] = {};
    for (uint col = lane * 8; col < cols; col += 256) {
        float2 x[8], inputSum = 0;
        for (uint j = 0; j < 8; ++j) {
            x[j] = float2(input[inputs.x * cols + col + j], input[inputs.y * cols + col + j]);
            inputSum += x[j];
        }
        for (uint r = 0; r < 4; ++r) {
            bool useUp = gate && r >= 2;
            uint matrixRow = useUp ? r - 2 : r;
            uint byte = matrixRow * weightStride + col / 2;
            uint inset = (useUp ? p[8] : weightOffset) & 3u;
            uint packed = packed_words<4>((useUp ? up : weight) + byte, inset).x;
            float2 dot = 0;
            for (uint j = 0; j < 8; ++j) {
                dot = fma(float2(float(packed & 15u)), x[j], dot);
                packed >>= 4;
            }
            uint meta = matrixRow * metaStride;
            float factor = read_bf((useUp ? upScale : scale) + meta, col / 64);
            float offset = read_bf((useUp ? upBias : bias) + meta, col / 64);
            sums[r] += fma(dot, float2(factor), inputSum * offset);
        }
    }
    for (uint r = 0; r < 4; ++r) sums[r] = simd_sum(sums[r]);
    if (!lane) {
        for (uint h = 0; h < 2; ++h) {
            uint dest = slots[h] * rows + row;
            if (gate) {
                for (uint r = 0; r < 2; ++r)
                    output[dest + r] = activation(activation(siluf(activation(sums[r][h]))) * activation(sums[r + 2][h]));
            } else {
                for (uint r = 0; r < 4; ++r) output[dest + r] = projection_output(sums[r][h], p[6]);
            }
        }
    }
}

kernel void canonical_pair_gate(device const uchar *w, device const uchar *s, device const uchar *b,
                                device const uchar *up, device const uchar *us, device const uchar *ub,
                                device const float *input, device const uint4 *order, device float *out,
                                constant uint *p, uint tid [[thread_position_in_grid]]) {
    uint tile = tid / 32, rows = p[0], rank = tile / (rows / 2), row = tile % (rows / 2) * 2, lane = tid % 32;
    uint4 entry = order[rank];
    uint index = rank - entry.y, firstRow = entry.w * rows + row;
    if (index & 1u) return; // The previous slot processes this pair.
    if (index + 1 < entry.z) {
        expert_pair_rows<true>(w, s, b, up, us, ub, input, out, p, firstRow, uint2(entry.x, order[rank + 1].x), row, lane);
    } else {
        gated_rows<4>(w, s, b, up, us, ub, input + (entry.x / 8) * p[1], out + entry.x * rows + row, p, firstRow, lane);
    }
}

kernel void canonical_pair_down(device const uchar *w, device const uchar *s, device const uchar *b,
                                device const float *input, device float *out, device const uint4 *order,
                                constant uint *p, uint tid [[thread_position_in_grid]]) {
    uint tile = tid / 32, rows = p[0], rank = tile / (rows / 4), row = tile % (rows / 4) * 4, lane = tid % 32;
    uint4 entry = order[rank];
    uint index = rank - entry.y, firstRow = entry.w * rows + row, cols = p[1];
    if (index & 1u) return;
    if (index + 1 < entry.z) {
        expert_pair_rows<false>(w, s, b, w, s, b, input, out, p, firstRow, uint2(entry.x, order[rank + 1].x), row, lane);
    } else {
        uint meta = firstRow * (cols / 64 * 2);
        affine_four_rows<4>(w + (p[7] & ~3u) + ulong(firstRow) * (cols / 2), s + p[8] + meta, b + p[9] + meta,
                            input + entry.x * cols, out + entry.x * rows + row, cols, 64, p[6], lane, p[7] & 3u);
    }
}

kernel void mtp_fuse(device const float *e, device const float *h, device float *result,
                     uint i [[thread_position_in_grid]]) {
    result[i] = activation(h[i] + e[(i/8192)*2048+i%2048]);
}

kernel void draft_rows(device const uchar *weights, device const uchar *scales, device const uchar *biases,
                       device const float *x, device const uint *ids, device float *out, constant uint *p,
                       uint tid [[thread_position_in_grid]]) {
    uint row = tid/32, lane = tid%32, actual=ids[row], cols=p[0], bits=p[1], group=p[2];
    device const uchar *w=weights+p[3]+ulong(actual)*(cols*bits/8);
    device const uchar *s=scales+p[4]+actual*(cols/group)*2;
    device const uchar *b=biases+p[5]+actual*(cols/group)*2;
    float v;
    if (bits==4) v=affine_row<4>(w,s,b,x,cols,group,lane);
    else if (bits==6) v=affine_row<6>(w,s,b,x,cols,group,lane);
    else v=affine_row<8>(w,s,b,x,cols,group,lane);
    v=simd_sum(v);
    if (!lane) out[row]=activation(v);
}

// One threadgroup handles a single 8,192-column Q8 row. Split independent
// octets over four SIMD groups, then restore the scalar decoder's sum order.
kernel void stream_projection_8192(device const uchar *weights, device const uchar *scales, device const uchar *biases,
                                   device const float *input, device float *output, constant uint *params,
                                   uint item [[threadgroup_position_in_grid]], uint group [[simdgroup_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float partials[32][32];
    uint row = item % params[1];
    input += (item / params[1]) * 8192;
    weights += (params[2] & ~3u) + row * 8192;
    scales += params[3] + row * 256;
    biases += params[4] + row * 256;
    for (uint step = group; step < 32; step += 4) {
        uint column = (step * 32 + lane) * 8;
        uint2 codes = packed_words<8>(weights + column, params[2] & 3u);
        float dot = 0, inputSum = 0;
        for (uint j = 0; j < 8; ++j) {
            float code = float((codes[j / 4] >> (8 * (j % 4))) & 255);
            dot = fma(code, input[column + j], dot);
            inputSum += input[column + j];
        }
        partials[step][lane] = fma(dot, read_bf(scales, column / 64), inputSum * read_bf(biases, column / 64));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (group == 0) {
        float sum = 0;
        for (uint step = 0; step < 32; ++step) sum += partials[step][lane];
        sum = simd_sum(sum);
        if (lane == 0) output[item] = projection_output(sum, params[0]);
    }
}

// A router run contains slots that chose the same expert. Reuse each Q4
// code, scale and bias across up to four positions without regrouping sums.
template<bool gated, uint slots>
inline void expert_slot_group(device const uchar *weights, device const uchar *scales, device const uchar *biases,
                              device const uchar *upWeights, device const uchar *upScales, device const uchar *upBiases,
                              device const float *input, device const uint4 *order, device float *output,
                              constant uint *params, uint rank, uint expert, uint row, uint lane) {
    constexpr uint rows = gated ? 512 : 2048, columns = gated ? 2048 : 512;
    constexpr uint tileRows = gated ? 2 : 4, firstInset = gated ? 5 : 7;
    uint weightInset = params[firstInset];
    uint firstRow = expert * rows + row;
    ulong weightOffset = ulong(firstRow) * (columns / 2);
    uint metadataOffset = firstRow * (columns / 64 * 2);
    weights += (weightInset & ~3u) + weightOffset;
    scales += params[firstInset + 1] + metadataOffset;
    biases += params[firstInset + 2] + metadataOffset;
    if constexpr (gated) {
        upWeights += (params[8] & ~3u) + weightOffset;
        upScales += params[9] + metadataOffset;
        upBiases += params[10] + metadataOffset;
    }

    uint slot[slots];
    for (uint t = 0; t < slots; ++t) slot[t] = order[rank + t].x;
    float sums[4][slots] = {};
    for (uint col = lane * 8; col < columns; col += 256) {
        float inputs[8][slots], inputSums[slots] = {};
        for (uint t = 0; t < slots; ++t) {
            // Gate/up share the token input. Down uses the expert's gated activation.
            uint inputRow = gated ? slot[t] / 8 : slot[t];
            device const float4 *values = reinterpret_cast<device const float4 *>(input + inputRow * columns + col);
            float4 lo = values[0], hi = values[1];
            for (uint j = 0; j < 8; ++j) {
                inputs[j][t] = j < 4 ? lo[j] : hi[j - 4];
                inputSums[t] += inputs[j][t];
            }
        }
        for (uint z = 0; z < 4; ++z) {
            bool up = gated && z >= tileRows;
            uint r = up ? z - tileRows : z;
            device const uchar *packed = (up ? upWeights : weights) + r * (columns / 2) + col / 2;
            uint word = packed_words<4>(packed, (up ? params[8] : weightInset) & 3u).x;
            uint meta = r * (columns / 64) + col / 64;
            float scale = read_bf(up ? upScales : scales, meta);
            float bias = read_bf(up ? upBiases : biases, meta);
            float dots[slots] = {};
            for (uint j = 0; j < 8; ++j) {
                float code = float((word >> (4 * j)) & 15);
                for (uint t = 0; t < slots; ++t) dots[t] = fma(code, inputs[j][t], dots[t]);
            }
            for (uint t = 0; t < slots; ++t) sums[z][t] += fma(dots[t], scale, inputSums[t] * bias);
        }
    }
    for (uint z = 0; z < 4; ++z)
        for (uint t = 0; t < slots; ++t) sums[z][t] = simd_sum(sums[z][t]);
    if (lane == 0) {
        for (uint t = 0; t < slots; ++t) {
            device float *dest = output + slot[t] * rows + row;
            for (uint r = 0; r < tileRows; ++r) {
                if constexpr (gated) {
                    float gate = activation(siluf(activation(sums[r][t])));
                    dest[r] = activation(gate * activation(sums[r + tileRows][t]));
                } else {
                    dest[r] = projection_output(sums[r][t], params[6]);
                }
            }
        }
    }
}

template<bool gated>
inline void dispatch_expert_slots(device const uchar *w, device const uchar *s, device const uchar *b,
                                  device const uchar *up, device const uchar *us, device const uchar *ub,
                                  device const float *input, device const uint4 *order, device float *output,
                                  constant uint *p, uint tid) {
    constexpr uint tiles = gated ? 256 : 512, tileRows = gated ? 2 : 4;
    uint tile = tid / 32, rank = tile / tiles, row = (tile % tiles) * tileRows, lane = tid % 32;
    uint4 entry = order[rank];  // original slot, run start, run length, expert ID
    uint offset = rank - entry.y;
    if (offset % 4 != 0) return;
    switch (min(4u, entry.z - offset)) {
    case 4: expert_slot_group<gated,4>(w,s,b,up,us,ub,input,order,output,p,rank,entry.w,row,lane); break;
    case 3: expert_slot_group<gated,3>(w,s,b,up,us,ub,input,order,output,p,rank,entry.w,row,lane); break;
    case 2: expert_slot_group<gated,2>(w,s,b,up,us,ub,input,order,output,p,rank,entry.w,row,lane); break;
    default: expert_slot_group<gated,1>(w,s,b,up,us,ub,input,order,output,p,rank,entry.w,row,lane); break;
    }
}

kernel void grouped_expert_gate(device const uchar *w, device const uchar *s, device const uchar *b,
                                device const uchar *up, device const uchar *us, device const uchar *ub,
                                device const float *input, device const uint4 *order, device float *output,
                                constant uint *p, uint tid [[thread_position_in_grid]]) {
    dispatch_expert_slots<true>(w,s,b,up,us,ub,input,order,output,p,tid);
}

kernel void grouped_expert_down(device const uchar *w, device const uchar *s, device const uchar *b,
                                device const float *input, device float *output, device const uint4 *order,
                                constant uint *p, uint tid [[thread_position_in_grid]]) {
    dispatch_expert_slots<false>(w,s,b,w,s,b,input,order,output,p,tid);
}

// The checkpoint's two six-byte octets occupy three 32-bit planes. Each
// SIMD group reads consecutive words of the same plane over its 32 lanes.
inline uint2 vocabulary_codes(uint first, uint middle, uint last, uint row) {
    if (row == 0) return uint2(first & 0xffffffu, (first >> 24) | ((middle & 65535u) << 8));
    return uint2((middle >> 16) | ((last & 255u) << 16), last >> 8);
}

inline float vocabulary_octet(uint2 words, float4 lo, float4 hi) {
    float dot = 0;
    for (uint j = 0; j < 4; ++j) dot = fma(float((words.x >> (6 * j)) & 63u), lo[j], dot);
    for (uint j = 0; j < 4; ++j) dot = fma(float((words.y >> (6 * j)) & 63u), hi[j], dot);
    return dot;
}

inline float vocabulary_input_sum(float4 lo, float4 hi) {
    float sum = 0;
    for (uint j = 0; j < 4; ++j) sum += lo[j];
    for (uint j = 0; j < 4; ++j) sum += hi[j];
    return sum;
}

template<uint positions>
inline void vocabulary_tile(device const uint *tiles, device const float4 *x, device float *out,
                            constant uint *p, uint pair, uint start, uint lane) {
    uint rows = p[0], columns = p[1], blocks = columns / 256;
    tiles += pair * blocks * 104;
    float sums[2][positions] = {};
    for (uint block = 0; block < blocks; ++block) {
        device const uint *tile = tiles + block * 104;
        uint a = tile[lane], b = tile[32 + lane], c = tile[64 + lane];
        uint2 metadata = reinterpret_cast<device const uint2 *>(tile + 96)[lane / 8];
        float4 lo[positions], hi[positions];
        float totals[positions];
        for (uint t = 0; t < positions; ++t) {
            uint offset = (start + t) * (columns / 4) + (block * 32 + lane) * 2;
            lo[t] = x[offset];
            hi[t] = x[offset + 1];
            totals[t] = vocabulary_input_sum(lo[t], hi[t]);
        }
        for (uint row = 0; row < 2; ++row) {
            uint2 codes = vocabulary_codes(a, b, c, row);
            float scale = as_type<float>(metadata[row] << 16);
            float bias = as_type<float>(metadata[row] & 0xffff0000u);
            for (uint t = 0; t < positions; ++t) {
                float dot = vocabulary_octet(codes, lo[t], hi[t]);
                sums[row][t] += fma(dot, scale, totals[t] * bias);
            }
        }
    }
    for (uint row = 0; row < 2; ++row) {
        for (uint t = 0; t < positions; ++t) {
            float score = simd_sum(sums[row][t]);
            if (!lane) out[(start + t) * rows + 2 * pair + row] = projection_output(score, p[3]);
        }
    }
}

kernel void vocabulary_projection(device const uint *tiles, device const float4 *x, device float *out,
                                  constant uint *p, uint tid [[thread_position_in_grid]]) {
    uint pairs = p[0] / 2, pair = (tid / 32) % pairs, start = (tid / 32 / pairs) * 4, lane = tid % 32;
    switch (min(4u, p[2] - start)) {
    case 1: vocabulary_tile<1>(tiles, x, out, p, pair, start, lane); break;
    case 2: vocabulary_tile<2>(tiles, x, out, p, pair, start, lane); break;
    case 3: vocabulary_tile<3>(tiles, x, out, p, pair, start, lane); break;
    default: vocabulary_tile<4>(tiles, x, out, p, pair, start, lane); break;
    }
}

kernel void vocabulary_candidates(device const uint *tiles, device const float4 *x, device const uint *ids,
                                  device float *out, constant uint *p, uint tid [[thread_position_in_grid]]) {
    uint row = ids[tid / 32], lane = tid % 32, blocks = p[0] / 256;
    tiles += (row / 2) * blocks * 104;
    float sum = 0;
    for (uint block = 0; block < blocks; ++block) {
        device const uint *tile = tiles + block * 104;
        uint middle = tile[32 + lane];
        uint2 codes = (row & 1) ? vocabulary_codes(0, middle, tile[64 + lane], 1)
                                : vocabulary_codes(tile[lane], middle, 0, 0);
        float4 lo = x[(block * 32 + lane) * 2], hi = x[(block * 32 + lane) * 2 + 1];
        uint metadata = tile[96 + (lane / 8) * 2 + (row & 1)];
        sum += fma(vocabulary_octet(codes, lo, hi), as_type<float>(metadata << 16),
                   vocabulary_input_sum(lo, hi) * as_type<float>(metadata & 0xffff0000u));
    }
    sum = simd_sum(sum);
    if (!lane) out[tid / 32] = activation(sum);
}
