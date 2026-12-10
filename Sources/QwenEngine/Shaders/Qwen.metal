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
    device const float *x = input + (p[5] ? slot * cols : 0);
    device const uchar *s = scales+p[8]+actual*(cols/group)*2;
    device const uchar *b = biases+p[9]+actual*(cols/group)*2;
    float sum;
    if (bits == 4) sum=affine_row<4>(w,s,b,x,cols,group,lane);
    else if (bits == 6) sum=affine_row<6>(w,s,b,x,cols,group,lane);
    else sum=affine_row<8>(w,s,b,x,cols,group,lane);
    sum = simd_sum(sum);
    if (!lane) output[row] = projection_output(sum,p[6]);
}

// The file may start a tensor between words. The caller passes a word-aligned
// base plus the byte inset. Read only words intersecting the packed eight values.
template<uint bits>
inline float packed_dot(device const uchar *aligned, uint inset, float4 a, float4 b) {
    uint low = 0, high = 0;
    if constexpr (bits == 6) {
        device const uchar *p = aligned + inset;
        low = uint(p[0]) | (uint(p[1]) << 8) | (uint(p[2]) << 16);
        high = uint(p[3]) | (uint(p[4]) << 8) | (uint(p[5]) << 16);
    } else {
        device const uint *p = reinterpret_cast<device const uint *>(aligned);
        low = p[0];
        if constexpr (bits == 8) high = p[1];
        if (inset) {
            uint shift = inset * 8;
            low = (low >> shift) | (p[1] << (32 - shift));
            if constexpr (bits == 8) high = (high >> shift) | (p[2] << (32 - shift));
        }
        if constexpr (bits == 4) high = low >> 16;
    }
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
    device const float *x = input + (p[5] ? slot * cols : 0);
    if (bits == 4) affine_four_rows<4>(w,s,b,x,output+row,cols,group,p[6],lane,p[7] & 3u);
    else if (bits == 6) affine_four_rows<6>(w,s,b,x,output+row,cols,group,p[6],lane,p[7] & 3u);
    else affine_four_rows<8>(w,s,b,x,output+row,cols,group,p[6],lane,p[7] & 3u);
}

kernel void dense_bf_mv(device const uchar *w, device const float *x, device float *out,
                        constant uint *p, uint tid [[thread_position_in_grid]]) {
    uint row = tid / 32, lane = tid % 32;
    float s = 0;
    for (uint i = lane; i < p[0]; i += 32) s += x[i] * read_bf(w+p[2], row * p[0] + i);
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
        float scale = read_bf(w+p[4], (p[1] ? start : 0) + i) + float(p[2]);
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
    float products[4];
    for(uint h = 0; h < 4; ++h) {
        products[h] = normalized[h*2048+i] * sigmoidf(weights[h*2048+i]);
    }
    out[i] = activation(0.25f * ((products[0]+products[1])+(products[2]+products[3])));
}

kernel void inject_streams(device const float *hyper, device const float *value,
                           device const float *inject, device float *out,
                           uint i [[thread_position_in_grid]]) {
    out[i] = activation(hyper[i] + activation(value[i % 2048] * inject[i/2048]));
}

// Shared depthwise convolution for DeltaNet and the dilated PLE short convolution.
kernel void convolution(device const float *x, device const uchar *weights, device float *history,
                        device float *out, constant uint *p, uint i [[thread_position_in_grid]]) {
    uint width=p[0], dilation=p[1], length=3*dilation, pos=p[2];
    float s=0;
    for(uint j=0; j<3; ++j) {
        uint lag=(3-j)*dilation;
        if(pos>=lag) s+=history[((pos-lag)%length)*width+i]*read_bf(weights+p[4],4*i+j);
    }
    s+=x[i]*read_bf(weights+p[4],4*i+3);
    history[(pos%length)*width+i]=x[i];
    out[i]=activation(siluf(activation(s)));
}

kernel void normalize_delta_keys(device float *qkv, uint tid [[thread_position_in_grid]]) {
    uint h=tid/32, lane=tid%32, base=h*128;
    float s=0;
    for(uint j=0;j<4;++j) {
        float value=qkv[base+lane*4+j];
        s=activation(s+activation(value*value));
    }
    float inv=activation(rsqrt(activation(activation(simd_sum(s))+1e-6f)));
    for(uint i=lane;i<128;i+=32) qkv[base+i]=activation(activation(qkv[base+i]*inv)*(h<16 ? activation(rsqrt(128.f)) : 1.f));
}

kernel void delta_step(device const float *qkv, device const float *a, device const float *b,
                       device const uchar *alog, device const uchar *dt, device float *state,
                       device float *out, constant uint *p, uint tid [[thread_position_in_grid]]) {
    uint row=tid/32, lane=tid%32, h=row/128, kh=h/2;
    device const float *q=qkv+kh*128, *k=qkv+2048+kh*128;
    float z=activation(a[h]+read_bf(dt+p[4],h));
    float tail=activation(exp(-abs(z)));
    float softplus=activation(max(z,0.f)+(tail < 0.00025f ? tail : log(1.f+tail)));
    float decay=exp(-exp(read_bf(alog+p[3],h))*softplus);
    float values[4], s=0;
    for(uint j=0;j<4;++j) {
        uint col=lane*4+j;
        values[j]=state[row*128+col]*decay;
        s+=values[j]*k[col];
    }
    float delta=(qkv[4096+row]-simd_sum(s))*activation_sigmoid(b[h]);
    float y=0;
    for(uint j=0;j<4;++j) {
        uint col=lane*4+j;
        float v=fma(k[col],delta,values[j]);
        state[row*128+col]=v;
        y+=v*q[col];
    }
    y=simd_sum(y);
    if(!lane) out[row]=activation(y);
}

// Match MLX's precise softmax cast to BF16 before the stable ascending
// partition. The last eight entries favor higher expert IDs at a tied cutoff.
kernel void select_experts(device const float *logits, device uint *indices, device float *weights,
                           uint lane [[thread_position_in_grid]]) {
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
    float s=0;
    for(uint k=0;k<8;++k) s=activation(s+activation(weights[k]*routed[k*2048+i]));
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
    for(uint i=lane;i<2048;i+=32) out[h*2048+i]=activation(g*v[i]);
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
// Preserve the full row's FP32 summation order. Each lane still accumulates
// positions t where t % 32 == lane, in ascending order. Masked weights are zero.
kernel void sparse_softmax_rows(device float *scores, device const uint *blocks, constant uint *p,
                                uint tid [[thread_position_in_grid]]) {
    uint h=tid/32, lane=tid%32, width=p[0], length=p[1];
    device float *v=scores+h*width;
    float m=-INFINITY;
    for(uint i=lane;i<width;i+=32) m=max(m,v[i]);
    m=simd_max(m);
    float s=0;
    for(uint b=0;b<512;++b) {
        if((blocks[b]&7)==lane/4) {
            uint i=b*4+lane%4;
            v[i]=exp(v[i]-m);
            s+=v[i];
        }
    }
    uint tailStart=length-length%4;
    if(lane>=tailStart%32 && lane-tailStart%32<length%4) {
        uint i=2048+lane-tailStart%32;
        v[i]=exp(v[i]-m);
        s+=v[i];
    }
    s=simd_sum(s);
    simdgroup_barrier(mem_flags::mem_device);
    for(uint i=lane;i<width;i+=32) v[i]/=s;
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
