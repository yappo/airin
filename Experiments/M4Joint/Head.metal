#include <metal_stdlib>
using namespace metal;

inline uint word(device const uchar *p) {
    return as_type<uint>(*reinterpret_cast<device const packed_uchar4 *>(p));
}
inline float bf(device const uchar *p,uint i) {
    return as_type<float>((uint(p[2*i])<<16)|(uint(p[2*i+1])<<24));
}
inline float rounding(float x) {
    uint v=as_type<uint>(x);
    return as_type<float>((v+32767+((v>>16)&1)) & 0xffff0000u);
}

// 16 lanes compute one row. Four lanes calculate an exact signed integer
// inner product of length 64, in FP32. Four streams accumulate scale and
// bias separately in the same order as CPU SDOT. Only lane zero stores.
template<uint N>
inline void project(device const uchar *weights,device const uchar *scales,
                    device const uchar *biases,device const char4 *xs,
                    device const float *meta,device float *out,
                    constant uint *p,uint row,uint lane){
    uint rows=p[0],cols=p[1],first=p[2],count=p[3],groups=cols/64;
    if(row>=rows-first)return;
    uint part=lane/4, stripe=lane%4, r=row+first;
    device const uchar *w=weights+p[4]+r*(cols*6/8);
    device const uchar *s=scales+p[5]+(2*r)*groups;
    device const uchar *b=biases+p[6]+(2*r)*groups;
    // Prevent padded final positions from touching uninitialized inputs.
    float total[N]={},offset[N]={};
    for(uint g=part;g<groups;g+=4) {
        float4 q[4];
        device const uchar *z=w+g*48+stripe*12;
        uint a=word(z),c=word(z+4),d=word(z+8);
        // Four consecutive triples, each containing four unsigned codes.
        uint4 sets=uint4(a,(a>>24)|(c<<8),(c>>16)|(d<<16),d>>8);
        for(uint k=0;k<4;k++)q[k]=float4((sets>>(k*6))&63u);
        float factor=bf(s,g),bias=bf(b,g);
        for(uint t=0;t<N;t++){
            uint slot=min(t,count-1);
            device const char4 *x=xs+slot*2048+g*16;
            float d=0;
            for(uint k=0;k<4;k++)
                d+=dot(q[k],float4(x[stripe+k*4]));
            d+=simd_shuffle_xor(d,ushort(1));
            d+=simd_shuffle_xor(d,ushort(2));
            float sum=meta[slot*256+128+g];
            float value=d*meta[slot*256+g];
            total[t]=fma(value,factor,total[t]);
            offset[t]=fma(sum,bias,offset[t]);
        }
    }
    for(uint t=0;t<N;t++){
        float v=total[t]+offset[t];
        v+=simd_shuffle_xor(v,ushort(4));
        v+=simd_shuffle_xor(v,ushort(8));
        if(lane==0 && t<count)out[t*rows+row]=rounding(v);
    }
}
#define KERNEL(N) \
kernel void split_head_##N( \
    device const uchar *weights [[buffer(0)]], device const uchar *scales [[buffer(1)]], \
    device const uchar *biases [[buffer(2)]], device const char4 *x [[buffer(3)]], \
    device const float *metadata [[buffer(4)]], device float *out [[buffer(5)]], \
    constant uint *params [[buffer(6)]], uint index [[thread_position_in_grid]]){ \
    project<N>(weights,scales,biases,x,metadata,out,params,index/16,index%16); \
}
KERNEL(1)
KERNEL(2)
KERNEL(4)
