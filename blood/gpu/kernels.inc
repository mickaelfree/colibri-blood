// Compiled as CUDA templates and as separate Vulkan compute pipelines.
// Each workgroup has 128 lanes, arranged as four 32-lane subgroups.
// w holds immutable model weights after the upload pass. v holds the
// input position, answer, hidden states, KV history and recurrent state.
#ifdef __CUDACC__
#define READ8(ix,split) float4 x0=*(const float4*)(v+ix), x1=*(const float4*)(v+ix+split); \
    float xx[8]={x0.x,x0.y,x0.z,x0.w,x1.x,x1.y,x1.z,x1.w}
#define FN __device__ __forceinline__
#define BITS(x) __uint_as_float(x)
#define WORD(x) __float_as_uint(x)
#define HALF(x) __half2float(__ushort_as_half((unsigned short)(x)))
#define SYNC() __syncthreads()
#define XOR(v,n) __shfl_xor_sync(0xffffffffu,(v),(n))
#define RSQ(x) rsqrtf(x)
#define BAD(x) (!isfinite(x))
#define MUL(a,b,c) fmaf((a),(b),(c))
#define EXP(x) expf(x)
#define LOG(x) logf(x)
#define PWR(x,y) powf((x),(y))
#define SN(x) sinf(x)
#define CS(x) cosf(x)
#define ABS(x) fabsf(x)
#define MAXF(x,y) fmaxf((x),(y))
#define UNROLL _Pragma("unroll")
#define BYTE(o) ((w[(o)>>2u] >> (((o)&3u)*8u)) & 255u)
FN float warpSum(float x) {
    for (uint r=16u;r!=0u;r>>=1u) x += XOR(x,r);
    return x;
}
FN float warpMax(float x) {
    for (uint r=16u;r!=0u;r>>=1u) x = fmaxf(x, XOR(x,r));
    return x;
}
#else
#define READ8(ix,split) vec4 x0=vectors[(ix)/4u], x1=vectors[((ix)+split)/4u]; \
    float xx[8]=float[8](x0.x,x0.y,x0.z,x0.w,x1.x,x1.y,x1.z,x1.w)
#define FN
#define BITS(x) uintBitsToFloat(x)
#define WORD(x) floatBitsToUint(x)
#define HALF(val) unpackHalf2x16(val).x
#define SYNC() barrier()
#define XOR(v,n) subgroupShuffleXor((v),(n))
#define RSQ(x) inversesqrt(x)
#define BAD(x) (isnan(x) || isinf(x))
#define MUL(a,b,c) fma((a),(b),(c))
#define EXP(x) exp(x)
#define LOG(x) log(x)
#define PWR(x,y) pow((x),(y))
#define SN(x) sin(x)
#define CS(x) cos(x)
#define ABS(x) abs(x)
#define MAXF(x,y) max((x),(y))
#define warpSum(x) subgroupAdd(x)
#define warpMax(x) subgroupMax(x)
#define UNROLL [[unroll]]
#define BYTE(o) bitfieldExtract(w[(o)>>2u],int(((o)&3u)*8u),8)
#endif

FN float sigmoidG(float x) { return 1.0f / (1.0f + EXP(-x)); }

// A small shared reduction. A caller reusing the slots for a second
// reduction must synchronize after reading the previous result.
#define BLOCK_SUM(x) { float part = warpSum(x); if(lane==0u) sh[warp]=part; SYNC(); x=(sh[0]+sh[1])+(sh[2]+sh[3]); }
#define BLOCK_MAX(x) { float part = warpMax(x); if(lane==0u) sh[warp]=part; SYNC(); x=MAXF(MAXF(sh[0],sh[1]),MAXF(sh[2],sh[3])); }

#ifdef __CUDACC__
template <int K>
__device__ __forceinline__ void execute_graph(graph_op p, uint *__restrict__ w, float *__restrict__ v) {
    __shared__ float sh[K==5 ? 4100 : (K==9 || K==10) ? 256 : 4];
    uint tid=threadIdx.x, group=blockIdx.x;
    uint warp=tid>>5u, lane=tid&31u;
#else
layout(local_size_x=128) in;
layout(set=0,binding=0,std430) buffer Model { uint w[]; };
layout(set=0,binding=1,std430) buffer Activations { float v[]; };
layout(set=0,binding=1,std430) readonly buffer Vectors { vec4 vectors[]; };
layout(push_constant) uniform Op {
    uint kind, groups, a,b,c,d,e,f,g,h,i,j,k,l,m,n;
} p;
shared float sh[K==5 ? 4100 : (K==9 || K==10) ? 256 : 4];
void main() {
    uint group=gl_WorkGroupID.x + gl_WorkGroupID.y * gl_NumWorkGroups.x;
    if (group>=p.groups) return;
    uint warp=gl_SubgroupID, lane=gl_SubgroupInvocationID;
    uint tid=warp*32u+lane;
#endif
    // A group covers either one row of activations, or all four rows
    // for a packed projection / sequential recurrent update.
    uint slot=0u;
    if (K>0 && K<12 && K!=6 && K!=7 && p.m!=0u) {
        slot=group&3u;
        group>>=2u;
    }
    uint off=slot*p.n;
    uint row=group*4u+warp;
    if (K==0) {
        // Reorder 256-element GGML blocks once. Each lane owns eight
        // codes in two groups of four. Adjacent lanes use both halves of
        // a 32-byte sector for each vector read, sharing one scale.
        if (row>=p.d) return;
        uint type=p.c;
        uint stride=type==12u ? 144u : type==13u ? 176u : 210u;
        uint src=p.a*4u+row*stride;
        uint dst=p.b+row*(type==12u ? 48u : type==13u ? 56u : 64u);
        uint low=0u, high=0u;
        UNROLL for (uint j=0u;j<8u;j++) {
            uint split=type==14u ? 8u : 16u;
            uint loc=lane*4u;
            uint i=loc+((loc/split)+(j/4u))*split+j%4u, g=i>>5u, l=i&31u;
            uint lo, hi=0u;
            if (type==14u) {
                lo=BYTE(src+(g/4u)*64u+(g%2u)*32u+l);
                lo=(lo>>((g/2u%2u)*4u))&15u;
                hi=(BYTE(src+128u+g/4u*32u+l)>>(g%4u*2u))&3u;
                high |= hi<<(2u*j);
            } else {
                lo=(BYTE(src+stride-128u+g/2u*32u+l)>>(g%2u*4u))&15u;
                if (type==13u) high |= ((BYTE(src+16u+l)>>g)&1u)<<j;
            }
            low |= lo<<(j*4u);
        }
        w[dst+lane]=low;
        if (type==14u) {
            high <<= ((lane&1u)*16u);
            high |= XOR(high,1u);
            if ((lane&1u)==0u) w[dst+32u+lane/2u]=high;
            if (lane<16u) {
                uint scale=BYTE(src+192u+lane);
                uint code=BYTE(src+208u)|(BYTE(src+209u)<<8u);
                float factor=HALF(code) * float(int(scale^128u)-128);
                w[dst+48u+lane]=WORD(factor);
            }
        } else {
            if (type==13u) {
                high <<= ((lane&3u)*8u);
                high |= XOR(high,1u);
                high |= XOR(high,2u);
                if ((lane&3u)==0u) w[dst+32u+lane/4u]=high;
            }
            if (lane<8u) {
                uint a=BYTE(src+4u+lane%4u), b=BYTE(src+8u+lane%4u), c=BYTE(src+12u+lane%4u);
                uint scale=lane<4u ? (a&63u) : ((c&15u)|((a>>6u)<<4u));
                uint bias=lane<4u ? (b&63u) : ((c>>4u)|((b>>6u)<<4u));
                uint pair=w[src/4u];
                uint at=dst+(type==12u ? 32u : 40u);
                w[at+lane]=WORD(HALF(pair)*float(scale));
                w[at+8u+lane]=WORD(HALF(pair>>16u)*float(bias));
            }
        }
        return;
    }
    if (K==1) {
        if (row>=p.e) return;
        uint base=p.a+row*p.d;
        float sum=0.0f;
        for (uint i=lane;i<p.d;i+=32u) sum=MUL(BITS(w[base+i]),v[off+p.b+i],sum);
        sum=warpSum(sum);
        if (lane==0u) v[off+p.c+row]=sum;
        return;
    }
    if (K>=12) {
        // Reuse activation vectors across adjacent output rows. Batched
        // projections reuse the decoded weights across all four inputs.
        const uint rows=K>=15 ? 4u : 2u;
        const uint batch=K>=15 ? 4u : 1u;
        row*=rows;
        if (row>=p.e) return;
        float sum[rows*batch], acc[rows*batch];
        UNROLL for (uint r=0u;r<rows*batch;r++) { sum[r]=0.0f; acc[r]=0.0f; }
        uint words=(K==12 || K==15) ? 48u : (K==13 || K==16) ? 56u : 64u;
        uint stride=(p.d/256u)*words;
        uint start=p.a+row*stride;

        for (uint i=0u;i<p.d;i+=256u,start+=words) {
            float wt[8u*rows];
            UNROLL for (uint z=0u;z<rows;z++) {
                uint base=start+z*stride;
                uint low=w[base+lane];
                uint high=0u;
                float scale,bias;
                if (K==14 || K==17) {
                    high=w[base+32u+lane/2u]>>((lane&1u)*16u);
                    scale=BITS(w[base+48u+lane/2u]);
                    bias=32.0f*scale;
                } else {
                    if (K==13 || K==16) high=w[base+32u+lane/4u]>>((lane&3u)*8u);
                    scale=BITS(w[base+words-16u+lane/4u]);
                    bias=BITS(w[base+words-8u+lane/4u]);
                }
                UNROLL for(uint j=0u;j<8u;j++) {
                    uint q=(low>>(4u*j))&15u;
                    if (K==13 || K==16) q|=((high>>j)&1u)<<4u;
                    if (K==14 || K==17) q|=((high>>(2u*j))&3u)<<4u;
                    wt[z*8u+j]=MUL(scale,float(q),-bias);
                }
            }
            UNROLL for (uint r=0u;r<batch;r++) {
                uint split=(K==14 || K==17) ? 8u : 16u;
                uint ix=p.b+r*p.n+i+lane*4u+(lane*4u/split)*split;
                READ8(ix,split);
                UNROLL for(uint j=0u;j<8u;j++) {
                    UNROLL for (uint z=0u;z<rows;z++) {
                        uint t=z*batch+r;
                        if ((j&1u)==0u) sum[t]=MUL(wt[8u*z+j],xx[j],sum[t]);
                        else acc[t]=MUL(wt[8u*z+j],xx[j],acc[t]);
                    }
                }
            }
        }
        UNROLL for (uint r=0u;r<rows*batch;r++) {
            float value=warpSum(sum[r]+acc[r]);
            if (lane==0u) v[(r%batch)*p.n+p.c+row+r/batch]=value;
        }
        return;
    }
    if (K==2) {
        // Optional residual addition followed by RMS normalization.
        float norm=0.0f;
        if (p.e==1024u) {
            // Keep the entire row in registers during the reduction.
            float data[8], weights[8];
            UNROLL for (uint j=0u;j<8u;j++) {
                uint i=tid+128u*j;
                weights[j]=BITS(w[p.d+i]);
                float x=v[off+p.a+i];
                if (p.b!=0u) { x+=v[off+p.b+i]; v[off+p.a+i]=x; }
                data[j]=x;
                norm=MUL(x,x,norm);
            }
            BLOCK_SUM(norm)
            float r=RSQ(norm/1024.0f+BITS(p.f));
            UNROLL for (uint j=0u;j<8u;j++) v[off+p.c+tid+128u*j]=data[j]*r*weights[j];
            return;
        }
        for (uint i=tid;i<p.e;i+=128u) {
            float x=v[off+p.a+i];
            if (p.b!=0u) { x+=v[off+p.b+i]; v[off+p.a+i]=x; }
            norm=MUL(x,x,norm);
        }
        BLOCK_SUM(norm)
        float r=RSQ(norm/float(p.e)+BITS(p.f));
        for (uint i=tid;i<p.e;i+=128u) v[off+p.c+i]=v[off+p.a+i]*r*BITS(w[p.d+i]);
        return;
    }
    if (K==3) {
        uint j=group*128u+tid;
        float z=v[off+p.a+j];
        v[off+p.a+j]=z*sigmoidG(z)*v[off+p.b+j];
        return;
    }
    uint pos=uint(v[0])+slot;
    if (K==4) {
        // Optional Q/K norms, NeoX or adjacent Llama rotation, then
        // append K and V into interleaved rows of the persistent cache.
        bool key=group>=p.d;
        uint head=key ? group-p.d : group;
        uint width=p.f, kd=width*p.e;
        uint step=(p.l==1u ? 2u : 1u)*width;
        uint start=off+p.a+(key ? p.d*step+head*width : head*step);
        uint end=key ? p.c+2u*pos*kd+head*width : off+p.b+head*width;
        bool biased=p.l==3u;
        uint param=key ? p.i : p.h;
        uint bias=param+head*width;
        uint scale=biased ? 0u : param;
        float r=1.0f;
        if (scale!=0u) {
            float norm=0.0f;
            for (uint j=tid;j<width;j+=128u) norm=MUL(v[start+j],v[start+j],norm);
            BLOCK_SUM(norm)
            r=RSQ(norm/float(width)+BITS(p.k));
        }
        uint halfw=p.g/2u;
        if (tid<halfw) {
            uint lo=p.l==2u ? 2u*tid : tid;
            uint hi=p.l==2u ? lo+1u : lo+halfw;
            float a=v[start+lo]*r*(scale==0u ? 1.0f : BITS(w[scale+lo]));
            float b=v[start+hi]*r*(scale==0u ? 1.0f : BITS(w[scale+hi]));
            if (biased) {
                a+=BITS(w[bias+lo]);
                b+=BITS(w[bias+hi]);
            }
            float angle=float(pos)*PWR(BITS(p.j),-float(tid)/float(halfw));
            float sn=SN(angle), cs=CS(angle);
            v[end+lo]=a*cs-b*sn;
            v[end+hi]=a*sn+b*cs;
        }
        for (uint j=p.g+tid;j<width;j+=128u) {
            float x=v[start+j]*r*(scale==0u ? 1.0f : BITS(w[scale+j]));
            v[end+j]=biased ? x+BITS(w[bias+j]) : x;
        }
        if (key) for (uint j=tid;j<width;j+=128u) {
            float x=v[start+kd+j];
            v[end+kd+j]=biased ? x+BITS(w[p.k+head*width+j]) : x;
        }
        return;
    }
    if (K==5) {
        uint width=p.f, kd=p.e*width, qq=off+p.a+group*width;
        uint kv=p.b+group/(p.d/p.e)*width;
        for (uint t=warp;t<=pos;t+=4u) {
            float sum=0.0f;
            for (uint i=lane;i<width;i+=32u) sum=MUL(v[qq+i],v[kv+2u*t*kd+i],sum);
            sum=warpSum(sum);
            if (lane==0u) sh[4u+t]=sum*RSQ(float(width));
        }
        SYNC();
        float peak=-3.4028234e38f;
        for (uint i=tid;i<=pos;i+=128u) peak=MAXF(peak,sh[4u+i]);
        BLOCK_MAX(peak)
        SYNC();
        float total=0.0f;
        for (uint i=tid;i<=pos;i+=128u) {
            float value=EXP(sh[4u+i]-peak);
            sh[4u+i]=value;
            total+=value;
        }
        BLOCK_SUM(total)
        for (uint j=tid;j<width;j+=128u) {
            float sum=0.0f;
            for (uint t=0u;t<=pos;t++) sum=MUL(sh[4u+t],v[kv+(2u*t+1u)*kd+j],sum);
            float gain=p.g==0u ? 1.0f : sigmoidG(v[off+p.g+(2u*group+1u)*width+j]);
            v[off+p.c+group*width+j]=gain*sum/total;
        }
        return;
    }
    if (K==6) {
        // A four-tap causal convolution can read three previous rows.
        // Keep eight so that discarding three drafts never loses history.
        uint i=group*128u+tid;
        for (uint r=0u;r<=(p.m);r++) {
            uint at=p.a+i+r*p.n, t=pos+r;
            float x=v[at], y=0.0f;
            v[p.c+t%8u*p.d+i]=x;
            UNROLL for (uint j=0u;j<4u;j++) {
                float value=j==3u ? x : t>=3u-j ? v[p.c+((t+5u+j)%8u)*p.d+i] : 0.0f;
                y=MUL(value,BITS(w[p.b+4u*i+j]),y);
            }
            y*=sigmoidG(y);
            if (group<2u*p.e) {
                float norm=y*y;
                BLOCK_SUM(norm)
                y*=RSQ(norm+0.000001f)*(group<p.e ? 0.08838834765f : 1.0f);
                SYNC();
            }
            v[at]=y;
        }
        return;
    }
    if (K==7) {
        // Four snapshots suffice to roll back to any accepted prefix.
        // The next step always reads the state at (position-1) modulo 4.
        uint h=row/128u, state=p.f+row*128u, span=p.i*128u;
        float old[4], k[4];
        UNROLL for(uint j=0u;j<4u;j++)
            old[j]=pos==0u ? 0.0f : v[state+((pos-1u)%4u)*span+lane+j*32u];
        for (uint r=0u;r<=p.m;r++) {
            uint offset=r*p.n, q=offset+p.a+(h%p.h)*128u, key=q+p.h*128u;
            float u=v[offset+p.b+h]+BITS(w[p.d+h]);
            float forget=EXP(BITS(w[p.e+h])*(MAXF(0.0f,u)+LOG(1.0f+EXP(-ABS(u)))));
            float rate=sigmoidG(v[offset+p.c+h]), prev=0.0f;
            UNROLL for(uint j=0u;j<4u;j++) {
                k[j]=v[key+lane+j*32u];
                old[j]*=forget;
                prev=MUL(k[j],old[j],prev);
            }
            float delta=rate*(v[offset+p.a+2u*p.h*128u+row]-warpSum(prev));
            float result=0.0f;
            UNROLL for(uint j=0u;j<4u;j++) {
                uint at=lane+j*32u;
                old[j]=MUL(delta,k[j],old[j]);
                v[state+((pos+r)%4u)*span+at]=old[j];
                result=MUL(v[q+at],old[j],result);
            }
            result=warpSum(result);
            if (lane==0u) v[offset+p.g+row]=result;
        }
        return;
    }
    if (K==8) {
        uint i=group*128u+tid;
        float x=v[off+p.a+i], z=v[off+p.c+i], norm=x*x;
        BLOCK_SUM(norm)
        v[off+p.a+i]=x*RSQ(norm/128.0f+BITS(p.d))*BITS(w[p.b+tid])*z*sigmoidG(z);
        return;
    }
    if (K==9 || K==10) {
        // Two reductions, deterministic lower-index tie break. Invalid
        // logits propagate an out-of-vocabulary sentinel back to Blood.
        float best=-3.4028234e38f;
        uint id=2000000u;
        if (K==9) {
            for (uint j=group*128u+tid;j<p.c;j+=128u*128u) {
                float val=v[off+p.a+j];
                if (BAD(val)) { best=BITS(0x7f800000u); id=2000000u; break; }
                if (val>best || (val==best && j<id)) { best=val; id=j; }
            }
        } else {
            best=v[off+p.a+tid];
            id=uint(v[off+p.a+128u+tid]);
        }
        sh[tid]=best;
        sh[128u+tid]=float(id);
        for (uint d=64u;d>0u;d/=2u) {
            SYNC();
            if (tid<d && (sh[tid+d]>sh[tid] ||
                (sh[tid+d]==sh[tid] && sh[128u+tid+d]<sh[128u+tid]))) {
                sh[tid]=sh[tid+d];
                sh[128u+tid]=sh[128u+tid+d];
            }
        }
        if (tid==0u) {
            if (K==9) { v[off+p.b+group]=sh[0]; v[off+p.b+128u+group]=sh[128u+tid]; }
            else v[1u+slot]=sh[128u+tid];
        }
    }
}
