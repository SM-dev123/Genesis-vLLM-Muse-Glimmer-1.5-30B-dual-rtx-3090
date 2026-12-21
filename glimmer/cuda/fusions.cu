// Glimmer specializations of Genesis SK-23 and SK-26, one CTA per row.
// SM86. Each warp owns one complete Hadamard block at a time.
#include "glimmer_common.cuh"

// 39 x H256 per rank. Warp 19 owns only one block.
extern "C" __global__ void __launch_bounds__(640) gl_silu(
    const half *gate_up,int8_t *q,float *scale,const float *factor) {
    const int t=blockIdx.x, n=9984;
    __shared__ float maxima[20];
    float val[2][8], peak=0.f;
    #pragma unroll
    for(int p=0;p<2;p++) {
        int j=(threadIdx.x+p*640)*8;
        if(j>=n) continue;
        union {uint4 pack; half a[8];} g,u;
        g.pack=*reinterpret_cast<const uint4*>(gate_up+t*2*n+j);
        u.pack=*reinterpret_cast<const uint4*>(gate_up+t*2*n+n+j);
        #pragma unroll
        for(int i=0;i<8;i++){
            float z=__half2float(g.a[i]);
            val[p][i]=__half2float(__float2half(z/(1.f+__expf(-z))*__half2float(u.a[i])));
        }
        fwht(val[p]);
        #pragma unroll
        for(int i=0;i<8;i++) peak=fmaxf(peak,fabsf(val[p][i]));
    }
    peak=reduce<20,true>(peak,maxima);
    if(!threadIdx.x) scale[t]=peak/127.f*factor[0];
    #pragma unroll
    for(int p=0;p<2;p++){
        int j=(threadIdx.x+p*640)*8;
        if(j<n) store8(q+t*n+j,val[p],127.f/fmaxf(peak,1.e-12f));
    }
}

// y is in the original basis after TP reduction. gamma includes the +1.
// r, out and the next Marlin input are in the signed H512 basis.
extern "C" __global__ void __launch_bounds__(416) gl_post(
    const half *y,const half *r,const float *gamma,const half *signs,
    half *out,int8_t *q,float *scale,const float *factor) {
    const int j=threadIdx.x*16, off=blockIdx.x*6656+j;
    __shared__ float sq[13],mx[13],sq2[13];
    float v[16],ss=0.f;
    #pragma unroll
    for(int i=0;i<16;i++){
        float z=__half2float(y[off+i]);
        ss+=z*z;
        v[i]=z*gamma[j+i]*__half2float(signs[j+i]);
    }
    fwht(v);
    float inv=rsqrtf(reduce<13,false>(ss,sq)/6656.f+1.e-8f);
    float peak=0.f; ss=0.f;
    #pragma unroll
    for(int i=0;i<16;i++){
        half h=__float2half(v[i]*inv+__half2float(r[off+i]));
        out[off+i]=h; v[i]=__half2float(h);
        peak=fmaxf(peak,fabsf(v[i])); ss+=v[i]*v[i];
    }
    peak=reduce<13,true>(peak,mx);
    float pre=rsqrtf(reduce<13,false>(ss,sq2)/6656.f+1.e-5f);
    if(!threadIdx.x) scale[blockIdx.x]=pre*peak/127.f*factor[0];
    store8(q+off,v,127.f/fmaxf(peak,1.e-12f));
}

// One warp per head, 16 Q + 1 K + 1 V on each GPU. 32 lanes own
// (i, i+32, i+64, i+96) to keep NEOX pairs together.
extern "C" __global__ void __launch_bounds__(576) gl_pack(
    const half *qkvg,const int *table, int stride, const int *prefix,
    const int *depth, const float *freq,int length,int block,
    int8_t *pool,int8_t *qout,float *qs) {
    const int lane=threadIdx.x&31, head=threadIdx.x>>5;
    const int b=blockIdx.y, j=blockIdx.x;
    const half *src=qkvg+(b*length+j)*4352+head*128;
    float x[4],ss=0.f;
    #pragma unroll
    for(int i=0;i<4;i++){x[i]=__half2float(src[lane+32*i]);ss+=x[i]*x[i];}
    if(head<17){
        #pragma unroll
        for(int s=16;s;s/=2) ss+=__shfl_xor_sync(0xffffffff,ss,s);
        float f=rsqrtf(ss*(1.f/128)+1.e-5f)*(head<16?3.87f:1.f);
        #pragma unroll
        for(int i=0;i<4;i++) x[i]*=f;
#if LOCAL_ROPE
        #pragma unroll
        for(int i=0;i<2;i++){
            // Keep the full logical position for a sliding cache.
            float theta=__fmul_rn(float(prefix[b]+depth[j]),freq[lane+32*i]);
            float a=x[i],c=x[i+2];
            // Reduce before fast sincos. Direct __sincosf loses phase for long prompts.
            float cycles=rintf(theta*0.15915494309189535f);
            theta=__fmaf_rn(cycles,-6.2831854820251465f,theta);
            theta=__fmaf_rn(cycles,1.7484555314695172e-7f,theta);
            float sn,cs;
            sincosf(theta,&sn,&cs);
            x[i]=a*cs-c*sn; x[i+2]=a*sn+c*cs;
        }
#endif
        fwht(x);
    }
    float peak=0.f;
    #pragma unroll
    for(int i=0;i<4;i++) peak=fmaxf(peak,fabsf(x[i]));
    #pragma unroll
    for(int s=16;s;s/=2) peak=fmaxf(peak,__shfl_xor_sync(0xffffffff,peak,s));
#if PREFILL
    if(head<16){
        half *o=reinterpret_cast<half*>(qout)+(j*16+head)*128;
        #pragma unroll
        for(int i=0;i<4;i++) o[lane+32*i]=__float2half(x[i]);
        return;
    }
#endif
    float scale=__half2float(__float2half(fmaxf(peak/127.f,0x1p-24f)));
    int8_t v[4];
    #pragma unroll
    for(int i=0;i<4;i++) v[i]=max(-127,min(127,__float2int_rn(x[i]/scale)));
    if(head<16){
        int row=(b*((length+3)/4*4)+j)*16+head;
        if(!lane) qs[row]=scale*0.1275174308f; // log2(e)/sqrt(128)
        #pragma unroll
        for(int i=0;i<4;i++) qout[row*128+lane+32*i]=v[i];
    }else{
#if PREFILL
        const int pos=j; // temporary pages, so a chunk never overwrites live history
#else
        const int pos=prefix[b]+j;
#endif
        const int page=table[b*stride+pos/block],slot=pos%block;
        int8_t *base=pool+(size_t)page*260*block;
        #pragma unroll
        for(int i=0;i<4;i++){
            int d=lane+32*i;
            base[head==16?slot*128+d:(128+d)*block+slot]=v[i];
        }
        if(!lane) reinterpret_cast<half*>(base+256*block)[slot*2+head-16]=__float2half(scale);
    }
}

// Layout [B, padded rows]. Produce PN131 metadata without host synchronizations.
extern "C" __global__ void gl_layout(
    const int *prefix,const int *tree,int L,int *seqlen,int *lim,int *base,int *mask,int *first) {
    int b=blockIdx.x;
    int pitch=((L+3)/4)*64;
    if(threadIdx.x>=pitch) return;
    int node=threadIdx.x/16, row=b*pitch+threadIdx.x;
    int p=prefix[b];
    if(!threadIdx.x) seqlen[b]=p+L;
    lim[row]=node<L?p+L-1:-1;
    base[row]=p-1;
    mask[row]=node<L?tree[L+node]:0;
    first[row]=node<L?p+tree[node]+1-2048:0;
}

// Materialize only the requested span into the reusable FlashInfer scratch.
extern "C" __global__ void gl_read(const int8_t *pool,const int *table,
    int block,int start,half *k,half *v){
    const int row=blockIdx.x,pos=start+row,d=threadIdx.x;
    const int8_t *page=pool+(size_t)table[pos/block]*260*block;
    const int slot=pos%block;
    const half *scale=reinterpret_cast<const half*>(page+256*block)+slot*2;
    k[row*128+d]=__float2half(page[slot*128+d]*__half2float(scale[0]));
    v[row*128+d]=__float2half(page[block*(128+d)+slot]*__half2float(scale[1]));
}

// Write the live suffix once, even when a chunk is longer than the ring.
extern "C" __global__ void gl_commit(const int8_t *src,int8_t *pool,
    const int *table,int block,int start,int prefix){
    const int j=start+blockIdx.x,pos=prefix+j,d=threadIdx.x;
    const int8_t *a=src+(size_t)(j/block)*260*block;
    int8_t *b=pool+(size_t)table[pos/block]*260*block;
    const int s=j%block,t=pos%block;
    b[t*128+d]=a[s*128+d];
    b[block*(128+d)+t]=a[block*(128+d)+s];
    if(!d) reinterpret_cast<int*>(b+256*block)[t]=reinterpret_cast<const int*>(a+256*block)[s];
}
