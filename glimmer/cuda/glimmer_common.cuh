// SPDX-License-Identifier: Apache-2.0
// Shared device helpers for the Genesis Glimmer kernels (SM86, warp size 32).
#pragma once
#include <cuda_fp16.h>
#include <stdint.h>

template<int E> __device__ __forceinline__ void fwht(float (&x)[E]) {
    #pragma unroll
    for(int s=1;s<E;s*=2) {
        #pragma unroll
        for(int i=0;i<E;i++) if(!(i&s)) {
            float a=x[i], b=x[i+s];
            x[i]=a+b; x[i+s]=a-b;
        }
    }
    #pragma unroll
    for(int s=1;s<32;s*=2) {
        #pragma unroll
        for(int i=0;i<E;i++) {
            float a=x[i], b=__shfl_xor_sync(0xffffffff,a,s);
            x[i]=b+((threadIdx.x&s)?-a:a);
        }
    }
    #pragma unroll
    for(int i=0;i<E;i++) x[i]*=rsqrtf(float(32*E));
}

template<int W,bool MAX> __device__ __forceinline__ float reduce(float x,float *buf) {
    int lane=threadIdx.x&31, w=threadIdx.x/32;
    #pragma unroll
    for(int s=16;s;s/=2) {
        float y=__shfl_xor_sync(0xffffffff,x,s);
        x=MAX?fmaxf(x,y):x+y;
    }
    if(!lane) buf[w]=x;
    __syncthreads();
    x=lane<W?buf[lane]:0.f;
    #pragma unroll
    for(int s=16;s;s/=2) {
        float y=__shfl_xor_sync(0xffffffff,x,s);
        x=MAX?fmaxf(x,y):x+y;
    }
    return x;
}

template<int E> __device__ __forceinline__ void store8(int8_t *q, float (&x)[E],float fac){
    int8_t v[E];
    #pragma unroll
    for(int i=0;i<E;i++) v[i]=__float2int_rn(x[i]*fac);
    #pragma unroll
    for(int i=0;i<E;i+=4) *reinterpret_cast<int*>(q+i)=
        (unsigned char)v[i] | ((unsigned char)v[i+1]<<8) |
        ((unsigned char)v[i+2]<<16) | ((unsigned)(unsigned char)v[i+3]<<24);
}

