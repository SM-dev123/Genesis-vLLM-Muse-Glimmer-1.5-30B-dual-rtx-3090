// SPDX-License-Identifier: Apache-2.0
// Genesis Glimmer kernels for the vLLM 0.29.0 integration (SM86).
// Page layout inside vLLM's int8_per_token_head page of 264 bytes per token
// (one KV head per TP rank): K[BS][128] | V^T[128][BS] | half scales [BS][2].
#include "glimmer_common.cuh"

#ifndef LOCAL_ROPE
#define LOCAL_ROPE 0
#endif
#ifndef PREFILL
#define PREFILL 0
#endif

// NEOX RoPE on dims (d, d+64). theta in fp32 like vLLM's cache, reduced to
// [-pi, pi] before the fast sincos used with --use_fast_math.
__device__ __forceinline__ void rope4(float (&x)[4], int lane, long long pos, const float *freq) {
    #pragma unroll
    for (int i = 0; i < 2; i++) {
        float theta = __fmul_rn(float(pos), freq[lane + 32 * i]);
        float cycles = rintf(theta * 0.15915494309189535f);
        theta = __fmaf_rn(cycles, -6.2831854820251465f, theta);
        theta = __fmaf_rn(cycles, 1.7484555314695172e-7f, theta);
        float sn, cs;
        sincosf(theta, &sn, &cs);
        float a = x[i], c = x[i + 2];
        x[i] = a * cs - c * sn;
        x[i + 2] = a * sn + c * cs;
    }
}

// Draft tree control (genesis_glimmer/tree.py): ctl = {on, T, rows}. While a tree
// step runs, row t of request b has RoPE position positions[t] + delta[t] (its
// logical depth) and ancestor bits bits[t] (bit i = node i, the anchor included).
// The model runner resets ctl[0] after sampling, so chain steps replaying the same
// CUDA graph read the causal defaults.
__device__ __forceinline__ long long tree_pos(const long long *positions, const int *ctl,
                                              const int *delta, int t) {
    long long p = positions[t];
    if (ctl[0] && t < ctl[2]) p += delta[t];
    return p;
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int s = 16; s; s /= 2) v += __shfl_xor_sync(0xffffffff, v, s);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
    #pragma unroll
    for (int s = 16; s; s /= 2) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, s));
    return v;
}

// First layer input: pre-norm (eps 1e-5) + per-token INT8 of the rotated residual.
extern "C" __global__ void __launch_bounds__(416) gl_norm_q8(
    const half *r, int8_t *q, float *scale, const float *factor) {
    const int j = threadIdx.x * 16;
    const size_t off = (size_t)blockIdx.x * 6656 + j;
    __shared__ float sq[13], mx[13];
    float v[16], ss = 0.f, peak = 0.f;
    #pragma unroll
    for (int i = 0; i < 16; i++) {
        v[i] = __half2float(r[off + i]);
        ss += v[i] * v[i];
        peak = fmaxf(peak, fabsf(v[i]));
    }
    peak = reduce<13, true>(peak, mx);
    float pre = rsqrtf(reduce<13, false>(ss, sq) / 6656.f + 1.e-5f);
    if (!threadIdx.x) scale[blockIdx.x] = pre * peak / 127.f * factor[0];
    store8(q + off, v, 127.f / fmaxf(peak, 1.e-12f));
}

// KV writer. Warp 0 handles K (QK-norm, RoPE, H128), warp 1 handles V.
extern "C" __global__ void __launch_bounds__(64) gl_write(
    const half *k, const half *v, int sk, int sv, const long long *positions,
    const long long *slots, const float *freq, const int *ctl, const int *delta,
    int8_t *pool, int block, long long blk) {
    const int t = blockIdx.x;
    const long long slot = slots[t];
    if (slot < 0) return;
    const int lane = threadIdx.x & 31, which = threadIdx.x >> 5;
    const half *src = which ? v + (size_t)t * sv : k + (size_t)t * sk;
    float x[4];
    #pragma unroll
    for (int i = 0; i < 4; i++) x[i] = __half2float(src[lane + 32 * i]);
    if (!which) {
        float f = rsqrtf(warp_sum(x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3]) * (1.f / 128) + 1.e-5f);
        #pragma unroll
        for (int i = 0; i < 4; i++) x[i] *= f;
#if LOCAL_ROPE
        rope4(x, lane, tree_pos(positions, ctl, delta, t), freq);
#endif
        fwht(x);
    }
    float peak = warp_max(fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3]))));
    half hs = __float2half(fmaxf(peak / 127.f, 0x1p-24f));
    float s = __half2float(hs);
    int8_t *base = pool + (slot / block) * blk;
    const int off = (int)(slot % block);
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        const int d = lane + 32 * i;
        const int8_t q = (int8_t)max(-127, min(127, __float2int_rn(x[i] / s)));
        base[which ? (size_t)block * (128 + d) + off : (size_t)off * 128 + d] = q;
    }
    if (!lane) reinterpret_cast<half *>(base + 256 * (size_t)block)[off * 2 + which] = hs;
}

// Query preparation: QK-norm, x3.87, RoPE, H128. One warp per head (16 per rank).
// Decode: INT8 rows in the SK-30 layout [B][TILES*64][128] with log2 scales.
// PREFILL: fp16 [T][16][128] for FlashInfer.
extern "C" __global__ void __launch_bounds__(512) gl_prepq(
    const half *qin, int sq, const long long *positions, const float *freq, const int *ctl,
    const int *delta, int length, int8_t *qout, float *qs, half *q16) {
    const int lane = threadIdx.x & 31, head = threadIdx.x >> 5;
    const int j = blockIdx.x, b = blockIdx.y;
    const size_t t = (size_t)b * length + j;
    const half *src = qin + t * sq + head * 128;
    float x[4];
    #pragma unroll
    for (int i = 0; i < 4; i++) x[i] = __half2float(src[lane + 32 * i]);
    float f = 3.87f * rsqrtf(warp_sum(x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3]) * (1.f / 128) + 1.e-5f);
    #pragma unroll
    for (int i = 0; i < 4; i++) x[i] *= f;
#if LOCAL_ROPE
    rope4(x, lane, tree_pos(positions, ctl, delta, (int)t), freq);
#endif
    fwht(x);
#if PREFILL
    #pragma unroll
    for (int i = 0; i < 4; i++) q16[(t * 16 + head) * 128 + lane + 32 * i] = __float2half(x[i]);
#else
    float peak = warp_max(fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3]))));
    float s = __half2float(__float2half(fmaxf(peak / 127.f, 0x1p-24f)));
    const int pitch = (length + 3) / 4 * 64;
    const size_t row = (size_t)b * pitch + j * 16 + head;
    if (!lane) qs[row] = s * 0.1275174308f;  // log2(e) / sqrt(128)
    #pragma unroll
    for (int i = 0; i < 4; i++)
        qout[row * 128 + lane + 32 * i] = (int8_t)max(-127, min(127, __float2int_rn(x[i] / s)));
#endif
}

// SK-30 row metadata for a uniform batch with L tokens per request. Chain steps
// use causal bits and depth = index. Tree steps (ctl on with T == L) read the
// per-request bits and depth offsets. Padded requests (seqlen < L) see nothing.
extern "C" __global__ void __launch_bounds__(256) gl_rows(
    const int *seqlen, const int *ctl, const int *bits, const int *delta, int L, int window,
    int *lim, int *base, int *mask, int *first) {
    const int b = blockIdx.x, pitch = (L + 3) / 4 * 64;
    if (threadIdx.x >= pitch) return;
    const int node = threadIdx.x / 16;
    const size_t row = (size_t)b * pitch + threadIdx.x;
    const int n = seqlen[b], p = n - L;
    const bool ok = node < L && p >= 0;
    int m = (2 << node) - 1, depth = node;
    if (ok && ctl[0] && ctl[1] == L) {
        m = bits[b * L + node];
        depth = node + delta[b * L + node];
    }
    lim[row] = ok ? n - 1 : -1;
    base[row] = p - 1;
    mask[row] = ok ? m : 0;
    first[row] = ok ? p + depth + 1 - window : 0;
}

// Pages -> FlashInfer NHD fp16 [n][2][BS][1][128]. K stays in the rotated basis.
extern "C" __global__ void __launch_bounds__(128) gl_dequant(
    const int8_t *pool, const long long *ids, int block, long long blk, half *out) {
    const int p = blockIdx.x, off = blockIdx.y, d = threadIdx.x;
    const int8_t *base = pool + ids[p] * blk;
    const half *sc = reinterpret_cast<const half *>(base + 256 * (size_t)block) + off * 2;
    out[(((size_t)p * 2 + 0) * block + off) * 128 + d] = __float2half(base[(size_t)off * 128 + d] * __half2float(sc[0]));
    out[(((size_t)p * 2 + 1) * block + off) * 128 + d] = __float2half(base[(size_t)block * (128 + d) + off] * __half2float(sc[1]));
}
