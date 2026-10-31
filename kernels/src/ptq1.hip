// SPDX-License-Identifier: Apache-2.0
// hipfire — see LICENSE and NOTICE in the project root.

#include <hip/hip_runtime.h>
#include <stdint.h>

// PTQ1_0 (PrismML ternary, group 128) decode kernels.
//
// Block (28 B): qs[0..24) five base-3 digits per byte, qh[24..26) four digits
// per byte, fp16 scale d at [26..28). Digit n of byte m lands on element
//   16n + m            for m < 16,
//   80 + 8n + (m - 16) for 16 <= m < 24,
//   120 + 2n + h       for qh[h].
// llama.cpp decodes digit n as ((q * 3^n mod 256) * 3) >> 8. These kernels use
// the digit planes F_n(q) = floor(q * 3^n / 256) instead, with
// t_n = F_{n+1} - 3 F_n. Every identity used below is proven in lean/Ptq1:
//   Ptq1.Trit.F_succ         plane recurrence, for every byte;
//   Ptq1.Lanes.gather_is_planes  the and/x3/v_perm sequence yields the planes;
//   Ptq1.Block.kernelSub_eq_ref  the per-sub-block integer equals llama.cpp's;
//   Ptq1.Block.acc_bound     the int32 accumulators cannot overflow.
//
// Activations are q8 with one scale per 32 elements (d = amax/127,
// q = round(x/d)) plus the exact integer sum of each 32-group, which folds the
// digit bias (t - 1) into one subtraction per sub-block.

typedef uint32_t u32x3 __attribute__((ext_vector_type(3)));
typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));

// Bytes [lo.b1, hi.b1, lo.b3, hi.b3]: the planes of four consecutive weight bytes.
__device__ __forceinline__ uint32_t ptq1_gather(uint32_t hi, uint32_t lo) {
    return __builtin_amdgcn_perm(hi, lo, 0x07030501u);
}

// v_dot4_i32_iu8: unsigned planes times signed q8 activations.
__device__ __forceinline__ int ptq1_dot4(uint32_t planes, int act, int acc) {
    return __builtin_amdgcn_sudot4(false, (int)planes, true, act, acc, false);
}

// Integer core of one block, scaled: d_w * sum_s d_s (pos_s - 3 neg_s - sum_s).
__device__ __forceinline__ float ptq1_block_dot(const uint32_t (&w)[7], const int8_t* __restrict__ xq,
                                                const float* __restrict__ xd, const int* __restrict__ xs) {
    const int4* xa4 = (const int4*)xq;
    int a[32];
#pragma unroll
    for (int i = 0; i < 8; i++) {
        const int4 v = xa4[i];
        a[4 * i] = v.x; a[4 * i + 1] = v.y; a[4 * i + 2] = v.z; a[4 * i + 3] = v.w;
    }
    int pos0 = 0, pos1 = 0, pos2 = 0, pos3 = 0, neg0 = 0, neg1 = 0, neg2 = 0, neg3 = 0;
    // 16-byte stage: word k, digit n -> activation word 4n + k, sub-block n / 2.
#pragma unroll
    for (int k = 0; k < 4; k++) {
        uint32_t lo = w[k] & 0x00FF00FFu, hi = (w[k] >> 8) & 0x00FF00FFu;
        lo *= 3; hi *= 3; const uint32_t g1 = ptq1_gather(hi, lo);
        lo *= 3; hi *= 3; const uint32_t g2 = ptq1_gather(hi, lo);
        lo *= 3; hi *= 3; const uint32_t g3 = ptq1_gather(hi, lo);
        lo *= 3; hi *= 3; const uint32_t g4 = ptq1_gather(hi, lo);
        lo *= 3; hi *= 3; const uint32_t g5 = ptq1_gather(hi, lo);
        pos0 = ptq1_dot4(g1, a[k], pos0);
        pos0 = ptq1_dot4(g2, a[4 + k], pos0);  neg0 = ptq1_dot4(g1, a[4 + k], neg0);
        pos1 = ptq1_dot4(g3, a[8 + k], pos1);  neg1 = ptq1_dot4(g2, a[8 + k], neg1);
        pos1 = ptq1_dot4(g4, a[12 + k], pos1); neg1 = ptq1_dot4(g3, a[12 + k], neg1);
        pos2 = ptq1_dot4(g5, a[16 + k], pos2); neg2 = ptq1_dot4(g4, a[16 + k], neg2);
    }
    // 8-byte stage: word k, digit n -> activation word 20 + 2n + k.
#pragma unroll
    for (int k = 0; k < 2; k++) {
        uint32_t lo = w[4 + k] & 0x00FF00FFu, hi = (w[4 + k] >> 8) & 0x00FF00FFu;
        lo *= 3; hi *= 3; const uint32_t g1 = ptq1_gather(hi, lo);
        lo *= 3; hi *= 3; const uint32_t g2 = ptq1_gather(hi, lo);
        lo *= 3; hi *= 3; const uint32_t g3 = ptq1_gather(hi, lo);
        lo *= 3; hi *= 3; const uint32_t g4 = ptq1_gather(hi, lo);
        lo *= 3; hi *= 3; const uint32_t g5 = ptq1_gather(hi, lo);
        pos2 = ptq1_dot4(g1, a[20 + k], pos2);
        pos2 = ptq1_dot4(g2, a[22 + k], pos2); neg2 = ptq1_dot4(g1, a[22 + k], neg2);
        pos3 = ptq1_dot4(g3, a[24 + k], pos3); neg3 = ptq1_dot4(g2, a[24 + k], neg3);
        pos3 = ptq1_dot4(g4, a[26 + k], pos3); neg3 = ptq1_dot4(g3, a[26 + k], neg3);
        pos3 = ptq1_dot4(g5, a[28 + k], pos3); neg3 = ptq1_dot4(g4, a[28 + k], neg3);
    }
    // qh: both bytes in 16-bit lanes; activation words 30 and 31 each take two digits.
    {
        const uint32_t v = (w[6] & 0xFFu) | ((w[6] & 0xFF00u) << 8);
        const uint32_t v1 = v * 3, v2 = v1 * 3, v3 = v2 * 3, v4 = v3 * 3;
        const uint32_t p12 = __builtin_amdgcn_perm(v2, v1, 0x07050301u);
        const uint32_t p01 = __builtin_amdgcn_perm(v1, 0u, 0x07050c0cu);
        const uint32_t p34 = __builtin_amdgcn_perm(v4, v3, 0x07050301u);
        const uint32_t p23 = __builtin_amdgcn_perm(v3, v2, 0x07050301u);
        pos3 = ptq1_dot4(p12, a[30], pos3); neg3 = ptq1_dot4(p01, a[30], neg3);
        pos3 = ptq1_dot4(p34, a[31], pos3); neg3 = ptq1_dot4(p23, a[31], neg3);
    }
    const float4 d = *(const float4*)xd;
    const int4 s = *(const int4*)xs;
    const float dw = (float)__builtin_bit_cast(_Float16, (unsigned short)(w[6] >> 16));
    const float t = d.x * (float)(pos0 - 3 * neg0 - s.x) + d.y * (float)(pos1 - 3 * neg1 - s.y)
                  + d.z * (float)(pos2 - 3 * neg2 - s.z) + d.w * (float)(pos3 - 3 * neg3 - s.w);
    return dw * t;
}

__device__ __forceinline__ void ptq1_load_block(const uint8_t* __restrict__ bp, uint32_t (&w)[7]) {
    // Two loads per block; block starts are only dword aligned, which global
    // loads accept.
    const u32x4 a = *(const u32x4*)bp;
    const u32x3 b = *(const u32x3*)(bp + 16);
    w[0] = a.x; w[1] = a.y; w[2] = a.z; w[3] = a.w; w[4] = b.x; w[5] = b.y; w[6] = b.z;
}

// BF16 row (unfolded projections such as delta-net alpha/beta) against the
// f32 activation, LPR lanes per row. Four independent 8-element steps per
// iteration keep four loads in flight per lane; needs K % (LPR * 32) == 0.
template <int LPR>
__device__ __forceinline__ float bf16_row_dot(const uint16_t* __restrict__ row, const float* x, int K, int sub) {
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int i = sub * 8; i < K; i += LPR * 32) {
#pragma unroll
        for (int u = 0; u < 4; u++) {
            const int e = i + u * LPR * 8;
            const uint4 p = *(const uint4*)(row + e);
            const float4 a = *(const float4*)(x + e);
            const float4 b = *(const float4*)(x + e + 4);
            float s = acc[u];
            s = fmaf(__uint_as_float(p.x << 16), a.x, s);
            s = fmaf(__uint_as_float(p.x & 0xFFFF0000u), a.y, s);
            s = fmaf(__uint_as_float(p.y << 16), a.z, s);
            s = fmaf(__uint_as_float(p.y & 0xFFFF0000u), a.w, s);
            s = fmaf(__uint_as_float(p.z << 16), b.x, s);
            s = fmaf(__uint_as_float(p.z & 0xFFFF0000u), b.y, s);
            s = fmaf(__uint_as_float(p.w << 16), b.z, s);
            s = fmaf(__uint_as_float(p.w & 0xFFFF0000u), b.w, s);
            acc[u] = s;
        }
    }
    float acc_all = (acc[0] + acc[1]) + (acc[2] + acc[3]);
#pragma unroll
    for (int off = LPR / 2; off > 0; off >>= 1) acc_all += __shfl_xor(acc_all, off);
    return acc_all;
}

// ---------------------------------------------------------------------------
// Activation preparation for a Hadamard-folded PTQ1_0 consumer.
//
// v = f(x, x2) by mode, then v *= signs, then the normalized Sylvester-Hadamard
// transform on every 1024-element block (H/32), then q8 per 32. One workgroup
// of 256 threads per 1024 block; thread t owns elements t + 256 j.
//   mode 1: v = rmsnorm(x over all K) * w
//   mode 2: v = silu(x) * x2                       (SwiGLU)
//   mode 3: v = rmsnorm(x over 128-wide heads) * w[i % 128] * silu(x2)  (gated delta-net norm)
//   mode 4: v = x * sigmoid(x2)                    (gated attention output)
// Mode 1 computes the sum over all K in every workgroup (5 float4 loads per
// thread for K = 5120). Leaving 1/rms out of the activation instead (q8 values
// do not change under a common scale; the GEMV rows would take it from
// per-block sums) measured slower, 65.3 against 66.5 steps/s: every GEMV
// workgroup then loads the sums after the wait.
// If vout is non-null it receives v before the signs (the unrotated input of
// projections that are not Hadamard-folded).
// ---------------------------------------------------------------------------
__device__ __forceinline__ float wave_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor(v, o);
    return v;
}

// x is not __restrict__: in a chained launch the delta-net recurrence of the
// same launch writes it.
__device__ __forceinline__ void ptq1_prep_block(
    int blk, const float* x, const float* x2, const float* __restrict__ nw,
    const float* __restrict__ signs, float* vout, int8_t* xq, float* xd, int* xs, int K, float eps, int mode)
{
    __shared__ float red[8];
    __shared__ float lds[1024];
    const int t = threadIdx.x, lane = t & 31, wave = t >> 5;
    const int base = blk * 1024;
    // Issue every load this thread needs up front: the stage is latency-bound.
    float xo[4], sg[4], a2[4];
#pragma unroll
    for (int j = 0; j < 4; j++) {
        const int i = base + t + 256 * j;
        xo[j] = x[i];
        sg[j] = signs[i];
        a2[j] = mode == 1 ? nw[i] : x2[i];
    }
    float v[4];
    if (mode == 1) {
        // Sum of squares over all K, one float4 per thread per 1024 elements.
        const float4* x4 = (const float4*)x;
        float ss = 0.f;
#pragma unroll 4
        for (int i = t; i < (K >> 2); i += 256) {
            const float4 u = x4[i];
            ss = fmaf(u.x, u.x, fmaf(u.y, u.y, fmaf(u.z, u.z, fmaf(u.w, u.w, ss))));
        }
        ss = wave_sum(ss);
        if (lane == 0) red[wave] = ss;
        __syncthreads();
        float tot = 0.f;
#pragma unroll
        for (int i = 0; i < 8; i++) tot += red[i];
        const float scale = 1.0f / sqrtf(tot / (float)K + eps);
#pragma unroll
        for (int j = 0; j < 4; j++) v[j] = xo[j] * scale * a2[j];
    } else if (mode == 3) {
        // Head of element t + 256 j is (t + 256 j) / 128: waves 0..3 hold head 2j, 4..7 head 2j + 1.
        float ss[4];
#pragma unroll
        for (int j = 0; j < 4; j++) ss[j] = wave_sum(xo[j] * xo[j]);
        __shared__ float hred[8][4];
        if (lane == 0) {
#pragma unroll
            for (int j = 0; j < 4; j++) hred[wave][j] = ss[j];
        }
        __syncthreads();
        const int h0 = (wave >> 2) << 2;
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const float tot = hred[h0][j] + hred[h0 + 1][j] + hred[h0 + 2][j] + hred[h0 + 3][j];
            const float scale = 1.0f / sqrtf(tot / 128.0f + eps);
            const float z = a2[j];
            v[j] = xo[j] * scale * nw[(t + 256 * j) & 127] * (z / (1.0f + expf(-z)));
        }
    } else {
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const float a = xo[j];
            if (mode == 2) v[j] = (a / (1.0f + expf(-a))) * a2[j];
            else v[j] = a * (1.0f / (1.0f + expf(-a2[j])));
        }
    }
#pragma unroll
    for (int j = 0; j < 4; j++) {
        if (vout) vout[base + t + 256 * j] = v[j];
        v[j] *= sg[j];
    }
    // Butterflies with stride 1..16 inside the wave.
#pragma unroll
    for (int s = 1; s < 32; s <<= 1) {
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const float o = __shfl_xor(v[j], s);
            v[j] = (t & s) ? (o - v[j]) : (v[j] + o);
        }
    }
    // Stride 32, 64, 128 across waves.
#pragma unroll
    for (int s = 32; s < 256; s <<= 1) {
#pragma unroll
        for (int j = 0; j < 4; j++) lds[t + 256 * j] = v[j];
        __syncthreads();
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const float o = lds[(t ^ s) + 256 * j];
            v[j] = (t & s) ? (o - v[j]) : (v[j] + o);
        }
        __syncthreads();
    }
    // Stride 256 and 512 inside the thread.
    { float a = v[0], b = v[1]; v[0] = a + b; v[1] = a - b; a = v[2]; b = v[3]; v[2] = a + b; v[3] = a - b; }
    { float a = v[0], b = v[2]; v[0] = a + b; v[2] = a - b; a = v[1]; b = v[3]; v[1] = a + b; v[3] = a - b; }
#pragma unroll
    for (int j = 0; j < 4; j++) {
        const float u = v[j] * (1.0f / 32.0f);
        float amax = fabsf(u);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor(amax, o));
        const float d = amax / 127.0f;
        const int q = amax == 0.0f ? 0 : (int)roundf(u / d);
        int sum = q;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor(sum, o);
        const int i = base + t + 256 * j;
        xq[i] = (int8_t)q;
        if (lane == 0) { xd[i >> 5] = d; xs[i >> 5] = sum; }
    }
}

// ---------------------------------------------------------------------------
// Token embedding from a Hadamard-latent PTQ1_0 table: h = signs * (H z) / 32
// per 1024 block, z the dequantized row. One workgroup per 1024 block.
// ---------------------------------------------------------------------------
__device__ __forceinline__ float ptq1_elem(const uint8_t* __restrict__ blk, int e) {
    int byte, n;
    if (e < 80) { byte = e & 15; n = e >> 4; }
    else if (e < 120) { byte = 16 + ((e - 80) & 7); n = (e - 80) >> 3; }
    else { byte = 24 + ((e - 120) & 1); n = (e - 120) >> 1; }
    const uint32_t pow3[5] = {1u, 3u, 9u, 27u, 81u};
    const uint32_t q = (blk[byte] * pow3[n]) & 0xFFu;
    const int t = (int)((q * 3u) >> 8) - 1;
    const float d = (float)__builtin_bit_cast(_Float16, (unsigned short)(blk[26] | (blk[27] << 8)));
    return (float)t * d;
}

extern "C" __global__ __launch_bounds__(256) void ptq1_embed(
    const uint8_t* __restrict__ table, const int* __restrict__ token, const float* __restrict__ signs,
    float* __restrict__ out, int K)
{
    __shared__ float lds[1024];
    const int t = threadIdx.x;
    const int base = blockIdx.x * 1024;
    const uint8_t* row = table + (size_t)token[0] * (size_t)(K >> 7) * 28;
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; j++) {
        const int i = base + t + 256 * j;
        v[j] = ptq1_elem(row + (size_t)(i >> 7) * 28, i & 127);
    }
#pragma unroll
    for (int s = 1; s < 32; s <<= 1) {
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const float o = __shfl_xor(v[j], s);
            v[j] = (t & s) ? (o - v[j]) : (v[j] + o);
        }
    }
#pragma unroll
    for (int s = 32; s < 256; s <<= 1) {
#pragma unroll
        for (int j = 0; j < 4; j++) lds[t + 256 * j] = v[j];
        __syncthreads();
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const float o = lds[(t ^ s) + 256 * j];
            v[j] = (t & s) ? (o - v[j]) : (v[j] + o);
        }
        __syncthreads();
    }
    { float a = v[0], b = v[1]; v[0] = a + b; v[1] = a - b; a = v[2]; b = v[3]; v[2] = a + b; v[3] = a - b; }
    { float a = v[0], b = v[2]; v[0] = a + b; v[2] = a - b; a = v[1]; b = v[3]; v[1] = a + b; v[3] = a - b; }
#pragma unroll
    for (int j = 0; j < 4; j++) {
        const int i = base + t + 256 * j;
        out[i] = v[j] * (1.0f / 32.0f) * signs[i];
    }
}
