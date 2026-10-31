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

// ---------------------------------------------------------------------------
// Gated delta net, decode.
//
// gdn_pre_wave, one wave per 128-channel group:
//   groups [0, n_k)        q heads: conv4 + silu, l2 norm, * 1/sqrt(hd)
//   groups [n_k, 2 n_k)    k heads: conv4 + silu, l2 norm
//   groups [2 n_k, ...)    v heads: conv4 + silu
// conv: y = w3 x + w2 s0 + w1 s1 + w0 s2 with the ring s0 = x(t-1), s1, s2
// (layout of hipfire's conv1d_silu_split), state updated in place.
// ---------------------------------------------------------------------------
__device__ __forceinline__ void gdn_pre_wave(
    int wv, const float* __restrict__ qkv, const float* __restrict__ conv_w, float* __restrict__ conv_state,
    float* q_out, float* k_out, float* v_out, int n_k, int n_v, float eps)
{
    const int lane = threadIdx.x & 31;
    if (wv >= 2 * n_k + n_v) return;
    float y[4];
    float ss = 0.f;
#pragma unroll
    for (int j = 0; j < 4; j++) {
        const int c = wv * 128 + lane + 32 * j;
        const float x = qkv[c];
        float* st = conv_state + (size_t)c * 3;
        const float s0 = st[0], s1 = st[1], s2 = st[2];
        const float* wc = conv_w + (size_t)c * 4;
        const float t = wc[3] * x + wc[2] * s0 + wc[1] * s1 + wc[0] * s2;
        st[2] = s1; st[1] = s0; st[0] = x;
        y[j] = t / (1.0f + expf(-t));
        ss = fmaf(y[j], y[j], ss);
    }
    if (wv < 2 * n_k) {
        ss = wave_sum(ss);
        float scale = rsqrtf(ss + eps);
        if (wv < n_k) scale *= 0.08838834764831845f;  // 1/sqrt(128)
        float* dst = wv < n_k ? q_out + (size_t)wv * 128 : k_out + (size_t)(wv - n_k) * 128;
#pragma unroll
        for (int j = 0; j < 4; j++) dst[lane + 32 * j] = y[j] * scale;
    } else {
        float* dst = v_out + (size_t)(wv - 2 * n_k) * 128;
#pragma unroll
        for (int j = 0; j < 4; j++) dst[lane + 32 * j] = y[j];
    }
}

// ---------------------------------------------------------------------------
// Chained launches.
//
// A decode step is a strict chain: every GEMV consumes what the latency-bound
// kernels before it produce. Each GEMV launch therefore also runs those
// kernels, as a short chain of stages, each a contiguous range of workgroups
// in this order, which saves their launches and the gaps between them:
//   [gdn pre][gdn recurrence][activation prep][bf16 rows + PTQ1_0 rows]
// Every workgroup of a stage bumps the stage's counter when it is done; a
// later stage waits for the counter before it reads what the earlier stage
// wrote. A delta-net recurrence workgroup loads its state rows first, since
// they do not depend on the pre stage. A stage waits only on lower-numbered
// workgroups, and workgroups are dispatched in index order: whatever a
// resident workgroup waits on is resident or finished, so the chain cannot
// deadlock. sync holds three counters per launch, zeroed once per step.
//
// One thread per workgroup polls, the workgroup barrier releases the rest, and
// nobody invalidates caches afterwards. That is sound because no line a stage
// writes is read in this launch before the stage is complete: the dispatch of
// the launch invalidated L0/L1, and the writer waits for its stores to reach
// L2 before it signals. A first read after the wait therefore misses down to
// L2 or hits a line the writer itself left in the shared L0. Measured on
// gfx1100 (decode loop): polling from every wave cost 48 tok/s and an
// agent-scope acquire per workgroup 60 tok/s against 62-65 here.
// ---------------------------------------------------------------------------
__device__ __forceinline__ void chain_signal(unsigned* c) {
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) __hip_atomic_fetch_add(c, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
}

__device__ __forceinline__ void chain_wait(unsigned* c, unsigned n) {
    if (threadIdx.x == 0) {
        while (__hip_atomic_load(c, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) < n) __builtin_amdgcn_s_sleep(1);
    }
    __syncthreads();
}

// bonsai delta-net recurrence: S <- a S + k (x) delta with delta = (v - a S k)
// beta, out = S q, for every value head (128 x 128 fp32 state, rows = value
// channel). Each wave owns GDN_ROWS rows of one head; lanes cover the 128 key
// columns, four each. One pass per row: S.k and S.q come from the old row, the
// new row is written back and out = a (S.q) + delta (k.q). Value head h reads
// key head h / rep (grouped order). Gates are applied here: beta = sigmoid(b),
// a = exp(softplus(alpha + dt) * ssm_a). The state rows are loaded before the
// wait on the pre stage, which produces q, k and v.
#define GDN_ROWS 8
#define GDN_WAVES_PER_HEAD (128 / GDN_ROWS)
__device__ __forceinline__ void gdn_rec_stage(
    int blk, const float* q, const float* k, const float* v, const float* __restrict__ ab,
    const float* __restrict__ dt_bias, const float* __restrict__ ssm_a, float* __restrict__ state, float* out,
    int n_v, int rep, unsigned* wait_ctr, unsigned wait_n)
{
    const int lane = threadIdx.x & 31;
    const int wv = blk * 8 + (threadIdx.x >> 5);
    const int h = wv / GDN_WAVES_PER_HEAD;
    const bool active = h < n_v;
    const int r0 = (wv % GDN_WAVES_PER_HEAD) * GDN_ROWS;
    float* S = state + (size_t)(active ? h : 0) * 128 * 128;
    float4 s[GDN_ROWS];
    if (active) {
#pragma unroll
        for (int r = 0; r < GDN_ROWS; r++) s[r] = *(const float4*)(S + (size_t)(r0 + r) * 128 + lane * 4);
    }
    chain_wait(wait_ctr, wait_n);
    if (!active) return;
    const int kh = h / rep;
    const float4 kv4 = *(const float4*)(k + (size_t)kh * 128 + lane * 4);
    const float4 qv4 = *(const float4*)(q + (size_t)kh * 128 + lane * 4);
    const float kq = wave_sum(kv4.x * qv4.x + kv4.y * qv4.y + kv4.z * qv4.z + kv4.w * qv4.w);
    const float braw = ab[n_v + h];
    const float beta = 1.0f / (1.0f + expf(-braw));
    const float g = ab[h] + dt_bias[h];
    const float sp = g > 20.0f ? g : (g < -20.0f ? expf(g) : log1pf(expf(g)));
    const float a = expf(sp * ssm_a[h]);
    float sk[GDN_ROWS], sq[GDN_ROWS];
#pragma unroll
    for (int r = 0; r < GDN_ROWS; r++) {
        sk[r] = s[r].x * kv4.x + s[r].y * kv4.y + s[r].z * kv4.z + s[r].w * kv4.w;
        sq[r] = s[r].x * qv4.x + s[r].y * qv4.y + s[r].z * qv4.z + s[r].w * qv4.w;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
#pragma unroll
        for (int r = 0; r < GDN_ROWS; r++) {
            sk[r] += __shfl_xor(sk[r], o);
            sq[r] += __shfl_xor(sq[r], o);
        }
    }
    const float* vh = v + (size_t)h * 128 + r0;
#pragma unroll
    for (int r = 0; r < GDN_ROWS; r++) {
        const float delta = (vh[r] - a * sk[r]) * beta;
        float4 n;
        n.x = a * s[r].x + kv4.x * delta;
        n.y = a * s[r].y + kv4.y * delta;
        n.z = a * s[r].z + kv4.z * delta;
        n.w = a * s[r].w + kv4.w * delta;
        *(float4*)(S + (size_t)(r0 + r) * 128 + lane * 4) = n;
        if (lane == r) out[(size_t)h * 128 + r0 + r] = a * sq[r] + delta * kq;
    }
}

// One bf16 matrix and up to four PTQ1_0 matrices, rows concatenated over the
// stage in that order. bf16 rows: yb[r] = Wb[r] . xf (f32 activation; first,
// they are latency-bound); PTQ1_0 segment i: y_i[r] = (acc ? y_i[r] : 0) +
// W_i[r] . x. Segment pointers are picked with selects: indexing an array of
// them by a runtime value would place the array in scratch memory.
template <int LPR>
__device__ __forceinline__ void ptq1_gemv_stage(
    int blk, const uint8_t* w0, const uint8_t* w1, const uint8_t* w2, const uint8_t* w3, float* y0, float* y1,
    float* y2, float* y3, int m0, int m1, int m2, int m3, const int8_t* xq, const float* xd, const int* xs,
    int K, int accumulate, const uint16_t* __restrict__ wb, float* __restrict__ yb, int mb, const float* xf,
    unsigned* wait_ctr, unsigned wait_n)
{
    const int lane = threadIdx.x & 31;
    const int sub = lane % LPR;
    const int row = (blk * 8 + (threadIdx.x >> 5)) * (32 / LPR) + lane / LPR;
    const int nb = K >> 7;
    const int mq = m0 + m1 + m2 + m3;
    const bool bf = row < mb;
    int r = row - mb;
    const bool valid = !bf && r < mq;
    if (!valid) r = 0;
    const uint8_t* w = w0;
    float* y = y0;
    if (r >= m0) { r -= m0; w = w1; y = y1;
        if (r >= m1) { r -= m1; w = w2; y = y2;
            if (r >= m2) { r -= m2; w = w3; y = y3; } } }
    const uint8_t* wr = w + (size_t)r * (size_t)nb * 28;
    if (wait_n) chain_wait(wait_ctr, wait_n);
    // The first block decodes on its own, then the next block's load is in
    // flight while the current one decodes. Measured in graph replay (median of
    // three interleaved runs): this shape 64.5 steps/s; one pipelined loop from
    // the first block 61.1; a two-block-deep pipeline 60.0. Loading weights
    // before the wait (to overlap the prep stage) does not pay either: the
    // burst slows the prep's own loads (prep done after 7-9 us, not ~3 us).
    uint32_t first[7];
    if (valid && sub < nb) ptq1_load_block(wr + (size_t)sub * 28, first);
    if (bf) {
        const float acc = bf16_row_dot<LPR>(wb + (size_t)row * K, xf, K, sub);
        if (sub == 0) yb[row] = acc;
    } else if (valid) {  // whole lane groups take one branch
        float acc = 0.0f;
        if (sub < nb) acc += ptq1_block_dot(first, xq + (size_t)sub * 128, xd + (size_t)sub * 4, xs + (size_t)sub * 4);
        int b = sub + LPR;
        uint32_t cur[7];
        if (b < nb) ptq1_load_block(wr + (size_t)b * 28, cur);
        while (b < nb) {
            const int bn = b + LPR;
            uint32_t nxt[7];
            if (bn < nb) ptq1_load_block(wr + (size_t)bn * 28, nxt);
            acc += ptq1_block_dot(cur, xq + (size_t)b * 128, xd + (size_t)b * 4, xs + (size_t)b * 4);
#pragma unroll
            for (int k = 0; k < 7; k++) cur[k] = nxt[k];
            b = bn;
        }
#pragma unroll
        for (int off = LPR / 2; off > 0; off >>= 1) acc += __shfl_xor(acc, off);
        if (sub == 0) y[r] = accumulate ? y[r] + acc : acc;
    }
}

// Reads [p, p + bytes) in chunks of PTQ1_PREFETCH_CHUNK so that the GEMV rows
// find those weight bytes in L2 / Infinity Cache. The loads feed an empty asm
// so they are not removed.
#define PTQ1_PREFETCH_CHUNK (256 * 16 * 8)
__device__ __forceinline__ void ptq1_prefetch(const uint8_t* __restrict__ p, int bytes, int chunk) {
    const int base = chunk * PTQ1_PREFETCH_CHUNK;
#pragma unroll
    for (int i = 0; i < 8; i++) {
        const int off = base + (i * 256 + threadIdx.x) * 16;
        if (off + 16 <= bytes) {
            const uint4 v = *(const uint4*)(p + off);
            asm volatile("" ::"v"(v.x));
        }
    }
}

// Stage sizes in workgroups of 256 threads (mirrored by the Rust launcher):
//   gdn pre   ceil((2 n_k + n_v) / 8)    one wave per channel group (n_v > 0)
//   gdn rec   n_v * GDN_WAVES_PER_HEAD / 8                          (n_v > 0)
//   prep      K / 1024                                              (mode > 0)
//   prefetch  ceil(pf_bytes / PTQ1_PREFETCH_CHUNK)   leading bytes of w0
//   GEMV      ceil((mb + m0 + m1 + m2 + m3) / (8 * 32 / LPR))
// The recurrence writes px, the prep input; the bf16 rows read vout. The
// prefetch stage does not wait: it keeps DRAM busy while the GEMV rows wait
// for the prep.
//
// Preparing the RMS norm and SwiGLU inputs in the launch that produces them,
// one 1024-block at a time (every producer workgroup fences its row writes and
// adds to a per-block counter, a trailing workgroup per block waits and
// prepares it), measured slower: 64.0 against 65.8 steps/s, because every
// producer workgroup then waits for its stores before it exits.
template <int LPR>
__device__ __forceinline__ void ptq1_chain_body(
    const uint8_t* w0, const uint8_t* w1, const uint8_t* w2, const uint8_t* w3, float* y0, float* y1,
    float* y2, float* y3, int m0, int m1, int m2, int m3, int8_t* xq, float* xd, int* xs, int K,
    int accumulate, const uint16_t* wb, float* yb, int mb, int mode, float* px, const float* px2,
    const float* pnw, const float* signs, float* vout, float eps, const float* qkv, const float* conv_w,
    float* conv_state, float* gq, float* gk, float* gv, const float* ab, const float* dt_bias,
    const float* ssm_a, float* state, int n_k, int n_v, int pf_bytes, unsigned* sync)
{
    const int n_pre = n_v ? (2 * n_k + n_v + 7) / 8 : 0;
    const int n_rec = n_v ? (n_v * GDN_WAVES_PER_HEAD + 7) / 8 : 0;
    const int n_prep = mode ? K >> 10 : 0;
    const int n_pf = (pf_bytes + PTQ1_PREFETCH_CHUNK - 1) / PTQ1_PREFETCH_CHUNK;
    int blk = blockIdx.x;
    if (blk < n_pre) {
        gdn_pre_wave(blk * 8 + (threadIdx.x >> 5), qkv, conv_w, conv_state, gq, gk, gv, n_k, n_v, eps);
        chain_signal(sync);
        return;
    }
    blk -= n_pre;
    if (blk < n_rec) {
        gdn_rec_stage(blk, gq, gk, gv, ab, dt_bias, ssm_a, state, px, n_v, n_v / n_k, sync, n_pre);
        chain_signal(sync + 1);
        return;
    }
    blk -= n_rec;
    if (blk < n_prep) {
        if (n_rec) chain_wait(sync + 1, n_rec);
        ptq1_prep_block(blk, px, px2, pnw, signs, vout, xq, xd, xs, K, eps, mode);
        chain_signal(sync + 2);
        return;
    }
    blk -= n_prep;
    if (blk < n_pf) {
        ptq1_prefetch(w0, pf_bytes, blk);
        return;
    }
    ptq1_gemv_stage<LPR>(blk - n_pf, w0, w1, w2, w3, y0, y1, y2, y3, m0, m1, m2, m3, xq, xd, xs, K,
                         accumulate, wb, yb, mb, vout, sync + 2, n_prep);
}

// No register bound: the kernel takes 121 VGPRs (12 waves per SIMD). Forcing
// 16 waves with amdgpu_waves_per_eu(16) fits it in 92 VGPRs without spills but
// measured the same in graph replay (67.9 against 68.1 steps/s).
#define PTQ1_CHAIN_KERNEL(name, LPR)                                                                    \
    extern "C" __global__ __launch_bounds__(256) void name(                                             \
        const uint8_t* w0, const uint8_t* w1, const uint8_t* w2, const uint8_t* w3, float* y0,          \
        float* y1, float* y2, float* y3, int m0, int m1, int m2, int m3, int8_t* xq, float* xd,          \
        int* xs, int K, int accumulate, const uint16_t* wb, float* yb, int mb, int mode, float* px,     \
        const float* px2, const float* pnw, const float* signs, float* vout, float eps,                 \
        const float* qkv, const float* conv_w, float* conv_state, float* gq, float* gk, float* gv,      \
        const float* ab, const float* dt_bias, const float* ssm_a, float* state, int n_k, int n_v,      \
        int pf_bytes, unsigned* sync) {                                                                 \
        ptq1_chain_body<LPR>(w0, w1, w2, w3, y0, y1, y2, y3, m0, m1, m2, m3, xq, xd, xs, K, accumulate, \
                             wb, yb, mb, mode, px, px2, pnw, signs, vout, eps, qkv, conv_w, conv_state, \
                             gq, gk, gv, ab, dt_bias, ssm_a, state, n_k, n_v, pf_bytes, sync);          \
    }

// 16 lanes per row for every K. Measured in graph replay (median of three
// interleaved runs): 16 lanes 67.9 steps/s; 32 lanes for K = 17408 66.4;
// 8 lanes for K < 8192 64.4; 8 lanes everywhere 61.0.
PTQ1_CHAIN_KERNEL(ptq1_chain_l16, 16)

// ---------------------------------------------------------------------------
// Full-attention Q/K preparation. qfull holds per head [q (hd) | gate (hd)].
// q: RMS norm with qn weight, NEOX RoPE over the first n_rot dims; gate copied
// out contiguous; k (in place): RMS norm with kn weight, same RoPE.
// One wave per head (q heads first, then k heads). hd == 256.
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(32) void bonsai_attn_qk(
    const float* __restrict__ qfull, float* __restrict__ q, float* __restrict__ gate, float* __restrict__ k,
    const float* __restrict__ qn, const float* __restrict__ kn, const int* __restrict__ pos_buf,
    int n_heads, int n_kv_heads, int n_rot, float theta_base, float eps)
{
    const int hd = 256;
    const int head = blockIdx.x;
    const int lane = threadIdx.x;
    const bool is_q = head < n_heads;
    const int h = is_q ? head : head - n_heads;
    float v[8];
    const float* src = is_q ? qfull + (size_t)h * 2 * hd : k + (size_t)h * hd;
    float ss = 0.f;
#pragma unroll
    for (int j = 0; j < 8; j++) { v[j] = src[lane + 32 * j]; ss = fmaf(v[j], v[j], ss); }
    ss = wave_sum(ss);
    const float scale = 1.0f / sqrtf(ss / (float)hd + eps);
    const float* nw = is_q ? qn : kn;
#pragma unroll
    for (int j = 0; j < 8; j++) v[j] = v[j] * scale * nw[lane + 32 * j];
    // NEOX rope: element i < n_rot/2 pairs with i + n_rot/2 (n_rot = 64: j = 0 with j = 1).
    const float p = (float)pos_buf[0];
    if (n_rot == 64) {
        const int i = lane;  // pair index 0..31
        const float theta = p * powf(theta_base, -2.0f * (float)i / 64.0f);
        const float c = cosf(theta), s = sinf(theta);
        const float x0 = v[0], x1 = v[1];
        v[0] = x0 * c - x1 * s;
        v[1] = x0 * s + x1 * c;
    }
    float* dst = is_q ? q + (size_t)h * hd : k + (size_t)h * hd;
#pragma unroll
    for (int j = 0; j < 8; j++) dst[lane + 32 * j] = v[j];
    if (is_q) {
        const float* g = qfull + (size_t)h * 2 * hd + hd;
        float* gd = gate + (size_t)h * hd;
#pragma unroll
        for (int j = 0; j < 8; j++) gd[lane + 32 * j] = g[lane + 32 * j];
    }
}
