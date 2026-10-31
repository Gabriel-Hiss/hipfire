// SPDX-License-Identifier: Apache-2.0
// hipfire — see LICENSE and NOTICE in the project root.

#include <hip/hip_runtime.h>
#include <stdint.h>

// PTQ1_0 prefill: many tokens per pass over the weights.
//
// The weight blocks are decoded to fp16 t * d (t in {-1, 0, 1}, d the block's
// fp16 scale: exact in fp16) and multiplied against fp16 activations with
// v_wmma_f32_16x16x16_f16, accumulating in f32 over the whole K. The decode
// uses the digit planes of ptq1.hip (F_n(q) = floor(q * 3^n / 256), digit
// F_(n+1) - 3 F_n), proven equal to llama.cpp's PTQ1_0 decoder in lean/Ptq1.
//
// Element order inside a 128-block (llama.cpp's): digit n of qs byte m is
// element 16n + m for m < 16 and 80 + 8n + (m - 16) for 16 <= m < 24; digit n
// of qh byte h is element 120 + 2n + h. With that order every 16-element
// K-step of WMMA is one "chunk" of digits:
//   chunks 0..4   plane n = chunk of qs bytes 0..15 (words 0..3)
//   chunk 5       planes 0, 1 of qs bytes 16..23 (words 4, 5)
//   chunk 6       planes 2, 3 of words 4, 5
//   chunk 7       plane 4 of words 4, 5, then planes 0..3 of the two qh bytes

typedef _Float16 half16 __attribute__((ext_vector_type(16)));
typedef float float8 __attribute__((ext_vector_type(8)));

// Digit plane F_n of the four bytes of a word, from lo = w & 0x00FF00FF and
// hi = (w >> 8) & 0x00FF00FF (p3 = 3^n): bytes [F(b0), F(b1), F(b2), F(b3)].
__device__ __forceinline__ uint32_t pf_plane(uint32_t lo, uint32_t hi, uint32_t p3) {
    return __builtin_amdgcn_perm(hi * p3, lo * p3, 0x07030501u);
}

// Digits (0, 1, 2 per byte) of plane n: F_(n+1) - 3 F_n, no borrow between bytes.
__device__ __forceinline__ uint32_t pf_digits(uint32_t lo, uint32_t hi, uint32_t p3) {
    const uint32_t f0 = pf_plane(lo, hi, p3);
    const uint32_t f1 = pf_plane(lo, hi, p3 * 3u);
    return f1 - f0 * 3u;
}

// Four digits to four fp16 values (d - 1) * scale: the digits pick 2-byte
// entries of the table {-scale, 0, +scale} held in tlo (bytes 0..3) and thi
// (bytes 4..5). Writes elements 0, 1 to h01 and 2, 3 to h23.
__device__ __forceinline__ void pf_expand(uint32_t digits, uint32_t tlo, uint32_t thi, uint32_t& h01,
                                          uint32_t& h23) {
    const uint32_t s01 = __builtin_amdgcn_perm(digits, digits, 0x01010000u) * 2u + 0x01000100u;
    const uint32_t s23 = __builtin_amdgcn_perm(digits, digits, 0x03030202u) * 2u + 0x01000100u;
    h01 = __builtin_amdgcn_perm(thi, tlo, s01);
    h23 = __builtin_amdgcn_perm(thi, tlo, s23);
}

// Decode chunk c (16 elements) of one block (words w[0..7)) into 8 dwords of
// fp16 pairs, element order 16c .. 16c + 15.
__device__ __forceinline__ void pf_decode_chunk(const uint32_t (&w)[7], int c, uint32_t (&out)[8]) {
    const uint32_t d16 = w[6] >> 16;
    const uint32_t tlo = d16 ^ 0x8000u;  // -scale; bytes 2, 3 stay zero
    const uint32_t thi = d16;            // +scale
    const uint32_t pow3[6] = {1u, 3u, 9u, 27u, 81u, 243u};
    if (c < 5) {
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const uint32_t lo = w[i] & 0x00FF00FFu, hi = (w[i] >> 8) & 0x00FF00FFu;
            pf_expand(pf_digits(lo, hi, pow3[c]), tlo, thi, out[2 * i], out[2 * i + 1]);
        }
    } else if (c < 7) {
        const int n0 = 2 * (c - 5);
#pragma unroll
        for (int p = 0; p < 2; p++) {
#pragma unroll
            for (int i = 0; i < 2; i++) {
                const uint32_t lo = w[4 + i] & 0x00FF00FFu, hi = (w[4 + i] >> 8) & 0x00FF00FFu;
                pf_expand(pf_digits(lo, hi, pow3[n0 + p]), tlo, thi, out[4 * p + 2 * i], out[4 * p + 2 * i + 1]);
            }
        }
    } else {
#pragma unroll
        for (int i = 0; i < 2; i++) {
            const uint32_t lo = w[4 + i] & 0x00FF00FFu, hi = (w[4 + i] >> 8) & 0x00FF00FFu;
            pf_expand(pf_digits(lo, hi, 81u), tlo, thi, out[2 * i], out[2 * i + 1]);
        }
        const uint32_t q = w[6] & 0xFFFFu;
        const uint32_t lo = q & 0x00FF00FFu, hi = (q >> 8) & 0x00FF00FFu;
#pragma unroll
        for (int n = 0; n < 4; n++) {
            uint32_t h01, h23;
            pf_expand(pf_digits(lo, hi, pow3[n]), tlo, thi, h01, h23);
            out[4 + n] = h01;
        }
    }
}

// Offset (in halfs) of activation element k of token t in the fragment-tiled
// layout the GEMM reads: [t / 16][k / 16][t % 16][k % 16].
__device__ __forceinline__ size_t pf_xtile_index(int t, int k, int K) {
    return ((size_t)(t >> 4) * (size_t)(K >> 4) + (size_t)(k >> 4)) * 256 + (size_t)((t & 15) << 4) + (k & 15);
}

// ---------------------------------------------------------------------------
// Y[t][row] (+)= sum_k X[t][k] * W[row][k] for T tokens.
//
// Workgroup tile: PF_BM weight rows x 64 G tokens; 8 waves of 32 rows x 16 G
// tokens (2 x G WMMA tiles; G = 4, or 1 for short prompts). Per 128-wide K
// block the workgroup decodes its rows' weight blocks into LDS (each thread
// two chunks of one row), double buffered so one barrier per block suffices:
// block kb + 1 is decoded while block kb is multiplied. The activations bypass
// LDS: each lane holds a ring of PF_RING K-steps of its tokens in registers
// and reloads a slot as soon as it is consumed (one K-step ahead: with six
// waves per SIMD that covers the load latency, and a deeper ring took the
// kernel to 251 VGPRs for no gain); the weight fragments of the next K-step
// are read from LDS before the current step's WMMAs. The activations are
// stored fragment-tiled (see pf_xtile_index): one 16-token x 16-element WMMA
// fragment is 512 contiguous bytes, four full cache lines. Row-major tokens
// put every fragment load on 16 lines at a quarter use each.
// Measured on gfx1100 (T = 1024, 83 TOPS WMMA peak): 61-74 TOPS. On the way:
// both operands in LDS with 32 x 32 wave tiles 48-55; activations from
// global memory row-major 57-65 (as fast with the WMMAs removed: L2-bound);
// fragment-tiled 61-68; next-step weight fragment reads +2-6%. Skipping
// padded 16-token groups and 512-token tiles measured slower.
// ---------------------------------------------------------------------------
#define PF_BM 64
#define PF_RING 1
#define PF_LDS 136  // halfs per LDS row: 128 + 8 so 16 lanes reading 16 rows hit distinct banks

// One workgroup tile of up to three row segments sharing X (each segment's
// rows a whole number of PF_BM tiles), or with SWIGLU the gate rows (w0) and
// up rows (w1) of the same 32 FFN rows: the tile's rows 0..31 are gate rows,
// 32..63 the matching up rows, and the epilogue writes silu(gate) * up to y0.
template <bool SWIGLU, int G>
__device__ __forceinline__ void pf_gemm_tile(
    const uint8_t* __restrict__ w0, const uint8_t* __restrict__ w1, const uint8_t* __restrict__ w2,
    float* __restrict__ y0, float* __restrict__ y1, float* __restrict__ y2, int m0, int m1, int m2, int ldy0,
    int ldy1, int ldy2, const _Float16* __restrict__ X, int K, int T, int accumulate)
{
    __shared__ __attribute__((aligned(16))) _Float16 As[2][PF_BM * PF_LDS];
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int tok0 = blockIdx.y * (64 * G);
    const int nb = K >> 7, steps = nb * 8;

    // Segment of this tile: rows [row0, row0 + PF_BM) of (W, Y, M, ldy).
    const uint8_t* W;
    float* Y;
    int M, ldy, row0;
    {
        int tile = blockIdx.x;
        const int t0 = (m0 + PF_BM - 1) / PF_BM, t1 = (m1 + PF_BM - 1) / PF_BM;
        if (SWIGLU) { W = w0; Y = y0; M = m0; ldy = ldy0; row0 = tile * (PF_BM / 2); }
        else if (tile < t0) { W = w0; Y = y0; M = m0; ldy = ldy0; row0 = tile * PF_BM; }
        else if (tile < t0 + t1) { W = w1; Y = y1; M = m1; ldy = ldy1; row0 = (tile - t0) * PF_BM; }
        else { W = w2; Y = y2; M = m2; ldy = ldy2; row0 = (tile - t0 - t1) * PF_BM; }
    }

    // Decode role: row drow, chunks dq and dq + 4 (dq is uniform per wave).
    const int drow = tid & (PF_BM - 1), dq = tid >> 6;
    const uint8_t* wrow;
    {
        int r = drow;
        const uint8_t* wsrc = W;
        if (SWIGLU && drow >= PF_BM / 2) { r = drow - PF_BM / 2; wsrc = w1; }
        if (SWIGLU) r = min(r, PF_BM / 2 - 1);
        const int grow = row0 + r;
        wrow = wsrc + (size_t)(grow < M ? grow : 0) * (size_t)nb * 28;
    }
    // Compute role: rows wr .. wr + 31, tokens wt .. wt + 16 G - 1 of the tile.
    const int wr = (wave & 1) * 32, wt = (wave >> 1) * 16 * G;
    // Fragment g of K-step s starts at xr[g] + 256 s. X holds whole token
    // tiles, so tokens past T read padding; their results are not stored.
    const _Float16* xr[G];
#pragma unroll
    for (int g = 0; g < G; g++)
        xr[g] = X + pf_xtile_index(tok0 + wt + 16 * g + (lane & 15), 0, K);

    uint32_t wreg[7];
    auto wload = [&](int kb) {
        const uint8_t* bp = wrow + (size_t)kb * 28;
        const uint4 a = *(const uint4*)bp;  // blocks are dword aligned, which global loads accept
        const uint32_t* b = (const uint32_t*)(bp + 16);
        wreg[0] = a.x; wreg[1] = a.y; wreg[2] = a.z; wreg[3] = a.w;
        wreg[4] = b[0]; wreg[5] = b[1]; wreg[6] = b[2];
    };
    auto decode = [&](int buf) {
        uint32_t out[8];
#pragma unroll
        for (int s = 0; s < 2; s++) {
            const int c = dq + 4 * s;
            pf_decode_chunk(wreg, c, out);
            uint4* dst = (uint4*)&As[buf][drow * PF_LDS + c * 16];
            dst[0] = make_uint4(out[0], out[1], out[2], out[3]);
            dst[1] = make_uint4(out[4], out[5], out[6], out[7]);
        }
    };

    float8 acc[2][G];
#pragma unroll
    for (int f = 0; f < 2; f++)
#pragma unroll
        for (int g = 0; g < G; g++)
#pragma unroll
            for (int j = 0; j < 8; j++) acc[f][g][j] = 0.0f;

    half16 ring[PF_RING][G];
#pragma unroll
    for (int s = 0; s < PF_RING; s++)
#pragma unroll
        for (int g = 0; g < G; g++) ring[s][g] = *(const half16*)(xr[g] + s * 256);

    wload(0);
    decode(0);
    if (nb > 1) wload(1);
    __syncthreads();
    for (int kb = 0; kb < nb; kb++) {
        const int buf = kb & 1;
        if (kb + 1 < nb) {
            decode(buf ^ 1);
            if (kb + 2 < nb) wload(kb + 2);
        }
        const _Float16* arow = &As[buf][(wr + (lane & 15)) * PF_LDS];
        half16 a[2], an[2];
#pragma unroll
        for (int f = 0; f < 2; f++) a[f] = *(const half16*)(arow + 16 * f * PF_LDS);
#pragma unroll
        for (int ks = 0; ks < 8; ks++) {
            // Keeps the compiler from hoisting later K-steps' loads, which
            // pushed the kernel past 256 VGPRs into scratch.
            __builtin_amdgcn_sched_barrier(0);
            // The next K-step's weight fragments are read before this step's
            // WMMAs so the LDS latency hides behind them (same block only:
            // the other buffer is still being decoded).
            if (ks < 7) {
#pragma unroll
                for (int f = 0; f < 2; f++) an[f] = *(const half16*)(arow + 16 * f * PF_LDS + (ks + 1) * 16);
            }
#pragma unroll
            for (int f = 0; f < 2; f++)
#pragma unroll
                for (int g = 0; g < G; g++)
                    acc[f][g] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a[f], ring[ks % PF_RING][g], acc[f][g]);
            // Past the end the last K-step is reloaded: no branch around the loads.
            const int nxt = min(kb * 8 + ks + PF_RING, steps - 1);
#pragma unroll
            for (int g = 0; g < G; g++) ring[ks % PF_RING][g] = *(const half16*)(xr[g] + (size_t)nxt * 256);
            if (ks < 7) {
#pragma unroll
                for (int f = 0; f < 2; f++) a[f] = an[f];
            }
        }
        __syncthreads();
    }

    // acc[f][g][j] at lane l: row wr + 16 f + 2 j + (l >> 4), token wt + 16 g + (l & 15).
    if (SWIGLU) {
        // Up waves (wr = 32) leave their tile in LDS ([token][row], f32; the
        // weight buffers are free after the last barrier), gate waves combine.
        float* ups = (float*)&As[0][0];
        if (wr) {
#pragma unroll
            for (int f = 0; f < 2; f++)
#pragma unroll
                for (int g = 0; g < G; g++)
#pragma unroll
                    for (int j = 0; j < 8; j++)
                        ups[(wt + 16 * g + (lane & 15)) * 32 + 16 * f + 2 * j + (lane >> 4)] = acc[f][g][j];
        }
        __syncthreads();
        if (wr) return;
#pragma unroll
        for (int f = 0; f < 2; f++)
#pragma unroll
            for (int g = 0; g < G; g++) {
                const int tl = wt + 16 * g + (lane & 15);
                if (tok0 + tl >= T) continue;
                float* yr = Y + (size_t)(tok0 + tl) * (size_t)ldy;
#pragma unroll
                for (int j = 0; j < 8; j++) {
                    const int r = 16 * f + 2 * j + (lane >> 4);
                    if (row0 + r >= M) continue;
                    const float gt = acc[f][g][j], up = ups[tl * 32 + r];
                    yr[row0 + r] = gt / (1.0f + expf(-gt)) * up;
                }
            }
        return;
    }
#pragma unroll
    for (int f = 0; f < 2; f++)
#pragma unroll
        for (int g = 0; g < G; g++) {
            const int tok = tok0 + wt + 16 * g + (lane & 15);
            if (tok >= T) continue;
            float* yr = Y + (size_t)tok * (size_t)ldy;
#pragma unroll
            for (int j = 0; j < 8; j++) {
                const int row = row0 + wr + 16 * f + 2 * j + (lane >> 4);
                if (row < M) yr[row] = accumulate ? yr[row] + acc[f][g][j] : acc[f][g][j];
            }
        }
}

// Y_s[t][row] (+)= sum_k X[t][k] * W_s[row][k] for up to three segments s.
// Grid (sum of ceil(m_s / PF_BM), ceil(T / tokens per tile)): 256 tokens per
// tile, or 64 in the _t64 twins for short prompts, where a 256-token tile
// would mostly multiply padding.
#define PF_GEMM_KERNEL(name, G)                                                                           \
    extern "C" __global__ __launch_bounds__(256) void name(                                               \
        const uint8_t* __restrict__ w0, const uint8_t* __restrict__ w1, const uint8_t* __restrict__ w2,   \
        float* __restrict__ y0, float* __restrict__ y1, float* __restrict__ y2, int m0, int m1, int m2,   \
        int ldy0, int ldy1, int ldy2, const _Float16* __restrict__ X, int K, int T, int accumulate) {     \
        pf_gemm_tile<false, G>(w0, w1, w2, y0, y1, y2, m0, m1, m2, ldy0, ldy1, ldy2, X, K, T, accumulate); \
    }
PF_GEMM_KERNEL(ptq1_gemm_f16, 4)
PF_GEMM_KERNEL(ptq1_gemm_f16_t64, 1)

// h[t][row] = silu(gate[row] . X[t]) * (up[row] . X[t]): the FFN gate and up
// projections and the SwiGLU in one pass, so neither product goes to memory.
// Grid (ceil(m / 32), ceil(T / tokens per tile)).
#define PF_GEMM_SWIGLU_KERNEL(name, G)                                                                    \
    extern "C" __global__ __launch_bounds__(256) void name(                                               \
        const uint8_t* __restrict__ wg, const uint8_t* __restrict__ wu, float* __restrict__ h, int m,     \
        int ldh, const _Float16* __restrict__ X, int K, int T) {                                          \
        pf_gemm_tile<true, G>(wg, wu, nullptr, h, nullptr, nullptr, m, 0, 0, ldh, 0, 0, X, K, T, 0);       \
    }
PF_GEMM_SWIGLU_KERNEL(ptq1_gemm_swiglu_f16, 4)
PF_GEMM_SWIGLU_KERNEL(ptq1_gemm_swiglu_f16_t64, 1)
