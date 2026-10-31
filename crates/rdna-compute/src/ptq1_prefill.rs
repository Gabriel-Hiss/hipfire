// SPDX-License-Identifier: Apache-2.0
// hipfire — see LICENSE and NOTICE in the project root.

//! PTQ1_0 prefill: many tokens per pass over the weights.
//!
//! [`Gpu::ptq1_gemm`] decodes the GGUF blocks to fp16 `t·d` in LDS (exact:
//! `t ∈ {-1, 0, 1}`, `d` the block's fp16 scale) and multiplies them against
//! fp16 activations with WMMA, accumulating in f32. The activations are the
//! same Hadamard-rotated vectors the decode path quantizes to q8, kept in
//! fp16 instead.

use crate::dispatch::{Gpu, GpuTensor};
use crate::kernels;
use crate::ptq1::{null, Karg, Ptq1Prep, Ptq1Seg, PTQ1_BLOCK_BYTES};
use hip_bridge::HipResult;

const MODULE: &str = "ptq1_prefill";
/// Weight rows × tokens of one GEMM workgroup (`PF_BM` and `64 G` in the
/// kernel).
const GEMM_BM: usize = 64;
const GEMM_BN: usize = 256;
/// Token count up to which the GEMMs use 64-token tiles (`_t64` kernels): a
/// 256-token tile would mostly multiply padding.
const SHORT_TOKENS: usize = 64;

/// GEMM kernel name suffix and token tile for `tokens` tokens.
fn gemm_tile(tokens: usize) -> (&'static str, usize) {
    if tokens <= SHORT_TOKENS {
        ("_t64", SHORT_TOKENS)
    } else {
        ("", GEMM_BN)
    }
}

/// Token granularity of the prefill activation buffers: the GEMM reads whole
/// tiles of this many tokens.
pub const PREFILL_TOKEN_TILE: usize = GEMM_BN;

impl Gpu {
    fn ptq1_prefill_launch(
        &mut self,
        func: &str,
        grid: [u32; 3],
        block: [u32; 3],
        args: &[Karg],
    ) -> HipResult<()> {
        self.ptq1_launch_in(MODULE, kernels::PTQ1_PREFILL_SRC, func, grid, block, args)
    }

    /// `y_s[t][row] = Σ_k x[t][k] · W_s[row][k]` (`+=` with `accumulate`)
    /// for up to three PTQ1_0 matrices `W_s` of `k` columns that share the
    /// fp16 activation `x`, for its `t < tokens` tokens. `x` is stored
    /// fragment-tiled as [`Gpu::ptq1_prep_f16`] writes it and holds whole
    /// tiles of [`PREFILL_TOKEN_TILE`] tokens; each `y_s` is f32
    /// `[tokens][rows_s]`. Every segment's rows must be a multiple of 64.
    pub fn ptq1_gemm(
        &mut self,
        segs: &[Ptq1Seg],
        x: &GpuTensor,
        k: usize,
        tokens: usize,
        accumulate: bool,
    ) -> HipResult<()> {
        assert!((1..=3).contains(&segs.len()), "ptq1_gemm: 1 to 3 segments");
        assert_eq!(k % 128, 0);
        let (suffix, bn) = gemm_tile(tokens);
        assert!(
            x.buf.size() >= tokens.next_multiple_of(bn) * k * 2,
            "ptq1_gemm: activation smaller than whole token tiles x K"
        );
        let mut w = [null(); 3];
        let mut y = [null(); 3];
        let mut m = [0i32; 3];
        let mut tiles = 0;
        for (i, s) in segs.iter().enumerate() {
            assert_eq!(
                s.rows % GEMM_BM,
                0,
                "ptq1_gemm: segment rows not a multiple of {GEMM_BM}"
            );
            assert_eq!(
                s.w.buf.size(),
                s.rows * (k / 128) * PTQ1_BLOCK_BYTES,
                "ptq1_gemm: weight bytes do not match rows x K"
            );
            assert!(s.y.buf.size() >= tokens * s.rows * 4);
            w[i] = s.w.buf.as_ptr();
            y[i] = s.y.buf.as_ptr();
            m[i] = s.rows as i32;
            tiles += s.rows / GEMM_BM;
        }
        let args = [
            Karg::P(w[0]),
            Karg::P(w[1]),
            Karg::P(w[2]),
            Karg::P(y[0]),
            Karg::P(y[1]),
            Karg::P(y[2]),
            Karg::I(m[0]),
            Karg::I(m[1]),
            Karg::I(m[2]),
            Karg::I(m[0]),
            Karg::I(m[1]),
            Karg::I(m[2]),
            Karg::P(x.buf.as_ptr()),
            Karg::I(k as i32),
            Karg::I(tokens as i32),
            Karg::I(accumulate as i32),
        ];
        self.ptq1_prefill_launch(
            &format!("ptq1_gemm_f16{suffix}"),
            [tiles as u32, tokens.div_ceil(bn) as u32, 1],
            [256, 1, 1],
            &args,
        )
    }

    /// `h[t][row] = silu(gate[row] · x[t]) · (up[row] · x[t])` for the `m`
    /// FFN rows: the gate and up projections and the SwiGLU in one pass, so
    /// neither product reaches memory. `x` as in [`Gpu::ptq1_gemm`]; `h` is f32
    /// `[tokens][m]`, `m` a multiple of 32.
    pub fn ptq1_gemm_swiglu(
        &mut self,
        gate: &GpuTensor,
        up: &GpuTensor,
        m: usize,
        x: &GpuTensor,
        k: usize,
        tokens: usize,
        h: &GpuTensor,
    ) -> HipResult<()> {
        assert_eq!(k % 128, 0);
        assert_eq!(m % (GEMM_BM / 2), 0);
        let bytes = m * (k / 128) * PTQ1_BLOCK_BYTES;
        assert!(gate.buf.size() == bytes && up.buf.size() == bytes);
        let (suffix, bn) = gemm_tile(tokens);
        assert!(x.buf.size() >= tokens.next_multiple_of(bn) * k * 2);
        assert!(h.buf.size() >= tokens * m * 4);
        let args = [
            Karg::P(gate.buf.as_ptr()),
            Karg::P(up.buf.as_ptr()),
            Karg::P(h.buf.as_ptr()),
            Karg::I(m as i32),
            Karg::I(m as i32),
            Karg::P(x.buf.as_ptr()),
            Karg::I(k as i32),
            Karg::I(tokens as i32),
        ];
        self.ptq1_prefill_launch(
            &format!("ptq1_gemm_swiglu_f16{suffix}"),
            [(m / (GEMM_BM / 2)) as u32, tokens.div_ceil(bn) as u32, 1],
            [256, 1, 1],
            &args,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dispatch::DType;
    use crate::ptq1::testutil::{llama_trits, random_blocks, Rng};

    fn try_gpu() -> Option<crate::gpu_test::TestGpu> {
        crate::gpu_test::init().ok()
    }

    fn upload_f16(gpu: &mut Gpu, v: &[half::f16]) -> GpuTensor {
        let bytes: Vec<u8> = v.iter().flat_map(|h| h.to_le_bytes()).collect();
        let mut t = gpu.upload_raw(&bytes, &[v.len()]).unwrap();
        t.dtype = DType::F16;
        t
    }

    /// `[tokens][k]` row-major into the GEMM's fragment-tiled layout, padded
    /// to whole token tiles with zeros.
    fn tile_activation(x: &[half::f16], tokens: usize, k: usize) -> Vec<half::f16> {
        let mut out = vec![half::f16::ZERO; tokens.next_multiple_of(PREFILL_TOKEN_TILE) * k];
        for t in 0..tokens {
            for e in 0..k {
                out[((t / 16) * (k / 16) + e / 16) * 256 + (t % 16) * 16 + e % 16] = x[t * k + e];
            }
        }
        out
    }

    /// f64 `W · x[t]` of every row of `w` (`rows × k` PTQ1_0 bytes), with
    /// llama.cpp's dequantization, and the sum of the terms' magnitudes.
    fn reference(
        w: &[u8],
        rows: usize,
        k: usize,
        x: &[half::f16],
        tokens: usize,
    ) -> Vec<(f64, f64)> {
        let nb = k / 128;
        let mut out = vec![(0f64, 0f64); tokens * rows];
        for r in 0..rows {
            let mut wv = vec![0f64; k];
            for b in 0..nb {
                let blk = &w[(r * nb + b) * PTQ1_BLOCK_BYTES..(r * nb + b + 1) * PTQ1_BLOCK_BYTES];
                let t = llama_trits(blk);
                let dw = half::f16::from_le_bytes([blk[26], blk[27]]).to_f64();
                for e in 0..128 {
                    wv[b * 128 + e] = t[e] as f64 * dw;
                }
            }
            for tok in 0..tokens {
                let (mut s, mut mag) = (0f64, 0f64);
                for e in 0..k {
                    let p = wv[e] * x[tok * k + e].to_f64();
                    s += p;
                    mag += p.abs();
                }
                out[tok * rows + r] = (s, mag);
            }
        }
        out
    }

    /// Every output of a two-segment GEMM, for K = 5120 and 17408 and token
    /// counts that leave a partial token tile (of both tile widths), with and
    /// without accumulation,
    /// equals the f64 dot product of llama.cpp's dequantized weights with the
    /// fp16 activations, up to f32 summation order.
    #[test]
    fn gemm_matches_llama_cpp_decode() {
        let Some(mut gpu) = try_gpu() else {
            eprintln!("skip: no GPU");
            return;
        };
        let mut rng = Rng(0x2545_F491_4F6C_DD1D);
        for (k, tokens) in [(5120usize, 200usize), (17408, 200), (5120, 40)] {
            let rows = [128usize, 64];
            let w: Vec<Vec<u8>> = rows
                .iter()
                .map(|&m| random_blocks(&mut rng, m, k))
                .collect();
            let x: Vec<half::f16> = (0..tokens * k)
                .map(|_| half::f16::from_f64(rng.unit() * 2.0))
                .collect();
            let xt = upload_f16(&mut gpu, &tile_activation(&x, tokens, k));
            let wt: Vec<GpuTensor> = w
                .iter()
                .map(|b| gpu.upload_raw(b, &[b.len()]).unwrap())
                .collect();
            let init: Vec<Vec<f32>> = rows
                .iter()
                .map(|&m| (0..tokens * m).map(|i| (i % 7) as f32 * 0.25).collect())
                .collect();
            let want: Vec<_> = rows
                .iter()
                .zip(&w)
                .map(|(&m, b)| reference(b, m, k, &x, tokens))
                .collect();
            for accumulate in [false, true] {
                let y: Vec<GpuTensor> = init
                    .iter()
                    .map(|v| gpu.upload_f32(v, &[v.len()]).unwrap())
                    .collect();
                let segs: Vec<Ptq1Seg> = (0..2)
                    .map(|i| Ptq1Seg {
                        w: &wt[i],
                        y: &y[i],
                        rows: rows[i],
                    })
                    .collect();
                gpu.ptq1_gemm(&segs, &xt, k, tokens, accumulate).unwrap();
                for i in 0..2 {
                    let got = gpu.download_f32(&y[i]).unwrap();
                    for (j, &(s, mag)) in want[i].iter().enumerate() {
                        let w = s + if accumulate { init[i][j] as f64 } else { 0.0 };
                        let g = got[j] as f64;
                        assert!(
                            (g - w).abs() <= 1e-5 * (1.0 + mag),
                            "K {k} acc {accumulate} segment {i} token {} row {}: gpu {g} want {w}",
                            j / rows[i],
                            j % rows[i]
                        );
                    }
                }
                for t in y {
                    gpu.free_tensor(t).unwrap();
                }
            }
        }
    }

    /// The fused gate/up GEMM equals silu(gate · x) · (up · x) with both
    /// products from the f64 reference.
    #[test]
    fn gemm_swiglu_matches_reference() {
        let Some(mut gpu) = try_gpu() else {
            eprintln!("skip: no GPU");
            return;
        };
        let mut rng = Rng(0x0BAD_C0FF_EE15_F00D);
        for (m, k, tokens) in [(96usize, 5120usize, 300usize), (64, 5120, 24)] {
            let wg = random_blocks(&mut rng, m, k);
            let wu = random_blocks(&mut rng, m, k);
            let x: Vec<half::f16> = (0..tokens * k)
                .map(|_| half::f16::from_f64(rng.unit() * 2.0))
                .collect();
            let xt = upload_f16(&mut gpu, &tile_activation(&x, tokens, k));
            let gt = gpu.upload_raw(&wg, &[wg.len()]).unwrap();
            let ut = gpu.upload_raw(&wu, &[wu.len()]).unwrap();
            let h = gpu.zeros(&[tokens * m], DType::F32).unwrap();
            gpu.ptq1_gemm_swiglu(&gt, &ut, m, &xt, k, tokens, &h)
                .unwrap();
            let got = gpu.download_f32(&h).unwrap();
            let g_ref = reference(&wg, m, k, &x, tokens);
            let u_ref = reference(&wu, m, k, &x, tokens);
            for (j, (&(g, gm), &(u, um))) in g_ref.iter().zip(&u_ref).enumerate() {
                let want = g / (1.0 + (-g).exp()) * u;
                // f32 error of each product, carried through silu(g) * u.
                let tol = 1e-5 * ((1.0 + gm) * u.abs() + (1.0 + um) * g.abs()) + 1e-6;
                assert!(
                    (got[j] as f64 - want).abs() <= tol,
                    "token {} row {}: gpu {} want {want}",
                    j / m,
                    j % m,
                    got[j]
                );
            }
        }
    }
}
