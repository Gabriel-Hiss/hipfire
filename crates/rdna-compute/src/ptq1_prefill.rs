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
        self.ptq1_launch_in(
            MODULE,
            kernels::PTQ1_PREFILL_SRC,
            func,
            grid,
            block,
            0,
            args,
        )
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

    /// Rows `tokens[t]` (i32, `t < n_tokens`) of a Hadamard-latent PTQ1_0
    /// table into `out[t]` (`[n_tokens][k]` f32), as [`Gpu::ptq1_embed`] does
    /// for one token.
    pub fn ptq1_embed_batch(
        &mut self,
        table: &GpuTensor,
        tokens: &GpuTensor,
        signs: &GpuTensor,
        out: &GpuTensor,
        k: usize,
        n_tokens: usize,
    ) -> HipResult<()> {
        assert_eq!(k % 1024, 0);
        assert!(out.numel() >= n_tokens * k && tokens.buf.size() >= n_tokens * 4);
        let args = [
            Karg::P(table.buf.as_ptr()),
            Karg::P(tokens.buf.as_ptr()),
            Karg::P(signs.buf.as_ptr()),
            Karg::P(out.buf.as_ptr()),
            Karg::I(k as i32),
        ];
        self.ptq1_prefill_launch(
            "ptq1_embed_batch",
            [(k / 1024) as u32, n_tokens as u32, 1],
            [256, 1, 1],
            &args,
        )
    }

    /// Prefill activation of `n_tokens` rows of `x` (`[n_tokens][k]`): `op`
    /// (`None`: `x` itself), the signs, the normalized Hadamard transform per 1024 block, then fp16
    /// into `out` in the fragment-tiled layout [`Gpu::ptq1_gemm`] reads
    /// (`[t / 16][k / 16][t % 16][k % 16]`; `out` must hold whole tiles of
    /// [`PREFILL_TOKEN_TILE`] tokens). `vout` receives `op`'s result before
    /// the signs. The operands of `op` share `x`'s row layout.
    #[allow(clippy::too_many_arguments)]
    pub fn ptq1_prep_f16(
        &mut self,
        x: &GpuTensor,
        op: Option<Ptq1Prep>,
        signs: &GpuTensor,
        vout: Option<&GpuTensor>,
        out: &GpuTensor,
        k: usize,
        n_tokens: usize,
        eps: f32,
    ) -> HipResult<()> {
        assert_eq!(k % 1024, 0);
        assert!(x.numel() >= n_tokens * k);
        assert!(out.buf.size() >= n_tokens.next_multiple_of(GEMM_BN) * k * 2);
        let (mode, x2, nw) = op.map_or((0, null(), null()), |op| op.kernel_args());
        let args = [
            Karg::P(x.buf.as_ptr()),
            Karg::P(x2),
            Karg::P(nw),
            Karg::P(signs.buf.as_ptr()),
            Karg::P(vout.map_or(null(), |v| v.buf.as_ptr())),
            Karg::P(out.buf.as_ptr()),
            Karg::I(k as i32),
            Karg::F(eps),
            Karg::I(mode),
        ];
        self.ptq1_prefill_launch(
            "ptq1_prep_f16",
            [(k / 1024) as u32, n_tokens as u32, 1],
            [256, 1, 1],
            &args,
        )
    }

    /// `y[t][r] = w[r] · x[t]` for bf16 rows `w` (`[rows][k]`) and f32
    /// activations `x` (`[n_tokens][k]`); `y` has row stride `ldy`. With
    /// `gdn_gates = Some((dt_bias, ssm_a, n_v))` the rows are the delta-net
    /// `[alpha | beta]` projection and leave as the gates the recurrence uses:
    /// `a = exp(softplus(alpha + dt_bias) · ssm_a)` and `sigmoid(beta)`.
    #[allow(clippy::too_many_arguments)]
    pub fn ptq1_bf16_rows_batch(
        &mut self,
        w: &GpuTensor,
        x: &GpuTensor,
        y: &GpuTensor,
        rows: usize,
        k: usize,
        n_tokens: usize,
        ldy: usize,
        gdn_gates: Option<(&GpuTensor, &GpuTensor, usize)>,
    ) -> HipResult<()> {
        assert_eq!(k % 256, 0);
        assert!(w.buf.size() >= rows * k * 2 && x.numel() >= n_tokens * k);
        let (dt, sa, n_v) = match gdn_gates {
            Some((dt, sa, n_v)) => {
                assert_eq!(rows, 2 * n_v);
                (dt.buf.as_ptr(), sa.buf.as_ptr(), n_v)
            }
            None => (null(), null(), 0),
        };
        let args = [
            Karg::P(w.buf.as_ptr()),
            Karg::P(x.buf.as_ptr()),
            Karg::P(y.buf.as_ptr()),
            Karg::I(rows as i32),
            Karg::I(k as i32),
            Karg::I(n_tokens as i32),
            Karg::I(ldy as i32),
            Karg::P(dt),
            Karg::P(sa),
            Karg::I(n_v as i32),
        ];
        self.ptq1_prefill_launch(
            "ptq1_bf16_rows_batch",
            [rows.div_ceil(32) as u32, n_tokens.div_ceil(16) as u32, 1],
            [256, 1, 1],
            &args,
        )
    }

    /// Delta-net conv4 + silu over `n_tokens` rows of `qkv`
    /// (`[n_tokens][channels]`) into `out`, carrying the conv ring.
    pub fn bonsai_gdn_conv_batch(
        &mut self,
        qkv: &GpuTensor,
        conv_w: &GpuTensor,
        conv_state: &GpuTensor,
        out: &GpuTensor,
        channels: usize,
        n_tokens: usize,
    ) -> HipResult<()> {
        assert!(qkv.numel() >= n_tokens * channels && out.numel() >= n_tokens * channels);
        let args = [
            Karg::P(qkv.buf.as_ptr()),
            Karg::P(conv_w.buf.as_ptr()),
            Karg::P(conv_state.buf.as_ptr()),
            Karg::P(out.buf.as_ptr()),
            Karg::I(channels as i32),
            Karg::I(n_tokens as i32),
        ];
        self.ptq1_prefill_launch(
            "bonsai_gdn_conv_batch",
            [
                channels.div_ceil(256) as u32,
                n_tokens.div_ceil(16) as u32,
                1,
            ],
            [256, 1, 1],
            &args,
        )
    }

    /// L2-normalized delta-net q (also `* 1/sqrt(128)`) and k heads of every
    /// token, from the conv output (`[n_tokens][channels]`, q heads then k
    /// heads first) into `q` and `k` (`[n_tokens][n_k][128]`), and
    /// `kq[t][j] = q_j · k_j` of the normalized heads.
    #[allow(clippy::too_many_arguments)]
    pub fn bonsai_gdn_qknorm_batch(
        &mut self,
        conv: &GpuTensor,
        q: &GpuTensor,
        k: &GpuTensor,
        kq: &GpuTensor,
        n_k: usize,
        channels: usize,
        n_tokens: usize,
        eps: f32,
    ) -> HipResult<()> {
        assert!(q.numel() >= n_tokens * n_k * 128 && k.numel() >= n_tokens * n_k * 128);
        assert!(kq.numel() >= n_tokens * n_k);
        let args = [
            Karg::P(conv.buf.as_ptr()),
            Karg::P(q.buf.as_ptr()),
            Karg::P(k.buf.as_ptr()),
            Karg::P(kq.buf.as_ptr()),
            Karg::I(n_k as i32),
            Karg::I(channels as i32),
            Karg::F(eps),
        ];
        self.ptq1_prefill_launch(
            "bonsai_gdn_qknorm_batch",
            [n_k.div_ceil(8) as u32, n_tokens as u32, 1],
            [256, 1, 1],
            &args,
        )
    }

    /// Delta-net recurrence over `n_tokens` tokens in order, the state staying
    /// on chip: `out[t]` (`[n_tokens][n_v][128]`) per token, `state` updated.
    /// Value rows come from `conv` (row stride `channels`) at channel `vbase`;
    /// `gates` holds `[a | beta]` per token with row stride `ldg`, as
    /// [`Gpu::ptq1_bf16_rows_batch`] leaves them with `gdn_gates`; `kq` is
    /// [`Gpu::bonsai_gdn_qknorm_batch`]'s.
    #[allow(clippy::too_many_arguments)]
    pub fn bonsai_gdn_scan_batch(
        &mut self,
        q: &GpuTensor,
        k: &GpuTensor,
        conv: &GpuTensor,
        channels: usize,
        vbase: usize,
        gates: &GpuTensor,
        ldg: usize,
        kq: &GpuTensor,
        state: &GpuTensor,
        out: &GpuTensor,
        n_v: usize,
        n_k: usize,
        n_tokens: usize,
    ) -> HipResult<()> {
        assert_eq!(n_v % n_k, 0);
        assert!(out.numel() >= n_tokens * n_v * 128 && state.numel() >= n_v * 128 * 128);
        let args = [
            Karg::P(q.buf.as_ptr()),
            Karg::P(k.buf.as_ptr()),
            Karg::P(conv.buf.as_ptr()),
            Karg::I(channels as i32),
            Karg::I(vbase as i32),
            Karg::P(gates.buf.as_ptr()),
            Karg::I(ldg as i32),
            Karg::P(kq.buf.as_ptr()),
            Karg::P(state.buf.as_ptr()),
            Karg::P(out.buf.as_ptr()),
            Karg::I(n_v as i32),
            Karg::I((n_v / n_k) as i32),
            Karg::I(n_tokens as i32),
        ];
        // One workgroup per 32 state rows (four lanes per row): four per value head.
        self.ptq1_prefill_launch(
            "bonsai_gdn_scan_batch",
            [(n_v * 4) as u32, 1, 1],
            [128, 1, 1],
            &args,
        )
    }

    /// [`Gpu::bonsai_attn_qk`] for `n_tokens` tokens at positions `pos0 ..`,
    /// with the Q heads written to `q16` (`[n_tokens][n_heads][256]`) in f16
    /// and pre-scaled by `log2(e) / sqrt(256)`: [`Gpu::bonsai_fa_prefill`]'s
    /// input.
    #[allow(clippy::too_many_arguments)]
    pub fn bonsai_attn_qk_batch(
        &mut self,
        qfull: &GpuTensor,
        q16: &GpuTensor,
        gate: &GpuTensor,
        k: &GpuTensor,
        q_norm: &GpuTensor,
        k_norm: &GpuTensor,
        pos0: usize,
        n_heads: usize,
        n_kv_heads: usize,
        n_rot: usize,
        theta_base: f32,
        eps: f32,
        n_tokens: usize,
    ) -> HipResult<()> {
        assert!(
            n_rot == 64 || n_rot == 0,
            "bonsai_attn_qk_batch: n_rot {n_rot}"
        );
        assert!(
            qfull.numel() >= n_tokens * n_heads * 512 && k.numel() >= n_tokens * n_kv_heads * 256
        );
        assert!(q16.buf.size() >= n_tokens * n_heads * 256 * 2);
        let args = [
            Karg::P(qfull.buf.as_ptr()),
            Karg::P(q16.buf.as_ptr()),
            Karg::P(gate.buf.as_ptr()),
            Karg::P(k.buf.as_ptr()),
            Karg::P(q_norm.buf.as_ptr()),
            Karg::P(k_norm.buf.as_ptr()),
            Karg::I(pos0 as i32),
            Karg::I(n_heads as i32),
            Karg::I(n_kv_heads as i32),
            Karg::I(n_rot as i32),
            Karg::F(theta_base),
            Karg::F(eps),
            Karg::F(std::f32::consts::LOG2_E / 16.0),
        ];
        self.ptq1_prefill_launch(
            "bonsai_attn_qk_batch",
            [(n_heads + n_kv_heads) as u32, n_tokens as u32, 1],
            [32, 1, 1],
            &args,
        )
    }

    /// Causal attention of `n_tokens` queries at positions `pos0 ..` over the
    /// q8_0 cache rows `0 .. pos0 + n_tokens` (Bonsai geometry: 24 query
    /// heads, 4 KV heads, head dim 256). `q16` is [`Gpu::bonsai_attn_qk_batch`]'s
    /// f16 output; `out` is f32 `[n_tokens][24][256]`. The key range is split
    /// across workgroups and merged through `part` (f32, at least
    /// [`bonsai_fa_part_len`]`(n_tokens, 1)` elements; more allows more splits).
    #[allow(clippy::too_many_arguments)]
    pub fn bonsai_fa_prefill(
        &mut self,
        q16: &GpuTensor,
        k_cache: &GpuTensor,
        v_cache: &GpuTensor,
        out: &GpuTensor,
        part: &GpuTensor,
        pos0: usize,
        n_tokens: usize,
    ) -> HipResult<()> {
        const KT: usize = 32;
        const KROW: usize = 528;
        let lds = KT * KROW + 256 * (KT * 2 + 16);
        let row = 4 * 8 * 34;
        assert!(q16.buf.size() >= n_tokens * 24 * 256 * 2 && out.numel() >= n_tokens * 24 * 256);
        assert!(
            k_cache.buf.size() >= (pos0 + n_tokens) * row
                && v_cache.buf.size() >= (pos0 + n_tokens) * row
        );
        let blocks = n_tokens.div_ceil(16);
        let tiles = (pos0 + n_tokens).div_ceil(KT);
        let splits = BFA_TARGET_WGS
            .div_ceil(blocks * 4)
            .min(tiles / BFA_MIN_SPLIT_TILES)
            .min(part.numel() / bonsai_fa_part_len(n_tokens, 1))
            .max(1);
        let args = [
            Karg::P(q16.buf.as_ptr()),
            Karg::P(k_cache.buf.as_ptr()),
            Karg::P(v_cache.buf.as_ptr()),
            Karg::P(out.buf.as_ptr()),
            Karg::P(part.buf.as_ptr()),
            Karg::I(pos0 as i32),
            Karg::I(n_tokens as i32),
        ];
        self.bind_thread()?;
        self.ptq1_launch_in(
            MODULE,
            kernels::PTQ1_PREFILL_SRC,
            "bonsai_fa_prefill_kt32",
            [blocks as u32, 4, splits as u32],
            [256, 1, 1],
            lds as u32,
            &args,
        )?;
        if splits > 1 {
            let args = [
                Karg::P(part.buf.as_ptr()),
                Karg::P(out.buf.as_ptr()),
                Karg::I(n_tokens as i32),
                Karg::I(splits as i32),
            ];
            self.ptq1_prefill_launch(
                "bonsai_fa_merge",
                [(n_tokens * 24) as u32, 1, 1],
                [256, 1, 1],
                &args,
            )?;
        }
        Ok(())
    }
}

/// Workgroups [`Gpu::bonsai_fa_prefill`] aims for: the key splits multiply the
/// `ceil(n_tokens / 16) * 4` base grid up to it (about 120 are resident at once
/// on a 40-WGP gfx1100). Measured at 1024 queries, 131K context: 1 split 44.7
/// TOPS, 2 splits 47.6, 4 splits 45.6.
const BFA_TARGET_WGS: usize = 512;
/// Fewest 32-key tiles one split scans.
const BFA_MIN_SPLIT_TILES: usize = 8;

/// f32 elements of the [`Gpu::bonsai_fa_prefill`] partials for `n_tokens`
/// queries and `splits` key splits.
pub fn bonsai_fa_part_len(n_tokens: usize, splits: usize) -> usize {
    splits * n_tokens * 24 * 258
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

    /// The batched delta-net recurrence over a token count that is not a
    /// multiple of its staging block, with two value heads per key head,
    /// equals an f64 run of the same recurrence, token by token: every output
    /// and the final state.
    #[test]
    fn gdn_scan_matches_f64_reference() {
        let Some(mut gpu) = try_gpu() else {
            eprintln!("skip: no GPU");
            return;
        };
        let mut rng = Rng(0x5DEE_CE66_D1CE_4E5B);
        let (n_k, n_v, t) = (2usize, 4usize, 37usize);
        let rep = n_v / n_k;
        let vbase = 2 * n_k * 128;
        // Spare columns: the conv row stride is not the value width.
        let channels = vbase + n_v * 128 + 32;
        let unit = |rng: &mut Rng, n: usize| -> Vec<f64> {
            let v: Vec<f64> = (0..n).map(|_| rng.unit()).collect();
            let s = v.iter().map(|x| x * x).sum::<f64>().sqrt();
            v.into_iter().map(|x| x / s).collect()
        };
        let mut q = vec![0f64; t * n_k * 128];
        let mut k = vec![0f64; t * n_k * 128];
        let mut kq = vec![0f64; t * n_k];
        for i in 0..t * n_k {
            let (qh, kh) = (unit(&mut rng, 128), unit(&mut rng, 128));
            kq[i] = qh.iter().zip(&kh).map(|(a, b)| a * b).sum();
            q[i * 128..(i + 1) * 128].copy_from_slice(&qh);
            k[i * 128..(i + 1) * 128].copy_from_slice(&kh);
        }
        let conv: Vec<f64> = (0..t * channels).map(|_| rng.unit()).collect();
        // [a | beta] per token: a in (0.5, 1), beta in (0, 1).
        let gates: Vec<f64> = (0..t * 2 * n_v)
            .map(|i| {
                if i % (2 * n_v) < n_v {
                    0.75 + 0.25 * rng.unit()
                } else {
                    0.5 + 0.5 * rng.unit()
                }
            })
            .collect();
        let s0: Vec<f64> = (0..n_v * 128 * 128).map(|_| 0.1 * rng.unit()).collect();

        // The kernel sees f32: the reference runs on the same rounded inputs.
        let r32 = |v: &[f64]| v.iter().map(|&x| x as f32).collect::<Vec<f32>>();
        let up = |gpu: &mut Gpu, v: &[f64]| {
            let h = r32(v);
            gpu.upload_f32(&h, &[h.len()]).unwrap()
        };
        let qt = up(&mut gpu, &q);
        let kt = up(&mut gpu, &k);
        let kqt = up(&mut gpu, &kq);
        let ct = up(&mut gpu, &conv);
        let gt = up(&mut gpu, &gates);
        let st = up(&mut gpu, &s0);
        let out = gpu.zeros(&[t * n_v * 128], DType::F32).unwrap();
        gpu.bonsai_gdn_scan_batch(
            &qt,
            &kt,
            &ct,
            channels,
            vbase,
            &gt,
            2 * n_v,
            &kqt,
            &st,
            &out,
            n_v,
            n_k,
            t,
        )
        .unwrap();
        let got = gpu.download_f32(&out).unwrap();
        let got_s = gpu.download_f32(&st).unwrap();

        let r = |v: &[f64]| r32(v).into_iter().map(f64::from).collect::<Vec<f64>>();
        let (q, k, kq, conv, gates) = (r(&q), r(&k), r(&kq), r(&conv), r(&gates));
        let mut s = r(&s0);
        for tok in 0..t {
            for h in 0..n_v {
                let kh = h / rep;
                let kv = &k[(tok * n_k + kh) * 128..][..128];
                let qv = &q[(tok * n_k + kh) * 128..][..128];
                let a = gates[tok * 2 * n_v + h];
                let beta = gates[tok * 2 * n_v + n_v + h];
                for row in 0..128 {
                    let sr = &mut s[(h * 128 + row) * 128..][..128];
                    let sk: f64 = sr.iter().zip(kv).map(|(x, y)| x * y).sum();
                    let sq: f64 = sr.iter().zip(qv).map(|(x, y)| x * y).sum();
                    let delta = (conv[tok * channels + vbase + h * 128 + row] - a * sk) * beta;
                    let want = a * sq + delta * kq[tok * n_k + kh];
                    let g = got[(tok * n_v + h) * 128 + row] as f64;
                    assert!(
                        (g - want).abs() <= 1e-4 * (1.0 + want.abs()),
                        "token {tok} head {h} row {row}: gpu {g} want {want}"
                    );
                    for (c, x) in sr.iter_mut().enumerate() {
                        *x = a * *x + kv[c] * delta;
                    }
                }
            }
        }
        for (i, (&g, &w)) in got_s.iter().zip(&s).enumerate() {
            assert!(
                (g as f64 - w).abs() <= 1e-4 * (1.0 + w.abs()),
                "state {i}: gpu {g} want {w}"
            );
        }
    }

    /// q8_0 Bonsai cache rows (4 KV heads x 8 blocks of 34 bytes) for `n`
    /// positions: random codes, f16 scales in [0.005, 0.05).
    fn random_q8_cache(rng: &mut Rng, n: usize) -> Vec<u8> {
        let mut c = vec![0u8; n * 4 * 8 * 34];
        for blk in c.chunks_mut(34) {
            let d = half::f16::from_f64(0.005 + 0.0225 * (rng.unit() + 1.0));
            blk[..2].copy_from_slice(&d.to_le_bytes());
            for b in &mut blk[2..] {
                *b = rng.below(256) as u8;
            }
        }
        c
    }

    /// The f16 value the kernel dequantizes: round(scale * code) once.
    fn q8_value(cache: &[u8], pos: usize, kvh: usize, d: usize) -> f64 {
        let blk = &cache[(pos * 32 + kvh * 8 + d / 32) * 34..][..34];
        let scale = half::f16::from_le_bytes([blk[0], blk[1]]).to_f64();
        half::f16::from_f64(scale * blk[2 + d % 32] as i8 as f64).to_f64()
    }

    /// Prefill attention equals an f64 causal softmax over the same f16 Q and
    /// dequantized cache, for chunks at the start and deep in the cache with
    /// one, two and four key splits, a query count that leaves a partial
    /// 16-row block, and score scales large enough that the running max moves
    /// past the lazy-rescale threshold. Only P is rounded to f16 on the GPU.
    #[test]
    fn fa_prefill_matches_f64_reference() {
        let Some(mut gpu) = try_gpu() else {
            eprintln!("skip: no GPU");
            return;
        };
        let mut rng = Rng(0xA076_1D64_78BD_642F);
        for (pos0, t, qscale) in [(0usize, 37usize, 0.5), (600, 37, 4.0), (1000, 70, 1.0)] {
            let n = pos0 + t;
            let kc = random_q8_cache(&mut rng, n);
            let vc = random_q8_cache(&mut rng, n);
            let q: Vec<half::f16> = (0..t * 24 * 256)
                .map(|_| half::f16::from_f64(rng.unit() * qscale))
                .collect();
            let kt = gpu.upload_raw(&kc, &[kc.len()]).unwrap();
            let vt = gpu.upload_raw(&vc, &[vc.len()]).unwrap();
            let qt = upload_f16(&mut gpu, &q);
            let out = gpu.zeros(&[t * 24 * 256], DType::F32).unwrap();
            let part = gpu.zeros(&[bonsai_fa_part_len(t, 8)], DType::F32).unwrap();
            gpu.bonsai_fa_prefill(&qt, &kt, &vt, &out, &part, pos0, t)
                .unwrap();
            let got = gpu.download_f32(&out).unwrap();
            let kv = |c: &[u8]| -> Vec<f64> {
                (0..n * 4 * 256)
                    .map(|i| q8_value(c, i / 1024, (i / 256) % 4, i % 256))
                    .collect()
            };
            let (kf, vf) = (kv(&kc), kv(&vc));
            for r in 0..t {
                let p = pos0 + r;
                for h in 0..24 {
                    let kvh = h / 6;
                    let qr = &q[(r * 24 + h) * 256..][..256];
                    let s: Vec<f64> = (0..=p)
                        .map(|j| {
                            let kr = &kf[(j * 4 + kvh) * 256..][..256];
                            qr.iter().zip(kr).map(|(a, b)| a.to_f64() * b).sum()
                        })
                        .collect();
                    let m = s.iter().cloned().fold(f64::MIN, f64::max);
                    let w: Vec<f64> = s.iter().map(|x| (x - m).exp2()).collect();
                    let den: f64 = w.iter().sum();
                    let mut vmax = 0f64;
                    for j in 0..=p {
                        for d in 0..256 {
                            vmax = vmax.max(vf[(j * 4 + kvh) * 256 + d].abs());
                        }
                    }
                    for d in 0..256 {
                        let want: f64 = (0..=p)
                            .map(|j| w[j] * vf[(j * 4 + kvh) * 256 + d])
                            .sum::<f64>()
                            / den;
                        let g = got[(r * 24 + h) * 256 + d] as f64;
                        assert!(
                            g.is_finite() && (g - want).abs() <= 2e-3 * vmax,
                            "pos0 {pos0} row {r} head {h} dim {d}: gpu {g} want {want}"
                        );
                    }
                }
            }
        }
    }
}
