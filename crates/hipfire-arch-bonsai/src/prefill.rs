// SPDX-License-Identifier: Apache-2.0
// hipfire — see LICENSE and NOTICE in the project root.

//! Prompt processing: the same graph as [`crate::forward`], run on a chunk of
//! tokens at once so every weight block is read and decoded once per chunk
//! instead of once per token.
//!
//! The projections are WMMA GEMMs over fp16 activations (`Gpu::ptq1_gemm`);
//! the delta-net recurrence walks the chunk in order with its state on chip,
//! and full attention runs causally over the cache plus the chunk. The caches
//! end exactly as token-by-token decode would leave them, so decode continues
//! from `state.n_tokens`.

use crate::config::BonsaiConfig;
use crate::state::BonsaiState;
use crate::weights::{BonsaiWeights, Mixer};
use hip_bridge::HipResult;
use rdna_compute::ptq1::{Ptq1Chain, Ptq1Prep, Ptq1PrepStage, Ptq1Seg};
use rdna_compute::{DType, Gpu, GpuTensor};

/// Tokens per prefill pass. The GEMM tile is 256 tokens wide; 1024 gives the
/// 5120-row projections 320 workgroups, enough to fill the GPU.
pub const PREFILL_CHUNK: usize = 1024;
/// Key splits the attention partials are sized for (see
/// `rdna_compute::ptq1_prefill::bonsai_fa_part_len`).
const ATTN_SPLITS: usize = 2;

/// Activations of one prefill chunk, `[PREFILL_CHUNK][width]` each.
pub struct PrefillScratch {
    x: GpuTensor,
    xn: GpuTensor,
    /// fp16 GEMM input, as wide as the widest K.
    act: GpuTensor,
    qkv: GpuTensor,
    conv: GpuTensor,
    z: GpuTensor,
    /// Delta-net gates `[a | beta]` per token.
    ab: GpuTensor,
    q: GpuTensor,
    k: GpuTensor,
    kq: GpuTensor,
    mixer_out: GpuTensor,
    qfull: GpuTensor,
    /// Attention Q in f16, pre-scaled for `Gpu::bonsai_fa_prefill`.
    q16: GpuTensor,
    /// Per-split attention partials.
    attn_part: GpuTensor,
    gate: GpuTensor,
    ak: GpuTensor,
    av: GpuTensor,
    /// SwiGLU output, `[PREFILL_CHUNK][ffn_dim]`.
    h: GpuTensor,
    tokens: GpuTensor,
    positions: GpuTensor,
}

impl PrefillScratch {
    pub fn new(gpu: &mut Gpu, cfg: &BonsaiConfig) -> HipResult<Self> {
        if (cfg.n_heads, cfg.n_kv_heads, cfg.head_dim) != (24, 4, 256) {
            return Err(hip_bridge::HipError::new(
                0,
                &format!(
                    "bonsai prefill attention needs 24 query heads, 4 KV heads and head dim 256, got {}/{}/{}",
                    cfg.n_heads, cfg.n_kv_heads, cfg.head_dim
                ),
            ));
        }
        let t = PREFILL_CHUNK;
        let inner = cfg.gdn_inner();
        let channels = 2 * cfg.gdn_key_width() + inner;
        let attn_inner = cfg.n_heads * cfg.head_dim;
        let kv = cfg.n_kv_heads * cfg.head_dim;
        let f = |gpu: &mut Gpu, n: usize| gpu.alloc_tensor(&[t * n], DType::F32);
        let widest = cfg.dim.max(inner).max(attn_inner).max(cfg.ffn_dim);
        let mut act = gpu.alloc_tensor(&[t * widest], DType::F16)?;
        act.dtype = DType::F16;
        Ok(Self {
            x: f(gpu, cfg.dim)?,
            xn: f(gpu, cfg.dim)?,
            act,
            qkv: f(gpu, channels)?,
            conv: f(gpu, channels)?,
            z: f(gpu, inner)?,
            ab: f(gpu, 2 * cfg.gdn_v_heads)?,
            q: f(gpu, cfg.gdn_key_width())?,
            k: f(gpu, cfg.gdn_key_width())?,
            kq: f(gpu, cfg.gdn_k_heads)?,
            mixer_out: f(gpu, inner.max(attn_inner))?,
            qfull: f(gpu, 2 * attn_inner)?,
            q16: {
                let mut q16 = gpu.alloc_tensor(&[t * attn_inner], DType::F16)?;
                q16.dtype = DType::F16;
                q16
            },
            attn_part: gpu.alloc_tensor(
                &[rdna_compute::ptq1_prefill::bonsai_fa_part_len(
                    t,
                    ATTN_SPLITS,
                )],
                DType::F32,
            )?,
            gate: f(gpu, attn_inner)?,
            ak: f(gpu, kv)?,
            av: f(gpu, kv)?,
            h: f(gpu, cfg.ffn_dim)?,
            tokens: f(gpu, 1)?,
            positions: f(gpu, 1)?,
        })
    }

    pub fn free_gpu(self, gpu: &mut Gpu) {
        for t in [
            self.x,
            self.xn,
            self.act,
            self.qkv,
            self.conv,
            self.z,
            self.ab,
            self.q,
            self.k,
            self.kq,
            self.mixer_out,
            self.qfull,
            self.q16,
            self.attn_part,
            self.gate,
            self.ak,
            self.av,
            self.h,
            self.tokens,
            self.positions,
        ] {
            let _ = gpu.free_tensor(t);
        }
    }
}

/// Fold `tokens` into the caches after the `state.n_tokens` already there and
/// leave the logits of the last one in `state.s.logits`.
pub fn prefill(
    gpu: &mut Gpu,
    cfg: &BonsaiConfig,
    w: &BonsaiWeights,
    st: &mut BonsaiState,
    ps: &PrefillScratch,
    tokens: &[u32],
) -> HipResult<()> {
    if tokens.is_empty() {
        return Ok(());
    }
    let end = st.n_tokens + tokens.len();
    if end > st.max_seq {
        return Err(hip_bridge::HipError::new(
            0,
            &format!(
                "bonsai: prompt ends at position {end}, past the KV capacity {}",
                st.max_seq
            ),
        ));
    }
    if gpu.active_stream.is_none() {
        gpu.active_stream = Some(gpu.hip.stream_create()?);
    }
    let mut pos = st.n_tokens;
    for chunk in tokens.chunks(PREFILL_CHUNK) {
        prefill_chunk(gpu, cfg, w, st, ps, chunk, pos)?;
        pos += chunk.len();
    }
    // The head runs on the last token only, through the decode GEMV.
    let last = (tokens.len() - 1) % PREFILL_CHUNK;
    let x_last = ps.x.sub_offset(last * cfg.dim, cfg.dim);
    st.sync.begin(gpu)?;
    gpu.ptq1_gemv(
        &[Ptq1Seg {
            w: &w.output,
            y: &st.s.logits,
            rows: cfg.vocab_size,
        }],
        &st.s.act_dim,
        cfg.dim,
        false,
        &Ptq1Chain {
            prep: Some(Ptq1PrepStage {
                x: &x_last,
                op: Ptq1Prep::RmsNorm {
                    weight: &w.output_norm,
                },
                signs: &w.signs_dim,
                vout: None,
                eps: cfg.norm_eps,
            }),
            sync: Some(&st.sync),
            ..Default::default()
        },
    )?;
    st.n_tokens = end;
    Ok(())
}

fn prefill_chunk(
    gpu: &mut Gpu,
    cfg: &BonsaiConfig,
    w: &BonsaiWeights,
    st: &BonsaiState,
    ps: &PrefillScratch,
    tokens: &[u32],
    pos0: usize,
) -> HipResult<()> {
    let t = tokens.len();
    let eps = cfg.norm_eps;
    let dim = cfg.dim;
    let inner = cfg.gdn_inner();
    let kw = cfg.gdn_key_width();
    let channels = 2 * kw + inner;
    let nv = cfg.gdn_v_heads;
    let attn_inner = cfg.n_heads * cfg.head_dim;
    let kv_rows = cfg.n_kv_heads * cfg.head_dim;
    let ids: Vec<u8> = tokens
        .iter()
        .flat_map(|&v| (v as i32).to_le_bytes())
        .collect();
    let positions: Vec<u8> = (pos0..pos0 + t)
        .flat_map(|p| (p as i32).to_le_bytes())
        .collect();
    gpu.hip.memcpy_htod(&ps.tokens.buf, &ids)?;
    gpu.hip.memcpy_htod(&ps.positions.buf, &positions)?;
    gpu.ptq1_embed_batch(&w.token_embd, &ps.tokens, &w.signs_dim, &ps.x, dim, t)?;

    let (mut i_attn, mut i_gdn) = (0usize, 0usize);
    for layer in &w.layers {
        let norm = Ptq1Prep::RmsNorm {
            weight: &layer.attn_norm,
        };
        match &layer.mixer {
            Mixer::Gdn(g) => {
                gpu.ptq1_prep_f16(
                    &ps.x,
                    Some(norm),
                    &w.signs_dim,
                    Some(&ps.xn),
                    &ps.act,
                    dim,
                    t,
                    eps,
                )?;
                gpu.ptq1_gemm(
                    &[
                        Ptq1Seg {
                            w: &g.wqkv,
                            y: &ps.qkv,
                            rows: channels,
                        },
                        Ptq1Seg {
                            w: &g.wz,
                            y: &ps.z,
                            rows: inner,
                        },
                    ],
                    &ps.act,
                    dim,
                    t,
                    false,
                )?;
                gpu.ptq1_bf16_rows_batch(
                    &g.w_ab,
                    &ps.xn,
                    &ps.ab,
                    2 * nv,
                    dim,
                    t,
                    2 * nv,
                    Some((&g.dt_bias, &g.ssm_a, nv)),
                )?;
                gpu.bonsai_gdn_conv_batch(
                    &ps.qkv,
                    &g.conv,
                    &st.conv_state[i_gdn],
                    &ps.conv,
                    channels,
                    t,
                )?;
                gpu.bonsai_gdn_qknorm_batch(
                    &ps.conv,
                    &ps.q,
                    &ps.k,
                    &ps.kq,
                    cfg.gdn_k_heads,
                    channels,
                    t,
                    eps,
                )?;
                gpu.bonsai_gdn_scan_batch(
                    &ps.q,
                    &ps.k,
                    &ps.conv,
                    channels,
                    2 * kw,
                    &ps.ab,
                    2 * nv,
                    &ps.kq,
                    &st.gdn_state[i_gdn],
                    &ps.mixer_out,
                    nv,
                    cfg.gdn_k_heads,
                    t,
                )?;
                gpu.ptq1_prep_f16(
                    &ps.mixer_out,
                    Some(Ptq1Prep::GatedHeadNorm {
                        z: &ps.z,
                        weight: &g.norm,
                    }),
                    &w.signs_inner,
                    None,
                    &ps.act,
                    inner,
                    t,
                    eps,
                )?;
                gpu.ptq1_gemm(
                    &[Ptq1Seg {
                        w: &g.wo,
                        y: &ps.x,
                        rows: dim,
                    }],
                    &ps.act,
                    inner,
                    t,
                    true,
                )?;
                i_gdn += 1;
            }
            Mixer::Attn(a) => {
                gpu.ptq1_prep_f16(&ps.x, Some(norm), &w.signs_dim, None, &ps.act, dim, t, eps)?;
                gpu.ptq1_gemm(
                    &[
                        Ptq1Seg {
                            w: &a.wq,
                            y: &ps.qfull,
                            rows: 2 * attn_inner,
                        },
                        Ptq1Seg {
                            w: &a.wk,
                            y: &ps.ak,
                            rows: kv_rows,
                        },
                        Ptq1Seg {
                            w: &a.wv,
                            y: &ps.av,
                            rows: kv_rows,
                        },
                    ],
                    &ps.act,
                    dim,
                    t,
                    false,
                )?;
                gpu.bonsai_attn_qk_batch(
                    &ps.qfull,
                    &ps.q16,
                    &ps.gate,
                    &ps.ak,
                    &a.q_norm,
                    &a.k_norm,
                    pos0,
                    cfg.n_heads,
                    cfg.n_kv_heads,
                    cfg.n_rot,
                    cfg.rope_base,
                    eps,
                    t,
                )?;
                gpu.kv_cache_write_q8_0_batched(
                    &st.k_cache[i_attn],
                    &ps.ak,
                    &ps.positions,
                    cfg.n_kv_heads,
                    cfg.head_dim,
                    t,
                )?;
                gpu.kv_cache_write_q8_0_batched(
                    &st.v_cache[i_attn],
                    &ps.av,
                    &ps.positions,
                    cfg.n_kv_heads,
                    cfg.head_dim,
                    t,
                )?;
                gpu.bonsai_fa_prefill(
                    &ps.q16,
                    &st.k_cache[i_attn],
                    &st.v_cache[i_attn],
                    &ps.mixer_out,
                    &ps.attn_part,
                    pos0,
                    t,
                )?;
                gpu.ptq1_prep_f16(
                    &ps.mixer_out,
                    Some(Ptq1Prep::SigmoidGate { gate: &ps.gate }),
                    &w.signs_inner,
                    None,
                    &ps.act,
                    attn_inner,
                    t,
                    eps,
                )?;
                gpu.ptq1_gemm(
                    &[Ptq1Seg {
                        w: &a.wo,
                        y: &ps.x,
                        rows: dim,
                    }],
                    &ps.act,
                    attn_inner,
                    t,
                    true,
                )?;
                i_attn += 1;
            }
        }
        gpu.ptq1_prep_f16(
            &ps.x,
            Some(Ptq1Prep::RmsNorm {
                weight: &layer.post_norm,
            }),
            &w.signs_dim,
            None,
            &ps.act,
            dim,
            t,
            eps,
        )?;
        gpu.ptq1_gemm_swiglu(
            &layer.w_gate,
            &layer.w_up,
            cfg.ffn_dim,
            &ps.act,
            dim,
            t,
            &ps.h,
        )?;
        gpu.ptq1_prep_f16(
            &ps.h,
            None,
            &w.signs_ffn,
            None,
            &ps.act,
            cfg.ffn_dim,
            t,
            eps,
        )?;
        gpu.ptq1_gemm(
            &[Ptq1Seg {
                w: &layer.w_down,
                y: &ps.x,
                rows: dim,
            }],
            &ps.act,
            cfg.ffn_dim,
            t,
            true,
        )?;
    }
    Ok(())
}
