// SPDX-License-Identifier: Apache-2.0
// hipfire — see LICENSE and NOTICE in the project root.

//! GPU-resident weights. PTQ1_0 matrices are uploaded as their GGUF bytes.
//!
//! The one transformation at load is the delta-net value-head order. The
//! llama.cpp converter stores the value heads tiled (`raw = r·n_k + k`) so a
//! `ggml_repeat` broadcasts the key heads, but Prism folded `ssm_out` in the
//! grouped Hugging Face order (`h = k·rep + r`) and the runtime permutes that
//! activation back (`prism.hadamard.gdn_v_grouped`). Here every value-head
//! producer (the V rows of `attn_qkv`, `attn_gate`, `ssm_alpha`, `ssm_beta`,
//! `ssm_a`, `ssm_dt` and the V channels of `ssm_conv1d`) is reordered to the
//! grouped order once, by whole rows, so the recurrence output is already in
//! the order `ssm_out` was folded in and no activation permutation is needed.

use crate::config::BonsaiConfig;
use hipfire_runtime::hfq::{HfqFile, PTQ1_QUANT_TYPE};
use rdna_compute::{Gpu, GpuTensor};

pub struct GdnWeights {
    /// `[q | k | v]` projection, value rows in grouped order.
    pub wqkv: GpuTensor,
    /// `z` gate projection, grouped order.
    pub wz: GpuTensor,
    /// `[alpha; beta]` bf16 rows (not Hadamard-folded), grouped order.
    pub w_ab: GpuTensor,
    pub conv: GpuTensor,
    pub dt_bias: GpuTensor,
    pub ssm_a: GpuTensor,
    pub norm: GpuTensor,
    pub wo: GpuTensor,
}

pub struct AttnWeights {
    /// `[q | gate]` per head.
    pub wq: GpuTensor,
    pub wk: GpuTensor,
    pub wv: GpuTensor,
    pub q_norm: GpuTensor,
    pub k_norm: GpuTensor,
    pub wo: GpuTensor,
}

pub enum Mixer {
    Gdn(GdnWeights),
    Attn(AttnWeights),
}

pub struct LayerWeights {
    pub attn_norm: GpuTensor,
    pub post_norm: GpuTensor,
    pub mixer: Mixer,
    pub w_gate: GpuTensor,
    pub w_up: GpuTensor,
    pub w_down: GpuTensor,
}

pub struct BonsaiWeights {
    pub token_embd: GpuTensor,
    pub output: GpuTensor,
    pub output_norm: GpuTensor,
    pub layers: Vec<LayerWeights>,
    pub signs_dim: GpuTensor,
    pub signs_inner: GpuTensor,
    pub signs_ffn: GpuTensor,
}

struct Reader<'a> {
    hfq: &'a HfqFile,
}

impl Reader<'_> {
    fn bytes(&self, name: &str, quant_type: u8, shape: &[usize]) -> Result<Vec<u8>, String> {
        let (info, data) = self
            .hfq
            .tensor_data_vec(name)
            .ok_or_else(|| format!("bonsai: tensor '{name}' missing"))?;
        if info.quant_type != quant_type {
            return Err(format!(
                "bonsai: tensor '{name}' has quant_type {} but {quant_type} was expected",
                info.quant_type
            ));
        }
        let got: Vec<usize> = info.shape.iter().map(|&d| d as usize).collect();
        if got != shape {
            return Err(format!(
                "bonsai: tensor '{name}' has shape {got:?}, expected {shape:?}"
            ));
        }
        Ok(data)
    }

    fn f32s(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>, String> {
        let b = self.bytes(name, 2, shape)?;
        Ok(b.chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    }

    fn ptq1(&self, name: &str, rows: usize, k: usize) -> Result<Vec<u8>, String> {
        self.bytes(name, PTQ1_QUANT_TYPE, &[rows, k])
    }
}

/// Raw (tiled) index of grouped value head `h`.
pub fn tiled_head(h: usize, n_k: usize, rep: usize) -> usize {
    (h % rep) * n_k + h / rep
}

/// Reorder `n_heads` blocks of `block` bytes starting at `base` from tiled to
/// grouped order.
fn regroup(data: &mut [u8], base: usize, block: usize, n_k: usize, rep: usize) {
    let n_heads = n_k * rep;
    let src = data[base..base + n_heads * block].to_vec();
    for h in 0..n_heads {
        let j = tiled_head(h, n_k, rep);
        data[base + h * block..base + (h + 1) * block]
            .copy_from_slice(&src[j * block..(j + 1) * block]);
    }
}

fn up_raw(gpu: &mut Gpu, data: &[u8]) -> Result<GpuTensor, String> {
    gpu.upload_raw(data, &[data.len()])
        .map_err(|e| format!("bonsai: upload: {e:?}"))
}

fn up_f32(gpu: &mut Gpu, data: &[f32]) -> Result<GpuTensor, String> {
    gpu.upload_f32(data, &[data.len()])
        .map_err(|e| format!("bonsai: upload: {e:?}"))
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

impl BonsaiWeights {
    pub fn load(hfq: &HfqFile, cfg: &BonsaiConfig, gpu: &mut Gpu) -> Result<Self, String> {
        let r = Reader { hfq };
        let dim = cfg.dim;
        let inner = cfg.gdn_inner();
        let kw = cfg.gdn_key_width();
        let n_k = cfg.gdn_k_heads;
        let rep = cfg.gdn_v_heads / cfg.gdn_k_heads;
        let hd = cfg.gdn_head_dim;
        let row_bytes = |k: usize| k / 128 * rdna_compute::ptq1::PTQ1_BLOCK_BYTES;

        let token_embd = up_raw(gpu, &r.ptq1("token_embd.weight", cfg.vocab_size, dim)?)?;
        let output = up_raw(gpu, &r.ptq1("output.weight", cfg.vocab_size, dim)?)?;
        let output_norm = up_f32(gpu, &r.f32s("output_norm.weight", &[dim])?)?;

        let mut layers = Vec::with_capacity(cfg.n_layers);
        for l in 0..cfg.n_layers {
            let p = format!("blk.{l}");
            let attn_norm = up_f32(gpu, &r.f32s(&format!("{p}.attn_norm.weight"), &[dim])?)?;
            let post_norm = up_f32(
                gpu,
                &r.f32s(&format!("{p}.post_attention_norm.weight"), &[dim])?,
            )?;
            let mixer = if cfg.is_full_attention(l) {
                let q_rows = cfg.n_heads * cfg.head_dim * 2;
                let kv_rows = cfg.n_kv_heads * cfg.head_dim;
                Mixer::Attn(AttnWeights {
                    wq: up_raw(gpu, &r.ptq1(&format!("{p}.attn_q.weight"), q_rows, dim)?)?,
                    wk: up_raw(gpu, &r.ptq1(&format!("{p}.attn_k.weight"), kv_rows, dim)?)?,
                    wv: up_raw(gpu, &r.ptq1(&format!("{p}.attn_v.weight"), kv_rows, dim)?)?,
                    q_norm: up_f32(
                        gpu,
                        &r.f32s(&format!("{p}.attn_q_norm.weight"), &[cfg.head_dim])?,
                    )?,
                    k_norm: up_f32(
                        gpu,
                        &r.f32s(&format!("{p}.attn_k_norm.weight"), &[cfg.head_dim])?,
                    )?,
                    wo: up_raw(
                        gpu,
                        &r.ptq1(&format!("{p}.attn_output.weight"), dim, inner)?,
                    )?,
                })
            } else {
                let mut wqkv = r.ptq1(&format!("{p}.attn_qkv.weight"), 2 * kw + inner, dim)?;
                regroup(
                    &mut wqkv,
                    2 * kw * row_bytes(dim),
                    hd * row_bytes(dim),
                    n_k,
                    rep,
                );
                let mut wz = r.ptq1(&format!("{p}.attn_gate.weight"), inner, dim)?;
                regroup(&mut wz, 0, hd * row_bytes(dim), n_k, rep);
                let nv = cfg.gdn_v_heads;
                let mut alpha = r.bytes(&format!("{p}.ssm_alpha.weight"), 16, &[nv, dim])?;
                regroup(&mut alpha, 0, dim * 2, n_k, rep);
                let mut beta = r.bytes(&format!("{p}.ssm_beta.weight"), 16, &[nv, dim])?;
                regroup(&mut beta, 0, dim * 2, n_k, rep);
                alpha.extend_from_slice(&beta);
                let mut conv = f32_bytes(&r.f32s(
                    &format!("{p}.ssm_conv1d.weight"),
                    &[2 * kw + inner, cfg.conv_kernel],
                )?);
                regroup(
                    &mut conv,
                    2 * kw * cfg.conv_kernel * 4,
                    hd * cfg.conv_kernel * 4,
                    n_k,
                    rep,
                );
                let mut dt = f32_bytes(&r.f32s(&format!("{p}.ssm_dt.bias"), &[nv])?);
                regroup(&mut dt, 0, 4, n_k, rep);
                let mut ssm_a = f32_bytes(&r.f32s(&format!("{p}.ssm_a"), &[nv])?);
                regroup(&mut ssm_a, 0, 4, n_k, rep);
                Mixer::Gdn(GdnWeights {
                    wqkv: up_raw(gpu, &wqkv)?,
                    wz: up_raw(gpu, &wz)?,
                    w_ab: up_raw(gpu, &alpha)?,
                    conv: f32_tensor(gpu, &conv)?,
                    dt_bias: f32_tensor(gpu, &dt)?,
                    ssm_a: f32_tensor(gpu, &ssm_a)?,
                    norm: up_f32(gpu, &r.f32s(&format!("{p}.ssm_norm.weight"), &[hd])?)?,
                    wo: up_raw(gpu, &r.ptq1(&format!("{p}.ssm_out.weight"), dim, inner)?)?,
                })
            };
            layers.push(LayerWeights {
                attn_norm,
                post_norm,
                mixer,
                w_gate: up_raw(
                    gpu,
                    &r.ptq1(&format!("{p}.ffn_gate.weight"), cfg.ffn_dim, dim)?,
                )?,
                w_up: up_raw(
                    gpu,
                    &r.ptq1(&format!("{p}.ffn_up.weight"), cfg.ffn_dim, dim)?,
                )?,
                w_down: up_raw(
                    gpu,
                    &r.ptq1(&format!("{p}.ffn_down.weight"), dim, cfg.ffn_dim)?,
                )?,
            });
        }
        let signs = |w: usize| cfg.signs_for(w).expect("validated in BonsaiConfig");
        Ok(Self {
            token_embd,
            output,
            output_norm,
            layers,
            signs_dim: up_f32(gpu, signs(dim))?,
            signs_inner: up_f32(gpu, signs(inner))?,
            signs_ffn: up_f32(gpu, signs(cfg.ffn_dim))?,
        })
    }

    pub fn free_gpu(self, gpu: &mut Gpu) {
        let mut all = vec![
            self.token_embd,
            self.output,
            self.output_norm,
            self.signs_dim,
            self.signs_inner,
            self.signs_ffn,
        ];
        for l in self.layers {
            all.extend([l.attn_norm, l.post_norm, l.w_gate, l.w_up, l.w_down]);
            match l.mixer {
                Mixer::Gdn(g) => all.extend([
                    g.wqkv, g.wz, g.w_ab, g.conv, g.dt_bias, g.ssm_a, g.norm, g.wo,
                ]),
                Mixer::Attn(a) => all.extend([a.wq, a.wk, a.wv, a.q_norm, a.k_norm, a.wo]),
            }
        }
        for t in all {
            let _ = gpu.free_tensor(t);
        }
    }
}

fn f32_tensor(gpu: &mut Gpu, bytes: &[u8]) -> Result<GpuTensor, String> {
    let v: Vec<f32> = bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    up_f32(gpu, &v)
}

#[cfg(test)]
mod tests {
    use super::tiled_head;

    #[test]
    fn grouped_head_reads_the_tiled_head_llama_cpp_wrote() {
        // llama.cpp's converter writes grouped head h = k*rep + r at tiled
        // position r*n_k + k (_reorder_v_heads: reshape [n_k, rep] -> swap).
        let (n_k, rep) = (16, 3);
        for k in 0..n_k {
            for r in 0..rep {
                assert_eq!(tiled_head(k * rep + r, n_k, rep), r * n_k + k);
            }
        }
    }
}
