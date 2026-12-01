// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Streaming for the EmbeddingGemma-2 checkpoint.
//!
//! The text backbone streams from the trunk source ([`load_weights`]); the
//! Gemma-4 vision tower streams from the `.vl` sidecar through the same
//! decode/upload gates ([`crate::vision::VisionTower::load`]).
//!
//! Layout on the GPU:
//!
//! - **Projection weights** `[out, in]` row-major — the GEMM's weight
//!   operand. A raw BF16 tensor (the checkpoint dir, a `bf16` raw pack)
//!   uploads as stored, BF16, with no host conversion: the model is defined
//!   in BF16 and its card rules out F16. Any other container (F16, F32, the
//!   quantized `.hfq` tiers) decodes through the host-f32 step to f16, the
//!   qwen35-embed contract.
//! - **Norm vectors f32**, used DIRECTLY — this family's RMSNorm has no
//!   zero-centered `+1` (HF `EmbeddingGemma2RMSNorm` multiplies by
//!   `self.weight` as stored), so unlike the qwen35-embed loader nothing is
//!   offset here. `v_norm` is scale-less and has no checkpoint tensor; a
//!   ones vector is uploaded per distinct head_dim.
//! - **`layer_scalar` f32 [1]** per layer (a checkpoint buffer, not a
//!   constant — applied to the whole residual stream at each layer's end).
//! - **PLE**: `ple.per_layer_model_projection` `[layers·ple, hidden]` (a
//!   projection weight), `ple.per_layer_projection_norm` f32 `[ple]`;
//!   per-layer block `ple_block.*` (gate/projection weights, post-norm f32).
//! - **Embedding table on the GPU** `[vocab, hidden]`: BF16 as stored for a
//!   raw BF16 checkpoint (268 MB at 262 144×512), else f32 (537 MB);
//!   gathered per encode on the device, so no host copy stays resident.
//! - **`embedding_projection`** `[768, hidden]` (a projection weight) — the
//!   trunk's own head.

use crate::config::{EmbedConfig, LayerType};
use crate::names::{self, TensorBytes};
use half::f16;
use hipfire_runtime::loader_api::ModelSource;
use rdna_compute::{DType, Gpu, GpuTensor};

pub struct LayerWeights {
    pub input_ln: GpuTensor, // f32 [hidden]
    pub post_attn_ln: GpuTensor,
    pub pre_ff_ln: GpuTensor,
    pub post_ff_ln: GpuTensor,
    /// The layer's output scalar (host f32 — one value, applied via
    /// `scale_f32`; a whole GPU tensor would be pure overhead).
    pub layer_scalar: f32,
    pub q_proj: GpuTensor, // bf16 or f16 [heads*hd, hidden]
    pub k_proj: GpuTensor, // [kv*hd, hidden]
    pub v_proj: GpuTensor,
    pub o_proj: GpuTensor, // [hidden, heads*hd]
    pub q_norm: GpuTensor, // f32 [hd]
    pub k_norm: GpuTensor, // f32 [hd]
    /// Ones f32 [hd] — v_norm is scale-less.
    pub v_ones: GpuTensor,
    pub gate_proj: GpuTensor, // [intermediate, hidden]
    pub up_proj: GpuTensor,
    pub down_proj: GpuTensor,     // [hidden, intermediate]
    pub ple_gate: GpuTensor,      // [ple, hidden]
    pub ple_proj: GpuTensor,      // [hidden, ple]
    pub ple_post_norm: GpuTensor, // f32 [hidden]
}

pub struct EmbedWeights {
    /// Embedding table `[vocab, hidden]` on the GPU, BF16 for a raw BF16
    /// checkpoint and f32 otherwise (gathered per encode).
    pub embed_table: GpuTensor,
    pub layers: Vec<LayerWeights>,
    pub final_norm: GpuTensor, // f32 [hidden]
    /// Model-level PLE projection `[layers*ple, hidden]`.
    pub ple_projection: GpuTensor,
    /// PLE slice norm f32 `[ple]`.
    pub ple_norm: GpuTensor,
    /// Final head `[embedding_dim, hidden]`.
    pub embedding_projection: GpuTensor,
}

/// Refuse any id past the table: the gather kernel would read beyond it.
fn check_token_ids(ids: &[u32], vocab: usize) -> Result<(), String> {
    match ids.iter().find(|&&id| id as usize >= vocab) {
        Some(id) => Err(format!("token id {id} out of embedding range")),
        None => Ok(()),
    }
}

// ─── dtype decode (same two-convention contract as qwen35-embed) ────────────
//
// `pub(crate)`: the vision tower loader (`crate::vision`) streams its
// sidecar through these same two gates, so a tower tensor decodes by the
// identical rules the text backbone's do.

pub(crate) fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// Elements per parallel conversion task. Tensors smaller than one task
/// convert in a single one; a 537 MB f32 embedding table splits into ~2000.
const DECODE_CHUNK_ELEMS: usize = 1 << 16;

/// Map the first `n` little-endian `W`-byte elements of `bytes` through `f`
/// on the rayon pool. The output is written in place rather than zero-filled
/// first, so the page faults of a fresh allocation (a 537 MB f32 embedding
/// table) spread over the pool too. The pool's threads are created once per
/// process; a thread per tensor cost ~1300 thread starts per load.
/// The caller has checked `bytes.len() >= n * W`.
fn decode_elems<T: Send, const W: usize>(
    bytes: &[u8],
    n: usize,
    f: impl Fn([u8; W]) -> T + Sync,
) -> Vec<T> {
    use rayon::prelude::*;
    let src = &bytes[..n * W];
    let mut out: Vec<T> = Vec::with_capacity(n);
    out.spare_capacity_mut()[..n]
        .par_chunks_mut(DECODE_CHUNK_ELEMS)
        .zip(src.par_chunks(DECODE_CHUNK_ELEMS * W))
        .for_each(|(dst, src)| {
            for (slot, word) in dst.iter_mut().zip(src.chunks_exact(W)) {
                slot.write(f(word.try_into().expect("chunks_exact yields W bytes")));
            }
        });
    // SAFETY: the chunks above cover all `n` slots (`src` holds exactly
    // `n * W` bytes, split at the same element boundaries as the output),
    // and each slot was written exactly once.
    unsafe { out.set_len(n) };
    out
}

pub(crate) fn decode_f32(t: &TensorBytes<'_>, name: &str) -> Result<Vec<f32>, String> {
    let n = t.numel();
    if t.quant_type != 0xFF {
        let v =
            hipfire_runtime::weight_backend::dequantize_weight_to_f32(t.quant_type, &t.bytes, n);
        if v.len() != n {
            return Err(format!(
                "tensor `{name}`: dequantized {} values for {n} elements (qt={})",
                v.len(),
                t.quant_type
            ));
        }
        return Ok(v);
    }
    let bytes = &t.bytes;
    let need_bytes = |w: usize| -> Result<(), String> {
        if bytes.len() < n * w {
            return Err(format!(
                "tensor `{name}`: {} bytes < {}",
                bytes.len(),
                n * w
            ));
        }
        Ok(())
    };
    match t.dtype.as_str() {
        "F32" => {
            need_bytes(4)?;
            Ok(decode_elems(bytes, n, f32::from_le_bytes))
        }
        "F16" => {
            need_bytes(2)?;
            Ok(decode_elems(bytes, n, |c| f16::from_le_bytes(c).to_f32()))
        }
        "BF16" => {
            need_bytes(2)?;
            Ok(decode_elems(bytes, n, |c| {
                bf16_to_f32(u16::from_le_bytes(c))
            }))
        }
        other => Err(format!(
            "tensor `{name}` has dtype {other} — expected F32/BF16/F16"
        )),
    }
}

pub(crate) fn decode_f16(t: &TensorBytes<'_>, name: &str) -> Result<Vec<u16>, String> {
    if t.quant_type == 0xFF && t.dtype == "F16" {
        let n = t.numel();
        if t.bytes.len() < n * 2 {
            return Err(format!(
                "tensor `{name}`: {} bytes < {}",
                t.bytes.len(),
                n * 2
            ));
        }
        return Ok(decode_elems(&t.bytes, n, u16::from_le_bytes));
    }
    if t.quant_type == 1 {
        let n = t.numel();
        if t.bytes.len() < n * 2 {
            return Err(format!(
                "tensor `{name}`: {} bytes < {}",
                t.bytes.len(),
                n * 2
            ));
        }
        return Ok(decode_elems(&t.bytes, n, u16::from_le_bytes));
    }
    // A raw BF16 tensor converts in one pass, with no f32 copy in between.
    if t.quant_type == 0xFF && t.dtype == "BF16" {
        let n = t.numel();
        if t.bytes.len() < n * 2 {
            return Err(format!(
                "tensor `{name}`: {} bytes < {}",
                t.bytes.len(),
                n * 2
            ));
        }
        return Ok(decode_elems(&t.bytes, n, |c| {
            f16::from_f32(bf16_to_f32(u16::from_le_bytes(c))).to_bits()
        }));
    }
    Ok(decode_f32(t, name)?
        .into_iter()
        .map(|v| f16::from_f32(v).to_bits())
        .collect())
}

// ─── upload helpers ─────────────────────────────────────────────────────────

/// Upload an already-decoded f16 matrix as `[rows, cols]`.
pub(crate) fn upload_f16_words(
    gpu: &mut Gpu,
    words: &[u16],
    rows: usize,
    cols: usize,
    name: &str,
) -> Result<GpuTensor, String> {
    if words.len() != rows * cols {
        return Err(format!(
            "embeddinggemma2: tensor `{name}` has {} elems, expected {rows}×{cols}",
            words.len()
        ));
    }
    gpu.upload_f16_bits(words, &[rows, cols])
        .map_err(|e| format!("embeddinggemma2: upload `{name}`: {e:?}"))
}

/// Upload an already-decoded f32 vector.
pub(crate) fn upload_f32_slice(gpu: &mut Gpu, v: &[f32], name: &str) -> Result<GpuTensor, String> {
    gpu.upload_f32(v, &[v.len()])
        .map_err(|e| format!("embeddinggemma2: upload `{name}`: {e:?}"))
}

/// A projection matrix `[rows, cols]` as the GEMM's weight operand: a raw
/// BF16 tensor uploads as stored (BF16), anything else decodes to f16.
fn upload_lin(
    gpu: &mut Gpu,
    src: &ModelSource,
    name: &str,
    rows: usize,
    cols: usize,
) -> Result<GpuTensor, String> {
    let t = names::read(src, name)?;
    if t.quant_type == 0xFF && t.dtype == "BF16" {
        let n = rows * cols;
        if t.numel() != n || t.bytes.len() < n * 2 {
            return Err(format!(
                "embeddinggemma2: tensor `{name}` has {} elems ({} bytes), expected {rows}×{cols}",
                t.numel(),
                t.bytes.len()
            ));
        }
        let mut tensor = gpu
            .upload_raw(&t.bytes[..n * 2], &[rows, cols])
            .map_err(|e| format!("embeddinggemma2: upload `{name}`: {e:?}"))?;
        tensor.dtype = DType::BF16;
        names::release(src, name);
        return Ok(tensor);
    }
    let words = decode_f16(&t, name)?;
    names::release(src, name);
    if words.len() != rows * cols {
        return Err(format!(
            "embeddinggemma2: tensor `{name}` has {} elems, expected {rows}×{cols}",
            words.len()
        ));
    }
    upload_f16_words(gpu, &words, rows, cols, name)
}

fn upload_vec_f32(
    gpu: &mut Gpu,
    src: &ModelSource,
    name: &str,
    n: usize,
) -> Result<GpuTensor, String> {
    let t = names::read(src, name)?;
    let v = decode_f32(&t, name)?;
    names::release(src, name);
    if v.len() != n {
        return Err(format!(
            "embeddinggemma2: tensor `{name}` has {} elems, expected {n}",
            v.len()
        ));
    }
    upload_f32_slice(gpu, &v, name)
}

fn upload_ones(gpu: &mut Gpu, n: usize) -> Result<GpuTensor, String> {
    gpu.upload_f32(&vec![1.0f32; n], &[n])
        .map_err(|e| format!("embeddinggemma2: upload ones: {e:?}"))
}

// ─── main loader ────────────────────────────────────────────────────────────

/// Screen every weight container in `src` against the host decoder before any
/// GPU work.
///
/// The decoder behind [`decode_f32`] (`weight_backend::dequantize_to_f32`) has
/// arms for the dense HFQ containers and the raw element ones. A GGUF/Maple-side
/// Q4K (qt=4) or the typed-Qwen4 qt=53 has no arm: the decoder's response is a
/// `panic!`, which would take the daemon — and any model resident beside it —
/// down mid-load. The `hipfire-quantize --format q4k` flag will happily emit
/// such an artifact for this arch (its kernels exist for other loaders, not for
/// this host-decode one), so the refusal belongs here: fail closed, name the
/// tensor, and say which containers this encoder takes.
///
/// `Dir` sources carry raw dtypes rather than HFQ quant types, so they pass.
pub fn refuse_unsupported_quant_types(src: &ModelSource) -> Result<(), String> {
    use hipfire_runtime::weight_backend::dequant_f32_supported;
    let ModelSource::Hfq(h) = src else {
        return Ok(());
    };
    for t in h.tensor_infos() {
        // 0xFF is the raw element container: its dtype (f16/f32), not a quant
        // type, decides how it decodes.
        if t.quant_type == 0xFF || dequant_f32_supported(t.quant_type) {
            continue;
        }
        return Err(format!(
            "embeddinggemma2: tensor `{}` carries HFQ quant_type {}, which this \
             encoder's host decoder does not implement (Q4K qt=4 is GGUF/Maple-side, \
             qt=53 is typed-Qwen4-only); re-quantize the checkpoint with a loadable \
             tier (`--format q8f16` or `mq4v2`, or `bf16` for a raw pack)",
            t.name, t.quant_type
        ));
    }
    Ok(())
}

/// Stream the text backbone to the GPU. The vision/audio towers are not
/// addressed (see [`crate`]).
pub fn load_weights(
    gpu: &mut Gpu,
    src: &ModelSource,
    cfg: &EmbedConfig,
) -> Result<EmbedWeights, String> {
    let h = cfg.hidden_size;
    let inter = cfg.intermediate_size;

    let n_embed = cfg.vocab_size * h;
    let t = names::read(src, "embed_tokens.weight")?;
    // On the GPU, gathered per encode. A raw BF16 table (268 MB at
    // 262 144×512) uploads as stored; anything else decodes to f32 first.
    let embed_table = if t.quant_type == 0xFF && t.dtype == "BF16" {
        if t.numel() != n_embed || t.bytes.len() < n_embed * 2 {
            return Err(format!(
                "embeddinggemma2: embed_tokens is {} elems, expected {}×{h}",
                t.numel(),
                cfg.vocab_size
            ));
        }
        let mut table = gpu
            .upload_raw(&t.bytes[..n_embed * 2], &[cfg.vocab_size, h])
            .map_err(|e| format!("embeddinggemma2: upload embed_tokens: {e:?}"))?;
        table.dtype = DType::BF16;
        table
    } else {
        let table = decode_f32(&t, "embed_tokens.weight")?;
        if table.len() != n_embed {
            return Err(format!(
                "embeddinggemma2: embed_tokens is {} elems, expected {}×{h}",
                table.len(),
                cfg.vocab_size
            ));
        }
        gpu.upload_f32(&table, &[cfg.vocab_size, h])
            .map_err(|e| format!("embeddinggemma2: upload embed_tokens: {e:?}"))?
    };
    names::release(src, "embed_tokens.weight");
    drop(t);

    let mut layers = Vec::with_capacity(cfg.num_layers);
    for li in 0..cfg.num_layers {
        let p = format!("layers.{li}");
        let hd = cfg.attn(li).head_dim;
        let qd = cfg.q_dim(li);
        let kvd = cfg.kv_dim(li);
        layers.push(LayerWeights {
            input_ln: upload_vec_f32(gpu, src, &format!("{p}.input_layernorm.weight"), h)?,
            post_attn_ln: upload_vec_f32(
                gpu,
                src,
                &format!("{p}.post_attention_layernorm.weight"),
                h,
            )?,
            pre_ff_ln: upload_vec_f32(
                gpu,
                src,
                &format!("{p}.pre_feedforward_layernorm.weight"),
                h,
            )?,
            post_ff_ln: upload_vec_f32(
                gpu,
                src,
                &format!("{p}.post_feedforward_layernorm.weight"),
                h,
            )?,
            layer_scalar: {
                let t = names::read(src, &format!("{p}.layer_scalar"))?;
                let v = decode_f32(&t, &format!("{p}.layer_scalar"))?;
                names::release(src, &format!("{p}.layer_scalar"));
                if v.len() != 1 {
                    return Err(format!(
                        "embeddinggemma2: tensor `{p}.layer_scalar` has {} elems, expected 1",
                        v.len()
                    ));
                }
                v[0]
            },
            q_proj: upload_lin(gpu, src, &format!("{p}.self_attn.q_proj.weight"), qd, h)?,
            k_proj: upload_lin(gpu, src, &format!("{p}.self_attn.k_proj.weight"), kvd, h)?,
            v_proj: upload_lin(gpu, src, &format!("{p}.self_attn.v_proj.weight"), kvd, h)?,
            o_proj: upload_lin(gpu, src, &format!("{p}.self_attn.o_proj.weight"), h, qd)?,
            q_norm: upload_vec_f32(gpu, src, &format!("{p}.self_attn.q_norm.weight"), hd)?,
            k_norm: upload_vec_f32(gpu, src, &format!("{p}.self_attn.k_norm.weight"), hd)?,
            v_ones: upload_ones(gpu, hd)?,
            gate_proj: upload_lin(gpu, src, &format!("{p}.mlp.gate_proj.weight"), inter, h)?,
            up_proj: upload_lin(gpu, src, &format!("{p}.mlp.up_proj.weight"), inter, h)?,
            down_proj: upload_lin(gpu, src, &format!("{p}.mlp.down_proj.weight"), h, inter)?,
            ple_gate: upload_lin(
                gpu,
                src,
                &format!("{p}.ple_block.per_layer_input_gate.weight"),
                h,
                h,
            )?,
            // HF: Linear(ple_dim -> hidden), i.e. [hidden, ple_dim]. Equal
            // widths on this release (512/512); a future checkpoint with a
            // narrower PLE must fail here rather than mis-read.
            ple_proj: upload_lin(
                gpu,
                src,
                &format!("{p}.ple_block.per_layer_projection.weight"),
                h,
                cfg.ple_dim,
            )?,
            ple_post_norm: upload_vec_f32(
                gpu,
                src,
                &format!("{p}.ple_block.post_per_layer_input_norm.weight"),
                h,
            )?,
        });
    }

    let final_norm = upload_vec_f32(gpu, src, "norm.weight", h)?;
    let ple_projection = upload_lin(
        gpu,
        src,
        "ple.per_layer_model_projection.weight",
        cfg.num_layers * cfg.ple_dim,
        h,
    )?;
    let ple_norm = upload_vec_f32(
        gpu,
        src,
        "ple.per_layer_projection_norm.weight",
        cfg.ple_dim,
    )?;
    let embedding_projection = upload_lin(
        gpu,
        src,
        "embedding_projection.weight",
        cfg.embedding_dim,
        h,
    )?;

    Ok(EmbedWeights {
        embed_table,
        layers,
        final_norm,
        ple_projection,
        ple_norm,
        embedding_projection,
    })
}

impl EmbedWeights {
    /// Whether the projection weights are BF16 (a raw BF16 checkpoint), which
    /// puts the whole encoder on the BF16 operand route.
    pub fn is_bf16(&self) -> bool {
        self.embedding_projection.dtype == DType::BF16
    }

    /// Free every GPU allocation.
    pub fn free_gpu(self, gpu: &mut Gpu) {
        let EmbedWeights {
            embed_table,
            layers,
            final_norm,
            ple_projection,
            ple_norm,
            embedding_projection,
        } = self;
        let _ = gpu.free_tensor(embed_table);
        for l in layers {
            for t in [
                l.input_ln,
                l.post_attn_ln,
                l.pre_ff_ln,
                l.post_ff_ln,
                l.q_proj,
                l.k_proj,
                l.v_proj,
                l.o_proj,
                l.q_norm,
                l.k_norm,
                l.v_ones,
                l.gate_proj,
                l.up_proj,
                l.down_proj,
                l.ple_gate,
                l.ple_proj,
                l.ple_post_norm,
            ] {
                let _ = gpu.free_tensor(t);
            }
        }
        let _ = gpu.free_tensor(final_norm);
        let _ = gpu.free_tensor(ple_projection);
        let _ = gpu.free_tensor(ple_norm);
        let _ = gpu.free_tensor(embedding_projection);
    }

    /// Gather the table rows of `ids` into `out` (f32 `[ids.len(), hidden]`)
    /// on the GPU. Every id is checked against `vocab` first: the kernel
    /// reads whatever row it is given.
    pub fn gather_rows(
        &self,
        gpu: &mut Gpu,
        ids: &[u32],
        out: &GpuTensor,
        vocab: usize,
        hidden: usize,
    ) -> Result<(), String> {
        check_token_ids(ids, vocab)?;
        if ids.is_empty() {
            return Ok(());
        }
        let bytes: Vec<u8> = ids
            .iter()
            .flat_map(|id| (*id as i32).to_ne_bytes())
            .collect();
        let id_buf = gpu
            .upload_raw(&bytes, &[ids.len()])
            .map_err(|e| format!("embeddinggemma2: upload token ids: {e:?}"))?;
        let result = if self.embed_table.dtype == DType::BF16 {
            gpu.embedding_lookup_bf16_batched(&self.embed_table, out, &id_buf, ids.len(), hidden)
        } else {
            gpu.embedding_lookup_f32_batched(&self.embed_table, out, &id_buf, ids.len(), hidden)
        };
        let _ = gpu.free_tensor(id_buf);
        result.map_err(|e| format!("embeddinggemma2: embedding gather: {e:?}"))
    }

    /// `true` when the checkpoint carries the model-level PLE tensors
    /// (`ple.per_layer_model_projection`), used by the loader to require
    /// them exactly when the config declares a PLE width.
    pub fn source_has_ple(src: &ModelSource) -> bool {
        names::read(src, "ple.per_layer_model_projection.weight").is_ok()
    }
}

/// Layer-count sanity used by the loader's error messages.
pub fn layer_type_summary(cfg: &EmbedConfig) -> String {
    let sliding = cfg
        .layer_types
        .iter()
        .filter(|t| **t == LayerType::Sliding)
        .count();
    format!("{} sliding / {} full", sliding, cfg.num_layers - sliding)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bf16_widen_is_exact() {
        assert_eq!(bf16_to_f32(0x3F80), 1.0);
        assert_eq!(bf16_to_f32(0x0000), 0.0);
    }

    /// Write a one-tensor HFQ container with the given quant type.
    fn hfq_with_quant_type(qt: u8, data_len: usize) -> std::path::PathBuf {
        use hipfire_runtime::hfq::{write_hfqm_package_streaming, HfqStreamEntry};
        let path = std::env::temp_dir().join(format!(
            "eg2-qt{qt}-{}-{:?}.hfq",
            std::process::id(),
            std::thread::current().id()
        ));
        let entries = vec![HfqStreamEntry {
            name: "layers.0.probe".to_string(),
            quant_type: qt,
            shape: vec![256],
            group_size: 256,
            data_len: data_len as u64,
        }];
        write_hfqm_package_streaming(&path, 18, "{}", &entries, |_i, w| {
            use std::io::Write as _;
            w.write_all(&vec![0u8; data_len])
        })
        .expect("write fixture");
        path
    }

    #[test]
    fn refuse_unsupported_quant_types_refuses_q4k_and_passes_dense_tiers() {
        // A `hipfire-quantize --format q4k` artifact is loadable by the arches
        // whose kernels decode Q4K, but not by this host-decode encoder: the
        // screen must turn that into a named load error instead of the shared
        // decoder's `panic!` (which would kill the daemon mid-load).
        let q4k = hfq_with_quant_type(4, 144);
        let src = ModelSource::from_path(&q4k.to_string_lossy()).expect("open fixture");
        let err = refuse_unsupported_quant_types(&src).expect_err("qt=4 must be refused");
        assert!(err.contains("layers.0.probe"), "{err}");
        assert!(err.contains("quant_type 4"), "{err}");
        assert!(
            err.contains("q8f16"),
            "the refusal must name a loadable tier: {err}"
        );
        std::fs::remove_file(&q4k).ok();

        // F32 (qt=2) and the raw element container (qt=0xFF) keep loading.
        for (qt, len) in [(2u8, 1024usize), (0xFF, 512)] {
            let p = hfq_with_quant_type(qt, len);
            let src = ModelSource::from_path(&p.to_string_lossy()).expect("open fixture");
            assert!(
                refuse_unsupported_quant_types(&src).is_ok(),
                "qt={qt} must load"
            );
            std::fs::remove_file(&p).ok();
        }
    }

    #[test]
    fn token_ids_past_the_vocabulary_are_refused() {
        assert!(check_token_ids(&[0, 5], 6).is_ok());
        assert!(check_token_ids(&[5, 6], 6)
            .unwrap_err()
            .contains("token id 6"));
    }
}
