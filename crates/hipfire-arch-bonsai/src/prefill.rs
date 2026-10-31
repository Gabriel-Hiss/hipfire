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
/// Query rows per prefill attention launch: the gfx11 FA2 route takes batches
/// of at most 512 rows or whole multiples of 512.
const ATTN_SLICE: usize = 512;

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
    aq: GpuTensor,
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
            aq: f(gpu, attn_inner)?,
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
            self.aq,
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
