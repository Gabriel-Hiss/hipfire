// SPDX-License-Identifier: Apache-2.0
// hipfire — see LICENSE and NOTICE in the project root.

//! Per-session state (KV cache, delta-net state, conv rings) and the decode
//! scratch, all allocated once at load.

use crate::config::BonsaiConfig;
use hip_bridge::HipResult;
use rdna_compute::ptq1::{Ptq1Act, Ptq1Sync};
use rdna_compute::{DType, Gpu, GpuTensor};

/// hipGraph lifecycle of the decode step (see `forward::decode_step`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GraphPhase {
    /// Never capture (`HIPFIRE_BONSAI_GRAPH=0`).
    Off,
    /// No step has run yet: kernels may still need compiling.
    Cold,
    /// One direct step ran; the next one is captured.
    Warm,
    /// Steps replay the captured graph.
    Captured,
}

pub struct BonsaiState {
    pub max_seq: usize,
    /// Tokens already folded into the caches.
    pub n_tokens: usize,
    /// One q8_0 K and V cache per full-attention layer, `[pos][kv_head][block]`.
    pub k_cache: Vec<GpuTensor>,
    pub v_cache: Vec<GpuTensor>,
    /// One f32 `[v_head][128][128]` state and one `[channel][3]` conv ring per
    /// delta-net layer, indexed by the layer's rank among delta-net layers.
    pub gdn_state: Vec<GpuTensor>,
    pub conv_state: Vec<GpuTensor>,
    pub s: Scratch,
    pub graph: GraphPhase,
    /// Stage counters of the chained launches, four per layer plus the head.
    pub sync: Ptq1Sync,
}

pub struct Scratch {
    pub x: GpuTensor,
    pub xn: GpuTensor,
    pub act_dim: Ptq1Act,
    pub act_inner: Ptq1Act,
    pub act_ffn: Ptq1Act,
    // delta net
    pub qkv: GpuTensor,
    pub z: GpuTensor,
    pub ab: GpuTensor,
    pub q_raw: GpuTensor,
    pub k_raw: GpuTensor,
    pub v: GpuTensor,
    pub mixer_out: GpuTensor,
    // attention
    pub qfull: GpuTensor,
    pub q: GpuTensor,
    pub gate: GpuTensor,
    pub k: GpuTensor,
    pub kv_v: GpuTensor,
    pub partials: GpuTensor,
    // ffn
    pub g: GpuTensor,
    pub u: GpuTensor,
    pub logits: GpuTensor,
    pub pos: GpuTensor,
    pub token: GpuTensor,
}

impl BonsaiState {
    pub fn new(gpu: &mut Gpu, cfg: &BonsaiConfig, max_seq: usize) -> HipResult<Self> {
        let kv_row = cfg.n_kv_heads * cfg.head_dim / 32 * 34;
        let n_attn = (0..cfg.n_layers)
            .filter(|&l| cfg.is_full_attention(l))
            .count();
        let n_gdn = cfg.n_layers - n_attn;
        let mut k_cache = Vec::with_capacity(n_attn);
        let mut v_cache = Vec::with_capacity(n_attn);
        for _ in 0..n_attn {
            k_cache.push(gpu.alloc_tensor(&[max_seq * kv_row], DType::Raw)?);
            v_cache.push(gpu.alloc_tensor(&[max_seq * kv_row], DType::Raw)?);
        }
        let channels = 2 * cfg.gdn_key_width() + cfg.gdn_inner();
        let mut gdn_state = Vec::with_capacity(n_gdn);
        let mut conv_state = Vec::with_capacity(n_gdn);
        for _ in 0..n_gdn {
            gdn_state.push(gpu.alloc_tensor(
                &[cfg.gdn_v_heads * cfg.gdn_head_dim * cfg.gdn_head_dim],
                DType::F32,
            )?);
            conv_state.push(gpu.alloc_tensor(&[channels * (cfg.conv_kernel - 1)], DType::F32)?);
        }
        let inner = cfg.gdn_inner();
        let kw = cfg.gdn_key_width();
        let f = |gpu: &mut Gpu, n: usize| gpu.alloc_tensor(&[n], DType::F32);
        let tile = rdna_compute::attention::q8_flash_tile_size(
            &gpu.arch,
            cfg.n_heads,
            cfg.n_kv_heads,
            cfg.head_dim,
            max_seq,
        );
        let max_tiles = max_seq.div_ceil(tile);
        let s = Scratch {
            x: f(gpu, cfg.dim)?,
            xn: f(gpu, cfg.dim)?,
            act_dim: Ptq1Act::new(gpu, cfg.dim)?,
            act_inner: Ptq1Act::new(gpu, inner)?,
            act_ffn: Ptq1Act::new(gpu, cfg.ffn_dim)?,
            qkv: f(gpu, 2 * kw + inner)?,
            z: f(gpu, inner)?,
            ab: f(gpu, 2 * cfg.gdn_v_heads)?,
            q_raw: f(gpu, kw)?,
            k_raw: f(gpu, kw)?,
            v: f(gpu, inner)?,
            mixer_out: f(gpu, inner)?,
            qfull: f(gpu, 2 * cfg.n_heads * cfg.head_dim)?,
            q: f(gpu, cfg.n_heads * cfg.head_dim)?,
            gate: f(gpu, cfg.n_heads * cfg.head_dim)?,
            k: f(gpu, cfg.n_kv_heads * cfg.head_dim)?,
            kv_v: f(gpu, cfg.n_kv_heads * cfg.head_dim)?,
            partials: f(gpu, cfg.n_heads * max_tiles * (2 + cfg.head_dim))?,
            g: f(gpu, cfg.ffn_dim)?,
            u: f(gpu, cfg.ffn_dim)?,
            logits: f(gpu, cfg.vocab_size)?,
            pos: f(gpu, 1)?,
            token: f(gpu, 1)?,
        };
        let mut st = Self {
            max_seq,
            n_tokens: 0,
            k_cache,
            v_cache,
            gdn_state,
            conv_state,
            s,
            graph: if hipfire_config::developer_var("HIPFIRE_BONSAI_GRAPH").as_deref() == Ok("0") {
                GraphPhase::Off
            } else {
                GraphPhase::Cold
            },
            sync: Ptq1Sync::new(gpu, 4 * cfg.n_layers + 1)?,
        };
        st.reset(gpu)?;
        Ok(st)
    }

    /// Forget the session: zero the recurrent state and the conv rings. The KV
    /// rows past `n_tokens` are never read, so they are left as they are.
    pub fn reset(&mut self, gpu: &mut Gpu) -> HipResult<()> {
        for t in self.gdn_state.iter().chain(self.conv_state.iter()) {
            gpu.hip.memset(&t.buf, 0, t.buf.size())?;
        }
        self.n_tokens = 0;
        Ok(())
    }

    pub fn free_gpu(self, gpu: &mut Gpu) {
        let s = self.s;
        let _ = self.sync.free(gpu);
        let _ = s.act_dim.free(gpu);
        let _ = s.act_inner.free(gpu);
        let _ = s.act_ffn.free(gpu);
        let tensors = [
            s.x,
            s.xn,
            s.qkv,
            s.z,
            s.ab,
            s.q_raw,
            s.k_raw,
            s.v,
            s.mixer_out,
            s.qfull,
            s.q,
            s.gate,
            s.k,
            s.kv_v,
            s.partials,
            s.g,
            s.u,
            s.logits,
            s.pos,
            s.token,
        ];
        for t in tensors
            .into_iter()
            .chain(self.k_cache)
            .chain(self.v_cache)
            .chain(self.gdn_state)
            .chain(self.conv_state)
        {
            let _ = gpu.free_tensor(t);
        }
    }
}
