// SPDX-License-Identifier: Apache-2.0
// hipfire — see LICENSE and NOTICE in the project root.

//! One decode step, mirroring llama.cpp's `llama_model_qwen35::graph` with the
//! Prism Hadamard transforms applied where `build_lora_mm` applies them.
//!
//! Per layer:
//!   x ─ rmsnorm ─ [H·D] ─ mixer ─ +x ─ rmsnorm ─ [H·D] ─ gate/up ─ silu·mul ─ [H·D] ─ down ─ +x
//! The bracketed transform and the q8 quantization of the activation run inside
//! the GEMV launches (see `decode_body`); the residual adds ride in the GEMV
//! row writes.

use crate::config::BonsaiConfig;
use crate::state::{BonsaiState, GraphPhase};
use crate::weights::{BonsaiWeights, Mixer};
use hip_bridge::HipResult;
use rdna_compute::ptq1::{BonsaiGdnStage, Ptq1Chain, Ptq1Prep, Ptq1PrepStage, Ptq1Seg};
use rdna_compute::Gpu;

/// Run `token` at position `pos` through the model; the logits stay in
/// `state.s.logits`.
///
/// Token and position reach the kernels through device buffers, so the whole
/// step is position-agnostic and replays as one hipGraph: the first call runs
/// direct (it JIT-compiles every kernel), the second captures, later calls
/// replay. The graph is bound to this state's buffers, which never move.
pub fn decode_step(
    gpu: &mut Gpu,
    cfg: &BonsaiConfig,
    w: &BonsaiWeights,
    st: &mut BonsaiState,
    token: u32,
    pos: usize,
) -> HipResult<()> {
    if pos >= st.max_seq {
        return Err(hip_bridge::HipError::new(
            0,
            &format!(
                "bonsai: position {pos} is past the KV capacity {}",
                st.max_seq
            ),
        ));
    }
    if gpu.active_stream.is_none() {
        gpu.active_stream = Some(gpu.hip.stream_create()?);
    }
    gpu.hip
        .memcpy_htod(&st.s.token.buf, &(token as i32).to_le_bytes())?;
    gpu.hip
        .memcpy_htod(&st.s.pos.buf, &(pos as i32).to_le_bytes())?;
    // Device code outside the step can drop the captured graph (the prefill
    // attention does when it grows its scratch): capture it again.
    if st.graph == GraphPhase::Captured && gpu.graphs.graph_exec.is_none() {
        st.graph = GraphPhase::Warm;
    }
    match st.graph {
        GraphPhase::Off | GraphPhase::Cold => {
            decode_body(gpu, cfg, w, st, pos)?;
            if st.graph == GraphPhase::Cold {
                st.graph = GraphPhase::Warm;
            }
        }
        GraphPhase::Warm => {
            let stream = gpu.active_stream.as_ref().unwrap();
            gpu.graphs.drop_captured_graph(&gpu.hip, gpu.device_id);
            gpu.graphs
                .begin_graph_capture(&gpu.hip, gpu.device_id, stream)?;
            if let Err(e) = decode_body(gpu, cfg, w, st, pos) {
                let stream = gpu.active_stream.as_ref().unwrap();
                gpu.graphs
                    .abort_graph_capture(&gpu.hip, gpu.device_id, stream);
                st.graph = GraphPhase::Off;
                return Err(e);
            }
            let stream = gpu.active_stream.as_ref().unwrap();
            gpu.graphs
                .end_graph_capture(&gpu.hip, gpu.device_id, stream)?;
            gpu.graphs.graph_launch(
                &gpu.hip,
                gpu.device_id,
                gpu.active_stream.as_ref().unwrap(),
            )?;
            st.graph = GraphPhase::Captured;
        }
        GraphPhase::Captured => {
            gpu.graphs.graph_launch(
                &gpu.hip,
                gpu.device_id,
                gpu.active_stream.as_ref().unwrap(),
            )?;
        }
    }
    st.n_tokens = pos + 1;
    Ok(())
}

/// Every kernel of one step. Reads the token and position from device
/// buffers only; `pos` sizes the attention scan outside graph capture.
///
/// Every GEMV launch also runs the latency-bound work that produces its input
/// (activation prep, the delta-net conv and recurrence) as earlier stages of the
/// same launch, which saves those launches and the gaps between them.
fn decode_body(
    gpu: &mut Gpu,
    cfg: &BonsaiConfig,
    w: &BonsaiWeights,
    st: &BonsaiState,
    pos: usize,
) -> HipResult<()> {
    let s = &st.s;
    let eps = cfg.norm_eps;
    let dim = cfg.dim;
    let inner = cfg.gdn_inner();
    let sync = Some(&st.sync);
    let prep = |x, op, signs, vout| {
        Some(Ptq1PrepStage {
            x,
            op,
            signs,
            vout,
            eps,
        })
    };
    let rms = |weight| Ptq1Prep::RmsNorm { weight };
    st.sync.begin(gpu)?;
    gpu.ptq1_embed(&w.token_embd, &s.token.buf, &w.signs_dim, &s.x, dim)?;

    let (mut i_attn, mut i_gdn) = (0usize, 0usize);
    for layer in &w.layers {
        let norm = rms(&layer.attn_norm);
        match &layer.mixer {
            Mixer::Gdn(g) => {
                let nv = cfg.gdn_v_heads;
                gpu.ptq1_gemv(
                    &[
                        Ptq1Seg {
                            w: &g.wqkv,
                            y: &s.qkv,
                            rows: 2 * cfg.gdn_key_width() + inner,
                        },
                        Ptq1Seg {
                            w: &g.wz,
                            y: &s.z,
                            rows: inner,
                        },
                    ],
                    &s.act_dim,
                    dim,
                    false,
                    &Ptq1Chain {
                        bf16: Some((&g.w_ab, &s.ab, 2 * nv, &s.xn)),
                        prep: prep(&s.x, norm, &w.signs_dim, Some(&s.xn)),
                        gdn: None,
                        sync,
                    },
                )?;
                gpu.ptq1_gemv(
                    &[Ptq1Seg {
                        w: &g.wo,
                        y: &s.x,
                        rows: dim,
                    }],
                    &s.act_inner,
                    inner,
                    true,
                    &Ptq1Chain {
                        bf16: None,
                        prep: prep(
                            &s.mixer_out,
                            Ptq1Prep::GatedHeadNorm {
                                z: &s.z,
                                weight: &g.norm,
                            },
                            &w.signs_inner,
                            None,
                        ),
                        gdn: Some(BonsaiGdnStage {
                            qkv: &s.qkv,
                            conv_w: &g.conv,
                            conv_state: &st.conv_state[i_gdn],
                            q: &s.q_raw,
                            k: &s.k_raw,
                            v: &s.v,
                            ab: &s.ab,
                            dt_bias: &g.dt_bias,
                            ssm_a: &g.ssm_a,
                            state: &st.gdn_state[i_gdn],
                            n_k: cfg.gdn_k_heads,
                            n_v: nv,
                        }),
                        sync,
                    },
                )?;
                i_gdn += 1;
            }
            Mixer::Attn(a) => {
                let kv_rows = cfg.n_kv_heads * cfg.head_dim;
                gpu.ptq1_gemv(
                    &[
                        Ptq1Seg {
                            w: &a.wq,
                            y: &s.qfull,
                            rows: 2 * cfg.n_heads * cfg.head_dim,
                        },
                        Ptq1Seg {
                            w: &a.wk,
                            y: &s.k,
                            rows: kv_rows,
                        },
                        Ptq1Seg {
                            w: &a.wv,
                            y: &s.kv_v,
                            rows: kv_rows,
                        },
                    ],
                    &s.act_dim,
                    dim,
                    false,
                    &Ptq1Chain {
                        prep: prep(&s.x, norm, &w.signs_dim, None),
                        sync,
                        ..Default::default()
                    },
                )?;
                gpu.bonsai_attn_qk(
                    &s.qfull,
                    &s.q,
                    &s.gate,
                    &s.k,
                    &a.q_norm,
                    &a.k_norm,
                    &s.pos.buf,
                    cfg.n_heads,
                    cfg.n_kv_heads,
                    cfg.n_rot,
                    cfg.rope_base,
                    eps,
                )?;
                gpu.kv_cache_write_q8_0(
                    &st.k_cache[i_attn],
                    &s.k,
                    &s.pos.buf,
                    cfg.n_kv_heads,
                    cfg.head_dim,
                )?;
                gpu.kv_cache_write_q8_0(
                    &st.v_cache[i_attn],
                    &s.kv_v,
                    &s.pos.buf,
                    cfg.n_kv_heads,
                    cfg.head_dim,
                )?;
                gpu.attention_flash_q8_0(
                    &s.q,
                    &st.k_cache[i_attn],
                    &st.v_cache[i_attn],
                    &s.mixer_out,
                    &s.pos.buf,
                    pos + 1,
                    cfg.n_heads,
                    cfg.n_kv_heads,
                    cfg.head_dim,
                    st.max_seq,
                    &s.partials,
                )?;
                gpu.ptq1_gemv(
                    &[Ptq1Seg {
                        w: &a.wo,
                        y: &s.x,
                        rows: dim,
                    }],
                    &s.act_inner,
                    inner,
                    true,
                    &Ptq1Chain {
                        prep: prep(
                            &s.mixer_out,
                            Ptq1Prep::SigmoidGate { gate: &s.gate },
                            &w.signs_inner,
                            None,
                        ),
                        sync,
                        ..Default::default()
                    },
                )?;
                i_attn += 1;
            }
        }
        gpu.ptq1_gemv(
            &[
                Ptq1Seg {
                    w: &layer.w_gate,
                    y: &s.g,
                    rows: cfg.ffn_dim,
                },
                Ptq1Seg {
                    w: &layer.w_up,
                    y: &s.u,
                    rows: cfg.ffn_dim,
                },
            ],
            &s.act_dim,
            dim,
            false,
            &Ptq1Chain {
                prep: prep(&s.x, rms(&layer.post_norm), &w.signs_dim, None),
                sync,
                ..Default::default()
            },
        )?;
        gpu.ptq1_gemv(
            &[Ptq1Seg {
                w: &layer.w_down,
                y: &s.x,
                rows: dim,
            }],
            &s.act_ffn,
            cfg.ffn_dim,
            true,
            &Ptq1Chain {
                prep: prep(&s.g, Ptq1Prep::SwiGlu { up: &s.u }, &w.signs_ffn, None),
                sync,
                ..Default::default()
            },
        )?;
    }
    gpu.ptq1_gemv(
        &[Ptq1Seg {
            w: &w.output,
            y: &s.logits,
            rows: cfg.vocab_size,
        }],
        &s.act_dim,
        dim,
        false,
        &Ptq1Chain {
            prep: prep(&s.x, rms(&w.output_norm), &w.signs_dim, None),
            sync,
            ..Default::default()
        },
    )?;
    Ok(())
}
