// SPDX-License-Identifier: Apache-2.0
// hipfire — see LICENSE and NOTICE in the project root.

//! Load a Ternary Bonsai 2 PTQ1_0 GGUF, prefill a prompt, greedy-decode and
//! report both rates. The prompt goes through the batched prefill
//! (`BONSAI_PREFILL=step` feeds it token by token through the decode step
//! instead); an untimed prefill of the same prompt compiles its kernels first.
//! `BONSAI_REPLAYS=<n>` then also times `n` back-to-back replays of the
//! captured decode step: the GPU-side rate, without the per-token host work.
//!
//!   cargo run --release -p hipfire-arch-bonsai --example bonsai_bench -- \
//!       <model.gguf> "<prompt>" [max_new_tokens]

use hipfire_arch_bonsai::prefill::{self, PrefillScratch};
use hipfire_arch_bonsai::{forward, BonsaiConfig, BonsaiState, BonsaiWeights};
use hipfire_runtime::hfq::HfqFile;
use hipfire_runtime::tokenizer::Tokenizer;
use rdna_compute::Gpu;
use std::io::Write;
use std::time::Instant;

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        return Err("usage: bonsai_bench <model.gguf> <prompt> [max_new_tokens]".into());
    }
    let max_new: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(128);
    let mut gpu = Gpu::init().map_err(|e| format!("gpu init: {e:?}"))?;
    let t0 = Instant::now();
    let hfq = HfqFile::open_gguf(std::path::Path::new(&args[1])).map_err(|e| e.to_string())?;
    let cfg = BonsaiConfig::from_metadata_json(&hfq.metadata_json)?;
    let tok = Tokenizer::from_hfq_metadata(&hfq.metadata_json)
        .map_err(|e| format!("tokenizer: {e:?}"))?;
    let weights = BonsaiWeights::load(&hfq, &cfg, &mut gpu)?;
    let mut state = BonsaiState::new(&mut gpu, &cfg, 4096).map_err(|e| format!("state: {e:?}"))?;
    eprintln!(
        "loaded in {:.1} s ({} layers, arch {})",
        t0.elapsed().as_secs_f64(),
        cfg.n_layers,
        gpu.arch
    );

    let text = format!(
        "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
        args[2]
    );
    let prompt = tok.encode(&text);
    let im_end = tok.special_token_id("<|im_end|>");
    let stepwise = std::env::var("BONSAI_PREFILL").as_deref() == Ok("step");
    let ps = PrefillScratch::new(&mut gpu, &cfg).map_err(|e| format!("{e:?}"))?;
    if !stepwise {
        // The kernels a prefill uses depend on its length (token tile,
        // attention route): warm with the prompt itself.
        prefill::prefill(&mut gpu, &cfg, &weights, &mut state, &ps, &prompt)
            .map_err(|e| format!("prefill warm-up: {e:?}"))?;
        gpu.hip.device_synchronize().map_err(|e| format!("{e:?}"))?;
        state.reset(&mut gpu).map_err(|e| format!("{e:?}"))?;
    }
    let t1 = Instant::now();
    if stepwise {
        for (i, &t) in prompt.iter().enumerate() {
            forward::decode_step(&mut gpu, &cfg, &weights, &mut state, t, i)
                .map_err(|e| format!("prefill: {e:?}"))?;
        }
    } else {
        prefill::prefill(&mut gpu, &cfg, &weights, &mut state, &ps, &prompt)
            .map_err(|e| format!("prefill: {e:?}"))?;
    }
    let mut next = gpu
        .argmax_f32(&state.s.logits, cfg.vocab_size)
        .map_err(|e| format!("{e:?}"))?;
    let prefill_s = t1.elapsed().as_secs_f64();

    let mut out = Vec::new();
    let mut printed = 0usize;
    let t2 = Instant::now();
    let mut steps = 0usize;
    for _ in 0..max_new {
        if Some(next) == im_end || next == cfg.eos_token {
            break;
        }
        out.push(next);
        let s = tok.decode(&out);
        print!("{}", &s[printed.min(s.len())..]);
        printed = s.len();
        std::io::stdout().flush().ok();
        let pos = prompt.len() + out.len() - 1;
        forward::decode_step(&mut gpu, &cfg, &weights, &mut state, next, pos)
            .map_err(|e| format!("decode: {e:?}"))?;
        next = gpu
            .argmax_f32(&state.s.logits, cfg.vocab_size)
            .map_err(|e| format!("{e:?}"))?;
        steps += 1;
    }
    let decode_s = t2.elapsed().as_secs_f64();
    println!();
    eprintln!(
        "prompt {} tok in {:.2} s ({:.1} tok/s) | decode {} tok in {:.2} s = {:.1} tok/s",
        prompt.len(),
        prefill_s,
        prompt.len() as f64 / prefill_s,
        steps,
        decode_s,
        steps as f64 / decode_s
    );
    if let Some(n) = std::env::var("BONSAI_REPLAYS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
    {
        // GPU-side step rate: replay the captured step `n` times back to back
        // (same token and position), with no host copy or readback between
        // replays, timed by the host clock. hipEvent timings on this stack
        // were not trustworthy (they reported above-peak bandwidth).
        if state.graph != hipfire_arch_bonsai::state::GraphPhase::Captured {
            return Err(
                "BONSAI_REPLAYS needs a captured graph (generate at least 3 tokens)".into(),
            );
        }
        gpu.hip.device_synchronize().map_err(|e| format!("{e:?}"))?;
        let t = Instant::now();
        for _ in 0..n {
            gpu.graphs
                .graph_launch(&gpu.hip, gpu.device_id, gpu.active_stream.as_ref().unwrap())
                .map_err(|e| format!("{e:?}"))?;
        }
        gpu.hip.device_synchronize().map_err(|e| format!("{e:?}"))?;
        let s = t.elapsed().as_secs_f64();
        eprintln!(
            "{n} graph replays in {s:.3} s = {:.1} steps/s",
            n as f64 / s
        );
    }
    ps.free_gpu(&mut gpu);
    state.free_gpu(&mut gpu);
    weights.free_gpu(&mut gpu);
    Ok(())
}
