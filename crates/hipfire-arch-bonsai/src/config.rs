// SPDX-License-Identifier: Apache-2.0
// hipfire — see LICENSE and NOTICE in the project root.

//! Model shape and the Prism Hadamard contract, read from the GGUF metadata
//! (`gguf_meta` in the source's metadata JSON).

use serde_json::Value;

#[derive(Clone, Debug)]
pub struct BonsaiConfig {
    pub dim: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub ffn_dim: usize,
    pub vocab_size: usize,
    pub norm_eps: f32,
    pub rope_base: f32,
    pub n_rot: usize,
    pub full_attention_interval: usize,
    /// Gated delta net: key heads, value heads, key/value head width.
    pub gdn_k_heads: usize,
    pub gdn_v_heads: usize,
    pub gdn_head_dim: usize,
    pub conv_kernel: usize,
    pub context_length: usize,
    pub bos_token: u32,
    pub eos_token: u32,
    /// Hadamard block width and the explicit ±1 sign vectors keyed by width.
    pub hadamard_block: usize,
    pub signs: Vec<(usize, Vec<f32>)>,
}

fn meta_u(m: &Value, key: &str) -> Result<usize, String> {
    m.get(key)
        .and_then(Value::as_u64)
        .map(|v| v as usize)
        .ok_or_else(|| format!("bonsai: GGUF metadata key '{key}' missing or not an integer"))
}

fn meta_f(m: &Value, key: &str) -> Result<f32, String> {
    m.get(key)
        .and_then(Value::as_f64)
        .map(|v| v as f32)
        .ok_or_else(|| format!("bonsai: GGUF metadata key '{key}' missing or not a number"))
}

fn meta_s<'a>(m: &'a Value, key: &str) -> Result<&'a str, String> {
    m.get(key)
        .and_then(Value::as_str)
        .ok_or_else(|| format!("bonsai: GGUF metadata key '{key}' missing or not a string"))
}

impl BonsaiConfig {
    /// Parse the source metadata JSON written by `HfqFile::open_gguf`.
    /// Fails closed on any Hadamard contract this runtime does not implement.
    pub fn from_metadata_json(metadata_json: &str) -> Result<Self, String> {
        let root: Value = serde_json::from_str(metadata_json)
            .map_err(|e| format!("bonsai: metadata JSON: {e}"))?;
        let m = root
            .get("gguf_meta")
            .ok_or("bonsai: metadata has no gguf_meta (not a GGUF source)")?;
        if meta_s(m, "general.architecture")? != "qwen35" {
            return Err("bonsai: general.architecture is not qwen35".into());
        }
        let version = meta_u(m, "prism.hadamard.version")?;
        if version != 1 {
            return Err(format!(
                "bonsai: prism.hadamard.version {version} (tied output head) is not implemented; this runtime serves version 1"
            ));
        }
        if meta_s(m, "prism.hadamard.transform")? != "normalized-sylvester-walsh-hadamard"
            || meta_s(m, "prism.hadamard.axis")? != "input-last-dimension"
            || meta_s(m, "prism.hadamard.sign_mode")? != "explicit"
        {
            return Err("bonsai: unsupported prism.hadamard transform/axis/sign_mode".into());
        }
        if !m
            .get("prism.hadamard.gdn_v_grouped")
            .and_then(Value::as_bool)
            .unwrap_or(false)
        {
            return Err("bonsai: expected prism.hadamard.gdn_v_grouped = true".into());
        }
        let hadamard_block = meta_u(m, "prism.hadamard.block_size")?;
        if hadamard_block != 1024 {
            return Err(format!(
                "bonsai: Hadamard block {hadamard_block} != 1024 is not implemented"
            ));
        }
        let widths: Vec<usize> = m
            .get("prism.hadamard.sign_widths")
            .and_then(Value::as_array)
            .ok_or("bonsai: prism.hadamard.sign_widths missing")?
            .iter()
            .map(|v| {
                v.as_u64()
                    .map(|x| x as usize)
                    .ok_or("bonsai: bad sign width")
            })
            .collect::<Result<_, _>>()?;
        let values = m
            .get("prism.hadamard.sign_values")
            .and_then(Value::as_array)
            .ok_or("bonsai: prism.hadamard.sign_values missing")?;
        let mut signs = Vec::new();
        let mut off = 0;
        for &w in &widths {
            if w % hadamard_block != 0 || off + w > values.len() {
                return Err(format!("bonsai: invalid Hadamard sign width {w}"));
            }
            let v: Vec<f32> = values[off..off + w]
                .iter()
                .map(|s| match s.as_i64() {
                    Some(1) => Ok(1.0),
                    Some(-1) => Ok(-1.0),
                    _ => Err("bonsai: Hadamard sign values must be ±1".to_string()),
                })
                .collect::<Result<_, _>>()?;
            signs.push((w, v));
            off += w;
        }
        if off != values.len() {
            return Err("bonsai: prism.hadamard.sign_values length mismatch".into());
        }
        let p = "qwen35";
        let cfg = Self {
            dim: meta_u(m, &format!("{p}.embedding_length"))?,
            n_layers: meta_u(m, &format!("{p}.block_count"))?,
            n_heads: meta_u(m, &format!("{p}.attention.head_count"))?,
            n_kv_heads: meta_u(m, &format!("{p}.attention.head_count_kv"))?,
            head_dim: meta_u(m, &format!("{p}.attention.key_length"))?,
            ffn_dim: meta_u(m, &format!("{p}.feed_forward_length"))?,
            vocab_size: m
                .get("tokenizer.ggml.tokens")
                .and_then(Value::as_array)
                .map(|a| a.len())
                .ok_or("bonsai: tokenizer.ggml.tokens missing")?,
            norm_eps: meta_f(m, &format!("{p}.attention.layer_norm_rms_epsilon"))?,
            rope_base: meta_f(m, &format!("{p}.rope.freq_base"))?,
            n_rot: meta_u(m, &format!("{p}.rope.dimension_count"))?,
            full_attention_interval: meta_u(m, &format!("{p}.full_attention_interval"))?,
            gdn_k_heads: meta_u(m, &format!("{p}.ssm.group_count"))?,
            gdn_v_heads: meta_u(m, &format!("{p}.ssm.time_step_rank"))?,
            gdn_head_dim: meta_u(m, &format!("{p}.ssm.state_size"))?,
            conv_kernel: meta_u(m, &format!("{p}.ssm.conv_kernel"))?,
            context_length: meta_u(m, &format!("{p}.context_length"))?,
            bos_token: meta_u(m, "tokenizer.ggml.bos_token_id")? as u32,
            eos_token: meta_u(m, "tokenizer.ggml.eos_token_id")? as u32,
            hadamard_block,
            signs,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    fn validate(&self) -> Result<(), String> {
        let inner = self.gdn_v_heads * self.gdn_head_dim;
        let checks = [
            (self.head_dim == 256, "attention head width 256"),
            (self.n_rot == 64, "64 rotary dims"),
            (self.gdn_head_dim == 128, "delta-net head width 128"),
            (self.conv_kernel == 4, "conv kernel 4"),
            (
                self.gdn_v_heads % self.gdn_k_heads == 0,
                "value heads a multiple of key heads",
            ),
            (
                self.dim % self.hadamard_block == 0,
                "hidden size a multiple of 1024",
            ),
            (
                inner % self.hadamard_block == 0,
                "delta-net width a multiple of 1024",
            ),
            (
                self.ffn_dim % self.hadamard_block == 0,
                "FFN width a multiple of 1024",
            ),
            (
                self.n_heads * self.head_dim == inner,
                "attention output width equal to delta-net width",
            ),
        ];
        for (ok, what) in checks {
            if !ok {
                return Err(format!(
                    "bonsai: model shape outside this runtime: expected {what}"
                ));
            }
        }
        for w in [self.dim, inner, self.ffn_dim] {
            if self.signs_for(w).is_none() {
                return Err(format!("bonsai: no Hadamard sign vector for width {w}"));
            }
        }
        Ok(())
    }

    pub fn signs_for(&self, width: usize) -> Option<&[f32]> {
        self.signs
            .iter()
            .find(|(w, _)| *w == width)
            .map(|(_, v)| v.as_slice())
    }

    /// llama.cpp `is_recr`: every `full_attention_interval`-th layer attends.
    pub fn is_full_attention(&self, layer: usize) -> bool {
        (layer + 1) % self.full_attention_interval == 0
    }

    pub fn gdn_inner(&self) -> usize {
        self.gdn_v_heads * self.gdn_head_dim
    }

    pub fn gdn_key_width(&self) -> usize {
        self.gdn_k_heads * self.gdn_head_dim
    }
}
