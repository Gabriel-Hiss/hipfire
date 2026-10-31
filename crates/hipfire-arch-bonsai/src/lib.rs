// SPDX-License-Identifier: Apache-2.0
// hipfire — see LICENSE and NOTICE in the project root.

//! PrismML Ternary Bonsai 2 served from its llama.cpp GGUF (PTQ1_0).
//!
//! The model is Qwen3.8-27B's hybrid stack (48 gated-delta-net layers, 16
//! gated full-attention layers, SwiGLU) with every large projection ternary
//! at group 128 and folded with a blockwise Hadamard rotation. Weights are
//! used in the GGUF block layout, byte for byte; the activations take the
//! matching transform (`rdna_compute::ptq1`). The decode arithmetic is proven
//! equal to llama.cpp's PTQ1_0 decoder in `lean/Ptq1`.

pub mod config;
pub mod forward;
pub mod prefill;
pub mod state;
pub mod weights;

pub use config::BonsaiConfig;
pub use state::BonsaiState;
pub use weights::BonsaiWeights;

pub const ARCH_ID: u32 = hipfire_runtime::arch_mapping::PRISM_BONSAI_ARCH_ID;
