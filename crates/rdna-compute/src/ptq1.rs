// SPDX-License-Identifier: Apache-2.0
// hipfire — see LICENSE and NOTICE in the project root.

//! PTQ1_0 (PrismML ternary, group 128) decode path.
//!
//! The weights stay in the GGUF block layout (28 B per 128 weights). A folded
//! weight reads its input through the Prism Hadamard transform, which the prep
//! stage of [`Gpu::ptq1_gemv`] applies while quantizing the activation to q8.
//! The GEMV decodes digit planes instead of llama.cpp's remainder recurrence;
//! the equivalence and the int32 bounds are proven in `lean/Ptq1`.
//!
//! A GEMV launch also runs the latency-bound kernels that produce its input
//! (delta-net conv and recurrence, activation prep) as earlier stages of the
//! same launch, synchronized through [`Ptq1Sync`] counters; the GEMV rows
//! start streaming their weights while those stages run.

use crate::dispatch::{DType, Gpu, GpuTensor};
use crate::kernels;
use hip_bridge::{DeviceBuffer, HipResult};
use std::cell::Cell;
use std::ffi::c_void;

const MODULE: &str = "ptq1";
/// Bytes of one PTQ1_0 block of 128 weights.
pub const PTQ1_BLOCK_BYTES: usize = 28;
/// Width of the Prism Hadamard blocks this module transforms.
pub const PTQ1_HADAMARD_BLOCK: usize = 1024;
/// Rows of one delta-net value head each wave of the recurrence owns
/// (`GDN_ROWS` in ptq1.hip).
const GDN_ROWS: usize = 8;
/// Leading weight bytes a launch with a prep stage reads into L2 / Infinity
/// Cache while the GEMV rows wait for the prep. Graph replay on gfx1100: 0 MB
/// 65.7 steps/s, 1 MB 66.7, 2 MB 67.7, 3 MB 66.8.
const PREFETCH_BYTES: usize = 2 << 20;
/// Bytes one prefetch workgroup reads (`PTQ1_PREFETCH_CHUNK` in ptq1.hip).
const PREFETCH_CHUNK: usize = 256 * 16 * 8;

/// One activation in the form every PTQ1_0 GEMV consumes: int8 values, one f32
/// scale and one exact i32 sum per 32 elements.
pub struct Ptq1Act {
    pub q: GpuTensor,
    pub d: GpuTensor,
    pub s: GpuTensor,
    pub len: usize,
}

impl Ptq1Act {
    pub fn new(gpu: &mut Gpu, len: usize) -> HipResult<Self> {
        assert_eq!(
            len % PTQ1_HADAMARD_BLOCK,
            0,
            "PTQ1 activation length {len} is not a multiple of 1024"
        );
        Ok(Self {
            q: gpu.alloc_tensor(&[len], DType::Raw)?,
            d: gpu.alloc_tensor(&[len / 32], DType::F32)?,
            s: gpu.alloc_tensor(&[len / 32], DType::F32)?,
            len,
        })
    }

    pub fn free(self, gpu: &mut Gpu) -> HipResult<()> {
        gpu.free_tensor(self.q)?;
        gpu.free_tensor(self.d)?;
        gpu.free_tensor(self.s)
    }
}

/// What the prep stage computes before the signs and the transform.
#[derive(Clone, Copy)]
pub enum Ptq1Prep<'a> {
    /// RMS norm over the whole vector, times `weight`.
    RmsNorm { weight: &'a GpuTensor },
    /// `silu(x) * up`.
    SwiGlu { up: &'a GpuTensor },
    /// RMS norm per 128-wide head times `weight[i % 128]`, times `silu(z)`.
    GatedHeadNorm {
        z: &'a GpuTensor,
        weight: &'a GpuTensor,
    },
    /// `x * sigmoid(gate)`.
    SigmoidGate { gate: &'a GpuTensor },
}

impl Ptq1Prep<'_> {
    /// `(mode, x2, weight)` kernel arguments of the prep code (`ptq1.hip`).
    pub(crate) fn kernel_args(&self) -> (i32, *mut c_void, *mut c_void) {
        match *self {
            Ptq1Prep::RmsNorm { weight } => (1, null(), weight.buf.as_ptr()),
            Ptq1Prep::SwiGlu { up } => (2, up.buf.as_ptr(), null()),
            Ptq1Prep::GatedHeadNorm { z, weight } => (3, z.buf.as_ptr(), weight.buf.as_ptr()),
            Ptq1Prep::SigmoidGate { gate } => (4, gate.buf.as_ptr(), null()),
        }
    }
}

/// Prep stage of a chained GEMV launch: `op` over `x`, times `signs`, the
/// normalized Hadamard transform per 1024 block, then q8 into the GEMV's
/// activation. `vout` receives the value before the signs: the input of
/// projections that are not Hadamard-folded (the bf16 rows).
pub struct Ptq1PrepStage<'a> {
    pub x: &'a GpuTensor,
    pub op: Ptq1Prep<'a>,
    pub signs: &'a GpuTensor,
    pub vout: Option<&'a GpuTensor>,
    pub eps: f32,
}

/// Delta-net stages of a chained GEMV launch: causal conv4 + silu over the
/// `[q | k | v]` channels of `qkv` (ring `conv_state` updated in place),
/// l2-normalized `q` (scaled by `1/sqrt(128)`) and `k` per 128-wide key head;
/// then the recurrence over the fp32 `[head][128][128]` `state` with the gates
/// from the raw `ab = [alpha; beta]`, writing every head's 128 outputs to the
/// prep stage's input `x`.
pub struct BonsaiGdnStage<'a> {
    pub qkv: &'a GpuTensor,
    pub conv_w: &'a GpuTensor,
    pub conv_state: &'a GpuTensor,
    pub q: &'a GpuTensor,
    pub k: &'a GpuTensor,
    pub v: &'a GpuTensor,
    pub ab: &'a GpuTensor,
    pub dt_bias: &'a GpuTensor,
    pub ssm_a: &'a GpuTensor,
    pub state: &'a GpuTensor,
    pub n_k: usize,
    pub n_v: usize,
}

/// One output of a GEMV launch: rows of `w` (PTQ1_0 bytes) into `y`.
pub struct Ptq1Seg<'a> {
    pub w: &'a GpuTensor,
    pub y: &'a GpuTensor,
    pub rows: usize,
}

/// Stages that run ahead of the GEMV rows in one [`Gpu::ptq1_gemv`] launch.
#[derive(Default)]
pub struct Ptq1Chain<'a> {
    /// bf16 rows `(w, y, rows, x)` against the f32 activation `x`; next to a
    /// prep stage, `x` must be the prep's `vout`.
    pub bf16: Option<(&'a GpuTensor, &'a GpuTensor, usize, &'a GpuTensor)>,
    pub prep: Option<Ptq1PrepStage<'a>>,
    /// Requires `prep` with [`Ptq1Prep::GatedHeadNorm`] over its output.
    pub gdn: Option<BonsaiGdnStage<'a>>,
    /// Counters for the stage hand-offs; required with `prep`.
    pub sync: Option<&'a Ptq1Sync>,
}

/// u32 stage counters per chained launch.
const SYNC_STRIDE: usize = 3;

/// Stage counters of the chained launches of one step, [`SYNC_STRIDE`] per
/// launch. [`Ptq1Sync::begin`] zeroes them on the active stream (a memset node
/// under graph capture); every chained launch after it takes the next set.
pub struct Ptq1Sync {
    buf: GpuTensor,
    launches: usize,
    next: Cell<usize>,
}

impl Ptq1Sync {
    pub fn new(gpu: &mut Gpu, launches: usize) -> HipResult<Self> {
        Ok(Self {
            buf: gpu.zeros(&[SYNC_STRIDE * launches], DType::F32)?,
            launches,
            next: Cell::new(0),
        })
    }

    pub fn begin(&self, gpu: &mut Gpu) -> HipResult<()> {
        self.next.set(0);
        let stream = gpu
            .active_stream
            .as_ref()
            .expect("Ptq1Sync::begin needs the active stream");
        gpu.hip
            .memset_async(&self.buf.buf, 0, self.buf.buf.size(), stream)
    }

    fn take(&self) -> *mut c_void {
        let i = self.next.get();
        assert!(
            i < self.launches,
            "Ptq1Sync: more than {} chained launches in one step",
            self.launches
        );
        self.next.set(i + 1);
        (self.buf.buf.as_ptr() as *mut u8).wrapping_add(i * SYNC_STRIDE * 4) as *mut c_void
    }

    pub fn free(self, gpu: &mut Gpu) -> HipResult<()> {
        gpu.free_tensor(self.buf)
    }
}

pub(crate) enum Karg {
    P(*mut c_void),
    I(i32),
    F(f32),
}

pub(crate) fn null() -> *mut c_void {
    std::ptr::null_mut()
}

impl Gpu {
    fn ptq1_launch(
        &mut self,
        func: &str,
        grid: [u32; 3],
        block: [u32; 3],
        args: &[Karg],
    ) -> HipResult<()> {
        self.ptq1_launch_in(MODULE, kernels::PTQ1_SRC, func, grid, block, 0, args)
    }

    /// Compile `func` from `src` (module `module`) on first use and launch it
    /// with `lds` bytes of dynamic LDS.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn ptq1_launch_in(
        &mut self,
        module: &str,
        src: &str,
        func: &str,
        grid: [u32; 3],
        block: [u32; 3],
        lds: u32,
        args: &[Karg],
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(module, src, func)?;
        // kernelParams entries point at 8-byte slots; i32/f32 occupy the low
        // half, which is what the runtime copies on a little-endian host.
        let mut slots: Vec<u64> = args
            .iter()
            .map(|a| match a {
                Karg::P(p) => *p as u64,
                Karg::I(i) => *i as u32 as u64,
                Karg::F(f) => f.to_bits() as u64,
            })
            .collect();
        let mut params: Vec<*mut c_void> = slots
            .iter_mut()
            .map(|s| s as *mut u64 as *mut c_void)
            .collect();
        self.launch_maybe_blob(func, grid, block, lds, &mut params, || {
            let mut b = hip_bridge::KernargBlob::new();
            for a in args {
                match a {
                    Karg::P(p) => b.push_ptr(*p),
                    Karg::I(i) => b.push_i32(*i),
                    Karg::F(f) => b.push_f32(*f),
                }
            }
            b
        })
    }

    /// `y_i = W_i · x` (or `y_i += W_i · x` with `accumulate`) for up to four
    /// PTQ1_0 matrices of `k` columns that share the activation `x`, after the
    /// stages in `chain`, all in one launch.
    pub fn ptq1_gemv(
        &mut self,
        segs: &[Ptq1Seg<'_>],
        x: &Ptq1Act,
        k: usize,
        accumulate: bool,
        chain: &Ptq1Chain<'_>,
    ) -> HipResult<()> {
        assert!(
            !segs.is_empty() && segs.len() <= 4,
            "ptq1_gemv takes 1..=4 segments"
        );
        assert_eq!(
            k, x.len,
            "ptq1_gemv: K {k} does not match the activation length {}",
            x.len
        );
        let mut w = [null(); 4];
        let mut y = [null(); 4];
        let mut m = [0i32; 4];
        let mut total = 0usize;
        for (i, s) in segs.iter().enumerate() {
            assert_eq!(
                s.w.buf.size(),
                s.rows * (k / 128) * PTQ1_BLOCK_BYTES,
                "ptq1_gemv: weight bytes do not match rows x K"
            );
            w[i] = s.w.buf.as_ptr();
            y[i] = s.y.buf.as_ptr();
            m[i] = s.rows as i32;
            total += s.rows;
        }
        // 16 lanes per row for every K (`ptq1_chain_l16`; the measurements
        // behind the choice sit next to its instantiation in ptq1.hip).
        let (func, lpr) = ("ptq1_chain_l16", 16usize);

        let (wb, yb, mb, xf) = match chain.bf16 {
            Some((wb, yb, rows, xf)) => {
                assert_eq!(
                    wb.buf.size(),
                    rows * k * 2,
                    "ptq1_gemv: bf16 bytes do not match rows x K"
                );
                assert_eq!(
                    k % (lpr * 32),
                    0,
                    "ptq1_gemv: bf16 rows need K % {} == 0",
                    lpr * 32
                );
                assert!(xf.numel() >= k);
                (wb.buf.as_ptr(), yb.buf.as_ptr(), rows, xf.buf.as_ptr())
            }
            None => (null(), null(), 0, null()),
        };
        let (mode, px, px2, pnw, signs, vout, eps) = match &chain.prep {
            Some(p) => {
                assert!(p.x.numel() >= k && p.signs.numel() >= k);
                let (mode, x2, nw) = p.op.kernel_args();
                let vout = p.vout.map_or(null(), |v| v.buf.as_ptr());
                (
                    mode,
                    p.x.buf.as_ptr(),
                    x2,
                    nw,
                    p.signs.buf.as_ptr(),
                    vout,
                    p.eps,
                )
            }
            None => (0, null(), null(), null(), null(), null(), 0.0),
        };
        assert!(
            xf.is_null() || mode == 0 || xf == vout,
            "ptq1_gemv: bf16 rows next to a prep stage read its vout"
        );
        let g = chain.gdn.as_ref();
        if let Some(g) = g {
            assert!(
                matches!(
                    chain.prep.as_ref().map(|p| p.op),
                    Some(Ptq1Prep::GatedHeadNorm { .. })
                ),
                "ptq1_gemv: the delta-net stages feed a gated head-norm prep"
            );
            assert_eq!(g.state.numel(), g.n_v * 128 * 128);
            assert_eq!(g.n_v % g.n_k, 0);
        }
        let sync = if mode != 0 {
            chain
                .sync
                .expect("ptq1_gemv: a prep stage needs Ptq1Sync counters")
                .take()
        } else {
            null()
        };
        // qkv, conv_w, conv_state, q, k, v, ab, dt_bias, ssm_a, state.
        let gp: [*mut c_void; 10] = match g {
            Some(g) => [
                g.qkv,
                g.conv_w,
                g.conv_state,
                g.q,
                g.k,
                g.v,
                g.ab,
                g.dt_bias,
                g.ssm_a,
                g.state,
            ]
            .map(|t| t.buf.as_ptr()),
            None => [null(); 10],
        };
        let (n_k, n_v) = g.map_or((0, 0), |g| (g.n_k, g.n_v));

        let n_pre = if n_v > 0 {
            (2 * n_k + n_v).div_ceil(8)
        } else {
            0
        };
        let n_rec = (n_v * 128 / GDN_ROWS).div_ceil(8);
        let n_prep = if mode != 0 {
            k / PTQ1_HADAMARD_BLOCK
        } else {
            0
        };
        let n_gemv = (total + mb).div_ceil(8 * (32 / lpr));
        let pf_bytes = if mode != 0 {
            PREFETCH_BYTES.min(segs[0].w.buf.size())
        } else {
            0
        };
        let n_pf = pf_bytes.div_ceil(PREFETCH_CHUNK);
        let grid = n_pre + n_rec + n_prep + n_pf + n_gemv;
        let args = [
            Karg::P(w[0]),
            Karg::P(w[1]),
            Karg::P(w[2]),
            Karg::P(w[3]),
            Karg::P(y[0]),
            Karg::P(y[1]),
            Karg::P(y[2]),
            Karg::P(y[3]),
            Karg::I(m[0]),
            Karg::I(m[1]),
            Karg::I(m[2]),
            Karg::I(m[3]),
            Karg::P(x.q.buf.as_ptr()),
            Karg::P(x.d.buf.as_ptr()),
            Karg::P(x.s.buf.as_ptr()),
            Karg::I(k as i32),
            Karg::I(accumulate as i32),
            Karg::P(wb),
            Karg::P(yb),
            Karg::I(mb as i32),
            Karg::I(mode),
            Karg::P(px),
            Karg::P(px2),
            Karg::P(pnw),
            Karg::P(signs),
            // One kernel slot: the prep's vout, which is also what bf16 rows
            // read; without a prep, the bf16 rows' activation.
            Karg::P(if vout.is_null() { xf } else { vout }),
            Karg::F(eps),
            Karg::P(gp[0]),
            Karg::P(gp[1]),
            Karg::P(gp[2]),
            Karg::P(gp[3]),
            Karg::P(gp[4]),
            Karg::P(gp[5]),
            Karg::P(gp[6]),
            Karg::P(gp[7]),
            Karg::P(gp[8]),
            Karg::P(gp[9]),
            Karg::I(n_k as i32),
            Karg::I(n_v as i32),
            Karg::I(pf_bytes as i32),
            Karg::P(sync),
        ];
        self.ptq1_launch(func, [grid as u32, 1, 1], [256, 1, 1], &args)
    }

    /// Row `token[0]` of a Hadamard-latent PTQ1_0 table with `k` columns,
    /// returned to the primal basis: `out = signs ⊙ H·row`.
    pub fn ptq1_embed(
        &mut self,
        table: &GpuTensor,
        token: &DeviceBuffer,
        signs: &GpuTensor,
        out: &GpuTensor,
        k: usize,
    ) -> HipResult<()> {
        assert_eq!(k % PTQ1_HADAMARD_BLOCK, 0);
        let args = [
            Karg::P(table.buf.as_ptr()),
            Karg::P(token.as_ptr()),
            Karg::P(signs.buf.as_ptr()),
            Karg::P(out.buf.as_ptr()),
            Karg::I(k as i32),
        ];
        self.ptq1_launch(
            "ptq1_embed",
            [(k / PTQ1_HADAMARD_BLOCK) as u32, 1, 1],
            [256, 1, 1],
            &args,
        )
    }

    /// Full-attention Q/K preparation for 256-wide heads: split `qfull`
    /// (`[q | gate]` per head) into normed+roped `q` and `gate`, norm and rope
    /// `k` in place. NEOX rope over the first `n_rot` dims at `pos_buf[0]`.
    #[allow(clippy::too_many_arguments)]
    pub fn bonsai_attn_qk(
        &mut self,
        qfull: &GpuTensor,
        q: &GpuTensor,
        gate: &GpuTensor,
        k: &GpuTensor,
        q_norm: &GpuTensor,
        k_norm: &GpuTensor,
        pos_buf: &DeviceBuffer,
        n_heads: usize,
        n_kv_heads: usize,
        n_rot: usize,
        theta_base: f32,
        eps: f32,
    ) -> HipResult<()> {
        assert_eq!(
            n_rot, 64,
            "bonsai_attn_qk implements the 64-dim rotary of Bonsai 2"
        );
        let args = [
            Karg::P(qfull.buf.as_ptr()),
            Karg::P(q.buf.as_ptr()),
            Karg::P(gate.buf.as_ptr()),
            Karg::P(k.buf.as_ptr()),
            Karg::P(q_norm.buf.as_ptr()),
            Karg::P(k_norm.buf.as_ptr()),
            Karg::P(pos_buf.as_ptr()),
            Karg::I(n_heads as i32),
            Karg::I(n_kv_heads as i32),
            Karg::I(n_rot as i32),
            Karg::F(theta_base),
            Karg::F(eps),
        ];
        self.ptq1_launch(
            "bonsai_attn_qk",
            [(n_heads + n_kv_heads) as u32, 1, 1],
            [32, 1, 1],
            &args,
        )
    }
}

/// Test references shared by the decode and prefill tests.
#[cfg(test)]
pub(crate) mod testutil {
    pub(crate) struct Rng(pub u64);
    impl Rng {
        pub fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        pub fn below(&mut self, n: u64) -> u64 {
            self.next() % n
        }
        pub fn unit(&mut self) -> f64 {
            (self.next() >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
        }
    }

    /// llama.cpp's PTQ1_0 decode of one 28-byte block into 128 trits in {-1, 0, 1}.
    pub(crate) fn llama_trits(block: &[u8]) -> [i32; 128] {
        const POW3: [u32; 5] = [1, 3, 9, 27, 81];
        let digit = |byte: u8, n: usize| {
            let q = (byte as u32 * POW3[n]) & 0xFF;
            ((q * 3) >> 8) as i32 - 1
        };
        let mut t = [0i32; 128];
        for m in 0..16 {
            for n in 0..5 {
                t[16 * n + m] = digit(block[m], n);
            }
        }
        for m in 16..24 {
            for n in 0..5 {
                t[80 + 8 * n + (m - 16)] = digit(block[m], n);
            }
        }
        for h in 0..2 {
            for n in 0..4 {
                t[120 + 2 * n + h] = digit(block[24 + h], n);
            }
        }
        t
    }

    /// `rows × k/128` random PTQ1_0 blocks: even blocks cycle every legal qs
    /// byte through every position, odd blocks are random; random qh and scales.
    pub(crate) fn random_blocks(rng: &mut Rng, rows: usize, k: usize) -> Vec<u8> {
        let mut w = vec![0u8; rows * k / 128 * super::PTQ1_BLOCK_BYTES];
        for (i, blk) in w.chunks_mut(super::PTQ1_BLOCK_BYTES).enumerate() {
            for (m, b) in blk[..24].iter_mut().enumerate() {
                *b = if i % 2 == 0 {
                    ((i * 24 + m) % 243) as u8
                } else {
                    rng.below(243) as u8
                };
            }
            blk[24] = rng.below(81) as u8;
            blk[25] = rng.below(81) as u8;
            let dw = half::f16::from_f64(rng.unit() * 0.05);
            blk[26..28].copy_from_slice(&dw.to_le_bytes());
        }
        w
    }
}

#[cfg(test)]
mod tests {
    //! GPU against independent CPU references. The GEMV reference decodes each
    //! weight with llama.cpp's remainder recurrence (`ggml-quants.c`,
    //! PTQ1_0), not the digit planes the kernel uses; the prep reference runs
    //! the norm, the Sylvester transform and the q8 rounding in f64.
    use super::testutil::{llama_trits, random_blocks, Rng};
    use super::*;

    fn try_gpu() -> Option<crate::gpu_test::TestGpu> {
        crate::gpu_test::init().ok()
    }

    fn upload_act(gpu: &mut Gpu, q: &[i8], d: &[f32], s: &[i32]) -> Ptq1Act {
        let qb: Vec<u8> = q.iter().map(|&v| v as u8).collect();
        let sb: Vec<u8> = s.iter().flat_map(|v| v.to_le_bytes()).collect();
        Ptq1Act {
            q: gpu.upload_raw(&qb, &[qb.len()]).unwrap(),
            d: gpu.upload_f32(d, &[d.len()]).unwrap(),
            s: gpu.upload_raw(&sb, &[s.len()]).unwrap(),
            len: q.len(),
        }
    }

    /// Every row of every segment, for the model's three K (5120, 6144 and
    /// 17408: 2.5, 3 and 8.5 blocks per lane, so lanes of one row run unequal
    /// loop counts), with and without accumulation, equals llama.cpp's
    /// dequantized dot product up to f32 summation order.
    #[test]
    fn gemv_matches_llama_cpp_decode() {
        let Some(mut gpu) = try_gpu() else {
            eprintln!("skip: no GPU");
            return;
        };
        let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
        for k in [5120usize, 6144, 17408] {
            let nb = k / 128;
            let seg_rows = [48usize, 32, 16];
            let rows: usize = seg_rows.iter().sum();
            let w = random_blocks(&mut rng, rows, k);
            let q: Vec<i8> = (0..k)
                .map(|_| (rng.below(255) as i32 - 127) as i8)
                .collect();
            let d: Vec<f32> = (0..k / 32)
                .map(|_| (0.001 + 0.05 * (rng.unit() + 1.0)) as f32)
                .collect();
            let s: Vec<i32> = q
                .chunks(32)
                .map(|c| c.iter().map(|&v| v as i32).sum())
                .collect();

            let mut reference = vec![0f64; rows];
            let mut magnitude = vec![0f64; rows];
            for r in 0..rows {
                for b in 0..nb {
                    let off = (r * nb + b) * PTQ1_BLOCK_BYTES;
                    let blk = &w[off..off + PTQ1_BLOCK_BYTES];
                    let t = llama_trits(blk);
                    let dw = half::f16::from_le_bytes([blk[26], blk[27]]).to_f64();
                    for sb in 0..4 {
                        let int: i64 = (0..32)
                            .map(|e| t[32 * sb + e] as i64 * q[b * 128 + 32 * sb + e] as i64)
                            .sum();
                        let term = dw * d[b * 4 + sb] as f64 * int as f64;
                        reference[r] += term;
                        magnitude[r] += term.abs();
                    }
                }
            }

            let act = upload_act(&mut gpu, &q, &d, &s);
            let mut wts = Vec::new();
            let mut ys = Vec::new();
            let mut start = 0;
            for &n in &seg_rows {
                let bytes = &w[start * nb * PTQ1_BLOCK_BYTES..(start + n) * nb * PTQ1_BLOCK_BYTES];
                wts.push(gpu.upload_raw(bytes, &[bytes.len()]).unwrap());
                ys.push(gpu.upload_f32(&vec![1.0f32; n], &[n]).unwrap());
                start += n;
            }
            for accumulate in [false, true] {
                let segs: Vec<Ptq1Seg> = (0..3)
                    .map(|i| Ptq1Seg {
                        w: &wts[i],
                        y: &ys[i],
                        rows: seg_rows[i],
                    })
                    .collect();
                gpu.ptq1_gemv(&segs, &act, k, accumulate, &Ptq1Chain::default())
                    .unwrap();
                let mut row = 0;
                for (i, &n) in seg_rows.iter().enumerate() {
                    let got = gpu.download_f32(&ys[i]).unwrap();
                    for (j, &g) in got.iter().enumerate() {
                        // Pass two adds the dot product to pass one's output.
                        let want = if accumulate {
                            2.0 * reference[row + j]
                        } else {
                            reference[row + j]
                        };
                        let tol = 1e-5 * (1.0 + magnitude[row + j]);
                        assert!(
                            (g as f64 - want).abs() <= tol,
                            "K {k} acc {accumulate} segment {i} row {j}: gpu {g} llama.cpp {want}"
                        );
                    }
                    row += n;
                }
            }
        }
    }

    /// f64 reference of prep mode `op`: returns (v, u) with v the value before
    /// the signs and u the rotated value before quantization.
    fn prep_reference(
        op: u8,
        x: &[f64],
        x2: &[f64],
        nw: &[f64],
        signs: &[f64],
        eps: f64,
    ) -> (Vec<f64>, Vec<f64>) {
        let k = x.len();
        let silu = |a: f64| a / (1.0 + (-a).exp());
        let v: Vec<f64> = match op {
            1 => {
                let scale = 1.0 / (x.iter().map(|a| a * a).sum::<f64>() / k as f64 + eps).sqrt();
                (0..k).map(|i| x[i] * scale * nw[i]).collect()
            }
            2 => (0..k).map(|i| silu(x[i]) * x2[i]).collect(),
            3 => (0..k)
                .map(|i| {
                    let h = i / 128 * 128;
                    let ss: f64 = x[h..h + 128].iter().map(|a| a * a).sum();
                    x[i] / (ss / 128.0 + eps).sqrt() * nw[i % 128] * silu(x2[i])
                })
                .collect(),
            _ => (0..k).map(|i| x[i] / (1.0 + (-x2[i]).exp())).collect(),
        };
        let mut u: Vec<f64> = (0..k).map(|i| v[i] * signs[i]).collect();
        for blk in u.chunks_mut(PTQ1_HADAMARD_BLOCK) {
            let mut h = 1;
            while h < blk.len() {
                for i in (0..blk.len()).step_by(2 * h) {
                    for j in i..i + h {
                        let (a, b) = (blk[j], blk[j + h]);
                        blk[j] = a + b;
                        blk[j + h] = a - b;
                    }
                }
                h *= 2;
            }
            for e in blk.iter_mut() {
                *e /= 32.0;
            }
        }
        (v, u)
    }

    /// The q8 activation must match the f64 reference: scales within 1e-5,
    /// values within one step (a different rounding on a tie), and per-group
    /// sums exact for the values the GEMV reads.
    fn check_act(gpu: &mut Gpu, act: &Ptq1Act, u_ref: &[f64], what: &str) {
        let q: Vec<i8> = gpu
            .download_raw_bytes(&act.q)
            .unwrap()
            .iter()
            .map(|&b| b as i8)
            .collect();
        let d = gpu.download_f32(&act.d).unwrap();
        let s: Vec<i32> = gpu
            .download_raw_bytes(&act.s)
            .unwrap()
            .chunks(4)
            .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        for g in 0..act.len / 32 {
            let grp = &u_ref[32 * g..32 * g + 32];
            let d_ref = grp.iter().fold(0f64, |m, a| m.max(a.abs())) / 127.0;
            assert!(
                (d[g] as f64 - d_ref).abs() <= 1e-5 * d_ref,
                "{what} d[{g}]: gpu {} ref {d_ref}",
                d[g]
            );
            let mut sum = 0i32;
            for (e, &u) in grp.iter().enumerate() {
                let qg = q[32 * g + e] as i32;
                let q_ref = if d_ref == 0.0 {
                    0
                } else {
                    (u / d_ref).round() as i32
                };
                assert!(
                    (qg - q_ref).abs() <= 1,
                    "{what} q[{}]: gpu {qg} ref {q_ref}",
                    32 * g + e
                );
                sum += qg;
            }
            assert_eq!(s[g], sum, "{what} sum of group {g}");
        }
    }

    fn assert_close(gpu: &mut Gpu, t: &GpuTensor, want: &[f64], what: &str) {
        let got = gpu.download_f32(t).unwrap();
        for (i, (&g, &r)) in got.iter().zip(want).enumerate() {
            assert!(
                (g as f64 - r).abs() <= 1e-5 * (1.0 + r.abs()),
                "{what}[{i}]: gpu {g} ref {r}"
            );
        }
    }

    /// Every prep mode, run as the prep stage of a chained launch, against the
    /// f64 reference, and the launch's GEMV rows against llama.cpp's dot
    /// product with the activation the prep left.
    #[test]
    fn prep_matches_f64_reference() {
        let Some(mut gpu) = try_gpu() else {
            eprintln!("skip: no GPU");
            return;
        };
        if gpu.active_stream.is_none() {
            gpu.active_stream = Some(gpu.hip.stream_create().unwrap());
        }
        let mut rng = Rng(0xD1B5_4A32_D192_ED03);
        let k = 2048;
        let nb = k / 128;
        let rows = 16;
        let eps = 1e-6;
        let sync = Ptq1Sync::new(&mut gpu, 1).unwrap();
        let w_bytes = random_blocks(&mut rng, rows, k);
        let w = gpu.upload_raw(&w_bytes, &[w_bytes.len()]).unwrap();
        let y = gpu.zeros(&[rows], DType::F32).unwrap();
        for op in 1u8..=4 {
            let x: Vec<f64> = (0..k).map(|_| rng.unit() * 3.0).collect();
            let x2: Vec<f64> = (0..k).map(|_| rng.unit() * 3.0).collect();
            let nw: Vec<f64> = (0..k).map(|_| 1.0 + rng.unit() * 0.5).collect();
            let signs: Vec<f64> = (0..k)
                .map(|_| if rng.below(2) == 0 { 1.0 } else { -1.0 })
                .collect();
            let f32s = |v: &[f64]| v.iter().map(|&a| a as f32).collect::<Vec<f32>>();
            let (x_g, x2_g, nw_g, signs_g) = (
                gpu.upload_f32(&f32s(&x), &[k]).unwrap(),
                gpu.upload_f32(&f32s(&x2), &[k]).unwrap(),
                gpu.upload_f32(&f32s(&nw), &[k]).unwrap(),
                gpu.upload_f32(&f32s(&signs), &[k]).unwrap(),
            );
            // The f64 reference reads the f32 values the GPU reads.
            let to64 = |v: &[f64]| v.iter().map(|&a| a as f32 as f64).collect::<Vec<f64>>();
            let (v_ref, u_ref) =
                prep_reference(op, &to64(&x), &to64(&x2), &to64(&nw), &to64(&signs), eps);
            let act = Ptq1Act::new(&mut gpu, k).unwrap();
            let vout = gpu.zeros(&[k], DType::F32).unwrap();
            let prep_op = match op {
                1 => Ptq1Prep::RmsNorm { weight: &nw_g },
                2 => Ptq1Prep::SwiGlu { up: &x2_g },
                3 => Ptq1Prep::GatedHeadNorm {
                    z: &x2_g,
                    weight: &nw_g,
                },
                _ => Ptq1Prep::SigmoidGate { gate: &x2_g },
            };
            sync.begin(&mut gpu).unwrap();
            gpu.ptq1_gemv(
                &[Ptq1Seg { w: &w, y: &y, rows }],
                &act,
                k,
                false,
                &Ptq1Chain {
                    prep: Some(Ptq1PrepStage {
                        x: &x_g,
                        op: prep_op,
                        signs: &signs_g,
                        vout: Some(&vout),
                        eps: eps as f32,
                    }),
                    sync: Some(&sync),
                    ..Default::default()
                },
            )
            .unwrap();
            check_act(&mut gpu, &act, &u_ref, &format!("op {op}"));
            assert_close(&mut gpu, &vout, &v_ref, &format!("op {op} vout"));
            // The GEMV rows against llama.cpp's decode of the prepared activation.
            let q: Vec<i8> = gpu
                .download_raw_bytes(&act.q)
                .unwrap()
                .iter()
                .map(|&b| b as i8)
                .collect();
            let d = gpu.download_f32(&act.d).unwrap();
            let got = gpu.download_f32(&y).unwrap();
            for r in 0..rows {
                let (mut want, mut mag) = (0f64, 0f64);
                for b in 0..nb {
                    let blk = &w_bytes
                        [(r * nb + b) * PTQ1_BLOCK_BYTES..(r * nb + b + 1) * PTQ1_BLOCK_BYTES];
                    let t = llama_trits(blk);
                    let dw = half::f16::from_le_bytes([blk[26], blk[27]]).to_f64();
                    for sb in 0..4 {
                        let int: i64 = (0..32)
                            .map(|e| t[32 * sb + e] as i64 * q[b * 128 + 32 * sb + e] as i64)
                            .sum();
                        let term = dw * d[b * 4 + sb] as f64 * int as f64;
                        want += term;
                        mag += term.abs();
                    }
                }
                assert!(
                    (got[r] as f64 - want).abs() <= 1e-5 * (1.0 + mag),
                    "op {op} row {r}: gpu {} want {want}",
                    got[r]
                );
            }
            act.free(&mut gpu).unwrap();
        }
    }
}
