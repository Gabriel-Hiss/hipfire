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
use hip_bridge::HipResult;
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

enum Karg {
    P(*mut c_void),
    I(i32),
    F(f32),
}

fn null() -> *mut c_void {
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
        self.bind_thread()?;
        self.ensure_kernel(MODULE, kernels::PTQ1_SRC, func)?;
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
        self.launch_maybe_blob(func, grid, block, 0, &mut params, || {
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
                let (mode, x2, nw) = match p.op {
                    Ptq1Prep::RmsNorm { weight } => (1, null(), weight.buf.as_ptr()),
                    Ptq1Prep::SwiGlu { up } => (2, up.buf.as_ptr(), null()),
                    Ptq1Prep::GatedHeadNorm { z, weight } => {
                        (3, z.buf.as_ptr(), weight.buf.as_ptr())
                    }
                    Ptq1Prep::SigmoidGate { gate } => (4, gate.buf.as_ptr(), null()),
                };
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
}
