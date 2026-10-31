/-!
# Decode cost model, calibrated on the RX 7900 GRE

Units are integers so every claim is decided by evaluation: bytes, microseconds,
issue cycles.

## Model (assumptions, stated once)

* One decode step must read every streamed weight byte and the recurrent state, and
  write the state back. Between two steps at most `cache` bytes can stay on chip
  (L2 + Infinity Cache), so DRAM traffic per step is at least `traffic − cache`.
* A kernel takes at least `max(memory time, compute time)`: DRAM and the vector ALU
  are the two throughput limits.
* Compute is counted in SIMD issue cycles per wave instruction. One wave instruction
  covers one weight word per lane.

## Constants: measured, not assumed

The first version of this file assumed every VALU instruction issues in one cycle
and took the 1927 MHz spec clock. Measuring disproved its `fplane_memory_bound`
claim that the GEMV's ALU stays under 40% of the memory time. These measurements
replaced the assumptions:

* `v_dot4_i32_iu8` issues at half the rate of `v_mul_u32_u24`, `v_perm_b32`,
  `v_and_b32`, `v_lshl_add_u32` and `v_xor_b32`. Eight independent chains per
  lane, 640 workgroups: 2.41 against 4.74 wave instructions per ns (`dot4Cycles`).
* With the timing that the GPU timestamp counter and host wall clock agree on,
  the measured issue rate gives an effective 2368 MHz on 160 SIMD32 (`clockMHz`,
  `simds`). `hipEvent` timings were discarded: they reported up to 1253 GB/s.
* Peak DRAM bandwidth is 576 GB/s, as the driver reports (1125 MHz × 16 × 32 B).
  Plain 16-byte streaming of one 39 MB launch takes 75.8 µs (`streamBytes`,
  `streamTenthsUs`), so one launch streams at about 89% of that peak.
* The gate+up GEMV (two 17408 × 5120 PTQ1_0 matrices, 1,392,640 blocks) with its
  weights resident in cache, so compute only, takes 48.4 µs (`computeTenthsUs`).

## Results

* `ceiling`: no implementation decodes faster than `(traffic − cache) / peak`,
  under 98 tokens/s.
* `launch_ceiling`: with one launch per GEMV streaming as fast as plain copies
  measure, a step takes over 11.6 ms, under 87 tokens/s.
* `fplane_fewest_cycles`: weighted by the measured issue costs, the digit-plane
  decode is still the cheapest of the four decoders; trit planes tie it.
* `compute_share`: decoding is 71% of the memory time of the same bytes at peak
  bandwidth. The GEMV can only reach the ceiling if almost all of that compute
  overlaps the stream; the measured kernel gets 83–93 µs against the 75.8 µs floor.
* `issue_model_short`: the measured compute takes 1.69× the issue cycles the
  instruction count predicts. The difference is latency the waves fail to hide.
-/

namespace Ptq1.Cost

/-! ## Bonsai-2-27B PTQ1_0, measured from the GGUF tensor table -/

/-- PTQ1_0 tensors minus `token_embd` (one 1120-byte row is read per token). -/
def ternaryStreamed : Nat := 5877760000 - 278118400
/-- BF16 `ssm_alpha`/`ssm_beta` and F32 norms, conv kernels, gates. -/
def denseStreamed : Nat := 47185920 + 10582016
/-- Gated-delta-net state: 48 layers × 48 heads × 128 × 128 fp32, read and written. -/
def stateTraffic : Nat := 2 * (48 * 48 * 128 * 128 * 4)
/-- Conv ring: 48 layers × 3 taps × 10240 channels fp32, read and written. -/
def convTraffic : Nat := 2 * (48 * 3 * 10240 * 4)
/-- Full-attention KV, q8_0: 16 layers × (K,V) × 4 heads × 256 × 34/32 bytes. -/
def kvPerPosition : Nat := 16 * 2 * 4 * 256 * 34 / 32

def traffic (ctx : Nat) : Nat :=
  ternaryStreamed + denseStreamed + stateTraffic + convTraffic + kvPerPosition * ctx

theorem traffic_zero : traffic 0 = 5971195904 := by decide

/-! ## RX 7900 GRE (gfx1100), measured -/

/-- Peak DRAM bandwidth in bytes/µs: 1125 MHz × 16 transfers × 32 bytes. -/
def peakBw : Nat := 1125 * 16 * 32
theorem peakBw_eq : peakBw = 576000 := by decide
/-- 6 MiB L2 + 64 MiB Infinity Cache. -/
def cache : Nat := (6 + 64) * 1024 * 1024
/-- One plain-streaming launch: 38,993,920 bytes in 75.8 µs. -/
def streamBytes : Nat := 2 * 17408 * 5120 / 128 * 28
def streamTenthsUs : Nat := 758
/-- Issue cycles of one `v_dot4_i32_iu8`; every other decode instruction takes 1. -/
def dot4Cycles : Nat := 2
def clockMHz : Nat := 2368
def simds : Nat := 160
/-- Gate+up GEMV with cache-resident weights: 48.4 µs for 1,392,640 blocks. -/
def gateUpBlocks : Nat := 2 * 17408 * 5120 / 128
def computeTenthsUs : Nat := 484

theorem streamBytes_eq : streamBytes = 38993920 := by decide
theorem gateUpBlocks_eq : gateUpBlocks = 1392640 := by decide

/-! ## Ceilings -/

/-- Any step meeting the traffic assumption takes at least `(traffic − cache)/bw` µs.
Stated multiplicatively: `t·bw ≥ dram ≥ traffic − cache`. -/
theorem no_step_faster (bw dram t ctx : Nat) (hdram : dram ≥ traffic ctx - cache)
    (htime : t * bw ≥ dram) : t * bw ≥ traffic ctx - cache := Nat.le_trans hdram htime

/-- At context 0 a step takes more than 10.2 ms at the peak bandwidth, i.e. fewer
than 98 tokens/s, even granting the cache its whole capacity. -/
theorem ceiling (t : Nat) (h : t * peakBw ≥ traffic 0 - cache) : t ≥ 10240 := by
  simp only [traffic_zero, peakBw, cache] at h
  omega

/-- If every byte of the step streams at most as fast as the measured plain-copy
launch (`streamBytes` per 75.8 µs), the step takes over 11.6 ms: under 87 tokens/s. -/
theorem launch_ceiling (tenthsUs : Nat)
    (h : tenthsUs * streamBytes ≥ traffic 0 * streamTenthsUs) : tenthsUs ≥ 116070 := by
  simp only [traffic_zero, streamBytes, streamTenthsUs] at h
  omega

/-! ## Four decoders for one 32-bit word of `qs` (five digits of four bytes) -/

/-- Digit planes (this kernel): split into two lane registers (2), five rounds of
`×3` on both (10), one `v_perm` gather per round (5), nine `v_dot4` (planes
`F₁…F₅` against their own activation word, `F₁…F₄` against the next). -/
def fplaneCycles : Nat := 2 + 10 + 5 + 9 * dot4Cycles

/-- Trit planes: the same planes, then `t = F₍ₙ₊₁₎ − 3Fₙ` per byte (one shift-add
and one subtract for `n = 1…4`; `t₀ = F₁`), then five `v_dot4` on the trits. -/
def tplaneCycles : Nat := 2 + 10 + 5 + 4 * 2 + 5 * dot4Cycles

/-- Remainder recurrence (llama.cpp): the same split and `×3`, plus a mask on both
registers every round to keep `q·3ⁿ mod 256` (10), a gather (5) and five `v_dot4`
on the digits plus the bias fold. -/
def remainderCycles : Nat := 2 + 10 + 10 + 5 + 5 * dot4Cycles

/-- Dequantize to fp32: per weight one digit extraction (≥ 1), one int→float
conversion and one FMA; 20 weights per word. -/
def fp32Cycles : Nat := 20 * 3

theorem fplane_fewest_cycles :
    fplaneCycles ≤ tplaneCycles ∧ fplaneCycles < remainderCycles ∧ remainderCycles < fp32Cycles := by
  decide

/-- Whole 28-byte block: six `qs` words, the `qh` word (byte split 4, four `×3`,
four gathers, four `v_dot4`) and the epilogue that folds four sub-block integers
with their scales (19). -/
def qhCycles : Nat := 4 + 4 + 4 + 4 * dot4Cycles
def blockCycles : Nat := 6 * fplaneCycles + qhCycles + 19

theorem blockCycles_eq : blockCycles = 249 := by decide

/-! ## Compute against memory, calibrated -/

/-- Decoding the gate+up blocks takes 71% of the time their bytes take at peak
bandwidth: `48.4 µs · 576000 B/µs ≥ 0.71 · 38,993,920 B`. -/
theorem compute_share :
    100 * computeTenthsUs * peakBw ≥ 71 * 10 * streamBytes ∧
    100 * computeTenthsUs * peakBw < 72 * 10 * streamBytes := by
  decide

/-- The measured compute takes over 1.69× the issue cycles of `blockCycles` per
wave and block: cycles available `48.4 µs · 2368 MHz · 160 SIMDs` against
`blockCycles · gateUpBlocks / 32`. -/
theorem issue_model_short :
    100 * (computeTenthsUs * clockMHz * simds) ≥ 169 * 10 * (blockCycles * gateUpBlocks / 32) ∧
    100 * (computeTenthsUs * clockMHz * simds) < 170 * 10 * (blockCycles * gateUpBlocks / 32) := by
  decide

/-- A GEMV launch takes at least the longer of its compute and its streaming. For
gate+up that floor is the 75.8 µs stream: compute alone is shorter. -/
theorem gateUp_floor_is_stream : max computeTenthsUs streamTenthsUs = streamTenthsUs := by
  decide

end Ptq1.Cost
