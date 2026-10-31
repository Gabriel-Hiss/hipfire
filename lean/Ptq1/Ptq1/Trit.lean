/-!
# PTQ1_0 trit decoding

A PTQ1_0 `qs` byte packs five ternary digits `t₀ … t₄ ∈ {0,1,2}` (most significant
first) as the base-3 number `v = Σ tᵢ·3^(4-i) < 243`, stored as the fixed-point
fraction `q = ⌈v·256/243⌉` (`quantize_row_ptq1_0_ref` in PrismML's `ggml-quants.c`).

llama.cpp decodes digit `n` with `q' = (q·3ⁿ) mod 256; t = (q'·3) >> 8`
(`dequantize_row_ptq1_0`). The hipfire kernel decodes it differently: it keeps the
*digit planes* `F n q = ⌊q·3ⁿ / 256⌋` and uses `tₙ = F (n+1) q − 3·F n q`.

This file proves

* the reference decoder inverts the encoder for every value and digit;
* the kernel's plane identity holds for **every** byte, valid or not, so the kernel
  agrees with llama.cpp bit for bit even on malformed data;
* planes stay below 256 for `n ≤ 5`, so each fits a byte lane of `v_dot4`.
-/

namespace Ptq1

/-- PrismML's encoder: `⌈v·256/243⌉` for a five-digit base-3 number `v`. -/
def packByte (v : Nat) : Nat := (v * 256 + 242) / 243

/-- Digit `n` (0 = most significant) of a five-digit base-3 number. -/
def digit5 (v n : Nat) : Nat := v / 3 ^ (4 - n) % 3

/-- llama.cpp's decoder: `uint8_t q = x·pow3[n]; ((uint16_t) q·3) >> 8`. -/
def refTrit (q n : Nat) : Nat := q * 3 ^ n % 256 * 3 / 256

/-- The kernel's digit plane `⌊q·3ⁿ / 256⌋`. -/
def F (n q : Nat) : Nat := q * 3 ^ n / 256

theorem packByte_lt_256 (v : Nat) (h : v < 243) : packByte v < 256 := by
  unfold packByte; omega

/-- Exhaustive check of the round trip, evaluated once by the kernel. -/
theorem refTrit_packByte_table :
    ((List.range 243).all fun v =>
      (List.range 5).all fun n => refTrit (packByte v) n == digit5 v n) = true := by
  decide +kernel

/-- Round trip: the reference decoder recovers every digit of every value. -/
theorem refTrit_packByte :
    ∀ v, v < 243 → ∀ n, n < 5 → refTrit (packByte v) n = digit5 v n := by
  intro v hv n hn
  have h := refTrit_packByte_table
  simp only [List.all_eq_true, List.mem_range, beq_iff_eq] at h
  exact h v hv n hn
/-- A reference digit is always a trit, for any byte. -/
theorem refTrit_le_two (q n : Nat) : refTrit q n ≤ 2 := by
  unfold refTrit; omega

/-- `⌊3a/256⌋ = 3⌊a/256⌋ + ⌊3(a mod 256)/256⌋`. -/
theorem three_mul_div (a : Nat) : 3 * a / 256 = 3 * (a / 256) + a % 256 * 3 / 256 := by
  omega

/-- The plane recurrence the kernel relies on, for every byte `q` and digit `n`. -/
theorem F_succ (n q : Nat) : F (n + 1) q = 3 * F n q + refTrit q n := by
  unfold F refTrit
  have h : q * 3 ^ (n + 1) = 3 * (q * 3 ^ n) := by
    rw [Nat.pow_succ, ← Nat.mul_assoc, Nat.mul_comm (q * 3 ^ n) 3]
  rw [h]
  generalize q * 3 ^ n = a
  omega

/-- The kernel's digit equals llama.cpp's digit (natural-number form). -/
theorem refTrit_eq_planes (n q : Nat) : refTrit q n = F (n + 1) q - 3 * F n q := by
  rw [F_succ]; omega

/-- Signed form used by the dot product: `tₙ − 1 = F(n+1) − 3·F(n) − 1`. -/
theorem trit_signed (n q : Nat) :
    (refTrit q n : Int) - 1 = (F (n + 1) q : Int) - 3 * (F n q : Int) - 1 := by
  have := F_succ n q
  omega

theorem F_zero (q : Nat) (h : q < 256) : F 0 q = 0 := by
  unfold F; simp; omega

/-- Every plane the kernel touches (`n ≤ 5`) fits an unsigned byte. -/
theorem F_lt_256 (n q : Nat) (hq : q < 256) (hn : n ≤ 5) : F n q < 256 := by
  unfold F
  have h3 : 3 ^ n ≤ 243 := by
    have : 3 ^ n ≤ 3 ^ 5 := Nat.pow_le_pow_right (by decide) hn
    simpa using this
  have : q * 3 ^ n ≤ 255 * 243 := Nat.mul_le_mul (by omega) h3
  omega

/-- A byte holds at most five trits: `3⁵ ≤ 2⁸ < 3⁶`. PTQ1_0's 5-per-byte packing is
the densest byte-aligned trit packing. -/
theorem five_trits_per_byte_max : 3 ^ 5 ≤ 2 ^ 8 ∧ 2 ^ 8 < 3 ^ 6 := by decide

end Ptq1
