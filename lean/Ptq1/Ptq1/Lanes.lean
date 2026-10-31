import Ptq1.Trit

/-!
# Register-level model of the plane extraction

The kernel never touches bytes one at a time. It loads a 32-bit word
`w = b₀ + 2⁸·b₁ + 2¹⁶·b₂ + 2²⁴·b₃` and splits it into two registers whose 16-bit
lanes hold one byte each:

* `lo = w & 0x00FF00FF = b₀ + 2¹⁶·b₂`
* `hi = (w >> 8) & 0x00FF00FF = b₁ + 2¹⁶·b₃`

Plane `n` of all four bytes comes from `n` multiplications by 3 of each register
(`v_lshl_add_u32 x, 1, x`) in wrapping 32-bit arithmetic, then one `v_perm_b32`
gathers byte 1 and byte 3 of both registers into the `v_dot4` operand
`[F n b₀, F n b₁, F n b₂, F n b₃]`.

The proofs below show the 32-bit products never wrap for `n ≤ 5`, the 16-bit lanes
never carry into each other, and the gathered bytes are exactly the planes.
-/

namespace Ptq1

/-- Byte `i` of a natural number (little endian). -/
def byteOf (x i : Nat) : Nat := x / 256 ^ i % 256

/-- Two bytes in the 16-bit lanes of one register. -/
def lanes (a b : Nat) : Nat := a + 65536 * b

/-- `n` wrapping multiplications by 3, as the kernel runs them on a `u32`. -/
def mul3Chain : Nat → Nat → Nat
  | 0, x => x
  | n + 1, x => mul3Chain n x * 3 % 2 ^ 32

/-- The `v_perm_b32` gather: byte 1 and byte 3 of `lo` and `hi`, in element order. -/
def gatherPlanes (lo hi : Nat) : Nat :=
  byteOf lo 1 + 256 * byteOf hi 1 + 65536 * byteOf lo 3 + 16777216 * byteOf hi 3

/-- The masks split a word into byte lanes (statement about the `u32` operations). -/
theorem split_lanes (b0 b1 b2 b3 : Nat) (h0 : b0 < 256) (h1 : b1 < 256) (h2 : b2 < 256)
    (h3 : b3 < 256) :
    let w := b0 + 256 * b1 + 65536 * b2 + 16777216 * b3
    w % 256 + 65536 * (w / 65536 % 256) = lanes b0 b2 ∧
    w / 256 % 256 + 65536 * (w / 16777216 % 256) = lanes b1 b3 := by
  simp only [lanes]
  omega

/-- Lane arithmetic for any multiplier `k` whose per-lane products fit 16 bits. -/
theorem lanes_mul (a b k : Nat) (ha : a * k < 65536) (hb : b * k < 65536) :
    lanes a b * k < 2 ^ 32 ∧
    byteOf (lanes a b * k) 1 = a * k / 256 % 256 ∧
    byteOf (lanes a b * k) 3 = b * k / 256 % 256 := by
  have e : lanes a b * k = a * k + 65536 * (b * k) := by
    simp only [lanes, Nat.add_mul, Nat.mul_assoc]
  refine ⟨by rw [e]; omega, ?_, ?_⟩
  · rw [e]
    simp only [byteOf, Nat.pow_one]
    have : a * k + 65536 * (b * k) = a * k + 256 * (256 * (b * k)) := by omega
    rw [this, Nat.add_mul_div_left _ _ (by decide), Nat.add_mul_mod_self_left]
  · rw [e]
    simp only [byteOf]
    have h24 : (256 : Nat) ^ 3 = 65536 * 256 := by decide
    rw [h24, ← Nat.div_div_eq_div_mul, Nat.add_mul_div_left _ _ (by decide),
      Nat.div_eq_of_lt ha, Nat.zero_add]

/-- Lane products for `n ≤ 5`: no 32-bit wrap and no carry between the lanes. -/
theorem lanes_pow3 (a b n : Nat) (ha : a < 256) (hb : b < 256) (hn : n ≤ 5) :
    lanes a b * 3 ^ n < 2 ^ 32 ∧
    byteOf (lanes a b * 3 ^ n) 1 = F n a ∧
    byteOf (lanes a b * 3 ^ n) 3 = F n b := by
  have h3 : 3 ^ n ≤ 243 := by
    have : 3 ^ n ≤ 3 ^ 5 := Nat.pow_le_pow_right (by decide) hn
    simpa using this
  have hak : a * 3 ^ n < 65536 := by
    have : a * 3 ^ n ≤ 255 * 243 := Nat.mul_le_mul (by omega) h3
    omega
  have hbk : b * 3 ^ n < 65536 := by
    have : b * 3 ^ n ≤ 255 * 243 := Nat.mul_le_mul (by omega) h3
    omega
  obtain ⟨p, l1, l3⟩ := lanes_mul a b (3 ^ n) hak hbk
  refine ⟨p, ?_, ?_⟩
  · rw [l1]; exact Nat.mod_eq_of_lt (F_lt_256 n a ha hn)
  · rw [l3]; exact Nat.mod_eq_of_lt (F_lt_256 n b hb hn)

/-- The wrapping chain equals the exact product while `n ≤ 5`. -/
theorem mul3Chain_eq (a b n : Nat) (ha : a < 256) (hb : b < 256) (hn : n ≤ 5) :
    mul3Chain n (lanes a b) = lanes a b * 3 ^ n := by
  induction n with
  | zero => simp [mul3Chain]
  | succ k ih =>
    simp only [mul3Chain]
    rw [ih (by omega)]
    have hlt := (lanes_pow3 a b (k + 1) ha hb hn).1
    rw [Nat.pow_succ, ← Nat.mul_assoc] at hlt
    rw [Nat.mod_eq_of_lt hlt, Nat.pow_succ, Nat.mul_assoc]

/-- The `v_dot4` operand the kernel builds for plane `n` of a weight word. -/
theorem gather_is_planes (b0 b1 b2 b3 n : Nat) (h0 : b0 < 256) (h1 : b1 < 256)
    (h2 : b2 < 256) (h3 : b3 < 256) (hn : n ≤ 5) :
    let g := gatherPlanes (mul3Chain n (lanes b0 b2)) (mul3Chain n (lanes b1 b3))
    byteOf g 0 = F n b0 ∧ byteOf g 1 = F n b1 ∧ byteOf g 2 = F n b2 ∧ byteOf g 3 = F n b3 := by
  simp only
  rw [mul3Chain_eq b0 b2 n h0 h2 hn, mul3Chain_eq b1 b3 n h1 h3 hn]
  obtain ⟨_, l1, l3⟩ := lanes_pow3 b0 b2 n h0 h2 hn
  obtain ⟨_, m1, m3⟩ := lanes_pow3 b1 b3 n h1 h3 hn
  have f0 := F_lt_256 n b0 h0 hn
  have f1 := F_lt_256 n b1 h1 hn
  have f2 := F_lt_256 n b2 h2 hn
  have f3 := F_lt_256 n b3 h3 hn
  simp only [gatherPlanes, l1, l3, m1, m3]
  simp only [byteOf]
  omega

/-- `v_dot4_i32_iu8` with an unsigned first operand and a signed second one. -/
def sbyte (x i : Nat) : Int :=
  let b := byteOf x i
  if b < 128 then (b : Int) else (b : Int) - 256

def dot4 (a x : Nat) (c : Int) : Int :=
  c + (byteOf a 0 : Int) * sbyte x 0 + (byteOf a 1 : Int) * sbyte x 1 +
    (byteOf a 2 : Int) * sbyte x 2 + (byteOf a 3 : Int) * sbyte x 3

end Ptq1
