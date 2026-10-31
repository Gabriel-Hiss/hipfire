import Ptq1.Lanes

/-!
# One PTQ1_0 block: kernel dot product = llama.cpp reference

A PTQ1_0 block is 28 bytes: `qs[0..24)`, `qh[24..26)`, fp16 scale `d[26..28)`.
`dequantize_row_ptq1_0` places digit `n` of byte `m` at element

* `16n + m`        for the 16-byte stage (`m < 16`),
* `80 + 8n + (m−16)` for the 8-byte stage (`16 ≤ m < 24`),
* `120 + 2n + h`   for `qh[h]` (`n < 4`).

The activation is int8 `x` with one scale per 32 elements (sub-block `s = e/32`).
llama.cpp's integer core of the block dot is, per sub-block,
`Σ_{e∈s} (tₑ − 1)·xₑ`.

The hipfire kernel computes it as `pos_s − 3·neg_s − Σ_{e∈s} xₑ` where `pos`/`neg`
accumulate `v_dot4` products of the digit planes `F(n+1)` / `F(n)` with the int8
activation words, in the kernel's own loop order. This file proves the two agree
for every block and every activation vector.
-/

namespace Ptq1

def elemByte (e : Nat) : Nat :=
  if e < 80 then e % 16 else if e < 120 then 16 + (e - 80) % 8 else 24 + (e - 120) % 2

def elemDigit (e : Nat) : Nat :=
  if e < 80 then e / 16 else if e < 120 then (e - 80) / 8 else (e - 120) / 2

/-- llama.cpp's per-element integer term. -/
def refTerm (q : Nat → Nat) (x : Nat → Int) (e : Nat) : Int :=
  ((refTrit (q (elemByte e)) (elemDigit e) : Int) - 1) * x e

/-- Reference integer dot of sub-block `s`. -/
def refSub (q : Nat → Nat) (x : Nat → Int) (s : Nat) : Int :=
  (((List.range 128).filter (fun e => e / 32 == s)).map (refTerm q x)).sum

/-- One `v_dot4` lane: the element it multiplies, the byte its planes come from and
the digit index of that byte. -/
structure Lane where
  elem : Nat
  byte : Nat
  digit : Nat
  deriving DecidableEq, Repr

/-- One `v_dot4` instruction pair (the `pos` and `neg` dot of a word). -/
abbrev Item := List Lane

/-- 16-byte stage: weight word `k` (bytes `4k..4k+3`), digit `n`. -/
def itemA (k n : Nat) : Item :=
  (List.range 4).map fun i => ⟨16 * n + 4 * k + i, 4 * k + i, n⟩

/-- 8-byte stage: weight word `k` (bytes `16+4k..`), digit `n`. -/
def itemB (k n : Nat) : Item :=
  (List.range 4).map fun i => ⟨80 + 8 * n + 4 * k + i, 16 + 4 * k + i, n⟩

/-- `qh`: two digits of both `qh` bytes per activation word. -/
def itemQh (w : Nat) : Item :=
  [⟨120 + 4 * w, 24, 2 * w⟩, ⟨121 + 4 * w, 25, 2 * w⟩,
   ⟨122 + 4 * w, 24, 2 * w + 1⟩, ⟨123 + 4 * w, 25, 2 * w + 1⟩]

/-- Every `v_dot4` the kernel issues for one block, in the kernel's loop order. -/
def kernelItems : List Item :=
  ((List.range 4).flatMap fun k => (List.range 5).map fun n => itemA k n) ++
  ((List.range 2).flatMap fun k => (List.range 5).map fun n => itemB k n) ++
  [itemQh 0, itemQh 1]

/-- Sub-block of an item (all of its lanes share it; checked below). -/
def itemSub (it : Item) : Nat := match it with
  | [] => 0
  | l :: _ => l.elem / 32

def posTerm (q : Nat → Nat) (x : Nat → Int) (l : Lane) : Int := (F (l.digit + 1) (q l.byte) : Int) * x l.elem
def negTerm (q : Nat → Nat) (x : Nat → Int) (l : Lane) : Int := (F l.digit (q l.byte) : Int) * x l.elem

/-- The kernel's integer result for sub-block `s`: `pos − 3·neg − Σx`, where `Σx` is
the per-32 activation sum the quantizer stores beside the scale. -/
def kernelSub (q : Nat → Nat) (x : Nat → Int) (s : Nat) : Int :=
  let its := kernelItems.filter (fun it => itemSub it == s)
  let pos := (its.map fun it => (it.map (posTerm q x)).sum).sum
  let neg := (its.map fun it => (it.map (negTerm q x)).sum).sum
  let sx := (((List.range 128).filter (fun e => e / 32 == s)).map x).sum
  pos - 3 * neg - sx

/-! ## Finite facts about the layout, checked by evaluation -/

def laneOk (l : Lane) : Bool := l.byte == elemByte l.elem && l.digit == elemDigit l.elem

/-- Every lane reads the byte and digit llama.cpp assigns to its element. -/
theorem lanes_ok : (kernelItems.all fun it => it.all laneOk) = true := by decide +kernel

/-- All lanes of an item lie in one activation sub-block. -/
theorem items_one_sub :
    (kernelItems.all fun it => it.all fun l => l.elem / 32 == itemSub it) = true := by
  decide +kernel

/-- Every digit the kernel feeds a plane from is `< 5`, so planes up to `F 5` suffice. -/
theorem digits_lt_five : (kernelItems.all fun it => it.all fun l => l.digit < 5) = true := by
  decide +kernel

def elemsOf (its : List Item) : List Nat := its.flatMap fun it => it.map Lane.elem

/-- Per sub-block, the kernel touches each element of that sub-block exactly once. -/
theorem cover_sub (s : Nat) (hs : s < 4) :
    (elemsOf (kernelItems.filter fun it => itemSub it == s)).isPerm
      ((List.range 128).filter fun e => e / 32 == s) = true := by
  have : s = 0 ∨ s = 1 ∨ s = 2 ∨ s = 3 := by omega
  rcases this with rfl | rfl | rfl | rfl <;> decide +kernel

/-! ## Sums -/

theorem sum_perm {l₁ l₂ : List Nat} (f : Nat → Int) (h : l₁.Perm l₂) :
    (l₁.map f).sum = (l₂.map f).sum := by
  induction h with
  | nil => rfl
  | cons x _ ih => simp [ih]
  | swap x y l => simp [List.sum_cons]; omega
  | trans _ _ ih1 ih2 => exact ih1.trans ih2

theorem sum_elemsOf (its : List Item) (f : Nat → Int) :
    (its.map fun it => (it.map fun l => f l.elem).sum).sum = ((elemsOf its).map f).sum := by
  induction its with
  | nil => rfl
  | cons it its ih =>
    simp [elemsOf, List.flatMap_cons, List.sum_append] at *
    rw [ih]
    rfl

theorem sum_sub3 (l : List Item) (a b c : Item → Int) :
    (l.map fun it => a it - 3 * b it - c it).sum =
      (l.map a).sum - 3 * (l.map b).sum - (l.map c).sum := by
  induction l with
  | nil => rfl
  | cons it l ih => simp [List.sum_cons, ih]; omega

theorem item_sum_sub3 (it : Item) (a b c : Lane → Int) :
    (it.map fun l => a l - 3 * b l - c l).sum =
      (it.map a).sum - 3 * (it.map b).sum - (it.map c).sum := by
  induction it with
  | nil => rfl
  | cons l it ih => simp [List.sum_cons, ih]; omega

/-- One lane: kernel term equals the reference term (uses `trit_signed`). -/
theorem lane_term (q : Nat → Nat) (x : Nat → Int) (l : Lane) (h : laneOk l = true) :
    posTerm q x l - 3 * negTerm q x l - x l.elem = refTerm q x l.elem := by
  simp only [laneOk, Bool.and_eq_true, beq_iff_eq] at h
  obtain ⟨hb, hd⟩ := h
  simp only [posTerm, negTerm, refTerm, ← hb, ← hd]
  have := trit_signed l.digit (q l.byte)
  rw [this]
  simp only [Int.sub_mul, Int.mul_assoc]
  omega

/-- **Block theorem.** For every block and every int8 activation, the kernel's integer
result of each sub-block equals llama.cpp's. -/
theorem kernelSub_eq_ref (q : Nat → Nat) (x : Nat → Int) (s : Nat) (hs : s < 4) :
    kernelSub q x s = refSub q x s := by
  let its := kernelItems.filter (fun it => itemSub it == s)
  have hok : ∀ it ∈ its, ∀ l ∈ it, laneOk l = true := by
    intro it hit l hl
    have h := lanes_ok
    simp only [List.all_eq_true] at h
    exact h it (List.mem_filter.mp hit).1 l hl
  have hperm : (elemsOf its).Perm ((List.range 128).filter fun e => e / 32 == s) :=
    List.isPerm_iff.mp (cover_sub s hs)
  -- Σx over the sub-block equals Σx over the lanes the kernel visits.
  have hsx : (((List.range 128).filter (fun e => e / 32 == s)).map x).sum =
      (its.map fun it => (it.map fun l => x l.elem).sum).sum := by
    rw [sum_elemsOf]; exact (sum_perm x hperm).symm
  -- Per item, the three sums collapse lane by lane into reference terms.
  have hitem : ∀ it ∈ its,
      (it.map (posTerm q x)).sum - 3 * (it.map (negTerm q x)).sum - (it.map fun l => x l.elem).sum =
        (it.map fun l => refTerm q x l.elem).sum := by
    intro it hit
    rw [← item_sum_sub3]
    congr 1
    apply List.map_congr_left
    intro l hl
    exact lane_term q x l (hok it hit l hl)
  unfold kernelSub refSub
  simp only []
  rw [hsx, ← sum_sub3]
  rw [List.map_congr_left hitem]
  rw [sum_elemsOf]
  exact sum_perm _ hperm

/-! ## Overflow freedom of the 32-bit accumulators -/

/-- `|pos|`, `|neg|` and the combined sub-block result stay far inside `int32`.
Each sub-block has 32 lanes, planes are `≤ 242` and q8 values are in `[-127, 127]`. -/
theorem acc_bound : 32 * 242 * 127 * 4 < 2 ^ 31 := by decide

end Ptq1
