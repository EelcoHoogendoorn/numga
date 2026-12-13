import Mathlib.LinearAlgebra.Multilinear.Basic
import Mathlib.Algebra.BigOperators.GroupWithZero.Finset
import Mathlib.Data.Fintype.Powerset
import Mathlib.Data.Fintype.Pi
import Mathlib.Data.Finset.BooleanAlgebra

/-!
# Reconstructing a multilinear map

Every multilinear map on a finite-dimensional multivector space can be
reconstructed from its values on basis blades. The outer and regressive
products suffice to read the input coefficients, even when the inputs mix
grades and the space has no metric.

For example, the coefficient of `xz` in a three-dimensional multivector
`m` is the coefficient of the unit volume `xyz` in the outer product of
`m` with `-y`. Only `xz` can complete `-y` to that volume. Taking the
regressive product with the scalar blade `1` then returns the desired
coefficient as a pure scalar. In any dimension the signed right complement
of a basis blade plays the part of `-y`.

For a bilinear map, each ordered pair of basis blades has an output.
Its weight in the sum is the product of two coefficients, one from each
input. Each additional input contributes one more factor. Conversely,
any assignment of outputs to tuples of basis blades defines a unique
multilinear map. The outputs may lie in any vector space over the same
field.
-/

namespace Extensors

open Finset

set_option autoImplicit false
noncomputable section

abbrev Blade (n : ℕ) := Finset (Fin n)
abbrev MV (K : Type) (n : ℕ) := Blade n → K

variable {K : Type} [Field K] {n : ℕ}

def blade (s : Blade n) : MV K n := fun t => if t = s then 1 else 0

/-- Count crossings when concatenating two ordered lists of generators. -/
def sign (K : Type) [Field K] (s t : Blade n) : K :=
  (-1) ^ ((s ×ˢ t).filter fun ij => ij.2 < ij.1).card

theorem sign_cancel (s t : Blade n) : sign K s t * sign K s t = 1 := by
  unfold sign
  rw [← mul_pow]
  simp

/-- Exterior multiplication by a blade on the right, extended by linearity. -/
def wedgeBlade (x : MV K n) (t : Blade n) : MV K n :=
  ∑ s : Blade n, if s ∩ t = ∅ then
    (x s * sign K s t) • blade (K := K) (s ∪ t) else 0

/-- The basis blade times its signed right complement is the unit volume. -/
def wedgeComplement (x : MV K n) (s : Blade n) : MV K n :=
  sign K s sᶜ • wedgeBlade x sᶜ

def complement (x : MV K n) : MV K n :=
  fun s => x sᶜ * sign K sᶜ s

def undoComplement (x : MV K n) : MV K n :=
  fun s => x sᶜ * sign K s sᶜ

@[simp] theorem undo_complement (x : MV K n) :
    undoComplement (complement x) = x := by
  funext s
  simp [undoComplement, complement, mul_assoc, sign_cancel]

/-- Regressive multiplication by a basis blade via complement, wedge and inverse complement. -/
def meetBlade (x : MV K n) (t : Blade n) : MV K n :=
  undoComplement (sign K t tᶜ • wedgeBlade (complement x) tᶜ)

theorem volume_coefficient (x : MV K n) (s : Blade n) :
    wedgeComplement x s univ = x s := by
  have unique : ∀ t : Blade n, t ∩ sᶜ = ∅ → t ∪ sᶜ = univ → t = s := by
    intro t hdis hfull
    ext i
    constructor
    · intro ht
      by_contra hn
      have hi : i ∈ t ∩ sᶜ := mem_inter.mpr ⟨ht, mem_compl.mpr hn⟩
      rw [hdis] at hi
      exact not_mem_empty i hi
    · intro hs
      have hi : i ∈ t ∪ sᶜ := by rw [hfull]; exact mem_univ i
      exact (mem_union.mp hi).resolve_right (fun h => mem_compl.mp h hs)
  unfold wedgeComplement wedgeBlade
  rw [Pi.smul_apply, Finset.sum_apply, Finset.sum_eq_single s]
  · rw [if_pos (inter_compl s), union_compl, Pi.smul_apply]
    have hb : (blade univ : MV K n) univ = 1 := by simp [blade]
    rw [hb, smul_eq_mul, smul_eq_mul, mul_one, mul_left_comm, sign_cancel, mul_one]
  · intro t _ hne
    by_cases hdis : t ∩ sᶜ = ∅
    · have h : univ ≠ t ∪ sᶜ := fun heq => hne (unique t hdis heq.symm)
      simp [hdis, blade, h]
    · simp [hdis]
  · simp

theorem meet_scalar (x : MV K n) :
    meetBlade x ∅ = x univ • blade (K := K) ∅ := by
  have hw : wedgeBlade (complement x) univ = x univ • blade (K := K) univ := by
    unfold wedgeBlade
    rw [Finset.sum_eq_single ∅]
    · simp [complement, sign]
    · intro t _ h
      simp [h]
    · simp
  unfold meetBlade
  rw [compl_empty, hw]
  funext t
  by_cases h : t = ∅
  · subst t
    simp [undoComplement, blade, sign]
  · simp [undoComplement, blade, h, compl_eq_univ_iff]

/-- The full output is scalar. No projection onto a grade occurs in the construction. -/
theorem readout (x : MV K n) (s : Blade n) :
    meetBlade (wedgeComplement x s) ∅ = x s • blade (K := K) ∅ := by
  rw [meet_scalar, volume_coefficient]

/-- Identify the pure scalar output of `readout` with its value in the field. -/
def coefficient (s : Blade n) : MV K n →ₗ[K] K where
  toFun x := meetBlade (wedgeComplement x s) ∅ ∅
  map_add' x y := by simp [readout, blade]
  map_smul' c x := by simp [readout, blade]

@[simp] theorem coefficient_apply (s : Blade n) (x : MV K n) :
    coefficient s x = x s := by
  change meetBlade (wedgeComplement x s) ∅ ∅ = _
  simp [readout, blade]

theorem expand (x : MV K n) :
    ∑ s, coefficient s x • blade (K := K) s = x := by
  funext t
  rw [Finset.sum_apply, Finset.sum_eq_single t]
  · simp [blade]
  · intro s _ h
    simp [blade, Ne.symm h]
  · simp

variable {ι W : Type} [Fintype ι] [DecidableEq ι] [AddCommGroup W] [Module K W]

/-- One independent scalar readout per argument, with arbitrary output coefficients. -/
def reconstruct (table : (ι → Blade n) → W) :
    MultilinearMap K (fun _ : ι => MV K n) W :=
  ∑ a : ι → Blade n, (MultilinearMap.mkPiRing K ι (table a)).compLinearMap
    (fun i => coefficient (a i))

theorem reconstruct_apply (table : (ι → Blade n) → W) (x : ι → MV K n) :
    reconstruct table x = ∑ a : ι → Blade n, (∏ i, coefficient (a i) (x i)) • table a := by
  unfold reconstruct
  rw [MultilinearMap.sum_apply]
  exact Finset.sum_congr rfl fun _ _ => rfl

def sample (f : MultilinearMap K (fun _ : ι => MV K n) W) (a : ι → Blade n) : W :=
  f (fun i => blade (a i))

/-- Evaluation on all tuples of basis blades determines a multilinear map. -/
theorem completeness (f : MultilinearMap K (fun _ : ι => MV K n) W) :
    reconstruct (K := K) (sample f) = f := by
  apply MultilinearMap.ext
  intro x
  rw [reconstruct_apply]
  have hx : x = fun i => ∑ s, coefficient s (x i) • blade (K := K) s :=
    funext fun i => (expand (x i)).symm
  conv_rhs =>
    rw [hx, f.map_sum (α := fun _ => Blade n)
      (fun i s => coefficient s (x i) • blade (K := K) s)]
  exact Finset.sum_congr rfl fun a _ =>
    (f.map_smul_univ (fun i => coefficient (a i) (x i)) (fun i => blade (a i))).symm

/-- Every table, with no restrictions on its entries, occurs in this way. -/
theorem recover_table (table : (ι → Blade n) → W) :
    sample (reconstruct (K := K) table) = table := by
  funext b
  unfold sample
  rw [reconstruct_apply, Finset.sum_eq_single b]
  · simp [blade]
  · intro a _ hne
    obtain ⟨i, hi⟩ := Function.ne_iff.mp hne
    have hz : (∏ j, coefficient (a j) (blade (b j) : MV K n)) = 0 := by
      apply Finset.prod_eq_zero (Finset.mem_univ i)
      simp [blade, hi]
    rw [hz, zero_smul]
  · simp

#print axioms readout
#print axioms completeness
#print axioms recover_table

end
end Extensors
