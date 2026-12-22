import Completeness
import Mathlib.LinearAlgebra.Dual.Lemmas
import Mathlib.LinearAlgebra.StdBasis

/-!
# The adjugate of a linear map

A linear measurement on the output of a map determines a measurement on
its input. A line on a camera sensor, for example, pulls back to the
plane through that line and the pinhole. The camera loses depth, yet
the plane is uniquely determined.

The adjugate carries out this pullback. Here each linear functional has
a unique representative in the space of measurements. In an exterior
algebra the coefficient of the unit volume in an outer product gives
such a pairing. Each basis blade pairs to one with its signed complement
and to zero with every other basis blade of complementary grade. This works
even when the metric is degenerate.

Measurements pull back through a succession of maps in reverse order.
In finite dimensions, taking the adjugate twice recovers the original
map. The two spaces exchange roles on the second application and the
factors in each pairing keep their original order.

Placing the extrinsic factor first can give a different sign from
placing the measurement first. In four dimensions a vector changes sign
when it passes its complementary trivector, while two complementary
bivectors commute. For a map acting on several grades the sign can
therefore vary from one entry to the next.

## Main definitions

* `Extensors.Adjugate.adj`: the metric-free adjugate `F →ₗ[K] D` of a linear
  map `A : X →ₗ[K] Y` with respect to dual-identifying equivalences `P` and `Q`.
* `Extensors.Adjugate.reverse`: the reversed pairing `X ≃ₗ[K] Dual K D` in
  finite dimensions.
* `Extensors.Adjugate.pairing`: the metric-free volume-coefficient pairing
  `MV K n ≃ₗ[K] Dual K (MV K n)` on coordinate multivectors.
* `Extensors.Adjugate.ordered`, `Extensors.Adjugate.correction`: extrinsic-first
  pairing convention and its per-blade sign factor relative to measurement-first.

## Main results

* `Extensors.Adjugate.reading`, `Extensors.Adjugate.unique`: the defining
  pullback identity `P (adj P Q A c) x = Q c (A x)` and uniqueness of `adj`.
* `Extensors.Adjugate.composition`: `adj P R (B.comp A) = (adj P Q A).comp (adj Q R B)`.
* `Extensors.Adjugate.twice`: taking the adjugate twice in finite dimensions
  recovers `A`.
* `Extensors.Adjugate.wedge_reading`: `pairing K n x (blade s)` equals the
  unit-volume coefficient of `wedgeBlade x s`.
* `Extensors.Adjugate.entry_sign`: exact per-entry sign relating extrinsic-first
  and measurement-first adjugates on mixed-grade maps.

## Implementation notes

* Here `adj` denotes the metric-free dual-space pullback transported from
  `A.dualMap` by `P` and `Q`. In finite dimension, evaluating the adjugate of
  the outermorphism `ExteriorAlgebra.map f` across the volume pairing
  `pairingE b` on vector inputs recovers Mathlib's classical cofactor transpose
  `Matrix.adjugate`, proved in `Cofactor.lean` (`Extensors.Cofactor.adj_map_ι`).
* The abstract section works on arbitrary linear equivalences into `Dual K _`
  (identifying measurements with the full dual) with no metric, inner product,
  or basis choice; finite dimensionality is assumed only in `FiniteDim`
  (`reverse`, `reverse_apply`, `twice`), while `pairing` is finite by construction.
* The `Blades` section instantiates the pairing on the coordinate blade model
  from `Completeness.lean` (no metric anywhere). Its `OrientationKind` type
  is a distinct Lean declaration from `Extensors.Orientation.OrientationKind`
  because this file stays independent of `Orientation.lean`.
-/

namespace Extensors.Adjugate

open Module Finset
set_option autoImplicit false
noncomputable section

/-! ### Abstract adjugate for dual-identifying equivalences -/

-- Primal spaces `X, Y, Z` and their measurement spaces `D, F, G`, linked by
-- linear equivalences `P, Q, R` identifying each measurement with a functional.
variable {K X Y Z D F G : Type} [Field K]
  [AddCommGroup X] [Module K X] [AddCommGroup D] [Module K D]
  [AddCommGroup Y] [Module K Y] [AddCommGroup F] [Module K F]
  [AddCommGroup Z] [Module K Z] [AddCommGroup G] [Module K G]

variable (P : D ≃ₗ[K] Dual K X) (Q : F ≃ₗ[K] Dual K Y) (R : G ≃ₗ[K] Dual K Z)

/-- The metric-free adjugate `F →ₗ[K] D` of `A : X →ₗ[K] Y`, pulling a
measurement `c : F` on `Y` back to a measurement on `X` via `A.dualMap`. -/
def adj (A : X →ₗ[K] Y) : F →ₗ[K] D :=
  P.symm.toLinearMap.comp (A.dualMap.comp Q.toLinearMap)

/-- Reading the pulled-back measurement `adj P Q A c` on `x` equals reading
`c` on `A x`. -/
theorem reading (A : X →ₗ[K] Y) (c : F) (x : X) :
    P (adj P Q A c) x = Q c (A x) := by simp [adj]

/-- Any linear map `B : F →ₗ[K] D` satisfying the pullback identity for all
`c` and `x` equals `adj P Q A`. -/
theorem unique (A : X →ₗ[K] Y) (B : F →ₗ[K] D)
    (h : ∀ c x, P (B c) x = Q c (A x)) : B = adj P Q A := by
  refine LinearMap.ext fun c => P.injective (LinearMap.ext fun x => ?_)
  rw [h, reading]

/-- Pullback reverses the order of composition:
`adj P R (B.comp A) = (adj P Q A).comp (adj Q R B)`. -/
theorem composition (A : X →ₗ[K] Y) (B : Y →ₗ[K] Z) :
    adj P R (B.comp A) = (adj P Q A).comp (adj Q R B) := by
  symm
  apply unique
  intro c x
  rw [LinearMap.comp_apply, reading, reading]
  rfl

section FiniteDim

variable [FiniteDimensional K X] [FiniteDimensional K Y]

/-- Reversed pairing `X ≃ₗ[K] Dual K D` exchanging the roles of element and
measurement while keeping the pairing's factor order intact. -/
def reverse : X ≃ₗ[K] Dual K D := (evalEquiv K X).trans P.dualMap

/-- Evaluating `reverse P x` on `c` equals `P c x`. -/
theorem reverse_apply (x : X) (c : D) : reverse P x c = P c x := rfl

/-- In finite dimensions, taking the adjugate twice recovers the original map `A`. -/
theorem twice (A : X →ₗ[K] Y) :
    adj (reverse Q) (reverse P) (adj P Q A) = A := by
  symm
  apply unique
  intro x c
  rw [reverse_apply, reverse_apply, reading]

end FiniteDim

/-! ### Metric-free volume pairing and factor-order signs on blades -/

section Blades

variable {n m : ℕ}

/-- Linear equivalence implementing the right complement `complement` with
inverse `undoComplement` on `MV K n`. -/
def signedComplement (K : Type) [Field K] (n : ℕ) : MV K n ≃ₗ[K] MV K n where
  toFun := complement
  invFun := undoComplement
  left_inv := undo_complement
  right_inv x := by
    funext s
    simp [complement, undoComplement, mul_assoc, sign_cancel]
  map_add' x y := by ext s; simp [complement, add_mul]
  map_smul' c x := by ext s; simp [complement, mul_assoc]

/-- Perfect volume-coefficient pairing `MV K n ≃ₗ[K] Dual K (MV K n)`.
Every linear functional has a unique representative, with no metric required. -/
def pairing (K : Type) [Field K] (n : ℕ) : MV K n ≃ₗ[K] Dual K (MV K n) :=
  (signedComplement K n).trans (Pi.basisFun K (Blade n)).toDualEquiv

private theorem basis_blade (s : Blade n) : Pi.basisFun K (Blade n) s = (blade s : MV K n) := by
  ext t
  simp [blade, Pi.single_apply]

/-- Pairing `x` on the right with basis blade `s` picks out the complementary
blade coefficient `x sᶜ` times `sign K sᶜ s`. -/
theorem right_blade (x : MV K n) (s : Blade n) :
    pairing K n x (blade s) = x sᶜ * sign K sᶜ s := by
  rw [← basis_blade]
  change (Pi.basisFun K (Blade n)).toDual (complement x) _ = _
  rw [Basis.toDual_apply_left, Pi.basisFun_repr]
  rfl

private theorem left_blade (x : MV K n) (s : Blade n) :
    pairing K n (blade s) x = x sᶜ * sign K s sᶜ := by
  have hc : complement (blade s : MV K n) =
      sign K s sᶜ • Pi.basisFun K (Blade n) sᶜ := by
    rw [basis_blade]
    ext t
    by_cases h : t = sᶜ
    · simp [h, blade, complement]
    · have h' : tᶜ ≠ s := fun e => h (by rw [← e, compl_compl])
      simp [complement, blade, h, h']
  change (Pi.basisFun K (Blade n)).toDual (complement (blade s)) x = _
  rw [hc, map_smul, LinearMap.smul_apply, Basis.toDual_apply_right, Pi.basisFun_repr,
    smul_eq_mul, mul_comm]

/-- Pairing `x` with `blade s` equals the unit-volume coefficient of `wedgeBlade x s`. -/
theorem wedge_reading (x : MV K n) (s : Blade n) :
    pairing K n x (blade s) = wedgeBlade x s univ := by
  have h := volume_coefficient x sᶜ
  unfold wedgeComplement at h
  rw [compl_compl, Pi.smul_apply, smul_eq_mul] at h
  rw [right_blade, ← h, mul_right_comm, sign_cancel, one_mul]

/-- Commutation sign `(-1)^(k (n - k))` acquired when swapping a grade-`k`
blade `s` past its complementary grade-`(n - k)` blade `sᶜ`. -/
def swap (K : Type) [Field K] (s : Blade n) : K := (-1) ^ (s.card * (n - s.card))

/-- Multiplying the two complementary inversion signs `sign K s sᶜ` and
`sign K sᶜ s` yields `swap K s = (-1)^(s.card * (n - s.card))`. -/
theorem swap_sign (s : Blade n) : sign K s sᶜ * sign K sᶜ s = swap K s := by
  -- Biject inverted pairs in `sᶜ ×ˢ s` with non-inverted pairs in `s ×ˢ sᶜ`
  -- so the two counts sum to `|s| (n - |s|)`.
  have count : ((sᶜ ×ˢ s).filter fun ij => ij.2 < ij.1).card =
      ((s ×ˢ sᶜ).filter fun ij => ¬ ij.2 < ij.1).card := by
    refine card_bij (fun a _ => a.swap) ?_ (fun _ _ _ _ h => Prod.swap_injective h) ?_
    · rintro ⟨i,j⟩ h
      simp only [mem_filter, mem_product] at h ⊢
      exact ⟨⟨h.1.2,h.1.1⟩, not_lt_of_ge h.2.le⟩
    · rintro ⟨i,j⟩ h
      simp only [mem_filter, mem_product] at h
      have ne : i ≠ j := by
        intro e
        exact mem_compl.mp h.1.2 (e ▸ h.1.1)
      exact ⟨(j,i), mem_filter.mpr ⟨mem_product.mpr ⟨h.1.2,h.1.1⟩,
        lt_of_le_of_ne (le_of_not_gt h.2) ne⟩, rfl⟩
  unfold sign swap
  rw [← pow_add, count, filter_card_add_filter_neg_card_eq_card, card_product,
    card_compl, Fintype.card_fin]

/-- Orientation of a map's domain or codomain space (`extrinsic` or `intrinsic`). -/
inductive OrientationKind where
  | extrinsic
  | intrinsic
  deriving DecidableEq

/-- Extrinsic-first pairing on a space of orientation `k`: for an `intrinsic`
space the measurement is extrinsic and stands first (`pairing`); for an
`extrinsic` space the measurement is intrinsic and stands second (`reverse`). -/
def ordered (K : Type) [Field K] (n : ℕ) (k : OrientationKind) :
    MV K n ≃ₗ[K] Dual K (MV K n) :=
  match k with
  | .extrinsic => reverse (K := K) (X := MV K n) (D := MV K n) (pairing K n)
  | .intrinsic => pairing K n

/-- Sign factor comparing extrinsic-first ordering against measurement-first
ordering on blade `s`: `swap K s` on an `extrinsic` space and `1` on an
`intrinsic` space. -/
def correction (K : Type) [Field K] (k : OrientationKind) (s : Blade n) : K :=
  match k with
  | .extrinsic => swap K s
  | .intrinsic => 1

private theorem ordered_right (x : MV K n) (s : Blade n) (k : OrientationKind) :
    ordered K n k x (blade s) = correction K k s * pairing K n x (blade s) := by
  cases k
  · simp only [ordered, correction, reverse_apply, left_blade, right_blade]
    rw [← swap_sign, mul_mul_mul_comm, sign_cancel, mul_one, mul_comm]
  · simp [ordered, correction]

private theorem ordered_left (x : MV K n) (s : Blade n) (k : OrientationKind) :
    ordered K n k (blade s) x = correction K k s * pairing K n (blade s) x := by
  cases k
  · simp only [ordered, correction, reverse_apply, left_blade, right_blade]
    rw [← swap_sign, mul_comm (sign K s sᶜ), mul_mul_mul_comm, sign_cancel, mul_one, mul_comm]
  · simp [ordered, correction]

/-- Entrywise comparison between the extrinsic-first adjugate and the
measurement-first adjugate of `A`: each extrinsic side contributes its grade-
and dimension-dependent `swap` sign, so signs can vary across entries of a
mixed-grade map. -/
theorem entry_sign (A : MV K n →ₗ[K] MV K m) (p q : OrientationKind)
    (s : Blade n) (t : Blade m) :
    adj (ordered K n p) (ordered K m q) A (blade t) sᶜ =
      correction K p s * correction K q t *
      adj (pairing K n) (pairing K m) A (blade t) sᶜ := by
  have h := reading (ordered K n p) (ordered K m q) A (blade t) (blade s)
  rw [ordered_right, ordered_left, ← reading (pairing K n) (pairing K m),
    right_blade, right_blade] at h
  have hc : correction K p s * correction K p s = 1 := by
    cases p
    · simp only [correction, ← swap_sign, mul_mul_mul_comm (sign K s sᶜ)
        (sign K sᶜ s) (sign K s sᶜ) (sign K sᶜ s), sign_cancel, one_mul]
    · simp [correction]
  have hne : sign K sᶜ s ≠ 0 :=
    left_ne_zero_of_mul
      (by rw [sign_cancel]; exact one_ne_zero : sign K sᶜ s * sign K sᶜ s ≠ 0)
  apply mul_right_cancel₀ hne
  rw [mul_assoc (correction K p s * _), mul_assoc, ← h, ← mul_assoc, hc, one_mul]

end Blades

/-- info: 'Extensors.Adjugate.reading' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms reading

/-- info: 'Extensors.Adjugate.unique' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms unique

/-- info: 'Extensors.Adjugate.composition' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms composition

/-- info: 'Extensors.Adjugate.twice' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms twice

/-- info: 'Extensors.Adjugate.wedge_reading' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms wedge_reading

/-- info: 'Extensors.Adjugate.entry_sign' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms entry_sign

end
end Extensors.Adjugate
