import Completeness
import Mathlib.LinearAlgebra.Dual.Lemmas
import Mathlib.LinearAlgebra.StdBasis
import Mathlib.Tactic.Ring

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
and to zero with every other blade of complementary grade. This works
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
-/

namespace Extensors.Adjugate

open Module Finset
set_option autoImplicit false
noncomputable section

variable {K X Y Z D F G : Type} [Field K]
  [AddCommGroup X] [Module K X] [AddCommGroup D] [Module K D]
  [AddCommGroup Y] [Module K Y] [AddCommGroup F] [Module K F]
  [AddCommGroup Z] [Module K Z] [AddCommGroup G] [Module K G]

variable (P : D ≃ₗ[K] Dual K X) (Q : F ≃ₗ[K] Dual K Y) (R : G ≃ₗ[K] Dual K Z)

def adj (A : X →ₗ[K] Y) : F →ₗ[K] D :=
  P.symm.toLinearMap.comp (A.dualMap.comp Q.toLinearMap)

theorem reading (A : X →ₗ[K] Y) (c : F) (x : X) :
    P (adj P Q A c) x = Q c (A x) := by simp [adj]

theorem unique (A : X →ₗ[K] Y) (B : F →ₗ[K] D)
    (h : ∀ c x, P (B c) x = Q c (A x)) : B = adj P Q A := by
  refine LinearMap.ext fun c => P.injective (LinearMap.ext fun x => ?_)
  rw [h, reading]

theorem composition (A : X →ₗ[K] Y) (B : Y →ₗ[K] Z) :
    adj P R (B.comp A) = (adj P Q A).comp (adj Q R B) := by
  symm
  apply unique
  intro c x
  rw [LinearMap.comp_apply, reading, reading]
  rfl

variable [FiniteDimensional K X] [FiniteDimensional K Y]

def reverse : X ≃ₗ[K] Dual K D := (evalEquiv K X).trans P.dualMap

theorem reverse_apply (x : X) (c : D) : reverse P x c = P c x := rfl

theorem twice (A : X →ₗ[K] Y) :
    adj (reverse Q) (reverse P) (adj P Q A) = A := by
  symm
  apply unique
  intro x c
  rw [reverse_apply, reverse_apply, reading]

section Blades

variable {n m : ℕ}

def signedComplement (K : Type) [Field K] (n : ℕ) : MV K n ≃ₗ[K] MV K n where
  toFun := complement
  invFun := undoComplement
  left_inv := undo_complement
  right_inv x := by
    funext s
    simp [complement, undoComplement, mul_assoc, sign_cancel]
  map_add' x y := by ext s; simp [complement, add_mul]
  map_smul' c x := by ext s; simp [complement, mul_assoc]

/-- Every functional has a unique representative, including in a null metric. -/
def pairing (K : Type) [Field K] (n : ℕ) : MV K n ≃ₗ[K] Dual K (MV K n) :=
  (signedComplement K n).trans (Pi.basisFun K (Blade n)).toDualEquiv

theorem basis_blade (s : Blade n) : Pi.basisFun K (Blade n) s = (blade s : MV K n) := by
  ext t
  simp [blade, Pi.single_apply]

theorem right_blade (x : MV K n) (s : Blade n) :
    pairing K n x (blade s) = x sᶜ * sign K sᶜ s := by
  rw [← basis_blade]
  change (Pi.basisFun K (Blade n)).toDual (complement x) _ = _
  rw [Basis.toDual_apply_left, Pi.basisFun_repr]
  rfl

theorem left_blade (x : MV K n) (s : Blade n) :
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

theorem wedge_reading (x : MV K n) (s : Blade n) :
    pairing K n x (blade s) = wedgeBlade x s univ := by
  have h := volume_coefficient x sᶜ
  unfold wedgeComplement at h
  rw [compl_compl, Pi.smul_apply, smul_eq_mul] at h
  rw [right_blade, ← h, mul_right_comm, sign_cancel, one_mul]

def swap (K : Type) [Field K] (s : Blade n) : K := (-1) ^ (s.card * (n - s.card))

theorem swap_sign (s : Blade n) : sign K s sᶜ * sign K sᶜ s = swap K s := by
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

/-- An extrinsic input puts the measurement second. -/
def ordered (K : Type) [Field K] (n : ℕ) (extrinsic : Bool) :
    MV K n ≃ₗ[K] Dual K (MV K n) :=
  if extrinsic then reverse (K := K) (X := MV K n) (D := MV K n) (pairing K n) else pairing K n

def correction (K : Type) [Field K] (p : Bool) (s : Blade n) : K :=
  if p then swap K s else 1

theorem ordered_right (x : MV K n) (s : Blade n) (p : Bool) :
    ordered K n p x (blade s) = correction K p s * pairing K n x (blade s) := by
  cases p
  · simp [ordered, correction]
  · simp only [ordered, correction, if_true, reverse_apply, left_blade, right_blade]
    rw [← swap_sign, mul_mul_mul_comm, sign_cancel, mul_one, mul_comm]

theorem ordered_left (x : MV K n) (s : Blade n) (p : Bool) :
    ordered K n p (blade s) x = correction K p s * pairing K n (blade s) x := by
  cases p
  · simp [ordered, correction]
  · simp only [ordered, correction, if_true, reverse_apply, left_blade, right_blade]
    rw [← swap_sign, mul_comm (sign K s sᶜ), mul_mul_mul_comm, sign_cancel, mul_one, mul_comm]

/-- Each extrinsic side contributes its own sign, even within a mixed-grade map. -/
theorem entry_sign (A : MV K n →ₗ[K] MV K m) (p q : Bool) (s : Blade n) (t : Blade m) :
    adj (ordered K n p) (ordered K m q) A (blade t) sᶜ =
      correction K p s * correction K q t *
      adj (pairing K n) (pairing K m) A (blade t) sᶜ := by
  have h := reading (ordered K n p) (ordered K m q) A (blade t) (blade s)
  rw [ordered_right, ordered_left, ← reading (pairing K n) (pairing K m),
    right_blade, right_blade] at h
  have hc : correction K p s * correction K p s = 1 := by
    cases p
    · simp [correction]
    · simp only [correction, if_true, ← swap_sign, mul_mul_mul_comm (sign K s sᶜ)
        (sign K sᶜ s) (sign K s sᶜ) (sign K sᶜ s), sign_cancel, one_mul]
  apply mul_right_cancel₀ (show sign K sᶜ s ≠ 0 from
    left_ne_zero_of_mul (by rw [sign_cancel]; exact one_ne_zero : sign K sᶜ s * sign K sᶜ s ≠ 0))
  rw [mul_assoc (correction K p s * _), mul_assoc, ← h, ← mul_assoc, hc, one_mul]

#print axioms wedge_reading
#print axioms entry_sign
#print axioms composition
#print axioms unique
#print axioms twice
end Blades
end
end Extensors.Adjugate
