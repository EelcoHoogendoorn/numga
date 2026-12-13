import Adjugate
import Mathlib.Algebra.Order.Field.Basic

/-!
# Reciprocity and dissipation in transport

Reciprocity determines which part of a transport response contributes
power. The sign of that power depends on the material. For example, a
negative scalar mobility obeys reciprocity and supplies power at every
nonzero drive.

A carrier can transport several quantities at once. In a thermocouple,
for instance, an electric field and a temperature gradient both exert a
force on the same carrier. The forces can cancel even when both drives
are present. The power measured from the drives and fluxes equals the
power of the net force acting at the carrier's velocity. The response
dissipates nonnegative power for every drive precisely when the mobility
does so for every force the drives can produce.

If reversing a magnetic field takes the mobility to its adjugate, it
also takes the response from drives to fluxes to its adjugate. The part
of the response that changes sign with the field is antisymmetric and
contributes no power. The symmetric part accounts for all the power.
-/

namespace Extensors.Transport

open Module Extensors.Adjugate
set_option autoImplicit false
noncomputable section

variable {K V F J D : Type} [Field K]
  [AddCommGroup V] [Module K V] [AddCommGroup F] [Module K F]
  [AddCommGroup J] [Module K J] [AddCommGroup D] [Module K D]
  (P : F ≃ₗ[K] Dual K V) (Q : D ≃ₗ[K] Dual K J)
  (A : V →ₗ[K] J) (M N : F →ₗ[K] V)

def response : D →ₗ[K] J := A.comp (M.comp (adj P Q A))

theorem power (d e : D) :
    Q d (response P Q A M e) = P (adj P Q A d) (M (adj P Q A e)) :=
  (reading P Q A d _).symm

theorem cancelled (d : D) (h : adj P Q A d = 0) : response P Q A M d = 0 := by
  simp [response, h]

/-- M and N are the mobilities in opposite magnetic fields. -/
def reciprocal : Prop := ∀ f g, P f (M g) = P g (N f)

theorem field_reversal (h : reciprocal P M N) :
    reciprocal Q (response P Q A M) (response P Q A N) := by
  intro d e
  rw [power, power, h _ _]

theorem symmetric (h : reciprocal P M M) :
    reciprocal Q (response P Q A M) (response P Q A M) :=
  field_reversal P Q A M M h

theorem response_adjugate [FiniteDimensional K J] (h : reciprocal P M N) :
    adj (reverse Q) Q (response P Q A M) = response P Q A N := by
  symm
  apply unique
  intro d e
  rw [reverse_apply]
  exact (field_reversal P Q A M N h d e).symm

def evenPart (B C : D →ₗ[K] J) := (2 : K)⁻¹ • (B + C)
def oddPart (B C : D →ₗ[K] J) := (2 : K)⁻¹ • (B - C)

variable (B C : D →ₗ[K] J)

theorem even_symmetric (h : reciprocal Q B C) :
    reciprocal Q (evenPart B C) (evenPart B C) := by
  intro d e
  simp only [evenPart, LinearMap.smul_apply, LinearMap.add_apply, map_smul, map_add]
  rw [h d e, h e d, add_comm]

theorem odd_antisymmetric (h : reciprocal Q B C) (d e : D) :
    Q d (oddPart B C e) = -Q e (oddPart B C d) := by
  simp only [oddPart, LinearMap.smul_apply, LinearMap.sub_apply, map_smul, map_sub]
  rw [h d e, h e d, ← smul_neg, neg_sub]

theorem odd_power (h : reciprocal Q B C) (d : D) : Q d (oddPart B C d) = 0 := by
  simp [oddPart, h d d]

theorem even_power [CharZero K] (h : reciprocal Q B C) (d : D) :
    Q d (evenPart B C d) = Q d (B d) := by
  simp only [evenPart, LinearMap.smul_apply, LinearMap.add_apply, map_smul, map_add, h d d,
    smul_eq_mul]
  rw [← two_mul, inv_mul_cancel_left₀ two_ne_zero]

variable [LinearOrder K]

def passive (T : F →ₗ[K] V) := ∀ f, 0 ≤ P f (T f)

theorem passive_iff :
    passive Q (response P Q A M) ↔
      ∀ f ∈ LinearMap.range (adj P Q A), 0 ≤ P f (M f) := by
  constructor
  · rintro h _ ⟨d,rfl⟩
    rw [← power]
    exact h d
  · intro h d
    rw [power]
    exact h _ ⟨d,rfl⟩

theorem dissipation (h : passive P M) : passive Q (response P Q A M) :=
  (passive_iff P Q A M).mpr fun f _ => h f

theorem even_dissipation [IsStrictOrderedRing K] (h : reciprocal Q B C) (hp : passive Q B) :
    passive Q (evenPart B C) := by
  intro d
  rw [even_power Q B C h]
  exact hp d

def scalarPair (K : Type) [Field K] : K ≃ₗ[K] Dual K K :=
  (LinearMap.ringLmapEquivSelf K K K).symm

omit [LinearOrder K] in
theorem scalar_reading (x y : K) : scalarPair K x y = y * x := rfl

/-- A reciprocal law can supply power. At unit drive its dissipation is minus one. -/
theorem negative_mobility (K : Type) [Field K] [LinearOrder K] [IsStrictOrderedRing K] :
    reciprocal (scalarPair K) (-LinearMap.id) (-LinearMap.id) ∧
    ¬ passive (scalarPair K) (-LinearMap.id) := by
  constructor
  · intro x y
    simp [scalar_reading, mul_comm]
  · intro h
    have hu := h 1
    simp [scalar_reading] at hu
    exact (not_le_of_gt (zero_lt_one : (0 : K) < 1)) hu

#print axioms response_adjugate
#print axioms symmetric
#print axioms even_symmetric
#print axioms odd_antisymmetric
#print axioms odd_power
#print axioms passive_iff
#print axioms dissipation
#print axioms even_dissipation
#print axioms negative_mobility
end
end Extensors.Transport
