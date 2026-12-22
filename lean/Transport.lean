import Adjugate
import Mathlib.Algebra.Order.Field.Basic

/-!
# Reciprocity and dissipation in transport

Reciprocity determines which part of a transport response contributes
power. The sign of that power depends on the material. For example, a
negative scalar mobility obeys reciprocity yet supplies power, as shown
at unit drive in `negative_mobility`.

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

## Main definitions

* `Extensors.Transport.response`: coupled drive-to-flux response
  `A.comp (M.comp (adj P Q A))` built from carrier advection `A`, mobility
  `M`, and the adjugate `adj P Q A`.
* `Extensors.Transport.reciprocal`: Onsager–Casimir reciprocity relation
  `P f (M g) = P g (N f)` relating responses in opposite magnetic fields.
* `Extensors.Transport.evenPart`, `Extensors.Transport.oddPart`: average
  `(B + C) / 2` and half-difference `(B - C) / 2` of any pair of responses
  `(B, C)`; under `reciprocal Q B C`, these are symmetric and antisymmetric,
  with `oddPart` carrying zero power and (over characteristic zero) `evenPart`
  carrying all power.
* `Extensors.Transport.passive`: nonnegativity of power `0 ≤ P f (T f)`.

## Main results

* `Extensors.Transport.power`: drive–flux power equals force–velocity power
  at the pulled-back net force `adj P Q A d`.
* `Extensors.Transport.field_reversal`, `Extensors.Transport.response_adjugate`:
  reciprocity of the carrier mobility transfers directly to `response`, and
  reversing the field takes `response` to its adjugate.
* `Extensors.Transport.odd_power`, `Extensors.Transport.even_power`: under
  reciprocity, the odd part contributes zero power, and over a field of
  characteristic zero the even part accounts for all power.
* `Extensors.Transport.passive_iff`, `Extensors.Transport.dissipation`:
  passivity of `response` is equivalent to passivity of `M` on the image of
  `adj P Q A`.
* `Extensors.Transport.negative_mobility`: counterexample showing reciprocity
  alone does not imply passivity.

## Implementation notes

* Physical roles of the type parameters:
  * `V`: carrier velocities, paired with forces `F` via `P : F ≃ₗ[K] Dual K V`.
  * `J`: coupled fluxes, paired with drives `D` via `Q : D ≃ₗ[K] Dual K J`.
  * `A : V →ₗ[K] J`: carrier advection mapping velocity to transported fluxes.
  * `M, N : F →ₗ[K] V`: carrier mobilities in opposite magnetic fields.
* No metric or inner product is used anywhere; only the linear equivalences
  `P` and `Q` identifying measurements with dual functionals enter. The
  ordering `[LinearOrder K]` enters only in the final passivity section.
-/

namespace Extensors.Transport

open Module Extensors.Adjugate
set_option autoImplicit false
noncomputable section

-- `V` = carrier velocity, `F` = force on carrier, `J` = coupled fluxes, `D` = drives.
-- `P` pairs force with velocity; `Q` pairs drive with flux.
-- `A` advects velocity to fluxes; `M` and `N` are mobilities in opposite magnetic fields.
variable {K V F J D : Type} [Field K]
  [AddCommGroup V] [Module K V] [AddCommGroup F] [Module K F]
  [AddCommGroup J] [Module K J] [AddCommGroup D] [Module K D]
  (P : F ≃ₗ[K] Dual K V) (Q : D ≃ₗ[K] Dual K J)
  (A : V →ₗ[K] J) (M N : F →ₗ[K] V)

/-! ### Coupled response and carrier power -/

/-- Coupled transport response `D →ₗ[K] J` obtained by pulling drives back to
carrier forces via `adj P Q A`, applying mobility `M`, and advecting by `A`. -/
def response : D →ₗ[K] J := A.comp (M.comp (adj P Q A))

/-- Power measured from drives and coupled fluxes equals the mechanical power
of the pulled-back carrier forces acting through mobility `M`. -/
theorem power (d e : D) :
    Q d (response P Q A M e) = P (adj P Q A d) (M (adj P Q A e)) :=
  (reading P Q A d _).symm

/-- Whenever opposing drives exert zero net force on the carrier (`adj P Q A d = 0`),
the coupled flux response vanishes. -/
theorem cancelled (d : D) (h : adj P Q A d = 0) : response P Q A M d = 0 := by
  simp [response, h]

/-! ### Field-reversal reciprocity and even-odd decomposition -/

/-- Onsager–Casimir reciprocity between two linear responses `M` and `N`
(for example, mobilities in opposite magnetic fields): `P f (M g) = P g (N f)`. -/
def reciprocal : Prop := ∀ f g, P f (M g) = P g (N f)

/-- If reversing the magnetic field swaps carrier mobilities `M` and `N` in the
sense of `reciprocal`, the same reciprocity holds for the coupled responses. -/
theorem field_reversal (h : reciprocal P M N) :
    reciprocal Q (response P Q A M) (response P Q A N) := by
  intro d e
  rw [power, power, h _ _]

/-- At zero magnetic field (`M = N`), symmetric carrier mobility yields a
symmetric coupled transport response. -/
theorem symmetric (h : reciprocal P M M) :
    reciprocal Q (response P Q A M) (response P Q A M) :=
  field_reversal P Q A M M h

/-- In finite dimensions, field-reversal reciprocity implies that taking the
adjugate of the coupled response in one field yields the response in the
reversed field. -/
theorem response_adjugate [FiniteDimensional K J] (h : reciprocal P M N) :
    adj (reverse Q) Q (response P Q A M) = response P Q A N := by
  symm
  apply unique
  intro d e
  rw [reverse_apply]
  exact (field_reversal P Q A M N h d e).symm

/-- Field-even average `(B + C) / 2` of any pair of responses `B` and `C`. -/
def evenPart (B C : D →ₗ[K] J) : D →ₗ[K] J := (2 : K)⁻¹ • (B + C)

/-- Field-odd half-difference `(B - C) / 2` of any pair of responses `B` and `C`. -/
def oddPart (B C : D →ₗ[K] J) : D →ₗ[K] J := (2 : K)⁻¹ • (B - C)

variable (B C : D →ₗ[K] J)

/-- When `B` and `C` satisfy reciprocity, their field-even part is symmetric. -/
theorem even_symmetric (h : reciprocal Q B C) :
    reciprocal Q (evenPart B C) (evenPart B C) := by
  intro d e
  simp only [evenPart, LinearMap.smul_apply, LinearMap.add_apply, map_smul, map_add]
  rw [h d e, h e d, add_comm]

/-- When `B` and `C` satisfy reciprocity, their field-odd part is antisymmetric. -/
theorem odd_antisymmetric (h : reciprocal Q B C) (d e : D) :
    Q d (oddPart B C e) = -Q e (oddPart B C d) := by
  simp only [oddPart, LinearMap.smul_apply, LinearMap.sub_apply, map_smul, map_sub]
  rw [h d e, h e d, ← smul_neg, neg_sub]

/-- Under reciprocity, the field-odd part contributes zero power on every drive. -/
theorem odd_power (h : reciprocal Q B C) (d : D) : Q d (oddPart B C d) = 0 := by
  simp [oddPart, h d d]

/-- Under reciprocity over a characteristic-zero field (`2 ≠ 0`), the
field-even part accounts for all power contributed by `B`. -/
theorem even_power [CharZero K] (h : reciprocal Q B C) (d : D) :
    Q d (evenPart B C d) = Q d (B d) := by
  simp only [evenPart, LinearMap.smul_apply, LinearMap.add_apply, map_smul, map_add, h d d,
    smul_eq_mul]
  rw [← two_mul, inv_mul_cancel_left₀ two_ne_zero]

/-! ### Passivity, dissipation, and counterexample -/

section Passivity

variable [LinearOrder K]

/-- A linear response `T` is passive if its power `P f (T f)` is nonnegative
for every input `f`. -/
def passive (T : F →ₗ[K] V) : Prop := ∀ f, 0 ≤ P f (T f)

/-- The coupled response is passive for all drives if and only if the carrier
mobility `M` is passive on every net force in the image of `adj P Q A`. -/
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

/-- Every passive carrier mobility produces a passive coupled transport response. -/
theorem dissipation (h : passive P M) : passive Q (response P Q A M) :=
  (passive_iff P Q A M).mpr fun f _ => h f

/-- When `B` and `C` satisfy field-reversal reciprocity, passivity of `B`
transfers unchanged to its symmetric part `evenPart B C`. -/
theorem even_dissipation [IsStrictOrderedRing K] (h : reciprocal Q B C) (hp : passive Q B) :
    passive Q (evenPart B C) := by
  intro d
  rw [even_power Q B C h]
  exact hp d

/-- Standard scalar multiplication pairing `K ≃ₗ[K] Dual K K` used for the
one-dimensional counterexample below. -/
def scalarPair (K : Type) [Field K] : K ≃ₗ[K] Dual K K :=
  (LinearMap.ringLmapEquivSelf K K K).symm

omit [LinearOrder K] in
/-- Evaluating `scalarPair K x` on `y` yields `y * x`. -/
theorem scalar_reading (x y : K) : scalarPair K x y = y * x := rfl

/-- Negative scalar mobility `-id` obeys reciprocity yet fails passivity,
yielding power `-1` at unit drive. -/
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

end Passivity

/-- info: 'Extensors.Transport.power' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms power

/-- info: 'Extensors.Transport.field_reversal' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms field_reversal

/-- info: 'Extensors.Transport.response_adjugate' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms response_adjugate

/-- info: 'Extensors.Transport.symmetric' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms symmetric

/-- info: 'Extensors.Transport.even_symmetric' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms even_symmetric

/-- info: 'Extensors.Transport.odd_antisymmetric' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms odd_antisymmetric

/-- info: 'Extensors.Transport.odd_power' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms odd_power

/-- info: 'Extensors.Transport.even_power' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms even_power

/-- info: 'Extensors.Transport.passive_iff' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms passive_iff

/-- info: 'Extensors.Transport.dissipation' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms dissipation

/-- info: 'Extensors.Transport.even_dissipation' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms even_dissipation

/-- info: 'Extensors.Transport.negative_mobility' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms negative_mobility

end
end Extensors.Transport
