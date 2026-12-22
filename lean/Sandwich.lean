import Orientation
import Mathlib.LinearAlgebra.CliffordAlgebra.Inversion
import Mathlib.LinearAlgebra.Matrix.SchurComplement
import Mathlib.LinearAlgebra.Matrix.ToLin
import Mathlib.Tactic.Abel
import Mathlib.Tactic.LinearCombination

/-!
# Grade-involution sandwich and reflections

Reflecting a plane `v` in a mirror `m` sends `v` to `-m * v * m⁻¹` inside a
Clifford algebra. Multiplying two reflected planes cancels the two minus signs
to give `m * (u * v) * m⁻¹`, and each further factor contributes another minus
sign. Reflecting a multivector `x` of arbitrary grade therefore negates its odd
grades via the grade involution `involute x`.

For any vector `m` whose quadratic form value `Q m` is invertible over a
commutative ring `R`, the reflection map
`mirror Q m v = v - (⅟(Q m) * QuadraticMap.polar Q m v) • m` is an isometry of
`Q`. In any finite basis, `mirror Q m` has determinant `-1`. Because
invertibility is required only on `Q m`, the construction covers degenerate
quadratic forms, such as the quadratic form of projective geometric algebra. On
every element `x` of `CliffordAlgebra Q`, the sandwich
`ι Q m * involute x * ⅟(ι Q m)` agrees with the induced algebra map
`CliffordAlgebra.map (mirror Q m) x`, and applying two reflections in
succession cancels both involutions.

Over a commutative ring with `2` invertible, Mathlib's linear equivalence
`equivExterior Q` commutes with every isometry of `Q`, so transporting the
sandwich across `equivExterior Q` yields
`ExteriorAlgebra.map (mirror Q m).toLinearMap`. Over a field with `2`
invertible, the transported sandwich gives `Orientation.reflect` on extrinsic
elements, and its negative gives `Orientation.reflect` on intrinsic elements.

## Main definitions

* `Extensors.Sandwich.mirror`: the reflection isometry `Q →qᵢ Q` sending `v` to
  `v - (⅟(Q m) * QuadraticMap.polar Q m v) • m`, requiring only
  `[Invertible (Q m)]`.

## Main results

* `Extensors.Sandwich.mirror_self`: `mirror Q m` negates `m`.
* `Extensors.Sandwich.sandwich`: `ι Q m * involute x * ⅟(ι Q m)` equals
  `CliffordAlgebra.map (mirror Q m) x` for every `x : CliffordAlgebra Q`.
* `Extensors.Sandwich.sandwich_sandwich`: composing two mirror sandwiches
  cancels the two grade involutions.
* `Extensors.Sandwich.det_mirror`: `mirror Q m` has determinant `-1` in any
  finite basis.
* `Extensors.Sandwich.equivExterior_map`: over a commutative ring with `2`
  invertible, Mathlib's `equivExterior Q` commutes with `CliffordAlgebra.map f`
  for every isometry `f : Q →qᵢ Q`.
* `Extensors.Sandwich.sandwich_exterior`, `Extensors.Sandwich.sandwich_reflect`,
  `Extensors.Sandwich.neg_sandwich_reflect`: over a commutative ring with `2`
  invertible, transporting the sandwich across `equivExterior Q` gives
  `ExteriorAlgebra.map (mirror Q m).toLinearMap`; over a field with `2`
  invertible, the sandwich and its negative realize `Orientation.reflect` on
  extrinsic and intrinsic elements.

## Implementation notes

* Both `[Invertible (Q m)]` and `[Invertible (ι Q m)]` appear on the sandwich
  theorems, matching Mathlib's `CliffordAlgebra.ι_mul_ι_mul_invOf_ι` in
  `Mathlib.LinearAlgebra.CliffordAlgebra.Inversion`.
* `mirror`, `sandwich`, `sandwich_sandwich`, and `det_mirror` require no
  nondegeneracy hypothesis on `Q` beyond `[Invertible (Q m)]`.
* `[Invertible (2 : R)]` enters in `section Exterior` (over a commutative ring
  `R`) because Mathlib's `equivExterior` requires `2` to be invertible.
  `section Reflection` additionally assumes a field `K` because
  `Orientation.reflect` is defined over a field.
* `Mathlib.LinearAlgebra.Matrix.SchurComplement` is imported for the rank-one
  determinant identity `Matrix.det_one_add_replicateCol_mul_replicateRow` in
  `det_mirror`, alongside `Matrix.ToLin`, `Tactic.Abel`, and
  `Tactic.LinearCombination`.
-/

namespace Extensors.Sandwich

open CliffordAlgebra Module
set_option autoImplicit false
noncomputable section

/-! ### Reflection isometry and Clifford sandwich -/

section Mirror

variable {R M : Type} [CommRing R] [AddCommGroup M] [Module R M] (Q : QuadraticForm R M)

/-- Isometry `Q →qᵢ Q` sending `v` to
`v - (⅟(Q m) * QuadraticMap.polar Q m v) • m`, defined whenever `Q m` is
invertible (including degenerate `Q`). -/
def mirror (m : M) [Invertible (Q m)] : Q →qᵢ Q where
  toFun v := v - (⅟(Q m) * QuadraticMap.polar Q m v) • m
  map_add' v w := by
    rw [QuadraticMap.polar_add_right, mul_add, add_smul]
    abel
  map_smul' r v := by
    simp only [QuadraticMap.polar_smul_right, RingHom.id_apply, smul_sub, smul_smul, smul_eq_mul]
    rw [mul_left_comm]
  map_app' v := by
    have hq : ⅟(Q m) * Q m = 1 := invOf_mul_self _
    change Q (v - (⅟(Q m) * QuadraticMap.polar Q m v) • m) = Q v
    rw [sub_eq_add_neg, ← neg_smul, QuadraticMap.map_add (⇑Q), QuadraticMap.map_smul,
      QuadraticMap.polar_smul_right, QuadraticMap.polar_comm (⇑Q) v m]
    simp only [smul_eq_mul]
    linear_combination (QuadraticMap.polar Q m v) ^ 2 * ⅟(Q m) * hq

/-- Explicit formula for `mirror Q m v`. -/
theorem mirror_apply (m : M) [Invertible (Q m)] (v : M) :
    mirror Q m v = v - (⅟(Q m) * QuadraticMap.polar Q m v) • m := rfl

/-- Applying `mirror Q m` to `m` negates `m`. -/
theorem mirror_self (m : M) [Invertible (Q m)] : mirror Q m m = -m := by
  rw [mirror_apply, QuadraticMap.polar_self, two_smul, ← two_mul, mul_left_comm, invOf_mul_self,
    mul_one, two_smul]
  abel

/-- Any isometry map `CliffordAlgebra.map f` commutes with the grade involution
`involute`. -/
theorem map_involute (f : Q →qᵢ Q) (x : CliffordAlgebra Q) :
    CliffordAlgebra.map f (involute x) = involute (CliffordAlgebra.map f x) := by
  induction x using CliffordAlgebra.induction with
  | algebraMap r => simp only [AlgHom.commutes]
  | ι v => simp only [involute_ι, map_neg, map_apply_ι]
  | mul a b ha hb => simp only [map_mul, ha, hb]
  | add a b ha hb => simp only [map_add, ha, hb]

/-- The grade-involution sandwich `ι Q m * involute x * ⅟(ι Q m)` equals the
induced isometry map `CliffordAlgebra.map (mirror Q m) x` on every grade,
covering degenerate quadratic forms whenever `Q m` is invertible. -/
theorem sandwich (m : M) [Invertible (Q m)] [Invertible (ι Q m)] (x : CliffordAlgebra Q) :
    ι Q m * involute x * ⅟(ι Q m) = CliffordAlgebra.map (mirror Q m) x := by
  induction x using CliffordAlgebra.induction with
  | algebraMap r =>
    rw [AlgHom.commutes, AlgHom.commutes, ← Algebra.commutes, mul_assoc, mul_invOf_self, mul_one]
  | ι v =>
    rw [involute_ι, mul_neg, neg_mul, ι_mul_ι_mul_invOf_ι, ← map_neg, neg_sub, map_apply_ι,
      mirror_apply]
  | mul a b ha hb =>
    rw [map_mul, map_mul, ← ha, ← hb]
    simp only [mul_assoc, invOf_mul_cancel_left']
  | add a b ha hb => rw [map_add, mul_add, add_mul, map_add, ha, hb]

/-- Composing two mirror sandwiches cancels both grade involutions and equals
the composition of the two induced mirror maps. -/
theorem sandwich_sandwich (m₁ m₂ : M) [Invertible (Q m₁)] [Invertible (ι Q m₁)]
    [Invertible (Q m₂)] [Invertible (ι Q m₂)] (x : CliffordAlgebra Q) :
    ι Q m₁ * (ι Q m₂ * x * ⅟(ι Q m₂)) * ⅟(ι Q m₁) =
      CliffordAlgebra.map (mirror Q m₁) (CliffordAlgebra.map (mirror Q m₂) x) := by
  have h₂ := sandwich Q m₂ (involute x)
  rw [involute_involute] at h₂
  have h₁ := sandwich Q m₁ (involute (ι Q m₂ * x * ⅟(ι Q m₂)))
  rw [involute_involute] at h₁
  rw [h₁, h₂, map_involute, map_involute, map_involute, involute_involute]

/-- In any finite basis `b`, the reflection isometry `mirror Q m` has
determinant `-1`. -/
theorem det_mirror {ι : Type} [Fintype ι] (b : Basis ι R M) (m : M) [Invertible (Q m)] :
    LinearMap.det (mirror Q m).toLinearMap = -1 := by
  classical
  let φ : M →ₗ[R] R := ⅟(Q m) • QuadraticMap.polarBilin Q m
  have hφ : ∀ v, φ v = ⅟(Q m) * QuadraticMap.polar Q m v := fun v => rfl
  have hm : φ m = 2 := by
    rw [hφ, QuadraticMap.polar_self, two_smul, ← two_mul, mul_left_comm, invOf_mul_self, mul_one]
  have hmat : LinearMap.toMatrix b b (mirror Q m).toLinearMap =
      1 + Matrix.replicateCol Unit (fun i => -b.repr m i) *
        Matrix.replicateRow Unit (fun j => φ (b j)) := by
    ext i j
    rw [LinearMap.toMatrix_apply]
    change b.repr (mirror Q m (b j)) i = _
    rw [mirror_apply, ← hφ]
    simp only [map_sub, map_smul, Finsupp.sub_apply, Finsupp.smul_apply, Basis.repr_self,
      smul_eq_mul, Matrix.add_apply, Matrix.mul_apply, Matrix.replicateCol_apply,
      Matrix.replicateRow_apply, Finset.univ_unique, Finset.sum_singleton, Matrix.one_apply,
      Finsupp.single_apply]
    by_cases hij : i = j
    · simp [hij]
      ring
    · simp [hij, Ne.symm hij]
      ring
  have hsum : ∑ j, φ (b j) * b.repr m j = φ m := by
    conv_rhs => rw [← b.sum_repr m]
    simp only [map_sum, map_smul, smul_eq_mul, mul_comm]
  rw [← LinearMap.det_toMatrix b, hmat, Matrix.det_one_add_replicateCol_mul_replicateRow]
  simp only [dotProduct, mul_neg, Finset.sum_neg_distrib, hsum, hm]
  norm_num

/-! ### Compatibility with the exterior algebra and orientation reflection -/

/-- Left contraction by `d` after `ExteriorAlgebra.map g` equals
`ExteriorAlgebra.map g` after left contraction by `d ∘ₗ g`. -/
theorem contractLeft_map (g : M →ₗ[R] M) (d : Dual R M) (y : ExteriorAlgebra R M) :
    contractLeft d (ExteriorAlgebra.map g y) =
      ExteriorAlgebra.map g (contractLeft (d ∘ₗ g) y) := by
  induction y using CliffordAlgebra.left_induction with
  | algebraMap r => simp [contractLeft_algebraMap]
  | add x y hx hy => simp only [map_add, hx, hy]
  | ι_mul x v hx =>
    change contractLeft d (ExteriorAlgebra.map g (ExteriorAlgebra.ι R v * x)) =
      ExteriorAlgebra.map g (contractLeft (d ∘ₗ g) (ExteriorAlgebra.ι R v * x))
    rw [map_mul, ExteriorAlgebra.map_apply_ι, contractLeft_ι_mul, contractLeft_ι_mul, hx, map_sub,
      map_smul, map_mul, ExteriorAlgebra.map_apply_ι]
    rfl

section Exterior

variable [Invertible (2 : R)]

/-- An isometry `f : Q →qᵢ Q` preserves the associated bilinear form of `-Q`. -/
theorem associated_isometry (f : Q →qᵢ Q) (m : M) :
    (QuadraticMap.associated (R := R) (M := M) (-Q) (f m)) ∘ₗ f.toLinearMap =
      QuadraticMap.associated (R := R) (M := M) (-Q) m := by
  refine LinearMap.ext fun v => ?_
  simp only [LinearMap.comp_apply, QuadraticMap.associated_apply, QuadraticMap.neg_apply]
  change _ • (-Q (f m + f v) - -Q (f m) - -Q (f v)) = _
  rw [← map_add, f.map_app, f.map_app, f.map_app]

/-- When `2` is invertible, Mathlib's equivalence `equivExterior Q` intertwines
`CliffordAlgebra.map f` with `ExteriorAlgebra.map f.toLinearMap` for every
isometry `f : Q →qᵢ Q`. -/
theorem equivExterior_map (f : Q →qᵢ Q) (x : CliffordAlgebra Q) :
    equivExterior Q (CliffordAlgebra.map f x) =
      ExteriorAlgebra.map f.toLinearMap (equivExterior Q x) := by
  induction x using CliffordAlgebra.left_induction with
  | algebraMap r =>
    simp only [AlgHom.commutes, equivExterior, changeFormEquiv_apply, changeForm_algebraMap]
  | add x y hx hy => simp only [map_add, hx, hy]
  | ι_mul x m hx =>
    simp only [equivExterior, changeFormEquiv_apply] at hx ⊢
    rw [map_mul, map_apply_ι, changeForm_ι_mul, changeForm_ι_mul, hx, map_sub, map_mul,
      ExteriorAlgebra.map_apply_ι, contractLeft_map, associated_isometry]
    rfl

/-- Transported to the exterior algebra via `equivExterior Q`, the
grade-involution sandwich equals `ExteriorAlgebra.map (mirror Q m).toLinearMap`. -/
theorem sandwich_exterior (m : M) [Invertible (Q m)] [Invertible (ι Q m)]
    (x : CliffordAlgebra Q) :
    equivExterior Q (ι Q m * involute x * ⅟(ι Q m)) =
      ExteriorAlgebra.map (mirror Q m).toLinearMap (equivExterior Q x) := by
  rw [sandwich, equivExterior_map]

end Exterior

end Mirror

section Reflection

variable {K V : Type} [Field K] [AddCommGroup V] [Module K V] (Q : QuadraticForm K V)
  [Invertible (2 : K)]

open Extensors.Orientation in
/-- On an extrinsic element, the grade-involution sandwich realizes
`Orientation.reflect` for the reflection `mirror Q m`. -/
theorem sandwich_reflect (m : V) [Invertible (Q m)] [Invertible (ι Q m)]
    (x : CliffordAlgebra Q) :
    equivExterior Q (ι Q m * involute x * ⅟(ι Q m)) =
      reflect (mirror Q m).toLinearMap .extrinsic (equivExterior Q x) :=
  sandwich_exterior Q m x

open Extensors.Orientation in
/-- On an intrinsic element, the negated grade-involution sandwich realizes
`Orientation.reflect` for the reflection `mirror Q m`. -/
theorem neg_sandwich_reflect (m : V) [Invertible (Q m)] [Invertible (ι Q m)]
    (x : CliffordAlgebra Q) :
    equivExterior Q (-(ι Q m * involute x * ⅟(ι Q m))) =
      reflect (mirror Q m).toLinearMap .intrinsic (equivExterior Q x) := by
  rw [map_neg, sandwich_exterior]
  rfl

end Reflection

/-- info: 'Extensors.Sandwich.mirror_self' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms mirror_self

/-- info: 'Extensors.Sandwich.sandwich' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms sandwich

/-- info: 'Extensors.Sandwich.sandwich_sandwich' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms sandwich_sandwich

/-- info: 'Extensors.Sandwich.det_mirror' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms det_mirror

/-- info: 'Extensors.Sandwich.equivExterior_map' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms equivExterior_map

/-- info: 'Extensors.Sandwich.sandwich_exterior' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms sandwich_exterior

/-- info: 'Extensors.Sandwich.sandwich_reflect' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms sandwich_reflect

/-- info: 'Extensors.Sandwich.neg_sandwich_reflect' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms neg_sandwich_reflect

end
end Extensors.Sandwich
