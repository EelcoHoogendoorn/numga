import Adjugate
import Mathlib.LinearAlgebra.Dimension.Free
import Mathlib.LinearAlgebra.TensorProduct.Associator

/-!
# Single-output maps and finite-dimensional duality

A tensor product of two points keeps both factors on the output, so acting on
just one factor requires naming which factor is targeted. Moving one output
factor to an extra input ranging over complementary measurements leaves a single
output available for direct composition, while a linear map on the moved factor
acts through its adjugate on that measurement argument.

Given a linear equivalence `Q : F ≃ₗ[K] Dual K Y` identifying a measurement
space `F` with the dual of `Y`, applying a measurement `c : F` to the first
factor of a tensor output defines a linear map
`transfer Q : (X →ₗ[K] Y ⊗[K] Z) →ₗ[K] (F →ₗ[K] X →ₗ[K] Z)`. When `Y` is
finite-dimensional, `transfer Q` is a linear equivalence `outputEquiv Q`. Its
inverse can be computed by `rebuild Q e` in any finite basis `e` of `Y`, so the
equivalence is independent of the basis choice.

When linear maps `M : Y →ₗ[K] Y'` and `N : Z →ₗ[K] Z'` act on the two output
factors, `N` acts directly on the kept output factor whereas `adj Q Q' M` acts
on the transferred measurement input. Taking `Z = K` moves the sole output to a
measurement input (`scalarEquiv`), and iterating `outputEquiv` moves a second
output factor (`outputEquiv₂`).

## Main definitions

* `Extensors.TensorOutputs.read`: contract a measurement `c : F` into the first
  factor of `Y ⊗[K] Z`, returning an element of `Z`.
* `Extensors.TensorOutputs.transfer`: transfer the first output factor of
  `T : X →ₗ[K] Y ⊗[K] Z` into an input argument over `F`.
* `Extensors.TensorOutputs.rebuild`: inverse construction rebuilding a map into
  `Y ⊗[K] Z` from any finite basis `e` of `Y`.
* `Extensors.TensorOutputs.outputEquiv`: linear equivalence
  `(X →ₗ[K] Y ⊗[K] Z) ≃ₗ[K] (F →ₗ[K] X →ₗ[K] Z)` for finite-dimensional `Y`.
* `Extensors.TensorOutputs.scalarEquiv`: specialization moving the sole output
  of `X →ₗ[K] Y` into a measurement input to give a scalar-valued bilinear map.
* `Extensors.TensorOutputs.outputEquiv₂`: two-step iteration moving two
  finite-dimensional output factors `Y` and `Y₂` to measurement inputs.

## Main results

* `Extensors.TensorOutputs.read_tmul`: `read Q c (y ⊗ₜ z) = Q c y • z`.
* `Extensors.TensorOutputs.transfer_map`: naturality under `TensorProduct.map M N`,
  with `adj Q Q' M` on the moved measurement argument and `N` on the kept factor.
* `Extensors.TensorOutputs.rebuild_transfer`,
  `Extensors.TensorOutputs.transfer_rebuild`: `rebuild Q e` and `transfer Q`
  are mutually inverse for every finite basis `e` of `Y`.
* `Extensors.TensorOutputs.outputEquiv_symm_apply`: `(outputEquiv Q).symm`
  agrees with `rebuild Q e` for every finite basis `e` of `Y`.
* `Extensors.TensorOutputs.scalarEquiv_apply`,
  `Extensors.TensorOutputs.outputEquiv₂_tmul`: evaluation formulas for moving
  the sole output and moving two output factors.

## Implementation notes

* No metric or inner product appears anywhere in this file. Only the
  dual-identifying equivalences `Q`, `Q'`, and `Q₂` enter.
* Finite dimensionality is required only on each moved output factor (`Y`, and
  `Y₂` in `outputEquiv₂`). The input space `X` and kept output `Z` need not be
  finite-dimensional.
* This file formalizes moving one output factor, moving the sole output to
  scalars, and iterating to a second moved factor. An arbitrary indexed family
  of output factors is not formalized here.
* `Mathlib.LinearAlgebra.Dimension.Free` supplies `Module.finBasis` for
  constructing `outputEquiv`, and `Mathlib.LinearAlgebra.TensorProduct.Associator`
  supplies the tensor unitors `lid`, `rid` and map infrastructure.
-/

namespace Extensors.TensorOutputs

open Module TensorProduct Extensors.Adjugate
set_option autoImplicit false
noncomputable section

variable {K X Y Z F : Type} [Field K]
  [AddCommGroup X] [Module K X] [AddCommGroup Y] [Module K Y]
  [AddCommGroup Z] [Module K Z] [AddCommGroup F] [Module K F]
  (Q : F ≃ₗ[K] Dual K Y)

/-! ### Transferring an output factor to a measurement input -/

/-- Apply a measurement `c : F` to the first factor of `Y ⊗[K] Z`, returning an
element of `Z`. -/
def read (c : F) : Y ⊗[K] Z →ₗ[K] Z :=
  (TensorProduct.lid K Z).toLinearMap ∘ₗ (Q c).rTensor Z

/-- Evaluating `read Q c` on a pure tensor `y ⊗ₜ z` scales `z` by `Q c y`. -/
@[simp] theorem read_tmul (c : F) (y : Y) (z : Z) : read Q c (y ⊗ₜ[K] z) = Q c y • z := by
  simp [read]

/-- Transfer the first output factor `Y` of a linear map `X →ₗ[K] Y ⊗[K] Z` into
a measurement input over `F`. -/
def transfer : (X →ₗ[K] Y ⊗[K] Z) →ₗ[K] F →ₗ[K] X →ₗ[K] Z :=
  LinearMap.mk₂ K (fun T c => read Q c ∘ₗ T)
    (fun T₁ T₂ c => LinearMap.comp_add _ _ _)
    (fun r T c => LinearMap.comp_smul _ _ _)
    (fun T c₁ c₂ => by
      ext x
      simp [read, LinearMap.rTensor_add])
    (fun r T c => by
      ext x
      simp [read, LinearMap.rTensor_smul])

/-- Unfolding lemma for `transfer Q T c x`. -/
theorem transfer_apply (T : X →ₗ[K] Y ⊗[K] Z) (c : F) (x : X) :
    transfer Q T c x = read Q c (T x) := rfl

/-- Precomposition on the input space `X` commutes with `transfer Q`. -/
theorem transfer_comp {X' : Type} [AddCommGroup X'] [Module K X'] (T : X →ₗ[K] Y ⊗[K] Z)
    (G : X' →ₗ[K] X) (c : F) : transfer Q (T ∘ₗ G) c = transfer Q T c ∘ₗ G := rfl

/-! ### Naturality with the adjugate -/

section Naturality

variable {Y' Z' F' : Type} [AddCommGroup Y'] [Module K Y'] [AddCommGroup Z'] [Module K Z']
  [AddCommGroup F'] [Module K F'] (Q' : F' ≃ₗ[K] Dual K Y')

/-- Reading `c'` after `TensorProduct.map M N` pulls `c'` back through
`adj Q Q' M` on the first factor and applies `N` directly on the second. -/
theorem read_map (M : Y →ₗ[K] Y') (N : Z →ₗ[K] Z') (c' : F') (t : Y ⊗[K] Z) :
    read Q' c' (TensorProduct.map M N t) = N (read Q (adj Q Q' M c') t) := by
  induction t using TensorProduct.induction_on with
  | zero => simp
  | tmul y z => simp [reading]
  | add a c ha hc => simp only [map_add, ha, hc]

/-- Transforming the output factors of `T` by `M` and `N` acts by `adj Q Q' M`
on the transferred measurement argument and by `N` on the remaining output. -/
theorem transfer_map (M : Y →ₗ[K] Y') (N : Z →ₗ[K] Z') (T : X →ₗ[K] Y ⊗[K] Z) (c' : F') :
    transfer Q' (TensorProduct.map M N ∘ₗ T) c' = N ∘ₗ transfer Q T (adj Q Q' M c') :=
  LinearMap.ext fun x => read_map Q Q' M N c' (T x)

end Naturality

/-! ### Finite-dimensional equivalence and basis independence -/

section Equivalence

variable {ι : Type} [Fintype ι] (e : Basis ι K Y)

/-- Any tensor `t : Y ⊗[K] Z` expands in a finite basis `e` of `Y` using the
dual coordinate readings `read Q (Q.symm (e.coord i)) t`. -/
theorem sum_tmul_read (t : Y ⊗[K] Z) :
    ∑ i, e i ⊗ₜ[K] read Q (Q.symm (e.coord i)) t = t := by
  induction t using TensorProduct.induction_on with
  | zero => simp
  | tmul y z =>
    simp only [read_tmul, LinearEquiv.apply_symm_apply, Basis.coord_apply,
      TensorProduct.tmul_smul, TensorProduct.smul_tmul', ← TensorProduct.sum_tmul, e.sum_repr]
  | add a c ha hc => simp only [map_add, TensorProduct.tmul_add, Finset.sum_add_distrib, ha, hc]

/-- Any measurement `c : F` expands in the basis dual to `e` via its readings
`Q c (e i)`. -/
theorem sum_reading_smul (c : F) : ∑ i, Q c (e i) • Q.symm (e.coord i) = c := by
  apply Q.injective
  simp only [map_sum, map_smul, LinearEquiv.apply_symm_apply, e.sum_dual_apply_smul_coord]

/-- Inverse to `transfer Q` computed in a finite basis `e` of `Y`, rebuilding
a map `X →ₗ[K] Y ⊗[K] Z` from its action on dual basis measurements. -/
def rebuild (β : F →ₗ[K] X →ₗ[K] Z) : X →ₗ[K] Y ⊗[K] Z :=
  ∑ i, TensorProduct.mk K Y Z (e i) ∘ₗ β (Q.symm (e.coord i))

/-- Rebuilding after `transfer Q` recovers the original map `T`. -/
theorem rebuild_transfer (T : X →ₗ[K] Y ⊗[K] Z) : rebuild Q e (transfer Q T) = T := by
  ext x
  simp only [rebuild, LinearMap.sum_apply, LinearMap.comp_apply, TensorProduct.mk_apply,
    transfer_apply]
  exact sum_tmul_read Q e (T x)

/-- Transferring after `rebuild Q e` recovers the original curried map `β`. -/
theorem transfer_rebuild (β : F →ₗ[K] X →ₗ[K] Z) : transfer Q (rebuild Q e β) = β := by
  ext c x
  simp only [transfer_apply, rebuild, LinearMap.sum_apply, LinearMap.comp_apply,
    TensorProduct.mk_apply, map_sum, read_tmul]
  conv_rhs => rw [← sum_reading_smul Q e c]
  simp only [map_sum, map_smul, LinearMap.sum_apply, LinearMap.smul_apply]

end Equivalence

variable [FiniteDimensional K Y]

/-- Linear equivalence moving a finite-dimensional first output factor `Y` into
a measurement input over `F`. -/
def outputEquiv : (X →ₗ[K] Y ⊗[K] Z) ≃ₗ[K] (F →ₗ[K] X →ₗ[K] Z) :=
  { transfer Q with
    invFun := rebuild Q (finBasis K Y)
    left_inv := rebuild_transfer Q (finBasis K Y)
    right_inv := transfer_rebuild Q (finBasis K Y) }

/-- Evaluating `outputEquiv Q T` applies `read Q c` to `T x`. -/
theorem outputEquiv_apply (T : X →ₗ[K] Y ⊗[K] Z) (c : F) (x : X) :
    outputEquiv Q T c x = read Q c (T x) := rfl

/-- The inverse of `outputEquiv Q` equals `rebuild Q e` for any finite basis `e`
of `Y`, showing that the equivalence does not depend on a choice of basis. -/
theorem outputEquiv_symm_apply {ι : Type} [Fintype ι] (e : Basis ι K Y)
    (β : F →ₗ[K] X →ₗ[K] Z) : (outputEquiv Q).symm β = rebuild Q e β := by
  apply (outputEquiv Q).injective
  rw [LinearEquiv.apply_symm_apply]
  exact (transfer_rebuild Q e β).symm

/-- Specialization of `outputEquiv Q` moving the sole output of `X →ₗ[K] Y`
into a measurement argument to produce a scalar-valued bilinear map. -/
def scalarEquiv : (X →ₗ[K] Y) ≃ₗ[K] (F →ₗ[K] X →ₗ[K] K) :=
  (LinearEquiv.arrowCongr (LinearEquiv.refl K X) (TensorProduct.rid K Y).symm).trans
    (outputEquiv Q)

/-- Evaluating `scalarEquiv Q T c x` pairs the measurement `c` with `T x`. -/
theorem scalarEquiv_apply (T : X →ₗ[K] Y) (c : F) (x : X) : scalarEquiv Q T c x = Q c (T x) := by
  simp [scalarEquiv, outputEquiv_apply, LinearEquiv.arrowCongr_apply]

/-! ### Iterating to a second moved output factor -/

section Iteration

variable {Y₂ F₂ : Type} [AddCommGroup Y₂] [Module K Y₂] [AddCommGroup F₂] [Module K F₂]
  (Q₂ : F₂ ≃ₗ[K] Dual K Y₂) [FiniteDimensional K Y₂]

/-- Iterated equivalence moving two finite-dimensional output factors `Y` and
`Y₂` into measurement inputs over `F` and `F₂`. -/
def outputEquiv₂ :
    (X →ₗ[K] Y ⊗[K] (Y₂ ⊗[K] Z)) ≃ₗ[K] (F →ₗ[K] F₂ →ₗ[K] X →ₗ[K] Z) :=
  (outputEquiv Q).trans (LinearEquiv.arrowCongr (LinearEquiv.refl K F) (outputEquiv Q₂))

/-- Evaluating `outputEquiv₂ Q Q₂ T c c₂ x` reads the first factor with `c` and
the second factor with `c₂`. -/
theorem outputEquiv₂_apply (T : X →ₗ[K] Y ⊗[K] (Y₂ ⊗[K] Z)) (c : F) (c₂ : F₂) (x : X) :
    outputEquiv₂ Q Q₂ T c c₂ x = read Q₂ c₂ (read Q c (T x)) := rfl

/-- On a pure tensor `y ⊗ₜ (y₂ ⊗ₜ z)`, `outputEquiv₂ Q Q₂` multiplies the two
scalar readings `Q c y * Q₂ c₂ y₂` against the remaining output `z`. -/
theorem outputEquiv₂_tmul (T : X →ₗ[K] Y ⊗[K] (Y₂ ⊗[K] Z)) (c : F) (c₂ : F₂) (x : X)
    (y : Y) (y₂ : Y₂) (z : Z) (hT : T x = y ⊗ₜ[K] (y₂ ⊗ₜ[K] z)) :
    outputEquiv₂ Q Q₂ T c c₂ x = (Q c y * Q₂ c₂ y₂) • z := by
  rw [outputEquiv₂_apply, hT, read_tmul, map_smul, read_tmul, smul_smul]

end Iteration

/-- info: 'Extensors.TensorOutputs.read_tmul' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms read_tmul

/-- info: 'Extensors.TensorOutputs.transfer_map' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms transfer_map

/-- info: 'Extensors.TensorOutputs.rebuild_transfer' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms rebuild_transfer

/-- info: 'Extensors.TensorOutputs.transfer_rebuild' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms transfer_rebuild

/-- info: 'Extensors.TensorOutputs.outputEquiv' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms outputEquiv

/-- info: 'Extensors.TensorOutputs.outputEquiv_symm_apply' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms outputEquiv_symm_apply

/-- info: 'Extensors.TensorOutputs.scalarEquiv_apply' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms scalarEquiv_apply

/-- info: 'Extensors.TensorOutputs.outputEquiv₂_tmul' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms outputEquiv₂_tmul

end
end Extensors.TensorOutputs
