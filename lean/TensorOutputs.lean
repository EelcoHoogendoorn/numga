import Adjugate
import Mathlib.LinearAlgebra.Dimension.Free
import Mathlib.LinearAlgebra.TensorProduct.Associator

namespace Extensors.TensorOutputs

open Module TensorProduct Extensors.Adjugate
set_option autoImplicit false
noncomputable section

variable {K X Y Z F : Type} [Field K]
  [AddCommGroup X] [Module K X] [AddCommGroup Y] [Module K Y]
  [AddCommGroup Z] [Module K Z] [AddCommGroup F] [Module K F]
  (Q : F ≃ₗ[K] Dual K Y)

def read (c : F) : Y ⊗[K] Z →ₗ[K] Z :=
  (TensorProduct.lid K Z).toLinearMap ∘ₗ (Q c).rTensor Z

@[simp] theorem read_tmul (c : F) (y : Y) (z : Z) : read Q c (y ⊗ₜ[K] z) = Q c y • z := by
  simp [read]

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

theorem transfer_apply (T : X →ₗ[K] Y ⊗[K] Z) (c : F) (x : X) :
    transfer Q T c x = read Q c (T x) := rfl

theorem transfer_tmul (T : X →ₗ[K] Y ⊗[K] Z) (c : F) (x : X) (y : Y) (z : Z)
    (hT : T x = y ⊗ₜ[K] z) : transfer Q T c x = Q c y • z := by
  rw [transfer_apply, hT, read_tmul]

theorem transfer_comp {X' : Type} [AddCommGroup X'] [Module K X'] (T : X →ₗ[K] Y ⊗[K] Z)
    (G : X' →ₗ[K] X) (c : F) : transfer Q (T ∘ₗ G) c = transfer Q T c ∘ₗ G := rfl

section Naturality

variable {Y' Z' F' : Type} [AddCommGroup Y'] [Module K Y'] [AddCommGroup Z'] [Module K Z']
  [AddCommGroup F'] [Module K F'] (Q' : F' ≃ₗ[K] Dual K Y')

theorem read_map (M : Y →ₗ[K] Y') (N : Z →ₗ[K] Z') (c' : F') (t : Y ⊗[K] Z) :
    read Q' c' (TensorProduct.map M N t) = N (read Q (adj Q Q' M c') t) := by
  induction t using TensorProduct.induction_on with
  | zero => simp
  | tmul y z => simp [reading]
  | add a c ha hc => simp only [map_add, ha, hc]

theorem transfer_map (M : Y →ₗ[K] Y') (N : Z →ₗ[K] Z') (T : X →ₗ[K] Y ⊗[K] Z) (c' : F') :
    transfer Q' (TensorProduct.map M N ∘ₗ T) c' = N ∘ₗ transfer Q T (adj Q Q' M c') :=
  LinearMap.ext fun x => read_map Q Q' M N c' (T x)

end Naturality

section Equivalence

variable {ι : Type} [Fintype ι] (e : Basis ι K Y)

theorem sum_tmul_read (t : Y ⊗[K] Z) :
    ∑ i, e i ⊗ₜ[K] read Q (Q.symm (e.coord i)) t = t := by
  induction t using TensorProduct.induction_on with
  | zero => simp
  | tmul y z =>
    simp only [read_tmul, LinearEquiv.apply_symm_apply, Basis.coord_apply,
      TensorProduct.tmul_smul, TensorProduct.smul_tmul', ← TensorProduct.sum_tmul, e.sum_repr]
  | add a c ha hc => simp only [map_add, TensorProduct.tmul_add, Finset.sum_add_distrib, ha, hc]

theorem sum_reading_smul (c : F) : ∑ i, Q c (e i) • Q.symm (e.coord i) = c := by
  apply Q.injective
  simp only [map_sum, map_smul, LinearEquiv.apply_symm_apply, e.sum_dual_apply_smul_coord]

def rebuild (β : F →ₗ[K] X →ₗ[K] Z) : X →ₗ[K] Y ⊗[K] Z :=
  ∑ i, TensorProduct.mk K Y Z (e i) ∘ₗ β (Q.symm (e.coord i))

theorem rebuild_transfer (T : X →ₗ[K] Y ⊗[K] Z) : rebuild Q e (transfer Q T) = T := by
  ext x
  simp only [rebuild, LinearMap.sum_apply, LinearMap.comp_apply, TensorProduct.mk_apply,
    transfer_apply]
  exact sum_tmul_read Q e (T x)

theorem transfer_rebuild (β : F →ₗ[K] X →ₗ[K] Z) : transfer Q (rebuild Q e β) = β := by
  ext c x
  simp only [transfer_apply, rebuild, LinearMap.sum_apply, LinearMap.comp_apply,
    TensorProduct.mk_apply, map_sum, read_tmul]
  conv_rhs => rw [← sum_reading_smul Q e c]
  simp only [map_sum, map_smul, LinearMap.sum_apply, LinearMap.smul_apply]

end Equivalence

variable [FiniteDimensional K Y]

def outputEquiv : (X →ₗ[K] Y ⊗[K] Z) ≃ₗ[K] (F →ₗ[K] X →ₗ[K] Z) :=
  { transfer Q with
    invFun := rebuild Q (finBasis K Y)
    left_inv := rebuild_transfer Q (finBasis K Y)
    right_inv := transfer_rebuild Q (finBasis K Y) }

theorem outputEquiv_apply (T : X →ₗ[K] Y ⊗[K] Z) (c : F) (x : X) :
    outputEquiv Q T c x = read Q c (T x) := rfl

theorem outputEquiv_symm_apply {ι : Type} [Fintype ι] (e : Basis ι K Y)
    (β : F →ₗ[K] X →ₗ[K] Z) : (outputEquiv Q).symm β = rebuild Q e β := by
  apply (outputEquiv Q).injective
  rw [LinearEquiv.apply_symm_apply]
  exact (transfer_rebuild Q e β).symm

def scalarEquiv : (X →ₗ[K] Y) ≃ₗ[K] (F →ₗ[K] X →ₗ[K] K) :=
  (LinearEquiv.arrowCongr (LinearEquiv.refl K X) (TensorProduct.rid K Y).symm).trans
    (outputEquiv Q)

theorem scalarEquiv_apply (T : X →ₗ[K] Y) (c : F) (x : X) : scalarEquiv Q T c x = Q c (T x) := by
  simp [scalarEquiv, outputEquiv_apply, LinearEquiv.arrowCongr_apply]

section Iteration

variable {Y₂ F₂ : Type} [AddCommGroup Y₂] [Module K Y₂] [AddCommGroup F₂] [Module K F₂]
  (Q₂ : F₂ ≃ₗ[K] Dual K Y₂) [FiniteDimensional K Y₂]

def outputEquiv₂ :
    (X →ₗ[K] Y ⊗[K] (Y₂ ⊗[K] Z)) ≃ₗ[K] (F →ₗ[K] F₂ →ₗ[K] X →ₗ[K] Z) :=
  (outputEquiv Q).trans (LinearEquiv.arrowCongr (LinearEquiv.refl K F) (outputEquiv Q₂))

theorem outputEquiv₂_apply (T : X →ₗ[K] Y ⊗[K] (Y₂ ⊗[K] Z)) (c : F) (c₂ : F₂) (x : X) :
    outputEquiv₂ Q Q₂ T c c₂ x = read Q₂ c₂ (read Q c (T x)) := rfl

theorem outputEquiv₂_tmul (T : X →ₗ[K] Y ⊗[K] (Y₂ ⊗[K] Z)) (c : F) (c₂ : F₂) (x : X)
    (y : Y) (y₂ : Y₂) (z : Z) (hT : T x = y ⊗ₜ[K] (y₂ ⊗ₜ[K] z)) :
    outputEquiv₂ Q Q₂ T c c₂ x = (Q c y * Q₂ c₂ y₂) • z := by
  rw [outputEquiv₂_apply, hT, read_tmul, map_smul, read_tmul, smul_smul]

end Iteration

/-- info: 'Extensors.TensorOutputs.outputEquiv' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms outputEquiv

/-- info: 'Extensors.TensorOutputs.transfer_map' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms transfer_map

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
