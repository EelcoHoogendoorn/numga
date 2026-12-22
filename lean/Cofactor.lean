import Models
import Mathlib.LinearAlgebra.Matrix.Adjugate
import Mathlib.LinearAlgebra.Matrix.Basis
import Mathlib.LinearAlgebra.Matrix.ToLin

namespace Extensors.Cofactor

open Module Finset ExteriorAlgebra Extensors.Adjugate Extensors.Models
open Extensors.Orientation (E volume meet)
open scoped Matrix
set_option autoImplicit false
noncomputable section

/-! ### Transposed matrices in paired bases -/

section Transpose

variable {K X Y D F : Type} [Field K]
  [AddCommGroup X] [Module K X] [AddCommGroup D] [Module K D]
  [AddCommGroup Y] [Module K Y] [AddCommGroup F] [Module K F]
  {ι κ : Type} [Fintype ι] [DecidableEq ι] [Fintype κ] [DecidableEq κ]
  (P : D ≃ₗ[K] Dual K X) (Q : F ≃ₗ[K] Dual K Y)

def pairedBasis (e : Basis ι K X) : Basis ι K D := e.dualBasis.map P.symm

theorem pairedBasis_reading (e : Basis ι K X) (i j : ι) :
    P (pairedBasis P e i) (e j) = if j = i then 1 else 0 := by
  rw [pairedBasis, Basis.map_apply, LinearEquiv.apply_symm_apply, Basis.dualBasis_apply_self]

theorem pairedBasis_repr (e : Basis ι K X) (c : D) (i : ι) :
    (pairedBasis P e).repr c i = P c (e i) := by
  rw [pairedBasis, Basis.map_repr, LinearEquiv.trans_apply, LinearEquiv.symm_symm,
    Basis.dualBasis_repr]

theorem toMatrix_adj (e : Basis ι K X) (f : Basis κ K Y) (A : X →ₗ[K] Y) :
    LinearMap.toMatrix (pairedBasis Q f) (pairedBasis P e) (adj P Q A) =
      (LinearMap.toMatrix e f A)ᵀ := by
  ext i j
  rw [LinearMap.toMatrix_apply, Matrix.transpose_apply, LinearMap.toMatrix_apply,
    pairedBasis_repr, reading, pairedBasis, Basis.map_apply, LinearEquiv.apply_symm_apply,
    Basis.dualBasis_apply]

end Transpose

variable {K V : Type} [Field K] [AddCommGroup V] [Module K V] {n : ℕ}

theorem pairing_complement (t s : Blade n) :
    pairing K n (sign K tᶜ t • blade tᶜ) (blade s) = if s = t then 1 else 0 := by
  rw [right_blade]
  by_cases h : s = t
  · subst h
    simp [blade, sign_cancel]
  · have h' : sᶜ ≠ tᶜ := fun e => h (compl_injective e)
    simp [blade, h, h']

/-! ### The volume pairing on the exterior algebra -/

def pairingE (b : Basis (Fin n) K V) : E K V ≃ₗ[K] Dual K (E K V) :=
  (bladeEquiv b).symm.trans ((pairing K n).trans (bladeEquiv b).symm.dualMap)

theorem pairingE_apply (b : Basis (Fin n) K V) (x y : E K V) :
    pairingE b x y = algebraMapInv (meet b x y) := by
  have h := pairing_eq_meet b ((bladeEquiv b).symm x) ((bladeEquiv b).symm y)
  rw [← bladeEquiv_apply, ← bladeEquiv_apply, LinearEquiv.apply_symm_apply,
    LinearEquiv.apply_symm_apply] at h
  exact h

theorem pairing_eq_coeff (b : Basis (Fin n) K V) (x y : MV K n) :
    pairing K n x y = (bladeEquiv b).symm (bladeEquiv b x * bladeEquiv b y) univ := by
  have h : pairing K n x =
      (LinearMap.proj univ : MV K n →ₗ[K] K) ∘ₗ (bladeEquiv b).symm.toLinearMap ∘ₗ
        LinearMap.mulLeft K (bladeEquiv b x) ∘ₗ (bladeEquiv b).toLinearMap := by
    refine ext_blade fun s => ?_
    rw [wedge_reading]
    simp only [LinearMap.comp_apply, LinearEquiv.coe_coe, LinearMap.mulLeft_apply,
      LinearMap.proj_apply, ← bladeEquiv_wedgeBlade, LinearEquiv.symm_apply_apply]
  rw [h]
  rfl

theorem pairingE_eq_coeff (b : Basis (Fin n) K V) (x y : E K V) :
    pairingE b x y = (bladeEquiv b).symm (x * y) univ := by
  have h := pairing_eq_coeff b ((bladeEquiv b).symm x) ((bladeEquiv b).symm y)
  rw [LinearEquiv.apply_symm_apply, LinearEquiv.apply_symm_apply] at h
  exact h

theorem coeff_univ_eq_zero (b : Basis (Fin n) K V) {k : ℕ} (z : E K V) (hz : z ∈ ⋀[K]^k V)
    (hk : k ≠ n) : (bladeEquiv b).symm z univ = 0 :=
  coeff_eq_zero_of_mem b _
    (by rw [← bladeEquiv_apply, LinearEquiv.apply_symm_apply]; exact hz)
    (by rw [Finset.card_univ, Fintype.card_fin]; exact hk.symm)

theorem ι_mul_mem (u : V) {k : ℕ} {y : E K V} (hy : y ∈ ⋀[K]^k V) :
    ι K u * y ∈ ⋀[K]^(1 + k) V :=
  SetLike.mul_mem_graded
    (by simpa only [pow_one] using LinearMap.mem_range_self (ι K) u : ι K u ∈ ⋀[K]^1 V) hy

theorem algebraMapInv_map (f : V →ₗ[K] V) (x : E K V) :
    algebraMapInv (ExteriorAlgebra.map f x) = algebraMapInv x := by
  induction x using ExteriorAlgebra.induction with
  | algebraMap r => rw [AlgHom.commutes]
  | ι v => rw [map_apply_ι, algebraMapInv_ι, algebraMapInv_ι]
  | mul a c ha hc => rw [map_mul, map_mul, ha, hc, map_mul]
  | add a c ha hc => rw [map_add, map_add, ha, hc, map_add]

/-! ### Cramer's rule for the outermorphism -/

theorem adj_map_map (b : Basis (Fin n) K V) (f : V →ₗ[K] V) (c : E K V) :
    adj (pairingE b) (pairingE b) (ExteriorAlgebra.map f).toLinearMap (ExteriorAlgebra.map f c) =
      f.det • c := by
  apply (pairingE b).injective
  refine LinearMap.ext fun x => ?_
  rw [reading, map_smul, LinearMap.smul_apply, pairingE_apply, pairingE_apply,
    AlgHom.toLinearMap_apply, Orientation.meet_map, map_smul, algebraMapInv_map]

/-! ### The classical adjugate -/

def cofactor (b : Basis (Fin n) K V) (f : V →ₗ[K] V) : V →ₗ[K] V :=
  Matrix.toLin b b (LinearMap.toMatrix b b f).adjugate

theorem cofactor_comp (b : Basis (Fin n) K V) (f : V →ₗ[K] V) :
    cofactor b f ∘ₗ f = f.det • LinearMap.id := by
  have h := congrArg (Matrix.toLin b b) (Matrix.adjugate_mul (LinearMap.toMatrix b b f))
  rw [Matrix.toLin_mul b b b, Matrix.toLin_toMatrix, map_smul, Matrix.toLin_one,
    LinearMap.det_toMatrix] at h
  exact h

theorem comp_cofactor (b : Basis (Fin n) K V) (f : V →ₗ[K] V) :
    f ∘ₗ cofactor b f = f.det • LinearMap.id := by
  have h := congrArg (Matrix.toLin b b) (Matrix.mul_adjugate (LinearMap.toMatrix b b f))
  rw [Matrix.toLin_mul b b b, Matrix.toLin_toMatrix, map_smul, Matrix.toLin_one,
    LinearMap.det_toMatrix] at h
  exact h

theorem repr_cofactor (b : Basis (Fin n) K V) (f : V →ₗ[K] V) (v : V) (i : Fin n) :
    b.repr (cofactor b f v) i = b.det (Function.update (fun j => f (b j)) i v) := by
  have hM : b.toMatrix (fun j => f (b j)) = LinearMap.toMatrix b b f := by
    ext i j
    rw [Basis.toMatrix_apply, LinearMap.toMatrix_apply]
  rw [Basis.det_apply, Basis.toMatrix_update, ← Matrix.cramer_apply,
    Matrix.cramer_eq_adjugate_mulVec, hM, cofactor, ← LinearMap.toMatrix_mulVec_repr b b,
    LinearMap.toMatrix_toLin]

theorem det_update_basis (b : Basis (Fin n) K V) (i : Fin n) (u : V) :
    b.det (Function.update b i u) = b.repr u i := by
  rw [Basis.det_apply, Basis.toMatrix_update, Basis.toMatrix_self, ← Matrix.cramer_apply,
    Matrix.cramer_eq_adjugate_mulVec, Matrix.adjugate_one, Matrix.one_mulVec]

theorem ι_mul_bladeOf_compl (w : Fin n → V) (u : V) (i : Fin n) :
    ι K u * bladeOf w {i}ᶜ = sign K {i} {i}ᶜ • ιMulti K n (Function.update w i u) := by
  have h := bladeOf_mul (K := K) (Function.update w i u) {i} {i}ᶜ
  rw [if_pos (inter_compl _), union_compl, bladeOf_univ, bladeOf_singleton, Function.update_self,
    bladeOf_congr (Function.update w i u) w {i}ᶜ
      (fun j hj => Function.update_of_ne (by simpa using hj) u w)] at h
  exact h

theorem cofactor_identity (b : Basis (Fin n) K V) (f : V →ₗ[K] V) (v : V) (i : Fin n) :
    ι K (cofactor b f v) * bladeOf b {i}ᶜ =
      ι K v * ExteriorAlgebra.map f (bladeOf b {i}ᶜ) := by
  rw [map_bladeOf, ι_mul_bladeOf_compl, ι_mul_bladeOf_compl, ιMulti_eq_det_smul b,
    ιMulti_eq_det_smul b, det_update_basis, repr_cofactor]

theorem adj_map_ι (b : Basis (Fin n) K V) (f : V →ₗ[K] V) (v : V) :
    adj (pairingE b) (pairingE b) (ExteriorAlgebra.map f).toLinearMap (ι K v) =
      ι K (cofactor b f v) := by
  have key : (pairingE b (ι K (cofactor b f v))) ∘ₗ ofBlades b =
      (pairingE b (ι K v)) ∘ₗ (ExteriorAlgebra.map f).toLinearMap ∘ₗ ofBlades b := by
    refine ext_blade fun s => ?_
    simp only [LinearMap.comp_apply, ofBlades_blade, AlgHom.toLinearMap_apply, pairingE_eq_coeff]
    by_cases hs : 1 + s.card = n
    · obtain ⟨i, hi⟩ := Finset.card_eq_one.mp
        (show sᶜ.card = 1 by rw [Finset.card_compl, Fintype.card_fin]; omega)
      have hsi : s = {i}ᶜ := by rw [← hi, compl_compl]
      rw [hsi, cofactor_identity]
    · rw [map_bladeOf, coeff_univ_eq_zero b _ (ι_mul_mem _ (bladeOf_mem b s)) hs,
        coeff_univ_eq_zero b _ (ι_mul_mem _ (bladeOf_mem _ s)) hs]
  symm
  apply (pairingE b).injective
  refine LinearMap.ext fun x => ?_
  obtain ⟨m, rfl⟩ := ofBlades_surjective b x
  rw [reading]
  exact LinearMap.congr_fun key m

theorem map_adj_map_ι (b : Basis (Fin n) K V) (f : V →ₗ[K] V) (v : V) :
    ExteriorAlgebra.map f
        (adj (pairingE b) (pairingE b) (ExteriorAlgebra.map f).toLinearMap (ι K v)) =
      f.det • ι K v := by
  have hc := LinearMap.congr_fun (comp_cofactor b f) v
  rw [LinearMap.comp_apply, LinearMap.smul_apply, LinearMap.id_apply] at hc
  rw [adj_map_ι, map_apply_ι, hc, map_smul]

/-- info: 'Extensors.Cofactor.toMatrix_adj' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms toMatrix_adj

/-- info: 'Extensors.Cofactor.pairing_complement' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms pairing_complement

/-- info: 'Extensors.Cofactor.pairingE_apply' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms pairingE_apply

/-- info: 'Extensors.Cofactor.adj_map_map' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms adj_map_map

/-- info: 'Extensors.Cofactor.cofactor_identity' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms cofactor_identity

/-- info: 'Extensors.Cofactor.adj_map_ι' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms adj_map_ι

/-- info: 'Extensors.Cofactor.map_adj_map_ι' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms map_adj_map_ι

end
end Extensors.Cofactor
