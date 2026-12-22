import Models
import Mathlib.LinearAlgebra.Matrix.Adjugate
import Mathlib.LinearAlgebra.Matrix.Basis
import Mathlib.LinearAlgebra.Matrix.ToLin

/-!
# Coordinate matrices and the classical adjugate

The adjugate of a linear map pulls measurements on its output back to
measurements on its input. Two matrix constructions arise from this metric-free
reversal. In finite paired bases, the adjugate of a linear map `A` has the
transposed coordinate matrix of `A`. Across the volume pairing `pairingE b` on
the exterior algebra of a finite-dimensional space, evaluating the adjugate of
the outermorphism `ExteriorAlgebra.map f` on vector inputs gives the classical
adjugate matrix `Matrix.adjugate`, the transpose of the cofactor matrix.

When measurement bases are paired with primal bases so that matching basis
elements read `1` and distinct ones read `0`, the coordinate matrix of
`adj P Q A` is the transpose of the matrix of `A`. On blade coordinates, the
signed complementary basis blades satisfy this exact pairing condition without
any metric or inner product.

Extending a linear map `f : V →ₗ[K] V` to the exterior algebra gives its
outermorphism `ExteriorAlgebra.map f`. Composing the adjugate of that
outermorphism with the outermorphism itself scales every multivector of every
grade by `f.det`, even when `f` is singular. Restricted to grade-one vectors,
the adjugate of `ExteriorAlgebra.map f` coincides with `adjugateMap b f`, the
linear map represented in basis `b` by `Matrix.adjugate`. Composing `f` with
`adjugateMap b f` on either side gives `f.det • id`, recovering Cramer's rule.

## Main definitions

* `Extensors.Cofactor.pairedBasis`: the measurement basis paired with a primal
  basis `e` via `P : D ≃ₗ[K] Dual K X` so matching elements read `1`.
* `Extensors.Cofactor.adjugateMap`: the linear map `V →ₗ[K] V` whose matrix in
  basis `b` is Mathlib's classical adjugate `(LinearMap.toMatrix b b f).adjugate`.

## Main results

* `Extensors.Cofactor.toMatrix_adj`: in paired bases, `adj P Q A` has the
  transposed coordinate matrix `(LinearMap.toMatrix e f A)ᵀ`.
* `Extensors.Cofactor.pairing_complement`: signed complementary basis blades
  pair to `1` on matching indices and `0` otherwise under `Adjugate.pairing`.
* `Extensors.Cofactor.adj_map_map`: composing the adjugate of
  `ExteriorAlgebra.map f` with `ExteriorAlgebra.map f` equals `f.det • id` on
  every grade, including for singular `f`.
* `Extensors.Cofactor.ι_adjugateMap_mul`: wedging `ι K (adjugateMap b f v)`
  with the increasing complementary basis blade `bladeOf b {i}ᶜ` equals wedging
  `ι K v` with `ExteriorAlgebra.map f (bladeOf b {i}ᶜ)`.
* `Extensors.Cofactor.adj_map_ι`: on grade-one vectors, the adjugate of
  `ExteriorAlgebra.map f` coincides with `adjugateMap b f`.
* `Extensors.Cofactor.adjugateMap_comp`, `Extensors.Cofactor.comp_adjugateMap`,
  `Extensors.Cofactor.map_adj_map_ι`: Cramer's rule on both sides.

## Implementation notes

* `adjugateMap b f` is the classical adjugate (the transpose of the cofactor
  matrix), rather than the cofactor matrix itself.
* No metric or inner product appears anywhere in this file. The volume pairing
  `Extensors.Models.pairingE b` is purely metric-free.
* `Mathlib.LinearAlgebra.Matrix.Adjugate`, `Mathlib.LinearAlgebra.Matrix.Basis`,
  and `Mathlib.LinearAlgebra.Matrix.ToLin` supply `Matrix.adjugate`, Cramer's
  rule identities, and conversions between linear maps and matrices.
-/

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

/-- Measurement basis on `D` paired with a primal basis `e` of `X` through `P`
so that matching elements pair to `1` and distinct elements pair to `0`. -/
def pairedBasis (e : Basis ι K X) : Basis ι K D := e.dualBasis.map P.symm

/-- Pairing the `i`-th element of `pairedBasis P e` with `e j` gives `1` when
`j = i` and `0` otherwise. -/
theorem pairedBasis_reading (e : Basis ι K X) (i j : ι) :
    P (pairedBasis P e i) (e j) = if j = i then 1 else 0 := by
  rw [pairedBasis, Basis.map_apply, LinearEquiv.apply_symm_apply, Basis.dualBasis_apply_self]

/-- The `i`-th coordinate of a measurement `c` in `pairedBasis P e` equals its
reading `P c (e i)` on `e i`. -/
theorem pairedBasis_repr (e : Basis ι K X) (c : D) (i : ι) :
    (pairedBasis P e).repr c i = P c (e i) := by
  rw [pairedBasis, Basis.map_repr, LinearEquiv.trans_apply, LinearEquiv.symm_symm,
    Basis.dualBasis_repr]

/-- In paired bases, the matrix of `adj P Q A` is the transpose of the matrix
of `A`. -/
theorem toMatrix_adj (e : Basis ι K X) (f : Basis κ K Y) (A : X →ₗ[K] Y) :
    LinearMap.toMatrix (pairedBasis Q f) (pairedBasis P e) (adj P Q A) =
      (LinearMap.toMatrix e f A)ᵀ := by
  ext i j
  rw [LinearMap.toMatrix_apply, Matrix.transpose_apply, LinearMap.toMatrix_apply,
    pairedBasis_repr, reading, pairedBasis, Basis.map_apply, LinearEquiv.apply_symm_apply,
    Basis.dualBasis_apply]

end Transpose

variable {K V : Type} [Field K] [AddCommGroup V] [Module K V] {n : ℕ}

/-- Signed complementary basis blades `sign K tᶜ t • blade tᶜ` pair to `1` with
`blade t` and to `0` with every other basis blade under `Adjugate.pairing`. -/
theorem pairing_complement (t s : Blade n) :
    pairing K n (sign K tᶜ t • blade tᶜ) (blade s) = if s = t then 1 else 0 := by
  rw [right_blade]
  by_cases h : s = t
  · subst h
    simp [blade, sign_cancel]
  · have h' : sᶜ ≠ tᶜ := fun e => h (compl_injective e)
    simp [blade, h, h']

/-! ### Grades and scalar parts -/

/-- Any homogeneous element of grade `k ≠ n` has zero coefficient on the top
volume blade `univ`. -/
theorem coeff_univ_eq_zero (b : Basis (Fin n) K V) {k : ℕ} (z : E K V) (hz : z ∈ ⋀[K]^k V)
    (hk : k ≠ n) : (bladeEquiv b).symm z univ = 0 :=
  coeff_eq_zero_of_mem b _
    (by rw [← bladeEquiv_apply, LinearEquiv.apply_symm_apply]; exact hz)
    (by rw [Finset.card_univ, Fintype.card_fin]; exact hk.symm)

/-- Multiplying a grade-`k` element on the left by a vector `ι K u` produces an
element of grade `1 + k`. -/
theorem ι_mul_mem (u : V) {k : ℕ} {y : E K V} (hy : y ∈ ⋀[K]^k V) :
    ι K u * y ∈ ⋀[K]^(1 + k) V :=
  SetLike.mul_mem_graded
    (by simpa only [pow_one] using LinearMap.mem_range_self (ι K) u : ι K u ∈ ⋀[K]^1 V) hy

/-- Applying an outermorphism `ExteriorAlgebra.map f` leaves the scalar part of
every multivector unchanged. -/
theorem algebraMapInv_map (f : V →ₗ[K] V) (x : E K V) :
    algebraMapInv (ExteriorAlgebra.map f x) = algebraMapInv x := by
  induction x using ExteriorAlgebra.induction with
  | algebraMap r => rw [AlgHom.commutes]
  | ι v => rw [map_apply_ι, algebraMapInv_ι, algebraMapInv_ι]
  | mul a c ha hc => rw [map_mul, map_mul, ha, hc, map_mul]
  | add a c ha hc => rw [map_add, map_add, ha, hc, map_add]

/-! ### Cramer's rule for the outermorphism -/

/-- Composing the adjugate of `ExteriorAlgebra.map f` with
`ExteriorAlgebra.map f` multiplies every multivector `c` of any grade by
`f.det`, even when `f` is singular. -/
theorem adj_map_map (b : Basis (Fin n) K V) (f : V →ₗ[K] V) (c : E K V) :
    adj (pairingE b) (pairingE b) (ExteriorAlgebra.map f).toLinearMap (ExteriorAlgebra.map f c) =
      f.det • c := by
  apply (pairingE b).injective
  refine LinearMap.ext fun x => ?_
  rw [reading, map_smul, LinearMap.smul_apply, pairingE_apply, pairingE_apply,
    AlgHom.toLinearMap_apply, Orientation.meet_map, map_smul, algebraMapInv_map]

/-! ### The classical adjugate -/

/-- Linear map on `V` whose matrix in basis `b` is Mathlib's classical adjugate
`(LinearMap.toMatrix b b f).adjugate`, the transpose of the cofactor matrix. -/
def adjugateMap (b : Basis (Fin n) K V) (f : V →ₗ[K] V) : V →ₗ[K] V :=
  Matrix.toLin b b (LinearMap.toMatrix b b f).adjugate

/-- Composing `adjugateMap b f` after `f` equals `f.det • LinearMap.id`
(Cramer's rule on the left). -/
theorem adjugateMap_comp (b : Basis (Fin n) K V) (f : V →ₗ[K] V) :
    adjugateMap b f ∘ₗ f = f.det • LinearMap.id := by
  have h := congrArg (Matrix.toLin b b) (Matrix.adjugate_mul (LinearMap.toMatrix b b f))
  rw [Matrix.toLin_mul b b b, Matrix.toLin_toMatrix, map_smul, Matrix.toLin_one,
    LinearMap.det_toMatrix] at h
  exact h

/-- Composing `f` after `adjugateMap b f` equals `f.det • LinearMap.id`
(Cramer's rule on the right). -/
theorem comp_adjugateMap (b : Basis (Fin n) K V) (f : V →ₗ[K] V) :
    f ∘ₗ adjugateMap b f = f.det • LinearMap.id := by
  have h := congrArg (Matrix.toLin b b) (Matrix.mul_adjugate (LinearMap.toMatrix b b f))
  rw [Matrix.toLin_mul b b b, Matrix.toLin_toMatrix, map_smul, Matrix.toLin_one,
    LinearMap.det_toMatrix] at h
  exact h

/-- The `i`-th coordinate of `adjugateMap b f v` in basis `b` equals the
determinant obtained by replacing the `i`-th column `f (b i)` with `v`. -/
theorem repr_adjugateMap (b : Basis (Fin n) K V) (f : V →ₗ[K] V) (v : V) (i : Fin n) :
    b.repr (adjugateMap b f v) i = b.det (Function.update (fun j => f (b j)) i v) := by
  have hM : b.toMatrix (fun j => f (b j)) = LinearMap.toMatrix b b f := by
    ext i j
    rw [Basis.toMatrix_apply, LinearMap.toMatrix_apply]
  rw [Basis.det_apply, Basis.toMatrix_update, ← Matrix.cramer_apply,
    Matrix.cramer_eq_adjugate_mulVec, hM, adjugateMap, ← LinearMap.toMatrix_mulVec_repr b b,
    LinearMap.toMatrix_toLin]

/-- Replacing the `i`-th basis vector of `b` with `u` yields a tuple whose
determinant in `b` equals the `i`-th coordinate `b.repr u i`. -/
theorem det_update_basis (b : Basis (Fin n) K V) (i : Fin n) (u : V) :
    b.det (Function.update b i u) = b.repr u i := by
  rw [Basis.det_apply, Basis.toMatrix_update, Basis.toMatrix_self, ← Matrix.cramer_apply,
    Matrix.cramer_eq_adjugate_mulVec, Matrix.adjugate_one, Matrix.one_mulVec]

/-- Wedging `ι K u` with the complementary `(n - 1)`-blade `bladeOf w {i}ᶜ`
replaces `w i` with `u` in the `n`-fold outer product up to `sign K {i} {i}ᶜ`. -/
theorem ι_mul_bladeOf_compl (w : Fin n → V) (u : V) (i : Fin n) :
    ι K u * bladeOf w {i}ᶜ = sign K {i} {i}ᶜ • ιMulti K n (Function.update w i u) := by
  have h := bladeOf_mul (K := K) (Function.update w i u) {i} {i}ᶜ
  rw [if_pos (inter_compl _), union_compl, bladeOf_univ, bladeOf_singleton, Function.update_self,
    bladeOf_congr (Function.update w i u) w {i}ᶜ
      (fun j hj => Function.update_of_ne (by simpa using hj) u w)] at h
  exact h

/-- Wedging `ι K (adjugateMap b f v)` with the increasing complementary
`(n - 1)`-basis blade `bladeOf b {i}ᶜ` equals wedging `ι K v` with the image
of that blade under `ExteriorAlgebra.map f`. -/
theorem ι_adjugateMap_mul (b : Basis (Fin n) K V) (f : V →ₗ[K] V) (v : V) (i : Fin n) :
    ι K (adjugateMap b f v) * bladeOf b {i}ᶜ =
      ι K v * ExteriorAlgebra.map f (bladeOf b {i}ᶜ) := by
  rw [map_bladeOf, ι_mul_bladeOf_compl, ι_mul_bladeOf_compl, ιMulti_eq_det_smul b,
    ιMulti_eq_det_smul b, det_update_basis, repr_adjugateMap]

/-- On grade-one vectors, the adjugate of `ExteriorAlgebra.map f` across the
volume pairing `pairingE b` agrees with the classical adjugate `adjugateMap b f`. -/
theorem adj_map_ι (b : Basis (Fin n) K V) (f : V →ₗ[K] V) (v : V) :
    adj (pairingE b) (pairingE b) (ExteriorAlgebra.map f).toLinearMap (ι K v) =
      ι K (adjugateMap b f v) := by
  have key : (pairingE b (ι K (adjugateMap b f v))) ∘ₗ ofBlades b =
      (pairingE b (ι K v)) ∘ₗ (ExteriorAlgebra.map f).toLinearMap ∘ₗ ofBlades b := by
    refine ext_blade fun s => ?_
    simp only [LinearMap.comp_apply, ofBlades_blade, AlgHom.toLinearMap_apply, pairingE_eq_coeff]
    by_cases hs : 1 + s.card = n
    · obtain ⟨i, hi⟩ := Finset.card_eq_one.mp
        (show sᶜ.card = 1 by rw [Finset.card_compl, Fintype.card_fin]; omega)
      have hsi : s = {i}ᶜ := by rw [← hi, compl_compl]
      rw [hsi, ι_adjugateMap_mul]
    · rw [map_bladeOf, coeff_univ_eq_zero b _ (ι_mul_mem _ (bladeOf_mem b s)) hs,
        coeff_univ_eq_zero b _ (ι_mul_mem _ (bladeOf_mem _ s)) hs]
  symm
  apply (pairingE b).injective
  refine LinearMap.ext fun x => ?_
  obtain ⟨m, rfl⟩ := ofBlades_surjective b x
  rw [reading]
  exact LinearMap.congr_fun key m

/-- Applying `ExteriorAlgebra.map f` after the adjugate of
`ExteriorAlgebra.map f` scales every grade-one vector `ι K v` by `f.det`. -/
theorem map_adj_map_ι (b : Basis (Fin n) K V) (f : V →ₗ[K] V) (v : V) :
    ExteriorAlgebra.map f
        (adj (pairingE b) (pairingE b) (ExteriorAlgebra.map f).toLinearMap (ι K v)) =
      f.det • ι K v := by
  have hc := LinearMap.congr_fun (comp_adjugateMap b f) v
  rw [LinearMap.comp_apply, LinearMap.smul_apply, LinearMap.id_apply] at hc
  rw [adj_map_ι, map_apply_ι, hc, map_smul]

/-- info: 'Extensors.Cofactor.toMatrix_adj' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms toMatrix_adj

/-- info: 'Extensors.Cofactor.pairing_complement' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms pairing_complement

/-- info: 'Extensors.Cofactor.adj_map_map' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms adj_map_map

/-- info: 'Extensors.Cofactor.adjugateMap_comp' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms adjugateMap_comp

/-- info: 'Extensors.Cofactor.comp_adjugateMap' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms comp_adjugateMap

/-- info: 'Extensors.Cofactor.ι_adjugateMap_mul' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms ι_adjugateMap_mul

/-- info: 'Extensors.Cofactor.adj_map_ι' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms adj_map_ι

/-- info: 'Extensors.Cofactor.map_adj_map_ι' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms map_adj_map_ι

end
end Extensors.Cofactor
