import Mathlib.LinearAlgebra.CliffordAlgebra.Contraction
import Mathlib.LinearAlgebra.ExteriorAlgebra.Basic
import Mathlib.LinearAlgebra.Determinant
import Mathlib.LinearAlgebra.Dual.Basis

/-!
# Orientation under reflection

Two constructions can give identical multivector coefficients and require
opposite signs under reflection. Even a nonlinear function of the
coefficients alone would have to give two answers for the same input.

For example, the outer product of an ordered basis has the coefficients
of the unit for the regressive product. Its regressive product with a
multivector `x` therefore has the same coefficients as `x`. Reflecting
the basis reverses its volume. If `x` reflects to `y`, the product of
the reflected ingredients consequently gives `-y`. The two answers
differ whenever the reflected image `y` is nonzero over the reals.

More generally, a linear map acts on an outer product by acting on each
factor. For the regressive product, acting on the factors introduces an
extra factor of the determinant when the reference volume stays fixed.
This rule holds even for singular maps. A reflection contributes a minus
sign. One orientation tag (`extrinsic` or `intrinsic`) per value suffices
to track the sign under both products.

Here `meet` denotes the regressive product. Contracting the first argument
into the dual volume gives its right complement. Contracting the result
into the second argument from the right gives their regressive product.

## Main definitions

* `Extensors.Orientation.E`: shorthand for Mathlib's `ExteriorAlgebra K V`.
* `Extensors.Orientation.meet`: the metric-free regressive product with respect
  to the reference volume `volume b`.
* `Extensors.Orientation.OrientationKind`: `extrinsic` or `intrinsic`, with
  propagation rules `OrientationKind.wedge`, `OrientationKind.meet`, and
  `OrientationKind.flip`.
* `Extensors.Orientation.reflect`: reflection action on an oriented multivector.

## Main results

* `Extensors.Orientation.volume_map`: any linear map `f` scales `volume b` by
  `f.det`.
* `Extensors.Orientation.meet_map`: acting by any linear map `f` on both
  factors of `meet` multiplies the transformed result by `f.det`.
* `Extensors.Orientation.preserves_iff`: `ExteriorAlgebra.map f` preserves
  `meet` identically if and only if `f.det = 1`.
* `Extensors.Orientation.lost_history`: over a characteristic-zero field, for
  any linear map `f` of determinant `-1` and any `x` with
  `ExteriorAlgebra.map f x ≠ 0`, no function `decode` of unoriented
  coefficients alone can both map `x` to `ExteriorAlgebra.map f x` and map
  `meet b (volume b) x` to the meet of the separately transformed ingredients
  `meet b (ExteriorAlgebra.map f (volume b)) (ExteriorAlgebra.map f x)`.
* `Extensors.Orientation.reflect_wedge`, `Extensors.Orientation.reflect_meet`:
  carrying one `OrientationKind` per value makes reflection commute with both
  outer and regressive products.

## Implementation notes

* `Mathlib.LinearAlgebra.CliffordAlgebra.Contraction` is imported solely
  because Mathlib defines `ExteriorAlgebra K V` as `CliffordAlgebra 0` (the
  identically zero quadratic form, carrying no metric). Exterior contractions
  (`contractLeft`, `contractRight`) therefore live in `CliffordAlgebra.Contraction`,
  and the folding definitions (`foldl`, `foldr`) and induction theorems
  (`left_induction`, `right_induction`) live in `CliffordAlgebra.Fold`, reached
  transitively. No metric or inner product appears anywhere in this file.
* `meet` is certified here through `unit_meet` and `meet_map`, which are the
  only properties needed for the determinant law, `lost_history`, and
  orientation propagation.
-/

namespace Extensors.Orientation

open ExteriorAlgebra Module
open scoped Matrix
-- In Mathlib, `ExteriorAlgebra K V` is `CliffordAlgebra (0 : QuadraticForm K V)`,
-- so exterior contractions and folds live in `CliffordAlgebra` with zero metric.
open CliffordAlgebra (contractLeft contractRight foldl foldr)
set_option autoImplicit false
noncomputable section

variable {K V : Type} [Field K] [AddCommGroup V] [Module K V] {n : ℕ}

/-! ### Metric-free regressive product on the exterior algebra -/

/-- Shorthand for Mathlib's coordinate-free exterior algebra `ExteriorAlgebra K V`
(internally `CliffordAlgebra 0`, with zero quadratic form). -/
abbrev E (K V : Type) [Field K] [AddCommGroup V] [Module K V] := ExteriorAlgebra K V

/-- Left contraction of a primal vector `v` into a dual exterior element. -/
def cut : V →ₗ[K] E K (Dual K V) →ₗ[K] E K (Dual K V) :=
  contractLeft.comp (Dual.eval K V)

/-- Right contraction of a dual functional `d` into a primal exterior element. -/
def remove : Dual K V →ₗ[K] E K V →ₗ[K] E K V :=
  contractRight.flip

/-- Right complement obtained by iteratively contracting the factors of `x`
into a dual exterior element `a` (typically the dual reference volume). -/
def complement : E K (Dual K V) →ₗ[K] E K V →ₗ[K] E K (Dual K V) :=
  foldl 0 cut fun v x => by
    change contractLeft (Dual.eval K V v) (contractLeft (Dual.eval K V v) x) = _
    rw [CliffordAlgebra.contractLeft_contractLeft]
    exact (zero_smul K x).symm

/-- Iterated right contraction of a dual exterior element into a primal
exterior element `y`. -/
def contract : E K V →ₗ[K] E K (Dual K V) →ₗ[K] E K V :=
  foldr 0 remove fun d x => by
    change contractRight (contractRight x d) d = _
    rw [CliffordAlgebra.contractRight_contractRight]
    exact (zero_smul K x).symm

/-- The unit reference volume `b 0 ∧ ⋯ ∧ b (n - 1)` of an ordered basis `b`. -/
def volume (b : Basis (Fin n) K V) : E K V := ιMulti K n b

/-- The metric-free regressive product of `x` and `y` relative to the reference
volume of `b`: contract the right complement of `x` into `y`. -/
def meet (b : Basis (Fin n) K V) (x y : E K V) : E K V :=
  contract y (complement (volume b.dualBasis) x)

/-! ### Determinant law under linear maps -/

-- Each building block (`cut`, `remove`, `complement`, `contract`) is natural in
-- `f` and `f.dualMap`, so pulling `ExteriorAlgebra.map f` across `meet` reduces
-- to its action on `volume b.dualBasis`.
private theorem cut_map (f : V →ₗ[K] V) (v : V) (a : E K (Dual K V)) :
    ExteriorAlgebra.map f.dualMap (cut (f v) a) =
      cut v (ExteriorAlgebra.map f.dualMap a) := by
  induction a using CliffordAlgebra.left_induction with
  | algebraMap r => simp [cut, CliffordAlgebra.contractLeft_algebraMap]
  | add x y hx hy => simp only [map_add, hx, hy]
  | ι_mul x d hx =>
    change _ = cut v (ExteriorAlgebra.map f.dualMap (ι K d * x))
    simp only [map_mul, map_apply_ι]
    simp only [cut, LinearMap.comp_apply, CliffordAlgebra.contractLeft_ι_mul, map_sub,
      map_smul, map_mul, map_apply_ι, Dual.eval_apply, LinearMap.dualMap_apply] at hx ⊢
    rw [hx]

private theorem remove_map (f : V →ₗ[K] V) (d : Dual K V) (a : E K V) :
    remove d (ExteriorAlgebra.map f a) =
      ExteriorAlgebra.map f (remove (f.dualMap d) a) := by
  induction a using CliffordAlgebra.right_induction with
  | algebraMap r => simp [remove, CliffordAlgebra.contractRight_algebraMap]
  | add x y hx hy => simp only [map_add, hx, hy]
  | mul_ι v x hx =>
    change remove d (ExteriorAlgebra.map f (x * ι K v)) = _
    simp only [map_mul, map_apply_ι]
    simp only [remove, LinearMap.flip_apply, CliffordAlgebra.contractRight_mul_ι, map_sub,
      map_smul, map_mul, map_apply_ι, LinearMap.dualMap_apply] at hx ⊢
    rw [hx]

private theorem complement_map (f : V →ₗ[K] V) (a : E K (Dual K V)) (x : E K V) :
    ExteriorAlgebra.map f.dualMap (complement a (ExteriorAlgebra.map f x)) =
      complement (ExteriorAlgebra.map f.dualMap a) x := by
  induction x using CliffordAlgebra.right_induction with
  | algebraMap r => simp [complement]
  | add x y hx hy => simp only [map_add, hx, hy]
  | mul_ι v x hx =>
    change ExteriorAlgebra.map _ (complement a (ExteriorAlgebra.map f (x * ι K v))) = _
    simp only [complement, map_mul, map_apply_ι, CliffordAlgebra.foldl_mul,
      CliffordAlgebra.foldl_ι, cut_map] at hx ⊢
    rw [hx]

private theorem contract_map (f : V →ₗ[K] V) (y : E K V) (a : E K (Dual K V)) :
    contract (ExteriorAlgebra.map f y) a =
      ExteriorAlgebra.map f (contract y (ExteriorAlgebra.map f.dualMap a)) := by
  induction a using CliffordAlgebra.left_induction with
  | algebraMap r => simp [contract]
  | add x z hx hz => simp only [map_add, hx, hz]
  | ι_mul x d hx =>
    change _ = ExteriorAlgebra.map f (contract y (ExteriorAlgebra.map f.dualMap (ι K d * x)))
    simp only [contract, map_mul, map_apply_ι, CliffordAlgebra.foldr_mul,
      CliffordAlgebra.foldr_ι] at hx ⊢
    rw [hx, remove_map]

/-- Any linear map `f` multiplies the unit reference volume `volume b` by its
determinant `f.det`. In particular, a reflection reverses `volume b`. -/
theorem volume_map (b : Basis (Fin n) K V) (f : V →ₗ[K] V) :
    ExteriorAlgebra.map f (volume b) = f.det • volume b := by
  have h : ιMulti K n (M := V) = b.det.smulRight (volume b) := by
    refine b.ext_alternating fun i hi => ?_
    let σ : Equiv.Perm (Fin n) := Equiv.ofBijective i (Finite.injective_iff_bijective.1 hi)
    change ιMulti K n (b ∘ σ) = (b.det.smulRight (volume b)) (b ∘ σ)
    rw [AlternatingMap.map_perm, AlternatingMap.map_perm]
    simp [volume, Basis.det_self]
  unfold volume
  rw [map_apply_ιMulti, h]
  simp [Basis.det_comp, Basis.det_self, volume]

private theorem dual_det (b : Basis (Fin n) K V) (f : V →ₗ[K] V) :
    f.dualMap.det = f.det := by
  have ht : LinearMap.toMatrix b.dualBasis b.dualBasis f.dualMap =
      (LinearMap.toMatrix b b f)ᵀ := by
    ext i j
    rw [LinearMap.toMatrix_apply, Basis.dualBasis_repr, LinearMap.dualMap_apply,
      Basis.dualBasis_apply, Matrix.transpose_apply, LinearMap.toMatrix_apply]
  rw [← LinearMap.det_toMatrix b.dualBasis, ht, Matrix.det_transpose, LinearMap.det_toMatrix]

/-- Applying any linear map `f` (including singular maps) to both factors of
the regressive product pulls out a factor of `f.det` when the reference volume
stays fixed. -/
theorem meet_map (b : Basis (Fin n) K V) (f : V →ₗ[K] V) (x y : E K V) :
    meet b (ExteriorAlgebra.map f x) (ExteriorAlgebra.map f y) =
      f.det • ExteriorAlgebra.map f (meet b x y) := by
  unfold meet
  rw [contract_map, complement_map, volume_map, dual_det b, map_smul,
    LinearMap.smul_apply, map_smul, map_smul]

private theorem cut_vanish (v : V) {k : ℕ} (d : Fin k → Dual K V)
    (h : ∀ i, d i v = 0) : cut v (ιMulti K k d) = 0 := by
  induction k with
  | zero => simp [cut, CliffordAlgebra.contractLeft_one]
  | succ k ih =>
    have ht := ih (Matrix.vecTail d) (fun i => h i.succ)
    simp only [cut, LinearMap.comp_apply] at ht
    rw [ιMulti_succ_apply]
    simp only [cut, LinearMap.comp_apply, CliffordAlgebra.contractLeft_ι_mul, ht,
      Dual.eval_apply, h, zero_smul, mul_zero, sub_zero]

private theorem strip {k : ℕ} (v : Fin k → V) (d : Fin k → Dual K V)
    (h : ∀ i j, d i (v j) = if j = i then 1 else 0) :
    complement (ιMulti K k d) (ιMulti K k v) = 1 := by
  induction k with
  | zero => simp [complement]
  | succ k ih =>
    have ht := cut_vanish (v 0) (Matrix.vecTail d) (fun i => by
      change d i.succ (v 0) = 0
      simp [h, Ne.symm (Fin.succ_ne_zero i)])
    have hc : cut (v 0) (ιMulti K (k+1) d) = ιMulti K k (Matrix.vecTail d) := by
      simp only [cut, LinearMap.comp_apply] at ht
      rw [ιMulti_succ_apply]
      simp [cut, CliffordAlgebra.contractLeft_ι_mul, ht, h]
    rw [ιMulti_succ_apply v]
    unfold complement
    rw [CliffordAlgebra.foldl_mul, CliffordAlgebra.foldl_ι, hc]
    exact ih (Matrix.vecTail v) (Matrix.vecTail d) (fun i j => by
      change d i.succ (v j.succ) = _
      simp [h])

/-- The reference volume `volume b` is the left unit for `meet b`. -/
theorem unit_meet (b : Basis (Fin n) K V) (x : E K V) : meet b (volume b) x = x := by
  unfold meet volume
  rw [strip _ _ b.dualBasis_apply_self]
  simp [contract]

/-- The outer product commutes with every linear map `f` without any determinant factor. -/
theorem wedge_map (f : V →ₗ[K] V) (x y : E K V) :
    ExteriorAlgebra.map f (x * y) = ExteriorAlgebra.map f x * ExteriorAlgebra.map f y :=
  map_mul _ _ _

/-- A linear map preserves `meet b` on all inputs if and only if `f.det = 1`,
which evaluating on `volume b` and `1` exposes directly. -/
theorem preserves_iff (b : Basis (Fin n) K V) (f : V →ₗ[K] V) :
    (∀ x y, meet b (ExteriorAlgebra.map f x) (ExteriorAlgebra.map f y) =
      ExteriorAlgebra.map f (meet b x y)) ↔ f.det = 1 := by
  constructor
  · intro h
    have hu := h (volume b) 1
    rw [meet_map, unit_meet, map_one, Algebra.smul_def, mul_one, ← map_one (algebraMap K (E K V)),
      algebraMap_inj] at hu
    exact hu
  · intro h x y
    rw [meet_map, h, one_smul]

/-- Under a linear map `f` that rescales a single basis direction `b w` by `r`,
the meet of the transformed factors equals `r` times the transformed meet
`ExteriorAlgebra.map f (meet b x y)`. -/
theorem rescale (b : Basis (Fin n) K V) (f : V →ₗ[K] V) (w : Fin n) (r : K)
    (h : ∀ i, f (b i) = (if i = w then r else 1) • b i) (x y : E K V) :
    meet b (ExteriorAlgebra.map f x) (ExteriorAlgebra.map f y) =
      r • ExteriorAlgebra.map f (meet b x y) := by
  have hd : f.det = r := by
    have hh := b.det_comp f b
    rw [show (f ∘ b) = fun i => (if i = w then r else 1) • b i from funext h] at hh
    have hm : b.det (fun i => (if i = w then r else 1) • b i) =
        (∏ i, if i = w then r else 1) • b.det b :=
      b.det.toMultilinearMap.map_smul_univ (fun i => if i = w then r else 1) b
    rw [hm] at hh
    simpa [Basis.det_self] using hh.symm
  rw [meet_map, hd]

/-! ### Unoriented obstruction and orientation propagation -/

/-- Over a characteristic-zero field (`2 ≠ 0`), no function `decode` of
unoriented coefficients alone (even nonlinear) can map `x` to
`ExteriorAlgebra.map f x` while also mapping `meet b (volume b) x` to the meet
of the separately transformed ingredients when `f.det = -1` and
`ExteriorAlgebra.map f x ≠ 0`, since `meet b (volume b) x = x` whereas the two
required outputs differ by a minus sign. -/
theorem lost_history [CharZero K] (b : Basis (Fin n) K V) (f : V →ₗ[K] V)
    (hf : f.det = -1) (x : E K V) (hx : ExteriorAlgebra.map f x ≠ 0) :
    ¬ ∃ decode : E K V → E K V, decode x = ExteriorAlgebra.map f x ∧
       decode (meet b (volume b) x) =
         meet b (ExteriorAlgebra.map f (volume b)) (ExteriorAlgebra.map f x) := by
  rintro ⟨decode, h, h'⟩
  -- Since `meet b (volume b) x = x`, `decode x` would have to equal both `f(x)` and `-f(x)`.
  rw [meet_map, unit_meet, hf, neg_one_smul, h] at h'
  apply hx
  have hz : (2 : K) • ExteriorAlgebra.map f x = 0 := by
    rw [two_smul, ← sub_neg_eq_add, sub_eq_zero]
    exact h'
  exact (smul_eq_zero.mp hz).resolve_left two_ne_zero

/-- Orientation tag carried alongside a multivector: `extrinsic` transforms by
`ExteriorAlgebra.map f` under reflection, while `intrinsic` adds a minus sign. -/
inductive OrientationKind where
  | extrinsic
  | intrinsic
  deriving DecidableEq

/-- Orientation propagation under the outer product: like orientations yield
`extrinsic` and opposite orientations yield `intrinsic`. -/
def OrientationKind.wedge : OrientationKind → OrientationKind → OrientationKind
  | .extrinsic, .extrinsic => .extrinsic
  | .intrinsic, .intrinsic => .extrinsic
  | .extrinsic, .intrinsic => .intrinsic
  | .intrinsic, .extrinsic => .intrinsic

/-- Orientation propagation under the regressive product: like orientations
yield `intrinsic` and opposite orientations yield `extrinsic`. -/
def OrientationKind.meet : OrientationKind → OrientationKind → OrientationKind
  | .extrinsic, .extrinsic => .intrinsic
  | .intrinsic, .intrinsic => .intrinsic
  | .extrinsic, .intrinsic => .extrinsic
  | .intrinsic, .extrinsic => .extrinsic

/-- Exchange `extrinsic` and `intrinsic` orientation. -/
def OrientationKind.flip : OrientationKind → OrientationKind
  | .extrinsic => .intrinsic
  | .intrinsic => .extrinsic

/-- Regressive orientation propagation is the flip of outer orientation propagation. -/
theorem OrientationKind.meet_eq_flip_wedge (p q : OrientationKind) :
    p.meet q = (p.wedge q).flip := by
  cases p <;> cases q <;> rfl

/-- Reflection action of `f` on an element carrying orientation `k`: `extrinsic`
transforms by `ExteriorAlgebra.map f`, while `intrinsic` adds a minus sign. -/
def reflect (f : V →ₗ[K] V) (k : OrientationKind) (x : E K V) : E K V :=
  match k with
  | .extrinsic => ExteriorAlgebra.map f x
  | .intrinsic => -ExteriorAlgebra.map f x

/-- Reflection commutes with the outer product under `OrientationKind.wedge`. -/
theorem reflect_wedge (f : V →ₗ[K] V) (p q : OrientationKind) (x y : E K V) :
    reflect f (p.wedge q) (x * y) = reflect f p x * reflect f q y := by
  cases p <;> cases q <;> simp [reflect, OrientationKind.wedge]

/-- Any transformation with `f.det = -1` commutes with the regressive product
under `OrientationKind.meet`. -/
theorem reflect_meet (b : Basis (Fin n) K V) (f : V →ₗ[K] V) (hf : f.det = -1)
    (p q : OrientationKind) (x y : E K V) :
    reflect f (p.meet q) (meet b x y) = meet b (reflect f p x) (reflect f q y) := by
  have left (a c : E K V) : meet b (-a) c = -meet b a c := by simp [meet]
  have right (a c : E K V) : meet b a (-c) = -meet b a c := by simp [meet]
  cases p <;> cases q <;> simp [reflect, OrientationKind.meet, left, right, meet_map, hf]

/-- info: 'Extensors.Orientation.volume_map' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms volume_map

/-- info: 'Extensors.Orientation.meet_map' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms meet_map

/-- info: 'Extensors.Orientation.unit_meet' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms unit_meet

/-- info: 'Extensors.Orientation.preserves_iff' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms preserves_iff

/-- info: 'Extensors.Orientation.rescale' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms rescale

/-- info: 'Extensors.Orientation.lost_history' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms lost_history

/-- info: 'Extensors.Orientation.reflect_meet' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms reflect_meet

/-- info: 'Extensors.Orientation.reflect_wedge' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms reflect_wedge

end
end Extensors.Orientation
