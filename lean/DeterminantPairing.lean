import Models
import Mathlib.LinearAlgebra.Matrix.Determinant.Basic
import Mathlib.Tactic.Abel
import Mathlib.Tactic.Ring

/-!
# Partial pairing and the determinant

In projective three-space, two planes `u` and `v` meet along `u ^ v` and two
points `p` and `q` join into `p & q`. Because the regressive product is
associative, `u ^ v` can pair with `p` first to produce the plane
`(u & p) * v - (v & p) * u`, and evaluating that plane at `q` gives the
two-by-two determinant `(u & p) * (v & q) - (v & p) * (u & q)`.

In any dimension `n`, a dual functional `d` defines a grade-`(n - 1)` point
`point b d` whose right complement is `ι K d`. Regressive multiplication of an
outer product of `k + 1` vectors with one point expands as an alternating sum
of `k`-fold outer products weighted by the scalar readings
`reading b (h i) (point b d)`. Iterating that partial pairing across a join of
`k` points yields the `k × k` determinant of their pairwise readings, with no
extra sign depending on `k` or `n`.

Two subsimplex-selection results follow from this machinery. First, given
vectors whose readings on simplex corners form a Kronecker delta, the `k`-fold
outer product of `k` distinct corner vectors pairs to `1` on the join of the
same corners in the same order, and to `0` on any `k`-corner join that omits at
least one of them. Second, for a nondegenerate `n`-corner simplex in dimension
`n` (`b.dualBasis.det c ≠ 0`), normalizing the join of the complementary
corners by its own value pairs to `1` on the target subsimplex and `0` on every
other subsimplex of the same cardinality.

## Main definitions

* `Extensors.DeterminantPairing.point`: the grade-`(n - 1)` element
  `remove d (volume b)` whose right complement is `ι K d`.
* `Extensors.DeterminantPairing.joinList`, `Extensors.DeterminantPairing.join`:
  iterated regressive product of a list or `Fin k`-indexed family of elements,
  with empty join `volume b`.
* `Extensors.DeterminantPairing.reading`: scalar reading
  `algebraMapInv (meet b (ι K v) p)` of a vector `v` on an element `p`.
* `Extensors.DeterminantPairing.joinOver`: ordered regressive join of points
  `point b (c j)` over a finite subset `s` of corners.

## Main results

* `Extensors.DeterminantPairing.complement_point`,
  `Extensors.DeterminantPairing.point_mem`,
  `Extensors.DeterminantPairing.point_meet`: `point b d` has complement `ι K d`,
  lies in grade `n - 1`, and acts on the left by right contraction `remove d`.
* `Extensors.DeterminantPairing.complement_mul_ι`,
  `Extensors.DeterminantPairing.contractLeft_ιMulti`: contraction identities
  behind partial pairing.
* `Extensors.DeterminantPairing.meet_wedge_point`: partial pairing expanding
  `meet b (ιMulti K (k + 1) h) (point b d)` as an alternating sum of `k`-fold
  outer products weighted by `reading`.
* `Extensors.DeterminantPairing.pairing_det`: pairing an outer product of `k`
  vectors with the join of `k` points equals the determinant of their pairwise
  readings, with no sign depending on `k` or `n`.
* `Extensors.DeterminantPairing.wedge_reading_self`,
  `Extensors.DeterminantPairing.wedge_reading_other`: outer products of
  Kronecker-dual corner vectors select subsimplices of any degree `k`.
* `Extensors.DeterminantPairing.facet_other`,
  `Extensors.DeterminantPairing.facet_self`,
  `Extensors.DeterminantPairing.facet_normalized`: complementary corner joins
  vanish on distinct same-size subsimplices, evaluate to
  `sign K sᶜ s * b.dualBasis.det c` on their own subsimplex, and normalize to a
  Kronecker delta when `b.dualBasis.det c ≠ 0`.

## Implementation notes

* `reading_point` evaluates `reading b v (point b d)` as `(-1) ^ (n + 1) * d v`.
  That sign comes from parametrizing `point b d` as `remove d (volume b)` and
  never appears in `meet_wedge_point` or `pairing_det`, which are stated
  directly in terms of `reading`.
* `wedge_reading_self`/`wedge_reading_other` and `facet_normalized` treat the
  two subsimplex constructions separately. This file does not prove that the
  two constructions produce the same multivector.
* `Mathlib.LinearAlgebra.Matrix.Determinant.Basic` supplies `Matrix.det` and
  column expansion, while `Mathlib.Tactic.Abel` and `Mathlib.Tactic.Ring`
  handle additive and sign rearrangements. No metric appears anywhere here.
-/

namespace Extensors.DeterminantPairing

open Module Finset ExteriorAlgebra
open CliffordAlgebra (contractLeft involute)
open Extensors.Orientation (E cut remove contract volume meet)
open Extensors.Models
set_option autoImplicit false
noncomputable section

variable {K V : Type} [Field K] [AddCommGroup V] [Module K V] {n : ℕ}

/-! ### Signs of products of vectors -/

section Signs

variable {W : Type} [AddCommGroup W] [Module K W]

/-- Moving `ι K w` past an exterior product of `l.length` vectors multiplies the
product by `(-1) ^ l.length`. -/
theorem prod_mul_ι (l : List W) (w : W) :
    (l.map (ι K)).prod * ι K w = (-1 : K) ^ l.length • (ι K w * (l.map (ι K)).prod) := by
  induction l with
  | nil => simp
  | cons u l ih =>
    have hswap : ι K u * ι K w = -(ι K w * ι K u) :=
      eq_neg_of_add_eq_zero_left (ι_add_mul_swap u w)
    rw [List.map_cons, List.prod_cons, mul_assoc, ih, mul_smul_comm, ← mul_assoc, hswap, neg_mul,
      mul_assoc, List.length_cons, pow_succ, mul_neg_one, neg_smul, smul_neg]

/-- Grade involution multiplies an exterior product of `l.length` vectors by
`(-1) ^ l.length`. -/
theorem involute_prod (l : List W) :
    involute ((l.map (ι K)).prod) = (-1 : K) ^ l.length • (l.map (ι K)).prod := by
  induction l with
  | nil => simp
  | cons u l ih =>
    rw [List.map_cons, List.prod_cons, map_mul, ih, CliffordAlgebra.involute_ι, List.length_cons,
      pow_succ, neg_mul, mul_smul_comm, mul_neg_one, neg_smul]

/-- Express `ιMulti K k w` as the list product of `ι K` mapped over `List.ofFn w`. -/
theorem ιMulti_eq_prod {k : ℕ} (w : Fin k → W) :
    ιMulti K k w = ((List.ofFn w).map (ι K)).prod := by
  rw [ιMulti_apply, List.map_ofFn]
  rfl

/-- Moving `ι K u` past a `k`-fold outer product `ιMulti K k w` introduces the
sign `(-1) ^ k`. -/
theorem ιMulti_mul_ι {k : ℕ} (w : Fin k → W) (u : W) :
    ιMulti K k w * ι K u = (-1 : K) ^ k • (ι K u * ιMulti K k w) := by
  rw [ιMulti_eq_prod, prod_mul_ι, List.length_ofFn]

/-- Grade involution multiplies a `k`-fold outer product `ιMulti K k w` by
`(-1) ^ k`. -/
theorem involute_ιMulti {k : ℕ} (w : Fin k → W) :
    involute (ιMulti K k w) = (-1 : K) ^ k • ιMulti K k w := by
  rw [ιMulti_eq_prod, involute_prod, List.length_ofFn]

/-- Graded Leibniz rule for left contraction `contractLeft δ` on a right vector
factor `a * ι K w`. -/
theorem contractLeft_mul_ι (δ : Dual K W) (a : E K W) (w : W) :
    contractLeft δ (a * ι K w) = contractLeft δ a * ι K w + δ w • involute a := by
  induction a using CliffordAlgebra.left_induction with
  | algebraMap r =>
    rw [CliffordAlgebra.contractLeft_algebraMap_mul, CliffordAlgebra.contractLeft_ι,
      CliffordAlgebra.contractLeft_algebraMap, zero_mul, zero_add, AlgHom.commutes,
      Algebra.smul_def]
    exact Algebra.commutes r _
  | add x y hx hy =>
    rw [add_mul, map_add, map_add, map_add, hx, hy, add_mul, smul_add]
    abel
  | ι_mul a u ha =>
    change contractLeft δ (ι K u * a * ι K w) =
      contractLeft δ (ι K u * a) * ι K w + δ w • involute (ι K u * a)
    rw [mul_assoc, CliffordAlgebra.contractLeft_ι_mul, ha, CliffordAlgebra.contractLeft_ι_mul,
      map_mul, CliffordAlgebra.involute_ι]
    simp only [mul_add, sub_mul, smul_mul_assoc, mul_smul_comm, neg_mul, smul_neg, mul_assoc]
    abel

/-- Grade involution anticommutes with left contraction by a dual functional. -/
theorem involute_contractLeft (δ : Dual K W) (a : E K W) :
    involute (contractLeft δ a) = -contractLeft δ (involute a) := by
  induction a using CliffordAlgebra.left_induction with
  | algebraMap r =>
    rw [CliffordAlgebra.contractLeft_algebraMap, AlgHom.commutes,
      CliffordAlgebra.contractLeft_algebraMap, map_zero, neg_zero]
  | add x y hx hy => rw [map_add, map_add, hx, hy, map_add, map_add, neg_add]
  | ι_mul a u ha =>
    change involute (contractLeft δ (ι K u * a)) = -contractLeft δ (involute (ι K u * a))
    simp only [CliffordAlgebra.contractLeft_ι_mul, map_sub, map_smul, map_mul,
      CliffordAlgebra.involute_ι, ha, neg_mul, mul_neg, map_neg, neg_neg]

/-- Factoring out the head vector `h 0` from `ιMulti` when omitting a nonzero
index `i.succ`. -/
theorem ιMulti_succAbove_succ {k : ℕ} (h : Fin (k + 1 + 1) → W) (i : Fin (k + 1)) :
    ιMulti K (k + 1) (fun j => h (i.succ.succAbove j)) =
      ι K (h 0) * ιMulti K k (fun j => h (i.succAbove j).succ) := by
  rw [ιMulti_succ_apply]
  simp only [Matrix.vecTail, Function.comp_def, Fin.succ_succAbove_zero, Fin.succ_succAbove_succ]

/-- Alternating expansion of left contraction `contractLeft δ` applied to a
`(k + 1)`-fold outer product `ιMulti K (k + 1) h`. -/
theorem contractLeft_ιMulti {k : ℕ} (δ : Dual K W) (h : Fin (k + 1) → W) :
    contractLeft δ (ιMulti K (k + 1) h) =
      ∑ i : Fin (k + 1), ((-1 : K) ^ (i : ℕ) * δ (h i)) •
        ιMulti K k fun j => h (i.succAbove j) := by
  induction k with
  | zero =>
    simp only [ιMulti_succ_apply, ιMulti_zero_apply, mul_one, CliffordAlgebra.contractLeft_ι,
      Fin.sum_univ_succ, Finset.univ_eq_empty, Finset.sum_empty, add_zero, Fin.val_zero, pow_zero,
      one_mul, Algebra.algebraMap_eq_smul_one]
  | succ k ih =>
    have e0 : ιMulti K (k + 1 + 1) h = ι K (h 0) * ιMulti K (k + 1) (fun j => h j.succ) :=
      ιMulti_succ_apply h
    rw [e0, CliffordAlgebra.contractLeft_ι_mul, ih (fun j => h j.succ), Finset.mul_sum]
    conv_rhs => rw [Fin.sum_univ_succ]
    simp only [Fin.val_zero, pow_zero, one_mul, Fin.zero_succAbove, ιMulti_succAbove_succ,
      Fin.val_succ, pow_succ, mul_neg_one, neg_mul, neg_smul, Finset.sum_neg_distrib,
      mul_smul_comm, sub_eq_add_neg]

end Signs

/-! ### The complement of a product with a vector -/

/-- Complementing the scalar unit `1` into `a` returns `a`. -/
theorem complement_one (a : E K (Dual K V)) : Orientation.complement a (1 : E K V) = a := by
  simp [Orientation.complement]

/-- Complementing a single vector `ι K v` into `a` equals `cut v a`. -/
theorem complement_ι (a : E K (Dual K V)) (v : V) :
    Orientation.complement a (ι K v) = cut v a := by
  simp [Orientation.complement]

/-- Complementing `ι K v * x` into `a` first contracts `v` into `a` and then
complements `x`. -/
theorem complement_ι_mul (a : E K (Dual K V)) (v : V) (x : E K V) :
    Orientation.complement a (ι K v * x) = Orientation.complement (cut v a) x := by
  simp [Orientation.complement]

/-- Complementing a scalar `algebraMap K (E K V) r` into `a` scales `a` by `r`. -/
theorem complement_algebraMap (a : E K (Dual K V)) (r : K) :
    Orientation.complement a (algebraMap K (E K V) r) = r • a := by
  simp [Orientation.complement]

-- Graded Leibniz rule for `contractLeft d` on `ι K v * x` in `E K V`.
private theorem contractLeft_ι_mul' (d : Dual K V) (v : V) (x : E K V) :
    contractLeft d (ι K v * x) = d v • x - ι K v * contractLeft d x :=
  CliffordAlgebra.contractLeft_ι_mul d v x

-- `Orientation.complement a` preserves subtraction in its second argument.
private theorem complement_sub_right (a : E K (Dual K V)) (x y : E K V) :
    Orientation.complement a (x - y) =
      Orientation.complement a x - Orientation.complement a y :=
  map_sub _ _ _

-- `Orientation.complement a` preserves scalar multiplication in its second argument.
private theorem complement_smul_right (a : E K (Dual K V)) (r : K) (x : E K V) :
    Orientation.complement a (r • x) = r • Orientation.complement a x :=
  map_smul _ _ _

-- Negating the reference dual element `a` negates `Orientation.complement a x`.
private theorem complement_neg (a : E K (Dual K V)) (x : E K V) :
    Orientation.complement (-a) x = -Orientation.complement a x := by
  rw [map_neg, LinearMap.neg_apply]

/-- Specialization of `contractLeft_mul_ι` to `cut v` acting on `a * ι K d`. -/
theorem cut_mul_ι (v : V) (a : E K (Dual K V)) (d : Dual K V) :
    cut v (a * ι K d) = cut v a * ι K d + d v • involute a :=
  contractLeft_mul_ι (Dual.eval K V v) a d

/-- Grade involution anticommutes with `cut v`. -/
theorem involute_cut (v : V) (a : E K (Dual K V)) : involute (cut v a) = -cut v (involute a) :=
  involute_contractLeft (Dual.eval K V v) a

/-- Rewriting `Orientation.complement (cut v a * ι K d) x` by moving `cut v`
outside `a * ι K d`. -/
theorem complement_cut_mul_ι (v : V) (a : E K (Dual K V)) (d : Dual K V) (x : E K V) :
    Orientation.complement (cut v a * ι K d) x =
      Orientation.complement (cut v (a * ι K d)) x -
        d v • Orientation.complement (involute a) x := by
  rw [cut_mul_ι, map_add, LinearMap.add_apply, map_smul, LinearMap.smul_apply,
    add_sub_cancel_right]

/-- Pulling `involute` across `cut v` inside the first argument of
`Orientation.complement` introduces a minus sign. -/
theorem complement_involute_cut (v : V) (a : E K (Dual K V)) (x : E K V) :
    Orientation.complement (involute (cut v a)) x =
      -Orientation.complement (cut v (involute a)) x := by
  rw [involute_cut, complement_neg]

-- Inductive step for `complement_mul_ι` when prepending a vector factor `ι K v`.
private theorem complement_mul_ι_step (a : E K (Dual K V)) (d : Dual K V) (v : V) (x : E K V)
    (hx : Orientation.complement (cut v a) x * ι K d =
      Orientation.complement (cut v a * ι K d) x -
        Orientation.complement (involute (cut v a)) (contractLeft d x)) :
    Orientation.complement a (ι K v * x) * ι K d =
      Orientation.complement (a * ι K d) (ι K v * x) -
        Orientation.complement (involute a) (contractLeft d (ι K v * x)) := by
  have hr : Orientation.complement (involute a) (contractLeft d (ι K v * x)) =
      d v • Orientation.complement (involute a) x -
        Orientation.complement (cut v (involute a)) (contractLeft d x) := by
    rw [contractLeft_ι_mul', complement_sub_right, complement_smul_right, complement_ι_mul]
  rw [complement_ι_mul, complement_ι_mul, hx, complement_cut_mul_ι, complement_involute_cut, hr,
    sub_neg_eq_add, sub_sub_eq_add_sub, sub_add_eq_add_sub]

/-- Contraction identity relating right multiplication by `ι K d` on the
complement of `x` to left contraction `contractLeft d x`. -/
theorem complement_mul_ι (a : E K (Dual K V)) (d : Dual K V) (x : E K V) :
    Orientation.complement a x * ι K d =
      Orientation.complement (a * ι K d) x -
        Orientation.complement (involute a) (contractLeft d x) := by
  induction x using CliffordAlgebra.left_induction generalizing a with
  | algebraMap r =>
    change Orientation.complement a (algebraMap K (E K V) r) * ι K d =
      Orientation.complement (a * ι K d) (algebraMap K (E K V) r) -
        Orientation.complement (involute a) (contractLeft d (algebraMap K (E K V) r))
    rw [CliffordAlgebra.contractLeft_algebraMap, map_zero, sub_zero, complement_algebraMap,
      complement_algebraMap, smul_mul_assoc]
  | add x y hx hy =>
    rw [map_add, map_add, map_add, map_add, add_mul, hx, hy, add_sub_add_comm]
  | ι_mul x v hx => exact complement_mul_ι_step a d v x (hx (cut v a))

/-- Multiplying `volume b` on the right by any vector `ι K v` gives `0`. -/
theorem volume_mul_ι (b : Basis (Fin n) K V) (v : V) : volume b * ι K v = 0 := by
  rw [volume, ιMulti_mul_ι]
  change _ • (ι K v * volume b) = 0
  rw [ι_mul_volume, smul_zero]

/-- Grade involution scales `volume b` by `(-1) ^ n`. -/
theorem involute_volume (b : Basis (Fin n) K V) :
    involute (volume b) = (-1 : K) ^ n • volume b :=
  involute_ιMulti b

/-- Multiplying the complement of a `(k + 1)`-fold outer product on the right by
`ι K d` expands as an alternating sum of complements of `k`-fold outer products. -/
theorem complement_wedge_mul_ι (b : Basis (Fin n) K V) {k : ℕ} (h : Fin (k + 1) → V)
    (d : Dual K V) :
    Orientation.complement (volume b.dualBasis) (ιMulti K (k + 1) h) * ι K d =
      ∑ i : Fin (k + 1), ((-1 : K) ^ (i : ℕ) * ((-1) ^ (n + 1) * d (h i))) •
        Orientation.complement (volume b.dualBasis) (ιMulti K k fun j => h (i.succAbove j)) := by
  rw [complement_mul_ι, volume_mul_ι, map_zero, LinearMap.zero_apply, zero_sub,
    involute_volume, contractLeft_ιMulti, map_sum, ← Finset.sum_neg_distrib]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [map_smul, map_smul, LinearMap.smul_apply, smul_smul, ← neg_smul]
  congr 1
  ring

/-! ### Points, joins and readings -/

/-- Grade-`(n - 1)` point `remove d (volume b)` determined by a dual functional
`d`, chosen so that its right complement is `ι K d`. -/
def point (b : Basis (Fin n) K V) (d : Dual K V) : E K V := remove d (volume b)

/-- The right complement of `point b d` in `volume b.dualBasis` is `ι K d`. -/
theorem complement_point (b : Basis (Fin n) K V) (d : Dual K V) :
    Orientation.complement (volume b.dualBasis) (point b d) = ι K d := by
  rw [point, complement_remove _ (ι_mul_volume b.dualBasis), complement_volume, mul_one]

/-- Every `point b d` lies in the grade-`(n - 1)` exterior power `⋀[K]^(n - 1) V`. -/
theorem point_mem (b : Basis (Fin n) K V) (d : Dual K V) : point b d ∈ ⋀[K]^(n - 1) V := by
  obtain ⟨m, hm⟩ := ofBlades_surjective b (point b d)
  have hk : ofBlades b.dualBasis (complement m) ∈ ⋀[K]^1 (Dual K V) := by
    rw [← complement_ofBlades, hm, complement_point]
    simpa only [pow_one] using LinearMap.mem_range_self (ι K) d
  rw [← hm, ofBlades_apply]
  refine Submodule.sum_mem _ fun s _ => ?_
  by_cases hs : s.card = n - 1
  · exact Submodule.smul_mem _ _ (hs ▸ bladeOf_mem b s)
  · have hle := Finset.card_le_univ s
    rw [Fintype.card_fin] at hle
    have h0 := coeff_eq_zero_of_mem b.dualBasis (complement m) hk (s := sᶜ)
      (by rw [Finset.card_compl, Fintype.card_fin]; omega)
    simp only [complement, compl_compl] at h0
    rw [(mul_eq_zero.mp h0).resolve_right (sign_ne_zero s sᶜ), zero_smul]
    exact Submodule.zero_mem _

/-- Regressive multiplication by `point b d` on the left acts as right
contraction `remove d`. -/
theorem point_meet (b : Basis (Fin n) K V) (d : Dual K V) (x : E K V) :
    meet b (point b d) x = remove d x := by
  rw [meet, complement_point]
  simp [contract]

/-- Iterated regressive product of a list of multivectors, with empty join equal
to `volume b`. -/
def joinList (b : Basis (Fin n) K V) (l : List (E K V)) : E K V := l.foldr (meet b) (volume b)

/-- Iterated regressive product of a `Fin k`-indexed family of multivectors. -/
def join (b : Basis (Fin n) K V) {k : ℕ} (p : Fin k → E K V) : E K V := joinList b (List.ofFn p)

/-- The right complement turns `joinList b l` into the dual outer product of the
complements of the elements in `l`. -/
theorem complement_joinList (b : Basis (Fin n) K V) (l : List (E K V)) :
    Orientation.complement (volume b.dualBasis) (joinList b l) =
      (l.map (Orientation.complement (volume b.dualBasis))).prod := by
  induction l with
  | nil => simpa [joinList] using complement_volume b
  | cons x l ih =>
    rw [joinList, List.foldr_cons, ← joinList, complement_meet, ih, List.map_cons, List.prod_cons]

/-- The join of zero elements is `volume b`. -/
theorem join_zero (b : Basis (Fin n) K V) (p : Fin 0 → E K V) : join b p = volume b := by
  simp [join, joinList]

/-- Joining `k + 1` elements takes the regressive product of the first element
with the join of the remaining `k` elements. -/
theorem join_succ (b : Basis (Fin n) K V) {k : ℕ} (p : Fin (k + 1) → E K V) :
    join b p = meet b (p 0) (join b fun j => p j.succ) := by
  simp [join, joinList, List.ofFn_succ]

/-- Scalar reading of a vector `v` paired regressively with `p`. -/
def reading (b : Basis (Fin n) K V) (v : V) (p : E K V) : K := algebraMapInv (meet b (ι K v) p)

/-- The regressive product `meet b (ι K v) (point b d)` is a pure scalar equal
to `(-1) ^ (n + 1) * d v`. -/
theorem meet_ι_point (b : Basis (Fin n) K V) (v : V) (d : Dual K V) :
    meet b (ι K v) (point b d) = algebraMap K (E K V) ((-1) ^ (n + 1) * d v) := by
  apply complement_injective b
  have h := complement_wedge_mul_ι b (k := 0) (fun _ => v) d
  simp only [ιMulti_succ_apply, ιMulti_zero_apply, mul_one, Fin.sum_univ_succ,
    Finset.univ_eq_empty, Finset.sum_empty, add_zero, Fin.val_zero, pow_zero, one_mul,
    complement_one] at h
  rw [complement_meet, complement_point, complement_algebraMap]
  exact h

/-- Evaluating `reading b v` on `point b d` gives `(-1) ^ (n + 1) * d v`, a sign
arising from the parametrization `point b d = remove d (volume b)`. -/
theorem reading_point (b : Basis (Fin n) K V) (v : V) (d : Dual K V) :
    reading b v (point b d) = (-1) ^ (n + 1) * d v := by
  rw [reading, meet_ι_point]
  exact algebraMap_leftInverse V _

/-! ### Partial pairing and the determinant -/

/-- Regressive multiplication of a `(k + 1)`-fold outer product with `point b d`
expands as an alternating sum of `k`-fold outer products weighted by the scalar
readings `reading b (h i) (point b d)`. -/
theorem meet_wedge_point (b : Basis (Fin n) K V) {k : ℕ} (h : Fin (k + 1) → V) (d : Dual K V) :
    meet b (ιMulti K (k + 1) h) (point b d) =
      ∑ i : Fin (k + 1), ((-1 : K) ^ (i : ℕ) * reading b (h i) (point b d)) •
        ιMulti K k fun j => h (i.succAbove j) := by
  apply complement_injective b
  rw [complement_meet, complement_point, complement_wedge_mul_ι, map_sum]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [map_smul, reading_point]

/-- Pairing the outer product of `k` vectors with the join of `k` points yields
the `k × k` determinant of their pairwise readings, with no extra sign
depending on `k` or the ambient dimension `n`. -/
theorem pairing_det (b : Basis (Fin n) K V) {k : ℕ} (h : Fin k → V) (d : Fin k → Dual K V) :
    meet b (ιMulti K k h) (join b fun j => point b (d j)) =
      algebraMap K (E K V)
        (Matrix.det (Matrix.of fun i j => reading b (h i) (point b (d j)))) := by
  induction k with
  | zero => rw [join_zero, meet_volume, ιMulti_zero_apply, Matrix.det_fin_zero, map_one]
  | succ k ih =>
    rw [join_succ, ← meet_assoc, meet_wedge_point, meet_sum_left, Matrix.det_succ_column_zero,
      map_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [meet_smul_left, ih, Algebra.smul_def, ← map_mul]
    rfl

/-! ### Subsimplices -/

/-- Given vectors whose readings on simplex corners form a Kronecker delta, the
outer product of `k` distinct corner vectors indexed by an injection `σ` pairs
to `1` on the join of the same `k` corners taken in the same order. -/
theorem wedge_reading_self (b : Basis (Fin n) K V) {m k : ℕ} (g : Fin m → V)
    (c : Fin m → Dual K V)
    (hgc : ∀ i j, reading b (g i) (point b (c j)) = if i = j then 1 else 0)
    (σ : Fin k → Fin m) (hσ : Function.Injective σ) :
    meet b (ιMulti K k fun i => g (σ i)) (join b fun j => point b (c (σ j))) = 1 := by
  have h1 : (Matrix.of fun i j => reading b (g (σ i)) (point b (c (σ j)))) =
      (1 : Matrix (Fin k) (Fin k) K) := by
    ext i j
    simp [hgc, Matrix.one_apply, hσ.eq_iff]
  rw [pairing_det, h1, Matrix.det_one, map_one]

/-- Given vectors whose readings on simplex corners form a Kronecker delta, a
`k`-fold outer product pairs to `0` on any `k`-corner join that omits at least
one of its corners. -/
theorem wedge_reading_other (b : Basis (Fin n) K V) {m k : ℕ} (g : Fin m → V)
    (c : Fin m → Dual K V)
    (hgc : ∀ i j, reading b (g i) (point b (c j)) = if i = j then 1 else 0)
    (σ τ : Fin k → Fin m) (i : Fin k) (hi : ∀ j, σ i ≠ τ j) :
    meet b (ιMulti K k fun i => g (σ i)) (join b fun j => point b (c (τ j))) = 0 := by
  rw [pairing_det, Matrix.det_eq_zero_of_row_eq_zero i (fun j => by simp [hgc, hi j]), map_zero]

/-- Ordered regressive join of the points `point b (c j)` over `j ∈ s` in
increasing index order. -/
def joinOver (b : Basis (Fin n) K V) {m : ℕ} (c : Fin m → Dual K V) (s : Finset (Fin m)) :
    E K V :=
  joinList b ((s.sort (· ≤ ·)).map fun j => point b (c j))

/-- The right complement of `joinOver b c s` is the ordered dual blade
`bladeOf c s`. -/
theorem complement_joinOver (b : Basis (Fin n) K V) {m : ℕ} (c : Fin m → Dual K V)
    (s : Finset (Fin m)) :
    Orientation.complement (volume b.dualBasis) (joinOver b c s) = bladeOf c s := by
  rw [joinOver, complement_joinList, List.map_map, bladeOf]
  congr 1
  exact List.map_congr_left fun j _ => complement_point b (c j)

/-- The join of the corners outside `s` pairs to `0` with any distinct subset
`t` of the same cardinality. -/
theorem facet_other (b : Basis (Fin n) K V) {m : ℕ} (c : Fin m → Dual K V)
    (s t : Finset (Fin m)) (hcard : t.card = s.card) (hne : t ≠ s) :
    meet b (joinOver b c sᶜ) (joinOver b c t) = 0 := by
  apply complement_injective b
  rw [complement_meet, complement_joinOver, complement_joinOver, bladeOf_mul, map_zero, if_neg]
  intro h
  have hsub : t ⊆ s := disjoint_compl_left_iff.mp (Finset.disjoint_iff_inter_eq_empty.mpr h)
  exact hne (Finset.eq_of_subset_of_card_le hsub hcard.ge)

/-- For an `n`-corner simplex in dimension `n`, pairing the complementary join
`joinOver b c sᶜ` with `joinOver b c s` yields the pure scalar
`sign K sᶜ s * b.dualBasis.det c`. -/
theorem facet_self (b : Basis (Fin n) K V) (c : Fin n → Dual K V) (s : Finset (Fin n)) :
    meet b (joinOver b c sᶜ) (joinOver b c s) =
      algebraMap K (E K V) (sign K sᶜ s * b.dualBasis.det c) := by
  have h1 : sᶜ ∩ s = ∅ := by rw [Finset.inter_comm, Finset.inter_compl]
  have h2 : sᶜ ∪ s = univ := by rw [Finset.union_comm, Finset.union_compl]
  apply complement_injective b
  rw [complement_meet, complement_joinOver, complement_joinOver, bladeOf_mul, if_pos h1, h2,
    bladeOf_univ, ιMulti_eq_det_smul b.dualBasis, complement_algebraMap, smul_smul]

/-- For a nondegenerate `n`-corner simplex (`b.dualBasis.det c ≠ 0`),
normalizing `joinOver b c sᶜ` by its own value pairs to `1` on `joinOver b c s`
and to `0` on every other subsimplex `t` of the same cardinality. -/
theorem facet_normalized (b : Basis (Fin n) K V) (c : Fin n → Dual K V)
    (hc : b.dualBasis.det c ≠ 0) (s t : Finset (Fin n)) (hcard : t.card = s.card) :
    meet b ((sign K sᶜ s * b.dualBasis.det c)⁻¹ • joinOver b c sᶜ) (joinOver b c t) =
      if t = s then 1 else 0 := by
  rw [meet_smul_left]
  split_ifs with hts
  · rw [hts, facet_self, Algebra.smul_def, ← map_mul,
      inv_mul_cancel₀ (mul_ne_zero (sign_ne_zero _ _) hc), map_one]
  · rw [facet_other b c s t hcard hts, smul_zero]

/-- info: 'Extensors.DeterminantPairing.contractLeft_ιMulti' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms contractLeft_ιMulti

/-- info: 'Extensors.DeterminantPairing.complement_mul_ι' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms complement_mul_ι

/-- info: 'Extensors.DeterminantPairing.complement_point' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms complement_point

/-- info: 'Extensors.DeterminantPairing.point_mem' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms point_mem

/-- info: 'Extensors.DeterminantPairing.point_meet' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms point_meet

/-- info: 'Extensors.DeterminantPairing.meet_wedge_point' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms meet_wedge_point

/-- info: 'Extensors.DeterminantPairing.pairing_det' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms pairing_det

/-- info: 'Extensors.DeterminantPairing.wedge_reading_self' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms wedge_reading_self

/-- info: 'Extensors.DeterminantPairing.wedge_reading_other' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms wedge_reading_other

/-- info: 'Extensors.DeterminantPairing.facet_other' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms facet_other

/-- info: 'Extensors.DeterminantPairing.facet_self' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms facet_self

/-- info: 'Extensors.DeterminantPairing.facet_normalized' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms facet_normalized

end
end Extensors.DeterminantPairing
