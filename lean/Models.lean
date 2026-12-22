import Adjugate
import Orientation
import Mathlib.Data.Finset.Sort
import Mathlib.LinearAlgebra.ExteriorAlgebra.Grading
import Mathlib.Tactic.Abel

/-!
# Equivalence of the exterior-algebra models

Two models of the exterior algebra appear across this proof collection.
`Completeness.lean` and `Adjugate.lean` represent a multivector by its scalar
coefficients on subsets of basis vectors, whereas `Orientation.lean` and
`Equivariance.lean` work in Mathlib's coordinate-free `ExteriorAlgebra K V`.
This file constructs a basis-indexed equivalence between the two models and
derives the structural laws of the regressive product from it.

Given an ordered basis `b` of `V`, sending each subset `s` of basis indices to
the ordered outer product `bladeOf b s` extends linearly to a bijection
`bladeEquiv b : MV K n ≃ₗ[K] E K V`. Under that identification, coordinate
outer multiplication `wedgeBlade` matches multiplication in `ExteriorAlgebra K V`,
and coordinate regressive multiplication `meetBlade` matches the contraction
definition `Orientation.meet b`.

Taking the right complement into `E K (Dual K V)` is injective and turns
`meet b` into the outer product of the complements (`complement_meet`).
Because the complement of `volume b` is `1`, associativity of `meet b` and its
right unit `volume b` follow directly. Expanding elements in the basis blades
gives the grade law for `meet b` (`j + k = n + g`, vanishing when `j + k < n`),
and transporting `Adjugate.pairing` across `bladeEquiv b` shows that the volume
pairing agrees both with the scalar part of `meet b` and with the unit-volume
coefficient of the outer product.

## Main definitions

* `Extensors.Models.bladeOf`: ordered outer product of `ι K (v i)` over `i ∈ s`
  in increasing index order.
* `Extensors.Models.ofBlades`, `Extensors.Models.bladeEquiv`: the linear map
  and linear equivalence `MV K n ≃ₗ[K] E K V` sending each basis blade `s` to
  `bladeOf b s`.
* `Extensors.Models.pairingE`: the metric-free volume pairing
  `E K V ≃ₗ[K] Dual K (E K V)` transported from `Adjugate.pairing` along
  `bladeEquiv b`.

## Main results

* `Extensors.Models.bladeOf_eq_ιMulti`, `Extensors.Models.bladeOf_mul`:
  `bladeOf` agrees with Mathlib's `ιMulti` on the increasing embedding of `s`,
  and multiplies ordered blades by `sign K s t` for disjoint subsets and `0`
  for overlapping ones.
* `Extensors.Models.bladeEquiv_wedgeBlade`,
  `Extensors.Models.bladeEquiv_meetBlade`: `bladeEquiv b` intertwines both
  `wedgeBlade` and `meetBlade` with multiplication and `Orientation.meet b`.
* `Extensors.Models.complement_meet`, `Extensors.Models.meet_assoc`,
  `Extensors.Models.meet_volume`: the right complement sends `meet b` to the
  dual outer product, and together with injectivity and `complement_volume`
  yields associativity and the right unit `volume b`.
* `Extensors.Models.meet_mem`, `Extensors.Models.meet_eq_zero_of_lt`: the
  regressive product of grades `j` and `k` has grade `g` when `j + k = n + g`
  and vanishes when `j + k < n`.
* `Extensors.Models.pairing_eq_meet`, `Extensors.Models.pairingE_apply`,
  `Extensors.Models.pairingE_eq_coeff`: `Adjugate.pairing` and `pairingE b`
  agree with the scalar part of `meet b` and with the unit-volume coefficient
  of the outer product.

## Implementation notes

* No metric or inner product appears anywhere in this file.
* `meet_mem` states the grade law `j + k - n = g` without natural-number
  subtraction as `j + k = n + g`. `meet_volume` supplies the right unit for
  `meet b`, matching the left unit `Extensors.Orientation.unit_meet`.
* `Mathlib.Data.Finset.Sort` orders blade subsets for `bladeOf`,
  `Mathlib.LinearAlgebra.ExteriorAlgebra.Grading` supplies the graded subspaces
  `⋀[K]^k V` and `GradedRing.proj`, and `Mathlib.Tactic.Abel` handles additive
  cancellation in `complement_remove`.
-/

namespace Extensors.Models

open Module Finset ExteriorAlgebra
open CliffordAlgebra (contractLeft contractRight)
open Extensors.Orientation (E cut remove contract volume meet)
set_option autoImplicit false
noncomputable section

variable {K V : Type} [Field K] [AddCommGroup V] [Module K V] {n : ℕ}

/-! ### Ordered products of a family of vectors -/

/-- Ordered outer product of `ι K (v i)` for `i ∈ s` in increasing index order. -/
def bladeOf (v : Fin n → V) (s : Blade n) : E K V :=
  ((s.sort (· ≤ ·)).map fun i => ι K (v i)).prod

/-- The empty subset produces the scalar unit `1`. -/
@[simp] theorem bladeOf_empty (v : Fin n → V) : bladeOf (K := K) v ∅ = 1 := by
  simp [bladeOf]

/-- A singleton subset `{i}` produces the vector `ι K (v i)`. -/
@[simp] theorem bladeOf_singleton (v : Fin n → V) (i : Fin n) :
    bladeOf (K := K) v {i} = ι K (v i) := by
  simp [bladeOf]

/-- Inserting an index `a` strictly below every element of `s` multiplies
`bladeOf v s` on the left by `ι K (v a)`. -/
theorem bladeOf_insert (v : Fin n → V) (a : Fin n) (s : Blade n) (h : ∀ x ∈ s, a < x) :
    bladeOf (K := K) v (insert a s) = ι K (v a) * bladeOf v s := by
  have ha : a ∉ s := fun h' => lt_irrefl a (h a h')
  unfold bladeOf
  rw [Finset.sort_insert (r := (· ≤ ·)) (fun x hx => (h x hx).le) ha, List.map_cons,
    List.prod_cons]

/-- The full subset `univ` yields the `n`-fold outer product `ιMulti K n v`. -/
theorem bladeOf_univ (v : Fin n → V) : bladeOf (K := K) v univ = ιMulti K n v := by
  rw [bladeOf, Fin.sort_univ, ιMulti_apply, List.ofFn_eq_map]

/-- `bladeOf v s` agrees with Mathlib's `ιMulti` evaluated along the increasing
order embedding `s.orderEmbOfFin rfl`. -/
theorem bladeOf_eq_ιMulti (v : Fin n → V) (s : Blade n) :
    bladeOf (K := K) v s = ιMulti K s.card fun i => v (s.orderEmbOfFin rfl i) := by
  rw [ιMulti_apply, List.ofFn_eq_map, bladeOf, ← Finset.listMap_orderEmbOfFin_finRange s rfl,
    List.map_map]
  rfl

/-- `bladeOf v s` lies in the grade-`s.card` exterior power `⋀[K]^s.card V`. -/
theorem bladeOf_mem (v : Fin n → V) (s : Blade n) : bladeOf (K := K) v s ∈ ⋀[K]^s.card V := by
  rw [bladeOf_eq_ιMulti]
  exact ExteriorAlgebra.ιMulti_range K s.card (Set.mem_range_self _)

/-- `bladeOf v s` depends only on the values of `v` at indices in `s`. -/
theorem bladeOf_congr (v w : Fin n → V) (s : Blade n) (h : ∀ i ∈ s, v i = w i) :
    bladeOf (K := K) v s = bladeOf w s := by
  unfold bladeOf
  congr 1
  exact List.map_congr_left fun i hi => by rw [h i ((Finset.mem_sort _).mp hi)]

/-- An outermorphism `ExteriorAlgebra.map f` acts on `bladeOf v s` by applying
`f` to each vector `v i`. -/
theorem map_bladeOf {W : Type} [AddCommGroup W] [Module K W] (f : V →ₗ[K] W) (v : Fin n → V)
    (s : Blade n) : ExteriorAlgebra.map f (bladeOf v s) = bladeOf (fun i => f (v i)) s := by
  unfold bladeOf
  rw [map_list_prod, List.map_map]
  congr 1
  exact List.map_congr_left fun i _ => map_apply_ι f (v i)

/-- Every vector `ι K v` has zero scalar part under `algebraMapInv`. -/
theorem algebraMapInv_ι (v : V) : algebraMapInv (ι K v) = 0 := by
  simp [algebraMapInv]

/-- The scalar part of `bladeOf v s` is `1` for `s = ∅` and `0` for every
nonempty blade. -/
theorem algebraMapInv_bladeOf (v : Fin n → V) (s : Blade n) :
    algebraMapInv (bladeOf (K := K) v s) = if s = ∅ then 1 else 0 := by
  induction s using Finset.induction_on_min with
  | h0 => simp
  | step a s ha _ =>
    rw [bladeOf_insert v a s ha, map_mul, algebraMapInv_ι, zero_mul,
      if_neg (Finset.insert_ne_empty a s)]

/-! ### Signs of ordered products -/

/-- The inversion sign `sign K s t` factors as a product over `i ∈ s`, each
counting elements of `t` strictly below `i`. -/
theorem sign_eq_prod (s t : Blade n) :
    sign K s t = ∏ i ∈ s, (-1 : K) ^ (t.filter (· < i)).card := by
  rw [sign, Finset.card_filter, Finset.sum_product, Finset.prod_pow_eq_pow_sum]
  congr 1
  exact Finset.sum_congr rfl fun i _ => (Finset.card_filter _ _).symm

/-- Every inversion sign `sign K s t` is nonzero. -/
theorem sign_ne_zero (s t : Blade n) : sign K s t ≠ 0 := fun h => by
  have h1 := sign_cancel (K := K) s t
  rw [h, zero_mul] at h1
  exact zero_ne_one h1

/-- Inserting a fresh index `a ∉ s` multiplies `sign K s t` by the parity of
elements of `t` strictly below `a`. -/
theorem sign_insert (a : Fin n) (s t : Blade n) (ha : a ∉ s) :
    sign K (insert a s) t = (-1 : K) ^ (t.filter (· < a)).card * sign K s t := by
  rw [sign_eq_prod, sign_eq_prod, Finset.prod_insert ha]

/-- Multiplying `bladeOf v t` on the left by `ι K (v i)` vanishes when `i ∈ t`
and otherwise inserts `i` with the parity of elements of `t` below `i`. -/
theorem ι_mul_bladeOf (v : Fin n → V) (i : Fin n) (t : Blade n) :
    ι K (v i) * bladeOf v t =
      if i ∈ t then 0 else (-1 : K) ^ (t.filter (· < i)).card • bladeOf v (insert i t) := by
  induction t using Finset.induction_on_min with
  | h0 => simp
  | step a t ha ih =>
    have hat : a ∉ t := fun h' => lt_irrefl a (ha a h')
    rw [bladeOf_insert v a t ha, ← mul_assoc]
    rcases lt_trichotomy i a with hia | rfl | hai
    · have hit : i ∉ insert a t := by
        rw [Finset.mem_insert]
        rintro (rfl | h')
        · exact lt_irrefl _ hia
        · exact lt_asymm hia (ha i h')
      have hlow : ∀ x ∈ insert a t, i < x := by
        intro x hx
        rcases Finset.mem_insert.mp hx with rfl | hx
        · exact hia
        · exact hia.trans (ha x hx)
      have hf : (insert a t).filter (· < i) = ∅ :=
        Finset.filter_eq_empty_iff.mpr fun x hx => not_lt.mpr (hlow x hx).le
      rw [if_neg hit, hf, Finset.card_empty, pow_zero, one_smul, bladeOf_insert v i _ hlow,
        bladeOf_insert v a t ha, mul_assoc]
    · rw [if_pos (Finset.mem_insert_self i t), ι_sq_zero, zero_mul]
    · have hswap : ι K (v i) * ι K (v a) = -(ι K (v a) * ι K (v i)) :=
        eq_neg_of_add_eq_zero_left (ι_add_mul_swap (v i) (v a))
      rw [hswap, neg_mul, mul_assoc, ih]
      by_cases hit : i ∈ t
      · rw [if_pos hit, if_pos (Finset.mem_insert_of_mem hit), mul_zero, neg_zero]
      · have hit' : i ∉ insert a t := by
          rw [Finset.mem_insert]
          rintro (rfl | h')
          · exact lt_irrefl _ hai
          · exact hit h'
        have hlow : ∀ x ∈ insert i t, a < x := by
          intro x hx
          rcases Finset.mem_insert.mp hx with rfl | hx
          · exact hai
          · exact ha x hx
        have hf : (insert a t).filter (· < i) = insert a (t.filter (· < i)) := by
          rw [Finset.filter_insert, if_pos hai]
        have haf : a ∉ t.filter (· < i) := fun h' => hat (Finset.mem_of_mem_filter a h')
        rw [if_neg hit, if_neg hit', hf, Finset.card_insert_of_not_mem haf, pow_succ,
          mul_smul_comm, ← bladeOf_insert v a _ hlow, Finset.insert_comm a i t, mul_neg_one,
          neg_smul]

/-- Multiplying two ordered blades `bladeOf v s` and `bladeOf v t` gives
`sign K s t • bladeOf v (s ∪ t)` when `s` and `t` are disjoint, and `0`
otherwise. -/
theorem bladeOf_mul (v : Fin n → V) (s t : Blade n) :
    bladeOf (K := K) v s * bladeOf v t =
      if s ∩ t = ∅ then sign K s t • bladeOf v (s ∪ t) else 0 := by
  induction s using Finset.induction_on_min with
  | h0 => simp [sign]
  | step a s ha ih =>
    have has : a ∉ s := fun h' => lt_irrefl a (ha a h')
    rw [bladeOf_insert v a s ha, mul_assoc, ih]
    by_cases hst : s ∩ t = ∅
    · rw [if_pos hst, mul_smul_comm, ι_mul_bladeOf]
      by_cases hat : a ∈ t
      · have hne : insert a s ∩ t ≠ ∅ :=
          Finset.ne_empty_of_mem (Finset.mem_inter.mpr ⟨Finset.mem_insert_self a s, hat⟩)
        rw [if_pos (Finset.mem_union_right s hat), if_neg hne, smul_zero]
      · have hau : a ∉ s ∪ t := fun h' => (Finset.mem_union.mp h').elim has hat
        have hint : insert a s ∩ t = ∅ := by
          rw [Finset.insert_inter_of_not_mem hat, hst]
        have hf : (s ∪ t).filter (· < a) = t.filter (· < a) := by
          rw [Finset.filter_union, Finset.filter_eq_empty_iff.mpr
            (fun x hx => not_lt.mpr (ha x hx).le), Finset.empty_union]
        rw [if_neg hau, if_pos hint, hf, smul_smul, sign_insert a s t has, Finset.insert_union,
          mul_comm]
    · have hne : insert a s ∩ t ≠ ∅ := by
        intro h'
        apply hst
        rw [← Finset.subset_empty, ← h']
        exact Finset.inter_subset_inter_right (Finset.subset_insert a s)
      rw [if_neg hst, if_neg hne, mul_zero]

/-! ### The equivalence of the blade-coordinate model with the exterior algebra -/

/-- Linear map sending a coordinate multivector `x : MV K n` to the linear
combination `∑ s, x s • bladeOf v s` in `E K V`. -/
def ofBlades (v : Fin n → V) : MV K n →ₗ[K] E K V where
  toFun x := ∑ s, x s • bladeOf v s
  map_add' x y := by simp [add_smul, Finset.sum_add_distrib]
  map_smul' c x := by simp [mul_smul, Finset.smul_sum]

/-- Explicit sum formula for `ofBlades v x`. -/
theorem ofBlades_apply (v : Fin n → V) (x : MV K n) :
    ofBlades v x = ∑ s, x s • bladeOf v s := rfl

/-- `ofBlades v` sends the coordinate basis blade `blade s` to `bladeOf v s`. -/
@[simp] theorem ofBlades_blade (v : Fin n → V) (s : Blade n) :
    ofBlades (K := K) v (blade s) = bladeOf v s := by
  simp [ofBlades_apply, blade]

/-- `ofBlades v` intertwines coordinate right outer multiplication `wedgeBlade`
with multiplication by `bladeOf v t` in `E K V`. -/
theorem ofBlades_wedgeBlade (v : Fin n → V) (x : MV K n) (t : Blade n) :
    ofBlades v (wedgeBlade x t) = ofBlades v x * bladeOf v t := by
  unfold wedgeBlade
  rw [map_sum, ofBlades_apply, Finset.sum_mul]
  refine Finset.sum_congr rfl fun s _ => ?_
  rw [smul_mul_assoc, bladeOf_mul]
  split_ifs
  · rw [map_smul, ofBlades_blade, mul_smul]
  · rw [map_zero, smul_zero]

/-- Two linear maps out of `MV K n` are equal if they agree on every basis blade
`blade s`. -/
theorem ext_blade {W : Type} [AddCommGroup W] [Module K W] {φ ψ : MV K n →ₗ[K] W}
    (h : ∀ s, φ (blade s) = ψ (blade s)) : φ = ψ := by
  refine LinearMap.ext fun x => ?_
  have hx : x = ∑ s, x s • blade (K := K) s := by
    conv_lhs => rw [← expand x]
    simp
  rw [hx, map_sum, map_sum]
  exact Finset.sum_congr rfl fun s _ => by rw [map_smul, map_smul, h]

/-- The `n`-fold outer product `ιMulti K n w` equals `b.det w • volume b`. -/
theorem ιMulti_eq_det_smul (b : Basis (Fin n) K V) (w : Fin n → V) :
    ιMulti K n w = b.det w • volume b := by
  have hc : ⇑(b.constr K w) ∘ ⇑b = w := funext fun i => b.constr_basis K w i
  have hd : LinearMap.det (b.constr K w) = b.det w := by
    have h := b.det_comp (b.constr K w) b
    rw [hc, b.det_self, mul_one] at h
    exact h.symm
  have h := Orientation.volume_map b (b.constr K w)
  rw [volume, map_apply_ιMulti, hc, hd] at h
  exact h

/-- The reference volume `volume b` of a basis `b` is nonzero in `E K V`. -/
theorem volume_ne_zero (b : Basis (Fin n) K V) : volume b ≠ 0 := fun h => by
  have h1 := Orientation.unit_meet b (1 : E K V)
  rw [h, meet, map_zero, map_zero] at h1
  exact zero_ne_one h1

/-- For any basis `b` of `V`, `ofBlades b` is injective. -/
theorem ofBlades_injective (b : Basis (Fin n) K V) :
    Function.Injective (ofBlades (K := K) b) := by
  rw [← LinearMap.ker_eq_bot, LinearMap.ker_eq_bot']
  intro x hx
  funext t
  induction t using Finset.strongInduction with
  | H t ih =>
    have key : ofBlades b x * bladeOf b tᶜ = (x t * sign K t tᶜ) • volume b := by
      rw [ofBlades_apply, Finset.sum_mul, Finset.sum_eq_single t]
      · rw [smul_mul_assoc, bladeOf_mul, if_pos (inter_compl t), union_compl, bladeOf_univ,
          smul_smul]
        rfl
      · intro s _ hst
        rw [smul_mul_assoc, bladeOf_mul]
        split_ifs with hd
        · have hsub : s ⊆ t :=
            disjoint_compl_right_iff.mp (Finset.disjoint_iff_inter_eq_empty.mpr hd)
          rw [ih s (Finset.ssubset_iff_subset_ne.mpr ⟨hsub, hst⟩)]
          simp
        · rw [smul_zero]
      · intro h
        exact absurd (Finset.mem_univ t) h
    rw [hx, zero_mul] at key
    rcases smul_eq_zero.mp key.symm with h | h
    · rcases mul_eq_zero.mp h with h | h
      · exact h
      · exact absurd h (sign_ne_zero t tᶜ)
    · exact absurd h (volume_ne_zero b)

/-- For any basis `b` of `V`, `ofBlades b` is surjective onto `E K V`. -/
theorem ofBlades_surjective (b : Basis (Fin n) K V) :
    Function.Surjective (ofBlades (K := K) b) := by
  intro y
  induction y using CliffordAlgebra.right_induction with
  | algebraMap r =>
    exact ⟨r • blade ∅, by
      rw [map_smul, ofBlades_blade, bladeOf_empty, Algebra.algebraMap_eq_smul_one]⟩
  | add y z hy hz =>
    obtain ⟨a, rfl⟩ := hy
    obtain ⟨c, rfl⟩ := hz
    exact ⟨a + c, map_add _ _ _⟩
  | mul_ι m y hy =>
    obtain ⟨a, rfl⟩ := hy
    refine ⟨∑ i, b.repr m i • wedgeBlade a {i}, ?_⟩
    change _ = ofBlades b a * ι K m
    conv_rhs => rw [← b.sum_repr m]
    simp only [map_sum, map_smul, ofBlades_wedgeBlade, bladeOf_singleton, Finset.mul_sum,
      mul_smul_comm]

/-- Linear equivalence `MV K n ≃ₗ[K] E K V` identifying the coordinate blade
model with Mathlib's coordinate-free exterior algebra in basis `b`. -/
def bladeEquiv (b : Basis (Fin n) K V) : MV K n ≃ₗ[K] E K V :=
  LinearEquiv.ofBijective (ofBlades b) ⟨ofBlades_injective b, ofBlades_surjective b⟩

/-- Underlying map of `bladeEquiv b` is `ofBlades b`. -/
theorem bladeEquiv_apply (b : Basis (Fin n) K V) (x : MV K n) :
    bladeEquiv b x = ofBlades b x := rfl

/-- `bladeEquiv b` sends each coordinate basis blade `blade s` to `bladeOf b s`. -/
theorem bladeEquiv_blade (b : Basis (Fin n) K V) (s : Blade n) :
    bladeEquiv b (blade s) = bladeOf b s := ofBlades_blade b s

/-- `bladeEquiv b` transports coordinate outer multiplication `wedgeBlade` to
exterior multiplication in `E K V`. -/
theorem bladeEquiv_wedgeBlade (b : Basis (Fin n) K V) (x : MV K n) (t : Blade n) :
    bladeEquiv b (wedgeBlade x t) = bladeEquiv b x * bladeEquiv b (blade t) := by
  rw [bladeEquiv_blade]
  exact ofBlades_wedgeBlade b x t

/-! ### Grades -/

/-- If `ofBlades b x` lies in grade `k`, then every coordinate `x s` of
cardinality `s.card ≠ k` vanishes. -/
theorem coeff_eq_zero_of_mem (b : Basis (Fin n) K V) {k : ℕ} (x : MV K n)
    (hx : ofBlades b x ∈ ⋀[K]^k V) {s : Blade n} (hs : s.card ≠ k) : x s = 0 := by
  let P := GradedRing.proj (fun i : ℕ => ⋀[K]^i V) k
  have hsame : ∀ w : E K V, w ∈ ⋀[K]^k V → P w = w := fun w hw =>
    DirectSum.decompose_of_mem_same (fun i : ℕ => ⋀[K]^i V) hw
  have hne : ∀ (w : E K V) (j : ℕ), w ∈ ⋀[K]^j V → j ≠ k → P w = 0 := fun w j hw hj =>
    DirectSum.decompose_of_mem_ne (fun i : ℕ => ⋀[K]^i V) hw hj
  have hP : ∀ t : Blade n,
      P (x t • bladeOf b t) = (if t.card = k then x t else 0) • bladeOf b t := by
    intro t
    have hm : x t • bladeOf (K := K) b t ∈ ⋀[K]^t.card V :=
      Submodule.smul_mem _ _ (bladeOf_mem b t)
    by_cases ht : t.card = k
    · rw [if_pos ht]
      exact hsame _ (ht ▸ hm)
    · rw [if_neg ht, zero_smul]
      exact hne _ _ hm ht
  have h1 : P (ofBlades b x) = ofBlades b (fun t => if t.card = k then x t else 0) := by
    rw [ofBlades_apply, map_sum, ofBlades_apply]
    exact Finset.sum_congr rfl fun t _ => hP t
  have h2 : P (ofBlades b x) = ofBlades b x := hsame _ hx
  have h3 := congrFun (ofBlades_injective b (h1.symm.trans h2)) s
  simp only [if_neg hs] at h3
  exact h3.symm

/-! ### The complement and the regressive product -/

-- Left-contracting a vector `v` into a dual product vanishes when `v`
-- annihilates every factor in the product and annihilates the trailing element.
private theorem cut_bladeOf_mul (v : V) (d : Fin n → Dual K V) (u : Blade n) (a : E K (Dual K V))
    (hd : ∀ j ∈ u, d j v = 0) (ha : cut v a = 0) : cut v (bladeOf d u * a) = 0 := by
  induction u using Finset.induction_on_min with
  | h0 => simpa using ha
  | step j u hj ih =>
    have ht := ih fun i hi => hd i (Finset.mem_insert_of_mem hi)
    simp only [cut, LinearMap.comp_apply] at ht
    rw [bladeOf_insert d j u hj, mul_assoc]
    simp only [cut, LinearMap.comp_apply, CliffordAlgebra.contractLeft_ι_mul, ht,
      Dual.eval_apply, hd j (Finset.mem_insert_self j u), zero_smul, mul_zero, sub_zero]

-- Iteratively contracting a primal blade `bladeOf w s` into `bladeOf d s * a`
-- strips off the matching dual blade `bladeOf d s`, leaving `a`.
private theorem complement_bladeOf_mul (w : Fin n → V) (d : Fin n → Dual K V) (s : Blade n)
    (a : E K (Dual K V))
    (hdual : ∀ i ∈ s, ∀ j ∈ s, d i (w j) = if j = i then 1 else 0)
    (ha : ∀ i ∈ s, cut (w i) a = 0) :
    Orientation.complement (bladeOf d s * a) (bladeOf w s) = a := by
  induction s using Finset.induction_on_min with
  | h0 => simp [Orientation.complement]
  | step i s hi ih =>
    have his : i ∉ s := fun h' => lt_irrefl i (hi i h')
    have hz : cut (w i) (bladeOf d s * a) = 0 := by
      refine cut_bladeOf_mul (w i) d s a (fun j hj => ?_) (ha i (Finset.mem_insert_self i s))
      rw [hdual j (Finset.mem_insert_of_mem hj) i (Finset.mem_insert_self i s),
        if_neg (fun h' : i = j => his (h' ▸ hj))]
    have hc : cut (w i) (bladeOf d (insert i s) * a) = bladeOf d s * a := by
      simp only [cut, LinearMap.comp_apply] at hz
      rw [bladeOf_insert d i s hi, mul_assoc]
      simp only [cut, LinearMap.comp_apply, CliffordAlgebra.contractLeft_ι_mul, hz,
        Dual.eval_apply, hdual i (Finset.mem_insert_self i s) i (Finset.mem_insert_self i s),
        if_true, one_smul, mul_zero, sub_zero]
    rw [bladeOf_insert w i s hi]
    unfold Orientation.complement
    rw [CliffordAlgebra.foldl_mul, CliffordAlgebra.foldl_ι, hc]
    exact ih (fun p hp q hq => hdual p (Finset.mem_insert_of_mem hp) q
      (Finset.mem_insert_of_mem hq)) (fun p hp => ha p (Finset.mem_insert_of_mem hp))

/-- The right complement of `bladeOf b s` in `volume b.dualBasis` is the signed
complementary dual blade `sign K s sᶜ • bladeOf b.dualBasis sᶜ`. -/
theorem complement_bladeOf (b : Basis (Fin n) K V) (s : Blade n) :
    Orientation.complement (volume b.dualBasis) (bladeOf b s) =
      sign K s sᶜ • bladeOf b.dualBasis sᶜ := by
  have hv : volume b.dualBasis =
      sign K s sᶜ • (bladeOf b.dualBasis s * bladeOf b.dualBasis sᶜ) := by
    rw [bladeOf_mul, if_pos (inter_compl s), union_compl, bladeOf_univ, smul_smul, sign_cancel,
      one_smul]
    rfl
  have ha : ∀ i ∈ s, cut (b i) (bladeOf (K := K) b.dualBasis sᶜ) = 0 := by
    intro i hi
    have h := cut_bladeOf_mul (b i) b.dualBasis sᶜ 1 (fun j hj => ?_)
      (by simp [cut, CliffordAlgebra.contractLeft_one])
    · rwa [mul_one] at h
    · rw [b.dualBasis_apply_self, if_neg (fun h' : i = j => Finset.mem_compl.mp hj (h' ▸ hi))]
  rw [hv, map_smul, LinearMap.smul_apply,
    complement_bladeOf_mul b b.dualBasis s _ (fun i _ j _ => b.dualBasis_apply_self i j) ha]

/-- The right complement of `volume b` in `volume b.dualBasis` is `1`. -/
theorem complement_volume (b : Basis (Fin n) K V) :
    Orientation.complement (volume b.dualBasis) (volume b) = 1 := by
  have h := complement_bladeOf b univ
  rw [bladeOf_univ, compl_univ, bladeOf_empty] at h
  simpa [sign] using h

/-- `ofBlades` intertwines the coordinate right complement `Extensors.complement`
with `Orientation.complement (volume b.dualBasis)`. -/
theorem complement_ofBlades (b : Basis (Fin n) K V) (x : MV K n) :
    Orientation.complement (volume b.dualBasis) (ofBlades b x) =
      ofBlades b.dualBasis (complement x) := by
  rw [ofBlades_apply, map_sum, ofBlades_apply,
    ← Equiv.sum_comp (Function.Involutive.toPerm compl compl_involutive)]
  refine Finset.sum_congr rfl fun s _ => ?_
  simp only [map_smul, complement_bladeOf, Function.Involutive.coe_toPerm, complement,
    compl_compl, smul_smul]

/-- The right complement `Orientation.complement (volume b.dualBasis)` is
injective on `E K V`. -/
theorem complement_injective (b : Basis (Fin n) K V) :
    Function.Injective (Orientation.complement (volume b.dualBasis) : E K V → E K (Dual K V)) := by
  intro x y h
  obtain ⟨x', rfl⟩ := ofBlades_surjective b x
  obtain ⟨y', rfl⟩ := ofBlades_surjective b y
  rw [complement_ofBlades, complement_ofBlades] at h
  have h' : Adjugate.signedComplement K n x' = Adjugate.signedComplement K n y' :=
    ofBlades_injective b.dualBasis h
  rw [(Adjugate.signedComplement K n).injective h']

/-- Multiplying the top-grade volume `volume b` on the left by any vector
`ι K v` gives `0`. -/
theorem ι_mul_volume (b : Basis (Fin n) K V) (v : V) : ι K v * volume b = 0 := by
  rw [← b.sum_repr v, map_sum, Finset.sum_mul]
  refine Finset.sum_eq_zero fun i _ => ?_
  rw [map_smul, smul_mul_assoc, volume, ιMulti_apply, ι_mul_prod_list, smul_zero]

/-- For any dual element `T` annihilated on the left by every dual vector,
taking the complement of `remove d z` multiplies the complement of `z` on the
left by `ι K d`. -/
theorem complement_remove (T : E K (Dual K V)) (hT : ∀ d, ι K d * T = 0) (d : Dual K V)
    (z : E K V) :
    Orientation.complement T (remove d z) = ι K d * Orientation.complement T z := by
  induction z using CliffordAlgebra.right_induction with
  | algebraMap r =>
    simp [remove, Orientation.complement, hT]
  | add x y hx hy => simp only [map_add, hx, hy, mul_add]
  | mul_ι v x hx =>
    change Orientation.complement T (remove d (x * ι K v)) =
      ι K d * Orientation.complement T (x * ι K v)
    have h1 : remove d (x * ι K v) = d v • x - remove d x * ι K v := by
      simp [remove, CliffordAlgebra.contractRight_mul_ι]
    have h2 : ∀ y : E K V,
        Orientation.complement T (y * ι K v) = cut v (Orientation.complement T y) := fun y => by
      simp [Orientation.complement]
    rw [h1, map_sub, map_smul, h2, h2, hx]
    simp only [cut, LinearMap.comp_apply, CliffordAlgebra.contractLeft_ι_mul, Dual.eval_apply]
    abel

/-- For any dual element `T` satisfying `∀ d, ι K d * T = 0`, taking the
complement of `contract y a` multiplies `Orientation.complement T y` on the
left by `a`. -/
theorem complement_contract (T : E K (Dual K V)) (hT : ∀ d, ι K d * T = 0) (y : E K V)
    (a : E K (Dual K V)) :
    Orientation.complement T (contract y a) = a * Orientation.complement T y := by
  induction a using CliffordAlgebra.left_induction with
  | algebraMap r =>
    change Orientation.complement T (contract y (algebraMap K (E K (Dual K V)) r)) =
      algebraMap K (E K (Dual K V)) r * Orientation.complement T y
    have h1 : contract y (algebraMap K (E K (Dual K V)) r) = r • y := by simp [contract]
    rw [h1, map_smul, Algebra.smul_def]
  | add a c ha hc => simp only [map_add, ha, hc, add_mul]
  | ι_mul a d ha =>
    change Orientation.complement T (contract y (ι K d * a)) =
      ι K d * a * Orientation.complement T y
    have h1 : contract y (ι K d * a) = remove d (contract y a) := by
      simp [contract]
    rw [h1, complement_remove T hT, ha, mul_assoc]

/-- The right complement into `E K (Dual K V)` turns `meet b` into the outer
product of the complements. -/
theorem complement_meet (b : Basis (Fin n) K V) (x y : E K V) :
    Orientation.complement (volume b.dualBasis) (meet b x y) =
      Orientation.complement (volume b.dualBasis) x *
        Orientation.complement (volume b.dualBasis) y :=
  complement_contract _ (ι_mul_volume b.dualBasis) y _

/-- The regressive product `meet b` is associative on `E K V`. -/
theorem meet_assoc (b : Basis (Fin n) K V) (x y z : E K V) :
    meet b (meet b x y) z = meet b x (meet b y z) :=
  complement_injective b (by simp only [complement_meet, mul_assoc])

/-- The reference volume `volume b` is the right unit for `meet b`. -/
theorem meet_volume (b : Basis (Fin n) K V) (x : E K V) : meet b x (volume b) = x :=
  complement_injective b (by rw [complement_meet, complement_volume, mul_one])

/-- `ofBlades b` intertwines coordinate regressive multiplication `meetBlade`
with `Orientation.meet b`. -/
theorem ofBlades_meetBlade (b : Basis (Fin n) K V) (x : MV K n) (t : Blade n) :
    ofBlades b (meetBlade x t) = meet b (ofBlades b x) (bladeOf b t) := by
  apply complement_injective b
  have hcu : complement (meetBlade x t) = sign K t tᶜ • wedgeBlade (complement x) tᶜ :=
    (Adjugate.signedComplement K n).apply_symm_apply _
  rw [complement_ofBlades, hcu, map_smul, ofBlades_wedgeBlade, complement_meet,
    complement_ofBlades, complement_bladeOf, mul_smul_comm]

/-- `bladeEquiv b` transports coordinate regressive multiplication `meetBlade` to
`Orientation.meet b`. -/
theorem bladeEquiv_meetBlade (b : Basis (Fin n) K V) (x : MV K n) (t : Blade n) :
    bladeEquiv b (meetBlade x t) = meet b (bladeEquiv b x) (bladeEquiv b (blade t)) := by
  rw [bladeEquiv_blade]
  exact ofBlades_meetBlade b x t

/-- The regressive product of two basis blades `bladeOf b s` and `bladeOf b t`
is a signed multiple of `bladeOf b (s ∩ t)` when `s ∪ t = univ`, and `0`
otherwise. -/
theorem meet_bladeOf (b : Basis (Fin n) K V) (s t : Blade n) :
    meet b (bladeOf b s) (bladeOf b t) =
      if s ∪ t = univ then
        (sign K s sᶜ * sign K t tᶜ * sign K sᶜ tᶜ * sign K (s ∩ t) (s ∩ t)ᶜ) • bladeOf b (s ∩ t)
      else 0 := by
  apply complement_injective b
  rw [complement_meet, complement_bladeOf, complement_bladeOf, smul_mul_assoc, mul_smul_comm,
    smul_smul, bladeOf_mul]
  by_cases h : s ∪ t = univ
  · have h' : sᶜ ∩ tᶜ = ∅ := by rw [← Finset.compl_union, h, compl_univ]
    rw [if_pos h', if_pos h, map_smul, complement_bladeOf, smul_smul, smul_smul,
      mul_assoc _ (sign K (s ∩ t) (s ∩ t)ᶜ), sign_cancel, mul_one, Finset.compl_inter]
  · have h' : sᶜ ∩ tᶜ ≠ ∅ := fun e => h (by
      rw [← compl_compl (s ∪ t), Finset.compl_union, e, compl_empty])
    rw [if_neg h', if_neg h, smul_zero, map_zero]

/-- When two subsets `s` and `t` of `Fin n` cover `univ`, their cardinalities
satisfy `s.card + t.card = n + (s ∩ t).card`. -/
theorem card_inter_of_union (s t : Blade n) (h : s ∪ t = univ) :
    s.card + t.card = n + (s ∩ t).card := by
  rw [← Finset.card_union_add_card_inter, h, Finset.card_univ, Fintype.card_fin]

/-- `meet b` distributes over finite sums in its first argument. -/
theorem meet_sum_left {ι : Type} (b : Basis (Fin n) K V) (s : Finset ι) (x : ι → E K V)
    (y : E K V) : meet b (∑ i ∈ s, x i) y = ∑ i ∈ s, meet b (x i) y := by
  simp [meet]

/-- `meet b` distributes over finite sums in its second argument. -/
theorem meet_sum_right {ι : Type} (b : Basis (Fin n) K V) (s : Finset ι) (x : E K V)
    (y : ι → E K V) : meet b x (∑ i ∈ s, y i) = ∑ i ∈ s, meet b x (y i) := by
  simp [meet]

/-- `meet b` pulls scalar multiples out of its first argument. -/
theorem meet_smul_left (b : Basis (Fin n) K V) (r : K) (x y : E K V) :
    meet b (r • x) y = r • meet b x y := by
  simp [meet]

/-- `meet b` pulls scalar multiples out of its second argument. -/
theorem meet_smul_right (b : Basis (Fin n) K V) (r : K) (x y : E K V) :
    meet b x (r • y) = r • meet b x y := by
  simp [meet]

/-- The regressive product of elements of grades `j` and `k` lies in grade `g`
whenever `j + k = n + g`. -/
theorem meet_mem (b : Basis (Fin n) K V) {j k g : ℕ} (hg : j + k = n + g) {x y : E K V}
    (hx : x ∈ ⋀[K]^j V) (hy : y ∈ ⋀[K]^k V) : meet b x y ∈ ⋀[K]^g V := by
  obtain ⟨x', rfl⟩ := ofBlades_surjective b x
  obtain ⟨y', rfl⟩ := ofBlades_surjective b y
  rw [ofBlades_apply, meet_sum_left]
  refine Submodule.sum_mem _ fun s _ => ?_
  by_cases hs : s.card = j
  · rw [ofBlades_apply, meet_sum_right]
    refine Submodule.sum_mem _ fun t _ => ?_
    by_cases ht : t.card = k
    · rw [meet_smul_left, meet_smul_right, meet_bladeOf]
      split_ifs with hu
      · have hc := card_inter_of_union s t hu
        have hst : (s ∩ t).card = g := by omega
        exact Submodule.smul_mem _ _ (Submodule.smul_mem _ _
          (Submodule.smul_mem _ _ (hst ▸ bladeOf_mem b (s ∩ t))))
      · simp
    · rw [meet_smul_right, coeff_eq_zero_of_mem b y' hy ht, zero_smul]
      exact Submodule.zero_mem _
  · rw [meet_smul_left, coeff_eq_zero_of_mem b x' hx hs, zero_smul]
    exact Submodule.zero_mem _

/-- The regressive product of elements of grades `j` and `k` vanishes whenever
`j + k < n`. -/
theorem meet_eq_zero_of_lt (b : Basis (Fin n) K V) {j k : ℕ} (hjk : j + k < n) {x y : E K V}
    (hx : x ∈ ⋀[K]^j V) (hy : y ∈ ⋀[K]^k V) : meet b x y = 0 := by
  obtain ⟨x', rfl⟩ := ofBlades_surjective b x
  obtain ⟨y', rfl⟩ := ofBlades_surjective b y
  rw [ofBlades_apply, meet_sum_left]
  refine Finset.sum_eq_zero fun s _ => ?_
  by_cases hs : s.card = j
  · rw [ofBlades_apply, meet_sum_right]
    refine Finset.sum_eq_zero fun t _ => ?_
    by_cases ht : t.card = k
    · rw [meet_smul_left, meet_smul_right, meet_bladeOf, if_neg, smul_zero, smul_zero]
      intro hu
      have hc := card_inter_of_union s t hu
      omega
    · rw [meet_smul_right, coeff_eq_zero_of_mem b y' hy ht, zero_smul]
  · rw [meet_smul_left, coeff_eq_zero_of_mem b x' hx hs, zero_smul]

/-! ### The scalar pairing -/

/-- The scalar part of `ofBlades v x` equals the empty-blade coordinate `x ∅`. -/
theorem algebraMapInv_ofBlades (v : Fin n → V) (x : MV K n) :
    algebraMapInv (ofBlades v x) = x ∅ := by
  rw [ofBlades_apply, map_sum]
  simp [algebraMapInv_bladeOf]

/-- The scalar coordinate of `meetBlade x s` equals `Adjugate.pairing K n x (blade s)`. -/
theorem meetBlade_empty (x : MV K n) (s : Blade n) :
    meetBlade x s ∅ = Adjugate.pairing K n x (blade s) := by
  rw [Adjugate.right_blade]
  have h := volume_coefficient (complement x) s
  unfold wedgeComplement at h
  simp only [meetBlade, undoComplement, compl_empty]
  rw [h]
  simp [complement, sign]

/-- The coordinate pairing `Adjugate.pairing K n x y` equals the scalar part of
`meet b (ofBlades b x) (ofBlades b y)`. -/
theorem pairing_eq_meet (b : Basis (Fin n) K V) (x y : MV K n) :
    Adjugate.pairing K n x y = algebraMapInv (meet b (ofBlades b x) (ofBlades b y)) := by
  have hφ : Adjugate.pairing K n x =
      (algebraMapInv (R := K) (M := V)).toLinearMap ∘ₗ
        (contract.flip (Orientation.complement (volume b.dualBasis) (ofBlades b x))) ∘ₗ
          ofBlades b := by
    refine ext_blade fun s => ?_
    have h := algebraMapInv_ofBlades (K := K) b (meetBlade x s)
    rw [ofBlades_meetBlade] at h
    rw [← meetBlade_empty, ← h, ← ofBlades_blade (K := K) b s]
    rfl
  rw [hφ]
  rfl

/-! ### The volume pairing on the exterior algebra -/

/-- Metric-free volume pairing `E K V ≃ₗ[K] Dual K (E K V)` obtained by
transporting `Adjugate.pairing K n` across `bladeEquiv b`. -/
def pairingE (b : Basis (Fin n) K V) : E K V ≃ₗ[K] Dual K (E K V) :=
  (bladeEquiv b).symm.trans ((Adjugate.pairing K n).trans (bladeEquiv b).symm.dualMap)

/-- Evaluating `pairingE b x y` returns the scalar part of `meet b x y`. -/
theorem pairingE_apply (b : Basis (Fin n) K V) (x y : E K V) :
    pairingE b x y = algebraMapInv (meet b x y) := by
  have h := pairing_eq_meet b ((bladeEquiv b).symm x) ((bladeEquiv b).symm y)
  rw [← bladeEquiv_apply, ← bladeEquiv_apply, LinearEquiv.apply_symm_apply,
    LinearEquiv.apply_symm_apply] at h
  exact h

/-- `Adjugate.pairing K n x y` equals the unit-volume coefficient of the outer
product `bladeEquiv b x * bladeEquiv b y`. -/
theorem pairing_eq_coeff (b : Basis (Fin n) K V) (x y : MV K n) :
    Adjugate.pairing K n x y = (bladeEquiv b).symm (bladeEquiv b x * bladeEquiv b y) univ := by
  have h : Adjugate.pairing K n x =
      (LinearMap.proj univ : MV K n →ₗ[K] K) ∘ₗ (bladeEquiv b).symm.toLinearMap ∘ₗ
        LinearMap.mulLeft K (bladeEquiv b x) ∘ₗ (bladeEquiv b).toLinearMap := by
    refine ext_blade fun s => ?_
    rw [Adjugate.wedge_reading]
    simp only [LinearMap.comp_apply, LinearEquiv.coe_coe, LinearMap.mulLeft_apply,
      LinearMap.proj_apply, ← bladeEquiv_wedgeBlade, LinearEquiv.symm_apply_apply]
  rw [h]
  rfl

/-- `pairingE b x y` equals the unit-volume coefficient of the outer product
`x * y` in basis `b`. -/
theorem pairingE_eq_coeff (b : Basis (Fin n) K V) (x y : E K V) :
    pairingE b x y = (bladeEquiv b).symm (x * y) univ := by
  have h := pairing_eq_coeff b ((bladeEquiv b).symm x) ((bladeEquiv b).symm y)
  rw [LinearEquiv.apply_symm_apply, LinearEquiv.apply_symm_apply] at h
  exact h

/-- info: 'Extensors.Models.bladeOf_eq_ιMulti' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms bladeOf_eq_ιMulti

/-- info: 'Extensors.Models.bladeOf_mul' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms bladeOf_mul

/-- info: 'Extensors.Models.bladeEquiv' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms bladeEquiv

/-- info: 'Extensors.Models.bladeEquiv_wedgeBlade' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms bladeEquiv_wedgeBlade

/-- info: 'Extensors.Models.coeff_eq_zero_of_mem' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms coeff_eq_zero_of_mem

/-- info: 'Extensors.Models.complement_meet' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms complement_meet

/-- info: 'Extensors.Models.meet_assoc' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms meet_assoc

/-- info: 'Extensors.Models.meet_volume' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms meet_volume

/-- info: 'Extensors.Models.bladeEquiv_meetBlade' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms bladeEquiv_meetBlade

/-- info: 'Extensors.Models.meet_bladeOf' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms meet_bladeOf

/-- info: 'Extensors.Models.meet_mem' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms meet_mem

/-- info: 'Extensors.Models.meet_eq_zero_of_lt' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms meet_eq_zero_of_lt

/-- info: 'Extensors.Models.pairing_eq_meet' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms pairing_eq_meet

/-- info: 'Extensors.Models.pairingE_apply' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms pairingE_apply

/-- info: 'Extensors.Models.pairingE_eq_coeff' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms pairingE_eq_coeff

end
end Extensors.Models
