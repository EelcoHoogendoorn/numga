import Models
import Mathlib.LinearAlgebra.Matrix.Determinant.Basic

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

theorem prod_mul_ι (l : List W) (w : W) :
    (l.map (ι K)).prod * ι K w = (-1 : K) ^ l.length • (ι K w * (l.map (ι K)).prod) := by
  induction l with
  | nil => simp
  | cons u l ih =>
    have hswap : ι K u * ι K w = -(ι K w * ι K u) :=
      eq_neg_of_add_eq_zero_left (ι_add_mul_swap u w)
    rw [List.map_cons, List.prod_cons, mul_assoc, ih, mul_smul_comm, ← mul_assoc, hswap, neg_mul,
      mul_assoc, List.length_cons, pow_succ, mul_neg_one, neg_smul, smul_neg]

theorem involute_prod (l : List W) :
    involute ((l.map (ι K)).prod) = (-1 : K) ^ l.length • (l.map (ι K)).prod := by
  induction l with
  | nil => simp
  | cons u l ih =>
    rw [List.map_cons, List.prod_cons, map_mul, ih, CliffordAlgebra.involute_ι, List.length_cons,
      pow_succ, neg_mul, mul_smul_comm, mul_neg_one, neg_smul]

theorem ιMulti_eq_prod {k : ℕ} (w : Fin k → W) :
    ιMulti K k w = ((List.ofFn w).map (ι K)).prod := by
  rw [ιMulti_apply, List.map_ofFn]
  rfl

theorem ιMulti_mul_ι {k : ℕ} (w : Fin k → W) (u : W) :
    ιMulti K k w * ι K u = (-1 : K) ^ k • (ι K u * ιMulti K k w) := by
  rw [ιMulti_eq_prod, prod_mul_ι, List.length_ofFn]

theorem involute_ιMulti {k : ℕ} (w : Fin k → W) :
    involute (ιMulti K k w) = (-1 : K) ^ k • ιMulti K k w := by
  rw [ιMulti_eq_prod, involute_prod, List.length_ofFn]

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

end Signs

/-! ### The complement of a product with a vector -/

theorem complement_one (a : E K (Dual K V)) : Orientation.complement a (1 : E K V) = a := by
  simp [Orientation.complement]

theorem complement_ι (a : E K (Dual K V)) (v : V) :
    Orientation.complement a (ι K v) = cut v a := by
  simp [Orientation.complement]

theorem complement_ι_mul (a : E K (Dual K V)) (v : V) (x : E K V) :
    Orientation.complement a (ι K v * x) = Orientation.complement (cut v a) x := by
  simp [Orientation.complement]

theorem complement_algebraMap (a : E K (Dual K V)) (r : K) :
    Orientation.complement a (algebraMap K (E K V) r) = r • a := by
  simp [Orientation.complement]

theorem complement_neg (a : E K (Dual K V)) (x : E K V) :
    Orientation.complement (-a) x = -Orientation.complement a x := by
  rw [map_neg, LinearMap.neg_apply]

theorem cut_mul_ι (v : V) (a : E K (Dual K V)) (d : Dual K V) :
    cut v (a * ι K d) = cut v a * ι K d + d v • involute a :=
  contractLeft_mul_ι (Dual.eval K V v) a d

theorem involute_cut (v : V) (a : E K (Dual K V)) : involute (cut v a) = -cut v (involute a) :=
  involute_contractLeft (Dual.eval K V v) a

theorem complement_cut_mul_ι (v : V) (a : E K (Dual K V)) (d : Dual K V) (x : E K V) :
    Orientation.complement (cut v a * ι K d) x =
      Orientation.complement (cut v (a * ι K d)) x -
        d v • Orientation.complement (involute a) x := by
  rw [cut_mul_ι, map_add, LinearMap.add_apply, map_smul, LinearMap.smul_apply,
    add_sub_cancel_right]

theorem complement_involute_cut (v : V) (a : E K (Dual K V)) (x : E K V) :
    Orientation.complement (involute (cut v a)) x =
      -Orientation.complement (cut v (involute a)) x := by
  rw [involute_cut, complement_neg]

theorem ιMulti_succAbove_succ {k : ℕ} (h : Fin (k + 1 + 1) → V) (i : Fin (k + 1)) :
    ιMulti K (k + 1) (fun j => h (i.succ.succAbove j)) =
      ι K (h 0) * ιMulti K k (fun j => h (i.succAbove j).succ) := by
  rw [ιMulti_succ_apply]
  simp only [Matrix.vecTail, Function.comp_def, Fin.succ_succAbove_zero, Fin.succ_succAbove_succ]

theorem sum_succ_complement {k : ℕ} (c : E K (Dual K V)) (h : Fin (k + 1 + 1) → V)
    (d : Dual K V) :
    ∑ i : Fin (k + 1), ((-1 : K) ^ (i.succ : ℕ) * d (h i.succ)) •
        Orientation.complement c (ιMulti K (k + 1) fun j => h (i.succ.succAbove j)) =
      -∑ i : Fin (k + 1), ((-1 : K) ^ (i : ℕ) * d (h i.succ)) •
        Orientation.complement (cut (h 0) c) (ιMulti K k fun j => h (i.succAbove j).succ) := by
  rw [← Finset.sum_neg_distrib]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [ιMulti_succAbove_succ, complement_ι_mul, Fin.val_succ, pow_succ, mul_neg_one, neg_mul,
    neg_smul]

theorem sum_split_complement {k : ℕ} (c : E K (Dual K V)) (h : Fin (k + 1 + 1) → V)
    (d : Dual K V) :
    ∑ i : Fin (k + 1 + 1), ((-1 : K) ^ (i : ℕ) * d (h i)) •
        Orientation.complement c (ιMulti K (k + 1) fun j => h (i.succAbove j)) =
      d (h 0) • Orientation.complement c (ιMulti K (k + 1) fun j => h j.succ) -
        ∑ i : Fin (k + 1), ((-1 : K) ^ (i : ℕ) * d (h i.succ)) •
          Orientation.complement (cut (h 0) c) (ιMulti K k fun j => h (i.succAbove j).succ) := by
  rw [Fin.sum_univ_succ, sum_succ_complement, sub_eq_add_neg]
  simp only [Fin.val_zero, pow_zero, one_mul, Fin.zero_succAbove]

theorem complement_mul_ι_succ {k : ℕ} (a : E K (Dual K V)) (h : Fin (k + 1 + 1) → V)
    (d : Dual K V)
    (ih : Orientation.complement (cut (h 0) a) (ιMulti K (k + 1) fun j => h j.succ) * ι K d =
      Orientation.complement (cut (h 0) a * ι K d) (ιMulti K (k + 1) fun j => h j.succ) -
        ∑ i : Fin (k + 1), ((-1 : K) ^ (i : ℕ) * d (h i.succ)) •
          Orientation.complement (involute (cut (h 0) a))
            (ιMulti K k fun j => h (i.succAbove j).succ)) :
    Orientation.complement a (ιMulti K (k + 1 + 1) h) * ι K d =
      Orientation.complement (a * ι K d) (ιMulti K (k + 1 + 1) h) -
        ∑ i : Fin (k + 1 + 1), ((-1 : K) ^ (i : ℕ) * d (h i)) •
          Orientation.complement (involute a) (ιMulti K (k + 1) fun j => h (i.succAbove j)) := by
  have e0 : ιMulti K (k + 1 + 1) h = ι K (h 0) * ιMulti K (k + 1) (fun j => h j.succ) :=
    ιMulti_succ_apply h
  rw [e0, complement_ι_mul, complement_ι_mul, ih, complement_cut_mul_ι, sum_split_complement]
  simp only [complement_involute_cut, smul_neg, Finset.sum_neg_distrib]
  rw [sub_neg_eq_add, sub_sub_eq_add_sub, sub_add_eq_add_sub]

theorem complement_mul_ι {k : ℕ} (a : E K (Dual K V)) (h : Fin (k + 1) → V) (d : Dual K V) :
    Orientation.complement a (ιMulti K (k + 1) h) * ι K d =
      Orientation.complement (a * ι K d) (ιMulti K (k + 1) h) -
        ∑ i : Fin (k + 1), ((-1 : K) ^ (i : ℕ) * d (h i)) •
          Orientation.complement (involute a) (ιMulti K k fun j => h (i.succAbove j)) := by
  induction k generalizing a with
  | zero =>
    simp only [ιMulti_succ_apply, ιMulti_zero_apply, mul_one, complement_ι, complement_one,
      Fin.sum_univ_succ, Finset.univ_eq_empty, Finset.sum_empty, add_zero, Fin.val_zero, pow_zero,
      one_mul, cut_mul_ι]
    abel
  | succ k ih => exact complement_mul_ι_succ a h d (ih (a := cut (h 0) a) (h := fun j => h j.succ))

theorem volume_mul_ι (b : Basis (Fin n) K V) (v : V) : volume b * ι K v = 0 := by
  rw [volume, ιMulti_mul_ι]
  change _ • (ι K v * volume b) = 0
  rw [ι_mul_volume, smul_zero]

theorem involute_volume (b : Basis (Fin n) K V) :
    involute (volume b) = (-1 : K) ^ n • volume b :=
  involute_ιMulti b

theorem complement_wedge_mul_ι (b : Basis (Fin n) K V) {k : ℕ} (h : Fin (k + 1) → V)
    (d : Dual K V) :
    Orientation.complement (volume b.dualBasis) (ιMulti K (k + 1) h) * ι K d =
      ∑ i : Fin (k + 1), ((-1 : K) ^ (i : ℕ) * ((-1) ^ (n + 1) * d (h i))) •
        Orientation.complement (volume b.dualBasis) (ιMulti K k fun j => h (i.succAbove j)) := by
  rw [complement_mul_ι, volume_mul_ι, map_zero, LinearMap.zero_apply, zero_sub,
    involute_volume, ← Finset.sum_neg_distrib]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [map_smul, LinearMap.smul_apply, smul_smul, ← neg_smul]
  congr 1
  ring

/-! ### Points, joins and readings -/

def point (b : Basis (Fin n) K V) (d : Dual K V) : E K V := remove d (volume b)

theorem complement_point (b : Basis (Fin n) K V) (d : Dual K V) :
    Orientation.complement (volume b.dualBasis) (point b d) = ι K d := by
  rw [point, complement_remove _ (ι_mul_volume b.dualBasis), complement_volume, mul_one]

theorem point_meet (b : Basis (Fin n) K V) (d : Dual K V) (x : E K V) :
    meet b (point b d) x = remove d x := by
  rw [meet, complement_point]
  simp [contract]

def joinList (b : Basis (Fin n) K V) (l : List (E K V)) : E K V := l.foldr (meet b) (volume b)

def join (b : Basis (Fin n) K V) {k : ℕ} (p : Fin k → E K V) : E K V := joinList b (List.ofFn p)

theorem complement_joinList (b : Basis (Fin n) K V) (l : List (E K V)) :
    Orientation.complement (volume b.dualBasis) (joinList b l) =
      (l.map (Orientation.complement (volume b.dualBasis))).prod := by
  induction l with
  | nil => simpa [joinList] using complement_volume b
  | cons x l ih =>
    rw [joinList, List.foldr_cons, ← joinList, complement_meet, ih, List.map_cons, List.prod_cons]

theorem join_zero (b : Basis (Fin n) K V) (p : Fin 0 → E K V) : join b p = volume b := by
  simp [join, joinList]

theorem join_succ (b : Basis (Fin n) K V) {k : ℕ} (p : Fin (k + 1) → E K V) :
    join b p = meet b (p 0) (join b fun j => p j.succ) := by
  simp [join, joinList, List.ofFn_succ]

def reading (b : Basis (Fin n) K V) (v : V) (p : E K V) : K := algebraMapInv (meet b (ι K v) p)

theorem meet_ι_point (b : Basis (Fin n) K V) (v : V) (d : Dual K V) :
    meet b (ι K v) (point b d) = algebraMap K (E K V) ((-1) ^ (n + 1) * d v) := by
  apply complement_injective b
  have h := complement_wedge_mul_ι b (k := 0) (fun _ => v) d
  simp only [ιMulti_succ_apply, ιMulti_zero_apply, mul_one, Fin.sum_univ_succ,
    Finset.univ_eq_empty, Finset.sum_empty, add_zero, Fin.val_zero, pow_zero, one_mul,
    complement_one] at h
  rw [complement_meet, complement_point, complement_algebraMap]
  exact h

theorem reading_point (b : Basis (Fin n) K V) (v : V) (d : Dual K V) :
    reading b v (point b d) = (-1) ^ (n + 1) * d v := by
  rw [reading, meet_ι_point]
  exact algebraMap_leftInverse V _

/-! ### Partial pairing and the determinant -/

theorem meet_wedge_point (b : Basis (Fin n) K V) {k : ℕ} (h : Fin (k + 1) → V) (d : Dual K V) :
    meet b (ιMulti K (k + 1) h) (point b d) =
      ∑ i : Fin (k + 1), ((-1 : K) ^ (i : ℕ) * reading b (h i) (point b d)) •
        ιMulti K k fun j => h (i.succAbove j) := by
  apply complement_injective b
  rw [complement_meet, complement_point, complement_wedge_mul_ι, map_sum]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [map_smul, reading_point]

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

theorem wedge_reading_other (b : Basis (Fin n) K V) {m k : ℕ} (g : Fin m → V)
    (c : Fin m → Dual K V)
    (hgc : ∀ i j, reading b (g i) (point b (c j)) = if i = j then 1 else 0)
    (σ τ : Fin k → Fin m) (i : Fin k) (hi : ∀ j, σ i ≠ τ j) :
    meet b (ιMulti K k fun i => g (σ i)) (join b fun j => point b (c (τ j))) = 0 := by
  rw [pairing_det, Matrix.det_eq_zero_of_row_eq_zero i (fun j => by simp [hgc, hi j]), map_zero]

def joinOver (b : Basis (Fin n) K V) {m : ℕ} (c : Fin m → Dual K V) (s : Finset (Fin m)) :
    E K V :=
  joinList b ((s.sort (· ≤ ·)).map fun j => point b (c j))

theorem complement_joinOver (b : Basis (Fin n) K V) {m : ℕ} (c : Fin m → Dual K V)
    (s : Finset (Fin m)) :
    Orientation.complement (volume b.dualBasis) (joinOver b c s) = bladeOf c s := by
  rw [joinOver, complement_joinList, List.map_map, bladeOf]
  congr 1
  exact List.map_congr_left fun j _ => complement_point b (c j)

theorem facet_other (b : Basis (Fin n) K V) {m : ℕ} (c : Fin m → Dual K V)
    (s t : Finset (Fin m)) (hcard : t.card = s.card) (hne : t ≠ s) :
    meet b (joinOver b c sᶜ) (joinOver b c t) = 0 := by
  apply complement_injective b
  rw [complement_meet, complement_joinOver, complement_joinOver, bladeOf_mul, map_zero, if_neg]
  intro h
  have hsub : t ⊆ s := disjoint_compl_left_iff.mp (Finset.disjoint_iff_inter_eq_empty.mpr h)
  exact hne (Finset.eq_of_subset_of_card_le hsub hcard.ge)

theorem facet_self (b : Basis (Fin n) K V) (c : Fin n → Dual K V) (s : Finset (Fin n)) :
    meet b (joinOver b c sᶜ) (joinOver b c s) =
      algebraMap K (E K V) (sign K sᶜ s * b.dualBasis.det c) := by
  have h1 : sᶜ ∩ s = ∅ := by rw [Finset.inter_comm, Finset.inter_compl]
  have h2 : sᶜ ∪ s = univ := by rw [Finset.union_comm, Finset.union_compl]
  apply complement_injective b
  rw [complement_meet, complement_joinOver, complement_joinOver, bladeOf_mul, if_pos h1, h2,
    bladeOf_univ, ιMulti_eq_det_smul b.dualBasis, complement_algebraMap, smul_smul]

theorem facet_normalized (b : Basis (Fin n) K V) (c : Fin n → Dual K V)
    (hc : b.dualBasis.det c ≠ 0) (s t : Finset (Fin n)) (hcard : t.card = s.card) :
    meet b ((sign K sᶜ s * b.dualBasis.det c)⁻¹ • joinOver b c sᶜ) (joinOver b c t) =
      if t = s then 1 else 0 := by
  rw [meet_smul_left]
  split_ifs with hts
  · rw [hts, facet_self, Algebra.smul_def, ← map_mul,
      inv_mul_cancel₀ (mul_ne_zero (sign_ne_zero _ _) hc), map_one]
  · rw [facet_other b c s t hcard hts, smul_zero]

/-- info: 'Extensors.DeterminantPairing.complement_mul_ι' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms complement_mul_ι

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

/-- info: 'Extensors.DeterminantPairing.facet_normalized' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms facet_normalized

end
end Extensors.DeterminantPairing
