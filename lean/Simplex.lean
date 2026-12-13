import Mathlib.LinearAlgebra.Dual.Basis
import Mathlib.LinearAlgebra.StdBasis
import Mathlib.Tactic.Ring
import Mathlib.Tactic.LinearCombination

/-!
# The metric of a simplex

The six squared edge lengths of a tetrahedron determine how its metric
pairs any two displacements. In any dimension, the squared edge lengths
of a simplex are independent coordinates for a symmetric bilinear form
on its span.

Each corner has an affine coordinate that equals one there and zero at
all other corners. Along a directed edge, one coordinate falls by one
and another rises by one. The others stay constant. The negative product
of the changes in two chosen coordinates therefore gives one on the edge
between those corners and zero on every other edge.

Symmetrizing the product of the two coordinate gradients gives a bilinear
form for that edge. Weighting each such form by the corresponding squared
edge length and summing recovers the entire metric. The correspondence
holds over any field of characteristic zero. Over the reals it includes
indefinite and degenerate forms.
-/

namespace Extensors.Simplex

open Module Finset
set_option autoImplicit false
noncomputable section

variable {K V ι : Type} [Field K] [AddCommGroup V] [Module K V]
  [Fintype ι] [DecidableEq ι]

abbrev Vertex (ι : Type) := Option ι
abbrev Bilinear (K V : Type) [Field K] [AddCommGroup V] [Module K V] :=
  V →ₗ[K] V →ₗ[K] K

def symmetric (K V : Type) [Field K] [AddCommGroup V] [Module K V] :
    Submodule K (Bilinear K V) where
  carrier := {g | ∀ x y, g x y = g y x}
  zero_mem' := fun _ _ => rfl
  add_mem' := by
    intro g h hg hh x y
    simp only [LinearMap.add_apply, hg x y, hh x y]
  smul_mem' := by
    intro r g hg x y
    simp only [LinearMap.smul_apply, hg x y]

def edges (K ι : Type) [Field K] : Submodule K (Vertex ι → Vertex ι → K) where
  carrier := {d | (∀ i j, d i j = d j i) ∧ ∀ i, d i i = 0}
  zero_mem' := ⟨fun _ _ => rfl, fun _ => rfl⟩
  add_mem' := by
    rintro a b ⟨ha,h⟩ ⟨hb,k⟩
    exact ⟨fun i j => by simp only [Pi.add_apply, ha i j, hb i j],
      fun i => by simp [h, k]⟩
  smul_mem' := by
    rintro r a ⟨ha,h⟩
    exact ⟨fun i j => by simp only [Pi.smul_apply, ha i j], fun i => by simp [h]⟩

variable (b : Basis ι K V)

def corner : Vertex ι → V
  | none => 0
  | some i => b i

def edge (i j : Vertex ι) := corner b j - corner b i

def gradient : Vertex ι → Dual K V
  | none => -∑ i, b.coord i
  | some i => b.coord i

theorem difference (i j k : Vertex ι) :
    gradient b k (edge b i j) =
    (if k = j then 1 else 0) - (if k = i then 1 else 0) := by
  cases i <;> cases j <;> cases k <;>
    simp [gradient, edge, corner, LinearMap.sum_apply, Basis.coord_apply,
      Basis.repr_self, Finsupp.single_apply, eq_comm]

def measure : symmetric K V →ₗ[K] edges K ι where
  toFun g := ⟨fun i j => g.val (edge b i j) (edge b i j), by
    constructor
    · intro i j
      dsimp only
      rw [show edge b j i = -edge b i j by simp [edge]]
      simp
    · intro i
      simp [edge]⟩
  map_add' _ _ := rfl
  map_smul' _ _ := rfl

omit [Fintype ι] [DecidableEq ι] in
theorem measure_apply (g : symmetric K V) (i j : Vertex ι) :
    (measure b g).val i j = g.val (edge b i j) (edge b i j) := rfl

def rebuild (d : edges K ι) : Bilinear K V :=
  (-(2 : K)⁻¹) • ∑ i, ∑ j, d.val i j • (gradient b i).smulRight (gradient b j)

omit [DecidableEq ι] in
theorem rebuild_apply (d : edges K ι) (x y : V) :
    rebuild b d x y =
      -(2 : K)⁻¹ * ∑ i, ∑ j, d.val i j * (gradient b i x * gradient b j y) := by
  simp only [rebuild, LinearMap.sum_apply, LinearMap.smulRight_apply,
    LinearMap.smul_apply, smul_eq_mul]

omit [DecidableEq ι] in
theorem rebuild_symmetric (d : edges K ι) (x y : V) :
    rebuild b d x y = rebuild b d y x := by
  rw [rebuild_apply, rebuild_apply, sum_comm]
  refine congrArg _ (sum_congr rfl fun i _ => sum_congr rfl fun j _ => ?_)
  rw [d.property.1 j i, mul_comm (gradient b j x)]

variable [CharZero K]

theorem rebuild_edge (d : edges K ι) (i j : Vertex ι) :
    rebuild b d (edge b i j) (edge b i j) = d.val i j := by
  rw [rebuild_apply]
  simp only [difference, mul_sub, sub_mul, mul_ite, ite_mul, mul_one, one_mul, mul_zero,
    zero_mul, sum_sub_distrib, sum_ite_eq', mem_univ, if_true]
  simp only [d.property.2, d.property.1 j i]
  ring

omit [Fintype ι] [DecidableEq ι] in
theorem determined (g h : symmetric K V) (eq : measure b g = measure b h) : g = h := by
  have same (i j : Vertex ι) := congrArg (fun d : edges K ι => d.val i j) eq
  have diag (i : ι) : g.val (b i) (b i) = h.val (b i) (b i) := by
    simpa [measure_apply, edge, corner] using same none (some i)
  apply Subtype.ext
  refine b.ext fun i => b.ext fun j => ?_
  have cross := same (some i) (some j)
  simp only [measure_apply, edge, corner, map_sub, LinearMap.sub_apply, diag,
    g.property (b j) (b i), h.property (b j) (b i)] at cross
  apply mul_left_cancel₀ (two_ne_zero (α := K))
  linear_combination -cross

def reconstruct (d : edges K ι) : symmetric K V :=
  ⟨rebuild b d, rebuild_symmetric b d⟩

theorem measure_reconstruct (d : edges K ι) : measure b (reconstruct b d) = d :=
  Subtype.ext (funext fun i => funext fun j => rebuild_edge b d i j)

theorem reconstruct_measure (g : symmetric K V) : reconstruct b (measure b g) = g :=
  determined b _ _ (measure_reconstruct b _)

def edgeEquiv : symmetric K V ≃ₗ[K] edges K ι :=
  { measure b with
    invFun := reconstruct b
    left_inv := reconstruct_measure b
    right_inv := measure_reconstruct b }

#print axioms difference
#print axioms rebuild_edge
#print axioms reconstruct_measure
#print axioms edgeEquiv

end
end Extensors.Simplex
