import Mathlib.LinearAlgebra.Dual.Basis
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

Symmetrizing the negative product of the two coordinate gradients gives a
bilinear form for that edge. Weighting each such form by the corresponding
squared edge length and summing recovers the entire metric. The correspondence
holds over any field of characteristic zero. Over the reals it includes
indefinite and degenerate forms.

## Main definitions

* `Extensors.Simplex.symmetric`: the space of symmetric bilinear forms on `V`.
* `Extensors.Simplex.edges`: symmetric zero-diagonal tables `d` of squared
  edge lengths on the `n + 1` corners `Vertex ι := Option ι` (with `n = |ι|`).
* `Extensors.Simplex.corner`, `Extensors.Simplex.edge`, `Extensors.Simplex.gradient`:
  simplex corners, directed edge displacements, and affine simplex gradients.
* `Extensors.Simplex.measure`, `Extensors.Simplex.reconstruct`,
  `Extensors.Simplex.edgeEquiv`: the linear map `measure` extracting squared
  edge lengths of a metric, the inverse function `reconstruct` rebuilding the
  metric from edge lengths, and the linear equivalence `edgeEquiv` pairing them.

## Main results

* `Extensors.Simplex.difference`: evaluating corner gradient `k` on directed
  edge `i → j` gives `+1` when `k = j ≠ i`, `-1` when `k = i ≠ j`, and `0`
  otherwise (including when `i = j`).
* `Extensors.Simplex.rebuild_edge`: the rebuilt bilinear form matches every
  prescribed squared edge length `d i j`.
* `Extensors.Simplex.determined`: two symmetric forms with identical squared
  edge lengths are equal.
* `Extensors.Simplex.edgeEquiv`: linear isomorphism between symmetric bilinear
  forms on `V` and arbitrary squared edge-length tables on the simplex.

## Implementation notes

* `Vertex ι := Option ι` models the `n + 1` corners of an `n`-simplex with
  `none` placed at the origin `0` and `some i` at basis vector `b i`.
* No positivity assumption is made on the form, so the isomorphism applies
  equally to Euclidean, Lorentzian, and degenerate metrics.
* `(2 : K)⁻¹` already appears in `rebuild`; `[CharZero K]` is introduced in
  the final section because `2 ≠ 0` is needed to cancel factors of `2` in
  `rebuild_edge` and `determined`.
-/

namespace Extensors.Simplex

open Module Finset
set_option autoImplicit false
noncomputable section

variable {K V ι : Type} [Field K] [AddCommGroup V] [Module K V]
  [Fintype ι] [DecidableEq ι]

/-! ### Symmetric bilinear forms and squared edge-length tables -/

/-- The `n + 1` vertices of a simplex with `n = |ι|` basis directions:
`none` is the reference corner at `0`, and `some i` is the `i`-th corner. -/
abbrev Vertex (ι : Type) := Option ι

/-- Space of bilinear forms on `V` over `K`. -/
abbrev Bilinear (K V : Type) [Field K] [AddCommGroup V] [Module K V] :=
  V →ₗ[K] V →ₗ[K] K

/-- Submodule of symmetric bilinear forms `g` on `V` (`g x y = g y x`),
including indefinite and degenerate forms. -/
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

/-- Submodule of symmetric, zero-diagonal tables assigning a squared length
`d i j` to every pair of simplex corners `(i, j)`. -/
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

/-! ### Simplex corners, edges, and affine gradients -/

variable (b : Basis ι K V)

/-- Position of each simplex corner relative to the origin corner `none`. -/
def corner : Vertex ι → V
  | none => 0
  | some i => b i

/-- Directed displacement vector from corner `i` to corner `j`. -/
def edge (i j : Vertex ι) : V := corner b j - corner b i

/-- Linear differential of the `k`-th affine corner coordinate: on any
directed edge `i → j`, it gives `+1` when arriving at `k` (`k = j ≠ i`), `-1`
when leaving `k` (`k = i ≠ j`), and `0` on displacements within the facet
opposite `k`. -/
def gradient : Vertex ι → Dual K V
  | none => -∑ i, b.coord i
  | some i => b.coord i

/-- Evaluating corner gradient `k` along directed edge `i → j` gives
`(if k = j then 1 else 0) - (if k = i then 1 else 0)`, so both indicators
cancel when `i = j`. -/
theorem difference (i j k : Vertex ι) :
    gradient b k (edge b i j) =
    (if k = j then 1 else 0) - (if k = i then 1 else 0) := by
  cases i <;> cases j <;> cases k <;>
    simp [gradient, edge, corner, LinearMap.sum_apply, Basis.coord_apply,
      Basis.repr_self, Finsupp.single_apply, eq_comm]

/-! ### Measuring and rebuilding a metric from squared edge lengths -/

/-- Linear map recording the squared length `g (edge b i j) (edge b i j)` of
every simplex edge for a symmetric bilinear form `g`. -/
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
/-- Unfolding lemma for `measure b g` at corners `(i, j)`. -/
theorem measure_apply (g : symmetric K V) (i j : Vertex ι) :
    (measure b g).val i j = g.val (edge b i j) (edge b i j) := rfl

/-- Bilinear form rebuilt from a table `d` of squared edge lengths by summing
`-(1 / 2) * d i j * (gradient b i ⊗ gradient b j)` over all ordered corner pairs. -/
def rebuild (d : edges K ι) : Bilinear K V :=
  (-(2 : K)⁻¹) • ∑ i, ∑ j, d.val i j • (gradient b i).smulRight (gradient b j)

omit [DecidableEq ι] in
/-- Explicit evaluation formula for `rebuild b d` on displacements `x` and `y`. -/
theorem rebuild_apply (d : edges K ι) (x y : V) :
    rebuild b d x y =
      -(2 : K)⁻¹ * ∑ i, ∑ j, d.val i j * (gradient b i x * gradient b j y) := by
  simp only [rebuild, LinearMap.sum_apply, LinearMap.smulRight_apply,
    LinearMap.smul_apply, smul_eq_mul]

omit [DecidableEq ι] in
/-- Symmetry of `rebuild b d`, inherited from the symmetry of `d`. -/
theorem rebuild_symmetric (d : edges K ι) (x y : V) :
    rebuild b d x y = rebuild b d y x := by
  rw [rebuild_apply, rebuild_apply, sum_comm]
  refine congrArg _ (sum_congr rfl fun i _ => sum_congr rfl fun j _ => ?_)
  rw [d.property.1 j i, mul_comm (gradient b j x)]

section CharacteristicZero

-- `[CharZero K]` supplies `2 ≠ 0`, needed to cancel factors of `2` in
-- `rebuild_edge` and in the polarization step of `determined`.
variable [CharZero K]

/-- On every edge `i → j`, the rebuilt form reproduces the prescribed squared
length `d.val i j` exactly. -/
theorem rebuild_edge (d : edges K ι) (i j : Vertex ι) :
    rebuild b d (edge b i j) (edge b i j) = d.val i j := by
  rw [rebuild_apply]
  -- By `difference`, only the four pairs from `{i, j} × {i, j}` survive the double sum,
  -- and the diagonal terms vanish because `d i i = d j j = 0`.
  simp only [difference, mul_sub, sub_mul, mul_ite, ite_mul, mul_one, one_mul, mul_zero,
    zero_mul, sum_sub_distrib, sum_ite_eq', mem_univ, if_true]
  simp only [d.property.2, d.property.1 j i]
  ring

omit [Fintype ι] [DecidableEq ι] in
/-- A symmetric bilinear form on `V` is uniquely determined by its squared
lengths on the simplex edges. -/
theorem determined (g h : symmetric K V) (eq : measure b g = measure b h) : g = h := by
  have same (i j : Vertex ι) := congrArg (fun d : edges K ι => d.val i j) eq
  -- Edges from `none` to `some i` fix the diagonal entries `g (b i) (b i)`.
  have diag (i : ι) : g.val (b i) (b i) = h.val (b i) (b i) := by
    simpa [measure_apply, edge, corner] using same none (some i)
  apply Subtype.ext
  refine b.ext fun i => b.ext fun j => ?_
  -- Edges between `some i` and `some j` then fix `2 g (b i) (b j)` by polarization.
  have cross := same (some i) (some j)
  simp only [measure_apply, edge, corner, map_sub, LinearMap.sub_apply, diag,
    g.property (b j) (b i), h.property (b j) (b i)] at cross
  apply mul_left_cancel₀ (show (2 : K) ≠ 0 by norm_num)
  linear_combination -cross

/-- Package `rebuild b d` as an element of `symmetric K V`. -/
def reconstruct (d : edges K ι) : symmetric K V :=
  ⟨rebuild b d, rebuild_symmetric b d⟩

/-- Measuring the squared edge lengths of `reconstruct b d` recovers `d`. -/
theorem measure_reconstruct (d : edges K ι) : measure b (reconstruct b d) = d :=
  Subtype.ext (funext fun i => funext fun j => rebuild_edge b d i j)

/-- Reconstructing a symmetric bilinear form from its measured edge lengths recovers `g`. -/
theorem reconstruct_measure (g : symmetric K V) : reconstruct b (measure b g) = g :=
  determined b _ _ (measure_reconstruct b _)

/-- Linear isomorphism identifying symmetric bilinear forms on the span of a
simplex with arbitrary symmetric zero-diagonal tables of squared edge lengths. -/
def edgeEquiv : symmetric K V ≃ₗ[K] edges K ι :=
  { measure b with
    invFun := reconstruct b
    left_inv := reconstruct_measure b
    right_inv := measure_reconstruct b }

end CharacteristicZero

/-- info: 'Extensors.Simplex.difference' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms difference

/-- info: 'Extensors.Simplex.rebuild_edge' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms rebuild_edge

/-- info: 'Extensors.Simplex.determined' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms determined

/-- info: 'Extensors.Simplex.reconstruct_measure' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms reconstruct_measure

/-- info: 'Extensors.Simplex.edgeEquiv' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms edgeEquiv

end
end Extensors.Simplex
