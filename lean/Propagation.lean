import Orientation
import Mathlib.LinearAlgebra.Matrix.ToLin

/-!
# Uniqueness of orientation propagation

Carrying one orientation tag (`extrinsic` or `intrinsic`) per multivector lets
reflection commute with the outer product, the regressive product, and sums of
matching orientation. `Orientation.lean` verifies one propagation table for the
two products. This file proves that no other propagation table satisfies the
same equivariance requirement, and that equivariant addition preserves a shared
orientation while ruling out mixed-orientation sums.

When `2 ≠ 0`, the two reflection actions already differ on the scalar unit `1`,
sending an extrinsic unit to `1` and an intrinsic unit to `-1`. Requiring
reflection to commute with the outer product on `1 * 1` therefore forces the
output orientation for every pair of input orientations. Requiring a map of
determinant `-1` to commute with the regressive product on `volume b` and `1`
likewise fixes the regressive rule. Evaluating a sum on `(1, 0)` forces like-oriented sums to
keep their orientation. Testing `(1, 0)` and `(0, 1)` rules out any single tag that makes
reflection commute with adding an extrinsic `x` to an intrinsic `y` for all `x` and `y`.

In positive dimension (`0 < n`), negating a single basis direction supplies a
linear map of determinant `-1`, so the universally quantified product theorems
are nonvacuous. The single-map theorems for the outer product and for sums need
no dimension assumption. When `2 ≠ 0`, no linear map on a zero-dimensional space
has determinant `-1`, and when `2 = 0`, the two reflection actions coincide.

## Main results

* `Extensors.Propagation.exists_det_neg_one`: in any positive dimension
  `0 < n`, there exists a linear map `f : V →ₗ[K] V` with `f.det = -1`.
* `Extensors.Propagation.reflect_one_injective`: when `2 ≠ 0`, evaluating
  `reflect f` on the scalar `1` distinguishes `extrinsic` from `intrinsic`.
* `Extensors.Propagation.wedge_unique_of`,
  `Extensors.Propagation.meet_unique_of`: when `2 ≠ 0`, for a single map `f`
  (with `f.det = -1` required for `meet`), any tag rule making `reflect f`
  commute with the product equals `OrientationKind.wedge` or
  `OrientationKind.meet`.
* `Extensors.Propagation.wedge_unique`, `Extensors.Propagation.meet_unique`,
  `Extensors.Propagation.table_unique`: when `2 ≠ 0` and `0 < n`, requiring all
  maps of determinant `-1` to commute with the products fixes both propagation
  rules uniquely.
* `Extensors.Propagation.add_unique_of`, `Extensors.Propagation.no_mixed_add`:
  when `2 ≠ 0`, for a single map `f`, any tag that makes `reflect f` commute with adding
  elements of one orientation on all pairs equals that orientation, and no single tag makes
  `reflect f` commute with adding an `extrinsic` `x` to an `intrinsic` `y` for all `x` and `y`.

## Implementation notes

* This file introduces no new definitions. It establishes uniqueness for the
  propagation tables `Extensors.Orientation.OrientationKind.wedge` and
  `Extensors.Orientation.OrientationKind.meet` defined in `Orientation.lean`,
  along with the matching-orientation requirement for addition.
* `Mathlib.LinearAlgebra.Matrix.ToLin` is imported to construct a diagonal map
  of determinant `-1` from a basis in `exists_det_neg_one`. No metric or inner
  product appears anywhere in this file.
-/

namespace Extensors.Propagation

open Module Extensors.Orientation
set_option autoImplicit false
noncomputable section

variable {K V : Type} [Field K] [AddCommGroup V] [Module K V] {n : ℕ}

/-! ### Existence of a reflection and separation of the two actions -/

/-- In positive dimension (`0 < n`), negating the first basis vector gives a
linear map `V →ₗ[K] V` of determinant `-1`. -/
theorem exists_det_neg_one (b : Basis (Fin n) K V) (hn : 0 < n) :
    ∃ f : V →ₗ[K] V, f.det = -1 := by
  refine ⟨Matrix.toLin b b (Matrix.diagonal fun i => if i = ⟨0, hn⟩ then -1 else 1), ?_⟩
  rw [LinearMap.det_toLin, Matrix.det_diagonal]
  simp

/-- When `2 ≠ 0` in `K`, the scalars `1` and `-1` are distinct in `E K V`. -/
theorem one_ne_neg_one (h2 : (2 : K) ≠ 0) : (1 : E K V) ≠ -1 := by
  intro h
  have h3 : (1 : E K V) + 1 = 0 := by
    calc (1 : E K V) + 1 = 1 + -1 := by rw [← h]
      _ = 0 := add_neg_cancel 1
  rw [one_add_one_eq_two, ← map_ofNat (algebraMap K (E K V)) 2,
    ExteriorAlgebra.algebraMap_eq_zero_iff] at h3
  exact h2 h3

/-- When `2 ≠ 0`, the two reflection actions already produce distinct values on
the scalar unit `1` for any linear map `f`. -/
theorem reflect_one_injective (h2 : (2 : K) ≠ 0) (f : V →ₗ[K] V) :
    Function.Injective fun p => reflect f p (1 : E K V) := by
  have ne := one_ne_neg_one (V := V) h2
  have e : reflect f .extrinsic (1 : E K V) = 1 := map_one _
  have i : reflect f .intrinsic (1 : E K V) = -1 := congrArg Neg.neg (map_one _)
  intro p q h
  cases p <;> cases q <;> simp only [e, i] at h <;>
    first | rfl | exact absurd h ne | exact absurd h.symm ne

/-! ### Uniqueness of the outer and regressive propagation rules -/

/-- When `2 ≠ 0`, any orientation rule `w` that makes `reflect f` commute with
the outer product for a single map `f` equals `OrientationKind.wedge`. -/
theorem wedge_unique_of (h2 : (2 : K) ≠ 0) (f : V →ₗ[K] V)
    (w : OrientationKind → OrientationKind → OrientationKind)
    (hw : ∀ p q (x y : E K V), reflect f (w p q) (x * y) = reflect f p x * reflect f q y) :
    w = OrientationKind.wedge := by
  funext p q
  apply reflect_one_injective h2 f
  have h := hw p q 1 1
  rw [← reflect_wedge, mul_one] at h
  exact h

/-- When `2 ≠ 0`, any orientation rule `m` that makes `reflect f` commute with
`meet b` for a single map `f` of determinant `-1` equals `OrientationKind.meet`. -/
theorem meet_unique_of (h2 : (2 : K) ≠ 0) (b : Basis (Fin n) K V) (f : V →ₗ[K] V)
    (hf : f.det = -1) (m : OrientationKind → OrientationKind → OrientationKind)
    (hm : ∀ p q (x y : E K V),
      reflect f (m p q) (meet b x y) = meet b (reflect f p x) (reflect f q y)) :
    m = OrientationKind.meet := by
  funext p q
  apply reflect_one_injective h2 f
  have h := hm p q (volume b) 1
  rw [← reflect_meet b f hf, unit_meet] at h
  exact h

/-- When `2 ≠ 0` and `0 < n`, requiring every map of determinant `-1` to
commute with the outer product fixes the propagation rule to
`OrientationKind.wedge`. -/
theorem wedge_unique (h2 : (2 : K) ≠ 0) (b : Basis (Fin n) K V) (hn : 0 < n)
    (w : OrientationKind → OrientationKind → OrientationKind)
    (hw : ∀ f : V →ₗ[K] V, f.det = -1 → ∀ p q (x y : E K V),
      reflect f (w p q) (x * y) = reflect f p x * reflect f q y) :
    w = OrientationKind.wedge := by
  obtain ⟨f, hf⟩ := exists_det_neg_one b hn
  exact wedge_unique_of h2 f w (hw f hf)

/-- When `2 ≠ 0` and `0 < n`, requiring every map of determinant `-1` to
commute with `meet b` fixes the propagation rule to `OrientationKind.meet`. -/
theorem meet_unique (h2 : (2 : K) ≠ 0) (b : Basis (Fin n) K V) (hn : 0 < n)
    (m : OrientationKind → OrientationKind → OrientationKind)
    (hm : ∀ f : V →ₗ[K] V, f.det = -1 → ∀ p q (x y : E K V),
      reflect f (m p q) (meet b x y) = meet b (reflect f p x) (reflect f q y)) :
    m = OrientationKind.meet := by
  obtain ⟨f, hf⟩ := exists_det_neg_one b hn
  exact meet_unique_of h2 b f hf m (hm f hf)

/-- When `2 ≠ 0` and `0 < n`, requiring every map of determinant `-1` to
commute with both the outer product and `meet b` fixes both propagation rules
simultaneously. -/
theorem table_unique (h2 : (2 : K) ≠ 0) (b : Basis (Fin n) K V) (hn : 0 < n)
    (w m : OrientationKind → OrientationKind → OrientationKind)
    (hw : ∀ f : V →ₗ[K] V, f.det = -1 → ∀ p q (x y : E K V),
      reflect f (w p q) (x * y) = reflect f p x * reflect f q y)
    (hm : ∀ f : V →ₗ[K] V, f.det = -1 → ∀ p q (x y : E K V),
      reflect f (m p q) (meet b x y) = meet b (reflect f p x) (reflect f q y)) :
    w = OrientationKind.wedge ∧ m = OrientationKind.meet :=
  ⟨wedge_unique h2 b hn w hw, meet_unique h2 b hn m hm⟩

/-! ### Orientation under addition -/

/-- Either reflection action sends `0` to `0` for any linear map `f`. -/
theorem reflect_zero (f : V →ₗ[K] V) (p : OrientationKind) : reflect f p (0 : E K V) = 0 := by
  cases p <;> simp [reflect]

/-- When `2 ≠ 0`, if a tag `t` makes `reflect f` commute with addition on all
pairs of elements carrying the same orientation `p` for a linear map `f`, then
`t = p`. -/
theorem add_unique_of (h2 : (2 : K) ≠ 0) (f : V →ₗ[K] V) (p t : OrientationKind)
    (h : ∀ x y : E K V, reflect f t (x + y) = reflect f p x + reflect f p y) : t = p := by
  apply reflect_one_injective h2 f
  have h1 := h 1 0
  rw [add_zero, reflect_zero, add_zero] at h1
  exact h1

/-- When `2 ≠ 0`, no orientation tag `t` makes `reflect f` commute with adding
an `extrinsic` element to an `intrinsic` element on all inputs for a linear map
`f`. -/
theorem no_mixed_add (h2 : (2 : K) ≠ 0) (f : V →ₗ[K] V) (t : OrientationKind) :
    ¬ ∀ x y : E K V, reflect f t (x + y) = reflect f .extrinsic x + reflect f .intrinsic y := by
  intro h
  have he : t = .extrinsic := by
    apply reflect_one_injective h2 f
    have h1 := h 1 0
    rw [add_zero, reflect_zero, add_zero] at h1
    exact h1
  have hi : t = .intrinsic := by
    apply reflect_one_injective h2 f
    have h1 := h 0 1
    rw [zero_add, reflect_zero, zero_add] at h1
    exact h1
  rw [he] at hi
  cases hi

/-- info: 'Extensors.Propagation.exists_det_neg_one' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms exists_det_neg_one

/-- info: 'Extensors.Propagation.reflect_one_injective' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms reflect_one_injective

/-- info: 'Extensors.Propagation.wedge_unique_of' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms wedge_unique_of

/-- info: 'Extensors.Propagation.meet_unique_of' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms meet_unique_of

/-- info: 'Extensors.Propagation.wedge_unique' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms wedge_unique

/-- info: 'Extensors.Propagation.meet_unique' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms meet_unique

/-- info: 'Extensors.Propagation.table_unique' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms table_unique

/-- info: 'Extensors.Propagation.add_unique_of' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms add_unique_of

/-- info: 'Extensors.Propagation.no_mixed_add' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms no_mixed_add

end
end Extensors.Propagation
