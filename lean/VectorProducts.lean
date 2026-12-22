import Mathlib.LinearAlgebra.CliffordAlgebra.Contraction
import Mathlib.Data.Real.Basic

/-!
# Vector products from prescribed squares

Two sides of a parallelogram add up to the same diagonal in either order.
Expanding its square determines the sum of the two cross terms. Symmetry
would make each term half that sum. For perpendicular sides this would
make each product zero.

Here the vector-square rule and the scalar-product rule are expressed as
predicates on the same bilinear maps. Both allow values in a real algebra,
with real numbers included as scalar multiples of the unit. Prescribing every
square fixes the symmetrized cross sum without mentioning any bilinear
pairing, leaving exactly the freedom to add an alternating bilinear map.
Requiring symmetry as well singles out the scalar product. Averaging the two
orders recovers the scalar product from any product that agrees on squares.

The geometric product shows that the vector-square rule is strictly more
general than the scalar-product rule whenever there are two perpendicular
unit vectors. Multiplying their product on the left by the first vector
recovers the second, so their product cannot vanish. Only this last argument
uses associativity. The earlier comparison concerns products of two vectors,
with no product of three required.

## Main definitions

* `Extensors.VectorProducts.squares`: bilinear products `P` whose diagonal
  `P x x` equals a prescribed scalar square `Q x` on every vector `x`,
  taking only `Q : V → ℝ` and no bilinear pairing.
* `Extensors.VectorProducts.scalarRule`: bilinear products `P` that agree
  with a bilinear pairing `g x y` on every pair of vectors.
* `Extensors.VectorProducts.geometric`: the product `x, y ↦ ι Q x * ι Q y`
  inside Mathlib's `CliffordAlgebra Q`.

## Main results

* `Extensors.VectorProducts.cross_sum`: prescribing vector squares `Q`
  alone fixes `P x y + P y x = algebraMap ℝ A (Q (x + y) - Q x - Q y)`
  with no bilinear pairing in scope.
* `Extensors.VectorProducts.cross_terms`, `Extensors.VectorProducts.average`,
  `Extensors.VectorProducts.scalar_iff`: for a symmetric reference pairing `g`,
  averaging the two orders recovers `scalarRule g`, and adding commutativity
  singles out `scalarRule g`.
* `Extensors.VectorProducts.freedom`: all square-preserving products differ
  from a scalar-product rule by an alternating bilinear map (no symmetry
  hypothesis on `g` required).
* `Extensors.VectorProducts.strict`: whenever two vectors satisfy `g x x = 1`,
  `g y y = 1`, and `g x y = 0`, `scalarRule g` is a strict subset of the
  square rule witnessed by `CliffordAlgebra (squareForm g)`.

## Implementation notes

* `squares` and `cross_sum` live in `section VectorSquares` with no bilinear
  pairing `g` in scope. A reference pairing `g : V →ₗ[ℝ] V →ₗ[ℝ] ℝ` is
  introduced only in `section ComparisonWithScalarProduct` (with symmetry
  assumed explicitly where needed) and in `section CliffordWitness` to build
  `squareForm g` and state `strict`.
* `geometric` and `recover` need only `CliffordAlgebra.Basic`.
  `Mathlib.LinearAlgebra.CliffordAlgebra.Contraction` is imported solely for
  Mathlib's `Nontrivial (CliffordAlgebra Q)` instance (requiring
  `Invertible (2 : ℝ)`), which `zero_ne_one` uses in `strict` to establish
  `1 ≠ 0` in the Clifford algebra.
-/

namespace Extensors.VectorProducts

set_option autoImplicit false
noncomputable section

/-! ### Vector-square predicate without any bilinear pairing -/

section VectorSquares

variable {V A : Type} [AddCommGroup V] [Module ℝ V] [Ring A] [Algebra ℝ A]

/-- Bilinear products `P` into a real algebra `A` whose square `P x x` equals
the prescribed scalar `Q x` for every vector `x`. No bilinear pairing enters
this definition. -/
def squares (Q : V → ℝ) (A : Type) [Ring A] [Algebra ℝ A] :
    Set (V →ₗ[ℝ] V →ₗ[ℝ] A) :=
  {P | ∀ x, P x x = algebraMap ℝ A (Q x)}

/-- Prescribing vector squares `Q` alone determines the symmetrized cross sum
`P x y + P y x` directly from `Q (x + y) - Q x - Q y`, without introducing a
bilinear pairing. -/
theorem cross_sum (Q : V → ℝ) {P : V →ₗ[ℝ] V →ₗ[ℝ] A} (h : P ∈ squares Q A)
    (x y : V) :
    P x y + P y x = algebraMap ℝ A (Q (x + y) - Q x - Q y) := by
  -- Expand `P (x + y) (x + y)` and subtract `P x x = Q x` and `P y y = Q y`.
  have e := h (x + y)
  simp only [map_add, LinearMap.add_apply, h x, h y] at e
  rw [map_sub, map_sub]
  apply eq_sub_of_add_eq
  apply eq_sub_of_add_eq
  rw [← e]
  rw [add_comm (P x y) (P y x), add_assoc (P y x) (P x y),
    add_comm (P y x + _) (algebraMap ℝ A (Q x)), ← add_assoc]

end VectorSquares

/-! ### Comparison with a bilinear scalar product -/

section ComparisonWithScalarProduct

variable {V A : Type} [AddCommGroup V] [Module ℝ V] [Ring A] [Algebra ℝ A]
-- `g` is the reference bilinear pairing used solely to define `scalarRule g`
-- and to compare it against `squares (fun x => g x x)`.
variable (g : V →ₗ[ℝ] V →ₗ[ℝ] ℝ)

/-- Bilinear products `P` into a real algebra `A` that equal the scalar
pairing `g x y` on every pair of vectors. -/
def scalarRule (A : Type) [Ring A] [Algebra ℝ A] : Set (V →ₗ[ℝ] V →ₗ[ℝ] A) :=
  {P | ∀ x y, P x y = algebraMap ℝ A (g x y)}

/-- For a symmetric reference pairing `g`, prescribing `P x x = g x x` fixes
the cross sum `P x y + P y x` to twice `g x y`. -/
theorem cross_terms (hg : ∀ x y, g x y = g y x)
    {P : V →ₗ[ℝ] V →ₗ[ℝ] A} (h : P ∈ squares (fun x => g x x) A) (x y : V) :
    P x y + P y x = algebraMap ℝ A (g x y) + algebraMap ℝ A (g x y) := by
  rw [cross_sum (fun v => g v v) h x y]
  simp only [map_add, LinearMap.add_apply, hg y x]
  have hsub : g x x + g x y + (g x y + g y y) - g x x - g y y = g x y + g x y := by
    rw [add_assoc (g x x), ← add_assoc (g x y), add_comm (g x x), add_sub_cancel_right,
      add_sub_cancel_right]
  rw [hsub, map_add]

/-- Averaging the two multiplication orders of any square-preserving product
recovers the scalar product on every pair of vectors. -/
theorem average (hg : ∀ x y, g x y = g y x)
    {P : V →ₗ[ℝ] V →ₗ[ℝ] A} (h : P ∈ squares (fun x => g x x) A) :
    (2 : ℝ)⁻¹ • (P + P.flip) ∈ scalarRule g A := by
  intro x y
  change (2 : ℝ)⁻¹ • (P x y + P y x) = _
  rw [cross_terms g hg h, ← two_smul ℝ, inv_smul_smul₀ two_ne_zero]

/-- Adding commutativity (`P x y = P y x`) to the square rule singles out the
scalar product uniquely. -/
theorem scalar_iff (hg : ∀ x y, g x y = g y x) (P : V →ₗ[ℝ] V →ₗ[ℝ] A) :
    P ∈ scalarRule g A ↔ P ∈ squares (fun x => g x x) A ∧ ∀ x y, P x y = P y x := by
  constructor
  · intro h
    exact ⟨fun x => h x x, fun x y => by rw [h x y, h y x, hg]⟩
  · rintro ⟨h, sym⟩ x y
    have e := cross_terms g hg h x y
    rw [sym y x, ← two_smul ℝ, ← two_smul ℝ] at e
    exact smul_right_injective A (two_ne_zero : (2 : ℝ) ≠ 0) e

/-- Every product obeying the square rule differs from a scalar-product rule
`S` by an alternating bilinear map (`(P - S) x x = 0`). -/
theorem freedom {S : V →ₗ[ℝ] V →ₗ[ℝ] A} (hs : S ∈ scalarRule g A)
    (P : V →ₗ[ℝ] V →ₗ[ℝ] A) :
    P ∈ squares (fun x => g x x) A ↔ ∀ x, (P - S) x x = 0 := by
  change ∀ x y, S x y = algebraMap ℝ A (g x y) at hs
  simp only [squares, Set.mem_setOf_eq, LinearMap.sub_apply, hs, sub_eq_zero]

end ComparisonWithScalarProduct

/-! ### Clifford algebra witness of strict inclusion -/

section CliffordWitness

open CliffordAlgebra

variable {V : Type} [AddCommGroup V] [Module ℝ V]
variable (g : V →ₗ[ℝ] V →ₗ[ℝ] ℝ)

/-- The geometric product of two vectors inside Mathlib's `CliffordAlgebra Q`. -/
def geometric (Q : QuadraticForm ℝ V) : V →ₗ[ℝ] V →ₗ[ℝ] CliffordAlgebra Q :=
  LinearMap.mk₂ ℝ (fun x y => ι Q x * ι Q y)
    (by intros; simp only [map_add, add_mul]) (by intros; simp only [map_smul, smul_mul_assoc])
    (by intros; simp only [map_add, mul_add]) (by intros; simp only [map_smul, mul_smul_comm])

/-- The quadratic form `x ↦ g x x` associated with the reference pairing `g`. -/
abbrev squareForm : QuadraticForm ℝ V := LinearMap.BilinMap.toQuadraticMap g

/-- The geometric product satisfies the vector-square rule determined by `g`. -/
theorem geometric_squares :
    geometric (squareForm g) ∈ squares (fun x => g x x) (CliffordAlgebra (squareForm g)) :=
  fun x => ι_sq_scalar (squareForm g) x

/-- Multiplying the geometric product `x y` on the left by a unit vector `x`
recovers `y` by associativity. -/
theorem recover (Q : QuadraticForm ℝ V) (x y : V) (hx : Q x = 1) :
    ι Q x * geometric Q x y = ι Q y := by
  change ι Q x * (ι Q x * ι Q y) = _
  rw [← mul_assoc, ι_sq_scalar, hx, map_one, one_mul]

/-- Whenever `V` contains two vectors with `g x x = 1`, `g y y = 1`, and
`g x y = 0`, the scalar product rule is a strict subset of the square rule:
the geometric product obeys the squares rule yet does not vanish on `(x, y)`. -/
theorem strict (x y : V) (hx : g x x = 1) (hy : g y y = 1) (hxy : g x y = 0) :
    scalarRule g (CliffordAlgebra (squareForm g)) ⊂
      squares (fun v => g v v) (CliffordAlgebra (squareForm g)) := by
  let Q := squareForm g
  -- Supplies `Nontrivial (CliffordAlgebra Q)` from `CliffordAlgebra.Contraction`
  -- so `zero_ne_one` holds in `CliffordAlgebra Q` below.
  letI : Invertible (2 : ℝ) := invertibleOfNonzero two_ne_zero
  change scalarRule g (CliffordAlgebra Q) ⊂ squares (fun v => g v v) (CliffordAlgebra Q)
  refine ⟨?_, ?_⟩
  · intro P h v
    exact h v v
  -- If `geometric Q` obeyed `scalarRule`, then `x y = 0`, contradicting `x (x y) = y`.
  intro subset
  have zero := subset (geometric_squares g) x y
  rw [hxy, map_zero] at zero
  have e := recover Q x y hx
  rw [zero, mul_zero] at e
  have square := ι_sq_scalar Q y
  rw [← e, zero_mul, show Q y = 1 from hy, map_one] at square
  exact zero_ne_one square

end CliffordWitness

/-- info: 'Extensors.VectorProducts.cross_sum' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms cross_sum

/-- info: 'Extensors.VectorProducts.cross_terms' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms cross_terms

/-- info: 'Extensors.VectorProducts.average' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms average

/-- info: 'Extensors.VectorProducts.scalar_iff' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms scalar_iff

/-- info: 'Extensors.VectorProducts.freedom' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms freedom

/-- info: 'Extensors.VectorProducts.geometric_squares' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms geometric_squares

/-- info: 'Extensors.VectorProducts.recover' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms recover

/-- info: 'Extensors.VectorProducts.strict' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms strict

end
end Extensors.VectorProducts
