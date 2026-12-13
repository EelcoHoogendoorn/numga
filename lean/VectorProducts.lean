import Mathlib.LinearAlgebra.CliffordAlgebra.Contraction
import Mathlib.Data.Real.Basic

/-!
# What the square of a vector determines

Two sides of a parallelogram add up to the same diagonal in either order.
Expanding its square determines the sum of the two cross terms. Symmetry
would make each term half that sum. For perpendicular sides this would
make each product zero.

Here the two rules are predicates on the same bilinear maps. Both allow
values in a real algebra, with real numbers included as scalar multiples
of the unit. Prescribing every square leaves exactly the freedom to add
an alternating bilinear map. Requiring symmetry as well singles out the
scalar product. Averaging the two orders recovers the scalar product
from any product that agrees on squares.

The geometric product itself witnesses strictness whenever there are
two perpendicular unit vectors. Multiplying their product on the left
by the first vector recovers the second, so their product cannot vanish.
Only this last argument uses associativity. The earlier comparison
concerns products of two vectors, with no product of three required.
-/

namespace Extensors.VectorProducts

open CliffordAlgebra
set_option autoImplicit false
noncomputable section

variable {V A : Type} [AddCommGroup V] [Module ℝ V] [Ring A] [Algebra ℝ A]
variable (g : V →ₗ[ℝ] V →ₗ[ℝ] ℝ)

def squares (A : Type) [Ring A] [Algebra ℝ A] : Set (V →ₗ[ℝ] V →ₗ[ℝ] A) :=
  {P | ∀ x, P x x = algebraMap ℝ A (g x x)}

def scalarRule (A : Type) [Ring A] [Algebra ℝ A] : Set (V →ₗ[ℝ] V →ₗ[ℝ] A) :=
  {P | ∀ x y, P x y = algebraMap ℝ A (g x y)}

theorem cross_terms (hg : ∀ x y, g x y = g y x)
    {P : V →ₗ[ℝ] V →ₗ[ℝ] A} (h : P ∈ squares g A) (x y : V) :
    P x y + P y x = algebraMap ℝ A (g x y) + algebraMap ℝ A (g x y) := by
  have e := h (x + y)
  simp only [map_add, LinearMap.add_apply, h x, h y, hg y x] at e
  rw [← add_assoc, ← add_assoc] at e
  have middle := add_right_cancel e
  rw [add_assoc, add_assoc] at middle
  rw [add_comm (P x y)]
  exact add_left_cancel middle

/-- Averaging the two orders gives the scalar product on every pair. -/
theorem average (hg : ∀ x y, g x y = g y x)
    {P : V →ₗ[ℝ] V →ₗ[ℝ] A} (h : P ∈ squares g A) :
    (2 : ℝ)⁻¹ • (P + P.flip) ∈ scalarRule g A := by
  intro x y
  change (2 : ℝ)⁻¹ • (P x y + P y x) = _
  rw [cross_terms g hg h, ← two_smul ℝ, inv_smul_smul₀ two_ne_zero]

theorem scalar_iff (hg : ∀ x y, g x y = g y x) (P : V →ₗ[ℝ] V →ₗ[ℝ] A) :
    P ∈ scalarRule g A ↔ P ∈ squares g A ∧ ∀ x y, P x y = P y x := by
  constructor
  · intro h
    exact ⟨fun x => h x x, fun x y => by rw [h x y, h y x, hg]⟩
  · rintro ⟨h, sym⟩ x y
    have e := cross_terms g hg h x y
    rw [sym y x, ← two_smul ℝ, ← two_smul ℝ] at e
    exact smul_right_injective A (two_ne_zero : (2 : ℝ) ≠ 0) e

/-- All solutions differ from the scalar product by an alternating map. -/
theorem freedom {S : V →ₗ[ℝ] V →ₗ[ℝ] A} (hs : S ∈ scalarRule g A)
    (P : V →ₗ[ℝ] V →ₗ[ℝ] A) :
    P ∈ squares g A ↔ ∀ x, (P - S) x x = 0 := by
  change ∀ x y, S x y = algebraMap ℝ A (g x y) at hs
  simp only [squares, Set.mem_setOf_eq, LinearMap.sub_apply, hs, sub_eq_zero]

/-- The actual product of two vectors in Mathlib's Clifford algebra. -/
def geometric (Q : QuadraticForm ℝ V) : V →ₗ[ℝ] V →ₗ[ℝ] CliffordAlgebra Q :=
  LinearMap.mk₂ ℝ (fun x y => ι Q x * ι Q y)
    (by intros; simp only [map_add, add_mul]) (by intros; simp only [map_smul, smul_mul_assoc])
    (by intros; simp only [map_add, mul_add]) (by intros; simp only [map_smul, mul_smul_comm])

abbrev squareForm : QuadraticForm ℝ V := LinearMap.BilinMap.toQuadraticMap g

theorem geometric_squares :
    geometric (squareForm g) ∈ squares g (CliffordAlgebra (squareForm g)) :=
  fun x => ι_sq_scalar (squareForm g) x

theorem recover (Q : QuadraticForm ℝ V) (x y : V) (hx : Q x = 1) :
    ι Q x * geometric Q x y = ι Q y := by
  change ι Q x * (ι Q x * ι Q y) = _
  rw [← mul_assoc, ι_sq_scalar, hx, map_one, one_mul]

theorem strict (x y : V) (hx : g x x = 1) (hy : g y y = 1) (hxy : g x y = 0) :
    scalarRule g (CliffordAlgebra (squareForm g)) ⊂
      squares g (CliffordAlgebra (squareForm g)) := by
  let Q := squareForm g
  letI : Invertible (2 : ℝ) := invertibleOfNonzero two_ne_zero
  change scalarRule g (CliffordAlgebra Q) ⊂ squares g (CliffordAlgebra Q)
  refine ⟨?_, ?_⟩
  · intro P h v
    exact h v v
  intro subset
  have zero := subset (geometric_squares g) x y
  rw [hxy, map_zero] at zero
  have e := recover Q x y hx
  rw [zero, mul_zero] at e
  have square := ι_sq_scalar Q y
  rw [← e, zero_mul, show Q y = 1 from hy, map_one] at square
  exact zero_ne_one square

#print axioms cross_terms
#print axioms average
#print axioms scalar_iff
#print axioms freedom
#print axioms geometric_squares
#print axioms recover
#print axioms strict

end
end Extensors.VectorProducts
