import Mathlib.Algebra.Polynomial.Derivative
import Mathlib.Algebra.Polynomial.Roots
import Mathlib.Tactic.Ring

/-!
# Separating the scalar part of a multivector

On a line with basis vector `e`, a multivector has the form `a + b e`.
Over the reals, sums and regressive products with arbitrary constant
multivectors cannot extract the scalar part `a` for every input. This
holds even if the input occurs many times in the expression.

The regressive product with the scalar blade `1` gives `b`. Subtracting
`b e` would then leave `a`, but forming `b e` requires multiplying `e` by
a scalar computed from the input. The outer product supplies precisely
this operation.

The obstruction comes from the multiplication rule. Under the regressive
product, `e` is the unit and `1` squares to zero. These are the dual
numbers, with `a` as the coefficient of the nilpotent part. If the vector
coefficient of an expression is the polynomial `f(b)`, its scalar
coefficient has the form `g(b) + a f'(b)`. Over an infinite field, making
the vector coefficient vanish for every input therefore removes all
dependence on `a` as well.

## Main definitions

* `Extensors.OneDimension.MV`: a one-dimensional multivector `(a, b)`
  representing `a + b e`.
* `Extensors.OneDimension.meet`, `Extensors.OneDimension.wedge`: the regressive
  and outer products on `MV K`.
* `Extensors.OneDimension.Expression`, `Extensors.OneDimension.eval`: syntax
  tree and evaluation for expressions built from the input, constants,
  addition, and `meet`.

## Main results

* `Extensors.OneDimension.shape`: every `meet`-expression evaluates to
  `(g b + a * f'(b), f(b))` for a polynomial `f`.
* `Extensors.OneDimension.no_scalar_projection`: over any infinite field, no
  `meet`-expression projects `(a, b)` onto `(a, 0)`.
* `Extensors.OneDimension.scalar_projection`: adjoining `wedge` restores
  scalar projection directly.

## Implementation notes

* No metric appears anywhere in this file.
-/

namespace Extensors.OneDimension

open Polynomial
set_option autoImplicit false

variable {K : Type} [Field K]

/-! ### One-dimensional regressive algebra -/

/-- A one-dimensional multivector `(a, b)` representing `a + b e`, where `a`
is the scalar coefficient and `b` is the vector coefficient. -/
abbrev MV (K : Type) := K × K

/-- The regressive product on `a + b e`: `e` is the multiplicative unit `(0, 1)`
and the scalar blade `1 = (1, 0)` squares to zero. -/
def meet (x y : MV K) : MV K :=
  (x.1 * y.2 + x.2 * y.1, x.2 * y.2)

/-- Expressions built from the input variable, arbitrary constant multivectors,
addition, and regressive multiplication (including repeated use of the input). -/
inductive Expression (K : Type) where
  | input
  | const (x : MV K)
  | add (p q : Expression K)
  | mul (p q : Expression K)

/-- Evaluate an `Expression` at an input multivector `x`. -/
def eval : Expression K → MV K → MV K
  | .input, x => x
  | .const c, _ => c
  | .add p q, x => eval p x + eval q x
  | .mul p q, x => meet (eval p x) (eval q x)

/-! ### Polynomial obstruction to scalar projection -/

/-- The vector coefficient `f(b)` of any `meet`-expression is a polynomial in
`b`, and its derivative `f'(b)` fixes the slope of the scalar coefficient in `a`. -/
theorem shape (p : Expression K) :
    ∃ f : K[X], ∃ g : K → K, ∀ a b : K,
      eval p (a, b) = (g b + a * f.derivative.eval b, f.eval b) := by
  induction p with
  | input => exact ⟨X, fun _ => 0, by simp [eval]⟩
  | const c => exact ⟨C c.2, fun _ => c.1, by simp [eval]⟩
  | add _ _ hp hq =>
    obtain ⟨f, u, hp⟩ := hp
    obtain ⟨g, v, hq⟩ := hq
    refine ⟨f + g, fun b => u b + v b, ?_⟩
    intro a b
    simp [eval, hp, hq, Prod.mk_add_mk]
    ring
  | mul _ _ hp hq =>
    obtain ⟨f, u, hp⟩ := hp
    obtain ⟨g, v, hq⟩ := hq
    refine ⟨f * g, fun b => u b * g.eval b + f.eval b * v b, ?_⟩
    intro a b
    simp [eval, hp, hq, meet, derivative_mul]
    ring

/-- Over an infinite field, no expression built from addition, constants, and
regressive products returns the pure scalar part `(a, 0)` for every `(a, b)`. -/
theorem no_scalar_projection [Infinite K] :
    ¬ ∃ p : Expression K, ∀ a b : K, eval p (a, b) = (a, 0) := by
  rintro ⟨p, h⟩
  obtain ⟨f, g, hp⟩ := shape p
  -- Because the vector component vanishes for all `b` over an infinite field, `f = 0`.
  have hf : f = 0 := by
    apply Polynomial.zero_of_eval_zero
    intro b
    simpa using congrArg Prod.snd ((hp 0 b).symm.trans (h 0 b))
  subst f
  -- With `f = 0`, `f' = 0`, so the scalar output cannot distinguish `a = 0` from `a = 1`.
  have h0 : g 0 = 0 := by
    simpa using congrArg Prod.fst ((hp 0 0).symm.trans (h 0 0))
  have h1 : g 0 = 1 := by
    simpa using congrArg Prod.fst ((hp 1 0).symm.trans (h 1 0))
  exact zero_ne_one (h0.symm.trans h1)

/-! ### Restoration by the outer product -/

/-- The outer product on `a + b e`: `1 = (1, 0)` is the multiplicative unit
and `e = (0, 1)` squares to zero. -/
def wedge (x y : MV K) : MV K :=
  (x.1 * y.1, x.1 * y.2 + x.2 * y.1)

/-- Adjoining `wedge` extracts the pure scalar part `(x.1, 0)` directly by
subtracting `wedge (meet x (1, 0)) (0, 1)`. -/
theorem scalar_projection (x : MV K) :
    x - wedge (meet x (1, 0)) (0, 1) = (x.1, 0) := by
  ext <;> simp [wedge, meet]

/-- info: 'Extensors.OneDimension.shape' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms shape

/-- info: 'Extensors.OneDimension.no_scalar_projection' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms no_scalar_projection

/-- info: 'Extensors.OneDimension.scalar_projection' depends on axioms: [propext] -/
#guard_msgs in
#print axioms scalar_projection

end Extensors.OneDimension
