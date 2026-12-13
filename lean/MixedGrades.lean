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
-/

namespace Extensors.OneDimension

open Polynomial

variable {K : Type} [Field K]

abbrev MV (K : Type) := K × K

def meet (x y : MV K) : MV K :=
  (x.1 * y.2 + x.2 * y.1, x.2 * y.2)

/-- Even repeated use of the input and arbitrary constants are allowed. -/
inductive Expression (K : Type) where
  | input
  | const (x : MV K)
  | add (p q : Expression K)
  | mul (p q : Expression K)

def eval : Expression K → MV K → MV K
  | .input, x => x
  | .const c, _ => c
  | .add p q, x => eval p x + eval q x
  | .mul p q, x => meet (eval p x) (eval q x)

/-- The top coefficient determines the slope of the scalar coefficient in a. -/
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

/-- No expression returns the pure scalar part of every mixed input. -/
theorem noScalarProjection [Infinite K] :
    ¬ ∃ p : Expression K, ∀ a b : K, eval p (a, b) = (a, 0) := by
  rintro ⟨p, h⟩
  obtain ⟨f, g, hp⟩ := shape p
  have hf : f = 0 := by
    apply Polynomial.zero_of_eval_zero
    intro b
    simpa using congrArg Prod.snd ((hp 0 b).symm.trans (h 0 b))
  subst f
  have h0 : g 0 = 0 := by
    simpa using congrArg Prod.fst ((hp 0 0).symm.trans (h 0 0))
  have h1 : g 0 = 1 := by
    simpa using congrArg Prod.fst ((hp 1 0).symm.trans (h 1 0))
  exact zero_ne_one (h0.symm.trans h1)

/-- The outer product with a fixed basis blade restores the missing operation. -/
def wedge (x y : MV K) : MV K :=
  (x.1 * y.1, x.1 * y.2 + x.2 * y.1)

theorem scalarProjection (x : MV K) :
    x - wedge (meet x (1, 0)) (0, 1) = (x.1, 0) := by
  ext <;> simp [wedge, meet]

#print axioms noScalarProjection
#print axioms scalarProjection

end Extensors.OneDimension
