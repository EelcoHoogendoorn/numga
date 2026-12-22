import Orientation

/-!
# Moving a map with its ingredients

Moving a thin lens gives the same optical map as rebuilding it from its
new centre and plane. Applying the moved lens to a ray agrees with undoing
the motion on the incoming ray, applying the original lens, and carrying
the outgoing ray forward.

The centre and plane are fixed when the lens acts on a succession of
rays. They still move when the lens moves. The distinction is already
visible in a projection onto a line. A quarter turn in the plane carries
the projection onto the x-axis to the projection onto the y-axis. Keeping
the projection axis fixed would give a different result.

That equivariance holds for expressions built from outer and regressive
products, scalar multiples, and sums of like orientation. Every input
carries an `OrientationKind` (`extrinsic` or `intrinsic`). For any linear
transformation of determinant `1` or `-1`, transforming all the inputs
and then evaluating the expression gives the same result as transforming
its value.

## Main definitions

* `Extensors.Equivariance.Expr`: typed expression tree over `add`, `scale`,
  `wedge`, and `meet` tracking the `OrientationKind` of every subexpression.
* `Extensors.Equivariance.eval`, `Extensors.Equivariance.carry`,
  `Extensors.Equivariance.move`: evaluation in `ExteriorAlgebra K V` and
  transformation under maps of determinant `1` or `-1`.
* `Extensors.Equivariance.lens`: thin-lens `Expr` over `Option Part` whose
  incoming ray (`none`) is bound via `bind` alongside the intrinsic centre and
  extrinsic lens plane (`some Part.centre`, `some Part.plane`).

## Main results

* `Extensors.Equivariance.equivariant`: evaluating an `Expr` on moved inputs
  equals transforming the evaluated output.
* `Extensors.Equivariance.optimized`: cancelling the reference volume
  `volume b` in a meet flips the surviving element's orientation under
  determinant `-1` transformations.
* `Extensors.Equivariance.conjugate`: rebuilding a bound map from moved
  parameters equals conjugating the map by the transformation.
* `Extensors.Equivariance.lens_rebuilt`: specialization of `conjugate` to the
  thin-lens optical map.
* `Extensors.Equivariance.frozen_axis`, `Extensors.Equivariance.moved_axis`:
  contrast between holding a coordinate axis fixed and moving it with a turn.

## Implementation notes

* Like `Orientation.lean`, this file uses Mathlib's coordinate-free
  `ExteriorAlgebra K V` with no metric or inner product anywhere.
* `α` indexes the leaves of an expression, `tags : α → OrientationKind`
  declares each leaf's orientation, and `env`, `params`, and `scene` supply
  the multivector values at those leaves.
* `odd : Bool` selects the determinant sign: `false` for transformations of
  determinant `1` and `true` for transformations of determinant `-1`.
-/

namespace Extensors.Equivariance

open Module Extensors.Orientation

set_option autoImplicit false
noncomputable section

-- `α` indexes leaves of an expression; `tags` records each leaf's orientation.
variable {K V α : Type} [Field K] [AddCommGroup V] [Module K V]
  {n : ℕ} {p q : OrientationKind} {tags : α → OrientationKind}

/-! ### Oriented expression language -/

/-- Expression tree built from typed leaves, addition of matching orientations,
scalar multiplication, outer products (`wedge`), and regressive products (`meet`).
The `OrientationKind` index is propagated statically by the constructors. -/
inductive Expr (K : Type) {α : Type} (tags : α → OrientationKind) :
    OrientationKind → Type
  | leaf (i : α) : Expr K tags (tags i)
  | add {p} : Expr K tags p → Expr K tags p → Expr K tags p
  | scale {p} : K → Expr K tags p → Expr K tags p
  | wedge {p q} : Expr K tags p → Expr K tags q → Expr K tags (p.wedge q)
  | meet {p q} : Expr K tags p → Expr K tags q → Expr K tags (p.meet q)

variable (b : Basis (Fin n) K V)

/-- Evaluate an oriented expression `Expr` in `ExteriorAlgebra K V` under an
environment `env` assigning multivectors to leaves, using `b` for `meet`. -/
def eval (env : α → E K V) : {p : OrientationKind} → Expr K tags p → E K V
  | _, .leaf i => env i
  | _, .add a c => eval env a + eval env c
  | _, .scale r a => r • eval env a
  | _, .wedge a c => eval env a * eval env c
  | _, .meet a c => Orientation.meet b (eval env a) (eval env c)

/-- Apply a transformation `f` to a multivector `x` of orientation `p`:
for `odd = false` (`det = 1`) apply `ExteriorAlgebra.map f`, and for
`odd = true` (`det = -1`) apply `reflect f p`. -/
def carry (f : V →ₗ[K] V) (odd : Bool) (p : OrientationKind) (x : E K V) : E K V :=
  if odd then reflect f p x else ExteriorAlgebra.map f x

/-- Transform every leaf value in `env` according to its declared orientation in `tags`. -/
def move (f : V →ₗ[K] V) (odd : Bool) (tags : α → OrientationKind)
    (env : α → E K V) : α → E K V :=
  fun i => carry f odd (tags i) (env i)

/-! ### Equivariance and conjugation of bound maps -/

section EquivarianceLaws

variable (f : V →ₗ[K] V) (odd : Bool) (hf : f.det = if odd then -1 else 1)

include hf in
/-- Evaluating any oriented expression on moved inputs equals moving the
evaluated output with the expression's propagated orientation. -/
theorem equivariant (env : α → E K V) (a : Expr K tags p) :
    eval b (move f odd tags env) a = carry f odd p (eval b env a) := by
  induction a with
  | leaf i => rfl
  | @add p a c ha hc =>
    rw [eval, eval, ha, hc]
    cases odd <;> cases p <;> simp [carry, reflect, add_comm]
  | @scale p r a ha =>
    rw [eval, eval, ha]
    cases odd <;> cases p <;> simp [carry, reflect]
  | wedge a c ha hc =>
    rw [eval, eval, ha, hc]
    cases odd
    · exact (map_mul (ExteriorAlgebra.map f) _ _).symm
    · exact (reflect_wedge f _ _ _ _).symm
  | meet a c ha hc =>
    rw [eval, eval, ha, hc]
    cases odd
    · simp [carry, meet_map, show f.det = 1 from hf]
    · exact (reflect_meet b f hf _ _ _ _).symm

end EquivarianceLaws

/-- Even when `Orientation.meet b (volume b) x` simplifies to `x` before a
reflection, the orientation flip from the extrinsic unit volume still remains
under any transformation with `f.det = -1`. -/
theorem optimized (f : V →ₗ[K] V) (hdet : f.det = -1) (p : OrientationKind)
    (x : E K V) :
    Orientation.meet b (reflect f .extrinsic (volume b)) (reflect f p x) =
      reflect f p.flip x := by
  rw [← reflect_meet b f hdet, unit_meet]
  cases p <;> rfl

/-- Bind one argument `x` (at `none`) alongside fixed scene parameters `params` (at `some i`). -/
def bind (params : α → E K V) (x : E K V) : Option α → E K V
  | none => x
  | some i => params i

/-- Extend a parameter orientation assignment `tags` with orientation `p` for the bound argument. -/
def extend (p : OrientationKind) (tags : α → OrientationKind) : Option α → OrientationKind
  | none => p
  | some i => tags i

private theorem undo (g : V ≃ₗ[K] V) (odd : Bool) (p : OrientationKind) (x : E K V) :
    carry g.toLinearMap odd p (carry g.symm.toLinearMap odd p x) = x := by
  have inv : ExteriorAlgebra.map g.toLinearMap
      (ExteriorAlgebra.map g.symm.toLinearMap x) = x := by
    change (AlgHom.comp (ExteriorAlgebra.map g.toLinearMap)
      (ExteriorAlgebra.map g.symm.toLinearMap)) x = x
    rw [ExteriorAlgebra.map_comp_map,
      show g.toLinearMap.comp g.symm.toLinearMap = LinearMap.id from
        LinearMap.ext fun v => g.apply_symm_apply v, ExteriorAlgebra.map_id]
    rfl
  cases odd <;> cases p <;> simp [carry, reflect, inv]

/-- Rebuilding a map from moved parameters equals conjugating the original map:
undo `g` on the input, evaluate, and carry the output forward. -/
theorem conjugate (odd : Bool) (g : V ≃ₗ[K] V)
    (hg : g.toLinearMap.det = if odd then -1 else 1)
    (a : Expr K (extend p tags) q) (params : α → E K V) (x : E K V) :
    eval b (bind (move g.toLinearMap odd tags params) x) a =
      carry g.toLinearMap odd q
        (eval b (bind params (carry g.symm.toLinearMap odd p x)) a) := by
  rw [← equivariant b _ odd hg]
  have e : bind (move g.toLinearMap odd tags params) x =
      move g.toLinearMap odd (extend p tags) (bind params (carry g.symm.toLinearMap odd p x)) := by
    funext i
    cases i with
    | none => exact (undo g odd p x).symm
    | some => rfl
  rw [e]

/-! ### Worked example: a thin lens -/

/-- The two geometric ingredients defining a thin optical lens. -/
inductive Part where
  | centre
  | plane

/-- Orientation of each lens ingredient: the lens centre is `intrinsic` and
the lens plane is `extrinsic`. -/
def lensTags : Part → OrientationKind
  | .centre => .intrinsic
  | .plane => .extrinsic

/-- Thin-lens ray-bending expression over `Option Part` taking an intrinsic
incoming ray (`none`), an intrinsic centre, and an extrinsic lens plane. -/
def lens (strength : K) : Expr K (extend .intrinsic lensTags) .intrinsic :=
  let ray : Expr K (extend .intrinsic lensTags) .intrinsic := .leaf none
  let centre : Expr K (extend .intrinsic lensTags) .intrinsic := .leaf (some Part.centre)
  let plane : Expr K (extend .intrinsic lensTags) .extrinsic := .leaf (some Part.plane)
  .add ray (.scale (-strength) (.meet centre (.wedge ray plane)))

/-- Evaluating `lens strength` on a ray `x` computes
`x - strength • Orientation.meet b (scene .centre) (x * scene .plane)`. -/
theorem lens_apply (scene : Part → E K V) (x : E K V) (strength : K) :
    eval b (bind scene x) (lens strength) =
      x - strength • Orientation.meet b (scene .centre) (x * scene .plane) := by
  simp [lens, eval, bind, sub_eq_add_neg]

/-- Rebuilding the thin lens from its moved centre and plane equals conjugating
the original lens by any linear equivalence `g` of determinant `1` or `-1`. -/
theorem lens_rebuilt (odd : Bool) (g : V ≃ₗ[K] V)
    (hg : g.toLinearMap.det = if odd then -1 else 1)
    (scene : Part → E K V) (x : E K V) (strength : K) :
    eval b (bind (move g.toLinearMap odd lensTags scene) x) (lens strength) =
      carry g.toLinearMap odd .intrinsic
        (eval b (bind scene (carry g.symm.toLinearMap odd .intrinsic x)) (lens strength)) :=
  conjugate b odd g hg (lens strength) scene x

/-! ### Contrast: fixed coordinate axis versus moving axis -/

/-- Quarter turn `(x, y) ↦ (-y, x)` in the plane `K × K`. -/
def turn (x : K × K) : K × K := (-x.2, x.1)

/-- Projection onto the fixed x-axis. -/
def ontoX (x : K × K) : K × K := (x.1, 0)

/-- Projection onto the y-axis (the image of the x-axis under `turn`). -/
def ontoY (x : K × K) : K × K := (0, x.2)

/-- Holding the x-axis fixed breaks equivariance under a quarter turn. -/
theorem frozen_axis : ontoX (turn ((1, 0) : K × K)) ≠ turn (ontoX (1, 0)) :=
  fun h => zero_ne_one (α := K) (congrArg Prod.snd h)

/-- Carrying the projection axis along with the quarter turn restores equivariance. -/
theorem moved_axis (x : K × K) : ontoY (turn x) = turn (ontoX x) := by
  simp [turn, ontoX, ontoY]

/-- info: 'Extensors.Equivariance.equivariant' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms equivariant

/-- info: 'Extensors.Equivariance.optimized' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms optimized

/-- info: 'Extensors.Equivariance.conjugate' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms conjugate

/-- info: 'Extensors.Equivariance.lens_rebuilt' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms lens_rebuilt

/-- info: 'Extensors.Equivariance.frozen_axis' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms frozen_axis

/-- info: 'Extensors.Equivariance.moved_axis' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms moved_axis

end
end Extensors.Equivariance
