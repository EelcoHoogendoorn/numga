import Orientation

/-!
# Moving a map with its ingredients

Moving a thin lens gives the same optical map as rebuilding it from its
new centre and plane. To apply the moved lens to a ray, we can undo the
motion on the incoming ray, apply the original lens and carry the outgoing
ray forward.

The centre and plane are fixed when the lens acts on a succession of
rays. They still move with the camera. The distinction is already visible
in a projection onto a line. A quarter turn in the plane carries the
projection onto the x-axis to the projection onto the y-axis. Keeping
the projection axis fixed would give a different result.

This agreement holds for expressions built from outer and regressive
products, scalar multiples and sums of like orientation. Every input
carries an orientation bit. For a linear transformation of determinant
one or minus one, transforming all the inputs and then evaluating the
expression gives the same result as transforming its value.
-/

namespace Extensors.Equivariance

open Module Extensors.Orientation

set_option autoImplicit false
noncomputable section

variable {K V α : Type} [Field K] [AddCommGroup V] [Module K V]
  {n : ℕ} {p q : Bool} {tags : α → Bool}

inductive Expr (K : Type) {α : Type} (tags : α → Bool) : Bool → Type
  | leaf (i : α) : Expr K tags (tags i)
  | add {p} : Expr K tags p → Expr K tags p → Expr K tags p
  | scale {p} : K → Expr K tags p → Expr K tags p
  | wedge {p q} : Expr K tags p → Expr K tags q → Expr K tags (xor p q)
  | join {p q} : Expr K tags p → Expr K tags q → Expr K tags (!(xor p q))

variable (b : Basis (Fin n) K V)

def eval (env : α → E K V) : {p : Bool} → Expr K tags p → E K V
  | _, .leaf i => env i
  | _, .add a c => eval env a + eval env c
  | _, .scale r a => r • eval env a
  | _, .wedge a c => eval env a * eval env c
  | _, .join a c => meet b (eval env a) (eval env c)

def carry (f : V →ₗ[K] V) (odd p : Bool) (x : E K V) :=
  if odd then reflect f p x else ExteriorAlgebra.map f x

def move (f : V →ₗ[K] V) (odd : Bool) (tags : α → Bool) (env : α → E K V) :=
  fun i => carry f odd (tags i) (env i)

variable (f : V →ₗ[K] V) (odd : Bool) (hf : f.det = if odd then -1 else 1)

include hf in
theorem equivariant (env : α → E K V) (a : Expr K tags p) :
    eval b (move f odd tags env) a = carry f odd p (eval b env a) := by
  induction a with
  | leaf i => rfl
  | add a c ha hc =>
    rw [eval, eval, ha, hc]
    simp only [carry, reflect]
    split_ifs <;> simp [add_comm]
  | scale r a ha =>
    rw [eval, eval, ha]
    simp only [carry, reflect]
    split_ifs <;> simp
  | wedge a c ha hc =>
    rw [eval, eval, ha, hc]
    cases odd
    · exact (map_mul (ExteriorAlgebra.map f) _ _).symm
    · exact (reflect_wedge f _ _ _ _).symm
  | join a c ha hc =>
    rw [eval, eval, ha, hc]
    cases odd
    · simp [carry, meet_map, show f.det = 1 from hf]
    · exact (reflect_meet b f hf _ _ _ _).symm

/-- At the original scene the volume disappears. Its orientation remains. -/
theorem optimized (hf : f.det = -1) (p : Bool) (x : E K V) :
    meet b (reflect f false (volume b)) (reflect f p x) = reflect f (!p) x := by
  rw [← reflect_meet b f hf, unit_meet]
  cases p <;> rfl

def bind (params : α → E K V) (x : E K V) : Option α → E K V
  | none => x
  | some i => params i

def extend (p : Bool) (tags : α → Bool) : Option α → Bool
  | none => p
  | some i => tags i

theorem undo (g : V ≃ₗ[K] V) (odd p : Bool) (x : E K V) :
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

theorem conjugate (g : V ≃ₗ[K] V) (hg : g.toLinearMap.det = if odd then -1 else 1)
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

inductive Part where
  | centre
  | plane

def lensTags : Part → Bool
  | .centre => true
  | .plane => false

/-- The incoming ray and centre are intrinsic. The lens plane is extrinsic. -/
def lens (strength : K) : Expr K (extend true lensTags) true :=
  let ray : Expr K (extend true lensTags) true := .leaf none
  let centre : Expr K (extend true lensTags) true := .leaf (some Part.centre)
  let plane : Expr K (extend true lensTags) false := .leaf (some Part.plane)
  .add ray (.scale (-strength) (.join centre (.wedge ray plane)))

theorem lens_apply (scene : Part → E K V) (x : E K V) (strength : K) :
    eval b (bind scene x) (lens strength) =
      x - strength • meet b (scene .centre) (x * scene .plane) := by
  simp [lens, eval, bind, sub_eq_add_neg]

theorem lens_rebuilt (g : V ≃ₗ[K] V) (hg : g.toLinearMap.det = if odd then -1 else 1)
    (scene : Part → E K V) (x : E K V) (strength : K) :
    eval b (bind (move g.toLinearMap odd lensTags scene) x) (lens strength) =
      carry g.toLinearMap odd true
        (eval b (bind scene (carry g.symm.toLinearMap odd true x)) (lens strength)) :=
  conjugate b odd g hg (lens strength) scene x

def turn (x : K × K) : K × K := (-x.2, x.1)
def ontoX (x : K × K) : K × K := (x.1, 0)
def ontoY (x : K × K) : K × K := (0, x.2)

theorem frozen_axis : ontoX (turn ((1, 0) : K × K)) ≠ turn (ontoX (1, 0)) := by
  exact fun h => zero_ne_one (α := K) (congrArg Prod.snd h)

theorem moved_axis (x : K × K) : ontoY (turn x) = turn (ontoX x) := by
  simp [turn, ontoX, ontoY]

#print axioms equivariant
#print axioms optimized
#print axioms conjugate
#print axioms lens_rebuilt
#print axioms frozen_axis
#print axioms moved_axis

end
end Extensors.Equivariance
