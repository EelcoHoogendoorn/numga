import Mathlib.Algebra.BigOperators.Group.Finset.Sigma
import Mathlib.Algebra.BigOperators.Pi
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.Module.Pi
import Mathlib.LinearAlgebra.BilinearMap
import Mathlib.Tactic.Abel
import Mathlib.Tactic.LinearCombination

/-!
# Discrete charge continuity and Gauss's law

When a charged wave on a discrete topology sources a dynamical electric field
on the same edges, local charge conservation equates the change in vertex
charge to the step size times the net midpoint edge current entering each
vertex. Because the magnetic curl has zero vertex divergence, the coupled
electric kick preserves the discrete Gauss residual at every vertex.

On an oriented graph with vertices `V` and edges `E`, `coboundary` subtracts
the tail value from the head value on each edge, and its transpose `inflow`
sums incoming minus outgoing edge values at every vertex. The sum of `inflow`
over all vertices vanishes identically, and any transpose `curlT` of a map
`curl` that vanishes on coboundaries produces edge fields of zero inflow.

For a matter generator built from paired forward and adjoint edge hops plus a
local onsite term (`Paired`), an implicit-midpoint step evaluates the change in
quadratic vertex charge `q * B (site x ψ) ψ` exactly at the midpoint `mid`.
Discrete local charge continuity and total charge conservation follow directly.
Pairing that midpoint current with a Yee electric kick preserves the Gauss
residual `gauss tail head electric ρ = -inflow tail head electric - ρ` at every
vertex. For any map `P` whose outputs all have zero inflow, replacing the
`P electric` component of `electric` by `P (damp * P electric)` leaves both the
vertex inflow and the Gauss residual unchanged (`damped`, `gauss_damped`). Over
a field `k` on a finite graph, any update that preserves the raw Gauss residual
also preserves the Gauss residual against `neutral ρ`, which subtracts
`(Fintype.card V : k)⁻¹ * ∑ y, ρ y` from `ρ` (`gauss_neutral`). When
`(Fintype.card V : k) ≠ 0`, `neutral ρ` also has zero total sum (`sum_neutral`,
`neutral_background`).

## Main definitions

* `Extensors.Gauss.coboundary`, `Extensors.Gauss.inflow`: discrete edge
  difference and its transpose, the net inflow at each vertex.
* `Extensors.Gauss.Paired`: algebraic hypotheses on the pairing `B`,
  self-adjoint vertex maps `site`, edge hops `hop` and `hopAdj`, and onsite
  term `onsite`.
* `Extensors.Gauss.generator`, `Extensors.Gauss.charge`,
  `Extensors.Gauss.flux`, `Extensors.Gauss.current`: matter generator,
  quadratic vertex charge, edge flux, and midpoint edge current.
* `Extensors.Gauss.kick`, `Extensors.Gauss.gauss`, `Extensors.Gauss.damped`:
  Yee electric kick, vertex Gauss residual, and transverse-damped electric field.
* `Extensors.Gauss.neutral`: vertex charge density shifted by subtracting
  `(Fintype.card V : k)⁻¹ * ∑ y, ρ y` at every vertex.

## Main results

* `Extensors.Gauss.sum_inflow`, `Extensors.Gauss.sum_mul_inflow`,
  `Extensors.Gauss.inflow_transpose_eq_zero`: zero total inflow, transpose
  duality between `coboundary` and `inflow`, and zero inflow for `curlT`.
* `Extensors.Gauss.midpoint_exact`, `Extensors.Gauss.continuity`,
  `Extensors.Gauss.total_charge`: exact midpoint evaluation of quadratic charge
  change, local discrete charge continuity, and total charge conservation.
* `Extensors.Gauss.gauss_kick`, `Extensors.Gauss.gauss_damped`,
  `Extensors.Gauss.gauss_coupled`: invariance of the discrete Gauss residual
  under the Yee kick, under transverse damping, and under the full coupled step.
* `Extensors.Gauss.sum_neutral`, `Extensors.Gauss.gauss_neutral`,
  `Extensors.Gauss.neutral_background`: preservation of the Gauss residual
  against `neutral` whenever the raw Gauss residual is preserved, and zero total
  sum of `neutral` when `(Fintype.card V : k) ≠ 0`.

## Implementation notes

* `section Incidence`, `section Matter`, and `section Field` work over an
  arbitrary commutative ring `K` without division by `2`. The midpoint relation
  is written `mid + mid = ψ + ψ'`, avoiding any `2⁻¹` hypothesis.
* In `Paired`, each `site x` is assumed self-adjoint under `B` (not idempotent
  or summing to the identity), and `onsite` is assumed only to satisfy
  `B (site x (onsite a)) a = 0`, so `generator` need not be skew-adjoint under
  `B`.
* `damped`, `inflow_damped`, and `gauss_damped` assume only that every output
  of `P` has zero inflow (`∀ a, inflow tail head (P a) = 0`). The proof does
  not require or show that `P` is a linear projection.
* `section Background` switches to a field `k` on a finite vertex set `V`. Both
  `neutral` and `gauss_neutral` require no condition on `Fintype.card V`,
  whereas `sum_neutral` and `neutral_background` assume
  `(Fintype.card V : k) ≠ 0` so that the uniform shift cancels the total sum.
* The `BigOperators`, `Module.Pi`, `BilinearMap`, `Tactic.Abel`, and
  `Tactic.LinearCombination` imports supply finite-sum manipulations and linear
  rearrangements across vertex and edge function spaces.
-/

namespace Extensors.Gauss

set_option autoImplicit false

variable {K S V E F : Type} [CommRing K] [AddCommGroup S] [Module K S]
  [DecidableEq V] [Fintype E]

/-! ### Graph coboundary and vertex inflow -/

section Incidence

variable (tail head : E → V)

/-- Discrete coboundary mapping a vertex field `φ` to the edge differences
`φ (head e) - φ (tail e)`. -/
def coboundary : (V → K) →ₗ[K] (E → K) where
  toFun φ e := φ (head e) - φ (tail e)
  map_add' φ χ := by
    funext e
    simp only [Pi.add_apply]
    ring
  map_smul' r φ := by
    funext e
    simp only [Pi.smul_apply, smul_eq_mul, RingHom.id_apply]
    ring

/-- Transpose of `coboundary`, summing incoming edge values minus outgoing edge
values at each vertex `x` (minus the discrete divergence). -/
def inflow : (E → K) →ₗ[K] (V → K) where
  toFun J x := ∑ e, ((if head e = x then J e else 0) - (if tail e = x then J e else 0))
  map_add' J L := by
    funext x
    simp only [Pi.add_apply, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun e _ => ?_
    split_ifs <;> ring
  map_smul' r J := by
    funext x
    simp only [Pi.smul_apply, smul_eq_mul, RingHom.id_apply, Finset.mul_sum]
    refine Finset.sum_congr rfl fun e _ => ?_
    split_ifs <;> ring

/-- Explicit vertex sum formula for `inflow tail head J x`. -/
theorem inflow_apply (J : E → K) (x : V) :
    inflow tail head J x =
      ∑ e, ((if head e = x then J e else 0) - (if tail e = x then J e else 0)) := rfl

/-- The net inflow of any edge field sums to `0` across all vertices. -/
theorem sum_inflow [Fintype V] (J : E → K) : ∑ x, inflow tail head J x = 0 := by
  simp only [inflow_apply]
  rw [Finset.sum_comm]
  simp

/-- Transpose duality between `coboundary` and `inflow` across vertex and edge
sums. -/
theorem sum_mul_inflow [Fintype V] (φ : V → K) (J : E → K) :
    ∑ x, φ x * inflow tail head J x = ∑ e, coboundary tail head φ e * J e := by
  simp only [inflow_apply, Finset.mul_sum]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun e _ => ?_
  simp only [mul_sub, mul_ite, mul_zero, Finset.sum_sub_distrib, Finset.sum_ite_eq,
    Finset.mem_univ, if_true]
  change _ = (φ (head e) - φ (tail e)) * J e
  ring

/-- Whenever `curl` annihilates every coboundary, its transpose `curlT` maps
every face field to an edge field with zero vertex inflow. -/
theorem inflow_transpose_eq_zero [Fintype V] [Fintype F] (curl : (E → K) →ₗ[K] (F → K))
    (curlT : (F → K) →ₗ[K] (E → K))
    (transpose : ∀ a b, ∑ f, curl a f * b f = ∑ e, a e * curlT b e)
    (closed : ∀ φ, curl (coboundary tail head φ) = 0) (b : F → K) :
    inflow tail head (curlT b) = 0 := by
  funext x
  have h := sum_mul_inflow tail head (Pi.single x 1) (curlT b)
  rw [← transpose, closed] at h
  simpa [Pi.single_apply] using h

end Incidence

/-! ### Matter wave generator, midpoint continuity, and charge conservation -/

section Matter

variable (B : S →ₗ[K] S →ₗ[K] K) (site : V → S →ₗ[K] S) (tail head : E → V)
  (hop hopAdj : E → S →ₗ[K] S) (onsite : S →ₗ[K] S)

/-- Algebraic pairing conditions on `B`, self-adjoint vertex maps `site`,
directed edge hops `hop` and `hopAdj`, and local term `onsite` that guarantee
local discrete charge continuity. -/
structure Paired : Prop where
  /-- The bilinear pairing `B` is symmetric. -/
  symm : ∀ a b, B a b = B b a
  /-- Each vertex map `site x` is self-adjoint under `B`. -/
  site_adjoint : ∀ x a b, B (site x a) b = B a (site x b)
  /-- Each reverse hop `hopAdj e` is the `B`-adjoint of the forward hop `hop e`. -/
  hop_adjoint : ∀ e a b, B (hop e a) b = B a (hopAdj e b)
  /-- The image of `hop e` is supported strictly at `head e`. -/
  hop_head : ∀ e x a, site x (hop e a) = if head e = x then hop e a else 0
  /-- `hop e` reads strictly from `tail e`. -/
  hop_tail : ∀ e x a, hop e (site x a) = if tail e = x then hop e a else 0
  /-- The local `onsite` term contributes zero net charge rate at every vertex. -/
  onsite_local : ∀ x a, B (site x (onsite a)) a = 0

/-- Matter evolution generator combining paired edge hops `hop e - hopAdj e`
with the local `onsite` operator. -/
def generator : S →ₗ[K] S := ∑ e, (hop e - hopAdj e) + onsite

/-- Quadratic vertex charge density `q * B (site x ψ) ψ` at each vertex `x`. -/
def charge (q : K) (ψ : S) : V → K := fun x => q * B (site x ψ) ψ

/-- Edge flux `B (hop e m) m` paired across each directed edge `e`. -/
def flux (m : S) : E → K := fun e => B (hop e m) m

/-- Midpoint edge current `(2 * q) • flux B hop m`. -/
def current (q : K) (m : S) : E → K := (2 * q) • flux B hop m

variable {B site tail head hop hopAdj onsite}

omit [Fintype E] in
/-- Under `Paired`, each paired edge hop `hop e - hopAdj e` contributes `+flux`
at `head e` and `-flux` at `tail e`. -/
theorem site_flux (hP : Paired B site tail head hop hopAdj onsite) (e : E) (x : V) (m : S) :
    B (site x ((hop e - hopAdj e) m)) m =
      (if head e = x then flux B hop m e else 0) - (if tail e = x then flux B hop m e else 0) := by
  have h1 : B (site x (hop e m)) m = if head e = x then B (hop e m) m else 0 := by
    rw [hP.hop_head]
    split_ifs <;> simp
  have h2 : B (site x (hopAdj e m)) m = if tail e = x then B (hop e m) m else 0 := by
    rw [hP.site_adjoint, hP.symm, ← hP.hop_adjoint, hP.hop_tail]
    split_ifs <;> simp
  rw [LinearMap.sub_apply, map_sub, map_sub, LinearMap.sub_apply, h1, h2]
  rfl

/-- Under `Paired`, evaluating the generator rate at vertex `x` equals the net
vertex inflow of `flux B hop m`. -/
theorem site_generator (hP : Paired B site tail head hop hopAdj onsite) (x : V) (m : S) :
    B (site x (generator hop hopAdj onsite m)) m = inflow tail head (flux B hop m) x := by
  rw [inflow_apply]
  simp only [generator, LinearMap.add_apply, LinearMap.sum_apply, map_add, map_sum]
  rw [hP.onsite_local, add_zero]
  exact Finset.sum_congr rfl fun e _ => site_flux hP e x m

omit [Fintype E] in
/-- Under `Paired` (using symmetry of `B` and self-adjointness of `site x`),
the change in `B (site x ψ) ψ` across any step equals
`2 * B (site x (ψ' - ψ)) mid` whenever `mid + mid = ψ + ψ'`, requiring no
division by `2`. -/
theorem midpoint_exact (hP : Paired B site tail head hop hopAdj onsite) (x : V)
    (ψ ψ' mid : S) (hmid : mid + mid = ψ + ψ') :
    B (site x ψ') ψ' - B (site x ψ) ψ = 2 * B (site x (ψ' - ψ)) mid := by
  have e1 := hP.site_adjoint x ψ' ψ
  have e2 := hP.symm ψ' (site x ψ)
  have e3 : B (site x (ψ' - ψ)) (mid + mid) = 2 * B (site x (ψ' - ψ)) mid := by
    rw [map_add]
    ring
  rw [← e3, hmid]
  simp only [map_sub, map_add, LinearMap.sub_apply]
  linear_combination -e1 - e2

/-- Under `Paired`, over an implicit-midpoint matter step (`mid + mid = ψ + ψ'`
and `ψ' = ψ + step • generator hop hopAdj onsite mid`), the change in vertex
charge equals `step` times the net vertex inflow of the midpoint edge current. -/
theorem continuity (hP : Paired B site tail head hop hopAdj onsite) (q step : K)
    (ψ ψ' mid : S) (hmid : mid + mid = ψ + ψ')
    (hstep : ψ' = ψ + step • generator hop hopAdj onsite mid) :
    charge B site q ψ' - charge B site q ψ = step • inflow tail head (current B hop q mid) := by
  funext x
  have hd : ψ' - ψ = step • generator hop hopAdj onsite mid := by
    rw [hstep, add_sub_cancel_left]
  simp only [Pi.sub_apply, Pi.smul_apply, charge, current, map_smul, smul_eq_mul]
  rw [← mul_sub, midpoint_exact hP x ψ ψ' mid hmid, hd, map_smul, map_smul,
    LinearMap.smul_apply, smul_eq_mul, site_generator hP]
  ring

/-- Under `Paired`, total charge summed over all vertices of a finite graph is
conserved by the implicit-midpoint step. -/
theorem total_charge [Fintype V] (hP : Paired B site tail head hop hopAdj onsite) (q step : K)
    (ψ ψ' mid : S) (hmid : mid + mid = ψ + ψ')
    (hstep : ψ' = ψ + step • generator hop hopAdj onsite mid) :
    ∑ x, charge B site q ψ' x = ∑ x, charge B site q ψ x := by
  have h := congrArg (fun ρ : V → K => ∑ x, ρ x) (continuity hP q step ψ ψ' mid hmid hstep)
  simp only [Pi.sub_apply, Pi.smul_apply, smul_eq_mul, Finset.sum_sub_distrib, ← Finset.mul_sum,
    sum_inflow, mul_zero] at h
  exact sub_eq_zero.mp h

end Matter

/-! ### Yee electric kick, transverse damping, and discrete Gauss's law -/

section Field

variable (tail head : E → V)

/-- Yee electric field update driven by the transpose curl of the magnetic field
minus the edge current `J`. -/
def kick (curlT : (F → K) →ₗ[K] (E → K)) (step : K) (electric : E → K) (magnetic : F → K)
    (J : E → K) : E → K :=
  electric + step • (curlT magnetic - J)

/-- Vertex residual `-inflow tail head electric - ρ` of discrete Gauss's law. -/
def gauss (electric : E → K) (ρ : V → K) : V → K := -inflow tail head electric - ρ

/-- Damped electric field leaving `electric - P electric` untouched and applying
`P` again after multiplying `P electric` by `damp`. -/
def damped (P : (E → K) → (E → K)) (damp electric : E → K) : E → K :=
  (electric - P electric) + P (damp * P electric)

variable {tail head}

/-- Whenever `curlT` has zero vertex inflow and the charge update obeys discrete
continuity, the Yee electric kick preserves the Gauss residual at every vertex. -/
theorem gauss_kick (curlT : (F → K) →ₗ[K] (E → K))
    (closed : ∀ b, inflow tail head (curlT b) = 0) (step : K) (electric J : E → K)
    (magnetic : F → K) (ρ ρ' : V → K) (hρ : ρ' - ρ = step • inflow tail head J) :
    gauss tail head (kick curlT step electric magnetic J) ρ' = gauss tail head electric ρ := by
  have hρ' : ρ' = ρ + step • inflow tail head J := by rw [← hρ, add_sub_cancel]
  simp only [gauss, kick, map_add, map_smul, map_sub, closed, hρ', zero_sub, smul_neg]
  abel

/-- Summing the Gauss residual over all vertices leaves minus the total charge. -/
theorem sum_gauss [Fintype V] (electric : E → K) (ρ : V → K) :
    ∑ x, gauss tail head electric ρ x = -∑ x, ρ x := by
  simp only [gauss, Pi.sub_apply, Pi.neg_apply, Finset.sum_sub_distrib, Finset.sum_neg_distrib,
    sum_inflow, neg_zero, zero_sub]

/-- For any map `P` whose outputs all have zero inflow, `damped P damp electric`
has the same vertex inflow as `electric`. -/
theorem inflow_damped (P : (E → K) → (E → K)) (transverse : ∀ a, inflow tail head (P a) = 0)
    (damp electric : E → K) :
    inflow tail head (damped P damp electric) = inflow tail head electric := by
  simp only [damped, map_add, map_sub, transverse, sub_zero, add_zero]

/-- For any map `P` whose outputs all have zero inflow, `damped P damp electric`
leaves the discrete Gauss residual unchanged at every vertex. -/
theorem gauss_damped (P : (E → K) → (E → K)) (transverse : ∀ a, inflow tail head (P a) = 0)
    (damp electric : E → K) (ρ : V → K) :
    gauss tail head (damped P damp electric) ρ = gauss tail head electric ρ := by
  rw [gauss, inflow_damped P transverse, gauss]

/-- Full coupled preservation of discrete Gauss's law across an
implicit-midpoint matter update, a Yee electric kick driven by the midpoint
edge current, and transverse damping. -/
theorem gauss_coupled {B : S →ₗ[K] S →ₗ[K] K} {site : V → S →ₗ[K] S}
    {hop hopAdj : E → S →ₗ[K] S} {onsite : S →ₗ[K] S}
    (hP : Paired B site tail head hop hopAdj onsite) (q step : K) (ψ ψ' mid : S)
    (hmid : mid + mid = ψ + ψ') (hstep : ψ' = ψ + step • generator hop hopAdj onsite mid)
    (curlT : (F → K) →ₗ[K] (E → K)) (closed : ∀ b, inflow tail head (curlT b) = 0)
    (P : (E → K) → (E → K)) (transverse : ∀ a, inflow tail head (P a) = 0)
    (damp electric : E → K) (magnetic : F → K) :
    gauss tail head
        (damped P damp (kick curlT step electric magnetic (current B hop q mid)))
        (charge B site q ψ') =
      gauss tail head electric (charge B site q ψ) := by
  rw [gauss_damped P transverse]
  exact gauss_kick curlT closed step electric _ magnetic _ _
    (continuity hP q step ψ ψ' mid hmid hstep)

end Field

/-! ### Neutralizing uniform background on a finite graph -/

section Background

variable {k : Type} [Field k] [Fintype V] (tail head : E → V)

/-- Vertex charge density obtained by subtracting
`(Fintype.card V : k)⁻¹ * ∑ y, ρ y` at every vertex (its uniform average when
`(Fintype.card V : k) ≠ 0`). -/
def neutral (ρ : V → k) : V → k := fun x => ρ x - (Fintype.card V : k)⁻¹ * ∑ y, ρ y

omit [DecidableEq V] [Fintype E] in
/-- Whenever the number of vertices is nonzero in `k`, the neutralized charge
density `neutral ρ` sums to `0`. -/
theorem sum_neutral (hV : (Fintype.card V : k) ≠ 0) (ρ : V → k) : ∑ x, neutral ρ x = 0 := by
  simp only [neutral, Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
  rw [mul_inv_cancel_left₀ hV, sub_self]

variable {tail head}

/-- Any step that preserves the raw Gauss residual also preserves the Gauss
residual against the neutralized charge density `neutral ρ`. -/
theorem gauss_neutral (electric electric' : E → k) (ρ ρ' : V → k)
    (h : gauss tail head electric' ρ' = gauss tail head electric ρ) :
    gauss tail head electric' (neutral ρ') = gauss tail head electric (neutral ρ) := by
  have total : ∑ x, ρ' x = ∑ x, ρ x := by
    have hs := congrArg (fun g : V → k => ∑ x, g x) h
    simp only [sum_gauss] at hs
    exact neg_injective hs
  funext x
  have hx := congrFun h x
  simp only [gauss, neutral, Pi.sub_apply, Pi.neg_apply] at hx ⊢
  rw [total]
  linear_combination hx

/-- On a finite graph with `(Fintype.card V : k) ≠ 0`, any step preserving the
raw discrete Gauss residual also preserves the Gauss residual against `neutral`,
and `neutral ρ'` sums to `0`. -/
theorem neutral_background (hV : (Fintype.card V : k) ≠ 0) (electric electric' : E → k)
    (ρ ρ' : V → k) (h : gauss tail head electric' ρ' = gauss tail head electric ρ) :
    ∑ x, neutral ρ' x = 0 ∧
      gauss tail head electric' (neutral ρ') = gauss tail head electric (neutral ρ) :=
  ⟨sum_neutral hV ρ', gauss_neutral electric electric' ρ ρ' h⟩

end Background

/-- info: 'Extensors.Gauss.sum_inflow' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms sum_inflow

/-- info: 'Extensors.Gauss.sum_mul_inflow' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms sum_mul_inflow

/-- info: 'Extensors.Gauss.inflow_transpose_eq_zero' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms inflow_transpose_eq_zero

/-- info: 'Extensors.Gauss.midpoint_exact' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms midpoint_exact

/-- info: 'Extensors.Gauss.continuity' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms continuity

/-- info: 'Extensors.Gauss.total_charge' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms total_charge

/-- info: 'Extensors.Gauss.gauss_kick' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms gauss_kick

/-- info: 'Extensors.Gauss.gauss_damped' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms gauss_damped

/-- info: 'Extensors.Gauss.gauss_coupled' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms gauss_coupled

/-- info: 'Extensors.Gauss.sum_neutral' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms sum_neutral

/-- info: 'Extensors.Gauss.gauss_neutral' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms gauss_neutral

/-- info: 'Extensors.Gauss.neutral_background' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms neutral_background

end Extensors.Gauss
