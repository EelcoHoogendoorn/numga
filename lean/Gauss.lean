import Mathlib.Algebra.BigOperators.Group.Finset.Sigma
import Mathlib.Algebra.BigOperators.Pi
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.Module.Pi
import Mathlib.LinearAlgebra.BilinearMap
import Mathlib.Tactic.Abel
import Mathlib.Tactic.LinearCombination

namespace Extensors.Gauss

set_option autoImplicit false

variable {K S V E F : Type} [CommRing K] [AddCommGroup S] [Module K S]
  [DecidableEq V] [Fintype E]

section Incidence

variable (tail head : E → V)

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

theorem inflow_apply (J : E → K) (x : V) :
    inflow tail head J x =
      ∑ e, ((if head e = x then J e else 0) - (if tail e = x then J e else 0)) := rfl

theorem sum_inflow [Fintype V] (J : E → K) : ∑ x, inflow tail head J x = 0 := by
  simp only [inflow_apply]
  rw [Finset.sum_comm]
  simp

theorem sum_mul_inflow [Fintype V] (φ : V → K) (J : E → K) :
    ∑ x, φ x * inflow tail head J x = ∑ e, coboundary tail head φ e * J e := by
  simp only [inflow_apply, Finset.mul_sum]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun e _ => ?_
  simp only [mul_sub, mul_ite, mul_zero, Finset.sum_sub_distrib, Finset.sum_ite_eq,
    Finset.mem_univ, if_true]
  change _ = (φ (head e) - φ (tail e)) * J e
  ring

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

section Matter

variable (B : S →ₗ[K] S →ₗ[K] K) (site : V → S →ₗ[K] S) (tail head : E → V)
  (hop hopAdj : E → S →ₗ[K] S) (onsite : S →ₗ[K] S)

structure Paired : Prop where
  symm : ∀ a b, B a b = B b a
  site_adjoint : ∀ x a b, B (site x a) b = B a (site x b)
  hop_adjoint : ∀ e a b, B (hop e a) b = B a (hopAdj e b)
  hop_head : ∀ e x a, site x (hop e a) = if head e = x then hop e a else 0
  hop_tail : ∀ e x a, hop e (site x a) = if tail e = x then hop e a else 0
  onsite_local : ∀ x a, B (site x (onsite a)) a = 0

def generator : S →ₗ[K] S := ∑ e, (hop e - hopAdj e) + onsite

def charge (q : K) (ψ : S) : V → K := fun x => q * B (site x ψ) ψ

def flux (m : S) : E → K := fun e => B (hop e m) m

def current (q : K) (m : S) : E → K := (2 * q) • flux B hop m

variable {B site tail head hop hopAdj onsite}

omit [Fintype E] in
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

theorem site_generator (hP : Paired B site tail head hop hopAdj onsite) (x : V) (m : S) :
    B (site x (generator hop hopAdj onsite m)) m = inflow tail head (flux B hop m) x := by
  rw [inflow_apply]
  simp only [generator, LinearMap.add_apply, LinearMap.sum_apply, map_add, map_sum]
  rw [hP.onsite_local, add_zero]
  exact Finset.sum_congr rfl fun e _ => site_flux hP e x m

omit [Fintype E] in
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

theorem total_charge [Fintype V] (hP : Paired B site tail head hop hopAdj onsite) (q step : K)
    (ψ ψ' mid : S) (hmid : mid + mid = ψ + ψ')
    (hstep : ψ' = ψ + step • generator hop hopAdj onsite mid) :
    ∑ x, charge B site q ψ' x = ∑ x, charge B site q ψ x := by
  have h := congrArg (fun ρ : V → K => ∑ x, ρ x) (continuity hP q step ψ ψ' mid hmid hstep)
  simp only [Pi.sub_apply, Pi.smul_apply, smul_eq_mul, Finset.sum_sub_distrib, ← Finset.mul_sum,
    sum_inflow, mul_zero] at h
  exact sub_eq_zero.mp h

end Matter

section Field

variable (tail head : E → V)

def kick (curlT : (F → K) →ₗ[K] (E → K)) (step : K) (electric : E → K) (magnetic : F → K)
    (J : E → K) : E → K :=
  electric + step • (curlT magnetic - J)

def gauss (electric : E → K) (ρ : V → K) : V → K := -inflow tail head electric - ρ

def damped (P : (E → K) → (E → K)) (damp electric : E → K) : E → K :=
  (electric - P electric) + P (damp * P electric)

variable {tail head}

theorem gauss_kick (curlT : (F → K) →ₗ[K] (E → K))
    (closed : ∀ b, inflow tail head (curlT b) = 0) (step : K) (electric J : E → K)
    (magnetic : F → K) (ρ ρ' : V → K) (hρ : ρ' - ρ = step • inflow tail head J) :
    gauss tail head (kick curlT step electric magnetic J) ρ' = gauss tail head electric ρ := by
  have hρ' : ρ' = ρ + step • inflow tail head J := by rw [← hρ, add_sub_cancel]
  simp only [gauss, kick, map_add, map_smul, map_sub, closed, hρ', zero_sub, smul_neg]
  abel

theorem sum_gauss [Fintype V] (electric : E → K) (ρ : V → K) :
    ∑ x, gauss tail head electric ρ x = -∑ x, ρ x := by
  simp only [gauss, Pi.sub_apply, Pi.neg_apply, Finset.sum_sub_distrib, Finset.sum_neg_distrib,
    sum_inflow, neg_zero, zero_sub]

theorem inflow_damped (P : (E → K) → (E → K)) (transverse : ∀ a, inflow tail head (P a) = 0)
    (damp electric : E → K) :
    inflow tail head (damped P damp electric) = inflow tail head electric := by
  simp only [damped, map_add, map_sub, transverse, sub_zero, add_zero]

theorem gauss_damped (P : (E → K) → (E → K)) (transverse : ∀ a, inflow tail head (P a) = 0)
    (damp electric : E → K) (ρ : V → K) :
    gauss tail head (damped P damp electric) ρ = gauss tail head electric ρ := by
  rw [gauss, inflow_damped P transverse, gauss]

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

section Background

variable {k : Type} [Field k] [Fintype V] (tail head : E → V)

def neutral (ρ : V → k) : V → k := fun x => ρ x - (Fintype.card V : k)⁻¹ * ∑ y, ρ y

omit [DecidableEq V] [Fintype E] in
theorem sum_neutral (hV : (Fintype.card V : k) ≠ 0) (ρ : V → k) : ∑ x, neutral ρ x = 0 := by
  simp only [neutral, Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
  rw [mul_inv_cancel_left₀ hV, sub_self]

variable {tail head}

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

theorem neutral_background (hV : (Fintype.card V : k) ≠ 0) (electric electric' : E → k)
    (ρ ρ' : V → k) (h : gauss tail head electric' ρ' = gauss tail head electric ρ) :
    ∑ x, neutral ρ' x = 0 ∧
      gauss tail head electric' (neutral ρ') = gauss tail head electric (neutral ρ) :=
  ⟨sum_neutral hV ρ', gauss_neutral electric electric' ρ ρ' h⟩

end Background

/-- info: 'Extensors.Gauss.sum_inflow' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms sum_inflow

/-- info: 'Extensors.Gauss.inflow_transpose_eq_zero' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms inflow_transpose_eq_zero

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

/-- info: 'Extensors.Gauss.gauss_neutral' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms gauss_neutral

/-- info: 'Extensors.Gauss.neutral_background' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms neutral_background

end Extensors.Gauss
