import Mathlib.Algebra.Module.LinearMap.Defs
import Mathlib.Algebra.Module.Submodule.Defs
import Mathlib.Algebra.Order.Field.Basic
import Mathlib.LinearAlgebra.BilinearMap
import Mathlib.Tactic.LinearCombination
import Mathlib.Tactic.Linarith

namespace Extensors.Leapfrog

set_option autoImplicit false

section Invariants

variable {K S : Type} [CommRing K] [AddCommGroup S] [Module K S]
  (B : S →ₗ[K] S →ₗ[K] K) (rate : S →ₗ[K] S) (step : K)

def spatialStep (p : S × S) : S × S := (p.1 + step • rate p.2, p.2)

def temporalStep (p : S × S) : S × S := (p.1, p.2 + step • rate p.1)

def leapfrog (p : S × S) : S × S := temporalStep rate step (spatialStep rate step p)

def invariant (p : S × S) : K := B p.1 p.1 + B p.2 p.2 + step * B p.1 (rate p.2)

def before (p : S × S) : K := B p.1 (spatialStep rate step p).1 + B p.2 p.2

def after (p : S × S) : K :=
  B (leapfrog rate step p).1 (leapfrog rate step p).1 + B p.2 (leapfrog rate step p).2

def presymplectic (p q : S × S) : K := B p.1 (rate q.2) - B q.1 (rate p.2)

theorem leapfrog_mem (U W : Submodule K S) (hU : ∀ x ∈ U, rate x ∈ W) (hW : ∀ x ∈ W, rate x ∈ U)
    (p : S × S) (h1 : p.1 ∈ U) (h2 : p.2 ∈ W) :
    (leapfrog rate step p).1 ∈ U ∧ (leapfrog rate step p).2 ∈ W := by
  have hu : p.1 + step • rate p.2 ∈ U := U.add_mem h1 (U.smul_mem step (hW _ h2))
  exact ⟨hu, W.add_mem h2 (W.smul_mem step (hU _ hu))⟩

theorem invariant_eq_before (p : S × S) : invariant B rate step p = before B rate step p := by
  obtain ⟨u, v⟩ := p
  simp only [invariant, before, spatialStep, map_add, map_smul, smul_eq_mul]
  ring

variable (skew : ∀ x y, B x (rate y) = -B (rate x) y)
include skew

theorem before_eq_after (p : S × S) : before B rate step p = after B rate step p := by
  obtain ⟨u, v⟩ := p
  simp only [before, after, leapfrog, temporalStep, spatialStep, map_add, map_smul,
    LinearMap.add_apply, LinearMap.smul_apply, smul_eq_mul]
  linear_combination -step * skew v u - step ^ 2 * skew v (rate v)

private theorem temporal_invariant (u v : S) :
    B u u + B v (v + step • rate u) = invariant B rate step (u, v + step • rate u) := by
  simp only [invariant, map_add, map_smul, LinearMap.add_apply, LinearMap.smul_apply,
    smul_eq_mul]
  linear_combination -step * skew u v - step ^ 2 * skew u (rate u)

theorem after_eq_invariant (p : S × S) :
    after B rate step p = invariant B rate step (leapfrog rate step p) :=
  temporal_invariant B rate step skew (p.1 + step • rate p.2) p.2

theorem invariant_leapfrog (p : S × S) :
    invariant B rate step (leapfrog rate step p) = invariant B rate step p := by
  rw [← after_eq_invariant B rate step skew, ← before_eq_after B rate step skew,
    invariant_eq_before]

theorem invariant_iterate (k : ℕ) (p : S × S) :
    invariant B rate step ((leapfrog rate step)^[k] p) = invariant B rate step p := by
  induction k with
  | zero => rfl
  | succ k ih => rw [Function.iterate_succ_apply', invariant_leapfrog B rate step skew, ih]

omit skew in
theorem presymplectic_antisymm (p q : S × S) :
    presymplectic B rate p q = -presymplectic B rate q p := by
  simp only [presymplectic, neg_sub]

omit skew in
theorem presymplectic_self (p : S × S) : presymplectic B rate p p = 0 := sub_self _

variable (symm : ∀ x y, B x y = B y x)
include symm

omit skew in
theorem presymplectic_spatialStep (p q : S × S) :
    presymplectic B rate (spatialStep rate step p) (spatialStep rate step q) =
      presymplectic B rate p q := by
  obtain ⟨u, v⟩ := p
  obtain ⟨u', v'⟩ := q
  simp only [presymplectic, spatialStep, map_add, map_smul, LinearMap.add_apply,
    LinearMap.smul_apply, smul_eq_mul]
  linear_combination step * symm (rate v) (rate v')

theorem presymplectic_temporalStep (p q : S × S) :
    presymplectic B rate (temporalStep rate step p) (temporalStep rate step q) =
      presymplectic B rate p q := by
  obtain ⟨u, v⟩ := p
  obtain ⟨u', v'⟩ := q
  simp only [presymplectic, temporalStep, map_add, map_smul, smul_eq_mul]
  linear_combination step * skew u (rate u') - step * skew u' (rate u)
    - step * symm (rate u) (rate u')

theorem presymplectic_leapfrog (p q : S × S) :
    presymplectic B rate (leapfrog rate step p) (leapfrog rate step q) =
      presymplectic B rate p q := by
  rw [leapfrog, leapfrog, presymplectic_temporalStep B rate step skew symm,
    presymplectic_spatialStep B rate step symm]

theorem presymplectic_radical (nondeg : ∀ x, (∀ y, B x y = 0) → x = 0) (p : S × S) :
    (∀ q, presymplectic B rate p q = 0) ↔ rate p.1 = 0 ∧ rate p.2 = 0 := by
  obtain ⟨u, v⟩ := p
  constructor
  · intro h
    refine ⟨nondeg _ fun y => ?_, nondeg _ fun x => ?_⟩
    · have hy := h (0, y)
      simp only [presymplectic, LinearMap.map_zero, LinearMap.zero_apply, sub_zero] at hy
      rw [skew u y, neg_eq_zero] at hy
      exact hy
    · have hx := h (x, 0)
      simp only [presymplectic, LinearMap.map_zero, zero_sub, neg_eq_zero] at hx
      rw [symm]
      exact hx
  · rintro ⟨hu, hv⟩ q
    simp only [presymplectic] at hu hv ⊢
    rw [skew u q.2, hu, hv]
    simp

end Invariants

section Stability

variable {K S : Type} [Field K] [LinearOrder K] [IsStrictOrderedRing K]
  [AddCommGroup S] [Module K S]
  (B : S →ₗ[K] S →ₗ[K] K) (rate : S →ₗ[K] S) (step omega : K)
  (skew : ∀ x y, B x (rate y) = -B (rate x) y) (symm : ∀ x y, B x y = B y x)
include skew symm

theorem invariant_eq_squares (u v : S) (mode : rate (rate v) = -(omega ^ 2) • v) :
    invariant B rate step (u, v) =
      B (u + (step / 2) • rate v) (u + (step / 2) • rate v) +
        (1 - (step * omega) ^ 2 / 4) * B v v := by
  have key : B (rate v) (rate v) = omega ^ 2 * B v v := by
    have h := skew v (rate v)
    rw [mode, map_smul, smul_eq_mul] at h
    linear_combination h
  simp only [invariant, map_add, map_smul, LinearMap.add_apply, LinearMap.smul_apply,
    smul_eq_mul]
  linear_combination (step / 2) * symm u (rate v) - (step ^ 2 / 4) * key

theorem invariant_pos (pos : ∀ x, x ≠ 0 → 0 < B x x) (u v : S)
    (mode : rate (rate v) = -(omega ^ 2) • v) (homega : 0 ≤ omega) (hstep : |step| * omega < 2)
    (huv : (u, v) ≠ 0) : 0 < invariant B rate step (u, v) := by
  have nonneg : ∀ x, 0 ≤ B x x := fun x => by
    by_cases hx : x = 0
    · simp [hx]
    · exact (pos x hx).le
  have h0 : 0 ≤ |step| * omega := mul_nonneg (abs_nonneg step) homega
  have hsq : (step * omega) ^ 2 = (|step| * omega) ^ 2 := by rw [mul_pow, mul_pow, sq_abs]
  have hc : 0 < 1 - (step * omega) ^ 2 / 4 := by
    rw [hsq]
    nlinarith
  rw [invariant_eq_squares B rate step omega skew symm u v mode]
  by_cases hv : v = 0
  · subst hv
    have hu : u ≠ 0 := fun hu => huv (by rw [hu]; rfl)
    simpa using pos u hu
  · exact add_pos_of_nonneg_of_pos (nonneg _) (mul_pos hc (pos v hv))

theorem invariant_critical (v : S) (mode : rate (rate v) = -(omega ^ 2) • v) :
    invariant B rate step (-(step / 2) • rate v, v) =
      (1 - (step * omega) ^ 2 / 4) * B v v := by
  rw [invariant_eq_squares B rate step omega skew symm _ v mode]
  simp

theorem invariant_neg (v : S) (hv : 0 < B v v)
    (mode : rate (rate v) = -(omega ^ 2) • v) (hstep : 4 < (step * omega) ^ 2) :
    invariant B rate step (-(step / 2) • rate v, v) < 0 := by
  rw [invariant_critical B rate step omega skew symm v mode]
  exact mul_neg_of_neg_of_pos (by linarith) hv

theorem invariant_indefinite (v : S) (hv : 0 < B v v)
    (mode : rate (rate v) = -(omega ^ 2) • v) (hstep : 4 < (step * omega) ^ 2) :
    invariant B rate step (-(step / 2) • rate v, v) < 0 ∧ 0 < invariant B rate step (0, v) := by
  refine ⟨invariant_neg B rate step omega skew symm v hv mode hstep, ?_⟩
  simpa [invariant] using hv

theorem invariant_nonneg_of_eq (nonneg : ∀ x, 0 ≤ B x x) (u v : S)
    (mode : rate (rate v) = -(omega ^ 2) • v) (hcrit : (step * omega) ^ 2 = 4) :
    0 ≤ invariant B rate step (u, v) := by
  have hc : (1 : K) - 4 / 4 = 0 := by norm_num
  rw [invariant_eq_squares B rate step omega skew symm u v mode, hcrit, hc, zero_mul, add_zero]
  exact nonneg _

theorem invariant_eq_zero_iff_of_eq (pos : ∀ x, x ≠ 0 → 0 < B x x) (u v : S)
    (mode : rate (rate v) = -(omega ^ 2) • v) (hcrit : (step * omega) ^ 2 = 4) :
    invariant B rate step (u, v) = 0 ↔ u = -(step / 2) • rate v := by
  have hc : (1 : K) - 4 / 4 = 0 := by norm_num
  rw [invariant_eq_squares B rate step omega skew symm u v mode, hcrit, hc, zero_mul, add_zero]
  constructor
  · intro h
    by_contra hne
    have hw : u + (step / 2) • rate v ≠ 0 := fun e =>
      hne (by rw [neg_smul]; exact eq_neg_of_add_eq_zero_left e)
    exact (pos _ hw).ne' h
  · intro h
    rw [h, neg_smul, neg_add_cancel]
    simp

end Stability

/-- info: 'Extensors.Leapfrog.invariant_leapfrog' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms invariant_leapfrog

/-- info: 'Extensors.Leapfrog.invariant_iterate' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms invariant_iterate

/-- info: 'Extensors.Leapfrog.presymplectic_leapfrog' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms presymplectic_leapfrog

/-- info: 'Extensors.Leapfrog.presymplectic_radical' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms presymplectic_radical

/-- info: 'Extensors.Leapfrog.invariant_eq_squares' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms invariant_eq_squares

/-- info: 'Extensors.Leapfrog.invariant_pos' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms invariant_pos

/-- info: 'Extensors.Leapfrog.invariant_indefinite' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms invariant_indefinite

/-- info: 'Extensors.Leapfrog.invariant_eq_zero_iff_of_eq' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms invariant_eq_zero_iff_of_eq

end Extensors.Leapfrog
