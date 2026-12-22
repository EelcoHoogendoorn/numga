import Orientation
import Mathlib.LinearAlgebra.Matrix.ToLin

namespace Extensors.Propagation

open Module Extensors.Orientation
set_option autoImplicit false
noncomputable section

variable {K V : Type} [Field K] [AddCommGroup V] [Module K V] {n : ℕ}

theorem exists_det_neg_one (b : Basis (Fin n) K V) (hn : 0 < n) :
    ∃ f : V →ₗ[K] V, f.det = -1 := by
  refine ⟨Matrix.toLin b b (Matrix.diagonal fun i => if i = ⟨0, hn⟩ then -1 else 1), ?_⟩
  rw [LinearMap.det_toLin, Matrix.det_diagonal]
  simp

theorem one_ne_neg_one (h2 : (2 : K) ≠ 0) : (1 : E K V) ≠ -1 := by
  intro h
  have h3 : (1 : E K V) + 1 = 0 := by
    calc (1 : E K V) + 1 = 1 + -1 := by rw [← h]
      _ = 0 := add_neg_cancel 1
  rw [one_add_one_eq_two, ← map_ofNat (algebraMap K (E K V)) 2,
    ExteriorAlgebra.algebraMap_eq_zero_iff] at h3
  exact h2 h3

theorem reflect_one_injective (h2 : (2 : K) ≠ 0) (f : V →ₗ[K] V) :
    Function.Injective fun p => reflect f p (1 : E K V) := by
  have ne := one_ne_neg_one (V := V) h2
  have e : reflect f .extrinsic (1 : E K V) = 1 := map_one _
  have i : reflect f .intrinsic (1 : E K V) = -1 := congrArg Neg.neg (map_one _)
  intro p q h
  cases p <;> cases q <;> simp only [e, i] at h <;>
    first | rfl | exact absurd h ne | exact absurd h.symm ne

theorem wedge_unique_of (h2 : (2 : K) ≠ 0) (f : V →ₗ[K] V)
    (w : OrientationKind → OrientationKind → OrientationKind)
    (hw : ∀ p q (x y : E K V), reflect f (w p q) (x * y) = reflect f p x * reflect f q y) :
    w = OrientationKind.wedge := by
  funext p q
  apply reflect_one_injective h2 f
  have h := hw p q 1 1
  rw [← reflect_wedge, mul_one] at h
  exact h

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

theorem wedge_unique (h2 : (2 : K) ≠ 0) (b : Basis (Fin n) K V) (hn : 0 < n)
    (w : OrientationKind → OrientationKind → OrientationKind)
    (hw : ∀ f : V →ₗ[K] V, f.det = -1 → ∀ p q (x y : E K V),
      reflect f (w p q) (x * y) = reflect f p x * reflect f q y) :
    w = OrientationKind.wedge := by
  obtain ⟨f, hf⟩ := exists_det_neg_one b hn
  exact wedge_unique_of h2 f w (hw f hf)

theorem meet_unique (h2 : (2 : K) ≠ 0) (b : Basis (Fin n) K V) (hn : 0 < n)
    (m : OrientationKind → OrientationKind → OrientationKind)
    (hm : ∀ f : V →ₗ[K] V, f.det = -1 → ∀ p q (x y : E K V),
      reflect f (m p q) (meet b x y) = meet b (reflect f p x) (reflect f q y)) :
    m = OrientationKind.meet := by
  obtain ⟨f, hf⟩ := exists_det_neg_one b hn
  exact meet_unique_of h2 b f hf m (hm f hf)

theorem table_unique (h2 : (2 : K) ≠ 0) (b : Basis (Fin n) K V) (hn : 0 < n)
    (w m : OrientationKind → OrientationKind → OrientationKind)
    (hw : ∀ f : V →ₗ[K] V, f.det = -1 → ∀ p q (x y : E K V),
      reflect f (w p q) (x * y) = reflect f p x * reflect f q y)
    (hm : ∀ f : V →ₗ[K] V, f.det = -1 → ∀ p q (x y : E K V),
      reflect f (m p q) (meet b x y) = meet b (reflect f p x) (reflect f q y)) :
    w = OrientationKind.wedge ∧ m = OrientationKind.meet :=
  ⟨wedge_unique h2 b hn w hw, meet_unique h2 b hn m hm⟩

/-- info: 'Extensors.Propagation.exists_det_neg_one' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms exists_det_neg_one

/-- info: 'Extensors.Propagation.wedge_unique' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms wedge_unique

/-- info: 'Extensors.Propagation.meet_unique' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms meet_unique

/-- info: 'Extensors.Propagation.table_unique' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms table_unique

end
end Extensors.Propagation
