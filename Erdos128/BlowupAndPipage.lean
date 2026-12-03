import Erdos128.Basic

/-!
# Blow-Up Invariance and Exact Pipage Rounding for Erdős Problem #128

This module formalizes the two exact analytical bridges that lift any asymptotic
flag-algebra bound `β(W) ≤ β₀` to EVERY finite triangle-free graph `G` on `n ≥ 1`
vertices (with ZERO `n₀` threshold and ZERO rounding error, for both even and odd `n`):

1. **Balanced Blow-Up Invariance (`blowup_hasSparseHalfBound_iff`):**
   For any graph `G` and any `m ≥ 1`, the balanced `m`-blow-up `G[m]` is triangle-free
   if `G` is, has the exact same edge density `ρ(G[m]) = ρ(G)`, and satisfies
   `HasSparseHalfBound (blowup G m) β ↔ HasSparseHalfBound G β`.

2. **Exact Pipage Rounding (`pipage_rounding_exists_half_subset`):**
   For any finite graph `G` on `n` vertices (even OR odd) and any fractional half `μ`,
   there exists an actual vertex subset `S` of size `⌊n / 2⌋` (`Fintype.card V / 2`)
   whose induced edge count is at most `edgeWeight G μ`.
-/

open scoped BigOperators

namespace Erdos128

/-! ## Section 1: Balanced Blow-Up Invariance -/

/-- The balanced `m`-blow-up of a simple graph `G` on `V`, with vertex set `V × Fin m`. -/
def blowup {V : Type*} (G : SimpleGraph V) (m : ℕ) : SimpleGraph (V × Fin m) where
  Adj p q := G.Adj p.1 q.1
  symm := ⟨fun _ _ h => (G.adj_comm _ _).mp h⟩
  loopless := ⟨fun p h => G.loopless.irrefl p.1 h⟩

instance blowupDecidableRel {V : Type*} (G : SimpleGraph V) [DecidableRel G.Adj] (m : ℕ) :
    DecidableRel (blowup G m).Adj :=
  fun p q => inferInstanceAs (Decidable (G.Adj p.1 q.1))

/-- The balanced `m`-blow-up preserves triangle-freeness. -/
theorem blowup_triangle_free {V : Type*} {G : SimpleGraph V} (hG : TriangleFree G) (m : ℕ) :
    TriangleFree (blowup G m) := by
  intro p q r hpq hqr
  exact hG p.1 q.1 r.1 hpq hqr

/-- The balanced `m`-blow-up preserves edge density `ρ(G[m]) = ρ(G)` for every `m ≥ 1`. -/
theorem blowup_edgeDensity_eq {V : Type*} [Fintype V] (G : SimpleGraph V) [DecidableRel G.Adj]
    {m : ℕ} (hm : 0 < m) :
    edgeDensity (blowup G m) = edgeDensity G := by
  unfold edgeDensity
  have hm0 : (m : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (Nat.pos_iff_ne_zero.mp hm)
  have hcard : (Fintype.card (V × Fin m) : ℝ) = (Fintype.card V : ℝ) * (m : ℝ) := by
    simp [Fintype.card_prod, Fintype.card_fin]
  have hsum :
      (∑ p : V × Fin m, ∑ q : V × Fin m, if (blowup G m).Adj p q then (1 : ℝ) else 0) =
      ((m : ℝ) ^ 2) * (∑ u : V, ∑ v : V, if G.Adj u v then (1 : ℝ) else 0) := by
    calc
      (∑ p : V × Fin m, ∑ q : V × Fin m, if (blowup G m).Adj p q then (1 : ℝ) else 0)
        = ∑ p : V × Fin m, ∑ q : V × Fin m, if G.Adj p.1 q.1 then (1 : ℝ) else 0 := by
            refine Finset.sum_congr rfl fun p _ => Finset.sum_congr rfl fun q _ => ?_
            by_cases h : G.Adj p.1 q.1 <;> simp [blowup, h]
      _ = ∑ u : V, ∑ _i : Fin m, ∑ v : V, ∑ _j : Fin m, if G.Adj u v then (1 : ℝ) else 0 := by
            simp only [Fintype.sum_prod_type]
      _ = ∑ u : V, ∑ _i : Fin m, ∑ v : V, (m : ℝ) * (if G.Adj u v then (1 : ℝ) else 0) := by
            refine Finset.sum_congr rfl fun u _ => Finset.sum_congr rfl fun _ _ =>
              Finset.sum_congr rfl fun v _ => ?_
            simp [Finset.sum_const, Finset.card_univ, Fintype.card_fin]
      _ = ∑ u : V, (m : ℝ) * ∑ v : V, (m : ℝ) * (if G.Adj u v then (1 : ℝ) else 0) := by
            refine Finset.sum_congr rfl fun u _ => ?_
            simp [Finset.sum_const, Finset.card_univ, Fintype.card_fin]
      _ = ((m : ℝ) ^ 2) * (∑ u : V, ∑ v : V, if G.Adj u v then (1 : ℝ) else 0) := by
            rw [Finset.mul_sum]
            refine Finset.sum_congr rfl fun u _ => ?_
            rw [← Finset.mul_sum]
            ring
  rw [hcard, hsum]
  field_simp [hm0]

/-- Pullback of a fractional half `μ` from `G` to `G[m]`. -/
def pullbackHalf {V : Type*} (m : ℕ) (μ : V → ℝ) : V × Fin m → ℝ :=
  fun p => μ p.1

/-- Fiber-average projection of a fractional half `μb` from `G[m]` back to `G`. -/
noncomputable def projectHalf {V : Type*} (m : ℕ) (μb : V × Fin m → ℝ) : V → ℝ :=
  fun u => (∑ i : Fin m, μb (u, i)) / (m : ℝ)

theorem pullback_isFractionalHalf {V : Type*} [Fintype V] {m : ℕ} {μ : V → ℝ}
    (hμ : IsFractionalHalf μ) : IsFractionalHalf (pullbackHalf m μ) := by
  constructor
  · intro p; exact hμ.1 p.1
  · unfold pullbackHalf
    rw [Fintype.sum_prod_type]
    have h1 : (∑ u : V, ∑ _i : Fin m, μ u) = (m : ℝ) * ∑ u : V, μ u := by
      simp [Finset.sum_const, Finset.card_univ, Fintype.card_fin, Finset.mul_sum]
    rw [h1, hμ.2]
    simp [Fintype.card_prod, Fintype.card_fin]
    ring

theorem pullback_normEdgeWeight {V : Type*} [Fintype V] (G : SimpleGraph V) [DecidableRel G.Adj]
    {m : ℕ} (hm : 0 < m) (μ : V → ℝ) :
    normEdgeWeight (blowup G m) (pullbackHalf m μ) = normEdgeWeight G μ := by
  unfold normEdgeWeight edgeWeight pullbackHalf
  have hm0 : (m : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (Nat.pos_iff_ne_zero.mp hm)
  have hcard : (Fintype.card (V × Fin m) : ℝ) = (Fintype.card V : ℝ) * (m : ℝ) := by
    simp [Fintype.card_prod, Fintype.card_fin]
  have hsum :
      (∑ p : V × Fin m, ∑ q : V × Fin m, if (blowup G m).Adj p q then μ p.1 * μ q.1 else 0) =
      ((m : ℝ) ^ 2) * (∑ u : V, ∑ v : V, if G.Adj u v then μ u * μ v else 0) := by
    calc
      (∑ p : V × Fin m, ∑ q : V × Fin m, if (blowup G m).Adj p q then μ p.1 * μ q.1 else 0)
        = ∑ p : V × Fin m, ∑ q : V × Fin m, if G.Adj p.1 q.1 then μ p.1 * μ q.1 else 0 := by
            refine Finset.sum_congr rfl fun p _ => Finset.sum_congr rfl fun q _ => ?_
            by_cases h : G.Adj p.1 q.1 <;> simp [blowup, h]
      _ = ∑ u : V, ∑ _i : Fin m, ∑ v : V, ∑ _j : Fin m, if G.Adj u v then μ u * μ v else 0 := by
            simp only [Fintype.sum_prod_type]
      _ = ∑ u : V, (m : ℝ) * ∑ v : V, (m : ℝ) * (if G.Adj u v then μ u * μ v else 0) := by
            refine Finset.sum_congr rfl fun u _ => ?_
            simp [Finset.sum_const, Finset.card_univ, Fintype.card_fin]
      _ = ((m : ℝ) ^ 2) * (∑ u : V, ∑ v : V, if G.Adj u v then μ u * μ v else 0) := by
            rw [Finset.mul_sum]
            refine Finset.sum_congr rfl fun u _ => ?_
            rw [← Finset.mul_sum]
            ring
  rw [hcard, hsum]
  field_simp [hm0]

theorem project_isFractionalHalf {V : Type*} [Fintype V] {m : ℕ} (hm : 0 < m)
    {μb : V × Fin m → ℝ} (hμ : IsFractionalHalf μb) :
    IsFractionalHalf (projectHalf m μb) := by
  have hm_pos : (0 : ℝ) < (m : ℝ) := Nat.cast_pos.mpr hm
  have hm0 : (m : ℝ) ≠ 0 := ne_of_gt hm_pos
  constructor
  · intro u
    unfold projectHalf
    constructor
    · exact div_nonneg (Finset.sum_nonneg fun i _ => (hμ.1 (u, i)).1) (le_of_lt hm_pos)
    · rw [div_le_one hm_pos]
      calc
        ∑ i : Fin m, μb (u, i) ≤ ∑ _i : Fin m, (1 : ℝ) :=
          Finset.sum_le_sum fun i _ => (hμ.1 (u, i)).2
        _ = (m : ℝ) := by simp [Finset.sum_const, Finset.card_univ, Fintype.card_fin]
  · unfold projectHalf
    rw [← Finset.sum_div, ← Fintype.sum_prod_type, hμ.2]
    simp [Fintype.card_prod, Fintype.card_fin]
    field_simp [hm0]

theorem project_normEdgeWeight {V : Type*} [Fintype V] (G : SimpleGraph V) [DecidableRel G.Adj]
    {m : ℕ} (hm : 0 < m) (μb : V × Fin m → ℝ) :
    normEdgeWeight G (projectHalf m μb) = normEdgeWeight (blowup G m) μb := by
  unfold normEdgeWeight edgeWeight projectHalf
  have hm0 : (m : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (Nat.pos_iff_ne_zero.mp hm)
  have hcard : (Fintype.card (V × Fin m) : ℝ) = (Fintype.card V : ℝ) * (m : ℝ) := by
    simp [Fintype.card_prod, Fintype.card_fin]
  have hsum :
      (∑ u : V, ∑ v : V,
          if G.Adj u v then ((∑ i : Fin m, μb (u, i)) / (m : ℝ)) * ((∑ j : Fin m, μb (v, j)) / (m : ℝ)) else 0) =
      (∑ p : V × Fin m, ∑ q : V × Fin m, if (blowup G m).Adj p q then μb p * μb q else 0) / (m : ℝ) ^ 2 := by
    have hrew :
        (∑ p : V × Fin m, ∑ q : V × Fin m, if (blowup G m).Adj p q then μb p * μb q else 0) =
        ∑ u : V, ∑ i : Fin m, ∑ v : V, ∑ j : Fin m, if G.Adj u v then μb (u, i) * μb (v, j) else 0 := by
      calc
        (∑ p : V × Fin m, ∑ q : V × Fin m, if (blowup G m).Adj p q then μb p * μb q else 0)
          = ∑ p : V × Fin m, ∑ q : V × Fin m, if G.Adj p.1 q.1 then μb p * μb q else 0 := by
              refine Finset.sum_congr rfl fun p _ => Finset.sum_congr rfl fun q _ => ?_
              by_cases h : G.Adj p.1 q.1 <;> simp [blowup, h]
        _ = ∑ u : V, ∑ i : Fin m, ∑ v : V, ∑ j : Fin m, if G.Adj u v then μb (u, i) * μb (v, j) else 0 := by
              simp only [Fintype.sum_prod_type]
    rw [hrew, Finset.sum_div]
    refine Finset.sum_congr rfl fun u _ => ?_
    calc
      (∑ v : V, if G.Adj u v then ((∑ i : Fin m, μb (u, i)) / (m : ℝ)) * ((∑ j : Fin m, μb (v, j)) / (m : ℝ)) else 0)
        = ∑ v : V, (∑ i : Fin m, ∑ j : Fin m, if G.Adj u v then μb (u, i) * μb (v, j) else 0) / (m : ℝ) ^ 2 := by
            refine Finset.sum_congr rfl fun v _ => ?_
            by_cases huv : G.Adj u v
            · simp only [huv, ↓reduceIte]
              rw [← Finset.sum_mul_sum]
              field_simp [hm0]
            · simp [huv]
      _ = (∑ v : V, ∑ i : Fin m, ∑ j : Fin m, if G.Adj u v then μb (u, i) * μb (v, j) else 0) / (m : ℝ) ^ 2 := by
            rw [← Finset.sum_div]
      _ = (∑ i : Fin m, ∑ v : V, ∑ j : Fin m, if G.Adj u v then μb (u, i) * μb (v, j) else 0) / (m : ℝ) ^ 2 := by
            rw [Finset.sum_comm]
  rw [hcard, hsum]
  field_simp [hm0]

/-- **Balanced Blow-Up Invariance Theorem:**
For every finite graph `G` and every `m ≥ 1`, `G` admits a fractional half of normalized
edge weight at most `β` if and only if its balanced `m`-blow-up `G[m]` does. -/
theorem blowup_hasSparseHalfBound_iff {V : Type*} [Fintype V] (G : SimpleGraph V)
    [DecidableRel G.Adj] {m : ℕ} (hm : 0 < m) (β : ℝ) :
    HasSparseHalfBound (blowup G m) β ↔ HasSparseHalfBound G β := by
  constructor
  · rintro ⟨μb, hμb, hle⟩
    refine ⟨projectHalf m μb, project_isFractionalHalf hm hμb, ?_⟩
    rw [project_normEdgeWeight G hm μb]
    exact hle
  · rintro ⟨μ, hμ, hle⟩
    refine ⟨pullbackHalf m μ, pullback_isFractionalHalf hμ, ?_⟩
    rw [pullback_normEdgeWeight G hm μ]
    exact hle

/-! ## Section 2: Exact Pipage Rounding (All `n ≥ 1`, Even and Odd) -/

/-- Set of strictly fractional vertices (`0 < μ v < 1`) in a weighting `μ`. -/
noncomputable def fracSet {V : Type*} [Fintype V] (μ : V → ℝ) : Finset V :=
  Finset.univ.filter (fun v => 0 < μ v ∧ μ v < 1)

/-- One-step pipage perturbation moving mass `t` from `b` to `a`. -/
def pipagePerturb {V : Type*} [DecidableEq V] (μ : V → ℝ) (a b : V) (t : ℝ) : V → ℝ :=
  fun v => if v = a then μ a + t else if v = b then μ b - t else μ v

/-- Exact quadratic identity for one pipage perturbation along `a ≠ b`:
`edgeWeight G (pipagePerturb μ a b t) - edgeWeight G μ` is linear in `t` minus
`(if G.Adj a b then 1 else 0) * t^2` (concave in `t`, with `L` independent of `t`!). -/
theorem edgeWeight_pipagePerturb {V : Type*} [Fintype V] [DecidableEq V]
    (G : SimpleGraph V) [DecidableRel G.Adj] (μ : V → ℝ) {a b : V} (hab : a ≠ b) :
    ∃ L : ℝ, ∀ t : ℝ,
      edgeWeight G (pipagePerturb μ a b t) - edgeWeight G μ =
        t * L - (if G.Adj a b then (1 : ℝ) else 0) * t ^ 2 := by
  let La : ℝ := ∑ v : V, if G.Adj a v then μ v else 0
  let Lb : ℝ := ∑ v : V, if G.Adj b v then μ v else 0
  refine ⟨La - Lb, fun t => ?_⟩
  let δ : V → ℝ := fun v => (if v = a then t else 0) - (if v = b then t else 0)
  have hpert : ∀ v, pipagePerturb μ a b t v = μ v + δ v := by
    intro v
    unfold pipagePerturb
    by_cases hva : v = a
    · subst hva; simp [δ, hab]
    · by_cases hvb : v = b
      · subst hvb; simp [δ, hab.symm]; ring
      · simp [δ, hva, hvb]
  have hdiff :
      edgeWeight G (pipagePerturb μ a b t) - edgeWeight G μ =
        (1 / 2 : ℝ) * ∑ u : V, ∑ v : V,
          if G.Adj u v then (μ u * δ v + δ u * μ v + δ u * δ v) else 0 := by
    unfold edgeWeight
    rw [← mul_sub, ← Finset.sum_sub_distrib]
    congr 1
    refine Finset.sum_congr rfl fun u _ => ?_
    rw [← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun v _ => ?_
    by_cases huv : G.Adj u v
    · simp only [huv, ↓reduceIte, hpert]; ring
    · simp [huv]
  rw [hdiff]
  have hsplit :
      (∑ u : V, ∑ v : V, if G.Adj u v then (μ u * δ v + δ u * μ v + δ u * δ v) else 0) =
      (∑ u : V, ∑ v : V, if G.Adj u v then μ u * δ v else 0) +
      (∑ u : V, ∑ v : V, if G.Adj u v then δ u * μ v else 0) +
      (∑ u : V, ∑ v : V, if G.Adj u v then δ u * δ v else 0) := by
    have h1 : ∀ u v : V,
        (if G.Adj u v then (μ u * δ v + δ u * μ v + δ u * δ v) else 0) =
        ((if G.Adj u v then μ u * δ v else 0) + (if G.Adj u v then δ u * μ v else 0)) +
        (if G.Adj u v then δ u * δ v else 0) := by
      intro u v; by_cases h : G.Adj u v <;> simp [h]
    simp_rw [h1, Finset.sum_add_distrib]
  rw [hsplit]
  have hterm2 : (∑ u : V, ∑ v : V, if G.Adj u v then δ u * μ v else 0) = t * (La - Lb) := by
    have hrow : ∀ u : V,
        (∑ v : V, if G.Adj u v then δ u * μ v else 0) =
        δ u * (∑ v : V, if G.Adj u v then μ v else 0) := by
      intro u
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun v _ => ?_
      by_cases h : G.Adj u v <;> simp [h]
    simp_rw [hrow]
    have hδ : ∀ u : V,
        δ u * (∑ v : V, if G.Adj u v then μ v else 0) =
        (if u = a then t * (∑ v : V, if G.Adj u v then μ v else 0) else 0) -
        (if u = b then t * (∑ v : V, if G.Adj u v then μ v else 0) else 0) := by
      intro u
      dsimp only [δ]
      by_cases hua : u = a
      · subst hua; simp [hab]
      · by_cases hub : u = b
        · subst hub; simp [hab.symm]
        · simp [hua, hub]
    simp_rw [hδ]
    simp only [Finset.sum_sub_distrib, Finset.sum_ite_eq', Finset.mem_univ, ↓reduceIte]
    dsimp only [La, Lb]; ring
  have hterm1 : (∑ u : V, ∑ v : V, if G.Adj u v then μ u * δ v else 0) = t * (La - Lb) := by
    rw [Finset.sum_comm]
    have hsym : ∀ v u : V,
        (if G.Adj u v then μ u * δ v else 0) = (if G.Adj v u then δ v * μ u else 0) := by
      intro v u
      by_cases h : G.Adj u v
      · have h' : G.Adj v u := (G.adj_comm _ _).mp h
        simp [h, h', mul_comm]
      · have h' : ¬ G.Adj v u := fun hba => h ((G.adj_comm _ _).mp hba)
        simp [h, h']
    simp_rw [hsym]
    exact hterm2
  have hterm3 :
      (∑ u : V, ∑ v : V, if G.Adj u v then δ u * δ v else 0) =
      -(2 : ℝ) * (if G.Adj a b then (1 : ℝ) else 0) * t ^ 2 := by
    have hδu : ∀ u : V,
        (∑ v : V, if G.Adj u v then δ u * δ v else 0) =
        δ u * ((if G.Adj u a then t else 0) - (if G.Adj u b then t else 0)) := by
      intro u
      have h1 : ∀ v : V,
          (if G.Adj u v then δ u * δ v else 0) =
          (if v = a then (if G.Adj u v then δ u * t else 0) else 0) -
          (if v = b then (if G.Adj u v then δ u * t else 0) else 0) := by
        intro v
        dsimp only [δ]
        by_cases hva : v = a
        · subst hva; by_cases huv : G.Adj u v <;> simp [hab, huv]
        · by_cases hvb : v = b
          · subst hvb; by_cases huv : G.Adj u v <;> simp [hab.symm, huv]
          · simp [hva, hvb]
      simp_rw [h1]
      simp only [Finset.sum_sub_distrib, Finset.sum_ite_eq', Finset.mem_univ, ↓reduceIte]
      by_cases hua : G.Adj u a <;> by_cases hub : G.Adj u b <;> simp [hua, hub]
    simp_rw [hδu]
    have hsumu : ∀ u : V,
        δ u * ((if G.Adj u a then t else 0) - (if G.Adj u b then t else 0)) =
        (if u = a then t * ((if G.Adj u a then t else 0) - (if G.Adj u b then t else 0)) else 0) -
        (if u = b then t * ((if G.Adj u a then t else 0) - (if G.Adj u b then t else 0)) else 0) := by
      intro u
      dsimp only [δ]
      by_cases hua : u = a
      · subst hua; simp [hab]
      · by_cases hub : u = b
        · subst hub
          by_cases hua' : G.Adj u a <;> simp [hab.symm, hua']
        · simp [hua, hub]
    simp_rw [hsumu]
    simp only [Finset.sum_sub_distrib, Finset.sum_ite_eq', Finset.mem_univ, ↓reduceIte]
    have hnaa : ¬ G.Adj a a := G.loopless.irrefl a
    have hnbb : ¬ G.Adj b b := G.loopless.irrefl b
    by_cases hG : G.Adj a b
    · have hG' : G.Adj b a := (G.adj_comm _ _).mp hG
      simp only [hnaa, hnbb, hG, hG', ↓reduceIte]; ring
    · have hG' : ¬ G.Adj b a := fun h => hG ((G.adj_comm _ _).mp h)
      simp [hG, hG']
  rw [hterm1, hterm2, hterm3]
  ring

/-- **One-step pipage reduction:** Whenever at least two vertices are strictly fractional,
we can move mass along them without increasing `edgeWeight` and strictly reduce `fracSet.card`. -/
theorem pipage_step {V : Type*} [Fintype V] [DecidableEq V]
    (G : SimpleGraph V) [DecidableRel G.Adj] {μ : V → ℝ}
    (hμ : IsFractionalHalf μ) (hcard : 2 ≤ (fracSet μ).card) :
    ∃ μ' : V → ℝ, IsFractionalHalf μ' ∧ edgeWeight G μ' ≤ edgeWeight G μ ∧
      (fracSet μ').card < (fracSet μ).card := by
  obtain ⟨a, ha, b, hb, hab⟩ := Finset.one_lt_card.mp (Nat.lt_of_lt_of_le Nat.one_lt_two hcard)
  have ha' : 0 < μ a ∧ μ a < 1 := (Finset.mem_filter.mp ha).2
  have hb' : 0 < μ b ∧ μ b < 1 := (Finset.mem_filter.mp hb).2
  let t_lo : ℝ := max (-μ a) (μ b - 1)
  let t_hi : ℝ := min (1 - μ a) (μ b)
  have ht_lo_neg : t_lo < 0 := max_lt (by linarith) (by linarith)
  have ht_hi_pos : 0 < t_hi := lt_min (by linarith) (by linarith)
  obtain ⟨L, hL⟩ := edgeWeight_pipagePerturb G μ hab
  have hc_nonneg : (0 : ℝ) ≤ (if G.Adj a b then (1 : ℝ) else 0) := by
    by_cases h : G.Adj a b <;> simp [h]
  let t : ℝ := if 0 ≤ L then t_lo else t_hi
  have ht_bounds : t_lo ≤ t ∧ t ≤ t_hi := by
    by_cases h0 : 0 ≤ L
    · simp only [t, h0, ↓reduceIte]
      exact ⟨le_rfl, le_of_lt (lt_trans ht_lo_neg ht_hi_pos)⟩
    · simp only [t, h0, ↓reduceIte]
      exact ⟨le_of_lt (lt_trans ht_lo_neg ht_hi_pos), le_rfl⟩
  have hwt : edgeWeight G (pipagePerturb μ a b t) ≤ edgeWeight G μ := by
    have hdiff := hL t
    by_cases h0 : 0 ≤ L
    · have ht_eq : t = t_lo := if_pos h0
      rw [ht_eq] at hdiff ⊢
      have h1 : t_lo * L ≤ 0 := mul_nonpos_of_nonpos_of_nonneg (le_of_lt ht_lo_neg) h0
      have h2 : 0 ≤ (if G.Adj a b then (1 : ℝ) else 0) * t_lo ^ 2 := mul_nonneg hc_nonneg (sq_nonneg _)
      linarith
    · have ht_eq : t = t_hi := if_neg h0
      rw [ht_eq] at hdiff ⊢
      have hLneg : L < 0 := lt_of_not_ge h0
      have h1 : t_hi * L ≤ 0 := mul_nonpos_of_nonneg_of_nonpos (le_of_lt ht_hi_pos) (le_of_lt hLneg)
      have h2 : 0 ≤ (if G.Adj a b then (1 : ℝ) else 0) * t_hi ^ 2 := mul_nonneg hc_nonneg (sq_nonneg _)
      linarith
  have hhalf : IsFractionalHalf (pipagePerturb μ a b t) := by
    constructor
    · intro v
      unfold pipagePerturb
      by_cases hva : v = a
      · subst hva
        simp only [↓reduceIte]
        have h1 : -μ v ≤ t := le_trans (le_max_left _ _) ht_bounds.1
        have h2 : t ≤ 1 - μ v := le_trans ht_bounds.2 (min_le_left _ _)
        constructor <;> linarith
      · by_cases hvb : v = b
        · subst hvb
          simp only [hva, ↓reduceIte]
          have h1 : μ v - 1 ≤ t := le_trans (le_max_right _ _) ht_bounds.1
          have h2 : t ≤ μ v := le_trans ht_bounds.2 (min_le_right _ _)
          constructor <;> linarith
        · simp only [hva, hvb, ↓reduceIte]
          exact hμ.1 v
    · have hsum_eq : (∑ v : V, pipagePerturb μ a b t v) = ∑ v : V, μ v := by
        have hpt : ∀ v : V,
            pipagePerturb μ a b t v = μ v + (if v = a then t else 0) - (if v = b then t else 0) := by
          intro v; unfold pipagePerturb
          by_cases hva : v = a
          · subst hva; simp [hab]
          · by_cases hvb : v = b
            · subst hvb; simp [hab.symm]
            · simp [hva, hvb]
        simp_rw [hpt]
        simp only [Finset.sum_sub_distrib, Finset.sum_add_distrib,
          Finset.sum_ite_eq', Finset.mem_univ, ↓reduceIte]
        ring
      rw [hsum_eq, hμ.2]
  have hsub : fracSet (pipagePerturb μ a b t) ⊆ fracSet μ := by
    intro v hv
    have hv' := (Finset.mem_filter.mp hv).2
    refine Finset.mem_filter.mpr ⟨Finset.mem_univ v, ?_⟩
    by_cases hva : v = a
    · subst hva; exact ha'
    · by_cases hvb : v = b
      · subst hvb; exact hb'
      · unfold pipagePerturb at hv'
        simp only [hva, hvb, ↓reduceIte] at hv'
        exact hv'
  have hssub : fracSet (pipagePerturb μ a b t) ⊂ fracSet μ := by
    rw [Finset.ssubset_iff_subset_ne]
    refine ⟨hsub, ?_⟩
    intro heq
    have hma : a ∈ fracSet (pipagePerturb μ a b t) := heq ▸ ha
    have hmb : b ∈ fracSet (pipagePerturb μ a b t) := heq ▸ hb
    have hpa : 0 < μ a + t ∧ μ a + t < 1 := by
      have := (Finset.mem_filter.mp hma).2
      unfold pipagePerturb at this; simp only [↓reduceIte] at this; exact this
    have hpb : 0 < μ b - t ∧ μ b - t < 1 := by
      have := (Finset.mem_filter.mp hmb).2
      unfold pipagePerturb at this; simp only [hab.symm, ↓reduceIte] at this; exact this
    by_cases h0 : 0 ≤ L
    · have ht_eq : t = t_lo := if_pos h0
      rw [ht_eq] at hpa hpb
      rcases max_choice (-μ a) (μ b - 1) with hmax | hmax
      · dsimp only [t_lo] at hpa; rw [hmax] at hpa; linarith
      · dsimp only [t_lo] at hpb; rw [hmax] at hpb; linarith
    · have ht_eq : t = t_hi := if_neg h0
      rw [ht_eq] at hpa hpb
      rcases min_choice (1 - μ a) (μ b) with hmin | hmin
      · dsimp only [t_hi] at hpa; rw [hmin] at hpa; linarith
      · dsimp only [t_hi] at hpb; rw [hmin] at hpb; linarith
  exact ⟨pipagePerturb μ a b t, hhalf, hwt, Finset.card_lt_card hssub⟩

/-- Helper: reduce any fractional half to one with at most 1 strictly fractional vertex. -/
theorem pipage_reduce_to_at_most_one {V : Type*} [Fintype V] [DecidableEq V]
    (G : SimpleGraph V) [DecidableRel G.Adj] :
    ∀ k : ℕ, ∀ μ : V → ℝ, IsFractionalHalf μ → (fracSet μ).card ≤ k →
      ∃ μ' : V → ℝ, IsFractionalHalf μ' ∧ edgeWeight G μ' ≤ edgeWeight G μ ∧
        (fracSet μ').card ≤ 1 := by
  intro k
  induction k with
  | zero =>
    intro μ hμ hk
    exact ⟨μ, hμ, le_rfl, Nat.le_trans hk (Nat.zero_le 1)⟩
  | succ k ih =>
    intro μ hμ hk
    by_cases h1 : (fracSet μ).card ≤ 1
    · exact ⟨μ, hμ, le_rfl, h1⟩
    · have h2 : 2 ≤ (fracSet μ).card := by omega
      obtain ⟨μ₁, hμ₁, hw₁, hlt⟩ := pipage_step G hμ h2
      have hle_k : (fracSet μ₁).card ≤ k := by omega
      obtain ⟨μ₂, hμ₂, hw₂, hfinal⟩ := ih μ₁ hμ₁ hle_k
      exact ⟨μ₂, hμ₂, le_trans hw₂ hw₁, hfinal⟩

/-- **Exact Pipage Rounding Theorem (All `n ≥ 1`, Even and Odd):**
For every finite graph `G` on `V` and every fractional half `μ`, there exists a vertex
subset `S : Finset V` of exact cardinality `⌊|V| / 2⌋` (`Fintype.card V / 2`) whose
induced edge count is at most `edgeWeight G μ`.
In particular, `HasSparseHalfBound G β` immediately yields an actual `⌊n / 2⌋`-vertex
induced subgraph with at most `β * n^2` edges for EVERY `n ≥ 1` (zero rounding error!). -/
theorem pipage_rounding_exists_half_subset {V : Type*} [Fintype V] [DecidableEq V]
    (G : SimpleGraph V) [DecidableRel G.Adj] {μ : V → ℝ} (hμ : IsFractionalHalf μ) :
    ∃ S : Finset V, S.card = Fintype.card V / 2 ∧ inducedEdgeCount G S ≤ edgeWeight G μ := by
  obtain ⟨μ', hμ', hw', hle1⟩ := pipage_reduce_to_at_most_one G (fracSet μ).card μ hμ le_rfl
  let S : Finset V := Finset.univ.filter (fun v => μ' v = 1)
  have hpointwise : ∀ v : V, (if v ∈ S then (1 : ℝ) else 0) ≤ μ' v := by
    intro v
    by_cases hv : v ∈ S
    · have hv1 : μ' v = 1 := (Finset.mem_filter.mp hv).2
      simp [hv, hv1]
    · simp [hv, (hμ'.1 v).1]
  have hedge : inducedEdgeCount G S ≤ edgeWeight G μ' := by
    rw [← edgeWeight_indicator]
    unfold edgeWeight
    apply mul_le_mul_of_nonneg_left _ (by norm_num)
    refine Finset.sum_le_sum fun u _ => Finset.sum_le_sum fun v _ => ?_
    by_cases huv : G.Adj u v
    · simp only [huv, ↓reduceIte]
      have hu0 : (0 : ℝ) ≤ (if u ∈ S then (1 : ℝ) else 0) := by by_cases h : u ∈ S <;> simp [h]
      have hv0 : (0 : ℝ) ≤ (if v ∈ S then (1 : ℝ) else 0) := by by_cases h : v ∈ S <;> simp [h]
      exact mul_le_mul (hpointwise u) (hpointwise v) hv0 (le_trans hu0 (hpointwise u))
    · simp [huv]
  have hdisj : Disjoint S (fracSet μ') := by
    rw [Finset.disjoint_left]
    intro v hvS hvF
    have h1 : μ' v = 1 := (Finset.mem_filter.mp hvS).2
    have h2 : μ' v < 1 := (Finset.mem_filter.mp hvF).2.2
    linarith
  have hzero : ∀ v : V, v ∉ S → v ∉ fracSet μ' → μ' v = 0 := by
    intro v hvS hvF
    have hb := hμ'.1 v
    have hne1 : μ' v ≠ 1 := fun h => hvS (Finset.mem_filter.mpr ⟨Finset.mem_univ v, h⟩)
    have hlt1 : μ' v < 1 := lt_of_le_of_ne hb.2 hne1
    by_contra hne0
    have hpos : 0 < μ' v := lt_of_le_of_ne hb.1 (Ne.symm hne0)
    exact hvF (Finset.mem_filter.mpr ⟨Finset.mem_univ v, hpos, hlt1⟩)
  have hsum_split : (∑ v : V, μ' v) = (S.card : ℝ) + ∑ v ∈ fracSet μ', μ' v := by
    have h1 : (∑ v : V, μ' v) = ∑ v ∈ S ∪ fracSet μ', μ' v := by
      symm
      refine Finset.sum_subset (Finset.subset_univ _) fun v _ hvn => ?_
      rw [Finset.mem_union, not_or] at hvn
      exact hzero v hvn.1 hvn.2
    rw [h1, Finset.sum_union hdisj]
    congr 1
    calc
      ∑ v ∈ S, μ' v = ∑ _v ∈ S, (1 : ℝ) :=
        Finset.sum_congr rfl fun v hv => (Finset.mem_filter.mp hv).2
      _ = (S.card : ℝ) := by simp
  have hcard_eq : S.card = Fintype.card V / 2 := by
    have htot := hμ'.2
    rw [hsum_split] at htot
    rcases Nat.le_one_iff_eq_zero_or_eq_one.mp hle1 with h0 | h1
    · have hemp : fracSet μ' = ∅ := Finset.card_eq_zero.mp h0
      rw [hemp, Finset.sum_empty, add_zero] at htot
      have h2 : ((2 * S.card : ℕ) : ℝ) = (Fintype.card V : ℝ) := by
        push_cast; linarith
      have h2n : 2 * S.card = Fintype.card V := Nat.cast_injective h2
      omega
    · obtain ⟨v₀, hv₀⟩ := Finset.card_eq_one.mp h1
      have hv₀_mem : v₀ ∈ fracSet μ' := by rw [hv₀]; simp
      have hv₀_b : 0 < μ' v₀ ∧ μ' v₀ < 1 := (Finset.mem_filter.mp hv₀_mem).2
      rw [hv₀, Finset.sum_singleton] at htot
      have hlo_r : ((2 * S.card : ℕ) : ℝ) < (Fintype.card V : ℝ) := by
        push_cast; linarith
      have hhi_r : (Fintype.card V : ℝ) < ((2 * S.card + 2 : ℕ) : ℝ) := by
        push_cast; linarith
      have hlo : 2 * S.card < Fintype.card V := Nat.cast_lt.mp hlo_r
      have hhi : Fintype.card V < 2 * S.card + 2 := Nat.cast_lt.mp hhi_r
      omega
  exact ⟨S, hcard_eq, le_trans hedge hw'⟩

/-- Corollary: `HasSparseHalfBound G β` yields an actual `⌊|V|/2⌋`-vertex subset
with at most `β * |V|^2` induced edges for every finite graph `G`. -/
theorem exists_sparse_half_subset {V : Type*} [Fintype V] [DecidableEq V]
    (G : SimpleGraph V) [DecidableRel G.Adj] {β : ℝ} (h : HasSparseHalfBound G β) :
    ∃ S : Finset V, S.card = Fintype.card V / 2 ∧
      inducedEdgeCount G S ≤ β * (Fintype.card V : ℝ) ^ 2 := by
  obtain ⟨μ, hμ, hle⟩ := h
  obtain ⟨S, hcard, hedge⟩ := pipage_rounding_exists_half_subset G hμ
  refine ⟨S, hcard, ?_⟩
  by_cases hn : Fintype.card V = 0
  · have hS0 : S = ∅ := Finset.card_eq_zero.mp (by rw [hcard, hn])
    subst hS0
    simp [inducedEdgeCount, hn]
  · have hn_pos : (0 : ℝ) < (Fintype.card V : ℝ) ^ 2 := sq_pos_of_pos (Nat.cast_pos.mpr (Nat.pos_of_ne_zero hn))
    unfold normEdgeWeight at hle
    have hmul : edgeWeight G μ ≤ β * (Fintype.card V : ℝ) ^ 2 := (div_le_iff₀ hn_pos).mp hle
    exact le_trans hedge hmul

end Erdos128
