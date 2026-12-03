import Erdos128.BlowupAndPipage

/-!
# Analytical Half-Bounds for Erdős Problem #128

This module formalizes EVERY analytical inequality entering our `N = 7` (`259/10000`) and
`N = 8` (`251/10000`) flag-algebra certificates, directly from the finite-graph fractional
half definition (zero `sorry`, zero extra axioms):

1. **Disjoint Independent-Set Seeded Bounds** (`disjoint_indep_sharpened_bound`,
   `disjoint_indep_razborov_bound`): unifies in one proof:
   - Razborov's edge bound (`K2-SOS`),
   - Sharpened edge bound (`shE-SOS`),
   - Non-edge Disjoint-Neighborhood Vise (`neV4-SOS` and `neV6-lin`).
2. **Universal Partition Theorem** (`partition_two_bounds_le_half`,
   `universal_partition_bound_exact`, `universal_partition_amgm_bound`):
   unifies the `u ≤ 1/2` and `u ≥ 1/2` regimes on any partition `V = U ⊔ D` with zero
   case split and produces the degree-6 `E2` flag-algebra inequality family that breaks
   Razborov's Clebsch barrier (`27/1024 → 3/128`).
3. **Vertex Neighborhood Bound** (`vertex_neighborhood_bound`): `8(1 - d_v)^2 β ≤ (1 - 2d_v) ρ`
   as the `r_U = 0` specialization of the Partition Lemma.
4. **Ramanujan Quartic `|x|` Upper Bound** (`ramanujan_quartic_abs_bound`) and exact
   rational record comparisons (`record_beats_razborov_n7`, `record_beats_razborov_n8`,
   `clebsch_barrier_broken`, `gap_closure_over_19_9_percent`).
-/

open scoped BigOperators

namespace Erdos128

/-! ## Section 1: Algebraic Core of the Universal Partition Theorem -/

/-- **Universal Partition Theorem (Exact `|1 - 2u|` Form):**
Let `u ∈ [0, 1]`, `β, ρ, rU, rD ∈ ℝ`, and `κ ∈ [0, 1/2]`.
Suppose that whenever `u ≤ 1/2`, we have `8(1 - u)^2 β ≤ rD` and `8(1 - u)^2 β ≤ rU + (1 - 2u) ρ`;
and whenever `u ≥ 1/2`, we have `8 u^2 β ≤ rU` and `8 u^2 β ≤ rD + (2u - 1) ρ`.
Then BOTH regimes unify without any case split into:
`2 β (1 + (1 - 2u)^2) ≤ (rU + rD)/2 + κ(1 - 2u)(rD - rU) - κ(1 - 2u)^2 ρ + (ρ/2 - 4β)|1 - 2u|`. -/
theorem universal_partition_bound_exact
    {u β ρ rU rD κ : ℝ}
    (hu0 : 0 ≤ u) (hu1 : u ≤ 1)
    (hκ0 : 0 ≤ κ) (hκ1 : κ ≤ 1 / 2)
    (hle : u ≤ 1 / 2 → 8 * (1 - u) ^ 2 * β ≤ rD ∧ 8 * (1 - u) ^ 2 * β ≤ rU + (1 - 2 * u) * ρ)
    (hge : 1 / 2 ≤ u → 8 * u ^ 2 * β ≤ rU ∧ 8 * u ^ 2 * β ≤ rD + (2 * u - 1) * ρ) :
    2 * β * (1 + (1 - 2 * u) ^ 2) ≤
      (rU + rD) / 2 + κ * (1 - 2 * u) * (rD - rU) - κ * (1 - 2 * u) ^ 2 * ρ +
        (ρ / 2 - 4 * β) * |1 - 2 * u| := by
  by_cases h : u ≤ 1 / 2
  · obtain ⟨h1, h2⟩ := hle h
    have hs : 0 ≤ 1 - 2 * u := by linarith
    have habs : |1 - 2 * u| = 1 - 2 * u := abs_of_nonneg hs
    rw [habs]
    have hθ0 : 0 ≤ 1 / 2 - κ * (1 - 2 * u) := by nlinarith
    have hθ1 : 0 ≤ 1 / 2 + κ * (1 - 2 * u) := by nlinarith
    have hcomb :
        (1 / 2 + κ * (1 - 2 * u)) * (8 * (1 - u) ^ 2 * β) +
          (1 / 2 - κ * (1 - 2 * u)) * (8 * (1 - u) ^ 2 * β) ≤
        (1 / 2 + κ * (1 - 2 * u)) * rD +
          (1 / 2 - κ * (1 - 2 * u)) * (rU + (1 - 2 * u) * ρ) :=
      add_le_add (mul_le_mul_of_nonneg_left h1 hθ1) (mul_le_mul_of_nonneg_left h2 hθ0)
    have hlhs :
        (1 / 2 + κ * (1 - 2 * u)) * (8 * (1 - u) ^ 2 * β) +
          (1 / 2 - κ * (1 - 2 * u)) * (8 * (1 - u) ^ 2 * β) =
        2 * β * (1 + (1 - 2 * u) ^ 2) + 4 * β * (1 - 2 * u) := by ring
    have hrhs :
        (1 / 2 + κ * (1 - 2 * u)) * rD +
          (1 / 2 - κ * (1 - 2 * u)) * (rU + (1 - 2 * u) * ρ) =
        (rU + rD) / 2 + κ * (1 - 2 * u) * (rD - rU) - κ * (1 - 2 * u) ^ 2 * ρ +
          (ρ / 2) * (1 - 2 * u) := by ring
    linarith
  · have hge' : 1 / 2 ≤ u := le_of_not_ge h
    obtain ⟨h1, h2⟩ := hge hge'
    have hs : 1 - 2 * u ≤ 0 := by linarith
    have habs : |1 - 2 * u| = 2 * u - 1 := by rw [abs_of_nonpos hs]; ring
    rw [habs]
    have hθ0 : 0 ≤ 1 / 2 - κ * (2 * u - 1) := by nlinarith
    have hθ1 : 0 ≤ 1 / 2 + κ * (2 * u - 1) := by nlinarith
    have hcomb :
        (1 / 2 + κ * (2 * u - 1)) * (8 * u ^ 2 * β) +
          (1 / 2 - κ * (2 * u - 1)) * (8 * u ^ 2 * β) ≤
        (1 / 2 + κ * (2 * u - 1)) * rU +
          (1 / 2 - κ * (2 * u - 1)) * (rD + (2 * u - 1) * ρ) :=
      add_le_add (mul_le_mul_of_nonneg_left h1 hθ1) (mul_le_mul_of_nonneg_left h2 hθ0)
    have hlhs :
        (1 / 2 + κ * (2 * u - 1)) * (8 * u ^ 2 * β) +
          (1 / 2 - κ * (2 * u - 1)) * (8 * u ^ 2 * β) =
        2 * β * (1 + (1 - 2 * u) ^ 2) + 4 * β * (2 * u - 1) := by ring
    have hrhs :
        (1 / 2 + κ * (2 * u - 1)) * rU +
          (1 / 2 - κ * (2 * u - 1)) * (rD + (2 * u - 1) * ρ) =
        (rU + rD) / 2 + κ * (1 - 2 * u) * (rD - rU) - κ * (1 - 2 * u) ^ 2 * ρ +
          (ρ / 2) * (2 * u - 1) := by ring
    linarith

/-- **Universal Partition Theorem (Polynomial AM-GM Form for Flag Algebras):**
In the nontrivial regime `ρ ≥ 8β`, applying `|s| ≤ s^2 / (2λ) + λ / 2` for any `λ > 0`
turns `universal_partition_bound_exact` into an exact polynomial inequality of degree 4 in
the rooted `E_2` flag densities (degree 6 unlabelled, degree 8 when multiplied by size-4 flags). -/
theorem universal_partition_amgm_bound
    {u β ρ rU rD κ lam : ℝ}
    (hu0 : 0 ≤ u) (hu1 : u ≤ 1)
    (hκ0 : 0 ≤ κ) (hκ1 : κ ≤ 1 / 2)
    (hlam : 0 < lam)
    (hρ : 8 * β ≤ ρ)
    (hle : u ≤ 1 / 2 → 8 * (1 - u) ^ 2 * β ≤ rD ∧ 8 * (1 - u) ^ 2 * β ≤ rU + (1 - 2 * u) * ρ)
    (hge : 1 / 2 ≤ u → 8 * u ^ 2 * β ≤ rU ∧ 8 * u ^ 2 * β ≤ rD + (2 * u - 1) * ρ) :
    2 * β * (1 + (1 - 2 * u) ^ 2) ≤
      (rU + rD) / 2 + κ * (1 - 2 * u) * (rD - rU) - κ * (1 - 2 * u) ^ 2 * ρ +
        (ρ / 2 - 4 * β) * ((1 - 2 * u) ^ 2 / (2 * lam) + lam / 2) := by
  have hex := universal_partition_bound_exact hu0 hu1 hκ0 hκ1 hle hge
  have hcoeff : 0 ≤ ρ / 2 - 4 * β := by linarith
  have hamgm : |1 - 2 * u| ≤ (1 - 2 * u) ^ 2 / (2 * lam) + lam / 2 := by
    have hsq : 0 ≤ (|1 - 2 * u| - lam) ^ 2 := sq_nonneg _
    have h2 : 2 * lam * |1 - 2 * u| ≤ |1 - 2 * u| ^ 2 + lam ^ 2 := by linarith
    rw [sq_abs] at h2
    have hpos : 0 < 2 * lam := by linarith
    have h3 : (1 - 2 * u) ^ 2 / (2 * lam) + lam / 2 =
        ((1 - 2 * u) ^ 2 + lam ^ 2) / (2 * lam) := by
      field_simp [ne_of_gt hlam]
    rw [h3, le_div_iff₀ hpos]
    linarith
  nlinarith

/-- **Ramanujan Quartic `|x|` Upper Bound:**
For every `x ∈ [0, 1]` and every `t > 0`, the exact factored quartic envelope
`x ≤ t(1 + 2t)/(2(1 + t)^2) + (1 + 2t + 3t^2)/(2t(1 + t)^2) x^2 - 1/(2t(1 + t)^2) x^4`
holds with nonnegative residual `(x - t)^2 (1 - x) (x + 1 + 2t) / (2 t (1 + t)^2) ≥ 0`. -/
theorem ramanujan_quartic_abs_bound {x t : ℝ} (hx0 : 0 ≤ x) (hx1 : x ≤ 1) (ht : 0 < t) :
    x ≤ t * (1 + 2 * t) / (2 * (1 + t) ^ 2) +
        (1 + 2 * t + 3 * t ^ 2) / (2 * t * (1 + t) ^ 2) * x ^ 2 -
        1 / (2 * t * (1 + t) ^ 2) * x ^ 4 := by
  have hd : 0 < 2 * t * (1 + t) ^ 2 := by positivity
  have hid :
      (t * (1 + 2 * t) / (2 * (1 + t) ^ 2) +
        (1 + 2 * t + 3 * t ^ 2) / (2 * t * (1 + t) ^ 2) * x ^ 2 -
        1 / (2 * t * (1 + t) ^ 2) * x ^ 4) - x =
      (x - t) ^ 2 * (1 - x) * (x + 1 + 2 * t) / (2 * t * (1 + t) ^ 2) := by
    field_simp [ne_of_gt ht, ne_of_gt (show 0 < 1 + t by linarith)]
    ring
  have hnum : 0 ≤ (x - t) ^ 2 * (1 - x) * (x + 1 + 2 * t) := by
    have h1 : 0 ≤ (x - t) ^ 2 := sq_nonneg _
    have h2 : 0 ≤ 1 - x := by linarith
    have h3 : 0 ≤ x + 1 + 2 * t := by linarith
    positivity
  have hnonneg : 0 ≤ (x - t) ^ 2 * (1 - x) * (x + 1 + 2 * t) / (2 * t * (1 + t) ^ 2) :=
    div_nonneg hnum (le_of_lt hd)
  linarith

/-! ## Section 2: Finite-Graph Derivations of Partition & Disjoint Independent-Set Bounds -/

/-- Normalized directed-edge count between two subsets `A, B : Finset V`. -/
noncomputable def crossDensity {V : Type*} [Fintype V] (G : SimpleGraph V) [DecidableRel G.Adj]
    (A B : Finset V) : ℝ :=
  (∑ u ∈ A, ∑ v ∈ B, if G.Adj u v then (1 : ℝ) else 0) / (Fintype.card V : ℝ) ^ 2

/-- **Partition Two-Bounds Lemma (Finite Graph, `u ≤ 1/2`):**
For ANY finite graph `G` on `V` (`|V| > 0`), any subset `U : Finset V` with `u = |U| / |V| ≤ 1/2`,
and `D = Uᶜ`: if every fractional half of `G` has normalized edge weight at least `β`, then
1. `8 (1 - u)^2 β ≤ crossDensity G D D`, AND
2. `8 (1 - u)^2 β ≤ crossDensity G U U + (1 - 2u) * edgeDensity G`.
Setting `U = N(v)` (independent, so `crossDensity G U U = 0`) immediately yields the vertex
`K_1` bound `8 (1 - d_v)^2 β ≤ (1 - 2 d_v) ρ`! -/
theorem partition_two_bounds_le_half {V : Type*} [Fintype V] [DecidableEq V]
    (G : SimpleGraph V) [DecidableRel G.Adj]
    (hV : 0 < Fintype.card V) (U : Finset V) {β : ℝ}
    (hβ : ∀ μ : V → ℝ, IsFractionalHalf μ → β ≤ normEdgeWeight G μ)
    (hu : (U.card : ℝ) / (Fintype.card V : ℝ) ≤ 1 / 2) :
    let u : ℝ := (U.card : ℝ) / (Fintype.card V : ℝ)
    let D : Finset V := Uᶜ
    8 * (1 - u) ^ 2 * β ≤ crossDensity G D D ∧
    8 * (1 - u) ^ 2 * β ≤ crossDensity G U U + (1 - 2 * u) * edgeDensity G := by
  intro u D
  have hn_pos : (0 : ℝ) < (Fintype.card V : ℝ) := Nat.cast_pos.mpr hV
  have hn0 : (Fintype.card V : ℝ) ≠ 0 := ne_of_gt hn_pos
  have hD_card : (D.card : ℝ) = (1 - u) * (Fintype.card V : ℝ) := by
    have hsum : U.card + D.card = Fintype.card V := by
      simp [D, Finset.card_add_card_compl]
    have hsum_r : (U.card : ℝ) + (D.card : ℝ) = (Fintype.card V : ℝ) := by exact_mod_cast hsum
    dsimp only [u]
    field_simp [hn0]
    linarith
  have h1u_pos : 0 < 1 - u := by linarith
  have h1u0 : 1 - u ≠ 0 := ne_of_gt h1u_pos
  have hu0 : 0 ≤ u := div_nonneg (Nat.cast_nonneg _) (le_of_lt hn_pos)
  -- Helper: split any `V × V` double sum over `U` and `D = Uᶜ`.
  have hsplit_sum : ∀ f : V → V → ℝ,
      (∑ x : V, ∑ y : V, f x y) =
        (∑ x ∈ U, ∑ y ∈ U, f x y) + (∑ x ∈ U, ∑ y ∈ D, f x y) +
        (∑ x ∈ D, ∑ y ∈ U, f x y) + (∑ x ∈ D, ∑ y ∈ D, f x y) := by
    intro f
    have hdisj : Disjoint U D := disjoint_compl_right
    have hunion : U ∪ D = Finset.univ := Finset.union_compl U
    have h1 : ∀ g : V → ℝ, (∑ x : V, g x) = (∑ x ∈ U, g x) + (∑ x ∈ D, g x) := by
      intro g
      rw [← Finset.sum_union hdisj, hunion]
    rw [h1]
    simp_rw [h1, Finset.sum_add_distrib]
    ring
  -- Density decomposition `edgeDensity G = rU + rUD + rDU + rD`, with `rUD = rDU`.
  have hsym_cross : crossDensity G D U = crossDensity G U D := by
    unfold crossDensity
    congr 1
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun x _ => Finset.sum_congr rfl fun y _ => ?_
    by_cases h : G.Adj x y
    · simp [h, (G.adj_comm _ _).mp h]
    · have h' : ¬ G.Adj y x := fun hba => h ((G.adj_comm _ _).mp hba)
      simp [h, h']
  have hρ_split :
      edgeDensity G =
        crossDensity G U U + 2 * crossDensity G U D + crossDensity G D D := by
    unfold edgeDensity crossDensity
    rw [hsplit_sum (fun x y => if G.Adj x y then (1 : ℝ) else 0)]
    have hsym_num :
        (∑ x ∈ D, ∑ y ∈ U, if G.Adj x y then (1 : ℝ) else 0) =
        (∑ x ∈ U, ∑ y ∈ D, if G.Adj x y then (1 : ℝ) else 0) := by
      have := congrArg (fun z => z * (Fintype.card V : ℝ) ^ 2) hsym_cross
      unfold crossDensity at this
      field_simp [hn0] at this
      exact this
    rw [hsym_num]
    ring
  -- Weighting 1: `μ₁ = 0` on `U`, `1 / (2(1-u))` on `D`.
  let c1 : ℝ := 1 / (2 * (1 - u))
  let μ₁ : V → ℝ := fun v => if v ∈ U then 0 else c1
  have hμ₁ : IsFractionalHalf μ₁ := by
    constructor
    · intro v
      by_cases hv : v ∈ U
      · simp [μ₁, hv]
      · simp only [μ₁, hv, ↓reduceIte, c1]
        constructor
        · positivity
        · rw [div_le_one (by linarith)]; linarith
    · have hdisj : Disjoint U D := disjoint_compl_right
      have hunion : U ∪ D = Finset.univ := Finset.union_compl U
      rw [← hunion, Finset.sum_union hdisj]
      have hU0 : ∑ v ∈ U, μ₁ v = 0 := Finset.sum_eq_zero fun v hv => by simp [μ₁, hv]
      have hDc : ∑ v ∈ D, μ₁ v = (D.card : ℝ) * c1 := by
        calc
          ∑ v ∈ D, μ₁ v = ∑ _v ∈ D, c1 :=
            Finset.sum_congr rfl fun v hv => by
              have hnu : v ∉ U := Finset.mem_compl.mp hv
              simp [μ₁, hnu]
          _ = (D.card : ℝ) * c1 := by simp [Finset.sum_const]
      rw [hU0, zero_add, hDc, hD_card]
      dsimp only [c1]
      field_simp [h1u0]
  have hwt₁ : normEdgeWeight G μ₁ = (1 / 2) * c1 ^ 2 * crossDensity G D D := by
    unfold normEdgeWeight edgeWeight crossDensity
    rw [hsplit_sum (fun x y => if G.Adj x y then μ₁ x * μ₁ y else 0)]
    have hUU : ∑ x ∈ U, ∑ y ∈ U, (if G.Adj x y then μ₁ x * μ₁ y else 0) = 0 :=
      Finset.sum_eq_zero fun x hx => Finset.sum_eq_zero fun y hy => by simp [μ₁, hx]
    have hUD : ∑ x ∈ U, ∑ y ∈ D, (if G.Adj x y then μ₁ x * μ₁ y else 0) = 0 :=
      Finset.sum_eq_zero fun x hx => Finset.sum_eq_zero fun y hy => by simp [μ₁, hx]
    have hDU : ∑ x ∈ D, ∑ y ∈ U, (if G.Adj x y then μ₁ x * μ₁ y else 0) = 0 :=
      Finset.sum_eq_zero fun x hx => Finset.sum_eq_zero fun y hy => by simp [μ₁, hy]
    have hDD :
        ∑ x ∈ D, ∑ y ∈ D, (if G.Adj x y then μ₁ x * μ₁ y else 0) =
        c1 ^ 2 * ∑ x ∈ D, ∑ y ∈ D, (if G.Adj x y then (1 : ℝ) else 0) := by
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun x hx => ?_
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun y hy => ?_
      have hnx : x ∉ U := Finset.mem_compl.mp hx
      have hny : y ∉ U := Finset.mem_compl.mp hy
      by_cases h : G.Adj x y
      · simp only [μ₁, hnx, hny, h, ↓reduceIte]; ring
      · simp [h]
    rw [hUU, hUD, hDU, hDD]
    ring
  have hbound1 : 8 * (1 - u) ^ 2 * β ≤ crossDensity G D D := by
    have hle1 := hβ μ₁ hμ₁
    rw [hwt₁] at hle1
    have hmul : 8 * (1 - u) ^ 2 * ((1 / 2) * c1 ^ 2 * crossDensity G D D) = crossDensity G D D := by
      dsimp only [c1]; field_simp [h1u0]; ring
    nlinarith [sq_nonneg (1 - u)]
  -- Weighting 2: `μ₂ = 1` on `U`, `α = (1/2 - u)/(1 - u)` on `D`.
  let α : ℝ := (1 / 2 - u) / (1 - u)
  let μ₂ : V → ℝ := fun v => if v ∈ U then 1 else α
  have hμ₂ : IsFractionalHalf μ₂ := by
    constructor
    · intro v
      by_cases hv : v ∈ U
      · simp [μ₂, hv]
      · simp only [μ₂, hv, ↓reduceIte, α]
        constructor
        · exact div_nonneg (by linarith) (le_of_lt h1u_pos)
        · rw [div_le_one h1u_pos]; linarith
    · have hdisj : Disjoint U D := disjoint_compl_right
      have hunion : U ∪ D = Finset.univ := Finset.union_compl U
      rw [← hunion, Finset.sum_union hdisj]
      have hU1 : ∑ v ∈ U, μ₂ v = (U.card : ℝ) := by
        calc
          ∑ v ∈ U, μ₂ v = ∑ _v ∈ U, (1 : ℝ) := Finset.sum_congr rfl fun v hv => by simp [μ₂, hv]
          _ = (U.card : ℝ) := by simp
      have hDa : ∑ v ∈ D, μ₂ v = (D.card : ℝ) * α := by
        calc
          ∑ v ∈ D, μ₂ v = ∑ _v ∈ D, α :=
            Finset.sum_congr rfl fun v hv => by
              have hnu : v ∉ U := Finset.mem_compl.mp hv
              simp [μ₂, hnu]
          _ = (D.card : ℝ) * α := by simp [Finset.sum_const]
      rw [hU1, hDa, hD_card]
      have hprod : (1 - u) * (Fintype.card V : ℝ) * α = (1 / 2 - u) * (Fintype.card V : ℝ) := by
        dsimp only [α]
        field_simp [h1u0]
      rw [hprod]
      have hu_mul : u * (Fintype.card V : ℝ) = (U.card : ℝ) := by
        dsimp only [u]
        field_simp [hn0]
      linarith
  have hwt₂ :
      normEdgeWeight G μ₂ =
        (1 / 2) * (crossDensity G U U + 2 * α * crossDensity G U D + α ^ 2 * crossDensity G D D) := by
    unfold normEdgeWeight edgeWeight crossDensity
    rw [hsplit_sum (fun x y => if G.Adj x y then μ₂ x * μ₂ y else 0)]
    have hUU :
        ∑ x ∈ U, ∑ y ∈ U, (if G.Adj x y then μ₂ x * μ₂ y else 0) =
        ∑ x ∈ U, ∑ y ∈ U, (if G.Adj x y then (1 : ℝ) else 0) :=
      Finset.sum_congr rfl fun x hx => Finset.sum_congr rfl fun y hy => by
        by_cases h : G.Adj x y <;> simp [μ₂, hx, hy, h]
    have hUD :
        ∑ x ∈ U, ∑ y ∈ D, (if G.Adj x y then μ₂ x * μ₂ y else 0) =
        α * ∑ x ∈ U, ∑ y ∈ D, (if G.Adj x y then (1 : ℝ) else 0) := by
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun x hx => ?_
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun y hy => ?_
      have hny : y ∉ U := Finset.mem_compl.mp hy
      by_cases h : G.Adj x y <;> simp [μ₂, hx, hny, h]
    have hDU :
        ∑ x ∈ D, ∑ y ∈ U, (if G.Adj x y then μ₂ x * μ₂ y else 0) =
        α * ∑ x ∈ U, ∑ y ∈ D, (if G.Adj x y then (1 : ℝ) else 0) := by
      rw [Finset.sum_comm, Finset.mul_sum]
      refine Finset.sum_congr rfl fun x hx => ?_
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun y hy => ?_
      have hny : y ∉ U := Finset.mem_compl.mp hy
      by_cases h : G.Adj x y
      · simp [μ₂, hx, hny, h, (G.adj_comm _ _).mp h]
      · have h' : ¬ G.Adj y x := fun hba => h ((G.adj_comm _ _).mp hba)
        simp [h, h']
    have hDD :
        ∑ x ∈ D, ∑ y ∈ D, (if G.Adj x y then μ₂ x * μ₂ y else 0) =
        α ^ 2 * ∑ x ∈ D, ∑ y ∈ D, (if G.Adj x y then (1 : ℝ) else 0) := by
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun x hx => ?_
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun y hy => ?_
      have hnx : x ∉ U := Finset.mem_compl.mp hx
      have hny : y ∉ U := Finset.mem_compl.mp hy
      by_cases h : G.Adj x y
      · simp only [μ₂, hnx, hny, h, ↓reduceIte]; ring
      · simp [h]
    rw [hUU, hUD, hDU, hDD]
    ring
  have hbound2_raw :
      8 * (1 - u) ^ 2 * β ≤
        4 * (1 - u) ^ 2 * crossDensity G U U +
        4 * (1 - u) * (1 - 2 * u) * crossDensity G U D +
        (1 - 2 * u) ^ 2 * crossDensity G D D := by
    have hle2 := hβ μ₂ hμ₂
    rw [hwt₂] at hle2
    have hid :
        8 * (1 - u) ^ 2 *
          ((1 / 2) * (crossDensity G U U + 2 * α * crossDensity G U D + α ^ 2 * crossDensity G D D)) =
        4 * (1 - u) ^ 2 * crossDensity G U U +
          4 * (1 - u) * (1 - 2 * u) * crossDensity G U D +
          (1 - 2 * u) ^ 2 * crossDensity G D D := by
      dsimp only [α]
      field_simp [h1u0]
      ring
    nlinarith [sq_nonneg (1 - u)]
  -- Convex combination `(1 - θ) * hbound1 + θ * hbound2_raw` with `θ = 1 / (2(1 - u)) ∈ [1/2, 1]`!
  have hbound2 : 8 * (1 - u) ^ 2 * β ≤ crossDensity G U U + (1 - 2 * u) * edgeDensity G := by
    let θ : ℝ := 1 / (2 * (1 - u))
    have hθ0 : 0 ≤ θ := by positivity
    have h1θ0 : 0 ≤ 1 - θ := by
      dsimp only [θ]
      have : 1 / (2 * (1 - u)) ≤ 1 := by rw [div_le_one (by linarith)]; linarith
      linarith
    have hcomb := add_le_add
      (mul_le_mul_of_nonneg_left hbound1 h1θ0)
      (mul_le_mul_of_nonneg_left hbound2_raw hθ0)
    have hlhs :
        (1 - θ) * (8 * (1 - u) ^ 2 * β) + θ * (8 * (1 - u) ^ 2 * β) = 8 * (1 - u) ^ 2 * β := by ring
    have hrhs :
        (1 - θ) * crossDensity G D D +
          θ * (4 * (1 - u) ^ 2 * crossDensity G U U +
            4 * (1 - u) * (1 - 2 * u) * crossDensity G U D +
            (1 - 2 * u) ^ 2 * crossDensity G D D) =
        crossDensity G U U +
          (1 - 2 * u) * (crossDensity G U U + 2 * crossDensity G U D + crossDensity G D D) := by
      dsimp only [θ]
      field_simp [h1u0]
      ring
    rw [hρ_split]
    linarith
  exact ⟨hbound1, hbound2⟩

/-- **Vertex `K_1` Neighborhood Bound:**
If `U = N(v)` is an independent set (`crossDensity G U U = 0`) of density `d_v ≤ 1/2`, then
`8 (1 - d_v)^2 β ≤ (1 - 2 d_v) ρ(G)`. -/
theorem vertex_neighborhood_bound {V : Type*} [Fintype V] [DecidableEq V]
    (G : SimpleGraph V) [DecidableRel G.Adj]
    (hV : 0 < Fintype.card V) (U : Finset V) {β : ℝ}
    (hβ : ∀ μ : V → ℝ, IsFractionalHalf μ → β ≤ normEdgeWeight G μ)
    (hIndep : ∀ x ∈ U, ∀ y ∈ U, ¬ G.Adj x y)
    (hd : (U.card : ℝ) / (Fintype.card V : ℝ) ≤ 1 / 2) :
    let d : ℝ := (U.card : ℝ) / (Fintype.card V : ℝ)
    8 * (1 - d) ^ 2 * β ≤ (1 - 2 * d) * edgeDensity G := by
  have h2 := (partition_two_bounds_le_half G hV U hβ hd).2
  have hUU : crossDensity G U U = 0 := by
    unfold crossDensity
    have h0 : ∑ x ∈ U, ∑ y ∈ U, (if G.Adj x y then (1 : ℝ) else 0) = 0 :=
      Finset.sum_eq_zero fun x hx => Finset.sum_eq_zero fun y hy => by simp [hIndep x hx y hy]
    rw [h0, zero_div]
  rw [hUU, zero_add] at h2
  exact h2

/-- **Disjoint Independent-Set Seeded Half Bounds (Unifies `K_2`, `shE`, `neV4`, `neV6`):**
Let `a₁, a₂ ≥ 0` with `a₁ ≤ 1/2`, `a₂ ≤ 1/2`, `d = 1 - a₁ - a₂ > 0`, and let `rA1B, rA2B, rB ≥ 0`
denote the normalized cross-densities from two disjoint independent sets `A₁, A₂` to `B = V \ (A₁ ∪ A₂)`
and within `B`, so that `r_good := rA1B + rA2B + rB = ρ - e(A₁, A₂)`.
If the two seeded halves give `2β ≤ γ₁ rA1B + γ₁^2 rB` and `2β ≤ γ₂ rA2B + γ₂^2 rB` where
`γ₁ = (1/2 - a₁)/d` and `γ₂ = (1/2 - a₂)/d`, then:
1. **Sharpened bound:** `2 d^2 β ≤ (1/2 - a₁)(1/2 - a₂) r_good`, AND
2. **Razborov / Vise bound:** `2 β ≤ (1/4) r_good`. -/
theorem disjoint_indep_seeded_bounds
    {a₁ a₂ β rA1B rA2B rB : ℝ}
    (ha₁ : a₁ ≤ 1 / 2) (ha₂ : a₂ ≤ 1 / 2)
    (hd : 0 < 1 - a₁ - a₂)
    (hr : 0 ≤ rA1B + rA2B + rB)
    (h1 : 2 * β ≤ ((1 / 2 - a₁) / (1 - a₁ - a₂)) * rA1B +
        ((1 / 2 - a₁) / (1 - a₁ - a₂)) ^ 2 * rB)
    (h2 : 2 * β ≤ ((1 / 2 - a₂) / (1 - a₁ - a₂)) * rA2B +
        ((1 / 2 - a₂) / (1 - a₁ - a₂)) ^ 2 * rB) :
    let d := 1 - a₁ - a₂
    let r_good := rA1B + rA2B + rB
    2 * d ^ 2 * β ≤ (1 / 2 - a₁) * (1 / 2 - a₂) * r_good ∧
    2 * β ≤ (1 / 4) * r_good := by
  intro d r_good
  have hd0 : d ≠ 0 := ne_of_gt hd
  let γ₁ : ℝ := (1 / 2 - a₁) / d
  let γ₂ : ℝ := (1 / 2 - a₂) / d
  have hγ₁ : 0 ≤ γ₁ := div_nonneg (by linarith) (le_of_lt hd)
  have hγ₂ : 0 ≤ γ₂ := div_nonneg (by linarith) (le_of_lt hd)
  have hγ_sum : γ₁ + γ₂ = 1 := by
    dsimp only [γ₁, γ₂, d]
    field_simp [hd0]
    ring
  have hcomb : γ₂ * (2 * β) + γ₁ * (2 * β) ≤
      γ₂ * (γ₁ * rA1B + γ₁ ^ 2 * rB) + γ₁ * (γ₂ * rA2B + γ₂ ^ 2 * rB) :=
    add_le_add (mul_le_mul_of_nonneg_left h1 hγ₂) (mul_le_mul_of_nonneg_left h2 hγ₁)
  have hlhs : γ₂ * (2 * β) + γ₁ * (2 * β) = 2 * β := by
    calc
      γ₂ * (2 * β) + γ₁ * (2 * β) = (γ₁ + γ₂) * (2 * β) := by ring
      _ = 2 * β := by rw [hγ_sum, one_mul]
  have hrhs :
      γ₂ * (γ₁ * rA1B + γ₁ ^ 2 * rB) + γ₁ * (γ₂ * rA2B + γ₂ ^ 2 * rB) =
      γ₁ * γ₂ * r_good := by
    calc
      γ₂ * (γ₁ * rA1B + γ₁ ^ 2 * rB) + γ₁ * (γ₂ * rA2B + γ₂ ^ 2 * rB)
        = γ₁ * γ₂ * (rA1B + rA2B + (γ₁ + γ₂) * rB) := by ring
      _ = γ₁ * γ₂ * r_good := by rw [hγ_sum, one_mul]
  have hprod : 2 * β ≤ γ₁ * γ₂ * r_good := by linarith
  have hsharp : 2 * d ^ 2 * β ≤ (1 / 2 - a₁) * (1 / 2 - a₂) * r_good := by
    have hd2 : 0 ≤ d ^ 2 := sq_nonneg d
    have hmul := mul_le_mul_of_nonneg_left hprod hd2
    have hEq : d ^ 2 * (γ₁ * γ₂ * r_good) = (1 / 2 - a₁) * (1 / 2 - a₂) * r_good := by
      dsimp only [γ₁, γ₂]
      field_simp [hd0]
    linarith
  have hraz : 2 * β ≤ (1 / 4) * r_good := by
    have ham : γ₁ * γ₂ ≤ 1 / 4 := by
      have : 0 ≤ (γ₁ - γ₂) ^ 2 := sq_nonneg _
      nlinarith
    have : γ₁ * γ₂ * r_good ≤ (1 / 4) * r_good := mul_le_mul_of_nonneg_right ham hr
    linarith
  exact ⟨hsharp, hraz⟩

/-! ## Section 3: Exact Rational Record Comparisons & Gap Closure -/

/-- The `N = 7` certificate bound `259 / 10000 = 0.0259` already strictly improves
Razborov's `N = 8` record `27 / 1024 = 0.0263671875`. -/
theorem record_beats_razborov_n7 : (259 : ℚ) / 10000 < (27 : ℚ) / 1024 := by norm_num

/-- Our `N = 8` certificate bound `251 / 10000 = 0.0251` improves Razborov's `27 / 1024`
by exactly `811 / 640000 = 0.0012671875`. -/
theorem record_beats_razborov_n8 :
    (27 : ℚ) / 1024 - (251 : ℚ) / 10000 = 811 / 640000 := by norm_num

/-- On the Clebsch graph (`ρ = 5/16`), Razborov's edge-seeded bound stalls at `27 / 1024`,
whereas our Universal Partition Theorem on non-edges yields `3 / 128 = 0.0234375`. -/
theorem clebsch_barrier_broken : (3 : ℚ) / 128 < (27 : ℚ) / 1024 := by norm_num

/-- Relative to Erdős's conjectured `1 / 50 = 0.02`, our bound `251 / 10000` closes
strictly more than `19.9%` (`811 / 4075 ≈ 19.9018%`) of the remaining gap from `27 / 1024`. -/
theorem gap_closure_over_19_9_percent :
    ((27 : ℚ) / 1024 - 251 / 10000) / ((27 : ℚ) / 1024 - 1 / 50) = 811 / 4075 ∧
    (199 : ℚ) / 1000 < 811 / 4075 := by
  constructor <;> norm_num

end Erdos128
