import Mathlib.Combinatorics.SimpleGraph.Basic
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Data.Real.Basic
import Mathlib.Tactic

/-!
# Erdős Problem #128: Fractional Sparse Halves in Triangle-Free Graphs

Basic definitions for fractional half-vertex weightings, normalized edge weights,
edge density, and the uniform half bound `ρ(G) ≤ 8 β → HasSparseHalfBound G β`.
-/

open scoped BigOperators

namespace Erdos128

/-- A simple graph `G` is triangle-free if no three vertices are mutually adjacent. -/
def TriangleFree {V : Type*} (G : SimpleGraph V) : Prop :=
  ∀ u v w : V, G.Adj u v → G.Adj v w → ¬ G.Adj u w

/-- A fractional half-weighting on `V` assigns each vertex a weight in `[0, 1]`
summing to `|V| / 2`. -/
def IsFractionalHalf {V : Type*} [Fintype V] (μ : V → ℝ) : Prop :=
  (∀ v : V, 0 ≤ μ v ∧ μ v ≤ 1) ∧ (∑ v : V, μ v) = (Fintype.card V : ℝ) / 2

/-- Unnormalized edge weight `∑_{uv ∈ E(G)} μ(u) μ(v)` (sum over unordered edges). -/
noncomputable def edgeWeight {V : Type*} [Fintype V] (G : SimpleGraph V) [DecidableRel G.Adj]
    (μ : V → ℝ) : ℝ :=
  (1 / 2 : ℝ) * ∑ u : V, ∑ v : V, if G.Adj u v then μ u * μ v else 0

/-- Normalized fractional edge weight `edgeWeight G μ / |V|^2`. -/
noncomputable def normEdgeWeight {V : Type*} [Fintype V] (G : SimpleGraph V) [DecidableRel G.Adj]
    (μ : V → ℝ) : ℝ :=
  edgeWeight G μ / (Fintype.card V : ℝ) ^ 2

/-- Normalized edge density `ρ(G) = 2|E(G)| / |V|^2` (ordered-pair density with loops 0). -/
noncomputable def edgeDensity {V : Type*} [Fintype V] (G : SimpleGraph V) [DecidableRel G.Adj] : ℝ :=
  (∑ u : V, ∑ v : V, if G.Adj u v then (1 : ℝ) else 0) / (Fintype.card V : ℝ) ^ 2

/-- `G` admits a fractional half-weighting with normalized edge weight at most `β`. -/
def HasSparseHalfBound {V : Type*} [Fintype V] (G : SimpleGraph V) [DecidableRel G.Adj]
    (β : ℝ) : Prop :=
  ∃ μ : V → ℝ, IsFractionalHalf μ ∧ normEdgeWeight G μ ≤ β

/-- Exact number of unordered edges of `G` with both endpoints in `S`, cast to `ℝ`. -/
noncomputable def inducedEdgeCount {V : Type*} [Fintype V] [DecidableEq V]
    (G : SimpleGraph V) [DecidableRel G.Adj] (S : Finset V) : ℝ :=
  (1 / 2 : ℝ) * ∑ u ∈ S, ∑ v ∈ S, if G.Adj u v then (1 : ℝ) else 0

/-- The indicator weighting of a subset `S` has `edgeWeight` equal to `inducedEdgeCount G S`. -/
theorem edgeWeight_indicator {V : Type*} [Fintype V] [DecidableEq V]
    (G : SimpleGraph V) [DecidableRel G.Adj] (S : Finset V) :
    edgeWeight G (fun v => if v ∈ S then (1 : ℝ) else 0) = inducedEdgeCount G S := by
  unfold edgeWeight inducedEdgeCount
  congr 1
  calc
    ∑ u : V, ∑ v : V,
        (if G.Adj u v then (if u ∈ S then (1 : ℝ) else 0) * (if v ∈ S then (1 : ℝ) else 0) else 0)
      = ∑ u : V, (if u ∈ S then ∑ v : V, (if v ∈ S then (if G.Adj u v then (1 : ℝ) else 0) else 0) else 0) := by
          refine Finset.sum_congr rfl fun u _ => ?_
          by_cases hu : u ∈ S
          · simp only [hu, ↓reduceIte, one_mul]
            refine Finset.sum_congr rfl fun v _ => ?_
            by_cases hv : v ∈ S <;> by_cases huv : G.Adj u v <;> simp [hv, huv]
          · simp [hu]
    _ = ∑ u ∈ S, ∑ v ∈ S, if G.Adj u v then (1 : ℝ) else 0 := by
          rw [← Finset.sum_filter]
          have hS : Finset.univ.filter (fun u => u ∈ S) = S := by
            ext x; simp
          rw [hS]
          refine Finset.sum_congr rfl fun u _ => ?_
          rw [← Finset.sum_filter]
          rw [hS]

/-- The uniform constant weighting `μ ≡ 1/2` is always a valid fractional half. -/
theorem uniform_isFractionalHalf {V : Type*} [Fintype V] :
    IsFractionalHalf (fun _ : V => (1 / 2 : ℝ)) := by
  constructor
  · intro _
    constructor <;> norm_num
  · simp [Finset.sum_const, Finset.card_univ]
    ring

/-- The uniform weighting `μ ≡ 1/2` achieves `normEdgeWeight G (1/2) = edgeDensity G / 8`. -/
theorem normEdgeWeight_uniform {V : Type*} [Fintype V]
    (G : SimpleGraph V) [DecidableRel G.Adj] :
    normEdgeWeight G (fun _ => (1 / 2 : ℝ)) = edgeDensity G / 8 := by
  unfold normEdgeWeight edgeWeight edgeDensity
  have hsum :
      (∑ u : V, ∑ v : V, if G.Adj u v then (1 / 2 : ℝ) * (1 / 2 : ℝ) else 0) =
      (1 / 4 : ℝ) * ∑ u : V, ∑ v : V, if G.Adj u v then (1 : ℝ) else 0 := by
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun u _ => ?_
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun v _ => ?_
    by_cases h : G.Adj u v
    · simp only [h, ↓reduceIte]; ring
    · simp [h]
  rw [hsum]
  ring

/-- **Uniform Half Bound (Base Case `ρ ≤ 8β`):**
Any finite graph `G` with edge density `ρ(G) ≤ 8β` immediately satisfies `HasSparseHalfBound G β`.
Thus the flag-algebra proof only needs to handle the nontrivial density regime `ρ(G) ≥ 8β`. -/
theorem uniform_half_bound {V : Type*} [Fintype V]
    (G : SimpleGraph V) [DecidableRel G.Adj] {β : ℝ} (hρ : edgeDensity G ≤ 8 * β) :
    HasSparseHalfBound G β := by
  refine ⟨fun _ => 1 / 2, uniform_isFractionalHalf, ?_⟩
  rw [normEdgeWeight_uniform]
  linarith

end Erdos128
