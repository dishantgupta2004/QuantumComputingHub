# DQOF — Discrete Quantum Optimization Framework for HUBOs

> Lecture 2 reference: Slide 34. Kim et al. (ORNL ongoing, collaboration with Tokyo U. and Notre Dame).

---

## 1. Motivation

Materials Hamiltonians are *not* purely quadratic. Multilayer electromagnetics, multi-band photonics, and high-entropy alloys exhibit three-body (and higher) interactions. The standard pipeline FM → QUBO → QAOA leaves all of this on the table. DQOF extends DQAOA to **HUBOs** (Higher-Order Unconstrained Binary Optimization), so the surrogate can faithfully model the underlying physics.

---

## 2. Historical Background

| Year | Event |
|------|-------|
| 1965 | Hammer–Rudeanu introduce *quadratization*. |
| 2002 | Boros & Hammer formalize "pseudo-Boolean optimization" — modern reduction theory. |
| 2014 | Higher-Order Factorization Machines (HOFMs, Blondel et al.). |
| 2021–2023 | Several Trotterized higher-order QAOA variants appear. |
| 2024 | DQOF emerges in Kim's group as the partitioning + reduction wrapper for HUBO. |

---

## 3. Mathematical Formulation

### 3.1 HUBO Generic Form

$$
y(x) = w_0 + \sum_i w_i x_i + \sum_{i<j} w_{ij} x_i x_j + \sum_{i<j<k} w_{ijk}\, x_i x_j x_k + \cdots
$$

Order-`d` HUBO has `O(n^d)` terms in general.

### 3.2 Higher-Order FM (input to DQOF)

Order-`d` FM (Blondel 2016):
$$
y(x) = w_0 + \sum_i w_i x_i + \sum_{\ell=2}^d \sum_{i_1<\cdots<i_\ell} \langle\mathbf v_{i_1}^{(\ell)}, \dots, \mathbf v_{i_\ell}^{(\ell)}\rangle \prod_{a=1}^\ell x_{i_a},
$$
with order-`ℓ` tensor inner product. Simplified-computation tricks exist for orders `ℓ ≤ 4`.

### 3.3 HUBO → QUBO Reduction

**Ancilla-based reduction (Rosenberg 1975):** for a cubic term `αx_i x_j x_k`, introduce auxiliary `y = x_i x_j`. The penalty
$$
P(x_i, x_j, y) = M\,(x_i x_j - 2 x_i y - 2 x_j y + 3 y),\quad M \gg |\alpha|,
$$
is 0 when `y = x_i x_j` and `≥ M` otherwise. Replace `αx_i x_j x_k → αy x_k + P(x_i, x_j, y)`. Repeat for all cubic terms.

**Boros–Hammer reduction:** more parsimonious — uses fewer ancillas but may double cubic to quadratic terms.

### 3.4 Sub-HUBO Partitioning (DQAOA-style)

After reducing HUBO to QUBO, partition variables `[n]` ∪ {ancillas} into `F`-fixed and `S`-solved. Run QAOA per sub-QUBO. Iterate.

### 3.5 Direct Higher-Order QAOA (alternative)

Instead of reducing, implement cost-layer rotations `e^{-iγ Z_i Z_j Z_k}` natively as
$$
e^{-iγ Z_i Z_j Z_k} = (\text{CCZ-like ladder})\cdot R_z(γ)\cdot(\text{undo}),
$$
requiring `O(d)` two-qubit gates per `d`-body interaction. DQOF currently uses *reduction*, but the lecture's "Future Works" slide (37) suggests native higher-order rotations as an open path.

---

## 4. Algorithm Workflow

```
Input: HUBO coefficients {w_{i₁...i_ℓ}}, order d
       partition strategy P, depth p

1. Train HOFM on data → get HUBO coefficients
2. Reduce HUBO → QUBO via Rosenberg or Boros-Hammer
   (introduces ancillas y_α; n_total = n + |ancillas|)
3. Partition (n+|ancillas|) variables via P
4. For each sub-QUBO (in parallel):
     Run QAOA-p; sample x_S^*
5. Aggregate solutions, check ancilla consistency (y_α = x_i x_j)
6. If inconsistent, project to nearest feasible; iterate
7. Return best x ∈ {0,1}^n
```

---

## 5. Complexity Analysis

| Step | Cost |
|------|------|
| Number of ancillas (cubic HUBO) | `O(n²)` worst case |
| Reduced QUBO size | `n + O(n²)` |
| Sub-QUBO sizes | unchanged structurally, but more variables |
| QAOA gates per sub-layer | `O(m²)` for sub-QUBO of size `m` |
| Reduction blow-up factor | order-3: ~10×, order-4: ~100× |

**Practical regime:** order-3 HUBOs of `n ≤ 50` are tractable today; order-4 is a stretch.

---

## 6. Advantages

1. **Higher-order interactions** are first-class citizens.
2. **Compatible with FM/NN surrogates** that learn higher-order coefficients.
3. **Inherits DQAOA's parallelism** and QFw scheduling.
4. **No new QPU primitives needed** — reduction keeps everything in standard QUBO solvers.

---

## 7. Limitations

1. **Ancilla explosion** — cubic blows up the QUBO size quadratically; quartic, cubically.
2. **Effective constraint violations** — ancillas can become unconstrained at finite penalty `M`.
3. **Parameter tuning** — choice of `M` matters; too small → constraint violation, too large → flatten the energy landscape.
4. **Native higher-order QAOA gates** may eventually outperform reduction but require new hardware support.

---

## 8. Current Research (2024–2026)

- **Adaptive ancilla insertion** — only reduce terms whose coefficient exceeds a threshold.
- **Higher-order ADAPT-QAOA** — adaptively grow operators including triple-Z and quadruple-Z without reduction.
- **DQOF + DQAOA-GPT** — train transformer on (HOFM tensor, native circuit) pairs.
- **Native Trotterized higher-order rotations** (slide 37 hint).

---

## 9. Research Papers

1. Rosenberg, *Reduction of bivalent maximization to the quadratic case*, Cahiers Centre Etudes Recherche Opérationnelle (1975).
2. Boros & Hammer, *Pseudo-Boolean optimization*, Discrete Applied Mathematics 123 (2002).
3. Blondel, Niculae, Otsuka, Ueda, *Higher-Order Factorization Machines*, NeurIPS (2016).
4. Anthony et al., *Quadratization of symmetric pseudo-Boolean functions*, Discrete Applied Mathematics (2017).
5. Kim et al., DQOF preprint (ORNL, 2025).

---

## 10. Open Problems

- **Optimal reduction**: for a given HUBO, what is the minimum ancilla count yielding equivalent QUBO?
- **Native higher-order circuits**: does FTQC remove the reduction necessity?
- **Sample complexity of HOFMs** with active learning.
- **Multi-objective HUBOs** (extension to MOO with higher-order terms).
- **Continuous-variable analog**: HUBO over `ℝ^n`, solved by continuous-variable QPUs.

---

## References (compact)

- Rosenberg 1975 · Boros & Hammer 2002 · Blondel 2016 NeurIPS · Anthony 2017 · ORNL DQOF preprint 2025 · Lecture 2 slide 34.
