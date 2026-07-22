# MOO — Multi-Objective Quantum Optimization
## Complete Theory Reference

**Primary Paper:** Kotil, A., Pelofske, E., Riedmüller, S., Egger, D.J., Eidenbenz, S., Koch, T., Woerner, S. "Quantum approximate multi-objective optimization." *Nature Computational Science* (October 2025).

---

## 1. Motivation

Most real-world optimization problems involve **multiple competing objectives** simultaneously. For example:
- **Finance:** Maximize return AND minimize risk AND maximize diversification
- **Logistics:** Minimize cost AND minimize delivery time AND minimize carbon emissions
- **Engineering design:** Maximize performance AND minimize weight AND minimize cost

In all these cases, there is no single "best" solution — instead, there is a set of trade-off solutions (the Pareto front) where improving one objective necessarily worsens another.

**Why MOO is harder than single-objective:**
- Even if each objective $f_i(x)$ is efficiently solvable alone, jointly optimizing them is harder
- The Pareto front can contain exponentially many points
- Classical algorithms struggle to explore the full trade-off landscape efficiently

**The quantum opportunity:** Quantum superposition can naturally represent multiple objectives simultaneously; QAOA can be extended to approximate the full Pareto front in a single (or small set of) quantum computation(s).

---

## 2. Problem Statement

### 2.1 General MOO

**Multi-Objective Optimization Problem:**

$$\min_{x \in \mathcal{F}} \mathbf{f}(x) = (f_1(x), f_2(x), \ldots, f_k(x))$$

where $\mathcal{F} \subseteq \{0,1\}^n$ is the feasible set and $k \geq 2$ objectives.

**Dominance:** Solution $x$ dominates $y$ (written $x \prec y$) if:
- $f_i(x) \leq f_i(y)$ for all $i = 1, \ldots, k$, AND
- $f_i(x) < f_i(y)$ for at least one $i$

**Pareto Front:** The set of all non-dominated solutions:
$$\mathcal{P}^* = \{x \in \mathcal{F} : \nexists y \in \mathcal{F} \text{ s.t. } y \prec x\}$$

### 2.2 Multi-Objective MAX-CUT

**Problem (from Kotil et al. 2025):**

Given $k$ graphs $G^{(1)}, \ldots, G^{(k)}$ on the same $n$ vertices, simultaneously maximize:

$$f_\ell(x) = \sum_{(i,j) \in E^{(\ell)}} w^{(\ell)}_{ij}(x_i + x_j - 2x_ix_j), \quad \ell = 1, \ldots, k$$

This yields $k$ competing MAX-CUT objectives over the same vertex partition.

---

## 3. Mathematical Formulation

### 3.1 Scalarization Approach

**Weighted sum:** Convert MOO to single-objective by choosing weights $\lambda = (\lambda_1, \ldots, \lambda_k)$ with $\sum_\ell \lambda_\ell = 1$, $\lambda_\ell \geq 0$:

$$F_\lambda(x) = \sum_{\ell=1}^k \lambda_\ell f_\ell(x)$$

Minimizing $F_\lambda$ for different $\lambda$ traces out different points on the Pareto front.

**Limitation:** Cannot reach non-convex parts of the Pareto front.

### 3.2 Multi-Objective Cost Hamiltonian

For each $\lambda$, define the combined cost Hamiltonian:

$$H_C(\lambda) = \sum_{\ell=1}^k \lambda_\ell H_C^{(\ell)}$$

where $H_C^{(\ell)}$ is the Ising Hamiltonian for objective $\ell$.

**Quantum MOO approach:** Run QAOA for multiple values of $\lambda$ to trace the Pareto front:

$$\min_{\beta,\gamma} \langle \psi_p(\beta,\gamma) | H_C(\lambda) | \psi_p(\beta,\gamma) \rangle$$

### 3.3 Hypervolume Indicator

**Hypervolume (HV):** The $k$-dimensional volume dominated by the approximated Pareto front and bounded below by a reference point $r$:

$$\text{HV}(\mathcal{P}) = \text{Vol}\left(\bigcup_{x \in \mathcal{P}} \prod_{\ell=1}^k [f_\ell(x), r_\ell]\right)$$

Hypervolume is the standard scalar quality measure for Pareto front approximations. Higher is better (more area/volume covered by the Pareto front).

---

## 4. Algorithm Workflow

```
┌─────────────────────────────────────────────────────────────────┐
│         Quantum Multi-Objective QAOA (Kotil et al. 2025)       │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  1. Define k cost Hamiltonians H_C^(1), ..., H_C^(k)          │
│                                                                  │
│  2. Generate weight vectors λ on the k-simplex                 │
│     (e.g., uniform grid or adaptive sampling)                  │
│                                                                  │
│  3. For each weight vector λ:                                   │
│     ├─ Construct H_C(λ) = Σ λ_ℓ H_C^(ℓ)                      │
│     ├─ Run QAOA with p layers and optimize β, γ                │
│     ├─ Sample from |ψ(β*,γ*)⟩ → get solution x_λ             │
│     └─ Record (f_1(x_λ), ..., f_k(x_λ)) in objective space    │
│                                                                  │
│  4. Post-processing:                                            │
│     ├─ Collect all Pareto non-dominated solutions              │
│     ├─ Compute hypervolume indicator                           │
│     └─ Compare against classical algorithms                    │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘
```

---

## 5. Complexity

| Aspect | Classical MOO | Quantum MOO |
|--------|--------------|-------------|
| Pareto front size | Can be exponential in $k$ | Same |
| Per-weight optimization | NP-hard single-objective | QAOA (heuristic) |
| Hypervolume computation | $O(m^{k-1})$ for $m$ points | Same (classical post-processing) |
| Total weight vectors needed | $O(m^k)$ for $m$ Pareto points | Same |

---

## 6. Advantages

1. **Natural extension of QAOA**: Simple modification to cost Hamiltonian handles multiple objectives
2. **Empirical advantage**: IBM Heron experiments (Kotil et al. 2025) show faster hypervolume convergence vs. classical
3. **Less explored**: Fewer classical algorithms tailored for MOO vs. single-objective → more room for quantum advantage
4. **Superposition over objectives**: A single QAOA run (for one $\lambda$) explores trade-offs between objectives simultaneously through quantum interference
5. **Published Nature result**: Rigorous peer-reviewed demonstration of quantum potential for MOO

---

## 7. Limitations

1. **Weight-vector sensitivity**: Different $\lambda$ may give similar Pareto points; intelligent sampling of $\lambda$-space needed
2. **Non-convex Pareto front**: Weighted-sum scalarization cannot reach non-convex Pareto regions
3. **Scaling**: Number of weight vectors grows with $k$; for large $k$, full Pareto exploration is expensive
4. **Classical comparison**: $\varepsilon$-constraint method (exact) can be competitive for small instances

---

## 8. References

1. **Kotil, A. et al.** "Quantum approximate multi-objective optimization." *Nature Computational Science* (October 2025). *[Primary MOO-QAOA paper]*

2. **Ehrgott, M.** *Multicriteria Optimization.* Springer, 2005. *[Standard MOO reference]*

3. **Zitzler, E., Thiele, L.** "Multiobjective Optimization Using Evolutionary Algorithms." Evolutionary Computation 6, 173-195 (1998). *[Classical MOO heuristics]*

4. **Daulton, S. et al.** "Differentiable Expected Hypervolume Improvement for Parallel Multi-Objective Bayesian Optimization." NeurIPS 2020. *[Classical Bayesian MOO*]
