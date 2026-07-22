# Distributed QAOA (DQAOA)

> Lecture 2 reference: Slides 25–28. Kim et al., *ACS Applied Materials & Interfaces* (2024); Kim et al. (ORNL) ongoing work with NVIDIA and IonQ.

---

## 1. Motivation

Standard QAOA (Farhi et al., 2014) on a dense `n`-variable QUBO requires `O(n²)` two-qubit ZZ rotations per layer. Today's NISQ QPUs cannot execute more than a few thousand high-fidelity ZZ gates before noise dominates, capping monolithic QAOA at `n ≲ 25` for dense problems. Materials discovery routinely demands `n = 100–10,000`. DQAOA bridges the gap by **partitioning** the large QUBO into many sub-QUBOs solvable on today's QPUs, in parallel, and **iterating** until the global solution converges.

---

## 2. Historical Background

| Year | Event |
|------|-------|
| 2014 | Farhi, Goldstone, Gutmann introduce QAOA (arXiv:1411.4028). |
| 2018–2020 | Empirical studies show QAOA quality degrades quickly with `n` and depth on NISQ hardware. |
| 2021 | First "divide-and-conquer" QAOA variants (Li et al., *QuantSci.Tech.*). |
| 2022 | DQAOA emerges in Kim's group at ORNL; first applied to materials surrogates. |
| 2023 | Ge, Wang, et al. extend DQAOA with multi-level recursion. |
| 2024 | Kim et al., ACS AMI publishes AL-DQAOA for oil-water separation membranes — first complete AL-DQAOA materials workflow. |
| 2025 | NVIDIA cuQuantum + ORNL Quantum Framework (QFw) supplies GPU acceleration. |
| 2026 | DQAOA-GPT (lecture 2 slide 35) generalizes circuit synthesis with transformers. |

---

## 3. Mathematical Formulation

### 3.1 Setup
Given `Q ∈ ℝ^{n×n}` (assumed symmetric, off-diagonal-only WLOG) and `b ∈ ℝ^n`, the QUBO is
$$
y(x) = b^T x + x^T Q x, \quad x \in \{0,1\}^n.
$$

### 3.2 Variable Partition
Choose `F ⊂ [n]` to **fix** and `S = [n] \ F` to **solve**. With current estimate `x_F ∈ \{0,1\}^{|F|}`, the *residual* sub-QUBO on `S` is

$$
y_S(x_S) = \sum_{i \in S} \tilde w_i x_i + \sum_{i,j \in S} Q_{ij} x_i x_j + \text{const}(x_F),
$$

with effective linear coefficient
$$
\tilde w_i = b_i + 2\sum_{j \in F} Q_{ij}\, x_j \quad (i \in S).
$$

### 3.3 Sub-QAOA
Each sub-problem is solved by a standard QAOA-`p` ansatz on `|S|` qubits:
$$
|\psi(\gamma,\beta)\rangle = \prod_{k=1}^p e^{-i\beta_k H_M^S} e^{-i\gamma_k H_C^S}\, |+\rangle^{\otimes |S|}, \quad H_C^S = \text{Ising form of } y_S.
$$

Sample `x_S^\star` from the optimized circuit.

### 3.4 Iteration Rule
Update the global candidate: `x^{(t+1)} = x_F^{(t)} \oplus x_S^\star`. Then *re-partition*: rotate which variables are fixed (e.g., fix the variables that received the most agreement among sub-solutions, solve the rest). Convergence criterion:
$$
y(x^{(t+1)}) - y(x^{(t)}) \;\le\; \epsilon \quad \text{or}\quad \|x^{(t+1)} - x^{(t)}\|_1 = 0.
$$

---

## 4. Algorithm Workflow

```
Input:   QUBO (Q, b), partition size m, num sub-QUBOs K
         depth p, num iterations T

1. Initialize x^(0) uniformly random in {0,1}^n
2. For t = 0..T-1:
   a. Generate K partitions {(F_k, S_k)}_{k=1..K}
   b. In parallel for k = 1..K:
        i. Compute residual (Q_{S_k}, \tilde w_{S_k})
        ii. Run QAOA-p on sub-Hamiltonian H_C^{S_k}
        iii. Sample x_{S_k}^*
   c. Aggregate: x^(t+1) = best (lowest y) combination among
        {x_F_k^(t) ⊕ x_{S_k}^*}_k
   d. Check convergence
3. Return best x ever seen
```

Partition strategies:
- **Random partition** — easy, no graph analysis required.
- **Min-cut partition** — minimize cross-set interactions; uses METIS/Spectral.
- **Adaptive partition** — informed by FM-gradient magnitudes (research direction).

---

## 5. Complexity Analysis

Let `m = |S|` be sub-QUBO size (e.g., 10), `K` = number of sub-QUBOs per iteration (e.g., 5), and assume parallel QPU access.

| Quantity | Standard QAOA on `n` | DQAOA |
|----------|----------------------|-------|
| Two-qubit gates per layer | `O(n²)` dense | `O(K m²)` total, `O(m²)` per QPU |
| Wall-clock per layer | `O(n²)` gates × cycle | `O(m²)` × cycle (parallel) |
| Classical pre-/post-processing | `O(n²)` | `O(Knm)` per iteration |
| Iterations until convergence | one VQE-style outer loop | `T` (empirically 5–20) |

**Empirical**: For `n = 1000`, DQAOA + GPU reaches 99% approximation in minutes; monolithic QAOA is infeasible.

---

## 6. Advantages

1. **Hardware-friendly** — sub-QUBOs fit current 20–30 qubit devices.
2. **Embarrassingly parallel** — K sub-QUBOs run on K QPUs (or K GPU simulators).
3. **Heterogeneous compatibility** — works across IBM, IonQ, D-Wave simultaneously via QFw.
4. **Drop-in replacement for QAOA** inside any AL or VQA loop.
5. **Empirically competitive** with classical SA/IP/HQA at large `n`.

---

## 7. Limitations

1. **Greedy partition heuristic** can stagnate at local minima when global optimum requires correlated flips across `F` and `S`.
2. **No provable approximation guarantee**.
3. **Tuning overhead** — choice of `K`, `m`, partition strategy is problem-specific.
4. **Cross-QPU communication cost** is non-negligible at high `K`.
5. **Recomposition error** — sub-problem solutions are locally optimal; combining can violate global constraints.

---

## 8. Current Research (2024–2026)

- **Adaptive partitioning** driven by gradient magnitude or FM-rank analysis.
- **Hierarchical DQAOA** — recursive partitioning (sub-sub-QUBOs).
- **DQOF** — DQAOA generalized to HUBOs.
- **DQAOA-GPT** — replace inner QAOA with a trained transformer.
- **AL-DQAOA** — outer Active Learning loop.
- **GPU-Accelerated DQAOA** — NVIDIA cuQuantum + QFw, ~10× speedup.
- **Multi-objective DQAOA** — Pareto-front material design.

---

## 9. Research Papers

1. Farhi, Goldstone, Gutmann, *A Quantum Approximate Optimization Algorithm*, arXiv:1411.4028 (2014). [Foundational]
2. Kim et al., *Distributed Quantum Approximate Optimization Algorithm on integrated high-performance computing and quantum computing systems for large-scale optimization*, npj Quantum Information (in revision, 2024).
3. Kim et al., ACS Applied Materials & Interfaces (2024) — AL-DQAOA materials demonstration.
4. Li, Tian, Yu, Pan, *Large-scale quantum approximate optimization via divide-and-conquer*, IEEE Trans. Comp.-Aided Design (2022).
5. Zhu, Tang, Mahmoudian et al., *Adaptive QAOA*, PRX Quantum (2022) — feeds DQAOA-GPT.
6. NVIDIA cuQuantum technical reports (2023+).

---

## 10. Open Problems

- **Optimal partition theorem**: does there exist a partitioning that asymptotically matches the monolithic QAOA approximation ratio?
- **Noise model under composition**: how do sub-QAOA errors propagate when recomposed?
- **Online learning of partitions**: should the partition strategy itself be learned across AL rounds?
- **Hybrid analog/digital DQAOA**: send dense sub-QUBOs to D-Wave and sparse ones to gate-based.
- **Theoretical link to coordinate descent**: under what conditions is DQAOA equivalent to a quantum block-coordinate descent?

---

## References (compact)

- Farhi 2014 · Kim et al. ACS AMI 2024 · Kim et al. npj QI 2024 · Li 2022 IEEE TCAD · Zhu 2022 PRX Quantum · ORNL QFw whitepaper 2025 · Lecture 2 slides 25–29.
