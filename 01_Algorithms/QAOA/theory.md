# QAOA — Quantum Approximate Optimization Algorithm
## Complete Theory Reference

**Original Paper:** Farhi, Goldstone, Gutmann, "A Quantum Approximate Optimization Algorithm", arXiv:1411.4028 (2014)

---

## 1. Motivation

Classical combinatorial optimization problems — finding the best assignment among an exponentially large discrete set — are ubiquitous in science, engineering, and industry. Many are NP-hard, meaning no polynomial-time exact algorithm is known. Classical heuristics (simulated annealing, genetic algorithms, tabu search) work well in practice but have no provable guarantees.

**Why might quantum computers help?**

- Quantum superposition allows the circuit to "hold" an exponentially large superposition of candidate solutions simultaneously
- Quantum interference can amplify the amplitude of good solutions and suppress bad ones
- Quantum tunneling (in the adiabatic view) can traverse energy barriers that trap classical algorithms

QAOA was designed as a near-term, hardware-friendly algorithm: shallow circuits, classically-optimizable parameters, and provable guarantees in the limit $p \to \infty$.

---

## 2. Problem Statement

**Combinatorial Optimization:**

$$\min_{x \in \{0,1\}^n} C(x) = \sum_{\alpha} C_\alpha(x)$$

where $C_\alpha(x)$ are "clause" functions — each depends on a small subset of binary variables.

**Standard Example — MAX-CUT:**

Given graph $G = (V, E)$ with weights $w_{ij}$, find a partition $S, \bar{S}$ of vertices maximizing:

$$C(x) = \sum_{(i,j) \in E} w_{ij} x_i(1 - x_j) + w_{ij} x_j(1-x_i) = \sum_{(i,j)\in E} w_{ij}(x_i + x_j - 2x_ix_j)$$

where $x_i = 1$ if vertex $i \in S$, else $x_i = 0$.

**General QUBO:**

$$\min_{x \in \{0,1\}^n} x^T Q x + b^T x$$

---

## 3. Mathematical Formulation

### 3.1 Mapping to Ising Hamiltonian

Substitute $x_i = \frac{1 - Z_i}{2}$ where $Z_i$ is Pauli Z on qubit $i$:

$$C(x) \longrightarrow H_C = \sum_i h_i Z_i + \sum_{i<j} J_{ij} Z_i Z_j + \text{const}$$

Coefficients derived from QUBO matrix $Q$ and vector $b$:

$$h_i = \frac{b_i}{2} + \sum_{j \neq i} \frac{Q_{ij}}{4}, \qquad J_{ij} = \frac{Q_{ij} + Q_{ji}}{4}$$

**For MAX-CUT specifically:**

$$H_C = \sum_{(i,j)\in E} \frac{w_{ij}}{2}(I - Z_i Z_j) = \frac{1}{2}\sum_{(i,j)\in E} w_{ij}(I - Z_i Z_j)$$

### 3.2 QAOA Ansatz

**Initial state:** Equal superposition over all bit strings:

$$|s\rangle = |+\rangle^{\otimes n} = H^{\otimes n}|0\rangle^{\otimes n} = \frac{1}{\sqrt{2^n}}\sum_{x \in \{0,1\}^n} |x\rangle$$

**Cost unitary** (phase oracle, encodes the objective):

$$U_C(\gamma) = e^{-i\gamma H_C} = \prod_{\alpha} e^{-i\gamma C_\alpha}$$

On diagonal Hamiltonians: $e^{-i\gamma H_C}|x\rangle = e^{-i\gamma C(x)}|x\rangle$ — applies phase $e^{-i\gamma C(x)}$ to each basis state.

**Mixer unitary** (transverse field, enables exploration):

$$U_M(\beta) = e^{-i\beta H_M} = \prod_{i=1}^n e^{-i\beta X_i} = \prod_{i=1}^n R_{X_i}(2\beta)$$

Standard choice: $H_M = \sum_{i=1}^n X_i$ (transverse field Ising model mixer).

**QAOA state with $p$ layers:**

$$|\psi_p(\beta, \gamma)\rangle = U_M(\beta_p) U_C(\gamma_p) \cdots U_M(\beta_1) U_C(\gamma_1) |s\rangle$$

**Variational objective:**

$$F_p(\beta, \gamma) = \langle \psi_p(\beta, \gamma) | H_C | \psi_p(\beta, \gamma) \rangle$$

$$(\beta^*, \gamma^*) = \arg\min_{\beta, \gamma} F_p(\beta, \gamma)$$

### 3.3 Connection to Adiabatic Algorithm

The adiabatic algorithm evolves:

$$H(t) = (1-t)H_M + tH_C, \quad t \in [0,1]$$

Trotterization with time step $\Delta t$:

$$e^{-i\Delta t H(t_k)} \approx e^{-i(1-t_k)\Delta t H_M} e^{-it_k \Delta t H_C}$$

Setting $\beta_k = (1 - t_k)\Delta t$ and $\gamma_k = t_k \Delta t$ gives exactly the QAOA structure. As $p \to \infty$ and $\Delta t \to 0$, QAOA approximates continuous adiabatic evolution.

### 3.4 Expectation Value Formula for MAX-CUT

For a single edge $(u,v)$ in a $p=1$ QAOA circuit:

$$\langle C_{uv} \rangle = \frac{1}{2}\left(1 - \cos^{2p}(\beta)\sin(\gamma)\sin^{d_u+d_v-2}(\gamma/2)\right)$$

(exact formula for unweighted 3-regular graphs, Farhi et al. 2014)

For $p=1$ on MAX-CUT 3-regular graphs: $F_1 \geq 0.6924 \cdot C_{\max}$ with optimal $\beta, \gamma$.

---

## 4. Algorithm Workflow

```
┌─────────────────────────────────────────────────────────────────┐
│                         QAOA Workflow                           │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  Problem: QUBO or MAX-CUT with n variables                      │
│                          │                                       │
│                          ▼                                       │
│  [STEP 1] Map to Ising Hamiltonian H_C                         │
│           x_i = (1 - Z_i)/2                                    │
│                          │                                       │
│                          ▼                                       │
│  [STEP 2] Choose circuit depth p (tradeoff: quality vs depth)  │
│           Initialize parameters β₀, γ₀ (random or warm-start) │
│                          │                                       │
│                          ▼                                       │
│  ┌────────────────────────────────────────────────────────┐    │
│  │            QUANTUM DEVICE                               │    │
│  │  Prepare |0⟩^n                                         │    │
│  │  Apply H^⊗n → |+⟩^n                                   │    │
│  │  For i = 1,...,p:                                       │    │
│  │    Apply U_C(γᵢ) = e^{-iγᵢH_C}  [cost layer]         │    │
│  │    Apply U_M(βᵢ) = e^{-iβᵢH_M}  [mixer layer]        │    │
│  │  Measure in computational basis → bit string x         │    │
│  │  Repeat N_shots times → estimate ⟨H_C⟩                │    │
│  └────────────────────────────────────────────────────────┘    │
│                          │                                       │
│                          ▼                                       │
│  [STEP 3] Classical optimizer updates β, γ                     │
│           (COBYLA, L-BFGS-B, SPSA, gradient-based)            │
│                          │                                       │
│                          ▼                                       │
│  Convergence? ──No──► [STEP 2] (new parameters)                │
│       │                                                         │
│       Yes                                                        │
│       │                                                         │
│       ▼                                                         │
│  [STEP 4] Sample from |ψ(β*, γ*)⟩                             │
│           Return best bit string observed as solution           │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

**Gate Implementation for MAX-CUT:**

Cost layer $e^{-i\gamma H_C}$ for edge $(i,j)$: implements $e^{-i\gamma \frac{w_{ij}}{2}(I-Z_iZ_j)}$, which in circuit form is:
- $RZZ(\gamma \cdot w_{ij})$ gate = CNOT → $R_Z(2\gamma w_{ij})$ → CNOT

Mixer layer $e^{-i\beta H_M}$: simply $R_{X_i}(2\beta)$ on each qubit $i$.

---

## 5. Complexity

| Quantity | Value |
|---------|-------|
| Number of parameters | $2p$ (p $\beta$'s + p $\gamma$'s) |
| Gate depth per layer | $O(m)$ two-qubit gates ($m$ = problem edges) |
| Total gate depth | $O(p \cdot m)$ |
| Classical evaluations | $O(\text{iterations} \times n_\text{shots})$ |
| Total quantum runtime | $O(p \cdot m \cdot n_\text{shots} \cdot n_\text{iter})$ |

For sparse graphs ($m = O(n)$): depth $O(p \cdot n)$.
For dense QUBO ($m = O(n^2)$): depth $O(p \cdot n^2)$ — problematic for NISQ hardware.

---

## 6. Advantages

1. **Shallow circuits**: Even $p=1$ gives non-trivial approximation guarantees for specific problems
2. **Hardware-friendly**: Cost and mixer layers map directly to native two-qubit gates (CNOT/RZZ)
3. **Theoretical guarantees**: $p \to \infty$ achieves exact optimum; provable lower bounds for $p=1$ on MAX-CUT
4. **Flexible**: Can be adapted to constrained optimization via custom mixers (XY mixer, Grover mixer)
5. **Hybrid**: Classical optimizer handles parameter tuning; quantum device handles state preparation and measurement
6. **Demonstrable now**: Runs on current NISQ hardware; QOBLIB benchmarks track progress

---

## 7. Limitations

1. **Barren plateaus**: Gradients vanish exponentially with $n$ for large random circuits; trainability degrades
2. **Noise accumulation**: Every gate adds error; deep circuits ($p > 5$) are currently impractical on most hardware
3. **Variational overhead**: Many function evaluations required; each requires quantum sampling
4. **No worst-case guarantees**: Performance is instance-dependent; some instances QAOA performs poorly on
5. **Classical simulation of QAOA**: For small $p$, classical tensor network methods can simulate QAOA without quantum hardware
6. **Parameter landscape**: Many local minima; classical optimizer may not find global minimum in parameter space

---

## 8. Current Research (as of 2026)

### Active Research Areas

**Algorithmic improvements:**
- **Custom mixers**: XY mixer preserves Hamming weight (useful for constrained problems); Grover mixer amplifies feasible solutions
- **Warm starting**: Initialize QAOA from LP/SDP relaxation solutions; reduces iterations needed
- **Recursive QAOA (RQAOA)**: Recursively fix variables with strongest correlations; improves approximation ratio
- **Multi-angle QAOA (ma-QAOA)**: Different parameters for each qubit/edge; more expressive but harder to train
- **Counterdiabatic QAOA**: Add counter-diabatic terms to suppress transitions; Kipu Quantum's Iskay Optimizer uses this

**Hardware demonstrations (IBM, from lecture):**
- Pelofske et al. (2023): 127 qubits, 3rd order problems, $p=2$ — ISC High Performance 2023
- Sack & Egger (2024): 40 qubits, RR3 graphs, $p=2$ — Phys. Rev. Research 6
- Barron et al. (arXiv:2312.00733): 127 qubits, 3rd order, $p=5$ — provable bounds for noise-free case
- Miessen et al. (arXiv:2404.08053): 133 qubits, Ising problems — quantum critical dynamics
- Montanez-Barrera et al. (arXiv:2405.09169): 105 qubits, $p$ up to 100 — universal QAOA protocol
- Sachdeva et al. (arXiv:2406.01743): 127 qubits, error suppression — gate model outperforms quantum annealing

**Theoretical progress:**
- Jordan et al. (arXiv:2408.08292): Decoded Quantum Interferometry — exponential speedup for OPI problem
- Multi-objective QAOA (Kotil et al., Nature Comp. Sci. 2025): QAOA for Pareto front exploration

---

## 9. References

1. **Farhi, E., Goldstone, J., Gutmann, S.** "A Quantum Approximate Optimization Algorithm." arXiv:1411.4028 (2014). *[Original QAOA paper]*

2. **Barron, G.S. et al.** "Provable bounds for noise-free expectation values computed from noisy samples." arXiv:2312.00733 (2023).

3. **Miessen, A. et al.** "Benchmarking digital quantum simulations and optimization using quantum critical dynamics." arXiv:2404.08053 (2024).

4. **Montanez-Barrera, J.A. et al.** "Towards a universal QAOA protocol: Evidence of quantum advantage in solving combinatorial optimization problems." arXiv:2405.09169 (2024).

5. **Sachdeva, N. et al.** "Quantum optimization using a 127-qubit gate-model IBM quantum computer can outperform quantum annealers." arXiv:2406.01743 (2024).

6. **Pelofske, E. et al.** "Quantum Annealing vs. QAOA: 127 Qubit Higher-Order Ising Problems on NISQ Computers." ISC High Performance 2023.

7. **Sack, S.H., Egger, D.J.** "Large-scale QAOA on non-graphs with machine learning noise mitigation." Phys. Rev. Research 6, 2024.

8. **Kotil, A., Pelofske, E., et al.** "Quantum approximate multi-objective optimization." Nature Computational Science (October 2025).

9. **Koch, T. et al.** "QOBLIB - Quantum Optimization Benchmarking Library — The Intractable Decathlon." arXiv:2504.03832 (2025).

10. **Zhou, L. et al.** "Quantum Approximate Optimization Algorithm: Performance, Mechanism, and Implementation on Near-Term Devices." Physical Review X 10, 021067 (2020). *[Performance analysis*]

11. **Bravyi, S. et al.** "Obstacles to Variational Quantum Optimization from Symmetry Protection." Physical Review Letters 125, 260505 (2020). *[Limitations]*

12. **Egger, D.J. et al.** "Warm-starting quantum optimization." Quantum 5, 479 (2021). *[Warm-starting]*
