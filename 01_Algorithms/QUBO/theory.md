# QUBO/HUBO — Quadratic/Higher-Order Unconstrained Binary Optimization
## Complete Theory Reference

---

## 1. Motivation

QUBO (Quadratic Unconstrained Binary Optimization) is the "lingua franca" of quantum optimization — the universal format to which most combinatorial optimization problems can be reduced. Understanding QUBO is the prerequisite for all quantum optimization algorithms including QAOA, quantum annealing, and variational methods.

The reason QUBO is central: it maps perfectly to the Ising Hamiltonian, which is the natural energy model for quantum spin systems. This means quantum hardware designed to minimize energy (QPU) directly solves QUBO problems.

**BCG estimates $100-220B USD** economic value from quantum optimization, almost entirely targeting QUBO-expressible problems.

---

## 2. Problem Statement

### 2.1 QUBO Definition

**Standard QUBO form:**

$$\min_{x \in \{0,1\}^n} f(x) = x^T Q x + b^T x = \sum_{i=1}^n \sum_{j=1}^n Q_{ij} x_i x_j + \sum_{i=1}^n b_i x_i$$

where:
- $x = (x_1, \ldots, x_n) \in \{0,1\}^n$ — binary decision variables
- $Q \in \mathbb{R}^{n \times n}$ — interaction matrix (can be symmetric; $x_i^2 = x_i$ for binary variables)
- $b \in \mathbb{R}^n$ — linear biases

**Equivalent compact form** (since $x_i^2 = x_i$):

$$f(x) = \sum_{i < j} Q_{ij} x_i x_j + \sum_i (Q_{ii} + b_i) x_i$$

This is a degree-2 polynomial in binary variables.

### 2.2 HUBO Definition (Higher-Order)

**HUBO** extends to polynomials of degree $k > 2$:

$$\min_{x \in \{0,1\}^n} f(x) = \sum_{S \subseteq [n], |S| \leq k} c_S \prod_{i \in S} x_i$$

where $c_S$ are real coefficients and the sum is over all subsets $S$ of variables up to size $k$. QUBO is HUBO with $k = 2$.

**Reduction from HUBO to QUBO:** Any higher-order term can be reduced to quadratic by introducing auxiliary variables:

For a cubic term $x_i x_j x_k$: introduce $y_{ij} = x_i x_j$ (enforce by penalty $\lambda(x_i x_j - 2x_i y_{ij} - 2x_j y_{ij} + 3y_{ij})$), then replace $x_i x_j x_k \to y_{ij} x_k$.

---

## 3. Mathematical Formulation

### 3.1 QUBO → Ising Hamiltonian Mapping

This is the core connection between QUBO and quantum computers.

**Substitution:** $x_i = \frac{1 - Z_i}{2}$, where $Z_i$ is the Pauli Z operator on qubit $i$, with eigenvalues $\pm 1$.

- $x_i = 0 \Leftrightarrow Z_i|0\rangle = |0\rangle$ (spin up)
- $x_i = 1 \Leftrightarrow Z_i|1\rangle = -|1\rangle$ (spin down)

**Deriving the Ising Hamiltonian:**

$$f(x) = \sum_{i<j} Q_{ij} x_i x_j + \sum_i d_i x_i, \quad d_i = Q_{ii} + b_i$$

Substituting $x_i = (1-Z_i)/2$:

$$x_i x_j = \frac{(1-Z_i)(1-Z_j)}{4} = \frac{1 - Z_i - Z_j + Z_iZ_j}{4}$$

$$H_C = \sum_{i<j} Q_{ij} \frac{1 - Z_i - Z_j + Z_iZ_j}{4} + \sum_i d_i \frac{1-Z_i}{2} + \text{const}$$

Collecting terms:

$$\boxed{H_C = \sum_{i<j} J_{ij} Z_i Z_j + \sum_i h_i Z_i + \text{const}}$$

where:
$$J_{ij} = \frac{Q_{ij}}{4}, \qquad h_i = -\frac{d_i}{2} - \sum_{j \neq i}\frac{Q_{ij}}{4}$$

This is exactly the **Ising Hamiltonian** — the native Hamiltonian of quantum spin systems!

### 3.2 Worked Example (from lecture)

**Problem:** $\min_{x \in \{0,1\}^2} x_0^2 + x_1^2 - \frac{x_0 + x_1}{2}$

In QUBO form: $Q = \begin{pmatrix}1&0\\0&1\end{pmatrix}$, $b = \begin{pmatrix}-1/2\\-1/2\end{pmatrix}$

Substituting $x_0 = (1-Z_0)/2$, $x_1 = (1-Z_1)/2$:

$$H_C = -\frac{1}{4}(Z_0 \otimes I + I \otimes Z_1) + \frac{1}{2}$$

Matrix in basis $\{|00\rangle, |01\rangle, |10\rangle, |11\rangle\}$:

$$H_C = \begin{pmatrix}0 & 0 & 0 & 0 \\ 0 & 1/2 & 0 & 0 \\ 0 & 0 & 1/2 & 0 \\ 0 & 0 & 0 & 1\end{pmatrix}$$

Ground state: $|00\rangle$ with energy 0, corresponding to $x_0 = 0, x_1 = 0$, $f(0,0) = 0$. ✓

### 3.3 Constraint Handling

Most real-world problems have constraints. Two approaches:

**Approach 1: Penalty Method**

For equality constraint $g(x) = 0$:

$$f_\text{QUBO}(x) = f(x) + \lambda [g(x)]^2$$

The squared constraint is always non-negative, adding cost $\lambda [g(x)]^2 > 0$ whenever $g(x) \neq 0$. For this to work, $\lambda$ must be larger than the objective range: $\lambda > \max_x f(x) - \min_x f(x)$.

**Approach 2: Variable Substitution**

For certain constraints (e.g., one-hot encoding $\sum_i x_i = 1$), directly parameterize the feasible set and eliminate constrained variables.

**Example — One-Hot Constraint:**

Constraint: $\sum_{j=1}^k x_j = 1$ (exactly one variable = 1 from k choices).
Penalty: $\lambda\left(\sum_j x_j - 1\right)^2 = \lambda\left(\sum_j x_j^2 + 2\sum_{i<j}x_ix_j - 2\sum_j x_j + 1\right)$

After simplification (using $x_j^2 = x_j$):

$$= \lambda\left(\sum_j x_j + 2\sum_{i<j}x_ix_j - 2\sum_j x_j + 1\right) = \lambda\left(2\sum_{i<j}x_ix_j - \sum_j x_j + 1\right)$$

Add this to the objective to create the penalized QUBO.

---

## 4. Standard Problem Reductions to QUBO

### 4.1 MAX-CUT

**Problem:** Partition $V$ to maximize $\sum_{(i,j)\in E} w_{ij}(x_i \oplus x_j)$.

**QUBO:**
$$f_\text{MAX-CUT}(x) = -\sum_{(i,j)\in E} w_{ij}(x_i + x_j - 2x_ix_j)$$

**Ising:**
$$H_\text{MAX-CUT} = \frac{1}{2}\sum_{(i,j)\in E} w_{ij}(Z_iZ_j - I)$$

### 4.2 Maximum Independent Set (MIS)

**Problem:** Find largest subset $S \subseteq V$ with no edges within $S$.

**QUBO** (with penalty $\lambda > 1$ for each edge):
$$f_\text{MIS}(x) = -\sum_i x_i + \lambda \sum_{(i,j)\in E} x_ix_j$$

### 4.3 Graph Coloring (k-coloring)

**Problem:** Color vertices with $k$ colors such that no two adjacent vertices share a color.

**QUBO** (with variables $x_{i,c} \in \{0,1\}$ for vertex $i$, color $c$):
$$f_\text{color}(x) = \lambda_1 \sum_i \left(\sum_c x_{i,c} - 1\right)^2 + \lambda_2 \sum_{(i,j)\in E}\sum_c x_{i,c}x_{j,c}$$

Expanding gives QUBO in the $n \cdot k$ binary variables.

### 4.4 Traveling Salesman Problem (TSP)

**Problem:** Find shortest tour visiting $n$ cities exactly once.

**QUBO** (with variables $x_{i,t}$ = city $i$ visited at time step $t$):
- One-hot row: $\sum_i x_{i,t} = 1$ for each $t$
- One-hot column: $\sum_t x_{i,t} = 1$ for each city $i$
- Distance objective: $\sum_t \sum_{i,j} d_{ij} x_{i,t}x_{j,t+1}$

Number of variables: $n^2$. QUBO size grows quadratically in cities.

### 4.5 Portfolio Optimization

**Problem:** Select assets maximizing return - risk tradeoff.

**Markowitz QUBO** (with binary asset selection $x_i$):
$$f_\text{portfolio}(x) = -\mu^T x + \lambda x^T \Sigma x$$

where $\mu$ = expected returns vector, $\Sigma$ = covariance matrix (risk), $\lambda$ = risk tolerance. Budget constraint $\sum_i x_i = B$ added as penalty.

---

## 5. Algorithm Workflow for QUBO Problem Solving

```
┌──────────────────────────────────────────────────────────────────┐
│                    QUBO Problem-Solving Pipeline                 │
├──────────────────────────────────────────────────────────────────┤
│                                                                   │
│  1. PROBLEM FORMULATION                                          │
│     ├─ Identify decision variables (binary or integer)          │
│     ├─ Express objective as polynomial in binary variables       │
│     ├─ Linearize integer variables: integer k → ⌈log₂k⌉ bits   │
│     └─ Convert constraints to penalties                          │
│                          │                                        │
│                          ▼                                        │
│  2. QUBO CONSTRUCTION                                            │
│     ├─ Assemble Q matrix and b vector                           │
│     ├─ Tune penalty coefficients λ                               │
│     └─ Verify: enumerate small cases to check formulation        │
│                          │                                        │
│                          ▼                                        │
│  3. ISING MAPPING                                                │
│     ├─ Compute J_ij = Q_ij/4                                    │
│     ├─ Compute h_i from diagonal and off-diagonal terms          │
│     └─ Build cost Hamiltonian H_C                               │
│                          │                                        │
│                          ▼                                        │
│  4. SOLVER SELECTION                                             │
│     ├─ Small n (<20): exact enumeration or branch-and-bound     │
│     ├─ Medium n (20-100): QAOA on quantum hardware               │
│     ├─ Large n (>100): classical heuristics + quantum for parts │
│     └─ Any n: D-Wave quantum annealer (native Ising)            │
│                          │                                        │
│                          ▼                                        │
│  5. POST-PROCESSING                                              │
│     ├─ Map quantum measurement outcomes back to bit string x     │
│     ├─ Check constraint satisfaction (penalty violations?)       │
│     ├─ Compute objective value f(x)                             │
│     └─ Report best feasible solution found                       │
│                                                                  │
└──────────────────────────────────────────────────────────────────┘
```

---

## 6. Complexity

| Aspect | Details |
|--------|---------|
| Search space | $2^n$ binary strings |
| QUBO is NP-hard in general | Reduction from MAX-2-SAT |
| Best classical exact | Branch-and-bound $O^*(1.94^n)$ for general QUBO |
| Quantum exact | At most $O^*(1.41^n)$ via Grover |
| Classical heuristic | CPLEX/Gurobi: very effective for structured, sparse problems |
| Quantum heuristic (QAOA) | Problem-dependent; benchmarked via QOBLIB |

---

## 7. Advantages

1. **Universality**: Huge range of NP-hard problems reduce to QUBO
2. **Hardware-native**: Maps directly to Ising Hamiltonians — the natural language of quantum hardware (superconducting qubits, trapped ions, quantum annealers)
3. **No constraints needed**: Constraints are absorbed into penalties — unconstrained optimization is simpler for quantum
4. **Active tooling**: Qiskit Optimization, D-Wave Ocean, Amazon Braket, all support QUBO natively
5. **Continuous link to research**: QUBO is the standard format for QOBLIB benchmarking

---

## 8. Limitations

1. **Penalty tuning**: Choosing the right $\lambda$ requires problem-specific knowledge; too small violates constraints, too large hides the objective
2. **Variable encoding overhead**: Integers require $O(\log k)$ binary bits; continuous variables require many bits → quadratic growth in QUBO size
3. **Quadratic reduction overhead**: HUBO → QUBO introduces auxiliary variables and penalties, bloating problem size
4. **NP-hard in general**: No known polynomial-time algorithm; quantum at best quadratic speedup for exact solutions

---

## 9. Current Research

- **Automated QUBO reformulation**: Tools that automate constraint → penalty conversion (OpenQAOA, D-Wave's PyQUBO, Qiskit Optimization)
- **QUBO coefficient tuning**: ML methods for automatically tuning penalty coefficients
- **Beyond QUBO**: HUBO directly (without reduction) on hardware using 3-local gates or analog hardware
- **Problem-specific structure**: Exploiting graph sparsity, symmetry, or hierarchy in QUBO matrices for better classical and quantum performance

---

## 10. References

1. **Glover, F., Kochenberger, G., Yu, D.** "A Tutorial on Formulating and Using QUBO Models." arXiv:1811.11538 (2018). *[Essential reference for QUBO formulation]*

2. **Lucas, A.** "Ising formulations of many NP problems." Frontiers in Physics 2, 5 (2014). *[Massive reference for NP → Ising reductions]*

3. **Kochenberger, G. et al.** "The Unconstrained Binary Quadratic Programming Problem: A Survey." Journal of Combinatorial Optimization 28, 58-81 (2014).

4. **Farhi, E., Goldstone, J., Gutmann, S.** "A Quantum Approximate Optimization Algorithm." arXiv:1411.4028 (2014). *[QAOA applied to QUBO]*

5. **Koch, T. et al.** "QOBLIB." arXiv:2504.03832 (2025). *[Benchmarking QUBO solvers]*

6. **Boros, E., Hammer, P.L.** "Pseudo-Boolean Optimization." Discrete Applied Mathematics 123, 155-225 (2002). *[Theory of QUBO and HUBO]*

7. **Pennington, D. et al.** "Minimum Birkhoff Decomposition (E.ON case study)." arXiv:2509.10657 (2025). *[Real-world QUBO application]*
