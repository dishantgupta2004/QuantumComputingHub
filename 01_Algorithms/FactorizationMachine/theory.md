# Factorization Machines (FM) as QUBO Surrogates

> Lecture 2 reference: Slides 17–19. Steffen Rendle, *Factorization Machines*, IEEE ICDM (2010); Kitai et al., *Phys. Rev. Research* 2 (2020).

---

## 1. Motivation

Quantum optimizers (QAOA, Quantum Annealing) consume a QUBO `Q ∈ ℝ^{n×n}`. In abstract treatments `Q` is "given." In real materials discovery `Q` is never given — only an expensive black-box simulator `Sim: {0,1}^n → ℝ` is. The Factorization Machine bridges the gap: it learns a quadratic surrogate of `Sim` directly in QUBO form, requiring only modest amounts of (input, output) data.

The combination "FM trained on materials simulation data → QUBO → QPU" is the single most important practical recipe in Lecture 2.

---

## 2. Historical Background

| Year | Author / Event |
|------|----------------|
| 2010 | Rendle introduces FMs for recommender systems (ICDM). Goal: handle sparse high-dimensional inputs (user × item features) where dense matrix factorization fails. |
| 2010–2017 | FMs dominate Kaggle recommender competitions; extended to higher-order (HOFM), field-aware (FFM), and neural (DeepFM, NFM). |
| 2020 | Kitai, Tanaka, Aoki, Tamura, Tsuda, Endo: *Designing metamaterials with quantum annealing and factorization machines*, Phys. Rev. Research 2, 013319 — first FM-as-QUBO-surrogate for materials design with quantum annealing. |
| 2022 | Kim et al., ACS Energy Letters: AL-QC for solar absorbers. |
| 2024 | Kim et al., ACS Applied Materials & Interfaces: AL-DQAOA for oil-water separation membranes. |
| 2025–2026 | NN surrogates supersede FMs for HEAs; FM remains canonical for order-2 dominated materials problems. |

---

## 3. Mathematical Formulation

### 3.1 Full Pairwise Form
$$
y(x) = w_0 + \sum_{i=1}^n w_i x_i + \sum_{i=1}^{n}\sum_{j=i+1}^n \langle \mathbf v_i, \mathbf v_j\rangle\, x_i x_j,
\qquad \langle \mathbf v_i, \mathbf v_j\rangle = \sum_{f=1}^k v_{i,f}\,v_{j,f}.
$$

Parameters:

| Symbol | Shape | Role |
|--------|-------|------|
| `w₀` | scalar | Global bias |
| `wᵢ` | `n` | Linear weights |
| `V` | `n × k` | Latent embedding matrix; row `i` is `v_i ∈ ℝ^k` |

### 3.2 Simplified-Computation Form (Rendle's trick)
$$
y(x) = w_0 + \sum_i w_i x_i + \tfrac{1}{2}\sum_{f=1}^k \left[\Bigl(\sum_i v_{i,f} x_i\Bigr)^2 - \sum_i v_{i,f}^2 x_i^2\right].
$$

Evaluation cost: **O(nk)** instead of O(n²).

### 3.3 Derivation
$$
\sum_{i<j} \langle v_i, v_j\rangle x_i x_j = \tfrac{1}{2}\Bigl(\sum_i\sum_j \langle v_i,v_j\rangle x_i x_j - \sum_i \|v_i\|^2 x_i^2\Bigr)
= \tfrac{1}{2}\sum_f \Bigl[\bigl(\sum_i v_{i,f} x_i\bigr)^2 - \sum_i v_{i,f}^2 x_i^2\Bigr].
$$
The first equality uses symmetry; the second swaps summation order over `f`.

### 3.4 Binary Inputs → QUBO

For `x_i ∈ {0,1}` we have `x_i² = x_i`, so the FM collapses to

$$
y(x) = c + b^T x + x^T Q x, \qquad Q_{ij} = \langle v_i, v_j\rangle \;(i\ne j),\; Q_{ii} = 0.
$$

With `c = w_0` and `b_i = w_i + (\text{absorbed diagonal})`. This is **literally** a QUBO. Send `Q` to a QPU.

### 3.5 Ising Mapping (to enter a quantum device)

Substitute `x_i = (1 - Z_i)/2`:

$$
x^T Q x + b^T x \quad\longrightarrow\quad H_C = \sum_{i<j} J_{ij} Z_i Z_j + \sum_i h_i Z_i + \text{const},
$$
with `J_{ij} = Q_{ij}/4`, `h_i = b_i/2 - Σ_j Q_{ij}/4`.

---

## 4. Algorithm Workflow

```
Input: dataset D = {(x^{(j)}, y^{(j)})}_{j=1..m}
       latent dimension k
       regularization λ

1. Initialize w_0 = 0, w = 0, V ~ N(0, σ²)
2. For epoch = 1..E:
     For each (x, y) in D (mini-batch SGD):
         Predict ŷ = FM(x; w_0, w, V) using simplified form
         Loss   ℓ = (ŷ - y)² + λ (||w||² + ||V||_F²)
         Update parameters via gradient descent
3. Extract Q_{ij} = ⟨v_i, v_j⟩
4. Return Q (and b, c)
```

**Gradients via simplified form** (per parameter):

$$
\frac{\partial y}{\partial w_0} = 1, \qquad
\frac{\partial y}{\partial w_i} = x_i, \qquad
\frac{\partial y}{\partial v_{i,f}} = x_i \Bigl(\sum_j v_{j,f} x_j - v_{i,f} x_i\Bigr).
$$

---

## 5. Complexity Analysis

| Operation | Cost |
|-----------|------|
| Single FM forward pass | O(nk) |
| Gradient w.r.t. all V | O(nk) per sample |
| One training epoch (m samples) | O(mnk) |
| QUBO extraction `Q = V Vᵀ` | O(n²k) |
| Memory | O(nk) for parameters, O(n²) for Q |

---

## 6. Advantages

1. **Direct QUBO output** — no separate encoder/decoder needed.
2. **Low-rank inductive bias** — fewer parameters → trains on small datasets (25-sample seeds work).
3. **Sparse-friendly** — handles missing data naturally.
4. **Linear-time evaluation** — O(nk) is essential for the inner loops of AL-DQAOA.
5. **Interpretable** — embeddings `v_i` can be visualized and clustered.

---

## 7. Limitations

1. **Order-2 ceiling** — cannot represent genuine three-body or higher interactions (need HOFM or NN).
2. **Low-rank ceiling** — true `Q` may be full-rank; FM forces rank `≤ k`.
3. **No uncertainty quantification** — unlike Gaussian Processes; AL acquisition relies on the QPU's optimum rather than uncertainty.
4. **Sensitive to feature scaling** — un-normalized inputs lead to poorly conditioned QUBO matrices and slow QAOA training.

---

## 8. Current Research (2024–2026)

- **Higher-Order FMs (HOFM)** — extends to order ≥ 3, enables HUBOs used by DQOF.
- **Bayesian FMs** — adds posteriors over `(w, V)` for uncertainty-aware AL.
- **Neural FMs (NFM, DeepFM)** — embed FM inside a deep network; harder to extract a clean QUBO.
- **Quantum-native FM training** — train `V` directly via a parameterized quantum circuit, blurring the line between surrogate and solver.

---

## 9. Research Papers

1. S. Rendle, *Factorization Machines*, IEEE ICDM (2010). [Foundational]
2. K. Kitai, J. Tanaka, S. Aoki, K. Tamura, K. Tsuda, K. Endo, *Designing metamaterials with quantum annealing and factorization machines*, Phys. Rev. Research **2**, 013319 (2020).
3. S. Kim et al., *Active-learning-based quantum-classical hybrid optimization*, ACS Energy Letters (2022).
4. S. Kim et al., *Quantum-classical hybrid optimization for accelerated materials discovery*, ACS Applied Materials & Interfaces (2024).
5. M. Blondel et al., *Higher-order Factorization Machines*, NeurIPS (2016).

---

## 10. Open Problems

- **Provable sample complexity** of FM-based AL for materials: how many simulator calls suffice for ε-accuracy?
- **Worst-case approximation guarantees** when the true Hamiltonian is full-rank.
- **Fairness of QUBO extraction** when the data distribution shifts during AL (covariate shift).
- **Quantum kernel FMs** — replace `⟨v_i, v_j⟩` with a quantum kernel `K(x_i, x_j)`.

---

## References (compact)

- Rendle 2010 ICDM · Kitai et al. PRR 2020 · Kim et al. ACS Energy Letters 2022 · Kim et al. ACS AMI 2024 · Blondel et al. NeurIPS 2016 · Lecture 2, slides 17–19.
