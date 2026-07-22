# Hidden-Qubit IQP-QCBM — Theory

> **One-line summary.** Augment an n-qubit IQP-QCBM with m ancillary "hidden" qubits and trace them out; with m = n+1 the model becomes *exactly* universal over n-bit distributions while remaining classically trainable.

---

## 1. Historical Background

The hidden-qubit construction is inspired by classical Boltzmann machines:
- **Restricted Boltzmann Machines (RBMs)** marginalise hidden binary units to gain expressivity (Hinton 2002).
- **Deep Belief Networks** stack RBMs (Hinton, Osindero, Teh 2006).
- For RBMs/DBNs, universality results exist (Le Roux & Bengio 2008; Montúfar & Ay 2011).
- **Parameterised quantum-circuit generators with continuous outputs** were shown universal (Barthe et al. 2025).
- **Quantum GANs** characterised in expressive power (Dallaire-Demers, Killoran 2018; Du et al. 2020).

Paper 1 (§5.3) conjectured ancillas would suffice for IQP-QCBM universality but did not prove it. **Paper 2 proved it constructively** in two flavours: asymptotic universality with π-phases only (Lemma 2) and exact universality with `m = n+1` and arbitrary phases (Theorem 1).

---

## 2. Mathematical Formulation

### 2.1 The model
Add m hidden qubits to the n visible qubits:
- Initial state: `|0⟩^(m+n)`.
- Apply Hadamards everywhere; apply diagonal `D(θ) = Σ_{x ∈ {0,1}^m, y ∈ {0,1}^n} exp(iθ_{x,y}) |x⟩⟨x|⊗|y⟩⟨y|`; apply Hadamards on visible only.
- Trace out hidden qubits and measure visible in computational basis.

### 2.2 Reduced density matrix (Lemma 7)
$$\rho_2 = \operatorname{Tr}_\text{hidden}(\rho) = \frac{1}{2^m} \sum_{k\in\{0,1\}^m} |\phi_k\rangle\langle\phi_k|, \quad |\phi_k\rangle = \frac{1}{\sqrt{2^n}} \sum_y e^{i\theta_{k,y}} |y\rangle$$

So the visible state is a *uniform mixture* of "phase-only" pure states, each of magnitude `1/√(2^n)` on every computational-basis index `y`.

### 2.3 Asymptotic universality (Lemma 2)
With `θ_{j,k} ∈ {0, π}` and m hidden qubits:
$$\mathrm{TVD}(p, q) \le O(1/2^{m-n})$$
*Proof sketch.* Each `|v(θ_j)⟩` becomes an X-basis state `|s̃⟩` with sign pattern selected by the {0,π} phases. After the final visible Hadamards, `|s̃⟩ → |s⟩`. Distribute the 2^m hidden indices among the 2^n possible visible bitstrings to approximate p; rounding error per outcome ≤ 1/2^m; sum to TVD ≤ O(1/2^{m−n}). □

### 2.4 Exact universality (Theorem 1)
With `m = n + 1` hidden qubits and arbitrary `θ_{k,y} ∈ [0, 2π)`, *any* distribution p on {0,1}^n is realised exactly on the visible register.

*Proof outline (three lemmas).*
1. **Lemma 7**: the reduced density matrix is a uniform mixture of `2^m` phase-only pure states.
2. **Lemma 8**: each phase-only pure state `|φ_k⟩` can encode any *2-sparse distribution* (supported on at most 2 outcomes) over X-basis product states.
3. **Lemma 10**: every probability vector on {0,1}^n decomposes as a uniform mixture of `2N = 2^{n+1}` 2-sparse vectors.

Combining: with `2^m = 2^{n+1}` mixture components, each carrying a 2-sparse distribution, the marginal equals any target exactly. □

### 2.5 Classical expectation-value estimator (Paper 2 Remark 1, App. D)
$$\langle Z_\alpha\rangle_q = \mathbb{E}_{y\sim U_m, z\sim U_n}\left[\cos\left(\sum_j \theta_j (-1)^{g_j^{(y)}\cdot y}(-1)^{g_j^{(z)}\cdot z}(1-(-1)^{z\cdot\alpha})\right)\right]$$
Polynomial time and samples in (n, m). **Hidden qubits do not break classical trainability.**

---

## 3. Optimization Objective

Same as basic IQP-QCBM: minimise MMD² (Gaussian or kernel-adaptive). The hidden-qubit degrees of freedom enter the loss via the modified estimator.

For practical training, **m ≪ n+1**. Empirically (Paper 2 Fig. 2 toy example) one hidden qubit can already dramatically reduce TVD on small targets.

---

## 4. Workflow

```mermaid
flowchart TD
    A[Choose m hidden, n visible qubits] --> B[Choose gate generators g_j over m+n qubits]
    B --> C[Init theta with data-dep strategy]
    C --> D[Sample alpha ~ G]
    D --> E[Estimate <Z_alpha>_p from data]
    D --> F[Estimate <Z_alpha>_q via hidden-qubit den Nest estimator]
    E --> G[MMD^2 estimator]
    F --> G
    G --> H[Update theta]
    H --> I{Converged?}
    I -->|no| D
    I -->|yes| J[Trained generator. Deploy: prepare on QPU, measure visible only, discard hidden]
```

---

## 5. Complexity

- Per estimate: `O(m + n) × O(# gates) × O(# samples)`.
- For exact universality construction: parameters scale as `~2^(m+n)` — *impractical* (the construction is theoretical).
- For practical use (`m ≪ n+1`): linear cost in n, m, gate count.

---

## 6. Advantages

1. **Universality** with `m = n + 1`.
2. **Classical trainability preserved**.
3. **Connection to RBM** intuition is direct — hidden qubits play the same role as hidden binary units.
4. **Toy examples show big TVD improvements** with just one or two hidden qubits.

---

## 7. Limitations

1. **The proof construction is impractical** (exponential parameter count). It establishes *that* universality is possible, not *how* to achieve it efficiently.
2. **Lower bound on m unknown** for general n.
3. **Trainability vs expressivity tradeoff** in the m-ancilla regime is not characterised.
4. **No closed-form rule** for choosing `θ_{k,y}` to hit a target distribution at exact universality — only the existence is proved.

---

## 8. Current Research

| Direction | Status |
|-----------|--------|
| Lower bounds on m for n>2 | Open |
| Practical regimes m ≪ n+1 | Empirically explored (Paper 2 toy); needs systematic study |
| Combine with adaptive kernel | Not yet done |
| Combine with GHZ-symmetry | Not yet explored |
| Deep hidden-qubit hierarchies | (analogue of DBNs) — open |

---

## 9. Open Problems

1. **What is the smallest m(n) for exact universality?** Conjecture: linear in n with slope < 1.
2. **Lottery-ticket question:** is there a polynomial-parameter sub-architecture that retains universality on the m = n+1 register?
3. **Inductive-bias hidden qubits:** can hidden qubits encode useful priors (like RBM hidden units encode statistical regularities)?
4. **Hidden qubits as a form of regularisation:** does increasing m hurt generalisation?

---

## 10. References

- Le Roux, N., Bengio, Y. (2008). Representational power of restricted Boltzmann machines and deep belief networks. *Neural Comput.* 20, 1631–1649.
- Montúfar, G., Ay, N. (2011). Refinements of universal approximation results for DBNs and RBMs.
- Dallaire-Demers, P.-L., Killoran, N. (2018). Quantum GANs. *PRA* 98, 012324.
- Du, Y. et al. (2020). Expressive power of parametrized quantum circuits. *PRR* 2, 033125.
- Barthe, A. et al. (2025). Parameterized quantum circuits as universal generative models for continuous multivariate distributions. *npj QI*.
- Kurkin, A. et al. (2025). Universality and kernel-adaptive training. *arXiv:2510.08476*.
