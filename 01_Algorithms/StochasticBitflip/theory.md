# Stochastic Bitflip Circuit (Decohered IQP Surrogate) — Theory

> **One-line summary.** A purely classical stochastic surrogate of a parameterised IQP-QCBM: each coherent bitflip gate is replaced by an independent classical bitflip with probability sin²(θ). Used in Paper 1 §5.2 as an ablation that isolates the role of coherence.

---

## 1. Historical Background

- Decoherence in quantum-circuit models is classically simulable via probabilistic methods — connected to *T-doping* / *magic-state* arguments (Bravyi & Kitaev 2005; Howard & Campbell 2017).
- Bitflip channels are the standard model for noisy classical bit operations and form the simplest non-trivial Pauli channel.
- The stochastic bitflip surrogate of Paper 1 §5.2 is the first systematic ablation isolating coherence in a generative-circuit model trained with MMD².

---

## 2. Mathematical Formulation

### 2.1 The decohered gate
Replace
$$\exp(i\theta X_g) |x\rangle = \cos\theta\, |x\rangle + i\sin\theta\, |x \oplus g\rangle$$
by the classical channel
$$|x\rangle\langle x| \mapsto \cos^2\theta\, |x\rangle\langle x| + \sin^2\theta\, |x \oplus g\rangle\langle x \oplus g|$$

### 2.2 The circuit
A stochastic bitflip circuit on n bits:
1. Initialise `(0, …, 0)`.
2. For each gate j with generator `g_j` and parameter `θ_j`: with probability `sin²(θ_j)`, flip bits indexed by `g_j`; otherwise leave unchanged.
3. Read out the final bitstring.

### 2.3 Closed-form expectation value
$$\boxed{\langle Z_a \rangle = \prod_{\substack{j : \\ \{X_{g_j}, Z_a\} = 0}} \cos(2\theta_j)}$$
i.e. *only* the anticommuting generators contribute, and the contribution factors as a product of cosines. Compare the quantum IQP version (Paper 1 Eq. 27) which has the same first term plus additional coherence-induced terms.

### 2.4 Embedding into IQP circuits
A stochastic bitflip circuit on n bits with m gates can be obtained as the marginal of a parameterised IQP circuit on `n + m` qubits with gate generators `X_{g_j} ⊗ X_{n+j}` (one ancilla per gate). Tracing out the ancillas gives exactly (2.1).

---

## 3. Optimization Objective

Same loss as IQP-QCBM:
$$\mathcal{L}(\theta) = \mathrm{MMD}^2(p, q_\theta)$$
estimated with the same multi-bandwidth MMD² unbiased estimator. Only the expectation-value formula (Eq. 32 of Paper 1) differs from the IQP case.

---

## 4. Workflow

```mermaid
flowchart LR
    A[Choose gate set g_j and theta_0 via data-dep init] --> B[Sample alpha ~ G]
    B --> C[Estimate <Z_alpha>_q = prod cos 2*theta over anticommuting g_j]
    C --> D[Estimate <Z_alpha>_p from data]
    C --> E[MMD^2 estimator]
    D --> E
    E --> F[Update theta]
    F --> B
```

---

## 5. Complexity

- Each `⟨Z_α⟩`: O(m) — closed form, no Monte Carlo needed.
- Training step: O(|A| · |X| · m).
- Implementation: trivial, falls out of IQPopt by setting the appropriate flag.

---

## 6. Advantages

1. **Simplest possible classical baseline** that shares the IQP gate skeleton.
2. **Closed-form expectation** — even cheaper than the IQP estimator.
3. **Clean ablation** — any IQP-QCBM gain over bitflip is attributable to coherence.
4. **Trains identically** to IQP — uses IQPopt with one flag changed.
5. **Provides a sanity check** for IQP performance: if IQP and bitflip score the same, IQP is *not* exploiting coherence.

---

## 7. Limitations

1. **Empirically weak** on high-dimensional data (Paper 1 §8: fails on D-Wave, MNIST, scale-free).
2. **Exponential gradient concentration** under random init — Paper 1 Eq. 50 shows ⟨Z_a⟩ → 0 exponentially.
3. **Not a true classical SOTA** — it shares the IQP skeleton and the unusual loss; not directly comparable to RBM or EBM as a fair baseline.
4. **No theoretical universality** — it inherits IQP's non-universality, and possibly worse.

---

## 8. Current Research

- Used in Paper 1 as the canonical ablation. Could be extended:
  - **Asymmetric bitflip** — different flip probabilities per bit / per gate.
  - **Hidden classical states** — analogue of hidden qubits but classical.
  - **As a baseline for adaptive-kernel training** — does adaptive kernel rescue bitflip surrogate? (Not yet tested.)

---

## 9. Open Problems

1. **Theoretical separation** between IQP and bitflip generative power — is there a distribution provably learnable by IQP but not bitflip?
2. **Characterise when coherence helps** — Paper 1 §9.4 notes "we have not investigated" what differentiates the two models.
3. **Bitflip + adaptive kernel** — would the gap close, or widen?
4. **Hidden classical states** — does the universality-via-ancilla result of Paper 2 carry over?

---

## 10. References

- Paper 1 §5.2 and §8 (the canonical reference for this surrogate).
- Bravyi, S., Kitaev, A. (2005). Universal quantum computation with ideal Clifford gates and noisy ancillas. *PRA* 71, 022316.
- Howard, M., Campbell, E. (2017). Application of a resource theory for magic states to fault-tolerant quantum computing. *PRL* 118, 090501.
- Pashayan, H. et al. (2020). Estimating outcome probabilities of quantum circuits using quasiprobabilities. *PRL* 115, 070501.
