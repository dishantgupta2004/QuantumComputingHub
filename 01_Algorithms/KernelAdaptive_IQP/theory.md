# Kernel-Adaptive Training of IQP-QCBM — Theory

> **One-line summary.** Replace the fixed Gaussian MMD kernel with a learned spectral measure `G_φ(α)`, trained adversarially against the generator; the result is a fully-classical GAN-style training loop for IQP-QCBM with provable weak-convergence consistency.

---

## 1. Historical Background

| Year | Contribution | Reference |
|------|--------------|-----------|
| 2014 | Generative Adversarial Networks | Goodfellow et al. |
| 2015 | Generative Moment Matching Networks (fixed-kernel MMD) | Li, Swersky, Zemel |
| 2017 | MMD GAN — deeper kernel | Li, Chang, Cheng, Yang, Póczos |
| 2018 | On gradient regularisers for MMD GAN | Arbel, Sutherland, Bińkowski, Gretton |
| 2019 | Implicit kernel learning | Li, Chang, Mroueh, Yang, Póczos |
| 2021 | MMD GAN as gradient flow | Mroueh, Nguyen |
| 2023 | Metrising weak convergence with MMDs | Simon-Gabriel et al. |
| 2025 | **Adaptive kernel for IQP-QCBM** | **Kurkin et al. (Paper 2)** |

The transfer of adaptive-kernel MMD-GAN technology to the quantum-generative setting is Paper 2's contribution.

---

## 2. Mathematical Formulation

### 2.1 The adaptive loss
$$\mathcal{L}(p, q_\theta) = \max_\phi \mathrm{MMD}^2_{G_\phi}(p, q_\theta) = \max_\phi \mathbb{E}_{\alpha \sim G_\phi}\left[(\langle Z_\alpha\rangle_p - \langle Z_\alpha\rangle_{q_\theta})^2\right]$$
subject to `Σ_α G_φ(α) = 1` and `G_φ(α) > 0` (full support → characteristic kernel).

Training: `min_θ L(p, q_θ)`.

### 2.2 Critic parameterisation (FVSBN)
$$G_\phi(\alpha) = \prod_{i=1}^n p_\phi(\alpha_i = 1 | \alpha_{<i})^{\alpha_i}\left(1 - p_\phi(\alpha_i = 1 | \alpha_{<i})\right)^{1-\alpha_i}$$
$$p_\phi(\alpha_i = 1 | \alpha_{<i}) = \epsilon + (1-2\epsilon)\, \sigma\!\left(b_i + \sum_{r < i} W_{ir}(2\alpha_r - 1)\right)$$
with W lower-triangular, b ∈ R^n, σ the sigmoid, and ε = 10⁻⁶ for numerical stability and full support.

### 2.3 Why FVSBN?
- **Autoregressive** ⇒ tractable sampling and log-probability.
- **Compact** ⇒ O(n²) parameters.
- **Characteristic** by construction with ε > 0.
- Alternatives: NADE, MADE, discrete flows, transformers.

### 2.4 Gradient estimators

**For θ (generator):**
$$\nabla_\theta \mathrm{MMD}^2_{G_\phi} = \mathbb{E}_{\alpha \sim G_\phi}\left[-2(\langle Z_\alpha\rangle_p - \langle Z_\alpha\rangle_{q_\theta}) \nabla_\theta \langle Z_\alpha\rangle_{q_\theta}\right]$$
with `∇_θ ⟨Z_α⟩_{q_θ}` obtained from JAX autodiff through the den Nest cosine.

**For φ (critic):** log-derivative trick:
$$\nabla_\phi \mathrm{MMD}^2_{G_\phi} = \mathbb{E}_{\alpha \sim G_\phi}\left[\nabla_\phi \log G_\phi(\alpha) (\langle Z_\alpha\rangle_p - \langle Z_\alpha\rangle_{q_\theta})^2\right]$$
estimated by sampling `α ~ G_φ` and using `log_prob(α)` from FVSBN.

### 2.5 Consistency theorem (Lemma 5 in Paper 2)
For any parameterised G with full support:
$$\lim_{t \to \infty} \mathcal{L}(q_t, p) = 0 \iff q_t \xrightarrow{d} p$$

### 2.6 Worst-case bound (Lemma 6 in Paper 2)
There exist b > 0, n_0 such that for every n ≥ n_0 there are distributions p, q on {0,1}^n with TVD(p,q) = 1 yet `MMD_G(p,q) ≤ 2^{−bn}` for *every* bounded characteristic kernel.

---

## 3. Optimization Objective

Min-max problem:
$$\min_\theta \max_\phi \mathbb{E}_{\alpha \sim G_\phi}\left[(\langle Z_\alpha\rangle_p - \langle Z_\alpha\rangle_{q_\theta})^2\right]$$
Practical implementation: alternating ADAM updates.

---

## 4. Workflow

```mermaid
flowchart TD
    A[Initialise theta data-dep, phi to recover Gaussian baseline] --> B[Sample alpha ~ G_phi]
    B --> C[Estimate <Z_alpha>_p from data minibatch]
    B --> D[Estimate <Z_alpha>_q via den Nest classical estimator]
    C --> E[Compute MMD^2 estimate]
    D --> E
    E --> F[Compute grad theta]
    E --> G[Compute grad phi using log-deriv trick]
    F --> H[ADAM step on theta minimise]
    G --> I[ADAM step on phi maximise]
    H --> J{Converged?}
    I --> J
    J -->|no| B
    J -->|yes| K[Trained generator + critic]
    K --> L[Deploy theta on QPU; sample x ~ q_theta]
```

---

## 5. Complexity

- Per training step: same as Paper 1's MMD² estimator with two updates.
- FVSBN sampling: O(n²).
- FVSBN log-probability: O(n²).
- Overall: same asymptotic complexity as fixed-kernel training, plus a constant factor.

---

## 6. Advantages

1. **Classical efficiency preserved** — Theorem 2 (generalised kernel MMD) ⇒ den Nest still applies.
2. **Vanishing-gradient pathology fixed** — critic concentrates G_φ on informative frequencies α.
3. **Weak-convergence consistency** — Lemma 5 guarantees q_t → p in distribution.
4. **Adversarial paradigm** — connects QML to GAN/MMD-GAN literature.
5. **Empirical gain widens with n** — Fig. 3 of Paper 2 shows the gap Gaussian → adaptive grows with bit count.
6. **Modular critic** — any autoregressive Bernoulli model with `log_prob` and `sample` works.

---

## 7. Limitations

1. **Empirical validation narrow** — only parity-check datasets so far.
2. **Min-max stability** — adversarial training is notoriously unstable; FVSBN simplicity helps but doesn't solve.
3. **Worst-case ceiling (Lemma 6)** — no kernel choice can rescue MMD on adversarial distributions.
4. **No formal convergence rate** for the adversarial dynamic.
5. **Critic could overfit** the minibatch — needs regularisation.
6. **No combined hidden-qubit + adaptive-kernel** demonstration yet.

---

## 8. Current Research

| Direction | Status |
|-----------|--------|
| Alternative critics (NADE, MADE, discrete flows) | open |
| Real-data benchmarks (P1's six datasets) | open |
| Combined with hidden qubits | open |
| Critic regularisation (spectral norm, gradient penalty) | open |
| Theoretical convergence rate for the min-max scheme | open |

---

## 9. Open Problems

1. **Convergence rate** of the adaptive scheme — finite-sample analysis.
2. **Critic capacity vs generator capacity** balance — how to size FVSBN relative to IQP gate count.
3. **Mode collapse in adaptive setting** — does FVSBN-critic prevent or aggravate it?
4. **Multi-critic ensembles** — can multiple critics with different inductive biases give better gradients?
5. **Online critic refresh** — how often to update φ vs θ for stability?
6. **Characterisation of MMD-friendly distributions** — partial converse to Lemma 6.

---

## 10. References

- Goodfellow, I. et al. (2014). Generative adversarial networks. *NeurIPS*.
- Li, Y., Swersky, K., Zemel, R. (2015). Generative moment matching networks. *ICML*.
- Li, C.-L. et al. (2017). MMD GAN. *NeurIPS*.
- Li, C.-L. et al. (2019). Implicit kernel learning. *AISTATS*.
- Arbel, M. et al. (2018). On gradient regularisers for MMD GANs. *NeurIPS*.
- Mroueh, Y., Nguyen, T. (2021). MMD GAN as gradient flow. *AISTATS*.
- Simon-Gabriel, C.-J. et al. (2023). Metrising weak convergence with MMDs. *JMLR* 24, 1–20.
- Neal, R. M. (1992). Connectionist learning of belief networks. *Artif. Intell.* 56, 71–113.
- Frey, B., Dayan, P., Hinton, G. (1997). Variational learning in nonlinear Gaussian belief networks. *NeurIPS*.
- Kurkin, A. et al. (2025). Universality and kernel-adaptive training. *arXiv:2510.08476*.
