# Maximum Mean Discrepancy (MMD) — Theory

> **One-line summary.** A kernel-based integral probability metric that measures how different two distributions are by comparing all moments simultaneously through a feature map; in IQP-QCBM training it reduces to a probabilistic mixture of Pauli-Z expectation values.

---

## 1. Historical Background

| Year | Contribution | Reference |
|------|--------------|-----------|
| 1933 | Bochner's theorem (foundation of spectral kernels) | Bochner |
| 2008 | Characteristic kernels on groups/semigroups | Fukumizu, Gretton, Schölkopf, Sriperumbudur |
| 2012 | MMD as an integral probability metric | Gretton et al. |
| 2015 | MMD-trained classical generative models | Li, Swersky, Zemel |
| 2017 | Kernel mean embedding survey | Muandet, Fukumizu, Sriperumbudur, Schölkopf |
| 2017 | MMD GAN (deep kernels) | Li, Chang, Cheng, Yang, Póczos |
| 2018 | Differentiable QCBM with MMD | Liu, Wang |
| 2018 | On gradient regularisers for MMD GANs | Arbel, Sutherland, Bińkowski, Gretton |
| 2023 | Metrising weak convergence with MMD | Simon-Gabriel, Barp, Schölkopf, Mackey |
| 2024 | MMD as Pauli-Z mixture for IQP-QCBM | Rudolph et al. |
| 2025 | **Generalised kernel MMD via Bochner for IQP-QCBM**, kernel-adaptive training | **Kurkin et al. (Paper 2)** |

---

## 2. Mathematical Formulation

### 2.1 Definition (IPM form)
$$\mathrm{MMD}(p, q) = \sup_{f \in \mathcal{H}, \|f\|_\mathcal{H} \le 1} \left(\mathbb{E}_{x\sim p}[f(x)] - \mathbb{E}_{y\sim q}[f(y)]\right)$$
with `H` an RKHS of functions induced by kernel `k`.

### 2.2 Kernel form (squared)
$$\mathrm{MMD}^2(p, q) = \mathbb{E}_{x,y\sim p}[k(x,y)] - 2\mathbb{E}_{x\sim p, y\sim q}[k(x,y)] + \mathbb{E}_{x,y\sim q}[k(x,y)]$$

### 2.3 Spectral (Bochner) form
For locally compact Abelian `X`, bounded stationary `k(x,y) = k_0(x − y)` with Fourier transform `G` (non-negative measure on the dual group):
$$\mathrm{MMD}^2_k(p, q) = \mathbb{E}_{\alpha \sim G}\left[|\hat{p}(\alpha) - \hat{q}(\alpha)|^2\right]$$
where `\hat{p}(α) = E_{x∼p}[exp(−iα·x)]` is the characteristic function. For binary `X = {0,1}^n` with XOR group structure, characters are `χ_α(x) = (-1)^{α·x}` and `\hat{p}(α) = E[(-1)^{x·α}] = ⟨Z_α⟩_p`.

### 2.4 IQP-QCBM specialisation
$$\boxed{\mathrm{MMD}^2_G(p, q) = \mathbb{E}_{\alpha\sim G}\left[(\langle Z_\alpha\rangle_p - \langle Z_\alpha\rangle_q)^2\right]}$$
(Paper 1 Prop. 2 for Gaussian G; Paper 2 Theorem 2 for arbitrary stationary bounded k.)

### 2.5 Gaussian kernel spectral measure
$$k(x, y) = \exp\!\left(-\frac{\|x - y\|^2}{2\sigma^2}\right) \;\;\Longleftrightarrow\;\; G(\alpha) = (1 - p_\sigma)^{n - |\alpha|} p_\sigma^{|\alpha|}, \quad p_\sigma = \frac{1 - e^{-1/(2\sigma^2)}}{2}$$

### 2.6 Characteristic kernels
`k` is characteristic ⇔ `MMD²(p, q) = 0` iff `p = q`. On {0,1}^n this is equivalent to `G(α) > 0` for all α.

---

## 3. Optimization Objective

### 3.1 Direct minimisation
$$\theta^* = \arg\min_\theta \mathrm{MMD}^2(p, q_\theta)$$

### 3.2 Unbiased U-statistic estimator
$$\widehat{\mathrm{MMD}}^2(\mathcal{X}, \mathcal{Y}) = \frac{1}{|\mathcal{X}|(|\mathcal{X}|-1)} \sum_{i\neq j} k(x_i, x_j) - \frac{2}{|\mathcal{X}||\mathcal{Y}|} \sum_{i, j} k(x_i, y_j) + \frac{1}{|\mathcal{Y}|(|\mathcal{Y}|-1)} \sum_{i\neq j} k(y_i, y_j)$$

For IQP-QCBM use Paper 1 Eq. 21 — the U-statistic but expressed via `⟨Z_α⟩_p` and den Nest's classical Monte Carlo of `⟨Z_α⟩_q`.

### 3.3 Adaptive (Paper 2)
$$\mathcal{L}(p, q_\theta) = \max_\phi \mathrm{MMD}^2_{G_\phi}(p, q_\theta), \quad \min_\theta \mathcal{L}$$
Critic G_φ parameterised by FVSBN with `ε`-smoothed Bernoulli factors.

---

## 4. Workflow

```mermaid
flowchart TD
    A[Choose kernel k or critic network for G_phi] --> B[Sample alpha ~ G or G_phi]
    B --> C[Estimate <Z_alpha>_p from data]
    B --> D[Estimate <Z_alpha>_q via classical IQP estimator]
    C --> E[Form unbiased MMD^2 estimator]
    D --> E
    E --> F[Gradient via autodiff]
    F --> G[Update theta]
    F --> H{Adaptive?}
    H -->|yes| I[Update phi to maximise MMD]
    H -->|no| G
    I --> B
```

---

## 5. Complexity

- Estimator `\widehat{MMD}²`: `O(|A| · |X| · |Z| · m)` per step in IQP setting.
- Per-α cost: `O(|Z| · m)` from den Nest.
- Convergence rate (statistical): `MMD² − \widehat{MMD}² = O(1/√(|A||X||Z|))`.

---

## 6. Advantages

1. **Distribution-free** — no parametric assumptions on p, q.
2. **Differentiable** — gradients are well-defined and unbiased.
3. **Implicit-model friendly** — needs only samples, never log-probabilities.
4. **Reduces to expectations** in the spectral form — perfectly aligned with quantum measurements.
5. **Characteristic** — MMD² = 0 ⇔ p = q (with right kernel).
6. **Adaptive** — kernel can be learned (MMD GAN, Paper 2).
7. **Metrises weak convergence** (Simon-Gabriel et al. 2023) under adaptive scheme.

---

## 7. Limitations

1. **Kernel choice matters** — fixed Gaussian has vanishing gradients for some (p, q).
2. **Worst-case ceiling** — Paper 2 Lemma 6: TVD(p, q) = 1 yet MMD_G(p, q) ≤ 2^{−bn} for *any* bounded characteristic kernel.
3. **Bias vs. variance tradeoff** — U-statistics unbiased but high variance for small batches.
4. **Sample complexity grows with dimensionality** — curse of dimensionality.
5. **Hyperparameter sensitivity** — bandwidth σ, number of α samples, batch sizes.

---

## 8. Current Research

| Direction | Key works |
|-----------|-----------|
| Trainable kernels | Li et al. 2017, 2019; Arbel et al. 2018; Mroueh & Nguyen 2021 |
| Quantum MMD variants | Rudolph et al. 2024; Paper 1; Paper 2 |
| Score-based alternatives | Hyvärinen 2005; Song et al. 2021 (related families) |
| Weak-convergence theory | Simon-Gabriel et al. 2023; Paper 2 Lemma 5 |
| Deep kernels | Bińkowski et al. 2018 (FID); Wenliang et al. 2019 |

---

## 9. Open Problems

1. **Beyond MMD**: which loss families avoid the Lemma 6 ceiling?
2. **Online kernel adaptation**: can the critic be updated more frequently than the generator without instability?
3. **Theoretical characterisation of which (p, q) are MMD-trainable.**
4. **Combining multiple kernels** — multi-kernel MMD (Gretton et al. 2012) in the quantum setting.
5. **Equivariant MMD** — kernel choice that respects data symmetries.

---

## 10. References

- Bochner, S. (1933). Monotone Funktionen, Stieltjessche Integrale und harmonische Analyse. *Math. Ann.* 108, 378–410.
- Fukumizu, K., Gretton, A., Schölkopf, B., Sriperumbudur, B. (2008). Characteristic kernels on groups and semigroups. *NeurIPS*.
- Gretton, A. et al. (2012). A kernel two-sample test. *JMLR* 13, 723–773.
- Muandet, K. et al. (2017). Kernel mean embedding of distributions: a review and beyond. *Found. Trends ML*.
- Li, C.-L. et al. (2015). Generative moment matching networks. *ICML*.
- Li, C.-L. et al. (2017). MMD GAN: deeper understanding of moment matching network. *NeurIPS*.
- Arbel, M., Sutherland, D., Bińkowski, M., Gretton, A. (2018). On gradient regularisers for MMD GANs. *NeurIPS*.
- Simon-Gabriel, C.-J. et al. (2023). Metrising weak convergence with MMDs. *JMLR*.
- Rudolph, M. et al. (2024). Trainability barriers and opportunities in quantum generative modeling. *npj QI*.
- Recio-Armengol et al. (2025). Train on classical, deploy on quantum. arXiv:2503.02934.
- Kurkin et al. (2025). Universality and kernel-adaptive training. arXiv:2510.08476.
