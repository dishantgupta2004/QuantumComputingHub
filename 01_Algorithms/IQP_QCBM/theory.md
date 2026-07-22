# Parameterised IQP Quantum Circuit Born Machine (IQP-QCBM) — Theory

> **One-line summary.** A generative quantum model where bitstring samples come from measuring a parameterised Instantaneous-Quantum-Polynomial circuit, trained classically via MMD loss.

---

## 1. Historical Background

| Year | Contribution | Reference |
|------|--------------|-----------|
| 2010 | Sampling from IQP circuits is *#P-hard* under standard complexity assumptions; classical simulation of IQP would collapse the polynomial hierarchy. | Bremner, Jozsa, Shepherd (BJS10) |
| 2010 | Pauli-Z expectation values of IQP circuits estimable in poly(n) time by Monte Carlo. | den Nest |
| 2014 | Diagonal quantum circuits — computational power and applications. | Nakata, Murao |
| 2016 | Average-case complexity of approximate IQP simulation. | Bremner, Montanaro, Shepherd |
| 2018 | Quantum Circuit Born Machine (QCBM) — generic parameterised-circuit generative model. | Liu & Wang |
| 2019 | QCBM benchmarking and training of shallow circuits. | Benedetti et al. (npj QI) |
| 2024 | MMD² as a Pauli-Z-expectation mixture for IQP circuits. | Rudolph et al. (npj QI) |
| 2024 | Improved separation between quantum and classical for IQP-style sampling. | Marshall, Aaronson, Dunjko (MAD24) |
| 2025 | IQPopt — JAX optimisation engine for IQP circuits. | Recio-Armengol, Bowles |
| 2025 | **Scalable IQP-QCBM training at 1000 qubits.** | **Paper 1 (Recio et al.)** |
| 2025 | **Universality with hidden qubits; kernel-adaptive training.** | **Paper 2 (Kurkin et al.)** |

The IQP-QCBM is the *specific* QCBM whose unitary is restricted to be an IQP circuit, giving it the dual properties of (a) classically efficient training and (b) classically intractable sampling.

---

## 2. Mathematical Formulation

### 2.1 The circuit

On `n` qubits, the parameterised IQP unitary is
$$U(\theta) = \prod_{j=1}^{m} \exp(i\theta_j X_{g_j}), \quad X_{g_j} = \bigotimes_{i=1}^n X_i^{(g_j)_i}, \quad g_j \in \{0,1\}^n, \; \theta_j \in [0, 2\pi).$$

Equivalently (Hadamard-sandwich form):
$$U(\theta) = H^{\otimes n} D(\theta) H^{\otimes n}, \quad D(\theta) = \prod_j \exp(i\theta_j Z_{g_j}).$$

### 2.2 The output distribution

$$q(x|\theta) = |\langle x | U(\theta) | 0^n \rangle|^2 \in [0, 1], \quad x \in \{0,1\}^n.$$

### 2.3 Free-parameter count

At most `2^n − 1` gates (one per non-zero `g`). For a generic distribution one needs `2^n − 1` free probabilities. So the parameter count matches but the *realisable* distributions are a measure-zero submanifold of the simplex.

### 2.4 Pauli-Z expectation (the workhorse)

$$\boxed{\langle Z_a \rangle_q = \mathbb{E}_{z \sim U(\{0,1\}^n)} \left[ \cos\left( \sum_j \theta_j (-1)^{g_j \cdot z}(1 - (-1)^{g_j\cdot a}) \right) \right]}$$

This is the den Nest classical estimator. Variance ≤ 1; need `O(1/ε²)` Monte Carlo samples for additive precision ε.

### 2.5 Hidden-qubit extension

With `m` hidden qubits prepended:
$$q(x) = \operatorname{Tr}\big[(\operatorname{Tr}_\text{hidden} \rho) |x\rangle\langle x|\big]$$
and
$$\langle Z_a \rangle_q = \mathbb{E}_{y \sim U_m, z \sim U_n}\left[\cos\left(\sum_j \theta_j (-1)^{g_j^{(y)} \cdot y}(-1)^{g_j^{(z)} \cdot z}(1 - (-1)^{z \cdot a})\right)\right]$$
(Paper 2, Appendix D).

---

## 3. Optimization Objective

### 3.1 Loss
$$\mathcal{L}(\theta) = \mathrm{MMD}^2_k(p, q_\theta) = \mathbb{E}_{\alpha\sim G}\left[(\langle Z_\alpha\rangle_p - \langle Z_\alpha\rangle_{q_\theta})^2\right]$$
with `G` the spectral measure of the chosen kernel `k`. For Gaussian: `G(α) = (1−p_σ)^{n−|α|} p_σ^{|α|}`.

### 3.2 Estimator (unbiased)
Paper 1 Eq. 21. U-statistic form decouples the squared difference; differentiable in θ via JAX autodiff.

### 3.3 Adaptive variant
Adversarial loss: `L(θ) = max_φ MMD²_{G_φ}(p, q_θ)`. Critic = FVSBN with parameters φ.

### 3.4 Symmetry-aware variant
Replace `|0⟩^n` by GHZ to enforce `q(x) = q(x̄)`. Modified expectation Eq. (40) of Paper 1.

---

## 4. Workflow

```mermaid
flowchart TD
    A[Choose gate set g_j, hidden qubits m] --> B[Data-dependent init theta_0]
    B --> C[Sample batch X from training data]
    C --> D[Sample alpha from G_phi or fixed P_sigma]
    D --> E[Estimate <Z_alpha>_p by sample mean]
    D --> F[Estimate <Z_alpha>_q via den Nest Monte Carlo]
    E --> G[Compute MMD^2 estimator]
    F --> G
    G --> H[Update theta by ADAM toward minimisation]
    G --> I{Adaptive?}
    I -->|yes| J[Update phi toward maximisation]
    J --> C
    I -->|no| K{Convergence?}
    H --> K
    K -->|no| C
    K -->|yes| L[Trained theta]
    L --> M[Deploy on QPU: prepare U theta |0^n>, measure]
    M --> N[Sample x ~ q]
```

---

## 5. Complexity

| Operation | Time |
|-----------|------|
| Estimate one `⟨Z_a⟩_q` to precision ε | `O(m / ε²)` (m = # gates) |
| One MMD² gradient step | `O(|A||X||Z| m)` |
| Memory | `O(n m)` |
| Total training (typical) | `O(n + m)` per step with JAX-friendly batching |

Empirical (Paper 1 §9.1): 10⁴ qubits, 10⁶ gates → one MMD² estimate in ~1 min on a single CPU node.

Sampling from trained circuit at deployment: ideal *exact* sampling — conjectured classically hard. On a real QPU each measurement is one shot of `U(θ)|0^n⟩`.

---

## 6. Advantages

1. **Linear scaling in qubits and parameters** (training).
2. **No barren plateaus** in practice with data-dependent init.
3. **Hardware-lottery winner** — runs on GPU/TPU.
4. **Sampling hardness** persists at inference ⇒ deployment-time quantum advantage is plausible.
5. **Implicit-model friendly** — does not require log-likelihood estimation.
6. **Compatible with kernel-adaptive training** (Paper 2) for natively adversarial generation.
7. **Symmetry encoding** via GHZ-like initial states is straightforward.

---

## 7. Limitations

1. **Non-universal** without hidden qubits.
2. **MMD-bound** — Lemma 6 of Paper 2 says any kernel can be fooled by some `(p, q)`.
3. **Fixed Gaussian kernel** (basic version) has vanishing-gradient pathologies on high-Hamming-weight differences.
4. **Diagonal-in-X gates only** — limited expressivity per parameter relative to full VQA ansätze.
5. **MMD ≠ visual quality** — empirically, RBM samples sometimes look better but score worse.
6. **No log-likelihood estimation** at large n (implicit model).

---

## 8. Current Research

| Direction | Open question |
|-----------|----------------|
| Hidden-qubit lower bounds | Is `m = n + 1` tight, or can fewer ancillas suffice for natural distributions? |
| Adaptive kernel + hidden qubits | Combined training? |
| Real-QPU deployment | What does noise do to the trained distribution? |
| Beyond MMD | Wasserstein, IPM, or score-based losses for IQP circuits? |
| Conditional IQP-QCBM | `q(x|y)` for class-conditional generation |
| Continuous data | Generalisations to continuous bitstring-like spaces |
| Larger gate sets | Three- and higher-body gates beyond what is currently used |
| Quantum data | Is IQP-QCBM uniquely good at modelling distributions generated by quantum processes (e.g. D-Wave samples)? |

---

## 9. Open Problems

1. **Provable absence of barren plateaus** under data-dep init. Paper 1 §9.3 shows random init *does* cause concentration; the question is what data-dep init structurally provides.
2. **Quantum advantage benchmark**: a dataset where a trained IQP-QCBM provably outperforms the best classical model.
3. **Optimal m(n)** for universality: lower bound on hidden-qubit count.
4. **Kernel choice taxonomy**: classify which (p, q) families admit successful kernel-adaptive training.
5. **Noise-robust deployment**: encode redundancy so trained distribution is approximately preserved under realistic noise.
6. **Combined with QML for materials / chemistry**: bridge to Lecture 2's quantum-centric supercomputing.

---

## 10. References

- Bremner, M. J., Jozsa, R., Shepherd, D. J. (2010). Classical simulation of commuting quantum computations implies collapse of the polynomial hierarchy. *Proc. R. Soc. A* 467, 459–472.
- Bremner, M. J., Montanaro, A., Shepherd, D. J. (2016). Average-case complexity vs. approximate simulation of commuting quantum computations. *PRL* 117, 080501.
- den Nest, M. (2010). Simulating quantum computers with probabilistic methods. *arXiv:0911.1624*.
- Liu, J.-G., Wang, L. (2018). Differentiable learning of quantum circuit Born machines. *PRA* 98, 062324.
- Benedetti, M. et al. (2019). A generative modeling approach for benchmarking and training shallow quantum circuits. *npj Quantum Inf.* 5, 45.
- Rudolph, M. S. et al. (2024). Trainability barriers and opportunities in quantum generative modeling. *npj Quantum Inf.* 10, 116.
- Marshall, S. C., Aaronson, S., Dunjko, V. (2024). Improved separation between quantum and classical computers for sampling and functional tasks. *arXiv:2410.20935*.
- Recio-Armengol, E., Ahmed, S., Bowles, J. (2025). Train on classical, deploy on quantum. *arXiv:2503.02934*.
- Kurkin, A. et al. (2025). Universality and kernel-adaptive training for classically trained, quantum-deployed generative models. *arXiv:2510.08476*.
- Recio-Armengol, E., Bowles, J. (2025). IQPopt: fast optimization of IQP circuits in JAX. *arXiv:2501.04776*.
